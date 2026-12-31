"""Single-GPU synthetic prefill diagnostics. No request or tensor data exported."""

import hashlib
import json
from functools import wraps
from pathlib import Path

GATE = Path("/dev/shm/rtx-flow")


def layout(parts, bounds):
    # Graph projections include the leading decode rows; the chunk op does not.
    if not parts or len(bounds) != len(parts) + 1 or bounds[0] != 0:
        raise ValueError("unexpected chunk boundaries")
    for i, (_, _, _, offset, n) in enumerate(parts):
        if (
            n <= 0
            or offset != parts[0][3] + bounds[i]
            or n != bounds[i + 1] - bounds[i]
        ):
            raise ValueError("misaligned prefill rows")


def summary(start, counts):
    return dict(
        changed=sum(c != 0 for c in counts),
        elements=sum(counts),
        first=next((start + i for i, c in enumerate(counts) if c), None),
        last=counts[-1],
    )


class Flow:
    def __init__(self):
        self.graph = {}
        self.clear()

    def clear(self):
        # Captured graphs retain self.graph addresses across reference sessions.
        self.refs = {}
        self.states = {}
        self.previous = {}
        self._reset_step()

    def _reset_step(self):
        self.parts = []
        self.chunk = {}
        self.path = None
        self.initial = self.final = self.readback = None

    def stage(self, name, x):
        # Same destination address for every captured graph, sampled before reuse.
        if x.shape[0] <= 16:
            return
        if x.ndim != 2 or x.shape[0] > 1024 or not x.is_floating_point():
            raise ValueError("unexpected graph projection")
        if name not in self.graph:
            self.graph[name] = x.new_empty((1024, x.shape[1]))
        target = self.graph[name]
        if x.dtype != target.dtype or x.shape[1] != target.shape[1]:
            raise ValueError("inconsistent projection")
        target[: len(x)].copy_(x)

    def prepare(self, batch, guard):
        self._reset_step()
        if guard.slots and batch.has_prefill:
            self.parts = list(guard.slices(batch))
            if batch.num_tokens_after_padding <= 16:
                raise ValueError("short graph unsupported")
            for x in self.graph.values():
                x.fill_(float("nan"))

    def recurrent(self, module, args, kwargs, result):
        if not self.parts:
            return
        layout(self.parts, kwargs["cu_seqlens"].tolist())
        if self.chunk:
            raise ValueError("multiple layer zero chunks")
        self.chunk = {
            k: kwargs[k].squeeze(0).flatten(1).clone()
            for k in ("q", "k", "v", "g", "beta")
        }
        self.chunk["recurrent"] = result[0].squeeze(0).flatten(1).clone()
        self.initial = kwargs["initial_state"]
        self.final = result[1]
        self.readback = None

    def state(self, i, slot, start, n, mode):
        before, after, read = self.initial[i], self.final[i], self.readback[i]
        if not all(x.isfinite().all().item() for x in (before, after, read)):
            raise ValueError("nonfinite state")
        transition = None
        if start:
            pos, prev = self.previous.pop(slot)
            if pos != start:
                raise ValueError("unexpected recurrent state transition")
            transition = (before != prev).sum().item()
        elif before.count_nonzero().item():
            raise ValueError("nonzero new state")
        end = start + n
        self.previous[slot] = end, read.clone()
        rounded = (after != read).sum().item()
        pair = None
        if mode == "reference":
            self.states[end] = (after.clone(), read.clone())
        elif end in self.states:
            a, b = self.states[end]
            pair = [(after != a).sum().item(), (read != b).sum().item()]
        return dict(quant_changed=rounded, aligned_end=pair, transition=transition)

    def finish(self, length, event):
        if not self.parts:
            return
        if (
            set(self.graph) != {"input", "qkvz", "ba", "pre_out", "out"}
            or not self.chunk
            or self.readback is None
            or self.path is None
        ):
            raise ValueError("missing GDN observations")
        for i, (mode, slot, start, offset, n) in enumerate(self.parts):
            stats = {}
            for name, v in {**self.graph, **self.chunk}.items():
                left = offset if name in self.graph else offset - self.parts[0][3]
                x = v[left : left + n]
                if len(x) != n or not x.isfinite().all().item():
                    raise ValueError("missing or invalid prompt rows")
                if mode == "reference":
                    if start == 0:
                        self.refs[name] = x.new_empty((length, x.shape[1]))
                    self.refs[name][start : start + n].copy_(x)
                else:
                    counts = (
                        (x != self.refs[name][start : start + n]).sum(dim=1).tolist()
                    )
                    stats[name] = summary(start, counts)
            event(
                kind="flow",
                slot=slot,
                start=start,
                n=n,
                offset=offset,
                path=self.path,
                stats=stats,
                **self.state(i, slot, start, n, mode),
            )
            if start + n == length:
                self.previous.pop(slot)
        self._reset_step()


flow = Flow()


def projections(layer, apply, event):
    import torch

    n, k = layer._hq_w4nk
    generator = torch.Generator(device="cuda").manual_seed(501)
    buf = torch.empty((1024, k), device="cuda", dtype=torch.bfloat16)
    for seed in range(3):
        x = torch.randn((602, k), device="cuda", dtype=buf.dtype, generator=generator)
        for m, offset in ((640, 0), (640, 38), (1024, 0), (1024, 422)):
            buf.zero_()
            buf[offset : offset + 602].copy_(x)
            y = apply(layer, buf[:m])[offset : offset + 602].clone()
            if not y.isfinite().all().item() or not y.equal(
                apply(layer, buf[:m])[offset : offset + 602]
            ):
                raise ValueError("nonfinite or unstable projection")
            if offset == 0:
                same_m = y
                if m == 640:
                    ref = y

            def compare(z):
                return summary(0, (y != z).sum(dim=1).tolist())

            event(
                kind="marlin",
                trial=seed,
                n=n,
                k=k,
                m=m,
                offset=offset,
                vs640=compare(ref),
                shift=compare(same_m),
            )


def decoder(cls):
    from vllm.model_executor.layers.mamba.gdn import (
        qwen_gdn_linear_attn as gdn,
        hq_gdn_state8 as state8,
    )
    from vllm.model_executor.layers.quantization import hq_w4_marlin as w4, modelopt
    from gdn_lab import event
    import torch

    for module, expected in (
        (gdn, "1917118d5dd88b94306296cd76e289bc68fd38fec25c752783b8e641df78c458"),
        (state8, "fc73e6b83a98ea0877494a8d1e8044ef284d39fdded5be25d4786cbdf0008114"),
        (w4, "0be01831e7db1c84a1e16cae70a2c74e7516f1d9b183a6a6a62faa28d8a95a8e"),
        (modelopt, "7c8649834406e065dc3ab365b2e8aee6134d6631254437c946116b786e4661d9"),
    ):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ImportError("unexpected GDN backend")

    init = cls.__init__
    setup = w4.setup
    apply = w4.apply
    scatter = state8.scatter8
    tracked = {}
    seen = set()

    @wraps(setup)
    def source(layer, *a, **kw):
        src = setup(layer, *a, **kw)
        if layer in tracked:
            idx, role = tracked[layer]
            if src != "rtn" and not src.startswith("gptq (cos "):
                raise ValueError("unknown Marlin source")
            event(kind="weight", layer=idx, role=role, source=src, nk=layer._hq_w4nk)
        return src

    @wraps(apply)
    def dispatched(layer, x):
        y = apply(layer, x)
        if layer in tracked and layer not in seen:
            seen.add(layer)
            idx, role = tracked[layer]
            event(kind="dispatch", layer=idx, role=role)
        return y

    @wraps(scatter)
    def readback(hq, hs, src, indices, *a, **kw):
        result = scatter(hq, hs, src, indices, *a, **kw)
        if flow.chunk and src is flow.final:
            flow.readback = state8.gather8(
                hq, hs, indices, torch.ones_like(indices, dtype=torch.bool)
            )
        return result

    def observe(fn, name, attn):
        @wraps(fn)
        def wrapped(*a, **kw):
            if flow.parts and kw.get("A_log") is attn.A_log:
                flow.path = name
            return fn(*a, **kw)

        return wrapped

    @wraps(init)
    def attach(self, *a, **kw):
        init(self, *a, **kw)
        if self.layer_type != "linear_attention":
            return
        attn = self.linear_attn
        tracked[attn.in_proj_qkvz] = (self.layer_idx, "qkvz")
        tracked[attn.out_proj] = (self.layer_idx, "out")
        if self.layer_idx != 0:
            return

        def qkvz(m, args, y):
            flow.stage("input", args[0])
            flow.stage("qkvz", y[0])

        def out(m, args, y):
            flow.stage("pre_out", args[0])
            flow.stage("out", y[0])

        attn.in_proj_qkvz.register_forward_hook(qkvz)
        attn.in_proj_ba.register_forward_hook(lambda m, args, y: flow.stage("ba", y[0]))
        attn.out_proj.register_forward_hook(out)
        attn.chunk_gated_delta_rule.register_forward_hook(
            flow.recurrent, with_kwargs=True
        )
        gdn.gdn_prefill_conv = observe(gdn.gdn_prefill_conv, "fused", attn)
        gdn.fused_post_conv_prep = observe(gdn.fused_post_conv_prep, "split", attn)

        def probe():
            for layer in (attn.in_proj_qkvz, attn.out_proj):
                if layer not in seen:
                    raise ValueError("Marlin not observed")
                projections(layer, apply, event)

        flow.probe = probe

    w4.setup = source
    w4.apply = dispatched
    state8.scatter8 = readback
    cls.__init__ = attach


def runner(cls):
    import torch
    from gdn_lab import event
    from prefix_lab import PrefixCheck
    from rtx_drift import digest

    guard = PrefixCheck()
    prepare = cls.prepare_inputs
    add = cls.add_requests
    sample = cls.sample_tokens

    @wraps(add)
    def admit(self, scheduler_output):
        requests = scheduler_output.scheduled_new_reqs
        if requests:
            if GATE.is_file():
                spec = json.loads(GATE.read_bytes())
                guard.admit(requests, spec, digest)
                if spec["mode"] == "reference":
                    flow.clear()
                    with torch.inference_mode():
                        flow.probe()
            else:
                guard.reset()
                flow.clear()
        return add(self, scheduler_output)

    @wraps(prepare)
    def before(self, *a, **kw):
        batch = prepare(self, *a, **kw)
        with torch.inference_mode():
            flow.prepare(batch, guard)
        return batch

    @wraps(sample)
    def after(self, *a, **kw):
        with torch.inference_mode():
            flow.finish(guard.length, event)
            if guard.slots and all(v[2] == guard.length for v in guard.slots.values()):
                guard.filled = guard.length
        return sample(self, *a, **kw)

    cls.add_requests = admit
    cls.prepare_inputs = before
    cls.sample_tokens = after
