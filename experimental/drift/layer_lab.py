"""Loopback-only Qwen4 layer comparisons at selected synthetic prefill positions."""

from functools import wraps

import torch
import triton
import triton.language as tl

MAX_ROWS = 12
# Skip decode graphs in the 16-slot lab, but include short mixed prefill tails.
DECODE_LIMIT = 16


@triton.jit
def _read_prompt(
    source, indices, dest, stride, height, width: tl.constexpr, block: tl.constexpr
):
    i = tl.program_id(0)
    j = tl.program_id(1) * block + tl.arange(0, block)
    row = tl.load(indices + i)
    if (row >= 0) & (row < height):
        value = tl.load(source + row * stride + j, mask=j < width, other=0)
        tl.store(dest + i * width + j, value, mask=j < width)


class Samples:
    def __init__(self):
        self.ids = None
        self.buffers = {}
        self.refs = {}
        self.active = []

    def allocate(self):
        if self.ids is None:
            self.ids = torch.full((MAX_ROWS,), -1, device="cuda", dtype=torch.int32)

    def tap(self, layer, name, x):
        if x.shape[0] <= DECODE_LIMIT:
            return
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        if x.ndim != 2 or x.stride(1) != 1:
            raise ValueError("expected a row-major projection")
        self.allocate()
        key = f"{layer:02d}.{name}"
        width = x.shape[1]
        if key not in self.buffers:
            self.buffers[key] = x.new_empty((MAX_ROWS, width))
        out = self.buffers[key]
        if out.shape[1] != width or out.dtype != x.dtype:
            raise ValueError("inconsistent checkpoint")
        _read_prompt[(MAX_ROWS, triton.cdiv(width, 256))](
            x, self.ids, out, x.stride(0), x.shape[0], width, 256
        )

    def prepare(self, batch, guard):
        self.active = []
        if not guard.slots or not batch.has_prefill:
            if self.ids is not None:
                self.ids.fill_(-1)
            return
        self.allocate()
        self.active = list(guard.selected(batch, self.positions))
        if len(self.active) > MAX_ROWS:
            raise ValueError("too many simultaneous checkpoints")
        rows = [s[-1] for s in self.active]
        self.ids.fill_(-1)
        if not rows:
            return
        if batch.num_tokens_after_padding <= DECODE_LIMIT:
            raise ValueError("unsupported short fragment")
        self.ids[: len(rows)].copy_(torch.tensor(rows, dtype=torch.int32))
        # A sentinel detects a missing capture or a replay that skipped the tap.
        for buf in self.buffers.values():
            buf.fill_(float("nan"))

    def finish(self, event):
        if not self.active:
            return
        if len(self.buffers) != 242:
            raise ValueError("incomplete layer coverage")
        for i, (mode, slot, pos, _) in enumerate(self.active):
            views = {key: buf[i] for key, buf in self.buffers.items()}
            if mode == "reference":
                self.refs[pos] = {key: x.clone() for key, x in views.items()}
                continue
            ref = self.refs[pos]
            diff = torch.stack([(x != ref[k]).sum() for k, x in views.items()])
            valid = torch.stack(
                [
                    torch.isfinite(x).all() & torch.isfinite(ref[k]).all()
                    for k, x in views.items()
                ]
            )
            if not valid.all().item():
                raise ValueError("invalid or missing captured samples")
            event(
                kind="layer",
                slot=slot,
                pos=pos,
                changes={k: v for k, v in zip(views, diff.tolist(), strict=True) if v},
                points=len(views),
            )
        self.active = []
        self.ids.fill_(-1)


samples = Samples()


def decoder(cls):
    init = cls.__init__

    @wraps(init)
    def attach(self, *args, **kwargs):
        init(self, *args, **kwargs)
        i = self.layer_idx
        attn = (
            self.linear_attn
            if self.layer_type == "linear_attention"
            else self.self_attn
        )

        def incoming(module, args, kwargs):
            samples.tap(i, "attn_in", kwargs["hidden_states"])

        def boundary(module, args, y):
            samples.tap(i, "attn_out", y)

        def experts(module, args, y):
            samples.tap(i, "mlp_in", args[0])
            samples.tap(i, "routed", getattr(y, "routed", y))
            if hasattr(y, "shared"):
                samples.tap(i, "shared", y.shared)
                samples.tap(i, "gate", y.shared_gate)

        attn.register_forward_pre_hook(incoming, with_kwargs=True)
        attn.register_forward_hook(boundary)
        self.mlp.register_forward_hook(experts)
        if i == 0:
            for name in ("in_proj_qkvz", "in_proj_ba"):
                getattr(attn, name).register_forward_hook(
                    lambda m, a, y, n=name: samples.tap(i, n, y[0])
                )

    cls.__init__ = attach


def runner(cls):
    import json
    from gdn_lab import event
    from prefix_lab import PrefixCheck, GATE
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
                    samples.refs.clear()
                    samples.positions = sorted(set(spec["positions"]))
                    if (
                        not samples.positions
                        or len(samples.positions) > MAX_ROWS
                        or not all(
                            type(p) is int and 0 <= p < guard.length
                            for p in samples.positions
                        )
                    ):
                        raise ValueError("bad sample positions")
            else:
                samples.refs.clear()
                guard.reset()
        return add(self, scheduler_output)

    @wraps(prepare)
    def before(self, *args, **kwargs):
        batch = prepare(self, *args, **kwargs)
        with torch.inference_mode():
            samples.prepare(batch, guard)
        return batch

    @wraps(sample)
    def after(self, *args, **kwargs):
        with torch.inference_mode():
            if samples.active:
                samples.finish(event)
                if guard.slots and all(
                    v[2] == guard.length for v in guard.slots.values()
                ):
                    guard.filled = guard.length
        return sample(self, *args, **kwargs)

    cls.add_requests = admit
    cls.prepare_inputs = before
    cls.sample_tokens = after
