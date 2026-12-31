"""Compare BF16 BA row count and offset effects using synthetic activations."""

import json
import os
from statistics import median

if __package__:
    from .ba_lab import CONFIG, backend
else:
    from ba_lab import CONFIG, backend


def bench(torch, fn):
    for _ in range(5):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20):
            fn()
    graph.replay()
    samples = []
    for _ in range(7):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(10):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(1000 * a.elapsed_time(b) / 200)
    return round(median(samples), 3)


def compare(buf, inputs, ref, run):
    # Keep both the allocation and the actual rows fixed, changing one axis at a time.
    for m, offset in (
        (640, 0),
        (640, 38),
        (1024, 0),
        (1024, 422),
        (192, 0),
        (128, 0),
        (32, 0),
        (8, 0),
        (1, 0),
    ):
        n = min(len(inputs), m)
        section = slice(offset, offset + n)
        buf.zero_()
        buf[section].copy_(inputs[:n])
        y = run(buf[:m])[section].clone()
        if not y.isfinite().all() or not y.equal(run(buf[:m])[section]):
            raise ValueError("nonfinite or nonrepeatable BA result")
        if (m, offset) == (640, 0):
            original = y
        if (m, offset) == (1024, 0):
            large = y
        error = y.double() - ref[:n]
        yield dict(
            m=m,
            off=offset,
            n=n,
            diff=(y != original[:n]).sum().item(),
            offset_diff=(y != large).sum().item() if m == 1024 else None,
            rmse=error.square().mean().sqrt().item(),
            peak=error.abs().max().item(),
        )


def probe():
    if os.listdir("/sys/class/net") != ["lo"]:
        raise RuntimeError("requires an isolated, single GPU lab")
    import torch
    from safetensors import safe_open

    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible GPU")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        _, small = backend()
        with safe_open("/weight.safetensors", framework="pt", device="cpu") as f:
            w = torch.cat(
                [
                    f.get_tensor(
                        f"model.language_model.layers.0.linear_attn.in_proj_{k}.weight"
                    )
                    for k in ("b", "a")
                ]
            ).cuda()
        if w.shape != (64, 2048) or w.dtype != torch.bfloat16:
            raise ValueError("unexpected BA weights")
        methods = {
            "base": lambda x: small._impl(x, w, None),
            "fixed": lambda x: small._impl_mid(x, w, None, CONFIG),
        }
        buf = torch.empty((1024, 2048), device="cuda", dtype=w.dtype)
        for seed in range(4):
            torch.manual_seed(seed)
            inputs = torch.randn_like(buf[:602])
            ref = inputs.double() @ w.double().T
            for mode, fn in methods.items():
                for row in compare(buf, inputs, ref, fn):
                    print(json.dumps(dict(kind="test", mode=mode, seed=seed, **row)))
        buf.normal_()
        for m in (1, 8, 32, 128, 192, 640, 1024):
            times = {
                k: bench(torch, lambda f=f, m=m: f(buf[:m])) for k, f in methods.items()
            }
            print(json.dumps(dict(kind="time", m=m, **times)))


if __name__ == "__main__":
    probe()
