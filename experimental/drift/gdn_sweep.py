"""One-at-a-time numerical probes on synthetic GDN tensors (no model or endpoint)."""

import json
import os
from importlib import import_module

if __package__:
    from .gdn_lab import KERNELS, OPS, config
else:
    from gdn_lab import KERNELS, OPS, config


def point(w, s, **tiles):
    return dict(warps=w, stages=s, tiles=tiles)


def variants():
    return {
        "cumsum": [point(w, 3) for w in (1, 2, 4, 8)],
        "chunk_scaled_dot_kkt": [
            point(8, 4, BK=64),
            point(8, 3, BK=32),
            point(8, 4, BK=128),
        ],
        "solve_tril": [point(w, s) for w in (4, 2, 8) for s in (3, 4, 2, 5)],
        "wy_fast": [point(4, 2), point(8, 4), point(4, 4)],
        "chunk_delta_h": [point(4, 2, BV=64), point(2, 2, BV=32), point(4, 3, BV=64)],
        "chunk_o": [
            point(4, 3, BK=32, BV=64),
            point(2, 3, BK=32, BV=32),
            point(4, 3, BK=64, BV=64),
        ],
    }


def plan():
    base = {op: choices[0] for op, choices in variants().items()}
    yield "reference", base
    yield "repeat", base
    for op, choices in variants().items():
        for c in choices[1:]:
            yield op, {**base, op: c}


def probe():
    if (
        os.listdir("/sys/class/net") != ["lo"]
        or os.getenv("RTX_LAB_GDN") != "1"
        or os.getenv("RTX_LAB_PINS")
    ):
        raise RuntimeError("requires isolated unpinned GDN lab")
    import torch
    from triton.runtime.errors import OutOfResources
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        chunk_gated_delta_rule_fwd,
    )

    tuners = {
        op: getattr(import_module(OPS + op), name).fn for op, name in KERNELS.items()
    }
    declared = {op: list(t.configs) for op, t in tuners.items()}
    if not all(
        t.run.__code__.co_filename.endswith("/gdn_lab.py") for t in tuners.values()
    ):
        raise RuntimeError("missing source guard")

    def run(inputs, params):
        for op, t in tuners.items():
            selected = [c for c in declared[op] if config(c) == params[op]]
            if len(selected) != 1 or t.cache:
                raise RuntimeError("unsupported candidate")
            t.configs = selected
        values = chunk_gated_delta_rule_fwd(**inputs)
        if any(config(t.best_config) != params[op] for op, t in tuners.items()):
            raise RuntimeError("configuration mismatch")
        return dict(
            zip(("cumsum", "output", "inverse", "state"), values[:4], strict=True)
        )

    for seed, lengths in (
        (101, [1024]),
        (102, [577, 447]),
        (103, [1024]),
        (104, [256, 768]),
    ):
        torch.manual_seed(seed)

        def rand(*dims):
            return torch.randn(*dims, device="cuda")

        def unit():
            return torch.nn.functional.normalize(
                rand(1, 1024, 16, 128), dim=-1
            ).bfloat16()

        inputs = dict(
            q=unit(),
            k=unit(),
            v=rand(1, 1024, 32, 128).bfloat16(),
            g=-torch.nn.functional.softplus(rand(1, 1024, 32) - 3),
            beta=rand(1, 1024, 32).sigmoid(),
            scale=128**-0.5,
            initial_state=rand(len(lengths), 32, 128, 128) * 0.1,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, *lengths], device="cuda").cumsum(
                0, dtype=torch.int32
            ),
        )
        _, base = next(plan())
        other = run(inputs, {**base, "solve_tril": point(2, 3)})
        for changed, params in plan():
            try:
                actual = run(inputs, params)
            except OutOfResources:
                if changed in ("reference", "repeat"):
                    raise
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            op=changed,
                            choice=params[changed],
                            unsupported=True,
                        )
                    ),
                    flush=True,
                )
                continue
            if changed == "reference":
                reference = actual
            stats = {}
            for name, x in actual.items():
                ref = reference[name]
                delta = (x.float() - ref.float()).abs()
                stats[name] = {
                    "different": (x != ref).sum().item(),
                    "different_from_two": (x != other[name]).sum().item(),
                    "n": x.numel(),
                    "max": delta.max().item(),
                }
            if changed == "repeat" and any(v["different"] for v in stats.values()):
                raise RuntimeError("reference not repeatable")
            print(
                json.dumps(
                    dict(
                        seed=seed, op=changed, choice=params.get(changed), stats=stats
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    probe()
