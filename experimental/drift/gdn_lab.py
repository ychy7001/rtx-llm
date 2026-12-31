"""Pinned GDN prefill experiment. No network or model inputs required for the probe."""

import hashlib
import json
import os
from functools import wraps
from pathlib import Path

OPS = "vllm.third_party.flash_linear_attention.ops."
KERNELS = {
    "cumsum": "chunk_local_cumsum_scalar_kernel",
    "chunk_scaled_dot_kkt": "chunk_scaled_dot_kkt_fwd_kernel",
    "solve_tril": "merge_16x16_to_64x64_inverse_kernel",
    "wy_fast": "recompute_w_u_fwd_kernel",
    "chunk_delta_h": "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    "chunk_o": "chunk_fwd_kernel_o",
}
BATCH = Path("/dev/shm/rtx-batch")
EVENTS = Path("/dev/shm/rtx-gdn")


def config(c):
    return dict(warps=c.num_warps, stages=c.num_stages, tiles=c.kwargs)


def choose(tuner, expected):
    candidates = [c for c in tuner.configs if config(c) == expected]
    if len(candidates) != 1 or tuner.cache or hasattr(tuner, "best_config"):
        raise ValueError("unknown, ambiguous or late kernel configuration")
    tuner.configs = candidates


def event(**row):
    with EVENTS.open("a") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def fingerprint(key):
    return hashlib.sha256(json.dumps(key, default=str).encode()).hexdigest()


def keyed_replay(tuner, choices):
    """Replace only the pinned Triton version's first cache lookup, never benchmark."""
    if (
        not tuner.cache_results
        or tuner.cache
        or hasattr(tuner, "best_config")
        or not choices
    ):
        raise ValueError("replay requires a fresh cache-enabled autotuner")

    def lookup(key, configs, bench_fn):
        expected = choices.get(fingerprint(key))
        candidates = [c for c in configs if config(c) == expected]
        if len(candidates) != 1 or candidates[0].pre_hook is not None:
            raise ValueError("unknown tuning key or unavailable candidate")
        tuner.cache[key] = candidates[0]
        tuner.configs_timings = {}
        return True

    tuner.check_disk_cache = lookup


def observe(module, name, pins):
    tuner = getattr(module, KERNELS[name]).fn
    if os.environ.get("RTX_LAB_KEYED") == "1":
        import triton.runtime.autotuner as triton_tuner

        if (
            hashlib.sha256(Path(triton_tuner.__file__).read_bytes()).hexdigest()
            != "119055c98dfef66a1ae8a72e4bdf44185993ee24902ced5086caa7f9de9cef16"
        ):
            raise ImportError("unexpected Triton cache API")
        keyed_replay(tuner, pins[name])
    elif name in pins:
        choose(tuner, pins[name])
    run = tuner.run
    seen = set()

    @wraps(run)
    def measured(*args, **kwargs):
        result = run(*args, **kwargs)
        # Single-config runs do not populate the Triton autotune cache.
        entries = tuner.cache.items() if tuner.cache else [(None, tuner.best_config)]
        for key, c in entries:
            mark = (key, id(c))
            if mark not in seen:
                event(
                    kind="choice",
                    op=name,
                    key=fingerprint(key) if key is not None else None,
                    **config(c),
                )
                seen.add(mark)
        return result

    tuner.run = measured


def batches(runner):
    prepare = runner.prepare_inputs

    @wraps(prepare)
    def track(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        result = prepare(
            self, scheduler_output, batch_req_state, batch_desc, num_active_loras
        )
        if BATCH.is_file():
            # CPU scheduler data only. No token IDs or tensor synchronization.
            sizes = [int(n) for n in result.num_scheduled_tokens]
            event(
                kind="batch",
                sizes=sizes,
                padded=int(result.num_tokens_after_padding),
                mode=batch_desc.cg_mode.name,
                new=len(scheduler_output.scheduled_new_reqs),
            )
        return result

    runner.prepare_inputs = track
