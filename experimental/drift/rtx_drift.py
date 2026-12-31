"""Isolated SM86 experiment only. Never import this in a deployed service."""

import hashlib
import json
import math
from array import array
from pathlib import Path
from functools import wraps

ROOT = Path("/dev/shm")
CONTROL = ROOT / "rtx-control"
OUTPUT = ROOT / "rtx-observation"
MERGE = "merge_16x16_to_64x64_inverse_kernel"
MAX_STEPS = 32


def digest(value):
    # TokenBuffer is typed as a list but is an array at runtime.
    if isinstance(value, array):
        value = value.tolist()
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def emit(row):
    with OUTPUT.open("a") as f:
        f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def pin(module, warps):
    """Select a *declared* variant before warmup and graph capture."""
    tuner = getattr(module, MERGE).fn
    choices = [
        c
        for c in tuner.configs
        if c.num_warps == warps and c.num_stages == 3 and not c.kwargs
    ]
    if (
        warps not in (2, 4)
        or len(choices) != 1
        or tuner.cache
        or hasattr(tuner, "best_config")
    ):
        raise ValueError("unexpected Triton tuner or already launched")
    tuner.configs = choices
    launch = tuner.run

    @wraps(launch)
    def measured(*args, **kwargs):
        result = launch(*args, **kwargs)
        if tuner.best_config is not choices[0]:
            raise ValueError("unexpected inverse configuration")
        import torch

        graph = torch.cuda.is_current_stream_capturing()
        if graph not in seen:
            emit(
                dict(kind="kernel", warps=warps, stages=3, graph=graph, bt=kwargs["BT"])
            )
            seen.add(graph)
        return result

    seen = set()
    tuner.run = measured


def begin(req, control):
    params = req.sampling_params
    ids = req.prompt_token_ids
    if params is None or ids is None or req.num_computed_tokens or params.seed is None:
        raise ValueError("expected a fresh seeded token request")
    prompt = digest(ids)
    prefill = digest(req.prefill_token_ids)
    tag = getattr(params.structured_outputs, "structural_tag", None)
    values = {
        k: getattr(params, k)
        for k in (
            "seed",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
        )
    }
    emit(
        dict(
            kind="input",
            prompt=prompt,
            prefill=prefill,
            n=len(ids),
            grammar=digest(tag),
            **values,
        )
    )
    if not control["trace"]:
        return None
    if prompt != control["off_digest"] or params.temperature != 0 or prefill != prompt:
        raise ValueError("step probes require allowlisted off/greedy synthetic prompts")
    nonce = bytes.fromhex(control["nonce"])
    if len(nonce) != 32:
        raise ValueError("expected a 32-byte experiment key")
    return (req.req_id, nonce, 0)


def wire(runner, sampler):
    add = runner.add_requests
    sample = sampler.__call__

    @wraps(add)
    def accept(self, scheduler_output):
        result = add(self, scheduler_output)
        requests = scheduler_output.scheduled_new_reqs
        if requests and self.sampler is not None:
            self.sampler._rtx_trace = None
            if CONTROL.is_file():
                if len(requests) != 1:
                    raise ValueError("single isolated probe required")
                self.sampler._rtx_trace = begin(
                    requests[0], json.loads(CONTROL.read_bytes())
                )
        return result

    @wraps(sample)
    def record(self, logits, input_batch):
        result = sample(self, logits, input_batch)
        trace = getattr(self, "_rtx_trace", None)
        if trace is None:
            return result
        rid, nonce, step = trace
        if input_batch.req_ids != [rid] or input_batch.num_draft_tokens:
            raise ValueError("unexpected batch")
        # Chunked prefill returns a dummy token. Only count accepted decode steps.
        if result.num_sampled.item() == 0:
            return result
        token = int(result.sampled_token_ids.item())
        top, indices = logits[0].topk(2)
        x, y = top.tolist()
        # One-experiment labels are compared in memory and never retained by the driver.
        label = hashlib.blake2b(
            token.to_bytes(4, "little"), key=nonce, digest_size=16
        ).hexdigest()
        emit(
            dict(
                kind="step",
                step=step,
                label=label,
                peak=x if math.isfinite(x) else None,
                gap=x - y if math.isfinite(x - y) else None,
                top1=token == indices[0].item(),
            )
        )
        self._rtx_trace = (rid, nonce, step + 1) if step + 1 < MAX_STEPS else None
        return result

    runner.add_requests = accept
    sampler.__call__ = record
