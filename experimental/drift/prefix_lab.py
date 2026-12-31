"""Compare final model activations for allowlisted synthetic prompt positions only."""

import json
from functools import wraps
from pathlib import Path

GATE = Path("/dev/shm/rtx-prefill")


class PrefixCheck:
    def __init__(self):
        self.reset()

    def reset(self):
        self.reference = None
        self.length = 0
        self.digest = None
        self.filled = 0
        self.slots = {}

    def admit(self, requests, spec, digest):
        mode = spec["mode"]
        key = spec["off_digest"]
        if mode == "reference":
            if len(requests) != 1:
                raise ValueError("one serial reference required")
            self.reset()
        elif mode != "compare" or self.digest != key or self.filled != self.length:
            raise ValueError("missing matching reference")

        for req in requests:
            ids = req.prompt_token_ids
            if (
                not ids
                or req.num_computed_tokens
                or req.sampling_params.temperature != 0
                or req.sampling_params.seed is None
                or digest(ids) != key
                or digest(req.prefill_token_ids) != key
                or req.req_id in self.slots
            ):
                raise ValueError("unexpected synthetic prompt")
            self.digest = key
            self.length = len(ids)
            self.slots[req.req_id] = (mode, len(self.slots), 0)

    def slices(self, batch):
        if batch.num_draft_tokens:
            raise ValueError("speculative decoding unsupported")
        for i, rid in enumerate(batch.req_ids):
            if not batch.is_prefilling_np[i]:
                continue
            mode, slot, start = self.slots[rid]
            n = int(batch.num_scheduled_tokens[i])
            if (
                start != int(batch.num_computed_prefill_tokens_np[i])
                or int(batch.prefill_len_np[i]) != self.length
                or n <= 0
                or start + n > self.length
            ):
                raise ValueError("not a contiguous prompt slice")
            left = int(batch.query_start_loc_np[i])
            if left < 0 or left + n > batch.num_tokens:
                raise ValueError("invalid batch offset")
            self.slots[rid] = (mode, slot, start + n)
            yield mode, slot, start, left, n

    def selected(self, batch, positions):
        """Translate prompt-relative positions, skipping decode and padding."""
        for mode, slot, start, left, n in self.slices(batch):
            for pos in positions:
                if start <= pos < start + n:
                    yield mode, slot, pos, left + pos - start

    def compare(self, state, event):
        batch = state.input_batch
        if not batch.has_prefill:
            return
        hidden = state.hidden_states
        for mode, slot, start, left, n in self.slices(batch):
            x = hidden[left : left + n]
            if x.ndim != 2 or x.shape[0] != n:
                raise ValueError("unexpected model output")
            if mode == "reference":
                if start == 0:
                    self.reference = x.new_empty((self.length, x.shape[1]))
                self.reference[start : start + n].copy_(x)
                self.filled = start + n
                continue
            # Never export activations. Only compare prompt rows before sampling.
            counts = (self.reference[start : start + n] != x).sum(dim=1).tolist()
            first = next((start + j for j, c in enumerate(counts) if c), None)
            event(
                kind="prefix",
                slot=slot,
                start=start,
                n=n,
                offset=left,
                first=first,
                changed=sum(c > 0 for c in counts),
                elements=sum(counts),
                last=counts[-1],
                width=x.shape[1],
            )


def install(runner, event, digest):
    guard = PrefixCheck()
    add = runner.add_requests
    sample = runner.sample_tokens

    @wraps(add)
    def admit(self, scheduler_output):
        requests = scheduler_output.scheduled_new_reqs
        if requests:
            if GATE.is_file():
                guard.admit(requests, json.loads(GATE.read_bytes()), digest)
            else:
                guard.reset()
        return add(self, scheduler_output)

    @wraps(sample)
    def check(self, *args, **kwargs):
        if guard.slots and self.execute_model_state is not None:
            import torch

            with torch.inference_mode():
                guard.compare(self.execute_model_state, event)
        return sample(self, *args, **kwargs)

    runner.add_requests = admit
    runner.sample_tokens = check
