import unittest
from types import SimpleNamespace as NS
from experimental.drift.prefix_lab import PrefixCheck
from experimental.drift.rtx_drift import digest


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.guard = PrefixCheck()
        self.req = NS(
            req_id="ref",
            sampling_params=NS(temperature=0, seed=1),
            num_computed_tokens=0,
            prompt_token_ids=[1, 2],
            prefill_token_ids=[1, 2],
        )
        self.ref = dict(mode="reference", off_digest=digest([1, 2]))
        self.compare = dict(self.ref, mode="compare")

    def test_gate(self):
        for updates in (
            dict(num_computed_tokens=1),
            dict(prefill_token_ids=[2, 1]),
            dict(sampling_params=NS(temperature=0.1, seed=1)),
            dict(prompt_token_ids=[3, 4]),
        ):
            with self.assertRaises(ValueError):
                self.guard.admit(
                    [NS(**{**vars(self.req), **updates})], self.ref, digest
                )
        self.guard.admit([self.req], self.ref, digest)
        with self.assertRaises(ValueError):
            self.guard.admit([self.req], self.compare, digest)

    def test_mixed(self):
        self.guard.admit([self.req], self.ref, digest)
        batch = NS(
            req_ids=["decode", "ref"],
            num_draft_tokens=0,
            is_prefilling_np=[False, True],
            num_scheduled_tokens=[1, 2],
            num_computed_prefill_tokens_np=[7, 0],
            prefill_len_np=[5, 2],
            num_tokens=3,
            query_start_loc_np=[0, 1, 3],
        )
        self.assertEqual(list(self.guard.slices(batch)), [("reference", 0, 0, 1, 2)])
        with self.assertRaises(ValueError):
            list(self.guard.slices(batch))
        self.guard.reset()
        self.assertFalse(self.guard.slots)

    def test_mixed_tail(self):
        self.guard.slots = {"prompt": ("compare", 3, 6560)}
        self.guard.length = 6746
        batch = NS(
            req_ids=["decode", "prompt"],
            num_draft_tokens=0,
            is_prefilling_np=[False, True],
            num_scheduled_tokens=[1, 186],
            num_computed_prefill_tokens_np=[6746, 6560],
            prefill_len_np=[6746, 6746],
            query_start_loc_np=[0, 1, 187],
            num_tokens=187,
            num_tokens_after_padding=192,
        )
        self.assertEqual(
            list(self.guard.selected(batch, [6559, 6560, 6745])),
            [("compare", 3, 6560, 1), ("compare", 3, 6745, 186)],
        )
