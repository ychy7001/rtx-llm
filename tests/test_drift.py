import unittest
from array import array
from types import SimpleNamespace as NS
from unittest.mock import patch
from experimental.drift import rtx_drift as d


class DriftTests(unittest.TestCase):
    def test_pin(self):
        configs = [
            NS(num_warps=w, num_stages=s, kwargs={})
            for w in (2, 4, 8)
            for s in (2, 3, 4, 5)
        ]
        tuner = NS(configs=configs, cache={}, run=lambda: None)
        module = NS(**{d.MERGE: NS(fn=tuner)})
        with self.assertRaises(ValueError):
            d.pin(module, 8)
        d.pin(module, 4)
        self.assertEqual(tuner.configs, [configs[5]])
        tuner.cache["started"] = True
        with self.assertRaises(ValueError):
            d.pin(module, 4)

    def test_gate(self):
        params = NS(
            seed=4,
            max_tokens=128,
            temperature=0,
            top_p=1,
            top_k=0,
            min_p=0,
            presence_penalty=0,
            frequency_penalty=0,
            repetition_penalty=1,
            structured_outputs=None,
        )
        req = NS(
            sampling_params=params,
            req_id="example",
            num_computed_tokens=0,
            prompt_token_ids=array("i", [7]),
            prefill_token_ids=[7],
        )
        control = dict(trace=True, off_digest=d.digest([7]), nonce="3a" * 32)
        with patch.object(d, "emit") as emit:
            self.assertEqual(d.begin(req, control)[2], 0)
            self.assertNotIn("nonce", emit.call_args.args[0])
            with self.assertRaises(ValueError):
                d.begin(req, {**control, "nonce": ""})
            with self.assertRaises(ValueError):
                d.begin(NS(**{**vars(req), "prefill_token_ids": [5]}), control)
            with self.assertRaises(ValueError):
                d.begin(req, {**control, "off_digest": "bad"})
            params.temperature = 0.7
            with self.assertRaises(ValueError):
                d.begin(req, control)
            self.assertIsNone(d.begin(req, {**control, "trace": False}))

    def test_no_token_or_output_mutation(self):
        class Runner:
            def add_requests(self, scheduler_output):
                return 1

        class Sampler:
            def __call__(self, logits, input_batch):
                return result

        class Scalar:
            def __init__(self, v):
                self.v = v

            def item(self):
                return self.v

        result = NS(num_sampled=Scalar(0), sampled_token_ids=Scalar(17))
        batch = NS(req_ids=["x"], num_draft_tokens=0)
        logits = [NS(topk=lambda k: (NS(tolist=lambda: [3.5, 3.0]), [Scalar(17)]))]
        d.wire(Runner, Sampler)
        sampler = Sampler()
        with patch.object(d, "emit") as emit:
            self.assertIs(sampler(logits, batch), result)
            sampler._rtx_trace = ("x", bytes(range(32)), 0)
            self.assertIs(sampler(logits, batch), result)
            emit.assert_not_called()
            result.num_sampled.v = 1
            self.assertIs(sampler(logits, batch), result)
            row = emit.call_args.args[0]
            self.assertEqual(set(row), {"kind", "step", "label", "peak", "gap", "top1"})
            self.assertEqual(row["gap"], 0.5)
            self.assertTrue(row["top1"])
            with self.assertRaises(ValueError):
                sampler(logits, NS(req_ids=["other"]))
