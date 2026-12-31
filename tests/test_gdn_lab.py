import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from experimental.drift import gdn_lab as lab, gdn_sweep as sweep


class GDNTests(unittest.TestCase):
    def test_design(self):
        ref, repeat, *runs = list(sweep.plan())
        self.assertEqual(ref[1], repeat[1])
        self.assertEqual(set(ref[1]), set(lab.KERNELS))
        self.assertEqual(len(runs), 22)
        for op, settings in runs:
            self.assertEqual([k for k, v in settings.items() if v != ref[1][k]], [op])

    def test_observe(self):
        c = NS(num_warps=2, num_stages=3, kwargs={})
        t = NS(configs=[c], cache={}, run=lambda: 42)
        m = NS(**{lab.KERNELS["cumsum"]: NS(fn=t)})
        with self.assertRaises(ValueError):
            lab.choose(t, sweep.point(4, 3))
        lab.observe(m, "cumsum", {"cumsum": lab.config(c)})
        t.best_config = c
        with patch.object(lab, "event") as event:
            self.assertEqual(t.run(), 42)
            t.run()
            event.assert_called_once_with(
                kind="choice", op="cumsum", key=None, **lab.config(c)
            )
            t.cache[(1, "torch.bfloat16")] = c
            t.run()
            self.assertEqual(event.call_count, 2)
            self.assertEqual(len(event.call_args.kwargs["key"]), 64)
        with self.assertRaises(ValueError):
            lab.choose(t, lab.config(c))

    def test_batch_gate(self):
        result = NS(num_scheduled_tokens=[1, 5], num_tokens_after_padding=8)

        class Runner:
            def prepare_inputs(self, *args):
                return result

        lab.batches(Runner)
        run = Runner().prepare_inputs
        args = (
            NS(scheduled_new_reqs=["private"]),
            None,
            NS(cg_mode=NS(name="FULL")),
            0,
        )
        with patch.object(lab, "event") as send, patch.object(lab, "BATCH") as gate:
            gate.is_file.return_value = False
            self.assertIs(run(*args), result)
            send.assert_not_called()
            gate.is_file.return_value = True
            self.assertIs(run(*args), result)
            send.assert_called_once_with(
                kind="batch", sizes=[1, 5], padded=8, mode="FULL", new=1
            )
