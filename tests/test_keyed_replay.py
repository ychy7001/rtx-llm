import unittest
from types import SimpleNamespace as NS
from experimental.drift.gdn_profile import profile
from experimental.drift.gdn_sweep import plan
from experimental.drift.gdn_lab import fingerprint, keyed_replay


class ReplayTests(unittest.TestCase):
    def test_two_keys(self):
        _, pins = next(plan())
        a = (32, "torch.bfloat16")
        b = (32, "torch.int8")
        rows = [
            dict(kind="choice", op=name, key=fingerprint(a), **c)
            for name, c in pins.items()
        ]
        with self.assertRaises(ValueError):
            profile(rows + [dict(rows[0], key=None)], keyed=True)
        with self.assertRaises(ValueError):
            profile(rows + [dict(rows[0], warps=32)], keyed=True)
        rows.append(dict(rows[0], key=fingerprint(b), warps=2))
        t = NS(cache={}, cache_results=True)
        keyed_replay(t, profile(rows, keyed=True)["cumsum"])
        choices = [
            NS(num_warps=n, num_stages=3, kwargs={}, pre_hook=None) for n in (1, 2)
        ]
        for key in (a, b):
            self.assertTrue(t.check_disk_cache(key, choices, self.fail))
        self.assertIs(t.cache[a], choices[0])
        self.assertIs(t.cache[b], choices[1])
        with self.assertRaises(ValueError):
            t.check_disk_cache((32, "new"), choices, self.fail)
        with self.assertRaises(ValueError):
            t.check_disk_cache(b, choices[:1], self.fail)
        with self.assertRaises(ValueError):
            keyed_replay(t, {"x": 1})
        self.assertEqual(len(t.cache), 2)
