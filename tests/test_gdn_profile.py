import unittest
from experimental.drift.gdn_profile import profile
from experimental.drift.gdn_sweep import plan


class ProfileTests(unittest.TestCase):
    def setUp(self):
        _, self.pins = next(plan())
        self.events = [
            dict(kind="choice", op=name, **c) for name, c in self.pins.items()
        ]

    def test_export(self):
        repeated = [
            *self.events,
            dict(kind="batch"),
            dict(self.events[0], key="another"),
        ]
        self.assertEqual(profile(repeated), self.pins)

    def test_reject(self):
        with self.assertRaises(ValueError):
            profile(self.events[1:])
        for edits in (
            dict(warps=8),
            dict(tiles={"bad": 1}),
            dict(stages=False),
            dict(op="unknown"),
        ):
            with self.assertRaises(ValueError):
                profile([*self.events, {**self.events[0], **edits}])
