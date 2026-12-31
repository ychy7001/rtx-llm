import unittest

from experimental.drift.flow_lab import layout, summary


class FlowTests(unittest.TestCase):
    def test_decode_prefix_removed_once(self):
        layout(
            [("compare", 2, 0, 0, 422), ("compare", 1, 6144, 422, 602)], [0, 422, 1024]
        )
        layout([("compare", 3, 422, 1, 1023)], [0, 1023])
        layout([("compare", 5, 0, 6, 252), ("compare", 6, 0, 258, 766)], [0, 252, 1018])

    def test_misaligned_slices_rejected(self):
        parts = [("compare", 2, 0, 1, 422), ("compare", 1, 6144, 423, 601)]
        for bounds in ([0, 422], [0, 423, 1023], [1, 423, 1024], [0, 422, 1024]):
            with self.assertRaises(ValueError):
                layout(parts, bounds)
        with self.assertRaises(ValueError):
            layout([parts[0], ("compare", 1, 6144, 422, 601)], [0, 422, 1023])
        with self.assertRaises(ValueError):
            layout([], [0])

    def test_first_position_in_prompt(self):
        self.assertEqual(
            summary(6144, [0, 4, 1, 0]), dict(changed=2, elements=5, first=6145, last=0)
        )
        self.assertEqual(
            summary(0, [0, 0]), dict(changed=0, elements=0, first=None, last=0)
        )
