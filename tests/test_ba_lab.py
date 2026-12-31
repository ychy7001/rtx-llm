import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from experimental.drift.ba_lab import CONFIG, bind


class Method:
    def apply(self, layer, x, bias=None):
        return "original"


def tensor(*shape):
    return NS(
        shape=shape,
        ndim=len(shape),
        is_cuda=True,
        device=0,
        stride=lambda i: 1,
        dtype="bf16",
    )


class BAComparisonTests(unittest.TestCase):
    def setUp(self):
        self.proj = NS(weight=tensor(64, 2048), quant_method=Method())
        self.small = Mock()
        self.event = Mock()

    def attach(self, mode):
        bind(self.proj, 4, mode, Method, self.small, "bf16", self.event)
        return self.proj.quant_method.apply

    def test_observe_original(self):
        x = tensor(640, 2048)
        self.assertEqual(self.attach("base")(self.proj, x), "original")
        self.small._impl_mid.assert_not_called()
        self.event.assert_called_once_with(kind="ba", layer=4, mode="base", rows=640)

    def test_fixed_only_on_selected_projection(self):
        apply = self.attach("fixed")
        other = NS(weight=self.proj.weight, quant_method=Method())
        for rows in (1, 640, 1024, 640):
            x = tensor(rows, 2048)
            self.assertIs(apply(self.proj, x), self.small._impl_mid.return_value)
            self.small._impl_mid.assert_called_with(x, self.proj.weight, None, CONFIG)
            self.assertEqual(other.quant_method.apply(other, x), "original")
        self.assertEqual(self.event.call_count, 3)
        with self.assertRaises(ValueError):
            apply(other, x)

    def test_invalid_input_stops_without_fallback(self):
        apply = self.attach("fixed")
        for shape in [(0, 2048), (1025, 2048), (1, 1, 2048), (32, 4096)]:
            with self.assertRaises(ValueError):
                apply(self.proj, tensor(*shape))
        for key, value in dict(
            dtype="int8", device=1, is_cuda=False, stride=lambda i: 2
        ).items():
            x = tensor(640, 2048)
            setattr(x, key, value)
            with self.assertRaises(ValueError):
                apply(self.proj, x)
        with self.assertRaises(ValueError):
            apply(self.proj, tensor(640, 2048), bias=object())
        self.proj.weight = tensor(128, 2048)
        with self.assertRaises(ValueError):
            apply(self.proj, tensor(640, 2048))
        self.event.assert_not_called()
        self.small._impl_mid.assert_not_called()

    def test_wrong_method_or_mode(self):
        with self.assertRaises(ValueError):
            self.attach("auto")
        self.proj.quant_method = object()
        with self.assertRaises(ValueError):
            self.attach("fixed")
