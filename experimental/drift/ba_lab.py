"""Isolate one BF16 projection in a pinned, single-device Qwen4 lab."""

import hashlib
from functools import wraps
from pathlib import Path

# Existing 49..160 row, N=64 preset. At 1024 rows: 128 of 1024 counter slots.
CONFIG = (16, 32, 128, 4, 4, 3)


def backend():
    from vllm.model_executor.layers import linear, hq_small_linear

    for module, expected in (
        (linear, "12209a4c611058c57ec0d3f09644983017d7c3be85313ff2e321b6811c1300b8"),
        (
            hq_small_linear,
            "83bd1a48e948d589a63df05497766ea93daf4b52773534e699d6c510d6ef902e",
        ),
    ):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ImportError("unexpected projection backend")
    if not linear._HQ_SMALL_LINEAR or linear.envs.VLLM_BATCH_INVARIANT:
        raise RuntimeError("unexpected baseline dispatch")
    return linear.UnquantizedLinearMethod, hq_small_linear


def bind(proj, index, mode, method, small, dtype, event):
    if type(proj.quant_method) is not method or mode not in ("base", "fixed"):
        raise ValueError("unsupported BA experiment")
    original = proj.quant_method.apply
    seen = set()

    def apply(layer, x, bias=None):
        w = layer.weight
        if (
            layer is not proj
            or bias is not None
            or w.shape != (64, 2048)
            or x.ndim != 2
            or x.shape[1] != 2048
            or not 1 <= x.shape[0] <= 1024
            or x.dtype != dtype
            or w.dtype != dtype
            or not x.is_cuda
            or x.device != w.device
            or x.stride(1) != 1
            or w.stride(1) != 1
        ):
            raise ValueError("unsupported BA input")
        result = (
            small._impl_mid(x, w, None, CONFIG)
            if mode == "fixed"
            else original(layer, x, bias)
        )
        if x.shape[0] not in seen:
            seen.add(x.shape[0])
            event(kind="ba", layer=index, rows=x.shape[0], mode=mode)
        return result

    proj.quant_method.apply = apply


def install(cls, mode):
    import torch
    from gdn_lab import event

    method, small = backend()
    init = cls.__init__

    @wraps(init)
    def attach(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if self.layer_type == "linear_attention":
            bind(
                self.linear_attn.in_proj_ba,
                self.layer_idx,
                mode,
                method,
                small,
                torch.bfloat16,
                event,
            )

    cls.__init__ = attach
