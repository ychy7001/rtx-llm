"""Explicit, loopback-only opt-in. Bind as a separate PYTHONPATH in a scratch container."""

import importlib.machinery
import os
import sys


class Watch:
    merge = "vllm.third_party.flash_linear_attention.ops.solve_tril"
    runner = "vllm.v1.worker.gpu.model_runner"
    sampler = "vllm.v1.worker.gpu.sample.sampler"
    hashes = {
        merge: "a3cb75fc5b20ef2b1222201cd91f350b5db6a82efa53c9b1a76ae2907ba4e81b",
        runner: "b070efb3cd876eec8505e6cde12fc7d2f465573fb4099a48e6b18a45e183c494",
        sampler: "22ced904d9307e072991d7120eebf675e9a2c25df0ac42c05cb42e25652ca29c",
    }

    @classmethod
    def find_spec(cls, name, path, target=None):
        if name not in cls.hashes:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        original = spec.loader.exec_module

        def execute(module):
            from rtx_drift import pin, wire
            import hashlib
            from pathlib import Path

            if (
                hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
                != cls.hashes[name]
            ):
                raise ImportError("unrecognized engine source")
            original(module)
            if name == cls.merge:
                pin(module, int(os.environ["RTX_LAB_WARPS"]))
            elif name == cls.runner:
                if module.Sampler is not sys.modules[cls.sampler].Sampler:
                    raise ImportError("unexpected sampler")
                wire(module.GPUModelRunner, module.Sampler)

        spec.loader.exec_module = execute
        return spec


if os.environ.get("RTX_LAB_WARPS") in ("2", "4") and os.listdir("/sys/class/net") == [
    "lo"
]:
    sys.meta_path.insert(0, Watch)
