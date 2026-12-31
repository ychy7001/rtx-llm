"""Explicit, loopback-only opt-in. Bind as a separate PYTHONPATH in a scratch container."""

import importlib.machinery
import os
import sys


class Watch:
    model = "vllm.models.qwen4_exp.nvidia.model"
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
            if name == cls.model:
                from layer_lab import decoder

                decoder(module.Qwen4ExpDecoderLayer)
                if "RTX_LAB_BA" in os.environ:
                    from ba_lab import install

                    install(module.Qwen4ExpDecoderLayer, os.environ["RTX_LAB_BA"])
                    if os.environ.get("RTX_LAB_FLOW") == "1":
                        import flow_lab

                        flow_lab.decoder(module.Qwen4ExpDecoderLayer)
            elif name in cls.gdn:
                from gdn_lab import observe

                observe(module, cls.gdn[name], cls.pins)
            elif name == cls.merge:
                pin(module, int(os.environ["RTX_LAB_WARPS"]))
            elif name == cls.runner:
                if module.Sampler is not sys.modules[cls.sampler].Sampler:
                    raise ImportError("unexpected sampler")
                wire(module.GPUModelRunner, module.Sampler)
                if cls.gdn:
                    from gdn_lab import batches

                    batches(module.GPUModelRunner)
                    if os.environ.get("RTX_LAB_PREFIX") == "1":
                        from prefix_lab import install
                        from rtx_drift import digest
                        from gdn_lab import event

                        install(module.GPUModelRunner, event, digest)
                    if os.environ.get("RTX_LAB_LAYERS") == "1":
                        from layer_lab import runner

                        runner(module.GPUModelRunner)
                        if os.environ.get("RTX_LAB_FLOW") == "1":
                            import flow_lab

                            flow_lab.runner(module.GPUModelRunner)

        spec.loader.exec_module = execute
        return spec


Watch.gdn = {}
if "RTX_LAB_FLOW" in os.environ and (
    os.environ["RTX_LAB_FLOW"] != "1" or "RTX_LAB_BA" not in os.environ
):
    raise SystemExit("flow experiment requires isolated BA comparison")
if "RTX_LAB_BA" in os.environ and not (
    os.listdir("/sys/class/net") == ["lo"]
    and os.environ.get("RTX_LAB_GDN") == "1"
    and os.environ.get("RTX_LAB_LAYERS") == "1"
    and os.environ.get("RTX_LAB_KEYED") == "1"
    and os.environ["RTX_LAB_BA"] in ("base", "fixed")
):
    raise SystemExit("BA experiment requires isolated keyed layer comparison")
if os.listdir("/sys/class/net") == ["lo"]:
    if os.environ.get("RTX_LAB_GDN") == "1":
        import json
        from gdn_lab import KERNELS, OPS

        Watch.gdn = {OPS + op: op for op in KERNELS}
        if os.environ.get("RTX_LAB_LAYERS") == "1":
            Watch.hashes[Watch.model] = (
                "27b1c08e0a6785705568de35259e514885377420081763c0f78f9190f3ccb408"
            )
        Watch.hashes.update(
            {
                OPS + op: checksum
                for op, checksum in {
                    "cumsum": "00112b60f4e51ae1f8ee6aa4ce4b3f31fabfad6900e5381c2e205bf69702cb4d",
                    "chunk_o": "9b8476c16ac6fff9f0a99cac01e540f893bb1cc6cfa48347182386e399ab2133",
                    "chunk_scaled_dot_kkt": "7c6adf5354b568b359726441b2846aa84484e1b2f59c052bd3932ddbd31d7fab",
                    "wy_fast": "e2becd3f207282e75f63a3fb3c69e2c865dfa66c35aa5c23997392bdaa97fc61",
                    "chunk_delta_h": "a481a3184955abbb5abacd88307fc7664e77f6816119aa8a2e14555b9f8df3bb",
                }.items()
            }
        )
        if "RTX_LAB_WARPS" in os.environ:
            raise SystemExit("choose only one drift experiment")
        try:
            Watch.pins = json.loads(os.environ.get("RTX_LAB_PINS", "{}"))
        except json.JSONDecodeError:
            raise SystemExit("invalid GDN configuration") from None
        if not isinstance(Watch.pins, dict) or Watch.pins.keys() - KERNELS.keys():
            raise SystemExit("invalid GDN configuration")
        if (
            os.environ.get("RTX_LAB_KEYED") == "1"
            and Watch.pins.keys() != KERNELS.keys()
        ):
            raise SystemExit("missing keyed kernel configuration")
        sys.meta_path.insert(0, Watch)
    elif os.environ.get("RTX_LAB_WARPS") in ("2", "4"):
        sys.meta_path.insert(0, Watch)
