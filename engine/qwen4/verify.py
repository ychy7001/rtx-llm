"""Offline checks for the assembled candidate, run with its own interpreter."""

from importlib import metadata
import hashlib
import json
from pathlib import Path
import re
import sys

from vllm_tree import fingerprint


def normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def check():
    root = Path(__file__).parent
    ref = json.loads((root / "qwen4-environment.json").read_bytes())
    pin = json.loads((root / "qwen4-replay.lock.json").read_bytes())
    expected = {normalized(k): v for k, v in ref["distributions"].items()}
    actual = {}
    for dist in metadata.distributions():
        key = normalized(dist.name)
        if key in actual:
            raise ValueError(f"duplicate distribution: {key}")
        actual[key] = dist.version
    if actual != expected:
        raise ValueError(f"distribution drift: {actual.items() ^ expected.items()}")
    if sys.version.split()[0] != ref["python"]:
        raise ValueError("unexpected Python version")

    import meteorjson
    import orjson
    import torch
    import vllm
    import vllm.v1.structured_output.backend_xgrammar  # noqa: F401
    import xgrammar

    if torch.version.cuda != "13.0" or orjson is not meteorjson:
        raise ValueError("wrong torch CUDA build or JSON encoder")
    package = fingerprint(Path(vllm.__file__).parent)
    if package != pin["package"]:
        raise ValueError(f"vLLM package drift: {package}")
    xg = Path(xgrammar.__file__).parent
    template = xg / "builtin_structural_tag.py"
    digest = pin["xgrammar"]["outputs"]["python/xgrammar/builtin_structural_tag.py"]
    if hashlib.sha256(template.read_bytes()).hexdigest() != digest:
        raise ValueError("xgrammar structural tags changed")
    lib = xg / "libxgrammar_bindings.so"
    if str(lib) not in Path("/proc/self/maps").read_text().split():
        raise ValueError("rebuilt xgrammar bindings are not mapped")
    print(
        json.dumps(
            dict(
                vllm=package,
                distributions=len(actual),
                torch=torch.__version__,
                xgrammar_so=hashlib.sha256(lib.read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    check()
