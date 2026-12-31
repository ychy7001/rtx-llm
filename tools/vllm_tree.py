"""Hash paths and file contents under an unpacked vllm/ package, excluding bytecode."""

import hashlib
import json
from pathlib import Path
import sys


def fingerprint(root):
    if root.is_symlink() or not (root / "__init__.py").is_file():
        raise ValueError("expected the vllm package root")
    entries = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("unexpected symlink")
        if not path.is_file() or path.suffix == ".pyc":
            continue
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        entries[path.relative_to(root).as_posix()] = h.hexdigest()
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return dict(
        files=len(entries),
        python=sum(n.endswith(".py") for n in entries),
        so=sum(n.endswith(".so") for n in entries),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


if __name__ == "__main__":
    print(json.dumps(fingerprint(Path(sys.argv[1]))))
