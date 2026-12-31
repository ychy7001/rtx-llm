"""Offline Qwen4 input and optional assembled vision tree verification."""

import argparse
import hashlib
import json
import os
from pathlib import Path

if __package__:
    from .check_delivery import validate_lock, unique
else:
    from check_delivery import validate_lock, unique

MODELS = Path(__file__).resolve().parents[1] / "models/qwen4"


def entries(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"expected a real directory: {root}")
    for child in root.iterdir():
        if child.is_symlink() or not child.is_dir():
            yield child
        else:
            yield from entries(child)


def check_tree(root, files, links=None):
    links = links or {}
    remaining = set(files) | set(links)
    for path in entries(root):
        name = path.relative_to(root).as_posix()
        if name not in remaining:
            raise ValueError(f"unexpected file: {name}")
        remaining.remove(name)
        if name in links:
            if not path.is_symlink() or os.readlink(path) != links[name]:
                raise ValueError(f"wrong container link: {name}")
        else:
            verify_file(path, files[name])
    if remaining:
        raise ValueError(f"missing: {sorted(remaining)}")


def verify_file(path, spec):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path.name}")
    size = path.stat().st_size
    if size != spec.get("bytes", size):
        raise ValueError(f"wrong length: {path.name}")
    if "sha256" in spec:
        digest = hashlib.sha256()
        expected = spec["sha256"]
    else:
        # Small upstream files are pinned by Git object identity, including header.
        digest = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        expected = spec["gitBlob"]
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"checksum mismatch: {path.name}")


def verify(staging, vision=None):
    lock = json.loads(
        (MODELS / "inputs.lock.json").read_bytes(), object_pairs_hook=unique
    )
    validate_lock(lock)
    files = {f["name"]: f for f in lock["files"]}
    check_tree(staging / "text", files)
    raw = lock["vision"]
    verify_file(staging / "vision.raw", dict(raw, bytes=raw["last"] - raw["first"] + 1))
    if vision is not None:
        assembled = json.loads(
            (MODELS / "assembly.json").read_bytes(), object_pairs_hook=unique
        )
        if set(assembled) != {"model.safetensors.index.json", "vision.safetensors"}:
            raise ValueError("invalid assembly lock")
        links = {
            n: "/models/text/" + n
            for n in files
            if n not in assembled and n != ".gitattributes"
        }
        check_tree(vision, {n: {"sha256": s} for n, s in assembled.items()}, links)
    return {
        "text_files": len(files),
        "raw_verified": True,
        "assembly_verified": vision is not None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("staging", type=Path)
    cli.add_argument("--vision", type=Path)
    args = cli.parse_args()
    try:
        print(json.dumps(verify(args.staging, args.vision)))
    except (OSError, ValueError, KeyError) as exc:
        cli.error(str(exc))
