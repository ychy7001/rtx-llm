"""Prepare a fresh, offline-buildable Linux amd64 context. Never start a service."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

if __package__:
    from . import replay_qwen4 as engine
else:
    import replay_qwen4 as engine

RECIPE = engine.ROOT / "engine/qwen4"


def export(repo, commit, dest, *paths):
    data = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", repo, "archive", commit, *paths]
    )
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(dest, filter="data")


def sources(hq, xg, pin, dest):
    export(hq, pin["hyperqwen"], dest / "app", "LICENSE", "qwen4", "qwen3.8/xgrammar")
    info = pin["xgrammar"]
    src = dest / "src"
    export(xg, info["commit"], src)
    tree = subprocess.check_output(
        ["git", "--no-replace-objects", "-C", xg, "ls-tree", "-r", info["commit"]],
        text=True,
    )
    links = {}
    for row in tree.splitlines():
        if row.startswith("160000 commit "):
            left, path = row.split("\t")
            links[path] = left.split()[-1]
    engine.require(
        set(links)
        == {"3rdparty/" + name for name in ("cpptrace", "dlpack", "googletest")},
        "xgrammar gitlinks changed",
    )
    for path, commit in links.items():
        export(xg / path, commit, src / path)
    with tempfile.TemporaryDirectory() as tmp:
        patched = Path(tmp)
        engine.replay_xgrammar(hq, xg, pin, patched)
        for path in info["outputs"]:
            shutil.copyfile(patched / path, src / path)


def debs(directory, dest):
    dest.mkdir()
    for row in (RECIPE / "debs.sha256").read_text().splitlines():
        expected, name = row.split()
        engine.require(
            Path(name).name == name and name.endswith(".deb"), "bad deb name"
        )
        target = dest / name
        shutil.copyfile(directory / name, target)
        with target.open("rb") as f:
            engine.require(
                hashlib.file_digest(f, "sha256").hexdigest() == expected,
                f"wrong deb: {name}",
            )


def wheelhouse(directory, dest):
    dest.mkdir()
    hashes = {}
    for lock in ("runtime.lock", "build.lock"):
        for row in (RECIPE / lock).read_text().splitlines():
            package, *options = row.split()
            for option in options:
                hashes[option.removeprefix("--hash=sha256:")] = package
    needed = set(hashes.values())
    for wheel in directory.glob("*.whl"):
        with wheel.open("rb") as f:
            package = hashes.get(hashlib.file_digest(f, "sha256").hexdigest())
        engine.require(package in needed, f"unknown or duplicate wheel: {wheel.name}")
        needed.remove(package)
        shutil.copyfile(wheel, dest / wheel.name)
    engine.require(not needed, f"missing wheels: {sorted(needed)}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("hyperqwen", "xgrammar", "wheel", "debs", "wheelhouse", "dest"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    pin = json.loads(engine.PIN.read_bytes())
    engine.require(
        args.wheel.name == pin["wheel"] and args.wheel.is_file(), "wrong wheel"
    )
    dest = args.dest.resolve()
    dest.mkdir(mode=0o700)
    debs(args.debs, dest / "debs")
    wheel = dest / args.wheel.name
    shutil.copyfile(args.wheel, wheel)
    engine.replay(pin, args.hyperqwen, wheel, None, stage=dest / "patched")
    sources(args.hyperqwen, args.xgrammar, pin, dest)
    wheelhouse(args.wheelhouse, dest / "wheelhouse")
    for name in ("qwen4-replay.lock.json", "qwen4-environment.json"):
        shutil.copyfile(engine.PIN.parent / name, dest / name)
    shutil.copyfile(engine.ROOT / "tools/vllm_tree.py", dest / "vllm_tree.py")
    for name in (
        "verify.py",
        "smoke.sh",
        "build.lock",
        "runtime.lock",
        "debs.sha256",
        "Containerfile",
    ):
        shutil.copyfile(RECIPE / name, dest / name)


if __name__ == "__main__":
    main()
