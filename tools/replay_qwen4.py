"""Replay pinned Qwen4 source deltas in scratch space; never import or install upstream code."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZipFile, BadZipFile

if __package__:
    from .vllm_tree import fingerprint
else:
    from vllm_tree import fingerprint

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "upstreams/qwen4-replay.lock.json"
ORDER = ROOT / "upstreams/hyperqwen-qwen4.txt"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source(repo, commit, name):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", repo, "show", f"{commit}:{name}"]
    )


def series(hq, pin):
    commit = pin["hyperqwen"]
    order = ORDER.read_text().splitlines()
    actual = source(hq, commit, "qwen4/patches/series").decode().splitlines()
    require(order == ["pr71659-vllm.diff", *actual], "upstream order mismatch")
    patches = {
        name: source(hq, commit, ("qwen4/patches/" if i else "qwen4/base/") + name)
        for i, name in enumerate(order)
    }
    require(len(patches) == len(order), "duplicate patch")
    require(
        digest(b"".join(patches.values()) + b"\n") == pin["series_sha256"],
        "patch drift",
    )
    return patches


def paths(patch):
    out = set()
    for line in patch.decode().splitlines():
        if line.startswith("diff --git "):
            match = re.fullmatch(r"diff --git a/([\w./-]+\.py) b/\1", line)
            require(match, "unsupported or renamed file")
            name = match.group(1)
            require(
                not name.startswith("/") and ".." not in name.split("/"), "invalid path"
            )
            out.add(name)
    require(out, "empty patch")
    return sorted(out)


def populate(root, inputs, read):
    for name, sha in inputs.items():
        data = read("vllm/" + name)
        require(digest(data) == sha, f"wrong base: {name}")
        dst = root / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)


def prepare(root, pin, wheel):
    if wheel.is_dir():
        populate(root, pin["inputs"], (lambda name: (wheel / name).read_bytes()))
        return
    h = hashlib.sha256()
    with wheel.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    require(h.hexdigest() == pin["wheel_sha256"], "wrong wheel digest")
    with ZipFile(wheel) as z:
        (record,) = [n for n in z.namelist() if n.endswith(".dist-info/RECORD")]
        require(digest(z.read(record)) == pin["record_sha256"], "wrong wheel RECORD")
        populate(root, pin["inputs"], z.read)


def apply(root, name, patch):
    proc = subprocess.run(
        ["patch", "--batch", "--forward", "-p1", "--fuzz=0", "--no-backup-if-mismatch"],
        input=patch,
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={**os.environ, "LC_ALL": "C"},
    )
    if proc.returncode == 1:
        raise HunkFailure(f"hunk rejected: {name}")
    require(proc.returncode == 0, f"patch failed: {name}: {proc.stdout[-400:]!r}")
    return proc.stdout.count(b"offset ")


class HunkFailure(ValueError):
    pass


def omissions(base, patches):
    # Cumulative text dependencies only. A clean apply does NOT imply runtime independence.
    names = list(patches)
    failures = []
    for i in range(len(names)):
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp) / "vllm"
            shutil.copytree(base, scratch)
            for j, other in enumerate(names):
                if i == j:
                    continue
                try:
                    apply(scratch, other, patches[other])
                except HunkFailure:
                    failures.append([i, j])
                    break
    return failures


def definitions(path):
    if not path.exists():
        return {}
    tree = ast.parse(path.read_bytes())
    result = {}

    def walk(parent, scope=""):
        for node in parent.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = scope + node.name
                if isinstance(node, ast.ClassDef):
                    walk(node, name + ".")
                result[name] = ast.dump(node)

    walk(tree)
    return result


def inventory(root, patches):
    rows = []
    last = {}
    for number, (name, data) in enumerate(patches.items()):
        touched = paths(data)
        before = {f: definitions(root / f) for f in touched}
        offsets = apply(root, name, data)
        symbols = {}
        for f in touched:
            after = definitions(root / f)
            symbols[f] = sorted(
                k
                for k in before[f].keys() | after.keys()
                if before[f].get(k) != after.get(k)
            )
        header = data.split(b"diff --git ", 1)[0].decode()
        fields = ["Kind", "What", "Upstream", "Cut-against", "Retires-when"]
        rows.append(
            dict(
                id=number,
                patch=name,
                sha256=digest(data),
                offsets=offsets,
                previous_writers={f: last[f] for f in touched if f in last},
                symbols=symbols,
                missing_fields=[
                    k for k in fields if not re.search("^" + k + ":", header, re.M)
                ]
                if number
                else [],
                knobs=sorted(set(re.findall(r"\bHQ_[A-Z0-9_]+", data.decode()))),
            )
        )
        last.update(dict.fromkeys(touched, number))
    return rows


def verify_outputs(root, expected):
    actual = {
        p.relative_to(root).as_posix(): digest(p.read_bytes())
        for p in root.rglob("*")
        if p.is_file()
    }
    wrong = sorted(
        k for k in actual.keys() | expected.keys() if expected.get(k) != actual.get(k)
    )
    require(not wrong, f"output drift: {wrong}")


def replay_xgrammar(hq, repo, pin, root):
    info = pin["xgrammar"]
    for file in info["outputs"]:
        path = root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source(repo, info["commit"], file))
    for name in info["patches"]:
        patch = source(hq, pin["hyperqwen"], "qwen3.8/xgrammar/" + name)
        apply(root, name, patch)
    verify_outputs(root, info["outputs"])


def package(root, wheel, pin, patched):
    with ZipFile(wheel) as z:
        for member in z.infolist():
            if not member.filename.startswith("vllm/"):
                continue
            name = member.filename[5:]
            require(
                not name.startswith("/") and ".." not in name.split("/"),
                "unsafe wheel path",
            )
            if name in pin["inputs"]:
                continue
            dst = root / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, dst.open("xb") as f:
                shutil.copyfileobj(src, f)
            if member.external_attr >> 16 & 0o111:
                dst.chmod(0o755)
    shutil.copytree(patched, root, dirs_exist_ok=True)
    (root / ".hyperqwen-qwen4").write_text(pin["series_sha256"][:16] + "\n")
    result = fingerprint(root)
    require(result == pin["package"], f"package mismatch: {result}")
    return result


def replay(pin, hq, wheel, xgrammar, probe=False, stage=None):
    patches = series(hq, pin)
    touched = set().union(*(paths(p) for p in patches.values()))
    require(
        touched == set(pin["outputs"]) and set(pin["inputs"]) <= touched,
        "invalid file inventory",
    )
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pkg = root / "vllm"
        prepare(pkg, pin, wheel)
        failed = omissions(pkg, patches) if probe else None
        rows = inventory(pkg, patches)
        verify_outputs(pkg, pin["outputs"])
        if xgrammar:
            replay_xgrammar(hq, xgrammar, pin, root / "xgrammar")
        complete = None
        if wheel.is_file():
            complete = package(root / "package", wheel, pin, pkg)
        if stage:
            require(complete is not None, "staging needs a complete wheel")
            stage.mkdir()
            shutil.copytree(root / "package", stage / "vllm")
            require(fingerprint(stage / "vllm") == complete, "staged copy mismatch")
    return dict(
        series=pin["series_sha256"],
        inputs=len(pin["inputs"]),
        outputs=len(touched),
        omission_failures=failed,
        package=complete,
        offsets=sum(r["offsets"] for r in rows),
        xgrammar_checked=bool(xgrammar),
        patches=rows,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("hyperqwen", type=Path)
    cli.add_argument(
        "wheel", type=Path, help="wheel or directory containing pristine vllm/ files"
    )
    cli.add_argument(
        "--xgrammar", type=Path, help="git repository containing the pinned commit"
    )
    cli.add_argument(
        "--json", action="store_true", help="emit file, symbol and overlap map"
    )
    cli.add_argument(
        "--stage",
        type=Path,
        help="copy verified vllm/ into a NEW directory, never install",
    )
    cli.add_argument(
        "--probe-omissions", action="store_true", help="probe patch-order constraints"
    )
    args = cli.parse_args()
    try:
        data = replay(
            json.loads(PIN.read_bytes()),
            args.hyperqwen,
            args.wheel,
            args.xgrammar,
            args.probe_omissions,
            args.stage,
        )
    except (
        ValueError,
        OSError,
        SyntaxError,
        KeyError,
        subprocess.CalledProcessError,
        BadZipFile,
    ) as exc:
        cli.error(str(exc))
    if not args.json:
        data["patches"] = len(data["patches"])
    print(json.dumps(data, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
