"""Validate pinned Qwen4 delivery records without starting or contacting a server."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "deploy/variants/qwen4.json"
GATES = {
    "quality",
    "protocol",
    "performance",
    "capacity",
    "vision",
    "packaging",
    "rollback",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    out = {}
    for name, value in pairs:
        require(name not in out, f"duplicate key: {name}")
        out[name] = value
    return out


def load(root, name):
    return json.loads((root / name).read_bytes(), object_pairs_hook=unique)


def pinned(root, name, digests):
    path = root / name
    require(
        not Path(name).is_absolute()
        and ".." not in Path(name).parts
        and path.resolve().is_relative_to(root.resolve()),
        f"outside repository: {name}",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == digests[name], f"checksum mismatch: {name}")


def check_image(lock):
    # Inspect by immutable ID, never pull a tag or run the image.
    raw = subprocess.check_output(["podman", "image", "inspect", lock["imageId"]])
    (image,) = json.loads(raw)
    require(image["Id"].removeprefix("sha256:") == lock["imageId"], "image ID mismatch")
    require(image["Digest"] == lock["image"].split("@")[1], "manifest digest mismatch")
    require(
        image["Labels"]["org.opencontainers.image.revision"] == lock["source"],
        "source revision mismatch",
    )
    require(
        (image["Os"], image["Architecture"]) == ("linux", "amd64"), "wrong platform"
    )


def check_release(root, record, image):
    evidence = record["qualification"]
    require(
        evidence.startswith("reports/") and ".." not in Path(evidence).parts,
        "invalid report",
    )
    pinned(root, evidence, record["sha256"])
    report = load(root, evidence)
    require(report["image"] == image, "wrong qualified image")
    require(
        report["inputs"]
        == {k: v for k, v in record["sha256"].items() if k != evidence},
        "qualification does not match inputs",
    )
    require(set(report["profiles"]) == set(record["profiles"]), "unqualified profile")
    for gates in report["profiles"].values():
        require(
            set(gates) == GATES and all(v == "passed" for v in gates.values()),
            "missing or failed gate",
        )
    rollback = report["rollback_image"]
    require(
        re.fullmatch(r"[^@\s]+@sha256:[a-f0-9]{64}", rollback)
        and rollback.split("@")[1] != image.split("@")[1],
        "need an independent rollback image",
    )


def validate_lock(lock):
    require(
        re.fullmatch(r"[^@\s]+@sha256:[a-f0-9]{64}", lock["image"]),
        "image must be pinned by digest",
    )
    require(re.fullmatch("[a-f0-9]{64}", lock["imageId"]), "invalid image ID")
    for revision in (lock["source"], lock["revision"], lock["vision"]["revision"]):
        require(re.fullmatch("[a-f0-9]{40}", revision), "invalid revision")
    names = set()
    for entry in lock["files"]:
        name = entry["name"]
        require(
            name not in names
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts,
            "invalid model path",
        )
        names.add(name)
        require(
            type(entry["bytes"]) is int and entry["bytes"] > 0, "invalid byte count"
        )
        require(("sha256" in entry) != ("gitBlob" in entry), "need one file digest")
        digest, size = ("sha256", 64) if "sha256" in entry else ("gitBlob", 40)
        require(
            re.fullmatch(f"[a-f0-9]{{{size}}}", entry[digest]), "invalid file digest"
        )
    require(
        {
            "config.json",
            "model.safetensors.index.json",
            "encoding_qwen4.py",
            "tokenization_qwen4.py",
            "w4_gptq.safetensors",
        }
        <= names,
        "incomplete model lock",
    )
    vision = lock["vision"]
    require(
        0 <= vision["first"] <= vision["last"]
        and re.fullmatch("[a-f0-9]{64}", vision["sha256"]),
        "invalid vision slice",
    )


def validate(root=ROOT, require_default=False):
    registry = load(root, REGISTRY)
    require(registry["schema"] == 1 and registry["variants"], "invalid registry")
    default = registry["default_variant"]
    require(default is None or default in registry["variants"], "unknown default")
    require(default is not None or not require_default, "no qualified default delivery")
    for variant, record in registry["variants"].items():
        status = record["status"]
        require(
            status in {"baseline", "candidate", "default-delivery", "retired"},
            "invalid status",
        )
        require(
            (status == "default-delivery") == (variant == default),
            "default status mismatch",
        )
        profiles = record["profiles"]
        require(
            isinstance(profiles, list)
            and all(
                re.fullmatch(r"deploy/profiles/[A-Za-z0-9_.-]+\.json", p)
                for p in profiles
            ),
            "invalid profile path",
        )
        require(
            profiles and len(set(profiles)) == len(profiles),
            "missing or duplicate profiles",
        )
        required = {
            record["lock"],
            record["assembly"],
            record["patch_order"],
            record["manifest"],
            *profiles,
        }
        require(required <= record["sha256"].keys(), "missing input pins")
        for path in record["sha256"]:
            pinned(root, path, record["sha256"])
        lock = load(root, record["lock"])
        validate_lock(lock)
        assembly = load(root, record["assembly"])
        require(
            set(assembly) == {"model.safetensors.index.json", "vision.safetensors"}
            and all(re.fullmatch("[a-f0-9]{64}", d) for d in assembly.values()),
            "invalid assembly",
        )
        spec = load(root, record["manifest"])
        require(
            spec["read_only_mounts"]
            == {"text": "/models/text", "vision": "/models/vision"},
            "unexpected mount contract",
        )
        for key in ("image", "source", "model", "revision"):
            require(spec[key] == lock[key], f"manifest differs from lock: {key}")
        require(
            spec["command"] == ["serve"] and spec["platform"] == "linux/amd64",
            "wrong command or platform",
        )
        require(
            spec["env"]["MODEL"] == spec["read_only_mounts"]["vision"],
            "wrong vision mount",
        )
        for name in profiles:
            profile = load(root, name)
            env = profile["env"]
            require(
                set(env) == {"MML", "SEQS", "KVM"}
                and not env.keys() & spec["env"].keys(),
                "invalid profile overrides",
            )
            require(
                all(re.fullmatch("[1-9][0-9]*", v) for v in env.values()),
                "invalid capacity",
            )
        if status == "default-delivery":
            check_release(root, record, spec["image"])
    return registry


def plan(root, record, profile):
    path = f"deploy/profiles/{profile}.json"
    require(path in record["profiles"], "unknown profile")
    spec = load(root, record["manifest"])
    hardware = load(root, path)
    return {
        **spec,
        "status": record["status"],
        "profile": profile,
        "gpu": hardware["gpu"],
        "vram_gib": hardware["vram_gib"],
        "env": spec["env"] | hardware["env"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--require-default", action="store_true")
    cli.add_argument("--local-image", action="store_true")
    cli.add_argument("--plan", nargs=2, metavar=("VARIANT", "PROFILE"))
    args = cli.parse_args()
    try:
        data = validate(require_default=args.require_default)
        if args.local_image:
            for key, record in data["variants"].items():
                if not args.plan or args.plan[0] == key:
                    check_image(load(ROOT, record["lock"]))
        if args.plan:
            key, profile = args.plan
            require(
                not args.require_default or key == data["default_variant"],
                "not the default variant",
            )
            result = plan(ROOT, data["variants"][key], profile)
        else:
            result = {
                "default": data["default_variant"],
                "variants": {k: v["status"] for k, v in data["variants"].items()},
                "local_image_checked": args.local_image,
            }
        print(json.dumps(result, indent=2))
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        subprocess.CalledProcessError,
    ) as exc:
        cli.error(str(exc))
