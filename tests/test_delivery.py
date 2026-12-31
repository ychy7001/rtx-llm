import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from tools import check_delivery as cd
from tools.verify_model import check_tree, verify_file


class RegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for directory in ("models", "deploy", "upstreams"):
            shutil.copytree(cd.ROOT / directory, self.root / directory)
        self.registry = cd.validate(self.root)
        self.key = "qwen4-hq-5db33c8"
        self.record = self.registry["variants"][self.key]

    def write(self, name, obj):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_capacity(self):
        for name, values in [
            ("long", ("180224", "8", "2140000000")),
            ("concurrent", ("32768", "16", "1600000000")),
        ]:
            plan = cd.plan(self.root, self.record, "rtx3090-" + name)
            self.assertEqual(
                tuple(plan["env"][k] for k in ("MML", "SEQS", "KVM")), values
            )
            self.assertEqual(plan["env"]["MODEL"], "/models/vision")
            self.assertNotIn("PORT", plan["env"])
        with self.assertRaises(ValueError):
            cd.plan(self.root, self.record, "unknown")

    def test_unqualified(self):
        with self.assertRaisesRegex(ValueError, "no qualified"):
            cd.validate(self.root, True)
        self.registry["default_variant"] = self.key
        self.write(cd.REGISTRY, self.registry)
        with self.assertRaisesRegex(ValueError, "status mismatch"):
            cd.validate(self.root)

    def test_pins(self):
        for name in self.record["sha256"]:
            path = self.root / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                cd.validate(self.root)
            path.write_bytes(original)

    def test_duplicate_key_and_model_file(self):
        with self.assertRaises(ValueError):
            cd.unique([("image", 1), ("image", 2)])
        lock = cd.load(self.root, self.record["lock"])
        lock["files"].append(lock["files"][0])
        with self.assertRaisesRegex(ValueError, "model path"):
            cd.validate_lock(lock)

    def test_mutable_image(self):
        lock = cd.load(self.root, self.record["lock"])
        lock["image"] = "local:latest"
        self.record["sha256"][self.record["lock"]] = self.write(
            self.record["lock"], lock
        )
        self.write(cd.REGISTRY, self.registry)
        with self.assertRaisesRegex(ValueError, "digest"):
            cd.validate(self.root)

    def test_gates(self):
        spec = cd.load(self.root, self.record["manifest"])
        self.registry["default_variant"] = self.key
        self.record.update(status="default-delivery", qualification="reports/test.json")
        evidence = dict(
            image=spec["image"],
            rollback_image="example.invalid/test@sha256:" + "0" * 64,
            inputs=self.record["sha256"].copy(),
            profiles={
                p: dict.fromkeys(cd.GATES, "passed") for p in self.record["profiles"]
            },
        )

        def check():
            name = self.record["qualification"]
            self.record["sha256"][name] = self.write(name, evidence)
            self.write(cd.REGISTRY, self.registry)
            cd.validate(self.root, True)

        check()
        rollback = evidence["rollback_image"]
        evidence["rollback_image"] = spec["image"]
        with self.assertRaisesRegex(ValueError, "rollback"):
            check()
        evidence["rollback_image"] = rollback
        evidence["profiles"][self.record["profiles"][0]]["quality"] = "failed"
        with self.assertRaisesRegex(ValueError, "gate"):
            check()

    def test_model_integrity(self):
        path = self.root / "text"
        path.mkdir()
        file = path / "file"
        file.write_bytes(b"abc")
        sha = {"sha256": hashlib.sha256(b"abc").hexdigest()}
        verify_file(file, {"gitBlob": "f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f"})
        link = path / "link"
        link.symlink_to("/models/text/link")
        check_tree(path, {"file": sha}, {"link": "/models/text/link"})
        with self.assertRaisesRegex(ValueError, "wrong container"):
            check_tree(path, {"file": sha}, {"link": "/wrong"})
        with self.assertRaisesRegex(ValueError, "unexpected"):
            check_tree(path, {"file": sha})
        file.write_bytes(b"xyz")
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_file(file, sha)
