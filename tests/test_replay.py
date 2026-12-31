import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from tools import replay_qwen4 as replay
from tools.vllm_tree import fingerprint

ONE = b"""diff --git a/sample.py b/sample.py
--- a/sample.py
+++ b/sample.py
@@ -1 +1 @@
-def score(): return 0
+def score(): return 1
"""
TWO = ONE.replace(b"return 1", b"return 2").replace(b"return 0", b"return 1")


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "vllm"
        self.src.mkdir()
        (self.src / "__init__.py").touch()
        (self.src / "sample.py").write_bytes(b"def score(): return 0\n")

    def test_pin_consistency(self):
        pin = json.loads(replay.PIN.read_bytes())
        model = json.loads((replay.ROOT / "models/qwen4/inputs.lock.json").read_bytes())
        spec = json.loads((replay.ROOT / "deploy/manifests/qwen4.json").read_bytes())
        env = json.loads(
            (replay.ROOT / "upstreams/qwen4-environment.json").read_bytes()
        )
        self.assertEqual(pin["hyperqwen"], model["source"])
        for name, version in pin["packages"].items():
            self.assertEqual(env["distributions"][name], version)
        for name in ("vllm", "xgrammar"):
            self.assertEqual(pin["packages"][name], spec[name])
        self.assertEqual(len(pin["inputs"]), 77)
        self.assertTrue(set(pin["inputs"]) < set(pin["outputs"]))
        self.assertEqual(len(pin["outputs"]), 104)
        order = replay.ORDER.read_text().splitlines()
        self.assertEqual(len(order), 62)
        doc = (replay.ROOT / "reports/qwen4-sm86-map.md").read_text()
        for i, name in enumerate(order):
            self.assertIn(f"|{i}|[{Path(name).stem}]", doc)
            self.assertIn("/" + name + ")", doc)
        self.assertIn(pin["package"]["sha256"], doc)

    def test_overlap_and_omissions(self):
        patches = {"one": ONE, "two": TWO}
        self.assertEqual(replay.omissions(self.src, patches), [[0, 1]])
        self.assertIn("return 0", (self.src / "sample.py").read_text())
        rows = replay.inventory(self.src, patches)
        self.assertEqual(rows[1]["previous_writers"], {"sample.py": 0})
        self.assertEqual(rows[1]["symbols"], {"sample.py": ["score"]})
        self.assertIn("return 2", (self.src / "sample.py").read_text())
        with self.assertRaises(replay.HunkFailure):
            replay.apply(self.src, "one", ONE)

    def test_wrong_base_and_missing_output(self):
        with self.assertRaisesRegex(ValueError, "wrong base"):
            replay.prepare(
                self.root / "scratch", {"inputs": {"sample.py": "0" * 64}}, self.root
            )
        with self.assertRaisesRegex(ValueError, "output drift"):
            replay.verify_outputs(self.src, {"missing.py": "0" * 64})

    def test_wheel_identity(self):
        wheel = self.root / "test.whl"
        with ZipFile(wheel, "w") as archive:
            archive.writestr("example.dist-info/RECORD", "test")
        pin = {"wheel_sha256": "0" * 64, "record_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "wheel digest"):
            replay.prepare(self.src, pin, wheel)
        pin["wheel_sha256"] = replay.digest(wheel.read_bytes())
        with self.assertRaisesRegex(ValueError, "RECORD"):
            replay.prepare(self.src, pin, wheel)

    def test_content_contract(self):
        base = fingerprint(self.src)
        (self.src / "sample.pyc").write_bytes(b"ignored")
        self.assertEqual(fingerprint(self.src), base)
        (self.src / "sample.py").rename(self.src / "renamed.py")
        self.assertNotEqual(fingerprint(self.src), base)
        (self.src / "sample.py").symlink_to("renamed.py")
        with self.assertRaisesRegex(ValueError, "symlink"):
            fingerprint(self.src)

    def test_paths(self):
        for bad in (
            ONE.replace(b"sample.py", b"../sample.py"),
            ONE.replace(b"b/sample.py", b"b/new.py"),
            b"",
        ):
            with self.assertRaises(ValueError):
                replay.paths(bad)
