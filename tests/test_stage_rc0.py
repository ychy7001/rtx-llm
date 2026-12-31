import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import stage_rc0 as rc


class CandidateTests(unittest.TestCase):
    def test_locked_versions(self):
        env = json.loads((rc.engine.PIN.parent / "qwen4-environment.json").read_bytes())
        expected = {
            re.sub(r"[-_.]+", "-", name).lower(): version
            for name, version in env["distributions"].items()
        }
        version = expected.pop("xgrammar")
        expected.pop("vllm")
        locks = {}
        for name in ("build", "runtime"):
            packages = {}
            for line in (rc.RECIPE / (name + ".lock")).read_text().splitlines():
                pin, *options = line.split()
                key, value = pin.split("==")
                self.assertNotIn(key, packages)
                packages[key] = value
                self.assertTrue(options)
                for option in options:
                    self.assertRegex(option, r"^--hash=sha256:[a-f0-9]{64}$")
            locks[name] = packages
        self.assertEqual(expected, locks["runtime"])
        self.assertEqual(expected["apache-tvm-ffi"], locks["build"]["apache-tvm-ffi"])
        recipe = (rc.RECIPE / "Containerfile").read_text()
        self.assertIn("PRETEND_VERSION_FOR_XGRAMMAR=" + version + " ", recipe)
        self.assertEqual(
            len(re.findall(r"^FROM \S+@sha256:[a-f0-9]{64} ", recipe, re.M)), 2
        )
        self.assertNotIn("hyperqwen", recipe.lower())

    @unittest.skipUnless(
        sys.version_info >= (3, 11), "context builder needs file_digest"
    )
    def test_artifacts_fail_closed(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rc, "RECIPE", Path(tmp)),
        ):
            root = Path(tmp)
            sha = hashlib.sha256(b"ok").hexdigest()
            (root / "debs.sha256").write_text(f"{sha}  demo.deb\n")
            (root / "demo.deb").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "wrong deb"):
                rc.debs(root, root / "debs")
            (root / "build.lock").write_text(f"demo==1 --hash=sha256:{sha}\n")
            (root / "runtime.lock").write_text("")
            with self.assertRaisesRegex(ValueError, "missing wheels"):
                rc.wheelhouse(root, root / "missing")
            (root / "one.whl").write_bytes(b"ok")
            rc.wheelhouse(root, root / "good")
            with self.assertRaises(FileExistsError):
                rc.wheelhouse(root, root / "good")
            for label, contents in (("drift", b"bad"), ("duplicate", b"ok")):
                (root / "two.whl").write_bytes(contents)
                with self.assertRaisesRegex(ValueError, "unknown or duplicate"):
                    rc.wheelhouse(root, root / label)
