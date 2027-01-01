"""Offline smoke tests for the Gagarin NCX launcher. No CUDA or weights required."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .nemo import prepare
else:
    from nemo import prepare


class NemoTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, prepare.ROOT / "gagarin", *args],
                              cwd=Path.home(), text=True, capture_output=True)

    def test_command(self):
        for model in ("muse", "qwen4", "nemo"):
            result = self.run_cli(model, "--dry-run", "--port", "8082")
            self.assertEqual(result.returncode, 0, result.stderr)
            cmd = shlex.split(result.stdout)
            self.assertEqual(cmd[-4:], ["--host", "127.0.0.1", "--port", "8082"])
            if model == "nemo":
                self.assertIn(str(prepare.TERMINAL / "serve/server.py"), cmd)
                self.assertIn(str(prepare.BUILD / "runner.json"), cmd)
            else:
                self.assertNotIn(str(prepare.TERMINAL / "serve/server.py"), cmd)

    def test_custom_path(self):
        p = str(Path.home() / "local nemo.json")
        out = self.run_cli("nemo", "--config", p, "--dry-run")
        self.assertIn(p, shlex.split(out.stdout))
        self.assertNotEqual(self.run_cli("nemo", "--model-dir", "/", "--dry-run").returncode, 0)
        self.assertNotEqual(self.run_cli("muse", "--config", p, "--dry-run").returncode, 0)

    def test_profile(self):
        folder = Path("/tmp/weights")
        cfg = prepare.profile(folder)
        self.assertIn(str(folder / prepare.MODEL), cfg["args"])
        self.assertEqual(cfg["nemochonk_dmtp5"], str(folder / prepare.DRAFT))
        self.assertNotEqual(Path(cfg["tokenizer"]), folder / "tokenizer")
        self.assertEqual(cfg["arch"], "nemochonk")
        self.assertEqual(cfg["args"][cfg["args"].index("--ctx") + 1], "32768")
        self.assertEqual(cfg["user_args"][:2], ["--ram-gib", "10"])
        self.assertEqual(prepare.profile(folder, 14)["user_args"][:2], ["--ram-gib", "14"])
        manifest = json.loads(Path(prepare.__file__).with_name("files.json").read_text())
        self.assertEqual(len(set(n for n, _, _ in manifest)), len(manifest))
        self.assertIn(prepare.DRAFT, [entry[0] for entry in manifest])
        self.assertIn(prepare.MODEL, [entry[0] for entry in manifest])

    def test_context_profiles(self):
        folder = Path("/tmp/weights")
        for ctx in (32768, 262144, 524288):
            with self.subTest(ctx=ctx):
                expected = prepare.profile(folder)
                args = expected["args"]
                args[args.index("--ctx") + 1] = str(ctx)
                self.assertEqual(prepare.profile(folder, ctx=ctx), expected)

    def test_explicit_kv_growth_preserves_auto_profile(self):
        folder = Path("/tmp/weights")
        for ctx in (32768, 262144, 524288):
            with self.subTest(ctx=ctx):
                auto = prepare.profile(folder, ctx=ctx)
                self.assertNotIn("kv_resident", auto)
                self.assertNotIn("kv_grow", auto)
                elastic = prepare.profile(folder, ctx=ctx, kv_grow=True)
                self.assertEqual(elastic, dict(auto, kv_resident=0, kv_grow=True))
                self.assertEqual(prepare.profile_path(ctx, False), prepare.BUILD / "runner.json")
                self.assertEqual(prepare.profile_path(ctx, True).name, f"runner-{ctx // 1024}k-grow.json")

    def test_invalid_context(self):
        result = subprocess.run([sys.executable, prepare.__file__, "--ctx", "65536"],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--ctx", result.stderr)
        self.assertIn("65536", result.stderr)
        for choice in ("32768", "262144", "524288"):
            self.assertIn(choice, result.stderr)

    def test_verify(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            p = folder / "missing"
            manifest = [(p.name, 2, hashlib.sha256(b"ok").hexdigest())]
            for content in (None, b"x", b"xx"):
                if content is not None:
                    p.write_bytes(content)
                with self.assertRaises(ValueError):
                    prepare.verify(folder, manifest)
            p.write_bytes(b"ok")
            prepare.verify(folder, manifest)


if __name__ == "__main__":
    unittest.main()
