"""Offline checks for managed profile selection and calibration lifecycle."""
import contextlib
import io
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .gagarin_runtime import autotune, hardware, launch, probe, profiles
    from .gagarin_runtime.config import Config, option
else:
    from gagarin_runtime import autotune, hardware, launch, probe, profiles
    from gagarin_runtime.config import Config, option


class AutotuneTests(unittest.TestCase):
    def setUp(self):
        self.card = hardware.Device("RTX 3090", "8.6", 24576, 23400, "580.90")
        self.other = hardware.Device("RTX 4090", "8.9", 24576, 23400, "580.90")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for directory in ("docs/gagarin", "build/qwen4-ampere", "build/nemo"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        for p in (profiles.ROOT / "docs/gagarin").glob("qwen4*.json"):
            (self.root / "docs/gagarin" / p.name).write_bytes(p.read_bytes())
        (self.root / "build/qwen4-ampere/strata").touch()
        (self.root / "build/nemo/runner.json").write_text('{"args":["--ctx", "32768"]}')

    def test_device_selection_and_override(self):
        def choose(model, card, profile=None):
            return profiles.resolve_config(model, self.root, context=524288, device=card, profile=profile)
        for model, fast, ordinary in (("qwen4", "ampere", "builtin"), ("nemo", "elastic", "auto")):
            self.assertEqual(choose(model, self.card).profile, fast)
            self.assertEqual(choose(model, self.other).profile, ordinary)
            self.assertEqual(choose(model, self.other, fast).profile, fast)
            self.assertEqual(choose(model, self.card, ordinary).profile, ordinary)

    def test_memory_pressure_preserves_window_and_draft(self):
        card = hardware.Device("3090", "8.6", 24576, 22600, "580.90")
        for profile, expected in ((None, "65536"), ("ampere", "131072")):
            cfg = profiles.resolve_config("qwen4", self.root, context=524288, device=card, profile=profile)
            self.assertEqual(option(cfg.data["args"], "--kv-resident"), expected)
            self.assertEqual(option(cfg.data["args"], "--max-context"), "524288")
            self.assertEqual(option(cfg.data["args"], "--draft"), "dflash2")

    def test_candidate_cannot_modify_original_profile(self):
        for model, name, args, pair in (
                ("qwen4", "ampere", ["--max-context", "524288", "--prefill", "4096"], (4096, 8192)),
                ("nemo", "elastic", ["--ctx", "524288"], (8192, 4096))):
            original = Config(self.root / "runner.json", name, {"args": args})
            cmd = ["python", "server", "--config", str(original.path)]
            new, cfg = autotune.with_width(model, cmd, original, pair[1], self.root)
            self.assertEqual(original.data, {"args": args})
            self.assertEqual(cmd[-1], str(original.path))
            self.assertNotEqual(new[-1], str(original.path))
            self.assertFalse(cfg.path.exists())
            if model == "qwen4":
                self.assertEqual(option(cfg.data["args"], "--prefill"), "8192")
            else:
                self.assertEqual(cfg.data["env"]["NCX_PP_CHUNK"], "4096")
        cmd, cfg = autotune.with_width("muse", ["python", "server"], None, 256, self.root)
        self.assertIsNone(cfg)
        self.assertEqual(option(cmd, "--ubatch"), "256")

    def muse(self):
        for file in ("server", "runner", "target", "draft", "packed-int4/tokenizer.json"):
            path = self.root / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        return ["python", "-Bu", str(self.root / "server"), "serve",
                "--runner", str(self.root / "runner"), "--model-dir", str(self.root),
                "--max-ctx", "524288", "--gguf", str(self.root / "target"),
                "--draft-gguf", str(self.root / "draft"), "--host", "127.0.0.1", "--port", "8080"]

    def test_exact_cache_match_and_abba_order(self):
        from dataclasses import replace
        cmd = self.muse()
        order = []

        def collect(model, argv, cfg, ctx):
            width = int(option(argv, "--ubatch") or "512")
            order.append(width)
            return [dict(case="a", block=width, n=1234, out=345, passed=True, finish="stop", cached=0,
                         input_hash="a" * 64, output_hash="b" * 64, pp_s=width / 256, tg_s=1, wall_s=3)]

        def lookup(argv=cmd, device=self.card):
            _, _, width = autotune.reuse("muse", argv, None, device, self.root)
            return width

        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root)}, clear=True):
            self.assertIsNone(lookup())
            with patch.object(probe, "measure", side_effect=collect):
                report = autotune.run("muse", cmd, None, self.card, self.root)
            self.assertEqual(order, [512, 256, 256, 512])
            self.assertEqual(report["cached_width"], 256)
            self.assertEqual(lookup(), 256)
            self.assertEqual(lookup(cmd[:-1] + ["8888"], replace(self.card, free_mib=23100)), 256)
            self.assertEqual(lookup(device=replace(self.card, driver="581.0")), None)
            self.assertIsNone(lookup(device=None))
            self.assertIsNone(lookup(cmd + ["--ubatch", "128"]))
            with patch.dict(os.environ, GLIMMER_PP_LIMIT="256"):
                self.assertIsNone(lookup())
            with patch.dict(os.environ, GLIMMER_PREFILL="64"):
                self.assertIsNone(lookup())
            (self.root / "draft").write_bytes(b"changed")
            self.assertIsNone(lookup())

    def test_no_reuse_for_explicit_opts_or_unsupported_config(self):
        with patch.dict(os.environ), patch.object(hardware, "detect", return_value=self.card), \
                patch.object(autotune, "reuse") as reuse, patch.object(autotune, "run") as run:
            for args in (["muse", "--ubatch", "64"], ["qwen4", "--config", "keep.json"],
                         ["qwen4", "--profile", "ampere"]):
                with contextlib.redirect_stdout(io.StringIO()):
                    launch.main([*args, "--dry-run"])
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                    launch.main([*args, "--calibrate"])
                self.assertEqual(exc.exception.code, 2)
            reuse.assert_not_called()
            run.assert_not_called()
        for profile in ("default", "custom"):
            with self.assertRaisesRegex(ValueError, "--ctx"):
                autotune.target("nemo", [], Config(self.root, profile, {}), self.card)

    def test_reject_effectively_equal_blocks_and_restore_signal_handlers(self):
        cmd = self.muse()
        old = signal.getsignal(signal.SIGTERM)
        row = dict(case="a", block=256, n=1234, out=345, passed=True, finish="stop", cached=0,
                   input_hash="a" * 64, output_hash="b" * 64, pp_s=1, tg_s=1, wall_s=2)
        with patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root)}, clear=True), \
                patch.object(probe, "measure", return_value=[row]) as measured:
            report = autotune.run("muse", cmd, None, self.card, self.root)
            self.assertFalse(report["valid"])
            self.assertIsNone(report["cached_width"])

            def interrupt(*args):
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

            measured.side_effect = interrupt
            with self.assertRaises(SystemExit):
                autotune.run("muse", cmd, None, self.card, self.root)
            self.assertEqual(signal.getsignal(signal.SIGTERM), old)
            self.assertFalse((self.root / "gagarin").exists())

    def test_nemo_explicit_env_wins(self):
        for prepared in (True, False):
            cfg = Config(self.root, "auto", {"args": ["--ctx", "524288"]})
            env = {"NCX_PP_CHUNK": "2048"}
            if prepared:
                cfg.data["env"] = env
            with patch.dict(os.environ, {} if prepared else env, clear=True), self.assertRaisesRegex(ValueError, "NCX"):
                autotune.target("nemo", [], cfg, self.card)


if __name__ == "__main__":
    unittest.main()
