"""Model selection and compatibility checks. No weights or devices required."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .gagarin_runtime.hardware import Device
    from .gagarin_runtime.profiles import resolve_config
else:
    from gagarin_runtime.hardware import Device
    from gagarin_runtime.profiles import resolve_config

ROOT = Path(__file__).resolve().parents[1]


class Profiles(unittest.TestCase):
    def cli(self, *args, valid=True, env=None):
        proc = subprocess.run([sys.executable, ROOT / "gagarin", *args], cwd=Path.home(),
                              capture_output=True, text=True, env=env)
        self.assertEqual(proc.returncode, 0 if valid else 2, proc.stderr)
        return proc.stdout if valid else proc.stderr

    def test_muse_context_is_converted_once(self):
        for text in ("256K", "262144", "256k"):
            cmd = shlex.split(self.cli("muse", "--ctx", text, "--dry-run"))
            self.assertEqual(cmd.count("--max-ctx"), 1)
            self.assertEqual(cmd[cmd.index("--max-ctx") + 1], "262144")
            self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "0")

    def test_existing_qwen_user_profile_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "gagarin/qwen4.json"
            profile.parent.mkdir()
            profile.write_text('{"args": ["--max-context", "16384"]}')
            env = dict(os.environ, XDG_CONFIG_HOME=tmp)
            args = shlex.split(self.cli("qwen4", "--dry-run", env=env))
            self.assertEqual(args[args.index("--config") + 1], str(profile))
            self.assertEqual(json.loads(self.cli("qwen4", "--show-profile", env=env))["context"], 16384)

    def test_clean_qwen_uses_catalog_without_an_xdg_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, XDG_CONFIG_HOME=tmp)
            view = json.loads(self.cli("qwen4", "--show-profile", env=env))
            self.assertIn(view["profile"], ("ampere", "builtin", "iq3-s"))
            self.assertEqual(view["reasoning_effort"], "high")
            self.assertEqual(view["temperature"], 0.6)
            self.assertFalse(any(Path(tmp).iterdir()))

    def test_muse_default_location_and_explicit_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "muse"
            env = dict(os.environ, GAGARIN_DATA=tmp)
            for args, selected in (([], folder), (["--model-dir", str(folder / "other")], folder / "other")):
                cmd = shlex.split(self.cli("muse", *args, "--dry-run", env=env))
                self.assertEqual(cmd[cmd.index("--model-dir") + 1], str(selected))

    def test_legacy_muse_passthrough(self):
        cmd = shlex.split(self.cli("muse", "--max-ctx", "65536", "--cache-prompt-ids", "--dry-run"))
        self.assertEqual(cmd[-3:], ["--max-ctx", "65536", "--cache-prompt-ids"])

    def test_explicit_qwen_profiles(self):
        for profile, width in [("ampere", 4096), ("builtin", 512)]:
            plan = json.loads(self.cli("qwen4", "--ctx", "512k", "--profile", profile, "--show-profile"))
            self.assertEqual(plan["profile"], profile)
            self.assertEqual(plan["context"], 524288)
            self.assertEqual(plan["prefill"], width)
            self.assertEqual(plan["kv"], "int8")

    def test_context_validation(self):
        for ctx in ("0", "-2", "eight", "64.5k", "512kb"):
            self.cli("muse", "--ctx", ctx, "--dry-run", valid=False)
        self.cli("nemo", "--ctx", "65k", "--dry-run", valid=False)
        self.cli("muse", "--ctx", "32k", "--max-ctx", "65536", "--dry-run", valid=False)
        self.cli("nemo", "--profile", "ampere", "--dry-run", valid=False)
        self.cli("qwen4", "--config", "keep.json", "--profile", "builtin", "--dry-run", valid=False)

    def test_profiles_do_not_overwrite_secrets_or_leak_them_on_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "user.json"
            original = json.dumps(dict(model_name="example", api_key="private-value",
                                       args=["--ctx", "32768", "--kv", "bf16"]))
            src.write_text(original)
            data = self.cli("nemo", "--config", str(src), "--show-profile")
            self.assertNotIn("private-value", data)
            self.assertEqual(json.loads(data)["context"], 32768)
            self.assertEqual(src.read_text(), original)
            self.assertEqual(list(src.parent.iterdir()), [src])

    def test_custom_values_and_user_args_have_the_same_precedence_as_the_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "user.json"
            src.write_text(json.dumps({"args": ["--max-context", 32768, "--kv int8", "--prefill=512"],
                                       "user_args": ["--max-context", 262144, "--prefill", "1024"]}))
            profile = json.loads(self.cli("qwen4", "--config", str(src), "--show-profile"))
            self.assertEqual((profile["context"], profile["prefill"], profile["kv"]), (262144, 1024, "int8"))

    def test_nemo_explicit_context_isolated_from_prepared_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            base = directory / "build/nemo/runner.json"
            base.parent.mkdir(parents=True)
            original = {"args": ["--ctx", "32768", "--kv", "bf16"], "user_args": ["--ram-gib", "10"]}
            base.write_text(json.dumps(original))
            plan = resolve_config("nemo", directory, context=262144)
            self.assertFalse(plan.path.exists())
            plan.materialize()
            self.assertEqual(json.loads(base.read_text()), original)
            cfg = json.loads(plan.path.read_text())
            self.assertEqual(cfg["args"][1], "262144")
            self.assertFalse(cfg["answer_room"])
            self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
            self.assertEqual(cfg["user_args"], original["user_args"])
            if os.name == "posix":
                self.assertEqual(plan.path.stat().st_mode & 0o077, 0)
            grow = resolve_config("nemo", directory, context=524288)
            self.assertEqual(grow.profile, "elastic")
            self.assertEqual(grow.data, resolve_config("nemo", directory, profile="elastic").data)
            grow.materialize()
            self.assertNotEqual(grow.path, plan.path)
            self.assertEqual(grow.data["kv_resident"], 0)
            self.assertTrue(grow.data["kv_grow"])

            grow.path.write_text('{"local": "edited"}')
            with self.assertRaisesRegex(ValueError, "edited"):
                grow.materialize()
            self.assertEqual(json.loads(grow.path.read_text()), {"local": "edited"})

    def test_selects_existing_ampere_build_and_preserves_repo_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs/gagarin").mkdir(parents=True)
            for path in (ROOT / "docs/gagarin").glob("qwen4*.json"):
                shutil.copyfile(path, root / "docs/gagarin" / path.name)
            selected = resolve_config("qwen4", root, context=524288)
            self.assertEqual(selected.profile, "builtin")
            flag = "STRATA_PF_PRUNE_L39"
            self.assertNotIn(flag, selected.data["env"])
            binary = root / "build/qwen4-ampere/strata"
            binary.parent.mkdir(parents=True)
            binary.touch()
            selected = resolve_config("qwen4", root, context=524288)
            self.assertEqual(selected.profile, "ampere")
            self.assertEqual(selected.data["exe"], str(binary))
            self.assertEqual(selected.data["cwd"], str(root))
            self.assertEqual(selected.data["env"][flag], "1")
            self.assertEqual(selected.data["env"]["STRATA_KV_PREFETCH"], "1")
            self.assertEqual(resolve_config("qwen4", root, profile="ampere").data["env"][flag], "1")
            self.assertNotIn(flag, resolve_config("qwen4", root, context=262144).data["env"])
            busy = Device("NVIDIA GeForce RTX 3090", "8.6", 24576, 22500, "580.196.11")
            reduced = resolve_config("qwen4", root, context=524288, device=busy)
            self.assertEqual(reduced.profile, "ampere")
            self.assertNotIn(flag, reduced.data["env"])
            self.assertEqual(resolve_config("qwen4", root, context=32768).profile, "iq3-s")
            self.assertEqual(resolve_config("qwen4", root, context=524288, profile="builtin").profile, "builtin")
            self.assertFalse((root / "build/profiles").exists())

    def test_elastic_selection_is_per_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "build/nemo"
            folder.mkdir(parents=True)
            (folder / "runner.json").write_text(json.dumps({"args": ["--ctx", "32768"]}))
            alt = folder / "runner-512k-grow.json"
            alt.write_text(json.dumps(dict(args=["--ctx", "524288"], kv_grow=True,
                                           kv_resident=0, answer_room=False, sampling={"temperature": 1.0},
                                           reasoning_effort="high")))
            self.assertEqual(resolve_config("nemo", root, context=524288).path, alt)
            for ctx in (32768, 262144, 524288):
                cfg = resolve_config("nemo", root, context=ctx, profile="auto")
                self.assertEqual(cfg.data["args"], ["--ctx", str(ctx)])
                self.assertNotIn("kv_grow", cfg.data)


if __name__ == "__main__":
    unittest.main()
