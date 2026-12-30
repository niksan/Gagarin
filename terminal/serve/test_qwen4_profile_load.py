"""CPU checks for opt-in Qwen4 GGUF expert ranking at engine startup."""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import qwen4_kind, server
from strata_control import qwen4_family as F

SWITCH = "STRATA_QWEN4_STRP_PROFILE"
BUNDLED = Path(F.__file__).resolve().parents[1] / "data" / "qwen4_strp_ranks.bin"


def layer_major():
    """The original GGUF layout ranked all 256 experts of a layer before the next."""
    count = 40 * 256
    pairs = b"".join(struct.pack("<HH", *divmod(i, 256)) for i in range(count))
    return struct.pack("<4s5I", b"STRP", 1, 40, 256, count, count) + pairs + struct.pack(f"<{count}i", *range(count))


class Qwen4ExpertProfile(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name).resolve()
        folder = root / "models" / F.FAMILY
        folder.mkdir(parents=True)
        self.profile = folder / F.GGUF_PROFILE_FILE
        F.write_uniform_profile(self.profile)
        self.args = F.gguf_engine_args(folder / F.gguf_trunk_view(), folder / F.gguf_files()["shard2"][0], profile=self.profile)
        self.cfg = dict(cwd=str(root), exe=qwen4_kind.REFERENCE, arch=F.ARCH, model_name=F.model_key(F.GGUF_BUILD),
                        args=self.args, drafting="off", env={SWITCH: "1"})
        self.index = self.args.index("--expert-profile") + 1

    def start(self, **kw):
        cfg = {**self.cfg, **kw}
        return qwen4_kind.extra_args(cfg, cfg["args"], announce=False)

    def test_real_asset_is_a_complete_ranked_permutation_with_inverse_table(self):
        raw = BUNDLED.read_bytes()
        count = 40 * 256
        self.assertEqual(struct.unpack_from("<4s5I", raw), (b"STRP", 1, 40, 256, count, count))
        split = 24 + count * 4
        pairs = list(struct.iter_unpack("<HH", raw[24:split]))
        table = struct.unpack(f"<{count}i", raw[split:])
        self.assertEqual(pairs[:3], [(3, 246), (13, 5), (23, 10)])
        self.assertEqual(set(pairs), {divmod(i, 256) for i in range(count)})
        for slot, (layer, expert) in enumerate(pairs):
            self.assertEqual(table[layer * 256 + expert], slot)

    def test_opt_in_changes_only_runtime_profile_for_both_stock_layouts(self):
        uniform = self.profile.read_bytes()
        self.assertEqual(hashlib.sha256(uniform).hexdigest(), "2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c")
        for raw in (uniform, layer_major()):
            self.profile.write_bytes(raw)
            before = self.profile.stat().st_mtime_ns
            expected = self.args.copy()
            expected[self.index] = str(BUNDLED)
            self.assertEqual(self.start(), expected)
            self.assertEqual(self.start(env={SWITCH: "off"}), self.args)
            self.assertEqual(self.args[self.index], str(self.profile))
            self.assertEqual(self.profile.read_bytes(), raw)
            self.assertEqual(self.profile.stat().st_mtime_ns, before)

    def test_server_honors_the_shell_and_relative_paths_under_a_renamed_config(self):
        cfg = dict(self.cfg, env={}, backend="cuda", model_name="my-gguf")
        cfg["args"] = [os.path.relpath(v, cfg["cwd"]) if Path(v).is_absolute() else v for v in self.args]
        original = cfg["args"].copy()
        with mock.patch.dict(os.environ, {SWITCH: "1"}):
            args = server.engine_args(cfg, announce=False)
            self.assertEqual(args[args.index("--expert-profile") + 1], str(BUNDLED))
            self.assertEqual(cfg["args"], original)
            self.assertEqual(self.start(env={SWITCH: "0"}), self.args)

    def test_default_and_invalid_switch_leave_arguments_unchanged(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(SWITCH, None)
            self.assertEqual(self.start(env={}), self.args)
            for value in ("", "off", "0", "no", "false", "2", "maybe", None):
                self.assertEqual(self.start(env={SWITCH: value}), self.args)

    def test_wrong_backend_or_model_never_substitutes(self):
        for backend in ("hip", "sycl", "metal", "cpu", "other"):
            self.assertEqual(self.start(backend=backend), self.args)
        for build in ("Compact", "UD-IQ3_XXS"):
            self.assertEqual(self.start(model_name=F.model_key(build)), self.args)
        self.assertEqual(self.start(own_gguf_dir=str(self.profile.parent)), self.args)

    def test_import_only_uses_the_profile_in_stratas_prepared_folder(self):
        build = "UD-IQ3_XXS"
        own = self.profile.parent.parent / "my-files"
        prepared = self.profile.parent / "prepared" / build
        for folder in (own, prepared):
            folder.mkdir(parents=True)
            path = folder / F.GGUF_PROFILE_FILE
            F.write_uniform_profile(path)
            args = F.gguf_engine_args(folder / F.gguf_trunk_view(build), own / "shard2.gguf", profile=path)
            result = self.start(args=args, model_name="my-quant", own_gguf_dir=str(own))
            self.assertEqual(result[self.index], str(BUNDLED if folder == prepared else path))

    def test_explicit_and_hand_edited_arguments_win_even_with_stock_bytes(self):
        for flag in ("--expert-profile", "--native", "--native-dense-gguf", "--ple-gguf"):
            idx = self.args.index(flag) + 1
            self.assertEqual(self.start(user_args=[flag, self.args[idx]]), self.args)
            written = self.args.copy()
            written[idx] = "previous-path"
            self.assertEqual(self.start(args_written=written), self.args)
        for extra in (["--model", "custom.strata"], ["--expert-profile", "other.bin"], ["--native"],
                      ["--ple-gguf", "other.gguf"], ["--expert-profile-save", "learned.bin"]):
            args = self.args + extra
            self.assertEqual(self.start(args=args), args)

    def test_a_stock_copy_under_a_custom_name_or_elsewhere_is_preserved(self):
        for path in (self.profile.with_name("custom.bin"), self.profile.parent.parent / F.GGUF_PROFILE_FILE):
            path.write_bytes(self.profile.read_bytes())
            args = self.args.copy()
            args[self.index] = str(path)
            self.assertEqual(self.start(args=args), args)

    def test_existing_custom_or_malformed_profile_is_never_replaced(self):
        custom = bytearray(layer_major())
        custom[24:32] = struct.pack("<HHHH", 0, 1, 0, 0)
        struct.pack_into("<ii", custom, 24 + 40 * 256 * 4, 1, 0)
        for raw in (custom, custom[:-1], custom + b"x", b"broken", BUNDLED.read_bytes()):
            self.profile.write_bytes(raw)
            self.assertEqual(self.start(), self.args)
            self.assertEqual(self.profile.read_bytes(), raw)
        self.profile.unlink()
        self.assertEqual(self.start(), self.args)
        self.assertFalse(self.profile.exists())

    def test_symlink_to_stock_is_an_explicit_profile(self):
        target = self.profile.with_name("my-profile.bin")
        self.profile.rename(target)
        try:
            self.profile.symlink_to(target)
        except OSError as e:
            self.skipTest(str(e))
        self.assertEqual(self.start(), self.args)

    def test_corrupt_missing_or_unreadable_bundle_keeps_original_profile(self):
        bundle = self.profile.with_name("bundle.bin")
        raw = BUNDLED.read_bytes()
        with mock.patch.object(F, "CALIBRATED_PROFILE_FILE", bundle):
            self.assertEqual(self.start(), self.args)
            for blob in (raw[:-1], b"BAD!" + raw[4:], raw[:24] + raw[28:32] + raw[28:], raw[:-4] + b"\xff" * 4):
                bundle.write_bytes(blob)
                self.assertEqual(self.start(), self.args)
            with mock.patch.object(Path, "open", side_effect=PermissionError):
                self.assertEqual(self.start(), self.args)
