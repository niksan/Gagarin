"""Bounded GGUF reads and reuse of data within one local import preview."""

import io
import struct
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

from strata_control import gguf_preflight as gguf, models, retired
from strata_control.profiles import ProfileError
from tests.terminal.launch_support import Home
from tests.terminal.test_own_files import IQ3XXS, Q2, gguf_bytes, string
from tests.terminal.test_q36_types import q36_gguf


class TokenizerArrays(unittest.TestCase):
    def test_batch_reads_stop_at_the_last_string(self):
        # The second length crosses a block boundary. Some strings span several blocks.
        strings = ["x" * (65536 - 11), "y" * 140000] + ["", "é", "abc"] * 4000
        data = struct.pack("<IQ", 8, len(strings)) + b"".join(map(string, strings))
        stream = io.BytesIO(data + b"next")
        reader = gguf._Reader(stream, len(data) + 4)
        with mock.patch.object(stream, "read", wraps=stream.read) as reads:
            self.assertEqual(reader.value(9), (8, len(strings)))
            self.assertLess(reads.call_count, 100)
            self.assertLessEqual(max(call.args[0] for call in reads.call_args_list), 65536)
        self.assertEqual(reader.used, len(data))
        self.assertEqual(stream.tell(), len(data))
        self.assertEqual(reader.take(4), b"next")

    def test_the_same_limits_apply_to_every_string(self):
        prefix = struct.pack("<IQ", 8, 2) + string("ok")
        for tail, message in [(b"\x00" * 7, "bounded"), (string("hi")[:-1], "bounded"),
                              (struct.pack("<Q", gguf.MAX_STRING_BYTES + 1), "too large")]:
            data = prefix + tail
            with self.subTest(message=message), self.assertRaisesRegex(ProfileError, message):
                gguf._Reader(io.BytesIO(data), len(data)).value(9)
        data = prefix + string("hi")
        with mock.patch.object(gguf, "MAX_HEADER_BYTES", len(data) - 1), self.assertRaisesRegex(ProfileError, "bounded"):
            gguf._Reader(io.BytesIO(data), len(data)).value(9)


class LocalImport(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.home = stack.enter_context(Home()).base
        self.model = self.home / "renamed.gguf"
        self.types = {"blk.0.ffn_gate_exps.weight": 12, "blk.0.ffn_up_exps.weight": 12}

    def write_model(self, names=()):
        source = q36_gguf(self.types)
        fields = b"".join(string("general.name") + struct.pack("<IQ", 8, len(name)) + name for name in names)
        self.model.write_bytes(source[:16] + struct.pack("<Q", 4 + len(names)) + fields + source[24:] + bytes(32))

    def test_no_second_metadata_pass_for_qwen_or_its_optional_label(self):
        with mock.patch.object(gguf, "_native_inspect", return_value=None), \
                mock.patch.object(gguf, "tensor_types", wraps=gguf.tensor_types) as types, \
                mock.patch.object(gguf, "general_name", wraps=gguf.general_name) as name:
            for names, expected in [((), "renamed"), ((b"first", b"second"), "first"), ((b"\xff",), "renamed")]:
                self.write_model(names)
                plan = models.plan_import(str(self.model))
                self.assertEqual(plan["issues"], [])
                self.assertEqual(plan["candidate_selection"]["suggested_label"], expected)
                self.assertEqual(plan["metadata"], gguf.inspect_metadata(self.model))
            self.types["blk.0.ffn_up_exps.weight"] = 1  # Unsupported loader type, despite valid GGUF geometry.
            self.write_model()
            self.assertIn("unsupported_or_missing_architecture", models.plan_import(str(self.model))["issues"])
            types.assert_not_called()
            name.assert_not_called()

    def test_native_summary_still_requires_python_loader_checks_and_label(self):
        self.write_model([b"from file"])
        summary = gguf.inspect_metadata(self.model)
        with mock.patch.object(gguf, "_native_inspect", return_value=summary):
            self.assertEqual(models.plan_import(str(self.model))["candidate_selection"]["suggested_label"], "from file")
            self.types["blk.0.ffn_up_exps.weight"] = 1
            self.write_model()
            self.assertIn("unsupported_or_missing_architecture", models.plan_import(str(self.model))["issues"])

    def test_an_oversized_key_reaches_the_normal_import_validation(self):
        self.model.write_bytes(b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, (1 << 64) - 1))
        self.assertIsNone(retired.gguf_arch(self.model))
        result = models.plan_import(str(self.model))
        self.assertIn("GGUF metadata string is too large", " ".join(result["issues"]))
        self.assertEqual(result["file_set_status"], "invalid_or_incomplete")
        self.write_model()
        self.assertEqual(retired.gguf_arch(self.model), "qwen35moe")
        self.assertEqual(models.plan_import(str(self.model))["issues"], [])

    def test_fingerprints_are_indexed_once_per_preview(self):
        for name in Q2 + IQ3XXS:
            (self.home / name).write_bytes(gguf_bytes(["Q2_0"]))
        read = Path.read_text
        with mock.patch.object(Path, "read_text", autospec=True, side_effect=read) as reads:
            for expected in (1, 2):
                result = models.plan_import(str(self.home))
                self.assertIn("multiple_model_groups", result["issues"])
                self.assertEqual({row["model"] for row in result["folder_holds"]}, {"Q2_0", "IQ3_XXS"})
                self.assertEqual(sum(call.args[0].name == "gguf_fingerprints.json" for call in reads.call_args_list), expected)
