"""Limit I/O during one launch preview, while keeping the next preview fresh."""
import os
import subprocess
from unittest import TestCase, mock

from strata_cli.launch.catalog import DISK, FITS, ModelRow, plan_snapshot
from strata_control import drafting, engine_component as ec
from tests.terminal.launch_support import Home, catalog


class PreviewIO(TestCase):
    def test_only_inspect_partial_files_when_the_full_download_might_not_fit(self):
        with Home() as home:
            cat = catalog()
            row = ModelRow("qwen", "Qwen", "IQ3_S", "iq3_s", "", 10.0, 0, 0, 0,
                           FITS, "fits", False, False, False)
            folder = home.base / "models" / "IQ3_S"
            folder.mkdir(parents=True)
            with mock.patch.object(cat, "data_dir", return_value=home.base), \
                    mock.patch.object(cat, "model_folder", wraps=cat.model_folder) as lookup:
                cat.apply_disk([row], {"disk_free_gb": 17.999})
                self.assertEqual((row.verdict, row.disk_need_gb), (DISK, 18.0))
                # Exactly enough room for the full download and the 8 GB reserve.
                cat.apply_disk([row], {"disk_free_gb": 18.0})
                self.assertEqual((row.verdict, row.disk_free_gb), (FITS, None))
                self.assertEqual(lookup.call_count, 1)
                with (folder / "weights.gguf").open("wb") as partial:
                    partial.truncate(2_000_000)
                cat.apply_disk([row], {"disk_free_gb": 17.999})
                self.assertEqual(row.verdict, FITS)
                self.assertEqual(lookup.call_count, 2)

    def test_one_backend_probe_per_preview_and_explicit_choice_always_wins(self):
        with Home(), mock.patch.object(ec, "host_platform", return_value="linux-x86_64"), \
                mock.patch.object(ec, "nvidia_smi_path", return_value="nvidia-smi"), \
                mock.patch.object(ec.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "RTX")) as tool:
            os.environ.pop(ec.ENV_BACKEND, None)
            cat = catalog()
            with plan_snapshot(cat):
                self.assertEqual(ec.status()["backend"], "cuda")
                self.assertEqual(ec.detect_backend({ec.ENV_BACKEND: "sycl"}), ("sycl", "environment"))
                self.assertEqual(ec.detect_backend(), ("cuda", "nvidia-smi"))
                self.assertEqual(tool.call_count, 1)
            with plan_snapshot(cat):
                self.assertEqual(ec.detect_backend(), ("cuda", "nvidia-smi"))
                self.assertEqual(tool.call_count, 2)

    def test_card_capacity_is_shared_only_for_the_same_device_and_preview(self):
        with Home(), mock.patch("serve.telemetry.gpu_reader") as gpu:
            cat = catalog()
            reader = gpu.return_value
            reader.ok.return_value = True
            reader.read.side_effect = [{"mem_total": gib << 30} for gib in (24, 16, 8, 12)]
            with plan_snapshot(cat):
                self.assertEqual(drafting.card_vram_mib({}, "cuda"), 24576)
                self.assertEqual(drafting.card_vram_mib({"gpu": [0]}, "cuda"), 24576)
                self.assertEqual(drafting.card_vram_mib({"gpu": 1}, "cuda"), 16384)
                self.assertEqual(drafting.card_vram_mib({"gpu": 0}, "hip"), 8192)
                self.assertIsNone(drafting.card_vram_mib({"gpu": [0, 1]}, "cuda"))
                self.assertIsNone(drafting.card_vram_mib({"gpu": 0}, "cuda", ["sm_121"]))
            self.assertEqual(drafting.card_vram_mib({}, "cuda"), 12288)
            self.assertEqual(gpu.call_args_list, [mock.call(0, amd=False), mock.call(1, amd=False),
                                                  mock.call(0, amd=True), mock.call(0, amd=False)])
