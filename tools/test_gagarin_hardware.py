"""GPU selection and memory policies using synthetic nvidia-smi output."""
from dataclasses import replace
import os
import subprocess
import unittest
from unittest.mock import patch

if __package__:
    from .gagarin_runtime import hardware
else:
    from gagarin_runtime import hardware


UUID = "GPU-12345678-1000-4000-9000-123456789abc"
AMPERE = f"00000000:0A:00.0, {UUID}, NVIDIA GeForce RTX 3090, 8.6, 24576, 23000, 580.196.11, [N/A]\n"
ADA = ("00000000:07:00.0, GPU-12345678-2000-4000-9000-123456789abc, "
       "NVIDIA GeForce RTX 4090, 8.9, 24576, 23800, 580.196.11, Disabled\n")


class Discovery(unittest.TestCase):
    def probe(self, output=AMPERE, **env):
        with patch.dict(os.environ, env, clear=True), patch.object(
            subprocess, "check_output", return_value=output
        ):
            device = hardware.detect()
            self.assertEqual(dict(os.environ), env)
            return device

    def test_single_gpu_preview(self):
        for env in ({}, {"CUDA_VISIBLE_DEVICES": "0"}, {"CUDA_VISIBLE_DEVICES": UUID}):
            with self.subTest(env=env):
                device = self.probe(**env)
                self.assertIsNotNone(device)
                self.assertTrue(device.sm86)
                self.assertEqual(device.summary(), dict(name="NVIDIA GeForce RTX 3090", capability="8.6",
                                                        total_mib=24576, free_mib=23000, driver="580.196.11"))

    def test_ambiguous_or_hidden_devices(self):
        self.assertIsNone(self.probe(AMPERE + ADA))
        for mask in ("", "-1", "1", "0,1", "MIG-123", "GPU-", "GPU-ffff"):
            with self.subTest(mask=mask):
                self.assertIsNone(self.probe(CUDA_VISIBLE_DEVICES=mask))
        for mask in ("1", "GPU-12345678", "1,0"):
            with self.subTest(mask=mask):
                self.assertIsNone(self.probe(AMPERE + ADA, CUDA_VISIBLE_DEVICES=mask))
        for mask in ("1,0", "2"):
            self.assertIsNone(self.probe(AMPERE + ADA, CUDA_VISIBLE_DEVICES=mask, CUDA_DEVICE_ORDER="PCI_BUS_ID"))

    def test_unique_uuid_prefix_or_explicit_pci_order(self):
        for rows in (ADA + AMPERE, AMPERE + ADA):
            self.assertEqual(self.probe(rows, CUDA_VISIBLE_DEVICES="GPU-12345678-1"), self.probe())
            for mask, expected in (("0", ADA), ("1", AMPERE)):
                self.assertEqual(self.probe(rows, CUDA_VISIBLE_DEVICES=mask, CUDA_DEVICE_ORDER="PCI_BUS_ID"),
                                 self.probe(expected))

    def test_command_gpu_overrides_parent_mask_and_uses_pci_order(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": UUID}, clear=True), patch.object(
            subprocess, "check_output", return_value=AMPERE + ADA
        ):
            self.assertTrue(hardware.detect().sm86)
            self.assertFalse(hardware.detect("0").sm86)
            self.assertTrue(hardware.detect("1").sm86)
            for gpu in ("0,1", "-1", "2"):
                self.assertIsNone(hardware.detect(gpu))

    def test_overrides_disable_parent_device_telemetry(self):
        for config in (dict(gpu=0), dict(gpu_roles={}), dict(env={"CUDA_VISIBLE_DEVICES": "1"}),
                       dict(backend="hip")):
            self.assertTrue(hardware.overrides_device(config))
        self.assertFalse(hardware.overrides_device({"env": {"NCX_PP_CHUNK": "4096"}}))

    def test_does_not_infer_a_single_gpu_from_a_partial_or_malformed_report(self):
        invalid = [("[N/A]", "Enabled"), ("23000", "-1"), ("23000", "24577"), ("23000", "2_3000"),
                   ("NVIDIA GeForce RTX 3090", UUID), ("8.6", "[N/A]"), ("24576", "[N/A]"),
                   ("580.196.11", ""), (UUID, ""), (UUID, "GPU-" + "0" * 36)]
        reports = ["", " ", "No devices were found", AMPERE + "corrupt"]
        reports.extend(AMPERE.replace(key, value) for key, value in invalid)
        for report in reports:
            with self.subTest(report=report):
                self.assertIsNone(self.probe(report))

    def test_unavailable_smi(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 2),
                      subprocess.CalledProcessError(1, "nvidia-smi")):
            with self.subTest(error=error), patch.object(subprocess, "check_output", side_effect=error):
                self.assertIsNone(hardware.detect())

    def test_signature_depends_on_driver_and_gpu_but_ignores_free_memory_and_uuid(self):
        card = self.probe()
        other = self.probe(AMPERE.replace("23000", "0").replace("GPU-123", "GPU-456"))
        self.assertEqual(card.signature, other.signature)
        for change in (dict(driver="590.12"), dict(total_mib=49152), dict(capability="8.9"),
                       dict(name="RTX A6000")):
            self.assertNotEqual(card.signature, replace(card, **change).signature)


class Policies(unittest.TestCase):
    def setUp(self):
        self.device = hardware.Device("NVIDIA GeForce RTX 3090", "8.6", 24576, 23000, "580.196.11")

    def test_unknown_hardware_preserves_catalog_policy(self):
        self.assertTrue(hardware.prefer_ampere(None))
        self.assertTrue(hardware.elastic_kv(None))
        self.assertEqual(hardware.kv_resident(None, 524288), 131072)

    def test_known_hardware_checks_capability_and_capacity(self):
        self.assertTrue(hardware.prefer_ampere(self.device))
        self.assertTrue(hardware.elastic_kv(self.device))
        for card in (replace(self.device, capability="8.9"),
                     replace(self.device, total_mib=20480, free_mib=20000)):
            self.assertFalse(hardware.prefer_ampere(card))
            self.assertFalse(hardware.elastic_kv(card))

    def test_resident_tiers_respect_the_660_mib_difference_and_never_grow_past_128k(self):
        for ctx in (262144, 524288):
            for free, positions in ((24576, 131072), (23000, 131072), (22999, 65536), (22340, 65536),
                                    (22339, 32768), (0, 32768)):
                with self.subTest(ctx=ctx, free=free):
                    self.assertEqual(hardware.kv_resident(replace(self.device, free_mib=free), ctx), positions)


if __name__ == "__main__":
    unittest.main()
