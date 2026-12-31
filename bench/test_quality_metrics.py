"""CPU checks for the raw-logit comparator."""

import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def dump(*values):
    return struct.pack(f"<{len(values)}f", *values)


class QualityTests(unittest.TestCase):
    def compare(self, ref, cand, *options, status=0):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.write_bytes(ref)
            b.write_bytes(cand)
            run = subprocess.run(
                [sys.executable, Path(__file__).with_name("quality_metrics.py"),
                 "--ref", a, "--cand", b, "--vocab", "2", *options],
                capture_output=True, text=True,
            )
        self.assertEqual(run.returncode, status, run.stderr or run.stdout)
        if status == 2:
            self.assertFalse(run.stdout)
            self.assertIn("error:", run.stderr)
            return
        return json.loads(run.stdout)

    def test_exact_and_signed_zero(self):
        same = self.compare(dump(0, 0), dump(0, 0), "--require-identical")
        self.assertEqual(same["different_rows"], 0)
        self.assertIsNone(same["first_difference"])
        self.assertIsNone(same["worst_tv"])
        diff = self.compare(dump(0, 0), dump(-0., 0), "--max-tv-mean", "0",
                            "--require-identical", status=1)
        self.assertEqual(diff["tv_mean"], 0)
        self.assertEqual(diff["failed"], ["different_rows"])

    def test_known_distributions_and_corruption(self):
        # A constant shift is byte-visible. A later swap changes the distribution.
        out = self.compare(dump(0, 0, 2, 1, 4, 0), dump(0, 0, 3, 2, 0, 4),
                           "--max-confident-flips", "0", "--max-flips", "1", status=1)
        tv = math.tanh(2)
        self.assertEqual(out["rows"], 3)
        self.assertEqual(out["different_rows"], 2)
        self.assertEqual(out["first_difference"]["row"], 1)
        self.assertEqual(out["worst_tv"]["row"], 2)
        self.assertEqual(out["worst_tv"]["ref_argmax"], 0)
        self.assertEqual(out["worst_tv"]["cand_argmax"], 1)
        self.assertAlmostEqual(out["tv_mean"], tv / 3)
        self.assertAlmostEqual(out["kld_mean"], 4 * tv / 3)
        self.assertEqual(out["flips"], 1)
        self.assertEqual(out["confident_flips_p90"], 1)
        self.assertEqual(out["failed"], ["confident_flips"])

    def test_ties_margin_and_kl_direction(self):
        out = self.compare(dump(0, 0, 1, 0), dump(0, 2, 0, 1))
        self.assertEqual(out["flips"], 2)
        self.assertEqual(out["confident_flips"], 1)
        self.assertEqual(out["confident_flips_p90"], 0)
        self.assertAlmostEqual(out["first_difference"]["kld"], math.log(math.cosh(1)))

    def test_cvar_rounds_up_and_extreme_logits(self):
        out = self.compare(dump(10000, -10000) * 101,
                           dump(10000, -10000) * 100 + dump(-10000, 10000),
                           "--max-cvar1", "0.5", "--max-cvar10", "0.09", status=1)
        self.assertEqual(out["cvar1"], 1 / 2)
        self.assertEqual(out["cvar10"], 1 / 11)
        self.assertEqual(out["worst_tv"]["kld"], 20000)
        self.assertEqual(out["failed"], ["cvar10"])

    def test_invalid_inputs(self):
        row = dump(0, 1)
        for bad in (b"", row[:-1], row + dump(1), row * 2):
            self.compare(row, bad, status=2)
        for bad in (b"", row[:-1], row + dump(1)):
            self.compare(bad, bad, status=2)
        for value in (math.inf, -math.inf, math.nan):
            bad = dump(1, value)
            self.compare(row, bad, status=2)
            self.compare(bad, bad, status=2)
        for option in (("--expect-rows", "2"), ("--vocab", "1"), ("--max-tv-mean", "nan"),
                       ("--max-kld-mean", "inf"), ("--max-flips", "-1")):
            self.compare(row, row, *option, status=2)


if __name__ == "__main__":
    unittest.main()
