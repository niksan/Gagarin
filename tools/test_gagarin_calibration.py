"""Synthetic, CPU-only checks of prefill calibration and the local cache."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .gagarin_runtime import calibration
else:
    from gagarin_runtime import calibration


def run(pp=10, **changes):
    row = dict(case="private", input_hash="a" * 64, output_hash="b" * 64, n=1000, out=100,
               pp_s=pp, tg_s=100, wall_s=112, passed=True, cached=0, finish="stop")
    return [dict(row, **changes)]


class Decision(unittest.TestCase):
    def test_pool_times_for_unequal_requests(self):
        def batch(short, long):
            return run(short) + run(long, n=9000, case="long", input_hash="c" * 64)

        report = calibration.choose([batch(1, 9), batch(1, 9)], [batch(2, 6), batch(2, 6.1)])
        self.assertTrue(report["valid"])
        self.assertTrue(report["accepted"])
        self.assertEqual(report["threshold_pct"], 3)
        first, second = report["pairs"]
        self.assertEqual(first["delta_pct"], dict(prefill_tok_s=25, generation_tok_s=0, wall_s=0))
        self.assertAlmostEqual(second["delta_pct"]["prefill_tok_s"], 100 * (10 / 8.1 - 1), places=5)
        self.assertAlmostEqual(report["totals"]["delta_pct"]["prefill_tok_s"], 100 * (20 / 16.1 - 1), places=5)
        self.assertNotIn("private", json.dumps(report, allow_nan=False))

    def test_each_pair_must_beat_the_floor_and_repeat_noise(self):
        for control, candidate, floor, threshold in (
            ([run(103), run(103)], [run(100), run(100)], .03, 3),
            ([run(), run()], [run(8), run(8)], .25, 25),
            ([run(), run(12)], [run(9), run(10.8)], .03, 20),
            ([run(), run()], [run(8), run(9.8)], .03, 22.5),
        ):
            with self.subTest(threshold=threshold):
                result = calibration.choose(control, candidate, min_gain=floor)
                self.assertTrue(result["valid"])
                self.assertFalse(result["accepted"])
                self.assertEqual(result["threshold_pct"], threshold)

    def test_one_regression_cannot_be_hidden_by_other_pairs(self):
        for args, reason in ((dict(tg_s=104), "generation regression"),
                             (dict(wall_s=116), "wall time regression")):
            with self.subTest(args=args):
                result = calibration.choose([run(), run()], [run(8), run(8, **args)])
                self.assertTrue(result["valid"])
                self.assertFalse(result["accepted"])
                self.assertEqual(result["reason"], reason)
        self.assertTrue(calibration.choose([run(), run()], [run(8, tg_s=102), run(8)])["accepted"])

    def test_invalid_experiments_cannot_recommend_either_width(self):
        for change in (dict(passed=None), dict(passed=False), dict(passed=1), dict(finish="length"),
                       dict(cached=1), dict(cached=False), dict(input_hash="0" * 64), dict(output_hash="f" * 64),
                       dict(output_hash=None), dict(input_hash="bad"), dict(n=999), dict(out=99),
                       dict(n=True), dict(out=0), dict(pp_s=float("nan")), dict(wall_s=float("inf")),
                       dict(tg_s=-1), dict(pp_s=0), dict(wall_s=True), dict(case="other")):
            with self.subTest(change=change):
                result = calibration.choose([run(), run()], [run(8), run(8, **change)])
                self.assertFalse(result["valid"])
                self.assertFalse(result["accepted"])
                self.assertTrue(result["reason"])
                json.dumps(result, allow_nan=False)

    def test_require_complete_repeats_and_consistent_messages(self):
        a = [run(), run()]
        b = [run(8), run(8)]
        for control, candidate in ((a[:1], b[:1]), (a, b[:1]), (a, [run(8), []]),
                                   (a, [run(8), run(8) * 2]), (a, [run(8), [None]]),
                                   ([run(), run(out=1)], [run(8), run(8, out=1)])):
            self.assertFalse(calibration.choose(control, candidate)["valid"])
        for key in run()[0]:
            series = [run(), run()]
            del series[1][0][key]
            self.assertFalse(calibration.choose(series, b)["valid"], key)
        for floor in (-1, float("nan"), True):
            self.assertFalse(calibration.choose(a, b, min_gain=floor)["valid"])


class Cache(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.weights = self.root / "weights"
        self.weights.write_bytes(b"tiny")
        self.exe = self.root / "runner"
        self.exe.touch()
        self.args = dict(model="qwen4", device_signature=["GPU-1", "driver"], context=32768,
                         files=[self.exe, self.weights], settings=dict(seed=42, profile="test"))
        self.key = calibration.fingerprint(**self.args)
        self.win = calibration.choose([run(), run()], [run(8), run(8)])

    def test_key_uses_file_metadata_and_settings(self):
        with patch.object(Path, "open", side_effect=AssertionError("must not read files")):
            same = dict(self.args, files=[self.weights, self.exe], settings=dict(profile="test", seed=42))
            self.assertEqual(self.key, calibration.fingerprint(**same))
        for change in (dict(model="muse"), dict(device_signature=["GPU-1", "other"]),
                       dict(context=262144), dict(settings=dict(seed=0)), dict(files=[self.exe])):
            self.assertNotEqual(self.key, calibration.fingerprint(**dict(self.args, **change)))
        stamp = self.weights.stat().st_mtime_ns
        os.utime(self.weights, ns=(stamp, stamp + 2_000_000_000))
        self.assertNotEqual(self.key, calibration.fingerprint(**self.args))
        self.exe.unlink()
        with self.assertRaises(OSError):
            calibration.fingerprint(**self.args)

    def test_publish_only_the_decision_and_preserve_it_on_failure(self):
        def read():
            return calibration.load(self.cache, self.key, [128, 256])

        self.assertIsNone(read())
        self.assertFalse(self.cache.exists())
        self.assertTrue(calibration.store(self.cache, self.key, 256, self.win))
        self.assertEqual(read(), 256)
        self.assertIsNone(calibration.load(self.cache, self.key, [128]))
        entry, = self.cache.iterdir()
        self.assertEqual(json.loads(entry.read_bytes()), dict(key=self.key, width=256))
        if os.name == "posix":
            self.assertEqual(entry.stat().st_mode & 0o077, 0)
        keep = calibration.choose([run(), run()], [run(), run()])
        with patch.object(os, "replace", side_effect=OSError("interrupted")):
            self.assertFalse(calibration.store(self.cache, self.key, 128, keep))
        self.assertEqual(list(self.cache.iterdir()), [entry])
        self.assertEqual(read(), 256)
        self.assertTrue(calibration.store(self.cache, self.key, 128, keep))
        self.assertEqual(read(), 128)
        invalid = calibration.choose([run(), run()], [run(8), run(8, passed=False)])
        self.assertFalse(calibration.store(self.cache, self.key, 256, invalid))
        self.assertEqual(read(), 128)

    def test_inconsistent_reports_are_never_published(self):
        for change in (dict(accepted=False), dict(pairs=[None, None]), dict(totals={}),
                       dict(threshold_pct=float("nan")), dict(threshold_pct=50)):
            self.assertFalse(calibration.store(self.cache, self.key, 256, dict(self.win, **change)))
        self.assertFalse(self.cache.exists())

    @unittest.skipUnless(os.name == "posix", "requires POSIX symlink and FIFO support")
    def test_do_not_follow_symlinks_or_block_on_special_files(self):
        self.assertTrue(calibration.store(self.cache, self.key, 128, self.win))
        entry, = self.cache.iterdir()
        original = entry.rename(self.root / "elsewhere")
        entry.symlink_to(original)
        self.assertIsNone(calibration.load(self.cache, self.key, [128]))
        self.assertFalse(calibration.store(self.cache, self.key, 256, self.win))
        entry.unlink()
        os.mkfifo(entry)
        self.assertIsNone(calibration.load(self.cache, self.key, [128]))

    def test_corruption_and_unsafe_keys_are_cache_misses(self):
        self.assertFalse(calibration.store(self.cache, "../escape", 128, self.win))
        self.assertFalse(calibration.store(self.cache, self.key, True, self.win))
        self.assertFalse(calibration.store(self.cache, self.key, 128, {}))
        self.assertTrue(calibration.store(self.cache, self.key, 128, self.win))
        entry, = self.cache.iterdir()
        for payload in (b"", b"\xff", b"[]", b" " * 513 + entry.read_bytes(),
                        entry.read_bytes().replace(b'"width":', b'"width": 1, "width":'),
                        json.dumps(dict(key="0" * 64, width=128)).encode(),
                        json.dumps(dict(key=self.key, width=128.0)).encode(),
                        json.dumps(dict(key=self.key, width=True)).encode()):
            entry.write_bytes(payload)
            self.assertIsNone(calibration.load(self.cache, self.key, [1, 128]))


if __name__ == "__main__":
    unittest.main()
