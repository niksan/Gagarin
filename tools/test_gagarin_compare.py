"""Offline checks for Gagarin HTTP timing, grading and A/B reports."""
import contextlib
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .bench import gagarin_cases as cases, gagarin_compare as compare, gagarin_metrics as metrics, gagarin_report
else:
    from bench import gagarin_cases as cases, gagarin_compare as compare, gagarin_metrics as metrics, gagarin_report


class Measurements(unittest.TestCase):
    def test_hashes_include_reasoning_without_saving_it(self):
        message = {"role": "assistant", "content": "да", "reasoning_content": "private"}
        request = cases.warmup("muse")
        with patch.object(cases.http.client, "HTTPConnection") as server, \
                patch.object(metrics.subprocess, "check_output", return_value="2048\n") as sample:
            response = server.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(dict(
                model=request["model"], choices=[dict(message=message, finish_reason="stop")], usage={}))
            first = cases.run(request, 8123)
            sample.assert_not_called()
            monitored = cases.run(request, 8123, gpu=0)
            server.assert_called_with("127.0.0.1", 8123, timeout=None)
        self.assertNotIn("private", json.dumps(first))
        self.assertEqual(first["message_sha256"], metrics.fingerprint(message))
        self.assertEqual(first["content_sha256"], metrics.fingerprint("да"))
        self.assertEqual(monitored["gpu_peak_mib"], 2048)
        self.assertGreaterEqual(monitored["gpu_samples"], 1)

    def test_cold_means_explicit_zero_in_every_counter(self):
        for timing in ({"cache_n": 0}, {"cached_tokens": 0}, {"reused": 0}):
            self.assertTrue(metrics.uncached(dict(usage={}, timings=timing)))
        for timing in ({}, {"cache_n": None}, {"cache_n": False}, {"reused": 1}):
            self.assertFalse(metrics.uncached(dict(usage={}, timings=timing)))
        usage = {"prompt_tokens_details": {"cached_tokens": 0}}
        self.assertFalse(metrics.uncached(dict(usage=usage, timings={"cache_n": 1})))
        self.assertFalse(metrics.uncached(dict(usage=dict(usage, cached_tokens=2), timings={"cache_n": 0})))

    def test_http_timer_conventions_and_units(self):
        for model in cases.MODELS:
            usage = dict(prompt_tokens=20, completion_tokens=7)
            timing = dict(n=20, pp_s=0.25, seconds=0.125, cached_tokens=0) if model == "muse" else dict(
                prompt_n=20, predicted_n=7, prompt_ms=250, predicted_ms=125, cache_n=0)
            row = dict(model=cases.MODELS[model], finish="stop", usage=usage, timings=timing, wall_s=.4)
            self.assertEqual(metrics.measurement(row), dict(n=20, out=7, timed=6 if model == "muse" else 7,
                                                           pp_s=.25, tg_s=.125, wall_s=.4))
            with self.assertRaisesRegex(ValueError, "total_tokens"):
                metrics.measurement(dict(row, usage=dict(usage, total_tokens=26)))
            for bad in (None, float("nan"), 0, -1):
                with self.assertRaises(ValueError):
                    metrics.measurement(dict(row, wall_s=bad))


class Compare(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.a, self.b, self.c, self.d = (Path(root.name) / key for key in "abcd")
        self.tasks = {name: ([{"role": "user", "content": name}], {"answer": "A"})
                      for name in cases.CATALOG["suites"]["common-3"]}

    def write(self, folder, scale=1, model="qwen4", monitor=False, **overrides):
        folder.mkdir()
        request = cases.parameters(model)
        for index, (name, (prompt, _)) in enumerate(self.tasks.items(), 1):
            text = "The correct answer is (A)"
            row = dict(model=request["model"], parameters=request, content=text, finish="stop",
                       message_sha256=metrics.fingerprint({"content": text}), wall_s=scale * 2,
                       usage=dict(prompt_tokens=100 * index, completion_tokens=10),
                       timings=dict(cache_n=0, prompt_n=100 * index, predicted_n=10,
                                    prompt_ms=500 * scale, predicted_ms=index * 100 * scale))
            if model == "muse":
                row["timings"] = dict(n=100 * index, cached_tokens=0, pp_s=0.5 * scale, seconds=index * 0.1 * scale)
            if monitor:
                row.update(gpu=0, gpu_samples=index, gpu_peak_mib=1000 + index)
            if index == 1:
                row.update(overrides)
            cases.save_result(folder, "common-3", name, prompt, row)

    def test_run_excludes_warmup_and_does_not_grade(self):
        argv = ["cases", "common-3", "--model", "qwen4", "--run", str(self.a)]
        with patch("sys.argv", argv), patch.object(cases.os, "umask") as umask, patch("builtins.print"), \
                patch.object(cases, "load_cases", return_value=self.tasks), patch.object(cases, "grade") as grade, \
                patch.object(cases.http.client, "HTTPConnection") as server:
            response = server.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(dict(
                model=cases.MODELS["qwen4"], choices=[dict(message={"content": "answer"}, finish_reason="stop")],
                usage=dict(prompt_tokens=7, completion_tokens=2),
                timings=dict(prompt_n=7, predicted_n=2, prompt_ms=3, predicted_ms=1, cache_n=0)))
            cases.main()
            umask.assert_not_called()
            grade.assert_not_called()
            calls = server.return_value.request.call_args_list
            self.assertEqual(len(calls), 4)
            self.assertEqual(json.loads(calls[0].args[2]), cases.warmup("qwen4"))
        _, rows = compare.load_run(self.a)
        if cases.os.name == "posix":
            self.assertEqual((self.a / "a07.json").stat().st_mode & 0o077, 0)
        self.assertEqual(list(rows), list(self.tasks))
        self.assertTrue(all(row["message"] and row["passed"] is None for row in rows.values()))

    def test_multiple_pairs_use_totals_not_mean_of_speeds(self):
        for path, scale in ((self.a, 2), (self.b, 1), (self.c, 4), (self.d, 2)):
            self.write(path, scale)
        with patch.object(cases, "grade") as grade:
            report = compare.compare([self.a, self.b, self.c, self.d])
            grade.assert_not_called()
        self.assertEqual(len(report["pairs"]), 2)
        b = report["totals"]["B"]
        self.assertEqual(b["requests"], 6)
        self.assertEqual(b["graded"], 0)
        self.assertIsNone(b["passed"])
        self.assertAlmostEqual(b["generation_tok_s"], 60 / 1.8)
        self.assertEqual(b["wall_s"], 18)
        self.assertEqual(report["totals"]["delta_pct"],
                         dict(prefill_tok_s=100, generation_tok_s=100, wall_s=-50))
        self.assertEqual(gagarin_report.report([self.b, self.d])["totals"], b)

    def test_report_for_each_model_pools_memory_and_timed_tokens(self):
        for model, folder in zip(("qwen4", "muse", "nemo"), (self.a, self.b, self.c)):
            self.write(folder, model=model, monitor=True, think=0)
            data = gagarin_report.report([folder])
            self.assertEqual(data["model"], cases.MODELS[model])
            self.assertIsNone(data["window"])
            self.assertEqual(data["totals"]["gpu_samples"], 6)
            self.assertEqual(data["totals"]["gpu_peak_mib"], 1003)
            self.assertEqual(data["totals"]["timed"], 27 if model == "muse" else 30)
            self.assertEqual(data["cases"][0]["think"], 0)
            self.assertAlmostEqual(data["cases"][0]["generation_tok_s"], 90 if model == "muse" else 100)
            self.assertAlmostEqual(data["totals"]["generation_tok_s"], 45 if model == "muse" else 50)

    def test_report_rejects_mixed_sampling_and_invalid_context(self):
        self.write(self.a)
        self.write(self.b, monitor=True)
        with self.assertRaisesRegex(ValueError, "GPU sampling"):
            gagarin_report.report([self.a, self.b])
        with self.assertRaisesRegex(ValueError, "context window"):
            gagarin_report.report([self.a], ctx=305)

    def test_report_cli_writes_metrics_only_in_manifest_order(self):
        self.write(self.a)
        self.write(self.b, scale=2)
        target = self.a.parent / "export.csv"
        cmd = [sys.executable, "-B", str(Path(gagarin_report.__file__).resolve()), str(self.a), str(self.b),
               "--ctx", "512k", "--csv", str(target)]
        raw = subprocess.check_output(cmd, cwd=target.parent, text=True)
        data = json.loads(raw)
        self.assertEqual(data["window"], 524288)
        self.assertNotIn("gpu_peak_mib", data["totals"])
        text = target.read_text()
        self.assertNotIn("correct answer", text + raw)
        self.assertNotIn("message_sha256", text + raw)
        reader = csv.DictReader(io.StringIO(text))
        with (cases.ROOT / "docs/gagarin/qwen4-rtx3090.csv").open() as published:
            headers = next(csv.reader(published))
        self.assertEqual(reader.fieldnames[:len(headers)], headers)
        rows = list(reader)
        self.assertEqual([r["case"] for r in rows], list(self.tasks) * 2)
        self.assertEqual([r["run"] for r in rows], ["1"] * 3 + ["2"] * 3)
        self.assertEqual(rows[0]["window"], "512K")
        for key in ("gpu_peak_mib", "gpu_samples", "gpu", "think", "passed"):
            self.assertEqual(rows[0][key], "")
        self.assertEqual(float(rows[0]["prefill_tok_s"]), 200)
        self.assertEqual(subprocess.run(cmd, cwd=target.parent, capture_output=True).returncode, 2)
        self.assertEqual(target.read_text(), text)

    def test_archive_uses_exact_key_and_device_peak(self):
        body = cases.request("nemo", "window", "archive", [])
        prompt = body.pop("messages")
        for folder, answer, peak in ((self.a, compare.window.KEY, 200), (self.b, "wrong", 250)):
            row = dict(model=body["model"], parameters=body, content=answer, finish="stop", window=262144,
                       timings=dict(cache_n=0, prompt_n=260111, predicted_n=5, prompt_ms=250, predicted_ms=25),
                       usage=dict(prompt_tokens=260111, completion_tokens=5), wall_s=.3,
                       gpu=0, gpu_samples=2, gpu_peak_mib=peak)
            folder.mkdir()
            cases.save_result(folder, "window", "archive", prompt, row)
        report = compare.compare([self.a, self.b])
        self.assertEqual(report["totals"]["A"]["passed"], 1)
        self.assertEqual(report["totals"]["B"]["passed"], 0)
        self.assertEqual(report["totals"]["delta_pct"]["gpu_peak_mib"], 25)
        self.assertEqual(report["pairs"][0]["changed"]["passed"], ["archive"])
        with self.assertRaisesRegex(ValueError, "window"):
            gagarin_report.report([self.a], ctx=524288)
        self.assertEqual(gagarin_report.report([self.a])["totals"], report["totals"]["A"])

    def test_grading_is_explicit_and_bound_to_result_bytes(self):
        self.write(self.a)
        self.write(self.b)
        with patch("sys.argv", ["cases", "common-3", "--grade", str(self.a)]), \
                patch.object(cases, "load_cases", return_value=self.tasks), patch("builtins.print"):
            self.assertEqual(cases.main(), 0)
        a = compare.compare([self.a, self.b])["totals"]["A"]
        self.assertEqual(a["passed"], a["graded"])
        self.assertEqual(a["passed"], 3)
        file = self.a / "algo03.json"
        file.write_bytes(file.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "stale"):
            compare.compare([self.a, self.b])
        with self.assertRaisesRegex(ValueError, "stale"):
            gagarin_report.report([self.a])

    def test_compare_detects_reasoning_change_and_unknown_legacy_hash(self):
        self.write(self.a)
        for folder, digest in ((self.b, "9" * 64), (self.c, None)):
            self.write(folder, message_sha256=digest)
            with patch("sys.argv", ["compare", "--require-identical", str(self.a), str(folder)]), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(compare.main(), 1)
            pair, = json.loads(output.getvalue())["pairs"]
            self.assertEqual(pair["changed"]["content"], [])
            self.assertEqual(pair["changed"]["message"] if digest else pair["unknown_message"], ["algo03"])

    def test_incompatible_or_incomplete_runs_are_rejected(self):
        self.write(self.a)
        self.write(self.b)
        path = self.b / "algo03.json"
        original = json.loads(path.read_bytes())
        for fields in ({"finish": "length"}, {"messages_sha256": "1" * 64}, {"model": cases.MODELS["muse"]},
                       {"gpu_samples": 1}, {"gpu": 0, "gpu_peak_mib": 1}, {"think": False}, {"window": True},
                       {"timings": dict(original["timings"], cache_n=1)}, {"timings": None},
                       {"timings": dict(original["timings"], predicted_n=9)}, {"content_sha256": "2" * 64},
                       *({"parameters": dict(original["parameters"], **changes)} for changes in
                         ({"seed": 41}, {"temperature": 1}, {"stream": 0}, {"prefix_cache": 0},
                          {"reasoning_effort": "low"}, {"max_tokens": 32}))):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(original, **fields)))
                compare.compare([self.a, self.b])
        path.unlink()
        for paths in ([self.a, self.b], [self.a, self.a], [self.a]):
            with self.assertRaises(ValueError):
                compare.compare(paths)


if __name__ == "__main__":
    unittest.main()
