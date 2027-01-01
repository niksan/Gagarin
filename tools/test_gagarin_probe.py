"""Exercise the calibration lifecycle without starting a server or using a GPU."""
import json
from pathlib import Path
import signal
import subprocess
import unittest
from unittest.mock import Mock, call, patch

if __package__:
    from .gagarin_runtime import probe
    from .gagarin_runtime.config import Config
else:
    from gagarin_runtime import probe
    from gagarin_runtime.config import Config


class Probe(unittest.TestCase):
    def setUp(self):
        self.cmd = ["python", "server.py", "--host", "127.0.0.1", "--port", "8080"]
        self.model = "qwen4"
        self.requests = []
        self.socket = self.enterContext(patch.object(probe.socket, "socket"))
        self.sock = self.socket.return_value.__enter__.return_value
        self.sock.getsockname.return_value = ("127.0.0.1", 54321)
        self.launch = self.enterContext(patch.object(probe.subprocess, "Popen"))
        self.proc = self.launch.return_value
        self.proc.pid = 9101
        self.proc.poll.return_value = None
        self.kill = self.enterContext(patch.object(probe.os, "killpg", create=True))
        self.enterContext(patch.object(probe.signal, "SIGKILL", 9, create=True))
        self.http = self.enterContext(patch.object(probe.http.client, "HTTPConnection"))
        self.client = self.http.return_value
        self.client.getresponse.side_effect = self.response
        self.message = dict(content=probe.window.KEY, reasoning_content="checked")
        self.muse_blocks = iter((128, 256, 512))

    def response(self):
        result = Mock(status=200)
        args = self.client.request.call_args.args
        model_id = probe.cases.MODELS[self.model]
        if args[0] == "GET":
            self.assertEqual(args, ("GET", "/v1/models"))
            data = dict(data=[dict(id=model_id)])
        else:
            self.assertEqual(args[:2], ("POST", "/v1/chat/completions"))
            self.requests.append(json.loads(args[2]))
            timing = dict(cache_n=0, prompt_n=6100, predicted_n=10, prompt_ms=1000, predicted_ms=100)
            if self.model == "muse":
                timing = dict(cached_tokens=0, n=6100, pp_s=1, seconds=0.1, prefill=next(self.muse_blocks))
            data = dict(model=model_id, choices=[dict(message=self.message, finish_reason="stop")],
                        usage=dict(prompt_tokens=6100, completion_tokens=10), timings=timing)
        result.read.return_value = json.dumps(data).encode()
        return result

    def test_private_launch_and_two_cold_archives(self):
        cfg = Config(Path("original.json"), "test", dict(args=["--prefill", "512"], log="original.log"))
        cmd = [*self.cmd, "--config", str(cfg.path)]
        original = cmd.copy()

        def verify(command, **kwargs):
            self.assertEqual(command[5], "54321")
            self.assertEqual(command[3], "127.0.0.1")
            self.assertTrue(kwargs["start_new_session"])
            self.assertEqual(kwargs["env"]["STRATA_OFFLINE"], "1")
            self.assertEqual(kwargs["env"]["GLIMMER_CHUNK"], "1024")
            path = Path(command[-1])
            data = json.loads(path.read_bytes())
            self.assertEqual(data["args"], cfg.data["args"])
            self.assertEqual(data["port"], 54321)
            self.assertEqual(Path(data["log"]).parent, path.parent)
            return self.proc

        self.launch.side_effect = verify
        with patch.dict(probe.os.environ, GLIMMER_CHUNK="1024", STRATA_OFFLINE="0"):
            rows = probe.measure(self.model, cmd, cfg, 262144)
        self.assertEqual(cmd, original)
        self.assertEqual(cfg.data["log"], "original.log")
        self.assertFalse(Path(self.launch.call_args.args[0][-1]).parent.exists())
        self.sock.bind.assert_called_once_with(("127.0.0.1", 0))
        self.assertTrue(all(c.args == ("127.0.0.1", 54321) for c in self.http.call_args_list))
        self.assertEqual(self.requests[0], probe.cases.warmup(self.model))
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(len(rows), 2)
        for size, request, row in zip((8192, 32768), self.requests[1:], rows):
            for key, value in probe.cases.parameters(self.model).items():
                self.assertEqual(request[key], value)
            text = request["messages"][0]["content"]
            self.assertTrue(text.endswith(probe.window.archive(self.model, size)[0]["content"]))
            self.assertAlmostEqual(text.index(probe.window.KEY) / len(text), 0.5, delta=0.01)
            self.assertEqual(row["input_hash"], probe.metrics.fingerprint(request))
            self.assertEqual(row["output_hash"], probe.metrics.fingerprint(self.message))
            self.assertTrue(row["passed"])
            self.assertIsNone(row["block"])
            self.assertEqual((row["pp_s"], row["tg_s"], row["cached"]), (1, 0.1, 0))
            self.assertNotIn(probe.window.KEY, json.dumps(row))
        self.kill.assert_any_call(self.proc.pid, signal.SIGTERM)
        self.proc.wait.assert_called_with()

    def test_muse_and_nemo_use_pinned_sampling_and_grade_the_key(self):
        self.message["content"] = "wrong"
        for model in ("muse", "nemo"):
            self.model = model
            rows = probe.measure(model, self.cmd, None, 16384)
            self.assertFalse(any(row["passed"] for row in rows))
            self.assertEqual(rows[1]["timed"], 9 if model == "muse" else 10)
            self.assertEqual([row["block"] for row in rows], [256, 512] if model == "muse" else [None, None])
            for body in self.requests[-3:]:
                self.assertEqual((body["temperature"], body["seed"], body["reasoning_effort"]), (1, 42, "high"))
                self.assertFalse(body["prefix_cache"])
                self.assertNotIn("max_tokens", body)
            self.assertIn("16384", self.requests[-1]["messages"][0]["content"].splitlines()[0])

    def test_native_block_is_the_largest_observed_chunk_in_this_run(self):
        cfg = Config(Path("original.json"), "test", dict(args=["--prefill", "512"]))
        cmd = [*self.cmd, "--config", str(cfg.path)]
        log = (b"[pp-pool] prefill chunk 8192 (super 23265, S=3, decode 2048)\n"
               b"\xffstrata prefill: chunk 3961 tokens\nstrata prefill: chunk 4096 tokens\n"
               b"[pp-pool] prefill chunk 4096 (super 23265, S=6, decode 2048)\n"
               b"strata prefill: chunk 512 tokens\n")

        def finish(*args, **kwargs):
            path = Path(self.launch.call_args.args[0][-1])
            Path(json.loads(path.read_bytes())["log"]).write_bytes(log)

        self.proc.wait.side_effect = finish
        for model, expected in (("qwen4", 4096), ("nemo", 8192)):
            self.model = model
            rows = probe.measure(model, cmd, cfg, 32768)
            self.assertEqual([row["block"] for row in rows], [expected, expected])
        log = b"unrelated log messages\n"
        rows = probe.measure(self.model, cmd, cfg, 32768)
        self.assertEqual([row["block"] for row in rows], [None, None])

    def test_invalid_muse_block_is_unknown(self):
        self.model = "muse"
        self.muse_blocks = iter((512, True, None))
        rows = probe.measure("muse", self.cmd, None, 32768)
        self.assertEqual([row["block"] for row in rows], [None, None])

    def test_refuse_ambiguous_or_nonlocal_launch(self):
        for command in (self.cmd + ["--host=0.0.0.0"], self.cmd + ["--port", "8081"],
                        self.cmd[:-1], ["python", "--host", "0.0.0.0", "--port", "8080"]):
            with self.assertRaises(ValueError):
                probe.measure(self.model, command, None, 32768)
        self.launch.assert_not_called()

    def test_require_group_cleanup_before_starting_any_server(self):
        for module, name in ((probe.os, "killpg"), (probe.signal, "SIGKILL")):
            with patch.object(module, name, None), self.assertRaisesRegex(RuntimeError, "POSIX process groups"):
                probe.measure(self.model, self.cmd, None, 32768)
        self.socket.assert_not_called()
        self.launch.assert_not_called()

    def test_wrong_model_redirect_timeout_or_crash_stops_before_warmup(self):
        self.client.getresponse.side_effect = None
        result = self.client.getresponse.return_value
        result.status = 200
        result.read.return_value = b'{"data":[{"id":"other"}]}'
        with self.assertRaisesRegex(ValueError, "model"):
            probe.measure(self.model, self.cmd, None, 32768)
        result.status = 302
        with self.assertRaisesRegex(RuntimeError, "302"):
            probe.measure(self.model, self.cmd, None, 32768)
        with patch.object(probe, "_STARTUP_SECONDS", 0), self.assertRaisesRegex(RuntimeError, "timed out"):
            probe.measure(self.model, self.cmd, None, 32768)
        self.proc.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "exited"):
            probe.measure(self.model, self.cmd, None, 32768)
        self.assertEqual(self.client.request.call_args_list, [call("GET", "/v1/models")] * 2)
        self.assertEqual(self.kill.call_args_list.count(call(self.proc.pid, signal.SIGTERM)), 4)

    def test_invalid_responses_and_interruption_clean_up_own_group(self):
        good = dict(content="703", finish="stop", usage=dict(cache_n=0))
        for changes in (dict(content=" "), dict(finish="length"), dict(usage={"cache_n": 1}), dict(usage={})):
            with patch.object(probe.cases, "run", side_effect=[good, dict(good, **changes)]), \
                    self.assertRaisesRegex(ValueError, "uncached"):
                probe.measure(self.model, self.cmd, None, 32768)
        self.kill.reset_mock()
        self.proc.wait.side_effect = [subprocess.TimeoutExpired("probe", 5), 0]
        with patch.object(probe.cases, "run", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            probe.measure(self.model, self.cmd, None, 32768)
        self.assertEqual(self.kill.call_args_list, [call(9101, signal.SIGTERM), call(9101, signal.SIGKILL)])


if __name__ == "__main__":
    unittest.main()
