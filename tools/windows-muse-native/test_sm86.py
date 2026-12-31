"""Offline checks for the Windows Muse adapter. No CUDA or GGUF files required."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import niksan_sm86 as adapter


class Selection(unittest.TestCase):
    def setUp(self):
        self.args = ["--model", adapter.MODEL, "--draft", adapter.DRAFT, "--ctx", "131072"]
        files = patch.object(adapter.Path, "is_file", return_value=True)
        files.start()
        self.addCleanup(files.stop)
        gpu = patch.object(adapter, "supported_gpu", return_value=True)
        self.gpu = gpu.start()
        self.addCleanup(gpu.stop)

    def test_profile(self):
        for size in ["4096", "131072", "524288"]:
            args = [*self.args[:-1], size, "--gpus", "1", "--parallel", "1", "--kv", "q8_0"]
            cmd = adapter.command(args, {"STRATA_NIKSAN_SM86": "1"})
            self.assertEqual(cmd[0], str(adapter.RUNNER))
            for key, value in [("--capacity", size), ("--kv-type", "int8"), ("--draft-pair-scale", "0.5")]:
                self.assertEqual(cmd[cmd.index(key) + 1], value)
            self.assertIn("--adaptive-prefill", cmd)
            self.assertNotIn("--fast-prefill", cmd)
            self.assertIn("--fast-tree-attention", cmd)

    def test_prefill_launch(self):
        def fake_popen(label, cmd, **kwargs):
            self.assertEqual("--adaptive-prefill" in cmd, adaptive)
            self.assertEqual(kwargs["env"]["GLIMMER_PP_PAD"], str(int(adaptive)))
            self.assertNotIn("GLIMMER_PP_LIMIT", kwargs["env"])
            self.assertEqual(kwargs["env"]["GLIMMER_PREFILL"], "256")
            return SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO())
        for adaptive in (False, True):
            env = {"GLIMMER_PP_LIMIT": "128", "GLIMMER_PP_PAD": str(int(not adaptive))}
            if not adaptive:
                env["STRATA_NIKSAN_ADAPTIVE"] = "0"
            adapter.start(fake_popen, "strata-glimmer.exe", self.args, env=env)

    def test_stock_fallback(self):
        env = {"STRATA_NIKSAN_SM86": "1"}
        for extra in [["--vision", "yes"], ["--parallel", "2"], ["--gpus", "2"],
                      ["--kv", "fp16"], ["--ctx", "4096"], ["--unknown"]]:
            self.assertIsNone(adapter.command(self.args + extra, env))
        for size in ["4095", "524289", "-1"]:
            self.assertIsNone(adapter.command(self.args[:-1] + [size], env))
        self.assertIsNone(adapter.command(self.args, {"STRATA_NIKSAN_SM86": "0"}))
        self.assertIsNone(adapter.command(self.args[2:], env))
        self.gpu.return_value = False
        self.assertIsNone(adapter.command(self.args, env))


class WireFormat(unittest.TestCase):
    def test_request(self):
        r = json.loads(adapter.request("GEN 12 seed=4 temperature=0.5 top_p=0.9 top_k=16 min_p=0.1 cache_prompt=0 2,3,7", 25))
        self.assertEqual(r["ids"], [2, 3, 7])
        self.assertEqual(r["max_tokens"], 6)
        self.assertEqual(r["top_k"], 16)
        self.assertEqual(r["seed"], 4)
        self.assertFalse(r["reuse"])
        with self.assertRaises(ValueError):
            adapter.request("GEN 1 1,2", 18)
        with self.assertRaises(ValueError):
            adapter.request("GEN 1 penalty=1 1", 4096)

    def test_long_request_uses_compact_parser(self):
        ids = "200000,0,17," * 1024 + "200008"
        line = adapter.request("GEN 2048 seed=19 " + ids, 4096)
        self.assertTrue(line.startswith('{"ids":[' + ids + '],"max_tokens":'))
        self.assertEqual(json.loads(line)["ids"], [200000, 0, 17] * 1024 + [200008])
        self.assertEqual(json.loads(line)["max_tokens"], 4096 - 3073 - 16)

    def test_invalid_wire_data(self):
        for ids in ("", "1,,2", ",1", "1,", "-1", "1.5", "1,02", "1e2", "٣", '1],"ids":[2'):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                adapter.request("GEN 1 " + ids, 4096)
        with self.assertRaises(ValueError):
            adapter.request("GEN 1 temperature=nan 1", 4096)

    def session(self, valid=True, adaptive=True, mismatch=False):
        records = [dict(ready=True, capacity=4096), dict(delta=[3, 200001]),
                   dict(ids=[3, 200001], fast_tree_attention=valid, adaptive_prefill=adaptive != mismatch,
                        draft_pair_scale=0.5, n=3, pp_s=0.1, seconds=0.012, cached_tokens=0, rounds=1)]
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("".join(json.dumps(r)+"\n" for r in records)))
        bridge = adapter.Protocol(proc, adaptive)
        replies = bridge.responses()
        info = next(replies)
        self.assertIn("niksan-sm86", info)
        self.assertIn(f"adaptive_prefill={int(adaptive)}", info)
        self.assertEqual(next(replies), "READY 4096 stop\n")
        bridge.write("GEN 4 1,2,3\n")
        self.assertEqual(json.loads(proc.stdin.getvalue())["max_tokens"], 4)
        self.assertEqual(next(replies), "T 3\n")
        self.assertEqual(next(replies), "T 200001\n")
        return bridge, replies

    def test_timing_and_feedback(self):
        bridge, replies = self.session()
        self.assertEqual(list(replies), ["DONE 2 3 100.000 12.000 stop 0 0 0 rounds=1\n"])
        self.assertTrue(bridge.input.getvalue().endswith("next\n"))

    def test_cancel(self):
        bridge, replies = self.session()
        bridge.write("STOP\n")
        self.assertIn(" cancel ", next(replies))
        self.assertTrue(bridge.input.getvalue().endswith("stop\n"))

    def test_optimization_check(self):
        _, replies = self.session(valid=False)
        self.assertIn("ERR unexpected Muse optimization profile", next(replies))

    def test_prefill_feedback(self):
        _, replies = self.session(adaptive=False)
        self.assertTrue(next(replies).startswith("DONE "))
        for adaptive in (False, True):
            _, replies = self.session(adaptive=adaptive, mismatch=True)
            self.assertIn("ERR unexpected Muse optimization profile", next(replies))


if __name__ == "__main__":
    unittest.main()
