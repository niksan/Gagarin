"""Small offline checks for the Gagarin benchmark protocol."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

if __package__:
    from .bench import gagarin_cases as cases, gagarin_window as window
else:
    from bench import gagarin_cases as cases, gagarin_window as window


class Suites(unittest.TestCase):
    def test_sets_and_order_match_published_measurements(self):
        suites = cases.CATALOG["suites"]
        self.assertEqual(len(suites["dialogue-19"]), 19)
        self.assertEqual(len(suites["agent-20"]), 20)
        self.assertEqual(len(set(x["id"] for x in cases.CATALOG["longbench"].values())), 39)
        docs = cases.ROOT / "docs"
        with (docs / "muse-3090/coding-40-tasks.csv").open(encoding="utf-8") as f:
            self.assertEqual([x["task"] for x in csv.DictReader(f)], suites["python-40"] * 3)
        with (docs / "gagarin/muse-3090.csv").open(encoding="utf-8") as f:
            self.assertEqual([x["key"] for x in csv.DictReader(f)], suites["muse-5"] * 2)
        for name, ids in suites.items():
            self.assertEqual(len(set(ids)), int(name.split("-")[-1]))
            self.assertTrue(set(ids) <= (cases.CATALOG["longbench"].keys() | cases.CATALOG["python"].keys()))

    def test_only_the_prompt_reaches_the_model(self):
        row = dict(prompt="Write a function", entry_point="go", tests="secret tests", reference="secret solution")
        msg = cases.messages(row)
        self.assertEqual([m["role"] for m in msg], ["system", "user"])
        self.assertNotIn("secret", json.dumps(msg))
        self.assertIn("`go`", msg[1]["content"])

    def test_pinned_longbench_record(self):
        row = dict(_id="case", question=" q ", context=" doc ", answer="A",
                   **{"choice_" + c: c.lower() for c in "ABCD"})
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            data = {"data.json": json.dumps([{}, row], indent=2).replace("  {},", "  {\n  },"),
                    "0shot.txt": "$DOC$ $Q$ $C_A$ $C_B$ $C_C$ $C_D$\n"}
            for file, value in data.items():
                (folder / file).write_bytes(value.encode())
            digests = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in data.items()}
            with patch.dict(cases.CATALOG, sha256=digests, longbench={"a07": {"idx": 1, "id": "case"}}):
                prompt, target = cases.load_cases(["a07"], folder)["a07"]
                self.assertEqual(prompt, [dict(role="user", content="doc q a b c d\n")])
                self.assertEqual(target["answer"], "A")
                (folder / "0shot.txt").write_text("different")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    cases.load_cases(["a07"], folder)

    def test_extended_order(self):
        names = cases.CATALOG["suites"]["extended-10"]
        self.assertEqual(names[:4], ["algo03", "algo08", "a07", "d01"])
        self.assertEqual(set(names[0:2] + names[4:]), set(cases.CATALOG["suites"]["python-8"]))

    def test_sampling_and_no_output_limits(self):
        for model, temp, k, prob in (("qwen4", 0.6, 20, .95), ("muse", 1, 64, .95), ("nemo", 1, 0, 1)):
            bodies = [cases.warmup(model)]
            for suite, names in cases.CATALOG["suites"].items():
                bodies.extend(cases.request(model, suite, name, []) for name in names)
            for body in bodies:
                self.assertEqual((body["temperature"], body["top_k"], body["top_p"]), (temp, k, prob))
                self.assertEqual(body["model"], cases.MODELS[model])
                self.assertEqual(body.get("min_p"), 0.005 if model == "nemo" else None)
                self.assertEqual(body["reasoning_effort"], "high")
                self.assertEqual(body["seed"], 42)
                self.assertFalse(body["stream"])
                self.assertFalse(body["prefix_cache"])
                self.assertFalse({"max_tokens", "max_completion_tokens", "max_output_tokens",
                                  "reasoning_budget", "thinking_budget"} & body.keys())

    def test_archive_has_one_key_at_midpoint(self):
        for model in cases.MODELS:
            for ctx in (262144, 524288):
                message, = window.archive(model, ctx)
                rows = message["content"].splitlines()
                self.assertEqual(message["content"].count(window.KEY), 1)
                self.assertIn(window.KEY, rows[(len(rows) - 2) // 2])
                self.assertEqual(rows[-1], "Reply with just the archive key.")

    def test_reasoning_count_prefers_server_and_estimates_only_when_requested(self):
        choice = {"message": {"content": "answer", "reasoning_content": "explanation"}}
        tokenizer = Mock()
        tokenizer.encode.return_value.ids = [32, 84]
        usage = {"completion_tokens_details": {"reasoning_tokens": 0}}
        self.assertEqual(cases.reasoning_count(choice, usage, tokenizer), 0)
        tokenizer.encode.assert_not_called()
        self.assertIsNone(cases.reasoning_count(choice, {}, None))
        self.assertEqual(cases.reasoning_count(choice, {}, tokenizer), 2)
        tokenizer.encode.assert_called_once_with("explanation", add_special_tokens=False)

    def test_window_requires_complete_uncached_retrieval(self):
        for n, hits, finish, answer, expected in (
            (260111, 0, "stop", window.KEY, 0),
            (260111, 1, "stop", window.KEY, 1),
            (260111, None, "stop", window.KEY, 1),
            (260111, 0, "length", window.KEY, 1),
            (260111, 0, "stop", "wrong key", 1),
            (10000, 0, "stop", window.KEY, 1),
        ):
            result = dict(usage={"prompt_tokens": n, "prompt_tokens_details": None}, timings={"cache_n": hits},
                          finish=finish, content=answer, wall_s=1, think=0)
            with patch("sys.argv", ["window", "--model", "nemo", "--ctx", "262144"]), \
                    patch.object(window.cases, "run", return_value=result) as send, patch("builtins.print"):
                self.assertEqual(window.main(), expected)
                self.assertEqual(send.call_count, 2)
                for call in send.call_args_list:
                    self.assertNotIn("max_tokens", call.args[0])

    def test_strict_grading(self):
        answer = {"content": "```py\ndef f(): return 1\n```", "finish": "stop"}
        with patch.object(cases, "sandbox", return_value=True) as grade:
            self.assertTrue(cases.grade({"entry_point": "f"}, answer, True))
            self.assertEqual(grade.call_count, 17)
            self.assertEqual([c.args[-1] for c in grade.call_args_list[1:]], list(range(16)))
        self.assertFalse(cases.grade({"answer": "A"}, {"content": "The correct answer is A", "finish": "length"}, False))

    def test_letter_parser(self):
        self.assertEqual(cases.answer_letter("**The correct answer is (B)**"), "B")
        self.assertEqual(cases.answer_letter("The correct answer is D."), "D")
        self.assertIsNone(cases.answer_letter("Possibly C"))


if __name__ == "__main__":
    unittest.main()
