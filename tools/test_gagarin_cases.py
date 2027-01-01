"""Small offline checks for the Gagarin benchmark protocol."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from .bench import gagarin_cases as cases
else:
    from bench import gagarin_cases as cases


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

    def test_strict_grading(self):
        answer = {"content": "```py\ndef f(): return 1\n```", "finish": "stop"}
        with patch.object(cases, "sandbox", return_value=True) as grade:
            self.assertTrue(cases.grade({"entry_point": "f"}, answer, True))
            self.assertEqual(grade.call_count, 17)
            self.assertEqual([c.args[-1] for c in grade.call_args_list[1:]], list(range(16)))
        self.assertFalse(cases.grade({"answer": "A"}, {"content": "The correct answer is A", "finish": "length"}, False))

    def test_letter_parser_and_limits(self):
        self.assertEqual(cases.answer_letter("**The correct answer is (B)**"), "B")
        self.assertEqual(cases.answer_letter("The correct answer is D."), "D")
        self.assertIsNone(cases.answer_letter("Possibly C"))
        for model, limit in (("muse", 16384), ("qwen4", 4608), ("nemo", 8192)):
            body = cases.request(model, "common-3", "a07", [])
            self.assertEqual(body["max_tokens"], limit)
            self.assertEqual(body["temperature"], 0)
            self.assertFalse(body["prefix_cache"])


if __name__ == "__main__":
    unittest.main()
