"""CPU checks for Glimmer's automatic and explicit prompt caches."""
import json
import sys
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import glimmer_serve as server


class PromptCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = server.ChatFormat(root)
        with patch.object(server, "metal", None), patch.object(server.subprocess, "Popen") as process:
            process.return_value.stdout.readline.return_value = '{"ready":true}'
            args = SimpleNamespace(model_dir=root, runner=Path("runner"), gpus=1, capacity=65536,
                                   cache_prompt_ids=False)
            cls.auto = server.Runner(args).format
            args.cache_prompt_ids = True
            cls.cached = server.Runner(args).format
        cls.doc = dict(role="system", content="Пример 你好 🙂 <|eot|><|start|> 123\n" * 800)

    def setUp(self):
        self.auto._prefix = None
        self.cached._prefix = None

    def test_network_listener_requires_explicit_opt_in(self):
        with patch.object(server, "metal", None), patch.object(server.subprocess, "Popen") as process:
            process.return_value.stdout.readline.return_value = '{"ready":true}'
            args = SimpleNamespace(model_dir=root, runner=Path("runner"), gpus=1, capacity=65536,
                                   host="0.0.0.0", cache_prompt_ids=False)
            self.assertEqual(server.Runner(args).format.prefix_id_limit, 0)
            args.cache_prompt_ids = True
            self.assertEqual(server.Runner(args).format.prefix_id_limit, args.capacity)

    def test_auto_reuses_previous_turns_and_checks_rendered_text(self):
        messages = [self.doc, dict(role="user", content="First question")]
        self.assertEqual(self.send(self.auto, messages), self.send(self.reference, messages))
        self.assertIsNotNone(self.auto._prefix)
        self.assertEqual(len(self.auto._prefix), 1)
        entry = self.auto._prefix[0]
        messages[-1]["content"] = "Другой вопрос 🌎"
        self.assertEqual(self.send(self.auto, messages, seed=3), self.send(self.reference, messages, seed=3))
        self.assertIs(self.auto._prefix[0], entry)
        messages.extend([dict(role="assistant", content="Ответ"), dict(role="user", content="And now?")])
        with patch.object(self.auto, "tok", Mock(wraps=self.auto.tok)) as tok:
            self.assertEqual(self.send(self.auto, messages), self.send(self.reference, messages))
            tok.encode_batch_fast.assert_not_called()
        for doc, effort in ((self.doc, "low"), (dict(self.doc, content="x" + self.doc["content"]), "low")):
            messages[0] = doc
            self.assertEqual(self.send(self.auto, messages, reasoning_effort=effort),
                             self.send(self.reference, messages, reasoning_effort=effort))

    def test_auto_rendered_boundaries_and_capacity(self):
        boundary = "<|eot|><|start|>"
        user = boundary + "user<|message|>"
        for size, tail, cache in ((4095, 1023, False), (4096, 1023, True), (4096, 1024, False)):
            text = "x" * size + user.ljust(tail, "y") + boundary + "assistant"
            self.assertEqual(self.auto._encode_text(text, True), self.reference._ids(text))
            self.assertEqual(self.auto._prefix is not None, cache)
        with patch.object(self.auto, "prefix_id_limit", 64):
            messages = [self.doc, dict(role="user", content="hello")]
            self.assertEqual(self.send(self.auto, messages), self.send(self.reference, messages))
            self.assertIsNone(self.auto._prefix)

    def test_auto_bypasses_long_edits_and_clears_previous_entry(self):
        short = dict(role="user", content="hello")
        for messages, opts in (
                ([short], {}),
                ([self.doc, short], dict(prefix_cache=False)),
                ([self.doc, dict(role="user", content="xyz " * 300)], {}),
                ([self.doc, dict(role="assistant", content="yes")], {})):
            self.send(self.auto, [self.doc, short])
            self.assertIsNotNone(self.auto._prefix)
            self.assertEqual(self.send(self.auto, messages, **opts), self.send(self.reference, messages, **opts))
            self.assertIsNone(self.auto._prefix)
        for edit in ("one", "two"):
            single = [dict(role="user", content=self.doc["content"] + edit)]
            with patch.object(self.auto, "tok", Mock(wraps=self.auto.tok)) as tok:
                self.assertEqual(self.send(self.auto, single), self.send(self.reference, single))
                tok.encode_batch_fast.assert_called_once()
                tok.encode.assert_not_called()
            self.assertIsNone(self.auto._prefix)
            self.assertEqual(self.send(self.cached, single), self.send(self.reference, single))
            self.assertIsNotNone(self.cached._prefix)
        self.send(self.auto, [self.doc, short])
        image = dict(role="user", content=[dict(type="image_url", image_url={"url": "test"})])
        prompt = [self.doc, image, short]
        self.assertEqual(self.auto.encode(prompt, "high", images=[]),
                         self.reference.encode(prompt, "high", images=[]))
        self.assertIsNone(self.auto._prefix)

    def test_long_edits_and_retries(self):
        messages = [self.doc, dict(role="user", content="много текста\n" * 220)]
        self.cached.encode(messages, "high")
        with patch.object(self.cached, "tok", Mock(wraps=self.cached.tok)) as tok:
            for question in (messages[-1]["content"], "質問 🌲" * 350, "short", "rewritten " * 202):
                messages[-1] = dict(role="user", content=question)
                tok.reset_mock()
                got = self.cached.encode(messages, "high")
                self.assertEqual(got, self.reference.encode(messages, "high"))
                work = (sum(len(c.args[0]) for c in tok.encode.call_args_list)
                        + sum(len(text) for c in tok.encode_batch_fast.call_args_list for text in c.args[0]))
                self.assertLess(work, 1024 if question.startswith("много") else len(question) + 1024)

    def test_append_extends_only_new_tokens(self):
        messages = [self.doc, dict(role="user", content="hello")]
        ids = self.cached.encode(messages, "high")
        ids[0] = 0
        messages.extend([dict(role="assistant", content="hi"), dict(role="user", content="next")])
        with patch.object(server, "array", wraps=server.array) as pack:
            got = self.cached.encode(messages, "high")
        self.assertEqual(got, self.reference.encode(messages, "high"))
        for call in pack.call_args_list:
            if len(call.args) > 1:
                self.assertLess(len(call.args[1]), 1024)

    def send(self, fmt, messages, **opts):
        runner = server.Runner.__new__(server.Runner)
        runner.format = fmt
        runner.args = SimpleNamespace(max_tokens=0, capacity=65536, reasoning_effort="high")
        runner.proc = SimpleNamespace(stdin=StringIO())
        runner.read = Mock(side_effect=EOFError)
        with patch.object(server, "metal", None), self.assertRaises(EOFError):
            runner.complete(dict(messages=messages, **opts))
        return runner.proc.stdin.getvalue()

    def test_reuse_serialized_ids_and_exact_wire_format(self):
        messages = [self.doc, dict(role="user", content="Question 1")]
        first = self.send(self.cached, messages)
        self.assertEqual(first, self.send(self.reference, messages))
        for index in range(3):
            messages[-1]["content"] = "new 🌙 " + str(index)
            opts = dict(temperature=0.25, top_k=5, top_p=0.9, seed=2**64 - 1 - index,
                        enable_thinking=bool(index), stream=False)
            with patch.object(json, "dumps", wraps=json.dumps) as dumps:
                line = self.send(self.cached, messages, **opts)
            self.assertEqual(line, self.send(self.reference, messages, **opts))
            for call in dumps.call_args_list:
                obj = call.args[0]
                ids = obj.get("ids") if isinstance(obj, dict) else obj
                if isinstance(ids, list):
                    self.assertLess(len(ids), 1024)
            messages.extend([dict(role="assistant", content="yes"), dict(role="user", content="next")])

    def test_capacity_and_switching_between_list_and_wire(self):
        messages = [self.doc, dict(role="user", content="abc " * 1200)]
        expected = self.reference.encode(messages, "high")
        self.assertEqual(self.cached.encode(messages, "high"), expected)
        line = self.send(self.cached, messages)
        self.assertEqual(json.loads(line)["ids"], expected)
        self.assertEqual(self.cached.encode(messages, "high"), expected)
        with patch.object(self.cached, "prefix_id_limit", len(expected) - 100):
            self.assertEqual(self.send(self.cached, messages), line)
            self.assertIsNone(self.cached._prefix)

    def test_appending_after_long_question_and_replacing_the_history(self):
        messages = [self.doc, dict(role="user", content="x " * 1100)]
        for question in ("y " * 600, "z", "z " * 800):
            self.assertEqual(self.send(self.cached, messages), self.send(self.reference, messages))
            messages.extend([dict(role="assistant", content="yes"), dict(role="user", content=question)])
        messages[1]["content"] = "y " * 1100
        self.assertEqual(self.send(self.cached, messages), self.send(self.reference, messages))
        self.assertEqual(self.send(self.cached, messages[:2]), self.send(self.reference, messages[:2]))

    def test_changes_and_bypass_never_reuse_stale_ids(self):
        messages = [self.doc, dict(role="user", content="long " * 310)]
        for doc, options in [(self.doc, {}), (self.doc, dict(reasoning_effort="low")),
                             (dict(self.doc, content="x" + self.doc["content"][1:]), {}),
                             (self.doc, dict(prefix_cache=False)), (self.doc, {})]:
            messages[0] = doc
            self.assertEqual(self.send(self.cached, messages, **options),
                             self.send(self.reference, messages, **options))
            if options.get("prefix_cache") is False:
                self.assertIsNone(self.cached._prefix)
        with self.assertRaises(ValueError):
            self.send(self.cached, messages, temperature=float("nan"))
        images = [dict(role="user", content=[dict(type="image_url", image_url={"url": "test"})])]
        self.assertEqual(self.cached.encode([*messages, *images], "high", images=[]),
                         self.reference.encode([*messages, *images], "high", images=[]))
        self.assertIsNone(self.cached._prefix)


if __name__ == "__main__":
    root = Path(sys.argv.pop(1))
    unittest.main()
