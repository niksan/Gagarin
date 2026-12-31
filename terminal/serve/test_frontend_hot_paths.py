"""Check prompt and stream handling at the boundaries of ordinary text."""
import unittest
from unittest.mock import patch

from serve import frontend
from serve.frontend import OutputParser, literal_tags, mark_think_literals, unmark_think_literals


class FrontendHotPaths(unittest.TestCase):
    def test_sparse_comparisons_and_a_literal_after_dense_markup(self):
        class Text(str):
            probes = 0

            def __contains__(self, value):
                self.probes += 1
                return super().__contains__(value)

        tags = literal_tags(["<|im_end|>"])
        body = Text(("if x < y:\n" + "    pass\n" * 32) * 8)
        messages = [{"role": "user", "content": body}]
        marked, _, changed = mark_think_literals(messages, None, tags)
        self.assertIs(marked, messages)
        self.assertFalse(changed)
        self.assertLessEqual(body.probes, 1)

        for prefix in (body, body + "<x>" * 200, "<" * 1024):
            text = prefix + "<|im_end|>"
            marked, _, changed = mark_think_literals([{"role": "user", "content": text}], None, tags)
            self.assertTrue(changed)
            self.assertEqual(unmark_think_literals(marked[0]["content"], tags),
                             (text, [(len(prefix), len(text))]))

    def test_plain_fragments_keep_line_state_and_split_tags(self):
        parser = OutputParser(tools=[{"name": "read"}], recover=True)
        with patch.object(parser, "_hold", wraps=parser._hold) as hold:
            for part in ("text", " 🙂", "\n"):
                self.assertEqual([(e.kind, e.text) for e in parser.feed(part)], [("reasoning", part)])
            hold.assert_not_called()
        self.assertEqual(parser.feed("</thi"), [])
        self.assertEqual(parser.feed("nk>\n"), [])
        self.assertEqual([e.text for e in parser.feed("\nanswer")], ["answer"])
        self.assertEqual([e.text for e in parser.feed(" done")], [" done"])
        self.assertEqual(parser.line, "answer done")
        self.assertEqual(parser.feed("\n"), [])
        self.assertEqual(parser.feed("<tool_"), [])
        evs = parser.feed("call><function=read></function></tool_call>") + parser.finish("stop")
        self.assertEqual([(e.kind, e.call.name) for e in evs], [("tool_call", "read")])

    def test_only_misspelt_openers_need_repair_at_character_six(self):
        for opener in ("<tool_call>", "<toolcall>", "<tool-call>"):
            parser = OutputParser(thinking=False, tools=[{"name": "read"}], recover=True)
            with patch.object(frontend, "_MISSPELT_OPEN", wraps=frontend._MISSPELT_OPEN) as repair:
                self.assertEqual(parser.feed(opener[:6]), [])
                events = parser.feed(opener[6:] + "<function=read></function></tool_call>") + parser.finish("stop")
                self.assertEqual([(e.kind, e.call.name) for e in events], [("tool_call", "read")])
                if opener == "<tool_call>":
                    repair.finditer.assert_not_called()
