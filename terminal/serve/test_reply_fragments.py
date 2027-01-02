"""Long replies arrive in many small pieces. Joining them must preserve intermediate snapshots and cut calls."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import Event, ToolCall  # noqa: E402
from serve.responses import Assembler  # noqa: E402
from serve.server_parts.anthropic_api import anthropic_collect  # noqa: E402
from serve.server_parts.openai_api import _structured_logprobs, openai_collect  # noqa: E402
from serve.structured import StructuredOutputError, prepare_format, validated_json  # noqa: E402


class Fragment(str):
    """Catch rebuilding the whole string on every delta without a timing threshold."""

    def __radd__(self, prefix):
        raise AssertionError("copied the preceding text to add a fragment")


class ReplyFragments(unittest.TestCase):
    def test_responses_fenced_json_preserves_markdown_inside_strings(self):
        _, validator = prepare_format({"type": "json_object"}, [])
        obj = {"example": "```python\nprint(\"{}\")\n```", "done": True}
        asm = Assembler({}, "test", 2, {}, False, json_mode=True)
        for ch in "```json\n" + json.dumps(obj) + "\n```":
            self.assertEqual(asm.feed(Event("content", ch)), [])
        events = asm.finish({"finish": "stop"}, lambda s, f: validated_json(s, validator, f))
        self.assertEqual(json.loads(events[-1]["response"]["output"][0]["content"][0]["text"]), obj)

    def test_chat_fenced_json_keeps_logprobs_for_literal_backticks(self):
        inner = '{"marker": "```"}'
        raw = "```json\r\n" + inner + "\r\n  ```"
        choice = {"message": {"content": raw}, "logprobs": {"content": [{"token": c} for c in raw]}}
        content, logprobs = _structured_logprobs(choice, '{"marker":"```"}')
        self.assertEqual(content, inner)
        self.assertEqual("".join(e["token"] for e in logprobs["content"]), inner)

    def test_later_json_cannot_rescue_an_invalid_first_fence(self):
        _, validator = prepare_format({"type": "json_object"}, [])
        for suffix in ("\n  ```\n```json\n{}\n```", "```\n{}"):
            with self.subTest(suffix=suffix), self.assertRaises(StructuredOutputError):
                validated_json("```json\ninvalid" + suffix, validator, "stop")

    def test_responses_snapshots_and_failure_keep_the_text_so_far(self):
        asm = Assembler({}, "test", 2, {}, True)
        for word in ("考", "え"):
            asm.feed(Event("reasoning", Fragment(word)))
        early = asm.in_progress()["response"]
        asm.feed(Event("reasoning", Fragment("る")))
        events = asm.feed(Event("content", Fragment("yes")))
        self.assertEqual(early["output"][0]["content"][0]["text"], "考え")
        self.assertEqual(events[0]["text"], "考える")
        asm.feed(Event("content", Fragment("!")))
        call = ToolCall("read", {}, "c1")
        events = asm.feed(Event("tool_start", call=call))
        self.assertEqual(events[0]["text"], "yes!")
        asm.feed(Event("tool_args", Fragment('{"x":'), call))
        partial = asm.snapshot()
        asm.feed(Event("tool_args", Fragment('"a"'), call))
        failed = asm.failed("interrupted")["response"]
        self.assertEqual(partial["output"][-1]["arguments"], '{"x":')
        self.assertEqual(failed["output"][-1]["arguments"], '{"x":"a"')
        self.assertEqual(failed["output"][-1]["status"], "incomplete")

    def test_chat_interleaved_call_fragments_and_cutoff(self):
        def chunks():
            for i, name, args in [(1, "wr", '{"k":"'), (0, "read", "{"), (1, "ite", '答"}')]:
                call = {"index": i, "id": str(i), "function": {"name": name, "arguments": Fragment(args)}}
                yield {"choices": [{"delta": {"tool_calls": [call]}}]}
            yield None
            yield {"id": "id", "created": 2, "model": "m", "usage": {},
                   "choices": [{"delta": {}, "finish_reason": "length"}]}
        msg = openai_collect(chunks())["choices"][0]["message"]
        self.assertIsNone(msg["content"])
        self.assertEqual(msg["tool_calls"], [{"id": "1", "type": "function",
                                             "function": {"name": "write", "arguments": '{"k":"答"}'}}])

    def test_interrupted_message_retains_the_last_text(self):
        events = [("message_start", {"message": {"usage": {}}}),
                  ("content_block_start", {"content_block": {"type": "text", "text": "first"}}),
                  ("content_block_delta", {"delta": {"type": "text_delta", "text": " next"}})]
        self.assertEqual(anthropic_collect(events)["content"], [{"type": "text", "text": "first next"}])

    def test_messages_preserve_initial_text_and_skip_invalid_json(self):
        def events():
            yield "message_start", {"message": {"usage": {}}}
            for kind, field, pieces in [("thinking", "thinking", ["a", "b"]), ("text", "text", ["答", "案"]),
                                        ("tool_use", "partial_json", ['{"x":', "3}"]), ("tool_use", "partial_json", ["{"])]:
                block = {"type": kind, "input": {}} if kind == "tool_use" else {"type": kind, kind: "."}
                yield "content_block_start", {"content_block": block}
                delta = "input_json_delta" if kind == "tool_use" else kind + "_delta"
                for piece in pieces:
                    yield None
                    yield "content_block_delta", {"delta": {"type": delta, field: Fragment(piece)}}
                yield "content_block_stop", {}
        self.assertEqual(anthropic_collect(events())["content"],
                         [{"type": "thinking", "thinking": ".ab"}, {"type": "text", "text": ".答案"},
                          {"type": "tool_use", "input": {"x": 3}}])


if __name__ == "__main__":
    unittest.main()
