"""CPU-only Glimmer streaming regressions. No model or tokenizer required."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_protocol import Channels, Policy, parse_call


TOOL = dict(type="function", function=dict(name="run", parameters=dict(
    properties={"s": {"type": "string"}, "n": {"type": "integer"}})))
HEAD = " to=run<|message|>"
OPEN = '<atem:function_calls>\n<atem:invoke name="run">'
CLOSE = '</atem:invoke>\n</atem:function_calls>'


def param(key, value):
    return f'<atem:parameter name="{key}">{value}</atem:parameter>'


class ProtocolStreamTest(unittest.TestCase):
    def test_quoted_atem_in_self_never_becomes_a_call_or_public_text(self):
        quoted = OPEN + param("n", "99") + CLOSE
        actual = OPEN + param("n", "7") + CLOSE
        raw = (" to=self<|message|>" + quoted + "<|eom|><|start|>assistant" +
               HEAD + actual + "<|eot|>")
        for width in (1, 7, len(raw)):
            events = []
            ch = Channels(Policy(dict(tools=[TOOL], tool_choice="required")), events.append)
            for i in range(0, len(raw), width):
                ch.feed(raw[i:i + width])
            msg, reason = ch.finish()
            self.assertEqual(reason, "tool_calls")
            self.assertIsNone(msg["content"])
            self.assertEqual(msg["reasoning_content"], quoted)
            call, = msg["tool_calls"]
            self.assertEqual(json.loads(call["function"]["arguments"]), {"n": 7})
            self.assertEqual([e for e in events if "tool_calls" in e],
                             [dict(tool_calls=[dict(index=0, **call)])])
            self.assertFalse(any("content" in e for e in events))
        with self.assertRaisesRegex(ValueError, "unexpected ATEM"):
            Channels(Policy(dict(tools=[TOOL])), lambda _: None).feed(
                " to=user<|message|>" + quoted)

    def test_stream_only_keeps_events_and_stop_reason_across_splits(self):
        raw = (" to=self<|message|>private STOP<|eom|><|start|>assistant to=commentary<|message|>"
               "test<think>inner</think>🍿 ST⏹OP ignored<|eot|>")
        for width in (1, 2, 5, 13, len(raw)):
            def run(collect):
                events = []
                ch = Channels(Policy(dict(stop=["ST⏹OP", "STOP", "zz"])), events.append, collect=collect)
                for i in range(0, len(raw), width):
                    ch.feed(raw[i:i + width])
                msg, reason = ch.finish()
                if not collect:
                    self.assertEqual(msg, dict(role="assistant", content=""))
                else:
                    self.assertEqual(msg["content"], "test🍿 ")
                    self.assertEqual(msg["reasoning_content"], "private STOPinner")
                self.assertEqual(reason, "stop")
                return events
            self.assertEqual(run(False), run(True))

    def test_stream_only_still_checks_tools_and_public_text(self):
        events = []
        policy = Policy(dict(tools=[TOOL], tool_choice="required"))
        ch = Channels(policy, events.append, collect=False)
        ch.feed(HEAD + OPEN + param("n", "42") + CLOSE + "<|eot|>")
        msg, reason = ch.finish()
        self.assertEqual(reason, "tool_calls")
        call, = msg["tool_calls"]
        self.assertEqual(events, [dict(tool_calls=[dict(index=0, **call)])])
        self.assertEqual(json.loads(call["function"]["arguments"]), {"n": 42})
        with self.assertRaisesRegex(ValueError, "required tool"):
            ch = Channels(policy, events.append, collect=False)
            ch.feed(" to=user<|message|>plain text<|eot|>")
            ch.finish()
        with self.assertRaisesRegex(ValueError, "unexpected ATEM"):
            ch = Channels(policy, events.append, collect=False)
            ch.feed(" to=user<|message|>hello<at")
            ch.feed("em:invoke")

    def test_overlapping_stops_preserve_unmatched_prefix(self):
        events = []
        ch = Channels(Policy(dict(stop=["aaaaab", "aaaac", "💡!"])), events.append)
        for part in (" to=user<|message|>", "aaaaa", "ax💡", "!", "ignored"):
            ch.feed(part)
        self.assertEqual(ch.finish(), (dict(role="assistant", content="aaaaaax"), "stop"))
        self.assertEqual("".join(item["content"] for item in events), "aaaaaax")

    def test_text_snapshots_and_deltas(self):
        events = []
        ch = Channels(Policy(dict(stop="STOP")), events.append)
        for part in (" to=user<|message|>A", "B<th", "ink>x", "y</thi"):
            ch.feed(part)
        self.assertEqual(events, [{"content": "A"}, {"content": "B"},
                                  {"reasoning_content": "x"}, {"reasoning_content": "y"}])
        live = ch.message
        self.assertEqual(live, dict(role="assistant", content="AB", reasoning_content="xy"))
        ch.feed("nk>🌍ST")
        self.assertEqual(live["content"], "AB🌍")
        ch.feed("OP ignored")
        self.assertEqual(events[-1], {"content": "🌍"})
        message, reason = ch.finish()
        self.assertIs(live, message)
        self.assertEqual(reason, "stop")

    def test_message_visible_from_emit_even_on_disconnect(self):
        def disconnect(delta):
            self.assertEqual(ch.message["content"], delta["content"])
            raise BrokenPipeError
        ch = Channels(Policy({"enable_thinking": False}), disconnect)
        with self.assertRaises(BrokenPipeError):
            ch.feed("abc")
        self.assertEqual(ch.message, dict(role="assistant", content="abc"))

    def test_many_fragments_and_incomplete_control(self):
        chunks = []
        ch = Channels(Policy({}), chunks.append)
        ch.feed(" to=self<|message|>")
        for _ in range(512):
            ch.feed("🌙")
        ch.feed("<|eom|>assistant to=user<|message|>hi<|")
        ch.feed("eo")
        self.assertEqual(chunks, [{"reasoning_content": "🌙"}] * 512)
        self.assertEqual(ch.finish(), (dict(role="assistant", content="hi",
                                            reasoning_content="🌙" * 512), "length"))
        self.assertEqual(chunks[-1], {"content": "hi"})

    def test_tool_split_markers_and_literal_tags(self):
        value = "  <think>STOP</think> |><<\n漢字  "
        body = OPEN + param("s", value) + CLOSE
        raw = HEAD + body + "<|eot|>"
        for size in (1, 2, 5, 23, len(raw)):
            events = []
            ch = Channels(Policy(dict(tools=[TOOL], stop="STOP")), events.append)
            for i in range(0, len(raw), size):
                self.assertEqual(events, [])
                ch.feed(raw[i:i + size])
            self.assertNotIn("tool_calls", ch.message)
            msg, reason = ch.finish()
            call, = msg["tool_calls"]
            self.assertEqual(reason, "tool_calls")
            self.assertIsNone(msg["content"])
            self.assertEqual(events, [dict(tool_calls=[dict(index=0, **call)])])
            self.assertEqual(json.loads(call["function"]["arguments"]), {"s": value})

    def test_invalid_or_incomplete_tool(self):
        for end in ("<", "<|", "<|bad|"):
            ch = Channels(Policy(dict(tools=[TOOL])), lambda d: self.fail(str(d)))
            body = OPEN + param("n", "bad") + CLOSE + end
            for c in HEAD + body:
                ch.feed(c)
            self.assertEqual(ch.buffer, body)
            self.assertEqual(ch.finish(), (dict(role="assistant", content=""), "length"))
        ch = Channels(Policy(dict(tools=[TOOL])), lambda d: self.fail(str(d)))
        ch.feed(HEAD + OPEN + param("n", "bad") + CLOSE + "<|bad|")
        with self.assertRaisesRegex(ValueError, "unexpected control token"):
            ch.feed(">")

    def test_bad_header_waits_for_complete_marker(self):
        ch = Channels(Policy({}), lambda d: self.fail(str(d)))
        for c in "bad header <|message|":
            ch.feed(c)
        self.assertEqual(ch.buffer, "bad header <|message|")
        with self.assertRaisesRegex(ValueError, "invalid recipient header"):
            ch.feed(">")

    def test_parameter_cursor_preserves_whitespace_order_and_errors(self):
        properties = Policy(dict(tools=[TOOL])).schemas
        values = {f"k{i}": i for i in range(256)}
        args = "\u2002\t".join(param(k, str(v)) for k, v in values.items())
        call = parse_call("run", " \n" + OPEN + " \n" + args + " \t" + CLOSE + " ", properties)
        self.assertEqual(call["function"]["arguments"], json.dumps(values))
        for tail, error in (("x", "malformed tool parameter"),
                            (param("k&#48;", "0"), "duplicate tool parameter"),
                            (param("n", "x"), "invalid JSON tool parameter")):
            with self.assertRaisesRegex(ValueError, error):
                parse_call("run", OPEN + args + " " + tail + CLOSE, properties)
        with self.assertRaisesRegex(ValueError, "malformed or unexpected function call"):
            parse_call("run", OPEN + args, properties)


if __name__ == "__main__":
    unittest.main()
