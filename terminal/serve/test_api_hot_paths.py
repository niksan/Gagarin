"""Bound the work done per history call and per SSE delta without timing assertions."""
import io
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from serve import frontend, responses, server
from serve.server_parts import http_api


class ApiHotPaths(unittest.TestCase):
    def test_only_cut_arguments_need_the_tool_schema(self):
        class Schema(dict):
            reads = 0

            def get(self, key, default=None):
                if key == "properties":
                    self.reads += 1
                return super().get(key, default)

        schema = Schema(properties={"arguments": {"type": "string"}})
        fn = {"name": "invoke", "parameters": schema}
        cut = '{"arguments":"ls'
        calls = ['{"arguments":"ok"}', {"arguments": "done"}, cut]
        chat = {"tools": [{"type": "function", "function": fn}], "messages": [
            {"role": "assistant", "tool_calls": [{"function": {"name": "invoke", "arguments": a}} for a in calls]}]}
        anthropic = {"tools": [{"name": "invoke", "input_schema": schema}], "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "name": "invoke", "input": a} for a in calls]}]}
        items = {"tools": [{"type": "namespace", "name": "ns", "tools": [fn]}], "input": [
            {"type": "function_call", "name": "invoke", "namespace": "ns", "arguments": a} for a in calls]}
        for messages in (frontend.openai_to_messages(chat)[0], frontend.anthropic_to_messages(anthropic)[0],
                         responses.input_messages(items)):
            self.assertEqual([c["function"]["arguments"] for c in messages[0]["tool_calls"]],
                             [{"arguments": "ok"}, {"arguments": "done"}, {"arguments": cut}])
        self.assertEqual(schema.reads, 3)

    def test_only_unknown_tools_need_refusal_checks_until_their_first_success(self):
        items = []
        for i, (name, output) in enumerate([("known", "declared"), ("read", "unknown tool read"),
                                            ("edit", "done"), ("read", "ok"), ("read", "again"),
                                            ("gone", "unavailable tool")]):
            items.extend([{"type": "function_call", "name": name, "call_id": str(i)},
                          {"type": "function_call_output", "call_id": str(i), "output": output}])
        req = {"input": items}
        tools = [{"name": "known"}]
        with patch.object(http_api, "_refusal", wraps=http_api._refusal) as checked:
            available = server.with_history_tools(tools, req)
        self.assertEqual([t["name"] for t in available], ["known", "read", "edit"])
        self.assertEqual([c.args[0] for c in checked.call_args_list],
                         ["unknown tool read", "done", "ok", "unavailable tool"])

    def test_one_history_pass_for_parser_and_markup_retry(self):
        tok = server.ByteTokenizer()
        template = frontend.ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        script = "<tool_call>\n<function=read>\n</function>\n</tool_call>"
        svc = server.Service(server.MockEngine(tok, script), tok, template)
        req = {"input": [{"type": "function_call", "name": "read", "call_id": "1"},
                         {"type": "function_call_output", "call_id": "1", "output": "ok"}]}
        with patch.object(http_api, "_refusal", wraps=http_api._refusal) as checked:
            result = list(svc.run([1], False, [{"name": "known"}], 128, req, threading.Event(), declared_only=True))
        self.assertEqual([ev.call.name for kind, ev in result if kind == "event" and ev.kind == "tool_call"], ["read"])
        self.assertEqual(checked.call_count, 1)

    def test_sse_keeps_utf8_and_framing_without_building_an_encoder_per_delta(self):
        handler = object.__new__(server.make_handler(None))
        handler._sse = lambda: None
        handler.wfile = io.BytesIO()
        events = [{"type": "response.output_text.delta", "delta": '答\n"'}] * 4
        with patch.object(json, "JSONEncoder", wraps=json.JSONEncoder) as encoders:
            handler._responses_ready({"stream": True}, events)
        self.assertEqual(handler.wfile.getvalue(), (
            'event: response.output_text.delta\ndata: {"type": "response.output_text.delta", "delta": "答\\n\\""}\n\n'
        ).encode() * 4)
        self.assertLessEqual(encoders.call_count, 1)
