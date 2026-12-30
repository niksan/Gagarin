"""Anthropic Messages response formatting and stream collection."""
from __future__ import annotations

import json
from io import StringIO


PING_FRAME = b'event: ping\ndata: {"type": "ping"}\n\n'


def tool_use_id(call_id):
    """Use Anthropic's prefix only on the wire. Request IDs are matched verbatim."""
    if isinstance(call_id, str) and call_id.startswith("call_"):
        return "toolu_" + call_id[5:]
    return call_id


def anthropic_collect(events) -> dict:
    msg, blocks, parts = None, [], None
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            b = dict(e["content_block"])
            blocks.append(b)
            parts = None
        elif name == "content_block_delta":
            d = e["delta"]
            if parts is None:                      # each block has one kind of delta
                field = {"text_delta": "text", "thinking_delta": "thinking"}.get(d["type"], "_json")
                source = "partial_json" if field == "_json" else field
                parts = StringIO()
                parts.write(b.get(field, ""))
            parts.write(d[source])
        elif name == "content_block_stop" and parts is not None:
            if field == "_json":
                try:
                    b["input"] = json.loads(parts.getvalue() or "{}")
                except ValueError:                 # a call the output ended inside (#211): it has no input to give
                    blocks.pop()
            else:
                b[field] = parts.getvalue()
            parts = None
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("strata_rejected_tool_calls"):
                msg["strata_rejected_tool_calls"] = e["strata_rejected_tool_calls"]
            if e.get("strata_unread_tool_markup"):
                msg["strata_unread_tool_markup"] = e["strata_unread_tool_markup"]
    if parts is not None:                         # the event stream ended before content_block_stop
        b[field] = parts.getvalue()
    for i in range(len(blocks) - 1):    # a turn with no </think>: the text is the answer; it is not also a thinking block
        a, b = blocks[i], blocks[i + 1]
        if a.get("type") == "thinking" and b.get("type") == "text" and a.get("thinking", "").strip() == b.get("text", "").strip():
            del blocks[i]
            break
    msg["content"] = blocks
    return msg
