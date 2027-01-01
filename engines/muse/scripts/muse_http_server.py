#!/usr/bin/env python3
"""
muse_http_server.py — Zero-Framework OpenAI & Anthropic Streaming SSE Frontend
                      for Muse-Glimmer-1.5-30B (1x & 2x NVIDIA DGX Spark)

Bridges:
  - GET    /health
  - GET    /v1/models
  - POST   /v1/chat/completions   (OpenAI Chat Completions, stream=true/false)
  - POST   /v1/completions        (OpenAI Legacy Completions, stream=true/false)
  - POST   /v1/responses          (OpenAI Stateful Responses API, stream=true/false)
  - GET    /v1/responses/{id}     (Retrieve stored response)
  - DELETE /v1/responses/{id}     (Delete stored response)
  - POST   /v1/messages           (Anthropic Messages API, stream=true/false)

Talks directly to the native C++/CUDA `muse_server` token-ID SSE backend
(`POST /v1/token_completions` with `"stream": true`) over loopback HTTP/1.1.

Supports Muse-Glimmer's exact protocol:
  - `chat_template.jinja` with `reasoning_effort` (`low`, `medium`, `high`, `xhigh`)
  - `to=self` reasoning channel -> OpenAI `reasoning_content` / Anthropic `thinking`
  - `to=user` / `to=commentary` -> OpenAI `content` / Anthropic `text`
  - `to=<fn>` / `<atem:function_calls>` -> OpenAI `tool_calls` / Anthropic `tool_use`
  - Prefix-cache usage reporting (`cached_tokens` / `cache_read_input_tokens`)
"""

from __future__ import annotations

import argparse
import copy
import html
import http.client
import itertools
import json
import math
import os
import re
import select
import signal
import socket
import struct
import sys
import threading
import time
import urllib.parse
import uuid
from collections import OrderedDict, deque
from decimal import Decimal, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Generator, Iterable, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import AutoTokenizer  # noqa: E402


# ----------------------------------------------------------------------------
# Incremental UTF-8 safe token decoder & Muse-Glimmer Channel / ATEM Parser
# ----------------------------------------------------------------------------

MAX_REQUEST_BYTES = 32 << 20  # as in janght-serve


def _atem_body(end: str) -> str:
    # Consume a parameter as a whole, including literal end tags in its
    # value. An unfinished parameter cannot fall back to ordinary text
    # inside a match, which would turn it into a call without arguments.
    value = r'[^<]*(?:<(?!/atem:parameter>)[^<]*)*'
    param = rf'<atem:parameter\s+name="[^"]+"[^>]*>{value}</atem:parameter>'
    other = rf'<(?!atem:parameter\b|/{end}>)'
    return rf'[^<]*(?:(?:{param}|{other})[^<]*)*'


_RE_INVOKE = re.compile(
    r'<atem:invoke\s+name="([^"]+)"[^>]*>(' + _atem_body("atem:invoke") + r')</atem:invoke>'
)
_RE_INLINE = re.compile(_atem_body("atem:function_calls") + r'</atem:function_calls>')
_RE_PARAM = re.compile(
    r'<atem:parameter\s+name="([^"]+)"[^>]*>(.*?)</atem:parameter>',
    re.DOTALL,
)
_RE_TO_HDR = re.compile(r"(?:^|\s)to=([^\s<]+)")


def _unwrap_tool_ref(schema: Any) -> Any:
    # A single reference with only field metadata around it has the same type as the reference.
    parts = schema.get("allOf") if isinstance(schema, dict) else None
    if (isinstance(parts, list) and len(parts) == 1 and isinstance(parts[0], dict)
            and parts[0].keys() == {"$ref"}
            and schema.keys() <= {"allOf", "title", "description", "default", "examples"}):
        return parts[0]
    return schema


def _schema_types(schema: Any, root: Optional[Dict[str, Any]] = None, seen: Optional[set] = None) -> set:
    """JSON types a parameter schema allows, also for `"type": [..]` and `anyOf` / `oneOf` (optional fields)."""
    if not isinstance(schema, dict):
        return set()
    t = schema.get("type")
    types = {t} if isinstance(t, str) else set(t) if isinstance(t, list) else set()
    # A code such as "123" is still text when null is another choice.
    choices = [schema["const"]] if "const" in schema else schema.get("enum")
    if isinstance(choices, list) and choices and all(v is None or isinstance(v, str) for v in choices):
        literals = {"null" if v is None else "string" for v in choices}
        types = _schema_types({k: v for k, v in schema.items() if k not in ("const", "enum")}, root, set(seen or ()))
        return literals & types if types and "any" not in types else literals
    seen = set() if seen is None else seen
    for sub in (schema.get("anyOf") or []) + (schema.get("oneOf") or []):
        sub = _unwrap_tool_ref(sub)
        ref = sub.get("$ref") if root and isinstance(sub, dict) else None
        if isinstance(ref, str):
            target = _tool_schema(sub, root)
            if target is not sub:  # a choice with a type of its own is used as it is
                if ref in seen:  # its types are already in the union
                    continue
                seen.add(ref)
                sub = target
        sub_types = _schema_types(sub, root, seen)
        if not sub_types and isinstance(sub, dict) and (sub.get("anyOf") or sub.get("oneOf")):
            continue  # all its references were counted elsewhere in this union
        types |= sub_types or {"any"}
    return types


def _coerce_atem_value(raw: str, schema: Optional[Dict[str, Any]] = None, root: Optional[Dict[str, Any]] = None) -> Any:
    val = raw
    types = _schema_types(schema, root)
    if "null" in types and raw.strip() == "null":
        return None
    types.discard("null")
    expected_type = types.pop() if len(types) == 1 else None
    if expected_type == "string":
        return val
    stripped = val.strip()
    if expected_type == "boolean":
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
        return val
    if expected_type == "integer":
        try:
            return int(stripped)
        except ValueError:
            # JSON integers can also be written as 3.0 or 1e3. Avoid rounding through float.
            try:
                n = Decimal(stripped)
            except InvalidOperation:
                return val
            # Bound exponent expansion even when Python's integer string limit is disabled.
            if n.is_finite() and n.adjusted() < 640 and n == n.to_integral_value():
                return int(n)
            return val
    if expected_type == "number":
        try:
            return int(stripped) if ("." not in stripped and "e" not in stripped.lower()) else float(stripped)
        except ValueError:
            return val
    if expected_type in ("object", "array"):
        try:
            return json.loads(stripped)
        except Exception:
            return val

    # Untyped / schema-less smart coercion matching Muse's render_atem()
    if stripped == "true":
        return True
    if stripped == "false":
        return False
    if stripped == "null":
        return None
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            return json.loads(stripped)
        except Exception:
            pass
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", stripped):
        try:
            return int(stripped) if ("." not in stripped and "e" not in stripped.lower()) else float(stripped)
        except ValueError:
            pass
    return val


def _resolve_ref(schema: Dict[str, Any], root: Dict[str, Any]) -> Any:
    """What a local reference points to, relative to the tool's original parameters. None if there is none."""
    ref = schema.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    target: Any = root
    for part in ref[2:].split("/"):
        if not isinstance(target, dict):
            return None
        target = target.get(part.replace("~1", "/").replace("~0", "~"))
    return target


def _tool_schema(schema: Any, root: Dict[str, Any]) -> Dict[str, Any]:
    """Follow the references of one field."""
    for _ in range(64):  # bound cycles and long chains
        if not isinstance(schema, dict):
            return {}
        schema = _unwrap_tool_ref(schema)
        ref = schema.get("$ref")
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return schema
        # A schema that names its own types next to the reference is used as it is.
        if "properties" in schema or _schema_types(schema) - {"object"}:
            return schema
        schema = _resolve_ref(schema, root)
    return {}


def _argument_schemas(root: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Schemas of the declared arguments, and the one for all other names."""
    chain: List[Dict[str, Any]] = []
    schema: Any = root
    while isinstance(schema, dict) and len(chain) < 64:
        chain.append(schema)
        schema = _resolve_ref(schema, root)
    props: Dict[str, Any] = {}
    for schema in chain:
        own = schema.get("properties")
        for name, value in own.items() if isinstance(own, dict) else ():
            props.setdefault(name, _tool_schema(value, root))
    # The nearest rule for other names decides. A pattern may give such a name another type.
    for schema in chain:
        if "patternProperties" in schema:
            return props, None
        if "additionalProperties" in schema:
            return props, _tool_schema(schema["additionalProperties"], root)
    return props, None


def parse_atem_calls(
    body: str,
    fallback_name: str = "",
    tool_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []
    for m in _RE_INVOKE.finditer(body):
        fn_name = html.unescape(m.group(1)).strip() or fallback_name
        inner = m.group(2)
        root = (tool_schemas or {}).get(fn_name, {})
        props, extra = _argument_schemas(root)
        args: Dict[str, Any] = {}
        for pm in _RE_PARAM.finditer(inner):
            pname = html.unescape(pm.group(1))
            pval = pm.group(2)
            args[pname] = _coerce_atem_value(pval, props.get(pname, extra), root)
        calls.append({"name": fn_name, "arguments": args, "span": m.span()})
    if not calls and fallback_name and body.strip():
        # Graceful fallback if model emitted raw JSON body under `to=<fn>`
        try:
            parsed = json.loads(body.strip())
            if isinstance(parsed, dict):
                calls.append({"name": fallback_name, "arguments": parsed, "span": (0, len(body))})
        except Exception:
            pass
    return calls


class IncrementalTextDecoder:
    """Decodes token IDs incrementally without splitting multi-byte UTF-8 sequences."""

    def __init__(self, tokenizer: Any) -> None:
        self._tok = tokenizer
        self.pad_id = getattr(tokenizer, "pad_token_id", None)
        self.reset()

    def _delta(self) -> str:
        """Text after `_sent`. Decodes only the last sent piece (as context) and what follows, not the whole answer."""
        window = self._ids[self._ctx :]
        full = self._tok.decode(window, skip_special_tokens=False)
        return full[len(self._ctx_text) :]

    def _advance(self) -> None:
        self._ctx, self._sent = self._sent, len(self._ids)
        self._ctx_text = self._tok.decode(self._ids[self._ctx :], skip_special_tokens=False)

    def push(self, token_id: int) -> str:
        # Padding can fall between the bytes of one character.
        if token_id == self.pad_id:
            return ""
        self._ids.append(token_id)
        delta = self._delta()
        if not delta or delta.endswith("\ufffd"):
            return ""
        self._advance()
        return delta

    def flush(self) -> str:
        if self._sent == len(self._ids):
            return ""
        delta = self._delta()
        self._advance()
        return delta

    def reset(self) -> None:
        self._ids: List[int] = []
        self._ctx = 0  # start of the last sent piece
        self._sent = 0  # tokens sent so far
        self._ctx_text = ""


def _tools_disabled(body: Dict[str, Any]) -> bool:
    choice = body.get("tool_choice")
    return choice == "none" or (isinstance(choice, dict) and choice.get("type") == "none")


# The template has no word for a required call, so short prompts get a line that says it. The line is gone from
# the next turn, and past its sliding window (2,048) the engine reuses a chat only when the next prompt continues
# it exactly. In a longer chat the line would make every next turn read the whole chat again.
REQUIRED_LINE_MAX_PROMPT = 2048


def _must_call(body: Dict[str, Any]) -> bool:
    choice = body.get("tool_choice")
    if not isinstance(choice, dict):
        return choice == "required"
    if choice.get("type") == "allowed_tools":
        subset = choice.get("allowed_tools", choice)
        return isinstance(subset, dict) and subset.get("mode") == "required"
    return choice.get("type") == "any" or (choice.get("type") in ("function", "tool") and _tool_name(choice) is not None)


def _tool_name(tool: Any) -> Optional[str]:
    if isinstance(tool, dict):
        fn = tool.get("function", tool)
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return fn["name"]
    return None


def _select_tools(
    body: Dict[str, Any], tools: Optional[List[Dict[str, Any]]]
) -> Tuple[Optional[List[Dict[str, Any]]], bool]:
    """Return the offered functions and whether replies must stick to those names."""
    choice = body.get("tool_choice")
    if not isinstance(choice, dict):
        return tools, False
    if choice.get("type") in ("function", "tool") and _tool_name(choice):
        names = {_tool_name(choice)}
    elif choice.get("type") == "allowed_tools":
        # Chat nests the list. Responses puts it directly on the choice.
        subset = choice.get("allowed_tools", choice)
        if not isinstance(subset, dict) or not isinstance(subset.get("tools"), list):
            return tools, False
        names = {_tool_name(t) for t in subset["tools"] if isinstance(t, dict) and t.get("type", "function") == "function"}
        names.discard(None)
    else:
        return tools, False
    # An empty intersection still permits a text answer.
    return [t for t in (tools or []) if isinstance(t, dict) and t.get("type", "function") == "function"
            and _tool_name(t) in names], True


class MuseChannelParser:
    """
    Zero-latency token-ID-driven state machine for Muse-Glimmer output streams.

    Emits structured events:
      - ("thinking", text_delta)
      - ("text",     text_delta)
      - ("tool_call", {"id": ..., "name": ..., "arguments": dict})
    """

    def __init__(
        self,
        tokenizer: Any,
        special_ids: Dict[str, Optional[int]],
        tool_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
        *,
        allow_tools: bool = True,
        restrict_names: bool = False,
        parallel_tool_calls: bool = True,
    ) -> None:
        self._allow_tools = allow_tools
        self._restrict_names = restrict_names
        self._parallel_tool_calls = parallel_tool_calls
        self._sent_tool_call = False
        self._tok = tokenizer
        self._id_start = special_ids.get("start")
        self._id_message = special_ids.get("message")
        self._id_eom = special_ids.get("eom")
        self._id_eot = special_ids.get("eot")
        self._id_eos = special_ids.get("eos")
        self._tool_schemas = tool_schemas or {}

        # Generation starts right after `<|start|>assistant`
        self.ended_turn = False
        self.reasoning_tokens = 0
        self._state = "HEADER"
        self._channel = "text"  # "thinking" | "text" | "tool"
        self._recipient = "user"
        self._hdr_ids: List[int] = []
        self._tool_buf: List[str] = []
        self._dec = IncrementalTextDecoder(tokenizer)
        self._inline_atem_buf = ""

    def _emit_body_text(self, chunk: str) -> List[Tuple[str, Any]]:
        if not chunk:
            return []
        if self._channel == "tool":
            self._tool_buf.append(chunk)
            return []
        if self._channel == "thinking":
            return [("thinking", chunk)]

        if not self._allow_tools:
            return [("text", chunk)]

        # Inline calls can start or end anywhere in a decoded token.
        opening = "<atem:function_calls>"
        closing = "</atem:function_calls>"
        chunk = self._inline_atem_buf + chunk
        self._inline_atem_buf = ""
        events: List[Tuple[str, Any]] = []
        while chunk:
            start = chunk.find(opening)
            if start < 0:
                # Hold only a suffix that can still become the opening tag.
                pos = chunk.rfind("<")
                if pos >= 0 and opening.startswith(chunk[pos:]):
                    self._inline_atem_buf = chunk[pos:]
                    chunk = chunk[:pos]
                if chunk:
                    events.append(("text", chunk))
                break
            if start:
                events.append(("text", chunk[:start]))
            body = start + len(opening)
            block = _RE_INLINE.match(chunk, body) if closing in chunk else None
            if not block:
                self._inline_atem_buf = chunk[start:]
                break
            end = block.end()
            events.extend(self._calls_and_rest(chunk[start:end], ""))
            chunk = chunk[end:]
        return events

    def _calls_and_rest(self, raw: str, recipient: str) -> List[Tuple[str, Any]]:
        """The finished calls, then a call that never ended (cut off by the token limit, say) as text."""
        events: List[Tuple[str, Any]] = []
        end = 0
        for tc in parse_atem_calls(raw, recipient, self._tool_schemas):
            start, end = tc["span"]
            if self._restrict_names and tc["name"] not in self._tool_schemas:
                # Keep the unwanted invocation as text, including in a mixed list.
                events.append(("text", raw[start:end]))
                continue
            if self._sent_tool_call and not self._parallel_tool_calls:
                continue
            self._sent_tool_call = True
            call = {"id": f"call_{uuid.uuid4().hex[:12]}", "name": tc["name"], "arguments": tc["arguments"]}
            events.append(("tool_call", call))
        rest = raw[end:]
        if rest.strip() and (not end or "<atem:invoke" in rest):
            events.append(("text", rest))
        return events

    def _finalize_segment(self) -> List[Tuple[str, Any]]:
        events: List[Tuple[str, Any]] = []
        tail = self._dec.flush()
        if tail:
            events.extend(self._emit_body_text(tail))
        self._dec.reset()

        if self._channel == "tool" and self._tool_buf:
            raw = "".join(self._tool_buf)
            self._tool_buf.clear()
            events.extend(self._calls_and_rest(raw, self._recipient))
        if self._inline_atem_buf:
            raw = self._inline_atem_buf
            self._inline_atem_buf = ""
            events.extend(self._calls_and_rest(raw, ""))
        return events

    def feed(self, token_id: int) -> List[Tuple[str, Any]]:
        self.ended_turn = token_id in (self._id_eot, self._id_eos)
        if self.ended_turn:
            events = self._finalize_segment()
            self._state = "DONE"
            return events

        if token_id == self._id_eom:
            events = self._finalize_segment()
            self._state = "HEADER"
            self._hdr_ids.clear()
            return events

        if token_id == self._id_start:
            events = self._finalize_segment() if self._state == "BODY" else []
            self._state = "HEADER"
            self._hdr_ids.clear()
            return events

        if token_id == self._id_message:
            hdr_text = self._tok.decode(self._hdr_ids, skip_special_tokens=True) if self._hdr_ids else ""
            self._hdr_ids.clear()
            m = _RE_TO_HDR.search(hdr_text)
            rec = m.group(1).strip() if m else "user"
            self._recipient = rec
            if rec == "self":
                self._channel = "thinking"
            elif not self._allow_tools or rec in ("user", "commentary", ""):
                self._channel = "text"
            else:
                self._channel = "tool"
                self._tool_buf.clear()
            self._dec.reset()
            self._state = "BODY"
            return []

        if self._state == "HEADER":
            if token_id == self._dec.pad_id:
                return []
            self._hdr_ids.append(token_id)
            # Fallback if a non-template model or completion emits raw text without `<|message|>`
            if len(self._hdr_ids) > 12:
                hdr_text = self._tok.decode(self._hdr_ids, skip_special_tokens=False)
                if "to=" not in hdr_text and "assistant" not in hdr_text:
                    self._state = "BODY"
                    self._channel = "text"
                    self._recipient = "user"
                    self._hdr_ids.clear()
                    return [("text", hdr_text)]
            return []

        if self._state == "BODY":
            if self._channel == "thinking":
                self.reasoning_tokens += 1
            delta = self._dec.push(token_id)
            return self._emit_body_text(delta)

        return []

    def finish(self) -> List[Tuple[str, Any]]:
        events: List[Tuple[str, Any]] = []
        if self._state == "HEADER" and self._hdr_ids:
            hdr_text = self._tok.decode(self._hdr_ids, skip_special_tokens=True)
            self._hdr_ids.clear()
            if hdr_text and "to=" not in hdr_text:
                events.append(("text", hdr_text))
        elif self._state == "BODY":
            events.extend(self._finalize_segment())
        self._state = "DONE"
        return events


# ----------------------------------------------------------------------------
# Request / Message Normalization Helpers
# ----------------------------------------------------------------------------


def _normalize_openai_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    norm: List[Dict[str, Any]] = []
    for m in messages:
        nm = dict(m)
        if nm.get("role") == "assistant" and nm.get("tool_calls"):
            tcs = []
            for tc in nm["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        args = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except Exception:
                        args = {}
                elif not isinstance(args, dict):
                    args = {}
                fn["arguments"] = args
                tc_copy["function"] = fn
                tcs.append(tc_copy)
            nm["tool_calls"] = tcs
        norm.append(nm)
    return norm


def _extract_tool_schemas(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    schemas: Dict[str, Dict[str, Any]] = {}
    if not tools:
        return schemas
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            name = fn.get("name")
            if name:
                schemas[name] = fn.get("parameters") or {}
        elif "name" in t:
            schemas[t["name"]] = t.get("input_schema") or t.get("parameters") or {}
    return schemas


def _anthropic_to_openai(body: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]], str]:
    messages: List[Dict[str, Any]] = []
    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        messages.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        parts = [p.get("text", "") for p in sys_val if isinstance(p, dict) and p.get("type") == "text"]
        if parts:
            messages.append({"role": "system", "content": "\n".join(parts)})

    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": ""})
            continue

        if role == "assistant":
            text_parts: List[str] = []
            think_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            for blk in content:
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(blk.get("text", ""))
                elif btype == "thinking":
                    think_parts.append(blk.get("thinking", ""))
                elif btype == "tool_use":
                    inp = blk.get("input")
                    if not isinstance(inp, dict):
                        inp = {}
                    tool_calls.append(
                        {
                            "id": blk.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": blk.get("name", ""), "arguments": inp},
                        }
                    )
            amsg: Dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
            if think_parts:
                amsg["reasoning_content"] = "".join(think_parts)
            if tool_calls:
                amsg["tool_calls"] = tool_calls
            messages.append(amsg)
        else:
            user_parts: List[str] = []
            tool_msgs: List[Dict[str, Any]] = []
            for blk in content:
                btype = blk.get("type")
                if btype == "text":
                    user_parts.append(blk.get("text", ""))
                elif btype == "tool_result":
                    tcontent = blk.get("content", "")
                    if isinstance(tcontent, list):
                        tcontent = "\n".join(
                            p.get("text", "") for p in tcontent if isinstance(p, dict) and p.get("type") == "text"
                        )
                    tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": blk.get("tool_use_id", ""),
                            "content": "" if tcontent is None else str(tcontent),
                        }
                    )
            for tm in tool_msgs:
                messages.append(tm)
            if user_parts or not tool_msgs:
                messages.append({"role": "user", "content": "".join(user_parts)})

    oai_tools: Optional[List[Dict[str, Any]]] = None
    if body.get("tools"):
        oai_tools = []
        for t in body["tools"]:
            oai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )

    # Map Anthropic `thinking` parameter -> Muse `reasoning_effort`
    effort = body.get("reasoning_effort") or ""  # empty: the server default (--effort)
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        ttype = thinking.get("type")
        if ttype == "disabled":
            effort = "low"
        elif ttype == "enabled":
            budget = int(thinking.get("budget_tokens") or 1024)
            if budget <= 128:
                effort = "low"
            elif budget <= 512:
                effort = "medium"
            elif budget <= 2048:
                effort = "high"
            else:
                effort = "xhigh"
    return messages, oai_tools, effort


# ----------------------------------------------------------------------------
# Backend Client (Streams tokens directly from native C++/CUDA `muse_server`)
# ----------------------------------------------------------------------------


class SpecialTokenTrie:
    """
    O(N) flat character trie with O(1) `start_set` first-character reject
    for fast special-token, tag, and stop-sequence scanning.
    """

    def __init__(self, tokens: Optional[Any] = None) -> None:
        self._children: List[Dict[str, int]] = [{}]
        self._terminal: List[Optional[Tuple[str, Any]]] = [None]
        self._start_set: set = set()
        self._max_len: int = 0
        self._count: int = 0
        if tokens is not None:
            if isinstance(tokens, dict):
                for tok, val in tokens.items():
                    self.add(tok, val)
            else:
                for tok in tokens:
                    self.add(tok, tok)

    def add(self, token: str, value: Any = None) -> None:
        if not token:
            return
        if value is None:
            value = token
        node = 0
        children = self._children
        terminal = self._terminal
        for ch in token:
            nxt = children[node].get(ch)
            if nxt is None:
                nxt = len(children)
                children[node][ch] = nxt
                children.append({})
                terminal.append(None)
            node = nxt
        if terminal[node] is None:
            self._count += 1
        terminal[node] = (token, value)
        self._start_set.add(token[0])
        if len(token) > self._max_len:
            self._max_len = len(token)

    def __len__(self) -> int:
        return self._count

    @property
    def max_len(self) -> int:
        return self._max_len

    def match_at(self, text: str, pos: int) -> Optional[Tuple[int, str, Any]]:
        """Longest match starting at `pos`: returns `(end_pos, token, value)` or `None`."""
        n = len(text)
        if pos >= n or text[pos] not in self._start_set:
            return None
        children = self._children
        terminal = self._terminal
        node = 0
        best: Optional[Tuple[int, str, Any]] = None
        i = pos
        while i < n:
            nxt = children[node].get(text[i])
            if nxt is None:
                break
            node = nxt
            i += 1
            term = terminal[node]
            if term is not None:
                best = (i, term[0], term[1])
        return best

    def find_first(self, text: str, start: int = 0) -> Optional[Tuple[int, int, str, Any]]:
        """Single O(N) pass: returns `(start_idx, end_idx, token, value)` of earliest match or `None`."""
        if not self._start_set or not text:
            return None
        start_set = self._start_set
        children = self._children
        terminal = self._terminal
        n = len(text)
        i = start
        while i < n:
            ch = text[i]
            if ch not in start_set:
                i += 1
                continue
            node = 0
            best: Optional[Tuple[int, str, Any]] = None
            j = i
            while j < n:
                nxt = children[node].get(text[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                term = terminal[node]
                if term is not None:
                    best = (j, term[0], term[1])
            if best is not None:
                return (i, best[0], best[1], best[2])
            i += 1
        return None

    def scan(self, text: str) -> List[Tuple[int, int, str, Any]]:
        """Single O(N) left-to-right non-overlapping scan returning all `(start, end, token, value)` matches."""
        if not self._start_set or not text:
            return []
        start_set = self._start_set
        children = self._children
        terminal = self._terminal
        n = len(text)
        out: List[Tuple[int, int, str, Any]] = []
        i = 0
        while i < n:
            if text[i] not in start_set:
                i += 1
                continue
            node = 0
            best: Optional[Tuple[int, str, Any]] = None
            j = i
            while j < n:
                nxt = children[node].get(text[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                term = terminal[node]
                if term is not None:
                    best = (j, term[0], term[1])
            if best is not None:
                out.append((i, best[0], best[1], best[2]))
                i = best[0]
            else:
                i += 1
        return out

    def split(self, text: str) -> List[Tuple[bool, str, Any]]:
        """Split `text` into `(is_special, chunk, value)` segments in O(N)."""
        matches = self.scan(text)
        if not matches:
            return [(False, text, None)] if text else []
        out: List[Tuple[bool, str, Any]] = []
        pos = 0
        for s, e, tok, val in matches:
            if s > pos:
                out.append((False, text[pos:s], None))
            out.append((True, tok, val))
            pos = e
        if pos < len(text):
            out.append((False, text[pos:], None))
        return out

    def held_suffix_len(self, text: str) -> int:
        """Longest trailing suffix of `text` (strictly shorter than max_len) that is a valid prefix in the trie."""
        if self._max_len <= 1 or not text:
            return 0
        start_set = self._start_set
        children = self._children
        n = len(text)
        max_check = min(n, self._max_len - 1)
        for length in range(max_check, 0, -1):
            pos = n - length
            if text[pos] not in start_set:
                continue
            node = 0
            ok = True
            for j in range(pos, n):
                nxt = children[node].get(text[j])
                if nxt is None:
                    ok = False
                    break
                node = nxt
            if ok:
                return length
        return 0


class ResponseStore:
    """Bounded thread-safe LRU store for stateful /v1/responses conversations."""

    def __init__(self, max_entries: int = 256, max_bytes: int = 32 * 1024 * 1024) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1024, int(max_bytes))
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._total_bytes: int = 0

    @staticmethod
    def _estimate_bytes(
        response_obj: Dict[str, Any],
        clean_messages: List[Dict[str, Any]],
        instructions: Optional[str],
    ) -> int:
        return (
            len(json.dumps(response_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            + len(json.dumps(clean_messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            + len((instructions or "").encode("utf-8"))
            + 256
        )

    def put(
        self,
        resp_id: str,
        response_obj: Dict[str, Any],
        clean_messages: List[Dict[str, Any]],
        instructions: Optional[str],
        created_at: int,
    ) -> Dict[str, Any]:
        approx_bytes = self._estimate_bytes(response_obj, clean_messages, instructions)
        entry: Dict[str, Any] = {
            "id": resp_id,
            "response_obj": copy.deepcopy(response_obj),
            "clean_messages": copy.deepcopy(clean_messages),
            "instructions": instructions,
            "created_at": int(created_at),
            "approx_bytes": approx_bytes,
        }
        with self._lock:
            old = self._entries.pop(resp_id, None)
            if old is not None:
                self._total_bytes -= int(old["approx_bytes"])
            if approx_bytes > self.max_bytes:
                return entry
            self._entries[resp_id] = entry
            self._total_bytes += approx_bytes
            while self._entries and (len(self._entries) > self.max_entries or self._total_bytes > self.max_bytes):
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes -= int(evicted["approx_bytes"])
        return entry

    def get(self, resp_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._entries.get(resp_id)
            if entry is None:
                return None
            self._entries.move_to_end(resp_id)
            return {
                "id": entry["id"],
                "response_obj": copy.deepcopy(entry["response_obj"]),
                "clean_messages": copy.deepcopy(entry["clean_messages"]),
                "instructions": entry["instructions"],
                "created_at": entry["created_at"],
                "approx_bytes": entry["approx_bytes"],
            }

    def delete(self, resp_id: str) -> bool:
        with self._lock:
            entry = self._entries.pop(resp_id, None)
            if entry is None:
                return False
            self._total_bytes -= int(entry["approx_bytes"])
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes


def _parse_sse_pace_ms() -> float:
    raw = os.environ.get("MUSE_SSE_PACE_MS", "4").strip()
    try:
        val = float(raw)
        return val if val > 0.0 else 0.0
    except ValueError:
        return 4.0


class SmoothSsePacer:
    """
    4 ms zero-overhead smooth SSE token pacer.

    - Token 0 (first emitted delta): always 0 ms delay (preserves TTFT).
    - `pace_ms <= 0` or `active_prefills == 0`: zero overhead immediate pass-through.
    - While `active_prefills > 0`: spaces burst deltas at `pace_ms` intervals.
    - Terminal frames (`flush()` / done / error): immediate flush with zero sleep.
    """

    def __init__(
        self,
        pace_ms: float,
        get_active_prefills: Callable[[], int],
        clock_ns_fn: Callable[[], int] = time.monotonic_ns,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._pace_ns = int(max(0.0, float(pace_ms)) * 1_000_000)
        self._get_active_prefills = get_active_prefills
        self._clock_ns = clock_ns_fn
        self._sleep = sleep_fn
        self._seen_first = False
        self._last_emit_ns = 0
        self.paced_waits = 0

    def pace_before_emit(self) -> None:
        if not self._seen_first:
            self._seen_first = True
            if self._pace_ns > 0:
                self._last_emit_ns = self._clock_ns()
            return
        if self._pace_ns <= 0 or self._get_active_prefills() <= 0:
            return
        now_ns = self._clock_ns()
        remaining_ns = self._pace_ns - (now_ns - self._last_emit_ns)
        if remaining_ns > 0:
            self.paced_waits += 1
            self._sleep(remaining_ns / 1_000_000_000.0)
            self._last_emit_ns = self._clock_ns()
        else:
            self._last_emit_ns = now_ns

    def flush(self) -> None:
        """Flush terminal frame immediately with zero delay."""
        return


def _normalize_response_format(fmt: Optional[Any]) -> Optional[Dict[str, Any]]:
    """Normalize Chat Completions `response_format` or Responses `text.format` for backend FSM."""
    if not isinstance(fmt, dict):
        return None
    ftype = fmt.get("type")
    if ftype == "json_object":
        return {"type": "json_object"}
    if ftype == "json_schema":
        js = fmt.get("json_schema")
        if isinstance(js, dict) and "schema" in js:
            return fmt
        if "schema" in fmt:
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": fmt.get("name") or "response",
                    "schema": fmt["schema"],
                    "strict": bool(fmt.get("strict", True)),
                },
            }
    return None


def _responses_text(content: Any) -> str:
    """Text of a Responses `content` / `output` field: a string, a list of parts, or null."""
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in ("input_text", "output_text", "text"):
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


def _responses_input_to_messages(inp: Any) -> List[Dict[str, Any]]:
    """Convert OpenAI Responses API `input` (str or item array) to OpenAI chat messages."""
    if isinstance(inp, str):
        return [{"role": "user", "content": inp}]
    if not isinstance(inp, list):
        return []
    # Drop unanswered cuts before matching reasoning to the next message or call.
    answered = {
        str(item["call_id"]) for item in inp
        if isinstance(item, dict) and item.get("type") == "function_call_output" and item.get("call_id")
    }
    inp = [item for item in inp if not (
        isinstance(item, dict) and item.get("type") == "function_call"
        and item.get("status") == "incomplete" and str(item.get("call_id") or "") not in answered
    )]
    messages: List[Dict[str, Any]] = []

    def join_reasoning() -> None:
        # Only a reasoning item has no content field. Join it to the next answer or call.
        if len(messages) >= 2 and "content" not in messages[-2] and messages[-1]["role"] == "assistant":
            answer = messages.pop()
            messages[-1].update(answer)

    for i, item in enumerate(inp):
        if isinstance(item, str):
            messages.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "reasoning":
            after = next((x for x in inp[i + 1 :] if not (isinstance(x, dict) and x.get("type") == "reasoning")), None)
            after = after if isinstance(after, dict) else {}
            answer_next = after.get("type") in (None, "message") and after.get("role") == "assistant"
            # Muse returns the thought in summary, sometimes after the message.
            for key, kind in (("content", "reasoning_text"), ("summary", "summary_text")):
                parts = item.get(key)
                if not isinstance(parts, list):
                    continue
                text = "".join(p["text"] for p in parts if isinstance(p, dict)
                               and p.get("type") == kind and isinstance(p.get("text"), str))
                if text:
                    last = messages[-1] if messages else {}
                    # Muse can think after its answer, so a thought before a call may belong to the answer
                    # in front. One before another answer never does, nor one behind an answer that has its own.
                    own = "content" in last and (answer_next or (
                        "reasoning_content" in last and after.get("type") == "function_call"))
                    if last.get("role") != "assistant" or own:
                        last = {"role": "assistant"}
                        messages.append(last)
                    last["reasoning_content"] = last.get("reasoning_content", "") + text
                    break
        if itype == "function_call_output":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(item.get("call_id") or ""),
                    "content": _responses_text(item.get("output")),
                }
            )
            continue
        if itype == "function_call":
            args = item.get("arguments", {})
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                    args = parsed if isinstance(parsed, dict) else {"value": parsed}
                except Exception:
                    args = {}
            elif not isinstance(args, dict):
                args = {}
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": str(item.get("call_id") or f"call_{uuid.uuid4().hex[:12]}"),
                            "type": "function",
                            "function": {"name": str(item.get("name") or ""), "arguments": args},
                        }
                    ],
                }
            )
            join_reasoning()
            continue
        if itype not in (None, "message"):
            continue  # e.g. a `reasoning` item sent back from an earlier output: not something the user said
        role = str(item.get("role") or "user")
        messages.append({"role": role, "content": _responses_text(item.get("content"))})
        join_reasoning()
    return messages


def _normalize_responses_tools(tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    if not tools:
        return None
    out: List[Dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
        elif t.get("type") == "function" and "name" in t:
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                    },
                }
            )
    return out or None


class _ReaderGone(Exception):
    pass


class _BackendHTTPError(str):
    """Keep the HTTP details for JSON replies and the existing text for streams."""

    def __new__(cls, status: int, body: str):
        error = super().__new__(cls, f"Backend HTTP {status}: {body}")
        error.status = status
        error.body = body
        return error


class MuseBackendClient:
    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self._prefill_lock = threading.Lock()
        self._active_prefills = 0

    def _inc_prefill(self) -> None:
        with self._prefill_lock:
            self._active_prefills += 1

    def _dec_prefill(self) -> None:
        with self._prefill_lock:
            if self._active_prefills > 0:
                self._active_prefills -= 1

    @property
    def active_prefills(self) -> int:
        with self._prefill_lock:
            return self._active_prefills

    def get_active_prefills(self) -> int:
        return self._active_prefills

    def health(self) -> Dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            data = resp.read().decode("utf-8", errors="replace")
            if resp.status == 503:
                return {"status": "unavailable"}
            return json.loads(data) if resp.status == 200 else {"status": "error", "code": resp.status, "detail": data}
        finally:
            conn.close()

    def stream_tokens(
        self, payload: Dict[str, Any], check_reader: Optional[Callable[..., None]] = None
    ) -> Generator[Tuple[str, Any], None, None]:
        """Yield optional prefill stats, token IDs and final stats, or an error."""
        req_payload = dict(payload)
        req_payload["stream"] = True
        req_payload["include_prefill"] = True
        body = json.dumps(req_payload, separators=(",", ":")).encode("utf-8")

        conn = http.client.HTTPConnection(self.host, self.port, timeout=3600)
        waiting_first = True
        self._inc_prefill()
        try:
            conn.request(
                "POST",
                "/v1/token_completions",
                body=body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
            )
            if check_reader:
                check_reader(conn.sock)
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read().decode("utf-8", errors="replace")
                self._dec_prefill()
                waiting_first = False
                yield ("error", _BackendHTTPError(resp.status, err_txt))
                return

            while True:
                line_b = resp.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                if check_reader:
                    check_reader()
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    return
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue
                if "t" in ev:
                    if waiting_first:
                        self._dec_prefill()
                        waiting_first = False
                        if "cached_tokens" in ev:
                            yield ("stats", ev)
                    yield ("token", int(ev["t"]))
                elif ev.get("done"):
                    if waiting_first:
                        self._dec_prefill()
                        waiting_first = False
                    yield ("stats", ev)
                elif "error" in ev:
                    if waiting_first:
                        self._dec_prefill()
                        waiting_first = False
                    yield ("error", str(ev["error"]))
            if waiting_first:
                self._dec_prefill()
                waiting_first = False
            yield ("error", "Backend closed the stream before the answer was finished")
        except _ReaderGone:
            if conn.sock is not None:
                # A queued request needs a reset. The queue still serves a peer
                # that only closed its sending side.
                conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            else:
                resp.close()  # Connection: close transfers the socket to the response.
            raise
        except (OSError, http.client.HTTPException) as exc:
            if waiting_first:
                self._dec_prefill()
                waiting_first = False
            yield ("error", f"Backend unavailable: {exc}")
        finally:
            if waiting_first:
                self._dec_prefill()
            conn.close()


# ----------------------------------------------------------------------------
# HTTP Server & Handlers
# ----------------------------------------------------------------------------


class MuseFrontendState:
    def __init__(
        self,
        model_dir: str,
        model_name: str,
        backend_host: str,
        backend_port: int,
        api_key: str,
        default_effort: str,
        default_temp: float,
    ) -> None:
        self.model_dir = model_dir
        self.model_name = model_name
        self.api_key = api_key
        self.default_effort = default_effort
        self.default_temp = default_temp
        self.backend = MuseBackendClient(backend_host, backend_port)
        self.response_store = ResponseStore()
        self.sse_pace_ms = _parse_sse_pace_ms()
        self.tok_lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        # Older packs come with a chat template that silently drops developer messages.
        template = getattr(self.tokenizer, "chat_template", None)
        self.developer_role = "developer" if not template or "developer" in str(template) else "system"
        self.special_ids: Dict[str, Optional[int]] = {
            "bos": self._find_tok("<|begin_of_text|>", self.tokenizer.bos_token_id),
            "eos": self._find_tok("<|end_of_text|>", self.tokenizer.eos_token_id),
            "start": self._find_tok("<|start|>", None),
            "message": self._find_tok("<|message|>", None),
            "eom": self._find_tok("<|eom|>", None),
            "eot": self._find_tok("<|eot|>", None),
        }

    def _find_tok(self, text: str, fallback: Optional[int]) -> Optional[int]:
        try:
            tid = self.tokenizer.convert_tokens_to_ids(text)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id:
                return tid
        except Exception:
            pass
        return fallback

    def render_chat_prompt(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        reasoning_effort: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        must_call: bool = False,
    ) -> List[int]:
        norm_msgs = [
            {**m, "role": self.developer_role} if m.get("role") == "developer" else m
            for m in _normalize_openai_messages(messages)
        ]
        effort = reasoning_effort or self.default_effort
        if effort not in ("low", "medium", "high", "xhigh"):
            effort = self.default_effort

        kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": False,
            "reasoning_effort": effort,
        }
        if tools:
            kwargs["tools"] = tools
        if response_format:
            kwargs["response_format"] = response_format

        with self.tok_lock:
            try:
                rendered = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
            except TypeError:
                # Fallback for models without custom template kwargs
                kwargs.pop("reasoning_effort", None)
                kwargs.pop("response_format", None)
                rendered = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
            # Muse `chat_template.jinja` already prepends `<|begin_of_text|>`; avoid double BOS.
            ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            bos = self.special_ids.get("bos")
            if bos is not None and (not ids or ids[0] != bos):
                ids = [bos] + ids
        if tools and must_call and len(ids) <= REQUIRED_LINE_MAX_PROMPT:
            line = {"role": self.developer_role, "content": "You MUST call at least one tool in your next response."}
            return self.render_chat_prompt(messages + [line], tools, reasoning_effort, response_format)
        return ids

    def encode_raw(self, prompt: str) -> List[int]:
        with self.tok_lock:
            return self.tokenizer.encode(prompt, add_special_tokens=True)


def _hit_token_limit(parser: MuseChannelParser, payload: Dict[str, Any], stats: Dict[str, Any], count: int) -> bool:
    # The backend counts the end token, even when it takes the last available slot.
    if parser.ended_turn and not payload["ignore_eos"]:
        return False
    return count >= payload["max_tokens"] or bool(stats.get("context_full"))


def _trim_stop_sequence(text: str, stops: List[str]) -> Tuple[str, Optional[str]]:
    if not stops:
        return text, None
    clean_stops = [s for s in stops if s]
    if not clean_stops:
        return text, None
    if len(clean_stops) == 1:
        s = clean_stops[0]
        idx = text.find(s)
        if idx != -1:
            return text[:idx], s
        return text, None
    hit = SpecialTokenTrie(clean_stops).find_first(text)
    if hit is not None:
        return text[: hit[0]], hit[2]
    return text, None


class StopStringFilter:
    """Streaming stop strings: O(N) trie scan; text that may start a stop waits until decided."""

    def __init__(self, stops: List[str]) -> None:
        self._stops = [s for s in stops if s]
        self._trie = SpecialTokenTrie(self._stops) if self._stops else None
        self._held = ""
        self._pending = deque()
        self.matched_stop: Optional[str] = None

    def push(self, delta: str) -> Tuple[str, Optional[str]]:
        """Returns `(text safe to send, exact matched stop string or None)`."""
        if self._trie is None:
            return delta, None
        combined = self._held + delta
        self._held = ""
        hit = self._trie.find_first(combined)
        if hit is not None:
            self.matched_stop = hit[2]
            return combined[: hit[0]], hit[2]
        hold = self._trie.held_suffix_len(combined)
        if hold > 0:
            self._held = combined[-hold:]
            return combined[:-hold], None
        return combined, None

    def flush(self) -> str:
        held, self._held = self._held, ""
        return held

    def filter_events(self, events: List[Tuple[str, Any]], final: bool = False) -> Iterable[Tuple[str, Any]]:
        """Match across visible text only. Keep intervening events in order on a near miss."""
        if self._trie is None:
            yield from events
            return

        safe = 0
        for kind, value in events:
            self._pending.append((kind, value))
            if kind == "text":
                text, hit = self.push(value)
                safe += len(text)
                if hit is not None:
                    break
        if final:
            safe += len(self.flush())

        # Hold a possible stop and everything after it. On a match, discard
        # the stop text but still deliver thinking or calls that preceded it.
        while self._pending:
            kind, value = self._pending.popleft()
            if kind != "text":
                yield kind, value
                continue
            if safe:
                yield kind, value[:safe]
            if safe < len(value) and self.matched_stop is None:
                self._pending.appendleft((kind, value[safe:]))
                break
            safe = max(0, safe - len(value))


class MuseHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "musej-http/1.0"

    @property
    def state(self) -> MuseFrontendState:
        return self.server.muse_state  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[muse_http] {self.address_string()} - {fmt % args}\n")
        sys.stderr.flush()

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def _send_response_not_found(self, resp_id: str) -> None:
        self._send_json(
            404,
            {
                "error": {
                    "type": "invalid_request_error",
                    "code": "response_not_found",
                    "message": f"Response with id '{resp_id}' not found.",
                }
            },
        )

    def _send_backend_error(self, message: str, *, stream: bool = False) -> None:
        path = urllib.parse.urlsplit(self.path).path
        anthropic = path == "/v1/messages"
        status, kind, code = 502, "api_error" if anthropic else "server_error", None
        if isinstance(message, _BackendHTTPError) and message.status == 400:
            try:
                body = json.loads(message.body)
            except ValueError:
                body = None
            detail = body.get("error") if isinstance(body, dict) else None
            if not stream and isinstance(detail, str) and detail.startswith("invalid response_format:"):
                status, kind, message = 400, "invalid_request_error", detail
        # The token server sends only a string. Match the engine's prompt refusal exactly.
        elif re.fullmatch(r"Prompt has \d+ tokens, the maximum context length is \d+ \(--max-ctx\)", message):
            status, kind, code = 400, "invalid_request_error", "context_length_exceeded"
        error = {"message": message, "type": kind}
        if code:
            error["code"] = code

        if not stream:
            self._send_json(status, {"type": "error", "error": error} if anthropic else {"error": error})
        elif anthropic or path == "/v1/responses":
            self._write_sse({"type": "error", "error": error}, event="error")
        else:
            self._write_sse({"error": error})
            self._write_sse("[DONE]")

    def _new_sse_pacer(self) -> SmoothSsePacer:
        return SmoothSsePacer(self.state.sse_pace_ms, self.state.backend.get_active_prefills)

    def _send_json(self, code: int, obj: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        if self._sent_prefix:
            self._headers_buffer[0] = self._headers_buffer[0][1:]
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self._send_cors_headers()
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _begin_sse(self) -> None:
        self._streaming = True
        path = urllib.parse.urlsplit(self.path).path
        self._response_sequence = itertools.count() if path == "/v1/responses" else None
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        # Without a final chunk, EOF on shutdown looks like a finished reply.
        if self.request_version == "HTTP/1.1":
            self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._send_cors_headers()
        self.end_headers()

    def _write_sse(self, data_obj: Any, event: Optional[str] = None) -> bool:
        try:
            out = ""
            if event:
                out += f"event: {event}\n"
            if isinstance(data_obj, str):
                out += f"data: {data_obj}\n\n"
            else:
                if self._response_sequence is not None:
                    data_obj = {**data_obj, "sequence_number": next(self._response_sequence)}
                out += f"data: {json.dumps(data_obj, ensure_ascii=False, separators=(',', ':'))}\n\n"
            data = out.encode("utf-8")
            if self.request_version == "HTTP/1.1":
                data = b"%x\r\n%s\r\n" % (len(data), data)
                if data_obj == "[DONE]" or event in ("message_stop", "response.completed", "response.incomplete", "error"):
                    data += b"0\r\n\r\n"
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _check_auth(self) -> bool:
        key = self.state.api_key
        if not key:
            return True
        auth = self.headers.get("Authorization", "")
        xkey = self.headers.get("x-api-key", "")
        if auth == f"Bearer {key}" or xkey == key:
            return True
        self._send_json(401, {"error": {"message": "Invalid API key", "type": "authentication_error"}})
        return False

    _NUMERIC_PARAMS = {
        "max_tokens": int, "max_completion_tokens": int, "max_output_tokens": int,
        "top_k": int, "seed": int,
        "temperature": float, "top_p": float, "min_p": float,
    }

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        cl = int(self.headers.get("Content-Length", "0") or "0")
        if cl > MAX_REQUEST_BYTES:
            self.close_connection = True
            self._send_json(413, {"error": {"message": "request larger than 32 MiB", "type": "invalid_request_error"}})
            end = time.monotonic() + 2  # closing with unread data would reset the connection before the client has the answer
            self.connection.settimeout(1)
            try:
                while time.monotonic() < end and self.rfile.read1(65536):
                    pass
            except OSError:
                pass
            return None
        raw = self.rfile.read(cl) if cl > 0 else b"{}"
        try:
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("expected a JSON object")
            obj = {k: v for k, v in obj.items() if v is not None}  # null means "use the default"
            for key, cast in self._NUMERIC_PARAMS.items():
                if key in obj:
                    given = obj[key]
                    try:
                        obj[key] = cast(given)
                    except (TypeError, ValueError, OverflowError):
                        raise ValueError(f"{key} must be a number") from None
                    if isinstance(given, bool) or (cast is int and isinstance(given, float) and given != obj[key]):
                        raise ValueError(f"{key} must be a {'whole ' if cast is int else ''}number")
                    if key == "seed":
                        continue
                    lo, hi = -1 if key == "top_k" else 0, 1 if key in ("top_p", "min_p") else math.inf
                    if not lo <= obj[key] <= hi or obj[key] == math.inf:
                        raise ValueError(f"{key} must be {f'from {lo} to {hi}' if hi == 1 else f'at least {lo}'}")
            for key in ("stop", "stop_sequences"):
                stops = obj.get(key, [])
                if not isinstance(stops, str) and not (isinstance(stops, list) and all(isinstance(s, str) for s in stops)):
                    raise ValueError(f"{key} must be a text or a list of texts")
            if not isinstance(obj.get("stream", False), bool):
                raise ValueError("stream must be true or false")
            for key, lo, hi in (("repetition_penalty", 0.01, 100), ("presence_penalty", -2, 2), ("frequency_penalty", -2, 2)):
                if key in obj and (type(obj[key]) not in (int, float) or not (obj[key] == 0 or lo <= obj[key] <= hi)):
                    raise ValueError(f"{key} must be a number from {lo} to {hi}{', or 0 for off' if lo > 0 else ''}")
            return obj
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
            return None

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/health":
            try:
                bh = self.state.backend.health()
                ok = bh.get("status") == "ok"
                bh["frontend"] = "muse_http_server"
                bh["model"] = self.state.model_name
                self._send_json(200 if ok else 503, bh)
            except Exception as exc:
                self._send_json(503, {"status": "unavailable", "error": str(exc)})
            return

        if path == "/v1/models":
            if not self._check_auth():
                return
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.state.model_name,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "musej",
                        }
                    ],
                },
            )
            return

        if path.startswith("/v1/responses/"):
            if not self._check_auth():
                return
            resp_id = urllib.parse.unquote(path[len("/v1/responses/") :])
            if not resp_id or "/" in resp_id:
                self._send_response_not_found(resp_id)
                return
            entry = self.state.response_store.get(resp_id)
            if entry is None:
                self._send_response_not_found(resp_id)
                return
            self._send_json(200, entry["response_obj"])
            return

        self._send_json(404, {"error": {"message": f"Unknown path: {path}", "type": "not_found"}})

    def do_DELETE(self) -> None:
        if not self._check_auth():
            return
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith("/v1/responses/"):
            resp_id = urllib.parse.unquote(path[len("/v1/responses/") :])
            if not resp_id or "/" in resp_id or not self.state.response_store.delete(resp_id):
                self._send_response_not_found(resp_id)
                return
            self._send_json(200, {"id": resp_id, "object": "response.deleted", "deleted": True})
            return
        self._send_json(404, {"error": {"message": f"Unknown path: {path}", "type": "not_found"}})

    _streaming = False
    _sent_prefix = False

    def _check_reader(self, backend=None) -> None:
        # Wait for the backend while queued. During generation just poll at each event.
        poll = select.poll()
        poll.register(self.connection, 0 if self._sent_prefix else select.POLLIN)
        if backend is not None:
            poll.register(backend, select.POLLIN)
            deadline = time.monotonic() + backend.gettimeout()
        while True:
            timeout = max(0, deadline - time.monotonic()) if backend is not None else 0
            events = dict(poll.poll(timeout * 1000))
            if not events:
                if backend is not None:
                    raise TimeoutError("Backend timed out")
                return
            flags = events.get(self.connection.fileno(), 0)
            if flags & (select.POLLERR | select.POLLHUP):
                raise _ReaderGone
            if flags & select.POLLIN:
                # FIN also means shutdown(SHUT_WR). Probe once with an SSE comment
                # or the first byte of the status line. Only a lost reader resets.
                try:
                    if not self.connection.recv(1, socket.MSG_PEEK):
                        probe = b":\n\n" if self.request_version != "HTTP/1.1" else b"3\r\n:\n\n\r\n"
                        self.wfile.write(probe if self._streaming else b"H")
                        self._sent_prefix = True
                except OSError:
                    raise _ReaderGone from None
                poll.modify(self.connection, 0)
            if backend is None or backend.fileno() in events:
                return

    def do_POST(self) -> None:
        try:
            self._post()
        except _ReaderGone:
            self.close_connection = True

    def _post(self) -> None:
        if not self._check_auth():
            return
        path = urllib.parse.urlsplit(self.path).path
        body = self._read_json_body()
        if body is None:
            return

        if path in ("/v1/chat/completions", "/v1/completions"):
            n = body.get("n", 1)
            if type(n) not in (int, float) or n != 1:
                self._send_json(400, {"error": {"message": "Only n=1 is supported", "type": "invalid_request_error"}})
                return

        if _tools_disabled(body):
            body.pop("tools", None)

        if path == "/v1/chat/completions":
            self._handle_openai_chat(body)
        elif path == "/v1/completions":
            self._handle_openai_completions(body)
        elif path == "/v1/responses":
            self._handle_openai_responses(body)
        elif path == "/v1/messages":
            self._handle_anthropic_messages(body)
        else:
            self._send_json(404, {"error": {"message": f"Unknown path: {path}", "type": "not_found"}})

    def _build_backend_payload(
        self,
        prompt_ids: List[int],
        body: Dict[str, Any],
        default_max: int,
        response_format: Optional[Dict[str, Any]] = None,
        allow_tool_calls: bool = False,
    ) -> Dict[str, Any]:
        max_tokens = body.get("max_output_tokens") or body.get("max_completion_tokens") or body.get("max_tokens") or default_max
        temp = body.get("temperature")
        if temp is None:
            temp = self.state.default_temp
        seed = body.get("seed")
        if seed is None:
            seed = int(time.time_ns() & 0x7FFFFFFF) if float(temp) > 0 else 42
        payload: Dict[str, Any] = {
            "prompt_tokens": prompt_ids,
            "max_tokens": int(max_tokens),
            "temperature": float(temp),
            "top_k": int(body.get("top_k", 64)),
            "top_p": float(body.get("top_p", 0.95)),
            "min_p": float(body.get("min_p", 0.0)),
            "seed": int(seed),
            "ignore_eos": bool(body.get("ignore_eos", False)),
        }
        for key in ("repetition_penalty", "presence_penalty", "frequency_penalty"):
            if key in body:
                payload[key] = body[key]
        if "clear_cache" in body:
            payload["clear_cache"] = bool(body["clear_cache"])
        if "enable_dflash2" in body:
            payload["enable_dflash2"] = bool(body["enable_dflash2"])
        norm_rf = _normalize_response_format(response_format if response_format is not None else body.get("response_format"))
        if norm_rf is not None:
            payload["response_format"] = norm_rf
            payload["allow_tool_calls"] = allow_tool_calls
        return payload

    # ------------------------------------------------------------------------
    # OpenAI /v1/chat/completions
    # ------------------------------------------------------------------------
    def _handle_openai_chat(self, body: Dict[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(400, {"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}})
            return

        max_tokens = body.get("max_output_tokens") or body.get("max_completion_tokens", body.get("max_tokens", 4096))
        if max_tokens < 1:
            self._send_json(400, {"error": {"message": "max_tokens or max_completion_tokens must be positive", "type": "invalid_request_error"}})
            return

        tools, restrict_names = _select_tools(body, body.get("tools"))
        tool_schemas = _extract_tool_schemas(tools)
        effort = body.get("reasoning_effort")
        resp_fmt = body.get("response_format")

        try:
            prompt_ids = self.state.render_chat_prompt(messages, tools=tools, reasoning_effort=effort, response_format=resp_fmt,
                                                       must_call=_must_call(body))
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Chat template error: {exc}", "type": "invalid_request_error"}})
            return

        stops_raw = body.get("stop")
        stops = [stops_raw] if isinstance(stops_raw, str) else (list(stops_raw) if isinstance(stops_raw, list) else [])
        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        model_id = body.get("model") or self.state.model_name
        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        payload = self._build_backend_payload(
            prompt_ids, body, default_max=4096, response_format=resp_fmt, allow_tool_calls=bool(tool_schemas)
        )
        parser = MuseChannelParser(self.state.tokenizer, self.state.special_ids, tool_schemas,
                                   allow_tools=not _tools_disabled(body), restrict_names=restrict_names,
                                   parallel_tool_calls=body.get("parallel_tool_calls") is not False)

        if not stream:
            content_parts: List[str] = []
            reason_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            stats: Dict[str, Any] = {}
            tok_count = 0
            stopped_by_seq = False

            gen = self.state.backend.stream_tokens(payload, self._check_reader)
            for kind, val in gen:
                if kind == "error":
                    self._send_backend_error(val)
                    return
                if kind == "stats":
                    stats = val
                    continue
                tok_count += 1
                for ev_type, ev_val in parser.feed(val):
                    if ev_type == "thinking":
                        reason_parts.append(ev_val)
                    elif ev_type == "text":
                        content_parts.append(ev_val)
                        if stops:
                            joined = "".join(content_parts)
                            trimmed, hit = _trim_stop_sequence(joined, stops)
                            if hit:
                                content_parts = [trimmed]
                                stopped_by_seq = True
                                break
                    elif ev_type == "tool_call":
                        tool_calls.append(ev_val)
                if stopped_by_seq:
                    gen.close()
                    break

            for ev_type, ev_val in parser.finish():
                if ev_type == "thinking":
                    reason_parts.append(ev_val)
                elif ev_type == "text" and not stopped_by_seq:
                    content_parts.append(ev_val)
                elif ev_type == "tool_call":
                    tool_calls.append(ev_val)

            full_content = "".join(content_parts)
            if stops:
                full_content, _ = _trim_stop_sequence(full_content, stops)
            full_reason = "".join(reason_parts)

            msg_obj: Dict[str, Any] = {"role": "assistant", "content": full_content if (full_content or not tool_calls) else None}
            if full_reason:
                msg_obj["reasoning_content"] = full_reason
            if tool_calls:
                msg_obj["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"], ensure_ascii=False)},
                    }
                    for tc in tool_calls
                ]
            limited = not stopped_by_seq and _hit_token_limit(parser, payload, stats, tok_count)
            finish_reason = "length" if limited else ("tool_calls" if tool_calls else "stop")

            prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
            cached_n = int(stats.get("cached_tokens", 0))
            comp_n = int(stats.get("completion_tokens", tok_count))
            extra_hdrs = {
                "x-muse-ttft-ms": f"{stats.get('ttft_ms', 0.0):.2f}",
                "x-muse-decode-tps": f"{stats.get('decode_tps', 0.0):.2f}",
                "x-muse-accept-len": f"{stats.get('avg_accept_len', 0.0):.2f}",
            }
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": prompt_n,
                        "completion_tokens": comp_n,
                        "total_tokens": prompt_n + comp_n,
                        "prompt_tokens_details": {"cached_tokens": cached_n},
                    },
                },
                extra_headers=extra_hdrs,
            )
            return

        # Streaming SSE mode
        self._begin_sse()
        first_chunk = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        if not self._write_sse(first_chunk):
            return

        stats = {}
        tok_count = 0
        tc_index = 0
        has_tool_calls = False
        stopped_by_seq = False
        stop_filter = StopStringFilter(stops)
        pacer = self._new_sse_pacer()

        def emit_text(text: str) -> bool:
            if not text:
                return True
            pacer.pace_before_emit()
            return self._write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                }
            )

        def emit_events(events: List[Tuple[str, Any]], final: bool = False) -> bool:
            nonlocal tc_index, has_tool_calls, stopped_by_seq
            for ev_type, ev_val in stop_filter.filter_events(events, final):
                if ev_type == "thinking":
                    pacer.pace_before_emit()
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"reasoning_content": ev_val}, "finish_reason": None}],
                    }
                    if not self._write_sse(chunk):
                        return False
                elif ev_type == "text":
                    if not emit_text(ev_val):
                        return False
                elif ev_type == "tool_call":
                    has_tool_calls = True
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": tc_index,
                                            "id": ev_val["id"],
                                            "type": "function",
                                            "function": {
                                                "name": ev_val["name"],
                                                "arguments": json.dumps(ev_val["arguments"], ensure_ascii=False),
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                    tc_index += 1
                    if not self._write_sse(chunk):
                        return False
            stopped_by_seq = stop_filter.matched_stop is not None
            return not stopped_by_seq

        gen = self.state.backend.stream_tokens(payload, self._check_reader)
        client_ok = True
        for kind, val in gen:
            if kind == "error":
                pacer.flush()
                self._send_backend_error(val, stream=True)
                return
            if kind == "stats":
                stats = val
                continue
            tok_count += 1
            if not emit_events(parser.feed(val)):
                client_ok = not stopped_by_seq
                gen.close()
                break

        if not stopped_by_seq and client_ok:
            emit_events(parser.finish(), final=True)
        pacer.flush()

        limited = not stopped_by_seq and _hit_token_limit(parser, payload, stats, tok_count)
        finish_reason = "length" if limited else ("tool_calls" if has_tool_calls else "stop")
        final_chunk: Dict[str, Any] = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        self._write_sse(final_chunk)
        if include_usage:
            prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
            cached_n = int(stats.get("cached_tokens", 0))
            comp_n = int(stats.get("completion_tokens", tok_count))
            self._write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_n,
                        "completion_tokens": comp_n,
                        "total_tokens": prompt_n + comp_n,
                        "prompt_tokens_details": {"cached_tokens": cached_n},
                    },
                }
            )
        self._write_sse("[DONE]")

    # ------------------------------------------------------------------------
    # OpenAI Legacy /v1/completions
    # ------------------------------------------------------------------------
    def _handle_openai_completions(self, body: Dict[str, Any]) -> None:
        prompt = body.get("prompt")
        if not isinstance(prompt, (str, list)):
            self._send_json(400, {"error": {"message": "prompt must be a string or a list of token IDs", "type": "invalid_request_error"}})
            return
        if isinstance(prompt, list) and prompt and not isinstance(prompt[0], int):
            if len(prompt) > 1:
                self._send_json(400, {"error": {"message": "Batched prompts are not supported, send one per request", "type": "invalid_request_error"}})
                return
            prompt = prompt[0]
        if isinstance(prompt, list):
            if not all(isinstance(x, int) for x in prompt):
                self._send_json(400, {"error": {"message": "prompt must be a string or a list of token IDs", "type": "invalid_request_error"}})
                return
            prompt_ids = [int(x) for x in prompt]
        else:
            prompt_ids = self.state.encode_raw(str(prompt))

        if not prompt_ids:
            self._send_json(400, {"error": {"message": "Empty prompt", "type": "invalid_request_error"}})
            return

        stops_raw = body.get("stop")
        stops = [stops_raw] if isinstance(stops_raw, str) else (list(stops_raw) if isinstance(stops_raw, list) else [])
        stream = bool(body.get("stream", False))
        options = body.get("stream_options")
        include_usage = isinstance(options, dict) and options.get("include_usage") is True
        model_id = body.get("model") or self.state.model_name
        req_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        max_tokens = body.get("max_output_tokens") or body.get("max_completion_tokens", body.get("max_tokens", 512))
        if max_tokens < 0:
            self._send_json(400, {"error": {"message": "max_tokens must be non-negative", "type": "invalid_request_error"}})
            return
        echo_text = ""
        if body.get("echo") is True:
            if isinstance(prompt, list):
                try:
                    with self.state.tok_lock:
                        echo_text = self.state.tokenizer.decode(prompt_ids, skip_special_tokens=False)
                except (ValueError, OverflowError, TypeError):
                    self._send_json(400, {"error": {"message": "Invalid prompt token IDs", "type": "invalid_request_error"}})
                    return
            else:
                echo_text = str(prompt)
        if max_tokens == 0:
            reply = {
                "id": req_id, "object": "text_completion", "created": created, "model": model_id,
                "choices": [{"text": echo_text, "index": 0, "logprobs": None, "finish_reason": "length"}],
                "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": 0, "total_tokens": len(prompt_ids),
                          "prompt_tokens_details": {"cached_tokens": 0}},
            }
            if stream:
                self._begin_sse()
                if include_usage:
                    usage = reply.pop("usage")
                    self._write_sse(reply)
                    reply = dict(reply, choices=[], usage=usage)
                self._write_sse(reply)
                self._write_sse("[DONE]")
            else:
                self._send_json(200, reply)
            return
        payload = self._build_backend_payload(prompt_ids, body, default_max=512)
        eos_set = {x for x in (self.state.special_ids.get("eot"), self.state.special_ids.get("eos")) if x is not None}

        def usage_counts() -> Dict[str, Any]:
            prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
            comp_n = int(stats.get("completion_tokens", tok_count))
            return {
                "prompt_tokens": prompt_n,
                "completion_tokens": comp_n,
                "total_tokens": prompt_n + comp_n,
                "prompt_tokens_details": {"cached_tokens": int(stats.get("cached_tokens", 0))},
            }

        dec = IncrementalTextDecoder(self.state.tokenizer)
        stats: Dict[str, Any] = {}
        tok_count = 0
        # The backend sends usage after the last token, including the end marker.
        ended_on_eos = False
        stopped_by_seq = False

        def finish_reason() -> str:
            if ended_on_eos or stopped_by_seq:
                return "stop"
            return "length" if tok_count >= max_tokens or stats.get("context_full") else "stop"

        if not stream:
            pieces: List[str] = []
            gen = self.state.backend.stream_tokens(payload, self._check_reader)
            for kind, val in gen:
                if kind == "error":
                    self._send_backend_error(val)
                    return
                if kind == "stats":
                    stats = val
                    continue
                if ended_on_eos:
                    break
                tok_count += 1
                if val in eos_set:
                    ended_on_eos = not payload["ignore_eos"]
                    continue
                delta = dec.push(val)
                if delta:
                    pieces.append(delta)
                    if stops:
                        joined = "".join(pieces)
                        trimmed, hit = _trim_stop_sequence(joined, stops)
                        if hit:
                            pieces = [trimmed]
                            stopped_by_seq = True
                            gen.close()
                            break
            if not stopped_by_seq:
                tail = dec.flush()
                if tail:
                    pieces.append(tail)
            full_text = "".join(pieces)
            if stops:
                full_text, _ = _trim_stop_sequence(full_text, stops)
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "text": echo_text + full_text,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": finish_reason(),
                        }
                    ],
                    "usage": usage_counts(),
                },
            )
            return

        self._begin_sse()
        if echo_text and not self._write_sse({
            "id": req_id, "object": "text_completion", "created": created, "model": model_id,
            "choices": [{"text": echo_text, "index": 0, "finish_reason": None}],
        }):
            return
        stop_filter = StopStringFilter(stops)
        pacer = self._new_sse_pacer()
        gen = self.state.backend.stream_tokens(payload, self._check_reader)
        for kind, val in gen:
            if kind == "error":
                pacer.flush()
                self._send_backend_error(val, stream=True)
                return
            if kind == "stats":
                stats = val
                continue
            if ended_on_eos:
                break
            tok_count += 1
            if val in eos_set:
                ended_on_eos = not payload["ignore_eos"]
                continue
            delta = dec.push(val)
            if delta:
                to_send, hit_stop = stop_filter.push(delta)
                if hit_stop is not None:
                    stopped_by_seq = True
                if to_send:
                    pacer.pace_before_emit()
                    if not self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"text": to_send, "index": 0, "finish_reason": None}],
                        }
                    ):
                        gen.close()
                        return
                if stopped_by_seq:
                    gen.close()
                    break
        if not stopped_by_seq:
            tail, hit_stop = stop_filter.push(dec.flush())
            if hit_stop is not None:
                stopped_by_seq = True
            if not stopped_by_seq:
                tail += stop_filter.flush()
            if tail:
                pacer.pace_before_emit()
                self._write_sse(
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"text": tail, "index": 0, "finish_reason": None}],
                    }
                )
        pacer.flush()
        self._write_sse(
            {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"text": "", "index": 0, "finish_reason": finish_reason()}],
            }
        )
        if include_usage:
            self._write_sse({
                "id": req_id, "object": "text_completion", "created": created, "model": model_id,
                "choices": [], "usage": usage_counts(),
            })
        self._write_sse("[DONE]")

    # ------------------------------------------------------------------------
    # OpenAI Stateful /v1/responses
    # ------------------------------------------------------------------------
    def _handle_openai_responses(self, body: Dict[str, Any]) -> None:
        raw_input = body.get("input")
        new_msgs = _responses_input_to_messages(raw_input)
        prev_id_raw = body.get("previous_response_id")
        prev_id = str(prev_id_raw) if prev_id_raw else None

        history_msgs: List[Dict[str, Any]] = []
        if prev_id is not None:
            prev_entry = self.state.response_store.get(prev_id)
            if prev_entry is None:
                self._send_response_not_found(prev_id)
                return
            history_msgs = list(prev_entry["clean_messages"])

        if not new_msgs and not history_msgs:
            self._send_json(400, {"error": {"message": "input is required", "type": "invalid_request_error"}})
            return

        instructions_raw = body.get("instructions")
        instructions = str(instructions_raw) if instructions_raw is not None else None
        store_flag = bool(body.get("store", True))
        stream = bool(body.get("stream", False))
        model_id = body.get("model") or self.state.model_name
        resp_id = f"resp_{uuid.uuid4().hex[:24]}"
        msg_item_id = f"msg_{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        text_cfg = body.get("text") if isinstance(body.get("text"), dict) else None
        text_fmt = text_cfg.get("format") if isinstance(text_cfg, dict) and isinstance(text_cfg.get("format"), dict) else None
        norm_rf = _normalize_response_format(text_fmt)

        oai_tools = _normalize_responses_tools(body.get("tools"))
        oai_tools, restrict_names = _select_tools(body, oai_tools)
        tool_schemas = _extract_tool_schemas(oai_tools)

        effort = body.get("reasoning_effort")
        if not effort and isinstance(body.get("reasoning"), dict):
            effort = body["reasoning"].get("effort")

        prompt_msgs: List[Dict[str, Any]] = []
        if instructions:
            prompt_msgs.append({"role": "system", "content": instructions})
        prompt_msgs.extend(history_msgs)
        prompt_msgs.extend(new_msgs)

        try:
            prompt_ids = self.state.render_chat_prompt(
                prompt_msgs, tools=oai_tools, reasoning_effort=effort, response_format=norm_rf, must_call=_must_call(body)
            )
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Chat template error: {exc}", "type": "invalid_request_error"}})
            return

        payload = self._build_backend_payload(
            prompt_ids, body, default_max=4096, response_format=norm_rf, allow_tool_calls=bool(tool_schemas)
        )
        parser = MuseChannelParser(self.state.tokenizer, self.state.special_ids, tool_schemas,
                                   allow_tools=not _tools_disabled(body), restrict_names=restrict_names,
                                   parallel_tool_calls=body.get("parallel_tool_calls") is not False)

        def function_call_item(tc: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "id": tc.setdefault("item_id", f"fc_{uuid.uuid4().hex[:24]}"),
                "type": "function_call",
                "status": "completed",
                "call_id": tc["id"],
                "name": tc["name"],
                "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
            }

        reason_item_id = f"rs_{uuid.uuid4().hex[:24]}"

        def reasoning_item(text: str) -> Dict[str, Any]:
            return {
                "id": reason_item_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": text}],
            }

        def build_response_obj(
            status: str,
            full_text: str,
            full_reason: str,
            tool_calls: List[Dict[str, Any]],
            stats_d: Dict[str, Any],
            tok_n: int,
            reason_index: int = 0,
        ) -> Dict[str, Any]:
            output_items: List[Dict[str, Any]] = []
            if full_text:
                output_items.append(
                    {
                        "id": msg_item_id,
                        "type": "message",
                        "status": status,
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": full_text, "annotations": []}],
                    }
                )
            if full_reason:
                output_items.insert(reason_index, reasoning_item(full_reason))
            output_items.extend(function_call_item(tc) for tc in tool_calls)
            prompt_n = int(stats_d.get("prompt_tokens", len(prompt_ids)))
            cached_n = int(stats_d.get("cached_tokens", 0))
            comp_n = int(stats_d.get("completion_tokens", tok_n))
            return {
                "id": resp_id,
                "object": "response",
                "created_at": created,
                "status": status,
                "error": None,
                "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
                "instructions": instructions,
                "max_output_tokens": payload["max_tokens"],
                "model": model_id,
                "output": output_items if status != "in_progress" else [],
                "output_text": full_text,
                "previous_response_id": prev_id,
                "store": store_flag,
                "text": {"format": text_fmt or {"type": "text"}},
                "usage": {
                    "input_tokens": prompt_n,
                    "input_tokens_details": {"cached_tokens": cached_n},
                    "output_tokens": comp_n,
                    "output_tokens_details": {"reasoning_tokens": parser.reasoning_tokens},
                    "total_tokens": prompt_n + comp_n,
                },
            }

        def build_clean_messages(full_text: str, full_reason: str, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            clean: List[Dict[str, Any]] = list(history_msgs) + list(new_msgs)
            amsg: Dict[str, Any] = {"role": "assistant", "content": full_text if (full_text or not tool_calls) else None}
            if full_reason:
                amsg["reasoning_content"] = full_reason
            if tool_calls:
                amsg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments"]},
                    }
                    for tc in tool_calls
                ]
            clean.append(amsg)
            return clean

        if not stream:
            text_parts: List[str] = []
            reason_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            stats: Dict[str, Any] = {}
            tok_count = 0
            reason_index = 0

            def collect(events: List[Tuple[str, Any]]) -> None:
                nonlocal reason_index
                for kind, value in events:
                    if kind == "thinking":
                        if not reason_parts:
                            reason_index = int(bool(text_parts))
                        reason_parts.append(value)
                    elif kind == "text":
                        text_parts.append(value)
                    elif kind == "tool_call":
                        tool_calls.append(value)

            gen = self.state.backend.stream_tokens(payload, self._check_reader)
            for kind, val in gen:
                if kind == "error":
                    self._send_backend_error(val)
                    return
                if kind == "stats":
                    stats = val
                    continue
                tok_count += 1
                collect(parser.feed(val))

            collect(parser.finish())
            full_text = "".join(text_parts)
            full_reason = "".join(reason_parts)
            is_incomplete = _hit_token_limit(parser, payload, stats, tok_count)
            status = "incomplete" if is_incomplete else "completed"
            resp_obj = build_response_obj(status, full_text, full_reason, tool_calls, stats, tok_count, reason_index)
            if store_flag:
                self.state.response_store.put(
                    resp_id, resp_obj, build_clean_messages(full_text, full_reason, tool_calls), instructions, created
                )
            self._send_json(200, resp_obj)
            return

        # Streaming OpenAI Responses SSE mode
        self._begin_sse()
        init_resp = build_response_obj("in_progress", "", "", [], {}, 0)
        if not self._write_sse({"type": "response.created", "response": init_resp}, event="response.created"):
            return
        if not self._write_sse({"type": "response.in_progress", "response": init_resp}, event="response.in_progress"):
            return

        text_parts = []
        reason_parts = []
        tool_calls = []
        stats = {}
        tok_count = 0
        text_item_opened = False
        msg_output_index = 0
        reason_output_index = 0
        pacer = self._new_sse_pacer()

        def ensure_reason_item_open() -> bool:
            nonlocal reason_output_index
            if len(reason_parts) > 1:
                return True
            reason_output_index = int(text_item_opened)
            item = {"id": reason_item_id, "type": "reasoning", "status": "in_progress", "summary": []}
            return self._write_sse(
                {"type": "response.output_item.added", "output_index": reason_output_index, "item": item},
                event="response.output_item.added",
            )

        def ensure_text_item_open() -> bool:
            nonlocal text_item_opened, msg_output_index
            if text_item_opened:
                return True
            text_item_opened = True
            msg_output_index = int(bool(reason_parts))
            if not self._write_sse(
                {
                    "type": "response.output_item.added",
                    "output_index": msg_output_index,
                    "item": {
                        "id": msg_item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                },
                event="response.output_item.added",
            ):
                return False
            return self._write_sse(
                {
                    "type": "response.content_part.added",
                    "item_id": msg_item_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
                event="response.content_part.added",
            )

        def emit_resp_events(events: List[Tuple[str, Any]]) -> bool:
            for ev_type, ev_val in events:
                if ev_type == "thinking":
                    if not ev_val:
                        continue
                    reason_parts.append(ev_val)
                    if not ensure_reason_item_open():
                        return False
                elif ev_type == "text":
                    if not ev_val:
                        continue
                    text_parts.append(ev_val)
                    if not ensure_text_item_open():
                        return False
                    pacer.pace_before_emit()
                    if not self._write_sse(
                        {
                            "type": "response.output_text.delta",
                            "item_id": msg_item_id,
                            "output_index": msg_output_index,
                            "content_index": 0,
                            "delta": ev_val,
                        },
                        event="response.output_text.delta",
                    ):
                        return False
                elif ev_type == "tool_call":
                    tool_calls.append(ev_val)
            return True

        gen = self.state.backend.stream_tokens(payload, self._check_reader)
        for kind, val in gen:
            if kind == "error":
                pacer.flush()
                self._send_backend_error(val, stream=True)
                return
            if kind == "stats":
                stats = val
                continue
            tok_count += 1
            if not emit_resp_events(parser.feed(val)):
                gen.close()
                return

        if not emit_resp_events(parser.finish()):
            return
        pacer.flush()

        full_text = "".join(text_parts)
        full_reason = "".join(reason_parts)

        is_incomplete = _hit_token_limit(parser, payload, stats, tok_count)
        status = "incomplete" if is_incomplete else "completed"

        def finish_reason_item() -> bool:
            return self._write_sse(
                {"type": "response.output_item.done", "output_index": reason_output_index, "item": reasoning_item(full_reason)},
                event="response.output_item.done",
            )

        if full_reason and not reason_output_index and not finish_reason_item():
            return
        if text_item_opened:
            if not self._write_sse(
                {
                    "type": "response.output_text.done",
                    "item_id": msg_item_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "text": full_text,
                },
                event="response.output_text.done",
            ):
                return
            if not self._write_sse(
                {
                    "type": "response.content_part.done",
                    "item_id": msg_item_id,
                    "output_index": msg_output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": full_text, "annotations": []},
                },
                event="response.content_part.done",
            ):
                return
            if not self._write_sse(
                {
                    "type": "response.output_item.done",
                    "output_index": msg_output_index,
                    "item": {
                        "id": msg_item_id,
                        "type": "message",
                        "status": status,
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": full_text, "annotations": []}],
                    },
                },
                event="response.output_item.done",
            ):
                return

        # Clients read tool calls from their own items, not from response.completed
        if reason_output_index and not finish_reason_item():
            return
        for output_index, tc in enumerate(tool_calls, int(text_item_opened) + int(bool(full_reason))):
            item = function_call_item(tc)
            ref = {"item_id": item["id"], "output_index": output_index}
            for event, fields in (
                ("response.output_item.added", {"output_index": output_index, "item": {**item, "status": "in_progress", "arguments": ""}}),
                ("response.function_call_arguments.delta", {**ref, "delta": item["arguments"]}),
                ("response.function_call_arguments.done", {**ref, "name": item["name"], "arguments": item["arguments"]}),
                ("response.output_item.done", {"output_index": output_index, "item": item}),
            ):
                if not self._write_sse({"type": event, **fields}, event=event):
                    return

        resp_obj = build_response_obj(status, full_text, full_reason, tool_calls, stats, tok_count, reason_output_index)
        # Save first: a client may continue as soon as it reads the last event.
        if store_flag:
            self.state.response_store.put(
                resp_id, resp_obj, build_clean_messages(full_text, full_reason, tool_calls), instructions, created
            )
        self._write_sse({"type": f"response.{status}", "response": resp_obj}, event=f"response.{status}")

    # ------------------------------------------------------------------------
    # Anthropic /v1/messages
    # ------------------------------------------------------------------------
    def _handle_anthropic_messages(self, body: Dict[str, Any]) -> None:
        if not body.get("messages"):
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "messages is required"}})
            return

        try:
            oai_msgs, oai_tools, effort = _anthropic_to_openai(body)
        except (AttributeError, TypeError, ValueError):
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "messages, tools or thinking have the wrong form"}})
            return
        oai_tools, restrict_names = _select_tools(body, oai_tools)
        tool_schemas = _extract_tool_schemas(oai_tools)
        try:
            prompt_ids = self.state.render_chat_prompt(oai_msgs, tools=oai_tools, reasoning_effort=effort, must_call=_must_call(body))
        except Exception as exc:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
            return

        stops_raw = body.get("stop_sequences") or []
        stops = [stops_raw] if isinstance(stops_raw, str) else stops_raw
        stream = bool(body.get("stream", False))
        model_id = body.get("model") or self.state.model_name
        msg_id = f"msg_{uuid.uuid4().hex[:20]}"

        payload = self._build_backend_payload(
            prompt_ids, body, default_max=4096, allow_tool_calls=bool(tool_schemas)
        )
        choice = body.get("tool_choice")
        single = isinstance(choice, dict) and choice.get("disable_parallel_tool_use") is True
        parser = MuseChannelParser(self.state.tokenizer, self.state.special_ids, tool_schemas,
                                   allow_tools=not _tools_disabled(body), restrict_names=restrict_names,
                                   parallel_tool_calls=not single)

        if not stream:
            parts: List[Tuple[str, Any]] = []
            stats: Dict[str, Any] = {}
            tok_count = 0
            stop_filter = StopStringFilter(stops)
            visible_chars = 0

            def collect(events: List[Tuple[str, Any]]) -> None:
                nonlocal visible_chars
                for kind, value in events:
                    parts.append((kind, value))
                    if kind == "text":
                        text, hit = stop_filter.push(value)
                        visible_chars += len(text)
                        if hit is not None:
                            break

            gen = self.state.backend.stream_tokens(payload, self._check_reader)
            for kind, val in gen:
                if kind == "error":
                    self._send_backend_error(val)
                    return
                if kind == "stats":
                    stats = val
                    continue
                tok_count += 1
                collect(parser.feed(val))
                if stop_filter.matched_stop is not None:
                    gen.close()
                    break

            if stop_filter.matched_stop is None:
                collect(parser.finish())
            visible_chars += len(stop_filter.flush())
            matched_stop = stop_filter.matched_stop
            stopped_by_seq = matched_stop is not None

            # Trim before grouping. A stop can remove all the text
            # between two thinking segments, leaving one continuous block.
            def visible_parts() -> Iterable[Tuple[str, Any]]:
                remaining = visible_chars
                for kind, value in parts:
                    if kind == "text":
                        value = value[:remaining]
                        remaining -= len(value)
                        if not value:
                            continue
                    yield kind, value

            blocks: List[Dict[str, Any]] = []
            tool_calls: List[Dict[str, Any]] = []
            for kind, group in itertools.groupby(visible_parts(), key=lambda part: part[0]):
                if kind == "tool_call":
                    for _, tc in group:
                        tool_calls.append(tc)
                        blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]})
                else:
                    blocks.append({"type": kind, kind: "".join(value for _, value in group)})
            if not blocks:
                blocks.append({"type": "text", "text": ""})

            limited = not stopped_by_seq and _hit_token_limit(parser, payload, stats, tok_count)
            stop_reason = "max_tokens" if limited else ("tool_use" if tool_calls else ("stop_sequence" if stopped_by_seq else "end_turn"))
            prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
            cached_n = int(stats.get("cached_tokens", 0))
            comp_n = int(stats.get("completion_tokens", tok_count))
            self._send_json(
                200,
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": matched_stop if stop_reason == "stop_sequence" else None,
                    "usage": {
                        "input_tokens": max(0, prompt_n - cached_n),
                        "cache_read_input_tokens": cached_n,
                        "output_tokens": comp_n,
                    },
                },
            )
            return

        # Streaming Anthropic SSE mode
        self._begin_sse()
        if not self._write_sse(
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                },
            },
            event="message_start",
        ):
            return

        blk_idx = -1
        cur_blk_type: Optional[str] = None
        has_tools = False
        stopped_by_seq = False
        matched_stop = None
        stop_filter = StopStringFilter(stops)
        pacer = self._new_sse_pacer()
        stats = {}
        tok_count = 0

        def close_block() -> bool:
            nonlocal cur_blk_type
            if cur_blk_type is not None:
                ok = self._write_sse({"type": "content_block_stop", "index": blk_idx}, event="content_block_stop")
                cur_blk_type = None
                return ok
            return True

        def open_block(btype: str, header: Dict[str, Any]) -> bool:
            nonlocal blk_idx, cur_blk_type
            if not close_block():
                return False
            blk_idx += 1
            cur_blk_type = btype
            return self._write_sse(
                {"type": "content_block_start", "index": blk_idx, "content_block": header},
                event="content_block_start",
            )

        def emit_text(text: str) -> bool:
            if not text:
                return True
            if cur_blk_type != "text" and not open_block("text", {"type": "text", "text": ""}):
                return False
            pacer.pace_before_emit()
            return self._write_sse(
                {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": text}},
                event="content_block_delta",
            )

        def emit_events(events: List[Tuple[str, Any]], final: bool = False) -> bool:
            nonlocal has_tools, stopped_by_seq, matched_stop
            for ev_type, ev_val in stop_filter.filter_events(events, final):
                if ev_type == "thinking":
                    if cur_blk_type != "thinking":
                        if not open_block("thinking", {"type": "thinking", "thinking": ""}):
                            return False
                    pacer.pace_before_emit()
                    if not self._write_sse(
                        {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": ev_val}},
                        event="content_block_delta",
                    ):
                        return False
                elif ev_type == "text":
                    if not emit_text(ev_val):
                        return False
                elif ev_type == "tool_call":
                    has_tools = True
                    if not open_block("tool_use", {"type": "tool_use", "id": ev_val["id"], "name": ev_val["name"], "input": {}}):
                        return False
                    if not self._write_sse(
                        {
                            "type": "content_block_delta",
                            "index": blk_idx,
                            "delta": {"type": "input_json_delta", "partial_json": json.dumps(ev_val["arguments"], ensure_ascii=False)},
                        },
                        event="content_block_delta",
                    ):
                        return False
                    if not close_block():
                        return False
            matched_stop = stop_filter.matched_stop
            stopped_by_seq = matched_stop is not None
            return not stopped_by_seq

        gen = self.state.backend.stream_tokens(payload, self._check_reader)
        client_ok = True
        for kind, val in gen:
            if kind == "error":
                pacer.flush()
                self._send_backend_error(val, stream=True)
                return
            if kind == "stats":
                stats = val
                continue
            tok_count += 1
            if not emit_events(parser.feed(val)):
                client_ok = not stopped_by_seq
                gen.close()
                break

        if not stopped_by_seq and client_ok:
            emit_events(parser.finish(), final=True)
        pacer.flush()
        close_block()

        limited = not stopped_by_seq and _hit_token_limit(parser, payload, stats, tok_count)
        stop_reason = "max_tokens" if limited else ("tool_use" if has_tools else ("stop_sequence" if stopped_by_seq else "end_turn"))
        prompt_n = int(stats.get("prompt_tokens", len(prompt_ids)))
        comp_n = int(stats.get("completion_tokens", tok_count))
        self._write_sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": matched_stop if stop_reason == "stop_sequence" else None},
                # message_start already counted the full prompt before reuse was known.
                "usage": {"input_tokens": prompt_n, "output_tokens": comp_n},
            },
            event="message_delta",
        )
        self._write_sse({"type": "message_stop"}, event="message_stop")


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI & Anthropic Streaming SSE Frontend for Muse-Glimmer-1.5-30B")
    ap.add_argument("--model-dir", required=True, help="Path to Muse-Glimmer HF directory (with tokenizer.json & chat_template.jinja)")
    ap.add_argument("--model-name", default="muse-glimmer-1.5-30b", help="Exposed API model ID")
    ap.add_argument("--backend-host", default="127.0.0.1", help="muse_server host")
    ap.add_argument("--backend-port", type=int, default=8090, help="muse_server port")
    ap.add_argument("--host", default="0.0.0.0", help="HTTP bind address")
    ap.add_argument("--port", type=int, default=8000, help="HTTP bind port")
    ap.add_argument("--api-key", default=os.environ.get("MUSE_API_KEY", ""), help="Optional API key")
    ap.add_argument("--default-reasoning-effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--default-temperature", type=float, default=0.0)
    args = ap.parse_args()

    state = MuseFrontendState(
        model_dir=args.model_dir,
        model_name=args.model_name,
        backend_host=args.backend_host,
        backend_port=args.backend_port,
        api_key=args.api_key,
        default_effort=args.default_reasoning_effort,
        default_temp=args.default_temperature,
    )

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _Server((args.host, args.port), MuseHTTPHandler)
    srv.muse_state = state  # type: ignore[attr-defined]

    def _sig(_signum: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    print(
        f"[muse_http] Ready on http://{args.host}:{args.port} "
        f"(model={args.model_name}, backend=http://{args.backend_host}:{args.backend_port}, "
        f"special={state.special_ids})",
        flush=True,
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
