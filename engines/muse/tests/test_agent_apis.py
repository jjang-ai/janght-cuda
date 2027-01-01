"""CPU-only unit tests for Phase 2 Agent APIs in muse_http_server.py:
  - O(N) SpecialTokenTrie parity + linear scaling
  - Bounded thread-safe ResponseStore LRU (max_entries & max_bytes)
  - Stateful /v1/responses (POST, previous_response_id chain, 404 response_not_found,
    store=false, GET, DELETE, instructions, max_output_tokens, stream SSE, text.format)
  - Exact Anthropic stop_sequence (non-streaming JSON & streaming SSE message_delta)
  - 4 ms zero-overhead SmoothSsePacer + active_prefills tracking
"""

import http.client
import json
import os
import re
import sys
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SPECIAL = {
    "<|begin_of_text|>": 1000,
    "<|end_of_text|>": 1001,
    "<|start|>": 1002,
    "<|message|>": 1003,
    "<|eom|>": 1004,
    "<|eot|>": 1005,
}


class RecordingByteTokenizer:
    bos_token_id, eos_token_id, unk_token_id = 1000, 1001, None
    chat_template = None
    last_messages = None
    last_kwargs = None

    @classmethod
    def from_pretrained(cls, _dir):
        return cls()

    def convert_tokens_to_ids(self, text):
        return SPECIAL.get(text)

    def apply_chat_template(self, messages, **kw):
        RecordingByteTokenizer.last_messages = list(messages)
        RecordingByteTokenizer.last_kwargs = dict(kw)
        return json.dumps(messages, separators=(",", ":"))

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


sys.modules.setdefault("transformers", types.SimpleNamespace(AutoTokenizer=RecordingByteTokenizer))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import muse_http_server as front  # noqa: E402


def chat_tokens(text: str):
    return [SPECIAL["<|message|>"], *text.encode("utf-8"), SPECIAL["<|eot|>"]]


class AgentApiTestCase(unittest.TestCase):
    TOKENS = []
    FINISH = True
    BACKEND_ERROR = None
    STATS = {}

    def setUp(self):
        case = self
        self.payloads = []
        RecordingByteTokenizer.last_messages = None
        RecordingByteTokenizer.last_kwargs = None

        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                case.payload = payload
                case.payloads.append(payload)
                if case.BACKEND_ERROR:
                    status, message = case.BACKEND_ERROR
                    data = json.dumps({"error": message}).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.end_headers()
                try:
                    for t in case.TOKENS:
                        self.wfile.write(b'data: {"t":%d}\n\n' % t)
                    if case.FINISH:
                        done = json.dumps({"done": True, **case.STATS}).encode()
                        self.wfile.write(b"data: " + done + b"\n\ndata: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

        self.backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        self.front = ThreadingHTTPServer(("127.0.0.1", 0), front.MuseHTTPHandler)
        self.front.muse_state = front.MuseFrontendState(
            "", "muse", "127.0.0.1", self.backend.server_port, "", "medium", 0.0
        )
        # Ensure our recording tokenizer is installed even if another test loaded transformers first
        self.front.muse_state.tokenizer = RecordingByteTokenizer()
        front.MuseHTTPHandler.log_message = lambda *_a: None
        for s in (self.backend, self.front):
            s.daemon_threads = True
            threading.Thread(target=s.serve_forever, daemon=True).start()

    def tearDown(self):
        for s in (self.front, self.backend):
            s.shutdown()
            s.server_close()

    def request(self, method: str, path: str, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.front.server_port, timeout=10)
        try:
            headers = {}
            data = None
            if body is not None:
                data = json.dumps(body)
                headers["Content-Type"] = "application/json"
            conn.request(method, path, data, headers)
            resp = conn.getresponse()
            return resp.status, resp.read().decode("utf-8")
        finally:
            conn.close()

    @staticmethod
    def sse_events(raw: str):
        out = []
        cur_ev = None
        for line in raw.splitlines():
            if line.startswith("event: "):
                cur_ev = line[7:].strip()
            elif line.startswith("data: "):
                payload = line[6:]
                if payload == "[DONE]":
                    continue
                out.append((cur_ev, json.loads(payload)))
                cur_ev = None
        return out


class TestSpecialTokenTrie(unittest.TestCase):
    def test_parity_with_regex_and_overlapping_prefixes(self):
        tokens = [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start|>",
            "<|message|>",
            "<|eom|>",
            "<|eot|>",
            "<|e",
            "<atem:function_calls>",
            "</atem:function_calls>",
            "<atem:invoke",
            "STOP",
            "STOP_NOW",
        ] + [f"<|tok_{i}|>" for i in range(40)]

        trie = front.SpecialTokenTrie({t: idx for idx, t in enumerate(tokens)})
        self.assertEqual(len(trie), len(tokens))

        # Regex with longest-first alternation matches trie's longest-match semantics
        pattern = re.compile("|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True)))
        sample = (
            "Hello <|start|>assistant to=user<|message|>Body with <|e partial and <|eot|> "
            "then <atem:function_calls><atem:invoke name=\"f\"/></atem:function_calls> "
            "STOP_NOW trailing <|tok_17|> end <|end_of_text|>"
        )

        trie_matches = trie.scan(sample)
        re_matches = [(m.start(), m.end(), m.group(0)) for m in pattern.finditer(sample)]
        self.assertEqual([(s, e, tok) for s, e, tok, _ in trie_matches], re_matches)

        # Verify split reconstructs original text losslessly
        parts = trie.split(sample)
        self.assertEqual("".join(seg for _, seg, _ in parts), sample)
        self.assertEqual(
            [seg for is_sp, seg, _ in parts if is_sp],
            [m[2] for m in re_matches],
        )

        # Verify held_suffix_len for partial prefix holdback
        self.assertEqual(trie.held_suffix_len("hello <|end_of"), len("<|end_of"))
        self.assertEqual(trie.held_suffix_len("plain text"), 0)
        self.assertEqual(trie.held_suffix_len("end STOP_"), len("STOP_"))

    def test_linear_scaling(self):
        tokens = [f"<|special_token_{i:03d}|>" for i in range(64)]
        trie = front.SpecialTokenTrie(tokens)

        small = ("normal prose without special tokens " * 500) + "<|special_token_031|>"
        large = ("normal prose without special tokens " * 5000) + "<|special_token_031|>"  # 10x larger

        # Warm up
        trie.scan(small)

        t0 = time.perf_counter()
        for _ in range(5):
            r_small = trie.scan(small)
        dt_small = max(time.perf_counter() - t0, 1e-6)

        t1 = time.perf_counter()
        for _ in range(5):
            r_large = trie.scan(large)
        dt_large = time.perf_counter() - t1

        self.assertEqual(len(r_small), 1)
        self.assertEqual(len(r_large), 1)
        # 10x input -> linear is ~10x; quadratic would be ~100x. Allow generous 35x CI jitter headroom.
        self.assertLess(dt_large / dt_small, 35.0)


class TestResponseStore(unittest.TestCase):
    def test_lru_entry_and_byte_eviction(self):
        store = front.ResponseStore(max_entries=3, max_bytes=32 * 1024 * 1024)
        for i in range(3):
            store.put(f"r{i}", {"id": f"r{i}"}, [{"role": "user", "content": f"m{i}"}], "inst", 100 + i)
        self.assertEqual(len(store), 3)
        # Touch r0 -> r1 becomes LRU
        e0 = store.get("r0")
        self.assertIsNotNone(e0)
        self.assertEqual(set(e0.keys()), {"id", "response_obj", "clean_messages", "instructions", "created_at", "approx_bytes"})
        store.put("r3", {"id": "r3"}, [], None, 103)
        self.assertIsNone(store.get("r1"))
        self.assertIsNotNone(store.get("r0"))
        self.assertIsNotNone(store.get("r2"))
        self.assertIsNotNone(store.get("r3"))

        # Byte-bounded eviction
        bstore = front.ResponseStore(max_entries=256, max_bytes=4096)
        for i in range(20):
            bstore.put(f"b{i}", {"id": f"b{i}", "text": "x" * 700}, [], None, i)
        self.assertLessEqual(bstore.total_bytes, 4096)
        self.assertLess(len(bstore), 20)
        self.assertIsNotNone(bstore.get("b19"))

    def test_thread_safety(self):
        store = front.ResponseStore(max_entries=64, max_bytes=1024 * 1024)
        errs = []

        def worker(tid: int):
            try:
                for j in range(50):
                    rid = f"t{tid}_{j}"
                    store.put(rid, {"id": rid}, [{"role": "user", "content": rid}], None, j)
                    store.get(rid)
                    if j % 3 == 0:
                        store.delete(rid)
            except Exception as exc:
                errs.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errs, [])
        self.assertLessEqual(len(store), 64)


class TestSchemaError(AgentApiTestCase):
    def test_invalid_response_format(self):
        schema = {"type": "object", "properties": {"count": {"$ref": "#/$defs/missing"}}}
        fmt = {"type": "json_schema", "json_schema": {"name": "result", "schema": schema}}
        chat = {"messages": [{"role": "user", "content": "Count"}], "response_format": fmt}
        responses = {"input": "Count", "text": {"format": {"type": "json_schema", **fmt["json_schema"]}}}
        message = "invalid response_format: unresolved $ref: #/$defs/missing"
        completions = {"prompt": "Count", "response_format": fmt}
        for route, body in [("chat/completions", chat), ("responses", responses),
                            ("completions", completions), ("messages", chat)]:
            with self.subTest(route=route):
                self.BACKEND_ERROR = (400, message)
                status, raw = self.request("POST", "/v1/" + route, body)
                self.assertEqual(self.payload["response_format"]["json_schema"]["schema"], schema)
                self.assertEqual(status, 400, raw)
                self.assertEqual(json.loads(raw)["error"], {"message": message, "type": "invalid_request_error"})
                if route == "messages":
                    self.assertEqual(json.loads(raw)["type"], "error")

        # Streaming has already sent the status line when the backend replies.
        status, raw = self.request("POST", "/v1/chat/completions", dict(chat, stream=True))
        self.assertEqual(status, 200)
        self.assertIn(message, self.sse_events(raw)[-1][1]["error"]["message"])

        for error in [(500, message), (400, "prompt_tokens must be a non-empty int array")]:
            with self.subTest(error=error):
                self.BACKEND_ERROR = error
                status, raw = self.request("POST", "/v1/chat/completions", chat)
                self.assertEqual(status, 502, raw)
                self.assertEqual(json.loads(raw)["error"]["type"], "server_error")


class TestStatefulResponsesApi(AgentApiTestCase):
    def test_developer_after_instructions(self):
        self.TOKENS = chat_tokens("OK")
        instructions = {"role": "system", "content": "Be brief."}
        developer = {"role": "developer", "content": "Answer in Chinese."}
        user = {"role": "user", "content": "Hello"}
        # Muse renders a distinct developer header after the initial instructions.
        status, _ = self.request("POST", "/v1/chat/completions", {"messages": [instructions, developer, user]})
        self.assertEqual(status, 200)
        chat_ids = self.payload["prompt_tokens"]
        status, raw = self.request("POST", "/v1/responses", {
            "instructions": instructions["content"], "input": [developer, user]})
        self.assertEqual(status, 200)
        self.assertEqual(self.payload["prompt_tokens"], chat_ids)

        status, _ = self.request("POST", "/v1/responses", {
            "previous_response_id": json.loads(raw)["id"], "instructions": "Be precise.", "input": "Again"})
        self.assertEqual(status, 200)
        self.assertEqual(RecordingByteTokenizer.last_messages[1], developer)

    def test_template_without_developer_role(self):
        self.addCleanup(setattr, RecordingByteTokenizer, "chat_template", None)
        for template, role in (("{% if role == 'system' %}", "system"), ("{% if role == 'developer' %}", "developer")):
            RecordingByteTokenizer.chat_template = template
            state = front.MuseFrontendState("", "muse", "127.0.0.1", 1, "", "low", 0.0)
            for route, field in (("chat", "messages"), ("responses", "input")):
                with self.subTest(role=role, route=route):
                    messages = [{"role": "system", "content": "Be brief."},
                                {"role": "developer", "content": "Answer in Chinese."}, {"role": "user", "content": "Hi"}]
                    if field == "input":
                        messages = front._responses_input_to_messages(messages)
                    state.render_chat_prompt(messages)
                    self.assertEqual([m["role"] for m in RecordingByteTokenizer.last_messages], ["system", role, "user"])

    def test_post_chain_get_delete_and_404(self):
        # Turn 1
        self.TOKENS = chat_tokens("Hello Alice!")
        st1, raw1 = self.request(
            "POST",
            "/v1/responses",
            {"input": "My name is Alice.", "instructions": "Be concise.", "max_output_tokens": 64},
        )
        self.assertEqual(st1, 200)
        r1 = json.loads(raw1)
        self.assertEqual(r1["object"], "response")
        self.assertEqual(r1["status"], "completed")
        self.assertEqual(r1["output_text"], "Hello Alice!")
        self.assertEqual(r1["instructions"], "Be concise.")
        self.assertEqual(self.payload["max_tokens"], 64)
        self.assertEqual(
            RecordingByteTokenizer.last_messages,
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "My name is Alice."},
            ],
        )

        # GET stored response
        st_get, raw_get = self.request("GET", f"/v1/responses/{r1['id']}")
        self.assertEqual(st_get, 200)
        self.assertEqual(json.loads(raw_get)["id"], r1["id"])
        self.assertEqual(json.loads(raw_get)["output_text"], "Hello Alice!")

        # Turn 2 chained via previous_response_id (array input)
        self.TOKENS = chat_tokens("Your name is Alice.")
        st2, raw2 = self.request(
            "POST",
            "/v1/responses",
            {
                "previous_response_id": r1["id"],
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "What is my name?"}]}],
            },
        )
        self.assertEqual(st2, 200)
        r2 = json.loads(raw2)
        self.assertEqual(r2["previous_response_id"], r1["id"])
        self.assertEqual(r2["output_text"], "Your name is Alice.")
        # Verify clean_messages from turn 1 were prepended before turn 2!
        self.assertEqual(
            RecordingByteTokenizer.last_messages,
            [
                {"role": "user", "content": "My name is Alice."},
                {"role": "assistant", "content": "Hello Alice!"},
                {"role": "user", "content": "What is my name?"},
            ],
        )

        # Unknown previous_response_id -> 404 response_not_found
        st_miss, raw_miss = self.request(
            "POST", "/v1/responses", {"previous_response_id": "resp_does_not_exist", "input": "hi"}
        )
        self.assertEqual(st_miss, 404)
        err_miss = json.loads(raw_miss)["error"]
        self.assertEqual(err_miss["type"], "invalid_request_error")
        self.assertEqual(err_miss["code"], "response_not_found")

        # store=false -> not retrievable via GET
        self.TOKENS = chat_tokens("ephemeral")
        st_ns, raw_ns = self.request("POST", "/v1/responses", {"input": "secret", "store": False})
        self.assertEqual(st_ns, 200)
        r_ns = json.loads(raw_ns)
        self.assertFalse(r_ns["store"])
        st_ns_get, raw_ns_get = self.request("GET", f"/v1/responses/{r_ns['id']}")
        self.assertEqual(st_ns_get, 404)
        self.assertEqual(json.loads(raw_ns_get)["error"]["code"], "response_not_found")

        # DELETE stored response -> 200 deleted, subsequent GET/DELETE -> 404
        st_del, raw_del = self.request("DELETE", f"/v1/responses/{r1['id']}")
        self.assertEqual(st_del, 200)
        self.assertEqual(json.loads(raw_del), {"id": r1["id"], "object": "response.deleted", "deleted": True})
        st_after, raw_after = self.request("GET", f"/v1/responses/{r1['id']}")
        self.assertEqual(st_after, 404)
        self.assertEqual(json.loads(raw_after)["error"]["code"], "response_not_found")
        st_del2, raw_del2 = self.request("DELETE", f"/v1/responses/{r1['id']}")
        self.assertEqual(st_del2, 404)
        self.assertEqual(json.loads(raw_del2)["error"]["code"], "response_not_found")

    def test_response_limit_matches_backend(self):
        self.TOKENS = chat_tokens("ok")
        for fields, limit in (
            ({"max_completion_tokens": 64}, 64),
            ({"max_output_tokens": None, "max_completion_tokens": 32, "max_tokens": 16}, 32),
            ({"max_output_tokens": 48, "max_completion_tokens": 32, "max_tokens": 16}, 48),
            ({"max_completion_tokens": None, "max_tokens": 16}, 16),
            ({}, 4096),
        ):
            for stream in (False, True):
                with self.subTest(fields=fields, stream=stream):
                    status, raw = self.request("POST", "/v1/responses", dict(input="Hi", stream=stream, **fields))
                    self.assertEqual(status, 200)
                    self.assertEqual(self.payload["max_tokens"], limit)
                    if stream:
                        events = self.sse_events(raw)
                        self.assertEqual((events[0][0], events[-1][0]), ("response.created", "response.completed"))
                        replies = [event["response"] for _, event in events if "response" in event]
                    else:
                        replies = [json.loads(raw)]
                    status, saved = self.request("GET", "/v1/responses/" + replies[-1]["id"])
                    self.assertEqual(status, 200)
                    replies.append(json.loads(saved))
                    self.assertEqual([r["max_output_tokens"] for r in replies], [limit] * len(replies))

    def test_responses_input_accepts_earlier_output_items(self):
        self.TOKENS = chat_tokens("ok")
        call = {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "weather", "arguments": '{"city":"Paris"}'}
        st, _ = self.request(
            "POST",
            "/v1/responses",
            {
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
                    {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "hm"}]},
                    {"type": "reasoning", "id": "rs_2", "summary": [], "content": None},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Let me look."}]},
                    call,
                    {"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_text", "text": "sunny"}]},
                ]
            },
        )
        self.assertEqual(st, 200)
        msgs = RecordingByteTokenizer.last_messages
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "assistant", "tool"])
        self.assertEqual([m["content"] for m in msgs], ["Weather?", "Let me look.", None, "sunny"])
        self.assertEqual(msgs[1].get("reasoning_content"), "hm")
        thought = {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "plan"}]}
        replay = front._responses_input_to_messages([thought, call])
        self.assertEqual(replay, [dict(msgs[2], reasoning_content="plan")])
        # Two answers in a row keep their own thoughts, before or after the first answer.
        first, second = ({"type": "message", "role": "assistant", "content": t} for t in ("One.", "Two."))
        other = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "check"}]}
        one, two = ({"role": "assistant", "content": t} for t in ("One.", "Two."))
        for items, expected in (
            ([first, other, second], [one, dict(two, reasoning_content="check")]),
            ([thought, first, other, second], [dict(one, reasoning_content="plan"), dict(two, reasoning_content="check")]),
            ([thought, first, other, call], [dict(one, reasoning_content="plan"), dict(msgs[2], reasoning_content="check")]),
            ([first, other, call], [dict(one, reasoning_content="check"), msgs[2]]),
            ([first, other], [dict(one, reasoning_content="check")]),
        ):
            self.assertEqual(front._responses_input_to_messages(items), expected)

    def test_responses_replay_thinking(self):
        msg, eom, start, eot = [SPECIAL[f"<|{x}|>"] for x in ("message", "eom", "start", "eot")]
        think = [*b" to=self", msg, *b"check units", eom, start, *b"assistant"]
        user = {"role": "user", "content": "How far?"}
        follow = {"role": "user", "content": "Explain"}
        for stream in (False, True):
            self.TOKENS = think + [*b" to=user", msg, *b"Two.", eot]
            code, raw = self.request("POST", "/v1/responses", dict(input=[user], stream=stream))
            self.assertEqual(code, 200)
            reply = self.sse_events(raw)[-1][1]["response"] if stream else json.loads(raw)
            self.TOKENS = chat_tokens("OK")
            for request in (dict(previous_response_id=reply["id"], input=[follow]),
                            dict(input=[user, *reply["output"], follow])):
                with self.subTest(stream=stream, saved="previous_response_id" in request):
                    code, _ = self.request("POST", "/v1/responses", request)
                    self.assertEqual(code, 200)
                    self.assertEqual(RecordingByteTokenizer.last_messages, [
                        user, {"role": "assistant", "content": "Two.", "reasoning_content": "check units"}, follow])

    def test_streaming_responses_and_text_format_forwarding(self):
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        self.TOKENS = chat_tokens('{"answer":42}')
        st, raw = self.request(
            "POST",
            "/v1/responses",
            {
                "input": "Give 42 as JSON",
                "stream": True,
                "text": {"format": {"type": "json_schema", "name": "ans", "schema": schema, "strict": True}},
            },
        )
        self.assertEqual(st, 200)
        # Verify text.format was normalized and forwarded as response_format to muse_server!
        self.assertEqual(
            self.payload["response_format"],
            {"type": "json_schema", "json_schema": {"name": "ans", "schema": schema, "strict": True}},
        )
        evs = self.sse_events(raw)
        ev_types = [t for t, _ in evs]
        self.assertIn("response.created", ev_types)
        self.assertIn("response.output_text.delta", ev_types)
        self.assertIn("response.completed", ev_types)

        deltas = "".join(data["delta"] for t, data in evs if t == "response.output_text.delta")
        self.assertEqual(deltas, '{"answer":42}')
        completed = [data["response"] for t, data in evs if t == "response.completed"][-1]
        self.assertEqual(completed["output_text"], '{"answer":42}')

        # Streamed response was stored and is retrievable via GET
        st_g, raw_g = self.request("GET", f"/v1/responses/{completed['id']}")
        self.assertEqual(st_g, 200)
        self.assertEqual(json.loads(raw_g)["output_text"], '{"answer":42}')

        # Also check /v1/chat/completions forwards response_format to muse_server!
        st_c, _ = self.request(
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_object"},
            },
        )
        self.assertEqual(st_c, 200)
        self.assertEqual(self.payload["response_format"], {"type": "json_object"})

    def test_tool_numbers_survive_the_call_and_next_turn(self):
        values = {"time_ns": "1700000000123456789", "count": "3", "step": "0.25", "scale": "1e-3"}
        expected = {key: json.loads(value) for key, value in values.items()}
        params = {"type": "object", "properties": {key: {"type": "number"} for key in values}}
        self.check_tool_arguments(values, params, expected)

    def test_referenced_tool_arguments(self):
        params = {"$ref": "#/$defs/Lookup", "$defs": {
            "Lookup": {"type": "object", "properties": {
                "code": {"$ref": "#/$defs/Id"}, "label": {"type": "string"}, "count": {"type": "integer"}}},
            "Id": {"type": "string"}}}
        values = {"code": "12345678901234567890", "label": "true", "count": "3"}
        # The types next to a reference count, too.
        params["$defs"]["Lookup"]["properties"]["area"] = {
            "$ref": "#/$defs/Area", "anyOf": [{"type": "string"}, {"type": "null"}]}
        params["$defs"]["Area"] = {"description": "no type here"}
        values["area"] = "123"
        self.check_tool_arguments(values, params, dict(values, count=3))

    def test_optional_referenced_tool_arguments(self):
        code, null = {"$ref": "#/$defs/Code"}, {"type": "null"}
        params = {"type": "object", "$defs": {
            "Code": {"type": "string", "enum": ["123", "true"]},
            "Place": {"type": "object", "properties": {"zip": {"type": "string"}}},
            "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}, code]}},
            "properties": {
                "code": {"anyOf": [code, null]}, "label": {"oneOf": [null, code]}, "none": {"anyOf": [code, null]},
                "place": {"anyOf": [{"$ref": "#/$defs/Place"}, null]}, "loop": {"anyOf": [{"$ref": "#/$defs/Loop"}, null]},
                "missing": {"anyOf": [{"$ref": "#/$defs/Missing"}, null]},
                "typed": {"anyOf": [{"type": "null", "$ref": "#/$defs/Code"}, {"type": "string", "$ref": "#/$defs/Code"}]},
                "count": {"type": "integer"}}}
        values = {"code": "123", "label": "true", "none": "null", "place": '{"zip": "123"}',
                  "loop": "123", "missing": "5", "typed": "123", "count": "7"}
        self.check_tool_arguments(values, params, dict(values, none=None, place={"zip": "123"}, missing=5, count=7))

    def test_optional_integer_tool_arguments(self):
        count, null = {"$ref": "#/$defs/Count"}, {"type": "null"}
        params = {"type": "object", "$defs": {"Count": {"type": "integer"}}, "properties": {
            "units": {"anyOf": [count, null]}, "size": {"oneOf": [null, count]},
            "boxes": {"anyOf": [count, null]}, "spares": {"anyOf": [count, null]},
            "code": {"type": "string"}, "fraction": {"type": "integer"}}}
        values = {"units": "3.0", "size": "1e3", "boxes": "7", "spares": "null",
                  "code": "3.0", "fraction": "1.5"}
        self.check_tool_arguments(values, params, dict(values, units=3, size=1000, boxes=7, spares=None))

    def test_literal_tool_argument_choices(self):
        codes = {"enum": ["123", "456", None]}
        params = {"type": "object", "properties": {
            "region": codes, "backup": codes,
            "label": {"oneOf": [{"const": "true"}, {"const": "false"}, {"const": None}]},
            "version": {"const": "3"}, "limit": {"enum": ["auto", 10]},
            "word": {"enum": ["null", None], "anyOf": [{"type": "string"}]},
            "spare": {"enum": ["1", None], "anyOf": [{"type": "string"}, {"type": "null"}]}}}
        values = {"region": "123", "backup": "null", "label": "true", "version": "3", "limit": "10",
                  "word": "null", "spare": "null"}
        self.check_tool_arguments(values, params, dict(values, backup=None, spare=None, limit=10))

    def test_described_tool_references(self):
        # A description on an enum field can wrap its reference in allOf.
        code = {"description": "Region code", "allOf": [{"$ref": "#/definitions/Code"}]}
        optional = {"anyOf": [code, {"type": "null"}]}
        params = {"type": "object", "definitions": {"Code": {"type": "string", "enum": ["123", "true"]}},
                  "properties": {"region": code, "backup": optional, "empty": optional,
                                 "missing": {"allOf": [{"$ref": "#/definitions/Missing"}]},
                                 "multiple": {"allOf": [*code["allOf"], {}]}}}
        values = {"region": "123", "backup": "true", "empty": "null", "missing": "7", "multiple": "8"}
        self.check_tool_arguments(values, params, dict(values, empty=None, missing=7, multiple=8))

    def test_shared_tool_argument_choices(self):
        def ref(name):
            return {"$ref": "#/$defs/" + name}

        null = {"type": "null"}
        params = {"type": "object", "$defs": {
            "Code": {"enum": ["123", "true"]}, "Tag": {"enum": ["on", "off"]},
            "All": {"anyOf": [ref("Code"), ref("Tag"), {"enum": ["old"]}]},
            "Current": {"oneOf": [ref("Code"), ref("Tag")]},
            "A": {"anyOf": [ref("B"), ref("Code")]}, "B": {"anyOf": [ref("A")]}},
            "properties": {
                "code": {"anyOf": [ref("All"), ref("Current"), null]},
                "other": {"anyOf": [ref("Current"), ref("All"), null]},
                "loop": {"anyOf": [ref("A"), null]},
                "free": {"anyOf": [ref("Code"), {}]}}}
        values = {"code": "123", "other": "123", "loop": "true", "free": "7"}
        self.check_tool_arguments(values, params, dict(values, free=7))

    def check_tool_arguments(self, values, params, expected):
        tool = {"type": "function", "name": "lookup", "parameters": params}
        fields = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>' for k, v in values.items())
        call = f'<atem:function_calls><atem:invoke name="lookup">{fields}</atem:invoke></atem:function_calls>'

        for stream in (False, True):
            with self.subTest(stream=stream):
                self.TOKENS = [*b" to=lookup", SPECIAL["<|message|>"], *call.encode(), SPECIAL["<|eot|>"]]
                status, raw = self.request("POST", "/v1/responses", {"input": "Find the sample", "tools": [tool], "stream": stream})
                self.assertEqual(status, 200)
                if stream:
                    events = self.sse_events(raw)
                    args = "".join(d["delta"] for t, d in events if t == "response.function_call_arguments.delta")
                    self.assertEqual(json.loads(args), expected)
                    response = events[-1][1]["response"]
                else:
                    response = json.loads(raw)
                item = response["output"][0]
                self.assertEqual(json.loads(item["arguments"]), expected)

                self.TOKENS = chat_tokens("Found it")
                result = {"type": "function_call_output", "call_id": item["call_id"], "output": "found"}
                status, _ = self.request("POST", "/v1/responses", {
                    "previous_response_id": response["id"], "input": [result], "tools": [tool]})
                self.assertEqual(status, 200)
                saved = RecordingByteTokenizer.last_messages[-2]["tool_calls"][0]
                self.assertEqual(saved["function"]["arguments"], expected)

    def test_reasoning_token_usage(self):
        msg, eom, start, eot = [SPECIAL[f"<|{x}|>"] for x in ("message", "eom", "start", "eot")]
        # This tokenizer emits two IDs for a single character.
        thought = "é?".encode()
        think = [*b" to=self", msg, *thought]
        answer = [eom, start, *b"assistant to=user", msg, *b"Done", eot]
        partial = '{"city":"Par'
        call = [eom, start, *b"assistant to=weather", msg, *partial.encode()]
        tool = {"type": "function", "name": "weather", "parameters": {"type": "object"}}
        for tail, text, status in (([], "", "incomplete"), (answer[:-3], "Do", "incomplete"),
                                   (call, partial, "incomplete"), (answer, "Done", "completed")):
            self.TOKENS = think + tail
            for stream in (False, True):
                with self.subTest(stream=stream, text=text):
                    body = dict(input="Check", stream=stream, max_output_tokens=len(self.TOKENS))
                    if tail == call:
                        body["tools"] = [tool]
                    code, raw = self.request("POST", "/v1/responses", body)
                    self.assertEqual(code, 200)
                    events = self.sse_events(raw) if stream else []
                    result = events[-1][1]["response"] if stream else json.loads(raw)
                    self.assertEqual(result["status"], status)
                    self.assertEqual(result["output_text"], text)
                    items = result["output"]
                    if stream:
                        added = [(d["output_index"], d["item"]["id"]) for t, d in events if t == "response.output_item.added"]
                        self.assertEqual(added, [(i, item["id"]) for i, item in enumerate(items)])
                        self.assertEqual([d["item"] for t, d in events if t == "response.output_item.done"], items)
                    self.assertEqual([i["type"] for i in items], ["reasoning", "message"] if text else ["reasoning"])
                    self.assertEqual(items[0]["summary"][0]["text"], thought.decode())
                    usage = result["usage"]
                    self.assertEqual(usage["output_tokens"], len(self.TOKENS))
                    self.assertEqual(usage["output_tokens_details"]["reasoning_tokens"], len(thought))
                    code, saved = self.request("GET", "/v1/responses/" + result["id"])
                    self.assertEqual(code, 200)
                    self.assertEqual(json.loads(saved), result)

    def test_streaming_responses_sends_tool_calls_as_items(self):
        def segment(to, body):
            return [*f" to={to}".encode(), SPECIAL["<|message|>"], *body.encode(), SPECIAL["<|eom|>"], SPECIAL["<|start|>"], *b"assistant"]

        def call(city):
            return (
                '<atem:function_calls><atem:invoke name="weather"><atem:parameter name="city">'
                + city
                + "</atem:parameter></atem:invoke></atem:function_calls>"
            )

        tool = {"type": "function", "name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
        think, say = segment("self", "hm"), segment("user", "Let me look.")
        calls_only = segment("weather", call("Paris") + call("Rome"))
        for before, types, reasoning_tokens in (
            ([], [], 0), (think, ["reasoning"], 2), (say, ["message"], 0),
            (think + say, ["reasoning", "message"], 2), (say + think, ["message", "reasoning"], 2),
            (think + say + think, ["reasoning", "message"], 4),
        ):
            self.TOKENS = before + calls_only
            self.TOKENS.append(SPECIAL["<|eot|>"])
            st, raw = self.request("POST", "/v1/responses", {"input": "Weather?", "stream": True, "tools": [tool]})
            self.assertEqual(st, 200)
            evs = self.sse_events(raw)
            items = [d for t, d in evs if t == "response.output_item.done"]
            self.assertEqual([d["item"]["type"] for d in sorted(items, key=lambda d: d["output_index"])], types + ["function_call"] * 2)
            calls = [d["item"] for d in items if d["item"]["type"] == "function_call"]
            self.assertEqual([(c["name"], json.loads(c["arguments"])) for c in calls], [("weather", {"city": "Paris"}), ("weather", {"city": "Rome"})])
            for c in calls:
                self.assertEqual("".join(d["delta"] for t, d in evs if t == "response.function_call_arguments.delta" and d["item_id"] == c["id"]), c["arguments"])
            completed = [d["response"] for t, d in evs if t == "response.completed"][-1]
            self.assertEqual([i for i in completed["output"] if i["type"] == "function_call"], calls)
            self.assertEqual(completed["usage"]["output_tokens_details"]["reasoning_tokens"], reasoning_tokens)
            # Every event names the place its item has in the finished response
            places = {i["id"]: n for n, i in enumerate(completed["output"])}
            seen = {(d.get("item_id") or d["item"]["id"], d["output_index"]) for _, d in evs if "output_index" in d}
            self.assertEqual(seen, set(places.items()))


class TestContextError(AgentApiTestCase):
    def test_context_error(self):
        path = "/v1/responses"
        self.TOKENS = chat_tokens("first")
        first = json.loads(self.request("POST", path, {"input": "Hello"})[1])
        follow = dict(input="x", previous_response_id=first["id"])
        self.request("POST", path, follow)
        overhead = len(self.payload["prompt_tokens"]) - 1

        def tokens(payload, check_reader=None):
            n = len(payload["prompt_tokens"])
            if n + 2 > 4096:
                yield "error", f"Prompt has {n} tokens, the maximum context length is 4096 (--max-ctx)"
            else:
                yield "token", SPECIAL["<|message|>"]
                yield "stats", {"context_full": True, "completion_tokens": 1}

        self.front.muse_state.backend.stream_tokens = tokens
        for n in (4094, 4095, 4096, 4097):
            for stream in (False, True):
                with self.subTest(tokens=n, stream=stream):
                    body = dict(follow, input="x" * (n - overhead), stream=stream)
                    code, raw = self.request("POST", path, body)
                    obj = self.sse_events(raw)[-1][1] if stream else json.loads(raw)
                    if n == 4094:
                        self.assertEqual(code, 200)
                        self.assertEqual((obj["response"] if stream else obj)["status"], "incomplete")
                    else:
                        self.assertEqual(code, 200 if stream else 400)
                        if stream:
                            self.assertEqual(obj["type"], "error")
                        self.assertEqual(obj["error"]["type"], "invalid_request_error")
                        self.assertEqual(obj["error"]["code"], "context_length_exceeded")
                        self.assertIn(f"Prompt has {n} tokens", obj["error"]["message"])
        self.assertEqual(json.loads(self.request("GET", path + "/" + first["id"])[1]), first)


class TestLastToken(AgentApiTestCase):
    def test_text_completions_read_past_end_markers(self):
        for end in (SPECIAL["<|eot|>"], SPECIAL["<|end_of_text|>"]):
            for ignore, tokens, text, reason in (
                (False, [*b"ok", end], "ok", "stop"),
                (True, [*b"ok", end, *b"ay"], "okay", "length"),
                (True, [*b"ok", end], "ok", "length"),
            ):
                self.TOKENS = tokens
                for limit in (len(tokens), 100):
                    self.STATS = dict(completion_tokens=len(tokens), cached_tokens=1, context_full=limit > len(tokens))
                    for stream in (False, True):
                        with self.subTest(end=end, ignore=ignore, limit=limit, stream=stream, text=text):
                            body = dict(prompt="hi", stream=stream, max_tokens=limit, ignore_eos=ignore)
                            code, raw = self.request("POST", "/v1/completions", body)
                            self.assertEqual(code, 200)
                            frames = [v for _, v in self.sse_events(raw)] if stream else [json.loads(raw)]
                            choices = [v["choices"][0] for v in frames]
                            self.assertEqual("".join(c["text"] for c in choices), text)
                            self.assertEqual(choices[-1]["finish_reason"], reason)
                            if not stream:
                                usage = frames[0]["usage"]
                                self.assertEqual(usage["completion_tokens"], len(tokens))
                                self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 1)

    def test_end_token_at_limit(self):
        messages = [{"role": "user", "content": "Say hello"}]
        reply = [*b" to=self", SPECIAL["<|message|>"], *b"think", SPECIAL["<|eom|>"],
                 SPECIAL["<|start|>"], *b"assistant to=user", SPECIAL["<|message|>"], *b"hello"]
        routes = (
            ("chat/completions", {"messages": messages}, "max_completion_tokens", "stop", "length"),
            ("responses", {"input": "Say hello"}, "max_output_tokens", "completed", "incomplete"),
            ("messages", {"messages": messages}, "max_tokens", "end_turn", "max_tokens"),
        )
        for route, body, limit, normal, cut in routes:
            for end, ignore in (("<|eot|>", False), ("<|end_of_text|>", False), (None, False), ("<|eot|>", True)):
                self.TOKENS = reply + ([SPECIAL[end]] if end else [])
                for stream in (False, True):
                    with self.subTest(route=route, end=end, stream=stream, ignore=ignore):
                        request = {**body, limit: len(self.TOKENS), "stream": stream}
                        if ignore:
                            request["ignore_eos"] = True
                        status, raw = self.request("POST", "/v1/" + route, request)
                        self.assertEqual(status, 200)
                        self.assertEqual(self.payload["max_tokens"], len(self.TOKENS))
                        events = self.sse_events(raw) if stream else []
                        obj = events[-1][1] if stream else json.loads(raw)
                        if route == "chat/completions":
                            reason = obj["choices"][0]["finish_reason"]
                        elif route == "responses":
                            reason = (obj["response"] if stream else obj)["status"]
                            if stream:
                                self.assertEqual(obj["type"], "response." + reason)
                        else:
                            delta = next(d["delta"] for t, d in events if t == "message_delta") if stream else obj
                            reason = delta["stop_reason"]
                        self.assertEqual(reason, normal if end and not ignore else cut)

    def test_response_message_at_limit(self):
        path = "/v1/responses"
        reply = chat_tokens("answer")

        def tokens(payload, check_reader=None):
            sent = reply[:min(room - 1, payload["max_tokens"])]
            yield from (("token", t) for t in sent)
            yield "stats", {"completion_tokens": len(sent), "context_full": len(sent) == room - 1}

        self.front.muse_state.backend.stream_tokens = tokens
        # Room includes the one position the engine leaves free.
        for room, limit, text, status in ((5, 512, "ans", "incomplete"), (20, 4, "ans", "incomplete"),
                                          (9, 512, "answer", "completed"), (20, 512, "answer", "completed")):
            for stream in (False, True):
                with self.subTest(room=room, limit=limit, stream=stream):
                    body = dict(input="Reply", max_output_tokens=limit, stream=stream)
                    code, raw = self.request("POST", path, body)
                    self.assertEqual(code, 200)
                    events = self.sse_events(raw) if stream else []
                    obj = events[-1][1]["response"] if stream else json.loads(raw)
                    self.assertEqual(obj["status"], status)
                    self.assertEqual(obj["incomplete_details"], {"reason": "max_output_tokens"}
                                     if status == "incomplete" else None)
                    self.assertEqual(obj["output_text"], text)
                    self.assertEqual(obj["output"][0]["status"], status)
                    if stream:
                        self.assertEqual(events[-1][0], "response." + status)
                        self.assertEqual([v["item"] for k, v in events if k == "response.output_item.done"],
                                         obj["output"])
                    self.assertEqual(json.loads(self.request("GET", path + "/" + obj["id"])[1]), obj)


class TestDefaultReasoningEffort(AgentApiTestCase):
    def test_server_default_applies_to_every_api(self):
        self.TOKENS = chat_tokens("ok")
        self.front.muse_state.default_effort = "high"
        msgs = [{"role": "user", "content": "hi"}]
        for path, body, want in (
            ("/v1/chat/completions", {"messages": msgs}, "high"),
            ("/v1/responses", {"input": "hi"}, "high"),
            ("/v1/messages", {"messages": msgs}, "high"),
            ("/v1/messages", {"messages": msgs, "reasoning_effort": "low"}, "low"),
            ("/v1/messages", {"messages": msgs, "thinking": {"type": "disabled"}}, "low"),
        ):
            with self.subTest(path=path, body=body):
                self.assertEqual(self.request("POST", path, body)[0], 200)
                self.assertEqual(RecordingByteTokenizer.last_kwargs["reasoning_effort"], want)


class TestStopsAcrossChannels(AgentApiTestCase):
    def test_stop_split_by_thinking(self):
        msg, eom, start, eot = [SPECIAL[f"<|{x}|>"] for x in ("message", "eom", "start", "eot")]
        messages = [{"role": "user", "content": "Give a short answer"}]
        for tail, expected, hit in [("OP after", "Before ", "STOP"), ("AR", "Before STAR", None),
                                    ("", "Before ST", None)]:
            self.TOKENS = [*b" to=commentary", msg, *b"Before ST", eom, start,
                           *b"assistant to=self", msg, *b"wait", eom, start,
                           *b"assistant to=user", msg, *tail.encode(), eot]
            for route, key in [("chat/completions", "stop"), ("messages", "stop_sequences")]:
                for stream in (False, True):
                    with self.subTest(route=route, tail=tail, stream=stream):
                        body = {"messages": messages, key: ["DONE", "STOP"], "stream": stream}
                        code, raw = self.request("POST", "/v1/" + route, body)
                        self.assertEqual(code, 200, raw)
                        if route == "messages":
                            if stream:
                                events = self.sse_events(raw)
                                parts = [d["delta"] for t, d in events if t == "content_block_delta"]
                                end = next(d["delta"] for t, d in events if t == "message_delta")
                            else:
                                end = json.loads(raw)
                                parts = end["content"]
                            self.assertEqual(end["stop_sequence"], hit)
                            self.assertEqual(end["stop_reason"], "stop_sequence" if hit else "end_turn")
                            text, thinking = "text", "thinking"
                        else:
                            parts = ([d["choices"][0]["delta"] for _, d in self.sse_events(raw)]
                                     if stream else [json.loads(raw)["choices"][0]["message"]])
                            text, thinking = "content", "reasoning_content"
                        self.assertEqual("".join(p.get(text, "") for p in parts), expected)
                        self.assertEqual("".join(p.get(thinking, "") for p in parts), "wait")
                        if stream:
                            before = expected if hit else "Before ST"
                            self.assertEqual("".join(p.get(text, "") + p.get(thinking, "") for p in parts),
                                             before + "wait" + ("" if hit else tail))


class TestMessagesToolResults(AgentApiTestCase):
    def test_null_tool_result(self):
        self.TOKENS = chat_tokens("Done")
        calls = [{"type": "tool_use", "id": key, "name": "lookup", "input": {}} for key in ("a", "b")]
        results = [{"type": "tool_result", "tool_use_id": "a"},
                   {"type": "tool_result", "tool_use_id": "b", "content": "None"}]
        body = {"max_tokens": 32, "tools": [{"name": "lookup", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Check both."},
                             {"role": "assistant", "content": calls},
                             {"role": "user", "content": results}]}
        self.assertEqual(self.request("POST", "/v1/messages", body)[0], 200)
        omitted = self.payload["prompt_tokens"]
        results[0]["content"] = None
        self.assertEqual(self.request("POST", "/v1/messages", body)[0], 200)
        self.assertEqual(RecordingByteTokenizer.last_messages[-2:], [
            {"role": "tool", "tool_call_id": "a", "content": ""},
            {"role": "tool", "tool_call_id": "b", "content": "None"},
        ])
        self.assertEqual(self.payload["prompt_tokens"], omitted)


class TestExactAnthropicStopSequence(AgentApiTestCase):
    def test_non_streaming_exact_stop_sequence(self):
        self.TOKENS = chat_tokens("Answer: 42STOP_B trailing")
        st, raw = self.request(
            "POST",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64,
                "stop_sequences": ["STOP_A", "STOP_B", "\n\nUser:"],
            },
        )
        self.assertEqual(st, 200)
        obj = json.loads(raw)
        self.assertEqual(obj["content"], [{"type": "text", "text": "Answer: 42"}])
        self.assertEqual(obj["stop_reason"], "stop_sequence")
        self.assertEqual(obj["stop_sequence"], "STOP_B")

        # Without hitting a stop sequence -> end_turn and stop_sequence is None
        self.TOKENS = chat_tokens("Normal reply")
        st2, raw2 = self.request(
            "POST",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64,
                "stop_sequences": ["STOP_A"],
            },
        )
        self.assertEqual(st2, 200)
        obj2 = json.loads(raw2)
        self.assertEqual(obj2["stop_reason"], "end_turn")
        self.assertIsNone(obj2["stop_sequence"])

    def test_streaming_exact_stop_sequence(self):
        self.TOKENS = chat_tokens("Part 1\n\nUser: should not appear")
        st, raw = self.request(
            "POST",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64,
                "stream": True,
                "stop_sequences": ["DONE", "\n\nUser:"],
            },
        )
        self.assertEqual(st, 200)
        evs = self.sse_events(raw)
        text = "".join(d["delta"]["text"] for t, d in evs if t == "content_block_delta" and d["delta"]["type"] == "text_delta")
        self.assertEqual(text, "Part 1")
        msg_deltas = [d for t, d in evs if t == "message_delta"]
        self.assertEqual(len(msg_deltas), 1)
        self.assertEqual(msg_deltas[0]["delta"]["stop_reason"], "stop_sequence")
        self.assertEqual(msg_deltas[0]["delta"]["stop_sequence"], "\n\nUser:")

        # Normal streaming completion -> stop_sequence is None
        self.TOKENS = chat_tokens("All good")
        st2, raw2 = self.request(
            "POST",
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64,
                "stream": True,
                "stop_sequences": ["\n\nUser:"],
            },
        )
        self.assertEqual(st2, 200)
        evs2 = self.sse_events(raw2)
        md2 = [d for t, d in evs2 if t == "message_delta"][-1]
        self.assertEqual(md2["delta"]["stop_reason"], "end_turn")
        self.assertIsNone(md2["delta"]["stop_sequence"])


class TestReplyOrder(AgentApiTestCase):
    def test_whole_replies_keep_stream_order(self):
        msg, eom, start, eot = [SPECIAL[f"<|{x}|>"] for x in ("message", "eom", "start", "eot")]
        before = [*b" to=commentary", msg, *b"Checking. ", eom, start, *b"assistant"]
        think = [*b" to=self", msg, *b"count", eom, start, *b"assistant"]
        answer = [*b" to=user", msg, *b"Two.", eot]
        for prefix in (before, []):
            self.TOKENS = prefix + think + answer
            for stream in (False, True):
                with self.subTest(route="responses", prefix=bool(prefix), stream=stream):
                    code, raw = self.request("POST", "/v1/responses", dict(input="How many?", stream=stream))
                    self.assertEqual(code, 200, raw)
                    result = self.sse_events(raw)[-1][1]["response"] if stream else json.loads(raw)
                    expected = ["message", "reasoning"] if prefix else ["reasoning", "message"]
                    self.assertEqual([item["type"] for item in result["output"]], expected)
                    self.assertEqual(result["output_text"], "Checking. Two." if prefix else "Two.")
                    code, stored = self.request("GET", "/v1/responses/" + result["id"])
                    self.assertEqual(code, 200)
                    self.assertEqual(json.loads(stored)["output"], result["output"])

                with self.subTest(route="messages", prefix=bool(prefix), stream=stream):
                    body = dict(messages=[{"role": "user", "content": "How many?"}], stream=stream)
                    code, raw = self.request("POST", "/v1/messages", body)
                    self.assertEqual(code, 200, raw)
                    if stream:
                        blocks = []
                        for event, data in self.sse_events(raw):
                            if event == "content_block_start":
                                blocks.append(data["content_block"])
                            elif event == "content_block_delta":
                                block = blocks[data["index"]]
                                block[block["type"]] += data["delta"][block["type"]]
                    else:
                        blocks = json.loads(raw)["content"]
                    expected = [("text", "Checking. ")] if prefix else []
                    expected += [("thinking", "count"), ("text", "Two.")]
                    self.assertEqual([(b["type"], b[b["type"]]) for b in blocks], expected)

    def test_stop_leaves_one_thinking_block(self):
        msg, eom, start, eot = [SPECIAL[f"<|{x}|>"] for x in ("message", "eom", "start", "eot")]
        self.TOKENS = [*b" to=commentary", msg, *b"Before ST", eom, start,
                       *b"assistant to=self", msg, *b"one", eom, start,
                       *b"assistant to=user", msg, *b"O", eom, start,
                       *b"assistant to=self", msg, *b" two", eom, start,
                       *b"assistant to=user", msg, *b"P after", eot]
        body = dict(messages=[{"role": "user", "content": "Answer briefly"}], stop_sequences=["STOP"])
        code, raw = self.request("POST", "/v1/messages", body)
        self.assertEqual(code, 200, raw)
        reply = json.loads(raw)
        self.assertEqual(reply["stop_sequence"], "STOP")
        self.assertEqual(reply["content"], [{"type": "text", "text": "Before "},
                                            {"type": "thinking", "thinking": "one two"}])


class TestSmoothSsePacer(AgentApiTestCase):
    def test_deterministic_pacer_logic(self):
        now_ns = [1_000_000_000]
        sleeps = []
        active = [0]

        def fake_clock():
            return now_ns[0]

        def fake_sleep(sec: float):
            sleeps.append(sec)
            now_ns[0] += int(round(sec * 1_000_000_000))

        # 1. active_prefills == 0 -> ZERO overhead across 50 tokens!
        p0 = front.SmoothSsePacer(4.0, lambda: active[0], fake_clock, fake_sleep)
        for _ in range(50):
            p0.pace_before_emit()
        self.assertEqual(sleeps, [])
        self.assertEqual(p0.paced_waits, 0)

        # 2. pace_ms == 0 -> disabled even when active_prefills > 0!
        active[0] = 2
        p_off = front.SmoothSsePacer(0.0, lambda: active[0], fake_clock, fake_sleep)
        for _ in range(20):
            p_off.pace_before_emit()
        self.assertEqual(sleeps, [])

        # 3. active_prefills > 0 & pace_ms == 4 -> Token 0 immediate, burst tokens paced at 4 ms!
        p = front.SmoothSsePacer(4.0, lambda: active[0], fake_clock, fake_sleep)
        p.pace_before_emit()  # Token 0: zero delay!
        self.assertEqual(sleeps, [])
        for _ in range(4):
            now_ns[0] += 100_000  # 0.1 ms burst arrival
            p.pace_before_emit()
        self.assertEqual(len(sleeps), 4)
        for s in sleeps:
            self.assertAlmostEqual(s, 0.0039, places=4)
        self.assertEqual(p.paced_waits, 4)

        # 4. Once active_prefills drops to 0 -> immediate zero-overhead pass-through again!
        active[0] = 0
        sleeps.clear()
        for _ in range(10):
            p.pace_before_emit()
        p.flush()
        self.assertEqual(sleeps, [])

    def test_http_end_to_end_pacer_and_active_prefills(self):
        self.TOKENS = chat_tokens("abcdef")  # 6 byte tokens -> 6 SSE deltas

        # Solo request: active_prefills drops to 0 on Token 0 -> fast, no pacing delay!
        self.front.muse_state.sse_pace_ms = 12.0
        t0 = time.monotonic()
        st1, raw1 = self.request(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        dt_solo = time.monotonic() - t0
        self.assertEqual(st1, 200)
        self.assertEqual(self.front.muse_state.backend.active_prefills, 0)
        self.assertIn('"content":"a"', raw1)

        # Simulate a concurrent request waiting in prefill (active_prefills == 1)
        self.front.muse_state.backend._inc_prefill()
        try:
            t1 = time.monotonic()
            st2, raw2 = self.request(
                "POST",
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            dt_paced = time.monotonic() - t1
        finally:
            self.front.muse_state.backend._dec_prefill()

        self.assertEqual(st2, 200)
        self.assertIn('"content":"f"', raw2)
        self.assertEqual(self.front.muse_state.backend.active_prefills, 0)
        # 6 tokens => Token 0 immediate + 5 intervals * 12 ms >= ~50 ms; solo should be much faster!
        self.assertGreaterEqual(dt_paced, 0.045)
        self.assertLess(dt_solo, dt_paced)


if __name__ == "__main__":
    unittest.main()
