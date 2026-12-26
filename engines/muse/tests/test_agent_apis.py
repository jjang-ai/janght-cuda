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
                self.send_response(200)
                self.end_headers()
                try:
                    for t in case.TOKENS:
                        self.wfile.write(b'data: {"t":%d}\n\n' % t)
                    if case.FINISH:
                        self.wfile.write(b'data: {"done":true}\n\ndata: [DONE]\n\n')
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


class TestStatefulResponsesApi(AgentApiTestCase):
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
        for before, types in (([], []), (think, ["reasoning"]), (say, ["message"]), (think + say, ["reasoning", "message"]),
                              (say + think, ["message", "reasoning"]), (think + say + think, ["reasoning", "message"])):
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
            # Every event names the place its item has in the finished response
            places = {i["id"]: n for n, i in enumerate(completed["output"])}
            seen = {(d.get("item_id") or d["item"]["id"], d["output_index"]) for _, d in evs if "output_index" in d}
            self.assertEqual(seen, set(places.items()))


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
