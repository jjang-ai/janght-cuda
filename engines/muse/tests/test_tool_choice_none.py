"""An explicit tool choice must hold even if the model emits another call."""
import json
import unittest

from test_agent_apis import AgentApiTestCase, RecordingByteTokenizer, SPECIAL, front


class TestToolChoice(AgentApiTestCase):
    def test_json_tool_choice_reaches_token_server(self):
        fmt = {"type": "json_object"}
        fn = {"name": "lookup", "parameters": {"type": "object"}}
        chat = dict(messages=[{"role": "user", "content": "Look it up"}], response_format=fmt,
                    tools=[{"type": "function", "function": fn}])
        responses = dict(input="Look it up", text={"format": fmt}, tools=[{"type": "function", **fn}])
        self.TOKENS = [SPECIAL["<|message|>"], *b'{"v":1}', SPECIAL["<|eot|>"]]
        for route, request in [("chat/completions", chat), ("responses", responses)]:
            for stream in (False, True):
                for mode in ("none", "auto"):
                    with self.subTest(route=route, stream=stream, mode=mode):
                        status, raw = self.request("POST", "/v1/" + route,
                                                   dict(request, tool_choice=mode, stream=stream))
                        self.assertEqual(status, 200, raw)
                        self.assertEqual(self.payload.get("allow_tool_calls", False), mode == "auto")

    @staticmethod
    def names(raw, stream):
        found = set()

        def collect(obj):
            if "name" in obj:
                found.add(obj["name"])
            return obj

        lines = [line[6:] for line in raw.splitlines() if line.startswith("data: ")] if stream else [raw]
        for line in lines:
            if line != "[DONE]":
                json.loads(line, object_hook=collect)
        return found

    def test_no_tools_keeps_examples_as_text(self):
        messages = [{"role": "user", "content": "Show me a lookup example."}]
        example = ('Example: <atem:function_calls><atem:invoke name="lookup">'
                   '<atem:parameter name="x">42</atem:parameter></atem:invoke>'
                   '</atem:function_calls> is a call.')
        for recipient, text in (("user", example), ("lookup", '{"x":42}')):
            self.TOKENS = [*f" to={recipient}".encode(), SPECIAL["<|message|>"], *text.encode(), SPECIAL["<|eot|>"]]
            for route in ("chat/completions", "responses", "messages"):
                body = dict(input=messages) if route == "responses" else dict(messages=messages)
                for stream in (False, True):
                    for tools in ({}, {"tools": []}, {"tools": None}):
                        with self.subTest(route=route, stream=stream, tools=tools, recipient=recipient):
                            status, raw = self.request("POST", "/v1/" + route, dict(body, stream=stream, **tools))
                            self.assertEqual(status, 200, raw)
                            self.assertEqual(self.names(raw, stream), set())
                            events = self.sse_events(raw) if stream else []
                            reply = events[-1][1] if stream else json.loads(raw)
                            if route == "chat/completions":
                                choice = reply["choices"][0]
                                self.assertEqual(choice["finish_reason"], "stop")
                                got = ("".join(e["choices"][0]["delta"].get("content", "") for _, e in events)
                                       if stream else choice["message"]["content"])
                            elif route == "responses":
                                response = reply["response"] if stream else reply
                                self.assertEqual(response["status"], "completed")
                                self.assertEqual([i["type"] for i in response["output"]], ["message"])
                                got = response["output"][0]["content"][0]["text"]
                                if stream:
                                    self.assertEqual("".join(e["delta"] for t, e in events
                                                             if t == "response.output_text.delta"), text)
                            elif stream:
                                self.assertEqual(events[-2][1]["delta"]["stop_reason"], "end_turn")
                                got = "".join(e["delta"]["text"] for t, e in events if t == "content_block_delta")
                            else:
                                self.assertEqual(reply["stop_reason"], "end_turn")
                                got = reply["content"][0]["text"]
                            self.assertEqual(got, text)

    def test_allowed_tools(self):
        hosted = {"type": "web_search"}
        messages = [{"role": "user", "content": "Read the note"}]
        calls = (b'<atem:function_calls><atem:invoke name="list"></atem:invoke>'
                 b'<atem:invoke name="read"><atem:parameter name="key">note</atem:parameter></atem:invoke>'
                 b'<atem:invoke name="ping"></atem:invoke></atem:function_calls>')
        for route in ("chat/completions", "responses"):
            chat = route == "chat/completions"

            def function(name, **kw):
                fn = dict(name=name, **kw)
                return dict(type="function", function=fn) if chat else dict(type="function", **fn)

            def choice(names, mode="auto"):
                subset = dict(mode=mode, tools=[function(n) for n in names] + [hosted])
                return dict(type="allowed_tools", **({"allowed_tools": subset} if chat else subset))

            body = dict(messages=messages) if chat else dict(input=messages)
            body["tools"] = [function("list"), function("read", parameters={"type": "object"}), function("ping"), hosted]
            cases = [(choice(["ping", "read"]), {"read", "ping"}), (choice(["read"], "required"), {"read"}),
                     (choice(["missing"], "required"), set()), (choice([]), set()),
                     ({"type": "future"}, {"list", "read", "ping"})]
            for stream in (False, True):
                for mode, expected in cases:
                    with self.subTest(route=route, stream=stream, mode=mode):
                        self.TOKENS = [SPECIAL["<|message|>"], *calls, SPECIAL["<|eot|>"]]
                        request = dict(body, tool_choice=mode, stream=stream)
                        status, raw = self.request("POST", "/v1/" + route, request)
                        self.assertEqual(status, 200, raw)
                        self.assertEqual(self.names(raw, stream), expected)
                        offered = RecordingByteTokenizer.last_kwargs.get("tools", [])
                        self.assertEqual({t["function"]["name"] for t in offered if "function" in t}, expected)
                        if mode["type"] == "allowed_tools":
                            self.assertEqual(len(offered), len(expected))
                            self.assertIn("list", raw)  # The unwanted invocation survives as text.
                            self.TOKENS = [*b" to=list", SPECIAL["<|message|>"], *b'{"key":"note"}', SPECIAL["<|eot|>"]]
                            status, raw = self.request("POST", "/v1/" + route, request)
                            self.assertEqual(status, 200, raw)
                            self.assertEqual(self.names(raw, stream), set())
                            self.assertIn("note", raw)

    def test_parallel_calls_off(self):
        messages = [{"role": "user", "content": "Read the note and check its date."}]
        schema = {"type": "object", "properties": {"key": {"type": "string"}}}
        functions = [dict(name=n, parameters=schema) for n in ("read", "date")]
        chat = dict(messages=messages, tools=[dict(type="function", function=f) for f in functions])
        responses = dict(input=messages, tools=[dict(type="function", **f) for f in functions])
        anthropic = dict(messages=messages, tools=[dict(name=f["name"], input_schema=schema) for f in functions])
        # Two calls in one block, then the same function again in a new message.
        calls = (b'<atem:function_calls><atem:invoke name="read"><atem:parameter name="key">note</atem:parameter>'
                 b'</atem:invoke><atem:invoke name="date"></atem:invoke></atem:function_calls>')
        msg, end, start, done = [SPECIAL[f"<|{k}|>"] for k in ("message", "eom", "start", "eot")]
        self.TOKENS = [msg, *calls, end, start, *b"assistant to=read", msg, *b'{"key":"again"}', done]
        for route, body in [("chat/completions", chat), ("responses", responses), ("messages", anthropic)]:
            for stream in (False, True):
                for parallel in (False, True, None):
                    with self.subTest(route=route, stream=stream, parallel=parallel):
                        request = dict(body, stream=stream)
                        if route == "messages":
                            disable = None if parallel is None else not parallel
                            request["tool_choice"] = dict(type="auto", disable_parallel_tool_use=disable)
                        else:
                            request["parallel_tool_calls"] = parallel
                        status, raw = self.request("POST", "/v1/" + route, request)
                        self.assertEqual(status, 200, raw)
                        expected = {"read"} if parallel is False else {"read", "date"}
                        self.assertEqual(self.names(raw, stream), expected)
                        self.assertIn("note", raw)
                        self.assertEqual("again" in raw, parallel is not False)
                        if route == "responses":
                            reply = self.sse_events(raw)[-1][1]["response"] if stream else json.loads(raw)
                            status, saved = self.request("GET", "/v1/responses/" + reply["id"])
                            self.assertEqual(status, 200)
                            self.assertEqual(self.names(saved, False), expected)

    def test_named_tool(self):
        messages = [{"role": "user", "content": "Read the note"}]
        schema = {"type": "object", "properties": {"key": {"type": "string"}}}
        functions = [{"name": name, "parameters": schema} for name in ("list", "read")]
        chat = dict(messages=messages, tools=[dict(type="function", function=f) for f in functions])
        responses = dict(input=messages, tools=[dict(type="function", **f) for f in functions])
        anthropic = dict(messages=messages, tools=[dict(name=f["name"], input_schema=schema) for f in functions])
        calls = (b'<atem:function_calls><atem:invoke name="list"></atem:invoke>'
                 b'<atem:invoke name="read"><atem:parameter name="key">note</atem:parameter>'
                 b'</atem:invoke></atem:function_calls>')
        for route, body, choice in [
            ("chat/completions", chat, {"type": "function", "function": {"name": "read"}}),
            ("responses", responses, {"type": "function", "name": "read"}),
            ("messages", anthropic, {"type": "tool", "name": "read"}),
        ]:
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    self.TOKENS = [SPECIAL["<|message|>"], *calls, SPECIAL["<|eot|>"]]
                    request = dict(body, tool_choice=choice, stream=stream)
                    status, raw = self.request("POST", "/v1/" + route, request)
                    self.assertEqual(status, 200, raw)
                    self.assertEqual(self.names(raw, stream), {"read"})
                    offered = RecordingByteTokenizer.last_kwargs["tools"]
                    self.assertEqual([t["function"]["name"] for t in offered], ["read"])

                    # The model can also send JSON directly to a recipient.
                    self.TOKENS = [*b" to=list", SPECIAL["<|message|>"], *b'{"key":"note"}', SPECIAL["<|eot|>"]]
                    status, raw = self.request("POST", "/v1/" + route, request)
                    self.assertEqual(status, 200, raw)
                    self.assertEqual(self.names(raw, stream), set())
                    status, raw = self.request("POST", "/v1/" + route, dict(body, stream=stream))
                    self.assertEqual(status, 200, raw)
                    self.assertEqual(self.names(raw, stream), {"list"})
                    self.assertEqual(len(RecordingByteTokenizer.last_kwargs["tools"]), 2)

                    # JSON that mentions a call is still sent once, as text or as arguments.
                    if not stream:
                        self.TOKENS = [*b" to=list", SPECIAL["<|message|>"], *b'{"key":"<atem:invoke"}', SPECIAL["<|eot|>"]]
                        for named in (True, False):
                            _, raw = self.request("POST", "/v1/" + route, request if named else body)
                            reply = json.loads(raw)
                            reply.pop("output_text", None)  # Responses repeats the whole text here
                            self.assertEqual(json.dumps(reply).count("<atem:invoke"), 1, raw)

                    # No matching tool still permits a text answer.
                    status, raw = self.request("POST", "/v1/" + route, dict(request, tools=body["tools"][:1]))
                    self.assertEqual(status, 200, raw)
                    self.assertEqual(self.names(raw, stream), set())
                    self.assertFalse(RecordingByteTokenizer.last_kwargs.get("tools"))

    def test_required_call(self):
        user = [{"role": "user", "content": "Hello"}]
        chat_fn = {"type": "function", "function": {"name": "lookup"}}
        flat_fn = {"type": "function", "name": "lookup"}
        line = {"role": "developer", "content": "You MUST call at least one tool in your next response."}
        self.TOKENS = [SPECIAL["<|message|>"], *b"Hi", SPECIAL["<|eot|>"]]
        for route, body, required, free in [
            ("chat/completions", dict(messages=user, tools=[chat_fn]),
             ["required", chat_fn, {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [chat_fn]}}],
             ["auto", "none", {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [chat_fn]}}]),
            ("responses", dict(input="Hello", tools=[flat_fn]),
             ["required", flat_fn, {"type": "allowed_tools", "mode": "required", "tools": [flat_fn]}],
             ["auto", "none", {"type": "allowed_tools", "mode": "auto", "tools": [flat_fn]}]),
            ("messages", dict(messages=user, tools=[{"name": "lookup", "input_schema": {"type": "object"}}]),
             [{"type": "any"}, {"type": "tool", "name": "lookup"}], [{"type": "auto"}, {"type": "none"}]),
        ]:
            for stream in (False, True):
                for choice in [None] + free + required:
                    with self.subTest(route=route, stream=stream, choice=choice):
                        request = dict(body, stream=stream, **({"tool_choice": choice} if choice else {}))
                        status, raw = self.request("POST", "/v1/" + route, request)
                        self.assertEqual(status, 200, raw)
                        msgs = RecordingByteTokenizer.last_messages
                        self.assertEqual(msgs[0]["content"], "Hello")
                        self.assertEqual(msgs[1:], [line] if choice in required else [])
                # Without tools there is nothing to call.
                request = dict({k: v for k, v in body.items() if k != "tools"}, tool_choice=required[0], stream=stream)
                self.assertEqual(self.request("POST", "/v1/" + route, request)[0], 200)
                self.assertEqual(len(RecordingByteTokenizer.last_messages), 1)

    def test_required_call_in_a_long_chat(self):
        # Every prompt of a long chat must continue the one before it, or the engine reads all of it again.
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        self.TOKENS = [SPECIAL["<|message|>"], *b"Hi", SPECIAL["<|eot|>"]]

        def prompt(text, choice):
            body = dict(messages=[{"role": "user", "content": text}], tools=tools, tool_choice=choice)
            self.assertEqual(self.request("POST", "/v1/chat/completions", body)[0], 200)
            return self.payload["prompt_tokens"], len(RecordingByteTokenizer.last_messages)

        room = front.REQUIRED_LINE_MAX_PROMPT - len(prompt("", "auto")[0])
        self.assertEqual(prompt("x" * room, "required")[1], 2)
        text = "x" * (room + 1)
        self.assertEqual(prompt(text, "required"), prompt(text, "auto"))

    def test_none_and_auto(self):
        messages = [{"role": "user", "content": "Explain how lookup works."}]
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        fn = {"name": "lookup", "parameters": schema}
        chat = dict(messages=messages, tools=[{"type": "function", "function": fn}])
        responses = dict(input=messages, tools=[{"type": "function", **fn}])
        anthropic = dict(messages=messages, tools=[{"name": "lookup", "input_schema": schema}])
        call = (b'<atem:function_calls><atem:invoke name="lookup"><atem:parameter name="x">'
                b'example</atem:parameter></atem:invoke></atem:function_calls>')
        self.TOKENS = [*b" to=lookup", SPECIAL["<|message|>"], *call, SPECIAL["<|eot|>"]]
        for route, request, field in [("chat/completions", chat, "tool_calls"),
                                      ("responses", responses, "function_call"),
                                      ("messages", anthropic, "tool_use")]:
            for stream in (False, True):
                for mode in ("none", "auto"):
                    with self.subTest(route=route, stream=stream, mode=mode):
                        choice = {"type": mode} if route == "messages" else mode
                        status, raw = self.request("POST", "/v1/" + route,
                                                   dict(request, tool_choice=choice, stream=stream))
                        self.assertEqual(status, 200, raw)
                        self.assertEqual('"' + field + '"' in raw, mode == "auto")
                        self.assertEqual(bool(RecordingByteTokenizer.last_kwargs.get("tools")), mode == "auto")
                        if mode == "none" and not stream:
                            self.assertIn("example", raw)


if __name__ == "__main__":
    unittest.main()
