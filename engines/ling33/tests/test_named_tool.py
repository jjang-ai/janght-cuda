"""A named choice also applies to calls in the reply."""
from cpu_server import EOS, server
from test_chat_tool_tokens import OPEN, CLOSE, THINK_END, weather
from test_call_stream import ROUTES
from test_message_calls import unpack
from test_truncated_utf8 import text


def names(route, reply, stream):
    if route == "messages":
        return [b["name"] for b in unpack(reply)[0] if b["type"] == "tool_use"]
    if route == "responses":
        result = reply[-1]["response"] if stream else reply
        return [i["name"] for i in result["output"] if i["type"] == "function_call"]
    rows = [e["choices"][0]["delta"] for e in reply] if stream else [reply["choices"][0]["message"]]
    return [c["function"]["name"] for row in rows for c in row.get("tool_calls", [])]


def test_named_tool():
    choice = {"chat/completions": {"type": "function", "function": {"name": "weather"}},
              "responses": {"type": "function", "name": "weather"},
              "messages": {"type": "tool", "name": "weather"}}
    other = {"chat/completions": {"type": "function", "function": {"name": "clock"}},
             "responses": {"type": "function", "name": "clock"},
             "messages": {"name": "clock", "input_schema": {"type": "object"}}}
    # Both the native form and the JSON fallback precede the selected call.
    reply = [THINK_END, OPEN, *b"clock\n", CLOSE, OPEN, *b'{"name":"clock","arguments":{}}', CLOSE,
             *weather("Oslo"), EOS]
    alone = [THINK_END, OPEN, *b"clock\n", CLOSE, EOS]
    with server(*([reply, reply, alone, reply] * 6)) as srv:
        for route, base in ROUTES.items():
            for stream in (False, True):
                body = dict(base, tools=[other[route], *base["tools"]], stream=stream)
                for parallel in (True, False):
                    request = dict(body, tool_choice=choice[route], parallel_tool_calls=parallel)
                    if route == "messages":
                        del request["parallel_tool_calls"]
                        request["tool_choice"] = dict(choice[route], disable_parallel_tool_use=not parallel)
                    got = srv.request("/v1/" + route, request)
                    assert "clock" not in srv.prompts()[-1]
                    assert names(route, got, stream) == ["weather"], (route, stream, parallel)
                got = srv.request("/v1/" + route, dict(body, tool_choice=choice[route]))
                assert names(route, got, stream) == []
                assert text(route, got) == "<tool_call>clock\n</tool_call>"
                got = srv.request("/v1/" + route, body)
                assert names(route, got, stream) == ["clock", "clock", "weather"]


def save_len(srv):
    return int((srv.path / "save_lens").read_text().split()[-1])


def test_required_call():
    line = "<role>SYSTEM</role>You MUST call at least one tool in your next response.<|role_end|>"
    end = "<role>ASSISTANT</role>"
    reply = [THINK_END, *weather("Oslo"), EOS]
    with server(*([reply] * 30)) as srv:
        for route, base in ROUTES.items():
            messages = route == "messages"
            named = {"type": "function", "name": "weather", "function": {"name": "weather"}}
            subset = {"mode": "required", "tools": [{"type": "function", "name": "weather", "function": {"name": "weather"}}]}
            required = [{"type": "any"}, {"type": "tool", "name": "weather"}] if messages else [
                "required", named, dict(type="allowed_tools", **({"allowed_tools": subset} if "chat" in route else subset))]
            for stream in (False, True):
                srv.request("/v1/" + route, dict(base, stream=stream))
                auto_ids = (srv.path / "prompts").read_text().splitlines()[-1].split()
                chat, answer = srv.prompts()[-1].rsplit(end, 1)
                assert line not in chat
                assert save_len(srv) == 0
                for choice in required:
                    got = srv.request("/v1/" + route, dict(base, tool_choice=choice, stream=stream))
                    assert names(route, got, stream) == ["weather"]
                    # Said last: the saved chat before it can be reused.
                    assert srv.prompts()[-1] == chat + line + end + answer, (route, choice)
                    # The next turn leaves the line out, so the chat is saved up to it.
                    ids = (srv.path / "prompts").read_text().splitlines()[-1].split()
                    assert ids[:save_len(srv)] == auto_ids[:save_len(srv)]
                    assert ids[save_len(srv) - 1] == str(EOS) and len(auto_ids) - save_len(srv) < 60
                srv.request("/v1/" + route, dict(base, tool_choice={"type": "auto"} if messages else "auto", stream=stream))
                assert srv.prompts()[-1] == chat + end + answer


def test_required_call_near_context_limit():
    reply = [THINK_END, *weather("Oslo"), EOS]
    with server(*([reply] * 15)) as srv:
        for route, base in ROUTES.items():
            path = "/v1/" + route
            choice = {"type": "tool", "name": "weather"} if route == "messages" else "required"
            srv.request(path, base)
            # The byte tokenizer gives the original user text ("Hi") two tokens.
            overhead = len((srv.path / "prompts").read_text().splitlines()[-1].split()) - 2
            for room in (96, 64):
                user = "x" * (65536 - overhead - room)
                body = dict(base, tool_choice=choice, max_tokens=64)
                if route == "responses":
                    body["input"] = user
                else:
                    body["messages"] = [{"role": "user", "content": user}]
                for stream in (False, True):
                    got = srv.request(path, dict(body, stream=stream))
                    assert names(route, got, stream) == ["weather"], (route, stream, room)
                    prompt = srv.prompts()[-1]
                    assert user in prompt and "MUST call" in prompt and save_len(srv) == 0
                if route == "messages":
                    count = srv.request(path + "/count_tokens", body)["input_tokens"]
                    assert count == len((srv.path / "prompts").read_text().splitlines()[-1].split())


if __name__ == "__main__":
    test_named_tool()
    test_required_call()
    test_required_call_near_context_limit()
