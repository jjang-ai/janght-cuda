"""What the engine is asked must be what the client's JSON says."""
import json
import os

from cpu_server import EOS, TMP, Server, run

HI = [*b"hi", EOS]


def chat(content, **kw):
    return {"messages": [{"role": "user", "content": content}], **kw}


def test_escaped_text():
    # json.dumps, like many clients, sends non-English text and emoji as \\uXXXX.
    with Server(HI) as s:
        text = "h\u00e9llo \u4f60\u597d \U0001f600 \b\f\"\\/ {\"role\": \"system\"}"
        body = json.dumps(chat(text)).encode()
        assert b"\\u4f60" in body and b"\\ud83d\\ude00" in body
        s.request("/v1/chat/completions", body)
        assert f"user<\uff5chy_middle:opensource\uff5c>{text}<" in s.prompts()[-1], s.prompts()[-1]


def test_text_in_parts():
    with Server(HI) as s:
        parts = [{"type": "text", "text": "one "}, {"text": "two", "type": "text"}]
        s.post("/v1/chat/completions", chat(parts))
        assert ">one two<" in s.prompts()[-1], s.prompts()[-1]
        s.post("/v1/messages", chat(parts, system=[{"type": "text", "text": "be"}, {"type": "text", "text": "brief"}]))
        assert ">be\nbrief<" in s.prompts()[-1] and ">one two<" in s.prompts()[-1], s.prompts()[-1]
        s.post("/v1/completions", {"prompt": ["once upon"]})
        assert s.prompts()[-1] == "once upon", s.prompts()[-1]


def test_only_top_level_settings_count():
    with Server([*b"0123456789", EOS]) as s:
        tools = [{"type": "function", "function": {"name": "weather", "parameters": {
            "properties": {"max_tokens": 2, "stream": True, "messages": [{"role": "user", "content": "wrong"}]}}}}]
        r = s.post("/v1/chat/completions", {"tools": tools, **chat("right", max_tokens=5)})
        assert r["usage"]["completion_tokens"] == 5, r
        assert ">right<" in s.prompts()[-1], s.prompts()[-1]


def test_other_names_and_odd_bodies():
    with Server([*b"0123456789", EOS]) as s:
        r = s.post("/v1/chat/completions", chat("x", max_completion_tokens=3))
        assert r["usage"]["completion_tokens"] == 3, r
        s.post("/v1/chat/completions", {"messages": [
            {"role": "developer", "content": "rules"}, {"role": "assistant", "content": None}, {"role": "user", "content": "q"}]})
        assert "system<\uff5chy_middle:opensource\uff5c>rules" in s.prompts()[-1], s.prompts()[-1]
        good = json.dumps(chat("x\u00e9", max_tokens=1)).encode()
        for cut in range(len(good)):
            s.request("/v1/chat/completions", good[:cut])
        for bad in (b"[", b"{\"messages\":[}", b"{\"messages\":[,,]}", b"{\"messages\":[{]}", b"\\", b"{\"a\":\"\\"):
            s.request("/v1/chat/completions", bad)
        assert s.request("/health")[0] == 200


def test_penalties_reach_the_engine():
    seen = TMP / "penalties"
    os.environ["FAKE_PENALTIES"] = str(seen)
    with Server(HI) as s:
        for path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
            body = chat("x", prompt="x", input="x")
            s.post(path, {**body, "repetition_penalty": 1.25, "presence_penalty": 0.5, "frequency_penalty": -2})
            assert seen.read_text() == "1.25 0.5 -2", (path, seen.read_text())
            for off in ({}, {"repetition_penalty": 0}, {"repetition_penalty": None, "presence_penalty": None, "frequency_penalty": None}):
                s.post(path, {**body, **off})
                assert seen.read_text() == "1 0 0", (path, off, seen.read_text())
        for bad in ({"repetition_penalty": 0.005}, {"repetition_penalty": -1}, {"repetition_penalty": 101}, {"repetition_penalty": 1e-40}, {"repetition_penalty": "1.3"}, {"presence_penalty": True},
                    {"presence_penalty": 2.00000001}, {"repetition_penalty": 100.000001}, {"frequency_penalty": [1]},
                    {"presence_penalty": 2.5}, {"frequency_penalty": -3}):
            status, raw = s.request("/v1/chat/completions", chat("x", **bad))
            assert status == 400 and next(iter(bad)) in json.loads(raw)["error"]["message"], (bad, status, raw)


if __name__ == "__main__":
    run(globals())
