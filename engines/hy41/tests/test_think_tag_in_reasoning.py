"""With response_format, thinking that only mentions "</think>" must not be taken for the end of the thinking."""
import json

from cpu_server import EOS, THINK_END, Server, run


def test_mention():
    with Server([*b"strip </think> first", THINK_END, *b'{"ok":1}', EOS]) as s:
        ask = {"messages": [{"role": "user", "content": "q"}], "response_format": {"type": "json_object"}}
        m = s.post("/v1/chat/completions", ask)["choices"][0]["message"]
        assert m["reasoning_content"] == "strip </think> first", m
        assert json.loads(m["content"]) == {"ok": 1}, m

if __name__ == "__main__":
    run(globals())
