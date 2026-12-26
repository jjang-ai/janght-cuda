"""When the engine fails, the client must hear of it, not get an empty or half answer that looks finished."""
import json
import os

from cpu_server import EOS, THINK_END, Server, run

ASK = {"messages": [{"role": "user", "content": "q"}], "prompt": "q", "input": "q"}
PATHS = "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"


def check(after):
    os.environ["FAKE_FAIL_AFTER"] = str(after)
    try:
        with Server([THINK_END, *b"answer", EOS]) as s:
            for path in PATHS:
                for more in {}, {"stop": ["zz"], "stop_sequences": ["zz"]}:
                    status, raw = s.request(path, dict(ASK, **more))
                    assert status == 500 and json.loads(raw)["error"]["message"], (path, status, raw)
                events = s.stream(path, ASK)
                assert events[-1]["error"]["message"], (path, events)
                assert not any(e.get("type") in ("message_stop", "response.completed") for e in events), events
                assert not any(c.get("finish_reason") for e in events for c in e.get("choices", [])), events
    finally:
        del os.environ["FAKE_FAIL_AFTER"]


def test_before_the_first_token():
    check(0)


def test_in_the_middle():
    check(4)

if __name__ == "__main__":
    run(globals())
