"""A small schema that refers to itself or repeats a type must not keep the server busy forever or fill its memory."""
import http.client
import time

from cpu_server import EOS, Server, run


def ask(schema):
    return {"messages": [{"role": "user", "content": "q"}], "reasoning_effort": "no_think", "max_tokens": 5,
            "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}}


def quick(s, body):
    t = time.monotonic()
    try:
        status, raw = s.request("/v1/chat/completions", body, timeout=5)
    except (OSError, http.client.HTTPException) as e:
        raise AssertionError(f"no answer after {time.monotonic() - t:.1f} s: {e!r}") from None
    assert status == 200, raw
    assert s.request("/v1/completions", {"prompt": "q", "max_tokens": 1}, timeout=5)[0] == 200


def test_union_of_itself():
    with Server([*b'{"x":1}', EOS]) as s:
        quick(s, ask({"$defs": {"A": {"anyOf": [{"$ref": "#/$defs/A"}] * 40}}, "type": "object",
                      "properties": {"x": {"$ref": "#/$defs/A"}}}))


def test_repeated_types():
    with Server([*b'{"a":1}', EOS]) as s:
        schema = {"type": "string"}
        for _ in range(12):
            schema = {"type": ["object"] * 6, "properties": {"a": schema}}
        quick(s, ask(schema))


if __name__ == "__main__":
    run(globals())
