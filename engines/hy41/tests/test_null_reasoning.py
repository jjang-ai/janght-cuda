"""Optional null or empty settings must not hide a request to disable thinking."""
from cpu_server import Server, EOS, run


def test_empty_options():
    question = {"messages": [{"role": "user", "content": "q"}]}
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    cases = [
        ("/v1/chat/completions", dict(question, **off)),
        ("/v1/responses", dict(input="q", **off)),
        ("/v1/messages", dict(question, thinking={"type": "disabled"})),
    ]
    with Server([*b"answer", EOS]) as s:
        for route, body in cases:
            s.post(route, body)
            expected = s.prompts()[-1]
            assert expected.endswith("<think:opensource></think:opensource>")
            options = [{"reasoning": v} for v in (None, {}, {"effort": None})]
            if route == "/v1/messages":
                options += [{"chat_template_kwargs": v} for v in (None, {}, {"enable_thinking": None})]
            for extra in options:
                for stream in (False, True):
                    status, raw = s.request(route, dict(body, stream=stream, **extra))
                    assert status == 200 and s.prompts()[-1] == expected, (route, extra, stream)
                    if not stream:
                        assert b'"answer"' in raw
        s.post(cases[0][0], dict(cases[0][1], reasoning={"effort": "high"}))
        assert s.prompts()[-1].endswith("<think:opensource>")


if __name__ == "__main__":
    run(globals())
