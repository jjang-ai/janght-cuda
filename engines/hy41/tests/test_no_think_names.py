"""Every usual way to switch thinking off has to reach the prompt."""
from cpu_server import EOS, Server, run

OFF = "<think:opensource></think:opensource>"


def test_names():
    with Server([*b"ok", EOS]) as s:
        for ask in ({"reasoning_effort": "none"}, {"reasoning_effort": "no_think"}, {"reasoning": {"effort": "none"}},
                    {"chat_template_kwargs": {"reasoning_effort": "no_think"}},
                    {"chat_template_kwargs": {"reasoning_effort": "none"}},
                    {"chat_template_kwargs": {"enable_thinking": False}}):
            r = s.post("/v1/chat/completions", dict(ask, messages=[{"role": "user", "content": "q"}]))
            assert s.prompts()[-1].endswith(OFF), (ask, s.prompts()[-1])
            assert r["choices"][0]["message"]["content"] == "ok", (ask, r)
        for ask in ({}, {"reasoning_effort": "low"}, {"chat_template_kwargs": {}},
                    {"chat_template_kwargs": {"reasoning_effort": "high"}}):
            s.post("/v1/chat/completions", dict(ask, messages=[{"role": "user", "content": "q"}]))
            assert not s.prompts()[-1].endswith(OFF), (ask, s.prompts()[-1])

if __name__ == "__main__":
    run(globals())
