"""top_k of a request must reach the engine."""
import os

from cpu_server import EOS, TMP, Server, run


def sampling(*asks):
    log = TMP / "sampling"
    log.write_text("")
    os.environ["FAKE_SAMPLING"] = str(log)
    try:
        with Server([*b"ok", EOS]) as s:
            for ask in asks:
                s.post("/v1/completions", dict(ask, prompt="q", temperature=1.0))
    finally:
        del os.environ["FAKE_SAMPLING"]
    return [tuple(map(int, line.split())) for line in log.read_text().splitlines()]


def test_top_k():
    assert [k for _, k in sampling({}, {"top_k": 1}, {"top_k": 40})] == [-1, 1, 40]

if __name__ == "__main__":
    run(globals())
