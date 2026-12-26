"""One client must not be able to stop the server from answering the others."""
import json
import os
import signal
import socket
import threading
import time

from cpu_server import EOS, Server, run

LONG = [*b"x" * 200, EOS]
ASK = {"messages": [{"role": "user", "content": "q"}], "max_tokens": 500}


def send_only(port, body):
    raw = json.dumps(body).encode()
    c = socket.create_connection(("127.0.0.1", port))
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n%s" % (len(raw), raw))
    return c


def test_silent_connection():
    with Server(LONG) as s, socket.create_connection(("127.0.0.1", s.port)):
        assert s.request("/health", timeout=3)[0] == 200


def test_health_while_answering():
    with Server(LONG, delay_ms=20) as s, send_only(s.port, ASK):  # 4 seconds of output
        time.sleep(0.3)
        start = time.time()
        assert s.request("/health")[0] == 200
        assert time.time() - start < 1


def test_request_without_end():
    """300 MB of request must not stay in the server's memory: it answers 413 after 32 MiB. 20 MB is still read."""
    with Server([*b"ok", EOS]) as s, socket.create_connection(("127.0.0.1", s.port), 10) as c:
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 300000000\r\n\r\n")
        try:
            for _ in range(300):
                c.sendall(b" " * 1_000_000)
        except OSError:
            pass  # refused before all of it was sent
        peak = int(next(x for x in open(f"/proc/{s.proc.pid}/status") if x.startswith("VmHWM")).split()[1]) >> 10
        assert peak < 150, f"{peak} MiB held"
        assert c.recv(1000).startswith(b"HTTP/1.1 413")
        assert s.request("/v1/chat/completions", b" " * 20_000_000 + json.dumps(ASK).encode())[0] == 200


def test_client_that_left_frees_the_engine():
    with Server(LONG, [*b"ok", EOS], delay_ms=20) as s:
        c = send_only(s.port, ASK)
        time.sleep(0.3)
        waiting = send_only(s.port, ASK)  # gives up before its turn
        time.sleep(0.1)
        waiting.close()
        c.close()
        start = time.time()
        r = s.post("/v1/chat/completions", ASK)
        assert time.time() - start < 1.5
        assert r["usage"]["completion_tokens"] == 3, r
        assert len(s.prompts()) == 2, s.prompts()


def test_stop_while_answering():
    """The first token takes 3 seconds, like a long prompt. The engine must not be freed under it."""
    with Server(LONG, delay_ms=3000) as s, send_only(s.port, ASK):
        time.sleep(0.5)
        s.proc.send_signal(signal.SIGTERM)
        assert s.proc.wait(timeout=10) == 0


def test_client_that_stops_reading(timeout=2):
    """Built with a short limit. The stream is long enough to fill the socket buffers."""
    import cpu_server
    src = cpu_server.ROOT / "src/server/hy41_server.cpp"
    text = src.read_text()
    assert text.count("kClientTimeoutSec = 30;") == 1
    fast = cpu_server.TMP / "hy41_server.cpp"
    fast.write_text(text.replace("kClientTimeoutSec = 30;", f"kClientTimeoutSec = {timeout};"))
    old, os.environ["HY41_SSE_PACE_MS"] = Server.binary, "0"
    Server.binary = cpu_server.compile_cpp(cpu_server.TMP / "serve_fast", fast, cpu_server.ROOT / "src/server/hy41_tokenizer.cpp",
                                           cpu_server.ROOT / "tests/fake_engine.cpp", f"-I{src.parent}")
    try:
        with Server([*b"x" * 60000, EOS], [*b"ok", EOS]) as s, send_only(s.port, dict(ASK, stream=True, max_tokens=60000)):
            time.sleep(0.5)
            start = time.time()
            assert s.post("/v1/chat/completions", ASK)["usage"]["completion_tokens"] == 3
            assert time.time() - start < timeout + 5
    finally:
        Server.binary = old
        del os.environ["HY41_SSE_PACE_MS"]


def test_answers_do_not_mix():
    replies = [[*bytes([c]) * 30, EOS] for c in b"abcd"]
    with Server(*replies, delay_ms=2) as s:
        got = []
        ask = lambda: got.append("".join(d["choices"][0]["delta"].get("reasoning_content", "")
                                         for d in s.stream("/v1/chat/completions", ASK)))
        threads = [threading.Thread(target=ask) for _ in replies]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert sorted(got) == [c * 30 for c in "abcd"], got


def test_stops_while_busy():
    with Server(LONG, delay_ms=50) as s, send_only(s.port, ASK), socket.create_connection(("127.0.0.1", s.port)):
        time.sleep(0.3)
        s.proc.send_signal(signal.SIGTERM)
        assert s.proc.wait(timeout=5) == 0


def test_stops_when_the_client_stopped_reading():
    """The stream is stuck in send(), which would only give up after 30 seconds."""
    os.environ["HY41_SSE_PACE_MS"] = "0"
    try:
        with Server([*b"x" * 60000, EOS]) as s, send_only(s.port, dict(ASK, stream=True, max_tokens=60000)):
            time.sleep(1)
            s.proc.send_signal(signal.SIGTERM)
            assert s.proc.wait(timeout=6) == 0
    finally:
        del os.environ["HY41_SSE_PACE_MS"]


if __name__ == "__main__":
    run(globals())
