"""A request that arrives only in part (Content-Length too short, missing or not a number) gets a 400 and no answer from the model."""
import json
import socket

from cpu_server import EOS, Server, run

ASK = json.dumps({"max_tokens": 8, "messages": [{"role": "user", "content": 'brackets ]} and " in a text'}]}).encode()


def status(port, path, length, body=ASK):
    with socket.create_connection(("127.0.0.1", port), 10) as c:
        c.sendall(b"POST %s HTTP/1.1\r\n%s\r\n%s" % (path.encode(), length, body))
        return int(c.recv(100).split()[1])


def test_cut_body():
    n = len(ASK)
    with Server([*b"ok", EOS]) as s:
        for path in ("/v1/chat/completions", "/v1/messages"):
            assert status(s.port, path, b"Content-Length: %d\r\n" % n) == 200
            assert status(s.port, path, b"Content-Length: %d\r\n" % (n + 2), ASK + b"\r\n") == 200
        for path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"):
            for length in (b"Content-Length: %d\r\n" % (n - 3), b"Content-Length: 20\r\n", b"Content-Length: many\r\n", b""):
                assert status(s.port, path, length) == 400, (path, length)


if __name__ == "__main__":
    run(globals())
