"""Clients that stream their request (Transfer-Encoding: chunked, no Content-Length) must be heard too."""
import json
import socket
import time

from cpu_server import EOS, THINK_END, Server, run

BODY = json.dumps({"messages": [{"role": "user", "content": "h\u00e9llo\r\n0\r\n\r\nworld"}]}, ensure_ascii=False).encode()


def send(s, pieces, head=b"Transfer-Encoding: chunked"):
    with socket.create_connection(("127.0.0.1", s.port), 5) as c:
        c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + head + b"\r\n\r\n")
        for p in pieces:
            c.sendall(p)
            time.sleep(0.01)
        raw = b""
        while part := c.recv(65536):
            raw += part
    return raw


def chunk(data, ext=b""):
    return b"%x%s\r\n%s\r\n" % (len(data), ext, data)


def test_chunked():
    with Server([THINK_END, *b"ok", EOS]) as s:
        whole = b"".join(chunk(BODY[i:i + 7]) for i in range(0, len(BODY), 7)) + b"0\r\n\r\n"
        for pieces, head in (
            ([whole], b"Transfer-Encoding: chunked"),
            ([whole[i:i + 1] for i in range(len(whole))], b"transfer-encoding:  Chunked"),
            ([chunk(BODY, b";a=b"), b"0\r\nTrailer: x\r\n\r\n"], b"Transfer-Encoding: chunked"),
        ):
            raw = send(s, pieces, head)
            assert raw.startswith(b"HTTP/1.1 200") and b'"content":"ok"' in raw, raw
            assert ">h\u00e9llo\r\n0\r\n\r\nworld<" in s.prompts()[-1], s.prompts()[-1]


def test_broken():
    with Server([THINK_END, *b"ok", EOS]) as s:
        for bad in b"zz\r\n", b"-5\r\nabc", b"\r\n\r\n", b"ffffffffffffffff\r\nabc", b"fffffffffffffffffffff\r\nabc", b"3\r\nabcde\r\n":
            assert send(s, [bad]).startswith(b"HTTP/1.1 400"), bad
        assert s.prompts() == [] and s.request("/health")[0] == 200

if __name__ == "__main__":
    run(globals())
