"""CPU test of the real token server with a slow stand-in engine."""
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time

root = Path(__file__).resolve().parents[1]
host = socket.inet_ntoa(struct.pack("!I", socket.INADDR_LOOPBACK))
stub = r'''
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "muse_server.cpp"
namespace muse {
MuseEngine::~MuseEngine() { std::_Exit(0); }
bool MuseEngine::init(const EngineOptions& opts, std::string*) {
    opts_ = opts;
    initialized_ = true;
    return true;
}
void MuseEngine::clear_kv_cache() {}
bool MuseEngine::generate(const std::vector<int32_t>& p, const SamplingParams&, GenerateResult& r,
                          TokenCallback cb, std::string*) {
    std::puts("generating");
    std::fflush(stdout);
    if (p[0] == 2) ::sleep(12);  // No progress.
    for (int i = 0; i < (p[0] == 2 ? 1 : 56); ++i) {
        ::usleep(200000);
        r.tokens.push_back(5);
        if (cb && !cb(5, false)) break;
    }
    return true;
}
}
'''


def health(expected=200):
    t = time.monotonic()
    c = http.client.HTTPConnection(host, port, timeout=10)
    try:
        c.request("GET", "/health")
        r = c.getresponse()
        data = json.loads(r.read())
        assert r.status == expected, data
        assert time.monotonic() - t < 1, "health waited behind generation"
        return data
    finally:
        c.close()


def start(stream, token=1):
    c = http.client.HTTPConnection(host, port, timeout=15)
    c.request("POST", "/v1/token_completions", json.dumps({"prompt_tokens": [token], "stream": stream}))
    assert proc.stdout.readline().strip() == "generating"
    return c


if "bool alive() const" in (root / "include/muse_comm.h").read_text():
    stub += "bool muse::comm::DirectComm::alive() const { return true; }\n"

with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "server"
    subprocess.run(["g++", "-std=c++17", "-pthread", "-I" + str(root / "src"), "-I" + str(root / "include"),
                    "-I" + str(Path(os.getenv("CUDA_HOME", "/usr/local/cuda")) / "include"),
                    "-x", "c++", "-", "-o", exe], text=True, input=stub, check=True)
    with socket.socket() as s:
        s.bind((host, 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([exe, "--model", tmp, "--port", str(port)], text=True, stdout=subprocess.PIPE)
    try:
        assert "Listening" in proc.stdout.readline()
        for stream in (False, True):
            c = start(stream)
            for delay in (0, 5, 5.3):
                time.sleep(delay)
                h = health()
                assert h["status"] == "ok" and h["busy"]
            r = c.getresponse()
            assert r.status == 200
            data = r.read()
            if stream:
                assert data.count(b'data: {"t":5}') == 56 and b"[DONE]" in data
            else:
                assert json.loads(data)["tokens"] == [5] * 56
            c.close()
            assert not health()["busy"]
        c = start(True)
        c.getresponse().readline()
        c.close()
        for _ in range(30):
            if not health()["busy"]:
                break
            time.sleep(.1)
        assert health()["status"] == "ok" and not health()["busy"]
        c = start(False, 2)
        time.sleep(10.3)
        assert health(503)["status"] == "unavailable"
        c.close()
        print("ok: streamed, ordinary, disconnected and stalled generation")
    finally:
        proc.terminate()
        try:
            proc.wait(4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
