"""Linux CPU test. If another server already has the port, start says so and never READY."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import tempfile
import threading

scripts = Path(__file__).resolve().parents[1] / "scripts"


class Healthy(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *_):
        pass


with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    # Our server takes a while to load its pack, so it still runs when the other one answers
    server = tmp / "janght-serve"
    sp.run(["cc", "-x", "c", "-", "-o", server], check=True, input=b"#include <unistd.h>\nint main(void) { for (;;) pause(); }\n")
    (tmp / "cargo-target/release").mkdir(parents=True)
    shutil.copy(server, tmp / "cargo-target/release/janght-serve")
    for name in ("libds41j.so", "rank0.ds41j"):
        (tmp / name).touch()
    (tmp / "nvidia-smi").write_text("#!/bin/sh\nexit 0\n")
    (tmp / "nvidia-smi").chmod(0o700)
    env = dict(PATH=f"{tmp}:/usr/bin:/bin", HOME=folder, DS41J_BUILD_DIR=folder, DS41J_STATE_DIR=folder, DS41J_MODELS_ROOT=folder)
    pid_file = tmp / "janght-serve.pid"

    def start(script, port, *more):
        return sp.run(["bash", scripts / script, "start", "--profile", "1x-1.4", "--pack", tmp / "rank0.ds41j", "--bind", f"127.0.0.1:{port}", *more],
                      env=env, text=True, capture_output=True, timeout=30)

    other = HTTPServer(("127.0.0.1", 0), Healthy)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    for script in ("janght-spark", "janght-rtxpro"):
        try:
            run = start(script, other.server_port)
            assert run.returncode != 0 and "READY" not in run.stdout, (script, run.stdout)
            assert "already listens on" in run.stderr and not pid_file.exists(), (script, run.stderr)
            with socket.socket() as busy, socket.socket() as a, socket.socket() as b:  # a server that accepts nobody, with its queue full
                busy.bind(("127.0.0.1", 0))
                busy.listen(0)
                for waiting in (a, b):
                    waiting.setblocking(False)
                    waiting.connect_ex(busy.getsockname())
                run = start(script, busy.getsockname()[1], "--no-wait")
                assert run.returncode != 0 and "already listens on" in run.stderr, (script, run.stderr)
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                free = s.getsockname()[1]
            run = start(script, free, "--no-wait")
            assert run.returncode == 0 and pid_file.exists(), (script, run.stderr)
        finally:
            sp.run(["bash", scripts / script, "stop"], env=env, capture_output=True, timeout=30)
        assert not pid_file.exists(), script
        print(f"{script} passed")
