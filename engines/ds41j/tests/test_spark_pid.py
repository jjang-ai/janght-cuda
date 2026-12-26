"""Linux CPU test. Real CLI, private files, fake SSH/health/telemetry, owned children only."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import tempfile
import time

scripts = Path(__file__).resolve().parents[1] / "scripts"
standin = r"""
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
static const char *next;
static void term(int sig) {
    if (!next) _exit(0);
    if (*next) execl(next, next, (char*)NULL);
}
int main(void) {
    next = getenv("ON_TERM");
    signal(SIGTERM, term);
    puts("running"); fflush(stdout);
    for (;;) pause();
}
"""


def exercise(tmp):
    root = tmp / "engines/ds41j/scripts"
    root.mkdir(parents=True)
    for name in ("janght-spark", "spark_pid.py"):
        if (scripts / name).exists():
            shutil.copy(scripts / name, root)
    (tmp / "scripts").mkdir()
    (tmp / "scripts/discover_sparks.sh").touch()
    for name in ("libds41j.so", "rank0.ds41j", "rank1.ds41j"):
        (tmp / name).touch()
    for name, body in {
        "curl": "exit 0", "nvidia-smi": "exit 0",
        "ssh": r'''set -eu
command_line="${!#}"
[[ "$*" == *" fake "* && "$command_line" == *"/tmp/ds41j_worker_r"* ]]
exec bash -c "${command_line//\/tmp\/ds41j_worker_r/$HOME\/ds41j_worker_r}"'''
    }.items():
        (tmp / name).write_text("#!/bin/bash\n" + body + "\n")
        (tmp / name).chmod(0o700)
    env = dict(PATH=f"{tmp}:/usr/bin:/bin", HOME=str(tmp), DS41J_STATE_DIR=str(tmp),
               DS41J_BUILD_DIR=str(tmp), CUDA_VISIBLE_DEVICES="")
    head, worker = tmp / "janght-serve", tmp / "ds41j_worker"
    local, remote = tmp / "janght-serve.pid", tmp / "ds41j_worker_r1.pid"
    other = tmp / "other/janght-serve"
    other.parent.mkdir()
    sp.run(["cc", "-x", "c", "-", "-o", head], check=True, input=standin, text=True)
    for path in (worker, other):
        shutil.copy(head, path)

    def cli(*args):
        run = sp.run(["bash", root / "janght-spark", *args], cwd=tmp, env=env,
                     timeout=24, text=True, capture_output=True)
        assert run.returncode == 0, (run.stdout, run.stderr)
        return run.stdout + run.stderr

    def alive(pid):
        return Path(f"/proc/{pid}/exe").exists()

    def wait_for(predicate):
        for _ in range(200):
            if predicate():
                return
            time.sleep(0.01)
        raise AssertionError("expected process transition did not happen")

    def launch(path, rank=0, **extra):
        p = sp.Popen([path, "--rank", str(rank), "--world-size", "2", "--pack", "stub"],
                     env=dict(env, **extra), stdout=sp.PIPE)
        assert p.stdout.readline().strip() == b"running"
        return p

    peer_record = "fake\n"

    def peer():
        (tmp / ".last_peer").write_text(peer_record)

    # Reassigned number, even the same basename, arguments and uid.
    decoy = launch(other)
    local.write_text(f"{decoy.pid}\n")
    status = cli("status")
    remote_decoy = launch(other, 1)
    local.write_text(str(decoy.pid))
    remote.write_text(str(remote_decoy.pid))
    peer()
    cli("stop")
    assert alive(decoy.pid) and alive(remote_decoy.pid), "stop signalled an unrelated process"
    assert "Server STOPPED" in status, "unrelated process reported as running"
    assert not local.exists() and alive(decoy.pid)
    cli("stop")  # no record
    target = tmp / "unrelated"
    target.write_text(str(decoy.pid))
    local.symlink_to(target)
    assert "no signal" in cli("stop")
    assert target.read_text() == str(decoy.pid) and not local.is_symlink()
    wrong_rank = launch(worker, 2)
    remote.write_text(str(wrong_rank.pid))
    peer()
    assert "no signal" in cli("stop") and alive(wrong_rank.pid)
    for bad in ("-1", "0", '{"pid":1}'):
        local.write_text(bad)
        assert "no signal" in cli("status") and not local.exists()
    for bad in ("", "not-a-number", "{", str(decoy.pid)):
        for record in (local, remote):
            record.write_text(bad + "\n")
        peer()
        assert cli("stop").count("no signal") == 2
        assert not local.exists() and not remote.exists() and alive(decoy.pid)
    print("missing, broken and unrelated records passed")

    start = ("start", "--profile", "2x-3.0", "--peer", "fake", "--peers", "a,b",
             "--pack", str(tmp / "rank0.ds41j"))
    local.write_text(str(decoy.pid))
    assert "READY" in cli(*start) and alive(decoy.pid)
    assert "Server RUNNING" in cli("status")
    peer_record = (tmp / ".last_peer").read_text()
    legacy = remote
    remote, = tmp.glob("ds41j_worker_r1.*.pid")
    saved = [json.loads(file.read_text()) for file in (local, remote)]
    pids = [record["pid"] for record in saved]
    assert all(map(alive, pids))
    for key in ("start", "boot", "exe"):
        for path, data in zip((local, remote), saved):
            path.write_text(json.dumps(dict(data, **{key: "old"})))
        peer()
        assert cli("stop").count("no signal") == 2
        assert not local.exists() and not remote.exists() and all(map(alive, pids))
    for path, data in zip((local, remote), saved):
        path.write_text(json.dumps(data))
    peer()
    cli(*start, "--no-wait")
    remote, = tmp.glob("ds41j_worker_r1.*.pid")
    wait_for(lambda: not any(map(alive, pids)))
    pids = [json.loads(f.read_text())["pid"] for f in (local, remote)]
    cli("stop")
    wait_for(lambda: not any(map(alive, pids)))
    print("start, reboot, wrong start time, replaced path, auto-stop and stop passed")

    # git pull and install replace the files of running engines, and a first
    # install moves them from the prebuilt folder to the build folder.
    def replace_files():
        for path in (head, worker):
            shutil.copy(path, tmp / "new")
            os.replace(tmp / "new", path)

    def running():
        remote, = tmp.glob("ds41j_worker_r1.*.pid")
        return [json.loads(f.read_text())["pid"] for f in (local, remote)]

    cli(*start, "--no-wait")
    pids = running()
    replace_files()
    assert "Server RUNNING" in cli("status"), "replaced binary: running server reported as stopped"
    cli("stop")
    wait_for(lambda: not any(map(alive, pids)))
    cli(*start, "--no-wait")
    pids = running()
    build = tmp / "build"
    build.mkdir()
    for path in (head, worker, tmp / "libds41j.so"):
        shutil.copy(path, build)
    env["DS41J_BUILD_DIR"] = str(build)
    cli(*start, "--no-wait")
    wait_for(lambda: not any(map(alive, pids)))
    pids = running()
    cli("stop")
    wait_for(lambda: not any(map(alive, pids)))
    env["DS41J_BUILD_DIR"] = str(tmp)
    remote, peer_record = legacy, "fake\n"
    print("stop and restart after a rebuild, a pull and a first install passed")

    if "--workers" in (root / "janght-spark").read_text():
        cli("start", "--profile", "4x-3.0", "--workers", "fake,fake,fake",
            "--peers", "a,b,c,d", "--pack", str(tmp / "rank0.ds41j"))
        receipts = sorted(tmp.glob("ds41j_worker_r*.*.pid"))
        assert len(receipts) == 3
        group = [json.loads(f.read_text())["pid"] for f in [local, *receipts]]
        assert all(map(alive, group))
        cli("stop")
        wait_for(lambda: not any(map(alive, group)))
        print("three tagged workers passed")

    for rank, exe, path in ((0, head, local), (1, worker, remote)):
        old = launch(exe, rank)
        path.write_text(str(old.pid))
        os.utime(path, (1, 1))
        peer()
        assert "no signal" in cli("stop") and alive(old.pid)
        path.write_text(str(old.pid))
        peer()
        cli("stop")
        assert old.wait(timeout=2) == 0 and not path.exists()
    for switch in (False, True):
        child = launch(worker, 1, ON_TERM=str(other) if switch else "")
        remote.write_text(str(child.pid))
        peer()
        result = cli("stop")
        if switch:
            assert "no signal" in result and alive(child.pid)
            assert os.path.samefile(f"/proc/{child.pid}/exe", other)
        else:
            assert child.wait(timeout=2) == -signal.SIGKILL
        assert not remote.exists()
    print("legacy files, TERM, KILL and executable change during grace passed")

    # Tables on a drive and an engine folder with spaces in their names.
    tables, build = tmp / "my disk/engram", tmp / "my build"
    tables.mkdir(parents=True)
    for n in (47, 48):
        (tables / f"model-{n:05}-of-00048.safetensors").touch()
    build.mkdir()
    for path in (head, worker, tmp / "libds41j.so"):
        shutil.copy(path, build)
    env["DS41J_BUILD_DIR"] = str(build)
    cli(*start, "--no-wait", "--engram-dir", str(tables))
    tagged, = tmp.glob("ds41j_worker_r1.*.pid")
    pids = [json.loads(f.read_text())["pid"] for f in (local, tagged)]
    seen = Path(f"/proc/{pids[1]}/environ").read_bytes().split(b"\0")
    assert f"DS41J_ENGRAM_DIR={tables}".encode() in seen
    assert any(v.startswith(f"LD_LIBRARY_PATH={build}:".encode()) for v in seen)
    cli("stop")
    wait_for(lambda: not any(map(alive, pids)))
    env["DS41J_BUILD_DIR"] = str(tmp)
    print("folder names with spaces passed")

    # Optional integration with the actual server and the CPU mock library.
    if "TEST_DS41_SERVE" in os.environ:
        mock = scripts.parent / "build/libds41_mock.so"
        assert mock.is_file()
        shutil.copy(os.environ["TEST_DS41_SERVE"], head)
        args = [head, "--lib", mock, "--rank", "0", "--world-size", "1", "--pack", "stub",
                "--allow-scaffold", "--bind", "127.0.0.1:0", "--max-slots", "1"]
        for legacy in (True, False):
            log = tmp / "server.log"
            if legacy:
                with log.open("w") as out:
                    server = sp.Popen(args, env=env, cwd=tmp, stdout=out, stderr=out)
                pid = server.pid
                local.write_text(str(pid))
            else:
                pid = int(sp.check_output(["python3", root / "spark_pid.py", "start",
                                          local, "0", log, *args], env=env, cwd=tmp, timeout=5))
            wait_for(lambda: "listening on" in log.read_text())
            assert "Server RUNNING" in cli("status")
            cli("stop")
            wait_for(lambda: not alive(pid))
            if legacy:
                assert server.wait(timeout=2) in (0, -signal.SIGTERM)
            else:
                assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) in (0, -signal.SIGTERM)
        print("real server, mock library, old and new records passed")


if __name__ == "__main__":
    # Adopt just this test's detached grandchildren so even failed checks clean up.
    assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0
    with tempfile.TemporaryDirectory() as tmp:
        try:
            exercise(Path(tmp))
        finally:
            children = Path(f"/proc/self/task/{os.getpid()}/children")
            for pid in map(int, children.read_text().split()):
                try:
                    os.kill(pid, signal.SIGKILL)  # own unreaped child
                    os.waitpid(pid, 0)
                except (ProcessLookupError, ChildProcessError):
                    pass
