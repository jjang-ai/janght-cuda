"""CPU launcher test for explicit Engram paths. No weights are loaded."""
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for name in ("janght-spark", "janght-rtxpro"):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        pack = home / "rank0.ds41j"
        pack.touch()
        (home / "libds41j.so").touch()
        server = home / "cargo-target/release/janght-serve"
        server.parent.mkdir(parents=True)
        server.write_text('#!/bin/sh\necho "$DS41J_ENGRAM_DIR" > "$HOME/started"\n')
        server.chmod(0o755)
        env = dict(HOME=tmp, PATH="/usr/bin:/bin", DS41J_BUILD_DIR=tmp,
                   DS41J_STATE_DIR=tmp, DS41J_PACKS_ROOT=tmp)
        tables = home / "my disk" / "engram"
        started = home / "started"

        def check(ok, *args):
            run = subprocess.run(["bash", root / "scripts" / name, "start", "--foreground",
                                  "--profile", "1x-1.4", "--pack", pack, *args],
                                 env=env, capture_output=True, text=True, timeout=6)
            if ok:
                assert run.returncode == 0, run.stderr
                if args:
                    assert started.read_text().strip() == str(args[1])
                started.unlink()
            else:
                assert run.returncode != 0 and not started.exists(), (name, args[0])
                assert "engram" in run.stderr.lower()

        check(True)
        check(False, "--engram-dir", tables)
        tables.mkdir(parents=True)
        check(False, "--engram", tables)
        (tables / "model-00047-of-00048.safetensors").touch()
        check(False, "--engram-dir", tables)
        (tables / "model-00048-of-00048.safetensors").touch()
        check(True, "--engram", tables)
        check(True, "--engram-dir", tables.parent)
