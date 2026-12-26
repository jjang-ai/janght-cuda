"""CPU only. A typo in --model must not launch the default weights."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
for name in ("janght-spark", "janght-rtxpro"):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        default = home / "janght14-tp1" / "rank0.ds41j"
        default.parent.mkdir()
        default.touch()
        custom = home / "other pack.ds41j"
        custom.touch()
        (home / "libds41j.so").touch()
        serve = home / "cargo-target/release/janght-serve"
        serve.parent.mkdir(parents=True)
        serve.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$HOME/started"\n')
        serve.chmod(0o755)
        env = dict(HOME=tmp, PATH="/usr/bin:/bin", DS41J_BUILD_DIR=tmp,
                   DS41J_PACKS_ROOT=tmp, DS41J_STATE_DIR=tmp)
        started = home / "started"

        def start(*args):
            return subprocess.run(["bash", root / "scripts" / name, "start", "--foreground",
                                   "--profile", "1x-1.4", *args], env=env, capture_output=True,
                                  text=True, timeout=5)

        for args, want in [((), default), (("--model", custom), custom),
                           (("--model", home, "--pack", custom), custom)]:
            run = start(*args)
            assert run.returncode == 0, run.stderr
            argv = started.read_text().splitlines()
            assert argv[argv.index("--pack") + 1] == str(want)
            started.unlink()
        for bad in (home / "missing.ds41j", home / "missing folder", serve):
            run = start("--model", bad)
            assert run.returncode and not started.exists(), f"{name} launched the default for {bad.name}"
            assert str(bad) in run.stderr and "--model" in run.stderr
print("invalid model path refused")
