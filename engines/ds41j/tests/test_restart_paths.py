"""CPU only. A restart from another directory must load the same files."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)
    (home / "libds41j.so").touch()
    serve = home / "cargo-target/release/janght-serve"
    serve.parent.mkdir(parents=True)
    serve.write_text("""#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in
        --pack|--tokenizer) realpath "$2" >> "$HOME/paths"; shift ;;
    esac
    shift
done
""")
    serve.chmod(0o755)
    env = dict(HOME=tmp, PATH="/usr/bin:/bin", DS41J_BUILD_DIR=tmp,
               DS41J_STATE_DIR=tmp, DS41J_PACKS_ROOT=tmp)
    first, second = home / "first pack", home / "next"
    for folder in (first, second):
        folder.mkdir()
        (folder / "rank0.ds41j").touch()
        (folder / "tokenizer.json").touch()
    for name in ("janght-spark", "janght-rtxpro"):
        for arg in ("--pack", "--model"):
            for cwd, args in [(first, ["start", "--foreground", "--profile", "1x-1.4",
                                      arg, "rank0.ds41j", "--tokenizer", "tokenizer.json"]),
                              (second, ["restart"]), (first, ["restart"])]:
                run = subprocess.run(["bash", root / "scripts" / name, *args], cwd=cwd,
                                     env=env, capture_output=True, text=True, timeout=6)
                assert run.returncode == 0, run.stderr
                paths = home / "paths"
                assert paths.read_text().splitlines() == [str(first / leaf) for leaf in
                    ("rank0.ds41j", "tokenizer.json")], (name, arg, args[0])
                paths.unlink()
