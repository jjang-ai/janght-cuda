"""CPU only. A restart from another directory must load the same files."""
from pathlib import Path
import shutil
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

# A restart must also choose the same profile, worker files and word tables as the start.
with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)
    scripts = home / "repo/engines/ds41j/scripts"
    shutil.copytree(root / "scripts", scripts)
    (home / "repo/scripts").mkdir()
    (home / "repo/scripts/discover_sparks.sh").touch()
    tools = {"nvidia-smi": "printf '0\\n1\\n'", "curl": "exit 0",
             # The worker of the other Spark: note the pack it is asked to load.
             "ssh": """case "${!#}" in *--pack*) grep -oE -- '--pack [^ ]+' <<< "${!#}" >> "$HOME/seen" ;; esac""",
             "cargo-target/release/janght-serve": """echo "$*" | grep -oE -- '--(pack|world-size) [^ ]+' >> "$HOME/seen"
echo "tables ${DS41J_ENGRAM_DIR:-}" >> "$HOME/seen\""""}
    for name, body in tools.items():
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text("#!/bin/bash\n" + body + "\n")
        (home / name).chmod(0o755)
    for name in ("libds41j.so", "ds41j_worker", "packs/rank0.ds41j", "packs/rank1.ds41j", "tokenizer.json",
                 "default/janght30-tp2/rank0.ds41j", "default/janght14-tp2/rank0.ds41j",
                 "JANGHT1.4/tokenizer.json", "JANGHT3.0/tokenizer.json",
                 *(f"models/{d}engram/model-000{n}-of-00048.safetensors" for d in ("", "HF/") for n in (47, 48))):
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text("x")
    env = dict(HOME=tmp, PATH=f"{tmp}:/usr/bin:/bin", DS41J_BUILD_DIR=tmp, DS41J_STATE_DIR=tmp,
               DS41J_PACKS_ROOT=f"{tmp}/default")
    (home / "elsewhere").mkdir()
    failed = []
    for what, name, cwd, args in [
            ("automatic profile", "janght-rtxpro", "JANGHT1.4", ["--model", "../JANGHT3.0"]),
            ("worker files", "janght-spark", ".", ["--profile", "2x-3.0", "--peer", "fake", "--peers", "a:1,b:1",
                                                   "--pack", "packs/rank0.ds41j", "--tokenizer", "tokenizer.json"]),
            ("word tables", "janght-spark", ".", ["--profile", "1x-1.4", "--pack", "packs/rank0.ds41j",
                                                  "--model", "models/HF", "--engram-dir", "models/engram"])]:
        seen = []
        for folder, command in ((cwd, ["start", "--foreground", *args]), (cwd, ["restart"]), ("elsewhere", ["restart"])):
            run = subprocess.run(["bash", scripts / name, *command], cwd=home / folder, env=env,
                                 capture_output=True, text=True, timeout=20)
            assert run.returncode == 0, (what, command, run.stdout, run.stderr)
            seen.append((home / "seen").read_text())
            (home / "seen").unlink()
        (home / ".last_peer").unlink(missing_ok=True)
        if len(set(seen)) != 1:
            failed.append((what, seen))
    assert not failed, failed
print("restart paths passed")
