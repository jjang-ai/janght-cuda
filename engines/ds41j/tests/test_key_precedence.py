"""Both launchers must give explicit options priority over inherited settings."""
from pathlib import Path
import subprocess
import tempfile

scripts = Path(__file__).resolve().parents[1] / "scripts"
with tempfile.TemporaryDirectory() as tmp:
    home = Path(tmp)
    pack = home / "rank0.ds41j"
    pack.touch()
    (home / "libds41j.so").touch()
    server = home / "cargo-target/release/janght-serve"
    server.parent.mkdir(parents=True)
    # Same environment order as resolve_api_key. Never hand the option on as argv.
    server.write_text("""#!/bin/sh
for arg do [ "$arg" != --api-key ] || exit 2; done
[ "${JANGHT_API_KEY:-$DS41_API_KEY}" = "$EXPECTED" ]
""")
    server.chmod(0o755)
    for name in ("janght-spark", "janght-rtxpro"):
        for option, inherited, legacy, expected in [
            ("chosen", "inherited", "legacy", "chosen"),
            ("chosen", "", "", "chosen"),
            (None, "inherited", "", "inherited"),
            (" ", "inherited", "legacy", "inherited"),
            (None, "", "legacy", "legacy"),
            (None, "", "", ""),
        ]:
            env = dict(HOME=tmp, PATH="/usr/bin:/bin", DS41J_BUILD_DIR=tmp,
                       DS41J_STATE_DIR=tmp, DS41J_PACKS_ROOT=tmp, EXPECTED=expected,
                       JANGHT_API_KEY=inherited, DS41_API_KEY=legacy)
            args = [] if option is None else ["--api-key", option]
            run = subprocess.run(["bash", scripts / name, "start", "--foreground",
                                  "--profile", "1x-1.4", "--pack", pack, *args],
                                 env=env, capture_output=True, text=True, timeout=5)
            assert run.returncode == 0, name
            assert ("auth=ON" if expected else "auth=OFF") in run.stdout, name
