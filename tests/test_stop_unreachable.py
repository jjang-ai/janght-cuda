"""A failed SSH stop must be visible after attempting the remaining workers."""
from pathlib import Path
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[1] / "engines"
with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    conf = tmp / "fleet.conf"
    conf.write_text("".join(f"RANK{i}_SSH=r{i}\n" for i in range(4)))
    log = tmp / "targets"
    for name in ("ssh", "pkill", "docker"):
        body = 'echo "$*" >> "$HOME/targets"; [[ ! "$*" == *" $FAIL "* ]] || exit 255' if name == "ssh" else "exit 0"
        (tmp / name).write_text("#!/bin/bash\n" + body + "\n")
        (tmp / name).chmod(0o700)
    bad = []
    for script, args in [(root / "hy41/scripts/hy41spark", ["stop", "--hosts", "r0,r1,r2,r3"]),
                         (root / "muse/scripts/stop_cluster.sh", [])]:
        for fail in ("r1", "r2", "r3", "none"):
            log.write_text("")
            env = dict(HOME=folder, FLEET_CONF=str(conf), PATH=f"{folder}:/usr/bin:/bin", FAIL=fail)
            result = sp.run(["bash", script, *args], env=env, text=True, capture_output=True, timeout=5)
            assert " r3 " in log.read_text(), "later worker skipped"
            if fail == "none":
                assert result.returncode == 0, result.stderr
            elif result.returncode == 0 or fail not in result.stderr or "Stopped" in result.stdout:
                bad.append((script.name, fail, result.returncode))
    assert not bad, bad
print("failed SSH stops reported, remaining workers attempted")
