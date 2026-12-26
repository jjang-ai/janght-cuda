#!/usr/bin/env python3
"""Losing one SSH connection must not strand the rest of the fleet."""
from pathlib import Path
import subprocess as sp
import tempfile

engines = Path(__file__).resolve().parents[1] / "engines"
with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    conf = tmp / "fleet.conf"
    conf.write_text("".join(f"RANK{i}_SSH={i}\n" for i in range(4)))
    ssh = tmp / "ssh"
    ssh.write_text('#!/bin/bash\nr=${@: -2:1}\necho "$r" >> "$HOME/log"\n[[ $r != "$FAIL" ]] || exit 255\n')
    ssh.chmod(0o700)
    bad = []
    for family, cli in (("ergo", "ergospark"), ("kimi", "k3spark")):
        for fail in ("none", "0", "1", "2", "3"):
            (tmp / "log").write_text("")
            env = dict(HOME=folder, PATH=folder + ":/usr/bin:/bin", FLEET_CONF=str(conf), FAIL=fail)
            r = sp.run(["bash", engines / family / cli, "stop"], env=env, timeout=5, text=True, capture_output=True)
            targets = (tmp / "log").read_text().splitlines()
            ok = fail == "none"
            if targets != list("0123") or (r.returncode == 0) != ok or ("Stopped" in r.stdout) != ok:
                bad.append((cli, fail, targets))
    assert not bad, bad
    print("both fleets checked on normal stop and loss of each rank")
