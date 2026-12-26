#!/usr/bin/env python3
"""A blocking start only succeeds when the rank and the API are both ready."""
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

engines = Path(__file__).resolve().parents[1] / "engines"
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "scripts").mkdir()
    (root / "fleet.conf").write_text("BIN_DIR=bin\nSERVICE_DIR=run\nLOG_DIR=log\n" +
        "".join(f"RANK{i}_SSH={i}\nRANK{i}_WEIGHTS=w{i}\n" for i in range(4)))
    for name, body in {
        "ssh": 'if [[ $* == *"IPC server listening"* ]]; then echo q >> "$HOME/polls"; echo "$RANK_OK"; fi',
        "curl": 'echo q >> "$HOME/api"; [[ $API_OK == 1 && $(wc -l < "$HOME/api") -ge 2 ]]',
        "scp": "exit 0", "sleep": "exit 0",
    }.items():
        tool = root / name
        tool.write_text("#!/bin/bash\n" + body + "\n")
        tool.chmod(0o700)
    errors = []
    for family, cli, limit in (("ergo", "ergospark", 60), ("kimi", "k3spark", 45)):
        shutil.copy(engines / family / cli, root)
        shutil.copy(engines / family / "scripts/start_cluster.sh", root / "scripts")
        for rank, api, wait in ((1, 1, True), (0, 1, True), (1, 0, True), (0, 0, False)):
            for name in ("api", "polls"):
                (root / name).write_text("")
            args = ["bash", cli, "start", "--model", "model"]
            if not wait:
                args.append("--no-wait")
            result = sp.run(args, cwd=root, timeout=10, capture_output=True, text=True,
                            env=dict(PATH=folder + os.pathsep + os.defpath, HOME=folder,
                                     RANK_OK=str(rank), API_OK=str(api)))
            ready = rank and api
            polls = 0 if not wait else (2 if ready else limit)
            assert len((root / "polls").read_text().splitlines()) == polls, result.stderr
            assert len((root / "api").read_text().splitlines()) == (polls if rank else 0)
            assert ("cluster READY" in result.stdout) == bool(ready)
            if (result.returncode == 0) != bool(ready or not wait):
                errors.append((cli, rank, api, wait, result.returncode))
    assert not errors, errors
    print("start passed for delayed health, missing rank, failed health and no-wait")
