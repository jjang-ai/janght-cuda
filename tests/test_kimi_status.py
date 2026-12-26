#!/usr/bin/env python3
"""Check the fleet and HTTP target used by the real launch and status scripts."""
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

engine = Path(__file__).resolve().parents[1] / "engines" / "kimi"
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "scripts").mkdir()
    shutil.copy(engine / "k3spark", root)
    for filename in ("start_cluster.sh", "status_cluster.sh"):
        shutil.copy(engine / "scripts" / filename, root / "scripts")
    for name, body in {
        "ssh": 'echo "${@: -2:1}" >> "$HOME/targets"; echo "rank|up|-|-|ok"',
        "curl": 'echo "${!#}" >> "$HOME/url"',
        "scp": "exit 0",
    }.items():
        stub = root / name
        stub.write_text("#!/bin/bash\n" + body + "\n")
        stub.chmod(0o700)
    for path, first in (("fleet.conf", 0), ("other fleet", 4)):
        (root / path).write_text("BIN_DIR=bin\nLOG_DIR=log\nSERVICE_DIR=run\n" +
            "".join(f"RANK{i}_SSH={first+i}\nRANK{i}_WEIGHTS=w{i}\n" for i in range(4)))

    def run(*args, ok=True):
        for name in ("targets", "url"):
            (root / name).write_text("")
        r = sp.run(["bash", "k3spark", *args], cwd=root, env=dict(HOME=folder, PATH=folder + ":/usr/bin:/bin"),
                   capture_output=True, text=True, timeout=5)
        assert (r.returncode == 0) == ok, (args, r.stderr)
        return (root / "targets").read_text().splitlines(), (root / "url").read_text().strip()

    for opts, first, port in (
            ([], 0, 8000), (["--port", "9101"], 0, 9101),
            (["--fleet", "other fleet"], 4, 8000),
            (["--fleet", "other fleet", "--port", "9101"], 4, 9101)):
        run("start", "--model", "model", "--no-wait", *opts)
        targets, url = run("status", *opts)
        assert targets == list(map(str, range(first, first+4))), targets
        assert url.endswith(f":{port}/health"), url
    assert run("status", "--fleet", "missing", ok=False) == ([], "")
    print("status checked the selected fleet and port")
