#!/usr/bin/env python3
"""A failed transfer must leave the old programs intact. No real packer or SSH."""
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

engines = Path(__file__).resolve().parents[1] / "engines"
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "scripts").mkdir()
    (root / "bin").mkdir()
    config = "BIN_DIR=bin\n" + "".join(f"RANK{i}_SSH={i}\nRANK{i}_WEIGHTS=data/w{i}\n" for i in range(4))
    (root / "fleet.conf").write_text(config)
    # Run the launcher's file operations only inside each temporary rank directory.
    for name, body in {
        "ssh": 'cd "$HOME/r${@: -2:1}"\nbash -ec "${!#}"',
        "scp": '''shift 3
dest=${!#}
cd "$HOME/r${dest%%:*}"
for file in "${@:1:$#-1}"; do
    cp "$file" "${dest#*:}"
    if [[ ${dest%%:*} == 0 && "$FAIL" == "${file##*/}" ]]; then exit 1; fi
done''',
    }.items():
        (root / name).write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        (root / name).chmod(0o700)

    bad = []
    for family, cli, tools in (("kimi", "k3spark", ("k3w_pack", "k3gb10_rank", "k3front")),
                               ("ergo", "ergospark", ("ergo_pack", "ergo_rank", "ergofront"))):
        shutil.copy(engines / family / cli, root)
        shutil.copy(engines / family / "scripts/pack_weights.sh", root / "scripts")
        for name in tools:
            (root / "bin" / name).write_text("#!/bin/bash\necho ok > ran\n")
            (root / "bin" / name).chmod(0o700)
        for fail in ("none", tools[0], "fleet.conf"):
            for i in range(4):
                rank = root / f"r{i}"
                (rank / "bin").mkdir(parents=True, exist_ok=True)
                (rank / "ran").unlink(missing_ok=True)
                for name in tools:
                    (rank / "bin" / name).write_text("previous")
            r = sp.run(["bash", cli, "pack", "--model", "model"], cwd=root, capture_output=True, timeout=10,
                       env=dict(HOME=folder, PATH=folder + ":/usr/bin:/bin", FAIL=fail))
            assert (r.returncode == 0) == (fail == "none"), r.stderr
            if fail == "none":
                for i in range(4):
                    assert (root / f"r{i}/ran").read_text().strip() == "ok"
                    for name in tools:
                        assert (root / f"r{i}/bin" / name).read_bytes() == (root / "bin" / name).read_bytes()
            else:
                assert not (root / "r0/ran").exists()
                assert not list((root / "r0/bin").glob(".pack.*"))
                for name in tools:
                    file = root / "r0/bin" / name
                    if not file.is_file() or file.read_text() != "previous":
                        bad.append(name)
    assert not bad, bad
    print("complete and interrupted program transfers passed for both launchers")
