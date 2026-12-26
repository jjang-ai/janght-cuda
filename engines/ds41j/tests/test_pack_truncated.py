"""An incomplete download must not truncate existing rank files on a repack."""
import json
from pathlib import Path
import struct
import subprocess as sp
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    packer = tmp / "ds41j_pack"
    sp.run(["g++", "-std=c++17", "-O1", "-I", root / "include", root / "src/packer/ds41j_pack.cpp",
            "-o", packer], check=True)
    (tmp / "config.json").write_text("{}")
    (tmp / "tokenizer.json").write_text("{}")
    (tmp / "model.safetensors.index.json").write_text('{"weight_map":{"norm.weight":"a.safetensors"}}')
    header = json.dumps({"norm.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    shard = tmp / "a.safetensors"
    data = struct.pack("<Q", len(header)) + header + bytes(8)
    shard.write_bytes(data)
    cmd = [packer, "--model", tmp, "--out", tmp / "pack", "--tp", "2"]
    sp.run(cmd, check=True, capture_output=True)
    saved = {p: p.read_bytes() for p in (tmp / "pack").glob("rank*.ds41j")}
    assert len(saved) == 2
    shard.write_bytes(data[:-1])
    run = sp.run(cmd, capture_output=True)
    assert run.returncode != 0
    for path, contents in saved.items():
        assert path.read_bytes() == contents, f"damaged {path.name}"
    assert b"a.safetensors" in run.stderr and b"norm.weight" in run.stderr
print("truncated source rejected before overwriting ranks")
