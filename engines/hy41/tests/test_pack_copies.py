#!/usr/bin/env python3
"""CPU test, no model: hy41_pack must not report SUCCESS when it could not write the tokenizer or a config file (full disk), and says so when there is no tokenizer.
Builds the packer and packs a made-up checkpoint. Files are sparse. /dev/full stands for the full disk.

    python3 tests/test_pack_copies.py"""
import json, os, pathlib, struct, subprocess as sp, tempfile

root = pathlib.Path(__file__).resolve().parents[1]
HIDDEN = 3072

with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    sp.run(["g++", "-std=c++17", "-O1", f"-I{root}/include", str(root / "src/packer/hy41_pack.cpp"), "-o", str(t / "hy41_pack"), "-lpthread"], check=True)
    m = t / "model"
    m.mkdir()
    (m / "config.json").write_text(json.dumps({"engram_layer_head_vocab_sizes": {str(i): [101] * 16 for i in (2, 12, 22, 32)}}))
    weight_map = {"model.norm.weight": "a.safetensors"}
    weight_map.update({f"model.layers.{i}.mlp.experts.{e}.{p}_proj.weight_packed": "a.safetensors"
                       for i in range(1, 42) for e in range(512) for p in ("gate", "up", "down")})
    (m / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    h = json.dumps({"model.norm.weight": {"dtype": "BF16", "shape": [HIDDEN], "data_offsets": [0, HIDDEN * 2]}}).encode()
    (m / "a.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + bytes(HIDDEN * 2))

    def pack(name, full=None):
        out = t / name
        out.mkdir()
        if full:
            os.symlink("/dev/full", out / full)
        return out, sp.run([str(t / "hy41_pack"), "--model", str(m), "--out", str(out), "--tp", "1", "--threads", "1", "--skip-engram"], capture_output=True, text=True)

    out, r = pack("plain")
    assert r.returncode == 0, r.stderr
    warned = "no tokenizer.json" in r.stderr
    print("ok  " if warned else "FAIL", "a missing tokenizer is mentioned")
    (m / "tokenizer.json").write_text('{"model": {}}')
    out, r = pack("whole")
    assert r.returncode == 0 and (out / "tokenizer.json").read_text() == '{"model": {}}' and (out / "config.json").exists(), r.stderr
    print("ok   finished pack has its tokenizer")
    # Repeat in the same folder after switching to a download with no vocabulary.
    (m / "tokenizer.json").unlink()
    rank = out / "rank0.hy41"
    with rank.open("ab") as f:
        f.write(b"previous pack")
    before = rank.stat().st_size
    again = [str(t / "hy41_pack"), "--model", str(m), "--out", str(out),
             "--tp", "1", "--threads", "1", "--skip-engram"]
    r = sp.run(again, capture_output=True, text=True)
    assert r.returncode != 0 and "tokenizer.json" in r.stderr and "SUCCESS" not in r.stderr, "stale tokenizer accepted"
    assert rank.stat().st_size == before
    assert (out / "tokenizer.json").read_text() == '{"model": {}}'
    (m / "tokenizer.json").write_text('{"model": {"vocab": {"x": 0}}}')
    assert sp.run(again, capture_output=True).returncode == 0
    assert (out / "tokenizer.json").read_bytes() == (m / "tokenizer.json").read_bytes()
    bad = []
    for name in ("tokenizer.json", "config.json"):
        out, r = pack("full-" + name, name)
        ok = r.returncode != 0 and "SUCCESS" not in r.stderr and name in r.stderr
        print("ok  " if ok else "FAIL", f"{name} on a full disk is an error")
        bad += [] if ok else [name]
    assert warned and not bad
print("PASS")
