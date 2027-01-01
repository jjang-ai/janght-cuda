#!/usr/bin/env python3
"""CPU test, no model: a pack that was not finished (killed, or the disk filled up) must not look like a finished one.
Builds the packer, packs a made-up checkpoint, and reads the header the loader checks. Files are sparse, a few MB on disk.

    python3 tests/test_pack_unfinished.py"""
import json, os, pathlib, signal, struct, subprocess as sp, tempfile, time

from pack_nvfp4 import HIDDEN, nvfp4, VOCAB

root = pathlib.Path(__file__).resolve().parents[1]
MAGIC = 0x31345948474E414A

with tempfile.TemporaryDirectory() as t:
    t = pathlib.Path(t)
    packer = t / "hy41_pack"
    m = t / "model"
    m.mkdir()
    experts = nvfp4(t, m)
    sp.run(["g++", "-std=c++17", "-O2", f"-I{t}", f"-I{root}/include", str(root / "src/packer/hy41_pack.cpp"), "-o", str(packer), "-lpthread"], check=True)
    (m / "tokenizer.json").write_text('{"model":{"vocab":{"a":0}}}')
    json.dump({"engram_layer_head_vocab_sizes": {str(i): [101] * 16 for i in (2, 12, 22, 32)}}, open(m / "config.json", "w"))
    # First shard: a small norm. Second: the embedding, sparse. A fifo as the second shard holds the packer mid-way.
    shards = {"a.safetensors": ("model.norm.weight", [HIDDEN]), "b.safetensors": ("model.embed_tokens.weight", [VOCAB, HIDDEN])}
    weight_map = {n: f for f, (n, _) in shards.items()}
    weight_map.update(experts)
    # Vision is not packed. The external embedding is optional only with --skip-engram.
    weight_map["vit.embeddings.patch_embedding.bias"] = "vision.safetensors"
    table = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    weight_map[table] = "a.safetensors"
    index = m / "model.safetensors.index.json"

    def shard(f):
        n, s = shards[f]
        nb = s[0] * (s[1] if len(s) > 1 else 1) * 2
        h = json.dumps({n: {"dtype": "BF16", "shape": s, "data_offsets": [0, nb]}}).encode()
        with open(m / f, "wb") as o:
            o.write(struct.pack("<Q", len(h)) + h)
            o.truncate(8 + len(h) + nb)

    def loadable(out, tp):
        magic = [struct.unpack("<Q", open(out / f"rank{r}.hy41", "rb").read(8))[0] for r in range(tp)]
        return [x == MAGIC for x in magic]

    def cmd(out, tp):
        return [str(packer), "--model", str(m), "--out", str(out), "--tp", str(tp), "--threads", "1", "--skip-engram"]

    shard("a.safetensors")
    # A missing indexed tensor in a readable shard must fail on every rank.
    missing = "model.layers.1.mlp.experts.0.gate_proj.weight_packed"
    index.write_text(json.dumps({"weight_map": {**weight_map, missing: "a.safetensors"}}))
    r = sp.run(cmd(t / "missing", 2), capture_output=True, text=True)
    assert r.returncode != 0 and "SUCCESS" not in r.stderr, r.stderr
    assert missing in r.stderr and "a.safetensors" in r.stderr
    assert not any(loadable(t / "missing", 2))
    print("ok   missing indexed weight leaves no valid header")

    index.write_text(json.dumps({"weight_map": weight_map}))
    shard("b.safetensors")
    r = sp.run(cmd(t / "required", 1)[:-1], capture_output=True, text=True)
    assert r.returncode != 0 and table in r.stderr and not any(loadable(t / "required", 1)), r.stderr
    r = sp.run(cmd(t / "done", 2), capture_output=True, text=True)
    assert r.returncode == 0 and loadable(t / "done", 2) == [True, True], r.stderr
    raw = open(t / "done/rank1.hy41", "rb").read(64)
    assert struct.unpack("<QIIII", raw[:24]) == (MAGIC, 1, 1, 2, 0), "header fields"
    for rank in range(2):
        with (t / f"done/rank{rank}.hy41").open("rb") as f:
            f.seek(24)
            count, = struct.unpack("<I", f.read(4))
            f.seek(4096)
            offsets = dict(struct.unpack("<96sQ32x", f.read(136)) for _ in range(count))
            f.seek(offsets[b"L2.moe.exp_gu_w".ljust(96, b"\0")])
            for expert in range(3):
                for tag in (1, 4):
                    assert f.read(128 * 64) == bytes([expert + tag]) * (128 * 64)
    print("ok   finished pack has all gate and up rows")

    # A complete shard from a smaller model still has a valid header and all
    # its bytes. Neither rank may advertise a full-sized tensor copied from it.
    for file, shape in (("a.safetensors", [HIDDEN // 2]), ("b.safetensors", [VOCAB // 2, HIDDEN])):
        name, original = shards[file]
        shards[file] = (name, shape)
        shard(file)
        out = t / ("small-" + file)
        r = sp.run(cmd(out, 2), capture_output=True, text=True)
        assert r.returncode > 0 and name in r.stderr and file in r.stderr, r.stderr
        assert not any(loadable(out, 2))
        shards[file] = (name, original)
        shard(file)
    # The same size check applies to raw expert rows and converted float weights.
    for name, dtype, shape, size in (
        ("model.layers.1.mlp.experts.0.gate_proj.weight_packed", "U8", [128, 64], 128 * 64),
        ("model.hc_head.hc_head_fn", "F32", [4, 4, HIDDEN // 2], 4 * 4 * HIDDEN // 2 * 4),
    ):
        file = "small.safetensors"
        h = json.dumps({name: dict(dtype=dtype, shape=shape, data_offsets=[0, size])}).encode()
        (m / file).write_bytes(struct.pack("<Q", len(h)) + h + bytes(size))
        index.write_text(json.dumps({"weight_map": {**weight_map, name: file}}))
        r = sp.run(cmd(t / "wrong-size", 2), capture_output=True, text=True)
        assert r.returncode > 0 and name in r.stderr and file in r.stderr, r.stderr
        assert not any(loadable(t / "wrong-size", 2))
    print("ok   smaller model tensors leave no valid rank")

    # An entry absent from the index never reaches the shard reader.
    for tp in (1, 2):
        for field in ("gate_proj.weight_global_scale", "up_proj.weight_packed", "down_proj.weight_scale"):
            name = "model.layers.2.mlp.experts.1." + field
            partial = weight_map.copy()
            del partial[name]
            index.write_text(json.dumps({"weight_map": partial}))
            out = t / f"incomplete-{tp}-{field}"
            r = sp.run(cmd(out, tp), capture_output=True, text=True)
            assert r.returncode > 0 and name in r.stderr and "SUCCESS" not in r.stderr, r.stderr
            assert not list(out.glob("rank*.hy41"))
    print("ok   missing NVFP4 weights and scales stop the pack before writing")
    index.write_text(json.dumps({"weight_map": weight_map}))

    # An error after the tables are written (a cut-off shard here, a full disk takes the same way out)
    os.truncate(m / "b.safetensors", 200)
    r = sp.run(cmd(t / "failed", 2), capture_output=True, text=True)
    assert r.returncode != 0, "a cut-off shard was packed"
    failed = loadable(t / "failed", 2)
    print("ok  " if not any(failed) else "FAIL", "failed pack is refused")

    os.remove(m / "b.safetensors")
    os.mkfifo(m / "b.safetensors")
    p = sp.Popen(cmd(t / "killed", 1), stderr=sp.PIPE, text=True)
    for line in p.stderr:
        if "Per-rank pack size" in line:
            break
    time.sleep(1)
    p.send_signal(signal.SIGKILL)
    p.wait()
    killed = loadable(t / "killed", 1)
    print("ok  " if not any(killed) else "FAIL", "killed pack is refused")
    assert not any(failed + killed)
print("PASS")
