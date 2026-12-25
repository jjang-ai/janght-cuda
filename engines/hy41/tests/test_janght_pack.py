#!/usr/bin/env python3
"""Packs a small made-up checkpoint with JANGHT experts and checks what 1x, 2x and 4x ranks hold.

CPU only, no model needed. The decoder here is written from the format description and shares no
code with hy41_janght.h, so an error in the C++ split shows up as different weights.

    python3 tests/test_janght_pack.py <path to hy41_pack> [--tmp DIR]   (about 10 GB of temporary disk)
"""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

E, N, K, LAYERS = 512, 1536, 1536, 42
FILLED = [0, 1, 255, 511]  # experts with random data, the rest stay zero
DTYPES = {"U32": np.uint32, "F32": np.float32, "I32": np.int32, "F16": np.float16}
PACK_DTYPES = {1: np.float32, 4: np.int32, 5: np.float16, 6: np.uint32}


def pair_bits(k, x2):
    t = np.arange(k // 2)
    return t * x2 - ((t & 1) if x2 & 1 else 0)


def jt_words(k, x2):
    return (int(pair_bits(k, x2)[-1]) + 12 + 31) // 32 + 1


def jt_states(rows, k, x2):
    """12-bit trellis states [rows, k/2]: with the per-row scale they are the whole weight."""
    bit = pair_bits(k, x2)
    lo = rows[:, bit >> 5].astype(np.uint64)
    hi = rows[:, np.minimum((bit >> 5) + 1, rows.shape[1] - 1)].astype(np.uint64)
    return ((lo | (hi << np.uint64(32))) >> (bit & 31).astype(np.uint64)) & np.uint64(4095)


def jh_codes(rows, k, bits):
    bit = np.arange(k) * bits
    lo = rows[:, bit >> 5].astype(np.uint64)
    hi = rows[:, np.minimum((bit >> 5) + 1, rows.shape[1] - 1)].astype(np.uint64)
    return ((lo | (hi << np.uint64(32))) >> (bit & 31).astype(np.uint64)) & np.uint64((1 << bits) - 1)


class Source:
    """Sparse safetensors file, only the FILLED experts take space"""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.t = {}

    def add(self, name, dtype, shape, fill):
        self.t[name] = (dtype, shape, {e: fill(self.rng, shape[1:]).astype(DTYPES[dtype]) for e in FILLED})

    def add_flat(self, name, dtype, arr):
        self.t[name] = (dtype, list(arr.shape), arr.astype(DTYPES[dtype]))

    def write(self, path):
        hdr, off = {}, 0
        for n, (d, s, _) in self.t.items():
            nb = int(np.prod(s)) * np.dtype(DTYPES[d]).itemsize
            hdr[n] = {"dtype": d, "shape": s, "data_offsets": [off, off + nb]}
            off += nb
        raw = json.dumps(hdr).encode()
        raw += b" " * (-len(raw) % 8)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw)
            base = f.tell()
            f.truncate(base + off)
            for n, (d, s, data) in self.t.items():
                o = base + hdr[n]["data_offsets"][0]
                if isinstance(data, dict):
                    step = int(np.prod(s[1:])) * np.dtype(DTYPES[d]).itemsize
                    for e, a in data.items():
                        f.seek(o + e * step)
                        f.write(a.tobytes())
                else:
                    f.seek(o)
                    f.write(data.tobytes())


def u32(rng, s):
    return rng.integers(0, 2**32, s, dtype=np.uint32)


def normal(rng, s):
    return rng.normal(size=s)


def add_jangt(src, layer, proj, x2, su, cs=None, ocol=None):
    p = f"model.layers.{layer}.mlp.experts.{proj}."
    src.add(p + "jt_packed", "U32", [E, N, jt_words(K, x2)], u32)
    src.add(p + "jt_scale", "F32", [E, N], normal)
    src.add_flat(p + "jt_su", "F32", su)
    if cs is not None:
        src.add_flat(p + "jt_cs", "F32", cs)
    if ocol is not None:
        src.add_flat(p + "jt_ocol", "I32", ocol)
        src.add(p + "jt_wout", "F16", [E, N, ocol.shape[1]], normal)


def build(path, mutate=None):
    src = Source(41)
    rng = np.random.default_rng(7)
    sign = lambda: rng.choice([-1.0, 1.0], K)
    unused = np.full([E, 1], -1)
    outl = np.argsort(rng.random([E, K]), axis=1)[:, :3]
    cs = rng.uniform(0.5, 2.0, [E, K])
    s1, s2, s3 = sign(), sign(), sign()
    # 1: the quant tool's layout, 3 bits everywhere, outlier tensors present but unused
    for pr in ("gate_proj", "up_proj"):
        add_jangt(src, 1, pr, 6, s1, ocol=unused)
        add_jangt(src, 2, pr, 3, s2, cs=cs, ocol=outl)
        add_jangt(src, 3, pr, 4, s3)
    add_jangt(src, 1, "down_proj", 6, sign(), ocol=unused)
    # 2: odd rates, column scales and real outliers. 3: a JANGH down
    add_jangt(src, 2, "down_proj", 5, sign(), cs=cs[:, ::-1], ocol=outl)
    src.add("model.layers.3.mlp.experts.down_proj.tq2_packed", "U32", [E, N, 144], u32)
    src.add("model.layers.3.mlp.experts.down_proj.tq2_scales", "F16", [E, N], normal)
    if mutate:
        mutate(src)
    src.write(path)
    return src


def model_dir(d):
    """Index that promises NVFP4 experts for every layer, and no other weights"""
    os.makedirs(d, exist_ok=True)
    primes = {str(i): [3 + 2 * h for h in range(16)] for i in (2, 12, 22, 32)}
    json.dump({"engram_layer_head_vocab_sizes": primes}, open(f"{d}/config.json", "w"))
    names = [f"model.layers.{i}.mlp.experts.{e}.{p}_proj.weight_packed"
             for i in range(1, LAYERS) for e in range(E) for p in ("gate", "up", "down")]
    json.dump({"weight_map": {n: "model-00001.safetensors" for n in names}},
              open(f"{d}/model.safetensors.index.json", "w"))
    src = Source(0)
    src.add_flat("unrelated", "F32", np.zeros(1))
    src.write(f"{d}/model-00001.safetensors")


class Rank:
    def __init__(self, path):
        self.f = open(path, "rb")
        h = struct.unpack("<Q6I", self.f.read(32))
        assert h[0] == 0x31345948474E414A, "bad magic"
        self.version, n = h[1], h[5]
        self.t = {}
        for i in range(n):
            self.f.seek(4096 + i * 136)
            d = self.f.read(136)
            off, _, dt, nd, *shape = struct.unpack("<QQ6I", d[96:])
            self.t[d[:96].rstrip(b"\0").decode()] = (off, dt, shape[:nd])

    def get(self, name, e=None):
        off, dt, shape = self.t[name]
        t = np.dtype(PACK_DTYPES[dt])
        if e is not None:
            shape = shape[1:]
            off += e * int(np.prod(shape)) * t.itemsize
        self.f.seek(off)
        return np.frombuffer(self.f.read(int(np.prod(shape)) * t.itemsize), t).reshape(shape)


def check(src, out, tp):
    ranks = [Rank(f"{out}/rank{r}.hy41") for r in range(tp)]
    assert all(r.version == 2 for r in ranks)
    loc, n = N // tp, 0
    rates = {1: ("jt", 6, 6), 2: ("jt", 3, 5), 3: ("jh", 4, 3)}

    def same(a, b, what):
        nonlocal n
        assert np.array_equal(a, b), f"TP{tp} {what} differs"
        n += 1

    for layer, (dn, gu_x2, dn_rate) in rates.items():
        for e in FILLED:
            for proj in ("gate_proj", "up_proj"):
                s, p = f"model.layers.{layer}.mlp.experts.{proj}.", f"L{layer}.moe.{proj}."
                w = src.t[s + "jt_packed"][2][e]
                same(jt_states(w, K, gu_x2),
                     np.concatenate([jt_states(r.get(p + "jt_packed", e), K, gu_x2) for r in ranks]), p + "weights")
                same(src.t[s + "jt_scale"][2][e], np.concatenate([r.get(p + "jt_scale", e) for r in ranks]), p + "jt_scale")
                for r in ranks:
                    same(src.t[s + "jt_su"][2], r.get(f"L{layer}.moe.gate_proj.jt_su"), p + "jt_su")
                    assert f"L{layer}.moe.up_proj.jt_su" not in r.t
                    if layer == 2:
                        same(src.t[s + "jt_cs"][2][e], r.get("L2.moe.gate_proj.jt_cs", e), p + "jt_cs")
                        same(src.t[s + "jt_ocol"][2][e], r.get("L2.moe.gate_proj.jt_ocol", e), p + "jt_ocol")
                if layer == 2:
                    same(src.t[s + "jt_wout"][2][e], np.concatenate([r.get(p + "jt_wout", e) for r in ranks]), p + "jt_wout")
            s, p = f"model.layers.{layer}.mlp.experts.down_proj.", f"L{layer}.moe.down_proj."
            if dn == "jh":
                same(jh_codes(src.t[s + "tq2_packed"][2][e], K, dn_rate),
                     np.concatenate([jh_codes(r.get(p + "tq2_packed", e), loc, dn_rate) for r in ranks], 1), p + "weights")
                for r in ranks:
                    same(src.t[s + "tq2_scales"][2][e], r.get(p + "tq2_scales", e), p + "tq2_scales")
                continue
            same(jt_states(src.t[s + "jt_packed"][2][e], K, dn_rate),
                 np.concatenate([jt_states(r.get(p + "jt_packed", e), loc, dn_rate) for r in ranks], 1), p + "weights")
            same(src.t[s + "jt_su"][2], np.concatenate([r.get(p + "jt_su") for r in ranks]), p + "jt_su")
            for r in ranks:
                same(src.t[s + "jt_scale"][2][e], r.get(p + "jt_scale", e), p + "jt_scale")
            if layer == 2:
                same(src.t[s + "jt_cs"][2][e], np.concatenate([r.get(p + "jt_cs", e) for r in ranks]), p + "jt_cs")
                # Every outlier column belongs to exactly one rank, in the same slot
                got = np.stack([np.where(r.get(p + "jt_ocol", e) >= 0, r.get(p + "jt_ocol", e) + i * loc, -1)
                                for i, r in enumerate(ranks)])
                same(src.t[s + "jt_ocol"][2][e], got.max(0), p + "jt_ocol")
                assert ((got >= 0).sum(0) == 1).all()
                for r in ranks:
                    same(src.t[s + "jt_wout"][2][e], r.get(p + "jt_wout", e), p + "jt_wout")
    for r in ranks:
        assert not [t for t in r.t if t.startswith("L1.") and ("jt_ocol" in t or "jt_wout" in t)], "unused outliers kept"
        assert "L4.moe.exp_gu_w" in r.t and "L1.moe.exp_gu_w" not in r.t, "NVFP4 mix"
    print(f"TP{tp}: {n} comparisons equal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("packer")
    ap.add_argument("--tmp")
    a = ap.parse_args()
    d = tempfile.mkdtemp(prefix="hy41_pack_test_", dir=a.tmp)
    try:
        model_dir(f"{d}/model")
        os.makedirs(f"{d}/experts")

        def pack(tp, layout=None):
            out = f"{d}/tp{tp}"
            r = subprocess.run([a.packer, "--model", f"{d}/model", "--experts", f"{d}/experts", "--out", out,
                                "--tp", str(tp), "--threads", "4", "--skip-engram"], capture_output=True, text=True)
            return out, r

        src = build(f"{d}/experts/e.safetensors")
        for tp in (1, 2, 4):
            out, r = pack(tp)
            assert r.returncode == 0, r.stderr
            check(src, out, tp)
            shutil.rmtree(out)

        up = "model.layers.1.mlp.experts.up_proj."
        def signs(s): s.t[up + "jt_su"] = ("F32", [K], -s.t[up + "jt_su"][2])
        def missing(s): del s.t[up + "jt_scale"]
        def width(s): s.t[up + "jt_packed"] = ("U32", [E, N, 147], {})
        for mutate, want in ((signs, "jt_su"), (missing, "missing"), (width, "unexpected shape")):
            build(f"{d}/experts/e.safetensors", mutate)
            _, r = pack(1)
            assert r.returncode != 0 and want in r.stderr, f"{mutate.__name__} not refused: {r.stderr}"
            print(f"refused as it should ({mutate.__name__}): {r.stderr.strip().splitlines()[-1]}")
    finally:
        shutil.rmtree(d)
    print("PASS")


if __name__ == "__main__":
    sys.exit(main())
