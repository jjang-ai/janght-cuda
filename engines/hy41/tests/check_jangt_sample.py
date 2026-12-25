#!/usr/bin/env python3
"""Checks hy41_pack against a few real converted experts and the quant tool's own decoded weights.

    python3 tests/check_jangt_sample.py <hy41_pack> <sample dir> [--tmp DIR]

The sample dir holds one layer in the pack layout with fewer than 512 experts, and
decoded-f32.safetensors with `[model.layers.N.mlp.experts.]<projection>.weight` [experts, 1536, 1536]. The other experts are
filled with zeros, the layer is packed for 1x, 2x and 4x, and the experts read back from the ranks
are decoded here and compared with the quant tool's weights. CPU only, about 2 GB of temporary disk.
"""
import argparse
import glob
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

import test_janght_pack as tj

# step constants of hy41_janght.h: multiplier, then mean and 1/sd of the two outputs (F32 bit patterns)
RATES = {2: (590428815, 975997952, 973625856, 1066498029, 1066470590),
         3: (2124823417, 3104522240, 972209152, 1066498020, 1066437080),
         4: (636231159, 3137594880, 3158043328, 1066498050, 1066506414),
         5: (636231159, 3137594880, 3158043328, 1066498050, 1066506414),
         6: (668265263, 3089367040, 983143936, 1066498020, 1066489146)}


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        out = {}
        for name, i in hdr.items():
            if name == "__metadata__":
                continue
            f.seek(8 + n + i["data_offsets"][0])
            raw = f.read(i["data_offsets"][1] - i["data_offsets"][0])
            out[name] = (i["dtype"], np.frombuffer(raw, tj.DTYPES[i["dtype"]]).reshape(i["shape"]))
        return out


def hadamard(v, blk=128):
    v = v.reshape(v.shape[0], -1, blk).copy()
    step = 1
    while step < blk:
        a = v.reshape(v.shape[0], v.shape[1], -1, 2, step)
        v = np.stack([a[:, :, :, 0] + a[:, :, :, 1], a[:, :, :, 0] - a[:, :, :, 1]], 3).reshape(v.shape)
        step *= 2
    return v.reshape(v.shape[0], -1) / np.sqrt(blk)


def decode(packed, scale, su, x2):
    """Weights [rows, k] of one expert as the kernels see them"""
    mult, *c = RATES[x2]
    mu0, mu1, is0, is1 = np.array(c, np.uint32).view(np.float32).astype(np.float64)
    st = tj.jt_states(packed, len(su), x2)
    pat = ((st * np.uint64(mult)) & np.uint64(0x8FFF8FFF)).astype(np.uint32) | np.uint32(0x30003000)
    h = pat.copy().view(np.float16).reshape(*pat.shape, 2).astype(np.float64)
    z = np.stack([(h[..., 0] - mu0) * is0, (h[..., 1] - mu1) * is1], -1).reshape(len(packed), -1)
    return hadamard(z) * su[None, :] * scale[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("packer")
    ap.add_argument("sample")
    ap.add_argument("--tmp")
    a = ap.parse_args()
    want = {k.split("experts.")[-1]: v[1] for k, v in read_safetensors(f"{a.sample}/decoded-f32.safetensors").items()}
    src, layer, n_exp = tj.Source(0), None, None
    files = [f for f in sorted(glob.glob(f"{a.sample}/*.safetensors")) if not f.endswith("decoded-f32.safetensors")]
    for path in files:
        for name, (dt, arr) in read_safetensors(path).items():
            if ".mlp.experts." not in name or not name.rsplit(".", 1)[1].startswith("jt_"):
                continue
            layer = int(name.split("layers.")[1].split(".")[0])
            if name.endswith("jt_su"):
                src.add_flat(name, dt, arr)
            elif name.endswith("jt_ocol"):  # the missing experts must read "unused" too
                src.add_flat(name, dt, np.concatenate([arr, np.full([tj.E - len(arr), arr.shape[1]], -1, arr.dtype)]))
            else:
                n_exp = len(arr)
                src.t[name] = (dt, [tj.E, *arr.shape[1:]], dict(enumerate(arr)))
    assert layer is not None, "no JANGT tensors in the sample"
    print(f"layer {layer}, {n_exp} experts: " + ", ".join(sorted(n.split('experts.')[1] for n in src.t)))

    d = tempfile.mkdtemp(prefix="hy41_sample_", dir=a.tmp)
    ok = True
    try:
        tj.model_dir(f"{d}/model")
        os.makedirs(f"{d}/experts")
        src.write(f"{d}/experts/e.safetensors")
        for tp in (1, 2, 4):
            out = f"{d}/tp{tp}"
            r = subprocess.run([a.packer, "--model", f"{d}/model", "--experts", f"{d}/experts", "--out", out, "--tp",
                                str(tp), "--threads", "4", "--skip-engram"], capture_output=True, text=True)
            if r.returncode:
                print(r.stderr)
                return 1
            ranks = [tj.Rank(f"{out}/rank{i}.hy41") for i in range(tp)]
            for proj in ("gate_proj", "up_proj", "down_proj"):
                p = f"L{layer}.moe.{proj}."
                sp = f"L{layer}.moe.{'down_proj' if proj == 'down_proj' else 'gate_proj'}."  # up uses gate's signs
                worst = 0.0
                for e in range(n_exp):
                    parts = []
                    for k in ranks:
                        pk, su = k.get(p + "jt_packed", e), k.get(sp + "jt_su")
                        x2 = next(b for b in RATES if tj.jt_words(len(su), b) == pk.shape[1])
                        parts.append(decode(pk, k.get(p + "jt_scale", e), su, x2))
                    got = np.concatenate(parts, 1 if proj == "down_proj" else 0)
                    ref = want[f"{proj}.weight"][e].astype(np.float64)
                    assert np.any(ref), "the reference weights are all zero"
                    worst = max(worst, float(np.max(np.abs(got - ref)) / np.max(np.abs(ref))))
                good = worst < 1e-5
                ok &= good
                print(f"{tp}x {proj:9s} {x2 / 2} bit: largest difference {worst:.2e} of the largest weight  {'MATCH' if good else 'DIFFERENT'}")
            shutil.rmtree(out)
    finally:
        shutil.rmtree(d)
    print("ALL MATCH" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
