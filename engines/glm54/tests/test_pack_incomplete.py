"""CPU check of glm54_pack: a damaged checkpoint must not leave a rank file that the loader accepts.

Builds the packer with g++ and feeds it a tiny made-up checkpoint. The rank files are sparse, so they take little disk.
Run: python3 engines/glm54/tests/test_pack_incomplete.py
"""
import json, struct, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = 6144
NORM = "model.language_model.norm.weight"
GATES = ["loop_region_gate_1_0.weight", "loop_region_gate_1_1.weight"]
fails = 0

def check(ok, what):
    global fails
    if not ok:
        fails += 1
        print("FAIL:", what)

def shard(path, names, cut=0):
    n = HIDDEN * 2
    hdr = json.dumps({k: {"dtype": "BF16", "shape": [HIDDEN], "data_offsets": [i * n, (i + 1) * n]} for i, k in enumerate(names)}).encode()
    data = struct.pack("<Q", len(hdr)) + hdr + b"\x80\x3f" * (HIDDEN * len(names))
    path.write_bytes(data[:len(data) - cut])

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    exe = d / "glm54_pack"
    subprocess.run(["g++", "-std=c++17", "-O1", f"-I{ROOT}/include", str(ROOT / "src/packer/glm54_pack.cpp"), "-o", str(exe), "-lpthread"], check=True)

    def pack(*args):
        p = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def model(name, second, cut=0, shard2=None):
        m = d / name
        m.mkdir()
        shard(m / "a.safetensors", [NORM])
        shard(m / "b.safetensors", shard2 or second, cut)
        (m / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {NORM: "a.safetensors", **{k: "b.safetensors" for k in second}}}))
        rc, log = pack("--model-dir", m, "--out-dir", d / (name + "_out"), "--rank", 1, "--threads", 2)
        out = d / (name + "_out") / "rank1.glm54"
        with open(out, "rb") as f:
            magic = f.read(8)
        out.unlink()
        return rc, any(magic), log

    rc, valid, log = model("good", GATES)
    check(rc == 0 and valid, f"a good checkpoint: rc={rc} header={valid}\n{log}")
    rc, valid, log = model("cut", GATES, cut=1000)
    check(rc != 0 and not valid, f"a shard 1000 bytes short: rc={rc} header={valid}")
    rc, valid, log = model("missing", GATES, shard2=GATES[:1])
    check(rc != 0 and not valid, f"a tensor of the index is in no shard: rc={rc} header={valid}")

    # A stale copy of the norm in shard b cannot stand in for the missing second gate.
    rc, valid, log = model("duplicate", GATES, shard2=[GATES[0], NORM])
    check(rc != 0 and not valid, f"a duplicate masked a missing gate: rc={rc} header={valid}")
    rc, valid, log = model("extra", GATES, shard2=[*GATES, NORM])
    check(rc == 0 and valid, f"all indexed tensors present: rc={rc} header={valid}")

    rc, log = pack("--model", d / "good", "--out-dir", d / "x")
    check(rc != 0 and "--model " in log, "an unknown option is not named")
print(f"{fails} failed" if fails else "all passed")
sys.exit(fails != 0)
