"""CPU only. Exercise the packer executable with a tiny embedding and output head."""
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def model(folder, value, *, file="model.safetensors", head_only=None):
    folder.mkdir(exist_ok=True)
    header, data = {}, bytearray()
    for name, shape in [("model.word_embeddings", [8, 128]), ("model.norm", [128]),
                        ("lm_head", [8, 128])]:
        if head_only is not None and (name == "lm_head") != head_only:
            continue
        start = len(data)
        data.extend(bytes([value, 63]) * (128 if len(shape) == 1 else 1024))
        header[name + ".weight"] = dict(dtype="BF16", shape=shape, data_offsets=[start, len(data)])
    raw = json.dumps(header).encode()
    (folder / file).write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (folder / "tokenizer.json").write_text(json.dumps({"version": value}))


def test_repack():
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        # Shrink only the dimensions in a private copy of the config.
        config = (ROOT / "include/ling33_config.h").read_text()
        for name, value in dict(kNumLayers=0, kFirstKDense=0, kHidden=128, kVocab=8).items():
            config, n = re.subn(r"(\b" + name + r"\s*=\s*)\d+;", rf"\g<1>{value};", config)
            assert n == 1
        (tmp / "ling33_config.h").write_text(config)
        exe = tmp / "pack"
        # Stop just after a successful rename into the pack directory.
        stop = tmp / "stop.cpp"
        stop.write_text("""
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
extern "C" int rename(const char* src, const char* dst) noexcept {
    const int rc = renameat(AT_FDCWD, src, AT_FDCWD, dst);
    const char* out = std::getenv("TEST_PACK_DIR");
    static int count = 0;
    if (!rc && out && std::filesystem::path(dst).parent_path() == out &&
        ++count == std::atoi(std::getenv("TEST_STOP_AFTER"))) std::raise(SIGKILL);
    return rc;
}
""")
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-I", str(tmp),
                        ROOT / "src/packer/ling33_pack.cpp", stop, "-o", exe], check=True)
        src = tmp / "src"
        for tp in (1, 2):
            out = tmp / str(tp)
            cmd = [exe, "--model", src, "--out", out, "--tp", str(tp)]
            model(src, 1)
            subprocess.run(cmd, check=True)
            saved = {p.name: p.read_bytes() for p in out.iterdir()}
            for rank in range(tp):
                assert struct.unpack_from("<II", saved[f"rank{rank}.ling33"], 12) == (rank, tp)
                single = tmp / f"single-{tp}-{rank}"
                subprocess.run([exe, "--model", src, "--out", single, "--rank", str(rank),
                                "--tp", str(tp)], check=True)
                assert {p.name: p.read_bytes() for p in single.glob("rank*.ling33")} == {
                    f"rank{rank}.ling33": saved[f"rank{rank}.ling33"]}
            model(src, 2)
            for bad in (str(tp), "-2", "-1", "0x", "4294967296"):
                result = subprocess.run(cmd + ["--rank", bad], capture_output=True)
                assert result.returncode and b"--rank" in result.stderr, (bad, result.stderr)
                assert {p.name: p.read_bytes() for p in out.iterdir()} == saved
            shard = src / "model.safetensors"
            shard.write_bytes(shard.read_bytes()[:-1])
            result = subprocess.run(cmd, capture_output=True)
            assert result.returncode and b"Short pread" in result.stderr, result.stderr
            for name, contents in saved.items():
                assert (out / name).read_bytes() == contents, name
            assert set(p.name for p in out.iterdir()) == set(saved)
            model(src, 2)
            subprocess.run(cmd, check=True)
            for name, contents in saved.items():
                assert (out / name).read_bytes() != contents, name

            # A new two-shard download still has a head from an older split.
            # Every tensor name exists once, but the indexed head is missing.
            first = "model-00001-of-00002.safetensors"
            second = "model-00002-of-00002.safetensors"
            old = "model-00003-of-00003.safetensors"
            shard.unlink()
            model(src, 1, file=old, head_only=True)
            model(src, 2, file=first, head_only=False)
            index = src / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {
                "model.word_embeddings.weight": first, "model.norm.weight": first, "lm_head.weight": second}}))
            good = {p.name: p.read_bytes() for p in out.iterdir()}
            result = subprocess.run(cmd, capture_output=True, text=True)
            assert result.returncode > 0 and second in result.stderr and "lm_head.weight" in result.stderr, result.stderr
            assert {p.name: p.read_bytes() for p in out.iterdir()} == good
            (src / old).unlink()
            model(src, 2, file=second, head_only=True)

            def check_pack(warn=False):
                (out / "rank0.ling33").unlink()
                result = subprocess.run(cmd, capture_output=True, text=True)
                assert result.returncode == 0, result.stderr
                if warn:
                    assert "WARNING" in result.stderr and index.name in result.stderr, result.stderr
                assert {p.name: p.read_bytes() for p in out.iterdir()} == good

            check_pack()
            # The body moved to another indexed shard. The head moved out,
            # but its indexed file is still present.
            (src / second).rename(src / "head.safetensors")
            (src / first).rename(src / second)
            check_pack()

            # The original index may survive a complete rename or a merge.
            (src / second).rename(src / "body.safetensors")
            check_pack()
            (src / "head.safetensors").unlink()
            (src / "body.safetensors").unlink()
            model(src, 2)
            check_pack()

            # An unreadable index is advisory. Keep packing from the shard headers.
            index.write_text('{"weight_map":')
            check_pack(warn=True)
            index.unlink()
            index.mkdir()
            check_pack(warn=True)
            index.rmdir()

            # The server reads sampling defaults from the pack on every start.
            settings = src / "generation_config.json"
            settings.write_text('{"temperature": 0.75}')
            subprocess.run(cmd, check=True)
            saved = {p.name: p.read_bytes() for p in out.iterdir()}
            assert saved[settings.name] == settings.read_bytes()
            model(src, 3)
            settings.unlink()
            result = subprocess.run(cmd, capture_output=True)
            assert result.returncode and b"generation_config.json" in result.stderr
            assert {p.name: p.read_bytes() for p in out.iterdir()} == saved
            settings.write_text('{"temperature": 0.25}')
            subprocess.run(cmd, check=True)
            assert (out / settings.name).read_bytes() == settings.read_bytes()

            # A complete set of rank files must never pair different runs.
            expected = {p.name: p.read_bytes() for p in out.iterdir()}
            for n in range(1, len(expected)):
                model(src, 2)
                settings.write_text('{"temperature": 0.75}')
                subprocess.run(cmd, check=True)
                old = (out / "rank0.ling33").read_bytes()
                model(src, 3)
                settings.write_text('{"temperature": 0.25}')
                env = dict(os.environ, TEST_PACK_DIR=str(out), TEST_STOP_AFTER=str(n))
                result = subprocess.run(cmd, env=env)
                assert result.returncode == -signal.SIGKILL, result.returncode
                assert not (out / "rank0.ling33").exists(), (tp, n)
                assert all(p.read_bytes() != old for p in out.rglob("*") if p.is_file()), "old rank left behind"
                subprocess.run(cmd, check=True)
                assert all((out / name).read_bytes() == data for name, data in expected.items())

            settings.unlink()


if __name__ == "__main__":
    test_repack()
