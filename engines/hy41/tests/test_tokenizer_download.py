"""A cut tokenizer must fail startup instead of loading a partial vocabulary."""
from cpu_server import Server, TMP, EOS, run, write_tokenizer
import subprocess


def test_interrupted_download():
    path = TMP / "download.json"
    vocab = write_tokenizer(path, [("a", "b"), ("b", "a")])
    text = path.read_text()
    with Server([EOS], args=["--tokenizer", str(path)]) as s:
        s.post("/v1/completions", {"prompt": "ab"})
        assert s.prompts_file.read_text().split() == [str(vocab["ab"])]
    for cut in (text.index('"z":'), text.index('["b", "a"]'), len(text) - 1):
        path.write_text(text[:cut])
        s = Server([EOS], args=["--tokenizer", str(path)])
        try:
            assert s.proc.wait(timeout=2) != 0
        except subprocess.TimeoutExpired:
            raise AssertionError(f"server started with only {cut} of {len(text)} characters")
        finally:
            s.__exit__(None, None, None)


if __name__ == "__main__":
    run(globals())
