"""CPU-only: fake byte tokenizer + fake muse_server around the real front end."""
import http.client, json, os, socket, sys, threading, types, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SPECIAL = {"<|begin_of_text|>": 1000, "<|end_of_text|>": 1001, "<|start|>": 1002,
           "<|message|>": 1003, "<|eom|>": 1004, "<|eot|>": 1005}


class ByteTokenizer:
    bos_token_id, eos_token_id, unk_token_id = 1000, 1001, None

    @classmethod
    def from_pretrained(cls, _dir):
        return cls()

    def convert_tokens_to_ids(self, text):
        return SPECIAL.get(text)

    def apply_chat_template(self, messages, **_kw):
        return "hi"

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, skip_special_tokens=False):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


sys.modules.setdefault("transformers", types.SimpleNamespace(AutoTokenizer=ByteTokenizer))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import muse_http_server as front  # noqa: E402


class FrontEndCase(unittest.TestCase):
    TOKENS = []
    FINISH = True  # False: the backend process dies before the "done" line

    def setUp(self):
        case = self

        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                case.payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.end_headers()
                for t in case.TOKENS:
                    self.wfile.write(b'data: {"t":%d}\n\n' % t)
                if case.FINISH:
                    self.wfile.write(b'data: {"done":true}\n\ndata: [DONE]\n\n')

        self.backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
        self.front = ThreadingHTTPServer(("127.0.0.1", 0), front.MuseHTTPHandler)
        self.front.muse_state = front.MuseFrontendState(
            "", "muse", "127.0.0.1", self.backend.server_port, "", "medium", 0.0)
        front.MuseHTTPHandler.log_message = lambda *_a: None
        for s in (self.backend, self.front):
            s.daemon_threads = True
            threading.Thread(target=s.serve_forever, daemon=True).start()

    def tearDown(self):
        for s in (self.front, self.backend):
            s.shutdown()
            s.server_close()

    def post(self, path, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.front.server_port, timeout=5)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, resp.read().decode()
        finally:
            conn.close()

    def test_request_larger_than_32_mib_is_refused(self):
        with socket.create_connection(("127.0.0.1", self.front.server_port), 5) as c:
            c.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 300000000\r\n\r\n" + b" " * 100000)
            self.assertIn(b" 413 ", c.recv(100))

    @staticmethod
    def events(raw):
        return [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]


CHAT = {"messages": [{"role": "user", "content": "hi"}]}
PATHS = {"/v1/chat/completions": CHAT, "/v1/messages": CHAT, "/v1/completions": {"prompt": "hi"}}


class RequestParams(FrontEndCase):
    TOKENS = [SPECIAL["<|message|>"], *b"ok", SPECIAL["<|eot|>"]]

    def test_null_means_default(self):
        for path, body in PATHS.items():
            for key in ("top_p", "top_k", "min_p", "temperature", "seed", "max_tokens", "stop", "tools", "stream"):
                with self.subTest(path=path, key=key):
                    self.assertEqual(self.post(path, {**body, key: None})[0], 200)
                    self.assertEqual(self.payload["top_p"], 0.95)

    def test_bad_values_get_an_answer(self):
        for path, body in PATHS.items():
            for key in ("max_tokens", "temperature", "top_k"):
                with self.subTest(path=path, key=key):
                    self.assertEqual(self.post(path, {**body, key: "lots"})[0], 400)
            with self.subTest(path=path, body="not an object"):
                self.assertEqual(self.post(path, [body])[0], 400)

    def test_completions_prompt_forms(self):
        text = list(b"hi")
        for prompt, ids in (("hi", text), (["hi"], text), ([5, 6, 7], [5, 6, 7]), ([[5, 6, 7]], [5, 6, 7])):
            with self.subTest(prompt=prompt):
                self.assertEqual(self.post("/v1/completions", {"prompt": prompt})[0], 200)
                self.assertEqual(self.payload["prompt_tokens"], ids)
        for prompt in (["hi", "ho"], [[5, 6], [7]], [5, "ho"], []):
            with self.subTest(prompt=prompt):
                self.assertEqual(self.post("/v1/completions", {"prompt": prompt})[0], 400)

    def test_values_still_reach_the_backend(self):
        self.assertEqual(self.post("/v1/chat/completions", {**CHAT, "top_p": 0.5, "top_k": 7, "max_tokens": 9})[0], 200)
        self.assertEqual([self.payload[k] for k in ("top_p", "top_k", "max_tokens")], [0.5, 7, 9])

    def test_penalties(self):
        names = ("repetition_penalty", "presence_penalty", "frequency_penalty")
        for path, body in PATHS.items():
            with self.subTest(path=path):
                self.assertEqual(self.post(path, {**body, **dict(zip(names, (1.25, 0.5, -2)))})[0], 200)
                self.assertEqual([self.payload[k] for k in names], [1.25, 0.5, -2])
                self.assertEqual(self.post(path, {**body, "presence_penalty": None})[0], 200)
                self.assertFalse(set(names) & set(self.payload))
                self.assertEqual(self.post(path, {**body, "repetition_penalty": 0})[0], 200) # off, as before
                for key, bad in (("repetition_penalty", -1), ("repetition_penalty", 0.005), ("repetition_penalty", 101), ("repetition_penalty", 1e-40),
                                 ("repetition_penalty", "1.3"), ("presence_penalty", True), ("presence_penalty", 2.00000001), ("presence_penalty", 2.5),
                                 ("frequency_penalty", -3), ("frequency_penalty", "lots")):
                    status, raw = self.post(path, {**body, key: bad})
                    self.assertEqual(status, 400)
                    self.assertIn(key, raw)


if __name__ == "__main__":
    unittest.main()
