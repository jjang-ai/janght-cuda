// CPU check of glm54_serve: a character whose bytes come in separate tokens must reach the client whole.
// g++ -std=c++17 -O1 -Iengines/glm54/include engines/glm54/tests/test_serve_utf8.cpp -o /tmp/t -lpthread && /tmp/t
#define main glm54_serve_main
#include "../serve/glm54_serve.cpp"
#undef main

// Stand-in engine: remembers the prompt and settings and replays g_reply, one token at a time.
static std::vector<int32_t> g_reply, g_prompt;
static glm54_sample_params_t g_sp;
static int g_rc = 0, g_token_ms = 0;
extern "C" {
int glm54_engine_open(const glm54_config_t*, glm54_engine_t** out) { *out = reinterpret_cast<glm54_engine_t*>(&g_rc); return 0; }
void glm54_engine_close(glm54_engine_t*) {}
int glm54_engine_generate(glm54_engine_t*, const int32_t* p, size_t n, const glm54_sample_params_t* sp,
                          glm54_token_cb_t cb, void* u, glm54_gen_stats_t* st) {
    g_prompt.assign(p, p + n);
    g_sp = *sp;
    if (g_rc) return g_rc;
    int gen = 0;
    for (int32_t t : g_reply) {
        if (g_token_ms) ::usleep(g_token_ms * 1000);
        ++gen;
        const bool fin = glm54::is_eos_token(t) || gen >= sp->max_tokens;
        if (cb(t, fin, u) || fin) break;
    }
    st->prompt_tokens = static_cast<uint32_t>(n);
    st->generated_tokens = static_cast<uint32_t>(gen);
    return 0;
}
}

using namespace glm54::serve;
static HfBpeTokenizer tok;
static std::mutex eng_mu;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); } } while (0)

// A tokenizer with one token per byte plus the GLM markers.
static void load_tokenizer() {
    std::string vocab, added;
    int extra = 256, id = 300;
    for (int b = 0; b < 256; ++b) {
        const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b != 173);
        std::string u;
        append_utf8(u, static_cast<uint32_t>(keep ? b : extra++));
        vocab += (b ? ",\"" : "\"") + json_escape(u) + "\":" + std::to_string(b);
    }
    for (const char* s : {"[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>",
                          "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"}) {
        const bool special = s[0] == '[' || s[1] == '|' || s[1] == 's';
        added += "{\"id\":" + std::to_string(id++) + ",\"content\":\"" + s + "\",\"special\":" + (special ? "true" : "false") + "},";
    }
    added += "{\"id\":" + std::to_string(glm54::kEosTokenIds[0]) + ",\"content\":\"<|endoftext|>\",\"special\":true}";
    char path[] = "/tmp/glm54_tok_XXXXXX";
    ::close(::mkstemp(path));
    std::ofstream(path) << "{\"added_tokens\":[" << added << "],\"model\":{\"vocab\":{" << vocab << "},\"merges\":[]}}";
    CHECK(tok.load(path), "tokenizer did not load");
    ::unlink(path);
}
[[maybe_unused]] static void reply(const std::string& s, bool eos = true) {
    g_reply = tok.encode(s);
    if (eos) g_reply.push_back(glm54::kEosTokenIds[0]);
}
[[maybe_unused]] static std::string post(const std::string& path, const std::string& body) {
    int sv[2];
    ::socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    std::thread th([&] { handle_client(sv[0], nullptr, tok, eng_mu, "m"); });
    const std::string r = "POST " + path + " HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    ::send(sv[1], r.data(), r.size(), 0);
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = ::recv(sv[1], buf, sizeof(buf), 0)) > 0;) out.append(buf, static_cast<size_t>(n));
    th.join();
    ::close(sv[1]);
    return out;
}
[[maybe_unused]] static bool has(const std::string& s, const std::string& w) { return s.find(w) != std::string::npos; }
// All text of one delta field, unescaped and joined.
[[maybe_unused]] static std::string joined(const std::string& s, const std::string& key) {
    std::string out, part;
    for (size_t p = 0; (p = s.find("\"" + key + "\":\"", p)) != std::string::npos;) {
        p += key.size() + 3;
        if (parse_jstr(s, p, part)) out += part;
    }
    return out;
}
static bool valid(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (n == 0 || i + n > s.size()) return false;
        for (size_t k = 1; k < n; ++k) if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
        i += n;
    }
    return true;
}
int main() {
    load_tokenizer(); // one token per byte: every character below is split
    const std::string text = "caf\u00e9 \u4f60\u597d \U0001F600!";
    const char* body = R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})";
    reply(text + "</think>" + text);
    std::string out = post("/v1/chat/completions", body);
    CHECK(valid(out), "chat stream is not UTF-8");
    CHECK(joined(out, "reasoning_content") == text && joined(out, "content") == text, "chat text changed: %s", joined(out, "content").c_str());
    for (size_t p = 0; (p = out.find("data: ", p)) != std::string::npos; ++p) {
        CHECK(valid(out.substr(p, out.find("\n\n", p) - p)), "event with half a character");
    }
    reply(text);
    out = post("/v1/completions", R"({"stream":true,"prompt":"a"})");
    CHECK(valid(out) && joined(out, "text") == text, "completion stream changed");
    // Seven bytes are held back to recognize a split </think>. The cut may fall inside a character.
    const std::string thought = text + "123456789";
    reply(thought + "</think>done");
    out = post("/v1/responses", R"({"stream":true,"input":"hi","reasoning":{"effort":"high"}})");
    CHECK(valid(out), "Responses reasoning stream split a character");
    CHECK(joined(out, "delta") == thought + "done", "Responses reasoning or answer changed");
    out = post("/v1/messages", R"({"stream":true,"max_tokens":100,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hi"}]})");
    CHECK(valid(out), "Messages thinking stream split a character");
    CHECK(joined(out, "thinking") == thought && joined(out, "text") == "done", "Messages thinking or answer changed");


    // Cut by max_tokens in the middle of a character: still valid JSON, streamed or not.
    reply("\u4f60\u597d", false);
    for (const char* b : {R"({"stream":true,"prompt":"a","max_tokens":4})", R"({"prompt":"a","max_tokens":4})"}) {
        out = post("/v1/completions", b);
        CHECK(valid(out) && joined(out, "text") == "\u4f60\uFFFD", "cut reply: %s", joined(out, "text").c_str());
    }
    std::printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails != 0;
}
