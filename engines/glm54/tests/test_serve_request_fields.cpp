// CPU check of glm54_serve: the request forms OpenAI clients send: content as a list of parts, null settings, the developer role.
// g++ -std=c++17 -O1 -Iengines/glm54/include engines/glm54/tests/test_serve_request_fields.cpp -o /tmp/t -lpthread && /tmp/t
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
int main() {
    {
        char path[] = "/tmp/glm54_cut_XXXXXX";
        ::close(::mkstemp(path));
        const std::string full = R"({"added_tokens":[],"model":{"vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"]]}})";
        HfBpeTokenizer probe;
        std::ofstream(path) << full << "\n";
        CHECK(probe.load(path) && probe.encode("ab") == std::vector<int32_t>{2}, "full tokenizer should merge ab");
        for (size_t n : {full.find(",\"b\""), full.find("},\"merges") + 1, full.size() - 5, full.size() - 1}) {
            std::ofstream(path) << full.substr(0, n);
            CHECK(!probe.load(path), "accepted tokenizer cut after %zu bytes", n);
        }
        ::unlink(path);
    }
    load_tokenizer();
    reply("ok");
    auto prompt = [](const std::string& body, const char* path = "/v1/chat/completions") {
        g_prompt.clear();
        post(path, body);
        return tok.decode(g_prompt);
    };
    std::string p = prompt(R"({"messages":[{"role":"developer","content":"BE BRIEF"},
        {"role":"user","content":[{"type":"text","text":"HEL\"LO] "},{"type":"image_url","image_url":{"url":"x","text":{"text":"no"}}},{"text":"WORLD","type":"text"}]}]})");
    CHECK(has(p, "<|system|>BE BRIEF<|user|>HEL\"LO] WORLD<|assistant|>"), "prompt was: %s", p.c_str());
    p = prompt(R"({"messages":[{"role":"user","content":[]},{"role":"assistant","content":null},{"role":"user","content":"plain"}]})");
    CHECK(has(p, "<|user|><|assistant|><|user|>plain<|assistant|>"), "prompt was: %s", p.c_str());

    p = prompt(R"({"model":null,"reasoning_effort":null,"max_tokens":null,"temperature":null,"top_p":null,"repetition_penalty":null,
        "seed":null,"enable_thinking":null,"tools":null,"stream":null,"messages":[{"role":"user","content":"HELLO"}]})");
    CHECK(has(p, "<|user|>HELLO<|assistant|><think>"), "null settings lost the messages: %s", p.c_str());
    CHECK(g_sp.max_tokens == 2048 && g_sp.temperature == 0.7f && g_sp.top_p == 0.95f && g_sp.repetition_penalty == 1.0f && g_sp.seed == 42,
          "null settings are not the defaults: max_tokens=%d temperature=%g", g_sp.max_tokens, g_sp.temperature);

    p = prompt(R"({"prompt":["Once"," upon"],"max_tokens":7})", "/v1/completions");
    CHECK(p == "Once upon" && g_sp.max_tokens == 7, "prompt list: '%s'", p.c_str());
    std::printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails != 0;
}
