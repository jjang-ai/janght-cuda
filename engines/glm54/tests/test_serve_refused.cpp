// CPU check of glm54_serve: a request the engine turns down is answered with an error, not with an empty reply.
// g++ -std=c++17 -O1 -Iengines/glm54/include engines/glm54/tests/test_serve_refused.cpp -o /tmp/t -lpthread && /tmp/t
#define main glm54_serve_main
#include "../serve/glm54_serve.cpp"
#undef main

// Stand-in engine: remembers the prompt and settings and replays g_reply, one token at a time.
static std::vector<int32_t> g_reply, g_prompt;
static glm54_sample_params_t g_sp;
static int g_rc = 0, g_token_ms = 0, g_term_at = 0;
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
        if (gen == g_term_at) ::raise(SIGTERM);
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
// One write can contain several events. Count the JSON objects in wire order.
static void check_sequence(const std::string& out, const std::string& terminal) {
    using namespace glm54::json_fsm::detail;
    size_t next = 0;
    std::istringstream lines(out);
    std::string line, last;
    while (std::getline(lines, line)) {
        if (line.compare(0, 7, "event: ") != 0) continue;
        last = line.substr(7);
        if (!next) CHECK(last == "response.created", "first event: %s", last.c_str());
        JsonValue event;
        CHECK(std::getline(lines, line) && line.compare(0, 6, "data: ") == 0 &&
              JsonParser(line.substr(6)).parse(event), "bad event: %s", last.c_str());
        const auto* number = event.find("sequence_number");
        CHECK(number && number->kind == JsonValue::kNumber && number->sval == std::to_string(next),
              "%s expected sequence number %zu", last.c_str(), next);
        ++next;
    }
    CHECK(next >= 2 && last == terminal, "expected last event %s, got %s", terminal.c_str(), last.c_str());
}

int main() {
    load_tokenizer();
    reply("ok");
    for (const std::string path : {"/v1/chat/completions", "/v1/messages", "/v1/responses"}) {
        const std::string key = path == "/v1/responses" ? "input" : "messages";
        const std::string user = R"({"role":"user","content":"go"})";
        const std::string other = R"({"role":"other","content":"keep this"})";
        for (const char* stream : {"false", "true"}) {
            for (const auto& messages : {other, user + "," + other + "," + user}) {
                g_prompt.clear();
                auto r = post(path, "{\"" + key + "\":[" + messages + "],\"stream\":" + stream + "}");
                CHECK(has(r, "400 Bad Request") && has(r, "role") && g_prompt.empty(), "dropped a message on %s", path.c_str());
            }
        }
        for (const char* role : {"", R"(,"role":null)", R"(,"role":"user")", R"(,"role":"developer")"}) {
            g_prompt.clear();
            auto r = post(path, "{\"" + key + "\":[{\"content\":\"start\"" + role + "}," + user + "]}");
            CHECK(has(r, "200 OK") && has(tok.decode(g_prompt), "<|user|>go"), "lost user message on %s", path.c_str());
        }
    }
    const std::string responses = "/v1/responses";
    const std::string start = R"({"stream":true,"input":"hi")";
    check_sequence(post(responses, start + "}"), "response.completed");
    check_sequence(post(responses, start + R"(,"max_output_tokens":1})"), "response.incomplete");
    CHECK(!has(post(responses, R"({"input":"hi"})"), "sequence_number"), "number on a whole response");
    reply("plan</think>Checking.<tool_call>read</tool_call><tool_call>list</tool_call>");
    const auto tools = post(responses, start + R"(,"enable_thinking":true,"tools":[
        {"type":"function","name":"read"},{"type":"function","name":"list"}]})");
    CHECK(has(tools, "event: response.reasoning_summary_text.delta") &&
          has(tools, "event: response.function_call_arguments.done"), "missing reasoning or call");
    check_sequence(tools, "response.completed");
    reply("ok");

    const std::string msg = R"("max_tokens":2147483647,"enable_thinking":false,"messages":[{"role":"user","content":"hi"}])";
    for (int rc : {-2, -1}) {
        g_rc = rc;
        check_sequence(post(responses, start + "}"), "error");
        std::string r = post("/v1/chat/completions", "{" + msg + "}");
        CHECK(has(r, rc == -2 ? "HTTP/1.1 400" : "HTTP/1.1 500") && has(r, "\"error\""), "rc=%d: %s", rc, r.c_str());
        r = post("/v1/chat/completions", "{\"stream\":true," + msg + "}");
        CHECK(has(r, "data: {\"error\"") && has(r, "data: [DONE]"), "rc=%d stream: %s", rc, r.c_str());
    }
    g_rc = 0;
    CHECK(has(post("/v1/chat/completions", "{" + msg + "}"), "\"content\":\"ok\""), "a good request no longer works");

    for (const std::string path : {"/v1/chat/completions", "/v1/completions"}) {
        for (const std::string stream : {"", R"("stream":true,)"}) {
            const auto body = (path == "/v1/completions" ? R"("prompt":"hi")" : msg) + "}";
            for (const char* n : {"2", "0", "\"1\"", "true", "1.5"}) {
                g_prompt.clear();
                const auto r = post(path, "{" + stream + "\"n\":" + n + "," + body);
                CHECK(has(r, "HTTP/1.1 400") && has(r, "Only n=1 is supported") && g_prompt.empty(),
                      "%s n=%s: %s", path.c_str(), n, r.c_str());
            }
            for (const char* opt : {"", R"("n":1,)", R"("n":null,)"}) {
                const auto r = post(path, "{" + stream + opt + body);
                CHECK(has(r, "HTTP/1.1 200") && has(r, R"("index":0)") && has(r, R"("finish_reason":"stop")"),
                      "%s %s: %s", path.c_str(), opt, r.c_str());
            }
        }
    }

    // Signal at a known token, after the stream has sent some text.
    ::signal(SIGTERM, sig_handler);
    for (const std::string path : {"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"}) {
        const std::string input = path == "/v1/completions" ? R"("prompt":"hi")" :
                                  path == "/v1/responses" ? R"("input":"hi")" :
                                  R"("messages":[{"role":"user","content":"hi"}])";
        for (bool stream : {false, true}) {
            const auto body = (stream ? R"({"stream":true,)" : "{") + input + "}";
            reply("</think>OK!");
            g_term_at = static_cast<int>(g_reply.size()) - 2;
            const auto out = post(path, body);
            g_stop.store(false);
            if (stream && path == responses) check_sequence(out, "error");
            CHECK(has(out, R"("error":{)") && has(out, "server_shutdown") &&
                  (stream ? has(out, "event: error\ndata: ") && has(out, R"("O")") : has(out, "HTTP/1.1 503 ")),
                  "%s stream=%d lost shutdown error: %s", path.c_str(), stream, out.c_str());
            for (auto done : {"[DONE]", "message_stop", "response.completed", "response.incomplete", R"("finish_reason":")"})
                CHECK(!has(out, done), "%s stream=%d ended with %s", path.c_str(), stream, done);

            // A signal on the final token did not cut off this reply.
            g_term_at = static_cast<int>(g_reply.size());
            const auto complete = post(path, body);
            g_stop.store(false);
            const auto done = path == "/v1/messages" ? "message_stop" :
                              path == "/v1/responses" ? "response.completed" : "[DONE]";
            CHECK(has(complete, "200 OK") && has(complete, stream ? done : "OK!") && !has(complete, R"("error":{)"),
                  "%s stream=%d: lost completed reply", path.c_str(), stream);
        }
    }

    std::printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails != 0;
}
