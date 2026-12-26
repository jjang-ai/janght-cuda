// CPU check of glm54_serve: the request forms OpenAI clients send: content as a list of parts, null settings, the developer role, tool calls in the history.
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
// Sends a request as it is, in pieces of `step` bytes.
static std::string send_raw(const std::string& r, size_t step) {
    int sv[2];
    ::socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    std::thread th([&] { handle_client(sv[0], nullptr, tok, eng_mu, "m"); });
    for (size_t i = 0; i < r.size(); i += step) {
        ::send(sv[1], r.data() + i, std::min(step, r.size() - i), MSG_NOSIGNAL);
        if (step < r.size()) ::usleep(500);
    }
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = ::recv(sv[1], buf, sizeof(buf), 0)) > 0;) out.append(buf, static_cast<size_t>(n));
    th.join();
    ::close(sv[1]);
    return out;
}
int main() {
    load_tokenizer();
    reply("abc");
    for (bool stream : {false, true}) {
        const std::string start = stream ? R"({"stream":true,)" : "{";
        auto r = post("/v1/responses", start + R"("input":"go","max_output_tokens":2})");
        CHECK(has(r, R"("status":"incomplete")") && has(r, R"("output_text":"ab")"), "expected a partial reply");
        CHECK(has(r, R"("incomplete_details":{"reason":"max_output_tokens"})"), "missing output limit reason");
        if (stream) {
            CHECK(has(r, "event: response.incomplete\n") && has(r, R"("type":"response.incomplete")") &&
                  !has(r, "response.completed"), "length cut announced as completed");
        }
        for (auto tail : {R"("input":"go","max_output_tokens":4})", R"("input":"go","stop":"b","max_output_tokens":2})"}) {
            r = post("/v1/responses", start + tail);
            CHECK(has(r, R"("status":"completed")") && !has(r, "max_output_tokens"), "normal stop called incomplete");
            if (stream) CHECK(has(r, "event: response.completed\n"), "normal stop missing completion event");
        }
    }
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

    // The body arrives whatever the case of the header names, and also in chunks.
    const std::string b = R"({"messages":[{"role":"user","content":"HELLO THERE"}]})";
    const std::string post_line = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n";
    for (const char* name : {"Content-length", "CONTENT-LENGTH", "content-length"}) {
        send_raw(post_line + name + ": " + std::to_string(b.size()) + "\r\n\r\n" + b, 1000);
        CHECK(has(tok.decode(g_prompt), "<|user|>HELLO THERE<|assistant|>"), "%s: prompt was: %s", name, tok.decode(g_prompt).c_str());
        g_prompt.clear();
    }
    char first[16];
    std::snprintf(first, sizeof(first), "%zx", b.size() - 5);
    const std::string chunks = std::string(first) + ";x=1\r\n" + b.substr(0, b.size() - 5) + "\r\n5\r\n" + b.substr(b.size() - 5) + "\r\n0\r\n";
    for (const std::string& end : {std::string("\r\n"), std::string("Trailer: 1\r\n\r\n")}) {
        for (size_t step : {1000, 7, 1}) {
            send_raw(post_line + "Transfer-Encoding: chunked\r\n\r\n" + chunks + end, step);
            CHECK(has(tok.decode(g_prompt), "<|user|>HELLO THERE<|assistant|>"), "chunks, %zu bytes at a time: prompt was: %s", step, tok.decode(g_prompt).c_str());
            g_prompt.clear();
        }
    }
    for (const char* bad : {"zz\r\n\r\n", "\r\n\r\n", "ffffffffffffffff\r\nab\r\n"}) {
        CHECK(send_raw(post_line + "Transfer-Encoding: chunked\r\n\r\n" + bad, 1000).empty() && g_prompt.empty(), "broken chunks were answered");
    }

    p = prompt(R"({"model":null,"reasoning_effort":null,"max_tokens":null,"temperature":null,"top_p":null,"repetition_penalty":null,
        "seed":null,"enable_thinking":null,"tools":null,"stream":null,"messages":[{"role":"user","content":"HELLO"}]})");
    CHECK(has(p, "<|user|>HELLO<|assistant|><think>"), "null settings lost the messages: %s", p.c_str());
    CHECK(g_sp.max_tokens == 2048 && g_sp.temperature == 0.7f && g_sp.top_p == 0.95f && g_sp.repetition_penalty == 1.0f && g_sp.seed == 42,
          "null settings are not the defaults: max_tokens=%d temperature=%g", g_sp.max_tokens, g_sp.temperature);

    // The usual ways to turn thinking off or on.
    for (const char* f : {R"("enable_thinking":false)", R"("enable_thinking":false,"reasoning_effort":"low")", R"("reasoning_effort":"none")", R"("chat_template_kwargs":{"enable_thinking":false})"}) {
        p = prompt(std::string("{") + f + R"(,"messages":[{"role":"user","content":"HELLO"}]})");
        CHECK(has(p, "<|assistant|><think></think>"), "%s did not turn thinking off: %s", f, p.c_str());
    }
    for (const char* f : {R"("reasoning_effort":"low")", R"("chat_template_kwargs":{"enable_thinking":true})", R"("chat_template_kwargs":{})", R"("chat_template_kwargs":7)"}) {
        p = prompt(std::string("{") + f + R"(,"messages":[{"role":"user","content":"HELLO"}]})");
        CHECK(has(p, "<|user|>HELLO<|assistant|><think>") && !has(p, "</think>"), "%s turned thinking off: %s", f, p.c_str());
    }

    p = prompt(R"({"prompt":["Once"," upon"],"max_tokens":7})", "/v1/completions");
    CHECK(p == "Once upon" && g_sp.max_tokens == 7, "prompt list: '%s'", p.c_str());

    // The model's own tool calls stay in the history, before their results.
    const std::string turn = "<|assistant|>Looking.<tool_call>read<arg_key>path</arg_key><arg_value>a \"b\"</arg_value><arg_key>n</arg_key>"
        "<arg_value>5</arg_value></tool_call><tool_call>ls</tool_call><|observation|><tool_response>AAA</tool_response>"
        "<|observation|><tool_response>BBB</tool_response>";
    p = prompt(R"({"messages":[{"role":"user","content":"go"},{"role":"assistant","tool_calls":[
        {"id":"c1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a \\\"b\\\"\",\"n\":5}"}},
        {"id":"c2","type":"function","function":{"name":"ls","arguments":"{}"}}],"content":"Looking."},
        {"role":"tool","tool_call_id":"c1","content":"AAA"},{"role":"tool","tool_call_id":"c2","content":"BBB"}]})");
    CHECK(has(p, "<|user|>go" + turn + "<|assistant|>"), "chat history was: %s", p.c_str());
    p = prompt(R"({"messages":[{"role":"user","content":"go"},{"role":"assistant","content":[{"type":"text","text":"Looking."},
        {"type":"tool_use","id":"c1","name":"read","input":{"path":"a \"b\"","n":5}},{"type":"tool_use","id":"c2","name":"ls","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"AAA"},
        {"type":"tool_result","tool_use_id":"c2","content":[{"type":"text","text":"BBB"}]},{"type":"text","text":"NOW STOP"}]}]})", "/v1/messages");
    CHECK(has(p, "<|user|>go" + turn + "<|user|>NOW STOP<|assistant|>"), "messages history was: %s", p.c_str());
    p = prompt(R"({"input":[{"role":"user","content":"go"},{"type":"reasoning","summary":[]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Looking."}]},
        {"type":"function_call","call_id":"c1","name":"read","arguments":"{\"path\":\"a \\\"b\\\"\",\"n\":5}"},
        {"type":"function_call","call_id":"c2","name":"ls","arguments":"{}"},
        {"type":"function_call_output","call_id":"c1","output":"AAA"},{"type":"function_call_output","call_id":"c2","output":"BBB"}]})", "/v1/responses");
    CHECK(has(p, "<|user|>go" + turn + "<|assistant|>"), "responses history was: %s", p.c_str());

    // The same when the server keeps the conversation.
    for (const char* stream : {"false", "true"}) {
        reply("Looking.<tool_call>ls<arg_key>d</arg_key><arg_value>/x</arg_value></tool_call>");
        const std::string first = post("/v1/responses", std::string(R"({"input":"go","stream":)") + stream + "}");
        const size_t at = first.find("\"id\":\"resp_") + 5;
        p = prompt("{\"previous_response_id\":" + first.substr(at, first.find('"', at + 1) + 1 - at) +
                   R"(,"input":[{"type":"function_call_output","call_id":"c","output":"AAA"}]})", "/v1/responses");
        CHECK(has(p, "<|user|>go<|assistant|>Looking.<tool_call>ls<arg_key>d</arg_key><arg_value>/x</arg_value></tool_call><|observation|>"
                     "<tool_response>AAA</tool_response>"), "stored history (stream %s) was: %s", stream, p.c_str());
    }

    for (const char* path : {"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"}) {
        const std::string text = R"("messages":[{"role":"user","content":"x"}],"prompt":"x","input":"x")";
        post(path, "{\"repetition_penalty\":1.25,\"presence_penalty\":0.5,\"frequency_penalty\":-2," + text + "}");
        CHECK(g_sp.repetition_penalty == 1.25f && g_sp.presence_penalty == 0.5f && g_sp.frequency_penalty == -2.0f, "%s lost a penalty", path);
        post(path, "{\"presence_penalty\":null," + text + "}");
        CHECK(g_sp.repetition_penalty == 1.0f && g_sp.presence_penalty == 0.0f && g_sp.frequency_penalty == 0.0f, "%s: penalties are not off by default", path);
        CHECK(has(post(path, "{\"repetition_penalty\":0," + text + "}"), "200 OK") && g_sp.repetition_penalty == 0.0f, "%s: 0 is no longer passed on", path);
        for (const char* bad : {"\"presence_penalty\":2.5", "\"presence_penalty\":2.00000001", "\"presence_penalty\":true", "\"frequency_penalty\":-3",
                                "\"repetition_penalty\":\"1.3\"", "\"repetition_penalty\":-1", "\"repetition_penalty\":0.005", "\"repetition_penalty\":1e-40", "\"repetition_penalty\":101"})
            CHECK(has(post(path, std::string("{") + bad + "," + text + "}"), "400 Bad Request"), "%s took %s", path, bad);
    }
    std::printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails != 0;
}
