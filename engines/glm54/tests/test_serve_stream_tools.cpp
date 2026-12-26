// CPU check of glm54_serve: a streamed reply reports tool calls and finish_reason like a plain one.
// g++ -std=c++17 -O1 -Iengines/glm54/include engines/glm54/tests/test_serve_stream_tools.cpp -o /tmp/t -lpthread && /tmp/t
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
    load_tokenizer(); // one token per byte, one per marker
    const std::string call = "<tool_call>read<arg_key>path</arg_key><arg_value>a \"b\"\n</arg_value></tool_call>";
    const std::string ask = R"("messages":[{"role":"user","content":"hi"}]})";
    const std::string stream = R"({"stream":true,)" + ask;

    reply("plan</think>Looking." + call + call);
    std::string out = post("/v1/chat/completions", stream);
    CHECK(joined(out, "reasoning_content") == "plan" && joined(out, "content") == "Looking.", "text was: %s", joined(out, "content").c_str());
    CHECK(joined(out, "name") == "readread", "tool names: %s", joined(out, "name").c_str());
    const std::string args = "{\"path\":\"a \\\"b\\\"\\n\"}";
    CHECK(joined(out, "arguments") == args + args, "arguments: %s", joined(out, "arguments").c_str());
    CHECK(has(out, "\"index\":0,\"id\"") && has(out, "\"index\":1,\"id\""), "calls are not numbered");
    CHECK(has(out, "\"finish_reason\":\"tool_calls\""), "finish_reason is not tool_calls");
    const std::string plain = post("/v1/chat/completions", "{" + ask);
    CHECK(joined(plain, "arguments") == args + args && has(plain, "\"finish_reason\":\"tool_calls\""), "plain reply changed");

    reply("</think>if a < b: <tool> <tool_call"); // looks like a call but is not
    out = post("/v1/chat/completions", stream);
    CHECK(joined(out, "content") == "if a < b: <tool> <tool_call" && has(out, "\"finish_reason\":\"stop\""), "text lost: %s", joined(out, "content").c_str());
    reply("</think>x<tool_call>read<arg_key>"); // never finished
    out = post("/v1/chat/completions", stream);
    CHECK(joined(out, "content") == "x<tool_call>read<arg_key>", "unfinished call lost: %s", joined(out, "content").c_str());

    // Arguments get the JSON type the tool's schema asks for; text stays text, also when it looks like a number.
    const std::string props = R"({"type":"object","properties":{"n":{"type":"integer"},"all":{"type":"boolean"},
        "opt":{"anyOf":[{"type":"number"},{"type":"null"}]},"list":{"type":"array","items":{"type":"string"}},
        "ref":{"$ref":"#/$defs/P"},"text":{"$ref":"#/$defs/T"},"lost":{"$ref":"#/$defs/X"},"loop":{"$ref":"#/$defs/L"},
        "word":{"enum":["{}","[1]"]},"pick":{"enum":[1,2]},"all1":{"allOf":[{"$ref":"#/$defs/P"}]},"free":{"description":"d"},"zip":{"type":"string"},"sn":{"type":["string","null"]},"bad":{"type":"integer"}},
        "$defs":{"P":{"type":"object"},"T":{"type":"string"},"L":{"$ref":"#/$defs/L"}}})";
    const char* kv[][2] = {{"n", "5"}, {"all", "true"}, {"opt", "null"}, {"list", "[\"a\", \"b\"]"}, {"ref", "{\"x\":1}"},
                           {"text", "{\"a\":1}"}, {"lost", "[1]"}, {"loop", "[1]"}, {"word", "{}"}, {"pick", "2"}, {"all1", "{}"}, {"free", "[1]"},
                           {"zip", "02139"}, {"zip", "7"}, {"sn", "null"}, {"bad", "05 x"}, {"unknown", "1"}};
    std::string typed = "<tool_call>f";
    for (const auto& a : kv) typed += std::string("<arg_key>") + a[0] + "</arg_key><arg_value>" + a[1] + "</arg_value>";
    const std::string want = R"({"n":5,"all":true,"opt":null,"list":["a", "b"],"ref":{"x":1},"text":"{\"a\":1}","lost":"[1]","loop":"[1]","word":"{}","pick":2,"all1":{},"free":[1],"zip":"02139","zip":"7","sn":null,"bad":"05 x","unknown":"1"})";
    const std::string oai = R"("tools":[{"type":"function","function":{"name":"g","parameters":{}}},{"type":"function","function":{"name":"f","parameters":)" + props + "}}],";
    const std::string resp = R"({"input":"hi","tools":[{"type":"function","name":"f","parameters":)" + props + "}]";
    const std::string anth = R"("enable_thinking":true,"tools":[{"name":"f","input_schema":)" + props + "}],";
    for (const char* s : {"", "\"stream\":true,", "\"stop\":\"ZZ\","}) {
        reply("</think>" + typed + "</tool_call>");
        out = post("/v1/chat/completions", "{" + (s + oai) + ask);
        CHECK(joined(out, "arguments") == want, "chat %s arguments: %s", s, joined(out, "arguments").c_str());
        out = post("/v1/messages", "{" + (s + anth) + ask);
        CHECK(has(out, "\"input\":" + want) || joined(out, "partial_json") == want, "messages %s input: %s", s, out.c_str());
        reply(typed + "</tool_call>");
        out = post("/v1/responses", resp + (*s ? "," + std::string(s, std::strlen(s) - 1) : "") + "}");
        CHECK(has(joined(out, "arguments"), want), "responses %s arguments: %s", s, joined(out, "arguments").c_str());
    }

    reply("abcdef", false);
    for (const char* b : {R"({"stream":true,"prompt":"a","max_tokens":3})", R"({"stream":true,"max_tokens":3,"messages":[]})"}) {
        out = post(has(b, "prompt") ? "/v1/completions" : "/v1/chat/completions", b);
        CHECK(has(out, "\"finish_reason\":\"length\"") && !has(out, "\"finish_reason\":\"stop\""), "cut reply is not marked as length");
    }

    // /v1/responses: calls are items of their own, never answer text.
    auto deltas = [&](const char* type) {
        std::string all, part;
        const std::string ev = std::string("event: ") + type + "\n";
        for (size_t p = 0; (p = out.find(ev, p)) != std::string::npos; ++p) {
            size_t d = out.find("\"delta\":", p) + 8;
            if (parse_jstr(out, d, part)) all += part;
        }
        return all;
    };
    for (const char* extra : {"", ",\"stop\":\"ZZ\""}) {
        const std::string rs = std::string(R"({"stream":true,"input":"hi")") + extra + "}";
        reply("Looking." + call + call);
        out = post("/v1/responses", rs);
        CHECK(deltas("response.output_text.delta") == "Looking.", "responses text%s: %s", extra, deltas("response.output_text.delta").c_str());
        CHECK(deltas("response.function_call_arguments.delta") == args + args, "responses arguments%s: %s", extra, deltas("response.function_call_arguments.delta").c_str());
        size_t items = 0;
        for (size_t p = 0; (p = out.find("event: response.output_item.done\n", p)) != std::string::npos; ++p)
            items += out.substr(p, out.find("\n\n", p) - p).find("\"type\":\"function_call\"") != std::string::npos;
        CHECK(items == 2, "%zu function_call items%s", items, extra);
        for (const char* text : {"if a < b: <tool> <tool_call", "x<tool_call>read<arg_key>"}) {
            reply(text);
            out = post("/v1/responses", rs);
            CHECK(deltas("response.output_text.delta") == text, "responses text lost%s: %s", extra, deltas("response.output_text.delta").c_str());
        }
    }
    // Every event names the place its item has in the finished response, with reasoning before the message or without.
    for (const char* think : {"plan", ""}) {
        reply(std::string(think) + "</think>Looking." + call + call);
        out = post("/v1/responses", R"({"stream":true,"input":"hi","enable_thinking":true})");
        const std::string end = out.substr(out.find("\"output\":[", out.find("event: response.completed\n")));
        const size_t rid = out.find("\"id\":\"") + 6;
        const std::string r = out.substr(rid, out.find('"', rid) - rid); // the response's id
        size_t n = 0, at = 0;
        for (const std::string& id : {"rs_" + r, "msg_" + r, "fc_" + r + "_0", "fc_" + r + "_1"}) {
            const size_t p = end.find("\"id\":\"" + id + "\"");
            if (id[0] == 'r' && !*think) { CHECK(p == std::string::npos, "reasoning item without reasoning"); continue; }
            CHECK(p != std::string::npos && p >= at, "%s is missing or out of order", id.c_str());
            at = p;
            size_t events = 0;
            for (size_t q = 0; (q = out.find("\"output_index\":", q)) != std::string::npos; ++q) {
                const size_t b = out.rfind("\ndata: ", q), e = out.find("\n\n", q);
                if (out.substr(b, e - b).find("id\":\"" + id + "\"") == std::string::npos) continue;
                ++events;
                CHECK(std::strtoul(out.c_str() + q + 15, nullptr, 10) == n, "%s: output_index is not %zu: %s", id.c_str(), n, out.substr(b, e - b).c_str());
            }
            CHECK(events >= 2, "%s: %zu events", id.c_str(), events);
            ++n;
        }
    }
    std::printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails != 0;
}
