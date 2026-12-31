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
    // A tool list may still be present when the caller asks for a text-only turn.
    const std::string list = R"("tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}],)";
    const std::string none = R"("tool_choice":"none",)";
    for (bool s : {false, true}) {
        for (bool think : {false, true}) {
            reply((think ? "plan</think>" : "") + call + "END");
            const std::string q = std::string("{") + (s ? R"("stream":true,)" : "") +
                (think ? none + list : list + none + R"("enable_thinking":false,"stop":"END",)") + ask;
            const auto r = post("/v1/chat/completions", q);
            CHECK(!has(tok.decode(g_prompt), "<tools>"), "advertised a disabled tool");
            CHECK(!has(r, "\"tool_calls\"") && joined(r, "content") == call + (think ? "END" : ""),
                  "tool_choice none produced a call or lost text");
            CHECK(joined(r, "reasoning_content") == (think ? "plan" : ""), "reasoning changed");
        }
    }
    for (const char* choice : {"null", "\"auto\""}) {
        reply("</think>" + call);
        const auto r = post("/v1/chat/completions", std::string("{\"tool_choice\":") + choice + "," + list + ask);
        CHECK(has(tok.decode(g_prompt), "<tools>") && has(r, "\"tool_calls\""), "tools did not come back");
    }

    // Only a top-level function member wraps a Chat tool. Preserve the
    // definition in the prompt and use all its properties for the reply.
    const std::string inspect = R"({"name":"inspect", "parameters":{"type":"object","properties":{
        "function":{"type":"string"},"line":{"type":"integer"},"trace":{"type":"boolean"}}}})";
    const std::string wrapped = R"({"type":"function", "function": )" + inspect + "}";
    const std::string flat = R"({"type":"function", )" + inspect.substr(1);
    for (const auto& tool : {inspect, wrapped, flat}) {
        for (const std::string start : {"{", R"({"stream":true,)"}) {
            reply("plan</think><tool_call>inspect<arg_key>function</arg_key><arg_value>123</arg_value>"
                  "<arg_key>line</arg_key><arg_value>42</arg_value><arg_key>trace</arg_key><arg_value>false</arg_value></tool_call>");
            const auto r = post("/v1/chat/completions", start + R"("tools":[)" + tool + "]," + ask);
            CHECK(has(tok.decode(g_prompt), "<tools>\n" + (tool == wrapped ? inspect : tool) + "\n</tools>"), "lost tool schema");
            CHECK(joined(r, "arguments") == R"({"function":"123","line":42,"trace":false})",
                  "wrong argument types: %s", joined(r, "arguments").c_str());
        }
    }

    reply("plan</think>Looking." + call + call);
    std::string out = post("/v1/chat/completions", stream);
    CHECK(joined(out, "role") == "assistant", "missing or repeated assistant role in chat stream");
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

    // A map can name a few fields and use one schema for all remaining keys.
    const std::string counts = R"({"type":"object","properties":{"code":{"type":"string"}},
        "additionalProperties":{"$ref":"#/$defs/Count"},"$defs":{"Count":{"type":"integer"}}})";
    const std::string tally = "<tool_call>tally<arg_key>code</arg_key><arg_value>123</arg_value>"
        "<arg_key>red</arg_key><arg_value>0</arg_value><arg_key>blue</arg_key><arg_value>42</arg_value></tool_call>";
    const std::string totals = R"({"code":"123","red":0,"blue":42})";
    for (const std::string start : {"{", R"({"stream":true,)"}) {
        reply("plan</think>" + tally);
        out = post("/v1/chat/completions", start + R"("tools":[{"type":"function","function":{"name":"tally","parameters":)" + counts + "}}]," + ask);
        CHECK(joined(out, "arguments") == totals, "chat counts: %s", joined(out, "arguments").c_str());
        reply(tally);
        out = post("/v1/messages", start + R"("tools":[{"name":"tally","input_schema":)" + counts + "}]," + ask);
        CHECK(has(out, "\"input\":" + totals) || joined(out, "partial_json") == totals, "messages counts");
        out = post("/v1/responses", start + R"("input":"go","tools":[{"type":"function","name":"tally","parameters":)" + counts + "}]}");
        CHECK(has(joined(out, "arguments"), totals), "responses counts: %s", joined(out, "arguments").c_str());
    }
    for (const char* extra : {"true", "false", R"({"type":"string"})"}) {
        const std::string tool = std::string(R"({"name":"f","parameters":{"additionalProperties":)") + extra + "}}";
        CHECK(arg_json({tool}, "f", "key", "[1]") == "\"[1]\"", "changed text with additionalProperties %s", extra);
    }
    const std::string flags = R"({"name":"f","parameters":{"type":"object","additionalProperties":{"type":"boolean"}}})";
    CHECK(arg_json({flags}, "f", "a", "false") == "false", "boolean map without named fields");
    const std::string mixed = R"({"name":"f","parameters":{"patternProperties":{"^id":{"type":"string"}},"additionalProperties":{"type":"integer"}}})";
    CHECK(arg_json({mixed}, "f", "id1", "123") == "\"123\"", "pattern field treated as an extra key");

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

    // A local reference can describe the whole argument object. Property references
    // inside it still start at the original parameters (or input_schema).
    const std::string by_ref = R"({"$ref":"#/$defs/Args","$defs":{"Args":{"type":"object","properties":{
        "id":{"$ref":"#/$defs/Id"},"verbose":{"type":"boolean"},"code":{"type":"string"}}},"Id":{"type":"integer"}}})";
    const std::string lookup = "<tool_call>lookup<arg_key>id</arg_key><arg_value>18446744073709551617</arg_value>"
        "<arg_key>verbose</arg_key><arg_value>false</arg_value><arg_key>code</arg_key><arg_value>123</arg_value></tool_call>";
    const std::string exact = R"({"id":18446744073709551617,"verbose":false,"code":"123"})";
    for (const std::string start : {"{", R"({"stream":true,)"}) {
        reply("plan</think>" + lookup);
        out = post("/v1/chat/completions", start + R"("tools":[{"type":"function","function":{"name":"lookup","parameters":)" + by_ref + "}}]," + ask);
        CHECK(joined(out, "arguments") == exact, "chat root reference: %s", joined(out, "arguments").c_str());
        reply(lookup);
        out = post("/v1/responses", start + R"("input":"go","tools":[{"type":"function","name":"lookup","parameters":)" + by_ref + "}]}");
        CHECK(has(joined(out, "arguments"), exact), "responses root reference: %s", joined(out, "arguments").c_str());
        out = post("/v1/messages", start + R"("tools":[{"name":"lookup","input_schema":)" + by_ref + "}]," + ask);
        CHECK(has(out, "\"input\":" + exact) || joined(out, "partial_json") == exact, "messages root reference");
    }
    for (const char* ref : {"#/$defs/missing", "#"}) {
        const std::string tool = std::string(R"({"name":"lookup","parameters":{"$ref":")") + ref + "\"}}";
        CHECK(arg_json({tool}, "lookup", "id", "123") == "\"123\"", "unresolved reference %s", ref);
    }

    // A requested usage chunk follows the finish reason, even on an early stop.
    reply("plan</think>yesENDmore");
    for (const std::string extra : {"", R"("max_tokens":7,)", R"("stop":"END",)"}) {
        const auto whole = post("/v1/chat/completions", "{" + extra + ask);
        const auto usage = whole.substr(whole.find(R"("usage":)"));
        out = post("/v1/chat/completions", R"({"stream":true,"stream_options":{"include_usage":true},)" + extra + ask);
        const auto pos = out.find(R"("choices":[],)" + usage + "\n\ndata: [DONE]\n\n");
        CHECK(pos != std::string::npos && out.find(R"("finish_reason":")") < pos &&
              out.find(R"("usage":)") == out.rfind(R"("usage":)") && out.find("data: [DONE]") > pos,
              "missing, repeated or misplaced chat usage for %s", extra.c_str());
    }
    for (const std::string opt : {"", R"("stream_options":{"include_usage":false},)"}) {
        out = post("/v1/chat/completions", R"({"stream":true,)" + opt + ask);
        CHECK(!has(out, R"("usage":)") && has(out, "data: [DONE]"), "unrequested chat usage");
    }

    // Text completions use the same counts as a whole reply, after the final choice.
    reply("yesENDmore");
    const std::string text_req = R"("prompt":"Say yes"})";
    for (const std::string extra : {"", R"("max_tokens":2,)", R"("stop":"END",)", R"("echo":true,"max_tokens":0,)"}) {
        const auto whole = post("/v1/completions", "{" + extra + text_req);
        const auto usage = whole.substr(whole.find(R"("usage":)"));
        out = post("/v1/completions", R"({"stream":true,"stream_options":{"include_usage":true},)" + extra + text_req);
        const auto start = out.find(R"(data: {"id":")");
        const auto end = out.find(R"("choices":)", start);
        CHECK(start != std::string::npos && end != std::string::npos, "missing text choice");
        if (start == std::string::npos || end == std::string::npos) continue;
        const auto pos = out.find(out.substr(start, end - start) + R"("choices":[],)" + usage + "\n\ndata: [DONE]\n\n");
        CHECK(pos != std::string::npos && out.find(R"("finish_reason":")") < pos &&
              out.find(R"("usage":)") == out.rfind(R"("usage":)") && out.find("data: [DONE]") > pos,
              "missing, repeated or misplaced text usage for %s", extra.c_str());
        CHECK(joined(out, "text") == joined(whole, "text") && joined(out, "finish_reason") == joined(whole, "finish_reason"),
              "text or finish reason changed for %s", extra.c_str());
    }
    for (const std::string opt : {"", R"("stream_options":{"include_usage":false},)"}) {
        out = post("/v1/completions", R"({"stream":true,)" + opt + text_req);
        CHECK(!has(out, R"("usage":)") && has(out, "data: [DONE]"), "unrequested text usage");
        out = post("/v1/completions", R"({"stream":true,"max_tokens":0,)" + opt + text_req);
        CHECK(has(out, R"("finish_reason":"length"}],"usage":)") && !has(out, R"("choices":[])"), "zero-token default changed");
    }

    reply("abcdef", false);
    for (const char* b : {R"({"stream":true,"prompt":"a","max_tokens":3})", R"({"stream":true,"max_tokens":3,"messages":[{"role":"user","content":"a"}]})"}) {
        out = post(has(b, "prompt") ? "/v1/completions" : "/v1/chat/completions", b);
        CHECK(has(out, "\"finish_reason\":\"length\"") && !has(out, "\"finish_reason\":\"stop\""), "cut reply is not marked as length");
    }

    // A closing tool tag cannot complete a missing argument. Keep all of the
    // unfinished call as text, even when the first argument was complete.
    const std::string first = "<arg_key>n</arg_key><arg_value>5";
    const std::string second = "<arg_key>all</arg_key><arg_value>true";
    for (bool streaming : {false, true}) {
        const std::string start = streaming ? R"({"stream":true,)" : "{";
        for (const auto& broken : {first, first + "</arg_value>" + second, first + second + "</arg_value>"}) {
            const auto text = "Before<tool_call>f" + broken + "</tool_call>After";
            reply("plan</think>" + text);
            out = post("/v1/chat/completions", start + oai + ask);
            CHECK(joined(out, "content") == text && !has(out, "tool_calls") && has(out, R"("finish_reason":"stop")"),
                  "Chat returned an incomplete call");
            out = post("/v1/messages", start + anth + ask);
            CHECK(joined(out, "text") == text && !has(out, "tool_use") && has(out, R"("stop_reason":"end_turn")"),
                  "Messages returned an incomplete call");
            reply(text);
            out = post("/v1/responses", resp + (streaming ? R"(,"stream":true})" : "}"));
            CHECK(joined(out, "output_text") == text && !has(out, "function_call"), "Responses returned an incomplete call");
            if (streaming) CHECK(joined(out, "delta") == text, "Responses deltas lost an incomplete call");
        }
        reply("</think><tool_call>f<arg_key>text</arg_key><arg_value>Use <arg_key> here</arg_value></tool_call>");
        out = post("/v1/chat/completions", start + oai + ask);
        CHECK(joined(out, "arguments") == R"({"text":"Use <arg_key> here"})", "literal tag in a string");
        const std::string tags = "<arg_value> and </arg_key>, <arg_key> with <arg_value>, <arg_key>k</arg_key>";
        reply("</think><tool_call>f<arg_key>text</arg_key><arg_value>" + tags + "</arg_value>"
              "<arg_key>n</arg_key><arg_value>5</arg_value></tool_call>");
        out = post("/v1/chat/completions", start + oai + ask);
        CHECK(joined(out, "arguments") == "{\"text\":\"" + tags + "\",\"n\":5}" && has(out, "tool_calls"), "literal tags in a string");
        const auto unfinished = "<tool_call>f" + first + "</tool_call>";
        reply("</think><tool_call>g</tool_call>" + unfinished + "<tool_call>f" + first + "</arg_value></tool_call>");
        out = post("/v1/chat/completions", start + oai + ask);
        CHECK(joined(out, "content") == unfinished && joined(out, "name") == "gf" &&
              joined(out, "arguments") == R"({}{"n":5})", "complete calls around an incomplete one changed");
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
    // Responses may carry the usual tool list even on a text-only turn.
    const std::string functions = R"("tools":[{"type":"function","name":"read","parameters":{"type":"object"}}],)";
    const std::string example = "Example: " + call + " done.";
    for (bool s : {false, true}) {
        const std::string start = s ? R"({"stream":true,)" : "{";
        for (bool think : {false, true}) {
            reply((think ? "plan</think>" : "") + example + (think ? "END hidden" : ""));
            const auto fields = think ? none + functions + R"("reasoning":{"effort":"high"},"stop":"END",)" : functions + none;
            out = post("/v1/responses", start + fields + R"("input":"show an example"})");
            CHECK(!has(tok.decode(g_prompt), "<tools>"), "responses offered a disabled tool");
            CHECK(!has(out, "function_call") && joined(out, "output_text") == example, "responses changed a literal example");
            if (s) CHECK(deltas("response.output_text.delta") == example, "responses stripped the example from deltas");
            if (think) CHECK(has(out, R"("type":"summary_text","text":"plan")") && !has(out, "hidden"), "reasoning or stop changed");
        }
        reply(call);
        out = post("/v1/responses", start + functions + R"("tool_choice":"auto","input":"read"})");
        CHECK(has(tok.decode(g_prompt), "<tools>") && has(out, R"("type":"function_call")"), "auto no longer calls tools");
    }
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
    // Messages keeps text and tool_use blocks in generation order. A possible
    // stop may hold a closing tag until the first letter of the next block.
    const std::string tools = R"("tools":[{"name":"read","input_schema":{"type":"object"}},{"name":"list","input_schema":{"type":"object"}}],)";
    for (bool s : {false, true}) {
        for (const char* stop : {"", R"("stop_sequences":["</tool_call>\n"],)"}) {
            reply("plan</think>Before." + call + "Between.<tool_call>list</tool_call>After.");
            const auto q = std::string(R"({"max_tokens":2048,"thinking":{"type":"enabled","budget_tokens":1024},)") +
                stop + tools + (s ? R"("stream":true,)" : "") + ask;
            out = post("/v1/messages", q);
            std::vector<std::string> blocks;
            if (s) {
                const std::string start = "event: content_block_start\n";
                for (size_t p = out.find(start); p != std::string::npos; p = out.find(start, p + 1)) {
                    const auto block = out.substr(p, out.find("event: content_block_stop", p) - p);
                    blocks.push_back(joined(block, "thinking") + joined(block, "text") + joined(block, "name"));
                }
            } else {
                glm54::json_fsm::detail::JsonValue msg;
                if (glm54::json_fsm::detail::JsonParser(out.substr(out.find("\r\n\r\n") + 4)).parse(msg) && msg.find("content")) {
                    for (const auto& block : msg.find("content")->arr)
                        for (const char* key : {"thinking", "text", "name"})
                            if (const auto* value = block.find(key)) blocks.push_back(value->sval);
                }
            }
            const std::vector<std::string> expected = {"plan", "Before.", "read", "Between.", "list", "After."};
            CHECK(blocks == expected, "messages reordered blocks (stream=%d, %s)", s, stop);
            CHECK(has(out, R"("stop_reason":"tool_use")"), "messages lost the tool stop reason");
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
    // An object choice applies both to the prompt and to what the client can call.
    for (bool streaming : {false, true}) {
        const std::string start = streaming ? R"({"stream":true,)" : "{";
        for (const std::string path : {"/v1/chat/completions", "/v1/responses", "/v1/messages"}) {
            const bool chat = has(path, "chat"), messages = has(path, "messages");
            const std::string end = chat || messages ? ask : R"("input":"hi"})";
            const std::string choices = chat ?
                R"("tools":[{"type":"function","function":{"name":"list"}},{"type":"function","function":{"name":"read"}}],)" :
                messages ? R"("tools":[{"name":"list","input_schema":{"type":"object"}},{"name":"read","input_schema":{"type":"object"}}],)" :
                R"("tools":[{"type":"function","name":"list"},{"type":"function","name":"read"}],)";
            const std::string choose = chat ? R"("tool_choice":{"type":"function","function":{"name":"read"}},)" :
                messages ? R"("tool_choice":{"type":"tool","name":"read"},)" : R"("tool_choice":{"type":"function","name":"read"},)";
            const std::string other = "<tool_call>list</tool_call>";
            auto selected = call;
            if (!streaming) selected.replace(selected.find("read"), 4, " read \n");
            reply((chat ? "plan</think>" : "") + other + selected);
            out = post(path, start + (streaming ? choose + choices : choices + choose) + end);
            const auto prompt = tok.decode(g_prompt);
            CHECK(has(prompt, "You MUST call") && has(prompt, "read") && !has(prompt, "list"),
                  "%s offered other tools", path.c_str());
            CHECK(has(out, R"("name":"read")") && !has(out, R"("name":"list")"), "%s called another tool", path.c_str());
            CHECK(joined(out, chat ? "content" : messages ? "text" : "output_text") == other,
                  "%s lost the other call's text", path.c_str());
            if (streaming && !chat && !messages)
                CHECK(deltas("response.output_text.delta") == other, "wrong tool in Responses deltas");
            g_prompt.clear();
            auto unknown = choose;
            unknown.replace(unknown.find("read"), 4, "missing");
            out = post(path, start + unknown + choices + end);
            CHECK(has(out, "400 Bad Request") && g_prompt.empty(), "%s accepted an unavailable tool", path.c_str());
            if (!messages) {
                const std::string allow = chat ?
                    R"("tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[)"
                    R"({"type":"function","function":{"name":"read"}},{"type":"function","function":{"name":"ping"}}]}},)" :
                    R"("tool_choice":{"type":"allowed_tools","mode":"auto","tools":[)"
                    R"({"type":"function","name":"read"},{"type":"function","name":"ping"},{"type":"web_search"}]},)";
                const std::string extra = chat ? R"(,{"type":"function","function":{"name":"ping"}}],)" :
                    R"(,{"type":"function","name":"ping"},{"type":"web_search"}],)";
                const auto all = choices.substr(0, choices.size() - 2) + extra;
                reply((chat ? "plan</think>" : "") + other + call + "<tool_call>ping</tool_call>");
                out = post(path, start + (streaming ? allow + all : all + allow) + end);
                const auto offered = tok.decode(g_prompt);
                CHECK(has(offered, "read") && has(offered, "ping") && !has(offered, "list") && !has(offered, "web_search"),
                      "%s offered the wrong functions", path.c_str());
                CHECK(has(out, R"("name":"read")") && has(out, R"("name":"ping")") && !has(out, R"("name":"list")"),
                      "%s ignored allowed_tools", path.c_str());
                CHECK(joined(out, chat ? "content" : "output_text") == other, "%s lost the unselected text", path.c_str());
                CHECK(!has(offered, "You MUST call"), "%s auto must not demand a call", path.c_str());
                auto required = allow;
                required.replace(required.find("auto"), 4, "required");
                out = post(path, start + (streaming ? required + all : all + required) + end);
                CHECK(has(out, "200 OK") && has(tok.decode(g_prompt), "You MUST call"), "%s ignored the required mode", path.c_str());
                // No matching local function still allows a text answer.
                auto unavailable = choices;
                unavailable.replace(unavailable.find("read"), 4, "other");
                out = post(path, start + allow + unavailable + end);
                CHECK(has(out, "200 OK") && !has(tok.decode(g_prompt), "<tools>") &&
                      !has(out, R"("name":"read")") && !has(out, R"("name":"ping")"), "%s no match", path.c_str());
                out = post(path, start + required + unavailable + end);
                CHECK(has(out, "200 OK") && !has(tok.decode(g_prompt), "You MUST call"), "%s required without a match", path.c_str());
                if (!chat) {
                    out = post(path, start + R"("tool_choice":{"type":"allowed_tools","tools":[{"type":"web_search"}]},)" + all + end);
                    CHECK(has(out, "200 OK") && !has(tok.decode(g_prompt), "<tools>") &&
                          has(joined(out, "output_text"), other), "hosted tool should allow a text answer");
                }
                out = post(path, start + R"("tool_choice":{"type":"future"},)" + choices + end);
                CHECK(has(out, "200 OK") && has(out, R"("name":"list")"), "%s unknown choice changed", path.c_str());
            }
            if (messages) {
                const std::string off = R"("tool_choice":{"type":"none"},)";
                reply((streaming ? "plan</think>Example " : "Example ") + call + "END");
                out = post(path, start + (streaming ? choices + off + R"("thinking":{"type":"enabled","budget_tokens":1024},"max_tokens":2048,)" : off + choices) + R"("stop_sequences":["END"],)" + ask);
                CHECK(!has(tok.decode(g_prompt), "<tools>") && !has(out, "tool_use") && joined(out, "text") == "Example " + call,
                      "Messages ignored none");
                if (streaming) CHECK(joined(out, "thinking") == "plan", "Messages lost thinking");
                reply(call);
                out = post(path, start + choices + R"("tool_choice":{"type":"auto"},)" + ask);
                CHECK(has(tok.decode(g_prompt), "You may call") && has(out, "tool_use"), "Messages auto changed");
                const std::string any = R"("tool_choice":{"type":"any"},)";
                out = post(path, start + (streaming ? any + choices : choices + any) + ask);
                const auto required = tok.decode(g_prompt);
                CHECK(has(required, "You MUST call") && has(required, "list") && has(required, "read") &&
                      has(out, "tool_use"), "Messages any should require a call and offer both tools");
                out = post(path, start + any + ask);
                CHECK(has(out, "200 OK") && !has(tok.decode(g_prompt), "You MUST call"),
                      "Messages any without tools should still get an answer");
            }
        }
    }
    std::printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails != 0;
}
