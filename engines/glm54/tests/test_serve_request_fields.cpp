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
    // Raw text gets no chat markers, even when the last character is removed.
    for (const char* body : {R"({"prompt":""})", R"({"prompt":[""]})"})
        CHECK(has(post("/tokenize", body), R"({"tokens":[],"count":0})"), "chat tokens for %s", body);
    CHECK(has(post("/tokenize", R"({"prompt":"a \r\n"})"), R"({"tokens":[97,32,13,10],"count":4})"),
          "plain prompt changed");
    const std::string chat = R"("messages":[{"role":"user","content":"hi"}]})";
    const auto templated = post("/tokenize", "{" + chat);
    CHECK(has(templated, R"("tokens":[300,301,302,)"), "missing chat prefix");
    CHECK(post("/tokenize", R"({"prompt":"",)" + chat) == templated, "empty prompt hid the messages");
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
        const auto room = 16384 - g_prompt.size();
        for (size_t extra : {size_t{0}, room - 3}) {
            r = post("/v1/responses", start + R"("max_output_tokens":4294967296,"input":"go)" +
                     std::string(extra, 'x') + R"("})");
            CHECK(g_sp.max_tokens == int(room - extra - 1), "wrong budget: %d", g_sp.max_tokens);
            CHECK(has(r, extra ? R"("output_text":"ab")" : R"("output_text":"abc")"), "wrong answer");
            CHECK(has(r, extra ? R"("status":"incomplete")" : R"("status":"completed")"), "wrong status");
            const std::string echo = R"("max_output_tokens":4294967296)";
            CHECK(has(r, echo) && (!stream || r.find(echo) != r.rfind(echo)), "lost requested limit");
        }
        for (auto tail : {R"("input":"go","max_output_tokens":4})", R"("input":"go","stop":"b","max_output_tokens":2})"}) {
            r = post("/v1/responses", start + tail);
            CHECK(has(r, R"("status":"completed")") && !has(r, R"("reason":"max_output_tokens")"), "normal stop called incomplete");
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
    CHECK(has(p, "<|user|><|assistant|><think></think><|user|>plain<|assistant|>"), "prompt was: %s", p.c_str());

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

    const std::string off = R"("chat_template_kwargs":{"reasoning_effort":"none"})";
    for (bool stream : {false, true}) {
        const std::string start = stream ? R"({"stream":true,)" : "{";
        const std::string ask = R"(,"messages":[{"role":"user","content":"Say ok"}]})";
        for (const auto& fields : {off, off + R"(,"reasoning_effort":null)",
                                   std::string(R"("reasoning_effort":"none","enable_thinking":true)")}) {
            const auto answer = post("/v1/chat/completions", start + fields + ask);
            CHECK(has(tok.decode(g_prompt), "<|assistant|><think></think>") &&
                  joined(answer, "content") == "ok" && !has(answer, "reasoning_content"),
                  "expected visible answer for %s, stream=%d", fields.c_str(), stream);
        }
        for (const char* fields : {R"("reasoning":{"effort":"none"},"enable_thinking":true)",
                                   R"("enable_thinking":true,"reasoning":{"effort":"none"})"}) {
            const auto answer = post("/v1/responses", start + fields + R"(,"input":"Say ok"})");
            CHECK(has(tok.decode(g_prompt), "<|assistant|><think></think>") &&
                  has(answer, R"("output_text":"ok")"), "expected visible response for %s, stream=%d", fields, stream);
        }
        const std::string high_effort = R"("reasoning_effort":"high")";
        for (const auto& fields : {off + "," + high_effort, high_effort + "," + off}) {
            p = prompt(start + fields + ask);
            CHECK(has(p, "Reasoning Effort: High") && !has(p, "</think>"), "top-level effort lost");
        }
    }

    for (const char* body : {R"({"prompt":"Once upon","max_tokens":7})",
                             R"({"prompt":[ "Once upon" ],"max_tokens":7})",
                             R"({"prompt":[{"text":"Once"},{"text":" upon"}],"max_tokens":7})"}) {
        p = prompt(body, "/v1/completions");
        CHECK(p == "Once upon" && g_sp.max_tokens == 7, "single prompt: '%s'", p.c_str());
    }
    for (const char* body : {R"({"prompt":["Say ok","Say no"]})",
                             R"({"stream":true,"prompt":[ "", "Say no" ]})"}) {
        g_prompt.clear();
        const auto r = post("/v1/completions", body);
        CHECK(has(r, "400 Bad Request") && has(r, "one prompt") && g_prompt.empty(), "answered batch: %s", body);
    }
    for (const char* body : {"{}", R"({"prompt":null})", R"({"prompt":""})", R"({"prompt":[]})"})
        CHECK(has(post("/v1/completions", body), "400 Bad Request"), "answered empty prompt: %s", body);
    p = prompt(R"({"messages":[{"role":"user","content":["Once"," upon"]}]})");
    CHECK(has(p, "<|user|>Once upon<|assistant|>"), "chat parts: %s", p.c_str());

    // Earlier assistant turns have exactly one thinking span, even before a tool call.
    for (const char* msg : {R"("content":"answer","reasoning_content":"plan")",
                            R"("thinking":"plan","content":"answer")",
                            R"("content":"answer","reasoning":"plan","reasoning_content":null)",
                            R"("thinking":"other","reasoning_content":"plan","reasoning":"other","content":"answer")",
                            R"("reasoning":"plan","content":"<think>plan</think>answer")",
                            R"("content":"<think>plan</think>answer","thinking":"plan")",
                            R"("content":"<think>plan</think>answer")"}) {
        p = prompt(std::string(R"({"messages":[{"role":"user","content":"go"},{"role":"assistant",)") +
                   msg + R"(},{"role":"user","content":"more"}]})");
        CHECK(has(p, "<|user|>go<|assistant|><think>plan</think>answer<|user|>more"), "history: %s", p.c_str());
    }
    p = prompt(R"({"messages":[{"role":"assistant","thinking":"plan","content":"\n <think>plan</think>answer"},
                 {"role":"user","content":"more"}]})");
    CHECK(has(p, "<|assistant|><think>plan</think>answer<|user|>more"), "thought sent twice after blank space: %s", p.c_str());
    p = prompt(R"({"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"plan"},
                 {"type":"text","text":"answer"}]},{"role":"user","content":"more"}]})", "/v1/messages");
    CHECK(has(p, "<|assistant|><think>plan</think>answer<|user|>more"), "thinking block: %s", p.c_str());

    // Template settings affect earlier turns, but keep the current tool exchange intact.
    const std::string history = R"("messages":[{"role":"user","content":"start"},
        {"role":"assistant","reasoning_content":"old","content":" first "},
        {"role":"user","content":"again"},{"role":"assistant","content":"<think>next</think> second "},
        {"role":"user","content":"check"},{"role":"assistant","content":null,"reasoning_content":"current",
        "tool_calls":[{"id":"c","function":{"name":"read","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c","content":"ok"}])";
    const std::string settings = R"("chat_template_kwargs":{"clear_thinking":true,"reasoning_effort":"low"})";
    const std::string expected = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>start<|assistant|><think></think>first"
        "<|user|>again<|assistant|><think></think>second<|user|>check<|assistant|><think>current</think>"
        "<tool_call>read</tool_call><|observation|><tool_response>ok</tool_response><|assistant|><think>";
    for (const auto& body : {"{" + settings + "," + history + "}", "{\"stream\":true," + history + "," + settings + "}"}) {
        p = prompt(body);
        CHECK(p == expected, "template settings: %s", p.c_str());
    }
    for (const char* field : {"thinking", "reasoning"}) {
        auto replay = history;
        replay.replace(replay.rfind("reasoning_content"), std::strlen("reasoning_content"), field);
        CHECK(prompt("{" + settings + "," + replay + "}") == expected, "tool history lost %s", field);
    }
    p = prompt("{" + history + R"(,"chat_template_kwargs":{"clear_thinking":false,"reasoning_effort":"high"}})");
    CHECK(has(p, "Reasoning Effort: High") && has(p, "<think>old</think>first") && has(p, "<think>next</think>second"),
          "should keep thoughts: %s", p.c_str());
    const std::string high = R"("reasoning_effort":"high")";
    for (const auto& fields : {high + "," + settings, settings + "," + high}) {
        p = prompt("{" + fields + "," + history + "}");
        CHECK(has(p, "Reasoning Effort: High"), "explicit reasoning effort lost");
    }
    p = prompt("{" + settings + R"(,"messages":[{"role":"assistant","content":"<think>plan</think>yes"},
        {"role":"assistant","reasoning_content":"","content":"<think>example</think> no"},{"role":"user","content":"more"}]})");
    CHECK(has(p, "<think></think>yes<|assistant|><think></think><think>example</think> no"), "cleared visible text: %s", p.c_str());

    // A closing tag inside an earlier answer is text, with any template settings.
    for (const char* fields : {"", R"("chat_template_kwargs":{"clear_thinking":true},)",
                               R"("chat_template_kwargs":{"clear_thinking":false},)"}) {
        p = prompt(std::string("{") + fields + R"("messages":[{"role":"user","content":"tag"},
            {"role":"assistant","content":"{\"tag\":\"</think>\",\"ok\":true}"},{"role":"user","content":"more"}]})");
        CHECK(has(p, R"(<|assistant|><think></think>{"tag":"</think>","ok":true}<|user|>more)"), "literal tag: %s", p.c_str());
        p = prompt(std::string("{") + fields + R"("messages":[{"role":"user","content":"tag"},
            {"role":"assistant","content":"<think>plan</think>Use </think> here"},{"role":"user","content":"more"}]})");
        CHECK(has(p, "</think>Use </think> here<|user|>more"), "literal tag after thoughts: %s", p.c_str());
    }

    // Send the server's own assistant message back, including the whitespace it returned.
    reply(" plan </think>\n\nDone. \n");
    const auto chat_reply = post("/v1/chat/completions", R"({"messages":[{"role":"user","content":" go "}]})");
    const auto msg_start = chat_reply.find("\"message\":");
    CHECK(msg_start != std::string::npos, "missing assistant message");
    if (msg_start != std::string::npos) {
        const size_t start = msg_start + 10;
        size_t end = start;
        skip_jval(chat_reply, end);
        const std::string msg = chat_reply.substr(start, end - start);
        CHECK(joined(msg, "content") == "\n\nDone. \n", "reply itself changed");
        p = prompt(R"({"messages":[{"role":"user","content":" go "},)" + msg +
                   R"(,{"role":"user","content":" again "}]})");
        CHECK(has(p, "<|user|> go <|assistant|><think> plan </think>Done.<|user|> again "), "reply replay: %s", p.c_str());
    }
    reply("ok");
    p = prompt(R"({"messages":[{"role":"assistant","content":"<think> plan </think>\n\u3000Done.\u00a0 "}]})");
    CHECK(has(p, "<|assistant|><think> plan </think>Done.<|assistant|>"), "inline thinking: %s", p.c_str());
    p = prompt(R"({"input":[{"role":"assistant","content":"\tDone.\n "},
        {"type":"function_call","call_id":"x","name":"read","arguments":"{\"path\":\" a \"}"},
        {"type":"function_call_output","call_id":"x","output":" b "}]})", "/v1/responses");
    CHECK(has(p, "</think>Done.<tool_call>read<arg_key>path</arg_key><arg_value> a </arg_value></tool_call>"
                 "<|observation|><tool_response> b </tool_response>"), "assistant before tool: %s", p.c_str());
    p = prompt(R"({"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":" plan "},
        {"type":"text","text":" \n\t "},{"type":"tool_use","id":"x","name":"read","input":{}}]}]})", "/v1/messages");
    CHECK(has(p, "<think> plan </think><tool_call>read</tool_call>"), "whitespace before call: %s", p.c_str());

    p = prompt(R"({"messages":[{"role":"assistant","content":[{"type":"text","text":"Before."},
        {"type":"tool_use","id":"x","name":"get","input":{}},{"type":"text","text":"After."}]}]})", "/v1/messages");
    CHECK(has(p, "</think>Before.<tool_call>get</tool_call>After."), "moved a text block: %s", p.c_str());

    // Text and results in the same user turn keep their places, even with role after content.
    const std::string result_turn = R"({"messages":[{"role":"user","content":"go"},
        {"role":"assistant","content":[{"type":"tool_use","id":"x","name":"read","input":{}}]},
        {"content":[)";
    const std::string text = R"({"type":"text","text":"Check this."})";
    const std::string result = R"({"type":"tool_result","tool_use_id":"x","content":[{"type":"text","text":"OK"}]})";
    const std::string end_turn = R"(],"role":"user"}]})";
    const std::string observation = "<|observation|><tool_response>OK</tool_response>";
    p = prompt(result_turn + text + "," + result + end_turn, "/v1/messages");
    CHECK(has(p, "</tool_call><|user|>Check this." + observation + "<|assistant|>"), "text first: %s", p.c_str());
    p = prompt(result_turn + result + "," + text + end_turn, "/v1/messages");
    CHECK(has(p, "</tool_call>" + observation + "<|user|>Check this.<|assistant|>"), "result first: %s", p.c_str());
    p = prompt(result_turn + text + "," + result + "," + text + end_turn, "/v1/messages");
    CHECK(has(p, "<|user|>Check this." + observation + "<|user|>Check this.<|assistant|>"), "both sides: %s", p.c_str());

    // One observation per run of results. A new turn starts a new observation.
    p = prompt(R"({"messages":[{"role":"tool","content":"A"},{"role":"tool","content":"B"},
                {"role":"user","content":"again"},{"role":"tool","content":"C"}]})");
    CHECK(has(p, "<|observation|><tool_response>A</tool_response><tool_response>B</tool_response>"
                 "<|user|>again<|observation|><tool_response>C</tool_response>"), "grouped results: %s", p.c_str());

    // The model's own tool calls stay in the history, before their results.
    const std::string turn = "<|assistant|><think></think>Looking.<tool_call>read<arg_key>path</arg_key><arg_value>a \"b\"</arg_value><arg_key>n</arg_key>"
        "<arg_value>5</arg_value></tool_call><tool_call>ls</tool_call><|observation|><tool_response>AAA</tool_response>"
        "<tool_response>BBB</tool_response>";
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

    // A nested argument is JSON inside the call. Only its separators get spaces.
    const std::string nested = R"(<tool_call>find<arg_key>filter</arg_key><arg_value>{"tags": ["a,b:c", "雪"], "more": {"ok": true}}</arg_value></tool_call>)";
    p = prompt(R"({"messages":[{"role":"user","content":"go"},{"role":"assistant","content":null,"tool_calls":[
        {"type":"function","id":"c","function":{"name":"find","arguments":"{\"filter\":{\"tags\":[\"a,b:c\",\"雪\"],\"more\":{\"ok\":true}}}"}}]},
        {"role":"tool","tool_call_id":"c","content":"found"}]})");
    CHECK(has(p, nested + "<|observation|>"), "nested Chat argument: %s", p.c_str());
    p = prompt(R"({"messages":[{"role":"user","content":"go"},{"role":"assistant","content":[
        {"type":"tool_use","id":"c","name":"find","input":{"filter":{"tags":["a,b:c","雪"],"more":{"ok":true}}}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":"found"}]}]})", "/v1/messages");
    CHECK(has(p, nested + "<|observation|>"), "nested Messages argument: %s", p.c_str());

    // A saved Responses call written in template form must be reusable token for token.
    {
        const std::string tools = R"("tools":[{"type":"function","name":"find","parameters":{"type":"object","properties":{"filter":{"type":"object"}}}}])";
        reply(nested);
        const auto first = post("/v1/responses", "{" + tools + R"(,"input":"go"})");
        const auto at = first.find("\"id\":\"resp_") + 6;
        const auto id = first.substr(at, first.find('"', at) - at);
        auto prefix = g_prompt;
        prefix.insert(prefix.end(), g_reply.begin(), g_reply.end() - 1);
        reply("ok");
        prompt("{" + tools + ",\"previous_response_id\":\"" + id +
               R"(","input":[{"type":"function_call_output","call_id":"call_)" + id + R"(_0","output":"found"}]})", "/v1/responses");
        CHECK(g_prompt.size() > prefix.size() && std::equal(prefix.begin(), prefix.end(), g_prompt.begin()),
              "saved prompt changed the call");
    }

    // The template uses the previous turn's call order, even for a subset of the results.
    const std::string ab = "<|observation|><tool_response>A</tool_response><tool_response>B</tool_response>";
    const std::string ba = "<|observation|><tool_response>B</tool_response><tool_response>A</tool_response>";
    // Responses may put an explicit thought before the answer or between its calls.
    for (bool stream : {false, true}) {
        const std::string start = stream ? R"({"stream":true,)" : "{";
        const std::string thought = R"({"type":"reasoning","summary":[{"text":"short"}],"content":[
            {"type":"reasoning_text","text":"check "},{"type":"reasoning_text","text":"both"}]},)";
        const std::string answer = R"({"role":"assistant","content":[{"type":"output_text","text":"Looking."}]},)";
        const std::string call = R"({"type":"function_call","call_id":"a","name":"read","arguments":"{}"},)";
        const std::string rest = R"({"type":"reasoning","encrypted_content":"hidden","summary":[]},
            {"type":"function_call","call_id":"b","name":"ls","arguments":"{}"},
            {"type":"function_call_output","call_id":"b","output":"B"},
            {"type":"function_call_output","call_id":"a","output":"A"}]})";
        const std::string input = start + R"("input":[{"role":"user","content":"go"},)";
        const std::string expected_turn = "<|user|>go<|assistant|><think>check both</think>Looking.";
        for (const auto& items : {thought + answer + call, answer + call + thought,
                 std::string(R"({"type":"reasoning","content":"check "},)") + answer + call +
                     R"({"type":"reasoning","text":"both"},)"}) {
            p = prompt(input + items + rest, "/v1/responses");
            CHECK(has(p, expected_turn + "<tool_call>read</tool_call><tool_call>ls</tool_call>" + ab),
                  "replayed reasoning or result order changed: %s", p.c_str());
        }

        // Two answers in a row keep their own thoughts.
        p = prompt(input + R"({"type":"reasoning","content":"first"},{"role":"assistant","content":"One."},
            {"type":"reasoning","content":"second"},{"role":"assistant","content":"Two."},{"role":"user","content":"more"}]})", "/v1/responses");
        CHECK(has(p, "<think>first</think>One.") && has(p, "<think>second</think>Two."),
              "a thought moved to another answer: %s", p.c_str());

        reply("ok");
        const auto first = post("/v1/responses", input + thought + answer + R"({"role":"user","content":"more"}]})");
        const auto at = first.find("\"id\":\"resp_") + 6;
        const auto id = first.substr(at, first.find('"', at) - at);
        auto prefix = g_prompt;
        CHECK(has(tok.decode(prefix), expected_turn + "<|user|>more"), "plain replay lost its thought");
        prefix.insert(prefix.end(), g_reply.begin(), g_reply.end() - 1);
        prompt(start + "\"previous_response_id\":\"" + id + R"(","input":"next"})", "/v1/responses");
        CHECK(g_prompt.size() > prefix.size() && std::equal(prefix.begin(), prefix.end(), g_prompt.begin()),
              "saved input changed on the next request");
    }

    auto results = [&](const char* a, const char* b, const char* first, const char* second) {
        return prompt(std::string(R"({"messages":[{"role":"assistant","tool_calls":[{"id":")") + a +
            R"(","function":{"name":"read"}},{"id":"other","function":{"name":"ls"}},{"id":")" + b +
            R"(","function":{"name":"read"}}]},{"role":"tool","tool_call_id":")" + first +
            R"(","content":"B"},{"role":"tool","tool_call_id":")" + second + R"(","content":"A"}]})");
    };
    CHECK(has(results("z","Z","Z","z"), ab), "out-of-order subset");
    CHECK(has(results("z","Z","z","Z"), ba), "already in order");
    CHECK(has(results("z","Z","Z",""), ba) && has(results("z","Z","Z","x"), ba) &&
          has(results("z","Z","Z","Z"), ba) && has(results("z","z","other","z"), ba) &&
          has(results("z","","other","z"), ba), "missing, unknown or duplicate ID reordered results");

    p = prompt(R"({"messages":[{"role":"assistant","tool_calls":[{"id":"z","function":{"name":"read"}},
        {"id":"a","function":{"name":"ls"}}]},{"role":"tool","content":[{"id":"a","output":"B"},{"tool_call_id":"z","output":"A"}]}]})");
    CHECK(has(p, ab), "list of outputs: %s", p.c_str());
    p = prompt(R"({"input":[{"type":"function_call","id":"fc1","call_id":"z","name":"read","arguments":"{}"},
        {"type":"function_call","id":"fc2","call_id":"a","name":"ls","arguments":"{}"},
        {"type":"function_call_output","call_id":"a","output":"B"},
        {"type":"function_call_output","call_id":"z","output":"A"}]})", "/v1/responses");
    CHECK(has(p, ab), "responses call_id: %s", p.c_str());
    p = prompt(R"({"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"z","name":"read","input":{}},
        {"type":"tool_use","id":"a","name":"ls","input":{}}]},{"role":"user","content":[
        {"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"B"}]},
        {"type":"tool_result","tool_use_id":"z","content":"A"},{"type":"text","text":"more"}]}]})", "/v1/messages");
    CHECK(has(p, ab + "<|user|>more"), "messages tool_use_id: %s", p.c_str());

    for (const char* stream : {"false", "true"}) {
        reply("<tool_call>read</tool_call><tool_call>ls</tool_call>");
        const auto first = post("/v1/responses", std::string(R"({"input":"go","stream":)") + stream + "}");
        const auto start = first.find("\"id\":\"resp_") + 6;
        const auto id = first.substr(start, first.find('"', start) - start);
        CHECK(has(first, "call_" + id + "_0") && has(first, "call_" + id + "_1"), "missing call ids");
        p = prompt("{\"previous_response_id\":\"" + id + R"(","input":[{"type":"function_call_output","call_id":"call_)" +
            id + R"(_1","output":"B"},{"type":"function_call_output","call_id":"call_)" + id + R"(_0","output":"A"}]})", "/v1/responses");
        CHECK(has(p, ab), "stored results (stream %s): %s", stream, p.c_str());
    }

    // The same when the server keeps the conversation.
    for (const char* stream : {"false", "true"}) {
        reply("Looking.<tool_call>ls<arg_key>d</arg_key><arg_value>/x</arg_value></tool_call>");
        const std::string first = post("/v1/responses", std::string(R"({"input":"go","stream":)") + stream + "}");
        const size_t at = first.find("\"id\":\"resp_") + 5;
        p = prompt("{\"previous_response_id\":" + first.substr(at, first.find('"', at + 1) + 1 - at) +
                   R"(,"input":[{"type":"function_call_output","call_id":"c","output":"AAA"}]})", "/v1/responses");
        CHECK(has(p, "<|user|>go<|assistant|><think></think>Looking.<tool_call>ls<arg_key>d</arg_key><arg_value>/x</arg_value></tool_call><|observation|>"
                     "<tool_response>AAA</tool_response>"), "stored history (stream %s) was: %s", stream, p.c_str());
    }

    // The limit is per reply, even across text. A call to an unknown tool counts like any other.
    for (const std::string path : {"/v1/chat/completions", "/v1/responses", "/v1/messages"}) {
        const bool chat = has(path, "chat"), messages = has(path, "messages");
        const std::string tools = chat ?
            R"("tools":[{"type":"function","function":{"name":"list"}},{"type":"function","function":{"name":"read"}}],)" :
            messages ? R"("tools":[{"name":"list","input_schema":{"type":"object"}},{"name":"read","input_schema":{"type":"object"}}],)" :
            R"("tools":[{"type":"function","name":"list"},{"type":"function","name":"read"}],)";
        const std::string end = chat || messages ? R"("messages":[{"role":"user","content":"Check the files"}]})" :
                                                  R"("input":"Check the files"})";
        for (bool stream : {false, true}) {
            for (const std::string mode : {"default", "parallel", "null", "single", "named", "unlisted"}) {
                const bool named = mode == "named", unlisted = mode == "unlisted";
                const bool single = named || unlisted || mode == "single";
                std::string opts;
                if (messages && mode != "default") {
                    opts = named ? R"("tool_choice":{"type":"tool","name":"read",)" : R"("tool_choice":{"type":"auto",)";
                    opts += R"("disable_parallel_tool_use":)";
                    opts += mode == "null" ? "null}," : single ? "true}," : "false},";
                } else if (mode != "default") {
                    if (named) opts = chat ? R"("tool_choice":{"type":"function","function":{"name":"read"}},)" :
                                             R"("tool_choice":{"type":"function","name":"read"},)";
                    opts += R"("parallel_tool_calls":)";
                    opts += mode == "null" ? "null," : single ? "false," : "true,";
                }
                const std::string first = unlisted ? "other" : "list";
                reply(std::string(chat ? "plan</think>" : "") + "Start.<tool_call>" + first +
                      "<arg_key>path</arg_key><arg_value>folder</arg_value></tool_call>"
                      "<tool_call>read<arg_key>path</arg_key><arg_value>note</arg_value></tool_call>Between."
                      "<tool_call>read<arg_key>path</arg_key><arg_value>extra</arg_value></tool_call>" +
                      "Done.");
                const auto wire = post(path, (stream ? R"({"stream":true,)" : "{") + opts + tools + end);
                const auto label = path + " " + mode + (stream ? " stream" : " whole");
                const std::string want = !single ? "listreadread" : named ? "read" : unlisted ? "other" : "list";
                CHECK(has(wire, "200 OK"), "%s refused", label.c_str());
                if (stream && !chat && !messages) {
                    for (const std::string kind : {"output_item.added", "output_item.done", "completed"}) {
                        std::string names;
                        const auto event = "event: response." + kind + "\n";
                        for (size_t i = 0; (i = wire.find(event, i)) != std::string::npos; ++i)
                            names += joined(wire.substr(i, wire.find("\n\n", i) - i), "name");
                        CHECK(names == want, "%s wrong calls in %s", label.c_str(), kind.c_str());
                    }
                } else {
                    CHECK(joined(wire, "name") == want, "%s returned the wrong calls", label.c_str());
                }
                CHECK(has(wire, "extra") == !single, "%s repeated a call", label.c_str());
                const auto text = joined(wire, chat ? "content" : messages ? "text" : "output_text");
                CHECK(has(text, "Start.") && has(text, "Between.Done."), "%s lost surrounding text", label.c_str());
                if (chat || messages) continue;
                const auto start = wire.find("\"id\":\"resp_") + 6;
                const auto id = wire.substr(start, wire.find('"', start) - start);
                const auto get = send_raw("GET /v1/responses/" + id + " HTTP/1.1\r\n\r\n", 4096);
                CHECK(has(get, "200 OK") && has(wire, get.substr(get.find("\r\n\r\n") + 4)) && joined(get, "name") == want,
                      "%s GET disagrees", label.c_str());
                reply("OK");
                p = prompt("{\"previous_response_id\":\"" + id + R"(","input":[{"type":"function_call_output","call_id":"call_)" +
                           id + R"(_0","output":"OK"}]})", "/v1/responses");
                CHECK(has(p, "extra") == !single && has(p, named ? "note" : "folder") &&
                      has(p, "Between.") && has(p, "Done."), "%s saved the wrong turn", label.c_str());
            }
        }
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
