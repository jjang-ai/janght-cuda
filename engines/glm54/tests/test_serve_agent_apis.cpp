// Comprehensive CPU unit tests for GLM-5.4 Phase 2 Production Agent APIs:
//   1. O(N) SpecialTokenTrie parity + linear scaling on 100KB adversarial '<' input
//   2. Compiled JSON Schema FSM + 256-slot FNV-1a Bitmask LRU + thinking passthrough
//   3. Stateful /v1/responses (POST, previous_response_id, 404, store:false, GET, DELETE, instructions, stream, text.format)
//   4. Anthropic POST /v1/messages (streaming & non-streaming, exact stop_sequence across token boundaries) + OpenAI stop
//   5. 4 ms Zero-Overhead Smooth SSE Token Pacer (GLM54_SSE_PACE_MS, active_prefills, Token 0 TTFT, terminal flush)
//
// Compile & run:
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter -Iengines/glm54/include engines/glm54/tests/test_serve_agent_apis.cpp -o /tmp/t_agent -lpthread && /tmp/t_agent

#define main glm54_serve_main
#include "../serve/glm54_serve.cpp"
#undef main

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// Mock Engine supporting BOTH unconstrained generate() and constrained logit masking!
// ============================================================================
static std::vector<int32_t> g_reply, g_prompt;
static glm54_sample_params_t g_sp;
static int g_rc = 0;
static int g_generated_steps = 0;
static int g_cancel_fd = -1;
static int g_constrained_calls = 0;

// Scripted logit preferences for constrained tests: at step k, prefers these token IDs in order,
// PLUS deliberately gives highest raw logit to an adversarial invalid token to prove masking works!
static std::vector<int32_t> g_constrained_preferred;
static int32_t g_adversarial_tok = -1;

extern "C" {
int glm54_engine_open(const glm54_config_t*, glm54_engine_t** out) {
    *out = reinterpret_cast<glm54_engine_t*>(&g_rc);
    return 0;
}
void glm54_engine_close(glm54_engine_t*) {}

int glm54_engine_generate(glm54_engine_t*, const int32_t* p, size_t n, const glm54_sample_params_t* sp,
                          glm54_token_cb_t cb, void* u, glm54_gen_stats_t* st) {
    g_prompt.assign(p, p + n);
    g_sp = *sp;
    g_generated_steps = 0;
    if (g_rc) return g_rc;
    int gen = 0;
    for (int32_t t : g_reply) {
        ++gen;
        ++g_generated_steps;
        if (gen == 2 && g_cancel_fd >= 0) ::shutdown(g_cancel_fd, SHUT_RDWR);
        const bool fin = glm54::is_eos_token(t) || gen >= sp->max_tokens;
        if (cb(t, fin ? 1 : 0, u) || fin) break;
    }
    if (st) {
        st->prompt_tokens = static_cast<uint32_t>(n);
        st->generated_tokens = static_cast<uint32_t>(gen);
    }
    return 0;
}

int glm54_engine_generate_constrained(
    glm54_engine_t* eng,
    const int32_t* p,
    size_t n,
    const glm54_sample_params_t* sp,
    glm54_token_cb_t cb,
    void* u,
    glm54_logit_mask_cb_t mask_cb,
    void* mask_ctx,
    glm54_gen_stats_t* st)
{
    if (mask_cb == nullptr) {
        return glm54_engine_generate(eng, p, n, sp, cb, u, st);
    }
    ++g_constrained_calls;
    g_prompt.assign(p, p + n);
    g_sp = *sp;
    g_generated_steps = 0;
    if (g_rc) return g_rc;

    const size_t V = static_cast<size_t>(glm54::kVocabSize);
    const size_t W = (V + 63) / 64;
    std::vector<uint64_t> mask_bits(W, 0ULL);
    std::vector<float> logits(V, -10.0f);

    int32_t prev_tok = -1;
    int gen = 0;
    for (int step = 0; step < sp->max_tokens; ++step) {
        std::fill(logits.begin(), logits.end(), -10.0f);
        // Deliberately place highest raw logit on adversarial invalid token (and premature EOS)!
        if (g_adversarial_tok >= 0 && static_cast<size_t>(g_adversarial_tok) < V) {
            logits[static_cast<size_t>(g_adversarial_tok)] = 50.0f;
        }
        logits[static_cast<size_t>(glm54::kEosTokenIds[0])] = 40.0f;
        // Place scripted preferred token at logit 20.0f (valid when allowed by FSM!)
        if (static_cast<size_t>(step) < g_constrained_preferred.size()) {
            int32_t pref = g_constrained_preferred[static_cast<size_t>(step)];
            if (pref >= 0 && static_cast<size_t>(pref) < V) {
                logits[static_cast<size_t>(pref)] = 20.0f;
            }
        }

        int mrc = mask_cb(prev_tok, V, mask_bits.data(), mask_ctx);
        if (mrc < 0) return mrc;
        if (mrc > 0) {
            bool any = false;
            for (size_t w = 0; w < W; ++w) {
                if (mask_bits[w] != 0ULL) { any = true; break; }
            }
            if (any) {
                for (size_t v = 0; v < V; ++v) {
                    if (((mask_bits[v >> 6] >> (v & 63)) & 1ULL) == 0ULL) {
                        logits[v] = -1e30f;
                    }
                }
            }
        }
        // Greedy argmax over masked logits
        int32_t best = 0;
        float best_v = logits[0];
        for (size_t v = 1; v < V; ++v) {
            if (logits[v] > best_v) { best_v = logits[v]; best = static_cast<int32_t>(v); }
        }
        prev_tok = best;
        ++gen;
        ++g_generated_steps;
        const bool fin = glm54::is_eos_token(best) || gen >= sp->max_tokens;
        if (cb(best, fin ? 1 : 0, u) || fin) break;
    }
    if (st) {
        st->prompt_tokens = static_cast<uint32_t>(n);
        st->generated_tokens = static_cast<uint32_t>(gen);
    }
    return 0;
}
} // extern "C"

using namespace glm54::serve;
using namespace glm54::json_fsm;

static HfBpeTokenizer tok;
static std::mutex eng_mu;
static int fails = 0;

#define CHECK(c, ...) do { \
    if (!(c)) { \
        ++fails; \
        std::printf("FAIL (%s:%d): ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__); \
        std::printf("\n"); \
    } \
} while (0)

static void load_tokenizer() {
    std::string vocab, added;
    int extra = 256, id = 300;
    for (int b = 0; b < 256; ++b) {
        const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b != 173);
        std::string u;
        append_utf8(u, static_cast<uint32_t>(keep ? b : extra++));
        vocab += (b ? ",\"" : "\"") + json_escape(u) + "\":" + std::to_string(b);
    }
    for (const char* s : {
        "[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>",
        "<arg_value>", "</arg_value>", "<|", "<|system|>extra"
    }) {
        const bool special = s[0] == '[' || (s[0] == '<' && (s[1] == '|' || s[1] == 's'));
        added += "{\"id\":" + std::to_string(id++) + ",\"content\":\"" + s + "\",\"special\":" + (special ? "true" : "false") + "},";
    }
    added += "{\"id\":" + std::to_string(glm54::kEosTokenIds[0]) + ",\"content\":\"<|endoftext|>\",\"special\":true}";
    char path[] = "/tmp/glm54_agent_tok_XXXXXX";
    ::close(::mkstemp(path));
    std::ofstream(path) << "{\"added_tokens\":[" << added << "],\"model\":{\"vocab\":{" << vocab << "},\"merges\":[]}}";
    CHECK(tok.load(path), "tokenizer did not load");
    ::unlink(path);
}

static void set_reply(const std::string& s, bool eos = true) {
    g_reply = tok.encode(s);
    if (eos) g_reply.push_back(glm54::kEosTokenIds[0]);
}

static std::string http_req(const std::string& method, const std::string& path, const std::string& body = "", bool cancel = false) {
    int sv[2];
    ::socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    if (cancel) g_cancel_fd = sv[1];
    std::thread th([&] { handle_client(sv[0], nullptr, tok, eng_mu, "glm54-test"); });
    std::string r = method + " " + path + " HTTP/1.1\r\n";
    if (!body.empty() || method == "POST") {
        r += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    r += "\r\n" + body;
    ::send(sv[1], r.data(), r.size(), 0);
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = ::recv(sv[1], buf, sizeof(buf), 0)) > 0;) {
        out.append(buf, static_cast<size_t>(n));
    }
    th.join();
    g_cancel_fd = -1;
    ::close(sv[1]);
    return out;
}

static std::string http_body(const std::string& resp) {
    size_t p = resp.find("\r\n\r\n");
    return (p == std::string::npos) ? "" : resp.substr(p + 4);
}

static bool has(const std::string& s, const std::string& w) {
    return s.find(w) != std::string::npos;
}

static std::string extract_jstr_field(const std::string& json, const std::string& key) {
    std::string pat = "\"" + key + "\":\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return "";
    p += pat.size() - 1;
    std::string out;
    parse_jstr(json, p, out);
    return out;
}

static std::string joined_delta(const std::string& sse, const std::string& key) {
    std::string out, part;
    std::string pat = "\"" + key + "\":\"";
    for (size_t p = 0; (p = sse.find(pat, p)) != std::string::npos;) {
        p += pat.size() - 1;
        if (parse_jstr(sse, p, part)) out += part;
    }
    return out;
}

// ============================================================================
// TEST 1: O(N) SpecialTokenTrie Parity + 100KB Adversarial '<' Linear Scaling
// ============================================================================
static void test_special_token_trie() {
    std::printf("[Test 1] SpecialTokenTrie parity & 100KB adversarial scaling...\n");

    std::vector<std::pair<std::string, int32_t>> specials = {
        {"<|system|>extra", 1001},
        {"<|system|>",      1002},
        {"<|user|>",        1003},
        {"<|assistant|>",   1004},
        {"<|",              1005},
        {"<think>",         1006},
        {"</think>",        1007},
        {"[gMASK]",         1008},
        {"<sop>",           1009},
    };
    std::sort(specials.begin(), specials.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    SpecialTokenTrie trie;
    trie.build(specials);

    // 1-cycle start_mask checks
    CHECK(trie.could_start('<'), "start_mask should contain '<'");
    CHECK(trie.could_start('['), "start_mask should contain '['");
    CHECK(!trie.could_start('a'), "start_mask should reject 'a'");
    CHECK(!trie.could_start(' '), "start_mask should reject ' '");
    CHECK(!trie.could_start(0xFF), "start_mask should reject 0xFF");

    // Reference linear scanner for exact longest-match parity
    auto linear_scan = [&](const std::string& text) {
        std::vector<std::pair<size_t, int32_t>> res;
        size_t pos = 0;
        while (pos < text.size()) {
            bool matched = false;
            for (const auto& sp : specials) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    res.push_back({pos, sp.second});
                    pos += sp.first.size();
                    matched = true;
                    break;
                }
            }
            if (!matched) ++pos;
        }
        return res;
    };
    auto trie_scan = [&](const std::string& text) {
        std::vector<std::pair<size_t, int32_t>> res;
        size_t pos = 0;
        while (pos < text.size()) {
            int32_t id = -1;
            size_t len = 0;
            if (trie.match_longest(text.data() + pos, text.size() - pos, id, len)) {
                res.push_back({pos, id});
                pos += len;
            } else {
                ++pos;
            }
        }
        return res;
    };

    const std::vector<std::string> corpus = {
        "",
        "plain ascii text without any specials 12345",
        "[gMASK]<sop><|system|>hello<|user|>hi<|assistant|><think>x</think>ok",
        "<|system|>extra and <|system|>x and <|sys and <|",
        "<<<<<|<<<<<think<<<[gMAS<<</think>",
        "<|system|><|system|>extra<|system|><|user|>",
        "caf\u00e9 \u4f60\u597d <|assistant|><think></think>"
    };
    for (const auto& s : corpus) {
        CHECK(trie_scan(s) == linear_scan(s), "trie mismatch on input: %s", s.c_str());
    }

    // Verify longest-match vs prefix directly through HfBpeTokenizer::encode
    auto enc_extra = tok.encode("<|system|>extra<|sys");
    CHECK(enc_extra.size() == 5, "expected 5 tokens (<|system|>extra, <|, s, y, s), got %zu", enc_extra.size());
    CHECK(tok.decode(enc_extra) == "<|system|>extra<|sys", "roundtrip mismatch: %s", tok.decode(enc_extra).c_str());

    // 100KB adversarial '<' scaling test with 512 synthetic '<special_NNNN>' entries in trie
    std::vector<std::pair<std::string, int32_t>> big_specials = specials;
    for (int k = 0; k < 512; ++k) {
        big_specials.push_back({"<special_token_key_" + std::to_string(k) + ">", 2000 + k});
    }
    SpecialTokenTrie big_trie;
    big_trie.build(big_specials);

    const std::string adv_10k(10000, '<');
    const std::string adv_100k(100000, '<');

    auto bench_trie_scan = [&](const std::string& input) {
        auto t0 = std::chrono::steady_clock::now();
        size_t hits = 0;
        for (size_t pos = 0; pos < input.size(); ) {
            int32_t id = -1;
            size_t len = 0;
            if (big_trie.match_longest(input.data() + pos, input.size() - pos, id, len)) {
                ++hits;
                pos += len;
            } else {
                ++pos;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        CHECK(hits == 0, "unexpected special match in pure '<' input");
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const double ms_10k  = bench_trie_scan(adv_10k);
    const double ms_100k = bench_trie_scan(adv_100k);
    CHECK(ms_100k < 50.0, "100KB adversarial '<' trie scan too slow: %.3f ms", ms_100k);
    // Strict linear scaling (10x input -> should be well under 30x time even with OS noise)
    const double ratio = ms_100k / std::max(ms_10k, 0.02);
    CHECK(ratio < 30.0, "non-linear scaling detected: 10KB=%.3f ms, 100KB=%.3f ms, ratio=%.2f", ms_10k, ms_100k, ratio);

    // Also test full HfBpeTokenizer::encode on 100KB '<' input!
    auto te0 = std::chrono::steady_clock::now();
    auto enc_100k = tok.encode(adv_100k);
    auto te1 = std::chrono::steady_clock::now();
    const double enc_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();
    CHECK(enc_100k.size() == 100000, "expected 100000 '<' tokens, got %zu", enc_100k.size());
    CHECK(enc_ms < 200.0, "100KB '<' HfBpeTokenizer::encode too slow: %.3f ms", enc_ms);
    std::printf("  [OK] SpecialTokenTrie 10KB=%.3fms, 100KB=%.3fms (encode 100KB=%.3fms)\n", ms_10k, ms_100k, enc_ms);
}

// ============================================================================
// TEST 1b: BPE merges, same tokens as a plain rescan & no quadratic time on one long chunk
// ============================================================================
static void test_bpe_long_chunk() {
    std::printf("[Test 1b] BPE merge order & 30KB chunk...\n");
    // Letters a..d plus random merges of pieces that exist already.
    std::vector<std::string> pieces = {"a", "b", "c", "d"};
    std::unordered_map<std::string, int> rank;
    std::string merges;
    uint32_t rng = 7;
    auto rnd = [&](size_t n) { rng = rng * 1103515245u + 12345u; return static_cast<size_t>(rng >> 16) % n; };
    while (rank.size() < 60) {
        const std::string a = pieces[rnd(pieces.size())], b = pieces[rnd(pieces.size())];
        if (a.size() + b.size() > 6 || !rank.emplace(a + ' ' + b, static_cast<int>(rank.size())).second) continue;
        merges += (merges.empty() ? "\"" : ",\"") + a + " " + b + "\"";
        if (std::find(pieces.begin(), pieces.end(), a + b) == pieces.end()) pieces.push_back(a + b);
    }
    std::string vocab;
    for (size_t i = 0; i < pieces.size(); ++i) vocab += (i ? ",\"" : "\"") + pieces[i] + "\":" + std::to_string(i);
    char path[] = "/tmp/glm54_bpe_tok_XXXXXX";
    ::close(::mkstemp(path));
    std::ofstream(path) << "{\"model\":{\"vocab\":{" << vocab << "},\"merges\":[" << merges << "]}}";
    HfBpeTokenizer t;
    CHECK(t.load(path), "BPE tokenizer did not load");
    ::unlink(path);

    auto text = [&](size_t n) { std::string s; while (s.size() < n) s += static_cast<char>('a' + rnd(4)); return s; };
    for (int it = 0; it < 2000; ++it) {
        const std::string s = text(1 + rnd(40));
        std::vector<std::string> syms;
        for (char c : s) syms.emplace_back(1, c);
        for (;;) {
            int best = 1 << 30;
            size_t at = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                const auto f = rank.find(syms[i] + ' ' + syms[i + 1]);
                if (f != rank.end() && f->second < best) { best = f->second; at = i; }
            }
            if (best == 1 << 30) break;
            syms[at] += syms[at + 1];
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(at + 1));
        }
        std::vector<int32_t> want;
        for (const auto& p : syms) want.push_back(static_cast<int32_t>(std::find(pieces.begin(), pieces.end(), p) - pieces.begin()));
        if (t.encode(s) != want) { CHECK(false, "BPE merged '%s' differently", s.c_str()); break; }
    }
    const std::string big = text(30000);
    const auto t0 = std::chrono::steady_clock::now();
    t.encode(big);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 1000.0, "encoding 30KB without a break took %.0f ms", ms);
    std::printf("  [OK] BPE 30KB chunk=%.1fms\n", ms);
}

// ============================================================================
// TEST 2: Exhaustive JSON Schema FSM + 256-Slot FNV-1a Bitmask LRU
// ============================================================================
static void test_json_schema_fsm_exhaustive() {
    std::printf("[Test 2] JSON Schema FSM + 256-slot FNV-1a Bitmask LRU...\n");

    auto compile_ok = [](const std::string& s) {
        std::string err;
        auto sc = CompiledSchema::compile(s, &err);
        CHECK(sc != nullptr, "compile failed (%s) for schema: %s", err.c_str(), s.c_str());
        return sc;
    };

    // 2a. Plain json_object mode
    {
        auto sc = CompiledSchema::make_json_object();
        CHECK(JsonFsmSession::validate_json(*sc, "{}"), "empty object");
        CHECK(JsonFsmSession::validate_json(*sc, "  {\"a\": 1, \"b\": [true, false, null, -3.14e+2, {\"k\": \"v\\n\\u0041\"}]} \n"), "nested object");
        CHECK(!JsonFsmSession::validate_json(*sc, "[]"), "array rejected in json_object");
        CHECK(!JsonFsmSession::validate_json(*sc, "\"str\""), "string rejected in json_object");
        CHECK(!JsonFsmSession::validate_json(*sc, "42"), "number rejected in json_object");
        CHECK(!JsonFsmSession::validate_json(*sc, "{\"a\":1,}"), "trailing comma rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, "{\"a\":01}"), "leading zero rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, "{a:1}"), "unquoted key rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, "{\"a\":1"), "unclosed object rejected");
    }

    // 2b. properties, required (64-bit mask), additionalProperties: false, integer, number, boolean, null, string
    {
        auto sc = compile_ok(R"({
            "type": "object",
            "properties": {
                "name":  {"type": "string"},
                "age":   {"type": "integer"},
                "score": {"type": "number"},
                "ok":    {"type": "boolean"},
                "empty": {"type": "null"}
            },
            "required": ["name", "age"],
            "additionalProperties": false
        })");
        CHECK(JsonFsmSession::validate_json(*sc, R"({"name":"Alice","age":30})"), "minimal required valid");
        CHECK(JsonFsmSession::validate_json(*sc, R"({"age":0,"name":"A\"B\n","score":-12.5e-2,"ok":true,"empty":null})"), "all fields valid");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({})"), "missing required rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"name":"Alice"})"), "missing age rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"name":"Alice","age":30,"extra":1})"), "additionalProperties:false rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"name":"Alice","name":"Bob","age":30})"), "duplicate key rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"name":"Alice","age":30.5})"), "float in integer rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"name":"Alice","age":01})"), "leading zero integer rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"name":"Alice","age":30,"score":1.})"), "dangling decimal rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"name":"Alice","age":30,"ok":"true"})"), "string in boolean rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"name":"Alice","age":30,"empty":false})"), "false in null rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, "{\"name\":\"a\nb\",\"age\":1}"), "unescaped newline in string rejected");
    }

    // 2c. 64-bit required_mask high bit test (60 properties, bits 0, 31, 59 required!)
    {
        std::string props;
        for (int k = 0; k < 60; ++k) {
            char name[8];
            std::snprintf(name, sizeof(name), "p%02d", k);
            if (k) props += ",";
            props += "\"" + std::string(name) + "\":{\"type\":\"integer\"}";
        }
        auto sc = compile_ok("{\"type\":\"object\",\"properties\":{" + props +
                             "},\"required\":[\"p00\",\"p31\",\"p59\"],\"additionalProperties\":false}");
        CHECK(JsonFsmSession::validate_json(*sc, R"({"p00":1,"p31":2,"p59":3})"), "64-bit required bits 0,31,59 accepted");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"p00":1,"p31":2})"), "missing bit 59 rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"p00":1,"p59":3})"), "missing bit 31 rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"p31":2,"p59":3})"), "missing bit 0 rejected");
    }

    // 2d. additionalProperties: subschema
    {
        auto sc = compile_ok(R"({
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
            "additionalProperties": {"type": "integer"}
        })");
        CHECK(JsonFsmSession::validate_json(*sc, R"({"id":"abc","x":1,"y":-42})"), "additionalProperties subschema accepted");
        CHECK(!JsonFsmSession::validate_json(*sc, R"({"id":"abc","x":"bad"})"), "additionalProperties subschema rejected string");
    }

    // 2e. type arrays (["string", "null"] and nullable object)
    {
        auto sc = compile_ok(R"({"type":["string","null"]})");
        CHECK(JsonFsmSession::validate_json(*sc, R"("hello")"), "type array string accepted");
        CHECK(JsonFsmSession::validate_json(*sc, R"(null)"), "type array null accepted");
        CHECK(!JsonFsmSession::validate_json(*sc, R"(123)"), "type array int rejected");

        auto sc_obj = compile_ok(R"({
            "type": ["object", "null"],
            "properties": {"k": {"type": "integer"}},
            "required": ["k"],
            "additionalProperties": false
        })");
        CHECK(JsonFsmSession::validate_json(*sc_obj, "null"), "nullable object null");
        CHECK(JsonFsmSession::validate_json(*sc_obj, R"({"k":7})"), "nullable object valid");
        CHECK(!JsonFsmSession::validate_json(*sc_obj, "{}"), "nullable object missing required rejected");
    }

    // 2f. enum & const
    {
        auto sc = compile_ok(R"({"enum":["red","green","blue",1,10,true,null]})");
        CHECK(JsonFsmSession::validate_json(*sc, R"("red")"), "enum red");
        CHECK(JsonFsmSession::validate_json(*sc, R"("green")"), "enum green");
        CHECK(JsonFsmSession::validate_json(*sc, R"(1)"), "enum 1");
        CHECK(JsonFsmSession::validate_json(*sc, R"(10)"), "enum 10");
        CHECK(JsonFsmSession::validate_json(*sc, R"(true)"), "enum true");
        CHECK(JsonFsmSession::validate_json(*sc, R"(null)"), "enum null");
        CHECK(!JsonFsmSession::validate_json(*sc, R"("yellow")"), "enum yellow rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"(100)"), "enum 100 rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, R"(false)"), "enum false rejected");

        auto sc_c = compile_ok(R"({"const":"v2"})");
        CHECK(JsonFsmSession::validate_json(*sc_c, R"("v2")"), "const v2");
        CHECK(!JsonFsmSession::validate_json(*sc_c, R"("v1")"), "const v1 rejected");
    }

    // 2g. array / items / minItems / maxItems
    {
        auto sc = compile_ok(R"({"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3})");
        CHECK(JsonFsmSession::validate_json(*sc, "[1]"), "array len 1");
        CHECK(JsonFsmSession::validate_json(*sc, "[1, -2, 30]"), "array len 3");
        CHECK(!JsonFsmSession::validate_json(*sc, "[]"), "array len 0 rejected by minItems");
        CHECK(!JsonFsmSession::validate_json(*sc, "[1,2,3,4]"), "array len 4 rejected by maxItems");
        CHECK(!JsonFsmSession::validate_json(*sc, "[1,\"x\"]"), "array bad item rejected");
        CHECK(!JsonFsmSession::validate_json(*sc, "[1,]"), "array trailing comma rejected");
    }

    // 2h. anyOf, oneOf (disjoint + overlapping), and $defs/$ref
    {
        auto sc_any = compile_ok(R"({"anyOf":[{"type":"string"},{"type":"integer"}]})");
        CHECK(JsonFsmSession::validate_json(*sc_any, R"("ok")"), "anyOf string");
        CHECK(JsonFsmSession::validate_json(*sc_any, "42"), "anyOf integer");
        CHECK(!JsonFsmSession::validate_json(*sc_any, "3.14"), "anyOf float rejected");
        CHECK(!JsonFsmSession::validate_json(*sc_any, "true"), "anyOf bool rejected");

        auto sc_one_disj = compile_ok(R"({
            "oneOf": [
                {"type":"object","properties":{"kind":{"const":"a"},"v":{"type":"integer"}},"required":["kind","v"],"additionalProperties":false},
                {"type":"object","properties":{"kind":{"const":"b"},"s":{"type":"string"}},"required":["kind","s"],"additionalProperties":false}
            ]
        })");
        CHECK(JsonFsmSession::validate_json(*sc_one_disj, R"({"kind":"a","v":5})"), "oneOf branch A");
        CHECK(JsonFsmSession::validate_json(*sc_one_disj, R"({"kind":"b","s":"hi"})"), "oneOf branch B");
        CHECK(!JsonFsmSession::validate_json(*sc_one_disj, R"({"kind":"a","s":"hi"})"), "oneOf mismatched branch rejected");

        auto sc_one_ov = compile_ok(R"({"oneOf":[{"type":"integer"},{"type":"number"}]})");
        CHECK(!JsonFsmSession::validate_json(*sc_one_ov, "42"), "oneOf overlapping 42 matches 2 branches -> rejected");
        CHECK(JsonFsmSession::validate_json(*sc_one_ov, "42.5"), "oneOf overlapping 42.5 matches 1 branch -> accepted");

        auto sc_ref = compile_ok(R"({
            "$defs": {
                "Pt": {"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x","y"],"additionalProperties":false}
            },
            "type": "object",
            "properties": {"p": {"$ref": "#/$defs/Pt"}},
            "required": ["p"],
            "additionalProperties": false
        })");
        CHECK(JsonFsmSession::validate_json(*sc_ref, R"({"p":{"x":1,"y":2}})"), "$ref accepted");
        CHECK(!JsonFsmSession::validate_json(*sc_ref, R"({"p":{"x":1}})"), "$ref missing required rejected");
    }

    // 2i. Thinking-mode passthrough + EOS gating + 256-slot FNV-1a Bitmask LRU
    {
        BitmaskLruCache cache(BitmaskLruCache::kCapacity);
        CHECK(cache.capacity() == 256, "LRU capacity must be 256");

        auto sc = compile_ok(R"({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        })");
        auto bit_set = [](const std::vector<uint64_t>& bits, int32_t tid) {
            return ((bits[static_cast<size_t>(tid) >> 6] >> (tid & 63)) & 1ULL) != 0ULL;
        };

        const int32_t tok_a    = tok.encode("a")[0];
        const int32_t tok_lb   = tok.encode("{")[0];
        const int32_t tok_ws   = tok.encode("\n")[0];
        const int32_t tok_eos  = glm54::kEosTokenIds[0];
        const int32_t tok_th_c = tok.encode("</think>")[0];

        JsonFsmSession sess(sc, tok.vocab_index(), cache, /*start_in_think=*/true);
        CHECK(sess.in_thinking(), "should start in thinking mode");
        auto bm_th0 = sess.allowed_bitmask();
        CHECK(bit_set(*bm_th0, tok_a), "thinking mode allows arbitrary prose 'a'");
        CHECK(bit_set(*bm_th0, tok_th_c), "thinking mode allows </think>");
        CHECK(!bit_set(*bm_th0, tok_eos), "thinking mode must disallow EOS before JSON");

        // Advance thinking prose -> cache hit!
        sess.advance_bytes("Thinking freely: 1+1=2!");
        auto bm_th1 = sess.allowed_bitmask();
        CHECK(cache.hits() >= 1, "thinking passthrough should hit Bitmask LRU");
        CHECK(*bm_th0 == *bm_th1, "cached bitmask matches");

        // Close thinking via single </think> token
        sess.advance_token(tok_th_c);
        CHECK(!sess.in_thinking(), "should exit thinking mode after </think>");
        auto bm_start = sess.allowed_bitmask();
        CHECK(bit_set(*bm_start, tok_lb), "after </think>, '{' must be allowed");
        CHECK(bit_set(*bm_start, tok_ws), "after </think>, leading whitespace must be allowed");
        CHECK(!bit_set(*bm_start, tok_a), "after </think>, non-JSON 'a' must be disallowed");
        CHECK(!bit_set(*bm_start, tok_eos), "after </think>, EOS must be disallowed before object closes");

        // Feed valid JSON up to before '}'
        sess.advance_bytes("\n{\"ok\": true");
        auto bm_mid = sess.allowed_bitmask();
        CHECK(!sess.is_accepting(), "unclosed object is not accepting");
        CHECK(!bit_set(*bm_mid, tok_eos), "EOS disallowed before '}'");

        // Close '}' -> EOS allowed!
        sess.advance_bytes("}");
        auto bm_done = sess.allowed_bitmask();
        CHECK(sess.is_accepting(), "closed object is accepting");
        CHECK(bit_set(*bm_done, tok_eos), "EOS MUST be allowed in accepting state");
        CHECK(!bit_set(*bm_done, tok_a), "trailing 'a' disallowed after object");

        // Split-token </think> test: "</" + "think>"
        JsonFsmSession sess2(sc, tok.vocab_index(), cache, /*start_in_think=*/true);
        sess2.advance_bytes("plan</");
        CHECK(sess2.in_thinking(), "partial '</' stays in thinking mode");
        sess2.advance_bytes("think>{\"ok\":false}");
        CHECK(!sess2.in_thinking() && sess2.is_accepting(), "split </think> + JSON accepted");

        // Repeat query on second session -> hits LRU cache!
        const uint64_t hits_before = cache.hits();
        auto bm_done2 = sess2.allowed_bitmask();
        CHECK(cache.hits() == hits_before + 1, "identical terminal state should hit 256-slot LRU");
        CHECK(*bm_done2 == *bm_done, "LRU bitmask exact equality");

        // Eviction test: insert 300 distinct schemas into 256-slot LRU -> size capped at 256
        BitmaskLruCache lru256(256);
        auto dummy_bits = std::make_shared<std::vector<uint64_t>>(4, 0xAAAAAAAAAAAAAAAAULL);
        for (uint64_t k = 0; k < 300; ++k) {
            lru256.put({k, k * 13 + 7, k * 31 + 3}, dummy_bits);
        }
        CHECK(lru256.size() == 256, "LRU must cap size at 256, got %zu", lru256.size());
        std::shared_ptr<const std::vector<uint64_t>> out_b;
        CHECK(!lru256.get({0, 7, 3}, out_b), "oldest entry 0 must have been evicted");
        CHECK(lru256.get({299, 299 * 13 + 7, 299 * 31 + 3}, out_b), "newest entry 299 must hit");
    }

    // 2j. End-to-end constrained HTTP decoding on /v1/chat/completions & /v1/responses
    {
        g_generate_constrained_hook = &glm54_engine_generate_constrained;
        g_constrained_calls = 0;
        g_adversarial_tok = tok.encode("Z")[0]; // invalid outside strings!

        // Chat completions with response_format json_schema + thinking passthrough!
        const std::string target_schema = R"({"type":"object","properties":{"city":{"type":"string"},"pop":{"type":"integer"}},"required":["city","pop"],"additionalProperties":false})";
        const std::string scripted = "let me check</think>{\"city\":\"Tokyo\",\"pop\":14}";
        g_constrained_preferred = tok.encode(scripted);
        g_constrained_preferred.push_back(glm54::kEosTokenIds[0]);

        std::string body = std::string(R"({"enable_thinking":true,"max_tokens":128,"messages":[{"role":"user","content":"city"}],)") +
                           R"("response_format":{"type":"json_schema","json_schema":{"name":"city_info","schema":)" + target_schema + "}}}";

        // Test with adversarial 'Z' on an enum-constrained city field: 'Z' is disallowed at EVERY step!
        const std::string enum_schema = R"({"type":"object","properties":{"city":{"enum":["Tokyo","Osaka"]},"pop":{"type":"integer"}},"required":["city","pop"],"additionalProperties":false})";
        g_adversarial_tok = tok.encode("Z")[0];
        g_constrained_preferred = tok.encode(R"({"city":"Tokyo","pop":14})");
        g_constrained_preferred.push_back(glm54::kEosTokenIds[0]);
        std::string body_enum = std::string(R"({"enable_thinking":false,"max_tokens":128,"messages":[{"role":"user","content":"city"}],)") +
                                R"("response_format":{"type":"json_schema","json_schema":{"name":"city_enum","schema":)" + enum_schema + "}}}";
        std::string resp = http_req("POST", "/v1/chat/completions", body_enum);
        CHECK(has(resp, "HTTP/1.1 200 OK"), "constrained chat enum failed: %s", resp.c_str());
        CHECK(g_constrained_calls == 1, "expected 1 constrained engine call, got %d", g_constrained_calls);
        std::string content = extract_jstr_field(http_body(resp), "content");
        auto sc_enum = compile_ok(enum_schema);
        CHECK(JsonFsmSession::validate_json(*sc_enum, content), "constrained chat enum failed schema: %s", content.c_str());
        CHECK(content == R"({"city":"Tokyo","pop":14})", "constrained enum exact output mismatch: %s", content.c_str());

        // Test with free-form string field and adversarial '\x01' (control char, illegal everywhere in JSON!)
        std::string body_nothink = std::string(R"({"enable_thinking":false,"max_tokens":128,"messages":[{"role":"user","content":"city"}],)") +
                                   R"("response_format":{"type":"json_schema","json_schema":{"name":"city_info","schema":)" + target_schema + "}}}";
        g_adversarial_tok = tok.encode(std::string(1, '\x01'))[0];
        resp = http_req("POST", "/v1/chat/completions", body_nothink);
        content = extract_jstr_field(http_body(resp), "content");
        auto sc = compile_ok(target_schema);
        CHECK(JsonFsmSession::validate_json(*sc, content), "constrained chat content failed schema: %s", content.c_str());
        CHECK(content == R"({"city":"Tokyo","pop":14})", "exact constrained output mismatch: %s", content.c_str());

        // Test streaming /v1/chat/completions with response_format json_schema
        std::string body_stream = std::string(R"({"stream":true,"enable_thinking":false,"max_tokens":128,"messages":[{"role":"user","content":"city"}],)") +
                                  R"("response_format":{"type":"json_schema","json_schema":{"name":"city_info","schema":)" + target_schema + "}}}";
        resp = http_req("POST", "/v1/chat/completions", body_stream);
        CHECK(has(resp, "HTTP/1.1 200 OK") && joined_delta(resp, "content") == R"({"city":"Tokyo","pop":14})",
              "streamed constrained chat mismatch: %s", joined_delta(resp, "content").c_str());

        // Multi-byte BPE token bitmask test (tokens spanning syntax boundaries like `": "`, `"true}"`, `"</think>\n{"`)
        {
            std::vector<std::string> mb_vocab = {
                "{\"", "ok", "\": ", "true}", "false}", "invalid", "}\n", "</think>\n{", "<|endoftext|>"
            };
            TokenVocabIndex mb_idx;
            mb_idx.build(
                mb_vocab.size(),
                [&](int32_t id) -> std::string { return (id == 8) ? "" : mb_vocab[static_cast<size_t>(id)]; },
                [](int32_t id) -> bool { return id == 8; });
            BitmaskLruCache mb_cache(256);
            auto sc_bool = compile_ok(R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})");
            JsonFsmSession mb_sess(sc_bool, mb_idx, mb_cache, /*start_in_think=*/true);
            auto allowed = [&](int32_t id) {
                auto bm = mb_sess.allowed_bitmask();
                return (((*bm)[static_cast<size_t>(id) >> 6] >> (id & 63)) & 1ULL) != 0ULL;
            };
            CHECK(allowed(5) && allowed(7) && !allowed(8), "mb thinking allows prose & </think>\\n{, blocks EOS");
            mb_sess.advance_token(7); // "</think>\n{"
            CHECK(!mb_sess.in_thinking(), "mb exited thinking on combined </think>\\n{ token");
            CHECK(!allowed(0) && !allowed(5) && !allowed(8), "after '{', '{\"' and 'invalid' and EOS disallowed");

            // Fresh non-thinking session walking multi-byte tokens: `{"` -> `ok` -> `": ` -> `true}` -> EOS!
            JsonFsmSession mb2(sc_bool, mb_idx, mb_cache, /*start_in_think=*/false);
            auto allowed2 = [&](int32_t id) {
                auto bm = mb2.allowed_bitmask();
                return (((*bm)[static_cast<size_t>(id) >> 6] >> (id & 63)) & 1ULL) != 0ULL;
            };
            CHECK(allowed2(0) && !allowed2(1) && !allowed2(5) && !allowed2(8), "mb start allows '{\"' only");
            mb2.advance_token(0); // `{"`
            CHECK(allowed2(1) && !allowed2(5), "mb key allows 'ok', blocks 'invalid'");
            mb2.advance_token(1); // `ok`
            CHECK(allowed2(2) && !allowed2(3), "mb after key allows '\": '");
            mb2.advance_token(2); // `": `
            CHECK(allowed2(3) && allowed2(4) && !allowed2(5) && !allowed2(8), "mb value allows 'true}'/'false}', blocks EOS");
            mb2.advance_token(3); // `true}`
            CHECK(mb2.is_accepting() && allowed2(8) && !allowed2(5), "mb closed allows EOS");
        }

        // Test thinking-mode passthrough end-to-end with adversarial '\x01' ONLY disallowed after </think>
        // (During thinking, model emits </think> immediately when preferred, or use adversarial EOS which is blocked during thinking!)
        g_adversarial_tok = glm54::kEosTokenIds[0]; // EOS has logit 50.0, blocked during thinking & mid-JSON, wins at accepting state!
        g_constrained_preferred = tok.encode(scripted);
        resp = http_req("POST", "/v1/chat/completions", body);
        CHECK(has(resp, "HTTP/1.1 200 OK"), "thinking constrained chat failed: %s", resp.c_str());
        std::string jbody = http_body(resp);
        CHECK(extract_jstr_field(jbody, "reasoning_content") == "let me check", "reasoning lost: %s", jbody.c_str());
        CHECK(extract_jstr_field(jbody, "content") == R"({"city":"Tokyo","pop":14})", "post-think JSON mismatch: %s", jbody.c_str());

        // Test plain json_object on /v1/chat/completions
        g_constrained_preferred = tok.encode(R"({"hello":"world"})");
        resp = http_req("POST", "/v1/chat/completions",
                        R"({"enable_thinking":false,"max_tokens":64,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"hi"}]})");
        CHECK(has(resp, "HTTP/1.1 200 OK"), "json_object failed: %s", resp.c_str());
        CHECK(extract_jstr_field(http_body(resp), "content") == R"({"hello":"world"})", "json_object content mismatch");

        // Test /v1/responses with text.format json_schema
        g_constrained_preferred = tok.encode(R"({"city":"Paris","pop":2})");
        std::string resp_req = std::string(R"({"input":"city","max_output_tokens":64,"text":{"format":{"type":"json_schema","name":"city_info","schema":)") +
                               target_schema + "}}}";
        resp = http_req("POST", "/v1/responses", resp_req);
        CHECK(has(resp, "HTTP/1.1 200 OK"), "constrained /v1/responses failed: %s", resp.c_str());
        CHECK(extract_jstr_field(http_body(resp), "output_text") == R"({"city":"Paris","pop":2})",
              "constrained /v1/responses output_text: %s", http_body(resp).c_str());

        // Test invalid schema returns HTTP 400
        resp = http_req("POST", "/v1/chat/completions",
                        R"({"response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":{"type":"bogus_type"}}},"messages":[{"role":"user","content":"hi"}]})");
        CHECK(has(resp, "HTTP/1.1 400"), "invalid schema should return 400, got: %s", resp.c_str());

        g_generate_constrained_hook = nullptr;
        g_adversarial_tok = -1;
    }
    std::printf("  [OK] JSON Schema FSM + 256-slot FNV-1a Bitmask LRU + constrained HTTP verified\n");
}

// ============================================================================
// TEST 3: Stateful /v1/responses + Bounded ResponseStore LRU
// ============================================================================
static void test_cancelled_responses() {
    for (bool stream : {false, true}) {
        default_response_store().clear();
        set_reply("Saved.");
        const auto first = http_body(http_req("POST", "/v1/responses", R"({"input":"Remember this."})"));
        const auto id = extract_jstr_field(first, "id");
        for (size_t i = 1; i < ResponseStore::kDefaultMaxEntries; ++i)
            http_req("POST", "/v1/responses", R"({"input":"Hello"})");
        CHECK(default_response_store().size() == ResponseStore::kDefaultMaxEntries, "store did not fill");

        // While thinking, a stream can see the disconnect before writing a delta.
        set_reply("checking the answer</think>Done.");
        const std::string body = stream ? R"({"input":"Explain","stream":true,"enable_thinking":true})"
                                        : R"({"input":"Explain"})";
        http_req("POST", "/v1/responses", body, true);
        CHECK(g_generated_steps == 2, "did not cancel during generation");
        CHECK(http_body(http_req("GET", "/v1/responses/" + id)) == first,
              "cancelled reply evicted the oldest chat (stream=%d)", stream);
    }
}

static void test_stateful_responses_api() {
    std::printf("[Test 3] Stateful /v1/responses & ResponseStore LRU...\n");
    default_response_store().clear();

    // 3a. POST /v1/responses with instructions & string input (default store: true)
    set_reply("First answer.");
    std::string r1 = http_req("POST", "/v1/responses",
                              R"({"input":"Hello turn 1","instructions":"Be concise","max_output_tokens":64})");
    CHECK(has(r1, "HTTP/1.1 200 OK"), "POST /v1/responses failed: %s", r1.c_str());
    std::string b1 = http_body(r1);
    std::string id1 = extract_jstr_field(b1, "id");
    CHECK(!id1.empty(), "missing response id in: %s", b1.c_str());
    CHECK(has(b1, "\"object\":\"response\"") && has(b1, "\"status\":\"completed\""), "bad response metadata: %s", b1.c_str());
    CHECK(extract_jstr_field(b1, "output_text") == "First answer.", "output_text mismatch: %s", b1.c_str());
    CHECK(extract_jstr_field(b1, "instructions") == "Be concise", "instructions not echoed: %s", b1.c_str());
    std::string p1 = tok.decode(g_prompt);
    CHECK(has(p1, "<|system|>Be concise<|user|>Hello turn 1"), "instructions not in prompt: %s", p1.c_str());

    // 3b. GET /v1/responses/{id}
    std::string g1 = http_req("GET", "/v1/responses/" + id1);
    CHECK(has(g1, "HTTP/1.1 200 OK") && http_body(g1) == b1, "GET /v1/responses/%s mismatch", id1.c_str());

    // 3c. previous_response_id chain (with array message items & thinking enabled on turn 2!)
    set_reply("secret thought</think>Second answer.");
    std::string r2 = http_req("POST", "/v1/responses",
                              "{\"previous_response_id\":\"" + id1 +
                              "\",\"enable_thinking\":true,\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"Follow up 2\"}]}]}");
    CHECK(has(r2, "HTTP/1.1 200 OK"), "Turn 2 POST /v1/responses failed: %s", r2.c_str());
    std::string b2 = http_body(r2);
    std::string id2 = extract_jstr_field(b2, "id");
    CHECK(id2 != id1 && !id2.empty(), "Turn 2 id should be distinct");
    CHECK(extract_jstr_field(b2, "output_text") == "Second answer.", "Turn 2 output_text mismatch: %s", b2.c_str());
    std::string p2 = tok.decode(g_prompt);
    CHECK(has(p2, "<|user|>Hello turn 1<|assistant|><think></think>First answer.<|user|>Follow up 2"),
          "Turn 2 prompt did not prepend clean_messages: %s", p2.c_str());

    // Turn 3 chains off Turn 2: verify thinking trace ("secret thought") was NOT leaked into clean_messages!
    set_reply("Third answer.");
    std::string r3 = http_req("POST", "/v1/responses",
                              "{\"previous_response_id\":\"" + id2 + "\",\"input\":\"Turn 3\"}");
    CHECK(has(r3, "HTTP/1.1 200 OK"), "Turn 3 failed");
    std::string p3 = tok.decode(g_prompt);
    CHECK(has(p3, "<|assistant|><think></think>Second answer.<|user|>Turn 3") && !has(p3, "secret thought"),
          "Turn 3 clean_messages leaked reasoning or lost history: %s", p3.c_str());

    // Visible examples starting with a thinking tag are still answer text on the next turn.
    const std::string example = "<think>sample</think> is the example.";
    for (bool stream : {false, true}) for (bool think : {false, true}) {
        set_reply((think ? "private plan</think>" : "") + example);
        std::string body = R"({"input":"Show the tags.")";
        if (think) body += R"(,"enable_thinking":true)";
        if (stream) body += R"(,"stream":true)";
        auto first = http_req("POST", "/v1/responses", body + "}");
        auto id = extract_jstr_field(http_body(first), "id");
        auto saved = http_body(http_req("GET", "/v1/responses/" + id));
        CHECK(extract_jstr_field(saved, "output_text") == example, "saved answer: %s", saved.c_str());
        set_reply("OK");
        http_req("POST", "/v1/responses", R"({"input":"Repeat it","previous_response_id":")" + id + R"("})");
        auto prompt = tok.decode(g_prompt);
        CHECK(has(prompt, "<|assistant|><think></think>" + example + "<|user|>Repeat it") && !has(prompt, "private plan"),
              "saved example changed on replay: %s", prompt.c_str());
    }

    // 3d. 404 on unknown previous_response_id, GET, DELETE
    std::string miss_post = http_req("POST", "/v1/responses",
                                     R"({"previous_response_id":"resp_unknown_999","input":"hi"})");
    CHECK(has(miss_post, "HTTP/1.1 404") &&
          has(miss_post, "\"type\":\"invalid_request_error\"") &&
          has(miss_post, "\"code\":\"response_not_found\""),
          "expected 404 response_not_found on POST miss: %s", miss_post.c_str());

    std::string miss_get = http_req("GET", "/v1/responses/resp_unknown_999");
    CHECK(has(miss_get, "HTTP/1.1 404") && has(miss_get, "\"code\":\"response_not_found\""),
          "expected 404 on GET miss: %s", miss_get.c_str());

    std::string miss_del = http_req("DELETE", "/v1/responses/resp_unknown_999");
    CHECK(has(miss_del, "HTTP/1.1 404") && has(miss_del, "\"code\":\"response_not_found\""),
          "expected 404 on DELETE miss: %s", miss_del.c_str());

    // 3e. store: false does NOT store
    set_reply("Ephemeral reply");
    std::string r_nostore = http_req("POST", "/v1/responses", R"({"input":"ephemeral","store":false})");
    CHECK(has(r_nostore, "HTTP/1.1 200 OK"), "store:false POST failed");
    std::string id_ns = extract_jstr_field(http_body(r_nostore), "id");
    CHECK(!id_ns.empty(), "store:false should still return id");
    std::string get_ns = http_req("GET", "/v1/responses/" + id_ns);
    CHECK(has(get_ns, "HTTP/1.1 404") && has(get_ns, "\"code\":\"response_not_found\""),
          "store:false entry must NOT be stored: %s", get_ns.c_str());

    // 3f. DELETE /v1/responses/{id}
    std::string del1 = http_req("DELETE", "/v1/responses/" + id1);
    CHECK(has(del1, "HTTP/1.1 200 OK") &&
          http_body(del1) == ("{\"id\":\"" + id1 + "\",\"object\":\"response.deleted\",\"deleted\":true}"),
          "DELETE response mismatch: %s", del1.c_str());
    std::string g1_after = http_req("GET", "/v1/responses/" + id1);
    CHECK(has(g1_after, "HTTP/1.1 404") && has(g1_after, "\"code\":\"response_not_found\""),
          "GET after DELETE must return 404");

    // 3g. Streaming POST /v1/responses + storage & chaining
    set_reply("Streamed reply!");
    std::string rs = http_req("POST", "/v1/responses", R"({"input":"stream me","stream":true})");
    CHECK(has(rs, "HTTP/1.1 200 OK") && has(rs, "text/event-stream"), "stream responses header bad");
    CHECK(has(rs, "event: response.created") &&
          has(rs, "event: response.output_text.delta") &&
          has(rs, "event: response.output_text.done") &&
          has(rs, "event: response.completed"),
          "missing Responses SSE events: %s", rs.c_str());
    // The client indexes output from response.created before adding the first streamed item.
    const auto events = http_body(rs);
    CHECK(has(events.substr(0, events.find("\n\n")), "\"output\":[]") &&
          has(events, "\"type\":\"response.output_item.added\",\"output_index\":0,"),
          "the first output slot must be empty until output_item.added");
    CHECK(joined_delta(rs, "delta") == "Streamed reply!", "streamed delta mismatch: %s", joined_delta(rs, "delta").c_str());
    std::string ids = extract_jstr_field(rs, "id");
    std::string gs = http_req("GET", "/v1/responses/" + ids);
    CHECK(has(gs, "HTTP/1.1 200 OK") && has(gs, "Streamed reply!"), "streamed response was not stored");

    // 3h. Direct ResponseStore bounded LRU (max_entries & max_bytes & MRU promotion & thread safety)
    {
        ResponseStore small_store(3, 1024 * 1024);
        for (int k = 0; k < 3; ++k) {
            StoredResponse sr{};
            sr.id = "r" + std::to_string(k);
            sr.response_json = "{\"id\":\"" + sr.id + "\"}";
            small_store.put(std::move(sr));
        }
        // Promote r0 to MRU, then insert r3 -> r1 should be evicted (NOT r0!)
        StoredResponse tmp{};
        CHECK(small_store.get("r0", tmp), "r0 should exist");
        StoredResponse sr3{}; sr3.id = "r3"; sr3.response_json = "{}";
        small_store.put(std::move(sr3));
        CHECK(small_store.size() == 3, "size capped at 3");
        CHECK(small_store.get("r0", tmp), "promoted r0 should survive eviction");
        CHECK(!small_store.get("r1", tmp), "LRU r1 should be evicted");

        // Byte-budget eviction test
        ResponseStore byte_store(256, 1000);
        for (int k = 0; k < 10; ++k) {
            StoredResponse sr{};
            sr.id = "b" + std::to_string(k);
            sr.response_json = std::string(300, 'x');
            byte_store.put(std::move(sr));
            CHECK(byte_store.total_bytes() <= 1000, "byte budget exceeded: %zu", byte_store.total_bytes());
        }

        // Concurrent thread safety smoke test
        ResponseStore mt_store;
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&, t]() {
                for (int k = 0; k < 100; ++k) {
                    StoredResponse sr{};
                    sr.id = "t" + std::to_string(t) + "_" + std::to_string(k);
                    sr.response_json = "{\"ok\":true}";
                    mt_store.put(std::move(sr));
                    StoredResponse got{};
                    mt_store.get("t" + std::to_string(t) + "_" + std::to_string(k), got);
                }
            });
        }
        for (auto& w : workers) w.join();
        CHECK(mt_store.size() <= ResponseStore::kDefaultMaxEntries, "concurrent store exceeded max_entries");
    }
    std::printf("  [OK] Stateful /v1/responses + ResponseStore LRU verified\n");
}

// ============================================================================
// TEST 4: Anthropic POST /v1/messages + Exact stop_sequence (Stream & Plain) + OpenAI stop
// ============================================================================
static void test_anthropic_messages_and_stop_sequences() {
    std::printf("[Test 4] Anthropic /v1/messages exact stop_sequence & OpenAI stop...\n");

    // 4a. Non-streaming normal end_turn with system prompt
    set_reply("Hello from GLM!");
    std::string r = http_req("POST", "/v1/messages",
                             R"({"model":"glm54","max_tokens":64,"system":"You are helpful.","messages":[{"role":"user","content":"Hi"}]})");
    CHECK(has(r, "HTTP/1.1 200 OK"), "POST /v1/messages failed: %s", r.c_str());
    std::string b = http_body(r);
    CHECK(has(b, "\"type\":\"message\"") && has(b, "\"role\":\"assistant\""), "bad Anthropic message envelope: %s", b.c_str());
    CHECK(has(b, "\"text\":\"Hello from GLM!\"") &&
          has(b, "\"stop_reason\":\"end_turn\"") &&
          has(b, "\"stop_sequence\":null"),
          "unexpected end_turn payload: %s", b.c_str());
    CHECK(has(tok.decode(g_prompt), "<|system|>You are helpful.<|user|>Hi"), "Anthropic system prompt lost");

    // Check the usual end token and the fallback when generation returns without it.
    for (bool eos : {true, false}) {
        set_reply("Hello!", eos);
        r = http_req("POST", "/v1/messages",
                     R"({"stream":true,"max_tokens":64,"messages":[{"role":"user","content":"Hi"}]})");
        const auto usage = R"("usage":{"input_tokens":)" + std::to_string(g_prompt.size()) + R"(,"output_tokens":)";
        const auto delta = r.find("event: message_delta");
        CHECK(has(r, usage + "0}") && delta != std::string::npos &&
              r.find(usage + std::to_string(g_generated_steps) + "}", delta) != std::string::npos,
              "missing Messages counts (eos=%d)", eos);
    }

    // 4b. Non-streaming exact stop_sequence split across single-byte tokens + early cancellation!
    set_reply("Result: 42END_MARKER_EXTRA_UNREACHABLE_TEXT");
    r = http_req("POST", "/v1/messages",
                 R"({"model":"glm54","max_tokens":200,"stop_sequences":["OTHER","END_MARKER"],"messages":[{"role":"user","content":"go"}]})");
    b = http_body(r);
    CHECK(has(r, "HTTP/1.1 200 OK"), "stop_sequence plain failed");
    CHECK(extract_jstr_field(b, "text") == "Result: 42" &&
          !has(b, "UNREACHABLE"),
          "stop_sequence was not stripped cleanly: %s", b.c_str());
    CHECK(has(b, "\"stop_reason\":\"stop_sequence\"") &&
          has(b, "\"stop_sequence\":\"END_MARKER\""),
          "exact stop_sequence missing: %s", b.c_str());
    // "Result: 42END_MARKER" is 20 single-byte tokens -> generator must cancel right at token 20, NOT run all 43 tokens!
    CHECK(g_generated_steps == 20, "expected early cancellation at step 20, ran %d steps", g_generated_steps);

    // 4c. Streaming POST /v1/messages with exact stop_sequence split across tokens!
    set_reply("Streamed: ok!STOP_HERE_MORE_STUFF");
    r = http_req("POST", "/v1/messages",
                 R"({"model":"glm54","max_tokens":200,"stream":true,"stop_sequences":["STOP_HERE","NEVER"],"messages":[{"role":"user","content":"go"}]})");
    CHECK(has(r, "HTTP/1.1 200 OK") && has(r, "text/event-stream"), "Anthropic stream header bad");
    CHECK(has(r, "event: message_start") &&
          has(r, "event: content_block_start") &&
          has(r, "event: content_block_delta") &&
          has(r, "event: content_block_stop") &&
          has(r, "event: message_delta") &&
          has(r, "event: message_stop"),
          "missing Anthropic SSE events: %s", r.c_str());
    std::string streamed_text = joined_delta(r, "text");
    CHECK(streamed_text == "Streamed: ok!", "streamed text leaked stop_sequence: '%s'", streamed_text.c_str());
    CHECK(has(r, "\"stop_reason\":\"stop_sequence\"") &&
          has(r, "\"stop_sequence\":\"STOP_HERE\""),
          "streamed message_delta missing exact stop_sequence: %s", r.c_str());
    CHECK(g_generated_steps == 22, "expected streamed early cancellation at step 22, ran %d steps", g_generated_steps);

    // 4d. Streaming near-miss partial prefix flushed cleanly on EOS (stop_sequence: null)
    set_reply("almost STOP_H");
    r = http_req("POST", "/v1/messages",
                 R"({"model":"glm54","max_tokens":64,"stream":true,"stop_sequences":["STOP_HERE"],"messages":[{"role":"user","content":"go"}]})");
    CHECK(joined_delta(r, "text") == "almost STOP_H", "near-miss prefix lost: '%s'", joined_delta(r, "text").c_str());
    CHECK(has(r, "\"stop_reason\":\"end_turn\"") && has(r, "\"stop_sequence\":null"),
          "near-miss should end with end_turn & null stop_sequence: %s", r.c_str());

    // 4e. Streaming & non-streaming parity on overlapping stop sequences ["BC", "ABC"] and ["AB", "BCD"]
    for (const bool do_stream : {false, true}) {
        set_reply("xABCz");
        std::string req = std::string("{\"max_tokens\":64,\"stream\":") + (do_stream ? "true" : "false") +
                          R"(,"stop_sequences":["BC","ABC"],"messages":[{"role":"user","content":"hi"}]})";
        std::string out = http_req("POST", "/v1/messages", req);
        std::string txt = do_stream ? joined_delta(out, "text") : extract_jstr_field(http_body(out), "text");
        CHECK(txt == "x", "overlapping ['BC','ABC'] (stream=%d) text='%s'", (int)do_stream, txt.c_str());
        CHECK(has(out, "\"stop_sequence\":\"ABC\""), "overlapping ['BC','ABC'] (stream=%d) wrong match: %s", (int)do_stream, out.c_str());

        set_reply("xABCDz");
        req = std::string("{\"max_tokens\":64,\"stream\":") + (do_stream ? "true" : "false") +
              R"(,"stop_sequences":["BCD","AB"],"messages":[{"role":"user","content":"hi"}]})";
        out = http_req("POST", "/v1/messages", req);
        txt = do_stream ? joined_delta(out, "text") : extract_jstr_field(http_body(out), "text");
        CHECK(txt == "x", "overlapping ['BCD','AB'] (stream=%d) text='%s'", (int)do_stream, txt.c_str());
        CHECK(has(out, "\"stop_sequence\":\"AB\""), "overlapping ['BCD','AB'] (stream=%d) wrong match: %s", (int)do_stream, out.c_str());
    }

    // 4f. Anthropic thinking enabled: stop_sequence inside <think> must NOT stop; only after </think>!
    set_reply("inside STOP_NOW reasoning</think>visible STOP_NOW hidden");
    r = http_req("POST", "/v1/messages",
                 R"({"max_tokens":200,"stream":true,"thinking":{"type":"enabled","budget_tokens":50},"stop_sequences":["STOP_NOW"],"messages":[{"role":"user","content":"hi"}]})");
    CHECK(joined_delta(r, "thinking") == "inside STOP_NOW reasoning", "thinking text: '%s'", joined_delta(r, "thinking").c_str());
    CHECK(joined_delta(r, "text") == "visible ", "post-think stop text: '%s'", joined_delta(r, "text").c_str());
    CHECK(has(r, "\"stop_reason\":\"stop_sequence\"") && has(r, "\"stop_sequence\":\"STOP_NOW\""),
          "post-think stop_sequence missing: %s", r.c_str());

    // 4g. OpenAI /v1/chat/completions & /v1/completions `stop` (string and array, streaming & plain)
    set_reply("</think>Hello STOP world");
    r = http_req("POST", "/v1/chat/completions",
                 R"({"stop":"STOP","messages":[{"role":"user","content":"hi"}]})");
    CHECK(extract_jstr_field(http_body(r), "content") == "Hello " && has(r, "\"finish_reason\":\"stop\""),
          "OpenAI chat plain stop failed: %s", r.c_str());

    set_reply("</think>Hello STOP world");
    r = http_req("POST", "/v1/chat/completions",
                 R"({"stream":true,"stop":["NOPE","STOP"],"messages":[{"role":"user","content":"hi"}]})");
    CHECK(joined_delta(r, "content") == "Hello " && has(r, "\"finish_reason\":\"stop\""),
          "OpenAI chat stream stop failed: %s", r.c_str());

    set_reply("AlphaENDGamma");
    r = http_req("POST", "/v1/completions",
                 R"({"stream":true,"prompt":"x","stop":["END"]})");
    CHECK(joined_delta(r, "text") == "Alpha" && has(r, "\"finish_reason\":\"stop\""),
          "OpenAI completions stream stop failed: %s", r.c_str());

    std::printf("  [OK] Anthropic /v1/messages exact stop_sequence & OpenAI stop verified\n");
}

// ============================================================================
// TEST 5: 4 ms Zero-Overhead Smooth SSE Token Pacer
// ============================================================================
static void test_smooth_sse_pacer() {
    std::printf("[Test 5] 4 ms Zero-Overhead Smooth SSE Token Pacer...\n");

    // Default env is 4 ms; 0 disables
    ::unsetenv("GLM54_SSE_PACE_MS");
    CHECK(SseTokenPacer::env_pace_ms() == 4, "default GLM54_SSE_PACE_MS must be 4");
    ::setenv("GLM54_SSE_PACE_MS", "0", 1);
    CHECK(SseTokenPacer::env_pace_ms() == 0, "GLM54_SSE_PACE_MS=0 must disable pacer");
    ::setenv("GLM54_SSE_PACE_MS", "7", 1);
    CHECK(SseTokenPacer::env_pace_ms() == 7, "GLM54_SSE_PACE_MS=7 must parse as 7");
    ::unsetenv("GLM54_SSE_PACE_MS");

    // 5a. Zero overhead when active_prefills == 0
    {
        std::atomic<int> active{0};
        size_t bytes_sent = 0;
        SseTokenPacer pacer([&](const void*, size_t n) { bytes_sent += n; return true; }, &active, 4);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) {
            pacer.send_event("data: x\n\n", false);
        }
        pacer.send_event("data: [DONE]\n\n", true);
        double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(bytes_sent > 0 && elapsed_ms < 5.0,
              "active_prefills==0 must have ~0 ns overhead, took %.3f ms for 200 events", elapsed_ms);
    }

    // 5b. Zero overhead when pace_ms == 0 even with active_prefills > 0
    {
        std::atomic<int> active{3};
        SseTokenPacer pacer([](const void*, size_t) { return true; }, &active, 0);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) pacer.send_event("data: x\n\n", false);
        double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(elapsed_ms < 5.0, "pace_ms==0 must disable pacing, took %.3f ms", elapsed_ms);
    }

    // 5c. Active prefill > 0: immediate Token 0 (TTFT), smooth drip on bursts, immediate flush on terminal event!
    {
        std::atomic<int> active{1};
        std::vector<double> ts;
        auto t0 = std::chrono::steady_clock::now();
        SseTokenPacer pacer(
            [&](const void*, size_t) {
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                return true;
            },
            &active, 8);

        pacer.send_event("data: tok0\n\n", false); // Token 0 -> immediate TTFT!
        pacer.send_event("data: tok1\n\n", false); // +8 ms
        pacer.send_event("data: tok2\n\n", false); // +8 ms
        pacer.send_event("data: tok3\n\n", false); // +8 ms
        pacer.send_event("data: [DONE]\n\n", true);// Terminal -> immediate flush!

        CHECK(ts.size() == 5, "expected 5 emitted events");
        CHECK(ts[0] < 3.0, "Token 0 TTFT must be immediate, was %.3f ms", ts[0]);
        CHECK(ts[1] - ts[0] >= 6.0, "Token 1 should pace ~8 ms, got %.3f ms", ts[1] - ts[0]);
        CHECK(ts[2] - ts[1] >= 6.0, "Token 2 should pace ~8 ms, got %.3f ms", ts[2] - ts[1]);
        CHECK(ts[3] - ts[2] >= 6.0, "Token 3 should pace ~8 ms, got %.3f ms", ts[3] - ts[2]);
        CHECK(ts[4] - ts[3] < 3.0, "Terminal [DONE] event must flush immediately, delta was %.3f ms", ts[4] - ts[3]);
    }

    // 5d. End-to-end HTTP SSE check with default 4 ms pace and g_active_prefills = 0 vs 1
    {
        set_reply("</think>abcdef");
        g_active_prefills.store(0);
        auto t0 = std::chrono::steady_clock::now();
        std::string r_fast = http_req("POST", "/v1/chat/completions",
                                      R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})");
        double ms_fast = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(joined_delta(r_fast, "content") == "abcdef", "uncontended SSE content mismatch");
        CHECK(ms_fast < 15.0, "uncontended SSE should not pace, took %.3f ms", ms_fast);

        g_active_prefills.store(1); // simulate concurrent prefill in flight
        auto t1 = std::chrono::steady_clock::now();
        std::string r_paced = http_req("POST", "/v1/chat/completions",
                                       R"({"stream":true,"messages":[{"role":"user","content":"hi"}]})");
        double ms_paced = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        g_active_prefills.store(0);
        CHECK(joined_delta(r_paced, "content") == "abcdef", "paced SSE content mismatch");
        // 6 content deltas -> Token 0 immediate + 5 * 4ms = ~20ms
        CHECK(ms_paced >= 15.0, "contended SSE with active_prefills=1 should pace at ~4ms/tok, took %.3f ms", ms_paced);
        std::printf("  [OK] Smooth SSE Pacer: uncontended=%.2fms, contended(6 tok @4ms)=%.2fms\n", ms_fast, ms_paced);
    }
}

int main() {
    load_tokenizer();
    test_special_token_trie();
    test_bpe_long_chunk();
    test_json_schema_fsm_exhaustive();
    test_cancelled_responses();
    test_stateful_responses_api();
    test_anthropic_messages_and_stop_sequences();
    test_smooth_sse_pacer();

    std::printf(fails ? "\n%d FAILED\n" : "\nALL AGENT API TESTS PASSED (0 failures)\n", fails);
    return fails != 0;
}
