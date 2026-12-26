// ============================================================================
// test_json_fsm.cpp — Exhaustive CPU Unit Tests for:
//   1. O(N) SpecialTokenTrie (parity, 256-bit start_mask, 100KB '<' scaling)
//   2. Compiled JSON Schema FSM (types, properties, 64-bit required/seen mask,
//      additionalProperties false/true/subschema, enum, const, array/items,
//      anyOf/oneOf, $defs/$ref, json_object, UTF-8 strings)
//   3. Thinking-mode passthrough (</think> & </think:opensource>, EOS gating)
//   4. Token-level bitmask exact parity + 256-slot FNV-1a Bitmask LRU
//   5. 4 ms Zero-Overhead Smooth SSE Token Pacer (SsePacer)
// ============================================================================

#include "hy41_json_fsm.h"

#if !defined(__CUDACC__) && !defined(HY41_WITH_CUDA)
struct __nv_bfloat16 { uint16_t bits; };
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef void* cublasHandle_t;
#endif
#include "hy41_server.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include <pthread.h>

using namespace hy41::json_fsm;
using namespace hy41::server;

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

bool accepts_full(const CompiledSchema& sc, const std::string& json_text) {
    FsmState st = FsmState::initial(sc);
    if (!st.advance_bytes(sc, json_text.data(), json_text.size())) return false;
    return st.is_accepting(sc);
}

bool accepts_prefix(const CompiledSchema& sc, const std::string& prefix) {
    FsmState st = FsmState::initial(sc);
    return st.advance_bytes(sc, prefix.data(), prefix.size());
}

// Reference brute-force bitmask evaluator (no fast paths, no LRU) for exact bit-for-bit verification
std::vector<uint64_t> brute_force_bitset(const CompiledSchema& sc, const VocabIndex& vidx, const FsmState& st) {
    std::vector<uint64_t> bits(vidx.bitset_words(), 0ULL);
    if (!st.is_alive()) return bits;
    for (int32_t tid = 0; tid < vidx.vocab_size; ++tid) {
        if (tid == vidx.eos_id) {
            if (st.is_accepting(sc)) bits[static_cast<size_t>(tid) >> 6] |= (1ULL << (tid & 63));
            continue;
        }
        if (vidx.token_is_special[tid] || vidx.token_bytes[tid].empty()) continue;
        FsmState tmp = st;
        if (tmp.advance_bytes(sc, vidx.token_bytes[tid].data(), vidx.token_bytes[tid].size())) {
            bits[static_cast<size_t>(tid) >> 6] |= (1ULL << (tid & 63));
        }
    }
    return bits;
}

bool bitset_test(const std::vector<uint64_t>& bits, int32_t tid) {
    const size_t w = static_cast<size_t>(tid) >> 6;
    if (w >= bits.size()) return false;
    return ((bits[w] >> (tid & 63)) & 1ULL) != 0ULL;
}

// ============================================================================
// 1. SpecialTokenTrie Parity + 100KB Adversarial '<' Linear Scaling
// ============================================================================
void test_special_token_trie() {
    std::vector<std::pair<std::string, int32_t>> toks = {
        {"<a", 10},
        {"<ab", 11},
        {"<abc>", 12},
        {"<think:opensource>", 100},
        {"</think:opensource>", 101},
        {"<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>", 102},
        {"[INST]", 200},
        {"|endoftext|", 201},
    };
    // Add 400 extra synthetic '<special_NNN>' tokens to amplify any O(N*M) linear scan penalty
    for (int i = 0; i < 400; ++i) {
        toks.emplace_back("<special_token_" + std::to_string(i) + ">", 1000 + i);
    }

    SpecialTokenTrie trie;
    trie.build(toks);

    // 1-cycle start_mask verification
    CHECK(trie.can_start('<'), "start_mask '<'");
    CHECK(trie.can_start('['), "start_mask '['");
    CHECK(trie.can_start('|'), "start_mask '|'");
    CHECK(!trie.can_start('x'), "start_mask rejects 'x'");
    CHECK(!trie.can_start(' '), "start_mask rejects ' '");
    CHECK(!trie.can_start('0'), "start_mask rejects '0'");

    // Reference longest-match linear scanner
    auto ref_match = [&](const std::string& s, size_t pos, size_t& mlen) -> int32_t {
        int32_t best_id = -1;
        size_t best_len = 0;
        for (const auto& kv : toks) {
            if (kv.first.size() > best_len &&
                pos + kv.first.size() <= s.size() &&
                s.compare(pos, kv.first.size(), kv.first) == 0) {
                best_id = kv.second;
                best_len = kv.first.size();
            }
        }
        if (best_id >= 0) mlen = best_len;
        return best_id;
    };

    const std::string sample =
        "hello <a <ab <abc <abc> <think:opensource>foo</think:opensource>[INST]x|endoftext|<special_token_399><<<";
    for (size_t pos = 0; pos < sample.size(); ++pos) {
        size_t tlen = 0, rlen = 0;
        int32_t tid = trie.match_longest(sample.data() + pos, sample.size() - pos, tlen);
        int32_t rid = ref_match(sample, pos, rlen);
        CHECK(tid == rid && (tid < 0 || tlen == rlen), "SpecialTokenTrie parity mismatch");
    }

    // Linear O(N) scaling on 100KB adversarial '<' repeated + partial prefix repeats
    auto bench_scan = [&](const std::string& input, size_t& out_hits) -> double {
        auto t0 = std::chrono::steady_clock::now();
        size_t hits = 0;
        size_t checksum = 0;
        for (size_t pos = 0; pos < input.size(); ) {
            size_t mlen = 0;
            int32_t id = trie.match_longest(input.data() + pos, input.size() - pos, mlen);
            if (id >= 0) { ++hits; checksum += static_cast<size_t>(id); pos += mlen; }
            else { checksum += static_cast<unsigned char>(input[pos]); ++pos; }
        }
        volatile size_t sink = checksum;
        (void)sink;
        out_hits = hits;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    std::string adv_20k(20000, '<');
    std::string adv_100k(100000, '<');
    size_t hits_20k = 0, hits_100k = 0, hits_dos = 0;
    double ms_20k = bench_scan(adv_20k, hits_20k);
    double ms_100k = bench_scan(adv_100k, hits_100k);
    CHECK(hits_20k == 0 && hits_100k == 0, "pure '<' input has 0 special token matches");
    CHECK(ms_100k < 50.0, "100KB '<' scan must be < 50 ms");
    // Ensure scaling isn't quadratic (5x input => should be well under 15x time even with timer noise)
    CHECK(ms_100k <= std::max(ms_20k * 15.0, 5.0), "100KB '<' scan scaling must be linear");

    // Partial prefix DoS input: "<special_token_999" repeated to 100KB
    std::string prefix_dos;
    prefix_dos.reserve(100000);
    while (prefix_dos.size() < 100000) prefix_dos += "<special_token_999";
    double ms_dos = bench_scan(prefix_dos, hits_dos);
    CHECK(hits_dos == 0, "partial prefix DoS has 0 complete matches");
    CHECK(ms_dos < 100.0, "100KB partial-prefix DoS scan must be < 100 ms");

    std::printf("ok test_special_token_trie (20KB=%.3fms, 100KB=%.3fms, prefix_dos=%.3fms)\n",
                ms_20k, ms_100k, ms_dos);
}

// ============================================================================
// 2. Compiled JSON Schema FSM Exhaustive Grammar Tests
// ============================================================================
void test_json_object_and_primitives() {
    // Plain json_object mode
    CompiledSchema jobj = CompiledSchema::make_json_object();
    CHECK(accepts_full(jobj, "{}"), "json_object empty");
    CHECK(accepts_full(jobj, "  { \"a\" : 1 , \"b\" : [true, false, null, \"hi\\n\\u0041\", {\"z\": -3.5e+2}] } \n"),
          "json_object complex");
    CHECK(!accepts_full(jobj, "[]"), "json_object rejects array");
    CHECK(!accepts_full(jobj, "\"str\""), "json_object rejects string");
    CHECK(!accepts_full(jobj, "123"), "json_object rejects int");
    CHECK(!accepts_full(jobj, "{} extra"), "json_object rejects trailing");
    CHECK(!accepts_full(jobj, "{a: 1}"), "json_object rejects unquoted key");
    CHECK(!accepts_full(jobj, "{\"a\": 1,}"), "json_object rejects trailing comma");

    // String
    CompiledSchema sc;
    std::string err;
    CHECK(CompiledSchema::compile(R"({"type":"string"})", sc, &err), "compile string");
    CHECK(accepts_full(sc, "\"\""), "empty string");
    CHECK(accepts_full(sc, "\"hello \\\"world\\\" \\\\ \\/ \\b\\f\\n\\r\\t \\u00e9 caf\xc3\xa9 \xe4\xbd\xa0\xe5\xa5\xbd \xf0\x9f\x98\x80\""), "valid string escapes & utf8");
    CHECK(!accepts_full(sc, "\"bad\nline\""), "reject unescaped newline");
    CHECK(!accepts_full(sc, "\"\\q\""), "reject bad escape");
    CHECK(!accepts_full(sc, "\"\\u123G\""), "reject bad hex");
    CHECK(!accepts_full(sc, "123"), "reject int as string");

    // Integer
    CHECK(CompiledSchema::compile(R"({"type":"integer"})", sc, &err), "compile integer");
    CHECK(accepts_full(sc, "0"), "int 0");
    CHECK(accepts_full(sc, "-0"), "int -0");
    CHECK(accepts_full(sc, "42"), "int 42");
    CHECK(accepts_full(sc, "-1234567890"), "int negative");
    CHECK(accepts_full(sc, "  7  "), "int with whitespace");
    CHECK(!accepts_full(sc, "01"), "int rejects leading zero");
    CHECK(!accepts_full(sc, "-01"), "int rejects -01");
    CHECK(!accepts_full(sc, "1.5"), "int rejects float");
    CHECK(!accepts_full(sc, "1e2"), "int rejects exponent");
    CHECK(!accepts_full(sc, "-"), "int rejects lone minus");
    CHECK(!accepts_full(sc, "\"42\""), "int rejects string");

    // Number
    CHECK(CompiledSchema::compile(R"({"type":"number"})", sc, &err), "compile number");
    CHECK(accepts_full(sc, "0"), "num 0");
    CHECK(accepts_full(sc, "-0.0"), "num -0.0");
    CHECK(accepts_full(sc, "3.14159"), "num pi");
    CHECK(accepts_full(sc, "-42.5e-10"), "num sci neg");
    CHECK(accepts_full(sc, "1E+20"), "num sci pos");
    CHECK(!accepts_full(sc, "01"), "num rejects leading zero");
    CHECK(!accepts_full(sc, "1."), "num rejects trailing dot");
    CHECK(!accepts_full(sc, ".5"), "num rejects leading dot");
    CHECK(!accepts_full(sc, "1e"), "num rejects incomplete exp");
    CHECK(!accepts_full(sc, "1e+"), "num rejects incomplete exp sign");

    // Boolean & Null
    CHECK(CompiledSchema::compile(R"({"type":"boolean"})", sc, &err), "compile bool");
    CHECK(accepts_full(sc, "true") && accepts_full(sc, "false"), "bool accepts true/false");
    CHECK(!accepts_full(sc, "True") && !accepts_full(sc, "null") && !accepts_full(sc, "1"), "bool rejects others");

    CHECK(CompiledSchema::compile(R"({"type":"null"})", sc, &err), "compile null");
    CHECK(accepts_full(sc, "null"), "null accepts null");
    CHECK(!accepts_full(sc, "false") && !accepts_full(sc, "NULL"), "null rejects others");

    // Type arrays: ["string", "null"]
    CHECK(CompiledSchema::compile(R"({"type":["string","null"]})", sc, &err), "compile type array");
    CHECK(accepts_full(sc, "\"ok\""), "type array accepts string");
    CHECK(accepts_full(sc, "null"), "type array accepts null");
    CHECK(!accepts_full(sc, "42"), "type array rejects integer");
    CHECK(!accepts_full(sc, "true"), "type array rejects bool");

    std::printf("ok test_json_object_and_primitives\n");
}

void test_objects_required_64bit_and_additional_props() {
    CompiledSchema sc;
    std::string err;

    // properties + required + additionalProperties: false + overlapping key prefixes ("id", "identifier")
    const std::string s1 = R"({
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "identifier": {"type": "string"},
            "active": {"type": "boolean"}
        },
        "required": ["id", "active"],
        "additionalProperties": false
    })";
    CHECK(CompiledSchema::compile(s1, sc, &err), "compile object s1");
    CHECK(accepts_full(sc, R"({"id":1,"active":true})"), "required only");
    CHECK(accepts_full(sc, R"({"active":false,"id":2})"), "required reversed order");
    CHECK(accepts_full(sc, R"({"identifier":"abc","id":3,"active":true})"), "all props");
    CHECK(accepts_full(sc, R"({"id":3,"identifier":"abc","active":true})"), "prefix key before longer key");
    CHECK(!accepts_full(sc, R"({})"), "rejects missing required");
    CHECK(!accepts_full(sc, R"({"id":1})"), "rejects missing active");
    CHECK(!accepts_full(sc, R"({"id":1,"active":true,"extra":5})"), "rejects additionalProperties:false");
    CHECK(!accepts_prefix(sc, R"({"id":1,"active":true,"x)"), "rejects unknown key prefix immediately");
    CHECK(!accepts_prefix(sc, R"({"id":1,"id")"), "rejects duplicate declared key");
    CHECK(!accepts_prefix(sc, R"({"id":1,"identifier":"a","active":true,)"), "rejects comma when all props seen");

    // additionalProperties: subschema
    const std::string s2 = R"({
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": {"type": "integer"}
    })";
    CHECK(CompiledSchema::compile(s2, sc, &err), "compile object s2");
    CHECK(accepts_full(sc, R"({"name":"bob","age":30,"score":-5})"), "addl subschema accepts ints");
    CHECK(!accepts_full(sc, R"({"name":"bob","age":"thirty"})"), "addl subschema rejects string");
    CHECK(!accepts_full(sc, R"({"age":30})"), "addl subschema still enforces required");

    // Empty object with additionalProperties: false
    CHECK(CompiledSchema::compile(R"({"type":"object","properties":{},"additionalProperties":false})", sc, &err),
          "compile empty strict object");
    CHECK(accepts_full(sc, "{}"), "empty strict object accepts {}");
    CHECK(!accepts_prefix(sc, "{\""), "empty strict object rejects any key");

    // 64-bit required_mask / seen_mask stress test (64 properties p0..p63, requiring p0, p31, p63)
    std::string s64 = "{\"type\":\"object\",\"properties\":{";
    for (int i = 0; i < 64; ++i) {
        if (i > 0) s64 += ",";
        s64 += "\"p" + std::to_string(i) + "\":{\"type\":\"integer\"}";
    }
    s64 += "},\"required\":[\"p0\",\"p31\",\"p63\"],\"additionalProperties\":false}";
    CHECK(CompiledSchema::compile(s64, sc, &err), "compile 64-prop object");
    CHECK(accepts_full(sc, R"({"p0":1,"p31":2,"p63":3})"), "64-bit required_mask satisfied");
    CHECK(accepts_full(sc, R"({"p63":3,"p10":9,"p0":1,"p31":2})"), "64-bit required + optional");
    CHECK(!accepts_full(sc, R"({"p0":1,"p31":2})"), "64-bit required_mask rejects missing bit 63");
    CHECK(!accepts_full(sc, R"({"p31":2,"p63":3})"), "64-bit required_mask rejects missing bit 0");
    CHECK(!accepts_full(sc, R"({"p0":1,"p63":3})"), "64-bit required_mask rejects missing bit 31");

    std::printf("ok test_objects_required_64bit_and_additional_props\n");
}

void test_enum_const_array_anyof_ref() {
    CompiledSchema sc;
    std::string err;

    // enum (strings & overlapping numeric literals 1 vs 10)
    CHECK(CompiledSchema::compile(R"({"enum":["red","green","blue"]})", sc, &err), "compile str enum");
    CHECK(accepts_full(sc, "\"red\"") && accepts_full(sc, "\"green\"") && accepts_full(sc, "\"blue\""), "str enum accept");
    CHECK(!accepts_full(sc, "\"yellow\"") && !accepts_full(sc, "\"re\""), "str enum reject");

    CHECK(CompiledSchema::compile(R"({"enum":[1,10,true,null,"ok"]})", sc, &err), "compile mixed enum");
    CHECK(accepts_full(sc, "1") && accepts_full(sc, "10") && accepts_full(sc, "true") &&
          accepts_full(sc, "null") && accepts_full(sc, "\"ok\""), "mixed enum accept");
    CHECK(!accepts_full(sc, "100") && !accepts_full(sc, "2") && !accepts_full(sc, "false"), "mixed enum reject");

    // const
    CHECK(CompiledSchema::compile(R"({"const":"v1"})", sc, &err), "compile const");
    CHECK(accepts_full(sc, "\"v1\"") && !accepts_full(sc, "\"v2\""), "const check");

    // array + items (including enum [1, 10] inside array to test delimiter pop!)
    CHECK(CompiledSchema::compile(R"({"type":"array","items":{"enum":[1,10]}})", sc, &err), "compile array of enum");
    CHECK(accepts_full(sc, "[]"), "empty array");
    CHECK(accepts_full(sc, "[1, 10, 1]"), "array of overlapping numeric enum");
    CHECK(!accepts_full(sc, "[1, 2]"), "array rejects invalid item");
    CHECK(!accepts_full(sc, "[1,]"), "array rejects trailing comma");

    // minItems / maxItems
    CHECK(CompiledSchema::compile(R"({"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":3})", sc, &err), "compile minItems + maxItems");
    CHECK(accepts_full(sc, "[1, 2]") && accepts_full(sc, "[1,2,3]"), "2 and 3 items accepted");
    CHECK(!accepts_full(sc, "[]") && !accepts_full(sc, "[1]"), "fewer than minItems rejected");
    CHECK(!accepts_full(sc, "[1,2,3,4]"), "more than maxItems rejected");
    CHECK(CompiledSchema::compile(R"({"type":"array","items":{"type":"integer"},"minItems":1})", sc, &err), "compile minItems alone");
    CHECK(!accepts_full(sc, "[]") && accepts_full(sc, "[1]") && accepts_full(sc, "[1,2,3,4,5]"), "minItems alone");
    CHECK(CompiledSchema::compile(R"({"type":"array","maxItems":0})", sc, &err), "compile maxItems 0");
    CHECK(accepts_full(sc, "[ ]") && !accepts_full(sc, "[1]"), "maxItems 0 allows only an empty array");
    CHECK(CompiledSchema::compile(R"({"type":"array","minItems":1,"maxItems":2,"items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"string"}}})", sc, &err), "compile nested limits");
    CHECK(accepts_full(sc, R"([["a","b"],["c","d"]])") && !accepts_full(sc, R"([["a"]])") &&
          !accepts_full(sc, R"([["a","b","c"]])") && !accepts_full(sc, R"([["a","b"],["c","d"],["e","f"]])"), "nested arrays are counted apart");
    CHECK(!CompiledSchema::compile(R"({"type":"array","minItems":3,"maxItems":2})", sc, &err), "minItems above maxItems is an error");
    CHECK(CompiledSchema::compile(R"({"maxItems":1})", sc, &err), "compile maxItems without a type");
    CHECK(accepts_full(sc, "[1]") && !accepts_full(sc, "[1,2]"), "a limit without a type means an array, as items does");
    CHECK(CompiledSchema::compile(R"({"anyOf":[{"type":"null"},{"minItems":1,"maxItems":1}]})", sc, &err), "compile a limit inside anyOf");
    CHECK(accepts_full(sc, "null") && accepts_full(sc, "[1]") && !accepts_full(sc, "[]") && !accepts_full(sc, "[1,2]"), "a limit inside anyOf");

    // anyOf / oneOf discriminated union (diverges AFTER {"kind":")
    const std::string u_schema = R"({
        "oneOf": [
            {
                "type": "object",
                "properties": {"kind": {"const": "add"}, "x": {"type": "integer"}},
                "required": ["kind", "x"],
                "additionalProperties": false
            },
            {
                "type": "object",
                "properties": {"kind": {"const": "del"}, "name": {"type": "string"}},
                "required": ["kind", "name"],
                "additionalProperties": false
            }
        ]
    })";
    CHECK(CompiledSchema::compile(u_schema, sc, &err), "compile oneOf union");
    CHECK(accepts_full(sc, R"({"kind":"add","x":42})"), "oneOf branch 1");
    CHECK(accepts_full(sc, R"({"kind":"del","name":"foo"})"), "oneOf branch 2");
    CHECK(!accepts_full(sc, R"({"kind":"add","name":"foo"})"), "oneOf rejects crossed fields");
    CHECK(!accepts_full(sc, R"({"kind":"del","x":42})"), "oneOf rejects crossed fields 2");

    // $defs + $ref
    const std::string ref_schema = R"({
        "$defs": {
            "Tag": {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"], "additionalProperties": false}
        },
        "type": "object",
        "properties": {"tags": {"type": "array", "items": {"$ref": "#/$defs/Tag"}}},
        "required": ["tags"],
        "additionalProperties": false
    })";
    CHECK(CompiledSchema::compile(ref_schema, sc, &err), "compile $defs/$ref");
    CHECK(accepts_full(sc, R"({"tags":[{"k":"a"},{"k":"b"}]})"), "$ref accepts valid");
    CHECK(!accepts_full(sc, R"({"tags":[{"k":1}]})"), "$ref rejects wrong type");
    CHECK(!accepts_full(sc, R"({"tags":[{"bad":"a"}]})"), "$ref rejects bad key");

    std::printf("ok test_enum_const_array_anyof_ref\n");
}

// ============================================================================
// 3. Thinking-Mode Passthrough + Token Bitmask Parity + 256-Slot FNV-1a LRU
// ============================================================================
void test_bitmask_lru_and_thinking_passthrough() {
    // Build a synthetic vocabulary with:
    //  - 0..255: single-byte tokens
    //  - 256..: multi-byte JSON & prose tokens (including tricky quotes/escapes/delimiters)
    //  - EOS = 500, THINK_END = 501 ("</think:opensource>")
    std::vector<std::string> vocab(512);
    std::vector<bool> is_special(512, false);
    for (int b = 0; b < 256; ++b) vocab[b] = std::string(1, static_cast<char>(b));

    std::vector<std::string> extra = {
        "{\"name\":", "\"alice\"", "\"bob\"", "\",\"", ",\"age\":", "123", "123}",
        "true", "false", "null", "hello\"world", "hello\"", "hello\",", "}\n", "} extra",
        "</", "think", ">", "</think>", "  \n", "\"status\":\"ok\"", "\"bad\":1",
        "caf\xc3\xa9", "\xc3", "\xa9", "\\n", "\\u0041", "\\q",
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta"
    };
    int next_id = 256;
    for (const auto& t : extra) vocab[next_id++] = t;

    const int32_t kEos = 500;
    const int32_t kThinkEnd = 501;
    vocab[kEos] = "<eos>";
    is_special[kEos] = true;
    vocab[kThinkEnd] = "</think:opensource>";
    is_special[kThinkEnd] = true;

    VocabIndex vidx;
    vidx.build(512,
               [&](int32_t id) { return vocab[id]; },
               [&](int32_t id) { return is_special[id]; },
               kEos, kThinkEnd, {"</think:opensource>", "</think>"});

    auto find_tok = [&](const std::string& s) -> int32_t {
        for (int32_t i = 0; i < 512; ++i) if (vocab[i] == s) return i;
        return -1;
    };

    const std::string schema_str = R"({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "status": {"enum": ["ok", "err"]}
        },
        "required": ["name", "age"],
        "additionalProperties": false
    })";
    CompiledSchema sc;
    std::string err;
    CHECK(CompiledSchema::compile(schema_str, sc, &err), "compile bitmask test schema");

    BitmaskLruCache cache;

    // --- Part A: Thinking-mode passthrough with multi-token </think> ---
    {
        JsonSchemaConstrainedSession sess(sc, vidx, &cache, /*start_in_thinking=*/true);
        std::vector<int32_t> gen;
        std::vector<uint64_t> bits;

        sess(gen, bits);
        CHECK(sess.in_thinking(), "starts in thinking");
        CHECK(!bitset_test(bits, kEos), "EOS disallowed during thinking");
        CHECK(bitset_test(bits, find_tok("alpha")), "prose allowed during thinking");
        CHECK(bitset_test(bits, find_tok("</")), "partial </think> allowed during thinking");

        // Feed prose + split </think>
        gen.push_back(find_tok("alpha"));
        gen.push_back(find_tok("</"));
        gen.push_back(find_tok("think"));
        sess(gen, bits);
        CHECK(sess.in_thinking(), "still thinking before '>'");
        CHECK(!bitset_test(bits, kEos), "EOS still disallowed");

        gen.push_back(find_tok(">"));
        sess(gen, bits);
        CHECK(!sess.in_thinking(), "exited thinking after </think>");
        CHECK(!bitset_test(bits, kEos), "EOS disallowed before JSON");
        CHECK(bitset_test(bits, find_tok("  \n")), "leading whitespace allowed after </think>");
        CHECK(bitset_test(bits, static_cast<int32_t>('{')), "'{' allowed after </think>");
        CHECK(bitset_test(bits, find_tok("{\"name\":")), "multi-byte valid prefix allowed");
        CHECK(!bitset_test(bits, find_tok("alpha")), "prose disallowed after </think>");
        CHECK(!bitset_test(bits, find_tok("\"bad\":1")), "invalid start disallowed");

        // Feed leading whitespace + valid JSON
        gen.push_back(find_tok("  \n"));
        sess(gen, bits);
        CHECK(!bitset_test(bits, kEos), "EOS still disallowed after whitespace");
        CHECK(bitset_test(bits, find_tok("{\"name\":")), "'{\"name\":' allowed after ws");

        gen.push_back(find_tok("{\"name\":"));
        gen.push_back(find_tok("\"alice\""));
        gen.push_back(find_tok(",\"age\":"));
        gen.push_back(find_tok("123}"));
        sess(gen, bits);
        CHECK(sess.is_accepting(), "accepting after full JSON");
        CHECK(bitset_test(bits, kEos), "EOS allowed in accepting state");
        CHECK(bitset_test(bits, static_cast<int32_t>('\n')), "trailing ws allowed");
        CHECK(!bitset_test(bits, find_tok("alpha")), "trailing non-ws disallowed");
    }

    // --- Part B: Thinking-mode passthrough with special token </think:opensource> ---
    {
        JsonSchemaConstrainedSession sess(sc, vidx, &cache, /*start_in_thinking=*/true);
        std::vector<int32_t> gen = {find_tok("beta"), kThinkEnd};
        std::vector<uint64_t> bits;
        sess(gen, bits);
        CHECK(!sess.in_thinking(), "special </think:opensource> exits thinking");
        CHECK(bitset_test(bits, static_cast<int32_t>('{')), "'{' allowed after special think_end");
        CHECK(!bitset_test(bits, kEos), "EOS disallowed before JSON");
    }

    // --- Part C: Bit-for-bit parity against brute force (including StrBody fast path!) ---
    {
        cache.clear();
        JsonSchemaConstrainedSession sess(sc, vidx, &cache, /*start_in_thinking=*/false);
        // Walk through every distinct state including StrBody!
        const std::vector<int32_t> seq = {
            static_cast<int32_t>('{'),
            static_cast<int32_t>('"'), static_cast<int32_t>('n'), static_cast<int32_t>('a'),
            static_cast<int32_t>('m'), static_cast<int32_t>('e'), static_cast<int32_t>('"'),
            static_cast<int32_t>(':'),
            static_cast<int32_t>('"'),
            // Now inside StrBody!
            find_tok("alpha"),
            find_tok("\\n"),
            find_tok("caf\xc3\xa9"),
            static_cast<int32_t>('"'),
            static_cast<int32_t>(','),
            static_cast<int32_t>('"'), static_cast<int32_t>('a'), static_cast<int32_t>('g'),
            static_cast<int32_t>('e'), static_cast<int32_t>('"'),
            static_cast<int32_t>(':'),
            static_cast<int32_t>('4'), static_cast<int32_t>('2'),
            static_cast<int32_t>('}')
        };
        std::vector<int32_t> gen;
        for (size_t step = 0; step <= seq.size(); ++step) {
            std::vector<uint64_t> got;
            sess(gen, got);
            std::vector<uint64_t> ref = brute_force_bitset(sc, vidx, sess.fsm_state());
            CHECK(got == ref, "computed bitmask must match brute-force bit-for-bit at every step");
            if (step < seq.size()) gen.push_back(seq[step]);
        }
        // Explicitly verify StrBody fast path rejected "hello\"world" and allowed "hello\"" and "hello\","
        JsonSchemaConstrainedSession s2(sc, vidx, nullptr, false);
        std::vector<int32_t> g2 = {find_tok("{\"name\":"), static_cast<int32_t>('"')};
        std::vector<uint64_t> b2;
        s2(g2, b2);
        CHECK(s2.fsm_state().is_simple_string_body(sc), "must hit StrBody fast path");
        CHECK(bitset_test(b2, find_tok("alpha")), "StrBody allows pure ASCII");
        CHECK(bitset_test(b2, find_tok("hello\"")), "StrBody allows closing quote");
        CHECK(bitset_test(b2, find_tok("hello\",")), "StrBody allows quote + comma");
        CHECK(!bitset_test(b2, find_tok("hello\"world")), "StrBody rejects quote + trailing junk");
        CHECK(!bitset_test(b2, find_tok("\\q")), "StrBody rejects invalid escape");
    }

    // --- Part D: 256-slot FNV-1a Bitmask LRU hit rate & capacity eviction ---
    {
        cache.clear();
        // Repeatedly traverse the same schema 5 times -> high hit rate (> 75%)
        for (int rep = 0; rep < 5; ++rep) {
            JsonSchemaConstrainedSession sess(sc, vidx, &cache, false);
            std::vector<int32_t> gen;
            std::vector<uint64_t> bits;
            const std::vector<int32_t> path = {
                find_tok("{\"name\":"), static_cast<int32_t>('"'), find_tok("alpha"),
                find_tok("beta"), static_cast<int32_t>('"'), find_tok(",\"age\":"),
                find_tok("123}")
            };
            for (size_t i = 0; i <= path.size(); ++i) {
                sess(gen, bits);
                if (i < path.size()) gen.push_back(path[i]);
            }
        }
        const uint64_t hits = cache.hits();
        const uint64_t misses = cache.misses();
        const double hit_rate = static_cast<double>(hits) / static_cast<double>(hits + misses);
        CHECK(hit_rate > 0.75, "LRU hit rate across repeated JSON traversals must exceed 75%");

        // Eviction test: insert 320 distinct synthetic keys -> size stays strictly capped at 256
        cache.clear();
        std::vector<uint64_t> dummy(8, 0xCAFEBABEULL);
        for (uint64_t k = 0; k < 320; ++k) {
            dummy[0] = k;
            cache.put(1ULL, k, k ^ 0x5555ULL, dummy);
        }
        CHECK(cache.size() == BitmaskLruCache::kCapacity, "LRU size capped at 256");
        std::vector<uint64_t> out;
        CHECK(!cache.get(1ULL, 0ULL, 0x5555ULL, out), "oldest entry 0 must be evicted");
        CHECK(cache.get(1ULL, 319ULL, 319ULL ^ 0x5555ULL, out) && out[0] == 319ULL,
              "newest entry 319 must hit with exact data");

        std::printf("ok test_bitmask_lru_and_thinking_passthrough (LRU hit_rate=%.1f%%, cap=%zu)\n",
                    hit_rate * 100.0, cache.size());
    }
}

// ============================================================================
// 4. SsePacer Zero-Overhead & Active-Prefill 4 ms Drip Verification
// ============================================================================
void test_sse_pacer() {
    std::atomic<int> active_prefills{0};
    int sent = 0;
    auto dummy_send = [&](const std::string&) { ++sent; return true; };

    // Case 1: active_prefills == 0 => 0 ns overhead (100k emits in < 10 ms!)
    {
        SsePacer pacer(active_prefills, 4);
        const std::string chunk = "data: x\n\n";
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100000; ++i) pacer.emit(chunk, dummy_send);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(sent == 100000 && ms < 25.0, "SsePacer active_prefills==0 must have near-zero overhead");
        std::printf("ok test_sse_pacer idle (100k emits in %.3f ms = %.1f ns/emit)\n", ms, (ms * 1e6) / 100000.0);
    }

    // Case 2: active_prefills > 0 => immediate Token 0, 4ms drip on burst, immediate terminal flush
    {
        active_prefills.store(1);
        SsePacer pacer(active_prefills, 4);
        const std::string chunk = "data: y\n\n";

        auto t0 = std::chrono::steady_clock::now();
        pacer.emit(chunk, dummy_send); // Token 0: immediate TTFT!
        double t_tok0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(t_tok0 < 3.0, "Token 0 must be emitted immediately (TTFT)");

        for (int i = 1; i <= 5; ++i) pacer.emit(chunk, dummy_send); // 5 paced intervals => ~20 ms
        double t_burst = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(t_burst >= 15.0, "active_prefills>0 burst must pace at ~4 ms/token");

        auto t_term0 = std::chrono::steady_clock::now();
        pacer.emit_terminal("data: [DONE]\n\n", dummy_send);
        double t_term = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_term0).count();
        CHECK(t_term < 3.0, "terminal event must flush immediately without pacing sleep");

        std::printf("ok test_sse_pacer active (tok0=%.3fms, 5-burst=%.2fms, term=%.3fms)\n",
                    t_tok0, t_burst, t_term);
    }
}

// A schema may chain any number of unions through $ref. Following them must not depend on the size of the stack.
void* long_union_chain(void*) {
    std::string defs = "\"d0\":{\"type\":\"integer\"}", props;
    for (int i = 1; i <= 10000; ++i) {
        const std::string prev = "{\"$ref\":\"#/$defs/d" + std::to_string(i - 1) + "\"}";
        defs += ",\"d" + std::to_string(i) + "\":{\"anyOf\":[" + prev + ",{\"type\":\"null\"}]}";
        if (i % 25 == 0) { // so that each one finds the one before it already compiled
            props += (props.empty() ? "\"p" : ",\"p") + std::to_string(i) + "\":{\"$ref\":\"#/$defs/d" + std::to_string(i) + "\"}";
        }
    }
    hy41::json_fsm::CompiledSchema schema;
    std::string err;
    CHECK(hy41::json_fsm::CompiledSchema::compile("{\"type\":\"object\",\"properties\":{" + props + "},\"$defs\":{" + defs + "}}",
                                                  schema, &err), "long chain of unions must compile");
    for (const auto& [text, ok] : {std::pair<std::string, bool>{"{\"p10000\":7}", true}, {"{\"p10000\":null}", true},
                                   {"{\"p10000\":true}", false}}) {
        auto st = hy41::json_fsm::FsmState::initial(schema);
        CHECK(st.advance_bytes(schema, text.data(), text.size()) == ok, "long chain of unions must be followed to its end");
    }
    return nullptr;
}

void test_long_union_chain() {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 256 << 10);
    pthread_t t;
    CHECK(pthread_create(&t, &attr, long_union_chain, nullptr) == 0, "thread must start");
    pthread_join(t, nullptr);
    std::printf("ok test_long_union_chain\n");
}

} // namespace

int main() {
    test_special_token_trie();
    test_json_object_and_primitives();
    test_objects_required_64bit_and_additional_props();
    test_enum_const_array_anyof_ref();
    test_bitmask_lru_and_thinking_passthrough();
    test_long_union_chain();
    test_sse_pacer();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL test_json_fsm TESTS PASSED!\n");
    return 0;
}
