// CPU only. Build with C++17 and the engine's include directory.
#include "glm54_json_fsm.h"
#include <cassert>
#include <random>
#include <set>

using namespace glm54::json_fsm;
using std::string;

static string key(int i) { return "\"note_" + std::to_string(i) + "\""; }

static string schema(int n, bool open, string required) {
    string props;
    for (int i = 1; i <= n; ++i) {
        if (i > 1) props += ",";
        props += key(i) + R"(:{"type":"string"})";
    }
    return R"({"type":"object","properties":{)" + props + R"(},"required":[)" + required +
           (open ? "]}" : R"(],"additionalProperties":false})");
}

static auto compile(const string& spec) {
    auto s = CompiledSchema::compile(spec);
    assert(s);
    return s;
}

template<class Schema>
static bool accepts(const Schema& s, const string& text) {
    return JsonFsmSession::validate_json(*s, text);
}

// Always prefer note_70, then the other optional keys, then closing early.
// The mask must force note_1 last and allow the stop token.
static void generate(bool open) {
    auto s = compile(schema(70, open, key(1)));
    std::vector<string> words{"", "{", "}", ","};
    for (int i = 1; i <= 70; ++i) words.push_back(key(i) + ":\"\"");
    TokenVocabIndex vocab;
    vocab.build(words.size(), [&](int t) { return words[t]; }, [](int t) { return !t; });
    BitmaskLruCache cache;
    JsonFsmSession session(s, vocab, cache);
    std::vector<int32_t> out;
    std::vector<uint64_t> bits;
    auto allowed = [&](int t) { return (bits.at(t / 64) >> (t % 64)) & 1; };
    string answer;
    for (int step = 0; step < 160; ++step) {
        bits = *session.allowed_bitmask();
        // Tokens 4 through 73 encode note_1 through note_70 with their values.
        int t = 73;
        while (t > 4 && !allowed(t)) --t;
        if (t == 4 && allowed(2)) {
            if (!open) assert(!allowed(3)); // No comma when all keys have been used.
            t = 2;
        }
        while (t && !allowed(t)) --t;
        assert(allowed(t));
        if (!t) {
            assert(out.size() == 141 && out.back() == 2 && out[139] == 4);
            assert(accepts(s, answer));
            return;
        }
        answer += words[t];
        out.push_back(t);
        session.advance_token(t);
    }
    assert(false && "repeated a key to the token limit");
}

int main() {
    std::mt19937 rng(42);
    for (bool open : {true, false}) {
        generate(open);
        for (int n : {64, 65, 70, 128, 129, 300}) {
            auto spec = schema(n, open, key(n));
            auto s = compile(spec);
            string last = key(n) + ":\"\"";
            assert(!accepts(s, "{}") && accepts(s, "{" + last + "}"));
            assert(!accepts(s, "{" + last + "," + last + "}"));
            if (n > 70) assert(accepts(s, R"({"note_7":"","note_70":"",)" + last + "}"));
            for (int round = 0; round < 80; ++round) {
                std::set<string> seen;
                bool valid = true;
                string text = "{";
                int count = rng() % 24;
                for (int i = 0; i <= count; ++i) {
                    int id = i == count ? n : 1 + rng() % (n + (open ? 2 : 0));
                    if (id <= n && !seen.insert(key(id)).second) valid = false;
                    if (i) text += ",";
                    text += key(id) + ":\"\"";
                }
                assert(accepts(s, text + "}") == valid);
            }
        }
        string required, fields;
        for (int i = 1; i <= 129; ++i) {
            if (i > 1) required += ",";
            required += key(i);
            fields += "," + key(i) + ":\"\"";
        }
        auto s = compile(schema(129, open, required));
        assert(accepts(s, "{" + fields.substr(1) + "}"));
        assert(!accepts(s, "{" + fields.substr(1, fields.rfind(',') - 1) + "}"));
        string row = schema(70, open, key(70));
        string pair = R"({"note_7":"","note_70":""})";
        auto nested = compile(R"({"type":"object","properties":{"note_70":{"type":"array","items":)" + row + "}}}");
        assert(accepts(nested, R"({"note_70":[)" + pair + "," + pair + "]}"));
        for (string op : {"anyOf", "oneOf"}) {
            auto choice = compile("{\"" + op + "\":[" + row + R"(,{"type":"null"}]})");
            assert(accepts(choice, pair));
            assert(!accepts(choice, R"({"note_70":"","note_70":""})"));
        }
    }
    auto s = compile(schema(5, true, ""));
    assert(accepts(s, R"({"x":"","x":""})"));
    assert(!accepts(s, R"({"note_1":"","note_1":""})"));
    auto emoji = compile(R"({"type":"object","properties":{"🧩":{"type":"string"}},"required":["🧩"]})");
    assert(accepts(emoji, R"({"\uD83E\uDDE9":""})"));
    assert(!accepts(emoji, R"({"🧩":"","\uD83E\uDDE9":""})"));
    assert(!accepts(s, R"({"note_1":"","note_\u0031":""})"));
    assert(!accepts(compile(schema(70, true, "")), R"({"note_70":42})")); // Later fields keep their type.
}
