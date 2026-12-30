// CPU only. Build with C++17 and the engine's include directory.
#include "glm54_json_fsm.h"
#include <cassert>
#include <cstdio>

using namespace glm54::json_fsm;

int main() {
    std::vector<std::string> words(128);
    for (int i = 1; i < 128; ++i) words[i] = char(i);
    const std::string pad(256, ' ');
    for (const std::string& w : std::vector<std::string>{
             "\"n\"", "1081", "\"ok\"", "true", "\r\n", "\n\n", "\n \n\n",
             "  {", pad, pad + " ", " \n{ \n", "{\n\n\n", "  \"n\":", "\"\\\""+pad+pad+"\""}) {
        words.push_back(w);
    }
    auto id = [&](const std::string& w) {
        int t = std::find(words.begin(), words.end(), w) - words.begin();
        assert(t < int(words.size()));
        return t;
    };
    TokenVocabIndex vocab;
    vocab.build(words.size(), [&](int t) { return words[t]; }, [](int t) { return !t; });
    int failures = 0;
    for (bool typed : {true, false}) {
        const char* spec = R"({"type":"object","required":["n","ok"],"properties":{"n":{"type":"integer"},"ok":{"type":"boolean"}}})";
        BitmaskLruCache cache;
        auto schema = typed ? CompiledSchema::compile(spec) : CompiledSchema::make_json_object();
        assert(schema);
        auto start = [&] {
            return JsonFsmSession(schema, vocab, cache);
        };
        std::vector<int32_t> out;
        std::vector<uint64_t> bits;
        auto mask = [&](auto& session) {
            bits = *session.allowed_bitmask();
        };
        auto allowed = [&](int t) { return (bits.at(t / 64) >> (t % 64)) & 1; };
        // Verify the next draft against the accepted prefix. The model always
        // prefers another blank, even after the last brace.
        std::vector<int> answer = {'{', id("\"n\""), ':', id("1081"), ',', id("\"ok\""), ':', id("true"), '}', 0};
        for (int blank : {10, 32, 0}) { // 0: a line break, else a tab, else a space
            auto session = start();
            out.clear();
            size_t pos = 0;
            while (out.size() < 4096) {
                mask(session);
                int t = blank ? blank : allowed(10) ? 10 : allowed(9) ? 9 : 32;
                if (!allowed(t)) t = answer.at(pos++);
                assert(allowed(t));
                if (!t) break;
                session.advance_token(t);
                out.push_back(t);
            }
            std::printf("%s blank=%d tokens=%zu\n", typed ? "schema" : "object", blank, out.size());
            if (pos != answer.size() || (!blank && out.size() > 110)) ++failures;
        }
        if (failures) continue;
        assert(cache.misses() <= 12);
        auto probe = [&](std::vector<int32_t> prefix) {
            auto session = start();
            for (auto t : prefix) session.advance_token(t);
            mask(session);
        };
        cache.clear();
        probe({10, 10}); // A cold cache at the limit must still store a reusable mask.
        assert(allowed('{') && !allowed(10) && !allowed(13));
        assert(!allowed(' ') && !allowed(9)); // Nothing to indent before the first brace.
        probe({'{', 10, 10}); // Inside, the next line may be indented.
        assert(allowed(' ') && allowed(9) && allowed(id("  \"n\":")) && !allowed(10) && !allowed(13));
        probe({'{', 10, 10, ' ', ' ', 9, ' ', ' ', 9, ' '});
        assert(allowed(' ') && !allowed(id("  \"n\":")));
        probe({'{', 13, 10, 13, 10, ' ', ' ', 9, ' ', ' ', 9, ' ', ' '});
        assert(!allowed(' ') && !allowed(9) && allowed('"'));
        probe({});
        assert(allowed(id(pad)) && !allowed(id(pad + " ")) && !allowed(id("{\n\n\n")));
        assert(allowed(id("\n\n")) && !allowed(id("\n \n\n")));
        probe({10});
        assert(!allowed(id("\n\n")) && allowed(id(" \n{ \n")));
        probe({13, 10, 13});
        assert(allowed(10) && !allowed(13));
        probe({'{', id(pad)});
        assert(!allowed(' ') && allowed('"') && !allowed(id("  \"n\":")));
        probe(std::vector<int32_t>(255, ' '));
        assert(allowed(' ') && !allowed(id("  {")) && allowed('{'));
        probe({});
        assert(allowed(id("  {"))); // The last probe must not poison the shared mask.
        probe({'{', '"', 's', '"', ':'});
        assert(allowed(id("\"\\\""+pad+pad+"\"")));
        probe({'{', '"', 's', '"', ':', '"', '\\', '"', id(pad)});
        assert(allowed(id(pad + " ")));
        for (std::string indent : {"  ", "    ", "        ", "\t"}) {
            std::string s = "{\n" + indent + "\"n\": 1081,\n\n" + indent + "\"ok\": true,\n" + indent + "\"a\": ";
            std::string spaces = indent;
            for (int i = 1; i < 12; ++i) s += "[\n" + (spaces += indent);
            s += "0";
            for (int i = 1; i < 12; ++i) s += "\n" + spaces.erase(spaces.size() - indent.size()) + "]";
            s += "\n}\n";
            auto session = start();
            out.clear();
            for (unsigned char c : s) {
                mask(session);
                assert(allowed(c));
                session.advance_token(c);
                out.push_back(c);
            }
            mask(session);
            assert(allowed(0));
        }
    }
    return failures != 0;
}
