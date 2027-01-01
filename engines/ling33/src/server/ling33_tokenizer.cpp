// ============================================================================
// ling33_tokenizer.cpp — Zero-Dependency ByteLevel BPE + O(N) SpecialTokenTrie
//                        + Exact Ling-3.3 Bailing V3 Chat Template
// ============================================================================

#include "ling33_server.h"
#include "ling33_unicode.h"
#include "ling33_nfc.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <queue>
#include <sstream>

namespace fs = std::filesystem;

namespace ling33 {
namespace {

static void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

static uint32_t parse_hex4(const std::string& s, size_t i) {
    uint32_t v = 0;
    for (int k = 0; k < 4 && i + k < s.size(); ++k) {
        char c = s[i + k];
        v <<= 4;
        if      (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
    }
    return v;
}

static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

static bool parse_jstr(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char e = s[++i]; ++i;
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4(s, i); i += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        uint32_t lo = parse_hex4(s, i + 2);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) { cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00)); i += 6; }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(s[i++]);
        }
    }
    if (i < s.size() && s[i] == '"') { ++i; return true; }
    return false;
}

static bool skip_jval(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    if (s[i] == '"') { std::string tmp; return parse_jstr(s, i, tmp); }
    if (s[i] == '{' || s[i] == '[') {
        int d = 0; bool in_s = false;
        while (i < s.size()) {
            char c = s[i++];
            if (in_s) {
                if (c == '\\') { if (i >= s.size()) return false; ++i; }
                else if (c == '"') in_s = false;
            } else {
                if (c == '"') in_s = true;
                else if (c == '{' || c == '[') ++d;
                else if (c == '}' || c == ']') { if (--d <= 0) return true; }
            }
        }
        return false;
    }
    const size_t start = i;
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') ++i;
    return i > start;
}

struct ByteLevelTables {
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;
    ByteLevelTables() {
        bool pr[256]{};
        for (int b = 33; b <= 126; ++b) pr[b] = true;
        for (int b = 161; b <= 172; ++b) pr[b] = true;
        for (int b = 174; b <= 255; ++b) pr[b] = true;
        int ex = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = pr[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(ex++);
            std::string u; append_utf8(u, cp);
            byte_to_utf8[b] = u;
            utf8_to_byte[u] = static_cast<uint8_t>(b);
        }
    }
};
static const ByteLevelTables& bl_tables() { static const ByteLevelTables t; return t; }

static inline uint64_t hash_pair(int32_t a, int32_t b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

// Hangul syllables have a regular decomposition, so none are in the tables.
constexpr uint32_t SBase = 0xAC00, LBase = 0x1100, VBase = 0x1161, TBase = 0x11A7;
constexpr uint32_t LCount = 19, VCount = 21, TCount = 28, NCount = VCount*TCount, SCount = LCount*NCount;

static void decompose(uint32_t cp, std::u32string& out) {
    if (cp - SBase < SCount) {
        const auto n = cp - SBase;
        out += LBase + n/NCount;
        out += VBase + (n%NCount)/TCount;
        if (n%TCount) out += TBase + n%TCount;
        return;
    }
    if (cp >= 0xC0) {
        const auto& table = unicode::mappings;
        const auto* it = std::lower_bound(std::begin(table), std::end(table), cp,
            [](const auto& row, uint32_t c) { return row.code < c; });
        if (it != std::end(table) && it->code == cp) {
            decompose(it->first, out);
            if (it->second) decompose(it->second, out);
            return;
        }
    }
    out += cp;
}

static uint32_t compose(uint32_t a, uint32_t b) {
    if (b < 0x300) return 0;
    if (a - LBase < LCount && b - VBase < VCount)
        return SBase + (a-LBase)*NCount + (b-VBase)*TCount;
    if (a - SBase < SCount && (a-SBase)%TCount == 0 && b > TBase && b - TBase < TCount)
        return a + (b-TBase);

    const auto& pairs = unicode::compositions;
    const auto* it = std::lower_bound(std::begin(pairs), std::end(pairs), hash_pair(a, b),
        [](uint16_t index, uint64_t key) {
            const auto& m = unicode::mappings[index];
            return hash_pair(m.first, m.second) < key;
        });
    if (it == std::end(pairs)) return 0;
    const auto& m = unicode::mappings[*it];
    return m.first == a && m.second == b ? m.code : 0;
}

static uint8_t combining_class(uint32_t cp) {
    if (cp < 0x300) return 0;
    const auto& table = unicode::marks;
    const auto* it = std::lower_bound(std::begin(table), std::end(table), cp,
        [](const auto& r, uint32_t c) { return r.last < c; });
    return it != std::end(table) && it->first <= cp ? it->order : 0;
}

static std::u32string normalize_nfc(const std::string& bytes) {
    std::u32string text;
    text.reserve(bytes.size());
    for (size_t i = 0; i < bytes.size();) {
        const auto lead = static_cast<unsigned char>(bytes[i++]);
        if (lead < 0x80) { text += lead; continue; }
        const size_t n = lead < 0xC2 || lead > 0xF4 ? 0 : lead < 0xE0 ? 1 : lead < 0xF0 ? 2 : 3;
        uint32_t cp = lead & (0x3F >> n);
        size_t j = 0;
        while (j < n && i+j < bytes.size() && (bytes[i+j] & 0xC0) == 0x80) {
            cp = (cp << 6) | (bytes[i+j] & 0x3F);
            ++j;
        }
        if (!n || j != n || (n == 2 && cp < 0x800) || (n == 3 && cp < 0x10000) ||
            (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) {
            text += 0x110000 + lead; // preserve an invalid byte for byte-level BPE
            continue;
        }
        i += n;
        decompose(cp, text);
    }

    // Order marks within each run, preserving the order of equal classes.
    for (size_t i = 0; i < text.size();) {
        if (!combining_class(text[i])) { ++i; continue; }
        size_t first = i++;
        while (i < text.size() && combining_class(text[i])) ++i;
        if (i - first > 1)
            std::stable_sort(text.begin()+first, text.begin()+i,
                [](uint32_t a, uint32_t b) { return combining_class(a) < combining_class(b); });
    }

    // Compose in place. A retained mark of equal or higher class blocks
    // composition. A mark absorbed by the starter does not.
    size_t starter = std::u32string::npos, end = 0;
    uint8_t last = 0;
    for (uint32_t cp : text) {
        const auto order = combining_class(cp);
        if (starter != std::u32string::npos && (last == 0 || last < order)) {
            if (auto combined = compose(text[starter], cp)) {
                text[starter] = combined;
                continue;
            }
        }
        if (!order) starter = end;
        text[end++] = cp;
        last = order;
    }
    text.resize(end);
    return text;
}

static unicode::Kind kind(uint32_t cp) {
    if (cp < 128) {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return unicode::Letter;
        if (cp >= '0' && cp <= '9') return unicode::Number;
        return cp == ' ' || (cp >= 9 && cp <= 13) ? unicode::Space : unicode::Other;
    }
    const auto& table = unicode::kinds;
    const auto* it = std::lower_bound(std::begin(table), std::end(table), cp,
        [](const auto& r, uint32_t c) { return r.last < c; });
    return it != std::end(table) && it->first <= cp ? it->kind : unicode::Other;
}

// Ling's isolated Split rules, in priority order. Work on ASCII directly
// or on normalized code points, before the byte-level vocabulary mapping.
template<class Text, class Emit>
static void split_plain(const Text& text, Emit emit) {
    const size_t n = text.size();
    auto newline = [&](size_t i) { return text[i] == '\r' || text[i] == '\n'; };
    auto lower = [](uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
    for (size_t i = 0; i < n;) {
        size_t j = i+1;
        if (text[i] == '\'' && j < n) {
            const auto c = lower(text[j]);
            const auto d = j+1 < n ? lower(text[j+1]) : 0;
            if (c == 's' || c == 'd' || c == 'm' || c == 't' || c == 0x17F) ++j;
            else if ((c == 'l' && d == 'l') || ((c == 'v' || c == 'r') && d == 'e')) j += 2;
            if (j > i+1) { emit(i, j); i = j; continue; }
        }
        const auto k = kind(text[i]);
        if (k == unicode::Number) {
            // Each number character is a separate piece, even within a run.
        } else if (k == unicode::Letter || (!newline(i) && j < n && kind(text[j]) == unicode::Letter)) {
            while (j < n && kind(text[j]) == unicode::Letter) ++j;
        } else if (k == unicode::Other || (text[i] == ' ' && j < n && kind(text[j]) == unicode::Other)) {
            while (j < n && kind(text[j]) == unicode::Other) ++j;
            while (j < n && newline(j)) ++j;
        } else {
            size_t after_nl = newline(i) ? j : 0;
            while (j < n && kind(text[j]) == unicode::Space) {
                if (newline(j)) after_nl = j+1;
                ++j;
            }
            if (after_nl) j = after_nl;
            else if (j < n && j > i+1) --j; // leave the final space for the next piece
        }
        emit(i, j);
        i = j;
    }
}

static std::vector<std::string> pretokenize_plain(const std::string& text) {
    std::vector<std::string> out;
    if (std::all_of(text.begin(), text.end(), [](unsigned char c) { return c < 128; })) {
        split_plain(text, [&](size_t a, size_t b) { out.emplace_back(text, a, b-a); });
        return out;
    }
    const auto normalized = normalize_nfc(text);
    split_plain(normalized, [&](size_t a, size_t b) {
        auto& piece = out.emplace_back();
        for (size_t i = a; i < b; ++i) {
            const uint32_t cp = normalized[i];
            if (cp >= 0x110000) piece += static_cast<char>(cp - 0x110000);
            else append_utf8(piece, cp);
        }
    });
    return out;
}

static std::string decode_bytelevel_piece(const std::string& p) {
    const auto& bl = bl_tables();
    std::string out;
    out.reserve(p.size());
    size_t i = 0;
    while (i < p.size()) {
        unsigned char b = static_cast<unsigned char>(p[i]);
        size_t clen = (b < 0x80) ? 1 : ((b < 0xE0) ? 2 : ((b < 0xF0) ? 3 : 4));
        if (i + clen > p.size()) clen = 1;
        std::string ch = p.substr(i, clen);
        auto it = bl.utf8_to_byte.find(ch);
        if (it != bl.utf8_to_byte.end()) out.push_back(static_cast<char>(it->second));
        else out += ch;
        i += clen;
    }
    return out;
}

} // namespace

bool Tokenizer::load(const std::string& model_or_pack_dir, std::string* err) {
    std::string path = model_or_pack_dir;
    if (fs::is_directory(path)) path += "/tokenizer.json";
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { if (err) *err = "Cannot open " + path; return false; }
    std::ostringstream ss; ss << ifs.rdbuf();
    const std::string s = ss.str();

    // Refuse truncated / incomplete tokenizer.json (PR #159 / #162 parity)
    {
        size_t p = 0;
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '{' || !skip_jval(s, p)) {
            if (err) *err = "Incomplete tokenizer.json: " + path;
            return false;
        }
        skip_ws(s, p);
        if (p != s.size()) {
            if (err) *err = "Trailing garbage in tokenizer.json: " + path;
            return false;
        }
    }

    id_to_piece_.assign(kVocab, "");
    is_special_.assign(kVocab, 0);
    piece_to_id_.clear();
    merge_ranks_.clear();
    special_trie_.clear();
    special_trie_.push_back(TrieNode{});

    auto insert_trie = [&](const std::string& tok, int32_t id) {
        int cur = 0;
        for (unsigned char b : tok) {
            auto it = special_trie_[cur].next.find(b);
            if (it == special_trie_[cur].next.end()) {
                int nxt = static_cast<int>(special_trie_.size());
                special_trie_[cur].next[b] = nxt;
                special_trie_.push_back(TrieNode{});
                cur = nxt;
            } else {
                cur = it->second;
            }
        }
        special_trie_[cur].token_id = id;
    };

    // JSON keys can be sorted, and merge rules can contain tokens named "vocab".
    // Look up direct members, skipping the contents of each preceding value.
    auto member = [&](size_t pos, const char* name) -> size_t {
        if (pos == std::string::npos) return pos;
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos++] != '{') return std::string::npos;
        std::string key;
        while (parse_jstr(s, pos, key)) {
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos++] != ':') break;
            skip_ws(s, pos);
            if (key == name && pos < s.size()) return pos;
            if (!skip_jval(s, pos)) break;
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos++] != ',') break;
        }
        return std::string::npos;
    };

    // 1. Parse added_tokens
    if (size_t i = member(0, "added_tokens"); i != std::string::npos) {
        if (s[i] == '[') {
            ++i;
            while (i < s.size()) {
                skip_ws(s, i);
                if (i >= s.size() || s[i] == ']') break;
                if (s[i] == ',') { ++i; continue; }
                if (s[i] != '{') break;
                ++i;
                int32_t id = -1; std::string content; bool special = false;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (s[i] == '}') { ++i; break; }
                    if (s[i] == ',') { ++i; continue; }
                    std::string k; if (!parse_jstr(s, i, k)) break;
                    skip_ws(s, i); if (i < s.size() && s[i] == ':') ++i;
                    skip_ws(s, i);
                    if (k == "id") {
                        char* end = nullptr;
                        id = static_cast<int32_t>(std::strtol(s.c_str() + i, &end, 10));
                        i = static_cast<size_t>(end - s.c_str());
                    } else if (k == "content") {
                        parse_jstr(s, i, content);
                    } else if (k == "special") {
                        special = (s.compare(i, 4, "true") == 0);
                        skip_jval(s, i);
                    } else skip_jval(s, i);
                }
                if (id >= 0 && !content.empty()) {
                    if (id >= static_cast<int32_t>(id_to_piece_.size())) {
                        id_to_piece_.resize(id + 1); is_special_.resize(id + 1, 0);
                    }
                    id_to_piece_[id] = content;
                    piece_to_id_[content] = id;
                    is_special_[id] = (special || id >= 156892) ? 1 : 0;
                    insert_trie(content, id);
                }
            }
        }
    }

    // 2. Parse model.vocab
    const size_t mp = member(0, "model");
    size_t i = member(mp, "vocab");
    if (i == std::string::npos || s[i] != '{') {
        if (err) *err = "tokenizer.json missing model.vocab";
        return false;
    }
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] == '}') { ++i; break; }
        if (s[i] == ',') { ++i; continue; }
        std::string tok; if (!parse_jstr(s, i, tok)) break;
        skip_ws(s, i); if (i < s.size() && s[i] == ':') ++i;
        skip_ws(s, i);
        char* end = nullptr;
        int32_t id = static_cast<int32_t>(std::strtol(s.c_str() + i, &end, 10));
        i = static_cast<size_t>(end - s.c_str());
        if (id >= 0) {
            if (id >= static_cast<int32_t>(id_to_piece_.size())) {
                id_to_piece_.resize(id + 1); is_special_.resize(id + 1, 0);
            }
            piece_to_id_.emplace(tok, id);
            if (id_to_piece_[id].empty()) id_to_piece_[id] = std::move(tok);
        }
    }

    // 3. Parse model.merges (handles both ["a","b"] and "a b")
    if (size_t j = member(mp, "merges"); j != std::string::npos) {
        if (s[j] == '[') {
            ++j; int rank = 0;
            merge_ranks_.reserve(200000);
            while (j < s.size()) {
                skip_ws(s, j);
                if (j >= s.size() || s[j] == ']') break;
                if (s[j] == ',') { ++j; continue; }
                std::string a, b;
                if (s[j] == '[') {
                    ++j;
                    if (!parse_jstr(s, j, a)) break;
                    skip_ws(s, j); if (j < s.size() && s[j] == ',') ++j;
                    if (!parse_jstr(s, j, b)) break;
                    skip_ws(s, j); if (j < s.size() && s[j] == ']') ++j;
                } else if (s[j] == '"') {
                    std::string pair;
                    if (!parse_jstr(s, j, pair)) break;
                    size_t sp = pair.find(' ');
                    if (sp != std::string::npos) { a = pair.substr(0, sp); b = pair.substr(sp + 1); }
                } else break;
                auto ia = piece_to_id_.find(a), ib = piece_to_id_.find(b);
                if (ia != piece_to_id_.end() && ib != piece_to_id_.end()) {
                    merge_ranks_.emplace(hash_pair(ia->second, ib->second), rank++);
                }
            }
        }
    }

    // Pre-decode non-special vocab pieces to raw UTF-8 strings for fast decode & JSON FSM!
    for (size_t id = 0; id < id_to_piece_.size(); ++id) {
        if (!is_special_[id] && !id_to_piece_[id].empty()) {
            id_to_piece_[id] = decode_bytelevel_piece(id_to_piece_[id]);
        }
    }

    return true;
}

bool Tokenizer::is_special(int32_t id) const noexcept {
    return id >= 0 && id < static_cast<int32_t>(is_special_.size()) && is_special_[id] != 0;
}

void Tokenizer::bpe_encode_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
    const auto& bl = bl_tables();
    for (const auto& piece : pretokenize_plain(chunk)) {
        if (piece.empty()) continue;
        std::vector<int32_t> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) {
            auto it = piece_to_id_.find(bl.byte_to_utf8[b]);
            if (it != piece_to_id_.end()) syms.push_back(it->second);
        }
        auto merged_id = [&](int32_t left, int32_t right) -> int32_t {
            std::string key;
            for (unsigned char b : id_to_piece_[left]) key += bl.byte_to_utf8[b];
            for (unsigned char b : id_to_piece_[right]) key += bl.byte_to_utf8[b];
            auto it = piece_to_id_.find(key);
            return it == piece_to_id_.end() ? -1 : it->second;
        };

        // Keep the simple scan for short words. A paragraph without spaces
        // can be one piece, so update just the two neighbours after a merge.
        if (syms.size() > 32) {
            const size_t n = syms.size();
            std::vector<size_t> prev(n), next(n);
            using Pair = std::pair<int, size_t>; // rank, then leftmost position
            std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> pairs;
            auto rank = [&](size_t k) {
                if (k >= n || syms[k] < 0 || next[k] >= n) return INT_MAX;
                auto it = merge_ranks_.find(hash_pair(syms[k], syms[next[k]]));
                return it == merge_ranks_.end() ? INT_MAX : it->second;
            };
            auto enqueue = [&](size_t k) {
                int r = rank(k);
                if (r != INT_MAX) pairs.emplace(r, k);
            };
            for (size_t k = 0; k < n; ++k) {
                prev[k] = k ? k - 1 : n;
                next[k] = k + 1;
                enqueue(k);
            }
            while (!pairs.empty()) {
                auto [r, k] = pairs.top();
                pairs.pop();
                if (rank(k) != r) continue; // changed or removed since insertion
                const size_t right = next[k];
                int32_t id = merged_id(syms[k], syms[right]);
                if (id < 0) break;
                syms[k] = id;
                syms[right] = -1;
                next[k] = next[right];
                if (next[k] < n) prev[next[k]] = k;
                enqueue(prev[k]);
                enqueue(k);
            }
            for (int32_t id : syms) if (id >= 0) out.push_back(id);
            continue;
        }

        while (syms.size() > 1) {
            int best_rank = INT_MAX;
            size_t best_pos = std::string::npos;
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                auto it = merge_ranks_.find(hash_pair(syms[k], syms[k + 1]));
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = k;
                }
            }
            if (best_pos == std::string::npos) break;
            int32_t id = merged_id(syms[best_pos], syms[best_pos + 1]);
            if (id < 0) break;
            syms[best_pos] = id;
            syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos + 1));
        }
        out.insert(out.end(), syms.begin(), syms.end());
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    const size_t n = text.size();
    size_t plain_start = 0;
    size_t i = 0;
    // O(N) single-pass SpecialTokenTrie scan (zero BPE DoS!)
    while (i < n) {
        int cur = 0;
        int32_t best_id = -1;
        size_t best_end = i;
        size_t j = i;
        while (j < n) {
            auto it = special_trie_[cur].next.find(static_cast<unsigned char>(text[j]));
            if (it == special_trie_[cur].next.end()) break;
            cur = it->second;
            ++j;
            if (special_trie_[cur].token_id >= 0) {
                best_id = special_trie_[cur].token_id;
                best_end = j;
            }
        }
        if (best_id >= 0) {
            if (i > plain_start) bpe_encode_chunk(text.substr(plain_start, i - plain_start), out);
            out.push_back(best_id);
            i = best_end;
            plain_start = i;
        } else {
            ++i;
        }
    }
    if (n > plain_start) bpe_encode_chunk(text.substr(plain_start, n - plain_start), out);
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_piece_.size())) return "";
    return id_to_piece_[id];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (skip_special && is_special(id)) continue;
        out += decode_token(id);
    }
    return out;
}

std::string Tokenizer::format_chat(
    const std::vector<ChatMessage>& messages,
    const std::string& tools_json,
    bool add_generation_prompt,
    bool enable_thinking,
    bool preserve_thinking,
    bool require_tool) const
{
    std::string out = "<role>SYSTEM</role>";
    size_t start_idx = 0;
    bool has_think_instr = false;
    if (!messages.empty() && messages[0].role == "system") {
        const auto& sc = messages[0].content;
        if (sc.find("detailed thinking on") != std::string::npos ||
            sc.find("detailed thinking off") != std::string::npos) {
            has_think_instr = true;
        }
        out += sc;
        if ((!tools_json.empty() || !has_think_instr) && !sc.empty() && sc.back() != '\n') out.push_back('\n');
        start_idx = 1;
    }
    if (!tools_json.empty()) {
        out += require_tool ? "# Tools\n\nYou MUST call a tool.\n\n"
                            : "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n";
        out += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + tools_json +
            "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\n"
            "If you need to use a function, for each function call, output the function name and arguments within the following XML format:\n"
            "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n"
            "<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n";
    }
    if (!has_think_instr) {
        out += enable_thinking ? "detailed thinking on" : "detailed thinking off";
    }
    out += "<|role_end|>";

    size_t keep_from = 0;
    if (!preserve_thinking) {
        // A tool result wrapped in a user message still belongs to the same query.
        const std::string end = "</tool_response>";
        keep_from = messages.size();
        for (size_t i = messages.size(); i > 0; --i) {
            const auto& m = messages[i - 1];
            if (m.role != "user") continue;
            if (m.content.rfind("<tool_response>", 0) == 0 && m.content.size() >= end.size() &&
                m.content.compare(m.content.size() - end.size(), end.size(), end) == 0) continue;
            keep_from = i;
            break;
        }
    }

    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "user") {
            out += "<role>HUMAN</role>" + m.content + "<|role_end|>";
        } else if (m.role == "assistant") {
            auto content = m.content;
            auto reasoning = m.reasoning_content;
            const auto close = !m.split && reasoning.empty() ? content.find("</think>") : std::string::npos;
            if (close != std::string::npos) {
                // An opening tag after answer text is an example. A thought can
                // also arrive without its opening tag. Keep everything after its first close.
                const auto open = content.find("<think>");
                if (open > close || open == content.find_first_not_of(" \t\r\n")) {
                    const size_t start = open < close ? open + 7 : 0;
                    reasoning = content.substr(start, close - start);
                    content.erase(0, close + 8);
                    content.erase(0, content.find_first_not_of('\n'));
                }
            }
            if (i < keep_from) reasoning.clear();
            if (!reasoning.empty()) {
                reasoning.erase(0, reasoning.find_first_not_of('\n'));
                reasoning.erase(reasoning.find_last_not_of('\n') + 1);
                content.erase(0, content.find_first_not_of('\n'));
            }
            // When the thought is omitted, a private-only turn has nothing left to render.
            if (m.saved_thought && reasoning.empty() && m.content.empty() && m.tool_calls_raw.empty()) continue;
            if (!m.tool_calls_raw.empty()) content.erase(content.find_last_not_of('\n') + 1);
            out += "<role>ASSISTANT</role>\n<think>" + reasoning + "</think>" + content;
            if (!m.tool_calls_raw.empty()) {
                if (!content.empty()) out += '\n';
                out += m.tool_calls_raw;
            }
            out += "<|role_end|>";
        } else if (m.role == "tool") {
            // Results are positional. Reorder only on a complete one-to-one
            // match with the preceding calls, just like the model template.
            const size_t first = i;
            while (i + 1 < messages.size() && messages[i + 1].role == "tool") ++i;
            std::vector<size_t> order;
            if (i > first && first && messages[first-1].role == "assistant" &&
                messages[first-1].call_ids.size() == i - first + 1) {
                std::unordered_map<std::string, size_t> by_id;
                for (size_t j = first; j <= i; ++j) {
                    const auto& item = messages[j];
                    if (!item.result_id.empty() && item.content.find("<|image_pad|>") == std::string::npos &&
                        item.content.find("<|video_pad|>") == std::string::npos)
                        by_id.emplace(item.result_id, j);
                }
                for (const auto& id : messages[first-1].call_ids) {
                    auto it = by_id.find(id);
                    if (it == by_id.end()) { order.clear(); break; }
                    order.push_back(it->second);
                    by_id.erase(it);
                }
            }
            out += "<role>OBSERVATION</role>";
            for (size_t j = first; j <= i; ++j)
                out += "\n<tool_response>\n" + messages[order.empty() ? j : order[j-first]].content + "\n</tool_response>";
            out += "<|role_end|>";
        } else if (m.role == "system") {
            out += "<role>SYSTEM</role>" + m.content + "<|role_end|>";
        } else {
            out += "<role>" + m.role + "</role>" + m.content + "<|role_end|>";
        }
    }

    if (add_generation_prompt) {
        out += enable_thinking ? "<role>ASSISTANT</role>\n<think>" : "<role>ASSISTANT</role>\n<think></think>";
    }
    return out;
}

} // namespace ling33
