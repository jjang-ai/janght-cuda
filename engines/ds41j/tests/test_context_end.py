#!/usr/bin/env python3
"""CPU test, no GPU: takes the two loops that give out a pass's words (Spark and graphics card) out of ds41j_engine.cu and runs replies
up to the end of the context. With drafting a reply must be the same words, with the same ending, as one word at a time."""
import pathlib, subprocess as sp, tempfile

s = (pathlib.Path(__file__).resolve().parents[1] / "src/model/ds41j_engine.cu").read_text()


def cut(a, b):
    i = s.index(a)
    return s[i:s.index(b, i)]


start = "bool finished = false;\n{0}const bool sl_has_rep"
spark = cut("\n            " + start.format(" " * 12), "\n            if (finished) {")
card = cut("\n        " + start.format(" " * 8), "\n        if (finished) {")
limits = cut("            const int rem_ctx = static_cast<int>(cfg_.max_ctx_len) - cur_seq - 1;", "            int slot_cap =")
code = r'''
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <utility>
#include <vector>
constexpr int32_t kEosTokenId = 1;
struct { uint32_t max_ctx_len; bool enable_sam_draft = true; } cfg_;
struct KvSlot { int seq_len; } kv;
struct { KvSlot& slot(int) { return kv; } } kv_pool_;
constexpr int32_t kNumericalFaultToken = -2;
constexpr unsigned JANGHT_STOP_CANCELLED = 3;
struct { int rank = 0; } weights_;
struct Slot {
    bool bypass_cache = false;
    std::vector<int32_t> tokens; int generated = 0, pending_tok = 0; bool ignore_eos = false; uint64_t request_id = 1;
    struct { int max_tokens; } params; struct { float repetition_penalty = 1, presence_penalty = 0, frequency_penalty = 0; } samp_ext;
    std::map<int32_t, int> all_tok_cnt, gen_tok_cnt; struct { void feed_one(int32_t) {} } sam;
};
using Reply = std::pair<std::vector<int32_t>, unsigned>;      // the words, and why it ended (1: the model stopped, 2: cut)
Reply run(bool spark, int prompt, int max_tokens, int eos_at, int draft, unsigned seed) {
    std::mt19937 rng(seed);
    auto word = [&](int pos) { return pos == eos_at ? kEosTokenId : 100 + pos; };   // what the model says at each place
    Slot sl; sl.params.max_tokens = max_tokens;
    for (int i = 0; i <= prompt; ++i) sl.tokens.push_back(word(i));                 // prompt and first word
    sl.generated = 1; kv.seq_len = prompt;
    Reply out{{word(prompt)}, 0};
    auto push_out = [&](uint64_t, int32_t t, bool, unsigned why, bool) { out.first.push_back(t); out.second = why; };
    const int sid = 0, sidx = 0, b = 0; const bool u_sam = false, used_sam[1] = {false}; const uint8_t active_is_sam[64]{};
    for (bool done = false; !done;) {
        const int cur_seq = kv.seq_len;
''' + limits + r'''
        const int K = std::min({draft, std::max(0, rem_ctx), std::max(0, rem_gen)}), n_acc = rng() % 3 ? K : int(rng() % (K + 1));
        int32_t draft_toks[1][64]{};
        for (int j = 0; j < n_acc; ++j) draft_toks[0][j] = word(cur_seq + 1 + j);
        const int32_t* active_drafts = draft_toks[0]; const int32_t bonus_or_fix_tok = word(cur_seq + 1 + n_acc), next_bonus_tok = bonus_or_fix_tok;
        kv.seq_len += 1 + n_acc;                                                     // the whole pass is stored before its words go out
        if (spark) {
''' + spark + r'''
            done = finished;
        } else {
''' + card + r'''
            done = finished;
        }
    }
    (void)sid; (void)sidx; (void)b; (void)u_sam; (void)used_sam; (void)active_is_sam;
    return out;
}
int main() {
    cfg_.max_ctx_len = 256;
    int bad = 0;
    for (bool spark : {true, false}) {
        int n = 0, wrong = 0, lost = 0;
        for (int prompt : {150, 200, 240, 250}) for (int max_tokens : {0, 256 - prompt, 5}) for (int eos_at : {-1, 253, 254, 255}) {
            const Reply one = run(spark, prompt, max_tokens, eos_at, 0, 1);
            for (int draft : {1, 3, 6, 31}) for (unsigned seed = 0; seed < 20; ++seed, ++n) {
                const Reply r = run(spark, prompt, max_tokens, eos_at, draft, seed);
                wrong += r != one; lost = std::max(lost, int(one.first.size()) - int(r.first.size()));
            }
        }
        printf("%s: %d of %d replies differ from one word at a time, up to %d words lost\n", spark ? "Spark" : "card", wrong, n, lost);
        bad += wrong;
    }
    return bad != 0;
}
'''
with tempfile.TemporaryDirectory() as t:
    src, exe = pathlib.Path(t, "t.cpp"), pathlib.Path(t, "t")
    src.write_text(code)
    sp.run(["g++", "-std=c++17", "-O1", "-fsanitize=undefined,address", "-fno-sanitize-recover=all", src, "-o", exe], check=True)
    raise SystemExit(sp.run([exe], timeout=120).returncode)
