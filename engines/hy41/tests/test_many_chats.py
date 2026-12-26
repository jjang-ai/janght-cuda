#!/usr/bin/env python3
"""CPU test, no GPU: chats that take turns must continue exactly as if each had the engine to itself (chat_cache_mb),
within the memory limit, and with every rank keeping the same chats."""
import pathlib, subprocess as sp, sys, tempfile

sys.dont_write_bytecode = True

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "cpu_engine"))
from build import build

code = r'''
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#define private public
#include "fake_engine_parts.h"
#undef private
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
using namespace hy41;
using Words = std::vector<int32_t>;
constexpr size_t GiB = 1ULL << 30;
static int bad = 0;
static void check(bool ok, const char* what) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", what); bad += !ok; }

static std::unique_ptr<Hy41Engine> engine(int cache_mb, int rank = 0, int world = 1) {
    EngineConfig cfg; cfg.max_seq_len = 32768; cfg.enable_engram = false; cfg.enable_graphs = false;
    cfg.chat_cache_mb = cache_mb; cfg.rank = rank; cfg.world_size = world;
    auto e = std::make_unique<Hy41Engine>(); std::string err;
    if (!e->init(cfg, &err)) std::exit(2);
    return e;
}

// The kernels that write these rows do nothing here, so write a value that depends on the text up to that row
static void fill(SeqState& s) {
    uint64_t h = 1469598103934665603ULL;
    const auto& t = s.token_history;
    for (int i = 0; i < s.seq_len; ++i) {
        h = (h ^ uint64_t(t[i])) * 1099511628211ULL;
        for (int l = 0; l < 12; ++l) {
            const uint64_t v = h + l;
            std::memcpy(s.dsa[l].d_k_pe + size_t(i) * kQkRopeDim, &v, 8);
            if (i % 4 == 3) std::memcpy(s.dsa[l].d_grp_keys + size_t(i / 4) * kIdxHeadDim, &v, 8);
            if (i >= s.dsa[l].tail_base_pos && i < s.dsa[l].tail_base_pos + 4) std::memcpy(s.dsa[l].d_tail_keys + size_t(i - s.dsa[l].tail_base_pos) * kIdxHeadDim, &v, 8);
        }
        for (int l = 0; l < 30 && i > s.seq_len - 10000; ++l) {
            const uint64_t v = h + 100 + l;
            std::memcpy(s.swa[l].d_k_pe + size_t(i % SwaLayerState::kRingCap) * kQkRopeDim, &v, 8);
        }
    }
    s.engram_tail = {{int64_t(h >> 20), int64_t(h & 0xFFFFF)}};
}

// Every row the next token may read
static bool same(const SeqState& a, const SeqState& b) {
    if (a.seq_len != b.seq_len || a.token_history != b.token_history || std::memcmp(&a.engram_tail, &b.engram_tail, sizeof(a.engram_tail))) return false;
    const size_t n = a.seq_len;
    for (int l = 0; l < 12; ++l) {
        const auto &x = a.dsa[l], &y = b.dsa[l];
        if (x.len != y.len || x.group_count != y.group_count || x.tail_len != y.tail_len || x.tail_base_pos != y.tail_base_pos) return false;
        if (std::memcmp(x.d_c_kv, y.d_c_kv, n * kKvLoraRank * 2) || std::memcmp(x.d_k_pe, y.d_k_pe, n * kQkRopeDim * 2)) return false;
        if (std::memcmp(x.d_grp_keys, y.d_grp_keys, size_t(x.group_count) * kIdxHeadDim * 2)) return false;
        if (std::memcmp(x.d_tail_keys, y.d_tail_keys, size_t(x.tail_len) * kIdxHeadDim * 2)) return false;
    }
    for (int l = 0; l < 30; ++l) {
        if (a.swa[l].len != b.swa[l].len) return false;
        for (int p = std::max(0, a.seq_len - kSlidingWindow); p < a.seq_len; ++p) {
            const size_t r = p % SwaLayerState::kRingCap;
            if (std::memcmp(a.swa[l].d_c_kv + r * kKvLoraRank, b.swa[l].d_c_kv + r * kKvLoraRank, kKvLoraRank * 2)) return false;
            if (std::memcmp(a.swa[l].d_k_pe + r * kQkRopeDim, b.swa[l].d_k_pe + r * kQkRopeDim, kQkRopeDim * 2)) return false;
        }
    }
    return true;
}

// A client: each turn sends the chat so far plus new words. `strip`: the reply comes back without its first 30 words (the thinking).
struct Chat {
    int id; bool strip; Words text; int turn = 0;
    void ask(int n) { for (int i = 0; i < n; ++i) text.push_back(60000 + id * 1000 + (turn * 31 + i) % 977); ++turn; }
    void reply(const Words& out) { text.insert(text.end(), out.begin() + (strip ? 30 : 0), out.end()); }
};
static bool say(Hy41Engine& e, const Words& prompt, Words& out, StepTiming& tm) {
    SamplingParams sp; sp.max_tokens = 100;
    fake::count = {}; fake::draft_calls = 0; fake::text = prompt;
    if (!e.generate(prompt, sp, out, &tm)) std::exit(3);
    int32_t w = prompt.back(); bool ok = out.size() == 100 && !fake::count.kv_rows_of_other_text && !fake::count.kv_rows_outside && !fake::count.copies_outside;
    for (int32_t o : out) { w = fake::next_word(w); ok = ok && o == w; }
    return ok;
}
static size_t kept(const Hy41Engine& e) { size_t n = 0; for (auto& c : e.saved_chats_) n += c.bytes; return n; }

static void taking_turns() {
    fake::memory = 100 * GiB;
    auto shared = engine(4096);
    std::unique_ptr<Hy41Engine> alone[3] = {engine(0), engine(0), engine(0)};
    Chat chats[3] = {{0, false, {}}, {1, true, {}}, {2, true, {}}};
    const int words[3][4] = {{3000, 50, 700, 9}, {15900, 300, 41, 2000}, {20001, 7, 2500, 600}}; // chats 1 and 2 pass the end of the SWA ring
    const int order[] = {0, 1, 2, 0, 1, 2, 2, 1, 0, 0, 2, 1};
    bool replies = true, reused = true, rows = true;
    int turns[3] = {0, 0, 0};
    for (int c : order) {
        chats[c].ask(words[c][turns[c]++]);
        // What generate() does first; from there on both engines must read the same rows
        for (Hy41Engine* e : {shared.get(), alone[c].get()}) {
            e->switch_chat(chats[c].text);
            e->last_prompt_len_ = int(chats[c].text.size());
            e->truncate_sequence_to(e->prefix_match_len(chats[c].text));
        }
        rows = rows && same(shared->state_, alone[c]->state_);
        Words a, b; StepTiming ta, tb;
        replies = say(*shared, chats[c].text, a, ta) && say(*alone[c], chats[c].text, b, tb) && a == b && replies;
        reused = reused && ta.cached_tokens == tb.cached_tokens && (turns[c] == 1 || ta.cached_tokens > 0);
        fill(shared->state_); fill(alone[c]->state_);
        chats[c].reply(a);
    }
    check(replies, "three chats taking turns: same replies as alone");
    check(reused, "three chats taking turns: only the new words are read");
    check(rows, "three chats taking turns: same KV, indexer and Engram state as alone");

    // Chat 1 just came back: its window rows further back are not in its copy, so a prompt that leaves it there is read again
    Words q(chats[1].text.begin(), chats[1].text.begin() + 15500), oq; q.insert(q.end(), 900, 55); StepTiming tq;
    check(say(*shared, q, oq, tq), "a chat that leaves another one before the rows that were kept");

    // The three chats share a long start with a new one
    Words p(chats[0].text.begin(), chats[0].text.begin() + 1000), out; p.insert(p.end(), 3000, 77); StepTiming tm;
    check(say(*shared, p, out, tm), "a chat that shares only its start with another");
}

static void memory_limit() {
    fake::memory = 100 * GiB;
    auto e = engine(700); // room for two chats of 16K words
    bool fits = true, right = true;
    std::vector<Chat> chats; for (int i = 0; i < 5; ++i) { chats.push_back({i, true, {}}); chats[i].ask(16000); }
    auto turn = [&](int c) { Words o; StepTiming tm; right = say(*e, chats[c].text, o, tm) && right; fits = fits && kept(*e) <= 700ULL << 20; return tm.cached_tokens; };
    for (int c = 0; c < 5; ++c) turn(c);
    check(e->saved_chats_.size() == 2 && fits && right, "the limit holds, the newest chats are kept");
    check(turn(3) > 15900 && turn(0) == 0 && right && fits, "a kept chat comes back, a forgotten one is read again");
    turn(1); turn(2);
    const size_t before = e->saved_chats_.size();
    fake::memory = fake::used + 7 * GiB; // something else took the memory
    turn(4);
    check(before == 2 && e->saved_chats_.empty() && right, "less than 8 GiB free: the kept chats are given back");
    turn(1);
    check(e->saved_chats_.empty() && right, "less than 8 GiB free: nothing is kept");
    fake::memory = 100 * GiB; turn(2); turn(3); e->destroy();
    check(e->saved_chats_.empty(), "destroy() frees the kept chats");
    auto off = engine(0); Words o; StepTiming tm;
    say(*off, chats[0].text, o, tm); say(*off, chats[1].text, o, tm); say(*off, chats[0].text, o, tm);
    check(off->saved_chats_.empty() && tm.cached_tokens == 0, "off by default");
}

// The connection is lost after n control messages, wherever that is in a switch: the request must fail, not hang
static void lost_connection() {
    fake::memory = 100 * GiB; fake::peer_fd = -1;
    for (auto& m : fake::engram_masks) m = 1;       // the other rank always has room
    auto e = engine(700, 0, 2);
    std::vector<Chat> chats; Words o; StepTiming tm; SamplingParams sp; sp.max_tokens = 20;
    for (int i = 0; i < 4; ++i) { chats.push_back({i, true, {}}); chats[i].ask(16000); say(*e, chats[i].text, o, tm); }
    bool failed = true, kept_ok = true; std::fflush(stdout);
    signal(SIGALRM, [](int) { const char m[] = "FAIL a lost connection hangs the request\n"; (void)!write(1, m, sizeof(m) - 1); _exit(1); });
    for (int n = 0; n < 15; ++n) {                  // chat n % 4 was dropped or put aside; a switch takes up to 12 messages, then come the forwards
        alarm(20);
        fake::steps_left = n; fake::count = {}; fake::draft_calls = 0; fake::text = chats[n % 4].text;
        failed = !e->generate(chats[n % 4].text, sp, o, &tm) && failed;
        fake::steps_left = -1;
        kept_ok = kept_ok && e->saved_chats_.size() <= 3;
    }
    alarm(0);
    check(failed && kept_ok, "a lost connection fails the request at any point of a switch");
    bool right = true; for (int c : {0, 1, 0}) right = say(*e, chats[c].text, o, tm) && right;
    check(right && tm.cached_tokens > 15900, "and leaves the kept chats usable");
    for (auto& m : fake::engram_masks) m = 0;       // no room on the other rank: chats are dropped, and the connection goes on the way
    const size_t before = e->saved_chats_.size(); std::fflush(stdout); alarm(20); failed = true;
    for (int n : {3, 4}) { fake::steps_left = n; failed = !e->generate(chats[2].text, sp, o, &tm) && failed; }
    alarm(0); fake::steps_left = -1;
    check(failed && before > 0 && e->saved_chats_.size() == before, "a lost connection while chats are given back fails the request");
}

static uint64_t digest(const Hy41Engine& e) {
    uint64_t h = 7; auto add = [&](const void* p, size_t n) { for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(p)[i]) * 1099511628211ULL; };
    auto num = [&](int64_t v) { add(&v, 8); };
    num(e.state_.seq_len); add(e.state_.token_history.data(), e.state_.token_history.size() * 4);
    for (auto& c : e.saved_chats_) { num(c.swa_from); num(c.bytes); num(c.group_count); num(c.tail_len); add(c.tokens.data(), c.tokens.size() * 4); }
    return h;
}
static void two_ranks() {
    int s[2]; if (socketpair(AF_UNIX, SOCK_STREAM, 0, s)) std::exit(4);
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) { // rank 1 has less memory: room for two chats, rank 0 for all
        fake::peer_fd = -1; fake::memory = 100 * GiB;
        auto e = engine(0, 1, 2);
        fake::memory = fake::used + 8 * GiB + (700ULL << 20);
        fake::peer_fd = s[1];
        const int rc = e->run_worker_loop();
        const uint64_t d[2] = {digest(*e), e->saved_chats_.size()};
        std::_Exit(rc == 0 && write(s[1], d, 16) == 16 ? 0 : 1);
    }
    fake::memory = 100 * GiB; fake::peer_fd = -1;
    auto e = engine(8192, 0, 2);
    fake::peer_fd = s[0];
    bool right = true; std::vector<Chat> chats;
    for (int i = 0; i < 4; ++i) { chats.push_back({i, i % 2 == 1, {}}); chats[i].ask(16000); }
    int back = 0;
    for (int c : {0, 1, 2, 3, 2, 3, 2, 0, 3}) {
        Words o; StepTiming tm; right = say(*e, chats[c].text, o, tm) && right; chats[c].reply(o); chats[c].ask(40); back += tm.cached_tokens > 15900;
    }
    const uint64_t mine[2] = {digest(*e), e->saved_chats_.size()}; uint64_t theirs[2] = {0, 0};
    e->stop_workers();
    const bool got = recv(s[0], theirs, 16, MSG_WAITALL) == 16; int st = 1; waitpid(pid, &st, 0);
    fake::peer_fd = -1;
    check(right && got && st == 0 && back == 4, "two ranks: chats come back");
    check(mine[0] == theirs[0] && mine[1] == 1 && theirs[1] == 1, "two ranks: both keep the same chats, no more than the fuller rank has room for");
}
int main() { taking_turns(); memory_limit(); lost_connection(); two_ranks(); return bad != 0; }
'''
with tempfile.TemporaryDirectory() as t:
    sys.exit(sp.run([build(t, code)]).returncode)
