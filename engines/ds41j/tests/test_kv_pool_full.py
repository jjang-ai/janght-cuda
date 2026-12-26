"""Run the engine's admission and page code on CPU with a small KV pool shared by several requests."""
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
engine = (root / "src/model/ds41j_engine.cu").read_text()
attn = (root / "src/kernels/ds41j_attn_csa2.cu").read_text()
header = (root / "include/ds41j_engine.h").read_text()
attn_h = (root / "include/ds41j_attn.h").read_text()


def section(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def method(source, cls, name):
    at = source.find(cls + "::" + name + "(")
    if at < 0:
        return ""
    start = source.rindex("\n", 0, at)
    return source[start:source.index("\n}", start) + 2].replace(cls + "::", "")


# Page bookkeeping is the engine's own; GPU copies and kernel launches do nothing here.
pool = "".join(method(attn, "KvPool", n) for n in (
    "alloc_page_with_owner", "alloc_page", "release_page", "ensure_capacity", "free_slot",
    "fork_from_checkpoint", "detach_pages", "release_detached_pages", "fork_from_detached"))
pool = re.sub(r"k_\w+<<<.*?>>>\(", "launch(", pool, flags=re.S)
methods = "".join(method(engine, "Engine", n) for n in (
    "free_pool_entry", "evict_one_host_prefix_entry", "demote_parked_slot_to_pool", "evict_one_gpu_prefix_entry",
    "allocate_slot", "ensure_kv_capacity", "kv_pool_fits", "stop_if_pool_full", "maybe_capture_checkpoint",
    "count_checkpoints", "trim_checkpoints", "park_or_free_slot", "submit_impl", "answer_next"))
for line in ("allocate_slot(int protect_slot", "evict_one_gpu_prefix_entry(int protect_slot"):
    methods = methods.replace(line, line + " = -1", 1)
methods = methods.replace("demote_parked_slot_to_pool(int slot_idx, bool capture_tip)",
                          "demote_parked_slot_to_pool(int slot_idx, bool capture_tip = true)")
methods = methods.replace("uint64_t protect_entry_id)", "uint64_t protect_entry_id = 0)")
methods = methods.replace("kv_pool_fits(int extra_tokens)", "kv_pool_fits(int extra_tokens = 0)")
methods = methods.replace("kv_pool_fits(int extra_tokens, int turns)", "kv_pool_fits(int extra_tokens = 0, int turns = 0)")

code = r"""
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
using namespace std;
using __nv_bfloat16 = uint16_t;
using uint4 = int;
using cudaStream_t = int;
#define CUDA_CHECK(x) ((void)0)
void cudaFree(__nv_bfloat16*) {}
template <typename... T> void launch(T...) {}
constexpr int kKvCompressRatios[4] = {2, 2, 2, 1};
constexpr int kNumLayers = 1, kNumEncoderLayers = 0, kSwaWindow = 1, kHeadDim = 1, kImageTokenId = 7, kMaxVerifyRows = 256;
namespace comm {
constexpr int kMaxWorld = 4;
struct DirectComm { void gpu_barrier(int) {} };
}
@prefill_env@
struct ThinkLoopGuard {
    static constexpr int kThinkEnd = 200;
    void begin(const int32_t*, size_t, bool) {}
};
namespace dspark {
struct SkeletonSam { void reset() {} void release() {} void feed(const int32_t*, int) {} };
struct AdaptiveDepthController { void reset(int, bool) {} };
struct YTreeForkOut { static constexpr int kMaxForks = 3; };
}
namespace attn {
@attn_types@
struct KvPool {
    int total_pages_ = 0, total_free_pages_ = 0, max_local_page_used_ = 0, max_pages_per_src_ = 0;
    PeerKvPtrs peer_ptrs_{};
    __nv_bfloat16* d_page_cent_ = nullptr;
    float* d_page_rad_ = nullptr;
    int32_t* d_page_tables_ = nullptr;
    uint16_t* h_ring_pin_ = nullptr;
    vector<SlotKvState> slots_;
    vector<int32_t> free_pages_by_owner_[comm::kMaxWorld];
    vector<uint32_t> page_refcnt_;
    void start(int slots, int tokens) {   // page count as in KvPool::init
        total_pages_ = total_free_pages_ = (tokens * 5 / 2 + kPageEntries - 1) / kPageEntries + slots * 4;
        slots_.assign(slots, {});
        page_refcnt_.assign(total_pages_, 0u);
        for (int i = total_pages_; i-- > 0;) free_pages_by_owner_[0].push_back(i);
    }
    int total_pages() const { return total_pages_; }
    SlotKvState& slot(int s) { return slots_[s]; }
    const SlotKvState& slot(int s) const { return slots_[s]; }
    void sync_page_table(int, int) {}
    void capture_checkpoint(int s, KvCheckpoint& ck, int) {
        ck.seq_len = slots_[s].seq_len;
        copy_n(slots_[s].comp_len, 4, ck.comp_len);
        ck.win_ring_host.resize(1);
    }
    void spill_detached_to_host(vector<int32_t>*, HostSpilledPages&, int) {}
    bool can_restore_from_host(const HostSpilledPages&, const KvCheckpoint&) const { return false; }
    bool restore_from_host(int, const HostSpilledPages&, const KvCheckpoint&, int, comm::DirectComm*) { return false; }
    @pool@
};
}
using janght_rc_t = int;
constexpr int JANGHT_OK = 0, JANGHT_ERR_BAD_ARG = -1, JANGHT_ERR_BUSY = -3, JANGHT_ERR_INTERNAL = -7;
struct janght_token_event_t { uint64_t request_id; int32_t token; uint8_t finished, stop_reason; };
struct EngineReqParams { uint64_t request_id = 0; };
struct EngineSubmitOpts { uint64_t cache_salt_hash = 0; uint8_t ignore_eos = 0, bypass_cache = 0; uint32_t cache_breakpoint = 0; };
struct EngineSamplingExt { float min_p = 0, repetition_penalty = 1, presence_penalty = 0, frequency_penalty = 0; };

struct Engine {
    @types@
    vector<Slot> slots_;
    vector<ParkedPrefixEntry> parked_pool_;
    uint64_t tick_counter_ = 0, pool_id_counter_ = 0;
    size_t ram_prefix_used_bytes_ = 0, ram_prefix_budget_bytes_ = 0;
    int stream_ = 0, max_prefill_chunk_ = 4096, answers_since_read_ = 0;
    int32_t* d_tokens_ = nullptr;
    bool initialized_ = true, loop_guard_enabled_ = false;
    atomic<uint64_t> saved_points_{0}, prefix_cache_hits_{0}, prefix_cache_misses_{0};
    comm::DirectComm comm_;
    struct { bool enable_prefix_reuse = true, enable_sam_draft = false; uint32_t max_ctx_len = 8192; } cfg_;
    struct { bool is_uma = true; int world_size = 1, rank = 0; } weights_;
    struct {
        void reset_slot(int) {}
        void restore_slot_host(int, const vector<uint16_t>&, int, int, int) {}
        bool hfd_active() { return false; }
        void reset_hfd_slot(int, int) {}
        void prime_hfd_prompt(int, int32_t*, int, int) {}
    } dspark_;
    attn::KvPool kv_pool_;
    @methods@

    Engine(int slots, int tokens) : slots_(slots) { kv_pool_.start(slots, tokens); }
    // What a forward pass does with the pool: get the pages (the engine calls die() on false), then commit the rows.
    bool pass(int s, int rows) {
        const int end = kv_pool_.slot(s).seq_len + rows;
        if (!ensure_kv_capacity(s, end)) return false;
        auto& st = kv_pool_.slot(s);
        st.seq_len = end;
        for (int k = 0; k < 4; ++k) st.comp_len[k] = end / kKvCompressRatios[k];
        return true;
    }
    int submit(uint64_t id, const vector<int32_t>& p) {
        uint32_t cached = 0;
        return submit_impl({id}, p.data(), p.size(), {}, {}, {}, &cached);
    }
    int slot_of(uint64_t id) {
        for (size_t i = 0; i < slots_.size(); ++i)
            if (slots_[i].request_id == id && slots_[i].state != SlotState::Free && slots_[i].state != SlotState::Parked) return int(i);
        return -1;
    }
    bool read(uint64_t id) {
        const int s = slot_of(id);
        auto& sl = slots_[s];
        while (sl.prefill_done < sl.prompt_len) {
            const int n = min(1024, sl.prompt_len - sl.prefill_done);
            if (!pass(s, n)) return false;
            sl.prefill_done += n;
        }
        maybe_capture_checkpoint(s, true);
        sl.state = SlotState::Decode;
        sl.generated = 1;
        sl.tokens.push_back(11);
        return true;
    }
};

int errors = 0;
void check(bool ok, const char* what) { printf("%s %s\n", ok ? "ok  " : "FAIL", what); errors += !ok; }

int main() {
    auto prompt = [](int n, int word) { return vector<int32_t>(n, word); };
    {   // An 8K pool and four slots: two 5K prompts do not fit together.
        Engine e(4, 8192);
        check(e.submit(1, prompt(5000, 21)) == JANGHT_OK && e.read(1), "first long prompt is read");
        const int rc = e.submit(2, prompt(5000, 22));
        check(rc == JANGHT_ERR_BUSY || e.read(2), "a second one is refused instead of emptying the pool");
        check(rc != JANGHT_ERR_BUSY || e.slot_of(2) < 0, "the refused request leaves no slot behind");
        check(e.submit(3, prompt(500, 23)) == JANGHT_OK && e.read(3), "a short one still runs beside it");
    }
    {   // The same prompt for four users is held once.
        Engine e(4, 8192);
        bool ok = true;
        for (int id = 1; id <= 4; ++id) {
            auto p = prompt(5000, 21);
            p.push_back(100 + id);
            if (id == 1) { ok = e.submit(1, prompt(5000, 21)) == JANGHT_OK && e.read(1); continue; }
            ok = ok && e.submit(id, p) == JANGHT_OK && e.read(id);
        }
        check(ok, "four users share one 5K prefix");
    }
    {   // Finished chats never cause a refusal.
        Engine e(4, 8192);
        bool ok = true;
        for (int id = 1; id <= 6; ++id) {
            ok = ok && e.submit(id, prompt(6000, 20 + id)) == JANGHT_OK && e.read(id);
            e.park_or_free_slot(e.slot_of(id), true);
        }
        check(ok, "a new prompt evicts finished chats");
    }
    {   // A refused next turn keeps the saved chat AND its exact original metadata (tokens, prompt_len, short_read, cut).
        Engine e(4, 8192);
        e.submit(1, prompt(3000, 21));
        e.read(1);
        const int s1 = e.slot_of(1);
        e.park_or_free_slot(s1, true);
        const size_t orig_tok_len = e.slots_[s1].tokens.size();
        const int orig_prompt_len = e.slots_[s1].prompt_len;
        const bool orig_short_read = e.slots_[s1].short_read;
        e.submit(2, prompt(4000, 22));
        e.read(2);
        const int rc = e.submit(3, prompt(7000, 21));
        check(rc == JANGHT_ERR_BUSY || e.read(3), "a next turn that is too long is refused");
        check(rc == JANGHT_ERR_BUSY && e.slots_[s1].state == Engine::SlotState::Parked &&
              e.slots_[s1].tokens.size() == orig_tok_len &&
              e.slots_[s1].prompt_len == orig_prompt_len &&
              e.slots_[s1].short_read == orig_short_read,
              "refused adopt restores parked slot metadata verbatim");
        auto again = prompt(3000, 21);
        again.push_back(31);
        uint32_t cached = 0;
        check(rc == JANGHT_ERR_BUSY && e.submit_impl({4}, again.data(), again.size(), {}, {}, {}, &cached) == JANGHT_OK &&
              cached == 3000, "and its saved chat is still there");
    }
    {   // Replies grow into each other.
        Engine e(4, 8192);
        e.submit(1, prompt(3500, 21)); e.read(1);
        e.submit(2, prompt(3500, 22)); e.read(2);
        bool alive = true;
        int stopped = 0;
        for (int step = 0; step < 4000 && alive; ++step) {
            int ids[4], n = 0;
            janght_token_event_t out[4]{};
            for (uint64_t id : {1, 2}) {
                const int s = e.slot_of(id);
                if (s < 0) continue;
                alive = alive && e.pass(s, 1);
                e.slots_[s].tokens.push_back(12);
                ++e.slots_[s].generated;
                out[n].request_id = id;
                ids[n++] = s;
            }
            @stop@
            for (int i = 0; i < n; ++i) if (out[i].finished) stopped = stopped * 10 + int(out[i].request_id) * (out[i].stop_reason == 2);
        }
        check(alive, "two growing replies do not empty the pool");
        check(stopped == 2 && e.slot_of(1) >= 0, "the newer reply ends with the length reason, the older goes on");
    }
    {   // A long prompt arrives while replies are being written. Replies take turns with the reading (DS41J_ANSWER_TURNS), but none
        // may be cut before the prompt is read, however full the pool is. `rows` is what one step writes: 1 word, 33 with drafts, or a
        // copy of 80 words with two replies on two Sparks. `replays` are the same prompts sent again, waiting behind the long one:
        // they share the last pages, so the replies need copies of their own.
        int cut = 0, runs = 0, tight = 0, roomy = 0, roomy_pieces = 0;
        for (int slots : {2, 4, 5, 8}) for (int writers = 1; writers < slots && writers < 4; ++writers)
        for (int rows : {1, 33, 80}) for (int replays : {0, writers}) for (int size = 9000; size <= 16384; size += 31) {
            if ((rows == 80 && writers != 2) || writers + 1 + replays > slots) continue;
            Engine e(slots, 16384 - size % 5 * 26);   // 26 tokens are one page: every amount of room left over
            e.weights_.world_size = rows == 80 ? 2 : 1;
            e.cfg_.max_ctx_len = 32768;
            const int len = rows == 80 ? 121 : 91;   // 121 + 80 crosses two pages of the uncompressed source
            for (int w = 1; w <= writers; ++w) {
                e.submit(w, prompt(len, 30 + w)); e.read(w);
                e.slots_[e.slot_of(w)].checkpoints.back().final_norm_h_host.assign(1, 0);   // as the engine keeps it, for exact replays
            }
            e.answer_next();
            if (e.submit(9, prompt(size, 21)) != JANGHT_OK) continue;
            for (int w = 1; w <= replays; ++w) e.submit(10 + w, prompt(len, 30 + w));
            ++runs;
            const int s = e.slot_of(9);
            int turns = 0, pieces = 0;
            while (e.slots_[s].prefill_done < size) {
                if (e.answer_next()) {
                    int ids[8], n = 0;
                    janght_token_event_t out[8]{};
                    for (int w = 1; w <= writers; ++w) {
                        const int i = e.slot_of(w);
                        if (i < 0) continue;
                        if (!e.pass(i, rows)) { check(false, "a turn finds its pages"); return 1; }
                        out[n].request_id = w;
                        ids[n++] = i;
                    }
                    @stop@
                    for (int i = 0; i < n; ++i) cut += out[i].finished;
                    ++turns;
                } else {
                    const int n = min(1024, size - e.slots_[s].prefill_done);
                    if (!e.pass(s, n)) { check(false, "the prompt finds its pages"); return 1; }
                    e.slots_[s].prefill_done += n;
                    ++pieces;
                }
            }
            tight += turns < pieces - 1;
            if (size < 10000) { roomy += turns; roomy_pieces += pieces - 1; }
        }
        printf("     %d runs, %d short of room for every turn, %d replies cut\n", runs, tight, cut);
        check(cut == 0, "no reply is cut while a prompt is read");
        check(runs > 500 && tight > 0, "and the pool was tight in some runs");
        check(roomy >= roomy_pieces, "with room to spare, replies get a step after every piece");
    }
    return errors != 0;
}
"""
types = section(attn_h, "inline constexpr int kPageEntries", "class KvPool {")
types = types.replace("kPageEntries * kKvEntryBytes", "1").replace("kPageEntries * kIndexKeyBytes", "1")
types = types.replace("static_cast<size_t>(kIndexHeadDim) * sizeof(__half)", "1")
types = re.sub(r"struct ScoreIdx \{.*?\};", "", types, flags=re.S)
types = re.sub(r"struct BatchRowMeta \{.*?\};", "", types, flags=re.S)
# The engine calls stop_if_pool_full at the end of each step: after a prompt, and in both decode paths.
calls = len(re.findall(r"^\s+stop_if_pool_full\(.*, out_tokens, n_out\);", engine, re.M))
stop = "e.stop_if_pool_full(ids, n, out, n);" if "Engine::stop_if_pool_full(" in engine else ""
code = (code.replace("@prefill_env@", section(engine, "static int& short_prompt_most()", "static int prefill_align()"))
        .replace("@attn_types@", types)
        .replace("@pool@", pool)
        .replace("@types@", section(header, "enum class SlotState", "// Control plane opcodes"))
        .replace("@methods@", methods)
        .replace("@stop@", stop))
with tempfile.TemporaryDirectory() as temp:
    exe = Path(temp) / "pool"
    subprocess.run(["c++", "-std=c++17", "-g", "-fsanitize=address,undefined", "-x", "c++", "-", "-o", exe],
                   input=code, text=True, check=True, timeout=120)
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS41J_")}
    failed = subprocess.run([exe], env=env, timeout=60).returncode != 0
if calls != 3:
    print("FAIL the step must check the pool after a prompt and in both decode paths, found", calls)
    failed = True
sys.exit(failed)
