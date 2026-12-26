"""Run the engine's checkpoint, park and detach code on CPU with tagged snapshots."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
source = (root / "src/model/ds41j_engine.cu").read_text()
header = (root / "include/ds41j_engine.h").read_text()


def section(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


def method(name):
    start = source.rindex("\n", 0, source.index("Engine::" + name + "("))
    return source[start:source.index("\n}", start) + 2].replace("Engine::", "")


code = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>
using namespace std;
using __nv_bfloat16 = int;
void cudaFree(int*) { abort(); }
struct EngineReqParams { int max_tokens = 1; };
struct EngineSamplingExt { float min_p, repetition_penalty, presence_penalty, frequency_penalty; };
struct ThinkLoopGuard {};
namespace dspark { struct SkeletonSam { void release() {} }; struct AdaptiveDepthController {}; }
namespace attn {
    struct KvCheckpoint {
        int seq_len, read_by, tag;
        bool cut = false;
        vector<uint16_t> final_norm_h_host;
        int dspark_win_host, dspark_win_last_pos, dspark_win_valid;
    };
    struct HostSpilledPages { void clear() {} };
}
using janght_rc_t = int;
constexpr int cudaMemcpyDeviceToHost=0, kHiddenSize=1;
int cudaMemcpyAsync(void*, const void*, size_t, int, int) { return 0; }
int cudaStreamSynchronize(int) { return 0; }
#define CUDA_CHECK(x) (void)(x)
constexpr int JANGHT_OK=0, JANGHT_ERR_MISSING=-4, kEosTokenId=99;

struct Engine {
    @types@
    vector<Slot> slots_{2};
    vector<ParkedPrefixEntry> parked_pool_;
    uint64_t tick_counter_=0, pool_id_counter_=0, ram_prefix_used_bytes_=0;
    bool next_l1_hint_ready_=false;
    int next_l1_hint_slot_=-1;
    bool next_l1_prefetched_=false;
    int next_l1_slot_=-1, stream_=0;
    struct { void wait_prefetch(int) { abort(); } } engram_;
    struct { bool enable_prefix_reuse=true; } cfg_;
    struct { bool is_uma=true; } weights_;
    struct {
        void reset_slot(int) {}
        void capture_slot_host(int, int, int, int, int) {}
    } dspark_;
    uint16_t* d_x_norm_=nullptr;
    struct {
        struct Row { int seq_len=0; } rows[2];
        int captures=0;
        Row& slot(int s) { return rows[s]; }
        void capture_checkpoint(int s, attn::KvCheckpoint& ck, int) {
            ck.seq_len=slot(s).seq_len;
            ck.tag=++captures;
        }
        void free_slot(int s, int) { slot(s)={}; }
        void detach_pages(int s, vector<int32_t>*, int*, int& len) {
            len=slot(s).seq_len;
            free_slot(s,0);
        }
        void release_detached_pages(vector<int32_t>*) {}
    } kv_pool_;
    // Isolate capture from eviction and allow saving generated rows.
    void trim_checkpoints() {}
    static bool exact_turns() { return false; }
    @methods@
    void push_out(uint64_t, int, bool, int, bool) {}
    void finish(int pf_slot, int length, int limit=1, int first_tok=51) {
        auto& sl=slots_[pf_slot];
        sl.state=SlotState::Prefill;
        sl.request_id=pf_slot+1;
        sl.params.max_tokens=limit;
        sl.tokens.assign(length,42);
        sl.prompt_len=kv_pool_.slot(pf_slot).seq_len=length;
        const bool want_taps=true;
        @save@
        @pending@
        @finish@
        }
    }
};

int main() {
    int errors=0;
    for (int mode : {0,1,2}) {
        Engine e;
        e.finish(0,1088,mode ? 8 : 1,mode==1 ? kEosTokenId : 51);
        if (mode==2) assert(e.cancel_impl(1)==JANGHT_OK);
        auto& sl=e.slots_[0];
        assert(sl.state==Engine::SlotState::Parked);
        if (sl.checkpoints.size()!=1 || e.kv_pool_.captures!=1 || sl.checkpoints[0].tag!=1) ++errors;
        const char* reason = mode==0 ? "limit" : mode==1 ? "eos" : "cancel";
        printf("%s, captures %d\n",reason,e.kv_pool_.captures);
    }
    for (bool pooled : {false,true}) {
        Engine e;
        e.finish(0,8192);
        if (pooled) assert(e.demote_parked_slot_to_pool(0));
        e.finish(1,8202);
        auto& points=e.slots_[1].checkpoints;
        assert(points.back().seq_len==8192);
        int before=e.kv_pool_.captures;
        assert(e.demote_parked_slot_to_pool(1));
        auto& saved=e.parked_pool_.back().checkpoints;
        printf("inherited from %s, captures on detach %d\n",pooled ? "pool" : "slot",e.kv_pool_.captures-before);
        if (before!=2 || e.kv_pool_.captures!=before || saved.size()!=2 ||
            saved[0].seq_len!=8202 || saved[0].tag!=2 ||
            saved[1].seq_len!=8192 || saved[1].tag!=1) ++errors;
    }
    for (int mode : {0,1,2}) {
        Engine e;
        auto& sl=e.slots_[0];
        sl.bypass_cache=(mode==2);
        e.finish(0,1088,8);
        if (mode==0) sl.checkpoints.clear(); // The tip must be rebuilt if absent.
        if (mode==1) { ++sl.generated; ++e.kv_pool_.slot(0).seq_len; }
        assert(e.cancel_impl(1)==JANGHT_OK);
        if (mode==2) assert(sl.checkpoints.empty() && !e.kv_pool_.captures);
        else assert(sl.checkpoints.back().seq_len==1088+mode && sl.checkpoints.back().tag==2);
    }
    return errors!=0;
}
"""
prefill = source[source.index("// Prefill complete!"):]
code = (code.replace("@types@", section(header, "enum class SlotState", "// Control plane opcodes"))
        .replace("@methods@", "\n".join(method(name) for name in (
            "free_pool_entry", "maybe_capture_checkpoint", "park_or_free_slot",
            "demote_parked_slot_to_pool", "cancel_impl")).replace(
            "demote_parked_slot_to_pool(int slot_idx, bool capture_tip)",
            "demote_parked_slot_to_pool(int slot_idx, bool capture_tip = true)"))
        .replace("@save@", section(prefill, "if (!sl.bypass_cache", "\n        }\n        }\n        if (is_final_chunk)"))
        .replace("@pending@", section(prefill, "sl.generated = 1;", "if (sl.samp_ext."))
        .replace("@finish@", section(prefill, "bool eos =", "// End-of-prefill")))
with tempfile.TemporaryDirectory() as temp:
    exe = Path(temp) / "endpoint"
    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-o", exe],
                   input=code, text=True, check=True, timeout=30)
    subprocess.run([exe], check=True, timeout=10)
