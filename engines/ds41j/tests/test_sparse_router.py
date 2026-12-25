"""Run all four CUDA selectors as CPU threads with emulated warp shuffles."""
from pathlib import Path
import subprocess
import tempfile

cu = (Path(__file__).resolve().parents[1] / "src/kernels/ds41j_janght_moe.cu").read_text()
start = cu.index("__device__ __forceinline__ float sqrt_softplus")
score = cu[start:cu.index("// High-occupancy", start)]
selectors = cu[cu.index("// DS41J_GREETING_GUARD: bias_first"):cu.index("// Per-device thread-safe router scratch")]
# The Spark kernel picks its winners inline after the matrix product, so lift that block out.
spark = (Path(__file__).resolve().parents[1] / "src/kernels/ds41j_spark_i4.cu").read_text()
start = spark.index("__device__ __forceinline__ int32_t spark_ld_cg_i32")
spark_score = spark[start:spark.index("// Wave-10C / D3 / 3D", start)]
spark_score = spark_score.replace('asm volatile("ld.global.cg.s32 %0, [%1];\\n" : "=r"(v) : "l"(p));', "v = *p;")
assert "asm" not in spark_score
start = spark.index("        __shared__ float   s_wv[2][2];")
end = spark.index("            if (m + 1 < M) __syncthreads();", start)
spark_pick = """
void spark_selector(const float* x, const float* bias, int* out_ids, float* out_wts, int E, int topk) {
    const int M = 1, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float routed_scale = 1.f, one = 1.f;
    const float *gate_s_i8 = x, *x_s_i8 = &one, *bias_vl = nullptr;
    const unsigned char* row_image_mask = nullptr;
    static int32_t out_part_i32[4 * 384];
    for (int j = tid; j < 4 * E; j += 64) out_part_i32[j] = j < E;
    __syncthreads();
""" + spark[start:end] + "}}\n"
host = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <pthread.h>
#include <thread>
#include <cstddef>
#include <vector>
using std::isfinite;
struct Index { int x; } blockIdx{0};
thread_local Index threadIdx;
pthread_barrier_t sync_point;
#define __syncthreads() (void)pthread_barrier_wait(&sync_point)
#define __global__
#define __shared__ static
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(x,y)
#define __ldg(p) (*(p))
#define CUDART_INF_F INFINITY
// All active warps execute the same number of shuffles for one row.
template<class T> T __shfl_xor_sync(unsigned, T v, int k){
    static T scratch[256];
    scratch[threadIdx.x]=v;
    __syncthreads();
    T other=scratch[threadIdx.x^k];
    __syncthreads();
    return other;
}
"""
test = r"""
int main() {
    int bad=0, count=0;
    for (int E : {128,384}) for (int threads : {32,64,128,256}) {
        const int K=E==128 ? 3 : 6;
        // Include every shortage, bad raw logits, exactly K, and a dense tie.
        for(int n=-1; n<=K+1; ++n) {
            std::vector<float> x(E,1.f), bias(E, -INFINITY);
            if(n==-1) {
                std::fill(x.begin(),x.end(),NAN);
                std::fill(bias.begin(),bias.end(),0.f);
            } else if(n>K) std::fill(bias.begin(),bias.end(),0.f);
            else for(int j=0;j<n;j++) bias[E-1-j]=float(j);
            int ids[6]={}; float weights[6]={};
            pthread_barrier_init(&sync_point,nullptr,threads);
            std::vector<std::thread> ts;
            for(int i=0;i<threads;i++) ts.emplace_back([&,i]{
                threadIdx.x=i;
                #define INPUT x.data(),bias.data(),nullptr,nullptr,ids,weights,1,E,K,1.f
                if(threads==32) k_moe_router_topk_from_logits(INPUT);
                if(threads==64) spark_selector(x.data(),bias.data(),ids,weights,E,K);
                if(threads==128) k_moe_router_topk_fast(INPUT);
                if(threads==256) k_moe_router_topk_coop(INPUT);
            });
            for(auto& t:ts)t.join();
            pthread_barrier_destroy(&sync_point);
            float scale=0;
            for(int j=0;j<K;j++)scale+=sqrt_softplus(1.f);
            bool ok=true;
            for(int j=0;j<K;j++){
                ok &= ids[j]>=0 && ids[j]<E && (!j || ids[j]>ids[j-1]);
                if(n<K) ok &= weights[j]==0.f;
                else {
                    ok &= ids[j]==(n==K?E-K:0)+j;
                    ok &= std::bit_cast<unsigned>(weights[j])==
                          std::bit_cast<unsigned>(sqrt_softplus(1.f)*(1.f/scale));
                }
            }
            count++;
            if(!ok) {bad++;printf("bad E=%d threads=%d eligible=%d first=%d last=%d\n",E,threads,n,ids[0],ids[K-1]);}
        }
    }
    // Greeting guard: the row at position 0 keeps the untouched bias, every other row gets the closed one.
    for (int threads : {32,128,256}) for (int pos : {-1,0,7}) for (bool on : {true,false}) {
        const int E=384, K=6;
        std::vector<float> x(E,1.f), closed(E,0.f), open(E,0.f);
        for(int j=0;j<K;j++) open[100+j]=closed[100+j]=5.f;
        open[355]=9.f; closed[355]=-10000.f;
        int ids[6]={}; float weights[6]={}; const int32_t at=pos;
        pthread_barrier_init(&sync_point,nullptr,threads);
        std::vector<std::thread> ts;
        for(int i=0;i<threads;i++) ts.emplace_back([&,i]{
            threadIdx.x=i;
            const float* first = on ? open.data() : nullptr;
            const int32_t* row_pos = pos<0 ? nullptr : &at;
            #define ROW x.data(),closed.data(),nullptr,nullptr,ids,weights,1,E,K,1.f
            if(threads==32) k_moe_router_topk_from_logits(ROW,first,row_pos);
            if(threads==128) k_moe_router_topk_fast(ROW,1,nullptr,nullptr,first,row_pos);
            if(threads==256) k_moe_router_topk_coop(ROW,first,row_pos);
        });
        for(auto& t:ts)t.join();
        pthread_barrier_destroy(&sync_point);
        const bool want = on && pos<=0;
        const bool got = std::find(ids,ids+K,355)!=ids+K;
        count++;
        if(got!=want) {bad++;printf("bad guard threads=%d pos=%d on=%d\n",threads,pos,on);}
    }
    printf("%d/%d router cases failed\n",bad,count);
    return bad!=0;
}
"""
with tempfile.TemporaryDirectory() as d:
    exe = Path(d) / "selectors"
    subprocess.run(["g++", "-std=c++20", "-O2", "-pthread", "-x", "c++", "-", "-o", exe],
                   input=host + score + selectors + spark_score + spark_pick + test, text=True, check=True, timeout=25)
    subprocess.run([exe], check=True, timeout=90)
