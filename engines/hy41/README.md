# Hy4.1-flash Native Blackwell CUDA Engine (`engines/hy41`)

Clean-room native Blackwell CUDA inference runtime for **Hy4.1-flash NVFP4** on **2× and 4× NVIDIA DGX Spark (`GB10`, `sm_121a`)** and **RTX PRO 6000 Blackwell (`sm_120a`)**.

> **Model Credit:** Based on [`lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4`](https://huggingface.co/lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4) (based on `tencent/Hy4.1-flash`).

## Highlights

- **100% Clean-Room Dual-Arch Blackwell Binaries (`sm_120a;sm_121a`):** Zero compiler warnings, zero register spills across both `sm_120a` and `sm_121a`, prebuilt stripped binaries in [`bin/dgx-spark/`](bin/dgx-spark/).
- **Full Hy4.1-flash Architecture (Strictly Non-Lossy):**
  - 42 layers with 4-stream **Super-iHC** (1-kernel fused BF16 cross-sublayer post-expand + pre-reduce + RMSNorm for `M≤16` and 1-CTA 384-thread fused prefill)
  - Hybrid **Gated MLA Attention** (12 Sparse **DSA** layers with 4:1 FP32 Gated **Compressed Indexer** + 30 **SWA-512** layers, learnable attention sinks)
  - Dense Layer 0 + 41 **NVFP4 LatentMoE** layers (`512` routed experts, `top-16`, `1536` latent bottleneck, clamped SwiGLU + shared expert)
  - **Auto RAM-Resident + SSD `io_uring` Engram** conditional memory (`4 × 29.5 GiB` tables at layers `[1, 11, 21, 31]` sharded `1 table/Spark` on `TP=4` -> **100% RAM-resident, 0 SSD reads, monolithic 1-Graph decode**; `2 tables/Spark` on `TP=2` -> 1 RAM-resident + 1 `O_DIRECT` `io_uring` SSD with 512 MiB LRU) + K-sharded Engram projections
  - **Inline Zero-KV DFly2.1 + SAM Speculative Drafter** (5 dense MLA layers in DP4A `INT4-g32` sharing target DSA KV & sparse indices, `fuse012` MTP fusion, split/TP-sharded rank-128 `logit_correction`, 1-shot Distributed CUDA Graph of the DFly2.1 trunk, `{4,7}` adaptive draft hysteresis + `min_match=10` Suffix Automaton with **0-ULP greedy exact parity**)
- **Blackwell Kernel & Distributed Optimizations (Wave 6):**
  - **Block-32 MXFP8 Runtime Weight Shadows + 0-ULP Certified INT8-g32 Target LM Head**: `cuBLASLt` MXFP8 Tensor Core prefill + 2-rows/warp bandwidth-bound MXFP8 GEMV decode + exact BF16 certified verification on top candidates (`0-ULP` argmax identical to BF16)
  - **Monolithic 1-Graph (`TP=4`) / 5-Subgraph (`TP=2`) Distributed CUDA Graphs** for `M=1` AR and `M=2..8` DFly2.1 verify, with 0%-idle 1-pass `M=1` NVFP4 MoE (`384`/`768`) and 0%-idle sub-warp verify MoE Down
  - **DP-Prefill + Unabsorbed BF16 SWA + 2-CTA/SM 32-Head FP8 FlashMLA + Persistent-W NVFP4 MoE**:
    - Sequence-parallel DP-Prefill (`0` attention AllReduces, SWA boundary shift, `976 B/tok` NVFP4 MoE AllGather, MXFP8 ReduceScatter) overlapped on a high-priority `comm_stream_` with `q_b`, `o_proj`, and shared-expert GEMMs
    - Lossless **Unabsorbed BF16 TC SWA** (`BM=32, BN=16`, query-major L2-resident grid, `ldmatrix.x4/.x2/.x2.trans`, `exp2f`, `2 CTAs/SM`)
    - Zero-spill **`2 CTAs/SM` 32-Head Sparse DSA FP8 `m16n8k32` FlashMLA** (`47.2 KiB` SMEM via 2-half `kOffSc` VT pipeline, deterministic `-1` tile compaction)
    - **Persistent-SMEM Weight NVFP4 TC MoE Down** (`k_moe_tc_down_persist<3/6>`, 4-`n_tile` L2 swizzle, Blackwell `red.relaxed.gpu.global.add.v4.f32`)
  - **Direct ConnectX-7 RoCEv2 Transport**: Switchless 2-hop 4×200GbE (`800 Gbps`/node) on `TP=4` and dual-rail 400GbE on `TP=2`, with lock-free trailer-poll active-spin proxy
- **Zero-Dependency HTTP/1.1 + SSE Server (`hy41_serve`):** OpenAI `/v1/chat/completions` (streaming & non-streaming, `reasoning_effort`: `no_think` / `low` / `medium` / `high` with `reasoning_content`), `/v1/completions`, Anthropic `/v1/messages` (streaming & non-streaming), `/health`, `/v1/models`, and automatic multi-turn prefix-cache reuse.

---

## Verified DGX Spark (`GB10`, `sm_121a`) Performance

Measured on **NVIDIA DGX Spark (`GB10`, 48 SMs, 24 MiB L2, 121.69 GiB LPDDR5X UMA, 244.93 GB/s STREAM)** with full Engram active, strictly non-lossy Block-32 MXFP8 + 0-ULP Certified INT8-g32 LM Head, and dual-arch `sm_120a;sm_121a` release binaries (`hy41_bench --all --max-tokens 128`, default `K=7, conf=0.55`):

| Metric | **4× DGX Spark (`TP=4`)** | **2× DGX Spark (`TP=2`)** |
|---|---:|---:|
| **Weight Pack + Shadows / Rank** | `24.87` + `8.90 GiB` (`3.61 s` load) | `47.41` + `10.47 GiB` (`6.39 s` load) |
| **Free UMA Memory / Rank (64K MaxCtx)** | `45.09 / 121.69 GiB` *(incl. 29.5 GiB RAM Engram)* | `19.79 / 121.69 GiB` *(incl. 29.5 GiB RAM Engram)* |
| **Engram Ownership (`L1, L11, L21, L31`)** | `[0, 1, 2, 3]` (**100% RAM**, 0 SSD reads, **1-Graph**) | `[0, 1, 0, 1]` (1 RAM + 1 SSD `io_uring`, 5-Sub) |
| **Pure Single-Stream AR (`M=1`)** | **`57.08 – 58.19 tok/s`** | **`36.86 – 37.46 tok/s`** |
| **DFly2.1 Speculative Prose** *(0-ULP Exact)* | **`83.79 tok/s`** (`accept=2.21`) | **`53.78 tok/s`** (`accept=2.31`) |
| **DFly2.1 Speculative Code** *(0-ULP Exact)* | **`101.14 tok/s`** (`accept=3.05`) | **`63.01 tok/s`** (`accept=3.05`) |
| **DFly2.1 + SAM Struct / Edit** *(0-ULP Exact)* | **`162.09 tok/s`** (`accept=6.68`) | **`88.45 tok/s`** (`accept=6.35`) |
| **0-ULP Greedy Parity (Prose / Code / Struct)** | **EXACT PASS (`diff=-1`)** | **EXACT PASS (`diff=-1`)** |
| **Cold Raw Prefill — `4K`** | **`7,825.3 tok/s`** (`TTFT 0.52 s`) | **`4,319.6 tok/s`** (`TTFT 0.95 s`) |
| **Cold Raw Prefill — `8K`** | **`8,311.6 tok/s`** (`TTFT 0.99 s`) | **`4,572.2 tok/s`** (`TTFT 1.79 s`) |
| **Cold Raw Prefill — `16K`** | **`8,293.1 tok/s`** (`TTFT 1.98 s`) | **`4,558.5 tok/s`** (`TTFT 3.59 s`) |
| **Cold Raw Prefill — `32K`** | **`8,136.3 tok/s`** (`TTFT 4.03 s`) | **`4,495.8 tok/s`** (`TTFT 7.29 s`) |
| **Exact Prefix-Cache Replay TTFT (`4K / 8K / 16K / 32K`)** | **`0.037 / 0.037 / 0.037 / 0.043 s`** | **`0.056 / 0.056 / 0.058 / 0.065 s`** |
| **32K NIAH Recall (`QUANTUM-FALCON-94721`)** | **PASS** · Prefill **`8,409.8 tok/s`** (`3.76 s`) · Decode **`107.79 tok/s`** | **PASS** · Prefill **`4,607.2 tok/s`** (`6.86 s`) · Decode **`46.53 tok/s`** |
| **Active-Load GPU SM Clock / Temp / Power** | `2,463–2,496 MHz` · `61–63 °C` · `66–73 W` (`96%`) | `2,450–2,457 MHz` · `69–71 °C` · `75–78 W` (`96%`) |
| **Live `hy41_serve` HTTP + SSE E2E** | **PASS** (`/health`, `/v1/models`, non-stream + multi-turn SSE) | **PASS** (`/health`, streaming SSE) |

---

## Quickstart (`hy41spark`)

Prebuilt `aarch64` dual-arch (`sm_120a;sm_121a`) binaries are bundled in `engines/hy41/bin/dgx-spark/`.

### 1. Pack Checkpoint & SSD Engram Tables (One-Time)

```bash
# Download checkpoint (~211 GiB)
huggingface-cli download lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4 --local-dir ~/models/Hy4.1-flash-UNCENSORED-NVFP4

# Pack for 4x DGX Spark (TP=4: 24.87 GiB/rank + 4x 29.5 GiB Engram tables)
./engines/hy41/scripts/hy41spark pack \
  --model ~/models/Hy4.1-flash-UNCENSORED-NVFP4 \
  --out ~/models/hy41_tp4 \
  --engram-dir ~/models/hy41_engram \
  --tp 4

# Pack for 2x DGX Spark (TP=2: 47.41 GiB/rank, reuses existing Engram tables with --skip-engram)
./engines/hy41/scripts/hy41spark pack \
  --model ~/models/Hy4.1-flash-UNCENSORED-NVFP4 \
  --out ~/models/hy41_tp2 \
  --tp 2 --skip-engram
```

Distribute `rank{r}.hy41` to each Spark (plus `tokenizer.json` on Rank 0), and place 1 Engram table per Spark for `TP=4` (`rk1: L1`, `rk2: L11`, `rk3: L21`, `rk4: L31`) or 2 tables per Spark for `TP=2` (`rk1: L1,L21`, `rk2: L11,L31`) — ownership is automatically negotiated across all ranks at startup.

#### Smaller experts (JANGHT)

`hy41_pack --experts <dir>` replaces the NVFP4 experts of every layer found in `<dir>` with JANGHT ones; the other
layers keep NVFP4, so a single converted layer can be tried first. Without `--experts`, JANGHT tensors inside the
model directory are used. Rates can differ per layer and per projection (gate and up must match). Tensor names and
shapes: `include/hy41_janght.h`. Trunk stays BF16. Pack sizes per rank, all 41 MoE layers at one rate:

| Experts | 1x | 2x | 4x |
|---|---:|---:|---:|
| NVFP4 | 92.48 GiB | 47.41 GiB | 24.87 GiB |
| JANGT 3 bit | 67.61 GiB | 35.16 GiB | 18.93 GiB |
| JANGT 2.5 bit | 58.97 GiB | 30.83 GiB | 16.76 GiB |
| JANGT 2 bit | 50.32 GiB | 26.51 GiB | 14.60 GiB |

Decode is exact. Prefill above 64 rows rounds activations and decoded weights to 4-bit floats for speed;
`HY41_PREFILL_JANGHT_EXACT=1` turns that off to measure what it costs.

```bash
python3 tests/test_janght_pack.py build/hy41_pack   # pack writer, CPU only, ~10 s
./build/test_janght_moe                             # kernels against a CPU oracle + timing, one GPU, no model
```

How much a smaller pack changes the model's word choices, on the same text:

```bash
./build/hy41_logprobs --pack /path/nvfp4 --tp 2 --peers <ip> --text a.txt --text b.txt --out ref.hylp
./build/hy41_logprobs --pack /path/3bit --ref ref.hylp   # loss change, KL, how often the top word is the same
```

### 2. Start OpenAI + Anthropic HTTP/SSE Server

```bash
# 4x DGX Spark (TP=4)
./engines/hy41/scripts/hy41spark start \
  --tp 4 \
  --pack ~/models/hy41_tp4 \
  --engram-dir ~/models/hy41_engram_tp4 \
  --hosts rk1,rk2,rk3,rk4 \
  --peers 10.10.100.1,10.10.100.2,10.10.100.3,10.10.100.4 \
  --port 8000

# 2x DGX Spark (TP=2)
./engines/hy41/scripts/hy41spark start \
  --tp 2 \
  --pack ~/models/hy41_tp2 \
  --engram-dir ~/models/hy41_engram_tp2 \
  --hosts rk1,rk2 \
  --peers 10.10.100.1,10.10.100.2 \
  --port 8000
```

### 3. Benchmark & Stop

```bash
# Full verification suite (AR, DFly2.1, 0-ULP parity, 4K-32K Cold Prefill & Replay, 32K NIAH)
./engines/hy41/scripts/hy41spark bench \
  --tp 4 --pack ~/models/hy41_tp4 --engram-dir ~/models/hy41_engram_tp4 --all

# Stop all ranks cleanly
./engines/hy41/scripts/hy41spark stop --tp 4
```

### 4. Build From Source (Optional)

```bash
cd engines/hy41
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHY41_CUDA_ARCH="120a;121a"
cmake --build build -j
```

---

## API Examples

```bash
# OpenAI Chat Completions (SSE streaming + high reasoning effort)
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash",
    "messages": [{"role": "user", "content": "Explain Josephson junctions concisely."}],
    "reasoning_effort": "high",
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'

# Anthropic Messages API
curl http://127.0.0.1:8000/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Hy4.1-flash",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Write a C++17 SPSC ring buffer."}]
  }'
```
