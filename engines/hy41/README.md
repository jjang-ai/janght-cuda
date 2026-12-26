# Hy4.1-flash Native Blackwell CUDA Engine (`engines/hy41`)

Clean-room native Blackwell CUDA inference runtime for **Hy4.1-flash NVFP4** on **1×, 2×, and 4× NVIDIA DGX Spark (`GB10`, `sm_121a`)** and **RTX PRO 6000 Blackwell (`sm_120a`)**.

> **Model Credit:** Based on [`lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4`](https://huggingface.co/lyber-ai/Hy4.1-flash-UNCENSORED-NVFP4) (based on `tencent/Hy4.1-flash`).

## Highlights

- **100% Clean-Room Dual-Arch Blackwell Binaries (`sm_120a;sm_121a`):** Zero compiler warnings, zero register spills, **0 odd-UR `LDGSTS`, and 0 local-memory (`STL`/`LDL`) ops across all 372 kernels** (`scripts/audit_blackwell_sass.py`), prebuilt stripped binaries in [`bin/dgx-spark/`](bin/dgx-spark/).
- **Full Hy4.1-flash Architecture (Strictly Non-Lossy):**
  - 42 layers with 4-stream **Super-iHC** (1-kernel fused BF16 cross-sublayer post-expand + pre-reduce + RMSNorm for `M≤16` and 1-CTA 384-thread fused prefill)
  - Hybrid **Gated MLA Attention** (12 Sparse **DSA** layers with 4:1 FP32 Gated **Compressed Indexer** + 30 **SWA-512** layers, learnable attention sinks)
  - Dense Layer 0 + 41 **NVFP4 LatentMoE** layers (`512` routed experts, `top-16`, `1536` latent bottleneck, clamped SwiGLU + shared expert)
  - **Auto RAM-Resident + SSD `io_uring` Engram** conditional memory (`4 × 29.5 GiB` tables at layers `[1, 11, 21, 31]` sharded `1 table/Spark` on `TP=4` -> **100% RAM-resident, 0 SSD reads, monolithic 1-Graph decode**; `2 tables/Spark` on `TP=2` -> 1 RAM-resident + 1 `O_DIRECT` `io_uring` SSD with `6.0 GiB` LRU; `4 tables` on `TP=1` -> `O_DIRECT` `io_uring` SSD with **`6.0 GiB` LRU**) + K-sharded Engram projections
  - **Inline Zero-KV DFly2.1 + SAM Speculative Drafter** (5 dense MLA layers in DP4A `INT4-g32` sharing target DSA KV & sparse indices, `fuse012` MTP fusion, split/TP-sharded rank-128 `logit_correction`, 1-shot Distributed CUDA Graph of the DFly2.1 trunk, `{4,7}` adaptive draft hysteresis + `TP=1` MoE-bandwidth-aware cumulative survival stopping & `K≤7` SAM + `min_match=10` Suffix Automaton with **0-ULP greedy exact parity**)
- **Blackwell Kernel & Distributed Optimizations (Waves 6–7):**
  - **Sub-90 GiB Single-Spark UMA Weight Reclamation (`TP=1`)**: Single-pass `7.0+ GB/s` `O_DIRECT` split loader drops `13.06 GiB` of shadowed BF16 weights right after MXFP8/INT4-g32 quantization -> **`86.88 GiB` total resident weights** and **`18.72 GiB` free UMA** on a single `121.69 GiB` DGX Spark (unlocking **`6.0 GiB` Engram LRU** and `64K` context!)
  - **Block-32 MXFP8 Runtime Weight Shadows + 0-ULP Certified INT8-g32 Target LM Head**: `cuBLASLt` MXFP8 Tensor Core prefill + upfront-loaded shared-`x` 2-rows/warp MXFP8 GEMV decode + dequant-once weight-reusing `M=2..16` MXFP8 GEMM (`8×` fewer FP8->F32 conversions, 0-ULP bit-identical to `M=1`) + exact BF16 certified verification on top candidates (`0-ULP` argmax identical to BF16)
  - **Monolithic 1-Graph (`TP=4`) / 5-Subgraph (`TP=1/2`) CUDA Graphs** for `M=1` AR and `M=2..8` DFly2.1 verify, with 100% exact-FP32 0%-idle 1-pass `M=1` NVFP4 MoE (`384`/`768`/`1536`) and weight-reusing 0%-idle sub-warp verify MoE Down (`SUB_LANES=8/16/32`)
  - **DP-Prefill + Unabsorbed BF16 SWA (`TP=1/2/4`) + 2-CTA/SM 32-Head FP8 FlashMLA + Persistent-W NVFP4 MoE**:
    - Sequence-parallel DP-Prefill on `TP=2/4` (`0` attention AllReduces, SWA boundary shift, `976 B/tok` NVFP4 MoE AllGather, MXFP8 ReduceScatter) overlapped on a high-priority `comm_stream_` with `q_b`, `o_proj`, and shared-expert GEMMs
    - Lossless **Unabsorbed BF16 TC SWA** on **`TP=1`, `TP=2`, AND `TP=4`** (`BM=32, BN=16`, query-major L2-resident grid, `ldmatrix.x4/.x2/.x2.trans`, `exp2f`, `2 CTAs/SM`)
    - Zero-spill **`2 CTAs/SM` 32-Head Sparse DSA FP8 `m16n8k32` FlashMLA** (`47.2 KiB` SMEM via 2-half `kOffSc` VT pipeline, deterministic `-1` tile compaction)
    - **Persistent-SMEM Weight NVFP4 TC MoE Down** (`k_moe_tc_down_persist<3/6>`, 4-`n_tile` L2 swizzle, Blackwell `red.relaxed.gpu.global.add.v4.f32`)
  - **Direct ConnectX-7 RoCEv2 Transport**: Switchless 2-hop 4×200GbE (`800 Gbps`/node) on `TP=4` and dual-rail 400GbE on `TP=2`, with lock-free trailer-poll active-spin proxy
- **Zero-Dependency Production Agent HTTP/1.1 + SSE Server (`hy41_serve`):**
  - OpenAI `/v1/chat/completions` (streaming & non-streaming, `reasoning_effort`: `no_think`/`low`/`medium`/`high` + `chat_template_kwargs.enable_thinking`), stateful **`/v1/responses`** (`POST`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`, `previous_response_id` history stitching, `instructions`, `store`, bounded LRU), `/v1/completions`, Anthropic `/v1/messages` (streaming & non-streaming, exact `stop_sequence`, `thinking: {type: "disabled"}`), `/health`, `/v1/models`, and automatic multi-turn prefix-cache reuse.
  - **Several chats at once stay in memory**: when clients take turns, the chat that comes back is copied into place instead of being read again. `hy41_serve --chat-cache-mb N` sets the limit per Spark (default `4096` on `TP=1`, about 8 chats of 32K tokens; off by default on `TP=2/4`; `0` = off). It never takes the last 8 GiB of free memory; the oldest chats go first.
  - **Compiled JSON Schema FSM + 256-Slot FNV-1a Bitmask LRU** (`response_format` / `text.format` with post-`</think:opensource>` activation), **`O(N)` `SpecialTokenTrie`** (zero BPE quadratic DoS), **4 ms Zero-Overhead Smooth SSE Token Pacer**, **`io_uring` 15 s poll timeout + `IORING_OP_ASYNC_CANCEL`**, and per-client disconnect / 30 s I/O timeout engine release.

---

## Verified DGX Spark (`GB10`, `sm_121a`) Performance

Measured on **NVIDIA DGX Spark (`GB10`, 48 SMs, 24 MiB L2, 121.69 GiB LPDDR5X UMA, 244.93 GB/s STREAM)** with full Engram active, strictly non-lossy Block-32 MXFP8 + 0-ULP Certified INT8-g32 LM Head, and dual-arch `sm_120a;sm_121a` release binaries (`hy41_bench --all --max-tokens 128`, default `K=7, conf=0.55`):

| Metric | **4× DGX Spark (`TP=4`)** | **2× DGX Spark (`TP=2`)** | **1× DGX Spark (`TP=1`)** |
|---|---:|---:|---:|
| **Resident Weights / Rank** | `24.87` + `8.90 GiB` (`3.56 s` load) | `47.41` + `10.47 GiB` (`6.62 s` load) | **`86.88 GiB`** (`79.42` + `7.46 GiB`, `13.06 GiB` reclaimed) |
| **Free UMA Memory / Rank (64K MaxCtx)** | `46.10 / 121.69 GiB` *(incl. 29.5 GiB RAM Engram)* | `20.60 / 121.69 GiB` *(incl. 29.5 GiB RAM Engram)* | **`18.72 / 121.69 GiB`** *(incl. 6.0 GiB Engram LRU)* |
| **Engram Ownership (`L1, L11, L21, L31`)** | `[0, 1, 2, 3]` (**100% RAM**, 0 SSD reads, **1-Graph**) | `[0, 1, 0, 1]` (1 RAM + 1 SSD `io_uring`, 6 GiB LRU) | `[-1, -1, -1, -1]` (4 SSD `io_uring`, **6 GiB LRU**) |
| **Pure Single-Stream AR (`M=1`)** | **`57.26 – 58.18 tok/s`** | **`36.71 – 37.31 tok/s`** | **`21.50 – 21.93 tok/s`** |
| **DFly2.1 Speculative Prose** *(0-ULP Exact)* | **`82.76 tok/s`** (`accept=2.21`) | **`53.73 tok/s`** (`accept=2.31`) | **`30.11 tok/s`** (`accept=2.17`) |
| **DFly2.1 Speculative Code** *(0-ULP Exact)* | **`100.68 tok/s`** (`accept=3.05`) | **`62.88 tok/s`** (`accept=3.05`) | **`33.94 tok/s`** (`accept=2.84`) |
| **DFly2.1 + SAM Struct / Edit** *(0-ULP Exact)* | **`160.54 tok/s`** (`accept=6.68`) | **`87.92 tok/s`** (`accept=6.35`) | **`36.07 tok/s`** (`accept=3.66`) |
| **0-ULP Greedy Parity (Prose / Code / Struct)** | **EXACT PASS (`diff=-1`)** | **EXACT PASS (`diff=-1`)** | **EXACT PASS (`diff=-1`)** |
| **Cold Raw Prefill — `4K`** | **`7,630.7 tok/s`** (`TTFT 0.54 s`) | **`4,283.2 tok/s`** (`TTFT 0.96 s`) | **`2,217.5 tok/s`** (`TTFT 1.85 s`) |
| **Cold Raw Prefill — `8K`** | **`8,199.6 tok/s`** (`TTFT 1.00 s`) | **`4,546.2 tok/s`** (`TTFT 1.80 s`) | **`2,351.7 tok/s`** (`TTFT 3.48 s`) |
| **Cold Raw Prefill — `16K`** | **`8,158.6 tok/s`** (`TTFT 2.01 s`) | **`4,516.0 tok/s`** (`TTFT 3.63 s`) | **`2,351.4 tok/s`** (`TTFT 6.97 s`) |
| **Cold Raw Prefill — `32K`** | **`8,026.8 tok/s`** (`TTFT 4.08 s`) | **`4,453.9 tok/s`** (`TTFT 7.36 s`) | **`2,298.0 tok/s`** (`TTFT 14.26 s`) |
| **Exact Prefix-Cache Replay TTFT (`4K / 8K / 16K / 32K`)** | **`0.037 / 0.038 / 0.040 / 0.047 s`** | **`0.056 / 0.057 / 0.058 / 0.065 s`** | **`0.097 / 0.098 / 0.099 / 0.107 s`** |
| **32K NIAH Recall (`QUANTUM-FALCON-94721`)** | **PASS** · Prefill **`8,295.4 tok/s`** (`3.81 s`) · Decode **`105.63 tok/s`** | **PASS** · Prefill **`4,570.2 tok/s`** (`6.92 s`) · Decode **`46.30 tok/s`** | **PASS** · Prefill **`2,427.4 tok/s`** (`13.02 s`) · Decode **`26.28 tok/s`** |
| **Active-Load GPU SM Clock / Temp / Power** | `2,470–2,502 MHz` · `54–69 °C` · `32–72 W` (`96%`) | `2,444–2,502 MHz` · `59–73 °C` · `35–77 W` (`96%`) | `2,431–2,496 MHz` · `63–80 °C` · `36–82 W` (`96%`) |
| **Live `hy41_serve` HTTP + SSE E2E** | **PASS** (`/health`, `/v1/models`, non-stream + multi-turn SSE) | **PASS** (`/health`, streaming SSE) | **PASS** (`/health`, `/v1/models`, non-stream + multi-turn SSE) |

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

# Pack for 1x DGX Spark (TP=1: 92.48 GiB pack -> 86.88 GiB resident in RAM after shadow reclamation!)
./engines/hy41/scripts/hy41spark pack \
  --model ~/models/Hy4.1-flash-UNCENSORED-NVFP4 \
  --out ~/models/hy41_tp1 \
  --engram-dir ~/models/hy41_engram \
  --tp 1
```

Distribute `rank{r}.hy41` to each Spark (plus `tokenizer.json` on Rank 0), and place 1 Engram table per Spark for `TP=4` (`rk1: L1`, `rk2: L11`, `rk3: L21`, `rk4: L31`), 2 tables per Spark for `TP=2` (`rk1: L1,L21`, `rk2: L11,L31`), or all 4 tables locally for `TP=1` — ownership is automatically negotiated at startup.

### 2. Start OpenAI + Anthropic HTTP/SSE Server

```bash
# 1x DGX Spark (TP=1, single node, 86.88 GiB weights + 18.7 GiB free UMA!)
./engines/hy41/scripts/hy41spark start \
  --tp 1 \
  --pack ~/models/hy41_tp1 \
  --engram-dir ~/models/hy41_engram \
  --port 8000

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

---

## Community Contributors

- **[@Blackwellboy](https://github.com/Blackwellboy)** — PRs `#68, #78, #80, #81, #83, #96, #97, #100`: exact `temperature > 0` speculative residual redraw, >512-token SWA multi-row ring fix, `--max-seq` prompt limit guard, full JSON parser, SWA overwritten-prefix reuse guard, thinking/finish-reason/UTF-8/BPE/`--host localhost` hardening, sparse attention barrier, atomic pack headers, launcher switches, and disconnected/stalled client engine release.
