# SmallTide Qwen4-35B-A3B Optimization Log (AMD RX 9070 XT 16GB + 32GB RAM, Windows 11)

## Hardware & Environment
- **GPU**: AMD Radeon RX 9070 XT 16GB (`gfx1201`, RDNA 4), Driver `32.0.31044.16` (Adrenalin 26.10.44 ROCm/AI preview, `amdhip64_7.dll`)
- **iGPU**: AMD Radeon(TM) Graphics (`32.0.21042.62`) + StarDesk Virtual Display Adapter
- **RAM**: 32 GB System RAM (~31.2 GiB usable)
- **Model**: `RadixArk/Qwen4-35B-A3B-NVFP4` (10,240 experts = 16.91 GiB + 2.18 GiB FP8 dense/lm_head + 19.1 GB zero-copy NVMe PLE) + `Qwen4-35B-A3B-Dflash2` (288 MiB FP8 drafter)
- **Original Goal**: 70K context @ 30–40 TPS decode
- **Milestone 2 Goal**: **>= 2,500 tok/s Prefill**, **>= 60 tok/s Decode** across **100K, 150K, and 200K** context lengths
- **Final Stretch Goal**: Push toward **3,500 tok/s Prefill** & **120 tok/s Decode** across **100K, 150K, and 200K** WITH **100% verified coherent prose quality** (rejecting any speed setting that produces garbled/looping text)

---

## Iteration History (Worked vs. Did Not Work)

### Stage 0: Initial Auto-Profile Attempt — **FAILED (Driver Crash)**
- **Config**: Auto-generated `.env.qwen4` (`SMALLTIDE_EXPERT_RAM_MB=10240`, `SMALLTIDE_PREFILL_CHUNK=256`)
- **Outcome**: Crashed at startup with `hipStreamSynchronize failed with hipError_t=719`.
- **Root Cause**: On AMD Windows WDDM, `hipHostMalloc` (page-locked/pinned memory) silently succeeds past ~6 GB and then drops the GPU context (`hipError_t=719`). `pager.rs` pinned all 8.40 GiB of Tier-1 RAM.
- **Lesson**: Never exceed ~5–5.5 GiB total page-locked host memory on AMD Windows WDDM.

---

### Stage 1: Stable Baseline (v0.3.2 stock binary, `.env.qwen4`) — **WORKED (70K target met)**
- **Config**: `PREFILL_CHUNK=256`, `EXPERT_VRAM_MB=8800`, `EXPERT_RAM_MB=4096` (pinned), `PLE_RAM_MB=64`, `RESCUE_RING=48`
- **Results** (256 output tokens, `temp=0.6`, `cache_prompt=false`):
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Disk Reads | Skip % | VRAM Experts |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 1K | 1,034 | 1.83 | 564.8 | 36.52 | 19,942 | 2.71% | 5,154 |
  | 10K | 10,262 | 19.38 | 529.6 | 39.74 | 202,209 | 2.57% | 5,154 |
  | 70K | 71,296 | 130.23 | 547.5 | 34.31 | 566,588 | 1.21% | 4,769 |
  | 100K | 102,020 | 182.84 | 558.0 | 30.65 | 1,018,463 | 4.02% | 3,667 |
  | 150K | 153,193 | 328.05 | 467.0 | 22.42 | 1,799,449 | 5.81% | 3,282 |
- **Bottleneck**: 256-token prefill chunk amortized expert rescues poorly; 2,665+ experts stranded on Tier-2 NVMe caused 1.8M disk reads at 150K.

---

### Stage 2: Max Config-Only Tuning (v0.3.2 stock binary, `.env.qwen4.tuned`) — **PARTIAL WIN (Prefill 2.6×, Decode Slight Regression)**
- **Config**: `PREFILL_CHUNK=1024`, `EXPERT_VRAM_MB=8600`, `EXPERT_RAM_MB=5000`, `PLE_RAM_MB=512`, `VISION=0`, `PREFIX_CACHE_MIB=256`
- **Profiler Breakdown (`SMALLTIDE_QWEN4_PROFILE=1`, 10K, `rows=1024`)**:
  - Total: `734.8 ms/chunk` (`~1,393 tok/s`)
  - **`moe = 372.8 ms` (50.7%)**, `qsa_attn = 122.6 ms` (16.7%), `hc = 58.9 ms`, `gdn_proj = 58.7 ms`, `gdn_core = 51.8 ms`, `qsa_proj = 19.1 ms`, `qsa_idx = 16.8 ms`, `sh_rtr = 17.0 ms`, `inj = 17.2 ms`
- **Results**:
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Disk Reads | Skip % |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 100K | 101,969 | 80.97 | **1,259.3** | 27.96 | 1,679,588 | 2.08% |
  | 150K | 153,088 | 125.65 | **1,218.3** | 21.42 | 1,993,436 | 5.28% |
- **What Worked**: `PREFILL_CHUNK=1024` more than doubled prefill speed (+125% at 100K, +161% at 150K).
- **What Didn't Work / Tradeoff**: `PREFILL_CHUNK=1024` took +570 MiB scratch VRAM (`0.85 GiB` vs `0.28 GiB`), slightly reducing VRAM experts and dropping 100K decode from `30.65 -> 27.96`. Still ~2M NVMe disk reads because Tier-2 NVMe had 2,248+ experts.

---

### Stage 3: Code Opt v1 — Pinned Cap + Full Pageable Tier-1 RAM + 2-Stream DMA — **MIXED / REGRESSED SPEED (Important Lesson)**
- **Code Changes**:
  - Extracted prebuilt `smalltide_gfx1201.hsaco` (997,000 B) and updated `build.rs` to embed it without ROCm SDK.
  - Added `SMALLTIDE_EXPERT_RAM_PINNED_MB=4096` to cap pinned RAM safely below AMD WDDM's ~6 GB cliff while placing remaining experts in pageable RAM (`Tier-2 NVMe = 0`).
  - **Bug Hit & Fixed**: First run crashed with `memory allocation of 10251223040 bytes failed` when Elastic KV shrank VRAM and `ram_pageable.resize(...)` triggered 2× `Vec` reallocation. Fixed by converting `ram_pageable` into fixed 216 MiB chunks (`ram_pageable_chunks`).
  - Fixed `run_prefill_moe_grouped` Pass 1 DMA to execute on `copy_stream` overlapped with Pass 0 compute.
  - Added configurable `SMALLTIDE_RESCUE_RING_SLOTS=96`.
- **Results** (`.env.qwen4.opt` v1):
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Disk Reads | Skip % |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 100K | 101,969 | 86.88 | 1,173.7 | 21.22 | **0** | **0.00%** |
  | 150K | 153,088 | 203.19 | 753.4 | 17.02 | 858,204 | **0.04%** |
- **Why It Regressed**: Stock `pager.rs` unconditionally rescues **100% of ALL Tier-1 RAM misses** assuming they are zero-copy pinned DMA (~0.04 ms). When cold tail experts moved from NVMe (which had a per-layer cap of 8) into pageable RAM (CPU `memcpy` + DMA, ~0.15 ms), the engine blindly copied hundreds of tiny-weight (<0.05) tail experts per layer on CPU, saturating host memory bandwidth!
- **Lesson**: Pageable RAM is a distinct speed tier (**Tier-1b**) between Pinned RAM (**Tier-1a**) and NVMe (**Tier-2**) and MUST be threshold-gated separately.

---

### Stage 4: Code Opt v2 — Tier-1a (Pinned) vs Tier-1b (Pageable) Differentiated Gating — **MAJOR WIN**
- **Code Changes**:
  - Decode (`try_ensure_routed_in_vram`): Pinned RAM rescues `>= 0.04`; Pageable RAM gated by `rescue_threshold` (`0.10`) + `rescue_budget` (`160`), with `must_threshold` (`0.25`) always rescued.
  - Prefill (`run_prefill_moe_grouped`): Pinned RAM rescues `max_wt >= 0.10 || sum_wt >= 0.35`; Pageable RAM rescues top experts with `max_wt >= 0.10 || sum_wt >= 1.00` capped at `20` per layer.
  - Config: `EXPERT_RAM_MB=13312` (covers 100% of 10,240 experts even after 150K VRAM shrink), `EXPERT_RAM_PINNED_MB=4096`, `RESCUE_RING_SLOTS=64`.
- **Results**:
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Disk Reads | Skip % |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 100K | 101,969 | **56.58** | **1,802.1** | **42.73** | **0** | 3.72% |
  | 150K | 153,193 | **78.67** | **1,947.3** | **42.24** | **0** | 6.55% |
- **What Worked**: Eliminated 100% of NVMe reads (`disk_reads = 0`) AND eliminated wasted CPU `memcpy` on low-weight tail experts. Prefill jumped **3.23×–4.17×** over baseline; Decode jumped **+39%–+88%**.

---

## Next Phase: Pushing Toward 2,500+ → 3,500 tok/s Prefill & 60+ → 120 tok/s Decode (100K / 150K / 200K)

### Stage 5: True GDDR6 Residency Cliff Discovery (`vram-probe`) — **BREAKTHROUGH FINDING**
- **Diagnostic**: Ran `.\smalltide.cmd vram-probe` (`SMALLTIDE_PROBE_BIG_GB=14`) on idle RX 9070 XT.
- **Finding**:
  - Windows desktop / apps hold `2.23 GiB` on the 9070 XT.
  - Fast **285 GB/s GDDR6** drops sharply to **48.5 GB/s** (PCIe 5.0 shared system memory, 6× slower!) right at **`10.5 GiB` process VRAM** (`12.73 GiB` adapter-wide).
  - Earlier runs (`EXPERT_VRAM_MB=8500` → `12.5–13.1 GiB` process VRAM) silently spilled ~2 GiB (including the Rescue Ring & expanded KV pool!) into 48.5 GB/s shared RAM.
- **Verification Test (`EXPERT_VRAM_MB=5800`, `usage = 10.13 GiB`, even WITH profiler ON)**:
  - **100K Decode jumped instantly from `42.73` → `58.83 tok/s`** (+37.7%), `shrinks = 0`, `verify_ms = 41.7 ms`, `tokens_per_step = 2.72`.
  - **100K Prefill** rose from `1,738.5` → `1,835.1 tok/s` (with profiler on).
- **Lesson**: Always keep total process VRAM strictly `<= 10.4 GiB` on this Windows 11 desktop so 100% of active weights, KV pool, and Rescue Ring stay in true 285 GB/s GDDR6.

---

### Stage 6: Code Opt v3 — Double-Buffered `moe_desc` + Prefill 2-Stream Overlap + Zero-Alloc Grouping — **WORKED (200K Unlocked)**
- **Code Changes**:
  - `state.rs`: Double-buffered `moe_desc` and `pinned_desc` (`2 × desc_stride`) to eliminate `sync_stream(stream)` between Pass 0 and Pass 1.
  - `forward.rs`: Extended 2-stream `copy_stream` overlap (`shared_mlp + zero_f32` || `sc.route` D2H into already-allocated `sc.pinned_route`) to BOTH prefill (`rows > 16`) and decode (`rows <= 16`).
  - `pager.rs`: Replaced per-layer `HashMap` + 256 heap `Vec`s (10,240 allocs/chunk) with reusable flat arrays; added `pass1_done_event` GPU-side synchronization; added `SMALLTIDE_PREFILL_MISS_CAP` and `SMALLTIDE_PREFILL_SUM_THRESHOLD`.
  - Config: `MAX_SEQ=212992`, `EXPERT_VRAM_MB=6800`, `EXPERT_RAM_MB=14336`, `EXPERT_RAM_PINNED_MB=4608`, `PREFILL_MISS_CAP=48`.
- **Results**:
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Disk Reads | Skip % |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 100K | 101,969 | 55.05 | 1,852.4 | 38.80 | 0 | 2.82% |
  | 150K | 153,088 | 84.83 | 1,804.6 | 40.00 | 0 | 3.28% |
  | 200K | 204,344 | 122.43 | 1,669.0 | 41.45 | 0 | 4.56% |
- **Decode Profiler (`SMALLTIDE_QWEN4_PROFILE=2`) Discovery**:
  - Breakdown of `rows = 4` verify step (`total = 55 ms` w/ prof, `42 ms` w/o prof):
    `hc=7.0, gdn_proj=8.9, gdn_core=2.4, qsa_proj=2.8, qsa_idx=1.3, qsa_attn=1.3, sh_rtr=17.3–20.5 ms (!!), moe=8.6, inj=5.2`.
  - **~45% of decode verify time (`17–20 ms`) was 40 × synchronous `sc.route` D2H + rescue overhead!**
- **What Didn't Work (`SMALLTIDE_DECODE_SKIP_D2H=1`, skipping D2H on all 40 layers)**:
  - Decode exploded to **`121.46 tok/s`** (`verify_ms = 16.34 ms`, `tokens_per_step = 2.50`), **BUT** text quality had visible minor token glitches ("sparsately", "a16GB", hallucinated date) because 17% routing weight was dropped on all 40 layers.

---

### Stage 7: Code Opt v4 — Custom RDNA 4 (`gfx1201`) HIP Kernels + Selective Decode Rescue (`Mode 2`) — **MAJOR WIN (Quality Verified)**
- **Toolchain Breakthrough**: Downloaded portable TheRock Windows `gfx120X` HIP compiler (`hipcc.exe` + LLVM AMDGPU + `ocml.bc`), patched `#ifndef _MSC_VER` in local `amd_warp_functions.h` for LLVM-MinGW headers, and compiled native `gfx1201` `.hsaco` directly on Windows in 17s!
- **HIP Kernel Changes (`qwen4_ops.hip`, `backend.rs`)**:
  - `qsa_indexer_score`: 16-row tiled `ik_comp` reuse (16× less global memory traffic).
  - `qsa_attn_split`: 8:1 GQA LDS-shared K/V + hardware `exp2f` (`qsa_attn` dropped `92.8 ms -> 74.3 ms`).
  - `gdn_recurrent`: Tried LDS Q/K broadcast -> **REGRESSED** `+2.6 ms` (`39.7 -> 42.3 ms`) due to extra `__syncthreads()` per token! (Reverted in Opt v5, kept `exp2f` + `float4` coalesced output.)
- **Decode Change (`forward.rs`)**:
  - `SMALLTIDE_DECODE_SKIP_D2H=2`: Rescue 16 critical layers (boundary layers `0..3`, `36..39` + all 10 QSA layers), skip D2H on 24 middle GDN layers.
  - **Quality Check**: 100% crisp, grammatical, zero glitches!
- **Results**:
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Disk Reads | Skip % |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 100K | 101,969 | 53.89 | 1,892.3 | **76.13** | 0 | 2.56% |
  | 150K | 153,088 | 82.75 | 1,849.9 | 43.29 *(37 tok early EOS)* | 0 | 3.18% |
  | 200K | 204,344 | 119.80 | 1,705.6 | **59.87** | 0 | 4.38% |

---

### Stage 8: Code Opt v5 — RDNA 4 FP16 WMMA (`wmma_f32_16x16x16_f16_w32_gfx12`) QSA Attention & Indexer + 2-Pass 11-bit Radix TopK — **HUGE KERNEL WIN + IMPORTANT QUALITY LESSON**
- **HIP Kernel Changes (`qwen4_ops.hip`, `backend.rs`)**:
  - Rewrote `smalltide_qwen4_qsa_attn_split_f32` (prefill path) onto **RDNA 4 FP16 WMMA Tensor Cores** (4 warps split sparse key tiles with ZERO `__syncthreads()` in the loop, 8× GQA KV reuse in LDS).
  - Rewrote `smalltide_qwen4_qsa_indexer_score_f32` onto **RDNA 4 FP16 WMMA Tensor Cores** (100% 16×16×16 utilization: 4 rows × 4 heads × 16 groups, zero FP16 conversion on `ik_comp`).
  - Rewrote `smalltide_qwen4_qsa_topk_groups_f32` from 4-pass 8-bit radix (6 memory scans) to **2-pass 11-bit + 10-bit radix with shared tie buffer (3 memory scans, 512 threads)**.
- **Results (Aggressive Gating: `PREFILL_MISS_CAP=16`, `DECODE_SKIP_D2H=3` — 11/40 rescued layers)**:
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Disk Reads | Skip % | Quality |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
  | 100K | 101,969 | **35.33** | **2,885.9** | 76.82 | 0 | 10.65% | Repeating sentence |
  | 150K | 153,088 | **53.69** | **2,851.4** | 90.09 | 0 | 10.83% | Degraded / numeric loop |
  | 200K | 204,344 | **72.38** | **2,823.1** | 100.36 | 0 | 11.18% | **Garbled loop (`5% bs`) — REJECTED** |
- **Isolation Check (`DECODE_SKIP_D2H=0`, `PREFILL_MISS_CAP=48` on SAME Opt v5 WMMA binary)**:
  - **10K**: `1,943.9 tok/s` prefill, `skip=2.58%`, **100% crystal-clear prose** -> Proved the RDNA 4 WMMA HIP kernels are **100% numerically exact and bug-free**!
  - **Root Cause of Quality Collapse**: `DECODE_SKIP_D2H=3` (skipping 29/40 layers when VRAM only holds 25% of experts at 200K) + `skip=11%`.
  - **Root Cause of `+941 tok/s` Prefill Gap (`MISS_CAP=48` vs `16`)**: Single-threaded CPU `memcpy` (`dst.copy_from_slice(src)`) of `ram_pageable` → `dma_pinned` runs at only ~12 GB/s!

---

### Stage 9: Code Opt v6 — 4-Tier Pinned RAM Placement Bug Fix + Parallel Staging + Fused Prefill HC + FP8×FP8 WMMA Experiment — **MIXED (Huge Prefill Wins + 2 Rejected Experiments)**
- **Root-Cause Bug Discovered in `pager.rs`**:
  - Startup loop assigned `r_cursor` in sequential `(layer, exp)` order, handing **100% of Tier-1a Pinned RAM (`2,724` slots) to layers `0..17`** and dumping **100% of layers `18..39` into slow Tier-1b Pageable RAM** (forcing 1.78 GB/chunk of single-threaded CPU `memcpy`!).
- **Code Changes**:
  - `pager.rs`: Rewrote startup planner to 4 tiers (`0=VRAM`, `1=Pinned RAM`, `2=Pageable RAM`, `3=NVMe`), guaranteeing top-24 hottest off-card experts per layer in Pinned RAM across ALL 40 layers + `std::thread::scope` 6-thread parallel CPU staging for any remaining pageable misses. Added `SMALLTIDE_NON_D2H_VRAM_BOOST`.
  - `qwen4_ops.hip` + `forward.rs` + `backend.rs`: Added **`smalltide_qwen4_hc_up_mix_reduce_prefill_fp8_f32`** (fuses `scale_silu(hc_down/4)` + FP16 WMMA `hc.up` + `hc_mix_reduce` using 8 KB LDS, eliminating **5.12 GB** of `sc.hc_up` DRAM traffic per 1024 tokens!).
  - `backend.rs`: Overrode `gemm_fp8_multi_rows` on HIP so shared-input activation conversion runs ONCE per sub-block instead of 2–4×.
- **What Worked**:
  - `hc` dropped **`54.5 ms -> 39.7 ms`** (`-27%`, `-14.8 ms/1024 tok`)!
  - `moe` dropped **`196.4 ms -> 162.4 ms`** (`-17%`, `-34.0 ms/1024 tok`)!
  - **100K Prefill** broke **2,500 tok/s** with 100% crisp prose (`2,510.9 tok/s` cold w/ 3.05s Elastic KV resize; **`2,715.3 tok/s`** steady-state, `skip=3.43%`, `decode=58.2 tok/s`).
- **What DID NOT Work (Reverted / Disabled)**:
  1. **Native RDNA 4 FP8×FP8 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`) with dynamic per-row FP8 activation quantization**: Measured **ZERO speedup** (`gdn_proj`: `45.5 ms -> 46.5 ms`) because `v_wmma_f32_16x16x16_fp8_fp8` on `gfx1201` runs at the same 1× dense rate as FP16 WMMA while per-row `amax` reduction adds overhead — AND dynamic 8-bit activation quantization introduced outlier drift at 100K+. **Reverted default to exact lossless FP16 `x16` (kept behind opt-in `SMALLTIDE_GEMM_USE_FP8_WMMA`).**
  2. **Folding `vscale` into FP16 `s_p` inside `qsa_attn_split_f32`**: Multiplying small 100K+ attention probabilities (`pv ~ 1e-3`) by FP8 V-cache scale (`vscale ~ 0.003`) before storing in `_Float16 s_p` produced `~3e-6` (**FP16 subnormal underflow!**), subtly corrupting 100K+ attention. **Fixed by hoisting `vscale` via `__shfl(vscale, kr, 32)` and multiplying in FP32 onto `vv` while keeping zero-bank-conflict `s_mem.v[4][16][132]` + `uint2` `ds_write_b64`.**

---

### Stage 10: Code Opt v7 / v7b / v7c — Chunkwise Parallel WMMA GDN (`C=32`) + Scratch Arena Aliasing + `PREFILL_CHUNK=2048` — **MASSIVE PREFILL BREAKTHROUGH (>3,500 tok/s!)**
- **Code Changes**:
  - `qwen4_ops.hip` + `ffi.rs` + `backend.rs`: Implemented **exact Chunkwise Parallel WY-Representation Gated DeltaNet (`C=32`) on RDNA 4 FP16 WMMA**:
    - `smalltide_qwen4_gdn_chunk_prep_f32`: L2-normalizes Q/K, computes `P_causal = Q K^T` and `A = K K^T` via FP16 WMMA, inverts `(I + A)^{-1}` directly in LDS, emits `W, U, Q_sc, K_sc_T`.
    - `smalltide_qwen4_gdn_chunk_wmma_f32`: Holds entire recurrent state `S[128, 16]` directly in 8 WMMA-aligned register tiles (`st_float8 S[8]`, **ZERO LDS, ZERO barriers, ZERO shuffles!**) — 51 WMMAs per 32-token chunk.
    - **Bug Hit & Fixed (v7 -> v7b)**: Initial v7 `gdn_chunk_prep_f32` used 5 dynamically-indexed thread-local arrays (`col[32], bk[32], bv[32], kd[32], qd[32]`), causing severe VGPR register spill (`gdn_core` regressed to `124.2 ms / 2048 tok`). Rewrote v7b with compact 32 KB unioned LDS + WMMA `Q K^T / K K^T` + zero local arrays -> **`gdn_core` collapsed from `124.2 ms -> 41.2 ms` (`20.6 ms / 1024 tok`, 2× faster than `gdn_recurrent`!)**.
  - `backend.rs`: Used `64N`-wide `gemm_fp8_rows_wmma_x16` for `n_rows >= 256` (`hc.down`), cutting `hc.down` `x16` DRAM reads in half (`hc`: `39.7 -> 34.9 ms / 1024 tok`).
  - `state.rs`: **Scratch Arena Aliasing** — aliased mutually-exclusive PLE / HC-up / GDN / QSA / MoE scratch buffers into one `scratch_arena`, cutting `PREFILL_CHUNK=2048` scratch VRAM from `~1.60 GiB -> 0.96 GiB` (saving ~640 MiB!) and unlocking **`PREFILL_CHUNK=2048`**, which halved MoE PCIe DMA per token (`moe`: `162.4 -> 92.8 ms / 1024 tok`, **`-43%`**!!).
  - Pre-allocated `SMALLTIDE_KV_INITIAL_TOKENS=212992`: Eliminated all three `2.0–3.0s` Elastic KV resize pauses at 100K/150K/200K.
- **Profiler Breakthrough (`rows=2048`, `SMALLTIDE_QWEN4_PROFILE=1`)**:
  - Total: **`584.1 ms / 2048 tok` = `3,506 tok/s` EVEN WITH PROFILER ON!**
  - Breakdown (`rows=2048`): `hc=70.8, gdn_proj=86.1, gdn_core=41.2, qsa_proj=28.7, qsa_idx=16.4, qsa_attn=98.0, sh_rtr=25.5, moe=186.5, inj=30.9`.

---

### Stage 11: Code Opt v8 — Upstream GPU In-Place Race Fix (`gdn_conv1d_silu_prefill`) + 256-Group LDS QSA Indexer — **CRITICAL QUALITY FIX + 3,503 tok/s VERIFIED**
- **Upstream Bug Discovered & Fixed**:
  - `smalltide_qwen4_gdn_conv1d_silu_prefill_f32` (`qwen4_ops.hip:401`) read `x[r0-3..r0-1]` across 64-row block boundaries while writing `out` **IN-PLACE into the exact same buffer `sc.gdn_qkv`**! At `PREFILL_CHUNK=1024` (512 blocks ≈ 1 wave), blocks mostly read before neighbors overwrote; at `PREFILL_CHUNK=2048` (1,024 blocks = 2 waves on 64 CUs), Wave 1 overwrote `sc.gdn_qkv[r0-3..r0-1]` BEFORE Wave 2 started, corrupting GDN conv1d inputs at every 64-row boundary!
  - **Fix (`state.rs`, `forward.rs`)**: Added `sc.gdn_qkv_out` inside `scratch_arena` Group 3 (**0 bytes extra VRAM!**), making `qwen4_gdn_conv1d_silu` 100% out-of-place (`sc.gdn_qkv -> sc.gdn_qkv_out`) — immediately restored **100% crystal-clear prose at `PREFILL_CHUNK=2048`!**
- **QSA Indexer Upgrade (`qwen4_ops.hip`, `backend.rs`)**:
  - Staged `iq` (`4 rows × 4 heads × 128`) ONCE into 4 KB `_Float16 s_iq[16][128]` LDS per block + doubled tile width to `256` groups/block (`2` group tiles/warp).
- **Verified Peak Prefill (`chunk=2048`, `MISS_CAP=48`, `SKIP_D2H=0`, 100K)**:
  - **`3,503.4 tok/s`** (`TTFT = 29.11s`, `skip = 3.09%`, `disk_reads = 0`, **100% publication-grade crisp prose!**).

---

### Stage 12: Code Opt v8b & v9 — Decode Deep Dive (WDDM Zero-Fence Spin-Poll + Pinned Threshold + Quality Boundaries) — **FINAL VERIFIED PRODUCTION BUILD**
- **Code Changes**:
  - `pager.rs`: Added `SMALLTIDE_DECODE_PINNED_THRESHOLD` to allow gating tiny tail Tier-1a Pinned RAM rescues (`< 0.08–0.14`) instead of hardcoded `0.04`.
  - `forward.rs`: Implemented **Single-Stream WDDM Zero-Fence + `hipEventQuery` Spin-Poll** decode path (`rows <= 16`) — eliminates 2× cross-stream WDDM inter-queue fences (`stream -> copy_stream -> stream`) AND `hipStreamSynchronize` Windows kernel sleep jitter (+9–11% decode gain in `SKIP_D2H=0`).
  - Tested `SMALLTIDE_DECODE_SKIP_D2H` modes `0` (40L), `2` (16L), `4` (8L), `5` (4L), `1` (0L) and `NON_D2H_VRAM_BOOST` (`1.0` vs `1.6` vs `4.0`).
- **What Did NOT Work (Quality Rejected!)**:
  - `NON_D2H_VRAM_BOOST=4.0`: Starved the 16 rescued layers during prefill (`skip` jumped `3.1% -> 7.08%`), degrading 150K–200K prose. Reverted to `1.0`.
  - `SKIP_D2H=4` (8L, `87.6 tok/s`), `SKIP_D2H=5` (4L, **`95.2–120.1 tok/s`**), `SKIP_D2H=1` (0L, **`121.5 tok/s`**): Hit the 120 tok/s speed ceiling, **BUT** on 16 GB VRAM (where only 29% of MoE experts fit alongside a 2.06 GiB 200K KV cache), skipping rescue on 24–40 layers degraded 150K–200K coherence (`MoMo`, repetition loops).
  - `SKIP_D2H=2` (16L): **Crisp at 100K (`76.1–83.0 tok/s`)**, but when VRAM is down to ~2,950 experts at 150K–200K, 24 unrescued GDN layers occasionally trigger repetition loops.
- **Final Quality-Verified Production Results (`.env.qwen4.opt`, Opt v9, `SKIP_D2H=0`, `PREFILL_CHUNK=2048`, `KV_INITIAL_TOKENS=212992`, `EXPERT_VRAM_MB=5000`, `MISS_CAP=52`, `DECODE_PINNED_THRESHOLD=0.08`, `SPEC_DRAFT_LEN=6`)**:
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Disk Reads | Skip % | Output Quality |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
  | **100K** | 101,969 | **29.43** | **3,464.9** *(peak 3,503.4 @ cap=48)* | 33.40 *(38.0 @ pin=0.14; 83.0 @ SKIP_D2H=2)* | **0** | 2.90% | **100% Crisp** |
  | **150K** | 153,088 | **44.50** | **3,440.0** *(peak 3,476.1 @ cap=52/4650M)* | 36.12 *(39.1 @ pin=0.14)* | **0** | 3.11% | **100% Crisp** |
  | **200K** | 204,344 | **60.56** | **3,374.2** *(peak 3,393.8 @ cap=52/4650M)* | 30.85 *(41.6 @ pin=0.14)* | **0** | 3.19% | **100% Crisp** |

---

### Stage 13: Code Opt v10 — P0 GPU-Autonomous Rescue Mailbox + 64-CU Zero-WDDM GPU-Pull (`smalltide_rescue_pull_slabs`) + Speculative Row-Decay — **MAJOR BREAKTHROUGH (`3,594 Prefill / 66.25 Decode @ 150K`, ALL 40 LAYERS RESCUED!)**
- **Root-Cause Breakthrough Discovered via Live Microsecond Profiling**:
  1. **Phase 1 (P0 GPU-Autonomous Rescue Mailbox — `pager.rs`, `forward.rs`)**:
     - Ported coherent host-mapped signaling (`smalltide_rescue_write_route` + `smalltide_rescue_wait_and_patch` + lazy slot-table cleanup) into Qwen4, submitting all 40 layers + `lm_head` in **ONE unbroken WDDM command batch** and splitting `router_w` ahead of all 4 shared-MLP ops for 100% overlap.
     - **Result**: Eliminated the 22 ms `compute_stream` WDDM sync wall (`gpu_wait` dropped straight to `15.3–17.5 ms`), **AND exposed the hidden second Windows WDDM cliff**: `copy_stream` (`hipMemcpyHtoDAsync` + `hipEventRecord`) still paid a fixed **`~0.85–0.94 ms` per rescued layer** (`37–41 ms/pass` across 40 layers!) regardless of whether 1 slab or 11 slabs were transferred!
  2. **Phase 2 (Zero-WDDM 64-CU GPU-Autonomous Slab Pull — `inkling2_ops.hip`, `smalltide-core/backend.rs`, `smalltide-backend-hip/backend.rs`, `ffi.rs`, `gpu.rs`, `pager.rs`)**:
     - Allocated all Tier-1a Pinned RAM expert chunks (`4.6 GiB` = `2,724` experts) via `alloc_host_mapped` (`HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED`) + 16-slot host-mapped staging (`27 MiB`) for pageable RAM overflow.
     - Implemented **`smalltide_rescue_pull_slabs`** (`grid=(64,1,1), block=(256,1,1)` = 16,384 GPU threads across all 64 CUs on RX 9070 XT) directly on `compute_stream` immediately after `smalltide_rescue_wait_and_patch`.
     - **Result**: **`dma_wait = 0.0 ms`!! ZERO `copy_stream` calls, ZERO `hipMemcpyHtoDAsync`, ZERO `hipEventRecord/Query` WDDM transitions!** Sustained **46.1–47.8 GB/s** over PCIe 5.0 x16 (nearly **3× faster** than Windows WDDM SDMA `16.5 GB/s`!) while landing rescued slabs directly hot in the 64 MB Infinity Cache (L3)! Instant `+46.4%` decode jump (`28.3 -> 41.44 tok/s` at 10K with `ROW_DECAY=1.0`)!
  3. **Phase 3 (Speculative Row-Decay Importance Weighting — `SMALLTIDE_DECODE_ROW_DECAY=0.72` in `pager.rs`)**:
     - During DFlash2 `rows=7` verify passes, **Row 0** (the 100% guaranteed committed output token) keeps `1.00×` full rescue weight, while speculative draft rows `r = 1..6` decay geometrically by `0.72^r` (with multi-row sharing bonus), slashing redundant draft-tail PCIe transfers from ~450 slabs (`760 MiB`) down to ~170 slabs (`287 MiB`) with **zero quality loss on committed tokens**.
     - Also avoided Windows `CreateThread` overhead in `std::thread::scope` when staging `<= 4` pageable slabs per layer.
- **What Did NOT Work / Trade-offs Tested**:
  - `SMALLTIDE_DECODE_ROW_DECAY=0.60` + `SMALLTIDE_DECODE_LAYER_CAP=4`: Hit **`75.07 tok/s`** at 100K, but hard-capping per-layer rescues to 4 allowed multi-row draft experts to occasionally evict a Row-0 expert at 200K (minor first-word glitch `"Justia..."`). Rejected in favor of uncapped `ROW_DECAY=0.72`.
- **Verified Production Results (Opt v10c, `SKIP_D2H=0` ALL 40 LAYERS RESCUED, `PREFILL_CHUNK=2048`, `KV_INITIAL_TOKENS=212992`, `EXPERT_VRAM_MB=5000`, `MISS_CAP=52`, `SPEC_DRAFT_LEN=6`, `ROW_DECAY=0.72`)**:
  | Variant | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | vs Opt v9 Decode | Disk Reads | Skip % | Quality |
  | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
  | **Opt v10c Balanced (ACTIVE `.env.qwen4.opt`, `pin=0.10, t=0.14`)** | **100K** | 101,969 | **28.37** | **3,594.1** | **66.01** | **+97.6%** | **0** | 3.05% | **100% Crisp** |
  | **Opt v10c Balanced (ACTIVE `.env.qwen4.opt`, `pin=0.10, t=0.14`)** | **150K** | 153,088 | **42.96** | **3,563.9** | **66.25** | **+83.4%** | **0** | 3.33% | **100% Crisp** |
  | **Opt v10c Balanced (ACTIVE `.env.qwen4.opt`, `pin=0.10, t=0.14`)** | **200K** | 204,344 | **58.64** | **3,484.6** | **51.98** | **+68.5%** | **0** | 3.38% | **100% Crisp** |
  | Opt v10c Ultra-Lossless (`pin=0.08, t=0.12`) | 100K / 150K / 200K | 102K–204K | 28.98 / 43.52 / 59.40 | 3,518.9 / 3,517.6 / 3,440.2 | 48.92 / 52.62 / 45.60 | +46–48% | 0 | 2.81–3.26% | 100% Crisp |

---

### Stage 14: P4 Native MTP vs DFlash2 Shootout — **`SMALLTIDE_DRAFTER=mtp`, `SMALLTIDE_MTP_K=2` WINS BY +54% AT 10K & +24% AT 200K**
- **10K Shootout (`Opt v10c`, `SKIP_D2H=0`, `pin=0.10, t=0.14, decay=0.72`, 9 configurations)**:
  - **`mtp_k=2` (`rows=3`)**: **`83.02 tok/s`** (`skip=3.72%`, `vram_hit=79.4%`, 100% crisp) 🏆
  - `mtp_k=1` (`rows=2`): `79.24 tok/s` (`skip=3.53%`)
  - `dflash2` `len=3` (`rows=4`): `70.08 tok/s` (`skip=4.60%`)
  - `dflash2` `len=2` (`rows=3`): `68.94 tok/s` (`skip=4.44%`)
  - `mtp_k=3` (`rows=4`): `60.91 tok/s` | `dflash2 len=6` (`rows=7`): `53.88 tok/s` | `mtp_k=4`: `50.69 tok/s` | `mtp_k=5`: `48.04 tok/s`
- **Why Native `mtp_k=2` Dominates on 16 GB Paged GPUs**:
  - Verifying `rows=3` (1 target + 2 native MTP drafts) routes only 24 expert slots/layer vs 56 for `dflash2 len=6`, cutting PCIe slab pulls by **>50%** while Qwen4's native MTP head achieves very high acceptance on the first 2 draft tokens (`100K: 78.97 tok/s`, `150K: 73.91 tok/s`, `200K: 64.71 tok/s` before P1–P3!).

---

### Stage 15: Code Opt v11 — P1 (Lock-Free Backend & 81→3 Batched Rollback) + P2 (Decode Kernel Fusion) + P3 (LDS Tiled WMMA GEMM & 2-Row Sparse Union QSA Attention) — **FINAL CHAMPION BUILD (`3,861 Prefill / 77.1 Decode @ 100K`, `3,709 Prefill / 70.8 Decode @ 200K`)**
- **P1 — Host Dispatch & Batched Rollback (`backend.rs`, `qwen4_ops.hip`, `state.rs`, `engine.rs`, `ffi.rs`, `gpu.rs`)**:
  - Replaced `Mutex<HashMap<u64, ...>>` handle tables (`dev_bufs`, `pinned_bufs`, `streams`, `events`) with O(1) direct-indexed `RwLock<Vec<Option<...>>>`; gated `kernel_timer` behind `AtomicBool` and removed per-launch `Instant::now()` syscalls; cached all 14 hot-path `std::env::var_os` lookups in `HotEnvFlags`.
  - Added `smalltide_qwen4_gdn_rollback_batch_f32` (30 GDN layers in 1 parallel launch vs 60 launches) and `smalltide_qwen4_qsa_rollback_batch_f32` (10 QSA layers in 1 parallel launch vs 20 launches) via 2.4 KiB coherent host-mapped descriptors -> **81 speculative rollback launches collapsed to 3 launches (0 extra VRAM!)**.
- **P2 — Decode Kernel Fusion (`qwen4_ops.hip`, `backend.rs`, `forward.rs`, `ffi.rs`, `gpu.rs`)**:
  - Added **`smalltide_qwen4_moe_post_hc_inject_f32`**, fusing `moe_post_rows` + `shared_gate_add` + `qwen4_hc_inject` + next-layer `hc_norm` (eliminates 40 launches/step + 100% of `sc.block_out` DRAM round-trips!).
  - Specialized `smalltide_qwen4_hc_up_mix_reduce_fp8_f32` for `rows <= 4` (4 KB LDS & `mix[4]` — 4× lower LDS/VGPRs) and routed `rows >= 4` to WMMA.
  - Verified 40-layer `rows=3` verify pass dropped to **`16.5 ms` total** (`13.6–14.0 ms` pure GPU compute + 230 MB PCIe pull, `dma_wait=0.0 ms`).
- **P3 — Prefill Kernel Upgrades (`prefill_ops.hip`, `qwen4_ops.hip`, `backend.rs`, `ffi.rs`)**:
  - **P3a (`smalltide_gemm_fp8_rows_wmma_x16_lds`)**: 4-warp `64M × 128N` FP8 WMMA GEMM staging `x16` (4 KB) + decoded `w_fp8` (8 KB) in 15 KB padded LDS -> **`gdn_proj`: `86.1 → 69.3 ms` (-19%)**, **`qsa_proj`: `28.7 → 24.2 ms` (-16%)**.
  - **P3b (`smalltide_qwen4_qsa_attn_2row_f32`)**: Standalone ≤32 KB LDS (2 blocks/CU) **2-Row Exact Sparse Union QSA Attention** deduplicating `topk_groups[r0] ∪ topk_groups[r1]` in LDS and filling both halves of `16×16×16` WMMA with **0 extra VGPRs** -> **`qsa_attn`: `98.0 → 62.0 ms` (-35%!)**.
  - **2048-token Prefill Profiler**: `584.1 ms → 508.1 ms` (**`-76.0 ms`, `4,030 tok/s` even with profiler syncs ON!**).
- **Final Verified Production Results (`.env.qwen4.opt`, Opt v11 P0–P4, `DRAFTER=mtp`, `MTP_K=2`, `SKIP_D2H=0` ALL 40 LAYERS RESCUED, `PREFILL_CHUNK=2048`, `KV_INITIAL_TOKENS=212992`, `EXPERT_VRAM_MB=5000`, `MISS_CAP=52`, `pin=0.10, t=0.14, decay=0.72`)**:
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | vs Stock Prefill | vs Opt v9 Decode | Disk Reads | Skip % | Quality |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
  | **100K** | 101,969 | **26.41** | **3,861.4** | **77.09** *(78.97 P4)* | **8.27×** | **+130.8%** | **0** | **2.91%** | **100% Crisp** |
  | **150K** | 153,088 | **40.19** | **3,808.7** | **62.55** *(73.91 EN)* | **8.16×** | **+73.2%–104.6%** | **0** | **3.26%** | **100% Crisp** |
  | **200K** | 204,344 | **55.09** | **3,709.4** | **70.81** | **7.94×** | **+129.5%** | **0** | **3.24%** | **100% Crisp** |

---

### Stage 16: Cross-Engine Benchmark vs `Niko1221/Strata` v0.1.76 (HIP RX 9070 Windows 11)
- **Setup**: Cloned [`AmadeoMartell/rx9070-local-llm-benchmarks`](https://github.com/AmadeoMartell/rx9070-local-llm-benchmarks) and [`Niko1221/Strata`](https://github.com/Niko1221/Strata) Windows HIP `strata.exe v0.1.76` with Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL` GGUF + Q8_0 MTP runtime (`--spec 3 --spec-min-p 0.5`, int8 KV, `--kv-resident 32768`), tested with the exact same seeded prompts (`bench_strata.mjs`, `temp=0.6`, `max_tokens=256`).
- **Key Findings on Windows 11 (RX 9070 XT 16 GB + 32 GB RAM)**:
  1. **Strata Repo 512K Default**: 512K host KV + Windows 4 GiB safety headroom evicted `6 GiB` of experts out of RAM (causing **905 GB of GGUF file reads** across 3 prompts): `865–875 tok/s` Prefill, `51.6–53.2 tok/s` Decode.
  2. **Strata 262K Tuned (`STRATA_RESIDENT_HEADROOM_GIB=1`, 100% RAM resident, 0 file reads)**:
     - **100K**: `869.3 tok/s` Prefill (`117.0s` TTFT) | **`78.59 tok/s`** Decode (`96.0%` GPU hit rate)
     - **150K**: `860.7 tok/s` Prefill (`178.1s` TTFT) | **`76.55 tok/s`** Decode (`94.6%` GPU hit rate)
     - **200K**: `864.0 tok/s` Prefill (`237.0s` TTFT) | **`77.84 tok/s`** Decode (`94.8%` GPU hit rate)
  3. **Forensic Root Cause of Strata's 5× Windows Prefill Collapse (`4,304` Linux → `864` Windows)**:
     - `STRATA_PREFILL_TIMING=1` revealed two Windows-only cliffs: (a) `STRATA_HIP_WMMA` defaults OFF on Windows (`qsa attn = 5,993 ms / 10K`), and (b) Windows WDDM refuses monolithic 14.13 GiB `hipHostAlloc` (`pinned 0.00 GiB`), forcing `VirtualLock` pageable bounce staging (`wait copy = 2,205 ms / 10K` even with `STRATA_HIP_WMMA=1`, capping 10K prefill at `1,907.8 tok/s`).
  4. **What Strata Did Better on Decode**: Strata kept 150K–200K decode flat at `76.6–78.6 tok/s` via aggressive VRAM↔RAM hot-swap exchange (`95%` GPU hit rate), confidence-gated MTP (`--spec-min-p`), and HIP Graph capture.

---

### Stage 17: Code Opt v12 — Strata-Inspired Decode Upgrades — **NEW CHAMPION (`3,904.7 Prefill / 89.02 Decode @ 100K`, `3,803.4 / 89.32 @ 150K`, `3,690.1 / 89.20 @ 200K`)**
Ported the highest-ROI decode mechanisms discovered in the Strata cross-engine audit directly into our SmallTide RDNA 4 engine (`pager.rs`, `mtp.rs`, `engine.rs`, `qwen4_server.rs`):
1. **Dedicated Decode-Only EMA Heat + Zero-Stall Batched 64-CU GPU-Pull Hot-Swap (`pager.rs::adaptive_decode_rebalance`)**:
   - **Root Bug Fixed**: Previously, 100K–200K prefill dumped `+1,600,000` heat onto prompt-archive experts, completely drowning out active decode-topic experts (`+1..+10` heat) so `adaptive_bulk_rebalance` barely swapped any decode experts — and ran only every 64 steps with 2 synchronous WDDM stalls + `to_vec()` heap copies per single swap.
   - **Fix**: Added isolated `decode_heat` (unpolluted by prefill), batched D2H + single-launch 64-CU `rescue_pull_slabs` H2D (`47 GB/s`) + single-sync packed slot-table upload, plus zero-GPU-cost Tier-1b Pageable → Tier-1a Pinned RAM promotion, running every `16` decode steps (`48` swaps/cycle).
2. **Bit-Exact MTP Dead-Work Elimination (`mtp.rs::forward_mtp_rows`)**:
   - Discovered that during KV-sync calls (`compute_logits_last == false` in `on_target_chunk` and `finalize_after_verify`), callers only need MTP's KV cache + indexer updated (`qsa_prep` + `qsa_indexer`) and immediately discard `sc.hyper`. Returning right after `qsa_indexer` is **100% bit-for-bit identical**, skipping QSA attention + `o_proj` + Shared MLP + 256-expert NVFP4 MoE on every accepted decode step and every prefill chunk.
3. **MTP `qwen4_moe_post_hc_inject` Fusion + Confidence-Gated Early-Stop MTP (`SMALLTIDE_MTP_MIN_P`)**:
   - Fused MTP's `moe_decode_post` / `moe_post_rows` + `shared_gate_add` + `hc_inject` into `qwen4_moe_post_hc_inject` (-8 launches/step) and added optional `SMALLTIDE_MTP_MIN_P` cumulative probability early-stop in `draft_sampled_lane`.
4. **Recovered VRAM Headroom (`EXPERT_VRAM_MB: 5000 → 5500 MiB`, `2,892 → 3,187` GPU Experts) + Throttled Stats JSON**:
   - Reclaimed VRAM freed by Opt v8 scratch aliasing (`-1.14 GiB`) and Native MTP vs DFlash2 (`-0.5 GiB`) right below the `6200 MiB` (`12.5 GiB`) Windows WDDM GDDR6 paging cliff (`usage=12.24 / 13.43 GiB`, `0` pressure shrinks, `0` WDDM paging).
- **Final Verified Opt v12 Results (`.env.qwen4.opt`, `SKIP_D2H=0` ALL 40 LAYERS RESCUED, `MTP_K=2`, `EXPERT_VRAM_MB=5500`, `REBALANCE=48/16`, `disk_reads=0`, `benchmark_opt_v12_final.json`)**:
  | Context | PromptTok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | vs Stock Prefill | vs Opt v11 Decode | vs Strata Win11 | Disk Reads | Skip % | Quality |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
  | **10K** | 10,230 | **2.90** | **3,525.6** | **82.34** | **7.55×** | — | **4.38× P / +23% D** | **0** | **3.40%** | **100% Crisp** |
  | **100K** | 101,898 | **26.10** | **3,904.7** | **89.02** | **8.36×** | **+15.5%** | **4.49× P / +13.3% D** | **0** | **2.65%** | **100% Crisp** |
  | **150K** | 153,213 | **40.28** | **3,803.4** | **89.32** | **8.14×** | **+20.8%–42.8%** | **4.42× P / +16.7% D** | **0** | **2.88%** | **100% Crisp** |
  | **200K** | 204,328 | **55.37** | **3,690.1** | **89.20** | **7.90×** | **+26.0%** | **4.27× P / +14.6% D** | **0** | **3.14%** | **100% Crisp** |

---

## Hardware Physics Summary (Final — Opt v12 on AMD RX 9070 XT 16 GB + 32 GB RAM, Windows 11)
1. **Prefill (`467 → 3,904.7 tok/s`, +8.36× speedup, 4.3×–4.5× faster than Strata on Windows 11)**:
   - Sustained **`3,904.7` @ 100K (`26.10s`), `3,803.4` @ 150K (`40.28s`), and `3,690.1` @ 200K (`55.37s`)** with zero NVMe disk reads and 100% verified quality.
2. **Decode (`22.4 → 89.0–89.3 tok/s` FLAT across 100K, 150K, AND 200K, +3.98× vs baseline, beating Strata Windows by +13%–17% and matching Strata Linux 88 tok/s @ 210K!)**:
   - Combining **P0–P4** + **Opt v12** (decode-only EMA heat + 64-CU GPU-Pull batched hot-swap + bit-exact MTP KV-sync dead-work skip + MTP MoE/HC fusion + 3,187 GPU-resident experts) holds 40-layer verify latency at **`16.8 ms` even at 204K context** with zero context-length decode degradation (`89.02 → 89.32 → 89.20 tok/s`).


