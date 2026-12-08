# Qwen4-35B-A3B-NVFP4 on AMD RX 9070 XT (16 GB VRAM) — Custom SmallTide RDNA 4 Engine (Opt v11)

End-to-end engineering research, custom ROCm HIP / RDNA 4 (`gfx1201`) kernel development, Windows WDDM runtime optimization, and 100K–200K context benchmarks for serving **`RadixArk/Qwen4-35B-A3B-NVFP4`** (35B MoE, 3B active, 256 experts/layer × 40 layers = 16.91 GiB experts) on a consumer **AMD Radeon RX 9070 XT 16 GB VRAM + 32 GB System RAM** Windows 11 PC.

Built on top of [`raspy135/SmallTide`](https://github.com/raspy135/SmallTide) (`v0.3.2`, commit `b2b72ec`) with **Opt v1–v11** (`+3,800+` lines of custom RDNA 4 HIP kernels & Rust runtime optimizations).

---

## Headline Results (100K / 150K / 200K Context, All 40 Layers Rescued `SKIP_D2H=0`, Zero Disk Reads, 100% Verified Quality)

| Milestone | Context | Prompt Tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Skip % | Disk Reads | Output Quality |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Stock Baseline (v0.3.2 default) | 150K | ~153K | ~328s | 467.0 | ~22.4 | — | High | Coherent |
| Opt v5 (WMMA QSA + Prefill Overlap) | 100K / 150K / 200K | 102K–204K | 51.3 / 77.7 / 106.5 | 1,988 / 1,970 / 1,919 | 26.8 / 25.5 / 21.8 | 2.6–2.9% | 0 | 100% Crisp |
| Opt v9 (Chunkwise WY GDN + Arena 2048 + Race Fix) | 100K / 150K / 200K | 102K–204K | 29.4 / 44.5 / 60.6 | 3,465 / 3,440 / 3,374 | 33.4 / 36.1 / 30.9 | 2.9–3.2% | 0 | 100% Crisp |
| Opt v10c (P0 GPU Mailbox + 64-CU GPU-Pull + DFlash2) | 100K / 150K / 200K | 102K–204K | 28.4 / 43.0 / 58.6 | 3,594 / 3,564 / 3,485 | 66.0 / 66.3 / 52.0 | 3.1–3.4% | 0 | 100% Crisp |
| Opt v10c + P4 (Native Qwen4 MTP `K=2`) | 100K / 150K / 200K | 102K–204K | 29.5 / 44.8 / 61.3 | 3,461 / 3,415 / 3,336 | **79.0** / **73.9** / 64.7 | 3.3–3.6% | 0 | 100% Crisp |
| **Opt v11 Champion (P0 + P1 + P2 + P3 + P4)** | **100K** | **101,969** | **26.41s** | **3,861.4** | **77.09** | **2.91%** | **0** | **100% Crisp** |
| **Opt v11 Champion (P0 + P1 + P2 + P3 + P4)** | **150K** | **153,088** | **40.19s** | **3,808.7** | **62.55*** *(~74 EN)* | **3.26%** | **0** | **100% Crisp** |
| **Opt v11 Champion (P0 + P1 + P2 + P3 + P4)** | **200K** | **204,344** | **55.09s** | **3,709.4** | **70.81** | **3.24%** | **0** | **100% Crisp** |

- **Prefill Speedup**: `467 → 3,861.4 tok/s` (**8.27× faster**, beating the 3,500 tok/s goal across 100K, 150K, AND 200K).
- **Lossless 200K Decode Speedup**: `~22.4 → 70.81 tok/s` (**3.16× faster**, peaking at **83.02 tok/s** on 10K with all 40 layers rescued).

---

## Hardware & Environment

| Component | Specification |
| :--- | :--- |
| **GPU** | AMD Radeon RX 9070 XT 16 GB GDDR6 (RDNA 4, `gfx1201`, 64 CUs, 64 MB Infinity Cache, PCIe 5.0 x16) |
| **System RAM** | 32 GB DDR5 (12.14 GiB Tier-1 Expert Pool: 4.6 GiB host-mapped pinned + 7.5 GiB pageable, 0 NVMe reads) |
| **OS / Driver** | Windows 11 x64, AMD Adrenalin `32.0.31044.16` (`amdhip64_7.dll`) |
| **Toolchain** | Rust `cargo --release` (`-C link-self-contained=yes`) + ROCm SDK `hipcc` (`--offload-arch=gfx1201`) + LLVM-MinGW |
| **Models** | `RadixArk/Qwen4-35B-A3B-NVFP4` (with built-in Native MTP head) + optional `RadixArk/Qwen4-35B-A3B-Dflash2` |

---

## Summary of Key Engineering Breakthroughs (Opt v1 → v11)

1. **P0 — GPU-Autonomous Rescue Mailbox + 64-CU Zero-WDDM GPU-Pull (`Opt v10c`)**:
   - Ported coherent host-mapped mailbox signaling (`smalltide_rescue_write_route` + `smalltide_rescue_wait_and_patch`) into Qwen4, submitting all 40 layers + `lm_head` in **one single WDDM batch**.
   - Discovered and bypassed a hidden Windows WDDM `copy_stream` SDMA floor (`~0.85 ms/layer` = `37–41 ms/pass`) by mapping all 4.6 GiB of Tier-1a pinned RAM via `alloc_host_mapped` and launching a 64-CU **`smalltide_rescue_pull_slabs`** kernel on `compute_stream`. Achieved **`dma_wait = 0.0 ms`** and **46.1–47.8 GB/s** sustained PCIe 5.0 transfers (~3× faster than WDDM SDMA) while landing slabs hot in L3 Infinity Cache.
   - Added **Speculative Row-Decay (`SMALLTIDE_DECODE_ROW_DECAY=0.72`)**: keeps Row 0 (committed token) at `1.00×` full precision while geometrically decaying speculative draft rows `r >= 1`.
2. **P4 — Native Qwen4 MTP (`K=2`) vs DFlash2 Shootout**:
   - Benchmarked 9 drafter configs (`mtp_k=1..5` vs `dflash2 len=2,3,4,6`). **`SMALLTIDE_DRAFTER=mtp`, `SMALLTIDE_MTP_K=2`** won decisively (`83.02 tok/s` @ 10K, `78.97` @ 100K, `70.81` @ 200K) because `rows=3` halves unique MoE misses over PCIe compared to `dflash2 len=6` (`rows=7`).
3. **P1 — Lock-Free Backend Dispatch & 81→3 Batched Speculative Rollback (`Opt v11`)**:
   - Replaced `Mutex<HashMap<u64, ...>>` handle tables in `HipBackend` with O(1) direct-indexed `RwLock<Vec<Option<...>>>`, eliminated per-launch `kernel_timer.lock()` and `Instant::now()` syscalls, and cached 14 hot-path env vars in `HotEnvFlags`.
   - Added `smalltide_qwen4_gdn_rollback_batch_f32` (30 GDN layers in 1 launch) and `smalltide_qwen4_qsa_rollback_batch_f32` (10 QSA layers in 1 launch), collapsing **81 rollback launches → 3 launches** with 0 extra VRAM.
4. **P2 — Decode Kernel Fusion (`Opt v11`)**:
   - Added **`smalltide_qwen4_moe_post_hc_inject_f32`** (fuses `moe_post_rows` + `shared_gate_add` + `hc_inject` + next `hc_norm`, eliminating 40 launches/step and 100% of `sc.block_out` DRAM traffic) and low-VGPR 4 KB LDS `hc_up_mix_reduce` (`rows <= 4`), pushing a full 40-layer verified decode pass down to **`16.5 ms`** (`13.6 ms` GPU + 230 MB PCIe pull).
5. **P3 — Prefill Kernel Upgrades (`Opt v7–v8` + `Opt v11`)**:
   - **Chunkwise Parallel WY-Representation WMMA GDN (`C=32`)** (`gdn_core`: `39.9 → 20.6 ms / 1024 tok`) + **Scratch Arena Aliasing** unlocking `PREFILL_CHUNK=2048` in `0.96 GiB` VRAM + **upstream out-of-place `gdn_conv1d_silu_prefill` GPU race fix**.
   - **P3a (`smalltide_gemm_fp8_rows_wmma_x16_lds`)**: 4-warp 15 KB LDS-tiled `64M×128N` FP8 WMMA GEMM (`gdn_proj`: `86.1 → 69.3 ms`, `-19%`).
   - **P3b (`smalltide_qwen4_qsa_attn_2row_f32`)**: Standalone ≤32 KB LDS **2-Row Exact Sparse Union QSA Attention** utilizing 100% of RDNA 4 `16×16×16` WMMA with 0 extra VGPRs (`qsa_attn`: `98.0 → 62.0 ms`, `-35%`).

---

## Repository Structure

```text
llm-serving/
├── README.md                                  # This overview
├── configs/
│   ├── .env.qwen4.opt.example                 # Champion Opt v11 config (MTP K=2, SKIP_D2H=0, 200K KV)
│   └── .env.qwen4.dflash2.example             # Alternative DFlash2 config (len=6, Opt v10c)
├── docs/
│   ├── OPTIMIZATION_LOG.md                    # Complete chronological Stage 1–15 log (wins + rejected experiments)
│   ├── ARCHITECTURE_ANALYSIS.md               # Deep architectural audit: SmallTide internals, WDDM physics, P0–P4 design
│   └── STARTUP_GUIDE.md                       # Startup, OpenAI API, mode switching, and Windows ROCm rebuild guide
├── benchmarks/
│   ├── bench_context.mjs                      # Reproducible 1K–200K context benchmark harness
│   ├── SUMMARY.md                             # Consolidated tables: Opt v1–v11, P4 9-way shootout, profiler breakdowns
│   └── results/                               # All 46 raw verified benchmark JSON files
├── patches/
│   └── smalltide_v0.3.2_rdna4_opt_v11.patch   # Clean 6,583-line git diff against raspy135/SmallTide@b2b72ec
└── SmallTide/                                 # Complete buildable Rust + HIP source tree (no binaries/models)
```

---

## Quickstart & Build

See [docs/STARTUP_GUIDE.md](docs/STARTUP_GUIDE.md) for full instructions. In brief:

1. Copy `configs/.env.qwen4.opt.example` to `SmallTide/.env.qwen4.opt` and place `Qwen4-35B-A3B-NVFP4` under `SmallTide/models/`.
2. Build `smalltide-cli.exe` with ROCm SDK + LLVM-MinGW + Rust (`cargo build --release -p smalltide-cli`).
3. Start the server: `cd SmallTide && .\smalltide.cmd serve .env.qwen4.opt` (OpenAI-compatible API on `http://127.0.0.1:8000`).
4. Run 100K/150K/200K benchmark:
   ```powershell
   $env:BENCH_TARGETS="102400,153600,204800"; $env:BENCH_OSL="256"; node benchmarks/bench_context.mjs
   ```
