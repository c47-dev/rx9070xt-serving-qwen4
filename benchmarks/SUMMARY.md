# Benchmark Summary — Qwen4-35B-A3B-NVFP4 on AMD RX 9070 XT 16 GB (Windows 11)

All benchmarks were executed with [`bench_context.mjs`](bench_context.mjs) (`256` output tokens, `temp=0.6`, `top_p=0.95`, `top_k=20`, synthetic telemetry log prompt + essay instruction) on **AMD RX 9070 XT 16 GB + 32 GB RAM**. Raw JSON files are archived in [`results/`](results/).

---

## 1. End-to-End Progression Across 100K / 150K / 200K Context (`SKIP_D2H=0`, All 40 Layers Rescued)

| Stage / Build | Drafter | 100K Prefill | 100K Decode | 150K Prefill | 150K Decode | 200K Prefill | 200K Decode | Skip % | Disk Reads | Quality | Raw File |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Stock Baseline (v0.3.2) | DFlash2 `len=6` | ~467 | ~22.4 | 467.0 | ~22.4 | — | — | — | High | OK | `benchmark_results.json` |
| Opt v2 (Prefill Chunk 1024 + Pinned Fix) | DFlash2 `len=6` | 1,455.0 | 25.1 | 1,430.0 | 24.4 | — | — | ~2.8% | 0 | Crisp | `benchmark_opt_v2_100k_150k.json` |
| Opt v5 (WMMA QSA + Prefill Overlap) | DFlash2 `len=6` | 1,988.3 | 26.8 | 1,970.4 | 25.5 | 1,919.1 | 21.8 | 2.6–2.9% | 0 | Crisp | `benchmark_opt_v5_verified.json` |
| Opt v9 (WY GDN + Arena 2048 + Race Fix + Zero-Fence) | DFlash2 `len=6` | 3,464.9 | 33.40 | 3,440.0 | 36.12 | 3,374.2 | 30.85 | 2.90–3.19% | 0 | 100% Crisp | `benchmark_opt_v9_final.json` |
| Opt v10c Ultra-Lossless (`pin=0.08, t=0.12, decay=0.72`) | DFlash2 `len=6` | 3,518.9 | 48.92 | 3,517.6 | 52.62 | 3,440.2 | 45.60 | 2.81–3.26% | 0 | 100% Crisp | `benchmark_opt_v10_final.json` |
| Opt v10c Balanced (`pin=0.10, t=0.14, decay=0.72`) | DFlash2 `len=6` | 3,594.1 | 66.01 | 3,563.9 | 66.25 | 3,484.6 | 51.98 | 3.05–3.38% | 0 | 100% Crisp | `benchmark_opt_v10c_decay072_full.json` |
| Opt v10c + P4 Champion | **MTP `K=2`** | 3,461.2 | **78.97** | 3,414.7 | **73.91** | 3,336.1 | 64.71 | 3.28–3.55% | 0 | 100% Crisp | `benchmark_p4_mtp_k2_full.json` |
| Opt v11 (P0+P1+P2+P3+P4) | **MTP `K=2`** | 3,861.4 | 77.09 | 3,808.7 | 62.55* *(~74 EN)* | 3,709.4 | 70.81 | 2.91–3.26% | 0 | 100% Crisp | `benchmark_opt_v11_p0_p4_final.json` |
| **Opt v12 Champion (Strata-Inspired Decode)** | **MTP `K=2`** | **3,904.7** | **89.02** | **3,803.4** | **89.32** | **3,690.1** | **89.20** | **2.65–3.14%** | **0** | **100% Crisp** | `benchmark_opt_v12_final.json` |

*\*Note: On the Opt v11 150K run the model switched mid-essay into Chinese prose (slightly lower speculative acceptance); Opt v12 holds **89.0–89.3 tok/s flat** across 100K, 150K, and 200K with 0 disk reads.*

---

## 1b. Cross-Engine Showdown: SmallTide Opt v12 vs Strata v0.1.76 (Same RX 9070 XT 16 GB + 32 GB RAM Box)

| Engine & Config | OS / Quant | 10K (P / D) | 100K (P / D) | 150K (P / D) | 200K (P / D) | Disk Reads | Raw File |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **SmallTide Opt v12 (This Repo)** 🏆 | Win 11 / NVFP4 | **3,525.6 / 82.34** | **3,904.7 / 89.02** | **3,803.4 / 89.32** | **3,690.1 / 89.20** | **0** | `benchmark_opt_v12_final.json` |
| Strata v0.1.76 (262K Tuned, `MMQ=0`) | Win 11 / UD-Q4_K_XL | 805.4 / 66.92 | 869.3 / 78.59 | 860.7 / 76.55 | 864.0 / 77.84 | 0 | `bench_strata_262k_t06.json` |
| Strata v0.1.76 (`STRATA_HIP_WMMA=1`) | Win 11 / UD-Q4_K_XL | 1,893.7 / 66.88 | — | — | — | 0 | `bench_strata_wmma_10k_t06.json` |
| Strata v0.1.76 (Repo 512K Default) | Win 11 / UD-Q4_K_XL | *(16K)* 628.2 / 45.08 | *(162K)* 875.2 / 53.19 | *(244K)* 864.9 / 51.62 | — | 905 GB | `bench_strata_512k_t06.json` |
| *Strata v0.1.74.1 Reference (AmadeoMartell)* | *Ubuntu ROCm 7.2.4 / UD-Q4_K_XL* | *(8–32K)* 4,126–4,317 / 95–98 | *(120K)* 4,304 / 92 | — | *(210K)* 4,064 / 88 | *0* | *External ref* |

---

## 2. P4 Drafter Shootout (10K Context, Opt v10c `SKIP_D2H=0`, `pin=0.10, t=0.14, decay=0.72`)

| Case | Drafter | Verify Rows | 10K Prefill (tok/s) | 10K Decode (tok/s) | Out Tokens | Skip % | VRAM Hit % | Quality | Raw File |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`mtp_k2`** 🏆 | Native MTP (`K=2`) | `3` | 3,277.4 | **83.02** | 256 | **3.72%** | **79.4%** | **100% Crisp** | `p4_mtp_k2.json` |
| `mtp_k1` | Native MTP (`K=1`) | `2` | 3,244.6 | 79.24 | 256 | 3.53% | 79.6% | 100% Crisp | `p4_mtp_k1.json` |
| `dflash2_len3` | DFlash2 (`len=3`) | `4` | 3,309.2 | 70.08 | 256 | 4.60% | 77.4% | 100% Crisp | `p4_dflash2_len3.json` |
| `dflash2_len2` | DFlash2 (`len=2`) | `3` | 3,358.1 | 68.94 | 256 | 4.44% | 77.5% | 100% Crisp | `p4_dflash2_len2.json` |
| `mtp_k3` | Native MTP (`K=3`) | `4` | 3,184.7 | 60.91 | 256 | 4.14% | 79.1% | 100% Crisp | `p4_mtp_k3.json` |
| `dflash2_len6` | DFlash2 (`len=6`) | `7` | 3,351.7 | 53.88 | 256 | 6.08% | 76.3% | 100% Crisp | `p4_dflash2_len6.json` |
| `dflash2_len4` | DFlash2 (`len=4`) | `5` | 3,247.7 | 51.45 | 60 (EOS) | 3.86% | 78.2% | 100% Crisp | `p4_dflash2_len4.json` |
| `mtp_k4` | Native MTP (`K=4`) | `5` | 3,232.8 | 50.69 | 256 | 4.57% | 78.9% | 100% Crisp | `p4_mtp_k4.json` |
| `mtp_k5` | Native MTP (`K=5`) | `6` | 3,179.0 | 48.04 | 256 | 5.03% | 78.5% | 100% Crisp | `p4_mtp_k5.json` |

---

## 3. Microsecond Decode Pass Breakdown (`SMALLTIDE_MAILBOX_DIAG=1`, 40 Layers Rescued)

| Configuration | Rows | Total / Pass | `gpu_wait` (GPU + Pull) | `dma_sub` (Pageable CPU) | `dma_wait` (WDDM SDMA) | Slabs Pulled (`pin + page`) | Effective PCIe BW |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 Mailbox (`copy_stream` SDMA, `decay=1.0`) | 7 | 63.3 ms | 17.5 ms | 4.3 ms | **41.3 ms** | 399 (`351 + 48`) | 16.3 GB/s (WDDM-bound) |
| P0 + **64-CU GPU-Pull** (`decay=1.0`) | 7 | 41.6 ms | 33.9 ms | 7.4 ms | **0.0 ms** | 459 (`400 + 59`) | **46.1 GB/s** |
| P0 + **64-CU GPU-Pull** + `decay=0.72` (DFlash2) | 7 | 28.1 ms | 23.1 ms | 4.9 ms | **0.0 ms** | 168 (`119 + 49`) | **47.8 GB/s** |
| **P0 + P1 + P2 + P4 (`mtp_k=2`, `grouped` WMMA2)** | **3** | **16.5 ms** | **13.6–14.0 ms** | **2.5–3.3 ms** | **0.0 ms** | **123–136** | **47+ GB/s** |
| *Counter-test: `SMALLTIDE_QWEN4_MOE_VERIFY=rows`* | 3 | 20.8 ms | 16.6 ms | 4.1 ms | 0.0 ms | 165 | Slower by +2.7 ms GPU |

---

## 4. Prefill Profiler Breakdown (`rows=2048`, `SMALLTIDE_QWEN4_PROFILE=1`)

| Sub-block (40 Layers / 2048 Tokens) | Opt v7b–v9 (ms) | **Opt v11 P3 (ms)** | Delta | Speedup Driver |
| :--- | ---: | ---: | ---: | :--- |
| `qsa_attn` (10 QSA layers) | 98.0 | **62.0–65.0** | **-34.0 ms (-35%)** | P3b 2-Row Exact Sparse Union (`≤32 KB` LDS, 100% WMMA) |
| `gdn_proj` (30 GDN layers) | 86.1 | **69.3–70.0** | **-16.5 ms (-19%)** | P3a 15 KB LDS-Tiled `64M×128N` FP8 WMMA GEMM |
| `moe` (40 MoE layers + PCIe) | 186.5 | **170.6** | **-15.9 ms (-8.5%)** | P1 lock-free dispatch + mapped pinned RAM |
| `qsa_proj` (10 QSA layers) | 28.7 | **24.2** | **-4.5 ms (-16%)** | P3a LDS-Tiled FP8 WMMA GEMM |
| `hc` (40 HC blocks) | 70.8 | **68.6** | -2.2 ms | P3a + P2b |
| `sh_rtr` (40 Shared + Router) | 25.5 | **24.2** | -1.3 ms | P3a LDS-Tiled FP8 WMMA GEMM |
| `gdn_core` (30 GDN layers) | 41.2 | **40.1** | -1.1 ms | Already Chunkwise WY WMMA (`C=32`) |
| `qsa_idx` (10 QSA indexers) | 16.4 | **15.8** | -0.6 ms | Already 4 KB LDS 256-group WMMA |
| `inj` (40 HC injects) | 30.9 | **29.6** | -1.3 ms | P1 lock-free dispatch |
| **Total per 2048 Tokens (Profiler ON)** | **584.1 ms** *(3,506 t/s)* | **508.1 ms** *(**4,030 t/s**)* | **-76.0 ms (+15.0%)** | **3,861 tok/s sustained @ 100K / 3,709 @ 200K** |
