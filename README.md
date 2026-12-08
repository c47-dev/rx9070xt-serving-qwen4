# Serving Qwen4-35B-A3B at 200K Context on AMD RX 9070 XT 16 GB (Windows 11, ROCm HIP)

![AMD RX 9070 XT](https://img.shields.io/badge/GPU-AMD_RX_9070_XT_16GB_(RDNA_4_gfx1201)-ED1C24?style=flat-square&logo=amd)
![Platform](https://img.shields.io/badge/OS-Windows_11_ROCm_HIP-0078D6?style=flat-square&logo=windows)
![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B--NVFP4-7C3AED?style=flat-square)
![Prefill](https://img.shields.io/badge/Prefill@100K--200K-3%2C690--3%2C905_tok%2Fs-10B981?style=flat-square)
![Decode](https://img.shields.io/badge/Decode@100K--200K-89.0--89.3_tok%2Fs-F59E0B?style=flat-square)

**Key Findings & Headlines:** Running a 35-billion-parameter Mixture-of-Experts LLM (**`Qwen4-35B-A3B-NVFP4`**, 256 experts × 40 layers, 16.9 GiB expert weights) at **200,000-token long context** on a single consumer **AMD Radeon RX 9070 XT (16 GB VRAM, RDNA 4 `gfx1201`) + 32 GB RAM** under **Windows 11** achieves **3,904.7 tok/s Prefill (`26.1s` TTFT) and 89.02 tok/s Decode at 100K**, **3,803.4 tok/s Prefill and 89.32 tok/s Decode at 150K**, and **3,690.1 tok/s Prefill (`55.4s` TTFT) and 89.20 tok/s Decode at 200K** — with **all 40 MoE layers rescued (`SKIP_D2H=0`), zero NVMe disk reads, and 100% crisp output**. Compared to stock SmallTide (`467 tok/s` prefill / `22.4 tok/s` decode), this custom RDNA 4 HIP + Rust fork (**Opt v12**) delivers an **8.36× Prefill speedup** and **3.98× Decode speedup**; tested head-to-head on the exact same Windows 11 RX 9070 XT hardware against **Strata v0.1.76** (Unsloth `UD-Q4_K_XL` GGUF + MTP), Opt v12 is **4.3×–4.5× faster on Prefill** (`3,690–3,905` vs `861–869 tok/s`) and **13%–17% faster on Decode** (`89.0–89.3` vs `76.6–78.6 tok/s`), matching Linux ROCm 7.2.4 decode throughput (`88 tok/s` @ 210K) natively on Windows 11 WDDM.

> Built for local AI developers, coding-agent builders, and AMD RDNA 4 / ROCm HIP enthusiasts who want datacenter-grade **200K-context local LLM serving** on a **16 GB consumer AMD GPU** without dual-booting Linux or sacrificing response quality. Based on [`raspy135/SmallTide`](https://github.com/raspy135/SmallTide) (`v0.3.2`) with custom RDNA 4 `gfx1201` WMMA HIP kernels, zero-WDDM PCIe 5.0 GPU-Pull, Native Qwen4 MTP speculative decoding, and Strata-inspired adaptive VRAM↔RAM hot-swap paging — complete with reproducible benchmarks, raw JSON logs, configs, and a clean unified patch.

---

## Head-to-Head Engine Comparison (Same RX 9070 XT 16 GB + 32 GB RAM Box)

All local Windows 11 runs were benchmarked cold (`cached_tokens=0`, `256` output tokens, `temp=0.6`, identical seeded long-context prompts).

| Engine / Configuration | OS & Quant | 10K (Prefill / Decode) | 100K (Prefill / Decode) | 150K (Prefill / Decode) | 200K (Prefill / Decode) | Disk Reads |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **SmallTide Opt v12 (This Repo)** 🏆 | Win 11 · NVFP4 · MTP `K=2` | **3,525.6 / 82.34** | **3,904.7 / 89.02** | **3,803.4 / 89.32** | **3,690.1 / 89.20** | **0** |
| SmallTide Opt v11 (P0–P4) | Win 11 · NVFP4 · MTP `K=2` | — | 3,861.4 / 77.09 | 3,808.7 / 62.55* | 3,709.4 / 70.81 | 0 |
| Strata v0.1.76 (262K Tuned, 100% RAM) | Win 11 · UD-Q4_K_XL · MTP `K=3` | 805.4 / 66.92 | 869.3 / 78.59 | 860.7 / 76.55 | 864.0 / 77.84 | 0 |
| Strata v0.1.76 (`STRATA_HIP_WMMA=1`) | Win 11 · UD-Q4_K_XL · MTP `K=3` | 1,893.7 / 66.88 | — | — | — | 0 |
| Strata v0.1.76 (512K Repo Default) | Win 11 · UD-Q4_K_XL · MTP `K=3` | *(16K)* 628.2 / 45.08 | *(162K)* 875.2 / 53.19 | *(244K)* 864.9 / 51.62 | — | 905 GB |
| Stock SmallTide v0.3.2 Baseline | Win 11 · NVFP4 · DFlash2 | — | — | 467.0 / ~22.4 | — | High |
| *Strata v0.1.74.1 Reference ([AmadeoMartell](https://github.com/AmadeoMartell/rx9070-local-llm-benchmarks))* | *Ubuntu ROCm 7.2.4 · UD-Q4_K_XL* | *(8–32K)* 4,126–4,317 / 95–98 | *(120K)* 4,304 / 92 | — | *(210K)* 4,064 / 88 | *0* |

---

## Optimization Progression (Opt v1 → Opt v12, 100K–200K Context)

| Milestone | Drafter | 100K TTFT / Prefill / Decode | 150K TTFT / Prefill / Decode | 200K TTFT / Prefill / Decode | Skip % | Disk Reads |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| Stock Baseline (`v0.3.2`) | DFlash2 `len=6` | — | ~328s / 467 / ~22.4 | — | — | High |
| Opt v5 (WMMA QSA + Overlap) | DFlash2 `len=6` | 51.3s / 1,988 / 26.8 | 77.7s / 1,970 / 25.5 | 106.5s / 1,919 / 21.8 | 2.6–2.9% | 0 |
| Opt v9 (WY GDN + Arena 2048) | DFlash2 `len=6` | 29.4s / 3,465 / 33.4 | 44.5s / 3,440 / 36.1 | 60.6s / 3,374 / 30.9 | 2.9–3.2% | 0 |
| Opt v10c (P0 Mailbox + 64-CU GPU-Pull) | DFlash2 `len=6` | 28.4s / 3,594 / 66.0 | 43.0s / 3,564 / 66.3 | 58.6s / 3,485 / 52.0 | 3.1–3.4% | 0 |
| Opt v11 (P0–P4 Full Stack) | MTP `K=2` | 26.4s / 3,861 / 77.1 | 40.2s / 3,809 / 62.6* | 55.1s / 3,709 / 70.8 | 2.9–3.3% | 0 |
| **Opt v12 (Strata-Inspired Decode)** 🏆 | **MTP `K=2`** | **26.1s / 3,904.7 / 89.02** | **40.3s / 3,803.4 / 89.32** | **55.4s / 3,690.1 / 89.20** | **2.65–3.14%** | **0** |

---

## Hardware & Test Environment

| Component | Specification |
| :--- | :--- |
| **GPU** | AMD Radeon RX 9070 XT 16 GB GDDR6 (RDNA 4 `gfx1201`, 64 CUs, 64 MB Infinity Cache, PCIe 5.0 x16) |
| **System RAM** | 32 GB DDR5 (11.65 GiB Tier-1 Expert Pool: 4.5 GiB chunked host-mapped pinned + 7.15 GiB pageable, 0 NVMe reads) |
| **OS & Driver** | Windows 11 x64 · AMD Adrenalin `32.0.31044.16` (`amdhip64_7.dll`) |
| **Build Stack** | Rust `cargo --release` (`-C link-self-contained=yes`) + ROCm SDK `hipcc` (`--offload-arch=gfx1201`) + LLVM-MinGW |
| **Model** | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (built-in Native MTP head; optional `RadixArk/Qwen4-35B-A3B-Dflash2`) |

---

## Repository Structure

```text
rx9070xt-serving-qwen4/
├── README.md                                  # Headlines, cross-engine showdown, and quickstart
├── configs/
│   ├── .env.qwen4.opt.example                 # Champion Opt v12 config (MTP K=2, SKIP_D2H=0, 5500 MiB VRAM, 200K KV)
│   └── .env.qwen4.dflash2.example             # Alternative DFlash2 config (len=6, Opt v10c)
├── docs/
│   ├── OPTIMIZATION_LOG.md                    # Complete Stage 1–17 engineering log (wins, profilers, and dead ends)
│   ├── ARCHITECTURE_ANALYSIS.md               # Deep audit: SmallTide vs vLLM/llama.cpp/Strata & Windows WDDM physics
│   └── STARTUP_GUIDE.md                       # Setup, OpenAI API usage, mode switching, and Windows ROCm build guide
├── benchmarks/
│   ├── bench_context.mjs                      # Reproducible 10K–200K cold-context benchmark harness
│   ├── SUMMARY.md                             # Consolidated tables: Opt v1–v12, Strata showdown, P4 9-way shootout
│   └── results/                               # All 51 raw verified benchmark JSON files
├── patches/
│   └── smalltide_v0.3.2_rdna4_opt_v12.patch   # Clean 7,207-line unified diff against raspy135/SmallTide@b2b72ec
└── SmallTide/                                 # Complete buildable Rust + RDNA 4 HIP source tree (no binaries/models)
```

---

## Quickstart & Reproducible Benchmarks

See [docs/STARTUP_GUIDE.md](docs/STARTUP_GUIDE.md) for the complete Windows ROCm + Rust setup.

1. Copy [`configs/.env.qwen4.opt.example`](configs/.env.qwen4.opt.example) to `SmallTide/.env.qwen4.opt` and download `RadixArk/Qwen4-35B-A3B-NVFP4` into `SmallTide/models/`.
2. Build the release binary (`cargo build --release -p smalltide-cli` with ROCm SDK `hipcc` + LLVM-MinGW).
3. Launch the OpenAI-compatible server on `http://127.0.0.1:8000`:
   ```powershell
   cd SmallTide
   .\smalltide.cmd serve .env.qwen4.opt
   ```
4. Reproduce the 10K / 100K / 150K / 200K long-context benchmark:
   ```powershell
   $env:BENCH_TARGETS="10240,102400,153600,204800"
   $env:BENCH_OSL="256"
   $env:BENCH_OUT="benchmark_opt_v12.json"
   node benchmarks/bench_context.mjs
   ```

---

## Deep-Dive Documentation

- **Full Engineering Timeline (Stages 1–17, Wins & Rejected Ideas):** [docs/OPTIMIZATION_LOG.md](docs/OPTIMIZATION_LOG.md)
- **Architecture & Windows WDDM Physics Audit:** [docs/ARCHITECTURE_ANALYSIS.md](docs/ARCHITECTURE_ANALYSIS.md)
- **Complete Benchmark Tables, Profilers & 9-Way Drafter Shootout:** [benchmarks/SUMMARY.md](benchmarks/SUMMARY.md)
- **Startup, Tuning & Source Rebuild Guide:** [docs/STARTUP_GUIDE.md](docs/STARTUP_GUIDE.md)
