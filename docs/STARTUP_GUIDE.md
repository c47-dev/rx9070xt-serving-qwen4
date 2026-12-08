# SmallTide Qwen4-35B-A3B Self-Startup Guide (RX 9070 XT 16GB + 32GB RAM)

## 1. Versions Installed
- **SmallTide Base**: `v0.3.2` (`git` commit `b2b72ec`, `v0.3.2-1-gb2b72ec`) + **Custom Opt v9** local patches (RDNA 4 `gfx1201` WMMA QSA Attention/Indexer, Chunkwise Parallel WMMA GDN, Fused Prefill HC, Scratch Arena Aliasing, Out-of-place `gdn_conv1d_silu` race fix, 4-Tier Pinned/Pageable RAM Pager, Single-Stream Zero-Fence Spin-Poll Decode).
- **Original Stock Binary Backup**: `c:\Users\user\Documents\llm-server\SmallTide\smalltide-cli.orig.exe`
- **Main Model**: `RadixArk/Qwen4-35B-A3B-NVFP4` (packed `experts_nvfp4.stide` = 16.91 GiB + FP8 dense weights)
- **Speculative Drafter**: `RadixArk/Qwen4-35B-A3B-Dflash2` (5L FP8 drafter)
- **GPU / Driver**: AMD Radeon RX 9070 XT 16GB (`gfx1201`, RDNA 4), Adrenalin `32.0.31044.16` (`amdhip64_7.dll`)
- **Local HIP Compiler Toolchain**: TheRock Windows `gfx120X` ROCm SDK (`hipcc.exe`) + Rust `1.100.1` (`stable-x86_64-pc-windows-gnu`) + LLVM-MinGW MSVCRT

---

## 2. Folder Directory Layout

```text
c:\Users\user\Documents\llm-server\
├── README_STARTUP.md                  # This startup guide
├── OPTIMIZATION_LOG.md                # Full optimization log (Stage 0 -> Stage 12)
├── bench_context.mjs                  # Long-context benchmark script (100K / 150K / 200K)
├── benchmark_opt_v9_final.json        # Final verified 100K/150K/200K benchmark result
├── rocm-sdk\                          # Portable TheRock Windows gfx1201 HIP compiler (for rebuilds)
└── SmallTide\                         # Main SmallTide repo & runtime
    ├── smalltide.cmd                  # Launcher wrapper
    ├── smalltide-cli.exe              # Active compiled Opt v9 binary
    ├── smalltide-cli.orig.exe         # Backup of original v0.3.2 release binary
    ├── .env.qwen4.opt                 # Active optimized config (200K, 100% crisp quality)
    ├── .env.qwen4.tuned               # Stock v0.3.2 tuned config (reference)
    ├── .env.qwen4                     # Stock v0.3.2 baseline config (reference)
    └── models\
        ├── Qwen4-35B-A3B-NVFP4\       # Main model + experts_nvfp4.stide + tide_priors.json
        └── Qwen4-35B-A3B-Dflash2\     # DFlash2 speculative drafter weights
```

---

## 3. Start the Server Yourself

Open **PowerShell** (or **Command Prompt**) and run:

```powershell
cd C:\Users\user\Documents\llm-server\SmallTide
.\smalltide.cmd serve .env.qwen4.opt
```

Wait ~12 seconds until you see:
```text
[qwen4-server] Listening on http://127.0.0.1:8000 (lanes=1, max_seq=212992, ...)
```

### Verify Health
In a second PowerShell window:
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
# Expected: {"status":"ok","model":"qwen4-35b-a3b"}
```

### Stop the Server
Press `Ctrl + C` in the terminal running `smalltide.cmd`, or kill it from PowerShell:
```powershell
Stop-Process -Name smalltide-cli -Force
```

---

## 4. Connect Clients / Send Requests

The server exposes a standard **OpenAI-compatible API** at `http://127.0.0.1:8000/v1`:
- **Base URL**: `http://127.0.0.1:8000/v1`
- **Model ID**: `qwen4-35b-a3b`
- **API Key**: any non-empty string (e.g. `local`)
- **Live Expert Dashboard**: open `http://127.0.0.1:8000/expert-map` in your browser

### Quick Test Request (PowerShell)
```powershell
$body = @{
  model = "qwen4-35b-a3b"
  messages = @(@{ role = "user"; content = "Explain MoE inference on 16GB GPUs in 3 sentences." })
  max_tokens = 256
  temperature = 0.6
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/chat/completions" `
  -Method Post -ContentType "application/json" -Body $body |
  ForEach-Object { $_.choices[0].message.content }
```

---

## 5. Performance Modes (`.env.qwen4.opt`)

| Use Case | Setting to Edit in `.env.qwen4.opt` | Expected Speed | Quality |
| :--- | :--- | :--- | :--- |
| **Default (up to 200K context)** | `SMALLTIDE_DECODE_SKIP_D2H=0` *(already set)* | **3,374–3,503 tok/s** Prefill, **31–42 tok/s** Decode | **100% crisp up to 200K** |
| **Fast Decode (`<= 100K` context)** | `SMALLTIDE_DECODE_SKIP_D2H=2` | **3,370–3,450 tok/s** Prefill, **76–83 tok/s** Decode | Crisp up to ~100K *(do not use for 150K–200K)* |

*(Optional: for slightly faster lossless decode `~38–42 tok/s` across 100K–200K in `SKIP_D2H=0`, you can change `SMALLTIDE_DECODE_PINNED_THRESHOLD=0.08` → `0.14`.)*

> **Important Windows WDDM Safety Limits (RX 9070 XT 16GB):**
> - Do **not** raise `SMALLTIDE_EXPERT_RAM_PINNED_MB` above `4608` (exceeding ~6 GB pinned RAM causes `hipError_t=719` driver crashes on Windows WDDM).
> - Keep total process VRAM near `~10.5 GiB` (`SMALLTIDE_EXPERT_VRAM_MB=4650..5000` with `KV_INITIAL_TOKENS=212992`) to stay in fast GDDR6 instead of PCIe shared memory.

---

## 6. Run the Long-Context Benchmark Yourself

With the server running on port `8000`:
```powershell
cd C:\Users\user\Documents\llm-server
$env:BENCH_TARGETS="102400,153600,204800"
$env:BENCH_OSL="256"
$env:BENCH_OUT="C:\Users\user\Documents\llm-server\my_bench.json"
node .\bench_context.mjs
```

---

## 7. Rebuild from Source (Optional, if you edit Rust / HIP kernels)

```powershell
$mingwRoot = (Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Filter "dlltool.exe" -Recurse | Select-Object -First 1).Directory.Parent.FullName
$mingwBin = Join-Path $mingwRoot "bin"
$cppInc = (Join-Path $mingwRoot "include\c++\v1") -replace '\\','/'
$cInc = (Join-Path $mingwRoot "x86_64-w64-mingw32\include") -replace '\\','/'

$env:ROCM_PATH = "c:\Users\user\Documents\llm-server\rocm-sdk"
$env:HIP_PATH = $env:ROCM_PATH
$env:SMALLTIDE_HIPCC = "c:\Users\user\Documents\llm-server\rocm-sdk\bin\hipcc.exe"
$env:SMALLTIDE_HIP_ARCH = "gfx1201"
$env:HIPCC_COMPILE_FLAGS_APPEND = "--target=x86_64-w64-mingw32 -isystem $cppInc -isystem $cInc --rocm-path=c:/Users/user/Documents/llm-server/rocm-sdk --rocm-device-lib-path=c:/Users/user/Documents/llm-server/rocm-sdk/lib/llvm/amdgcn/bitcode"
$env:PATH = "$env:ROCM_PATH\bin;$env:USERPROFILE\.cargo\bin;$mingwBin;" + $env:PATH
$env:RUSTFLAGS = "-C link-self-contained=yes"

Set-Location "c:\Users\user\Documents\llm-server\SmallTide"
cargo build --release -p smalltide-cli
Copy-Item "target\release\smalltide-cli.exe" "smalltide-cli.exe" -Force
```
