# SmallTide + Qwen4-35B-A3B-NVFP4 Architectural & Kernel Deep-Dive

This document summarizes everything explored during our full-engine audit and optimization of **SmallTide v0.3.2** on **AMD Radeon RX 9070 XT 16 GB (RDNA 4, `gfx1201`) + 32 GB RAM (Windows 11)**.

---

## 1. Why SmallTide Exists (Core Differences vs vLLM / llama.cpp / SGLang)

Running a 35B MoE model (`Qwen4-35B-A3B-NVFP4`) at 200K context on a 16 GB VRAM consumer GPU hits a structural wall:
- **Total working set**: `16.91 GiB` (10,240 NVFP4 MoE experts across 40 layers) + `2.18 GiB` (FP8 dense weights + `lm_head`) + `2.06 GiB` (200K paged QSA KV cache) + `0.96 GiB` (2048-row scratch arena) + `0.77 GiB` (native MTP head) ≈ **`22.9 GiB`** — exceeding 16 GB VRAM by ~7 GiB.
- **Why standard engines stall**:
  - `llama.cpp` / `ik_llama.cpp` offload whole MoE layers statically to CPU RAM or rely on GGUF re-quantization (losing NVFP4 fidelity and falling back to CPU AVX/AMX compute for offloaded layers).
  - `vLLM` / `SGLang` assume 100% resident weights in VRAM and cannot dynamically page individual MoE experts per token.
- **SmallTide's TideLM 3-Tier Adaptive Architecture**:
  - **Zero GGUF re-quantization**: Consumes native NVFP4 expert slabs (`1.691 MiB` each) and FP8 dense weights directly.
  - **Expert-granularity paging**: Keeps the hottest ~2,900 experts (`~4.9 GiB`) resident in **Tier-0a VRAM**, puts a `64`-slot **Tier-0b Rescue Ring** in the same contiguous `expert_pool` buffer, holds the remaining ~7,340 experts in **Tier-1 Host RAM** (4.6 GiB host-mapped pinned + 7.5 GiB pageable -> **0 NVMe disk reads**), and executes all routed experts through a single GPU `slot_table[256]` indirection!
  - **OS VRAM-Pressure Aware**: Monitors Windows DXGI/D3DKMT resident budgets so allocations never silently spill into slow ~28 GB/s shared system memory.
  - **Direct RDNA 4 `.hsaco` Kernels**: Hand-written HIP kernels targeting `gfx1201` Wave32 + `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`, bypassing rocBLAS/MIOpen overhead completely.

---

## 2. Qwen4-35B-A3B Hybrid Architecture Anatomy

| Component | Count / Spec | Engine Optimization Applied |
| :--- | :--- | :--- |
| **Hyper-Connections (HC)** | 4 parallel hidden streams (`C=4, H=2048`) | Fused `hc_up_mix_reduce` (prefill WMMA + decode 4 KB LDS), fused `moe_post_hc_inject` (+ next `hc_norm`) |
| **Gated DeltaNet (GDN)** | 30 of 40 layers (3:1 ratio), O(1) fixed recurrent state | **Chunkwise Parallel WY-Representation WMMA (`C=32`)**, register-resident `st_float8 S[8]` (0 LDS/barriers), out-of-place `conv1d_silu` race fix |
| **Qwen Sparse Attention (QSA)** | 10 of 40 layers (every 4th layer), 4-tok compressed group indexer, top-512 groups (`2,048` active keys) | 4 KB LDS 256-group WMMA indexer + **2-Row Exact Sparse Union QSA Attention** (≤32 KB LDS, 100% WMMA utilization) |
| **Per-Layer Embeddings (PLE)** | Layer-1 n-gram lookup from safetensors (`512 MiB` RAM cache) | Direct zero-copy safetensors mmap + dilated conv history rollback |
| **Native MTP Head** | 1× QSA + 256 NVFP4 experts (`0.77 GiB` VRAM) | Built directly into the base checkpoint; **`K=2` (`rows=3`)** beats DFlash2 (`rows=7`) by +24–54% on 16 GB paged GPUs |

---

## 3. Critical Hardware & OS Physics Discovered

### 3.1 The Windows WDDM Double-Cliff (Why Stock Paged Decode Plateaued at 33 tok/s)
1. **Cliff #1 — `compute_stream` Host-Sync Wall (~22 ms/step)**:
   - Stock Qwen4 synced the GPU on every single one of the 40 layers to read back `sc.route` (256 B) on CPU before deciding which off-card experts to DMA. On Windows WDDM, 40 command-buffer flushes + host round-trips cost ~`0.55 ms × 40 = 22 ms`.
   - **Solved by P0 GPU-Autonomous Rescue Mailbox**: Submit all 40 layers + `lm_head` in **one single unbroken WDDM batch** using coherent host-mapped memory (`alloc_host_signal`), `smalltide_rescue_write_route`, and `smalltide_rescue_wait_and_patch` (spinning in `s_sleep(64)`). `compute_stream` WDDM overhead dropped to **0 ms** (`gpu_wait = 15.3–17.5 ms`).
2. **Cliff #2 — Hidden `copy_stream` SDMA Submission Floor (~0.85–0.94 ms/layer = 37–41 ms/step)**:
   - Microsecond telemetry (`SMALLTIDE_MAILBOX_DIAG=1`) exposed a shocking second Windows WDDM cliff: transferring **1 slab** on `copy_stream` (`hipMemcpyHtoDAsync` + `hipEventRecord`) took `~0.85 ms/layer`, almost identical to transferring **11 slabs** (`~0.94 ms/layer`)!
   - **Solved by P0 Zero-WDDM 64-CU GPU-Pull (`smalltide_rescue_pull_slabs`)**:
     - Allocated all 4.6 GiB of Tier-1a Pinned RAM (`2,724` experts) with `HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED` (`alloc_host_mapped`) so every slab has a direct 64-bit GPU virtual address.
     - Launched `smalltide_rescue_pull_slabs` (`grid=(64,1,1), block=(256,1,1)` = 16,384 threads across all 64 CUs) on `compute_stream` right after `smalltide_rescue_wait_and_patch`.
     - **Result**: **`dma_wait = 0.0 ms`** (zero `copy_stream` calls, zero `hipMemcpyHtoDAsync`, zero WDDM kernel transitions!), achieving **46.1–47.8 GB/s** sustained over PCIe 5.0 x16 (**nearly 3× faster** than Windows WDDM SDMA `16.5 GB/s`), and leaving freshly pulled experts **hot in the 64 MB Infinity Cache** 1 µs before MoE runs!

### 3.2 Windows WDDM Pinned RAM & Resident VRAM Cliffs
- **Pinned RAM Cliff (~6 GB)**: Allocating >5.5 GB of page-locked pinned RAM on AMD Windows WDDM triggers `hipError_t=719`. Keeping `SMALLTIDE_EXPERT_RAM_PINNED_MB=4608` (4.5 GiB) + 7.5 GiB pageable overflow is 100% rock-solid and keeps `disk_reads = 0`.
- **VRAM Residency Sweet Spot (~10.5–11.6 GiB)**: With 16 GB physical VRAM minus OS desktop overhead, DXGI resident budget sits around `12.8–13.5 GiB`. Keeping `EXPERT_VRAM_MB=5000` with pre-allocated `KV_INITIAL_TOKENS=212992` (`2.06 GiB`) keeps total process usage at **`11.36 GiB`** — 100% resident in 640 GB/s GDDR6 with zero Elastic KV resize stalls.

### 3.3 Bugs & Dead-Ends Discovered (Saved Future Engineers Weeks!)
1. **Upstream GPU Data Race in `smalltide_qwen4_gdn_conv1d_silu_prefill_f32`**: Wrote `out` in-place into `sc.gdn_qkv` while reading `x[r0-3..r0-1]` across 64-row block boundaries. At `PREFILL_CHUNK=2048` (2 waves on 64 CUs), Wave 1 overwrote Wave 2's inputs, silently corrupting prose! Fixed with zero-extra-VRAM out-of-place `sc.gdn_qkv_out` in `scratch_arena` Group 3.
2. **FP16 Subnormal Underflow in `qsa_attn_split_f32`**: Folding `vscale (~3e-6)` into FP16 `s_p` underflowed to zero at 100K+ context. Fixed via `__shfl(vscale, kr, 32)` multiplied in FP32 onto `vv`.
3. **Dynamic FP8×FP8 WMMA Activation Quantization**: 0 speedup (`45.5 → 46.5 ms`) and caused 100K prose drift. Kept disabled (opt-in only via `SMALLTIDE_GEMM_USE_FP8_WMMA`).
4. **`SKIP_D2H >= 1` at 150K–200K on 16 GB VRAM**: Skipping D2H rescue on 24–40 layers reached `87–121 tok/s`, but with only ~28% VRAM residency it caused repetition loops at 150K–200K. **P0 GPU-Pull + P4 MTP `K=2`** made `SKIP_D2H` obsolete by reaching **70–83 tok/s WITH all 40 layers rescued (`SKIP_D2H=0`)**!
5. **`SMALLTIDE_DECODE_LAYER_CAP=4`**: Hard-capping per-layer rescues to 4 allowed multi-row draft experts to evict a Row-0 expert, causing a minor first-word glitch at 200K (`Justia...`). Removed in favor of uncapped `ROW_DECAY=0.72`.
6. **Multi-Branch `__shared__` Accumulation in `hipcc`**: Placing two large `__shared__` structs in separate `if` branches of one `__global__` function caused `hipcc` to sum both (`72,484 > 65,536 B`). Extracting `smalltide_qwen4_qsa_attn_2row_f32` into its own `__global__` kernel reduced LDS to ≤32 KB (2 full blocks/CU).

---

## 4. Modified Files Map (vs `raspy135/SmallTide@b2b72ec`)

| File | Key Changes |
| :--- | :--- |
| `crates/smalltide-backend-hip/kernels/inkling2_ops.hip` | Added 64-CU `smalltide_rescue_pull_slabs` Zero-WDDM GPU-Pull kernel |
| `crates/smalltide-backend-hip/kernels/prefill_ops.hip` | Added `smalltide_gemm_fp8_rows_wmma_x16_lds` (4-warp 15 KB LDS `64M×128N`) + FP8 WMMA helpers |
| `crates/smalltide-backend-hip/kernels/qwen4_ops.hip` | Chunkwise WY WMMA GDN (`C=32`), 4 KB LDS 256-group QSA indexer, **2-Row Exact Sparse Union QSA Attention** (`≤32 KB` LDS), fused `hc_up_mix_reduce_prefill` & low-VGPR `rows<=4` decode HC, fused `moe_post_hc_inject`, batched `gdn_rollback_batch` & `qsa_rollback_batch` |
| `crates/smalltide-backend-hip/src/backend.rs` | O(1) `RwLock<Vec<Option<...>>>` handle tables, zero-lock/zero-`Instant::now()` `launch_raw`, 14 cached `HotEnvFlags`, kernel dispatchers for all new P0–P3 kernels |
| `crates/smalltide-backend-hip/src/ffi.rs` | FFI symbol bindings for all new HIP kernels |
| `crates/smalltide-backend-hip/build.rs` | Windows `hipcc` + LLVM-MinGW `HIPCC_COMPILE_FLAGS_APPEND` support |
| `crates/smalltide-core/src/backend.rs` | Trait methods: `device_buf_addr`, `rescue_pull_slabs`, `gemm_fp8_multi_rows`, `qwen4_gdn_rollback_batch`, `qwen4_qsa_rollback_batch`, `qwen4_moe_post_hc_inject` |
| `crates/smalltide-cli/src/gpu.rs` | Wrapper forwarding for all new trait methods |
| `crates/smalltide-model-qwen4/src/pager.rs` | 4-tier balanced Pinned RAM placement + 6-thread parallel pageable staging + **P0 GPU-Autonomous Rescue Mailbox** + **Zero-WDDM GPU-Pull** + **Speculative Row-Decay** + `SMALLTIDE_DECODE_PINNED_THRESHOLD` + `SMALLTIDE_PREFILL_MISS_CAP` |
| `crates/smalltide-model-qwen4/src/forward.rs` | Out-of-place `gdn_qkv_out` race fix, P0 Mailbox integration with router-before-shared-MLP full overlap, P2a fused `qwen4_moe_post_hc_inject` dispatch |
| `crates/smalltide-model-qwen4/src/state.rs` | Scratch Arena Aliasing (`PREFILL_CHUNK=2048` in `0.96 GiB`), `gdn_qkv_out`, P1b coherent rollback descriptors |
| `crates/smalltide-model-qwen4/src/engine.rs` | P1b batched speculative rollback (81 launches → 3 launches) |
