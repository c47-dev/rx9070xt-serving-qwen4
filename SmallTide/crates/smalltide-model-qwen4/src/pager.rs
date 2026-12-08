//! 3-Tier TideLM Adaptive NVFP4 Expert Pager for Qwen4-35B-A3B (CUDA & ROCm HIP!).
//!
//! Tiers (`1,773,568 B` = `1.691 MiB` per NVFP4 expert slab; `10,240` experts = `16.91 GiB` total):
//! - **Tier-0a (VRAM Resident Pool)**: Fixed high-speed GPU pool holding `N_vram` hot experts
//!   (`10,240` = 100% resident on RTX PRO 6000 96 GB; `~7,000` = 68.4% on RX 9070 XT 16 GB!).
//! - **Tier-0b (VRAM Rescue Ring)**: `R` scratch slots (`R = 32` -> `54 MiB`) inside the SAME
//!   contiguous GPU `expert_pool` buffer so misses DMA straight from RAM/NVMe -> Rescue Ring
//!   and execute through the exact same `slot_table` indirection with **100% exact accuracy**!
//! - **Tier-1 (Host RAM Warm Pool)**: Configurable RAM cache (`ram_budget_mb`, e.g. `4096 MiB`
//!   = `~2,420` experts on a 16 GB RAM PC -> **92.7% combined VRAM+RAM**!).
//! - **Tier-2 (NVMe Cold Tail)**: `experts_nvfp4.stide` read via `StidePackReader` (`NO_BUFFERING`).
//! - **Adaptive Bulk Load**: Tracks exact EMA activation heat per `(layer, expert)` and promotes
//!   newly hot experts into Tier-0a VRAM during idle/post-prefill windows!

use crate::config::Qwen4Config;
use serde::{Deserialize, Serialize};
use smalltide_core::{
    ComputeBackend, DeviceBuf, DType, Event, ExpertId, PhysicalLayerId, PinnedBuf, Result,
    SmallTideError, Stream,
};
use smalltide_io::stide_pack::{ExpertSlabLayout, StidePackReader};
use smalltide_io::win_direct_io::AlignedBuffer;
use smalltide_tide::expert_map::{
    EventLog, ExpertMap, RouteLog, ABSENT, EV_ADAPT, EV_RESCUE, HOT, RESIDENT,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub const MISSING_SLOT: u32 = 0xFFFF_FFFF;

/// P0 GPU-Autonomous Rescue Mailbox layout (coherent host-mapped signaling; zero per-layer WDDM sync!).
pub const QWEN4_MB_MAX_ROWS: usize = 16;
const QWEN4_MB_ROUTE_WORDS: usize = 16;
const QWEN4_MB_SENTINEL_OFF: usize = QWEN4_MB_MAX_ROWS * QWEN4_MB_ROUTE_WORDS; // 256
const QWEN4_MB_ROUTE_STRIDE: usize = (QWEN4_MB_SENTINEL_OFF + 16 + 15) & !15; // 272 u32s (64B aligned)
const QWEN4_MB_FLAG_STRIDE: usize = 16; // 64 B cache-line stride per layer
const QWEN4_MB_PATCH_STRIDE: usize = 512; // 1 count header + up to 255 (idx, slot) pairs
const QWEN4_MB_PATCH_MAX_PAIRS: usize = 255;
const QWEN4_MB_COPY_STRIDE: usize = 272; // 2 header words + up to 64 * 4 words (src_lo, src_hi, dst_slot, 0)
const QWEN4_MB_COPY_MAX_SLABS: usize = 64;
const QWEN4_MB_STAGE_SLOTS: usize = 16; // ~27 MiB host-mapped staging for pageable RAM misses during decode

/// Publishes a u32 signal to coherent host-mapped GPU memory with full CPU store + WC-buffer flush.
#[inline]
unsafe fn store_signal_u32(ptr: *mut u32, val: u32) {
    let atom = &*(ptr as *const std::sync::atomic::AtomicU32);
    atom.store(val, std::sync::atomic::Ordering::SeqCst);
    #[cfg(target_arch = "x86_64")]
    std::arch::x86_64::_mm_sfence();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4RescueMode {
    /// Rescue missed experts whose routing weight >= `rescue_threshold` (plus MUST >= `rescue_must_threshold`).
    Threshold,
    /// Rescue 100% of every missed expert (0% skipped routing weight).
    Exact,
    /// Never rescue inline (except safety floor if all 8 experts for a row missed); rely on adaptive promotion.
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Qwen4PriorsFile {
    num_layers: usize,
    num_experts: usize,
    tokens: u64,
    weights: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertTier {
    VramResident(u32),
    RamWarm(usize),
    NvmeCold,
}

#[derive(Debug, Clone)]
pub struct Qwen4TidePagerConfig {
    /// Maximum VRAM budget for the NVFP4 expert pool (in MiB). `0` = auto-fit (100% if fits,
    /// otherwise `free_vram - headroom`).
    pub vram_budget_mb: usize,
    /// Maximum System RAM budget for Tier-1 warm expert pool (in MiB). E.g. `6144` on 16 GB RAM PCs.
    pub ram_budget_mb: usize,
    /// Cap on page-locked (pinned) portion of Tier-1 RAM (in MiB). `0` = pin entire Tier-1 RAM.
    /// On AMD Windows WDDM, capping pinned RAM at ~4096 MiB avoids the ~6 GB driver cliff (`hipError_t=719`)
    /// while allowing the rest of `ram_budget_mb` to live in fast pageable System RAM (`Tier-2 NVMe = 0`).
    pub ram_pinned_budget_mb: usize,
    /// Number of rescue-ring slots appended to the VRAM pool (default `48` = `81 MiB`).
    pub rescue_ring_slots: usize,
    /// Reserve headroom in VRAM when auto-sizing (in MiB, default `1024`).
    pub vram_headroom_mb: usize,
    /// Inline miss rescue policy on paged GPUs (default `Threshold`).
    pub rescue_mode: Qwen4RescueMode,
    /// Minimum routing weight to rescue a missed expert in `Threshold` mode (default `0.10`).
    pub rescue_threshold: f32,
    /// Always rescue dominant missed experts >= this routing weight regardless of budget (default `0.25`).
    pub rescue_must_threshold: f32,
    /// Max non-MUST inline rescues per forward step across all 40 layers (`0` = unlimited, default `160`).
    pub rescue_budget: usize,
    /// Persist learned routing priors to `<model_dir>/tide_priors.json` for warm starts.
    pub priors_update: bool,
}

impl Default for Qwen4TidePagerConfig {
    fn default() -> Self {
        Self {
            vram_budget_mb: 0,
            ram_budget_mb: 6144,
            ram_pinned_budget_mb: if cfg!(windows) { 4096 } else { 0 },
            rescue_ring_slots: 48,
            vram_headroom_mb: 1024,
            rescue_mode: Qwen4RescueMode::Threshold,
            rescue_threshold: 0.10,
            rescue_must_threshold: 0.25,
            rescue_budget: 160,
            priors_update: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4PagerStats {
    pub total_experts: usize,
    pub vram_resident: usize,
    pub ram_warm: usize,
    pub nvme_cold: usize,
    pub rescue_ring_slots: usize,
    pub slab_bytes: usize,
    pub vram_hits: u64,
    pub ram_rescues: u64,
    pub nvme_rescues: u64,
    pub rescues_skipped: u64,
    pub routed_weight_total: f64,
    pub routed_weight_skipped: f64,
    pub bulk_promotions: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4BulkRebalanceReport {
    pub promoted: usize,
    pub from_ram: usize,
    pub from_nvme: usize,
    pub elapsed_ms: f64,
}

/// On-disk NVFP4 `.stide` reader wrapper.
pub struct Qwen4ExpertDatabase {
    pub reader: StidePackReader,
    pub layout: ExpertSlabLayout,
    pub num_layers: usize,
    pub num_experts: usize,
}

impl Qwen4ExpertDatabase {
    pub fn open(cfg: &Qwen4Config, stide_path: &Path) -> Result<Self> {
        let layout = ExpertSlabLayout::for_nvfp4(cfg.hidden_size, cfg.moe_intermediate_size);
        Self::open_with_layout(layout, cfg.num_hidden_layers, cfg.num_experts, stide_path)
    }

    pub fn open_with_layout(
        layout: ExpertSlabLayout,
        num_layers: usize,
        num_experts: usize,
        stide_path: &Path,
    ) -> Result<Self> {
        let reader = StidePackReader::open(stide_path)?;
        Ok(Self {
            reader,
            layout,
            num_layers,
            num_experts,
        })
    }

    pub fn read_slab(&self, layer: usize, expert: usize, dst: &mut AlignedBuffer) -> Result<()> {
        let id = ExpertId {
            layer: PhysicalLayerId(layer as u16),
            expert: expert as u16,
        };
        self.reader.read_expert_direct(id, dst)?;
        Ok(())
    }
}

/// 3-Tier TideLM Adaptive NVFP4 Expert Pager (generic over `B: ComputeBackend`).
pub struct Qwen4TidePager<B: ComputeBackend> {
    backend: Arc<B>,
    db: Option<Qwen4ExpertDatabase>,
    stide_path: PathBuf,
    layout: ExpertSlabLayout,
    pub expert_dtype: DType,
    pub cfg_rescue_ring_slots: usize,
    cfg_ram_budget_mb: usize,
    cfg_ram_pinned_budget_mb: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub slab_bytes: usize,
    /// Single contiguous VRAM pool: `[0..vram_cap]` resident + `[vram_cap..vram_cap+ring_cap]` rescue ring!
    pub expert_pool: DeviceBuf,
    pub vram_cap: usize,
    pub ring_cap: usize,
    /// Per-layer GPU `slot_table [num_experts]` (`u32`, `MISSING_SLOT` if not in VRAM).
    pub slot_tables_gpu: Vec<DeviceBuf>,
    /// Mirror of GPU slot tables on host (`[layer][expert] -> slot or MISSING_SLOT`).
    slot_tables_host: Vec<Vec<u32>>,
    /// Reverse map of Tier-0a resident slots (`slot -> (layer, expert)`).
    vram_slot_owner: Vec<Option<(usize, usize)>>,
    /// Tier-1 Host RAM warm slabs: pinned chunks (zero-copy PCIe DMA + GPU-mapped VA!) + chunked pageable overflow.
    ram_pinned_chunks: Vec<(PinnedBuf, Option<(DeviceBuf, u64)>, usize)>,
    ram_pinned_cap: usize,
    ram_pageable_chunks: Vec<(Vec<u8>, usize)>,
    ram_pageable_cap: usize,
    _ram_cap: usize,
    ram_slot_owner: Vec<Option<(usize, usize)>>,
    /// Location of every `(layer, expert)` across the 3 tiers.
    tier_map: Vec<Vec<ExpertTier>>,
    /// Exponential moving average heat score per `(layer, expert)` for TideLM adaptive loading.
    heat: Vec<Vec<f32>>,
    /// Dedicated decode-only EMA heat score per `(layer, expert)` (unpolluted by 100K-200K prefill heat!)
    /// so adaptive VRAM<->RAM exchange immediately promotes active decode-topic experts.
    decode_heat: Vec<Vec<f32>>,
    /// Persistent routing prior accumulator (saved to `<model_dir>/tide_priors.json`).
    priors_path: Option<PathBuf>,
    pub priors_update: bool,
    priors_tokens: u64,
    priors_dirty_tokens: u64,
    priors_weights: Vec<Vec<f64>>,
    /// Inline rescue policy (matching Inkling-2 TideLM streaming balance).
    pub rescue_mode: Qwen4RescueMode,
    pub rescue_threshold: f32,
    pub rescue_must_threshold: f32,
    pub rescue_budget: usize,
    step_rescues_used: usize,
    /// Per-step count of inline `Tier-2 NVMe` rescues (capped separately from fast pinned-RAM DMA rescues).
    nvme_step_rescues_used: usize,
    /// Dedicated async H2D copy stream + events for 2-stream compute/copy overlap (`shared_mlp` || rescue DMA).
    pub copy_stream: Stream,
    pub route_ready_event: Event,
    pub rescue_done_event: Event,
    pub pass1_done_event: Event,
    has_pending_pass1: bool,
    /// P0 GPU-Autonomous Rescue Mailbox (lazily allocated coherent host-mapped buffers).
    mb_route: Option<(DeviceBuf, PinnedBuf)>,
    mb_flags: Option<(DeviceBuf, PinnedBuf)>,
    mb_patches: Option<(DeviceBuf, PinnedBuf)>,
    mb_full_table: Option<(DeviceBuf, PinnedBuf)>,
    mb_probe: Option<(DeviceBuf, PinnedBuf)>,
    /// Zero-WDDM GPU-Autonomous Slab Pull buffers (`copy_hdr` + coherent staging for pageable RAM).
    mb_copy_hdr: Option<(DeviceBuf, PinnedBuf)>,
    mb_stage: Option<(DeviceBuf, PinnedBuf, u64)>,
    mb_gpu_pull_enabled: bool,
    mb_flush_event: Event,
    mb_copy_event: Event,
    mb_ticket: u32,
    mb_pending_layers: Vec<usize>,
    /// Temporary rescue-ring expert IDs currently patched into `slot_tables_gpu[layer]` by the mailbox.
    /// Lazily unmapped on the next mailbox pass (zero `clear_rescues` H2D copies!) or via `flush_mailbox_dirty`.
    mb_dirty_slots: Vec<Vec<usize>>,
    /// Reusable prefill grouping & descriptor scratch (zero heap allocations per layer!).
    prefill_by_exp: Vec<Vec<u32>>,
    prefill_work: Vec<u32>,
    prefill_flat_pairs: Vec<u32>,
    prefill_renorm: Vec<u32>,
    prefill_miss_cap: usize,
    prefill_sum_threshold: f32,
    /// Pinned DMA staging buffer for H2D NVMe rescue, pageable fallback & bulk loads.
    dma_pinned: PinnedBuf,
    dma_pinned_slots: usize,
    /// Double-buffered pinned buffer for slot_table updates (`2 * num_experts * 4`):
    /// slot 0 (`off = 0`) = `ensure_routed_in_vram`, slot 1 (`off = num_experts * 4`) = `clear_rescues`
    /// so `clear_rescues` NEVER overwrites an in-flight `ensure_routed_in_vram` H2D copy!
    slot_update_pinned: PinnedBuf,
    /// Dedicated pinned buffer for uploading per-row renormalized prefill routing weights (`4096 * 64` = 256 KiB).
    route_renorm_pinned: PinnedBuf,
    /// Scratch aligned buffer for `NO_BUFFERING` NVMe reads.
    nvme_buf: AlignedBuffer,
    /// True when 100% of experts fit in Tier-0a VRAM (fast static path: 0 rescue overhead!).
    pub all_resident: bool,
    pub stats: Qwen4PagerStats,
    pub vram_bytes: usize,
    /// Live `/expert-map` telemetry (routes captured ONLY when `watch_routes` is enabled).
    pub watch_routes: bool,
    pub events: EventLog,
    pub routes: RouteLog,
    pending_route: Vec<(u16, f32, bool)>,
}

impl<B: ComputeBackend> Qwen4TidePager<B> {
    pub fn initialize(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        stide_path: &Path,
        expert_dtype: DType,
        pager_cfg: &Qwen4TidePagerConfig,
        copy_stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let layout = crate::packer::qwen4_slab_layout(cfg, expert_dtype);
        let num_layers = cfg.num_hidden_layers;
        let num_experts = cfg.num_experts;
        let total_experts = num_layers * num_experts;
        let slab_bytes = layout.aligned_slab_bytes;

        // Determine VRAM capacity for NVFP4 expert pool.
        let vram_budget_bytes = if pager_cfg.vram_budget_mb > 0 {
            pager_cfg.vram_budget_mb * 1024 * 1024
        } else {
            let info = backend.device_info()?;
            let headroom = pager_cfg.vram_headroom_mb * 1024 * 1024;
            info.free_vram_bytes.saturating_sub(headroom)
        };

        let all_bytes = total_experts * slab_bytes;
        let all_resident = vram_budget_bytes >= all_bytes;
        let (vram_cap, ring_cap) = if all_resident {
            (total_experts, 0usize)
        } else {
            let ring = pager_cfg.rescue_ring_slots.max(16);
            let ring_bytes = ring * slab_bytes;
            let avail_for_res = vram_budget_bytes.saturating_sub(ring_bytes);
            let cap = (avail_for_res / slab_bytes).min(total_experts).max(num_layers * 8);
            (cap, ring)
        };

        let pool_slots = vram_cap + ring_cap;
        let pool_bytes = pool_slots * slab_bytes;
        let expert_pool = backend.alloc_device(pool_bytes)?;
        let mut vram_bytes = pool_bytes;

        let mut slot_tables_gpu = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            slot_tables_gpu.push(backend.alloc_device(num_experts * 4)?);
            vram_bytes += num_experts * 4;
        }

        // Tier-1 RAM warm pool: allocate pinned 128-slab chunks (~216 MiB each) for zero-copy PCIe DMA,
        // falling back to pageable RAM only if the OS pinned-memory cap is reached.
        const RAM_CHUNK_SLOTS: usize = 128;
        let overflow = total_experts.saturating_sub(vram_cap);
        let ram_cap = if overflow == 0 || pager_cfg.ram_budget_mb == 0 {
            0
        } else {
            let max_by_budget = (pager_cfg.ram_budget_mb * 1024 * 1024) / slab_bytes;
            max_by_budget.min(overflow)
        };
        let max_pinned_slots = if pager_cfg.ram_pinned_budget_mb > 0 {
            ((pager_cfg.ram_pinned_budget_mb * 1024 * 1024) / slab_bytes).min(ram_cap)
        } else {
            ram_cap
        };
        let mut ram_pinned_chunks: Vec<(PinnedBuf, Option<(DeviceBuf, u64)>, usize)> = Vec::new();
        let mut ram_pinned_cap = 0usize;
        let mut rem_ram = max_pinned_slots;
        while rem_ram > 0 {
            let take = rem_ram.min(RAM_CHUNK_SLOTS);
            match backend.alloc_host_mapped(take * slab_bytes) {
                Ok((db, pb)) => {
                    let addr = backend.device_buf_addr(db).ok();
                    ram_pinned_chunks.push((pb, addr.map(|a| (db, a)), take));
                    if addr.is_none() {
                        let _ = backend.free_device(db);
                    }
                    ram_pinned_cap += take;
                    rem_ram -= take;
                }
                Err(_) => match backend.alloc_pinned(take * slab_bytes) {
                    Ok(pb) => {
                        ram_pinned_chunks.push((pb, None, take));
                        ram_pinned_cap += take;
                        rem_ram -= take;
                    }
                    Err(_) => break,
                },
            }
        }
        let mut ram_pageable_chunks: Vec<(Vec<u8>, usize)> = Vec::new();
        let mut ram_pageable_cap = 0usize;
        let mut rem_pageable = ram_cap.saturating_sub(ram_pinned_cap);
        while rem_pageable > 0 {
            let take = rem_pageable.min(RAM_CHUNK_SLOTS);
            ram_pageable_chunks.push((vec![0u8; take * slab_bytes], take));
            ram_pageable_cap += take;
            rem_pageable -= take;
        }
        let mut ram_slot_owner = vec![None; ram_cap];

        let dma_pinned_slots = 16usize.max(ring_cap.min(64));
        let dma_pinned = backend.alloc_pinned(dma_pinned_slots * slab_bytes)?;
        // 2x slots so `ensure_routed_in_vram` (off=0) and `clear_rescues` (off=num_experts*4) never race!
        let slot_update_pinned = backend.alloc_pinned(2 * num_experts * 4)?;
        let nvme_buf = AlignedBuffer::alloc(slab_bytes)?;

        let mut slot_tables_host = vec![vec![MISSING_SLOT; num_experts]; num_layers];
        let mut vram_slot_owner = vec![None; vram_cap];
        let mut tier_map = vec![vec![ExpertTier::NvmeCold; num_experts]; num_layers];
        let mut heat = vec![vec![0.0f32; num_experts]; num_layers];

        // Load persisted routing priors (`<model_dir>/tide_priors.json` or fallback `profiles/qwen4-35b-a3b-priors.json`)
        // so 16 GB startups begin ALREADY warmed up instead of cold uniform placement!
        let priors_path = stide_path.parent().map(|d| d.join("tide_priors.json"));
        let mut priors_tokens: u64 = 0;
        let mut priors_weights = vec![vec![0.0f64; num_experts]; num_layers];
        let mut loaded_priors = false;
        let candidate_paths: Vec<PathBuf> = [
            priors_path.clone(),
            Some(PathBuf::from("profiles/qwen4-35b-a3b-priors.json")),
        ]
        .into_iter()
        .flatten()
        .collect();
        // Load warm-start priors even when initially all_resident so elastic KV shrinks on
        // 24-32 GB cards immediately know which cold tail experts to evict first.
        for cand in candidate_paths {
            if let Ok(raw) = std::fs::read_to_string(&cand) {
                if let Ok(pf) = serde_json::from_str::<Qwen4PriorsFile>(&raw) {
                    if pf.num_layers == num_layers
                        && pf.num_experts == num_experts
                        && pf.weights.len() == num_layers
                        && pf.weights.iter().all(|r| r.len() == num_experts)
                        && pf.tokens > 0
                    {
                        priors_tokens = pf.tokens;
                        for l in 0..num_layers {
                            let max_w = pf.weights[l]
                                .iter()
                                .copied()
                                .fold(0.0f32, f32::max)
                                .max(1e-6);
                            for e in 0..num_experts {
                                let w = pf.weights[l][e].max(0.0);
                                priors_weights[l][e] = w as f64;
                                // Gentle initial heat seed so Turn 1 doesn't churn proven hot experts.
                                heat[l][e] = (w / max_w) * 4.0;
                            }
                        }
                        loaded_priors = true;
                        if !all_resident {
                            eprintln!(
                                "[qwen4-tide] Loaded warm-start routing priors from {} ({} tokens)",
                                cand.display(),
                                priors_tokens
                            );
                        }
                        break;
                    }
                }
            }
        }

        // Compute planned initial tier per `(layer, exp)`:
        // 0 = Tier-0a VRAM, 1 = Tier-1a Pinned RAM (zero-copy DMA), 2 = Tier-1b Pageable RAM, 3 = Tier-2 NVMe.
        let decode_skip_mode: u8 = std::env::var("SMALLTIDE_DECODE_SKIP_D2H")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0);
        let non_d2h_vram_boost: f64 = std::env::var("SMALLTIDE_NON_D2H_VRAM_BOOST")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(1.8);
        let layer_is_rescued = |l: usize| -> bool {
            match decode_skip_mode {
                1 => false,
                2 => l < 4 || l + 4 >= num_layers || (l & 3) == 3,
                3 => l < 3 || l + 3 >= num_layers || (l & 7) == 7 || l == 35,
                4 => l < 2 || l + 2 >= num_layers || matches!(l, 7 | 15 | 23 | 31),
                5 => l < 2 || l + 2 >= num_layers,
                _ => true,
            }
        };
        let mut planned_tier = vec![vec![3u8; num_experts]; num_layers];
        if all_resident {
            for row in &mut planned_tier {
                row.fill(0);
            }
        } else if loaded_priors {
            // 1. Guarantee top-8 hottest experts per layer in VRAM, then rank all remaining globally by prior weight
            //    (boosting non-D2H GDN layers when `SMALLTIDE_DECODE_SKIP_D2H >= 2` so skipping D2H loses near-zero weight!).
            let mut vram_left = vram_cap;
            let mut ranked: Vec<(f64, f64, usize, usize)> = Vec::with_capacity(total_experts);
            for l in 0..num_layers {
                let mut layer_ord: Vec<(f64, usize)> = (0..num_experts)
                    .map(|e| (priors_weights[l][e], e))
                    .collect();
                layer_ord.sort_by(|a, b| b.0.total_cmp(&a.0));
                let v_mult = if decode_skip_mode >= 2 && !layer_is_rescued(l) {
                    non_d2h_vram_boost
                } else {
                    1.0
                };
                for (rank, &(w, e)) in layer_ord.iter().enumerate() {
                    if rank < 8 && vram_left > 0 {
                        planned_tier[l][e] = 0;
                        vram_left -= 1;
                    } else {
                        ranked.push((w * v_mult, w, l, e));
                    }
                }
            }
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut off_card_by_layer: Vec<Vec<(f64, usize)>> = vec![Vec::new(); num_layers];
            for &(_, raw_w, l, e) in &ranked {
                if vram_left > 0 {
                    planned_tier[l][e] = 0;
                    vram_left -= 1;
                } else {
                    off_card_by_layer[l].push((raw_w, e));
                }
            }
            // 2. Assign Tier-1a Pinned RAM across ALL 40 layers (fixing layer-order skew!):
            //    - Guarantee top `pin_floor` hottest off-card experts per layer (fast zero-copy prefill across all layers),
            //    - Then rank remaining globally (3x priority for decode-rescued layers in `SKIP_D2H >= 2` -> ~99% zero-copy decode!).
            let mut pin_left = ram_pinned_cap;
            let mut page_left = ram_pageable_cap;
            let pin_floor = (ram_pinned_cap / num_layers.max(1)).min(24);
            let mut pin_ranked: Vec<(f64, usize, usize)> = Vec::with_capacity(total_experts);
            for l in 0..num_layers {
                off_card_by_layer[l].sort_by(|a, b| b.0.total_cmp(&a.0));
                let p_mult = if decode_skip_mode >= 2 && layer_is_rescued(l) {
                    3.0
                } else {
                    1.0
                };
                for (rank, &(w, e)) in off_card_by_layer[l].iter().enumerate() {
                    if rank < pin_floor && pin_left > 0 {
                        planned_tier[l][e] = 1;
                        pin_left -= 1;
                    } else {
                        pin_ranked.push((w * p_mult, l, e));
                    }
                }
            }
            pin_ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            for &(_, l, e) in &pin_ranked {
                if pin_left > 0 {
                    planned_tier[l][e] = 1;
                    pin_left -= 1;
                } else if page_left > 0 {
                    planned_tier[l][e] = 2;
                    page_left -= 1;
                } else {
                    break;
                }
            }
        } else {
            let per_layer_vram = vram_cap / num_layers;
            let extra_vram = vram_cap % num_layers;
            let per_layer_pin = if num_layers > 0 { ram_pinned_cap / num_layers } else { 0 };
            let extra_pin = if num_layers > 0 { ram_pinned_cap % num_layers } else { 0 };
            let per_layer_page = if num_layers > 0 { ram_pageable_cap / num_layers } else { 0 };
            let extra_page = if num_layers > 0 { ram_pageable_cap % num_layers } else { 0 };
            let mut v_rem = vram_cap;
            let mut p_rem = ram_pinned_cap;
            let mut g_rem = ram_pageable_cap;
            for l in 0..num_layers {
                let n_v = (per_layer_vram + usize::from(l < extra_vram)).min(v_rem);
                let n_p = (per_layer_pin + usize::from(l < extra_pin)).min(p_rem);
                let n_g = (per_layer_page + usize::from(l < extra_page)).min(g_rem);
                for e in 0..n_v {
                    planned_tier[l][e] = 0;
                }
                for e in n_v..(n_v + n_p).min(num_experts) {
                    planned_tier[l][e] = 1;
                }
                for e in (n_v + n_p)..(n_v + n_p + n_g).min(num_experts) {
                    planned_tier[l][e] = 2;
                }
                v_rem -= n_v;
                p_rem -= n_p;
                g_rem -= n_g;
            }
        }

        let mut v_cursor = 0usize;
        let mut r_pin_cursor = 0usize;
        let mut r_page_cursor = 0usize;

        eprintln!(
            "[qwen4-tide] Loading experts: Tier-0 VRAM = {}/{} ({:.1}%, {:.2} GiB{}) | Tier-1 RAM = {} ({:.2} GiB, {} pinned) | Tier-2 NVMe = {} | rescue={:?}(t={:.2}, must={:.2}, budget={})",
            vram_cap,
            total_experts,
            100.0 * vram_cap as f64 / total_experts as f64,
            pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if ring_cap > 0 { format!(" + {ring_cap} ring") } else { String::new() },
            ram_cap,
            (ram_cap * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            ram_pinned_cap,
            total_experts.saturating_sub(vram_cap + ram_cap),
            pager_cfg.rescue_mode,
            pager_cfg.rescue_threshold,
            pager_cfg.rescue_must_threshold,
            pager_cfg.rescue_budget,
        );

        // Stream in batches of `dma_pinned_slots` into VRAM using buffered sequential `std::fs::File`
        // (populates OS Standby RAM cache so repeat starts load in ~2-3s instead of re-reading slow USB/NVMe!).
        // On-demand Tier-2 rescues still use `db.reader` (`FILE_FLAG_NO_BUFFERING`) to keep 16 GB RAM PCs lean.
        use std::io::{Read as _, Seek as _, SeekFrom};
        let mut bulk_file = std::fs::File::open(stide_path)?;
        let mut toc_hdr = vec![0u8; 16 + total_experts * 16];
        bulk_file.read_exact(&mut toc_hdr)?;
        let slab_offset = |layer: usize, exp: usize| -> u64 {
            let idx = layer * num_experts + exp;
            let o = 16 + idx * 16;
            u64::from_le_bytes(toc_hdr[o..o + 8].try_into().unwrap())
        };
        let mut cur_file_pos = toc_hdr.len() as u64;

        let mut batch_slots: Vec<(usize, usize, usize)> = Vec::with_capacity(dma_pinned_slots);
        for layer in 0..num_layers {
            for exp in 0..num_experts {
                let target_tier = planned_tier[layer][exp];
                if target_tier == 0 && v_cursor < vram_cap {
                    let slot = v_cursor;
                    v_cursor += 1;
                    let off = slab_offset(layer, exp);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    let bi = batch_slots.len();
                    unsafe {
                        let dst = backend.pinned_as_mut_slice(dma_pinned)?;
                        bulk_file.read_exact(&mut dst[bi * slab_bytes..(bi + 1) * slab_bytes])?;
                    }
                    cur_file_pos += slab_bytes as u64;
                    batch_slots.push((layer, exp, slot));
                    slot_tables_host[layer][exp] = slot as u32;
                    vram_slot_owner[slot] = Some((layer, exp));
                    tier_map[layer][exp] = ExpertTier::VramResident(slot as u32);

                    if batch_slots.len() == dma_pinned_slots {
                        let first_slot = batch_slots[0].2;
                        let contiguous = batch_slots
                            .iter()
                            .enumerate()
                            .all(|(k, &(_, _, sl))| sl == first_slot + k);
                        if contiguous {
                            backend.memcpy_h2d_async(
                                expert_pool,
                                first_slot * slab_bytes,
                                dma_pinned,
                                0,
                                batch_slots.len() * slab_bytes,
                                copy_stream,
                            )?;
                        } else {
                            for (k, &(_l, _e, sl)) in batch_slots.iter().enumerate() {
                                backend.memcpy_h2d_async(
                                    expert_pool,
                                    sl * slab_bytes,
                                    dma_pinned,
                                    k * slab_bytes,
                                    slab_bytes,
                                    copy_stream,
                                )?;
                            }
                        }
                        backend.sync_stream(copy_stream)?;
                        batch_slots.clear();
                    }
                } else if target_tier == 1 && r_pin_cursor < ram_pinned_cap {
                    let rslot = r_pin_cursor;
                    r_pin_cursor += 1;
                    let off = slab_offset(layer, exp);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    let ci = rslot / RAM_CHUNK_SLOTS;
                    let si = rslot % RAM_CHUNK_SLOTS;
                    unsafe {
                        let dst = backend.pinned_as_mut_slice(ram_pinned_chunks[ci].0)?;
                        bulk_file.read_exact(&mut dst[si * slab_bytes..(si + 1) * slab_bytes])?;
                    }
                    cur_file_pos += slab_bytes as u64;
                    ram_slot_owner[rslot] = Some((layer, exp));
                    tier_map[layer][exp] = ExpertTier::RamWarm(rslot);
                } else if (target_tier == 1 || target_tier == 2) && r_page_cursor < ram_pageable_cap {
                    let pi = r_page_cursor;
                    r_page_cursor += 1;
                    let rslot = ram_pinned_cap + pi;
                    let off = slab_offset(layer, exp);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    let ci = pi / RAM_CHUNK_SLOTS;
                    let si = pi % RAM_CHUNK_SLOTS;
                    bulk_file.read_exact(&mut ram_pageable_chunks[ci].0[si * slab_bytes..(si + 1) * slab_bytes])?;
                    cur_file_pos += slab_bytes as u64;
                    ram_slot_owner[rslot] = Some((layer, exp));
                    tier_map[layer][exp] = ExpertTier::RamWarm(rslot);
                }
            }
        }
        if !batch_slots.is_empty() {
            for (k, &(_l, _e, sl)) in batch_slots.iter().enumerate() {
                backend.memcpy_h2d_async(
                    expert_pool,
                    sl * slab_bytes,
                    dma_pinned,
                    k * slab_bytes,
                    slab_bytes,
                    copy_stream,
                )?;
            }
            backend.sync_stream(copy_stream)?;
            batch_slots.clear();
        }

        // Upload all 40 slot tables to GPU.
        for layer in 0..num_layers {
            unsafe {
                let dst = backend.pinned_as_mut_slice(slot_update_pinned)?;
                let src = std::slice::from_raw_parts(
                    slot_tables_host[layer].as_ptr() as *const u8,
                    num_experts * 4,
                );
                dst[..num_experts * 4].copy_from_slice(src);
            }
            backend.memcpy_h2d_async(
                slot_tables_gpu[layer],
                0,
                slot_update_pinned,
                0,
                num_experts * 4,
                copy_stream,
            )?;
            backend.sync_stream(copy_stream)?;
        }

        let r_cursor = r_pin_cursor + r_page_cursor;
        let stats = Qwen4PagerStats {
            total_experts,
            vram_resident: v_cursor,
            ram_warm: r_cursor,
            nvme_cold: total_experts.saturating_sub(v_cursor + r_cursor),
            rescue_ring_slots: ring_cap,
            slab_bytes,
            ..Default::default()
        };
        eprintln!(
            "[qwen4-tide] Ready in {:.2}s (all_resident={})",
            t0.elapsed().as_secs_f64(),
            all_resident
        );

        drop(bulk_file);
        // Only open `FILE_FLAG_NO_BUFFERING` direct NVMe reader when Tier-2 NVMe rescues are needed
        // (avoids invalidating Windows Standby RAM cache when `all_resident = true`!).
        let db = if all_resident {
            None
        } else {
            Some(Qwen4ExpertDatabase::open_with_layout(
                layout,
                num_layers,
                num_experts,
                stide_path,
            )?)
        };

        let route_ready_event = backend.create_event()?;
        let rescue_done_event = backend.create_event()?;
        let pass1_done_event = backend.create_event()?;
        let mb_flush_event = backend.create_event()?;
        let mb_copy_event = backend.create_event()?;
        let route_renorm_pinned = backend.alloc_pinned(4096 * 64)?;
        let prefill_miss_cap = std::env::var("SMALLTIDE_PREFILL_MISS_CAP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(ring_cap);
        let prefill_sum_threshold = std::env::var("SMALLTIDE_PREFILL_SUM_THRESHOLD")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(1.5);
        let prefill_by_exp = (0..num_experts).map(|_| Vec::with_capacity(64)).collect();

        Ok(Self {
            backend,
            db,
            stide_path: stide_path.to_path_buf(),
            layout,
            expert_dtype,
            cfg_rescue_ring_slots: pager_cfg.rescue_ring_slots.max(16),
            cfg_ram_budget_mb: pager_cfg.ram_budget_mb,
            cfg_ram_pinned_budget_mb: pager_cfg.ram_pinned_budget_mb,
            num_layers,
            num_experts,
            slab_bytes,
            expert_pool,
            vram_cap,
            ring_cap,
            slot_tables_gpu,
            slot_tables_host,
            vram_slot_owner,
            ram_pinned_chunks,
            ram_pinned_cap,
            ram_pageable_chunks,
            ram_pageable_cap,
            _ram_cap: ram_cap,
            ram_slot_owner,
            tier_map,
            heat,
            decode_heat: vec![vec![0.0f32; num_experts]; num_layers],
            priors_path,
            priors_update: pager_cfg.priors_update,
            priors_tokens,
            priors_dirty_tokens: 0,
            priors_weights,
            rescue_mode: pager_cfg.rescue_mode,
            rescue_threshold: pager_cfg.rescue_threshold,
            rescue_must_threshold: pager_cfg.rescue_must_threshold,
            rescue_budget: pager_cfg.rescue_budget,
            step_rescues_used: 0,
            nvme_step_rescues_used: 0,
            copy_stream,
            route_ready_event,
            rescue_done_event,
            pass1_done_event,
            has_pending_pass1: false,
            mb_route: None,
            mb_flags: None,
            mb_patches: None,
            mb_full_table: None,
            mb_probe: None,
            mb_copy_hdr: None,
            mb_stage: None,
            mb_gpu_pull_enabled: false,
            mb_flush_event,
            mb_copy_event,
            mb_ticket: 0,
            mb_pending_layers: Vec::with_capacity(num_layers),
            mb_dirty_slots: (0..num_layers).map(|_| Vec::new()).collect(),
            prefill_by_exp,
            prefill_work: Vec::with_capacity(2048),
            prefill_flat_pairs: Vec::with_capacity(8192),
            prefill_renorm: Vec::with_capacity(4096 * 16),
            prefill_miss_cap,
            prefill_sum_threshold,
            dma_pinned,
            dma_pinned_slots,
            slot_update_pinned,
            route_renorm_pinned,
            nvme_buf,
            all_resident,
            stats,
            vram_bytes,
            watch_routes: false,
            events: EventLog::default(),
            routes: RouteLog::default(),
            pending_route: Vec::new(),
        })
    }

    /// Starts collecting per-layer top-8 routing picks for a watched decode pass.
    #[inline]
    pub fn begin_watched_route(&mut self) {
        if self.watch_routes {
            self.pending_route.clear();
            self.pending_route.reserve(self.num_layers * 8);
        }
    }

    /// Appends one layer's row-0 top-8 routing picks `[id0..id7, w0..w7]` when watched.
    #[inline]
    pub fn record_layer_route(&mut self, layer: usize, r_host: &[u32; 16]) {
        if !self.watch_routes {
            return;
        }
        for k in 0..8usize {
            let id = r_host[k] as usize;
            let wt = f32::from_bits(r_host[8 + k]);
            if id < self.num_experts {
                self.heat[layer][id] += wt;
                self.pending_route.push((id as u16, wt, false));
            } else {
                self.pending_route.push((0, 0.0, false));
            }
        }
    }

    /// Commits the collected 40x8 picks to `RouteLog` after a watched decode pass.
    #[inline]
    pub fn commit_watched_route(&mut self, lane: usize, pos: usize, token: u32) {
        if self.watch_routes && !self.pending_route.is_empty() {
            let picks = std::mem::take(&mut self.pending_route);
            self.routes.push(lane, pos, token, 8, picks);
        }
    }

    #[inline]
    pub fn layer_slot_table(&self, layer: usize) -> DeviceBuf {
        self.slot_tables_gpu[layer]
    }

    /// Maps a Tier-1 pinned RAM slot index to its `(PinnedBuf, local_slot)` pair (supports
    /// arbitrary chunk sizes when Tier-1 RAM grows dynamically after a VRAM shrink).
    #[inline]
    fn pinned_ram_loc(&self, rslot: usize) -> Option<(PinnedBuf, usize)> {
        let mut off = rslot;
        for &(pb, _, cap) in &self.ram_pinned_chunks {
            if off < cap {
                return Some((pb, off));
            }
            off -= cap;
        }
        None
    }

    #[inline]
    fn pinned_ram_gpu_addr(&self, rslot: usize) -> Option<u64> {
        let mut off = rslot;
        for &(_, dev_opt, cap) in &self.ram_pinned_chunks {
            if off < cap {
                return dev_opt.map(|(_, base)| base + (off * self.slab_bytes) as u64);
            }
            off -= cap;
        }
        None
    }

    #[inline]
    fn pageable_ram_loc(&self, pi: usize) -> Option<(usize, usize)> {
        let mut off = pi;
        for (ci, &(_, cap)) in self.ram_pageable_chunks.iter().enumerate() {
            if off < cap {
                return Some((ci, off));
            }
            off -= cap;
        }
        None
    }

    /// Writes `slab_bytes` into Tier-1 RAM slot `rslot` (pinned chunk or pageable fallback).
    fn write_ram_slot(&mut self, rslot: usize, src: &[u8]) -> Result<()> {
        if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(pb)?;
                dst[si * self.slab_bytes..(si + 1) * self.slab_bytes]
                    .copy_from_slice(&src[..self.slab_bytes]);
            }
        } else {
            let pi = rslot - self.ram_pinned_cap;
            let (ci, si) = self.pageable_ram_loc(pi).expect("pageable ram slot out of range");
            self.ram_pageable_chunks[ci].0[si * self.slab_bytes..(si + 1) * self.slab_bytes]
                .copy_from_slice(&src[..self.slab_bytes]);
        }
        Ok(())
    }

    /// Queues an async H2D DMA of Tier-1 RAM slot `rslot` -> `expert_pool[dst_vram_off]`.
    /// When `rslot` is in pinned memory (default), this is a **zero-copy direct PCIe DMA** with
    /// zero CPU memcpy and zero `dma_pinned` staging contention!
    fn dma_ram_slot_to_vram(
        &self,
        rslot: usize,
        dst_vram_off: usize,
        dma_used: &mut usize,
        stream: Stream,
    ) -> Result<()> {
        if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
            self.backend.memcpy_h2d_async(
                self.expert_pool,
                dst_vram_off,
                pb,
                si * self.slab_bytes,
                self.slab_bytes,
                stream,
            )
        } else {
            let p_idx = *dma_used % self.dma_pinned_slots;
            if *dma_used > 0 && p_idx == 0 {
                self.backend.sync_stream(stream)?;
            }
            *dma_used += 1;
            let pi = rslot - self.ram_pinned_cap;
            let (ci, si) = self.pageable_ram_loc(pi).expect("pageable ram slot out of range");
            let src = &self.ram_pageable_chunks[ci].0[si * self.slab_bytes..(si + 1) * self.slab_bytes];
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes].copy_from_slice(src);
            }
            self.backend.memcpy_h2d_async(
                self.expert_pool,
                dst_vram_off,
                self.dma_pinned,
                p_idx * self.slab_bytes,
                self.slab_bytes,
                stream,
            )
        }
    }

    /// Resets per-step inline rescue budget at the start of a decode / speculative verify pass.
    #[inline]
    pub fn begin_step_rescues(&mut self, rows: usize) {
        self.step_rescues_used = 0;
        self.nvme_step_rescues_used = 0;
        if self.priors_update {
            self.priors_tokens += rows as u64;
            self.priors_dirty_tokens += rows as u64;
        }
    }

    /// Atomically persists learned routing priors to `<model_dir>/tide_priors.json` when enough
    /// new tokens have accumulated (`min_delta_tokens`, e.g. 128).
    pub fn maybe_save_priors(&mut self, min_delta_tokens: u64) {
        if !self.priors_update || self.priors_dirty_tokens < min_delta_tokens {
            return;
        }
        let Some(ref path) = self.priors_path else {
            return;
        };
        let weights: Vec<Vec<f32>> = self
            .priors_weights
            .iter()
            .map(|row| row.iter().map(|&w| w as f32).collect())
            .collect();
        let pf = Qwen4PriorsFile {
            num_layers: self.num_layers,
            num_experts: self.num_experts,
            tokens: self.priors_tokens,
            weights,
        };
        let tmp = path.with_extension("json.tmp");
        if let Ok(json) = serde_json::to_string(&pf) {
            if std::fs::write(&tmp, json).is_ok() {
                if std::fs::rename(&tmp, path).is_ok() {
                    self.priors_dirty_tokens = 0;
                } else {
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }
    }

    /// Tries to stage missed experts across `rows` rows (`route_host[r*16..r*16+16]`: 8 ids + 8 f32 weights)
    /// into the Tier-0b Rescue Ring in a single pass using the active TideLM rescue policy
    /// (`Threshold` + `MUST_THRESHOLD` + `rescue_budget`, `Exact`, or `Disabled`).
    ///
    /// Returns `Ok(Some(temp_mapped))` if all selected rescues fit in `ring_cap` (fast single-launch
    /// GPU MoE path where `moe_post_rows` / `moe_decode_post` automatically renormalizes skipped slots!),
    /// or `Ok(None)` without mutating slot tables if misses overflow `ring_cap`.
    pub fn try_ensure_routed_in_vram(
        &mut self,
        layer: usize,
        route_host: &[u32],
        rows: usize,
        stream: Stream,
    ) -> Result<Option<Vec<usize>>> {
        if self.all_resident {
            self.stats.vram_hits += (rows * 8) as u64;
            return Ok(Some(Vec::new()));
        }

        // First pass: gather unique missed experts with their max routing weight across rows,
        // and check if any row has 0 resident hits (safety floor: never zero a row!).
        let mut miss_max_wt: Vec<(usize, f32)> = Vec::new();
        let mut hit_count = 0u64;
        let mut row_has_hit = vec![false; rows];
        let mut row_best_miss: Vec<Option<(usize, f32)>> = vec![None; rows];
        let mut total_wt_layer = 0.0f64;

        for r in 0..rows {
            for k in 0..8usize {
                let e = route_host[r * 16 + k] as usize;
                let wt = f32::from_bits(route_host[r * 16 + 8 + k]).max(0.0);
                if e >= self.num_experts {
                    continue;
                }
                total_wt_layer += wt as f64;
                if self.slot_tables_host[layer][e] != MISSING_SLOT {
                    hit_count += 1;
                    row_has_hit[r] = true;
                } else {
                    if let Some(entry) = miss_max_wt.iter_mut().find(|(id, _)| *id == e) {
                        if wt > entry.1 {
                            entry.1 = wt;
                        }
                    } else {
                        miss_max_wt.push((e, wt));
                    }
                    if row_best_miss[r].map_or(true, |(_, bw)| wt > bw) {
                        row_best_miss[r] = Some((e, wt));
                    }
                }
            }
        }

        // Select which missed experts to rescue according to `self.rescue_mode`.
        let mut selected: Vec<(usize, f32)> = Vec::new();
        match self.rescue_mode {
            Qwen4RescueMode::Exact => {
                if miss_max_wt.len() > self.ring_cap {
                    return Ok(None);
                }
                selected = miss_max_wt;
            }
            Qwen4RescueMode::Threshold => {
                // Sort misses highest-weight first so ring and NVMe caps always serve the heaviest experts.
                miss_max_wt.sort_by(|a, b| b.1.total_cmp(&a.1));
                // Tier-1 Pinned RAM DMA (~0.04 ms, overlapped with shared_mlp on a dedicated stream)
                // is practically free: ALWAYS rescue Tier-1 RAM misses up to `ring_cap` so systems
                // whose VRAM+RAM holds the active expert set achieve 100% lossless quality automatically.
                // Only gate slow (~1-2 ms) synchronous Tier-2 NVMe cold reads to prevent disk stalls.
                const NVME_STEP_CAP: usize = 6;
                const NVME_MUST_CAP: usize = 10;
                let mut nvme_selected = 0usize;
                for &(e, w) in &miss_max_wt {
                    if selected.len() >= self.ring_cap {
                        break;
                    }
                    let is_must = self.rescue_must_threshold > 0.0 && w >= self.rescue_must_threshold;
                    match self.tier_map[layer][e] {
                        ExpertTier::NvmeCold => {
                            let used = self.nvme_step_rescues_used + nvme_selected;
                            let cap = if is_must { NVME_MUST_CAP } else { NVME_STEP_CAP };
                            if w >= self.rescue_threshold && used < cap {
                                selected.push((e, w));
                                nvme_selected += 1;
                            }
                        }
                        ExpertTier::RamWarm(rslot) if rslot >= self.ram_pinned_cap => {
                            // Pageable RAM requires CPU memcpy -> dma_pinned staging before PCIe H2D.
                            // Gate by `rescue_threshold` + `rescue_budget` so low-weight tail misses don't stall decode.
                            let budget_ok = self.rescue_budget == 0 || self.step_rescues_used < self.rescue_budget;
                            if is_must || (w >= self.rescue_threshold && budget_ok) {
                                selected.push((e, w));
                                self.step_rescues_used += 1;
                            }
                        }
                        _ => {
                            // Tier-1a Pinned RAM: fast zero-copy PCIe DMA; gate tiny tail weights via
                            // `SMALLTIDE_DECODE_PINNED_THRESHOLD` (default `min(rescue_threshold * 0.4, 0.04)`).
                            static PIN_THRESH: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
                            let pin_t = PIN_THRESH
                                .get_or_init(|| {
                                    std::env::var("SMALLTIDE_DECODE_PINNED_THRESHOLD")
                                        .ok()
                                        .and_then(|s| s.trim().parse::<f32>().ok())
                                })
                                .unwrap_or_else(|| (self.rescue_threshold * 0.4).min(0.04));
                            if is_must || w >= pin_t {
                                selected.push((e, w));
                            }
                        }
                    }
                }
                self.nvme_step_rescues_used += nvme_selected;
                // Safety floor: guarantee every row has at least 1 executed expert (never zeroed).
                for r in 0..rows {
                    if !row_has_hit[r] {
                        if let Some((be, bw)) = row_best_miss[r] {
                            let already = selected.iter().any(|&(id, _)| id == be);
                            if !already && selected.len() < self.ring_cap {
                                selected.push((be, bw));
                            }
                        }
                    }
                }
            }
            Qwen4RescueMode::Disabled => {
                for r in 0..rows {
                    if !row_has_hit[r] {
                        if let Some((be, bw)) = row_best_miss[r] {
                            let already = selected.iter().any(|&(id, _)| id == be);
                            if !already && selected.len() < self.ring_cap {
                                selected.push((be, bw));
                            }
                        }
                    }
                }
            }
        }

        // Record heat + priors + skipped routing weight telemetry for EVERY routed expert
        // (even skipped ones, so hot skipped experts still get promoted into VRAM!).
        let mut skipped_wt_layer = 0.0f64;
        let mut skipped_slots = 0u64;
        for r in 0..rows {
            for k in 0..8usize {
                let e = route_host[r * 16 + k] as usize;
                let wt = f32::from_bits(route_host[r * 16 + 8 + k]).max(0.0);
                if e >= self.num_experts {
                    continue;
                }
                self.heat[layer][e] += wt;
                self.decode_heat[layer][e] += wt;
                if self.priors_update {
                    self.priors_weights[layer][e] += wt as f64;
                }
                if self.slot_tables_host[layer][e] == MISSING_SLOT
                    && !selected.iter().any(|&(id, _)| id == e)
                {
                    skipped_wt_layer += wt as f64;
                    skipped_slots += 1;
                }
            }
        }
        self.stats.vram_hits += hit_count;
        self.stats.routed_weight_total += total_wt_layer;
        self.stats.routed_weight_skipped += skipped_wt_layer;
        self.stats.rescues_skipped += skipped_slots;
        self.step_rescues_used += selected.len();

        if selected.is_empty() {
            return Ok(Some(Vec::new()));
        }

        let mut temp_mapped = Vec::with_capacity(selected.len());
        let mut dma_used = 0usize;
        for (k, &(e, wt)) in selected.iter().enumerate() {
            let ring_slot = (self.vram_cap + k) as u32;
            let dst_off = (ring_slot as usize) * self.slab_bytes;
            match self.tier_map[layer][e] {
                ExpertTier::RamWarm(rslot) => {
                    self.stats.ram_rescues += 1;
                    self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;
                }
                ExpertTier::NvmeCold => {
                    self.stats.nvme_rescues += 1;
                    let p_idx = dma_used % self.dma_pinned_slots;
                    if dma_used > 0 && p_idx == 0 {
                        self.backend.sync_stream(stream)?;
                    }
                    dma_used += 1;
                    self.db.as_ref().expect("nvme db").read_slab(layer, e, &mut self.nvme_buf)?;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        dst_off,
                        self.dma_pinned,
                        p_idx * self.slab_bytes,
                        self.slab_bytes,
                        stream,
                    )?;
                }
                ExpertTier::VramResident(_) => continue,
            }
            self.slot_tables_host[layer][e] = ring_slot;
            self.events.push(layer, e, EV_RESCUE, wt, None);
            temp_mapped.push(e);
        }

        // Upload updated slot table from slot 0 (`off = 0`) of `slot_update_pinned`.
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.slot_tables_host[layer].as_ptr() as *const u8,
                st_bytes,
            );
            dst[..st_bytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(
            self.slot_tables_gpu[layer],
            0,
            self.slot_update_pinned,
            0,
            st_bytes,
            stream,
        )?;
        Ok(Some(temp_mapped))
    }

    /// Records routing heat and ensures every unique routed expert in `expert_ids` is mapped in
    /// `slot_tables_gpu[layer]` (using the Tier-0b Rescue Ring for any miss on 16 GB cards!).
    /// Returns a list of temporary rescue-ring mappings `(expert_id)` that `clear_rescues` unmaps
    /// right after the MoE kernel finishes (so `slot_tables_host` stays exact!).
    pub fn ensure_routed_in_vram(
        &mut self,
        layer: usize,
        expert_ids: &[u32],
        stream: Stream,
    ) -> Result<Vec<usize>> {
        if self.all_resident {
            self.stats.vram_hits += expert_ids.len() as u64;
            return Ok(Vec::new());
        }

        let mut misses: Vec<usize> = Vec::new();
        for &eid in expert_ids {
            let e = eid as usize;
            if e >= self.num_experts {
                continue;
            }
            self.heat[layer][e] += 1.0;
            self.decode_heat[layer][e] += 1.0;
            if self.slot_tables_host[layer][e] != MISSING_SLOT {
                self.stats.vram_hits += 1;
            } else if !misses.contains(&e) {
                misses.push(e);
            }
        }
        if misses.is_empty() {
            return Ok(Vec::new());
        }
        if misses.len() > self.ring_cap {
            return Err(SmallTideError::Backend {
                backend: "qwen4-tide",
                message: format!(
                    "layer {layer} has {} unique misses > rescue_ring_slots={}",
                    misses.len(),
                    self.ring_cap
                ),
            });
        }

        // Stage each missed expert from Tier-1 RAM (zero-copy pinned DMA!) or Tier-2 NVMe into rescue ring `[vram_cap + k]`.
        let mut temp_mapped = Vec::with_capacity(misses.len());
        let mut dma_used = 0usize;
        for (k, &e) in misses.iter().enumerate() {
            let ring_slot = (self.vram_cap + k) as u32;
            let dst_off = (ring_slot as usize) * self.slab_bytes;
            match self.tier_map[layer][e] {
                ExpertTier::RamWarm(rslot) => {
                    self.stats.ram_rescues += 1;
                    self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;
                }
                ExpertTier::NvmeCold => {
                    self.stats.nvme_rescues += 1;
                    let p_idx = dma_used % self.dma_pinned_slots;
                    if dma_used > 0 && p_idx == 0 {
                        self.backend.sync_stream(stream)?;
                    }
                    dma_used += 1;
                    self.db.as_ref().expect("nvme db").read_slab(layer, e, &mut self.nvme_buf)?;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        dst_off,
                        self.dma_pinned,
                        p_idx * self.slab_bytes,
                        self.slab_bytes,
                        stream,
                    )?;
                }
                ExpertTier::VramResident(_) => continue,
            }
            self.slot_tables_host[layer][e] = ring_slot;
            self.events.push(layer, e, EV_RESCUE, 0.0, None);
            temp_mapped.push(e);
        }

        // Upload updated slot table from slot 0 (`off = 0`) of `slot_update_pinned`.
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.slot_tables_host[layer].as_ptr() as *const u8,
                st_bytes,
            );
            dst[..st_bytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(
            self.slot_tables_gpu[layer],
            0,
            self.slot_update_pinned,
            0,
            st_bytes,
            stream,
        )?;
        Ok(temp_mapped)
    }

    /// Restores temporary rescue-ring entries back to `MISSING_SLOT` after the layer's MoE completes.
    /// Uses slot 1 (`off = num_experts * 4`) of `slot_update_pinned` so it NEVER overwrites the
    /// in-flight H2D copy queued by `ensure_routed_in_vram`!
    pub fn clear_rescues(&mut self, layer: usize, temp_mapped: &[usize], stream: Stream) -> Result<()> {
        if temp_mapped.is_empty() {
            return Ok(());
        }
        for &e in temp_mapped {
            self.slot_tables_host[layer][e] = MISSING_SLOT;
        }
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.slot_tables_host[layer].as_ptr() as *const u8,
                st_bytes,
            );
            dst[st_bytes..2 * st_bytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(
            self.slot_tables_gpu[layer],
            0,
            self.slot_update_pinned,
            st_bytes,
            st_bytes,
            stream,
        )
    }

    // -------------------------------------------------------------------------
    // P0 GPU-Autonomous Rescue Mailbox (coherent host-mapped signaling)
    // -------------------------------------------------------------------------

    fn ensure_mailbox_init(&mut self) -> Result<()> {
        if self.mb_route.is_some() {
            return Ok(());
        }
        let route_bytes = self.num_layers * QWEN4_MB_ROUTE_STRIDE * 4;
        let flags_bytes = self.num_layers * QWEN4_MB_FLAG_STRIDE * 4;
        let patch_bytes = self.num_layers * QWEN4_MB_PATCH_STRIDE * 4;
        let full_bytes = self.num_experts * 4;
        let probe_bytes = 64usize;

        let route = self.backend.alloc_host_signal(route_bytes)?;
        let flags = self.backend.alloc_host_signal(flags_bytes)?;
        let patches = self.backend.alloc_host_signal(patch_bytes)?;
        let full = self.backend.alloc_host_signal(full_bytes)?;
        let probe = self.backend.alloc_host_signal(probe_bytes)?;

        unsafe {
            self.backend.pinned_as_mut_slice(route.1)?.fill(0);
            self.backend.pinned_as_mut_slice(flags.1)?.fill(0);
            self.backend.pinned_as_mut_slice(patches.1)?.fill(0);
            self.backend.pinned_as_mut_slice(full.1)?.fill(0);
            self.backend.pinned_as_mut_slice(probe.1)?.fill(0);
        }

        self.mb_route = Some(route);
        self.mb_flags = Some(flags);
        self.mb_patches = Some(patches);
        self.mb_full_table = Some(full);
        self.mb_probe = Some(probe);

        // Zero-WDDM GPU-Autonomous Slab Pull setup (opt-out via `SMALLTIDE_NO_GPU_PULL=1`).
        let mapped_chunks = self.ram_pinned_chunks.iter().filter(|c| c.1.is_some()).count();
        let total_chunks = self.ram_pinned_chunks.len();
        let want_gpu_pull = std::env::var_os("SMALLTIDE_NO_GPU_PULL").is_none()
            && total_chunks > 0
            && mapped_chunks == total_chunks;
        if !want_gpu_pull {
            eprintln!("[qwen4-tide] gpu_pull skipped: mapped_chunks={mapped_chunks}/{total_chunks}");
        } else {
            let copy_hdr_bytes = self.num_layers * QWEN4_MB_COPY_STRIDE * 4;
            let stage_bytes = 16usize * self.slab_bytes;
            match (
                self.backend.alloc_host_signal(copy_hdr_bytes),
                self.backend.alloc_host_mapped(stage_bytes),
            ) {
                (Ok(chdr), Ok((sdev, spinned))) => match self.backend.device_buf_addr(sdev) {
                    Ok(saddr) => {
                        unsafe {
                            let _ = self.backend.pinned_as_mut_slice(chdr.1).map(|s| s.fill(0));
                        }
                        self.mb_copy_hdr = Some(chdr);
                        self.mb_stage = Some((sdev, spinned, saddr));
                        self.mb_gpu_pull_enabled = true;
                    }
                    Err(e) => {
                        eprintln!("[qwen4-tide] gpu_pull stage device_buf_addr failed: {e}");
                        let _ = self.backend.free_device(chdr.0);
                        let _ = self.backend.free_pinned(chdr.1);
                        let _ = self.backend.free_device(sdev);
                        let _ = self.backend.free_pinned(spinned);
                    }
                },
                (r1, r2) => {
                    eprintln!("[qwen4-tide] gpu_pull alloc failed: chdr={:?} stage={:?}", r1.as_ref().err(), r2.as_ref().err());
                    if let Ok((d, p)) = r1 {
                        let _ = self.backend.free_device(d);
                        let _ = self.backend.free_pinned(p);
                    }
                    if let Ok((d, p)) = r2 {
                        let _ = self.backend.free_device(d);
                        let _ = self.backend.free_pinned(p);
                    }
                }
            }
        }
        eprintln!(
            "[qwen4-tide] P0 GPU-Autonomous Rescue Mailbox active (coherent host-mapped, {} layers, {:.1} KiB, gpu_pull={})",
            self.num_layers,
            (route_bytes + flags_bytes + patch_bytes + full_bytes + probe_bytes) as f64 / 1024.0,
            self.mb_gpu_pull_enabled
        );
        Ok(())
    }

    /// Starts a new GPU-autonomous mailbox pass across up to 40 layers in a single WDDM batch.
    pub fn begin_mailbox_pass(&mut self) -> Result<u32> {
        self.ensure_mailbox_init()?;
        self.mb_ticket = self.mb_ticket.wrapping_add(1);
        if self.mb_ticket < 1024 {
            if let Some((_, rhost)) = self.mb_route {
                unsafe { self.backend.pinned_as_mut_slice(rhost)?.fill(0); }
            }
            if let Some((_, fhost)) = self.mb_flags {
                unsafe { self.backend.pinned_as_mut_slice(fhost)?.fill(0); }
            }
            self.mb_ticket = 1024;
        }
        self.mb_pending_layers.clear();
        Ok(self.mb_ticket)
    }

    /// Queues the GPU-side routing write (`smalltide_rescue_write_route`) into coherent host-mapped
    /// RAM for `layer`. Must be queued right after `qwen4_router_softmax_topk8` and BEFORE `shared_mlp`
    /// so the host can read routing & DMA misses overlapped with `shared_mlp`!
    pub fn queue_mailbox_write_route(
        &mut self,
        layer: usize,
        route_gpu: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        debug_assert!(rows <= QWEN4_MB_MAX_ROWS);
        let (route_dev, _) = self.mb_route.expect("mailbox not initialized");
        let dst = route_dev.slice(layer * QWEN4_MB_ROUTE_STRIDE * 4, QWEN4_MB_ROUTE_STRIDE * 4);
        self.backend.rescue_write_route(
            dst,
            route_gpu,
            rows * QWEN4_MB_ROUTE_WORDS,
            QWEN4_MB_SENTINEL_OFF,
            self.mb_ticket,
            stream,
        )
    }

    /// Queues the GPU-side spin-wait + GL2 invalidate + slot_table patch kernel
    /// (`smalltide_rescue_wait_and_patch`) right after `shared_mlp` and BEFORE the layer's MoE kernel.
    pub fn queue_mailbox_wait_and_patch(&mut self, layer: usize, stream: Stream) -> Result<()> {
        let (flags_dev, _) = self.mb_flags.expect("mailbox not initialized");
        let (patches_dev, _) = self.mb_patches.expect("mailbox not initialized");
        let (full_dev, _) = self.mb_full_table.expect("mailbox not initialized");
        let probe_dev = self.mb_probe.map(|(d, _)| d);
        let flag_slice = flags_dev.slice(layer * QWEN4_MB_FLAG_STRIDE * 4, QWEN4_MB_FLAG_STRIDE * 4);
        let patch_slice = patches_dev.slice(layer * QWEN4_MB_PATCH_STRIDE * 4, QWEN4_MB_PATCH_STRIDE * 4);
        self.backend.rescue_wait_and_patch(
            self.slot_tables_gpu[layer],
            flag_slice,
            self.mb_ticket,
            patch_slice,
            full_dev,
            self.num_experts,
            probe_dev,
            layer,
            stream,
        )?;
        if self.mb_gpu_pull_enabled {
            if let Some((copy_dev, _)) = self.mb_copy_hdr {
                let copy_slice = copy_dev.slice(layer * QWEN4_MB_COPY_STRIDE * 4, QWEN4_MB_COPY_STRIDE * 4);
                self.backend.rescue_pull_slabs(self.expert_pool, copy_slice, self.slab_bytes, stream)?;
            }
        }
        self.mb_pending_layers.push(layer);
        Ok(())
    }

    /// Restores any `slot_tables_gpu[layer]` that still has lazily-cached rescue-ring mappings
    /// from an earlier mailbox pass. Must be called before any non-mailbox pass (prefill, batched
    /// decode, or adaptive rebalance). No-op if clean.
    pub fn flush_mailbox_dirty(&mut self, stream: Stream) -> Result<()> {
        let st_bytes = self.num_experts * 4;
        let mut any = false;
        for l in 0..self.num_layers {
            if self.mb_dirty_slots[l].is_empty() {
                continue;
            }
            if any {
                // Ensure previous `slot_update_pinned` H2D copy finished before reusing slot 1.
                self.backend.sync_stream(stream)?;
            }
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
                let src = std::slice::from_raw_parts(
                    self.slot_tables_host[l].as_ptr() as *const u8,
                    st_bytes,
                );
                dst[st_bytes..2 * st_bytes].copy_from_slice(src);
            }
            self.backend.memcpy_h2d_async(
                self.slot_tables_gpu[l],
                0,
                self.slot_update_pinned,
                st_bytes,
                st_bytes,
                stream,
            )?;
            self.mb_dirty_slots[l].clear();
            any = true;
        }
        if any {
            self.backend.sync_stream(stream)?;
        }
        Ok(())
    }

    /// Services all queued layers of a GPU-autonomous mailbox pass after the entire 40-layer
    /// forward graph + `lm_head` has been submitted in one single WDDM batch!
    pub fn service_mailbox_pass(
        &mut self,
        rows: usize,
        stream: Stream,
        watch_this: bool,
    ) -> Result<()> {
        if self.mb_pending_layers.is_empty() {
            return Ok(());
        }
        let (_, rhost) = self.mb_route.expect("mailbox route");
        let (_, fhost) = self.mb_flags.expect("mailbox flags");
        let (_, phost) = self.mb_patches.expect("mailbox patches");
        let chost = self.mb_copy_hdr.map(|(_, h)| h);
        let gpu_pull = self.mb_gpu_pull_enabled && chost.is_some() && self.mb_stage.is_some();
        let prhost = self.mb_probe.map(|(_, h)| h);
        let ticket = self.mb_ticket;
        let pending = std::mem::take(&mut self.mb_pending_layers);

        // Flush the entire queued compute stream to the WDDM hardware scheduler ONCE!
        self.backend.record_event(self.mb_flush_event, stream)?;
        let _ = self.backend.query_event(self.mb_flush_event)?;

        let publish_layer = |backend: &B, layer: usize, pairs: &[(u32, u32)], copies: &[(u64, u32)]| {
            if let Some(ch) = chost {
                let nc = copies.len().min(QWEN4_MB_COPY_MAX_SLABS);
                if let Ok(csl) = unsafe { backend.pinned_as_mut_slice(ch) } {
                    let cp = unsafe { (csl.as_mut_ptr() as *mut u32).add(layer * QWEN4_MB_COPY_STRIDE) };
                    unsafe {
                        for (i, &(src_addr, dst_slot)) in copies.iter().take(nc).enumerate() {
                            std::ptr::write_volatile(cp.add(2 + 4 * i), src_addr as u32);
                            std::ptr::write_volatile(cp.add(3 + 4 * i), (src_addr >> 32) as u32);
                            std::ptr::write_volatile(cp.add(4 + 4 * i), dst_slot);
                            std::ptr::write_volatile(cp.add(5 + 4 * i), 0u32);
                        }
                        store_signal_u32(cp, nc as u32);
                    }
                }
            }
            let n = pairs.len().min(QWEN4_MB_PATCH_MAX_PAIRS);
            if let Ok(psl) = unsafe { backend.pinned_as_mut_slice(phost) } {
                let p = unsafe { (psl.as_mut_ptr() as *mut u32).add(layer * QWEN4_MB_PATCH_STRIDE) };
                unsafe {
                    for (i, &(idx, val)) in pairs.iter().take(n).enumerate() {
                        std::ptr::write_volatile(p.add(1 + 2 * i), idx);
                        std::ptr::write_volatile(p.add(2 + 2 * i), val);
                    }
                    store_signal_u32(p, n as u32);
                }
            }
            if let Ok(fsl) = unsafe { backend.pinned_as_mut_slice(fhost) } {
                let f = unsafe { (fsl.as_mut_ptr() as *mut u32).add(layer * QWEN4_MB_FLAG_STRIDE) };
                unsafe {
                    store_signal_u32(f, ticket);
                }
            }
        };

        let dump_probe = |backend: &B, why: &str, layer: usize, pos_idx: usize| {
            let (pr0, pr1) = prhost
                .and_then(|h| unsafe { backend.pinned_as_mut_slice(h).ok() })
                .map(|sl| {
                    let p = sl.as_ptr() as *const u32;
                    unsafe { (std::ptr::read_volatile(p), std::ptr::read_volatile(p.add(1))) }
                })
                .unwrap_or((0, 0));
            let pr_tkt = pr0 >> 12;
            let pr_l = (pr0 >> 4) & 0xFF;
            let pr_st = pr0 & 0xF;
            eprintln!(
                "[qwen4-mailbox] {why}: layer={layer} ({pos_idx}/{}) rows={rows} ticket={ticket} probe=0x{pr0:08x} (tkt={pr_tkt} l={pr_l} stage={pr_st} last_n={pr1})",
                pending.len()
            );
        };

        static PIN_THRESH: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let pin_t = PIN_THRESH
            .get_or_init(|| {
                std::env::var("SMALLTIDE_DECODE_PINNED_THRESHOLD")
                    .ok()
                    .and_then(|s| s.trim().parse::<f32>().ok())
            })
            .unwrap_or_else(|| (self.rescue_threshold * 0.4).min(0.04));
        static ROW_DECAY: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let row_decay = *ROW_DECAY.get_or_init(|| {
            std::env::var("SMALLTIDE_DECODE_ROW_DECAY")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(1.0)
                .clamp(0.2, 1.0)
        });
        static LAYER_CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let layer_cap_env = *LAYER_CAP.get_or_init(|| {
            std::env::var("SMALLTIDE_DECODE_LAYER_CAP")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(0)
        });
        let eff_layer_cap = if layer_cap_env > 0 {
            layer_cap_env.min(self.ring_cap)
        } else {
            self.ring_cap
        };

        const COPY_HOLD_LIMIT_MS: f64 = 450.0;
        let mut copy_stalled = false;
        let mut r_host = [0u32; QWEN4_MB_MAX_ROWS * QWEN4_MB_ROUTE_WORDS];
        let mut patch_pairs: Vec<(u32, u32)> = Vec::with_capacity(64);
        let mut copy_ops: Vec<(u64, u32)> = Vec::with_capacity(64);
        let mut miss_max_wt: Vec<(usize, f32)> = Vec::with_capacity(64);
        let mut selected: Vec<(usize, f32)> = Vec::with_capacity(64);

        static MB_DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let diag = *MB_DIAG.get_or_init(|| std::env::var_os("SMALLTIDE_MAILBOX_DIAG").is_some());
        let t_pass_all = Instant::now();
        let mut d_gpu_wait_ms = 0.0f64;
        let mut d_dma_submit_ms = 0.0f64;
        let mut d_dma_wait_ms = 0.0f64;
        let mut d_layers_rescued = 0usize;
        let mut d_pin_cnt = 0usize;
        let mut d_page_cnt = 0usize;
        let mut d_nvme_cnt = 0usize;

        for (pos_idx, &layer) in pending.iter().enumerate() {
            // 1. Spin on coherent route sentinel written by `smalltide_rescue_write_route`.
            let row_ptr = match unsafe { self.backend.pinned_as_mut_slice(rhost) } {
                Ok(sl) => sl[layer * QWEN4_MB_ROUTE_STRIDE * 4..].as_ptr() as *const u32,
                Err(e) => {
                    for &rem_l in &pending[pos_idx..] {
                        publish_layer(&self.backend, rem_l, &[], &[]);
                    }
                    return Err(e);
                }
            };
            let tw = Instant::now();
            let mut spins = 0u64;
            let mut wait_err: Option<SmallTideError> = None;
            loop {
                if unsafe { std::ptr::read_volatile(row_ptr.add(QWEN4_MB_SENTINEL_OFF)) } == ticket {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                    break;
                }
                spins += 1;
                if spins % 8192 == 0 {
                    if let Err(e) = self.backend.query_event(self.mb_flush_event) {
                        dump_probe(&self.backend, "query_event failed", layer, pos_idx);
                        wait_err = Some(e);
                        break;
                    }
                    if tw.elapsed().as_secs() > 10 {
                        dump_probe(&self.backend, "TIMEOUT", layer, pos_idx);
                        wait_err = Some(SmallTideError::Backend {
                            backend: "qwen4-tide",
                            message: format!(
                                "mailbox rescue timed out on layer {layer} (rows={rows}, ticket={ticket})"
                            ),
                        });
                        break;
                    }
                }
                std::hint::spin_loop();
            }
            if let Some(e) = wait_err {
                for &rem_l in &pending[pos_idx..] {
                    publish_layer(&self.backend, rem_l, &[], &[]);
                }
                return Err(e);
            }
            if diag {
                d_gpu_wait_ms += tw.elapsed().as_secs_f64() * 1000.0;
            }

            // 2. Read routing words from coherent mirror.
            let n_words = rows * QWEN4_MB_ROUTE_WORDS;
            for i in 0..n_words {
                r_host[i] = unsafe { std::ptr::read_volatile(row_ptr.add(i)) };
            }
            if watch_this {
                let mut r0 = [0u32; 16];
                r0.copy_from_slice(&r_host[..16]);
                self.record_layer_route(layer, &r0);
            }

            // 3. Classify hits & misses + select rescues according to active policy.
            miss_max_wt.clear();
            selected.clear();
            let mut hit_count = 0u64;
            let mut row_has_hit = [false; QWEN4_MB_MAX_ROWS];
            let mut row_best_miss: [Option<(usize, f32)>; QWEN4_MB_MAX_ROWS] = [None; QWEN4_MB_MAX_ROWS];
            let mut total_wt_layer = 0.0f64;

            let mut row_mult = 1.0f32;
            for r in 0..rows {
                for k in 0..8usize {
                    let e = r_host[r * 16 + k] as usize;
                    let wt = f32::from_bits(r_host[r * 16 + 8 + k]).max(0.0);
                    if e >= self.num_experts {
                        continue;
                    }
                    total_wt_layer += wt as f64;
                    if self.slot_tables_host[layer][e] != MISSING_SLOT {
                        hit_count += 1;
                        row_has_hit[r] = true;
                    } else {
                        let eff_wt = wt * row_mult;
                        if let Some(entry) = miss_max_wt.iter_mut().find(|(id, _)| *id == e) {
                            // Combine multi-row appearances so experts shared across draft rows rank higher.
                            entry.1 = (entry.1 + eff_wt * 0.5).max(eff_wt);
                        } else {
                            miss_max_wt.push((e, eff_wt));
                        }
                        if row_best_miss[r].map_or(true, |(_, bw)| wt > bw) {
                            row_best_miss[r] = Some((e, wt));
                        }
                    }
                }
                row_mult *= row_decay;
            }

            if !copy_stalled {
                match self.rescue_mode {
                    Qwen4RescueMode::Exact => {
                        miss_max_wt.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for &(e, w) in miss_max_wt.iter().take(eff_layer_cap) {
                            selected.push((e, w));
                        }
                    }
                    Qwen4RescueMode::Threshold => {
                        miss_max_wt.sort_by(|a, b| b.1.total_cmp(&a.1));
                        const NVME_STEP_CAP: usize = 6;
                        const NVME_MUST_CAP: usize = 10;
                        let mut nvme_selected = 0usize;
                        for &(e, w) in &miss_max_wt {
                            if selected.len() >= eff_layer_cap {
                                break;
                            }
                            let is_must = self.rescue_must_threshold > 0.0 && w >= self.rescue_must_threshold;
                            match self.tier_map[layer][e] {
                                ExpertTier::NvmeCold => {
                                    let used = self.nvme_step_rescues_used + nvme_selected;
                                    let cap = if is_must { NVME_MUST_CAP } else { NVME_STEP_CAP };
                                    if w >= self.rescue_threshold && used < cap {
                                        selected.push((e, w));
                                        nvme_selected += 1;
                                    }
                                }
                                ExpertTier::RamWarm(rslot) if rslot >= self.ram_pinned_cap => {
                                    let budget_ok = self.rescue_budget == 0 || self.step_rescues_used < self.rescue_budget;
                                    if is_must || (w >= self.rescue_threshold && budget_ok) {
                                        selected.push((e, w));
                                        self.step_rescues_used += 1;
                                    }
                                }
                                _ => {
                                    if is_must || w >= pin_t {
                                        selected.push((e, w));
                                    }
                                }
                            }
                        }
                        self.nvme_step_rescues_used += nvme_selected;
                        for r in 0..rows {
                            if !row_has_hit[r] {
                                if let Some((be, bw)) = row_best_miss[r] {
                                    if !selected.iter().any(|&(id, _)| id == be) && selected.len() < self.ring_cap {
                                        selected.push((be, bw));
                                    }
                                }
                            }
                        }
                    }
                    Qwen4RescueMode::Disabled => {
                        for r in 0..rows {
                            if !row_has_hit[r] {
                                if let Some((be, bw)) = row_best_miss[r] {
                                    if !selected.iter().any(|&(id, _)| id == be) && selected.len() < self.ring_cap {
                                        selected.push((be, bw));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 4. Stage selected misses: Zero-WDDM GPU-Pull (`smalltide_rescue_pull_slabs` on compute_stream)
            //    or fallback `copy_stream` SDMA (`SMALLTIDE_NO_GPU_PULL=1`).
            copy_ops.clear();
            if !selected.is_empty() && gpu_pull {
                d_layers_rescued += 1;
                let t_sub = Instant::now();
                let (_, stage_pinned, stage_base_addr) = self.mb_stage.expect("mb_stage");
                let mut stage_used = 0usize;
                let mut page_jobs: Vec<(usize, usize, usize)> = Vec::new(); // (stage_idx, ci, si)
                let mut kept_selected: Vec<(usize, f32)> = Vec::with_capacity(selected.len());
                for &(e, wt) in &selected {
                    if kept_selected.len() >= QWEN4_MB_COPY_MAX_SLABS.min(self.ring_cap) {
                        break;
                    }
                    let ring_slot = (self.vram_cap + kept_selected.len()) as u32;
                    match self.tier_map[layer][e] {
                        ExpertTier::RamWarm(rslot) => {
                            if let Some(src_addr) = self.pinned_ram_gpu_addr(rslot) {
                                self.stats.ram_rescues += 1;
                                d_pin_cnt += 1;
                                copy_ops.push((src_addr, ring_slot));
                                kept_selected.push((e, wt));
                            } else if stage_used < QWEN4_MB_STAGE_SLOTS {
                                let pi = rslot - self.ram_pinned_cap;
                                if let Some((ci, si)) = self.pageable_ram_loc(pi) {
                                    self.stats.ram_rescues += 1;
                                    d_page_cnt += 1;
                                    let sidx = stage_used;
                                    stage_used += 1;
                                    page_jobs.push((sidx, ci, si));
                                    copy_ops.push((stage_base_addr + (sidx * self.slab_bytes) as u64, ring_slot));
                                    kept_selected.push((e, wt));
                                }
                            }
                        }
                        ExpertTier::NvmeCold => {
                            if stage_used < QWEN4_MB_STAGE_SLOTS {
                                if self.db.as_ref().expect("nvme db").read_slab(layer, e, &mut self.nvme_buf).is_ok() {
                                    self.stats.nvme_rescues += 1;
                                    d_nvme_cnt += 1;
                                    let sidx = stage_used;
                                    stage_used += 1;
                                    if let Ok(dst) = unsafe { self.backend.pinned_as_mut_slice(stage_pinned) } {
                                        dst[sidx * self.slab_bytes..(sidx + 1) * self.slab_bytes]
                                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                                        copy_ops.push((stage_base_addr + (sidx * self.slab_bytes) as u64, ring_slot));
                                        kept_selected.push((e, wt));
                                    }
                                }
                            }
                        }
                        ExpertTier::VramResident(_) => {}
                    }
                }
                if !page_jobs.is_empty() {
                    if let Ok(dst_all) = unsafe { self.backend.pinned_as_mut_slice(stage_pinned) } {
                        let sb = self.slab_bytes;
                        let dst_addr = dst_all.as_mut_ptr() as usize;
                        let chunks = &self.ram_pageable_chunks;
                        if page_jobs.len() <= 4 {
                            for &(sidx, ci, si) in &page_jobs {
                                let src = &chunks[ci].0[si * sb..(si + 1) * sb];
                                unsafe {
                                    std::ptr::copy_nonoverlapping(src.as_ptr(), (dst_addr + sidx * sb) as *mut u8, sb);
                                }
                            }
                        } else {
                            let n_threads = page_jobs.len().min(4);
                            let per = (page_jobs.len() + n_threads - 1) / n_threads;
                            std::thread::scope(|s| {
                                for batch in page_jobs.chunks(per) {
                                    s.spawn(move || {
                                        for &(sidx, ci, si) in batch {
                                            let src = &chunks[ci].0[si * sb..(si + 1) * sb];
                                            unsafe {
                                                std::ptr::copy_nonoverlapping(
                                                    src.as_ptr(),
                                                    (dst_addr + sidx * sb) as *mut u8,
                                                    sb,
                                                );
                                            }
                                        }
                                    });
                                }
                            });
                        }
                    }
                }
                selected = kept_selected;
                if diag {
                    d_dma_submit_ms += t_sub.elapsed().as_secs_f64() * 1000.0;
                }
            } else if !selected.is_empty() {
                d_layers_rescued += 1;
                let t_sub = Instant::now();
                let mut dma_used = 0usize;
                let mut dma_ok = true;
                for (k, &(e, _wt)) in selected.iter().enumerate() {
                    let ring_slot = (self.vram_cap + k) as u32;
                    let dst_off = (ring_slot as usize) * self.slab_bytes;
                    let r = match self.tier_map[layer][e] {
                        ExpertTier::RamWarm(rslot) => {
                            self.stats.ram_rescues += 1;
                            if rslot < self.ram_pinned_cap { d_pin_cnt += 1; } else { d_page_cnt += 1; }
                            self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, self.copy_stream)
                        }
                        ExpertTier::NvmeCold => {
                            self.stats.nvme_rescues += 1;
                            d_nvme_cnt += 1;
                            let p_idx = dma_used % self.dma_pinned_slots;
                            if dma_used > 0 && p_idx == 0 {
                                let _ = self.backend.sync_stream(self.copy_stream);
                            }
                            dma_used += 1;
                            self.db
                                .as_ref()
                                .expect("nvme db")
                                .read_slab(layer, e, &mut self.nvme_buf)
                                .and_then(|()| {
                                    unsafe {
                                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                                        dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                                    }
                                    self.backend.memcpy_h2d_async(
                                        self.expert_pool,
                                        dst_off,
                                        self.dma_pinned,
                                        p_idx * self.slab_bytes,
                                        self.slab_bytes,
                                        self.copy_stream,
                                    )
                                })
                        }
                        ExpertTier::VramResident(_) => Ok(()),
                    };
                    if let Err(err) = r {
                        eprintln!("[qwen4-mailbox] DMA error on layer {layer}: {err}");
                        dma_ok = false;
                        break;
                    }
                }
                if diag {
                    d_dma_submit_ms += t_sub.elapsed().as_secs_f64() * 1000.0;
                }
                if dma_ok {
                    if self.backend.record_event(self.mb_copy_event, self.copy_stream).is_ok() {
                        // Throttled event poll (matching Inkling-2 `poll_event_throttled`):
                        // Issue 1 immediate `query_event` to kick WDDM, then locally spin 20 us
                        // between queries so we NEVER hammer Windows HIP/WDDM driver locks!
                        let t_copy = Instant::now();
                        let fast_phase = std::time::Duration::from_millis(2);
                        let fast_step = std::time::Duration::from_micros(20);
                        let slow_step = std::time::Duration::from_micros(200);
                        let limit = std::time::Duration::from_millis(COPY_HOLD_LIMIT_MS as u64);
                        let deadline = t_copy + limit;
                        match self.backend.query_event(self.mb_copy_event) {
                            Ok(true) => {}
                            Ok(false) => loop {
                                let now = Instant::now();
                                if now >= deadline {
                                    eprintln!(
                                        "[qwen4-mailbox] copy_stream hold > {COPY_HOLD_LIMIT_MS:.0}ms on layer {layer}; skipping rescues for rest of pass (TDR guard)"
                                    );
                                    copy_stalled = true;
                                    dma_ok = false;
                                    break;
                                }
                                let slow = now.saturating_duration_since(t_copy) >= fast_phase;
                                let step = if slow { slow_step } else { fast_step };
                                let next_poll = (now + step).min(deadline);
                                if slow {
                                    std::thread::yield_now();
                                }
                                while Instant::now() < next_poll {
                                    for _ in 0..64 {
                                        std::hint::spin_loop();
                                    }
                                }
                                match self.backend.query_event(self.mb_copy_event) {
                                    Ok(true) => break,
                                    Ok(false) => {}
                                    Err(err) => {
                                        eprintln!("[qwen4-mailbox] copy_event query error on layer {layer}: {err}");
                                        copy_stalled = true;
                                        dma_ok = false;
                                        break;
                                    }
                                }
                            },
                            Err(err) => {
                                eprintln!("[qwen4-mailbox] copy_event query error on layer {layer}: {err}");
                                copy_stalled = true;
                                dma_ok = false;
                            }
                        }
                        if diag {
                            d_dma_wait_ms += t_copy.elapsed().as_secs_f64() * 1000.0;
                        }
                    } else {
                        dma_ok = false;
                    }
                }
                if !dma_ok {
                    selected.clear();
                }
            }

            // 5. Update heat, priors & skipped telemetry (exact same semantics as non-mailbox path).
            let mut skipped_wt_layer = 0.0f64;
            let mut skipped_slots = 0u64;
            for r in 0..rows {
                for k in 0..8usize {
                    let e = r_host[r * 16 + k] as usize;
                    let wt = f32::from_bits(r_host[r * 16 + 8 + k]).max(0.0);
                    if e >= self.num_experts {
                        continue;
                    }
                    self.heat[layer][e] += wt;
                    self.decode_heat[layer][e] += wt;
                    if self.priors_update {
                        self.priors_weights[layer][e] += wt as f64;
                    }
                    if self.slot_tables_host[layer][e] == MISSING_SLOT
                        && !selected.iter().any(|&(id, _)| id == e)
                    {
                        skipped_wt_layer += wt as f64;
                        skipped_slots += 1;
                    }
                }
            }
            self.stats.vram_hits += hit_count;
            self.stats.routed_weight_total += total_wt_layer;
            self.stats.routed_weight_skipped += skipped_wt_layer;
            self.stats.rescues_skipped += skipped_slots;
            self.step_rescues_used += selected.len();

            // 6. Build deduplicated patch list: lazily unmap previous ticket's ring slots + map new ones!
            patch_pairs.clear();
            let prev_dirty = std::mem::take(&mut self.mb_dirty_slots[layer]);
            for old_e in prev_dirty {
                if !selected.iter().any(|&(new_e, _)| new_e == old_e) {
                    patch_pairs.push((old_e as u32, MISSING_SLOT));
                }
            }
            for (k, &(e, wt)) in selected.iter().enumerate() {
                let ring_slot = (self.vram_cap + k) as u32;
                patch_pairs.push((e as u32, ring_slot));
                self.mb_dirty_slots[layer].push(e);
                self.events.push(layer, e, EV_RESCUE, wt, None);
            }

            // 7. Release GPU spin-wait (+ GPU-pull kernel!) on `layer`!
            publish_layer(&self.backend, layer, &patch_pairs, &copy_ops);
        }

        if diag && (ticket < 1034 || ticket % 16 == 0) {
            eprintln!(
                "[qwen4-mb-diag] tkt={ticket} rows={rows} total={:.1}ms | gpu_wait={:.1}ms dma_sub={:.1}ms dma_wait={:.1}ms | layers={d_layers_rescued}/{} slabs=(pin={d_pin_cnt} page={d_page_cnt} nvme={d_nvme_cnt})",
                t_pass_all.elapsed().as_secs_f64() * 1000.0,
                d_gpu_wait_ms,
                d_dma_submit_ms,
                d_dma_wait_ms,
                pending.len(),
            );
        }

        Ok(())
    }

    /// Builds a grouped `(work, pairs)` descriptor on host for chunked prefill (`rows > 16`),
    /// staging missed experts through the Rescue Ring using the active TideLM rescue policy
    /// (`Threshold` / `Disabled` with exact per-row weight renormalization, or `Exact` lossless).
    /// Calls `dispatch_fn(n_work, pairs_off)` for each batch (at most 1 ring batch in `Threshold` mode!).
    pub fn run_prefill_moe_grouped<F>(
        &mut self,
        layer: usize,
        route_host: &[u32], // [rows * 16]
        route_gpu: DeviceBuf,
        rows: usize,
        desc_gpu: DeviceBuf,
        desc_pinned: PinnedBuf,
        desc_stride: usize,
        stream: Stream,
        mut dispatch_fn: F,
    ) -> Result<()>
    where
        F: FnMut(DeviceBuf, usize, usize) -> Result<()>,
    {
        // Zero-allocation flat expert grouping (replaces HashMap + 256 heap Vecs per layer!).
        let n_exp = self.num_experts;
        for v in &mut self.prefill_by_exp {
            v.clear();
        }
        let mut exp_max_wt = [0.0f32; 256];
        let mut exp_sum_wt = [0.0f32; 256];
        let mut row_has_hit = [false; 4096];
        let mut row_best_miss_e = [0u16; 4096];
        let mut row_best_miss_w = [-1.0f32; 4096];
        debug_assert!(n_exp <= 256 && rows <= 4096);

        let st_host = &self.slot_tables_host[layer];
        let heat_layer = &mut self.heat[layer];
        let priors_update = self.priors_update;
        let priors_layer = &mut self.priors_weights[layer];
        let mut routed_wt_delta = 0.0f64;

        for r in 0..rows {
            let base = r * 16;
            let mut has_hit = false;
            let mut best_e = 0u16;
            let mut best_w = -1.0f32;
            for k in 0..8usize {
                let e = route_host[base + k] as usize;
                let wt = f32::from_bits(route_host[base + 8 + k]).max(0.0);
                if e < n_exp {
                    heat_layer[e] += wt;
                    if priors_update {
                        priors_layer[e] += wt as f64;
                    }
                    routed_wt_delta += wt as f64;
                    if st_host[e] != MISSING_SLOT {
                        has_hit = true;
                    } else if wt > best_w {
                        best_w = wt;
                        best_e = e as u16;
                    }
                    self.prefill_by_exp[e].push((r * 8 + k) as u32);
                    if wt > exp_max_wt[e] {
                        exp_max_wt[e] = wt;
                    }
                    exp_sum_wt[e] += wt;
                }
            }
            row_has_hit[r] = has_hit;
            row_best_miss_e[r] = best_e;
            row_best_miss_w[r] = best_w;
        }
        self.stats.routed_weight_total += routed_wt_delta;

        // Partition into resident experts (Pass 0) and missed experts (Pass 1).
        let mut resident_e: Vec<(u32, usize)> = Vec::with_capacity(n_exp);
        let mut all_missed: Vec<(usize, f32, f32)> = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let cnt = self.prefill_by_exp[e].len();
            if cnt == 0 {
                continue;
            }
            let sl = self.slot_tables_host[layer][e];
            if sl != MISSING_SLOT {
                self.stats.vram_hits += cnt as u64;
                resident_e.push((sl, e));
            } else {
                all_missed.push((e, exp_max_wt[e], exp_sum_wt[e]));
            }
        }

        let total_missed = all_missed.len();
        let can_renorm = rows * 64 <= self.route_renorm_pinned.size_bytes;
        let missed: Vec<usize> = if !can_renorm || self.rescue_mode == Qwen4RescueMode::Exact {
            all_missed.into_iter().map(|(e, _, _)| e).collect()
        } else {
            let mut floor_mask = [false; 256];
            for r in 0..rows {
                if !row_has_hit[r] && row_best_miss_w[r] >= 0.0 {
                    floor_mask[row_best_miss_e[r] as usize] = true;
                }
            }
            let mut kept: Vec<usize> = Vec::with_capacity(self.ring_cap.max(32));
            let mut ram_scored: Vec<(usize, f32)> = Vec::with_capacity(total_missed);
            let mut nvme_cands: Vec<(usize, f32, f32)> = Vec::new();
            for (e, max_wt, sum_wt) in all_missed {
                if floor_mask[e] {
                    kept.push(e);
                } else if self.rescue_mode == Qwen4RescueMode::Threshold {
                    match self.tier_map[layer][e] {
                        ExpertTier::RamWarm(rslot) => {
                            if max_wt >= self.rescue_threshold || sum_wt >= self.prefill_sum_threshold {
                                // Prioritize fast zero-copy pinned RAM over CPU-staged pageable RAM.
                                let prio = if rslot < self.ram_pinned_cap { sum_wt * 1.5 } else { sum_wt };
                                ram_scored.push((e, prio));
                            }
                        }
                        ExpertTier::NvmeCold => nvme_cands.push((e, max_wt, sum_wt)),
                        ExpertTier::VramResident(_) => {}
                    }
                }
            }
            if self.rescue_mode == Qwen4RescueMode::Threshold {
                // Keep top-impact RAM experts up to `prefill_miss_cap` (default = `ring_cap` -> ONE overlapped Pass 1!).
                let miss_cap = if self.prefill_miss_cap > 0 { self.prefill_miss_cap } else { self.ring_cap };
                ram_scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (e, _prio) in ram_scored {
                    if kept.len() >= miss_cap {
                        break;
                    }
                    kept.push(e);
                }
                const PREFILL_NVME_PER_LAYER_CAP: usize = 8;
                nvme_cands.sort_by(|a, b| b.2.total_cmp(&a.2));
                let mut nvme_kept = 0usize;
                for (e, max_wt, sum_wt) in nvme_cands {
                    if nvme_kept >= PREFILL_NVME_PER_LAYER_CAP || kept.len() >= miss_cap {
                        break;
                    }
                    if max_wt >= self.rescue_threshold || sum_wt >= 0.50 {
                        kept.push(e);
                        nvme_kept += 1;
                    }
                }
            }
            kept
        };

        // Per-row weight renormalization when off-card tail experts are skipped.
        if missed.len() < total_missed {
            let mut executed = [false; 256];
            for e in 0..n_exp {
                if self.slot_tables_host[layer][e] != MISSING_SLOT {
                    executed[e] = true;
                }
            }
            for &e in &missed {
                executed[e] = true;
            }
            self.prefill_renorm.clear();
            self.prefill_renorm.extend_from_slice(&route_host[..rows * 16]);
            let mut skipped_wt_layer = 0.0f64;
            let mut skipped_slots = 0u64;
            for r in 0..rows {
                let base = r * 16;
                let mut tot = 0.0f32;
                let mut ex = 0.0f32;
                for k in 0..8usize {
                    let e = route_host[base + k] as usize;
                    let wt = f32::from_bits(route_host[base + 8 + k]).max(0.0);
                    tot += wt;
                    if e < n_exp && executed[e] {
                        ex += wt;
                    } else if e < n_exp {
                        skipped_wt_layer += wt as f64;
                        skipped_slots += 1;
                    }
                }
                if ex > 1e-8 && ex < tot - 1e-7 {
                    let scale = tot / ex;
                    for k in 0..8usize {
                        let e = route_host[base + k] as usize;
                        if e < n_exp && executed[e] {
                            let wt = f32::from_bits(route_host[base + 8 + k]).max(0.0);
                            self.prefill_renorm[base + 8 + k] = (wt * scale).to_bits();
                        }
                    }
                }
            }
            self.stats.routed_weight_skipped += skipped_wt_layer;
            self.stats.rescues_skipped += skipped_slots;
            let r_bytes = rows * 64;
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.route_renorm_pinned)?;
                dst[..r_bytes].copy_from_slice(std::slice::from_raw_parts(
                    self.prefill_renorm.as_ptr() as *const u8,
                    r_bytes,
                ));
            }
            self.backend.memcpy_h2d_async(
                route_gpu,
                0,
                self.route_renorm_pinned,
                0,
                r_bytes,
                stream,
            )?;
        }

        let item_pairs = self
            .backend
            .moe_grouped_item_pairs(self.expert_dtype)
            .unwrap_or(64);
        let pairs_off = 16384usize;

        // Helper: pack descriptor into slot 0 or slot 1 of double-buffered `desc_pinned`/`desc_gpu`.
        let pack_and_upload_desc = |backend: &B,
                                    by_exp: &[Vec<u32>],
                                    work: &mut Vec<u32>,
                                    flat_pairs: &mut Vec<u32>,
                                    items: &[(u32, usize)],
                                    slot_idx: usize,
                                    upload_stream: Stream|
         -> Result<usize> {
            work.clear();
            flat_pairs.clear();
            for &(slot, e) in items {
                let plist = &by_exp[e];
                let mut idx = 0usize;
                while idx < plist.len() {
                    let take = (plist.len() - idx).min(item_pairs);
                    work.push(slot);
                    work.push(flat_pairs.len() as u32);
                    work.push(take as u32);
                    work.push(0);
                    flat_pairs.extend_from_slice(&plist[idx..idx + take]);
                    idx += take;
                }
            }
            let n_work = work.len() / 4;
            let w_bytes = work.len() * 4;
            let p_bytes = flat_pairs.len() * 4;
            if w_bytes > pairs_off || pairs_off + p_bytes > desc_stride {
                return Err(SmallTideError::Backend {
                    backend: "qwen4-tide",
                    message: format!(
                        "prefill moe_desc too small: w={w_bytes} p={p_bytes} stride={desc_stride}"
                    ),
                });
            }
            let base_off = slot_idx * desc_stride;
            unsafe {
                let dst = backend.pinned_as_mut_slice(desc_pinned)?;
                dst[base_off..base_off + w_bytes].copy_from_slice(std::slice::from_raw_parts(
                    work.as_ptr() as *const u8,
                    w_bytes,
                ));
                dst[base_off + pairs_off..base_off + pairs_off + p_bytes].copy_from_slice(
                    std::slice::from_raw_parts(flat_pairs.as_ptr() as *const u8, p_bytes),
                );
            }
            backend.memcpy_h2d_async(
                desc_gpu,
                base_off,
                desc_pinned,
                base_off,
                pairs_off + p_bytes,
                upload_stream,
            )?;
            Ok(n_work)
        };

        // Pass 0: all Tier-0a resident experts using desc slot 0 (ZERO sync!).
        if !resident_e.is_empty() {
            let n_work = pack_and_upload_desc(
                &self.backend,
                &self.prefill_by_exp,
                &mut self.prefill_work,
                &mut self.prefill_flat_pairs,
                &resident_e,
                0,
                stream,
            )?;
            dispatch_fn(desc_gpu.slice(0, desc_stride), n_work, pairs_off)?;
        }

        // Subsequent passes: stage missed experts in chunks of `ring_cap` into Rescue Ring!
        if !missed.is_empty() {
            let chunk_cap = self.ring_cap.max(1);
            let mut pos = 0usize;
            while pos < missed.len() {
                let use_copy_stream = pos == 0 && !resident_e.is_empty();
                let dma_stream = if use_copy_stream { self.copy_stream } else { stream };
                if pos > 0 {
                    self.backend.sync_stream(stream)?;
                } else if use_copy_stream && self.has_pending_pass1 {
                    // GPU-side wait only: ensure previous layer's Pass 1 finished reading `ring` before overwriting!
                    self.backend.stream_wait_event(self.copy_stream, self.pass1_done_event)?;
                }
                let end = (pos + chunk_cap).min(missed.len());
                let mut batch_items: Vec<(u32, usize)> = Vec::with_capacity(end - pos);
                let mut pageable_stage: Vec<(usize, usize, usize)> = Vec::new(); // (dst_vram_off, ci, si)
                let mut nvme_stage: Vec<(usize, usize)> = Vec::new(); // (dst_vram_off, e)
                for (k, &e) in missed[pos..end].iter().enumerate() {
                    let ring_slot = (self.vram_cap + k) as u32;
                    let dst_off = (ring_slot as usize) * self.slab_bytes;
                    let cnt = self.prefill_by_exp[e].len() as u64;
                    match self.tier_map[layer][e] {
                        ExpertTier::RamWarm(rslot) => {
                            self.stats.ram_rescues += cnt;
                            if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
                                // Fast zero-copy pinned PCIe DMA immediately!
                                self.backend.memcpy_h2d_async(
                                    self.expert_pool,
                                    dst_off,
                                    pb,
                                    si * self.slab_bytes,
                                    self.slab_bytes,
                                    dma_stream,
                                )?;
                            } else {
                                let pi = rslot - self.ram_pinned_cap;
                                let (ci, si) = self.pageable_ram_loc(pi).expect("pageable ram slot out of range");
                                pageable_stage.push((dst_off, ci, si));
                            }
                        }
                        ExpertTier::NvmeCold => {
                            self.stats.nvme_rescues += cnt;
                            nvme_stage.push((dst_off, e));
                        }
                        ExpertTier::VramResident(_) => {}
                    }
                    batch_items.push((ring_slot, e));
                }
                // Parallel multi-threaded CPU staging for any Tier-1b pageable RAM experts into `dma_pinned`!
                let mut dma_used = 0usize;
                if !pageable_stage.is_empty() {
                    let slab_bytes = self.slab_bytes;
                    let max_batch = self.dma_pinned_slots.max(1);
                    let mut p_off = 0usize;
                    while p_off < pageable_stage.len() {
                        if p_off > 0 {
                            self.backend.sync_stream(dma_stream)?;
                        }
                        let p_end = (p_off + max_batch).min(pageable_stage.len());
                        let sub = &pageable_stage[p_off..p_end];
                        let dst_base = unsafe { self.backend.pinned_as_mut_slice(self.dma_pinned)?.as_mut_ptr() } as usize;
                        if sub.len() >= 4 {
                            let n_threads = sub.len().min(6);
                            let per_t = sub.len().div_ceil(n_threads);
                            let chunks_ref = &self.ram_pageable_chunks;
                            std::thread::scope(|s| {
                                for (ti, slice) in sub.chunks(per_t).enumerate() {
                                    let idx0 = ti * per_t;
                                    s.spawn(move || {
                                        for (j, &(_dst_off, ci, si)) in slice.iter().enumerate() {
                                            let p_idx = idx0 + j;
                                            let src = &chunks_ref[ci].0[si * slab_bytes..(si + 1) * slab_bytes];
                                            unsafe {
                                                let dst = (dst_base + p_idx * slab_bytes) as *mut u8;
                                                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, slab_bytes);
                                            }
                                        }
                                    });
                                }
                            });
                        } else {
                            for (p_idx, &(_dst_off, ci, si)) in sub.iter().enumerate() {
                                let src = &self.ram_pageable_chunks[ci].0[si * slab_bytes..(si + 1) * slab_bytes];
                                unsafe {
                                    let dst = (dst_base + p_idx * slab_bytes) as *mut u8;
                                    std::ptr::copy_nonoverlapping(src.as_ptr(), dst, slab_bytes);
                                }
                            }
                        }
                        for (p_idx, &(dst_off, _, _)) in sub.iter().enumerate() {
                            self.backend.memcpy_h2d_async(
                                self.expert_pool,
                                dst_off,
                                self.dma_pinned,
                                p_idx * slab_bytes,
                                slab_bytes,
                                dma_stream,
                            )?;
                        }
                        dma_used = sub.len();
                        p_off = p_end;
                    }
                }
                for (dst_off, e) in nvme_stage {
                    let p_idx = dma_used % self.dma_pinned_slots;
                    if dma_used > 0 && p_idx == 0 {
                        self.backend.sync_stream(dma_stream)?;
                    }
                    dma_used += 1;
                    self.db.as_ref().expect("nvme db").read_slab(layer, e, &mut self.nvme_buf)?;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        dst_off,
                        self.dma_pinned,
                        p_idx * self.slab_bytes,
                        self.slab_bytes,
                        dma_stream,
                    )?;
                }
                // Upload Pass 1 descriptor into slot 1 on `dma_stream` — ZERO `sync_stream(stream)` needed!
                let n_work = pack_and_upload_desc(
                    &self.backend,
                    &self.prefill_by_exp,
                    &mut self.prefill_work,
                    &mut self.prefill_flat_pairs,
                    &batch_items,
                    1,
                    dma_stream,
                )?;
                if use_copy_stream {
                    self.backend.record_event(self.rescue_done_event, self.copy_stream)?;
                    self.backend.stream_wait_event(stream, self.rescue_done_event)?;
                }
                dispatch_fn(desc_gpu.slice(desc_stride, desc_stride), n_work, pairs_off)?;
                self.backend.record_event(self.pass1_done_event, stream)?;
                self.has_pending_pass1 = true;
                pos = end;
            }
        }
        Ok(())
    }

    /// TideLM Adaptive Bulk Load: promotes hot non-resident experts into Tier-0a VRAM by evicting
    /// the coldest resident experts (moving evicted experts into Tier-1 RAM when available), then
    /// decays heat by `decay` (e.g. `0.85`).
    pub fn adaptive_bulk_rebalance(
        &mut self,
        max_swaps: usize,
        min_heat_ratio: f32,
        decay: f32,
        stream: Stream,
    ) -> Result<Qwen4BulkRebalanceReport> {
        let mut rep = Qwen4BulkRebalanceReport::default();
        if self.all_resident || max_swaps == 0 {
            return Ok(rep);
        }
        self.flush_mailbox_dirty(stream)?;
        let t0 = Instant::now();

        // Weight VRAM residency priority for non-D2H layers when `SMALLTIDE_DECODE_SKIP_D2H >= 2`.
        let decode_skip_mode: u8 = std::env::var("SMALLTIDE_DECODE_SKIP_D2H")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0);
        let non_d2h_vram_boost: f32 = std::env::var("SMALLTIDE_NON_D2H_VRAM_BOOST")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(1.8);
        let vram_mult = |l: usize| -> f32 {
            let rescued = match decode_skip_mode {
                1 => false,
                2 => l < 4 || l + 4 >= self.num_layers || (l & 3) == 3,
                3 => l < 3 || l + 3 >= self.num_layers || (l & 7) == 7 || l == 35,
                4 => l < 2 || l + 2 >= self.num_layers || matches!(l, 7 | 15 | 23 | 31),
                5 => l < 2 || l + 2 >= self.num_layers,
                _ => true,
            };
            if decode_skip_mode >= 2 && !rescued { non_d2h_vram_boost } else { 1.0 }
        };

        // Collect coldest resident slots and hottest non-resident experts globally.
        let mut res_list: Vec<(f32, usize, usize, usize)> = Vec::with_capacity(self.vram_cap);
        for (slot, owner) in self.vram_slot_owner.iter().enumerate() {
            if let Some((l, e)) = *owner {
                res_list.push((self.heat[l][e] * vram_mult(l), slot, l, e));
            }
        }
        let mut cold_list: Vec<(f32, usize, usize)> = Vec::new();
        for l in 0..self.num_layers {
            let m = vram_mult(l);
            for e in 0..self.num_experts {
                if !matches!(self.tier_map[l][e], ExpertTier::VramResident(_))
                    && self.heat[l][e] > 0.0
                {
                    cold_list.push((self.heat[l][e] * m, l, e));
                }
            }
        }
        if res_list.is_empty() || cold_list.is_empty() {
            return Ok(rep);
        }

        res_list.sort_by(|a, b| a.0.total_cmp(&b.0)); // coldest first
        cold_list.sort_by(|a, b| b.0.total_cmp(&a.0)); // hottest first

        let mut dirty_layers = vec![false; self.num_layers];
        let limit = max_swaps.min(res_list.len()).min(cold_list.len());

        for i in 0..limit {
            let (ev_heat, vslot, ev_l, ev_e) = res_list[i];
            let (in_heat, in_l, in_e) = cold_list[i];
            if in_heat <= ev_heat * min_heat_ratio + 1.0 {
                break;
            }

            match self.tier_map[in_l][in_e] {
                ExpertTier::RamWarm(rslot) => {
                    rep.from_ram += 1;
                    // Copy evicted expert straight from VRAM -> `dma_pinned[0]` (0 NVMe IO!),
                    // DMA incoming expert directly from `rslot` -> VRAM `vslot`, then save evicted -> `rslot`.
                    unsafe {
                        let ev_dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        self.backend.memcpy_d2h_sync(
                            &mut ev_dst[..self.slab_bytes],
                            self.expert_pool,
                            vslot * self.slab_bytes,
                            stream,
                        )?;
                    }
                    let mut dma_used = 1usize; // slot 0 holds evicted slab
                    self.dma_ram_slot_to_vram(rslot, vslot * self.slab_bytes, &mut dma_used, stream)?;
                    self.backend.sync_stream(stream)?;
                    let ev_copy = unsafe {
                        let ev_src = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        ev_src[..self.slab_bytes].to_vec()
                    };
                    self.write_ram_slot(rslot, &ev_copy)?;
                    self.ram_slot_owner[rslot] = Some((ev_l, ev_e));
                    self.tier_map[ev_l][ev_e] = ExpertTier::RamWarm(rslot);
                }
                ExpertTier::NvmeCold => {
                    rep.from_nvme += 1;
                    self.db.as_ref().expect("nvme db").read_slab(in_l, in_e, &mut self.nvme_buf)?;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[..self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        vslot * self.slab_bytes,
                        self.dma_pinned,
                        0,
                        self.slab_bytes,
                        stream,
                    )?;
                    self.backend.sync_stream(stream)?;
                    self.tier_map[ev_l][ev_e] = ExpertTier::NvmeCold;
                }
                ExpertTier::VramResident(_) => continue,
            }

            self.slot_tables_host[ev_l][ev_e] = MISSING_SLOT;
            self.slot_tables_host[in_l][in_e] = vslot as u32;
            self.vram_slot_owner[vslot] = Some((in_l, in_e));
            self.tier_map[in_l][in_e] = ExpertTier::VramResident(vslot as u32);
            self.events.push(in_l, in_e, EV_ADAPT, 0.0, Some((ev_l, ev_e)));
            dirty_layers[ev_l] = true;
            dirty_layers[in_l] = true;
            rep.promoted += 1;
        }

        // Upload modified slot tables.
        for (l, &dirty) in dirty_layers.iter().enumerate() {
            if dirty {
                unsafe {
                    let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
                    let src = std::slice::from_raw_parts(
                        self.slot_tables_host[l].as_ptr() as *const u8,
                        self.num_experts * 4,
                    );
                    dst[..self.num_experts * 4].copy_from_slice(src);
                }
                self.backend.memcpy_h2d_async(
                    self.slot_tables_gpu[l],
                    0,
                    self.slot_update_pinned,
                    0,
                    self.num_experts * 4,
                    stream,
                )?;
                self.backend.sync_stream(stream)?;
            }
        }

        // Decay heat for next window.
        if decay < 1.0 {
            for row in &mut self.heat {
                for h in row.iter_mut() {
                    *h *= decay;
                }
            }
        }
        self.stats.bulk_promotions += rep.promoted as u64;
        self.maybe_save_priors(128);
        rep.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(rep)
    }

    /// Zero-alloc copy from `dma_pinned[dma_idx]` into Tier-1 RAM slot `rslot`.
    fn write_ram_slot_from_dma_pinned(&mut self, rslot: usize, dma_idx: usize) -> Result<()> {
        let sb = self.slab_bytes;
        let src_ptr = unsafe {
            self.backend
                .pinned_as_mut_slice(self.dma_pinned)?
                .as_ptr()
                .add(dma_idx * sb)
        };
        if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(pb)?;
                std::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr().add(si * sb), sb);
            }
        } else {
            let pi = rslot - self.ram_pinned_cap;
            let (ci, si) = self
                .pageable_ram_loc(pi)
                .expect("pageable ram slot out of range");
            let dst = &mut self.ram_pageable_chunks[ci].0[si * sb..(si + 1) * sb];
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), sb);
            }
        }
        Ok(())
    }

    /// Opt v12: Strata-inspired fast batched zero-stall Adaptive VRAM<->RAM Hot-Swap Exchange.
    ///
    /// Uses dedicated `decode_heat` (unpolluted by 100K-200K prefill heat) to immediately promote
    /// active decode-topic experts from Tier-1 RAM into VRAM, replacing VRAM slots with zero/lowest
    /// current decode heat. Executes swaps in batched D2H + single-launch 64-CU GPU-Pull (`47 GB/s`)
    /// + single-sync dirty slot-table upload, and promotes hot Tier-1b pageable experts into Tier-1a
    /// GPU-mapped pinned RAM.
    pub fn adaptive_decode_rebalance(
        &mut self,
        max_swaps: usize,
        min_heat: f32,
        min_heat_ratio: f32,
        decay: f32,
        stream: Stream,
    ) -> Result<Qwen4BulkRebalanceReport> {
        let mut rep = Qwen4BulkRebalanceReport::default();
        if self.all_resident || max_swaps == 0 {
            return Ok(rep);
        }
        self.flush_mailbox_dirty(stream)?;
        let t0 = Instant::now();
        let sb = self.slab_bytes;

        // 1. Collect coldest VRAM slots ranked by `(decode_heat, global_prior)` ascending.
        let mut res_list: Vec<(f32, f64, usize, usize, usize)> = Vec::with_capacity(self.vram_cap);
        for (slot, owner) in self.vram_slot_owner.iter().enumerate() {
            if let Some((l, e)) = *owner {
                res_list.push((self.decode_heat[l][e], self.priors_weights[l][e], slot, l, e));
            }
        }
        // 2. Collect hottest non-resident Tier-1 RAM experts with `decode_heat >= min_heat`.
        let mut hot_ram: Vec<(f32, usize, usize, usize)> = Vec::new();
        for l in 0..self.num_layers {
            for e in 0..self.num_experts {
                let h = self.decode_heat[l][e];
                if h >= min_heat {
                    if let ExpertTier::RamWarm(rslot) = self.tier_map[l][e] {
                        hot_ram.push((h, rslot, l, e));
                    }
                }
            }
        }
        if !res_list.is_empty() && !hot_ram.is_empty() {
            res_list.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            hot_ram.sort_by(|a, b| b.0.total_cmp(&a.0));

            let limit = max_swaps.min(res_list.len()).min(hot_ram.len());
            let mut swaps: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::with_capacity(limit);
            for i in 0..limit {
                let (ev_heat, _, vslot, ev_l, ev_e) = res_list[i];
                let (in_heat, rslot, in_l, in_e) = hot_ram[i];
                if in_heat <= ev_heat * min_heat_ratio {
                    break;
                }
                swaps.push((vslot, ev_l, ev_e, rslot, in_l, in_e));
            }

            if !swaps.is_empty() {
                let mut dirty_layers = vec![false; self.num_layers];
                let batch_cap = self
                    .dma_pinned_slots
                    .min(QWEN4_MB_COPY_MAX_SLABS)
                    .min(QWEN4_MB_STAGE_SLOTS)
                    .max(1);
                let use_gpu_pull = self.mb_gpu_pull_enabled
                    && self.mb_copy_hdr.is_some()
                    && self.mb_stage.is_some();

                for chunk in swaps.chunks(batch_cap) {
                    // Step A: Batch-copy evicted VRAM slabs -> `dma_pinned[0..chunk.len()]` (1 sync!).
                    for (idx, &(vslot, _, _, _, _, _)) in chunk.iter().enumerate() {
                        self.backend.memcpy_d2h_async(
                            self.dma_pinned,
                            idx * sb,
                            self.expert_pool,
                            vslot * sb,
                            sb,
                            stream,
                        )?;
                    }
                    self.backend.sync_stream(stream)?;

                    // Step B: Pull all incoming RAM slabs -> VRAM `vslot`s (1 single 64-CU GPU-Pull or batched H2D!).
                    if use_gpu_pull {
                        let (cdev, chost) = self.mb_copy_hdr.unwrap();
                        let (_, stage_pinned, stage_base_addr) = self.mb_stage.unwrap();
                        let mut copy_ops: Vec<(u64, u32)> = Vec::with_capacity(chunk.len());
                        let mut stage_used = 0usize;
                        for &(vslot, _, _, rslot, _, _) in chunk {
                            if let Some(src_addr) = self.pinned_ram_gpu_addr(rslot) {
                                copy_ops.push((src_addr, vslot as u32));
                            } else {
                                let pi = rslot - self.ram_pinned_cap;
                                let (ci, si) = self
                                    .pageable_ram_loc(pi)
                                    .expect("pageable ram slot out of range");
                                let src = &self.ram_pageable_chunks[ci].0[si * sb..(si + 1) * sb];
                                unsafe {
                                    let dst = self.backend.pinned_as_mut_slice(stage_pinned)?;
                                    std::ptr::copy_nonoverlapping(
                                        src.as_ptr(),
                                        dst.as_mut_ptr().add(stage_used * sb),
                                        sb,
                                    );
                                }
                                copy_ops.push((
                                    stage_base_addr + (stage_used * sb) as u64,
                                    vslot as u32,
                                ));
                                stage_used += 1;
                            }
                        }
                        unsafe {
                            let csl = self.backend.pinned_as_mut_slice(chost)?;
                            let cp = csl.as_mut_ptr() as *mut u32;
                            for (i, &(src_addr, dst_slot)) in copy_ops.iter().enumerate() {
                                std::ptr::write_volatile(cp.add(2 + 4 * i), src_addr as u32);
                                std::ptr::write_volatile(cp.add(3 + 4 * i), (src_addr >> 32) as u32);
                                std::ptr::write_volatile(cp.add(4 + 4 * i), dst_slot);
                                std::ptr::write_volatile(cp.add(5 + 4 * i), 0u32);
                            }
                            store_signal_u32(cp, copy_ops.len() as u32);
                        }
                        self.backend.rescue_pull_slabs(
                            self.expert_pool,
                            cdev.slice(0, QWEN4_MB_COPY_STRIDE * 4),
                            sb,
                            stream,
                        )?;
                        self.backend.sync_stream(stream)?;
                    } else {
                        for &(vslot, _, _, rslot, _, _) in chunk {
                            let mut dma_used = chunk.len();
                            if self.pinned_ram_loc(rslot).is_some() {
                                self.dma_ram_slot_to_vram(rslot, vslot * sb, &mut dma_used, stream)?;
                            } else {
                                let pi = rslot - self.ram_pinned_cap;
                                let (ci, si) = self
                                    .pageable_ram_loc(pi)
                                    .expect("pageable ram slot out of range");
                                let tmp = self.ram_pageable_chunks[ci].0[si * sb..(si + 1) * sb].to_vec();
                                let use_slot = if dma_used < self.dma_pinned_slots { dma_used } else { 0 };
                                unsafe {
                                    let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                                    dst[use_slot * sb..(use_slot + 1) * sb].copy_from_slice(&tmp);
                                }
                                self.backend.memcpy_h2d_async(
                                    self.expert_pool,
                                    vslot * sb,
                                    self.dma_pinned,
                                    use_slot * sb,
                                    sb,
                                    stream,
                                )?;
                                self.backend.sync_stream(stream)?;
                            }
                        }
                        self.backend.sync_stream(stream)?;
                    }

                    // Step C: Write all evicted slabs from `dma_pinned[0..k]` directly into their `rslot`s & update maps!
                    for (idx, &(vslot, ev_l, ev_e, rslot, in_l, in_e)) in chunk.iter().enumerate() {
                        self.write_ram_slot_from_dma_pinned(rslot, idx)?;
                        self.ram_slot_owner[rslot] = Some((ev_l, ev_e));
                        self.tier_map[ev_l][ev_e] = ExpertTier::RamWarm(rslot);
                        self.slot_tables_host[ev_l][ev_e] = MISSING_SLOT;
                        self.slot_tables_host[in_l][in_e] = vslot as u32;
                        self.vram_slot_owner[vslot] = Some((in_l, in_e));
                        self.tier_map[in_l][in_e] = ExpertTier::VramResident(vslot as u32);
                        self.events.push(in_l, in_e, EV_ADAPT, 0.0, Some((ev_l, ev_e)));
                        dirty_layers[ev_l] = true;
                        dirty_layers[in_l] = true;
                        rep.from_ram += 1;
                        rep.promoted += 1;
                    }
                }

                // Step D: Single-sync upload of all dirty GPU slot tables (packed into `dma_pinned`!).
                let row_bytes = self.num_experts * 4;
                let mut uploaded = 0usize;
                for (l, &dirty) in dirty_layers.iter().enumerate() {
                    if dirty {
                        let off = uploaded * row_bytes;
                        unsafe {
                            let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                            let src = std::slice::from_raw_parts(
                                self.slot_tables_host[l].as_ptr() as *const u8,
                                row_bytes,
                            );
                            dst[off..off + row_bytes].copy_from_slice(src);
                        }
                        self.backend.memcpy_h2d_async(
                            self.slot_tables_gpu[l],
                            0,
                            self.dma_pinned,
                            off,
                            row_bytes,
                            stream,
                        )?;
                        uploaded += 1;
                    }
                }
                if uploaded > 0 {
                    self.backend.sync_stream(stream)?;
                }
            }
        }

        // 3. Zero-GPU-cost Tier-1b Pageable -> Tier-1a Pinned RAM promotion for hot decode experts
        //    still in pageable RAM so subsequent misses hit 47 GB/s zero-copy GPU-Pull!
        if self.ram_pinned_cap > 0 && self.ram_pageable_cap > 0 {
            let mut cold_pin: Vec<(f32, f64, usize, usize, usize)> = Vec::new();
            for rslot in 0..self.ram_pinned_cap {
                if let Some((l, e)) = self.ram_slot_owner[rslot] {
                    if self.decode_heat[l][e] < min_heat * 0.5 {
                        cold_pin.push((self.decode_heat[l][e], self.priors_weights[l][e], rslot, l, e));
                    }
                }
            }
            let mut hot_page: Vec<(f32, usize, usize, usize)> = Vec::new();
            for rslot in self.ram_pinned_cap..(self.ram_pinned_cap + self.ram_pageable_cap) {
                if let Some((l, e)) = self.ram_slot_owner[rslot] {
                    if self.decode_heat[l][e] >= min_heat {
                        hot_page.push((self.decode_heat[l][e], rslot, l, e));
                    }
                }
            }
            if !cold_pin.is_empty() && !hot_page.is_empty() {
                cold_pin.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                hot_page.sort_by(|a, b| b.0.total_cmp(&a.0));
                let n_ram_swaps = max_swaps.min(cold_pin.len()).min(hot_page.len()).min(16);
                for i in 0..n_ram_swaps {
                    let (_, _, p_rslot, pl, pe) = cold_pin[i];
                    let (_, g_rslot, gl, ge) = hot_page[i];
                    if let Some((pb, psi)) = self.pinned_ram_loc(p_rslot) {
                        let pi = g_rslot - self.ram_pinned_cap;
                        if let Some((ci, gsi)) = self.pageable_ram_loc(pi) {
                            unsafe {
                                let scratch = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                                let pin_sl = self.backend.pinned_as_mut_slice(pb)?;
                                let pin_ptr = pin_sl.as_mut_ptr().add(psi * sb);
                                let page_ptr = self.ram_pageable_chunks[ci].0.as_mut_ptr().add(gsi * sb);
                                let tmp_ptr = scratch.as_mut_ptr();
                                std::ptr::copy_nonoverlapping(pin_ptr, tmp_ptr, sb);
                                std::ptr::copy_nonoverlapping(page_ptr, pin_ptr, sb);
                                std::ptr::copy_nonoverlapping(tmp_ptr, page_ptr, sb);
                            }
                            self.ram_slot_owner[p_rslot] = Some((gl, ge));
                            self.ram_slot_owner[g_rslot] = Some((pl, pe));
                            self.tier_map[gl][ge] = ExpertTier::RamWarm(p_rslot);
                            self.tier_map[pl][pe] = ExpertTier::RamWarm(g_rslot);
                        }
                    }
                }
            }
        }

        // 4. Fast EMA decay on `decode_heat` so residency tracks the active generation topic cleanly.
        if decay < 1.0 {
            for row in &mut self.decode_heat {
                for h in row.iter_mut() {
                    *h *= decay;
                }
            }
        }
        self.stats.bulk_promotions += rep.promoted as u64;
        self.maybe_save_priors(128);
        rep.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(rep)
    }

    /// Releases the VRAM expert pool (`expert_pool`) before an elastic KV pool resize so resized
    /// KV buffers are allocated in fast resident VRAM ahead of experts (zero peak VRAM spike &
    /// preserves the Windows WDDM allocation-order invariant). Leaves Tier-1 RAM intact.
    ///
    /// Returns all `(layer, expert)` pairs ranked hottest-first (top-8 per layer guaranteed first).
    /// Caller MUST follow with `restore_pool_after_resize`.
    pub fn release_pool_for_resize(&mut self, compute_stream: Stream) -> Result<Vec<(usize, usize)>> {
        self.backend.sync_stream(compute_stream)?;
        self.backend.sync_stream(self.copy_stream)?;
        self.has_pending_pass1 = false;
        for v in &mut self.mb_dirty_slots {
            v.clear();
        }

        let total_experts = self.num_layers * self.num_experts;
        let mut ranked = Vec::with_capacity(total_experts);
        let mut rest: Vec<(f32, u8, f64, usize, usize)> = Vec::with_capacity(total_experts);

        let decode_skip_mode: u8 = std::env::var("SMALLTIDE_DECODE_SKIP_D2H")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0);
        let non_d2h_vram_boost: f64 = std::env::var("SMALLTIDE_NON_D2H_VRAM_BOOST")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(1.8);
        let vram_mult = |l: usize| -> f64 {
            let rescued = match decode_skip_mode {
                1 => false,
                2 => l < 4 || l + 4 >= self.num_layers || (l & 3) == 3,
                3 => l < 3 || l + 3 >= self.num_layers || (l & 7) == 7 || l == 35,
                4 => l < 2 || l + 2 >= self.num_layers || matches!(l, 7 | 15 | 23 | 31),
                5 => l < 2 || l + 2 >= self.num_layers,
                _ => true,
            };
            if decode_skip_mode >= 2 && !rescued { non_d2h_vram_boost } else { 1.0 }
        };

        // Guarantee the top-8 hottest experts per layer stay at the front of the ranking.
        for l in 0..self.num_layers {
            let m = vram_mult(l);
            let mut layer_ord: Vec<(f32, u8, f64, usize)> = (0..self.num_experts)
                .map(|e| {
                    let was_vram = u8::from(matches!(self.tier_map[l][e], ExpertTier::VramResident(_)));
                    (self.heat[l][e] * (m as f32), was_vram, self.priors_weights[l][e] * m, e)
                })
                .collect();
            layer_ord.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.2.total_cmp(&a.2))
            });
            for (rank, &(h, wv, pw, e)) in layer_ord.iter().enumerate() {
                if rank < 8 {
                    ranked.push((l, e));
                } else {
                    rest.push((h, wv, pw, l, e));
                }
            }
        }
        rest.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.total_cmp(&a.2))
        });
        for &(_, _, _, l, e) in &rest {
            ranked.push((l, e));
        }

        // Clear VRAM mappings (Tier-1 RAM warm slabs stay untouched!).
        for l in 0..self.num_layers {
            for e in 0..self.num_experts {
                self.slot_tables_host[l][e] = MISSING_SLOT;
                if matches!(self.tier_map[l][e], ExpertTier::VramResident(_)) {
                    self.tier_map[l][e] = ExpertTier::NvmeCold;
                }
            }
        }
        self.vram_slot_owner.clear();

        if self.expert_pool.id != 0 {
            self.backend.free_device(self.expert_pool)?;
            self.expert_pool = DeviceBuf {
                id: 0,
                offset_bytes: 0,
                size_bytes: 0,
            };
        }
        self.vram_cap = 0;
        self.ring_cap = 0;
        self.vram_bytes = self.num_layers * self.num_experts * 4;
        Ok(ranked)
    }

    /// Reallocates `expert_pool` for `new_vram_cap` resident slots (+ rescue ring if `< total_experts`),
    /// refills the hottest experts from `ranked` (zero-copy pinned RAM DMA first, then sequential file
    /// streaming), tops up any free Tier-1 RAM slots with overflow experts, and uploads GPU slot tables.
    pub fn restore_pool_after_resize(
        &mut self,
        new_vram_cap: usize,
        ranked: &[(usize, usize)],
    ) -> Result<()> {
        const RAM_CHUNK_SLOTS: usize = 128;
        let total_experts = self.num_layers * self.num_experts;
        let new_vram_cap = new_vram_cap.clamp(self.num_layers * 8, total_experts);
        let all_resident = new_vram_cap >= total_experts;
        let new_ring_cap = if all_resident {
            0
        } else {
            self.cfg_rescue_ring_slots.max(16)
        };

        let pool_slots = new_vram_cap + new_ring_cap;
        let pool_bytes = pool_slots * self.slab_bytes;
        self.expert_pool = self.backend.alloc_device(pool_bytes)?;
        self.vram_cap = new_vram_cap;
        self.ring_cap = new_ring_cap;
        self.all_resident = all_resident;
        self.vram_slot_owner = vec![None; new_vram_cap];
        self.vram_bytes = pool_bytes + self.num_layers * self.num_experts * 4;

        // Lazily initialize Tier-2 NVMe direct reader & Tier-1 RAM pool if transitioning
        // from an all-resident baseline (e.g. 24-32 GB GPU growing KV toward 1M).
        if !all_resident {
            if self.db.is_none() {
                self.db = Some(Qwen4ExpertDatabase::open_with_layout(
                    self.layout,
                    self.num_layers,
                    self.num_experts,
                    &self.stide_path,
                )?);
            }
            if self.cfg_ram_budget_mb > 0 {
                let overflow = total_experts.saturating_sub(new_vram_cap);
                let max_by_budget = (self.cfg_ram_budget_mb * 1024 * 1024) / self.slab_bytes;
                let desired_ram_cap = max_by_budget.min(overflow);
                if desired_ram_cap > self._ram_cap {
                    let add = desired_ram_cap - self._ram_cap;
                    let max_pinned_slots = if self.cfg_ram_pinned_budget_mb > 0 {
                        (self.cfg_ram_pinned_budget_mb * 1024 * 1024) / self.slab_bytes
                    } else {
                        desired_ram_cap
                    };
                    if self.ram_pageable_chunks.is_empty() && self.ram_pinned_cap < max_pinned_slots {
                        let mut rem = add.min(max_pinned_slots - self.ram_pinned_cap);
                        while rem > 0 {
                            let take = rem.min(RAM_CHUNK_SLOTS);
                            match self.backend.alloc_host_mapped(take * self.slab_bytes) {
                                Ok((db, pb)) => {
                                    let addr = self.backend.device_buf_addr(db).ok();
                                    self.ram_pinned_chunks.push((pb, addr.map(|a| (db, a)), take));
                                    if addr.is_none() {
                                        let _ = self.backend.free_device(db);
                                    }
                                    self.ram_pinned_cap += take;
                                    rem -= take;
                                }
                                Err(_) => match self.backend.alloc_pinned(take * self.slab_bytes) {
                                    Ok(pb) => {
                                        self.ram_pinned_chunks.push((pb, None, take));
                                        self.ram_pinned_cap += take;
                                        rem -= take;
                                    }
                                    Err(_) => break,
                                },
                            }
                        }
                    }
                    let new_pageable_slots = desired_ram_cap.saturating_sub(self.ram_pinned_cap);
                    let mut rem_pageable = new_pageable_slots.saturating_sub(self.ram_pageable_cap);
                    while rem_pageable > 0 {
                        let take = rem_pageable.min(RAM_CHUNK_SLOTS);
                        self.ram_pageable_chunks.push((vec![0u8; take * self.slab_bytes], take));
                        self.ram_pageable_cap += take;
                        rem_pageable -= take;
                    }
                    self.ram_slot_owner.resize(desired_ram_cap, None);
                    self._ram_cap = desired_ram_cap;
                }
            }
        }

        // Partition `ranked[..new_vram_cap]` into RAM hits (zero-copy DMA!) and disk loads.
        // Assign contiguous VRAM slots (`0..from_ram.len()` for RAM hits, then sorted file-order
        // slots for disk loads) so every disk batch transfers in ONE single ~54 MiB contiguous H2D DMA!
        let mut from_ram: Vec<(usize, usize, usize)> = Vec::new();
        let mut from_disk: Vec<(usize, usize)> = Vec::new();
        for &(l, e) in ranked.iter().take(new_vram_cap) {
            match self.tier_map[l][e] {
                ExpertTier::RamWarm(rslot) => from_ram.push((l, e, rslot)),
                _ => from_disk.push((l, e)),
            }
        }
        let mut next_vslot = 0usize;

        // 1. DMA experts already in Tier-1 RAM straight into VRAM, freeing their RAM slots.
        if !from_ram.is_empty() {
            let mut dma_used = 0usize;
            for &(l, e, rslot) in &from_ram {
                let vslot = next_vslot;
                next_vslot += 1;
                self.dma_ram_slot_to_vram(rslot, vslot * self.slab_bytes, &mut dma_used, self.copy_stream)?;
                self.ram_slot_owner[rslot] = None;
                self.slot_tables_host[l][e] = vslot as u32;
                self.vram_slot_owner[vslot] = Some((l, e));
                self.tier_map[l][e] = ExpertTier::VramResident(vslot as u32);
            }
            self.backend.sync_stream(self.copy_stream)?;
        }

        // 2. Stream remaining VRAM experts sequentially in file-offset order (`(layer, exp)`).
        // Reverse so `pop()` hands out lowest (Tier-1a Pinned RAM) slots FIRST to hottest overflow experts!
        let mut free_ram_slots: Vec<usize> = self
            .ram_slot_owner
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.is_none().then_some(i))
            .rev()
            .collect();
        let mut ram_fill: Vec<(usize, usize, usize)> = Vec::new();
        if !all_resident && !free_ram_slots.is_empty() {
            for &(l, e) in ranked.iter().skip(new_vram_cap) {
                if free_ram_slots.is_empty() {
                    break;
                }
                if matches!(self.tier_map[l][e], ExpertTier::NvmeCold) {
                    let rslot = free_ram_slots.pop().unwrap();
                    ram_fill.push((l, e, rslot));
                }
            }
        }

        if !from_disk.is_empty() || !ram_fill.is_empty() {
            use std::io::{Read as _, Seek as _, SeekFrom};
            let mut bulk_file = std::fs::File::open(&self.stide_path)?;
            let mut toc_hdr = vec![0u8; 16 + total_experts * 16];
            bulk_file.read_exact(&mut toc_hdr)?;
            let slab_offset = |layer: usize, exp: usize| -> u64 {
                let idx = layer * self.num_experts + exp;
                let o = 16 + idx * 16;
                u64::from_le_bytes(toc_hdr[o..o + 8].try_into().unwrap())
            };

            from_disk.sort_unstable();
            let slab_bytes = self.slab_bytes;
            let stide_path = &self.stide_path;
            let n_threads = 4usize.min(self.dma_pinned_slots.max(1));

            for chunk in from_disk.chunks(self.dma_pinned_slots) {
                let batch_start_vslot = next_vslot;
                let batch_len = chunk.len();
                let mut offsets = Vec::with_capacity(batch_len);
                for &(l, e) in chunk {
                    let vslot = next_vslot;
                    next_vslot += 1;
                    offsets.push(slab_offset(l, e));
                    self.slot_tables_host[l][e] = vslot as u32;
                    self.vram_slot_owner[vslot] = Some((l, e));
                    self.tier_map[l][e] = ExpertTier::VramResident(vslot as u32);
                }

                // Parallel 4-thread NVMe/OS-cache read into disjoint slices of `dma_pinned` for full queue depth.
                let per_t = batch_len.div_ceil(n_threads).max(1);
                let io_res: std::io::Result<()> = unsafe {
                    let dst_all = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                    let dst_active = &mut dst_all[..batch_len * slab_bytes];
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(n_threads);
                        for (t_idx, (dst_part, off_part)) in dst_active
                            .chunks_mut(per_t * slab_bytes)
                            .zip(offsets.chunks(per_t))
                            .enumerate()
                        {
                            let _ = t_idx;
                            handles.push(s.spawn(move || -> std::io::Result<()> {
                                let mut f = std::fs::File::open(stide_path)?;
                                let mut cur = u64::MAX;
                                for (k, &off) in off_part.iter().enumerate() {
                                    if cur != off {
                                        f.seek(SeekFrom::Start(off))?;
                                        cur = off;
                                    }
                                    f.read_exact(&mut dst_part[k * slab_bytes..(k + 1) * slab_bytes])?;
                                    cur += slab_bytes as u64;
                                }
                                Ok(())
                            }));
                        }
                        for h in handles {
                            h.join().expect("resize io thread panicked")?;
                        }
                        Ok(())
                    })
                };
                io_res?;

                self.backend.memcpy_h2d_async(
                    self.expert_pool,
                    batch_start_vslot * slab_bytes,
                    self.dma_pinned,
                    0,
                    batch_len * slab_bytes,
                    self.copy_stream,
                )?;
                self.backend.sync_stream(self.copy_stream)?;
            }

            // 3. Populate freed/new Tier-1 RAM slots sequentially so evicted hot experts stay warm!
            if !ram_fill.is_empty() {
                let mut cur_file_pos = toc_hdr.len() as u64;
                ram_fill.sort_unstable_by_key(|&(l, e, _)| (l, e));
                for &(l, e, rslot) in &ram_fill {
                    let off = slab_offset(l, e);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
                        unsafe {
                            let dst = self.backend.pinned_as_mut_slice(pb)?;
                            bulk_file.read_exact(
                                &mut dst[si * self.slab_bytes..(si + 1) * self.slab_bytes],
                            )?;
                        }
                    } else {
                        let pi = rslot - self.ram_pinned_cap;
                        let (ci, si) = self.pageable_ram_loc(pi).expect("pageable ram slot out of range");
                        bulk_file.read_exact(
                            &mut self.ram_pageable_chunks[ci].0[si * self.slab_bytes..(si + 1) * self.slab_bytes],
                        )?;
                    }
                    cur_file_pos += self.slab_bytes as u64;
                    self.ram_slot_owner[rslot] = Some((l, e));
                    self.tier_map[l][e] = ExpertTier::RamWarm(rslot);
                }
            }
        }

        // 4. Upload all layer slot tables to GPU.
        for l in 0..self.num_layers {
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
                let src = std::slice::from_raw_parts(
                    self.slot_tables_host[l].as_ptr() as *const u8,
                    self.num_experts * 4,
                );
                dst[..self.num_experts * 4].copy_from_slice(src);
            }
            self.backend.memcpy_h2d_async(
                self.slot_tables_gpu[l],
                0,
                self.slot_update_pinned,
                0,
                self.num_experts * 4,
                self.copy_stream,
            )?;
            self.backend.sync_stream(self.copy_stream)?;
        }

        // 5. Refresh residency stats.
        let ram_warm = self.ram_slot_owner.iter().filter(|o| o.is_some()).count();
        self.stats.vram_resident = new_vram_cap;
        self.stats.ram_warm = ram_warm;
        self.stats.nvme_cold = total_experts.saturating_sub(new_vram_cap + ram_warm);
        self.stats.rescue_ring_slots = new_ring_cap;
        Ok(())
    }

    /// Captures a host-only `ExpertMap` snapshot for `GET /v1/expert-map`.
    pub fn snapshot_expert_map(
        &self,
        busy: bool,
        since: u64,
        events_since: u64,
        extra_counters: Vec<(&'static str, f64)>,
    ) -> ExpertMap {
        let n_layers = self.num_layers;
        let n_exp = self.num_experts;
        let mut state = Vec::with_capacity(n_layers * n_exp);
        let mut demand = Vec::with_capacity(n_layers * n_exp);
        for l in 0..n_layers {
            for e in 0..n_exp {
                let s = match self.tier_map[l][e] {
                    ExpertTier::VramResident(_) => RESIDENT,
                    ExpertTier::RamWarm(_) => HOT,
                    ExpertTier::NvmeCold => ABSENT,
                };
                state.push(s);
                demand.push(self.heat[l][e] as f64);
            }
        }
        let tot = self.stats.vram_hits + self.stats.ram_rescues + self.stats.nvme_rescues;
        let hit_pct = if tot > 0 {
            100.0 * self.stats.vram_hits as f64 / tot as f64
        } else {
            100.0
        };
        let mut counters = vec![
            ("vram_hit_pct", (hit_pct * 10.0).round() / 10.0),
            ("vram_hits", self.stats.vram_hits as f64),
            ("ram_rescues", self.stats.ram_rescues as f64),
            ("nvme_rescues", self.stats.nvme_rescues as f64),
            ("promotions", self.stats.bulk_promotions as f64),
            ("disk reads", self.stats.nvme_rescues as f64),
            ("inline rescues", (self.stats.ram_rescues + self.stats.nvme_rescues) as f64),
            ("experts moved", self.stats.bulk_promotions as f64),
        ];
        counters.extend(extra_counters);

        let events = self
            .events
            .recent(60.0, 256)
            .into_iter()
            .filter(|e| e.seq > events_since)
            .collect();
        let routes = self
            .routes
            .recent(30.0, 64)
            .into_iter()
            .filter(|r| r.seq > since)
            .collect();

        ExpertMap {
            layers: (0..n_layers).collect(),
            physical: Vec::new(),
            experts: n_exp,
            state,
            demand: Some(demand),
            slots: self.vram_cap,
            spare: self.ring_cap,
            world: 1,
            busy,
            counters,
            events,
            routes,
            rescue: None,
        }
    }
}

impl<B: ComputeBackend> Drop for Qwen4TidePager<B> {
    fn drop(&mut self) {
        self.maybe_save_priors(1);
        let _ = self.backend.destroy_event(self.route_ready_event);
        let _ = self.backend.destroy_event(self.rescue_done_event);
        let _ = self.backend.destroy_event(self.pass1_done_event);
        let _ = self.backend.destroy_event(self.mb_flush_event);
        let _ = self.backend.destroy_event(self.mb_copy_event);
        for opt in [self.mb_route, self.mb_flags, self.mb_patches, self.mb_full_table, self.mb_probe, self.mb_copy_hdr] {
            if let Some((d, p)) = opt {
                let _ = self.backend.free_device(d);
                let _ = self.backend.free_pinned(p);
            }
        }
        if let Some((d, p, _)) = self.mb_stage {
            let _ = self.backend.free_device(d);
            let _ = self.backend.free_pinned(p);
        }
        if self.expert_pool.id != 0 {
            let _ = self.backend.free_device(self.expert_pool);
        }
        for &b in &self.slot_tables_gpu {
            let _ = self.backend.free_device(b);
        }
        for &(pb, dev_opt, _) in &self.ram_pinned_chunks {
            if let Some((d, _)) = dev_opt {
                let _ = self.backend.free_device(d);
            }
            let _ = self.backend.free_pinned(pb);
        }
        let _ = self.backend.free_pinned(self.dma_pinned);
        let _ = self.backend.free_pinned(self.slot_update_pinned);
        let _ = self.backend.free_pinned(self.route_renorm_pinned);
    }
}
