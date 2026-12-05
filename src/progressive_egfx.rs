//! MS-RDPEGFX RemoteFX Progressive dirty-tile encoder for non-AVC clients.
//!
//! Clients such as Microsoft Windows App on iOS and Android advertise full
//! `MS-RDPEGFX` graphics pipeline support (`V8`..`V10.x` / `V11`) with
//! `AVC_DISABLED` set on every capability set. Declining EGFX forces the
//! session onto legacy `BitmapUpdate` strips, losing EGFX frame-acknowledge
//! flow control, ZGFX multipart framing, and quiet-screen `ClearCodec` text
//! refinement.
//!
//! Performance architecture on Apple Silicon:
//! 1. **Zero-copy capture mailbox**: `ProgressiveSender::submit_pixel_buffer`
//!    retains the `CVPixelBuffer` (`IOSurface`) directly without locking or
//!    copying the ~22 MB Retina framebuffer on the capture thread, coalescing
//!    intermediate frames and unioning ScreenCaptureKit's OS-reported hardware
//!    `dirty_rects` while waiting for `FrameAcknowledge`.
//! 2. **Damage-guided SIMD diffing**: `ProgressiveState::encode_dirty_with_damage`
//!    inspects only the 64×64 tiles touched by SCK's pixel damage rects, with
//!    reusable bitmasks and scratch slabs (zero per-frame heap churn).
//! 3. **Persistent `QOS_CLASS_USER_INITIATED` thread pool**: replaces per-frame
//!    `std::thread::scope` thread spawning with warm worker threads scheduled
//!    onto M-series Performance cores, each holding pre-allocated scratch slabs.
//! 4. **ARM NEON SIMD + 64-bit register RLGR1**: vectorizes `BGRA -> YCbCr`,
//!    3-level reduce-extrapolate LeGall 5/3 DWT (fused vertical 8-column pass +
//!    horizontal deinterleaved pass), and subband quantization in `aarch64`
//!    NEON, paired with a branch-light `u64` bitstream RLGR1 encoder that writes
//!    directly into each worker's contiguous output slab.

use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
#[cfg(not(target_arch = "aarch64"))]
use ironrdp_graphics::dwt_extrapolate;
use ironrdp_graphics::progressive::{COEFFICIENTS_PER_COMPONENT, TILE_DIM};
use ironrdp_graphics::subband_reconstruction;
use ironrdp_pdu::codecs::rfx::progressive::{
    encode_progressive_stream, ComponentCodecQuant, ProgressiveBlock, ProgressiveContextPdu,
    ProgressiveFrameBeginPdu, ProgressiveFrameEndPdu, ProgressiveRegion, ProgressiveSyncPdu,
    ProgressiveTile, TileSimple, FLAG_DWT_REDUCE_EXTRAPOLATE,
};
use ironrdp_pdu::codecs::rfx::RfxRectangle;

use crate::refine::{Regions, TileGrid};

/// Tile count at or above which `encode_dirty` fans out onto the persistent
/// worker pool. Waking already-parked threads takes ~2 µs on Apple Silicon.
const PARALLEL_TILE_THRESHOLD: usize = 16;

/// Maximum concurrent encode threads (1 caller + up to 6 pool workers = 7 cores
/// on a 10-core Apple Silicon chip, leaving headroom for WindowServer & SCK).
const MAX_ENCODE_CONCURRENCY: usize = 7;

/// Upper bound reserved per component before writing RLGR1 bytes into a slab.
const RLGR_MAX_COMPONENT_BYTES: usize = 16 * 1024;

/// Maximum coalesced OS damage rectangles retained before falling back to a
/// full-surface tile diff.
const MAX_COALESCED_DAMAGE_RECTS: usize = 128;

/// Starting offset of the 9×9 LL3 subband under `FLAG_DWT_REDUCE_EXTRAPOLATE`.
const LL3_REDUCE_EXTRAPOLATE_OFFSET: usize = 4015;

/// High-quality single-pass luma quantization (`6` is unity in MS-RDPRFX /
/// MS-RDPEGFX `ComponentCodecQuant`). Keeps LL3 and level-3 detail at unity
/// and applies gentle quantization (`7..8`) to level-1/2 high-frequency bands.
const BASE_QUANT_Y: ComponentCodecQuant = ComponentCodecQuant {
    ll3: 6,
    hl3: 6,
    lh3: 6,
    hh3: 6,
    hl2: 7,
    lh2: 7,
    hh2: 7,
    hl1: 7,
    lh1: 7,
    hh1: 8,
};

/// High-quality single-pass 4:4:4 chroma quantization (`>= 6`). Quiet-screen
/// text and UI tiles are subsequently replaced losslessly by `ClearCodec`.
const BASE_QUANT_CHROMA: ComponentCodecQuant = ComponentCodecQuant {
    ll3: 6,
    hl3: 6,
    lh3: 6,
    hh3: 6,
    hl2: 7,
    lh2: 7,
    hh2: 8,
    hl1: 8,
    lh1: 8,
    hh1: 9,
};

/// Promote the current worker thread to `QOS_CLASS_USER_INITIATED` on macOS so
/// the kernel schedules latency-sensitive frame encoding onto Performance cores.
pub(crate) fn boost_current_thread_qos() {
    #[cfg(target_os = "macos")]
    unsafe {
        let _ = libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0);
    }
}

/// Pixel-space damage rectangle reported by ScreenCaptureKit (clamped to frame bounds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DamageRect {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

/// Accumulated damage state for a queued [`ProgressiveFrame`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ProgressiveDamage {
    /// Damage region unknown (scaling capture, missing attachment, or overflow):
    /// `encode_dirty_with_damage` diffs all tiles against `sent_bgra`.
    #[default]
    Unknown,
    /// Exact union of OS-reported pixel rectangles changed since the previous
    /// encoded frame. An empty vector means zero pixels changed.
    Rects(Vec<DamageRect>),
}

impl ProgressiveDamage {
    fn from_option(rects: Option<Vec<DamageRect>>) -> Self {
        match rects {
            Some(r) if r.len() <= MAX_COALESCED_DAMAGE_RECTS => Self::Rects(r),
            _ => Self::Unknown,
        }
    }

    fn merge_with(&mut self, newer: Option<Vec<DamageRect>>) {
        match (&mut *self, newer) {
            (Self::Unknown, _) | (_, None) => *self = Self::Unknown,
            (Self::Rects(existing), Some(more)) => {
                if existing.len() + more.len() > MAX_COALESCED_DAMAGE_RECTS {
                    *self = Self::Unknown;
                } else {
                    existing.extend(more);
                }
            }
        }
    }

    pub fn as_option(&self) -> Option<&[DamageRect]> {
        match self {
            Self::Unknown => None,
            Self::Rects(r) => Some(r.as_slice()),
        }
    }
}

/// Encoded `RemoteFX Progressive` payload for one EGFX frame.
pub struct ProgressiveOutput {
    /// Complete `RFX_PROGRESSIVE_DATABLOCK` stream (`SYNC + CONTEXT + FRAME_BEGIN + REGION + FRAME_END`).
    pub data: Vec<u8>,
    /// Changed regions mapped onto `crate::refine`'s 32×32 tile grid.
    pub regions: Regions,
    /// Number of 64×64 tiles encoded in this frame.
    pub tile_count: usize,
    /// Whether this frame repainted every tile on the surface.
    pub is_full_frame: bool,
}

#[derive(Clone, Copy)]
struct TileSliceMeta {
    x_idx: u16,
    y_idx: u16,
    offset: usize,
    y_len: usize,
    cb_len: usize,
    cr_len: usize,
}

struct WorkerChunkBuf {
    slab: Vec<u8>,
    metas: Vec<TileSliceMeta>,
}

impl WorkerChunkBuf {
    fn new() -> Self {
        Self {
            slab: Vec::with_capacity(64 * 1024),
            metas: Vec::with_capacity(256),
        }
    }

    fn clear(&mut self) {
        self.slab.clear();
        self.metas.clear();
    }
}

struct CoeffWorkspace {
    y: [i16; COEFFICIENTS_PER_COMPONENT],
    cb: [i16; COEFFICIENTS_PER_COMPONENT],
    cr: [i16; COEFFICIENTS_PER_COMPONENT],
    temp: [i16; COEFFICIENTS_PER_COMPONENT],
}

impl CoeffWorkspace {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            y: [0i16; COEFFICIENTS_PER_COMPONENT],
            cb: [0i16; COEFFICIENTS_PER_COMPONENT],
            cr: [0i16; COEFFICIENTS_PER_COMPONENT],
            temp: [0i16; COEFFICIENTS_PER_COMPONENT],
        })
    }
}

/// Per-surface `RemoteFX Progressive` state: retains the tightly-packed BGRA
/// pixels currently shown on the client surface plus reusable scratch buffers
/// so steady-state frames avoid repeated heap allocations.
pub struct ProgressiveState {
    width: u16,
    height: u16,
    sent_bgra: Vec<u8>,
    frame_index: u32,
    dirty_mask: Vec<bool>,
    candidate_mask: Vec<bool>,
    dirty_coords: Vec<(u16, u16)>,
    inline_ws: Box<CoeffWorkspace>,
    inline_chunk: WorkerChunkBuf,
}

impl ProgressiveState {
    pub fn new(width: u16, height: u16) -> Self {
        Self {
            width,
            height,
            sent_bgra: Vec::new(),
            frame_index: 0,
            dirty_mask: Vec::new(),
            candidate_mask: Vec::new(),
            dirty_coords: Vec::new(),
            inline_ws: CoeffWorkspace::new_boxed(),
            inline_chunk: WorkerChunkBuf::new(),
        }
    }

    /// Forget retained surface pixels so the next frame repaints the whole surface.
    pub fn reset(&mut self) {
        self.sent_bgra.clear();
        self.frame_index = 0;
    }

    /// Diff `bgra` against the last sent surface state at 64×64 tile granularity
    /// (scanning all tiles) and encode only the changed tiles.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn encode_dirty(
        &mut self,
        bgra: &[u8],
        stride: usize,
        width: u16,
        height: u16,
        force_full: bool,
    ) -> Result<Option<ProgressiveOutput>> {
        self.encode_dirty_with_damage(bgra, stride, width, height, force_full, None)
    }

    /// Diff `bgra` against the last sent surface state, restricting tile comparisons
    /// to `damage_rects` when ScreenCaptureKit supplied exact pixel-space damage.
    ///
    /// Returns `Ok(None)` when no pixels changed since the previous encoded frame.
    pub fn encode_dirty_with_damage(
        &mut self,
        bgra: &[u8],
        stride: usize,
        width: u16,
        height: u16,
        force_full: bool,
        damage_rects: Option<&[DamageRect]>,
    ) -> Result<Option<ProgressiveOutput>> {
        if width == 0 || height == 0 {
            bail!("progressive encode: zero surface dimensions ({width}x{height})");
        }
        let w = usize::from(width);
        let h = usize::from(height);
        let row_bytes = w * 4;
        if stride < row_bytes {
            bail!("progressive encode: stride {stride} < row_bytes {row_bytes}");
        }
        let min_len = stride * (h - 1) + row_bytes;
        if bgra.len() < min_len {
            bail!(
                "progressive encode: buffer len {} < required {min_len} ({width}x{height}, stride {stride})",
                bgra.len()
            );
        }

        let tiles_w = width.div_ceil(TILE_DIM);
        let tiles_h = height.div_ceil(TILE_DIM);
        let tw = usize::from(tiles_w);
        let th = usize::from(tiles_h);
        let total_tiles = tw * th;
        let tight_len = row_bytes * h;

        let full = force_full
            || self.width != width
            || self.height != height
            || self.sent_bgra.len() != tight_len;

        // Fast short-circuit: OS explicitly reported zero dirty rects on an
        // already-seeded surface.
        if !full {
            if let Some(rects) = damage_rects {
                if rects.is_empty() {
                    return Ok(None);
                }
            }
        }

        self.dirty_mask.clear();
        self.dirty_mask.resize(total_tiles, false);
        self.dirty_coords.clear();

        if full {
            self.width = width;
            self.height = height;
            self.frame_index = 0;
            self.sent_bgra.resize(tight_len, 0);
            if stride == row_bytes {
                self.sent_bgra.copy_from_slice(&bgra[..tight_len]);
            } else {
                for y in 0..h {
                    let src = &bgra[y * stride..y * stride + row_bytes];
                    let dst = &mut self.sent_bgra[y * row_bytes..(y + 1) * row_bytes];
                    dst.copy_from_slice(src);
                }
            }
            self.dirty_mask.fill(true);
            self.dirty_coords.reserve(total_tiles);
            for ty in 0..tiles_h {
                for tx in 0..tiles_w {
                    self.dirty_coords.push((tx, ty));
                }
            }
        } else if let Some(rects) = damage_rects {
            // Hardware damage-guided diff: mark only 64×64 tiles overlapping SCK's
            // pixel dirty rectangles, then verify/copy only those candidate tiles.
            self.candidate_mask.clear();
            self.candidate_mask.resize(total_tiles, false);
            let mut min_ty = th;
            let mut max_ty = 0usize;

            for r in rects {
                if r.width == 0 || r.height == 0 {
                    continue;
                }
                let x0 = r.x.min(width);
                let y0 = r.y.min(height);
                let x1 = r.x.saturating_add(r.width).min(width);
                let y1 = r.y.saturating_add(r.height).min(height);
                if x0 >= x1 || y0 >= y1 {
                    continue;
                }
                let tx0 = usize::from(x0 / TILE_DIM);
                let tx1 = usize::from((x1 - 1) / TILE_DIM).min(tw - 1);
                let ty0 = usize::from(y0 / TILE_DIM);
                let ty1 = usize::from((y1 - 1) / TILE_DIM).min(th - 1);
                min_ty = min_ty.min(ty0);
                max_ty = max_ty.max(ty1 + 1);
                for ty in ty0..=ty1 {
                    let row = &mut self.candidate_mask[ty * tw..ty * tw + tw];
                    row[tx0..=tx1].fill(true);
                }
            }

            if min_ty >= max_ty {
                return Ok(None);
            }

            let tile_px = usize::from(TILE_DIM);
            let tile_col_bytes = tile_px * 4;

            for ty in min_ty..max_ty {
                let cand_row = &self.candidate_mask[ty * tw..(ty + 1) * tw];
                let Some(first_tx) = cand_row.iter().position(|&c| c) else {
                    continue;
                };
                let last_tx = cand_row.iter().rposition(|&c| c).unwrap_or(first_tx);
                let y0 = ty * tile_px;
                let y1 = (y0 + tile_px).min(h);

                for tx in first_tx..=last_tx {
                    if !cand_row[tx] {
                        continue;
                    }
                    let x0 = tx * tile_col_bytes;
                    let x1 = (x0 + tile_col_bytes).min(row_bytes);
                    let mut changed = false;
                    for y in y0..y1 {
                        let src = &bgra[y * stride + x0..y * stride + x1];
                        let dst = &self.sent_bgra[y * row_bytes + x0..y * row_bytes + x1];
                        if src != dst {
                            changed = true;
                            break;
                        }
                    }
                    if changed {
                        for y in y0..y1 {
                            let src = &bgra[y * stride + x0..y * stride + x1];
                            let dst = &mut self.sent_bgra[y * row_bytes + x0..y * row_bytes + x1];
                            dst.copy_from_slice(src);
                        }
                        self.dirty_mask[ty * tw + tx] = true;
                        self.dirty_coords.push((tx as u16, ty as u16));
                    }
                }
            }

            if self.dirty_coords.is_empty() {
                return Ok(None);
            }
        } else {
            // Full-surface row diff fallback (when SCK dirty rects are unavailable).
            let tile_row_px = usize::from(TILE_DIM);
            let tile_col_bytes = tile_row_px * 4;

            for ty in 0..th {
                let y0 = ty * tile_row_px;
                let y1 = (y0 + tile_row_px).min(h);
                let row_flags = &mut self.dirty_mask[ty * tw..(ty + 1) * tw];

                for y in y0..y1 {
                    let src_row = &bgra[y * stride..y * stride + row_bytes];
                    let dst_row = &self.sent_bgra[y * row_bytes..(y + 1) * row_bytes];
                    if src_row == dst_row {
                        continue;
                    }
                    for (tx, flag) in row_flags.iter_mut().enumerate() {
                        if !*flag {
                            let x0 = tx * tile_col_bytes;
                            let x1 = (x0 + tile_col_bytes).min(row_bytes);
                            if src_row[x0..x1] != dst_row[x0..x1] {
                                *flag = true;
                            }
                        }
                    }
                }

                for (tx, &is_dirty) in row_flags.iter().enumerate() {
                    if is_dirty {
                        let x0 = tx * tile_col_bytes;
                        let x1 = (x0 + tile_col_bytes).min(row_bytes);
                        for y in y0..y1 {
                            let src = &bgra[y * stride + x0..y * stride + x1];
                            let dst = &mut self.sent_bgra[y * row_bytes + x0..y * row_bytes + x1];
                            dst.copy_from_slice(src);
                        }
                        self.dirty_coords.push((tx as u16, ty as u16));
                    }
                }
            }

            if self.dirty_coords.is_empty() {
                return Ok(None);
            }
        }

        let tile_count = self.dirty_coords.len();
        let is_full_frame = full || tile_count == total_tiles;
        let regions = if is_full_frame {
            Regions::Whole
        } else {
            let mut grid = TileGrid::new(u32::from(width), u32::from(height));
            for &(tx, ty) in &self.dirty_coords {
                let x0 = u32::from(tx) * u32::from(TILE_DIM);
                let y0 = u32::from(ty) * u32::from(TILE_DIM);
                let x1 = (x0 + u32::from(TILE_DIM)).min(u32::from(width));
                let y1 = (y0 + u32::from(TILE_DIM)).min(u32::from(height));
                grid.mark_rect(x0, y0, x1, y1);
            }
            Regions::Tiles(grid)
        };

        let rects = merged_dirty_rects(&self.dirty_mask, tiles_w, tiles_h, width, height);
        let frame_index = self.frame_index;
        self.frame_index = self.frame_index.wrapping_add(1);

        let data = if tile_count < PARALLEL_TILE_THRESHOLD {
            self.inline_chunk.clear();
            encode_tile_slice_into(
                &self.sent_bgra,
                width,
                height,
                &self.dirty_coords,
                &mut self.inline_ws,
                &mut self.inline_chunk,
            )?;
            serialize_progressive_frame(
                frame_index,
                rects,
                std::slice::from_ref(&self.inline_chunk),
                tile_count,
            )?
        } else {
            self.inline_chunk.clear();
            encode_pool().encode_and_serialize(
                &self.sent_bgra,
                width,
                height,
                &self.dirty_coords,
                frame_index,
                rects,
                &mut self.inline_ws,
                &mut self.inline_chunk,
            )?
        };

        Ok(Some(ProgressiveOutput {
            data,
            regions,
            tile_count,
            is_full_frame,
        }))
    }
}

fn serialize_progressive_frame(
    frame_index: u32,
    rects: Vec<RfxRectangle>,
    chunks: &[WorkerChunkBuf],
    total_tiles: usize,
) -> Result<Vec<u8>> {
    let mut tiles: Vec<ProgressiveTile<'_>> = Vec::with_capacity(total_tiles);
    for chunk in chunks {
        let slab = chunk.slab.as_slice();
        for m in &chunk.metas {
            let y_start = m.offset;
            let cb_start = y_start + m.y_len;
            let cr_start = cb_start + m.cb_len;
            let cr_end = cr_start + m.cr_len;
            tiles.push(ProgressiveTile::Simple(TileSimple {
                quant_idx_y: 0,
                quant_idx_cb: 1,
                quant_idx_cr: 1,
                x_idx: m.x_idx,
                y_idx: m.y_idx,
                flags: 0,
                y_data: &slab[y_start..cb_start],
                cb_data: &slab[cb_start..cr_start],
                cr_data: &slab[cr_start..cr_end],
                tail_data: &[],
            }));
        }
    }

    let blocks = [
        ProgressiveBlock::Sync(ProgressiveSyncPdu),
        ProgressiveBlock::Context(ProgressiveContextPdu {
            context_id: 0,
            tile_size: TILE_DIM,
            flags: 0,
        }),
        ProgressiveBlock::FrameBegin(ProgressiveFrameBeginPdu {
            frame_index,
            region_count: 1,
        }),
        ProgressiveBlock::Region(ProgressiveRegion {
            tile_size: TILE_DIM as u8,
            rects,
            quant_vals: vec![BASE_QUANT_Y, BASE_QUANT_CHROMA],
            quant_prog_vals: Vec::new(),
            flags: FLAG_DWT_REDUCE_EXTRAPOLATE,
            tiles,
        }),
        ProgressiveBlock::FrameEnd(ProgressiveFrameEndPdu),
    ];

    encode_progressive_stream(&blocks).map_err(|e| anyhow!("encode_progressive_stream failed: {e}"))
}

// ---------------------------------------------------------------------------
// Persistent high-QoS worker thread pool (zero per-frame thread/heap churn)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BatchJob {
    bgra_ptr: usize,
    bgra_len: usize,
    width: u16,
    height: u16,
    coords_ptr: usize,
    coords_len: usize,
    caller_count: usize,
    worker_chunk_size: usize,
    active_workers: usize,
}

struct PoolSharedState {
    generation: u64,
    job: Option<BatchJob>,
    remaining: usize,
    worker_outputs: Vec<Option<WorkerChunkBuf>>,
    worker_error: Option<String>,
}

struct PoolSync {
    state: Mutex<PoolSharedState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct EncodePool {
    /// Serializes concurrent multi-monitor batch dispatches onto the shared pool.
    dispatch_lock: Mutex<()>,
    num_workers: usize,
    sync: Arc<PoolSync>,
}

fn encode_pool() -> &'static EncodePool {
    static POOL: OnceLock<EncodePool> = OnceLock::new();
    POOL.get_or_init(EncodePool::new)
}

impl EncodePool {
    fn new() -> Self {
        let concurrency = std::thread::available_parallelism()
            .map_or(4, |n| n.get().clamp(2, MAX_ENCODE_CONCURRENCY));
        // Caller runs chunk 0 inline; spawn `concurrency - 1` background workers.
        let num_workers = concurrency.saturating_sub(1);
        let mut worker_outputs = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            worker_outputs.push(Some(WorkerChunkBuf::new()));
        }

        let sync = Arc::new(PoolSync {
            state: Mutex::new(PoolSharedState {
                generation: 0,
                job: None,
                remaining: 0,
                worker_outputs,
                worker_error: None,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut spawned = 0usize;
        for worker_idx in 0..num_workers {
            let sync_clone = Arc::clone(&sync);
            if std::thread::Builder::new()
                .name(format!("egfx-tile-{worker_idx}"))
                .spawn(move || tile_worker_loop(worker_idx, sync_clone))
                .is_ok()
            {
                spawned += 1;
            }
        }

        Self {
            dispatch_lock: Mutex::new(()),
            num_workers: spawned,
            sync,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_and_serialize(
        &self,
        sent_bgra: &[u8],
        width: u16,
        height: u16,
        coords: &[(u16, u16)],
        frame_index: u32,
        rects: Vec<RfxRectangle>,
        caller_ws: &mut CoeffWorkspace,
        caller_chunk: &mut WorkerChunkBuf,
    ) -> Result<Vec<u8>> {
        if self.num_workers == 0 || coords.len() <= 1 {
            encode_tile_slice_into(sent_bgra, width, height, coords, caller_ws, caller_chunk)?;
            return serialize_progressive_frame(
                frame_index,
                rects,
                std::slice::from_ref(caller_chunk),
                coords.len(),
            );
        }

        let _dispatch_guard = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());

        let total_slots = (self.num_workers + 1).min(coords.len());
        let active_workers = total_slots - 1;
        let worker_chunk_size = coords.len().div_ceil(total_slots);
        let caller_count = worker_chunk_size.min(coords.len());

        // Guard guarantees all background workers finish reading `sent_bgra` and
        // `coords` BEFORE this stack frame returns, even if the caller unwinds.
        struct ScopedJobGuard<'a> {
            sync: &'a PoolSync,
            armed: bool,
        }
        impl Drop for ScopedJobGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut st = self.sync.state.lock().unwrap_or_else(|e| e.into_inner());
                    while st.remaining > 0 {
                        st = self
                            .sync
                            .done_cv
                            .wait(st)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    st.job = None;
                }
            }
        }

        {
            let mut st = self.sync.state.lock().unwrap_or_else(|e| e.into_inner());
            st.generation = st.generation.wrapping_add(1);
            st.remaining = active_workers;
            st.worker_error = None;
            st.job = Some(BatchJob {
                bgra_ptr: sent_bgra.as_ptr() as usize,
                bgra_len: sent_bgra.len(),
                width,
                height,
                coords_ptr: coords.as_ptr() as usize,
                coords_len: coords.len(),
                caller_count,
                worker_chunk_size,
                active_workers,
            });
        }
        let mut job_guard = ScopedJobGuard {
            sync: &self.sync,
            armed: true,
        };
        self.sync.work_cv.notify_all();

        // Encode chunk 0 inline on the calling thread while workers process chunks 1..=active_workers.
        let caller_res = encode_tile_slice_into(
            sent_bgra,
            width,
            height,
            &coords[..caller_count],
            caller_ws,
            caller_chunk,
        );

        // Wait for all workers to finish and take their output slabs (zero copy).
        let (taken_chunks, worker_err) = {
            let mut st = self.sync.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.remaining > 0 {
                st = self
                    .sync
                    .done_cv
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
            st.job = None;
            job_guard.armed = false;

            let err = st.worker_error.take();
            let mut chunks = Vec::with_capacity(active_workers + 1);
            // Put caller_chunk first (temporarily moved via mem::replace), followed
            // by worker chunks in strict tile order.
            chunks.push(std::mem::replace(
                caller_chunk,
                WorkerChunkBuf {
                    slab: Vec::new(),
                    metas: Vec::new(),
                },
            ));
            for slot in st.worker_outputs.iter_mut().take(active_workers) {
                if let Some(buf) = slot.take() {
                    chunks.push(buf);
                }
            }
            (chunks, err)
        };

        let serialize_res = match (caller_res, worker_err) {
            (Err(e), _) => Err(e),
            (Ok(()), Some(msg)) => Err(anyhow!("progressive worker encode failed: {msg}")),
            (Ok(()), None) => {
                serialize_progressive_frame(frame_index, rects, &taken_chunks, coords.len())
            }
        };

        // Recycle all chunk slabs (retaining allocated capacities!) back to caller & pool.
        let mut iter = taken_chunks.into_iter();
        if let Some(mut first) = iter.next() {
            first.clear();
            *caller_chunk = first;
        }
        {
            let mut st = self.sync.state.lock().unwrap_or_else(|e| e.into_inner());
            for (idx, mut buf) in iter.enumerate() {
                buf.clear();
                st.worker_outputs[idx] = Some(buf);
            }
        }

        serialize_res
    }
}

fn tile_worker_loop(worker_idx: usize, sync: Arc<PoolSync>) {
    boost_current_thread_qos();
    let mut ws = CoeffWorkspace::new_boxed();
    let mut seen_gen = 0u64;

    loop {
        let (job, mut chunk_buf) = {
            let mut st = sync.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if st.generation != seen_gen {
                    seen_gen = st.generation;
                    if let Some(job) = st.job {
                        if worker_idx < job.active_workers {
                            let buf = st.worker_outputs[worker_idx]
                                .take()
                                .unwrap_or_else(WorkerChunkBuf::new);
                            break (job, buf);
                        }
                    }
                }
                st = sync.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };

        chunk_buf.clear();
        let start = job.caller_count + worker_idx * job.worker_chunk_size;
        let end = (start + job.worker_chunk_size).min(job.coords_len);

        let res = if start < end {
            // SAFETY: `ScopedJobGuard` on the dispatching thread blocks until
            // `st.remaining == 0` before releasing its shared borrows of
            // `sent_bgra` and `coords`.
            let (bgra, coords) = unsafe {
                (
                    std::slice::from_raw_parts(job.bgra_ptr as *const u8, job.bgra_len),
                    std::slice::from_raw_parts(job.coords_ptr as *const (u16, u16), job.coords_len),
                )
            };
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                encode_tile_slice_into(
                    bgra,
                    job.width,
                    job.height,
                    &coords[start..end],
                    &mut ws,
                    &mut chunk_buf,
                )
            }))
            .unwrap_or_else(|_| Err(anyhow!("tile worker panicked")))
        } else {
            Ok(())
        };

        let mut st = sync.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = res {
            if st.worker_error.is_none() {
                st.worker_error = Some(e.to_string());
            }
        }
        st.worker_outputs[worker_idx] = Some(chunk_buf);
        st.remaining -= 1;
        if st.remaining == 0 {
            sync.done_cv.notify_one();
        }
    }
}

// ---------------------------------------------------------------------------
// Per-tile encode pipeline (BGRA -> YCbCr -> 3-level DWT -> Quantize -> RLGR1)
// ---------------------------------------------------------------------------

fn encode_tile_slice_into(
    sent_bgra: &[u8],
    width: u16,
    height: u16,
    coords: &[(u16, u16)],
    ws: &mut CoeffWorkspace,
    out: &mut WorkerChunkBuf,
) -> Result<()> {
    out.metas.reserve(coords.len());
    // Typical compressed 64×64 UI tile is ~150–900 bytes; pre-reserve upfront.
    out.slab
        .reserve(coords.len() * 768 + RLGR_MAX_COMPONENT_BYTES);

    let w = usize::from(width);
    let h = usize::from(height);
    for &(tx, ty) in coords {
        extract_bgra_tile_to_ycbcr(
            sent_bgra,
            w,
            h,
            usize::from(tx) * usize::from(TILE_DIM),
            usize::from(ty) * usize::from(TILE_DIM),
            &mut ws.y,
            &mut ws.cb,
            &mut ws.cr,
        );

        let offset = out.slab.len();
        let y_len = encode_component_fast(&mut ws.y, &mut ws.temp, &BASE_QUANT_Y, &mut out.slab)?;
        let cb_len =
            encode_component_fast(&mut ws.cb, &mut ws.temp, &BASE_QUANT_CHROMA, &mut out.slab)?;
        let cr_len =
            encode_component_fast(&mut ws.cr, &mut ws.temp, &BASE_QUANT_CHROMA, &mut out.slab)?;

        out.metas.push(TileSliceMeta {
            x_idx: tx,
            y_idx: ty,
            offset,
            y_len,
            cb_len,
            cr_len,
        });
    }
    Ok(())
}

/// Encode one 4096-sample component (reduce-extrapolate DWT + base quantize +
/// LL3 delta + RLGR1) directly into the end of `slab`, returning bytes appended.
#[inline]
fn encode_component_fast(
    coeffs: &mut [i16; COEFFICIENTS_PER_COMPONENT],
    temp: &mut [i16; COEFFICIENTS_PER_COMPONENT],
    base_quant: &ComponentCodecQuant,
    slab: &mut Vec<u8>,
) -> Result<usize> {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::dwt_extrapolate_encode(coeffs, temp);
        neon::quantize_component_ccq(coeffs, base_quant);
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        dwt_extrapolate::encode(coeffs, temp);
        quantize_component_ccq_scalar(coeffs, base_quant);
    }

    subband_reconstruction::encode(&mut coeffs[LL3_REDUCE_EXTRAPOLATE_OFFSET..]);

    let start = slab.len();
    slab.resize(start + RLGR_MAX_COMPONENT_BYTES, 0);
    let written = rlgr1_encode_fast(coeffs, &mut slab[start..start + RLGR_MAX_COMPONENT_BYTES])?;
    slab.truncate(start + written);
    Ok(written)
}

#[cfg(not(target_arch = "aarch64"))]
fn quantize_component_ccq_scalar(
    coefficients: &mut [i16; COEFFICIENTS_PER_COMPONENT],
    quant: &ComponentCodecQuant,
) {
    let bands = dwt_extrapolate::band_layout();
    for (band_idx, band) in bands.iter().enumerate() {
        let q = quant.for_band(band_idx);
        if q > 6 {
            let shift = i32::from(q - 6);
            let half = 1i32 << (shift - 1);
            let start = band.offset;
            let end = start + band.count();
            for coeff in &mut coefficients[start..end] {
                let v = (i32::from(*coeff) + half) >> shift;
                *coeff = v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            }
        } else if q < 6 {
            let shift = i32::from(6 - q);
            let start = band.offset;
            let end = start + band.count();
            for coeff in &mut coefficients[start..end] {
                let v = i32::from(*coeff) << shift;
                *coeff = v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fast 64-bit register RLGR1 entropy encoder (bit-exact with MS-RDPRFX 3.1.8.1.7)
// ---------------------------------------------------------------------------

struct BitWriter64<'a> {
    out: &'a mut [u8],
    pos: usize,
    acc: u64,
    bits: u32,
    overflow_bits: usize,
}

impl<'a> BitWriter64<'a> {
    #[inline(always)]
    fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            pos: 0,
            acc: 0,
            bits: 0,
            overflow_bits: 0,
        }
    }

    #[inline(always)]
    fn flush_u64(&mut self, word: u64) {
        if self.pos + 8 <= self.out.len() {
            self.out[self.pos..self.pos + 8].copy_from_slice(&word.to_be_bytes());
            self.pos += 8;
        } else {
            let bytes = word.to_be_bytes();
            let avail = self.out.len().saturating_sub(self.pos);
            if avail > 0 {
                self.out[self.pos..self.pos + avail].copy_from_slice(&bytes[..avail]);
                self.pos += avail;
            }
            self.overflow_bits += (8 - avail) * 8;
        }
    }

    /// Append `count` (`0..=32`) low bits of `val`, MSB-first.
    #[inline(always)]
    fn write_bits(&mut self, count: u32, val: u32) {
        if count == 0 {
            return;
        }
        debug_assert!(count <= 32);
        let v = u64::from(val) & ((1u64 << count) - 1);
        let new_bits = self.bits + count;
        if new_bits < 64 {
            self.acc = (self.acc << count) | v;
            self.bits = new_bits;
        } else {
            let top = 64 - self.bits;
            let shift_rem = count - top;
            let full = if top == 64 {
                v
            } else {
                (self.acc << top) | (v >> shift_rem)
            };
            self.flush_u64(full);
            self.bits = shift_rem;
            self.acc = if shift_rem == 0 {
                0
            } else {
                v & ((1u64 << shift_rem) - 1)
            };
        }
    }

    /// Append `count` one-bits followed by a single terminating zero-bit (`1..10`),
    /// which is the unary prefix of Golomb-Rice coding (`code_gr`).
    #[inline(always)]
    fn write_unary_ones_then_zero(&mut self, mut ones: u32) {
        // Common fast path: `ones + 1 <= 32` (~99.9% of wavelet coefficients!).
        if ones < 32 {
            let total = ones + 1;
            let pattern_u64 = ((1u64 << ones) - 1) << 1; // `ones` 1s followed by a 0
            let new_bits = self.bits + total;
            if new_bits < 64 {
                self.acc = (self.acc << total) | pattern_u64;
                self.bits = new_bits;
                return;
            }
            let top = 64 - self.bits;
            let rem = total - top;
            let full = if top == 64 {
                pattern_u64
            } else {
                (self.acc << top) | (pattern_u64 >> rem)
            };
            self.flush_u64(full);
            self.bits = rem;
            self.acc = if rem == 0 {
                0
            } else {
                pattern_u64 & ((1u64 << rem) - 1)
            };
            return;
        }

        // Slow path for rare huge unary prefixes (`ones >= 32`).
        while ones >= 32 {
            self.write_bits(32, u32::MAX);
            ones -= 32;
        }
        if ones > 0 {
            self.write_bits(ones, (1u32 << ones) - 1);
        }
        self.write_bits(1, 0);
    }

    #[inline]
    fn finish(mut self) -> Result<usize> {
        let rem_bytes = (self.bits as usize).div_ceil(8);
        if rem_bytes > 0 {
            let aligned = self.acc << (64 - self.bits);
            let bytes = aligned.to_be_bytes();
            let avail = self.out.len().saturating_sub(self.pos);
            if rem_bytes <= avail {
                self.out[self.pos..self.pos + rem_bytes].copy_from_slice(&bytes[..rem_bytes]);
                self.pos += rem_bytes;
            } else {
                if avail > 0 {
                    self.out[self.pos..self.pos + avail].copy_from_slice(&bytes[..avail]);
                    self.pos += avail;
                }
                self.overflow_bits += (rem_bytes - avail) * 8;
            }
        }
        if self.overflow_bits > 0 {
            bail!(
                "RLGR1 output buffer too small (needed {} extra bytes)",
                self.overflow_bits.div_ceil(8)
            );
        }
        Ok(self.pos)
    }
}

#[inline(always)]
fn code_gr_fast(bw: &mut BitWriter64<'_>, krp: &mut u32, val: u32) {
    const KP_MAX: u32 = 80;
    const LS_GR: u32 = 3;

    let kr = *krp >> LS_GR;
    let vk = val >> kr;
    bw.write_unary_ones_then_zero(vk);
    if kr != 0 {
        bw.write_bits(kr, val & ((1u32 << kr) - 1));
    }
    if vk == 0 {
        *krp = krp.saturating_sub(2);
    } else if vk > 1 {
        *krp = (*krp + vk).min(KP_MAX);
    }
}

/// Register-buffered RLGR1 encoder producing bit-identical output to
/// `ironrdp_graphics::rlgr::encode(EntropyAlgorithm::Rlgr1, ...)`.
fn rlgr1_encode_fast(input: &[i16], out: &mut [u8]) -> Result<usize> {
    const KP_MAX: u32 = 80;
    const LS_GR: u32 = 3;
    const UP_GR: u32 = 4;
    const DN_GR: u32 = 6;
    const UQ_GR: u32 = 3;
    const DQ_GR: u32 = 3;

    if input.is_empty() {
        bail!("RLGR1 empty input tile");
    }

    let mut k: u32 = 1;
    let mut kp: u32 = 1 << LS_GR;
    let mut krp: u32 = 1 << LS_GR;
    let mut bw = BitWriter64::new(out);

    let len = input.len();
    let mut idx = 0usize;

    while idx < len {
        if k != 0 {
            // Run-Length mode: scan contiguous zeros 8 `i16`s at a time.
            let start_idx = idx;
            while idx + 8 <= len {
                // SAFETY: 8 contiguous `i16`s = 16 bytes; unaligned read checks all 8 at once.
                let chunk =
                    unsafe { std::ptr::read_unaligned(input.as_ptr().add(idx) as *const u128) };
                if chunk != 0 {
                    break;
                }
                idx += 8;
            }
            while idx < len && input[idx] == 0 {
                idx += 1;
            }
            let mut nz = (idx - start_idx) as u32;

            let mut runmax = 1u32 << k;
            while nz >= runmax {
                bw.write_bits(1, 0);
                nz -= runmax;
                kp = (kp + UP_GR).min(KP_MAX);
                k = kp >> LS_GR;
                runmax = 1u32 << k;
            }
            bw.write_bits(1, 1);
            bw.write_bits(k, nz);

            if idx < len {
                let val = input[idx];
                idx += 1;
                let sign = u32::from(val < 0);
                let mag = u32::from(val.unsigned_abs());
                bw.write_bits(1, sign);
                code_gr_fast(&mut bw, &mut krp, mag - 1);
            }

            kp = kp.saturating_sub(DN_GR);
            k = kp >> LS_GR;
        } else {
            // Golomb-Rice mode (RLGR1).
            let val = input[idx];
            idx += 1;
            let sign = u32::from(val < 0);
            let two_ms = u32::from(val.unsigned_abs()) * 2 - sign;
            code_gr_fast(&mut bw, &mut krp, two_ms);
            if two_ms == 0 {
                kp = (kp + UQ_GR).min(KP_MAX);
            } else {
                kp = kp.saturating_sub(DQ_GR);
            }
            k = kp >> LS_GR;
        }
    }

    bw.finish()
}

// ---------------------------------------------------------------------------
// Rectangle merging & BGRA -> YCbCr extraction (NEON + scalar fallback)
// ---------------------------------------------------------------------------

/// Merge dirty 64×64 tiles into minimal horizontal + vertical `RfxRectangle`s
/// clamped to `(width, height)`.
fn merged_dirty_rects(
    dirty_mask: &[bool],
    tiles_w: u16,
    tiles_h: u16,
    width: u16,
    height: u16,
) -> Vec<RfxRectangle> {
    let tw = usize::from(tiles_w);
    let mut prev_row: Vec<RfxRectangle> = Vec::new();
    let mut completed: Vec<RfxRectangle> = Vec::new();

    for ty in 0..tiles_h {
        let y0 = ty.saturating_mul(TILE_DIM).min(height);
        let y1 = ty.saturating_add(1).saturating_mul(TILE_DIM).min(height);
        if y0 >= y1 {
            continue;
        }
        let h = y1 - y0;
        let row_slice = &dirty_mask[usize::from(ty) * tw..(usize::from(ty) + 1) * tw];

        let mut cur_row: Vec<RfxRectangle> = Vec::new();
        let mut tx = 0u16;
        while tx < tiles_w {
            if !row_slice[usize::from(tx)] {
                tx += 1;
                continue;
            }
            let start = tx;
            while tx < tiles_w && row_slice[usize::from(tx)] {
                tx += 1;
            }
            let x0 = start.saturating_mul(TILE_DIM).min(width);
            let x1 = tx.saturating_mul(TILE_DIM).min(width);
            if x0 < x1 {
                cur_row.push(RfxRectangle {
                    x: x0,
                    y: y0,
                    width: x1 - x0,
                    height: h,
                });
            }
        }

        // Coalesce matching `(x, width)` spans vertically with `prev_row`.
        let mut next_active: Vec<RfxRectangle> = Vec::with_capacity(cur_row.len());
        let mut p_idx = 0usize;
        for mut r in cur_row {
            while p_idx < prev_row.len() && prev_row[p_idx].x < r.x {
                completed.push(prev_row[p_idx].clone());
                p_idx += 1;
            }
            if p_idx < prev_row.len()
                && prev_row[p_idx].x == r.x
                && prev_row[p_idx].width == r.width
                && prev_row[p_idx].y.saturating_add(prev_row[p_idx].height) == r.y
            {
                r.y = prev_row[p_idx].y;
                r.height = prev_row[p_idx].height.saturating_add(r.height);
                p_idx += 1;
            }
            next_active.push(r);
        }
        while p_idx < prev_row.len() {
            completed.push(prev_row[p_idx].clone());
            p_idx += 1;
        }
        prev_row = next_active;
    }

    completed.extend(prev_row);
    completed
}

/// Extract a 64×64 tile from tightly-packed BGRA (`[B, G, R, _]`) into spatial
/// ITU-R BT.601 Y, Cb, Cr `i16` arrays, clamping out-of-bounds right/bottom
/// edge pixels to the nearest valid border pixel so wavelet edge energy stays
/// minimal.
#[allow(clippy::too_many_arguments)]
fn extract_bgra_tile_to_ycbcr(
    sent_bgra: &[u8],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    y_out: &mut [i16; COEFFICIENTS_PER_COMPONENT],
    cb_out: &mut [i16; COEFFICIENTS_PER_COMPONENT],
    cr_out: &mut [i16; COEFFICIENTS_PER_COMPONENT],
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        neon::extract_bgra_tile_to_ycbcr(sent_bgra, width, height, x0, y0, y_out, cb_out, cr_out);
    }

    #[cfg(not(target_arch = "aarch64"))]
    extract_bgra_tile_to_ycbcr_scalar(sent_bgra, width, height, x0, y0, y_out, cb_out, cr_out);
}

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn extract_bgra_tile_to_ycbcr_scalar(
    sent_bgra: &[u8],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    y_out: &mut [i16; COEFFICIENTS_PER_COMPONENT],
    cb_out: &mut [i16; COEFFICIENTS_PER_COMPONENT],
    cr_out: &mut [i16; COEFFICIENTS_PER_COMPONENT],
) {
    let row_bytes = width * 4;
    let tile_dim = usize::from(TILE_DIM);

    #[inline(always)]
    fn bgra_px_to_ycbcr(px: &[u8]) -> (i16, i16, i16) {
        let b = i32::from(px[0]);
        let g = i32::from(px[1]);
        let r = i32::from(px[2]);
        let y = (((19595 * r + 38470 * g + 7471 * b + 32768) >> 16) - 128) as i16;
        let cb = ((-11059 * r - 21709 * g + 32768 * b + 32768) >> 16) as i16;
        let cr = ((32768 * r - 27439 * g - 5329 * b + 32768) >> 16) as i16;
        (y, cb, cr)
    }

    if x0 + tile_dim <= width && y0 + tile_dim <= height {
        for row in 0..tile_dim {
            let src_off = (y0 + row) * row_bytes + x0 * 4;
            let src_slice = &sent_bgra[src_off..src_off + tile_dim * 4];
            let dst_base = row * tile_dim;
            for (col, px) in src_slice.chunks_exact(4).enumerate() {
                let (y, cb, cr) = bgra_px_to_ycbcr(px);
                y_out[dst_base + col] = y;
                cb_out[dst_base + col] = cb;
                cr_out[dst_base + col] = cr;
            }
        }
    } else {
        let max_x = width - 1;
        let max_y = height - 1;
        for row in 0..tile_dim {
            let sy = (y0 + row).min(max_y);
            let row_off = sy * row_bytes;
            let dst_base = row * tile_dim;
            for col in 0..tile_dim {
                let sx = (x0 + col).min(max_x);
                let px_off = row_off + sx * 4;
                let (y, cb, cr) = bgra_px_to_ycbcr(&sent_bgra[px_off..px_off + 4]);
                y_out[dst_base + col] = y;
                cb_out[dst_base + col] = cb;
                cr_out[dst_base + col] = cr;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Apple Silicon (`aarch64`) NEON SIMD kernels (bit-exact with scalar reference)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use ironrdp_graphics::dwt_extrapolate;
    use ironrdp_graphics::progressive::{COEFFICIENTS_PER_COMPONENT, TILE_DIM};
    use ironrdp_pdu::codecs::rfx::progressive::ComponentCodecQuant;

    #[inline(always)]
    unsafe fn convert_4_u16_to_ycbcr(
        b4: uint16x4_t,
        g4: uint16x4_t,
        r4: uint16x4_t,
    ) -> (int16x4_t, int16x4_t, int16x4_t) {
        let b32 = vreinterpretq_s32_u32(vmovl_u16(b4));
        let g32 = vreinterpretq_s32_u32(vmovl_u16(g4));
        let r32 = vreinterpretq_s32_u32(vmovl_u16(r4));
        let bias = vdupq_n_s32(32768);
        let c128 = vdupq_n_s32(128);

        let mut y_acc = vmlaq_n_s32(bias, r32, 19595);
        y_acc = vmlaq_n_s32(y_acc, g32, 38470);
        y_acc = vmlaq_n_s32(y_acc, b32, 7471);
        let y16 = vmovn_s32(vsubq_s32(vshrq_n_s32::<16>(y_acc), c128));

        let mut cb_acc = vmlaq_n_s32(bias, r32, -11059);
        cb_acc = vmlaq_n_s32(cb_acc, g32, -21709);
        cb_acc = vmlaq_n_s32(cb_acc, b32, 32768);
        let cb16 = vmovn_s32(vshrq_n_s32::<16>(cb_acc));

        let mut cr_acc = vmlaq_n_s32(bias, r32, 32768);
        cr_acc = vmlaq_n_s32(cr_acc, g32, -27439);
        cr_acc = vmlaq_n_s32(cr_acc, b32, -5329);
        let cr16 = vmovn_s32(vshrq_n_s32::<16>(cr_acc));

        (y16, cb16, cr16)
    }

    #[inline(always)]
    unsafe fn convert_row_64_bgra(
        row_ptr: *const u8,
        y_dst: *mut i16,
        cb_dst: *mut i16,
        cr_dst: *mut i16,
    ) {
        // 64 pixels = 4 chunks of 16 BGRA pixels (64 bytes each).
        for chunk in 0..4usize {
            let col = chunk * 16;
            let bgra = vld4q_u8(row_ptr.add(col * 4));

            // Low 8 pixels
            let b_lo16 = vmovl_u8(vget_low_u8(bgra.0));
            let g_lo16 = vmovl_u8(vget_low_u8(bgra.1));
            let r_lo16 = vmovl_u8(vget_low_u8(bgra.2));
            let (y0, cb0, cr0) = convert_4_u16_to_ycbcr(
                vget_low_u16(b_lo16),
                vget_low_u16(g_lo16),
                vget_low_u16(r_lo16),
            );
            let (y1, cb1, cr1) = convert_4_u16_to_ycbcr(
                vget_high_u16(b_lo16),
                vget_high_u16(g_lo16),
                vget_high_u16(r_lo16),
            );
            vst1q_s16(y_dst.add(col), vcombine_s16(y0, y1));
            vst1q_s16(cb_dst.add(col), vcombine_s16(cb0, cb1));
            vst1q_s16(cr_dst.add(col), vcombine_s16(cr0, cr1));

            // High 8 pixels
            let b_hi16 = vmovl_high_u8(bgra.0);
            let g_hi16 = vmovl_high_u8(bgra.1);
            let r_hi16 = vmovl_high_u8(bgra.2);
            let (y2, cb2, cr2) = convert_4_u16_to_ycbcr(
                vget_low_u16(b_hi16),
                vget_low_u16(g_hi16),
                vget_low_u16(r_hi16),
            );
            let (y3, cb3, cr3) = convert_4_u16_to_ycbcr(
                vget_high_u16(b_hi16),
                vget_high_u16(g_hi16),
                vget_high_u16(r_hi16),
            );
            vst1q_s16(y_dst.add(col + 8), vcombine_s16(y2, y3));
            vst1q_s16(cb_dst.add(col + 8), vcombine_s16(cb2, cb3));
            vst1q_s16(cr_dst.add(col + 8), vcombine_s16(cr2, cr3));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn extract_bgra_tile_to_ycbcr(
        sent_bgra: &[u8],
        width: usize,
        height: usize,
        x0: usize,
        y0: usize,
        y_out: &mut [i16; COEFFICIENTS_PER_COMPONENT],
        cb_out: &mut [i16; COEFFICIENTS_PER_COMPONENT],
        cr_out: &mut [i16; COEFFICIENTS_PER_COMPONENT],
    ) {
        let row_bytes = width * 4;
        let tile_dim = usize::from(TILE_DIM);

        if x0 + tile_dim <= width && y0 + tile_dim <= height {
            let base_ptr = sent_bgra.as_ptr().add(y0 * row_bytes + x0 * 4);
            let y_ptr = y_out.as_mut_ptr();
            let cb_ptr = cb_out.as_mut_ptr();
            let cr_ptr = cr_out.as_mut_ptr();
            for row in 0..tile_dim {
                let dst_off = row * tile_dim;
                convert_row_64_bgra(
                    base_ptr.add(row * row_bytes),
                    y_ptr.add(dst_off),
                    cb_ptr.add(dst_off),
                    cr_ptr.add(dst_off),
                );
            }
        } else {
            // Border tile: clamp into a 256-byte stack row and run the exact NEON kernel.
            let mut clamped_row = [0u8; 256];
            let valid_cols = width.saturating_sub(x0).min(tile_dim);
            let max_y = height - 1;
            let y_ptr = y_out.as_mut_ptr();
            let cb_ptr = cb_out.as_mut_ptr();
            let cr_ptr = cr_out.as_mut_ptr();

            for row in 0..tile_dim {
                let sy = (y0 + row).min(max_y);
                let src_row_off = sy * row_bytes + x0 * 4;
                let copy_bytes = valid_cols * 4;
                clamped_row[..copy_bytes]
                    .copy_from_slice(&sent_bgra[src_row_off..src_row_off + copy_bytes]);
                if valid_cols < tile_dim {
                    let edge_off = sy * row_bytes + (width - 1) * 4;
                    let edge_px: [u8; 4] = sent_bgra[edge_off..edge_off + 4].try_into().unwrap();
                    for col in valid_cols..tile_dim {
                        clamped_row[col * 4..col * 4 + 4].copy_from_slice(&edge_px);
                    }
                }
                let dst_off = row * tile_dim;
                convert_row_64_bgra(
                    clamped_row.as_ptr(),
                    y_ptr.add(dst_off),
                    cb_ptr.add(dst_off),
                    cr_ptr.add(dst_off),
                );
            }
        }
    }

    /// Signed division by 2 truncating toward zero (`v / 2` in Rust `i32`).
    #[inline(always)]
    unsafe fn div2_trunc_s32(v: int32x4_t) -> int32x4_t {
        vshrq_n_s32::<1>(vsubq_s32(v, vshrq_n_s32::<31>(v)))
    }

    /// Predict 8 high-pass samples: `((x1 - (x0 + x2) / 2) / 2) as i16`.
    #[inline(always)]
    unsafe fn dwt_predict_8(x0: int16x8_t, x1: int16x8_t, x2: int16x8_t) -> int16x8_t {
        let avg_lo = div2_trunc_s32(vaddl_s16(vget_low_s16(x0), vget_low_s16(x2)));
        let avg_hi = div2_trunc_s32(vaddl_high_s16(x0, x2));

        let h_lo = div2_trunc_s32(vsubq_s32(vmovl_s16(vget_low_s16(x1)), avg_lo));
        let h_hi = div2_trunc_s32(vsubq_s32(vmovl_high_s16(x1), avg_hi));

        vcombine_s16(vmovn_s32(h_lo), vmovn_s32(h_hi))
    }

    /// Update 8 low-pass samples: `(x_even + (h_prev + h_curr) / 2) as i16`.
    #[inline(always)]
    unsafe fn dwt_update_8(x_even: int16x8_t, h_prev: int16x8_t, h_curr: int16x8_t) -> int16x8_t {
        let avg_lo = div2_trunc_s32(vaddl_s16(vget_low_s16(h_prev), vget_low_s16(h_curr)));
        let avg_hi = div2_trunc_s32(vaddl_high_s16(h_prev, h_curr));

        let l_lo = vaddq_s32(vmovl_s16(vget_low_s16(x_even)), avg_lo);
        let l_hi = vaddq_s32(vmovl_high_s16(x_even), avg_hi);

        vcombine_s16(vmovn_s32(l_lo), vmovn_s32(l_hi))
    }

    #[inline(always)]
    unsafe fn add_trunc_8(a: int16x8_t, b: int16x8_t) -> int16x8_t {
        vaddq_s16(a, b)
    }

    pub(super) unsafe fn dwt_extrapolate_encode(
        buffer: &mut [i16; COEFFICIENTS_PER_COMPONENT],
        temp: &mut [i16; COEFFICIENTS_PER_COMPONENT],
    ) {
        encode_block_neon(buffer, temp, 33, 31);
        encode_block_neon(&mut buffer[3007..], temp, 17, 16);
        encode_block_neon(&mut buffer[3807..], temp, 9, 8);
    }

    unsafe fn encode_block_neon(buffer: &mut [i16], temp: &mut [i16], n_l: usize, n_h: usize) {
        let src_w = n_l + n_h;
        let hl_off = 0;
        let lh_off = n_h * n_l;
        let hh_off = lh_off + n_l * n_h;
        let ll_off = hh_off + n_h * n_h;

        let l_off = 0;
        let h_off = n_l * src_w;

        // 1. Fused vertical Predict + Update across 8 columns per vector pass.
        let src_ptr = buffer.as_ptr();
        let tmp_ptr = temp.as_mut_ptr();
        let mut col = 0usize;
        while col + 8 <= src_w {
            let mut curr_even = vld1q_s16(src_ptr.add(col));
            let x1_0 = vld1q_s16(src_ptr.add(src_w + col));
            let x2_0 = vld1q_s16(src_ptr.add(2 * src_w + col));

            let mut prev_h = dwt_predict_8(curr_even, x1_0, x2_0);
            vst1q_s16(tmp_ptr.add(h_off + col), prev_h);
            vst1q_s16(tmp_ptr.add(l_off + col), add_trunc_8(curr_even, prev_h));
            curr_even = x2_0;

            for i in 1..n_h {
                let x1 = vld1q_s16(src_ptr.add((2 * i + 1) * src_w + col));
                let x2 = vld1q_s16(src_ptr.add((2 * i + 2) * src_w + col));
                let h_curr = dwt_predict_8(curr_even, x1, x2);
                vst1q_s16(tmp_ptr.add(h_off + i * src_w + col), h_curr);
                let l_curr = dwt_update_8(curr_even, prev_h, h_curr);
                vst1q_s16(tmp_ptr.add(l_off + i * src_w + col), l_curr);
                prev_h = h_curr;
                curr_even = x2;
            }

            if n_l <= n_h + 1 {
                vst1q_s16(
                    tmp_ptr.add(l_off + n_h * src_w + col),
                    add_trunc_8(curr_even, prev_h),
                );
            } else {
                // `curr_even` is row `2 * n_h` == `src_w - 2`; load row `src_w - 1`.
                let half_lo = div2_trunc_s32(vmovl_s16(vget_low_s16(prev_h)));
                let half_hi = div2_trunc_s32(vmovl_high_s16(prev_h));
                let l_nh = add_trunc_8(
                    curr_even,
                    vcombine_s16(vmovn_s32(half_lo), vmovn_s32(half_hi)),
                );
                vst1q_s16(tmp_ptr.add(l_off + n_h * src_w + col), l_nh);

                let x_last = vld1q_s16(src_ptr.add((src_w - 1) * src_w + col));
                // `2 * x_last - curr_even` truncated to i16:
                let extrap = vsubq_s16(vaddq_s16(x_last, x_last), curr_even);
                vst1q_s16(tmp_ptr.add(l_off + (n_h + 1) * src_w + col), extrap);
            }

            col += 8;
        }

        // Scalar tail column (0 cols at level 1; 1 col at levels 2 & 3).
        for c in col..src_w {
            dwt_col_scalar(
                buffer,
                c,
                src_w,
                temp,
                l_off + c,
                h_off + c,
                src_w,
                n_l,
                n_h,
            );
        }

        // 2. Horizontal Predict + Update on L rows -> LL & HL.
        for row in 0..n_l {
            let l_start = l_off + row * src_w;
            dwt_row_scattered_neon(
                &temp[l_start..l_start + src_w],
                buffer,
                ll_off + row * n_l,
                hl_off + row * n_h,
                n_l,
                n_h,
            );
        }

        // 3. Horizontal Predict + Update on H rows -> LH & HH.
        for row in 0..n_h {
            let h_start = h_off + row * src_w;
            dwt_row_scattered_neon(
                &temp[h_start..h_start + src_w],
                buffer,
                lh_off + row * n_l,
                hh_off + row * n_h,
                n_l,
                n_h,
            );
        }
    }

    unsafe fn dwt_row_scattered_neon(
        input: &[i16],
        out: &mut [i16],
        low_off: usize,
        high_off: usize,
        n_l: usize,
        n_h: usize,
    ) {
        let in_ptr = input.as_ptr();
        let out_ptr = out.as_mut_ptr();

        let mut i = 0usize;
        let mut prev_tail_vec = vdupq_n_s16(0);

        while i + 8 <= n_h {
            // Deinterleave 16 samples into 8 even (`pair.0`) and 8 odd (`pair.1`).
            let pair = vld2q_s16(in_ptr.add(2 * i));
            let next_even = vdupq_n_s16(*in_ptr.add(2 * i + 16));
            let x2 = vextq_s16::<1>(pair.0, next_even);

            let h_vec = dwt_predict_8(pair.0, pair.1, x2);
            vst1q_s16(out_ptr.add(high_off + i), h_vec);

            // For `i == 0`, lane 0 needs `h_prev == h_vec[0]` so `(h0 + h0)/2 == h0`.
            if i == 0 {
                prev_tail_vec = vdupq_n_s16(vgetq_lane_s16::<0>(h_vec));
            }
            let h_prev = vextq_s16::<7>(prev_tail_vec, h_vec);
            let l_vec = dwt_update_8(pair.0, h_prev, h_vec);
            vst1q_s16(out_ptr.add(low_off + i), l_vec);

            prev_tail_vec = h_vec;
            i += 8;
        }

        // Scalar tail for remaining high-pass / low-pass positions.
        for k in i..n_h {
            let x0 = i32::from(input[2 * k]);
            let x1 = i32::from(input[2 * k + 1]);
            let x2 = i32::from(input[2 * k + 2]);
            out[high_off + k] = ((x1 - (x0 + x2) / 2) / 2) as i16;
        }
        if i == 0 {
            out[low_off] = (i32::from(input[0]) + i32::from(out[high_off])) as i16;
            i = 1;
        }
        for k in i..n_h {
            let h_prev = i32::from(out[high_off + k - 1]);
            let h_curr = i32::from(out[high_off + k]);
            out[low_off + k] = (i32::from(input[2 * k]) + (h_prev + h_curr) / 2) as i16;
        }

        let h_last = i32::from(out[high_off + n_h - 1]);
        if n_l <= n_h + 1 {
            out[low_off + n_h] = (i32::from(input[2 * n_h]) + h_last) as i16;
        } else {
            let n = n_l + n_h;
            out[low_off + n_h] = (i32::from(input[2 * n_h]) + h_last / 2) as i16;
            out[low_off + n_h + 1] = (2 * i32::from(input[n - 1]) - i32::from(input[n - 2])) as i16;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dwt_col_scalar(
        src: &[i16],
        s_start: usize,
        s_stride: usize,
        dst: &mut [i16],
        l_start: usize,
        h_start: usize,
        d_stride: usize,
        n_l: usize,
        n_h: usize,
    ) {
        let x = |i: usize| i32::from(src[s_start + i * s_stride]);
        for i in 0..n_h {
            dst[h_start + i * d_stride] =
                ((x(2 * i + 1) - (x(2 * i) + x(2 * i + 2)) / 2) / 2) as i16;
        }
        dst[l_start] = (x(0) + i32::from(dst[h_start])) as i16;
        for i in 1..n_h {
            let h_prev = i32::from(dst[h_start + (i - 1) * d_stride]);
            let h_curr = i32::from(dst[h_start + i * d_stride]);
            dst[l_start + i * d_stride] = (x(2 * i) + (h_prev + h_curr) / 2) as i16;
        }
        let h_last = i32::from(dst[h_start + (n_h - 1) * d_stride]);
        if n_l <= n_h + 1 {
            dst[l_start + n_h * d_stride] = (x(2 * n_h) + h_last) as i16;
        } else {
            let n = n_l + n_h;
            dst[l_start + n_h * d_stride] = (x(2 * n_h) + h_last / 2) as i16;
            dst[l_start + (n_h + 1) * d_stride] = (2 * x(n - 1) - x(n - 2)) as i16;
        }
    }

    pub(super) unsafe fn quantize_component_ccq(
        coefficients: &mut [i16; COEFFICIENTS_PER_COMPONENT],
        quant: &ComponentCodecQuant,
    ) {
        let bands = dwt_extrapolate::band_layout();
        let ptr = coefficients.as_mut_ptr();

        for (band_idx, band) in bands.iter().enumerate() {
            let q = quant.for_band(band_idx);
            if q == 6 {
                continue;
            }
            let start = band.offset;
            let end = start + band.count();

            if q > 6 {
                let shift = i32::from(q - 6);
                let half_val = 1i32 << (shift - 1);
                let half_vec = vdupq_n_s32(half_val);
                let neg_shift_vec = vdupq_n_s32(-shift);

                let mut idx = start;
                while idx + 8 <= end {
                    let v = vld1q_s16(ptr.add(idx));
                    let lo = vshlq_s32(
                        vaddq_s32(vmovl_s16(vget_low_s16(v)), half_vec),
                        neg_shift_vec,
                    );
                    let hi = vshlq_s32(vaddq_s32(vmovl_high_s16(v), half_vec), neg_shift_vec);
                    vst1q_s16(ptr.add(idx), vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)));
                    idx += 8;
                }
                for coeff in &mut coefficients[idx..end] {
                    let v = (i32::from(*coeff) + half_val) >> shift;
                    *coeff = v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                }
            } else {
                let shift = i32::from(6 - q);
                for coeff in &mut coefficients[start..end] {
                    let v = i32::from(*coeff) << shift;
                    *coeff = v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Single-slot latest-frame coalescing mailbox (zero-copy CVPixelBuffer + damage)
// ---------------------------------------------------------------------------

/// Backing pixel storage for a queued [`ProgressiveFrame`].
pub enum ProgressiveFrameSource {
    /// Zero-copy retained CoreVideo `IOSurface` pixel buffer (locked only when
    /// the progressive worker pops and encodes the frame).
    #[cfg(target_os = "macos")]
    PixelBuffer(screencapturekit::cv::CVPixelBuffer),
    /// Heap-copied tightly-packed or strided BGRA bytes (extra monitors, NV12
    /// fallback, and cross-platform tests).
    OwnedBgra { bgra: Vec<u8>, stride: usize },
}

/// One captured frame pulled from [`ProgressiveReceiver`].
pub struct ProgressiveFrame {
    pub source: ProgressiveFrameSource,
    pub width: u16,
    pub height: u16,
    pub force_full: bool,
    pub damage: ProgressiveDamage,
    pub seq: u64,
}

struct MailboxInner {
    pending: Option<ProgressiveFrame>,
    spare_buf: Vec<u8>,
    next_seq: u64,
    force_full_latched: bool,
    closed: bool,
}

struct MailboxShared {
    inner: Mutex<MailboxInner>,
    cv: Condvar,
}

/// Capture-side handle for the single-slot Progressive mailbox.
/// Dropping this handle closes the mailbox and wakes the worker thread to exit.
pub struct ProgressiveSender {
    shared: Arc<MailboxShared>,
}

/// Worker-side handle for the single-slot Progressive mailbox.
pub struct ProgressiveReceiver {
    shared: Arc<MailboxShared>,
}

/// Create a paired `(ProgressiveSender, ProgressiveReceiver)` mailbox.
pub fn progressive_mailbox() -> (ProgressiveSender, ProgressiveReceiver) {
    let shared = Arc::new(MailboxShared {
        inner: Mutex::new(MailboxInner {
            pending: None,
            spare_buf: Vec::new(),
            next_seq: 0,
            force_full_latched: true,
            closed: false,
        }),
        cv: Condvar::new(),
    });
    (
        ProgressiveSender {
            shared: shared.clone(),
        },
        ProgressiveReceiver { shared },
    )
}

impl ProgressiveSender {
    /// Zero-copy submission of a ScreenCaptureKit `CVPixelBuffer` plus optional
    /// pixel-space damage rectangles. Overwriting an unshipped older frame
    /// unions its damage rectangles so no intermediate redraw is ever lost.
    #[cfg(target_os = "macos")]
    pub fn submit_pixel_buffer(
        &self,
        pixel_buffer: &screencapturekit::cv::CVPixelBuffer,
        width: u16,
        height: u16,
        force_full: bool,
        damage_rects: Option<Vec<DamageRect>>,
    ) -> Result<u64> {
        if width == 0 || height == 0 {
            bail!("progressive mailbox: zero dimensions ({width}x{height})");
        }
        let retained = pixel_buffer.clone();

        let mut inner = self.shared.inner.lock().unwrap();
        let mut damage = match inner.pending.take() {
            Some(prev) => {
                if prev.width != width || prev.height != height {
                    ProgressiveDamage::Unknown
                } else {
                    let mut d = prev.damage;
                    d.merge_with(damage_rects);
                    d
                }
            }
            None => ProgressiveDamage::from_option(damage_rects),
        };
        inner.next_seq += 1;
        let seq = inner.next_seq;
        inner.force_full_latched |= force_full;
        let full = inner.force_full_latched;
        if full {
            damage = ProgressiveDamage::Unknown;
        }
        inner.pending = Some(ProgressiveFrame {
            source: ProgressiveFrameSource::PixelBuffer(retained),
            width,
            height,
            force_full: full,
            damage,
            seq,
        });
        drop(inner);
        self.shared.cv.notify_all();
        Ok(seq)
    }

    /// Place a BGRA slice into the mailbox, overwriting any unshipped older frame
    /// while reusing heap storage.
    pub fn submit(
        &self,
        bgra: &[u8],
        stride: usize,
        width: u16,
        height: u16,
        force_full: bool,
    ) -> Result<u64> {
        self.submit_bgra_with_damage(bgra, stride, width, height, force_full, None)
    }

    /// Like [`Self::submit`], with optional pixel-space damage rectangles.
    pub fn submit_bgra_with_damage(
        &self,
        bgra: &[u8],
        stride: usize,
        width: u16,
        height: u16,
        force_full: bool,
        damage_rects: Option<Vec<DamageRect>>,
    ) -> Result<u64> {
        if width == 0 || height == 0 {
            bail!("progressive mailbox: zero dimensions ({width}x{height})");
        }
        let w = usize::from(width);
        let h = usize::from(height);
        let row_bytes = w * 4;
        if stride < row_bytes {
            bail!("progressive mailbox: stride {stride} < row_bytes {row_bytes}");
        }
        let min_len = stride * (h - 1) + row_bytes;
        if bgra.len() < min_len {
            bail!(
                "progressive mailbox: buffer len {} < required {min_len}",
                bgra.len()
            );
        }
        let tight_len = row_bytes * h;

        let mut inner = self.shared.inner.lock().unwrap();
        let (mut buf, mut damage) = match inner.pending.take() {
            Some(prev) => {
                let d = if prev.width != width || prev.height != height {
                    ProgressiveDamage::Unknown
                } else {
                    let mut d = prev.damage;
                    d.merge_with(damage_rects);
                    d
                };
                let recycled = match prev.source {
                    ProgressiveFrameSource::OwnedBgra { bgra, .. } => bgra,
                    #[cfg(target_os = "macos")]
                    ProgressiveFrameSource::PixelBuffer(_) => std::mem::take(&mut inner.spare_buf),
                };
                (recycled, d)
            }
            None => (
                std::mem::take(&mut inner.spare_buf),
                ProgressiveDamage::from_option(damage_rects),
            ),
        };
        buf.resize(tight_len, 0);
        if stride == row_bytes {
            buf.copy_from_slice(&bgra[..tight_len]);
        } else {
            for y in 0..h {
                let src = &bgra[y * stride..y * stride + row_bytes];
                buf[y * row_bytes..(y + 1) * row_bytes].copy_from_slice(src);
            }
        }
        inner.next_seq += 1;
        let seq = inner.next_seq;
        inner.force_full_latched |= force_full;
        let full = inner.force_full_latched;
        if full {
            damage = ProgressiveDamage::Unknown;
        }
        inner.pending = Some(ProgressiveFrame {
            source: ProgressiveFrameSource::OwnedBgra {
                bgra: buf,
                stride: row_bytes,
            },
            width,
            height,
            force_full: full,
            damage,
            seq,
        });
        drop(inner);
        self.shared.cv.notify_all();
        Ok(seq)
    }

    /// Latch a full-surface repaint onto the next encoded frame (e.g. manual resync).
    pub fn request_full_frame(&self) {
        let mut inner = self.shared.inner.lock().unwrap();
        inner.force_full_latched = true;
        if let Some(p) = inner.pending.as_mut() {
            p.force_full = true;
            p.damage = ProgressiveDamage::Unknown;
        }
    }

    /// Wake the worker thread immediately when `FrameAcknowledge` opens the send window.
    pub fn notify_ack(&self) {
        self.shared.cv.notify_all();
    }
}

impl Drop for ProgressiveSender {
    fn drop(&mut self) {
        let mut inner = self.shared.inner.lock().unwrap();
        inner.closed = true;
        inner.pending = None;
        drop(inner);
        self.shared.cv.notify_all();
    }
}

impl ProgressiveReceiver {
    /// Block until a pending frame is available or the sender is dropped.
    /// Returns `false` when closed and drained.
    pub fn wait_for_pending(&self) -> bool {
        let mut inner = self.shared.inner.lock().unwrap();
        while inner.pending.is_none() && !inner.closed {
            inner = self.shared.cv.wait(inner).unwrap();
        }
        !inner.closed && inner.pending.is_some()
    }

    /// Wait up to `timeout` for a frame ack notification or sender teardown.
    /// Returns `false` if the mailbox closed.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        let inner = self.shared.inner.lock().unwrap();
        if inner.closed {
            return false;
        }
        let (inner, _) = self.shared.cv.wait_timeout(inner, timeout).unwrap();
        !inner.closed
    }

    /// Pop the latest coalesced frame for encoding, clearing the `force_full` latch.
    pub fn take_pending(&self) -> Option<ProgressiveFrame> {
        let mut inner = self.shared.inner.lock().unwrap();
        if inner.closed {
            return None;
        }
        let frame = inner.pending.take()?;
        inner.force_full_latched = false;
        Some(frame)
    }

    /// Return an owned BGRA buffer to the mailbox so the next `submit` reuses its allocation.
    pub fn recycle_buffer(&self, mut buf: Vec<u8>) {
        buf.clear();
        let mut inner = self.shared.inner.lock().unwrap();
        if inner.spare_buf.capacity() < buf.capacity() {
            inner.spare_buf = buf;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ironrdp_core::{Encode, WriteCursor};
    use ironrdp_dvc::DvcProcessor;
    use ironrdp_egfx::client::{BitmapUpdate, GraphicsPipelineClient};
    use ironrdp_egfx::pdu::{
        CapabilitiesAdvertisePdu, CapabilitiesV10Flags, CapabilitySet, GfxPdu, PixelFormat,
        RawCapabilitySet,
    };
    use ironrdp_egfx::server::{GraphicsPipelineHandler, GraphicsPipelineServer};
    use ironrdp_graphics::progressive::encode_first_pass;
    use ironrdp_pdu::gcc::{Monitor, MonitorFlags};

    struct NoopServerHandler;
    impl GraphicsPipelineHandler for NoopServerHandler {
        fn capabilities_advertise(&mut self, _pdu: &CapabilitiesAdvertisePdu) {}
        fn on_ready(&mut self, _negotiated: &CapabilitySet) {}
    }

    struct TestClientCanvas {
        width: u16,
        height: u16,
        rgba: Vec<u8>,
        frames_completed: u32,
    }

    impl TestClientCanvas {
        fn new() -> Self {
            Self {
                width: 0,
                height: 0,
                rgba: Vec::new(),
                frames_completed: 0,
            }
        }

        fn pixel_rgba(&self, x: u16, y: u16) -> [u8; 4] {
            let off = (usize::from(y) * usize::from(self.width) + usize::from(x)) * 4;
            [
                self.rgba[off],
                self.rgba[off + 1],
                self.rgba[off + 2],
                self.rgba[off + 3],
            ]
        }
    }

    impl ironrdp_egfx::client::GraphicsPipelineHandler for TestClientCanvas {
        fn capabilities(&self) -> Vec<CapabilitySet> {
            vec![CapabilitySet::V10 {
                flags: CapabilitiesV10Flags::AVC_DISABLED,
            }]
        }

        fn on_reset_graphics(&mut self, width: u32, height: u32) {
            self.width = width as u16;
            self.height = height as u16;
            self.rgba = vec![0u8; (width * height * 4) as usize];
        }

        fn on_bitmap_updated(&mut self, update: &BitmapUpdate) {
            let dst_x = usize::from(update.destination_rectangle.left);
            let dst_y = usize::from(update.destination_rectangle.top);
            let w = usize::from(update.width);
            let h = usize::from(update.height);
            let dst_stride = usize::from(self.width) * 4;
            let src_stride = w * 4;
            for row in 0..h {
                if dst_y + row >= usize::from(self.height) {
                    break;
                }
                let copy_w = w.min(usize::from(self.width).saturating_sub(dst_x));
                let src_off = row * src_stride;
                let dst_off = (dst_y + row) * dst_stride + dst_x * 4;
                self.rgba[dst_off..dst_off + copy_w * 4]
                    .copy_from_slice(&update.data[src_off..src_off + copy_w * 4]);
            }
        }

        fn on_frame_complete(&mut self, _frame_id: u32) {
            self.frames_completed += 1;
        }
    }

    fn pump_server_to_client(
        server: &mut GraphicsPipelineServer,
        client: &mut GraphicsPipelineClient,
    ) {
        let out = server.drain_output();
        for msg in out {
            let mut raw = vec![0u8; msg.size()];
            msg.encode(&mut WriteCursor::new(&mut raw)).unwrap();
            let replies = DvcProcessor::process(client, 0, &raw).unwrap();
            for reply in replies {
                let mut rbuf = vec![0u8; reply.size()];
                reply.encode(&mut WriteCursor::new(&mut rbuf)).unwrap();
                let _ = DvcProcessor::process(server, 0, &rbuf);
            }
        }
    }

    fn fill_rect_bgra(buf: &mut [u8], width: u16, x0: u16, y0: u16, w: u16, h: u16, bgra: [u8; 4]) {
        let stride = usize::from(width) * 4;
        for y in usize::from(y0)..usize::from(y0 + h) {
            for x in usize::from(x0)..usize::from(x0 + w) {
                let off = y * stride + x * 4;
                buf[off..off + 4].copy_from_slice(&bgra);
            }
        }
    }

    #[test]
    fn neon_and_fast_rlgr1_are_bit_exact_with_reference_encode_first_pass() {
        // Test interior AND odd-sized border tiles across flat, gradient, UI edges, and pseudo-random noise!
        let (width, height) = (100usize, 70usize);
        let mut bgra = vec![0u8; width * height * 4];
        let mut seed = 0x9E37_79B9u32;
        for px in bgra.chunks_exact_mut(4) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            px[0] = (seed & 0xFF) as u8;
            px[1] = ((seed >> 8) & 0xFF) as u8;
            px[2] = ((seed >> 16) & 0xFF) as u8;
            px[3] = 0xFF;
        }
        // Inject sharp black/white/primary-color extremes in top rows.
        bgra[0..16].copy_from_slice(&[
            0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 255, 255, 255, 0, 0, 255,
        ]);

        for &(tx, ty) in &[(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
            let x0 = tx * 64;
            let y0 = ty * 64;

            let mut y_ref = [0i16; COEFFICIENTS_PER_COMPONENT];
            let mut cb_ref = [0i16; COEFFICIENTS_PER_COMPONENT];
            let mut cr_ref = [0i16; COEFFICIENTS_PER_COMPONENT];
            extract_bgra_tile_to_ycbcr_scalar(
                &bgra,
                width,
                height,
                x0,
                y0,
                &mut y_ref,
                &mut cb_ref,
                &mut cr_ref,
            );

            let mut y_fast = [0i16; COEFFICIENTS_PER_COMPONENT];
            let mut cb_fast = [0i16; COEFFICIENTS_PER_COMPONENT];
            let mut cr_fast = [0i16; COEFFICIENTS_PER_COMPONENT];
            extract_bgra_tile_to_ycbcr(
                &bgra,
                width,
                height,
                x0,
                y0,
                &mut y_fast,
                &mut cb_fast,
                &mut cr_fast,
            );

            assert_eq!(y_fast, y_ref, "Y mismatch at tile ({tx}, {ty})");
            assert_eq!(cb_fast, cb_ref, "Cb mismatch at tile ({tx}, {ty})");
            assert_eq!(cr_fast, cr_ref, "Cr mismatch at tile ({tx}, {ty})");

            let mut temp = [0i16; COEFFICIENTS_PER_COMPONENT];
            for (mut ref_c, mut fast_c, quant) in [
                (y_ref, y_fast, BASE_QUANT_Y),
                (cb_ref, cb_fast, BASE_QUANT_CHROMA),
                (cr_ref, cr_fast, BASE_QUANT_CHROMA),
            ] {
                let mut ref_out = vec![0u8; RLGR_MAX_COMPONENT_BYTES];
                let ref_len = encode_first_pass(
                    &mut ref_c,
                    &mut ref_out,
                    &quant,
                    &ComponentCodecQuant::LOSSLESS,
                    true,
                )
                .unwrap();

                let mut fast_slab = Vec::new();
                let fast_len =
                    encode_component_fast(&mut fast_c, &mut temp, &quant, &mut fast_slab).unwrap();

                assert_eq!(
                    ref_c, fast_c,
                    "DWT+quantize+LL3 coefficients diverged at tile ({tx}, {ty})"
                );
                assert_eq!(fast_len, ref_len);
                assert_eq!(
                    &fast_slab[..],
                    &ref_out[..ref_len],
                    "RLGR1 bitstream diverged at tile ({tx}, {ty})"
                );
            }
        }
    }

    #[test]
    fn damage_guided_diff_encodes_only_changed_candidate_tiles() {
        let (width, height) = (256u16, 192u16); // 4x3 = 12 tiles
        let stride = usize::from(width) * 4;
        let mut bgra = vec![0x20u8; usize::from(width) * usize::from(height) * 4];
        let mut prog = ProgressiveState::new(width, height);

        let initial = prog
            .encode_dirty_with_damage(&bgra, stride, width, height, false, None)
            .unwrap()
            .unwrap();
        assert_eq!(initial.tile_count, 12);

        // Empty OS damage rects short-circuit immediately to None.
        assert!(prog
            .encode_dirty_with_damage(&bgra, stride, width, height, false, Some(&[]))
            .unwrap()
            .is_none());

        // Paint a 10x10 patch at (140, 70) -> tile (2, 1), but give a wider OS
        // bounding rect covering tiles (1..=2, 1..=2). Only tile (2, 1) actually
        // changed pixels, so only 1 tile must be emitted!
        fill_rect_bgra(&mut bgra, width, 140, 70, 10, 10, [0, 200, 50, 255]);
        let wide_damage = [DamageRect {
            x: 64,
            y: 64,
            width: 128,
            height: 128,
        }];
        let out = prog
            .encode_dirty_with_damage(&bgra, stride, width, height, false, Some(&wide_damage))
            .unwrap()
            .unwrap();
        assert!(!out.is_full_frame);
        assert_eq!(out.tile_count, 1);
    }

    #[test]
    fn roundtrips_bgra_colors_and_dirty_tiles_over_non_avc_egfx() {
        let (width, height) = (100u16, 70u16);
        let mut server = GraphicsPipelineServer::new(Box::new(NoopServerHandler));
        let canvas = Arc::new(Mutex::new(TestClientCanvas::new()));

        struct SharedCanvas(Arc<Mutex<TestClientCanvas>>);
        impl ironrdp_egfx::client::GraphicsPipelineHandler for SharedCanvas {
            fn capabilities(&self) -> Vec<CapabilitySet> {
                self.0.lock().unwrap().capabilities()
            }
            fn on_reset_graphics(&mut self, w: u32, h: u32) {
                self.0.lock().unwrap().on_reset_graphics(w, h);
            }
            fn on_bitmap_updated(&mut self, update: &BitmapUpdate) {
                self.0.lock().unwrap().on_bitmap_updated(update);
            }
            fn on_frame_complete(&mut self, fid: u32) {
                self.0.lock().unwrap().on_frame_complete(fid);
            }
        }

        let mut client = GraphicsPipelineClient::new(Box::new(SharedCanvas(canvas.clone())), None);

        let v10_no_avc = CapabilitySet::V10 {
            flags: CapabilitiesV10Flags::AVC_DISABLED,
        };
        let adv_pdu =
            GfxPdu::CapabilitiesAdvertise(CapabilitiesAdvertisePdu(vec![RawCapabilitySet::from(
                &v10_no_avc,
            )]));
        let mut adv_bytes = vec![0u8; adv_pdu.size()];
        adv_pdu
            .encode(&mut WriteCursor::new(&mut adv_bytes))
            .unwrap();
        let _ = DvcProcessor::process(&mut server, 0, &adv_bytes).unwrap();
        assert!(server.is_ready());

        server.resize_with_monitors(
            width,
            height,
            vec![Monitor {
                left: 0,
                top: 0,
                right: i32::from(width) - 1,
                bottom: i32::from(height) - 1,
                flags: MonitorFlags::PRIMARY,
            }],
        );
        let sid = server
            .create_surface_with_format(width, height, PixelFormat::XRgb)
            .unwrap();
        assert!(server.map_surface_to_output(sid, 0, 0));
        pump_server_to_client(&mut server, &mut client);

        let mut bgra = vec![0u8; usize::from(width) * usize::from(height) * 4];
        fill_rect_bgra(&mut bgra, width, 0, 0, 64, 64, [0, 0, 255, 255]); // Red
        fill_rect_bgra(&mut bgra, width, 64, 0, 36, 70, [255, 0, 0, 255]); // Blue

        let mut prog = ProgressiveState::new(width, height);
        let out1 = prog
            .encode_dirty(&bgra, usize::from(width) * 4, width, height, false)
            .unwrap()
            .expect("initial frame must encode all tiles");
        assert!(out1.is_full_frame);
        assert_eq!(out1.tile_count, 4);

        assert!(server
            .send_remotefx_progressive_frame(sid, 0, out1.data, 16)
            .is_some());
        pump_server_to_client(&mut server, &mut client);

        {
            let c = canvas.lock().unwrap();
            assert_eq!(c.frames_completed, 1);
            let red_px = c.pixel_rgba(16, 16);
            assert!(
                red_px[0] > 235 && red_px[1] < 20 && red_px[2] < 20,
                "expected red RGBA, got {red_px:?}"
            );
            let blue_px = c.pixel_rgba(95, 65);
            assert!(
                blue_px[2] > 235 && blue_px[0] < 20 && blue_px[1] < 20,
                "expected blue RGBA near odd border, got {blue_px:?}"
            );
        }

        assert!(prog
            .encode_dirty(&bgra, usize::from(width) * 4, width, height, false)
            .unwrap()
            .is_none());

        fill_rect_bgra(&mut bgra, width, 70, 65, 10, 5, [0, 255, 0, 255]);
        let out3 = prog
            .encode_dirty(&bgra, usize::from(width) * 4, width, height, false)
            .unwrap()
            .expect("single dirty tile must encode");
        assert!(!out3.is_full_frame);
        assert_eq!(out3.tile_count, 1, "only tile (1,1) changed");

        assert!(server
            .send_remotefx_progressive_frame(sid, 0, out3.data, 33)
            .is_some());
        pump_server_to_client(&mut server, &mut client);

        {
            let c = canvas.lock().unwrap();
            assert_eq!(c.frames_completed, 2);
            let red_px = c.pixel_rgba(16, 16);
            assert!(red_px[0] > 235 && red_px[2] < 20, "got {red_px:?}");
            let green_px = c.pixel_rgba(74, 67);
            assert!(
                green_px[1] > 220 && green_px[0] < 35 && green_px[2] < 35,
                "expected green RGBA, got {green_px:?}"
            );
        }
    }

    #[test]
    fn parallel_full_frame_encodes_and_merges_into_single_rect() {
        let (width, height) = (2032u16, 1020u16);
        let bgra = vec![0x80u8; usize::from(width) * usize::from(height) * 4];
        let mut prog = ProgressiveState::new(width, height);
        let out = prog
            .encode_dirty(&bgra, usize::from(width) * 4, width, height, false)
            .unwrap()
            .unwrap();
        assert!(out.is_full_frame);
        assert_eq!(out.tile_count, 32 * 16);

        let blocks = ironrdp_pdu::codecs::rfx::progressive::decode_progressive_stream(&out.data)
            .expect("valid progressive stream");
        let region = blocks
            .iter()
            .find_map(|b| match b {
                ProgressiveBlock::Region(r) => Some(r),
                _ => None,
            })
            .expect("has region");
        assert_eq!(
            region.rects,
            vec![RfxRectangle {
                x: 0,
                y: 0,
                width,
                height,
            }],
            "full frame must coalesce all 512 tiles into 1 clipping rectangle"
        );
    }

    #[test]
    fn mailbox_coalesces_intermediate_frames_damage_and_latches_force_full() {
        let (tx, rx) = progressive_mailbox();
        let f1 = vec![10u8; 64 * 64 * 4];
        let f2 = vec![20u8; 64 * 64 * 4];
        let f3 = vec![30u8; 64 * 64 * 4];

        assert_eq!(tx.submit(&f1, 64 * 4, 64, 64, false).unwrap(), 1);
        let popped1 = rx.take_pending().unwrap();
        assert!(popped1.force_full, "first frame after creation is full");
        if let ProgressiveFrameSource::OwnedBgra { bgra, .. } = popped1.source {
            rx.recycle_buffer(bgra);
        }

        // Coalesce two dirty-rect updates without force_full -> union of both rects!
        let r1 = DamageRect {
            x: 0,
            y: 0,
            width: 16,
            height: 16,
        };
        let r2 = DamageRect {
            x: 32,
            y: 32,
            width: 16,
            height: 16,
        };
        assert_eq!(
            tx.submit_bgra_with_damage(&f2, 64 * 4, 64, 64, false, Some(vec![r1]))
                .unwrap(),
            2
        );
        assert_eq!(
            tx.submit_bgra_with_damage(&f3, 64 * 4, 64, 64, false, Some(vec![r2]))
                .unwrap(),
            3
        );
        let popped_union = rx.take_pending().unwrap();
        assert_eq!(popped_union.seq, 3);
        assert!(!popped_union.force_full);
        assert_eq!(popped_union.damage.as_option(), Some(&[r1, r2][..]));
        if let ProgressiveFrameSource::OwnedBgra { bgra, .. } = popped_union.source {
            assert_eq!(bgra[0], 30);
            rx.recycle_buffer(bgra);
        }

        // Now submit f2 with force_full=true, then overwrite with f3 (force_full=false).
        assert_eq!(tx.submit(&f2, 64 * 4, 64, 64, true).unwrap(), 4);
        assert_eq!(tx.submit(&f3, 64 * 4, 64, 64, false).unwrap(), 5);

        let popped = rx.take_pending().unwrap();
        assert_eq!(popped.seq, 5);
        assert!(
            popped.force_full,
            "force_full must remain latched across coalesced overwrites"
        );
        if let ProgressiveFrameSource::OwnedBgra { bgra, .. } = popped.source {
            rx.recycle_buffer(bgra);
        }
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn bench_retina_full_and_partial_frame_encode() {
        let (width, height) = (2720u16, 2038u16);
        let stride = usize::from(width) * 4;
        let mut bgra = vec![0u8; stride * usize::from(height)];
        // Realistic macOS Retina desktop mix: gradients, window chrome, text-like stripes.
        for y in 0..usize::from(height) {
            for x in 0..usize::from(width) {
                let off = y * stride + x * 4;
                let text_band = if (200..1600).contains(&y) && (300..2400).contains(&x) {
                    if (y % 28 < 18) && ((x.wrapping_mul(13) ^ y.wrapping_mul(7)) & 7 == 0) {
                        20u8
                    } else {
                        245u8
                    }
                } else {
                    0u8
                };
                if text_band != 0 {
                    bgra[off] = text_band;
                    bgra[off + 1] = text_band;
                    bgra[off + 2] = text_band;
                } else {
                    bgra[off] = ((x * 255) / usize::from(width)) as u8;
                    bgra[off + 1] = ((y * 180) / usize::from(height)) as u8;
                    bgra[off + 2] = 90;
                }
                bgra[off + 3] = 255;
            }
        }

        let mut prog = ProgressiveState::new(width, height);
        // Warm up pool & buffers.
        let _ = prog
            .encode_dirty(&bgra, stride, width, height, true)
            .unwrap();

        let iters = 30u32;
        let t0 = std::time::Instant::now();
        let mut full_bytes = 0usize;
        for _ in 0..iters {
            let out = prog
                .encode_dirty(&bgra, stride, width, height, true)
                .unwrap()
                .unwrap();
            full_bytes = out.data.len();
        }
        let full_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

        // Partial typing/UI update: 128x64 rect (2 tiles) with OS damage rect vs full scan.
        let damage = [DamageRect {
            x: 512,
            y: 512,
            width: 128,
            height: 64,
        }];
        let t1 = std::time::Instant::now();
        for i in 0..200u32 {
            fill_rect_bgra(
                &mut bgra,
                width,
                520,
                520,
                40,
                24,
                [(i & 0xFF) as u8, 120, 200, 255],
            );
            let out = prog
                .encode_dirty_with_damage(&bgra, stride, width, height, false, Some(&damage))
                .unwrap()
                .unwrap();
            assert_eq!(out.tile_count, 1);
        }
        let partial_us = t1.elapsed().as_secs_f64() * 1_000_000.0 / 200.0;

        eprintln!(
            "BENCH 2720x2038 Retina: full_frame={full_ms:.2} ms ({:.0} fps, {} KiB), 1_tile_damage={partial_us:.1} µs",
            1000.0 / full_ms,
            full_bytes / 1024
        );
    }
}
