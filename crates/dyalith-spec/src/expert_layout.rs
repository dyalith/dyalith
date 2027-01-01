//! Shared MoE expert memory-layout constants and `Expert2BitLayout` descriptor for Dyalith.

use dyalith_core::abi_consts::mxfp4_s2bit_row_stride;

// Expert Memory Layout Constants (`DeepSeek-V4.1-Flash-1214` MXFP4)
// ============================================================================

pub const EXP_W1_BYTES: usize = 2304 * (5120 / 2); // 5,898,240 B
pub const EXP_S1_BYTES: usize = 2304 * (5120 / 32); //   368,640 B
pub const EXP_W2_BYTES: usize = 5120 * (2304 / 2); // 5,898,240 B
pub const EXP_S2_BYTES: usize = 5120 * (2304 / 32); //   368,640 B
pub const EXP_TOTAL_BYTES: usize =
    EXP_W1_BYTES * 2 + EXP_S1_BYTES * 2 + EXP_W2_BYTES + EXP_S2_BYTES; // 18,800,640 B (~17.93 MiB)
/// 4 KiB-aligned contiguous packed stride per MXFP4 expert inside `NumaExpertStore`.
pub const EXP_PACKED_STRIDE: usize = (EXP_TOTAL_BYTES + 4095) & !4095; // 18,804,736 B

/// `Maya-S` `IQ2_XXS` expert tensor sizes (`2304×5120 / 256 × 66 B = 3,041,280 B` each, `8.70 MiB/expert`).
pub const EXP_IQ2_W_BYTES: usize = (2304 * 5120 / 256) * 66; // 3,041,280 B (w1, w3, AND w2!)
pub const EXP_IQ2_TOTAL_BYTES: usize = EXP_IQ2_W_BYTES * 3;  // 9,123,840 B (~8.70 MiB)
pub const EXP_IQ2_STRIDE: usize = (EXP_IQ2_TOTAL_BYTES + 4095) & !4095; // 9,125,888 B

/// Dedicated ring of prefill streaming slots (`28 × 18.8 MB = 526 MB`) so warm Phase B streams
/// 100% of GPU cold experts over `COPY2` DMA CONCURRENTLY while `moe_res` executes on Volta HBM2!
/// During decode, the first `STAGING_RING_SLOTS (8)` of these ALREADY-ALLOCATED non-SLRU slots serve as the
/// PR #24 **Preemptible Staging Ring** (`0 B` extra VRAM, `0` SLRU evictions, invariant (I1) by construction!).
pub const STREAM_POOL_SLOTS: usize = 28;

pub const EXP_Q2_W1_BYTES: usize = 2304 * (5120 / 4);      // 2,949,120 B (2.8125 MiB)
pub const EXP_Q2_S1_BYTES: usize = 2304 * (5120 / 32) * 2; //   737,280 B (0.703125 MiB, FP16/32w)
pub const EXP_Q2_W2_BYTES: usize = 5120 * (2304 / 4);      // 2,949,120 B (2.8125 MiB)
pub const EXP_Q2_S2_BYTES: usize = 5120 * (2304 / 32) * 2; //   737,280 B (0.703125 MiB, FP16/32w)
pub const EXP_Q2_TOTAL_BYTES: usize =
    EXP_Q2_W1_BYTES * 2 + EXP_Q2_S1_BYTES * 2 + EXP_Q2_W2_BYTES + EXP_Q2_S2_BYTES; // 11,059,200 B (10.547 MiB)

/// Parameterized by `inter_loc` (`576` for `TP=4`, `1152` for `TP=2`, `2304` for `EP=4` / `TP=1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expert2BitLayout {
    pub hidden: usize,
    pub inter_loc: usize,
    pub col_start: usize,
    pub w1_bytes: usize,
    pub s1_row_stride: usize,
    pub s1_bytes: usize,
    pub w2_bytes: usize,
    pub s2_row_stride: usize,
    pub s2_bytes: usize,
    pub ro1_bytes: usize,
    pub ro2_bytes: usize,
    pub off_w1: usize,
    pub off_s1: usize,
    pub off_w3: usize,
    pub off_s3: usize,
    pub off_w2: usize,
    pub off_s2: usize,
    pub off_ro1: usize,
    pub off_ro3: usize,
    pub off_ro2: usize,
    pub ro_slot_bytes: usize,
    pub off_meta64: usize,
    pub slot_total_bytes: usize,
    pub slot_stride: usize,
}

impl Expert2BitLayout {
    pub const fn new(hidden: usize, inter_loc: usize, col_start: usize) -> Self {
        let w1_bytes = inter_loc * (hidden / 2);
        let s1_row_stride = mxfp4_s2bit_row_stride(hidden);
        let s1_bytes = inter_loc * s1_row_stride;
        let w2_bytes = hidden * (inter_loc / 2);
        let s2_row_stride = mxfp4_s2bit_row_stride(inter_loc);
        let s2_bytes = hidden * s2_row_stride;
        let ro1_bytes = (inter_loc + 1) * 4;
        let ro2_bytes = (hidden + 1) * 4;

        let off_w1 = 0;
        let off_s1 = off_w1 + w1_bytes;
        let off_w3 = off_s1 + s1_bytes;
        let off_s3 = off_w3 + w1_bytes;
        let off_w2 = off_s3 + s1_bytes;
        let off_s2 = off_w2 + w2_bytes;
        let off_ro1 = (off_s2 + s2_bytes + 63) & !63;
        let off_ro3 = (off_ro1 + ro1_bytes + 63) & !63;
        let off_ro2 = (off_ro3 + ro1_bytes + 63) & !63;
        let ro_slot_bytes = (off_ro2 + ro2_bytes - off_ro1 + 63) & !63;
        let off_meta64 = off_ro1 + ro_slot_bytes;
        let slot_total_bytes = off_meta64 + 64;
        let slot_stride = (slot_total_bytes + 4095) & !4095;
        Self {
            hidden,
            inter_loc,
            col_start,
            w1_bytes,
            s1_row_stride,
            s1_bytes,
            w2_bytes,
            s2_row_stride,
            s2_bytes,
            ro1_bytes,
            ro2_bytes,
            off_w1,
            off_s1,
            off_w3,
            off_s3,
            off_w2,
            off_s2,
            off_ro1,
            off_ro3,
            off_ro2,
            ro_slot_bytes,
            off_meta64,
            slot_total_bytes,
            slot_stride,
        }
    }

    /// Approximate per-slot VRAM bytes (dense weights + 2-bit scales + row_rare_off + 64B meta).
    #[inline]
    pub const fn vram_slot_bytes(&self) -> usize {
        self.w1_bytes * 2 + self.s1_bytes * 2 + self.w2_bytes + self.s2_bytes + self.ro_slot_bytes + 64
    }

    /// Divisible Expert `div_k` column boundary for `ready_slices ∈ 1..=3` (strictly `128`-col aligned for 0-copy CPU tails!).
    #[inline]
    pub const fn div_k_for_slices(&self, ready_slices: u8) -> usize {
        match (self.inter_loc, ready_slices) {
            (576, 1) => 256,
            (576, 2) => 384,
            (1152, 1) => 384,
            (1152, 2) => 768,
            (2304, 1) => 768,
            (2304, 2) => 1536,
            (_, 0) => 0,
            (n, _) => n,
        }
    }


    /// PR #35 (`OBS-23`): Raw row-major `u8` E8M0 scale byte count for `W1`/`W3` (`inter_loc * (hidden / 32)`).
    #[inline]
    pub const fn raw_s1_u8_bytes(&self) -> usize {
        self.inter_loc * (self.hidden / 32)
    }

    /// PR #35 (`OBS-23`): Raw row-major `u8` E8M0 scale byte count for `W2` (`hidden * (inter_loc / 32)`).
    #[inline]
    pub const fn raw_s2_u8_bytes(&self) -> usize {
        self.hidden * (self.inter_loc / 32)
    }

    /// PR #35 (`OBS-23`): 256-byte-aligned VRAM scale slab stride per streaming slot `(s1_u8 + s3_u8 + s2_u8)`.
    /// On `TP=4` (`inter_loc = 576`), `276,480 B/slot` (`7.38 MiB` for all 28 `STREAM_POOL_SLOTS`!).
    #[inline]
    pub const fn raw_s_slot_stride(&self) -> usize {
        ((self.raw_s1_u8_bytes() * 2 + self.raw_s2_u8_bytes()) + 255) & !255
    }

    /// PR #35 (`OBS-23`): Contiguous staging offsets `(off_w1, off_s1, off_w3, off_s3, off_w2, off_s2)`
    /// for direct row-major raw-MXFP4 streaming (zero `W_hmma` CPU repack, zero GPU 6-kernel unpack!).
    #[inline]
    pub const fn raw_mxfp4_stg_offsets(&self) -> (usize, usize, usize, usize, usize, usize) {
        let s1_b = self.raw_s1_u8_bytes();
        let off_w1 = 0;
        let off_s1 = off_w1 + self.w1_bytes;
        let off_w3 = off_s1 + s1_b;
        let off_s3 = off_w3 + self.w1_bytes;
        let off_w2 = off_s3 + s1_b;
        let off_s2 = off_w2 + self.w2_bytes;
        (off_w1, off_s1, off_w3, off_s3, off_w2, off_s2)
    }
}

