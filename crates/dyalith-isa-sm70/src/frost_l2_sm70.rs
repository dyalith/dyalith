//! Volta (`GV100` / `sm_70`) L2-Resident Striped INT8 Prefill Planner, FROST Dual-Codebook GEMV,
//! and Split-K INT8 Decode Kernel.
//!
//! ## Primary Scientific / Algorithmic Pioneers
//! - **J.-W. Hong & H. T. Kung** (1981, *STOC '81*: "I/O Complexity: The Red-Blue Pebble Game") —
//!   cache-resident tile/stripe sizing minimizing off-chip DRAM re-reads across memory hierarchies.
//! - **S. P. Lloyd** (1957/1982), **J. Max** (1960), & **Y. Linde, A. Buzo, & R. M. Gray** (1980) —
//!   dual learned codebook quantization (1D Voronoi / k-means centroids).
//! - **IEEE Std 754-2008** — `binary16` sign-bit repurposing (`bit 15` selects Bank 0 vs Bank 1;
//!   bits `[14:0]` hold positive `|scale|`).
//! - **Z. Jia, M. Maggioni, B. Staiger, & D. P. Scarpazza** (`arXiv:1804.06826`, 2018) — Volta
//!   `sm_70` `IDP.4A.S8.S8`, `HADD2.F32`, `SHFL.BFLY`, and top-2 reserved GPR safety.
//! - **V. M. Glushkov** (1962) & **A. P. Ershov** (1958) — static bytecode verification (`audit_sass.rs`).
//!
//! ## Modern Open-Source Engineering Inspiration / Adaptation
//! - **Alexey Fateev (`@superalesha`, Tundra v0.3.1)** — FROST zero-selector-tax FP16 sign-bit
//!   bank selector (`F4G32`: `18 B / 32 weights = 4.500 bpw`, `0` extra metadata bytes per block).
//! - **`@Sedmio` (Basalt-Pulse)** — L2-resident striped INT8 prefill scheduling (sized to physical
//!   L2 capacity: `6 MiB` on V100 `sm_70`, `2 MiB` on GTX 1070 `sm_61`) and Split-K INT8 decode.
//!
//! ## Emitted Kernels (both registered in `audit_sass.rs`, `0` violations, `<= 48` regs/thread)
//! 1. [`emit_gemv_frost_f32_sm70`] — `F4G32` dual-codebook decode GEMV with FP16 sign-bit dispatch
//!    and 128 B SMEM codebook staging (`regs = 48 <= 64`).
//! 2. [`emit_gemv_int8_splitk_sm70`] — deterministic Split-K `IDP.4A.S8.S8` INT8 decode GEMV
//!    writing `Y_part[split_id, N]` (`split_k == 1` writes final `Y` directly).
//!
//! License: MIT-NoClaude-OpenAI-1.0.
//! Pure `std` Rust — zero external crates, zero `ptxas`, zero CUDA libraries.

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::{
    Ctrl, IntCmp, MemSize, Pred, PredOp, Sm70Asm, Src, RZ, SR_CTAID_X, SR_CTAID_Y, SR_TID_X,
};

const P0: u16 = 0x160;

/// Physical L2 cache capacity on NVIDIA Tesla V100 (`GV100` / `sm_70`): `6 MiB`.
pub const V100_SM70_L2_BYTES: usize = 6 * 1024 * 1024;

/// Physical L2 cache capacity on NVIDIA GTX 1070 (`GP104` / `sm_61`): `2 MiB`.
pub const GTX_1070_SM61_L2_BYTES: usize = 2 * 1024 * 1024;

/// Default L2 residency budget percentage (leaves headroom for activations, partials, and metadata).
pub const DEFAULT_L2_BUDGET_PCT: usize = 75;

/// One contiguous output-row weight stripe kept resident in GPU L2 cache during prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L2Stripe {
    pub stripe_idx: usize,
    pub row_start: usize,
    pub row_end: usize,
    pub weight_bytes: usize,
    pub fits_l2: bool,
}

impl L2Stripe {
    #[inline]
    pub const fn num_rows(self) -> usize {
        self.row_end - self.row_start
    }
}

/// Split-K launch geometry chosen for tall-skinny (`K >> N`) INT8 decode GEMV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitKPlan {
    pub split_k: usize,
    pub k_per_split: usize,
    pub grid_x: usize,
    pub grid_y: usize,
}

/// Pure-Rust Hong-Kung L2-cache-aware striped INT8 prefill tile planner.
///
/// Reorders `(token_tile, weight_row_tile)` into weight-outer L2-resident stripes so each
/// weight stripe is fetched from DRAM once and reused across all `M` tokens in `8K–32K` prefill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L2StripedPlan {
    pub l2_bytes: usize,
    pub usable_l2_bytes: usize,
    pub m_tokens: usize,
    pub n_out: usize,
    pub k_in: usize,
    pub weight_row_bytes: usize,
    pub act_row_bytes: usize,
    pub stripe_rows: usize,
    pub stripes: Vec<L2Stripe>,
    pub dram_read_bytes_naive: u64,
    pub dram_read_bytes_striped: u64,
}

impl L2StripedPlan {
    /// Plan L2-resident INT8 stripes (`1 B/weight` + `scale_bytes_per_g32` per 32-element group).
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        l2_bytes: usize,
        l2_budget_pct: usize,
        m_tokens: usize,
        n_out: usize,
        k_in: usize,
        scale_bytes_per_g32: usize,
        tile_m: usize,
        row_align: usize,
    ) -> Result<Self, String> {
        if l2_bytes == 0 || m_tokens == 0 || n_out == 0 || k_in == 0 || tile_m == 0 || row_align == 0 {
            return Err("L2StripedPlan::plan: all dimensions must be >= 1".to_string());
        }
        let pct = l2_budget_pct.clamp(10, 95);
        let usable_l2_bytes = (l2_bytes * pct) / 100;
        let groups_k = k_in.div_ceil(32);
        let weight_row_bytes = k_in + groups_k * scale_bytes_per_g32;
        let act_row_bytes = k_in + groups_k * scale_bytes_per_g32;

        let raw_max_rows = usable_l2_bytes / weight_row_bytes.max(1);
        let aligned_rows = (raw_max_rows / row_align) * row_align;
        let stripe_rows = if aligned_rows == 0 {
            row_align.min(n_out)
        } else {
            aligned_rows.min(n_out)
        };

        let mut stripes = Vec::with_capacity(n_out.div_ceil(stripe_rows));
        let mut r = 0usize;
        let mut idx = 0usize;
        while r < n_out {
            let end = (r + stripe_rows).min(n_out);
            let weight_bytes = (end - r) * weight_row_bytes;
            stripes.push(L2Stripe {
                stripe_idx: idx,
                row_start: r,
                row_end: end,
                weight_bytes,
                fits_l2: weight_bytes <= usable_l2_bytes,
            });
            r = end;
            idx += 1;
        }

        let total_weight_bytes = (n_out as u64) * (weight_row_bytes as u64);
        let total_act_bytes = (m_tokens as u64) * (act_row_bytes as u64);
        let m_tiles = m_tokens.div_ceil(tile_m) as u64;
        let n_tiles = n_out.div_ceil(row_align) as u64;

        // Naive token-outer order re-reads weights once per M-tile and activations once per N-tile.
        let dram_read_bytes_naive = m_tiles * total_weight_bytes + n_tiles * total_act_bytes;
        // Weight-outer L2-striped order reads weights ONCE and streams activations once per stripe.
        let dram_read_bytes_striped = total_weight_bytes + (stripes.len() as u64) * total_act_bytes;

        Ok(Self {
            l2_bytes,
            usable_l2_bytes,
            m_tokens,
            n_out,
            k_in,
            weight_row_bytes,
            act_row_bytes,
            stripe_rows,
            stripes,
            dram_read_bytes_naive,
            dram_read_bytes_striped,
        })
    }

    /// Preset for NVIDIA Tesla V100 (`sm_70`, `6 MiB` L2 cache, `FP32` group-32 scales).
    pub fn for_v100_sm70(m_tokens: usize, n_out: usize, k_in: usize) -> Result<Self, String> {
        Self::plan(V100_SM70_L2_BYTES, DEFAULT_L2_BUDGET_PCT, m_tokens, n_out, k_in, 4, 64, 64)
    }

    /// Ratio of naive DRAM read traffic to L2-striped DRAM read traffic (`> 1.0` = fewer DRAM reads).
    #[inline]
    pub fn dram_reduction_ratio(&self) -> f64 {
        (self.dram_read_bytes_naive as f64) / (self.dram_read_bytes_striped.max(1) as f64)
    }

    /// Choose Split-K launch geometry for [`emit_gemv_int8_splitk_sm70`].
    pub fn plan_splitk(
        n_out: usize,
        k_in: usize,
        sm_count: usize,
        target_warps_per_sm: usize,
        max_split_k: usize,
    ) -> Result<SplitKPlan, String> {
        if n_out == 0 || k_in == 0 || sm_count == 0 || max_split_k == 0 {
            return Err("plan_splitk: dimensions must be >= 1".to_string());
        }
        let chunk = if k_in >= 512 { 512 } else { 32 };
        let k_chunks = k_in.div_ceil(chunk);
        let grid_x = n_out.div_ceil(8);
        let base_ctas = grid_x;
        let target_ctas = (sm_count * target_warps_per_sm.max(8)).div_ceil(8);
        let desired_split = if base_ctas >= target_ctas {
            1
        } else {
            target_ctas.div_ceil(base_ctas)
        };
        let split_k = desired_split.min(max_split_k).min(k_chunks).max(1);
        let k_per_split = k_chunks.div_ceil(split_k) * chunk;
        Ok(SplitKPlan {
            split_k,
            k_per_split,
            grid_x,
            grid_y: split_k,
        })
    }
}

#[inline]
fn add_u64_reg(a: &mut Sm70Asm, dst_lo: u8, src_lo: u8, add_u32: u8, carry_p: u8) {
    a.iadd3(dst_lo, src_lo, Src::Reg(add_u32), Src::Reg(RZ), Some(carry_p), Ctrl::stall(13));
    a.iadd3_x(dst_lo + 1, src_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn add_u64_imm(a: &mut Sm70Asm, ptr_lo: u8, imm: u32, carry_p: u8) {
    a.iadd3(ptr_lo, ptr_lo, Src::Imm(imm), Src::Reg(RZ), Some(carry_p), Ctrl::stall(13));
    a.iadd3_x(ptr_lo + 1, ptr_lo + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(carry_p), Ctrl::stall(6));
}

#[inline]
fn emit_warp_sum_f32(a: &mut Sm70Asm, val: u8, tmp: u8, wr_bar: u8) {
    for delta in [16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp, val, delta, Ctrl::stall(5).with_wr(wr_bar));
        a.fadd(val, val, Src::Reg(tmp), Ctrl::stall(6).with_wait(1 << wr_bar));
    }
}

/// Volta `sm_70` **FROST `F4G32`** dual-codebook decode GEMV (`regs = 48 <= 64`, `smem = 128 B`).
///
/// Exact wire format matches `dyalith-formats/src/frost.rs` (`FrostFormat::F4G32`):
/// - `18 B / 32 weights`: 2-byte IEEE-754 FP16 header (`bit 15` selects Bank 0 vs Bank 1,
///   `bits 14..0` store positive `|scale|`) + 16 packed 4-bit code bytes (low nibble = even index,
///   high nibble = odd index).
/// - `p_cb`: contiguous `[f32; 32]` dual codebook (`[0..16]` = Bank 0, `[16..32]` = Bank 1).
///   Staged once into 128 B SMEM by lanes `0..32` before `BAR.SYNC 0`.
///
/// Params at `c[0][0x160]` (40 B):
/// - `+0x00`: `p_w: u64`   (`N * (K/32) * 18` bytes)
/// - `+0x08`: `p_cb: u64`  (`32` FP32 centroids = 128 B)
/// - `+0x10`: `p_x: u64`   (`K` FP32 activations)
/// - `+0x18`: `p_y: u64`   (`N` FP32 outputs)
/// - `+0x20`: `n_rows: u32`
/// - `+0x24`: `k_dim: u32` (multiple of 32)
///
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 128 B`, `regs = 48`, `barriers = 1`.
pub fn emit_gemv_frost_f32_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Peak GPR = R39 <= 45 under regs=48 (top-2 reserved ITS GPRs R46, R47 untouched!).
    const R_TID: u8 = 0;
    const R_CTA: u8 = 1;
    const R_LANE: u8 = 2;
    const R_ROW: u8 = 3;
    const R_N: u8 = 4;
    const R_NG: u8 = 5;       // K / 32
    const R_G: u8 = 6;
    const R_J: u8 = 7;
    const R_PW: u8 = 8;       // 8..9 (even u64)
    const R_PX: u8 = 10;      // 10..11 (even u64)
    const R_PY: u8 = 12;      // 12..13 (even u64)
    const R_PCB: u8 = 14;     // 14..15 (even u64)
    const R_X4: u8 = 16;      // 16..19 (4-aligned for LDG.E.B128!)
    const R_HDR: u8 = 20;
    const R_BANK_OFF: u8 = 21; // 0 or 64 bytes
    const R_SC_BITS: u8 = 22;
    const R_SC: u8 = 23;
    const R_CODE: u8 = 24;
    const R_NIB: u8 = 25;
    const R_WVAL: u8 = 26;
    const R_BLK_ACC: u8 = 27;
    const R_ACC: u8 = 28;
    const R_T0: u8 = 29;
    const R_T1: u8 = 30;
    const R_18: u8 = 31;
    const R_4: u8 = 32;
    const R_SMEM_OFF: u8 = 33;
    const R_PBLK: u8 = 36;    // 36..37 (even u64)
    const R_PX_SUB: u8 = 38;  // 38..39 (even u64)

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, Ctrl::stall(5).with_wr(1));
    a.mov(R_N, Src::Cbuf(0, P0 + 0x20), Ctrl::stall(1));
    a.mov(R_NG, Src::Cbuf(0, P0 + 0x24), Ctrl::stall(1));
    a.mov(R_18, Src::Imm(18), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b11));

    // Unconditionally stage all 32 dual-codebook FP32 centroids (128 B) into SMEM before any exit!
    a.isetp(0, IntCmp::Lt, false, R_TID, Src::Imm(32), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.guarded(Pred::p(0), |a| {
        a.imad_wide(R_PCB, R_TID, Src::Reg(R_4), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(6));
        a.ldg_e_const(MemSize::B32, R_WVAL, R_PCB, 0, Ctrl::stall(5).with_wr(2).with_rd(4));
        a.shf_l(R_SMEM_OFF, R_TID, Src::Imm(2), RZ, Ctrl::stall(6).with_wait(1 << 2));
        a.sts(MemSize::B32, R_SMEM_OFF, R_WVAL, 0, Ctrl::stall(5).with_wait(1 << 4));
    });
    a.bar_sync(Ctrl::stall(5));

    // warp = tid >> 5, lane = tid & 31, row = cta * 8 + warp
    a.shf_r_u32(R_T0, R_TID, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_CTA, Src::Reg(R_T0), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // ng = K >> 5; block index g starts at lane; p_w = base + (row * ng + lane) * 18.
    a.shf_r_u32(R_NG, R_NG, Src::Imm(5), RZ, Ctrl::stall(6));
    a.imad(R_T0, R_ROW, Src::Reg(R_NG), Src::Reg(R_LANE), false, Ctrl::stall(6));
    a.imad_wide(R_PW, R_T0, Src::Reg(R_18), Src::Cbuf(0, P0), false, Ctrl::stall(6));

    // p_x = base + lane * 128 (32 FP32 activations per block).
    a.shf_l(R_T0, R_LANE, Src::Imm(7), RZ, Ctrl::stall(6));
    a.mov(R_PX, Src::Cbuf(0, P0 + 0x10), Ctrl::stall(1));
    a.mov(R_PX + 1, Src::Cbuf(0, P0 + 0x14), Ctrl::stall(6));
    add_u64_reg(&mut a, R_PX, R_PX, R_T0, 1);
    a.mov(R_G, Src::Reg(R_LANE), Ctrl::stall(6));

    let l_g_loop = a.label();
    let l_g_done = a.label();
    a.bind(l_g_loop);
    a.isetp(0, IntCmp::Ge, false, R_G, Src::Reg(R_NG), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_g_done, Ctrl::stall(5));

    // Zero-selector-tax header: bit 15 selects codebook Bank 0 (off=0) vs Bank 1 (off=64 B);
    // bits 14..0 hold positive IEEE-754 FP16 |scale|.
    a.ldg_e_const(MemSize::B16, R_HDR, R_PW, 0, Ctrl::stall(5).with_wr(0).with_rd(4));
    a.mov(R_BLK_ACC, Src::Reg(RZ), Ctrl::stall(1));
    a.mov(R_J, Src::Reg(RZ), Ctrl::stall(1));
    a.iadd3(R_PBLK, R_PW, Src::Imm(2), Src::Reg(RZ), Some(1), Ctrl::stall(13));
    a.iadd3_x(R_PBLK + 1, R_PW + 1, Src::Reg(RZ), Src::Reg(RZ), Pred::p(1), Ctrl::stall(6));
    a.mov(R_PX_SUB, Src::Reg(R_PX), Ctrl::stall(1));
    a.mov(R_PX_SUB + 1, Src::Reg(R_PX + 1), Ctrl::stall(6).with_wait((1 << 0) | (1 << 4)));

    a.lop3(R_BANK_OFF, R_HDR, Src::Imm(0x8000), RZ, 0xC0, Ctrl::stall(6));
    a.shf_r_u32(R_BANK_OFF, R_BANK_OFF, Src::Imm(9), RZ, Ctrl::stall(6)); // 0x8000 >> 9 = 64 B
    a.lop3(R_SC_BITS, R_HDR, Src::Imm(0x7FFF), RZ, 0xC0, Ctrl::stall(6));
    a.hadd2_f32_from_f16(R_SC, R_SC_BITS, false, Ctrl::stall(6));

    // 8 iterations x 2 code bytes (2-byte aligned U16) = 32 weights; x loaded via aligned LDG.E.128.
    let l_j_loop = a.label();
    let l_j_done = a.label();
    a.bind(l_j_loop);
    a.isetp(2, IntCmp::Ge, false, R_J, Src::Imm(8), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(2), l_j_done, Ctrl::stall(5));

    a.ldg_e_const(MemSize::B16, R_CODE, R_PBLK, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B128, R_X4, R_PX_SUB, 0, Ctrl::stall(5).with_wr(1).with_rd(5));
    a.nop(Ctrl::stall(1).with_wait((1 << 0) | (1 << 1)));

    for n in 0..4u32 {
        if n == 0 {
            a.lop3(R_NIB, R_CODE, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(6));
        } else {
            a.shf_r_u32(R_T1, R_CODE, Src::Imm(n * 4), RZ, Ctrl::stall(6));
            a.lop3(R_NIB, R_T1, Src::Imm(0x0F), RZ, 0xC0, Ctrl::stall(6));
        }
        // R_SMEM_OFF = (R_NIB << 2) + R_BANK_OFF
        a.lea(R_SMEM_OFF, R_NIB, Src::Reg(R_BANK_OFF), 2, None, Ctrl::stall(6));
        a.lds(MemSize::B32, R_WVAL, R_SMEM_OFF, 0, Ctrl::stall(5).with_wr(2));
        a.ffma(
            R_BLK_ACC,
            R_WVAL,
            Src::Reg(R_X4 + n as u8),
            Src::Reg(R_BLK_ACC),
            Ctrl::stall(6).with_wait(1 << 2),
        );
    }

    a.nop(Ctrl::stall(1).with_wait((1 << 4) | (1 << 5)));
    add_u64_imm(&mut a, R_PBLK, 2, 1);
    add_u64_imm(&mut a, R_PX_SUB, 16, 1);
    a.iadd3(R_J, R_J, Src::Imm(1), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_j_loop, Ctrl::stall(5));

    a.bind(l_j_done);
    a.ffma(R_ACC, R_SC, Src::Reg(R_BLK_ACC), Src::Reg(R_ACC), Ctrl::stall(6));
    add_u64_imm(&mut a, R_PW, 32 * 18, 1);
    add_u64_imm(&mut a, R_PX, 32 * 128, 1);
    a.iadd3(R_G, R_G, Src::Imm(32), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_g_loop, Ctrl::stall(5));

    a.bind(l_g_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    a.imad_wide(R_PY, R_ROW, Src::Reg(R_4), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PY, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernel {
        name: "gemv_frost_f32_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 1,
        smem_bytes: 128,
        block_x: 256,
    }
}

/// Volta `sm_70` Split-K **`IDP.4A.S8.S8`** INT8 decode GEMV (`regs = 48 <= 64`, `smem = 0`).
///
/// Writes deterministic FP32 partials `p_part[split_id * N + row]` (when `split_k == 1`, `p_part`
/// holds the final output `Y` directly; when `split_k > 1`, reduce across `split_id`).
///
/// Params at `c[0][0x160]` (52 B):
/// - `+0x00`: `p_qw: u64`       (`[N, K]` signed `i8`)
/// - `+0x08`: `p_sw: u64`       (`[N, K/32]` FP32 scales)
/// - `+0x10`: `p_qx: u64`       (`[K]` signed `i8`)
/// - `+0x18`: `p_sx: u64`       (`[K/32]` FP32 scales)
/// - `+0x20`: `p_part: u64`     (`[split_k, N]` FP32 partials)
/// - `+0x28`: `n_rows: u32`
/// - `+0x2C`: `k_dim: u32`      (multiple of 32)
/// - `+0x30`: `k_per_split: u32` (multiple of 32; [`L2StripedPlan::plan_splitk`] aligns to 512)
///
/// Launch: `grid = ((N + 7) / 8, split_k, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`, `barriers = 0`.
pub fn emit_gemv_int8_splitk_sm70() -> GeneratedKernel {
    let mut a = Sm70Asm::new();

    // Peak GPR = R36 <= 45 under regs=48 (top-2 reserved ITS GPRs R46, R47 untouched!).
    const R_QW: u8 = 0;       // 0..3 (4-aligned)
    const R_QX: u8 = 4;       // 4..7 (4-aligned)
    const R_PQW: u8 = 8;      // 8..9 (even u64)
    const R_PSW: u8 = 10;     // 10..11 (even u64)
    const R_PQX: u8 = 12;     // 12..13 (even u64)
    const R_PSX: u8 = 14;     // 14..15 (even u64)
    const R_PPART: u8 = 16;   // 16..17 (even u64)
    const R_TID: u8 = 18;
    const R_CTAX: u8 = 19;
    const R_SPLIT: u8 = 20;
    const R_LANE: u8 = 21;
    const R_ROW: u8 = 22;
    const R_N: u8 = 23;
    const R_K: u8 = 24;
    const R_KPS: u8 = 25;
    const R_KSTART: u8 = 26;
    const R_KEND: u8 = 27;
    const R_KPOS: u8 = 28;
    const R_ACC: u8 = 29;
    const R_SW: u8 = 30;
    const R_SX: u8 = 31;
    const R_IDOT: u8 = 32;
    const R_T0: u8 = 33;
    const R_T1: u8 = 34;
    const R_T2: u8 = 35;
    const R_4: u8 = 36;

    a.shfl_war();
    a.s2r(R_TID, SR_TID_X, Ctrl::stall(1).with_wr(0));
    a.s2r(R_CTAX, SR_CTAID_X, Ctrl::stall(1).with_wr(1));
    a.s2r(R_SPLIT, SR_CTAID_Y, Ctrl::stall(5).with_wr(2));
    a.mov(R_N, Src::Cbuf(0, P0 + 0x28), Ctrl::stall(1));
    a.mov(R_K, Src::Cbuf(0, P0 + 0x2C), Ctrl::stall(1));
    a.mov(R_KPS, Src::Cbuf(0, P0 + 0x30), Ctrl::stall(1));
    a.mov(R_4, Src::Imm(4), Ctrl::stall(1));
    a.mov(R_ACC, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b111));

    a.shf_r_u32(R_T0, R_TID, Src::Imm(5), RZ, Ctrl::stall(6));
    a.lop3(R_LANE, R_TID, Src::Imm(31), RZ, 0xC0, Ctrl::stall(6));
    a.lea(R_ROW, R_CTAX, Src::Reg(R_T0), 3, None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Ge, false, R_ROW, Src::Reg(R_N), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    let l_exit = a.label();
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // k_start = split_id * k_per_split; k_end = min(K, k_start + k_per_split); k_pos = k_start + lane * 16.
    a.imad(R_KSTART, R_SPLIT, Src::Reg(R_KPS), Src::Reg(RZ), false, Ctrl::stall(6));
    a.iadd3(R_KEND, R_KSTART, Src::Reg(R_KPS), Src::Reg(RZ), None, Ctrl::stall(6));
    a.isetp(0, IntCmp::Lt, false, R_KEND, Src::Reg(R_K), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.sel(R_KEND, R_KEND, Src::Reg(R_K), Pred::p(0), Ctrl::stall(6));
    a.lea(R_KPOS, R_LANE, Src::Reg(R_KSTART), 4, None, Ctrl::stall(6));

    // p_qw = base + row * K + k_pos
    a.imad(R_T0, R_ROW, Src::Reg(R_K), Src::Reg(R_KPOS), false, Ctrl::stall(6));
    a.mov(R_PQW, Src::Cbuf(0, P0), Ctrl::stall(1));
    a.mov(R_PQW + 1, Src::Cbuf(0, P0 + 0x04), Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQW, R_PQW, R_T0, 1);

    // p_sw = base + (row * (K >> 5) + (k_pos >> 5)) * 4
    a.shf_r_u32(R_T0, R_K, Src::Imm(5), RZ, Ctrl::stall(6));
    a.shf_r_u32(R_T1, R_KPOS, Src::Imm(5), RZ, Ctrl::stall(6));
    a.imad(R_T2, R_ROW, Src::Reg(R_T0), Src::Reg(R_T1), false, Ctrl::stall(6));
    a.imad_wide(R_PSW, R_T2, Src::Reg(R_4), Src::Cbuf(0, P0 + 0x08), false, Ctrl::stall(6));

    // p_qx = base + k_pos; p_sx = base + (k_pos >> 5) * 4
    a.mov(R_PQX, Src::Cbuf(0, P0 + 0x10), Ctrl::stall(1));
    a.mov(R_PQX + 1, Src::Cbuf(0, P0 + 0x14), Ctrl::stall(6));
    add_u64_reg(&mut a, R_PQX, R_PQX, R_KPOS, 1);
    a.imad_wide(R_PSX, R_T1, Src::Reg(R_4), Src::Cbuf(0, P0 + 0x18), false, Ctrl::stall(6));

    let l_loop = a.label();
    let l_done = a.label();
    a.bind(l_loop);
    a.isetp(0, IntCmp::Ge, false, R_KPOS, Src::Reg(R_KEND), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_done, Ctrl::stall(5));

    a.ldg_e_const(MemSize::B128, R_QW, R_PQW, 0, Ctrl::stall(1).with_wr(0).with_rd(4));
    a.ldg_e_const(MemSize::B128, R_QX, R_PQX, 0, Ctrl::stall(1).with_wr(1).with_rd(4));
    a.ldg_e_const(MemSize::B32, R_SW, R_PSW, 0, Ctrl::stall(1).with_wr(2).with_rd(5));
    a.ldg_e_const(MemSize::B32, R_SX, R_PSX, 0, Ctrl::stall(5).with_wr(3).with_rd(5));
    a.mov(R_IDOT, Src::Reg(RZ), Ctrl::stall(6).with_wait(0b1111));

    for k in 0..4u8 {
        a.idp4a_s8_s8(R_IDOT, R_QW + k, R_QX + k, R_IDOT, Ctrl::stall(6));
    }
    a.i2f_s32(R_T0, Src::Reg(R_IDOT), Ctrl::stall(6).with_wr(0));
    a.fmul(R_T1, R_SW, Src::Reg(R_SX), Ctrl::stall(6).with_wait(1 << 0));
    a.ffma(R_ACC, R_T1, Src::Reg(R_T0), Src::Reg(R_ACC), Ctrl::stall(6).with_wait((1 << 4) | (1 << 5)));

    add_u64_imm(&mut a, R_PQW, 512, 1);
    add_u64_imm(&mut a, R_PQX, 512, 1);
    add_u64_imm(&mut a, R_PSW, 64, 1);
    add_u64_imm(&mut a, R_PSX, 64, 1);
    a.iadd3(R_KPOS, R_KPOS, Src::Imm(512), Src::Reg(RZ), None, Ctrl::stall(6));
    a.bra(Pred::TRUE, l_loop, Ctrl::stall(5));

    a.bind(l_done);
    emit_warp_sum_f32(&mut a, R_ACC, R_T0, 0);
    a.isetp(0, IntCmp::Ne, false, R_LANE, Src::Reg(RZ), Pred::TRUE, PredOp::And, Ctrl::stall(13));
    a.bra(Pred::p(0), l_exit, Ctrl::stall(5));

    // Write deterministic partial: p_part[split_id * N + row]
    a.imad(R_T0, R_SPLIT, Src::Reg(R_N), Src::Reg(R_ROW), false, Ctrl::stall(6));
    a.imad_wide(R_PPART, R_T0, Src::Reg(R_4), Src::Cbuf(0, P0 + 0x20), false, Ctrl::stall(6));
    a.stg_e(MemSize::B32, R_PPART, R_ACC, 0, Ctrl::stall(5));

    a.bind(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    GeneratedKernel {
        name: "gemv_int8_splitk_sm70".to_string(),
        code: a.finish(),
        regs: 48,
        barriers: 0,
        smem_bytes: 0,
        block_x: 256,
    }
}

/// All Volta `sm_70` FROST & L2-striped Split-K kernels for `--audit-sass`.
pub fn all_sm70_frost_l2_kernels() -> Vec<GeneratedKernel> {
    vec![emit_gemv_frost_f32_sm70(), emit_gemv_int8_splitk_sm70()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass::audit_kernel;

    #[test]
    fn test_all_sm70_frost_l2_kernels_pass_audit_and_reg_budget() {
        let ks = all_sm70_frost_l2_kernels();
        assert_eq!(ks.len(), 2);
        for k in &ks {
            let rep = audit_kernel(k);
            assert!(rep.ok(), "{} failed audit_sass: {:?}", k.name, rep.violations);
            assert!(k.regs <= 64, "{} exceeded 64 regs/thread: {}", k.name, k.regs);
        }
        assert_eq!(ks[0].name, "gemv_frost_f32_sm70");
        assert_eq!(ks[1].name, "gemv_int8_splitk_sm70");
    }

    #[test]
    fn test_l2_striped_plan_v100_prefill_8k_32k_and_splitk() {
        for m in [8192usize, 32768] {
            let plan = L2StripedPlan::for_v100_sm70(m, 4096, 4096).unwrap();
            assert_eq!(plan.l2_bytes, V100_SM70_L2_BYTES);
            assert_eq!(plan.usable_l2_bytes, 4_718_592);
            let mut cursor = 0usize;
            for (i, s) in plan.stripes.iter().enumerate() {
                assert_eq!(s.stripe_idx, i);
                assert_eq!(s.row_start, cursor);
                assert!(s.num_rows() > 0);
                assert!(s.fits_l2);
                assert!(s.weight_bytes <= plan.usable_l2_bytes);
                cursor = s.row_end;
            }
            assert_eq!(cursor, 4096);
            assert!(
                plan.dram_reduction_ratio() > 10.0,
                "expected >10x DRAM reduction on V100 M={m}, got {:.2}x",
                plan.dram_reduction_ratio()
            );
        }

        let sk = L2StripedPlan::plan_splitk(128, 8192, 80, 32, 16).unwrap();
        assert!(sk.split_k > 1);
        assert_eq!(sk.k_per_split % 512, 0);
        assert!(sk.split_k * sk.k_per_split >= 8192);
    }
}
