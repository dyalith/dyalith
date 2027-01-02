//! Pascal `sm_61` (GTX 1070 8 GiB, Tesla P40 24 GiB, Mining P102/P104/P106) L2-Resident Striped
//! INT8 Prefill Planner, FROST Dual-Codebook GEMV, and Split-K `IDP.4A` Decode Kernel.
//!
//! **CRITICAL ISA BOUNDARY**:
//! - `gemv_int8_splitk_sm61` uses native `IDP.4A.S8.S8` and is registered **strictly only**
//!   in [`crate::kernels_sm6x::all_sm61_kernels`] — NEVER in `sm_50`, `sm_52`, or `sm_60`.
//! - `gemv_frost_f32_sm61` uses scalar FP16->FP32 (`F2F.F32.F16`), `FFMA`, and 128 B SMEM
//!   codebook lookups (`0` `HFMA2`/`HADD2`/`HMUL2` ops, `regs = 48 <= 64`).
//!
//! ## Primary Scientific / Algorithmic Pioneers
//! - **J.-W. Hong & H. T. Kung** (1981, *STOC '81*: "I/O Complexity: The Red-Blue Pebble Game") —
//!   L2-cache-resident tile/stripe sizing minimizing off-chip DRAM re-reads during prefill.
//! - **S. P. Lloyd** (1957/1982), **J. Max** (1960), & **Y. Linde, A. Buzo, & R. M. Gray** (1980) —
//!   dual learned codebook quantization (1D Voronoi / k-means centroids).
//! - **IEEE Std 754-2008** — `binary16` sign-bit repurposing (`bit 15` selects Bank 0 vs Bank 1;
//!   bits `[14:0]` hold positive `|scale|`).
//!
//! ## Modern Open-Source Engineering Inspiration / Adaptation
//! - **Alexey Fateev (`@superalesha`, Tundra v0.3.1)** — FROST zero-selector-tax FP16 sign-bit
//!   bank selector (`F4G32`: `18 B / 32 weights = 4.500 bpw`, `0` extra metadata bytes per block).
//! - **`@Sedmio` (Basalt-Pulse)** — L2-resident striped INT8 prefill scheduling (sized to physical
//!   L2 capacity: `2 MiB` on GTX 1070 `sm_61`, `6 MiB` on V100 `sm_70`) and Split-K INT8 decode.
//!
//! License: MIT-NoClaude-OpenAI-1.0.
//! Pure `std` Rust — zero external crates, zero `ptxas`, zero CUDA libraries.

use crate::sass_sm6x::{
    CtrlSm6x, GeneratedKernelSm6x, IntCmpSm6x, IntFmtSm6x, LdgCache, LopOp, MemSizeSm6x,
    PascalTarget, PredBoolOp, PredSm6x, Sm6xAsm, SR_CTAID_X, SR_CTAID_Y, SR_TID_X, RZ,
};

/// Physical L2 cache capacity on NVIDIA GTX 1070 (`GP104` / `sm_61`): `2 MiB`.
pub const GTX_1070_SM61_L2_BYTES: usize = 2 * 1024 * 1024;

/// Physical L2 cache capacity on NVIDIA Tesla V100 (`GV100` / `sm_70`): `6 MiB`.
pub const V100_SM70_L2_BYTES: usize = 6 * 1024 * 1024;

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

        let dram_read_bytes_naive = m_tiles * total_weight_bytes + n_tiles * total_act_bytes;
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

    /// Preset for NVIDIA GTX 1070 (`sm_61`, `2 MiB` L2 cache, `FP32` group-32 scales).
    pub fn for_gtx1070_sm61(m_tokens: usize, n_out: usize, k_in: usize) -> Result<Self, String> {
        Self::plan(GTX_1070_SM61_L2_BYTES, DEFAULT_L2_BUDGET_PCT, m_tokens, n_out, k_in, 4, 64, 64)
    }

    /// Ratio of naive DRAM read traffic to L2-striped DRAM read traffic (`> 1.0` = fewer DRAM reads).
    #[inline]
    pub fn dram_reduction_ratio(&self) -> f64 {
        (self.dram_read_bytes_naive as f64) / (self.dram_read_bytes_striped.max(1) as f64)
    }

    /// Choose Split-K launch geometry for [`emit_gemv_int8_splitk_sm61`].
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
        let target_ctas = (sm_count * target_warps_per_sm.max(8)).div_ceil(8);
        let desired_split = if grid_x >= target_ctas {
            1
        } else {
            target_ctas.div_ceil(grid_x)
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

fn add_param_offset64(
    a: &mut Sm6xAsm,
    dst_lo: u8,
    param_off: u16,
    add_u32: u8,
    tmp_lo: u8,
    tmp_hi: u8,
) {
    a.ld_param64(dst_lo, param_off, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.mov_reg(tmp_lo, add_u32, CtrlSm6x::stall(1));
    a.mov_reg(tmp_hi, RZ, CtrlSm6x::alu());
    a.emit_add64_reg64(dst_lo, tmp_lo, tmp_hi);
}

fn mul_add_param64(
    a: &mut Sm6xAsm,
    dst_lo: u8,
    param_off: u16,
    idx: u8,
    stride: u8,
    lo: u8,
    hi: u8,
    t0: u8,
    t1: u8,
    t2: u8,
) {
    a.emit_mul32x32_u64_xmad(lo, hi, idx, stride, t0, t1, t2);
    a.ld_param64(dst_lo, param_off, CtrlSm6x::stall(1), CtrlSm6x::alu());
    a.emit_add64_reg64(dst_lo, lo, hi);
}

/// Pascal `sm_61` **FROST `F4G32`** dual-codebook decode GEMV (`regs = 48 <= 64`, `smem = 128 B`).
///
/// Exact wire format matches `dyalith-formats/src/frost.rs` (`FrostFormat::F4G32`):
/// - `18 B / 32 weights`: 2-byte IEEE-754 FP16 header (`bit 15` = Bank 0 vs Bank 1,
///   `bits 14..0` = positive `|scale|`) + 16 packed 4-bit code bytes.
/// - `p_cb`: contiguous `[f32; 32]` dual codebook (`[0..16]` = Bank 0, `[16..32]` = Bank 1).
///
/// Params at `c[0x0][0x140]` (40 B):
/// - `+0x00`: `p_w: u64`
/// - `+0x08`: `p_cb: u64`
/// - `+0x10`: `p_x: u64`
/// - `+0x18`: `p_y: u64`
/// - `+0x20`: `n_rows: u32`
/// - `+0x24`: `k_dim: u32` (multiple of 32)
///
/// Launch: `grid = ((N + 7) / 8, 1, 1)`, `block = (256, 1, 1)`, `smem = 128 B`, `regs = 48`, `barriers = 1`.
pub fn emit_gemv_frost_f32_sm61() -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(PascalTarget::Sm61);

    const R_TID: u8 = 0;
    const R_CTA: u8 = 1;
    const R_LANE: u8 = 2;
    const R_ROW: u8 = 3;
    const R_N: u8 = 4;
    const R_NG: u8 = 5;
    const R_G: u8 = 6;
    const R_J: u8 = 7;
    const R_PW: u8 = 8;       // 8..9 (even)
    const R_PX: u8 = 10;      // 10..11 (even)
    const R_PY: u8 = 12;      // 12..13 (even)
    const R_PCB: u8 = 14;     // 14..15 (even)
    const R_X4: u8 = 16;      // 16..19 (4-aligned for LDG.E.128)
    const R_HDR: u8 = 20;
    const R_BANK_OFF: u8 = 21;
    const R_SC_BITS: u8 = 22;
    const R_SC: u8 = 23;
    const R_CODE: u8 = 24;
    const R_NIB: u8 = 25;
    const R_WVAL: u8 = 26;
    const R_BLK_ACC: u8 = 27;
    const R_ACC: u8 = 28;
    const R_T0: u8 = 29;
    const R_T1: u8 = 30;
    const R_T2: u8 = 31;
    const R_T3: u8 = 32;
    const R_T4: u8 = 33;
    const R_18: u8 = 34;
    const R_4: u8 = 35;
    const R_PBLK: u8 = 36;    // 36..37 (even)
    const R_PX_SUB: u8 = 38;  // 38..39 (even)
    const R_SMEM_OFF: u8 = 40;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_CTA, SR_CTAID_X, CtrlSm6x::stall(5).with_wr(1));
    a.ld_param32(R_N, 32, CtrlSm6x::stall(1));
    a.ld_param32(R_NG, 36, CtrlSm6x::stall(1));
    a.mov_imm20(R_18, 18, CtrlSm6x::stall(1));
    a.mov_imm20(R_4, 4, CtrlSm6x::stall(1));
    a.mov_reg(R_ACC, RZ, CtrlSm6x::alu().with_wait(0b11));

    // Unconditionally stage all 32 dual-codebook FP32 centroids (128 B) into SMEM before any exit!
    a.isetp_imm20(0, IntCmpSm6x::Lt, false, R_TID, 32, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.guarded(PredSm6x::p(0), |a| {
        a.shl_imm(R_SMEM_OFF, R_TID, 2, CtrlSm6x::stall(1));
        add_param_offset64(a, R_PCB, 8, R_SMEM_OFF, R_T0, R_T1);
        a.ldg_e(MemSizeSm6x::B32, LdgCache::Ci, R_WVAL, R_PCB, 0, CtrlSm6x::stall(1).with_wr(2));
        a.nop(CtrlSm6x::stall(1).with_wait(1 << 2));
        a.sts(MemSizeSm6x::B32, R_SMEM_OFF, R_WVAL, 0, CtrlSm6x::stall(5));
    });
    a.bar_sync(0, CtrlSm6x::stall(5));

    // warp = tid >> 5, lane = tid & 31, row = cta * 8 + warp
    a.shr_imm(R_T0, R_TID, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_TID, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_CTA, R_T0, 3, false, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_ROW, R_N, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    // ng = K >> 5; p_w = base + (row * ng + lane) * 18.
    a.shr_imm(R_NG, R_NG, 5, false, CtrlSm6x::stall(1));
    a.emit_mul32_add_xmad(R_T0, R_ROW, R_NG, R_LANE, R_T1);
    mul_add_param64(&mut a, R_PW, 0, R_T0, R_18, R_T1, R_T2, R_T3, R_T4, R_SMEM_OFF);

    // p_x = base + lane * 128.
    a.shl_imm(R_T0, R_LANE, 7, CtrlSm6x::stall(1));
    add_param_offset64(&mut a, R_PX, 16, R_T0, R_T1, R_T2);
    a.mov_reg(R_G, R_LANE, CtrlSm6x::alu());

    let l_g_loop = a.new_label();
    let l_g_done = a.new_label();
    a.bind_label(l_g_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_G, R_NG, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_g_done, CtrlSm6x::stall(5));

    // Zero-selector-tax header: bit 15 selects Bank 0 (0 B) vs Bank 1 (64 B); bits 14..0 = |scale|.
    a.ldg_e(MemSizeSm6x::U16, LdgCache::Ci, R_HDR, R_PW, 0, CtrlSm6x::stall(1).with_wr(2));
    a.mov_reg(R_BLK_ACC, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_J, RZ, CtrlSm6x::stall(1));
    a.mov_reg(R_PBLK, R_PW, CtrlSm6x::stall(1));
    a.mov_reg(R_PBLK + 1, R_PW + 1, CtrlSm6x::alu());
    a.emit_add64_imm(R_PBLK, 2);
    a.mov_reg(R_PX_SUB, R_PX, CtrlSm6x::stall(1));
    a.mov_reg(R_PX_SUB + 1, R_PX + 1, CtrlSm6x::alu().with_wait(1 << 2));

    a.lop_imm20(LopOp::And, R_BANK_OFF, R_HDR, 0x8000, CtrlSm6x::stall(1));
    a.shr_imm(R_BANK_OFF, R_BANK_OFF, 9, false, CtrlSm6x::alu()); // 0x8000 >> 9 = 64 B
    a.lop_imm20(LopOp::And, R_SC_BITS, R_HDR, 0x7FFF, CtrlSm6x::alu());
    a.f2f_f32_from_f16(R_SC, R_SC_BITS, false, CtrlSm6x::stall(15));

    // 8 iterations x 2 code bytes (2-byte aligned U16) = 32 weights.
    let l_j_loop = a.new_label();
    let l_j_done = a.new_label();
    a.bind_label(l_j_loop);
    a.isetp_imm20(2, IntCmpSm6x::Ge, false, R_J, 8, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(2), l_j_done, CtrlSm6x::stall(5));

    a.ldg_e(MemSizeSm6x::U16, LdgCache::Ci, R_CODE, R_PBLK, 0, CtrlSm6x::stall(1).with_wr(2));
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_X4, R_PX_SUB, 0, CtrlSm6x::stall(5).with_wr(3));
    a.nop(CtrlSm6x::stall(1).with_wait((1 << 2) | (1 << 3)));

    for n in 0..4u8 {
        if n == 0 {
            a.lop_imm20(LopOp::And, R_NIB, R_CODE, 0x0F, CtrlSm6x::stall(1));
        } else {
            a.shr_imm(R_T1, R_CODE, n * 4, false, CtrlSm6x::stall(1));
            a.lop_imm20(LopOp::And, R_NIB, R_T1, 0x0F, CtrlSm6x::alu());
        }
        a.shl_imm(R_T0, R_NIB, 2, CtrlSm6x::alu());
        a.iadd_reg(R_SMEM_OFF, R_BANK_OFF, R_T0, CtrlSm6x::alu());
        a.lds(MemSizeSm6x::B32, R_WVAL, R_SMEM_OFF, 0, CtrlSm6x::stall(1).with_wr(2));
        a.nop(CtrlSm6x::stall(1).with_wait(1 << 2));
        a.ffma(R_BLK_ACC, R_WVAL, R_X4 + n, R_BLK_ACC, CtrlSm6x::alu());
    }

    a.emit_add64_imm(R_PBLK, 2);
    a.emit_add64_imm(R_PX_SUB, 16);
    a.iadd_imm(R_J, R_J, 1, CtrlSm6x::alu());
    a.bra(PredSm6x::TRUE, l_j_loop, CtrlSm6x::stall(5));

    a.bind_label(l_j_done);
    a.ffma(R_ACC, R_SC, R_BLK_ACC, R_ACC, CtrlSm6x::alu());
    a.emit_add64_imm(R_PW, 32 * 18);
    a.emit_add64_imm(R_PX, 32 * 128);
    a.iadd_imm(R_G, R_G, 32, CtrlSm6x::alu());
    a.bra(PredSm6x::TRUE, l_g_loop, CtrlSm6x::stall(5));

    a.bind_label(l_g_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    mul_add_param64(&mut a, R_PY, 24, R_ROW, R_4, R_T0, R_T1, R_T2, R_T3, R_T4);
    a.stg_e(MemSizeSm6x::B32, R_PY, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel("gemv_frost_f32_sm61", 48, 1, 128, 256)
}

/// Strictly Pascal `sm_61`-only Split-K **`IDP.4A.S8.S8`** INT8 decode GEMV (`regs = 48 <= 64`).
///
/// Writes deterministic FP32 partials `p_part[split_id * N + row]` (`split_k == 1` yields final `Y`).
/// Params at `c[0x0][0x140]` (52 B):
/// `[p_qw: u64, p_sw: u64, p_qx: u64, p_sx: u64, p_part: u64, N: u32, K: u32, k_per_split: u32]`.
/// Launch: `grid = ((N + 7) / 8, split_k, 1)`, `block = (256, 1, 1)`, `smem = 0`, `regs = 48`.
pub fn emit_gemv_int8_splitk_sm61() -> GeneratedKernelSm6x {
    let mut a = Sm6xAsm::new(PascalTarget::Sm61);

    const R_QW: u8 = 0;       // 0..3 (4-aligned)
    const R_QX: u8 = 4;       // 4..7 (4-aligned)
    const R_PQW: u8 = 8;      // 8..9 (even)
    const R_PSW: u8 = 10;     // 10..11 (even)
    const R_PQX: u8 = 12;     // 12..13 (even)
    const R_PSX: u8 = 14;     // 14..15 (even)
    const R_PPART: u8 = 16;   // 16..17 (even)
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
    const R_T3: u8 = 36;
    const R_T4: u8 = 37;
    const R_4: u8 = 38;

    a.s2r(R_TID, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
    a.s2r(R_CTAX, SR_CTAID_X, CtrlSm6x::stall(1).with_wr(1));
    a.s2r(R_SPLIT, SR_CTAID_Y, CtrlSm6x::stall(5).with_wr(2));
    a.ld_param32(R_N, 40, CtrlSm6x::stall(1));
    a.ld_param32(R_K, 44, CtrlSm6x::stall(1));
    a.ld_param32(R_KPS, 48, CtrlSm6x::stall(1));
    a.mov_imm20(R_4, 4, CtrlSm6x::stall(1));
    a.mov_reg(R_ACC, RZ, CtrlSm6x::alu().with_wait(0b111));

    a.shr_imm(R_T0, R_TID, 5, false, CtrlSm6x::stall(1));
    a.lop_imm20(LopOp::And, R_LANE, R_TID, 31, CtrlSm6x::alu());
    a.iscadd(R_ROW, R_CTAX, R_T0, 3, false, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_ROW, R_N, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    let l_exit = a.new_label();
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    // k_start = split_id * k_per_split; k_end = min(K, k_start + k_per_split); k_pos = k_start + lane * 16.
    a.emit_mul32_add_xmad(R_KSTART, R_SPLIT, R_KPS, RZ, R_T0);
    a.iadd_reg(R_KEND, R_KSTART, R_KPS, CtrlSm6x::alu());
    a.isetp_reg(0, IntCmpSm6x::Lt, false, R_KEND, R_K, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.sel_reg(R_KEND, R_KEND, R_K, PredSm6x::p(0), CtrlSm6x::alu());
    a.shl_imm(R_T0, R_LANE, 4, CtrlSm6x::alu());
    a.iadd_reg(R_KPOS, R_KSTART, R_T0, CtrlSm6x::alu());

    // p_qw = base + row * K + k_pos
    mul_add_param64(&mut a, R_PQW, 0, R_ROW, R_K, R_T0, R_T1, R_T2, R_T3, R_T4);
    a.emit_add64_u32(R_PQW, R_KPOS);

    // p_sw = base + (row * (K >> 5) + (k_pos >> 5)) * 4
    a.shr_imm(R_T0, R_K, 5, false, CtrlSm6x::alu());
    a.shr_imm(R_T1, R_KPOS, 5, false, CtrlSm6x::alu());
    a.emit_mul32_add_xmad(R_T2, R_ROW, R_T0, R_T1, R_T3);
    mul_add_param64(&mut a, R_PSW, 8, R_T2, R_4, R_T0, R_T3, R_T4, R_SW, R_SX);

    // p_qx = base + k_pos; p_sx = base + (k_pos >> 5) * 4
    add_param_offset64(&mut a, R_PQX, 16, R_KPOS, R_T0, R_T2);
    a.shl_imm(R_T1, R_T1, 2, CtrlSm6x::alu());
    add_param_offset64(&mut a, R_PSX, 24, R_T1, R_T0, R_T2);

    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp_reg(0, IntCmpSm6x::Ge, false, R_KPOS, R_KEND, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_done, CtrlSm6x::stall(5));

    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_QW, R_PQW, 0, CtrlSm6x::stall(1).with_wr(0));
    a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, R_QX, R_PQX, 0, CtrlSm6x::stall(1).with_wr(1));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_SW, R_PSW, 0, CtrlSm6x::stall(1).with_wr(2));
    a.ldg_e(MemSizeSm6x::B32, LdgCache::Ca, R_SX, R_PSX, 0, CtrlSm6x::stall(5).with_wr(3));
    a.mov_reg(R_IDOT, RZ, CtrlSm6x::alu().with_wait(0b1111));

    for k in 0..4u8 {
        a.idp4a(R_IDOT, R_QW + k, R_QX + k, R_IDOT, true, true, CtrlSm6x::alu());
    }
    a.i2f_f32(IntFmtSm6x::S32, R_T0, R_IDOT, 0, CtrlSm6x::stall(15));
    a.fmul_reg(R_T1, R_SW, R_SX, CtrlSm6x::alu());
    a.ffma(R_ACC, R_T1, R_T0, R_ACC, CtrlSm6x::alu());

    a.emit_add64_imm(R_PQW, 512);
    a.emit_add64_imm(R_PQX, 512);
    a.emit_add64_imm(R_PSW, 64);
    a.emit_add64_imm(R_PSX, 64);
    a.iadd_imm(R_KPOS, R_KPOS, 512, CtrlSm6x::alu());
    a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));

    a.bind_label(l_done);
    a.emit_warp_sum_f32(R_ACC, R_T0, 0);
    a.isetp_reg(0, IntCmpSm6x::Ne, false, R_LANE, RZ, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
    a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));

    a.emit_mul32_add_xmad(R_T0, R_SPLIT, R_N, R_ROW, R_T1);
    mul_add_param64(&mut a, R_PPART, 32, R_T0, R_4, R_T1, R_T2, R_T3, R_T4, R_SW);
    a.stg_e(MemSizeSm6x::B32, R_PPART, R_ACC, 0, CtrlSm6x::stall(5));

    a.bind_label(l_exit);
    a.exit(CtrlSm6x::stall(5));
    a.bra_self();
    a.finish_kernel("gemv_int8_splitk_sm61", 48, 0, 0, 256)
}

/// Strictly `sm_61`-only FROST & L2-striped Split-K kernel suite (`--audit-sass-sm61`).
pub fn all_sm61_frost_l2_kernels() -> Vec<GeneratedKernelSm6x> {
    vec![emit_gemv_frost_f32_sm61(), emit_gemv_int8_splitk_sm61()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Sm50Backend, Sm52Backend, Sm60Backend, Sm61Backend};
    use crate::kernels_sm6x::{all_sm50_kernels, all_sm52_kernels, all_sm60_kernels, all_sm61_kernels};
    use dyalith_core::ir_contract::IsaBackend;

    #[test]
    fn test_sm61_frost_l2_kernels_pass_audit_and_splitk_is_sm61_exclusive() {
        let frost = emit_gemv_frost_f32_sm61();
        let splitk = emit_gemv_int8_splitk_sm61();

        let rf = Sm61Backend.audit_kernel(&frost).unwrap_or_else(|vs| panic!("{vs:?}"));
        assert!(rf.ok());
        assert!(frost.regs <= 64);
        assert_eq!(rf.fp16x2_count, 0);

        let rs = Sm61Backend.audit_kernel(&splitk).unwrap_or_else(|vs| panic!("{vs:?}"));
        assert!(rs.ok());
        assert!(splitk.regs <= 64);
        assert_eq!(rs.fp16x2_count, 0);
        assert!(rs.idp4a_count >= 4, "expected 4x native IDP.4A.S8.S8");

        // Strict target exclusion: Split-K IDP.4A kernel must never appear in sm_50/52/60!
        for suite in [all_sm50_kernels(), all_sm52_kernels(), all_sm60_kernels()] {
            assert!(suite.iter().all(|k| k.name != "gemv_int8_splitk_sm61"));
        }
        let s61 = all_sm61_kernels();
        assert!(s61.iter().any(|k| k.name == "gemv_frost_f32_sm61"));
        assert!(s61.iter().any(|k| k.name == "gemv_int8_splitk_sm61"));

        // Confirm sm_50/sm_52/sm_60 actively reject gemv_int8_splitk_sm61 if mis-targeted.
        let mut w60 = splitk.clone();
        w60.target = PascalTarget::Sm60;
        assert!(Sm60Backend.audit_kernel(&w60).is_err());
        let mut w52 = splitk.clone();
        w52.target = PascalTarget::Sm52;
        assert!(Sm52Backend.audit_kernel(&w52).is_err());
        let mut w50 = splitk;
        w50.target = PascalTarget::Sm50;
        assert!(Sm50Backend.audit_kernel(&w50).is_err());
    }

    #[test]
    fn test_l2_striped_plan_gtx1070_prefill_8k_32k_and_splitk() {
        for m in [8192usize, 32768] {
            let plan = L2StripedPlan::for_gtx1070_sm61(m, 4096, 4096).unwrap();
            assert_eq!(plan.l2_bytes, GTX_1070_SM61_L2_BYTES);
            assert_eq!(plan.usable_l2_bytes, 1_572_864);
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
                plan.dram_reduction_ratio() > 3.5,
                "expected >3.5x DRAM reduction on GTX 1070 M={m}, got {:.2}x",
                plan.dram_reduction_ratio()
            );
        }

        let sk = L2StripedPlan::plan_splitk(64, 8192, 15, 32, 16).unwrap();
        assert!(sk.split_k > 1);
        assert_eq!(sk.k_per_split % 512, 0);
        assert!(sk.split_k * sk.k_per_split >= 8192);
    }
}
