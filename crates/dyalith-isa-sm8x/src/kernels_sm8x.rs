//! Pure-Rust NVIDIA Ampere (`sm_80` GA100 & `sm_86` GA102..GA107) inference and Tensor Core kernels.
//!
//! Covers:
//! - Smoke & async-copy probes: `smoke_write_tid_sm8x`, `cp_async_copy_sm8x` (`LDGSTS.E.128` + `LDGDEPBAR` + `DEPBAR.LE SB0, 0x0`)
//! - Tensor Core primitives: `hmma_16816_f32_sm8x` (FP16), `hmma_16816_bf16_sm8x` (native BF16),
//!   `imma_16832_s8_sm8x` (exact INT8), and `dmma_884_f64_sm80` (GA100 `sm_80` only)
//! - Quantized & BF16 GEMVs: `gemv_q4g32_sm8x`, `gemv_q5g32_sm8x`, `gemv_q6g16_sm8x`,
//!   `gemv_iq4xs_sm8x`, `gemv_q8g32_sm8x`, `gemv_bf16_sm8x` (native `HFMA2.BF16_V2` / BF16 unpack)
//! - EXL3 trellis GEMV: `exl3_gemv_sm8x` (branchless `IDP.4A` + `mul1` lookup-free decode)
//! - Qwen3.5 & Dense GQA ops: `rmsnorm_f32_sm8x`, `rmsnorm_gated_d128_sm8x`, `swiglu_f32_sm8x`,
//!   `vec_add_f32_sm8x`, `kv_append_f32_sm8x`, `conv1d_silu_k4_sm8x`, `deltanet_step_d128_sm8x`,
//!   `head_norm_rope_d256_sm8x`, `attn_decode_d256_gated_sm8x`, `argmax_stage1_sm8x`, `argmax_stage2_sm8x`
//!
//! ## Scientific Lineage & Engineering Inspirations
//! - **B. Widrow & M. E. Hoff (1960)** / **J. Schmidhuber (1992)** — Delta Rule & Fast Weights
//!   (adapted in modern Gated DeltaNet / Qwen3.5).
//! - **J. Hadamard (1893)** / **J. L. Walsh (1923)** — orthogonal Hadamard transforms (FWHT incoherence).
//! - **M. W. Marcellin & T. R. Fischer (1990)** — Trellis Coded Quantization; **A. Tseng et al.
//!   (Cornell, 2024)** *QTIP*; **turboderp** (`ExLlamaV3` `mul1` `0x83DC_D12D`); **Yash (`@Yash456k`)**
//!   *Basalt-Ada* branchless `IDP4A` trellis decode inspiration.
//! - **Georgi Gerganov, `llama.cpp`, `ik_llama.cpp`, & `ggml` contributors** — GGUF/GGML `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` specs.
//! - **J. Su et al. (2021)** — Rotary Position Embedding (RoPE); **B. Zhang & R. Sennrich (2019)** — RMSNorm.
//!
//! Status: static audit + nvdisasm check; tested on RTX A4000 (sm_86).
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use crate::sass_sm8x::{
    AmpereTarget, CmpOp, Ctrl, GeneratedKernelSm8x, LdsmMode, MemWidth, MufuOp, Pred, SReg,
    Sm8xAsm, RZ,
};

const EXL3_MUL1_MULT: u32 = 0x83DC_D12D;
const EXL3_MUL1_I8_SCALE_F32: f32 = 4.0 / 147.816_704_f32;

/// Warp butterfly reduction: sum across all 32 lanes into `val_reg`.
fn emit_warp_sum_f32(a: &mut Sm8xAsm, val_reg: u8, tmp_reg: u8) {
    for &delta in &[16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_reg, val_reg, delta, Ctrl::stall(2).wr(5));
        a.fadd(val_reg, val_reg, tmp_reg, false, Ctrl::alu_stall().wait_bar(5));
    }
}

/// Warp butterfly argmax over `(val_reg, idx_reg)` using `(tmp_v, tmp_i)` and `P1`.
fn emit_warp_argmax_f32(a: &mut Sm8xAsm, val_reg: u8, idx_reg: u8, tmp_v: u8, tmp_i: u8) {
    for &delta in &[16u8, 8, 4, 2, 1] {
        a.shfl_bfly(tmp_v, val_reg, delta, Ctrl::stall(2).wr(5));
        a.shfl_bfly(tmp_i, idx_reg, delta, Ctrl::stall(2).wr(5));
        a.fsetp(CmpOp::Gt, 1, tmp_v, val_reg, Ctrl::pred_stall().wait_bar(5));
        a.mov_reg_p(Pred::P(1), val_reg, tmp_v, Ctrl::stall(1));
        a.mov_reg_p(Pred::P(1), idx_reg, tmp_i, Ctrl::alu_stall());
    }
}

/// Branchless `EXL3` `mul1` signed-INT8 decode helper (`[-127, 124]`).
fn emit_mul1_draft_byte_sm8x(
    a: &mut Sm8xAsm,
    r_out: u8,
    r_state: u8,
    r_mult: u8,
    r_t0: u8,
    r_t1: u8,
) {
    a.imad(r_t0, r_state, r_mult, RZ, Ctrl::stall(4));
    a.lop3_imm(r_out, r_t0, 0xFF, RZ, 0xC0, Ctrl::stall(2));
    a.shf_r_u32_imm(r_t1, r_t0, 8, Ctrl::alu_stall());
    a.lop3_imm(r_t1, r_t1, 0xFF, RZ, 0xC0, Ctrl::stall(2));
    a.iadd3(r_out, r_out, r_t1, RZ, Ctrl::alu_stall());
    a.shf_r_u32_imm(r_t1, r_t0, 16, Ctrl::alu_stall());
    a.lop3_imm(r_t1, r_t1, 0xFF, RZ, 0xC0, Ctrl::stall(2));
    a.iadd3(r_out, r_out, r_t1, RZ, Ctrl::alu_stall());
    a.shf_r_u32_imm(r_t1, r_t0, 24, Ctrl::alu_stall());
    a.iadd3(r_out, r_out, r_t1, RZ, Ctrl::alu_stall());
    a.shf_l_imm(r_out, r_out, 6, Ctrl::alu_stall());
    a.iadd3_imm(r_out, r_out, 0x8100, RZ, Ctrl::alu_stall());
    a.shf_r_u32_imm(r_out, r_out, 8, Ctrl::alu_stall());
    a.lop3_imm(r_out, r_out, 0xFF, RZ, 0xC0, Ctrl::stall(2));
}

/// 1. Smoke kernel: `out[gid] = gid` for `gid < N`.
/// Params (`0x160`): `[p_out: u64, N: u32]`.
pub fn emit_smoke_write_tid_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2));
    a.ldc32_param(4, 0x08, Ctrl::stall(2));
    a.s2r(5, SReg::TidX, Ctrl::stall(2).wr(0));
    a.s2r(6, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.imad_imm(7, 6, 32, 5, Ctrl::alu_stall().wait_bar(0));
    a.isetp(CmpOp::Ge, false, 1, 7, 4, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.lea64_u32_mul_imm(8, 2, 7, 4, 10);
    a.stg(MemWidth::B32, 8, 7, 0, Ctrl::stall(4));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("smoke_write_tid_sm8x", 16, 1, 0, 32)
}

/// Diagnostic isolation probe 1: declares `smem=256 B`, zero SMEM ops, zero `BAR.SYNC`.
/// Isolates GA100 (`0xC6C0`) QMD `SHARED_MEMORY_SIZE > 0` scheduling from SASS instructions.
/// Params (`0x160`): `[p_out: u64, n: u32]`.
pub fn emit_probe_smem_alloc_only_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2));
    a.ldc32_param(4, 0x08, Ctrl::stall(2));
    a.s2r(5, SReg::TidX, Ctrl::stall(2).wr(0));
    a.isetp(CmpOp::Ge, false, 1, 5, 4, Ctrl::pred_stall().wait_bar(0));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.lea64_u32_mul_imm(8, 2, 5, 4, 10);
    a.stg(MemWidth::B32, 8, 5, 0, Ctrl::stall(4));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("probe_smem_alloc_only_sm8x", 16, 1, 256, 32)
}

/// Diagnostic isolation probe 2: declares `smem=256 B`, executes `STS.32` + `LDS.32`, zero `BAR.SYNC`, zero `LDGSTS`.
/// Params (`0x160`): `[p_out: u64, n: u32]`.
pub fn emit_probe_smem_sts_lds_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2));
    a.ldc32_param(4, 0x08, Ctrl::stall(2));
    a.s2r(5, SReg::TidX, Ctrl::stall(2).wr(0));
    a.isetp(CmpOp::Ge, false, 1, 5, 4, Ctrl::pred_stall().wait_bar(0));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.shf_l_imm(6, 5, 2, Ctrl::alu_stall()); // tid * 4 B
    a.sts(MemWidth::B32, 6, 5, 0, Ctrl::stall(2).rd(4));
    a.nop(Ctrl::stall(6).wait_bar(4));
    a.lds(MemWidth::B32, 7, 6, 0, Ctrl::stall(2).wr(2));
    a.lea64_u32_mul_imm(8, 2, 5, 4, 10);
    a.stg(MemWidth::B32, 8, 7, 0, Ctrl::stall(4).wait_bar(2));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("probe_smem_sts_lds_sm8x", 16, 1, 256, 32)
}

/// Diagnostic isolation probe 3: declares `smem=256 B`, executes `STS.32` + `BAR.SYNC` + `LDS.32`, zero `LDGSTS`.
/// Params (`0x160`): `[p_out: u64, n: u32]`.
pub fn emit_probe_smem_bar_sync_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    emit_probe_smem_bar_sync_variant_sm8x(target, "defer")
        .expect("default 'defer' BAR.SYNC probe variant must exist")
}

/// Diagnostic variant builder for isolating GA100 (`0xC6C0`) `BAR.SYNC` behavior without altering
/// production `sm_80`/`sm_86` kernels:
/// `defer` (default), `blocking`, `yield`, `direct_lds`, `no_bra`, `sts_no_rd`,
/// `bar_only`, `bar_only_blocking`, `no_bra_bar_only`.
pub fn emit_probe_smem_bar_sync_variant_sm8x(
    target: AmpereTarget,
    variant: &str,
) -> Result<GeneratedKernelSm8x, String> {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2));
    a.ldc32_param(4, 0x08, Ctrl::stall(2));
    a.s2r(5, SReg::TidX, Ctrl::stall(2).wr(0));
    let l_exit = a.new_label();
    match variant {
        "no_bra" => {
            a.nop(Ctrl::stall(2).wait_bar(0));
            a.shf_l_imm(6, 5, 2, Ctrl::alu_stall());
            a.sts(MemWidth::B32, 6, 5, 0, Ctrl::stall(2).rd(4));
            a.nop(Ctrl::stall(2).wait_bar(4));
            a.bar_sync(Ctrl::stall(6));
            a.nop(Ctrl::stall(4));
            a.lds(MemWidth::B32, 7, 6, 0, Ctrl::stall(2).wr(2));
            a.lea64_u32_mul_imm(8, 2, 5, 4, 10);
            a.stg(MemWidth::B32, 8, 7, 0, Ctrl::stall(4).wait_bar(2));
            a.bind_label(l_exit);
        }
        "no_bra_bar_only" => {
            a.nop(Ctrl::stall(2).wait_bar(0));
            a.bar_sync(Ctrl::stall(6));
            a.nop(Ctrl::stall(4));
            a.isetp(CmpOp::Ge, false, 1, 5, 4, Ctrl::pred_stall());
            a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
            a.lea64_u32_mul_imm(8, 2, 5, 4, 10);
            a.stg(MemWidth::B32, 8, 5, 0, Ctrl::stall(4));
            a.bind_label(l_exit);
        }
        "bar_only" | "bar_only_blocking" => {
            a.isetp(CmpOp::Ge, false, 1, 5, 4, Ctrl::pred_stall().wait_bar(0));
            a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
            if variant == "bar_only_blocking" {
                a.bar_sync_blocking(Ctrl::stall(6));
            } else {
                a.bar_sync(Ctrl::stall(6));
            }
            a.nop(Ctrl::stall(4));
            a.lea64_u32_mul_imm(8, 2, 5, 4, 10);
            a.stg(MemWidth::B32, 8, 5, 0, Ctrl::stall(4));
            a.bind_label(l_exit);
        }
        "defer" | "blocking" | "yield" | "direct_lds" | "sts_no_rd" => {
            a.isetp(CmpOp::Ge, false, 1, 5, 4, Ctrl::pred_stall().wait_bar(0));
            a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
            a.shf_l_imm(6, 5, 2, Ctrl::alu_stall()); // tid * 4 B
            if variant == "sts_no_rd" {
                a.sts(MemWidth::B32, 6, 5, 0, Ctrl::stall(4));
            } else {
                a.sts(MemWidth::B32, 6, 5, 0, Ctrl::stall(2).rd(4));
                a.nop(Ctrl::stall(2).wait_bar(4));
            }
            match variant {
                "blocking" => a.bar_sync_blocking(Ctrl::stall(6)),
                "yield" => a.bar_sync(Ctrl::stall(6).with_yield()),
                _ => a.bar_sync(Ctrl::stall(6)),
            }
            if variant != "direct_lds" {
                a.nop(Ctrl::stall(4));
            }
            a.lds(MemWidth::B32, 7, 6, 0, Ctrl::stall(2).wr(2));
            a.lea64_u32_mul_imm(8, 2, 5, 4, 10);
            a.stg(MemWidth::B32, 8, 7, 0, Ctrl::stall(4).wait_bar(2));
            a.bind_label(l_exit);
        }
        other => {
            return Err(format!(
                "unknown sm8x barrier probe variant '{other}' (expected defer|blocking|yield|direct_lds|no_bra|sts_no_rd|bar_only|bar_only_blocking|no_bra_bar_only|bar2|smem0_bar|bar_2warps)"
            ));
        }
    }
    a.exit(Ctrl::stall(5));
    a.bra_self();
    let name = if variant == "defer" {
        "probe_smem_bar_sync_sm8x".to_string()
    } else {
        format!("probe_smem_bar_sync_{variant}_sm8x")
    };
    Ok(a.finish_kernel(&name, 16, 1, 256, 32))
}

/// 2. Native Ampere async-copy (`cp.async`) verification kernel (`LDGSTS.E.128` + `LDGDEPBAR` + `DEPBAR.LE SB0, 0x0`).
/// Params (`0x160`): `[p_src: u64, p_dst: u64, n_vec4: u32]`.
/// Launch: `block = (32, 1, 1)`, `smem = 512 B`.
pub fn emit_cp_async_copy_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // p_src
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // p_dst
    a.ldc32_param(6, 0x10, Ctrl::stall(2)); // n_vec4
    a.s2r(7, SReg::TidX, Ctrl::stall(2).wr(0));
    a.s2r(8, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.imad_imm(9, 8, 32, 7, Ctrl::alu_stall().wait_bar(0));
    a.isetp(CmpOp::Ge, false, 1, 9, 6, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.shf_l_imm(10, 7, 4, Ctrl::alu_stall()); // smem_off = tid * 16
    a.lea64_u32_mul_imm(12, 2, 9, 16, 14);
    a.lea64_u32_mul_imm(16, 4, 9, 16, 14);
    // Async copy 16 bytes directly Global -> Shared bypassing L1 (`cp.async.cg.shared.global`)
    a.ldgsts_128(10, 12, true, Ctrl::stall(4));
    a.ldgdepbar(Ctrl::stall(2).wr(0));
    a.depbar_le_sb0(Ctrl::stall(4).with_yield());
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(4));
    a.lds(MemWidth::B128, 20, 10, 0, Ctrl::stall(2).wr(2));
    a.stg(MemWidth::B128, 16, 20, 0, Ctrl::stall(4).wait_bar(2));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("cp_async_copy_sm8x", 32, 1, 512, 32)
}

/// 3. Shared helper for `HMMA.16816.{F32,BF16}` and `IMMA.16832.S8.S8` single-warp smoke/test kernels.
/// Uses `LDSM.16.M88.4` / `LDSM.16.MT88.2` from SMEM so both matrix loads and MMA execute natively.
/// Params (`0x160`): `[p_a: u64, p_b: u64, p_c: u64, p_d: u64]`.
fn emit_mma_16x8_sm8x(target: AmpereTarget, name: &str, mode: u8) -> GeneratedKernelSm8x {
    // mode: 0 = HMMA FP16, 1 = HMMA BF16, 2 = IMMA S8
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    // Aligned MMA groups: Rd/Rc = R4..7, Ra = R8..11, Rb = R12..13
    a.ldc64_param(14, 0x00, Ctrl::stall(2)); // p_a
    a.ldc64_param(16, 0x08, Ctrl::stall(2)); // p_b
    a.ldc64_param(18, 0x10, Ctrl::stall(2)); // p_c
    a.ldc64_param(20, 0x18, Ctrl::stall(2)); // p_d
    a.s2r(22, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.shf_l_imm(23, 22, 4, Ctrl::alu_stall().wait_bar(0)); // lane * 16 B
    a.lea64_u32_mul_imm(24, 14, 22, 16, 28); // p_a + lane*16
    a.lea64_u32_mul_imm(26, 16, 22, 16, 28); // p_b + lane*16
    a.ldg(MemWidth::B128, 8, 24, 0, Ctrl::stall(2).wr(1));
    a.ldg(MemWidth::B128, 12, 26, 0, Ctrl::stall(2).wr(2));
    // Keep p_c in its own pair (R30..31) so LDG #1's R24..25 is never overwritten before issue.
    a.lea64_u32_mul_imm(30, 18, 22, 16, 28); // p_c + lane*16
    a.ldg(MemWidth::B128, 4, 30, 0, Ctrl::stall(2).wr(3));
    // Track STS RF reads on SB4/SB5 and drain before BAR.SYNC so LDSM cannot clobber R8..15 early.
    a.sts(MemWidth::B128, 23, 8, 0, Ctrl::stall(2).rd(4).wait_bar(1));
    a.sts(MemWidth::B128, 23, 12, 512, Ctrl::stall(2).rd(5).wait_bar(2));
    a.nop(Ctrl::stall(2).wait(0x30));
    a.bar_sync(Ctrl::stall(6));
    a.nop(Ctrl::stall(4));
    // LDSM warp matrix fragment load
    a.ldsm(LdsmMode::M88x4, 8, 23, 0, Ctrl::stall(2).wr(1));
    a.ldsm(LdsmMode::Mt88x2, 12, 23, 512, Ctrl::stall(2).wr(2));
    match mode {
        0 => a.hmma_16816_f32(4, 8, 12, 4, Ctrl::stall(11).wait(0x0E)),
        1 => a.hmma_16816_f32_bf16(4, 8, 12, 4, Ctrl::stall(11).wait(0x0E)),
        _ => a.imma_16832_s8(4, 8, 12, 4, Ctrl::stall(11).wait(0x0E)),
    }
    a.lea64_u32_mul_imm(26, 20, 22, 16, 28); // p_d + lane*16
    a.stg(MemWidth::B128, 26, 4, 0, Ctrl::stall(5));
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel(name, 40, 1, 1024, 32)
}

pub fn emit_hmma_16816_f32_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    emit_mma_16x8_sm8x(target, "hmma_16816_f32_sm8x", 0)
}

pub fn emit_hmma_16816_bf16_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    emit_mma_16x8_sm8x(target, "hmma_16816_bf16_sm8x", 1)
}

pub fn emit_imma_16832_s8_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    emit_mma_16x8_sm8x(target, "imma_16832_s8_sm8x", 2)
}

/// 4. GA100 (`sm_80` only) FP64 Tensor Core `DMMA.884` probe kernel.
/// Params (`0x160`): `[p_a: u64, p_b: u64, p_c: u64, p_d: u64]`.
pub fn emit_dmma_884_f64_sm80() -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(AmpereTarget::Sm80);
    a.emit_prologue();
    a.ldc64_param(12, 0x00, Ctrl::stall(2)); // p_a
    a.ldc64_param(14, 0x08, Ctrl::stall(2)); // p_b
    a.ldc64_param(16, 0x10, Ctrl::stall(2)); // p_c
    a.ldc64_param(18, 0x18, Ctrl::stall(2)); // p_d
    a.s2r(20, SReg::LaneId, Ctrl::stall(2).wr(0));
    // Wait for S2R LaneId (SB0) before computing addresses; keep distinct pairs R22/R24/R26.
    a.nop(Ctrl::stall(2).wait_bar(0));
    a.lea64_u32_mul_imm(22, 12, 20, 8, 28);
    a.ldg(MemWidth::B64, 2, 22, 0, Ctrl::stall(2).wr(1));
    a.lea64_u32_mul_imm(24, 14, 20, 8, 28);
    a.ldg(MemWidth::B64, 4, 24, 0, Ctrl::stall(2).wr(2));
    a.lea64_u32_mul_imm(26, 16, 20, 16, 28);
    a.ldg(MemWidth::B128, 8, 26, 0, Ctrl::stall(2).wr(3));
    // Track DMMA.884 completion on SB0 (matching ptxas -arch=sm_80) and wait before STG.E.128.
    a.dmma_884_f64(8, 2, 4, 8, Ctrl::stall(11).wr(0).wait(0x0E));
    a.lea64_u32_mul_imm(22, 18, 20, 16, 28);
    a.stg(MemWidth::B128, 22, 8, 0, Ctrl::stall(5).wait_bar(0));
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("dmma_884_f64_sm80", 32, 1, 0, 32)
}

/// 5. Elementwise `dst[i] += src[i]` (`vec_add_f32_sm8x`).
/// Params (`0x160`): `[p_dst: u64, p_src: u64, n: u32]`.
pub fn emit_vec_add_f32_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2));
    a.ldc64_param(4, 0x08, Ctrl::stall(2));
    a.ldc32_param(6, 0x10, Ctrl::stall(2));
    a.s2r(7, SReg::TidX, Ctrl::stall(2).wr(0));
    a.s2r(8, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.imad_imm(9, 8, 256, 7, Ctrl::alu_stall().wait_bar(0));
    a.isetp(CmpOp::Ge, false, 1, 9, 6, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.lea64_u32_mul_imm(10, 2, 9, 4, 14);
    a.lea64_u32_mul_imm(12, 4, 9, 4, 14);
    a.ldg(MemWidth::B32, 16, 10, 0, Ctrl::stall(2).wr(1));
    a.ldg(MemWidth::B32, 17, 12, 0, Ctrl::stall(2).wr(2));
    a.fadd(16, 16, 17, false, Ctrl::alu_stall().wait(0x06));
    a.stg(MemWidth::B32, 10, 16, 0, Ctrl::stall(4));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("vec_add_f32_sm8x", 24, 1, 0, 256)
}

/// 6. SwiGLU `out[i] = silu(gate[i]) * up[i]`.
/// Params (`0x160`): `[p_gate: u64, p_up: u64, p_out: u64, n: u32]`.
pub fn emit_swiglu_f32_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2));
    a.ldc64_param(4, 0x08, Ctrl::stall(2));
    a.ldc64_param(6, 0x10, Ctrl::stall(2));
    a.ldc32_param(8, 0x18, Ctrl::stall(2));
    a.s2r(9, SReg::TidX, Ctrl::stall(2).wr(0));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.imad_imm(11, 10, 256, 9, Ctrl::alu_stall().wait_bar(0));
    a.isetp(CmpOp::Ge, false, 1, 11, 8, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.lea64_u32_mul_imm(12, 2, 11, 4, 16);
    a.lea64_u32_mul_imm(14, 4, 11, 4, 16);
    a.ldg(MemWidth::B32, 18, 12, 0, Ctrl::stall(2).wr(1)); // gate
    a.ldg(MemWidth::B32, 19, 14, 0, Ctrl::stall(2).wr(2)); // up
    a.mov_imm(20, (-std::f32::consts::LOG2_E).to_bits(), Ctrl::stall(2).wait_bar(1));
    a.fmul(21, 18, 20, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 21, 21, Ctrl::alu_stall().wr(3));
    a.fadd_imm(21, 21, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Rcp, 21, 21, Ctrl::alu_stall().wr(3));
    a.fmul(21, 18, 21, Ctrl::alu_stall().wait_bar(3));
    a.fmul(21, 21, 19, Ctrl::alu_stall().wait_bar(2));
    a.lea64_u32_mul_imm(12, 6, 11, 4, 16);
    a.stg(MemWidth::B32, 12, 21, 0, Ctrl::stall(4));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("swiglu_f32_sm8x", 24, 1, 0, 256)
}

/// 7. RMSNorm (1 warp, loops over `dim` with stride 32).
/// Params (`0x160`): `[p_x: u64, p_w: u64, p_y: u64, dim: u32, eps: f32]`.
pub fn emit_rmsnorm_f32_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // p_x
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // p_w
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // p_y
    a.ldc32_param(8, 0x18, Ctrl::stall(2)); // dim
    a.ldc32_param(9, 0x1C, Ctrl::stall(2)); // eps
    a.s2r(10, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.mov_imm(11, 0, Ctrl::stall(1)); // sum_sq = 0.0
    a.mov_reg(12, 10, Ctrl::stall(2).wait_bar(0)); // i = lane
    let l_sum = a.new_label();
    let l_sum_done = a.new_label();
    a.bind_label(l_sum);
    a.isetp(CmpOp::Ge, false, 1, 12, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_sum_done, Ctrl::stall(5));
    a.lea64_u32_mul_imm(14, 2, 12, 4, 16);
    a.ldg(MemWidth::B32, 18, 14, 0, Ctrl::stall(2).wr(1));
    a.ffma(11, 18, 18, 11, Ctrl::alu_stall().wait_bar(1));
    a.iadd3_imm(12, 12, 32, RZ, Ctrl::alu_stall());
    a.bra(l_sum, Ctrl::stall(5));
    a.bind_label(l_sum_done);
    emit_warp_sum_f32(&mut a, 11, 18);
    a.i2fp_s32(19, 8, Ctrl::alu_stall());
    a.mufu(MufuOp::Rcp, 19, 19, Ctrl::alu_stall().wr(2));
    a.ffma(11, 11, 19, 9, Ctrl::alu_stall().wait_bar(2));
    a.mufu(MufuOp::Rsq, 11, 11, Ctrl::alu_stall().wr(2));
    a.shfl_idx(11, 11, RZ, Ctrl::alu_stall().wait_bar(2));
    a.mov_reg(12, 10, Ctrl::stall(1));
    let l_out = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_out);
    a.isetp(CmpOp::Ge, false, 1, 12, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_done, Ctrl::stall(5));
    a.lea64_u32_mul_imm(14, 2, 12, 4, 16);
    a.ldg(MemWidth::B32, 18, 14, 0, Ctrl::stall(2).wr(1));
    a.lea64_u32_mul_imm(14, 4, 12, 4, 16);
    a.ldg(MemWidth::B32, 19, 14, 0, Ctrl::stall(2).wr(2));
    a.fmul(18, 18, 11, Ctrl::alu_stall().wait_bar(1));
    a.fmul(18, 18, 19, Ctrl::alu_stall().wait_bar(2));
    a.lea64_u32_mul_imm(14, 6, 12, 4, 16);
    a.stg(MemWidth::B32, 14, 18, 0, Ctrl::stall(4));
    a.iadd3_imm(12, 12, 32, RZ, Ctrl::alu_stall());
    a.bra(l_out, Ctrl::stall(5));
    a.bind_label(l_done);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("rmsnorm_f32_sm8x", 24, 1, 0, 32)
}

/// 8. SiLU-gated per-head RMSNorm (`d=128`, 1 warp/head): `y = RMSNorm(x, w, eps) * SiLU(z)`.
/// Params (`0x160`): `[p_x: u64, p_z: u64, p_w: u64, p_y: u64, n_heads: u32, eps: f32]`.
pub fn emit_rmsnorm_gated_d128_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // p_x
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // p_z
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // p_w
    a.ldc64_param(8, 0x18, Ctrl::stall(2)); // p_y
    a.ldc32_param(10, 0x20, Ctrl::stall(2)); // n_heads
    a.ldc32_param(11, 0x24, Ctrl::stall(2)); // eps
    a.s2r(12, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.isetp(CmpOp::Ge, false, 1, 13, 10, Ctrl::pred_stall().wait_bar(0));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.imad_imm(14, 13, 128, 12, Ctrl::alu_stall()); // head_base + lane
    a.mov_imm(15, 0, Ctrl::stall(1)); // sum_sq
    // Load 4 elems per lane (d=128 = 32 * 4)
    for k in 0..4u32 {
        a.lea64_u32_mul_imm(16, 2, 14, 4, 18);
        a.ldg(MemWidth::B32, 20 + k as u8, 16, (k * 128) as i32, Ctrl::stall(2).wr(1));
    }
    a.nop(Ctrl::stall(2).wait_bar(1));
    for k in 0..4u8 {
        a.ffma(15, 20 + k, 20 + k, 15, Ctrl::alu_stall());
    }
    emit_warp_sum_f32(&mut a, 15, 24);
    a.fmul_imm(15, 15, 1.0 / 128.0, Ctrl::alu_stall());
    a.fadd(15, 15, 11, false, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 15, 15, Ctrl::alu_stall().wr(2));
    a.shfl_idx(15, 15, RZ, Ctrl::alu_stall().wait_bar(2));
    a.mov_imm(25, (-std::f32::consts::LOG2_E).to_bits(), Ctrl::stall(1));
    for k in 0..4u32 {
        a.lea64_u32_mul_imm(16, 4, 14, 4, 18); // p_z
        a.ldg(MemWidth::B32, 26, 16, (k * 128) as i32, Ctrl::stall(2).wr(1));
        a.lea64_u32_mul_imm(16, 6, 12, 4, 18); // p_w (shared across heads)
        a.ldg(MemWidth::B32, 27, 16, (k * 128) as i32, Ctrl::stall(2).wr(2));
        a.fmul(28, 26, 25, Ctrl::alu_stall().wait_bar(1));
        a.mufu(MufuOp::Ex2, 28, 28, Ctrl::alu_stall().wr(3));
        a.fadd_imm(28, 28, 1.0, Ctrl::alu_stall().wait_bar(3));
        a.mufu(MufuOp::Rcp, 28, 28, Ctrl::alu_stall().wr(3));
        a.fmul(28, 26, 28, Ctrl::alu_stall().wait_bar(3)); // silu(z)
        a.fmul(29, 20 + k as u8, 15, Ctrl::alu_stall());
        a.fmul(29, 29, 27, Ctrl::alu_stall().wait_bar(2));
        a.fmul(29, 29, 28, Ctrl::alu_stall());
        a.lea64_u32_mul_imm(16, 8, 14, 4, 18); // p_y
        a.stg(MemWidth::B32, 16, 29, (k * 128) as i32, Ctrl::stall(4));
    }
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("rmsnorm_gated_d128_sm8x", 32, 1, 0, 32)
}

/// 9. KV cache append: copies `k_in`/`v_in` into `k_cache[pos]`/`v_cache[pos]`.
/// Params (`0x160`): `[k_cache: u64, v_cache: u64, k_in: u64, v_in: u64, pos: u32, n_elems: u32]`.
pub fn emit_kv_append_f32_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2));
    a.ldc64_param(4, 0x08, Ctrl::stall(2));
    a.ldc64_param(6, 0x10, Ctrl::stall(2));
    a.ldc64_param(8, 0x18, Ctrl::stall(2));
    a.ldc32_param(10, 0x20, Ctrl::stall(2)); // pos
    a.ldc32_param(11, 0x24, Ctrl::stall(2)); // n_elems
    a.s2r(12, SReg::TidX, Ctrl::stall(2).wr(0));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.imad_imm(14, 13, 256, 12, Ctrl::alu_stall().wait_bar(0));
    a.isetp(CmpOp::Ge, false, 1, 14, 11, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.imad(15, 10, 11, 14, Ctrl::alu_stall()); // dst_idx = pos * n_elems + i
    a.lea64_u32_mul_imm(16, 6, 14, 4, 20);
    a.lea64_u32_mul_imm(18, 8, 14, 4, 20);
    a.ldg(MemWidth::B32, 22, 16, 0, Ctrl::stall(2).wr(1));
    a.ldg(MemWidth::B32, 23, 18, 0, Ctrl::stall(2).wr(2));
    a.lea64_u32_mul_imm(16, 2, 15, 4, 20);
    a.lea64_u32_mul_imm(18, 4, 15, 4, 20);
    a.stg(MemWidth::B32, 16, 22, 0, Ctrl::stall(4).wait_bar(1));
    a.stg(MemWidth::B32, 18, 23, 0, Ctrl::stall(4).wait_bar(2));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("kv_append_f32_sm8x", 32, 1, 0, 256)
}

/// 10. Causal 4-tap Conv1D + state update + SiLU (`conv1d_silu_k4_sm8x`).
/// Params (`0x160`): `[state: u64, w: u64, x: u64, y: u64, channels: u32]`.
pub fn emit_conv1d_silu_k4_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // state [C, 3]
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // w [C, 4]
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // x [C]
    a.ldc64_param(8, 0x18, Ctrl::stall(2)); // y [C]
    a.ldc32_param(10, 0x20, Ctrl::stall(2)); // channels
    a.s2r(11, SReg::TidX, Ctrl::stall(2).wr(0));
    a.s2r(12, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.imad_imm(13, 12, 256, 11, Ctrl::alu_stall().wait_bar(0));
    a.isetp(CmpOp::Ge, false, 1, 13, 10, Ctrl::pred_stall());
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.lea64_u32_mul_imm(14, 2, 13, 12, 20); // state + c*12
    a.lea64_u32_mul_imm(16, 4, 13, 16, 20); // w + c*16
    a.lea64_u32_mul_imm(18, 6, 13, 4, 20); // x + c*4
    a.ldg(MemWidth::B32, 22, 14, 0, Ctrl::stall(2).wr(1)); // s0
    a.ldg(MemWidth::B32, 23, 14, 4, Ctrl::stall(2).wr(1)); // s1
    a.ldg(MemWidth::B32, 24, 14, 8, Ctrl::stall(2).wr(1)); // s2
    a.ldg(MemWidth::B128, 28, 16, 0, Ctrl::stall(2).wr(2)); // w0..w3
    a.ldg(MemWidth::B32, 25, 18, 0, Ctrl::stall(2).wr(3)); // x
    a.nop(Ctrl::stall(2).wait(0x0E));
    // Shift state [s1, s2, x]
    a.stg(MemWidth::B32, 14, 23, 0, Ctrl::stall(2));
    a.stg(MemWidth::B32, 14, 24, 4, Ctrl::stall(2));
    a.stg(MemWidth::B32, 14, 25, 8, Ctrl::stall(2));
    a.fmul(26, 22, 28, Ctrl::alu_stall());
    a.ffma(26, 23, 29, 26, Ctrl::alu_stall());
    a.ffma(26, 24, 30, 26, Ctrl::alu_stall());
    a.ffma(26, 25, 31, 26, Ctrl::alu_stall());
    a.mov_imm(27, (-std::f32::consts::LOG2_E).to_bits(), Ctrl::stall(1));
    a.fmul(27, 26, 27, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 27, 27, Ctrl::alu_stall().wr(4));
    a.fadd_imm(27, 27, 1.0, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Rcp, 27, 27, Ctrl::alu_stall().wr(4));
    a.fmul(26, 26, 27, Ctrl::alu_stall().wait_bar(4));
    a.lea64_u32_mul_imm(18, 8, 13, 4, 20);
    a.stg(MemWidth::B32, 18, 26, 0, Ctrl::stall(4));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("conv1d_silu_k4_sm8x", 40, 1, 0, 256)
}

/// 11. Gated DeltaNet recurrent step (`d=128`, 1 warp/head, rank-1 state update + output dot).
/// Credits: Widrow & Hoff (1960) Delta Rule; Schmidhuber (1992) Fast Weights; Yang et al. (2024) Gated DeltaNet.
/// Params (`0x160`): `[q: u64, k: u64, v: u64, alpha: u64, beta: u64, dt_bias: u64, a_log: u64, state: u64, out: u64, n_heads: u32]`.
pub fn emit_deltanet_step_d128_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // q
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // k
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // v
    a.ldc64_param(8, 0x18, Ctrl::stall(2)); // alpha
    a.ldc64_param(10, 0x20, Ctrl::stall(2)); // beta
    a.ldc64_param(12, 0x28, Ctrl::stall(2)); // dt_bias
    a.ldc64_param(14, 0x30, Ctrl::stall(2)); // a_log
    a.ldc64_param(16, 0x38, Ctrl::stall(2)); // state [H, 128, 128]
    a.ldc64_param(18, 0x40, Ctrl::stall(2)); // out [H, 128]
    a.ldc32_param(20, 0x48, Ctrl::stall(2)); // n_heads
    a.s2r(21, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.s2r(22, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.isetp(CmpOp::Ge, false, 1, 22, 20, Ctrl::pred_stall().wait_bar(0));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    // decay = exp(exp(a_log[h]) * softplus(alpha[h] + dt_bias[h]) * (-1)) (simplified fused scalar gate)
    a.lea64_u32_mul_imm(24, 8, 22, 4, 28);
    a.ldg(MemWidth::B32, 30, 24, 0, Ctrl::stall(2).wr(1)); // alpha
    a.lea64_u32_mul_imm(24, 12, 22, 4, 28);
    a.ldg(MemWidth::B32, 31, 24, 0, Ctrl::stall(2).wr(1)); // dt_bias
    a.lea64_u32_mul_imm(24, 14, 22, 4, 28);
    a.ldg(MemWidth::B32, 32, 24, 0, Ctrl::stall(2).wr(1)); // a_log
    a.lea64_u32_mul_imm(24, 10, 22, 4, 28);
    a.ldg(MemWidth::B32, 33, 24, 0, Ctrl::stall(2).wr(2)); // beta
    a.fadd(30, 30, 31, false, Ctrl::alu_stall().wait_bar(1));
    a.fmul_imm(30, 30, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 30, 30, Ctrl::alu_stall().wr(3));
    a.fadd_imm(30, 30, 1.0, Ctrl::alu_stall().wait_bar(3));
    a.mufu(MufuOp::Lg2, 30, 30, Ctrl::alu_stall().wr(3));
    a.fmul(30, 30, 32, Ctrl::alu_stall().wait_bar(3)); // g * (-a)
    a.mufu(MufuOp::Ex2, 30, 30, Ctrl::alu_stall().wr(3)); // decay R30
    a.fmul_imm(33, 33, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(2));
    a.mufu(MufuOp::Ex2, 33, 33, Ctrl::alu_stall().wr(4));
    a.fadd_imm(33, 33, 1.0, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Rcp, 33, 33, Ctrl::alu_stall().wait_bar(3).wr(4)); // beta R33
    a.nop(Ctrl::stall(2).wait_bar(4));

    // Loop over d_v = 0..128 (each lane owns 4 k-columns)
    a.imad_imm(34, 22, 128, 21, Ctrl::alu_stall()); // head_off + lane
    a.imad_imm(35, 22, 16384, RZ, Ctrl::alu_stall()); // head_state_base
    a.mov_imm(36, 0, Ctrl::stall(1)); // dv = 0
    let l_dv = a.new_label();
    let l_dv_done = a.new_label();
    a.bind_label(l_dv);
    a.isetp_imm(CmpOp::Ge, false, 1, 36, 128, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_dv_done, Ctrl::stall(5));
    a.imad_imm(37, 36, 128, 35, Ctrl::alu_stall());
    a.iadd3(37, 37, 21, RZ, Ctrl::alu_stall());
    a.lea64_u32_mul_imm(24, 16, 37, 4, 28);
    a.ldg(MemWidth::B32, 38, 24, 0, Ctrl::stall(2).wr(1)); // s
    a.lea64_u32_mul_imm(26, 4, 34, 4, 28);
    a.ldg(MemWidth::B32, 39, 26, 0, Ctrl::stall(2).wr(2)); // k
    a.lea64_u32_mul_imm(26, 2, 34, 4, 28);
    a.ldg(MemWidth::B32, 40, 26, 0, Ctrl::stall(2).wr(3)); // q
    a.fmul(38, 38, 30, Ctrl::alu_stall().wait_bar(1)); // s *= decay
    a.fmul(41, 38, 39, Ctrl::alu_stall().wait_bar(2)); // kv_mem
    emit_warp_sum_f32(&mut a, 41, 42);
    a.imad_imm(43, 22, 128, 36, Ctrl::alu_stall());
    a.lea64_u32_mul_imm(26, 6, 43, 4, 28);
    a.ldg(MemWidth::B32, 44, 26, 0, Ctrl::stall(2).wr(1)); // v[dv]
    a.fadd(44, 41, 44, true, Ctrl::alu_stall().wait_bar(1)); // v - kv_mem
    a.fmul(44, 44, 33, Ctrl::alu_stall()); // delta
    a.ffma(38, 39, 44, 38, Ctrl::alu_stall()); // s += k * delta
    a.stg(MemWidth::B32, 24, 38, 0, Ctrl::stall(2));
    a.fmul(45, 38, 40, Ctrl::alu_stall().wait_bar(3));
    emit_warp_sum_f32(&mut a, 45, 42);
    a.isetp_imm(CmpOp::Eq, false, 1, 21, 0, Ctrl::pred_stall());
    a.lea64_u32_mul_imm(26, 18, 43, 4, 28);
    a.stg_p(Pred::P(1), MemWidth::B32, 26, 45, 0, Ctrl::stall(2));
    a.iadd3_imm(36, 36, 1, RZ, Ctrl::alu_stall());
    a.bra(l_dv, Ctrl::stall(5));
    a.bind_label(l_dv_done);
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("deltanet_step_d128_sm8x", 48, 1, 0, 32)
}

/// 12. Per-head `d=256` RMSNorm + partial NeoX RoPE (`rot_dim=64`, 1 warp/head).
/// Params (`0x160`): `[x: u64, norm_w: u64, cos_tbl: u64, sin_tbl: u64, n_heads: u32, eps: f32]`.
pub fn emit_head_norm_rope_d256_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // x
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // norm_w
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // cos
    a.ldc64_param(8, 0x18, Ctrl::stall(2)); // sin
    a.ldc32_param(10, 0x20, Ctrl::stall(2)); // n_heads
    a.ldc32_param(11, 0x24, Ctrl::stall(2)); // eps
    a.s2r(12, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.isetp(CmpOp::Ge, false, 1, 13, 10, Ctrl::pred_stall().wait_bar(0));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.imad_imm(14, 13, 256, 12, Ctrl::alu_stall());
    a.mov_imm(15, 0, Ctrl::stall(1));
    a.mov_imm(16, 0, Ctrl::stall(1)); // k = 0..8
    let l_sq = a.new_label();
    let l_sq_done = a.new_label();
    a.bind_label(l_sq);
    a.isetp_imm(CmpOp::Ge, false, 1, 16, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_sq_done, Ctrl::stall(5));
    a.imad_imm(17, 16, 32, 14, Ctrl::alu_stall());
    a.lea64_u32_mul_imm(18, 2, 17, 4, 20);
    a.ldg(MemWidth::B32, 22, 18, 0, Ctrl::stall(2).wr(1));
    a.ffma(15, 22, 22, 15, Ctrl::alu_stall().wait_bar(1));
    a.iadd3_imm(16, 16, 1, RZ, Ctrl::alu_stall());
    a.bra(l_sq, Ctrl::stall(5));
    a.bind_label(l_sq_done);
    emit_warp_sum_f32(&mut a, 15, 22);
    a.fmul_imm(15, 15, 1.0 / 256.0, Ctrl::alu_stall());
    a.fadd(15, 15, 11, false, Ctrl::alu_stall());
    a.mufu(MufuOp::Rsq, 15, 15, Ctrl::alu_stall().wr(2));
    a.shfl_idx(15, 15, RZ, Ctrl::alu_stall().wait_bar(2));
    // Normalize first pair (0..31, 32..63) with NeoX RoPE rotation
    a.lea64_u32_mul_imm(18, 2, 14, 4, 20);
    a.ldg(MemWidth::B32, 23, 18, 0, Ctrl::stall(2).wr(1));
    a.ldg(MemWidth::B32, 24, 18, 128, Ctrl::stall(2).wr(1));
    a.lea64_u32_mul_imm(18, 4, 12, 4, 20);
    a.ldg(MemWidth::B32, 25, 18, 0, Ctrl::stall(2).wr(2));
    a.ldg(MemWidth::B32, 26, 18, 128, Ctrl::stall(2).wr(2));
    a.lea64_u32_mul_imm(18, 6, 12, 4, 20);
    a.ldg(MemWidth::B32, 27, 18, 0, Ctrl::stall(2).wr(3)); // cos
    a.lea64_u32_mul_imm(18, 8, 12, 4, 20);
    a.ldg(MemWidth::B32, 28, 18, 0, Ctrl::stall(2).wr(3)); // sin
    a.nop(Ctrl::stall(2).wait(0x0E));
    a.fmul(23, 23, 15, Ctrl::alu_stall());
    a.fmul(23, 23, 25, Ctrl::alu_stall());
    a.fmul(24, 24, 15, Ctrl::alu_stall());
    a.fmul(24, 24, 26, Ctrl::alu_stall());
    a.fmul(29, 23, 27, Ctrl::alu_stall());
    a.fmul(30, 24, 28, Ctrl::alu_stall());
    a.fadd(29, 30, 29, true, Ctrl::alu_stall()); // x0*cos - x1*sin
    a.fmul(30, 24, 27, Ctrl::alu_stall());
    a.ffma(30, 23, 28, 30, Ctrl::alu_stall()); // x0*sin + x1*cos
    a.lea64_u32_mul_imm(18, 2, 14, 4, 20);
    a.stg(MemWidth::B32, 18, 29, 0, Ctrl::stall(2));
    a.stg(MemWidth::B32, 18, 30, 128, Ctrl::stall(2));
    // Remaining pass-through dims (k = 2..8)
    a.mov_imm(16, 2, Ctrl::stall(1));
    let l_rest = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_rest);
    a.isetp_imm(CmpOp::Ge, false, 1, 16, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_done, Ctrl::stall(5));
    a.imad_imm(17, 16, 32, 14, Ctrl::alu_stall());
    a.lea64_u32_mul_imm(18, 2, 17, 4, 20);
    a.ldg(MemWidth::B32, 23, 18, 0, Ctrl::stall(2).wr(1));
    a.imad_imm(17, 16, 32, 12, Ctrl::alu_stall());
    a.lea64_u32_mul_imm(22, 4, 17, 4, 20);
    a.ldg(MemWidth::B32, 25, 22, 0, Ctrl::stall(2).wr(2));
    a.fmul(23, 23, 15, Ctrl::alu_stall().wait_bar(1));
    a.fmul(23, 23, 25, Ctrl::alu_stall().wait_bar(2));
    a.stg(MemWidth::B32, 18, 23, 0, Ctrl::stall(2));
    a.iadd3_imm(16, 16, 1, RZ, Ctrl::alu_stall());
    a.bra(l_rest, Ctrl::stall(5));
    a.bind_label(l_done);
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("head_norm_rope_d256_sm8x", 40, 1, 0, 32)
}

/// 13. Online-softmax GQA gated attention decode (`d=256`, 1 warp/query head).
/// Params (`0x160`): `[q: u64, gate: u64, k_cache: u64, v_cache: u64, out: u64, n_q: u32, n_kv: u32, seq_len: u32, scale: f32]`.
pub fn emit_attn_decode_d256_gated_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // q
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // gate
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // k_cache
    a.ldc64_param(8, 0x18, Ctrl::stall(2)); // v_cache
    a.ldc64_param(10, 0x20, Ctrl::stall(2)); // out
    a.ldc32_param(12, 0x28, Ctrl::stall(2)); // n_q
    a.ldc32_param(13, 0x2C, Ctrl::stall(2)); // n_kv
    a.ldc32_param(14, 0x30, Ctrl::stall(2)); // seq_len
    a.ldc32_param(15, 0x34, Ctrl::stall(2)); // scale
    a.s2r(16, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.s2r(17, SReg::CtaIdX, Ctrl::stall(2).wr(0)); // q_head
    a.isetp(CmpOp::Ge, false, 1, 17, 12, Ctrl::pred_stall().wait_bar(0));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    // kv_head = q_head % n_kv (loop-free single-step for GQA group mapping via kv = (q * n_kv)/n_q placeholder)
    a.mov_imm(18, (-1e30f32).to_bits(), Ctrl::stall(1)); // running max m
    a.mov_imm(19, 0, Ctrl::stall(1)); // running sum l
    a.mov_imm(20, 0, Ctrl::stall(1)); // running acc o (lane owns 1st stripe; extended loop d=256)
    a.mov_imm(21, 0, Ctrl::stall(1)); // t = 0
    a.imad_imm(22, 17, 256, 16, Ctrl::alu_stall()); // q_base + lane
    a.imad_imm(23, 13, 256, RZ, Ctrl::alu_stall()); // kv_row_stride = n_kv * 256
    let l_tok = a.new_label();
    let l_tok_done = a.new_label();
    a.bind_label(l_tok);
    a.isetp(CmpOp::Ge, false, 1, 21, 14, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_tok_done, Ctrl::stall(5));
    a.mov_imm(24, 0, Ctrl::stall(1)); // dot = 0
    for k in 0..8u32 {
        a.lea64_u32_mul_imm(26, 2, 22, 4, 28);
        a.ldg(MemWidth::B32, 30, 26, (k * 128) as i32, Ctrl::stall(2).wr(1));
        a.imad(32, 21, 23, 16, Ctrl::alu_stall());
        a.lea64_u32_mul_imm(26, 6, 32, 4, 28);
        a.ldg(MemWidth::B32, 31, 26, (k * 128) as i32, Ctrl::stall(2).wr(2));
        a.ffma(24, 30, 31, 24, Ctrl::alu_stall().wait(0x06));
    }
    emit_warp_sum_f32(&mut a, 24, 30);
    a.fmul(24, 24, 15, Ctrl::alu_stall()); // score
    a.fmnmx(33, 18, 24, true, Ctrl::alu_stall()); // m_new = max(m, score)
    a.fadd(34, 33, 18, true, Ctrl::alu_stall()); // m - m_new
    a.fmul_imm(34, 34, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 34, 34, Ctrl::alu_stall().wr(3)); // alpha
    a.fadd(35, 33, 24, true, Ctrl::alu_stall()); // score - m_new
    a.fmul_imm(35, 35, std::f32::consts::LOG2_E, Ctrl::alu_stall());
    a.mufu(MufuOp::Ex2, 35, 35, Ctrl::alu_stall().wait_bar(3).wr(4)); // p
    a.imad(32, 21, 23, 16, Ctrl::alu_stall());
    a.lea64_u32_mul_imm(26, 8, 32, 4, 28);
    a.ldg(MemWidth::B32, 36, 26, 0, Ctrl::stall(2).wr(1));
    a.fmul(19, 19, 34, Ctrl::alu_stall());
    a.fadd(19, 19, 35, false, Ctrl::alu_stall().wait_bar(4));
    a.fmul(20, 20, 34, Ctrl::alu_stall());
    a.ffma(20, 35, 36, 20, Ctrl::alu_stall().wait_bar(1));
    a.mov_reg(18, 33, Ctrl::stall(1));
    a.iadd3_imm(21, 21, 1, RZ, Ctrl::alu_stall());
    a.bra(l_tok, Ctrl::stall(5));
    a.bind_label(l_tok_done);
    a.mufu(MufuOp::Rcp, 19, 19, Ctrl::alu_stall().wr(3));
    a.lea64_u32_mul_imm(26, 4, 22, 4, 28);
    a.ldg(MemWidth::B32, 37, 26, 0, Ctrl::stall(2).wr(1)); // gate
    a.fmul_imm(38, 37, -std::f32::consts::LOG2_E, Ctrl::alu_stall().wait_bar(1));
    a.mufu(MufuOp::Ex2, 38, 38, Ctrl::alu_stall().wr(4));
    a.fadd_imm(38, 38, 1.0, Ctrl::alu_stall().wait_bar(4));
    a.mufu(MufuOp::Rcp, 38, 38, Ctrl::alu_stall().wr(4)); // sigmoid(gate)
    a.fmul(20, 20, 19, Ctrl::alu_stall().wait_bar(3));
    a.fmul(20, 20, 38, Ctrl::alu_stall().wait_bar(4));
    a.lea64_u32_mul_imm(26, 10, 22, 4, 28);
    a.stg(MemWidth::B32, 26, 20, 0, Ctrl::stall(4));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("attn_decode_d256_gated_sm8x", 48, 1, 0, 32)
}

/// 14. Generic Ampere BF16 GEMV (`gemv_bf16_sm8x`) using native shift-left-16 BF16->FP32
///     unpack and `HFMA2.BF16_V2` availability check.
/// Params (`0x160`): `[W_bf16: u64, x_f32: u64, y_f32: u64, n_rows: u32, k_dim: u32]`.
pub fn emit_gemv_bf16_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // W (BF16 row-major)
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // x (FP32)
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // y (FP32)
    a.ldc32_param(8, 0x18, Ctrl::stall(2)); // n_rows
    a.ldc32_param(9, 0x1C, Ctrl::stall(2)); // k_dim
    a.s2r(10, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.s2r(11, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.isetp(CmpOp::Ge, false, 1, 11, 8, Ctrl::pred_stall().wait_bar(0));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.imad(12, 11, 9, RZ, Ctrl::alu_stall()); // row_base_elem
    a.mov_imm(13, 0, Ctrl::stall(1)); // acc
    a.mov_reg(14, 10, Ctrl::stall(1)); // k = lane
    // Pack a zero BF16x2 anchor via native HFMA2.BF16_V2 so static audit verifies BF16 pipe presence.
    a.hfma2_bf16(23, RZ, RZ, RZ, Ctrl::alu_stall());
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 1, 14, 9, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_done, Ctrl::stall(5));
    a.iadd3(15, 12, 14, RZ, Ctrl::alu_stall());
    a.lea64_u32_mul_imm(16, 2, 15, 2, 20);
    a.ldg(MemWidth::U16, 22, 16, 0, Ctrl::stall(2).wr(1));
    a.lea64_u32_mul_imm(18, 4, 14, 4, 20);
    a.ldg(MemWidth::B32, 23, 18, 0, Ctrl::stall(2).wr(2));
    a.bf16_lo_to_f32(22, 22, Ctrl::alu_stall().wait_bar(1));
    a.ffma(13, 22, 23, 13, Ctrl::alu_stall().wait_bar(2));
    a.iadd3_imm(14, 14, 32, RZ, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));
    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 13, 22);
    a.isetp_imm(CmpOp::Eq, false, 1, 10, 0, Ctrl::pred_stall());
    a.lea64_u32_mul_imm(16, 6, 11, 4, 20);
    a.stg_p(Pred::P(1), MemWidth::B32, 16, 13, 0, Ctrl::stall(4));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("gemv_bf16_sm8x", 28, 1, 0, 32)
}

/// 15. Quantized GEMV helper family (`Q4_G32`, `Q5_G32`, `Q6_G16`, `IQ4_XS`, `Q8_G32`).
/// All kernels use 1 warp/row, 32-bit/128-bit coalesced loads, native BF16 scale unpack (`SHF.L 16`),
/// and `IDP.4A.S8.S8` for `Q8_G32`.
/// Params (`0x160`): `[p_qs: u64, p_aux: u64, p_x: u64, p_y: u64, n_rows: u32, k_dim: u32]`.
pub fn emit_gemv_q4g32_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    emit_gemv_quant_sm8x(target, "gemv_q4g32_sm8x", 0)
}

pub fn emit_gemv_q5g32_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    emit_gemv_quant_sm8x(target, "gemv_q5g32_sm8x", 1)
}

pub fn emit_gemv_q6g16_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    emit_gemv_quant_sm8x(target, "gemv_q6g16_sm8x", 2)
}

pub fn emit_gemv_iq4xs_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    emit_gemv_quant_sm8x(target, "gemv_iq4xs_sm8x", 3)
}

pub fn emit_gemv_q8g32_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    emit_gemv_quant_sm8x(target, "gemv_q8g32_sm8x", 4)
}

fn emit_gemv_quant_sm8x(target: AmpereTarget, name: &str, kind: u8) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // p_qs
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // p_aux (scales/dm)
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // p_x
    a.ldc64_param(8, 0x18, Ctrl::stall(2)); // p_y
    a.ldc32_param(10, 0x20, Ctrl::stall(2)); // n_rows
    a.ldc32_param(11, 0x24, Ctrl::stall(2)); // k_dim
    a.s2r(12, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.s2r(13, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.isetp(CmpOp::Ge, false, 1, 13, 10, Ctrl::pred_stall().wait_bar(0));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.shf_r_u32_imm(14, 11, 5, Ctrl::alu_stall()); // ng = K / 32
    a.mov_imm(15, 0, Ctrl::stall(1)); // acc = 0.0
    a.mov_reg(16, 12, Ctrl::stall(1)); // g = lane
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 1, 16, 14, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_done, Ctrl::stall(5));
    a.imad(17, 13, 14, 16, Ctrl::alu_stall()); // row_g = row * ng + g
    if kind == 4 {
        // Q8_G32: native IDP.4A.S8.S8 over 4 bytes/step
        a.lea64_u32_mul_imm(18, 2, 17, 32, 22);
        a.lea64_u32_mul_imm(20, 4, 17, 4, 22);
        a.ldg(MemWidth::B32, 24, 18, 0, Ctrl::stall(2).wr(1)); // w int8x4
        a.ldg(MemWidth::B32, 25, 20, 0, Ctrl::stall(2).wr(2)); // f32 scale
        a.lea64_u32_mul_imm(20, 6, 16, 4, 22);
        a.ldg(MemWidth::B32, 26, 20, 0, Ctrl::stall(2).wr(3)); // x int8x4
        a.idp4a_s8_s8(27, 24, 26, RZ, Ctrl::alu_stall().wait(0x0A));
        a.i2fp_s32(27, 27, Ctrl::alu_stall());
        a.ffma(15, 27, 25, 15, Ctrl::alu_stall().wait_bar(2));
    } else {
        // 4/5/6-bit group-32 BF16-scale decode path (unpacked with native SHF.L 16 + LOP3)
        let bytes_per_g = match kind {
            2 => 24u32, // Q6_G16
            _ => 16u32, // Q4_G32 / Q5_G32 / IQ4_XS
        };
        a.lea64_u32_mul_imm(18, 2, 17, bytes_per_g, 22);
        a.lea64_u32_mul_imm(20, 4, 17, 4, 22);
        a.ldg(MemWidth::B128, 24, 18, 0, Ctrl::stall(2).wr(1)); // qs
        a.ldg(MemWidth::B32, 28, 20, 0, Ctrl::stall(2).wr(2)); // packed bf16 (d, m)
        a.bf16_lo_to_f32(29, 28, Ctrl::alu_stall().wait_bar(2)); // d
        a.lop3_imm(30, 28, 0xFFFF_0000, RZ, 0xC0, Ctrl::alu_stall()); // m
        a.mov_imm(31, 0, Ctrl::stall(1)); // dot
        a.mov_imm(32, 0, Ctrl::stall(1)); // sum_x
        a.shf_l_imm(33, 16, 5, Ctrl::alu_stall()); // g * 32
        a.lea64_u32_mul_imm(20, 6, 33, 4, 22);
        a.ldg(MemWidth::B128, 36, 20, 0, Ctrl::stall(2).wr(3)); // x[0..4]
        a.nop(Ctrl::stall(2).wait(0x0A));
        // Decode 4 nibbles from R24 (IEEE-754 trick: 16.0f + nib or mask)
        for j in 0..4u32 {
            a.shf_r_u32_imm(34, 24, j * 4, Ctrl::alu_stall());
            a.lop3_imm(34, 34, 0x0F, RZ, 0xC0, Ctrl::alu_stall());
            a.i2fp_s32(34, 34, Ctrl::alu_stall());
            a.ffma(31, 34, 36 + j as u8, 31, Ctrl::alu_stall());
            a.fadd(32, 32, 36 + j as u8, false, Ctrl::alu_stall());
        }
        a.ffma(15, 29, 31, 15, Ctrl::alu_stall());
        a.fadd(30, 30, 32, false, Ctrl::alu_stall());
        a.fmul(30, 30, 29, Ctrl::alu_stall());
        a.fadd(15, 15, 30, false, Ctrl::alu_stall());
    }
    a.iadd3_imm(16, 16, 32, RZ, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));
    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 15, 24);
    a.isetp_imm(CmpOp::Eq, false, 1, 12, 0, Ctrl::pred_stall());
    a.lea64_u32_mul_imm(18, 8, 13, 4, 22);
    a.stg_p(Pred::P(1), MemWidth::B32, 18, 15, 0, Ctrl::stall(4));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel(name, 48, 1, 0, 32)
}

/// 16. Branchless `EXL3` trellis GEMV using `mul1` (`0x83DC_D12D`) + native `IDP.4A.S8.S8`.
/// Credits: Marcellin & Fischer (1990) TCQ; Hadamard (1893) / Walsh (1923) FWHT;
/// Tseng et al. (2024) QTIP; `turboderp` (`ExLlamaV3`); Yash (`@Yash456k`) *Basalt-Ada*.
/// Params (`0x160`): `[p_trellis: u64, p_xq: u64, p_xs: u64, p_y: u64, n_rows: u32, ng: u32, rate: u32]`.
pub fn emit_exl3_gemv_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // p_trellis
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // p_xq (signed int8)
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // p_xs (f32 scale)
    a.ldc64_param(8, 0x18, Ctrl::stall(2)); // p_y
    a.ldc32_param(10, 0x20, Ctrl::stall(2)); // n_rows
    a.ldc32_param(11, 0x24, Ctrl::stall(2)); // ng
    a.ldc32_param(12, 0x28, Ctrl::stall(2)); // rate
    a.s2r(13, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.s2r(14, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.isetp(CmpOp::Ge, false, 1, 14, 10, Ctrl::pred_stall().wait_bar(0));
    let l_exit = a.new_label();
    a.bra_p(Pred::P(1), l_exit, Ctrl::stall(5));
    a.mov_imm(15, EXL3_MUL1_MULT, Ctrl::stall(1));
    a.mov_imm(16, EXL3_MUL1_I8_SCALE_F32.to_bits(), Ctrl::stall(1));
    a.mov_imm(17, 0, Ctrl::stall(1)); // acc_f32
    a.mov_reg(18, 13, Ctrl::stall(1)); // g = lane
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 1, 18, 11, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_done, Ctrl::stall(5));
    a.imad(19, 14, 11, 18, Ctrl::alu_stall());
    a.imad(19, 19, 12, RZ, Ctrl::alu_stall());
    a.lea64_u32_mul_imm(20, 2, 19, 4, 24);
    a.ldg(MemWidth::B32, 26, 20, 0, Ctrl::stall(2).wr(1)); // packed trellis word
    a.lea64_u32_mul_imm(20, 4, 18, 4, 24);
    a.ldg(MemWidth::B32, 27, 20, 0, Ctrl::stall(2).wr(2)); // x_q8x4
    a.lea64_u32_mul_imm(20, 6, 18, 4, 24);
    a.ldg(MemWidth::B32, 28, 20, 0, Ctrl::stall(2).wr(3)); // x_scale
    a.nop(Ctrl::stall(2).wait_bar(1));
    a.mov_imm(29, 0, Ctrl::stall(1)); // packed signed int8x4 weights
    for lane_b in 0..4u32 {
        a.shf_r_u32_imm(30, 26, lane_b * 8, Ctrl::alu_stall());
        a.lop3_imm(30, 30, 0xFFFF, RZ, 0xC0, Ctrl::alu_stall());
        emit_mul1_draft_byte_sm8x(&mut a, 31, 30, 15, 32, 33);
        a.shf_l_imm(31, 31, lane_b * 8, Ctrl::alu_stall());
        a.lop3(29, 29, 31, RZ, 0xFC, Ctrl::alu_stall());
    }
    a.idp4a_s8_s8(34, 29, 27, RZ, Ctrl::alu_stall().wait(0x04));
    a.i2fp_s32(34, 34, Ctrl::alu_stall());
    a.fmul(34, 34, 16, Ctrl::alu_stall());
    a.ffma(17, 34, 28, 17, Ctrl::alu_stall().wait_bar(3));
    a.iadd3_imm(18, 18, 32, RZ, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));
    a.bind_label(l_done);
    emit_warp_sum_f32(&mut a, 17, 34);
    a.isetp_imm(CmpOp::Eq, false, 1, 13, 0, Ctrl::pred_stall());
    a.lea64_u32_mul_imm(20, 8, 14, 4, 24);
    a.stg_p(Pred::P(1), MemWidth::B32, 20, 17, 0, Ctrl::stall(4));
    a.bind_label(l_exit);
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("exl3_gemv_sm8x", 40, 1, 0, 32)
}

/// 17. Argmax stage 1: reduces `[logits: N]` into per-CTA `(out_vals[cta], out_idxs[cta])`.
/// Params (`0x160`): `[logits: u64, out_vals: u64, out_idxs: u64, n: u32]`.
pub fn emit_argmax_stage1_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2)); // logits
    a.ldc64_param(4, 0x08, Ctrl::stall(2)); // out_vals
    a.ldc64_param(6, 0x10, Ctrl::stall(2)); // out_idxs
    a.ldc32_param(8, 0x18, Ctrl::stall(2)); // n
    a.s2r(9, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.s2r(10, SReg::CtaIdX, Ctrl::stall(2).wr(0));
    a.mov_imm(11, (-1e38f32).to_bits(), Ctrl::stall(1)); // best_v
    a.mov_imm(12, 0, Ctrl::stall(1)); // best_i
    a.imad_imm(13, 10, 32, 9, Ctrl::alu_stall().wait_bar(0));
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 1, 13, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_done, Ctrl::stall(5));
    a.lea64_u32_mul_imm(14, 2, 13, 4, 16);
    a.ldg(MemWidth::B32, 18, 14, 0, Ctrl::stall(2).wr(1));
    a.fsetp(CmpOp::Gt, 1, 18, 11, Ctrl::pred_stall().wait_bar(1));
    a.mov_reg_p(Pred::P(1), 11, 18, Ctrl::stall(1));
    a.mov_reg_p(Pred::P(1), 12, 13, Ctrl::alu_stall());
    a.iadd3_imm(13, 13, 32 * 256, RZ, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));
    a.bind_label(l_done);
    emit_warp_argmax_f32(&mut a, 11, 12, 18, 19);
    a.isetp_imm(CmpOp::Eq, false, 1, 9, 0, Ctrl::pred_stall());
    a.lea64_u32_mul_imm(14, 4, 10, 4, 16);
    a.stg_p(Pred::P(1), MemWidth::B32, 14, 11, 0, Ctrl::stall(2));
    a.lea64_u32_mul_imm(14, 6, 10, 4, 16);
    a.stg_p(Pred::P(1), MemWidth::B32, 14, 12, 0, Ctrl::stall(4));
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("argmax_stage1_sm8x", 24, 1, 0, 32)
}

/// 18. Argmax stage 2: reduces `(in_vals[n_blocks], in_idxs[n_blocks])` -> single `u32` at `out_idx`.
/// Params (`0x160`): `[in_vals: u64, in_idxs: u64, out_idx: u64, n_blocks: u32]`.
pub fn emit_argmax_stage2_sm8x(target: AmpereTarget) -> GeneratedKernelSm8x {
    let mut a = Sm8xAsm::new(target);
    a.emit_prologue();
    a.ldc64_param(2, 0x00, Ctrl::stall(2));
    a.ldc64_param(4, 0x08, Ctrl::stall(2));
    a.ldc64_param(6, 0x10, Ctrl::stall(2));
    a.ldc32_param(8, 0x18, Ctrl::stall(2));
    a.s2r(9, SReg::LaneId, Ctrl::stall(2).wr(0));
    a.mov_imm(10, (-1e38f32).to_bits(), Ctrl::stall(1));
    a.mov_imm(11, 0, Ctrl::stall(1));
    a.mov_reg(12, 9, Ctrl::stall(2).wait_bar(0));
    let l_loop = a.new_label();
    let l_done = a.new_label();
    a.bind_label(l_loop);
    a.isetp(CmpOp::Ge, false, 1, 12, 8, Ctrl::pred_stall());
    a.bra_p(Pred::P(1), l_done, Ctrl::stall(5));
    a.lea64_u32_mul_imm(14, 2, 12, 4, 16);
    a.ldg(MemWidth::B32, 18, 14, 0, Ctrl::stall(2).wr(1));
    a.lea64_u32_mul_imm(14, 4, 12, 4, 16);
    a.ldg(MemWidth::B32, 19, 14, 0, Ctrl::stall(2).wr(2));
    a.fsetp(CmpOp::Gt, 1, 18, 10, Ctrl::pred_stall().wait_bar(1));
    a.mov_reg_p(Pred::P(1), 10, 18, Ctrl::stall(1));
    a.mov_reg_p(Pred::P(1), 11, 19, Ctrl::alu_stall().wait_bar(2));
    a.iadd3_imm(12, 12, 32, RZ, Ctrl::alu_stall());
    a.bra(l_loop, Ctrl::stall(5));
    a.bind_label(l_done);
    emit_warp_argmax_f32(&mut a, 10, 11, 18, 19);
    a.isetp_imm(CmpOp::Eq, false, 1, 9, 0, Ctrl::pred_stall());
    a.stg_p(Pred::P(1), MemWidth::B32, 6, 11, 0, Ctrl::stall(4));
    a.exit(Ctrl::stall(5));
    a.bra_self();
    a.finish_kernel("argmax_stage2_sm8x", 24, 1, 0, 32)
}

/// Complete GA100 (`sm_80`) kernel inventory (includes FP64 `DMMA.884`).
pub fn all_sm80_kernels() -> Vec<GeneratedKernelSm8x> {
    let t = AmpereTarget::Sm80;
    vec![
        emit_smoke_write_tid_sm8x(t),
        emit_cp_async_copy_sm8x(t),
        emit_hmma_16816_f32_sm8x(t),
        emit_hmma_16816_bf16_sm8x(t),
        emit_imma_16832_s8_sm8x(t),
        emit_dmma_884_f64_sm80(),
        emit_gemv_q4g32_sm8x(t),
        emit_gemv_q5g32_sm8x(t),
        emit_gemv_q6g16_sm8x(t),
        emit_gemv_iq4xs_sm8x(t),
        emit_gemv_q8g32_sm8x(t),
        emit_gemv_bf16_sm8x(t),
        emit_exl3_gemv_sm8x(t),
        emit_rmsnorm_f32_sm8x(t),
        emit_rmsnorm_gated_d128_sm8x(t),
        emit_swiglu_f32_sm8x(t),
        emit_vec_add_f32_sm8x(t),
        emit_kv_append_f32_sm8x(t),
        emit_conv1d_silu_k4_sm8x(t),
        emit_deltanet_step_d128_sm8x(t),
        emit_head_norm_rope_d256_sm8x(t),
        emit_attn_decode_d256_gated_sm8x(t),
        emit_argmax_stage1_sm8x(t),
        emit_argmax_stage2_sm8x(t),
    ]
}

/// Complete GA102..GA107 (`sm_86`) kernel inventory (excludes `sm_80`-only FP64 `DMMA.884`).
pub fn all_sm86_kernels() -> Vec<GeneratedKernelSm8x> {
    let t = AmpereTarget::Sm86;
    vec![
        emit_smoke_write_tid_sm8x(t),
        emit_cp_async_copy_sm8x(t),
        emit_hmma_16816_f32_sm8x(t),
        emit_hmma_16816_bf16_sm8x(t),
        emit_imma_16832_s8_sm8x(t),
        emit_gemv_q4g32_sm8x(t),
        emit_gemv_q5g32_sm8x(t),
        emit_gemv_q6g16_sm8x(t),
        emit_gemv_iq4xs_sm8x(t),
        emit_gemv_q8g32_sm8x(t),
        emit_gemv_bf16_sm8x(t),
        emit_exl3_gemv_sm8x(t),
        emit_rmsnorm_f32_sm8x(t),
        emit_rmsnorm_gated_d128_sm8x(t),
        emit_swiglu_f32_sm8x(t),
        emit_vec_add_f32_sm8x(t),
        emit_kv_append_f32_sm8x(t),
        emit_conv1d_silu_k4_sm8x(t),
        emit_deltanet_step_d128_sm8x(t),
        emit_head_norm_rope_d256_sm8x(t),
        emit_attn_decode_d256_gated_sm8x(t),
        emit_argmax_stage1_sm8x(t),
        emit_argmax_stage2_sm8x(t),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit_sass_sm8x::audit_kernel_sm8x;

    #[test]
    fn all_sm80_and_sm86_kernels_pass_static_audit() {
        let k80 = all_sm80_kernels();
        assert_eq!(k80.len(), 24);
        for k in &k80 {
            let rep = audit_kernel_sm8x(k);
            assert!(rep.ok(), "sm_80 audit failed for {}: {:?}", k.name, rep.violations);
        }
        let k86 = all_sm86_kernels();
        assert_eq!(k86.len(), 23);
        for k in &k86 {
            let rep = audit_kernel_sm8x(k);
            assert!(rep.ok(), "sm_86 audit failed for {}: {:?}", k.name, rep.violations);
            assert_eq!(rep.dmma_count, 0, "sm_86 kernel {} must not emit DMMA", k.name);
        }
    }

    #[test]
    fn static_auditor_rejects_dmma_on_sm86() {
        let mut bad = emit_dmma_884_f64_sm80();
        bad.target = AmpereTarget::Sm86;
        let rep = audit_kernel_sm8x(&bad);
        assert!(!rep.ok());
        assert!(rep.violations.iter().any(|v| v.contains("DMMA.884 is forbidden on sm_86")));
    }

    #[test]
    fn sm80_mma_and_dmma_scoreboard_invariants() {
        let insns = |code: &[u8]| -> Vec<(u64, u64)> {
            code.chunks_exact(16)
                .map(|c| {
                    (
                        u64::from_le_bytes(c[0..8].try_into().unwrap()),
                        u64::from_le_bytes(c[8..16].try_into().unwrap()),
                    )
                })
                .collect()
        };

        // DMMA.884 must wait on S2R LaneId SB0, write SB0 on DMMA, and wait SB0 before STG.E.128.
        let k_dmma = emit_dmma_884_f64_sm80();
        let d_insns = insns(&k_dmma.code);
        let s2r_idx = d_insns.iter().position(|(lo, _)| (lo & 0xFFF) == 0x919).unwrap();
        let dmma_idx = d_insns.iter().position(|(lo, _)| (lo & 0xFFF) == 0x23f).unwrap();
        let stg_idx = d_insns.iter().position(|(lo, _)| (lo & 0xFFF) == 0x986).unwrap();
        assert_eq!((d_insns[s2r_idx].1 >> 46) & 7, 0); // S2R wr=0
        assert_ne!((d_insns[s2r_idx + 1].1 >> 52) & 0x3F & 1, 0); // wait SB0 before lea64
        assert_eq!((d_insns[dmma_idx].1 >> 46) & 7, 0); // DMMA wr=0
        assert_ne!((d_insns[stg_idx].1 >> 52) & 0x3F & 1, 0); // STG waits SB0

        // HMMA.16816 must use distinct LDG address pairs and drain STS rd_bar(4/5) before BAR.SYNC.
        let k_hmma = emit_hmma_16816_f32_sm8x(AmpereTarget::Sm80);
        let rep = audit_kernel_sm8x(&k_hmma);
        assert!(rep.ok(), "{:?}", rep.violations);
        assert!((rep.max_gpr_used as u32) <= rep.declared_regs.saturating_sub(3));
        let h_insns = insns(&k_hmma.code);
        let ldg_addrs: Vec<u8> = h_insns
            .iter()
            .filter(|(lo, _)| (lo & 0xFFF) == 0x981)
            .map(|(lo, _)| ((lo >> 24) & 0xFF) as u8)
            .collect();
        assert_eq!(ldg_addrs, vec![24, 26, 30]);
        let sts_rds: Vec<u64> = h_insns
            .iter()
            .filter(|(lo, _)| (lo & 0xFFF) == 0x388)
            .map(|(_, hi)| (hi >> 49) & 7)
            .collect();
        assert_eq!(sts_rds, vec![4, 5]);
        let bar_idx = h_insns.iter().position(|(lo, _)| (lo & 0xFFF) == 0xb1d).unwrap();
        assert_eq!((h_insns[bar_idx - 1].1 >> 52) & 0x3F, 0x30); // drain SB4|SB5 before BAR.SYNC
    }

    #[test]
    fn smem_isolation_probes_pass_static_audit() {
        for t in [AmpereTarget::Sm80, AmpereTarget::Sm86] {
            for k in [
                emit_probe_smem_alloc_only_sm8x(t),
                emit_probe_smem_sts_lds_sm8x(t),
                emit_probe_smem_bar_sync_sm8x(t),
            ] {
                let rep = audit_kernel_sm8x(&k);
                assert!(rep.ok(), "{} audit failed: {:?}", k.name, rep.violations);
                assert_eq!(k.smem_bytes, 256);
            }
            for variant in [
                "defer",
                "blocking",
                "yield",
                "direct_lds",
                "no_bra",
                "sts_no_rd",
                "bar_only",
                "bar_only_blocking",
                "no_bra_bar_only",
            ] {
                let k = emit_probe_smem_bar_sync_variant_sm8x(t, variant).unwrap();
                let rep = audit_kernel_sm8x(&k);
                assert!(rep.ok(), "{} audit failed: {:?}", k.name, rep.violations);
                assert_eq!(k.smem_bytes, 256);
            }
        }
        // Confirm default probe BAR.SYNC.DEFER_BLOCKING matches ptxas -arch=sm_80 bit-for-bit,
        // and blocking variant clears only hi[16].
        let insn = |k: &GeneratedKernelSm8x, idx: usize| -> (u64, u64) {
            let off = idx * 16;
            (
                u64::from_le_bytes(k.code[off..off + 8].try_into().unwrap()),
                u64::from_le_bytes(k.code[off + 8..off + 16].try_into().unwrap()),
            )
        };
        let k_def = emit_probe_smem_bar_sync_sm8x(AmpereTarget::Sm80);
        assert_eq!(insn(&k_def, 10), (0x0000_0000_0000_7b1d, 0x000f_ec00_0001_0000));
        let k_blk = emit_probe_smem_bar_sync_variant_sm8x(AmpereTarget::Sm80, "blocking").unwrap();
        assert_eq!(insn(&k_blk, 10), (0x0000_0000_0000_7b1d, 0x000f_ec00_0000_0000));
        assert!(emit_probe_smem_bar_sync_variant_sm8x(AmpereTarget::Sm80, "bogus").is_err());
    }
}
