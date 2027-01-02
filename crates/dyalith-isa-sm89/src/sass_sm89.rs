//! Pure-Rust 128-bit NVIDIA Ada Lovelace (`sm_89` / AD10x) SASS instruction assembler.
//!
//! Verification status: statically-audited + nvdisasm-verified (awaiting live silicon).
//! Every instruction encoding is verified offline with `nvdisasm` (`CUDA 12.9`, `SM89`)
//! against CPU-only `ptxas -arch=sm_89` reference output. Dyalith has zero runtime
//! dependency on CUDA, `libcuda.so`, or `ptxas`.
//!
//! Key `sm_89` ABI differences from Blackwell `sm_120a`:
//! - Parameter base offset is `c[0x0][0x160]` (not `0x380`).
//! - Stack pointer comes from `c[0x0][0x28]` via `IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]`.
//! - 64-bit integer addition uses `IADD3` carry-out + `IADD3.X` / `IMAD.X` (no `IADD.64`).
//! - `LDG.E` / `STG.E` / `LDGSTS` use flat `[R.64 + off]` with default `URZ` (`0x3F`).
//! - `BRA` encodes a signed 50-bit **byte** offset relative to `PC + 16` (not `>> 2`).
//! - Native FP8 Tensor Cores use `QMMA.16832.F32.{E4M3,E5M2}.{E4M3,E5M2}` (`op12 = 0x27a`).
//!
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero `unsafe`.

#![allow(dead_code)]

/// Zero register (`RZ`) in 8-bit GPR operand fields.
pub const RZ: u8 = 255;
/// Uniform zero register (`URZ`) in 6-bit UR operand fields.
pub const URZ: u8 = 63;

/// Parameter base offset inside Ada Lovelace `sm_89` Constant Buffer 0 (`c[0x0][0x160+]`).
pub const SM89_CBUF0_PARAM_BASE: u32 = 0x160;
/// Stack pointer initial value offset (`c[0x0][0x28]`).
pub const SM89_CBUF0_SP_OFF: u32 = 0x28;

/// A compiled pure-Rust Ada Lovelace `sm_89` SASS kernel for `QmdV03_00` or `.cubin` export.
#[derive(Clone, Debug)]
pub struct GeneratedKernelSm89 {
    pub name: String,
    pub code: Vec<u8>,
    pub regs: u32,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub block_x: u32,
}

/// 4-bit instruction guard predicate (`lo[15:12]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pred {
    Pt,
    P(u8),
    NotP(u8),
}

impl Pred {
    #[inline]
    pub const fn encode(self) -> u64 {
        match self {
            Pred::Pt => 7,
            Pred::P(p) => {
                assert!(p < 7);
                p as u64
            }
            Pred::NotP(p) => {
                assert!(p < 7);
                (8 + p) as u64
            }
        }
    }
}

/// 23-bit scheduling control word packed into `hi[63:41]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ctrl {
    pub stall: u8,
    pub yield_hint: bool,
    pub wr_bar: u8,
    pub rd_bar: u8,
    pub wait_mask: u8,
    pub reuse: u8,
}

impl Ctrl {
    #[inline]
    pub const fn stall(stall: u8) -> Self {
        Self {
            stall: stall & 0xF,
            yield_hint: false,
            wr_bar: 7,
            rd_bar: 7,
            wait_mask: 0,
            reuse: 0,
        }
    }

    #[inline]
    pub const fn pred_stall() -> Self {
        Self::stall(13).with_yield()
    }

    #[inline]
    pub const fn addr_stall() -> Self {
        Self::stall(10)
    }

    #[inline]
    pub const fn alu_stall() -> Self {
        Self::stall(6)
    }

    #[inline]
    pub const fn with_yield(mut self) -> Self {
        self.yield_hint = true;
        self
    }

    #[inline]
    pub const fn wr(mut self, bar: u8) -> Self {
        assert!(bar < 6);
        self.wr_bar = bar;
        self
    }

    #[inline]
    pub const fn rd(mut self, bar: u8) -> Self {
        assert!(bar < 6);
        self.rd_bar = bar;
        self
    }

    #[inline]
    pub const fn wait(mut self, mask: u8) -> Self {
        self.wait_mask = mask & 0x3F;
        self
    }

    #[inline]
    pub const fn wait_bar(self, bar: u8) -> Self {
        assert!(bar < 6);
        self.wait(self.wait_mask | (1u8 << bar))
    }

    #[inline]
    pub const fn reuse(mut self, mask: u8) -> Self {
        self.reuse = mask & 0xF;
        self
    }

    #[inline]
    pub const fn encode_hi(self) -> u64 {
        let mut s = self.stall & 0xF;
        if !self.yield_hint && s == 15 {
            s = 14;
        }
        let mut w = 0u64;
        w |= (s as u64) << 41;
        if !self.yield_hint {
            w |= 1u64 << 45;
        }
        w |= ((self.wr_bar & 0x7) as u64) << 46;
        w |= ((self.rd_bar & 0x7) as u64) << 49;
        w |= ((self.wait_mask & 0x3F) as u64) << 52;
        w |= ((self.reuse & 0xF) as u64) << 58;
        w
    }
}

/// Hardware special registers read by `S2R`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SReg {
    LaneId = 0x00,
    TidX = 0x21,
    TidY = 0x22,
    TidZ = 0x23,
    CtaIdX = 0x25,
    CtaIdY = 0x26,
    CtaIdZ = 0x27,
}

/// Integer and floating-point comparison mode for `ISETP` and `FSETP`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CmpOp {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
}

/// Memory transfer width for `LDG.E`, `STG.E`, `LDS`, and `STS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemWidth {
    U8,
    S8,
    U16,
    B32,
    B64,
    B128,
}

/// Async global-to-shared copy mode for `LDGSTS` (`cp.async`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LdgstsWidth {
    /// `LDGSTS.E` (4 bytes, cache-all).
    B32,
    /// `LDGSTS.E.64` (8 bytes, cache-all).
    B64,
    /// `LDGSTS.E.128` (16 bytes, cache-all).
    B128,
    /// `LDGSTS.E.BYPASS.128` (16 bytes, `cp.async.cg`, bypass L1).
    BypassB128,
}

/// Multi-function unit transcendental opcodes for `MUFU`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MufuOp {
    Cos = 0x0000,
    Sin = 0x0400,
    Ex2 = 0x0800,
    Lg2 = 0x0C00,
    Rcp = 0x1000,
    Rsq = 0x1400,
}

/// `LDSM` warp matrix shared-memory load mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LdsmMode {
    M88x2,
    M88x4,
    Mt88x2,
    Mt88x4,
}

/// Sign mode for `IDP.4A.<A>.<B>` 4-way 8-bit integer dot product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Idp4aMode {
    U8U8 = 0x0000,
    S8U8 = 0x0200,
    U8S8 = 0x0400,
    S8S8 = 0x0600,
}

/// FP8 format pair for Ada Lovelace `QMMA.16832.F32.<A>.<B>` Tensor Cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum QmmaFp8Fmt {
    E4m3E4m3 = 0x2c00,
    E5m2E4m3 = 0x6c00,
    E4m3E5m2 = 0xac00,
    E5m2E5m2 = 0xec00,
}

/// Native 128-bit Ada Lovelace (`sm_89`) SASS assembler with symbolic branch resolution.
pub struct Sm89Asm {
    insns: Vec<(u64, u64)>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize)>,
}

impl Default for Sm89Asm {
    fn default() -> Self {
        Self::new()
    }
}

impl Sm89Asm {
    pub fn new() -> Self {
        Self {
            insns: Vec::with_capacity(256),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    #[inline]
    pub fn pc(&self) -> usize {
        self.insns.len()
    }

    #[inline]
    pub fn emit_raw(&mut self, lo: u64, hi: u64) {
        self.insns.push((lo, hi));
    }

    #[inline]
    fn pred_op(pred: Pred, op12: u64) -> u64 {
        (pred.encode() << 12) | (op12 & 0xFFF)
    }

    pub fn new_label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }

    pub fn bind_label(&mut self, label: usize) {
        assert!(self.labels[label].is_none(), "label {label} already bound");
        self.labels[label] = Some(self.insns.len());
    }

    /// Standard `sm_89` prologue: initialize `R1` stack pointer from `c[0x0][0x28]`.
    pub fn emit_prologue(&mut self) {
        self.imad_mov_cbuf(1, SM89_CBUF0_SP_OFF, Ctrl::stall(2));
    }

    /// `IMAD.MOV.U32 Rd, RZ, RZ, c[0x0][off]` (32-bit constant load emitted by `ptxas -arch=sm_89`).
    pub fn imad_mov_cbuf(&mut self, rd: u8, cbuf0_off: u32, ctrl: Ctrl) {
        assert!(cbuf0_off & 3 == 0 && cbuf0_off < 0x1_0000);
        let lo = Self::pred_op(Pred::Pt, 0x624)
            | ((rd as u64) << 16)
            | (0xFFu64 << 24)
            | ((cbuf0_off as u64) << 38);
        let hi = ctrl.encode_hi() | 0x078e_00ff;
        self.emit_raw(lo, hi);
    }

    /// `LDC Rd, c[0x0][off]` (32-bit constant load, `off` must be 4-byte aligned).
    pub fn ldc(&mut self, rd: u8, cbuf0_off: u32, ctrl: Ctrl) {
        assert!(cbuf0_off & 3 == 0 && cbuf0_off < 0x1_0000);
        let lo = Self::pred_op(Pred::Pt, 0xb82)
            | ((rd as u64) << 16)
            | (0xFFu64 << 24)
            | ((cbuf0_off as u64) << 38);
        let hi = ctrl.encode_hi() | 0x0000_0800;
        self.emit_raw(lo, hi);
    }

    /// `LDC.64 Rd, c[0x0][off]` (64-bit constant load into even pair `(Rd, Rd+1)`).
    pub fn ldc64(&mut self, rd: u8, cbuf0_off: u32, ctrl: Ctrl) {
        assert!(rd & 1 == 0, "LDC.64 requires even destination register R{rd}");
        assert!(cbuf0_off & 7 == 0 && cbuf0_off < 0x1_0000);
        let lo = Self::pred_op(Pred::Pt, 0xb82)
            | ((rd as u64) << 16)
            | (0xFFu64 << 24)
            | ((cbuf0_off as u64) << 38);
        let hi = ctrl.encode_hi() | 0x0000_0a00;
        self.emit_raw(lo, hi);
    }

    /// `ULDC.64 URd, c[0x0][off]` (64-bit uniform constant load into even UR pair).
    pub fn uldc64(&mut self, urd: u8, cbuf0_off: u32, ctrl: Ctrl) {
        assert!(urd < 62 && urd & 1 == 0, "ULDC.64 requires even UR < 62");
        assert!(cbuf0_off & 7 == 0 && cbuf0_off < 0x1_0000);
        let lo = Self::pred_op(Pred::Pt, 0xab9)
            | ((urd as u64) << 16)
            | ((cbuf0_off as u64) << 38);
        let hi = ctrl.encode_hi() | 0x0000_0a00;
        self.emit_raw(lo, hi);
    }

    /// `MOV Rd, imm32` (predicated).
    pub fn mov_imm_p(&mut self, pred: Pred, rd: u8, imm: u32, ctrl: Ctrl) {
        let lo = Self::pred_op(pred, 0x802) | ((rd as u64) << 16) | ((imm as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_0f00;
        self.emit_raw(lo, hi);
    }

    #[inline]
    pub fn mov_imm(&mut self, rd: u8, imm: u32, ctrl: Ctrl) {
        self.mov_imm_p(Pred::Pt, rd, imm, ctrl);
    }

    /// `MOV Rd, Rs` (predicated).
    pub fn mov_reg_p(&mut self, pred: Pred, rd: u8, rs: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(pred, 0x202) | ((rd as u64) << 16) | ((rs as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_0f00;
        self.emit_raw(lo, hi);
    }

    #[inline]
    pub fn mov_reg(&mut self, rd: u8, rs: u8, ctrl: Ctrl) {
        self.mov_reg_p(Pred::Pt, rd, rs, ctrl);
    }

    /// Copy 64-bit register pair `(rd, rd+1) = (rs, rs+1)` using two 32-bit `MOV` instructions.
    pub fn mov64_reg(&mut self, rd: u8, rs: u8, ctrl: Ctrl) {
        assert!(rd & 1 == 0 && rs & 1 == 0);
        self.mov_reg(rd, rs, Ctrl::stall(1));
        self.mov_reg(rd + 1, rs + 1, ctrl);
    }

    /// `S2R Rd, sr` (read hardware thread/CTA/lane special register).
    pub fn s2r(&mut self, rd: u8, sr: SReg, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x919) | ((rd as u64) << 16);
        let hi = ctrl.encode_hi() | ((sr as u64) << 8);
        self.emit_raw(lo, hi);
    }

    /// `CS2R Rd, SR_GLOBALTIMERLO` (writes 64-bit GPU nanosecond clock into even pair `(Rd, Rd+1)`).
    pub fn cs2r_globaltimer(&mut self, rd: u8, ctrl: Ctrl) {
        assert!(rd & 1 == 0);
        let lo = Self::pred_op(Pred::Pt, 0x805) | ((rd as u64) << 16);
        let hi = ctrl.encode_hi() | 0x0001_5200;
        self.emit_raw(lo, hi);
    }

    /// `IADD3 Rd, PT, PT, Ra, Rb, Rc`.
    pub fn iadd3(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x210)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x07ff_e000 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `IADD3 Rd, PT, PT, Ra, imm32, Rc`.
    pub fn iadd3_imm(&mut self, rd: u8, ra: u8, imm: i32, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x810)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm as u32 as u64) << 32);
        let hi = ctrl.encode_hi() | 0x07ff_e000 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `IADD3 Rd, Pd, Ra, Rb, RZ` (sets carry-out predicate `Pd`, `0..=6`).
    pub fn iadd3_carry(&mut self, rd: u8, pd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        assert!(pd < 7);
        let lo = Self::pred_op(Pred::Pt, 0x210)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x07f1_e0ff | ((pd as u64) << 17);
        self.emit_raw(lo, hi);
    }

    /// `IADD3 Rd, Pd, Ra, imm32, RZ` (sets carry-out predicate `Pd`, `0..=6`).
    pub fn iadd3_imm_carry(&mut self, rd: u8, pd: u8, ra: u8, imm: i32, ctrl: Ctrl) {
        assert!(pd < 7);
        let lo = Self::pred_op(Pred::Pt, 0x810)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm as u32 as u64) << 32);
        let hi = ctrl.encode_hi() | 0x07f1_e0ff | ((pd as u64) << 17);
        self.emit_raw(lo, hi);
    }

    /// `IADD3.X Rd, Ra, Rb, RZ, Ps, !PT` (extended add with carry-in predicate `Ps`, `0..=6`).
    pub fn iadd3_x(&mut self, rd: u8, ra: u8, rb: u8, ps: u8, ctrl: Ctrl) {
        assert!(ps < 7);
        let lo = Self::pred_op(Pred::Pt, 0x210)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x007f_e4ff | ((ps as u64) << 23);
        self.emit_raw(lo, hi);
    }

    /// `IMAD.X Rd, RZ, RZ, Rb, Ps` (add carry-in predicate `Ps` to `Rb`).
    pub fn imad_x(&mut self, rd: u8, rb: u8, ps: u8, ctrl: Ctrl) {
        assert!(ps < 7);
        let lo = Self::pred_op(Pred::Pt, 0x224)
            | ((rd as u64) << 16)
            | ((RZ as u64) << 24)
            | ((RZ as u64) << 32);
        let hi = ctrl.encode_hi() | 0x000e_0600 | ((ps as u64) << 23) | (rb as u64);
        self.emit_raw(lo, hi);
    }

    /// Convenience 32-bit `IADD Rd, Ra, Rb` lowered to `IADD3 Rd, Ra, Rb, RZ`.
    #[inline]
    pub fn iadd(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        self.iadd3(rd, ra, rb, RZ, ctrl);
    }

    /// Convenience 32-bit `IADD Rd, Ra, imm32` lowered to `IADD3 Rd, Ra, imm32, RZ`.
    #[inline]
    pub fn iadd_imm(&mut self, rd: u8, ra: u8, imm: i32, ctrl: Ctrl) {
        self.iadd3_imm(rd, ra, imm, RZ, ctrl);
    }

    /// 64-bit integer addition `(rd, rd+1) = (ra, ra+1) + (rb, rb+1)` via `IADD3` + `IADD3.X`.
    /// Clobbers predicate `P6` (caller must not hold live state in `P6` across `iadd64`).
    pub fn iadd64(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        assert!(rd & 1 == 0 && ra & 1 == 0 && rb & 1 == 0);
        // Handle aliasing cleanly when rd == ra or rd == rb.
        self.iadd3_carry(rd, 6, ra, rb, Ctrl::stall(4));
        self.iadd3_x(rd + 1, ra + 1, rb + 1, 6, ctrl);
    }

    /// 64-bit pointer increment `(rd, rd+1) = (ra, ra+1) + simm32` via `IADD3` + `IADD3.X`.
    /// Clobbers predicate `P6`.
    pub fn iadd64_imm(&mut self, rd: u8, ra: u8, imm: i32, ctrl: Ctrl) {
        assert!(rd & 1 == 0 && ra & 1 == 0);
        let sign_ext: i32 = if imm < 0 { -1 } else { 0 };
        self.iadd3_imm_carry(rd, 6, ra, imm, Ctrl::stall(4));
        let lo = Self::pred_op(Pred::Pt, 0x810)
            | (((rd + 1) as u64) << 16)
            | (((ra + 1) as u64) << 24)
            | ((sign_ext as u32 as u64) << 32);
        let hi = ctrl.encode_hi() | 0x007f_e4ff | (6u64 << 23);
        self.emit_raw(lo, hi);
    }

    /// `IMAD.U32 Rd, Ra, Rb, Rc` (`Rd = Ra * Rb + Rc`).
    pub fn imad(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x224)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `IMAD.U32 Rd, Ra, imm32, Rc` (`Rd = Ra * imm + Rc`).
    pub fn imad_imm(&mut self, rd: u8, ra: u8, imm: u32, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x824)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `IMAD.HI.U32 Rd, Ra, Rb, Rc` (upper 32 bits of unsigned 32x32 product + Rc).
    pub fn imad_hi(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x227)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `IMAD.HI.U32 Rd, Ra, imm32, Rc`.
    pub fn imad_hi_imm(&mut self, rd: u8, ra: u8, imm: u32, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x827)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `IMAD.WIDE.U32 Rd, Ra, Rb, Rc` (`(Rd, Rd+1) = Ra * Rb + (Rc, Rc+1)`).
    pub fn imad_wide(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        assert!(rd & 1 == 0 && (rc == RZ || rc & 1 == 0));
        let lo = Self::pred_op(Pred::Pt, 0x225)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `IMAD.WIDE.U32 Rd, Ra, imm32, Rc` (`(Rd, Rd+1) = Ra * imm32 + (Rc, Rc+1)`).
    pub fn imad_wide_imm(&mut self, rd: u8, ra: u8, imm: u32, rc: u8, ctrl: Ctrl) {
        assert!(rd & 1 == 0 && (rc == RZ || rc & 1 == 0));
        let lo = Self::pred_op(Pred::Pt, 0x825)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `SHF.L.U32 Rd, Ra, Rb, Rc`.
    pub fn shf_l(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x219)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_0600 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `SHF.L.U32 Rd, Ra, imm, RZ`.
    pub fn shf_l_imm(&mut self, rd: u8, ra: u8, shift: u32, ctrl: Ctrl) {
        assert!(shift < 32);
        let lo = Self::pred_op(Pred::Pt, 0x819)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((shift as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_0600 | (RZ as u64);
        self.emit_raw(lo, hi);
    }

    /// `SHF.R.U32.HI Rd, RZ, shift, src`.
    pub fn shf_r_u32_imm(&mut self, rd: u8, src: u8, shift: u32, ctrl: Ctrl) {
        assert!(shift < 32);
        let lo = Self::pred_op(Pred::Pt, 0x819)
            | ((rd as u64) << 16)
            | ((RZ as u64) << 24)
            | ((shift as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0001_1600 | (src as u64);
        self.emit_raw(lo, hi);
    }

    /// `SHF.R.U32.HI Rd, lo_reg, shift_reg, hi_reg` (64-bit funnel shift right).
    pub fn shf_r_u32_funnel(&mut self, rd: u8, lo_reg: u8, shift_reg: u8, hi_reg: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x219)
            | ((rd as u64) << 16)
            | ((lo_reg as u64) << 24)
            | ((shift_reg as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0001_1600 | (hi_reg as u64);
        self.emit_raw(lo, hi);
    }

    /// `SHF.R.S32.HI Rd, RZ, shift, src` (arithmetic right shift).
    pub fn shf_r_s32_imm(&mut self, rd: u8, src: u8, shift: u32, ctrl: Ctrl) {
        assert!(shift < 32);
        let lo = Self::pred_op(Pred::Pt, 0x819)
            | ((rd as u64) << 16)
            | ((RZ as u64) << 24)
            | ((shift as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0001_1400 | (src as u64);
        self.emit_raw(lo, hi);
    }

    /// `LOP3.LUT Rd, Ra, Rb, Rc, lut, !PT` (`A=0xF0, B=0xCC, C=0xAA`).
    pub fn lop3(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, lut: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x212)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000 | ((lut as u64) << 8) | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `LOP3.LUT Rd, Ra, imm32, Rc, lut, !PT`.
    pub fn lop3_imm(&mut self, rd: u8, ra: u8, imm: u32, rc: u8, lut: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x812)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000 | ((lut as u64) << 8) | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `PRMT Rd, Ra, sel_imm16, Rb` (byte permute from `{Rb, Ra}`).
    pub fn prmt(&mut self, rd: u8, ra: u8, sel: u16, rb: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x816)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((sel as u64) << 32);
        let hi = ctrl.encode_hi() | (rb as u64);
        self.emit_raw(lo, hi);
    }

    /// `ISETP.<cmp>.<U32|S32>.AND Pd, PT, Ra, Rb, PT`.
    pub fn isetp(&mut self, cmp: CmpOp, signed: bool, pd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        assert!(pd < 7);
        let lo = Self::pred_op(Pred::Pt, 0x20c) | ((ra as u64) << 24) | ((rb as u64) << 32);
        let sign_bit = if signed { 1u64 << 9 } else { 0 };
        let hi = ctrl.encode_hi()
            | 0x03f0_0070
            | ((pd as u64) << 17)
            | ((cmp as u64) << 12)
            | sign_bit;
        self.emit_raw(lo, hi);
    }

    /// `ISETP.<cmp>.<U32|S32>.AND Pd, PT, Ra, imm32, PT`.
    pub fn isetp_imm(&mut self, cmp: CmpOp, signed: bool, pd: u8, ra: u8, imm: i32, ctrl: Ctrl) {
        assert!(pd < 7);
        let lo = Self::pred_op(Pred::Pt, 0x80c)
            | ((ra as u64) << 24)
            | ((imm as u32 as u64) << 32);
        let sign_bit = if signed { 1u64 << 9 } else { 0 };
        let hi = ctrl.encode_hi()
            | 0x03f0_0070
            | ((pd as u64) << 17)
            | ((cmp as u64) << 12)
            | sign_bit;
        self.emit_raw(lo, hi);
    }

    /// `FSETP.<cmp>.AND Pd, PT, Ra, Rb, PT`.
    pub fn fsetp(&mut self, cmp: CmpOp, pd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        assert!(pd < 7);
        let lo = Self::pred_op(Pred::Pt, 0x20b) | ((ra as u64) << 24) | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x03f0_0000 | ((pd as u64) << 17) | ((cmp as u64) << 12);
        self.emit_raw(lo, hi);
    }

    /// `FSETP.<cmp>.AND Pd, PT, Ra, imm_f32, PT`.
    pub fn fsetp_imm(&mut self, cmp: CmpOp, pd: u8, ra: u8, imm: f32, ctrl: Ctrl) {
        assert!(pd < 7);
        let lo = Self::pred_op(Pred::Pt, 0x80b)
            | ((ra as u64) << 24)
            | ((imm.to_bits() as u64) << 32);
        let hi = ctrl.encode_hi() | 0x03f0_0000 | ((pd as u64) << 17) | ((cmp as u64) << 12);
        self.emit_raw(lo, hi);
    }

    /// `SEL Rd, Ra, Rb, P` (`Rd = P ? Ra : Rb`, or `!P` when `invert`).
    pub fn sel(&mut self, rd: u8, ra: u8, rb: u8, p: u8, invert: bool, ctrl: Ctrl) {
        assert!(p < 7);
        let lo = Self::pred_op(Pred::Pt, 0x207)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let inv_bit = if invert { 1u64 << 26 } else { 0 };
        let hi = ctrl.encode_hi() | ((p as u64) << 23) | inv_bit;
        self.emit_raw(lo, hi);
    }

    /// `LDG.E[.<width>] Rd, [R_addr.64 + off]` (predicated, flat global addressing via `URZ`).
    pub fn ldg_p(
        &mut self,
        pred: Pred,
        width: MemWidth,
        rd: u8,
        r_addr: u8,
        off: i32,
        ctrl: Ctrl,
    ) {
        assert!(r_addr & 1 == 0, "LDG.E requires even 64-bit address register R{r_addr}");
        assert!((-0x80_0000..0x80_0000).contains(&off), "LDG offset out of 24-bit signed range");
        let lo = Self::pred_op(pred, 0x981)
            | ((rd as u64) << 16)
            | ((r_addr as u64) << 24)
            | ((URZ as u64) << 32)
            | (((off as u32 as u64) & 0xFF_FFFF) << 40);
        let wcode: u64 = match width {
            MemWidth::U8 => 0x0c1e_1100,
            MemWidth::S8 => 0x0c1e_1300,
            MemWidth::U16 => 0x0c1e_1500,
            MemWidth::B32 => 0x0c1e_1900,
            MemWidth::B64 => 0x0c1e_1b00,
            MemWidth::B128 => 0x0c1e_1d00,
        };
        self.emit_raw(lo, ctrl.encode_hi() | wcode);
    }

    #[inline]
    pub fn ldg(&mut self, width: MemWidth, rd: u8, r_addr: u8, off: i32, ctrl: Ctrl) {
        self.ldg_p(Pred::Pt, width, rd, r_addr, off, ctrl);
    }

    /// `STG.E[.<width>] [R_addr.64 + off], R_src` (predicated, flat global addressing via `URZ`).
    pub fn stg_p(
        &mut self,
        pred: Pred,
        width: MemWidth,
        r_addr: u8,
        r_src: u8,
        off: i32,
        ctrl: Ctrl,
    ) {
        assert!(r_addr & 1 == 0, "STG.E requires even 64-bit address register R{r_addr}");
        assert!((-0x80_0000..0x80_0000).contains(&off), "STG offset out of 24-bit signed range");
        let lo = Self::pred_op(pred, 0x986)
            | ((r_addr as u64) << 24)
            | ((r_src as u64) << 32)
            | (((off as u32 as u64) & 0xFF_FFFF) << 40);
        let wcode: u64 = match width {
            MemWidth::U8 | MemWidth::S8 => 0x0c10_1100,
            MemWidth::U16 => 0x0c10_1500,
            MemWidth::B32 => 0x0c10_1900,
            MemWidth::B64 => 0x0c10_1b00,
            MemWidth::B128 => 0x0c10_1d00,
        };
        self.emit_raw(lo, ctrl.encode_hi() | wcode | (URZ as u64));
    }

    #[inline]
    pub fn stg(&mut self, width: MemWidth, r_addr: u8, r_src: u8, off: i32, ctrl: Ctrl) {
        self.stg_p(Pred::Pt, width, r_addr, r_src, off, ctrl);
    }

    /// `LDS[.<width>] Rd, [R_addr + off]`.
    pub fn lds(&mut self, width: MemWidth, rd: u8, r_addr: u8, off: i32, ctrl: Ctrl) {
        assert!((-0x80_0000..0x80_0000).contains(&off));
        let lo = Self::pred_op(Pred::Pt, 0x984)
            | ((rd as u64) << 16)
            | ((r_addr as u64) << 24)
            | (((off as u32 as u64) & 0xFF_FFFF) << 40);
        let wcode: u64 = match width {
            MemWidth::U8 => 0x0000_0000,
            MemWidth::S8 => 0x0000_0200,
            MemWidth::U16 => 0x0000_0400,
            MemWidth::B32 => 0x0000_0800,
            MemWidth::B64 => 0x0000_0a00,
            MemWidth::B128 => 0x0000_0c00,
        };
        self.emit_raw(lo, ctrl.encode_hi() | wcode);
    }

    /// `STS[.<width>] [R_addr + off], R_src` (predicated).
    pub fn sts_p(&mut self, pred: Pred, width: MemWidth, r_addr: u8, r_src: u8, off: i32, ctrl: Ctrl) {
        assert!((-0x80_0000..0x80_0000).contains(&off));
        let lo = Self::pred_op(pred, 0x388)
            | ((r_addr as u64) << 24)
            | ((r_src as u64) << 32)
            | (((off as u32 as u64) & 0xFF_FFFF) << 40);
        let wcode: u64 = match width {
            MemWidth::U8 | MemWidth::S8 => 0x0000_0000,
            MemWidth::U16 => 0x0000_0400,
            MemWidth::B32 => 0x0000_0800,
            MemWidth::B64 => 0x0000_0a00,
            MemWidth::B128 => 0x0000_0c00,
        };
        self.emit_raw(lo, ctrl.encode_hi() | wcode);
    }

    #[inline]
    pub fn sts(&mut self, width: MemWidth, r_addr: u8, r_src: u8, off: i32, ctrl: Ctrl) {
        self.sts_p(Pred::Pt, width, r_addr, r_src, off, ctrl);
    }

    /// Asynchronous global-to-shared copy: `LDGSTS.E[.<mode>] [R_smem + soff], [R_gmem.64 + goff]`.
    /// Maps directly to PTX `cp.async.{ca,cg}.shared.global`.
    #[allow(clippy::too_many_arguments)]
    pub fn ldgsts_p(
        &mut self,
        pred: Pred,
        width: LdgstsWidth,
        r_smem: u8,
        smem_off: u32,
        r_gmem: u8,
        gmem_off: u32,
        ctrl: Ctrl,
    ) {
        assert!(r_gmem & 1 == 0, "LDGSTS requires even 64-bit global pointer R{r_gmem}");
        assert!(smem_off < 0x10_0000 && gmem_off < 0x1000, "LDGSTS offset out of range");
        let lo = Self::pred_op(pred, 0xfae)
            | ((r_smem as u64) << 16)
            | ((r_gmem as u64) << 24)
            | ((gmem_off as u64) << 32)
            | ((smem_off as u64) << 44);
        let wcode: u64 = match width {
            LdgstsWidth::B32 => 0x0b92_1840,
            LdgstsWidth::B64 => 0x0b92_1a40,
            LdgstsWidth::B128 => 0x0b92_1c40,
            LdgstsWidth::BypassB128 => 0x0b90_1c40,
        };
        self.emit_raw(lo, ctrl.encode_hi() | wcode | (URZ as u64));
    }

    #[inline]
    pub fn ldgsts(
        &mut self,
        width: LdgstsWidth,
        r_smem: u8,
        smem_off: u32,
        r_gmem: u8,
        gmem_off: u32,
        ctrl: Ctrl,
    ) {
        self.ldgsts_p(Pred::Pt, width, r_smem, smem_off, r_gmem, gmem_off, ctrl);
    }

    /// `LDGDEPBAR` (`cp.async.commit_group`).
    pub fn ldgdepbar(&mut self, ctrl: Ctrl) {
        self.emit_raw(Self::pred_op(Pred::Pt, 0x9af), ctrl.encode_hi());
    }

    /// `DEPBAR.LE SB0, max_pending` (`cp.async.wait_group max_pending`).
    pub fn depbar_le(&mut self, max_pending: u8, ctrl: Ctrl) {
        assert!(max_pending <= 63);
        let lo = Self::pred_op(Pred::Pt, 0x91a) | (0x8000u64 << 32) | ((max_pending as u64) << 38);
        self.emit_raw(lo, ctrl.encode_hi());
    }

    /// `LDSM.16.{M88,MT88}.{2,4} Rd, [R_addr + off]`.
    pub fn ldsm(&mut self, mode: LdsmMode, rd: u8, r_addr: u8, off: i32, ctrl: Ctrl) {
        assert!((-0x80_0000..0x80_0000).contains(&off));
        let lo = Self::pred_op(Pred::Pt, 0x83b)
            | ((rd as u64) << 16)
            | ((r_addr as u64) << 24)
            | (((off as u32 as u64) & 0xFF_FFFF) << 40);
        let mcode: u64 = match mode {
            LdsmMode::M88x2 => 0x0000_0100,
            LdsmMode::M88x4 => 0x0000_0200,
            LdsmMode::Mt88x2 => 0x0000_4100,
            LdsmMode::Mt88x4 => 0x0000_4200,
        };
        self.emit_raw(lo, ctrl.encode_hi() | mcode);
    }

    /// `BAR.SYNC.DEFER_BLOCKING 0x0` followed by a scheduling `NOP` so the deferred
    /// barrier stall completes before the next `LDS`/`LDSM`/`BRA`.
    pub fn bar_sync(&mut self, ctrl: Ctrl) {
        self.emit_raw(Self::pred_op(Pred::Pt, 0xb1d), ctrl.encode_hi() | 0x0001_0000);
        self.nop(Ctrl::stall(6));
    }

    /// `IDP.4A.<mode> Rd, Ra, Rb, Rc` (exact 4-way 8-bit integer dot product + `Rc`).
    pub fn idp4a(&mut self, mode: Idp4aMode, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x226)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | (mode as u64) | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `FADD Rd, Ra, Rb` (set `neg_a = true` for `Rb - Ra`).
    pub fn fadd(&mut self, rd: u8, ra: u8, rb: u8, neg_a: bool, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x221)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let neg_bit = if neg_a { 1u64 << 8 } else { 0 };
        self.emit_raw(lo, ctrl.encode_hi() | neg_bit);
    }

    /// `FADD Rd, Ra, f32_imm`.
    pub fn fadd_imm(&mut self, rd: u8, ra: u8, imm: f32, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x421)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm.to_bits() as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi());
    }

    /// `FMUL Rd, Ra, Rb`.
    pub fn fmul(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x220)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0040_0000);
    }

    /// `FMUL Rd, Ra, f32_imm`.
    pub fn fmul_imm(&mut self, rd: u8, ra: u8, imm: f32, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x820)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm.to_bits() as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0040_0000);
    }

    /// `FFMA Rd, Ra, Rb, Rc` (`Rd = Ra * Rb + Rc`).
    pub fn ffma(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x223)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | (rc as u64));
    }

    /// `FMNMX Rd, Ra, Rb, !PT` (`is_max = true`) or `PT` (`is_max = false`).
    pub fn fmnmx(&mut self, rd: u8, ra: u8, rb: u8, is_max: bool, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x209)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let mode = if is_max { 0x0780_0000u64 } else { 0x0380_0000u64 };
        self.emit_raw(lo, ctrl.encode_hi() | mode);
    }

    /// `MUFU.<op> Rd, Rb`.
    pub fn mufu(&mut self, op: MufuOp, rd: u8, rb: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x308) | ((rd as u64) << 16) | ((rb as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | (op as u64));
    }

    /// `I2FP.F32.S32 Rd, Rb`.
    pub fn i2fp_s32(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x245) | ((rd as u64) << 16) | ((rb as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0020_1400);
    }

    /// `I2FP.F32.U32 Rd, Rb`.
    pub fn i2fp_u32(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x245) | ((rd as u64) << 16) | ((rb as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0020_1000);
    }

    /// `F2I.TRUNC.NTZ Rd, Rb` (FP32 -> signed INT32 truncation).
    pub fn f2i_trunc_s32(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x305) | ((rd as u64) << 16) | ((rb as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0020_f100);
    }

    /// `HADD2.F32 Rd, -RZ, Rs.H0_H0` (convert low FP16 halfword in `Rs` to FP32).
    pub fn f16_lo_to_f32(&mut self, rd: u8, rs: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x230)
            | ((rd as u64) << 16)
            | ((RZ as u64) << 24)
            | ((rs as u64) << 32)
            | (0x2000_0000_0000_0000u64);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0000_4100);
    }

    /// `F2FP.F16.F32.PACK_AB Rd, Ra_hi, Rb_lo`.
    pub fn f2fp_f16_pack(&mut self, rd: u8, ra_hi: u8, rb_lo: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x23e)
            | ((rd as u64) << 16)
            | ((ra_hi as u64) << 24)
            | ((rb_lo as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0000_00ff);
    }

    /// `F2FP.BF16.F32.PACK_AB Rd, Ra_hi, Rb_lo`.
    pub fn f2fp_bf16_pack(&mut self, rd: u8, ra_hi: u8, rb_lo: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x23e)
            | ((rd as u64) << 16)
            | ((ra_hi as u64) << 24)
            | ((rb_lo as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0000_10ff);
    }

    /// `SHFL.BFLY PT, Rd, Ra, lane_xor, 0x1f` (`shfl.sync.bfly.b32`).
    pub fn shfl_bfly(&mut self, rd: u8, ra: u8, lane_xor: u8, ctrl: Ctrl) {
        assert!(lane_xor <= 31);
        let lo = Self::pred_op(Pred::Pt, 0xf89)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | (0x1Fu64 << 40)
            | (0x0Cu64 << 56)
            | ((lane_xor as u64) << 53);
        self.emit_raw(lo, ctrl.encode_hi() | 0x000e_0000);
    }

    /// `SHFL.IDX PT, Rd, Ra, R_lane, 0x1f` (`shfl.sync.idx.b32`).
    pub fn shfl_idx(&mut self, rd: u8, ra: u8, r_lane: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x589)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((r_lane as u64) << 32)
            | (0x1Fu64 << 40);
        self.emit_raw(lo, ctrl.encode_hi() | 0x000e_0000);
    }

    // =========================================================================
    // Ada Lovelace sm_89 Tensor Core MMA instructions
    // =========================================================================

    /// **FP8 Tensor Core MMA:** `QMMA.16832.F32.<A>.<B> Rd, Ra.ROW, Rb.COL, Rc`.
    ///
    /// Computes `D[16x8 f32] = A[16x32 fp8] * B[32x8 fp8] + C[16x8 f32]` on 4th-gen Ada Tensor Cores.
    pub fn qmma_16832_fp8(
        &mut self,
        fmt: QmmaFp8Fmt,
        rd: u8,
        ra: u8,
        rb: u8,
        rc: u8,
        ctrl: Ctrl,
    ) {
        assert!(rd & 3 == 0, "QMMA Rd must be 4-reg aligned (got R{rd})");
        assert!(ra & 3 == 0, "QMMA Ra must be 4-reg aligned (got R{ra})");
        assert!(rb & 1 == 0, "QMMA Rb must be 2-reg aligned (got R{rb})");
        assert!(rc == RZ || (rc & 3 == 0), "QMMA Rc must be RZ or 4-reg aligned (got R{rc})");
        let lo = Self::pred_op(Pred::Pt, 0x27a)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | (fmt as u64) | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// **Exact Integer Tensor Core MMA:** `IMMA.16832.S8.S8 Rd, Ra.ROW, Rb.COL, Rc`.
    pub fn imma_16832_s8(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        assert!(rd & 3 == 0, "IMMA Rd must be 4-reg aligned (got R{rd})");
        assert!(ra & 3 == 0, "IMMA Ra must be 4-reg aligned (got R{ra})");
        assert!(rb & 1 == 0, "IMMA Rb must be 2-reg aligned (got R{rb})");
        assert!(rc == RZ || (rc & 3 == 0), "IMMA Rc must be RZ or 4-reg aligned (got R{rc})");
        let lo = Self::pred_op(Pred::Pt, 0x237)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0040_5c00 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// **FP16 Tensor Core MMA:** `HMMA.16816.F32 Rd, Ra, Rb, Rc`.
    pub fn hmma_16816_f32(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        assert!(rd & 3 == 0 && ra & 3 == 0 && rb & 1 == 0 && (rc == RZ || rc & 3 == 0));
        let lo = Self::pred_op(Pred::Pt, 0x23c)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_1800 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// **BF16 Tensor Core MMA:** `HMMA.16816.F32.BF16 Rd, Ra, Rb, Rc`.
    pub fn hmma_16816_f32_bf16(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        assert!(rd & 3 == 0 && ra & 3 == 0 && rb & 1 == 0 && (rc == RZ || rc & 3 == 0));
        let lo = Self::pred_op(Pred::Pt, 0x23c)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0004_1800 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// Relative branch `BRA target_label` (predicated, 50-bit signed byte delta from `PC + 16`).
    pub fn bra_p(&mut self, pred: Pred, label: usize, ctrl: Ctrl) {
        let idx = self.insns.len();
        self.fixups.push((idx, label));
        let lo = Self::pred_op(pred, 0x947);
        let hi = ctrl.encode_hi() | 0x0380_0000;
        self.emit_raw(lo, hi);
    }

    #[inline]
    pub fn bra(&mut self, label: usize, ctrl: Ctrl) {
        self.bra_p(Pred::Pt, label, ctrl);
    }

    /// `EXIT` (predicated).
    pub fn exit_p(&mut self, pred: Pred, ctrl: Ctrl) {
        self.emit_raw(Self::pred_op(pred, 0x94d), ctrl.encode_hi() | 0x0380_0000);
    }

    #[inline]
    pub fn exit(&mut self, ctrl: Ctrl) {
        self.exit_p(Pred::Pt, ctrl);
    }

    /// Infinite self-branch `BRA .` (`rel_bytes = -16 = 0xFFFF_FFF0`) after `EXIT`.
    pub fn bra_self(&mut self) {
        self.emit_raw(0xffff_fff0_0000_7947, 0x000f_c000_0383_ffff);
    }

    /// `NOP`.
    pub fn nop(&mut self, ctrl: Ctrl) {
        self.emit_raw(0x0000_0000_0000_7918, ctrl.encode_hi());
    }

    /// Resolve symbolic branches, pad to 128-byte boundary with `NOP`s, and emit raw SASS bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for &(insn_idx, label_id) in &self.fixups {
            let target_idx = self.labels[label_id].expect("unbound branch label");
            let rel_bytes: i64 = ((target_idx as i64) - ((insn_idx as i64) + 1)) * 16;
            let raw = rel_bytes as u64;
            let (ref mut lo, ref mut hi) = self.insns[insn_idx];
            *lo |= (raw & 0xFFFF_FFFF) << 32;
            *hi |= (raw >> 32) & 0x3_FFFF;
        }
        while self.insns.len() % 8 != 0 {
            self.insns.push((0x0000_0000_0000_7918, 0x000f_c000_0000_0000));
        }
        let mut out = Vec::with_capacity(self.insns.len() * 16);
        for (lo, hi) in self.insns {
            out.extend_from_slice(&lo.to_le_bytes());
            out.extend_from_slice(&hi.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn insn_at(code: &[u8], idx: usize) -> (u64, u64) {
        let off = idx * 16;
        let lo = u64::from_le_bytes(code[off..off + 8].try_into().unwrap());
        let hi = u64::from_le_bytes(code[off + 8..off + 16].try_into().unwrap());
        (lo, hi)
    }

    #[test]
    fn test_golden_sm89_instruction_encodings() {
        let mut a = Sm89Asm::new();
        // 0: IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]
        a.imad_mov_cbuf(1, 0x28, Ctrl::stall(2));
        // 1: LDG.E.128 R4, [R4.64] (URZ)
        a.ldg(MemWidth::B128, 4, 4, 0, Ctrl::stall(1));
        // 2: STG.E.128 [R2.64], R20 (URZ)
        a.stg(MemWidth::B128, 2, 20, 0, Ctrl::stall(1));
        // 3: QMMA.16832.F32.E4M3.E4M3 R24, R16.ROW, R20.COL, R24
        a.qmma_16832_fp8(QmmaFp8Fmt::E4m3E4m3, 24, 16, 20, 24, Ctrl::stall(1));
        // 4: HMMA.16816.F32.BF16 R32, R16, R20, R32
        a.hmma_16816_f32_bf16(32, 16, 20, 32, Ctrl::stall(1));
        // 5: IMMA.16832.S8.S8 R4, R16.ROW, R20.COL, R4
        a.imma_16832_s8(4, 16, 20, 4, Ctrl::stall(1));
        // 6: LDGSTS.E.BYPASS.128 [R31+0x30], [R10.64+0x50]
        a.ldgsts_p(Pred::NotP(0), LdgstsWidth::BypassB128, 31, 0x30, 10, 0x50, Ctrl::stall(4).with_yield());
        // 7: LDGDEPBAR
        a.ldgdepbar(Ctrl::stall(6));
        // 8: DEPBAR.LE SB0, 0x0
        a.depbar_le(0, Ctrl::stall(4).with_yield());
        // 9: IDP.4A.S8.S8 R18, R0, R9, R21
        a.idp4a(Idp4aMode::S8S8, 18, 0, 9, 21, Ctrl::stall(1));
        // 10: EXIT
        a.exit(Ctrl::stall(5));
        // 11: BRA .
        a.bra_self();

        let code = a.finish();
        assert_eq!(code.len() % 128, 0);
        // Verified 1:1 against CUDA 12.9 ptxas -arch=sm_89 / nvdisasm -b SM89
        assert_eq!(insn_at(&code, 0), (0x0000_0a00_ff01_7624, 0x000f_e400_078e_00ff));
        assert_eq!(insn_at(&code, 1), (0x0000_003f_0404_7981, 0x000f_e200_0c1e_1d00));
        assert_eq!(insn_at(&code, 2), (0x0000_0014_0200_7986, 0x000f_e200_0c10_1d3f));
        assert_eq!(insn_at(&code, 3), (0x0000_0014_1018_727a, 0x000f_e200_0000_2c18));
        assert_eq!(insn_at(&code, 4), (0x0000_0014_1020_723c, 0x000f_e200_0004_1820));
        assert_eq!(insn_at(&code, 5), (0x0000_0014_1004_7237, 0x000f_e200_0040_5c04));
        assert_eq!(insn_at(&code, 6), (0x0003_0050_0a1f_8fae, 0x000f_c800_0b90_1c7f));
        assert_eq!(insn_at(&code, 7), (0x0000_0000_0000_79af, 0x000f_ec00_0000_0000));
        assert_eq!(insn_at(&code, 8), (0x0000_8000_0000_791a, 0x000f_c800_0000_0000));
        assert_eq!(insn_at(&code, 9), (0x0000_0009_0012_7226, 0x000f_e200_0000_0615));
        assert_eq!(insn_at(&code, 10), (0x0000_0000_0000_794d, 0x000f_ea00_0380_0000));
        assert_eq!(insn_at(&code, 11), (0xffff_fff0_0000_7947, 0x000f_c000_0383_ffff));
    }

    #[test]
    fn test_bra_byte_relative_forward_and_backward() {
        let mut a = Sm89Asm::new();
        let l_loop = a.new_label();
        let l_end = a.new_label();
        // idx 0 -> idx 8: rel = (8 - 1) * 16 = 0x70
        a.bra_p(Pred::P(1), l_end, Ctrl::stall(5));
        for _ in 0..6 {
            a.nop(Ctrl::stall(1));
        }
        // idx 7: l_loop
        a.bind_label(l_loop);
        // idx 7: @!P1 BRA l_loop -> rel = (7 - 8) * 16 = -0x10 = 0xFFFF_FFF0
        a.bra_p(Pred::NotP(1), l_loop, Ctrl::stall(5));
        // idx 8: l_end
        a.bind_label(l_end);
        a.exit(Ctrl::stall(5));
        a.bra_self();

        let code = a.finish();
        assert_eq!(insn_at(&code, 0), (0x0000_0070_0000_1947, 0x000f_ea00_0380_0000));
        assert_eq!(insn_at(&code, 7), (0xffff_fff0_0000_9947, 0x000f_ea00_0383_ffff));
    }

    #[test]
    fn test_cuobjdump_sm89_reference_words() {
        // Exact words captured from physical L4 (sm_89) ptxas -arch=sm_89 + cuobjdump -sass
        let mut a = Sm89Asm::new();
        let mma_ctrl = Ctrl::stall(11).reuse(0x3);
        let mma_ctrl_nr = Ctrl::stall(11);
        // 0: QMMA.16832.F32.E4M3.E4M3 R4, R8.reuse.ROW, R8.reuse.COL, RZ
        a.qmma_16832_fp8(QmmaFp8Fmt::E4m3E4m3, 4, 8, 8, RZ, mma_ctrl);
        // 1: QMMA.16832.F32.E5M2.E5M2 R4, R8.reuse.ROW, R8.reuse.COL, R4
        a.qmma_16832_fp8(QmmaFp8Fmt::E5m2E5m2, 4, 8, 8, 4, mma_ctrl);
        // 2: QMMA.16832.F32.E4M3.E5M2 R4, R8.reuse.ROW, R8.reuse.COL, R4
        a.qmma_16832_fp8(QmmaFp8Fmt::E4m3E5m2, 4, 8, 8, 4, mma_ctrl);
        // 3: QMMA.16832.F32.E5M2.E4M3 R4, R8.reuse.ROW, R8.reuse.COL, R4
        a.qmma_16832_fp8(QmmaFp8Fmt::E5m2E4m3, 4, 8, 8, 4, mma_ctrl);
        // 4: HMMA.16816.F32 R4, R8.reuse, R8.reuse, R4
        a.hmma_16816_f32(4, 8, 8, 4, mma_ctrl);
        // 5: HMMA.16816.F32.BF16 R4, R8, R8, R4
        a.hmma_16816_f32_bf16(4, 8, 8, 4, mma_ctrl_nr);
        // 6: IMMA.16832.S8.S8 R4, R8.ROW, R8.COL, R4
        a.imma_16832_s8(4, 8, 8, 4, mma_ctrl_nr);
        // 7: STG.E.128 [R2.64], R4 (uses URZ=0x3F instead of ptxas DESC[UR4]=0x04)
        a.stg(MemWidth::B128, 2, 4, 0, Ctrl::stall(1));
        // 8: LDGDEPBAR with wr(0) + 9: DEPBAR.LE SB0, 0x0 with yield (matches live-verified sm_86)
        a.ldgdepbar(Ctrl::stall(2).wr(0));
        a.depbar_le(0, Ctrl::stall(4).with_yield());

        let code = a.finish();
        assert_eq!(insn_at(&code, 0), (0x0000_0008_0804_727a, 0x0c0f_f600_0000_2cff));
        assert_eq!(insn_at(&code, 1), (0x0000_0008_0804_727a, 0x0c0f_f600_0000_ec04));
        assert_eq!(insn_at(&code, 2), (0x0000_0008_0804_727a, 0x0c0f_f600_0000_ac04));
        assert_eq!(insn_at(&code, 3), (0x0000_0008_0804_727a, 0x0c0f_f600_0000_6c04));
        assert_eq!(insn_at(&code, 4), (0x0000_0008_0804_723c, 0x0c0f_f600_0000_1804));
        assert_eq!(insn_at(&code, 5), (0x0000_0008_0804_723c, 0x000f_f600_0004_1804));
        assert_eq!(insn_at(&code, 6), (0x0000_0008_0804_7237, 0x000f_f600_0040_5c04));
        assert_eq!(insn_at(&code, 7), (0x0000_0004_0200_7986, 0x000f_e200_0c10_1d3f));
        assert_eq!(insn_at(&code, 8), (0x0000_0000_0000_79af, 0x000e_2400_0000_0000));
        assert_eq!(insn_at(&code, 9), (0x0000_8000_0000_791a, 0x000f_c800_0000_0000));
    }
}
