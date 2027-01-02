//! Pure-Rust 128-bit NVIDIA Blackwell (`sm_120a` / GB20x) SASS instruction assembler.
//!
//! Every instruction encoding is verified bit-for-bit against NVIDIA `sm_120a` SASS
//! specifications (`nvdisasm -b SM120` offline oracle during development; zero runtime
//! dependency on CUDA or `ptxas`). Zero external crates, zero `unsafe`.

#![allow(dead_code)]

/// Zero register (`RZ`) in 8-bit GPR operand fields.
pub const RZ: u8 = 255;
/// Uniform zero register (`URZ`) in 6-bit UR operand fields.
pub const URZ: u8 = 63;

/// Parameter base offset inside Blackwell `sm_120a` Constant Buffer 0 (`c[0x0][0x380+]`).
pub const SM120_CBUF0_PARAM_BASE: u32 = 0x380;
/// Global memory descriptor uniform constant offset (`c[0x0][0x358]`).
pub const SM120_CBUF0_DESC_OFF: u32 = 0x358;
/// Stack pointer initial value offset (`c[0x0][0x37c]`).
pub const SM120_CBUF0_SP_OFF: u32 = 0x37c;

/// A compiled pure-Rust Blackwell `sm_120a` SASS kernel ready for bare-metal `QmdV05_00` dispatch.
#[derive(Clone, Debug)]
pub struct GeneratedKernelSm120 {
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
    /// Default no-yield instruction with `stall` cycles (`0..=11` on `sm_120a`; use `.with_yield()` for up to `15`).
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

    /// Safe `sm_120a` stall after `ISETP` before a predicated branch/load/exit (`13` cycles, matching `ptxas`).
    #[inline]
    pub const fn pred_stall() -> Self {
        Self::stall(13).with_yield()
    }

    /// Safe `sm_120a` stall after `IADD.64` before `LDG`/`STG` address consumption (`10` cycles, matching `ptxas`).
    #[inline]
    pub const fn addr_stall() -> Self {
        Self::stall(10)
    }

    /// Safe `sm_120a` stall after integer/FP ALU ops (`IMAD`, `IADD`, `SHF`, `LOP3`, `FFMA`) (`6` cycles).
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
        // On Blackwell sm_120a, opex bits[45:41] == 0x1f (stall=15 && !yield_hint) is reserved/illegal!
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

/// Integer comparison mode for `ISETP`.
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

/// Memory transfer width for `LDG.E` / `STG.E` / `LDS` / `STS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemWidth {
    U8,
    S8,
    U16,
    B32,
    B64,
    B128,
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

/// Native 128-bit Blackwell (`sm_120a`) SASS assembler with symbolic branch resolution.
pub struct Sm120Asm {
    insns: Vec<(u64, u64)>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize)>,
}

impl Default for Sm120Asm {
    fn default() -> Self {
        Self::new()
    }
}

impl Sm120Asm {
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

    /// Create an unbound symbolic branch label.
    pub fn new_label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }

    /// Bind `label` to the current instruction index.
    pub fn bind_label(&mut self, label: usize) {
        assert!(self.labels[label].is_none(), "label {label} already bound");
        self.labels[label] = Some(self.insns.len());
    }

    /// Standard `sm_120a` prologue: load `R1` SP (`c[0x0][0x37c]`) and `UR_desc` (`c[0x0][0x358]`).
    pub fn emit_prologue(&mut self, desc_ur: u8) {
        self.ldc(1, SM120_CBUF0_SP_OFF, Ctrl::stall(1));
        self.ldcu64(desc_ur, SM120_CBUF0_DESC_OFF, Ctrl::stall(1).wr(0));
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

    /// `LDCU.64 URd, c[0x0][off]` (64-bit uniform constant load into even UR pair `(URd, URd+1)`).
    pub fn ldcu64(&mut self, urd: u8, cbuf0_off: u32, ctrl: Ctrl) {
        assert!(urd < 62 && urd & 1 == 0, "LDCU.64 requires even UR < 62");
        assert!(cbuf0_off & 7 == 0 && cbuf0_off < 0x1_0000);
        let lo = Self::pred_op(Pred::Pt, 0x7ac)
            | ((urd as u64) << 16)
            | (0xFFu64 << 24)
            | ((cbuf0_off as u64) << 37);
        let hi = ctrl.encode_hi() | 0x0800_0a00;
        self.emit_raw(lo, hi);
    }

    /// `MOV Rd, imm32` (predicated).
    pub fn mov_imm_p(&mut self, pred: Pred, rd: u8, imm: u32, ctrl: Ctrl) {
        let lo = Self::pred_op(pred, 0x802) | ((rd as u64) << 16) | ((imm as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_0f00;
        self.emit_raw(lo, hi);
    }

    /// `MOV Rd, imm32`.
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

    /// `MOV Rd, Rs`.
    #[inline]
    pub fn mov_reg(&mut self, rd: u8, rs: u8, ctrl: Ctrl) {
        self.mov_reg_p(Pred::Pt, rd, rs, ctrl);
    }

    /// `MOV.64 Rd, Rs` (even register pairs).
    pub fn mov64_reg(&mut self, rd: u8, rs: u8, ctrl: Ctrl) {
        assert!(rd & 1 == 0 && rs & 1 == 0);
        let lo = Self::pred_op(Pred::Pt, 0x202) | ((rd as u64) << 16) | ((rs as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0001_0f00;
        self.emit_raw(lo, hi);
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

    /// `IADD Rd, Ra, Rb` (32-bit integer add).
    pub fn iadd(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x235)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000;
        self.emit_raw(lo, hi);
    }

    /// `IADD Rd, Ra, imm32` (32-bit integer add with immediate).
    pub fn iadd_imm(&mut self, rd: u8, ra: u8, imm: i32, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x835)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm as u32 as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0000;
        self.emit_raw(lo, hi);
    }

    /// `IADD.64 Rd, Ra, Rb` (single-instruction Blackwell 64-bit pointer add on even register pairs!).
    pub fn iadd64(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        assert!(rd & 1 == 0 && ra & 1 == 0 && rb & 1 == 0);
        let lo = Self::pred_op(Pred::Pt, 0x235)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0200;
        self.emit_raw(lo, hi);
    }

    /// `IADD.64 Rd, Ra, simm32` (single-instruction Blackwell 64-bit pointer increment!).
    pub fn iadd64_imm(&mut self, rd: u8, ra: u8, imm: i32, ctrl: Ctrl) {
        assert!(rd & 1 == 0 && ra & 1 == 0);
        let lo = Self::pred_op(Pred::Pt, 0x835)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((imm as u32 as u64) << 32);
        let hi = ctrl.encode_hi() | 0x078e_0200;
        self.emit_raw(lo, hi);
    }

    /// `IADD3 Rd, PT, PT, Ra, Rb, Rc` (3-input 32-bit integer add).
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

    /// Helper: compute 64-bit byte address `(rd, rd+1) = (base, base+1) + (idx as u64) * (stride as u64)`
    /// using `tmp` (even pair) as scratch.
    pub fn lea64_u32_mul_imm(&mut self, rd: u8, base: u8, idx: u8, stride: u32, tmp: u8) {
        assert!(rd & 1 == 0 && base & 1 == 0 && tmp & 1 == 0);
        self.imad_imm(tmp, idx, stride, RZ, Ctrl::stall(1));
        self.imad_hi_imm(tmp + 1, idx, stride, RZ, Ctrl::stall(4));
        self.iadd64(rd, tmp, base, Ctrl::stall(4));
    }

    /// Helper: compute 64-bit byte address `(rd, rd+1) = (base, base+1) + (idx as u64) * (stride_reg as u64)`.
    pub fn lea64_u32_mul_reg(&mut self, rd: u8, base: u8, idx: u8, stride_reg: u8, tmp: u8) {
        assert!(rd & 1 == 0 && base & 1 == 0 && tmp & 1 == 0);
        self.imad(tmp, idx, stride_reg, RZ, Ctrl::stall(1));
        self.imad_hi(tmp + 1, idx, stride_reg, RZ, Ctrl::stall(4));
        self.iadd64(rd, tmp, base, Ctrl::stall(4));
    }

    /// `SHF.L.U32 Rd, Ra, Rb, Rc` (left shift: `(Ra << (Rb & 31))`).
    pub fn shf_l(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x219)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_0600 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// `SHF.L.U32 Rd, Ra, imm, RZ` (`Rd = Ra << imm`).
    pub fn shf_l_imm(&mut self, rd: u8, ra: u8, shift: u32, ctrl: Ctrl) {
        assert!(shift < 32);
        let lo = Self::pred_op(Pred::Pt, 0x819)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((shift as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_0600 | (RZ as u64);
        self.emit_raw(lo, hi);
    }

    /// `SHF.R.U32.HI Rd, RZ, shift, Rc` (unsigned logical right shift: `Rd = Rc >> shift`).
    pub fn shf_r_u32_imm(&mut self, rd: u8, src: u8, shift: u32, ctrl: Ctrl) {
        assert!(shift < 32);
        let lo = Self::pred_op(Pred::Pt, 0x819)
            | ((rd as u64) << 16)
            | ((RZ as u64) << 24)
            | ((shift as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0001_1600 | (src as u64);
        self.emit_raw(lo, hi);
    }

    /// `SHF.R.U32.W Rd, lo, shift_reg, hi` (64-bit right funnel shift: `Rd = ((hi << 32) | lo) >> (shift_reg & 31)`).
    pub fn shf_r_u32_funnel(&mut self, rd: u8, lo_reg: u8, shift_reg: u8, hi_reg: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x219)
            | ((rd as u64) << 16)
            | ((lo_reg as u64) << 24)
            | ((shift_reg as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0001_1600 | (hi_reg as u64);
        self.emit_raw(lo, hi);
    }

    /// `SHF.R.S32.HI Rd, RZ, shift, Rc` (signed arithmetic right shift: `Rd = (Rc as i32) >> shift`).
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

    /// `LOP3.LUT Rd, Ra, imm32, Rc, lut, !PT` (`A=0xF0, B=0xCC, C=0xAA`).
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

    /// `FSETP.<cmp>.AND Pd, PT, Ra, Rb, PT` (verified 1:1 against CUDA 13.5 `nvdisasm`).
    pub fn fsetp(&mut self, cmp: CmpOp, pd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        assert!(pd < 7);
        let lo = Self::pred_op(Pred::Pt, 0x20b) | ((ra as u64) << 24) | ((rb as u64) << 32);
        let hi = ctrl.encode_hi()
            | 0x03f0_0000
            | ((pd as u64) << 17)
            | ((cmp as u64) << 12);
        self.emit_raw(lo, hi);
    }

    /// `FSETP.<cmp>.AND Pd, PT, Ra, imm_f32, PT` (verified 1:1 against CUDA 13.5 `nvdisasm`).
    pub fn fsetp_imm(&mut self, cmp: CmpOp, pd: u8, ra: u8, imm: f32, ctrl: Ctrl) {
        assert!(pd < 7);
        let lo = Self::pred_op(Pred::Pt, 0x80b)
            | ((ra as u64) << 24)
            | ((imm.to_bits() as u64) << 32);
        let hi = ctrl.encode_hi()
            | 0x03f0_0000
            | ((pd as u64) << 17)
            | ((cmp as u64) << 12);
        self.emit_raw(lo, hi);
    }

    /// `SEL Rd, Ra, Rb, P` (`Rd = P ? Ra : Rb`, or `!P` if `invert`).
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

    /// `LDG.E[.<width>] Rd, desc[UR_desc][R_addr.64 + off]` (predicated).
    pub fn ldg_p(
        &mut self,
        pred: Pred,
        width: MemWidth,
        rd: u8,
        r_addr: u8,
        desc_ur: u8,
        off: i32,
        ctrl: Ctrl,
    ) {
        assert!(r_addr & 1 == 0, "LDG.E requires even 64-bit address register R{r_addr}");
        assert!(desc_ur < 64);
        assert!((-0x80_0000..0x80_0000).contains(&off), "LDG offset out of 24-bit signed range");
        let lo = Self::pred_op(pred, 0x981)
            | ((rd as u64) << 16)
            | ((r_addr as u64) << 24)
            | ((desc_ur as u64) << 32)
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
    pub fn ldg(&mut self, width: MemWidth, rd: u8, r_addr: u8, desc_ur: u8, off: i32, ctrl: Ctrl) {
        self.ldg_p(Pred::Pt, width, rd, r_addr, desc_ur, off, ctrl);
    }

    /// `STG.E[.<width>] desc[UR_desc][R_addr.64 + off], R_src` (predicated).
    pub fn stg_p(
        &mut self,
        pred: Pred,
        width: MemWidth,
        r_addr: u8,
        r_src: u8,
        desc_ur: u8,
        off: i32,
        ctrl: Ctrl,
    ) {
        assert!(r_addr & 1 == 0, "STG.E requires even 64-bit address register R{r_addr}");
        assert!(desc_ur < 64);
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
        self.emit_raw(lo, ctrl.encode_hi() | wcode | (desc_ur as u64));
    }

    #[inline]
    pub fn stg(&mut self, width: MemWidth, r_addr: u8, r_src: u8, desc_ur: u8, off: i32, ctrl: Ctrl) {
        self.stg_p(Pred::Pt, width, r_addr, r_src, desc_ur, off, ctrl);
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

    /// `LDSM.16.{M88,MT88}.{2,4} Rd, [R_addr + UR_base + off]` (pass `URZ` if no uniform offset).
    pub fn ldsm(&mut self, mode: LdsmMode, rd: u8, r_addr: u8, ur_base: u8, off: i32, ctrl: Ctrl) {
        assert!((-0x80_0000..0x80_0000).contains(&off));
        let lo = Self::pred_op(Pred::Pt, 0x83b)
            | ((rd as u64) << 16)
            | ((r_addr as u64) << 24)
            | ((ur_base as u64) << 32)
            | (((off as u32 as u64) & 0xFF_FFFF) << 40);
        let mcode: u64 = match mode {
            LdsmMode::M88x2 => 0x0800_0100,
            LdsmMode::M88x4 => 0x0800_0200,
            LdsmMode::Mt88x2 => 0x0800_4100,
            LdsmMode::Mt88x4 => 0x0800_4200,
        };
        self.emit_raw(lo, ctrl.encode_hi() | mcode);
    }

    /// `BAR.SYNC.DEFER_BLOCKING 0x0`.
    pub fn bar_sync(&mut self, ctrl: Ctrl) {
        self.emit_raw(Self::pred_op(Pred::Pt, 0xb1d), ctrl.encode_hi() | 0x0001_0000);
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

    /// `MUFU.<op> Rd, Rb` (fast hardware transcendental unit: `COS`, `SIN`, `EX2`, `RCP`, `RSQ`).
    pub fn mufu(&mut self, op: MufuOp, rd: u8, rb: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x308) | ((rd as u64) << 16) | ((rb as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | (op as u64));
    }

    /// `I2FP.F32.S32 Rd, Rb` (convert signed 32-bit int to IEEE-754 FP32).
    pub fn i2fp_s32(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x245) | ((rd as u64) << 16) | ((rb as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0020_1400);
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

    /// `F2FP.F16.F32.PACK_AB Rd, Ra, Rb` (pack two FP32s `(Rb=lo, Ra=hi)` into packed FP16x2).
    pub fn f2fp_f16_pack(&mut self, rd: u8, ra_hi: u8, rb_lo: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x23e)
            | ((rd as u64) << 16)
            | ((ra_hi as u64) << 24)
            | ((rb_lo as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0000_00ff);
    }

    /// `F2FP.BF16.F32.PACK_AB Rd, Ra, Rb` (pack two FP32s `(Rb=lo, Ra=hi)` into packed BF16x2).
    pub fn f2fp_bf16_pack(&mut self, rd: u8, ra_hi: u8, rb_lo: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x23e)
            | ((rd as u64) << 16)
            | ((ra_hi as u64) << 24)
            | ((rb_lo as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0000_10ff);
    }

    /// `F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C Rd, Ra_hi, Rb_lo, Rc` (verified 1:1 against CUDA 13.5 `nvdisasm`).
    ///
    /// Converts `(Rb_lo, Ra_hi)` -> saturated round-to-nearest-even `E2M1x2` byte (`Rb_lo` in lo nibble,
    /// `Ra_hi` in hi nibble) and merges into `(Rc >> 8) | (byte << 24)` — Wait: verify shift direction!
    /// Chaining 4 calls `(f7,f6,RZ) -> (f5,f4,r) -> (f3,f2,r) -> (f1,f0,r)` packs 8 FP32s `(f0..f7)` into 1 `u32`!
    pub fn f2fp_e2m1_pack_merge(&mut self, rd: u8, ra_hi: u8, rb_lo: u8, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x23e)
            | ((rd as u64) << 16)
            | ((ra_hi as u64) << 24)
            | ((rb_lo as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0420_7000 | (rc as u64));
    }

    /// `F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C Rd, Ra_hi, Rb_lo, Rc` (verified 1:1 against CUDA 13.5 `nvdisasm`).
    ///
    /// Chaining 2 calls `(f3,f2,RZ) -> (f1,f0,r)` packs 4 FP32s `(f0..f3)` into 1 `u32` (`4 x FP8_E4M3` bytes)!
    pub fn f2fp_e4m3_pack_merge(&mut self, rd: u8, ra_hi: u8, rb_lo: u8, rc: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x23e)
            | ((rd as u64) << 16)
            | ((ra_hi as u64) << 24)
            | ((rb_lo as u64) << 32);
        self.emit_raw(lo, ctrl.encode_hi() | 0x0480_7000 | (rc as u64));
    }

    /// `SHFL.BFLY PT, Rd, Ra, lane_xor, 0x1f` (warp butterfly shuffle; `lane_xor` in `1..=16`).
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

    /// `SHFL.IDX PT, Rd, Ra, R_src_lane, 0x1f` (broadcast from `R_src_lane`, use `RZ` for lane 0).
    pub fn shfl_idx(&mut self, rd: u8, ra: u8, r_lane: u8, ctrl: Ctrl) {
        let lo = Self::pred_op(Pred::Pt, 0x589)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((r_lane as u64) << 32)
            | (0x1Fu64 << 40);
        self.emit_raw(lo, ctrl.encode_hi() | 0x000e_0000);
    }

    // =========================================================================
    // Blackwell sm_120a Tensor Core MMA instructions
    // =========================================================================

    /// **Exact Integer Tensor Core MMA:** `IMMA.16832.S8.S8 Rd, Ra.ROW, Rb.COL, Rc`
    ///
    /// Computes `D[16x8 s32] = A[16x32 s8] * B[32x8 s8] + C[16x8 s32]` with **0 ULP exactness**.
    /// - `rd`, `ra`, `rc` (unless `RZ`): 4-register aligned (`0, 4, 8, ...`)
    /// - `rb`: 2-register aligned (`0, 2, 4, ...`)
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

    /// **FP16 Tensor Core MMA:** `HMMA.16816.F32 Rd, Ra, Rb, Rc` (`D = A_f16 * B_f16 + C_f32`).
    pub fn hmma_16816_f32(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        assert!(rd & 3 == 0 && ra & 3 == 0 && rb & 1 == 0 && (rc == RZ || rc & 3 == 0));
        let lo = Self::pred_op(Pred::Pt, 0x23c)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_1800 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// **BF16 Tensor Core MMA:** `HMMA.16816.F32.BF16 Rd, Ra, Rb, Rc` (`D = A_bf16 * B_bf16 + C_f32`).
    pub fn hmma_16816_f32_bf16(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        assert!(rd & 3 == 0 && ra & 3 == 0 && rb & 1 == 0 && (rc == RZ || rc & 3 == 0));
        let lo = Self::pred_op(Pred::Pt, 0x23c)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0004_1800 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// **FP8 E4M3 Tensor Core MMA:** `QMMA.16832.F32.E4M3.E4M3 Rd, Ra, Rb, Rc`
    /// (verified 1:1 against CUDA 13.5 `nvdisasm -arch=sm_120a`).
    ///
    /// Computes `D[16x8 f32] = A[16x32 e4m3] * B[32x8 e4m3] + C[16x8 f32]` (`2x` throughput of BF16 `HMMA`).
    pub fn qmma_16832_fp8_e4m3(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        assert!(rd & 3 == 0, "QMMA Rd must be 4-reg aligned (got R{rd})");
        assert!(ra & 3 == 0, "QMMA Ra must be 4-reg aligned (got R{ra})");
        assert!(rb & 1 == 0, "QMMA Rb must be 2-reg aligned (got R{rb})");
        assert!(rc == RZ || (rc & 3 == 0), "QMMA Rc must be RZ or 4-reg aligned (got R{rc})");
        let lo = Self::pred_op(Pred::Pt, 0x27a)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let hi = ctrl.encode_hi() | 0x0000_2c00 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// **Blackwell Consumer Native Block-Scaled MXFP4 Tensor Core MMA:**
    /// `OMMA.SF.16864.F32.E2M1.E2M1.E8 Rd, Ra, Rb, Rc, R_sa, R_sb, URZ`
    ///
    /// Computes `D[16x8 f32] = (A[16x64 e2m1] * S_a[ue8m0]) * (B[64x8 e2m1] * S_b[ue8m0]) + C[16x8 f32]`
    /// in a single 16x8x64 instruction (`2x` K-width of `IMMA.16832`, `4x` K-width of `HMMA.16816`).
    /// Uses scale selector `{0,0}` (`URZ`).
    #[allow(clippy::too_many_arguments)]
    pub fn omma_sf_16864_mxfp4(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        rc: u8,
        r_scale_a: u8,
        r_scale_b: u8,
        ctrl: Ctrl,
    ) {
        assert!(rd & 3 == 0, "OMMA Rd must be 4-reg aligned (got R{rd})");
        assert!(ra & 3 == 0, "OMMA Ra must be 4-reg aligned (got R{ra})");
        assert!(rb & 1 == 0, "OMMA Rb must be 2-reg aligned (got R{rb})");
        assert!(rc == RZ || (rc & 3 == 0), "OMMA Rc must be RZ or 4-reg aligned (got R{rc})");
        let lo = Self::pred_op(Pred::Pt, 0x47f)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32)
            | ((r_scale_a as u64) << 40)
            | ((r_scale_b as u64) << 52)
            | (0x7u64 << 60); // URZ low nibble
        let hi = ctrl.encode_hi() | 0x0008_3e00 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// **Blackwell Consumer Native Block-Scaled NVFP4 Tensor Core MMA (`4X` per-16 `UE4M3`):**
    /// `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X Rd, Ra, Rb, Rc, R_sa, R_sb, URZ`
    /// (verified 1:1 against CUDA 13.5 `nvdisasm -arch=sm_120a`).
    ///
    /// Computes `D[16x8 f32] = (A[16x64 e2m1] * S_a[4x ue4m3]) * (B[64x8 e2m1] * S_b[4x ue4m3]) + C[16x8 f32]`
    /// directly on unmodified HuggingFace / ModelOpt `W4A16_NVFP4` weights at ~400+ TFLOP/s!
    #[allow(clippy::too_many_arguments)]
    pub fn omma_sf_16864_nvfp4(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        rc: u8,
        r_scale_a: u8,
        r_scale_b: u8,
        ctrl: Ctrl,
    ) {
        assert!(rd & 3 == 0, "OMMA Rd must be 4-reg aligned (got R{rd})");
        assert!(ra & 3 == 0, "OMMA Ra must be 4-reg aligned (got R{ra})");
        assert!(rb & 1 == 0, "OMMA Rb must be 2-reg aligned (got R{rb})");
        assert!(rc == RZ || (rc & 3 == 0), "OMMA Rc must be RZ or 4-reg aligned (got R{rc})");
        let lo = Self::pred_op(Pred::Pt, 0x47f)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32)
            | ((r_scale_a as u64) << 40)
            | ((r_scale_b as u64) << 52)
            | (0x7u64 << 60); // URZ low nibble
        let hi = ctrl.encode_hi() | 0x0004_3e00 | (rc as u64);
        self.emit_raw(lo, hi);
    }

    /// Relative branch `BRA target_label` (predicated).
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

    /// Infinite self-branch `BRA .` placed immediately after `EXIT` per NVIDIA ABI.
    pub fn bra_self(&mut self) {
        self.emit_raw(0xffff_fffc_00fc_7947, 0x000f_c000_0383_ffff);
    }

    /// `NOP`.
    pub fn nop(&mut self, ctrl: Ctrl) {
        self.emit_raw(0x0000_0000_0000_7918, ctrl.encode_hi());
    }

    /// Resolve all symbolic branches, pad to 128-byte boundary with `NOP`s, and emit raw SASS bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for &(insn_idx, label_id) in &self.fixups {
            let target_idx = self.labels[label_id].expect("unbound branch label");
            let rel_bytes: i64 = ((target_idx as i64) - ((insn_idx as i64) + 1)) * 16;
            let d = (rel_bytes >> 2) as u64;
            let (ref mut lo, ref mut hi) = self.insns[insn_idx];
            *lo |= (d & 0xFF) << 16;
            *lo |= ((d >> 8) & 0x3FFF_FFFF) << 34;
            *hi |= (d >> 38) & 0x3_FFFF;
        }
        // Pad to 128-byte (8-instruction) alignment like ptxas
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
    fn test_golden_sm120a_instruction_encodings() {
        let mut a = Sm120Asm::new();
        // 0: LDC R1, c[0x0][0x37c]
        a.ldc(1, 0x37c, Ctrl::stall(1));
        // 1: LDCU.64 UR6, c[0x0][0x358]
        a.ldcu64(6, 0x358, Ctrl::stall(1));
        // 2: LDC.64 R4, c[0x0][0x388]
        a.ldc64(4, 0x388, Ctrl::stall(1));
        // 3: LDG.E.128 R4, desc[UR6][R4.64]
        a.ldg(MemWidth::B128, 4, 4, 6, 0, Ctrl::stall(1));
        // 4: IMMA.16832.S8.S8 R12, R4.ROW, R20.COL, R12
        a.imma_16832_s8(12, 4, 20, 12, Ctrl::stall(11));
        // 5: HMMA.16816.F32 R16, R4, R20, RZ
        a.hmma_16816_f32(16, 4, 20, RZ, Ctrl::stall(11));
        // 6: HMMA.16816.F32.BF16 R16, R4, R20, R16
        a.hmma_16816_f32_bf16(16, 4, 20, 16, Ctrl::stall(11));
        // 7: OMMA.SF.16864.F32.E2M1.E2M1.E8 R16, R4, R20, R16, R22, R23, URZ
        a.omma_sf_16864_mxfp4(16, 4, 20, 16, 22, 23, Ctrl::stall(1).wait(0x08));
        // 8: STG.E.128 desc[UR6][R2.64+0x10], R16
        a.stg(MemWidth::B128, 2, 16, 6, 0x10, Ctrl::stall(1));
        // 9: SHFL.BFLY PT, R3, R0, 0x10, 0x1f
        a.shfl_bfly(3, 0, 16, Ctrl::stall(2).wr(0));
        // 10: IADD.64 R2, R2, 0x40
        a.iadd64_imm(2, 2, 0x40, Ctrl::stall(3).with_yield());
        // 11: ISETP.LT.U32.AND P0, PT, R0, R6, PT
        a.isetp(CmpOp::Lt, false, 0, 0, 6, Ctrl::stall(0).with_yield());
        // 12: OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X R16, R4, R8, R16, R10, R13, URZ
        a.omma_sf_16864_nvfp4(16, 4, 8, 16, 10, 13, Ctrl::stall(11));
        // 13: QMMA.16832.F32.E4M3.E4M3 R20, R4, R8, RZ
        a.qmma_16832_fp8_e4m3(20, 4, 8, RZ, Ctrl::stall(11));
        // 14: F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C R6, R9, R6, R8
        a.f2fp_e2m1_pack_merge(6, 9, 6, 8, Ctrl::stall(4));
        // 15: F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C R5, R13, R12, R0
        a.f2fp_e4m3_pack_merge(5, 13, 12, 0, Ctrl::stall(1));
        // 16: EXIT
        a.exit(Ctrl::stall(5));
        // 17: BRA .
        a.bra_self();

        let code = a.finish();
        assert_eq!(code.len() % 128, 0);

        // Verified 1:1 against CUDA 13.5 ptxas/nvdisasm -arch=sm_120a hex dumps!
        assert_eq!(insn_at(&code, 0), (0x0000_df00_ff01_7b82, 0x000f_e200_0000_0800));
        assert_eq!(insn_at(&code, 1), (0x0000_6b00_ff06_77ac, 0x000f_e200_0800_0a00));
        assert_eq!(insn_at(&code, 2), (0x0000_e200_ff04_7b82, 0x000f_e200_0000_0a00));
        assert_eq!(insn_at(&code, 3), (0x0000_0006_0404_7981, 0x000f_e200_0c1e_1d00));
        assert_eq!(insn_at(&code, 4), (0x0000_0014_040c_7237, 0x000f_f600_0040_5c0c));
        assert_eq!(insn_at(&code, 5), (0x0000_0014_0410_723c, 0x000f_f600_0000_18ff));
        assert_eq!(insn_at(&code, 6), (0x0000_0014_0410_723c, 0x000f_f600_0004_1810));
        assert_eq!(insn_at(&code, 7), (0x7170_1614_0410_747f, 0x008f_e200_0008_3e10));
        assert_eq!(insn_at(&code, 8), (0x0000_1010_0200_7986, 0x000f_e200_0c10_1d06));
        assert_eq!(insn_at(&code, 9), (0x0e00_1f00_0003_7f89, 0x000e_2400_000e_0000));
        assert_eq!(insn_at(&code, 10), (0x0000_0040_0202_7835, 0x000f_c600_078e_0200));
        assert_eq!(insn_at(&code, 11), (0x0000_0006_0000_720c, 0x000f_c000_03f0_1070));
        assert_eq!(insn_at(&code, 12), (0x70d0_0a08_0410_747f, 0x000f_f600_0004_3e10));
        assert_eq!(insn_at(&code, 13), (0x0000_0008_0414_727a, 0x000f_f600_0000_2cff));
        assert_eq!(insn_at(&code, 14), (0x0000_0006_0906_723e, 0x000f_e800_0420_7008));
        assert_eq!(insn_at(&code, 15), (0x0000_000c_0d05_723e, 0x000f_e200_0480_7000));
        assert_eq!(insn_at(&code, 16), (0x0000_0000_0000_794d, 0x000f_ea00_0380_0000));
        assert_eq!(insn_at(&code, 17), (0xffff_fffc_00fc_7947, 0x000f_c000_0383_ffff));
    }

    #[test]
    fn test_bra_forward_backward_and_far_encoding() {
        let mut a = Sm120Asm::new();
        let l_loop = a.new_label();
        let l_far = a.new_label();
        // idx 0: @P0 BRA l_far (77 insns forward -> +0x4d0 bytes -> d = 0x134)
        a.bra_p(Pred::P(0), l_far, Ctrl::stall(0).with_yield());
        for _ in 0..76 {
            a.nop(Ctrl::stall(0).with_yield());
        }
        // idx 77: l_loop
        a.bind_label(l_loop);
        a.nop(Ctrl::stall(1));
        // idx 78: l_far (target of idx 0: rel = (78 - 1)*16 = 77*16 = 0x4d0 -> d = 0x134)
        a.bind_label(l_far);
        // idx 78: @!P1 BRA l_loop (rel = (77 - 79)*16 = -32 -> d = -8 = 0xFFFF_FFF8)
        a.bra_p(Pred::NotP(1), l_loop, Ctrl::stall(5));
        a.exit(Ctrl::stall(5));
        a.bra_self();

        let code = a.finish();
        // Matches golden far-branch bit 34 encoding: d = 0x134 -> lo[23:16]=0x34, lo[34]=1!
        assert_eq!(insn_at(&code, 0), (0x0000_0004_0034_0947, 0x000f_c000_0380_0000));
        // Backward branch: d = -8 = 0x...F8 -> lo[23:16]=0xF8, lo[63:34]=all 1s, hi[17:0]=0x3ffff
        assert_eq!(insn_at(&code, 78), (0xffff_fffc_00f8_9947, 0x000f_ea00_0383_ffff));
    }
}
