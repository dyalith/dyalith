//! Complete pure-Rust NVIDIA Volta (`GV100` / `sm_70`) 128-bit SASS assembler.
//!
//! Zero external crates, zero `ptxas`, zero CUDA libraries.
//! Every instruction encoding matches Volta GV100 hardware and is verified against `nvdisasm -b SM70`.

#![allow(dead_code)]

use crate::sass_hmma::HmmaLayout;

/// Special register numbers for `S2R` / `CS2R` on Volta `sm_70`.
pub const SR_LANEID: u8 = 0x00;
pub const SR_TID_X: u8 = 0x21;
pub const SR_TID_Y: u8 = 0x22;
pub const SR_TID_Z: u8 = 0x23;
pub const SR_CTAID_X: u8 = 0x25;
pub const SR_CTAID_Y: u8 = 0x26;
pub const SR_CTAID_Z: u8 = 0x27;
pub const SR_CLOCKLO: u8 = 0x50;
pub const SR_GLOBALTIMERLO: u8 = 0x52;
pub const SRZ: u8 = 0xFF;

/// Zero GPR (`RZ`) and Always-True predicate (`PT`).
pub const RZ: u8 = 255;
pub const PT: u8 = 7;

/// Volta `sm_70` operand `.reuse` register-cache hint bits (`hi[60:58]`).
/// Verified bit-exact against `ptxas -arch=sm_70` + `nvdisasm -hex` and checked by `audit_sass`:
/// - `REUSE_A` (`0b001`, bit 58): reuse `src0` (`Ra`)
/// - `REUSE_B` (`0b010`, bit 59): reuse `src1` (`Rb`)
/// - `REUSE_C` (`0b100`, bit 60): reuse `src2` (`Rc`)
pub const REUSE_A: u8 = 0b001;
pub const REUSE_B: u8 = 0b010;
pub const REUSE_C: u8 = 0b100;
pub const REUSE_AB: u8 = REUSE_A | REUSE_B;

/// Predicate operand (guard or source predicate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pred {
    pub idx: u8, // 0..=6 or 7 (PT)
    pub neg: bool,
}

impl Pred {
    pub const TRUE: Self = Self { idx: PT, neg: false };
    pub const FALSE: Self = Self { idx: PT, neg: true };
    pub const fn p(idx: u8) -> Self {
        Self { idx, neg: false }
    }
    pub const fn not_p(idx: u8) -> Self {
        Self { idx, neg: true }
    }
    pub const fn inv(self) -> Self {
        Self { idx: self.idx, neg: !self.neg }
    }
}

/// ALU flexible operand (`src1` or `src2` depending on instruction form).
#[derive(Clone, Copy, Debug)]
pub enum Src {
    Reg(u8),
    Imm(u32),
    /// Constant buffer `c[bank][byte_offset]` (offset must fit in 16 bits; hardware encodes byte_offset >> 2 in [21:6] or raw? Check: byte_offset in bits [53:38] -> bits 38..54 = 16-bit byte offset >> 2? Wait: in Volta `c[0x0][0x160]` encodes `0x5800` at bits 47:32 = `(0x160 >> 2) << 6` = `0x58 << 6` = `0x1600`? NO: `0x160 << 6 = 0x5800`!! Exact!)
    Cbuf(u8, u16),
}

/// Integer comparison ops for `ISETP`.
#[derive(Clone, Copy, Debug)]
pub enum IntCmp {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
}

/// Float comparison ops for `FSETP`.
#[derive(Clone, Copy, Debug)]
pub enum FloatCmp {
    OrdLt = 1,
    OrdEq = 2,
    OrdLe = 3,
    OrdGt = 4,
    OrdNe = 5,
    OrdGe = 6,
}

/// Predicate combining op (`AND`, `OR`, `XOR`).
#[derive(Clone, Copy, Debug)]
pub enum PredOp {
    And = 0,
    Or = 1,
    Xor = 2,
}

/// Memory transfer width in bits.
#[derive(Clone, Copy, Debug)]
pub enum MemSize {
    B8 = 0,
    B16 = 2,
    B32 = 4,
    B64 = 5,
    B128 = 6,
}

/// Explicit Volta `sm_70` scheduling control word (`hi[63:41]`, bits `105..128`).
#[derive(Clone, Copy, Debug)]
pub struct Ctrl {
    /// Stall cycles (`1..=15`; `0` allowed for barriers/branches/NOP).
    pub stall: u8,
    /// If `true`, allow warp scheduler to yield on this instruction (clears `no_yield` bit 45).
    pub yield_: bool,
    /// Write dependency barrier (`0..=5`), or `None` (encodes `7`).
    pub wr_bar: Option<u8>,
    /// Read dependency barrier (`0..=5`), or `None` (encodes `7`).
    pub rd_bar: Option<u8>,
    /// 6-bit bitmask of barriers (`SB0..SB5`) to wait on before issuing.
    pub wait_mask: u8,
    /// Operand reuse cache mask: bit 0 = src0 (`Ra`), bit 1 = src1 (`Rb`), bit 2 = src2 (`Rc`).
    pub reuse: u8,
}

impl Ctrl {
    /// Standard fast-issue ALU control: stall 1, no yield, no barriers.
    pub const fn stall(n: u8) -> Self {
        Self {
            stall: n,
            yield_: false,
            wr_bar: None,
            rd_bar: None,
            wait_mask: 0,
            reuse: 0,
        }
    }

    /// Standard fast-issue with yield enabled (good after long latency / before barrier).
    pub const fn stall_yield(n: u8) -> Self {
        Self {
            stall: n,
            yield_: true,
            wr_bar: None,
            rd_bar: None,
            wait_mask: 0,
            reuse: 0,
        }
    }

    pub const fn with_wr(mut self, bar: u8) -> Self {
        self.wr_bar = Some(bar);
        self
    }

    pub const fn with_rd(mut self, bar: u8) -> Self {
        self.rd_bar = Some(bar);
        self
    }

    pub const fn with_wait(mut self, mask: u8) -> Self {
        self.wait_mask |= mask;
        self
    }

    pub const fn with_reuse(mut self, reuse_mask: u8) -> Self {
        self.reuse = reuse_mask;
        self
    }

    pub const fn reuse_a(mut self) -> Self {
        self.reuse |= REUSE_A;
        self
    }

    pub const fn reuse_b(mut self) -> Self {
        self.reuse |= REUSE_B;
        self
    }

    pub const fn reuse_c(mut self) -> Self {
        self.reuse |= REUSE_C;
        self
    }

    pub const fn reuse_ab(mut self) -> Self {
        self.reuse |= REUSE_AB;
        self
    }

    pub const fn with_yield(mut self, y: bool) -> Self {
        self.yield_ = y;
        self
    }

    #[inline]
    pub const fn encode_hi(self) -> u64 {
        let stall = (self.stall & 0xF) as u64;
        // Hardware bit 109 (hi[45]): 1 = do NOT yield, 0 = yield.
        // Volta TABLES_opex invariant: no_yield=1 is only valid for stall in 1..=11 (0x1C..0x1F & 0x10 are reserved!).
        let no_yield = if self.yield_ || stall == 0 || stall >= 12 { 0u64 } else { 1u64 };
        let wr = match self.wr_bar {
            Some(b) => (b & 7) as u64,
            None => 7u64,
        };
        let rd = match self.rd_bar {
            Some(b) => (b & 7) as u64,
            None => 7u64,
        };
        let wait = (self.wait_mask & 0x3F) as u64;
        let reuse = (self.reuse & 0xF) as u64;
        (stall << 41)
            | (no_yield << 45)
            | (wr << 46)
            | (rd << 49)
            | (wait << 52)
            | (reuse << 58)
    }
}

/// Branch label handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(usize);

struct BranchFixup {
    insn_idx: usize,
    label: Label,
}

/// Pure-Rust Volta (`sm_70`) SASS program builder with label resolution.
pub struct Sm70Asm {
    words: Vec<u64>,
    labels: Vec<Option<usize>>,
    fixups: Vec<BranchFixup>,
    guard: Pred,
}

impl Sm70Asm {
    pub fn new() -> Self {
        Self {
            words: Vec::with_capacity(512),
            labels: Vec::new(),
            fixups: Vec::new(),
            guard: Pred::TRUE,
        }
    }

    pub fn insn_count(&self) -> usize {
        self.words.len() / 2
    }

    pub fn pc_bytes(&self) -> usize {
        self.words.len() * 8
    }

    /// Create an unbound branch label.
    pub fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    /// Bind a label at the current instruction offset.
    pub fn bind(&mut self, lbl: Label) {
        assert!(self.labels[lbl.0].is_none(), "label already bound");
        self.labels[lbl.0] = Some(self.insn_count());
    }

    /// Temporarily emit instructions guarded by predicate `p`.
    pub fn guarded<F: FnOnce(&mut Self)>(&mut self, p: Pred, f: F) {
        let prev = self.guard;
        self.guard = p;
        f(self);
        self.guard = prev;
    }

    #[inline]
    fn guard_bits(p: Pred) -> u64 {
        (((p.idx & 7) as u64) << 12) | ((p.neg as u64) << 15)
    }

    #[inline]
    pub fn emit_raw(&mut self, lo: u64, hi: u64) {
        self.words.push(lo);
        self.words.push(hi);
    }

    #[inline]
    fn emit_with_pred(&mut self, pred: Pred, lo_no_pred: u64, hi_no_ctrl: u64, ctrl: Ctrl) {
        let lo = (lo_no_pred & !(0xFu64 << 12)) | Self::guard_bits(pred);
        let hi = hi_no_ctrl | ctrl.encode_hi();
        self.emit_raw(lo, hi);
    }

    /// Encode generic Volta 3-operand ALU instruction (`encode_alu` in sm_70):
    /// - `src0` (optional): GPR in `lo[31:24]`
    /// - `src1`, `src2`: at most one may be `Imm` or `Cbuf`
    fn emit_alu(
        &mut self,
        opcode9: u16,
        dst: Option<u8>,
        src0: Option<u8>,
        src1: Option<Src>,
        src2: Option<Src>,
        extra_hi: u64,
        ctrl: Ctrl,
    ) {
        assert!(opcode9 < 0x200);
        let mut lo: u64 = (opcode9 as u64) | Self::guard_bits(self.guard);
        let mut hi: u64 = extra_hi | ctrl.encode_hi();

        if let Some(d) = dst {
            lo |= (d as u64) << 16;
        }
        if let Some(r0) = src0 {
            lo |= (r0 as u64) << 24;
        }

        let encode_cbuf = |bank: u8, byte_off: u16| -> u64 {
            // bits 38..54 = byte_off (16 bits), bits 54..59 = bank (5 bits)
            (((byte_off as u64) & 0xFFFF) << 38) | (((bank as u64) & 0x1F) << 54)
        };

        let form: u64 = match src2 {
            None | Some(Src::Reg(_)) => {
                if let Some(Src::Reg(r2)) = src2 {
                    hi |= r2 as u64; // bits 64..72
                }
                match src1 {
                    None => 1,
                    Some(Src::Reg(r1)) => {
                        lo |= (r1 as u64) << 32;
                        1
                    }
                    Some(Src::Imm(imm)) => {
                        lo |= (imm as u64) << 32;
                        4
                    }
                    Some(Src::Cbuf(bank, off)) => {
                        lo |= encode_cbuf(bank, off);
                        5
                    }
                }
            }
            Some(Src::Imm(imm2)) => {
                lo |= (imm2 as u64) << 32;
                if let Some(Src::Reg(r1)) = src1 {
                    hi |= r1 as u64;
                } else if src1.is_some() {
                    panic!("ALU cannot have two non-reg sources");
                }
                2
            }
            Some(Src::Cbuf(bank, off)) => {
                lo |= encode_cbuf(bank, off);
                if let Some(Src::Reg(r1)) = src1 {
                    hi |= r1 as u64;
                } else if src1.is_some() {
                    panic!("ALU cannot have two non-reg sources");
                }
                3
            }
        };

        lo |= form << 9;
        self.emit_raw(lo, hi);
    }

    // =========================================================================
    // Special / Control instructions
    // =========================================================================

    /// Required Volta HW WAR emitted near kernel start: `@!PT SHFL.IDX PT, RZ, RZ, RZ, RZ`.
    pub fn shfl_war(&mut self) {
        self.emit_raw(0x0000_00ff_ffff_f389, 0x000f_e200_000e_00ff);
    }

    /// `S2R Rd, SR` (note: variable latency — tag `ctrl.with_wr(sb)` and wait before reading `Rd`!).
    pub fn s2r(&mut self, rd: u8, sr: u8, ctrl: Ctrl) {
        let lo = 0x0919u64 | ((rd as u64) << 16);
        let hi = (sr as u64) << 8; // bits 72..80
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `CS2R.64 Rd, SR` — reads 64-bit special register pair (e.g. `SR_CLOCKLO=0x50`, `SR_GLOBALTIMERLO=0x52`, `SRZ=0xFF`).
    pub fn cs2r_64(&mut self, rd_even: u8, sr: u8, ctrl: Ctrl) {
        assert!(rd_even % 2 == 0, "CS2R.64 destination must be even-aligned");
        let lo = 0x0805u64 | ((rd_even as u64) << 16);
        let hi = ((sr as u64) << 8) | (1u64 << 16); // idx=sr, bit 80 = .64
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `CS2R.64 Rd, SRZ` — zeroes the aligned register pair `(Rd, Rd+1)` in 1 cycle!
    pub fn cs2r_zero64(&mut self, rd_even: u8, ctrl: Ctrl) {
        self.cs2r_64(rd_even, SRZ, ctrl);
    }

    /// `MOV Rd, src` (`src` = Reg / Imm / Cbuf).
    pub fn mov(&mut self, rd: u8, src: Src, ctrl: Ctrl) {
        // quad_lanes = 0xF at bits 75:72 -> hi[11:8] = 0xF
        self.emit_alu(0x002, Some(rd), None, Some(src), None, 0xFu64 << 8, ctrl);
    }

    /// `BAR.SYNC 0x0` (CTA threadblock barrier).
    pub fn bar_sync(&mut self, ctrl: Ctrl) {
        self.emit_with_pred(self.guard, 0x0b1d, 0, ctrl);
    }

    /// `BRA label` (guarded by `pred`).
    pub fn bra(&mut self, pred: Pred, target: Label, ctrl: Ctrl) {
        let idx = self.insn_count();
        self.fixups.push(BranchFixup { insn_idx: idx, label: target });
        // bits 89:87 (hi[25:23]) = PT (7) for unconditional branch condition; guard predicate controls jump
        let hi = 7u64 << 23;
        self.emit_with_pred(pred, 0x0947, hi, ctrl);
    }

    /// `EXIT` (terminates thread).
    pub fn exit(&mut self, ctrl: Ctrl) {
        let hi = 7u64 << 23; // PT
        self.emit_with_pred(self.guard, 0x094d, hi, ctrl);
    }

    /// `BRA .` (standard Volta post-EXIT loop guard).
    pub fn bra_self(&mut self) {
        self.emit_raw(0xffff_fff0_0000_7947, 0x000f_c000_0383_ffff);
    }

    /// `NOP`.
    pub fn nop(&mut self, ctrl: Ctrl) {
        self.emit_with_pred(self.guard, 0x0918, 0, ctrl);
    }

    // =========================================================================
    // Integer ALU & Address Arithmetic
    // =========================================================================

    /// `IMAD[.U32|.S32] Rd, Ra, Sb, Sc` -> `Rd = Ra * Sb + Sc` (low 32 bits).
    pub fn imad(&mut self, rd: u8, ra: u8, sb: Src, sc: Src, signed: bool, ctrl: Ctrl) {
        // bit 73 (hi[9]) = signed; pred_dst bits 83:81 = PT (7<<17); pred_src bits 90:87 = !PT (0xF<<23)
        let extra_hi = ((signed as u64) << 9) | (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x024, Some(rd), Some(ra), Some(sb), Some(sc), extra_hi, ctrl);
    }

    /// `IMAD.WIDE[.U32|.S32] Rd_even, Ra, Sb, Sc64` -> `Rd[63:0] = Ra * Sb + Sc64`.
    pub fn imad_wide(&mut self, rd_even: u8, ra: u8, sb: Src, sc: Src, signed: bool, ctrl: Ctrl) {
        assert!(rd_even % 2 == 0, "IMAD.WIDE destination must be even-aligned");
        let extra_hi = ((signed as u64) << 9) | (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x025, Some(rd_even), Some(ra), Some(sb), Some(sc), extra_hi, ctrl);
    }

    /// `IADD3 Rd, [P_carry_out,] Ra, Sb, Sc`.
    pub fn iadd3(
        &mut self,
        rd: u8,
        ra: u8,
        sb: Src,
        sc: Src,
        carry_out: Option<u8>,
        ctrl: Ctrl,
    ) {
        // carry_in0 (87..90, not=90) = !PT (0xF << 23)
        // carry_in1 (77..80, not=80) = !PT (0xF << 13)
        // overflow0 (81..84) = carry_out or 7; overflow1 (84..87) = 7
        assert!(!matches!(sc, Src::Imm(_)), "IADD3 immediate must be in sb (form=4), never sc (form=2)");
        let ov0 = carry_out.unwrap_or(PT) as u64;
        let extra_hi = (0xFu64 << 23) | (0xFu64 << 13) | (ov0 << 17) | (7u64 << 20);
        self.emit_alu(0x010, Some(rd), Some(ra), Some(sb), Some(sc), extra_hi, ctrl);
    }

    /// `IADD3.X Rd, [P_carry_out,] Ra, Sb, Sc, P_carry_in` (multi-limb 32-bit add with carry-in and optional carry-out).
    /// Verified bit-exact against `ptxas -arch=sm_70` + `nvdisasm -hex` (`0x0071_e400` for P0 in/out).
    pub fn iadd3_x_carry(
        &mut self,
        rd: u8,
        ra: u8,
        sb: Src,
        sc: Src,
        carry_in: Pred,
        carry_out: Option<u8>,
        ctrl: Ctrl,
    ) {
        let c0 = ((carry_in.idx & 7) as u64) | ((carry_in.neg as u64) << 3);
        let ov0 = carry_out.unwrap_or(PT) as u64;
        let extra_hi = (1u64 << 10) | (c0 << 23) | (0xFu64 << 13) | (ov0 << 17) | (7u64 << 20);
        self.emit_alu(0x010, Some(rd), Some(ra), Some(sb), Some(sc), extra_hi, ctrl);
    }

    /// `IADD3.X Rd, Ra, Sb, Sc, P_carry_in` (high 32 bits of 64-bit add).
    pub fn iadd3_x(
        &mut self,
        rd: u8,
        ra: u8,
        sb: Src,
        sc: Src,
        carry_in: Pred,
        ctrl: Ctrl,
    ) {
        self.iadd3_x_carry(rd, ra, sb, sc, carry_in, None, ctrl);
    }

    /// `LEA Rd, [P_carry,] Ra, Sb, shift` -> `Rd = (Ra << shift) + Sb`.
    pub fn lea(&mut self, rd: u8, ra: u8, sb: Src, shift: u8, carry_out: Option<u8>, ctrl: Ctrl) {
        assert!(shift < 32);
        let ov = carry_out.unwrap_or(PT) as u64;
        // bits 79:75 = shift; overflow = ov (83:81); carry_in (90:87) = !PT (0xF<<23)
        let extra_hi = ((shift as u64) << 11) | (ov << 17) | (0xFu64 << 23);
        self.emit_alu(0x011, Some(rd), Some(ra), Some(sb), Some(Src::Reg(RZ)), extra_hi, ctrl);
    }

    /// `LEA.HI.X Rd, Ra_lo, Sb_hi, Ra_hi, shift, P_carry_in`.
    pub fn lea_hi_x(
        &mut self,
        rd: u8,
        ra_lo: u8,
        sb_hi: Src,
        ra_hi: u8,
        shift: u8,
        carry_in: Pred,
        ctrl: Ctrl,
    ) {
        assert!(shift < 32);
        let c0 = ((carry_in.idx & 7) as u64) | ((carry_in.neg as u64) << 3);
        // bit 74 (hi[10]) = .X; bits 79:75 (hi[15:11]) = shift; bit 80 (hi[16]) = .HI;
        // overflow (83:81) = 7; carry_in (90:87) = c0
        let extra_hi = (1u64 << 10)
            | ((shift as u64) << 11)
            | (1u64 << 16)
            | (7u64 << 17)
            | (c0 << 23);
        self.emit_alu(0x011, Some(rd), Some(ra_lo), Some(sb_hi), Some(Src::Reg(ra_hi)), extra_hi, ctrl);
    }

    /// `LOP3.LUT Rd, Ra, Sb, Rc, lut, !PT`.
    /// Common LUTs (A=0xF0, B=0xCC, C=0xAA):
    /// - `A & B`: `0xC0`
    /// - `A | B`: `0xFC`
    /// - `A ^ B`: `0x3C`
    /// - `(A & B) | C`: `0xEA`
    /// - `(A & B) | (~B & C)` (bit select): `0xE2`
    /// - `(A & B) ^ C`: `0x6A`
    pub fn lop3(&mut self, rd: u8, ra: u8, sb: Src, rc: u8, lut: u8, ctrl: Ctrl) {
        // bits 79:72 (hi[15:8]) = lut; pred_dst (83:81) = 7; pred_src (90:87) = !PT (0xF << 23)
        let extra_hi = ((lut as u64) << 8) | (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x012, Some(rd), Some(ra), Some(sb), Some(Src::Reg(rc)), extra_hi, ctrl);
    }

    /// `SHF.L.U32 Rd, Ra, shift, Rc` -> `(Ra << shift)` (low 32 bits of 64-bit funnel left shift).
    pub fn shf_l(&mut self, rd: u8, ra: u8, shift: Src, rc: u8, ctrl: Ctrl) {
        // data_type U32 = 3 at bits 74:73 (hi[10:9]); wrap=0 (75); right=0 (76); dst_high=0 (80)
        let extra_hi = 3u64 << 9;
        self.emit_alu(0x019, Some(rd), Some(ra), Some(shift), Some(Src::Reg(rc)), extra_hi, ctrl);
    }

    /// `SHF.L.U32.HI Rd, lo_reg, shift, hi_reg` -> high 32 bits of `((hi_reg << 32) | lo_reg) << clamp(shift, 32)`.
    /// Verified bit-exact against `ptxas -arch=sm_70` + `nvdisasm -hex` (`0x0001_0600`).
    pub fn shf_l_hi(&mut self, rd: u8, lo_reg: u8, shift: Src, hi_reg: u8, ctrl: Ctrl) {
        let extra_hi = (3u64 << 9) | (1u64 << 16);
        self.emit_alu(0x019, Some(rd), Some(lo_reg), Some(shift), Some(Src::Reg(hi_reg)), extra_hi, ctrl);
    }

    /// `SHF.R.U32 Rd, lo_reg, shift, hi_reg` -> low 32 bits of `((hi_reg << 32) | lo_reg) >> clamp(shift, 32)`.
    /// Verified bit-exact against `ptxas -arch=sm_70` + `nvdisasm -hex` (`0x0000_1600`).
    pub fn shf_r_u32_lo(&mut self, rd: u8, lo_reg: u8, shift: Src, hi_reg: u8, ctrl: Ctrl) {
        let extra_hi = (3u64 << 9) | (1u64 << 12);
        self.emit_alu(0x019, Some(rd), Some(lo_reg), Some(shift), Some(Src::Reg(hi_reg)), extra_hi, ctrl);
    }

    /// `SHF.R.U32.HI Rd, Ra, shift, Rc` -> logical right shift `Rc >> shift` when `ra = RZ`.
    pub fn shf_r_u32(&mut self, rd: u8, lo_reg: u8, shift: Src, hi_reg: u8, ctrl: Ctrl) {
        // data_type U32 = 3 at hi[10:9]; right=1 at hi[12]; dst_high=1 at hi[16]
        let extra_hi = (3u64 << 9) | (1u64 << 12) | (1u64 << 16);
        self.emit_alu(0x019, Some(rd), Some(lo_reg), Some(shift), Some(Src::Reg(hi_reg)), extra_hi, ctrl);
    }

    /// `SHF.R.S32.HI Rd, lo_reg, shift, hi_reg` (arithmetic right shift of `hi_reg` when `lo_reg == RZ`).
    /// Verified bit-exact against `ptxas -arch=sm_70` (`0x0001_1400`).
    pub fn shf_r_s32(&mut self, rd: u8, lo_reg: u8, shift: Src, hi_reg: u8, ctrl: Ctrl) {
        let extra_hi = (2u64 << 9) | (1u64 << 12) | (1u64 << 16);
        self.emit_alu(0x019, Some(rd), Some(lo_reg), Some(shift), Some(Src::Reg(hi_reg)), extra_hi, ctrl);
    }

    /// `PRMT Rd, Ra, sel, Rc` (byte permute across 64-bit `[Rc:Ra]`).
    pub fn prmt(&mut self, rd: u8, ra: u8, sel: Src, rc: u8, ctrl: Ctrl) {
        self.emit_alu(0x016, Some(rd), Some(ra), Some(sel), Some(Src::Reg(rc)), 0, ctrl);
    }

    /// `SEL Rd, Ra, Sb, pred` -> `pred ? Ra : Sb`.
    pub fn sel(&mut self, rd: u8, ra: u8, sb: Src, pred: Pred, ctrl: Ctrl) {
        let ps = ((pred.idx & 7) as u64) | ((pred.neg as u64) << 3);
        let extra_hi = ps << 23;
        self.emit_alu(0x007, Some(rd), Some(ra), Some(sb), None, extra_hi, ctrl);
    }

    /// `ISETP.<cmp>.<U32|S32>.<AND|OR|XOR> Pd, PT, Ra, Sb, accum_pred`.
    #[allow(clippy::too_many_arguments)]
    pub fn isetp(
        &mut self,
        pd: u8,
        cmp: IntCmp,
        signed: bool,
        ra: u8,
        sb: Src,
        accum: Pred,
        op: PredOp,
        ctrl: Ctrl,
    ) {
        // low_cmp (71:68) = PT (7 << 4)
        // bit 72 (hi[8]) = ex(0)
        // bit 73 (hi[9]) = signed
        // bits 75:74 (hi[11:10]) = set_op
        // bits 78:76 (hi[14:12]) = cmp_op
        // bits 83:81 (hi[19:17]) = pd
        // bits 86:84 (hi[22:20]) = PT (7)
        // bits 90:87 (hi[26:23]) = accum
        let acc = ((accum.idx & 7) as u64) | ((accum.neg as u64) << 3);
        let extra_hi = (7u64 << 4)
            | ((signed as u64) << 9)
            | ((op as u64) << 10)
            | ((cmp as u64) << 12)
            | (((pd & 7) as u64) << 17)
            | (7u64 << 20)
            | (acc << 23);
        self.emit_alu(0x00c, None, Some(ra), Some(sb), None, extra_hi, ctrl);
    }

    /// `FSETP.<cmp>.AND Pd, PT, Ra, Sb, accum`.
    #[allow(clippy::too_many_arguments)]
    pub fn fsetp(
        &mut self,
        pd: u8,
        cmp: FloatCmp,
        ra: u8,
        sb: Src,
        accum: Pred,
        op: PredOp,
        ctrl: Ctrl,
    ) {
        let acc = ((accum.idx & 7) as u64) | ((accum.neg as u64) << 3);
        let extra_hi = ((op as u64) << 10)
            | ((cmp as u64) << 12)
            | (((pd & 7) as u64) << 17)
            | (7u64 << 20)
            | (acc << 23);
        self.emit_alu(0x00b, None, Some(ra), Some(sb), None, extra_hi, ctrl);
    }

    // =========================================================================
    // Floating-Point & Tensor Core (HMMA.884)
    // =========================================================================

    /// `FFMA Rd, Ra, Sb, Sc` -> `Rd = Ra * Sb + Sc` (FP32 RN).
    pub fn ffma(&mut self, rd: u8, ra: u8, sb: Src, sc: Src, ctrl: Ctrl) {
        self.emit_alu(0x023, Some(rd), Some(ra), Some(sb), Some(sc), 0, ctrl);
    }

    /// `FMUL Rd, Ra, Sb` -> `Rd = Ra * Sb` (FP32 RN).
    pub fn fmul(&mut self, rd: u8, ra: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = 0x4u64 << 20; // bits 86:84 = 4 (PDIV=1)
        self.emit_alu(0x020, Some(rd), Some(ra), Some(sb), Some(Src::Reg(RZ)), extra_hi, ctrl);
    }

    /// `FADD Rd, Ra, Sb` -> `Rd = Ra + Sb` (FP32 RN).
    pub fn fadd(&mut self, rd: u8, ra: u8, sb: Src, ctrl: Ctrl) {
        self.emit_alu(0x021, Some(rd), Some(ra), Some(sb), None, 0, ctrl);
    }

    /// `FADD Rd, Ra, -Rb` -> `Rd = Ra - Rb` (FP32 RN, verified against `ptxas -arch=sm_70`).
    pub fn fsub(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        // bit 63 (lo[63]) negates Sb register operand in Volta FADD
        let lo_base = 0x021u64
            | (1u64 << 9)
            | Self::guard_bits(self.guard)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32)
            | (1u64 << 63);
        let hi = ctrl.encode_hi();
        self.emit_raw(lo_base, hi);
    }

    /// `FADD Rd, |Ra|/-Ra, Sb` (`neg_a`: bit 72 = hi[8], `abs_a`: bit 73 = hi[9]; verified against `ptxas`).
    pub fn fadd_mod(&mut self, rd: u8, ra: u8, neg_a: bool, abs_a: bool, sb: Src, ctrl: Ctrl) {
        let extra_hi = ((neg_a as u64) << 8) | ((abs_a as u64) << 9);
        self.emit_alu(0x021, Some(rd), Some(ra), Some(sb), None, extra_hi, ctrl);
    }

    /// `FMNMX Rd, Ra, Sb, pred` -> `pred == !PT` gives `max(Ra, Sb)`, `pred == PT` gives `min(Ra, Sb)`.
    /// Verified against `ptxas -arch=sm_70` (`0x009`, pred at hi[26:23]).
    pub fn fmnmx(&mut self, rd: u8, ra: u8, sb: Src, is_max: bool, ctrl: Ctrl) {
        let pred_bits: u64 = if is_max { 0xFu64 } else { 0x7u64 }; // !PT = max, PT = min
        let extra_hi = pred_bits << 23;
        self.emit_alu(0x009, Some(rd), Some(ra), Some(sb), None, extra_hi, ctrl);
    }

    /// `FSEL Rd, Ra, Sb, pred` -> `pred ? Ra : Sb` (FP32 select, verified against `ptxas -arch=sm_70`).
    pub fn fsel(&mut self, rd: u8, ra: u8, sb: Src, pred: Pred, ctrl: Ctrl) {
        let ps = ((pred.idx & 7) as u64) | ((pred.neg as u64) << 3);
        let extra_hi = ps << 23;
        self.emit_alu(0x008, Some(rd), Some(ra), Some(sb), None, extra_hi, ctrl);
    }

    /// `MUFU.<EX2|LG2|RCP|RSQ|SQRT> Rd, Rb` (Volta SFU — variable latency! Tag `ctrl.with_wr(sb)` and wait before reading `Rd`!).
    /// Verified against `ptxas -arch=sm_70`: `EX2 = 0x0800`, `LG2 = 0x0C00`, `RCP = 0x1000`, `RSQ = 0x1400`, `SQRT = 0x2000`.
    pub fn mufu_ex2(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x108, Some(rd), None, Some(Src::Reg(rb)), None, 0x0800, ctrl);
    }

    pub fn mufu_lg2(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x108, Some(rd), None, Some(Src::Reg(rb)), None, 0x0C00, ctrl);
    }

    pub fn mufu_rcp(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x108, Some(rd), None, Some(Src::Reg(rb)), None, 0x1000, ctrl);
    }

    pub fn mufu_rsq(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x108, Some(rd), None, Some(Src::Reg(rb)), None, 0x1400, ctrl);
    }

    pub fn mufu_sqrt(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x108, Some(rd), None, Some(Src::Reg(rb)), None, 0x2000, ctrl);
    }

    /// `F2F.F16.F32 Rd, Sb` -> convert FP32 `Sb` to IEEE FP16 in low 16 bits of `Rd` (RN).
    /// NOTE: XU variable latency on Volta — tag `ctrl.with_wr(sb)` and wait before reading `Rd`!
    /// Verified against `ptxas -arch=sm_70` (`0x0020_0800`).
    pub fn f2f_f16_f32(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = (1u64 << 11) | (2u64 << 20);
        self.emit_alu(0x104, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    /// `I2F.U32 Rd, Sb` -> convert unsigned 32-bit integer `Sb` to FP32 `Rd` (RN).
    /// NOTE: XU variable latency on Volta — tag `ctrl.with_wr(sb)`!
    pub fn i2f_u32(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = (2u64 << 11) | (2u64 << 20);
        self.emit_alu(0x106, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    /// `I2F.S32 Rd, Sb` -> convert signed 32-bit integer `Sb` to FP32 `Rd` (RN).
    /// NOTE: XU variable latency on Volta — tag `ctrl.with_wr(sb)`!
    /// Verified bit-exact against `ptxas -arch=sm_70` (`0x0020_1400`).
    pub fn i2f_s32(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = (1u64 << 10) | (2u64 << 11) | (2u64 << 20);
        self.emit_alu(0x106, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    /// `F2I.TRUNC.NTZ Rd, Sb` -> convert FP32 `Sb` to signed 32-bit integer `Rd` (truncate toward zero).
    /// NOTE: XU variable latency on Volta — tag `ctrl.with_wr(sb)` and wait before reading `Rd`!
    /// Verified bit-exact against `ptxas -arch=sm_70` (`0x0020_f100`).
    pub fn f2i_s32_f32_trunc(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = 0x0020_F100u64;
        self.emit_alu(0x105, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    /// `FLO.U32 Rd, Sb` -> find leading one bit index (`0..31`, or `-1` if 0).
    /// NOTE: XU variable latency on Volta — tag `ctrl.with_wr(sb)`!
    /// Verified bit-exact against `ptxas -arch=sm_70` (`0x000e_0000`).
    pub fn flo_u32(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = 0x000E_0000u64;
        self.emit_alu(0x100, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    /// `SHFL.IDX PT, Rd, Ra, src_lane, 0x1f` (broadcast from constant lane `src_lane` across warp).
    pub fn shfl_idx(&mut self, rd: u8, ra: u8, src_lane: u8, ctrl: Ctrl) {
        assert!(src_lane < 32);
        let lo = 0x0F89u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | (0x1Fu64 << 40)
            | ((src_lane as u64) << 53); // mode 0 = IDX
        let hi = 7u64 << 17;
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `F2F.F32.F16 Rd, Sb` -> convert low 16-bit IEEE FP16 in `Sb` to FP32 `Rd`.
    pub fn f2f_f32_f16(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        // dst_type=F32 (2 at hi[12:11]), rnd=RN (0 at hi[15:14]), ftz=0, src_type=F16 (1 at hi[21:20])
        let extra_hi = (2u64 << 11) | (1u64 << 20);
        self.emit_alu(0x104, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    /// `HADD2.F32 Rd, Ra.{H0_H0|H1_H1}, -RZ.H0_H0` -> exact Volta `sm_70` FP16->FP32 conversion
    /// (bit-for-bit identical to `ptxas -arch=sm_70` for `cvt.f32.f16` — zero shift needed for high half,
    /// fixed 8-cycle latency, no XU scoreboard!).
    pub fn hadd2_f32_from_f16(&mut self, rd: u8, ra: u8, high_half: bool, ctrl: Ctrl) {
        let lo = 0xA000_00FF_0000_0230u64 | ((rd as u64) << 16) | ((ra as u64) << 24);
        let hi = if high_half { 0x4C00u64 } else { 0x4800u64 };
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `HMUL2 Rd, Ra, Rb` -> packed `FP16x2` multiply (RN, verified against `ptxas -arch=sm_70`).
    pub fn hmul2(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x032, Some(rd), Some(ra), Some(Src::Reg(rb)), None, 0, ctrl);
    }

    /// `HFMA2 Rd, Ra, Rb, Rc` -> packed `FP16x2` fused multiply-add `Ra * Rb + Rc` (RN, verified against `ptxas -arch=sm_70`).
    pub fn hfma2(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        self.emit_alu(0x031, Some(rd), Some(ra), Some(Src::Reg(rb)), Some(Src::Reg(rc)), 0, ctrl);
    }

    /// `HADD2 Rd, Ra, Rb` -> packed `FP16x2` add (RN, verified against `ptxas -arch=sm_70`).
    pub fn hadd2(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x030, Some(rd), Some(ra), Some(Src::Reg(rb)), None, 0, ctrl);
    }

    /// `SHFL.DOWN PT, Rd, Ra, delta, 0x1f` (warp shuffle down across 32 lanes).
    pub fn shfl_down(&mut self, rd: u8, ra: u8, delta: u8, ctrl: Ctrl) {
        assert!(delta < 32);
        let lo = 0x0F89u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | (0x1Fu64 << 40)
            | ((delta as u64) << 53)
            | (2u64 << 58); // 2 = DOWN
        let hi = 7u64 << 17; // pred_dst = PT
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `SHFL.BFLY PT, Rd, Ra, xor_mask, 0x1f` (warp butterfly XOR shuffle across 32 lanes).
    pub fn shfl_bfly(&mut self, rd: u8, ra: u8, xor_mask: u8, ctrl: Ctrl) {
        assert!(xor_mask < 32);
        let lo = 0x0F89u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | (0x1Fu64 << 40)
            | ((xor_mask as u64) << 53)
            | (3u64 << 58); // 3 = BFLY
        let hi = 7u64 << 17; // pred_dst = PT
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `RED.E.ADD.F32.FTZ.RN.STRONG.GPU [Ra64 + imm24], Rdata` (global FP32 atomic add, no return reg).
    pub fn red_e_add_f32(&mut self, addr64: u8, data: u8, imm24: i32, ctrl: Ctrl) {
        assert!(addr64 % 2 == 0, "RED.E 64-bit address register must be even");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x098Eu64
            | ((RZ as u64) << 16)
            | ((addr64 as u64) << 24)
            | ((data as u64) << 32)
            | ((off as u64) << 40);
        // .E (1<<8) | type=F32 (3<<9) | scope=GPU (2<<13) | order=STRONG (2<<15) | evict=NORMAL (1<<20) | op=ADD (0<<23)
        let hi = (1u64 << 8)
            | (3u64 << 9)
            | (2u64 << 13)
            | (2u64 << 15)
            | (1u64 << 20);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `IMAD.HI.U32 Rd, Ra, Sb, Sc` (high 32 bits of unsigned 32x32 multiply-add — fast magic-constant division!).
    pub fn imad_hi_u32(&mut self, rd: u8, ra: u8, sb: Src, sc: Src, ctrl: Ctrl) {
        // bit 74 (hi[10]) = .HI, carry_in = !PT (0xF<<23), overflow = PT (7<<17)
        let extra_hi = (1u64 << 10) | (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x024, Some(rd), Some(ra), Some(sb), Some(sc), extra_hi, ctrl);
    }

    /// `IDP.4A.S8.S8 Rd, Ra, Rb, Rc` -> signed 4×`i8` dot product `Rd = dot4(Ra_s8, Rb_s8) + Rc` (Volta `sm_70` INT32 pipe!).
    /// Verified bit-exact against `ptxas -arch=sm_70` + `nvdisasm -hex` (`0x0000000500057226` / `0x000fd00000000604`).
    pub fn idp4a_s8_s8(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        self.emit_alu(0x026, Some(rd), Some(ra), Some(Src::Reg(rb)), Some(Src::Reg(rc)), 0x0600, ctrl);
    }

    /// Native Volta Tensor Core `HMMA.884.F32.F32.STEP{step} Rd, Ra, Rb, Rc`.
    /// Note: set `.reuse` via `ctrl.with_reuse(0b01 | 0b10)` (bit 0 = Ra.reuse, bit 1 = Rb.reuse)!
    #[allow(clippy::too_many_arguments)]
    pub fn hmma_884(
        &mut self,
        step: u8,
        rd: u8,
        ra: u8,
        rb: u8,
        rc: u8,
        layout: HmmaLayout,
        ctrl: Ctrl,
    ) {
        assert!(step < 4);
        assert!(rd % 2 == 0 && ra % 2 == 0 && rb % 2 == 0 && rc % 2 == 0);
        let lo = 0x0236u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32);
        let layout_bits: u64 = match layout {
            HmmaLayout::RowRow => 0x000,
            HmmaLayout::RowCol => 0x400,
            HmmaLayout::ColRow => 0x200,
            HmmaLayout::ColCol => 0x600,
        };
        let hi = (rc as u64) | layout_bits | (0x5u64 << 12) | ((step as u64) << 15);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    // =========================================================================
    // Global & Shared Memory (`sm_70` — 64-bit .E global, 32-bit shared)
    // =========================================================================

    /// `LDG.E.<size>.SYS Rd, [Ra64 + imm24]` (strong system-scope global load, bypasses L1).
    pub fn ldg_e(&mut self, size: MemSize, rd: u8, addr64: u8, imm24: i32, ctrl: Ctrl) {
        assert!(addr64 % 2 == 0, "LDG.E 64-bit address register must be even");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0381u64
            | ((rd as u64) << 16)
            | ((addr64 as u64) << 24)
            | ((off as u64) << 40);
        // hi: .E (1<<8) | size (<<9) | scope=SYS (3<<13) | order=1 (1<<15) | pred_dst=PT (7<<17) | evict=NORMAL (1<<20)
        let hi = (1u64 << 8)
            | ((size as u64) << 9)
            | (3u64 << 13)
            | (1u64 << 15)
            | (7u64 << 17)
            | (1u64 << 20);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `LDG.E.<size>.CONSTANT.GPU Rd, [Ra64 + imm24]` (read-only L1-cached global load, exact cuBLAS Volta encoding `0x001e4d00` for B128!).
    pub fn ldg_e_const(&mut self, size: MemSize, rd: u8, addr64: u8, imm24: i32, ctrl: Ctrl) {
        assert!(addr64 % 2 == 0, "LDG.E 64-bit address register must be even");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0381u64
            | ((rd as u64) << 16)
            | ((addr64 as u64) << 24)
            | ((off as u64) << 40);
        // hi: .E (1<<8) | size (<<9) | scope=GPU (2<<13) | order=CONSTANT (0<<15) | pred_dst=PT (7<<17) | evict=NORMAL (1<<20)
        let hi = (1u64 << 8)
            | ((size as u64) << 9)
            | (2u64 << 13)
            | (7u64 << 17)
            | (1u64 << 20);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `STG.E.<size>.SYS [Ra64 + imm24], Rdata`.
    pub fn stg_e(&mut self, size: MemSize, addr64: u8, data: u8, imm24: i32, ctrl: Ctrl) {
        assert!(addr64 % 2 == 0, "STG.E 64-bit address register must be even");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0386u64
            | ((addr64 as u64) << 24)
            | ((data as u64) << 32)
            | ((off as u64) << 40);
        let hi = (1u64 << 8)
            | ((size as u64) << 9)
            | (3u64 << 13)
            | (1u64 << 15)
            | (1u64 << 20);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `LDS.U.<size> Rd, [Ra32 + imm24]` (shared memory load).
    pub fn lds(&mut self, size: MemSize, rd: u8, addr32: u8, imm24: i32, ctrl: Ctrl) {
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0984u64
            | ((rd as u64) << 16)
            | ((addr32 as u64) << 24)
            | ((off as u64) << 40);
        // .U bit (bit 76 = hi[12]) + mem_type at hi[11:9]
        let hi = (1u64 << 12) | ((size as u64) << 9);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `STS.<size> [Ra32 + imm24], Rdata` (shared memory store).
    pub fn sts(&mut self, size: MemSize, addr32: u8, data: u8, imm24: i32, ctrl: Ctrl) {
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0388u64
            | ((addr32 as u64) << 24)
            | ((data as u64) << 32)
            | ((off as u64) << 40);
        let hi = (size as u64) << 9;
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// Resolve all branch labels, pad to 128-byte boundary with `NOP`s, and emit raw Volta SASS bytes!
    pub fn finish(mut self) -> Vec<u8> {
        for fx in &self.fixups {
            let target_idx = self.labels[fx.label.0].expect("branch target label was never bound");
            // Relative byte offset from next instruction: (target - (insn + 1)) * 16
            let rel_bytes: i64 = ((target_idx as i64) - ((fx.insn_idx as i64) + 1)) * 16;
            assert!(rel_bytes & 0xF == 0);
            // Bits 32..82 (50-bit signed byte offset; low 4 bits are 0 so bit 32 (.U) stays 0!)
            let lo_bits = ((rel_bytes as u64) & 0xFFFF_FFFF) << 32;
            let hi_bits = ((rel_bytes as u64) >> 32) & 0x3_FFFF;
            self.words[fx.insn_idx * 2] |= lo_bits;
            self.words[fx.insn_idx * 2 + 1] |= hi_bits;
        }
        // Pad program length to 128-byte multiple (8 instructions)
        while (self.words.len() * 8) % 128 != 0 {
            self.nop(Ctrl::stall_yield(0));
        }
        let mut out = Vec::with_capacity(self.words.len() * 8);
        for w in self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sm70_encodings_bit_exact_against_nvdisasm() {
        let mut a = Sm70Asm::new();
        // Compare EVERY single instruction bit-for-bit against verified `wmma_v2.cubin` / `tiny_hmma.cubin` hex!
        a.mov(1, Src::Cbuf(0, 0x28), Ctrl::stall(2));
        assert_eq!(a.words[0], 0x0000_0a00_0001_7a02);
        assert_eq!(a.words[1], 0x000f_e400_0000_0f00);

        a.s2r(2, SR_TID_X, Ctrl::stall(1).with_wr(0));
        assert_eq!(a.words[2], 0x0000_0000_0002_7919);
        assert_eq!(a.words[3], 0x000e_2200_0000_2100);

        a.cs2r_zero64(88, Ctrl::stall(1));
        assert_eq!(a.words[4], 0x0000_0000_0058_7805);
        assert_eq!(a.words[5], 0x000f_e200_0001_ff00);

        a.isetp(1, IntCmp::Ne, false, RZ, Src::Cbuf(0, 0x180), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        assert_eq!(a.words[6], 0x0000_6000_ff00_7a0c);
        assert_eq!(a.words[7], 0x000f_e200_03f2_5070);

        a.fsetp(0, FloatCmp::OrdNe, RZ, Src::Cbuf(0, 0x188), Pred::TRUE, PredOp::And, Ctrl::stall(1));
        assert_eq!(a.words[8], 0x0000_6200_ff00_7a0b);
        assert_eq!(a.words[9], 0x000f_e200_03f0_5000);

        a.iadd3(150, 152, Src::Imm(0x40), Src::Reg(RZ), None, Ctrl::stall(1).with_reuse(0b01));
        assert_eq!(a.words[10], 0x0000_0040_9896_7810);
        assert_eq!(a.words[11], 0x040f_e200_07ff_e0ff);

        a.shf_r_u32(149, RZ, Src::Imm(4), 2, Ctrl::stall(1));
        assert_eq!(a.words[12], 0x0000_0004_ff95_7819);
        assert_eq!(a.words[13], 0x000f_e200_0001_1602);

        a.lop3(34, 34, Src::Imm(0x78), RZ, 0xe2, Ctrl::stall(1));
        assert_eq!(a.words[14], 0x0000_0078_2222_7812);
        assert_eq!(a.words[15], 0x000f_e200_078e_e2ff);

        a.imad_wide(2, 2, Src::Reg(35), Src::Cbuf(0, 0x160), false, Ctrl::stall(1).with_reuse(0b10));
        assert_eq!(a.words[16], 0x0000_5800_0202_7625);
        assert_eq!(a.words[17], 0x080f_e200_078e_0023);

        a.guarded(Pred::p(1), |a| {
            a.ldg_e(MemSize::B128, 4, 20, 0, Ctrl::stall(3).with_wr(2).with_rd(0));
        });
        assert_eq!(a.words[18], 0x0000_0000_1404_1381);
        assert_eq!(a.words[19], 0x0000_a600_001e_ed00);

        a.sts(MemSize::B128, 148, 4, 0x1400, Ctrl::stall(4).with_rd(0).with_wait(1 << 2));
        assert_eq!(a.words[20], 0x0014_0004_9400_7388);
        assert_eq!(a.words[21], 0x0041_e800_0000_0c00);

        a.bar_sync(Ctrl::stall(5).with_yield(false));
        assert_eq!(a.words[22], 0x0000_0000_0000_7b1d);
        assert_eq!(a.words[23], 0x000f_ea00_0000_0000);

        a.lds(MemSize::B128, 100, 14, 0, Ctrl::stall(2));
        assert_eq!(a.words[24], 0x0000_0000_0e64_7984);
        assert_eq!(a.words[25], 0x000f_e400_0000_1c00);

        a.hmma_884(0, 88, 100, 12, 88, HmmaLayout::RowRow, Ctrl::stall(3).with_wait(1 << 0).with_reuse(0b11));
        assert_eq!(a.words[26], 0x0000_000c_6458_7236);
        assert_eq!(a.words[27], 0x0c1f_e600_0000_5058);

        a.stg_e(MemSize::B64, 2, 4, 0, Ctrl::stall(4).with_wait(1 << 5));
        assert_eq!(a.words[28], 0x0000_0004_0200_7386);
        assert_eq!(a.words[29], 0x020f_e800_0010_eb00);

        // PR #23 encodings verified bit-for-bit against `ptxas -arch=sm_70` + `nvdisasm -hex`:
        a.f2i_s32_f32_trunc(5, Src::Reg(0), Ctrl::stall(8).with_wr(0).with_wait(1 << 2).with_yield(false));
        assert_eq!(a.words[30], 0x0000_0000_0005_7305);
        assert_eq!(a.words[31], 0x004e_3000_0020_f100);

        a.i2f_s32(7, Src::Reg(5), Ctrl::stall(1).with_wr(1));
        assert_eq!(a.words[32], 0x0000_0005_0007_7306);
        assert_eq!(a.words[33], 0x000e_6200_0020_1400);

        a.shf_r_s32(9, RZ, Src::Imm(0x1f), 5, Ctrl::stall(1));
        assert_eq!(a.words[34], 0x0000_001f_ff09_7819);
        assert_eq!(a.words[35], 0x000f_e200_0001_1405);

        a.flo_u32(4, Src::Reg(5), Ctrl::stall(1).with_wr(0).with_wait(1 << 0));
        assert_eq!(a.words[36], 0x0000_0005_0004_7300);
        assert_eq!(a.words[37], 0x001e_2200_000e_0000);

        a.iadd3_x_carry(15, 7, Src::Reg(8), Src::Reg(RZ), Pred::p(0), Some(0), Ctrl::stall(5).with_wait(1 << 3).with_yield(true));
        assert_eq!(a.words[38], 0x0000_0008_070f_7210);
        assert_eq!(a.words[39], 0x008f_ca00_0071_e4ff);

        a.shf_r_u32_lo(17, 0, Src::Reg(10), 7, Ctrl::stall(2).with_wait(1 << 4).with_reuse(0b0111));
        assert_eq!(a.words[40], 0x0000_000a_0011_7219);
        assert_eq!(a.words[41], 0x1d0f_e400_0000_1607);

        a.shf_l_hi(7, 0, Src::Reg(10), 7, Ctrl::stall(1));
        assert_eq!(a.words[42], 0x0000_000a_0007_7219);
        assert_eq!(a.words[43], 0x000f_e200_0001_0607);

        // PR #25 `IDP.4A.S8.S8 R5, R0, R5, R4` verified bit-exact against `ptxas -arch=sm_70` + `nvdisasm -hex`:
        a.idp4a_s8_s8(5, 0, 5, 4, Ctrl::stall_yield(8));
        assert_eq!(a.words[44], 0x0000_0005_0005_7226);
        assert_eq!(a.words[45], 0x000f_d000_0000_0604);
    }
}
