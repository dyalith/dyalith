//! Pure-Rust NVIDIA Turing (`TU102/TU104/TU106/TU116/TU117`, `sm_75`) 128-bit SASS assembler.
//!
//! ## Attribution & Engineering Lineage
//! - Hardware encoding derived from `NVIDIA/open-gpu-doc` (`clc5c0.h`, `clc5c0qmd.h`),
//!   Mesa `nouveau/nak` (`qmd.rs`), `TuringAs` / `CuAssembler`, and cross-checked bit-for-bit
//!   offline against CUDA 12.9 `ptxas -arch=sm_75` + `nvdisasm -b SM75 -hex` (CPU-only oracle).
//! - Zero external crates, zero runtime CUDA libraries (`libcuda.so` / `ptxas` never linked or invoked).
//!
//! ## Key Differences from Volta (`sm_70`) Verified on CUDA 12.9 `nvdisasm -b SM75`
//! - `reserved_top_gprs == 0` (no Volta top-2 ITS convergence GPR reservation).
//! - Max per-CTA shared memory is `65_536` B (64 KiB; carveouts `[32, 64]` KiB, max 32 warps/SM).
//! - Native Turing Tensor Core instructions:
//!   - `HMMA.1688.F32` (`0x023c`, `Rd/Rc`: 4-reg 4-aligned, `Ra`: 2-reg 2-aligned, `Rb`: 1-reg)
//!   - `IMMA.8816.S8.S8[.SAT]` / `IMMA.8816.U8.S8` (`0x0237`, `Rd/Rc`: 2-reg 2-aligned, `Ra/Rb`: 1-reg)
//!   - `LDSM.16.M88.{2,4}` / `LDSM.16.MT88.4` (`0x083b`)
//! - Uniform register datapath (`UR0..UR63`, `URZ = 63`, `UP0..UP6`, `UPT = 7`):
//!   `ULDC` / `ULDC.64` (`0xab9`), `R2UR` (`0x3c2`), `UIADD3` (`0x290`), `UISETP` (`0x28c`),
//!   `USEL` (`0x287`), `ULOP3` (`0x292`/`0x892`), `USHF` (`0x299`/`0x899`), `UPRMT` (`0x896`),
//!   `UIMAD.WIDE` (`0x2a5`), `ULEA.HI.X` (`0x291`).
//! - `MUFU.TANH` (`0x108`, `0x2400`) is native in Turing hardware.
//! - `SHFL.SYNC` register-delta form uses `0x0589` (`hi = 7 << 17`), immediate form uses `0x0f89`.
//! - `IMAD.HI.U32` uses opcode `0x027` (verified on `ptxas -arch=sm_75`).
//! - `BAR.SYNC id` encodes barrier id in `lo[57:54]` (`(id as u64) << 54`).
//!
//! License: MIT-NoClaude-OpenAI-1.0.

#![allow(dead_code)]

/// Special register numbers for `S2R` / `CS2R` on Turing `sm_75`.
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

/// Zero GPR (`RZ`), zero Uniform GPR (`URZ`), and Always-True predicates (`PT`, `UPT`).
pub const RZ: u8 = 255;
pub const URZ: u8 = 63;
pub const PT: u8 = 7;
pub const UPT: u8 = 7;

/// Operand `.reuse` register-cache hint bits (`hi[60:58]`, identical to Volta `sm_70`).
pub const REUSE_A: u8 = 0b001;
pub const REUSE_B: u8 = 0b010;
pub const REUSE_C: u8 = 0b100;
pub const REUSE_AB: u8 = REUSE_A | REUSE_B;

/// Compiled pure-Rust Turing `sm_75` kernel artifact.
#[derive(Clone, Debug)]
pub struct GeneratedKernelSm75 {
    pub name: String,
    pub code: Vec<u8>,
    pub regs: u32,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub block_x: u16,
}

/// Predicate operand (guard or source predicate, `0..=6` or `PT=7` / `UPT=7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pred {
    pub idx: u8,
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

/// Flexible ALU operand (`src1` or `src2`).
#[derive(Clone, Copy, Debug)]
pub enum Src {
    Reg(u8),
    Imm(u32),
    /// Constant buffer `c[bank][byte_offset]`.
    Cbuf(u8, u16),
}

/// Integer comparison ops for `ISETP` / `UISETP`.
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

/// Memory transfer width in `hi[11:9]` (verified bit-exact on `nvdisasm -b SM75`).
#[derive(Clone, Copy, Debug)]
pub enum MemSize {
    U8 = 0,
    S8 = 1,
    U16 = 2,
    S16 = 3,
    B32 = 4,
    B64 = 5,
    B128 = 6,
}

/// Explicit Turing `sm_75` scheduling control word (`hi[63:41]`, bits `105..128`).
/// Verified bit-exact against CUDA 12.9 `ptxas -arch=sm_75` + `nvdisasm -b SM75 -hex`.
#[derive(Clone, Copy, Debug)]
pub struct Ctrl {
    /// Stall cycles (`0..=15`; `no_yield=1` only legal for `stall in 1..=11`).
    pub stall: u8,
    /// Allow warp scheduler to yield on this instruction (`no_yield = 0`).
    pub yield_: bool,
    /// Write dependency barrier (`0..=5`), or `None` (encodes `7`).
    pub wr_bar: Option<u8>,
    /// Read dependency barrier (`0..=5`), or `None` (encodes `7`).
    pub rd_bar: Option<u8>,
    /// 6-bit bitmask of barriers (`SB0..SB5`) to wait on before issuing.
    pub wait_mask: u8,
    /// Operand reuse cache mask: bit 0 = `Ra`, bit 1 = `Rb`, bit 2 = `Rc`.
    pub reuse: u8,
}

impl Ctrl {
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

    pub const fn with_yield(mut self, y: bool) -> Self {
        self.yield_ = y;
        self
    }

    #[inline]
    pub const fn encode_hi(self) -> u64 {
        let stall = (self.stall & 0xF) as u64;
        // Turing inherits Volta TABLES_opex rule: no_yield=1 only valid for stall in 1..=11.
        let no_yield = if self.yield_ || stall == 0 || stall >= 12 {
            0u64
        } else {
            1u64
        };
        let wr = match self.wr_bar {
            Some(b) => (b & 7) as u64,
            None => 7u64,
        };
        let rd = match self.rd_bar {
            Some(b) => (b & 7) as u64,
            None => 7u64,
        };
        let wait = (self.wait_mask & 0x3F) as u64;
        let reuse = (self.reuse & 0x7) as u64;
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

/// Pure-Rust Turing (`sm_75`) 128-bit SASS program builder with label resolution.
pub struct Sm75Asm {
    words: Vec<u64>,
    labels: Vec<Option<usize>>,
    fixups: Vec<BranchFixup>,
    guard: Pred,
}

impl Default for Sm75Asm {
    fn default() -> Self {
        Self::new()
    }
}

impl Sm75Asm {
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

    pub fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub fn bind(&mut self, lbl: Label) {
        assert!(self.labels[lbl.0].is_none(), "label already bound");
        self.labels[lbl.0] = Some(self.insn_count());
    }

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
            (((byte_off as u64) & 0xFFFF) << 38) | (((bank as u64) & 0x1F) << 54)
        };

        let form: u64 = match src2 {
            None | Some(Src::Reg(_)) => {
                if let Some(Src::Reg(r2)) = src2 {
                    hi |= r2 as u64;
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

    pub fn s2r(&mut self, rd: u8, sr: u8, ctrl: Ctrl) {
        let lo = 0x0919u64 | ((rd as u64) << 16);
        let hi = (sr as u64) << 8;
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    pub fn cs2r_32(&mut self, rd: u8, sr: u8, ctrl: Ctrl) {
        let lo = 0x0805u64 | ((rd as u64) << 16);
        let hi = (sr as u64) << 8;
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    pub fn cs2r_64(&mut self, rd_even: u8, sr: u8, ctrl: Ctrl) {
        assert!(rd_even % 2 == 0, "CS2R.64 destination must be even-aligned");
        let lo = 0x0805u64 | ((rd_even as u64) << 16);
        let hi = ((sr as u64) << 8) | (1u64 << 16);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    pub fn cs2r_zero64(&mut self, rd_even: u8, ctrl: Ctrl) {
        self.cs2r_64(rd_even, SRZ, ctrl);
    }

    pub fn mov(&mut self, rd: u8, src: Src, ctrl: Ctrl) {
        self.emit_alu(0x002, Some(rd), None, Some(src), None, 0xFu64 << 8, ctrl);
    }

    /// `BAR.SYNC 0x0`.
    pub fn bar_sync(&mut self, ctrl: Ctrl) {
        self.bar_sync_id(0, ctrl);
    }

    /// `BAR.SYNC bar_id` (`0..=15`, verified against `nvdisasm -b SM75`: `BAR.SYNC 1` -> `lo[57:54]=1`).
    pub fn bar_sync_id(&mut self, bar_id: u8, ctrl: Ctrl) {
        assert!(bar_id < 16);
        let lo = 0x0b1du64 | ((bar_id as u64) << 54);
        self.emit_with_pred(self.guard, lo, 0, ctrl);
    }

    /// `MEMBAR.SC.CTA` (verified: `0x0000_0000_0000_7992` / `0x000f_ea00_0000_0000`).
    pub fn membar_cta(&mut self, ctrl: Ctrl) {
        self.emit_with_pred(self.guard, 0x0992, 0, ctrl);
    }

    /// `MEMBAR.SC.GPU` (verified: `0x0000_0000_0000_7992` / `0x000f_ea00_0000_2000`).
    pub fn membar_gl(&mut self, ctrl: Ctrl) {
        self.emit_with_pred(self.guard, 0x0992, 0x2000, ctrl);
    }

    pub fn bra(&mut self, pred: Pred, target: Label, ctrl: Ctrl) {
        let idx = self.insn_count();
        self.fixups.push(BranchFixup {
            insn_idx: idx,
            label: target,
        });
        let hi = 7u64 << 23;
        self.emit_with_pred(pred, 0x0947, hi, ctrl);
    }

    pub fn exit(&mut self, ctrl: Ctrl) {
        let hi = 7u64 << 23;
        self.emit_with_pred(self.guard, 0x094d, hi, ctrl);
    }

    pub fn bra_self(&mut self) {
        self.emit_raw(0xffff_fff0_0000_7947, 0x000f_c000_0383_ffff);
    }

    pub fn nop(&mut self, ctrl: Ctrl) {
        self.emit_with_pred(self.guard, 0x0918, 0, ctrl);
    }

    // =========================================================================
    // Uniform Register Datapath (Turing sm_75+, UR0..UR63, UP0..UP6)
    // All opcodes verified bit-exact against CUDA 12.9 `ptxas -arch=sm_75` + `nvdisasm -hex`.
    // =========================================================================

    /// `ULDC URd, c[bank][off]` (32-bit uniform constant load).
    pub fn uldc_32(&mut self, urd: u8, bank: u8, off: u16, ctrl: Ctrl) {
        assert!(urd < 64);
        let lo = 0x0ab9u64
            | ((urd as u64) << 16)
            | (((off as u64) & 0xFFFF) << 38)
            | (((bank as u64) & 0x1F) << 54);
        let hi = 0x0800u64;
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `ULDC.64 URd_even, c[bank][off]` (64-bit uniform constant load).
    pub fn uldc_64(&mut self, urd_even: u8, bank: u8, off: u16, ctrl: Ctrl) {
        assert!(urd_even < 63 && urd_even % 2 == 0);
        let lo = 0x0ab9u64
            | ((urd_even as u64) << 16)
            | (((off as u64) & 0xFFFF) << 38)
            | (((bank as u64) & 0x1F) << 54);
        let hi = 0x0a00u64;
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `R2UR URd, Ra` (move warp-uniform GPR into uniform register; variable latency — tag `wr_bar`!).
    pub fn r2ur(&mut self, urd: u8, ra: u8, ctrl: Ctrl) {
        assert!(urd < 64);
        let lo = 0x03c2u64 | ((urd as u64) << 16) | ((ra as u64) << 24);
        let hi = 0x000e_0000u64;
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `UIADD3 URd, URa, sb, URc` (32-bit uniform add, verified `0x0290`/`0x0890`).
    pub fn uiadd3(&mut self, urd: u8, ura: u8, sb: Src, urc: u8, carry_out: Option<u8>, ctrl: Ctrl) {
        assert!(urd < 64 && ura < 64 && urc < 64);
        assert!(!matches!(sb, Src::Cbuf(_, _)), "UIADD3 does not encode Cbuf");
        let ov0 = carry_out.unwrap_or(UPT) as u64;
        let extra_hi = (0xFu64 << 23) | (0xFu64 << 13) | (ov0 << 17) | (7u64 << 20);
        self.emit_alu(0x090, Some(urd), Some(ura), Some(sb), Some(Src::Reg(urc)), extra_hi, ctrl);
    }

    /// `UIADD3.X URd, URa, URb, URc, UP_in` (high 32 bits of 64-bit uniform add).
    pub fn uiadd3_x(&mut self, urd: u8, ura: u8, urb: u8, urc: u8, carry_in: Pred, ctrl: Ctrl) {
        assert!(urd < 64 && ura < 64 && urb < 64 && urc < 64);
        let c0 = ((carry_in.idx & 7) as u64) | ((carry_in.neg as u64) << 3);
        let extra_hi = (1u64 << 10) | (c0 << 23) | (0xFu64 << 13) | (7u64 << 17) | (7u64 << 20);
        self.emit_alu(0x090, Some(urd), Some(ura), Some(Src::Reg(urb)), Some(Src::Reg(urc)), extra_hi, ctrl);
    }

    /// `UISETP.<cmp>.<U32|S32>.<AND|OR|XOR> UPd, UPT, URa, sb, accum`.
    #[allow(clippy::too_many_arguments)]
    pub fn uisetp(
        &mut self,
        upd: u8,
        cmp: IntCmp,
        signed: bool,
        ura: u8,
        sb: Src,
        accum: Pred,
        op: PredOp,
        ctrl: Ctrl,
    ) {
        assert!(ura < 64 && upd < 8);
        let acc = ((accum.idx & 7) as u64) | ((accum.neg as u64) << 3);
        let extra_hi = (7u64 << 4)
            | ((signed as u64) << 9)
            | ((op as u64) << 10)
            | ((cmp as u64) << 12)
            | (((upd & 7) as u64) << 17)
            | (7u64 << 20)
            | (acc << 23);
        self.emit_alu(0x08c, None, Some(ura), Some(sb), None, extra_hi, ctrl);
    }

    /// `USEL URd, URa, sb, upred`.
    pub fn usel(&mut self, urd: u8, ura: u8, sb: Src, upred: Pred, ctrl: Ctrl) {
        assert!(urd < 64 && ura < 64);
        let ps = ((upred.idx & 7) as u64) | ((upred.neg as u64) << 3);
        self.emit_alu(0x087, Some(urd), Some(ura), Some(sb), None, ps << 23, ctrl);
    }

    /// `ULOP3.LUT URd, URa, sb, URc, lut, !UPT`.
    pub fn ulop3(&mut self, urd: u8, ura: u8, sb: Src, urc: u8, lut: u8, ctrl: Ctrl) {
        assert!(urd < 64 && ura < 64 && urc < 64);
        let extra_hi = ((lut as u64) << 8) | (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x092, Some(urd), Some(ura), Some(sb), Some(Src::Reg(urc)), extra_hi, ctrl);
    }

    /// `USHF.L.U32 URd, URa, shift, URc`.
    pub fn ushf_l(&mut self, urd: u8, ura: u8, shift: Src, urc: u8, ctrl: Ctrl) {
        assert!(urd < 64 && ura < 64 && urc < 64);
        self.emit_alu(0x099, Some(urd), Some(ura), Some(shift), Some(Src::Reg(urc)), 3u64 << 9, ctrl);
    }

    /// `USHF.R.U32.HI URd, URa, shift, URc`.
    pub fn ushf_r_u32(&mut self, urd: u8, ura: u8, shift: Src, urc: u8, ctrl: Ctrl) {
        assert!(urd < 64 && ura < 64 && urc < 64);
        let extra_hi = (3u64 << 9) | (1u64 << 12) | (1u64 << 16);
        self.emit_alu(0x099, Some(urd), Some(ura), Some(shift), Some(Src::Reg(urc)), extra_hi, ctrl);
    }

    /// `UPRMT URd, URa, sel, URc`.
    pub fn uprmt(&mut self, urd: u8, ura: u8, sel: Src, urc: u8, ctrl: Ctrl) {
        assert!(urd < 64 && ura < 64 && urc < 64);
        self.emit_alu(0x096, Some(urd), Some(ura), Some(sel), Some(Src::Reg(urc)), 0, ctrl);
    }

    /// `UIMAD.WIDE.U32 URd_even, URa, sb, URc_even`.
    pub fn uimad_wide(&mut self, urd_even: u8, ura: u8, sb: Src, urc_even: u8, signed: bool, ctrl: Ctrl) {
        assert!(urd_even < 63 && urd_even % 2 == 0 && ura < 64 && urc_even < 63 && urc_even % 2 == 0);
        let extra_hi = ((signed as u64) << 9) | (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x0a5, Some(urd_even), Some(ura), Some(sb), Some(Src::Reg(urc_even)), extra_hi, ctrl);
    }

    /// `ULEA.HI.X URd, URa_lo, sb_hi, URa_hi, shift, carry_in`.
    #[allow(clippy::too_many_arguments)]
    pub fn ulea_hi_x(
        &mut self,
        urd: u8,
        ura_lo: u8,
        sb_hi: Src,
        ura_hi: u8,
        shift: u8,
        carry_in: Pred,
        ctrl: Ctrl,
    ) {
        assert!(urd < 64 && ura_lo < 64 && ura_hi < 64 && shift < 32);
        let c0 = ((carry_in.idx & 7) as u64) | ((carry_in.neg as u64) << 3);
        let extra_hi = (1u64 << 10)
            | ((shift as u64) << 11)
            | (1u64 << 16)
            | (7u64 << 17)
            | (c0 << 23);
        self.emit_alu(0x091, Some(urd), Some(ura_lo), Some(sb_hi), Some(Src::Reg(ura_hi)), extra_hi, ctrl);
    }

    /// `MOV Rd, URa` (broadcast uniform register into thread GPR, verified `0x0c02` / `hi[27]=1`).
    pub fn mov_from_ur(&mut self, rd: u8, ura: u8, ctrl: Ctrl) {
        assert!(ura < 64);
        let lo = 0x0c02u64 | ((rd as u64) << 16) | ((ura as u64) << 32);
        let hi = (1u64 << 27) | (0xFu64 << 8);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    // =========================================================================
    // Integer ALU & Address Arithmetic
    // =========================================================================

    pub fn imad(&mut self, rd: u8, ra: u8, sb: Src, sc: Src, signed: bool, ctrl: Ctrl) {
        let extra_hi = ((signed as u64) << 9) | (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x024, Some(rd), Some(ra), Some(sb), Some(sc), extra_hi, ctrl);
    }

    pub fn imad_wide(&mut self, rd_even: u8, ra: u8, sb: Src, sc: Src, signed: bool, ctrl: Ctrl) {
        assert!(rd_even % 2 == 0, "IMAD.WIDE destination must be even-aligned");
        let extra_hi = ((signed as u64) << 9) | (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x025, Some(rd_even), Some(ra), Some(sb), Some(sc), extra_hi, ctrl);
    }

    /// `IMAD.HI.U32 Rd, Ra, Sb, Sc` (opcode `0x027` verified on `ptxas -arch=sm_75`).
    pub fn imad_hi_u32(&mut self, rd: u8, ra: u8, sb: Src, sc: Src, ctrl: Ctrl) {
        let extra_hi = (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x027, Some(rd), Some(ra), Some(sb), Some(sc), extra_hi, ctrl);
    }

    pub fn iadd3(
        &mut self,
        rd: u8,
        ra: u8,
        sb: Src,
        sc: Src,
        carry_out: Option<u8>,
        ctrl: Ctrl,
    ) {
        assert!(
            !matches!(sc, Src::Imm(_)),
            "IADD3 immediate must be in sb (form=4), never sc (form=2)"
        );
        let ov0 = carry_out.unwrap_or(PT) as u64;
        let extra_hi = (0xFu64 << 23) | (0xFu64 << 13) | (ov0 << 17) | (7u64 << 20);
        self.emit_alu(0x010, Some(rd), Some(ra), Some(sb), Some(sc), extra_hi, ctrl);
    }

    #[allow(clippy::too_many_arguments)]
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

    pub fn iadd3_x(&mut self, rd: u8, ra: u8, sb: Src, sc: Src, carry_in: Pred, ctrl: Ctrl) {
        self.iadd3_x_carry(rd, ra, sb, sc, carry_in, None, ctrl);
    }

    pub fn lea(&mut self, rd: u8, ra: u8, sb: Src, shift: u8, carry_out: Option<u8>, ctrl: Ctrl) {
        assert!(shift < 32);
        let ov = carry_out.unwrap_or(PT) as u64;
        let extra_hi = ((shift as u64) << 11) | (ov << 17) | (0xFu64 << 23);
        self.emit_alu(0x011, Some(rd), Some(ra), Some(sb), Some(Src::Reg(RZ)), extra_hi, ctrl);
    }

    #[allow(clippy::too_many_arguments)]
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
        let extra_hi = (1u64 << 10)
            | ((shift as u64) << 11)
            | (1u64 << 16)
            | (7u64 << 17)
            | (c0 << 23);
        self.emit_alu(0x011, Some(rd), Some(ra_lo), Some(sb_hi), Some(Src::Reg(ra_hi)), extra_hi, ctrl);
    }

    pub fn lop3(&mut self, rd: u8, ra: u8, sb: Src, rc: u8, lut: u8, ctrl: Ctrl) {
        let extra_hi = ((lut as u64) << 8) | (7u64 << 17) | (0xFu64 << 23);
        self.emit_alu(0x012, Some(rd), Some(ra), Some(sb), Some(Src::Reg(rc)), extra_hi, ctrl);
    }

    pub fn shf_l(&mut self, rd: u8, ra: u8, shift: Src, rc: u8, ctrl: Ctrl) {
        self.emit_alu(0x019, Some(rd), Some(ra), Some(shift), Some(Src::Reg(rc)), 3u64 << 9, ctrl);
    }

    pub fn shf_l_hi(&mut self, rd: u8, lo_reg: u8, shift: Src, hi_reg: u8, ctrl: Ctrl) {
        let extra_hi = (3u64 << 9) | (1u64 << 16);
        self.emit_alu(0x019, Some(rd), Some(lo_reg), Some(shift), Some(Src::Reg(hi_reg)), extra_hi, ctrl);
    }

    pub fn shf_r_u32_lo(&mut self, rd: u8, lo_reg: u8, shift: Src, hi_reg: u8, ctrl: Ctrl) {
        let extra_hi = (3u64 << 9) | (1u64 << 12);
        self.emit_alu(0x019, Some(rd), Some(lo_reg), Some(shift), Some(Src::Reg(hi_reg)), extra_hi, ctrl);
    }

    pub fn shf_r_u32(&mut self, rd: u8, lo_reg: u8, shift: Src, hi_reg: u8, ctrl: Ctrl) {
        let extra_hi = (3u64 << 9) | (1u64 << 12) | (1u64 << 16);
        self.emit_alu(0x019, Some(rd), Some(lo_reg), Some(shift), Some(Src::Reg(hi_reg)), extra_hi, ctrl);
    }

    pub fn shf_r_s32(&mut self, rd: u8, lo_reg: u8, shift: Src, hi_reg: u8, ctrl: Ctrl) {
        let extra_hi = (2u64 << 9) | (1u64 << 12) | (1u64 << 16);
        self.emit_alu(0x019, Some(rd), Some(lo_reg), Some(shift), Some(Src::Reg(hi_reg)), extra_hi, ctrl);
    }

    pub fn prmt(&mut self, rd: u8, ra: u8, sel: Src, rc: u8, ctrl: Ctrl) {
        self.emit_alu(0x016, Some(rd), Some(ra), Some(sel), Some(Src::Reg(rc)), 0, ctrl);
    }

    pub fn sel(&mut self, rd: u8, ra: u8, sb: Src, pred: Pred, ctrl: Ctrl) {
        let ps = ((pred.idx & 7) as u64) | ((pred.neg as u64) << 3);
        self.emit_alu(0x007, Some(rd), Some(ra), Some(sb), None, ps << 23, ctrl);
    }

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

    /// `IDP.4A.S8.S8 Rd, Ra, Rb, Rc` (verified `0x026`, `extra_hi = 0x0600`).
    pub fn idp4a_s8_s8(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        self.emit_alu(0x026, Some(rd), Some(ra), Some(Src::Reg(rb)), Some(Src::Reg(rc)), 0x0600, ctrl);
    }

    /// `IDP.4A.S8.U8 Rd, Ra, Rb, Rc` (verified `0x026`, `extra_hi = 0x0200`).
    pub fn idp4a_s8_u8(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        self.emit_alu(0x026, Some(rd), Some(ra), Some(Src::Reg(rb)), Some(Src::Reg(rc)), 0x0200, ctrl);
    }

    // =========================================================================
    // Floating-Point, SFU, Conversions, and Shuffles
    // =========================================================================

    pub fn ffma(&mut self, rd: u8, ra: u8, sb: Src, sc: Src, ctrl: Ctrl) {
        self.emit_alu(0x023, Some(rd), Some(ra), Some(sb), Some(sc), 0, ctrl);
    }

    pub fn fmul(&mut self, rd: u8, ra: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = 0x4u64 << 20;
        self.emit_alu(0x020, Some(rd), Some(ra), Some(sb), Some(Src::Reg(RZ)), extra_hi, ctrl);
    }

    pub fn fadd(&mut self, rd: u8, ra: u8, sb: Src, ctrl: Ctrl) {
        self.emit_alu(0x021, Some(rd), Some(ra), Some(sb), None, 0, ctrl);
    }

    /// `FADD Rd, Ra, imm` using legal `Sc` encoding (`form=2`, `0x421`; Turing rejects `form=4/5`).
    pub fn fadd_imm(&mut self, rd: u8, ra: u8, imm_bits: u32, ctrl: Ctrl) {
        self.emit_alu(0x021, Some(rd), Some(ra), None, Some(Src::Imm(imm_bits)), 0, ctrl);
    }

    /// `FADD Rd, Ra, c[bank][off]` using legal `Sc` encoding (`form=3`, `0x621`).
    pub fn fadd_cbuf(&mut self, rd: u8, ra: u8, bank: u8, off: u16, ctrl: Ctrl) {
        self.emit_alu(0x021, Some(rd), Some(ra), None, Some(Src::Cbuf(bank, off)), 0, ctrl);
    }

    pub fn fsub(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        let lo = 0x021u64
            | (1u64 << 9)
            | Self::guard_bits(self.guard)
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32)
            | (1u64 << 63);
        self.emit_raw(lo, ctrl.encode_hi());
    }

    pub fn fadd_mod(&mut self, rd: u8, ra: u8, neg_a: bool, abs_a: bool, sb: Src, ctrl: Ctrl) {
        let extra_hi = ((neg_a as u64) << 8) | ((abs_a as u64) << 9);
        self.emit_alu(0x021, Some(rd), Some(ra), Some(sb), None, extra_hi, ctrl);
    }

    pub fn fmnmx(&mut self, rd: u8, ra: u8, sb: Src, is_max: bool, ctrl: Ctrl) {
        let pred_bits: u64 = if is_max { 0xFu64 } else { 0x7u64 };
        self.emit_alu(0x009, Some(rd), Some(ra), Some(sb), None, pred_bits << 23, ctrl);
    }

    pub fn fsel(&mut self, rd: u8, ra: u8, sb: Src, pred: Pred, ctrl: Ctrl) {
        let ps = ((pred.idx & 7) as u64) | ((pred.neg as u64) << 3);
        self.emit_alu(0x008, Some(rd), Some(ra), Some(sb), None, ps << 23, ctrl);
    }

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

    /// `MUFU.TANH Rd, Rb` (native Turing `sm_75` hardware tanh, verified `0x2400`).
    pub fn mufu_tanh(&mut self, rd: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x108, Some(rd), None, Some(Src::Reg(rb)), None, 0x2400, ctrl);
    }

    pub fn f2f_f16_f32(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = (1u64 << 11) | (2u64 << 20);
        self.emit_alu(0x104, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    pub fn f2f_f32_f16(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = (2u64 << 11) | (1u64 << 20);
        self.emit_alu(0x104, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    pub fn hadd2_f32_from_f16(&mut self, rd: u8, ra: u8, high_half: bool, ctrl: Ctrl) {
        let lo = 0xA000_00FF_0000_0230u64 | ((rd as u64) << 16) | ((ra as u64) << 24);
        let hi = if high_half { 0x4C00u64 } else { 0x4800u64 };
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    pub fn hadd2(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x030, Some(rd), Some(ra), Some(Src::Reg(rb)), None, 0, ctrl);
    }

    pub fn hfma2(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        self.emit_alu(0x031, Some(rd), Some(ra), Some(Src::Reg(rb)), Some(Src::Reg(rc)), 0, ctrl);
    }

    pub fn hmul2(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        self.emit_alu(0x032, Some(rd), Some(ra), Some(Src::Reg(rb)), None, 0, ctrl);
    }

    pub fn i2f_u32(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = (2u64 << 11) | (2u64 << 20);
        self.emit_alu(0x106, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    pub fn i2f_s32(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        let extra_hi = (1u64 << 10) | (2u64 << 11) | (2u64 << 20);
        self.emit_alu(0x106, Some(rd), None, Some(sb), None, extra_hi, ctrl);
    }

    pub fn f2i_s32_f32_trunc(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        self.emit_alu(0x105, Some(rd), None, Some(sb), None, 0x0020_F100u64, ctrl);
    }

    pub fn flo_u32(&mut self, rd: u8, sb: Src, ctrl: Ctrl) {
        self.emit_alu(0x100, Some(rd), None, Some(sb), None, 0x000E_0000u64, ctrl);
    }

    pub fn shfl_idx(&mut self, rd: u8, ra: u8, src_lane: u8, ctrl: Ctrl) {
        assert!(src_lane < 32);
        let lo = 0x0F89u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | (0x1Fu64 << 40)
            | ((src_lane as u64) << 53);
        self.emit_with_pred(self.guard, lo, 7u64 << 17, ctrl);
    }

    pub fn shfl_down(&mut self, rd: u8, ra: u8, delta: u8, ctrl: Ctrl) {
        assert!(delta < 32);
        let lo = 0x0F89u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | (0x1Fu64 << 40)
            | ((delta as u64) << 53)
            | (2u64 << 58);
        self.emit_with_pred(self.guard, lo, 7u64 << 17, ctrl);
    }

    pub fn shfl_bfly(&mut self, rd: u8, ra: u8, xor_mask: u8, ctrl: Ctrl) {
        assert!(xor_mask < 32);
        let lo = 0x0F89u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | (0x1Fu64 << 40)
            | ((xor_mask as u64) << 53)
            | (3u64 << 58);
        self.emit_with_pred(self.guard, lo, 7u64 << 17, ctrl);
    }

    /// `SHFL.BFLY PT, Rd, Ra, Rb, 0x1f` (Turing `0x0589` verified on `nvdisasm -b SM75`).
    pub fn shfl_bfly_reg(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        let lo = 0x0589u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32)
            | (0x1Fu64 << 40)
            | (3u64 << 58);
        self.emit_with_pred(self.guard, lo, 7u64 << 17, ctrl);
    }

    /// `SHFL.IDX PT, Rd, Ra, Rb, 0x1f` (Turing `0x0589` verified on `nvdisasm -b SM75`).
    pub fn shfl_idx_reg(&mut self, rd: u8, ra: u8, rb: u8, ctrl: Ctrl) {
        let lo = 0x0589u64
            | ((rd as u64) << 16)
            | ((ra as u64) << 24)
            | ((rb as u64) << 32)
            | (0x1Fu64 << 40);
        self.emit_with_pred(self.guard, lo, 7u64 << 17, ctrl);
    }

    // =========================================================================
    // Turing Tensor Core Instructions (HMMA.1688, IMMA.8816, LDSM)
    // All encodings verified bit-exact against CUDA 12.9 `ptxas -arch=sm_75` + `nvdisasm -hex`.
    // =========================================================================

    /// `HMMA.1688.F32 Rd4, Ra2, Rb1, Rc4` (Turing `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`).
    /// Alignment: `Rd % 4 == 0`, `Ra % 2 == 0`, `Rc % 4 == 0` (or `RZ`).
    pub fn hmma_1688_f32(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: Ctrl) {
        assert!(rd % 4 == 0, "HMMA.1688 Rd must be 4-aligned");
        assert!(ra % 2 == 0, "HMMA.1688 Ra must be 2-aligned");
        assert!(rc == RZ || rc % 4 == 0, "HMMA.1688 Rc must be 4-aligned or RZ");
        let lo = 0x023cu64 | ((rd as u64) << 16) | ((ra as u64) << 24) | ((rb as u64) << 32);
        let hi = (rc as u64) | 0x1000u64;
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `IMMA.8816.S8.S8[.SAT] Rd2, Ra.ROW, Rb.COL, Rc2` (Turing `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`).
    /// Alignment: `Rd % 2 == 0`, `Rc % 2 == 0` (or `RZ`).
    pub fn imma_8816_s8_s8(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, sat: bool, ctrl: Ctrl) {
        assert!(rd % 2 == 0, "IMMA.8816 Rd must be 2-aligned");
        assert!(rc == RZ || rc % 2 == 0, "IMMA.8816 Rc must be 2-aligned or RZ");
        let lo = 0x0237u64 | ((rd as u64) << 16) | ((ra as u64) << 24) | ((rb as u64) << 32);
        let hi = (rc as u64) | 0x5400u64 | ((sat as u64) << 18);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `IMMA.8816.U8.S8[.SAT] Rd2, Ra.ROW, Rb.COL, Rc2` (verified `0x4400` in `hi`).
    pub fn imma_8816_u8_s8(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, sat: bool, ctrl: Ctrl) {
        assert!(rd % 2 == 0, "IMMA.8816 Rd must be 2-aligned");
        assert!(rc == RZ || rc % 2 == 0, "IMMA.8816 Rc must be 2-aligned or RZ");
        let lo = 0x0237u64 | ((rd as u64) << 16) | ((ra as u64) << 24) | ((rb as u64) << 32);
        let hi = (rc as u64) | 0x4400u64 | ((sat as u64) << 18);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// `LDSM.16.M88.2 Rd2, [Ra32 + imm24]` (verified `0x083b`, `hi = 0x0100`).
    pub fn ldsm_16_m88_x2(&mut self, rd: u8, addr32: u8, imm24: i32, ctrl: Ctrl) {
        assert!(rd % 2 == 0, "LDSM.M88.2 Rd must be 2-aligned");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x083bu64 | ((rd as u64) << 16) | ((addr32 as u64) << 24) | ((off as u64) << 40);
        self.emit_with_pred(self.guard, lo, 0x0100u64, ctrl);
    }

    /// `LDSM.16.M88.4 Rd4, [Ra32 + imm24]` (verified `0x083b`, `hi = 0x0200`).
    pub fn ldsm_16_m88_x4(&mut self, rd: u8, addr32: u8, imm24: i32, ctrl: Ctrl) {
        assert!(rd % 4 == 0, "LDSM.M88.4 Rd must be 4-aligned");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x083bu64 | ((rd as u64) << 16) | ((addr32 as u64) << 24) | ((off as u64) << 40);
        self.emit_with_pred(self.guard, lo, 0x0200u64, ctrl);
    }

    /// `LDSM.16.MT88.4 Rd4, [Ra32 + imm24]` (transposed, verified `0x083b`, `hi = 0x4200`).
    pub fn ldsm_16_mt88_x4(&mut self, rd: u8, addr32: u8, imm24: i32, ctrl: Ctrl) {
        assert!(rd % 4 == 0, "LDSM.MT88.4 Rd must be 4-aligned");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x083bu64 | ((rd as u64) << 16) | ((addr32 as u64) << 24) | ((off as u64) << 40);
        self.emit_with_pred(self.guard, lo, 0x4200u64, ctrl);
    }

    // =========================================================================
    // Global & Shared Memory (`sm_75`)
    // =========================================================================

    pub fn ldg_e(&mut self, size: MemSize, rd: u8, addr64: u8, imm24: i32, ctrl: Ctrl) {
        assert!(addr64 % 2 == 0, "LDG.E 64-bit address register must be even");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0381u64 | ((rd as u64) << 16) | ((addr64 as u64) << 24) | ((off as u64) << 40);
        let hi = (1u64 << 8)
            | ((size as u64) << 9)
            | (3u64 << 13)
            | (1u64 << 15)
            | (7u64 << 17)
            | (1u64 << 20);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    pub fn ldg_e_const(&mut self, size: MemSize, rd: u8, addr64: u8, imm24: i32, ctrl: Ctrl) {
        assert!(addr64 % 2 == 0, "LDG.E 64-bit address register must be even");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0381u64 | ((rd as u64) << 16) | ((addr64 as u64) << 24) | ((off as u64) << 40);
        let hi = (1u64 << 8)
            | ((size as u64) << 9)
            | (2u64 << 13)
            | (7u64 << 17)
            | (1u64 << 20);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    pub fn stg_e(&mut self, size: MemSize, addr64: u8, data: u8, imm24: i32, ctrl: Ctrl) {
        assert!(addr64 % 2 == 0, "STG.E 64-bit address register must be even");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0386u64 | ((addr64 as u64) << 24) | ((data as u64) << 32) | ((off as u64) << 40);
        let hi = (1u64 << 8)
            | ((size as u64) << 9)
            | (3u64 << 13)
            | (1u64 << 15)
            | (1u64 << 20);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    pub fn red_e_add_f32(&mut self, addr64: u8, data: u8, imm24: i32, ctrl: Ctrl) {
        assert!(addr64 % 2 == 0, "RED.E 64-bit address register must be even");
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x098eu64
            | ((addr64 as u64) << 24)
            | ((data as u64) << 32)
            | ((off as u64) << 40);
        let hi = (1u64 << 8) | (3u64 << 9) | (2u64 << 13) | (2u64 << 15) | (1u64 << 20);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    pub fn lds(&mut self, size: MemSize, rd: u8, addr32: u8, imm24: i32, ctrl: Ctrl) {
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0984u64 | ((rd as u64) << 16) | ((addr32 as u64) << 24) | ((off as u64) << 40);
        let hi = (1u64 << 12) | ((size as u64) << 9);
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    pub fn sts(&mut self, size: MemSize, addr32: u8, data: u8, imm24: i32, ctrl: Ctrl) {
        let off = (imm24 as u32) & 0x00FF_FFFF;
        let lo = 0x0388u64 | ((addr32 as u64) << 24) | ((data as u64) << 32) | ((off as u64) << 40);
        let hi = (size as u64) << 9;
        self.emit_with_pred(self.guard, lo, hi, ctrl);
    }

    /// Resolve branch labels, pad to 128-byte boundary with `NOP`, and return raw `sm_75` SASS bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for fx in &self.fixups {
            let target_idx = self.labels[fx.label.0].expect("branch target label was never bound");
            let rel_bytes: i64 = ((target_idx as i64) - ((fx.insn_idx as i64) + 1)) * 16;
            assert!(rel_bytes & 0xF == 0);
            let lo_bits = ((rel_bytes as u64) & 0xFFFF_FFFF) << 32;
            let hi_bits = ((rel_bytes as u64) >> 32) & 0x3_FFFF;
            self.words[fx.insn_idx * 2] |= lo_bits;
            self.words[fx.insn_idx * 2 + 1] |= hi_bits;
        }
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
    fn test_sm75_encodings_match_cuda129_oracle() {
        let mut a = Sm75Asm::new();
        // Verified verbatim against CUDA 12.9 `ptxas -arch=sm_75` + `nvdisasm -hex`:
        a.bar_sync_id(0, Ctrl::stall(5));
        assert_eq!(a.words[0], 0x0000_0000_0000_7b1d);
        assert_eq!(a.words[1], 0x000f_ea00_0000_0000);

        a.bar_sync_id(1, Ctrl::stall(5));
        assert_eq!(a.words[2], 0x0040_0000_0000_7b1d);
        assert_eq!(a.words[3], 0x000f_ea00_0000_0000);

        a.hmma_1688_f32(8, 52, 54, 8, Ctrl::stall(1));
        assert_eq!(a.words[4], 0x0000_0036_3408_723c);
        assert_eq!(a.words[5] & 0x0000_FFFF, 0x1008);

        a.imma_8816_s8_s8(52, 54, 55, 52, false, Ctrl::stall(1));
        assert_eq!(a.words[6], 0x0000_0037_3634_7237);
        assert_eq!(a.words[7] & 0x000F_FFFF, 0x0000_5434);

        a.imma_8816_s8_s8(20, 22, 23, 20, true, Ctrl::stall(1));
        assert_eq!(a.words[8], 0x0000_0017_1614_7237);
        assert_eq!(a.words[9] & 0x000F_FFFF, 0x0004_5414);

        a.imma_8816_u8_s8(40, 7, 12, 40, false, Ctrl::stall(1));
        assert_eq!(a.words[10], 0x0000_000c_0728_7237);
        assert_eq!(a.words[11] & 0x000F_FFFF, 0x0000_4428);

        a.ldsm_16_m88_x4(20, 25, 0x20, Ctrl::stall(1).with_wr(0));
        assert_eq!(a.words[12], 0x0000_2000_1914_783b);
        assert_eq!(a.words[13], 0x000e_2200_0000_0200);

        a.ldsm_16_mt88_x4(20, RZ, 0x40, Ctrl::stall(1));
        assert_eq!(a.words[14], 0x0000_4000_ff14_783b);
        assert_eq!(a.words[15] & 0xFFFF, 0x4200);

        a.ldsm_16_m88_x2(2, RZ, 0x60, Ctrl::stall(1));
        assert_eq!(a.words[16], 0x0000_6000_ff02_783b);
        assert_eq!(a.words[17] & 0xFFFF, 0x0100);

        a.uldc_64(8, 0, 0x160, Ctrl::stall(2));
        assert_eq!(a.words[18], 0x0000_5800_0008_7ab9);
        assert_eq!(a.words[19], 0x000f_e400_0000_0a00);

        a.shfl_bfly(16, 0, 0x10, Ctrl::stall(4));
        assert_eq!(a.words[20], 0x0e00_1f00_0010_7f89);
        assert_eq!(a.words[21], 0x000f_e800_000e_0000);

        a.shfl_bfly_reg(18, 0, 25, Ctrl::stall(2));
        assert_eq!(a.words[22], 0x0c00_1f19_0012_7589);
        assert_eq!(a.words[23], 0x000f_e400_000e_0000);

        a.idp4a_s8_s8(5, 4, 5, 6, Ctrl::stall_yield(2));
        assert_eq!(a.words[24], 0x0000_0005_0405_7226);
        assert_eq!(a.words[25], 0x000f_c400_0000_0606);

        a.idp4a_s8_u8(26, 26, 6, 17, Ctrl::stall(1));
        assert_eq!(a.words[26], 0x0000_0006_1a1a_7226);
        assert_eq!(a.words[27], 0x000f_e200_0000_0211);

        a.mufu_tanh(15, 6, Ctrl::stall(1));
        assert_eq!(a.words[28], 0x0000_0006_000f_7308);
        assert_eq!(a.words[29], 0x000f_e200_0000_2400);

        a.red_e_add_f32(2, 13, 0x40, Ctrl::stall(1));
        assert_eq!(a.words[30], 0x0000_400d_0200_798e);
        assert_eq!(a.words[31], 0x000f_e200_0011_4700);
    }
}
