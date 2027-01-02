//! Type-safe pure-Rust AMD Vega 20 / GCN 5 (`gfx906`, Wave64) AMDGPU ISA assembler.
//!
//! Covers Instinct MI50 32 GiB HBM2, MI60, and Radeon VII (abandoned by modern ROCm).
//! Every instruction encoding in this module was verified directly against
//! `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx906` and `llvm-objdump` (LLVM 23.1.7).
//!
//! Primary source: AMD *Vega 7nm Shader Instruction Set Architecture* Reference Guide.
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//!
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero `unsafe`.

use crate::arch_vega_rdna2::{try_encode_inline_f32_bits, try_encode_inline_int};

/// Scalar general-purpose register (`s0..=s101`, or special encodings `VCC_LO=106`, `EXEC_LO=126`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sgpr(pub u8);

/// Vector general-purpose register (`v0..=v255`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vgpr(pub u8);

pub const VCC_LO: u8 = 106;
pub const VCC_HI: u8 = 107;
pub const EXEC_LO: u8 = 126;
pub const EXEC_HI: u8 = 127;
pub const SCC: u8 = 253;
/// Special `saddr` encoding meaning `off` (no SGPR base address) on `gfx906` `GLOBAL` instructions.
pub const GFX906_GLOBAL_SADDR_OFF: u8 = 0x7F;

/// Scalar source operand for `SOP1`/`SOP2`/`SOPC`/`VOP1`/`VOP2`/`VOP3`/`VOP3P`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ssrc {
    S(u8),
    Inline(u8),
    Lit(u32),
}

impl Ssrc {
    #[inline]
    pub const fn s(n: u8) -> Self {
        Self::S(n)
    }

    #[inline]
    pub const fn int(val: i32) -> Self {
        match try_encode_inline_int(val) {
            Some(enc) => Self::Inline(enc),
            None => Self::Lit(val as u32),
        }
    }

    #[inline]
    pub const fn u32(val: u32) -> Self {
        if val <= 64 {
            Self::Inline(128 + val as u8)
        } else if val >= 0xFFFF_FFF0 {
            let signed = val as i32;
            match try_encode_inline_int(signed) {
                Some(enc) => Self::Inline(enc),
                None => Self::Lit(val),
            }
        } else if let Some(enc) = try_encode_inline_f32_bits(val) {
            Self::Inline(enc)
        } else {
            Self::Lit(val)
        }
    }

    #[inline]
    pub fn f32(val: f32) -> Self {
        let bits = val.to_bits();
        match try_encode_inline_f32_bits(bits) {
            Some(enc) => Self::Inline(enc),
            None => Self::Lit(bits),
        }
    }

    #[inline]
    pub const fn vcc_lo() -> Self {
        Self::S(VCC_LO)
    }

    #[inline]
    pub const fn exec_lo() -> Self {
        Self::S(EXEC_LO)
    }

    #[inline]
    pub const fn encode(self) -> (u8, Option<u32>) {
        match self {
            Self::S(n) => (n, None),
            Self::Inline(code) => (code, None),
            Self::Lit(lit) => (0xFF, Some(lit)),
        }
    }

    /// Encode as a 9-bit VOP3/VOP3P source operand (forbids literals on `gfx906`!).
    #[inline]
    pub fn encode_vop3(self) -> u16 {
        match self {
            Self::S(n) => n as u16,
            Self::Inline(code) => code as u16,
            Self::Lit(lit) => panic!(
                "gfx906 VOP3/VOP3P does not support 32-bit literal operand 0x{lit:08x}; materialize in SGPR/VGPR first"
            ),
        }
    }
}

/// Vector/scalar source operand for `VOP1`/`VOP2`/`VOPC`/`VOP3`/`VOP3P`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vsrc {
    V(u8),
    S(u8),
    Inline(u8),
    Lit(u32),
}

impl Vsrc {
    #[inline]
    pub const fn v(n: u8) -> Self {
        Self::V(n)
    }
    #[inline]
    pub const fn s(n: u8) -> Self {
        Self::S(n)
    }
    #[inline]
    pub const fn int(val: i32) -> Self {
        match try_encode_inline_int(val) {
            Some(enc) => Self::Inline(enc),
            None => Self::Lit(val as u32),
        }
    }
    #[inline]
    pub const fn u32(val: u32) -> Self {
        match Ssrc::u32(val) {
            Ssrc::Inline(enc) => Self::Inline(enc),
            Ssrc::Lit(lit) => Self::Lit(lit),
            Ssrc::S(s) => Self::S(s),
        }
    }
    #[inline]
    pub fn f32(val: f32) -> Self {
        match Ssrc::f32(val) {
            Ssrc::Inline(enc) => Self::Inline(enc),
            Ssrc::Lit(lit) => Self::Lit(lit),
            Ssrc::S(s) => Self::S(s),
        }
    }

    #[inline]
    pub const fn encode_e32(self) -> (u16, Option<u32>) {
        match self {
            Self::V(n) => (256 + n as u16, None),
            Self::S(n) => (n as u16, None),
            Self::Inline(code) => (code as u16, None),
            Self::Lit(lit) => (0xFF, Some(lit)),
        }
    }

    #[inline]
    pub fn encode_vop3(self) -> u16 {
        match self {
            Self::V(n) => 256 + n as u16,
            Self::S(n) => n as u16,
            Self::Inline(code) => code as u16,
            Self::Lit(lit) => panic!(
                "gfx906 VOP3/VOP3P does not support 32-bit literal operand 0x{lit:08x}; materialize in SGPR/VGPR first"
            ),
        }
    }
}

/// Comparison condition code shared by `v_cmp_*` e32/e64 encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
}

/// Opaque branch target label resolved during [`AsmGfx906::finish`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Label(pub usize);

struct Fixup {
    word_idx: usize,
    label: Label,
}

/// `ds_swizzle_b32` offset encoding for `xor` butterfly swap within each 32-lane half-wave.
/// Verified against `llvm-objdump`: SWAP(1)=`0x041F`, SWAP(2)=`0x081F`, SWAP(4)=`0x101F`,
/// SWAP(8)=`0x201F`, SWAP(16)=`0x401F`.
#[inline]
pub const fn swizzle_xor_offset(xor_mask: u16) -> u16 {
    0x001F | ((xor_mask & 0x1F) << 10)
}

/// Encode `s_waitcnt` immediate for `gfx906` (GCN 5):
/// `vmcnt` (6-bit split: `[3:0]` + `[15:14]<<4`), `expcnt` `[6:4]`, `lgkmcnt` `[11:8]`.
#[inline]
pub const fn encode_waitcnt_gfx906(vmcnt: u8, expcnt: u8, lgkmcnt: u8) -> u16 {
    let vm = if vmcnt > 63 { 63 } else { vmcnt } as u16;
    let ex = if expcnt > 7 { 7 } else { expcnt } as u16;
    let lg = if lgkmcnt > 15 { 15 } else { lgkmcnt } as u16;
    (vm & 0xF) | ((ex & 0x7) << 4) | ((lg & 0xF) << 8) | (((vm >> 4) & 0x3) << 14)
}

/// Pure-Rust `gfx906` (Vega 20 / GCN 5, Wave64) instruction assembler.
#[derive(Default)]
pub struct AsmGfx906 {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl AsmGfx906 {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.words.len() * 4
    }

    #[inline]
    fn emit1(&mut self, w0: u32) {
        self.words.push(w0);
    }

    #[inline]
    fn emit2(&mut self, w0: u32, w1: u32) {
        self.words.push(w0);
        self.words.push(w1);
    }

    #[inline]
    pub fn create_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    #[inline]
    pub fn bind_label(&mut self, label: Label) {
        assert!(self.labels[label.0].is_none(), "label {} bound twice", label.0);
        self.labels[label.0] = Some(self.words.len());
    }

    /// Resolve all branch fixups and emit raw little-endian machine-code bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for fx in self.fixups {
            let target = self.labels[fx.label.0]
                .unwrap_or_else(|| panic!("unbound gfx906 branch label {}", fx.label.0));
            let rel = (target as isize) - (fx.word_idx as isize + 1);
            assert!(
                rel >= i16::MIN as isize && rel <= i16::MAX as isize,
                "gfx906 branch offset {rel} out of i16 range"
            );
            self.words[fx.word_idx] = (self.words[fx.word_idx] & 0xFFFF_0000) | ((rel as i16 as u16) as u32);
        }
        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    // -----------------------------------------------------------------------
    // SOP1 (`0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0`)
    // -----------------------------------------------------------------------
    #[inline]
    fn sop1(&mut self, op: u8, sdst: u8, src0: Ssrc) {
        let (s0, lit) = src0.encode();
        self.emit1(0xBE80_0000 | ((sdst as u32) << 16) | ((op as u32) << 8) | (s0 as u32));
        if let Some(l) = lit {
            self.emit1(l);
        }
    }

    pub fn s_mov_b32(&mut self, dst: Sgpr, src: Ssrc) {
        self.sop1(0x00, dst.0, src);
    }
    pub fn s_mov_b64(&mut self, dst: Sgpr, src: Ssrc) {
        self.sop1(0x01, dst.0, src);
    }
    pub fn s_not_b32(&mut self, dst: Sgpr, src: Ssrc) {
        self.sop1(0x04, dst.0, src);
    }
    pub fn s_not_b64(&mut self, dst: Sgpr, src: Ssrc) {
        self.sop1(0x05, dst.0, src);
    }
    pub fn s_and_saveexec_b64(&mut self, dst: Sgpr, src: Ssrc) {
        self.sop1(0x20, dst.0, src);
    }

    // -----------------------------------------------------------------------
    // SOP2 (`0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0`)
    // -----------------------------------------------------------------------
    #[inline]
    fn sop2(&mut self, op: u8, sdst: u8, src0: Ssrc, src1: Ssrc) {
        let (s0, l0) = src0.encode();
        let (s1, l1) = src1.encode();
        assert!(!(l0.is_some() && l1.is_some()), "gfx906 SOP2 allows at most one literal");
        self.emit1(0x8000_0000 | ((op as u32) << 23) | ((sdst as u32) << 16) | ((s1 as u32) << 8) | (s0 as u32));
        if let Some(l) = l0.or(l1) {
            self.emit1(l);
        }
    }

    pub fn s_add_u32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x00, dst.0, a, b);
    }
    pub fn s_sub_u32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x01, dst.0, a, b);
    }
    pub fn s_add_i32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x02, dst.0, a, b);
    }
    pub fn s_sub_i32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x03, dst.0, a, b);
    }
    pub fn s_addc_u32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x04, dst.0, a, b);
    }
    pub fn s_subb_u32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x05, dst.0, a, b);
    }
    pub fn s_min_u32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x07, dst.0, a, b);
    }
    pub fn s_max_u32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x09, dst.0, a, b);
    }
    pub fn s_cselect_b32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x0A, dst.0, a, b);
    }
    pub fn s_cselect_b64(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x0B, dst.0, a, b);
    }
    pub fn s_and_b32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x0C, dst.0, a, b);
    }
    pub fn s_and_b64(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x0D, dst.0, a, b);
    }
    pub fn s_or_b32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x0E, dst.0, a, b);
    }
    pub fn s_or_b64(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x0F, dst.0, a, b);
    }
    pub fn s_xor_b32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x10, dst.0, a, b);
    }
    pub fn s_andn2_b64(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x13, dst.0, a, b);
    }
    pub fn s_lshl_b32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x1C, dst.0, a, b);
    }
    pub fn s_lshl_b64(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x1D, dst.0, a, b);
    }
    pub fn s_lshr_b32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x1E, dst.0, a, b);
    }
    pub fn s_lshr_b64(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x1F, dst.0, a, b);
    }
    pub fn s_mul_i32(&mut self, dst: Sgpr, a: Ssrc, b: Ssrc) {
        self.sop2(0x24, dst.0, a, b);
    }

    // -----------------------------------------------------------------------
    // SOPC (`0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0`)
    // -----------------------------------------------------------------------
    #[inline]
    fn sopc(&mut self, op: u8, src0: Ssrc, src1: Ssrc) {
        let (s0, l0) = src0.encode();
        let (s1, l1) = src1.encode();
        assert!(!(l0.is_some() && l1.is_some()), "gfx906 SOPC allows at most one literal");
        self.emit1(0xBF00_0000 | ((op as u32) << 16) | ((s1 as u32) << 8) | (s0 as u32));
        if let Some(l) = l0.or(l1) {
            self.emit1(l);
        }
    }

    pub fn s_cmp_lt_i32(&mut self, a: Ssrc, b: Ssrc) {
        self.sopc(0x04, a, b);
    }
    pub fn s_cmp_ge_i32(&mut self, a: Ssrc, b: Ssrc) {
        self.sopc(0x03, a, b);
    }
    pub fn s_cmp_eq_u32(&mut self, a: Ssrc, b: Ssrc) {
        self.sopc(0x06, a, b);
    }
    pub fn s_cmp_lg_u32(&mut self, a: Ssrc, b: Ssrc) {
        self.sopc(0x07, a, b);
    }
    pub fn s_cmp_gt_u32(&mut self, a: Ssrc, b: Ssrc) {
        self.sopc(0x08, a, b);
    }
    pub fn s_cmp_ge_u32(&mut self, a: Ssrc, b: Ssrc) {
        self.sopc(0x09, a, b);
    }
    pub fn s_cmp_lt_u32(&mut self, a: Ssrc, b: Ssrc) {
        self.sopc(0x0A, a, b);
    }
    pub fn s_cmp_le_u32(&mut self, a: Ssrc, b: Ssrc) {
        self.sopc(0x0B, a, b);
    }

    // -----------------------------------------------------------------------
    // SOPK (`0xB000_0000 | (op << 23) | (sdst << 16) | simm16`)
    // -----------------------------------------------------------------------
    pub fn s_movk_i32(&mut self, dst: Sgpr, imm16: i16) {
        self.emit1(0xB000_0000 | ((dst.0 as u32) << 16) | ((imm16 as u16) as u32));
    }
    pub fn s_addk_i32(&mut self, dst: Sgpr, imm16: i16) {
        self.emit1(0xB700_0000 | ((dst.0 as u32) << 16) | ((imm16 as u16) as u32));
    }

    // -----------------------------------------------------------------------
    // SOPP (`0xBF80_0000 | (op << 16) | simm16`)
    // -----------------------------------------------------------------------
    #[inline]
    fn sopp_branch(&mut self, op: u8, label: Label) {
        let word_idx = self.words.len();
        self.emit1(0xBF80_0000 | ((op as u32) << 16));
        self.fixups.push(Fixup { word_idx, label });
    }

    pub fn s_nop(&mut self, cnt: u8) {
        self.emit1(0xBF80_0000 | ((cnt & 0x0F) as u32));
    }
    pub fn s_endpgm(&mut self) {
        self.emit1(0xBF81_0000);
    }
    pub fn s_branch(&mut self, label: Label) {
        self.sopp_branch(0x02, label);
    }
    pub fn s_cbranch_scc0(&mut self, label: Label) {
        self.sopp_branch(0x04, label);
    }
    pub fn s_cbranch_scc1(&mut self, label: Label) {
        self.sopp_branch(0x05, label);
    }
    pub fn s_cbranch_vccz(&mut self, label: Label) {
        self.sopp_branch(0x06, label);
    }
    pub fn s_cbranch_vccnz(&mut self, label: Label) {
        self.sopp_branch(0x07, label);
    }
    pub fn s_cbranch_execz(&mut self, label: Label) {
        self.sopp_branch(0x08, label);
    }
    pub fn s_cbranch_execnz(&mut self, label: Label) {
        self.sopp_branch(0x09, label);
    }
    pub fn s_barrier(&mut self) {
        self.emit1(0xBF8A_0000);
    }
    pub fn s_waitcnt(&mut self, vmcnt: u8, expcnt: u8, lgkmcnt: u8) {
        let imm = encode_waitcnt_gfx906(vmcnt, expcnt, lgkmcnt);
        self.emit1(0xBF8C_0000 | (imm as u32));
    }
    pub fn s_waitcnt_vmcnt(&mut self, vmcnt: u8) {
        self.s_waitcnt(vmcnt, 7, 15);
    }
    pub fn s_waitcnt_lgkmcnt(&mut self, lgkmcnt: u8) {
        self.s_waitcnt(63, 7, lgkmcnt);
    }
    pub fn s_waitcnt_all(&mut self) {
        self.s_waitcnt(0, 7, 0);
    }

    // -----------------------------------------------------------------------
    // SMEM (`0xC000_0000`) — verified against LLVM `llvm-objdump`
    // -----------------------------------------------------------------------
    #[inline]
    fn smem_load_imm(&mut self, op: u8, sdata: Sgpr, sbase_pair: Sgpr, offset: u32) {
        assert!(sbase_pair.0 % 2 == 0, "SMEM sbase must be even-aligned");
        assert!(offset <= 0x001F_FFFF, "gfx906 SMEM offset out of 21-bit range");
        let w0 = 0xC000_0000
            | ((op as u32) << 18)
            | (1 << 17) // imm = 1
            | ((sdata.0 as u32) << 6)
            | ((sbase_pair.0 as u32) >> 1);
        self.emit2(w0, offset);
    }

    #[inline]
    fn smem_load_sgpr(&mut self, op: u8, sdata: Sgpr, sbase_pair: Sgpr, soff: Sgpr) {
        assert!(sbase_pair.0 % 2 == 0, "SMEM sbase must be even-aligned");
        let w0 = 0xC000_0000
            | ((op as u32) << 18)
            | ((sdata.0 as u32) << 6)
            | ((sbase_pair.0 as u32) >> 1);
        self.emit2(w0, soff.0 as u32);
    }

    pub fn s_load_dword(&mut self, sdata: Sgpr, sbase: Sgpr, off: u32) {
        self.smem_load_imm(0x00, sdata, sbase, off);
    }
    pub fn s_load_dword_soff(&mut self, sdata: Sgpr, sbase: Sgpr, soff: Sgpr) {
        self.smem_load_sgpr(0x00, sdata, sbase, soff);
    }
    pub fn s_load_dwordx2(&mut self, sdata: Sgpr, sbase: Sgpr, off: u32) {
        self.smem_load_imm(0x01, sdata, sbase, off);
    }
    pub fn s_load_dwordx4(&mut self, sdata: Sgpr, sbase: Sgpr, off: u32) {
        self.smem_load_imm(0x02, sdata, sbase, off);
    }
    pub fn s_load_dwordx8(&mut self, sdata: Sgpr, sbase: Sgpr, off: u32) {
        self.smem_load_imm(0x03, sdata, sbase, off);
    }
    pub fn s_load_dwordx16(&mut self, sdata: Sgpr, sbase: Sgpr, off: u32) {
        self.smem_load_imm(0x04, sdata, sbase, off);
    }
    pub fn s_memtime(&mut self, sdata: Sgpr) {
        self.emit2(0xC090_0000 | ((sdata.0 as u32) << 6), 0);
    }

    // -----------------------------------------------------------------------
    // VOP1 (`0x7E00_0000 | (vdst << 17) | (op << 9) | src0`)
    // -----------------------------------------------------------------------
    #[inline]
    fn vop1(&mut self, op: u8, vdst: u8, src0: Vsrc) {
        let (s0, lit) = src0.encode_e32();
        self.emit1(0x7E00_0000 | ((vdst as u32) << 17) | ((op as u32) << 9) | (s0 as u32));
        if let Some(l) = lit {
            self.emit1(l);
        }
    }

    pub fn v_mov_b32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x01, dst.0, src);
    }
    pub fn v_readfirstlane_b32(&mut self, sdst: Sgpr, src: Vgpr) {
        self.vop1(0x02, sdst.0, Vsrc::V(src.0));
    }
    pub fn v_cvt_f32_i32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x05, dst.0, src);
    }
    pub fn v_cvt_f32_u32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x06, dst.0, src);
    }
    pub fn v_cvt_u32_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x07, dst.0, src);
    }
    pub fn v_cvt_i32_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x08, dst.0, src);
    }
    pub fn v_cvt_f16_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x0A, dst.0, src);
    }
    pub fn v_cvt_f32_f16(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x0B, dst.0, src);
    }
    /// Hardware unsigned byte-to-FP32 unpack (`byte 0` = bits `[7:0]`, VOP1 `0x11`).
    /// Primary origin: IEEE 754 binary32 & AMD Vega 7nm Open ISA Guide.
    /// Engineering inspiration: `@Darkfibr3` (BLACKADDER v2.8.0) packed S8/S4 KV & weight decode.
    pub fn v_cvt_f32_ubyte0(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x11, dst.0, src);
    }
    /// Hardware unsigned byte-to-FP32 unpack (`byte 1` = bits `[15:8]`, VOP1 `0x12`).
    pub fn v_cvt_f32_ubyte1(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x12, dst.0, src);
    }
    /// Hardware unsigned byte-to-FP32 unpack (`byte 2` = bits `[23:16]`, VOP1 `0x13`).
    pub fn v_cvt_f32_ubyte2(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x13, dst.0, src);
    }
    /// Hardware unsigned byte-to-FP32 unpack (`byte 3` = bits `[31:24]`, VOP1 `0x14`).
    pub fn v_cvt_f32_ubyte3(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x14, dst.0, src);
    }
    pub fn v_fract_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x1B, dst.0, src);
    }
    pub fn v_trunc_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x1C, dst.0, src);
    }
    pub fn v_rndne_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x1E, dst.0, src);
    }
    pub fn v_floor_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x1F, dst.0, src);
    }
    pub fn v_exp_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x20, dst.0, src);
    }
    pub fn v_log_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x21, dst.0, src);
    }
    pub fn v_rcp_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x22, dst.0, src);
    }
    pub fn v_rsq_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x24, dst.0, src);
    }
    pub fn v_sqrt_f32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x27, dst.0, src);
    }
    pub fn v_not_b32(&mut self, dst: Vgpr, src: Vsrc) {
        self.vop1(0x2B, dst.0, src);
    }

    // -----------------------------------------------------------------------
    // VOP2 (`(op << 25) | (vdst << 17) | (vsrc1 << 9) | src0`)
    // -----------------------------------------------------------------------
    #[inline]
    fn vop2(&mut self, op: u8, vdst: Vgpr, src0: Vsrc, vsrc1: Vgpr) {
        let (s0, lit) = src0.encode_e32();
        self.emit1(
            ((op as u32) << 25)
                | ((vdst.0 as u32) << 17)
                | ((vsrc1.0 as u32) << 9)
                | (s0 as u32),
        );
        if let Some(l) = lit {
            self.emit1(l);
        }
    }

    pub fn v_cndmask_b32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x00, dst, a, b);
    }
    pub fn v_add_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x01, dst, a, b);
    }
    pub fn v_sub_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x02, dst, a, b);
    }
    pub fn v_subrev_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x03, dst, a, b);
    }
    pub fn v_mul_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x05, dst, a, b);
    }
    pub fn v_mul_i32_i24(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x06, dst, a, b);
    }
    pub fn v_mul_u32_u24(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x08, dst, a, b);
    }
    pub fn v_min_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x0A, dst, a, b);
    }
    pub fn v_max_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x0B, dst, a, b);
    }
    pub fn v_min_i32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x0C, dst, a, b);
    }
    pub fn v_max_i32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x0D, dst, a, b);
    }
    pub fn v_min_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x0E, dst, a, b);
    }
    pub fn v_max_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x0F, dst, a, b);
    }
    pub fn v_lshrrev_b32(&mut self, dst: Vgpr, shift: Vsrc, val: Vgpr) {
        self.vop2(0x10, dst, shift, val);
    }
    pub fn v_ashrrev_i32(&mut self, dst: Vgpr, shift: Vsrc, val: Vgpr) {
        self.vop2(0x11, dst, shift, val);
    }
    pub fn v_lshlrev_b32(&mut self, dst: Vgpr, shift: Vsrc, val: Vgpr) {
        self.vop2(0x12, dst, shift, val);
    }
    pub fn v_and_b32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x13, dst, a, b);
    }
    pub fn v_or_b32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x14, dst, a, b);
    }
    pub fn v_xor_b32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x15, dst, a, b);
    }
    pub fn v_mac_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x16, dst, a, b);
    }
    pub fn v_add_co_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x19, dst, a, b);
    }
    pub fn v_addc_co_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x1C, dst, a, b);
    }
    pub fn v_add_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x34, dst, a, b);
    }
    pub fn v_sub_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x35, dst, a, b);
    }
    pub fn v_subrev_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x36, dst, a, b);
    }
    pub fn v_fmac_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vgpr) {
        self.vop2(0x3B, dst, a, b);
    }

    // -----------------------------------------------------------------------
    // VOPC (`0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0`) -> writes VCC
    // -----------------------------------------------------------------------
    #[inline]
    fn vopc_e32(&mut self, base_op: u8, cmp: CmpOp, src0: Vsrc, vsrc1: Vgpr) {
        let op = base_op + cmp as u8;
        let (s0, lit) = src0.encode_e32();
        self.emit1(0x7C00_0000 | ((op as u32) << 17) | ((vsrc1.0 as u32) << 9) | (s0 as u32));
        if let Some(l) = lit {
            self.emit1(l);
        }
    }

    pub fn v_cmp_f32(&mut self, cmp: CmpOp, a: Vsrc, b: Vgpr) {
        // f32: LT=0x41, EQ=0x42, LE=0x43, GT=0x44, LG=0x45, GE=0x46 (neq=0x4D)
        let op = if cmp == CmpOp::Ne { 0x4D } else { 0x40 + cmp as u8 };
        let (s0, lit) = a.encode_e32();
        self.emit1(0x7C00_0000 | ((op as u32) << 17) | ((b.0 as u32) << 9) | (s0 as u32));
        if let Some(l) = lit {
            self.emit1(l);
        }
    }
    pub fn v_cmp_i32(&mut self, cmp: CmpOp, a: Vsrc, b: Vgpr) {
        self.vopc_e32(0xC0, cmp, a, b);
    }
    pub fn v_cmp_u32(&mut self, cmp: CmpOp, a: Vsrc, b: Vgpr) {
        self.vopc_e32(0xC8, cmp, a, b);
    }

    /// VOP3b `v_cmp_*_e64` writing comparison mask to `sdst` pair (e.g. `VCC_LO` or `s[4:5]`).
    #[inline]
    fn v_cmp_e64(&mut self, op: u16, sdst: u8, a: Vsrc, b: Vsrc) {
        let s0 = a.encode_vop3() as u32;
        let s1 = b.encode_vop3() as u32;
        self.emit2(
            0xD000_0000 | ((op as u32) << 16) | (sdst as u32),
            s0 | (s1 << 9),
        );
    }
    pub fn v_cmp_f32_e64(&mut self, cmp: CmpOp, sdst: u8, a: Vsrc, b: Vsrc) {
        let op = if cmp == CmpOp::Ne { 0x4D } else { 0x40 + cmp as u16 };
        self.v_cmp_e64(op, sdst, a, b);
    }
    pub fn v_cmp_i32_e64(&mut self, cmp: CmpOp, sdst: u8, a: Vsrc, b: Vsrc) {
        self.v_cmp_e64(0xC0 + cmp as u16, sdst, a, b);
    }
    pub fn v_cmp_u32_e64(&mut self, cmp: CmpOp, sdst: u8, a: Vsrc, b: Vsrc) {
        self.v_cmp_e64(0xC8 + cmp as u16, sdst, a, b);
    }
    pub fn v_cmpx_lt_u32_e64(&mut self, sdst: u8, a: Vsrc, b: Vsrc) {
        self.v_cmp_e64(0xD9, sdst, a, b);
    }

    // -----------------------------------------------------------------------
    // VOP3 (`0xD000_0000`) & VOP3P DL-Ops (`0xD380_0000`)
    // -----------------------------------------------------------------------
    #[inline]
    fn vop3(&mut self, op: u16, vdst: u8, a: Vsrc, b: Vsrc, c: Vsrc) {
        let s0 = a.encode_vop3() as u32;
        let s1 = b.encode_vop3() as u32;
        let s2 = c.encode_vop3() as u32;
        self.emit2(
            0xD000_0000 | ((op as u32) << 16) | (vdst as u32),
            s0 | (s1 << 9) | (s2 << 18),
        );
    }

    pub fn v_cndmask_b32_e64(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc, ssrc_mask: Sgpr) {
        self.vop3(0x100, dst.0, a, b, Vsrc::S(ssrc_mask.0));
    }
    pub fn v_mad_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc, c: Vsrc) {
        self.vop3(0x1C1, dst.0, a, b, c);
    }
    pub fn v_mad_u32_u24(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc, c: Vsrc) {
        self.vop3(0x1C3, dst.0, a, b, c);
    }
    pub fn v_bfe_u32(&mut self, dst: Vgpr, src: Vsrc, offset: Vsrc, width: Vsrc) {
        self.vop3(0x1C8, dst.0, src, offset, width);
    }
    pub fn v_bfe_i32(&mut self, dst: Vgpr, src: Vsrc, offset: Vsrc, width: Vsrc) {
        self.vop3(0x1C9, dst.0, src, offset, width);
    }
    pub fn v_bfi_b32(&mut self, dst: Vgpr, mask: Vsrc, a: Vsrc, b: Vsrc) {
        self.vop3(0x1CA, dst.0, mask, a, b);
    }
    pub fn v_fma_f32(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc, c: Vsrc) {
        self.vop3(0x1CB, dst.0, a, b, c);
    }
    pub fn v_perm_b32(&mut self, dst: Vgpr, hi: Vsrc, lo: Vsrc, sel: Vsrc) {
        self.vop3(0x1ED, dst.0, hi, lo, sel);
    }
    pub fn v_lshl_add_u32(&mut self, dst: Vgpr, a: Vsrc, shift: Vsrc, c: Vsrc) {
        self.vop3(0x1FD, dst.0, a, shift, c);
    }
    pub fn v_add3_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc, c: Vsrc) {
        self.vop3(0x1FF, dst.0, a, b, c);
    }
    pub fn v_mul_lo_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc) {
        self.vop3(0x285, dst.0, a, b, Vsrc::Inline(128));
    }
    pub fn v_mul_hi_u32(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc) {
        self.vop3(0x286, dst.0, a, b, Vsrc::Inline(128));
    }
    pub fn v_readlane_b32(&mut self, sdst: Sgpr, vsrc: Vgpr, lane: Ssrc) {
        let s1 = lane.encode_vop3() as u32;
        self.emit2(
            0xD289_0000 | (sdst.0 as u32),
            (256 + vsrc.0 as u32) | (s1 << 9),
        );
    }
    pub fn v_writelane_b32(&mut self, vdst: Vgpr, ssrc: Ssrc, lane: Ssrc) {
        let s0 = ssrc.encode_vop3() as u32;
        let s1 = lane.encode_vop3() as u32;
        self.emit2(0xD28A_0000 | (vdst.0 as u32), s0 | (s1 << 9));
    }
    pub fn v_mbcnt_lo_u32_b32(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc) {
        self.vop3(0x28C, dst.0, a, b, Vsrc::Inline(128));
    }
    pub fn v_mbcnt_hi_u32_b32(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc) {
        self.vop3(0x28D, dst.0, a, b, Vsrc::Inline(128));
    }
    pub fn v_pack_b32_f16(&mut self, dst: Vgpr, lo: Vsrc, hi: Vsrc) {
        self.vop3(0x2A0, dst.0, lo, hi, Vsrc::Inline(128));
    }

    /// VOP3P DL-Op helper (`0xD380_0000`, `op_hi=0x4000` => `op_sel_hi = 0b011` per LLVM).
    #[inline]
    fn vop3p_dl(&mut self, op7: u8, vdst: Vgpr, a: Vsrc, b: Vsrc, c: Vsrc) {
        let s0 = a.encode_vop3() as u32;
        let s1 = b.encode_vop3() as u32;
        let s2 = c.encode_vop3() as u32;
        // Verified: v_dot2_f32_f16=0xD3A34000 1Cxxxxxx, v_dot4_i32_i8=0xD3A84000 1Cxxxxxx,
        // v_dot4_u32_u8=0xD3A94000 1Cxxxxxx (op_sel_hi = 0b111 => bits [29:27] = 0b011 in w1 -> 0x1C00_0000).
        self.emit2(
            0xD380_4000 | ((op7 as u32) << 16) | (vdst.0 as u32),
            0x1C00_0000 | s0 | (s1 << 9) | (s2 << 18),
        );
    }

    /// Hardware DL-Op: `dst = dot(f16x2(a), f16x2(b)) + c` (Vega 20 MI50/MI60/Radeon VII!).
    pub fn v_dot2_f32_f16(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc, c: Vsrc) {
        self.vop3p_dl(0x23, dst, a, b, c);
    }
    /// Hardware DL-Op: `dst = dot4_i8(a, b) + c` (exact signed INT8x4 dot product!).
    pub fn v_dot4_i32_i8(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc, c: Vsrc) {
        self.vop3p_dl(0x28, dst, a, b, c);
    }
    /// Hardware DL-Op: `dst = dot4_u8(a, b) + c` (exact unsigned UINT8x4 dot product!).
    pub fn v_dot4_u32_u8(&mut self, dst: Vgpr, a: Vsrc, b: Vsrc, c: Vsrc) {
        self.vop3p_dl(0x29, dst, a, b, c);
    }

    // -----------------------------------------------------------------------
    // GLOBAL (`0xDC00_8000`) — verified against LLVM `llvm-objdump`
    // -----------------------------------------------------------------------
    #[inline]
    fn global_load(&mut self, op: u8, vdst: Vgpr, vaddr: Vgpr, saddr: u8, offset: i16, glc: bool) {
        assert!(offset >= -4096 && offset <= 4095, "gfx906 global offset {offset} out of 13-bit signed range");
        let off13 = (offset as u16 & 0x1FFF) as u32;
        let w0 = 0xDC00_8000
            | ((op as u32) << 18)
            | (if glc { 1 << 16 } else { 0 })
            | off13;
        let w1 = (vaddr.0 as u32) | ((saddr as u32) << 16) | ((vdst.0 as u32) << 24);
        self.emit2(w0, w1);
    }

    #[inline]
    fn global_store(&mut self, op: u8, vaddr: Vgpr, vdata: Vgpr, saddr: u8, offset: i16, glc: bool) {
        assert!(offset >= -4096 && offset <= 4095, "gfx906 global offset {offset} out of 13-bit signed range");
        let off13 = (offset as u16 & 0x1FFF) as u32;
        let w0 = 0xDC00_8000
            | ((op as u32) << 18)
            | (if glc { 1 << 16 } else { 0 })
            | off13;
        let w1 = (vaddr.0 as u32) | ((vdata.0 as u32) << 8) | ((saddr as u32) << 16);
        self.emit2(w0, w1);
    }

    pub fn global_load_ubyte(&mut self, dst: Vgpr, vaddr: Vgpr, saddr: u8, off: i16) {
        self.global_load(0x10, dst, vaddr, saddr, off, false);
    }
    pub fn global_load_sbyte(&mut self, dst: Vgpr, vaddr: Vgpr, saddr: u8, off: i16) {
        self.global_load(0x11, dst, vaddr, saddr, off, false);
    }
    pub fn global_load_ushort(&mut self, dst: Vgpr, vaddr: Vgpr, saddr: u8, off: i16) {
        self.global_load(0x12, dst, vaddr, saddr, off, false);
    }
    pub fn global_load_sshort(&mut self, dst: Vgpr, vaddr: Vgpr, saddr: u8, off: i16) {
        self.global_load(0x13, dst, vaddr, saddr, off, false);
    }
    pub fn global_load_dword(&mut self, dst: Vgpr, vaddr: Vgpr, saddr: u8, off: i16) {
        self.global_load(0x14, dst, vaddr, saddr, off, false);
    }
    pub fn global_load_dword_glc(&mut self, dst: Vgpr, vaddr: Vgpr, saddr: u8, off: i16) {
        self.global_load(0x14, dst, vaddr, saddr, off, true);
    }
    pub fn global_load_dwordx2(&mut self, dst: Vgpr, vaddr: Vgpr, saddr: u8, off: i16) {
        self.global_load(0x15, dst, vaddr, saddr, off, false);
    }
    pub fn global_load_dwordx4(&mut self, dst: Vgpr, vaddr: Vgpr, saddr: u8, off: i16) {
        self.global_load(0x17, dst, vaddr, saddr, off, false);
    }
    pub fn global_store_byte(&mut self, vaddr: Vgpr, vdata: Vgpr, saddr: u8, off: i16) {
        self.global_store(0x18, vaddr, vdata, saddr, off, false);
    }
    pub fn global_store_short(&mut self, vaddr: Vgpr, vdata: Vgpr, saddr: u8, off: i16) {
        self.global_store(0x1A, vaddr, vdata, saddr, off, false);
    }
    pub fn global_store_dword(&mut self, vaddr: Vgpr, vdata: Vgpr, saddr: u8, off: i16) {
        self.global_store(0x1C, vaddr, vdata, saddr, off, false);
    }
    pub fn global_store_dword_glc(&mut self, vaddr: Vgpr, vdata: Vgpr, saddr: u8, off: i16) {
        self.global_store(0x1C, vaddr, vdata, saddr, off, true);
    }
    pub fn global_store_dwordx2(&mut self, vaddr: Vgpr, vdata: Vgpr, saddr: u8, off: i16) {
        self.global_store(0x1D, vaddr, vdata, saddr, off, false);
    }
    pub fn global_store_dwordx4(&mut self, vaddr: Vgpr, vdata: Vgpr, saddr: u8, off: i16) {
        self.global_store(0x1F, vaddr, vdata, saddr, off, false);
    }
    pub fn global_atomic_add_u32_glc(&mut self, vdst: Vgpr, vaddr: Vgpr, vdata: Vgpr, saddr: u8, off: i16) {
        assert!(offset_ok_13(off), "gfx906 atomic offset {off} out of range");
        let off13 = (off as u16 & 0x1FFF) as u32;
        self.emit2(
            0xDD09_8000 | off13,
            (vaddr.0 as u32) | ((vdata.0 as u32) << 8) | ((saddr as u32) << 16) | ((vdst.0 as u32) << 24),
        );
    }

    // -----------------------------------------------------------------------
    // DS (`0xD800_0000`) — verified against LLVM `llvm-objdump`
    // -----------------------------------------------------------------------
    pub fn ds_write_b32(&mut self, addr: Vgpr, data: Vgpr, off: u16) {
        self.emit2(0xD81A_0000 | off as u32, (addr.0 as u32) | ((data.0 as u32) << 8));
    }
    pub fn ds_write_b64(&mut self, addr: Vgpr, data: Vgpr, off: u16) {
        self.emit2(0xD89A_0000 | off as u32, (addr.0 as u32) | ((data.0 as u32) << 8));
    }
    pub fn ds_write_b128(&mut self, addr: Vgpr, data: Vgpr, off: u16) {
        self.emit2(0xD9BE_0000 | off as u32, (addr.0 as u32) | ((data.0 as u32) << 8));
    }
    pub fn ds_read_b32(&mut self, dst: Vgpr, addr: Vgpr, off: u16) {
        self.emit2(0xD86C_0000 | off as u32, (addr.0 as u32) | ((dst.0 as u32) << 24));
    }
    pub fn ds_read_b64(&mut self, dst: Vgpr, addr: Vgpr, off: u16) {
        self.emit2(0xD8EC_0000 | off as u32, (addr.0 as u32) | ((dst.0 as u32) << 24));
    }
    pub fn ds_read_b128(&mut self, dst: Vgpr, addr: Vgpr, off: u16) {
        self.emit2(0xD9FE_0000 | off as u32, (addr.0 as u32) | ((dst.0 as u32) << 24));
    }
    pub fn ds_swizzle_b32(&mut self, dst: Vgpr, src: Vgpr, offset: u16) {
        self.emit2(0xD87A_0000 | offset as u32, (src.0 as u32) | ((dst.0 as u32) << 24));
    }
    pub fn ds_bpermute_b32(&mut self, dst: Vgpr, addr: Vgpr, data: Vgpr) {
        self.emit2(0xD87E_0000, (addr.0 as u32) | ((data.0 as u32) << 8) | ((dst.0 as u32) << 24));
    }
}

#[inline]
const fn offset_ok_13(off: i16) -> bool {
    off >= -4096 && off <= 4095
}
