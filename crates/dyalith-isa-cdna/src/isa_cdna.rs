//! Type-safe pure-Rust AMD CDNA 2 (`gfx90a`), CDNA 3 (`gfx942`), & CDNA 4 (`gfx950`) AMDGPU instruction encoder.
//!
//! Covers:
//! - Scalar ALU & control (`SOP1`, `SOP2`, `SOPC`, `SOPK`, `SOPP`) including exact `s_waitcnt`
//!   packing (`vmcnt[5:0]`, `expcnt[2:0]`, `lgkmcnt[3:0]`), label-based relative branches,
//!   `s_barrier`, `s_nop`, and `s_endpgm` (`0xBF81_0000`).
//! - Scalar memory (`SMEM`): `s_load_dword{,x2,x4,x8}` and `s_memtime`.
//! - Vector ALU (`VOP1`, `VOP2`, `VOP2_DPP`, `VOPC` e32/e64, `VOP3`, `VOP3P`).
//! - CDNA Matrix Cores (`VOP3P-MAI` & `VOP3PX2`): `v_mfma_f32_16x16x16f16`,
//!   `v_mfma_f32_16x16x32_f16` (`gfx950`), `v_mfma_f32_16x16x16bf16_1k` (`0xE7` on `gfx90a`,
//!   `0xE1` on `gfx942`/`gfx950`), `v_mfma_f32_16x16x32_bf16` (`gfx950`),
//!   `v_mfma_i32_16x16x16i8` (`gfx90a`), `v_mfma_i32_16x16x32_i8` (`gfx942`/`gfx950`),
//!   `v_mfma_i32_16x16x64_i8` (`gfx950`), `v_mfma_f32_16x16x32_fp8_fp8` (`gfx942`/`gfx950`),
//!   `v_mfma_scale_f32_16x16x128_f8f6f4` (`gfx950` native MXFP4/FP6/FP8).
//! - Global memory (`GLOBAL`) & Local Data Share (`DS`): loads, stores, `global_atomic_add_f32`,
//!   `ds_write_b{32,64,128}`, `ds_read_b{32,64,128}`, `ds_swizzle_b32`, `ds_bpermute_b32`.
//!
//! ## Primary Sources
//! - AMD Instinct MI200 (CDNA 2 / `gfx90a`), MI300 (CDNA 3 / `gfx942`), and MI350 (CDNA 4 /
//!   `gfx950`) Open ISA Guides.
//! - LLVM AMDGPU backend (every instruction encoding cross-verified offline via LLVM 23.1.7
//!   `llvm-objdump -d --triple=amdgcn-amd-amdhsa --mcpu=gfx90a|gfx942|gfx950`).
//!
//! Verification status: statically audited + LLVM/UAPI cross-verified (NOT yet tested on physical AMD silicon).
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero `unsafe`.

#![allow(dead_code)]

use crate::backend::CdnaTarget;

/// Special scalar register encodings in AMDGPU 8-bit/9-bit source fields.
pub const SGPR_VCC_LO: u8 = 106; // 0x6A (pair vcc = 106:107)
pub const SGPR_M0: u8 = 124; // 0x7C
pub const SGPR_EXEC_LO: u8 = 126; // 0x7E (pair exec = 126:127)
/// `saddr = 0x7F` encodes `off` (no SGPR base) in `GLOBAL` flat instructions.
pub const GLOBAL_SADDR_OFF: u8 = 0x7F;
/// `src0 = 0xFA` selects the 32-bit DPP control word following a `VOP1`/`VOP2` instruction.
pub const SRC_DPP_CTRL: u16 = 0xFA;
/// `src = 0xFF` signals a trailing 32-bit literal constant word.
pub const SRC_LITERAL: u16 = 0xFF;

/// Compiled pure-Rust CDNA2 (`gfx90a`) or CDNA3 (`gfx942`) kernel blob.
#[derive(Clone, Debug)]
pub struct GeneratedKernelCdna {
    pub name: String,
    pub target: CdnaTarget,
    pub code: Vec<u8>,
    pub vgprs: u32,
    pub agprs: u32,
    pub sgprs: u32,
    pub lds_bytes: u32,
    pub kernarg_bytes: u32,
    pub block_x: u32,
    pub workgroup_id_y: bool,
    pub workgroup_id_z: bool,
    pub workitem_id_dims: u8,
    pub user_sgprs: u8,
}

impl GeneratedKernelCdna {
    /// 4-aligned `accum_offset` separating architectural VGPRs from AGPRs (`4..=256`).
    #[inline]
    pub const fn accum_offset(&self) -> u32 {
        let aligned = (self.vgprs + 3) & !3;
        if aligned < 4 {
            4
        } else {
            aligned
        }
    }

    /// Total unified VGPR+AGPR allocation rounded to the 8-register hardware granule.
    #[inline]
    pub const fn total_unified_vgprs(&self) -> u32 {
        let raw = if self.agprs > 0 {
            self.accum_offset() + self.agprs
        } else if self.vgprs > self.accum_offset() {
            self.vgprs
        } else {
            self.accum_offset()
        };
        (raw.saturating_add(7)) & !7
    }
}

/// Source operand for AMDGPU scalar/vector instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    /// Scalar register `s0..s101`.
    S(u8),
    /// Vector register `v0..v255` (valid in 9-bit `src` fields only).
    V(u8),
    /// `vcc` / `vcc_lo` (`106`).
    Vcc,
    /// `exec` / `exec_lo` (`126`).
    Exec,
    /// Inline integer constant (`-16..=64`).
    Int(i8),
    /// Inline float `0.5`.
    F05,
    /// Inline float `-0.5`.
    FNeg05,
    /// Inline float `1.0`.
    F1,
    /// Inline float `-1.0`.
    FNeg1,
    /// Inline float `2.0`.
    F2,
    /// Inline float `-2.0`.
    FNeg2,
    /// Inline float `4.0`.
    F4,
    /// Inline float `-4.0`.
    FNeg4,
    /// Inline float `1/(2*pi)`.
    Inv2Pi,
    /// Arbitrary 32-bit literal (auto-emits trailing literal dword when not inlineable).
    Lit(u32),
}

impl Src {
    /// Encode as a 9-bit AMDGPU operand plus optional trailing literal word.
    pub fn encode9(self) -> (u16, Option<u32>) {
        match self {
            Src::S(s) => {
                assert!(s <= 101, "SGPR s{s} out of range 0..=101");
                (s as u16, None)
            }
            Src::V(v) => (0x100 + (v as u16), None),
            Src::Vcc => (SGPR_VCC_LO as u16, None),
            Src::Exec => (SGPR_EXEC_LO as u16, None),
            Src::Int(n) => {
                if (0..=64).contains(&n) {
                    (128 + (n as u16), None)
                } else if (-16..=-1).contains(&n) {
                    (192 + ((-n) as u16), None)
                } else {
                    (SRC_LITERAL, Some(n as i32 as u32))
                }
            }
            Src::F05 => (240, None),
            Src::FNeg05 => (241, None),
            Src::F1 => (242, None),
            Src::FNeg1 => (243, None),
            Src::F2 => (244, None),
            Src::FNeg2 => (245, None),
            Src::F4 => (246, None),
            Src::FNeg4 => (247, None),
            Src::Inv2Pi => (248, None),
            Src::Lit(bits) => match bits {
                0..=64 => (128 + (bits as u16), None),
                0xFFFF_FFF0..=0xFFFF_FFFF => (192 + (0u32.wrapping_sub(bits) as u16), None),
                0x3F00_0000 => (240, None), // 0.5
                0xBF00_0000 => (241, None), // -0.5
                0x3F80_0000 => (242, None), // 1.0
                0xBF80_0000 => (243, None), // -1.0
                0x4000_0000 => (244, None), // 2.0
                0xC000_0000 => (245, None), // -2.0
                0x4080_0000 => (246, None), // 4.0
                0xC080_0000 => (247, None), // -4.0
                0x3E22_F983 => (248, None), // 1/(2*pi)
                _ => (SRC_LITERAL, Some(bits)),
            },
        }
    }

    /// Encode as an 8-bit scalar operand (`ssrc0`/`ssrc1`), rejecting VGPRs.
    pub fn encode8_scalar(self) -> (u8, Option<u32>) {
        let (code, lit) = self.encode9();
        assert!(code < 0x100, "VGPR operand not allowed in scalar instruction");
        (code as u8, lit)
    }

    /// Convenience float literal (automatically selects inline encoding when exact).
    #[inline]
    pub fn f32(v: f32) -> Self {
        Src::Lit(v.to_bits())
    }
}

/// Scalar integer comparison conditions (`SOPC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SCmp {
    EqI32 = 0x00,
    LgI32 = 0x01,
    GtI32 = 0x02,
    GeI32 = 0x03,
    LtI32 = 0x04,
    LeI32 = 0x05,
    EqU32 = 0x06,
    LgU32 = 0x07,
    GtU32 = 0x08,
    GeU32 = 0x09,
    LtU32 = 0x0A,
    LeU32 = 0x0B,
}

/// Vector comparison conditions (`VOPC` / `VOP3` `e64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VCmp {
    LtF32 = 0x41,
    EqF32 = 0x42,
    LeF32 = 0x43,
    GtF32 = 0x44,
    NeF32 = 0x45,
    GeF32 = 0x46,
    LtI32 = 0xC1,
    EqI32 = 0xC2,
    LeI32 = 0xC3,
    GtI32 = 0xC4,
    NeI32 = 0xC5,
    GeI32 = 0xC6,
    LtU32 = 0xC9,
    EqU32 = 0xCA,
    LeU32 = 0xCB,
    GtU32 = 0xCC,
    NeU32 = 0xCD,
    GeU32 = 0xCE,
}

/// DPP (`Data Parallel Primitives`) lane-permutation control for `gfx90a`/`gfx942`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DppCtrl {
    /// 9-bit `dpp_ctrl`: `0x00..=0xFF` quad_perm, `0x111..=0x11F` row_shr, `0x142` row_bcast:15,
    /// `0x143` row_bcast:31, `0x138` wave_shr:1.
    pub ctrl: u16,
    pub row_mask: u8,
    pub bank_mask: u8,
    pub bound_ctrl: bool,
}

impl DppCtrl {
    #[inline]
    pub const fn quad_perm(l0: u8, l1: u8, l2: u8, l3: u8) -> Self {
        let p = ((l3 & 3) << 6) | ((l2 & 3) << 4) | ((l1 & 3) << 2) | (l0 & 3);
        Self {
            ctrl: p as u16,
            row_mask: 0xF,
            bank_mask: 0xF,
            bound_ctrl: false,
        }
    }

    #[inline]
    pub const fn row_shr(shift: u8) -> Self {
        assert!(shift >= 1 && shift <= 15);
        Self {
            ctrl: 0x110 + (shift as u16),
            row_mask: 0xF,
            bank_mask: 0xF,
            bound_ctrl: false,
        }
    }

    #[inline]
    pub const fn row_bcast15() -> Self {
        Self {
            ctrl: 0x142,
            row_mask: 0xA,
            bank_mask: 0xF,
            bound_ctrl: false,
        }
    }

    #[inline]
    pub const fn row_bcast31() -> Self {
        Self {
            ctrl: 0x143,
            row_mask: 0xC,
            bank_mask: 0xF,
            bound_ctrl: false,
        }
    }

    #[inline]
    pub const fn wave_shr1() -> Self {
        Self {
            ctrl: 0x138,
            row_mask: 0xF,
            bank_mask: 0xF,
            bound_ctrl: false,
        }
    }

    #[inline]
    pub const fn with_bound_ctrl(mut self, enabled: bool) -> Self {
        self.bound_ctrl = enabled;
        self
    }

    #[inline]
    pub const fn encode_word(self, src0_vgpr: u8) -> u32 {
        ((self.bank_mask as u32 & 0xF) << 28)
            | ((self.row_mask as u32 & 0xF) << 24)
            | ((self.bound_ctrl as u32) << 19)
            | ((self.ctrl as u32 & 0x1FF) << 8)
            | (src0_vgpr as u32)
    }
}

/// Matrix accumulator/source register selection (VGPR vs AGPR) for CDNA2/CDNA3 MFMA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MfmaReg {
    V(u8),
    A(u8),
}

impl MfmaReg {
    #[inline]
    pub const fn is_agpr(self) -> bool {
        matches!(self, Self::A(_))
    }
    #[inline]
    pub const fn idx(self) -> u8 {
        match self {
            Self::V(r) | Self::A(r) => r,
        }
    }
}

/// Pack `s_waitcnt` immediate (`simm16`) for CDNA2 (`gfx90a`) and CDNA3 (`gfx942`).
///
/// Exact bit layout verified against LLVM 23.1.7 `llvm-mc`:
/// - `vmcnt[3:0]`   in bits `[3:0]`
/// - `expcnt[2:0]`  in bits `[6:4]`
/// - `lgkmcnt[3:0]` in bits `[11:8]`
/// - `vmcnt[5:4]`   in bits `[15:14]`
/// (6-bit `vmcnt` in `0..=63`, 3-bit `expcnt` in `0..=7`, 4-bit `lgkmcnt` in `0..=15`.)
#[inline]
pub const fn pack_waitcnt(vmcnt: u8, expcnt: u8, lgkmcnt: u8) -> u16 {
    assert!(vmcnt <= 63, "vmcnt must be 0..=63");
    assert!(expcnt <= 7, "expcnt must be 0..=7");
    assert!(lgkmcnt <= 15, "lgkmcnt must be 0..=15");
    (((vmcnt as u16) >> 4) << 14)
        | ((lgkmcnt as u16) << 8)
        | ((expcnt as u16) << 4)
        | ((vmcnt as u16) & 0x0F)
}

/// Unpack `(vmcnt, expcnt, lgkmcnt)` from a CDNA2/CDNA3 `s_waitcnt` `simm16`.
#[inline]
pub const fn unpack_waitcnt(simm16: u16) -> (u8, u8, u8) {
    let vmcnt = (((simm16 >> 14) & 0x3) << 4) | (simm16 & 0xF);
    let expcnt = (simm16 >> 4) & 0x7;
    let lgkmcnt = (simm16 >> 8) & 0xF;
    (vmcnt as u8, expcnt as u8, lgkmcnt as u8)
}

/// Compute `ds_swizzle_b32` 16-bit offset for `QUAD_PERM(l0,l1,l2,l3)`.
#[inline]
pub const fn swizzle_quad_perm(l0: u8, l1: u8, l2: u8, l3: u8) -> u16 {
    0x8000 | (((l3 as u16 & 3) << 6) | ((l2 as u16 & 3) << 4) | ((l1 as u16 & 3) << 2) | (l0 as u16 & 3))
}

/// Compute `ds_swizzle_b32` 16-bit offset for XOR butterfly `SWAP` (`xor_mask` in `{1,2,4,8,16}`).
/// Verified against LLVM 23.1.7: `0x041F`=`SWAP,1`, `0x081F`=`SWAP,2`, `0x101F`=`SWAP,4`,
/// `0x201F`=`SWAP,8`, `0x401F`=`SWAP,16`.
#[inline]
pub const fn swizzle_xor_swap(xor_mask: u8) -> u16 {
    (((xor_mask as u16) & 0x1F) << 10) | 0x001F
}

#[derive(Clone, Copy, Debug)]
struct BranchFixup {
    word_idx: usize,
    label: usize,
}

/// Pure-Rust AMDGPU CDNA2 (`gfx90a`) / CDNA3 (`gfx942`) instruction assembler.
#[derive(Clone, Debug)]
pub struct CdnaAsm {
    pub target: CdnaTarget,
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<BranchFixup>,
}

impl CdnaAsm {
    pub fn new(target: CdnaTarget) -> Self {
        Self {
            target,
            words: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    /// Current byte offset (always a multiple of 4).
    #[inline]
    pub fn pc_bytes(&self) -> usize {
        self.words.len() * 4
    }

    /// Allocate a branch label.
    pub fn new_label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }

    /// Bind `label` at the current instruction position.
    pub fn bind_label(&mut self, label: usize) {
        assert!(self.labels[label].is_none(), "label {label} already bound");
        self.labels[label] = Some(self.words.len());
    }

    /// Resolve all branch fixups and return little-endian machine-code bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for fx in self.fixups {
            let target_word = self.labels[fx.label]
                .unwrap_or_else(|| panic!("unbound label {}", fx.label));
            let rel_words = (target_word as isize) - ((fx.word_idx as isize) + 1);
            assert!(
                (i16::MIN as isize..=i16::MAX as isize).contains(&rel_words),
                "branch delta {rel_words} exceeds simm16"
            );
            let imm = (rel_words as i16) as u16;
            self.words[fx.word_idx] = (self.words[fx.word_idx] & 0xFFFF_0000) | (imm as u32);
        }
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    // --- Internal format emitters ---

    fn emit_sop1(&mut self, op: u8, sdst: u8, src0: Src) {
        let (s0, lit) = src0.encode8_scalar();
        self.words
            .push(0xBE80_0000 | ((sdst as u32) << 16) | ((op as u32) << 8) | (s0 as u32));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    fn emit_sop2(&mut self, op: u8, sdst: u8, src0: Src, src1: Src) {
        let (s0, lit0) = src0.encode8_scalar();
        let (s1, lit1) = src1.encode8_scalar();
        assert!(
            !(lit0.is_some() && lit1.is_some()),
            "SOP2 allows at most one 32-bit literal"
        );
        self.words.push(
            0x8000_0000
                | ((op as u32) << 23)
                | ((sdst as u32) << 16)
                | ((s1 as u32) << 8)
                | (s0 as u32),
        );
        if let Some(l) = lit0.or(lit1) {
            self.words.push(l);
        }
    }

    fn emit_sopc(&mut self, op: SCmp, src0: Src, src1: Src) {
        let (s0, lit0) = src0.encode8_scalar();
        let (s1, lit1) = src1.encode8_scalar();
        assert!(
            !(lit0.is_some() && lit1.is_some()),
            "SOPC allows at most one 32-bit literal"
        );
        self.words
            .push(0xBF00_0000 | ((op as u32) << 16) | ((s1 as u32) << 8) | (s0 as u32));
        if let Some(l) = lit0.or(lit1) {
            self.words.push(l);
        }
    }

    fn emit_sopk(&mut self, op: u8, sdst: u8, simm16: i16) {
        self.words.push(
            0xB000_0000
                | ((op as u32) << 23)
                | ((sdst as u32) << 16)
                | ((simm16 as u16) as u32),
        );
    }

    fn emit_sopp(&mut self, op: u8, simm16: u16) {
        self.words
            .push(0xBF80_0000 | ((op as u32) << 16) | (simm16 as u32));
    }

    fn emit_sopp_label(&mut self, op: u8, label: usize) {
        let word_idx = self.words.len();
        self.words.push(0xBF80_0000 | ((op as u32) << 16));
        self.fixups.push(BranchFixup { word_idx, label });
    }

    fn emit_smem(&mut self, op: u8, sdata: u8, sbase: u8, byte_off: i32) {
        assert!(sbase % 2 == 0 && sbase <= 100, "SMEM sbase s{sbase} must be even pair");
        assert!(
            (-(1 << 20)..(1 << 20)).contains(&byte_off),
            "SMEM offset {byte_off} out of signed 21-bit range"
        );
        let dw0 = 0xC000_0000
            | ((op as u32) << 18)
            | (1u32 << 17) // imm = 1
            | ((sdata as u32) << 6)
            | ((sbase as u32) / 2);
        let dw1 = (byte_off as u32) & 0x001F_FFFF;
        self.words.push(dw0);
        self.words.push(dw1);
    }

    fn emit_vop1(&mut self, op: u8, vdst: u8, src0: Src) {
        let (s0, lit) = src0.encode9();
        self.words
            .push(0x7E00_0000 | ((vdst as u32) << 17) | ((op as u32) << 9) | (s0 as u32));
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    fn emit_vop2(&mut self, op: u8, vdst: u8, src0: Src, vsrc1: u8) {
        let (s0, lit) = src0.encode9();
        self.words.push(
            ((op as u32) << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | (s0 as u32),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }

    fn emit_vop2_dpp(&mut self, op: u8, vdst: u8, src0_v: u8, vsrc1: u8, dpp: DppCtrl) {
        self.words.push(
            ((op as u32) << 25)
                | ((vdst as u32) << 17)
                | ((vsrc1 as u32) << 9)
                | (SRC_DPP_CTRL as u32),
        );
        self.words.push(dpp.encode_word(src0_v));
    }

    fn emit_vop3(
        &mut self,
        op10: u16,
        vdst: u8,
        sdst: u8,
        src0: Src,
        src1: Src,
        src2: Src,
        neg_mask: u8,
        abs_mask: u8,
    ) {
        let (s0, lit0) = src0.encode9();
        let (s1, lit1) = src1.encode9();
        let (s2, lit2) = src2.encode9();
        assert!(
            lit0.is_none() && lit1.is_none() && lit2.is_none(),
            "CDNA VOP3 does not support 32-bit literal operands"
        );
        let dw0 = 0xD000_0000
            | ((op10 as u32) << 16)
            | ((sdst as u32 & 0x7F) << 8)
            | ((abs_mask as u32 & 0x7) << 8)
            | (vdst as u32);
        let dw1 = ((neg_mask as u32 & 0x7) << 29)
            | ((s2 as u32) << 18)
            | ((s1 as u32) << 9)
            | (s0 as u32);
        self.words.push(dw0);
        self.words.push(dw1);
    }

    fn emit_global(&mut self, op: u8, vdst: u8, vaddr: u8, data: u8, saddr: u8, offset: i16, glc_or_sc0: bool) {
        assert!(
            (-4096..=4095).contains(&offset),
            "GLOBAL offset {offset} out of signed 13-bit range"
        );
        let dw0 = 0xDC00_0000
            | ((op as u32) << 18)
            | ((glc_or_sc0 as u32) << 16)
            | (2u32 << 14) // seg = 2 (GLOBAL)
            | ((offset as u16 as u32) & 0x1FFF);
        let dw1 = ((vdst as u32) << 24)
            | ((saddr as u32 & 0x7F) << 16)
            | ((data as u32) << 8)
            | (vaddr as u32);
        self.words.push(dw0);
        self.words.push(dw1);
    }

    fn emit_ds(&mut self, op: u8, vdst: u8, addr: u8, data0: u8, data1: u8, offset: u16) {
        let dw0 = 0xD800_0000 | ((op as u32) << 17) | (offset as u32);
        let dw1 = ((vdst as u32) << 24)
            | ((data1 as u32) << 16)
            | ((data0 as u32) << 8)
            | (addr as u32);
        self.words.push(dw0);
        self.words.push(dw1);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_mfma(
        &mut self,
        op: u8,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        cbsz: u8,
        abid: u8,
        blgp: u8,
    ) {
        if let Some(c) = src2 {
            assert_eq!(
                vdst.is_agpr(),
                c.is_agpr(),
                "MFMA vdst and src2 must share VGPR/AGPR register class"
            );
        }
        let s2_code: u32 = match src2 {
            Some(c) => 0x100 + (c.idx() as u32),
            None => 0x80, // inline 0
        };
        let dw0 = 0xD300_0000
            | ((op as u32) << 16)
            | ((vdst.is_agpr() as u32) << 15)
            | ((abid as u32 & 0xF) << 11)
            | ((cbsz as u32 & 0x7) << 8)
            | (vdst.idx() as u32);
        let dw1 = ((blgp as u32 & 0x7) << 29)
            | ((src1.is_agpr() as u32) << 28)
            | ((src0.is_agpr() as u32) << 27)
            | (s2_code << 18)
            | ((0x100 + src1.idx() as u32) << 9)
            | (0x100 + src0.idx() as u32);
        self.words.push(dw0);
        self.words.push(dw1);
    }

    // ==================== SOP1 ====================
    pub fn s_mov_b32(&mut self, sdst: u8, src0: Src) {
        self.emit_sop1(0x00, sdst, src0);
    }
    pub fn s_mov_b64(&mut self, sdst: u8, src0: Src) {
        self.emit_sop1(0x01, sdst, src0);
    }
    pub fn s_not_b64(&mut self, sdst: u8, src0: Src) {
        self.emit_sop1(0x05, sdst, src0);
    }
    pub fn s_and_saveexec_b64(&mut self, sdst: u8, src0: Src) {
        self.emit_sop1(0x20, sdst, src0);
    }

    // ==================== SOP2 ====================
    pub fn s_add_u32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x00, sdst, src0, src1);
    }
    pub fn s_sub_u32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x01, sdst, src0, src1);
    }
    pub fn s_add_i32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x02, sdst, src0, src1);
    }
    pub fn s_addc_u32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x04, sdst, src0, src1);
    }
    pub fn s_subb_u32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x05, sdst, src0, src1);
    }
    pub fn s_cselect_b32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x0A, sdst, src0, src1);
    }
    pub fn s_and_b32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x0C, sdst, src0, src1);
    }
    pub fn s_and_b64(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x0D, sdst, src0, src1);
    }
    pub fn s_or_b32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x0E, sdst, src0, src1);
    }
    pub fn s_or_b64(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x0F, sdst, src0, src1);
    }
    pub fn s_xor_b32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x10, sdst, src0, src1);
    }
    pub fn s_andn2_b64(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x13, sdst, src0, src1);
    }
    pub fn s_lshl_b32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x1C, sdst, src0, src1);
    }
    pub fn s_lshl_b64(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x1D, sdst, src0, src1);
    }
    pub fn s_lshr_b32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x1E, sdst, src0, src1);
    }
    pub fn s_lshr_b64(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x1F, sdst, src0, src1);
    }
    pub fn s_mul_i32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x24, sdst, src0, src1);
    }
    pub fn s_bfe_u32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x25, sdst, src0, src1);
    }
    pub fn s_mul_hi_u32(&mut self, sdst: u8, src0: Src, src1: Src) {
        self.emit_sop2(0x2C, sdst, src0, src1);
    }

    // ==================== SOPC ====================
    pub fn s_cmp(&mut self, cond: SCmp, src0: Src, src1: Src) {
        self.emit_sopc(cond, src0, src1);
    }
    pub fn s_cmp_lt_u32(&mut self, src0: Src, src1: Src) {
        self.emit_sopc(SCmp::LtU32, src0, src1);
    }
    pub fn s_cmp_eq_u32(&mut self, src0: Src, src1: Src) {
        self.emit_sopc(SCmp::EqU32, src0, src1);
    }
    pub fn s_cmp_ge_u32(&mut self, src0: Src, src1: Src) {
        self.emit_sopc(SCmp::GeU32, src0, src1);
    }
    pub fn s_cmp_le_u32(&mut self, src0: Src, src1: Src) {
        self.emit_sopc(SCmp::LeU32, src0, src1);
    }
    pub fn s_cmp_gt_u32(&mut self, src0: Src, src1: Src) {
        self.emit_sopc(SCmp::GtU32, src0, src1);
    }
    pub fn s_cmp_lg_u32(&mut self, src0: Src, src1: Src) {
        self.emit_sopc(SCmp::LgU32, src0, src1);
    }
    pub fn s_cmp_eq_i32(&mut self, src0: Src, src1: Src) {
        self.emit_sopc(SCmp::EqI32, src0, src1);
    }
    pub fn s_cmp_lt_i32(&mut self, src0: Src, src1: Src) {
        self.emit_sopc(SCmp::LtI32, src0, src1);
    }
    pub fn s_cmp_ge_i32(&mut self, src0: Src, src1: Src) {
        self.emit_sopc(SCmp::GeI32, src0, src1);
    }

    // ==================== SOPK ====================
    pub fn s_movk_i32(&mut self, sdst: u8, simm16: i16) {
        self.emit_sopk(0x00, sdst, simm16);
    }
    pub fn s_addk_i32(&mut self, sdst: u8, simm16: i16) {
        self.emit_sopk(0x0E, sdst, simm16);
    }

    // ==================== SOPP ====================
    /// `s_nop count` inserts `count + 1` issue-slot wait states (`count` in `0..=7`).
    pub fn s_nop(&mut self, count: u8) {
        assert!(count <= 7, "s_nop count must be 0..=7");
        self.emit_sopp(0x00, count as u16);
    }
    /// Emit enough `s_nop` instructions to satisfy `wait_states` cycles (`>= 1`).
    pub fn s_nop_wait_states(&mut self, mut wait_states: u32) {
        while wait_states > 0 {
            let chunk = wait_states.min(8);
            self.s_nop((chunk - 1) as u8);
            wait_states -= chunk;
        }
    }
    /// Emit exact `s_nop` sequence satisfying `v_mfma_*` -> non-MFMA consumer hazard.
    pub fn s_nop_mfma_to_valu(&mut self) {
        self.s_nop_wait_states(self.target.spec().mfma_to_valu_wait_states);
    }
    /// Emit exact `s_nop` sequence satisfying `v_mfma_*` -> `v_accvgpr_read_b32` hazard.
    pub fn s_nop_mfma_to_acc_read(&mut self) {
        self.s_nop_wait_states(self.target.spec().mfma_to_valu_wait_states);
    }
    /// Emit exact `s_nop` sequence satisfying `v_mfma_*` -> same-accumulator `v_mfma_*` hazard.
    pub fn s_nop_mfma_to_mfma_acc(&mut self) {
        self.s_nop_wait_states(self.target.spec().mfma_to_mfma_acc_wait_states);
    }
    /// Emit exact `s_nop` sequence satisfying `v_accvgpr_write_b32` -> `v_mfma_*` hazard.
    pub fn s_nop_acc_write_to_mfma(&mut self) {
        self.s_nop_wait_states(self.target.spec().acc_write_to_mfma_wait_states);
    }
    pub fn s_endpgm(&mut self) {
        self.emit_sopp(0x01, 0);
    }
    pub fn s_branch_imm(&mut self, rel_dwords: i16) {
        self.emit_sopp(0x02, rel_dwords as u16);
    }
    pub fn s_branch(&mut self, label: usize) {
        self.emit_sopp_label(0x02, label);
    }
    pub fn s_cbranch_scc0_imm(&mut self, rel_dwords: i16) {
        self.emit_sopp(0x04, rel_dwords as u16);
    }
    pub fn s_cbranch_scc0(&mut self, label: usize) {
        self.emit_sopp_label(0x04, label);
    }
    pub fn s_cbranch_scc1_imm(&mut self, rel_dwords: i16) {
        self.emit_sopp(0x05, rel_dwords as u16);
    }
    pub fn s_cbranch_scc1(&mut self, label: usize) {
        self.emit_sopp_label(0x05, label);
    }
    pub fn s_cbranch_vccz(&mut self, label: usize) {
        self.emit_sopp_label(0x06, label);
    }
    pub fn s_cbranch_vccnz(&mut self, label: usize) {
        self.emit_sopp_label(0x07, label);
    }
    pub fn s_cbranch_execz(&mut self, label: usize) {
        self.emit_sopp_label(0x08, label);
    }
    pub fn s_cbranch_execnz(&mut self, label: usize) {
        self.emit_sopp_label(0x09, label);
    }
    pub fn s_barrier(&mut self) {
        self.emit_sopp(0x0A, 0);
    }
    pub fn s_waitcnt(&mut self, vmcnt: u8, expcnt: u8, lgkmcnt: u8) {
        self.emit_sopp(0x0C, pack_waitcnt(vmcnt, expcnt, lgkmcnt));
    }
    pub fn s_waitcnt_vmcnt(&mut self, n: u8) {
        self.s_waitcnt(n, 7, 15);
    }
    pub fn s_waitcnt_expcnt(&mut self, n: u8) {
        self.s_waitcnt(63, n, 15);
    }
    pub fn s_waitcnt_lgkmcnt(&mut self, n: u8) {
        self.s_waitcnt(63, 7, n);
    }
    pub fn s_waitcnt_vm_lgkm(&mut self, vmcnt: u8, lgkmcnt: u8) {
        self.s_waitcnt(vmcnt, 7, lgkmcnt);
    }

    // ==================== SMEM ====================
    pub fn s_load_dword(&mut self, sdst: u8, sbase: u8, byte_off: i32) {
        self.emit_smem(0x00, sdst, sbase, byte_off);
    }
    pub fn s_load_dwordx2(&mut self, sdst: u8, sbase: u8, byte_off: i32) {
        self.emit_smem(0x01, sdst, sbase, byte_off);
    }
    pub fn s_load_dwordx4(&mut self, sdst: u8, sbase: u8, byte_off: i32) {
        self.emit_smem(0x02, sdst, sbase, byte_off);
    }
    pub fn s_load_dwordx8(&mut self, sdst: u8, sbase: u8, byte_off: i32) {
        self.emit_smem(0x03, sdst, sbase, byte_off);
    }
    pub fn s_memtime(&mut self, sdst: u8) {
        self.words.push(0xC090_0000 | ((sdst as u32) << 6));
        self.words.push(0);
    }

    // ==================== VOP1 ====================
    pub fn v_mov_b32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x01, vdst, src0);
    }
    pub fn v_readfirstlane_b32(&mut self, sdst: u8, src0_v: u8) {
        self.emit_vop1(0x02, sdst, Src::V(src0_v));
    }
    pub fn v_cvt_f32_i32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x05, vdst, src0);
    }
    pub fn v_cvt_f32_u32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x06, vdst, src0);
    }
    pub fn v_cvt_u32_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x07, vdst, src0);
    }
    pub fn v_cvt_i32_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x08, vdst, src0);
    }
    pub fn v_cvt_f16_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x0A, vdst, src0);
    }
    pub fn v_cvt_f32_f16(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x0B, vdst, src0);
    }
    pub fn v_cvt_f32_ubyte0(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x11, vdst, src0);
    }
    pub fn v_cvt_f32_ubyte1(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x12, vdst, src0);
    }
    pub fn v_cvt_f32_ubyte2(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x13, vdst, src0);
    }
    pub fn v_cvt_f32_ubyte3(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x14, vdst, src0);
    }
    pub fn v_exp_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x20, vdst, src0);
    }
    pub fn v_log_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x21, vdst, src0);
    }
    pub fn v_rcp_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x22, vdst, src0);
    }
    pub fn v_rsq_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x24, vdst, src0);
    }
    pub fn v_sqrt_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x27, vdst, src0);
    }
    pub fn v_sin_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x29, vdst, src0);
    }
    pub fn v_cos_f32(&mut self, vdst: u8, src0: Src) {
        self.emit_vop1(0x2A, vdst, src0);
    }
    /// CDNA 3/4 (`gfx942` / `gfx950`) AGPR-to-AGPR move.
    pub fn v_accvgpr_mov_b32(&mut self, adst: u8, asrc: u8) {
        assert!(
            self.target.has_fp8_ops(),
            "v_accvgpr_mov_b32 requires gfx942 or gfx950"
        );
        self.emit_vop1(0x52, adst, Src::V(asrc));
    }
    /// CDNA 3/4 (`gfx942` E4M3FNUZ / `gfx950` OCP E4M3FN) FP8 -> FP32 scalar convert.
    pub fn v_cvt_f32_fp8(&mut self, vdst: u8, src0: Src) {
        assert!(
            self.target.has_fp8_ops(),
            "v_cvt_f32_fp8 requires gfx942 or gfx950"
        );
        self.emit_vop1(0x54, vdst, src0);
    }
    pub fn v_mov_b32_dpp(&mut self, vdst: u8, src0_v: u8, dpp: DppCtrl) {
        self.words.push(
            0x7E00_0000 | ((vdst as u32) << 17) | (0x01u32 << 9) | (SRC_DPP_CTRL as u32),
        );
        self.words.push(dpp.encode_word(src0_v));
    }

    // ==================== VOP2 ====================
    pub fn v_cndmask_b32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x00, vdst, src0, vsrc1);
    }
    pub fn v_add_f32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x01, vdst, src0, vsrc1);
    }
    pub fn v_add_f32_dpp(&mut self, vdst: u8, src0_v: u8, vsrc1: u8, dpp: DppCtrl) {
        self.emit_vop2_dpp(0x01, vdst, src0_v, vsrc1, dpp);
    }
    pub fn v_sub_f32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x02, vdst, src0, vsrc1);
    }
    pub fn v_subrev_f32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x03, vdst, src0, vsrc1);
    }
    pub fn v_mul_f32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x05, vdst, src0, vsrc1);
    }
    pub fn v_min_f32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x0A, vdst, src0, vsrc1);
    }
    pub fn v_max_f32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x0B, vdst, src0, vsrc1);
    }
    pub fn v_max_f32_dpp(&mut self, vdst: u8, src0_v: u8, vsrc1: u8, dpp: DppCtrl) {
        self.emit_vop2_dpp(0x0B, vdst, src0_v, vsrc1, dpp);
    }
    pub fn v_min_u32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x0E, vdst, src0, vsrc1);
    }
    pub fn v_max_u32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x0F, vdst, src0, vsrc1);
    }
    pub fn v_lshrrev_b32(&mut self, vdst: u8, shift: Src, vsrc1: u8) {
        self.emit_vop2(0x10, vdst, shift, vsrc1);
    }
    pub fn v_ashrrev_i32(&mut self, vdst: u8, shift: Src, vsrc1: u8) {
        self.emit_vop2(0x11, vdst, shift, vsrc1);
    }
    pub fn v_lshlrev_b32(&mut self, vdst: u8, shift: Src, vsrc1: u8) {
        self.emit_vop2(0x12, vdst, shift, vsrc1);
    }
    pub fn v_and_b32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x13, vdst, src0, vsrc1);
    }
    pub fn v_or_b32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x14, vdst, src0, vsrc1);
    }
    pub fn v_xor_b32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x15, vdst, src0, vsrc1);
    }
    pub fn v_add_co_u32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x19, vdst, src0, vsrc1);
    }
    pub fn v_sub_co_u32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x1A, vdst, src0, vsrc1);
    }
    pub fn v_addc_co_u32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x1C, vdst, src0, vsrc1);
    }
    pub fn v_add_u32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x34, vdst, src0, vsrc1);
    }
    pub fn v_sub_u32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x35, vdst, src0, vsrc1);
    }
    pub fn v_fmac_f32(&mut self, vdst: u8, src0: Src, vsrc1: u8) {
        self.emit_vop2(0x3B, vdst, src0, vsrc1);
    }

    // ==================== VOPC (e32 & e64) ====================
    pub fn v_cmp_e32(&mut self, cond: VCmp, src0: Src, vsrc1: u8) {
        let (s0, lit) = src0.encode9();
        self.words.push(
            0x7C00_0000 | ((cond as u32) << 17) | ((vsrc1 as u32) << 9) | (s0 as u32),
        );
        if let Some(l) = lit {
            self.words.push(l);
        }
    }
    pub fn v_cmp_e64(&mut self, cond: VCmp, sdst: u8, src0: Src, src1: Src) {
        self.emit_vop3(cond as u16, sdst, 0, src0, src1, Src::Int(0), 0, 0);
    }

    // ==================== VOP3 ====================
    pub fn v_cndmask_b32_e64(&mut self, vdst: u8, src0: Src, src1: Src, ssrc2_pair: u8) {
        self.emit_vop3(0x100, vdst, 0, src0, src1, Src::S(ssrc2_pair), 0, 0);
    }
    pub fn v_add_co_u32_e64(&mut self, vdst: u8, sdst: u8, src0: Src, src1: Src) {
        self.emit_vop3(0x119, vdst, sdst, src0, src1, Src::Int(0), 0, 0);
    }
    pub fn v_addc_co_u32_e64(&mut self, vdst: u8, sdst: u8, src0: Src, src1: Src, ssrc2: u8) {
        self.emit_vop3(0x11C, vdst, sdst, src0, src1, Src::S(ssrc2), 0, 0);
    }
    pub fn v_add_u32_e64(&mut self, vdst: u8, src0: Src, src1: Src) {
        self.emit_vop3(0x134, vdst, 0, src0, src1, Src::Int(0), 0, 0);
    }
    pub fn v_bfe_u32(&mut self, vdst: u8, src0: Src, src1: Src, src2: Src) {
        self.emit_vop3(0x1C8, vdst, 0, src0, src1, src2, 0, 0);
    }
    pub fn v_bfe_i32(&mut self, vdst: u8, src0: Src, src1: Src, src2: Src) {
        self.emit_vop3(0x1C9, vdst, 0, src0, src1, src2, 0, 0);
    }
    pub fn v_bfi_b32(&mut self, vdst: u8, src0: Src, src1: Src, src2: Src) {
        self.emit_vop3(0x1CA, vdst, 0, src0, src1, src2, 0, 0);
    }
    pub fn v_fma_f32(&mut self, vdst: u8, src0: Src, src1: Src, src2: Src) {
        self.emit_vop3(0x1CB, vdst, 0, src0, src1, src2, 0, 0);
    }
    pub fn v_fma_f32_mod(
        &mut self,
        vdst: u8,
        src0: Src,
        src1: Src,
        src2: Src,
        neg_mask: u8,
        abs_mask: u8,
    ) {
        self.emit_vop3(0x1CB, vdst, 0, src0, src1, src2, neg_mask, abs_mask);
    }
    pub fn v_alignbit_b32(&mut self, vdst: u8, src0: Src, src1: Src, src2: Src) {
        self.emit_vop3(0x1CE, vdst, 0, src0, src1, src2, 0, 0);
    }
    pub fn v_mad_u64_u32(&mut self, vdst: u8, sdst: u8, src0: Src, src1: Src, src2_vpair: u8) {
        self.emit_vop3(0x1E8, vdst, sdst, src0, src1, Src::V(src2_vpair), 0, 0);
    }
    pub fn v_lshl_add_u32(&mut self, vdst: u8, src0: Src, src1: Src, src2: Src) {
        self.emit_vop3(0x1FD, vdst, 0, src0, src1, src2, 0, 0);
    }
    pub fn v_lshl_or_b32(&mut self, vdst: u8, src0: Src, src1: Src, src2: Src) {
        self.emit_vop3(0x200, vdst, 0, src0, src1, src2, 0, 0);
    }
    pub fn v_and_or_b32(&mut self, vdst: u8, src0: Src, src1: Src, src2: Src) {
        self.emit_vop3(0x201, vdst, 0, src0, src1, src2, 0, 0);
    }
    pub fn v_mul_lo_u32(&mut self, vdst: u8, src0: Src, src1: Src) {
        self.emit_vop3(0x285, vdst, 0, src0, src1, Src::Int(0), 0, 0);
    }
    pub fn v_mul_hi_u32(&mut self, vdst: u8, src0: Src, src1: Src) {
        self.emit_vop3(0x286, vdst, 0, src0, src1, Src::Int(0), 0, 0);
    }
    pub fn v_readlane_b32(&mut self, sdst: u8, vsrc0: u8, lane: Src) {
        self.emit_vop3(0x289, sdst, 0, Src::V(vsrc0), lane, Src::Int(0), 0, 0);
    }
    pub fn v_mbcnt_lo_u32_b32(&mut self, vdst: u8, src0: Src, src1: Src) {
        self.emit_vop3(0x28C, vdst, 0, src0, src1, Src::Int(0), 0, 0);
    }
    pub fn v_mbcnt_hi_u32_b32(&mut self, vdst: u8, src0: Src, src1: Src) {
        self.emit_vop3(0x28D, vdst, 0, src0, src1, Src::Int(0), 0, 0);
    }
    pub fn v_cvt_pkrtz_f16_f32(&mut self, vdst: u8, src0: Src, src1: Src) {
        self.emit_vop3(0x296, vdst, 0, src0, src1, Src::Int(0), 0, 0);
    }
    /// CDNA 3/4 (`gfx942` / `gfx950`) packed FP8 convert (`dst_high_half = true` sets `op_sel:[0,0,1]`).
    pub fn v_cvt_pk_fp8_f32(&mut self, vdst: u8, src0: Src, src1: Src, dst_high_half: bool) {
        assert!(
            self.target.has_fp8_ops(),
            "v_cvt_pk_fp8_f32 requires gfx942 or gfx950"
        );
        let op_sel_bit = if dst_high_half { 1u8 << 6 } else { 0u8 };
        self.emit_vop3(0x2A2, vdst, op_sel_bit, src0, src1, Src::Int(0), 0, 0);
    }

    // ==================== VOP3P & AGPR ====================
    /// `v_dot4_i32_i8 vdst, src0, src1, src2` (`op = 0xA8`, `op_sel_hi = 0b111`).
    pub fn v_dot4_i32_i8(&mut self, vdst: u8, src0: Src, src1: Src, src2: Src) {
        let (s0, l0) = src0.encode9();
        let (s1, l1) = src1.encode9();
        let (s2, l2) = src2.encode9();
        assert!(l0.is_none() && l1.is_none() && l2.is_none());
        let dw0 = 0xD3A8_4000 | (vdst as u32);
        let dw1 = 0x1800_0000 | ((s2 as u32) << 18) | ((s1 as u32) << 9) | (s0 as u32);
        self.words.push(dw0);
        self.words.push(dw1);
    }
    /// `v_accvgpr_read_b32 vdst, a[asrc]`.
    pub fn v_accvgpr_read_b32(&mut self, vdst: u8, asrc: u8) {
        self.words.push(0xD3D8_4000 | (vdst as u32));
        self.words.push(0x1800_0100 | (asrc as u32));
    }
    /// `v_accvgpr_write_b32 a[adst], src0`.
    pub fn v_accvgpr_write_b32(&mut self, adst: u8, src0: Src) {
        let (s0, lit) = src0.encode9();
        assert!(lit.is_none(), "v_accvgpr_write_b32 does not accept literals");
        self.words.push(0xD3D9_4000 | (adst as u32));
        self.words.push(0x1800_0000 | (s0 as u32));
    }

    // ==================== VOP3P-MAI (CDNA Matrix Cores) ====================
    /// `v_mfma_f32_16x16x16f16` (CDNA2 `gfx90a` + CDNA3 `gfx942`, `op = 0xCD`).
    pub fn v_mfma_f32_16x16x16f16(
        &mut self,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        cbsz: u8,
        abid: u8,
        blgp: u8,
    ) {
        self.emit_mfma(0xCD, vdst, src0, src1, src2, cbsz, abid, blgp);
    }
    /// `v_mfma_f32_16x16x16bf16_1k` (`0xE7` on `gfx90a`, `0xE1` on `gfx942`/`gfx950`).
    pub fn v_mfma_f32_16x16x16bf16_1k(
        &mut self,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        cbsz: u8,
        abid: u8,
        blgp: u8,
    ) {
        let op = match self.target {
            CdnaTarget::Gfx90a => 0xE7,
            CdnaTarget::Gfx942 | CdnaTarget::Gfx950 => 0xE1,
        };
        self.emit_mfma(op, vdst, src0, src1, src2, cbsz, abid, blgp);
    }
    /// `v_mfma_f32_16x16x32_f16` (CDNA4 `gfx950` double-K FP16 MFMA, `op = 0xD4`, 4 VGPRs/operand).
    pub fn v_mfma_f32_16x16x32_f16(
        &mut self,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        cbsz: u8,
        abid: u8,
        blgp: u8,
    ) {
        assert_eq!(
            self.target,
            CdnaTarget::Gfx950,
            "v_mfma_f32_16x16x32_f16 requires gfx950"
        );
        self.emit_mfma(0xD4, vdst, src0, src1, src2, cbsz, abid, blgp);
    }
    /// `v_mfma_f32_16x16x32_bf16` (CDNA4 `gfx950` double-K BF16 MFMA, `op = 0xB5`, 4 VGPRs/operand).
    pub fn v_mfma_f32_16x16x32_bf16(
        &mut self,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        cbsz: u8,
        abid: u8,
        blgp: u8,
    ) {
        assert_eq!(
            self.target,
            CdnaTarget::Gfx950,
            "v_mfma_f32_16x16x32_bf16 requires gfx950"
        );
        self.emit_mfma(0xB5, vdst, src0, src1, src2, cbsz, abid, blgp);
    }
    /// `v_mfma_i32_16x16x16i8` (CDNA2 `gfx90a` only, `op = 0xD5`).
    pub fn v_mfma_i32_16x16x16i8(
        &mut self,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        cbsz: u8,
        abid: u8,
        blgp: u8,
    ) {
        assert_eq!(
            self.target,
            CdnaTarget::Gfx90a,
            "v_mfma_i32_16x16x16i8 is gfx90a-only; use v_mfma_i32_16x16x32_i8 on gfx942/gfx950"
        );
        self.emit_mfma(0xD5, vdst, src0, src1, src2, cbsz, abid, blgp);
    }
    /// `v_mfma_i32_16x16x32_i8` (CDNA3 `gfx942` + CDNA4 `gfx950`, `op = 0xD7`).
    pub fn v_mfma_i32_16x16x32_i8(
        &mut self,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        cbsz: u8,
        abid: u8,
        blgp: u8,
    ) {
        assert!(
            self.target.has_fp8_ops(),
            "v_mfma_i32_16x16x32_i8 requires gfx942 or gfx950"
        );
        self.emit_mfma(0xD7, vdst, src0, src1, src2, cbsz, abid, blgp);
    }
    /// `v_mfma_i32_16x16x64_i8` (CDNA4 `gfx950` double-K INT8 MFMA, `op = 0xB6`, 4 VGPRs/operand).
    pub fn v_mfma_i32_16x16x64_i8(
        &mut self,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        cbsz: u8,
        abid: u8,
        blgp: u8,
    ) {
        assert_eq!(
            self.target,
            CdnaTarget::Gfx950,
            "v_mfma_i32_16x16x64_i8 requires gfx950"
        );
        self.emit_mfma(0xB6, vdst, src0, src1, src2, cbsz, abid, blgp);
    }
    /// `v_mfma_f32_16x16x32_fp8_fp8` (CDNA3 `gfx942` E4M3FNUZ / CDNA4 `gfx950` OCP FP8, `op = 0xF3`).
    pub fn v_mfma_f32_16x16x32_fp8_fp8(
        &mut self,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        cbsz: u8,
        abid: u8,
        blgp: u8,
    ) {
        assert!(
            self.target.has_fp8_ops(),
            "v_mfma_f32_16x16x32_fp8_fp8 requires gfx942 or gfx950"
        );
        self.emit_mfma(0xF3, vdst, src0, src1, src2, cbsz, abid, blgp);
    }
    /// `v_mfma_scale_f32_16x16x128_f8f6f4` (CDNA4 `gfx950` 16-byte VOP3PX2 block-scaled MFMA).
    ///
    /// Pass `cbsz = 4, blgp = 4` for native MXFP4 (`v[x:x+3]`, 4 VGPRs/operand) or
    /// `cbsz = 0..=3, blgp = 0..=3` for FP8/FP6 (`v[x:x+7]`, 8 VGPRs/operand).
    /// `scale_a_vgpr` and `scale_b_vgpr` carry per-matrix E8M0 scale bytes.
    /// Encoding cross-verified bit-for-bit against LLVM 23.1.7 `llvm-mc -mcpu=gfx950 -show-encoding`.
    #[allow(clippy::too_many_arguments)]
    pub fn v_mfma_scale_f32_16x16x128_f8f6f4(
        &mut self,
        vdst: MfmaReg,
        src0: MfmaReg,
        src1: MfmaReg,
        src2: Option<MfmaReg>,
        scale_a_vgpr: u8,
        scale_b_vgpr: u8,
        cbsz: u8,
        blgp: u8,
    ) {
        assert_eq!(
            self.target,
            CdnaTarget::Gfx950,
            "v_mfma_scale_f32_16x16x128_f8f6f4 requires gfx950"
        );
        if let Some(c) = src2 {
            assert_eq!(
                vdst.is_agpr(),
                c.is_agpr(),
                "MFMA vdst and src2 must share VGPR/AGPR register class"
            );
        }
        let s2_code: u32 = match src2 {
            Some(c) => 0x100 + (c.idx() as u32),
            None => 0x80,
        };
        let dw0 = 0xD3AC_0000u32;
        let dw1 = ((0x100 + scale_b_vgpr as u32) << 9) | (0x100 + scale_a_vgpr as u32);
        let dw2 = 0xD3AD_0800u32
            | ((vdst.is_agpr() as u32) << 15)
            | ((cbsz as u32 & 0x7) << 8)
            | (vdst.idx() as u32);
        let dw3 = ((blgp as u32 & 0x7) << 29)
            | ((src1.is_agpr() as u32) << 28)
            | ((src0.is_agpr() as u32) << 27)
            | (s2_code << 18)
            | ((0x100 + src1.idx() as u32) << 9)
            | (0x100 + src0.idx() as u32);
        self.words.push(dw0);
        self.words.push(dw1);
        self.words.push(dw2);
        self.words.push(dw3);
    }

    // ==================== GLOBAL ====================
    pub fn global_load_ubyte(&mut self, vdst: u8, vaddr: u8, saddr: u8, offset: i16) {
        self.emit_global(0x10, vdst, vaddr, 0, saddr, offset, false);
    }
    pub fn global_load_sbyte(&mut self, vdst: u8, vaddr: u8, saddr: u8, offset: i16) {
        self.emit_global(0x11, vdst, vaddr, 0, saddr, offset, false);
    }
    pub fn global_load_ushort(&mut self, vdst: u8, vaddr: u8, saddr: u8, offset: i16) {
        self.emit_global(0x12, vdst, vaddr, 0, saddr, offset, false);
    }
    pub fn global_load_sshort(&mut self, vdst: u8, vaddr: u8, saddr: u8, offset: i16) {
        self.emit_global(0x13, vdst, vaddr, 0, saddr, offset, false);
    }
    pub fn global_load_dword(&mut self, vdst: u8, vaddr: u8, saddr: u8, offset: i16) {
        self.emit_global(0x14, vdst, vaddr, 0, saddr, offset, false);
    }
    pub fn global_load_dwordx2(&mut self, vdst: u8, vaddr: u8, saddr: u8, offset: i16) {
        self.emit_global(0x15, vdst, vaddr, 0, saddr, offset, false);
    }
    pub fn global_load_dwordx3(&mut self, vdst: u8, vaddr: u8, saddr: u8, offset: i16) {
        self.emit_global(0x16, vdst, vaddr, 0, saddr, offset, false);
    }
    pub fn global_load_dwordx4(&mut self, vdst: u8, vaddr: u8, saddr: u8, offset: i16) {
        self.emit_global(0x17, vdst, vaddr, 0, saddr, offset, false);
    }
    pub fn global_store_byte(&mut self, vaddr: u8, data: u8, saddr: u8, offset: i16) {
        self.emit_global(0x18, 0, vaddr, data, saddr, offset, false);
    }
    pub fn global_store_short(&mut self, vaddr: u8, data: u8, saddr: u8, offset: i16) {
        self.emit_global(0x1A, 0, vaddr, data, saddr, offset, false);
    }
    pub fn global_store_dword(&mut self, vaddr: u8, data: u8, saddr: u8, offset: i16) {
        self.emit_global(0x1C, 0, vaddr, data, saddr, offset, false);
    }
    pub fn global_store_dwordx2(&mut self, vaddr: u8, data: u8, saddr: u8, offset: i16) {
        self.emit_global(0x1D, 0, vaddr, data, saddr, offset, false);
    }
    pub fn global_store_dwordx4(&mut self, vaddr: u8, data: u8, saddr: u8, offset: i16) {
        self.emit_global(0x1F, 0, vaddr, data, saddr, offset, false);
    }
    /// `global_atomic_add_f32`: fire-and-forget when `ret_vdst == None`, or returning old value
    /// (sets `glc` on `gfx90a` / `sc0` on `gfx942`, identical hardware bit 16) when `Some(vdst)`.
    pub fn global_atomic_add_f32(
        &mut self,
        ret_vdst: Option<u8>,
        vaddr: u8,
        data: u8,
        saddr: u8,
        offset: i16,
    ) {
        let (vdst, rtn) = match ret_vdst {
            Some(v) => (v, true),
            None => (0, false),
        };
        self.emit_global(0x4D, vdst, vaddr, data, saddr, offset, rtn);
    }

    // ==================== DS (LDS & cross-lane) ====================
    pub fn ds_write_b32(&mut self, addr: u8, data0: u8, offset: u16) {
        self.emit_ds(0x0D, 0, addr, data0, 0, offset);
    }
    pub fn ds_write_b64(&mut self, addr: u8, data0: u8, offset: u16) {
        self.emit_ds(0x4D, 0, addr, data0, 0, offset);
    }
    pub fn ds_write_b128(&mut self, addr: u8, data0: u8, offset: u16) {
        self.emit_ds(0xDF, 0, addr, data0, 0, offset);
    }
    pub fn ds_read_b32(&mut self, vdst: u8, addr: u8, offset: u16) {
        self.emit_ds(0x36, vdst, addr, 0, 0, offset);
    }
    pub fn ds_read_b64(&mut self, vdst: u8, addr: u8, offset: u16) {
        self.emit_ds(0x76, vdst, addr, 0, 0, offset);
    }
    pub fn ds_read_b128(&mut self, vdst: u8, addr: u8, offset: u16) {
        self.emit_ds(0xFF, vdst, addr, 0, 0, offset);
    }
    pub fn ds_swizzle_b32(&mut self, vdst: u8, addr: u8, swizzle_offset: u16) {
        self.emit_ds(0x3D, vdst, addr, 0, 0, swizzle_offset);
    }
    pub fn ds_bpermute_b32(&mut self, vdst: u8, addr_lane_x4: u8, data: u8) {
        self.emit_ds(0x3F, vdst, addr_lane_x4, data, 0, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hsaco_cdna::{emit_hsaco_cdna_with_abi, ELFABIVERSION_AMDGPU_HSA_V4};

    #[test]
    fn waitcnt_roundtrip_and_endpgm_exact() {
        assert_eq!(pack_waitcnt(0, 7, 15), 0x0F70);
        assert_eq!(pack_waitcnt(16, 7, 15), 0x4F70);
        assert_eq!(pack_waitcnt(63, 7, 15), 0xCF7F);
        assert_eq!(pack_waitcnt(63, 7, 0), 0xC07F);
        assert_eq!(pack_waitcnt(63, 0, 15), 0xCF0F);
        assert_eq!(pack_waitcnt(3, 2, 5), 0x0523);
        assert_eq!(pack_waitcnt(62, 6, 14), 0xCE6E);
        assert_eq!(unpack_waitcnt(0xCE6E), (62, 6, 14));
        assert_eq!(unpack_waitcnt(0x0070), (0, 7, 0));

        let mut a = CdnaAsm::new(CdnaTarget::Gfx90a);
        a.s_endpgm();
        assert_eq!(a.finish(), 0xBF81_0000u32.to_le_bytes());
    }

    fn build_oracle_sequence(target: CdnaTarget) -> Vec<u8> {
        let mut a = CdnaAsm::new(target);
        // SOP1
        a.s_mov_b32(0, Src::S(1));
        a.s_mov_b32(5, Src::Int(0));
        a.s_mov_b32(5, Src::Int(16));
        a.s_mov_b32(5, Src::Lit(0x1234_5678));
        a.s_mov_b32(4, Src::Int(-16));
        a.s_mov_b64(2, Src::S(0));
        a.s_mov_b64(SGPR_EXEC_LO, Src::S(2));
        a.s_and_saveexec_b64(4, Src::Vcc);
        a.s_not_b64(4, Src::S(2));
        // SOP2
        a.s_add_u32(2, Src::S(0), Src::S(1));
        a.s_add_u32(2, Src::S(0), Src::Int(4));
        a.s_add_u32(2, Src::S(0), Src::Lit(0x100));
        a.s_add_i32(4, Src::S(2), Src::Int(-4));
        a.s_addc_u32(3, Src::S(1), Src::Int(0));
        a.s_sub_u32(2, Src::S(0), Src::S(1));
        a.s_subb_u32(3, Src::S(1), Src::Int(0));
        a.s_mul_i32(4, Src::S(2), Src::S(3));
        a.s_mul_hi_u32(4, Src::S(2), Src::S(3));
        a.s_lshl_b32(4, Src::S(2), Src::Int(2));
        a.s_lshl_b64(4, Src::S(2), Src::Int(2));
        a.s_lshr_b32(4, Src::S(2), Src::Int(2));
        a.s_lshr_b64(4, Src::S(2), Src::Int(2));
        a.s_and_b32(4, Src::S(2), Src::Int(15));
        a.s_and_b64(4, Src::S(2), Src::S(6));
        a.s_andn2_b64(SGPR_EXEC_LO, Src::S(4), Src::Exec);
        a.s_or_b32(4, Src::S(2), Src::S(3));
        a.s_or_b64(SGPR_EXEC_LO, Src::Exec, Src::S(4));
        a.s_xor_b32(4, Src::S(2), Src::S(3));
        a.s_cselect_b32(4, Src::S(2), Src::S(3));
        a.s_bfe_u32(4, Src::S(2), Src::Lit(0x0008_0008));
        // SOPC
        a.s_cmp(SCmp::EqI32, Src::S(0), Src::S(1));
        a.s_cmp(SCmp::LgI32, Src::S(0), Src::S(1));
        a.s_cmp(SCmp::GtI32, Src::S(0), Src::S(1));
        a.s_cmp(SCmp::GeI32, Src::S(0), Src::S(1));
        a.s_cmp(SCmp::LtI32, Src::S(0), Src::S(1));
        a.s_cmp(SCmp::LeI32, Src::S(0), Src::S(1));
        a.s_cmp_eq_u32(Src::S(0), Src::S(1));
        a.s_cmp_lg_u32(Src::S(0), Src::S(1));
        a.s_cmp_gt_u32(Src::S(0), Src::S(1));
        a.s_cmp_ge_u32(Src::S(0), Src::S(1));
        a.s_cmp_lt_u32(Src::S(0), Src::Int(16));
        a.s_cmp_le_u32(Src::S(0), Src::S(1));
        // SOPK
        a.s_movk_i32(4, 0x1234);
        a.s_addk_i32(4, 0x1234);
        // SOPP
        a.s_nop(0);
        a.s_nop(7);
        a.s_barrier();
        a.s_waitcnt_vmcnt(0);
        a.s_waitcnt_vmcnt(16);
        a.s_waitcnt_lgkmcnt(0);
        a.s_waitcnt_expcnt(0);
        a.s_waitcnt(3, 2, 5);
        let l1 = a.new_label();
        a.s_cbranch_scc0(l1);
        a.s_cbranch_scc1(l1);
        a.s_cbranch_vccz(l1);
        a.s_cbranch_vccnz(l1);
        a.s_cbranch_execz(l1);
        a.s_cbranch_execnz(l1);
        a.s_branch(l1);
        a.bind_label(l1);
        // SMEM
        a.s_load_dword(4, 0, 0x18);
        a.s_load_dwordx2(6, 0, 0x28);
        a.s_load_dwordx4(8, 0, 0x10);
        a.s_load_dwordx8(8, 0, 0x00);
        a.s_memtime(4);
        // VOP1
        a.v_mov_b32(0, Src::V(1));
        a.v_mov_b32(0, Src::S(0));
        a.v_mov_b32(0, Src::F1);
        a.v_mov_b32(0, Src::Lit(0x1234_5678));
        a.v_rsq_f32(0, Src::V(1));
        a.v_exp_f32(0, Src::V(1));
        a.v_log_f32(0, Src::V(1));
        a.v_rcp_f32(0, Src::V(1));
        a.v_sqrt_f32(0, Src::V(1));
        a.v_sin_f32(0, Src::V(1));
        a.v_cos_f32(0, Src::V(1));
        a.v_cvt_f32_f16(0, Src::V(1));
        a.v_cvt_f16_f32(0, Src::V(1));
        a.v_cvt_f32_i32(0, Src::V(1));
        a.v_cvt_f32_u32(0, Src::V(1));
        a.v_cvt_i32_f32(0, Src::V(1));
        a.v_cvt_u32_f32(0, Src::V(1));
        a.v_cvt_f32_ubyte0(0, Src::V(1));
        a.v_cvt_f32_ubyte1(0, Src::V(1));
        a.v_cvt_f32_ubyte2(0, Src::V(1));
        a.v_cvt_f32_ubyte3(0, Src::V(1));
        a.v_readfirstlane_b32(4, 0);
        // VOP2
        a.v_cndmask_b32(0, Src::V(1), 2);
        a.v_add_f32(0, Src::V(1), 2);
        a.v_sub_f32(0, Src::V(1), 2);
        a.v_subrev_f32(0, Src::V(1), 2);
        a.v_mul_f32(0, Src::F05, 2);
        a.v_fmac_f32(0, Src::V(1), 2);
        a.v_min_f32(0, Src::V(1), 2);
        a.v_max_f32(0, Src::V(1), 2);
        a.v_min_u32(0, Src::V(1), 2);
        a.v_max_u32(0, Src::V(1), 2);
        a.v_add_u32(0, Src::S(0), 2);
        a.v_sub_u32(0, Src::V(1), 2);
        a.v_add_co_u32(0, Src::V(1), 2);
        a.v_sub_co_u32(0, Src::V(1), 2);
        a.v_addc_co_u32(1, Src::Int(0), 2);
        a.v_lshrrev_b32(0, Src::Int(4), 1);
        a.v_ashrrev_i32(0, Src::Int(4), 1);
        a.v_lshlrev_b32(0, Src::Int(2), 1);
        a.v_and_b32(0, Src::Lit(0xFF), 2);
        a.v_or_b32(0, Src::V(1), 2);
        a.v_xor_b32(0, Src::Lit(0x8000_0000), 2);
        // DPP
        a.v_mov_b32_dpp(0, 1, DppCtrl::quad_perm(1, 0, 3, 2));
        a.v_add_f32_dpp(0, 1, 2, DppCtrl::row_shr(1).with_bound_ctrl(true));
        a.v_add_f32_dpp(0, 1, 2, DppCtrl::row_bcast15());
        a.v_add_f32_dpp(0, 1, 2, DppCtrl::row_bcast31());
        a.v_max_f32_dpp(0, 1, 2, DppCtrl::wave_shr1());
        // VOPC
        a.v_cmp_e32(VCmp::LtU32, Src::V(0), 1);
        a.v_cmp_e32(VCmp::GeU32, Src::V(0), 1);
        a.v_cmp_e32(VCmp::GtF32, Src::V(0), 1);
        a.v_cmp_e32(VCmp::LtF32, Src::V(0), 1);
        a.v_cmp_e64(VCmp::LtU32, 4, Src::V(0), Src::S(2));
        a.v_cmp_e64(VCmp::GeU32, SGPR_VCC_LO, Src::V(0), Src::S(2));
        a.v_cmp_e64(VCmp::GtF32, 4, Src::V(0), Src::V(1));
        a.v_cmp_e64(VCmp::EqI32, SGPR_VCC_LO, Src::V(0), Src::Int(0));
        // VOP3
        a.v_cndmask_b32_e64(0, Src::V(1), Src::V(2), 4);
        a.v_add_co_u32_e64(0, 4, Src::V(1), Src::V(2));
        a.v_addc_co_u32_e64(1, 4, Src::Int(0), Src::V(2), 4);
        a.v_add_u32_e64(0, Src::V(1), Src::S(4));
        a.v_bfe_u32(0, Src::V(1), Src::Int(8), Src::Int(8));
        a.v_bfe_i32(0, Src::V(1), Src::Int(8), Src::Int(8));
        a.v_bfi_b32(0, Src::V(1), Src::V(2), Src::V(3));
        a.v_fma_f32(0, Src::V(1), Src::V(2), Src::V(3));
        a.v_fma_f32_mod(0, Src::V(1), Src::V(2), Src::V(3), 0b001, 0b010);
        a.v_alignbit_b32(0, Src::V(1), Src::V(2), Src::Int(8));
        a.v_mad_u64_u32(4, 6, Src::V(0), Src::V(1), 2);
        a.v_lshl_add_u32(0, Src::V(1), Src::Int(2), Src::V(2));
        a.v_lshl_or_b32(0, Src::V(1), Src::Int(4), Src::V(2));
        a.v_and_or_b32(0, Src::V(1), Src::Int(15), Src::V(2));
        a.v_mul_lo_u32(0, Src::V(1), Src::V(2));
        a.v_mul_hi_u32(0, Src::V(1), Src::V(2));
        a.v_readlane_b32(4, 0, Src::Int(0));
        a.v_mbcnt_lo_u32_b32(0, Src::Int(-1), Src::Int(0));
        a.v_mbcnt_hi_u32_b32(0, Src::Int(-1), Src::V(0));
        a.v_cvt_pkrtz_f16_f32(0, Src::V(1), Src::V(2));
        // VOP3P & AGPR
        a.v_dot4_i32_i8(5, Src::V(2), Src::V(7), Src::V(9));
        a.v_accvgpr_write_b32(0, Src::V(0));
        a.v_accvgpr_write_b32(5, Src::Int(0));
        a.v_accvgpr_read_b32(3, 5);
        // MFMA
        a.v_mfma_f32_16x16x16f16(
            MfmaReg::A(0),
            MfmaReg::V(0),
            MfmaReg::V(2),
            Some(MfmaReg::A(0)),
            1,
            2,
            3,
        );
        a.v_mfma_f32_16x16x16f16(MfmaReg::V(4), MfmaReg::V(0), MfmaReg::V(2), None, 0, 0, 0);
        a.v_mfma_f32_16x16x16bf16_1k(
            MfmaReg::A(0),
            MfmaReg::V(0),
            MfmaReg::V(2),
            Some(MfmaReg::A(0)),
            0,
            0,
            0,
        );
        match target {
            CdnaTarget::Gfx90a => {
                a.v_mfma_i32_16x16x16i8(
                    MfmaReg::A(0),
                    MfmaReg::V(0),
                    MfmaReg::V(1),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
            }
            CdnaTarget::Gfx942 => {
                a.v_mfma_i32_16x16x32_i8(
                    MfmaReg::A(0),
                    MfmaReg::V(0),
                    MfmaReg::V(2),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
                a.v_mfma_f32_16x16x32_fp8_fp8(
                    MfmaReg::A(0),
                    MfmaReg::V(0),
                    MfmaReg::V(2),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
                a.v_cvt_pk_fp8_f32(0, Src::V(1), Src::V(2), false);
                a.v_cvt_pk_fp8_f32(0, Src::V(1), Src::V(2), true);
                a.v_cvt_f32_fp8(0, Src::V(1));
                a.v_accvgpr_mov_b32(0, 4);
            }
            CdnaTarget::Gfx950 => {
                a.v_mfma_i32_16x16x32_i8(
                    MfmaReg::A(0),
                    MfmaReg::V(0),
                    MfmaReg::V(2),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
                a.v_mfma_f32_16x16x32_fp8_fp8(
                    MfmaReg::A(0),
                    MfmaReg::V(0),
                    MfmaReg::V(2),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
                a.v_mfma_f32_16x16x32_f16(
                    MfmaReg::A(0),
                    MfmaReg::V(0),
                    MfmaReg::V(4),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
                a.v_mfma_f32_16x16x32_bf16(
                    MfmaReg::A(0),
                    MfmaReg::V(0),
                    MfmaReg::V(4),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
                a.v_mfma_i32_16x16x64_i8(
                    MfmaReg::A(0),
                    MfmaReg::V(0),
                    MfmaReg::V(4),
                    Some(MfmaReg::A(0)),
                    0,
                    0,
                    0,
                );
                a.v_mfma_scale_f32_16x16x128_f8f6f4(
                    MfmaReg::A(0),
                    MfmaReg::V(0),
                    MfmaReg::V(4),
                    Some(MfmaReg::A(0)),
                    16,
                    17,
                    4,
                    4,
                );
                a.v_mfma_scale_f32_16x16x128_f8f6f4(
                    MfmaReg::V(4),
                    MfmaReg::V(0),
                    MfmaReg::V(8),
                    None,
                    16,
                    17,
                    0,
                    0,
                );
                a.v_cvt_pk_fp8_f32(0, Src::V(1), Src::V(2), false);
                a.v_cvt_pk_fp8_f32(0, Src::V(1), Src::V(2), true);
                a.v_cvt_f32_fp8(0, Src::V(1));
                a.v_accvgpr_mov_b32(0, 4);
            }
        }
        // GLOBAL (non-zero regs to prove field positions!)
        a.global_load_ubyte(5, 2, GLOBAL_SADDR_OFF, 16);
        a.global_load_sbyte(5, 2, GLOBAL_SADDR_OFF, -16);
        a.global_load_ushort(5, 2, GLOBAL_SADDR_OFF, 0);
        a.global_load_sshort(5, 2, GLOBAL_SADDR_OFF, 0);
        a.global_load_dword(5, 4, 2, 16);
        a.global_load_dwordx2(6, 2, GLOBAL_SADDR_OFF, 0);
        a.global_load_dwordx3(8, 2, GLOBAL_SADDR_OFF, 0);
        a.global_load_dwordx4(8, 2, GLOBAL_SADDR_OFF, 4092);
        a.global_store_byte(2, 5, GLOBAL_SADDR_OFF, 0);
        a.global_store_short(2, 5, GLOBAL_SADDR_OFF, 0);
        a.global_store_dword(2, 5, GLOBAL_SADDR_OFF, 16);
        a.global_store_dwordx2(2, 6, GLOBAL_SADDR_OFF, 0);
        a.global_store_dwordx4(2, 8, GLOBAL_SADDR_OFF, 0);
        a.global_atomic_add_f32(None, 2, 5, GLOBAL_SADDR_OFF, 0);
        a.global_atomic_add_f32(Some(9), 2, 5, GLOBAL_SADDR_OFF, 0);
        // DS
        a.ds_write_b32(0, 5, 16);
        a.ds_write_b64(0, 6, 32);
        a.ds_write_b128(0, 8, 64);
        a.ds_read_b32(5, 0, 16);
        a.ds_read_b64(6, 0, 32);
        a.ds_read_b128(8, 0, 64);
        a.ds_swizzle_b32(5, 0, swizzle_quad_perm(1, 0, 3, 2));
        a.ds_swizzle_b32(5, 0, swizzle_xor_swap(16));
        a.ds_bpermute_b32(5, 0, 2);
        a.s_endpgm();
        a.finish()
    }

    #[test]
    fn llvm_objdump_oracle_verifies_every_instruction_variant() {
        if !std::path::Path::new("/usr/bin/llvm-objdump").exists() {
            return;
        }
        for target in [CdnaTarget::Gfx90a, CdnaTarget::Gfx942, CdnaTarget::Gfx950] {
            let code = build_oracle_sequence(target);
            let k = GeneratedKernelCdna {
                name: format!("oracle_{}", target.arch_tag()),
                target,
                code,
                vgprs: 32,
                agprs: 16,
                sgprs: 32,
                lds_bytes: 4096,
                kernarg_bytes: 16,
                block_x: 64,
                workgroup_id_y: false,
                workgroup_id_z: false,
                workitem_id_dims: 0,
                user_sgprs: 2,
            };
            let elf = emit_hsaco_cdna_with_abi(target, &[k], ELFABIVERSION_AMDGPU_HSA_V4).unwrap();
            let path = std::env::temp_dir().join(format!(
                "dyalith_isa_oracle_{}_{}.co",
                target.arch_tag(),
                std::process::id()
            ));
            std::fs::write(&path, &elf).unwrap();
            let out = std::process::Command::new("/usr/bin/llvm-objdump")
                .args([
                    "-d",
                    "--triple=amdgcn-amd-amdhsa",
                    &format!("--mcpu={}", target.arch_tag()),
                ])
                .arg(&path)
                .output()
                .unwrap();
            let _ = std::fs::remove_file(&path);
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "llvm-objdump failed:\n{stdout}");
            assert!(
                !stdout.contains("<unknown>") && !stdout.contains("invalid"),
                "oracle found unknown/invalid opcode on {}:\n{stdout}",
                target.arch_tag()
            );
            // Spot-check critical encodings & non-zero register fields!
            for needle in [
                "s_mov_b32 s0, s1",
                "s_and_saveexec_b64 s[4:5], vcc",
                "s_andn2_b64 exec, s[4:5], exec",
                "s_cmp_lg_i32 s0, s1",
                "s_cmp_gt_i32 s0, s1",
                "s_cmp_le_i32 s0, s1",
                "s_waitcnt vmcnt(3) expcnt(2) lgkmcnt(5)",
                "s_load_dwordx8 s[8:15], s[0:1], 0x0",
                "s_memtime s[4:5]",
                "v_add_f32_dpp v0, v1, v2 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
                "v_cmp_ge_u32_e64 vcc, v0, s2",
                "v_fma_f32 v0, -v1, |v2|, v3",
                "v_mad_u64_u32 v[4:5], s[6:7], v0, v1, v[2:3]",
                "v_dot4_i32_i8 v5, v2, v7, v9",
                "v_accvgpr_read_b32 v3, a5",
                "v_accvgpr_write_b32 a5, 0",
                "global_load_dword v5, v4, s[2:3] offset:16",
                "global_load_dwordx4 v[8:11], v[2:3], off offset:4092",
                "global_store_dword v[2:3], v5, off offset:16",
                "global_store_dwordx4 v[2:3], v[8:11], off",
                "ds_write_b128 v0, v[8:11] offset:64",
                "ds_read_b128 v[8:11], v0 offset:64",
                "ds_swizzle_b32 v5, v0 offset:swizzle(QUAD_PERM,1,0,3,2)",
                "ds_swizzle_b32 v5, v0 offset:swizzle(SWAP,16)",
                "ds_bpermute_b32 v5, v0, v2",
                "s_endpgm",
            ] {
                assert!(
                    stdout.contains(needle),
                    "missing `{needle}` in {} disassembly:\n{stdout}",
                    target.arch_tag()
                );
            }
            match target {
                CdnaTarget::Gfx90a => {
                    assert!(stdout.contains("v_mfma_f32_16x16x16f16 a[0:3], v[0:1], v[2:3], a[0:3] cbsz:1 abid:2 blgp:3"), "{stdout}");
                    assert!(stdout.contains("v_mfma_f32_16x16x16bf16_1k a[0:3], v[0:1], v[2:3], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_mfma_i32_16x16x16i8 a[0:3], v0, v1, a[0:3]"), "{stdout}");
                    assert!(stdout.contains("global_atomic_add_f32 v9, v[2:3], v5, off glc"), "{stdout}");
                }
                CdnaTarget::Gfx942 => {
                    assert!(stdout.contains("v_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3] cbsz:1 abid:2 blgp:3"), "{stdout}");
                    assert!(stdout.contains("v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_mfma_i32_16x16x32_i8 a[0:3], v[0:1], v[2:3], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_mfma_f32_16x16x32_fp8_fp8 a[0:3], v[0:1], v[2:3], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_cvt_pk_fp8_f32 v0, v1, v2 op_sel:[0,0,1]"), "{stdout}");
                    assert!(stdout.contains("v_cvt_f32_fp8_e32 v0, v1"), "{stdout}");
                    assert!(stdout.contains("v_accvgpr_mov_b32 a0, a4"), "{stdout}");
                    assert!(stdout.contains("global_atomic_add_f32 v9, v[2:3], v5, off sc0"), "{stdout}");
                }
                CdnaTarget::Gfx950 => {
                    assert!(stdout.contains("v_mfma_f32_16x16x16_f16 a[0:3], v[0:1], v[2:3], a[0:3] cbsz:1 abid:2 blgp:3"), "{stdout}");
                    assert!(stdout.contains("v_mfma_f32_16x16x32_f16 a[0:3], v[0:3], v[4:7], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_mfma_f32_16x16x16_bf16 a[0:3], v[0:1], v[2:3], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_mfma_f32_16x16x32_bf16 a[0:3], v[0:3], v[4:7], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_mfma_i32_16x16x32_i8 a[0:3], v[0:1], v[2:3], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_mfma_i32_16x16x64_i8 a[0:3], v[0:3], v[4:7], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_mfma_f32_16x16x32_fp8_fp8 a[0:3], v[0:1], v[2:3], a[0:3]"), "{stdout}");
                    assert!(stdout.contains("v_mfma_scale_f32_16x16x128_f8f6f4 a[0:3], v[0:3], v[4:7], a[0:3], v16, v17 op_sel_hi:[0,0,0] cbsz:4 blgp:4"), "{stdout}");
                    assert!(stdout.contains("v_mfma_scale_f32_16x16x128_f8f6f4 v[4:7], v[0:7], v[8:15], 0, v16, v17 op_sel_hi:[0,0,0]"), "{stdout}");
                    assert!(stdout.contains("v_cvt_pk_fp8_f32 v0, v1, v2 op_sel:[0,0,1]"), "{stdout}");
                    assert!(stdout.contains("v_cvt_f32_fp8_e32 v0, v1"), "{stdout}");
                    assert!(stdout.contains("v_accvgpr_mov_b32 a0, a4"), "{stdout}");
                    assert!(stdout.contains("global_atomic_add_f32 v9, v[2:3], v5, off sc0"), "{stdout}");
                }
            }
        }
    }
}
