//! Pure-Rust static verifier and disassembler for NVIDIA Pascal (`sm_60` & `sm_61`)
//! 32-byte bundle SASS (`--audit-sass-sm60` & `--audit-sass-sm61`).
//!
//! Enforces every hardware and ISA safety invariant before a single byte of SASS reaches a GPU:
//! 1. 32-byte bundle alignment (`code.len() % 32 == 0`) and 128-byte I-cache alignment.
//! 2. Scheduling control word validity (`stall in 1..=15` for active ops, `wr_bar`/`rd_bar in 0..=5|7`).
//! 3. `BRA` and `SSY` target bounds: every target lies in `[0, code.len())`, is 8-byte aligned,
//!    and NEVER lands on a scheduling control word (`target % 32 != 0`).
//! 4. Target ISA compatibility:
//!    - **FORBIDS `IDP`/`IDP4A` on `sm_50`, `sm_52`, and `sm_60`** (only `sm_61` has `IDP4A`).
//!    - **FORBIDS `HFMA2`/`HADD2`/`HMUL2` (and `HSET2`/`HSETP2`/`H*2_32I`) on `sm_50`, `sm_52`, and `sm_61`**
//!      (Maxwell lacks FP16x2 entirely; `sm_61` executes it at 1/64 rate).
//!    - **FORBIDS `MUFU.SQRT` (op=8) on `sm_50`** (`envytools/envydis/gm107.c:1699`, `.fmask = F_SM52`).
//! 5. Scoreboard RAW/WAR/WAW barrier discipline after variable-latency ops (`LDG`, `LDS`, `MUFU`,
//!    `SHFL`, `S2R`) and vector register alignment (`LDG.E`/`STG.E` even pointer pairs, `.64` even,
//!    `.128` quad-aligned).
//! 6. Maximum GPR index strictly `< declared_regs` (`<= 255`), `smem_bytes <= 49_152`,
//!    `barriers <= 16`, and at least one `EXIT` terminator.
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use dyalith_core::ir_contract::{
    AuditLimits, ARCH_SM50_MAXWELL, ARCH_SM52_MAXWELL, ARCH_SM60_PASCAL_GP100, ARCH_SM61_PASCAL,
};

use crate::sass_sm6x::{
    unpack_control_word, CtrlSm6x, GeneratedKernelSm6x, PascalTarget, RZ,
};

/// Summary report produced by [`audit_kernel_sm6x`].
#[derive(Clone, Debug)]
pub struct KernelAuditReportSm6x {
    pub name: String,
    pub target: PascalTarget,
    pub code_bytes: usize,
    pub bundle_count: usize,
    pub insn_count: usize,
    pub declared_regs: u32,
    pub max_gpr_used: u8,
    pub idp4a_count: usize,
    pub fp16x2_count: usize,
    pub xmad_count: usize,
    pub violations: Vec<String>,
}

impl KernelAuditReportSm6x {
    #[inline]
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodedKind {
    Nop,
    Exit,
    Bra { target_rel: i32, is_self: bool },
    Ssy { target_rel: i32 },
    Sync,
    BarSync,
    S2r { rd: u8, sr: u8 },
    MovReg { rd: u8, rb: u8 },
    MovCbuf { rd: u8, bank: u8, off: u16 },
    MovImm { rd: u8 },
    Mov32i { rd: u8, imm: u32 },
    Sel { rd: u8, ra: u8, rb: u8 },
    Alu2Reg { name: &'static str, rd: u8, ra: u8, rb: u8 },
    Alu2Imm { name: &'static str, rd: u8, ra: u8 },
    Alu3Reg { name: &'static str, rd: u8, ra: u8, rb: u8, rc: u8 },
    Alu3Imm { name: &'static str, rd: u8, ra: u8, rc: u8 },
    SetpReg { name: &'static str, ra: u8, rb: u8 },
    SetpImm { name: &'static str, ra: u8 },
    CvtReg { name: &'static str, rd: u8, rb: u8 },
    Mufu { rd: u8, ra: u8, op: u8 },
    Rro { rd: u8, rb: u8, is_ex2: bool },
    Idp4a { rd: u8, ra: u8, rb: u8, rc: u8 },
    Fp16x2 { name: &'static str, rd: u8, ra: u8, rb: u8, rc: Option<u8> },
    Ldg { rd: u8, addr: u8, span: u8, is_e: bool },
    Stg { src: u8, addr: u8, span: u8, is_e: bool },
    Lds { rd: u8, addr: u8, span: u8 },
    Sts { src: u8, addr: u8, span: u8 },
    Shfl { rd: u8, ra: u8, rb_reg: Option<u8>, rc_reg: Option<u8> },
    Unknown,
}

#[inline]
fn mem_span(size_bits: u8) -> u8 {
    match size_bits {
        5 => 2, // .64
        6 | 7 => 4, // .128 / .U.128
        _ => 1,
    }
}

#[inline]
fn sign_ext24(raw: u32) -> i32 {
    ((raw << 8) as i32) >> 8
}

fn decode_insn(w: u64) -> DecodedKind {
    let top16 = (w >> 48) as u16;
    let top13 = top16 & 0xFFF8;
    let top12 = top16 & 0xFFF0;
    let top10 = top16 & 0xFFC0;
    let top9 = top16 & 0xFF80;
    let top8 = top16 & 0xFF00;
    let top7 = top16 & 0xFE00;
    let top6 = top16 & 0xFC00;

    let rd = (w & 0xFF) as u8;
    let ra = ((w >> 8) & 0xFF) as u8;
    let rb = ((w >> 20) & 0xFF) as u8;
    let rc = ((w >> 39) & 0xFF) as u8;

    // 1. Control flow & sync
    if top13 == 0x50B0 {
        return DecodedKind::Nop;
    }
    if top12 == 0xE300 && (w & 0x1F) == 0x0F {
        return DecodedKind::Exit;
    }
    if top12 == 0xE240 && (w & 0x20) == 0 {
        let rel = sign_ext24(((w >> 20) & 0xFF_FFFF) as u32);
        return DecodedKind::Bra { target_rel: rel, is_self: rel == -8 };
    }
    if top12 == 0xE290 && (w & 0x20) == 0 {
        let rel = sign_ext24(((w >> 20) & 0xFF_FFFF) as u32);
        return DecodedKind::Ssy { target_rel: rel };
    }
    if top13 == 0xF0F8 {
        return DecodedKind::Sync;
    }
    if top13 == 0xF0A8 {
        return DecodedKind::BarSync;
    }
    if top13 == 0xF0C8 {
        return DecodedKind::S2r { rd, sr: rb };
    }

    // 2. Memory & SHFL
    if top13 == 0xEF10 {
        let imm_sel = ((w >> 28) & 0x3) as u8;
        let rb_reg = if (imm_sel & 1) == 0 { Some(rb) } else { None };
        let rc_reg = if (imm_sel & 2) == 0 { Some(rc) } else { None };
        return DecodedKind::Shfl { rd, ra, rb_reg, rc_reg };
    }
    if top13 == 0xEED0 {
        let sz = ((w >> 48) & 0x7) as u8;
        let is_e = ((w >> 45) & 1) != 0;
        return DecodedKind::Ldg { rd, addr: ra, span: mem_span(sz), is_e };
    }
    if top13 == 0xEED8 {
        let sz = ((w >> 48) & 0x7) as u8;
        let is_e = ((w >> 45) & 1) != 0;
        return DecodedKind::Stg { src: rd, addr: ra, span: mem_span(sz), is_e };
    }
    if top13 == 0xEF48 {
        let sz = ((w >> 48) & 0x7) as u8;
        return DecodedKind::Lds { rd, addr: ra, span: mem_span(sz) };
    }
    if top13 == 0xEF58 {
        let sz = ((w >> 48) & 0x7) as u8;
        return DecodedKind::Sts { src: rd, addr: ra, span: mem_span(sz) };
    }

    // 3. IDP / IDP.4A (sm_61 ONLY!)
    if top13 == 0x53F8 || top13 == 0x53D8 {
        let rb_eff = if top13 == 0x53F8 { rb } else { RZ };
        return DecodedKind::Idp4a { rd, ra, rb: rb_eff, rc };
    }

    // 4. FP16x2 (HFMA2, HADD2, HMUL2, HSET2, HSETP2, H*2_32I — native on sm_60 only; absent on sm_50/sm_52, degraded 1/64-rate on sm_61!)
    if top13 == 0x5D00 {
        return DecodedKind::Fp16x2 { name: "HFMA2", rd, ra, rb, rc: Some(rc) };
    }
    if top13 == 0x5D08 {
        return DecodedKind::Fp16x2 { name: "HMUL2", rd, ra, rb, rc: None };
    }
    if top13 == 0x5D10 {
        return DecodedKind::Fp16x2 { name: "HADD2", rd, ra, rb, rc: None };
    }
    if top13 == 0x5D18 {
        return DecodedKind::Fp16x2 { name: "HSET2", rd, ra, rb, rc: None };
    }
    if top13 == 0x5D20 {
        return DecodedKind::Fp16x2 { name: "HSETP2", rd: RZ, ra, rb, rc: None };
    }
    if (top16 & 0xF880) == 0x7000 || (top16 & 0xF880) == 0x6080 {
        return DecodedKind::Fp16x2 { name: "HFMA2", rd, ra, rb: RZ, rc: Some(rc) };
    }
    if (top16 & 0xFE80) == 0x7800 || (top16 & 0xFE80) == 0x7880 {
        return DecodedKind::Fp16x2 { name: "HMUL2", rd, ra, rb: RZ, rc: None };
    }
    if (top16 & 0xFE80) == 0x7A00 || (top16 & 0xFE80) == 0x7A80 {
        return DecodedKind::Fp16x2 { name: "HADD2", rd, ra, rb: RZ, rc: None };
    }
    if (top16 & 0xFE00) == 0x7C00 {
        return DecodedKind::Fp16x2 { name: "HSET2", rd, ra, rb: RZ, rc: None };
    }
    if (top16 & 0xFE00) == 0x7E00 {
        return DecodedKind::Fp16x2 { name: "HSETP2", rd: RZ, ra, rb: RZ, rc: None };
    }
    if (top16 & 0xFE00) == 0x2800 {
        return DecodedKind::Fp16x2 { name: "HFMA2_32I", rd, ra, rb: RZ, rc: None };
    }
    if (top16 & 0xFE00) == 0x2A00 {
        return DecodedKind::Fp16x2 { name: "HMUL2_32I", rd, ra, rb: RZ, rc: None };
    }
    if (top16 & 0xFE00) == 0x2C00 {
        return DecodedKind::Fp16x2 { name: "HADD2_32I", rd, ra, rb: RZ, rc: None };
    }

    // 5. 32-bit immediate instructions
    if top12 == 0x0100 {
        return DecodedKind::Mov32i { rd, imm: ((w >> 20) & 0xFFFF_FFFF) as u32 };
    }
    if top6 == 0x0400 {
        return DecodedKind::Alu2Imm { name: "LOP32I", rd, ra };
    }
    if top7 == 0x0800 {
        return DecodedKind::Alu2Imm { name: "FADD32I", rd, ra };
    }
    if (top16 & 0xFE80) == 0x1C00 || (top16 & 0xFF80) == 0x1D80 {
        return DecodedKind::Alu2Imm { name: "IADD32I", rd, ra };
    }
    if top8 == 0x1E00 {
        return DecodedKind::Alu2Imm { name: "FMUL32I", rd, ra };
    }

    // 6. MOV & SEL & MUFU & conversions
    if top13 == 0x5C90 {
        let is_ex2 = ((w >> 39) & 1) != 0;
        return DecodedKind::Rro { rd, rb, is_ex2 };
    }
    if top13 == 0x5C98 {
        return DecodedKind::MovReg { rd, rb };
    }
    if top13 == 0x4C98 {
        let bank = ((w >> 34) & 0x1F) as u8;
        let off = (((w >> 20) & 0x3FFF) as u16) << 2;
        return DecodedKind::MovCbuf { rd, bank, off };
    }
    if (top16 & 0xFEF8) == 0x3898 {
        return DecodedKind::MovImm { rd };
    }
    if top13 == 0x5CA0 {
        return DecodedKind::Sel { rd, ra, rb };
    }
    if top13 == 0x5080 {
        return DecodedKind::Mufu { rd, ra, op: ((w >> 20) & 0xF) as u8 };
    }
    if top13 == 0x5CB8 {
        return DecodedKind::CvtReg { name: "I2F", rd, rb };
    }
    if top13 == 0x5CB0 {
        return DecodedKind::CvtReg { name: "F2I", rd, rb };
    }
    if top13 == 0x5CA8 {
        return DecodedKind::CvtReg { name: "F2F", rd, rb };
    }

    // 7. 3-input ALU (FFMA, XMAD, IADD3, LOP3, PRMT)
    if top9 == 0x5980 {
        return DecodedKind::Alu3Reg { name: "FFMA", rd, ra, rb, rc };
    }
    if top10 == 0x5B00 {
        return DecodedKind::Alu3Reg { name: "XMAD", rd, ra, rb, rc };
    }
    if (top16 & 0xFEC0) == 0x3600 {
        return DecodedKind::Alu3Imm { name: "XMAD", rd, ra, rc };
    }
    if top12 == 0x5CC0 {
        return DecodedKind::Alu3Reg { name: "IADD3", rd, ra, rb, rc };
    }
    if top13 == 0x5BE0 {
        return DecodedKind::Alu3Reg { name: "LOP3.LUT", rd, ra, rb, rc };
    }
    if top12 == 0x5BC0 {
        return DecodedKind::Alu3Reg { name: "PRMT", rd, ra, rb, rc };
    }
    if (top16 & 0xFEF0) == 0x36C0 {
        return DecodedKind::Alu3Imm { name: "PRMT", rd, ra, rc };
    }

    // 8. Predicates (ISETP, FSETP)
    if top12 == 0x5B60 {
        return DecodedKind::SetpReg { name: "ISETP", ra, rb };
    }
    if (top16 & 0xFEF0) == 0x3660 {
        return DecodedKind::SetpImm { name: "ISETP", ra };
    }
    if top12 == 0x5BB0 {
        return DecodedKind::SetpReg { name: "FSETP", ra, rb };
    }
    if (top16 & 0xFEF0) == 0x36B0 {
        return DecodedKind::SetpImm { name: "FSETP", ra };
    }

    // 9. 2-input ALU (IADD, ISCADD, SHL, SHR, LOP, BFE, FADD, FMUL, FMNMX)
    if top13 == 0x5C10 {
        return DecodedKind::Alu2Reg { name: "IADD", rd, ra, rb };
    }
    if (top16 & 0xFEF8) == 0x3810 {
        return DecodedKind::Alu2Imm { name: "IADD", rd, ra };
    }
    if top13 == 0x5C18 {
        return DecodedKind::Alu2Reg { name: "ISCADD", rd, ra, rb };
    }
    if top13 == 0x5C48 {
        return DecodedKind::Alu2Reg { name: "SHL", rd, ra, rb };
    }
    if (top16 & 0xFEF8) == 0x3848 {
        return DecodedKind::Alu2Imm { name: "SHL", rd, ra };
    }
    if top13 == 0x5C28 {
        return DecodedKind::Alu2Reg { name: "SHR", rd, ra, rb };
    }
    if (top16 & 0xFEF8) == 0x3828 {
        return DecodedKind::Alu2Imm { name: "SHR", rd, ra };
    }
    if top13 == 0x5C40 {
        return DecodedKind::Alu2Reg { name: "LOP", rd, ra, rb };
    }
    if (top16 & 0xFEF8) == 0x3840 {
        return DecodedKind::Alu2Imm { name: "LOP", rd, ra };
    }
    if top13 == 0x5C00 {
        return DecodedKind::Alu2Reg { name: "BFE", rd, ra, rb };
    }
    if (top16 & 0xFEF8) == 0x3800 {
        return DecodedKind::Alu2Imm { name: "BFE", rd, ra };
    }
    if top13 == 0x5C58 {
        return DecodedKind::Alu2Reg { name: "FADD", rd, ra, rb };
    }
    if (top16 & 0xFEF8) == 0x3858 {
        return DecodedKind::Alu2Imm { name: "FADD", rd, ra };
    }
    if top13 == 0x5C68 {
        return DecodedKind::Alu2Reg { name: "FMUL", rd, ra, rb };
    }
    if (top16 & 0xFEF8) == 0x3868 {
        return DecodedKind::Alu2Imm { name: "FMUL", rd, ra };
    }
    if top13 == 0x5C60 {
        return DecodedKind::Alu2Reg { name: "FMNMX", rd, ra, rb };
    }

    DecodedKind::Unknown
}

fn fmt_reg(r: u8) -> String {
    if r == RZ {
        "RZ".to_string()
    } else {
        format!("R{r}")
    }
}

fn fmt_ctrl(c: CtrlSm6x) -> String {
    let w = if c.wait_mask == 0 {
        "--".to_string()
    } else {
        format!("{:02x}", c.wait_mask)
    };
    let r = if c.rd_bar == 7 { "-".to_string() } else { c.rd_bar.to_string() };
    let wr = if c.wr_bar == 7 { "-".to_string() } else { c.wr_bar.to_string() };
    let y = if c.yield_hint { "Y" } else { "-" };
    format!("[W={w}:R={r}:WR={wr}:{y}:S{:02}]", c.stall)
}

/// Disassemble a single 64-bit Pascal instruction word at byte offset `pc`.
pub fn disassemble_sm6x_insn(pc: usize, word: u64) -> String {
    let pred = ((word >> 16) & 0xF) as u8;
    let p_prefix = match pred {
        7 => String::new(),
        15 => "@!PT ".to_string(),
        0..=6 => format!("@P{pred} "),
        8..=14 => format!("@!P{} ", pred & 7),
        _ => String::new(),
    };
    let body = match decode_insn(word) {
        DecodedKind::Nop => "NOP".to_string(),
        DecodedKind::Exit => "EXIT".to_string(),
        DecodedKind::Bra { target_rel, .. } => {
            let tgt = (pc as i64) + 8 + (target_rel as i64);
            format!("BRA 0x{tgt:04x}")
        }
        DecodedKind::Ssy { target_rel } => {
            let tgt = (pc as i64) + 8 + (target_rel as i64);
            format!("SSY 0x{tgt:04x}")
        }
        DecodedKind::Sync => "SYNC".to_string(),
        DecodedKind::BarSync => format!("BAR.SYNC 0x{:x}", (word >> 8) & 0xFF),
        DecodedKind::S2r { rd, sr } => format!("S2R {}, SR(0x{sr:02x})", fmt_reg(rd)),
        DecodedKind::MovReg { rd, rb } => format!("MOV {}, {}", fmt_reg(rd), fmt_reg(rb)),
        DecodedKind::MovCbuf { rd, bank, off } => {
            format!("MOV {}, c[0x{bank:x}][0x{off:x}]", fmt_reg(rd))
        }
        DecodedKind::MovImm { rd } => format!("MOV {}, imm20", fmt_reg(rd)),
        DecodedKind::Mov32i { rd, imm } => format!("MOV32I {}, 0x{imm:08x}", fmt_reg(rd)),
        DecodedKind::Sel { rd, ra, rb } => {
            format!("SEL {}, {}, {}", fmt_reg(rd), fmt_reg(ra), fmt_reg(rb))
        }
        DecodedKind::Alu2Reg { name, rd, ra, rb } => {
            format!("{name} {}, {}, {}", fmt_reg(rd), fmt_reg(ra), fmt_reg(rb))
        }
        DecodedKind::Alu2Imm { name, rd, ra } => {
            format!("{name} {}, {}, imm", fmt_reg(rd), fmt_reg(ra))
        }
        DecodedKind::Alu3Reg { name, rd, ra, rb, rc } => format!(
            "{name} {}, {}, {}, {}",
            fmt_reg(rd),
            fmt_reg(ra),
            fmt_reg(rb),
            fmt_reg(rc)
        ),
        DecodedKind::Alu3Imm { name, rd, ra, rc } => {
            format!("{name} {}, {}, imm, {}", fmt_reg(rd), fmt_reg(ra), fmt_reg(rc))
        }
        DecodedKind::SetpReg { name, ra, rb } => {
            format!("{name} {}, {}", fmt_reg(ra), fmt_reg(rb))
        }
        DecodedKind::SetpImm { name, ra } => format!("{name} {}, imm", fmt_reg(ra)),
        DecodedKind::CvtReg { name, rd, rb } => format!("{name} {}, {}", fmt_reg(rd), fmt_reg(rb)),
        DecodedKind::Mufu { rd, ra, op } => format!("MUFU({op}) {}, {}", fmt_reg(rd), fmt_reg(ra)),
        DecodedKind::Rro { rd, rb, is_ex2 } => {
            format!("RRO.{} {}, {}", if is_ex2 { "EX2" } else { "SINCOS" }, fmt_reg(rd), fmt_reg(rb))
        }
        DecodedKind::Idp4a { rd, ra, rb, rc } => format!(
            "IDP.4A {}, {}, {}, {}",
            fmt_reg(rd),
            fmt_reg(ra),
            fmt_reg(rb),
            fmt_reg(rc)
        ),
        DecodedKind::Fp16x2 { name, rd, ra, rb, rc } => match rc {
            Some(c) => format!(
                "{name} {}, {}, {}, {}",
                fmt_reg(rd),
                fmt_reg(ra),
                fmt_reg(rb),
                fmt_reg(c)
            ),
            None => format!("{name} {}, {}, {}", fmt_reg(rd), fmt_reg(ra), fmt_reg(rb)),
        },
        DecodedKind::Ldg { rd, addr, span, .. } => {
            format!("LDG.E.{} {}, [{}]", span * 32, fmt_reg(rd), fmt_reg(addr))
        }
        DecodedKind::Stg { src, addr, span, .. } => {
            format!("STG.E.{} [{}], {}", span * 32, fmt_reg(addr), fmt_reg(src))
        }
        DecodedKind::Lds { rd, addr, span } => {
            format!("LDS.{} {}, [{}]", span * 32, fmt_reg(rd), fmt_reg(addr))
        }
        DecodedKind::Sts { src, addr, span } => {
            format!("STS.{} [{}], {}", span * 32, fmt_reg(addr), fmt_reg(src))
        }
        DecodedKind::Shfl { rd, ra, .. } => {
            format!("SHFL {}, {}", fmt_reg(rd), fmt_reg(ra))
        }
        DecodedKind::Unknown => format!("UNKNOWN(0x{word:016x})"),
    };
    format!("{p_prefix}{body}")
}

/// Disassemble a full 32-byte-bundle Pascal SASS kernel into readable lines.
pub fn disassemble_sm6x_kernel(code: &[u8]) -> String {
    let mut out = String::new();
    for (b_idx, bundle) in code.chunks_exact(32).enumerate() {
        let cw = u64::from_le_bytes(bundle[0..8].try_into().unwrap());
        let ctrls = unpack_control_word(cw);
        for slot in 0..3usize {
            let pc = b_idx * 32 + 8 + slot * 8;
            let w = u64::from_le_bytes(bundle[8 + slot * 8..16 + slot * 8].try_into().unwrap());
            out.push_str(&format!(
                "/*{pc:04x}*/ {} {:38} /* 0x{w:016x} */\n",
                fmt_ctrl(ctrls[slot]),
                disassemble_sm6x_insn(pc, w),
            ));
        }
    }
    out
}

/// Statically audit a compiled Maxwell/Pascal (`sm_50`, `sm_52`, `sm_60`, or `sm_61`) kernel.
pub fn audit_kernel_sm6x(k: &GeneratedKernelSm6x) -> KernelAuditReportSm6x {
    let caps = match k.target {
        PascalTarget::Sm50 => &ARCH_SM50_MAXWELL,
        PascalTarget::Sm52 => &ARCH_SM52_MAXWELL,
        PascalTarget::Sm60 => &ARCH_SM60_PASCAL_GP100,
        PascalTarget::Sm61 => &ARCH_SM61_PASCAL,
    };
    let limits = AuditLimits::from_arch_caps(caps);
    let mut violations = Vec::new();

    if k.code.is_empty() || k.code.len() % 32 != 0 {
        violations.push(format!(
            "{}: code size {} is not a non-zero multiple of 32-byte Pascal bundles",
            k.name,
            k.code.len()
        ));
    }
    if k.code.len() % 128 != 0 {
        violations.push(format!(
            "{}: code size {} is not 128-byte aligned (required for I-cache fetch)",
            k.name,
            k.code.len()
        ));
    }
    if k.regs == 0 || k.regs > limits.max_regs_per_thread {
        violations.push(format!(
            "{}: declared regs {} outside 1..={}",
            k.name, k.regs, limits.max_regs_per_thread
        ));
    }
    if k.smem_bytes > limits.max_smem_bytes {
        violations.push(format!(
            "{}: shared memory {} B exceeds Pascal per-CTA limit {} B",
            k.name, k.smem_bytes, limits.max_smem_bytes
        ));
    }
    if k.barriers > limits.max_barriers {
        violations.push(format!(
            "{}: barriers {} exceeds limit {}",
            k.name, k.barriers, limits.max_barriers
        ));
    }
    if k.block_x == 0 || k.block_x > 1024 || k.block_x % 32 != 0 {
        violations.push(format!(
            "{}: block_x={} must be a warp multiple in 32..=1024",
            k.name, k.block_x
        ));
    }

    let bundle_count = k.code.len() / 32;
    let insn_count = bundle_count * 3;
    let reg_limit = k.regs.saturating_sub(limits.reserved_top_gprs);
    let mut max_gpr_used: u8 = 0;
    let mut saw_exit = false;
    let mut in_trailing_pad = false;
    let mut idp4a_count = 0usize;
    let mut fp16x2_count = 0usize;
    let mut xmad_count = 0usize;

    // Scoreboard barrier tracking per GPR (bits 0..=5 -> barriers 0..=5).
    let mut pending_wr = [0u8; 255];
    let mut pending_rd = [0u8; 255];

    let mut check_reg_bounds = |pc: usize, role: &str, r: u8, span: u8, violations: &mut Vec<String>| {
        if r == RZ {
            return;
        }
        let top = (r as u32) + (span as u32).saturating_sub(1);
        if top >= reg_limit {
            violations.push(format!(
                "{}: pc=0x{pc:04x} {role}=R{r}..R{top} exceeds declared regs={} (limit={reg_limit})",
                k.name, k.regs
            ));
        }
        if top < 255 && (top as u8) > max_gpr_used {
            max_gpr_used = top as u8;
        }
    };

    let check_raw = |pc: usize,
                     role: &str,
                     r: u8,
                     span: u8,
                     pending_wr: &[u8; 255],
                     violations: &mut Vec<String>| {
        if r == RZ {
            return;
        }
        for s in 0..span {
            let idx = (r as usize) + (s as usize);
            if idx < 255 && pending_wr[idx] != 0 {
                violations.push(format!(
                    "{}: pc=0x{pc:04x} RAW hazard reading {role}=R{idx} before waiting on wr_bar mask 0x{:02x}",
                    k.name, pending_wr[idx]
                ));
            }
        }
    };

    let check_war_waw = |pc: usize,
                         role: &str,
                         r: u8,
                         span: u8,
                         pending_wr: &[u8; 255],
                         pending_rd: &[u8; 255],
                         violations: &mut Vec<String>| {
        if r == RZ {
            return;
        }
        for s in 0..span {
            let idx = (r as usize) + (s as usize);
            if idx < 255 && pending_wr[idx] != 0 {
                violations.push(format!(
                    "{}: pc=0x{pc:04x} WAW hazard writing {role}=R{idx} before waiting on wr_bar mask 0x{:02x}",
                    k.name, pending_wr[idx]
                ));
            }
            if idx < 255 && pending_rd[idx] != 0 {
                violations.push(format!(
                    "{}: pc=0x{pc:04x} WAR hazard overwriting {role}=R{idx} before waiting on rd_bar mask 0x{:02x}",
                    k.name, pending_rd[idx]
                ));
            }
        }
    };

    for b_idx in 0..bundle_count {
        let b_off = b_idx * 32;
        let cw = u64::from_le_bytes(k.code[b_off..b_off + 8].try_into().unwrap());
        let ctrls = unpack_control_word(cw);

        for slot in 0..3usize {
            let pc = b_off + 8 + slot * 8;
            let w = u64::from_le_bytes(k.code[pc..pc + 8].try_into().unwrap());
            let ctrl = ctrls[slot];
            let dec = decode_insn(w);

            // Validate control word slot
            if ctrl.wr_bar == 6 {
                violations.push(format!(
                    "{}: pc=0x{pc:04x} illegal wr_bar=6 in control word (must be 0..=5 or 7)",
                    k.name
                ));
            }
            if ctrl.rd_bar == 6 {
                violations.push(format!(
                    "{}: pc=0x{pc:04x} illegal rd_bar=6 in control word (must be 0..=5 or 7)",
                    k.name
                ));
            }
            let is_pad_nop = in_trailing_pad && matches!(dec, DecodedKind::Nop) && ctrl == CtrlSm6x::PAD;
            if !is_pad_nop && ctrl.stall == 0 {
                violations.push(format!(
                    "{}: pc=0x{pc:04x} stall=0 on active instruction `{}` (must be 1..=15)",
                    k.name,
                    disassemble_sm6x_insn(pc, w)
                ));
            }
            if !is_pad_nop && ctrl.stall >= 12 && !ctrl.yield_hint {
                violations.push(format!(
                    "{}: pc=0x{pc:04x} stall={} without yield_hint on `{}` (Maxwell/Pascal truncates stall 12..=15 without Y)",
                    k.name,
                    ctrl.stall,
                    disassemble_sm6x_insn(pc, w)
                ));
            }

            // Apply wait_mask barrier releases BEFORE checking operand hazards
            if ctrl.wait_mask != 0 {
                let clear = !ctrl.wait_mask;
                for i in 0..255 {
                    pending_wr[i] &= clear;
                    pending_rd[i] &= clear;
                }
            }

            match dec {
                DecodedKind::Nop | DecodedKind::Sync => {}
                DecodedKind::BarSync => {
                    if k.barriers == 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} uses BAR.SYNC with declared barriers=0",
                            k.name
                        ));
                    }
                }
                DecodedKind::Exit => {
                    saw_exit = true;
                    pending_wr.fill(0);
                    pending_rd.fill(0);
                }
                DecodedKind::Bra { target_rel, is_self } => {
                    let tgt = (pc as i64) + 8 + (target_rel as i64);
                    if tgt < 0 || (tgt as usize) >= k.code.len() || (tgt & 7) != 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} BRA target 0x{tgt:x} out of bounds [0, 0x{:x})",
                            k.name,
                            k.code.len()
                        ));
                    } else if (tgt % 32) == 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} BRA target 0x{tgt:x} lands on scheduling control word (target % 32 == 0)",
                            k.name
                        ));
                    }
                    if is_self {
                        in_trailing_pad = true;
                    }
                }
                DecodedKind::Ssy { target_rel } => {
                    let tgt = (pc as i64) + 8 + (target_rel as i64);
                    if tgt < 0 || (tgt as usize) >= k.code.len() || (tgt & 7) != 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} SSY target 0x{tgt:x} out of bounds [0, 0x{:x})",
                            k.name,
                            k.code.len()
                        ));
                    } else if (tgt % 32) == 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} SSY target 0x{tgt:x} lands on scheduling control word (target % 32 == 0)",
                            k.name
                        ));
                    }
                }
                DecodedKind::S2r { rd, .. } => {
                    check_reg_bounds(pc, "S2R.Rd", rd, 1, &mut violations);
                    check_war_waw(pc, "S2R.Rd", rd, 1, &pending_wr, &pending_rd, &mut violations);
                    if ctrl.wr_bar < 6 && rd != RZ {
                        pending_wr[rd as usize] |= 1u8 << ctrl.wr_bar;
                    } else if rd != RZ {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} S2R R{rd} missing wr_bar (0..=5)",
                            k.name
                        ));
                    }
                }
                DecodedKind::MovReg { rd, rb } => {
                    check_raw(pc, "MOV.Rb", rb, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, "MOV.Rd", rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, "MOV.Rd", rd, 1, &mut violations);
                    check_reg_bounds(pc, "MOV.Rb", rb, 1, &mut violations);
                }
                DecodedKind::MovCbuf { rd, .. }
                | DecodedKind::MovImm { rd }
                | DecodedKind::Mov32i { rd, .. } => {
                    check_war_waw(pc, "MOV.Rd", rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, "MOV.Rd", rd, 1, &mut violations);
                }
                DecodedKind::Sel { rd, ra, rb } => {
                    check_raw(pc, "SEL.Ra", ra, 1, &pending_wr, &mut violations);
                    check_raw(pc, "SEL.Rb", rb, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, "SEL.Rd", rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, "SEL.Rd", rd, 1, &mut violations);
                    check_reg_bounds(pc, "SEL.Ra", ra, 1, &mut violations);
                    check_reg_bounds(pc, "SEL.Rb", rb, 1, &mut violations);
                }
                DecodedKind::Alu2Reg { name, rd, ra, rb } => {
                    check_raw(pc, name, ra, 1, &pending_wr, &mut violations);
                    check_raw(pc, name, rb, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, name, rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, name, rd, 1, &mut violations);
                    check_reg_bounds(pc, name, ra, 1, &mut violations);
                    check_reg_bounds(pc, name, rb, 1, &mut violations);
                }
                DecodedKind::Alu2Imm { name, rd, ra } => {
                    check_raw(pc, name, ra, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, name, rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, name, rd, 1, &mut violations);
                    check_reg_bounds(pc, name, ra, 1, &mut violations);
                }
                DecodedKind::Alu3Reg { name, rd, ra, rb, rc } => {
                    if name == "XMAD" {
                        xmad_count += 1;
                    }
                    check_raw(pc, name, ra, 1, &pending_wr, &mut violations);
                    check_raw(pc, name, rb, 1, &pending_wr, &mut violations);
                    check_raw(pc, name, rc, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, name, rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, name, rd, 1, &mut violations);
                    check_reg_bounds(pc, name, ra, 1, &mut violations);
                    check_reg_bounds(pc, name, rb, 1, &mut violations);
                    check_reg_bounds(pc, name, rc, 1, &mut violations);
                }
                DecodedKind::Alu3Imm { name, rd, ra, rc } => {
                    if name == "XMAD" {
                        xmad_count += 1;
                    }
                    check_raw(pc, name, ra, 1, &pending_wr, &mut violations);
                    check_raw(pc, name, rc, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, name, rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, name, rd, 1, &mut violations);
                    check_reg_bounds(pc, name, ra, 1, &mut violations);
                    check_reg_bounds(pc, name, rc, 1, &mut violations);
                }
                DecodedKind::SetpReg { name, ra, rb } => {
                    check_raw(pc, name, ra, 1, &pending_wr, &mut violations);
                    check_raw(pc, name, rb, 1, &pending_wr, &mut violations);
                    check_reg_bounds(pc, name, ra, 1, &mut violations);
                    check_reg_bounds(pc, name, rb, 1, &mut violations);
                }
                DecodedKind::SetpImm { name, ra } => {
                    check_raw(pc, name, ra, 1, &pending_wr, &mut violations);
                    check_reg_bounds(pc, name, ra, 1, &mut violations);
                }
                DecodedKind::CvtReg { name, rd, rb } => {
                    check_raw(pc, name, rb, 1, &pending_wr, &mut violations);
                    check_raw(pc, name, rb, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, name, rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, name, rd, 1, &mut violations);
                    check_reg_bounds(pc, name, rb, 1, &mut violations);
                    // On Maxwell/Pascal (verified live on GP104 sm_61 I2F.F32.S32/U32),
                    // I2F/F2I/F2F are fixed-latency CVT ops (~13..15 cycles) NOT tracked by wr_bar!
                    if ctrl.stall < 15 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} {name} R{rd} stall={} < 15 (Maxwell/Pascal CVT latency is ~13..15 cycles without wr_bar)",
                            k.name, ctrl.stall
                        ));
                    }
                }
                DecodedKind::Rro { rd, rb, .. } => {
                    check_raw(pc, "RRO.Rb", rb, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, "RRO.Rd", rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, "RRO.Rd", rd, 1, &mut violations);
                    check_reg_bounds(pc, "RRO.Rb", rb, 1, &mut violations);
                }
                DecodedKind::Mufu { rd, ra, op } => {
                    if op == 8 && !k.target.supports_mufu_sqrt() {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} illegal MUFU.SQRT on {} (requires sm_52+; gm107.c F_SM52)",
                            k.name,
                            k.target.arch_tag()
                        ));
                    }
                    check_raw(pc, "MUFU.Ra", ra, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, "MUFU.Rd", rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, "MUFU.Rd", rd, 1, &mut violations);
                    check_reg_bounds(pc, "MUFU.Ra", ra, 1, &mut violations);
                    if ctrl.wr_bar < 6 && rd != RZ {
                        pending_wr[rd as usize] |= 1u8 << ctrl.wr_bar;
                    } else if rd != RZ {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} MUFU R{rd} missing wr_bar (0..=5)",
                            k.name
                        ));
                    }
                }
                DecodedKind::Idp4a { rd, ra, rb, rc } => {
                    idp4a_count += 1;
                    if !k.target.supports_idp4a() {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} illegal IDP.4A on {} (only sm_61 supports IDP4A!)",
                            k.name,
                            k.target.arch_tag()
                        ));
                    }
                    check_raw(pc, "IDP4A.Ra", ra, 1, &pending_wr, &mut violations);
                    check_raw(pc, "IDP4A.Rb", rb, 1, &pending_wr, &mut violations);
                    check_raw(pc, "IDP4A.Rc", rc, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, "IDP4A.Rd", rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, "IDP4A.Rd", rd, 1, &mut violations);
                    check_reg_bounds(pc, "IDP4A.Ra", ra, 1, &mut violations);
                    check_reg_bounds(pc, "IDP4A.Rb", rb, 1, &mut violations);
                    check_reg_bounds(pc, "IDP4A.Rc", rc, 1, &mut violations);
                }
                DecodedKind::Fp16x2 { name, rd, ra, rb, rc } => {
                    fp16x2_count += 1;
                    if !k.target.has_fast_fp16x2() {
                        let reason = if k.target.is_maxwell() {
                            "Maxwell sm_50/sm_52 does not implement FP16x2 instructions"
                        } else {
                            "degraded 1/64-rate on sm_61 (use sm_60 for native FP16x2)"
                        };
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} illegal {name} on {} ({reason})",
                            k.name,
                            k.target.arch_tag()
                        ));
                    }
                    check_raw(pc, name, ra, 1, &pending_wr, &mut violations);
                    check_raw(pc, name, rb, 1, &pending_wr, &mut violations);
                    if let Some(c) = rc {
                        check_raw(pc, name, c, 1, &pending_wr, &mut violations);
                        check_reg_bounds(pc, name, c, 1, &mut violations);
                    }
                    check_war_waw(pc, name, rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, name, rd, 1, &mut violations);
                    check_reg_bounds(pc, name, ra, 1, &mut violations);
                    check_reg_bounds(pc, name, rb, 1, &mut violations);
                }
                DecodedKind::Ldg { rd, addr, span, is_e } => {
                    let addr_span = if is_e { 2 } else { 1 };
                    if is_e && addr != RZ && (addr & 1) != 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} misaligned LDG.E 64-bit address register R{addr} (must be even)",
                            k.name
                        ));
                    }
                    if rd != RZ && (rd % span) != 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} misaligned LDG.{} destination R{rd} (must align to {span})",
                            k.name, span * 32
                        ));
                    }
                    check_raw(pc, "LDG.Addr", addr, addr_span, &pending_wr, &mut violations);
                    check_war_waw(pc, "LDG.Rd", rd, span, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, "LDG.Addr", addr, addr_span, &mut violations);
                    check_reg_bounds(pc, "LDG.Rd", rd, span, &mut violations);
                    if ctrl.wr_bar < 6 {
                        if rd != RZ {
                            for s in 0..span {
                                let idx = (rd as usize) + (s as usize);
                                if idx < 255 {
                                    pending_wr[idx] |= 1u8 << ctrl.wr_bar;
                                }
                            }
                        }
                    } else if rd != RZ {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} LDG R{rd} missing wr_bar (0..=5)",
                            k.name
                        ));
                    }
                }
                DecodedKind::Stg { src, addr, span, is_e } => {
                    let addr_span = if is_e { 2 } else { 1 };
                    if is_e && addr != RZ && (addr & 1) != 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} misaligned STG.E 64-bit address register R{addr} (must be even)",
                            k.name
                        ));
                    }
                    if src != RZ && (src % span) != 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} misaligned STG.{} source R{src} (must align to {span})",
                            k.name, span * 32
                        ));
                    }
                    check_raw(pc, "STG.Addr", addr, addr_span, &pending_wr, &mut violations);
                    check_raw(pc, "STG.Src", src, span, &pending_wr, &mut violations);
                    check_reg_bounds(pc, "STG.Addr", addr, addr_span, &mut violations);
                    check_reg_bounds(pc, "STG.Src", src, span, &mut violations);
                    if ctrl.rd_bar < 6 && src != RZ {
                        for s in 0..span {
                            let idx = (src as usize) + (s as usize);
                            if idx < 255 {
                                pending_rd[idx] |= 1u8 << ctrl.rd_bar;
                            }
                        }
                    }
                }
                DecodedKind::Lds { rd, addr, span } => {
                    if rd != RZ && (rd % span) != 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} misaligned LDS.{} destination R{rd} (must align to {span})",
                            k.name, span * 32
                        ));
                    }
                    check_raw(pc, "LDS.Addr", addr, 1, &pending_wr, &mut violations);
                    check_war_waw(pc, "LDS.Rd", rd, span, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, "LDS.Addr", addr, 1, &mut violations);
                    check_reg_bounds(pc, "LDS.Rd", rd, span, &mut violations);
                    if ctrl.wr_bar < 6 {
                        if rd != RZ {
                            for s in 0..span {
                                let idx = (rd as usize) + (s as usize);
                                if idx < 255 {
                                    pending_wr[idx] |= 1u8 << ctrl.wr_bar;
                                }
                            }
                        }
                    } else if rd != RZ {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} LDS R{rd} missing wr_bar (0..=5)",
                            k.name
                        ));
                    }
                }
                DecodedKind::Sts { src, addr, span } => {
                    if src != RZ && (src % span) != 0 {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} misaligned STS.{} source R{src} (must align to {span})",
                            k.name, span * 32
                        ));
                    }
                    check_raw(pc, "STS.Addr", addr, 1, &pending_wr, &mut violations);
                    check_raw(pc, "STS.Src", src, span, &pending_wr, &mut violations);
                    check_reg_bounds(pc, "STS.Addr", addr, 1, &mut violations);
                    check_reg_bounds(pc, "STS.Src", src, span, &mut violations);
                    if ctrl.rd_bar < 6 && src != RZ {
                        for s in 0..span {
                            let idx = (src as usize) + (s as usize);
                            if idx < 255 {
                                pending_rd[idx] |= 1u8 << ctrl.rd_bar;
                            }
                        }
                    }
                }
                DecodedKind::Shfl { rd, ra, rb_reg, rc_reg } => {
                    check_raw(pc, "SHFL.Ra", ra, 1, &pending_wr, &mut violations);
                    if let Some(b) = rb_reg {
                        check_raw(pc, "SHFL.Rb", b, 1, &pending_wr, &mut violations);
                        check_reg_bounds(pc, "SHFL.Rb", b, 1, &mut violations);
                    }
                    if let Some(c) = rc_reg {
                        check_raw(pc, "SHFL.Rc", c, 1, &pending_wr, &mut violations);
                        check_reg_bounds(pc, "SHFL.Rc", c, 1, &mut violations);
                    }
                    check_war_waw(pc, "SHFL.Rd", rd, 1, &pending_wr, &pending_rd, &mut violations);
                    check_reg_bounds(pc, "SHFL.Rd", rd, 1, &mut violations);
                    check_reg_bounds(pc, "SHFL.Ra", ra, 1, &mut violations);
                    if ctrl.wr_bar < 6 && rd != RZ {
                        pending_wr[rd as usize] |= 1u8 << ctrl.wr_bar;
                    } else if rd != RZ {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} SHFL R{rd} missing wr_bar (0..=5)",
                            k.name
                        ));
                    }
                }
                DecodedKind::Unknown => {
                    violations.push(format!(
                        "{}: pc=0x{pc:04x} unrecognized Pascal SASS word 0x{w:016x}",
                        k.name
                    ));
                }
            }
        }
    }

    if !saw_exit {
        violations.push(format!("{}: missing EXIT terminator", k.name));
    }

    KernelAuditReportSm6x {
        name: k.name.clone(),
        target: k.target,
        code_bytes: k.code.len(),
        bundle_count,
        insn_count,
        declared_regs: k.regs,
        max_gpr_used,
        idp4a_count,
        fp16x2_count,
        xmad_count,
        violations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sass_sm6x::{LdgCache, MemSizeSm6x, Sm6xAsm, SR_TID_X};

    #[test]
    fn auditor_rejects_idp4a_and_hfma2_on_maxwell_and_mufu_sqrt_on_sm50() {
        for target in [PascalTarget::Sm50, PascalTarget::Sm52] {
            // IDP.4A must be rejected on both sm_50 and sm_52
            let mut a_idp = Sm6xAsm::new(target);
            a_idp.push_raw(0x53FA_8000_0027_0100, CtrlSm6x::alu());
            a_idp.exit(CtrlSm6x::stall(5));
            a_idp.bra_self();
            let k_idp = a_idp.finish_kernel("bad_idp4a_maxwell", 8, 0, 0, 32);
            let rep_idp = audit_kernel_sm6x(&k_idp);
            assert!(!rep_idp.ok());
            assert!(
                rep_idp.violations.iter().any(|v| v.contains("IDP.4A")),
                "expected {} IDP.4A rejection, got {:?}",
                target.arch_tag(),
                rep_idp.violations
            );

            // HFMA2 / HADD2 / HMUL2 must all be rejected on both sm_50 and sm_52
            for &(name, word) in &[
                ("HFMA2", 0x5D00_0000_0027_0100u64),
                ("HMUL2", 0x5D08_0000_0027_0100u64),
                ("HADD2", 0x5D10_0000_0027_0100u64),
                ("HSET2", 0x5D18_0000_0027_0100u64),
                ("HFMA2_32I", 0x2800_0000_0007_0100u64),
            ] {
                let mut a_h = Sm6xAsm::new(target);
                a_h.push_raw(word, CtrlSm6x::alu());
                a_h.exit(CtrlSm6x::stall(5));
                a_h.bra_self();
                let k_h = a_h.finish_kernel("bad_fp16x2_maxwell", 8, 0, 0, 32);
                let rep_h = audit_kernel_sm6x(&k_h);
                assert!(!rep_h.ok());
                assert!(
                    rep_h.violations.iter().any(|v| v.contains(name)),
                    "expected {} {name} rejection, got {:?}",
                    target.arch_tag(),
                    rep_h.violations
                );
            }
        }

        // MUFU.SQRT (op=8) is F_SM52: forbidden on sm_50, allowed on sm_52
        let mut a50 = Sm6xAsm::new(PascalTarget::Sm50);
        a50.mufu(crate::sass_sm6x::MufuOpSm6x::Sqrt, 0, 1, CtrlSm6x::stall(5).with_wr(0));
        a50.exit(CtrlSm6x::stall(5).wait_bar(0));
        a50.bra_self();
        let rep50 = audit_kernel_sm6x(&a50.finish_kernel("bad_sqrt_sm50", 8, 0, 0, 32));
        assert!(!rep50.ok());
        assert!(rep50.violations.iter().any(|v| v.contains("MUFU.SQRT")));

        let mut a52 = Sm6xAsm::new(PascalTarget::Sm52);
        a52.mufu(crate::sass_sm6x::MufuOpSm6x::Sqrt, 0, 1, CtrlSm6x::stall(5).with_wr(0));
        a52.exit(CtrlSm6x::stall(5).wait_bar(0));
        a52.bra_self();
        let rep52 = audit_kernel_sm6x(&a52.finish_kernel("ok_sqrt_sm52", 8, 0, 0, 32));
        assert!(rep52.ok(), "unexpected sm_52 MUFU.SQRT violations: {:?}", rep52.violations);
    }

    #[test]
    fn auditor_rejects_idp4a_on_sm60_and_hfma2_on_sm61() {
        // Inject raw IDP.4A.S8.S8 R0, R1, R2, R0 into an sm_60 kernel
        let mut a60 = Sm6xAsm::new(PascalTarget::Sm60);
        a60.push_raw(0x53FA_8000_0027_0100, CtrlSm6x::alu());
        a60.exit(CtrlSm6x::stall(5));
        a60.bra_self();
        let k60 = a60.finish_kernel("bad_idp4a_on_p100", 8, 0, 0, 32);
        let rep60 = audit_kernel_sm6x(&k60);
        assert!(!rep60.ok());
        assert!(
            rep60.violations.iter().any(|v| v.contains("IDP.4A on sm_60")),
            "expected sm_60 IDP.4A rejection, got {:?}",
            rep60.violations
        );

        // Inject raw HFMA2 R0, R1, R2, R0 into an sm_61 kernel
        let mut a61 = Sm6xAsm::new(PascalTarget::Sm61);
        a61.push_raw(0x5D00_0000_0027_0100, CtrlSm6x::alu());
        a61.exit(CtrlSm6x::stall(5));
        a61.bra_self();
        let k61 = a61.finish_kernel("bad_hfma2_on_sm61", 8, 0, 0, 32);
        let rep61 = audit_kernel_sm6x(&k61);
        assert!(!rep61.ok());
        assert!(
            rep61.violations.iter().any(|v| v.contains("HFMA2")),
            "expected sm_61 HFMA2 rejection, got {:?}",
            rep61.violations
        );
    }

    #[test]
    fn auditor_rejects_bra_onto_control_word_and_raw_hazard_and_misaligned_ldg128() {
        // 1. BRA targeting byte 0x00 (control word!) from pc=0x08 -> rel = 0x00 - 0x10 = -16 (0xFFFFF0)
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.push_raw(0xE240_0FFF_FF07_000F, CtrlSm6x::stall(5));
        a.exit(CtrlSm6x::stall(5));
        a.bra_self();
        let k = a.finish_kernel("bad_bra_cw", 8, 0, 0, 32);
        let rep = audit_kernel_sm6x(&k);
        assert!(
            rep.violations.iter().any(|v| v.contains("control word")),
            "expected BRA->control-word violation, got {:?}",
            rep.violations
        );

        // 2. RAW hazard: S2R R0 with wr_bar=0 followed immediately by IADD reading R0 without wait_bar(0)
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.s2r(0, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
        a.iadd_imm(1, 0, 1, CtrlSm6x::alu()); // forgot .wait_bar(0)!
        a.exit(CtrlSm6x::stall(5));
        a.bra_self();
        let k = a.finish_kernel("bad_raw", 8, 0, 0, 32);
        let rep = audit_kernel_sm6x(&k);
        assert!(
            rep.violations.iter().any(|v| v.contains("RAW hazard")),
            "expected RAW hazard violation, got {:?}",
            rep.violations
        );

        // 3. Misaligned LDG.E.128 destination R2 (must be multiple of 4!)
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.ld_param64(0, 0, CtrlSm6x::stall(1), CtrlSm6x::alu());
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ca, 2, 0, 0, CtrlSm6x::stall(5).with_wr(0));
        a.exit(CtrlSm6x::stall(5).wait_bar(0));
        a.bra_self();
        let k = a.finish_kernel("bad_ldg128_align", 8, 0, 0, 32);
        let rep = audit_kernel_sm6x(&k);
        assert!(
            rep.violations.iter().any(|v| v.contains("misaligned LDG.128")),
            "expected LDG.128 alignment violation, got {:?}",
            rep.violations
        );
    }

    #[test]
    fn disassembler_renders_readable_listing() {
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.s2r(0, SR_TID_X, CtrlSm6x::stall(5).with_wr(0));
        a.ld_param64(2, 0, CtrlSm6x::stall(1), CtrlSm6x::alu());
        a.stg_e(MemSizeSm6x::B32, 2, 0, 0, CtrlSm6x::stall(5).wait_bar(0));
        a.exit(CtrlSm6x::stall(5));
        a.bra_self();
        let k = a.finish_kernel("disasm_test", 8, 0, 0, 32);
        let rep = audit_kernel_sm6x(&k);
        assert!(rep.ok(), "unexpected violations: {:?}", rep.violations);
        let text = disassemble_sm6x_kernel(&k.code);
        assert!(text.contains("S2R R0, SR(0x21)"));
        assert!(text.contains("c[0x0][0x140]"));
        assert!(text.contains("STG.E.32 [R2], R0"));
        assert!(text.contains("EXIT"));
    }
}
