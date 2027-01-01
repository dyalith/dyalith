//! Pure-Rust static Turing (`sm_75`) SASS bytecode verifier (`--audit-sass-sm75`).
//!
//! ## Scientific Lineage
//! - **V. M. Glushkov** (Moscow, 1962) & **A. P. Ershov** (Moscow, 1958) — formal automata and
//!   static machine-code verification invariants prior to execution. See `FOUNDATIONS.md`.
//!
//! Enforces `ARCH_SM75_TURING` hardware invariants before any byte reaches a GPU:
//! 1. 16-byte instruction alignment and 128-byte I-cache section padding.
//! 2. `declared_regs in 1..=255` with `reserved_top_gprs == 0` (unlike Volta `sm_70`).
//! 3. `smem_bytes <= 65_536` (64 KiB Turing per-CTA cap), `barriers <= 16`, `block_x` warp multiple.
//! 4. Scheduling control word legality (`no_yield == 1` only for `stall in 1..=11`,
//!    `wr_bar`/`rd_bar != 6`, `.reuse` bit 3 never set and every `.reuse` bit targets a non-`RZ` GPR).
//! 5. `FADD` operand-form legality (`form=4/5` rejected).
//! 6. Branch target bounds (`BRA` 50-bit signed byte offset 16-byte aligned inside `[0, code.len())`).
//! 7. At least one `EXIT` instruction; `BAR.SYNC` requires `barriers >= 1`; `LDS`/`STS`/`LDSM` require `smem_bytes > 0`.
//! 8. Register widths & alignments for `HMMA.1688` (`Rd/Rc` 4-reg 4-aligned, `Ra` 2-reg 2-aligned),
//!    `IMMA.8816` (`Rd/Rc` 2-reg 2-aligned), `LDSM` (`M88.2` 2-reg, `M88.4`/`MT88.4` 4-reg),
//!    `LDG`/`STG`/`LDS`/`STS`/`RED.E`/`CS2R.64`/`IMAD.WIDE`, and uniform registers (`UR0..UR63`).
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use dyalith_core::ir_contract::{AuditLimits, ARCH_SM75_TURING};

use crate::sass_sm75::{GeneratedKernelSm75, RZ};

/// Summary report produced by [`audit_kernel_sm75`].
#[derive(Clone, Debug)]
pub struct KernelAuditReportSm75 {
    pub name: String,
    pub code_bytes: usize,
    pub insn_count: usize,
    pub declared_regs: u32,
    pub max_gpr_used: u8,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub hmma_count: usize,
    pub imma_count: usize,
    pub idp4a_count: usize,
    pub ldsm_count: usize,
    pub uniform_count: usize,
    pub bra_count: usize,
    pub violations: Vec<String>,
}

impl KernelAuditReportSm75 {
    #[inline]
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
    }
}

/// Aggregated report over a suite of Turing `sm_75` kernels.
#[derive(Clone, Debug)]
pub struct SuiteAuditSummarySm75 {
    pub kernels_audited: usize,
    pub total_insns: usize,
    pub total_code_bytes: usize,
    pub total_hmma: usize,
    pub total_imma: usize,
    pub total_idp4a: usize,
    pub total_ldsm: usize,
    pub reports: Vec<KernelAuditReportSm75>,
}

impl SuiteAuditSummarySm75 {
    pub fn is_clean(&self) -> bool {
        self.reports.iter().all(|r| r.ok())
    }
}

#[inline]
fn mem_size_regs_and_bytes(size_bits: u8) -> Result<(u8, usize, u8), String> {
    match size_bits {
        0 | 1 => Ok((1, 1, 1)),
        2 | 3 => Ok((1, 2, 1)),
        4 => Ok((1, 4, 1)),
        5 => Ok((2, 8, 2)),
        6 => Ok((4, 16, 4)),
        other => Err(format!("invalid MemSize encoding {other}")),
    }
}

/// Statically audit one Turing `sm_75` kernel against `ARCH_SM75_TURING`.
pub fn audit_kernel_sm75(k: &GeneratedKernelSm75) -> KernelAuditReportSm75 {
    let limits = AuditLimits::from_arch_caps(&ARCH_SM75_TURING);
    let mut violations = Vec::new();
    let code_bytes = k.code.len();
    let insn_count = code_bytes / 16;

    if code_bytes == 0 || code_bytes % 16 != 0 {
        violations.push(format!(
            "{}: code_bytes={code_bytes} is not a non-zero multiple of 16",
            k.name
        ));
    }
    if code_bytes % 128 != 0 {
        violations.push(format!(
            "{}: code_bytes={code_bytes} is not 128-byte aligned (QMDV02_03 I-cache pad)",
            k.name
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
            "{}: smem_bytes={} exceeds Turing sm_75 64 KiB cap ({})",
            k.name, k.smem_bytes, limits.max_smem_bytes
        ));
    }
    if k.barriers > limits.max_barriers {
        violations.push(format!(
            "{}: barriers={} exceeds limit {}",
            k.name, k.barriers, limits.max_barriers
        ));
    }
    if k.block_x == 0 || k.block_x > 1024 || k.block_x % 32 != 0 {
        violations.push(format!(
            "{}: block_x={} must be a warp multiple in 32..=1024",
            k.name, k.block_x
        ));
    }

    let reg_limit = k.regs.saturating_sub(limits.reserved_top_gprs);
    let mut max_gpr_used: u8 = 0;
    let mut saw_exit = false;
    let mut uses_bar = false;
    let mut uses_smem = false;
    let mut hmma_count = 0usize;
    let mut imma_count = 0usize;
    let mut idp4a_count = 0usize;
    let mut ldsm_count = 0usize;
    let mut uniform_count = 0usize;
    let mut bra_count = 0usize;

    let mut check_gpr = |pc: usize, role: &str, base: u8, span: u8, align: u8, viols: &mut Vec<String>| {
        if base == RZ {
            return;
        }
        if align > 1 && base % align != 0 {
            viols.push(format!(
                "{}: pc=0x{pc:04x} {role}=R{base} (span={span}) violates {align}-reg alignment",
                k.name
            ));
        }
        let top = (base as u32) + (span as u32).saturating_sub(1);
        if top >= reg_limit {
            viols.push(format!(
                "{}: pc=0x{pc:04x} {role}=R{base}..R{top} exceeds regs={} (limit={reg_limit})",
                k.name, k.regs
            ));
        }
        if top < 255 && (top as u8) > max_gpr_used {
            max_gpr_used = top as u8;
        }
    };

    let check_ur = |pc: usize, role: &str, base: u8, span: u8, align: u8, viols: &mut Vec<String>| {
        if base == 63 {
            return;
        }
        if align > 1 && base % align != 0 {
            viols.push(format!(
                "{}: pc=0x{pc:04x} {role}=UR{base} violates {align}-reg alignment",
                k.name
            ));
        }
        if (base as u32) + (span as u32).saturating_sub(1) >= 63 {
            viols.push(format!(
                "{}: pc=0x{pc:04x} {role}=UR{base} (span={span}) exceeds UR0..UR62",
                k.name
            ));
        }
    };

    for idx in 0..insn_count {
        let pc = idx * 16;
        let lo = u64::from_le_bytes(k.code[pc..pc + 8].try_into().unwrap());
        let hi = u64::from_le_bytes(k.code[pc + 8..pc + 16].try_into().unwrap());

        let op12 = (lo & 0xFFF) as u16;
        let op9 = (lo & 0x1FF) as u16;
        let form = ((lo >> 9) & 7) as u8;
        let rd = ((lo >> 16) & 0xFF) as u8;
        let ra = ((lo >> 24) & 0xFF) as u8;
        let rb = ((lo >> 32) & 0xFF) as u8;
        let rc = (hi & 0xFF) as u8;

        // Control word checks (`hi[63:41]`)
        let stall = ((hi >> 41) & 0xF) as u8;
        let no_yield = ((hi >> 45) & 1) != 0;
        let wr_bar = ((hi >> 46) & 7) as u8;
        let rd_bar = ((hi >> 49) & 7) as u8;
        let reuse = ((hi >> 58) & 0xF) as u8;
        if no_yield && (stall == 0 || stall >= 12) {
            violations.push(format!(
                "{}: pc=0x{pc:04x} TABLES_opex violation: no_yield=1 with stall={stall} (must be 1..=11)",
                k.name
            ));
        }
        if wr_bar == 6 {
            violations.push(format!("{}: pc=0x{pc:04x} invalid wr_bar=6", k.name));
        }
        if rd_bar == 6 {
            violations.push(format!("{}: pc=0x{pc:04x} invalid rd_bar=6", k.name));
        }
        if (reuse & 0b1000) != 0 {
            violations.push(format!("{}: pc=0x{pc:04x} invalid reuse bit 3 set", k.name));
        }

        let mut reuse_legal_mask: u8 = 0;

        match op12 {
            0x0918 | 0x0992 => {} // NOP, MEMBAR
            0x094d => saw_exit = true,
            0x0b1d => uses_bar = true,
            0x0947 => {
                bra_count += 1;
                let raw50 = ((lo >> 32) & 0xFFFF_FFFF) | ((hi & 0x3_FFFF) << 32);
                let rel = ((raw50 << 14) as i64) >> 14;
                if rel % 16 != 0 {
                    violations.push(format!("{}: pc=0x{pc:04x} BRA offset {rel} misaligned", k.name));
                }
                let target = (pc as i64) + 16 + rel;
                if target < 0 || (target as usize) >= code_bytes {
                    violations.push(format!(
                        "{}: pc=0x{pc:04x} BRA target 0x{target:x} out of [0, 0x{code_bytes:x})",
                        k.name
                    ));
                }
            }
            0x0919 => check_gpr(pc, "S2R.rd", rd, 1, 1, &mut violations),
            0x0805 => {
                let is_64 = ((hi >> 16) & 1) != 0;
                if is_64 {
                    check_gpr(pc, "CS2R.64.rd", rd, 2, 2, &mut violations);
                } else {
                    check_gpr(pc, "CS2R.32.rd", rd, 1, 1, &mut violations);
                }
            }
            0x0589 | 0x0f89 => {
                check_gpr(pc, "SHFL.rd", rd, 1, 1, &mut violations);
                check_gpr(pc, "SHFL.ra", ra, 1, 1, &mut violations);
                if op12 == 0x0589 {
                    check_gpr(pc, "SHFL.rb", rb, 1, 1, &mut violations);
                }
            }
            0x023c => {
                hmma_count += 1;
                check_gpr(pc, "HMMA.rd", rd, 4, 4, &mut violations);
                check_gpr(pc, "HMMA.ra", ra, 2, 2, &mut violations);
                check_gpr(pc, "HMMA.rb", rb, 1, 1, &mut violations);
                check_gpr(pc, "HMMA.rc", rc, 4, 4, &mut violations);
                if ra != RZ { reuse_legal_mask |= 0b001; }
                if rb != RZ { reuse_legal_mask |= 0b010; }
                if rc != RZ { reuse_legal_mask |= 0b100; }
            }
            0x0237 => {
                imma_count += 1;
                check_gpr(pc, "IMMA.rd", rd, 2, 2, &mut violations);
                check_gpr(pc, "IMMA.ra", ra, 1, 1, &mut violations);
                check_gpr(pc, "IMMA.rb", rb, 1, 1, &mut violations);
                check_gpr(pc, "IMMA.rc", rc, 2, 2, &mut violations);
                if ra != RZ { reuse_legal_mask |= 0b001; }
                if rb != RZ { reuse_legal_mask |= 0b010; }
                if rc != RZ { reuse_legal_mask |= 0b100; }
            }
            0x083b => {
                uses_smem = true;
                ldsm_count += 1;
                let span = if ((hi >> 8) & 0x3) == 2 { 4 } else { 2 };
                check_gpr(pc, "LDSM.rd", rd, span, span, &mut violations);
                check_gpr(pc, "LDSM.addr", ra, 1, 1, &mut violations);
                if ra != RZ { reuse_legal_mask |= 0b001; }
            }
            0x0381 => {
                let is_64 = ((hi >> 8) & 1) != 0;
                let sz = ((hi >> 9) & 7) as u8;
                match mem_size_regs_and_bytes(sz) {
                    Ok((w, _, al)) => check_gpr(pc, "LDG.rd", rd, w, al, &mut violations),
                    Err(e) => violations.push(format!("{}: pc=0x{pc:04x} LDG {e}", k.name)),
                }
                check_gpr(pc, "LDG.addr", ra, if is_64 { 2 } else { 1 }, if is_64 { 2 } else { 1 }, &mut violations);
                if ra != RZ { reuse_legal_mask |= 0b001; }
            }
            0x0386 => {
                let is_64 = ((hi >> 8) & 1) != 0;
                let sz = ((hi >> 9) & 7) as u8;
                match mem_size_regs_and_bytes(sz) {
                    Ok((w, _, al)) => check_gpr(pc, "STG.data", rb, w, al, &mut violations),
                    Err(e) => violations.push(format!("{}: pc=0x{pc:04x} STG {e}", k.name)),
                }
                check_gpr(pc, "STG.addr", ra, if is_64 { 2 } else { 1 }, if is_64 { 2 } else { 1 }, &mut violations);
                if ra != RZ { reuse_legal_mask |= 0b001; }
                if rb != RZ { reuse_legal_mask |= 0b010; }
            }
            0x098e => {
                let is_64 = ((hi >> 8) & 1) != 0;
                check_gpr(pc, "RED.addr", ra, if is_64 { 2 } else { 1 }, if is_64 { 2 } else { 1 }, &mut violations);
                check_gpr(pc, "RED.data", rb, 1, 1, &mut violations);
            }
            0x0984 => {
                uses_smem = true;
                let sz = ((hi >> 9) & 7) as u8;
                let raw24 = ((lo >> 40) & 0x00FF_FFFF) as u32;
                let imm24 = ((raw24 << 8) as i32) >> 8;
                match mem_size_regs_and_bytes(sz) {
                    Ok((w, bw, al)) => {
                        check_gpr(pc, "LDS.rd", rd, w, al, &mut violations);
                        if ra == RZ && (imm24 < 0 || (imm24 as usize) + bw > k.smem_bytes as usize) {
                            violations.push(format!("{}: pc=0x{pc:04x} LDS OOB", k.name));
                        }
                    }
                    Err(e) => violations.push(format!("{}: pc=0x{pc:04x} LDS {e}", k.name)),
                }
                check_gpr(pc, "LDS.addr", ra, 1, 1, &mut violations);
            }
            0x0388 => {
                uses_smem = true;
                let sz = ((hi >> 9) & 7) as u8;
                let raw24 = ((lo >> 40) & 0x00FF_FFFF) as u32;
                let imm24 = ((raw24 << 8) as i32) >> 8;
                match mem_size_regs_and_bytes(sz) {
                    Ok((w, bw, al)) => {
                        check_gpr(pc, "STS.data", rb, w, al, &mut violations);
                        if ra == RZ && (imm24 < 0 || (imm24 as usize) + bw > k.smem_bytes as usize) {
                            violations.push(format!("{}: pc=0x{pc:04x} STS OOB", k.name));
                        }
                    }
                    Err(e) => violations.push(format!("{}: pc=0x{pc:04x} STS {e}", k.name)),
                }
                check_gpr(pc, "STS.addr", ra, 1, 1, &mut violations);
            }
            0x0ab9 => {
                uniform_count += 1;
                let is_64 = ((hi >> 9) & 1) != 0;
                check_ur(pc, "ULDC.urd", rd, if is_64 { 2 } else { 1 }, if is_64 { 2 } else { 1 }, &mut violations);
            }
            0x03c2 => {
                uniform_count += 1;
                check_ur(pc, "R2UR.urd", rd, 1, 1, &mut violations);
                check_gpr(pc, "R2UR.ra", ra, 1, 1, &mut violations);
            }
            0x0c02 => {
                uniform_count += 1;
                check_gpr(pc, "MOV_UR.rd", rd, 1, 1, &mut violations);
                check_ur(pc, "MOV_UR.ura", rb, 1, 1, &mut violations);
            }
            _ => {
                // Uniform ALU (op9 in 0x087..=0x0a5)
                if matches!(op9, 0x087 | 0x08c | 0x090 | 0x091 | 0x092 | 0x096 | 0x099 | 0x0a5) {
                    uniform_count += 1;
                    let dst_w = if op9 == 0x0a5 { 2 } else { 1 };
                    if op9 != 0x08c {
                        check_ur(pc, "UALU.rd", rd, dst_w, dst_w, &mut violations);
                    }
                    check_ur(pc, "UALU.ra", ra, 1, 1, &mut violations);
                    if form == 1 {
                        check_ur(pc, "UALU.rb", rb, 1, 1, &mut violations);
                    }
                } else {
                    let (known, has_dst, dst_w, has_ra, has_sc) = match op9 {
                        0x002 => (true, true, 1u8, false, false), // MOV
                        0x007 => (true, true, 1, true, false),    // SEL
                        0x008 => (true, true, 1, true, false),    // FSEL
                        0x009 => (true, true, 1, true, false),    // FMNMX
                        0x00b => (true, false, 0, true, false),   // FSETP
                        0x00c => (true, false, 0, true, false),   // ISETP
                        0x010 => (true, true, 1, true, true),     // IADD3
                        0x011 => (true, true, 1, true, true),     // LEA
                        0x012 => (true, true, 1, true, true),     // LOP3
                        0x016 => (true, true, 1, true, true),     // PRMT
                        0x019 => (true, true, 1, true, true),     // SHF
                        0x020 => (true, true, 1, true, true),     // FMUL
                        0x021 => (true, true, 1, true, false),    // FADD / FSUB
                        0x023 => (true, true, 1, true, true),     // FFMA
                        0x024 => (true, true, 1, true, true),     // IMAD
                        0x025 => (true, true, 2, true, true),     // IMAD.WIDE
                        0x026 => {
                            idp4a_count += 1;
                            (true, true, 1, true, true)           // IDP.4A
                        }
                        0x027 => (true, true, 1, true, true),     // IMAD.HI
                        0x030 => (true, true, 1, true, false),    // HADD2
                        0x031 => (true, true, 1, true, true),     // HFMA2
                        0x032 => (true, true, 1, true, false),    // HMUL2
                        0x100 => (true, true, 1, false, false),   // FLO
                        0x104 => (true, true, 1, false, false),   // F2F
                        0x105 => (true, true, 1, false, false),   // F2I
                        0x106 => (true, true, 1, false, false),   // I2F
                        0x108 => (true, true, 1, false, false),   // MUFU
                        _ => (false, false, 0, false, false),
                    };

                    if !known || !(1..=5).contains(&form) {
                        violations.push(format!(
                            "{}: pc=0x{pc:04x} unrecognized sm_75 opcode op12=0x{op12:03x} (op9=0x{op9:03x}, form={form})",
                            k.name
                        ));
                    } else {
                        if op9 == 0x021 && matches!(form, 4 | 5) {
                            violations.push(format!(
                                "{}: pc=0x{pc:04x} illegal FADD form={form}: use form=1 (reg) or form=2/3 (Sc)",
                                k.name
                            ));
                        }
                        if has_dst {
                            check_gpr(pc, "ALU.rd", rd, dst_w, dst_w, &mut violations);
                        }
                        if has_ra {
                            check_gpr(pc, "ALU.ra", ra, 1, 1, &mut violations);
                            if ra != RZ { reuse_legal_mask |= 0b001; }
                        }
                        let sc_w = if op9 == 0x025 { 2u8 } else { 1u8 };
                        match form {
                            1 => {
                                check_gpr(pc, "ALU.rb", rb, 1, 1, &mut violations);
                                if rb != RZ { reuse_legal_mask |= 0b010; }
                                if has_sc {
                                    check_gpr(pc, "ALU.rc", rc, sc_w, sc_w, &mut violations);
                                    if rc != RZ { reuse_legal_mask |= 0b100; }
                                }
                            }
                            2 | 3 => {
                                if op9 != 0x021 {
                                    check_gpr(pc, "ALU.rb(f2/3)", rc, 1, 1, &mut violations);
                                    if rc != RZ { reuse_legal_mask |= 0b010; }
                                }
                            }
                            4 | 5 => {
                                if has_sc {
                                    check_gpr(pc, "ALU.rc(f4/5)", rc, sc_w, sc_w, &mut violations);
                                    if rc != RZ { reuse_legal_mask |= 0b100; }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        let illegal_reuse = (reuse & 0b0111) & !reuse_legal_mask;
        if illegal_reuse != 0 {
            violations.push(format!(
                "{}: pc=0x{pc:04x} illegal .reuse=0b{reuse:03b} on op12=0x{op12:03x}",
                k.name
            ));
        }
    }

    if !saw_exit {
        violations.push(format!("{}: missing EXIT instruction", k.name));
    }
    if uses_bar && k.barriers == 0 {
        violations.push(format!("{}: uses BAR.SYNC but declares barriers=0", k.name));
    }
    if uses_smem && k.smem_bytes == 0 {
        violations.push(format!("{}: uses LDS/STS/LDSM but declares smem_bytes=0", k.name));
    }

    KernelAuditReportSm75 {
        name: k.name.clone(),
        code_bytes,
        insn_count,
        declared_regs: k.regs,
        max_gpr_used,
        barriers: k.barriers,
        smem_bytes: k.smem_bytes,
        hmma_count,
        imma_count,
        idp4a_count,
        ldsm_count,
        uniform_count,
        bra_count,
        violations,
    }
}

/// Statically audit every emitted Turing `sm_75` kernel.
pub fn audit_all_sm75_kernels() -> SuiteAuditSummarySm75 {
    let kernels = crate::kernels_sm75::all_sm75_kernels();
    let mut reports = Vec::with_capacity(kernels.len());
    let mut total_insns = 0usize;
    let mut total_code_bytes = 0usize;
    let mut total_hmma = 0usize;
    let mut total_imma = 0usize;
    let mut total_idp4a = 0usize;
    let mut total_ldsm = 0usize;
    for k in &kernels {
        let rep = audit_kernel_sm75(k);
        total_insns += rep.insn_count;
        total_code_bytes += rep.code_bytes;
        total_hmma += rep.hmma_count;
        total_imma += rep.imma_count;
        total_idp4a += rep.idp4a_count;
        total_ldsm += rep.ldsm_count;
        reports.push(rep);
    }
    SuiteAuditSummarySm75 {
        kernels_audited: reports.len(),
        total_insns,
        total_code_bytes,
        total_hmma,
        total_imma,
        total_idp4a,
        total_ldsm,
        reports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sass_sm75::{Ctrl, Sm75Asm, Src};

    #[test]
    fn test_audit_sm75_enforces_zero_reserved_gprs_and_64k_smem() {
        let mut a = Sm75Asm::new();
        a.mov(31, Src::Imm(1), Ctrl::stall(1));
        a.exit(Ctrl::stall(5));
        a.bra_self();
        let ok_k = GeneratedKernelSm75 {
            name: "top_gpr_ok_sm75".into(),
            code: a.finish(),
            regs: 32,
            barriers: 0,
            smem_bytes: 65_536,
            block_x: 32,
        };
        assert!(audit_kernel_sm75(&ok_k).ok());

        // Over-limit GPR R32 with regs=32 must fail
        let mut b = Sm75Asm::new();
        b.mov(32, Src::Imm(1), Ctrl::stall(1));
        b.exit(Ctrl::stall(5));
        b.bra_self();
        let bad_r = GeneratedKernelSm75 {
            name: "bad_gpr_sm75".into(),
            code: b.finish(),
            regs: 32,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        assert!(!audit_kernel_sm75(&bad_r).ok());

        // SMEM > 64 KiB must fail on Turing
        let bad_s = GeneratedKernelSm75 {
            smem_bytes: 65_537,
            ..ok_k.clone()
        };
        assert!(!audit_kernel_sm75(&bad_s).ok());
    }
}
