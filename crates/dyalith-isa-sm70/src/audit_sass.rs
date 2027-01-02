//! PR #33 Pillar 1: Static Volta (`GV100` / `sm_70`) SASS Bytecode Verifier (`audit-sass`).
//!
//! ## Scientific Lineage
//! - **V. M. Glushkov** (*Sintez tsifrovykh avtomatov* / Synthesis of Digital Automata, Moscow, 1962)
//!   & **A. P. Ershov** (*Programming Program for the BESM Computer*, Moscow, 1958) — formal automata
//!   and static machine-code verification invariants prior to execution.
//! - **Z. Jia, M. Maggioni, B. Staiger, & D. P. Scarpazza** (`arXiv:1804.06826`, 2018) — Volta
//!   `sm_70` microarchitecture characterization. See `FOUNDATIONS.md`.
//!
//! Decodes EVERY 128-bit Volta `sm_70` SASS instruction across ALL emitted kernels in the crate
//! (ZERO external crates, ZERO `nvdisasm`, ZERO CUDA) and statically enforces hardware invariants:
//!
//! 1. **Volta `sm_70` top-2 reserved GPR rule (`Xid 13` Out-Of-Range-Register prevention):**
//!    GV100 hardware reserves the top 2 registers of `declared_regs` (`declared_regs - 2`,
//!    `declared_regs - 1`) for Independent Thread Scheduling (ITS) convergence state.
//!    Every GPR operand — including upper lanes of 64-bit pairs (`B64`, `CS2R.64`, `IMAD.WIDE`,
//!    `HMMA.884`, `LDG.E`/`STG.E`/`RED.E` address pairs) and 128-bit quads (`B128`) — MUST satisfy
//!    `gpr <= declared_regs - 3` (i.e., `max_gpr_used + 1 <= declared_regs - 2`).
//! 2. **Vector register alignment:** 64-bit pairs must be even (`r % 2 == 0`); 128-bit quads must
//!    be 4-aligned (`r % 4 == 0`).
//! 3. **Scheduling control word (`hi[63:41]`) legality:**
//!    - Volta `TABLES_opex`: `no_yield == 1` only legal for `stall in 1..=11`.
//!    - `wr_bar`, `rd_bar` in `{0..=5, 7}` (never `6`); `wait_mask` in `0..=0x3F`.
//!    - `.reuse` (`hi[61:58]`): bit 3 never set; each set bit (`A`/`B`/`C`) MUST target an actual
//!      non-`RZ` GPR operand on a reuse-capable instruction!
//! 4. **Predicate legality:** guard predicate and `ISETP`/`FSETP` destination/accumulator predicates in `0..=7`.
//! 5. **Branch target & code bounds:** `code.len() % 128 == 0`, at least one `EXIT`, every `BRA`
//!    50-bit signed byte offset 16-byte aligned and strictly inside `[0, code.len())`.
//! 6. **SMEM & barrier bounds:** `BAR.SYNC` requires `barriers >= 1`; `LDS`/`STS` requires
//!    `smem_bytes > 0` and validates constant-base (`Ra == RZ`) offset alignment and bounds.
//! 7. **Volta `FADD` operand-form legality (`op9 = 0x021`):** GV100 hardware rejects immediate or
//!    constant-buffer operands in the `Sb` slot (`form = 4/5`, `op12 = 0x821 / 0xA21`). Only
//!    register-register (`form = 1`, `op12 = 0x221`) and `Sc` immediate/cbuf (`form = 2/3`,
//!    `op12 = 0x421 / 0x621`) encodings are legal.

use crate::gemm_sm70::GeneratedKernel;
use crate::sass_sm70::RZ;

#[derive(Debug, Clone)]
pub struct KernelAuditReport {
    pub name: String,
    pub insn_count: usize,
    pub code_bytes: usize,
    pub declared_regs: u32,
    pub max_gpr_used: Option<u8>,
    pub reg_headroom: i32,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub reuse_insns: usize,
    pub hmma_insns: usize,
    pub bra_insns: usize,
    pub violations: Vec<String>,
}

impl KernelAuditReport {
    #[inline]
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct SuiteAuditSummary {
    pub kernels_audited: usize,
    pub total_insns: usize,
    pub total_code_bytes: usize,
    pub total_reuse_insns: usize,
    pub total_hmma_insns: usize,
    pub min_reg_headroom: i32,
    pub tightest_kernel: String,
    pub reports: Vec<KernelAuditReport>,
}

impl SuiteAuditSummary {
    pub fn failed_reports(&self) -> Vec<&KernelAuditReport> {
        self.reports.iter().filter(|r| !r.ok()).collect()
    }

    pub fn is_clean(&self) -> bool {
        self.reports.iter().all(|r| r.ok())
    }
}

#[inline]
fn mem_size_regs_and_bytes(size_bits: u8) -> Result<(u8, usize, u8), String> {
    match size_bits {
        0 => Ok((1, 1, 1)),  // B8
        1 => Ok((1, 1, 1)),  // S8
        2 => Ok((1, 2, 1)),  // B16
        3 => Ok((1, 2, 1)),  // S16
        4 => Ok((1, 4, 1)),  // B32
        5 => Ok((2, 8, 2)),  // B64 (even reg pair)
        6 => Ok((4, 16, 4)), // B128 (4-aligned reg quad)
        other => Err(format!("invalid MemSize encoding {other}")),
    }
}

/// Statically audit a single Volta `sm_70` [`GeneratedKernel`].
pub fn audit_kernel(k: &GeneratedKernel) -> KernelAuditReport {
    let mut violations = Vec::new();
    let code_bytes = k.code.len();
    let insn_count = code_bytes / 16;

    if code_bytes == 0 || code_bytes % 16 != 0 {
        violations.push(format!("code_bytes={code_bytes} is empty or not 16-byte aligned"));
    }
    if code_bytes % 128 != 0 {
        violations.push(format!("code_bytes={code_bytes} is not 128-byte aligned (QMD icache pad)"));
    }
    if k.regs < 8 || k.regs > 255 {
        violations.push(format!("declared regs={} out of Volta sm_70 range [8, 255]", k.regs));
    }
    if k.smem_bytes > 98_304 {
        violations.push(format!("smem_bytes={} exceeds GV100 96 KiB SMEM limit", k.smem_bytes));
    }
    if k.barriers > 16 {
        violations.push(format!("barriers={} exceeds Volta 16-barrier limit", k.barriers));
    }

    let max_legal_gpr: i32 = (k.regs as i32) - 3; // Volta sm_70 reserves top 2 regs (regs-2, regs-1)!
    let mut max_gpr_used: Option<u8> = None;
    let mut has_exit = false;
    let mut uses_bar = false;
    let mut uses_smem = false;
    let mut reuse_insns = 0usize;
    let mut hmma_insns = 0usize;
    let mut bra_insns = 0usize;

    let mut check_gpr = |pc: usize, role: &str, base: u8, width: u8, align: u8, viols: &mut Vec<String>| {
        if base == RZ {
            return;
        }
        if align > 1 && (base % align) != 0 {
            viols.push(format!(
                "pc=0x{pc:04x}: {role} R{base} (width={width}) violates {align}-register alignment"
            ));
        }
        let hi_reg = (base as i32) + (width as i32) - 1;
        if hi_reg >= 255 {
            viols.push(format!(
                "pc=0x{pc:04x}: {role} R{base}..R{hi_reg} overflows GPR space"
            ));
            return;
        }
        let hi_u8 = hi_reg as u8;
        max_gpr_used = Some(max_gpr_used.map_or(hi_u8, |cur| cur.max(hi_u8)));
        if hi_reg > max_legal_gpr {
            viols.push(format!(
                "pc=0x{pc:04x}: {role} R{base}{} exceeds Volta sm_70 max legal GPR R{} for regs={} (top-2 reserved -> Xid 13!)",
                if width > 1 { format!("..R{hi_reg}") } else { String::new() },
                max_legal_gpr.max(0),
                k.regs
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
        let rb_raw = ((lo >> 32) & 0xFF) as u8;
        let rc_raw = (hi & 0xFF) as u8;

        // 1. Scheduling control word checks (`hi[63:41]`)
        let stall = ((hi >> 41) & 0xF) as u8;
        let no_yield = ((hi >> 45) & 1) != 0;
        let wr_bar = ((hi >> 46) & 7) as u8;
        let rd_bar = ((hi >> 49) & 7) as u8;
        let reuse = ((hi >> 58) & 0xF) as u8;

        if no_yield && (stall == 0 || stall >= 12) {
            violations.push(format!(
                "pc=0x{pc:04x}: Volta TABLES_opex violation: no_yield=1 with stall={stall} (must be 1..=11)"
            ));
        }
        if wr_bar == 6 {
            violations.push(format!("pc=0x{pc:04x}: invalid wr_bar=6 (must be 0..=5 or 7)"));
        }
        if rd_bar == 6 {
            violations.push(format!("pc=0x{pc:04x}: invalid rd_bar=6 (must be 0..=5 or 7)"));
        }
        if (reuse & 0b1000) != 0 {
            violations.push(format!("pc=0x{pc:04x}: invalid reuse bit 3 set (reuse=0x{reuse:x})"));
        }
        if reuse != 0 {
            reuse_insns += 1;
        }

        // Track which operand slots hold an actual non-RZ GPR for `.reuse` verification:
        // slot 0 = Ra (`REUSE_A`), slot 1 = Rb (`REUSE_B`), slot 2 = Rc (`REUSE_C`).
        let mut reuse_legal_mask: u8 = 0;

        match op12 {
            // --- NOP ---
            0x0918 => {}
            // --- EXIT ---
            0x094d => {
                has_exit = true;
            }
            // --- BAR.SYNC ---
            0x0b1d => {
                uses_bar = true;
            }
            // --- BRA ---
            0x0947 => {
                bra_insns += 1;
                let raw50 = ((lo >> 32) & 0xFFFF_FFFF) | ((hi & 0x3_FFFF) << 32);
                let rel = ((raw50 << 14) as i64) >> 14;
                if rel % 16 != 0 {
                    violations.push(format!("pc=0x{pc:04x}: BRA offset {rel} not 16-byte aligned"));
                }
                let target = (pc as i64) + 16 + rel;
                if target < 0 || (target as usize) >= code_bytes {
                    violations.push(format!(
                        "pc=0x{pc:04x}: BRA target 0x{target:x} out of bounds [0, 0x{code_bytes:x})"
                    ));
                }
            }
            // --- S2R ---
            0x0919 => {
                check_gpr(pc, "S2R.rd", rd, 1, 1, &mut violations);
            }
            // --- CS2R / CS2R.64 ---
            0x0805 => {
                let is_64 = ((hi >> 16) & 1) != 0;
                if is_64 {
                    check_gpr(pc, "CS2R.64.rd", rd, 2, 2, &mut violations);
                } else {
                    check_gpr(pc, "CS2R.rd", rd, 1, 1, &mut violations);
                }
            }
            // --- SHFL (both WAR 0x0389 and immediate 0x0f89) ---
            0x0389 | 0x0f89 => {
                check_gpr(pc, "SHFL.rd", rd, 1, 1, &mut violations);
                check_gpr(pc, "SHFL.ra", ra, 1, 1, &mut violations);
                if op12 == 0x0389 {
                    check_gpr(pc, "SHFL.rb", rb_raw, 1, 1, &mut violations);
                    check_gpr(pc, "SHFL.rc", rc_raw, 1, 1, &mut violations);
                }
            }
            // --- HMMA.884 ---
            0x0236 => {
                hmma_insns += 1;
                check_gpr(pc, "HMMA.rd", rd, 2, 2, &mut violations);
                check_gpr(pc, "HMMA.ra", ra, 2, 2, &mut violations);
                check_gpr(pc, "HMMA.rb", rb_raw, 2, 2, &mut violations);
                check_gpr(pc, "HMMA.rc", rc_raw, 2, 2, &mut violations);
                if ra != RZ { reuse_legal_mask |= 0b001; }
                if rb_raw != RZ { reuse_legal_mask |= 0b010; }
                if rc_raw != RZ { reuse_legal_mask |= 0b100; }
            }
            // --- LDG.E ---
            0x0381 => {
                let is_64_addr = ((hi >> 8) & 1) != 0;
                let size_bits = ((hi >> 9) & 7) as u8;
                match mem_size_regs_and_bytes(size_bits) {
                    Ok((w, _, al)) => {
                        check_gpr(pc, "LDG.rd", rd, w, al, &mut violations);
                    }
                    Err(e) => violations.push(format!("pc=0x{pc:04x}: LDG {e}")),
                }
                if is_64_addr {
                    check_gpr(pc, "LDG.addr64", ra, 2, 2, &mut violations);
                } else {
                    check_gpr(pc, "LDG.addr32", ra, 1, 1, &mut violations);
                }
                if ra != RZ { reuse_legal_mask |= 0b001; }
            }
            // --- STG.E ---
            0x0386 => {
                let is_64_addr = ((hi >> 8) & 1) != 0;
                let size_bits = ((hi >> 9) & 7) as u8;
                match mem_size_regs_and_bytes(size_bits) {
                    Ok((w, _, al)) => {
                        check_gpr(pc, "STG.data", rb_raw, w, al, &mut violations);
                    }
                    Err(e) => violations.push(format!("pc=0x{pc:04x}: STG {e}")),
                }
                if is_64_addr {
                    check_gpr(pc, "STG.addr64", ra, 2, 2, &mut violations);
                } else {
                    check_gpr(pc, "STG.addr32", ra, 1, 1, &mut violations);
                }
                if ra != RZ { reuse_legal_mask |= 0b001; }
                if rb_raw != RZ { reuse_legal_mask |= 0b010; }
            }
            // --- RED.E ---
            0x098e => {
                let is_64_addr = ((hi >> 8) & 1) != 0;
                if is_64_addr {
                    check_gpr(pc, "RED.addr64", ra, 2, 2, &mut violations);
                } else {
                    check_gpr(pc, "RED.addr32", ra, 1, 1, &mut violations);
                }
                check_gpr(pc, "RED.data", rb_raw, 1, 1, &mut violations);
                if ra != RZ { reuse_legal_mask |= 0b001; }
                if rb_raw != RZ { reuse_legal_mask |= 0b010; }
            }
            // --- LDS ---
            0x0984 => {
                uses_smem = true;
                let size_bits = ((hi >> 9) & 7) as u8;
                let raw24 = ((lo >> 40) & 0x00FF_FFFF) as u32;
                let imm24 = ((raw24 << 8) as i32) >> 8;
                match mem_size_regs_and_bytes(size_bits) {
                    Ok((w, bw, al)) => {
                        check_gpr(pc, "LDS.rd", rd, w, al, &mut violations);
                        if ra == RZ {
                            if imm24 < 0 || (imm24 as usize) + bw > (k.smem_bytes as usize) {
                                violations.push(format!(
                                    "pc=0x{pc:04x}: LDS [RZ+0x{imm24:x}] ({bw}B) out of smem_bytes={}",
                                    k.smem_bytes
                                ));
                            }
                            if (imm24 as usize) % bw != 0 {
                                violations.push(format!(
                                    "pc=0x{pc:04x}: LDS [RZ+0x{imm24:x}] misaligned for {bw}B access"
                                ));
                            }
                        }
                    }
                    Err(e) => violations.push(format!("pc=0x{pc:04x}: LDS {e}")),
                }
                check_gpr(pc, "LDS.addr", ra, 1, 1, &mut violations);
                if ra != RZ { reuse_legal_mask |= 0b001; }
            }
            // --- STS ---
            0x0388 => {
                uses_smem = true;
                let size_bits = ((hi >> 9) & 7) as u8;
                let raw24 = ((lo >> 40) & 0x00FF_FFFF) as u32;
                let imm24 = ((raw24 << 8) as i32) >> 8;
                match mem_size_regs_and_bytes(size_bits) {
                    Ok((w, bw, al)) => {
                        check_gpr(pc, "STS.data", rb_raw, w, al, &mut violations);
                        if ra == RZ {
                            if imm24 < 0 || (imm24 as usize) + bw > (k.smem_bytes as usize) {
                                violations.push(format!(
                                    "pc=0x{pc:04x}: STS [RZ+0x{imm24:x}] ({bw}B) out of smem_bytes={}",
                                    k.smem_bytes
                                ));
                            }
                            if (imm24 as usize) % bw != 0 {
                                violations.push(format!(
                                    "pc=0x{pc:04x}: STS [RZ+0x{imm24:x}] misaligned for {bw}B access"
                                ));
                            }
                        }
                    }
                    Err(e) => violations.push(format!("pc=0x{pc:04x}: STS {e}")),
                }
                check_gpr(pc, "STS.addr", ra, 1, 1, &mut violations);
                if ra != RZ { reuse_legal_mask |= 0b001; }
                if rb_raw != RZ { reuse_legal_mask |= 0b010; }
            }
            // --- Generic 3-operand Volta ALU (`emit_alu`) ---
            _ => {
                let (known, has_dst, dst_w, has_ra, has_sc) = match op9 {
                    0x002 => (true, true, 1u8, false, false),  // MOV
                    0x007 => (true, true, 1, true, false),     // SEL
                    0x008 => (true, true, 1, true, false),     // FSEL
                    0x009 => (true, true, 1, true, false),     // FMNMX
                    0x00b => (true, false, 0, true, false),    // FSETP
                    0x00c => (true, false, 0, true, false),    // ISETP
                    0x010 => (true, true, 1, true, true),      // IADD3
                    0x011 => (true, true, 1, true, true),      // LEA
                    0x012 => (true, true, 1, true, true),      // LOP3
                    0x016 => (true, true, 1, true, true),      // PRMT
                    0x019 => (true, true, 1, true, true),      // SHF
                    0x020 => (true, true, 1, true, true),      // FMUL (encodes RZ in Sc)
                    0x021 => (true, true, 1, true, false),     // FADD / FSUB
                    0x023 => (true, true, 1, true, true),      // FFMA
                    0x024 => (true, true, 1, true, true),      // IMAD
                    0x025 => (true, true, 2, true, true),      // IMAD.WIDE (64-bit even dst!)
                    0x026 => (true, true, 1, true, true),      // IDP.4A
                    0x030 => (true, true, 1, true, false),     // HADD2
                    0x031 => (true, true, 1, true, true),      // HFMA2
                    0x032 => (true, true, 1, true, false),     // HMUL2
                    0x100 => (true, true, 1, false, false),    // FLO
                    0x104 => (true, true, 1, false, false),    // F2F
                    0x105 => (true, true, 1, false, false),    // F2I
                    0x106 => (true, true, 1, false, false),    // I2F
                    0x108 => (true, true, 1, false, false),    // MUFU
                    _ => (false, false, 0, false, false),
                };

                if !known || !(1..=5).contains(&form) {
                    violations.push(format!(
                        "pc=0x{pc:04x}: unrecognized Volta sm_70 opcode op12=0x{op12:03x} (op9=0x{op9:03x}, form={form})"
                    ));
                } else {
                    if op9 == 0x021 && matches!(form, 4 | 5) {
                        violations.push(format!(
                            "pc=0x{pc:04x}: illegal Volta sm_70 FADD form={form} (op12=0x{op12:03x}): GV100 rejects Imm/Cbuf in Sb; use form=1 (reg-reg) or form=2/3 (Sc)"
                        ));
                    }
                    if has_dst {
                        let al = if dst_w == 2 { 2 } else { 1 };
                        check_gpr(pc, "ALU.rd", rd, dst_w, al, &mut violations);
                    }
                    if has_ra {
                        check_gpr(pc, "ALU.ra", ra, 1, 1, &mut violations);
                        if ra != RZ {
                            reuse_legal_mask |= 0b001;
                        }
                    }
                    let sc_w = if op9 == 0x025 { 2u8 } else { 1u8 };
                    let sc_al = if op9 == 0x025 { 2u8 } else { 1u8 };
                    match form {
                        1 => {
                            // src1 = rb_raw (GPR), src2 = rc_raw (GPR if has_sc)
                            check_gpr(pc, "ALU.rb", rb_raw, 1, 1, &mut violations);
                            if rb_raw != RZ {
                                reuse_legal_mask |= 0b010;
                            }
                            if has_sc {
                                check_gpr(pc, "ALU.rc", rc_raw, sc_w, sc_al, &mut violations);
                                if rc_raw != RZ {
                                    reuse_legal_mask |= 0b100;
                                }
                            }
                        }
                        2 | 3 => {
                            // On Volta `FADD` (op9 = 0x021), form=2/3 encodes `Ra + Sc` directly
                            // with no GPR in `Rb` (`hi[7:0]` is unused). Other ops encode `src1` in `rc_raw`.
                            if op9 != 0x021 {
                                // src1 = rc_raw (GPR), src2 = Imm / Cbuf
                                check_gpr(pc, "ALU.rb(f2/3)", rc_raw, 1, 1, &mut violations);
                                if rc_raw != RZ {
                                    reuse_legal_mask |= 0b010;
                                }
                            }
                        }
                        4 | 5 => {
                            // src1 = Imm / Cbuf, src2 = rc_raw (GPR if has_sc)
                            if has_sc {
                                check_gpr(pc, "ALU.rc(f4/5)", rc_raw, sc_w, sc_al, &mut violations);
                                if rc_raw != RZ {
                                    reuse_legal_mask |= 0b100;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Verify every `.reuse` bit targets a valid non-RZ GPR slot!
        let illegal_reuse = (reuse & 0b0111) & !reuse_legal_mask;
        if illegal_reuse != 0 {
            violations.push(format!(
                "pc=0x{pc:04x}: illegal .reuse=0b{reuse:03b} on op12=0x{op12:03x} (legal GPR mask=0b{reuse_legal_mask:03b})"
            ));
        }
    }

    if !has_exit {
        violations.push("kernel contains no EXIT instruction".to_string());
    }
    if uses_bar && k.barriers == 0 {
        violations.push("kernel executes BAR.SYNC but declares barriers=0".to_string());
    }
    if uses_smem && k.smem_bytes == 0 {
        violations.push("kernel executes LDS/STS but declares smem_bytes=0".to_string());
    }

    let reg_headroom = match max_gpr_used {
        Some(m) => max_legal_gpr - (m as i32),
        None => max_legal_gpr,
    };

    KernelAuditReport {
        name: k.name.clone(),
        insn_count,
        code_bytes,
        declared_regs: k.regs,
        max_gpr_used,
        reg_headroom,
        barriers: k.barriers,
        smem_bytes: k.smem_bytes,
        reuse_insns,
        hmma_insns,
        bra_insns,
        violations,
    }
}

/// Instantiate EVERY emitted Volta `sm_70` kernel across all kernel emitter modules in this crate!
pub fn collect_all_sm70_kernels() -> Vec<GeneratedKernel> {
    use crate::{
        dflash_verify_sm70, exact_moe_sm70, fp8_sm70, fused_qwen_sm70, gemm_ns_sm70, gemm_sm70,
        gemm_v3_sm70, gemv_ternary_sm70, iq2xxs_sm70, iq_gemv_sm70, mla_sm70, mxfp4_sm70,
        ops_sm70, pack_sm70, qwen35_dp4a_sm70, qwen35_fused_sm70, qwen35_prefill_sm70,
        qwen35_sm70, qwen35_turbo_sm70, sass_hmma, sealkv_sm70, ternary_sm70,
    };
    use gemm_sm70::SassGemmMode;
    use gemm_v3_sm70::Warp64Tile;
    use ops_sm70::SplitKOut;

    let mut ks: Vec<GeneratedKernel> = Vec::with_capacity(180);

    // 1. `sass_hmma.rs`
    ks.push(GeneratedKernel {
        name: "sass_hmma_16x16x16_sm70".to_string(),
        code: sass_hmma::emit_hmma_16x16x16_sm70(),
        regs: 32,
        barriers: 0,
        smem_bytes: 0,
        block_x: 32,
    });

    // 2. `ops_sm70.rs` (ALL 52+ emitters across parameter variants!)
    ks.push(ops_sm70::emit_rmsnorm_bf16w_to_f16_sm70(false));
    ks.push(ops_sm70::emit_rmsnorm_bf16w_to_f16_sm70(true));
    ks.push(ops_sm70::emit_rmsnorm_strided_f32_to_f16_sm70());
    ks.push(ops_sm70::emit_rope_inplace_f16_sm70());
    ks.push(ops_sm70::emit_q_f32_to_f16_rope_sm70());
    for m in [1u32, 6] {
        ks.push(ops_sm70::emit_bf16_gemv_sm70(m));
    }
    ks.push(ops_sm70::emit_hc_pre_f32_sm70());
    ks.push(ops_sm70::emit_hc_post_f32_sm70());
    ks.push(ops_sm70::emit_hc_post_bf16_sm70());
    ks.push(ops_sm70::emit_f32_to_f16_sm70());
    ks.push(ops_sm70::emit_f32_scaled_to_f16_sm70());
    ks.push(ops_sm70::emit_f32_add_inplace_sm70());
    ks.push(ops_sm70::emit_swiglu_clamp_f32_to_f16_sm70());
    ks.push(ops_sm70::emit_swiglu_clamp_interleaved_f32_to_f16_sm70());
    ks.push(ops_sm70::emit_hc_mixes_f32_sm70());
    ks.push(ops_sm70::emit_moe_gate_topk_sm70());
    ks.push(ops_sm70::emit_indexer_score_sm70());
    ks.push(ops_sm70::emit_compress_pool2_sm70());
    ks.push(ops_sm70::emit_engram_gate_add_sm70());
    ks.push(ops_sm70::emit_argmax_rows_f32_sm70());
    ks.push(ops_sm70::emit_markov_gemv_top2_sm70());
    ks.push(ops_sm70::emit_hc_mixes_proj_sm70());
    ks.push(ops_sm70::emit_hc_mixes_proj_m6_sm70());
    ks.push(ops_sm70::emit_hc_mixes_proj_wide_sm70());
    ks.push(ops_sm70::emit_hc_mixes_sinkhorn_sm70());
    ks.push(ops_sm70::emit_hc_mixes_proj_s32_sm70());
    ks.push(ops_sm70::emit_hc_mixes_proj_m6_s32_sm70());
    ks.push(ops_sm70::emit_hc_mixes_sinkhorn_s32_sm70());
    ks.push(ops_sm70::emit_kv_scatter_ring_sm70());
    ks.push(ops_sm70::emit_moe_reduce_add_f32_sm70());
    ks.push(ops_sm70::emit_moe_reduce_add_bf16_sm70());
    ks.push(ops_sm70::emit_copy_2d_u32_sm70());
    ks.push(ops_sm70::emit_copy_f32_vec4_sm70());
    ks.push(ops_sm70::emit_gather_rows_f16_sm70());
    ks.push(ops_sm70::emit_scatter_add_weighted_f32_sm70());
    ks.push(ops_sm70::emit_block_max_64_f32_sm70());
    ks.push(ops_sm70::emit_bf16_hmma_64x64x32_sm70());
    ks.push(ops_sm70::emit_f32_to_bf16_pack_sm70());
    ks.push(ops_sm70::emit_bf16_to_f32_unpack_sm70());
    ks.push(ops_sm70::emit_bf16_broadcast_hc4_sm70());
    ks.push(ops_sm70::emit_splitk_reduce_sm70(SplitKOut::F32));
    ks.push(ops_sm70::emit_splitk_reduce_sm70(SplitKOut::F16));
    ks.push(ops_sm70::emit_splitk_reduce_sm70(SplitKOut::BF16));
    ks.push(ops_sm70::emit_bf16_hmma_16x32x64_sm70(false));
    ks.push(ops_sm70::emit_bf16_hmma_16x32x64_sm70(true));
    for n in 1u8..=3 {
        ks.push(ops_sm70::emit_p2p_bf16_push_sm70(n));
    }
    for n in [2u8, 4] {
        ks.push(ops_sm70::emit_p2p_bf16_reduce_sm70(n));
    }
    ks.push(ops_sm70::emit_hc_pre_rmsnorm_f16_sm70());
    ks.push(ops_sm70::emit_hc_pre_rmsnorm_f16_fast_sm70());
    ks.push(ops_sm70::emit_splitk_reduce_rmsnorm_f16_sm70());
    ks.push(ops_sm70::emit_splitk_reduce_rmsnorm_f16_fast_sm70());
    ks.push(ops_sm70::emit_splitk_rms_kv_rope_ring_sm70());
    ks.push(ops_sm70::emit_splitk_reduce_gate_topk_sm70());
    ks.push(ops_sm70::emit_splitk_reduce_swiglu_f16_sm70());
    ks.push(ops_sm70::emit_topk512_f32_rows_sm70());
    ks.push(ops_sm70::emit_vocab_shard_topk64_lse_sm70());
    ks.push(ops_sm70::emit_fp16_to_fp4_e4m3_kv_sm70());
    ks.push(ops_sm70::emit_fp16_to_mxfp4_ik_sm70());
    ks.push(ops_sm70::emit_gpu_route_pack_exact_sm70());
    ks.push(ops_sm70::emit_gpu_route_pack_iq2_sm70());
    ks.push(ops_sm70::emit_gpu_ar_f32_reduce4_sm70());
    ks.push(ops_sm70::emit_globaltimer_stamp_sm70());
    ks.push(ops_sm70::emit_gpu_ar_sem_poll_sm70());

    // 3. `fp8_sm70.rs`
    for m in [1u32, 2, 4, 6, 8] {
        ks.push(fp8_sm70::emit_fp8_gemv_sm70(m));
        if m <= 6 {
            ks.push(fp8_sm70::emit_fp8_gemv_strided_sm70(m));
        }
    }
    ks.push(fp8_sm70::emit_fp8_hmma_64x64x32_sm70());
    ks.push(fp8_sm70::emit_fp8_hmma_128x64x32_sm70());
    ks.push(fp8_sm70::emit_fp8_hmma_128x128x32_sm70());
    for st in [false, true] {
        for sk in [false, true] {
            ks.push(fp8_sm70::emit_fp8_hmma_16x32x32_sm70(st, sk));
            ks.push(fp8_sm70::emit_fp8_hmma_16x32x128_sm70(st, sk));
            for om in 0u8..=2 {
                if !(sk && om != 0) {
                    ks.push(fp8_sm70::emit_fp8_hmma_16x16x128_sm70(st, sk, om));
                }
            }
        }
    }

    // 4. `mxfp4_sm70.rs`
    for m in [1u32, 2, 4, 6, 8] {
        ks.push(mxfp4_sm70::emit_mxfp4_gemv_sm70(m));
    }
    for m in [1u32, 6] {
        ks.push(mxfp4_sm70::emit_mxfp4_moe_swiglu_gemv_sm70(m));
        ks.push(mxfp4_sm70::emit_mxfp4_moe_down_gemv_sm70(m));
        ks.push(mxfp4_sm70::emit_mxfp4_moe_down_add_gemv_sm70(m));
    }
    for g in 1u32..=6 {
        ks.push(mxfp4_sm70::emit_mxfp4_moe_swiglu_indirect_sm70(g));
        ks.push(mxfp4_sm70::emit_mxfp4_moe_down_indirect_sm70(g));
        ks.push(mxfp4_sm70::emit_q2_dspark_moe_swiglu_indirect_sm70(g));
        ks.push(mxfp4_sm70::emit_q2_dspark_moe_down_indirect_sm70(g));
    }
    ks.push(mxfp4_sm70::emit_mxfp4_hmma_64x64x32_sm70());
    ks.push(mxfp4_sm70::emit_mxfp4_hmma_128x64x32_sm70());
    ks.push(mxfp4_sm70::emit_mxfp4_hmma_128x128x32_sm70());
    ks.push(mxfp4_sm70::emit_mxfp4_hmma_16x32x64_ind_swiglu_sm70());
    ks.push(mxfp4_sm70::emit_mxfp4_hmma_16x32x64_ind_down_sm70());
    ks.push(mxfp4_sm70::emit_indexer_score_mxfp4_hmma_sm70());
    ks.push(mxfp4_sm70::emit_indexer_score_mxfp4_hmma_pruned_sm70());
    ks.push(mxfp4_sm70::emit_ik_mxfp4_build_block_env_sm70());
    ks.push(mxfp4_sm70::emit_indexer_stage1_block_bound_sm70());
    ks.push(mxfp4_sm70::emit_indexer_score_fp16_hmma_sm70());
    ks.push(mxfp4_sm70::emit_indexer_score_fp16_hmma_32h_sm70());

    // 5. `exact_moe_sm70.rs`
    ks.push(exact_moe_sm70::emit_hmma884_fasi_higham_probe_sm70());
    ks.push(exact_moe_sm70::emit_act_split_planes12_sm70(false));
    ks.push(exact_moe_sm70::emit_act_split_planes12_sm70(true));
    ks.push(exact_moe_sm70::emit_mxfp4_exact_hmma_8x32x64_swiglu_sm70());
    ks.push(exact_moe_sm70::emit_mxfp4_exact_hmma_8x32x64_down_sm70());
    ks.push(exact_moe_sm70::emit_exact_moe_epilogue_sm70(false));
    ks.push(exact_moe_sm70::emit_exact_moe_epilogue_sm70(true));
    ks.push(exact_moe_sm70::emit_moe_reduce_binned32_sm70());
    ks.push(exact_moe_sm70::emit_act_split_planes4_sm70(false));
    ks.push(exact_moe_sm70::emit_act_split_planes4_sm70(true));
    ks.push(exact_moe_sm70::emit_act_split_planes4_i8_sm70(false));
    ks.push(exact_moe_sm70::emit_act_split_planes4_i8_sm70(true));
    ks.push(exact_moe_sm70::emit_mxfp4_exact_hmma_p4_2bit_sm70(true));
    ks.push(exact_moe_sm70::emit_mxfp4_exact_hmma_p4_2bit_sm70(false));
    ks.push(exact_moe_sm70::emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(true));
    ks.push(exact_moe_sm70::emit_mxfp4_exact_hmma_p4_2bit_hmma_layout_sm70(false));
    ks.push(exact_moe_sm70::emit_exact_moe_p4_swiglu_sm70());
    ks.push(exact_moe_sm70::emit_exact_moe_p4_dn_reduce_binned16_sm70());
    ks.push(exact_moe_sm70::emit_exact_moe_p4_dn_reduce_binned16_hmma_sm70());
    ks.push(exact_moe_sm70::emit_exact_moe_p4_dn_reduce_f32_add_hmma_sm70());
    for is_w13 in [true, false] {
        for g_max in [1usize, 2, 4] {
            ks.push(exact_moe_sm70::emit_exmoe_idp4a_sm70(is_w13, g_max));
        }
    }
    ks.push(exact_moe_sm70::emit_unpack_hmma16_to_rowmajor_sm70());
    ks.push(exact_moe_sm70::emit_unpack_s2bit_to_u8_sm70());
    ks.push(exact_moe_sm70::emit_patch_rare_blocks_mxfp4_sm70());
    ks.push(exact_moe_sm70::emit_gpu_ar_binned16_stage1_sm70());
    ks.push(exact_moe_sm70::emit_gpu_ar_binned16_stage2_sm70(true));
    ks.push(exact_moe_sm70::emit_gpu_ar_binned16_stage2_sm70(false));
    ks.push(exact_moe_sm70::emit_bfp64_encode_from_binned16_sm70());
    ks.push(exact_moe_sm70::emit_gpu_ar_bfp64_early_stage1_sm70());
    ks.push(exact_moe_sm70::emit_gpu_ar_bfp64_finalize_sm70(true));
    ks.push(exact_moe_sm70::emit_gpu_ar_bfp64_finalize_sm70(false));

    // 6. `mla_sm70.rs`
    for sk in [false, true] {
        ks.push(mla_sm70::emit_mla_sparse_attn_sm70(sk));
        ks.push(mla_sm70::emit_mla_sparse_attn_fp4_sm70(sk));
    }
    ks.push(mla_sm70::emit_mla_split_merge_sm70());
    ks.push(mla_sm70::emit_mla_prefill_hmma_sm70());
    ks.push(mla_sm70::emit_mla_split_hmma_sm70());
    ks.push(mla_sm70::emit_mla_prefill_hmma_fp4_sm70());
    ks.push(mla_sm70::emit_mla_split_hmma_fp4_sm70());

    // 7. `iq2xxs_sm70.rs`
    ks.push(iq2xxs_sm70::emit_iq2xxs_moe_swiglu_m1_sm70());
    ks.push(iq2xxs_sm70::emit_iq2xxs_moe_down_add_m1_sm70());
    for g in 1u32..=6 {
        ks.push(iq2xxs_sm70::emit_iq2xxs_moe_swiglu_ind_sm70(g));
        ks.push(iq2xxs_sm70::emit_iq2xxs_moe_down_ind_sm70(g));
    }
    ks.push(iq2xxs_sm70::emit_iq2xxs_moe_swiglu_hmma16_sm70());
    ks.push(iq2xxs_sm70::emit_iq2xxs_moe_down_hmma16_sm70());
    ks.push(iq2xxs_sm70::emit_iq2xxs_hmma_64x64x32_sm70());
    ks.push(iq2xxs_sm70::emit_iq2xxs_hmma_128x128x32_sm70());
    ks.push(iq2xxs_sm70::emit_iq2xxs_hmma_128x64x32_sm70());

    // 7b. `iq_gemv_sm70.rs` (Unsloth IQ4_NL & IQ4_XS pure-register PRMT LUT decode GEMV)
    ks.push(iq_gemv_sm70::emit_iq4_nl_gemv_sm70());
    ks.push(iq_gemv_sm70::emit_iq4_xs_gemv_sm70());

    // 7c. `fused_qwen_sm70.rs` (CMU MPK / MegaKernel fused Qwen3.5 / K8V4 blocks)
    ks.push(fused_qwen_sm70::emit_rmsnorm_add_residual_f32_sm70());
    ks.push(fused_qwen_sm70::emit_fused_qkv_split_f32_sm70());
    ks.push(fused_qwen_sm70::emit_fused_conv1d_silu_k4_f32_sm70());
    ks.push(fused_qwen_sm70::emit_k8_append_f32_sm70());

    // 8. `gemm_sm70.rs`, `gemm_v3_sm70.rs`, `gemm_ns_sm70.rs`
    for mode in [SassGemmMode::Nt, SassGemmMode::Nn, SassGemmMode::Tn] {
        ks.push(gemm_sm70::emit_gemm_128x128x32_sm70(mode));
        ks.push(gemm_v3_sm70::emit_gemm_64x64warp_sm70(Warp64Tile::Tile128x128, mode, 3, 2));
        ks.push(gemm_v3_sm70::emit_gemm_64x64warp_sm70(Warp64Tile::Tile128x256, mode, 3, 2));
        ks.push(gemm_ns_sm70::emit_gemm_streamk_128x128x32_sm70(mode, 2));
    }
    ks.push(gemm_ns_sm70::emit_scale_tiles_sm70());

    // 9. `ternary_sm70.rs`, `gemv_ternary_sm70.rs`, `pack_sm70.rs`
    ks.push(ternary_sm70::emit_ternary_gemm_128x128x32_sm70(3, 2));
    for bm in [16u32, 32, 64] {
        ks.push(ternary_sm70::emit_ternary_gemm_small_m_sm70(bm, 2));
    }
    for mb in [1u32, 2, 4, 8] {
        ks.push(gemv_ternary_sm70::emit_ternary_gemv_sm70(mb));
    }
    ks.push(pack_sm70::emit_absmean_reduce_sm70());
    ks.push(pack_sm70::emit_pack_f32_to_ternary2b_dual_sm70());

    // 10. `qwen35_sm70.rs` (20 Volta Qwen3.5 hybrid DeltaNet/GQA/TP kernels)
    ks.extend(qwen35_sm70::all_sm70_qwen35_kernels());

    // 11. `qwen35_turbo_sm70.rs` (25 Volta HBM2-saturated 2-row/warp + fused SwiGLU + native sub-4-bit kernels)
    ks.extend(qwen35_turbo_sm70::all_sm70_qwen35_turbo_kernels());
    // 12. `qwen35_dp4a_sm70.rs` (17 Volta Q8_1 + IDP.4A.S8.S8 turbo GEMV & fused SwiGLU kernels)
    ks.extend(qwen35_dp4a_sm70::all_sm70_qwen35_dp4a_kernels());
    // 13. `qwen35_fused_sm70.rs` (12 Volta Task 2B fused Add/AR+RMSNorm+Q8, RMSNormGated+Q8, GQA-Fuse kernels)
    ks.extend(qwen35_fused_sm70::all_sm70_qwen35_fused_kernels());
    // 14. `qwen35_prefill_sm70.rs` (17 Volta Task 2C Tensor-Core prefill dequant + multi-token kernels)
    ks.extend(qwen35_prefill_sm70::all_sm70_qwen35_prefill_kernels());
    // 15. `qwen35moe_sm70.rs` (25 Volta Qwen3.5-MoE / Qwen4Exp MoE + HC + PLE + GPU-AR kernels)
    ks.extend(crate::qwen35moe_sm70::all_sm70_qwen35moe_kernels());
    // 16. `dense_gqa_sm70.rs` (6 Volta Dense GQA / Qwen3-MoE RoPE + FlashDecode kernels)
    ks.extend(crate::dense_gqa_sm70::all_sm70_dense_gqa_kernels());
    // 17. `dflash_verify_sm70.rs` (B=8 single-read verify GEMMs + batched BAR1 AllReduce)
    ks.extend(dflash_verify_sm70::all_sm70_dflash_verify_kernels());
    // 18. `sealkv_sm70.rs` (SealKV int4_bms online append + d=256 decode attention)
    ks.extend(sealkv_sm70::all_sm70_sealkv_kernels());
    // 19. `exl3_sm70.rs` (EXL3 trellis GEMV + mixed-bitrate bundle router + FWHT-128 scale)
    ks.extend(crate::exl3_sm70::all_sm70_exl3_kernels());
    // 20. `frost_l2_sm70.rs` (FROST F4G32 sign-bit dual-codebook GEMV + Split-K INT8 decode)
    ks.extend(crate::frost_l2_sm70::all_sm70_frost_l2_kernels());

    // 16. `ds4_turbo_sm70.rs` (9 DS4 Turbo single-pass RMSNorm / Add / AR4 / HC-Post-Pre-RMSNorm kernels)
    ks.extend(crate::ds4_turbo_sm70::all_sm70_ds4_turbo_kernels());

    ks
}

/// Audit EVERY emitted Volta `sm_70` kernel in the crate and return a full summary!
pub fn audit_all_sm70_kernels() -> SuiteAuditSummary {
    let kernels = collect_all_sm70_kernels();
    let mut reports = Vec::with_capacity(kernels.len());
    let mut total_insns = 0usize;
    let mut total_code_bytes = 0usize;
    let mut total_reuse_insns = 0usize;
    let mut total_hmma_insns = 0usize;
    let mut min_reg_headroom = i32::MAX;
    let mut tightest_kernel = String::new();

    for k in &kernels {
        let rep = audit_kernel(k);
        total_insns += rep.insn_count;
        total_code_bytes += rep.code_bytes;
        total_reuse_insns += rep.reuse_insns;
        total_hmma_insns += rep.hmma_insns;
        if rep.reg_headroom < min_reg_headroom {
            min_reg_headroom = rep.reg_headroom;
            tightest_kernel = format!(
                "{} (max=R{}, regs={})",
                rep.name,
                rep.max_gpr_used.unwrap_or(0),
                rep.declared_regs
            );
        }
        reports.push(rep);
    }

    SuiteAuditSummary {
        kernels_audited: reports.len(),
        total_insns,
        total_code_bytes,
        total_reuse_insns,
        total_hmma_insns,
        min_reg_headroom,
        tightest_kernel,
        reports,
    }
}

/// CLI entrypoint for `--audit-sass`: verifies every emitted Volta `sm_70` kernel and prints the report.
pub fn run_audit_sass_cli() -> Result<(), String> {
    let summary = audit_all_sm70_kernels();
    println!(
        "=== VOLTA sm_70 STATIC SASS AUDITOR (--audit-sass, ZERO CUDA / ZERO nvdisasm) ==="
    );
    println!(
        "  Kernels audited : {}\n  Instructions    : {} ({:.1} KiB raw sm_70 SASS)\n  HMMA.884 insns  : {}\n  .reuse insns    : {}\n  Min GPR headroom: {} (tightest: {})",
        summary.kernels_audited,
        summary.total_insns,
        (summary.total_code_bytes as f64) / 1024.0,
        summary.total_hmma_insns,
        summary.total_reuse_insns,
        summary.min_reg_headroom,
        summary.tightest_kernel,
    );
    let failed = summary.failed_reports();
    if failed.is_empty() {
        println!(
            "  PASS: 0 violations across all {} kernels (Volta sm_70 top-2 reserved GPR rule, vector alignment, TABLES_opex, .reuse, BRA bounds, SMEM/BAR all verified!).",
            summary.kernels_audited
        );
        Ok(())
    } else {
        for r in &failed {
            eprintln!("  [FAIL] {} (regs={}, max_gpr={:?}):", r.name, r.declared_regs, r.max_gpr_used);
            for v in r.violations.iter().take(8) {
                eprintln!("    - {v}");
            }
            if r.violations.len() > 8 {
                eprintln!("    ... (+{} more violations)", r.violations.len() - 8);
            }
        }
        Err(format!(
            "audit-sass FAILED: {}/{} kernels have SASS hardware violations!",
            failed.len(),
            summary.kernels_audited
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sass_sm70::{Ctrl, MemSize, Sm70Asm, Src};

    #[test]
    fn test_audit_sass_catches_volta_top2_reserved_gpr_xid13_bug() {
        // Reproduces the exact PR #32 [32E] GV100 Xid 13 bug (`MOV R46, imm` under `regs=48`!):
        let mut a = Sm70Asm::new();
        a.mov(46, Src::Imm(0xC2F0_0000), Ctrl::stall(1));
        a.exit(Ctrl::stall(5));
        a.bra_self();
        let bad = GeneratedKernel {
            name: "synthetic_xid13_r46_under_regs48".to_string(),
            code: a.finish(),
            regs: 48,
            barriers: 0,
            smem_bytes: 0,
            block_x: 256,
        };
        let rep = audit_kernel(&bad);
        assert!(!rep.ok(), "audit_kernel MUST reject R46 under regs=48 (top-2 reserved Xid 13!)");
        assert!(
            rep.violations.iter().any(|v| v.contains("Xid 13")),
            "expected Xid 13 top-2 reserved GPR violation, got: {:?}",
            rep.violations
        );
        assert_eq!(rep.reg_headroom, -1);

        // Also catches vector pair upper lane crossing regs-2 (`STG.E.64` using R44..R45 OK vs `LDG.E.128` R44..R47 BAD!):
        let mut b = Sm70Asm::new();
        b.ldg_e(MemSize::B128, 44, 0, 0, Ctrl::stall(5).with_wr(0));
        b.exit(Ctrl::stall(5));
        b.bra_self();
        let bad_vec = GeneratedKernel {
            name: "synthetic_vec128_r44_under_regs48".to_string(),
            code: b.finish(),
            regs: 48,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        assert!(!audit_kernel(&bad_vec).ok(), "LDG.E.128 R44..R47 under regs=48 MUST fail");
    }

    #[test]
    fn test_audit_sass_catches_illegal_reuse_hint() {
        let mut a = Sm70Asm::new();
        // Illegal: `REUSE_B` on an Immediate operand (`Src::Imm`)!
        a.iadd3(0, 1, Src::Imm(42), Src::Reg(RZ), None, Ctrl::stall(1).reuse_b());
        a.exit(Ctrl::stall(5));
        a.bra_self();
        let bad = GeneratedKernel {
            name: "synthetic_bad_reuse_imm".to_string(),
            code: a.finish(),
            regs: 16,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        let rep = audit_kernel(&bad);
        assert!(!rep.ok(), "audit_kernel MUST reject .reuse on non-GPR Immediate slot!");
        assert!(rep.violations.iter().any(|v| v.contains("illegal .reuse")));
    }

    #[test]
    fn test_audit_sass_catches_illegal_fadd_sb_forms() {
        // form=4 (op12=0x821): Imm in Sb is invalid on GV100.
        let mut a_imm = Sm70Asm::new();
        a_imm.fadd(0, 1, Src::Imm(0x3F80_0000), Ctrl::stall(6));
        a_imm.exit(Ctrl::stall(5));
        a_imm.bra_self();
        let bad_imm = GeneratedKernel {
            name: "synthetic_fadd_form4_imm_sb".to_string(),
            code: a_imm.finish(),
            regs: 16,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        let rep_imm = audit_kernel(&bad_imm);
        assert!(!rep_imm.ok(), "audit_kernel MUST reject FADD form=4 (0x821)");
        assert!(
            rep_imm.violations.iter().any(|v| v.contains("FADD form=4") && v.contains("0x821")),
            "unexpected violations: {:?}",
            rep_imm.violations
        );

        // form=5 (op12=0xA21): Cbuf in Sb is invalid on GV100.
        let mut a_cbuf = Sm70Asm::new();
        a_cbuf.fadd(0, 1, Src::Cbuf(0, 0x160), Ctrl::stall(6));
        a_cbuf.exit(Ctrl::stall(5));
        a_cbuf.bra_self();
        let bad_cbuf = GeneratedKernel {
            name: "synthetic_fadd_form5_cbuf_sb".to_string(),
            code: a_cbuf.finish(),
            regs: 16,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        let rep_cbuf = audit_kernel(&bad_cbuf);
        assert!(!rep_cbuf.ok(), "audit_kernel MUST reject FADD form=5 (0xa21)");
        assert!(
            rep_cbuf.violations.iter().any(|v| v.contains("FADD form=5") && v.contains("0xa21")),
            "unexpected violations: {:?}",
            rep_cbuf.violations
        );

        // fadd_mod with Imm in Sb (form=4, op12=0x821) MUST also be rejected.
        let mut a_mod = Sm70Asm::new();
        a_mod.fadd_mod(0, 1, true, false, Src::Imm(0x3F80_0000), Ctrl::stall(6));
        a_mod.exit(Ctrl::stall(5));
        a_mod.bra_self();
        let bad_mod = GeneratedKernel {
            name: "synthetic_fadd_mod_form4".to_string(),
            code: a_mod.finish(),
            regs: 16,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        assert!(!audit_kernel(&bad_mod).ok());

        // form=1 (op12=0x221): reg-reg FADD is legal.
        let mut a_reg = Sm70Asm::new();
        a_reg.fadd(0, 1, Src::Reg(2), Ctrl::stall(6));
        a_reg.exit(Ctrl::stall(5));
        a_reg.bra_self();
        let ok_reg = GeneratedKernel {
            name: "synthetic_fadd_form1_reg".to_string(),
            code: a_reg.finish(),
            regs: 16,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        assert!(audit_kernel(&ok_reg).ok(), "{:?}", audit_kernel(&ok_reg).violations);

        // form=2 (op12=0x421) and form=3 (op12=0x621): Imm/Cbuf in Sc are legal on GV100.
        let mut a_sc = Sm70Asm::new();
        let lo_f2: u64 = 0x021 | (2u64 << 9) | (7u64 << 12) | (0u64 << 16) | (1u64 << 24) | (0x3F80_0000u64 << 32);
        let lo_f3: u64 = 0x021 | (3u64 << 9) | (7u64 << 12) | (0u64 << 16) | (1u64 << 24) | (0x0160u64 << 38);
        a_sc.emit_raw(lo_f2, Ctrl::stall(6).encode_hi());
        a_sc.emit_raw(lo_f3, Ctrl::stall(6).encode_hi());
        a_sc.exit(Ctrl::stall(5));
        a_sc.bra_self();
        let ok_sc = GeneratedKernel {
            name: "synthetic_fadd_form2_form3_sc".to_string(),
            code: a_sc.finish(),
            regs: 16,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        assert!(audit_kernel(&ok_sc).ok(), "{:?}", audit_kernel(&ok_sc).violations);

        // form=2 with .reuse_b() MUST fail because FADD form=2 has no GPR in Rb.
        let mut a_sc_reuse = Sm70Asm::new();
        a_sc_reuse.emit_raw(lo_f2, Ctrl::stall(6).reuse_b().encode_hi());
        a_sc_reuse.exit(Ctrl::stall(5));
        a_sc_reuse.bra_self();
        let bad_sc_reuse = GeneratedKernel {
            name: "synthetic_fadd_form2_bad_reuse_b".to_string(),
            code: a_sc_reuse.finish(),
            regs: 16,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        assert!(
            audit_kernel(&bad_sc_reuse)
                .violations
                .iter()
                .any(|v| v.contains("illegal .reuse"))
        );
    }

    #[test]
    fn test_audit_all_sm70_kernels_clean() {
        let summary = audit_all_sm70_kernels();
        assert!(
            summary.kernels_audited >= 140,
            "expected >= 140 audited sm_70 kernels, got {}",
            summary.kernels_audited
        );
        if !summary.is_clean() {
            let mut msg = String::new();
            for r in summary.failed_reports() {
                msg.push_str(&format!(
                    "\n  [FAIL] {} (regs={}, max=R{:?}): {:?}",
                    r.name, r.declared_regs, r.max_gpr_used, &r.violations[..r.violations.len().min(4)]
                ));
            }
            panic!("audit_all_sm70_kernels found violations:{msg}");
        }
    }
}
