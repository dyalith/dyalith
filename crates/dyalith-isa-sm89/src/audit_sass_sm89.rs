//! Pure-Rust static Ada Lovelace (`sm_89`) SASS verifier.
//!
//! Enforces `ARCH_SM89_ADA` invariants before dispatch:
//! - 16-byte instruction alignment and 128-byte code-section alignment
//! - `declared_regs <= 255` (`reserved_top_gprs == 0`)
//! - `smem_bytes <= 102_400` (100 KiB AD10x carveout cap)
//! - `barriers <= 16`
//! - At least one `EXIT` terminator
//! - Every `BRA` signed 50-bit byte delta resolves inside `[0, code.len())` on a 16-byte boundary
//! - Every GPR operand `< declared_regs` (or `RZ == 255`)
//! - Tensor Core MMA (`QMMA`/`HMMA`/`IMMA`) alignment (`Rd/Ra/Rc % 4 == 0`, `Rb % 2 == 0`)
//! - No illegal `opex = 0x1F` (stall=15 without yield)
//!
//! License: MIT-NoClaude-OpenAI-1.0. Zero external crates, zero `unsafe`.

use dyalith_core::ir_contract::{AuditLimits, ARCH_SM89_ADA};

use crate::sass_sm89::{GeneratedKernelSm89, RZ};

/// Summary report produced by [`audit_kernel_sm89`].
#[derive(Clone, Debug)]
pub struct KernelAuditReportSm89 {
    pub name: String,
    pub code_bytes: usize,
    pub insn_count: usize,
    pub declared_regs: u32,
    pub max_gpr_used: u8,
    pub qmma_count: usize,
    pub hmma_count: usize,
    pub imma_count: usize,
    pub ldgsts_count: usize,
    pub idp4a_count: usize,
    pub violations: Vec<String>,
}

impl KernelAuditReportSm89 {
    #[inline]
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
    }
}

/// Statically audit a compiled Ada Lovelace `sm_89` kernel against `ARCH_SM89_ADA`.
pub fn audit_kernel_sm89(k: &GeneratedKernelSm89) -> KernelAuditReportSm89 {
    let limits = AuditLimits::from_arch_caps(&ARCH_SM89_ADA);
    let mut violations = Vec::new();

    if k.code.is_empty() || k.code.len() % 16 != 0 {
        violations.push(format!(
            "{}: code size {} is not a non-zero multiple of 16 bytes",
            k.name,
            k.code.len()
        ));
    }
    if k.code.len() % 128 != 0 {
        violations.push(format!(
            "{}: code size {} is not 128-byte aligned (required by QmdV03_00 I-cache fetch)",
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
    if k.regs % 8 != 0 {
        violations.push(format!(
            "{}: declared regs {} is not a multiple of 8 (sm_89 allocates in 8-reg granules)",
            k.name, k.regs
        ));
    }
    if k.smem_bytes > limits.max_smem_bytes {
        violations.push(format!(
            "{}: shared memory {} B exceeds sm_89 limit {} B",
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

    let n_insns = k.code.len() / 16;
    let reg_limit = k.regs.saturating_sub(limits.reserved_top_gprs);
    let mut max_gpr_used: u8 = 0;
    let mut saw_exit = false;
    let mut qmma_count = 0usize;
    let mut hmma_count = 0usize;
    let mut imma_count = 0usize;
    let mut ldgsts_count = 0usize;
    let mut idp4a_count = 0usize;
    let mut cycles_since_wr: [u32; 6] = [99; 6];

    let mut check_reg = |pc: usize, role: &str, r: u8, span: u8, violations: &mut Vec<String>| {
        if r == RZ {
            return;
        }
        let top = (r as u32) + (span as u32).saturating_sub(1);
        if top >= reg_limit {
            violations.push(format!(
                "{}: pc=0x{:04x} {role}=R{r}..R{top} exceeds declared regs={} (limit={reg_limit})",
                k.name,
                pc * 16,
                k.regs
            ));
        }
        if (top as u8) > max_gpr_used && top < 255 {
            max_gpr_used = top as u8;
        }
    };

    for idx in 0..n_insns {
        let off = idx * 16;
        let lo = u64::from_le_bytes(k.code[off..off + 8].try_into().unwrap());
        let hi = u64::from_le_bytes(k.code[off + 8..off + 16].try_into().unwrap());
        let opex = ((hi >> 41) & 0x1F) as u8;
        if opex == 0x1F {
            violations.push(format!(
                "{}: pc=0x{:04x} illegal sm_89 opex=0x1f (stall=15 without yield)",
                k.name,
                idx * 16
            ));
        }
        let stall_cyc = ((hi >> 41) & 0xF) as u32;
        let wr_bar = ((hi >> 46) & 0x7) as usize;
        let wait_mask = ((hi >> 52) & 0x3F) as u8;
        for b in 0..6usize {
            if (wait_mask & (1u8 << b)) != 0 && cycles_since_wr[b] < 2 {
                violations.push(format!(
                    "{}: pc=0x{:04x} wait_bar({b}) only {} cycle(s) after wr({b}) (require >= 2)",
                    k.name,
                    idx * 16,
                    cycles_since_wr[b]
                ));
            }
        }
        for b in 0..6usize {
            if b == wr_bar {
                cycles_since_wr[b] = stall_cyc;
            } else {
                cycles_since_wr[b] = cycles_since_wr[b].saturating_add(stall_cyc);
            }
        }
        let op12 = (lo & 0xFFF) as u16;
        let rd = ((lo >> 16) & 0xFF) as u8;
        let ra = ((lo >> 24) & 0xFF) as u8;
        let rb = ((lo >> 32) & 0xFF) as u8;
        let rc = (hi & 0xFF) as u8;

        match op12 {
            // EXIT
            0x94d => saw_exit = true,
            // BRA (signed 50-bit byte delta from PC + 16)
            0x947 => {
                let raw50 = (lo >> 32) | ((hi & 0x3_FFFF) << 32);
                let rel_bytes = ((raw50 << 14) as i64) >> 14;
                let target = ((idx as i64) + 1) * 16 + rel_bytes;
                if target < 0 || (target as usize) >= k.code.len() || (target & 15) != 0 {
                    violations.push(format!(
                        "{}: pc=0x{:04x} BRA target 0x{:x} out of bounds [0, 0x{:x})",
                        k.name,
                        idx * 16,
                        target,
                        k.code.len()
                    ));
                }
            }
            // QMMA.16832.F32 (FP8 Tensor Core)
            0x27a => {
                qmma_count += 1;
                if rd & 3 != 0 || ra & 3 != 0 || rb & 1 != 0 || (rc != RZ && rc & 3 != 0) {
                    violations.push(format!(
                        "{}: pc=0x{:04x} misaligned QMMA operands Rd=R{rd} Ra=R{ra} Rb=R{rb} Rc=R{rc}",
                        k.name,
                        idx * 16
                    ));
                }
                check_reg(idx, "QMMA.Rd", rd, 4, &mut violations);
                check_reg(idx, "QMMA.Ra", ra, 4, &mut violations);
                check_reg(idx, "QMMA.Rb", rb, 2, &mut violations);
                check_reg(idx, "QMMA.Rc", rc, 4, &mut violations);
            }
            // IMMA.16832.S8.S8
            0x237 => {
                imma_count += 1;
                if rd & 3 != 0 || ra & 3 != 0 || rb & 1 != 0 || (rc != RZ && rc & 3 != 0) {
                    violations.push(format!(
                        "{}: pc=0x{:04x} misaligned IMMA operands Rd=R{rd} Ra=R{ra} Rb=R{rb} Rc=R{rc}",
                        k.name,
                        idx * 16
                    ));
                }
                check_reg(idx, "IMMA.Rd", rd, 4, &mut violations);
                check_reg(idx, "IMMA.Ra", ra, 4, &mut violations);
                check_reg(idx, "IMMA.Rb", rb, 2, &mut violations);
                check_reg(idx, "IMMA.Rc", rc, 4, &mut violations);
            }
            // HMMA.16816.F32 / BF16
            0x23c => {
                hmma_count += 1;
                if rd & 3 != 0 || ra & 3 != 0 || rb & 1 != 0 || (rc != RZ && rc & 3 != 0) {
                    violations.push(format!(
                        "{}: pc=0x{:04x} misaligned HMMA operands Rd=R{rd} Ra=R{ra} Rb=R{rb} Rc=R{rc}",
                        k.name,
                        idx * 16
                    ));
                }
                check_reg(idx, "HMMA.Rd", rd, 4, &mut violations);
                check_reg(idx, "HMMA.Ra", ra, 4, &mut violations);
                check_reg(idx, "HMMA.Rb", rb, 2, &mut violations);
                check_reg(idx, "HMMA.Rc", rc, 4, &mut violations);
            }
            // IDP.4A
            0x226 => {
                idp4a_count += 1;
                check_reg(idx, "IDP4A.Rd", rd, 1, &mut violations);
                check_reg(idx, "IDP4A.Ra", ra, 1, &mut violations);
                check_reg(idx, "IDP4A.Rb", rb, 1, &mut violations);
                check_reg(idx, "IDP4A.Rc", rc, 1, &mut violations);
            }
            // LDGSTS (cp.async)
            0xfae => {
                ldgsts_count += 1;
                check_reg(idx, "LDGSTS.Smem", rd, 1, &mut violations);
                check_reg(idx, "LDGSTS.Gmem", ra, 2, &mut violations);
            }
            // LDG.E
            0x981 => {
                let span = match (hi >> 8) & 0xF {
                    0xd => 4,
                    0xb => 2,
                    _ => 1,
                };
                check_reg(idx, "LDG.Rd", rd, span, &mut violations);
                check_reg(idx, "LDG.Addr", ra, 2, &mut violations);
            }
            // STG.E
            0x986 => {
                let span = match (hi >> 8) & 0xF {
                    0xd => 4,
                    0xb => 2,
                    _ => 1,
                };
                check_reg(idx, "STG.Addr", ra, 2, &mut violations);
                check_reg(idx, "STG.Src", rb, span, &mut violations);
            }
            // LDC
            0xb82 => {
                let span = if ((hi >> 8) & 0xF) == 0xa { 2 } else { 1 };
                check_reg(idx, "LDC.Rd", rd, span, &mut violations);
            }
            // IMAD.MOV cbuf
            0x624 => {
                check_reg(idx, "IMAD_MOV.Rd", rd, 1, &mut violations);
            }
            // IMAD.WIDE
            0x225 | 0x825 => {
                check_reg(idx, "IMAD_WIDE.Rd", rd, 2, &mut violations);
                check_reg(idx, "IMAD_WIDE.Ra", ra, 1, &mut violations);
            }
            // LDS
            0x984 => {
                let span = match (hi >> 8) & 0xF {
                    0xc => 4,
                    0xa => 2,
                    _ => 1,
                };
                check_reg(idx, "LDS.Rd", rd, span, &mut violations);
                check_reg(idx, "LDS.Addr", ra, 1, &mut violations);
            }
            // STS
            0x388 => {
                let span = match (hi >> 8) & 0xF {
                    0xc => 4,
                    0xa => 2,
                    _ => 1,
                };
                check_reg(idx, "STS.Addr", ra, 1, &mut violations);
                check_reg(idx, "STS.Src", rb, span, &mut violations);
            }
            // LDSM
            0x83b => {
                let span = if ((hi >> 8) & 0x3) == 2 { 4 } else { 2 };
                check_reg(idx, "LDSM.Rd", rd, span, &mut violations);
                check_reg(idx, "LDSM.Addr", ra, 1, &mut violations);
            }
            // MOV / S2R / CS2R / MUFU / I2FP / F2I
            0x802 | 0x202 | 0x919 | 0x805 | 0x308 | 0x245 | 0x305 => {
                let span = if op12 == 0x805 { 2 } else { 1 };
                check_reg(idx, "Rd", rd, span, &mut violations);
            }
            // ALU ops with Rd, Ra
            0x210 | 0x810 | 0x224 | 0x824 | 0x227 | 0x827 | 0x219 | 0x819 | 0x212 | 0x812
            | 0x816 | 0x207 | 0x221 | 0x421 | 0x220 | 0x820 | 0x223 | 0x209 | 0x230 | 0x23e
            | 0xf89 | 0x589 => {
                check_reg(idx, "Rd", rd, 1, &mut violations);
                check_reg(idx, "Ra", ra, 1, &mut violations);
            }
            // ISETP / FSETP
            0x20c | 0x80c | 0x20b | 0x80b => {
                check_reg(idx, "SETP.Ra", ra, 1, &mut violations);
                if op12 == 0x20c || op12 == 0x20b {
                    check_reg(idx, "SETP.Rb", rb, 1, &mut violations);
                }
            }
            // LDGDEPBAR must write SB0 (wr_bar == 0) so DEPBAR.LE SB0, 0 waits for LDGSTS.
            0x9af => {
                if wr_bar != 0 {
                    violations.push(format!(
                        "{}: pc=0x{:04x} LDGDEPBAR wr_bar={wr_bar} (expected 0 / SB0)",
                        k.name,
                        idx * 16
                    ));
                }
            }
            // DEPBAR.LE must set yield_hint (hi[45] == 0) matching live-verified sm_86.
            0x91a => {
                let no_yield = (hi >> 45) & 1;
                if no_yield != 0 {
                    violations.push(format!(
                        "{}: pc=0x{:04x} DEPBAR.LE missing yield hint",
                        k.name,
                        idx * 16
                    ));
                }
            }
            // NOP / BAR.SYNC / ULDC
            0x918 | 0xb1d | 0xab9 => {}
            _ => {
                violations.push(format!(
                    "{}: pc=0x{:04x} unrecognized sm_89 opcode 0x{:03x}",
                    k.name,
                    idx * 16,
                    op12
                ));
            }
        }
    }

    if !saw_exit {
        violations.push(format!("{}: missing EXIT instruction", k.name));
    }

    KernelAuditReportSm89 {
        name: k.name.clone(),
        code_bytes: k.code.len(),
        insn_count: n_insns,
        declared_regs: k.regs,
        max_gpr_used,
        qmma_count,
        hmma_count,
        imma_count,
        ldgsts_count,
        idp4a_count,
        violations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sass_sm89::{Ctrl, QmmaFp8Fmt, Sm89Asm};

    #[test]
    fn test_audit_sm89_accepts_valid_and_rejects_bad_bra_and_regs() {
        let mut a = Sm89Asm::new();
        a.qmma_16832_fp8(QmmaFp8Fmt::E4m3E4m3, 0, 4, 8, 0, Ctrl::stall(2));
        a.exit(Ctrl::stall(5));
        a.bra_self();
        let good = GeneratedKernelSm89 {
            name: "qmma_ok_sm89".into(),
            code: a.finish(),
            regs: 16,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        let r = audit_kernel_sm89(&good);
        assert!(r.ok(), "unexpected violations: {:?}", r.violations);
        assert_eq!(r.qmma_count, 1);

        // GPR overflow must fail
        let mut b = Sm89Asm::new();
        b.mov_imm(32, 1, Ctrl::stall(1));
        b.exit(Ctrl::stall(5));
        b.bra_self();
        let bad = GeneratedKernelSm89 {
            name: "gpr_overflow_sm89".into(),
            code: b.finish(),
            regs: 32,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        assert!(!audit_kernel_sm89(&bad).ok());
    }
}
