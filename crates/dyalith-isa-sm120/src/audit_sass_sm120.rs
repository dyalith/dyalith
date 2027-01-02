//! Pure-Rust static Blackwell (`sm_120a`) SASS verifier.
//!
//! Enforces `ARCH_SM120A_BLACKWELL_WORKSTATION` invariants before a single byte of
//! SASS ever reaches `/dev/nvidia0`:
//! - 16-byte instruction alignment and 128-byte code-section alignment
//! - `declared_regs <= 255` (`reserved_top_gprs == 0` on `sm_120a`)
//! - `smem_bytes <= 102_400` (100 KiB GB20x carveout cap)
//! - `barriers <= 16`
//! - At least one `EXIT` terminator before the trailing `BRA .`
//! - Every `BRA` target resolves strictly within `[0, code.len())` and on a 16-byte boundary
//! - Every GPR operand `< declared_regs` (or `RZ == 255`), and Tensor Core MMA (`IMMA`/`HMMA`/`OMMA`)
//!   register-group alignment (`Rd/Ra/Rc % 4 == 0`, `Rb % 2 == 0`).

use dyalith_core::ir_contract::{AuditLimits, ARCH_SM120A_BLACKWELL_WORKSTATION};

use crate::sass_sm120::{GeneratedKernelSm120, RZ};

/// Summary report produced by `audit_kernel_sm120`.
#[derive(Clone, Debug)]
pub struct KernelAuditReportSm120 {
    pub name: String,
    pub code_bytes: usize,
    pub insn_count: usize,
    pub declared_regs: u32,
    pub max_gpr_used: u8,
    pub imma_count: usize,
    pub hmma_count: usize,
    pub qmma_count: usize,
    pub omma_count: usize,
    pub violations: Vec<String>,
}

impl KernelAuditReportSm120 {
    #[inline]
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
    }
}

/// Statically audit a compiled Blackwell `sm_120a` kernel against `ARCH_SM120A_BLACKWELL_WORKSTATION`.
pub fn audit_kernel_sm120(k: &GeneratedKernelSm120) -> KernelAuditReportSm120 {
    let limits = AuditLimits::from_arch_caps(&ARCH_SM120A_BLACKWELL_WORKSTATION);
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
            "{}: code size {} is not 128-byte aligned (required by QmdV05_00 I-cache fetch)",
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
            "{}: shared memory {} B exceeds sm_120a limit {} B",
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
    let mut imma_count = 0usize;
    let mut hmma_count = 0usize;
    let mut qmma_count = 0usize;
    let mut omma_count = 0usize;
    // Track cycles elapsed since the last instruction armed each write barrier (0..6).
    // Measured live on Blackwell GB203 (RTX 5080): a write barrier needs >= 2 stall cycles
    // to latch in hardware before a subsequent instruction can wait on it!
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
                "{}: pc=0x{:04x} illegal sm_120a opex=0x1f (stall=15 without yield)",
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
                    "{}: pc=0x{:04x} wait_bar({b}) only {} cycle(s) after wr({b}) (sm_120a requires >= 2)",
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
            // BRA
            0x947 => {
                let low8 = (lo >> 16) & 0xFF;
                let mid30 = (lo >> 34) & 0x3FFF_FFFF;
                let top18 = hi & 0x3_FFFF;
                let raw56 = low8 | (mid30 << 8) | (top18 << 38);
                // Sign-extend 56-bit signed word delta
                let d_signed = ((raw56 << 8) as i64) >> 8;
                let rel_bytes = d_signed.saturating_mul(4);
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
            // QMMA.16832.F32.E4M3.E4M3 (FP8 Tensor Core MMA)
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
            // OMMA.SF.16864.F32.E2M1.E2M1.{E8,UE4M3.4X}
            0x47f => {
                omma_count += 1;
                let r_sa = ((lo >> 40) & 0xFF) as u8;
                let r_sb = ((lo >> 52) & 0xFF) as u8;
                if rd & 3 != 0 || ra & 3 != 0 || rb & 1 != 0 || (rc != RZ && rc & 3 != 0) {
                    violations.push(format!(
                        "{}: pc=0x{:04x} misaligned OMMA operands Rd=R{rd} Ra=R{ra} Rb=R{rb} Rc=R{rc}",
                        k.name,
                        idx * 16
                    ));
                }
                check_reg(idx, "OMMA.Rd", rd, 4, &mut violations);
                check_reg(idx, "OMMA.Ra", ra, 4, &mut violations);
                check_reg(idx, "OMMA.Rb", rb, 2, &mut violations);
                check_reg(idx, "OMMA.Rc", rc, 4, &mut violations);
                check_reg(idx, "OMMA.Rsa", r_sa, 1, &mut violations);
                check_reg(idx, "OMMA.Rsb", r_sb, 1, &mut violations);
            }
            // LDG.E
            0x981 => {
                let wbits = (hi >> 8) & 0xF;
                let span = match wbits {
                    0xd => 4,
                    0xb => 2,
                    _ => 1,
                };
                check_reg(idx, "LDG.Rd", rd, span, &mut violations);
                check_reg(idx, "LDG.Addr", ra, 2, &mut violations);
            }
            // STG.E
            0x986 => {
                let wbits = (hi >> 8) & 0xF;
                let span = match wbits {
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
            // MOV / S2R / CS2R / MUFU / I2FP
            0x802 | 0x202 | 0x919 | 0x805 | 0x308 | 0x245 => {
                let span = if op12 == 0x805 || (op12 == 0x202 && ((hi >> 16) & 1) != 0) {
                    2
                } else {
                    1
                };
                check_reg(idx, "Rd", rd, span, &mut violations);
            }
            // Arithmetic with Rd, Ra (+ optional Rb/Rc)
            0x235 | 0x835 | 0x210 | 0x810 | 0x224 | 0x824 | 0x227 | 0x827 | 0x219 | 0x819
            | 0x212 | 0x812 | 0x816 | 0x207 | 0x221 | 0x421 | 0x220 | 0x820 | 0x223 | 0x209
            | 0x230 | 0x23e | 0xf89 | 0x589 => {
                let span = if (op12 == 0x235 || op12 == 0x835) && ((hi >> 9) & 1) != 0 {
                    2
                } else {
                    1
                };
                check_reg(idx, "Rd", rd, span, &mut violations);
                check_reg(idx, "Ra", ra, span, &mut violations);
                if op12 == 0x23e {
                    check_reg(idx, "F2FP.Rb", rb, 1, &mut violations);
                    check_reg(idx, "F2FP.Rc", rc, 1, &mut violations);
                }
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
            // ISETP / FSETP
            0x20c | 0x80c | 0x20b | 0x80b => {
                check_reg(idx, "SETP.Ra", ra, 1, &mut violations);
                if op12 == 0x20c || op12 == 0x20b {
                    check_reg(idx, "SETP.Rb", rb, 1, &mut violations);
                }
            }
            // NOP / BAR.SYNC / LDCU
            0x918 | 0xb1d | 0x7ac => {}
            _ => {
                violations.push(format!(
                    "{}: pc=0x{:04x} unrecognized sm_120a opcode 0x{:03x}",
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

    KernelAuditReportSm120 {
        name: k.name.clone(),
        code_bytes: k.code.len(),
        insn_count: n_insns,
        declared_regs: k.regs,
        max_gpr_used,
        imma_count,
        hmma_count,
        qmma_count,
        omma_count,
        violations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sass_sm120::{Ctrl, Sm120Asm};

    #[test]
    fn test_audit_sm120_allows_top_gprs_and_rejects_overflow() {
        // sm_120a has reserved_top_gprs == 0, so R31 is legal when regs=32!
        let mut a = Sm120Asm::new();
        a.mov_imm(31, 0x1234, Ctrl::stall(1));
        a.exit(Ctrl::stall(5));
        a.bra_self();
        let good = GeneratedKernelSm120 {
            name: "top_gpr_ok_sm120".into(),
            code: a.finish(),
            regs: 32,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        let r = audit_kernel_sm120(&good);
        assert!(r.ok(), "unexpected violations: {:?}", r.violations);
        assert_eq!(r.max_gpr_used, 31);

        // R32 with regs=32 MUST be rejected!
        let mut b = Sm120Asm::new();
        b.mov_imm(32, 0x1234, Ctrl::stall(1));
        b.exit(Ctrl::stall(5));
        b.bra_self();
        let bad = GeneratedKernelSm120 {
            name: "gpr_overflow_sm120".into(),
            code: b.finish(),
            regs: 32,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        assert!(!audit_kernel_sm120(&bad).ok());

        // GB203 scoreboard latch hazard: stall(1).wr(2) immediately followed by wait_bar(2) MUST be rejected!
        let mut h = Sm120Asm::new();
        h.s2r(4, crate::sass_sm120::SReg::LaneId, Ctrl::stall(1).wr(2));
        h.mov_reg(5, 4, Ctrl::stall(1).wait_bar(2));
        h.exit(Ctrl::stall(5));
        h.bra_self();
        let bad_sb = GeneratedKernelSm120 {
            name: "sb_hazard_sm120".into(),
            code: h.finish(),
            regs: 24,
            barriers: 0,
            smem_bytes: 0,
            block_x: 32,
        };
        assert!(!audit_kernel_sm120(&bad_sb).ok());
    }
}
