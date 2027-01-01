//! Pure-Rust static NVIDIA Ampere (`sm_80` & `sm_86`) SASS verifier.
//!
//! Enforces `ARCH_SM80_AMPERE` and `ARCH_SM86_AMPERE` invariants before any kernel
//! reaches `/dev/nvidia<N>`:
//! - 16-byte instruction alignment and 128-byte code-section alignment
//! - `declared_regs` in `1..=255` (`reserved_top_gprs == 0`)
//! - `smem_bytes <= 167_936` (164 KiB on `sm_80`) or `<= 102_400` (100 KiB on `sm_86`)
//! - `barriers <= 16`, `block_x` a warp multiple in `32..=1024`
//! - At least one `EXIT` terminator before trailing `BRA .`
//! - Every `BRA` target resolves inside `[0, code.len())` on a 16-byte boundary
//! - No illegal `opex = 0x1F` (`stall=15` without yield)
//! - Every `wait_bar(b)` waits `>= 2` cycles after `wr(b)`
//! - Every GPR operand `< declared_regs` (or `RZ == 255`), and Tensor Core MMA register alignment
//! - **`DMMA.884` (`0x23F`) forbidden on `sm_86`!**
//!
//! License: MIT-NoClaude-OpenAI-1.0.

use dyalith_core::ir_contract::{AuditLimits, ARCH_SM80_AMPERE, ARCH_SM86_AMPERE};

use crate::sass_sm8x::{AmpereTarget, GeneratedKernelSm8x, RZ};

/// Summary report produced by [`audit_kernel_sm8x`].
#[derive(Clone, Debug)]
pub struct KernelAuditReportSm8x {
    pub name: String,
    pub target: AmpereTarget,
    pub code_bytes: usize,
    pub insn_count: usize,
    pub declared_regs: u32,
    pub max_gpr_used: u8,
    pub ldgsts_count: usize,
    pub idp4a_count: usize,
    pub hmma_count: usize,
    pub imma_count: usize,
    pub dmma_count: usize,
    pub bf16_fma_count: usize,
    pub violations: Vec<String>,
}

impl KernelAuditReportSm8x {
    #[inline]
    pub fn ok(&self) -> bool {
        self.violations.is_empty()
    }
}

/// Statically audit a compiled Ampere `sm_80` or `sm_86` kernel.
pub fn audit_kernel_sm8x(k: &GeneratedKernelSm8x) -> KernelAuditReportSm8x {
    let caps = match k.target {
        AmpereTarget::Sm80 => &ARCH_SM80_AMPERE,
        AmpereTarget::Sm86 => &ARCH_SM86_AMPERE,
    };
    let limits = AuditLimits::from_arch_caps(caps);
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
    if k.smem_bytes > limits.max_smem_bytes {
        violations.push(format!(
            "{}: shared memory {} B exceeds {} limit {} B",
            k.name,
            k.smem_bytes,
            k.target.arch_tag(),
            limits.max_smem_bytes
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
    let mut ldgsts_count = 0usize;
    let mut idp4a_count = 0usize;
    let mut hmma_count = 0usize;
    let mut imma_count = 0usize;
    let mut dmma_count = 0usize;
    let mut bf16_fma_count = 0usize;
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
                "{}: pc=0x{:04x} illegal opex=0x1f (stall=15 without yield)",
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
            // BRA (Ampere 50-bit signed byte delta in lo[63:32] | hi[17:0])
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
            // HMMA.16816.{F32,BF16}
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
            // DMMA.884.F64 (sm_80 GA100 only!)
            0x23f => {
                dmma_count += 1;
                if !k.target.has_dmma_f64() {
                    violations.push(format!(
                        "{}: pc=0x{:04x} DMMA.884 is forbidden on {}",
                        k.name,
                        idx * 16,
                        k.target.arch_tag()
                    ));
                }
                if rd & 3 != 0 || ra & 1 != 0 || rb & 1 != 0 || (rc != RZ && rc & 3 != 0) {
                    violations.push(format!(
                        "{}: pc=0x{:04x} misaligned DMMA operands Rd=R{rd} Ra=R{ra} Rb=R{rb} Rc=R{rc}",
                        k.name,
                        idx * 16
                    ));
                }
                check_reg(idx, "DMMA.Rd", rd, 4, &mut violations);
                check_reg(idx, "DMMA.Ra", ra, 2, &mut violations);
                check_reg(idx, "DMMA.Rb", rb, 2, &mut violations);
                check_reg(idx, "DMMA.Rc", rc, 4, &mut violations);
            }
            // LDGSTS.E.128 (cp.async)
            0xfae => {
                ldgsts_count += 1;
                check_reg(idx, "LDGSTS.Dst", rd, 1, &mut violations);
                check_reg(idx, "LDGSTS.Src", ra, 2, &mut violations);
            }
            // IDP.4A
            0x226 => {
                idp4a_count += 1;
                check_reg(idx, "IDP4A.Rd", rd, 1, &mut violations);
                check_reg(idx, "IDP4A.Ra", ra, 1, &mut violations);
                check_reg(idx, "IDP4A.Rb", rb, 1, &mut violations);
                check_reg(idx, "IDP4A.Rc", rc, 1, &mut violations);
            }
            // HFMA2 (.BF16_V2 sets bit 21 of hi)
            0x231 => {
                if (hi & 0x0020_0000) != 0 {
                    bf16_fma_count += 1;
                }
                check_reg(idx, "HFMA2.Rd", rd, 1, &mut violations);
                check_reg(idx, "HFMA2.Ra", ra, 1, &mut violations);
                check_reg(idx, "HFMA2.Rb", rb, 1, &mut violations);
                check_reg(idx, "HFMA2.Rc", rc, 1, &mut violations);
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
            // LDS
            0x984 => {
                let wbits = (hi >> 8) & 0xF;
                let span = match wbits {
                    0xc => 4,
                    0xa => 2,
                    _ => 1,
                };
                check_reg(idx, "LDS.Rd", rd, span, &mut violations);
                check_reg(idx, "LDS.Addr", ra, 1, &mut violations);
            }
            // STS
            0x388 => {
                let wbits = (hi >> 8) & 0xF;
                let span = match wbits {
                    0xc => 4,
                    0xa => 2,
                    _ => 1,
                };
                check_reg(idx, "STS.Addr", ra, 1, &mut violations);
                check_reg(idx, "STS.Src", rb, span, &mut violations);
            }
            // LDSM
            0x83b => {
                let span = match (hi >> 8) & 0xF {
                    0x2 => 4,
                    _ => 2,
                };
                check_reg(idx, "LDSM.Rd", rd, span, &mut violations);
                check_reg(idx, "LDSM.Addr", ra, 1, &mut violations);
            }
            // MOV / S2R / CS2R / MUFU / I2F
            0xa02 | 0x802 | 0x919 => check_reg(idx, "Rd", rd, 1, &mut violations),
            0x202 | 0x308 | 0x306 => {
                check_reg(idx, "Rd", rd, 1, &mut violations);
                check_reg(idx, "Rb", rb, 1, &mut violations);
            }
            0x805 => check_reg(idx, "CS2R.Rd", rd, 2, &mut violations),
            // 2-src + imm ALU
            0x810 | 0x824 | 0x827 | 0x812 | 0x819 | 0x816 => {
                check_reg(idx, "Rd", rd, 1, &mut violations);
                check_reg(idx, "Ra", ra, 1, &mut violations);
                check_reg(idx, "Rc", rc, 1, &mut violations);
            }
            // 3-src reg ALU
            0x210 | 0x224 | 0x227 | 0x212 | 0x219 | 0x223 | 0x221 | 0x220 | 0x209 | 0x207
            | 0x230 | 0x232 | 0x23e => {
                check_reg(idx, "Rd", rd, 1, &mut violations);
                check_reg(idx, "Ra", ra, 1, &mut violations);
                check_reg(idx, "Rb", rb, 1, &mut violations);
                if matches!(op12, 0x210 | 0x224 | 0x227 | 0x212 | 0x219 | 0x223) {
                    check_reg(idx, "Rc", rc, 1, &mut violations);
                }
            }
            0x421 | 0x820 | 0x80c | 0x80b => {
                check_reg(idx, "Rd", rd, 1, &mut violations);
                check_reg(idx, "Ra", ra, 1, &mut violations);
            }
            0x20c | 0x20b => {
                check_reg(idx, "Ra", ra, 1, &mut violations);
                check_reg(idx, "Rb", rb, 1, &mut violations);
            }
            0xf89 => {
                check_reg(idx, "SHFL.Rd", rd, 1, &mut violations);
                check_reg(idx, "SHFL.Ra", ra, 1, &mut violations);
            }
            0x589 => {
                check_reg(idx, "SHFL.Rd", rd, 1, &mut violations);
                check_reg(idx, "SHFL.Ra", ra, 1, &mut violations);
                check_reg(idx, "SHFL.Lane", rb, 1, &mut violations);
            }
            // NOP, BAR.SYNC, LDGDEPBAR, DEPBAR
            0x918 | 0xb1d | 0x9af | 0x91a => {}
            other => {
                violations.push(format!(
                    "{}: pc=0x{:04x} unrecognized Ampere opcode 0x{other:03x}",
                    k.name,
                    idx * 16
                ));
            }
        }
    }

    if !saw_exit {
        violations.push(format!("{}: missing EXIT terminator", k.name));
    }

    KernelAuditReportSm8x {
        name: k.name.clone(),
        target: k.target,
        code_bytes: k.code.len(),
        insn_count: n_insns,
        declared_regs: k.regs,
        max_gpr_used,
        ldgsts_count,
        idp4a_count,
        hmma_count,
        imma_count,
        dmma_count,
        bf16_fma_count,
        violations,
    }
}
