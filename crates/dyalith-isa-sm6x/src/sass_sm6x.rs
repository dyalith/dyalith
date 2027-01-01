//! Pure-Rust NVIDIA Pascal (`sm_60` GP100 & `sm_61` GP102/GP104/GP106) 32-byte bundle
//! SASS assembler (zero CUDA toolkit, zero `ptxas`, zero external crates).
//!
//! ## Architecture Format (Maxwell/Pascal 32-Byte Bundles)
//! Unlike 128-bit Volta/Turing/Blackwell SASS, Pascal packages instructions into 32-byte
//! bundles (`4 x u64`):
//! - **Word 0 (`addr % 32 == 0`)**: Scheduling Control Word containing three 21-bit slots
//!   for instructions 0, 1, 2 at bit offsets `[0..21]`, `[21..42]`, `[42..63]`:
//!   - `[0..4]`  : `stall` (`0..=15`; normal active instructions use `1..=15`)
//!   - `[4]`     : `no_yield` (`0` = yield hint `Y`, `1` = no-yield `-`)
//!   - `[5..8]`  : `wr_bar` (`0..=5` = barrier ID, `7` = none)
//!   - `[8..11]` : `rd_bar` (`0..=5` = barrier ID, `7` = none)
//!   - `[11..17]`: `wait_mask` (6-bit bitmask of barriers `0..=5`)
//!   - `[17..21]`: `reuse` (4-bit operand reuse cache hint)
//! - **Words 1, 2, 3 (`addr % 32 == 8, 16, 24`)**: Three 64-bit little-endian instructions.
//!
//! ## Constant Bank 0 ABI (`c[0x0]`)
//! On Maxwell/Pascal (`sm_5x` / `sm_6x`), driver metadata occupies `0x00..0x13F`
//! (`blockDim.{x,y,z}` at `0x08..0x10`, `gridDim.{x,y,z}` at `0x14..0x1C`, stack pointer
//! at `0x20`) and user kernel parameters begin at **`0x140`** (not `0x160` as on Volta).
//!
//! ## Primary Verification Sources
//! Every opcode mask and bitfield coordinate in this file is verified 64/64 bits against:
//! 1. `CuAssembler` `DefaultInsAsmRepos.sm_60.txt` & `DefaultInsAsmRepos.sm_61.txt` (from NVIDIA `nvdisasm`)
//! 2. `envytools` `envydis/gm107.c` (Ben Skeggs / Red Hat, `F_SM50`/`F_SM52`/`F_SM60`)
//! 3. Mesa Nouveau `src/gallium/drivers/nouveau/codegen/nv50_ir_emit_gm107.cpp`
//! 4. Scott Gray's `MaxAs` (`lib/MaxAs/MaxAsGrammar.pm`, `lib/MaxAs/MaxAs.pm`, `lib/MaxAs/Cubin.pm`)
//!
//! License: MIT-NoClaude-OpenAI-1.0.

#![allow(dead_code)]

/// Zero register (`RZ`) in Maxwell/Pascal 8-bit GPR fields.
pub const RZ: u8 = 255;

/// First byte offset of user kernel parameters in Constant Bank 0 (`c[0x0][0x140]`).
pub const SM6X_CBUF0_PARAM_BASE: u16 = 0x140;

/// Special register numbers for `S2R Rd, SR_*` (verified in `envytools/envydis/gm107.c`
/// `sys_sr[]` and `CuAsm_sm_61.txt` `S2R_R_L`).
pub const SR_LANEID: u8 = 0x00;
pub const SR_TID_X: u8 = 0x21;
pub const SR_TID_Y: u8 = 0x22;
pub const SR_TID_Z: u8 = 0x23;
pub const SR_CTAID_X: u8 = 0x25;
pub const SR_CTAID_Y: u8 = 0x26;
pub const SR_CTAID_Z: u8 = 0x27;
pub const SR_NTID: u8 = 0x28;
pub const SR_EQMASK: u8 = 0x38;
pub const SR_LTMASK: u8 = 0x39;
pub const SR_LEMASK: u8 = 0x3A;
pub const SR_GTMASK: u8 = 0x3B;
pub const SR_GEMASK: u8 = 0x3C;

/// Target Maxwell/Pascal 32-byte bundle SM variant (`sm_50`, `sm_52`, `sm_60`, `sm_61`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PascalTarget {
    /// GM107 / GM108 (`sm_50`): GTX 750 Ti / 750, Quadro K1200 / K2200 / M2000M, Tesla M10.
    /// Pure `FFMA` + `XMAD` + `SHFL`; NO `IDP4A`, NO `HFMA2`/`HADD2`/`HMUL2`, NO `MUFU.SQRT`.
    Sm50,
    /// GM200 / GM204 / GM206 (`sm_52`): Tesla M40 12/24 GB, Tesla M60 / M4, GTX TITAN X Maxwell,
    /// GTX 980 Ti / 980 / 970 / 960 / 950. Pure `FFMA` + `XMAD` + `SHFL`; NO `IDP4A`, NO `HFMA2`.
    Sm52,
    /// GP100 (`sm_60`): Tesla P100 12 GB / 16 GB HBM2, Quadro GP100.
    /// Has native full-rate 2x FP16 (`HFMA2`/`HADD2`/`HMUL2`); does NOT support `IDP4A`.
    Sm60,
    /// GP102 / GP104 / GP106 (`sm_61`): GTX 1070 / 1070 Ti / 1080 / 1080 Ti, TITAN X / Xp,
    /// Tesla P40 / P4, and headless mining cards P102-100 / P104-100 / P106-100 / P106-090.
    /// Has native full-rate 4x INT8 `IDP.4A`; `HFMA2` is 1/64-rate and disallowed by audit.
    Sm61,
}

/// Alias for Maxwell 1st-gen (`sm_50`, GM107 / GM108).
pub const MAXWELL_SM50: PascalTarget = PascalTarget::Sm50;
/// Alias for Maxwell 2nd-gen (`sm_52`, GM200 / GM204 / GM206).
pub const MAXWELL_SM52: PascalTarget = PascalTarget::Sm52;

impl PascalTarget {
    #[inline]
    pub const fn arch_tag(self) -> &'static str {
        match self {
            Self::Sm50 => "sm_50",
            Self::Sm52 => "sm_52",
            Self::Sm60 => "sm_60",
            Self::Sm61 => "sm_61",
        }
    }

    #[inline]
    pub const fn sm_code(self) -> u8 {
        match self {
            Self::Sm50 => 50,
            Self::Sm52 => 52,
            Self::Sm60 => 60,
            Self::Sm61 => 61,
        }
    }

    /// QMD `SASS_VERSION` byte (`0x50` for `sm_50`, `0x52` for `sm_52`, `0x60` for `sm_60`, `0x61` for `sm_61`).
    #[inline]
    pub const fn qmd_sass_version(self) -> u8 {
        match self {
            Self::Sm50 => 0x50,
            Self::Sm52 => 0x52,
            Self::Sm60 => 0x60,
            Self::Sm61 => 0x61,
        }
    }

    /// ELF64 `e_flags` (`EF_CUDA_VIRTUAL_SM | EF_CUDA_64BIT_ADDRESS | EF_CUDA_TEXMODE_UNIFIED | EF_CUDA_SM`).
    ///
    /// Verified against LLVM `llvm/include/llvm/BinaryFormat/ELF.h`:
    /// - `EF_CUDA_SM50 = 0x32` -> `0x0032_0532`
    /// - `EF_CUDA_SM52 = 0x34` -> `0x0034_0534`
    /// - `EF_CUDA_SM60 = 0x3c` -> `0x003C_053C`
    /// - `EF_CUDA_SM61 = 0x3d` -> `0x003D_053D`
    /// - `EF_CUDA_TEXMODE_UNIFIED = 0x100`, `EF_CUDA_64BIT_ADDRESS = 0x400`, `EF_CUDA_VIRTUAL_SM = 0xff0000`.
    #[inline]
    pub const fn elf_flags(self) -> u32 {
        let sm = self.sm_code() as u32;
        (sm << 16) | 0x0500 | sm
    }

    #[inline]
    pub const fn is_maxwell(self) -> bool {
        matches!(self, Self::Sm50 | Self::Sm52)
    }

    #[inline]
    pub const fn is_pascal(self) -> bool {
        matches!(self, Self::Sm60 | Self::Sm61)
    }

    #[inline]
    pub const fn supports_idp4a(self) -> bool {
        matches!(self, Self::Sm61)
    }

    #[inline]
    pub const fn has_fast_fp16x2(self) -> bool {
        matches!(self, Self::Sm60)
    }

    /// `MUFU.SQRT` (op=8) requires `sm_52+` (`envytools/envydis/gm107.c:1699`, `.fmask = F_SM52`).
    #[inline]
    pub const fn supports_mufu_sqrt(self) -> bool {
        !matches!(self, Self::Sm50)
    }
}

/// Compiled Pascal SASS kernel binary + launch metadata.
#[derive(Clone, Debug)]
pub struct GeneratedKernelSm6x {
    pub name: String,
    pub target: PascalTarget,
    pub code: Vec<u8>,
    pub regs: u32,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub block_x: u16,
}

/// 21-bit Maxwell/Pascal scheduling control slot (packed 3 per 64-bit control word).
///
/// Verified against `MaxAsGrammar.pm` (`readCtrl`/`printCtrl`), `CuSMVersion.py`
/// (`Pad_CCode_5x_6x = 0x7e0`), and `envytools/envydis/gm107.c` lines 55-61:
/// - `[0..4]`  : `stall` (`0..=15`)
/// - `[4]`     : `no_yield` (`0` = `Y` yield hint, `1` = `-` no yield)
/// - `[5..8]`  : `wr_bar` (`0..=5`, or `7` = none)
/// - `[8..11]` : `rd_bar` (`0..=5`, or `7` = none)
/// - `[11..17]`: `wait_mask` (`0..=0x3F`)
/// - `[17..21]`: `reuse` (`0..=0xF`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtrlSm6x {
    pub stall: u8,
    pub yield_hint: bool,
    pub wr_bar: u8,
    pub rd_bar: u8,
    pub wait_mask: u8,
    pub reuse: u8,
}

impl CtrlSm6x {
    /// Standard padding/NOP slot matching `CuSMVersion.Pad_CCode_5x_6x = 0x7E0`
    /// (`stall=0, yield=Y, wr=none(7), rd=none(7), wait=0, reuse=0`).
    pub const PAD: Self = Self {
        stall: 0,
        yield_hint: true,
        wr_bar: 7,
        rd_bar: 7,
        wait_mask: 0,
        reuse: 0,
    };

    /// Create a control slot with stall count `1..=15` and no barriers.
    /// Per `MaxAs` Control-Codes spec and verified on live GP104 (`sm_61`) silicon,
    /// `stall >= 12` MUST set the yield hint flag (`bit 4 = 0`, `Y`) or hardware may
    /// truncate the delay and expose stale predicates (`ISETP` -> `BRA`/`@P` hazard).
    #[inline]
    pub const fn stall(cycles: u8) -> Self {
        debug_assert!(cycles <= 15);
        Self {
            stall: cycles,
            yield_hint: cycles >= 12,
            wr_bar: 7,
            rd_bar: 7,
            wait_mask: 0,
            reuse: 0,
        }
    }

    /// Standard ALU dependency stall (6 cycles covers Maxwell/Pascal 6-cycle FMA/ALU latency).
    #[inline]
    pub const fn alu() -> Self {
        Self::stall(6)
    }

    /// Predicate write-to-use / branch stall (13 cycles covers `ISETP`/`FSETP` -> `BRA`/`@P` latency).
    #[inline]
    pub const fn pred() -> Self {
        Self::stall(13)
    }

    /// Set yield hint (`Y`, bit 4 = `0`).
    #[inline]
    pub const fn with_yield(mut self) -> Self {
        self.yield_hint = true;
        self
    }

    /// Arm write dependency barrier `bar` (`0..=5`).
    #[inline]
    pub const fn with_wr(mut self, bar: u8) -> Self {
        debug_assert!(bar < 6);
        self.wr_bar = bar;
        self
    }

    /// Arm read dependency barrier `bar` (`0..=5`).
    #[inline]
    pub const fn with_rd(mut self, bar: u8) -> Self {
        debug_assert!(bar < 6);
        self.rd_bar = bar;
        self
    }

    /// Wait on dependency barrier bitmask (`bits 0..=5`).
    #[inline]
    pub const fn with_wait(mut self, mask: u8) -> Self {
        debug_assert!(mask <= 0x3F);
        self.wait_mask |= mask;
        self
    }

    /// Wait on single barrier ID `bar` (`0..=5`).
    #[inline]
    pub const fn wait_bar(mut self, bar: u8) -> Self {
        debug_assert!(bar < 6);
        self.wait_mask |= 1u8 << bar;
        self
    }

    /// Set 4-bit operand reuse hint mask.
    #[inline]
    pub const fn with_reuse(mut self, reuse: u8) -> Self {
        debug_assert!(reuse <= 0xF);
        self.reuse = reuse;
        self
    }

    /// Encode this slot into a 21-bit integer.
    #[inline]
    pub const fn encode(self) -> u64 {
        let s = (self.stall & 0xF) as u64;
        let y = if self.yield_hint { 0u64 } else { 1u64 };
        let w = (self.wr_bar & 0x7) as u64;
        let r = (self.rd_bar & 0x7) as u64;
        let m = (self.wait_mask & 0x3F) as u64;
        let u = (self.reuse & 0xF) as u64;
        s | (y << 4) | (w << 5) | (r << 8) | (m << 11) | (u << 17)
    }

    /// Decode a 21-bit slot back into `CtrlSm6x`.
    #[inline]
    pub const fn decode(bits: u64) -> Self {
        Self {
            stall: (bits & 0xF) as u8,
            yield_hint: ((bits >> 4) & 1) == 0,
            wr_bar: ((bits >> 5) & 0x7) as u8,
            rd_bar: ((bits >> 8) & 0x7) as u8,
            wait_mask: ((bits >> 11) & 0x3F) as u8,
            reuse: ((bits >> 17) & 0xF) as u8,
        }
    }
}

/// Pack three 21-bit scheduling control slots into a 64-bit Maxwell/Pascal control word.
#[inline]
pub const fn pack_control_word(c0: CtrlSm6x, c1: CtrlSm6x, c2: CtrlSm6x) -> u64 {
    c0.encode() | (c1.encode() << 21) | (c2.encode() << 42)
}

/// Unpack a 64-bit Maxwell/Pascal control word into three 21-bit slots.
#[inline]
pub const fn unpack_control_word(cw: u64) -> [CtrlSm6x; 3] {
    let mask = (1u64 << 21) - 1;
    [
        CtrlSm6x::decode(cw & mask),
        CtrlSm6x::decode((cw >> 21) & mask),
        CtrlSm6x::decode((cw >> 42) & mask),
    ]
}

/// Guard / input predicate (`P0..=P6`, `PT`, and their negations).
/// Encoded in bits `[16..20]` as `idx | (neg << 3)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredSm6x(pub u8);

impl PredSm6x {
    pub const TRUE: Self = Self(7);
    pub const FALSE: Self = Self(15);

    #[inline]
    pub const fn p(idx: u8) -> Self {
        debug_assert!(idx < 7);
        Self(idx)
    }

    #[inline]
    pub const fn not_p(idx: u8) -> Self {
        debug_assert!(idx < 7);
        Self(idx | 8)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        (self.0 & 0xF) as u64
    }

    /// Encode for `tabpred39` (`[39..42]` = idx, bit 42 = neg).
    #[inline]
    pub const fn raw_at_39(self) -> u64 {
        let idx = (self.0 & 0x7) as u64;
        let neg = ((self.0 >> 3) & 1) as u64;
        (idx << 39) | (neg << 42)
    }
}

/// Label handle for `BRA` / `SSY` targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelSm6x(usize);

/// Integer comparison mode for `ISETP` (`envytools tab5b60_0`, bits `[49..52]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum IntCmpSm6x {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
}

/// Floating-point comparison mode for `FSETP` (`envytools tab5bb0_0`, bits `[48..52]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FloatCmpSm6x {
    Lt = 1,
    Eq = 2,
    Le = 3,
    Gt = 4,
    Ne = 5,
    Ge = 6,
    Num = 7,
    Nan = 8,
    Ltu = 9,
    Equ = 10,
    Leu = 11,
    Gtu = 12,
    Neu = 13,
    Geu = 14,
}

/// Predicate combine operator (`envytools tab5bb0_1`, bits `[45..47]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PredBoolOp {
    And = 0,
    Or = 1,
    Xor = 2,
}

/// Bitwise logical op for `LOP` / `LOP32I` (`envytools tab5c40_0` / `tab0400_0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LopOp {
    And = 0,
    Or = 1,
    Xor = 2,
    PassB = 3,
}

/// Memory element width (`envytools tabeed0sz` / `tabef58sz`, bits `[48..51]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MemSizeSm6x {
    U8 = 0,
    S8 = 1,
    U16 = 2,
    S16 = 3,
    B32 = 4,
    B64 = 5,
    B128 = 6,
}

/// Global load cache modifier (`envytools tabeed0_0`, bits `[46..48]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LdgCache {
    /// Default L1+L2 cached.
    Ca = 0,
    /// Cache global (L2 only, bypass L1).
    Cg = 1,
    /// Cache coherent / read-only texture cache (`LDG.E.CI`).
    Ci = 2,
    /// Volatile (bypass L1).
    Cv = 3,
}

/// Special function unit (`MUFU`) opcodes (`CuAsm_sm_61.txt MUFU_R_R`, bits `[20..24]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MufuOpSm6x {
    Cos = 0,
    Sin = 1,
    Ex2 = 2,
    Lg2 = 3,
    Rcp = 4,
    Rsq = 5,
    Rcp64h = 6,
    Rsq64h = 7,
    Sqrt = 8,
}

/// Warp shuffle direction (`envytools tabef10_0`, bits `[30..32]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ShflModeSm6x {
    Idx = 0,
    Up = 1,
    Down = 2,
    Bfly = 3,
}

/// Integer type for `I2F` / `F2I`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntFmtSm6x {
    U8,
    U16,
    U32,
    S8,
    S16,
    S32,
}

/// FP16x2 half-lane swizzle for `HFMA2`/`HADD2`/`HMUL2` (`envytools tab5d10_1/tab5d10_2/tab5d00_1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum H2Swz {
    /// Default packed `(h0, h1)`.
    H0H1 = 0,
    /// Promote single FP32 input to half2 (or `.F32` output on dest).
    F32 = 1,
    /// Broadcast low half `(h0, h0)`.
    H0H0 = 2,
    /// Broadcast high half `(h1, h1)`.
    H1H1 = 3,
}

/// `XMAD` accumulation mode (`envytools tab5b00_1`, bits `[50..53]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum XmadMode {
    Default = 0,
    Clo = 1,
    Chi = 2,
    Csfu = 3,
    Cbcc = 4,
}

/// Encode signed 20-bit immediate (`S20_20`: low 19 bits at `[20..39]`, sign bit at `56`).
#[inline]
pub const fn enc_s20(imm: i32) -> u64 {
    debug_assert!(imm >= -(1 << 19) && imm < (1 << 19));
    let u = (imm as u32) & 0xF_FFFF;
    let lo19 = (u & 0x7_FFFF) as u64;
    let sign = ((u >> 19) & 1) as u64;
    (lo19 << 20) | (sign << 56)
}

/// Encode 20-bit FP32 immediate (`F20_20`: bits `[30..12]` at `[20..39]`, sign bit `31` at `56`).
/// Asserts that the low 12 mantissa bits of `val` are zero (exact representation).
#[inline]
pub fn enc_f20(val: f32) -> u64 {
    let bits = val.to_bits();
    assert!(
        (bits & 0xFFF) == 0,
        "f32 {val} (0x{bits:08x}) is not representable as 20-bit F20 immediate; use FADD32I/FMUL32I/MOV32I"
    );
    let lo19 = ((bits >> 12) & 0x7_FFFF) as u64;
    let sign = ((bits >> 31) & 1) as u64;
    (lo19 << 20) | (sign << 56)
}

/// Encode constant bank operand `c[bank][byte_off]` (`C34_RZ_O14_20`: bank `[34..39]`, `off/4` `[20..34]`).
#[inline]
pub const fn enc_cmem(bank: u8, byte_off: u16) -> u64 {
    debug_assert!(bank < 32 && (byte_off & 3) == 0);
    (((bank & 0x1F) as u64) << 34) | ((((byte_off >> 2) & 0x3FFF) as u64) << 20)
}

/// Compute exact byte address of instruction index `idx` inside 32-byte bundles.
///
/// Word 0 of every 32-byte bundle (`addr % 32 == 0`) is the 64-bit control word;
/// instruction slots 0, 1, 2 occupy `+8`, `+16`, `+24`. Thus `insn_byte_offset(idx) % 32`
/// is ALWAYS `8`, `16`, or `24` (never `0`).
#[inline]
pub const fn insn_byte_offset(idx: usize) -> usize {
    (idx / 3) * 32 + 8 + (idx % 3) * 8
}

enum FixupKind {
    Bra,
    Ssy,
}

struct Fixup {
    insn_idx: usize,
    label: LabelSm6x,
    kind: FixupKind,
}

/// Pure-Rust Maxwell/Pascal (`sm_60` & `sm_61`) 32-byte bundle SASS assembler.
pub struct Sm6xAsm {
    target: PascalTarget,
    insns: Vec<(u64, CtrlSm6x)>,
    pred_guard: PredSm6x,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl Sm6xAsm {
    pub fn new(target: PascalTarget) -> Self {
        Self {
            target,
            insns: Vec::with_capacity(256),
            pred_guard: PredSm6x::TRUE,
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    #[inline]
    pub const fn target(&self) -> PascalTarget {
        self.target
    }

    #[inline]
    pub fn insn_len(&self) -> usize {
        self.insns.len()
    }

    /// Execute closure `f` with every emitted instruction guarded by predicate `p`.
    pub fn guarded<F: FnOnce(&mut Self)>(&mut self, p: PredSm6x, f: F) {
        let prev = self.pred_guard;
        self.pred_guard = p;
        f(self);
        self.pred_guard = prev;
    }

    /// Allocate an unbound label.
    pub fn new_label(&mut self) -> LabelSm6x {
        let id = self.labels.len();
        self.labels.push(None);
        LabelSm6x(id)
    }

    /// Bind `label` to the next instruction that will be emitted.
    /// Guaranteed to land on an instruction slot (`addr % 32 != 0`).
    pub fn bind_label(&mut self, label: LabelSm6x) {
        assert!(self.labels[label.0].is_none(), "label {} already bound", label.0);
        self.labels[label.0] = Some(self.insns.len());
    }

    #[inline]
    fn push(&mut self, word: u64, ctrl: CtrlSm6x) {
        self.insns.push((word, ctrl));
    }

    /// Push a raw 64-bit instruction word (used for negative static-auditor unit tests).
    pub fn push_raw(&mut self, word: u64, ctrl: CtrlSm6x) {
        self.insns.push((word, ctrl));
    }

    // ------------------------------------------------------------------------
    // Control flow & synchronization
    // ------------------------------------------------------------------------

    /// `NOP` — `0x50b0_0000_0000_0f00 | (pred << 16)` (`CuAsm_sm_61 NOP`).
    pub fn nop(&mut self, ctrl: CtrlSm6x) {
        self.push(0x50B0_0000_0000_0F00 | (self.pred_guard.raw() << 16), ctrl);
    }

    /// `EXIT` — `0xe300_0000_0000_000f | (pred << 16)` (`CuAsm_sm_61 EXIT`).
    pub fn exit(&mut self, ctrl: CtrlSm6x) {
        self.push(0xE300_0000_0000_000F | (self.pred_guard.raw() << 16), ctrl);
    }

    /// `BRA label` (`0xe240_0000_0000_000f | (pred << 16) | (rel24 << 20)`).
    /// Target byte offset automatically accounts for 8-byte control words at `addr % 32 == 0`.
    pub fn bra(&mut self, pred: PredSm6x, label: LabelSm6x, ctrl: CtrlSm6x) {
        let idx = self.insns.len();
        self.push(0xE240_0000_0000_000F | (pred.raw() << 16), ctrl);
        self.fixups.push(Fixup { insn_idx: idx, label, kind: FixupKind::Bra });
    }

    /// `BRA.U label` (uniform branch, bit 7 = 1; verified `CuAsm_sm_61 BRA_II`).
    pub fn bra_u(&mut self, pred: PredSm6x, label: LabelSm6x, ctrl: CtrlSm6x) {
        let idx = self.insns.len();
        self.push(0xE240_0000_0000_008F | (pred.raw() << 16), ctrl);
        self.fixups.push(Fixup { insn_idx: idx, label, kind: FixupKind::Bra });
    }

    /// Trailing `BRA .` infinite self-loop (`rel = -8 = 0xFFFFF8`, `0xe240_0fff_ff87_000f`).
    /// Verified verbatim in `CuAsm_sm_61.txt`: `(0x0cbc98, 0xe2400fffff87000f, "BRA 0xcbc98 ;")`.
    pub fn bra_self(&mut self) {
        self.push(0xE240_0FFF_FF87_000F, CtrlSm6x::stall(5).with_yield());
    }

    /// `SSY label` (`0xe290_0000_0000_0000 | (rel24 << 20)`, verified `CuAsm_sm_61 SSY_II`).
    pub fn ssy(&mut self, label: LabelSm6x, ctrl: CtrlSm6x) {
        let idx = self.insns.len();
        self.push(0xE290_0000_0000_0000, ctrl);
        self.fixups.push(Fixup { insn_idx: idx, label, kind: FixupKind::Ssy });
    }

    /// `SYNC` (`0xf0f8_0000_0000_000f | (pred << 16)`, verified `CuAsm_sm_61 SYNC`).
    pub fn sync(&mut self, ctrl: CtrlSm6x) {
        self.push(0xF0F8_0000_0000_000F | (self.pred_guard.raw() << 16), ctrl);
    }

    /// `BAR.SYNC bar_id` (`0xf0a8_1b80_0000_0000 | (pred << 16) | (bar_id << 8)`).
    /// Verified verbatim in `CuAsm_sm_61.txt`: `BAR.SYNC 0x0` = `0xf0a81b8000070000`.
    pub fn bar_sync(&mut self, bar_id: u8, ctrl: CtrlSm6x) {
        assert!(bar_id < 16, "Pascal BAR.SYNC barrier id must be 0..16");
        let w = 0xF0A8_1B80_0000_0000
            | (self.pred_guard.raw() << 16)
            | ((bar_id as u64) << 8);
        self.push(w, ctrl);
    }

    // ------------------------------------------------------------------------
    // Special registers & data movement
    // ------------------------------------------------------------------------

    /// `S2R Rd, sr` (`0xf0c8_0000_0000_0000 | (sr << 20) | (pred << 16) | rd`).
    /// Verified in `CuAsm_sm_61 S2R_R_L`: `S2R R2, SR_TID.X` = `0xf0c8000002170002`.
    pub fn s2r(&mut self, rd: u8, sr: u8, ctrl: CtrlSm6x) {
        let w = 0xF0C8_0000_0000_0000
            | ((sr as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `MOV Rd, Rb` (`0x5c98_0780_0000_0000 | (rb << 20) | (pred << 16) | rd`).
    /// Verified in `CuAsm_sm_61 MOV_R_R`: `MOV R0, R2` = `0x5c98078000270000`.
    pub fn mov_reg(&mut self, rd: u8, rb: u8, ctrl: CtrlSm6x) {
        let w = 0x5C98_0780_0000_0000
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `MOV Rd, c[bank][off]` (`0x4c98_0780_0000_0000 | cmem(bank, off) | (pred << 16) | rd`).
    /// Verified in `CuAsm_sm_61 MOV_R_cAI`: `MOV R2, c[0x0][0x140]` = `0x4c98078005070002`.
    pub fn mov_cbuf(&mut self, rd: u8, bank: u8, byte_off: u16, ctrl: CtrlSm6x) {
        let w = 0x4C98_0780_0000_0000
            | enc_cmem(bank, byte_off)
            | (self.pred_guard.raw() << 16)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// Load a 32-bit kernel parameter at `c[0x0][0x140 + param_off]`.
    #[inline]
    pub fn ld_param32(&mut self, rd: u8, param_off: u16, ctrl: CtrlSm6x) {
        self.mov_cbuf(rd, 0, SM6X_CBUF0_PARAM_BASE + param_off, ctrl);
    }

    /// Load a 64-bit kernel pointer parameter at `c[0x0][0x140 + param_off]` into `(rd, rd+1)`.
    pub fn ld_param64(&mut self, rd_lo: u8, param_off: u16, ctrl_lo: CtrlSm6x, ctrl_hi: CtrlSm6x) {
        assert!(rd_lo % 2 == 0, "64-bit pointer register R{rd_lo} must be even-aligned");
        self.mov_cbuf(rd_lo, 0, SM6X_CBUF0_PARAM_BASE + param_off, ctrl_lo);
        self.mov_cbuf(rd_lo + 1, 0, SM6X_CBUF0_PARAM_BASE + param_off + 4, ctrl_hi);
    }

    /// `MOV Rd, imm20` (`0x3898_0780_0000_0000 | s20(imm) | (pred << 16) | rd`).
    /// Verified in `CuAsm_sm_61 MOV_R_II`: `MOV R10, 0x1` = `0x389807800017000a`.
    pub fn mov_imm20(&mut self, rd: u8, imm: i32, ctrl: CtrlSm6x) {
        let w = 0x3898_0780_0000_0000
            | enc_s20(imm)
            | (self.pred_guard.raw() << 16)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `MOV32I Rd, imm32` (`0x0100_0000_0000_f000 | (imm32 << 20) | (pred << 16) | rd`).
    /// Verified in `CuAsm_sm_61 MOV32I_R_II`: `@!P0 MOV32I R7, 0xffffffc0` = `0x010ffffffc08f007`.
    pub fn mov32i(&mut self, rd: u8, imm: u32, ctrl: CtrlSm6x) {
        let w = 0x0100_0000_0000_F000
            | ((imm as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// Load an arbitrary 32-bit float immediate into `rd` via `MOV32I`.
    #[inline]
    pub fn mov_f32(&mut self, rd: u8, val: f32, ctrl: CtrlSm6x) {
        self.mov32i(rd, val.to_bits(), ctrl);
    }

    /// `SEL Rd, Ra, Rb, Pp` (`0x5ca0_0000_0000_0000 | pred39 | (rb << 20) | (pred << 16) | (ra << 8) | rd`).
    /// Verified in `CuAsm_sm_61 SEL_R_R_R_P`: `SEL R20, R20, R25, P0` = `0x5ca0000001971414`.
    pub fn sel_reg(&mut self, rd: u8, ra: u8, rb: u8, sel_p: PredSm6x, ctrl: CtrlSm6x) {
        let w = 0x5CA0_0000_0000_0000
            | sel_p.raw_at_39()
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    // ------------------------------------------------------------------------
    // Integer arithmetic & bitwise
    // ------------------------------------------------------------------------

    /// `IADD{.X} Rd{.CC}, {-}Ra, {-}Rb` (`0x5c10_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 IADD_R_R_R`: `.CC` = bit 47, `.X` = bit 43, `neg_b` = 48, `neg_a` = 49.
    pub fn iadd_reg_ex(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        cc: bool,
        carry_in: bool,
        neg_a: bool,
        neg_b: bool,
        ctrl: CtrlSm6x,
    ) {
        let w = 0x5C10_0000_0000_0000
            | ((neg_a as u64) << 49)
            | ((neg_b as u64) << 48)
            | ((cc as u64) << 47)
            | ((carry_in as u64) << 43)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    #[inline]
    pub fn iadd_reg(&mut self, rd: u8, ra: u8, rb: u8, ctrl: CtrlSm6x) {
        self.iadd_reg_ex(rd, ra, rb, false, false, false, false, ctrl);
    }

    /// `IADD{.X} Rd{.CC}, Ra, imm20` (`0x3810_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 IADD_R_R_II`: `IADD R4, R3, -0x1` = `0x3910007ffff70304`.
    pub fn iadd_imm20_ex(
        &mut self,
        rd: u8,
        ra: u8,
        imm: i32,
        cc: bool,
        carry_in: bool,
        ctrl: CtrlSm6x,
    ) {
        let w = 0x3810_0000_0000_0000
            | ((cc as u64) << 47)
            | ((carry_in as u64) << 43)
            | enc_s20(imm)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    #[inline]
    pub fn iadd_imm(&mut self, rd: u8, ra: u8, imm: i32, ctrl: CtrlSm6x) {
        if imm >= -(1 << 19) && imm < (1 << 19) {
            self.iadd_imm20_ex(rd, ra, imm, false, false, ctrl);
        } else {
            self.iadd32i(rd, ra, imm as u32, false, false, ctrl);
        }
    }

    /// `IADD32I{.X} Rd{.CC}, Ra, imm32` (`0x1c00_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 IADD32I_R_R_II` & `envytools`: `.CC` = bit 52, `.X` = bit 53.
    pub fn iadd32i(&mut self, rd: u8, ra: u8, imm: u32, cc: bool, carry_in: bool, ctrl: CtrlSm6x) {
        let w = 0x1C00_0000_0000_0000
            | ((carry_in as u64) << 53)
            | ((cc as u64) << 52)
            | ((imm as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `IADD3{.X} Rd{.CC}, Ra, Rb, Rc` (`0x5cc0_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 IADD3_R_R_R_R`: `IADD3 R15, R13, R15, R16` = `0x5cc0008000f70d0f`.
    pub fn iadd3_reg(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        rc: u8,
        cc: bool,
        carry_in: bool,
        ctrl: CtrlSm6x,
    ) {
        let w = 0x5CC0_0000_0000_0000
            | ((carry_in as u64) << 48)
            | ((cc as u64) << 47)
            | ((rc as u64) << 39)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `ISCADD Rd{.CC}, Ra, Rb, shift` (`Rd = (Ra << shift) + Rb`).
    /// Verified in `CuAsm_sm_61 ISCADD_R_R_R_II`: `ISCADD R2.CC, R7, R4, 0x6` = `0x5c18830000470702`.
    pub fn iscadd(&mut self, rd: u8, ra: u8, rb: u8, shift: u8, cc: bool, ctrl: CtrlSm6x) {
        assert!(shift < 32);
        let w = 0x5C18_0000_0000_0000
            | ((cc as u64) << 47)
            | (((shift & 0x1F) as u64) << 39)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `XMAD{.PSL}{.MRG}{.mode} Rd{.CC}, Ra{.H1}, Rb{.H1}, Rc` (`0x5b00_0000_0000_0000`).
    /// Verified 64/64 bits against `CuAsm_sm_61 XMAD_R_R_R_R` & `envytools gm107.c:2031`:
    /// - `a_h1` = bit 53, `mode` = bits `[50..53]`, `a_signed` = bit 48, `b_signed` = bit 49,
    /// - `cc` = bit 47, `Rc` = `[39..47]`, `x` = bit 38, `mrg` = bit 37, `psl` = bit 36, `b_h1` = bit 35.
    #[allow(clippy::too_many_arguments)]
    pub fn xmad_reg(
        &mut self,
        rd: u8,
        ra: u8,
        a_h1: bool,
        rb: u8,
        b_h1: bool,
        rc: u8,
        psl: bool,
        mrg: bool,
        mode: XmadMode,
        ctrl: CtrlSm6x,
    ) {
        let w = 0x5B00_0000_0000_0000
            | ((a_h1 as u64) << 53)
            | ((mode as u64) << 50)
            | ((rc as u64) << 39)
            | ((mrg as u64) << 37)
            | ((psl as u64) << 36)
            | ((b_h1 as u64) << 35)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `XMAD{.PSL}{.mode} Rd, Ra{.H1}, imm16, Rc` (`0x3600_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 XMAD_R_R_II_R`: `XMAD R10, R9, 0x500, RZ` = `0x36007f805007090a`.
    #[allow(clippy::too_many_arguments)]
    pub fn xmad_imm16(
        &mut self,
        rd: u8,
        ra: u8,
        a_h1: bool,
        imm16: u16,
        rc: u8,
        psl: bool,
        mode: XmadMode,
        ctrl: CtrlSm6x,
    ) {
        let w = 0x3600_0000_0000_0000
            | ((a_h1 as u64) << 53)
            | ((mode as u64) << 50)
            | ((rc as u64) << 39)
            | ((psl as u64) << 36)
            | ((imm16 as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `SHL Rd, Ra, Rb` (`0x5c48_0000_0000_0000`, verified `CuAsm_sm_61 SHL_R_R_R`).
    pub fn shl_reg(&mut self, rd: u8, ra: u8, rb: u8, ctrl: CtrlSm6x) {
        let w = 0x5C48_0000_0000_0000
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `SHL Rd, Ra, shift` (`0x3848_0000_0000_0000`, verified `CuAsm_sm_61 SHL_R_R_II`).
    pub fn shl_imm(&mut self, rd: u8, ra: u8, shift: u8, ctrl: CtrlSm6x) {
        assert!(shift < 32);
        let w = 0x3848_0000_0000_0000
            | ((shift as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `SHR{.U32|.S32} Rd, Ra, Rb` (`0x5c28_0000_0000_0000`, bit 48 = signed).
    /// Verified in `CuAsm_sm_61 SHR_R_R_R`.
    pub fn shr_reg(&mut self, rd: u8, ra: u8, rb: u8, signed: bool, ctrl: CtrlSm6x) {
        let w = 0x5C28_0000_0000_0000
            | ((signed as u64) << 48)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `SHR{.U32|.S32} Rd, Ra, shift` (`0x3828_0000_0000_0000`, bit 48 = signed).
    /// Verified in `CuAsm_sm_61 SHR_R_R_II`: `SHR.U32 R5, R3, 0x1` = `0x3828000000170305`.
    pub fn shr_imm(&mut self, rd: u8, ra: u8, shift: u8, signed: bool, ctrl: CtrlSm6x) {
        assert!(shift < 32);
        let w = 0x3828_0000_0000_0000
            | ((signed as u64) << 48)
            | ((shift as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `LOP.{AND|OR|XOR|PASS_B} Rd, Ra, Rb` (`0x5c47_0000_0000_0000`, op `[41..43]`).
    /// Verified in `CuAsm_sm_61 LOP_R_R_R`: `LOP.OR R2, R0, R2` = `0x5c47020000270002`.
    pub fn lop_reg(&mut self, op: LopOp, rd: u8, ra: u8, rb: u8, ctrl: CtrlSm6x) {
        let w = 0x5C47_0000_0000_0000
            | ((op as u64) << 41)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `LOP.{AND|OR|XOR|PASS_B} Rd, Ra, imm20` (`0x3847_0000_0000_0000`, op `[41..43]`).
    /// Verified in `CuAsm_sm_61 LOP_R_R_II`: `LOP.AND R5, R63, 0x7` = `0x3847000000773f05`.
    pub fn lop_imm20(&mut self, op: LopOp, rd: u8, ra: u8, imm: i32, ctrl: CtrlSm6x) {
        let w = 0x3847_0000_0000_0000
            | ((op as u64) << 41)
            | enc_s20(imm)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `LOP32I.{AND|OR|XOR|PASS_B} Rd, Ra, imm32` (`0x0400_0000_0000_0000`, op `[53..55]`).
    /// Verified in `CuAsm_sm_61 LOP32I_R_R_II`: `LOP32I.OR R4, R0, 0x800000` = `0x0420080000070004`.
    pub fn lop32i(&mut self, op: LopOp, rd: u8, ra: u8, imm: u32, ctrl: CtrlSm6x) {
        let w = 0x0400_0000_0000_0000
            | ((op as u64) << 53)
            | ((imm as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `LOP3.LUT Rd, Ra, Rb, Rc, imm8` (`0x5be7_0000_0000_0000 | (rc<<39) | (lut<<28) | (rb<<20)`).
    /// Verified in `CuAsm_sm_61 LOP3_R_R_R_R_II`: `LOP3.LUT R0, R3, R2, R0, 0x80` = `0x5be7000800270300`.
    pub fn lop3_reg(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, lut: u8, ctrl: CtrlSm6x) {
        let w = 0x5BE7_0000_0000_0000
            | ((rc as u64) << 39)
            | ((lut as u64) << 28)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `BFE{.U32|.S32} Rd, Ra, (len << 8) | pos` (`0x3800_0000_0000_0000`, bit 48 = signed).
    /// Verified in `CuAsm_sm_61 BFE_R_R_II`: `BFE.U32 R3, R2, 0x817` = `0x3800000081770203`.
    pub fn bfe_imm(&mut self, rd: u8, ra: u8, pos: u8, len: u8, signed: bool, ctrl: CtrlSm6x) {
        let pos_len = (((len as u32) & 0xFF) << 8) | ((pos as u32) & 0xFF);
        let w = 0x3800_0000_0000_0000
            | ((signed as u64) << 48)
            | ((pos_len as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `BFE{.U32|.S32} Rd, Ra, Rb` (`0x5c00_0000_0000_0000`, bit 48 = signed).
    /// Verified in `CuAsm_sm_61 BFE_R_R_R`: `BFE.U32 R12, R11, R33` = `0x5c00000002170b0c`.
    pub fn bfe_reg(&mut self, rd: u8, ra: u8, rb: u8, signed: bool, ctrl: CtrlSm6x) {
        let w = 0x5C00_0000_0000_0000
            | ((signed as u64) << 48)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `PRMT Rd, Ra, sel16, Rc` (`0x36c0_0000_0000_0000`, mode = 0 default byte permute).
    /// Verified in `CuAsm_sm_61 PRMT_R_R_II_R`: `PRMT R11, R0, 0x1054, R11` = `0x36c005810547000b`.
    pub fn prmt_imm(&mut self, rd: u8, ra: u8, sel16: u16, rc: u8, ctrl: CtrlSm6x) {
        let w = 0x36C0_0000_0000_0000
            | ((rc as u64) << 39)
            | ((sel16 as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    // ------------------------------------------------------------------------
    // Predicates: ISETP & FSETP
    // ------------------------------------------------------------------------

    /// `ISETP.cmp.{U32|S32}.op Pd, PT, Ra, Rb, Pp` (`0x5b60_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 ISETP_P_P_R_R_P`: `ISETP.NE.AND P0, PT, R0, R2, PT` = `0x5b6b038000270007`.
    #[allow(clippy::too_many_arguments)]
    pub fn isetp_reg(
        &mut self,
        pd: u8,
        cmp: IntCmpSm6x,
        signed: bool,
        ra: u8,
        rb: u8,
        pp: PredSm6x,
        bool_op: PredBoolOp,
        ctrl: CtrlSm6x,
    ) {
        assert!(pd < 7);
        let w = 0x5B60_0000_0000_0000
            | ((cmp as u64) << 49)
            | ((signed as u64) << 48)
            | ((bool_op as u64) << 45)
            | pp.raw_at_39()
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | ((pd as u64) << 3)
            | 7u64; // Pd1 = PT
        self.push(w, ctrl);
    }

    /// `ISETP.cmp.{U32|S32}.op Pd, PT, Ra, imm20, Pp` (`0x3660_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 ISETP_P_P_R_II_P`: `ISETP.GE.AND P0, PT, R9, 0x1, PT` = `0x366d038000170907`.
    #[allow(clippy::too_many_arguments)]
    pub fn isetp_imm20(
        &mut self,
        pd: u8,
        cmp: IntCmpSm6x,
        signed: bool,
        ra: u8,
        imm: i32,
        pp: PredSm6x,
        bool_op: PredBoolOp,
        ctrl: CtrlSm6x,
    ) {
        assert!(pd < 7);
        let w = 0x3660_0000_0000_0000
            | ((cmp as u64) << 49)
            | ((signed as u64) << 48)
            | ((bool_op as u64) << 45)
            | pp.raw_at_39()
            | enc_s20(imm)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | ((pd as u64) << 3)
            | 7u64;
        self.push(w, ctrl);
    }

    /// `FSETP.cmp.op Pd, PT, Ra, Rb, Pp` (`0x5bb0_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 FSETP_P_P_R_R_P`: `FSETP.NEU.FTZ.AND P0, PT, R0, R3, PT` = `0x5bbd838000370007`.
    #[allow(clippy::too_many_arguments)]
    pub fn fsetp_reg(
        &mut self,
        pd: u8,
        cmp: FloatCmpSm6x,
        ftz: bool,
        ra: u8,
        rb: u8,
        pp: PredSm6x,
        bool_op: PredBoolOp,
        ctrl: CtrlSm6x,
    ) {
        assert!(pd < 7);
        let w = 0x5BB0_0000_0000_0000
            | ((cmp as u64) << 48)
            | ((ftz as u64) << 47)
            | ((bool_op as u64) << 45)
            | pp.raw_at_39()
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | ((pd as u64) << 3)
            | 7u64;
        self.push(w, ctrl);
    }

    // ------------------------------------------------------------------------
    // Floating-point FP32 & SFU & conversions
    // ------------------------------------------------------------------------

    /// `FFMA Rd, Ra, {-}Rb, {-}Rc` (`0x5980_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 FFMA_R_R_R_R`: `FFMA R7, R4, R6, RZ` = `0x59807f8000670407`.
    #[allow(clippy::too_many_arguments)]
    pub fn ffma_ex(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        rc: u8,
        neg_b: bool,
        neg_c: bool,
        ctrl: CtrlSm6x,
    ) {
        let w = 0x5980_0000_0000_0000
            | ((neg_c as u64) << 49)
            | ((neg_b as u64) << 48)
            | ((rc as u64) << 39)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    #[inline]
    pub fn ffma(&mut self, rd: u8, ra: u8, rb: u8, rc: u8, ctrl: CtrlSm6x) {
        self.ffma_ex(rd, ra, rb, rc, false, false, ctrl);
    }

    /// `FADD Rd, {-}Ra, {-}Rb` (`0x5c58_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 FADD_R_R_R`: `neg_a` = bit 48, `neg_b` = bit 45, `ftz` = bit 44.
    pub fn fadd_reg_ex(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        neg_a: bool,
        neg_b: bool,
        ctrl: CtrlSm6x,
    ) {
        let w = 0x5C58_0000_0000_0000
            | ((neg_a as u64) << 48)
            | ((neg_b as u64) << 45)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    #[inline]
    pub fn fadd_reg(&mut self, rd: u8, ra: u8, rb: u8, ctrl: CtrlSm6x) {
        self.fadd_reg_ex(rd, ra, rb, false, false, ctrl);
    }

    /// `FADD32I Rd, {-}Ra, imm32` (`0x0800_0000_0000_0000`, `neg_a` = bit 56).
    /// Verified in `CuAsm_sm_61 FADD32I_R_R_FI`.
    pub fn fadd32i(&mut self, rd: u8, ra: u8, imm: f32, neg_a: bool, ctrl: CtrlSm6x) {
        let w = 0x0800_0000_0000_0000
            | ((neg_a as u64) << 56)
            | ((imm.to_bits() as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `FMUL Rd, Ra, {-}Rb` (`0x5c68_0000_0000_0000`, `neg` = bit 48).
    /// Verified in `CuAsm_sm_61 FMUL_R_R_R`: `FMUL R27, R8, -R19` = `0x5c6900000137081b`.
    pub fn fmul_reg_ex(&mut self, rd: u8, ra: u8, rb: u8, neg: bool, ctrl: CtrlSm6x) {
        let w = 0x5C68_0000_0000_0000
            | ((neg as u64) << 48)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    #[inline]
    pub fn fmul_reg(&mut self, rd: u8, ra: u8, rb: u8, ctrl: CtrlSm6x) {
        self.fmul_reg_ex(rd, ra, rb, false, ctrl);
    }

    /// `FMUL32I Rd, Ra, imm32` (`0x1e00_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 FMUL32I_R_R_FI`: `FMUL32I R11, R11, ln(2)` = `0x1e03f31721870b0b`.
    pub fn fmul32i(&mut self, rd: u8, ra: u8, imm: f32, ctrl: CtrlSm6x) {
        let w = 0x1E00_0000_0000_0000
            | ((imm.to_bits() as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `FMNMX Rd, Ra, Rb, Pp` (`Pp = !PT` for max, `PT` for min).
    /// Verified in `CuAsm_sm_61 FMNMX_R_R_R_P`: `FMNMX R22, RZ, R21, !PT` = `0x5c6007800157ff16`.
    pub fn fmnmx(&mut self, rd: u8, ra: u8, rb: u8, is_max: bool, ctrl: CtrlSm6x) {
        let pp = if is_max { PredSm6x::FALSE } else { PredSm6x::TRUE };
        let w = 0x5C60_0000_0000_0000
            | pp.raw_at_39()
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `RRO.EX2 Rd, Rb` (`0x5c90_0080_0000_0000`).
    /// Maxwell/Pascal (`sm_50`..`sm_61`) `MUFU.EX2` REQUIRES `RRO.EX2` range reduction first!
    /// Verified in `CuAsm_sm_61 RRO_R_R`: `RRO.EX2 R17, R17` = `0x5c90008001170011`.
    pub fn rro_ex2(&mut self, rd: u8, rb: u8, ctrl: CtrlSm6x) {
        let w = 0x5C90_0080_0000_0000
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `RRO.SINCOS Rd, Rb` (`0x5c90_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 RRO_R_R`: `RRO.SINCOS R22, R22` = `0x5c90000001670016`.
    pub fn rro_sincos(&mut self, rd: u8, rb: u8, ctrl: CtrlSm6x) {
        let w = 0x5C90_0000_0000_0000
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `MUFU.op Rd, Ra` (`0x5080_0000_0000_0000 | (op << 20) | (pred << 16) | (ra << 8) | rd`).
    /// Verified in `CuAsm_sm_61 MUFU_R_R`: `MUFU.RSQ R2, R2` = `0x5080000000570202`.
    pub fn mufu(&mut self, op: MufuOpSm6x, rd: u8, ra: u8, ctrl: CtrlSm6x) {
        let w = 0x5080_0000_0000_0000
            | ((op as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `I2F.F32.{U8|U16|U32|S8|S16|S32} Rd, Rb` (`0x5cb8_0000_0000_0000`, `Rb` at `[20..28]`).
    /// Verified in `CuAsm_sm_61 I2F_R_R`:
    /// - `I2F.F32.S32 R2, R2` = `0x5cb8000000272a02`
    /// - `I2F.F32.U32 R4, R32` = `0x5cb8000002070a04`
    /// - `I2F.F32.S8 R30, R29` = `0x5cb8000001d7221e`
    pub fn i2f_f32(&mut self, fmt: IntFmtSm6x, rd: u8, rb: u8, byte_sel: u8, ctrl: CtrlSm6x) {
        assert!(byte_sel < 4);
        let src_bits: u64 = match fmt {
            IntFmtSm6x::U8 => 0x0000,
            IntFmtSm6x::U16 => 0x0400,
            IntFmtSm6x::U32 => 0x0800,
            IntFmtSm6x::S8 => 0x2000,
            IntFmtSm6x::S16 => 0x2400,
            IntFmtSm6x::S32 => 0x2800,
        };
        let dst_f32: u64 = 0x0200;
        let w = 0x5CB8_0000_0000_0000
            | ((byte_sel as u64) << 41)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | src_bits
            | dst_f32
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `F2I.{U32|S32}.F32 Rd, Rb` (`0x5cb0_0000_0000_0000`, `Rb` at `[20..28]`, `rnd`: 0=RN, 1=FLR, 2=CEIL, 3=TRUNC).
    /// Verified in `CuAsm_sm_61 F2I_R_R`: `F2I.S32.F32 R4, R0` = `0x5cb0000000071a04`.
    pub fn f2i_from_f32(&mut self, fmt: IntFmtSm6x, rd: u8, rb: u8, rnd: u8, ctrl: CtrlSm6x) {
        assert!(rnd < 4);
        let dst_bits: u64 = match fmt {
            IntFmtSm6x::U8 => 0x0000,
            IntFmtSm6x::U16 => 0x0100,
            IntFmtSm6x::U32 => 0x0200,
            IntFmtSm6x::S8 => 0x1000,
            IntFmtSm6x::S16 => 0x1100,
            IntFmtSm6x::S32 => 0x1200,
        };
        let src_f32: u64 = 0x0800;
        let w = 0x5CB0_0000_0000_0000
            | ((rnd as u64) << 39)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | dst_bits
            | src_f32
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `F2F.F32.F16 Rd, Rb{.H1}` (`0x5ca8_0000_0000_0000`, verified `CuAsm_sm_61 F2F_R_R`).
    /// `F2F.F32.F16.RZ R19, R2` = `0x5ca8018000270613`; `F2F.F32.F16.RZ R7, R8.H1` = `0x5ca8038000870607`.
    pub fn f2f_f32_from_f16(&mut self, rd: u8, rb: u8, hi_half: bool, ctrl: CtrlSm6x) {
        // dst=F32 (0x200), src=F16 (0x400) -> 0x600; pass/RZ = 0x3<<39 (0x180_0000_0000); H1 = bit 41
        let w = 0x5CA8_0180_0000_0000
            | ((hi_half as u64) << 41)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | 0x0600
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `F2F.F16.F32 Rd, Rb` (`0x5ca8_0000_0000_0000`, verified `CuAsm_sm_61 F2F_R_R`).
    /// `F2F.F16.F32 R0, R0` = `0x5ca8000000070900`.
    pub fn f2f_f16_from_f32(&mut self, rd: u8, rb: u8, ctrl: CtrlSm6x) {
        // dst=F16 (0x100), src=F32 (0x800) -> 0x900
        let w = 0x5CA8_0000_0000_0000
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | 0x0900
            | (rd as u64);
        self.push(w, ctrl);
    }

    // ------------------------------------------------------------------------
    // Target-specialized Pascal instructions: sm_60 FP16x2 & sm_61 IDP.4A
    // ------------------------------------------------------------------------

    /// `HFMA2 Rd, Ra, Rb, Rc` (`0x5d00_0000_0000_0000`, native full-rate 2x FP16 on `sm_60` GP100).
    /// Verified 64/64 bits against `CuAsm_sm_60.txt HFMA2_R_R_R_R` & `envytools gm107.c:1989`:
    /// - `HFMA2 R8, R4, R6, R8` = `0x5d00040000670408`
    /// - `HFMA2 R25, R24.H0_H0, R5.H1_H1, R23.H0_H0` = `0x5d010b9030571819`
    #[allow(clippy::too_many_arguments)]
    pub fn hfma2(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        rc: u8,
        a_swz: H2Swz,
        b_swz: H2Swz,
        c_swz: H2Swz,
        dst_swz: H2Swz,
        ctrl: CtrlSm6x,
    ) {
        assert_eq!(
            self.target,
            PascalTarget::Sm60,
            "HFMA2 is full-rate on sm_60 (GP100) and degraded 1/64-rate on sm_61; refusing to emit on sm_61"
        );
        let w = 0x5D00_0000_0000_0000
            | ((dst_swz as u64) << 49)
            | ((a_swz as u64) << 47)
            | ((rc as u64) << 39)
            | ((c_swz as u64) << 35)
            | ((b_swz as u64) << 28)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `HADD2 Rd, Ra, Rb` (`0x5d10_0000_0000_0000`, native 2x FP16 add on `sm_60` GP100).
    /// Verified in `CuAsm_sm_60.txt HADD2_R_R_R`: `HADD2 R25, R26, R4` = `0x5d10000000471a19`.
    pub fn hadd2(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        a_swz: H2Swz,
        b_swz: H2Swz,
        dst_swz: H2Swz,
        ctrl: CtrlSm6x,
    ) {
        assert_eq!(
            self.target,
            PascalTarget::Sm60,
            "HADD2 is full-rate on sm_60 (GP100) and degraded on sm_61"
        );
        let w = 0x5D10_0000_0000_0000
            | ((dst_swz as u64) << 49)
            | ((a_swz as u64) << 47)
            | ((b_swz as u64) << 28)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `HMUL2 Rd, Ra, Rb` (`0x5d08_0000_0000_0000`, native 2x FP16 multiply on `sm_60` GP100).
    /// Verified in `CuAsm_sm_60.txt HMUL2_R_R_R`: `HMUL2 R7, R5, R4.H0_H0` = `0x5d08000020470507`.
    pub fn hmul2(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        a_swz: H2Swz,
        b_swz: H2Swz,
        dst_swz: H2Swz,
        ctrl: CtrlSm6x,
    ) {
        assert_eq!(
            self.target,
            PascalTarget::Sm60,
            "HMUL2 is full-rate on sm_60 (GP100) and degraded on sm_61"
        );
        let w = 0x5D08_0000_0000_0000
            | ((dst_swz as u64) << 49)
            | ((a_swz as u64) << 47)
            | ((b_swz as u64) << 28)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `IDP.4A.{U8|S8}.{U8|S8} Rd, Ra, Rb, Rc` (`0x53f8_0000_0000_0000`, `sm_61` ONLY!).
    /// Computes exact 4-way 8-bit integer dot product accumulated into 32-bit `Rc`:
    /// `Rd = sum_{i=0..4} a_byte[i] * b_byte[i] + Rc`.
    /// Verified 64/64 bits against `CuAsm_sm_61.txt IDP_R_R_R_R` & `envytools gm107.c:2040`:
    /// - `IDP.4A.S8.S8 R32, R53, R30, R32` = `0x53fa900001e73520`
    /// - `IDP.4A.U8.U8 R9, R15, R15, R9`   = `0x53f8048000f70f09`
    pub fn idp4a(
        &mut self,
        rd: u8,
        ra: u8,
        rb: u8,
        rc: u8,
        a_signed: bool,
        b_signed: bool,
        ctrl: CtrlSm6x,
    ) {
        assert_eq!(
            self.target,
            PascalTarget::Sm61,
            "IDP.4A is NOT supported on sm_60 (Tesla P100 GP100); requires sm_61"
        );
        let w = 0x53F8_0000_0000_0000
            | ((a_signed as u64) << 49)
            | ((b_signed as u64) << 47)
            | ((rc as u64) << 39)
            | ((rb as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    // ------------------------------------------------------------------------
    // Memory: LDG.E, STG.E, LDS, STS
    // ------------------------------------------------------------------------

    /// `LDG.E{.cache}{.size} Rd, [Raddr + off24]` (`0xeed0_2000_0000_0000`, bit 45 = `.E`).
    /// Verified in `CuAsm_sm_61 LDG_R_ARI`:
    /// - `LDG.E R2, [R2]`           = `0xeed4200000070202`
    /// - `LDG.E.CI.128 R12, [R12]`  = `0xeed6a00000070c0c`
    pub fn ldg_e(
        &mut self,
        size: MemSizeSm6x,
        cache: LdgCache,
        rd: u8,
        addr_reg: u8,
        off24: i32,
        ctrl: CtrlSm6x,
    ) {
        assert!(addr_reg % 2 == 0, "LDG.E 64-bit address register R{addr_reg} must be even");
        assert!(off24 >= -(1 << 23) && off24 < (1 << 23));
        let off_u = (off24 as u32) & 0xFF_FFFF;
        let w = 0xEED0_2000_0000_0000
            | ((size as u64) << 48)
            | ((cache as u64) << 46)
            | ((off_u as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((addr_reg as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `STG.E{.size} [Raddr + off24], Rsrc` (`0xeed8_2000_0000_0000`, bit 45 = `.E`).
    /// Verified in `CuAsm_sm_61 STG_ARI_R`: `STG.E [R4], R6` = `0xeedc200000070406`.
    pub fn stg_e(
        &mut self,
        size: MemSizeSm6x,
        addr_reg: u8,
        src_reg: u8,
        off24: i32,
        ctrl: CtrlSm6x,
    ) {
        assert!(addr_reg % 2 == 0, "STG.E 64-bit address register R{addr_reg} must be even");
        assert!(off24 >= -(1 << 23) && off24 < (1 << 23));
        let off_u = (off24 as u32) & 0xFF_FFFF;
        let w = 0xEED8_2000_0000_0000
            | ((size as u64) << 48)
            | ((off_u as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((addr_reg as u64) << 8)
            | (src_reg as u64);
        self.push(w, ctrl);
    }

    /// `LDS{.size} Rd, [Raddr + off24]` (`0xef48_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 LDS_R_ARI`: `LDS R100, [R65]` = `0xef4c000000074164`.
    pub fn lds(
        &mut self,
        size: MemSizeSm6x,
        rd: u8,
        addr_reg: u8,
        off24: i32,
        ctrl: CtrlSm6x,
    ) {
        assert!(off24 >= -(1 << 23) && off24 < (1 << 23));
        let off_u = (off24 as u32) & 0xFF_FFFF;
        let w = 0xEF48_0000_0000_0000
            | ((size as u64) << 48)
            | ((off_u as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((addr_reg as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    /// `STS{.size} [Raddr + off24], Rsrc` (`0xef58_0000_0000_0000`).
    /// Verified in `CuAsm_sm_61 STS_ARI_R`: `STS.128 [R7+0x200], R28` = `0xef5e00002007071c`.
    pub fn sts(
        &mut self,
        size: MemSizeSm6x,
        addr_reg: u8,
        src_reg: u8,
        off24: i32,
        ctrl: CtrlSm6x,
    ) {
        assert!(off24 >= -(1 << 23) && off24 < (1 << 23));
        let off_u = (off24 as u32) & 0xFF_FFFF;
        let w = 0xEF58_0000_0000_0000
            | ((size as u64) << 48)
            | ((off_u as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((addr_reg as u64) << 8)
            | (src_reg as u64);
        self.push(w, ctrl);
    }

    // ------------------------------------------------------------------------
    // Warp-lockstep shuffle (NO .sync mask on Maxwell/Pascal!)
    // ------------------------------------------------------------------------

    /// `SHFL.{IDX|UP|DOWN|BFLY} PT, Rd, Ra, imm5, clamp13` (`0xef17_0000_3000_0000`).
    /// Verified 64/64 bits against `CuAsm_sm_61 SHFL_P_R_R_II_II`:
    /// - `SHFL.BFLY PT, R0, R14, 0x1, 0x1f` = `0xef17007cf0170e00`
    /// - `SHFL.IDX  PT, R12, R8, 0x1f, 0x1f` = `0xef17007c31f7080c`
    pub fn shfl_imm(
        &mut self,
        mode: ShflModeSm6x,
        rd: u8,
        ra: u8,
        lane_or_delta: u8,
        clamp13: u16,
        ctrl: CtrlSm6x,
    ) {
        assert!(lane_or_delta < 32 && clamp13 < (1 << 13));
        let w = 0xEF17_0000_3000_0000
            | ((clamp13 as u64) << 34)
            | ((mode as u64) << 30)
            | ((lane_or_delta as u64) << 20)
            | (self.pred_guard.raw() << 16)
            | ((ra as u64) << 8)
            | (rd as u64);
        self.push(w, ctrl);
    }

    #[inline]
    pub fn shfl_bfly(&mut self, rd: u8, ra: u8, xor_mask: u8, ctrl: CtrlSm6x) {
        self.shfl_imm(ShflModeSm6x::Bfly, rd, ra, xor_mask, 0x1F, ctrl);
    }

    #[inline]
    pub fn shfl_down(&mut self, rd: u8, ra: u8, delta: u8, ctrl: CtrlSm6x) {
        self.shfl_imm(ShflModeSm6x::Down, rd, ra, delta, 0x1F, ctrl);
    }

    #[inline]
    pub fn shfl_idx(&mut self, rd: u8, ra: u8, src_lane: u8, ctrl: CtrlSm6x) {
        self.shfl_imm(ShflModeSm6x::Idx, rd, ra, src_lane, 0x1F, ctrl);
    }

    // ------------------------------------------------------------------------
    // Composite integer & math macros (XMAD 32/64-bit, 64-bit pointer add, warp ops)
    // ------------------------------------------------------------------------

    /// Exact unsigned 32x32+32 -> 32-bit MAC using 3 native Pascal `XMAD` instructions:
    /// `dst = (a * b + acc) mod 2^32`.
    /// `tmp` must not alias `a` or `b` (`dst` may alias `tmp`, `a`, `b`, or `acc`).
    pub fn emit_mul32_add_xmad(&mut self, dst: u8, a: u8, b: u8, acc: u8, tmp: u8) {
        self.xmad_reg(tmp, a, false, b, false, acc, false, false, XmadMode::Default, CtrlSm6x::alu());
        self.xmad_reg(tmp, a, true, b, false, tmp, true, false, XmadMode::Default, CtrlSm6x::alu());
        self.xmad_reg(dst, a, false, b, true, tmp, true, false, XmadMode::Default, CtrlSm6x::alu());
    }

    /// Exact unsigned 32x32 -> 64-bit product `(dst_lo, dst_hi) = (u64)a * (u64)b` via `XMAD`.
    /// Uses 4 `XMAD` partial products + `ISCADD.CC` + `SHR.U32` + `IADD.X` — exact for all
    /// `(a, b) in [0..=u32::MAX]^2`. Scratch `t0, t1, t2` must be distinct from `dst_lo, dst_hi, a, b`.
    pub fn emit_mul32x32_u64_xmad(
        &mut self,
        dst_lo: u8,
        dst_hi: u8,
        a: u8,
        b: u8,
        t0: u8,
        t1: u8,
        t2: u8,
    ) {
        // t0 = a_lo * b_lo, t1 = a_hi * b_lo, t2 = a_lo * b_hi, dst_hi = a_hi * b_hi
        self.xmad_reg(t0, a, false, b, false, RZ, false, false, XmadMode::Default, CtrlSm6x::stall(1));
        self.xmad_reg(t1, a, true, b, false, RZ, false, false, XmadMode::Default, CtrlSm6x::stall(1));
        self.xmad_reg(t2, a, false, b, true, RZ, false, false, XmadMode::Default, CtrlSm6x::stall(1));
        self.xmad_reg(dst_hi, a, true, b, true, RZ, false, false, XmadMode::Default, CtrlSm6x::alu());
        // Step 1: dst_lo.CC = (t1 << 16) + t0; dst_hi += (t1 >> 16) + carry
        self.iscadd(dst_lo, t1, t0, 16, true, CtrlSm6x::stall(1));
        self.shr_imm(t0, t1, 16, false, CtrlSm6x::alu());
        self.iadd_reg_ex(dst_hi, dst_hi, t0, false, true, false, false, CtrlSm6x::alu());
        // Step 2: dst_lo.CC = (t2 << 16) + dst_lo; dst_hi += (t2 >> 16) + carry
        self.iscadd(dst_lo, t2, dst_lo, 16, true, CtrlSm6x::stall(1));
        self.shr_imm(t0, t2, 16, false, CtrlSm6x::alu());
        self.iadd_reg_ex(dst_hi, dst_hi, t0, false, true, false, false, CtrlSm6x::alu());
    }

    /// 64-bit unsigned addition `(ptr_lo, ptr_lo+1) += (add_lo, add_hi)` via `IADD.CC` + `IADD.X`.
    pub fn emit_add64_reg64(&mut self, ptr_lo: u8, add_lo: u8, add_hi: u8) {
        self.iadd_reg_ex(ptr_lo, ptr_lo, add_lo, true, false, false, false, CtrlSm6x::alu());
        self.iadd_reg_ex(ptr_lo + 1, ptr_lo + 1, add_hi, false, true, false, false, CtrlSm6x::alu());
    }

    /// 64-bit unsigned addition `(ptr_lo, ptr_lo+1) += add_u32 as u64`.
    pub fn emit_add64_u32(&mut self, ptr_lo: u8, add_u32: u8) {
        self.iadd_reg_ex(ptr_lo, ptr_lo, add_u32, true, false, false, false, CtrlSm6x::alu());
        self.iadd_reg_ex(ptr_lo + 1, ptr_lo + 1, RZ, false, true, false, false, CtrlSm6x::alu());
    }

    /// 64-bit unsigned addition `(ptr_lo, ptr_lo+1) += imm32 as u64`.
    pub fn emit_add64_imm(&mut self, ptr_lo: u8, imm: u32) {
        self.iadd32i(ptr_lo, ptr_lo, imm, true, false, CtrlSm6x::alu());
        self.iadd_reg_ex(ptr_lo + 1, ptr_lo + 1, RZ, false, true, false, false, CtrlSm6x::alu());
    }

    /// Warp-wide FP32 butterfly sum across all 32 lanes (lockstep `SHFL.BFLY`, no `.sync` mask).
    pub fn emit_warp_sum_f32(&mut self, val: u8, tmp: u8, wr_bar: u8) {
        for delta in [16u8, 8, 4, 2, 1] {
            self.shfl_bfly(tmp, val, delta, CtrlSm6x::stall(5).with_wr(wr_bar));
            self.fadd_reg(val, val, tmp, CtrlSm6x::alu().wait_bar(wr_bar));
        }
    }

    /// Warp-wide FP32 butterfly max across all 32 lanes.
    pub fn emit_warp_max_f32(&mut self, val: u8, tmp: u8, wr_bar: u8) {
        for delta in [16u8, 8, 4, 2, 1] {
            self.shfl_bfly(tmp, val, delta, CtrlSm6x::stall(5).with_wr(wr_bar));
            self.fmnmx(val, val, tmp, true, CtrlSm6x::alu().wait_bar(wr_bar));
        }
    }

    /// Warp-wide FP32 argmax over `(val, idx)` using `(tmp_v, tmp_i)` and predicate `P0`.
    pub fn emit_warp_argmax_f32(&mut self, val: u8, idx: u8, tmp_v: u8, tmp_i: u8, wr_bar: u8) {
        for delta in [16u8, 8, 4, 2, 1] {
            self.shfl_bfly(tmp_v, val, delta, CtrlSm6x::stall(1).with_wr(wr_bar));
            self.shfl_bfly(tmp_i, idx, delta, CtrlSm6x::stall(5).with_wr(wr_bar));
            self.fsetp_reg(
                0,
                FloatCmpSm6x::Gt,
                false,
                tmp_v,
                val,
                PredSm6x::TRUE,
                PredBoolOp::And,
                CtrlSm6x::pred().wait_bar(wr_bar),
            );
            self.sel_reg(val, tmp_v, val, PredSm6x::p(0), CtrlSm6x::stall(1));
            self.sel_reg(idx, tmp_i, idx, PredSm6x::p(0), CtrlSm6x::alu());
        }
    }

    /// Full 24-bit FP32 `dst = rsqrt(x)` (`MUFU.RSQ` + 1 Newton-Raphson refinement step).
    pub fn emit_rsqrt_nr_f32(&mut self, dst: u8, x: u8, t1: u8, t2: u8, t3: u8, wr_bar: u8) {
        self.mufu(MufuOpSm6x::Rsq, dst, x, CtrlSm6x::stall(5).with_wr(wr_bar));
        self.mov_f32(t2, -0.5, CtrlSm6x::stall(1));
        self.mov_f32(t3, 1.5, CtrlSm6x::alu());
        self.fmul_reg(t1, dst, dst, CtrlSm6x::alu().wait_bar(wr_bar));
        self.fmul_reg(t2, x, t2, CtrlSm6x::alu());
        self.ffma(t1, t2, t1, t3, CtrlSm6x::alu());
        self.fmul_reg(dst, dst, t1, CtrlSm6x::alu());
    }

    /// Full FP32 `dst = 1.0 / (1.0 + exp2(-x * LOG2_E))`.
    /// `dst` may alias `x`; `tmp` and `one_tmp` must be distinct from each other and from `x`.
    pub fn emit_sigmoid_f32(&mut self, dst: u8, x: u8, tmp: u8, one_tmp: u8, wr_bar: u8) {
        self.fmul32i(tmp, x, -std::f32::consts::LOG2_E, CtrlSm6x::alu());
        self.rro_ex2(tmp, tmp, CtrlSm6x::alu());
        self.mufu(MufuOpSm6x::Ex2, tmp, tmp, CtrlSm6x::stall(5).with_wr(wr_bar));
        self.mov_f32(one_tmp, 1.0, CtrlSm6x::alu());
        self.fadd_reg(tmp, tmp, one_tmp, CtrlSm6x::alu().wait_bar(wr_bar));
        self.mufu(MufuOpSm6x::Rcp, dst, tmp, CtrlSm6x::stall(5).with_wr(wr_bar));
        self.nop(CtrlSm6x::stall(1).wait_bar(wr_bar));
    }

    // ------------------------------------------------------------------------
    // Finalization: resolve branch offsets across 32-byte bundles & emit bytes
    // ------------------------------------------------------------------------

    /// Resolve all `BRA`/`SSY` byte offsets (skipping control words at `addr % 32 == 0`),
    /// pack instructions into 32-byte bundles (`1x ctrl + 3x insn`), and pad to a
    /// 128-byte (4-bundle) boundary for Pascal I-cache fetch alignment.
    pub fn finish(mut self) -> Vec<u8> {
        // Resolve branch/SSY fixups BEFORE padding.
        for f in &self.fixups {
            let target_idx = self.labels[f.label.0]
                .unwrap_or_else(|| panic!("unbound label {}", f.label.0));
            assert!(
                target_idx < self.insns.len(),
                "label {} bound at end of stream without target instruction",
                f.label.0
            );
            let src_off = insn_byte_offset(f.insn_idx) as i64;
            let dst_off = insn_byte_offset(target_idx) as i64;
            debug_assert_ne!(dst_off % 32, 0, "branch target must never land on a control word");
            let rel = dst_off - (src_off + 8);
            assert!(
                (-(1i64 << 23)..(1i64 << 23)).contains(&rel),
                "branch offset {rel} exceeds signed 24-bit range"
            );
            let rel24 = ((rel as i32) as u32) & 0xFF_FFFF;
            match f.kind {
                FixupKind::Bra | FixupKind::Ssy => {
                    self.insns[f.insn_idx].0 |= (rel24 as u64) << 20;
                }
            }
        }

        // Pad to full 3-instruction bundles (32 bytes each) and 128-byte total alignment
        // (4 bundles = 12 instructions).
        const NOP_WORD: u64 = 0x50B0_0000_0007_0F00;
        while self.insns.len() % 12 != 0 || self.insns.is_empty() {
            self.insns.push((NOP_WORD, CtrlSm6x::PAD));
        }

        let num_bundles = self.insns.len() / 3;
        let mut out = Vec::with_capacity(num_bundles * 32);
        for b in 0..num_bundles {
            let (i0, c0) = self.insns[b * 3];
            let (i1, c1) = self.insns[b * 3 + 1];
            let (i2, c2) = self.insns[b * 3 + 2];
            let cw = pack_control_word(c0, c1, c2);
            out.extend_from_slice(&cw.to_le_bytes());
            out.extend_from_slice(&i0.to_le_bytes());
            out.extend_from_slice(&i1.to_le_bytes());
            out.extend_from_slice(&i2.to_le_bytes());
        }
        out
    }

    /// Finalize into a [`GeneratedKernelSm6x`] descriptor.
    pub fn finish_kernel(
        self,
        name: impl Into<String>,
        regs: u32,
        barriers: u32,
        smem_bytes: u32,
        block_x: u16,
    ) -> GeneratedKernelSm6x {
        let target = self.target;
        GeneratedKernelSm6x {
            name: name.into(),
            target,
            code: self.finish(),
            regs,
            barriers,
            smem_bytes,
            block_x,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn first_insn(asm: Sm6xAsm) -> u64 {
        let bytes = asm.finish();
        assert_eq!(bytes.len() % 32, 0);
        assert_eq!(bytes.len() % 128, 0);
        u64::from_le_bytes(bytes[8..16].try_into().unwrap())
    }

    /// Cross-check 30+ instructions bit-for-bit against real `nvdisasm` golden hex encodings
    /// extracted from `CuAssembler` `DefaultInsAsmRepos.sm_60.txt` and `DefaultInsAsmRepos.sm_61.txt`.
    #[test]
    fn golden_nvdisasm_sm61_and_sm60_opcode_vectors() {
        // 1. NOP, EXIT, SYNC, BAR.SYNC 0x0, BRA .
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.nop(CtrlSm6x::stall(1));
        assert_eq!(first_insn(a), 0x50B0_0000_0007_0F00);

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.exit(CtrlSm6x::stall(5));
        assert_eq!(first_insn(a), 0xE300_0000_0007_000F);

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.sync(CtrlSm6x::stall(5));
        assert_eq!(first_insn(a), 0xF0F8_0000_0007_000F);

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.bar_sync(0, CtrlSm6x::stall(5));
        assert_eq!(first_insn(a), 0xF0A8_1B80_0007_0000);

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.bra_self();
        assert_eq!(first_insn(a), 0xE240_0FFF_FF87_000F);

        // 2. S2R: SR_CTAID.X, SR_TID.X, SR_LANEID
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.s2r(0, SR_CTAID_X, CtrlSm6x::stall(1).with_wr(0));
        assert_eq!(first_insn(a), 0xF0C8_0000_0257_0000);

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.s2r(2, SR_TID_X, CtrlSm6x::stall(1).with_wr(0));
        assert_eq!(first_insn(a), 0xF0C8_0000_0217_0002);

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.s2r(6, SR_LANEID, CtrlSm6x::stall(1).with_wr(0));
        assert_eq!(first_insn(a), 0xF0C8_0000_0007_0006);

        // 3. MOV (c[0x0][0x140], reg, imm20) & MOV32I
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.ld_param32(2, 0x00, CtrlSm6x::stall(1));
        assert_eq!(first_insn(a), 0x4C98_0780_0507_0002); // MOV R2, c[0x0][0x140]

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.mov_reg(0, 2, CtrlSm6x::stall(1));
        assert_eq!(first_insn(a), 0x5C98_0780_0027_0000); // MOV R0, R2

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.mov_imm20(10, 1, CtrlSm6x::stall(1));
        assert_eq!(first_insn(a), 0x3898_0780_0017_000A); // MOV R10, 0x1

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.guarded(PredSm6x::not_p(0), |a| a.mov32i(7, 0xFFFF_FFC0, CtrlSm6x::stall(1)));
        assert_eq!(first_insn(a), 0x010F_FFFF_FC08_F007); // @!P0 MOV32I R7, 0xffffffc0

        // 4. IADD, IADD.CC, IADD.X, IADD imm20 (-1), IADD32I, IADD3, ISCADD, XMAD
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.iadd_reg_ex(7, 0, 7, true, false, false, false, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5C10_8000_0077_0007); // IADD R7.CC, R0, R7

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.iadd_reg_ex(8, RZ, 8, false, true, false, false, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5C10_0800_0087_FF08); // IADD.X R8, RZ, R8

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.iadd_imm20_ex(4, 3, -1, false, false, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x3910_007F_FFF7_0304); // IADD R4, R3, -0x1

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.iadd32i(10, 3, 0xFFFF_FFFF, false, false, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x1C0F_FFFF_FFF7_030A); // IADD32I R10, R3, -0x1

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.iadd3_reg(15, 13, 15, 16, false, false, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5CC0_0800_00F7_0D0F); // IADD3 R15, R13, R15, R16 (CuAsm_sm_61)

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.iscadd(2, 7, 4, 6, true, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5C18_8300_0047_0702); // ISCADD R2.CC, R7, R4, 0x6

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.xmad_reg(0, 0, true, 5, true, 3, true, false, XmadMode::Cbcc, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5B30_0198_0057_0000); // XMAD.PSL.CBCC R0, R0.H1, R5.H1, R3

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.xmad_imm16(10, 9, false, 0x500, RZ, false, XmadMode::Default, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x3600_7F80_5007_090A); // XMAD R10, R9, 0x500, RZ

        // 5. Shifts, LOP, LOP32I, LOP3.LUT, BFE, PRMT
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.shl_imm(4, 7, 2, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x3848_0000_0027_0704); // SHL R4, R7, 0x2

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.shr_imm(5, 3, 1, false, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x3828_0000_0017_0305); // SHR.U32 R5, R3, 0x1

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.lop_imm20(LopOp::And, 5, 63, 7, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x3847_0000_0077_3F05); // LOP.AND R5, R63, 0x7

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.lop32i(LopOp::Or, 4, 0, 0x0080_0000, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x0420_0800_0007_0004); // LOP32I.OR R4, R0, 0x800000

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.lop3_reg(0, 3, 2, 0, 0x80, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5BE7_0008_0027_0300); // LOP3.LUT R0, R3, R2, R0, 0x80

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.bfe_imm(3, 2, 0x17, 0x08, false, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x3800_0000_8177_0203); // BFE.U32 R3, R2, 0x817

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.prmt_imm(11, 0, 0x1054, 11, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x36C0_0581_0547_000B); // PRMT R11, R0, 0x1054, R11

        // 6. Predicates & SEL
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.isetp_reg(0, IntCmpSm6x::Ne, true, 0, 2, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
        assert_eq!(first_insn(a), 0x5B6B_0380_0027_0007); // ISETP.NE.AND P0, PT, R0, R2, PT

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.fsetp_reg(0, FloatCmpSm6x::Neu, true, 0, 3, PredSm6x::TRUE, PredBoolOp::And, CtrlSm6x::pred());
        assert_eq!(first_insn(a), 0x5BBD_8380_0037_0007); // FSETP.NEU.FTZ.AND P0, PT, R0, R3, PT

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.sel_reg(20, 20, 25, PredSm6x::p(0), CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5CA0_0000_0197_1414); // SEL R20, R20, R25, P0

        // 7. FP32, MUFU, I2F, F2I, F2F
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.ffma(7, 4, 6, RZ, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5980_7F80_0067_0407); // FFMA R7, R4, R6, RZ

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.fmul32i(11, 11, f32::from_bits(0x3F31_7218), CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x1E03_F317_2187_0B0B); // FMUL32I R11, R11, ln(2)

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.fmnmx(22, RZ, 21, true, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5C60_0780_0157_FF16); // FMNMX R22, RZ, R21, !PT

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.mufu(MufuOpSm6x::Rsq, 2, 2, CtrlSm6x::stall(5).with_wr(0));
        assert_eq!(first_insn(a), 0x5080_0000_0057_0202); // MUFU.RSQ R2, R2

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.rro_ex2(17, 17, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5C90_0080_0117_0011); // RRO.EX2 R17, R17

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.rro_sincos(22, 22, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5C90_0000_0167_0016); // RRO.SINCOS R22, R22

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.i2f_f32(IntFmtSm6x::S32, 2, 2, 0, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5CB8_0000_0027_2A02); // I2F.F32.S32 R2, R2

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.f2i_from_f32(IntFmtSm6x::S32, 4, 0, 0, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5CB0_0000_0007_1A04); // F2I.S32.F32 R4, R0

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.f2f_f32_from_f16(19, 2, false, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5CA8_0180_0027_0613); // F2F.F32.F16.RZ R19, R2

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.f2f_f16_from_f32(0, 0, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5CA8_0000_0007_0900); // F2F.F16.F32 R0, R0

        // 8. LDG.E, STG.E, LDS, STS, SHFL
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.ldg_e(MemSizeSm6x::B128, LdgCache::Ci, 12, 12, 0, CtrlSm6x::stall(5).with_wr(0));
        assert_eq!(first_insn(a), 0xEED6_A000_0007_0C0C); // LDG.E.CI.128 R12, [R12]

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.stg_e(MemSizeSm6x::B32, 4, 6, 0, CtrlSm6x::stall(5));
        assert_eq!(first_insn(a), 0xEEDC_2000_0007_0406); // STG.E [R4], R6

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.lds(MemSizeSm6x::B32, 100, 65, 0, CtrlSm6x::stall(5).with_wr(0));
        assert_eq!(first_insn(a), 0xEF4C_0000_0007_4164); // LDS R100, [R65]

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.sts(MemSizeSm6x::B128, 7, 28, 0x200, CtrlSm6x::stall(5));
        assert_eq!(first_insn(a), 0xEF5E_0000_2007_071C); // STS.128 [R7+0x200], R28

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.shfl_bfly(0, 14, 1, CtrlSm6x::stall(5).with_wr(0));
        assert_eq!(first_insn(a), 0xEF17_007C_F017_0E00); // SHFL.BFLY PT, R0, R14, 0x1, 0x1f

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.shfl_idx(12, 8, 31, CtrlSm6x::stall(5).with_wr(0));
        assert_eq!(first_insn(a), 0xEF17_007C_31F7_080C); // SHFL.IDX PT, R12, R8, 0x1f, 0x1f

        // 9. sm_61 ONLY: IDP.4A.S8.S8 & IDP.4A.U8.U8
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.idp4a(32, 53, 30, 32, true, true, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x53FA_9000_01E7_3520); // IDP.4A.S8.S8 R32, R53, R30, R32

        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        a.idp4a(9, 15, 15, 9, false, false, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x53F8_0480_00F7_0F09); // IDP.4A.U8.U8 R9, R15, R15, R9

        // 10. sm_60 ONLY: HFMA2, HADD2, HMUL2
        let mut a = Sm6xAsm::new(PascalTarget::Sm60);
        a.hfma2(8, 4, 6, 8, H2Swz::H0H1, H2Swz::H0H1, H2Swz::H0H1, H2Swz::H0H1, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5D00_0400_0067_0408); // HFMA2 R8, R4, R6, R8

        let mut a = Sm6xAsm::new(PascalTarget::Sm60);
        a.hfma2(25, 24, 5, 23, H2Swz::H0H0, H2Swz::H1H1, H2Swz::H0H0, H2Swz::H0H1, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5D01_0B90_3057_1819); // HFMA2 R25, R24.H0_H0, R5.H1_H1, R23.H0_H0

        let mut a = Sm6xAsm::new(PascalTarget::Sm60);
        a.hadd2(25, 26, 4, H2Swz::H0H1, H2Swz::H0H1, H2Swz::H0H1, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5D10_0000_0047_1A19); // HADD2 R25, R26, R4

        let mut a = Sm6xAsm::new(PascalTarget::Sm60);
        a.hmul2(7, 5, 4, H2Swz::H0H1, H2Swz::H0H0, H2Swz::H0H1, CtrlSm6x::alu());
        assert_eq!(first_insn(a), 0x5D08_0000_2047_0507); // HMUL2 R7, R5, R4.H0_H0
    }

    #[test]
    fn control_word_packing_and_pad_code() {
        assert_eq!(CtrlSm6x::PAD.encode(), 0x7E0);
        let pad_cw = pack_control_word(CtrlSm6x::PAD, CtrlSm6x::PAD, CtrlSm6x::PAD);
        // Matches CuSMVersion.PadBytes_5x_6x = e00700fc00801f00 (little-endian u64 = 0x001f_8000_fc00_07e0)
        assert_eq!(pad_cw, 0x001F_8000_FC00_07E0);

        let c0 = CtrlSm6x::stall(5).with_wr(2).wait_bar(0);
        let c1 = CtrlSm6x::stall(13).with_yield().with_rd(4).with_wait(0b10_0101);
        let c2 = CtrlSm6x::stall(1).with_reuse(0x5);
        let cw = pack_control_word(c0, c1, c2);
        assert_eq!(unpack_control_word(cw), [c0, c1, c2]);
    }

    #[test]
    fn bra_offsets_skip_control_words_forward_and_backward() {
        let mut a = Sm6xAsm::new(PascalTarget::Sm61);
        let l_loop = a.new_label();
        let l_exit = a.new_label();

        // idx 0 -> byte 0x08
        a.nop(CtrlSm6x::stall(1));
        // idx 1 -> byte 0x10 (loop target)
        a.bind_label(l_loop);
        a.nop(CtrlSm6x::stall(1));
        // idx 2 -> byte 0x18 (forward branch across bundle 0->1 control word at 0x20!)
        a.bra(PredSm6x::p(0), l_exit, CtrlSm6x::stall(5));
        // idx 3 -> byte 0x28 (inside bundle 1)
        a.nop(CtrlSm6x::stall(1));
        // idx 4 -> byte 0x30 (backward branch across bundle 1 control word at 0x20 to 0x10!)
        a.bra(PredSm6x::TRUE, l_loop, CtrlSm6x::stall(5));
        // idx 5 -> byte 0x38 (exit target)
        a.bind_label(l_exit);
        a.exit(CtrlSm6x::stall(5));
        a.bra_self();

        let code = a.finish();
        // Forward BRA at idx 2 (0x18) -> target idx 5 (0x38): rel = 0x38 - (0x18 + 8) = +0x18
        let bra_fwd = u64::from_le_bytes(code[0x18..0x20].try_into().unwrap());
        let rel_fwd_raw = ((bra_fwd >> 20) & 0xFF_FFFF) as i32;
        let rel_fwd = (rel_fwd_raw << 8) >> 8;
        assert_eq!(rel_fwd, 0x18);
        assert_eq!((0x18 + 8 + rel_fwd) % 32, 0x18); // lands on 0x38 (% 32 == 24 != 0)

        // Backward BRA at idx 4 (0x30) -> target idx 1 (0x10): rel = 0x10 - (0x30 + 8) = -0x28
        let bra_bwd = u64::from_le_bytes(code[0x30..0x38].try_into().unwrap());
        let rel_bwd_raw = ((bra_bwd >> 20) & 0xFF_FFFF) as i32;
        let rel_bwd = (rel_bwd_raw << 8) >> 8;
        assert_eq!(rel_bwd, -0x28);
        assert_eq!((0x30 + 8 + rel_bwd) % 32, 0x10); // lands on 0x10 (% 32 == 16 != 0)
    }
}
