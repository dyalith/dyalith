//! Pure-Rust bare-metal Volta (GV100 / sm_70) GPU driver client.
//! Talks directly to `/dev/nvidiactl`, `/dev/nvidia<N>`, `/dev/nvidia-uvm` via ioctl/mmap.
//! Compatible with BOTH stock NVIDIA R580 (`nvidia.ko`) and open-source Rust `nvdriver` (`nvidia_rs.ko`).
//!
//! ZERO `libcuda.so`, ZERO `libcublas.so`, ZERO `libcudart.so`.

#![allow(dead_code)]
use std::ffi::CString;
use std::ptr;
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::nv_abi::*;
use crate::qmd_ampere::{QmdV02_04, QmdV03_00, AMPERE_SM80_SASS_VERSION, AMPERE_SM86_SASS_VERSION};
use crate::qmd_ada::{QmdV03_00 as QmdV03_00Ada, ADA_SM89_SASS_VERSION};
use crate::qmd_blackwell::{
    sm_version_to_qmd_sass_version, QmdV05_00, BLACKWELL_SM120_SASS_VERSION,
};
use crate::qmd_maxwell::{QmdV01_07, MAXWELL_SM50_SASS_VERSION, MAXWELL_SM52_SASS_VERSION};
use crate::qmd_pascal::{QmdV02_01, PASCAL_SM60_SASS_VERSION, PASCAL_SM61_SASS_VERSION};
use crate::qmd_turing::{QmdV02_03, TURING_SM75_SASS_VERSION};
use crate::qmd_volta::QmdV02_02;

/// Target GPU architecture family driven by `VoltaDevice` (legacy 4-arch projection kept
/// unchanged for `qwen35_engine.rs` compatibility; see [`GpuArchFamily`] for Maxwell `sm_50`/`sm_52`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuArchKind {
    /// Pascal GP100 datacenter (`sm_60`, Tesla P100 / Quadro GP100, `QMDV02_01`, native FP16x2).
    PascalSm60,
    /// Pascal GP102/GP104/GP106 (`sm_61`, GTX 1070/1080/Ti, TITAN X/Xp, Tesla P40/P4, P102/P104/P106 mining, `QMDV02_01`, native IDP4A).
    PascalSm61,
    /// Volta GV100 (`sm_70`, `QMDV02_02`, proprietary RM).
    VoltaSm70,
    /// Consumer / workstation Blackwell GB20x (`sm_120a`, `QMDV05_00`, open GSP RM).
    BlackwellSm120,
}

impl GpuArchKind {
    #[inline]
    pub const fn is_pascal(self) -> bool {
        matches!(self, Self::PascalSm60 | Self::PascalSm61)
    }
}

/// Complete bare-metal GPU architecture family including Maxwell (`sm_50`, `sm_52`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuArchFamily {
    /// Maxwell 1st-gen GM107/GM108 (`sm_50`, GTX 750 Ti / 750, Quadro K1200 / K2200 / M2000M, Tesla M10, `QMDV01_07`).
    MaxwellSm50,
    /// Maxwell 2nd-gen GM200/GM204/GM206 (`sm_52`, Tesla M40/M60/M4, GTX TITAN X Maxwell, GTX 980 Ti/980/970/960/950, `QMDV01_07`).
    MaxwellSm52,
    /// Pascal GP100 (`sm_60`, Tesla P100 / Quadro GP100, `QMDV02_01`, native FP16x2).
    PascalSm60,
    /// Pascal GP102/GP104/GP106 (`sm_61`, GTX 1070/1080 Ti, Tesla P40/P4, P102/P104/P106 mining, `QMDV02_01`, native IDP4A).
    PascalSm61,
    /// Volta GV100 (`sm_70`, `QMDV02_02`, proprietary RM).
    VoltaSm70,
    /// Turing TU102/TU104/TU106/TU116/TU117 (`sm_75`, Tesla T4, RTX 20x0/2080 Ti 22GB mod,
    /// Quadro RTX, GTX 16x0, CMP 30HX/40HX/50HX, `QMDV02_03`, open GSP RM).
    /// *(Note: CMP 90HX `0x220D` is Ampere GA102 `sm_86`, NOT Turing `sm_75`.)*
    TuringSm75,
    /// Ampere GA100 (`sm_80`, A100 40/80 GB, A30, A800, CMP 170HX, `QMDV03_00`, 164 KiB SMEM, FP64 DMMA).
    AmpereSm80,
    /// Ampere GA102/GA103/GA104/GA106/GA107 (`sm_86`, RTX 3090/3080/3070/3060, RTX A6000/A5000/A4000, A40, A10, `QMDV03_00`, 100 KiB SMEM).
    AmpereSm86,
    /// Ada Lovelace AD102/AD103/AD104/AD106/AD107 (`sm_89`, `QMDV03_00`, open GSP RM).
    AdaSm89,
    /// Consumer / workstation Blackwell GB20x (`sm_120a`, `QMDV05_00`, open GSP RM).
    BlackwellSm120,
}

impl GpuArchFamily {
    #[inline]
    pub const fn is_maxwell(self) -> bool {
        matches!(self, Self::MaxwellSm50 | Self::MaxwellSm52)
    }

    #[inline]
    pub const fn is_pascal(self) -> bool {
        matches!(self, Self::PascalSm60 | Self::PascalSm61)
    }

    #[inline]
    pub const fn is_turing(self) -> bool {
        matches!(self, Self::TuringSm75)
    }

    #[inline]
    pub const fn is_maxwell_or_pascal(self) -> bool {
        self.is_maxwell() || self.is_pascal()
    }

    #[inline]
    pub const fn is_ampere(self) -> bool {
        matches!(self, Self::AmpereSm80 | Self::AmpereSm86)
    }

    pub const fn is_ada(self) -> bool {
        matches!(self, Self::AdaSm89)
    }

    #[inline]
    pub const fn arch_tag(self) -> &'static str {
        match self {
            Self::MaxwellSm50 => "sm_50",
            Self::MaxwellSm52 => "sm_52",
            Self::PascalSm60 => "sm_60",
            Self::PascalSm61 => "sm_61",
            Self::VoltaSm70 => "sm_70",
            Self::TuringSm75 => "sm_75",
            Self::AmpereSm80 => "sm_80",
            Self::AmpereSm86 => "sm_86",
            Self::AdaSm89 => "sm_89",
            Self::BlackwellSm120 => "sm_120a",
        }
    }

    #[inline]
    pub const fn to_legacy_kind(self) -> Option<GpuArchKind> {
        match self {
            Self::PascalSm60 => Some(GpuArchKind::PascalSm60),
            Self::PascalSm61 => Some(GpuArchKind::PascalSm61),
            Self::VoltaSm70 => Some(GpuArchKind::VoltaSm70),
            Self::BlackwellSm120 => Some(GpuArchKind::BlackwellSm120),
            Self::MaxwellSm50 | Self::MaxwellSm52 | Self::TuringSm75 | Self::AmpereSm80 | Self::AmpereSm86 | Self::AdaSm89 => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceOpenFilter {
    MaxwellOnly,
    MaxwellOrPascal,
    PascalOnly,
    VoltaOnly,
    TuringOnly,
    AmpereOnly,
    AdaOnly,
    BlackwellOnly,
    AnySupported,
    AnyWithMaxwell,
}

/// Process-wide shared NVIDIA RM client + UVM session enabling Zero-CUDA UVA & PCIe BAR1 P2P
/// across all simultaneously open `VoltaDevice`s, while automatically closing cleanly when the
/// last `VoltaDevice` drops (via `Weak<NvSession>`).
struct NvSession {
    fd_ctl: i32,
    root: u32,
    fd_uvm: i32,
    fd_uvm_2: i32,
    /// Shared low-40-bit UVA bump allocator (`0x10_0000_0000..0x100_0000_0000`, 960 GiB < 1 TiB).
    va_cursor: AtomicU64,
    /// Serializes per-GPU open/drop registration and tracks active canonical peer UUID pairs.
    reg_lock: Mutex<Vec<([u8; 16], [u8; 16])>>,
}

static NV_SESSION: Mutex<Weak<NvSession>> = Mutex::new(Weak::new());

impl NvSession {
    fn get_or_init() -> Result<Arc<Self>, String> {
        let mut guard = NV_SESSION.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.upgrade() {
            return Ok(existing);
        }
        let fd_ctl = open_dev("/dev/nvidiactl")?;
        let fd_uvm = match open_dev("/dev/nvidia-uvm") {
            Ok(fd) => fd,
            Err(e) => {
                unsafe { close(fd_ctl) };
                return Err(e);
            }
        };
        let fd_uvm_2 = match open_dev("/dev/nvidia-uvm") {
            Ok(fd) => fd,
            Err(e) => {
                unsafe {
                    close(fd_uvm);
                    close(fd_ctl);
                }
                return Err(e);
            }
        };
        let root = match VoltaDevice::rm_alloc_raw(fd_ctl, 0, 0, NV01_ROOT_CLIENT, 0, 0) {
            Ok(r) => r,
            Err(e) => {
                unsafe {
                    close(fd_uvm_2);
                    close(fd_uvm);
                    close(fd_ctl);
                }
                return Err(e);
            }
        };
        let mut uvm_init = UvmInitializeParams::default();
        if let Err(e) = uvm_ioctl(fd_uvm, UVM_INITIALIZE, &mut uvm_init) {
            let mut f = Nvos00Parameters { hRoot: root, hObjectParent: 0, hObjectOld: root, status: 0 };
            let _ = nv_ioctl(fd_ctl, NV_ESC_RM_FREE, &mut f);
            unsafe {
                close(fd_uvm_2);
                close(fd_uvm);
                close(fd_ctl);
            }
            return Err(e);
        }
        if uvm_init.rmStatus != 0 {
            let mut f = Nvos00Parameters { hRoot: root, hObjectParent: 0, hObjectOld: root, status: 0 };
            let _ = nv_ioctl(fd_ctl, NV_ESC_RM_FREE, &mut f);
            unsafe {
                close(fd_uvm_2);
                close(fd_uvm);
                close(fd_ctl);
            }
            return Err(format!("UVM_INITIALIZE rmStatus=0x{:x}", uvm_init.rmStatus));
        }
        let mut uvm_mm = UvmMmInitializeParams { uvmFd: fd_uvm, rmStatus: 0 };
        let _ = uvm_ioctl(fd_uvm_2, UVM_MM_INITIALIZE, &mut uvm_mm);

        let arc = Arc::new(Self {
            fd_ctl,
            root,
            fd_uvm,
            fd_uvm_2,
            va_cursor: AtomicU64::new(0x0010_0000_0000),
            reg_lock: Mutex::new(Vec::new()),
        });
        *guard = Arc::downgrade(&arc);
        Ok(arc)
    }

    fn alloc_va(&self, size: usize, align: usize) -> u64 {
        let a = (align as u64).max(4096);
        let sz = size as u64;
        loop {
            let cur = self.va_cursor.load(Ordering::Relaxed);
            let va = (cur + a - 1) & !(a - 1);
            let next = va + sz;
            if self
                .va_cursor
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return va;
            }
        }
    }
}

impl Drop for NvSession {
    fn drop(&mut self) {
        let mut f = Nvos00Parameters { hRoot: self.root, hObjectParent: 0, hObjectOld: self.root, status: 0 };
        let _ = nv_ioctl(self.fd_ctl, NV_ESC_RM_FREE, &mut f);
        unsafe {
            close(self.fd_uvm_2);
            close(self.fd_uvm);
            close(self.fd_ctl);
        }
    }
}

/// Exportable handle to a GPU's VRAM allocation for Zero-CUDA PCIe BAR1 peer mapping (`map_peer_vram`).
#[derive(Clone, Copy, Debug)]
pub struct PeerVramHandle {
    pub owner_minor: u32,
    pub owner_uuid: [u8; 16],
    pub handle: u32,
    pub gpu_va: u64,
    pub size: usize,
}

/// Exportable handle to a GPU's NUMA-local pinned `NV1_MEMORY_SYSTEM` allocation so peer GPUs
/// can map the exact same `< 40-bit` UVA into their own GMMUs (`map_peer_sysmem`, zero CPU bounce!).
#[derive(Clone, Copy, Debug)]
pub struct PeerSysmemHandle {
    pub owner_minor: u32,
    pub owner_uuid: [u8; 16],
    pub owner_numa: usize,
    pub handle: u32,
    pub gpu_va: u64,
    pub size: usize,
}

/// Decoded capabilities returned by `NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2 (0x012B)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct P2pCapsInfo {
    pub p2p_caps: u32,
    pub reads_supported: bool,
    pub writes_supported: bool,
    pub pci_supported: bool,
    pub pci_bar1_supported: bool,
    pub atomics_supported: bool,
    pub nvlink_supported: bool,
    pub optimal_read_ces: u32,
    pub optimal_write_ces: u32,
    pub bus_peer_id: u32,
}

/// Selected intra-socket GPU-resident AllReduce link transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pLinkChoice {
    /// Direct intra-socket (`NODE`) RM Mailbox / BAR1 P2P (`GPU 0<->1`, `GPU 2<->3` ONLY).
    NodeP2p,
    /// Shared NUMA-local zero-copy pinned sysmem (`NV1_MEMORY_SYSTEM`, `UVM_MAP_EXTERNAL_ALLOCATION`).
    Sysmem,
}

/// Exact empirical latency decision rule from Part 4 B2:
///   Use `NodeP2p` iff `is_same_numa && p2p_hw_ok && (L_p2p + S/B_p2p < 2*L_sys + S/B_wr + S/B_rd)`.
///   Cross-socket (`!is_same_numa`, i.e., `SYS` across Intel UPI) is HARD-REJECTED for P2P!
#[derive(Clone, Copy, Debug)]
pub struct P2pLinkDecision {
    pub choice: P2pLinkChoice,
    pub est_p2p_us: f64,
    pub est_sys_us: f64,
}

impl P2pLinkDecision {
    #[allow(clippy::too_many_arguments)]
    pub fn choose(
        is_same_numa: bool,
        p2p_hw_ok: bool,
        l_p2p_us: f64,
        bw_p2p_gbs: f64,
        l_sys_us: f64,
        bw_wr_gbs: f64,
        bw_rd_gbs: f64,
        payload_bytes: usize,
    ) -> Self {
        let s = payload_bytes as f64;
        // Bytes / (GB/s * 1e3) = microseconds! (1 GB/s = 1e9 B/s = 1000 B/µs)
        let est_p2p_us = l_p2p_us + s / (bw_p2p_gbs.max(0.01) * 1000.0);
        let est_sys_us =
            2.0 * l_sys_us + s / (bw_wr_gbs.max(0.01) * 1000.0) + s / (bw_rd_gbs.max(0.01) * 1000.0);
        // Hard architecture rule: NEVER use cross-socket (`SYS`) P2P across Intel Xeon UPI!
        let choice = if is_same_numa && p2p_hw_ok && est_p2p_us < est_sys_us {
            P2pLinkChoice::NodeP2p
        } else {
            P2pLinkChoice::Sysmem
        };
        Self { choice, est_p2p_us, est_sys_us }
    }
}

/// Hardware-independent step kind for `DEPENDENT_QMD` chaining analysis and unit tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayStepKind {
    Op { wait_before: bool },
    Sync,
}

/// Compute exact hazard-free Volta `DEPENDENT_QMD` chain links for a step stream.
/// Returns a vector of length `n_ops` where `links[i] == Some(i + 1)` iff `op[i]` can safely set
/// `QmdV02_02::set_dependent_qmd(qmd_va[i + 1])` and omit `WFI + L1_INV + SEND_PCAS` for `op[i + 1]`:
///   1. `op[i]` and `op[i + 1]` are immediately adjacent in `steps` (no `SysMembar`/semaphore between them).
///   2. `op[i + 1].wait_before == true` (sequential dependency, not a concurrent sibling).
///   3. `op[i]` is solo in its wave (no earlier un-waited concurrent sibling).
///   4. `op[i + 1]` has no immediate concurrent sibling `op[i + 2]` with `wait_before == false`.
pub fn compute_dependent_qmd_chains(steps: &[ReplayStepKind]) -> Vec<Option<usize>> {
    let mut op_step_pos: Vec<(usize, bool)> = Vec::new();
    for (pos, &st) in steps.iter().enumerate() {
        if let ReplayStepKind::Op { wait_before } = st {
            op_step_pos.push((pos, wait_before));
        }
    }
    let n_ops = op_step_pos.len();
    let mut links = vec![None; n_ops];
    if n_ops < 2 {
        return links;
    }

    // `solo[i]` is true iff op `i` has no earlier concurrent sibling in the same wave AND no later concurrent sibling.
    let mut has_prev_sibling = vec![false; n_ops];
    let mut has_next_sibling = vec![false; n_ops];
    for i in 1..n_ops {
        let (p_prev, _) = op_step_pos[i - 1];
        let (p_cur, wb_cur) = op_step_pos[i];
        if p_cur == p_prev + 1 && !wb_cur {
            has_prev_sibling[i] = true;
            has_next_sibling[i - 1] = true;
        }
    }

    for i in 0..(n_ops - 1) {
        let (pos_i, _) = op_step_pos[i];
        let (pos_next, wb_next) = op_step_pos[i + 1];
        let adjacent = pos_next == pos_i + 1;
        let i_is_solo = !has_prev_sibling[i] && !has_next_sibling[i];
        let next_is_solo_seq = wb_next && !has_next_sibling[i + 1];
        if adjacent && i_is_solo && next_is_solo_seq {
            links[i] = Some(i + 1);
        }
    }
    links
}

/// O(1) zero-allocation local hazard-free `DEPENDENT_QMD` predicate on `ReplayStepKind` slices.
/// Proven bit-identical to `compute_dependent_qmd_chains` across all `3^6 = 729` patterns in unit tests!
#[inline]
pub fn step_kind_can_chain_next(steps: &[ReplayStepKind], pos: usize) -> bool {
    let ReplayStepKind::Op { wait_before: wb_i } = steps[pos] else {
        return false;
    };
    if pos + 1 >= steps.len() {
        return false;
    }
    let ReplayStepKind::Op { wait_before: wb_next } = steps[pos + 1] else {
        return false;
    };
    if !wb_next {
        return false;
    }
    let has_prev_sibling = pos > 0 && matches!(steps[pos - 1], ReplayStepKind::Op { .. }) && !wb_i;
    let next_has_sibling = pos + 2 < steps.len()
        && matches!(steps[pos + 2], ReplayStepKind::Op { wait_before: false });
    !has_prev_sibling && !next_has_sibling
}

/// Statistics from `%globaltimer` (`SR_GLOBALTIMERLO = 0x52`) inter-kernel front-end gap audit (`[36E-2]`).
#[derive(Clone, Debug, Default)]
pub struct InterKernelGapStats {
    pub n_kernels: usize,
    pub used_dependent_qmd: bool,
    pub p50_ns: u64,
    pub p95_ns: u64,
    pub p99_ns: u64,
    pub mean_ns: f64,
    pub min_ns: u64,
    pub max_ns: u64,
    pub total_span_ns: u64,
}

impl InterKernelGapStats {
    pub fn from_stamps(stamps: &[(u64, u64)], used_dependent_qmd: bool) -> Result<Self, String> {
        if stamps.len() < 2 {
            return Err("InterKernelGapStats requires >= 2 stamps".to_string());
        }
        let mut gaps: Vec<u64> = Vec::with_capacity(stamps.len() - 1);
        for (i, &(te, tx)) in stamps.iter().enumerate() {
            if tx < te {
                return Err(format!("non-monotonic kernel {i} stamp: enter={te} > exit={tx}"));
            }
            if i + 1 < stamps.len() {
                let next_enter = stamps[i + 1].0;
                if next_enter < tx {
                    return Err(format!(
                        "causality violation between kernel {i} and {}: exit={tx} > next_enter={next_enter}",
                        i + 1
                    ));
                }
                gaps.push(next_enter - tx);
            }
        }
        gaps.sort_unstable();
        let n = gaps.len();
        let sum: u128 = gaps.iter().map(|&g| g as u128).sum();
        let p50 = gaps[n / 2];
        let p95 = gaps[((n - 1) * 95) / 100];
        let p99 = gaps[((n - 1) * 99) / 100];
        let total_span_ns = stamps.last().unwrap().1.saturating_sub(stamps[0].0);
        Ok(Self {
            n_kernels: stamps.len(),
            used_dependent_qmd,
            p50_ns: p50,
            p95_ns: p95,
            p99_ns: p99,
            mean_ns: (sum as f64) / (n as f64),
            min_ns: gaps[0],
            max_ns: gaps[n - 1],
            total_span_ns,
        })
    }
}

/// Hardware-independent state machine for Double-Buffered GPFIFO Pushbuffer Replay parity isolation!
/// Guarantees the CPU NEVER writes into the parity bank currently being fetched by Volta's PBDMA/CWD,
/// tracking completion strictly via per-bank hardware semaphores (NEVER relying on USERD `GP_GET`!).
#[derive(Clone, Debug)]
pub struct ReplayParityTracker {
    pub next_bank: usize,
    pub in_flight_seq: [u32; 2],
    pub total_replays: u64,
    pub total_waits: u64,
}

impl ReplayParityTracker {
    pub const fn new() -> Self {
        Self {
            next_bank: 0,
            in_flight_seq: [0, 0],
            total_replays: 0,
            total_waits: 0,
        }
    }

    /// Select the inactive parity bank, returning `(bank, seq_to_wait_before_patching)`.
    /// Caller MUST verify hardware semaphore for `bank` has reached `seq_to_wait` (if non-zero)
    /// BEFORE writing any patched cbuf/semaphore words into `bank`!
    pub fn acquire_bank(&mut self) -> (usize, Option<u32>) {
        let bank = self.next_bank;
        let wait = if self.in_flight_seq[bank] != 0 {
            self.total_waits += 1;
            Some(self.in_flight_seq[bank])
        } else {
            None
        };
        (bank, wait)
    }

    /// Mark `bank` submitted with completion semaphore `parity_seq` and flip `next_bank ^= 1`.
    pub fn commit_bank(&mut self, bank: usize, parity_seq: u32) {
        debug_assert_eq!(bank, self.next_bank);
        self.in_flight_seq[bank] = parity_seq;
        self.next_bank ^= 1;
        self.total_replays += 1;
    }
}

/// Exact structural signature of one cached replay step (dynamic params & semaphore VAs/vals are patched!).
#[derive(Clone, PartialEq, Eq, Debug)]
enum ReplaySigStep {
    Op {
        prog_va: u64,
        const2_va: Option<(u64, u32)>,
        regs: u32,
        barriers: u32,
        smem_bytes: u32,
        slm_bytes: u32,
        grid: (u32, u16, u16),
        block: (u16, u16, u16),
        param_len: usize,
        wait_before: bool,
    },
    SysMembar,
    SemRelease,
    SemAcquireGeq,
    InvalidateL1,
}

/// One pre-baked double-buffered GPFIFO pushbuffer template inside `replay_buf` (WC BAR1 VRAM).
struct ReplayTemplate {
    sig_hash: u64,
    dep_qmd_mode: bool,
    sig: Vec<ReplaySigStep>,
    n_ops: usize,
    /// Per-bank `[0, 1]` byte offsets inside `replay_buf`:
    cbuf_base_off: [usize; 2],
    pb_base_off: [usize; 2],
    pb_dwords: usize,
    /// Param lengths for each op `0..n_ops` (copied into `cbuf_base_off[bank] + i*512 + 0x160`)
    op_param_lens: Vec<usize>,
    /// Dword offsets inside each bank's pushbuffer for dynamic `(va_lo, va_hi, val)` semaphore patches!
    sem_patch_dwords: Vec<usize>,
    /// Dword offset inside each bank's pushbuffer for the final `seq_end` payload (`sem_buf + 160`)
    end_seq_dword: usize,
    /// Number of `WFI + SEND_PCAS` hops eliminated via `DEPENDENT_QMD` chaining in this template.
    dependent_links: usize,
    tracker: ReplayParityTracker,
}

const REPLAY_ARENA_BYTES: usize = 24 * 1024 * 1024; // 24 MiB WC VRAM (lazily allocated only on replay!)
const MAX_REPLAY_TEMPLATES: usize = 128;
const REPLAY_MAX_OPS_PER_TPL: usize = 640;
const REPLAY_MAX_STEPS_PER_TPL: usize = 768;

/// Issue an explicit x86 `sfence` + Rust `Release` fence before ringing the GPFIFO doorbell
/// so all WC BAR1 writes to QMDs/cbuf0/pushbuffers are globally ordered before Volta fetches them!
#[inline]
pub fn wc_store_fence() {
    fence(Ordering::Release);
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    fence(Ordering::SeqCst);
}

/// Resolve `VOLTA_PUSHBUF_REPLAY` (`0` default OFF, `1` opt-in immutable-QMD double-buffered VRAM replay)
/// and `VOLTA_DEPENDENT_QMD` (`1` default ON when `VOLTA_PUSHBUF_REPLAY=1`, `0` opt-out).
/// Live GV100 silicon audit (`[36E-2]` + 8-layer 100%-VRAM ablation) proved:
/// 1. Volta CWD fetches `DEPENDENT_QMD` children WITHOUT `SEND_SIGNALING_PCAS_B(INVALIDATE=1)`, so
///    `DEPENDENT_QMD` MUST only be used on immutable QMD addresses (never a mutating ring buffer!).
/// 2. Fixed-VA `ReplayTemplate` requires `INVALIDATE_SHADER_CACHES_NO_WFI(1<<12)` (L1C flush) per replay,
///    which cuts tight dispatch chains by `-15..21%` (`[36E-2]`), while the default rotating `gpfifo_buf`
///    keeps all 80 SMs' L1 Constant Cache hot on production DS4 inference.
pub fn resolve_pushbuf_replay_flags() -> (bool, bool) {
    let replay = std::env::var("VOLTA_PUSHBUF_REPLAY")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
        .unwrap_or(false);
    let dep_qmd = std::env::var("VOLTA_DEPENDENT_QMD")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        .unwrap_or(true);
    (replay, dep_qmd)
}

/// Fine-grained command step for GPU-side Zero-CPU P2P BAR1 streams (`launch_steps_fast_async`).
pub enum BatchStep<'a> {
    /// Dispatch a Volta `sm_70` compute kernel (`QMDV02_02`).
    Op(BatchOp<'a>),
    /// Wait for compute idle (`0xC3C0_WAIT_FOR_IDLE`) + full hardware `SYS_MEMBAR` (flushes PCIe BAR1 posted writes).
    SysMembar,
    /// Hardware PBDMA 32-bit posted-write semaphore release (`NVC36F_SEM_EXECUTE` RELEASE | WFI) to local or peer 40-bit UVA.
    SemRelease { va: u64, val: u32 },
    /// Hardware PBDMA 32-bit semaphore wait (`val >= target`, `ACQ_CIRC_GEQ | SWITCH_TSG`) on local 40-bit UVA (0% CPU spin!).
    SemAcquireGeq { va: u64, val: u32 },
    /// Invalidate SM L1 global data cache (`1<<4`) so subsequent `LDG.E.CONSTANT` reads see newly arrived P2P VRAM data.
    InvalidateL1,
}

pub const SHARED_MEM_WINDOW: u64 = 0x7294_0000_0000;
pub const LOCAL_MEM_WINDOW: u64 = 0x7293_0000_0000;
const GPFIFO_ENTRIES: u32 = 1024;
const PB_RING_BYTES: usize = 64 * 1024;
const QMD_AREA_OFFSET: usize = 0x20000;
const CBUF_AREA_OFFSET: usize = 0x30000;
/// Batched multi-kernel command stream arena inside `gpfifo_buf` (`0x240000..0x300000`, 768 KiB for 1,024 ops!).
const BATCH_MAX_OPS: usize = 1024;
const BATCH_QMD_OFFSET: usize = 0x24_0000; // 1024 * 256B = 256 KiB
const BATCH_CBUF_OFFSET: usize = 0x28_0000; // 1024 * 512B = 512 KiB (256B-aligned per slot!)
/// Blackwell `QmdV05_00` (384 B in 512 B aligned slots) + `cbuf0` (`0x380+` params, 2048 B slots)
/// inside 6 MiB `gpfifo_buf` (`0x30_0000..0x60_0000`, leaving Volta offsets 100% unchanged).
const BW_QMD_AREA_OFFSET: usize = 0x30_0000; // 256 * 512B = 128 KiB
const BW_CBUF_AREA_OFFSET: usize = 0x32_0000; // 64 KiB
const BW_BATCH_QMD_OFFSET: usize = 0x38_0000; // 1024 * 512B = 512 KiB
const BW_BATCH_CBUF_OFFSET: usize = 0x40_0000; // 1024 * 2048B = 2 MiB (256B-aligned per slot!)
const BW_BATCH_CBUF_STRIDE: usize = 2048;
const BW_REPLAY_CBUF_STRIDE: usize = 1280; // 0x500 (256B-aligned, 384B param headroom after 0x380)

/// Single compute dispatch inside a zero-sync `launch_batch` hardware command stream.
#[derive(Clone, Copy)]
pub struct BatchOp<'a> {
    pub prog_va: u64,
    pub const2_va: Option<(u64, u32)>,
    pub regs: u32,
    pub barriers: u32,
    pub smem_bytes: u32,
    pub slm_bytes: u32,
    pub grid: (u32, u16, u16),
    pub block: (u16, u16, u16),
    pub params: &'a [u8],
    /// If `true`, emit GPU-side `NVC3C0_WAIT_FOR_IDLE` *before* dispatching this op.
    /// Set `false` for independent kernels to let Volta's GigaThread scheduler run them concurrently!
    pub wait_before: bool,
}

#[derive(Debug, Clone)]
pub struct CardSummary {
    pub index: usize,
    pub minor: u32,
    pub gpu_id: u32,
    pub vendor_id: u16,
    pub device_id: u16,
    pub pci_bus: u8,
    pub pci_slot: u8,
    pub fb_mib: u64,
}

impl CardSummary {
    /// Returns true for Maxwell 1st-gen GM107 / GM108 (`sm_50`: GTX 750 Ti / 750 / 745,
    /// Quadro K1200 / K2200 / K620 / M2000M / M1000M / M600M, NVS 810, Tesla M10, GRID M30).
    /// PCI device IDs verified against `pciutils/pciids/master/pci.ids`.
    pub fn is_maxwell_sm50(&self) -> bool {
        matches!(
            self.device_id,
            // GM107 desktop / workstation / datacenter
            0x1380 | 0x1381 | 0x1382 | 0x1389
                | 0x13B9 | 0x13BA | 0x13BB | 0x13BC | 0x13BD
                // GM107 mobile (GTX 850M/860M/950M/960M, Quadro K2200M/M600M/M620/M1000M/M1200/M2000M)
                | 0x1390 | 0x1391 | 0x1392 | 0x1393 | 0x1398 | 0x1399 | 0x139A | 0x139B | 0x139C | 0x139D
                | 0x13B0 | 0x13B1 | 0x13B2 | 0x13B3 | 0x13B4 | 0x13B6
                // GM108 mobile (GeForce 830M/840M/845M/920MX/930M/930MX/940M/940MX/945M, Quadro K620M/M500M/M520)
                | 0x1340 | 0x1341 | 0x1344 | 0x1346 | 0x1347 | 0x1348 | 0x1349 | 0x134B | 0x134D | 0x134E | 0x134F
                | 0x137A | 0x137B | 0x137D
        )
    }

    /// Returns true for Maxwell 2nd-gen GM200 / GM204 / GM206 (`sm_52`: Tesla M40 12/24 GB,
    /// Tesla M60 / M6 / M4, GTX TITAN X Maxwell, GTX 980 Ti / 980 / 970 / 960 / 950,
    /// Quadro M2000 / M4000 / M5000 / M6000).
    /// PCI device IDs verified against `pciutils/pciids/master/pci.ids`.
    pub fn is_maxwell_sm52(&self) -> bool {
        matches!(
            self.device_id,
            // GM200 (GTX TITAN X, GTX 980 Ti, Quadro M6000 12/24GB, Tesla M40 12/24GB)
            0x17C2 | 0x17C8 | 0x17F0 | 0x17F1 | 0x17FD
                // GM204 (GTX 980, GTX 970, Quadro M5000/M4000, Tesla M60/M6, GRID M60, mobile)
                | 0x13C0 | 0x13C2 | 0x13F0 | 0x13F1 | 0x13F2 | 0x13F3 | 0x1613
                | 0x13D7 | 0x13D8 | 0x13D9 | 0x13DA | 0x13F8 | 0x13F9 | 0x13FA | 0x13FB
                | 0x1617 | 0x1618 | 0x1619 | 0x161A
                // GM206 (GTX 960, GTX 950, GTX 960 OEM, GTX 750 v2, Quadro M2000/M2200, Tesla M4)
                | 0x1401 | 0x1402 | 0x1406 | 0x1407 | 0x1427 | 0x1430 | 0x1431 | 0x1436
        )
    }

    pub fn is_maxwell(&self) -> bool {
        self.is_maxwell_sm50() || self.is_maxwell_sm52()
    }

    pub fn is_maxwell_or_pascal(&self) -> bool {
        self.is_maxwell() || self.is_pascal()
    }

    /// Returns true for Pascal GP100 (`sm_60`: Tesla P100 12/16 GB PCIe/SXM2/DGXS, Quadro GP100).
    pub fn is_pascal_sm60(&self) -> bool {
        matches!(
            self.device_id,
            0x15F0 // Quadro GP100
                | 0x15F1 // GP100GL
                | 0x15F7 // Tesla P100 PCIe 12GB
                | 0x15F8 // Tesla P100 PCIe 16GB
                | 0x15F9 // Tesla P100 SXM2 16GB
                | 0x15FA // Tesla P100 DGX Station
                | 0x15FB // GP100GL
                | 0x15FC // Tesla P100-DGXS-16GB
                | 0x15FF // GP100GL
                | 0x15C2 // CMP 100-100 (GP100 mining)
        )
    }

    /// Returns true for Pascal GP102/GP104/GP106 (`sm_61`: GTX 1060/1070/1070 Ti/1080/1080 Ti,
    /// TITAN X/Xp, Tesla P40/P4/P6/P10, Quadro P2000..P6000, and headless mining P102-100/P104-100/P106-100/P106-090).
    pub fn is_pascal_sm61(&self) -> bool {
        matches!(
            self.device_id,
            // GP102 (TITAN X/Xp, GTX 1080 Ti, P102-100, Quadro P6000, Tesla P40/P10)
            0x1B00 | 0x1B01 | 0x1B02 | 0x1B06 | 0x1B07 | 0x1B30 | 0x1B38 | 0x1B39
                // GP104 (GTX 1080, GTX 1070, GTX 1070 Ti, GP104 GTX 1060, P104-100/101, Mobile, Quadro P4000/P5000, Tesla P4/P6)
                | 0x1B80 | 0x1B81 | 0x1B82 | 0x1B83 | 0x1B84 | 0x1B87 | 0x1BC7
                | 0x1BA0 | 0x1BA1 | 0x1BA2 | 0x1BE0 | 0x1BE1
                | 0x1BB0 | 0x1BB1 | 0x1BB3 | 0x1BB4
                // GP106 (GTX 1060 3/5/6GB, P106-100, P106-090, Mobile, Quadro P2000/P2200)
                | 0x1C02 | 0x1C03 | 0x1C04 | 0x1C06 | 0x1C07 | 0x1C09
                | 0x1C20 | 0x1C60 | 0x1C30 | 0x1C31
        )
    }

    pub fn is_pascal(&self) -> bool {
        self.is_pascal_sm60() || self.is_pascal_sm61()
    }

    /// Returns true for Turing TU102/TU104/TU106/TU116/TU117 (`sm_75`).
    /// PCI device IDs verified against `pciutils/pciids/master/pci.ids`.
    /// Note: RTX 2080 Ti 22 GB VRAM mod retains `0x1E04`/`0x1E07`; CMP 90HX (`0x220D`) is
    /// Ampere GA102 (`sm_86`) and is intentionally excluded from Turing.
    pub fn is_turing(&self) -> bool {
        matches!(
            self.device_id,
            // TU102 (TITAN RTX, RTX 2080 Ti 11/12/22GB mod, CMP 50HX, Quadro RTX 6000/8000, Tesla T10/T40)
            0x1E02 | 0x1E03 | 0x1E04 | 0x1E07 | 0x1E09
                | 0x1E30 | 0x1E35 | 0x1E36 | 0x1E37 | 0x1E38 | 0x1E78
                // TU104 (RTX 2080S/2080/2070S/TU104-2060, Mobile, Quadro RTX 4000/5000, Tesla T4/T4G)
                | 0x1E81 | 0x1E82 | 0x1E84 | 0x1E87 | 0x1E89 | 0x1EC2 | 0x1EC7
                | 0x1E90 | 0x1E91 | 0x1E93 | 0x1ED0 | 0x1ED1 | 0x1ED3
                | 0x1EB0 | 0x1EB1 | 0x1EB4 | 0x1EB5 | 0x1EB6 | 0x1EB8
                // TU106 (RTX 2070/2060 12GB/2060S/2060, CMP 40HX, Mobile)
                | 0x1F02 | 0x1F03 | 0x1F06 | 0x1F07 | 0x1F08 | 0x1F0B | 0x1F42 | 0x1F47
                | 0x1F10 | 0x1F11 | 0x1F12 | 0x1F14 | 0x1F15 | 0x1F36 | 0x1F50 | 0x1F51
                | 0x1F54 | 0x1F55 | 0x1F76
                // TU116 (GTX 1660 Ti/1660S/1660/1650S/1650, CMP 30HX, Mobile)
                | 0x2182 | 0x2184 | 0x2187 | 0x2188 | 0x2189 | 0x21C4 | 0x2191 | 0x2192 | 0x21D1
                // TU117 (GTX 1650/1630, T400/T600/T1000)
                | 0x1F82 | 0x1F83 | 0x1FB1 | 0x1FB2 | 0x1FF0 | 0x1FF2
        )
    }

    /// Returns true for headless crypto-mining NVIDIA cards (Pascal, Turing, Ampere; no display outputs, no BAR1 P2P, often PCIe x1/x4 risers).
    pub fn is_headless_mining_card(&self) -> bool {
        matches!(
            self.device_id,
            // Pascal mining (P102-100, P104-100/101, P106-100/090, CMP 100-100)
            0x1B07 | 0x1B87 | 0x1BC7 | 0x1C07 | 0x1C09 | 0x15C2
                // Turing mining (CMP 50HX TU102, CMP 40HX TU106, CMP 30HX TU116)
                | 0x1E09 | 0x1F0B | 0x2189
                // Ampere CMP 170HX (GA100), CMP 90HX (GA102), CMP 70HX (GA104)
                | 0x2082 | 0x20C2 | 0x220D | 0x248A
        )
    }

    /// Returns true for Ampere GA100 (`sm_80`: A100 40/80 GB, A30, A800, CMP 170HX).
    /// PCI device IDs verified against local `/usr/share/hwdata/pci.ids`.
    pub fn is_ampere_sm80(&self) -> bool {
        matches!(
            self.device_id,
            0x2080 | 0x2081 | 0x2082
                | 0x20B0 | 0x20B1 | 0x20B2 | 0x20B3 | 0x20B4 | 0x20B5 | 0x20B6 | 0x20B7 | 0x20B8 | 0x20B9
                | 0x20BB | 0x20BD | 0x20BE | 0x20BF
                | 0x20C0 | 0x20C2
                | 0x20F0 | 0x20F1 | 0x20F2 | 0x20F3 | 0x20F5 | 0x20F6 | 0x20FD | 0x20FE | 0x20FF
        )
    }

    /// Returns true for Ampere GA102/GA103/GA104/GA106/GA107 (`sm_86`: RTX 3090/3090 Ti/3080/3070/3060,
    /// RTX A6000/A5500/A5000/A4500/A4000/A2000, A40, A10/A10G/A10M, A16/A2, CMP 90HX/70HX).
    /// PCI device IDs verified against local `/usr/share/hwdata/pci.ids`.
    pub fn is_ampere_sm86(&self) -> bool {
        matches!(
            self.device_id,
            // GA102
            0x2200 | 0x2203 | 0x2204 | 0x2205 | 0x2206 | 0x2207 | 0x2208 | 0x220A | 0x220D | 0x2216 | 0x222B | 0x222F
                | 0x2230 | 0x2231 | 0x2232 | 0x2233 | 0x2235 | 0x2236 | 0x2237 | 0x2238 | 0x223F
                // GA103
                | 0x2414 | 0x2420 | 0x2438 | 0x2460
                // GA104
                | 0x2482 | 0x2483 | 0x2484 | 0x2486 | 0x2487 | 0x2488 | 0x2489 | 0x248A | 0x248C | 0x248D | 0x248E
                | 0x249C | 0x249D | 0x249F | 0x24A0 | 0x24A4 | 0x24B0 | 0x24B1 | 0x24B6 | 0x24B7 | 0x24B8 | 0x24B9
                | 0x24BA | 0x24BB | 0x24C7 | 0x24C8 | 0x24C9 | 0x24DC | 0x24DD | 0x24DF | 0x24E0 | 0x24FA
                // GA106
                | 0x2501 | 0x2503 | 0x2504 | 0x2505 | 0x2507 | 0x2508 | 0x2509
                | 0x2520 | 0x2521 | 0x2523 | 0x2531 | 0x2544 | 0x2560 | 0x2561 | 0x2563 | 0x2571
                // GA107
                | 0x2582 | 0x2583 | 0x2584 | 0x25A0 | 0x25A2 | 0x25A5 | 0x25A6 | 0x25A7 | 0x25A9 | 0x25AB | 0x25AC | 0x25AD
                | 0x25B0 | 0x25B2 | 0x25B5 | 0x25B6 | 0x25B8 | 0x25B9 | 0x25BA | 0x25BB | 0x25BC | 0x25BD
                | 0x25E0 | 0x25E2 | 0x25E5 | 0x25EC | 0x25ED | 0x25F9 | 0x25FA | 0x25FB
        )
    }

    pub fn is_ampere(&self) -> bool {
        self.is_ampere_sm80() || self.is_ampere_sm86()
    }

    /// Returns true when this SKU is a datacenter/workstation card expected to allow PCIe BAR1 P2P.
    /// Consumer GTX/RTX and headless mining P102/P104/P106/CMP cards return `false` so multi-GPU TP
    /// automatically selects pinned-memory Host-AR AllReduce without wasting time on failing P2P probes.
    pub fn supports_bar1_p2p_hint(&self) -> bool {
        if self.is_headless_mining_card() {
            return false;
        }
        matches!(
            self.device_id,
            // Tesla P100 / Quadro GP100
            0x15F0 | 0x15F1 | 0x15F7 | 0x15F8 | 0x15F9 | 0x15FA | 0x15FB | 0x15FC | 0x15FF
                // Tesla P40 / P10 / P4 / P6 / Quadro P5000 / P6000
                | 0x1B30 | 0x1B38 | 0x1B39 | 0x1BB0 | 0x1BB3 | 0x1BB4
                // Turing datacenter/workstation: Tesla T4/T4G/T10/T40, Quadro RTX 4000/5000/6000/8000, TITAN RTX
                | 0x1E02 | 0x1E30 | 0x1E35 | 0x1E36 | 0x1E37 | 0x1E38 | 0x1E78
                | 0x1EB0 | 0x1EB1 | 0x1EB4 | 0x1EB8
                // Ampere GA100 datacenter (A100 / A30 / A800)
                | 0x20B0 | 0x20B1 | 0x20B2 | 0x20B3 | 0x20B5 | 0x20B7 | 0x20B8 | 0x20B9
                | 0x20BD | 0x20F1 | 0x20F3 | 0x20F5 | 0x20F6
                // Ampere GA102/GA104 workstation/datacenter (RTX A6000/A5500/A5000/A4500/A4000, A40, A10/A10G)
                | 0x2230 | 0x2231 | 0x2232 | 0x2233 | 0x2235 | 0x2236 | 0x2237 | 0x2238 | 0x24B0
                // Ada datacenter & desktop workstation (L40S/L40/L40G/L40 CNX/L20/L30/L4/L2/L16,
                // RTX 6000/5880/5000/4500/4000/4000 SFF/2000 Ada)
                | 0x26B1 | 0x26B2 | 0x26B3 | 0x26B5 | 0x26B7 | 0x26B8 | 0x26B9 | 0x26BA | 0x26BB
                | 0x26F5 | 0x27B0 | 0x27B1 | 0x27B2 | 0x27B6 | 0x27B7 | 0x27B8 | 0x28B0
        ) || self.is_volta()
    }

    /// NVIDIA CUDA Compute Capability `(major, minor)` for recognized GPUs.
    pub fn compute_capability(&self) -> Option<(u32, u32)> {
        match self.arch_family()? {
            GpuArchFamily::MaxwellSm50 => Some((5, 0)),
            GpuArchFamily::MaxwellSm52 => Some((5, 2)),
            GpuArchFamily::PascalSm60 => Some((6, 0)),
            GpuArchFamily::PascalSm61 => Some((6, 1)),
            GpuArchFamily::VoltaSm70 => Some((7, 0)),
            GpuArchFamily::TuringSm75 => Some((7, 5)),
            GpuArchFamily::AmpereSm80 => Some((8, 0)),
            GpuArchFamily::AmpereSm86 => Some((8, 6)),
            GpuArchFamily::AdaSm89 => Some((8, 9)),
            GpuArchFamily::BlackwellSm120 => Some((12, 0)),
        }
    }

    /// Theoretical peak VRAM memory bandwidth (GB/s) for hardware benchmark efficiency reporting.
    pub fn estimated_mem_bw_gbs(&self) -> f64 {
        match self.device_id {
            // Maxwell sm_52 (GM200 / GM204 / GM206)
            0x17C2 | 0x17C8 => 336.5, // GTX TITAN X Maxwell / GTX 980 Ti (384-bit GDDR5 @ 7 Gbps)
            0x17FD => 288.0,          // Tesla M40 12/24 GB (384-bit GDDR5 @ 6 Gbps)
            0x17F0 | 0x17F1 => 317.0, // Quadro M6000 12/24 GB
            0x13C0 | 0x13C2 | 0x13F2 | 0x13F3 | 0x1613 => 224.4, // GTX 980 / GTX 970 / Tesla M60 (per-GPU) / M6
            0x13F0 => 211.0,          // Quadro M5000
            0x13F1 => 192.0,          // Quadro M4000
            0x1401 | 0x1406 => 112.0, // GTX 960
            0x1402 | 0x1430 => 105.6, // GTX 950 / Quadro M2000
            0x1431 => 88.0,           // Tesla M4 4 GB
            // Maxwell sm_50 (GM107 / GM108)
            0x1380 => 86.4,           // GTX 750 Ti
            0x1381 | 0x13BA | 0x13BC => 80.0, // GTX 750 / Quadro K2200 / K1200
            0x13BD => 56.0,           // Tesla M10 (per-GPU)
            0x1382 | 0x13BB => 28.8,  // GTX 745 / Quadro K620
            // Pascal sm_60 / sm_61
            0x15F0 | 0x15F1 | 0x15F8 | 0x15F9 | 0x15FA | 0x15FB | 0x15FC | 0x15FF | 0x15C2 => 732.0,
            0x15F7 => 549.0, // Tesla P100 PCIe 12GB (3 stacks HBM2)
            0x1B02 => 547.7, // TITAN Xp
            0x1B00 | 0x1B01 | 0x1B06 => 484.0, // TITAN X Pascal / GTX 1080 Ti
            0x1B07 => 440.0, // P102-100 10GB GDDR5X
            0x1B30 => 432.0, // Quadro P6000
            0x1B38 | 0x1B39 => 346.0, // Tesla P40 / P10
            0x1B80 | 0x1B87 | 0x1BC7 => 320.0, // GTX 1080 / P104-100 / P104-101
            0x1BB0 => 288.0, // Quadro P5000
            0x1B81 | 0x1B82 | 0x1BA0 | 0x1BA1 | 0x1BA2 | 0x1BE0 | 0x1BE1 => 256.0, // GTX 1070 / 1070 Ti
            0x1BB1 => 243.0, // Quadro P4000
            0x1C31 => 200.0, // Quadro P2200
            0x1BB3 | 0x1BB4 | 0x1B83 | 0x1B84 | 0x1C02 | 0x1C03 | 0x1C04 | 0x1C06 | 0x1C07
            | 0x1C09 | 0x1C20 | 0x1C60 => 192.0, // Tesla P4 / P6 / GTX 1060 / P106-100 / P106-090
            0x1C30 => 140.0, // Quadro P2000
            // Turing sm_75 (GDDR6)
            0x1E02 | 0x1E30 | 0x1E36 | 0x1E38 | 0x1E78 => 672.0, // TITAN RTX / Quadro RTX 6000/8000 / Tesla T40
            0x1E03 | 0x1E04 | 0x1E07 => 616.0,                   // RTX 2080 Ti (11/12/22GB mod)
            0x1E09 => 448.0,                                     // CMP 50HX 10GB
            0x1E81 => 496.0,                                     // RTX 2080 SUPER
            0x1E82 | 0x1E84 | 0x1E87 | 0x1EC2 | 0x1EC7 | 0x1EB0 | 0x1F02 | 0x1F06 | 0x1F07
            | 0x1F0B | 0x1F42 | 0x1F47 => 448.0,                 // RTX 2080/2070S/2070/2060S/Quadro RTX 5000/CMP 40HX
            0x1EB1 => 416.0,                                     // Quadro RTX 4000
            0x1E89 | 0x1F03 | 0x1F08 | 0x21C4 => 336.0,          // RTX 2060 6/12GB / GTX 1660 SUPER
            0x1EB4 | 0x1EB8 => 320.0,                            // Tesla T4 16GB / T4G
            0x2182 | 0x2189 => 288.0,                            // GTX 1660 Ti / CMP 30HX
            0x2184 | 0x2187 => 192.0,                            // GTX 1660 / GTX 1650 SUPER
            0x1F82 | 0x1FF0 => 128.0,                            // GTX 1650 / T1000
            // Ada Lovelace sm_89 (AD102 / AD103 / AD104 / AD106 / AD107)
            0x2681 | 0x2682 | 0x2684 | 0x2685 => 1008.0, // TITAN Ada / RTX 4090 / 4090 D (384-bit GDDR6X)
            0x26B1 | 0x26B3 => 960.0,  // RTX 6000 / 5880 Ada (384-bit GDDR6 ECC)
            0x26B5 | 0x26B7 | 0x26B8 | 0x26B9 | 0x26BA | 0x26BB | 0x26F5 => 864.0, // L40 / L40S / L20 / L30
            0x2687 | 0x2702 | 0x2703 | 0x2704 => 716.8, // RTX 4080 / 4080 SUPER
            0x2689 | 0x2705 => 672.3,  // RTX 4070 Ti SUPER (256-bit GDDR6X)
            0x26B2 => 576.0,           // RTX 5000 Ada
            0x2717 | 0x2730 | 0x2757 | 0x2770 => 576.0, // RTX 4090 / 5000 Ada Laptop
            0x2782 | 0x2783 | 0x2786 | 0x2709 => 504.2, // RTX 4070 / SUPER / Ti
            0x27B1 => 432.0,           // RTX 4500 Ada
            0x27A0 | 0x27E0 => 432.0,  // RTX 4080 Laptop
            0x27B2 | 0x27BA | 0x27FA => 360.0, // RTX 4000 Ada
            0x27B8 | 0x27B6 | 0x27B7 => 300.0, // L4 / L2 / L16
            0x27B0 => 280.0,           // RTX 4000 SFF Ada
            0x2788 | 0x2803 | 0x2805 => 288.0, // RTX 4060 Ti 8/16GB
            0x2808 | 0x2882 => 272.0,  // RTX 4060 desktop
            0x2820 | 0x2860 | 0x28A0 | 0x28E0 => 256.0, // RTX 4070 / 4060 Laptop
            0x28B0 | 0x28B8 | 0x28F8 => 224.0, // RTX 2000 Ada
            0x28A1 | 0x28E1 => 192.0,  // RTX 4050 Laptop
            _ if self.is_ada() => 300.0,
            0x1DF6 | 0x1DB8 => 1134.0,
            // Ampere sm_80 (GA100 HBM2/HBM2e)
            0x20B2 | 0x20F3 => 2039.0, // A100-SXM4-80GB / A800-SXM4-80GB
            0x20B5 | 0x20F5 => 1935.0, // A100-PCIe-80GB / A800-PCIe-80GB
            0x20B0 | 0x20B1 | 0x20BD | 0x20F1 | 0x20F6 => 1555.0, // A100 40GB / A800 40GB
            0x2082 | 0x20C2 => 1493.0, // CMP 170HX (HBM2e 8GB)
            0x20B7 | 0x20B9 => 933.0,  // A30 PCIe
            // Ampere sm_86 (GA102/GA104/GA106 GDDR6/GDDR6X)
            0x2203 => 1008.0, // RTX 3090 Ti
            0x2204 => 936.0,  // RTX 3090
            0x2205 | 0x2208 => 912.0, // RTX 3080 Ti
            0x2206 | 0x220A | 0x2216 => 760.0, // RTX 3080
            0x2230 | 0x2231 | 0x2233 => 768.0, // RTX A6000 / A5500 / A5000
            0x2232 | 0x2235 => 696.0, // A40 / RTX A4500
            0x2236 | 0x2237 => 600.0, // A10 / A10G
            0x2207 | 0x2482 | 0x248C => 608.0, // RTX 3070 Ti
            0x2484 | 0x2486 | 0x2488 | 0x2489 | 0x24B0 => 448.0, // RTX 3070 / 3060 Ti / A4000
            0x2501 | 0x2503 | 0x2504 | 0x2509 | 0x2531 | 0x2544 | 0x2571 => 360.0, // RTX 3060 12GB / A2000
            _ if self.is_volta() => 900.0,
            _ if self.is_ampere_sm80() => 1555.0,
            _ if self.is_ampere_sm86() => 760.0,
            _ if self.is_blackwell() => 960.0,
            _ => 256.0,
        }
    }

    /// Query active PCIe link width (e.g. `1`, `4`, `8`, `16`) from Linux sysfs.
    pub fn pcie_link_width(&self) -> Option<u32> {
        let p = format!(
            "/sys/bus/pci/devices/0000:{:02x}:{:02x}.0/current_link_width",
            self.pci_bus, self.pci_slot
        );
        std::fs::read_to_string(&p).ok()?.trim().parse::<u32>().ok()
    }

    /// Query active PCIe link speed (e.g. `"8.0 GT/s PCIe"`) from Linux sysfs.
    pub fn pcie_link_speed(&self) -> Option<String> {
        let p = format!(
            "/sys/bus/pci/devices/0000:{:02x}:{:02x}.0/current_link_speed",
            self.pci_bus, self.pci_slot
        );
        let s = std::fs::read_to_string(&p).ok()?;
        let t = s.trim();
        if t.is_empty() { None } else { Some(t.to_string()) }
    }

    pub fn is_volta(&self) -> bool {
        matches!(self.device_id, 0x1DB1 | 0x1DB4 | 0x1DB5 | 0x1DB6 | 0x1DB8 | 0x1DF0 | 0x1DF2 | 0x1DF5 | 0x1DF6 | 0x1D81)
    }

    /// Returns true for Ada Lovelace AD102/AD103/AD104/AD106/AD107 (`sm_89`) GPUs.
    /// PCI device IDs verified against `pciutils/pciids/master/pci.ids`.
    pub fn is_ada(&self) -> bool {
        matches!(
            self.device_id,
            // AD102 (TITAN Ada, RTX 4090 / Ti / D, 4080, 4070 Ti SUPER, RTX 6000/5880/5000 Ada, L40/L40S/L40G/L20/L30)
            0x2681 | 0x2682 | 0x2684 | 0x2685 | 0x2687 | 0x2689
                | 0x26B1 | 0x26B2 | 0x26B3 | 0x26B5 | 0x26B7 | 0x26B8 | 0x26B9 | 0x26BA | 0x26BB | 0x26F5
                // AD103 (RTX 4080 SUPER / 4080 / 4070 Ti SUPER / 4070, RTX 4090 Laptop, RTX 5000 Ada Laptop/Embedded)
                | 0x2702 | 0x2703 | 0x2704 | 0x2705 | 0x2709 | 0x2717 | 0x2730 | 0x2757 | 0x2770
                // AD104 (RTX 4070 Ti / SUPER / 4070 / 4060 Ti, RTX 4080 Mobile, RTX 4500/4000/4000 SFF/3500 Ada, L4/L2/L16)
                | 0x2782 | 0x2783 | 0x2785 | 0x2786 | 0x2788 | 0x27A0
                | 0x27B0 | 0x27B1 | 0x27B2 | 0x27B6 | 0x27B7 | 0x27B8
                | 0x27BA | 0x27BB | 0x27E0 | 0x27FA | 0x27FB
                // AD106 (RTX 4060 Ti 8/16GB, RTX 4060, RTX 4070 Mobile, RTX 3000 Ada Laptop/Embedded, RTX 3050 A AD106M)
                | 0x2803 | 0x2805 | 0x2808 | 0x2820 | 0x2822 | 0x2838 | 0x2860 | 0x2878
                // AD107 (RTX 4060, RTX 4060/4050 Mobile, RTX 2000/1000/500 Ada, RTX 3050 A AD107M)
                | 0x2882 | 0x28A0 | 0x28A1 | 0x28A3 | 0x28B0 | 0x28B8 | 0x28B9 | 0x28BA | 0x28BB
                | 0x28E0 | 0x28E1 | 0x28E3 | 0x28F8
        )
    }

    /// Returns true for Blackwell GB20x (`sm_120a` warp-MMA) GPUs supported by `dyalith-isa-sm120`.
    /// Datacenter Blackwell (`0x2900..=0x29FF`, B100/B200/GB200) is `sm_100a` (`tcgen05` / TMEM)
    /// and is intentionally excluded until the dedicated `sm_100a` backend lands.
    pub fn is_blackwell(&self) -> bool {
        matches!(
            self.device_id,
            0x2B85 // GeForce RTX 5090 (GB202)
                | 0x2B87 // GeForce RTX 5090 D (GB202)
                | 0x2BB1 // RTX PRO 6000 Blackwell Workstation (GB202)
                | 0x2BB3 // RTX PRO 6000 Blackwell Max-Q (GB202)
                | 0x2BB4 // RTX PRO 6000 Blackwell Server (GB202)
                | 0x2BB5 // RTX PRO 5000 Blackwell (GB202)
                | 0x2C02 // GeForce RTX 5080 (GB203)
                | 0x2C05 // GeForce RTX 5070 Ti (GB203)
                | 0x2C18 // GeForce RTX 5090 Laptop (GB203)
                | 0x2C19 // GeForce RTX 5080 Laptop (GB203)
                | 0x2F04 // GeForce RTX 5070 (GB205)
                | 0x2D04 // GeForce RTX 5060 Ti (GB206)
                | 0x2D05 // GeForce RTX 5060 (GB206)
        )
    }
    /// Complete architecture family including Maxwell (`sm_50`, `sm_52`).
    pub fn arch_family(&self) -> Option<GpuArchFamily> {
        if self.is_maxwell_sm50() {
            Some(GpuArchFamily::MaxwellSm50)
        } else if self.is_maxwell_sm52() {
            Some(GpuArchFamily::MaxwellSm52)
        } else if self.is_pascal_sm60() {
            Some(GpuArchFamily::PascalSm60)
        } else if self.is_pascal_sm61() {
            Some(GpuArchFamily::PascalSm61)
        } else if self.is_volta() {
            Some(GpuArchFamily::VoltaSm70)
        } else if self.is_turing() {
            Some(GpuArchFamily::TuringSm75)
        } else if self.is_ampere_sm80() {
            Some(GpuArchFamily::AmpereSm80)
        } else if self.is_ampere_sm86() {
            Some(GpuArchFamily::AmpereSm86)
        } else if self.is_ada() {
            Some(GpuArchFamily::AdaSm89)
        } else if self.is_blackwell() {
            Some(GpuArchFamily::BlackwellSm120)
        } else {
            None
        }
    }

    /// Legacy 4-architecture projection (`Pascal`/`Volta`/`Blackwell`; returns `None` for Maxwell
    /// so `qwen35_engine.rs` never confuses Maxwell with Pascal). Use [`Self::arch_family`].
    pub fn arch_kind(&self) -> Option<GpuArchKind> {
        if self.is_pascal_sm60() {
            Some(GpuArchKind::PascalSm60)
        } else if self.is_pascal_sm61() {
            Some(GpuArchKind::PascalSm61)
        } else if self.is_volta() {
            Some(GpuArchKind::VoltaSm70)
        } else if self.is_blackwell() {
            Some(GpuArchKind::BlackwellSm120)
        } else {
            None
        }
    }
    pub fn arch_label(&self) -> &'static str {
        match self.device_id {
            // Maxwell sm_50 (GM107 / GM108)
            0x1380 => "Maxwell GM107 (GeForce GTX 750 Ti, sm_50)",
            0x1381 => "Maxwell GM107 (GeForce GTX 750, sm_50)",
            0x1382 => "Maxwell GM107 (GeForce GTX 745, sm_50)",
            0x1389 => "Maxwell GM107GL (GRID M30, sm_50)",
            0x13B0 => "Maxwell GM107GLM (Quadro M2000M, sm_50)",
            0x13B1 => "Maxwell GM107GLM (Quadro M1000M, sm_50)",
            0x13B2 => "Maxwell GM107GLM (Quadro M600M, sm_50)",
            0x13B3 => "Maxwell GM107GLM (Quadro K2200M, sm_50)",
            0x13B9 => "Maxwell GM107GL (NVS 810, sm_50)",
            0x13BA => "Maxwell GM107GL (Quadro K2200, sm_50)",
            0x13BB => "Maxwell GM107GL (Quadro K620, sm_50)",
            0x13BC => "Maxwell GM107GL (Quadro K1200, sm_50)",
            0x13BD => "Maxwell GM107GL (Tesla M10, sm_50)",
            // Maxwell sm_52 (GM200 / GM204 / GM206)
            0x17C2 => "Maxwell GM200 (GeForce GTX TITAN X 12GB, sm_52)",
            0x17C8 => "Maxwell GM200 (GeForce GTX 980 Ti 6GB, sm_52)",
            0x17F0 => "Maxwell GM200GL (Quadro M6000 12GB, sm_52)",
            0x17F1 => "Maxwell GM200GL (Quadro M6000 24GB, sm_52)",
            0x17FD => "Maxwell GM200GL (Tesla M40 12GB/24GB, sm_52)",
            0x13C0 => "Maxwell GM204 (GeForce GTX 980, sm_52)",
            0x13C2 => "Maxwell GM204 (GeForce GTX 970, sm_52)",
            0x13F0 => "Maxwell GM204GL (Quadro M5000, sm_52)",
            0x13F1 => "Maxwell GM204GL (Quadro M4000, sm_52)",
            0x13F2 | 0x1613 => "Maxwell GM204GL (Tesla M60 2x8GB, sm_52)",
            0x13F3 => "Maxwell GM204GL (Tesla M6, sm_52)",
            0x1401 | 0x1406 => "Maxwell GM206 (GeForce GTX 960, sm_52)",
            0x1402 => "Maxwell GM206 (GeForce GTX 950, sm_52)",
            0x1407 => "Maxwell GM206 (GeForce GTX 750 v2, sm_52)",
            0x1430 => "Maxwell GM206GL (Quadro M2000, sm_52)",
            0x1431 => "Maxwell GM206GL (Tesla M4 4GB, sm_52)",
            // Pascal sm_60 (GP100)
            0x15F0 => "Pascal GP100 (Quadro GP100, sm_60)",
            0x15F7 => "Pascal GP100 (Tesla P100-PCIE-12GB, sm_60)",
            0x15F8 => "Pascal GP100 (Tesla P100-PCIE-16GB, sm_60)",
            0x15F9 => "Pascal GP100 (Tesla P100-SXM2-16GB, sm_60)",
            0x15FA => "Pascal GP100 (Tesla P100 DGX Station, sm_60)",
            0x15FC => "Pascal GP100 (Tesla P100-DGXS-16GB, sm_60)",
            0x15C2 => "Pascal GP100 (CMP 100-100 Headless, sm_60)",
            // Pascal sm_61 (GP102 / GP104 / GP106)
            0x1B00 => "Pascal GP102 (TITAN X Pascal, sm_61)",
            0x1B01 | 0x1B06 => "Pascal GP102 (GeForce GTX 1080 Ti, sm_61)",
            0x1B02 => "Pascal GP102 (TITAN Xp, sm_61)",
            0x1B07 => "Pascal GP102 (P102-100 Mining 10GB, sm_61)",
            0x1B30 => "Pascal GP102 (Quadro P6000, sm_61)",
            0x1B38 => "Pascal GP102 (Tesla P40 24GB, sm_61)",
            0x1B39 => "Pascal GP102 (Tesla P10, sm_61)",
            0x1B80 => "Pascal GP104 (GeForce GTX 1080, sm_61)",
            0x1B81 => "Pascal GP104 (GeForce GTX 1070 8GB, sm_61)",
            0x1B82 => "Pascal GP104 (GeForce GTX 1070 Ti 8GB, sm_61)",
            0x1B83 | 0x1B84 => "Pascal GP104 (GeForce GTX 1060 GP104, sm_61)",
            0x1B87 => "Pascal GP104 (P104-100 Mining 8GB, sm_61)",
            0x1BC7 => "Pascal GP104 (P104-101 Mining, sm_61)",
            0x1BB0 => "Pascal GP104 (Quadro P5000, sm_61)",
            0x1BB1 => "Pascal GP104 (Quadro P4000, sm_61)",
            0x1BB3 => "Pascal GP104 (Tesla P4 8GB, sm_61)",
            0x1BB4 => "Pascal GP104 (Tesla P6 16GB, sm_61)",
            0x1C02 | 0x1C03 | 0x1C04 | 0x1C06 => "Pascal GP106 (GeForce GTX 1060, sm_61)",
            0x1C07 => "Pascal GP106 (P106-100 Mining 6GB, sm_61)",
            0x1C09 => "Pascal GP106 (P106-090 Mining, sm_61)",
            0x1C30 => "Pascal GP106 (Quadro P2000, sm_61)",
            0x1C31 => "Pascal GP106 (Quadro P2200, sm_61)",
            // Volta sm_70
            0x1DF6 => "Volta GV100 (Tesla V100S-PCIE-32GB)",
            0x1DF0 => "Volta GV100 (Tesla PG500-216)",
            0x1DB6 => "Volta GV100 (Tesla V100-PCIE-32GB)",
            0x1DB4 => "Volta GV100 (Tesla V100-PCIE-16GB)",
            0x1DB5 => "Volta GV100 (Tesla V100-SXM2-16GB)",
            0x1DB8 => "Volta GV100 (Tesla V100-SXM3-32GB)",
            0x1D81 => "Volta GV100 (TITAN V)",
            // Turing sm_75 (TU102 / TU104 / TU106 / TU116 / TU117)
            0x1E02 => "Turing TU102 (TITAN RTX 24GB, sm_75)",
            0x1E03 => "Turing TU102 (GeForce RTX 2080 Ti 12GB, sm_75)",
            0x1E04 | 0x1E07 => "Turing TU102 (GeForce RTX 2080 Ti, sm_75)",
            0x1E09 => "Turing TU102 (CMP 50HX Mining 10GB, sm_75)",
            0x1E30 | 0x1E78 => "Turing TU102GL (Quadro RTX 6000/8000, sm_75)",
            0x1E35 | 0x1E37 => "Turing TU102GL (Tesla T10, sm_75)",
            0x1E36 => "Turing TU102GL (Quadro RTX 6000 24GB, sm_75)",
            0x1E38 => "Turing TU102GL (Tesla T40 24GB, sm_75)",
            0x1E81 => "Turing TU104 (GeForce RTX 2080 SUPER, sm_75)",
            0x1E82 | 0x1E87 => "Turing TU104 (GeForce RTX 2080, sm_75)",
            0x1E84 | 0x1EC2 | 0x1EC7 => "Turing TU104 (GeForce RTX 2070 SUPER, sm_75)",
            0x1E89 => "Turing TU104 (GeForce RTX 2060, sm_75)",
            0x1EB0 => "Turing TU104GL (Quadro RTX 5000 16GB, sm_75)",
            0x1EB1 => "Turing TU104GL (Quadro RTX 4000 8GB, sm_75)",
            0x1EB4 => "Turing TU104GL (Tesla T4G, sm_75)",
            0x1EB8 => "Turing TU104GL (Tesla T4 16GB, sm_75)",
            0x1F02 | 0x1F07 => "Turing TU106 (GeForce RTX 2070, sm_75)",
            0x1F03 => "Turing TU106 (GeForce RTX 2060 12GB, sm_75)",
            0x1F06 | 0x1F42 | 0x1F47 => "Turing TU106 (GeForce RTX 2060 SUPER, sm_75)",
            0x1F08 => "Turing TU106 (GeForce RTX 2060 6GB, sm_75)",
            0x1F0B => "Turing TU106 (CMP 40HX Mining 8GB, sm_75)",
            0x2182 => "Turing TU116 (GeForce GTX 1660 Ti, sm_75)",
            0x2184 => "Turing TU116 (GeForce GTX 1660, sm_75)",
            0x2187 => "Turing TU116 (GeForce GTX 1650 SUPER, sm_75)",
            0x2188 => "Turing TU116 (GeForce GTX 1650, sm_75)",
            0x2189 => "Turing TU116 (CMP 30HX Mining 6GB, sm_75)",
            0x21C4 => "Turing TU116 (GeForce GTX 1660 SUPER, sm_75)",
            0x1F82 => "Turing TU117 (GeForce GTX 1650, sm_75)",
            0x1F83 => "Turing TU117 (GeForce GTX 1630, sm_75)",
            0x1FB1 => "Turing TU117GL (T600, sm_75)",
            0x1FB2 => "Turing TU117GL (Quadro T400, sm_75)",
            0x1FF0 => "Turing TU117GL (T1000 8GB, sm_75)",
            0x1FF2 => "Turing TU117GL (T400 4GB, sm_75)",
            // Ampere sm_80 (GA100)
            0x20B0 => "Ampere GA100 (A100-SXM4-40GB, sm_80)",
            0x20B1 | 0x20F1 => "Ampere GA100 (A100-PCIe-40GB, sm_80)",
            0x20B2 => "Ampere GA100 (A100-SXM4-80GB, sm_80)",
            0x20B5 => "Ampere GA100 (A100-PCIe-80GB, sm_80)",
            0x20B7 => "Ampere GA100 (A30 PCIe 24GB, sm_80)",
            0x20BD | 0x20F6 => "Ampere GA100 (A800 40GB, sm_80)",
            0x20F3 | 0x20F5 => "Ampere GA100 (A800 80GB, sm_80)",
            0x2082 | 0x20C2 => "Ampere GA100 (CMP 170HX Headless, sm_80)",
            // Ampere sm_86 (GA102/GA103/GA104/GA106/GA107)
            0x2203 => "Ampere GA102 (GeForce RTX 3090 Ti 24GB, sm_86)",
            0x2204 => "Ampere GA102 (GeForce RTX 3090 24GB, sm_86)",
            0x2205 => "Ampere GA102 (GeForce RTX 3080 Ti 20GB, sm_86)",
            0x2206 | 0x2216 => "Ampere GA102 (GeForce RTX 3080 10GB, sm_86)",
            0x2208 => "Ampere GA102 (GeForce RTX 3080 Ti 12GB, sm_86)",
            0x220A => "Ampere GA102 (GeForce RTX 3080 12GB, sm_86)",
            0x2207 => "Ampere GA102 (GeForce RTX 3070 Ti, sm_86)",
            0x220D => "Ampere GA102 (CMP 90HX Headless, sm_86)",
            0x2230 => "Ampere GA102GL (RTX A6000 48GB, sm_86)",
            0x2231 => "Ampere GA102GL (RTX A5000 24GB, sm_86)",
            0x2232 => "Ampere GA102GL (RTX A4500 20GB, sm_86)",
            0x2233 => "Ampere GA102GL (RTX A5500 24GB, sm_86)",
            0x2235 => "Ampere GA102GL (A40 48GB, sm_86)",
            0x2236 => "Ampere GA102GL (A10 24GB, sm_86)",
            0x2237 => "Ampere GA102GL (A10G 24GB, sm_86)",
            0x2482 | 0x248C => "Ampere GA104 (GeForce RTX 3070 Ti, sm_86)",
            0x2484 | 0x2488 => "Ampere GA104 (GeForce RTX 3070, sm_86)",
            0x2486 | 0x2489 | 0x24C9 => "Ampere GA104 (GeForce RTX 3060 Ti, sm_86)",
            0x248A => "Ampere GA104 (CMP 70HX Headless, sm_86)",
            0x24B0 => "Ampere GA104GL (RTX A4000 16GB, sm_86)",
            0x2501 | 0x2503 | 0x2504 | 0x2509 | 0x2544 => "Ampere GA106 (GeForce RTX 3060 12GB, sm_86)",
            0x2531 => "Ampere GA106 (RTX A2000 6GB, sm_86)",
            0x2571 => "Ampere GA106 (RTX A2000 12GB, sm_86)",
            0x25B6 => "Ampere GA107GL (A2 / A16, sm_86)",
            // Ada Lovelace sm_89 (AD102 / AD103 / AD104 / AD106 / AD107)
            0x2681 => "Ada AD102 (RTX TITAN Ada, sm_89)",
            0x2682 => "Ada AD102 (GeForce RTX 4090 Ti, sm_89)",
            0x2684 => "Ada AD102 (GeForce RTX 4090, sm_89)",
            0x2685 => "Ada AD102 (GeForce RTX 4090 D, sm_89)",
            0x2687 => "Ada AD102 (GeForce RTX 4080, sm_89)",
            0x2689 => "Ada AD102 (GeForce RTX 4070 Ti SUPER, sm_89)",
            0x26B1 => "Ada AD102GL (RTX 6000 Ada Generation, sm_89)",
            0x26B2 => "Ada AD102GL (RTX 5000 Ada Generation, sm_89)",
            0x26B3 => "Ada AD102GL (RTX 5880 Ada Generation, sm_89)",
            0x26B5 => "Ada AD102GL (L40, sm_89)",
            0x26B7 | 0x26BA => "Ada AD102GL (L20, sm_89)",
            0x26B8 => "Ada AD102GL (L40G, sm_89)",
            0x26B9 => "Ada AD102GL (L40S, sm_89)",
            0x26BB => "Ada AD102GL (L30, sm_89)",
            0x26F5 => "Ada AD102GL (L40 CNX, sm_89)",
            0x2702 | 0x2703 => "Ada AD103 (GeForce RTX 4080 SUPER, sm_89)",
            0x2704 => "Ada AD103 (GeForce RTX 4080, sm_89)",
            0x2705 => "Ada AD103 (GeForce RTX 4070 Ti SUPER, sm_89)",
            0x2709 => "Ada AD103 (GeForce RTX 4070, sm_89)",
            0x2717 | 0x2757 => "Ada AD103M (GeForce RTX 4090 Laptop GPU, sm_89)",
            0x2730 => "Ada AD103GLM (RTX 5000 Ada Laptop GPU, sm_89)",
            0x2770 => "Ada AD103GLM (RTX 5000 Ada Embedded GPU, sm_89)",
            0x2782 => "Ada AD104 (GeForce RTX 4070 Ti, sm_89)",
            0x2783 => "Ada AD104 (GeForce RTX 4070 SUPER, sm_89)",
            0x2786 => "Ada AD104 (GeForce RTX 4070, sm_89)",
            0x2788 => "Ada AD104 (GeForce RTX 4060 Ti, sm_89)",
            0x27A0 | 0x27E0 => "Ada AD104M (GeForce RTX 4080 Laptop GPU, sm_89)",
            0x27B0 => "Ada AD104GL (RTX 4000 SFF Ada Generation, sm_89)",
            0x27B1 => "Ada AD104GL (RTX 4500 Ada Generation, sm_89)",
            0x27B2 => "Ada AD104GL (RTX 4000 Ada Generation, sm_89)",
            0x27B6 => "Ada AD104GL (L2, sm_89)",
            0x27B7 => "Ada AD104GL (L16, sm_89)",
            0x27B8 => "Ada AD104GL (L4, sm_89)",
            0x27BA => "Ada AD104GLM (RTX 4000 Ada Laptop GPU, sm_89)",
            0x27BB => "Ada AD104GLM (RTX 3500 Ada Laptop GPU, sm_89)",
            0x2803 => "Ada AD106 (GeForce RTX 4060 Ti, sm_89)",
            0x2805 => "Ada AD106 (GeForce RTX 4060 Ti 16GB, sm_89)",
            0x2808 => "Ada AD106 (GeForce RTX 4060, sm_89)",
            0x2820 | 0x2860 => "Ada AD106M (GeForce RTX 4070 Laptop GPU, sm_89)",
            0x2838 => "Ada AD106GLM (RTX 3000 Ada Laptop GPU, sm_89)",
            0x2882 => "Ada AD107 (GeForce RTX 4060, sm_89)",
            0x28A0 | 0x28E0 => "Ada AD107M (GeForce RTX 4060 Laptop GPU, sm_89)",
            0x28A1 | 0x28E1 => "Ada AD107M (GeForce RTX 4050 Laptop GPU, sm_89)",
            0x28B0 => "Ada AD107GL (RTX 2000 Ada Generation, sm_89)",
            0x28B8 => "Ada AD107GLM (RTX 2000 Ada Laptop GPU, sm_89)",
            // Blackwell sm_120a
            0x2B85 => "Blackwell GB202 (GeForce RTX 5090)",
            0x2B87 => "Blackwell GB202 (GeForce RTX 5090 D)",
            0x2BB1 => "Blackwell GB202 (RTX PRO 6000 Workstation)",
            0x2BB3 | 0x2BB4 => "Blackwell GB202 (RTX PRO 6000)",
            0x2BB5 => "Blackwell GB202 (RTX PRO 5000)",
            0x2C02 => "Blackwell GB203 (GeForce RTX 5080)",
            0x2C05 => "Blackwell GB203 (GeForce RTX 5070 Ti)",
            0x2F04 => "Blackwell GB205 (GeForce RTX 5070)",
            0x2D04 => "Blackwell GB206 (GeForce RTX 5060 Ti)",
            0x2D05 => "Blackwell GB206 (GeForce RTX 5060)",
            0x2900..=0x29FF => "Blackwell Datacenter GB100/B200 (sm_100a, unsupported by sm_120a)",
            0x1CB3 => "Pascal GP107 (Quadro P400)",
            _ if self.is_maxwell_sm50() => "Maxwell GM10x (sm_50)",
            _ if self.is_maxwell_sm52() => "Maxwell GM20x (sm_52)",
            _ if self.is_pascal_sm60() => "Pascal GP100 (sm_60)",
            _ if self.is_pascal_sm61() => "Pascal GP10x (sm_61)",
            _ if self.is_volta() => "Volta GV100",
            _ if self.is_turing() => "Turing TU10x/TU11x (sm_75)",
            _ if self.is_ampere_sm80() => "Ampere GA100 (sm_80)",
            _ if self.is_ampere_sm86() => "Ampere GA10x (sm_86)",
            _ if self.is_ada() => "Ada Lovelace AD10x (sm_89)",
            _ if self.is_blackwell() => "Blackwell GB20x",
            _ => "Unsupported NVIDIA GPU",
        }
    }

    /// Relative SM compute/clock performance weight used for heterogeneous expert-parallel partitioning
    /// across mixed Volta fleets (e.g., `2× PG500-216 (1380 MHz) + 2× V100S-32GB (1597 MHz)` -> `[88, 104, 104, 88]`).
    /// Homogeneous fleets have identical weights and receive exact uniform `384 / tp` splits.
    pub fn sm_perf_weight(&self) -> u32 {
        match self.device_id {
            0x1DF6 | 0x1DB8 => 160, // V100S-PCIE-32GB / V100-SXM3-32GB (1597 MHz SM)
            0x1DB5 => 153,          // V100-SXM2-16GB (1530 MHz SM)
            0x1DF0 | 0x1DB6 | 0x1DB4 | 0x1D81 => 138, // PG500-216 / V100-PCIE-32GB / 16GB (1380 MHz SM)
            _ => 138,
        }
    }

    /// Query this GPU's hardware PCIe NUMA node from Linux sysfs (`/sys/bus/pci/devices/.../numa_node`),
    /// falling back to `0` (GPUs 0,1) / `1` (GPUs 2,3) on dual-socket hosts.
    pub fn numa_node(&self) -> usize {
        let p = format!("/sys/bus/pci/devices/0000:{:02x}:{:02x}.0/numa_node", self.pci_bus, self.pci_slot);
        if let Ok(s) = std::fs::read_to_string(&p) {
            if let Ok(n) = s.trim().parse::<i32>() {
                if n >= 0 {
                    return n as usize;
                }
            }
        }
        if self.minor >= 2 { 1 } else { 0 }
    }
}

pub struct GpuBuffer {
    pub handle: u32,
    pub gpu_va: u64,
    pub size: usize,
    pub cpu_ptr: *mut u8,
}

impl GpuBuffer {
    pub fn as_slice(&self) -> &[u8] {
        assert!(!self.cpu_ptr.is_null());
        unsafe { std::slice::from_raw_parts(self.cpu_ptr, self.size) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        assert!(!self.cpu_ptr.is_null());
        unsafe { std::slice::from_raw_parts_mut(self.cpu_ptr, self.size) }
    }
}

struct ChannelState {
    h_chan: u32,
    h_obj: u32,
    token: u32,
    ring_va: u64,
    ring_cpu: *mut u64,
    userd_cpu: *mut u8,
    /// Non-zero on Pascal (`0xC06F`), where RM allocates BAR1 USERD per channel and we `mmap` `h_chan`.
    userd_map_len: usize,
    pb_va: u64,
    pb_cpu: *mut u32,
    pb_cursor_dwords: usize,
    gp_put: u32,
}

pub struct VoltaDevice {
    session: Arc<NvSession>,
    fd_ctl: i32,
    fd_dev: i32,
    fd_uvm: i32,
    pub card: CardSummary,
    arch: GpuArchKind,
    family: GpuArchFamily,
    driver_major: u32,
    r615_abi: bool,
    sm_version: u32,
    sass_version: u8,
    sm_count: u32,
    usermode_class: u32,
    gpfifo_class: u32,
    compute_class: u32,
    dma_class: u32,
    root: u32,
    h_device: u32,
    h_subdevice: u32,
    h_virtmem: u32,
    h_usermode: u32,
    h_vaspace: u32,
    h_chan_grp: u32,
    h_ctxshare: u32,
    gpu_uuid: [u8; 16],
    usermode_mmio: *mut u8,
    gpfifo_buf: GpuBuffer,
    notifier_buf: GpuBuffer,
    local_mem: GpuBuffer,
    sem_buf: GpuBuffer,
    sem_seq: u32,
    batch_slot_cursor: usize,
    compute_ch: ChannelState,
    copy_ch: ChannelState,
    copy_ch2: Option<ChannelState>,
    allocations: Vec<GpuBuffer>,
    /// PR #36: RM handles duplicated via `NV_ESC_RM_DUP_OBJECT` for cross-GPU peer sysmem mappings.
    peer_dup_handles: Vec<u32>,
    /// PR #36: `NV50_P2P (0x503B)` RM P2P objects allocated for intra-socket `NODE` P2P links.
    p2p_objects: Vec<u32>,
    /// PR #36 Pillar 3: Persistent double-buffered GPFIFO pushbuffer replay cache + `DEPENDENT_QMD` chaining.
    pushbuf_replay_enabled: bool,
    dependent_qmd_enabled: bool,
    replay_buf: Option<GpuBuffer>,
    replay_cursor: usize,
    replay_templates: Vec<ReplayTemplate>,
    replay_hits: u64,
    replay_misses: u64,
    replay_dep_links_exec: u64,
    /// Cached upper 32 bits programmed into `NVC0C0_SET_PROGRAM_REGION_A/B` on Pascal (`0xC0C0`/`0xC1C0`).
    pascal_prog_region_hi: Option<u32>,
}

// SAFETY: Each `VoltaDevice` exclusively owns its hardware channels, MMIO doorbell mapping,
// and buffer allocations, while sharing the thread-safe `Arc<NvSession>`.
unsafe impl Send for VoltaDevice {}

fn open_dev(path: &str) -> Result<i32, String> {
    let c = CString::new(path).unwrap();
    let fd = unsafe { open(c.as_ptr(), O_RDWR | O_CLOEXEC) };
    if fd < 0 {
        return Err(format!("open({path}) failed: errno={}", last_errno()));
    }
    Ok(fd)
}

fn nv_ioctl<T>(fd: i32, nr: u32, arg: &mut T) -> Result<(), String> {
    let cmd = nv_iowr_cmd(nr, std::mem::size_of::<T>());
    let r = unsafe { ioctl(fd, cmd, arg as *mut T) };
    if r != 0 {
        return Err(format!("ioctl(nr=0x{nr:x}, cmd=0x{cmd:x}) failed: ret={r}, errno={}", last_errno()));
    }
    Ok(())
}

fn uvm_ioctl<T>(fd: i32, cmd: u64, arg: &mut T) -> Result<(), String> {
    let r = unsafe { ioctl(fd, cmd, arg as *mut T) };
    if r != 0 {
        return Err(format!("uvm_ioctl(cmd=0x{cmd:x}) failed: ret={r}, errno={}", last_errno()));
    }
    Ok(())
}

/// Encode NVIDIA incrementing method header (type 2 = INC).
#[inline]
pub fn push_mthd(pb: &mut Vec<u32>, subc: u32, mthd: u32, vals: &[u32]) {
    let hdr = (2u32 << 28) | ((vals.len() as u32) << 16) | ((subc & 7) << 13) | (mthd >> 2);
    pb.push(hdr);
    pb.extend_from_slice(vals);
}

/// Encode host-channel semaphore release (`0xC06F` on Pascal, `0xC36F`+ on Volta/Blackwell).
fn push_host_sem_release_arch(
    is_pascal: bool,
    pb: &mut Vec<u32>,
    addr: u64,
    val: u32,
    timestamp: bool,
    non_stall_intr: bool,
) {
    assert!(addr < (1u64 << 40), "host semaphore addr must be < 40 bits");
    if is_pascal {
        // NVC06F_SEMAPHOREA (0x10 = HI), B (0x14 = LO), C (0x18 = PAYLOAD), D (0x1C = OPERATION)
        // RELEASE = 0x2, RELEASE_WFI_EN = 0 (bit 20 cleared!), SIZE_16BYTE = 0 / SIZE_4BYTE = 1 (bit 24)
        let mut op = 0x2u32;
        if !timestamp {
            op |= 1u32 << 24;
        }
        push_mthd(
            pb,
            0,
            NVC06F_SEMAPHOREA,
            &[
                ((addr >> 32) & 0xFF) as u32,
                (addr & 0xFFFF_FFFC) as u32,
                val,
                op,
            ],
        );
    } else {
        // NVC36F_SEM_ADDR_LO (0x5c), HI (0x60), PAYLOAD_LO (0x64), PAYLOAD_HI (0x68), EXECUTE (0x6c)
        let mut exec = 1u32 // OPERATION_RELEASE
            | (1u32 << 20); // RELEASE_WFI_EN
        if timestamp {
            exec |= 1u32 << 25; // RELEASE_TIMESTAMP_EN (writes 16 bytes: val, 0, ts_lo, ts_hi)
        }
        push_mthd(
            pb,
            0,
            NVC36F_SEM_ADDR_LO,
            &[
                (addr & 0xFFFF_FFFF) as u32,
                ((addr >> 32) & 0xFF) as u32,
                val,
                0,
                exec,
            ],
        );
    }
    if non_stall_intr {
        push_mthd(pb, 0, NVC36F_NON_STALL_INTERRUPT, &[0]);
    }
}

/// Encode host-channel semaphore acquire (`>= val`, TSG switch enabled) on Pascal (`0xC06F`) or Volta (`0xC36F`).
fn push_host_sem_acquire_geq_arch(is_pascal: bool, pb: &mut Vec<u32>, addr: u64, val: u32) {
    assert!(addr < (1u64 << 40), "host semaphore addr must be < 40 bits");
    if is_pascal {
        // NVC06F_SEMAPHORED: OPERATION_ACQ_GEQ (0x4) | ACQUIRE_SWITCH_ENABLED (1<<12)
        push_mthd(
            pb,
            0,
            NVC06F_SEMAPHOREA,
            &[
                ((addr >> 32) & 0xFF) as u32,
                (addr & 0xFFFF_FFFC) as u32,
                val,
                0x4u32 | (1u32 << 12),
            ],
        );
    } else {
        static VOLTA_ACQ_FLAGS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let acq_flags = *VOLTA_ACQ_FLAGS.get_or_init(|| {
            if std::env::var_os("VOLTA_AR_SWITCH_TSG").is_some() {
                3u32 | (1u32 << 12) // OPERATION_ACQ_CIRC_GEQ | ACQUIRE_SWITCH_TSG_EN
            } else {
                3u32 // OPERATION_ACQ_CIRC_GEQ (tight PBDMA poll, zero TSG switch stall)
            }
        });
        push_mthd(
            pb,
            0,
            NVC36F_SEM_ADDR_LO,
            &[
                (addr & 0xFFFF_FFFF) as u32,
                ((addr >> 32) & 0xFF) as u32,
                val,
                0,
                acq_flags,
            ],
        );
    }
}

pub fn enumerate_cards() -> Result<Vec<CardSummary>, String> {
    let fd_ctl = open_dev("/dev/nvidiactl")?;
    let mut cards = [NvIoctlCardInfo::default(); 64];
    let res = nv_ioctl(fd_ctl, NV_ESC_CARD_INFO, &mut cards);
    unsafe { close(fd_ctl) };
    res?;

    let mut out = Vec::new();
    for (idx, c) in cards.iter().enumerate() {
        if c.valid != 0 {
            let dev_path = format!("/dev/nvidia{}", c.minor_number);
            if !std::path::Path::new(&dev_path).exists() {
                continue;
            }
            out.push(CardSummary {
                index: idx,
                minor: c.minor_number,
                gpu_id: c.gpu_id,
                vendor_id: c.pci_info.vendor_id,
                device_id: c.pci_info.device_id,
                pci_bus: c.pci_info.bus,
                pci_slot: c.pci_info.slot,
                fb_mib: c.fb_size / (1024 * 1024),
            });
        }
    }
    Ok(out)
}

impl VoltaDevice {
    pub fn open(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::VoltaOnly)
    }

    /// Open a Maxwell (`sm_50` GM107/GM108 or `sm_52` GM200/GM204/GM206) GPU directly via RM/UVM (`QMDV01_07`).
    pub fn open_maxwell(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::MaxwellOnly)
    }

    /// Open a Maxwell (`sm_50`/`sm_52`) or Pascal (`sm_60`/`sm_61`) GPU directly via RM/UVM.
    pub fn open_maxwell_or_pascal(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::MaxwellOrPascal)
    }

    /// Open a Pascal (`sm_60` GP100 or `sm_61` GP102/GP104/GP106) GPU directly via RM/UVM (`QMDV02_01`).
    pub fn open_pascal(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::PascalOnly)
    }

    /// Open a Turing (`sm_75`: Tesla T4, RTX 20x0/2080 Ti 22GB mod, Quadro RTX, CMP 30HX/40HX/50HX) GPU via RM/UVM (`QMDV02_03`).
    pub fn open_turing(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::TuringOnly)
    }

    /// Open an Ampere (`sm_80` GA100 or `sm_86` GA102..GA107) GPU directly via open RM/UVM (`QMDV03_00`).
    pub fn open_ampere(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::AmpereOnly)
    }

    /// Open an Ada Lovelace (`sm_89` AD102/AD103/AD104/AD106/AD107) GPU directly via RM/UVM (`QMDV03_00`).
    pub fn open_ada(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::AdaOnly)
    }

    /// Open a consumer / workstation Blackwell (`sm_120a`) GPU directly via open RM/UVM (`QMDV05_00`).
    pub fn open_blackwell(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::BlackwellOnly)
    }

    /// Open any legacy-compatible bare-metal GPU (Pascal `sm_60`/`sm_61`, Volta `sm_70`, or Blackwell `sm_120a`).
    pub fn open_any(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::AnySupported)
    }

    /// Open any supported bare-metal GPU including Maxwell (`sm_50`/`sm_52`, `sm_60`/`sm_61`, `sm_70`, `sm_120a`).
    pub fn open_any_with_maxwell(requested_gpu: Option<usize>) -> Result<Self, String> {
        Self::open_with_filter(requested_gpu, DeviceOpenFilter::AnyWithMaxwell)
    }

    /// Authoritative architecture family including Maxwell (`sm_50`, `sm_52`).
    #[inline]
    pub fn family(&self) -> GpuArchFamily {
        self.family
    }

    /// Legacy 4-architecture projection; use [`Self::family`] when Maxwell `sm_50`/`sm_52` may be open.
    #[inline]
    pub fn arch(&self) -> GpuArchKind {
        self.arch
    }

    #[inline]
    pub fn is_maxwell(&self) -> bool {
        self.family.is_maxwell()
    }

    #[inline]
    pub fn is_maxwell_sm50(&self) -> bool {
        self.family == GpuArchFamily::MaxwellSm50
    }

    #[inline]
    pub fn is_maxwell_sm52(&self) -> bool {
        self.family == GpuArchFamily::MaxwellSm52
    }

    #[inline]
    pub fn is_maxwell_or_pascal(&self) -> bool {
        self.family.is_maxwell_or_pascal()
    }

    #[inline]
    pub fn is_pascal(&self) -> bool {
        self.family.is_pascal()
    }

    #[inline]
    pub fn is_pascal_sm60(&self) -> bool {
        self.family == GpuArchFamily::PascalSm60
    }

    #[inline]
    pub fn is_pascal_sm61(&self) -> bool {
        self.family == GpuArchFamily::PascalSm61
    }

    #[inline]
    pub fn is_turing(&self) -> bool {
        self.family == GpuArchFamily::TuringSm75
    }

    pub fn is_ampere(&self) -> bool {
        self.family.is_ampere()
    }

    #[inline]
    pub fn is_ampere_sm80(&self) -> bool {
        self.family == GpuArchFamily::AmpereSm80
    }

    #[inline]
    pub fn is_ampere_sm86(&self) -> bool {
        self.family == GpuArchFamily::AmpereSm86
    }

    pub fn is_ada(&self) -> bool {
        self.family == GpuArchFamily::AdaSm89
    }

    #[inline]
    pub fn is_blackwell(&self) -> bool {
        self.family == GpuArchFamily::BlackwellSm120
    }

    #[inline]
    pub fn driver_major(&self) -> u32 {
        self.driver_major
    }

    #[inline]
    pub fn sm_version(&self) -> u32 {
        self.sm_version
    }

    #[inline]
    pub fn sass_version(&self) -> u8 {
        self.sass_version
    }

    #[inline]
    pub fn sm_count(&self) -> u32 {
        self.sm_count
    }

    #[inline]
    pub fn rm_classes(&self) -> (u32, u32, u32, u32) {
        (self.usermode_class, self.gpfifo_class, self.compute_class, self.dma_class)
    }

    fn open_with_filter(requested_gpu: Option<usize>, filter: DeviceOpenFilter) -> Result<Self, String> {
        let cards = enumerate_cards()?;
        if cards.is_empty() {
            return Err("no valid NVIDIA GPUs reported by /dev/nvidiactl".into());
        }

        let card = match requested_gpu {
            Some(i) => cards
                .iter()
                .find(|c| c.minor as usize == i || c.index == i)
                .cloned()
                .ok_or_else(|| format!("GPU {i} not found"))?,
            None => match filter {
                DeviceOpenFilter::MaxwellOnly => cards
                    .iter()
                    .find(|c| c.is_maxwell())
                    .cloned()
                    .ok_or_else(|| "no Maxwell sm_50/sm_52 GPU found (specify --gpu explicitly)".to_string())?,
                DeviceOpenFilter::MaxwellOrPascal => cards
                    .iter()
                    .find(|c| c.is_maxwell_or_pascal())
                    .cloned()
                    .ok_or_else(|| "no Maxwell sm_50/sm_52 or Pascal sm_60/sm_61 GPU found (specify --gpu explicitly)".to_string())?,
                DeviceOpenFilter::PascalOnly => cards
                    .iter()
                    .find(|c| c.is_pascal())
                    .cloned()
                    .ok_or_else(|| "no Pascal sm_60/sm_61 GPU found (specify --gpu explicitly)".to_string())?,
                DeviceOpenFilter::VoltaOnly => cards
                    .iter()
                    .find(|c| c.is_volta())
                    .cloned()
                    .ok_or_else(|| "no Volta GV100 GPU found (specify --gpu explicitly)".to_string())?,
                DeviceOpenFilter::TuringOnly => cards
                    .iter()
                    .find(|c| c.is_turing())
                    .cloned()
                    .ok_or_else(|| "no Turing sm_75 GPU found (specify --gpu explicitly)".to_string())?,
                DeviceOpenFilter::AmpereOnly => cards
                    .iter()
                    .find(|c| c.is_ampere())
                    .cloned()
                    .ok_or_else(|| "no Ampere sm_80/sm_86 GPU found (specify --gpu explicitly)".to_string())?,
                DeviceOpenFilter::AdaOnly => cards
                    .iter()
                    .find(|c| c.is_ada())
                    .cloned()
                    .ok_or_else(|| "no Ada Lovelace sm_89 GPU found (specify --gpu explicitly)".to_string())?,
                DeviceOpenFilter::BlackwellOnly => cards
                    .iter()
                    .find(|c| c.is_blackwell())
                    .cloned()
                    .ok_or_else(|| "no Blackwell GPU found (specify --gpu explicitly)".to_string())?,
                DeviceOpenFilter::AnySupported => cards
                    .iter()
                    .find(|c| c.is_volta() || c.is_blackwell() || c.is_pascal())
                    .cloned()
                    .ok_or_else(|| "no Pascal, Volta GV100, or Blackwell GPU found".to_string())?,
                DeviceOpenFilter::AnyWithMaxwell => cards
                    .iter()
                    .find(|c| c.is_volta() || c.is_turing() || c.is_ampere() || c.is_ada() || c.is_blackwell() || c.is_pascal() || c.is_maxwell())
                    .cloned()
                    .ok_or_else(|| "no Maxwell, Pascal, Volta GV100, Turing sm_75, Ampere, Ada, or Blackwell GPU found".to_string())?,
            },
        };
        let family = match filter {
            DeviceOpenFilter::MaxwellOnly => match card.arch_family() {
                Some(f) if f.is_maxwell() => f,
                _ => {
                    return Err(format!(
                        "GPU {} (0x{:04x}, {}) is not Maxwell sm_50/sm_52; refusing to run QMDV01_07 on it",
                        card.minor,
                        card.device_id,
                        card.arch_label()
                    ));
                }
            },
            DeviceOpenFilter::MaxwellOrPascal => match card.arch_family() {
                Some(f) if f.is_maxwell_or_pascal() => f,
                _ => {
                    return Err(format!(
                        "GPU {} (0x{:04x}, {}) is not Maxwell sm_50/sm_52 or Pascal sm_60/sm_61",
                        card.minor,
                        card.device_id,
                        card.arch_label()
                    ));
                }
            },
            DeviceOpenFilter::PascalOnly => match card.arch_family() {
                Some(f) if f.is_pascal() => f,
                _ => {
                    return Err(format!(
                        "GPU {} (0x{:04x}, {}) is not Pascal sm_60/sm_61; refusing to run QMDV02_01 on it",
                        card.minor,
                        card.device_id,
                        card.arch_label()
                    ));
                }
            },
            DeviceOpenFilter::VoltaOnly => {
                if !card.is_volta() {
                    return Err(format!(
                        "GPU {} (0x{:04x}) is not Volta GV100; refusing to run sm_70 QMDV02_02 on it",
                        card.minor, card.device_id
                    ));
                }
                GpuArchFamily::VoltaSm70
            }
            DeviceOpenFilter::TuringOnly => {
                if !card.is_turing() {
                    return Err(format!(
                        "GPU {} (0x{:04x}, {}) is not Turing sm_75; refusing to run QMDV02_03 on it",
                        card.minor,
                        card.device_id,
                        card.arch_label()
                    ));
                }
                GpuArchFamily::TuringSm75
            }
            DeviceOpenFilter::AmpereOnly => match card.arch_family() {
                Some(f) if f.is_ampere() => f,
                _ => {
                    return Err(format!(
                        "GPU {} (0x{:04x}, {}) is not Ampere sm_80/sm_86; refusing to run QMDV03_00 on it",
                        card.minor,
                        card.device_id,
                        card.arch_label()
                    ));
                }
            },
            DeviceOpenFilter::AdaOnly => {
                if !card.is_ada() {
                    return Err(format!(
                        "GPU {} (0x{:04x}, {}) is not Ada Lovelace sm_89; refusing to run QMDV03_00 on it",
                        card.minor,
                        card.device_id,
                        card.arch_label()
                    ));
                }
                GpuArchFamily::AdaSm89
            }
            DeviceOpenFilter::BlackwellOnly => {
                if !card.is_blackwell() {
                    return Err(format!(
                        "GPU {} (0x{:04x}) is not Blackwell; refusing to run sm_120 QMDV05_00 on it",
                        card.minor, card.device_id
                    ));
                }
                GpuArchFamily::BlackwellSm120
            }
            DeviceOpenFilter::AnySupported => card
                .arch_kind()
                .and_then(|_| card.arch_family())
                .ok_or_else(|| {
                    format!(
                        "GPU {} (0x{:04x}, {}) is not a supported Pascal, Volta, or Blackwell GPU",
                        card.minor,
                        card.device_id,
                        card.arch_label()
                    )
                })?,
            DeviceOpenFilter::AnyWithMaxwell => card.arch_family().ok_or_else(|| {
                format!(
                    "GPU {} (0x{:04x}, {}) is not a supported Maxwell, Pascal, Volta, or Blackwell GPU",
                    card.minor,
                    card.device_id,
                    card.arch_label()
                )
            })?,
        };
        let arch = family.to_legacy_kind().unwrap_or(GpuArchKind::PascalSm60);

        let driver_major = detect_nv_driver_major().unwrap_or(580);
        let r615_abi = driver_major >= 600;

        // 1-2. Acquire shared process-wide RM client + UVM session (enables UVA & PCIe BAR1 P2P across GPUs!)
        let session = NvSession::get_or_init()?;
        let fd_ctl = session.fd_ctl;
        let fd_uvm = session.fd_uvm;
        let root = session.root;

        // Serialize per-GPU RM/UVM registration cleanly across parallel TP=4 worker threads.
        let _reg_guard = session.reg_lock.lock().unwrap_or_else(|e| e.into_inner());

        // 3. Open and register GPU device node
        let fd_dev = Self::new_gpu_fd(fd_ctl, card.minor)?;

        // 4. Query deviceInstance
        let mut id_info = Nv0000CtrlGpuGetIdInfoV2Params { gpuId: card.gpu_id, ..Default::default() };
        Self::rm_control_raw(fd_ctl, root, root, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, &mut id_info)?;

        // 5. Allocate NV01_DEVICE_0, NV20_SUBDEVICE_0, NV01_MEMORY_VIRTUAL
        let mut dev_p = Nv0080AllocParameters {
            deviceId: id_info.deviceInstance,
            hClientShare: root,
            vaMode: 0,
            ..Default::default()
        };
        let h_device = Self::rm_alloc_typed(fd_ctl, root, root, NV01_DEVICE_0, &mut dev_p)?;

        let mut sub_p = Nv2080AllocParameters { subDeviceId: 0 };
        let h_subdevice = Self::rm_alloc_typed(fd_ctl, root, h_device, NV20_SUBDEVICE_0, &mut sub_p)?;

        let mut vm_p = NvMemoryVirtualAllocationParams {
            offset: 0,
            limit: 0x0001_FFFF_FFFF_FFFF,
            hVASpace: 0,
            _pad: 0,
        };
        let h_virtmem = Self::rm_alloc_typed(fd_ctl, root, h_device, NV01_MEMORY_VIRTUAL, &mut vm_p)?;

        // 6. Select and verify hardware classes for this GPU architecture
        let classes = Self::query_classlist(fd_ctl, root, h_device)?;
        let pick_class = |candidates: &[u32], label: &str| -> Result<u32, String> {
            candidates
                .iter()
                .copied()
                .find(|c| classes.contains(c))
                .ok_or_else(|| {
                    format!(
                        "required {label} class (candidates {:x?}) missing on GPU {}",
                        candidates, card.minor
                    )
                })
        };
        let (usermode_class, gpfifo_class, compute_class, dma_class) = match family {
            GpuArchFamily::MaxwellSm50 => (
                0,
                pick_class(&[MAXWELL_CHANNEL_GPFIFO_A], "MAXWELL_CHANNEL_GPFIFO_A")?,
                pick_class(&[MAXWELL_COMPUTE_A], "MAXWELL_COMPUTE_A")?,
                pick_class(&[MAXWELL_DMA_COPY_A], "MAXWELL_DMA_COPY_A")?,
            ),
            GpuArchFamily::MaxwellSm52 => (
                0,
                pick_class(&[MAXWELL_CHANNEL_GPFIFO_A], "MAXWELL_CHANNEL_GPFIFO_A")?,
                pick_class(&[MAXWELL_COMPUTE_B, MAXWELL_COMPUTE_A], "MAXWELL_COMPUTE_B")?,
                pick_class(&[MAXWELL_DMA_COPY_A], "MAXWELL_DMA_COPY_A")?,
            ),
            GpuArchFamily::PascalSm60 => (
                0,
                pick_class(&[PASCAL_CHANNEL_GPFIFO_A], "PASCAL_CHANNEL_GPFIFO")?,
                pick_class(&[PASCAL_COMPUTE_A], "PASCAL_COMPUTE_A")?,
                pick_class(&[PASCAL_DMA_COPY_A, PASCAL_DMA_COPY_B], "PASCAL_DMA_COPY")?,
            ),
            GpuArchFamily::PascalSm61 => (
                0,
                pick_class(&[PASCAL_CHANNEL_GPFIFO_A], "PASCAL_CHANNEL_GPFIFO")?,
                pick_class(&[PASCAL_COMPUTE_B, PASCAL_COMPUTE_A], "PASCAL_COMPUTE_B")?,
                pick_class(&[PASCAL_DMA_COPY_B, PASCAL_DMA_COPY_A], "PASCAL_DMA_COPY")?,
            ),
            GpuArchFamily::VoltaSm70 => (
                pick_class(&[VOLTA_USERMODE_A], "VOLTA_USERMODE")?,
                pick_class(&[VOLTA_CHANNEL_GPFIFO_A], "VOLTA_CHANNEL_GPFIFO")?,
                pick_class(&[VOLTA_COMPUTE_A], "VOLTA_COMPUTE")?,
                pick_class(&[VOLTA_DMA_COPY_A], "VOLTA_DMA_COPY")?,
            ),
            GpuArchFamily::TuringSm75 => (
                pick_class(&[TURING_USERMODE_A], "TURING_USERMODE_A")?,
                pick_class(&[TURING_CHANNEL_GPFIFO_A], "TURING_CHANNEL_GPFIFO_A")?,
                pick_class(&[TURING_COMPUTE_A], "TURING_COMPUTE_A")?,
                pick_class(&[TURING_DMA_COPY_A], "TURING_DMA_COPY_A")?,
            ),
            GpuArchFamily::AmpereSm80 => (
                pick_class(
                    &[AMPERE_USERMODE_A, TURING_USERMODE_A, HOPPER_USERMODE_A],
                    "AMPERE_USERMODE",
                )?,
                pick_class(&[AMPERE_CHANNEL_GPFIFO_A], "AMPERE_CHANNEL_GPFIFO_A")?,
                pick_class(&[AMPERE_COMPUTE_A], "AMPERE_COMPUTE_A")?,
                pick_class(&[AMPERE_DMA_COPY_A, AMPERE_DMA_COPY_B], "AMPERE_DMA_COPY")?,
            ),
            GpuArchFamily::AmpereSm86 => (
                pick_class(
                    &[AMPERE_USERMODE_A, TURING_USERMODE_A, HOPPER_USERMODE_A],
                    "AMPERE_USERMODE",
                )?,
                pick_class(&[AMPERE_CHANNEL_GPFIFO_A], "AMPERE_CHANNEL_GPFIFO_A")?,
                pick_class(&[AMPERE_COMPUTE_B, AMPERE_COMPUTE_A], "AMPERE_COMPUTE_B")?,
                pick_class(&[AMPERE_DMA_COPY_B, AMPERE_DMA_COPY_A], "AMPERE_DMA_COPY")?,
            ),
            GpuArchFamily::AdaSm89 => (
                pick_class(
                    &[HOPPER_USERMODE_A, TURING_USERMODE_A, BLACKWELL_USERMODE_A],
                    "ADA_USERMODE",
                )?,
                pick_class(
                    &[HOPPER_CHANNEL_GPFIFO_A, AMPERE_CHANNEL_GPFIFO_A],
                    "ADA_CHANNEL_GPFIFO",
                )?,
                pick_class(
                    &[ADA_COMPUTE_A, AMPERE_COMPUTE_B, AMPERE_COMPUTE_A],
                    "ADA_COMPUTE",
                )?,
                pick_class(
                    &[HOPPER_DMA_COPY_A, AMPERE_DMA_COPY_B, AMPERE_DMA_COPY_A],
                    "ADA_DMA_COPY",
                )?,
            ),
            GpuArchFamily::BlackwellSm120 => (
                pick_class(
                    &[HOPPER_USERMODE_A, BLACKWELL_USERMODE_A, TURING_USERMODE_A],
                    "BLACKWELL_USERMODE",
                )?,
                pick_class(
                    &[BLACKWELL_CHANNEL_GPFIFO_B, BLACKWELL_CHANNEL_GPFIFO_A],
                    "BLACKWELL_CHANNEL_GPFIFO",
                )?,
                pick_class(&[BLACKWELL_COMPUTE_B, BLACKWELL_COMPUTE_A], "BLACKWELL_COMPUTE")?,
                pick_class(&[BLACKWELL_DMA_COPY_B, BLACKWELL_DMA_COPY_A], "BLACKWELL_DMA_COPY")?,
            ),
        };

        // 6b. Query SM version & SM count via NV2080_CTRL_CMD_GR_GET_INFO (non-fatal fallback)
        let (sm_version, sm_count) = Self::query_gr_sm_info(fd_ctl, root, h_subdevice, family);
        let sass_version = match family {
            GpuArchFamily::MaxwellSm50 => MAXWELL_SM50_SASS_VERSION,
            GpuArchFamily::MaxwellSm52 => MAXWELL_SM52_SASS_VERSION,
            GpuArchFamily::PascalSm60 => PASCAL_SM60_SASS_VERSION,
            GpuArchFamily::PascalSm61 => PASCAL_SM61_SASS_VERSION,
            GpuArchFamily::VoltaSm70 => 0x70,
            GpuArchFamily::TuringSm75 => TURING_SM75_SASS_VERSION,
            GpuArchFamily::AmpereSm80 => {
                // On live GA100 (A100-PCIe-80GB, 0x20B5, 0xC6C0), OpenRM reports sm_version=0x802
                // -> sass=0x82 (accepted by smoke_write_tid/vec_add; mirrors sm_120 0xA04 -> 0xA4).
                if (0x800..0x900).contains(&sm_version) {
                    sm_version_to_qmd_sass_version(sm_version)
                } else {
                    AMPERE_SM80_SASS_VERSION
                }
            }
            GpuArchFamily::AmpereSm86 => {
                if (0x800..0x900).contains(&sm_version) {
                    sm_version_to_qmd_sass_version(sm_version)
                } else {
                    AMPERE_SM86_SASS_VERSION
                }
            }
            GpuArchFamily::AdaSm89 => {
                if (0x800..0x900).contains(&sm_version) {
                    sm_version_to_qmd_sass_version(sm_version)
                } else {
                    ADA_SM89_SASS_VERSION
                }
            }
            GpuArchFamily::BlackwellSm120 => {
                if sm_version >= 0xA00 {
                    sm_version_to_qmd_sass_version(sm_version)
                } else {
                    BLACKWELL_SM120_SASS_VERSION
                }
            }
        };

        // 7. Allocate USERMODE class and CPU-mmap 64 KiB MMIO doorbell page (Volta+ only;
        //    Maxwell 0xB06F / Pascal 0xC06F ring their hardware doorbell directly via per-channel BAR1 USERD GPPut!)
        let (h_usermode, usermode_mmio) = if family.is_maxwell_or_pascal() {
            (0, ptr::null_mut())
        } else {
            let hu = Self::rm_alloc_raw(fd_ctl, root, h_subdevice, usermode_class, 0, 0)?;
            let mmio = Self::map_to_cpu_raw(fd_ctl, root, h_device, card.minor, hu, 0x10000, 0, false)?;
            (hu, mmio)
        };

        // 7b. Request CUDA P0 max clock boost (identical to libcuda.so / Tinygrad)
        let mut boost = Nv2080CtrlPerfBoostParams {
            flags: (1 << 4) | (1 << 6) | 2, // CUDA_YES | CUDA_PRIORITY_HIGH | BOOST_TO_MAX
            duration: 0xFFFF_FFFF,          // INFINITE (released when RM client closes)
        };
        if let Err(e) = Self::rm_control_raw(fd_ctl, root, h_subdevice, NV2080_CTRL_CMD_PERF_BOOST, &mut boost) {
            eprintln!("[WARN] NV2080_CTRL_CMD_PERF_BOOST failed: {e}");
        }

        // 8. Query GPU binary UUID and set up FERMI_VASPACE_A + UVM
        let mut gid_p = Nv2080CtrlGpuGetGidInfoParams {
            index: 0,
            flags: NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY,
            length: 16,
            data: [0u8; 256],
        };
        Self::rm_control_raw(fd_ctl, root, h_subdevice, NV2080_CTRL_CMD_GPU_GET_GID_INFO, &mut gid_p)?;
        let mut gpu_uuid = [0u8; 16];
        gpu_uuid.copy_from_slice(&gid_p.data[..16]);

        let mut va_p = NvVaspaceAllocationParameters {
            vaBase: 0x1000,
            vaSize: 0x0001_FFFF_FB00_0000,
            flags: NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING
                | NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED,
            ..Default::default()
        };
        let h_vaspace = Self::rm_alloc_typed(fd_ctl, root, h_device, FERMI_VASPACE_A, &mut va_p)?;

        let mut reg_gpu = UvmRegisterGpuParams {
            gpu_uuid,
            rmCtrlFd: -1,
            ..Default::default()
        };
        uvm_ioctl(fd_uvm, UVM_REGISTER_GPU, &mut reg_gpu)?;
        if reg_gpu.rmStatus != 0 {
            return Err(format!("UVM_REGISTER_GPU rmStatus=0x{:x}", reg_gpu.rmStatus));
        }

        let mut reg_va = UvmRegisterGpuVaspaceParams {
            gpuUuid: gpu_uuid,
            rmCtrlFd: fd_ctl,
            hClient: root,
            hVaSpace: h_vaspace,
            rmStatus: 0,
        };
        uvm_ioctl(fd_uvm, UVM_REGISTER_GPU_VASPACE, &mut reg_va)?;
        if reg_va.rmStatus != 0 {
            return Err(format!("UVM_REGISTER_GPU_VASPACE rmStatus=0x{:x}", reg_va.rmStatus));
        }

        // 9. Allocate channel group (TSG) + async context share (R615+ 28B struct on driver >= 600, R580 20B otherwise)
        let h_chan_grp = if r615_abi {
            let mut cg_p = NvChannelGroupAllocationParametersR615 {
                engineType: NV2080_ENGINE_TYPE_GRAPHICS,
                ..Default::default()
            };
            Self::rm_alloc_typed(fd_ctl, root, h_device, KEPLER_CHANNEL_GROUP_A, &mut cg_p)?
        } else {
            let mut cg_p = NvChannelGroupAllocationParameters {
                engineType: NV2080_ENGINE_TYPE_GRAPHICS,
                ..Default::default()
            };
            Self::rm_alloc_typed(fd_ctl, root, h_device, KEPLER_CHANNEL_GROUP_A, &mut cg_p)?
        };

        // Maxwell/Pascal (pre-Volta) have no async VEID subcontexts; RM requires SUBCONTEXT_SYNC (0)
        // so PGRAPH properly binds PASCAL_COMPUTE_B (0xC1C0) on subchannel 1 without Xid 13!
        let cs_flags = if family.is_maxwell_or_pascal() {
            0
        } else {
            NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC
        };
        let mut cs_p = NvCtxshareAllocationParameters {
            hVASpace: h_vaspace,
            flags: cs_flags,
            subctxId: 0,
        };
        let h_ctxshare = Self::rm_alloc_typed(fd_ctl, root, h_chan_grp, FERMI_CONTEXT_SHARE_A, &mut cs_p)?;

        // Temporary placeholder buffers while constructing VoltaDevice
        let dummy = || GpuBuffer { handle: 0, gpu_va: 0, size: 0, cpu_ptr: ptr::null_mut() };
        let dummy_ch = || ChannelState {
            h_chan: 0,
            h_obj: 0,
            token: 0,
            ring_va: 0,
            ring_cpu: ptr::null_mut(),
            userd_cpu: ptr::null_mut(),
            userd_map_len: 0,
            pb_va: 0,
            pb_cpu: ptr::null_mut(),
            pb_cursor_dwords: 0,
            gp_put: 0,
        };

        let (pushbuf_replay_enabled, dependent_qmd_enabled) = resolve_pushbuf_replay_flags();
        let mut this = Self {
            session: Arc::clone(&session),
            fd_ctl,
            fd_dev,
            fd_uvm,
            card,
            arch,
            family,
            driver_major,
            r615_abi,
            sm_version,
            sass_version,
            sm_count,
            usermode_class,
            gpfifo_class,
            compute_class,
            dma_class,
            root,
            h_device,
            h_subdevice,
            h_virtmem,
            h_usermode,
            h_vaspace,
            h_chan_grp,
            h_ctxshare,
            gpu_uuid,
            usermode_mmio,
            gpfifo_buf: dummy(),
            notifier_buf: dummy(),
            local_mem: dummy(),
            sem_buf: dummy(),
            sem_seq: 1,
            batch_slot_cursor: 0,
            compute_ch: dummy_ch(),
            copy_ch: dummy_ch(),
            copy_ch2: None,
            allocations: Vec::new(),
            peer_dup_handles: Vec::new(),
            p2p_objects: Vec::new(),
            pushbuf_replay_enabled,
            dependent_qmd_enabled,
            replay_buf: None,
            replay_cursor: 0,
            replay_templates: Vec::new(),
            replay_hits: 0,
            replay_misses: 0,
            replay_dep_links_exec: 0,
            pascal_prog_region_hi: None,
        };
        drop(_reg_guard);

        // 10. Allocate infrastructure buffers (4 MiB on Volta; 6 MiB on Blackwell for 512B QMDs + 2 KiB cbuf0 slots)
        let gpfifo_bytes = if arch == GpuArchKind::BlackwellSm120 {
            6 * 1024 * 1024
        } else {
            4 * 1024 * 1024
        };
        this.gpfifo_buf = this.alloc_internal(
            gpfifo_bytes,
            false, // VRAM
            false, // cpu_cached (BAR1 WC below)
            true,  // contiguous
            true,  // CPU-mapped WC
            NVOS33_FLAGS_CACHING_TYPE_WRITECOMBINED << 23,
        )?;
        this.notifier_buf = this.alloc_internal(1024 * 1024, true, false, false, false, 0)?;
        this.local_mem = this.alloc_internal(16 * 1024 * 1024, false, false, false, false, 0)?;
        this.sem_buf = this.alloc_internal(4096, true, false, false, true, 0)?;
        this.sem_buf.as_mut_slice().fill(0);

        // 11. Create Compute + Dual Dedicated Async Copy Engine channels (COPY2 TX & COPY3 RX!)
        let comp_cls = this.compute_class;
        let dma_cls = this.dma_class;
        this.compute_ch = this.create_channel(0, comp_cls)?;
        let debug_ce = std::env::var("VOLTA_DEBUG_CE").is_ok();
        let mut ce_chs: Vec<ChannelState> = Vec::with_capacity(2);
        for &eng in &[
            NV2080_ENGINE_TYPE_COPY2,
            NV2080_ENGINE_TYPE_COPY3,
            NV2080_ENGINE_TYPE_COPY4,
            NV2080_ENGINE_TYPE_COPY5,
        ] {
            let off = if ce_chs.is_empty() { 0x10_0000 } else { 0x20_0000 };
            match this.create_async_ce_channel(off, eng) {
                Ok(ch) => {
                    if debug_ce {
                        eprintln!("  [CE] GPU {} opened async CE engine=0x{:x} at off=0x{:x}", this.card.minor, eng, off);
                    }
                    ce_chs.push(ch);
                    if ce_chs.len() == 2 {
                        break;
                    }
                }
                Err(e) => {
                    if debug_ce {
                        eprintln!("  [CE] GPU {} engine=0x{:x} failed: {e}", this.card.minor, eng);
                    }
                }
            }
        }
        if !ce_chs.is_empty() {
            this.copy_ch = ce_chs.remove(0);
            if !ce_chs.is_empty() {
                this.copy_ch2 = Some(ce_chs.remove(0));
            }
        } else {
            // Graceful fallback to GRCE inside GR TSG on GPUs without dedicated async CE
            this.copy_ch = this.create_channel(0x10_0000, dma_cls)?;
        }

        // 12. Schedule GR TSG in hardware
        let mut sched = Nva06fCtrlGpfifoScheduleParams { bEnable: 1, bSkipSubmit: 0, bSkipEnable: 0 };
        Self::rm_control_raw(this.fd_ctl, this.root, this.h_chan_grp, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &mut sched)?;

        // 13. Initialize subchannel 1 (compute class) and subchannel 4 (DMA copy class)
        this.init_engines()?;

        // NvIoctlCardInfo::fb_size reflects the PCIe BAR1 aperture: too small on non-ReBAR GPUs
        // (e.g. 256 MiB on GTX 1070) and rounded up to a power-of-2 on ReBAR GPUs (e.g. 32768 MiB
        // covering 23034 MiB physical VRAM on L4, 131072 MiB covering ~81920 MiB HBM2e on
        // A100-PCIe-80GB). Always prefer RM FB_GET_INFO when non-zero.
        if let Ok((total_bytes, _free_bytes)) = this.query_vram_bytes() {
            this.card.fb_mib = refresh_fb_mib_from_rm(this.card.fb_mib, total_bytes);
        }

        Ok(this)
    }

    fn query_gr_sm_info(fd_ctl: i32, root: u32, h_subdevice: u32, family: GpuArchFamily) -> (u32, u32) {
        let fallback_sm_ver = match family {
            GpuArchFamily::MaxwellSm50 => 0x500,
            GpuArchFamily::MaxwellSm52 => 0x502,
            GpuArchFamily::PascalSm60 => 0x600,
            GpuArchFamily::PascalSm61 => 0x601,
            GpuArchFamily::VoltaSm70 => 0x700,
            GpuArchFamily::TuringSm75 => 0x705,
            GpuArchFamily::AmpereSm80 => 0x800,
            GpuArchFamily::AmpereSm86 => 0x806,
            GpuArchFamily::AdaSm89 => 0x809,
            GpuArchFamily::BlackwellSm120 => 0xA04,
        };
        let fallback_sms = match family {
            GpuArchFamily::MaxwellSm50 => 5,  // GTX 750 Ti (GM107)
            GpuArchFamily::MaxwellSm52 => 24, // Tesla M40 / GTX TITAN X (GM200)
            GpuArchFamily::PascalSm60 => 56,
            GpuArchFamily::PascalSm61 => 15,
            GpuArchFamily::VoltaSm70 => 80,
            GpuArchFamily::TuringSm75 => 40,  // Tesla T4 (TU104)
            GpuArchFamily::AmpereSm80 => 108, // A100 SXM4/PCIe (GA100)
            GpuArchFamily::AmpereSm86 => 82,  // RTX 3090 (GA102)
            GpuArchFamily::AdaSm89 => 128, // AD102 RTX 4090
            GpuArchFamily::BlackwellSm120 => 84,
        };
        let mut infos = [
            Nv2080CtrlGrInfo { index: NV0080_CTRL_GR_INFO_INDEX_SM_VERSION, data: 0 },
            Nv2080CtrlGrInfo { index: NV0080_CTRL_GR_INFO_INDEX_SHADER_PIPE_COUNT, data: 0 },
            Nv2080CtrlGrInfo { index: NV0080_CTRL_GR_INFO_INDEX_SHADER_PIPE_SUB_COUNT, data: 0 },
            Nv2080CtrlGrInfo { index: NV0080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC, data: 0 },
        ];
        let mut p = Nv2080CtrlGrGetInfoParams {
            grInfoListSize: infos.len() as u32,
            _pad: 0,
            grInfoList: infos.as_mut_ptr() as u64,
            grRouteInfo: Nv0080CtrlGrRouteInfo::default(),
        };
        if Self::rm_control_raw(fd_ctl, root, h_subdevice, NV2080_CTRL_CMD_GR_GET_INFO, &mut p).is_err() {
            return (fallback_sm_ver, fallback_sms);
        }
        let sm_ver = if infos[0].data != 0 { infos[0].data } else { fallback_sm_ver };
        let tpcs = infos[2].data;
        let sm_per_tpc = if infos[3].data != 0 {
            infos[3].data
        } else if matches!(family, GpuArchFamily::MaxwellSm50 | GpuArchFamily::MaxwellSm52 | GpuArchFamily::PascalSm61) {
            1
        } else {
            2
        };
        let sms = if tpcs != 0 {
            tpcs.saturating_mul(sm_per_tpc)
        } else if infos[1].data != 0 {
            infos[1].data
        } else {
            fallback_sms
        };
        (sm_ver, sms)
    }

    /// Query live GPU VRAM capacity and free heap bytes directly via RM `NV2080_CTRL_CMD_FB_GET_INFO`
    /// (`0x20801301`, ZERO `libcuda.so` / ZERO `nvidia-smi`).
    /// Returns `(total_bytes, free_bytes)`.
    pub fn query_vram_bytes(&self) -> Result<(u64, u64), String> {
        let mut infos = [
            Nv2080CtrlGrInfo { index: NV2080_CTRL_FB_INFO_INDEX_HEAP_SIZE, data: 0 },
            Nv2080CtrlGrInfo { index: NV2080_CTRL_FB_INFO_INDEX_HEAP_FREE, data: 0 },
            Nv2080CtrlGrInfo { index: NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE, data: 0 },
        ];
        let mut p = Nv2080CtrlFbGetInfoParams {
            fbInfoListSize: infos.len() as u32,
            _pad: 0,
            fbInfoList: infos.as_mut_ptr() as u64,
        };
        Self::rm_control_raw(
            self.fd_ctl,
            self.root,
            self.h_subdevice,
            NV2080_CTRL_CMD_FB_GET_INFO,
            &mut p,
        )?;
        let heap_total = (infos[0].data as u64) * 1024;
        let heap_free = (infos[1].data as u64) * 1024;
        let ram_total = (infos[2].data as u64) * 1024;
        let total = resolve_rm_vram_total_bytes(heap_total, ram_total, self.card.fb_mib);
        Ok((total, heap_free.min(total)))
    }

    fn new_gpu_fd(fd_ctl: i32, minor: u32) -> Result<i32, String> {
        let fd_dev = open_dev(&format!("/dev/nvidia{minor}"))?;
        let mut reg = NvIoctlRegisterFd { ctl_fd: fd_ctl };
        nv_ioctl(fd_dev, NV_ESC_REGISTER_FD, &mut reg)?;
        Ok(fd_dev)
    }

    fn rm_alloc_raw(
        fd_ctl: i32,
        root: u32,
        parent: u32,
        class_id: u32,
        params_ptr: u64,
        params_size: u32,
    ) -> Result<u32, String> {
        let mut p = Nvos21Parameters {
            hRoot: root,
            hObjectParent: parent,
            hObjectNew: 0,
            hClass: class_id,
            pAllocParms: params_ptr,
            paramsSize: params_size,
            status: 0,
        };
        nv_ioctl(fd_ctl, NV_ESC_RM_ALLOC, &mut p)?;
        if p.status != 0 {
            return Err(format!("RM_ALLOC(class=0x{class_id:x}) failed: status=0x{:x}", p.status));
        }
        Ok(p.hObjectNew)
    }

    fn rm_alloc_typed<T>(
        fd_ctl: i32,
        root: u32,
        parent: u32,
        class_id: u32,
        params: &mut T,
    ) -> Result<u32, String> {
        Self::rm_alloc_raw(
            fd_ctl,
            root,
            parent,
            class_id,
            params as *mut T as u64,
            std::mem::size_of::<T>() as u32,
        )
    }

    fn rm_control_raw<T>(fd_ctl: i32, root: u32, obj: u32, cmd: u32, params: &mut T) -> Result<(), String> {
        let mut p = Nvos54Parameters {
            hClient: root,
            hObject: obj,
            cmd,
            flags: 0,
            params: params as *mut T as u64,
            paramsSize: std::mem::size_of::<T>() as u32,
            status: 0,
        };
        nv_ioctl(fd_ctl, NV_ESC_RM_CONTROL, &mut p)?;
        if p.status != 0 {
            return Err(format!("RM_CONTROL(cmd=0x{cmd:x}) failed: status=0x{:x}", p.status));
        }
        Ok(())
    }

    fn query_classlist(fd_ctl: i32, root: u32, h_device: u32) -> Result<Vec<u32>, String> {
        let mut q = Nv0080CtrlGpuGetClasslistParams { numClasses: 0, _pad: 0, classList: 0 };
        Self::rm_control_raw(fd_ctl, root, h_device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &mut q)?;
        let mut list = vec![0u32; q.numClasses as usize];
        q.classList = list.as_mut_ptr() as u64;
        Self::rm_control_raw(fd_ctl, root, h_device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &mut q)?;
        Ok(list)
    }

    fn map_to_cpu_raw(
        fd_ctl: i32,
        root: u32,
        h_device: u32,
        minor: u32,
        h_mem: u32,
        size: usize,
        flags: u32,
        system: bool,
    ) -> Result<*mut u8, String> {
        let map_fd = if system {
            open_dev("/dev/nvidiactl")?
        } else {
            Self::new_gpu_fd(fd_ctl, minor)?
        };
        let mut m = NvIoctlNvos33WithFd {
            params: Nvos33Parameters {
                hClient: root,
                hDevice: h_device,
                hMemory: h_mem,
                _pad0: 0,
                offset: 0,
                length: size as u64,
                pLinearAddress: 0,
                status: 0,
                flags,
            },
            fd: map_fd,
            _pad: 0,
        };
        let ioctl_res = nv_ioctl(fd_ctl, NV_ESC_RM_MAP_MEMORY, &mut m);
        if let Err(e) = ioctl_res {
            unsafe { close(map_fd) };
            return Err(e);
        }
        if m.params.status != 0 {
            unsafe { close(map_fd) };
            return Err(format!("RM_MAP_MEMORY failed: status=0x{:x}", m.params.status));
        }
        let ptr = unsafe { mmap(ptr::null_mut(), size, PROT_READ | PROT_WRITE, MAP_SHARED, map_fd, 0) };
        unsafe { close(map_fd) };
        if ptr == MAP_FAILED {
            return Err(format!("mmap(size={size}) failed: errno={}", last_errno()));
        }
        Ok(ptr)
    }

    fn alloc_va(&mut self, size: usize, align: usize) -> u64 {
        self.session.alloc_va(size, align)
    }

    /// 16-byte binary NVIDIA GPU UUID for UVM peer access (`enable_peer_access`).
    #[inline]
    pub fn gpu_uuid(&self) -> [u8; 16] {
        self.gpu_uuid
    }

    /// RM `NV20_SUBDEVICE_0` handle (used for intra-socket `NODE` `NV50_P2P` allocation).
    #[inline]
    pub fn h_subdevice(&self) -> u32 {
        self.h_subdevice
    }

    /// Export a VRAM allocation handle so a peer `VoltaDevice` can map it via BAR1 (`map_peer_vram`).
    pub fn peer_export(&self, id: usize) -> PeerVramHandle {
        let b = &self.allocations[id];
        PeerVramHandle {
            owner_minor: self.card.minor,
            owner_uuid: self.gpu_uuid,
            handle: b.handle,
            gpu_va: b.gpu_va,
            size: b.size,
        }
    }

    /// Export a NUMA-local pinned `NV1_MEMORY_SYSTEM` allocation so peer GPUs can map the exact
    /// same `< 40-bit` UVA into their GMMU (`map_peer_sysmem`, zero CPU bounce!).
    pub fn peer_export_sysmem(&self, id: usize) -> PeerSysmemHandle {
        let b = &self.allocations[id];
        PeerSysmemHandle {
            owner_minor: self.card.minor,
            owner_uuid: self.gpu_uuid,
            owner_numa: self.card.numa_node(),
            handle: b.handle,
            gpu_va: b.gpu_va,
            size: b.size,
        }
    }

    /// Query R580 RM P2P capabilities (`NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2 = 0x012B`)
    /// between `self` and `peer_gpu_id` (ZERO `libcuda.so`!).
    pub fn query_p2p_caps_v2(&self, peer_gpu_id: u32) -> Result<P2pCapsInfo, String> {
        let mut p = Box::new(Nv0000CtrlSystemGetP2pCapsV2Params::default());
        p.gpuIds[0] = self.card.gpu_id;
        p.gpuIds[1] = peer_gpu_id;
        p.gpuCount = 2;
        Self::rm_control_raw(
            self.fd_ctl,
            self.root,
            self.root,
            NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2,
            &mut *p,
        )?;
        let caps = p.p2pCaps;
        Ok(P2pCapsInfo {
            p2p_caps: caps,
            reads_supported: (caps & NV0000_CTRL_SYSTEM_GET_P2P_CAPS_READS_SUPPORTED) != 0,
            writes_supported: (caps & NV0000_CTRL_SYSTEM_GET_P2P_CAPS_WRITES_SUPPORTED) != 0,
            pci_supported: (caps & NV0000_CTRL_SYSTEM_GET_P2P_CAPS_PCI_SUPPORTED) != 0,
            pci_bar1_supported: (caps & NV0000_CTRL_SYSTEM_GET_P2P_CAPS_PCI_BAR1_SUPPORTED) != 0,
            atomics_supported: (caps & NV0000_CTRL_SYSTEM_GET_P2P_CAPS_ATOMICS_SUPPORTED) != 0,
            nvlink_supported: (caps & NV0000_CTRL_SYSTEM_GET_P2P_CAPS_NVLINK_SUPPORTED) != 0,
            optimal_read_ces: p.p2pOptimalReadCEs,
            optimal_write_ces: p.p2pOptimalWriteCEs,
            bus_peer_id: p.busPeerIds[1],
        })
    }

    /// Allocate an R580 `NV50_P2P (0x503B)` RM mailbox/BAR1 P2P object between `self.h_subdevice`
    /// and `peer_h_subdevice` (ONLY use for intra-socket `NODE` pairs `0<->1`, `2<->3`!).
    pub fn alloc_nv50_p2p(&mut self, peer_h_subdevice: u32) -> Result<u32, String> {
        let mut ap = Nv503bAllocParameters {
            hSubDevice: self.h_subdevice,
            hPeerSubDevice: peer_h_subdevice,
            ..Default::default()
        };
        let h_p2p = Self::rm_alloc_typed(self.fd_ctl, self.root, self.root, NV50_P2P, &mut ap)?;
        self.p2p_objects.push(h_p2p);
        Ok(h_p2p)
    }

    /// Duplicate an RM handle under `new_parent` in the shared client (`NV_ESC_RM_DUP_OBJECT = 0x34`).
    fn rm_dup_object(&self, new_parent: u32, src_handle: u32) -> Result<u32, String> {
        let mut p = Nvos55Parameters {
            hClient: self.root,
            hParent: new_parent,
            hObject: 0,
            hClientSrc: self.root,
            hObjectSrc: src_handle,
            flags: 0,
            status: 0,
        };
        nv_ioctl(self.fd_ctl, NV_ESC_RM_DUP_OBJECT, &mut p)?;
        if p.status != 0 {
            return Err(format!("RM_DUP_OBJECT(src=0x{src_handle:x}) failed: status=0x{:x}", p.status));
        }
        Ok(p.hObject)
    }

    /// Map a peer GPU's NUMA-local pinned `NV1_MEMORY_SYSTEM` allocation (`PeerSysmemHandle`)
    /// directly into `self`'s GMMU page table at the **EXACT SAME `< 40-bit` UVA (`peer.gpu_va`)**!
    /// Enables ALL 4 Volta GPUs + Xeon CPU to execute zero-copy GPU-resident AllReduce & PBDMA
    /// semaphores over coherent pinned host memory WITHOUT BAR1-P2P or host bounce!
    pub fn map_peer_sysmem(&mut self, peer: PeerSysmemHandle) -> Result<u64, String> {
        if peer.owner_uuid == self.gpu_uuid {
            return Ok(peer.gpu_va);
        }
        let try_uvm_map = |h_mem: u32| -> Result<u64, u32> {
            let mut last = 0u32;
            for &map_type in &[UVM_GPU_MAPPING_TYPE_READ_WRITE_ATOMIC, UVM_GPU_MAPPING_TYPE_READ_WRITE] {
                let mut uvm_map = Box::new(UvmMapExternalAllocationParams::default());
                uvm_map.base = peer.gpu_va;
                uvm_map.length = peer.size as u64;
                uvm_map.offset = 0;
                uvm_map.perGpuAttributes[0] = UvmGpuMappingAttributes {
                    gpuUuid: self.gpu_uuid,
                    gpuMappingType: map_type,
                    ..Default::default()
                };
                uvm_map.gpuAttributesCount = 1;
                uvm_map.rmCtrlFd = self.fd_ctl;
                uvm_map.hClient = self.root;
                uvm_map.hMemory = h_mem;
                if uvm_ioctl(self.fd_uvm, UVM_MAP_EXTERNAL_ALLOCATION, &mut *uvm_map).is_ok()
                    && uvm_map.rmStatus == 0
                {
                    return Ok(peer.gpu_va);
                }
                last = uvm_map.rmStatus;
            }
            Err(last)
        };

        // Fast path: direct UVM external map on the shared RM client handle
        if let Ok(va) = try_uvm_map(peer.handle) {
            return Ok(va);
        }
        // Fallback path: duplicate `NV1_MEMORY_SYSTEM` under `self.h_device` + `RM_MAP_MEMORY_DMA` + UVM map!
        let dup_h = self.rm_dup_object(self.h_device, peer.handle)?;
        self.peer_dup_handles.push(dup_h);
        let mut dma = Nvos46Parameters {
            hClient: self.root,
            hDevice: self.h_device,
            hDma: self.h_virtmem,
            hMemory: dup_h,
            offset: 0,
            length: peer.size as u64,
            flags: (NVOS46_FLAGS_PAGE_SIZE_4KB << 8)
                | (NVOS46_FLAGS_CACHE_SNOOP_ENABLE << 4)
                | (NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE << 15),
            flags2: 0,
            kindOverride: 0,
            _pad0: 0,
            dmaOffset: peer.gpu_va,
            status: 0,
            _pad1: 0,
        };
        let _ = nv_ioctl(self.fd_ctl, NV_ESC_RM_MAP_MEMORY_DMA, &mut dma);
        try_uvm_map(dup_h).map_err(|st| {
            format!(
                "map_peer_sysmem(gpu{}->gpu{}, va=0x{:x}, size={}) failed: rmStatus=0x{:x}",
                peer.owner_minor, self.card.minor, peer.gpu_va, peer.size, st
            )
        })
    }

    /// Enable bidirectional PCIe BAR1 P2P access between `self` and `peer_uuid` on the shared UVM VA space
    /// (`UVM_ENABLE_PEER_ACCESS = 29`, ZERO `libcuda.so`). Idempotent across repeated calls.
    pub fn enable_peer_access(&self, peer_uuid: [u8; 16]) -> Result<(), String> {
        if peer_uuid == self.gpu_uuid {
            return Ok(());
        }
        let pair = if self.gpu_uuid < peer_uuid {
            (self.gpu_uuid, peer_uuid)
        } else {
            (peer_uuid, self.gpu_uuid)
        };
        let mut peers = self.session.reg_lock.lock().unwrap_or_else(|e| e.into_inner());
        if peers.contains(&pair) {
            return Ok(());
        }
        let mut params = UvmEnablePeerAccessParams {
            gpuUuidA: pair.0,
            gpuUuidB: pair.1,
            rmStatus: 0,
        };
        uvm_ioctl(self.fd_uvm, UVM_ENABLE_PEER_ACCESS, &mut params)?;
        if params.rmStatus != 0 {
            return Err(format!("UVM_ENABLE_PEER_ACCESS rmStatus=0x{:x}", params.rmStatus));
        }
        peers.push(pair);
        Ok(())
    }

    /// Map a peer GPU's VRAM allocation (`PeerVramHandle`) directly into `self`'s GMMU page table
    /// at the exact same Unified Virtual Address (`peer.gpu_va`) via `UVM_MAP_EXTERNAL_ALLOCATION (33)`!
    /// Enables both `VOLTA_DMA_COPY_A (0xC3B5)` P2P copies and `STG.E.128.SYS` BAR1 posted writes.
    pub fn map_peer_vram(&self, peer: PeerVramHandle) -> Result<u64, String> {
        if peer.owner_uuid == self.gpu_uuid {
            return Ok(peer.gpu_va);
        }
        // Try ReadWriteAtomic (1) first; fallback to non-atomic ReadWrite (2) on PCIe links without P2P atomics.
        let mut last_status = 0u32;
        for &map_type in &[UVM_GPU_MAPPING_TYPE_READ_WRITE_ATOMIC, UVM_GPU_MAPPING_TYPE_READ_WRITE] {
            let mut uvm_map = Box::new(UvmMapExternalAllocationParams::default());
            uvm_map.base = peer.gpu_va;
            uvm_map.length = peer.size as u64;
            uvm_map.offset = 0;
            uvm_map.perGpuAttributes[0] = UvmGpuMappingAttributes {
                gpuUuid: self.gpu_uuid,
                gpuMappingType: map_type,
                ..Default::default()
            };
            uvm_map.gpuAttributesCount = 1;
            uvm_map.rmCtrlFd = self.fd_ctl;
            uvm_map.hClient = self.root;
            uvm_map.hMemory = peer.handle;
            uvm_ioctl(self.fd_uvm, UVM_MAP_EXTERNAL_ALLOCATION, &mut *uvm_map)?;
            if uvm_map.rmStatus == 0 {
                return Ok(peer.gpu_va);
            }
            last_status = uvm_map.rmStatus;
        }
        Err(format!(
            "UVM_MAP_EXTERNAL_ALLOCATION peer(gpu{}->gpu{}) rmStatus=0x{:x}",
            peer.owner_minor, self.card.minor, last_status
        ))
    }

    fn alloc_internal(
        &mut self,
        req_size: usize,
        is_sysmem: bool,
        cpu_cached: bool,
        contiguous: bool,
        cpu_access: bool,
        map_flags: u32,
    ) -> Result<GpuBuffer, String> {
        let page_size: usize = if is_sysmem {
            4096
        } else if req_size >= 2 * 1024 * 1024 {
            2 * 1024 * 1024
        } else {
            4096
        };
        let size = (req_size + page_size - 1) & !(page_size - 1);
        // Align every external UVM range to 2 MiB (UVM_VA_BLOCK_SIZE) so separate RM/UVM
        // allocations never share a 2 MiB PDE/VA-block and cannot collide under R580 UVM!
        let va_base = self.alloc_va(size, 2 * 1024 * 1024);

        let coherency = if is_sysmem && cpu_cached {
            NVOS32_ATTR_COHERENCY_CACHED
        } else {
            NVOS32_ATTR_COHERENCY_UNCACHED
        };
        let attr = ((if contiguous {
            NVOS32_ATTR_PHYSICALITY_CONTIGUOUS
        } else {
            NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS
        }) << 27)
            | ((if page_size > 4096 { NVOS32_ATTR_PAGE_SIZE_HUGE } else { 0 }) << 23)
            | ((if is_sysmem { NVOS32_ATTR_LOCATION_PCI } else { 0 }) << 25)
            | (coherency << 29);

        let attr2 = ((if is_sysmem {
            NVOS32_ATTR2_GPU_CACHEABLE_NO
        } else {
            NVOS32_ATTR2_GPU_CACHEABLE_YES
        }) << 2)
            | ((if page_size > 4096 { NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB } else { 0 }) << 20)
            | NVOS32_ATTR2_ZBC_PREFER_NO_ZBC;

        let flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED
            | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED
            | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE
            | NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT
            | if !is_sysmem { NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM } else { 0 };

        let mut ap = NvMemoryAllocationParams {
            owner: self.root,
            type_: if is_sysmem && !cpu_cached { NVOS32_TYPE_NOTIFIER } else { NVOS32_TYPE_IMAGE },
            flags,
            attr,
            attr2,
            format: 6,
            size: size as u64,
            alignment: page_size as u64,
            offset: 0,
            limit: (size as u64) - 1,
            ..Default::default()
        };
        let class_id = if is_sysmem { NV1_MEMORY_SYSTEM } else { NV1_MEMORY_USER };
        let handle = Self::rm_alloc_typed(self.fd_ctl, self.root, self.h_device, class_id, &mut ap)?;

        let cpu_ptr = if cpu_access {
            Self::map_to_cpu_raw(
                self.fd_ctl,
                self.root,
                self.h_device,
                self.card.minor,
                handle,
                size,
                map_flags,
                is_sysmem,
            )?
        } else {
            ptr::null_mut()
        };

        // Map into GPU VASpace via UVM + RM_MAP_MEMORY_DMA
        let mut ext = UvmCreateExternalRangeParams { base: va_base, length: size as u64, rmStatus: 0, _pad: 0 };
        uvm_ioctl(self.fd_uvm, UVM_CREATE_EXTERNAL_RANGE, &mut ext)?;
        if ext.rmStatus != 0 {
            return Err(format!("UVM_CREATE_EXTERNAL_RANGE rmStatus=0x{:x}", ext.rmStatus));
        }

        let dma_page_flag = if page_size > 4096 { 0u32 } else { NVOS46_FLAGS_PAGE_SIZE_4KB };
        let mut dma = Nvos46Parameters {
            hClient: self.root,
            hDevice: self.h_device,
            hDma: self.h_virtmem,
            hMemory: handle,
            offset: 0,
            length: size as u64,
            flags: (dma_page_flag << 8)
                | (NVOS46_FLAGS_CACHE_SNOOP_ENABLE << 4)
                | (NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE << 15),
            flags2: 0,
            kindOverride: 0,
            _pad0: 0,
            dmaOffset: va_base,
            status: 0,
            _pad1: 0,
        };
        nv_ioctl(self.fd_ctl, NV_ESC_RM_MAP_MEMORY_DMA, &mut dma)?;
        if dma.status != 0 {
            return Err(format!("RM_MAP_MEMORY_DMA failed: status=0x{:x}", dma.status));
        }

        let mut uvm_map = Box::new(UvmMapExternalAllocationParams::default());
        uvm_map.base = va_base;
        uvm_map.length = size as u64;
        uvm_map.offset = 0;
        uvm_map.perGpuAttributes[0] = UvmGpuMappingAttributes {
            gpuUuid: self.gpu_uuid,
            gpuMappingType: 1, // UvmGpuMappingTypeReadWriteAtomic
            ..Default::default()
        };
        uvm_map.gpuAttributesCount = 1;
        uvm_map.rmCtrlFd = self.fd_ctl;
        uvm_map.hClient = self.root;
        uvm_map.hMemory = handle;
        uvm_ioctl(self.fd_uvm, UVM_MAP_EXTERNAL_ALLOCATION, &mut *uvm_map)?;
        if uvm_map.rmStatus != 0 {
            return Err(format!("UVM_MAP_EXTERNAL_ALLOCATION rmStatus=0x{:x}", uvm_map.rmStatus));
        }

        Ok(GpuBuffer { handle, gpu_va: va_base, size, cpu_ptr })
    }

    pub fn alloc_vram(&mut self, size: usize) -> Result<usize, String> {
        let buf = self.alloc_internal(size, false, false, false, false, 0)?;
        let id = self.allocations.len();
        self.allocations.push(buf);
        Ok(id)
    }

    pub fn alloc_sysmem(&mut self, size: usize) -> Result<usize, String> {
        let buf = self.alloc_internal(size, true, true, false, true, 0)?;
        let id = self.allocations.len();
        self.allocations.push(buf);
        Ok(id)
    }

    pub fn buf(&self, id: usize) -> &GpuBuffer {
        &self.allocations[id]
    }
    pub fn buf_mut(&mut self, id: usize) -> &mut GpuBuffer {
        &mut self.allocations[id]
    }

    /// PR #39 structural VA safety check: returns `true` iff `[va, va + len)` lies strictly inside
    /// an allocated GPU buffer on this device (prevents `Xid 31 FAULT_PDE` before kernel launch!).
    pub fn va_bounds_ok(&self, va: u64, len: usize) -> bool {
        if len == 0 {
            return va != 0;
        }
        let Some(end) = va.checked_add(len as u64) else {
            return false;
        };
        for b in self.allocations.iter() {
            if b.size > 0 && va >= b.gpu_va && end <= b.gpu_va.saturating_add(b.size as u64) {
                return true;
            }
        }
        for b in [&self.gpfifo_buf, &self.sem_buf, &self.local_mem] {
            if b.size > 0 && va >= b.gpu_va && end <= b.gpu_va.saturating_add(b.size as u64) {
                return true;
            }
        }
        false
    }

    /// Diagnostic description of which GPU allocation contains `[va, va + len)` (or `OOB(...)`).
    pub fn describe_va(&self, va: u64, len: usize) -> String {
        let end = va.saturating_add(len as u64);
        for (i, b) in self.allocations.iter().enumerate() {
            let b_end = b.gpu_va.saturating_add(b.size as u64);
            if b.size > 0 && va >= b.gpu_va && end <= b_end {
                return format!(
                    "OK(alloc#{i}[0x{:x}..0x{:x}]+0x{:x},rem={})",
                    b.gpu_va,
                    b_end,
                    va - b.gpu_va,
                    b_end - end
                );
            }
        }
        for (name, b) in [
            ("gpfifo", &self.gpfifo_buf),
            ("sem", &self.sem_buf),
            ("lmem", &self.local_mem),
        ] {
            let b_end = b.gpu_va.saturating_add(b.size as u64);
            if b.size > 0 && va >= b.gpu_va && end <= b_end {
                return format!(
                    "OK({name}[0x{:x}..0x{:x}]+0x{:x},rem={})",
                    b.gpu_va,
                    b_end,
                    va - b.gpu_va,
                    b_end - end
                );
            }
        }
        // Find nearest preceding allocation for root-cause clarity
        let mut best: Option<(usize, u64, u64, u64)> = None;
        for (i, b) in self.allocations.iter().enumerate() {
            let b_end = b.gpu_va.saturating_add(b.size as u64);
            if b.size > 0 && va >= b.gpu_va {
                let dist = va.saturating_sub(b_end);
                if best.map(|x| dist < x.3).unwrap_or(true) {
                    best = Some((i, b.gpu_va, b_end, dist));
                }
            }
        }
        match best {
            Some((i, s, e, d)) => format!(
                "OOB(va=0x{va:x},len={len},after_alloc#{i}[0x{s:x}..0x{e:x}]+0x{d:x})"
            ),
            None => format!("OOB(va=0x{va:x},len={len},no_prior_alloc)"),
        }
    }

    /// True if two independent hardware Async Copy Engine TSGs (`COPY2` + `COPY3`) are active.
    pub fn has_dual_ce(&self) -> bool {
        self.copy_ch2.is_some()
    }

    fn alloc_gpfifo_channel(
        &self,
        parent: u32,
        offset: usize,
        userd_off: usize,
        h_ctxshare: u32,
        h_vaspace: u32,
        engine_type: u32,
    ) -> Result<u32, String> {
        let is_pascal = self.is_maxwell_or_pascal();
        if self.r615_abi {
            let mut cp = NvChannelAllocParamsR615 {
                hObjectError: self.notifier_buf.handle,
                hObjectBuffer: self.gpfifo_buf.handle,
                gpFifoOffset: self.gpfifo_buf.gpu_va + (offset as u64),
                gpFifoEntries: GPFIFO_ENTRIES,
                hContextShare: h_ctxshare,
                hVASpace: h_vaspace,
                engineType: engine_type,
                ..Default::default()
            };
            if !is_pascal {
                cp.hUserdMemory[0] = self.gpfifo_buf.handle;
                cp.userdOffset[0] = userd_off as u64;
            }
            Self::rm_alloc_typed(self.fd_ctl, self.root, parent, self.gpfifo_class, &mut cp)
        } else {
            let mut cp = NvChannelAllocParams {
                hObjectError: self.notifier_buf.handle,
                hObjectBuffer: self.gpfifo_buf.handle,
                gpFifoOffset: self.gpfifo_buf.gpu_va + (offset as u64),
                gpFifoEntries: GPFIFO_ENTRIES,
                hContextShare: h_ctxshare,
                hVASpace: h_vaspace,
                engineType: engine_type,
                ..Default::default()
            };
            if !is_pascal {
                cp.hUserdMemory[0] = self.gpfifo_buf.handle;
                cp.userdOffset[0] = userd_off as u64;
            }
            Self::rm_alloc_typed(self.fd_ctl, self.root, parent, self.gpfifo_class, &mut cp)
        }
    }

    /// Map per-channel USERD control block (on Maxwell `0xB06F` / Pascal `0xC06F`, RM allocates BAR1 USERD inside `h_chan`
    /// and writing `GPPut` at `+0x8C` directly rings the hardware doorbell; on Volta+, USERD lives in `gpfifo_buf`).
    fn map_channel_userd(&self, h_chan: u32, fallback_off: usize) -> Result<(*mut u8, usize), String> {
        if self.is_maxwell_or_pascal() {
            // Query exact BAR1 sub-page offset returned by RM (`m.params.pLinearAddress`),
            // and map a full 4 KiB page so packed 0x200-byte USERD slots never collide on channel 0!
            let map_fd = Self::new_gpu_fd(self.fd_ctl, self.card.minor)?;
            let mut m = NvIoctlNvos33WithFd {
                params: Nvos33Parameters {
                    hClient: self.root,
                    hDevice: self.h_device,
                    hMemory: h_chan,
                    _pad0: 0,
                    offset: 0,
                    length: 0x200,
                    pLinearAddress: 0,
                    status: 0,
                    flags: 0,
                },
                fd: map_fd,
                _pad: 0,
            };
            let ioctl_res = nv_ioctl(self.fd_ctl, NV_ESC_RM_MAP_MEMORY, &mut m);
            if let Err(e) = ioctl_res {
                unsafe { close(map_fd) };
                return Err(e);
            }
            if m.params.status != 0 {
                unsafe { close(map_fd) };
                return Err(format!("RM_MAP_MEMORY(userd) failed: status=0x{:x}", m.params.status));
            }
            let ptr = unsafe { mmap(ptr::null_mut(), 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, map_fd, 0) };
            unsafe { close(map_fd) };
            if ptr == MAP_FAILED {
                return Err(format!("mmap(userd 0x1000) failed: errno={}", last_errno()));
            }
            let sub_off = (m.params.pLinearAddress & 0xFFF) as usize;
            if sub_off + 0x200 <= 0x1000 {
                return Ok((unsafe { ptr.add(sub_off) }, 0x1000));
            }
            return Ok((ptr, 0x1000));
        } else {
            Ok((unsafe { self.gpfifo_buf.cpu_ptr.add(fallback_off) }, 0))
        }
    }

    fn query_channel_work_submit_token(&self, h_chan: u32) -> Result<u32, String> {
        if self.is_maxwell_or_pascal() {
            return Ok(0);
        }
        let mut tok = Nvc36fCtrlGpfifoGetWorkSubmitTokenParams { workSubmitToken: u32::MAX };
        Self::rm_control_raw(
            self.fd_ctl,
            self.root,
            h_chan,
            NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
            &mut tok,
        )?;
        Ok(tok.workSubmitToken)
    }

    /// Create an independent hardware Async Copy Engine channel (`NV2080_ENGINE_TYPE_COPY2..COPY5`).
    /// Per NVIDIA RM `kernel_channel.c`, allocating the GPFIFO channel directly under `h_device`
    /// with `hVASpace` + `engineType` automatically creates an isolated internal CE TSG!
    fn create_async_ce_channel(&mut self, offset: usize, engine_type: u32) -> Result<ChannelState, String> {
        let ring_bytes = (GPFIFO_ENTRIES as usize) * 8;
        let userd_off = offset + ring_bytes;
        let pb_off = offset + 0x10000;

        let h_chan = self.alloc_gpfifo_channel(
            self.h_device,
            offset,
            userd_off,
            0,
            self.h_vaspace,
            engine_type,
        )?;
        let mut ce_p = Nvb0b5AllocationParameters { version: 1, engineType: engine_type };
        let h_obj = Self::rm_alloc_typed(self.fd_ctl, self.root, h_chan, self.dma_class, &mut ce_p)?;
        let token = self.query_channel_work_submit_token(h_chan)?;
        let (userd_cpu, userd_map_len) = self.map_channel_userd(h_chan, userd_off)?;

        let ch_va = self.alloc_va(0x400_0000, 0x400_0000);
        let mut reg_ch = UvmRegisterChannelParams {
            gpuUuid: self.gpu_uuid,
            rmCtrlFd: self.fd_ctl,
            hClient: self.root,
            hChannel: h_chan,
            _pad0: 0,
            base: ch_va,
            length: 0x400_0000,
            rmStatus: 0,
            _pad1: 0,
        };
        uvm_ioctl(self.fd_uvm, UVM_REGISTER_CHANNEL, &mut reg_ch)?;
        if reg_ch.rmStatus != 0 {
            return Err(format!("UVM_REGISTER_CHANNEL (CE) rmStatus=0x{:x}", reg_ch.rmStatus));
        }

        let mut sched = Nva06fCtrlGpfifoScheduleParams { bEnable: 1, bSkipSubmit: 0, bSkipEnable: 0 };
        Self::rm_control_raw(self.fd_ctl, self.root, h_chan, NVA06F_CTRL_CMD_GPFIFO_SCHEDULE, &mut sched)?;

        Ok(ChannelState {
            h_chan,
            h_obj,
            token,
            ring_va: self.gpfifo_buf.gpu_va + (offset as u64),
            ring_cpu: unsafe { self.gpfifo_buf.cpu_ptr.add(offset) as *mut u64 },
            userd_cpu,
            userd_map_len,
            pb_va: self.gpfifo_buf.gpu_va + (pb_off as u64),
            pb_cpu: unsafe { self.gpfifo_buf.cpu_ptr.add(pb_off) as *mut u32 },
            pb_cursor_dwords: 0,
            gp_put: 0,
        })
    }

    fn create_channel(&mut self, offset: usize, engine_class: u32) -> Result<ChannelState, String> {
        let ring_bytes = (GPFIFO_ENTRIES as usize) * 8;
        let userd_off = offset + ring_bytes;
        let pb_off = offset + 0x10000;

        let h_chan = self.alloc_gpfifo_channel(
            self.h_chan_grp,
            offset,
            userd_off,
            self.h_ctxshare,
            0,
            0,
        )?;
        let h_obj = Self::rm_alloc_raw(self.fd_ctl, self.root, h_chan, engine_class, 0, 0)?;
        let token = self.query_channel_work_submit_token(h_chan)?;
        let (userd_cpu, userd_map_len) = self.map_channel_userd(h_chan, userd_off)?;

        let ch_va = self.alloc_va(0x400_0000, 0x400_0000);
        let mut reg_ch = UvmRegisterChannelParams {
            gpuUuid: self.gpu_uuid,
            rmCtrlFd: self.fd_ctl,
            hClient: self.root,
            hChannel: h_chan,
            _pad0: 0,
            base: ch_va,
            length: 0x400_0000,
            rmStatus: 0,
            _pad1: 0,
        };
        uvm_ioctl(self.fd_uvm, UVM_REGISTER_CHANNEL, &mut reg_ch)?;
        if reg_ch.rmStatus != 0 {
            return Err(format!("UVM_REGISTER_CHANNEL rmStatus=0x{:x}", reg_ch.rmStatus));
        }

        Ok(ChannelState {
            h_chan,
            h_obj,
            token,
            ring_va: self.gpfifo_buf.gpu_va + (offset as u64),
            ring_cpu: unsafe { self.gpfifo_buf.cpu_ptr.add(offset) as *mut u64 },
            userd_cpu,
            userd_map_len,
            pb_va: self.gpfifo_buf.gpu_va + (pb_off as u64),
            pb_cpu: unsafe { self.gpfifo_buf.cpu_ptr.add(pb_off) as *mut u32 },
            pb_cursor_dwords: 0,
            gp_put: 0,
        })
    }

    fn next_sem_val(&mut self) -> u32 {
        self.sem_seq = self.sem_seq.wrapping_add(1).max(1);
        self.sem_seq
    }

    fn submit_pushbuffer(
        usermode_mmio: *mut u8,
        ch: &mut ChannelState,
        pb: &[u32],
    ) {
        let max_dwords = PB_RING_BYTES / 4;
        assert!(pb.len() < max_dwords);
        if ch.pb_cursor_dwords + pb.len() > max_dwords {
            ch.pb_cursor_dwords = 0;
        }
        let start = ch.pb_cursor_dwords;
        unsafe {
            ptr::copy_nonoverlapping(pb.as_ptr(), ch.pb_cpu.add(start), pb.len());
        }
        ch.pb_cursor_dwords += (pb.len() + 3) & !3;

        let pb_va = ch.pb_va + (start * 4) as u64;
        Self::submit_pushbuffer_va(usermode_mmio, ch, pb_va, pb.len());
    }

    /// Submit a pre-baked WC pushbuffer directly by its `< 40-bit` GPU VA (ZERO pushbuffer memcpy!).
    fn submit_pushbuffer_va(usermode_mmio: *mut u8, ch: &mut ChannelState, pb_va: u64, pb_dwords: usize) {
        assert!(pb_va < (1u64 << 40), "pushbuffer VA must fit in 40 bits");
        assert!(pb_va & 3 == 0, "pushbuffer VA must be 4-byte aligned");
        // NVC36F_GP_ENTRY: [39:2]=VA, [41]=LEVEL_SUBROUTINE, [62:42]=LENGTH_DWORDS
        let entry: u64 = (pb_va & 0x00FF_FFFF_FFFC) | (1u64 << 41) | ((pb_dwords as u64) << 42);
        let slot = (ch.gp_put % GPFIFO_ENTRIES) as usize;
        let next_put = (ch.gp_put + 1) % GPFIFO_ENTRIES;

        wc_store_fence();
        unsafe {
            ptr::write_volatile(ch.ring_cpu.add(slot), entry);
        }
        fence(Ordering::SeqCst);
        unsafe {
            let gp_put_ptr = ch.userd_cpu.add(NVC36F_USERD_GP_PUT) as *mut u32;
            ptr::write_volatile(gp_put_ptr, next_put);
        }
        fence(Ordering::SeqCst);
        if !usermode_mmio.is_null() {
            unsafe {
                let doorbell = usermode_mmio.add(NVC361_NOTIFY_CHANNEL_PENDING) as *mut u32;
                ptr::write_volatile(doorbell, ch.token);
            }
        }
        ch.gp_put = next_put;
    }

    fn wait_sem(&self, sem_byte_off: usize, target: u32, ch_for_diag: &ChannelState) -> Result<u64, String> {
        let ptr_u32 = unsafe { self.sem_buf.cpu_ptr.add(sem_byte_off) as *const u32 };
        let ptr_ts = unsafe { self.sem_buf.cpu_ptr.add(sem_byte_off + 8) as *const u64 };
        let t0 = Instant::now();
        loop {
            let v = unsafe { ptr::read_volatile(ptr_u32) };
            // Monotonic wrapping compare: handles interleaved sync/async DMA ops on the same channel!
            if v.wrapping_sub(target) < 0x8000_0000 {
                fence(Ordering::Acquire);
                return Ok(unsafe { ptr::read_volatile(ptr_ts) });
            }
            if t0.elapsed() > Duration::from_secs(5) {
                let gp_get = unsafe { ptr::read_volatile(ch_for_diag.userd_cpu.add(NVC36F_USERD_GP_GET) as *const u32) };
                return Err(format!(
                    "GPU semaphore timeout (off=0x{sem_byte_off:x}, expected={target}, got={v}, gp_put={}, gp_get={gp_get})",
                    ch_for_diag.gp_put
                ));
            }
            std::hint::spin_loop();
        }
    }

    fn init_engines(&mut self) -> Result<(), String> {
        let is_maxwell = self.is_maxwell();
        let is_legacy_rm = self.is_maxwell_or_pascal();
        // Compute engine (subchannel 1 = MAXWELL_COMPUTE_A/B / PASCAL_COMPUTE_A/B / VOLTA_COMPUTE_A / BLACKWELL_COMPUTE_B)
        let seq = self.next_sem_val();
        let lmem_va = self.local_mem.gpu_va;
        // 128 KiB per TPC fits up to 128 TPCs inside the 16 MiB local_mem backing buffer (256 KiB on Volta 40 TPCs)
        let lmem_per_tpc: u64 = if self.is_blackwell() || self.is_ada() || is_legacy_rm {
            0x20000
        } else {
            0x40000
        };
        let mut pb = Vec::with_capacity(64);
        push_mthd(&mut pb, 1, NVC3C0_SET_OBJECT, &[self.compute_class]);
        if self.is_ampere_sm80() {
            // Live GA100 (0xC6C0) libcuda.so emits NVC6C0_SET_SPA_VERSION (0x0310) = 0x0802.
            push_mthd(&mut pb, 1, NVC6C0_SET_SPA_VERSION, &[0x0802]);
        }
        if is_maxwell {
            // clb0c0.h / clb1c0.h expose 32-bit window methods only (0x0214 / 0x077C);
            // Mesa Nouveau nve4_compute.c programs 0xFE00_0000 and 0xFF00_0000.
            push_mthd(&mut pb, 1, NVB0C0_SET_SHADER_SHARED_MEMORY_WINDOW, &[MAXWELL_SHARED_MEM_WINDOW_32]);
            push_mthd(&mut pb, 1, NVB0C0_SET_SHADER_LOCAL_MEMORY_WINDOW, &[MAXWELL_LOCAL_MEM_WINDOW_32]);
        } else {
            push_mthd(
                &mut pb,
                1,
                NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_A,
                &[(SHARED_MEM_WINDOW >> 32) as u32, SHARED_MEM_WINDOW as u32],
            );
            push_mthd(
                &mut pb,
                1,
                NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
                &[(LOCAL_MEM_WINDOW >> 32) as u32, LOCAL_MEM_WINDOW as u32],
            );
        }
        push_mthd(
            &mut pb,
            1,
            NVC3C0_SET_SHADER_LOCAL_MEMORY_A,
            &[(lmem_va >> 32) as u32, lmem_va as u32],
        );
        push_mthd(
            &mut pb,
            1,
            NVC3C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
            &[(lmem_per_tpc >> 32) as u32, lmem_per_tpc as u32, 0xFF],
        );
        if is_legacy_rm {
            let hi = (self.gpfifo_buf.gpu_va >> 32) as u32;
            push_mthd(&mut pb, 1, NVC0C0_SET_PROGRAM_REGION_A, &[hi, 0]);
            self.pascal_prog_region_hi = Some(hi);
            // Set THROTTLED local memory limits to satisfy SKEDCHECK25_THROTTLED_IS_RESTRICTED on Pascal!
            push_mthd(
                &mut pb,
                1,
                0x02F0, // NVC1C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_A/B/C
                &[(lmem_per_tpc >> 32) as u32, lmem_per_tpc as u32, 0xFF],
            );
        }
        // clb0c0.h (MAXWELL_COMPUTE_A = 0xB0C0, sm_50) does NOT define INVALIDATE_SKED_CACHES (0x0298);
        // it was added in MAXWELL_COMPUTE_B (0xB1C0, sm_52, clb1c0.h).
        if self.compute_class != MAXWELL_COMPUTE_A {
            push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SKED_CACHES, &[0]);
        }
        push_host_sem_release_arch(is_legacy_rm, &mut pb, self.sem_buf.gpu_va, seq, true, true);
        Self::submit_pushbuffer(self.usermode_mmio, &mut self.compute_ch, &pb);
        self.wait_sem(0, seq, &self.compute_ch)?;

        // DMA Copy engine 1 (subchannel 4 = MAXWELL/PASCAL/VOLTA/BLACKWELL DMA_COPY)
        let seq2 = self.next_sem_val();
        let mut pb2 = Vec::with_capacity(32);
        push_mthd(&mut pb2, 4, NVC3B5_SET_OBJECT, &[self.dma_class]);
        push_host_sem_release_arch(is_legacy_rm, &mut pb2, self.sem_buf.gpu_va + 32, seq2, true, true);
        Self::submit_pushbuffer(self.usermode_mmio, &mut self.copy_ch, &pb2);
        self.wait_sem(32, seq2, &self.copy_ch)?;

        // Optional DMA Copy engine 2 (`COPY3` for simultaneous full-duplex H2D || D2H!)
        if self.copy_ch2.is_some() {
            let seq3 = self.next_sem_val();
            let mut pb3 = Vec::with_capacity(32);
            push_mthd(&mut pb3, 4, NVC3B5_SET_OBJECT, &[self.dma_class]);
            push_host_sem_release_arch(is_legacy_rm, &mut pb3, self.sem_buf.gpu_va + 96, seq3, true, true);
            if let Some(ref mut ch2) = self.copy_ch2 {
                Self::submit_pushbuffer(self.usermode_mmio, ch2, &pb3);
            }
            if let Some(ref ch2) = self.copy_ch2 {
                self.wait_sem(96, seq3, ch2)?;
            }
        }
        Ok(())
    }

    /// Synchronous hardware DMA copy via `VOLTA_DMA_COPY_A (0xC3B5)`.
    pub fn dma_copy(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> Result<(), String> {
        let seq = self.next_sem_val();
        let mut pb = Vec::with_capacity(32);
        let mut off = 0usize;
        while off < bytes {
            let chunk = (bytes - off).min(1 << 30);
            let s = src_va + off as u64;
            let d = dst_va + off as u64;
            push_mthd(
                &mut pb,
                4,
                NVC3B5_OFFSET_IN_UPPER,
                &[(s >> 32) as u32, s as u32, (d >> 32) as u32, d as u32],
            );
            push_mthd(&mut pb, 4, NVC3B5_LINE_LENGTH_IN, &[chunk as u32]);
            // DATA_TRANSFER_TYPE_NON_PIPELINED (2) | SRC_PITCH (1<<7) | DST_PITCH (1<<8)
            let flags = 2u32 | (1u32 << 7) | (1u32 << 8);
            push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[flags]);
            off += chunk;
        }
        // Release 1-word semaphore on copy engine with flush
        let sem_va = self.sem_buf.gpu_va + 64;
        push_mthd(
            &mut pb,
            4,
            NVC3B5_SET_SEMAPHORE_A,
            &[(sem_va >> 32) as u32, sem_va as u32, seq],
        );
        // FLUSH_ENABLE (1<<2) | RELEASE_ONE_WORD_SEMAPHORE (1<<3)
        push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[(1u32 << 2) | (1u32 << 3)]);

        Self::submit_pushbuffer(self.usermode_mmio, &mut self.copy_ch, &pb);
        self.wait_sem(64, seq, &self.copy_ch)
            .map_err(|e| format!("{e} [dma_copy dst=0x{dst_va:x} src=0x{src_va:x} bytes={bytes} pb_len={}]", pb.len()))?;
        Ok(())
    }

    /// Asynchronous hardware DMA copy via `VOLTA_DMA_COPY_A (0xC3B5)` — overlaps PCIe H2D/D2H
    /// transfers with `VOLTA_COMPUTE_A` kernel execution! Returns completion token for `dma_wait`.
    pub fn dma_copy_async(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> u32 {
        let seq = self.next_sem_val();
        let mut pb = Vec::with_capacity(32);
        let mut off = 0usize;
        while off < bytes {
            let chunk = (bytes - off).min(1 << 30);
            let s = src_va + off as u64;
            let d = dst_va + off as u64;
            push_mthd(
                &mut pb,
                4,
                NVC3B5_OFFSET_IN_UPPER,
                &[(s >> 32) as u32, s as u32, (d >> 32) as u32, d as u32],
            );
            push_mthd(&mut pb, 4, NVC3B5_LINE_LENGTH_IN, &[chunk as u32]);
            let flags = 2u32 | (1u32 << 7) | (1u32 << 8);
            push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[flags]);
            off += chunk;
        }
        let sem_va = self.sem_buf.gpu_va + 64;
        push_mthd(
            &mut pb,
            4,
            NVC3B5_SET_SEMAPHORE_A,
            &[(sem_va >> 32) as u32, sem_va as u32, seq],
        );
        push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[(1u32 << 2) | (1u32 << 3)]);
        Self::submit_pushbuffer(self.usermode_mmio, &mut self.copy_ch, &pb);
        seq
    }

    /// Submit multiple hardware DMA copies in ONE pushbuffer, ONE MMIO doorbell, and ONE async semaphore token!
    pub fn dma_copy_batch_async(&mut self, transfers: &[(u64, u64, usize)]) -> u32 {
        let seq = self.next_sem_val();
        let mut pb = Vec::with_capacity(16 + transfers.len() * 12);
        let flags = 2u32 | (1u32 << 7) | (1u32 << 8);
        for &(dst_va, src_va, bytes) in transfers {
            let mut off = 0usize;
            while off < bytes {
                let chunk = (bytes - off).min(1 << 30);
                let s = src_va + off as u64;
                let d = dst_va + off as u64;
                push_mthd(
                    &mut pb,
                    4,
                    NVC3B5_OFFSET_IN_UPPER,
                    &[(s >> 32) as u32, s as u32, (d >> 32) as u32, d as u32],
                );
                push_mthd(&mut pb, 4, NVC3B5_LINE_LENGTH_IN, &[chunk as u32]);
                push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[flags]);
                off += chunk;
            }
        }
        let sem_va = self.sem_buf.gpu_va + 64;
        push_mthd(
            &mut pb,
            4,
            NVC3B5_SET_SEMAPHORE_A,
            &[(sem_va >> 32) as u32, sem_va as u32, seq],
        );
        push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[(1u32 << 2) | (1u32 << 3)]);
        Self::submit_pushbuffer(self.usermode_mmio, &mut self.copy_ch, &pb);
        seq
    }

    /// Asynchronous DMA copy on the 2nd dedicated hardware Copy Engine (`COPY3`), enabling true
    /// `23 GB/s` full-duplex simultaneous H2D || D2H overlap with `dma_copy_async` (`COPY2`)!
    /// Transparently falls back to `copy_ch` if dual CE is unavailable.
    pub fn dma_copy_async_ch2(&mut self, dst_va: u64, src_va: u64, bytes: usize) -> u32 {
        if self.copy_ch2.is_none() {
            return self.dma_copy_async(dst_va, src_va, bytes);
        }
        let seq = self.next_sem_val();
        let mut pb = Vec::with_capacity(32);
        let mut off = 0usize;
        while off < bytes {
            let chunk = (bytes - off).min(1 << 30);
            let s = src_va + off as u64;
            let d = dst_va + off as u64;
            push_mthd(
                &mut pb,
                4,
                NVC3B5_OFFSET_IN_UPPER,
                &[(s >> 32) as u32, s as u32, (d >> 32) as u32, d as u32],
            );
            push_mthd(&mut pb, 4, NVC3B5_LINE_LENGTH_IN, &[chunk as u32]);
            let flags = 2u32 | (1u32 << 7) | (1u32 << 8);
            push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[flags]);
            off += chunk;
        }
        let sem_va = self.sem_buf.gpu_va + 96;
        push_mthd(
            &mut pb,
            4,
            NVC3B5_SET_SEMAPHORE_A,
            &[(sem_va >> 32) as u32, sem_va as u32, seq],
        );
        push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[(1u32 << 2) | (1u32 << 3)]);
        if let Some(ref mut ch2) = self.copy_ch2 {
            Self::submit_pushbuffer(self.usermode_mmio, ch2, &pb);
        }
        seq
    }

    /// Wait for an in-flight `dma_copy_async_ch2` transfer token to complete.
    pub fn dma2_wait(&self, seq: u32) -> Result<(), String> {
        if let Some(ref ch2) = self.copy_ch2 {
            let _ = self.wait_sem(96, seq, ch2)?;
            Ok(())
        } else {
            self.dma_wait(seq)
        }
    }

    /// Submit multiple hardware DMA copies in ONE pushbuffer, ONE MMIO doorbell, and ONE semaphore wait!
    pub fn dma_copy_batch_sync(&mut self, transfers: &[(u64, u64, usize)]) -> Result<(), String> {
        if transfers.is_empty() {
            return Ok(());
        }
        let seq = self.next_sem_val();
        let mut pb = Vec::with_capacity(16 + transfers.len() * 12);
        for &(dst_va, src_va, bytes) in transfers {
            let mut off = 0usize;
            while off < bytes {
                let chunk = (bytes - off).min(1 << 30);
                let s = src_va + off as u64;
                let d = dst_va + off as u64;
                push_mthd(
                    &mut pb,
                    4,
                    NVC3B5_OFFSET_IN_UPPER,
                    &[(s >> 32) as u32, s as u32, (d >> 32) as u32, d as u32],
                );
                push_mthd(&mut pb, 4, NVC3B5_LINE_LENGTH_IN, &[chunk as u32]);
                let flags = 2u32 | (1u32 << 7) | (1u32 << 8);
                push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[flags]);
                off += chunk;
            }
        }
        let sem_va = self.sem_buf.gpu_va + 64;
        push_mthd(
            &mut pb,
            4,
            NVC3B5_SET_SEMAPHORE_A,
            &[(sem_va >> 32) as u32, sem_va as u32, seq],
        );
        push_mthd(&mut pb, 4, NVC3B5_LAUNCH_DMA, &[(1u32 << 2) | (1u32 << 3)]);
        Self::submit_pushbuffer(self.usermode_mmio, &mut self.copy_ch, &pb);
        self.wait_sem(64, seq, &self.copy_ch)?;
        Ok(())
    }

    /// Wait for an in-flight `dma_copy_async` token to complete.
    pub fn dma_wait(&self, seq: u32) -> Result<(), String> {
        self.wait_sem(64, seq, &self.copy_ch)?;
        Ok(())
    }

    /// Non-blocking 5 ns hardware poll: returns `true` iff `dma_copy_async` token `seq` has completed!
    /// Enables 100% zero-stall background `COPY2` expert promotion during interactive decode!
    #[inline]
    pub fn dma_is_done(&self, seq: u32) -> bool {
        let ptr_u32 = unsafe { self.sem_buf.cpu_ptr.add(64) as *const u32 };
        let v = unsafe { ptr::read_volatile(ptr_u32) };
        if v.wrapping_sub(seq) < 0x8000_0000 {
            fence(Ordering::Acquire);
            true
        } else {
            false
        }
    }

    /// Asynchronous variant of `launch_batch_fast` — rings the MMIO doorbell and returns immediately so
    /// the host CPU (e.g., AVX-512 NUMA cold-expert MoE!) can execute CONCURRENTLY with the Volta GPU!
    /// - Default (`VOLTA_PUSHBUF_REPLAY=0`): 1,024-slot rotating `gpfifo_buf` keeping all 80 SMs' L1C hot.
    /// - Opt-in (`VOLTA_PUSHBUF_REPLAY=1`): persistent double-buffered immutable-QMD VRAM `ReplayTemplate` + `DEPENDENT_QMD`.
    pub fn launch_batch_fast_async(&mut self, ops: &[BatchOp<'_>]) -> u32 {
        if self.pushbuf_replay_enabled && !ops.is_empty() && ops.len() <= REPLAY_MAX_OPS_PER_TPL {
            let steps: Vec<BatchStep<'_>> = ops.iter().map(|&op| BatchStep::Op(op)).collect();
            if let Some(seq) = self.try_launch_steps_replay_async(&steps, self.dependent_qmd_enabled) {
                return seq;
            }
        }
        self.launch_batch_fast_async_noreplay(ops)
    }

    /// Architecture-aware QMD/cbuf0 stride & arena offsets inside `gpfifo_buf`.
    #[inline]
    fn qmd_stride(&self) -> usize {
        if self.is_blackwell() { 512 } else { 256 }
    }

    #[inline]
    fn batch_qmd_base(&self) -> usize {
        if self.is_blackwell() { BW_BATCH_QMD_OFFSET } else { BATCH_QMD_OFFSET }
    }

    #[inline]
    fn batch_cbuf_base(&self) -> usize {
        if self.is_blackwell() { BW_BATCH_CBUF_OFFSET } else { BATCH_CBUF_OFFSET }
    }

    #[inline]
    fn batch_cbuf_stride(&self) -> usize {
        if self.is_blackwell() { BW_BATCH_CBUF_STRIDE } else { 512 }
    }

    #[inline]
    fn cbuf_param_offset(&self) -> usize {
        if self.is_blackwell() {
            0x380
        } else if self.is_maxwell_or_pascal() {
            0x140
        } else {
            0x160
        }
    }

    /// Write architecture-specific Constant Buffer 0 header + kernel parameters into WC VRAM.
    /// Returns the 256-byte-aligned constant buffer size to program into the QMD.
    fn write_cbuf0_slot(
        &self,
        dst_ptr: *mut u8,
        slot_cap: usize,
        grid: (u32, u16, u16),
        block: (u16, u16, u16),
        params: &[u8],
    ) -> u32 {
        let param_off = self.cbuf_param_offset();
        let cbuf_size = (param_off + params.len() + 0xFF) & !0xFF;
        assert!(
            cbuf_size <= slot_cap,
            "cbuf0 size {cbuf_size} exceeds slot capacity {slot_cap} (params len={})",
            params.len()
        );
        let mut buf = [0u8; BW_BATCH_CBUF_STRIDE];
        debug_assert!(cbuf_size <= buf.len());
        if self.is_blackwell() {
            // Blackwell sm_120 cbuf0 driver header:
            //   0x2F0..0x2F8: SHARED_MEM_WINDOW
            //   0x2F8..0x300: LOCAL_MEM_WINDOW
            //   0x360..0x378: block_x/y/z, grid_x/y/z
            //   0x37C..0x380: stack pointer 0x00FF_FDC0
            //   0x380+      : kernel parameters
            buf[0x2F0..0x2F8].copy_from_slice(&SHARED_MEM_WINDOW.to_le_bytes());
            buf[0x2F8..0x300].copy_from_slice(&LOCAL_MEM_WINDOW.to_le_bytes());
            buf[0x360..0x364].copy_from_slice(&(block.0 as u32).to_le_bytes());
            buf[0x364..0x368].copy_from_slice(&(block.1 as u32).to_le_bytes());
            buf[0x368..0x36C].copy_from_slice(&(block.2 as u32).to_le_bytes());
            buf[0x36C..0x370].copy_from_slice(&grid.0.to_le_bytes());
            buf[0x370..0x374].copy_from_slice(&(grid.1 as u32).to_le_bytes());
            buf[0x374..0x378].copy_from_slice(&(grid.2 as u32).to_le_bytes());
            buf[0x37C..0x380].copy_from_slice(&0x00FF_FDC0u32.to_le_bytes());
        } else if self.is_maxwell_or_pascal() {
            // Maxwell/Pascal sm_50/sm_52/sm_60/sm_61 cbuf0 driver header:
            //   0x08..0x14: blockDim.{x,y,z}
            //   0x14..0x20: gridDim.{x,y,z}
            //   0x20..0x28: stack pointer 0x00FF_FDC0
            //   0x140+    : kernel parameters (EIATTR_PARAM_CBANK = 0x140!)
            buf[0x08..0x0C].copy_from_slice(&(block.0 as u32).to_le_bytes());
            buf[0x0C..0x10].copy_from_slice(&(block.1 as u32).to_le_bytes());
            buf[0x10..0x14].copy_from_slice(&(block.2 as u32).to_le_bytes());
            buf[0x14..0x18].copy_from_slice(&grid.0.to_le_bytes());
            buf[0x18..0x1C].copy_from_slice(&(grid.1 as u32).to_le_bytes());
            buf[0x1C..0x20].copy_from_slice(&(grid.2 as u32).to_le_bytes());
            buf[0x20..0x28].copy_from_slice(&0x0000_0000_00FF_FDC0u64.to_le_bytes());
        } else {
            // Volta sm_70 cbuf0 driver header (0x00..0x30), kernel params at 0x160+
            buf[0x00..0x04].copy_from_slice(&(block.0 as u32).to_le_bytes());
            buf[0x04..0x08].copy_from_slice(&(block.1 as u32).to_le_bytes());
            buf[0x08..0x0C].copy_from_slice(&(block.2 as u32).to_le_bytes());
            buf[0x0C..0x10].copy_from_slice(&grid.0.to_le_bytes());
            buf[0x10..0x14].copy_from_slice(&(grid.1 as u32).to_le_bytes());
            buf[0x14..0x18].copy_from_slice(&(grid.2 as u32).to_le_bytes());
            buf[0x18..0x20].copy_from_slice(&SHARED_MEM_WINDOW.to_le_bytes());
            buf[0x20..0x28].copy_from_slice(&LOCAL_MEM_WINDOW.to_le_bytes());
            buf[0x28..0x30].copy_from_slice(&0x0000_0000_00FF_FDC0u64.to_le_bytes());
        }
        buf[param_off..param_off + params.len()].copy_from_slice(params);
        unsafe {
            ptr::copy_nonoverlapping(buf.as_ptr(), dst_ptr, cbuf_size);
        }
        cbuf_size as u32
    }

    /// Write architecture-specific QMD (`QmdV02_01` on Pascal, `QmdV02_02` on Volta, or `QmdV05_00` on Blackwell) into WC VRAM.
    #[allow(clippy::too_many_arguments)]
    fn write_qmd_slot(
        &self,
        dst_ptr: *mut u8,
        prog_va: u64,
        const2_va: Option<(u64, u32)>,
        regs: u32,
        barriers: u32,
        smem_bytes: u32,
        slm_bytes: u32,
        grid: (u32, u16, u16),
        block: (u16, u16, u16),
        cbuf0_va: u64,
        cbuf0_size: u32,
        clear_cache_inv: bool,
        inv_data_only: bool,
        dep_qmd_va: Option<u64>,
    ) {
        let threads = (block.0 as u32) * (block.1 as u32) * (block.2 as u32);
        if self.is_blackwell() {
            let mut qmd = QmdV05_00::new(self.sass_version);
            qmd.set_grid(grid.0, grid.1, grid.2);
            qmd.set_block(block.0, block.1, block.2);
            qmd.set_program_addr(prog_va, 4096);
            qmd.set_resources(regs, barriers, smem_bytes, slm_bytes, threads);
            qmd.set_cbuf(0, cbuf0_va, cbuf0_size);
            if let Some((c2_va, c2_sz)) = const2_va {
                qmd.set_cbuf(2, c2_va, c2_sz);
            }
            if clear_cache_inv {
                qmd.clear_cache_invalidates();
            }
            if inv_data_only {
                qmd.set_invalidate_shader_data_cache(true);
            }
            if let Some(next_va) = dep_qmd_va {
                qmd.set_dependent_qmd(next_va);
            }
            unsafe {
                ptr::copy_nonoverlapping(qmd.as_bytes().as_ptr(), dst_ptr, 384);
            }
        } else if self.is_maxwell() {
            let mut qmd = QmdV01_07::new(self.sass_version);
            qmd.set_grid(grid.0, grid.1, grid.2);
            qmd.set_block(block.0, block.1, block.2);
            qmd.set_program_offset((prog_va & 0xFFFF_FFFF) as u32);
            qmd.set_resources(regs, barriers, smem_bytes, slm_bytes);
            qmd.set_cbuf(0, cbuf0_va, cbuf0_size);
            if let Some((c2_va, c2_sz)) = const2_va {
                qmd.set_cbuf(2, c2_va, c2_sz);
            }
            if clear_cache_inv {
                qmd.clear_cache_invalidates();
            }
            if inv_data_only {
                qmd.set_invalidate_shader_data_cache(true);
            }
            if let Some(next_va) = dep_qmd_va {
                qmd.set_dependent_qmd(next_va);
            }
            unsafe {
                ptr::copy_nonoverlapping(qmd.as_bytes().as_ptr(), dst_ptr, 256);
            }
        } else if self.is_pascal() {
            let mut qmd = QmdV02_01::new(self.sass_version);
            qmd.set_grid(grid.0, grid.1, grid.2);
            qmd.set_block(block.0, block.1, block.2);
            qmd.set_program_offset((prog_va & 0xFFFF_FFFF) as u32);
            qmd.set_resources(regs, barriers, smem_bytes, slm_bytes);
            qmd.set_cbuf(0, cbuf0_va, cbuf0_size);
            if let Some((c2_va, c2_sz)) = const2_va {
                qmd.set_cbuf(2, c2_va, c2_sz);
            }
            if clear_cache_inv {
                qmd.clear_cache_invalidates();
            }
            if inv_data_only {
                qmd.set_invalidate_shader_data_cache(true);
            }
            if let Some(next_va) = dep_qmd_va {
                qmd.set_dependent_qmd(next_va);
            }
            unsafe {
                ptr::copy_nonoverlapping(qmd.as_bytes().as_ptr(), dst_ptr, 256);
            }
        } else if self.is_turing() {
            let mut qmd = QmdV02_03::new();
            qmd.set_grid(grid.0, grid.1, grid.2);
            qmd.set_block(block.0, block.1, block.2);
            qmd.set_program_addr(prog_va, 4096);
            qmd.set_resources(regs, barriers, smem_bytes, slm_bytes, threads);
            qmd.set_cbuf(0, cbuf0_va, cbuf0_size);
            if let Some((c2_va, c2_sz)) = const2_va {
                qmd.set_cbuf(2, c2_va, c2_sz);
            }
            if clear_cache_inv {
                qmd.clear_cache_invalidates();
            }
            if inv_data_only {
                qmd.set_invalidate_shader_data_cache(true);
            }
            if let Some(next_va) = dep_qmd_va {
                qmd.set_dependent_qmd(next_va);
            }
            unsafe {
                ptr::copy_nonoverlapping(qmd.as_bytes().as_ptr(), dst_ptr, 256);
            }
        } else if self.is_ampere_sm80() {
            // GA100 (0xC6C0, sm_80) uses QMDV02_04 (BARRIER_COUNT at w29[31:27], SASS at w31[31:24]).
            let mut qmd = QmdV02_04::new(self.sass_version);
            qmd.set_grid(grid.0, grid.1, grid.2);
            qmd.set_block(block.0, block.1, block.2);
            qmd.set_program_addr(prog_va, 4096);
            qmd.set_resources(regs, barriers, smem_bytes, slm_bytes, threads);
            qmd.set_cbuf(0, cbuf0_va, cbuf0_size);
            if let Some((c2_va, c2_sz)) = const2_va {
                qmd.set_cbuf(2, c2_va, c2_sz);
            }
            if clear_cache_inv {
                qmd.clear_cache_invalidates();
            }
            if inv_data_only {
                qmd.set_invalidate_shader_data_cache(true);
            }
            if let Some(next_va) = dep_qmd_va {
                qmd.set_dependent_qmd(next_va);
            }
            unsafe {
                ptr::copy_nonoverlapping(qmd.as_bytes().as_ptr(), dst_ptr, 256);
            }
        } else if self.is_ampere() {
            let mut qmd = QmdV03_00::new(self.sass_version);
            qmd.set_grid(grid.0, grid.1, grid.2);
            qmd.set_block(block.0, block.1, block.2);
            qmd.set_program_addr(prog_va, 4096);
            qmd.set_resources(regs, barriers, smem_bytes, slm_bytes, threads, false);
            qmd.set_cbuf(0, cbuf0_va, cbuf0_size);
            if let Some((c2_va, c2_sz)) = const2_va {
                qmd.set_cbuf(2, c2_va, c2_sz);
            }
            if clear_cache_inv {
                qmd.clear_cache_invalidates();
            }
            if inv_data_only {
                qmd.set_invalidate_shader_data_cache(true);
            }
            if let Some(next_va) = dep_qmd_va {
                qmd.set_dependent_qmd(next_va);
            }
            unsafe {
                ptr::copy_nonoverlapping(qmd.as_bytes().as_ptr(), dst_ptr, 256);
            }
        } else if self.is_ada() {
            let mut qmd = QmdV03_00Ada::new(self.sass_version);
            qmd.set_grid(grid.0, grid.1, grid.2);
            qmd.set_block(block.0, block.1, block.2);
            qmd.set_program_addr(prog_va, 4096);
            qmd.set_resources(regs, barriers, smem_bytes, slm_bytes, threads);
            qmd.set_cbuf(0, cbuf0_va, cbuf0_size);
            if let Some((c2_va, c2_sz)) = const2_va {
                qmd.set_cbuf(2, c2_va, c2_sz);
            }
            if clear_cache_inv {
                qmd.clear_cache_invalidates();
            }
            if inv_data_only {
                qmd.set_invalidate_shader_data_cache(true);
            }
            if let Some(next_va) = dep_qmd_va {
                qmd.set_dependent_qmd(next_va);
            }
            unsafe {
                ptr::copy_nonoverlapping(qmd.as_bytes().as_ptr(), dst_ptr, 256);
            }
        } else {
            let mut qmd = QmdV02_02::new();
            qmd.set_grid(grid.0, grid.1, grid.2);
            qmd.set_block(block.0, block.1, block.2);
            qmd.set_program_addr(prog_va);
            qmd.set_resources(regs, barriers, smem_bytes, slm_bytes, threads);
            qmd.set_cbuf(0, cbuf0_va, cbuf0_size);
            if let Some((c2_va, c2_sz)) = const2_va {
                qmd.set_cbuf(2, c2_va, c2_sz);
            }
            if clear_cache_inv {
                qmd.clear_cache_invalidates();
            }
            if inv_data_only {
                qmd.set_invalidate_shader_data_cache(true);
            }
            if let Some(next_va) = dep_qmd_va {
                qmd.set_dependent_qmd(next_va);
            }
            unsafe {
                ptr::copy_nonoverlapping(qmd.as_bytes().as_ptr(), dst_ptr, 256);
            }
        }
    }

    /// On Pascal (`0xC0C0`/`0xC1C0`), `QMDV02_01::PROGRAM_OFFSET` is a 32-bit offset added to
    /// `NVC0C0_SET_PROGRAM_REGION_A/B`. Update the 4 GiB base whenever `prog_va >> 32` changes.
    #[inline]
    fn emit_pascal_program_region(pb: &mut Vec<u32>, cur_hi: &mut Option<u32>, prog_va: u64) {
        let hi = (prog_va >> 32) as u32;
        if *cur_hi != Some(hi) {
            push_mthd(pb, 1, NVC0C0_SET_PROGRAM_REGION_A, &[hi, 0]);
            *cur_hi = Some(hi);
        }
    }

    /// Emit `SEND_PCAS_A` + architecture-appropriate `SEND_SIGNALING_PCAS[2]_B`.
    #[inline]
    fn emit_pcas(&self, pb: &mut Vec<u32>, qmd_va: u64, _invalidate: bool) {
        assert!(qmd_va < (1u64 << 40), "QMD VA must fit in 40 bits (SEND_PCAS_A is 32-bit >>8)");
        push_mthd(pb, 1, NVC3C0_SEND_PCAS_A, &[(qmd_va >> 8) as u32]);
        if self.is_blackwell() || self.is_ampere() || self.is_ada() {
            push_mthd(
                pb,
                1,
                NVC6C0_SEND_SIGNALING_PCAS2_B,
                &[NVC6C0_SEND_SIGNALING_PCAS2_B_PREFETCH_SCHEDULE],
            );
        } else {
            push_mthd(pb, 1, NVC3C0_SEND_SIGNALING_PCAS_B, &[0x3]);
        }
    }

    /// Emit host-channel `SYS_MEMBAR`:
    /// - Maxwell/Pascal (`0xB06F`/`0xC06F`, `clb06f.h`/`clc06f.h`): `MEM_OP_C (0x30) = 0`, `MEM_OP_D (0x34) = 5 << 27` (`MEM_OP_A/B` replaced on GP100+).
    /// - Volta (`0xC36F`): `MEM_OP_A (0x28) = [0, 0, 0, 5 << 27]`.
    /// - Blackwell (`0xCA6F`): `OPERATION_MEMBAR=5` removed; `QmdV05_00::CWD_MEMBAR_TYPE=L1_SYSMEMBAR` handles visibility.
    #[inline]
    fn emit_sys_membar(&self, pb: &mut Vec<u32>) {
        if self.is_maxwell_or_pascal() {
            push_mthd(pb, 0, NVB06F_MEM_OP_C, &[0, 5u32 << 27]);
        } else if !self.is_blackwell() {
            push_mthd(pb, 0, NVC36F_MEM_OP_A, &[0, 0, 0, 5u32 << 27]);
        }
    }

    /// Direct rotating ring-buffer `launch_batch_fast_async` (every QMD dispatched via `SEND_SIGNALING_PCAS[2]_B`).
    pub fn launch_batch_fast_async_noreplay(&mut self, ops: &[BatchOp<'_>]) -> u32 {
        let n_ops = ops.len();
        assert!(n_ops > 0 && n_ops <= BATCH_MAX_OPS, "batch len must be 1..=1024");
        let wrapped = self.batch_slot_cursor + n_ops > BATCH_MAX_OPS;
        if wrapped {
            self.batch_slot_cursor = 0;
        }
        let base_slot = self.batch_slot_cursor;
        self.batch_slot_cursor += n_ops;

        let qmd_stride = self.qmd_stride();
        let qmd_base = self.batch_qmd_base();
        let cbuf_base = self.batch_cbuf_base();
        let cbuf_stride = self.batch_cbuf_stride();

        for (i, op) in ops.iter().enumerate() {
            let slot = base_slot + i;
            let cbuf_off = cbuf_base + slot * cbuf_stride;
            let cbuf_va = self.gpfifo_buf.gpu_va + cbuf_off as u64;
            let cbuf_size = self.write_cbuf0_slot(
                unsafe { self.gpfifo_buf.cpu_ptr.add(cbuf_off) },
                cbuf_stride,
                op.grid,
                op.block,
                op.params,
            );
            let qmd_off = qmd_base + slot * qmd_stride;
            self.write_qmd_slot(
                unsafe { self.gpfifo_buf.cpu_ptr.add(qmd_off) },
                op.prog_va,
                op.const2_va,
                op.regs,
                op.barriers,
                op.smem_bytes,
                op.slm_bytes,
                op.grid,
                op.block,
                cbuf_va,
                cbuf_size,
                true,
                false,
                None,
            );
        }

        let seq_end = self.next_sem_val();
        let sem_end_off = 160usize;
        let is_pascal = self.is_maxwell_or_pascal();
        let mut cur_hi = self.pascal_prog_region_hi;
        let mut pb = Vec::with_capacity(32 + ops.len() * 10);
        let inv_mask = if wrapped || self.is_blackwell() {
            (1u32 << 4) | (1u32 << 12)
        } else {
            1u32 << 4
        };
        push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[inv_mask]);
        for (i, op) in ops.iter().enumerate() {
            if i > 0 && op.wait_before {
                push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
                push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[1u32 << 4]);
            }
            if is_pascal {
                Self::emit_pascal_program_region(&mut pb, &mut cur_hi, op.prog_va);
            }
            let qmd_va = self.gpfifo_buf.gpu_va + (qmd_base + (base_slot + i) * qmd_stride) as u64;
            self.emit_pcas(&mut pb, qmd_va, true);
        }
        self.pascal_prog_region_hi = cur_hi;
        push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
        self.emit_sys_membar(&mut pb);
        let sem_va = self.sem_buf.gpu_va + sem_end_off as u64;
        push_host_sem_release_arch(is_pascal, &mut pb, sem_va, seq_end, false, false);
        Self::submit_pushbuffer(self.usermode_mmio, &mut self.compute_ch, &pb);
        seq_end
    }

    /// Wait for an in-flight `launch_batch_fast_async` token to complete.
    pub fn compute_wait(&self, seq: u32) -> Result<(), String> {
        let _ = self.wait_sem(160usize, seq, &self.compute_ch)?;
        Ok(())
    }

    /// Submit a mixed GPU compute + hardware P2P semaphore (`SysMembar` / `SemRelease` / `SemAcquireGeq`)
    /// command stream in ONE pushbuffer and ONE MMIO doorbell (`0%` CPU sync between stages!).
    /// - Default (`VOLTA_PUSHBUF_REPLAY=0`): 1,024-slot rotating `gpfifo_buf` keeping all 80 SMs' L1C hot.
    /// - Opt-in (`VOLTA_PUSHBUF_REPLAY=1`): persistent double-buffered immutable-QMD VRAM `ReplayTemplate` + `DEPENDENT_QMD`.
    pub fn launch_steps_fast_async(&mut self, steps: &[BatchStep<'_>]) -> u32 {
        if self.pushbuf_replay_enabled && !steps.is_empty() && steps.len() <= REPLAY_MAX_STEPS_PER_TPL {
            if let Some(seq) = self.try_launch_steps_replay_async(steps, self.dependent_qmd_enabled) {
                return seq;
            }
        }
        self.launch_steps_fast_async_noreplay(steps)
    }

    /// Direct rotating ring-buffer `launch_steps_fast_async` (every QMD dispatched via `SEND_SIGNALING_PCAS[2]_B`).
    pub fn launch_steps_fast_async_noreplay(&mut self, steps: &[BatchStep<'_>]) -> u32 {
        assert!(!steps.is_empty(), "BatchStep stream cannot be empty");
        let n_ops = steps.iter().filter(|s| matches!(s, BatchStep::Op(_))).count();
        assert!(n_ops <= BATCH_MAX_OPS, "BatchStep op count > 1024");
        let wrapped = self.batch_slot_cursor + n_ops > BATCH_MAX_OPS;
        if wrapped {
            self.batch_slot_cursor = 0;
        }
        let base_slot = self.batch_slot_cursor;
        self.batch_slot_cursor += n_ops;

        let qmd_stride = self.qmd_stride();
        let qmd_base = self.batch_qmd_base();
        let cbuf_base = self.batch_cbuf_base();
        let cbuf_stride = self.batch_cbuf_stride();

        let is_pascal = self.is_maxwell_or_pascal();
        let mut cur_hi = self.pascal_prog_region_hi;
        let mut pb = Vec::with_capacity(48 + steps.len() * 12);
        let inv_mask = if wrapped || self.is_blackwell() {
            (1u32 << 4) | (1u32 << 12)
        } else {
            1u32 << 4
        };
        push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[inv_mask]);
        let mut op_idx = 0usize;
        for step in steps {
            match step {
                BatchStep::Op(op) => {
                    let slot = base_slot + op_idx;
                    let cbuf_off = cbuf_base + slot * cbuf_stride;
                    let cbuf_va = self.gpfifo_buf.gpu_va + cbuf_off as u64;
                    let cbuf_size = self.write_cbuf0_slot(
                        unsafe { self.gpfifo_buf.cpu_ptr.add(cbuf_off) },
                        cbuf_stride,
                        op.grid,
                        op.block,
                        op.params,
                    );
                    let qmd_off = qmd_base + slot * qmd_stride;
                    self.write_qmd_slot(
                        unsafe { self.gpfifo_buf.cpu_ptr.add(qmd_off) },
                        op.prog_va,
                        op.const2_va,
                        op.regs,
                        op.barriers,
                        op.smem_bytes,
                        op.slm_bytes,
                        op.grid,
                        op.block,
                        cbuf_va,
                        cbuf_size,
                        true,
                        false,
                        None,
                    );
                    if op_idx > 0 && op.wait_before {
                        push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
                        push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[1u32 << 4]);
                    }
                    if is_pascal {
                        Self::emit_pascal_program_region(&mut pb, &mut cur_hi, op.prog_va);
                    }
                    let qmd_va = self.gpfifo_buf.gpu_va + qmd_off as u64;
                    self.emit_pcas(&mut pb, qmd_va, true);
                    op_idx += 1;
                }
                BatchStep::SysMembar => {
                    push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
                    self.emit_sys_membar(&mut pb);
                }
                BatchStep::SemRelease { va, val } => {
                    push_host_sem_release_arch(is_pascal, &mut pb, *va, *val, false, false);
                }
                BatchStep::SemAcquireGeq { va, val } => {
                    push_host_sem_acquire_geq_arch(is_pascal, &mut pb, *va, *val);
                }
                BatchStep::InvalidateL1 => {
                    push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[1u32 << 4]);
                }
            }
        }
        self.pascal_prog_region_hi = cur_hi;
        let seq_end = self.next_sem_val();
        let sem_end_off = 160usize;
        push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
        self.emit_sys_membar(&mut pb);
        let sem_va = self.sem_buf.gpu_va + sem_end_off as u64;
        push_host_sem_release_arch(is_pascal, &mut pb, sem_va, seq_end, false, false);
        Self::submit_pushbuffer(self.usermode_mmio, &mut self.compute_ch, &pb);
        seq_end
    }

    /// Synchronous wrapper for `launch_steps_fast_async`.
    pub fn launch_steps_fast(&mut self, steps: &[BatchStep<'_>]) -> Result<(), String> {
        let seq = self.launch_steps_fast_async(steps);
        self.compute_wait(seq)
    }

    /// PR #36 Pillar 3: Return `(replay_hits, replay_misses, cached_templates, dependent_qmd_links_executed)`.
    pub fn replay_stats(&self) -> (u64, u64, usize, u64) {
        (
            self.replay_hits,
            self.replay_misses,
            self.replay_templates.len(),
            self.replay_dep_links_exec,
        )
    }

    /// PR #36 Pillar 3: Enable/disable persistent double-buffered pushbuffer replay and `DEPENDENT_QMD` chaining
    /// dynamically (used for live A/B verification in `[36E-2]`).
    pub fn set_replay_mode(&mut self, replay_enabled: bool, dependent_qmd_enabled: bool) {
        self.pushbuf_replay_enabled = replay_enabled;
        self.dependent_qmd_enabled = dependent_qmd_enabled;
    }

    fn ensure_replay_arena(&mut self) -> bool {
        if self.replay_buf.is_some() {
            return true;
        }
        let rb = match self.alloc_internal(
            REPLAY_ARENA_BYTES,
            false, // VRAM (immutable HBM2 QMDs + BAR1 WC cbuf0 patching!)
            false,
            true,  // contiguous
            true,  // WC CPU map
            NVOS33_FLAGS_CACHING_TYPE_WRITECOMBINED << 23,
        ) {
            Ok(b) => b,
            Err(_) => return false,
        };
        self.replay_buf = Some(rb);
        self.replay_cursor = 0;
        true
    }

    fn wait_replay_sem(&self, target: u32) {
        let ptr_u32 = unsafe { self.sem_buf.cpu_ptr.add(160) as *const u32 };
        let t0 = Instant::now();
        loop {
            let v = unsafe { ptr::read_volatile(ptr_u32) };
            if v.wrapping_sub(target) < 0x8000_0000 {
                fence(Ordering::Acquire);
                return;
            }
            if t0.elapsed() > Duration::from_secs(5) {
                return;
            }
            std::hint::spin_loop();
        }
    }

    fn compute_steps_signature(steps: &[BatchStep<'_>]) -> (u64, Vec<ReplaySigStep>, usize) {
        let mut sig = Vec::with_capacity(steps.len());
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        let mut n_ops = 0usize;
        for step in steps {
            match step {
                BatchStep::Op(op) => {
                    n_ops += 1;
                    mix(&mut h, 1);
                    mix(&mut h, op.prog_va);
                    mix(&mut h, op.grid.0 as u64 | ((op.grid.1 as u64) << 32) | ((op.grid.2 as u64) << 48));
                    mix(&mut h, op.block.0 as u64 | ((op.block.1 as u64) << 16) | ((op.block.2 as u64) << 32));
                    mix(&mut h, (op.params.len() as u64) | ((op.wait_before as u64) << 16) | ((op.regs as u64) << 24));
                    sig.push(ReplaySigStep::Op {
                        prog_va: op.prog_va,
                        const2_va: op.const2_va,
                        regs: op.regs,
                        barriers: op.barriers,
                        smem_bytes: op.smem_bytes,
                        slm_bytes: op.slm_bytes,
                        grid: op.grid,
                        block: op.block,
                        param_len: op.params.len(),
                        wait_before: op.wait_before,
                    });
                }
                BatchStep::SysMembar => {
                    mix(&mut h, 2);
                    sig.push(ReplaySigStep::SysMembar);
                }
                BatchStep::SemRelease { .. } => {
                    mix(&mut h, 3);
                    sig.push(ReplaySigStep::SemRelease);
                }
                BatchStep::SemAcquireGeq { .. } => {
                    mix(&mut h, 4);
                    sig.push(ReplaySigStep::SemAcquireGeq);
                }
                BatchStep::InvalidateL1 => {
                    mix(&mut h, 5);
                    sig.push(ReplaySigStep::InvalidateL1);
                }
            }
        }
        (h, sig, n_ops)
    }

    /// Persistent Double-Buffered GPFIFO Pushbuffer Replay + Volta `DEPENDENT_QMD` Chaining!
    /// - Patches ONLY dynamic `cbuf0[0x160..]` param bytes & semaphore words in the INACTIVE parity bank.
    /// - Enforces per-bank semaphore fence (never USERD `GP_GET`) + `wc_store_fence()` (`_mm_sfence`) before doorbell.
    /// - Submits ONE 8-byte GPFIFO entry pointing directly at the pre-baked WC pushbuffer VA!
    fn try_launch_steps_replay_async(&mut self, steps: &[BatchStep<'_>], use_dep_qmd: bool) -> Option<u32> {
        let (sig_hash, sig, n_ops) = Self::compute_steps_signature(steps);
        if n_ops == 0 || n_ops > REPLAY_MAX_OPS_PER_TPL {
            return None;
        }
        if !self.ensure_replay_arena() {
            return None;
        }

        // Look up cached template by exact structural signature + DEPENDENT_QMD mode
        let tpl_idx = if let Some(idx) = self
            .replay_templates
            .iter()
            .position(|t| t.sig_hash == sig_hash && t.dep_qmd_mode == use_dep_qmd && t.sig == sig)
        {
            self.replay_hits += 1;
            idx
        } else {
            // Allocate & bake new double-buffered template if arena & template cap permit
            if self.replay_templates.len() >= MAX_REPLAY_TEMPLATES {
                return None;
            }
            let tpl_id = self.replay_templates.len();

            // Compute hazard-free DEPENDENT_QMD chain links
            let kinds: Vec<ReplayStepKind> = steps
                .iter()
                .map(|s| match s {
                    BatchStep::Op(op) => ReplayStepKind::Op { wait_before: op.wait_before },
                    _ => ReplayStepKind::Sync,
                })
                .collect();
            let dep_links = if use_dep_qmd {
                compute_dependent_qmd_chains(&kinds)
            } else {
                vec![None; n_ops]
            };
            let mut is_dep_target = vec![false; n_ops];
            let mut dep_count = 0usize;
            for &lnk in &dep_links {
                if let Some(nxt) = lnk {
                    is_dep_target[nxt] = true;
                    dep_count += 1;
                }
            }

            // Reserve space in WC `replay_buf` for 2 parity banks:
            //   Per bank: `[n_ops * qmd_stride QMDs | n_ops * cbuf_stride cbuf0 | pushbuffer aligned to 256 B]`
            let qmd_stride = self.qmd_stride();
            let replay_cbuf_stride = if self.is_blackwell() { BW_REPLAY_CBUF_STRIDE } else { 512 };
            let qmd_bytes = n_ops * qmd_stride;
            let cbuf_bytes = n_ops * replay_cbuf_stride;
            let max_pb_dwords = 64 + steps.len() * 12;
            let pb_bytes_aligned = ((max_pb_dwords * 4) + 255) & !255;
            let per_bank_bytes = qmd_bytes + cbuf_bytes + pb_bytes_aligned;
            let total_bytes = per_bank_bytes * 2;
            let base_off = (self.replay_cursor + 255) & !255;
            if base_off + total_bytes > REPLAY_ARENA_BYTES {
                return None;
            }
            self.replay_cursor = base_off + total_bytes;

            let (rb_gpu_va, rb_cpu_ptr) = {
                let rb = self.replay_buf.as_ref().unwrap();
                (rb.gpu_va, rb.cpu_ptr)
            };
            let mut cbuf_base_off = [0usize; 2];
            let mut pb_base_off = [0usize; 2];
            let mut op_param_lens = Vec::with_capacity(n_ops);
            let mut sem_patch_dwords = Vec::new();
            let mut end_seq_dword = 0usize;
            let mut pb_dwords = 0usize;

            let is_pascal = self.is_maxwell_or_pascal();
            for bank in 0..2usize {
                let bank_off = base_off + bank * per_bank_bytes;
                let qmd_off0 = bank_off;
                let cbuf_off0 = bank_off + qmd_bytes;
                let pb_off0 = cbuf_off0 + cbuf_bytes;
                cbuf_base_off[bank] = cbuf_off0;
                pb_base_off[bank] = pb_off0;

                let mut pb = Vec::with_capacity(max_pb_dwords);
                let mut replay_hi: Option<u32> = None;
                // Invalidate global L1 data + L1 constant cache (NO_WFI) so patched cbuf0 is 100% fresh!
                push_mthd(
                    &mut pb,
                    1,
                    NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI,
                    &[(1u32 << 4) | (1u32 << 12)],
                );

                let mut op_idx = 0usize;
                if bank == 0 {
                    sem_patch_dwords.clear();
                    op_param_lens.clear();
                }
                for step in steps {
                    match step {
                        BatchStep::Op(op) => {
                            let cbuf_off = cbuf_off0 + op_idx * replay_cbuf_stride;
                            let cbuf_va = rb_gpu_va + cbuf_off as u64;
                            let cbuf_size = self.write_cbuf0_slot(
                                unsafe { rb_cpu_ptr.add(cbuf_off) },
                                replay_cbuf_stride,
                                op.grid,
                                op.block,
                                op.params,
                            );
                            let next_qmd_va = dep_links[op_idx]
                                .map(|next_i| rb_gpu_va + (qmd_off0 + next_i * qmd_stride) as u64);
                            let qmd_off = qmd_off0 + op_idx * qmd_stride;
                            self.write_qmd_slot(
                                unsafe { rb_cpu_ptr.add(qmd_off) },
                                op.prog_va,
                                op.const2_va,
                                op.regs,
                                op.barriers,
                                op.smem_bytes,
                                op.slm_bytes,
                                op.grid,
                                op.block,
                                cbuf_va,
                                cbuf_size,
                                true,
                                is_dep_target[op_idx],
                                next_qmd_va,
                            );

                            if !is_dep_target[op_idx] {
                                if op_idx > 0 && op.wait_before {
                                    push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
                                    push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[1u32 << 4]);
                                }
                                if is_pascal {
                                    Self::emit_pascal_program_region(&mut pb, &mut replay_hi, op.prog_va);
                                }
                                let qmd_va = rb_gpu_va + qmd_off as u64;
                                self.emit_pcas(&mut pb, qmd_va, false);
                            }
                            if bank == 0 {
                                op_param_lens.push(op.params.len());
                            }
                            op_idx += 1;
                        }
                        BatchStep::SysMembar => {
                            push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
                            self.emit_sys_membar(&mut pb);
                        }
                        BatchStep::SemRelease { va, val } => {
                            let word_off = pb.len() + 1;
                            if bank == 0 {
                                sem_patch_dwords.push(word_off);
                            }
                            push_host_sem_release_arch(is_pascal, &mut pb, *va, *val, false, false);
                        }
                        BatchStep::SemAcquireGeq { va, val } => {
                            let word_off = pb.len() + 1;
                            if bank == 0 {
                                sem_patch_dwords.push(word_off);
                            }
                            push_host_sem_acquire_geq_arch(is_pascal, &mut pb, *va, *val);
                        }
                        BatchStep::InvalidateL1 => {
                            push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[1u32 << 4]);
                        }
                    }
                }

                // Final compute WFI + SYS_MEMBAR + single monotonic completion sem (`sem_buf+160`)
                // (reused directly for per-bank parity completion -> 0 redundant PCIe semaphore release!)
                push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
                self.emit_sys_membar(&mut pb);
                let sem_end_va = self.sem_buf.gpu_va + 160u64;
                let end_word = pb.len() + 3; // payload offset inside push_mthd (both 0xC06F and 0xC36F!)
                push_host_sem_release_arch(is_pascal, &mut pb, sem_end_va, 0, false, false);
                assert!(pb.len() <= max_pb_dwords);
                if bank == 0 {
                    end_seq_dword = end_word;
                    pb_dwords = pb.len();
                }
                unsafe {
                    ptr::copy_nonoverlapping(pb.as_ptr(), rb_cpu_ptr.add(pb_off0) as *mut u32, pb.len());
                }
            }

            self.replay_misses += 1;
            self.replay_templates.push(ReplayTemplate {
                sig_hash,
                dep_qmd_mode: use_dep_qmd,
                sig,
                n_ops,
                cbuf_base_off,
                pb_base_off,
                pb_dwords,
                op_param_lens,
                sem_patch_dwords,
                end_seq_dword,
                dependent_links: dep_count,
                tracker: ReplayParityTracker::new(),
            });
            tpl_id
        };

        // Acquire inactive parity bank and wait strictly on THAT bank's monotonic completion seq (NEVER USERD GP_GET!)
        let (bank, wait_seq) = self.replay_templates[tpl_idx].tracker.acquire_bank();
        if let Some(target_seq) = wait_seq {
            self.wait_replay_sem(target_seq);
        }

        let seq_end = self.next_sem_val();

        // Patch ONLY dynamic param slices + dynamic semaphore `(va, val)` + final seq into `bank`!
        let replay_cbuf_stride = if self.is_blackwell() { BW_REPLAY_CBUF_STRIDE } else { 512 };
        let param_off = self.cbuf_param_offset();
        let is_pascal = self.is_maxwell_or_pascal();
        let (bank_pb_va, pb_dwords, dep_links) = {
            let rb = self.replay_buf.as_ref().unwrap();
            let tpl = &mut self.replay_templates[tpl_idx];
            let cbuf_base = tpl.cbuf_base_off[bank];
            let pb_base = tpl.pb_base_off[bank];
            let pb_ptr = unsafe { rb.cpu_ptr.add(pb_base) as *mut u32 };

            let mut op_i = 0usize;
            let mut sem_i = 0usize;
            for step in steps {
                match step {
                    BatchStep::Op(op) => {
                        let dst_off = cbuf_base + op_i * replay_cbuf_stride + param_off;
                        debug_assert_eq!(op.params.len(), tpl.op_param_lens[op_i]);
                        unsafe {
                            ptr::copy_nonoverlapping(op.params.as_ptr(), rb.cpu_ptr.add(dst_off), op.params.len());
                        }
                        op_i += 1;
                    }
                    BatchStep::SemRelease { va, val } | BatchStep::SemAcquireGeq { va, val } => {
                        let woff = tpl.sem_patch_dwords[sem_i];
                        if is_pascal {
                            unsafe {
                                ptr::write_volatile(pb_ptr.add(woff), ((*va >> 32) & 0xFF) as u32);
                                ptr::write_volatile(pb_ptr.add(woff + 1), (*va & 0xFFFF_FFFC) as u32);
                                ptr::write_volatile(pb_ptr.add(woff + 2), *val);
                            }
                        } else {
                            unsafe {
                                ptr::write_volatile(pb_ptr.add(woff), (*va & 0xFFFF_FFFF) as u32);
                                ptr::write_volatile(pb_ptr.add(woff + 1), ((*va >> 32) & 0xFF) as u32);
                                ptr::write_volatile(pb_ptr.add(woff + 2), *val);
                            }
                        }
                        sem_i += 1;
                    }
                    BatchStep::SysMembar | BatchStep::InvalidateL1 => {}
                }
            }
            unsafe {
                ptr::write_volatile(pb_ptr.add(tpl.end_seq_dword), seq_end);
            }
            tpl.tracker.commit_bank(bank, seq_end);
            (rb.gpu_va + pb_base as u64, tpl.pb_dwords, tpl.dependent_links as u64)
        };

        self.replay_dep_links_exec += dep_links;
        Self::submit_pushbuffer_va(self.usermode_mmio, &mut self.compute_ch, bank_pb_va, pb_dwords);
        Some(seq_end)
    }

    /// PR #36 Pillar 3: Live Volta `%globaltimer` (`SR_GLOBALTIMERLO = 0x52`) Inter-Kernel Gap Audit!
    /// Launches `n_kernels` (`<= 64`) sequential `sass_globaltimer_stamp_sm70` dispatches back-to-back:
    /// - `(use_replay=false, use_dependent_qmd=false)`: standard `SEND_PCAS + WFI + L1_INV` baseline.
    /// - `(use_replay=false, use_dependent_qmd=true)`: PR #36 default zero-overhead rotating `gpfifo_buf` + `DEPENDENT_QMD`.
    /// - `(use_replay=true,  use_dependent_qmd=true)`: opt-in persistent double-buffered VRAM `ReplayTemplate` + `DEPENDENT_QMD`.
    pub fn measure_inter_kernel_gaps_mode(
        &mut self,
        stamp_prog_va: u64,
        n_kernels: usize,
        work_iters: u32,
        use_replay: bool,
        use_dependent_qmd: bool,
        warmup: usize,
    ) -> Result<InterKernelGapStats, String> {
        if n_kernels < 2 || n_kernels > REPLAY_MAX_OPS_PER_TPL {
            return Err(format!("measure_inter_kernel_gaps: n_kernels={n_kernels} must be in 2..={REPLAY_MAX_OPS_PER_TPL}"));
        }
        let stamp_bytes = (n_kernels * 16).max(4096);
        let out_id = self.alloc_sysmem(stamp_bytes)?;
        let out_va = self.buf(out_id).gpu_va;
        let mut param_bufs: Vec<[u8; 12]> = Vec::with_capacity(n_kernels);
        for i in 0..n_kernels {
            let mut p = [0u8; 12];
            p[0..8].copy_from_slice(&(out_va + (i * 16) as u64).to_le_bytes());
            p[8..12].copy_from_slice(&work_iters.to_le_bytes());
            param_bufs.push(p);
        }

        let prev_replay = self.pushbuf_replay_enabled;
        let prev_dep = self.dependent_qmd_enabled;
        let run_once = |dev: &mut Self| -> Result<Vec<(u64, u64)>, String> {
            dev.buf_mut(out_id).as_mut_slice()[..n_kernels * 16].fill(0);
            let ops: Vec<BatchOp<'_>> = (0..n_kernels)
                .map(|i| BatchOp {
                    prog_va: stamp_prog_va,
                    const2_va: None,
                    regs: 16,
                    barriers: 0,
                    smem_bytes: 0,
                    slm_bytes: 0,
                    grid: (1, 1, 1),
                    block: (32, 1, 1),
                    params: &param_bufs[i],
                    wait_before: i > 0,
                })
                .collect();
            let seq = if use_replay {
                let steps: Vec<BatchStep<'_>> = ops.iter().map(|&op| BatchStep::Op(op)).collect();
                dev.try_launch_steps_replay_async(&steps, use_dependent_qmd)
                    .ok_or_else(|| "try_launch_steps_replay_async failed in measure_inter_kernel_gaps".to_string())?
            } else {
                dev.launch_batch_fast_async_noreplay(&ops)
            };
            dev.compute_wait(seq)?;
            let mut stamps = Vec::with_capacity(n_kernels);
            let raw = dev.buf(out_id).as_slice();
            for i in 0..n_kernels {
                let t0 = u64::from_le_bytes(raw[i * 16..i * 16 + 8].try_into().unwrap());
                let t1 = u64::from_le_bytes(raw[i * 16 + 8..i * 16 + 16].try_into().unwrap());
                stamps.push((t0, t1));
            }
            Ok(stamps)
        };

        for _ in 0..warmup {
            let _ = run_once(self)?;
        }
        let stamps = run_once(self)?;
        self.pushbuf_replay_enabled = prev_replay;
        self.dependent_qmd_enabled = prev_dep;
        InterKernelGapStats::from_stamps(&stamps, use_dependent_qmd)
    }

    pub fn measure_inter_kernel_gaps(
        &mut self,
        stamp_prog_va: u64,
        n_kernels: usize,
        work_iters: u32,
        use_dependent_qmd: bool,
        warmup: usize,
    ) -> Result<InterKernelGapStats, String> {
        self.measure_inter_kernel_gaps_mode(
            stamp_prog_va,
            n_kernels,
            work_iters,
            use_dependent_qmd,
            use_dependent_qmd,
            warmup,
        )
    }

    /// Ultra-low-latency batched compute dispatch for inference hot paths:
    /// - Keeps 12 KiB L0 I-cache and L1 Constant cache HOT (invalidates only `GLOBAL_DATA = 1<<4`)
    /// - Drops start timestamp, initial WFI, and `NON_STALL_INTERRUPT` (saves `~4-5 µs` per batch!)
    pub fn launch_batch_fast(&mut self, ops: &[BatchOp<'_>]) -> Result<(), String> {
        let seq = self.launch_batch_fast_async(ops);
        self.compute_wait(seq)
    }

    /// Submit an entire batch of compute kernels (`1..=1024`) in ONE pushbuffer, ONE MMIO doorbell,
    /// and ONE host semaphore wait! Returns hardware GPU execution time in nanoseconds.
    pub fn launch_batch(&mut self, ops: &[BatchOp<'_>]) -> Result<u64, String> {
        assert!(!ops.is_empty() && ops.len() <= BATCH_MAX_OPS, "batch len must be 1..=1024");

        let qmd_stride = self.qmd_stride();
        let qmd_base = self.batch_qmd_base();
        let cbuf_base = self.batch_cbuf_base();
        let cbuf_stride = self.batch_cbuf_stride();

        for (i, op) in ops.iter().enumerate() {
            let cbuf_off = cbuf_base + i * cbuf_stride;
            let cbuf_va = self.gpfifo_buf.gpu_va + cbuf_off as u64;
            let cbuf_size = self.write_cbuf0_slot(
                unsafe { self.gpfifo_buf.cpu_ptr.add(cbuf_off) },
                cbuf_stride,
                op.grid,
                op.block,
                op.params,
            );
            let qmd_off = qmd_base + i * qmd_stride;
            self.write_qmd_slot(
                unsafe { self.gpfifo_buf.cpu_ptr.add(qmd_off) },
                op.prog_va,
                op.const2_va,
                op.regs,
                op.barriers,
                op.smem_bytes,
                op.slm_bytes,
                op.grid,
                op.block,
                cbuf_va,
                cbuf_size,
                i > 0,
                false,
                None,
            );
        }

        let seq_start = self.next_sem_val();
        let seq_end = self.next_sem_val();
        let sem_start_off = 128usize;
        let sem_end_off = 160usize;

        let is_pascal = self.is_maxwell_or_pascal();
        let mut cur_hi = self.pascal_prog_region_hi;
        let mut pb = Vec::with_capacity(48 + ops.len() * 10);
        push_mthd(
            &mut pb,
            1,
            NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI,
            &[(1u32 << 0) | (1u32 << 4) | (1u32 << 12)],
        );
        push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
        push_host_sem_release_arch(is_pascal, &mut pb, self.sem_buf.gpu_va + sem_start_off as u64, seq_start, true, true);
        for (i, op) in ops.iter().enumerate() {
            if i > 0 && op.wait_before {
                push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
                push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[1u32 << 4]);
            }
            if is_pascal {
                Self::emit_pascal_program_region(&mut pb, &mut cur_hi, op.prog_va);
            }
            let qmd_va = self.gpfifo_buf.gpu_va + (qmd_base + i * qmd_stride) as u64;
            self.emit_pcas(&mut pb, qmd_va, true);
        }
        self.pascal_prog_region_hi = cur_hi;
        push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
        self.emit_sys_membar(&mut pb);
        push_host_sem_release_arch(is_pascal, &mut pb, self.sem_buf.gpu_va + sem_end_off as u64, seq_end, true, true);

        Self::submit_pushbuffer(self.usermode_mmio, &mut self.compute_ch, &pb);
        let ts_start = self.wait_sem(sem_start_off, seq_start, &self.compute_ch)?;
        let ts_end = self.wait_sem(sem_end_off, seq_end, &self.compute_ch)?;
        Ok(ts_end.saturating_sub(ts_start))
    }

    /// PR #26 Pillar 1 Hardware `%globaltimer` Timeline Profiler:
    /// Runs `ops` (`<= 200`) in ONE pushbuffer and captures hardware 64-bit GPU nanosecond timestamps
    /// in `sem_buf[256..4096]` (`240` 16-byte slots, zero extra allocations!).
    /// - `per_op_wfi = true`: forces `WFI + L1-inv + SEM_RELEASE(ts)` after EVERY op -> isolated per-kernel GPU ns!
    /// - `per_op_wfi = false`: preserves true `wait_before` wave concurrency and records `ts` at every wave boundary!
    /// Returns `(total_ns, segment_ns)` where `segment_ns.len() == ops.len()` (`per_op_wfi=true`) or `#waves` (`false`).
    pub fn launch_batch_timeline(
        &mut self,
        ops: &[BatchOp<'_>],
        per_op_wfi: bool,
    ) -> Result<(u64, Vec<u64>), String> {
        assert!(!ops.is_empty() && ops.len() <= 200, "timeline batch len must be 1..=200");
        let qmd_stride = self.qmd_stride();
        let qmd_base = self.batch_qmd_base();
        let cbuf_base = self.batch_cbuf_base();
        let cbuf_stride = self.batch_cbuf_stride();

        for (i, op) in ops.iter().enumerate() {
            let cbuf_off = cbuf_base + i * cbuf_stride;
            let cbuf_va = self.gpfifo_buf.gpu_va + cbuf_off as u64;
            let cbuf_size = self.write_cbuf0_slot(
                unsafe { self.gpfifo_buf.cpu_ptr.add(cbuf_off) },
                cbuf_stride,
                op.grid,
                op.block,
                op.params,
            );
            let qmd_off = qmd_base + i * qmd_stride;
            self.write_qmd_slot(
                unsafe { self.gpfifo_buf.cpu_ptr.add(qmd_off) },
                op.prog_va,
                op.const2_va,
                op.regs,
                op.barriers,
                op.smem_bytes,
                op.slm_bytes,
                op.grid,
                op.block,
                cbuf_va,
                cbuf_size,
                true,
                false,
                None,
            );
        }

        let mut ts_slots: Vec<(usize, u32)> = Vec::with_capacity(ops.len() + 2);
        let mut next_slot = |this: &mut Self| -> (usize, u32) {
            let idx = ts_slots.len();
            let off = 256usize + idx * 16;
            assert!(off + 16 <= 4096, "sem_buf timeline overflow");
            let seq = this.next_sem_val();
            ts_slots.push((off, seq));
            (off, seq)
        };

        let is_pascal = self.is_maxwell_or_pascal();
        let mut cur_hi = self.pascal_prog_region_hi;
        let mut pb = Vec::with_capacity(64 + ops.len() * 18);
        push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[1u32 << 4]);
        push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
        let (off0, seq0) = next_slot(self);
        push_host_sem_release_arch(is_pascal, &mut pb, self.sem_buf.gpu_va + off0 as u64, seq0, true, true);

        for (i, op) in ops.iter().enumerate() {
            if i > 0 && (per_op_wfi || op.wait_before) {
                push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
                let (off, seq) = next_slot(self);
                push_host_sem_release_arch(is_pascal, &mut pb, self.sem_buf.gpu_va + off as u64, seq, true, true);
                push_mthd(&mut pb, 1, NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI, &[1u32 << 4]);
            }
            if is_pascal {
                Self::emit_pascal_program_region(&mut pb, &mut cur_hi, op.prog_va);
            }
            let qmd_va = self.gpfifo_buf.gpu_va + (qmd_base + i * qmd_stride) as u64;
            self.emit_pcas(&mut pb, qmd_va, true);
        }
        self.pascal_prog_region_hi = cur_hi;
        push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
        self.emit_sys_membar(&mut pb);
        let (off_end, seq_end) = next_slot(self);
        push_host_sem_release_arch(is_pascal, &mut pb, self.sem_buf.gpu_va + off_end as u64, seq_end, true, true);

        Self::submit_pushbuffer(self.usermode_mmio, &mut self.compute_ch, &pb);
        let _ = self.wait_sem(off_end, seq_end, &self.compute_ch)?;
        let mut ts = Vec::with_capacity(ts_slots.len());
        for &(off, _) in &ts_slots {
            let ptr_ts = unsafe { self.sem_buf.cpu_ptr.add(off + 8) as *const u64 };
            ts.push(unsafe { ptr::read_volatile(ptr_ts) });
        }
        let total = ts.last().copied().unwrap_or(0).saturating_sub(ts[0]);
        let segs: Vec<u64> = ts.windows(2).map(|w| w[1].saturating_sub(w[0])).collect();
        Ok((total, segs))
    }

    /// Read back QMD slot 0 diagnostic words for Ampere (`QmdV02_04` on `sm_80`, `QmdV03_00` on `sm_86`).
    pub fn format_last_ampere_qmd_diag(&self) -> String {
        let qmd_area = if self.is_blackwell() { BW_QMD_AREA_OFFSET } else { QMD_AREA_OFFSET };
        let mut w = [0u32; 64];
        unsafe {
            ptr::copy_nonoverlapping(
                self.gpfifo_buf.cpu_ptr.add(qmd_area) as *const u32,
                w.as_mut_ptr(),
                64,
            );
        }
        if self.is_ampere_sm80() {
            QmdV02_04 { words: w }.format_smem_diag()
        } else {
            QmdV03_00 { words: w }.format_smem_diag()
        }
    }

    /// Launch a compute kernel directly (`VOLTA_COMPUTE_A + QMDV02_02` on Volta, or `BLACKWELL_COMPUTE_B + QMDV05_00` on Blackwell)
    /// and return the **hardware GPU execution time in nanoseconds** (measured by GPU timestamps).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_compute(
        &mut self,
        prog_va: u64,
        const2_va: Option<(u64, u32)>,
        regs: u32,
        barriers: u32,
        smem_bytes: u32,
        slm_bytes: u32,
        grid: (u32, u16, u16),
        block: (u16, u16, u16),
        kern_params: &[u8],
        iters: usize,
    ) -> Result<u64, String> {
        // 1. Build Constant Buffer 0 (256-byte aligned)
        let cbuf0_off = if self.is_blackwell() { BW_CBUF_AREA_OFFSET } else { CBUF_AREA_OFFSET };
        let cbuf0_va = self.gpfifo_buf.gpu_va + cbuf0_off as u64;
        let cbuf0_size = self.write_cbuf0_slot(
            unsafe { self.gpfifo_buf.cpu_ptr.add(cbuf0_off) },
            BW_BATCH_CBUF_STRIDE,
            grid,
            block,
            kern_params,
        );

        // 2. Build clean QMD copies (up to 256 slots: 256B stride on Volta, 512B stride on Blackwell)
        assert!(iters >= 1 && iters <= 256, "iters must be in 1..=256");
        let qmd_area = if self.is_blackwell() { BW_QMD_AREA_OFFSET } else { QMD_AREA_OFFSET };
        let qmd_stride = self.qmd_stride();
        for i in 0..iters {
            let off = qmd_area + i * qmd_stride;
            self.write_qmd_slot(
                unsafe { self.gpfifo_buf.cpu_ptr.add(off) },
                prog_va,
                const2_va,
                regs,
                barriers,
                smem_bytes,
                slm_bytes,
                grid,
                block,
                cbuf0_va,
                cbuf0_size,
                i > 0,
                false,
                None,
            );
        }

        // 3. Submit pushbuffer:
        //    invalidate shader caches -> start GPU timestamp -> `iters` dispatches -> compute WFI + SYS_MEMBAR -> end GPU timestamp
        let seq_start = self.next_sem_val();
        let seq_end = self.next_sem_val();
        let sem_start_off = 128usize;
        let sem_end_off = 160usize;

        let is_pascal = self.is_maxwell_or_pascal();
        let mut cur_hi = self.pascal_prog_region_hi;
        let mut pb = Vec::with_capacity(48 + iters * 8);
        // INVALIDATE_SHADER_CACHES_NO_WFI: INSTRUCTION (1<<0) | GLOBAL_DATA (1<<4) | CONSTANT (1<<12)
        push_mthd(
            &mut pb,
            1,
            NVC3C0_INVALIDATE_SHADER_CACHES_NO_WFI,
            &[(1u32 << 0) | (1u32 << 4) | (1u32 << 12)],
        );
        if is_pascal {
            Self::emit_pascal_program_region(&mut pb, &mut cur_hi, prog_va);
        }
        self.pascal_prog_region_hi = cur_hi;
        push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
        push_host_sem_release_arch(is_pascal, &mut pb, self.sem_buf.gpu_va + sem_start_off as u64, seq_start, true, true);
        for i in 0..iters {
            let qmd_va = self.gpfifo_buf.gpu_va + (qmd_area + i * qmd_stride) as u64;
            self.emit_pcas(&mut pb, qmd_va, i == 0);
            // Compute-engine WFI (0x0110 on subchannel 1)
            push_mthd(&mut pb, 1, NVC3C0_WAIT_FOR_IDLE, &[0]);
        }
        // Full SYS_MEMBAR (Pascal/Volta) + WFI semaphore release so all SM L1/L2 stores are globally visible
        self.emit_sys_membar(&mut pb);
        push_host_sem_release_arch(is_pascal, &mut pb, self.sem_buf.gpu_va + sem_end_off as u64, seq_end, true, true);

        Self::submit_pushbuffer(self.usermode_mmio, &mut self.compute_ch, &pb);
        let ts_start = self.wait_sem(sem_start_off, seq_start, &self.compute_ch)?;
        let ts_end = self.wait_sem(sem_end_off, seq_end, &self.compute_ch)?;
        Ok(ts_end.saturating_sub(ts_start))
    }

    fn free_buffer(&self, b: &GpuBuffer) {
        if b.handle == 0 {
            return;
        }
        if !b.cpu_ptr.is_null() {
            unsafe { munmap(b.cpu_ptr, b.size) };
        }
        // Unmap UVM external range BEFORE RM_FREE so peer UVM mappings release hMemory cleanly!
        if self.r615_abi {
            let mut uf = UvmFreeParamsR615 { base: b.gpu_va, rmStatus: 0, _pad: 0 };
            let _ = uvm_ioctl(self.fd_uvm, UVM_FREE, &mut uf);
        } else {
            let mut uf = UvmFreeParams { base: b.gpu_va, length: b.size as u64, rmStatus: 0, _pad: 0 };
            let _ = uvm_ioctl(self.fd_uvm, UVM_FREE, &mut uf);
        }
        let mut f = Nvos00Parameters {
            hRoot: self.root,
            hObjectParent: self.h_device,
            hObjectOld: b.handle,
            status: 0,
        };
        let _ = nv_ioctl(self.fd_ctl, NV_ESC_RM_FREE, &mut f);
    }
}

impl Drop for VoltaDevice {
    fn drop(&mut self) {
        // 1. Unregister UVM channels BEFORE freeing GPFIFO / allocations
        let unreg_ch = |h_chan: u32| {
            if h_chan != 0 {
                let mut uc = UvmUnregisterChannelParams {
                    hClient: self.root,
                    hChannel: h_chan,
                    rmStatus: 0,
                };
                let _ = uvm_ioctl(self.fd_uvm, UVM_UNREGISTER_CHANNEL, &mut uc);
            }
        };
        if let Some(ref ch2) = self.copy_ch2 {
            unreg_ch(ch2.h_chan);
            if ch2.userd_map_len > 0 && !ch2.userd_cpu.is_null() {
                let base = ((ch2.userd_cpu as usize) & !0xFFF) as *mut u8;
                unsafe { munmap(base, ch2.userd_map_len) };
            }
        }
        unreg_ch(self.copy_ch.h_chan);
        if self.copy_ch.userd_map_len > 0 && !self.copy_ch.userd_cpu.is_null() {
            let base = ((self.copy_ch.userd_cpu as usize) & !0xFFF) as *mut u8;
            unsafe { munmap(base, self.copy_ch.userd_map_len) };
        }
        unreg_ch(self.compute_ch.h_chan);
        if self.compute_ch.userd_map_len > 0 && !self.compute_ch.userd_cpu.is_null() {
            let base = ((self.compute_ch.userd_cpu as usize) & !0xFFF) as *mut u8;
            unsafe { munmap(base, self.compute_ch.userd_map_len) };
        }

        // 2. Free all user & infrastructure VRAM/sysmem allocations
        if let Some(ref b) = self.replay_buf {
            self.free_buffer(b);
        }
        for &h_dup in &self.peer_dup_handles {
            let mut f = Nvos00Parameters {
                hRoot: self.root,
                hObjectParent: self.h_device,
                hObjectOld: h_dup,
                status: 0,
            };
            let _ = nv_ioctl(self.fd_ctl, NV_ESC_RM_FREE, &mut f);
        }
        for &h_p2p in &self.p2p_objects {
            let mut f = Nvos00Parameters {
                hRoot: self.root,
                hObjectParent: self.root,
                hObjectOld: h_p2p,
                status: 0,
            };
            let _ = nv_ioctl(self.fd_ctl, NV_ESC_RM_FREE, &mut f);
        }
        for b in &self.allocations {
            self.free_buffer(b);
        }
        self.free_buffer(&self.sem_buf);
        self.free_buffer(&self.local_mem);
        self.free_buffer(&self.notifier_buf);
        self.free_buffer(&self.gpfifo_buf);
        if !self.usermode_mmio.is_null() {
            unsafe { munmap(self.usermode_mmio, 0x10000) };
        }

        // 3. Disable any active P2P links involving this GPU, then unregister VASpace + GPU from shared UVM
        {
            let mut peers = self.session.reg_lock.lock().unwrap_or_else(|e| e.into_inner());
            let my_uuid = self.gpu_uuid;
            peers.retain(|&(a, b)| {
                if a == my_uuid || b == my_uuid {
                    let mut dp = UvmDisablePeerAccessParams { gpuUuidA: a, gpuUuidB: b, rmStatus: 0 };
                    let _ = uvm_ioctl(self.fd_uvm, UVM_DISABLE_PEER_ACCESS, &mut dp);
                    false
                } else {
                    true
                }
            });
            let mut uv = UvmUnregisterGpuVaspaceParams { gpuUuid: my_uuid, rmStatus: 0 };
            let _ = uvm_ioctl(self.fd_uvm, UVM_UNREGISTER_GPU_VASPACE, &mut uv);
            let mut ug = UvmUnregisterGpuParams { gpu_uuid: my_uuid, rmStatus: 0 };
            let _ = uvm_ioctl(self.fd_uvm, UVM_UNREGISTER_GPU, &mut ug);
        }

        // 4. Free only THIS GPU's NV01_DEVICE_0 under shared root (last Arc<NvSession> frees root & closes fds!)
        let mut f = Nvos00Parameters {
            hRoot: self.root,
            hObjectParent: self.root,
            hObjectOld: self.h_device,
            status: 0,
        };
        let _ = nv_ioctl(self.fd_ctl, NV_ESC_RM_FREE, &mut f);
        unsafe {
            close(self.fd_dev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_p2p_link_decision_node_vs_sys_and_latency_rule() {
        // Cross-socket (`SYS`, is_same_numa = false) MUST ALWAYS be hard-rejected regardless of numbers!
        let cross = P2pLinkDecision::choose(false, true, 0.5, 25.0, 20.0, 5.0, 5.0, 65_536);
        assert_eq!(cross.choice, P2pLinkChoice::Sysmem);

        // Intra-socket (`NODE`) without hardware P2P -> Sysmem
        let no_hw = P2pLinkDecision::choose(true, false, 1.0, 12.0, 3.0, 12.0, 12.0, 65_536);
        assert_eq!(no_hw.choice, P2pLinkChoice::Sysmem);

        // Intra-socket (`NODE`) where L_p2p + S/B_p2p < 2*L_sys + S/B_wr + S/B_rd -> NodeP2p
        let fast_p2p = P2pLinkDecision::choose(true, true, 1.5, 11.5, 2.5, 11.5, 11.5, 65_536);
        assert_eq!(fast_p2p.choice, P2pLinkChoice::NodeP2p);
        assert!(fast_p2p.est_p2p_us < fast_p2p.est_sys_us);

        // Intra-socket (`NODE`) where P2P is slower than sysmem (e.g. degraded PCIe mailbox BW) -> Sysmem
        let slow_p2p = P2pLinkDecision::choose(true, true, 12.0, 2.0, 1.5, 12.0, 12.0, 65_536);
        assert_eq!(slow_p2p.choice, P2pLinkChoice::Sysmem);
        assert!(slow_p2p.est_p2p_us > slow_p2p.est_sys_us);
    }

    #[test]
    fn test_dependent_qmd_chains_hazard_free() {
        use ReplayStepKind::{Op, Sync};
        // Pure sequential chain A -> B -> C -> D: all 3 hops chain!
        let seq = [
            Op { wait_before: false },
            Op { wait_before: true },
            Op { wait_before: true },
            Op { wait_before: true },
        ];
        assert_eq!(compute_dependent_qmd_chains(&seq), vec![Some(1), Some(2), Some(3), None]);

        // Fork/join: A (solo) -> (B || C) -> D (solo) -> E (solo)
        // A MUST NOT chain to B (because C needs WFI after A!), B/C MUST NOT chain to D (join),
        // D -> E DOES chain cleanly!
        let fork_join = [
            Op { wait_before: false }, // 0: A
            Op { wait_before: true },  // 1: B (has sibling C)
            Op { wait_before: false }, // 2: C (sibling of B)
            Op { wait_before: true },  // 3: D (join)
            Op { wait_before: true },  // 4: E
        ];
        assert_eq!(
            compute_dependent_qmd_chains(&fork_join),
            vec![None, None, None, Some(4), None]
        );

        // Sync boundary (SysMembar / SemRelease) NEVER chained across!
        let with_sync = [
            Op { wait_before: false },
            Op { wait_before: true },
            Sync,
            Op { wait_before: true },
            Op { wait_before: true },
        ];
        assert_eq!(
            compute_dependent_qmd_chains(&with_sync),
            vec![Some(1), None, Some(3), None]
        );
    }

    #[test]
    fn test_replay_parity_tracker_strict_alternation() {
        let mut t = ReplayParityTracker::new();
        // First 2 launches fill bank 0 and bank 1 with ZERO wait!
        let (b0, w0) = t.acquire_bank();
        assert_eq!((b0, w0), (0, None));
        t.commit_bank(b0, 101);

        let (b1, w1) = t.acquire_bank();
        assert_eq!((b1, w1), (1, None));
        t.commit_bank(b1, 102);

        // 3rd launch acquires bank 0 and MUST wait on bank 0's seq 101 (NOT bank 1's 102!)
        let (b2, w2) = t.acquire_bank();
        assert_eq!((b2, w2), (0, Some(101)));
        t.commit_bank(b2, 103);

        // 4th launch acquires bank 1 and MUST wait on bank 1's seq 102!
        let (b3, w3) = t.acquire_bank();
        assert_eq!((b3, w3), (1, Some(102)));
        t.commit_bank(b3, 104);
        assert_eq!(t.total_replays, 4);
        assert_eq!(t.total_waits, 2);
    }

    #[test]
    fn test_inter_kernel_gap_stats_causality_and_percentiles() {
        let stamps = vec![
            (1000, 1500),
            (3500, 4000), // gap = 2000
            (5000, 5500), // gap = 1000
            (8500, 9000), // gap = 3000
            (10500, 11000), // gap = 1500
        ];
        let st = InterKernelGapStats::from_stamps(&stamps, true).unwrap();
        assert_eq!(st.n_kernels, 5);
        assert!(st.used_dependent_qmd);
        assert_eq!(st.min_ns, 1000);
        assert_eq!(st.max_ns, 3000);
        assert_eq!(st.p50_ns, 2000);
        assert_eq!(st.total_span_ns, 10_000);

        // Causality violation (overlap) MUST error!
        let bad = vec![(1000, 2000), (1900, 2500)];
        assert!(InterKernelGapStats::from_stamps(&bad, false).is_err());
    }

    #[test]
    fn test_inline_o1_dependent_qmd_matches_dag_all_729_patterns() {
        let kinds = [
            ReplayStepKind::Op { wait_before: false },
            ReplayStepKind::Op { wait_before: true },
            ReplayStepKind::Sync,
        ];
        let mut steps = [ReplayStepKind::Sync; 6];
        for mut code in 0..729usize {
            for s in &mut steps {
                *s = kinds[code % 3];
                code /= 3;
            }
            let ref_links = compute_dependent_qmd_chains(&steps);
            let mut op_i = 0usize;
            for pos in 0..6 {
                if matches!(steps[pos], ReplayStepKind::Op { .. }) {
                    let expected = ref_links[op_i].is_some();
                    let got = step_kind_can_chain_next(&steps, pos);
                    assert_eq!(got, expected, "mismatch at pos={pos} for steps={steps:?}");
                    op_i += 1;
                }
            }
        }
    }

    #[test]
    fn test_blackwell_card_and_driver_detection() {
        let rtx5080 = CardSummary {
            index: 0,
            minor: 0,
            gpu_id: 0x100,
            vendor_id: 0x10DE,
            device_id: 0x2C02,
            pci_bus: 1,
            pci_slot: 0,
            fb_mib: 16384,
        };
        assert!(rtx5080.is_blackwell());
        assert!(!rtx5080.is_volta());
        assert_eq!(rtx5080.arch_kind(), Some(GpuArchKind::BlackwellSm120));
        assert!(rtx5080.arch_label().contains("RTX 5080"));

        let v100 = CardSummary { device_id: 0x1DF6, ..rtx5080.clone() };
        assert!(v100.is_volta());
        assert!(!v100.is_blackwell());
        assert_eq!(v100.arch_kind(), Some(GpuArchKind::VoltaSm70));

        // Datacenter Blackwell B100/B200/GB200 (sm_100a) must NOT be routed to sm_120a.
        let b200 = CardSummary { device_id: 0x2901, ..rtx5080.clone() };
        assert!(!b200.is_blackwell());
        assert!(!b200.is_volta());
        assert_eq!(b200.arch_kind(), None);
        assert!(b200.arch_label().contains("sm_100a"));

        assert_eq!(
            parse_nv_driver_major("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  620.85.02  Release Build"),
            Some(620)
        );
        assert_eq!(
            parse_nv_driver_major("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.95.05  Tue Sep 23"),
            Some(580)
        );
    }

    #[test]
    fn test_maxwell_sm50_sm52_classification_and_host_ar_default() {
        let mk = |device_id: u16, fb_mib: u64| CardSummary {
            index: 0,
            minor: 0,
            gpu_id: 0x300,
            vendor_id: 0x10DE,
            device_id,
            pci_bus: 1,
            pci_slot: 0,
            fb_mib,
        };

        // sm_52: Tesla M40 24GB, Tesla M60, Tesla M4, GTX TITAN X Maxwell, GTX 980 Ti/980/970/960/950
        let m40 = mk(0x17FD, 24576);
        assert!(m40.is_maxwell_sm52());
        assert!(m40.is_maxwell());
        assert!(m40.is_maxwell_or_pascal());
        assert!(!m40.is_pascal());
        assert_eq!(m40.arch_family(), Some(GpuArchFamily::MaxwellSm52));
        assert_eq!(m40.arch_kind(), None); // must NOT lie as Pascal!
        assert_eq!(m40.compute_capability(), Some((5, 2)));
        assert!(!m40.supports_bar1_p2p_hint()); // automatic pinned Host-AR for multi-GPU Maxwell!
        assert_eq!(m40.estimated_mem_bw_gbs(), 288.0);
        assert!(m40.arch_label().contains("M40"));

        for &(id, tag) in &[
            (0x13F2, "M60"),
            (0x1431, "M4"),
            (0x17C2, "TITAN X"),
            (0x17C8, "980 Ti"),
            (0x13C0, "980"),
            (0x13C2, "970"),
            (0x1401, "960"),
            (0x1402, "950"),
        ] {
            let c = mk(id, 6144);
            assert!(c.is_maxwell_sm52(), "{tag} must be sm_52");
            assert_eq!(c.compute_capability(), Some((5, 2)));
            assert!(!c.supports_bar1_p2p_hint(), "{tag} must default to Host-AR");
            assert!(c.arch_label().contains(tag), "label {} missing {tag}", c.arch_label());
        }

        // sm_50: GTX 750 Ti / 750, Quadro K1200 / K2200 / M2000M, Tesla M10
        for &(id, tag) in &[
            (0x1380, "750 Ti"),
            (0x1381, "750"),
            (0x13BC, "K1200"),
            (0x13BA, "K2200"),
            (0x13B0, "M2000M"),
            (0x13BD, "M10"),
        ] {
            let c = mk(id, 4096);
            assert!(c.is_maxwell_sm50(), "{tag} must be sm_50");
            assert!(c.is_maxwell());
            assert_eq!(c.arch_family(), Some(GpuArchFamily::MaxwellSm50));
            assert_eq!(c.compute_capability(), Some((5, 0)));
            assert!(!c.supports_bar1_p2p_hint(), "{tag} must default to Host-AR");
            assert!(c.arch_label().contains(tag), "label {} missing {tag}", c.arch_label());
        }

        // Verify Maxwell 0xB06F / Pascal 0xC06F semaphore encoding order matches clb06f.h
        let mut pb = Vec::new();
        push_host_sem_release_arch(true, &mut pb, 0x12_3456_7890, 42, true, false);
        assert_eq!(pb[1], 0x12);
        assert_eq!(pb[2], 0x3456_7890);
        assert_eq!(pb[3], 42);
        assert_eq!(pb[4], 0x2);

        // Verify NVB06F_MEM_OP_C (0x0030) encoding differs from Volta MEM_OP_A (0x0028)
        let mut mpb = Vec::new();
        push_mthd(&mut mpb, 0, NVB06F_MEM_OP_C, &[0, 5u32 << 27]);
        assert_eq!(mpb.len(), 3);
        assert_eq!(mpb[0] & 0x1FFF, 0x0030 >> 2);
        assert_eq!(mpb[2], 5u32 << 27);
    }

    #[test]
    fn test_pascal_sm60_sm61_and_mining_card_classification() {
        let mk = |device_id: u16, fb_mib: u64| CardSummary {
            index: 0,
            minor: 0,
            gpu_id: 0x200,
            vendor_id: 0x10DE,
            device_id,
            pci_bus: 1,
            pci_slot: 0,
            fb_mib,
        };

        // sm_60 GP100 (Tesla P100)
        let p100 = mk(0x15F8, 16384);
        assert!(p100.is_pascal_sm60());
        assert!(!p100.is_pascal_sm61());
        assert!(p100.is_pascal());
        assert_eq!(p100.arch_kind(), Some(GpuArchKind::PascalSm60));
        assert_eq!(p100.compute_capability(), Some((6, 0)));
        assert!(!p100.is_headless_mining_card());
        assert!(p100.supports_bar1_p2p_hint());
        assert!(p100.arch_label().contains("P100"));

        // sm_61 consumer GTX 1070 (Ivan's live test card!)
        let gtx1070 = mk(0x1B81, 8192);
        assert!(gtx1070.is_pascal_sm61());
        assert!(gtx1070.is_pascal());
        assert_eq!(gtx1070.arch_kind(), Some(GpuArchKind::PascalSm61));
        assert_eq!(gtx1070.compute_capability(), Some((6, 1)));
        assert!(!gtx1070.is_headless_mining_card());
        assert!(!gtx1070.supports_bar1_p2p_hint());
        assert!(gtx1070.arch_label().contains("GTX 1070"));

        // sm_61 datacenter Tesla P40 & P4
        let p40 = mk(0x1B38, 24576);
        assert_eq!(p40.compute_capability(), Some((6, 1)));
        assert!(p40.supports_bar1_p2p_hint());
        assert!(p40.arch_label().contains("P40"));

        let p4 = mk(0x1BB3, 8192);
        assert_eq!(p4.compute_capability(), Some((6, 1)));
        assert!(p4.supports_bar1_p2p_hint());

        // sm_61 headless mining cards (P102-100, P104-100, P106-100, P106-090)
        for &(id, tag) in &[
            (0x1B07, "P102-100"),
            (0x1B87, "P104-100"),
            (0x1C07, "P106-100"),
            (0x1C09, "P106-090"),
        ] {
            let m = mk(id, 8192);
            assert!(m.is_pascal_sm61(), "{tag} must be sm_61");
            assert_eq!(m.compute_capability(), Some((6, 1)));
            assert!(m.is_headless_mining_card(), "{tag} must be classified as mining card");
            assert!(!m.supports_bar1_p2p_hint(), "{tag} must default to non-BAR1 Host-AR");
            assert!(m.arch_label().contains(tag));
        }

        // Verify Pascal 0xC06F semaphore encoding order (HI at 0x10, LO at 0x14, VAL at 0x18, OP at 0x1C)
        let mut pb = Vec::new();
        push_host_sem_release_arch(true, &mut pb, 0x12_3456_7890, 42, true, false);
        assert_eq!(pb.len(), 5);
        assert_eq!(pb[1], 0x12); // SEMAPHOREA = HI
        assert_eq!(pb[2], 0x3456_7890); // SEMAPHOREB = LO
        assert_eq!(pb[3], 42); // SEMAPHOREC = PAYLOAD
        assert_eq!(pb[4], 0x2); // SEMAPHORED = RELEASE | WFI_EN(0) | 16BYTE(0)
    }

    #[test]
    fn test_turing_sm75_pci_ids_and_cmp90hx_exclusion() {
        let mk = |device_id: u16, fb_mib: u64| CardSummary {
            index: 0,
            minor: 0,
            gpu_id: 0x300,
            vendor_id: 0x10DE,
            device_id,
            pci_bus: 1,
            pci_slot: 0,
            fb_mib,
        };
        for &(id, fb, tag, bar1, mining) in &[
            (0x1EB8, 16384, "Tesla T4", true, false),
            (0x1E04, 11264, "RTX 2080 Ti", false, false),
            (0x1E07, 22528, "RTX 2080 Ti", false, false), // 22 GB mod keeps 0x1E04/0x1E07
            (0x1F08, 6144, "RTX 2060", false, false),
            (0x1F03, 12288, "RTX 2060 12GB", false, false),
            (0x1F02, 8192, "RTX 2070", false, false),
            (0x1E87, 8192, "RTX 2080", false, false),
            (0x1EB1, 8192, "Quadro RTX 4000", true, false),
            (0x1EB0, 16384, "Quadro RTX 5000", true, false),
            (0x1E30, 49152, "Quadro RTX 6000/8000", true, false),
            (0x1E02, 24576, "TITAN RTX", true, false),
            (0x2189, 6144, "CMP 30HX", false, true),
            (0x1F0B, 8192, "CMP 40HX", false, true),
            (0x1E09, 10240, "CMP 50HX", false, true),
        ] {
            let c = mk(id, fb);
            assert!(c.is_turing(), "{tag} (0x{id:04x}) must be Turing sm_75");
            assert_eq!(c.arch_family(), Some(GpuArchFamily::TuringSm75));
            assert_eq!(c.arch_kind(), None, "legacy 4-arch kind must exclude Turing");
            assert_eq!(c.compute_capability(), Some((7, 5)));
            assert_eq!(c.supports_bar1_p2p_hint(), bar1, "{tag} bar1 hint mismatch");
            assert_eq!(c.is_headless_mining_card(), mining, "{tag} mining flag mismatch");
            assert!(c.arch_label().contains(tag), "label {} missing {tag}", c.arch_label());
        }
        // CMP 90HX (0x220D) is Ampere GA102 (sm_86), MUST NOT be classified as Turing sm_75!
        let cmp90 = mk(0x220D, 10240);
        assert!(!cmp90.is_turing());
        assert_eq!(cmp90.arch_family(), Some(GpuArchFamily::AmpereSm86));
        assert!(cmp90.arch_label().contains("sm_86"));
    }

    #[test]
    fn test_ada_sm89_pci_id_and_p2p_classification() {
        let mk = |device_id: u16, fb_mib: u64| CardSummary {
            index: 0,
            minor: 0,
            gpu_id: 0x300,
            vendor_id: 0x10DE,
            device_id,
            pci_bus: 2,
            pci_slot: 0,
            fb_mib,
        };

        let rtx4090 = mk(0x2684, 24576);
        assert!(rtx4090.is_ada());
        assert!(!rtx4090.is_blackwell());
        assert!(!rtx4090.is_pascal());
        assert_eq!(rtx4090.arch_family(), Some(GpuArchFamily::AdaSm89));
        assert_eq!(rtx4090.arch_kind(), None); // legacy projection untouched for qwen35_engine.rs
        assert_eq!(rtx4090.compute_capability(), Some((8, 9)));
        assert!(!rtx4090.supports_bar1_p2p_hint());
        assert!(rtx4090.arch_label().contains("4090"));

        let rtx4060 = mk(0x2882, 8192);
        assert!(rtx4060.is_ada());
        assert_eq!(rtx4060.compute_capability(), Some((8, 9)));
        assert!(!rtx4060.supports_bar1_p2p_hint());
        assert!(rtx4060.arch_label().contains("4060"));

        let l40s = mk(0x26B9, 49152);
        assert!(l40s.is_ada());
        assert!(l40s.supports_bar1_p2p_hint());
        assert!(l40s.arch_label().contains("L40S"));

        let l4 = mk(0x27B8, 24576);
        assert!(l4.is_ada());
        assert!(l4.supports_bar1_p2p_hint());
        assert!(l4.arch_label().contains("L4"));

        let rtx6000 = mk(0x26B1, 49152);
        assert!(rtx6000.is_ada());
        assert!(rtx6000.supports_bar1_p2p_hint());
        assert!(rtx6000.arch_label().contains("6000 Ada"));

        assert_eq!(sm_version_to_qmd_sass_version(0x809), 0x89);
    }

    #[test]
    fn test_refresh_fb_mib_handles_non_rebar_and_rebar_apertures() {
        // Non-ReBAR GTX 1070: BAR1=256 MiB, RM reports 8112 MiB
        assert_eq!(refresh_fb_mib_from_rm(256, 8112 * 1024 * 1024), 8112);
        // ReBAR NVIDIA L4 (sm_89): BAR1=32768 MiB, RM reports 23034 MiB
        assert_eq!(refresh_fb_mib_from_rm(32768, 23034 * 1024 * 1024), 23034);
        // RTX A4000 / V100S / RTX 5090 RM values replace BAR1 nominal size
        assert_eq!(refresh_fb_mib_from_rm(16384, 16110 * 1024 * 1024), 16110);
        assert_eq!(refresh_fb_mib_from_rm(32768, 32501 * 1024 * 1024), 32501);
        // Zero RM reply preserves card.fb_mib
        assert_eq!(refresh_fb_mib_from_rm(32768, 0), 32768);
        // Fallback helper prefers heap_total, then ram_total (never clamped up to BAR1), then card.fb_mib
        let mib = 1024 * 1024;
        assert_eq!(resolve_rm_vram_total_bytes(23034 * mib, 24576 * mib, 32768), 23034 * mib);
        assert_eq!(resolve_rm_vram_total_bytes(0, 23034 * mib, 32768), 23034 * mib);
        assert_eq!(resolve_rm_vram_total_bytes(0, 0, 32768), 32768 * mib);
    }

    #[test]
    fn test_refresh_fb_mib_handles_a100_rebar_and_non_rebar() {
        let mib = 1024 * 1024;
        // ReBAR A100-PCIe-80GB: BAR1 aperture is 131072 MiB, RM reports ~81920 MiB HBM2e.
        assert_eq!(refresh_fb_mib_from_rm(131072, 81920 * mib), 81920);
        // Non-ReBAR GTX 1070: BAR1 is 256 MiB, RM reports 8112 MiB GDDR5.
        assert_eq!(refresh_fb_mib_from_rm(256, 8112 * mib), 8112);
        // Zero RM reply preserves card.fb_mib.
        assert_eq!(refresh_fb_mib_from_rm(131072, 0), 131072);
        // Never clamp ram_total up to the power-of-two BAR1 aperture when heap_total == 0.
        assert_eq!(resolve_rm_vram_total_bytes(81920 * mib, 81920 * mib, 131072), 81920 * mib);
        assert_eq!(resolve_rm_vram_total_bytes(0, 81920 * mib, 131072), 81920 * mib);
        assert_eq!(resolve_rm_vram_total_bytes(0, 0, 131072), 131072 * mib);
    }
}

#[inline]
fn resolve_rm_vram_total_bytes(heap_total: u64, ram_total: u64, fallback_fb_mib: u64) -> u64 {
    if heap_total > 0 {
        heap_total
    } else if ram_total > 0 {
        ram_total
    } else {
        fallback_fb_mib * 1024 * 1024
    }
}

#[inline]
fn refresh_fb_mib_from_rm(card_fb_mib: u64, rm_total_bytes: u64) -> u64 {
    let real_mib = rm_total_bytes / (1024 * 1024);
    if real_mib > 0 {
        real_mib
    } else {
        card_fb_mib
    }
}
