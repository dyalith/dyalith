use std::hint::spin_loop;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use dyalith_exact_moe::exact_moe::{f32_to_bf16_rne, BinnedAcc16, BinnedAcc32, ExactDyadicSum};
use dyalith_hal_nvrm::volta_dev::{P2pCapsInfo, PeerSysmemHandle, PeerVramHandle, VoltaDevice};

use super::numa_store::NumaExpertStore2Bit;

// ============================================================================
// Lock-Free Spin Barrier + One-Shot Zero-NCCL Direct-Sysmem AllReduce Hub
// ============================================================================

/// Zero-syscall spin barrier for `N <= 4` NUMA-pinned Volta worker threads (`~0.3 µs`).
pub struct SpinBarrier {
    n: usize,
    arrived: AtomicUsize,
    generation: AtomicU64,
}

impl SpinBarrier {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            arrived: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn wait(&self) {
        if self.n <= 1 {
            return;
        }
        let gen = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.arrived.store(0, Ordering::Release);
            self.generation.store(gen + 1, Ordering::Release);
        } else {
            while self.generation.load(Ordering::Acquire) == gen {
                spin_loop();
            }
        }
    }
}

/// Zero-CUDA PCIe BAR1 P2P AllReduce operating mode for `tp == 4` decode (`M ∈ 2..=32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pArMode {
    /// Classic pinned-sysmem CPU AVX-512 `AllReduceHub` (universal fallback).
    Off,
    /// Intra-socket BAR1 P2P (`0<->1`, `2<->3`) + 2-socket leader CPU AVX-512 cross-socket + P2P broadcast back.
    IntraSocket,
    /// Pure 4-GPU Zero-CPU One-Shot BAR1 P2P (`push3 + SysMembar + PBDMA SemRelease/SemAcquireGeq + bit-exact reduce4`).
    Full4Gpu,
}

impl P2pArMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::IntraSocket => "intra-socket-p2p",
            Self::Full4Gpu => "full-4gpu-p2p",
        }
    }
}

/// Resolve `VOLTA_P2P_AR` preference (`off` | `intra` | `full` | `auto`) against verified hardware P2P capability.
pub fn resolve_p2p_ar_mode(pref: &str, intra_ok: bool, full_ok: bool) -> P2pArMode {
    match pref.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => P2pArMode::Off,
        "intra" | "2" => if intra_ok { P2pArMode::IntraSocket } else { P2pArMode::Off },
        "full" | "4" => if full_ok { P2pArMode::Full4Gpu } else { P2pArMode::Off },
        _ => {
            // `auto` (default): use Full4Gpu when all 6 pairs work, else IntraSocket when (0<->1, 2<->3) work!
            if full_ok {
                P2pArMode::Full4Gpu
            } else if intra_ok {
                P2pArMode::IntraSocket
            } else {
                P2pArMode::Off
            }
        }
    }
}

/// Per-rank P2P BAR1 UVA mesh handles for Zero-CPU BF16 AllReduce (`14 MiB` total VRAM/GPU, 2 MiB huge pages).
pub struct P2pMesh {
    pub mode: P2pArMode,
    pub src_va: u64,
    pub out_va: u64,
    /// `rx_vas[dst_rank][src_rank]` = base VA of `dst_rank`'s 2 MiB RX slab (`4 × 512 KiB` ping-pong slots!).
    pub rx_vas: [[u64; 4]; 4],
    /// `sig_vas[dst_rank]` = base VA of `dst_rank`'s 2 MiB hardware semaphore slab (`from_rank * 16 B`!).
    pub sig_vas: [u64; 4],
    /// `out_vas[rank]` = base VA of `rank`'s 2 MiB `out` slab (for IntraSocket leader P2P broadcast back!).
    pub out_vas: [u64; 4],
    pub epoch: u32,
}

#[derive(Default)]
struct P2pSetupBoard {
    uuids: [[u8; 16]; 4],
    rx_handles: [[Option<PeerVramHandle>; 4]; 4],
    sig_handles: [Option<PeerVramHandle>; 4],
    out_handles: [Option<PeerVramHandle>; 4],
    pair_ok: [[bool; 4]; 4],
}

// ============================================================================
// PR #36 Pillar 1 & 2: GPU-Resident Zero-Host AllReduce + CPU-as-5th-Rank Mesh
// ============================================================================

pub const GPU_AR_ATTN_SLOTS: usize = 8;
pub const GPU_AR_ATTN_SLOT_BYTES: usize = 768 * 1024; // covers M <= 32 * 5120 * 4 = 655,360 B (BF16 & F32!)
pub const GPU_AR_MOE_SLOTS: usize = 4;
pub const GPU_AR_MOE_B16_SLOT_BYTES: usize = 3 * 1024 * 1024; // covers M <= 32 * 5120 * 16 = 2,621,440 B!
pub const GPU_AR_MOE_BFP_WORDS_OFF: usize = 0;
pub const GPU_AR_MOE_BFP_EXPS_OFF: usize = 640 * 1024; // covers M <= 32 * 5120 * 4 = 655,360 B!
pub const GPU_AR_MOE_BFP_SLOT_BYTES: usize = 768 * 1024; // words (640 KiB) + exps (8 KiB) + align!
pub const GPU_AR_MOE_FB_SLOT_BYTES: usize = 256 * 1024;       // covers M <= 32 * 5120 = 163,840 B!
pub const GPU_AR_MOE_OUT_SLOT_BYTES: usize = 768 * 1024;      // covers M <= 32 * 5120 * 4 = 655,360 B!

pub const GPU_AR_SIG_ATTN_OFF: u64 = 0;
pub const GPU_AR_SIG_MOE_GPU_OFF: u64 = 16;
pub const GPU_AR_SIG_MOE_CPU_OFF: u64 = 32;
pub const GPU_AR_SIG_MOE_CPU_MASK_OFF: u64 = 48;
pub const GPU_AR_SIG_MOE_STAGE1_OFF: u64 = 64;
pub const GPU_AR_SIG_MOE_BCAST_OFF: u64 = 80;

/// Volta `NVC36F` circular signed-difference `ACQ_CIRC_GEQ` semantics (`u32::MAX -> 0 -> 1` wrap-safe!).
#[inline]
pub const fn sem_geq_circ(cur: u32, target: u32) -> bool {
    cur.wrapping_sub(target) < 0x8000_0000
}

/// Active transport backing the PR #36 GPU-Resident Zero-Host AllReduce mesh (`VOLTA_GPU_AR=1|0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuArTransport {
    /// Disabled (`VOLTA_GPU_AR=0` or peer sysmem GMMU mapping unavailable) -> classic host `AllReduceHub`.
    Off,
    /// Shared NUMA-local zero-copy pinned `NV1_MEMORY_SYSTEM` mapped at shared `< 40-bit` UVA on all 4 GPUs.
    ZeroCopySysmem,
    /// Intra-socket `NODE` RM Mailbox/BAR1 P2P (`0<->1`, `2<->3` ONLY) + shared NUMA sysmem across UPI!
    NodeP2pPlusSysmem,
}

impl GpuArTransport {
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::ZeroCopySysmem => "zero-copy-sysmem",
            Self::NodeP2pPlusSysmem => "node-p2p+sysmem",
        }
    }
}

/// Resolve `VOLTA_GPU_AR` (`1`/`auto`/`on` default ON; `0`/`off` opt-out; `sysmem`; `p2p`) against verified hardware.
pub fn resolve_gpu_ar_transport(pref: &str, sysmem_mesh_ok: bool, node_p2p_ok: bool) -> GpuArTransport {
    match pref.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => GpuArTransport::Off,
        "sysmem" => {
            if sysmem_mesh_ok {
                GpuArTransport::ZeroCopySysmem
            } else {
                GpuArTransport::Off
            }
        }
        "p2p" | "node-p2p" => {
            if sysmem_mesh_ok && node_p2p_ok {
                GpuArTransport::NodeP2pPlusSysmem
            } else if sysmem_mesh_ok {
                GpuArTransport::ZeroCopySysmem
            } else {
                GpuArTransport::Off
            }
        }
        _ => {
            if !sysmem_mesh_ok {
                GpuArTransport::Off
            } else if node_p2p_ok {
                GpuArTransport::NodeP2pPlusSysmem
            } else {
                GpuArTransport::ZeroCopySysmem
            }
        }
    }
}

/// Per-rank handles for PR #36 GPU-Resident Zero-Host AllReduce + CPU-as-5th-Rank Cold-MoE Folding!
/// All buffers live at `< 40-bit` shared UVA mapped across all 4 GPUs' GMMUs via `UVM_MAP_EXTERNAL_ALLOCATION`.
pub struct GpuResidentArMesh {
    pub rank: usize,
    pub numa_node: usize,
    pub transport: GpuArTransport,
    /// Shared `< 40-bit` UVA bases of all 4 ranks' Attention ring slabs (`8 × 768 KiB` each).
    pub attn_src_vas: [u64; 4],
    /// Optional intra-socket `NODE` peer VRAM RX slab (`GPU 0<->1`, `2<->3` ONLY when `NodeP2pPlusSysmem`).
    pub node_p2p_rx_vas: [u64; 4],
    /// Shared `< 40-bit` UVA bases of all 4 ranks' GPU MoE `BinnedAcc16` ring slabs (`4 × 3 MiB` each).
    pub moe_gpu_b16_vas: [u64; 4],
    /// Shared `< 40-bit` UVA bases of all 4 ranks' CPU-5th-rank `BinnedAcc16` ring slabs (`4 × 3 MiB` each).
    pub moe_cpu_b16_vas: [u64; 4],
    /// Shared `< 40-bit` UVA bases of all 4 ranks' 4 KiB hardware semaphore slabs.
    pub sig_vas: [u64; 4],
    /// Shared `< 40-bit` UVA bases of Socket 0 (`R1`) and Socket 1 (`R3`) Stage 1 `BinnedAcc16` slabs (`4 × 3 MiB`).
    pub node_pre_vas: [u64; 2],
    /// Shared `< 40-bit` UVA bases of Socket 0 & Socket 1 Stage 1 `u8` fallback flag slabs (`4 × 256 KiB`).
    pub node_fb_vas: [u64; 2],
    /// Shared `< 40-bit` UVA bases of Socket 0 & Socket 1 final reduced `BF16`/`F32` slabs (`4 × 768 KiB`).
    pub node_out_vas: [u64; 2],
    /// Shared `< 40-bit` UVA bases of pre-populated 96-byte Stage 2 raw-stream fallback descriptors (`4 × 256 B`).
    pub raw_desc_vas: [u64; 2],
    /// PR #44 Pillar 1: Shared `< 40-bit` UVA bases of `4 B/elem` `Bfp64I32` slabs (`words` + `exps`) & 128-byte descriptors!
    pub moe_gpu_bfp_vas: [u64; 4],
    pub moe_cpu_bfp_vas: [u64; 4],
    pub node_pre_bfp_vas: [u64; 2],
    pub bfp_desc_vas: [u64; 2],
    /// Local CPU pointers into THIS rank's pinned NUMA-local `moe_cpu_b16`, `moe_cpu_bfp` & `sig_buf`!
    moe_cpu_b16_cpu: *mut u8,
    moe_cpu_bfp_cpu: *mut u8,
    sig_cpu: *mut u8,
    /// Monotonic circular wrap-safe sequence counters (`u32::MAX -> 0 -> 1`).
    pub attn_seq: u32,
    pub moe_seq: u32,
    /// RM `GET_P2P_CAPS_V2` probe results for intra-socket `NODE` pairs (`0<->1`, `2<->3`).
    pub node_p2p_caps: [Option<P2pCapsInfo>; 2],
}

unsafe impl Send for GpuResidentArMesh {}

impl GpuResidentArMesh {
    /// Advance Attention sequence counter and return `(seq, ring_slot)` (`0..8`, wrap-safe!).
    #[inline]
    pub fn next_attn_epoch(&mut self) -> (u32, usize) {
        self.attn_seq = self.attn_seq.wrapping_add(1);
        let slot = (self.attn_seq as usize) & (GPU_AR_ATTN_SLOTS - 1);
        (self.attn_seq, slot)
    }

    /// Advance MoE sequence counter and return `(seq, ring_slot)` (`0..4`, wrap-safe!).
    #[inline]
    pub fn next_moe_epoch(&mut self) -> (u32, usize) {
        self.moe_seq = self.moe_seq.wrapping_add(1);
        let slot = (self.moe_seq as usize) & (GPU_AR_MOE_SLOTS - 1);
        (self.moe_seq, slot)
    }

    #[inline]
    pub fn attn_src_va(&self, rank: usize, slot: usize) -> u64 {
        self.attn_src_vas[rank] + (slot * GPU_AR_ATTN_SLOT_BYTES) as u64
    }

    #[inline]
    pub fn moe_gpu_va(&self, rank: usize, slot: usize) -> u64 {
        self.moe_gpu_b16_vas[rank] + (slot * GPU_AR_MOE_B16_SLOT_BYTES) as u64
    }

    #[inline]
    pub fn moe_cpu_va(&self, rank: usize, slot: usize) -> u64 {
        self.moe_cpu_b16_vas[rank] + (slot * GPU_AR_MOE_B16_SLOT_BYTES) as u64
    }

    #[inline]
    pub fn node_pre_va(&self, node: usize, slot: usize) -> u64 {
        self.node_pre_vas[node & 1] + (slot * GPU_AR_MOE_B16_SLOT_BYTES) as u64
    }

    #[inline]
    pub fn node_fb_va(&self, node: usize, slot: usize) -> u64 {
        self.node_fb_vas[node & 1] + (slot * GPU_AR_MOE_FB_SLOT_BYTES) as u64
    }

    #[inline]
    pub fn node_out_va(&self, node: usize, slot: usize) -> u64 {
        self.node_out_vas[node & 1] + (slot * GPU_AR_MOE_OUT_SLOT_BYTES) as u64
    }

    #[inline]
    pub fn raw_desc_va(&self, node: usize, slot: usize) -> u64 {
        self.raw_desc_vas[node & 1] + (slot * 256) as u64
    }

    #[inline]
    pub fn moe_gpu_bfp_words_va(&self, rank: usize, slot: usize) -> u64 {
        self.moe_gpu_bfp_vas[rank] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as u64
    }

    #[inline]
    pub fn moe_gpu_bfp_exps_va(&self, rank: usize, slot: usize) -> u64 {
        self.moe_gpu_bfp_vas[rank] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as u64
    }

    #[inline]
    pub fn moe_cpu_bfp_words_va(&self, rank: usize, slot: usize) -> u64 {
        self.moe_cpu_bfp_vas[rank] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as u64
    }

    #[inline]
    pub fn moe_cpu_bfp_exps_va(&self, rank: usize, slot: usize) -> u64 {
        self.moe_cpu_bfp_vas[rank] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as u64
    }

    #[inline]
    pub fn node_pre_bfp_words_va(&self, node: usize, slot: usize) -> u64 {
        self.node_pre_bfp_vas[node & 1] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as u64
    }

    #[inline]
    pub fn node_pre_bfp_exps_va(&self, node: usize, slot: usize) -> u64 {
        self.node_pre_bfp_vas[node & 1] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as u64
    }

    #[inline]
    pub fn bfp_desc_va(&self, node: usize, slot: usize) -> u64 {
        self.bfp_desc_vas[node & 1] + (slot * 256) as u64
    }

    /// PR #44 Pillar 1: Encode active tokens of THIS rank's `moe_cpu_b16[slot]` into NUMA-local
    /// pinned `4 B/elem` `Bfp64I32` (`moe_cpu_bfp[slot]`) and publish `MOE_CPU_SIG = seq` (`Release` ordered!).
    pub fn encode_and_publish_cpu_cold_bfp64(
        &mut self,
        slot: usize,
        seq: u32,
        m: usize,
        hidden_dim: usize,
        tok_mask: u32,
    ) {
        debug_assert!(slot < GPU_AR_MOE_SLOTS);
        debug_assert_eq!(hidden_dim % dyalith_exact_moe::compact_i64_ar::BFP64_BLOCK_LEN, 0);
        if tok_mask != 0 {
            let blks_per_tok = hidden_dim / dyalith_exact_moe::compact_i64_ar::BFP64_BLOCK_LEN;
            unsafe {
                let src_base = self.moe_cpu_b16_cpu.add(slot * GPU_AR_MOE_B16_SLOT_BYTES) as *const BinnedAcc16;
                let dst_w_base = self.moe_cpu_bfp_cpu
                    .add(slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as *mut u32;
                let dst_e_base = self.moe_cpu_bfp_cpu
                    .add(slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as *mut i16;
                for mi in 0..m {
                    if ((tok_mask >> mi) & 1) == 0 {
                        continue;
                    }
                    let s_sl = std::slice::from_raw_parts(src_base.add(mi * hidden_dim), hidden_dim);
                    let w_sl = std::slice::from_raw_parts_mut(dst_w_base.add(mi * hidden_dim), hidden_dim);
                    let e_sl = std::slice::from_raw_parts_mut(dst_e_base.add(mi * blks_per_tok), blks_per_tok);
                    dyalith_exact_moe::compact_i64_ar::encode_binned16_slice_to_bfp64_soa(s_sl, w_sl, e_sl);
                }
            }
        }
        self.publish_cpu_cold_ready(seq, tok_mask);
    }

    #[inline]
    pub fn sig_va(&self, rank: usize, byte_off: u64) -> u64 {
        self.sig_vas[rank] + byte_off
    }

    /// Direct zero-copy mutable slice into THIS rank's NUMA-local pinned `moe_cpu_b16[slot]`!
    /// Xeon AVX-512 writes cold-MoE `BinnedAcc16` results directly here (ZERO H2D copy!).
    #[inline]
    pub fn moe_cpu_slice_mut(&mut self, slot: usize, len: usize) -> &mut [BinnedAcc16] {
        debug_assert!(slot < GPU_AR_MOE_SLOTS);
        debug_assert!(len * std::mem::size_of::<BinnedAcc16>() <= GPU_AR_MOE_B16_SLOT_BYTES);
        unsafe {
            let p = self.moe_cpu_b16_cpu.add(slot * GPU_AR_MOE_B16_SLOT_BYTES) as *mut BinnedAcc16;
            std::slice::from_raw_parts_mut(p, len)
        }
    }

    /// Release THIS rank's CPU-5th-rank cold-MoE partial (`tok_mask` + `MOE_CPU_SIG = seq`) directly
    /// to Volta's PBDMA `SemAcquireGeq` (`0` DMA, `0` host barrier, `Release` ordered!).
    #[inline]
    pub fn publish_cpu_cold_ready(&self, seq: u32, tok_mask: u32) {
        unsafe {
            let mask_p = self.sig_cpu.add(GPU_AR_SIG_MOE_CPU_MASK_OFF as usize) as *mut u32;
            let sig_p = self.sig_cpu.add(GPU_AR_SIG_MOE_CPU_OFF as usize) as *mut u32;
            ptr::write_volatile(mask_p, tok_mask);
            std::sync::atomic::fence(Ordering::Release);
            ptr::write_volatile(sig_p, seq);
        }
    }

    /// Wait for THIS rank's GPU MoE `BinnedAcc16` write to finish (`MOE_GPU_SIG >= seq`).
    /// Only needed when releasing a pinned `PreemptibleStagingRing` VRAM slot!
    pub fn wait_moe_gpu_sig(&self, seq: u32) -> Result<(), String> {
        let p = unsafe { self.sig_cpu.add(GPU_AR_SIG_MOE_GPU_OFF as usize) as *const u32 };
        let t0 = std::time::Instant::now();
        loop {
            let v = unsafe { ptr::read_volatile(p) };
            if sem_geq_circ(v, seq) {
                std::sync::atomic::fence(Ordering::Acquire);
                return Ok(());
            }
            if t0.elapsed().as_secs() >= 15 {
                return Err(format!(
                    "GpuResidentArMesh R{} wait_moe_gpu_sig timeout (got={v}, want={seq})",
                    self.rank
                ));
            }
            spin_loop();
        }
    }
}

#[derive(Default)]
struct GpuArSetupBoard {
    gpu_ids: [u32; 4],
    h_subdevices: [u32; 4],
    numa_nodes: [usize; 4],
    attn_handles: [Option<PeerSysmemHandle>; 4],
    moe_gpu_handles: [Option<PeerSysmemHandle>; 4],
    moe_cpu_handles: [Option<PeerSysmemHandle>; 4],
    sig_handles: [Option<PeerSysmemHandle>; 4],
    node_pre_handles: [Option<PeerSysmemHandle>; 2],
    node_fb_handles: [Option<PeerSysmemHandle>; 2],
    node_out_handles: [Option<PeerSysmemHandle>; 2],
    raw_desc_handles: [Option<PeerSysmemHandle>; 2],
    moe_gpu_bfp_handles: [Option<PeerSysmemHandle>; 4],
    moe_cpu_bfp_handles: [Option<PeerSysmemHandle>; 4],
    node_pre_bfp_handles: [Option<PeerSysmemHandle>; 2],
    bfp_desc_handles: [Option<PeerSysmemHandle>; 2],
    node_p2p_caps: [Option<P2pCapsInfo>; 2],
    node_p2p_rx_handles: [Option<PeerVramHandle>; 4],
    node_p2p_ok: [bool; 2],
    rank_map_ok: [bool; 4],
}

/// Per-call MoE AllReduce timing + exact 4-rank barrier arrival attribution (answers who arrived last: GPU vs CPU cold!).
#[derive(Clone, Copy, Default)]
pub struct MoeArTiming {
    pub wait_gpu_us: f64,
    pub wait_cpu_us: f64,
    pub xfer_us: f64,
    /// Wait time (`max_arrive - arrive[r]`) in µs for each rank `r ∈ 0..4`.
    pub rank_wait_us: [f64; 4],
    pub laggard_rank: usize,
    pub laggard_was_cold: bool,
}

/// PR #35 Pillar 3B: Per-socket `SYS_mbind(MPOL_BIND, 1 << node)` + `MADV_HUGEPAGE` NUMA-pinned
/// `BinnedAcc16` pre-reduce slab + 1-bit exact-fallback byte table (`0` UPI writes, guaranteed local DDR4!).
struct SocketBinnedPreSlab {
    raw_ptr: *mut u8,
    raw_len: usize,
    pre_ptr: *mut BinnedAcc16,
    fb_ptr: *mut u8,
    cap_elems: usize,
    mbind_ok: bool,
    fallback_pre: Vec<BinnedAcc16>,
    fallback_fb: Vec<u8>,
}

unsafe impl Send for SocketBinnedPreSlab {}
unsafe impl Sync for SocketBinnedPreSlab {}

impl SocketBinnedPreSlab {
    fn allocate(node: usize, cap_elems: usize) -> Self {
        let cap_elems = (cap_elems.max(8) + 7) & !7;
        let pre_bytes = cap_elems * std::mem::size_of::<BinnedAcc16>();
        let pre_aligned = (pre_bytes + 4095) & !4095;
        let fb_bytes = cap_elems / 8;
        let total_bytes = ((pre_aligned + fb_bytes + 4095) & !4095).max(4096);

        #[cfg(target_os = "linux")]
        {
            const PROT_RW: i32 = 1 | 2;
            const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
            const MAP_FAILED: *mut u8 = !0usize as *mut u8;
            const MADV_HUGEPAGE: i32 = 14;
            const SYS_MBIND: i64 = 237;
            const MPOL_BIND: i32 = 2;
            const MPOL_MF_STRICT: u32 = 1;
            extern "C" {
                fn mmap(addr: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
                fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
                fn syscall(num: i64, ...) -> i64;
            }
            let raw_ptr = unsafe { mmap(ptr::null_mut(), total_bytes, PROT_RW, MAP_PRIVATE_ANON, -1, 0) };
            if raw_ptr != MAP_FAILED && !raw_ptr.is_null() {
                let mbind_ok = unsafe {
                    let _ = madvise(raw_ptr, total_bytes, MADV_HUGEPAGE);
                    let nodemask: u64 = 1u64 << (node.min(62));
                    let rc = syscall(
                        SYS_MBIND,
                        raw_ptr,
                        total_bytes,
                        MPOL_BIND,
                        &nodemask as *const u64,
                        64usize,
                        MPOL_MF_STRICT,
                    );
                    // Zero-fault pages directly on `node`'s local DDR4 controller!
                    ptr::write_bytes(raw_ptr, 0, total_bytes);
                    rc == 0
                };
                let pre_ptr = raw_ptr as *mut BinnedAcc16;
                let fb_ptr = unsafe { raw_ptr.add(pre_aligned) };
                return Self {
                    raw_ptr,
                    raw_len: total_bytes,
                    pre_ptr,
                    fb_ptr,
                    cap_elems,
                    mbind_ok,
                    fallback_pre: Vec::new(),
                    fallback_fb: Vec::new(),
                };
            }
        }
        let mut fallback_pre = vec![BinnedAcc16::ZERO; cap_elems];
        let mut fallback_fb = vec![0u8; fb_bytes];
        let pre_ptr = fallback_pre.as_mut_ptr();
        let fb_ptr = fallback_fb.as_mut_ptr();
        Self {
            raw_ptr: ptr::null_mut(),
            raw_len: 0,
            pre_ptr,
            fb_ptr,
            cap_elems,
            mbind_ok: false,
            fallback_pre,
            fallback_fb,
        }
    }
}

impl Drop for SocketBinnedPreSlab {
    fn drop(&mut self) {
        if !self.raw_ptr.is_null() && self.raw_len > 0 {
            extern "C" {
                fn munmap(addr: *mut u8, length: usize) -> i32;
            }
            unsafe {
                munmap(self.raw_ptr, self.raw_len);
            }
        }
    }
}

/// Lock-free intra-socket handoff of `div_k == 0` cold `TP=4` experts from odd rank (`R1/R3`) to even rank (`R0/R2`)!
/// Monotonic `seq` guarantees zero stale reads and `< 0.5 µs` L3-cache handoff on the same NUMA socket.
struct SocketColdHandoff {
    seq: AtomicU64,
    count: AtomicUsize,
    eids: [AtomicU16; 384],
}

impl SocketColdHandoff {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            count: AtomicUsize::new(0),
            eids: std::array::from_fn(|_| AtomicU16::new(0)),
        }
    }
}

/// Shared Zero-NCCL communication hub across `tp` (`1..=4`) Volta worker threads.
///
/// Each worker registers its GPU-mapped pinned sysmem `ar_out` and `ar_in` CPU pointers
/// (directly readable/writable by both the GPU over PCIe and all CPU cores in L3 cache!).
/// AllReduce (`20 KiB` for `M=1`) runs in parallel across all `tp` worker threads in `~2–6 µs`!
pub struct AllReduceHub {
    pub tp: usize,
    /// Raw CPU pointers to each rank's pinned sysmem output (`ar_out`) and input (`ar_in`) buffers.
    out_ptrs: Vec<AtomicUsize>,
    in_ptrs: Vec<AtomicUsize>,
    /// Optional per-rank FP32 cold-MoE delta pointers fused directly into BF16 AllReduce (0 = no cold delta!).
    cpu_delta_ptrs: Vec<AtomicUsize>,
    /// Per-rank active-token bitmask (`bit ti == 1` iff rank had cold CPU work for token `ti < 32`)!
    cpu_tok_masks: Vec<AtomicU32>,
    /// Per-rank boolean flag slots for lock-free `any_rank_flag` (`~0.4 µs`, zero reset race!).
    flag_slots: Vec<AtomicUsize>,
    /// Per-rank monotonic arrival timestamps (ns since `epoch_t0`) for exact 4-rank MoE barrier X-Ray!
    arrive_ns: Vec<AtomicU64>,
    epoch_t0: std::time::Instant,
    /// PR #39: Per-rank `chunk_len` agreement slots for `all_gather_f32` (catches any rank-divergent collective before OOB/Xid 31!).
    ag_chunk_lens: Vec<AtomicUsize>,
    /// 8-byte slots for ultra-fast greedy argmax (`(f32_bits << 32) | global_id`).
    argmax_slots: Vec<AtomicU64>,
    /// 8-byte slots for exact second-best `(f32_bits << 32) | global_sec_id` -> zero-DMA margin + tree alt branch!
    argmax_sec_slots: Vec<AtomicU64>,
    /// Shared host broadcast buffer (e.g. Engram `[M, 6144]` FP16 or input tokens / control words).
    bcast_ptr: AtomicUsize,
    bcast_len: AtomicUsize,
    bar1: SpinBarrier,
    bar_mid: SpinBarrier,
    bar2: SpinBarrier,
    /// 2-leader barriers (ranks 1 & 3) for `P2pArMode::IntraSocket` cross-socket BF16 reduction.
    leader_bar1: SpinBarrier,
    leader_bar2: SpinBarrier,
    /// One-time startup P2P handle rendezvous board (`tp == 4`).
    p2p_board: Mutex<P2pSetupBoard>,
    /// PR #36: One-time startup GPU-Resident AllReduce + CPU-5th-Rank shared-sysmem rendezvous board (`tp == 4`).
    gpu_ar_board: Mutex<GpuArSetupBoard>,
    /// PR #27 Pillar 1: per-socket NUMA-first-touch `BinnedAcc16` pre-reduce slabs (`2×–3×` less UPI traffic!).
    b16_pre_enabled: bool,
    /// PR #40 Pillar 1: Compact `8 B/elem` `CompactI64(Q=-44)` 2-stage socket pre-reduce (`VOLTA_COMPACT_I64_AR=1|0`,
    /// default ON; cuts cross-UPI slab traffic `2×` & accelerates Xeon Stage 2 via `vpaddq` + exact interval certification).
    compact_i64_ar_enabled: AtomicBool,
    /// Total sparse `BinnedAcc16` escape elements taken across all `CompactI64` Stage 2 reductions (telemetry).
    compact_i64_escapes: AtomicU64,
    socket_b16_pre_ptrs: [AtomicUsize; 2],
    socket_b16_fb_ptrs: [AtomicUsize; 2],
    socket_b16_caps: [AtomicUsize; 2],
    socket_b16_slabs: [Mutex<Option<SocketBinnedPreSlab>>; 2],
    /// PR #27 Pillar 2: zero-copy intra-socket `NumaExpertStore2Bit` sharing & lock-free cold handoff (`R1->R0`, `R3->R2`).
    peer_numa_2bit: [Mutex<Option<Arc<NumaExpertStore2Bit>>>; 4],
    socket_cold_handoff: [SocketColdHandoff; 2],
    /// True while socket leader (`R0`/`R2`) is inside `exec_cold_experts_exact_2bit_dims_numa_masked`
    /// so idle odd peers (`R1` Core 4 / `R3` Core 28) cooperatively steal chunks on their own socket!
    socket_cpu_busy: [AtomicBool; 2],
    /// PR #30 Pillar 4: Per-socket active CPU cold-MoE reference count (shared with `AsyncPromoPacker`!).
    /// While `> 0`, background `256 KiB` SLRU promotion packs & DMA kicks yield DDR4 bandwidth cleanly!
    socket_cpu_moe_active: [Arc<AtomicUsize>; 2],
}

unsafe impl Send for AllReduceHub {}
unsafe impl Sync for AllReduceHub {}

impl AllReduceHub {
    pub fn new(tp: usize) -> Arc<Self> {
        let b16_pre_enabled = std::env::var("VOLTA_B16_PRE_AR").map(|v| v != "0").unwrap_or(true);
        let compact_i64_ar = std::env::var("VOLTA_COMPACT_I64_AR").map(|v| v != "0").unwrap_or(true);
        Arc::new(Self {
            tp,
            out_ptrs: (0..tp).map(|_| AtomicUsize::new(0)).collect(),
            in_ptrs: (0..tp).map(|_| AtomicUsize::new(0)).collect(),
            cpu_delta_ptrs: (0..tp).map(|_| AtomicUsize::new(0)).collect(),
            cpu_tok_masks: (0..tp).map(|_| AtomicU32::new(0)).collect(),
            flag_slots: (0..tp).map(|_| AtomicUsize::new(0)).collect(),
            arrive_ns: (0..tp).map(|_| AtomicU64::new(0)).collect(),
            epoch_t0: std::time::Instant::now(),
            ag_chunk_lens: (0..tp).map(|_| AtomicUsize::new(0)).collect(),
            argmax_slots: (0..tp).map(|_| AtomicU64::new(0)).collect(),
            argmax_sec_slots: (0..tp)
                .map(|_| AtomicU64::new((f32::NEG_INFINITY.to_bits() as u64) << 32))
                .collect(),
            bcast_ptr: AtomicUsize::new(0),
            bcast_len: AtomicUsize::new(0),
            bar1: SpinBarrier::new(tp),
            bar_mid: SpinBarrier::new(tp),
            bar2: SpinBarrier::new(tp),
            leader_bar1: SpinBarrier::new(2),
            leader_bar2: SpinBarrier::new(2),
            p2p_board: Mutex::new(P2pSetupBoard::default()),
            gpu_ar_board: Mutex::new(GpuArSetupBoard::default()),
            b16_pre_enabled,
            compact_i64_ar_enabled: AtomicBool::new(compact_i64_ar),
            compact_i64_escapes: AtomicU64::new(0),
            socket_b16_pre_ptrs: [AtomicUsize::new(0), AtomicUsize::new(0)],
            socket_b16_fb_ptrs: [AtomicUsize::new(0), AtomicUsize::new(0)],
            socket_b16_caps: [AtomicUsize::new(0), AtomicUsize::new(0)],
            socket_b16_slabs: [Mutex::new(None), Mutex::new(None)],
            peer_numa_2bit: std::array::from_fn(|_| Mutex::new(None)),
            socket_cold_handoff: [SocketColdHandoff::new(), SocketColdHandoff::new()],
            socket_cpu_busy: [AtomicBool::new(false), AtomicBool::new(false)],
            socket_cpu_moe_active: [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))],
        })
    }

    /// Ensure per-socket `SYS_mbind`-pinned NUMA-local pre-reduce slab has capacity `>= need_elems`.
    #[inline]
    fn ensure_socket_b16_slab(&self, node: usize, need_elems: usize) {
        if self.socket_b16_caps[node].load(Ordering::Acquire) >= need_elems {
            return;
        }
        let alloc_elems = need_elems.max(32 * 5120);
        let alloc_elems = (alloc_elems + 7) & !7;
        let mut guard = self.socket_b16_slabs[node].lock().unwrap_or_else(|e| e.into_inner());
        let cur_cap = guard.as_ref().map(|s| s.cap_elems).unwrap_or(0);
        if cur_cap < alloc_elems {
            let slab = SocketBinnedPreSlab::allocate(node, alloc_elems);
            let pre_ptr = slab.pre_ptr as usize;
            let fb_ptr = slab.fb_ptr as usize;
            *guard = Some(slab);
            self.socket_b16_pre_ptrs[node].store(pre_ptr, Ordering::Release);
            self.socket_b16_fb_ptrs[node].store(fb_ptr, Ordering::Release);
            self.socket_b16_caps[node].store(alloc_elems, Ordering::Release);
        }
    }

    /// Query whether `SocketBinnedPreSlab` for `node` was allocated and bound with `SYS_mbind`.
    pub fn socket_b16_mbind_ok(&self, node: usize) -> bool {
        let g = self.socket_b16_slabs[node & 1].lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().map(|s| s.mbind_ok).unwrap_or(false)
    }

    /// Toggle PR #40 Pillar 1 `CompactI64(Q=-44)` 2-stage socket AllReduce dynamically (used by `--pr40-discriminators` A/B!).
    #[inline]
    pub fn set_compact_i64_ar(&self, enabled: bool) {
        self.compact_i64_ar_enabled.store(enabled, Ordering::Release);
    }

    #[inline]
    pub fn compact_i64_ar_enabled(&self) -> bool {
        self.compact_i64_ar_enabled.load(Ordering::Acquire)
    }

    #[inline]
    pub fn compact_i64_escape_count(&self) -> u64 {
        self.compact_i64_escapes.load(Ordering::Relaxed)
    }

    /// Publish this rank's `NumaExpertStore2Bit` for zero-copy intra-socket sharing (`R1 -> R0`, `R3 -> R2`).
    pub fn publish_numa_2bit(&self, rank: usize, store: Arc<NumaExpertStore2Bit>) {
        if rank < 4 {
            *self.peer_numa_2bit[rank].lock().unwrap_or_else(|e| e.into_inner()) = Some(store);
        }
    }

    /// Fetch socket peer's `NumaExpertStore2Bit` (`0` extra RAM, 100% same NUMA node!).
    pub fn get_peer_numa_2bit(&self, peer_rank: usize) -> Option<Arc<NumaExpertStore2Bit>> {
        if peer_rank < 4 {
            self.peer_numa_2bit[peer_rank].lock().unwrap_or_else(|e| e.into_inner()).clone()
        } else {
            None
        }
    }

    /// Odd rank (`R1/R3`) hands off its `div_k == 0` cold expert list to even socket leader (`R0/R2`).
    #[inline]
    pub fn handoff_socket_cold_send(&self, rank: usize, seq: u64, eids: &[u16]) {
        let h = &self.socket_cold_handoff[rank / 2];
        let n = eids.len().min(h.eids.len());
        for i in 0..n {
            h.eids[i].store(eids[i], Ordering::Relaxed);
        }
        h.count.store(n, Ordering::Relaxed);
        h.seq.store(seq, Ordering::Release);
    }

    /// Even socket leader (`R0/R2`) receives odd peer's `div_k == 0` cold expert list (`< 0.5 µs` L3 spin!).
    #[inline]
    pub fn handoff_socket_cold_recv(&self, rank: usize, seq: u64, out: &mut Vec<u16>) {
        let h = &self.socket_cold_handoff[rank / 2];
        while h.seq.load(Ordering::Acquire) != seq {
            spin_loop();
        }
        let n = h.count.load(Ordering::Relaxed);
        out.clear();
        for i in 0..n {
            out.push(h.eids[i].load(Ordering::Relaxed));
        }
    }

    #[inline]
    pub fn set_socket_cpu_busy(&self, node: usize, busy: bool) {
        self.socket_cpu_busy[node & 1].store(busy, Ordering::Release);
    }

    #[inline]
    pub fn is_socket_cpu_busy(&self, node: usize) -> bool {
        self.socket_cpu_busy[node & 1].load(Ordering::Acquire)
    }

    #[inline]
    pub fn socket_cpu_moe_counter(&self, node: usize) -> Arc<AtomicUsize> {
        Arc::clone(&self.socket_cpu_moe_active[node & 1])
    }

    #[inline]
    pub fn enter_socket_cpu_moe(&self, node: usize) {
        self.socket_cpu_moe_active[node & 1].fetch_add(1, Ordering::Release);
    }

    #[inline]
    pub fn leave_socket_cpu_moe(&self, node: usize) {
        self.socket_cpu_moe_active[node & 1].fetch_sub(1, Ordering::Release);
    }

    #[inline]
    pub fn is_socket_cpu_moe_active(&self, node: usize) -> bool {
        self.socket_cpu_moe_active[node & 1].load(Ordering::Acquire) > 0
    }

    pub fn register_rank(&self, rank: usize, out_ptr: *mut f32, in_ptr: *mut f32) {
        self.out_ptrs[rank].store(out_ptr as usize, Ordering::Release);
        self.in_ptrs[rank].store(in_ptr as usize, Ordering::Release);
        self.bar1.wait();
    }

    #[inline]
    pub fn barrier(&self) {
        self.bar1.wait();
    }

    /// Lock-free `OR`-reduce of a boolean flag across all `tp` ranks (`~0.4 µs`, zero reset race!).
    #[inline]
    pub fn any_rank_flag(&self, rank: usize, flag: bool) -> bool {
        if self.tp <= 1 {
            return flag;
        }
        self.flag_slots[rank].store(usize::from(flag), Ordering::Release);
        self.bar1.wait();
        let mut any = false;
        for r in 0..self.tp {
            if self.flag_slots[r].load(Ordering::Acquire) != 0 {
                any = true;
                break;
            }
        }
        self.bar2.wait();
        any
    }

    /// 2-Socket leader cross-UPI BF16 reduction (`rank == 1` Node 0 leader, `rank == 3` Node 1 leader):
    /// reads local `ar_out[rank]` + remote `ar_out[rank ^ 2]`, writes ONLY local `ar_in[rank]` (ZERO cross-UPI writes!).
    #[inline]
    pub fn leader_sum2_bf16(&self, rank: usize, len: usize) {
        debug_assert!(self.tp == 4 && (rank == 1 || rank == 3));
        let other = rank ^ 2;
        self.leader_bar1.wait();
        let s_loc = self.out_ptrs[rank].load(Ordering::Relaxed) as *const u16;
        let s_rem = self.out_ptrs[other].load(Ordering::Relaxed) as *const u16;
        let d_loc = self.in_ptrs[rank].load(Ordering::Relaxed) as *mut u16;
        unsafe {
            dyalith_cpu::cpu_moe_avx512::sum2_bf16_2dst_avx512(s_loc, s_rem, d_loc, d_loc, 0, len);
        }
        self.leader_bar2.wait();
    }

    /// Collective startup Zero-CUDA UVM P2P BAR1 mesh discovery & huge-page mapping across all 4 GPUs!
    /// Respects `VOLTA_P2P_AR=off|intra|full|auto` and gracefully falls back to `None` if P2P is unavailable.
    pub fn setup_p2p_mesh(
        &self,
        rank: usize,
        dev: &mut VoltaDevice,
        stg_id: usize,
    ) -> Result<Option<P2pMesh>, String> {
        if self.tp != 4 {
            return Ok(None);
        }
        // Default OFF on stock R580 GV100: `kbusIsPcieBar1P2PMappingSupported=NV_FALSE` on Volta and
        // `NVreg_EnablePCIERelaxedOrderingMode=1` lets posted semaphore writes overtake BAR1 MWr payload TLPs.
        // Opt-in for probing / RO=0 experiments via `VOLTA_P2P_AR=auto|intra|full` or `--p2p-probe`.
        let pref = std::env::var("VOLTA_P2P_AR").unwrap_or_else(|_| "off".to_string());
        if matches!(pref.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") {
            return Ok(None);
        }

        // Allocate 2 MiB huge-page P2P slabs (`14 MiB/GPU` = 0.04% of 32 GiB VRAM!)
        const SLAB_2M: usize = 2 * 1024 * 1024;
        let src_id = dev.alloc_vram(SLAB_2M)?;
        let out_id = dev.alloc_vram(SLAB_2M)?;
        let rx_ids = [
            dev.alloc_vram(SLAB_2M)?,
            dev.alloc_vram(SLAB_2M)?,
            dev.alloc_vram(SLAB_2M)?,
            dev.alloc_vram(SLAB_2M)?,
        ];
        let sig_id = dev.alloc_vram(SLAB_2M)?;
        // Zero semaphore slab cleanly via DMA
        dev.buf_mut(stg_id).as_mut_slice()[..4096].fill(0);
        let (stg_va, sig_va) = (dev.buf(stg_id).gpu_va, dev.buf(sig_id).gpu_va);
        dev.dma_copy(sig_va, stg_va, 4096)?;

        {
            let mut b = self.p2p_board.lock().unwrap_or_else(|e| e.into_inner());
            b.uuids[rank] = dev.gpu_uuid();
            for from in 0..4 {
                b.rx_handles[rank][from] = Some(dev.peer_export(rx_ids[from]));
            }
            b.sig_handles[rank] = Some(dev.peer_export(sig_id));
            b.out_handles[rank] = Some(dev.peer_export(out_id));
            b.pair_ok[rank][rank] = true;
        }
        self.bar1.wait();

        // Snapshot peers + enable UVM P2P for every unordered pair `(rank, p)` with `p > rank`
        let (uuids, rx_h, sig_h, out_h) = {
            let b = self.p2p_board.lock().unwrap_or_else(|e| e.into_inner());
            (b.uuids, b.rx_handles, b.sig_handles, b.out_handles)
        };
        for p in (rank + 1)..4 {
            let ok = dev.enable_peer_access(uuids[p]).is_ok();
            let mut b = self.p2p_board.lock().unwrap_or_else(|e| e.into_inner());
            b.pair_ok[rank][p] = ok;
            b.pair_ok[p][rank] = ok;
        }
        self.bar_mid.wait();

        // Map peer RX, SIG, and OUT handles onto this GPU's GMMU for every enabled peer!
        let mut pair_ok = {
            let b = self.p2p_board.lock().unwrap_or_else(|e| e.into_inner());
            b.pair_ok
        };
        for p in 0..4 {
            if p == rank || !pair_ok[rank][p] {
                continue;
            }
            let mapped = dev
                .map_peer_vram(rx_h[p][rank].unwrap())
                .and_then(|_| dev.map_peer_vram(sig_h[p].unwrap()))
                .and_then(|_| dev.map_peer_vram(out_h[p].unwrap()))
                .is_ok();
            if !mapped {
                let mut b = self.p2p_board.lock().unwrap_or_else(|e| e.into_inner());
                b.pair_ok[rank][p] = false;
                b.pair_ok[p][rank] = false;
            }
        }
        self.bar2.wait();

        pair_ok = {
            let b = self.p2p_board.lock().unwrap_or_else(|e| e.into_inner());
            b.pair_ok
        };
        let intra_ok = pair_ok[0][1] && pair_ok[2][3];
        let full_ok = (0..4).all(|i| (0..4).all(|j| pair_ok[i][j]));
        let mode = resolve_p2p_ar_mode(&pref, intra_ok, full_ok);
        if rank == 0 {
            println!(
                "  [P2P-BAR1] Zero-CUDA UVM P2P probe: intra_socket={intra_ok} (0<->1={}, 2<->3={}), full_4gpu={full_ok}, pref='{pref}' -> mode={}",
                pair_ok[0][1], pair_ok[2][3], mode.label()
            );
        }
        if mode == P2pArMode::Off {
            return Ok(None);
        }

        let rx_vas: [[u64; 4]; 4] = std::array::from_fn(|dst| {
            std::array::from_fn(|src| rx_h[dst][src].unwrap().gpu_va)
        });
        let sig_vas: [u64; 4] = std::array::from_fn(|dst| sig_h[dst].unwrap().gpu_va);
        let out_vas: [u64; 4] = std::array::from_fn(|dst| out_h[dst].unwrap().gpu_va);
        Ok(Some(P2pMesh {
            mode,
            src_va: dev.buf(src_id).gpu_va,
            out_va: dev.buf(out_id).gpu_va,
            rx_vas,
            sig_vas,
            out_vas,
            epoch: 0,
        }))
    }

    /// PR #36 Pillar 1 & 2: Collective startup setup for GPU-Resident Zero-Host AllReduce + CPU-as-5th-Rank!
    /// - Respects `VOLTA_GPU_AR=1|0|sysmem|p2p` (default `1` = ON; `0` = opt-out to host `AllReduceHub`).
    /// - Allocates per-rank NUMA-local pinned `NV1_MEMORY_SYSTEM` ring buffers (`< 40-bit` UVA) and maps
    ///   all peer handles onto every GPU's GMMU via `dev.map_peer_sysmem(...)`.
    /// - Probes intra-socket `NODE` RM P2P caps (`0<->1`, `2<->3` ONLY via `GET_P2P_CAPS_V2 0x012B`; NEVER `SYS`!).
    /// - Gracefully returns `Ok(None)` (falling back to host `AllReduceHub`) on any mapping failure.
    pub fn setup_gpu_ar_mesh(
        &self,
        rank: usize,
        dev: &mut VoltaDevice,
    ) -> Result<Option<GpuResidentArMesh>, String> {
        if self.tp != 4 {
            return Ok(None);
        }
        let pref = std::env::var("VOLTA_GPU_AR").unwrap_or_else(|_| "1".to_string());
        if matches!(pref.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") {
            return Ok(None);
        }

        let numa = dev.card.numa_node();
        let node = rank / 2;
        let is_leader = (rank & 1) == 1;

        // 1. Allocate NUMA-local pinned sysmem slabs (`~28 MiB/follower`, `~44 MiB/leader` host RAM!)
        let attn_id = dev.alloc_sysmem(GPU_AR_ATTN_SLOTS * GPU_AR_ATTN_SLOT_BYTES)?;
        let moe_gpu_id = dev.alloc_sysmem(GPU_AR_MOE_SLOTS * GPU_AR_MOE_B16_SLOT_BYTES)?;
        let moe_cpu_id = dev.alloc_sysmem(GPU_AR_MOE_SLOTS * GPU_AR_MOE_B16_SLOT_BYTES)?;
        let moe_gpu_bfp_id = dev.alloc_sysmem(GPU_AR_MOE_SLOTS * GPU_AR_MOE_BFP_SLOT_BYTES)?;
        let moe_cpu_bfp_id = dev.alloc_sysmem(GPU_AR_MOE_SLOTS * GPU_AR_MOE_BFP_SLOT_BYTES)?;
        let sig_id = dev.alloc_sysmem(4096)?;
        dev.buf_mut(sig_id).as_mut_slice().fill(0);
        dev.buf_mut(moe_cpu_id).as_mut_slice().fill(0);
        dev.buf_mut(moe_cpu_bfp_id).as_mut_slice().fill(0);

        let (node_pre_id, node_fb_id, node_out_id, raw_desc_id, node_pre_bfp_id, bfp_desc_id) = if is_leader {
            let p_id = dev.alloc_sysmem(GPU_AR_MOE_SLOTS * GPU_AR_MOE_B16_SLOT_BYTES)?;
            let f_id = dev.alloc_sysmem(GPU_AR_MOE_SLOTS * GPU_AR_MOE_FB_SLOT_BYTES)?;
            let o_id = dev.alloc_sysmem(GPU_AR_MOE_SLOTS * GPU_AR_MOE_OUT_SLOT_BYTES)?;
            let d_id = dev.alloc_sysmem(4096)?;
            let pb_id = dev.alloc_sysmem(GPU_AR_MOE_SLOTS * GPU_AR_MOE_BFP_SLOT_BYTES)?;
            let bd_id = dev.alloc_sysmem(4096)?;
            dev.buf_mut(f_id).as_mut_slice().fill(0);
            dev.buf_mut(d_id).as_mut_slice().fill(0);
            dev.buf_mut(bd_id).as_mut_slice().fill(0);
            (Some(p_id), Some(f_id), Some(o_id), Some(d_id), Some(pb_id), Some(bd_id))
        } else {
            (None, None, None, None, None, None)
        };

        // Publish handles into shared board
        {
            let mut b = self.gpu_ar_board.lock().unwrap_or_else(|e| e.into_inner());
            b.gpu_ids[rank] = dev.card.gpu_id;
            b.h_subdevices[rank] = dev.h_subdevice();
            b.numa_nodes[rank] = numa;
            b.attn_handles[rank] = Some(dev.peer_export_sysmem(attn_id));
            b.moe_gpu_handles[rank] = Some(dev.peer_export_sysmem(moe_gpu_id));
            b.moe_cpu_handles[rank] = Some(dev.peer_export_sysmem(moe_cpu_id));
            b.moe_gpu_bfp_handles[rank] = Some(dev.peer_export_sysmem(moe_gpu_bfp_id));
            b.moe_cpu_bfp_handles[rank] = Some(dev.peer_export_sysmem(moe_cpu_bfp_id));
            b.sig_handles[rank] = Some(dev.peer_export_sysmem(sig_id));
            if is_leader {
                b.node_pre_handles[node] = Some(dev.peer_export_sysmem(node_pre_id.unwrap()));
                b.node_fb_handles[node] = Some(dev.peer_export_sysmem(node_fb_id.unwrap()));
                b.node_out_handles[node] = Some(dev.peer_export_sysmem(node_out_id.unwrap()));
                b.raw_desc_handles[node] = Some(dev.peer_export_sysmem(raw_desc_id.unwrap()));
                b.node_pre_bfp_handles[node] = Some(dev.peer_export_sysmem(node_pre_bfp_id.unwrap()));
                b.bfp_desc_handles[node] = Some(dev.peer_export_sysmem(bfp_desc_id.unwrap()));
            }
            b.rank_map_ok[rank] = true;
        }
        self.bar1.wait();

        // Snapshot all handles
        let (
            gpu_ids,
            h_subdevices,
            numa_nodes,
            attn_h,
            moe_gpu_h,
            moe_cpu_h,
            sig_h,
            node_pre_h,
            node_fb_h,
            node_out_h,
            raw_desc_h,
            moe_gpu_bfp_h,
            moe_cpu_bfp_h,
            node_pre_bfp_h,
            bfp_desc_h,
        ) = {
            let b = self.gpu_ar_board.lock().unwrap_or_else(|e| e.into_inner());
            (
                b.gpu_ids,
                b.h_subdevices,
                b.numa_nodes,
                b.attn_handles,
                b.moe_gpu_handles,
                b.moe_cpu_handles,
                b.sig_handles,
                b.node_pre_handles,
                b.node_fb_handles,
                b.node_out_handles,
                b.raw_desc_handles,
                b.moe_gpu_bfp_handles,
                b.moe_cpu_bfp_handles,
                b.node_pre_bfp_handles,
                b.bfp_desc_handles,
            )
        };

        // 2. Map every peer's NUMA-local pinned sysmem handles into THIS GPU's GMMU at shared <40-bit UVA!
        let mut my_ok = true;
        for p in 0..4usize {
            if p == rank {
                continue;
            }
            if dev.map_peer_sysmem(attn_h[p].unwrap()).is_err()
                || dev.map_peer_sysmem(sig_h[p].unwrap()).is_err()
                || dev.map_peer_sysmem(moe_gpu_h[p].unwrap()).is_err()
                || dev.map_peer_sysmem(moe_cpu_h[p].unwrap()).is_err()
                || dev.map_peer_sysmem(moe_gpu_bfp_h[p].unwrap()).is_err()
                || dev.map_peer_sysmem(moe_cpu_bfp_h[p].unwrap()).is_err()
            {
                my_ok = false;
                break;
            }
        }
        if my_ok {
            for nd in 0..2usize {
                if dev.map_peer_sysmem(node_pre_h[nd].unwrap()).is_err()
                    || dev.map_peer_sysmem(node_fb_h[nd].unwrap()).is_err()
                    || dev.map_peer_sysmem(node_out_h[nd].unwrap()).is_err()
                    || dev.map_peer_sysmem(raw_desc_h[nd].unwrap()).is_err()
                    || dev.map_peer_sysmem(node_pre_bfp_h[nd].unwrap()).is_err()
                    || dev.map_peer_sysmem(bfp_desc_h[nd].unwrap()).is_err()
                {
                    my_ok = false;
                    break;
                }
            }
        }

        // 3. Probe intra-socket `NODE` RM P2P caps (`0<->1`, `2<->3` ONLY — NEVER cross-socket `SYS`!)
        if is_leader {
            let peer_even = rank ^ 1;
            let same_numa = numa_nodes[rank] == numa_nodes[peer_even];
            let caps = if same_numa {
                dev.query_p2p_caps_v2(gpu_ids[peer_even]).ok()
            } else {
                None
            };
            let want_node_p2p = matches!(
                pref.trim().to_ascii_lowercase().as_str(),
                "p2p" | "node-p2p"
            ) || std::env::var("VOLTA_GPU_AR_NODE_P2P").map(|v| v == "1").unwrap_or(false);
            let mut p2p_ok = false;
            if want_node_p2p && same_numa {
                if let Some(c) = caps {
                    if c.reads_supported && c.writes_supported && c.pci_bar1_supported {
                        p2p_ok = dev.alloc_nv50_p2p(h_subdevices[peer_even]).is_ok();
                    }
                }
            }
            let mut b = self.gpu_ar_board.lock().unwrap_or_else(|e| e.into_inner());
            b.node_p2p_caps[node] = caps;
            b.node_p2p_ok[node] = p2p_ok;
        }
        {
            let mut b = self.gpu_ar_board.lock().unwrap_or_else(|e| e.into_inner());
            b.rank_map_ok[rank] = my_ok;
        }
        self.bar_mid.wait();

        // 4. Populate Stage 2 fallback raw-stream descriptors ONCE on leaders (`R1`, `R3`)!
        let attn_src_vas: [u64; 4] = std::array::from_fn(|r| attn_h[r].unwrap().gpu_va);
        let moe_gpu_b16_vas: [u64; 4] = std::array::from_fn(|r| moe_gpu_h[r].unwrap().gpu_va);
        let moe_cpu_b16_vas: [u64; 4] = std::array::from_fn(|r| moe_cpu_h[r].unwrap().gpu_va);
        let sig_vas: [u64; 4] = std::array::from_fn(|r| sig_h[r].unwrap().gpu_va);
        let node_pre_vas: [u64; 2] = std::array::from_fn(|nd| node_pre_h[nd].unwrap().gpu_va);
        let node_fb_vas: [u64; 2] = std::array::from_fn(|nd| node_fb_h[nd].unwrap().gpu_va);
        let node_out_vas: [u64; 2] = std::array::from_fn(|nd| node_out_h[nd].unwrap().gpu_va);
        let raw_desc_vas: [u64; 2] = std::array::from_fn(|nd| raw_desc_h[nd].unwrap().gpu_va);
        let moe_gpu_bfp_vas: [u64; 4] = std::array::from_fn(|r| moe_gpu_bfp_h[r].unwrap().gpu_va);
        let moe_cpu_bfp_vas: [u64; 4] = std::array::from_fn(|r| moe_cpu_bfp_h[r].unwrap().gpu_va);
        let node_pre_bfp_vas: [u64; 2] = std::array::from_fn(|nd| node_pre_bfp_h[nd].unwrap().gpu_va);
        let bfp_desc_vas: [u64; 2] = std::array::from_fn(|nd| bfp_desc_h[nd].unwrap().gpu_va);

        if let Some(d_id) = raw_desc_id {
            let buf = dev.buf_mut(d_id).as_mut_slice();
            for slot in 0..GPU_AR_MOE_SLOTS {
                let off = slot * 256;
                for r in 0..4usize {
                    let gva = moe_gpu_b16_vas[r] + (slot * GPU_AR_MOE_B16_SLOT_BYTES) as u64;
                    let cva = moe_cpu_b16_vas[r] + (slot * GPU_AR_MOE_B16_SLOT_BYTES) as u64;
                    let mva = sig_vas[r] + GPU_AR_SIG_MOE_CPU_MASK_OFF;
                    buf[off + r * 8..off + (r + 1) * 8].copy_from_slice(&gva.to_le_bytes());
                    buf[off + 32 + r * 8..off + 32 + (r + 1) * 8].copy_from_slice(&cva.to_le_bytes());
                    buf[off + 64 + r * 8..off + 64 + (r + 1) * 8].copy_from_slice(&mva.to_le_bytes());
                }
            }
            std::sync::atomic::fence(Ordering::Release);
        }
        if let Some(bd_id) = bfp_desc_id {
            let buf = dev.buf_mut(bd_id).as_mut_slice();
            for slot in 0..GPU_AR_MOE_SLOTS {
                let off = slot * 256;
                let w_streams: [u64; 6] = [
                    node_pre_bfp_vas[0] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as u64,
                    node_pre_bfp_vas[1] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as u64,
                    moe_cpu_bfp_vas[0] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as u64,
                    moe_cpu_bfp_vas[1] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as u64,
                    moe_cpu_bfp_vas[2] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as u64,
                    moe_cpu_bfp_vas[3] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_WORDS_OFF) as u64,
                ];
                let e_streams: [u64; 6] = [
                    node_pre_bfp_vas[0] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as u64,
                    node_pre_bfp_vas[1] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as u64,
                    moe_cpu_bfp_vas[0] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as u64,
                    moe_cpu_bfp_vas[1] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as u64,
                    moe_cpu_bfp_vas[2] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as u64,
                    moe_cpu_bfp_vas[3] + (slot * GPU_AR_MOE_BFP_SLOT_BYTES + GPU_AR_MOE_BFP_EXPS_OFF) as u64,
                ];
                for k in 0..6usize {
                    buf[off + k * 8..off + (k + 1) * 8].copy_from_slice(&w_streams[k].to_le_bytes());
                    buf[off + 48 + k * 8..off + 48 + (k + 1) * 8].copy_from_slice(&e_streams[k].to_le_bytes());
                }
                for r in 0..4usize {
                    let mva = sig_vas[r] + GPU_AR_SIG_MOE_CPU_MASK_OFF;
                    buf[off + 96 + r * 8..off + 96 + (r + 1) * 8].copy_from_slice(&mva.to_le_bytes());
                }
            }
            std::sync::atomic::fence(Ordering::Release);
        }

        let (all_map_ok, node_p2p_ok_both, node_p2p_caps) = {
            let b = self.gpu_ar_board.lock().unwrap_or_else(|e| e.into_inner());
            (
                b.rank_map_ok.iter().all(|&x| x),
                b.node_p2p_ok[0] && b.node_p2p_ok[1],
                b.node_p2p_caps,
            )
        };
        self.bar2.wait();

        let transport = resolve_gpu_ar_transport(&pref, all_map_ok, node_p2p_ok_both);
        if rank == 0 {
            let c0 = node_p2p_caps[0].map(|c| format!("caps=0x{:x}(r={},w={},bar1={})", c.p2p_caps, c.reads_supported as u8, c.writes_supported as u8, c.pci_bar1_supported as u8)).unwrap_or_else(|| "n/a".into());
            let c1 = node_p2p_caps[1].map(|c| format!("caps=0x{:x}(r={},w={},bar1={})", c.p2p_caps, c.reads_supported as u8, c.writes_supported as u8, c.pci_bar1_supported as u8)).unwrap_or_else(|| "n/a".into());
            println!(
                "  [GPU-AR] PR #36 Zero-Host AllReduce + CPU-5th-Rank: sysmem_map={all_map_ok}, node0_p2p=[{c0}], node1_p2p=[{c1}], pref='{pref}' -> transport={}",
                transport.label()
            );
        }
        if transport == GpuArTransport::Off {
            return Ok(None);
        }

        Ok(Some(GpuResidentArMesh {
            rank,
            numa_node: numa,
            transport,
            attn_src_vas,
            node_p2p_rx_vas: [0u64; 4],
            moe_gpu_b16_vas,
            moe_cpu_b16_vas,
            sig_vas,
            node_pre_vas,
            node_fb_vas,
            node_out_vas,
            raw_desc_vas,
            moe_gpu_bfp_vas,
            moe_cpu_bfp_vas,
            node_pre_bfp_vas,
            bfp_desc_vas,
            moe_cpu_b16_cpu: dev.buf(moe_cpu_id).cpu_ptr,
            moe_cpu_bfp_cpu: dev.buf(moe_cpu_bfp_id).cpu_ptr,
            sig_cpu: dev.buf(sig_id).cpu_ptr,
            attn_seq: 0,
            moe_seq: 0,
            node_p2p_caps,
        }))
    }

    /// Parallel lock-free FP32 Sum AllReduce of `len` floats across all `tp` ranks:
    /// Reads `out_ptrs[0..tp][0..len]` -> writes exact sum into EVERY `in_ptrs[0..tp][0..len]`.
    pub fn all_reduce_sum_f32(&self, rank: usize, len: usize) {
        if self.tp <= 1 {
            unsafe {
                let src = self.out_ptrs[0].load(Ordering::Acquire) as *const f32;
                let dst = self.in_ptrs[0].load(Ordering::Acquire) as *mut f32;
                if src != dst {
                    ptr::copy_nonoverlapping(src, dst, len);
                }
            }
            return;
        }
        self.bar1.wait();

        // PR #35 Pillar 3B: On 2-socket `TP=4` (`GPU 0+1` NUMA 0, `GPU 2+3` NUMA 1), write ONLY to the
        // local socket's `(d0, d1)` pinned sysmem buffers (`0` cross-UPI RFO writes, `0 ULP` bit-exact!).
        if self.tp == 4 && len >= 1_024 {
            let half = (len + 1) / 2;
            let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
            if start < end {
                let o0 = self.out_ptrs[0].load(Ordering::Relaxed) as *const f32;
                let o1 = self.out_ptrs[1].load(Ordering::Relaxed) as *const f32;
                let o2 = self.out_ptrs[2].load(Ordering::Relaxed) as *const f32;
                let o3 = self.out_ptrs[3].load(Ordering::Relaxed) as *const f32;
                let (d0, d1) = if rank < 2 {
                    (
                        self.in_ptrs[0].load(Ordering::Relaxed) as *mut f32,
                        self.in_ptrs[1].load(Ordering::Relaxed) as *mut f32,
                    )
                } else {
                    (
                        self.in_ptrs[2].load(Ordering::Relaxed) as *mut f32,
                        self.in_ptrs[3].load(Ordering::Relaxed) as *mut f32,
                    )
                };
                unsafe {
                    dyalith_cpu::cpu_moe_avx512::sum4_f32_2dst_avx512(o0, o1, o2, o3, d0, d1, start, end);
                }
            }
            self.bar2.wait();
            return;
        }

        // Each worker thread reduces its own contiguous `len / tp` stripe in parallel!
        let chunk = (len + self.tp - 1) / self.tp;
        let start = (rank * chunk).min(len);
        let end = ((rank + 1) * chunk).min(len);
        if start < end {
            let mut outs = [ptr::null::<f32>(); 4];
            let mut ins = [ptr::null_mut::<f32>(); 4];
            for r in 0..self.tp {
                outs[r] = self.out_ptrs[r].load(Ordering::Relaxed) as *const f32;
                ins[r] = self.in_ptrs[r].load(Ordering::Relaxed) as *mut f32;
            }
            unsafe {
                if self.tp == 4 {
                    let (o0, o1, o2, o3) = (outs[0], outs[1], outs[2], outs[3]);
                    let (i0, i1, i2, i3) = (ins[0], ins[1], ins[2], ins[3]);
                    #[cfg(target_arch = "x86_64")]
                    if std::arch::is_x86_feature_detected!("avx512f") {
                        dyalith_cpu::cpu_moe_avx512::sum4_f32_avx512(o0, o1, o2, o3, i0, i1, i2, i3, start, end);
                    } else {
                        for idx in start..end {
                            let s = (*o0.add(idx) + *o1.add(idx)) + (*o2.add(idx) + *o3.add(idx));
                            *i0.add(idx) = s; *i1.add(idx) = s; *i2.add(idx) = s; *i3.add(idx) = s;
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for idx in start..end {
                        let s = (*o0.add(idx) + *o1.add(idx)) + (*o2.add(idx) + *o3.add(idx));
                        *i0.add(idx) = s; *i1.add(idx) = s; *i2.add(idx) = s; *i3.add(idx) = s;
                    }
                } else {
                    for idx in start..end {
                        let mut s = 0.0f32;
                        for r in 0..self.tp {
                            s += *outs[r].add(idx);
                        }
                        for r in 0..self.tp {
                            *ins[r].add(idx) = s;
                        }
                    }
                }
            }
        }
        self.bar2.wait();
    }

    /// Multi-core AVX-512 FP32 Sum AllReduce for large prefill buffers (`len >= 65536`, `m = 128..512`!):
    /// Uses ALL 44 Xeon cores (`sum4_f32_avx512`) -> `~12×` faster than 4 scalar rank threads!
    pub fn all_reduce_sum_f32_parallel(
        &self,
        rank: usize,
        len: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
    ) {
        if self.tp != 4 || len < 65_536 {
            self.all_reduce_sum_f32(rank, len);
            return;
        }
        self.bar1.wait();
        let half = (len + 1) / 2;
        let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
        let node = rank / 2;
        if start < end {
            let o0 = self.out_ptrs[0].load(Ordering::Relaxed);
            let o1 = self.out_ptrs[1].load(Ordering::Relaxed);
            let o2 = self.out_ptrs[2].load(Ordering::Relaxed);
            let o3 = self.out_ptrs[3].load(Ordering::Relaxed);
            let (d0, d1) = if node == 0 {
                (self.in_ptrs[0].load(Ordering::Relaxed), self.in_ptrs[1].load(Ordering::Relaxed))
            } else {
                (self.in_ptrs[2].load(Ordering::Relaxed), self.in_ptrs[3].load(Ordering::Relaxed))
            };
            let span = end - start;
            pool.parallel_for_numa(rank, Some(node), span, 16_384, |lo, hi| unsafe {
                dyalith_cpu::cpu_moe_avx512::sum4_f32_2dst_avx512(
                    o0 as *const f32, o1 as *const f32, o2 as *const f32, o3 as *const f32,
                    d0 as *mut f32, d1 as *mut f32,
                    start + lo, start + hi,
                );
            });
        }
        self.bar2.wait();
    }

    /// Multi-core AVX-512 `BF16` Sum AllReduce at a byte offset (`0` or `AR_PING_STRIDE` for 2-buffer ping-pong!).
    pub fn all_reduce_sum_bf16_offset(
        &self,
        rank: usize,
        byte_off: usize,
        len: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
    ) {
        if self.tp <= 1 {
            unsafe {
                let src = (self.out_ptrs[0].load(Ordering::Acquire) + byte_off) as *const u16;
                let dst = (self.in_ptrs[0].load(Ordering::Acquire) + byte_off) as *mut u16;
                if src != dst {
                    ptr::copy_nonoverlapping(src, dst, len);
                }
            }
            return;
        }
        self.bar1.wait();
        if self.tp == 4 {
            let o0 = self.out_ptrs[0].load(Ordering::Relaxed) + byte_off;
            let o1 = self.out_ptrs[1].load(Ordering::Relaxed) + byte_off;
            let o2 = self.out_ptrs[2].load(Ordering::Relaxed) + byte_off;
            let o3 = self.out_ptrs[3].load(Ordering::Relaxed) + byte_off;
            let i0 = self.in_ptrs[0].load(Ordering::Relaxed) + byte_off;
            let i1 = self.in_ptrs[1].load(Ordering::Relaxed) + byte_off;
            let i2 = self.in_ptrs[2].load(Ordering::Relaxed) + byte_off;
            let i3 = self.in_ptrs[3].load(Ordering::Relaxed) + byte_off;
            if len >= 65_536 {
                // 2-Stage Hierarchical NUMA BF16 AllReduce (2× LESS UPI traffic + ZERO cross-UPI writes!):
                // Stage 1 (local socket only, 0 UPI): Node 0 reduces o0 += o1; Node 1 reduces o2 += o3.
                // Stage 2 (1 buffer across UPI instead of 2!): Node 0 writes (i0,i1)=o0+o2; Node 1 writes (i2,i3)=o2+o0!
                let half = (len + 1) / 2;
                let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
                let node = rank / 2;
                let (s_loc_mut, s_peer) = if node == 0 { (o0, o1) } else { (o2, o3) };
                if start < end {
                    let span = end - start;
                    pool.parallel_for_numa(rank, Some(node), span, 16_384, |lo, hi| unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum2_bf16_inplace_avx512(
                            s_loc_mut as *mut u16,
                            s_peer as *const u16,
                            start + lo,
                            start + hi,
                        );
                    });
                }
                self.bar_mid.wait();
                let (s_loc, s_rem, d0, d1) = if node == 0 {
                    (o0, o2, i0, i1)
                } else {
                    (o2, o0, i2, i3)
                };
                if start < end {
                    let span = end - start;
                    pool.parallel_for_numa(rank, Some(node), span, 16_384, |lo, hi| unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum2_bf16_2dst_avx512(
                            s_loc as *const u16,
                            s_rem as *const u16,
                            d0 as *mut u16,
                            d1 as *mut u16,
                            start + lo,
                            start + hi,
                        );
                    });
                }
            } else if len >= 1_024 {
                // PR #35 Pillar 3B: Inline NUMA-local 2-dest write on rank thread for ALL `M = 1..12`
                // (`5,120..61,440` elems -> ZERO cross-UPI RFO write ping-pong, warm local-LLC DDIO, `0 ULP` exact!)
                let half = (len + 1) / 2;
                let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
                let (d0, d1) = if rank < 2 { (i0, i1) } else { (i2, i3) };
                if start < end {
                    unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum4_bf16_2dst_avx512(
                            o0 as *const u16, o1 as *const u16, o2 as *const u16, o3 as *const u16,
                            d0 as *mut u16, d1 as *mut u16,
                            start, end,
                        );
                    }
                }
            } else {
                let chunk = (len + 3) / 4;
                let start = (rank * chunk).min(len);
                let end = ((rank + 1) * chunk).min(len);
                if start < end {
                    unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum4_bf16_avx512(
                            o0 as *const u16, o1 as *const u16, o2 as *const u16, o3 as *const u16,
                            i0 as *mut u16, i1 as *mut u16, i2 as *mut u16, i3 as *mut u16,
                            start, end,
                        );
                    }
                }
            }
        } else {
            let chunk = (len + self.tp - 1) / self.tp;
            let start = (rank * chunk).min(len);
            let end = ((rank + 1) * chunk).min(len);
            if start < end {
                unsafe {
                    for idx in start..end {
                        let mut s = 0.0f32;
                        for r in 0..self.tp {
                            let p = (self.out_ptrs[r].load(Ordering::Relaxed) + byte_off) as *const u16;
                            s += f32::from_bits((*p.add(idx) as u32) << 16);
                        }
                        let b = s.to_bits();
                        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
                        for r in 0..self.tp {
                            let p = (self.in_ptrs[r].load(Ordering::Relaxed) + byte_off) as *mut u16;
                            *p.add(idx) = out;
                        }
                    }
                }
            }
        }
        self.bar2.wait();
    }

    /// Multi-core AVX-512 `BF16` Sum AllReduce (`len` BF16 elements = `2×` less PCIe traffic for prefill!).
    pub fn all_reduce_sum_bf16_parallel(
        &self,
        rank: usize,
        len: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
    ) {
        self.all_reduce_sum_bf16_offset(rank, 0, len, pool);
    }

    /// Fused 5th-participant `BF16` Sum AllReduce + optional per-rank FP32 `cpu_delta` (`0` extra barriers,
    /// eliminates serial single-threaded `add_f32_to_bf16_inplace_avx512` AND double BF16 rounding on cold MoE!).
    pub fn all_reduce_sum_bf16_with_delta(
        &self,
        rank: usize,
        len: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        cpu_delta: Option<*const f32>,
    ) {
        if self.tp <= 1 {
            unsafe {
                let src = self.out_ptrs[0].load(Ordering::Acquire) as *mut u16;
                if let Some(dp) = cpu_delta {
                    dyalith_cpu::cpu_moe_avx512::add_f32_to_bf16_inplace_avx512(src, dp, len);
                }
                let dst = self.in_ptrs[0].load(Ordering::Acquire) as *mut u16;
                if (src as *const u16) != (dst as *const u16) {
                    ptr::copy_nonoverlapping(src as *const u16, dst, len);
                }
            }
            return;
        }
        self.cpu_delta_ptrs[rank].store(cpu_delta.map(|p| p as usize).unwrap_or(0), Ordering::Release);
        self.bar1.wait();
        let mut all_d: [*const f32; 4] = [ptr::null(); 4];
        let mut n_d = 0usize;
        for r in 0..self.tp.min(4) {
            let p = self.cpu_delta_ptrs[r].load(Ordering::Acquire);
            if p != 0 {
                all_d[n_d] = p as *const f32;
                n_d += 1;
            }
        }
        if self.tp == 4 {
            let o0 = self.out_ptrs[0].load(Ordering::Relaxed);
            let o1 = self.out_ptrs[1].load(Ordering::Relaxed);
            let o2 = self.out_ptrs[2].load(Ordering::Relaxed);
            let o3 = self.out_ptrs[3].load(Ordering::Relaxed);
            let i0 = self.in_ptrs[0].load(Ordering::Relaxed);
            let i1 = self.in_ptrs[1].load(Ordering::Relaxed);
            let i2 = self.in_ptrs[2].load(Ordering::Relaxed);
            let i3 = self.in_ptrs[3].load(Ordering::Relaxed);
            if len >= 65_536 {
                let half = (len + 1) / 2;
                let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
                let node = rank / 2;
                let (s_loc_mut, s_peer) = if node == 0 { (o0, o1) } else { (o2, o3) };
                let mut loc_d: [*const f32; 2] = [ptr::null(); 2];
                let mut n_loc = 0usize;
                for r in (node * 2)..(node * 2 + 2) {
                    let p = self.cpu_delta_ptrs[r].load(Ordering::Acquire);
                    if p != 0 {
                        loc_d[n_loc] = p as *const f32;
                        n_loc += 1;
                    }
                }
                let loc_a0 = loc_d[0] as usize;
                let loc_a1 = loc_d[1] as usize;
                if start < end {
                    let span = end - start;
                    pool.parallel_for_numa(rank, Some(node), span, 16_384, |lo, hi| unsafe {
                        let ds_arr = [loc_a0 as *const f32, loc_a1 as *const f32];
                        dyalith_cpu::cpu_moe_avx512::sum2_bf16_plus_deltas_inplace_avx512(
                            s_loc_mut as *mut u16,
                            s_peer as *const u16,
                            &ds_arr[..n_loc],
                            start + lo,
                            start + hi,
                        );
                    });
                }
                self.bar_mid.wait();
                let (s_loc, s_rem, d0, d1) = if node == 0 { (o0, o2, i0, i1) } else { (o2, o0, i2, i3) };
                if start < end {
                    let span = end - start;
                    pool.parallel_for_numa(rank, Some(node), span, 16_384, |lo, hi| unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum2_bf16_2dst_avx512(
                            s_loc as *const u16,
                            s_rem as *const u16,
                            d0 as *mut u16,
                            d1 as *mut u16,
                            start + lo,
                            start + hi,
                        );
                    });
                }
            } else if len >= 1_024 {
                let half = (len + 1) / 2;
                let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
                let (d0, d1) = if rank < 2 { (i0, i1) } else { (i2, i3) };
                if start < end {
                    unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum4_bf16_plus_deltas_2dst_avx512(
                            o0 as *const u16, o1 as *const u16, o2 as *const u16, o3 as *const u16,
                            &all_d[..n_d],
                            d0 as *mut u16, d1 as *mut u16,
                            start, end,
                        );
                    }
                }
            } else {
                let chunk = (len + 3) / 4;
                let start = (rank * chunk).min(len);
                let end = ((rank + 1) * chunk).min(len);
                if start < end {
                    unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum4_bf16_plus_deltas_4dst_avx512(
                            o0 as *const u16, o1 as *const u16, o2 as *const u16, o3 as *const u16,
                            &all_d[..n_d],
                            i0 as *mut u16, i1 as *mut u16, i2 as *mut u16, i3 as *mut u16,
                            start, end,
                        );
                    }
                }
            }
        } else {
            let chunk = (len + self.tp - 1) / self.tp;
            let start = (rank * chunk).min(len);
            let end = ((rank + 1) * chunk).min(len);
            if start < end {
                unsafe {
                    for idx in start..end {
                        let mut s = 0.0f32;
                        for r in 0..self.tp {
                            let p = self.out_ptrs[r].load(Ordering::Relaxed) as *const u16;
                            s += f32::from_bits((*p.add(idx) as u32) << 16);
                        }
                        for &dp in &all_d[..n_d] {
                            s += *dp.add(idx);
                        }
                        let b = s.to_bits();
                        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
                        for r in 0..self.tp {
                            let p = self.in_ptrs[r].load(Ordering::Relaxed) as *mut u16;
                            *p.add(idx) = out;
                        }
                    }
                }
            }
        }
        self.bar2.wait();
    }

    /// Timed 3-way decomposed `BF16` Sum AllReduce + optional fused 5th-participant FP32 `cpu_delta`!
    pub fn all_reduce_sum_bf16_timed_with_delta(
        &self,
        rank: usize,
        len: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        my_was_cold: bool,
        cpu_delta: Option<*const f32>,
    ) -> MoeArTiming {
        if self.tp <= 1 {
            let t0 = std::time::Instant::now();
            self.all_reduce_sum_bf16_with_delta(rank, len, pool, cpu_delta);
            return MoeArTiming {
                xfer_us: t0.elapsed().as_secs_f64() * 1e6,
                ..Default::default()
            };
        }
        let t0 = std::time::Instant::now();
        let now_ns = self.epoch_t0.elapsed().as_nanos() as u64;
        self.arrive_ns[rank].store(now_ns, Ordering::Release);
        self.flag_slots[rank].store(usize::from(my_was_cold), Ordering::Release);
        self.cpu_delta_ptrs[rank].store(cpu_delta.map(|p| p as usize).unwrap_or(0), Ordering::Release);
        self.bar1.wait();
        let wait_us = t0.elapsed().as_secs_f64() * 1e6;
        let mut max_ns = 0u64;
        let mut laggard_rank = 0usize;
        let mut arr = [0u64; 4];
        for r in 0..self.tp.min(4) {
            let ns = self.arrive_ns[r].load(Ordering::Acquire);
            arr[r] = ns;
            if ns >= max_ns {
                max_ns = ns;
                laggard_rank = r;
            }
        }
        let laggard_was_cold = self.flag_slots[laggard_rank].load(Ordering::Acquire) != 0;
        let mut rank_wait_us = [0.0f64; 4];
        for r in 0..self.tp.min(4) {
            rank_wait_us[r] = (max_ns.saturating_sub(arr[r]) as f64) * 1e-3;
        }
        let mut all_d: [*const f32; 4] = [ptr::null(); 4];
        let mut n_d = 0usize;
        for r in 0..self.tp.min(4) {
            let p = self.cpu_delta_ptrs[r].load(Ordering::Acquire);
            if p != 0 {
                all_d[n_d] = p as *const f32;
                n_d += 1;
            }
        }
        let t1 = std::time::Instant::now();
        if self.tp == 4 {
            let o0 = self.out_ptrs[0].load(Ordering::Relaxed);
            let o1 = self.out_ptrs[1].load(Ordering::Relaxed);
            let o2 = self.out_ptrs[2].load(Ordering::Relaxed);
            let o3 = self.out_ptrs[3].load(Ordering::Relaxed);
            let i0 = self.in_ptrs[0].load(Ordering::Relaxed);
            let i1 = self.in_ptrs[1].load(Ordering::Relaxed);
            let i2 = self.in_ptrs[2].load(Ordering::Relaxed);
            let i3 = self.in_ptrs[3].load(Ordering::Relaxed);
            if len >= 65_536 {
                let half = (len + 1) / 2;
                let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
                let node = rank / 2;
                let (s_loc_mut, s_peer) = if node == 0 { (o0, o1) } else { (o2, o3) };
                let mut loc_d: [*const f32; 2] = [ptr::null(); 2];
                let mut n_loc = 0usize;
                for r in (node * 2)..(node * 2 + 2) {
                    let p = self.cpu_delta_ptrs[r].load(Ordering::Acquire);
                    if p != 0 {
                        loc_d[n_loc] = p as *const f32;
                        n_loc += 1;
                    }
                }
                let loc_a0 = loc_d[0] as usize;
                let loc_a1 = loc_d[1] as usize;
                if start < end {
                    let span = end - start;
                    pool.parallel_for_numa(rank, Some(node), span, 16_384, |lo, hi| unsafe {
                        let ds_arr = [loc_a0 as *const f32, loc_a1 as *const f32];
                        dyalith_cpu::cpu_moe_avx512::sum2_bf16_plus_deltas_inplace_avx512(
                            s_loc_mut as *mut u16,
                            s_peer as *const u16,
                            &ds_arr[..n_loc],
                            start + lo,
                            start + hi,
                        );
                    });
                }
                self.bar_mid.wait();
                let (s_loc, s_rem, d0, d1) = if node == 0 { (o0, o2, i0, i1) } else { (o2, o0, i2, i3) };
                if start < end {
                    let span = end - start;
                    pool.parallel_for_numa(rank, Some(node), span, 16_384, |lo, hi| unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum2_bf16_2dst_avx512(
                            s_loc as *const u16,
                            s_rem as *const u16,
                            d0 as *mut u16,
                            d1 as *mut u16,
                            start + lo,
                            start + hi,
                        );
                    });
                }
            } else if len >= 1_024 {
                let half = (len + 1) / 2;
                let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
                let (d0, d1) = if rank < 2 { (i0, i1) } else { (i2, i3) };
                if start < end {
                    unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum4_bf16_plus_deltas_2dst_avx512(
                            o0 as *const u16, o1 as *const u16, o2 as *const u16, o3 as *const u16,
                            &all_d[..n_d],
                            d0 as *mut u16, d1 as *mut u16,
                            start, end,
                        );
                    }
                }
            } else {
                let chunk = (len + 3) / 4;
                let start = (rank * chunk).min(len);
                let end = ((rank + 1) * chunk).min(len);
                if start < end {
                    unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum4_bf16_plus_deltas_4dst_avx512(
                            o0 as *const u16, o1 as *const u16, o2 as *const u16, o3 as *const u16,
                            &all_d[..n_d],
                            i0 as *mut u16, i1 as *mut u16, i2 as *mut u16, i3 as *mut u16,
                            start, end,
                        );
                    }
                }
            }
        } else {
            let chunk = (len + self.tp - 1) / self.tp;
            let start = (rank * chunk).min(len);
            let end = ((rank + 1) * chunk).min(len);
            if start < end {
                unsafe {
                    for idx in start..end {
                        let mut s = 0.0f32;
                        for r in 0..self.tp {
                            let p = self.out_ptrs[r].load(Ordering::Relaxed) as *const u16;
                            s += f32::from_bits((*p.add(idx) as u32) << 16);
                        }
                        for &dp in &all_d[..n_d] {
                            s += *dp.add(idx);
                        }
                        let b = s.to_bits();
                        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
                        for r in 0..self.tp {
                            let p = self.in_ptrs[r].load(Ordering::Relaxed) as *mut u16;
                            *p.add(idx) = out;
                        }
                    }
                }
            }
        }
        self.bar2.wait();
        let xfer_us = t1.elapsed().as_secs_f64() * 1e6;
        MoeArTiming {
            wait_gpu_us: if laggard_was_cold { 0.0 } else { wait_us },
            wait_cpu_us: if laggard_was_cold { wait_us } else { 0.0 },
            xfer_us,
            rank_wait_us,
            laggard_rank,
            laggard_was_cold,
        }
    }

    /// PR #23: **100% Order-Independent Ahrens–Demmel–Nguyen Exact `BinnedAcc32` Sum AllReduce**!
    ///
    /// Sums ALL `tp` GPU `BinnedAcc32` arrays (`out_ptrs[0..tp]`) + ALL optional CPU cold-expert `BinnedAcc32`
    /// arrays in exact radix-`2^40` fixed-grid arithmetic (`ExactDyadicSum`), rounds ONCE with exact IEEE-754 RNE
    /// to `f32` (or `bf16` when `out_bf16 == true`), and broadcasts identically to EVERY `in_ptrs[0..tp]`!
    /// Strictly invariant to expert placement (GPU vs CPU) and rank summation order!
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_sum_binned32_timed_with_delta(
        &self,
        rank: usize,
        len: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        my_was_cold: bool,
        out_bf16: bool,
        cpu_binned: Option<*const BinnedAcc32>,
    ) -> MoeArTiming {
        let t0 = std::time::Instant::now();
        let now_ns = self.epoch_t0.elapsed().as_nanos() as u64;
        self.arrive_ns[rank].store(now_ns, Ordering::Release);
        self.flag_slots[rank].store(usize::from(my_was_cold), Ordering::Release);
        self.cpu_delta_ptrs[rank].store(cpu_binned.map(|p| p as usize).unwrap_or(0), Ordering::Release);
        if self.tp > 1 {
            self.bar1.wait();
        }
        let wait_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut max_ns = 0u64;
        let mut laggard_rank = 0usize;
        let mut arr = [0u64; 4];
        for r in 0..self.tp.min(4) {
            let ns = self.arrive_ns[r].load(Ordering::Acquire);
            arr[r] = ns;
            if ns >= max_ns {
                max_ns = ns;
                laggard_rank = r;
            }
        }
        let laggard_was_cold = self.flag_slots[laggard_rank].load(Ordering::Acquire) != 0;
        let mut rank_wait_us = [0.0f64; 4];
        for r in 0..self.tp.min(4) {
            rank_wait_us[r] = (max_ns.saturating_sub(arr[r]) as f64) * 1e-3;
        }

        let mut gpu_ps = [0usize; 4];
        let mut in_ps = [0usize; 4];
        let mut cpu_ps = [0usize; 4];
        let mut n_cpu = 0usize;
        for r in 0..self.tp.min(4) {
            gpu_ps[r] = self.out_ptrs[r].load(Ordering::Relaxed) as usize;
            in_ps[r] = self.in_ptrs[r].load(Ordering::Relaxed) as usize;
            let cp = self.cpu_delta_ptrs[r].load(Ordering::Acquire);
            if cp != 0 {
                cpu_ps[n_cpu] = cp;
                n_cpu += 1;
            }
        }
        let tp = self.tp;
        let t1 = std::time::Instant::now();
        let chunk = (len + tp - 1) / tp;
        let start = (rank * chunk).min(len);
        let end = ((rank + 1) * chunk).min(len);
        if start < end {
            let span = end - start;
            let reduce_range = move |lo: usize, hi: usize| unsafe {
                for idx in (start + lo)..(start + hi) {
                    let mut acc = ExactDyadicSum::zero();
                    for r in 0..tp {
                        let p = (gpu_ps[r] as *const BinnedAcc32).add(idx);
                        acc.add_binned32(&*p);
                    }
                    for c in 0..n_cpu {
                        let p = (cpu_ps[c] as *const BinnedAcc32).add(idx);
                        acc.add_binned32(&*p);
                    }
                    let val_f32 = acc.to_f32_rne();
                    if out_bf16 {
                        let b16 = f32_to_bf16_rne(val_f32);
                        for r in 0..tp {
                            *(in_ps[r] as *mut u16).add(idx) = b16;
                        }
                    } else {
                        for r in 0..tp {
                            *(in_ps[r] as *mut f32).add(idx) = val_f32;
                        }
                    }
                }
            };
            if span >= 4_096 {
                let node = if tp == 4 { Some(rank / 2) } else { None };
                pool.parallel_for_numa(rank, node, span, 1_024, reduce_range);
            } else {
                reduce_range(0, span);
            }
        }
        if self.tp > 1 {
            self.bar2.wait();
        }
        let xfer_us = t1.elapsed().as_secs_f64() * 1e6;
        MoeArTiming {
            wait_gpu_us: if laggard_was_cold { 0.0 } else { wait_us },
            wait_cpu_us: if laggard_was_cold { wait_us } else { 0.0 },
            xfer_us,
            rank_wait_us,
            laggard_rank,
            laggard_was_cold,
        }
    }

    #[inline]
    pub fn all_reduce_sum_binned32_with_delta(
        &self,
        rank: usize,
        len: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        out_bf16: bool,
        cpu_binned: Option<*const BinnedAcc32>,
    ) {
        let _ = self.all_reduce_sum_binned32_timed_with_delta(rank, len, pool, false, out_bf16, cpu_binned);
    }

    /// PR #24: **Ultra-Fast `16 B` `BinnedAcc16` Order-Independent Exact Hub AllReduce**!
    ///
    /// - `2.0×` less PCIe D2H traffic than `BinnedAcc32` (`16 B` vs `32 B` = 1× `STG.E.128`!).
    /// - Per-token `cpu_tok_mask` skips zero CPU buffers completely (`n_src` drops `8 -> 4` on non-cold tokens!).
    /// - Direct raw-pointer branchless same-bin reduction (`exact_sum_binned16_ptrs_to_f32_rne`, ZERO stack copy,
    ///   ZERO `rem_euclid`, software prefetch ahead of PCIe/UPI cache lines)!
    /// - 100% invariant to `EP=4` vs `TP=4` (`4×576`) vs `Divisible Expert` (`192/384`) placement & order!
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_sum_binned16_timed_with_delta(
        &self,
        rank: usize,
        m: usize,
        hidden: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        my_was_cold: bool,
        out_bf16: bool,
        cpu_binned: Option<*const BinnedAcc16>,
        cpu_tok_mask: u32,
    ) -> MoeArTiming {
        let len = m * hidden;
        let t0 = std::time::Instant::now();
        let now_ns = self.epoch_t0.elapsed().as_nanos() as u64;
        self.arrive_ns[rank].store(now_ns, Ordering::Release);
        self.flag_slots[rank].store(usize::from(my_was_cold), Ordering::Release);
        self.cpu_delta_ptrs[rank].store(cpu_binned.map(|p| p as usize).unwrap_or(0), Ordering::Release);
        self.cpu_tok_masks[rank].store(cpu_tok_mask, Ordering::Release);
        if self.tp > 1 {
            self.bar1.wait();
        }
        let wait_us = t0.elapsed().as_secs_f64() * 1e6;

        let mut max_ns = 0u64;
        let mut laggard_rank = 0usize;
        let mut arr = [0u64; 4];
        for r in 0..self.tp.min(4) {
            let ns = self.arrive_ns[r].load(Ordering::Acquire);
            arr[r] = ns;
            if ns >= max_ns {
                max_ns = ns;
                laggard_rank = r;
            }
        }
        let laggard_was_cold = self.flag_slots[laggard_rank].load(Ordering::Acquire) != 0;
        let mut rank_wait_us = [0.0f64; 4];
        for r in 0..self.tp.min(4) {
            rank_wait_us[r] = (max_ns.saturating_sub(arr[r]) as f64) * 1e-3;
        }

        let tp = self.tp;
        let tp_c = tp.min(4);
        let mut gpu_ps = [0usize; 4];
        let mut cpu_ps = [0usize; 4];
        let mut cpu_masks = [0u32; 4];
        let mut in_ps = [0usize; 4];
        for r in 0..tp_c {
            gpu_ps[r] = self.out_ptrs[r].load(Ordering::Relaxed) as usize;
            cpu_ps[r] = self.cpu_delta_ptrs[r].load(Ordering::Acquire);
            cpu_masks[r] = self.cpu_tok_masks[r].load(Ordering::Acquire);
            in_ps[r] = self.in_ptrs[r].load(Ordering::Relaxed) as usize;
        }

        // Helper: build active source pointers for token `ti` (skips zero `cpu_binned` buffers completely!).
        #[inline(always)]
        fn build_tok_srcs(
            ti: usize,
            tp_c: usize,
            gpu_ps: &[usize; 4],
            cpu_ps: &[usize; 4],
            cpu_masks: &[u32; 4],
        ) -> ([usize; 8], usize) {
            let mut src_ps = [0usize; 8];
            let mut n_src = 0usize;
            for r in 0..tp_c {
                src_ps[n_src] = gpu_ps[r];
                n_src += 1;
            }
            for r in 0..tp_c {
                let cp = cpu_ps[r];
                if cp != 0 && (ti >= 32 || ((cpu_masks[r] >> ti) & 1) != 0) {
                    src_ps[n_src] = cp;
                    n_src += 1;
                }
            }
            (src_ps, n_src)
        }

        let t1 = std::time::Instant::now();
        if tp == 4 {
            let node = rank / 2;
            let use_socket_pre = self.b16_pre_enabled && len >= 10_240 && (len & 7) == 0 && (hidden & 7) == 0;
            // Align `half` to a multiple of 8 so Stage-1/2 `fb` bitmask bytes (`idx >> 3`) are 100% disjoint!
            let half = (((len + 1) / 2) + 7) & !7;
            let half = half.min(len);
            let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
            let (d0, d1) = if node == 0 { (in_ps[0], in_ps[1]) } else { (in_ps[2], in_ps[3]) };

            if use_socket_pre {
                let use_ci64 = self.compact_i64_ar_enabled.load(Ordering::Acquire);
                // Ensure NUMA-local pre-reduce slab is allocated & first-touched by each socket's even rank (`R0/R2`)!
                if (rank & 1) == 0 {
                    self.ensure_socket_b16_slab(node, len);
                }
                if self.socket_b16_caps[node].load(Ordering::Acquire) < len {
                    self.ensure_socket_b16_slab(node, len);
                }
                let my_pre = self.socket_b16_pre_ptrs[node].load(Ordering::Acquire);
                let my_fb = self.socket_b16_fb_ptrs[node].load(Ordering::Acquire);
                // Stage 1 (100% NUMA-local, 0 UPI reads): reduce `(gpu[node*2..+2], cpu[node*2..+2]) -> socket_pre[node]`!
                // When PR #40 `CompactI64(Q=-44)` is active, writes `8 B/elem` (inline `i64::MIN` escape, 0 `fb` bytes!).
                if start < end {
                    let span8 = (end - start) / 8;
                    let stage1 = move |lo8: usize, hi8: usize| unsafe {
                        let mut cur = start + lo8 * 8;
                        let lim = start + hi8 * 8;
                        while cur < lim {
                            let ti = cur / hidden;
                            let tok_end = ((ti + 1) * hidden).min(lim);
                            let mut loc_ps = [0usize; 8];
                            let mut n_loc = 0usize;
                            let r0 = node * 2;
                            loc_ps[n_loc] = gpu_ps[r0]; n_loc += 1;
                            loc_ps[n_loc] = gpu_ps[r0 + 1]; n_loc += 1;
                            for r in r0..(r0 + 2) {
                                let cp = cpu_ps[r];
                                if cp != 0 && (ti >= 32 || ((cpu_masks[r] >> ti) & 1) != 0) {
                                    loc_ps[n_loc] = cp;
                                    n_loc += 1;
                                }
                            }
                            if use_ci64 {
                                dyalith_exact_moe::compact_i64_ar::compact_i64_stage1_from_binned16(
                                    &loc_ps,
                                    n_loc,
                                    my_pre as *mut i64,
                                    cur,
                                    tok_end,
                                );
                            } else {
                                dyalith_exact_moe::exact_moe::exact_sum_binned16_range_to_pre(
                                    &loc_ps,
                                    n_loc,
                                    my_pre as *mut BinnedAcc16,
                                    my_fb as *mut u8,
                                    cur,
                                    tok_end,
                                );
                            }
                            cur = tok_end;
                        }
                    };
                    if span8 >= 320 {
                        pool.parallel_for_numa(rank, Some(node), span8, 128, stage1);
                    } else {
                        stage1(0, span8);
                    }
                }
                self.bar_mid.wait();
                // Stage 2: ONLY 2 streams (`my_pre` local + `rem_pre` remote):
                // - `CompactI64`: `8 B/elem` over UPI (`2×` less UPI traffic vs `BinnedAcc16`!), AVX-512 `vpaddq` + certified RNE!
                // - `BinnedAcc16`: `16 B/elem` + `fb` bitmask (PR #27 legacy A/B baseline).
                let rem_node = 1 - node;
                let rem_pre = self.socket_b16_pre_ptrs[rem_node].load(Ordering::Acquire);
                let rem_fb = self.socket_b16_fb_ptrs[rem_node].load(Ordering::Acquire);
                if start < end {
                    let span8 = (end - start) / 8;
                    let esc_ctr_ptr = &self.compact_i64_escapes as *const AtomicU64 as usize;
                    let stage2 = move |lo8: usize, hi8: usize| unsafe {
                        let mut cur = start + lo8 * 8;
                        let lim = start + hi8 * 8;
                        let esc_ctr = &*(esc_ctr_ptr as *const AtomicU64);
                        while cur < lim {
                            let ti = cur / hidden;
                            let tok_end = ((ti + 1) * hidden).min(lim);
                            let (raw_ps, raw_n) = build_tok_srcs(ti, 4, &gpu_ps, &cpu_ps, &cpu_masks);
                            if use_ci64 {
                                dyalith_exact_moe::compact_i64_ar::compact_i64_stage2_2dst(
                                    my_pre as *const i64,
                                    rem_pre as *const i64,
                                    &raw_ps,
                                    raw_n,
                                    d0,
                                    d1,
                                    out_bf16,
                                    cur,
                                    tok_end,
                                    Some(esc_ctr),
                                );
                            } else {
                                dyalith_exact_moe::exact_moe::exact_sum_binned16_stage2_2dst(
                                    my_pre as *const BinnedAcc16,
                                    rem_pre as *const BinnedAcc16,
                                    my_fb as *const u8,
                                    rem_fb as *const u8,
                                    &raw_ps,
                                    raw_n,
                                    d0,
                                    d1,
                                    out_bf16,
                                    cur,
                                    tok_end,
                                );
                            }
                            cur = tok_end;
                        }
                    };
                    if span8 >= 320 {
                        pool.parallel_for_numa(rank, Some(node), span8, 128, stage2);
                    } else {
                        stage2(0, span8);
                    }
                }
            } else if start < end {
                // `M = 1` (`5120` elems, L2-resident): 1-stage AVX-512 8-wide directly into local `(d0, d1)`!
                let span = end - start;
                let reduce_range = move |lo: usize, hi: usize| unsafe {
                    let mut cur = start + lo;
                    let lim = start + hi;
                    while cur < lim {
                        let ti = cur / hidden;
                        let tok_end = ((ti + 1) * hidden).min(lim);
                        let (src_ps, n_src) = build_tok_srcs(ti, 4, &gpu_ps, &cpu_ps, &cpu_masks);
                        dyalith_exact_moe::exact_moe::exact_sum_binned16_range_2dst(
                            &src_ps, n_src, d0, d1, out_bf16, cur, tok_end,
                        );
                        cur = tok_end;
                    }
                };
                if (span & 7) == 0 && span >= 2_560 {
                    pool.parallel_for_numa(rank, Some(node), span / 8, 128, move |lo8, hi8| {
                        reduce_range(lo8 * 8, hi8 * 8);
                    });
                } else if span >= 2_560 {
                    pool.parallel_for_numa(rank, Some(node), span, 1_024, reduce_range);
                } else {
                    reduce_range(0, span);
                }
            }
        } else {
            let chunk = (len + tp - 1) / tp;
            let start = (rank * chunk).min(len);
            let end = ((rank + 1) * chunk).min(len);
            if start < end {
                let span = end - start;
                let reduce_range = move |lo: usize, hi: usize| unsafe {
                    let mut cur = start + lo;
                    let lim = start + hi;
                    while cur < lim {
                        let ti = cur / hidden;
                        let tok_end = ((ti + 1) * hidden).min(lim);
                        let (src_ps, n_src) = build_tok_srcs(ti, tp_c, &gpu_ps, &cpu_ps, &cpu_masks);
                        for idx in cur..tok_end {
                            let val_f32 = dyalith_exact_moe::exact_moe::exact_sum_binned16_ptrs_to_f32_rne(&src_ps, n_src, idx);
                            if out_bf16 {
                                let b16 = f32_to_bf16_rne(val_f32);
                                for r in 0..tp {
                                    *(in_ps[r] as *mut u16).add(idx) = b16;
                                }
                            } else {
                                for r in 0..tp {
                                    *(in_ps[r] as *mut f32).add(idx) = val_f32;
                                }
                            }
                        }
                        cur = tok_end;
                    }
                };
                if span >= 2_560 {
                    pool.parallel_for_numa(rank, None, span, 1_024, reduce_range);
                } else {
                    reduce_range(0, span);
                }
            }
        }
        if self.tp > 1 {
            self.bar2.wait();
        }
        let xfer_us = t1.elapsed().as_secs_f64() * 1e6;
        MoeArTiming {
            wait_gpu_us: if laggard_was_cold { 0.0 } else { wait_us },
            wait_cpu_us: if laggard_was_cold { wait_us } else { 0.0 },
            xfer_us,
            rank_wait_us,
            laggard_rank,
            laggard_was_cold,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn all_reduce_sum_binned16_with_delta(
        &self,
        rank: usize,
        m: usize,
        hidden: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        out_bf16: bool,
        cpu_binned: Option<*const BinnedAcc16>,
        cpu_tok_mask: u32,
    ) {
        let _ = self.all_reduce_sum_binned16_timed_with_delta(
            rank, m, hidden, pool, false, out_bf16, cpu_binned, cpu_tok_mask,
        );
    }

    /// Timed 3-way decomposed `BF16` Sum AllReduce + exact per-rank arrival slack & laggard `(gpu/cpu)` attribution!
    pub fn all_reduce_sum_bf16_timed(
        &self,
        rank: usize,
        len: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        my_was_cold: bool,
    ) -> MoeArTiming {
        if self.tp <= 1 {
            let t0 = std::time::Instant::now();
            self.all_reduce_sum_bf16_offset(rank, 0, len, pool);
            return MoeArTiming {
                xfer_us: t0.elapsed().as_secs_f64() * 1e6,
                ..Default::default()
            };
        }
        let t0 = std::time::Instant::now();
        let now_ns = self.epoch_t0.elapsed().as_nanos() as u64;
        self.arrive_ns[rank].store(now_ns, Ordering::Release);
        self.flag_slots[rank].store(usize::from(my_was_cold), Ordering::Release);
        self.bar1.wait();
        let wait_us = t0.elapsed().as_secs_f64() * 1e6;
        let mut max_ns = 0u64;
        let mut laggard_rank = 0usize;
        let mut arr = [0u64; 4];
        for r in 0..self.tp.min(4) {
            let ns = self.arrive_ns[r].load(Ordering::Acquire);
            arr[r] = ns;
            if ns >= max_ns {
                max_ns = ns;
                laggard_rank = r;
            }
        }
        let laggard_was_cold = self.flag_slots[laggard_rank].load(Ordering::Acquire) != 0;
        let mut rank_wait_us = [0.0f64; 4];
        for r in 0..self.tp.min(4) {
            rank_wait_us[r] = (max_ns.saturating_sub(arr[r]) as f64) * 1e-3;
        }
        let t1 = std::time::Instant::now();
        if self.tp == 4 {
            let o0 = self.out_ptrs[0].load(Ordering::Relaxed);
            let o1 = self.out_ptrs[1].load(Ordering::Relaxed);
            let o2 = self.out_ptrs[2].load(Ordering::Relaxed);
            let o3 = self.out_ptrs[3].load(Ordering::Relaxed);
            let i0 = self.in_ptrs[0].load(Ordering::Relaxed);
            let i1 = self.in_ptrs[1].load(Ordering::Relaxed);
            let i2 = self.in_ptrs[2].load(Ordering::Relaxed);
            let i3 = self.in_ptrs[3].load(Ordering::Relaxed);
            if len >= 65_536 {
                let half = (len + 1) / 2;
                let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
                let node = rank / 2;
                let (s_loc_mut, s_peer) = if node == 0 { (o0, o1) } else { (o2, o3) };
                if start < end {
                    let span = end - start;
                    pool.parallel_for_numa(rank, Some(node), span, 16_384, |lo, hi| unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum2_bf16_inplace_avx512(
                            s_loc_mut as *mut u16,
                            s_peer as *const u16,
                            start + lo,
                            start + hi,
                        );
                    });
                }
                self.bar_mid.wait();
                let (s_loc, s_rem, d0, d1) = if node == 0 {
                    (o0, o2, i0, i1)
                } else {
                    (o2, o0, i2, i3)
                };
                if start < end {
                    let span = end - start;
                    pool.parallel_for_numa(rank, Some(node), span, 16_384, |lo, hi| unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum2_bf16_2dst_avx512(
                            s_loc as *const u16,
                            s_rem as *const u16,
                            d0 as *mut u16,
                            d1 as *mut u16,
                            start + lo,
                            start + hi,
                        );
                    });
                }
            } else if len >= 1_024 {
                let half = (len + 1) / 2;
                let (start, end) = if (rank & 1) == 0 { (0, half) } else { (half, len) };
                let (d0, d1) = if rank < 2 { (i0, i1) } else { (i2, i3) };
                if start < end {
                    unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum4_bf16_2dst_avx512(
                            o0 as *const u16, o1 as *const u16, o2 as *const u16, o3 as *const u16,
                            d0 as *mut u16, d1 as *mut u16,
                            start, end,
                        );
                    }
                }
            } else {
                let chunk = (len + 3) / 4;
                let start = (rank * chunk).min(len);
                let end = ((rank + 1) * chunk).min(len);
                if start < end {
                    unsafe {
                        dyalith_cpu::cpu_moe_avx512::sum4_bf16_avx512(
                            o0 as *const u16, o1 as *const u16, o2 as *const u16, o3 as *const u16,
                            i0 as *mut u16, i1 as *mut u16, i2 as *mut u16, i3 as *mut u16,
                            start, end,
                        );
                    }
                }
            }
        } else {
            let chunk = (len + self.tp - 1) / self.tp;
            let start = (rank * chunk).min(len);
            let end = ((rank + 1) * chunk).min(len);
            if start < end {
                unsafe {
                    for idx in start..end {
                        let mut s = 0.0f32;
                        for r in 0..self.tp {
                            let p = self.out_ptrs[r].load(Ordering::Relaxed) as *const u16;
                            s += f32::from_bits((*p.add(idx) as u32) << 16);
                        }
                        let b = s.to_bits();
                        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
                        for r in 0..self.tp {
                            let p = self.in_ptrs[r].load(Ordering::Relaxed) as *mut u16;
                            *p.add(idx) = out;
                        }
                    }
                }
            }
        }
        self.bar2.wait();
        let xfer_us = t1.elapsed().as_secs_f64() * 1e6;
        MoeArTiming {
            wait_gpu_us: if laggard_was_cold { 0.0 } else { wait_us },
            wait_cpu_us: if laggard_was_cold { wait_us } else { 0.0 },
            xfer_us,
            rank_wait_us,
            laggard_rank,
            laggard_was_cold,
        }
    }

    /// Fused parallel NUMA-local `AllGather + Transpose` of `[m, n_loc]` BF16 shards at `byte_off`
    /// (`0` or `AR_PING_STRIDE` for 2-slot full-duplex Engram pipelining, ZERO cross-UPI writes!).
    pub fn all_gather_transpose_bf16_offset(
        &self,
        rank: usize,
        byte_off: usize,
        m: usize,
        n_loc: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
    ) {
        let total_n = self.tp * n_loc;
        if self.tp <= 1 {
            unsafe {
                let src = (self.out_ptrs[0].load(Ordering::Acquire) + byte_off) as *const u16;
                let dst = (self.in_ptrs[0].load(Ordering::Acquire) + byte_off) as *mut u16;
                if src != dst {
                    ptr::copy_nonoverlapping(src, dst, m * n_loc);
                }
            }
            return;
        }
        self.bar1.wait();
        let mut outs = [0usize; 4];
        for r in 0..self.tp {
            outs[r] = self.out_ptrs[r].load(Ordering::Relaxed) + byte_off;
        }
        let dst_ptr = self.in_ptrs[rank].load(Ordering::Relaxed) + byte_off;
        let tp = self.tp;
        let node = if tp == 4 { Some(rank / 2) } else { None };
        pool.parallel_for_numa(rank, node, m, 4, |lo, hi| {
            for mi in lo..hi {
                for r in 0..tp {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            (outs[r] as *const u16).add(mi * n_loc),
                            (dst_ptr as *mut u16).add(mi * total_n + r * n_loc),
                            n_loc,
                        );
                    }
                }
            }
        });
        self.bar2.wait();
    }

    /// Fused parallel `AllGather + Transpose` of `[m, n_loc]` BF16 shards directly from `out_ptrs[0..tp]`
    /// into `in_ptrs[rank]` as contiguous `[m, tp * n_loc]` BF16 (eliminates 1 full memcpy + 1 barrier in Engram!).
    pub fn all_gather_transpose_bf16_parallel(
        &self,
        rank: usize,
        m: usize,
        n_loc: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
    ) {
        self.all_gather_transpose_bf16_offset(rank, 0, m, n_loc, pool);
    }

    /// Fused parallel `AllGather + Transpose` of `[m, n_loc]` FP32 shards directly from `out_ptrs[0..tp]`
    /// into `in_ptrs[rank]` as contiguous `[m, tp * n_loc]` FP32 (`0` heap allocs, bit-exact FP32!).
    pub fn all_gather_transpose_f32_parallel(
        &self,
        rank: usize,
        m: usize,
        n_loc: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
    ) {
        self.all_gather_transpose_bf16_offset(rank, 0, m, n_loc * 2, pool);
    }

    /// Multi-core NUMA-local parallel Broadcast of `n_bytes` from Rank 0's `ar_out` to EVERY rank's `ar_in`!
    pub fn broadcast_from_rank0_parallel(
        &self,
        rank: usize,
        n_bytes: usize,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
    ) {
        if self.tp <= 1 || n_bytes < 262_144 {
            self.broadcast_from_rank0(rank, n_bytes);
            return;
        }
        self.bar1.wait();
        let src = self.out_ptrs[0].load(Ordering::Relaxed);
        let dst = self.in_ptrs[rank].load(Ordering::Relaxed);
        let node = if self.tp == 4 { Some(rank / 2) } else { None };
        pool.parallel_for_numa(rank, node, n_bytes, 65_536, |lo, hi| unsafe {
            ptr::copy_nonoverlapping((src as *const u8).add(lo), (dst as *mut u8).add(lo), hi - lo);
        });
        self.bar2.wait();
    }
    /// every rank receives `[rank0_chunk, rank1_chunk, ...]` (`tp * chunk_len` floats) in `in_ptrs[r]`.
    pub fn all_gather_f32(&self, rank: usize, chunk_len: usize) {
        if self.tp <= 1 {
            unsafe {
                let src = self.out_ptrs[0].load(Ordering::Acquire) as *const f32;
                let dst = self.in_ptrs[0].load(Ordering::Acquire) as *mut f32;
                if src != dst {
                    ptr::copy_nonoverlapping(src, dst, chunk_len);
                }
            }
            return;
        }
        self.ag_chunk_lens[rank].store(chunk_len, Ordering::Release);
        self.bar1.wait();
        for r in 0..self.tp {
            let peer_len = self.ag_chunk_lens[r].load(Ordering::Acquire);
            assert!(
                peer_len == chunk_len,
                "AllReduceHub::all_gather_f32 rank-divergent chunk_len: rank {rank} has {chunk_len}, rank {r} has {peer_len} (tp={})",
                self.tp
            );
        }
        unsafe {
            let src = self.out_ptrs[rank].load(Ordering::Relaxed) as *const f32;
            let dst_off = rank * chunk_len;
            for p in 0..self.tp {
                let dst = (self.in_ptrs[p].load(Ordering::Relaxed) as *mut f32).add(dst_off);
                ptr::copy_nonoverlapping(src, dst, chunk_len);
            }
        }
        self.bar2.wait();
    }

    /// Ultra-fast 8-byte global argmax across sharded `lm_head` / `markov_head` vocab slices (`< 1 µs`!).
    pub fn all_reduce_argmax(&self, rank: usize, local_val: f32, global_id: u32) -> (f32, u32) {
        let packed = ((local_val.to_bits() as u64) << 32) | (global_id as u64);
        self.argmax_slots[rank].store(packed, Ordering::Release);
        self.bar1.wait();
        let mut best_val = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        for r in 0..self.tp {
            let p = self.argmax_slots[r].load(Ordering::Acquire);
            let v = f32::from_bits((p >> 32) as u32);
            let id = (p & 0xFFFF_FFFF) as u32;
            if v > best_val || (v == best_val && id < best_id) {
                best_val = v;
                best_id = id;
            }
        }
        self.bar2.wait();
        (best_val, best_id)
    }

    /// Ultra-fast 16-byte global top-2 argmax across sharded vocab slices (`< 1 µs`!):
    /// returns exact `(global_top1_val, global_top1_id, global_top2_val, global_top2_id)` with lowest-id tie-break!
    pub fn all_reduce_argmax2(
        &self,
        rank: usize,
        local_v1: f32,
        global_id1: u32,
        local_v2: f32,
        global_id2: u32,
    ) -> (f32, u32, f32, u32) {
        let p1 = ((local_v1.to_bits() as u64) << 32) | (global_id1 as u64);
        let p2 = ((local_v2.to_bits() as u64) << 32) | (global_id2 as u64);
        self.argmax_slots[rank].store(p1, Ordering::Release);
        self.argmax_sec_slots[rank].store(p2, Ordering::Release);
        self.bar1.wait();
        let mut best_val = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        let mut sec_val = f32::NEG_INFINITY;
        let mut sec_id = 0u32;
        let mut consider = |v: f32, id: u32| {
            if v > best_val || (v == best_val && id < best_id) {
                sec_val = best_val;
                sec_id = best_id;
                best_val = v;
                best_id = id;
            } else if v > sec_val || (v == sec_val && id < sec_id) {
                sec_val = v;
                sec_id = id;
            }
        };
        for r in 0..self.tp {
            let w1 = self.argmax_slots[r].load(Ordering::Acquire);
            let v1 = f32::from_bits((w1 >> 32) as u32);
            let id1 = (w1 & 0xFFFF_FFFF) as u32;
            let w2 = self.argmax_sec_slots[r].load(Ordering::Acquire);
            let v2 = f32::from_bits((w2 >> 32) as u32);
            let id2 = (w2 & 0xFFFF_FFFF) as u32;
            consider(v1, id1);
            if v2 > f32::NEG_INFINITY {
                consider(v2, id2);
            }
        }
        self.bar2.wait();
        (best_val, best_id, sec_val, sec_id)
    }

    /// PR #27 Pillar 4: Zero-extra-PCIe global Top-4 gather from per-rank `(best_v, best_i, sec_v, sec_i)`
    /// already written by `emit_argmax_rows_f32_sm70` (`< 1 µs`!): returns exact `(global_top1_id, [t1, t2, t3, t4], n_valid)`.
    pub fn all_reduce_top4_from_top2(
        &self,
        rank: usize,
        local_v1: f32,
        global_id1: u32,
        local_v2: f32,
        global_id2: u32,
    ) -> (u32, [u32; 4], usize) {
        let p1 = ((local_v1.to_bits() as u64) << 32) | (global_id1 as u64);
        let p2 = ((local_v2.to_bits() as u64) << 32) | (global_id2 as u64);
        self.argmax_slots[rank].store(p1, Ordering::Release);
        self.argmax_sec_slots[rank].store(p2, Ordering::Release);
        self.bar1.wait();
        let mut cands = [(f32::NEG_INFINITY, u32::MAX); 8];
        let mut nc = 0usize;
        for r in 0..self.tp.min(4) {
            let w1 = self.argmax_slots[r].load(Ordering::Acquire);
            let v1 = f32::from_bits((w1 >> 32) as u32);
            let id1 = (w1 & 0xFFFF_FFFF) as u32;
            cands[nc] = (v1, id1);
            nc += 1;
            let w2 = self.argmax_sec_slots[r].load(Ordering::Acquire);
            let v2 = f32::from_bits((w2 >> 32) as u32);
            let id2 = (w2 & 0xFFFF_FFFF) as u32;
            if v2 > f32::NEG_INFINITY && id2 != id1 {
                cands[nc] = (v2, id2);
                nc += 1;
            }
        }
        self.bar2.wait();
        // Sort descending by logit value, lowest-id tie-break (identical to `all_reduce_argmax`!)
        let slice = &mut cands[..nc];
        for i in 1..slice.len() {
            let mut j = i;
            while j > 0 {
                let (va, ia) = slice[j - 1];
                let (vb, ib) = slice[j];
                if vb > va || (vb == va && ib < ia) {
                    slice.swap(j - 1, j);
                    j -= 1;
                } else {
                    break;
                }
            }
        }
        let mut top4 = [0u32; 4];
        let mut n_out = 0usize;
        for &(v, id) in slice.iter() {
            if v <= f32::NEG_INFINITY || id == u32::MAX {
                break;
            }
            if !top4[..n_out].contains(&id) {
                top4[n_out] = id;
                n_out += 1;
                if n_out == 4 {
                    break;
                }
            }
        }
        let best_id = if n_out > 0 { top4[0] } else { global_id1 };
        (best_id, top4, n_out)
    }

    /// Broadcast `n_bytes` from Rank 0's `ar_out` to EVERY rank's `ar_in` (used for Engram lookup:
    /// ONLY Rank 0 touches the 203 GB host Engram table, cutting HDD/RAM lookups by 4×!).
    pub fn broadcast_from_rank0(&self, rank: usize, n_bytes: usize) {
        if self.tp <= 1 {
            unsafe {
                let src = self.out_ptrs[0].load(Ordering::Acquire) as *const u8;
                let dst = self.in_ptrs[0].load(Ordering::Acquire) as *mut u8;
                if src != dst {
                    ptr::copy_nonoverlapping(src, dst, n_bytes);
                }
            }
            return;
        }
        self.bar1.wait();
        unsafe {
            let src = self.out_ptrs[0].load(Ordering::Relaxed) as *const u8;
            let dst = self.in_ptrs[rank].load(Ordering::Relaxed) as *mut u8;
            ptr::copy_nonoverlapping(src, dst, n_bytes);
        }
        self.bar2.wait();
    }
}
