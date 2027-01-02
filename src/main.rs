//! Pure-Rust Volta (GV100 / sm_70) Tensor Core (`HMMA.884`) runner with ZERO CUDA libraries.
//!
//! Modes:
//!   --probe                     Enumerate GPUs, open Volta channel, verify 0xC3C0/0xC3B5 + DMA copy
//!   --hmma16                    Run 100% pure-Rust emitted sm_70 HMMA.884 16x16x16 Tensor Core matmul
//!   --gemm <cubin> [M N K it]   Run SpinorCoreLM 128x128x32 HMMA.884 GEMM cubin without libcuda/cuBLAS

use std::env;
#[cfg(feature = "nvidia-sm70")]
use std::fs;
#[cfg(feature = "nvidia-sm70")]
use std::path::Path;

#[allow(dead_code)]
fn feature_disabled(flag: &str, feat: &str) -> Result<(), String> {
    Err(format!(
        "{flag} is not compiled into this binary; rebuild with `--features {feat}`"
    ))
}

#[cfg(any(
    feature = "nvidia-sm5x-sm6x",
    feature = "nvidia-sm70",
    feature = "nvidia-sm75",
    feature = "nvidia-sm8x",
    feature = "nvidia-sm89",
    feature = "nvidia-sm120"
))]
fn run_probe_nvidia(gpu: Option<usize>) -> Result<(), String> {
    use volta_tc_nocuda::volta_dev::{enumerate_cards, VoltaDevice};
    println!("=== Enumerating NVIDIA GPUs directly via /dev/nvidiactl (ZERO libcuda.so) ===");
    for c in enumerate_cards()? {
        println!(
            "  /dev/nvidia{:<2} | PCI {:02x}:{:02x}.0 | id=0x{:04x} | {:5} MiB | {}",
            c.minor,
            c.pci_bus,
            c.pci_slot,
            c.device_id,
            c.fb_mib,
            c.arch_label()
        );
    }
    let mut dev = VoltaDevice::open_any_with_maxwell(gpu)?;
    let (u_cls, g_cls, c_cls, d_cls) = dev.rm_classes();
    println!(
        "[OK] Opened /dev/nvidia{} ({}) | {} MiB | driver=R{} | family={:?} | sm_version=0x{:x} sass=0x{:02x} SMs={} | dual_ce={} | classes: usermode=0x{:04X} gpfifo=0x{:04X} compute=0x{:04X} dma=0x{:04X}",
        dev.card.minor,
        dev.card.arch_label(),
        dev.card.fb_mib,
        dev.driver_major(),
        dev.family(),
        dev.sm_version(),
        dev.sass_version(),
        dev.sm_count(),
        dev.has_dual_ce(),
        u_cls,
        g_cls,
        c_cls,
        d_cls,
    );

    // 1. 4 KiB DMA H2D -> D2H roundtrip check
    let n = 4096usize;
    let h_src = dev.alloc_sysmem(n)?;
    let d_buf = dev.alloc_vram(n)?;
    let h_dst = dev.alloc_sysmem(n)?;
    for (i, b) in dev.buf_mut(h_src).as_mut_slice().iter_mut().enumerate() {
        *b = ((i * 73 + 19) & 0xFF) as u8;
    }
    let (s_va, d_va, dst_va) = (dev.buf(h_src).gpu_va, dev.buf(d_buf).gpu_va, dev.buf(h_dst).gpu_va);
    dev.dma_copy(d_va, s_va, n)?;
    dev.dma_copy(dst_va, d_va, n)?;
    let ok = dev.buf(h_src).as_slice() == dev.buf(h_dst).as_slice();
    println!(
        "[{}] DMA (0x{:04X}) 4 KiB Sysmem -> VRAM -> Sysmem roundtrip",
        if ok { "PASS" } else { "FAIL" },
        d_cls
    );
    if !ok {
        return Err("DMA copy mismatch".into());
    }

    // 2. 16 MiB PCIe H2D & D2H bandwidth check
    let big = 16 * 1024 * 1024usize;
    let hb_src = dev.alloc_sysmem(big)?;
    let db_buf = dev.alloc_vram(big)?;
    let hb_dst = dev.alloc_sysmem(big)?;
    for (i, chunk) in dev.buf_mut(hb_src).as_mut_slice().chunks_exact_mut(4).enumerate() {
        let v = (i as u32).wrapping_mul(0x9E37_79B1) ^ 0xA5A5_5A5A;
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    let (bs_va, bd_va, bdst_va) = (dev.buf(hb_src).gpu_va, dev.buf(db_buf).gpu_va, dev.buf(hb_dst).gpu_va);
    dev.dma_copy(bd_va, bs_va, big)?;
    dev.dma_copy(bdst_va, bd_va, big)?;
    let big_ok = dev.buf(hb_src).as_slice() == dev.buf(hb_dst).as_slice();
    let iters = 16usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        dev.dma_copy(bd_va, bs_va, big)?;
    }
    let h2d_gbs = (big as f64 * iters as f64) / t0.elapsed().as_secs_f64() / 1e9;
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        dev.dma_copy(bdst_va, bd_va, big)?;
    }
    let d2h_gbs = (big as f64 * iters as f64) / t1.elapsed().as_secs_f64() / 1e9;
    println!(
        "[{}] DMA (0x{:04X}) 16 MiB PCIe H2D={:.2} GB/s | D2H={:.2} GB/s | bit-exact={}",
        if big_ok { "PASS" } else { "FAIL" },
        d_cls,
        h2d_gbs,
        d2h_gbs,
        big_ok
    );
    if !big_ok {
        return Err("16 MiB DMA copy mismatch".into());
    }
    Ok(())
}

#[cfg(any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))]
fn run_probe_amd() -> Result<(), String> {
    #[cfg(feature = "verify")]
    {
        return volta_tc_nocuda::amd_live::run_amd_probe_cli();
    }
    #[cfg(not(feature = "verify"))]
    {
        let topo = dyalith_hal_amdkfd::topology::KfdTopology::discover_system()?;
        let gpus = topo.gpu_nodes();
        println!("=== Enumerating AMD GPUs directly via /dev/kfd (ZERO ROCm) ===");
        for n in &gpus {
            let arch = n.gfx_target_version.arch_tag().unwrap_or("unsupported");
            let vram_gib = n.total_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "  node {} (gpu_id={}) | {} | {} | {:.2} GiB VRAM | {} CUs | wave={}",
                n.node_id,
                n.gpu_id,
                n.device_name().unwrap_or(n.name.as_str()),
                arch,
                vram_gib,
                n.cu_count(),
                n.wave_front_size
            );
        }
        println!("[OK] Found {} AMD GPU node(s) via /dev/kfd.", gpus.len());
        Ok(())
    }
}

fn run_probe_unified(gpu: Option<usize>) -> Result<(), String> {
    let mut found_any = false;
    #[cfg(any(
        feature = "nvidia-sm5x-sm6x",
        feature = "nvidia-sm70",
        feature = "nvidia-sm75",
        feature = "nvidia-sm8x",
        feature = "nvidia-sm89",
        feature = "nvidia-sm120"
    ))]
    if std::path::Path::new("/dev/nvidiactl").exists() {
        let cards = volta_tc_nocuda::volta_dev::enumerate_cards()?;
        if !cards.is_empty() {
            found_any = true;
            run_probe_nvidia(gpu)?;
        }
    }
    #[cfg(not(any(
        feature = "nvidia-sm5x-sm6x",
        feature = "nvidia-sm70",
        feature = "nvidia-sm75",
        feature = "nvidia-sm8x",
        feature = "nvidia-sm89",
        feature = "nvidia-sm120"
    )))]
    let _ = gpu;

    #[cfg(any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))]
    if std::path::Path::new("/dev/kfd").exists() {
        let has_amd = dyalith_hal_amdkfd::topology::KfdTopology::discover_system()
            .map(|t| !t.gpu_nodes().is_empty())
            .unwrap_or(false);
        if has_amd {
            found_any = true;
            run_probe_amd()?;
        }
    }

    if !found_any {
        println!("No supported NVIDIA (/dev/nvidiactl) or AMD (/dev/kfd) GPU detected.");
    }
    Ok(())
}

fn run_verify_unified(gpu: Option<usize>) -> Result<(), String> {
    let mut ran_any = false;
    #[cfg(any(
        feature = "nvidia-sm5x-sm6x",
        feature = "nvidia-sm70",
        feature = "nvidia-sm75",
        feature = "nvidia-sm8x",
        feature = "nvidia-sm89",
        feature = "nvidia-sm120"
    ))]
    if std::path::Path::new("/dev/nvidiactl").exists() {
        if let Ok(cards) = volta_tc_nocuda::volta_dev::enumerate_cards() {
            let mut did_maxwell = false;
            let mut did_pascal = false;
            let mut did_volta = false;
            let mut did_turing = false;
            let mut did_ampere = false;
            let mut did_ada = false;
            let mut did_blackwell = false;
            for c in &cards {
                if let Some(g) = gpu {
                    if c.minor as usize != g && c.index != g {
                        continue;
                    }
                }
                if (c.is_maxwell_sm50() || c.is_maxwell_sm52()) && !did_maxwell {
                    did_maxwell = true;
                    ran_any = true;
                    println!("Auto-detected GPU: /dev/nvidia{} ({}) -> backend: maxwell-verify", c.minor, c.arch_label());
                    #[cfg(all(feature = "verify", feature = "nvidia-sm5x-sm6x"))]
                    volta_tc_nocuda::pascal_verify::run_verify_maxwell(Some(c.minor as usize))?;
                    #[cfg(not(all(feature = "verify", feature = "nvidia-sm5x-sm6x")))]
                    feature_disabled("--verify (Maxwell)", "nvidia-sm5x-sm6x,verify")?;
                } else if (c.is_pascal_sm60() || c.is_pascal_sm61()) && !did_pascal {
                    did_pascal = true;
                    ran_any = true;
                    println!("Auto-detected GPU: /dev/nvidia{} ({}) -> backend: pascal-verify", c.minor, c.arch_label());
                    #[cfg(all(feature = "verify", feature = "nvidia-sm5x-sm6x"))]
                    volta_tc_nocuda::pascal_verify::run_verify_pascal(Some(c.minor as usize))?;
                    #[cfg(not(all(feature = "verify", feature = "nvidia-sm5x-sm6x")))]
                    feature_disabled("--verify (Pascal)", "nvidia-sm5x-sm6x,verify")?;
                } else if c.is_volta() && !did_volta {
                    did_volta = true;
                    ran_any = true;
                    println!("Auto-detected GPU: /dev/nvidia{} ({}) -> backend: volta-verify", c.minor, c.arch_label());
                    #[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
                    volta_tc_nocuda::qwen35_verify::run_qwen35_sm70_kernel_verify(Some(c.minor as usize))?;
                    #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))]
                    feature_disabled("--verify (Volta)", "nvidia-sm70,verify")?;
                } else if c.is_turing() && !did_turing {
                    did_turing = true;
                    ran_any = true;
                    println!("Auto-detected GPU: /dev/nvidia{} ({}) -> backend: turing-verify", c.minor, c.arch_label());
                    #[cfg(all(feature = "verify", feature = "nvidia-sm75"))]
                    volta_tc_nocuda::turing_verify::run_verify_turing(Some(c.minor as usize))?;
                    #[cfg(not(all(feature = "verify", feature = "nvidia-sm75")))]
                    feature_disabled("--verify (Turing)", "nvidia-sm75,verify")?;
                } else if c.is_ampere() && !did_ampere {
                    did_ampere = true;
                    ran_any = true;
                    println!("Auto-detected GPU: /dev/nvidia{} ({}) -> backend: ampere-verify", c.minor, c.arch_label());
                    #[cfg(all(feature = "verify", feature = "nvidia-sm8x"))]
                    volta_tc_nocuda::ampere_verify::run_verify_ampere(Some(c.minor as usize))?;
                    #[cfg(not(all(feature = "verify", feature = "nvidia-sm8x")))]
                    feature_disabled("--verify (Ampere)", "nvidia-sm8x,verify")?;
                } else if c.is_ada() && !did_ada {
                    did_ada = true;
                    ran_any = true;
                    println!("Auto-detected GPU: /dev/nvidia{} ({}) -> backend: ada-verify", c.minor, c.arch_label());
                    #[cfg(all(feature = "verify", feature = "nvidia-sm89"))]
                    volta_tc_nocuda::ada_verify::run_verify_ada(Some(c.minor as usize))?;
                    #[cfg(not(all(feature = "verify", feature = "nvidia-sm89")))]
                    feature_disabled("--verify (Ada)", "nvidia-sm89,verify")?;
                } else if c.is_blackwell() && !did_blackwell {
                    did_blackwell = true;
                    ran_any = true;
                    println!("Auto-detected GPU: /dev/nvidia{} ({}) -> backend: blackwell-sm120-verify", c.minor, c.arch_label());
                    #[cfg(all(feature = "verify", feature = "nvidia-sm120"))]
                    volta_tc_nocuda::sm120_bench::run_sm120_ops_suite(Some(c.minor as usize), 5)?;
                    #[cfg(not(all(feature = "verify", feature = "nvidia-sm120")))]
                    feature_disabled("--verify (Blackwell)", "nvidia-sm120,verify")?;
                }
            }
        }
    }
    #[cfg(not(any(
        feature = "nvidia-sm5x-sm6x",
        feature = "nvidia-sm70",
        feature = "nvidia-sm75",
        feature = "nvidia-sm8x",
        feature = "nvidia-sm89",
        feature = "nvidia-sm120"
    )))]
    let _ = gpu;

    #[cfg(any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))]
    if std::path::Path::new("/dev/kfd").exists() {
        if let Ok(topo) = dyalith_hal_amdkfd::topology::KfdTopology::discover_system() {
            let gpus = topo.gpu_nodes();
            if let Some(first) = gpus.first() {
                ran_any = true;
                let arch = first.gfx_target_version.arch_tag().unwrap_or("unknown");
                println!("Auto-detected GPU: /dev/kfd node {} ({}) -> backend: amd-live-smoke", first.node_id, arch);
                #[cfg(feature = "verify")]
                volta_tc_nocuda::amd_live::run_amd_live_smoke_cli()?;
                #[cfg(not(feature = "verify"))]
                feature_disabled("--verify (AMD)", "amd,verify")?;
            }
        }
    }

    if !ran_any {
        println!("No supported NVIDIA (/dev/nvidiactl) or AMD (/dev/kfd) GPU detected for --verify.");
    }
    Ok(())
}

#[cfg(feature = "nvidia-sm70")]
mod sm70_cli {
    use super::*;
    use volta_tc_nocuda::build_spinor_sm70_cubin;
    use volta_tc_nocuda::cubin_elf::load_cubin_kernel;
    use volta_tc_nocuda::gemm_ns_sm70::{
        build_streamk_schedule, emit_gemm_streamk_128x128x32_sm70, emit_scale_tiles_sm70,
        STREAMK_NUM_CTAS,
    };
    use volta_tc_nocuda::gemm_sm70::{
        choose_l2_swizzle_grid, emit_gemm_128x128x32_sm70, emit_gemm_128x128x32_sm70_cfg,
        GeneratedKernel, SassGemmConfig, SassGemmMode,
    };
    use volta_tc_nocuda::gemm_v3_sm70::{choose_2d_swizzle_grid, emit_gemm_64x64warp_sm70, Warp64Tile};
    use volta_tc_nocuda::gemv_ternary_sm70::emit_ternary_gemv_sm70;
    use volta_tc_nocuda::pack_sm70::{
        cpu_quantize_pack_dual, emit_absmean_reduce_sm70, emit_pack_f32_to_ternary2b_dual_sm70,
    };
    use volta_tc_nocuda::sass_hmma::emit_hmma_16x16x16_sm70;
    use volta_tc_nocuda::ternary_sm70::{
        choose_ternary_grid, emit_ternary_gemm_128x128x32_sm70, emit_ternary_gemm_small_m_sm70,
        pack_ternary_2bit_kn,
    };
    use volta_tc_nocuda::volta_dev::VoltaDevice;
    use dyalith_core::dtype::{f16_to_f32, f32_to_f16};

pub fn run_hmma16(gpu: Option<usize>) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    println!(
        "=== Mode 1: Pure-Rust Volta sm_70 HMMA.884 16x16x16 Tensor Core Matmul (0% CUDA, 0% ptxas) ==="
    );
    println!("  Target GPU: /dev/nvidia{} ({})", dev.card.minor, dev.card.arch_label());

    // Emit raw Volta sm_70 SASS directly in Rust!
    let code = emit_hmma_16x16x16_sm70();
    let code_alloc_sz = ((code.len() + 4095) & !4095) + 4096; // +4 KiB prefetch guard
    let h_code = dev.alloc_sysmem(code_alloc_sz)?;
    let d_code = dev.alloc_vram(code_alloc_sz)?;
    dev.buf_mut(h_code).as_mut_slice().fill(0);
    dev.buf_mut(h_code).as_mut_slice()[..code.len()].copy_from_slice(&code);
    let (hc_va, dc_va) = (dev.buf(h_code).gpu_va, dev.buf(d_code).gpu_va);
    dev.dma_copy(dc_va, hc_va, code_alloc_sz)?;

    // Allocate A (16x16 f16 row-major), B (16x16 f16 col-major), C (16x16 f32 row-major)
    let h_a = dev.alloc_sysmem(4096)?;
    let h_b = dev.alloc_sysmem(4096)?;
    let h_c = dev.alloc_sysmem(4096)?;
    let d_a = dev.alloc_vram(4096)?;
    let d_b = dev.alloc_vram(4096)?;
    let d_c = dev.alloc_vram(4096)?;

    let mut a_f16 = [0u16; 256];
    let mut b_f16_col = [0u16; 256];
    let mut c_init = [0f32; 256];
    for r in 0..16 {
        for c in 0..16 {
            let av = ((r as f32) * 0.25 - (c as f32) * 0.125 + 0.5) * 0.5;
            let bv = (((r * 3 + c * 5) % 11) as f32 - 5.0) * 0.25;
            a_f16[r * 16 + c] = f32_to_f16(av);
            // B is col-major: element (k=r, n=c) sits at [c * 16 + r]
            b_f16_col[c * 16 + r] = f32_to_f16(bv);
            c_init[r * 16 + c] = ((r + c) as f32) * 0.1;
        }
    }

    // CPU FP32 reference: D[m, n] = sum_k f16(A[m,k]) * f16(B[k,n]) + C[m,n]
    let mut cpu_ref = [0f32; 256];
    for m in 0..16 {
        for n in 0..16 {
            let mut acc = c_init[m * 16 + n];
            for k in 0..16 {
                let a = f16_to_f32(a_f16[m * 16 + k]);
                let b = f16_to_f32(b_f16_col[n * 16 + k]);
                acc += a * b;
            }
            cpu_ref[m * 16 + n] = acc;
        }
    }

    // Upload A, B, C via VOLTA_DMA_COPY_A
    for (i, &v) in a_f16.iter().enumerate() {
        dev.buf_mut(h_a).as_mut_slice()[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    for (i, &v) in b_f16_col.iter().enumerate() {
        dev.buf_mut(h_b).as_mut_slice()[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    for (i, &v) in c_init.iter().enumerate() {
        dev.buf_mut(h_c).as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }

    let (ha_va, hb_va, hc2_va) = (dev.buf(h_a).gpu_va, dev.buf(h_b).gpu_va, dev.buf(h_c).gpu_va);
    let (da_va, db_va, dc2_va) = (dev.buf(d_a).gpu_va, dev.buf(d_b).gpu_va, dev.buf(d_c).gpu_va);
    dev.dma_copy(da_va, ha_va, 512)?;
    dev.dma_copy(db_va, hb_va, 512)?;
    dev.dma_copy(dc2_va, hc2_va, 1024)?;

    // Pack kernel params (p_A, p_B, p_C) -> c[0x0][0x160..0x178]
    let mut params = [0u8; 24];
    params[0..8].copy_from_slice(&da_va.to_le_bytes());
    params[8..16].copy_from_slice(&db_va.to_le_bytes());
    params[16..24].copy_from_slice(&dc2_va.to_le_bytes());

    let dt_ns = dev.launch_compute(dc_va, None, 32, 1, 0, 0, (1, 1, 1), (32, 1, 1), &params, 1)?;
    dev.dma_copy(hc2_va, dc2_va, 1024)?;

    // Verify all 256 output floats against CPU FP32 reference!
    let mut max_abs = 0.0f32;
    let out_bytes = dev.buf(h_c).as_slice();
    for i in 0..256 {
        let got = f32::from_le_bytes(out_bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let diff = (got - cpu_ref[i]).abs();
        if diff > max_abs {
            max_abs = diff;
        }
    }
    println!(
        "  GPU HMMA.884 16x16x16 executed in {:.2} us | max_abs vs CPU FP32 = {:.3e} | sample D[0,0]={:.6} (ref {:.6}), D[15,15]={:.6} (ref {:.6})",
        (dt_ns as f64) / 1e3,
        max_abs,
        f32::from_le_bytes(out_bytes[0..4].try_into().unwrap()),
        cpu_ref[0],
        f32::from_le_bytes(out_bytes[255 * 4..256 * 4].try_into().unwrap()),
        cpu_ref[255]
    );
    if max_abs > 1e-4 {
        return Err(format!("HMMA.884 verification FAILED: max_abs={max_abs}"));
    }
    println!("[PASS] Volta Tensor Cores (HMMA.884.F32.F32) executed 100% WITHOUT CUDA!");
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GemmMode {
    Nn,
    Nt,
    Tn,
}

impl GemmMode {
    fn from_func(name: &str) -> Self {
        if name.contains("_nt_") {
            Self::Nt
        } else if name.contains("_tn_") {
            Self::Tn
        } else {
            Self::Nn
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Nn => "NN",
            Self::Nt => "NT",
            Self::Tn => "TN",
        }
    }
}

fn run_gemm_on_dev(
    dev: &mut VoltaDevice,
    cubin_path: &str,
    func_name: &str,
    m: u32,
    n: u32,
    k: u32,
    iters: usize,
) -> Result<f64, String> {
    let mode = GemmMode::from_func(func_name);
    let kern = load_cubin_kernel(Path::new(cubin_path), func_name)?;

    // Upload raw SASS & .nv.constant2
    let code_alloc = ((kern.code.len() + 4095) & !4095) + 4096;
    let h_code = dev.alloc_sysmem(code_alloc)?;
    let d_code = dev.alloc_vram(code_alloc)?;
    dev.buf_mut(h_code).as_mut_slice().fill(0);
    dev.buf_mut(h_code).as_mut_slice()[..kern.code.len()].copy_from_slice(&kern.code);
    let (hc_va, dc_va) = (dev.buf(h_code).gpu_va, dev.buf(d_code).gpu_va);
    dev.dma_copy(dc_va, hc_va, code_alloc)?;

    let const2_opt = if !kern.const2.is_empty() {
        let c2_sz = ((kern.const2.len() + 255) & !255) as usize;
        let h_c2 = dev.alloc_sysmem(4096)?;
        let d_c2 = dev.alloc_vram(4096)?;
        dev.buf_mut(h_c2).as_mut_slice().fill(0);
        dev.buf_mut(h_c2).as_mut_slice()[..kern.const2.len()].copy_from_slice(&kern.const2);
        let (h2_va, d2_va) = (dev.buf(h_c2).gpu_va, dev.buf(d_c2).gpu_va);
        dev.dma_copy(d2_va, h2_va, c2_sz)?;
        Some((d2_va, c2_sz as u32))
    } else {
        None
    };

    // Allocate A, B (f16), C (f32)
    let sz_a = (m as usize) * (k as usize) * 2;
    let sz_b = (k as usize) * (n as usize) * 2;
    let sz_c = (m as usize) * (n as usize) * 4;
    let h_a = dev.alloc_sysmem(sz_a)?;
    let h_b = dev.alloc_sysmem(sz_b)?;
    let h_c = dev.alloc_sysmem(sz_c)?;
    let d_a = dev.alloc_vram(sz_a)?;
    let d_b = dev.alloc_vram(sz_b)?;
    let d_c = dev.alloc_vram(sz_c)?;

    let mut a_host = vec![0u16; (m as usize) * (k as usize)];
    let mut b_host = vec![0u16; (k as usize) * (n as usize)];
    for (idx, slot) in a_host.iter_mut().enumerate() {
        let v = (((idx * 17 + 3) % 19) as f32 - 9.0) * 0.0625;
        *slot = f32_to_f16(v);
    }
    for (idx, slot) in b_host.iter_mut().enumerate() {
        let v = (((idx * 31 + 7) % 17) as f32 - 8.0) * 0.0625;
        *slot = f32_to_f16(v);
    }
    unsafe {
        std::ptr::copy_nonoverlapping(a_host.as_ptr() as *const u8, dev.buf_mut(h_a).cpu_ptr, sz_a);
        std::ptr::copy_nonoverlapping(b_host.as_ptr() as *const u8, dev.buf_mut(h_b).cpu_ptr, sz_b);
        std::ptr::write_bytes(dev.buf_mut(h_c).cpu_ptr, 0, sz_c);
    }

    let (ha_va, hb_va, hc2_va) = (dev.buf(h_a).gpu_va, dev.buf(h_b).gpu_va, dev.buf(h_c).gpu_va);
    let (da_va, db_va, dc2_va) = (dev.buf(d_a).gpu_va, dev.buf(d_b).gpu_va, dev.buf(d_c).gpu_va);
    dev.dma_copy(da_va, ha_va, sz_a)?;
    dev.dma_copy(db_va, hb_va, sz_b)?;
    dev.dma_copy(dc2_va, hc2_va, sz_c)?;

    // Pack params: p_A(0), p_B(8), p_C(16), M(24), N(28), K(32), alpha(36), beta(40)
    let mut params = [0u8; 44];
    params[0..8].copy_from_slice(&da_va.to_le_bytes());
    params[8..16].copy_from_slice(&db_va.to_le_bytes());
    params[16..24].copy_from_slice(&dc2_va.to_le_bytes());
    params[24..28].copy_from_slice(&m.to_le_bytes());
    params[28..32].copy_from_slice(&n.to_le_bytes());
    params[32..36].copy_from_slice(&k.to_le_bytes());
    params[36..40].copy_from_slice(&1.0f32.to_le_bytes());
    params[40..44].copy_from_slice(&0.0f32.to_le_bytes());

    let gx = (n + 127) / 128;
    let gy = ((m + 127) / 128) as u16;

    // 1. Correctness pass
    let _ = dev.launch_compute(
        dc_va,
        const2_opt,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        kern.slm_bytes,
        (gx, gy, 1),
        (256, 1, 1),
        &params,
        1,
    )?;
    dev.dma_copy(hc2_va, dc2_va, sz_c)?;

    let out_bytes = dev.buf(h_c).as_slice();
    let mut max_abs = 0.0f32;
    for s in 0..32usize {
        let r = (s * 97 + 13) % (m as usize);
        let c = (s * 131 + 29) % (n as usize);
        let mut acc = 0.0f32;
        for kk in 0..(k as usize) {
            let av = match mode {
                GemmMode::Tn => f16_to_f32(a_host[kk * (m as usize) + r]),
                _ => f16_to_f32(a_host[r * (k as usize) + kk]),
            };
            let bv = match mode {
                GemmMode::Nt => f16_to_f32(b_host[c * (k as usize) + kk]),
                _ => f16_to_f32(b_host[kk * (n as usize) + c]),
            };
            acc += av * bv;
        }
        let off = (r * (n as usize) + c) * 4;
        let got = f32::from_le_bytes(out_bytes[off..off + 4].try_into().unwrap());
        let diff = (got - acc).abs();
        if diff > max_abs {
            max_abs = diff;
        }
    }
    if max_abs > 1e-2 {
        return Err(format!("GEMM {func_name} verification FAILED: max_abs={max_abs}"));
    }

    // 2. Clock / cache warmup (15 iters) before timed measurement
    let _ = dev.launch_compute(
        dc_va,
        const2_opt,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        kern.slm_bytes,
        (gx, gy, 1),
        (256, 1, 1),
        &params,
        15,
    )?;

    // 3. Timed benchmark via hardware GPU timestamps
    let dt_ns = dev.launch_compute(
        dc_va,
        const2_opt,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        kern.slm_bytes,
        (gx, gy, 1),
        (256, 1, 1),
        &params,
        iters,
    )?;
    let avg_ms = (dt_ns as f64) / (iters as f64) / 1e6;
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = (flops / (avg_ms * 1e-3)) / 1e12;
    println!(
        "  [PASS] {:20} {} {:4}x{:4}x{:4} | regs={:3} smem={:5}B | max_abs={:.2e} | {:6.3} ms | {:6.2} TFLOP/s",
        func_name,
        mode.label(),
        m,
        n,
        k,
        kern.regs,
        kern.smem_bytes,
        max_abs,
        avg_ms,
        tflops
    );
    Ok(tflops)
}

pub(super) fn run_gemm(gpu: Option<usize>, cubin_path: &str, func_name: &str, m: u32, n: u32, k: u32, iters: usize) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    println!(
        "=== Mode 2: Full HMMA.884 Tensor Core GEMM on /dev/nvidia{} ({}) (ZERO libcuda/cuBLAS) ===",
        dev.card.minor,
        dev.card.arch_label()
    );
    let _ = run_gemm_on_dev(&mut dev, cubin_path, func_name, m, n, k, iters)?;
    Ok(())
}

pub(super) fn run_suite_v2(gpu: Option<usize>, cubin_path: &str, iters: usize) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    println!(
        "=== Step 0 Suite: wmma_v2.cubin on /dev/nvidia{} ({}) [PERF_BOOST=MAX, ZERO libcuda/cuBLAS] ===",
        dev.card.minor,
        dev.card.arch_label()
    );
    let cases: [(&str, u32, u32, u32); 7] = [
        ("gemm_f16_nn_v2_sm70", 2048, 2304, 2304),
        ("gemm_f16_nt_v2_sm70", 2048, 2304, 2304),
        ("gemm_f16_tn_v2_sm70", 2048, 2304, 2304),
        ("gemm_f16_nn_v2_sm70", 2048, 6912, 2304),
        ("gemm_f16_nt_v2_sm70", 2048, 6912, 2304),
        ("gemm_f16_nn_v2_sm70", 2304, 2304, 2304),
        ("gemm_f16_nn_v2_sm70", 4096, 4096, 4096),
    ];
    for (func, m, n, k) in cases {
        let _ = run_gemm_on_dev(&mut dev, cubin_path, func, m, n, k, iters)?;
    }
    Ok(())
}

/// Chunked upload from host slice to VRAM via a single reusable sysmem staging buffer (fast!).
fn upload_vram(dev: &mut VoltaDevice, stg: usize, dst_va: u64, src: &[u8]) -> Result<(), String> {
    let chunk_cap = dev.buf(stg).size;
    let stg_va = dev.buf(stg).gpu_va;
    let mut off = 0usize;
    while off < src.len() {
        let len = (src.len() - off).min(chunk_cap);
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(off), dev.buf_mut(stg).cpu_ptr, len);
        }
        dev.dma_copy(dst_va + off as u64, stg_va, len)?;
        off += len;
    }
    Ok(())
}

/// Chunked download from VRAM to host buffer via a single reusable sysmem staging buffer.
fn download_vram(dev: &mut VoltaDevice, stg: usize, src_va: u64, dst: &mut [u8]) -> Result<(), String> {
    let chunk_cap = dev.buf(stg).size;
    let stg_va = dev.buf(stg).gpu_va;
    let mut off = 0usize;
    while off < dst.len() {
        let len = (dst.len() - off).min(chunk_cap);
        dev.dma_copy(stg_va, src_va + off as u64, len)?;
        unsafe {
            std::ptr::copy_nonoverlapping(dev.buf(stg).cpu_ptr, dst.as_mut_ptr().add(off), len);
        }
        off += len;
    }
    Ok(())
}

fn run_sass_case(
    dev: &mut VoltaDevice,
    stg: usize,
    d_code: usize,
    d_a: usize,
    d_b: usize,
    d_c: usize,
    mode: SassGemmMode,
    cfg: SassGemmConfig,
    m: u32,
    n: u32,
    k: u32,
    iters: usize,
    full_check: bool,
) -> Result<f64, String> {
    assert!(m % 128 == 0 && n % 128 == 0 && k % 32 == 0 && k >= 32);
    let kern = emit_gemm_128x128x32_sm70_cfg(mode, cfg);
    let code_va = dev.buf(d_code).gpu_va;
    assert!(kern.code.len() + 4096 <= dev.buf(d_code).size);
    let mut code_padded = vec![0u8; kern.code.len() + 4096];
    code_padded[..kern.code.len()].copy_from_slice(&kern.code);
    upload_vram(dev, stg, code_va, &code_padded)?;

    let elems_a = (m as usize) * (k as usize);
    let elems_b = (k as usize) * (n as usize);
    let elems_c = (m as usize) * (n as usize);
    let mut a_host = vec![0u16; elems_a];
    let mut b_host = vec![0u16; elems_b];
    for (idx, slot) in a_host.iter_mut().enumerate() {
        let v = (((idx * 17 + 3) % 19) as f32 - 9.0) * 0.0625;
        *slot = f32_to_f16(v);
    }
    for (idx, slot) in b_host.iter_mut().enumerate() {
        let v = (((idx * 31 + 7) % 17) as f32 - 8.0) * 0.0625;
        *slot = f32_to_f16(v);
    }
    let a_bytes = unsafe { std::slice::from_raw_parts(a_host.as_ptr() as *const u8, elems_a * 2) };
    let b_bytes = unsafe { std::slice::from_raw_parts(b_host.as_ptr() as *const u8, elems_b * 2) };
    let da_va = dev.buf(d_a).gpu_va;
    let db_va = dev.buf(d_b).gpu_va;
    let dc_va = dev.buf(d_c).gpu_va;
    upload_vram(dev, stg, da_va, a_bytes)?;
    upload_vram(dev, stg, db_va, b_bytes)?;

    let alpha = 1.0f32;
    let beta = 0.0f32;
    let mut params = [0u8; 44];
    params[0..8].copy_from_slice(&da_va.to_le_bytes());
    params[8..16].copy_from_slice(&db_va.to_le_bytes());
    params[16..24].copy_from_slice(&dc_va.to_le_bytes());
    params[24..28].copy_from_slice(&m.to_le_bytes());
    params[28..32].copy_from_slice(&n.to_le_bytes());
    params[32..36].copy_from_slice(&k.to_le_bytes());
    params[36..40].copy_from_slice(&alpha.to_le_bytes());
    params[40..44].copy_from_slice(&beta.to_le_bytes());

    let gx = n / 128;
    let gy = (m / 128) as u16;
    let grid3d = choose_l2_swizzle_grid(gx, gy, false);

    // 1. Correctness pass
    let _ = dev.launch_compute(
        code_va,
        None,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        0,
        grid3d,
        (kern.block_x, 1, 1),
        &params,
        1,
    )?;

    let mut max_abs = 0.0f32;
    let mut worst_rc = (0usize, 0usize, 0.0f32, 0.0f32);
    let mut c_bytes = Vec::new();
    if full_check {
        c_bytes.resize(elems_c * 4, 0u8);
        download_vram(dev, stg, dc_va, &mut c_bytes)?;
    }

    let ref_point = |r: usize, c: usize| -> f32 {
        let mut acc = 0.0f32;
        for kk in 0..(k as usize) {
            let av = match mode {
                SassGemmMode::Tn => f16_to_f32(a_host[kk * (m as usize) + r]),
                _ => f16_to_f32(a_host[r * (k as usize) + kk]),
            };
            let bv = match mode {
                SassGemmMode::Nt => f16_to_f32(b_host[c * (k as usize) + kk]),
                _ => f16_to_f32(b_host[kk * (n as usize) + c]),
            };
            acc += av * bv;
        }
        acc
    };

    if full_check {
        for r in 0..(m as usize) {
            for c in 0..(n as usize) {
                let acc = ref_point(r, c);
                let off = (r * (n as usize) + c) * 4;
                let got = f32::from_le_bytes(c_bytes[off..off + 4].try_into().unwrap());
                let diff = (got - acc).abs();
                if diff > max_abs {
                    max_abs = diff;
                    worst_rc = (r, c, got, acc);
                }
            }
        }
    } else {
        let mut tmp = [0u8; 4];
        for s in 0..64usize {
            let r = (s * 97 + 13) % (m as usize);
            let c = (s * 131 + 29) % (n as usize);
            let off = ((r * (n as usize) + c) * 4) as u64;
            download_vram(dev, stg, dc_va + off, &mut tmp)?;
            let got = f32::from_le_bytes(tmp);
            let acc = ref_point(r, c);
            let diff = (got - acc).abs();
            if diff > max_abs {
                max_abs = diff;
                worst_rc = (r, c, got, acc);
            }
        }
    }

    if max_abs > 1e-2 {
        if full_check {
            let mut bad_cnt = 0usize;
            let mut by_tile = [[0usize; 8]; 8]; // 16x16 tiles (r/16, c/16)
            for r in 0..(m as usize) {
                for c in 0..(n as usize) {
                    let mut acc = 0.0f32;
                    for kk in 0..(k as usize) {
                        let av = match mode {
                            SassGemmMode::Tn => f16_to_f32(a_host[kk * (m as usize) + r]),
                            _ => f16_to_f32(a_host[r * (k as usize) + kk]),
                        };
                        let bv = match mode {
                            SassGemmMode::Nt => f16_to_f32(b_host[c * (k as usize) + kk]),
                            _ => f16_to_f32(b_host[kk * (n as usize) + c]),
                        };
                        acc += av * bv;
                    }
                    let off = (r * (n as usize) + c) * 4;
                    let got = f32::from_le_bytes(c_bytes[off..off + 4].try_into().unwrap());
                    if (got - acc).abs() > 1e-2 {
                        bad_cnt += 1;
                        by_tile[(r / 16).min(7)][(c / 16).min(7)] += 1;
                    }
                }
            }
            eprintln!("    total bad = {bad_cnt} / {} | bad count per 16x16 tile (row 0..7 x col 0..7):", (m * n));
            for tr in 0..8 {
                eprintln!("      r{:3}..{:3}: {:?}", tr * 16, tr * 16 + 15, by_tile[tr]);
            }
        }
        return Err(format!(
            "SASS GEMM {} ({m}x{n}x{k}) FAILED: max_abs={max_abs:.4e} at ({},{}) got={} ref={}",
            mode.label(),
            worst_rc.0,
            worst_rc.1,
            worst_rc.2,
            worst_rc.3
        ));
    }

    if iters == 0 {
        println!(
            "  [PASS] {:32} {} {:4}x{:4}x{:4} | SASS={:5}B regs={:3} smem={:5}B | full_check max_abs={:.2e}",
            kern.name,
            mode.label(),
            m,
            n,
            k,
            kern.code.len(),
            kern.regs,
            kern.smem_bytes,
            max_abs
        );
        return Ok(0.0);
    }

    // 2. Warmup + timed benchmark
    let _ = dev.launch_compute(
        code_va,
        None,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        0,
        grid3d,
        (kern.block_x, 1, 1),
        &params,
        15,
    )?;
    let dt_ns = dev.launch_compute(
        code_va,
        None,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        0,
        grid3d,
        (kern.block_x, 1, 1),
        &params,
        iters,
    )?;
    let avg_ms = (dt_ns as f64) / (iters as f64) / 1e6;
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = (flops / (avg_ms * 1e-3)) / 1e12;
    println!(
        "  [PASS] {:32} {} {:4}x{:4}x{:4} | SASS={:5}B regs={:3} smem={:5}B | max_abs={:.2e} | {:6.3} ms | {:6.2} TFLOP/s",
        kern.name,
        mode.label(),
        m,
        n,
        k,
        kern.code.len(),
        kern.regs,
        kern.smem_bytes,
        max_abs,
        avg_ms,
        tflops
    );
    Ok(tflops)
}

pub(super) fn run_sass_suite(gpu: Option<usize>, iters: usize, cfg: SassGemmConfig) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    println!(
        "=== Step 1 V2: Pure-Rust Native sm_70 SASS HMMA.884 GEMM on /dev/nvidia{} ({}) [hs={}, yld={}] ===",
        dev.card.minor,
        dev.card.arch_label(),
        cfg.hmma_stall,
        cfg.hmma_yield
    );
    println!("  ZERO libcuda.so | ZERO libcublas.so | ZERO ptxas | 128 regs (2 CTAs/SM) | 32 KiB XOR SMEM + L2 Swizzle");

    // Reusable buffers: 4 MiB sysmem staging + 64 MiB VRAM per operand (fast 2 MiB huge pages!)
    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
    let d_code = dev.alloc_vram(128 * 1024)?;
    let d_a = dev.alloc_vram(64 * 1024 * 1024)?;
    let d_b = dev.alloc_vram(64 * 1024 * 1024)?;
    let d_c = dev.alloc_vram(64 * 1024 * 1024)?;

    // 1. Exhaustive small-tile correctness verification (every single output element checked!)
    for mode in [SassGemmMode::Nt, SassGemmMode::Nn, SassGemmMode::Tn] {
        run_sass_case(&mut dev, stg, d_code, d_a, d_b, d_c, mode, cfg, 128, 128, 32, 0, true)?;
    }
    for mode in [SassGemmMode::Nt, SassGemmMode::Nn, SassGemmMode::Tn] {
        run_sass_case(&mut dev, stg, d_code, d_a, d_b, d_c, mode, cfg, 128, 128, 64, 0, true)?;
        run_sass_case(&mut dev, stg, d_code, d_a, d_b, d_c, mode, cfg, 256, 256, 96, 0, true)?;
    }

    // 2. SpinorCoreLM + 4096^3 performance suite (same 7 shapes as Step 0 & cuBLAS ruler!)
    let bench_cases: [(SassGemmMode, u32, u32, u32); 7] = [
        (SassGemmMode::Nn, 2048, 2304, 2304),
        (SassGemmMode::Nt, 2048, 2304, 2304),
        (SassGemmMode::Tn, 2048, 2304, 2304),
        (SassGemmMode::Nn, 2048, 6912, 2304),
        (SassGemmMode::Nt, 2048, 6912, 2304),
        (SassGemmMode::Nn, 2304, 2304, 2304),
        (SassGemmMode::Nn, 4096, 4096, 4096),
    ];
    for (mode, m, n, k) in bench_cases {
        run_sass_case(&mut dev, stg, d_code, d_a, d_b, d_c, mode, cfg, m, n, k, iters, false)?;
    }
    Ok(())
}

pub(super) fn run_sass_one(gpu: Option<usize>, mode_str: &str, m: u32, n: u32, k: u32, iters: usize, cfg: SassGemmConfig) -> Result<(), String> {
    let mode = match mode_str {
        "nt" | "NT" => SassGemmMode::Nt,
        "nn" | "NN" => SassGemmMode::Nn,
        "tn" | "TN" => SassGemmMode::Tn,
        other => return Err(format!("unknown mode {other}")),
    };
    let mut dev = VoltaDevice::open(gpu)?;
    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
    let d_code = dev.alloc_vram(128 * 1024)?;
    let d_a = dev.alloc_vram(((m as usize) * (k as usize) * 2).max(4096))?;
    let d_b = dev.alloc_vram(((k as usize) * (n as usize) * 2).max(4096))?;
    let d_c = dev.alloc_vram(((m as usize) * (n as usize) * 4).max(4096))?;
    let _ = run_sass_case(&mut dev, stg, d_code, d_a, d_b, d_c, mode, cfg, m, n, k, iters, false)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_v3_case(
    dev: &mut VoltaDevice,
    stg: usize,
    d_code: usize,
    d_a: usize,
    d_b: usize,
    d_c: usize,
    tile: Warp64Tile,
    mode: SassGemmMode,
    max_swiz: u8,
    hmma_stall: u8,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    beta: f32,
    iters: usize,
    full_check: bool,
) -> Result<f64, String> {
    assert!(m % tile.bm() == 0 && n % tile.bn() == 0 && k % 32 == 0 && k >= 32);
    let gx = n / tile.bn();
    let gy = (m / tile.bm()) as u16;
    let (grid, swiz_log_g) = choose_2d_swizzle_grid(gx, gy, max_swiz);
    let kern: GeneratedKernel = emit_gemm_64x64warp_sm70(tile, mode, swiz_log_g, hmma_stall);
    let code_va = dev.buf(d_code).gpu_va;
    assert!(kern.code.len() + 4096 <= dev.buf(d_code).size);
    let mut code_padded = vec![0u8; kern.code.len() + 4096];
    code_padded[..kern.code.len()].copy_from_slice(&kern.code);
    upload_vram(dev, stg, code_va, &code_padded)?;

    let elems_a = (m as usize) * (k as usize);
    let elems_b = (k as usize) * (n as usize);
    let elems_c = (m as usize) * (n as usize);
    let mut a_host = vec![0u16; elems_a];
    let mut b_host = vec![0u16; elems_b];
    for (idx, slot) in a_host.iter_mut().enumerate() {
        let v = (((idx * 17 + 3) % 19) as f32 - 9.0) * 0.0625;
        *slot = f32_to_f16(v);
    }
    for (idx, slot) in b_host.iter_mut().enumerate() {
        let v = (((idx * 31 + 7) % 17) as f32 - 8.0) * 0.0625;
        *slot = f32_to_f16(v);
    }
    let a_bytes = unsafe { std::slice::from_raw_parts(a_host.as_ptr() as *const u8, elems_a * 2) };
    let b_bytes = unsafe { std::slice::from_raw_parts(b_host.as_ptr() as *const u8, elems_b * 2) };
    let da_va = dev.buf(d_a).gpu_va;
    let db_va = dev.buf(d_b).gpu_va;
    let dc_va = dev.buf(d_c).gpu_va;
    upload_vram(dev, stg, da_va, a_bytes)?;
    upload_vram(dev, stg, db_va, b_bytes)?;

    let c_init = if beta != 0.0 {
        let mut c0 = vec![0f32; elems_c];
        for (idx, slot) in c0.iter_mut().enumerate() {
            *slot = (((idx * 13 + 5) % 11) as f32 - 5.0) * 0.25;
        }
        let cb = unsafe { std::slice::from_raw_parts(c0.as_ptr() as *const u8, elems_c * 4) };
        upload_vram(dev, stg, dc_va, cb)?;
        Some(c0)
    } else {
        None
    };

    let mut params = [0u8; 44];
    params[0..8].copy_from_slice(&da_va.to_le_bytes());
    params[8..16].copy_from_slice(&db_va.to_le_bytes());
    params[16..24].copy_from_slice(&dc_va.to_le_bytes());
    params[24..28].copy_from_slice(&m.to_le_bytes());
    params[28..32].copy_from_slice(&n.to_le_bytes());
    params[32..36].copy_from_slice(&k.to_le_bytes());
    params[36..40].copy_from_slice(&alpha.to_le_bytes());
    params[40..44].copy_from_slice(&beta.to_le_bytes());

    let _ = dev.launch_compute(
        code_va,
        None,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        0,
        grid,
        (kern.block_x, 1, 1),
        &params,
        1,
    )?;

    let mut max_abs = 0.0f32;
    let mut worst_rc = (0usize, 0usize, 0.0f32, 0.0f32);
    let ref_point = |r: usize, c: usize| -> f32 {
        let mut acc = 0.0f32;
        for kk in 0..(k as usize) {
            let av = match mode {
                SassGemmMode::Tn => f16_to_f32(a_host[kk * (m as usize) + r]),
                _ => f16_to_f32(a_host[r * (k as usize) + kk]),
            };
            let bv = match mode {
                SassGemmMode::Nt => f16_to_f32(b_host[c * (k as usize) + kk]),
                _ => f16_to_f32(b_host[kk * (n as usize) + c]),
            };
            acc += av * bv;
        }
        let base = if let Some(ref c0) = c_init { beta * c0[r * (n as usize) + c] } else { 0.0 };
        alpha * acc + base
    };

    if full_check {
        let mut c_bytes = vec![0u8; elems_c * 4];
        download_vram(dev, stg, dc_va, &mut c_bytes)?;
        for r in 0..(m as usize) {
            for c in 0..(n as usize) {
                let acc = ref_point(r, c);
                let off = (r * (n as usize) + c) * 4;
                let got = f32::from_le_bytes(c_bytes[off..off + 4].try_into().unwrap());
                let diff = (got - acc).abs();
                if diff > max_abs {
                    max_abs = diff;
                    worst_rc = (r, c, got, acc);
                }
            }
        }
    } else {
        let mut tmp = [0u8; 4];
        for s in 0..64usize {
            let r = (s * 97 + 13) % (m as usize);
            let c = (s * 131 + 29) % (n as usize);
            let off = ((r * (n as usize) + c) * 4) as u64;
            download_vram(dev, stg, dc_va + off, &mut tmp)?;
            let got = f32::from_le_bytes(tmp);
            let acc = ref_point(r, c);
            let diff = (got - acc).abs();
            if diff > max_abs {
                max_abs = diff;
                worst_rc = (r, c, got, acc);
            }
        }
    }

    if max_abs > 1e-2 {
        return Err(format!(
            "SASS V3 {} {} ({m}x{n}x{k}, G={}) FAILED: max_abs={max_abs:.4e} at ({},{}) got={} ref={}",
            tile.label(),
            mode.label(),
            1u32 << swiz_log_g,
            worst_rc.0,
            worst_rc.1,
            worst_rc.2,
            worst_rc.3
        ));
    }

    if iters == 0 {
        println!(
            "  [PASS] {:28} {} {:4}x{:4}x{:4} G={} | SASS={:5}B regs={:3} smem={:5}B | full_check max_abs={:.2e}",
            kern.name,
            mode.label(),
            m,
            n,
            k,
            1u32 << swiz_log_g,
            kern.code.len(),
            kern.regs,
            kern.smem_bytes,
            max_abs
        );
        return Ok(0.0);
    }

    // Warmup until GPU Boost 3.0 settles to steady-state stock P0 boost (~250ms, matching sustained inference/training)
    let warm_t0 = std::time::Instant::now();
    let warm_batch = if (m as u64) * (n as u64) * (k as u64) >= (1u64 << 34) { 40 } else { 100 };
    while warm_t0.elapsed().as_millis() < 300 {
        let _ = dev.launch_compute(
            code_va,
            None,
            kern.regs,
            kern.barriers,
            kern.smem_bytes,
            0,
            grid,
            (kern.block_x, 1, 1),
            &params,
            warm_batch,
        )?;
    }
    let dt_ns = dev.launch_compute(
        code_va,
        None,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        0,
        grid,
        (kern.block_x, 1, 1),
        &params,
        iters,
    )?;
    let avg_ms = (dt_ns as f64) / (iters as f64) / 1e6;
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = (flops / (avg_ms * 1e-3)) / 1e12;
    println!(
        "  [PASS] {:28} {} {:4}x{:4}x{:4} G={} | regs={:3} smem={:5}B | max_abs={:.2e} | {:6.3} ms | {:6.2} TFLOP/s",
        kern.name,
        mode.label(),
        m,
        n,
        k,
        1u32 << swiz_log_g,
        kern.regs,
        kern.smem_bytes,
        max_abs,
        avg_ms,
        tflops
    );
    Ok(tflops)
}

pub(super) fn run_sass_v3_suite(gpu: Option<usize>, tile_sel: &str, max_swiz: u8, hmma_stall: u8, iters: usize) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    println!(
        "=== Step 1 V3: cuBLAS-Class 64x64 Warp-Tile sm_70 SASS HMMA.884 on /dev/nvidia{} ({}) [tile={}, maxG={}, hs={}] ===",
        dev.card.minor,
        dev.card.arch_label(),
        tile_sel,
        1u32 << max_swiz.min(3),
        hmma_stall
    );
    println!("  ZERO libcuda.so | ZERO libcublas.so | ZERO ptxas | 128 FP32 accs/thread | 0 LOP3 in inner loop");

    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
    let d_code = dev.alloc_vram(128 * 1024)?;
    let d_a = dev.alloc_vram(64 * 1024 * 1024)?;
    let d_b = dev.alloc_vram(64 * 1024 * 1024)?;
    let d_c = dev.alloc_vram(64 * 1024 * 1024)?;

    let tiles: Vec<Warp64Tile> = match tile_sel {
        "128x128" => vec![Warp64Tile::Tile128x128],
        "128x256" => vec![Warp64Tile::Tile128x256],
        "both" | "auto" => vec![Warp64Tile::Tile128x128, Warp64Tile::Tile128x256],
        other => return Err(format!("unknown --tile {other} (use 128x128, 128x256, both)")),
    };

    // 1. Exhaustive small-tile correctness tests (including alpha/beta + 2D L2 swizzle!)
    for &tile in &tiles {
        let bn = tile.bn();
        for mode in [SassGemmMode::Nt, SassGemmMode::Nn, SassGemmMode::Tn] {
            run_v3_case(&mut dev, stg, d_code, d_a, d_b, d_c, tile, mode, max_swiz, hmma_stall, 128, bn, 32, 1.0, 0.0, 0, true)?;
            run_v3_case(&mut dev, stg, d_code, d_a, d_b, d_c, tile, mode, max_swiz, hmma_stall, 128, bn, 64, 1.5, 0.25, 0, true)?;
            run_v3_case(&mut dev, stg, d_code, d_a, d_b, d_c, tile, mode, max_swiz, hmma_stall, 256, bn * 2, 96, 1.0, 0.0, 0, true)?;
        }
    }

    // 2. SpinorCoreLM + 4096^3 benchmark suite
    let bench_cases: [(SassGemmMode, u32, u32, u32); 7] = [
        (SassGemmMode::Nn, 2048, 2304, 2304),
        (SassGemmMode::Nt, 2048, 2304, 2304),
        (SassGemmMode::Tn, 2048, 2304, 2304),
        (SassGemmMode::Nn, 2048, 6912, 2304),
        (SassGemmMode::Nt, 2048, 6912, 2304),
        (SassGemmMode::Nn, 2304, 2304, 2304),
        (SassGemmMode::Nn, 4096, 4096, 4096),
    ];
    for &tile in &tiles {
        println!("--- Tile {} (block={}, smem={} KiB) ---", tile.label(), tile.block_x(), tile.smem_bytes() / 1024);
        for (mode, m, n, k) in bench_cases {
            run_v3_case(&mut dev, stg, d_code, d_a, d_b, d_c, tile, mode, max_swiz, hmma_stall, m, n, k, 1.0, 0.0, iters, false)?;
        }
    }
    Ok(())
}

pub(super) fn run_sass_v3_one(gpu: Option<usize>, tile_str: &str, mode_str: &str, max_swiz: u8, hmma_stall: u8, m: u32, n: u32, k: u32, iters: usize) -> Result<(), String> {
    let tile = match tile_str {
        "128x128" => Warp64Tile::Tile128x128,
        "128x256" => Warp64Tile::Tile128x256,
        other => return Err(format!("unknown tile {other}")),
    };
    let mode = match mode_str {
        "nt" | "NT" => SassGemmMode::Nt,
        "nn" | "NN" => SassGemmMode::Nn,
        "tn" | "TN" => SassGemmMode::Tn,
        other => return Err(format!("unknown mode {other}")),
    };
    let mut dev = VoltaDevice::open(gpu)?;
    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
    let d_code = dev.alloc_vram(128 * 1024)?;
    let d_a = dev.alloc_vram(((m as usize) * (k as usize) * 2).max(4096))?;
    let d_b = dev.alloc_vram(((k as usize) * (n as usize) * 2).max(4096))?;
    let d_c = dev.alloc_vram(((m as usize) * (n as usize) * 4).max(4096))?;
    let _ = run_v3_case(&mut dev, stg, d_code, d_a, d_b, d_c, tile, mode, max_swiz, hmma_stall, m, n, k, 1.0, 0.0, iters, false)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_ternary_case(
    dev: &mut VoltaDevice,
    stg: usize,
    d_code: usize,
    d_a: usize,
    d_w: usize,
    d_c: usize,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    gamma: f32,
    beta: f32,
    max_swiz: u8,
    hmma_stall: u8,
    iters: usize,
    full_check: bool,
) -> Result<f64, String> {
    let (kern, grid, g_val) = if m >= 128 && n % 128 == 0 {
        assert!(m % 128 == 0 && k % 32 == 0 && k >= 32);
        let (grid, swiz_log_g) = choose_ternary_grid(m, n, max_swiz);
        (emit_ternary_gemm_128x128x32_sm70(swiz_log_g, hmma_stall), grid, 1u32 << swiz_log_g)
    } else {
        assert!(matches!(m, 16 | 32 | 64) && n % 64 == 0 && k % 64 == 0 && k >= 64);
        let k_sm = emit_ternary_gemm_small_m_sm70(m, hmma_stall);
        (k_sm, (n / 64, 1, 1), 1u32)
    };

    let code_va = dev.buf(d_code).gpu_va;
    assert!(kern.code.len() + 4096 <= dev.buf(d_code).size);
    let mut code_padded = vec![0u8; kern.code.len() + 4096];
    code_padded[..kern.code.len()].copy_from_slice(&kern.code);
    upload_vram(dev, stg, code_va, &code_padded)?;

    let elems_a = (m as usize) * (k as usize);
    let elems_w = (n as usize) * (k as usize);
    let elems_c = (m as usize) * (n as usize);

    let mut a_host = vec![0u16; elems_a];
    for (idx, slot) in a_host.iter_mut().enumerate() {
        let v = (((idx * 17 + 3) % 19) as f32 - 9.0) * 0.0625;
        *slot = f32_to_f16(v);
    }
    let mut w_trits = vec![0i8; elems_w];
    for (idx, slot) in w_trits.iter_mut().enumerate() {
        *slot = match (idx * 29 + 11) % 3 {
            0 => -1,
            1 => 0,
            _ => 1,
        };
    }
    let w_packed = pack_ternary_2bit_kn(&w_trits, n as usize, k as usize);

    let a_bytes = unsafe { std::slice::from_raw_parts(a_host.as_ptr() as *const u8, elems_a * 2) };
    let w_bytes = unsafe { std::slice::from_raw_parts(w_packed.as_ptr() as *const u8, w_packed.len() * 4) };
    let da_va = dev.buf(d_a).gpu_va;
    let dw_va = dev.buf(d_w).gpu_va;
    let dc_va = dev.buf(d_c).gpu_va;
    upload_vram(dev, stg, da_va, a_bytes)?;
    upload_vram(dev, stg, dw_va, w_bytes)?;

    let c_init = if beta != 0.0 {
        let mut c0 = vec![0f32; elems_c];
        for (idx, slot) in c0.iter_mut().enumerate() {
            *slot = (((idx * 13 + 5) % 11) as f32 - 5.0) * 0.25;
        }
        let cb = unsafe { std::slice::from_raw_parts(c0.as_ptr() as *const u8, elems_c * 4) };
        upload_vram(dev, stg, dc_va, cb)?;
        Some(c0)
    } else {
        None
    };

    // 48-byte ternary ABI: A, W_2b, C, M, N, K, alpha, beta, gamma
    let mut params = [0u8; 48];
    params[0..8].copy_from_slice(&da_va.to_le_bytes());
    params[8..16].copy_from_slice(&dw_va.to_le_bytes());
    params[16..24].copy_from_slice(&dc_va.to_le_bytes());
    params[24..28].copy_from_slice(&m.to_le_bytes());
    params[28..32].copy_from_slice(&n.to_le_bytes());
    params[32..36].copy_from_slice(&k.to_le_bytes());
    params[36..40].copy_from_slice(&alpha.to_le_bytes());
    params[40..44].copy_from_slice(&beta.to_le_bytes());
    params[44..48].copy_from_slice(&gamma.to_le_bytes());

    let _ = dev.launch_compute(
        code_va,
        None,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        0,
        grid,
        (kern.block_x, 1, 1),
        &params,
        1,
    )?;

    let ref_point = |r: usize, c: usize| -> f32 {
        let mut acc = 0.0f32;
        for kk in 0..(k as usize) {
            let av = f16_to_f32(a_host[r * (k as usize) + kk]);
            let wv = w_trits[c * (k as usize) + kk] as f32;
            acc += av * wv;
        }
        let base = if let Some(ref c0) = c_init { beta * c0[r * (n as usize) + c] } else { 0.0 };
        (alpha * gamma) * acc + base
    };

    let mut max_abs = 0.0f32;
    let mut worst_rc = (0usize, 0usize, 0.0f32, 0.0f32);
    if full_check {
        let mut c_bytes = vec![0u8; elems_c * 4];
        download_vram(dev, stg, dc_va, &mut c_bytes)?;
        for r in 0..(m as usize) {
            for c in 0..(n as usize) {
                let acc = ref_point(r, c);
                let off = (r * (n as usize) + c) * 4;
                let got = f32::from_le_bytes(c_bytes[off..off + 4].try_into().unwrap());
                let diff = (got - acc).abs();
                if diff > max_abs {
                    max_abs = diff;
                    worst_rc = (r, c, got, acc);
                }
            }
        }
    } else {
        let mut tmp = [0u8; 4];
        for s in 0..64usize {
            let r = (s * 97 + 13) % (m as usize);
            let c = (s * 131 + 29) % (n as usize);
            let off = ((r * (n as usize) + c) * 4) as u64;
            download_vram(dev, stg, dc_va + off, &mut tmp)?;
            let got = f32::from_le_bytes(tmp);
            let acc = ref_point(r, c);
            let diff = (got - acc).abs();
            if diff > max_abs {
                max_abs = diff;
                worst_rc = (r, c, got, acc);
            }
        }
    }

    if max_abs > 1e-2 {
        return Err(format!(
            "TERNARY 2b {} ({m}x{n}x{k}) FAILED: max_abs={max_abs:.4e} at ({},{}) got={} ref={}",
            kern.name, worst_rc.0, worst_rc.1, worst_rc.2, worst_rc.3
        ));
    }

    let w_mib = (w_bytes.len() as f64) / (1024.0 * 1024.0);
    let w_fp16_mib = ((elems_w * 2) as f64) / (1024.0 * 1024.0);

    if iters == 0 {
        println!(
            "  [PASS] {:32} {:4}x{:4}x{:4} G={} | W_2b={:5.2} MiB (vs {:5.2} FP16) | regs={:3} smem={:5}B | full_check max_abs={:.2e}",
            kern.name, m, n, k, g_val, w_mib, w_fp16_mib, kern.regs, kern.smem_bytes, max_abs
        );
        return Ok(0.0);
    }

    // Warmup until steady-state boost clock (~300ms)
    let warm_t0 = std::time::Instant::now();
    let warm_batch = if m < 128 { 200 } else if (m as u64) * (n as u64) * (k as u64) >= (1u64 << 34) { 40 } else { 100 };
    while warm_t0.elapsed().as_millis() < 300 {
        let _ = dev.launch_compute(
            code_va,
            None,
            kern.regs,
            kern.barriers,
            kern.smem_bytes,
            0,
            grid,
            (kern.block_x, 1, 1),
            &params,
            warm_batch,
        )?;
    }

    let bench_iters = if m < 128 { iters.max(120).min(256) } else { iters };
    let dt_ns = dev.launch_compute(
        code_va,
        None,
        kern.regs,
        kern.barriers,
        kern.smem_bytes,
        0,
        grid,
        (kern.block_x, 1, 1),
        &params,
        bench_iters,
    )?;
    let avg_us = (dt_ns as f64) / (bench_iters as f64) / 1e3;
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let tflops = (flops / (avg_us * 1e-6)) / 1e12;
    let total_bytes = (a_bytes.len() + w_bytes.len() + elems_c * 4) as f64;
    let eff_bw_gbs = (total_bytes / (avg_us * 1e-6)) / 1e9;
    // Compare against theoretical FP16 HBM2 floor (1134 GB/s peak V100S)
    let fp16_floor_us = (((elems_a * 2 + elems_w * 2 + elems_c * 4) as f64) / 1134e9) * 1e6;
    println!(
        "  [PASS] {:32} {:4}x{:4}x{:4} G={} | W_2b={:5.2}MiB (8x) | max_abs={:.2e} | {:7.1} us | {:6.2} TFLOP/s | {:6.1} GB/s (FP16-floor {:5.1}us)",
        kern.name, m, n, k, g_val, w_mib, max_abs, avg_us, tflops, eff_bw_gbs, fp16_floor_us
    );
    Ok(tflops)
}

pub(super) fn run_ternary_suite(gpu: Option<usize>, max_swiz: u8, hmma_stall: u8, iters: usize) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    println!(
        "=== Step 2: Pure-Rust Fused 2-Bit Ternary ({{-1,0,+1}}) -> sm_70 HMMA.884 on /dev/nvidia{} ({}) ===",
        dev.card.minor,
        dev.card.arch_label()
    );
    println!("  ZERO libcuda.so | ZERO libcublas.so | ZERO ptxas | 2-insn SHF+LOP3 register unpack | 8x smaller weights!");

    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
    let d_code = dev.alloc_vram(128 * 1024)?;
    let d_a = dev.alloc_vram(64 * 1024 * 1024)?;
    let d_w = dev.alloc_vram(16 * 1024 * 1024)?; // 8x smaller than FP16! 4096^2 2-bit = only 4 MiB!
    let d_c = dev.alloc_vram(64 * 1024 * 1024)?;

    // 1. Exhaustive bit-exact verification (both kernels, alpha/gamma/beta != 0!)
    println!("--- 1. Exhaustive CPU FP32 Verification (Prefill + Small-Batch Decode, non-trivial alpha/gamma/beta) ---");
    run_ternary_case(&mut dev, stg, d_code, d_a, d_w, d_c, 128, 128, 32, 1.0, 1.0, 0.0, max_swiz, hmma_stall, 0, true)?;
    run_ternary_case(&mut dev, stg, d_code, d_a, d_w, d_c, 128, 128, 64, 1.5, 0.75, 0.25, max_swiz, hmma_stall, 0, true)?;
    run_ternary_case(&mut dev, stg, d_code, d_a, d_w, d_c, 256, 256, 96, 1.25, 0.5, 0.5, max_swiz, hmma_stall, 0, true)?;
    for bm in [16u32, 32, 64] {
        run_ternary_case(&mut dev, stg, d_code, d_a, d_w, d_c, bm, 128, 64, 1.0, 1.0, 0.0, 0, hmma_stall, 0, true)?;
        run_ternary_case(&mut dev, stg, d_code, d_a, d_w, d_c, bm, 256, 192, 1.5, 0.75, 0.25, 0, hmma_stall, 0, true)?;
    }

    // 2. Prefill / Training SpinorCoreLM + 4096^3 benchmark
    println!("--- 2. SpinorCoreLM Prefill / Training (M >= 128, 128x128x32 fused 2-bit -> HMMA.884) ---");
    for (m, n, k) in [
        (2048u32, 2304u32, 2304u32),
        (2048, 6912, 2304),
        (2304, 2304, 2304),
        (4096, 4096, 4096),
    ] {
        run_ternary_case(&mut dev, stg, d_code, d_a, d_w, d_c, m, n, k, 1.0, 0.75, 0.0, max_swiz, hmma_stall, iters, false)?;
    }

    // 3. Decode / Small-Batch SpinorCoreLM benchmark (HBM2-bound: 8x less weight traffic beats FP16 floor!)
    println!("--- 3. SpinorCoreLM Decode / Small-Batch (M = 16, 32, 64 -> breaking the FP16 HBM2 memory wall!) ---");
    for &(m, n, k) in &[
        (16u32, 2304u32, 2304u32),
        (32, 2304, 2304),
        (64, 2304, 2304),
        (16, 6912, 2304),
        (32, 6912, 2304),
        (64, 6912, 2304),
    ] {
        run_ternary_case(&mut dev, stg, d_code, d_a, d_w, d_c, m, n, k, 1.0, 0.75, 0.0, 0, hmma_stall, iters, false)?;
    }
    Ok(())
}

fn upload_kernel(dev: &mut VoltaDevice, stg: usize, d_code: usize, kern: &GeneratedKernel) -> Result<u64, String> {
    let code_va = dev.buf(d_code).gpu_va;
    if kern.code.len() + 4096 > dev.buf(d_code).size {
        return Err(format!("kernel {} ({} B) exceeds d_code buffer", kern.name, kern.code.len()));
    }
    let mut padded = vec![0u8; kern.code.len() + 4096];
    padded[..kern.code.len()].copy_from_slice(&kern.code);
    upload_vram(dev, stg, code_va, &padded)?;
    Ok(code_va)
}

pub(super) fn run_export_cubin(out_path: &str) -> Result<(), String> {
    let cubin = build_spinor_sm70_cubin();
    fs::write(out_path, &cubin).map_err(|e| format!("write {out_path}: {e}"))?;
    println!(
        "[PASS] Exported pure-Rust sm_70 ELF64 .cubin ({} bytes, 19 kernels, ZERO ptxas) -> {out_path}",
        cubin.len()
    );
    Ok(())
}

// =============================================================================
// Step 3.2: GPU Absmean Reduce + Dual-Direction FP32 -> 2-Bit Ternary Packer
// =============================================================================

pub(super) fn run_pack_suite(gpu: Option<usize>, iters: usize) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    println!(
        "=== Step 3.2: Pure-Rust GPU Absmean + Dual-Direction FP32 -> 2-Bit Ternary Packer on /dev/nvidia{} ({}) ===",
        dev.card.minor,
        dev.card.arch_label()
    );

    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
    let d_code_red = dev.alloc_vram(64 * 1024)?;
    let d_code_pack = dev.alloc_vram(64 * 1024)?;
    let d_code_gemm = dev.alloc_vram(128 * 1024)?;
    let d_w_f32 = dev.alloc_vram(64 * 1024 * 1024)?; // 6912 * 2304 * 4 = 63.7 MiB
    let d_gamma = dev.alloc_vram(4096)?;
    let d_w_fwd = dev.alloc_vram(16 * 1024 * 1024)?;
    let d_w_bwd = dev.alloc_vram(16 * 1024 * 1024)?;
    let d_x = dev.alloc_vram(32 * 1024 * 1024)?; // 2048 * 6912 * 2 = 28.3 MiB
    let d_y = dev.alloc_vram(64 * 1024 * 1024)?; // 2048 * 6912 * 4 = 56.6 MiB

    let k_red = emit_absmean_reduce_sm70();
    let k_pack = emit_pack_f32_to_ternary2b_dual_sm70();
    let k_gemm = emit_ternary_gemm_128x128x32_sm70(2, 2);
    let va_red = upload_kernel(&mut dev, stg, d_code_red, &k_red)?;
    let va_pack = upload_kernel(&mut dev, stg, d_code_pack, &k_pack)?;
    let va_gemm = upload_kernel(&mut dev, stg, d_code_gemm, &k_gemm)?;

    let va_w = dev.buf(d_w_f32).gpu_va;
    let va_g = dev.buf(d_gamma).gpu_va;
    let va_fwd = dev.buf(d_w_fwd).gpu_va;
    let va_bwd = dev.buf(d_w_bwd).gpu_va;
    let va_x = dev.buf(d_x).gpu_va;
    let va_y = dev.buf(d_y).gpu_va;

    for &(n, k, test_gemm_m) in &[
        (128u32, 128u32, 0u32),
        (256, 128, 0),
        (2304, 2304, 2048),
        (6912, 2304, 2048),
    ] {
        let total = (n as usize) * (k as usize);
        let mut w_host = vec![0.0f32; total];
        for (i, slot) in w_host.iter_mut().enumerate() {
            // Asymmetric non-uniform distribution exercising {-1, 0, +1} + threshold edge
            *slot = (((i * 37 + 13) % 29) as f32 - 14.0) * 0.05;
        }
        let (gamma_ref, trits_ref, fwd_ref, bwd_ref) =
            cpu_quantize_pack_dual(&w_host, n as usize, k as usize);

        let w_bytes = unsafe { std::slice::from_raw_parts(w_host.as_ptr() as *const u8, total * 4) };
        upload_vram(&mut dev, stg, va_w, w_bytes)?;
        upload_vram(&mut dev, stg, va_g, &0.0f32.to_le_bytes())?;

        // 1. Launch absmean_reduce_f32_sm70
        let n_vec4 = (total / 4) as u32;
        let inv_total = 1.0f32 / (total as f32);
        let mut p_red = [0u8; 24];
        p_red[0..8].copy_from_slice(&va_w.to_le_bytes());
        p_red[8..16].copy_from_slice(&va_g.to_le_bytes());
        p_red[16..20].copy_from_slice(&n_vec4.to_le_bytes());
        p_red[20..24].copy_from_slice(&inv_total.to_le_bytes());
        let red_grid_x = ((n_vec4 + 1023) / 1024).min(160).max(1);
        let _ = dev.launch_compute(
            va_red, None, k_red.regs, k_red.barriers, k_red.smem_bytes, 0,
            (red_grid_x, 1, 1), (k_red.block_x, 1, 1), &p_red, 1,
        )?;

        let mut g_bytes = [0u8; 4];
        download_vram(&mut dev, stg, va_g, &mut g_bytes)?;
        let gamma_gpu = f32::from_le_bytes(g_bytes);
        let g_rel = (gamma_gpu - gamma_ref).abs() / gamma_ref.max(1e-8);
        if g_rel > 1e-4 {
            return Err(format!("absmean_reduce ({n}x{k}) FAILED: gpu={gamma_gpu} ref={gamma_ref} rel={g_rel:.3e}"));
        }

        // 2. Launch pack_f32_to_ternary2b_dual_sm70
        let mut p_pack = [0u8; 40];
        p_pack[0..8].copy_from_slice(&va_w.to_le_bytes());
        p_pack[8..16].copy_from_slice(&va_fwd.to_le_bytes());
        p_pack[16..24].copy_from_slice(&va_bwd.to_le_bytes());
        p_pack[24..32].copy_from_slice(&va_g.to_le_bytes());
        p_pack[32..36].copy_from_slice(&n.to_le_bytes());
        p_pack[36..40].copy_from_slice(&k.to_le_bytes());
        let _ = dev.launch_compute(
            va_pack, None, k_pack.regs, k_pack.barriers, k_pack.smem_bytes, 0,
            (k / 32, (n / 32) as u16, 1), (k_pack.block_x, 1, 1), &p_pack, 1,
        )?;

        // Verify 100% bit-exact W_2b_fwd & W_2b_bwd against CPU reference!
        let mut fwd_gpu = vec![0u8; fwd_ref.len() * 4];
        let mut bwd_gpu = vec![0u8; bwd_ref.len() * 4];
        download_vram(&mut dev, stg, va_fwd, &mut fwd_gpu)?;
        download_vram(&mut dev, stg, va_bwd, &mut bwd_gpu)?;
        let fwd_ref_b = unsafe { std::slice::from_raw_parts(fwd_ref.as_ptr() as *const u8, fwd_ref.len() * 4) };
        let bwd_ref_b = unsafe { std::slice::from_raw_parts(bwd_ref.as_ptr() as *const u8, bwd_ref.len() * 4) };
        if fwd_gpu != fwd_ref_b {
            let mm = fwd_gpu.chunks_exact(4).zip(fwd_ref.iter()).enumerate()
                .find(|(_, (gb, &rb))| u32::from_le_bytes((*gb).try_into().unwrap()) != rb);
            return Err(format!("pack_dual W_2b_fwd ({n}x{k}) MISMATCH at {mm:?}"));
        }
        if bwd_gpu != bwd_ref_b {
            let mm = bwd_gpu.chunks_exact(4).zip(bwd_ref.iter()).enumerate()
                .find(|(_, (gb, &rb))| u32::from_le_bytes((*gb).try_into().unwrap()) != rb);
            return Err(format!("pack_dual W_2b_bwd ({n}x{k}) MISMATCH at {mm:?}"));
        }

        // 3. Benchmark absmean_reduce + dual_pack latencies (on SpinorCoreLM shapes)
        let mut timing_str = String::new();
        if iters > 0 && n >= 2304 {
            let warm_t0 = std::time::Instant::now();
            while warm_t0.elapsed().as_millis() < 250 {
                let _ = dev.launch_compute(
                    va_pack, None, k_pack.regs, k_pack.barriers, k_pack.smem_bytes, 0,
                    (k / 32, (n / 32) as u16, 1), (k_pack.block_x, 1, 1), &p_pack, 50,
                )?;
            }
            let b_it = iters.max(40).min(200);
            let dt_red = dev.launch_compute(
                va_red, None, k_red.regs, k_red.barriers, k_red.smem_bytes, 0,
                (red_grid_x, 1, 1), (k_red.block_x, 1, 1), &p_red, b_it,
            )?;
            // Restore exact gamma_gpu before benchmarking pack (red accumulated into *gamma_out)
            upload_vram(&mut dev, stg, va_g, &gamma_gpu.to_le_bytes())?;
            let dt_pack = dev.launch_compute(
                va_pack, None, k_pack.regs, k_pack.barriers, k_pack.smem_bytes, 0,
                (k / 32, (n / 32) as u16, 1), (k_pack.block_x, 1, 1), &p_pack, b_it,
            )?;
            let us_red = (dt_red as f64) / (b_it as f64) / 1e3;
            let us_pack = (dt_pack as f64) / (b_it as f64) / 1e3;
            let rw_bytes = (total * 4 + fwd_ref.len() * 4 + bwd_ref.len() * 4) as f64;
            let bw_pack = (rw_bytes / (us_pack * 1e-6)) / 1e9;
            timing_str = format!(
                " | red={:5.1}us pack={:5.1}us (tot={:5.1}us, pack {:.0} GB/s)",
                us_red, us_pack, us_red + us_pack, bw_pack
            );
        }
        println!(
            "  [PASS] pack_dual W[{:4},{:4}] | gamma={:.6} (rel={:.2e}) | W_2b_fwd & W_2b_bwd BIT-EXACT{}",
            n, k, gamma_gpu, g_rel, timing_str
        );

        // 4. End-to-end GPU-packed W_2b_fwd & W_2b_bwd -> Ternary HMMA.884 verification!
        if test_gemm_m > 0 {
            let m = test_gemm_m;
            // Forward: Y[m, n] = gamma * X[m, k] @ W^T (uses GPU-packed va_fwd)
            let mut x_host = vec![0u16; (m as usize) * (k as usize)];
            for (idx, s) in x_host.iter_mut().enumerate() {
                *s = f32_to_f16((((idx * 17 + 3) % 19) as f32 - 9.0) * 0.0625);
            }
            let x_b = unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, x_host.len() * 2) };
            upload_vram(&mut dev, stg, va_x, x_b)?;
            let (grid_fwd, _) = choose_ternary_grid(m, n, 2);
            let mut p_fwd = [0u8; 48];
            p_fwd[0..8].copy_from_slice(&va_x.to_le_bytes());
            p_fwd[8..16].copy_from_slice(&va_fwd.to_le_bytes());
            p_fwd[16..24].copy_from_slice(&va_y.to_le_bytes());
            p_fwd[24..28].copy_from_slice(&m.to_le_bytes());
            p_fwd[28..32].copy_from_slice(&n.to_le_bytes());
            p_fwd[32..36].copy_from_slice(&k.to_le_bytes());
            p_fwd[36..40].copy_from_slice(&1.0f32.to_le_bytes());
            p_fwd[40..44].copy_from_slice(&0.0f32.to_le_bytes());
            p_fwd[44..48].copy_from_slice(&gamma_gpu.to_le_bytes());
            let _ = dev.launch_compute(
                va_gemm, None, k_gemm.regs, k_gemm.barriers, k_gemm.smem_bytes, 0,
                grid_fwd, (k_gemm.block_x, 1, 1), &p_fwd, 1,
            )?;
            let mut max_fwd = 0.0f32;
            let mut tmp = [0u8; 4];
            for s in 0..64usize {
                let r = (s * 97 + 13) % (m as usize);
                let c = (s * 131 + 29) % (n as usize);
                download_vram(&mut dev, stg, va_y + ((r * (n as usize) + c) * 4) as u64, &mut tmp)?;
                let got = f32::from_le_bytes(tmp);
                let mut acc = 0.0f32;
                for kk in 0..(k as usize) {
                    acc += f16_to_f32(x_host[r * (k as usize) + kk]) * (trits_ref[c * (k as usize) + kk] as f32);
                }
                max_fwd = max_fwd.max((got - gamma_gpu * acc).abs());
            }
            if max_fwd > 1e-2 {
                return Err(format!("E2E fwd ({m}x{n}x{k}) FAILED: max_abs={max_fwd:.3e}"));
            }
            println!("    [PASS] E2E fwd  {:4}x{:4}x{:4} (GPU-packed W_2b_fwd -> HMMA.884) max_abs={:.2e}", m, n, k, max_fwd);

            // Backward dX: dX[m, k] = gamma * dY[m, n] @ W (uses GPU-packed va_bwd!)
            let mut dy_host = vec![0u16; (m as usize) * (n as usize)];
            for (idx, s) in dy_host.iter_mut().enumerate() {
                *s = f32_to_f16((((idx * 23 + 5) % 17) as f32 - 8.0) * 0.0625);
            }
            let dy_b = unsafe { std::slice::from_raw_parts(dy_host.as_ptr() as *const u8, dy_host.len() * 2) };
            upload_vram(&mut dev, stg, va_x, dy_b)?;
            let (grid_bwd, _) = choose_ternary_grid(m, k, 2);
            let mut p_bwd = [0u8; 48];
            p_bwd[0..8].copy_from_slice(&va_x.to_le_bytes());
            p_bwd[8..16].copy_from_slice(&va_bwd.to_le_bytes());
            p_bwd[16..24].copy_from_slice(&va_y.to_le_bytes());
            p_bwd[24..28].copy_from_slice(&m.to_le_bytes());
            p_bwd[28..32].copy_from_slice(&k.to_le_bytes()); // output cols = K!
            p_bwd[32..36].copy_from_slice(&n.to_le_bytes()); // inner dim = N!
            p_bwd[36..40].copy_from_slice(&1.0f32.to_le_bytes());
            p_bwd[40..44].copy_from_slice(&0.0f32.to_le_bytes());
            p_bwd[44..48].copy_from_slice(&gamma_gpu.to_le_bytes());
            let _ = dev.launch_compute(
                va_gemm, None, k_gemm.regs, k_gemm.barriers, k_gemm.smem_bytes, 0,
                grid_bwd, (k_gemm.block_x, 1, 1), &p_bwd, 1,
            )?;
            let mut max_bwd = 0.0f32;
            for s in 0..64usize {
                let r = (s * 83 + 11) % (m as usize);
                let c = (s * 113 + 17) % (k as usize);
                download_vram(&mut dev, stg, va_y + ((r * (k as usize) + c) * 4) as u64, &mut tmp)?;
                let got = f32::from_le_bytes(tmp);
                let mut acc = 0.0f32;
                for nn in 0..(n as usize) {
                    acc += f16_to_f32(dy_host[r * (n as usize) + nn]) * (trits_ref[nn * (k as usize) + c] as f32);
                }
                max_bwd = max_bwd.max((got - gamma_gpu * acc).abs());
            }
            if max_bwd > 1e-2 {
                return Err(format!("E2E bwd dx ({m}x{k}x{n}) FAILED: max_abs={max_bwd:.3e}"));
            }
            println!("    [PASS] E2E bwd  {:4}x{:4}x{:4} (GPU-packed W_2b_bwd -> HMMA.884) max_abs={:.2e}", m, k, n, max_bwd);
        }
    }
    Ok(())
}

// =============================================================================
// Step 3.3: Hybrid Stream-K & Symmetric X @ X^T FP16 GEMM (Muon Newton-Schulz)
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn run_ns_case(
    dev: &mut VoltaDevice,
    stg: usize,
    va_prep: u64,
    k_prep: &GeneratedKernel,
    d_code_sk: usize,
    d_tasks: usize,
    d_prep: usize,
    d_a: usize,
    d_b: usize,
    d_c: usize,
    mode: SassGemmMode,
    symm_xxt: bool,
    num_ctas_req: u32,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    beta: f32,
    iters: usize,
    full_check: bool,
) -> Result<f64, String> {
    let k_sk = emit_gemm_streamk_128x128x32_sm70(mode, 2);
    let va_sk = upload_kernel(dev, stg, d_code_sk, &k_sk)?;
    let sched = build_streamk_schedule(m, n, k, symm_xxt, num_ctas_req);

    let va_tasks = dev.buf(d_tasks).gpu_va;
    let va_prep_buf = dev.buf(d_prep).gpu_va;
    let va_a = dev.buf(d_a).gpu_va;
    let va_b = if symm_xxt { va_a } else { dev.buf(d_b).gpu_va };
    let va_c = dev.buf(d_c).gpu_va;

    let t_bytes = unsafe {
        std::slice::from_raw_parts(
            sched.tasks.as_ptr() as *const u8,
            sched.tasks.len() * std::mem::size_of::<volta_tc_nocuda::gemm_ns_sm70::StreamKTask>(),
        )
    };
    upload_vram(dev, stg, va_tasks, t_bytes)?;
    if !sched.prep_tiles.is_empty() {
        let p_bytes = unsafe {
            std::slice::from_raw_parts(
                sched.prep_tiles.as_ptr() as *const u8,
                sched.prep_tiles.len() * std::mem::size_of::<volta_tc_nocuda::gemm_ns_sm70::SkPrepTile>(),
            )
        };
        upload_vram(dev, stg, va_prep_buf, p_bytes)?;
    }

    let elems_a = (m as usize) * (k as usize);
    let elems_b = (k as usize) * (n as usize);
    let elems_c = (m as usize) * (n as usize);
    let mut a_host = vec![0u16; elems_a];
    for (idx, slot) in a_host.iter_mut().enumerate() {
        *slot = f32_to_f16((((idx * 17 + 3) % 19) as f32 - 9.0) * 0.0625);
    }
    let a_bytes = unsafe { std::slice::from_raw_parts(a_host.as_ptr() as *const u8, elems_a * 2) };
    upload_vram(dev, stg, va_a, a_bytes)?;

    let b_host = if symm_xxt {
        a_host.clone()
    } else {
        let mut bh = vec![0u16; elems_b];
        for (idx, slot) in bh.iter_mut().enumerate() {
            *slot = f32_to_f16((((idx * 31 + 7) % 17) as f32 - 8.0) * 0.0625);
        }
        let b_bytes = unsafe { std::slice::from_raw_parts(bh.as_ptr() as *const u8, elems_b * 2) };
        upload_vram(dev, stg, va_b, b_bytes)?;
        bh
    };

    let c_init = if beta != 0.0 {
        let mut c0 = vec![0.0f32; elems_c];
        for (idx, slot) in c0.iter_mut().enumerate() {
            *slot = (((idx * 13 + 5) % 11) as f32 - 5.0) * 0.25;
        }
        let cb = unsafe { std::slice::from_raw_parts(c0.as_ptr() as *const u8, elems_c * 4) };
        upload_vram(dev, stg, va_c, cb)?;
        Some(c0)
    } else {
        None
    };

    let mut p_prep = [0u8; 24];
    p_prep[0..8].copy_from_slice(&va_c.to_le_bytes());
    p_prep[8..16].copy_from_slice(&va_prep_buf.to_le_bytes());
    p_prep[16..20].copy_from_slice(&n.to_le_bytes());
    p_prep[20..24].copy_from_slice(&beta.to_le_bytes());

    let mut p_sk = [0u8; 56];
    p_sk[0..8].copy_from_slice(&va_a.to_le_bytes());
    p_sk[8..16].copy_from_slice(&va_b.to_le_bytes());
    p_sk[16..24].copy_from_slice(&va_c.to_le_bytes());
    p_sk[24..32].copy_from_slice(&va_tasks.to_le_bytes());
    p_sk[32..36].copy_from_slice(&m.to_le_bytes());
    p_sk[36..40].copy_from_slice(&n.to_le_bytes());
    p_sk[40..44].copy_from_slice(&k.to_le_bytes());
    p_sk[44..48].copy_from_slice(&alpha.to_le_bytes());
    p_sk[48..52].copy_from_slice(&beta.to_le_bytes());
    p_sk[52..56].copy_from_slice(&sched.max_tasks_per_cta.to_le_bytes());

    // 1. Correctness pass
    if !sched.prep_tiles.is_empty() {
        let _ = dev.launch_compute(
            va_prep, None, k_prep.regs, k_prep.barriers, k_prep.smem_bytes, 0,
            (sched.prep_tiles.len() as u32, 1, 1), (k_prep.block_x, 1, 1), &p_prep, 1,
        )?;
    }
    let _ = dev.launch_compute(
        va_sk, None, k_sk.regs, k_sk.barriers, k_sk.smem_bytes, 0,
        (sched.num_ctas, 1, 1), (k_sk.block_x, 1, 1), &p_sk, 1,
    )?;

    let ref_point = |r: usize, c: usize| -> f32 {
        let mut acc = 0.0f32;
        for kk in 0..(k as usize) {
            let av = match mode {
                SassGemmMode::Tn => f16_to_f32(a_host[kk * (m as usize) + r]),
                _ => f16_to_f32(a_host[r * (k as usize) + kk]),
            };
            let bv = match mode {
                SassGemmMode::Nt => f16_to_f32(b_host[c * (k as usize) + kk]),
                _ => f16_to_f32(b_host[kk * (n as usize) + c]),
            };
            acc += av * bv;
        }
        // Note: when symm_xxt && beta != 0, mirror writes C[c, r] using C[r, c] if DP (symmetric C expected in NS)
        let base = if let Some(ref c0) = c_init { beta * c0[r * (n as usize) + c] } else { 0.0 };
        alpha * acc + base
    };

    let mut max_abs = 0.0f32;
    let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
    let mut bad_by_tile = [[0usize; 4]; 4];
    if full_check {
        let mut c_bytes = vec![0u8; elems_c * 4];
        download_vram(dev, stg, va_c, &mut c_bytes)?;
        for r in 0..(m as usize) {
            for c in 0..(n as usize) {
                if symm_xxt && beta != 0.0 && c > r {
                    continue; // NS uses symmetric C (or beta=0); upper triangle checked on beta=0!
                }
                let off = (r * (n as usize) + c) * 4;
                let got = f32::from_le_bytes(c_bytes[off..off + 4].try_into().unwrap());
                let acc = ref_point(r, c);
                let diff = (got - acc).abs();
                if diff > 1e-2 {
                    bad_by_tile[(r / 128).min(3)][(c / 128).min(3)] += 1;
                }
                if diff > max_abs {
                    max_abs = diff;
                    worst = (r, c, got, acc);
                }
            }
        }
        if max_abs > 1e-2 {
            eprintln!("    [DIAG] bad counts per 128x128 tile (by 0..3 x bx 0..3): {:?}", bad_by_tile);
            for &(tr, tc) in &[(0usize, 0usize), (0, 128), (128, 0), (128, 128)] {
                if tr < m as usize && tc < n as usize {
                    let off = (tr * (n as usize) + tc) * 4;
                    let g = f32::from_le_bytes(c_bytes[off..off + 4].try_into().unwrap());
                    eprintln!("      C[{tr},{tc}]: got={g:.6} ref={:.6}", ref_point(tr, tc));
                }
            }
        }
    } else {
        let mut tmp = [0u8; 4];
        for s in 0..64usize {
            let r = (s * 97 + 13) % (m as usize);
            let c = (s * 131 + 29) % (n as usize);
            download_vram(dev, stg, va_c + ((r * (n as usize) + c) * 4) as u64, &mut tmp)?;
            let got = f32::from_le_bytes(tmp);
            let acc = ref_point(r, c);
            let diff = (got - acc).abs();
            if diff > max_abs {
                max_abs = diff;
                worst = (r, c, got, acc);
            }
        }
    }
    let tag = if symm_xxt { "SYMM_XXT" } else { mode.label() };
    if max_abs > 1e-2 {
        return Err(format!(
            "Stream-K {tag} ({m}x{n}x{k}, ctas={}, dp={}, sk={}) FAILED: max_abs={max_abs:.4e} at ({},{}) got={} ref={}",
            sched.num_ctas, sched.dp_tiles, sched.sk_tiles, worst.0, worst.1, worst.2, worst.3
        ));
    }

    if iters == 0 {
        println!(
            "  [PASS] {:32} {:8} {:4}x{:4}x{:4} | CTAs={:3} DP={:3} SK={:2} | full_check max_abs={:.2e}",
            k_sk.name, tag, m, n, k, sched.num_ctas, sched.dp_tiles, sched.sk_tiles, max_abs
        );
        return Ok(0.0);
    }

    // Warmup (~300ms) + timed benchmark (including prep kernel overhead!)
    let warm_t0 = std::time::Instant::now();
    while warm_t0.elapsed().as_millis() < 300 {
        let _ = dev.launch_compute(
            va_sk, None, k_sk.regs, k_sk.barriers, k_sk.smem_bytes, 0,
            (sched.num_ctas, 1, 1), (k_sk.block_x, 1, 1), &p_sk, 60,
        )?;
    }
    let dt_prep = if !sched.prep_tiles.is_empty() {
        dev.launch_compute(
            va_prep, None, k_prep.regs, k_prep.barriers, k_prep.smem_bytes, 0,
            (sched.prep_tiles.len() as u32, 1, 1), (k_prep.block_x, 1, 1), &p_prep, iters,
        )?
    } else {
        0
    };
    let dt_sk = dev.launch_compute(
        va_sk, None, k_sk.regs, k_sk.barriers, k_sk.smem_bytes, 0,
        (sched.num_ctas, 1, 1), (k_sk.block_x, 1, 1), &p_sk, iters,
    )?;
    let prep_ms = (dt_prep as f64) / (iters as f64) / 1e6;
    let sk_ms = (dt_sk as f64) / (iters as f64) / 1e6;
    let tot_ms = prep_ms + sk_ms;
    let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
    let eff_tflops = (flops / (tot_ms * 1e-3)) / 1e12;
    println!(
        "  [PASS] {:32} {:8} {:4}x{:4}x{:4} | CTAs={:3} DP={:3} SK={:2} | max_abs={:.2e} | {:6.3} ms (prep {:.3}) | {:6.2} eff TFLOP/s",
        k_sk.name, tag, m, n, k, sched.num_ctas, sched.dp_tiles, sched.sk_tiles, max_abs, tot_ms, prep_ms, eff_tflops
    );
    Ok(eff_tflops)
}

pub(super) fn run_ns_suite(gpu: Option<usize>, iters: usize) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    println!(
        "=== Step 3.3: Hybrid Stream-K + Symmetric X@X^T FP16 HMMA.884 on /dev/nvidia{} ({}) ===",
        dev.card.minor,
        dev.card.arch_label()
    );
    println!("  Target: beat cuBLAS 65.44 TFLOP/s on 2304x2304x2304 (Muon Newton-Schulz, 160 persistent CTAs = 2 CTAs/SM x 80 SMs)");

    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
    let d_code_prep = dev.alloc_vram(64 * 1024)?;
    let d_code_sk = dev.alloc_vram(128 * 1024)?;
    let d_tasks = dev.alloc_vram(64 * 1024)?;
    let d_prep = dev.alloc_vram(16 * 1024)?;
    let d_a = dev.alloc_vram(64 * 1024 * 1024)?;
    let d_b = dev.alloc_vram(64 * 1024 * 1024)?;
    let d_c = dev.alloc_vram(64 * 1024 * 1024)?;

    let k_prep = emit_scale_tiles_sm70();
    let va_prep = upload_kernel(&mut dev, stg, d_code_prep, &k_prep)?;

    println!("--- 1. Exhaustive Verification (DP + SK atomic splits + Symmetric X@X^T mirror) ---");
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nn, false, 1, 128, 128, 32, 1.0, 0.0, 0, true)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nt, false, 1, 128, 128, 32, 1.0, 0.0, 0, true)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nn, false, 1, 128, 128, 64, 1.0, 0.0, 0, true)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nt, false, 1, 128, 128, 64, 1.0, 0.0, 0, true)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nn, false, 1, 128, 128, 96, 1.0, 0.0, 0, true)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nt, false, 1, 128, 128, 96, 1.0, 0.0, 0, true)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nn, false, 4, 256, 256, 64, 1.0, 0.0, 0, true)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nn, false, 2, 256, 256, 64, 1.0, 0.0, 0, true)?;
    for mode in [SassGemmMode::Nn, SassGemmMode::Nt, SassGemmMode::Tn] {
        // 384x384 -> 9 tiles; num_ctas=5 => 5 DP + 4 SK split tiles!
        run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, mode, false, 5, 384, 384, 128, 1.0, 0.0, 0, true)?;
        run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, mode, false, 5, 384, 384, 128, 1.5, 0.25, 0, true)?;
    }
    // Symmetric X @ X^T: 384x384 -> 6 lower-triangle tiles; num_ctas=4 => 4 DP + 2 SK split tiles + mirror!
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nt, true, 4, 384, 384, 128, 1.0, 0.0, 0, true)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nt, true, 4, 384, 384, 128, 1.5, 0.25, 0, true)?;

    println!("--- 2. Muon Newton-Schulz 2304x2304x2304 + SpinorCoreLM Shapes (160 Persistent CTAs) ---");
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nn, false, STREAMK_NUM_CTAS, 2304, 2304, 2304, 1.0, 0.0, iters, false)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nt, false, STREAMK_NUM_CTAS, 2304, 2304, 2304, 1.0, 0.0, iters, false)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Tn, false, STREAMK_NUM_CTAS, 2304, 2304, 2304, 1.0, 0.0, iters, false)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nt, true, STREAMK_NUM_CTAS, 2304, 2304, 2304, 1.0, 0.0, iters, false)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nn, false, STREAMK_NUM_CTAS, 2048, 2304, 2304, 1.0, 0.0, iters, false)?;
    run_ns_case(&mut dev, stg, va_prep, &k_prep, d_code_sk, d_tasks, d_prep, d_a, d_b, d_c, SassGemmMode::Nn, false, STREAMK_NUM_CTAS, 2048, 6912, 2304, 1.0, 0.0, iters, false)?;
    Ok(())
}

// =============================================================================
// Step 4: Ultra-Fast 2-Bit Ternary GEMV (M = 1, 2, 4, 8) Single-Stream Decode
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn run_gemv_case(
    dev: &mut VoltaDevice,
    stg: usize,
    d_code: usize,
    d_x: usize,
    d_w: usize,
    d_c: usize,
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    gamma: f32,
    beta: f32,
    iters: usize,
    full_check: bool,
) -> Result<f64, String> {
    let kern = emit_ternary_gemv_sm70(m);
    let va_code = upload_kernel(dev, stg, d_code, &kern)?;

    let elems_x = (m as usize) * (k as usize);
    let elems_w = (n as usize) * (k as usize);
    let elems_c = (m as usize) * (n as usize);

    let mut x_host = vec![0u16; elems_x];
    for (idx, slot) in x_host.iter_mut().enumerate() {
        *slot = f32_to_f16((((idx * 17 + 3) % 19) as f32 - 9.0) * 0.0625);
    }
    let mut w_trits = vec![0i8; elems_w];
    for (idx, slot) in w_trits.iter_mut().enumerate() {
        *slot = match (idx * 29 + 11) % 3 { 0 => -1, 1 => 0, _ => 1 };
    }
    let w_packed = pack_ternary_2bit_kn(&w_trits, n as usize, k as usize);

    let x_b = unsafe { std::slice::from_raw_parts(x_host.as_ptr() as *const u8, elems_x * 2) };
    let w_b = unsafe { std::slice::from_raw_parts(w_packed.as_ptr() as *const u8, w_packed.len() * 4) };
    let va_x = dev.buf(d_x).gpu_va;
    let va_w = dev.buf(d_w).gpu_va;
    let va_c = dev.buf(d_c).gpu_va;
    upload_vram(dev, stg, va_x, x_b)?;
    upload_vram(dev, stg, va_w, w_b)?;

    let c_init = if beta != 0.0 {
        let mut c0 = vec![0.0f32; elems_c];
        for (idx, slot) in c0.iter_mut().enumerate() {
            *slot = (((idx * 13 + 5) % 11) as f32 - 5.0) * 0.25;
        }
        let cb = unsafe { std::slice::from_raw_parts(c0.as_ptr() as *const u8, elems_c * 4) };
        upload_vram(dev, stg, va_c, cb)?;
        Some(c0)
    } else {
        None
    };

    let mut params = [0u8; 48];
    params[0..8].copy_from_slice(&va_x.to_le_bytes());
    params[8..16].copy_from_slice(&va_w.to_le_bytes());
    params[16..24].copy_from_slice(&va_c.to_le_bytes());
    params[24..28].copy_from_slice(&m.to_le_bytes());
    params[28..32].copy_from_slice(&n.to_le_bytes());
    params[32..36].copy_from_slice(&k.to_le_bytes());
    params[36..40].copy_from_slice(&alpha.to_le_bytes());
    params[40..44].copy_from_slice(&beta.to_le_bytes());
    params[44..48].copy_from_slice(&gamma.to_le_bytes());

    let grid = (n / 16, 1u16, 1u16);
    let _ = dev.launch_compute(
        va_code, None, kern.regs, kern.barriers, kern.smem_bytes, 0,
        grid, (kern.block_x, 1, 1), &params, 1,
    )?;

    let mut c_bytes = vec![0u8; elems_c * 4];
    download_vram(dev, stg, va_c, &mut c_bytes)?;
    let mut max_abs = 0.0f32;
    let mut worst = (0usize, 0usize, 0.0f32, 0.0f32);
    let check_n = if full_check { elems_c } else { elems_c.min(256) };
    for idx in 0..check_n {
        let pos = if full_check { idx } else { (idx * 197 + 13) % elems_c };
        let r = pos / (n as usize);
        let c = pos % (n as usize);
        let mut acc = 0.0f32;
        for kk in 0..(k as usize) {
            acc += f16_to_f32(x_host[r * (k as usize) + kk]) * (w_trits[c * (k as usize) + kk] as f32);
        }
        let base = if let Some(ref c0) = c_init { beta * c0[pos] } else { 0.0 };
        let want = (alpha * gamma) * acc + base;
        let got = f32::from_le_bytes(c_bytes[pos * 4..pos * 4 + 4].try_into().unwrap());
        let diff = (got - want).abs();
        if diff > max_abs {
            max_abs = diff;
            worst = (r, c, got, want);
        }
    }
    if max_abs > 1e-2 {
        let mut bad_cols = Vec::new();
        for c in 0..(n as usize) {
            let g = f32::from_le_bytes(c_bytes[c * 4..c * 4 + 4].try_into().unwrap());
            let mut acc = 0.0f32;
            for kk in 0..(k as usize) {
                acc += f16_to_f32(x_host[kk]) * (w_trits[c * (k as usize) + kk] as f32);
            }
            if (g - alpha * gamma * acc).abs() > 1e-2 {
                bad_cols.push((c, g, alpha * gamma * acc));
            }
        }
        eprintln!("      GEMV bad cols ({}/{}): {:?}", bad_cols.len(), n, &bad_cols[..bad_cols.len().min(12)]);
        return Err(format!(
            "GEMV {} ({m}x{n}x{k}) FAILED: max_abs={max_abs:.4e} at ({},{}) got={} ref={}",
            kern.name, worst.0, worst.1, worst.2, worst.3
        ));
    }

    if iters == 0 {
        println!(
            "  [PASS] {:28} {:2}x{:4}x{:4} | regs={:2} smem={:4}B | full_check max_abs={:.2e}",
            kern.name, m, n, k, kern.regs, kern.smem_bytes, max_abs
        );
        return Ok(0.0);
    }

    // Warmup (~300ms) + timed benchmark
    let warm_t0 = std::time::Instant::now();
    while warm_t0.elapsed().as_millis() < 300 {
        let _ = dev.launch_compute(
            va_code, None, kern.regs, kern.barriers, kern.smem_bytes, 0,
            grid, (kern.block_x, 1, 1), &params, 256,
        )?;
    }
    let b_it = iters.max(120).min(256);
    let dt_ns = dev.launch_compute(
        va_code, None, kern.regs, kern.barriers, kern.smem_bytes, 0,
        grid, (kern.block_x, 1, 1), &params, b_it,
    )?;
    let avg_us = (dt_ns as f64) / (b_it as f64) / 1e3;
    let total_bytes = (x_b.len() + w_b.len() + elems_c * 4) as f64;
    let bw_gbs = (total_bytes / (avg_us * 1e-6)) / 1e9;
    let fp16_floor_us = (((elems_x * 2 + elems_w * 2 + elems_c * 4) as f64) / 1134e9) * 1e6;
    let speedup_vs_fp16 = fp16_floor_us / avg_us;
    println!(
        "  [PASS] {:28} {:2}x{:4}x{:4} | W_2b={:4.2}MiB | max_abs={:.2e} | {:6.2} us | {:6.1} GB/s | {:.2}x vs FP16-floor ({:.2}us)",
        kern.name, m, n, k, (w_b.len() as f64) / (1024.0 * 1024.0), max_abs, avg_us, bw_gbs, speedup_vs_fp16, fp16_floor_us
    );
    Ok(avg_us)
}

pub(super) fn run_gemv_suite(gpu: Option<usize>, iters: usize) -> Result<(), String> {
    let mut dev = VoltaDevice::open(gpu)?;
    println!(
        "=== Step 4: Pure-Rust 2-Bit Ternary GEMV (M = 1, 2, 4, 8) on /dev/nvidia{} ({}) ===",
        dev.card.minor,
        dev.card.arch_label()
    );
    println!("  Same W_2b[K/16, N] format as Step 2 HMMA.884 | 256 thr (16 half-warps/CTA, 48 regs, 512B SMEM, HFMA2) | grid=(N/16,1,1)");

    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;
    let d_code = dev.alloc_vram(64 * 1024)?;
    let d_x = dev.alloc_vram(1 * 1024 * 1024)?;
    let d_w = dev.alloc_vram(16 * 1024 * 1024)?;
    let d_c = dev.alloc_vram(1 * 1024 * 1024)?;

    println!("--- 1. Exhaustive CPU FP32 Verification (M = 1, 2, 4, 8; alpha/gamma/beta) ---");
    for mb in [1u32, 2, 4, 8] {
        run_gemv_case(&mut dev, stg, d_code, d_x, d_w, d_c, mb, 128, 128, 1.0, 1.0, 0.0, 0, true)?;
        run_gemv_case(&mut dev, stg, d_code, d_x, d_w, d_c, mb, 256, 512, 1.0, 1.0, 0.0, 0, true)?;
        run_gemv_case(&mut dev, stg, d_code, d_x, d_w, d_c, mb, 256, 512, 1.5, 0.75, 0.25, 0, true)?;
    }

    println!("--- 2. SpinorCoreLM 222.87M Single-Stream & Small-Batch Decode ---");
    for mb in [1u32, 2, 4, 8] {
        let us_sq = run_gemv_case(&mut dev, stg, d_code, d_x, d_w, d_c, mb, 2304, 2304, 1.0, 0.75, 0.0, iters, false)?;
        let us_up = run_gemv_case(&mut dev, stg, d_code, d_x, d_w, d_c, mb, 6912, 2304, 1.0, 0.75, 0.0, iters, false)?;
        let us_dn = run_gemv_case(&mut dev, stg, d_code, d_x, d_w, d_c, mb, 2304, 6912, 1.0, 0.75, 0.0, iters, false)?;
        // 12-layer SpinorCoreLM rough ternary linear budget: ~4x 2304^2 + 2x 6912x2304 + 1x 2304x6912 per layer
        let layer_us = 4.0 * us_sq + 2.0 * us_up + us_dn;
        println!(
            "    -> M={}: est. ternary linear layer = {:.1} us (12 layers = {:.2} ms -> {:.0} tok/s per stream)",
            mb, layer_us, layer_us * 12.0 / 1e3, (mb as f64) * 1e6 / (layer_us * 12.0)
        );
    }
    Ok(())
}

pub(super) fn dump_ternary(kind: &str, out_path: &str) -> Result<(), String> {
    let k = match kind {
        "128" => emit_ternary_gemm_128x128x32_sm70(2, 2),
        "16" => emit_ternary_gemm_small_m_sm70(16, 2),
        "32" => emit_ternary_gemm_small_m_sm70(32, 2),
        "64" => emit_ternary_gemm_small_m_sm70(64, 2),
        other => return Err(format!("unknown ternary kind {other} (use 128, 16, 32, 64)")),
    };
    fs::write(out_path, &k.code).map_err(|e| format!("write {out_path}: {e}"))?;
    println!(
        "Dumped {} ({} bytes, {} insns, regs={}, smem={} B) -> {out_path}",
        k.name,
        k.code.len(),
        k.code.len() / 16,
        k.regs,
        k.smem_bytes
    );
    Ok(())
}

pub(super) fn dump_sass_v3(tile_str: &str, mode_str: &str, out_path: &str) -> Result<(), String> {
    let tile = match tile_str {
        "128x128" => Warp64Tile::Tile128x128,
        "128x256" => Warp64Tile::Tile128x256,
        other => return Err(format!("unknown tile {other}")),
    };
    let mode = match mode_str {
        "nt" | "NT" => SassGemmMode::Nt,
        "nn" | "NN" => SassGemmMode::Nn,
        "tn" | "TN" => SassGemmMode::Tn,
        other => return Err(format!("unknown mode {other}")),
    };
    let k = emit_gemm_64x64warp_sm70(tile, mode, 2, 1);
    fs::write(out_path, &k.code).map_err(|e| format!("write {out_path}: {e}"))?;
    println!(
        "Dumped {} ({} bytes, {} insns, regs={}, smem={} B) -> {out_path}",
        k.name,
        k.code.len(),
        k.code.len() / 16,
        k.regs,
        k.smem_bytes
    );
    Ok(())
}

pub(crate) fn run_dump_sass(mode_str: &str, out_path: &str) -> Result<(), String> {
    let mode = match mode_str {
        "nt" | "NT" => SassGemmMode::Nt,
        "nn" | "NN" => SassGemmMode::Nn,
        "tn" | "TN" => SassGemmMode::Tn,
        other => return Err(format!("unknown mode {other} (use nn/nt/tn)")),
    };
    let k = emit_gemm_128x128x32_sm70(mode);
    fs::write(out_path, &k.code).map_err(|e| format!("write {out_path}: {e}"))?;
    println!(
        "Dumped {} ({} bytes, {} insns, regs={}, smem={} B) -> {out_path}",
        k.name,
        k.code.len(),
        k.code.len() / 16,
        k.regs,
        k.smem_bytes
    );
    Ok(())
}
} // mod sm70_cli

fn main() {
    use volta_tc_nocuda::maya_config::{
        compute_resource_budget, parse_maya_cli_two_pass, read_host_ram_info,
        render_systemd_user_unit,
    };

    let args: Vec<String> = env::args().collect();
    if args.iter().skip(1).any(|a| a == "-h" || a == "--help") {
        println!(
            concat!(
                "Dyalith {} — Bare-Metal, Bit-Exact AI Inference Engine (Pure Rust, 0 CUDA, 0 external crates)\n\n",
                "Usage: dyalith [MODE] [OPTIONS]\n\n",
                "Primary Modes:\n",
                "  --serve                      Start OpenAI-compatible HTTP/SSE server & embedded WebUI (auto-detects Volta / Blackwell GGUF)\n",
                "  --serve-sm120 <PATH>         Start Blackwell sm_120a OpenAI/SSE + WebUI + dyatop server (Qwen3.5 GGUF, Dense GQA GGUF, or NVFP4/FP8 dir; 0 CUDA)\n",
                "  --ds4-gen                    Run single-prompt or interactive CLI generation\n",
                "  --budget                     Print JSON VRAM/RAM budget plan for the given config\n",
                "  --audit-sass                 Run static Volta sm_70 SASS verifier (zero CUDA/nvdisasm)\n",
                "  --audit-sass-sm50            Run static Maxwell GM107/GM108 sm_50 SASS verifier\n",
                "  --audit-sass-sm52            Run static Maxwell GM200/204/206 sm_52 SASS verifier\n",
                "  --audit-sass-sm60            Run static Pascal GP100 sm_60 (Tesla P100) SASS verifier\n",
                "  --audit-sass-sm61            Run static Pascal GP102/104/106 sm_61 SASS verifier\n",
                "  --audit-sass-sm80            Run static Ampere GA100 sm_80 (A100/CMP 170HX) SASS verifier\n",
                "  --audit-sass-sm86            Run static Ampere GA102..107 sm_86 (RTX 3090/A6000/A40) SASS verifier\n",
                "  --audit-sass-sm89            Run static Ada Lovelace sm_89 SASS verifier (zero CUDA/nvdisasm)\n",
                "  --audit-sass-sm120           Run static Blackwell sm_120a SASS verifier (zero CUDA/nvdisasm)\n",
                "  --audit-hal-amdkfd           Run offline AMD zero-ROCm HAL / AQL / AMDHSA ELF64 verifier\n",
                "  --audit-isa-gfx906           Run static AMD Vega 20 (gfx906, Wave64) AMDGPU ISA verifier\n",
                "  --audit-isa-gfx90a           Run static AMD CDNA 2 (gfx90a, Wave64) AMDGPU ISA verifier\n",
                "  --audit-isa-gfx942           Run static AMD CDNA 3 (gfx942, Wave64) AMDGPU ISA verifier\n",
                "  --audit-isa-gfx950           Run static AMD CDNA 4 (gfx950, Wave64, 160 KiB LDS) AMDGPU ISA verifier\n",
                "  --audit-isa-gfx1030          Run static AMD RDNA 2 (gfx1030, Wave32) AMDGPU ISA verifier\n",
                "  --audit-isa-gfx1100          Run static AMD RDNA 3 (gfx1100/gfx1151) Wave32 ISA verifier\n",
                "  --audit-isa-gfx1200          Run static AMD RDNA 4 (gfx1200/gfx1201) Wave32 ISA verifier\n",
                "  --audit-amd                  Run umbrella AMD zero-ROCm HAL + all 7 ISA audits (gfx906/90a/942/950/1030/1100/1200)\n",
                "  --amd-probe                  Probe live /dev/kfd topology, ABI version, and zero-ROCm /proc/self/maps proof\n",
                "  --amd-live-smoke             Run live zero-ROCm /dev/kfd execution of 6 smoke kernels + bandwidth micro-timing\n",
                "  --verify-maxwell             Run live-silicon Maxwell sm_50/sm_52 verification & BW bench\n",
                "  --verify-pascal              Run live-silicon Pascal sm_60/sm_61 verification & BW bench\n",
                "  --verify-ampere              Run Ampere sm_80/sm_86 audit + live-silicon verification suite\n",
                "  --verify-ada                 Run live-silicon Ada Lovelace sm_89 verification (RTX 4090/4060/L40S)\n",
                "  --sm120-suite                Run live Blackwell sm_120a Tensor Core suite (IMMA/HMMA/OMMA MXFP4)\n",
                "  --sm120-ops                  Run live Blackwell sm_120a inference primitives & GDDR7 bandwidth suite\n",
                "  --sm120-infer-bench          Run live Blackwell sm_120a GQA Transformer verify & 32L Llama-3-8B bench\n",
                "  --sm120-qwen35 <PATH>        Run real Qwen3.5 (GGUF or NVFP4/FP8 SafeTensors dir) on Blackwell (0 CUDA)\n",
                "  --sm120-gqa <GGUF>           Run real Dense GQA GGUF (Qwen2.5/Qwen3/Llama-3/Mistral) on Blackwell (0 CUDA)\n",
                "  --sm120-nvfp4 <DIR>          Run native W4A16_NVFP4 + FP8 SafeTensors Qwen3.5 on Blackwell (0 CUDA)\n",
                "  --sm120-native-verify        Verify all 10 Blackwell Dense GQA & NVFP4/FP8 SASS kernels live on GPU\n",
                "  --qwen35 <PATH>              Run multi-GPU TP Qwen3.5 (GGUF or SafeTensors) on Volta sm_70 or Blackwell sm_120a\n",
                "  --qwen35-verify              Run live Volta sm_70 silicon verification for all 20 Qwen3.5 SASS kernels\n",
                "  --qwen35moe <PATH>           Run multi-GPU TP Qwen3.5-MoE / Qwen4Exp / Qwen3-MoE on Volta sm_70\n",
                "  --verify-qwen35moe           Run live Volta sm_70 silicon verification for MoE / Qwen4Exp / Dense GQA kernels\n",
                "  --verify-ds4-turbo           Run pure-CPU Track 9 DeepSeek-V4.1-Flash Turbo verification gates\n",
                "  --mtp-pruned-vocab <N>       Optional pruned MTP draft vocab size (0 = full 129280 vocab)\n",
                "  --dense-gqa <PATH>           Run multi-GPU TP Dense GQA (Qwen3 / Qwen2.5 / Llama-3 / Mistral) on Volta sm_70\n",
                "  --probe                      Auto-detect and probe all installed NVIDIA & AMD GPUs (0 CUDA, 0 ROCm)\n",
                "  --verify                     Auto-detect installed GPUs and run matching live verification suite(s)\n",
                "  --print-systemd-unit         Print a ready-to-install systemd --user unit\n",
                "  --export-cubin <PATH>        Emit standalone sm_70 ELF64 .cubin (zero ptxas)\n",
                "  --export-ds4-cubin <PATH>    Emit DeepSeek-V4.1 sm_70 .cubin (zero ptxas)\n",
                "  --pr52-verify                Run Dyalith Shield security verification gates\n",
                "  --bench                      Run benchmark suite and export JSON/Markdown report\n\n",
                "Common Options:\n",
                "  --config <PATH>              Load JSON server/engine config\n",
                "  --preset <NAME>              sre-1m | code-fast | research-10m | mxfp4-strict\n",
                "  --model <PATH>               Path to GGUF file or model directory (alias for --model-dir)\n",
                "  --model-dir <DIR>            Path to SafeTensors or Maya-S GGUF model directory\n",
                "  --gpus <LIST>                Comma-separated GPU indices (e.g. 0,1,2,3)\n",
                "  --host <ADDR> --port <PORT>  HTTP bind host and port (default: 127.0.0.1:8091)\n",
                "  --max-context <N>            Context length in tokens (native 1M; >1M uses YaRN)\n",
                "  --kv-mode <MODE>             auto | fp32 | k8v4 | sealkv4 (default: auto)\n",
                "  --embd-mmap <MODE>           auto | on | off disk-mmap embeddings (default: auto)\n",
                "  --kv-format <FMT>            fp4 | turboquant | int8 | fp16\n",
                "  --parallel <N>               Concurrent KV slots\n",
                "  --reasoning-effort <LVL>     none | low | medium | high | max | 1..100\n",
                "  --save-config <PATH>         Save resolved configuration to JSON\n",
                "  -V, --version                Print version and exit\n",
                "  -h, --help                   Show this help message and exit"
            ),
            env!("CARGO_PKG_VERSION")
        );
        std::process::exit(0);
    }
    if args.iter().skip(1).any(|a| a == "-V" || a == "--version") {
        println!("dyalith {}", env!("CARGO_PKG_VERSION"));
        std::process::exit(0);
    }
    let mut gpu: Option<usize> = None;
    let mut mode = "probe".to_string();
    let mut cubin = String::new();
    let mut func = "gemm_f16_nn_v2_sm70".to_string();
    let mut dump_mode = "nt".to_string();
    let mut dump_path = String::new();
    let mut m = 2304u32;
    let mut n = 2304u32;
    let mut k = 2304u32;
    let mut iters = 40usize;
    let mut hmma_stall = 1u8;
    let mut hmma_yield = false;
    let mut tile_sel = "both".to_string();
    let mut max_swiz = 3u8;

    // Two-pass order-independent CLI parse (`--config` & `--preset` in Pass 1; ALL explicit Maya flags in Pass 2)!
    #[cfg_attr(not(feature = "nvidia-sm70"), allow(unused_mut))]
    let (mut maya, config_path, preset_opt, dspark_explicit, model_dir_opt) =
        parse_maya_cli_two_pass(&args).unwrap_or_else(|e| {
            eprintln!("[ERROR] {e}");
            std::process::exit(2);
        });
    let mut bench_repeat: usize = 1;
    let mut bench_out: Option<String> = None;
    let mut save_config_path: Option<String> = None;
    let mut stream_out = false;
    let mut interactive_repl = false;
    let mut raw_prompt = false;
    let mut bench_tg: usize = 128;
    let mut bench_pp: Vec<usize> = Vec::new();
    let mut explicit_gpus = false;
    let mut prompt_text = "Explain how NVIDIA Volta Tensor Cores work in 2 clear sentences.".to_string();

    let next_arg = |args: &[String], i: &mut usize, flag: &str| -> String {
        *i += 1;
        if *i >= args.len() {
            eprintln!("Missing value for {flag}");
            std::process::exit(2);
        }
        args[*i].clone()
    };

    let mut i = 1;
    while i < args.len() {
        let raw_tok = args[i].as_str();
        let (flag, has_inline) = match raw_tok.split_once('=') {
            Some((f, _)) => (f, true),
            None => (raw_tok, false),
        };
        match flag {
            "--gpu" => {
                let v = next_arg(&args, &mut i, "--gpu");
                gpu = Some(v.parse().expect("invalid --gpu"));
            }
            "--probe" => mode = "probe".into(),
            "--verify" => mode = "verify".into(),
            "--hmma16" => mode = "hmma16".into(),
            "--gemm" => {
                mode = "gemm".into();
                cubin = next_arg(&args, &mut i, "--gemm");
            }
            "--suite-v2" => {
                mode = "suite-v2".into();
                cubin = next_arg(&args, &mut i, "--suite-v2");
            }
            "--sass-suite" => mode = "sass-suite".into(),
            "--sass-v3" => mode = "sass-v3".into(),
            "--ternary-suite" => mode = "ternary-suite".into(),
            "--export-cubin" => {
                mode = "export-cubin".into();
                dump_path = next_arg(&args, &mut i, "--export-cubin");
            }
            "--export-ds4-cubin" => {
                mode = "export-ds4-cubin".into();
                dump_path = next_arg(&args, &mut i, "--export-ds4-cubin");
            }
            "--ds4-suite" => mode = "ds4-suite".into(),
            "--mla-ops-suite" => mode = "mla-ops-suite".into(),
            "--pr2-verify" => mode = "pr2-verify".into(),
            "--pr4-verify" => mode = "pr4-verify".into(),
            "--pr24-cpu-bench" => mode = "pr24-cpu-bench".into(),
            "--pr24-verify" => mode = "pr24-verify".into(),
            "--pr25-diag" => mode = "pr25-diag".into(),
            "--pr25-verify" => mode = "pr25-verify".into(),
            "--pr26-xray" => mode = "pr26-xray".into(),
            "--pr27-verify" => mode = "pr27-verify".into(),
            "--pr28-verify" => mode = "pr28-verify".into(),
            "--pr29-verify" => mode = "pr29-verify".into(),
            "--pr30-verify" => mode = "pr30-verify".into(),
            "--pr31-verify" => mode = "pr31-verify".into(),
            "--pr32-verify" => mode = "pr32-verify".into(),
            "--pr33-verify" => mode = "pr33-verify".into(),
            "--pr34-verify" => mode = "pr34-verify".into(),
            "--pr35-verify" => mode = "pr35-verify".into(),
            "--pr36-verify" => mode = "pr36-verify".into(),
            "--pr37-verify" => mode = "pr37-verify".into(),
            "--pr38-verify" => mode = "pr38-verify".into(),
            "--pr39-verify" => mode = "pr39-verify".into(),
            "--pr40-verify" => mode = "pr40-verify".into(),
            "--pr40-discriminators" => mode = "pr40-discriminators".into(),
            "--pr41-verify" => mode = "pr41-verify".into(),
            "--pr42-verify" => mode = "pr42-verify".into(),
            "--pr43-verify" => mode = "pr43-verify".into(),
            "--pr44-verify" => mode = "pr44-verify".into(),
            "--pr45-verify" => mode = "pr45-verify".into(),
            "--pr46-verify" => mode = "pr46-verify".into(),
            "--pr52-verify" => mode = "pr52-verify".into(),
            "--verify-ds4-turbo" => mode = "verify-ds4-turbo".into(),
            "--replay-experts" => {
                mode = "replay-experts".into();
                save_config_path = Some(next_arg(&args, &mut i, "--replay-experts"));
            }
            "--replay-tree" => {
                mode = "replay-tree".into();
                dump_path = next_arg(&args, &mut i, "--replay-tree");
            }
            "--audit-sass" => mode = "audit-sass".into(),
            "--audit-sass-sm50" => mode = "audit-sass-sm50".into(),
            "--audit-sass-sm52" => mode = "audit-sass-sm52".into(),
            "--audit-sass-sm60" => mode = "audit-sass-sm60".into(),
            "--audit-sass-sm61" => mode = "audit-sass-sm61".into(),
            "--audit-sass-sm75" => mode = "audit-sass-sm75".into(),
            "--audit-sass-sm80" => mode = "audit-sass-sm80".into(),
            "--audit-sass-sm86" => mode = "audit-sass-sm86".into(),
            "--audit-sass-sm89" => mode = "audit-sass-sm89".into(),
            "--audit-sass-sm120" => mode = "audit-sass-sm120".into(),
            "--audit-hal-amdkfd" => mode = "audit-hal-amdkfd".into(),
            "--audit-isa-gfx906" => mode = "audit-isa-gfx906".into(),
            "--audit-isa-gfx90a" => mode = "audit-isa-gfx90a".into(),
            "--audit-isa-gfx942" => mode = "audit-isa-gfx942".into(),
            "--audit-isa-gfx950" => mode = "audit-isa-gfx950".into(),
            "--audit-isa-gfx1030" => mode = "audit-isa-gfx1030".into(),
            "--audit-isa-gfx1100" => mode = "audit-isa-gfx1100".into(),
            "--audit-isa-gfx1200" => mode = "audit-isa-gfx1200".into(),
            "--audit-amd" => mode = "audit-amd".into(),
            "--amd-probe" => mode = "amd-probe".into(),
            "--amd-live-smoke" => mode = "amd-live-smoke".into(),
            "--verify-maxwell" => mode = "verify-maxwell".into(),
            "--verify-pascal" => mode = "verify-pascal".into(),
            "--verify-turing" => mode = "verify-turing".into(),
            "--export-sm75-cubin" => {
                mode = "export-sm75-cubin".into();
                dump_path = next_arg(&args, &mut i, "--export-sm75-cubin");
            }
            "--verify-ampere" => mode = "verify-ampere".into(),
            "--verify-ada" => mode = "verify-ada".into(),
            "--sm120-suite" => mode = "sm120-suite".into(),
            "--sm120-ops" => mode = "sm120-ops".into(),
            "--sm120-infer-bench" => mode = "sm120-infer-bench".into(),
            "--sm120-qwen35" => {
                mode = "sm120-qwen35".into();
                dump_path = next_arg(&args, &mut i, "--sm120-qwen35");
            }
            "--sm120-gqa" => {
                mode = "sm120-gqa".into();
                dump_path = next_arg(&args, &mut i, "--sm120-gqa");
            }
            "--sm120-nvfp4" => {
                mode = "sm120-nvfp4".into();
                dump_path = next_arg(&args, &mut i, "--sm120-nvfp4");
            }
            "--sm120-native-verify" => mode = "sm120-native-verify".into(),
            "--qwen35" => {
                mode = "qwen35".into();
                dump_path = next_arg(&args, &mut i, "--qwen35");
            }
            "--qwen35-verify" => mode = "qwen35-verify".into(),
            "--qwen35moe" => {
                mode = "qwen35moe".into();
                dump_path = next_arg(&args, &mut i, "--qwen35moe");
            }
            "--verify-qwen35moe" | "--qwen35moe-verify" => mode = "verify-qwen35moe".into(),
            "--dense-gqa" => {
                mode = "dense-gqa".into();
                dump_path = next_arg(&args, &mut i, "--dense-gqa");
            }
            "--raw" => raw_prompt = true,
            "--bench-tg" => {
                let v = next_arg(&args, &mut i, "--bench-tg");
                bench_tg = v.parse().expect("invalid --bench-tg");
            }
            "--bench-pp" => {
                let v = next_arg(&args, &mut i, "--bench-pp");
                for part in v.split(',') {
                    let s = part.trim();
                    if !s.is_empty() {
                        bench_pp.push(s.parse().expect("invalid --bench-pp"));
                    }
                }
            }
            "--serve-sm120" => {
                mode = "serve-sm120".into();
                dump_path = next_arg(&args, &mut i, "--serve-sm120");
            }
            "--pr6-prof" => mode = "pr6-prof".into(),
            "--pr7-live-bench" => mode = "pr7-live-bench".into(),
            "--pr7-numa-bench" => mode = "pr7-numa-bench".into(),
            "--pr7-iq2-verify" => mode = "pr7-iq2-verify".into(),
            "--p2p-probe" => mode = "p2p-probe".into(),
            "--layer0-verify" => mode = "layer0-verify".into(),
            "--tok-test" => mode = "tok-test".into(),
            "--ds4-gen" => mode = "ds4-gen".into(),
            "--serve" => mode = "serve".into(),
            "--bench" => mode = "bench".into(),
            "--budget" => mode = "budget".into(),
            "--print-systemd-unit" => mode = "print-systemd-unit".into(),
            "--save-config" => {
                save_config_path = Some(next_arg(&args, &mut i, "--save-config"));
            }
            "--gpus" => {
                explicit_gpus = true;
                if !has_inline {
                    let _ = next_arg(&args, &mut i, flag);
                }
            }
            // Value-taking MayaConfig flags already parsed by two-pass `parse_maya_cli_two_pass`
            "--config" | "--preset" | "--host" | "--port" | "--api-key" | "--cors-origins"
            | "--brain-dir" | "--layers" | "--parallel" | "--kv-shadow-ram-gib"
            | "--system-prefix-cache-mib" | "--prefix-cache-dir" | "--mtp-pruned-vocab" | "--max-seq"
            | "--max-context" | "--yarn-factor" | "--kv-mode" | "--embd-mmap" | "--kv-format" | "--expert-slots"
            | "--vram-reserve-mib" | "--prewarm" | "--ram-margin-gb" | "--dspark-conf"
            | "--coupled-draft-temp"
            | "--prefill-chunk" | "--candidate-mult" | "--dsa-recency-eps" | "--recency-eps"
            | "--dsa-head-filter" | "--lru-admit-hits" | "--ram-skip-w" | "--ablate"
            | "--ablate-scale" | "--focus-file" | "--focus-scale"
            | "--shield-policy" | "--shield-probe-file" | "--shield-countersteer-file"
            | "--shield-countersteer-scale" | "--shield-tier2-endpoint"
            | "--reasoning-effort" | "--max-new" | "--max-tokens"
            | "--temp" | "--temperature" | "--top-p" | "--top-k" | "--min-p"
            | "--repeat-penalty" | "--repetition-penalty" | "--presence-penalty"
            | "--frequency-penalty" | "--seed" | "--stop" | "--model-dir" | "--model" => {
                if !has_inline {
                    let _ = next_arg(&args, &mut i, flag);
                }
            }
            // Boolean MayaConfig flags already parsed by two-pass `parse_maya_cli_two_pass`
            "--kv-resident" | "--kv-streaming" | "--preload-engram" | "--mmap-experts"
            | "--no-mmap-experts" | "--ram-skip" | "--dspark" | "--no-dspark"
            | "--coupled-drafts" | "--no-coupled-drafts"
            | "--prompt-lookup" | "--no-prompt-lookup" | "--fast-prefill" | "--no-fast-prefill"
            | "--cpu-cold-moe" | "--no-cpu-cold-moe" | "--ablate-default"
            | "--shield-plan-fork" | "--shield-counterfactual" | "--shield-evidence-extract" => {}
            "--bench-repeat" => {
                let v = next_arg(&args, &mut i, "--bench-repeat");
                bench_repeat = v.parse().expect("invalid --bench-repeat");
            }
            "--bench-out" => {
                bench_out = Some(next_arg(&args, &mut i, "--bench-out"));
            }
            "--stream" => stream_out = true,
            "--interactive" => interactive_repl = true,
            "--prompt" => prompt_text = next_arg(&args, &mut i, "--prompt"),
            "--pack-suite" => mode = "pack-suite".into(),
            "--ns-suite" => mode = "ns-suite".into(),
            "--gemv-suite" => mode = "gemv-suite".into(),
            "--dump-ternary" => {
                mode = "dump-ternary".into();
                dump_mode = next_arg(&args, &mut i, "--dump-ternary");
                dump_path = next_arg(&args, &mut i, "--dump-ternary");
            }
            "--v3-one" => {
                mode = "v3-one".into();
                tile_sel = next_arg(&args, &mut i, "--v3-one");
                dump_mode = next_arg(&args, &mut i, "--v3-one");
            }
            "--tile" => tile_sel = next_arg(&args, &mut i, "--tile"),
            "--swiz" => {
                let v = next_arg(&args, &mut i, "--swiz");
                max_swiz = v.parse().expect("invalid --swiz");
            }
            "--dump-v3" => {
                mode = "dump-v3".into();
                tile_sel = next_arg(&args, &mut i, "--dump-v3");
                dump_mode = next_arg(&args, &mut i, "--dump-v3");
                dump_path = next_arg(&args, &mut i, "--dump-v3");
            }
            "--sass-one" => {
                mode = "sass-one".into();
                dump_mode = next_arg(&args, &mut i, "--sass-one");
            }
            "--hmma-stall" => {
                let v = next_arg(&args, &mut i, "--hmma-stall");
                hmma_stall = v.parse().expect("invalid --hmma-stall");
            }
            "--hmma-yield" => hmma_yield = true,
            "--dump-sass" => {
                mode = "dump-sass".into();
                dump_mode = next_arg(&args, &mut i, "--dump-sass");
                dump_path = next_arg(&args, &mut i, "--dump-sass");
            }
            "--func" => func = next_arg(&args, &mut i, "--func"),
            "--M" => {
                let v = next_arg(&args, &mut i, "--M");
                m = v.parse().expect("invalid --M");
            }
            "--N" => {
                let v = next_arg(&args, &mut i, "--N");
                n = v.parse().expect("invalid --N");
            }
            "--K" => {
                let v = next_arg(&args, &mut i, "--K");
                k = v.parse().expect("invalid --K");
            }
            "--iters" => {
                let v = next_arg(&args, &mut i, "--iters");
                iters = v.parse().expect("invalid --iters");
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(ref sp) = save_config_path {
        if let Err(e) = maya.save_file(sp) {
            eprintln!("[ERROR] {e}");
            std::process::exit(1);
        }
        println!("Saved MayaConfig JSON -> {sp}");
    }

    let res = match mode.as_str() {
        "probe" => run_probe_unified(gpu),
        "verify" => run_verify_unified(gpu),
        "hmma16" => {
            #[cfg(feature = "nvidia-sm70")]
            { sm70_cli::run_hmma16(gpu) }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--hmma16", "nvidia-sm70") }
        }
        "gemm" => {
            #[cfg(feature = "nvidia-sm70")]
            { sm70_cli::run_gemm(gpu, &cubin, &func, m, n, k, iters) }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--gemm", "nvidia-sm70") }
        }
        "suite-v2" => {
            #[cfg(feature = "nvidia-sm70")]
            { sm70_cli::run_suite_v2(gpu, &cubin, iters) }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--suite-v2", "nvidia-sm70") }
        }
        "sass-suite" => {
            #[cfg(feature = "nvidia-sm70")]
            {
                let cfg = volta_tc_nocuda::gemm_sm70::SassGemmConfig { hmma_stall, hmma_yield };
                sm70_cli::run_sass_suite(gpu, iters, cfg)
            }
            #[cfg(not(feature = "nvidia-sm70"))]
            {
                let _ = (hmma_stall, hmma_yield);
                feature_disabled("--sass-suite", "nvidia-sm70")
            }
        }
        "sass-v3" => {
            #[cfg(feature = "nvidia-sm70")]
            { sm70_cli::run_sass_v3_suite(gpu, &tile_sel, max_swiz, hmma_stall, iters) }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--sass-v3", "nvidia-sm70") }
        }
        "v3-one" => {
            #[cfg(feature = "nvidia-sm70")]
            { sm70_cli::run_sass_v3_one(gpu, &tile_sel, &dump_mode, max_swiz, hmma_stall, m, n, k, iters) }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--v3-one", "nvidia-sm70") }
        }
        "ternary-suite" => {
            #[cfg(feature = "nvidia-sm70")]
            { sm70_cli::run_ternary_suite(gpu, max_swiz, hmma_stall, iters) }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--ternary-suite", "nvidia-sm70") }
        }
        "export-cubin" => {
            #[cfg(feature = "nvidia-sm70")]
            { sm70_cli::run_export_cubin(&dump_path) }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--export-cubin", "nvidia-sm70") }
        }
        "export-ds4-cubin" => {
            #[cfg(feature = "nvidia-sm70")]
            {
                let bytes = volta_tc_nocuda::build_ds4_sm70_cubin();
                fs::write(&dump_path, &bytes)
                    .map_err(|e| format!("write {dump_path}: {e}"))
                    .map(|_| println!("Wrote {} bytes (36 DS4 sm_70 kernels, ZERO ptxas) -> {dump_path}", bytes.len()))
            }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--export-ds4-cubin", "nvidia-sm70") }
        }
        "ds4-suite" => {
            #[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
            { volta_tc_nocuda::ds4_bench::run_ds4_suite(gpu, iters, model_dir_opt.as_deref()) }
            #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))]
            { feature_disabled("--ds4-suite", "nvidia-sm70,verify") }
        }
        "mla-ops-suite" => {
            #[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
            { volta_tc_nocuda::ds4_bench::run_mla_ops_suite(gpu, iters, model_dir_opt.as_deref()) }
            #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))]
            { feature_disabled("--mla-ops-suite", "nvidia-sm70,verify") }
        }
        "pr2-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr2_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr2-verify", "nvidia-sm70,verify") } }
        "pr4-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr4_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr4-verify", "nvidia-sm70,verify") } }
        "pr24-cpu-bench" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr24_cpu_bench() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr24-cpu-bench", "nvidia-sm70,verify") } }
        "pr24-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr24_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr24-verify", "nvidia-sm70,verify") } }
        "pr25-diag" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr25_diag(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr25-diag", "nvidia-sm70,verify") } }
        "pr25-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr25_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr25-verify", "nvidia-sm70,verify") } }
        "pr26-xray" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr26_xray(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr26-xray", "nvidia-sm70,verify") } }
        "pr27-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr27_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr27-verify", "nvidia-sm70,verify") } }
        "pr28-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr28_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr28-verify", "nvidia-sm70,verify") } }
        "pr29-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr29_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr29-verify", "nvidia-sm70,verify") } }
        "pr30-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr30_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr30-verify", "nvidia-sm70,verify") } }
        "pr31-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr31_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr31-verify", "nvidia-sm70,verify") } }
        "pr32-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr32_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr32-verify", "nvidia-sm70,verify") } }
        "pr33-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr33_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr33-verify", "nvidia-sm70,verify") } }
        "pr34-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr34_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr34-verify", "nvidia-sm70,verify") } }
        "pr35-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr35_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr35-verify", "nvidia-sm70,verify") } }
        "pr36-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr36_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr36-verify", "nvidia-sm70,verify") } }
        "pr37-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr37_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr37-verify", "nvidia-sm70,verify") } }
        "pr38-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr38_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr38-verify", "nvidia-sm70,verify") } }
        "pr39-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr39_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr39-verify", "nvidia-sm70,verify") } }
        "pr40-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr40_verify::run_pr40_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr40-verify", "nvidia-sm70,verify") } }
        "pr40-discriminators" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr40_verify::run_pr40_discriminators(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr40-discriminators", "nvidia-sm70,verify") } }
        "pr41-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr41_verify::run_pr41_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr41-verify", "nvidia-sm70,verify") } }
        "pr42-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr42_verify::run_pr42_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr42-verify", "nvidia-sm70,verify") } }
        "pr43-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr43_verify::run_pr43_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr43-verify", "nvidia-sm70,verify") } }
        "pr44-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr44_verify::run_pr44_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr44-verify", "nvidia-sm70,verify") } }
        "pr45-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr45_verify::run_pr45_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr45-verify", "nvidia-sm70,verify") } }
        "pr46-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr46_verify::run_pr46_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr46-verify", "nvidia-sm70,verify") } }
        "pr52-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr52_verify::run_pr52_verify() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr52-verify", "nvidia-sm70,verify") } }
        "verify-ds4-turbo" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_turbo_verify::run_verify_ds4_turbo() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--verify-ds4-turbo", "nvidia-sm70,verify") } }
        "replay-experts" => {
            #[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
            {
                match save_config_path.as_deref() {
                    Some(p) => volta_tc_nocuda::pr40_verify::run_replay_experts(p, 6_332),
                    None => Err("missing path for --replay-experts".to_string()),
                }
            }
            #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))]
            { feature_disabled("--replay-experts", "nvidia-sm70,verify") }
        }
        "replay-tree" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::pr42_verify::run_replay_tree(&dump_path) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--replay-tree", "nvidia-sm70,verify") } }
        "audit-sass" => { #[cfg(feature = "nvidia-sm70")] { volta_tc_nocuda::audit_sass::run_audit_sass_cli() } #[cfg(not(feature = "nvidia-sm70"))] { feature_disabled("--audit-sass", "nvidia-sm70") } }
        "audit-sass-sm50" => { #[cfg(all(feature = "verify", feature = "nvidia-sm5x-sm6x"))] { volta_tc_nocuda::pascal_verify::run_audit_sass_sm50_cli() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm5x-sm6x")))] { feature_disabled("--audit-sass-sm50", "nvidia-sm5x-sm6x,verify") } }
        "audit-sass-sm52" => { #[cfg(all(feature = "verify", feature = "nvidia-sm5x-sm6x"))] { volta_tc_nocuda::pascal_verify::run_audit_sass_sm52_cli() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm5x-sm6x")))] { feature_disabled("--audit-sass-sm52", "nvidia-sm5x-sm6x,verify") } }
        "audit-sass-sm60" => { #[cfg(all(feature = "verify", feature = "nvidia-sm5x-sm6x"))] { volta_tc_nocuda::pascal_verify::run_audit_sass_sm60_cli() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm5x-sm6x")))] { feature_disabled("--audit-sass-sm60", "nvidia-sm5x-sm6x,verify") } }
        "audit-sass-sm61" => { #[cfg(all(feature = "verify", feature = "nvidia-sm5x-sm6x"))] { volta_tc_nocuda::pascal_verify::run_audit_sass_sm61_cli() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm5x-sm6x")))] { feature_disabled("--audit-sass-sm61", "nvidia-sm5x-sm6x,verify") } }
        "audit-sass-sm75" => { #[cfg(all(feature = "verify", feature = "nvidia-sm75"))] { volta_tc_nocuda::turing_verify::run_audit_sass_sm75_cli() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm75")))] { feature_disabled("--audit-sass-sm75", "nvidia-sm75,verify") } }
        "audit-sass-sm80" => { #[cfg(all(feature = "verify", feature = "nvidia-sm8x"))] { volta_tc_nocuda::ampere_verify::run_audit_sass_sm80_cli() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm8x")))] { feature_disabled("--audit-sass-sm80", "nvidia-sm8x,verify") } }
        "audit-sass-sm86" => { #[cfg(all(feature = "verify", feature = "nvidia-sm8x"))] { volta_tc_nocuda::ampere_verify::run_audit_sass_sm86_cli() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm8x")))] { feature_disabled("--audit-sass-sm86", "nvidia-sm8x,verify") } }
        "audit-sass-sm89" => { #[cfg(all(feature = "verify", feature = "nvidia-sm89"))] { volta_tc_nocuda::ada_verify::run_audit_sass_sm89_cli() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm89")))] { feature_disabled("--audit-sass-sm89", "nvidia-sm89,verify") } }
        "audit-sass-sm120" => { #[cfg(all(feature = "verify", feature = "nvidia-sm120"))] { volta_tc_nocuda::sm120_bench::run_audit_sass_sm120_cli() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm120")))] { feature_disabled("--audit-sass-sm120", "nvidia-sm120,verify") } }
        "audit-hal-amdkfd" => { #[cfg(any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))] { volta_tc_nocuda::audit_hal_amdkfd::run_audit_hal_amdkfd_cli() } #[cfg(not(any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna")))] { feature_disabled("--audit-hal-amdkfd", "amd") } }
        "audit-isa-gfx906" => { #[cfg(feature = "amd-vega-rdna2")] { volta_tc_nocuda::dyalith_isa_vega_rdna2::cli::run_audit_isa_gfx906_cli() } #[cfg(not(feature = "amd-vega-rdna2"))] { feature_disabled("--audit-isa-gfx906", "amd-vega-rdna2") } }
        "audit-isa-gfx90a" => { #[cfg(feature = "amd-cdna")] { dyalith_isa_cdna::audit_cdna::run_audit_isa_gfx90a_cli() } #[cfg(not(feature = "amd-cdna"))] { feature_disabled("--audit-isa-gfx90a", "amd-cdna") } }
        "audit-isa-gfx942" => { #[cfg(feature = "amd-cdna")] { dyalith_isa_cdna::audit_cdna::run_audit_isa_gfx942_cli() } #[cfg(not(feature = "amd-cdna"))] { feature_disabled("--audit-isa-gfx942", "amd-cdna") } }
        "audit-isa-gfx950" => { #[cfg(feature = "amd-cdna")] { dyalith_isa_cdna::audit_cdna::run_audit_isa_gfx950_cli() } #[cfg(not(feature = "amd-cdna"))] { feature_disabled("--audit-isa-gfx950", "amd-cdna") } }
        "audit-isa-gfx1030" => { #[cfg(feature = "amd-vega-rdna2")] { volta_tc_nocuda::dyalith_isa_vega_rdna2::cli::run_audit_isa_gfx1030_cli() } #[cfg(not(feature = "amd-vega-rdna2"))] { feature_disabled("--audit-isa-gfx1030", "amd-vega-rdna2") } }
        "audit-isa-gfx1100" => { #[cfg(feature = "amd-rdna")] { dyalith_isa_rdna::audit_rdna::run_audit_isa_gfx1100_cli() } #[cfg(not(feature = "amd-rdna"))] { feature_disabled("--audit-isa-gfx1100", "amd-rdna") } }
        "audit-isa-gfx1200" => { #[cfg(feature = "amd-rdna")] { dyalith_isa_rdna::audit_rdna::run_audit_isa_gfx1200_cli() } #[cfg(not(feature = "amd-rdna"))] { feature_disabled("--audit-isa-gfx1200", "amd-rdna") } }
        "audit-amd" => { #[cfg(all(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))] { run_audit_amd_cli() } #[cfg(not(all(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna")))] { feature_disabled("--audit-amd", "amd") } }
        "amd-probe" => { #[cfg(any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))] { run_probe_amd() } #[cfg(not(any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna")))] { feature_disabled("--amd-probe", "amd") } }
        "amd-live-smoke" => { #[cfg(all(feature = "verify", any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna")))] { volta_tc_nocuda::amd_live::run_amd_live_smoke_cli() } #[cfg(not(all(feature = "verify", any(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))))] { feature_disabled("--amd-live-smoke", "amd,verify") } }
        "verify-maxwell" => { #[cfg(all(feature = "verify", feature = "nvidia-sm5x-sm6x"))] { volta_tc_nocuda::pascal_verify::run_verify_maxwell(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm5x-sm6x")))] { feature_disabled("--verify-maxwell", "nvidia-sm5x-sm6x,verify") } }
        "verify-pascal" => { #[cfg(all(feature = "verify", feature = "nvidia-sm5x-sm6x"))] { volta_tc_nocuda::pascal_verify::run_verify_pascal(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm5x-sm6x")))] { feature_disabled("--verify-pascal", "nvidia-sm5x-sm6x,verify") } }
        "verify-turing" => { #[cfg(all(feature = "verify", feature = "nvidia-sm75"))] { volta_tc_nocuda::turing_verify::run_verify_turing(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm75")))] { feature_disabled("--verify-turing", "nvidia-sm75,verify") } }
        "export-sm75-cubin" => { #[cfg(all(feature = "verify", feature = "nvidia-sm75"))] { volta_tc_nocuda::turing_verify::run_export_sm75_cubin_cli(&dump_path) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm75")))] { feature_disabled("--export-sm75-cubin", "nvidia-sm75,verify") } }
        "verify-ampere" => { #[cfg(all(feature = "verify", feature = "nvidia-sm8x"))] { volta_tc_nocuda::ampere_verify::run_verify_ampere(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm8x")))] { feature_disabled("--verify-ampere", "nvidia-sm8x,verify") } }
        "verify-ada" => { #[cfg(all(feature = "verify", feature = "nvidia-sm89"))] { volta_tc_nocuda::ada_verify::run_verify_ada(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm89")))] { feature_disabled("--verify-ada", "nvidia-sm89,verify") } }
        "sm120-suite" => { #[cfg(all(feature = "verify", feature = "nvidia-sm120"))] { volta_tc_nocuda::sm120_bench::run_sm120_suite(gpu, iters) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm120")))] { feature_disabled("--sm120-suite", "nvidia-sm120,verify") } }
        "sm120-ops" => { #[cfg(all(feature = "verify", feature = "nvidia-sm120"))] { volta_tc_nocuda::sm120_bench::run_sm120_ops_suite(gpu, iters) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm120")))] { feature_disabled("--sm120-ops", "nvidia-sm120,verify") } }
        "sm120-infer-bench" => { #[cfg(all(feature = "verify", feature = "nvidia-sm120"))] { volta_tc_nocuda::sm120_bench::run_sm120_infer_bench(gpu, iters) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm120")))] { feature_disabled("--sm120-infer-bench", "nvidia-sm120,verify") } }
        "sm120-qwen35" => { #[cfg(all(feature = "verify", feature = "nvidia-sm120"))] { volta_tc_nocuda::sm120_bench::run_sm120_qwen35(gpu, &dump_path, &prompt_text, maya.default_sampling.max_tokens) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm120")))] { feature_disabled("--sm120-qwen35", "nvidia-sm120,verify") } }
        "sm120-gqa" => { #[cfg(all(feature = "verify", feature = "nvidia-sm120"))] { volta_tc_nocuda::sm120_bench::run_sm120_gqa(gpu, &dump_path, &prompt_text, maya.default_sampling.max_tokens) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm120")))] { feature_disabled("--sm120-gqa", "nvidia-sm120,verify") } }
        "sm120-nvfp4" => { #[cfg(all(feature = "verify", feature = "nvidia-sm120"))] { volta_tc_nocuda::sm120_bench::run_sm120_nvfp4(gpu, &dump_path, &prompt_text, maya.default_sampling.max_tokens) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm120")))] { feature_disabled("--sm120-nvfp4", "nvidia-sm120,verify") } }
        "sm120-native-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm120"))] { volta_tc_nocuda::sm120_bench::verify_native_model_kernels_live(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm120")))] { feature_disabled("--sm120-native-verify", "nvidia-sm120,verify") } }
        "qwen35-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::qwen35_verify::run_qwen35_sm70_kernel_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--qwen35-verify", "nvidia-sm70,verify") } }
        "verify-qwen35moe" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::qwen35moe_verify::run_qwen35moe_sm70_kernel_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--verify-qwen35moe", "nvidia-sm70,verify") } }
        "qwen35moe" => {
            #[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
            {
                let gpu_slice_owned: Option<Vec<usize>> = if explicit_gpus {
                    Some(maya.gpus.clone())
                } else if let Some(g) = gpu {
                    Some(vec![g])
                } else {
                    None
                };
                let max_seq = maya.max_context.clamp(1024, 16_384);
                volta_tc_nocuda::qwen35moe_verify::run_qwen35moe_cli(
                    gpu_slice_owned.as_deref(),
                    &dump_path,
                    &prompt_text,
                    maya.default_sampling.max_tokens,
                    &maya.default_sampling,
                    raw_prompt,
                    bench_tg,
                    &bench_pp,
                    max_seq,
                )
            }
            #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))]
            { feature_disabled("--qwen35moe", "nvidia-sm70,verify") }
        }
        "dense-gqa" => {
            #[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
            {
                let gpu_slice_owned: Option<Vec<usize>> = if explicit_gpus {
                    Some(maya.gpus.clone())
                } else if let Some(g) = gpu {
                    Some(vec![g])
                } else {
                    None
                };
                let max_seq = maya.max_context.clamp(1024, 16_384);
                volta_tc_nocuda::qwen35moe_verify::run_dense_gqa_cli(
                    gpu_slice_owned.as_deref(),
                    &dump_path,
                    &prompt_text,
                    maya.default_sampling.max_tokens,
                    &maya.default_sampling,
                    raw_prompt,
                    bench_tg,
                    max_seq,
                )
            }
            #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))]
            { feature_disabled("--dense-gqa", "nvidia-sm70,verify") }
        }
        "qwen35" => {
            #[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
            {
                let gpu_slice_owned: Option<Vec<usize>> = if explicit_gpus {
                    Some(maya.gpus.clone())
                } else if let Some(g) = gpu {
                    Some(vec![g])
                } else {
                    None
                };
                let cards_opt = volta_tc_nocuda::volta_dev::enumerate_cards().ok();
                let target_is_maxwell_or_pascal = cards_opt.as_ref().map(|cards| {
                    if let Some(ref gs) = gpu_slice_owned {
                        gs.first()
                            .and_then(|&g| cards.iter().find(|c| c.minor as usize == g || c.index == g))
                            .map(|c| c.is_maxwell_or_pascal())
                            .unwrap_or(false)
                    } else {
                        cards.iter().any(|c| c.is_maxwell_or_pascal())
                            && !cards.iter().any(|c| c.is_volta() || c.is_blackwell())
                    }
                }).unwrap_or(false);
                let target_is_turing = cards_opt.as_ref().map(|cards| {
                    if let Some(ref gs) = gpu_slice_owned {
                        gs.first()
                            .and_then(|&g| cards.iter().find(|c| c.minor as usize == g || c.index == g))
                            .map(|c| c.is_turing())
                            .unwrap_or(false)
                    } else {
                        cards.iter().any(|c| c.is_turing())
                            && !cards.iter().any(|c| c.is_volta() || c.is_blackwell())
                    }
                }).unwrap_or(false);
                if target_is_turing {
                    #[cfg(feature = "nvidia-sm75")]
                    {
                        let req_g = gpu_slice_owned.as_deref().and_then(|s| s.first().copied());
                        volta_tc_nocuda::turing_verify::run_turing_qwen35_cli(
                            req_g,
                            &dump_path,
                            &prompt_text,
                            maya.default_sampling.max_tokens,
                            bench_tg,
                            maya.max_context,
                        )
                    }
                    #[cfg(not(feature = "nvidia-sm75"))]
                    { feature_disabled("--qwen35 (Turing)", "nvidia-sm75,verify") }
                } else if target_is_maxwell_or_pascal {
                    #[cfg(feature = "nvidia-sm5x-sm6x")]
                    {
                        let req_g = gpu_slice_owned.as_deref().and_then(|s| s.first().copied());
                        volta_tc_nocuda::pascal_verify::run_pascal_qwen35_cli(
                            req_g,
                            &dump_path,
                            &prompt_text,
                            maya.default_sampling.max_tokens,
                            bench_tg,
                            maya.max_context,
                            false,
                            maya.kv_cache_mode,
                            maya.embd_mmap_mode,
                        )
                    }
                    #[cfg(not(feature = "nvidia-sm5x-sm6x"))]
                    { feature_disabled("--qwen35 (Maxwell/Pascal)", "nvidia-sm5x-sm6x,verify") }
                } else {
                    let max_seq = maya.max_context.clamp(1024, 262_144);
                    volta_tc_nocuda::qwen35_verify::run_qwen35_cli(
                        gpu_slice_owned.as_deref(),
                        &dump_path,
                        &prompt_text,
                        maya.default_sampling.max_tokens,
                        &maya.default_sampling,
                        raw_prompt,
                        bench_tg,
                        &bench_pp,
                        max_seq,
                    )
                }
            }
            #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))]
            { feature_disabled("--qwen35", "nvidia-sm70,verify") }
        }
        "pr6-prof" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr6_prof(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr6-prof", "nvidia-sm70,verify") } }
        "pr7-live-bench" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr7_live_bench(&maya) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr7-live-bench", "nvidia-sm70,verify") } }
        "pr7-numa-bench" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr7_numa_bench() } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr7-numa-bench", "nvidia-sm70,verify") } }
        "pr7-iq2-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_pr7_iq2_verify(gpu) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--pr7-iq2-verify", "nvidia-sm70,verify") } }
        "p2p-probe" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_bench::run_p2p_probe(&maya.gpus) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--p2p-probe", "nvidia-sm70,verify") } }
        "layer0-verify" => { #[cfg(all(feature = "verify", feature = "nvidia-sm70"))] { volta_tc_nocuda::ds4_layer0::run_layer0_verify(gpu, &maya.model_dir) } #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))] { feature_disabled("--layer0-verify", "nvidia-sm70,verify") } }
        "tok-test" => (|| -> Result<(), String> {
            let dir = &maya.model_dir;
            let t0 = std::time::Instant::now();
            let tok = volta_tc_nocuda::ds4_tokenizer::Ds4Tokenizer::from_model_dir(dir)?;
            let t1 = std::time::Instant::now();
            let mut eng = volta_tc_nocuda::ds4_tokenizer::EngramHashState::build(&tok)?;
            let t2 = std::time::Instant::now();
            let p_en = tok.encode_chat_prompt("Explain how NVIDIA Volta Tensor Cores work in 2 sentences.", false);
            let p_ru = tok.encode_chat_prompt("Привет! Объясни простыми словами, как работают тензорные ядра Volta.", false);
            let h_ru = eng.compute_hashes(&p_ru, 0);
            println!("Tokenizer loaded in {:.2}s (vocab={}), Engram built in {:.2}s (compressed_vocab={}, pad={})",
                (t1 - t0).as_secs_f64(), tok.vocab_size, (t2 - t1).as_secs_f64(), eng.compressed_vocab_size, eng.pad_id);
            println!("EN ids ({}): {:?} -> {:?}", p_en.len(), &p_en[..p_en.len().min(12)], tok.decode(&p_en, false));
            println!("RU ids ({}): {:?} -> {:?}", p_ru.len(), &p_ru[..p_ru.len().min(12)], tok.decode(&p_ru, false));
            println!("Engram RU last-tok hashes L1[0..4]={:?} L14[0..4]={:?}", &h_ru.last().unwrap()[0][..4], &h_ru.last().unwrap()[1][..4]);
            Ok(())
        })(),
        "serve-sm120" => {
            #[cfg(all(feature = "nvidia-sm70", feature = "nvidia-sm120"))]
            {
                let max_seq = if maya.max_context > 0 && maya.max_context <= 131_072 {
                    maya.max_context
                } else {
                    4096
                };
                volta_tc_nocuda::sm120_server::run_sm120_http_server(maya, Path::new(&dump_path), gpu, max_seq)
            }
            #[cfg(not(all(feature = "nvidia-sm70", feature = "nvidia-sm120")))]
            { feature_disabled("--serve-sm120", "nvidia-sm70,nvidia-sm120") }
        }
        "serve" => {
            #[cfg(feature = "nvidia-sm70")]
            {
                if let Ok(cards) = volta_tc_nocuda::volta_dev::enumerate_cards() {
                    if let Some(c) = cards.first() {
                        println!(
                            "Auto-detected GPU: /dev/nvidia{} ({}) -> backend: auto-serve",
                            c.minor,
                            c.arch_label()
                        );
                    }
                }
                volta_tc_nocuda::server::run_http_server(maya)
            }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--serve", "nvidia-sm70") }
        }
        "bench" => {
            #[cfg(all(feature = "verify", feature = "nvidia-sm70"))]
            {
                let is_qwen35_model = matches!(
                    dyalith_formats::qwen35_loader::detect_model_arch(&maya.model_dir),
                    Ok(dyalith_formats::qwen35_loader::DetectedModelArch::Qwen35)
                );
                let target_is_maxwell_or_pascal = volta_tc_nocuda::volta_dev::enumerate_cards()
                    .ok()
                    .map(|cards| {
                        let sel = gpu.or_else(|| {
                            if explicit_gpus {
                                maya.gpus.first().copied()
                            } else {
                                None
                            }
                        });
                        if let Some(g) = sel {
                            cards
                                .iter()
                                .find(|c| c.minor as usize == g || c.index == g)
                                .map(|c| c.is_maxwell_or_pascal())
                                .unwrap_or(false)
                        } else {
                            cards.iter().any(|c| c.is_maxwell_or_pascal())
                                && !cards.iter().any(|c| c.is_volta() || c.is_blackwell())
                        }
                    })
                    .unwrap_or(false);
                if is_qwen35_model && target_is_maxwell_or_pascal {
                    #[cfg(feature = "nvidia-sm5x-sm6x")]
                    {
                        let req_g = gpu.or_else(|| {
                            if explicit_gpus {
                                maya.gpus.first().copied()
                            } else {
                                None
                            }
                        });
                        volta_tc_nocuda::pascal_verify::run_pascal_qwen35_cli(
                            req_g,
                            &maya.model_dir,
                            &prompt_text,
                            maya.default_sampling.max_tokens,
                            bench_tg,
                            maya.max_context,
                            true,
                            maya.kv_cache_mode,
                            maya.embd_mmap_mode,
                        )
                    }
                    #[cfg(not(feature = "nvidia-sm5x-sm6x"))]
                    { feature_disabled("--bench (Maxwell/Pascal)", "nvidia-sm5x-sm6x,verify") }
                } else if let Some(res) =
                    volta_tc_nocuda::qwen35moe_verify::run_modular_bench_if_applicable(
                        &maya,
                        explicit_gpus,
                        bench_tg,
                        bench_out.as_deref(),
                    )
                {
                    res
                } else {
                    volta_tc_nocuda::ds4_bench::run_ds4_bench_export(&maya, bench_out.as_deref())
                }
            }
            #[cfg(not(all(feature = "verify", feature = "nvidia-sm70")))]
            { feature_disabled("--bench", "nvidia-sm70,verify") }
        }
        "budget" => {
            #[cfg(any(
                feature = "nvidia-sm5x-sm6x",
                feature = "nvidia-sm70",
                feature = "nvidia-sm75",
                feature = "nvidia-sm8x",
                feature = "nvidia-sm89",
                feature = "nvidia-sm120"
            ))]
            let gpu_mib = volta_tc_nocuda::volta_dev::enumerate_cards()
                .ok()
                .and_then(|cs| cs.into_iter().find(|c| c.minor as usize == maya.gpus[0]).map(|c| c.fb_mib as usize))
                .unwrap_or(32768);
            #[cfg(not(any(
                feature = "nvidia-sm5x-sm6x",
                feature = "nvidia-sm70",
                feature = "nvidia-sm75",
                feature = "nvidia-sm8x",
                feature = "nvidia-sm89",
                feature = "nvidia-sm120"
            )))]
            let gpu_mib = 32768usize;
            let b = compute_resource_budget(&maya, gpu_mib, read_host_ram_info());
            println!("{}", b.to_json());
            Ok(())
        }
        "print-systemd-unit" => {
            let bin = env::current_exe()
                .ok()
                .and_then(|p| p.to_str().map(|s| s.to_string()))
                .unwrap_or_else(|| "/usr/local/bin/dyalith".to_string());
            let cfg_p = config_path.as_deref().unwrap_or("%h/.config/dyalith/config.json");
            print!("{}", render_systemd_user_unit(&bin, cfg_p));
            Ok(())
        }
        "ds4-gen" => {
            #[cfg(feature = "nvidia-sm70")]
            {
                if config_path.is_none() && preset_opt.is_none() && dspark_explicit.is_none() {
                    maya.use_dspark = false;
                }
                let run_cfg = volta_tc_nocuda::ds4_engine::Ds4RunConfig {
                    maya,
                    bench_repeat,
                    stream: stream_out,
                    interactive: interactive_repl,
                    prompt: prompt_text.clone(),
                };
                volta_tc_nocuda::ds4_engine::run_ds4_generate(&run_cfg)
            }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--ds4-gen", "nvidia-sm70") }
        }
        "pack-suite" => { #[cfg(feature = "nvidia-sm70")] { sm70_cli::run_pack_suite(gpu, iters) } #[cfg(not(feature = "nvidia-sm70"))] { feature_disabled("--pack-suite", "nvidia-sm70") } }
        "ns-suite" => { #[cfg(feature = "nvidia-sm70")] { sm70_cli::run_ns_suite(gpu, iters) } #[cfg(not(feature = "nvidia-sm70"))] { feature_disabled("--ns-suite", "nvidia-sm70") } }
        "gemv-suite" => { #[cfg(feature = "nvidia-sm70")] { sm70_cli::run_gemv_suite(gpu, iters) } #[cfg(not(feature = "nvidia-sm70"))] { feature_disabled("--gemv-suite", "nvidia-sm70") } }
        "dump-ternary" => { #[cfg(feature = "nvidia-sm70")] { sm70_cli::dump_ternary(&dump_mode, &dump_path) } #[cfg(not(feature = "nvidia-sm70"))] { feature_disabled("--dump-ternary", "nvidia-sm70") } }
        "sass-one" => {
            #[cfg(feature = "nvidia-sm70")]
            {
                let cfg = volta_tc_nocuda::gemm_sm70::SassGemmConfig { hmma_stall, hmma_yield };
                sm70_cli::run_sass_one(gpu, &dump_mode, m, n, k, iters, cfg)
            }
            #[cfg(not(feature = "nvidia-sm70"))]
            { feature_disabled("--sass-one", "nvidia-sm70") }
        }
        "dump-sass" => { #[cfg(feature = "nvidia-sm70")] { sm70_cli::run_dump_sass(&dump_mode, &dump_path) } #[cfg(not(feature = "nvidia-sm70"))] { feature_disabled("--dump-sass", "nvidia-sm70") } }
        "dump-v3" => { #[cfg(feature = "nvidia-sm70")] { sm70_cli::dump_sass_v3(&tile_sel, &dump_mode, &dump_path) } #[cfg(not(feature = "nvidia-sm70"))] { feature_disabled("--dump-v3", "nvidia-sm70") } }
        _ => unreachable!(),
    };

    let _ = (
        &cubin, &func, &dump_mode, &dump_path, m, n, k, iters, hmma_stall, hmma_yield, &tile_sel,
        max_swiz, &preset_opt, dspark_explicit, &model_dir_opt, bench_repeat, &bench_out,
        stream_out, interactive_repl, raw_prompt, bench_tg, &bench_pp, explicit_gpus, &prompt_text,
        &config_path,
    );

    if let Err(e) = res {
        eprintln!("[ERROR] {e}");
        std::process::exit(1);
    }
}

#[cfg(all(feature = "amd-cdna", feature = "amd-vega-rdna2", feature = "amd-rdna"))]
fn run_audit_amd_cli() -> Result<(), String> {
    println!("=== Dyalith AMD Zero-ROCm Umbrella Audit (HAL + 7 AMDGPU Architectures) ===");
    println!("  Status: static audit + LLVM/UAPI cross-check; MI350X (gfx950) partial smoke run");
    println!();

    volta_tc_nocuda::audit_hal_amdkfd::run_audit_hal_amdkfd_cli()?;
    println!();

    let n_gfx906 = volta_tc_nocuda::dyalith_isa_vega_rdna2::kernels_vega_rdna2::all_gfx906_kernels().len();
    volta_tc_nocuda::dyalith_isa_vega_rdna2::cli::run_audit_isa_gfx906_cli()?;
    println!();

    let n_gfx90a = dyalith_isa_cdna::kernels_cdna::all_cdna_kernels(
        dyalith_isa_cdna::backend::CdnaTarget::Gfx90a,
    )
    .len();
    dyalith_isa_cdna::audit_cdna::run_audit_isa_gfx90a_cli()?;
    println!();

    let n_gfx942 = dyalith_isa_cdna::kernels_cdna::all_cdna_kernels(
        dyalith_isa_cdna::backend::CdnaTarget::Gfx942,
    )
    .len();
    dyalith_isa_cdna::audit_cdna::run_audit_isa_gfx942_cli()?;
    println!();

    let n_gfx950 = dyalith_isa_cdna::kernels_cdna::all_cdna_kernels(
        dyalith_isa_cdna::backend::CdnaTarget::Gfx950,
    )
    .len();
    dyalith_isa_cdna::audit_cdna::run_audit_isa_gfx950_cli()?;
    println!();

    let n_gfx1030 = volta_tc_nocuda::dyalith_isa_vega_rdna2::kernels_vega_rdna2::all_gfx1030_kernels().len();
    volta_tc_nocuda::dyalith_isa_vega_rdna2::cli::run_audit_isa_gfx1030_cli()?;
    println!();

    let n_gfx1100 = dyalith_isa_rdna::kernels_rdna::all_gfx1100_kernels().len();
    dyalith_isa_rdna::audit_rdna::run_audit_isa_gfx1100_cli()?;
    println!();

    let n_gfx1200 = dyalith_isa_rdna::kernels_rdna::all_gfx1200_kernels().len();
    dyalith_isa_rdna::audit_rdna::run_audit_isa_gfx1200_cli()?;
    println!();

    let total_kernels = n_gfx906 + n_gfx90a + n_gfx942 + n_gfx950 + n_gfx1030 + n_gfx1100 + n_gfx1200;
    println!("=== AMD Zero-ROCm Umbrella Audit Summary ===");
    println!(
        "  HAL (dyalith-hal-amdkfd): PASS (0 violations)"
    );
    println!(
        "  ISA totals: gfx906={n_gfx906}, gfx90a={n_gfx90a}, gfx942={n_gfx942}, gfx950={n_gfx950}, gfx1030={n_gfx1030}, gfx1100={n_gfx1100}, gfx1200={n_gfx1200}"
    );
    println!(
        "[PASS] {total_kernels}/{total_kernels} kernels across 7 AMD archs passed static audit with 0 violations!"
    );
    println!("  Status: static audit + LLVM/UAPI cross-check; MI350X (gfx950) partial smoke run");
    Ok(())
}
