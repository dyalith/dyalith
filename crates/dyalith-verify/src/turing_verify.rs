//! Pure-Rust NVIDIA Turing (`sm_75`) static SASS auditor CLI (`--audit-sass-sm75`),
//! self-contained live-silicon verifier (`--verify-turing`), ELF64 `.cubin` exporter
//! (`--export-sm75-cubin`), and Qwen3.5 runner.
//!
//! Covers Tesla T4 16 GB, RTX 2060/2060S/2070/2070S/2080/2080S/2080 Ti (incl. 22 GB mod),
//! Quadro RTX 4000/5000/6000/8000, TITAN RTX, GTX 16x0, and CMP 30HX/40HX/50HX.
//! *(Note: CMP 90HX `0x220D` is Ampere GA102 `sm_86`, NOT Turing `sm_75`.)*
//!
//! Current status: **`statically-audited + nvdisasm-verified (awaiting live silicon)`**.
//! License: MIT-NoClaude-OpenAI-1.0.

use std::time::Instant;

use dyalith_core::dtype::{f16_to_f32, f32_to_f16};
use dyalith_core::ir_contract::IsaBackend;
use dyalith_engine::qwen35_turing::{default_turing_max_seq_for_vram, Sm75Qwen35Engine};
use dyalith_hal_nvrm::volta_dev::{enumerate_cards, VoltaDevice};
use dyalith_isa_sm75::backend::Sm75Backend;
use dyalith_isa_sm75::kernels_sm75::{
    all_sm75_kernels, emit_all_sm75_cubin, emit_hmma_1688_smoke_sm75,
    emit_imma_8816_smoke_sm75, emit_smoke_write_tid_sm75,
};
use dyalith_isa_sm75::sass_sm75::GeneratedKernelSm75;
use dyalith_runtime::arch_dispatch::select_turing_allreduce_mode;

const VERIFICATION_STATUS: &str = "statically-audited + nvdisasm-verified (awaiting live silicon)";

fn upload_kernel(dev: &mut VoltaDevice, stg: usize, k: &GeneratedKernelSm75) -> Result<u64, String> {
    Sm75Backend
        .audit_kernel(k)
        .map_err(|vs| format!("sm_75 static audit failed for {}: {vs:?}", k.name))?;
    let alloc_sz = ((k.code.len() + 4095) & !4095) + 4096;
    let d = dev.alloc_vram(alloc_sz)?;
    let d_va = dev.buf(d).gpu_va;
    let mut padded = vec![0u8; alloc_sz];
    padded[..k.code.len()].copy_from_slice(&k.code);
    upload_bytes(dev, stg, d_va, &padded)?;
    Ok(d_va)
}

fn upload_bytes(dev: &mut VoltaDevice, stg: usize, dst_va: u64, src: &[u8]) -> Result<(), String> {
    let cap = dev.buf(stg).size;
    let stg_va = dev.buf(stg).gpu_va;
    let mut off = 0usize;
    while off < src.len() {
        let len = (src.len() - off).min(cap);
        dev.buf_mut(stg).as_mut_slice()[..len].copy_from_slice(&src[off..off + len]);
        dev.dma_copy(dst_va + off as u64, stg_va, len)?;
        off += len;
    }
    Ok(())
}

fn download_bytes(dev: &mut VoltaDevice, stg: usize, src_va: u64, dst: &mut [u8]) -> Result<(), String> {
    let cap = dev.buf(stg).size;
    let stg_va = dev.buf(stg).gpu_va;
    let mut off = 0usize;
    while off < dst.len() {
        let len = (dst.len() - off).min(cap);
        dev.dma_copy(stg_va, src_va + off as u64, len)?;
        dst[off..off + len].copy_from_slice(&dev.buf(stg).as_slice()[..len]);
        off += len;
    }
    Ok(())
}

/// CLI handler for `--audit-sass-sm75`.
pub fn run_audit_sass_sm75_cli() -> Result<(), String> {
    let backend = Sm75Backend;
    let kernels = all_sm75_kernels();
    println!(
        "=== Dyalith Static Turing TU10x/TU11x (sm_75) SASS Verifier ({} kernels) ===",
        kernels.len()
    );
    println!("  Status: {VERIFICATION_STATUS}");
    let mut total_violations = 0usize;
    for k in &kernels {
        match backend.audit_kernel(k) {
            Ok(rep) => {
                println!(
                    "  [PASS] {:42} | {:5} B ({:3} insns) | regs={:2} (max R{:2}) | smem={:4} B | HMMA={} IMMA={} IDP4A={} LDSM={}",
                    rep.name,
                    rep.code_bytes,
                    rep.insn_count,
                    rep.declared_regs,
                    rep.max_gpr_used,
                    rep.smem_bytes,
                    rep.hmma_count,
                    rep.imma_count,
                    rep.idp4a_count,
                    rep.ldsm_count,
                );
            }
            Err(vs) => {
                total_violations += vs.len();
                eprintln!("  [FAIL] {}: {vs:?}", k.name);
            }
        }
    }
    if total_violations > 0 {
        return Err(format!("sm_75 static audit failed with {total_violations} violations"));
    }
    println!(
        "[PASS] All {} pure-Rust sm_75 kernels passed static audit with 0 violations! [{VERIFICATION_STATUS}]",
        kernels.len()
    );
    Ok(())
}

/// CLI handler for `--export-sm75-cubin <path>`.
pub fn run_export_sm75_cubin_cli(out_path: &str) -> Result<(), String> {
    let bytes = emit_all_sm75_cubin();
    let count = all_sm75_kernels().len();
    std::fs::write(out_path, &bytes).map_err(|e| format!("write {out_path}: {e}"))?;
    println!(
        "Wrote {} bytes ({} Turing sm_75 kernels, EF_CUDA_SM75=0x004B054B, ZERO ptxas) -> {out_path}",
        bytes.len(),
        count
    );
    Ok(())
}

/// Self-contained Turing (`sm_75`) verification suite (`--verify-turing`) for Tesla T4,
/// RTX 2060/2070/2080/2080 Ti (incl. 22 GB mod), Quadro RTX, GTX 16x0, and CMP 30HX/40HX/50HX.
pub fn run_verify_turing(gpu: Option<usize>) -> Result<(), String> {
    println!("=== Dyalith Turing (sm_75) Bare-Metal Verifier (--verify-turing) ===");
    println!("  Backend status: {VERIFICATION_STATUS}");
    println!("  Note: CMP 90HX (0x220D) is Ampere GA102 (sm_86), not Turing sm_75.");

    // Always run static audit first
    let kernels = all_sm75_kernels();
    for k in &kernels {
        Sm75Backend
            .audit_kernel(k)
            .map_err(|vs| format!("sm_75 static audit failed for {}: {vs:?}", k.name))?;
    }

    let cards = enumerate_cards()?;
    let has_turing = match gpu {
        Some(g) => cards
            .iter()
            .find(|c| c.minor as usize == g || c.index == g)
            .map(|c| c.is_turing())
            .unwrap_or(false),
        None => cards.iter().any(|c| c.is_turing()),
    };
    if !has_turing {
        return Err(format!(
            "no live Turing sm_75 GPU detected on this host; backend remains {VERIFICATION_STATUS}"
        ));
    }

    let mut dev = VoltaDevice::open_turing(gpu)?;
    let (u_cls, g_cls, c_cls, d_cls) = dev.rm_classes();
    let ar_mode = select_turing_allreduce_mode(
        std::slice::from_ref(&dev.card),
        dev.card.supports_bar1_p2p_hint(),
        dev.card.pcie_link_width(),
        false,
    );
    println!(
        "  GPU   : /dev/nvidia{} ({}, {} MiB, SMs={}, sm_ver=0x{:x}, sass=0x{:02x})",
        dev.card.minor,
        dev.card.arch_label(),
        dev.card.fb_mib,
        dev.sm_count(),
        dev.sm_version(),
        dev.sass_version(),
    );
    println!(
        "  RM    : usermode=0x{u_cls:04X} gpfifo=0x{g_cls:04X} compute=0x{c_cls:04X} dma=0x{d_cls:04X} | QMDV02_03 | AR={ar_mode:?}"
    );

    let stg = dev.alloc_sysmem(4 * 1024 * 1024)?;

    // 1. DMA roundtrip
    let dma_bytes = 64 * 1024usize;
    let d_dma = dev.alloc_vram(dma_bytes)?;
    let va_dma = dev.buf(d_dma).gpu_va;
    let pattern: Vec<u8> = (0..dma_bytes).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
    let mut got = vec![0u8; dma_bytes];
    upload_bytes(&mut dev, stg, va_dma, &pattern)?;
    download_bytes(&mut dev, stg, va_dma, &mut got)?;
    if pattern != got {
        return Err("Turing DMA 0xC5B5 roundtrip mismatch".into());
    }
    println!("  [PASS] 0xC5B5 DMA 64 KiB roundtrip bit-exact");

    // 2. Smoke write TID kernel (tests QMDV02_03 + 0xC5C0 + c[0x0][0x160] ABI)
    let k_smoke = emit_smoke_write_tid_sm75();
    let p_smoke = upload_kernel(&mut dev, stg, &k_smoke)?;
    let n = 512u32;
    let seed = 0x1357_2468u32;
    let d_out = dev.alloc_vram((n * 4) as usize)?;
    let va_out = dev.buf(d_out).gpu_va;
    let mut params = [0u8; 16];
    params[0..8].copy_from_slice(&va_out.to_le_bytes());
    params[8..12].copy_from_slice(&n.to_le_bytes());
    params[12..16].copy_from_slice(&seed.to_le_bytes());
    let _ = dev.launch_compute(
        p_smoke,
        None,
        k_smoke.regs,
        k_smoke.barriers,
        k_smoke.smem_bytes,
        0,
        (2, 1, 1),
        (k_smoke.block_x, 1, 1),
        &params,
        1,
    )?;
    let mut raw = vec![0u8; (n * 4) as usize];
    download_bytes(&mut dev, stg, va_out, &mut raw)?;
    for i in 0..n {
        let cta = i / 256;
        let tid = i % 256;
        let expected = tid + (cta << 16) + seed;
        let v = u32::from_le_bytes(raw[(i * 4) as usize..(i * 4 + 4) as usize].try_into().unwrap());
        if v != expected {
            return Err(format!("smoke_write_tid mismatch at {i}: got 0x{v:x}, expected 0x{expected:x}"));
        }
    }
    println!("  [PASS] smoke_write_tid_sm75 (512 elems bit-exact)");

    // 3. HMMA.1688.F32 Tensor Core smoke (16x8x8 FP16 -> FP32)
    let k_hmma = emit_hmma_1688_smoke_sm75();
    let p_hmma = upload_kernel(&mut dev, stg, &k_hmma)?;
    let mut a_f16 = [0u16; 16 * 8];
    let mut b_f16 = [0u16; 8 * 8];
    for r in 0..16 {
        for k in 0..8 {
            a_f16[r * 8 + k] = f32_to_f16(((r + k) as f32) * 0.125 - 1.0);
        }
    }
    for n_col in 0..8 {
        for k in 0..8 {
            b_f16[n_col * 8 + k] = f32_to_f16(((n_col * 3 + k) as f32) * 0.125 - 1.5);
        }
    }
    let d_a = dev.alloc_vram(4096)?;
    let d_b = dev.alloc_vram(4096)?;
    let d_d = dev.alloc_vram(4096)?;
    let va_a = dev.buf(d_a).gpu_va;
    let va_b = dev.buf(d_b).gpu_va;
    let va_d = dev.buf(d_d).gpu_va;
    let a_bytes: Vec<u8> = a_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(&mut dev, stg, va_a, &a_bytes)?;
    upload_bytes(&mut dev, stg, va_b, &b_bytes)?;
    let mut p_mma = [0u8; 24];
    p_mma[0..8].copy_from_slice(&va_a.to_le_bytes());
    p_mma[8..16].copy_from_slice(&va_b.to_le_bytes());
    p_mma[16..24].copy_from_slice(&va_d.to_le_bytes());
    let _ = dev.launch_compute(p_hmma, None, k_hmma.regs, k_hmma.barriers, k_hmma.smem_bytes, 0, (1, 1, 1), (32, 1, 1), &p_mma, 1)?;
    let mut d_raw = vec![0u8; 16 * 8 * 4];
    download_bytes(&mut dev, stg, va_d, &mut d_raw)?;
    let mut max_abs = 0.0f32;
    for r in 0..16 {
        for c in 0..8 {
            let mut ref_v = 0.0f32;
            for k in 0..8 {
                ref_v += f16_to_f32(a_f16[r * 8 + k]) * f16_to_f32(b_f16[c * 8 + k]);
            }
            let off = (r * 8 + c) * 4;
            let gv = f32::from_le_bytes(d_raw[off..off + 4].try_into().unwrap());
            max_abs = max_abs.max((gv - ref_v).abs());
        }
    }
    if max_abs > 1e-3 {
        return Err(format!("HMMA.1688 smoke failed: max_abs={max_abs}"));
    }
    println!("  [PASS] hmma_1688_smoke_sm75 (max_abs={max_abs:.3e})");

    // 4. IMMA.8816.S8.S8 Tensor Core smoke (8x8x16 S8 -> S32)
    let k_imma = emit_imma_8816_smoke_sm75();
    let p_imma = upload_kernel(&mut dev, stg, &k_imma)?;
    let a_s8: Vec<i8> = (0..8 * 16).map(|i| ((i * 7 + 3) % 15) as i8 - 7).collect();
    let b_s8: Vec<i8> = (0..8 * 16).map(|i| ((i * 11 + 5) % 13) as i8 - 6).collect();
    let a_u8: Vec<u8> = a_s8.iter().map(|&x| x as u8).collect();
    let b_u8: Vec<u8> = b_s8.iter().map(|&x| x as u8).collect();
    upload_bytes(&mut dev, stg, va_a, &a_u8)?;
    upload_bytes(&mut dev, stg, va_b, &b_u8)?;
    let _ = dev.launch_compute(p_imma, None, k_imma.regs, k_imma.barriers, k_imma.smem_bytes, 0, (1, 1, 1), (32, 1, 1), &p_mma, 1)?;
    let mut i_raw = vec![0u8; 8 * 8 * 4];
    download_bytes(&mut dev, stg, va_d, &mut i_raw)?;
    for r in 0..8 {
        for c in 0..8 {
            let mut ref_i = 0i32;
            for k in 0..16 {
                ref_i += (a_s8[r * 16 + k] as i32) * (b_s8[c * 16 + k] as i32);
            }
            let off = (r * 8 + c) * 4;
            let got_i = i32::from_le_bytes(i_raw[off..off + 4].try_into().unwrap());
            if got_i != ref_i {
                return Err(format!("IMMA.8816 mismatch at ({r},{c}): got {got_i}, expected {ref_i}"));
            }
        }
    }
    println!("  [PASS] imma_8816_smoke_sm75 (8x8x16 S8 bit-exact)");
    println!(
        "\n[PASS] Live Turing sm_75 smoke & Tensor Core verification PASSED on /dev/nvidia{}!",
        dev.card.minor
    );
    Ok(())
}

/// CLI runner for Qwen3.5 GGUF inference on Turing (`sm_75`).
pub fn run_turing_qwen35_cli(
    gpu: Option<usize>,
    model_path: &str,
    prompt: &str,
    max_new: usize,
    bench_tg: usize,
    req_max_seq: usize,
) -> Result<(), String> {
    let mut dev = VoltaDevice::open_turing(gpu)?;
    let default_seq = default_turing_max_seq_for_vram(dev.card.fb_mib);
    let max_seq = if req_max_seq > 0 && req_max_seq <= 65_536 {
        req_max_seq.min(default_seq.saturating_mul(2).max(4096))
    } else {
        default_seq
    };
    println!("=== Dyalith Turing (sm_75) Qwen3.5 Bare-Metal GGUF Runner [{VERIFICATION_STATUS}] ===");
    let mut eng = Sm75Qwen35Engine::load_gguf(&mut dev, model_path, max_seq)?;
    let chat_prompt = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let toks = eng.tokenizer.encode(&chat_prompt);
    eng.reset_state(&mut dev)?;
    let mut pos = 0u32;
    let mut next_tok = 0u32;
    for (i, &t) in toks.iter().enumerate() {
        let (nt, _) = eng.step_token(&mut dev, t, pos, i + 1 == toks.len(), true)?;
        next_tok = nt;
        pos += 1;
    }
    let n_gen = max_new.clamp(16, 256);
    let t0 = Instant::now();
    let mut gen = Vec::with_capacity(n_gen);
    for _ in 0..n_gen {
        gen.push(next_tok);
        if next_tok == eng.tokenizer.eos_id {
            break;
        }
        let (nt, _) = eng.step_token(&mut dev, next_tok, pos, true, true)?;
        next_tok = nt;
        pos += 1;
    }
    let dt = t0.elapsed().as_secs_f64();
    println!("Output:\n{}", eng.tokenizer.decode(&gen));
    println!(
        "[GEN] {} toks in {:.2}s => {:.2} tok/s (bench_tg={bench_tg})",
        gen.len(),
        dt,
        gen.len() as f64 / dt
    );
    Ok(())
}
