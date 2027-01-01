//! Silicon verification & benchmark suite for Phase 2 (`DeepSeek-V4.1-Flash` `MXFP4` & `FP8` kernels).
//! Runs 100% bare-metal via `VoltaDevice` (ZERO CUDA libraries, ZERO `ptxas`).

#![allow(dead_code)]

mod core_suites;
mod export_and_pr07;
mod pr02_06;
mod pr24_26;
mod pr27_31;
mod pr32_35;
mod pr36_39;

pub use core_suites::{run_ds4_suite, run_mla_ops_suite};
pub use export_and_pr07::{
    run_ds4_bench_export, run_p2p_probe, run_pr7_iq2_verify, run_pr7_live_bench,
    run_pr7_numa_bench,
};
pub use pr02_06::{run_pr2_verify, run_pr4_verify, run_pr6_prof};
pub use pr24_26::{run_pr24_cpu_bench, run_pr24_verify, run_pr25_diag, run_pr25_verify, run_pr26_xray};
pub use pr27_31::{run_pr27_verify, run_pr28_verify, run_pr29_verify, run_pr30_verify, run_pr31_verify};
pub use pr32_35::{run_pr32_verify, run_pr33_verify, run_pr34_verify, run_pr35_verify};
pub use pr36_39::{run_pr36_verify, run_pr37_verify, run_pr38_verify, run_pr39_verify};

use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_formats::safetensors::{bf16_to_f32, f16_to_f32, f32_to_f16};
use dyalith_hal_nvrm::volta_dev::VoltaDevice;

fn push_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn push_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn push_f32(v: &mut Vec<u8>, x: f32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn f16_slice_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
}
fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}
fn u32_slice_as_bytes(s: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn bytes_to_u16_vec(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

struct BenchCtx {
    dev: VoltaDevice,
    stage_id: usize,
    stage_cap: usize,
    code_id: usize,
}

impl BenchCtx {
    fn open(gpu: Option<usize>) -> Result<Self, String> {
        let mut dev = VoltaDevice::open(gpu)?;
        let stage_cap = 32 * 1024 * 1024; // 32 MiB reusable DMA staging buffer
        let stage_id = dev.alloc_sysmem(stage_cap)?;
        let code_id = dev.alloc_vram(128 * 1024)?; // 128 KiB reusable shader code buffer
        Ok(Self { dev, stage_id, stage_cap, code_id })
    }

    fn upload(&mut self, dst_id: usize, data: &[u8]) -> Result<(), String> {
        let dst_va = self.dev.buf(dst_id).gpu_va;
        let src_va = self.dev.buf(self.stage_id).gpu_va;
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(self.stage_cap);
            self.dev.buf_mut(self.stage_id).as_mut_slice()[..chunk]
                .copy_from_slice(&data[off..off + chunk]);
            self.dev.dma_copy(dst_va + off as u64, src_va, chunk)?;
            off += chunk;
        }
        Ok(())
    }

    fn download(&mut self, src_id: usize, out: &mut [u8]) -> Result<(), String> {
        let src_va = self.dev.buf(src_id).gpu_va;
        let dst_va = self.dev.buf(self.stage_id).gpu_va;
        let mut off = 0usize;
        while off < out.len() {
            let chunk = (out.len() - off).min(self.stage_cap);
            self.dev.dma_copy(dst_va, src_va + off as u64, chunk)?;
            out[off..off + chunk]
                .copy_from_slice(&self.dev.buf(self.stage_id).as_slice()[..chunk]);
            off += chunk;
        }
        Ok(())
    }

    fn launch_k(
        &mut self,
        k: &GeneratedKernel,
        gx: u32,
        gy: u16,
        gz: u16,
        params: &[u8],
        iters: usize,
    ) -> Result<f64, String> {
        self.upload(self.code_id, &k.code)?;
        let code_va = self.dev.buf(self.code_id).gpu_va;
        let ns = self.dev.launch_compute(
            code_va,
            None,
            k.regs,
            k.barriers,
            k.smem_bytes,
            0,
            (gx, gy, gz),
            (k.block_x, 1, 1),
            params,
            iters,
        )?;
        Ok((ns as f64) / (iters as f64) / 1e3)
    }
}

fn make_lcg_f16(n: usize, seed: u64, scale: f32) -> (Vec<u16>, Vec<f32>) {
    let mut s = seed;
    let mut h = Vec::with_capacity(n);
    let mut f = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let q = (((s >> 40) as i32) & 15) - 7;
        let val = (q as f32) * scale;
        let hf = f32_to_f16(val);
        h.push(hf);
        f.push(f16_to_f32(hf));
    }
    (h, f)
}

fn make_mxfp4_data(n: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let mut s = seed;
    let mut w = vec![0u8; n * (k / 2)];
    for (i, b) in w.iter_mut().enumerate() {
        if i < 64 {
            // Explicitly cover ALL 16 E2M1 nibbles (including ±0.5 subnormal, ±0.0, ±6.0!)
            let lo = (i & 15) as u8;
            let hi = ((i + 1) & 15) as u8;
            *b = lo | (hi << 4);
        } else {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 56) as u8;
        }
    }
    let mut sc = vec![0u8; n * (k / 32)];
    for (i, b) in sc.iter_mut().enumerate() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(3);
        // Include e=123..131 (normal power-of-2 scales) + explicit e=0 test in first row if safe
        *b = 123 + (((s >> 56) as u8) % 9);
        if i == 0 {
            *b = 127; // 1.0
        } else if i == 1 {
            *b = 126; // 0.5
        }
    }
    (w, sc)
}

fn make_fp8_data(n: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let mut s = seed;
    let mut w = vec![0u8; n * k];
    for (i, b) in w.iter_mut().enumerate() {
        if i < 256 {
            // Explicitly sweep EVERY non-NaN FP8 E4M3FN byte including subnormals 0x01..0x07 & 0x81..0x87!
            let raw = (i & 0xFF) as u8;
            *b = if (raw & 0x7F) == 0x7F { 0x7E } else { raw };
        } else {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(5);
            // Keep values well-distributed in realistic [-16, +16] range (exp 0..10)
            let sign = ((s >> 63) as u8) << 7;
            let exp = (((s >> 56) as u8) % 10) << 3;
            let man = ((s >> 52) as u8) & 7;
            *b = sign | exp | man;
        }
    }
    let mut sc = vec![0u8; (n / 32) * (k / 32)];
    for b in sc.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(7);
        *b = 122 + (((s >> 56) as u8) % 9);
    }
    (w, sc)
}


fn i32_slice_as_bytes(s: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
}

fn make_lcg_bf16(n: usize, seed: u64, scale: f32) -> (Vec<u16>, Vec<f32>) {
    let mut s = seed;
    let mut b = Vec::with_capacity(n);
    let mut f = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let q = (((s >> 40) as i32) & 31) - 15;
        let val = (q as f32) * scale;
        let bf = (val.to_bits() >> 16) as u16;
        b.push(bf);
        f.push(bf16_to_f32(bf));
    }
    (b, f)
}

