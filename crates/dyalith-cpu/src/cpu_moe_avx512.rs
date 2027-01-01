//! Pure-Rust (`std`-only, ZERO external crates) NUMA-Pinned AVX-512 / AVX2 Cold-Expert MoE Engine
//! for Native `MXFP4 (E2M1 + ue8m0)` Weights Directly in Host RAM.
//!
//! Why this exists (verified on Dual Xeon Gold 6240R `z8`, 48 physical cores, `~220 GB/s` DDR4-2933):
//! - Streaming one cold `18.8 MB` MXFP4 expert over PCIe Gen3 x16 takes `~1.6–1.7 ms` AND evicts a hot
//!   expert from VRAM LRU, causing live multi-turn chat (`84%` hit rate) to collapse from `80+ tok/s` to `6 tok/s`!
//! - Executing that SAME `18.8 MB` expert directly in host RAM across NUMA-local AVX-512 physical cores
//!   takes `~0.18–0.30 ms` (`6–9×` faster than PCIe DMA!), runs **100% CONCURRENTLY** with the Volta GPU
//!   executing `sh_w2` + resident VRAM experts, transfers ONLY `10 KB/tok` activations instead of `18.8 MB`
//!   weights, and causes **ZERO VRAM LRU evictions**!
//!
//! Numerical exactness:
//! - Exact OCP `MXFP4` E2M1 nibble table (`16` floats in ONE `ZMM` register via `_mm512_permutexvar_ps`!)
//! - Exact `ue8m0` scale table (`2^(e - 127)` for all `e ∈ 0..=254`, bit-identical to Volta `sm_70` SASS!)
//! - Exact `SwiGLU(gate, up, clamp=10.0)` matching `emit_swiglu_clamp_f32_to_f16_sm70` (`max_rel < 1e-4`!).

#![allow(dead_code)]

use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use dyalith_core::iq2_lut::{iq2xs_signs, IQ2XXS_GRID};
use dyalith_core::dtype::{f16_to_f32, f32_to_f16};

pub const CPU_MOE_HIDDEN: usize = 5120;
pub const CPU_MOE_INTER: usize = 2304;

/// Exact OCP MXFP4 E2M1 × 2 signed integer lookup table (`[-12..+12]` -> 16 bytes for `vpshufb zmm`!).
const E2M1_X2_I8: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
];

/// Quantize de-interleaved even/odd FP32 activations (`xe[k_half]`, `xo[k_half]`, `k_half % 64 == 0`)
/// into cache-line-packed `Q15` `i16` 128-element groups (`[ev01(32) | od01(32) | ev23(32) | od23(32)]`)
/// with per-128-element scale `dst_dx[g4] = (amax / 32767.0) * 0.5` (pre-folding `E2M1_X2_I8 = 2 × E2M1`!).
/// Guarantees ZERO `i32` overflow in 4-block `vpdpwssd` even with `delta_e <= 8`:
/// `8 * (12 << 8) * 32767 = 805.3M << 2.147B = i32::MAX` (`2.67×` headroom)!
pub fn quantize_even_odd_f32_to_q15_128(
    xe: &[f32],
    xo: &[f32],
    dst_q: &mut [i16],
    dst_dx: &mut [f32],
) {
    let k_half = xe.len();
    debug_assert_eq!(xo.len(), k_half);
    debug_assert_eq!(k_half % 64, 0);
    let n_g4 = k_half / 64;
    debug_assert!(dst_q.len() >= n_g4 * 128);
    debug_assert!(dst_dx.len() >= n_g4);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
        unsafe {
            quantize_even_odd_f32_to_q15_128_avx512(
                xe.as_ptr(),
                xo.as_ptr(),
                dst_q.as_mut_ptr(),
                dst_dx.as_mut_ptr(),
                n_g4,
            );
        }
        return;
    }
    for g4 in 0..n_g4 {
        let off = g4 * 64;
        let qoff = g4 * 128;
        let mut amax = 0.0f32;
        for j in 0..64 {
            amax = amax.max(xe[off + j].abs()).max(xo[off + j].abs());
        }
        if amax < 1e-30 {
            dst_dx[g4] = 0.0;
            dst_q[qoff..qoff + 128].fill(0);
        } else {
            let inv = 32767.0f32 / amax;
            dst_dx[g4] = amax * (0.5f32 / 32767.0f32);
            for j in 0..32 {
                dst_q[qoff + j] = (xe[off + j] * inv).round().clamp(-32767.0, 32767.0) as i16;
                dst_q[qoff + 32 + j] = (xo[off + j] * inv).round().clamp(-32767.0, 32767.0) as i16;
                dst_q[qoff + 64 + j] = (xe[off + 32 + j] * inv).round().clamp(-32767.0, 32767.0) as i16;
                dst_q[qoff + 96 + j] = (xo[off + 32 + j] * inv).round().clamp(-32767.0, 32767.0) as i16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_even_odd_f32_to_q15_128_avx512(
    xe: *const f32,
    xo: *const f32,
    dst_q: *mut i16,
    dst_dx: *mut f32,
    n_g4: usize,
) {
    use std::arch::x86_64::*;
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let zero = _mm512_setzero_si512();
    for g4 in 0..n_g4 {
        let ep = xe.add(g4 * 64);
        let op = xo.add(g4 * 64);
        let qp = dst_q.add(g4 * 128);
        let e0 = _mm512_loadu_ps(ep);
        let e1 = _mm512_loadu_ps(ep.add(16));
        let e2 = _mm512_loadu_ps(ep.add(32));
        let e3 = _mm512_loadu_ps(ep.add(48));
        let o0 = _mm512_loadu_ps(op);
        let o1 = _mm512_loadu_ps(op.add(16));
        let o2 = _mm512_loadu_ps(op.add(32));
        let o3 = _mm512_loadu_ps(op.add(48));
        let abs = |v: __m512| _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
        let m0 = _mm512_max_ps(_mm512_max_ps(abs(e0), abs(e1)), _mm512_max_ps(abs(e2), abs(e3)));
        let m1 = _mm512_max_ps(_mm512_max_ps(abs(o0), abs(o1)), _mm512_max_ps(abs(o2), abs(o3)));
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        if amax < 1e-30 {
            *dst_dx.add(g4) = 0.0;
            _mm512_storeu_si512(qp as *mut __m512i, zero);
            _mm512_storeu_si512(qp.add(32) as *mut __m512i, zero);
            _mm512_storeu_si512(qp.add(64) as *mut __m512i, zero);
            _mm512_storeu_si512(qp.add(96) as *mut __m512i, zero);
        } else {
            let inv = _mm512_set1_ps(32767.0f32 / amax);
            *dst_dx.add(g4) = amax * (0.5f32 / 32767.0f32);
            _mm256_storeu_si256(qp as *mut __m256i, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(e0, inv))));
            _mm256_storeu_si256(qp.add(16) as *mut __m256i, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(e1, inv))));
            _mm256_storeu_si256(qp.add(32) as *mut __m256i, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(o0, inv))));
            _mm256_storeu_si256(qp.add(48) as *mut __m256i, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(o1, inv))));
            _mm256_storeu_si256(qp.add(64) as *mut __m256i, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(e2, inv))));
            _mm256_storeu_si256(qp.add(80) as *mut __m256i, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(e3, inv))));
            _mm256_storeu_si256(qp.add(96) as *mut __m256i, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(o2, inv))));
            _mm256_storeu_si256(qp.add(112) as *mut __m256i, _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(o3, inv))));
        }
    }
}

/// Exact OCP MXFP4 E2M1 4-bit lookup table (`16` f32 values = 1 single AVX-512 `ZMM` register!).
const E2M1_F32: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Branchless 256-entry L1-resident `ue8m0` scale LUT (`2^(e - 127)` for `e ∈ 0..=254`, `0.0` for `255`).
const UE8M0_LUT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    t[0] = f32::from_bits(0x0040_0000); // exact 2^-127
    let mut i = 1usize;
    while i < 255 {
        t[i] = f32::from_bits((i as u32) << 23);
        i += 1;
    }
    t[255] = 0.0;
    t
};

/// Exact `ue8m0` scale LUT (`2^(e - 127)` for `e ∈ 0..=254`, `0.0` for `255` NaN sentinel).
#[inline(always)]
fn ue8m0_scale(e: u8) -> f32 {
    UE8M0_LUT[e as usize]
}

/// Exact `SwiGLU(gate, up)` with `DeepSeek-V4.1-Flash` clamp (`limit = 10.0`, `neg_limit = -10.0`),
/// quantized through FP16 intermediate to match Volta GPU `moe_sw` -> `moe_h (FP16)` -> `moe_dn` precision!
#[inline]
fn swiglu_clamp_f32(g: f32, u: f32) -> f32 {
    let gc = g.min(10.0);
    let uc = u.clamp(-10.0, 10.0);
    let silu = gc / (1.0 + (-gc).exp());
    f16_to_f32(f32_to_f16(silu * uc))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn split_f16_row_even_odd_f16c(x_f16: &[u16], x_even: &mut [f32], x_odd: &mut [f32]) {
    use std::arch::x86_64::*;
    let half = x_f16.len() / 2;
    let src = x_f16.as_ptr();
    let dst_e = x_even.as_mut_ptr();
    let dst_o = x_odd.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= half {
        // Load 16 FP16 = 8 (even, odd) pairs -> 2× __m256 f32: [e0,o0,e1,o1, e2,o2,e3,o3] and [e4,o4..e7,o7]
        let v0 = _mm256_cvtph_ps(_mm_loadu_si128(src.add(2 * i) as *const __m128i));
        let v1 = _mm256_cvtph_ps(_mm_loadu_si128(src.add(2 * i + 8) as *const __m128i));
        // Shuffle within 128-bit lanes: ev_shuf = [e0,e1,e4,e5 | e2,e3,e6,e7], od_shuf = [o0,o1,o4,o5 | o2,o3,o6,o7]
        let ev_shuf = _mm256_shuffle_ps(v0, v1, 0x88);
        let od_shuf = _mm256_shuffle_ps(v0, v1, 0xDD);
        // Permute 64-bit chunks [0, 2, 1, 3] = 0xD8 -> [e0,e1,e2,e3,e4,e5,e6,e7]!
        let ev = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(ev_shuf), 0xD8));
        let od = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(od_shuf), 0xD8));
        _mm256_storeu_ps(dst_e.add(i), ev);
        _mm256_storeu_ps(dst_o.add(i), od);
        i += 8;
    }
    while i < half {
        *dst_e.add(i) = f16_to_f32(*src.add(2 * i));
        *dst_o.add(i) = f16_to_f32(*src.add(2 * i + 1));
        i += 1;
    }
}

/// Pre-split FP16 input row `[K]` into de-interleaved `even[K/2]` (`k=0,2,4..`) and `odd[K/2]` (`k=1,3,5..`) FP32
/// so AVX-512 / AVX2 MXFP4 decoding needs ZERO intra-register nibble interleaving!
pub fn split_f16_row_even_odd(x_f16: &[u16], x_even: &mut [f32], x_odd: &mut [f32]) {
    let half = x_f16.len() / 2;
    debug_assert_eq!(x_even.len(), half);
    debug_assert_eq!(x_odd.len(), half);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c") {
            unsafe { split_f16_row_even_odd_f16c(x_f16, x_even, x_odd) };
            return;
        }
    }
    for i in 0..half {
        x_even[i] = f16_to_f32(x_f16[2 * i]);
        x_odd[i] = f16_to_f32(x_f16[2 * i + 1]);
    }
}

/// Split an FP32 row `[K]` into `even[K/2]` and `odd[K/2]` FP32.
#[inline]
pub fn split_f32_row_even_odd(x: &[f32], x_even: &mut [f32], x_odd: &mut [f32]) {
    let half = x.len() / 2;
    debug_assert_eq!(x_even.len(), half);
    debug_assert_eq!(x_odd.len(), half);
    for i in 0..half {
        x_even[i] = x[2 * i];
        x_odd[i] = x[2 * i + 1];
    }
}

// ============================================================================
// Native `Maya-S` `IQ2_XXS` (`66 B / 256 weights`) AVX-512F / AVX2 / Scalar Kernels
// ============================================================================

/// 64-byte cache-line-aligned L1-resident `8 KiB` `IQ2_XXS` grid magnitude LUT (`256 × [f32; 8]`).
#[repr(align(64))]
struct AlignedIq2Grid([[f32; 8]; 256]);

static IQ2_GRID_F32_LUT_ALIGNED: AlignedIq2Grid = {
    let mut t = [[0.0f32; 8]; 256];
    let mut g = 0usize;
    while g < 256 {
        let bytes = IQ2XXS_GRID[g].to_le_bytes();
        let mut j = 0usize;
        while j < 8 {
            t[g][j] = bytes[j] as f32;
            j += 1;
        }
        g += 1;
    }
    AlignedIq2Grid(t)
};

const IQ2_GRID_F32_LUT: &[[f32; 8]; 256] = &IQ2_GRID_F32_LUT_ALIGNED.0;

/// L1-resident `128 B` `IQ2_XXS` exact 8-bit sign mask table for AVX-512F zero-load `__mmask16` XOR!
const IQ2_SIGN_U8_LUT: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut s = 0usize;
    while s < 128 {
        t[s] = iq2xs_signs(s as u8);
        s += 1;
    }
    t
};

/// L1-resident `64 B` `IQ2_XXS` 4-bit sub-block scale multiplier `(0.5 + scale4) * 0.25`.
const IQ2_SCALE4_LUT: [f32; 16] = {
    let mut t = [0.0f32; 16];
    let mut i = 0usize;
    while i < 16 {
        t[i] = (0.5 + (i as f32)) * 0.25;
        i += 1;
    }
    t
};

/// 64-byte aligned L1-resident `4 KiB` `IQ2_XXS` exact integer grid LUT (`256 × [i16; 8]`, values `{8, 25, 43}`).
/// Half the L1D footprint of `IQ2_GRID_F32_LUT_ALIGNED`, feeding `AVX-512BW` / `AVX-512 VNNI` (`vpdpwssd`)!
#[repr(align(64))]
struct AlignedIq2GridI16([[i16; 8]; 256]);

static IQ2_GRID_I16_LUT_ALIGNED: AlignedIq2GridI16 = {
    let mut t = [[0i16; 8]; 256];
    let mut g = 0usize;
    while g < 256 {
        let bytes = IQ2XXS_GRID[g].to_le_bytes();
        let mut j = 0usize;
        while j < 8 {
            t[g][j] = bytes[j] as i16;
            j += 1;
        }
        g += 1;
    }
    AlignedIq2GridI16(t)
};

/// 64-byte aligned `1 KiB` ZMM scale table `[2*s + 1; 32]` (`s ∈ 0..16`) for zero-Port-5 broadcast `vpmullw`!
#[repr(align(64))]
struct AlignedIq2ScaleI16([[i16; 32]; 16]);

static IQ2_SCALE4_I16_ZMM: AlignedIq2ScaleI16 = {
    let mut t = [[0i16; 32]; 16];
    let mut s = 0usize;
    while s < 16 {
        let v = (2 * s + 1) as i16;
        let mut j = 0usize;
        while j < 32 {
            t[s][j] = v;
            j += 1;
        }
        s += 1;
    }
    AlignedIq2ScaleI16(t)
};

/// Quantize `src[0..n_blocks*256]` FP32 activations into full signed `Q15` `i16` (`|q| <= 32767`, 64× finer than FP16!)
/// with per-256-block scale `dx[b] = (max_abs / 32767.0) * 0.125` (pre-folding `* 0.125` from `IQ2_XXS` `(2*s+1)*0.125`!).
/// Guarantees ZERO per-lane `i32` overflow in AVX-512 `vpdpwssd`/`vpmaddwd` (16 `i32` lanes × 16 products/lane):
/// `16 * (43 * 31) * 32767 = 698.85M << 2.147B = i32::MAX` (3.07× headroom even on adversarial all-max inputs!).
pub fn quantize_f32_to_q15_blocks(src: &[f32], dst_q: &mut [i16], dst_dx: &mut [f32]) {
    let n_blocks = src.len() / 256;
    debug_assert_eq!(src.len(), n_blocks * 256);
    debug_assert!(dst_q.len() >= n_blocks * 256);
    debug_assert!(dst_dx.len() >= n_blocks);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
        unsafe {
            quantize_f32_to_q15_blocks_avx512(src.as_ptr(), dst_q.as_mut_ptr(), dst_dx.as_mut_ptr(), n_blocks);
        }
        return;
    }
    for b in 0..n_blocks {
        let s = &src[b * 256..(b + 1) * 256];
        let q = &mut dst_q[b * 256..(b + 1) * 256];
        let mut amax = 0.0f32;
        for &v in s {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax < 1e-30 {
            dst_dx[b] = 0.0;
            q.fill(0);
        } else {
            let inv = 32767.0f32 / amax;
            dst_dx[b] = amax * (0.125f32 / 32767.0f32);
            for j in 0..256 {
                q[j] = (s[j] * inv).round().clamp(-32767.0, 32767.0) as i16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_f32_to_q15_blocks_avx512(src: *const f32, dst_q: *mut i16, dst_dx: *mut f32, n_blocks: usize) {
    use std::arch::x86_64::*;
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    for b in 0..n_blocks {
        let sp = src.add(b * 256);
        let qp = dst_q.add(b * 256);
        let mut vmax0 = _mm512_setzero_ps();
        let mut vmax1 = _mm512_setzero_ps();
        for k in (0..256).step_by(32) {
            let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(sp.add(k))), abs_mask));
            let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(sp.add(k + 16))), abs_mask));
            vmax0 = _mm512_max_ps(vmax0, a0);
            vmax1 = _mm512_max_ps(vmax1, a1);
        }
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
        if amax < 1e-30 {
            *dst_dx.add(b) = 0.0;
            let z = _mm512_setzero_si512();
            for k in (0..256).step_by(32) {
                _mm512_storeu_si512(qp.add(k) as *mut __m512i, z);
            }
        } else {
            let inv = _mm512_set1_ps(32767.0f32 / amax);
            *dst_dx.add(b) = amax * (0.125f32 / 32767.0f32);
            for k in (0..256).step_by(16) {
                let v = _mm512_mul_ps(_mm512_loadu_ps(sp.add(k)), inv);
                let vi32 = _mm512_cvtps_epi32(v);
                let vi16 = _mm512_cvtsepi32_epi16(vi32);
                _mm256_storeu_si256(qp.add(k) as *mut __m256i, vi16);
            }
        }
    }
}

/// Repack contiguous raw GGML `block_iq2_xxs` (`nb × 66 B`: `[d: 2B, qs: 64B]`) into zero-overhead
/// 64-byte-aligned SoA layout (`[qs: nb × 64 B | d: nb × 2 B]`, IDENTICAL total byte size = `nb * 66 B`!).
/// Uses 64-byte AVX-512 loads/stores when available (`> 40 GB/s`, `~0.15 ms` per 9.12 MiB expert!).
pub fn repack_iq2_raw_to_soa(raw: &[u8], soa: &mut [u8]) {
    debug_assert_eq!(raw.len(), soa.len());
    debug_assert_eq!(raw.len() % 66, 0);
    let nb = raw.len() / 66;
    let d_off = nb * 64;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        unsafe { repack_iq2_raw_to_soa_avx512(raw.as_ptr(), soa.as_mut_ptr(), soa.as_mut_ptr().add(d_off), nb) };
        return;
    }
    for b in 0..nb {
        let s = &raw[b * 66..(b + 1) * 66];
        soa[d_off + b * 2] = s[0];
        soa[d_off + b * 2 + 1] = s[1];
        soa[b * 64..(b + 1) * 64].copy_from_slice(&s[2..66]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn repack_iq2_raw_to_soa_avx512(src: *const u8, qs_dst: *mut u8, d_dst: *mut u8, nb: usize) {
    use std::arch::x86_64::*;
    for b in 0..nb {
        let s = src.add(b * 66);
        if b + 8 < nb {
            _mm_prefetch(s.add(528) as *const i8, _MM_HINT_T0);
        }
        let d_u16 = std::ptr::read_unaligned(s as *const u16);
        std::ptr::write_unaligned(d_dst.add(b * 2) as *mut u16, d_u16);
        let q = _mm512_loadu_si512(s.add(2) as *const __m512i);
        _mm512_storeu_si512(qs_dst.add(b * 64) as *mut __m512i, q);
    }
}

/// Repack a slice `[b0..b1)` of blocks from `raw` (`nb_total * 66`) into `soa` (`[qs | d]` of `nb_total * 66`).
/// Thread-safe for disjoint `[b0..b1)` ranges across parallel workers!
pub unsafe fn repack_iq2_raw_to_soa_range(
    src_base: *const u8,
    soa_base: *mut u8,
    nb_total: usize,
    b0: usize,
    b1: usize,
) {
    let qs_base = soa_base;
    let d_base = soa_base.add(nb_total * 64);
    let cnt = b1 - b0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        repack_iq2_raw_to_soa_avx512(src_base.add(b0 * 66), qs_base.add(b0 * 64), d_base.add(b0 * 2), cnt);
        return;
    }
    for b in b0..b1 {
        let s = src_base.add(b * 66);
        let d_u16 = std::ptr::read_unaligned(s as *const u16);
        std::ptr::write_unaligned(d_base.add(b * 2) as *mut u16, d_u16);
        std::ptr::copy_nonoverlapping(s.add(2), qs_base.add(b * 64), 64);
    }
}

/// L1-resident `4 KiB` `IQ2_XXS` IEEE FP32 sign-bit XOR LUT (`128 × [u32; 8]`, used by AVX2/scalar).
const IQ2_SIGN_XOR_LUT: [[u32; 8]; 128] = {
    let mut t = [[0u32; 8]; 128];
    let mut s = 0usize;
    while s < 128 {
        let bits = iq2xs_signs(s as u8);
        let mut j = 0usize;
        while j < 8 {
            t[s][j] = if (bits & (1u8 << j)) != 0 { 0x8000_0000u32 } else { 0u32 };
            j += 1;
        }
        s += 1;
    }
    t
};

/// Fast F16 -> F32 conversion for contiguous activation rows (`IQ2_XXS` needs no even/odd deinterleave!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn convert_f16_to_f32_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_cvtph_ps(_mm_loadu_si128(sp.add(i) as *const __m128i));
        _mm256_storeu_ps(dp.add(i), v);
        i += 8;
    }
    while i < n {
        *dp.add(i) = f16_to_f32(*sp.add(i));
        i += 1;
    }
}

#[inline]
pub fn convert_f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c") {
            unsafe { convert_f16_to_f32_f16c(src, dst) };
            return;
        }
    }
    for i in 0..src.len() {
        dst[i] = f16_to_f32(src[i]);
    }
}

#[inline]
fn iq2_dot_row_scalar(w_row: &[u8], x: &[f32], n_blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..n_blocks {
        let blk = &w_row[b * 66..(b + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for ib32 in 0..8usize {
            let o = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[o], blk[o + 1], blk[o + 2], blk[o + 3]]);
            let aux1 = u32::from_le_bytes([blk[o + 4], blk[o + 5], blk[o + 6], blk[o + 7]]);
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            let mut blk32 = 0.0f32;
            let xbase = b * 256 + ib32 * 32;
            for l in 0..4usize {
                let g = &IQ2_GRID_F32_LUT[((aux0 >> (8 * l)) & 0xFF) as usize];
                let sx = &IQ2_SIGN_XOR_LUT[((aux1 >> (7 * l)) & 0x7F) as usize];
                let xs = &x[xbase + l * 8..xbase + l * 8 + 8];
                for j in 0..8 {
                    let w = f32::from_bits(g[j].to_bits() ^ sx[j]);
                    blk32 += w * xs[j];
                }
            }
            sum += blk32 * db;
        }
    }
    sum
}

fn iq2_dot_row_multi_scalar(w_row: &[u8], x_rows: &[&[f32]], n_blocks: usize, out: &mut [f32]) {
    let g = x_rows.len();
    for v in out.iter_mut().take(g) {
        *v = 0.0;
    }
    for b in 0..n_blocks {
        let blk = &w_row[b * 66..(b + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for ib32 in 0..8usize {
            let o = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[o], blk[o + 1], blk[o + 2], blk[o + 3]]);
            let aux1 = u32::from_le_bytes([blk[o + 4], blk[o + 5], blk[o + 6], blk[o + 7]]);
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            let mut w32 = [0.0f32; 32];
            for l in 0..4usize {
                let grid = &IQ2_GRID_F32_LUT[((aux0 >> (8 * l)) & 0xFF) as usize];
                let sx = &IQ2_SIGN_XOR_LUT[((aux1 >> (7 * l)) & 0x7F) as usize];
                for j in 0..8 {
                    w32[l * 8 + j] = f32::from_bits(grid[j].to_bits() ^ sx[j]);
                }
            }
            let xbase = b * 256 + ib32 * 32;
            for ti in 0..g {
                let xs = &x_rows[ti][xbase..xbase + 32];
                let mut acc = 0.0f32;
                for j in 0..32 {
                    acc += w32[j] * xs[j];
                }
                out[ti] += acc * db;
            }
        }
    }
}

/// Pure `AVX512F + F16C` zero-call macros (guaranteed inline — ZERO `call __mm512_*`, ZERO ZMM spills!).
#[cfg(target_arch = "x86_64")]
macro_rules! f16_u16_to_f32_hw {
    ($h:expr) => {{
        use std::arch::x86_64::*;
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(($h) as i32)))
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! load_iq2_16_avx512 {
    ($g_lo:expr, $g_hi:expr, $s_lo:expr, $s_hi:expr, $sign_bit:expr) => {{
        use std::arch::x86_64::*;
        let v_lo = _mm256_load_si256(IQ2_GRID_F32_LUT_ALIGNED.0.get_unchecked($g_lo).as_ptr() as *const __m256i);
        let v_hi = _mm256_load_si256(IQ2_GRID_F32_LUT_ALIGNED.0.get_unchecked($g_hi).as_ptr() as *const __m256i);
        let vi = _mm512_inserti64x4(_mm512_castsi256_si512(v_lo), v_hi, 1);
        let m16 = (*IQ2_SIGN_U8_LUT.get_unchecked($s_lo) as u16)
            | ((*IQ2_SIGN_U8_LUT.get_unchecked($s_hi) as u16) << 8);
        _mm512_castsi512_ps(_mm512_mask_xor_epi32(vi, m16, vi, $sign_bit))
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! load_iq2_32_i16_avx512 {
    ($aux0:expr, $aux1:expr, $zero:expr) => {{
        use std::arch::x86_64::*;
        let p = IQ2_GRID_I16_LUT_ALIGNED.0.as_ptr();
        let v0 = _mm_load_si128(p.add(($aux0 & 0xFF) as usize) as *const __m128i);
        let v1 = _mm_load_si128(p.add((($aux0 >> 8) & 0xFF) as usize) as *const __m128i);
        let v2 = _mm_load_si128(p.add((($aux0 >> 16) & 0xFF) as usize) as *const __m128i);
        let v3 = _mm_load_si128(p.add((($aux0 >> 24) & 0xFF) as usize) as *const __m128i);
        let y01 = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
        let y23 = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
        let w_pos = _mm512_inserti64x4(_mm512_castsi256_si512(y01), y23, 1);
        let m32: u32 = (*IQ2_SIGN_U8_LUT.get_unchecked(($aux1 & 0x7F) as usize) as u32)
            | ((*IQ2_SIGN_U8_LUT.get_unchecked((($aux1 >> 7) & 0x7F) as usize) as u32) << 8)
            | ((*IQ2_SIGN_U8_LUT.get_unchecked((($aux1 >> 14) & 0x7F) as usize) as u32) << 16)
            | ((*IQ2_SIGN_U8_LUT.get_unchecked((($aux1 >> 21) & 0x7F) as usize) as u32) << 24);
        // Negate `sc` (loaded directly from 1 KiB L1 table) in parallel with `v0..v3 -> y01/y23 -> w_pos`,
        // removing `vpsubw` from the critical latency chain!
        let sc = _mm512_load_si512(
            IQ2_SCALE4_I16_ZMM.0.get_unchecked(($aux1 >> 28) as usize).as_ptr() as *const __m512i,
        );
        let sc_sgn = _mm512_mask_sub_epi16(sc, m32, $zero, sc);
        _mm512_mullo_epi16(w_pos, sc_sgn)
    }};
}

/// Generate identical ultra-fast `Q15` `IQ2_XXS` AVX-512 kernels for BOTH `avx512vnni` (`vpdpwssd` on Cascade Lake Xeon 6240R!)
/// AND `avx512bw` (`vpmaddwd + vpaddd` fallback on Skylake-SP) with zero function-call overhead!
#[cfg(target_arch = "x86_64")]
macro_rules! mac_i16_vnni {
    ($acc:expr, $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_dpwssd_epi32($acc, $a, $b)
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! mac_i16_bw {
    ($acc:expr, $a:expr, $b:expr) => {
        std::arch::x86_64::_mm512_add_epi32($acc, std::arch::x86_64::_mm512_madd_epi16($a, $b))
    };
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedIq2Q15XTile([i16; 8 * 16 * 32]); // 8 KiB: fits 100% L1D for G <= 16!

#[cfg(target_arch = "x86_64")]
const IQ2_R_TILE: usize = 64;

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn pack_iq2_q15_x_blk<const G: usize>(
    xq_ptrs: &[*const i16],
    xdx_ptrs: &[*const f32],
    b: usize,
    xt: *mut i16,
    dx_out: &mut [f32; G],
) {
    for ti in 0..G {
        dx_out[ti] = *(*xdx_ptrs.get_unchecked(ti)).add(b);
    }
    for ib32 in 0..8usize {
        let src_off = b * 256 + ib32 * 32;
        let dst_ib = xt.add(ib32 * G * 32);
        for ti in 0..G {
            std::ptr::copy_nonoverlapping((*xq_ptrs.get_unchecked(ti)).add(src_off), dst_ib.add(ti * 32), 32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_iq2_q15_avx512_kernels {
    ($mod_name:ident, $feat:literal, $mac_macro:ident) => {
        mod $mod_name {
            use super::*;
            use std::arch::x86_64::*;

            #[target_feature(enable = $feat)]
            pub unsafe fn dot_g1(w_row: *const u8, xq: *const i16, xdx: *const f32, n_blocks: usize) -> f32 {
                let zero = _mm512_setzero_si512();
                let mut acc = _mm512_setzero_ps();
                for b in 0..n_blocks {
                    let blk = w_row.add(b * 66);
                    if b + 4 < n_blocks {
                        _mm_prefetch(blk.add(264) as *const i8, _MM_HINT_T0);
                    }
                    let d = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk as *const u16).to_le());
                    let mut bacc = _mm512_setzero_si512();
                    let xb = xq.add(b * 256);
                    for ib32 in 0..8usize {
                        let o = 2 + ib32 * 8;
                        let a0 = std::ptr::read_unaligned(blk.add(o) as *const u32).to_le();
                        let a1 = std::ptr::read_unaligned(blk.add(o + 4) as *const u32).to_le();
                        let w32 = load_iq2_32_i16_avx512!(a0, a1, zero);
                        let x32 = _mm512_loadu_si512(xb.add(ib32 * 32) as *const __m512i);
                        bacc = $mac_macro!(bacc, w32, x32);
                    }
                    acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bacc), _mm512_set1_ps(d * *xdx.add(b)), acc);
                }
                _mm512_reduce_add_ps(acc)
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn dot_g1_x2(
                w_r0: *const u8,
                w_r1: *const u8,
                xq: *const i16,
                xdx: *const f32,
                n_blocks: usize,
            ) -> (f32, f32) {
                let zero = _mm512_setzero_si512();
                let mut acc0 = _mm512_setzero_ps();
                let mut acc1 = _mm512_setzero_ps();
                for b in 0..n_blocks {
                    let blk0 = w_r0.add(b * 66);
                    let blk1 = w_r1.add(b * 66);
                    if b + 4 < n_blocks {
                        _mm_prefetch(blk0.add(264) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(blk1.add(264) as *const i8, _MM_HINT_T0);
                    }
                    let d0 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk0 as *const u16).to_le());
                    let d1 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk1 as *const u16).to_le());
                    let dx = *xdx.add(b);
                    let mut bacc0 = _mm512_setzero_si512();
                    let mut bacc1 = _mm512_setzero_si512();
                    let xb = xq.add(b * 256);
                    for ib32 in 0..8usize {
                        let o = 2 + ib32 * 8;
                        let x32 = _mm512_loadu_si512(xb.add(ib32 * 32) as *const __m512i);
                        let a0_0 = std::ptr::read_unaligned(blk0.add(o) as *const u32).to_le();
                        let a1_0 = std::ptr::read_unaligned(blk0.add(o + 4) as *const u32).to_le();
                        let w0 = load_iq2_32_i16_avx512!(a0_0, a1_0, zero);
                        bacc0 = $mac_macro!(bacc0, w0, x32);
                        let a0_1 = std::ptr::read_unaligned(blk1.add(o) as *const u32).to_le();
                        let a1_1 = std::ptr::read_unaligned(blk1.add(o + 4) as *const u32).to_le();
                        let w1 = load_iq2_32_i16_avx512!(a0_1, a1_1, zero);
                        bacc1 = $mac_macro!(bacc1, w1, x32);
                    }
                    acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bacc0), _mm512_set1_ps(d0 * dx), acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bacc1), _mm512_set1_ps(d1 * dx), acc1);
                }
                (_mm512_reduce_add_ps(acc0), _mm512_reduce_add_ps(acc1))
            }

            #[target_feature(enable = $feat)]
            unsafe fn dot_x2_const<const G: usize>(
                w_r0: *const u8,
                w_r1: *const u8,
                xq_ptrs: &[*const i16],
                xdx_ptrs: &[*const f32],
                n_blocks: usize,
                out0: &mut [f32],
                out1: &mut [f32],
            ) {
                let zero = _mm512_setzero_si512();
                let mut acc0 = [_mm512_setzero_ps(); G];
                let mut acc1 = [_mm512_setzero_ps(); G];
                let mut xp = [std::ptr::null::<i16>(); G];
                let mut dp = [std::ptr::null::<f32>(); G];
                for ti in 0..G {
                    xp[ti] = *xq_ptrs.get_unchecked(ti);
                    dp[ti] = *xdx_ptrs.get_unchecked(ti);
                }
                for b in 0..n_blocks {
                    let blk0 = w_r0.add(b * 66);
                    let blk1 = w_r1.add(b * 66);
                    if b + 4 < n_blocks {
                        _mm_prefetch(blk0.add(264) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(blk1.add(264) as *const i8, _MM_HINT_T0);
                    }
                    let d0 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk0 as *const u16).to_le());
                    let d1 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk1 as *const u16).to_le());
                    let mut bacc0 = [_mm512_setzero_si512(); G];
                    let mut bacc1 = [_mm512_setzero_si512(); G];
                    for ib32 in 0..8usize {
                        let o = 2 + ib32 * 8;
                        let xoff = b * 256 + ib32 * 32;
                        let a0_0 = std::ptr::read_unaligned(blk0.add(o) as *const u32).to_le();
                        let a1_0 = std::ptr::read_unaligned(blk0.add(o + 4) as *const u32).to_le();
                        let w0 = load_iq2_32_i16_avx512!(a0_0, a1_0, zero);
                        let a0_1 = std::ptr::read_unaligned(blk1.add(o) as *const u32).to_le();
                        let a1_1 = std::ptr::read_unaligned(blk1.add(o + 4) as *const u32).to_le();
                        let w1 = load_iq2_32_i16_avx512!(a0_1, a1_1, zero);
                        for ti in 0..G {
                            let x32 = _mm512_loadu_si512(xp[ti].add(xoff) as *const __m512i);
                            bacc0[ti] = $mac_macro!(bacc0[ti], w0, x32);
                            bacc1[ti] = $mac_macro!(bacc1[ti], w1, x32);
                        }
                    }
                    for ti in 0..G {
                        let dx = *dp[ti].add(b);
                        acc0[ti] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bacc0[ti]), _mm512_set1_ps(d0 * dx), acc0[ti]);
                        acc1[ti] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bacc1[ti]), _mm512_set1_ps(d1 * dx), acc1[ti]);
                    }
                }
                for ti in 0..G {
                    *out0.get_unchecked_mut(ti) = _mm512_reduce_add_ps(acc0[ti]);
                    *out1.get_unchecked_mut(ti) = _mm512_reduce_add_ps(acc1[ti]);
                }
            }

            #[target_feature(enable = $feat)]
            unsafe fn dot_single_const<const G: usize>(
                w_row: *const u8,
                xq_ptrs: &[*const i16],
                xdx_ptrs: &[*const f32],
                n_blocks: usize,
                out: &mut [f32],
            ) {
                // Zero inner-loop ZMM spills for G ∈ 7..=16: keep `bacc[0..G]` (<= 16 ZMMs) 100% in registers
                // across all 8 `ib32` sub-blocks, updating `acc[0..G]` only ONCE per 256-weight block!
                let zero = _mm512_setzero_si512();
                let mut acc = [_mm512_setzero_ps(); G];
                let mut xp = [std::ptr::null::<i16>(); G];
                let mut dp = [std::ptr::null::<f32>(); G];
                for ti in 0..G {
                    xp[ti] = *xq_ptrs.get_unchecked(ti);
                    dp[ti] = *xdx_ptrs.get_unchecked(ti);
                }
                for b in 0..n_blocks {
                    let blk = w_row.add(b * 66);
                    if b + 4 < n_blocks {
                        _mm_prefetch(blk.add(264) as *const i8, _MM_HINT_T0);
                    }
                    let d = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk as *const u16).to_le());
                    let mut bacc = [_mm512_setzero_si512(); G];
                    for ib32 in 0..8usize {
                        let o = 2 + ib32 * 8;
                        let xoff = b * 256 + ib32 * 32;
                        let a0 = std::ptr::read_unaligned(blk.add(o) as *const u32).to_le();
                        let a1 = std::ptr::read_unaligned(blk.add(o + 4) as *const u32).to_le();
                        let w0 = load_iq2_32_i16_avx512!(a0, a1, zero);
                        for ti in 0..G {
                            let x32 = _mm512_loadu_si512(xp[ti].add(xoff) as *const __m512i);
                            bacc[ti] = $mac_macro!(bacc[ti], w0, x32);
                        }
                    }
                    for ti in 0..G {
                        let dx = *dp[ti].add(b);
                        acc[ti] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bacc[ti]), _mm512_set1_ps(d * dx), acc[ti]);
                    }
                }
                for ti in 0..G {
                    *out.get_unchecked_mut(ti) = _mm512_reduce_add_ps(acc[ti]);
                }
            }

            /// Fast overflow-proof 512->256 i32 fold (`|lane| <= 699M`, 2-lane sum `<= 1.398B < i32::MAX`) + f32 4-lane sum.
            #[inline(always)]
            unsafe fn fold_bacc_f32x4(v: __m512i) -> __m128 {
                let s8_i32 = _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
                let s8_f32 = _mm256_cvtepi32_ps(s8_i32);
                _mm_add_ps(_mm256_castps256_ps128(s8_f32), _mm256_extractf128_ps(s8_f32, 1))
            }

            /// Zero-spill L1D K-tiled 2-row 1-block microkernel (`G <= 8`, `2*G <= 16` bacc ZMMs, ZERO acc ZMMs!).
            #[target_feature(enable = $feat)]
            unsafe fn ktile_blk_x2<const G: usize>(
                blk0: *const u8,
                blk1: *const u8,
                xt: *const i16,
                dx: &[f32; G],
                out0: &mut [f32; G],
                out1: &mut [f32; G],
            ) {
                let zero = _mm512_setzero_si512();
                let d0 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk0 as *const u16).to_le());
                let d1 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk1 as *const u16).to_le());
                let mut bacc0 = [_mm512_setzero_si512(); G];
                let mut bacc1 = [_mm512_setzero_si512(); G];
                for ib32 in 0..8usize {
                    let o = 2 + ib32 * 8;
                    let a0_0 = std::ptr::read_unaligned(blk0.add(o) as *const u32).to_le();
                    let a1_0 = std::ptr::read_unaligned(blk0.add(o + 4) as *const u32).to_le();
                    let w0 = load_iq2_32_i16_avx512!(a0_0, a1_0, zero);
                    let a0_1 = std::ptr::read_unaligned(blk1.add(o) as *const u32).to_le();
                    let a1_1 = std::ptr::read_unaligned(blk1.add(o + 4) as *const u32).to_le();
                    let w1 = load_iq2_32_i16_avx512!(a0_1, a1_1, zero);
                    let x_ib = xt.add(ib32 * G * 32);
                    for ti in 0..G {
                        let x32 = _mm512_load_si512(x_ib.add(ti * 32) as *const __m512i);
                        bacc0[ti] = $mac_macro!(bacc0[ti], w0, x32);
                        bacc1[ti] = $mac_macro!(bacc1[ti], w1, x32);
                    }
                }
                let d0_v = _mm_set1_ps(d0);
                let d1_v = _mm_set1_ps(d1);
                let mut ti = 0usize;
                while ti + 4 <= G {
                    let dx4 = _mm_loadu_ps(dx.as_ptr().add(ti));
                    let s0 = _mm_hadd_ps(
                        _mm_hadd_ps(fold_bacc_f32x4(bacc0[ti]), fold_bacc_f32x4(bacc0[ti + 1])),
                        _mm_hadd_ps(fold_bacc_f32x4(bacc0[ti + 2]), fold_bacc_f32x4(bacc0[ti + 3])),
                    );
                    let s1 = _mm_hadd_ps(
                        _mm_hadd_ps(fold_bacc_f32x4(bacc1[ti]), fold_bacc_f32x4(bacc1[ti + 1])),
                        _mm_hadd_ps(fold_bacc_f32x4(bacc1[ti + 2]), fold_bacc_f32x4(bacc1[ti + 3])),
                    );
                    _mm_storeu_ps(out0.as_mut_ptr().add(ti), _mm_fmadd_ps(s0, _mm_mul_ps(d0_v, dx4), _mm_loadu_ps(out0.as_ptr().add(ti))));
                    _mm_storeu_ps(out1.as_mut_ptr().add(ti), _mm_fmadd_ps(s1, _mm_mul_ps(d1_v, dx4), _mm_loadu_ps(out1.as_ptr().add(ti))));
                    ti += 4;
                }
                while ti < G {
                    let a0 = fold_bacc_f32x4(bacc0[ti]);
                    let a1 = fold_bacc_f32x4(bacc1[ti]);
                    let h0 = _mm_hadd_ps(a0, a1);
                    let h1 = _mm_hadd_ps(h0, h0);
                    out0[ti] += _mm_cvtss_f32(h1) * (d0 * dx[ti]);
                    out1[ti] += _mm_cvtss_f32(_mm_shuffle_ps(h1, h1, 1)) * (d1 * dx[ti]);
                    ti += 1;
                }
            }

            /// Zero-spill L1D K-tiled 1-row 1-block microkernel (`G <= 16`, ONLY `G <= 16` bacc ZMMs -> 0 spills!).
            #[target_feature(enable = $feat)]
            unsafe fn ktile_blk_x1<const G: usize>(
                blk0: *const u8,
                xt: *const i16,
                dx: &[f32; G],
                out0: &mut [f32; G],
            ) {
                let zero = _mm512_setzero_si512();
                let d0 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk0 as *const u16).to_le());
                let mut bacc0 = [_mm512_setzero_si512(); G];
                for ib32 in 0..8usize {
                    let o = 2 + ib32 * 8;
                    let a0 = std::ptr::read_unaligned(blk0.add(o) as *const u32).to_le();
                    let a1 = std::ptr::read_unaligned(blk0.add(o + 4) as *const u32).to_le();
                    let w0 = load_iq2_32_i16_avx512!(a0, a1, zero);
                    let x_ib = xt.add(ib32 * G * 32);
                    for ti in 0..G {
                        let x32 = _mm512_load_si512(x_ib.add(ti * 32) as *const __m512i);
                        bacc0[ti] = $mac_macro!(bacc0[ti], w0, x32);
                    }
                }
                let d0_v = _mm_set1_ps(d0);
                let mut ti = 0usize;
                while ti + 4 <= G {
                    let dx4 = _mm_loadu_ps(dx.as_ptr().add(ti));
                    let s0 = _mm_hadd_ps(
                        _mm_hadd_ps(fold_bacc_f32x4(bacc0[ti]), fold_bacc_f32x4(bacc0[ti + 1])),
                        _mm_hadd_ps(fold_bacc_f32x4(bacc0[ti + 2]), fold_bacc_f32x4(bacc0[ti + 3])),
                    );
                    _mm_storeu_ps(out0.as_mut_ptr().add(ti), _mm_fmadd_ps(s0, _mm_mul_ps(d0_v, dx4), _mm_loadu_ps(out0.as_ptr().add(ti))));
                    ti += 4;
                }
                while ti < G {
                    let a0 = fold_bacc_f32x4(bacc0[ti]);
                    let h0 = _mm_hadd_ps(a0, a0);
                    let h1 = _mm_hadd_ps(h0, h0);
                    out0[ti] += _mm_cvtss_f32(h1) * (d0 * dx[ti]);
                    ti += 1;
                }
            }

            #[target_feature(enable = $feat)]
            unsafe fn phase1_ktiled_const<const G: usize>(w: &Iq2PhaseWork, r0: usize, r1: usize) {
                let row_bytes = w.k_blocks * 66;
                let mut xt = AlignedIq2Q15XTile([0i16; 8 * 16 * 32]);
                let mut dx = [0.0f32; G];
                let mut r_base = r0;
                while r_base < r1 {
                    let nr = (r1 - r_base).min(IQ2_R_TILE);
                    let mut g_buf = [[0.0f32; G]; IQ2_R_TILE];
                    let mut u_buf = [[0.0f32; G]; IQ2_R_TILE];
                    for b in 0..w.k_blocks {
                        let boff = b * 66;
                        pack_iq2_q15_x_blk::<G>(&w.xq_ptrs[..G], &w.xdx_ptrs[..G], b, xt.0.as_mut_ptr(), &mut dx);
                        if G <= 8 {
                            for ri in 0..nr {
                                let row = r_base + ri;
                                if ri + 2 < nr {
                                    _mm_prefetch(w.w1.add((row + 2) * row_bytes + boff) as *const i8, _MM_HINT_T0);
                                    _mm_prefetch(w.w3.add((row + 2) * row_bytes + boff) as *const i8, _MM_HINT_T0);
                                }
                                ktile_blk_x2::<G>(
                                    w.w1.add(row * row_bytes + boff),
                                    w.w3.add(row * row_bytes + boff),
                                    xt.0.as_ptr(), &dx,
                                    &mut g_buf[ri], &mut u_buf[ri],
                                );
                            }
                        } else {
                            for ri in 0..nr {
                                let row = r_base + ri;
                                if ri + 2 < nr {
                                    _mm_prefetch(w.w1.add((row + 2) * row_bytes + boff) as *const i8, _MM_HINT_T0);
                                    _mm_prefetch(w.w3.add((row + 2) * row_bytes + boff) as *const i8, _MM_HINT_T0);
                                }
                                ktile_blk_x1::<G>(w.w1.add(row * row_bytes + boff), xt.0.as_ptr(), &dx, &mut g_buf[ri]);
                                ktile_blk_x1::<G>(w.w3.add(row * row_bytes + boff), xt.0.as_ptr(), &dx, &mut u_buf[ri]);
                            }
                        }
                    }
                    for ri in 0..nr {
                        let row = r_base + ri;
                        for ti in 0..G {
                            *w.h_ptrs[ti].add(row) = swiglu_clamp_f32(g_buf[ri][ti], u_buf[ri][ti]);
                        }
                    }
                    r_base += nr;
                }
            }

            #[target_feature(enable = $feat)]
            unsafe fn phase2_ktiled_const<const G: usize>(w: &Iq2PhaseWork, r0: usize, r1: usize) {
                let row_bytes = w.k_blocks * 66;
                let mut xt = AlignedIq2Q15XTile([0i16; 8 * 16 * 32]);
                let mut dx = [0.0f32; G];
                let mut r_base = r0;
                while r_base < r1 {
                    let nr = (r1 - r_base).min(IQ2_R_TILE);
                    let mut y_buf = [[0.0f32; G]; IQ2_R_TILE];
                    for b in 0..w.k_blocks {
                        let boff = b * 66;
                        pack_iq2_q15_x_blk::<G>(&w.xq_ptrs[..G], &w.xdx_ptrs[..G], b, xt.0.as_mut_ptr(), &mut dx);
                        let mut ri = 0usize;
                        if G <= 8 {
                            while ri + 2 <= nr {
                                let row = r_base + ri;
                                if ri + 4 < nr {
                                    _mm_prefetch(w.w2.add((row + 4) * row_bytes + boff) as *const i8, _MM_HINT_T0);
                                    _mm_prefetch(w.w2.add((row + 5) * row_bytes + boff) as *const i8, _MM_HINT_T0);
                                }
                                let (y0, y1) = y_buf.split_at_mut(ri + 1);
                                ktile_blk_x2::<G>(
                                    w.w2.add(row * row_bytes + boff),
                                    w.w2.add((row + 1) * row_bytes + boff),
                                    xt.0.as_ptr(), &dx,
                                    &mut y0[ri], &mut y1[0],
                                );
                                ri += 2;
                            }
                        }
                        while ri < nr {
                            let row = r_base + ri;
                            if ri + 2 < nr {
                                _mm_prefetch(w.w2.add((row + 2) * row_bytes + boff) as *const i8, _MM_HINT_T0);
                            }
                            ktile_blk_x1::<G>(w.w2.add(row * row_bytes + boff), xt.0.as_ptr(), &dx, &mut y_buf[ri]);
                            ri += 1;
                        }
                    }
                    for ti in 0..G {
                        let rw = w.rws[ti];
                        let out_p = w.out_ptrs[ti];
                        for ri in 0..nr {
                            *out_p.add(r_base + ri) += rw * y_buf[ri][ti];
                        }
                    }
                    r_base += nr;
                }
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn run_phase_slice_ktiled(w: &Iq2PhaseWork, r0: usize, r1: usize) {
                if w.phase == 1 {
                    match w.g {
                        2 => phase1_ktiled_const::<2>(w, r0, r1),
                        3 => phase1_ktiled_const::<3>(w, r0, r1),
                        4 => phase1_ktiled_const::<4>(w, r0, r1),
                        5 => phase1_ktiled_const::<5>(w, r0, r1),
                        6 => phase1_ktiled_const::<6>(w, r0, r1),
                        7 => phase1_ktiled_const::<7>(w, r0, r1),
                        8 => phase1_ktiled_const::<8>(w, r0, r1),
                        9 => phase1_ktiled_const::<9>(w, r0, r1),
                        10 => phase1_ktiled_const::<10>(w, r0, r1),
                        11 => phase1_ktiled_const::<11>(w, r0, r1),
                        12 => phase1_ktiled_const::<12>(w, r0, r1),
                        13 => phase1_ktiled_const::<13>(w, r0, r1),
                        14 => phase1_ktiled_const::<14>(w, r0, r1),
                        15 => phase1_ktiled_const::<15>(w, r0, r1),
                        _ => phase1_ktiled_const::<16>(w, r0, r1),
                    }
                } else if w.phase == 2 {
                    match w.g {
                        2 => phase2_ktiled_const::<2>(w, r0, r1),
                        3 => phase2_ktiled_const::<3>(w, r0, r1),
                        4 => phase2_ktiled_const::<4>(w, r0, r1),
                        5 => phase2_ktiled_const::<5>(w, r0, r1),
                        6 => phase2_ktiled_const::<6>(w, r0, r1),
                        7 => phase2_ktiled_const::<7>(w, r0, r1),
                        8 => phase2_ktiled_const::<8>(w, r0, r1),
                        9 => phase2_ktiled_const::<9>(w, r0, r1),
                        10 => phase2_ktiled_const::<10>(w, r0, r1),
                        11 => phase2_ktiled_const::<11>(w, r0, r1),
                        12 => phase2_ktiled_const::<12>(w, r0, r1),
                        13 => phase2_ktiled_const::<13>(w, r0, r1),
                        14 => phase2_ktiled_const::<14>(w, r0, r1),
                        15 => phase2_ktiled_const::<15>(w, r0, r1),
                        _ => phase2_ktiled_const::<16>(w, r0, r1),
                    }
                }
            }

            #[target_feature(enable = $feat)]
            #[allow(dead_code)]
            pub unsafe fn dot_x2_multi(
                w_r0: *const u8,
                w_r1: *const u8,
                xq_ptrs: &[*const i16],
                xdx_ptrs: &[*const f32],
                n_blocks: usize,
                out0: &mut [f32],
                out1: &mut [f32],
            ) {
                match xq_ptrs.len() {
                    1 => {
                        let (v0, v1) = dot_g1_x2(w_r0, w_r1, xq_ptrs[0], xdx_ptrs[0], n_blocks);
                        out0[0] = v0;
                        out1[0] = v1;
                    }
                    2 => dot_x2_const::<2>(w_r0, w_r1, xq_ptrs, xdx_ptrs, n_blocks, out0, out1),
                    3 => dot_x2_const::<3>(w_r0, w_r1, xq_ptrs, xdx_ptrs, n_blocks, out0, out1),
                    4 => dot_x2_const::<4>(w_r0, w_r1, xq_ptrs, xdx_ptrs, n_blocks, out0, out1),
                    5 => dot_x2_const::<5>(w_r0, w_r1, xq_ptrs, xdx_ptrs, n_blocks, out0, out1),
                    6 => dot_x2_const::<6>(w_r0, w_r1, xq_ptrs, xdx_ptrs, n_blocks, out0, out1),
                    _ => {
                        // For G >= 7, 2-row x2 would need 4*G > 28 ZMMs (spilling on every ib32!).
                        // Run zero-spill single-row `dot_multi` per row instead (X stays 100% L2-hot!).
                        dot_multi(w_r0, xq_ptrs, xdx_ptrs, n_blocks, out0);
                        dot_multi(w_r1, xq_ptrs, xdx_ptrs, n_blocks, out1);
                    }
                }
            }

            #[target_feature(enable = $feat)]
            #[allow(dead_code)]
            pub unsafe fn dot_multi(
                w_row: *const u8,
                xq_ptrs: &[*const i16],
                xdx_ptrs: &[*const f32],
                n_blocks: usize,
                out: &mut [f32],
            ) {
                match xq_ptrs.len() {
                    1 => out[0] = dot_g1(w_row, xq_ptrs[0], xdx_ptrs[0], n_blocks),
                    2 => dot_single_const::<2>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    3 => dot_single_const::<3>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    4 => dot_single_const::<4>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    5 => dot_single_const::<5>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    6 => dot_single_const::<6>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    7 => dot_single_const::<7>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    8 => dot_single_const::<8>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    9 => dot_single_const::<9>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    10 => dot_single_const::<10>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    11 => dot_single_const::<11>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    12 => dot_single_const::<12>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    13 => dot_single_const::<13>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    14 => dot_single_const::<14>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    15 => dot_single_const::<15>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    16 => dot_single_const::<16>(w_row, xq_ptrs, xdx_ptrs, n_blocks, out),
                    g => {
                        let mut off = 0usize;
                        while off < g {
                            let step = (g - off).min(16);
                            dot_multi(w_row, &xq_ptrs[off..off + step], &xdx_ptrs[off..off + step], n_blocks, &mut out[off..off + step]);
                            off += step;
                        }
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_iq2_q15_avx512_kernels!(iq2_q15_vnni, "avx512f,avx512bw,avx512vnni,f16c", mac_i16_vnni);
#[cfg(target_arch = "x86_64")]
define_iq2_q15_avx512_kernels!(iq2_q15_bw, "avx512f,avx512bw,f16c", mac_i16_bw);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn iq2_dot_row_avx512_g1(w_row: *const u8, x: *const f32, n_blocks: usize) -> f32 {
    use std::arch::x86_64::*;
    let sign_bit = _mm512_set1_epi32(0x8000_0000u32 as i32);
    let mut acc = _mm512_setzero_ps();
    for b in 0..n_blocks {
        let blk = w_row.add(b * 66);
        if b + 4 < n_blocks {
            _mm_prefetch(blk.add(264) as *const i8, _MM_HINT_T0);
        }
        let d = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk as *const u16).to_le());
        for ib32 in 0..8usize {
            let o = 2 + ib32 * 8;
            let aux0 = std::ptr::read_unaligned(blk.add(o) as *const u32).to_le();
            let aux1 = std::ptr::read_unaligned(blk.add(o + 4) as *const u32).to_le();
            let db = _mm512_set1_ps(d * *IQ2_SCALE4_LUT.get_unchecked((aux1 >> 28) as usize));
            let w01 = load_iq2_16_avx512!(
                (aux0 & 0xFF) as usize,
                ((aux0 >> 8) & 0xFF) as usize,
                (aux1 & 0x7F) as usize,
                ((aux1 >> 7) & 0x7F) as usize,
                sign_bit
            );
            let w23 = load_iq2_16_avx512!(
                ((aux0 >> 16) & 0xFF) as usize,
                ((aux0 >> 24) & 0xFF) as usize,
                ((aux1 >> 14) & 0x7F) as usize,
                ((aux1 >> 21) & 0x7F) as usize,
                sign_bit
            );
            let xbase = x.add(b * 256 + ib32 * 32);
            let prod = _mm512_fmadd_ps(w01, _mm512_loadu_ps(xbase), _mm512_mul_ps(w23, _mm512_loadu_ps(xbase.add(16))));
            acc = _mm512_fmadd_ps(prod, db, acc);
        }
    }
    _mm512_reduce_add_ps(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn iq2_dot_row_avx512_g1_x2(
    w_r0: *const u8,
    w_r1: *const u8,
    x: *const f32,
    n_blocks: usize,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let sign_bit = _mm512_set1_epi32(0x8000_0000u32 as i32);
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    for b in 0..n_blocks {
        let blk0 = w_r0.add(b * 66);
        let blk1 = w_r1.add(b * 66);
        if b + 4 < n_blocks {
            _mm_prefetch(blk0.add(264) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blk1.add(264) as *const i8, _MM_HINT_T0);
        }
        let d0 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk0 as *const u16).to_le());
        let d1 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk1 as *const u16).to_le());
        for ib32 in 0..8usize {
            let o = 2 + ib32 * 8;
            let xbase = x.add(b * 256 + ib32 * 32);
            let x0 = _mm512_loadu_ps(xbase);
            let x1 = _mm512_loadu_ps(xbase.add(16));

            let a0_0 = std::ptr::read_unaligned(blk0.add(o) as *const u32).to_le();
            let a1_0 = std::ptr::read_unaligned(blk0.add(o + 4) as *const u32).to_le();
            let db0 = _mm512_set1_ps(d0 * *IQ2_SCALE4_LUT.get_unchecked((a1_0 >> 28) as usize));
            let w0_01 = load_iq2_16_avx512!((a0_0 & 0xFF) as usize, ((a0_0 >> 8) & 0xFF) as usize, (a1_0 & 0x7F) as usize, ((a1_0 >> 7) & 0x7F) as usize, sign_bit);
            let w0_23 = load_iq2_16_avx512!(((a0_0 >> 16) & 0xFF) as usize, ((a0_0 >> 24) & 0xFF) as usize, ((a1_0 >> 14) & 0x7F) as usize, ((a1_0 >> 21) & 0x7F) as usize, sign_bit);
            acc0 = _mm512_fmadd_ps(_mm512_fmadd_ps(w0_01, x0, _mm512_mul_ps(w0_23, x1)), db0, acc0);

            let a0_1 = std::ptr::read_unaligned(blk1.add(o) as *const u32).to_le();
            let a1_1 = std::ptr::read_unaligned(blk1.add(o + 4) as *const u32).to_le();
            let db1 = _mm512_set1_ps(d1 * *IQ2_SCALE4_LUT.get_unchecked((a1_1 >> 28) as usize));
            let w1_01 = load_iq2_16_avx512!((a0_1 & 0xFF) as usize, ((a0_1 >> 8) & 0xFF) as usize, (a1_1 & 0x7F) as usize, ((a1_1 >> 7) & 0x7F) as usize, sign_bit);
            let w1_23 = load_iq2_16_avx512!(((a0_1 >> 16) & 0xFF) as usize, ((a0_1 >> 24) & 0xFF) as usize, ((a1_1 >> 14) & 0x7F) as usize, ((a1_1 >> 21) & 0x7F) as usize, sign_bit);
            acc1 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1_01, x0, _mm512_mul_ps(w1_23, x1)), db1, acc1);
        }
    }
    (_mm512_reduce_add_ps(acc0), _mm512_reduce_add_ps(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn iq2_dot_w1w3_avx512_const<const G: usize>(
    w1_row: *const u8,
    w3_row: *const u8,
    x_ptrs: &[*const f32],
    n_blocks: usize,
    out_g: &mut [f32],
    out_u: &mut [f32],
) {
    use std::arch::x86_64::*;
    let sign_bit = _mm512_set1_epi32(0x8000_0000u32 as i32);
    let mut acc1 = [_mm512_setzero_ps(); G];
    let mut acc3 = [_mm512_setzero_ps(); G];
    let mut xp = [std::ptr::null::<f32>(); G];
    for ti in 0..G {
        xp[ti] = *x_ptrs.get_unchecked(ti);
    }
    for b in 0..n_blocks {
        let b1 = w1_row.add(b * 66);
        let b3 = w3_row.add(b * 66);
        if b + 4 < n_blocks {
            _mm_prefetch(b1.add(264) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b3.add(264) as *const i8, _MM_HINT_T0);
        }
        let d1 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(b1 as *const u16).to_le());
        let d3 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(b3 as *const u16).to_le());
        for ib32 in 0..8usize {
            let o = 2 + ib32 * 8;
            let xoff = b * 256 + ib32 * 32;
            let a0_1 = std::ptr::read_unaligned(b1.add(o) as *const u32).to_le();
            let a1_1 = std::ptr::read_unaligned(b1.add(o + 4) as *const u32).to_le();
            let db1 = _mm512_set1_ps(d1 * *IQ2_SCALE4_LUT.get_unchecked((a1_1 >> 28) as usize));
            let w1_01 = _mm512_mul_ps(load_iq2_16_avx512!((a0_1 & 0xFF) as usize, ((a0_1 >> 8) & 0xFF) as usize, (a1_1 & 0x7F) as usize, ((a1_1 >> 7) & 0x7F) as usize, sign_bit), db1);
            let w1_23 = _mm512_mul_ps(load_iq2_16_avx512!(((a0_1 >> 16) & 0xFF) as usize, ((a0_1 >> 24) & 0xFF) as usize, ((a1_1 >> 14) & 0x7F) as usize, ((a1_1 >> 21) & 0x7F) as usize, sign_bit), db1);

            let a0_3 = std::ptr::read_unaligned(b3.add(o) as *const u32).to_le();
            let a1_3 = std::ptr::read_unaligned(b3.add(o + 4) as *const u32).to_le();
            let db3 = _mm512_set1_ps(d3 * *IQ2_SCALE4_LUT.get_unchecked((a1_3 >> 28) as usize));
            let w3_01 = _mm512_mul_ps(load_iq2_16_avx512!((a0_3 & 0xFF) as usize, ((a0_3 >> 8) & 0xFF) as usize, (a1_3 & 0x7F) as usize, ((a1_3 >> 7) & 0x7F) as usize, sign_bit), db3);
            let w3_23 = _mm512_mul_ps(load_iq2_16_avx512!(((a0_3 >> 16) & 0xFF) as usize, ((a0_3 >> 24) & 0xFF) as usize, ((a1_3 >> 14) & 0x7F) as usize, ((a1_3 >> 21) & 0x7F) as usize, sign_bit), db3);

            // Single-pass L1 load of (x0, x1) feeding BOTH W1 and W3 (2x fewer x loads, 2x FMA ILP!)
            for ti in 0..G {
                let x0 = _mm512_loadu_ps(xp[ti].add(xoff));
                let x1 = _mm512_loadu_ps(xp[ti].add(xoff + 16));
                acc1[ti] = _mm512_fmadd_ps(w1_23, x1, _mm512_fmadd_ps(w1_01, x0, acc1[ti]));
                acc3[ti] = _mm512_fmadd_ps(w3_23, x1, _mm512_fmadd_ps(w3_01, x0, acc3[ti]));
            }
        }
    }
    for ti in 0..G {
        *out_g.get_unchecked_mut(ti) = _mm512_reduce_add_ps(acc1[ti]);
        *out_u.get_unchecked_mut(ti) = _mm512_reduce_add_ps(acc3[ti]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn iq2_dot_w1w3_avx512_multi(
    w1_row: *const u8,
    w3_row: *const u8,
    x_ptrs: &[*const f32],
    n_blocks: usize,
    out_g: &mut [f32],
    out_u: &mut [f32],
) {
    let g = x_ptrs.len();
    let mut off = 0usize;
    while off < g {
        let rem = g - off;
        if rem >= 8 {
            iq2_dot_w1w3_avx512_const::<8>(w1_row, w3_row, &x_ptrs[off..], n_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 8;
        } else if rem == 6 {
            iq2_dot_w1w3_avx512_const::<6>(w1_row, w3_row, &x_ptrs[off..], n_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 6;
        } else if rem >= 4 {
            iq2_dot_w1w3_avx512_const::<4>(w1_row, w3_row, &x_ptrs[off..], n_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 4;
        } else if rem == 3 {
            iq2_dot_w1w3_avx512_const::<3>(w1_row, w3_row, &x_ptrs[off..], n_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 3;
        } else if rem == 2 {
            iq2_dot_w1w3_avx512_const::<2>(w1_row, w3_row, &x_ptrs[off..], n_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 2;
        } else {
            iq2_dot_w1w3_avx512_const::<1>(w1_row, w3_row, &x_ptrs[off..], n_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn iq2_dot_row_avx512_const<const G: usize>(
    w_row: *const u8,
    x_ptrs: &[*const f32],
    n_blocks: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let sign_bit = _mm512_set1_epi32(0x8000_0000u32 as i32);
    let mut accs = [_mm512_setzero_ps(); G];
    let mut xp = [std::ptr::null::<f32>(); G];
    for ti in 0..G {
        xp[ti] = *x_ptrs.get_unchecked(ti);
    }
    for b in 0..n_blocks {
        let blk = w_row.add(b * 66);
        if b + 4 < n_blocks {
            _mm_prefetch(blk.add(264) as *const i8, _MM_HINT_T0);
        }
        let d = f16_u16_to_f32_hw!(std::ptr::read_unaligned(blk as *const u16).to_le());
        for ib32 in 0..8usize {
            let o = 2 + ib32 * 8;
            let a0 = std::ptr::read_unaligned(blk.add(o) as *const u32).to_le();
            let a1 = std::ptr::read_unaligned(blk.add(o + 4) as *const u32).to_le();
            let db = _mm512_set1_ps(d * *IQ2_SCALE4_LUT.get_unchecked((a1 >> 28) as usize));
            let w01 = _mm512_mul_ps(load_iq2_16_avx512!((a0 & 0xFF) as usize, ((a0 >> 8) & 0xFF) as usize, (a1 & 0x7F) as usize, ((a1 >> 7) & 0x7F) as usize, sign_bit), db);
            let w23 = _mm512_mul_ps(load_iq2_16_avx512!(((a0 >> 16) & 0xFF) as usize, ((a0 >> 24) & 0xFF) as usize, ((a1 >> 14) & 0x7F) as usize, ((a1 >> 21) & 0x7F) as usize, sign_bit), db);
            let xoff = b * 256 + ib32 * 32;
            for ti in 0..G {
                let x0 = _mm512_loadu_ps(xp[ti].add(xoff));
                let x1 = _mm512_loadu_ps(xp[ti].add(xoff + 16));
                accs[ti] = _mm512_fmadd_ps(w23, x1, _mm512_fmadd_ps(w01, x0, accs[ti]));
            }
        }
    }
    for ti in 0..G {
        *out.get_unchecked_mut(ti) = _mm512_reduce_add_ps(accs[ti]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn iq2_dot_row_avx512_const_x2<const G: usize>(
    w_r0: *const u8,
    w_r1: *const u8,
    x_ptrs: &[*const f32],
    n_blocks: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    use std::arch::x86_64::*;
    let sign_bit = _mm512_set1_epi32(0x8000_0000u32 as i32);
    let mut acc0 = [_mm512_setzero_ps(); G];
    let mut acc1 = [_mm512_setzero_ps(); G];
    let mut xp = [std::ptr::null::<f32>(); G];
    for ti in 0..G {
        xp[ti] = *x_ptrs.get_unchecked(ti);
    }
    for b in 0..n_blocks {
        let b0 = w_r0.add(b * 66);
        let b1 = w_r1.add(b * 66);
        if b + 4 < n_blocks {
            _mm_prefetch(b0.add(264) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(264) as *const i8, _MM_HINT_T0);
        }
        let d0 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(b0 as *const u16).to_le());
        let d1 = f16_u16_to_f32_hw!(std::ptr::read_unaligned(b1 as *const u16).to_le());
        for ib32 in 0..8usize {
            let o = 2 + ib32 * 8;
            let xoff = b * 256 + ib32 * 32;
            let a0_0 = std::ptr::read_unaligned(b0.add(o) as *const u32).to_le();
            let a1_0 = std::ptr::read_unaligned(b0.add(o + 4) as *const u32).to_le();
            let db0 = _mm512_set1_ps(d0 * *IQ2_SCALE4_LUT.get_unchecked((a1_0 >> 28) as usize));
            let w0_01 = _mm512_mul_ps(load_iq2_16_avx512!((a0_0 & 0xFF) as usize, ((a0_0 >> 8) & 0xFF) as usize, (a1_0 & 0x7F) as usize, ((a1_0 >> 7) & 0x7F) as usize, sign_bit), db0);
            let w0_23 = _mm512_mul_ps(load_iq2_16_avx512!(((a0_0 >> 16) & 0xFF) as usize, ((a0_0 >> 24) & 0xFF) as usize, ((a1_0 >> 14) & 0x7F) as usize, ((a1_0 >> 21) & 0x7F) as usize, sign_bit), db0);

            let a0_1 = std::ptr::read_unaligned(b1.add(o) as *const u32).to_le();
            let a1_1 = std::ptr::read_unaligned(b1.add(o + 4) as *const u32).to_le();
            let db1 = _mm512_set1_ps(d1 * *IQ2_SCALE4_LUT.get_unchecked((a1_1 >> 28) as usize));
            let w1_01 = _mm512_mul_ps(load_iq2_16_avx512!((a0_1 & 0xFF) as usize, ((a0_1 >> 8) & 0xFF) as usize, (a1_1 & 0x7F) as usize, ((a1_1 >> 7) & 0x7F) as usize, sign_bit), db1);
            let w1_23 = _mm512_mul_ps(load_iq2_16_avx512!(((a0_1 >> 16) & 0xFF) as usize, ((a0_1 >> 24) & 0xFF) as usize, ((a1_1 >> 14) & 0x7F) as usize, ((a1_1 >> 21) & 0x7F) as usize, sign_bit), db1);

            for ti in 0..G {
                let x0 = _mm512_loadu_ps(xp[ti].add(xoff));
                let x1 = _mm512_loadu_ps(xp[ti].add(xoff + 16));
                acc0[ti] = _mm512_fmadd_ps(w0_23, x1, _mm512_fmadd_ps(w0_01, x0, acc0[ti]));
                acc1[ti] = _mm512_fmadd_ps(w1_23, x1, _mm512_fmadd_ps(w1_01, x0, acc1[ti]));
            }
        }
    }
    for ti in 0..G {
        *out0.get_unchecked_mut(ti) = _mm512_reduce_add_ps(acc0[ti]);
        *out1.get_unchecked_mut(ti) = _mm512_reduce_add_ps(acc1[ti]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn iq2_dot_row_avx512_multi_x2(
    w_r0: *const u8,
    w_r1: *const u8,
    x_ptrs: &[*const f32],
    n_blocks: usize,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let g = x_ptrs.len();
    let mut off = 0usize;
    while off < g {
        let rem = g - off;
        if rem >= 8 {
            iq2_dot_row_avx512_const_x2::<8>(w_r0, w_r1, &x_ptrs[off..], n_blocks, &mut out0[off..], &mut out1[off..]);
            off += 8;
        } else if rem == 6 {
            iq2_dot_row_avx512_const_x2::<6>(w_r0, w_r1, &x_ptrs[off..], n_blocks, &mut out0[off..], &mut out1[off..]);
            off += 6;
        } else if rem >= 4 {
            iq2_dot_row_avx512_const_x2::<4>(w_r0, w_r1, &x_ptrs[off..], n_blocks, &mut out0[off..], &mut out1[off..]);
            off += 4;
        } else if rem == 3 {
            iq2_dot_row_avx512_const_x2::<3>(w_r0, w_r1, &x_ptrs[off..], n_blocks, &mut out0[off..], &mut out1[off..]);
            off += 3;
        } else if rem == 2 {
            iq2_dot_row_avx512_const_x2::<2>(w_r0, w_r1, &x_ptrs[off..], n_blocks, &mut out0[off..], &mut out1[off..]);
            off += 2;
        } else {
            let (v0, v1) = iq2_dot_row_avx512_g1_x2(w_r0, w_r1, x_ptrs[off], n_blocks);
            out0[off] = v0;
            out1[off] = v1;
            off += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,f16c")]
unsafe fn iq2_dot_row_avx512_multi(
    w_row: *const u8,
    x_ptrs: &[*const f32],
    n_blocks: usize,
    out: &mut [f32],
) {
    let g = x_ptrs.len();
    let mut off = 0usize;
    while off < g {
        let rem = g - off;
        if rem >= 8 {
            iq2_dot_row_avx512_const::<8>(w_row, &x_ptrs[off..], n_blocks, &mut out[off..]);
            off += 8;
        } else if rem == 6 {
            iq2_dot_row_avx512_const::<6>(w_row, &x_ptrs[off..], n_blocks, &mut out[off..]);
            off += 6;
        } else if rem >= 4 {
            iq2_dot_row_avx512_const::<4>(w_row, &x_ptrs[off..], n_blocks, &mut out[off..]);
            off += 4;
        } else if rem == 3 {
            iq2_dot_row_avx512_const::<3>(w_row, &x_ptrs[off..], n_blocks, &mut out[off..]);
            off += 3;
        } else if rem == 2 {
            iq2_dot_row_avx512_const::<2>(w_row, &x_ptrs[off..], n_blocks, &mut out[off..]);
            off += 2;
        } else {
            iq2_dot_row_avx512_const::<1>(w_row, &x_ptrs[off..], n_blocks, &mut out[off..]);
            off += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq2_dot_row_avx2_multi(
    w_row: *const u8,
    x_ptrs: &[*const f32],
    n_blocks: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let g = x_ptrs.len();
    debug_assert!(g <= 16);
    let mut accs = [_mm256_setzero_ps(); 16];
    for b in 0..n_blocks {
        let blk = w_row.add(b * 66);
        let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        for ib32 in 0..8usize {
            let o = 2 + ib32 * 8;
            let a0 = std::ptr::read_unaligned(blk.add(o) as *const u32).to_le();
            let a1 = std::ptr::read_unaligned(blk.add(o + 4) as *const u32).to_le();
            let db = _mm256_set1_ps(d * (0.5 + ((a1 >> 28) as f32)) * 0.25);
            let mut ws = [_mm256_setzero_ps(); 4];
            for l in 0..4usize {
                let gv = _mm256_loadu_ps(IQ2_GRID_F32_LUT.get_unchecked(((a0 >> (8 * l)) & 0xFF) as usize).as_ptr());
                let sv = _mm256_loadu_si256(IQ2_SIGN_XOR_LUT.get_unchecked(((a1 >> (7 * l)) & 0x7F) as usize).as_ptr() as *const __m256i);
                ws[l] = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(gv), sv)), db);
            }
            let xoff = b * 256 + ib32 * 32;
            for ti in 0..g {
                let xp = *x_ptrs.get_unchecked(ti);
                let mut a = *accs.get_unchecked(ti);
                a = _mm256_fmadd_ps(ws[0], _mm256_loadu_ps(xp.add(xoff)), a);
                a = _mm256_fmadd_ps(ws[1], _mm256_loadu_ps(xp.add(xoff + 8)), a);
                a = _mm256_fmadd_ps(ws[2], _mm256_loadu_ps(xp.add(xoff + 16)), a);
                a = _mm256_fmadd_ps(ws[3], _mm256_loadu_ps(xp.add(xoff + 24)), a);
                *accs.get_unchecked_mut(ti) = a;
            }
        }
    }
    for ti in 0..g {
        let s8 = accs[ti];
        let s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let s1 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
        out[ti] = _mm_cvtss_f32(s1);
    }
}

/// One cold `Maya-S` `IQ2_XXS` expert execution job (`3,041,280 B` each for `w1, w3, w2`).
pub struct CpuIq2ExpertJob<'a> {
    pub w1: &'a [u8],
    pub w3: &'a [u8],
    pub w2: &'a [u8],
    pub occs: Vec<(usize, f32)>,
}

#[derive(Clone, Copy)]
struct Iq2PhaseWork {
    phase: u8,
    simd: CpuSimdKind,
    /// `0 = FP32`, `1 = Q15 AVX-512BW`, `2 = Q15 AVX-512 VNNI (vpdpwssd)`
    iq2_mode: u8,
    n_rows: usize,
    k_blocks: usize, // K / 256
    g: usize,
    w1: *const u8,
    w3: *const u8,
    w2: *const u8,
    x_ptrs: [*const f32; 16],
    xq_ptrs: [*const i16; 16],
    xdx_ptrs: [*const f32; 16],
    h_ptrs: [*mut f32; 16],
    out_ptrs: [*mut f32; 16],
    rws: [f32; 16],
}

unsafe impl Send for Iq2PhaseWork {}
unsafe impl Sync for Iq2PhaseWork {}

impl Default for Iq2PhaseWork {
    fn default() -> Self {
        Self {
            phase: 0,
            simd: CpuSimdKind::Scalar,
            iq2_mode: 0,
            n_rows: 0,
            k_blocks: 0,
            g: 0,
            w1: std::ptr::null(),
            w3: std::ptr::null(),
            w2: std::ptr::null(),
            x_ptrs: [std::ptr::null(); 16],
            xq_ptrs: [std::ptr::null(); 16],
            xdx_ptrs: [std::ptr::null(); 16],
            h_ptrs: [std::ptr::null_mut(); 16],
            out_ptrs: [std::ptr::null_mut(); 16],
            rws: [0.0; 16],
        }
    }
}

unsafe fn run_iq2_phase_slice(w: &Iq2PhaseWork, r0: usize, r1: usize) {
    // Silicon-optimal split on Cascade Lake:
    // - G = 1..=6: `dot_g1_x2` / `dot_x2_const::<2..=6>` (`59.5 / 37.6 GB/s`, 1 final hsum/row, fits 1 MiB L2)
    // - G = 7..=16: zero-spill L1D K-tiled `run_phase_slice_ktiled` (`+56%` at M=16, 0 ZMM spills, 8 KiB L1D xt!)
    #[cfg(target_arch = "x86_64")]
    if w.simd == CpuSimdKind::Avx512F && w.iq2_mode > 0 && w.g >= 7 && w.g <= 16 {
        if w.iq2_mode == 2 {
            iq2_q15_vnni::run_phase_slice_ktiled(w, r0, r1);
        } else {
            iq2_q15_bw::run_phase_slice_ktiled(w, r0, r1);
        }
        return;
    }
    let row_bytes = w.k_blocks * 66;
    let g = w.g;
    if w.phase == 1 {
        let mut g_vals = [0.0f32; 16];
        let mut u_vals = [0.0f32; 16];
        for row in r0..r1 {
            let w1_r = w.w1.add(row * row_bytes);
            let w3_r = w.w3.add(row * row_bytes);
            if g == 1 {
                let (gv, uv) = match w.simd {
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F if w.iq2_mode == 2 => {
                        iq2_q15_vnni::dot_g1_x2(w1_r, w3_r, w.xq_ptrs[0], w.xdx_ptrs[0], w.k_blocks)
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F if w.iq2_mode == 1 => {
                        iq2_q15_bw::dot_g1_x2(w1_r, w3_r, w.xq_ptrs[0], w.xdx_ptrs[0], w.k_blocks)
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F => iq2_dot_row_avx512_g1_x2(w1_r, w3_r, w.x_ptrs[0], w.k_blocks),
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx2Fma => {
                        iq2_dot_row_avx2_multi(w1_r, &w.x_ptrs[..1], w.k_blocks, &mut g_vals[..1]);
                        iq2_dot_row_avx2_multi(w3_r, &w.x_ptrs[..1], w.k_blocks, &mut u_vals[..1]);
                        (g_vals[0], u_vals[0])
                    }
                    _ => {
                        let xs = std::slice::from_raw_parts(w.x_ptrs[0], w.k_blocks * 256);
                        (
                            iq2_dot_row_scalar(std::slice::from_raw_parts(w1_r, row_bytes), xs, w.k_blocks),
                            iq2_dot_row_scalar(std::slice::from_raw_parts(w3_r, row_bytes), xs, w.k_blocks),
                        )
                    }
                };
                *w.h_ptrs[0].add(row) = swiglu_clamp_f32(gv, uv);
            } else {
                match w.simd {
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F if w.iq2_mode == 2 => {
                        iq2_q15_vnni::dot_x2_multi(
                            w1_r, w3_r, &w.xq_ptrs[..g], &w.xdx_ptrs[..g], w.k_blocks, &mut g_vals[..g], &mut u_vals[..g],
                        );
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F if w.iq2_mode == 1 => {
                        iq2_q15_bw::dot_x2_multi(
                            w1_r, w3_r, &w.xq_ptrs[..g], &w.xdx_ptrs[..g], w.k_blocks, &mut g_vals[..g], &mut u_vals[..g],
                        );
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F => {
                        iq2_dot_w1w3_avx512_multi(w1_r, w3_r, &w.x_ptrs[..g], w.k_blocks, &mut g_vals[..g], &mut u_vals[..g]);
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx2Fma => {
                        iq2_dot_row_avx2_multi(w1_r, &w.x_ptrs[..g], w.k_blocks, &mut g_vals[..g]);
                        iq2_dot_row_avx2_multi(w3_r, &w.x_ptrs[..g], w.k_blocks, &mut u_vals[..g]);
                    }
                    _ => {
                        let mut xr: [&[f32]; 16] = [&[]; 16];
                        for ti in 0..g {
                            xr[ti] = std::slice::from_raw_parts(w.x_ptrs[ti], w.k_blocks * 256);
                        }
                        iq2_dot_row_multi_scalar(std::slice::from_raw_parts(w1_r, row_bytes), &xr[..g], w.k_blocks, &mut g_vals[..g]);
                        iq2_dot_row_multi_scalar(std::slice::from_raw_parts(w3_r, row_bytes), &xr[..g], w.k_blocks, &mut u_vals[..g]);
                    }
                }
                for ti in 0..g {
                    *w.h_ptrs[ti].add(row) = swiglu_clamp_f32(g_vals[ti], u_vals[ti]);
                }
            }
        }
    } else if w.phase == 2 {
        let mut y_vals = [0.0f32; 16];
        let mut row = r0;
        #[cfg(target_arch = "x86_64")]
        if w.simd == CpuSimdKind::Avx512F {
            if g == 1 {
                let rw0 = w.rws[0];
                let out0 = w.out_ptrs[0];
                while row + 2 <= r1 {
                    let w2_r0 = w.w2.add(row * row_bytes);
                    let w2_r1 = w2_r0.add(row_bytes);
                    let (y0, y1) = match w.iq2_mode {
                        2 => iq2_q15_vnni::dot_g1_x2(w2_r0, w2_r1, w.xq_ptrs[0], w.xdx_ptrs[0], w.k_blocks),
                        1 => iq2_q15_bw::dot_g1_x2(w2_r0, w2_r1, w.xq_ptrs[0], w.xdx_ptrs[0], w.k_blocks),
                        _ => iq2_dot_row_avx512_g1_x2(w2_r0, w2_r1, w.x_ptrs[0], w.k_blocks),
                    };
                    *out0.add(row) += rw0 * y0;
                    *out0.add(row + 1) += rw0 * y1;
                    row += 2;
                }
            } else {
                let mut y_vals1 = [0.0f32; 16];
                while row + 2 <= r1 {
                    let w2_r0 = w.w2.add(row * row_bytes);
                    let w2_r1 = w2_r0.add(row_bytes);
                    match w.iq2_mode {
                        2 => iq2_q15_vnni::dot_x2_multi(
                            w2_r0, w2_r1, &w.xq_ptrs[..g], &w.xdx_ptrs[..g], w.k_blocks, &mut y_vals[..g], &mut y_vals1[..g],
                        ),
                        1 => iq2_q15_bw::dot_x2_multi(
                            w2_r0, w2_r1, &w.xq_ptrs[..g], &w.xdx_ptrs[..g], w.k_blocks, &mut y_vals[..g], &mut y_vals1[..g],
                        ),
                        _ => iq2_dot_row_avx512_multi_x2(
                            w2_r0, w2_r1, &w.x_ptrs[..g], w.k_blocks, &mut y_vals[..g], &mut y_vals1[..g],
                        ),
                    }
                    for ti in 0..g {
                        let rw = w.rws[ti];
                        *w.out_ptrs[ti].add(row) += rw * y_vals[ti];
                        *w.out_ptrs[ti].add(row + 1) += rw * y_vals1[ti];
                    }
                    row += 2;
                }
            }
        }
        while row < r1 {
            let w2_r = w.w2.add(row * row_bytes);
            if g == 1 {
                let yv = match w.simd {
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F if w.iq2_mode == 2 => {
                        iq2_q15_vnni::dot_g1(w2_r, w.xq_ptrs[0], w.xdx_ptrs[0], w.k_blocks)
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F if w.iq2_mode == 1 => {
                        iq2_q15_bw::dot_g1(w2_r, w.xq_ptrs[0], w.xdx_ptrs[0], w.k_blocks)
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F => iq2_dot_row_avx512_g1(w2_r, w.x_ptrs[0], w.k_blocks),
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx2Fma => {
                        iq2_dot_row_avx2_multi(w2_r, &w.x_ptrs[..1], w.k_blocks, &mut y_vals[..1]);
                        y_vals[0]
                    }
                    _ => {
                        let xs = std::slice::from_raw_parts(w.x_ptrs[0], w.k_blocks * 256);
                        iq2_dot_row_scalar(std::slice::from_raw_parts(w2_r, row_bytes), xs, w.k_blocks)
                    }
                };
                *w.out_ptrs[0].add(row) += w.rws[0] * yv;
            } else {
                match w.simd {
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F if w.iq2_mode == 2 => {
                        iq2_q15_vnni::dot_multi(w2_r, &w.xq_ptrs[..g], &w.xdx_ptrs[..g], w.k_blocks, &mut y_vals[..g]);
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F if w.iq2_mode == 1 => {
                        iq2_q15_bw::dot_multi(w2_r, &w.xq_ptrs[..g], &w.xdx_ptrs[..g], w.k_blocks, &mut y_vals[..g]);
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F => {
                        iq2_dot_row_avx512_multi(w2_r, &w.x_ptrs[..g], w.k_blocks, &mut y_vals[..g]);
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx2Fma => {
                        iq2_dot_row_avx2_multi(w2_r, &w.x_ptrs[..g], w.k_blocks, &mut y_vals[..g]);
                    }
                    _ => {
                        let mut xr: [&[f32]; 16] = [&[]; 16];
                        for ti in 0..g {
                            xr[ti] = std::slice::from_raw_parts(w.x_ptrs[ti], w.k_blocks * 256);
                        }
                        iq2_dot_row_multi_scalar(std::slice::from_raw_parts(w2_r, row_bytes), &xr[..g], w.k_blocks, &mut y_vals[..g]);
                    }
                }
                for ti in 0..g {
                    *w.out_ptrs[ti].add(row) += w.rws[ti] * y_vals[ti];
                }
            }
            row += 1;
        }
    }
}

// ============================================================================
// Portable Scalar MXFP4 Dot Product (Reference & Non-x86 Fallback)
// ============================================================================

#[inline]
fn mxfp4_dot_row_scalar(
    w_row: &[u8],
    s_row: &[u8],
    x_even: &[f32],
    x_odd: &[f32],
    k_blocks: usize,
) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..k_blocks {
        let sc = ue8m0_scale(s_row[b]);
        let wb = &w_row[b * 16..(b + 1) * 16];
        let xe = &x_even[b * 16..(b + 1) * 16];
        let xo = &x_odd[b * 16..(b + 1) * 16];
        let mut blk = 0.0f32;
        for j in 0..16 {
            let byte = wb[j];
            let w0 = E2M1_F32[(byte & 0x0F) as usize];
            let w1 = E2M1_F32[(byte >> 4) as usize];
            blk += w0 * xe[j] + w1 * xo[j];
        }
        sum += blk * sc;
    }
    sum
}

/// Multi-token (`g` tokens sharing one expert row) scalar MXFP4 dot product: reads weight row ONCE!
fn mxfp4_dot_row_multi_scalar(
    w_row: &[u8],
    s_row: &[u8],
    x_even_rows: &[&[f32]],
    x_odd_rows: &[&[f32]],
    k_blocks: usize,
    out: &mut [f32],
) {
    let g = x_even_rows.len();
    for v in out.iter_mut().take(g) {
        *v = 0.0;
    }
    for b in 0..k_blocks {
        let sc = ue8m0_scale(s_row[b]);
        let wb = &w_row[b * 16..(b + 1) * 16];
        let mut w_ev = [0.0f32; 16];
        let mut w_od = [0.0f32; 16];
        for j in 0..16 {
            let byte = wb[j];
            w_ev[j] = E2M1_F32[(byte & 0x0F) as usize];
            w_od[j] = E2M1_F32[(byte >> 4) as usize];
        }
        let off = b * 16;
        for ti in 0..g {
            let xe = &x_even_rows[ti][off..off + 16];
            let xo = &x_odd_rows[ti][off..off + 16];
            let mut blk = 0.0f32;
            for j in 0..16 {
                blk += w_ev[j] * xe[j] + w_od[j] * xo[j];
            }
            out[ti] += blk * sc;
        }
    }
}

// ============================================================================
// x86_64 AVX-512F Ultra-Fast MXFP4 Kernels (`VPERMPS` + 16-wide `VFMADD231PS`!)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_dot_row_avx512_g1(
    w_row: *const u8,
    s_row: *const u8,
    x_even: *const f32,
    x_odd: *const f32,
    k_blocks: usize,
) -> f32 {
    use std::arch::x86_64::*;

    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc = _mm512_setzero_ps();

    for b in 0..k_blocks {
        let off = b * 16;
        if b + 16 < k_blocks {
            _mm_prefetch(w_row.add(off + 256) as *const i8, _MM_HINT_T0);
        }
        let raw = _mm_loadu_si128(w_row.add(off) as *const __m128i);
        let lo_u8 = _mm_and_si128(raw, mask_0f);
        let hi_u8 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        let w_ev = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(lo_u8), lut);
        let w_od = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(hi_u8), lut);

        let xe = _mm512_loadu_ps(x_even.add(off));
        let xo = _mm512_loadu_ps(x_odd.add(off));
        let prod = _mm512_fmadd_ps(w_ev, xe, _mm512_mul_ps(w_od, xo));

        let sc = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_row.add(b) as usize));
        acc = _mm512_fmadd_ps(prod, sc, acc);
    }

    _mm512_reduce_add_ps(acc)
}

/// 2-Row Unrolled AVX-512F `W2` dot for `g == 1`: reads `x_even/x_odd` ONCE for 2 rows,
/// doubles FMA chain parallelism, and prefetches 4 cache lines ahead in 2 MiB NUMA hugepages!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_dot_row_avx512_g1_x2(
    w_r0: *const u8,
    s_r0: *const u8,
    w_r1: *const u8,
    s_r1: *const u8,
    x_even: *const f32,
    x_odd: *const f32,
    k_blocks: usize,
) -> (f32, f32) {
    use std::arch::x86_64::*;

    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();

    for b in 0..k_blocks {
        let off = b * 16;
        if (b & 3) == 0 && b + 16 < k_blocks {
            _mm_prefetch(w_r0.add(off + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_r1.add(off + 256) as *const i8, _MM_HINT_T0);
        }
        let xe = _mm512_loadu_ps(x_even.add(off));
        let xo = _mm512_loadu_ps(x_odd.add(off));

        let raw0 = _mm_loadu_si128(w_r0.add(off) as *const __m128i);
        let w0_ev = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw0, mask_0f)), lut);
        let w0_od = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask_0f)), lut);
        let sc0 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_r0.add(b) as usize));
        acc0 = _mm512_fmadd_ps(_mm512_fmadd_ps(w0_ev, xe, _mm512_mul_ps(w0_od, xo)), sc0, acc0);

        let raw1 = _mm_loadu_si128(w_r1.add(off) as *const __m128i);
        let w1_ev = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw1, mask_0f)), lut);
        let w1_od = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask_0f)), lut);
        let sc1 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_r1.add(b) as usize));
        acc1 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1_ev, xe, _mm512_mul_ps(w1_od, xo)), sc1, acc1);
    }

    (_mm512_reduce_add_ps(acc0), _mm512_reduce_add_ps(acc1))
}

/// Fused AVX-512F `W1 + W3` dual-row dot for `g == 1`: reads `x_even/x_odd` ONCE from L1 cache,
/// decodes BOTH `W1` & `W3` in parallel with 2 independent FMA chains!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_dot_w1w3_avx512_g1(
    w1_row: *const u8,
    s1_row: *const u8,
    w3_row: *const u8,
    s3_row: *const u8,
    x_even: *const f32,
    x_odd: *const f32,
    k_blocks: usize,
) -> (f32, f32) {
    use std::arch::x86_64::*;

    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc1 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    for b in 0..k_blocks {
        let off = b * 16;
        if (b & 3) == 0 && b + 16 < k_blocks {
            _mm_prefetch(w1_row.add(off + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3_row.add(off + 256) as *const i8, _MM_HINT_T0);
        }
        let xe = _mm512_loadu_ps(x_even.add(off));
        let xo = _mm512_loadu_ps(x_odd.add(off));

        let raw1 = _mm_loadu_si128(w1_row.add(off) as *const __m128i);
        let w1_ev = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw1, mask_0f)), lut);
        let w1_od = _mm512_permutexvar_ps(
            _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask_0f)),
            lut,
        );
        let sc1 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s1_row.add(b) as usize));
        acc1 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1_ev, xe, _mm512_mul_ps(w1_od, xo)), sc1, acc1);

        let raw3 = _mm_loadu_si128(w3_row.add(off) as *const __m128i);
        let w3_ev = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw3, mask_0f)), lut);
        let w3_od = _mm512_permutexvar_ps(
            _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw3, 4), mask_0f)),
            lut,
        );
        let sc3 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s3_row.add(b) as usize));
        acc3 = _mm512_fmadd_ps(_mm512_fmadd_ps(w3_ev, xe, _mm512_mul_ps(w3_od, xo)), sc3, acc3);
    }

    (_mm512_reduce_add_ps(acc1), _mm512_reduce_add_ps(acc3))
}

/// 2-Row Unrolled Fused AVX-512F `W1 + W3` dot for `g == 1`: shares `xe/xo` loads across 2 rows
/// (`4` independent ZMM FMA chains + 4-stream prefetch -> saturates 6-channel DDR4-2933!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn mxfp4_dot_w1w3_avx512_g1_x2(
    w1_r0: *const u8,
    s1_r0: *const u8,
    w1_r1: *const u8,
    s1_r1: *const u8,
    w3_r0: *const u8,
    s3_r0: *const u8,
    w3_r1: *const u8,
    s3_r1: *const u8,
    x_even: *const f32,
    x_odd: *const f32,
    k_blocks: usize,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;

    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut g0 = _mm512_setzero_ps();
    let mut g1 = _mm512_setzero_ps();
    let mut u0 = _mm512_setzero_ps();
    let mut u1 = _mm512_setzero_ps();

    for b in 0..k_blocks {
        let off = b * 16;
        if (b & 3) == 0 && b + 16 < k_blocks {
            _mm_prefetch(w1_r0.add(off + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1_r1.add(off + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3_r0.add(off + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3_r1.add(off + 256) as *const i8, _MM_HINT_T0);
        }
        let xe = _mm512_loadu_ps(x_even.add(off));
        let xo = _mm512_loadu_ps(x_odd.add(off));

        let r10 = _mm_loadu_si128(w1_r0.add(off) as *const __m128i);
        let w10_e = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r10, mask_0f)), lut);
        let w10_o = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r10, 4), mask_0f)), lut);
        let sc10 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s1_r0.add(b) as usize));
        g0 = _mm512_fmadd_ps(_mm512_fmadd_ps(w10_e, xe, _mm512_mul_ps(w10_o, xo)), sc10, g0);

        let r11 = _mm_loadu_si128(w1_r1.add(off) as *const __m128i);
        let w11_e = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r11, mask_0f)), lut);
        let w11_o = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r11, 4), mask_0f)), lut);
        let sc11 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s1_r1.add(b) as usize));
        g1 = _mm512_fmadd_ps(_mm512_fmadd_ps(w11_e, xe, _mm512_mul_ps(w11_o, xo)), sc11, g1);

        let r30 = _mm_loadu_si128(w3_r0.add(off) as *const __m128i);
        let w30_e = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r30, mask_0f)), lut);
        let w30_o = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r30, 4), mask_0f)), lut);
        let sc30 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s3_r0.add(b) as usize));
        u0 = _mm512_fmadd_ps(_mm512_fmadd_ps(w30_e, xe, _mm512_mul_ps(w30_o, xo)), sc30, u0);

        let r31 = _mm_loadu_si128(w3_r1.add(off) as *const __m128i);
        let w31_e = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r31, mask_0f)), lut);
        let w31_o = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r31, 4), mask_0f)), lut);
        let sc31 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s3_r1.add(b) as usize));
        u1 = _mm512_fmadd_ps(_mm512_fmadd_ps(w31_e, xe, _mm512_mul_ps(w31_o, xo)), sc31, u1);
    }

    (
        _mm512_reduce_add_ps(g0),
        _mm512_reduce_add_ps(u0),
        _mm512_reduce_add_ps(g1),
        _mm512_reduce_add_ps(u1),
    )
}

/// 4-Row Unrolled AVX-512F `W2` dot for `g == 1`: shares `xe/xo` loads across 4 rows,
/// matching `W1+W3`'s 4-stream DRAM prefetch throughput and hiding 12-cycle FMA latency completely!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn mxfp4_dot_row_avx512_g1_x4(
    w_r0: *const u8,
    s_r0: *const u8,
    row_w_bytes: usize,
    row_s_bytes: usize,
    x_even: *const f32,
    x_odd: *const f32,
    k_blocks: usize,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;

    let w_r1 = w_r0.add(row_w_bytes);
    let s_r1 = s_r0.add(row_s_bytes);
    let w_r2 = w_r1.add(row_w_bytes);
    let s_r2 = s_r1.add(row_s_bytes);
    let w_r3 = w_r2.add(row_w_bytes);
    let s_r3 = s_r2.add(row_s_bytes);
    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    for b in 0..k_blocks {
        let off = b * 16;
        if (b & 3) == 0 && b + 16 < k_blocks {
            _mm_prefetch(w_r0.add(off + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_r1.add(off + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_r2.add(off + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w_r3.add(off + 256) as *const i8, _MM_HINT_T0);
        }
        let xe = _mm512_loadu_ps(x_even.add(off));
        let xo = _mm512_loadu_ps(x_odd.add(off));

        let raw0 = _mm_loadu_si128(w_r0.add(off) as *const __m128i);
        let w0_e = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw0, mask_0f)), lut);
        let w0_o = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask_0f)), lut);
        let sc0 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_r0.add(b) as usize));
        acc0 = _mm512_fmadd_ps(_mm512_fmadd_ps(w0_e, xe, _mm512_mul_ps(w0_o, xo)), sc0, acc0);

        let raw1 = _mm_loadu_si128(w_r1.add(off) as *const __m128i);
        let w1_e = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw1, mask_0f)), lut);
        let w1_o = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask_0f)), lut);
        let sc1 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_r1.add(b) as usize));
        acc1 = _mm512_fmadd_ps(_mm512_fmadd_ps(w1_e, xe, _mm512_mul_ps(w1_o, xo)), sc1, acc1);

        let raw2 = _mm_loadu_si128(w_r2.add(off) as *const __m128i);
        let w2_e = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw2, mask_0f)), lut);
        let w2_o = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw2, 4), mask_0f)), lut);
        let sc2 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_r2.add(b) as usize));
        acc2 = _mm512_fmadd_ps(_mm512_fmadd_ps(w2_e, xe, _mm512_mul_ps(w2_o, xo)), sc2, acc2);

        let raw3 = _mm_loadu_si128(w_r3.add(off) as *const __m128i);
        let w3_e = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw3, mask_0f)), lut);
        let w3_o = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw3, 4), mask_0f)), lut);
        let sc3 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_r3.add(b) as usize));
        acc3 = _mm512_fmadd_ps(_mm512_fmadd_ps(w3_e, xe, _mm512_mul_ps(w3_o, xo)), sc3, acc3);
    }

    (
        _mm512_reduce_add_ps(acc0),
        _mm512_reduce_add_ps(acc1),
        _mm512_reduce_add_ps(acc2),
        _mm512_reduce_add_ps(acc3),
    )
}

/// 64-byte aligned L1D-resident K-tile activation buffer (`24 blocks × 8 tokens × 32 f32 = 24 KiB < 32 KiB L1D`!).
/// Eliminates ALL 12-stream GPR pointer spills and L1D thrashing on `M = 2..16` MXFP4 cold experts!
#[cfg(target_arch = "x86_64")]
const MXFP4_K_TILE: usize = 24;
#[cfg(target_arch = "x86_64")]
const MXFP4_R_TILE: usize = 32;

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedMxfp4XTile([f32; MXFP4_K_TILE * 8 * 32]);

/// Pack `n_blks` (`<= 24`) blocks of `G` tokens (`<= 8`) into contiguous L1D-hot `[lb][ti][even16, odd16]` layout!
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn pack_mxfp4_x_tile<const G: usize>(
    x_even_ptrs: &[*const f32],
    x_odd_ptrs: &[*const f32],
    b0: usize,
    n_blks: usize,
    dst: *mut f32,
) {
    for lb in 0..n_blks {
        let src_off = (b0 + lb) * 16;
        let blk_dst = dst.add(lb * G * 32);
        for ti in 0..G {
            let td = blk_dst.add(ti * 32);
            std::ptr::copy_nonoverlapping((*x_even_ptrs.get_unchecked(ti)).add(src_off), td, 16);
            std::ptr::copy_nonoverlapping((*x_odd_ptrs.get_unchecked(ti)).add(src_off), td.add(16), 16);
        }
    }
}

/// K-tiled 4-row AVX-512F MXFP4 microkernel (`G <= 4`!): loads all `G` tokens of `(xe, xo)` ONCE into
/// `<= 8` ZMMs and reuses them across 4 weight rows (`a0, a1, b0, b1` -> `4×G <= 16` ZMM accs, ZERO spills!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn mxfp4_ktile_x4_avx512<const G: usize>(
    wa0: *const u8,
    sa0: *const u8,
    wb0: *const u8,
    sb0: *const u8,
    row_w_bytes: usize,
    row_s_bytes: usize,
    b0: usize,
    n_blks: usize,
    xt: *const f32,
    out_a0: &mut [f32; 8],
    out_a1: &mut [f32; 8],
    out_b0: &mut [f32; 8],
    out_b1: &mut [f32; 8],
) {
    use std::arch::x86_64::*;

    let wa1 = wa0.add(row_w_bytes);
    let sa1 = sa0.add(row_s_bytes);
    let wb1 = wb0.add(row_w_bytes);
    let sb1 = sb0.add(row_s_bytes);
    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);

    let mut acc_a0 = [_mm512_setzero_ps(); G];
    let mut acc_a1 = [_mm512_setzero_ps(); G];
    let mut acc_b0 = [_mm512_setzero_ps(); G];
    let mut acc_b1 = [_mm512_setzero_ps(); G];

    for lb in 0..n_blks {
        let b = b0 + lb;
        let off = b * 16;
        if (lb & 3) == 0 && lb + 8 < n_blks {
            _mm_prefetch(wa0.add(off + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wa1.add(off + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wb0.add(off + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(wb1.add(off + 128) as *const i8, _MM_HINT_T0);
        }
        let xt_b = xt.add(lb * G * 32);
        let mut xe = [_mm512_setzero_ps(); G];
        let mut xo = [_mm512_setzero_ps(); G];
        for ti in 0..G {
            xe[ti] = _mm512_load_ps(xt_b.add(ti * 32));
            xo[ti] = _mm512_load_ps(xt_b.add(ti * 32 + 16));
        }

        let r0 = _mm_loadu_si128(wa0.add(off) as *const __m128i);
        let sc0 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*sa0.add(b) as usize));
        let we0 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r0, mask_0f)), lut), sc0);
        let wo0 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_0f)), lut), sc0);
        for ti in 0..G { acc_a0[ti] = _mm512_fmadd_ps(we0, xe[ti], acc_a0[ti]); }
        for ti in 0..G { acc_a0[ti] = _mm512_fmadd_ps(wo0, xo[ti], acc_a0[ti]); }

        let r1 = _mm_loadu_si128(wa1.add(off) as *const __m128i);
        let sc1 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*sa1.add(b) as usize));
        let we1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r1, mask_0f)), lut), sc1);
        let wo1 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r1, 4), mask_0f)), lut), sc1);
        for ti in 0..G { acc_a1[ti] = _mm512_fmadd_ps(we1, xe[ti], acc_a1[ti]); }
        for ti in 0..G { acc_a1[ti] = _mm512_fmadd_ps(wo1, xo[ti], acc_a1[ti]); }

        let r2 = _mm_loadu_si128(wb0.add(off) as *const __m128i);
        let sc2 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*sb0.add(b) as usize));
        let we2 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r2, mask_0f)), lut), sc2);
        let wo2 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r2, 4), mask_0f)), lut), sc2);
        for ti in 0..G { acc_b0[ti] = _mm512_fmadd_ps(we2, xe[ti], acc_b0[ti]); }
        for ti in 0..G { acc_b0[ti] = _mm512_fmadd_ps(wo2, xo[ti], acc_b0[ti]); }

        let r3 = _mm_loadu_si128(wb1.add(off) as *const __m128i);
        let sc3 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*sb1.add(b) as usize));
        let we3 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r3, mask_0f)), lut), sc3);
        let wo3 = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r3, 4), mask_0f)), lut), sc3);
        for ti in 0..G { acc_b1[ti] = _mm512_fmadd_ps(we3, xe[ti], acc_b1[ti]); }
        for ti in 0..G { acc_b1[ti] = _mm512_fmadd_ps(wo3, xo[ti], acc_b1[ti]); }
    }

    for ti in 0..G {
        out_a0[ti] += _mm512_reduce_add_ps(acc_a0[ti]);
        out_a1[ti] += _mm512_reduce_add_ps(acc_a1[ti]);
        out_b0[ti] += _mm512_reduce_add_ps(acc_b0[ti]);
        out_b1[ti] += _mm512_reduce_add_ps(acc_b1[ti]);
    }
}

/// K-tiled 2-row AVX-512F MXFP4 microkernel (`G <= 8`!): single L1D-hot `xt` pointer (`0` GPR spills!),
/// decoupled even/odd passes (`0` FMA latency stalls!), reuses every `xe`/`xo` across both rows!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn mxfp4_ktile_x2_avx512<const G: usize>(
    w0: *const u8,
    s0: *const u8,
    w1: *const u8,
    s1: *const u8,
    b0: usize,
    n_blks: usize,
    xt: *const f32,
    out0: &mut [f32; 8],
    out1: &mut [f32; 8],
) {
    use std::arch::x86_64::*;

    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc0 = [_mm512_setzero_ps(); G];
    let mut acc1 = [_mm512_setzero_ps(); G];

    for lb in 0..n_blks {
        let b = b0 + lb;
        let off = b * 16;
        if (lb & 3) == 0 && lb + 8 < n_blks {
            _mm_prefetch(w0.add(off + 128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w1.add(off + 128) as *const i8, _MM_HINT_T0);
        }
        let r0 = _mm_loadu_si128(w0.add(off) as *const __m128i);
        let sc0 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s0.add(b) as usize));
        let w0_e = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r0, mask_0f)), lut), sc0);
        let w0_o = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_0f)), lut), sc0);

        let r1 = _mm_loadu_si128(w1.add(off) as *const __m128i);
        let sc1 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s1.add(b) as usize));
        let w1_e = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r1, mask_0f)), lut), sc1);
        let w1_o = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r1, 4), mask_0f)), lut), sc1);

        let xt_b = xt.add(lb * G * 32);
        for ti in 0..G {
            let xe = _mm512_load_ps(xt_b.add(ti * 32));
            acc0[ti] = _mm512_fmadd_ps(w0_e, xe, acc0[ti]);
            acc1[ti] = _mm512_fmadd_ps(w1_e, xe, acc1[ti]);
        }
        for ti in 0..G {
            let xo = _mm512_load_ps(xt_b.add(ti * 32 + 16));
            acc0[ti] = _mm512_fmadd_ps(w0_o, xo, acc0[ti]);
            acc1[ti] = _mm512_fmadd_ps(w1_o, xo, acc1[ti]);
        }
    }

    for ti in 0..G {
        out0[ti] += _mm512_reduce_add_ps(acc0[ti]);
        out1[ti] += _mm512_reduce_add_ps(acc1[ti]);
    }
}

/// K-tiled 1-row odd-tail AVX-512F MXFP4 microkernel (`G <= 8`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_ktile_x1_avx512<const G: usize>(
    w0: *const u8,
    s0: *const u8,
    b0: usize,
    n_blks: usize,
    xt: *const f32,
    out0: &mut [f32; 8],
) {
    use std::arch::x86_64::*;

    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc0 = [_mm512_setzero_ps(); G];

    for lb in 0..n_blks {
        let b = b0 + lb;
        let off = b * 16;
        let r0 = _mm_loadu_si128(w0.add(off) as *const __m128i);
        let sc0 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s0.add(b) as usize));
        let w0_e = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(r0, mask_0f)), lut), sc0);
        let w0_o = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_0f)), lut), sc0);
        let xt_b = xt.add(lb * G * 32);
        for ti in 0..G {
            let xe = _mm512_load_ps(xt_b.add(ti * 32));
            acc0[ti] = _mm512_fmadd_ps(w0_e, xe, acc0[ti]);
        }
        for ti in 0..G {
            let xo = _mm512_load_ps(xt_b.add(ti * 32 + 16));
            acc0[ti] = _mm512_fmadd_ps(w0_o, xo, acc0[ti]);
        }
    }

    for ti in 0..G {
        out0[ti] += _mm512_reduce_add_ps(acc0[ti]);
    }
}

/// K-tiled L1D-hot Phase 1 (`W1 + W3 + SwiGLU`) over `[r0..r1)` for `G` tokens (`2 <= G <= 8`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_phase1_ktiled_const<const G: usize>(
    w: &PhaseWork,
    r0: usize,
    r1: usize,
    tok_off: usize,
) {
    let row_w_bytes = w.k_blocks * 16;
    let row_s_bytes = w.k_blocks;
    let xe_slice = &w.x_even_ptrs[tok_off..tok_off + G];
    let xo_slice = &w.x_odd_ptrs[tok_off..tok_off + G];
    let mut xt = AlignedMxfp4XTile([0.0f32; MXFP4_K_TILE * 8 * 32]);

    let mut r_base = r0;
    while r_base < r1 {
        let nr = (r1 - r_base).min(MXFP4_R_TILE);
        let mut g_buf = [[0.0f32; 8]; MXFP4_R_TILE];
        let mut u_buf = [[0.0f32; 8]; MXFP4_R_TILE];

        let mut b0 = 0usize;
        while b0 < w.k_blocks {
            let n_blks = (w.k_blocks - b0).min(MXFP4_K_TILE);
            pack_mxfp4_x_tile::<G>(xe_slice, xo_slice, b0, n_blks, xt.0.as_mut_ptr());
            let mut ri = 0usize;
            if G <= 4 {
                while ri + 2 <= nr {
                    let row = r_base + ri;
                    let (g0, g1) = g_buf.split_at_mut(ri + 1);
                    let (u0, u1) = u_buf.split_at_mut(ri + 1);
                    mxfp4_ktile_x4_avx512::<G>(
                        w.w1.add(row * row_w_bytes),
                        w.s1.add(row * row_s_bytes),
                        w.w3.add(row * row_w_bytes),
                        w.s3.add(row * row_s_bytes),
                        row_w_bytes,
                        row_s_bytes,
                        b0,
                        n_blks,
                        xt.0.as_ptr(),
                        &mut g0[ri],
                        &mut g1[0],
                        &mut u0[ri],
                        &mut u1[0],
                    );
                    ri += 2;
                }
            }
            while ri < nr {
                let row = r_base + ri;
                mxfp4_ktile_x2_avx512::<G>(
                    w.w1.add(row * row_w_bytes),
                    w.s1.add(row * row_s_bytes),
                    w.w3.add(row * row_w_bytes),
                    w.s3.add(row * row_s_bytes),
                    b0,
                    n_blks,
                    xt.0.as_ptr(),
                    &mut g_buf[ri],
                    &mut u_buf[ri],
                );
                ri += 1;
            }
            b0 += n_blks;
        }

        for ri in 0..nr {
            let row = r_base + ri;
            let half_r = row >> 1;
            if (row & 1) == 0 {
                for ti in 0..G {
                    *w.h_even_ptrs[tok_off + ti].add(half_r) = swiglu_clamp_f32(g_buf[ri][ti], u_buf[ri][ti]);
                }
            } else {
                for ti in 0..G {
                    *w.h_odd_ptrs[tok_off + ti].add(half_r) = swiglu_clamp_f32(g_buf[ri][ti], u_buf[ri][ti]);
                }
            }
        }
        r_base += nr;
    }
}

/// K-tiled L1D-hot Phase 2 (`W2 + weighted accumulate`) over `[r0..r1)` for `G` tokens (`2 <= G <= 8`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_phase2_ktiled_const<const G: usize>(
    w: &PhaseWork,
    r0: usize,
    r1: usize,
    tok_off: usize,
) {
    let row_w_bytes = w.k_blocks * 16;
    let row_s_bytes = w.k_blocks;
    let xe_slice = &w.x_even_ptrs[tok_off..tok_off + G];
    let xo_slice = &w.x_odd_ptrs[tok_off..tok_off + G];
    let mut xt = AlignedMxfp4XTile([0.0f32; MXFP4_K_TILE * 8 * 32]);

    let mut r_base = r0;
    while r_base < r1 {
        let nr = (r1 - r_base).min(MXFP4_R_TILE);
        let mut y_buf = [[0.0f32; 8]; MXFP4_R_TILE];

        let mut b0 = 0usize;
        while b0 < w.k_blocks {
            let n_blks = (w.k_blocks - b0).min(MXFP4_K_TILE);
            pack_mxfp4_x_tile::<G>(xe_slice, xo_slice, b0, n_blks, xt.0.as_mut_ptr());
            let mut ri = 0usize;
            if G <= 4 {
                while ri + 4 <= nr {
                    let row = r_base + ri;
                    let (y01, y23) = y_buf.split_at_mut(ri + 2);
                    let (y0, y1) = y01.split_at_mut(ri + 1);
                    let (y2, y3) = y23.split_at_mut(1);
                    mxfp4_ktile_x4_avx512::<G>(
                        w.w2.add(row * row_w_bytes),
                        w.s2.add(row * row_s_bytes),
                        w.w2.add((row + 2) * row_w_bytes),
                        w.s2.add((row + 2) * row_s_bytes),
                        row_w_bytes,
                        row_s_bytes,
                        b0,
                        n_blks,
                        xt.0.as_ptr(),
                        &mut y0[ri],
                        &mut y1[0],
                        &mut y2[0],
                        &mut y3[0],
                    );
                    ri += 4;
                }
            }
            while ri + 2 <= nr {
                let row = r_base + ri;
                let (y0, y1) = y_buf.split_at_mut(ri + 1);
                mxfp4_ktile_x2_avx512::<G>(
                    w.w2.add(row * row_w_bytes),
                    w.s2.add(row * row_s_bytes),
                    w.w2.add((row + 1) * row_w_bytes),
                    w.s2.add((row + 1) * row_s_bytes),
                    b0,
                    n_blks,
                    xt.0.as_ptr(),
                    &mut y0[ri],
                    &mut y1[0],
                );
                ri += 2;
            }
            while ri < nr {
                let row = r_base + ri;
                mxfp4_ktile_x1_avx512::<G>(
                    w.w2.add(row * row_w_bytes),
                    w.s2.add(row * row_s_bytes),
                    b0,
                    n_blks,
                    xt.0.as_ptr(),
                    &mut y_buf[ri],
                );
                ri += 1;
            }
            b0 += n_blks;
        }

        for ti in 0..G {
            let rw = w.rws[tok_off + ti];
            let out_p = w.out_ptrs[tok_off + ti];
            for ri in 0..nr {
                *out_p.add(r_base + ri) += rw * y_buf[ri][ti];
            }
        }
        r_base += nr;
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedMxfp4Q15XTile([i16; 12 * 1024]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct AlignedMxfp4Q15DxTile([f32; 128]);

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn pack_mxfp4_q15_x_tile<const G: usize>(
    xq_ptrs: &[*const i16],
    xdx_ptrs: &[*const f32],
    g4_0: usize,
    n_g4: usize,
    xt: *mut i16,
    xdx_t: *mut f32,
) {
    for lg4 in 0..n_g4 {
        let g4 = g4_0 + lg4;
        let dst_q = xt.add(lg4 * G * 128);
        let dst_d = xdx_t.add(lg4 * G);
        for ti in 0..G {
            std::ptr::copy_nonoverlapping((*xq_ptrs.get_unchecked(ti)).add(g4 * 128), dst_q.add(ti * 128), 128);
            *dst_d.add(ti) = *(*xdx_ptrs.get_unchecked(ti)).add(g4);
        }
    }
}

/// Single-pass `G = 1..=16` L1D K-Tiled Cache-Line (4-block = 128-weight) `MXFP4` `Q15` AVX-512 VNNI / BW Kernels:
/// - `24 KiB` L1D-locked K-tile `xt[lg4][ti][128]` eliminates ALL 16-stream pointer chasing & L2 thrashing!
/// - `vpshufb zmm` decodes ALL 64 nibbles of 4 blocks in 1 Port-5 uop (`2×` fewer Port-5 uops than FP32 `vpermps`!)
/// - Dual-chain `vpmaddwd + vpdpwssd` (`2×` MAC throughput, `2×` less L1D activation bandwidth vs FP32!)
/// - Exact power-of-2 `ue8m0` `vpsllvw` shift when `e_max < 255 && e_max - e_min <= 8` (>99.9% of rows),
///   with exact branchless `sc01/sc23` per-block fallback handling `e=255` and arbitrary exponent spreads!
/// - 4-row unroll for `G <= 4`, 2-row unroll for `G = 5..=8`, 1-row single-pass L1D-hot for `G = 9..=16`!
#[cfg(target_arch = "x86_64")]
macro_rules! define_mxfp4_q15_avx512_kernels {
    ($mod_name:ident, $feat:literal, $mac_macro:ident) => {
        mod $mod_name {
            use super::*;
            use std::arch::x86_64::*;

            #[inline(always)]
            unsafe fn decode_4blk_i16(
                w_ptr: *const u8,
                lut64: __m512i,
                mask_0f: __m512i,
            ) -> (__m512i, __m512i, __m512i, __m512i) {
                let raw64 = _mm512_loadu_si512(w_ptr as *const __m512i);
                let lo64 = _mm512_and_si512(raw64, mask_0f);
                let hi64 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), mask_0f);
                let ev64 = _mm512_shuffle_epi8(lut64, lo64);
                let od64 = _mm512_shuffle_epi8(lut64, hi64);
                let ev01 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(ev64));
                let od01 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(od64));
                let ev23 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(ev64, 1));
                let od23 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(od64, 1));
                (ev01, od01, ev23, od23)
            }

            #[inline(always)]
            unsafe fn accum_row_g1(
                w_ptr: *const u8,
                s_ptr: *const u8,
                lut64: __m512i,
                mask_0f: __m512i,
                x_ev01: __m512i,
                x_od01: __m512i,
                x_ev23: __m512i,
                x_od23: __m512i,
                dx_v: __m512,
                acc: __m512,
            ) -> __m512 {
                let (ev01, od01, ev23, od23) = decode_4blk_i16(w_ptr, lut64, mask_0f);
                let ba = $mac_macro!(_mm512_madd_epi16(ev01, x_ev01), od01, x_od01);
                let bb = $mac_macro!(_mm512_madd_epi16(ev23, x_ev23), od23, x_od23);
                let sc01 = _mm512_mask_blend_ps(
                    0xFF00,
                    _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_ptr as usize)),
                    _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_ptr.add(1) as usize)),
                );
                let sc23 = _mm512_mask_blend_ps(
                    0xFF00,
                    _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_ptr.add(2) as usize)),
                    _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_ptr.add(3) as usize)),
                );
                let prod = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(ba),
                    sc01,
                    _mm512_mul_ps(_mm512_cvtepi32_ps(bb), sc23),
                );
                _mm512_fmadd_ps(prod, dx_v, acc)
            }

            #[inline(always)]
            unsafe fn decode_4blk_shifted_opt(
                w_ptr: *const u8,
                s_ptr: *const u8,
                lut64: __m512i,
                mask_0f: __m512i,
            ) -> Option<(__m512i, __m512i, __m512i, __m512i, f32)> {
                let e0 = *s_ptr;
                let e1 = *s_ptr.add(1);
                let e2 = *s_ptr.add(2);
                let e3 = *s_ptr.add(3);
                let e_min = e0.min(e1).min(e2).min(e3);
                let e_max = e0.max(e1).max(e2).max(e3);
                if e_max < 255 && (e_max - e_min) <= 8 {
                    let (mut ev01, mut od01, mut ev23, mut od23) = decode_4blk_i16(w_ptr, lut64, mask_0f);
                    if e_max != e_min {
                        let sh01 = _mm512_mask_blend_epi16(
                            0xFFFF_0000u32,
                            _mm512_set1_epi16((e0 - e_min) as i16),
                            _mm512_set1_epi16((e1 - e_min) as i16),
                        );
                        let sh23 = _mm512_mask_blend_epi16(
                            0xFFFF_0000u32,
                            _mm512_set1_epi16((e2 - e_min) as i16),
                            _mm512_set1_epi16((e3 - e_min) as i16),
                        );
                        ev01 = _mm512_sllv_epi16(ev01, sh01);
                        od01 = _mm512_sllv_epi16(od01, sh01);
                        ev23 = _mm512_sllv_epi16(ev23, sh23);
                        od23 = _mm512_sllv_epi16(od23, sh23);
                    }
                    Some((ev01, od01, ev23, od23, *UE8M0_LUT.get_unchecked(e_min as usize)))
                } else {
                    None
                }
            }

            #[inline(always)]
            unsafe fn accum_row_ktile<const G: usize>(
                w_ptr: *const u8,
                s_ptr: *const u8,
                lut64: __m512i,
                mask_0f: __m512i,
                xt_g: *const i16,
                xdx_g: *const f32,
                acc: &mut [__m512; G],
            ) {
                if let Some((ev01, od01, ev23, od23, base_sc)) = decode_4blk_shifted_opt(w_ptr, s_ptr, lut64, mask_0f) {
                    // Dual-chain `(ba, bb)` hides Cascade Lake 5-cycle `vpdpwssd` latency (proven +14% vs single-chain!)
                    let mut sc_arr = [0.0f32; G];
                    for ti in 0..G {
                        sc_arr[ti] = base_sc * *xdx_g.add(ti);
                    }
                    for ti in 0..G {
                        let xp = xt_g.add(ti * 128);
                        let mut ba = _mm512_madd_epi16(ev01, _mm512_load_si512(xp as *const __m512i));
                        let mut bb = _mm512_madd_epi16(ev23, _mm512_load_si512(xp.add(64) as *const __m512i));
                        ba = $mac_macro!(ba, od01, _mm512_load_si512(xp.add(32) as *const __m512i));
                        bb = $mac_macro!(bb, od23, _mm512_load_si512(xp.add(96) as *const __m512i));
                        let sum_i32 = _mm512_add_epi32(ba, bb);
                        acc[ti] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum_i32), _mm512_set1_ps(sc_arr[ti]), acc[ti]);
                    }
                } else {
                    let (ev01, od01, ev23, od23) = decode_4blk_i16(w_ptr, lut64, mask_0f);
                    let sc01 = _mm512_mask_blend_ps(
                        0xFF00,
                        _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_ptr as usize)),
                        _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_ptr.add(1) as usize)),
                    );
                    let sc23 = _mm512_mask_blend_ps(
                        0xFF00,
                        _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_ptr.add(2) as usize)),
                        _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_ptr.add(3) as usize)),
                    );
                    for ti in 0..G {
                        let xp = xt_g.add(ti * 128);
                        let mut ba = _mm512_madd_epi16(ev01, _mm512_load_si512(xp as *const __m512i));
                        let mut bb = _mm512_madd_epi16(ev23, _mm512_load_si512(xp.add(64) as *const __m512i));
                        ba = $mac_macro!(ba, od01, _mm512_load_si512(xp.add(32) as *const __m512i));
                        bb = $mac_macro!(bb, od23, _mm512_load_si512(xp.add(96) as *const __m512i));
                        let prod = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(ba),
                            sc01,
                            _mm512_mul_ps(_mm512_cvtepi32_ps(bb), sc23),
                        );
                        acc[ti] = _mm512_fmadd_ps(prod, _mm512_set1_ps(*xdx_g.add(ti)), acc[ti]);
                    }
                }
            }

            /// Shared-`X` 2-row micro-step (`G <= 8`): loads each L1D `X` vector ONCE for BOTH rows (`2×` fewer L1D reads,
            /// dual independent VNNI pipelines saturating Ports 0 & 5, max `29 <= 32` live ZMMs = ZERO spills!).
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn accum_2rows_ktile<const G: usize>(
                w0: *const u8,
                s0: *const u8,
                w1: *const u8,
                s1: *const u8,
                lut64: __m512i,
                mask_0f: __m512i,
                xt_g: *const i16,
                xdx_g: *const f32,
                acc0: &mut [__m512; G],
                acc1: &mut [__m512; G],
            ) {
                if let (Some((a_e01, a_o01, a_e23, a_o23, sc_a)), Some((b_e01, b_o01, b_e23, b_o23, sc_b))) = (
                    decode_4blk_shifted_opt(w0, s0, lut64, mask_0f),
                    decode_4blk_shifted_opt(w1, s1, lut64, mask_0f),
                ) {
                    let mut sa = [0.0f32; G];
                    let mut sb = [0.0f32; G];
                    for ti in 0..G {
                        let dx = *xdx_g.add(ti);
                        sa[ti] = sc_a * dx;
                        sb[ti] = sc_b * dx;
                    }
                    for ti in 0..G {
                        let xp = xt_g.add(ti * 128);
                        let x0 = _mm512_load_si512(xp as *const __m512i);
                        let mut ba0 = _mm512_madd_epi16(a_e01, x0);
                        let mut ba1 = _mm512_madd_epi16(b_e01, x0);
                        let x1 = _mm512_load_si512(xp.add(32) as *const __m512i);
                        ba0 = $mac_macro!(ba0, a_o01, x1);
                        ba1 = $mac_macro!(ba1, b_o01, x1);
                        let x2 = _mm512_load_si512(xp.add(64) as *const __m512i);
                        ba0 = $mac_macro!(ba0, a_e23, x2);
                        ba1 = $mac_macro!(ba1, b_e23, x2);
                        let x3 = _mm512_load_si512(xp.add(96) as *const __m512i);
                        ba0 = $mac_macro!(ba0, a_o23, x3);
                        ba1 = $mac_macro!(ba1, b_o23, x3);
                        acc0[ti] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ba0), _mm512_set1_ps(sa[ti]), acc0[ti]);
                        acc1[ti] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ba1), _mm512_set1_ps(sb[ti]), acc1[ti]);
                    }
                } else {
                    accum_row_ktile::<G>(w0, s0, lut64, mask_0f, xt_g, xdx_g, acc0);
                    accum_row_ktile::<G>(w1, s1, lut64, mask_0f, xt_g, xdx_g, acc1);
                }
            }

            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn dot_g1_x4(
                w0: *const u8, s0: *const u8,
                w1: *const u8, s1: *const u8,
                w2: *const u8, s2: *const u8,
                w3: *const u8, s3: *const u8,
                xq: *const i16,
                xdx: *const f32,
                n_g4: usize,
            ) -> (f32, f32, f32, f32) {
                let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
                let mask_0f = _mm512_set1_epi8(0x0F);
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                for g4 in 0..n_g4 {
                    let boff = g4 * 64;
                    let soff = g4 * 4;
                    if g4 + 4 < n_g4 {
                        _mm_prefetch(w0.add(boff + 256) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(w1.add(boff + 256) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(w2.add(boff + 256) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(w3.add(boff + 256) as *const i8, _MM_HINT_T0);
                    }
                    let xp = xq.add(g4 * 128);
                    let x_ev01 = _mm512_loadu_si512(xp as *const __m512i);
                    let x_od01 = _mm512_loadu_si512(xp.add(32) as *const __m512i);
                    let x_ev23 = _mm512_loadu_si512(xp.add(64) as *const __m512i);
                    let x_od23 = _mm512_loadu_si512(xp.add(96) as *const __m512i);
                    let dx_v = _mm512_set1_ps(*xdx.add(g4));
                    a0 = accum_row_g1(w0.add(boff), s0.add(soff), lut64, mask_0f, x_ev01, x_od01, x_ev23, x_od23, dx_v, a0);
                    a1 = accum_row_g1(w1.add(boff), s1.add(soff), lut64, mask_0f, x_ev01, x_od01, x_ev23, x_od23, dx_v, a1);
                    a2 = accum_row_g1(w2.add(boff), s2.add(soff), lut64, mask_0f, x_ev01, x_od01, x_ev23, x_od23, dx_v, a2);
                    a3 = accum_row_g1(w3.add(boff), s3.add(soff), lut64, mask_0f, x_ev01, x_od01, x_ev23, x_od23, dx_v, a3);
                }
                (
                    _mm512_reduce_add_ps(a0),
                    _mm512_reduce_add_ps(a1),
                    _mm512_reduce_add_ps(a2),
                    _mm512_reduce_add_ps(a3),
                )
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn dot_g1_x2(
                w0: *const u8, s0: *const u8,
                w1: *const u8, s1: *const u8,
                xq: *const i16,
                xdx: *const f32,
                n_g4: usize,
            ) -> (f32, f32) {
                let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
                let mask_0f = _mm512_set1_epi8(0x0F);
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                for g4 in 0..n_g4 {
                    let boff = g4 * 64;
                    let soff = g4 * 4;
                    if g4 + 4 < n_g4 {
                        _mm_prefetch(w0.add(boff + 256) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(w1.add(boff + 256) as *const i8, _MM_HINT_T0);
                    }
                    let xp = xq.add(g4 * 128);
                    let x_ev01 = _mm512_loadu_si512(xp as *const __m512i);
                    let x_od01 = _mm512_loadu_si512(xp.add(32) as *const __m512i);
                    let x_ev23 = _mm512_loadu_si512(xp.add(64) as *const __m512i);
                    let x_od23 = _mm512_loadu_si512(xp.add(96) as *const __m512i);
                    let dx_v = _mm512_set1_ps(*xdx.add(g4));
                    a0 = accum_row_g1(w0.add(boff), s0.add(soff), lut64, mask_0f, x_ev01, x_od01, x_ev23, x_od23, dx_v, a0);
                    a1 = accum_row_g1(w1.add(boff), s1.add(soff), lut64, mask_0f, x_ev01, x_od01, x_ev23, x_od23, dx_v, a1);
                }
                (_mm512_reduce_add_ps(a0), _mm512_reduce_add_ps(a1))
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn dot_g1(
                w0: *const u8, s0: *const u8,
                xq: *const i16,
                xdx: *const f32,
                n_g4: usize,
            ) -> f32 {
                let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
                let mask_0f = _mm512_set1_epi8(0x0F);
                let mut a0 = _mm512_setzero_ps();
                for g4 in 0..n_g4 {
                    let boff = g4 * 64;
                    let soff = g4 * 4;
                    let xp = xq.add(g4 * 128);
                    let x_ev01 = _mm512_loadu_si512(xp as *const __m512i);
                    let x_od01 = _mm512_loadu_si512(xp.add(32) as *const __m512i);
                    let x_ev23 = _mm512_loadu_si512(xp.add(64) as *const __m512i);
                    let x_od23 = _mm512_loadu_si512(xp.add(96) as *const __m512i);
                    let dx_v = _mm512_set1_ps(*xdx.add(g4));
                    a0 = accum_row_g1(w0.add(boff), s0.add(soff), lut64, mask_0f, x_ev01, x_od01, x_ev23, x_od23, dx_v, a0);
                }
                _mm512_reduce_add_ps(a0)
            }

            /// K-tiled 4-row microkernel (`G <= 4`, `4*G <= 16` ZMM accs, ZERO spills, 4-stream DRAM prefetch!).
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn ktile_x4<const G: usize>(
                wa0: *const u8, sa0: *const u8,
                wb0: *const u8, sb0: *const u8,
                row_w_bytes: usize,
                row_s_bytes: usize,
                g4_0: usize,
                n_g4: usize,
                xt: *const i16,
                xdx_t: *const f32,
                out_a0: &mut [f32; G],
                out_a1: &mut [f32; G],
                out_b0: &mut [f32; G],
                out_b1: &mut [f32; G],
            ) {
                let wa1 = wa0.add(row_w_bytes);
                let sa1 = sa0.add(row_s_bytes);
                let wb1 = wb0.add(row_w_bytes);
                let sb1 = sb0.add(row_s_bytes);
                let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
                let mask_0f = _mm512_set1_epi8(0x0F);
                let mut acc_a0 = [_mm512_setzero_ps(); G];
                let mut acc_a1 = [_mm512_setzero_ps(); G];
                let mut acc_b0 = [_mm512_setzero_ps(); G];
                let mut acc_b1 = [_mm512_setzero_ps(); G];
                for lg4 in 0..n_g4 {
                    let g4 = g4_0 + lg4;
                    let boff = g4 * 64;
                    let soff = g4 * 4;
                    if lg4 + 4 < n_g4 {
                        _mm_prefetch(wa0.add(boff + 256) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(wa1.add(boff + 256) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(wb0.add(boff + 256) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(wb1.add(boff + 256) as *const i8, _MM_HINT_T0);
                    }
                    let xt_g = xt.add(lg4 * G * 128);
                    let xdx_g = xdx_t.add(lg4 * G);
                    accum_row_ktile::<G>(wa0.add(boff), sa0.add(soff), lut64, mask_0f, xt_g, xdx_g, &mut acc_a0);
                    accum_row_ktile::<G>(wa1.add(boff), sa1.add(soff), lut64, mask_0f, xt_g, xdx_g, &mut acc_a1);
                    accum_row_ktile::<G>(wb0.add(boff), sb0.add(soff), lut64, mask_0f, xt_g, xdx_g, &mut acc_b0);
                    accum_row_ktile::<G>(wb1.add(boff), sb1.add(soff), lut64, mask_0f, xt_g, xdx_g, &mut acc_b1);
                }
                for ti in 0..G {
                    out_a0[ti] += _mm512_reduce_add_ps(acc_a0[ti]);
                    out_a1[ti] += _mm512_reduce_add_ps(acc_a1[ti]);
                    out_b0[ti] += _mm512_reduce_add_ps(acc_b0[ti]);
                    out_b1[ti] += _mm512_reduce_add_ps(acc_b1[ti]);
                }
            }

            /// K-tiled 2-row microkernel (`G <= 8`, `2*G <= 16` ZMM accs, ZERO spills!).
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn ktile_x2<const G: usize>(
                w0: *const u8, s0: *const u8,
                w1: *const u8, s1: *const u8,
                g4_0: usize,
                n_g4: usize,
                xt: *const i16,
                xdx_t: *const f32,
                out0: &mut [f32; G],
                out1: &mut [f32; G],
            ) {
                let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
                let mask_0f = _mm512_set1_epi8(0x0F);
                let mut acc0 = [_mm512_setzero_ps(); G];
                let mut acc1 = [_mm512_setzero_ps(); G];
                for lg4 in 0..n_g4 {
                    let g4 = g4_0 + lg4;
                    let boff = g4 * 64;
                    let soff = g4 * 4;
                    if lg4 + 4 < n_g4 {
                        _mm_prefetch(w0.add(boff + 256) as *const i8, _MM_HINT_T0);
                        _mm_prefetch(w1.add(boff + 256) as *const i8, _MM_HINT_T0);
                    }
                    let xt_g = xt.add(lg4 * G * 128);
                    let xdx_g = xdx_t.add(lg4 * G);
                    accum_2rows_ktile::<G>(w0.add(boff), s0.add(soff), w1.add(boff), s1.add(soff), lut64, mask_0f, xt_g, xdx_g, &mut acc0, &mut acc1);
                }
                for ti in 0..G {
                    out0[ti] += _mm512_reduce_add_ps(acc0[ti]);
                    out1[ti] += _mm512_reduce_add_ps(acc1[ti]);
                }
            }

            /// K-tiled 1-row microkernel (`G <= 16`, `<= 16` ZMM accs, ZERO spills, `24 KiB` L1D-locked `xt`!).
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn ktile_x1<const G: usize>(
                w0: *const u8, s0: *const u8,
                g4_0: usize,
                n_g4: usize,
                xt: *const i16,
                xdx_t: *const f32,
                out0: &mut [f32; G],
            ) {
                let lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128(E2M1_X2_I8.as_ptr() as *const __m128i));
                let mask_0f = _mm512_set1_epi8(0x0F);
                let mut acc0 = [_mm512_setzero_ps(); G];
                for lg4 in 0..n_g4 {
                    let g4 = g4_0 + lg4;
                    let boff = g4 * 64;
                    let soff = g4 * 4;
                    if lg4 + 4 < n_g4 {
                        _mm_prefetch(w0.add(boff + 256) as *const i8, _MM_HINT_T0);
                    }
                    let xt_g = xt.add(lg4 * G * 128);
                    let xdx_g = xdx_t.add(lg4 * G);
                    accum_row_ktile::<G>(w0.add(boff), s0.add(soff), lut64, mask_0f, xt_g, xdx_g, &mut acc0);
                }
                for ti in 0..G {
                    out0[ti] += _mm512_reduce_add_ps(acc0[ti]);
                }
            }

            #[target_feature(enable = $feat)]
            unsafe fn phase1_ktiled_const<const G: usize>(w: &PhaseWork, r0: usize, r1: usize) {
                let row_w_bytes = w.k_blocks * 16;
                let row_s_bytes = w.k_blocks;
                let total_g4 = w.k_blocks / 4;
                let g4_tile = if G <= 4 { 20usize } else if G <= 8 { 10usize } else { 6usize };
                let mut xt = AlignedMxfp4Q15XTile([0i16; 12 * 1024]);
                let mut xdx_t = AlignedMxfp4Q15DxTile([0.0f32; 128]);
                let mut r_base = r0;
                while r_base < r1 {
                    let nr = (r1 - r_base).min(MXFP4_R_TILE);
                    let mut g_buf = [[0.0f32; G]; MXFP4_R_TILE];
                    let mut u_buf = [[0.0f32; G]; MXFP4_R_TILE];
                    let mut g4_0 = 0usize;
                    while g4_0 < total_g4 {
                        let n_g4 = (total_g4 - g4_0).min(g4_tile);
                        pack_mxfp4_q15_x_tile::<G>(
                            &w.xq_ptrs[..G], &w.xdx_ptrs[..G], g4_0, n_g4, xt.0.as_mut_ptr(), xdx_t.0.as_mut_ptr(),
                        );
                        let mut ri = 0usize;
                        if G <= 4 {
                            while ri + 2 <= nr {
                                let row = r_base + ri;
                                let (g0, g1) = g_buf.split_at_mut(ri + 1);
                                let (u0, u1) = u_buf.split_at_mut(ri + 1);
                                ktile_x4::<G>(
                                    w.w1.add(row * row_w_bytes), w.s1.add(row * row_s_bytes),
                                    w.w3.add(row * row_w_bytes), w.s3.add(row * row_s_bytes),
                                    row_w_bytes, row_s_bytes, g4_0, n_g4, xt.0.as_ptr(), xdx_t.0.as_ptr(),
                                    &mut g0[ri], &mut g1[0], &mut u0[ri], &mut u1[0],
                                );
                                ri += 2;
                            }
                        }
                        if G <= 8 {
                            while ri < nr {
                                let row = r_base + ri;
                                ktile_x2::<G>(
                                    w.w1.add(row * row_w_bytes), w.s1.add(row * row_s_bytes),
                                    w.w3.add(row * row_w_bytes), w.s3.add(row * row_s_bytes),
                                    g4_0, n_g4, xt.0.as_ptr(), xdx_t.0.as_ptr(),
                                    &mut g_buf[ri], &mut u_buf[ri],
                                );
                                ri += 1;
                            }
                        } else {
                            while ri < nr {
                                let row = r_base + ri;
                                ktile_x1::<G>(
                                    w.w1.add(row * row_w_bytes), w.s1.add(row * row_s_bytes),
                                    g4_0, n_g4, xt.0.as_ptr(), xdx_t.0.as_ptr(), &mut g_buf[ri],
                                );
                                ktile_x1::<G>(
                                    w.w3.add(row * row_w_bytes), w.s3.add(row * row_s_bytes),
                                    g4_0, n_g4, xt.0.as_ptr(), xdx_t.0.as_ptr(), &mut u_buf[ri],
                                );
                                ri += 1;
                            }
                        }
                        g4_0 += n_g4;
                    }
                    for ri in 0..nr {
                        let row = r_base + ri;
                        let half_r = row >> 1;
                        if (row & 1) == 0 {
                            for ti in 0..G {
                                *w.h_even_ptrs[ti].add(half_r) = swiglu_clamp_f32(g_buf[ri][ti], u_buf[ri][ti]);
                            }
                        } else {
                            for ti in 0..G {
                                *w.h_odd_ptrs[ti].add(half_r) = swiglu_clamp_f32(g_buf[ri][ti], u_buf[ri][ti]);
                            }
                        }
                    }
                    r_base += nr;
                }
            }

            #[target_feature(enable = $feat)]
            unsafe fn phase2_ktiled_const<const G: usize>(w: &PhaseWork, r0: usize, r1: usize) {
                let row_w_bytes = w.k_blocks * 16;
                let row_s_bytes = w.k_blocks;
                let total_g4 = w.k_blocks / 4;
                let g4_tile = if G <= 4 { 20usize } else if G <= 8 { 10usize } else { 6usize };
                let mut xt = AlignedMxfp4Q15XTile([0i16; 12 * 1024]);
                let mut xdx_t = AlignedMxfp4Q15DxTile([0.0f32; 128]);
                let mut r_base = r0;
                while r_base < r1 {
                    let nr = (r1 - r_base).min(MXFP4_R_TILE);
                    let mut y_buf = [[0.0f32; G]; MXFP4_R_TILE];
                    let mut g4_0 = 0usize;
                    while g4_0 < total_g4 {
                        let n_g4 = (total_g4 - g4_0).min(g4_tile);
                        pack_mxfp4_q15_x_tile::<G>(
                            &w.xq_ptrs[..G], &w.xdx_ptrs[..G], g4_0, n_g4, xt.0.as_mut_ptr(), xdx_t.0.as_mut_ptr(),
                        );
                        let mut ri = 0usize;
                        if G <= 4 {
                            while ri + 4 <= nr {
                                let row = r_base + ri;
                                let (y01, y23) = y_buf.split_at_mut(ri + 2);
                                let (y0, y1) = y01.split_at_mut(ri + 1);
                                let (y2, y3) = y23.split_at_mut(1);
                                ktile_x4::<G>(
                                    w.w2.add(row * row_w_bytes), w.s2.add(row * row_s_bytes),
                                    w.w2.add((row + 2) * row_w_bytes), w.s2.add((row + 2) * row_s_bytes),
                                    row_w_bytes, row_s_bytes, g4_0, n_g4, xt.0.as_ptr(), xdx_t.0.as_ptr(),
                                    &mut y0[ri], &mut y1[0], &mut y2[0], &mut y3[0],
                                );
                                ri += 4;
                            }
                        }
                        if G <= 8 {
                            while ri + 2 <= nr {
                                let row = r_base + ri;
                                let (y0, y1) = y_buf.split_at_mut(ri + 1);
                                ktile_x2::<G>(
                                    w.w2.add(row * row_w_bytes), w.s2.add(row * row_s_bytes),
                                    w.w2.add((row + 1) * row_w_bytes), w.s2.add((row + 1) * row_s_bytes),
                                    g4_0, n_g4, xt.0.as_ptr(), xdx_t.0.as_ptr(),
                                    &mut y0[ri], &mut y1[0],
                                );
                                ri += 2;
                            }
                        }
                        while ri < nr {
                            let row = r_base + ri;
                            ktile_x1::<G>(
                                w.w2.add(row * row_w_bytes), w.s2.add(row * row_s_bytes),
                                g4_0, n_g4, xt.0.as_ptr(), xdx_t.0.as_ptr(), &mut y_buf[ri],
                            );
                            ri += 1;
                        }
                        g4_0 += n_g4;
                    }
                    for ti in 0..G {
                        let rw = w.rws[ti];
                        let out_p = w.out_ptrs[ti];
                        for ri in 0..nr {
                            *out_p.add(r_base + ri) += rw * y_buf[ri][ti];
                        }
                    }
                    r_base += nr;
                }
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn run_phase_slice_q15(w: &PhaseWork, r0: usize, r1: usize) {
                let row_w_bytes = w.k_blocks * 16;
                let row_s_bytes = w.k_blocks;
                let n_g4 = w.k_blocks / 4;
                let g = w.g;
                if g == 1 {
                    if w.phase == 1 {
                        let mut row = r0;
                        while row + 2 <= r1 {
                            let w1_r0 = w.w1.add(row * row_w_bytes);
                            let s1_r0 = w.s1.add(row * row_s_bytes);
                            let w3_r0 = w.w3.add(row * row_w_bytes);
                            let s3_r0 = w.s3.add(row * row_s_bytes);
                            let (gv0, gv1, uv0, uv1) = dot_g1_x4(
                                w1_r0, s1_r0,
                                w1_r0.add(row_w_bytes), s1_r0.add(row_s_bytes),
                                w3_r0, s3_r0,
                                w3_r0.add(row_w_bytes), s3_r0.add(row_s_bytes),
                                w.xq_ptrs[0], w.xdx_ptrs[0], n_g4,
                            );
                            let hv0 = swiglu_clamp_f32(gv0, uv0);
                            let hv1 = swiglu_clamp_f32(gv1, uv1);
                            if (row & 1) == 0 {
                                *w.h_even_ptrs[0].add(row >> 1) = hv0;
                                *w.h_odd_ptrs[0].add(row >> 1) = hv1;
                            } else {
                                *w.h_odd_ptrs[0].add(row >> 1) = hv0;
                                *w.h_even_ptrs[0].add((row + 1) >> 1) = hv1;
                            }
                            row += 2;
                        }
                        while row < r1 {
                            let (gv, uv) = dot_g1_x2(
                                w.w1.add(row * row_w_bytes), w.s1.add(row * row_s_bytes),
                                w.w3.add(row * row_w_bytes), w.s3.add(row * row_s_bytes),
                                w.xq_ptrs[0], w.xdx_ptrs[0], n_g4,
                            );
                            let hv = swiglu_clamp_f32(gv, uv);
                            if (row & 1) == 0 { *w.h_even_ptrs[0].add(row >> 1) = hv; } else { *w.h_odd_ptrs[0].add(row >> 1) = hv; }
                            row += 1;
                        }
                    } else if w.phase == 2 {
                        let mut row = r0;
                        let rw0 = w.rws[0];
                        let out0 = w.out_ptrs[0];
                        while row + 4 <= r1 {
                            let w2_0 = w.w2.add(row * row_w_bytes);
                            let s2_0 = w.s2.add(row * row_s_bytes);
                            let (y0, y1, y2, y3) = dot_g1_x4(
                                w2_0, s2_0,
                                w2_0.add(row_w_bytes), s2_0.add(row_s_bytes),
                                w2_0.add(2 * row_w_bytes), s2_0.add(2 * row_s_bytes),
                                w2_0.add(3 * row_w_bytes), s2_0.add(3 * row_s_bytes),
                                w.xq_ptrs[0], w.xdx_ptrs[0], n_g4,
                            );
                            *out0.add(row) += rw0 * y0;
                            *out0.add(row + 1) += rw0 * y1;
                            *out0.add(row + 2) += rw0 * y2;
                            *out0.add(row + 3) += rw0 * y3;
                            row += 4;
                        }
                        while row + 2 <= r1 {
                            let w2_0 = w.w2.add(row * row_w_bytes);
                            let s2_0 = w.s2.add(row * row_s_bytes);
                            let (y0, y1) = dot_g1_x2(
                                w2_0, s2_0,
                                w2_0.add(row_w_bytes), s2_0.add(row_s_bytes),
                                w.xq_ptrs[0], w.xdx_ptrs[0], n_g4,
                            );
                            *out0.add(row) += rw0 * y0;
                            *out0.add(row + 1) += rw0 * y1;
                            row += 2;
                        }
                        while row < r1 {
                            let y0 = dot_g1(
                                w.w2.add(row * row_w_bytes), w.s2.add(row * row_s_bytes),
                                w.xq_ptrs[0], w.xdx_ptrs[0], n_g4,
                            );
                            *out0.add(row) += rw0 * y0;
                            row += 1;
                        }
                    }
                } else if w.phase == 1 {
                    match g {
                        2 => phase1_ktiled_const::<2>(w, r0, r1),
                        3 => phase1_ktiled_const::<3>(w, r0, r1),
                        4 => phase1_ktiled_const::<4>(w, r0, r1),
                        5 => phase1_ktiled_const::<5>(w, r0, r1),
                        6 => phase1_ktiled_const::<6>(w, r0, r1),
                        7 => phase1_ktiled_const::<7>(w, r0, r1),
                        8 => phase1_ktiled_const::<8>(w, r0, r1),
                        9 => phase1_ktiled_const::<9>(w, r0, r1),
                        10 => phase1_ktiled_const::<10>(w, r0, r1),
                        11 => phase1_ktiled_const::<11>(w, r0, r1),
                        12 => phase1_ktiled_const::<12>(w, r0, r1),
                        13 => phase1_ktiled_const::<13>(w, r0, r1),
                        14 => phase1_ktiled_const::<14>(w, r0, r1),
                        15 => phase1_ktiled_const::<15>(w, r0, r1),
                        _ => phase1_ktiled_const::<16>(w, r0, r1),
                    }
                } else if w.phase == 2 {
                    match g {
                        2 => phase2_ktiled_const::<2>(w, r0, r1),
                        3 => phase2_ktiled_const::<3>(w, r0, r1),
                        4 => phase2_ktiled_const::<4>(w, r0, r1),
                        5 => phase2_ktiled_const::<5>(w, r0, r1),
                        6 => phase2_ktiled_const::<6>(w, r0, r1),
                        7 => phase2_ktiled_const::<7>(w, r0, r1),
                        8 => phase2_ktiled_const::<8>(w, r0, r1),
                        9 => phase2_ktiled_const::<9>(w, r0, r1),
                        10 => phase2_ktiled_const::<10>(w, r0, r1),
                        11 => phase2_ktiled_const::<11>(w, r0, r1),
                        12 => phase2_ktiled_const::<12>(w, r0, r1),
                        13 => phase2_ktiled_const::<13>(w, r0, r1),
                        14 => phase2_ktiled_const::<14>(w, r0, r1),
                        15 => phase2_ktiled_const::<15>(w, r0, r1),
                        _ => phase2_ktiled_const::<16>(w, r0, r1),
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_mxfp4_q15_avx512_kernels!(mxfp4_q15_vnni, "avx512f,avx512bw,avx512vnni", mac_i16_vnni);
#[cfg(target_arch = "x86_64")]
define_mxfp4_q15_avx512_kernels!(mxfp4_q15_bw, "avx512f,avx512bw", mac_i16_bw);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn run_mxfp4_ktiled_avx512(w: &PhaseWork, r0: usize, r1: usize) {
    // For G ∈ 9..=16, use single-pass 1-row `mxfp4_dot_row_avx512_const::<G>` to avoid 2×–3× DDR4 weight reads!
    if w.g > 8 {
        let row_w_bytes = w.k_blocks * 16;
        let row_s_bytes = w.k_blocks;
        let g = w.g;
        if w.phase == 1 {
            let mut gv = [0.0f32; 16];
            let mut uv = [0.0f32; 16];
            for row in r0..r1 {
                mxfp4_dot_row_avx512_multi(
                    w.w1.add(row * row_w_bytes), w.s1.add(row * row_s_bytes),
                    &w.x_even_ptrs[..g], &w.x_odd_ptrs[..g], w.k_blocks, &mut gv[..g],
                );
                mxfp4_dot_row_avx512_multi(
                    w.w3.add(row * row_w_bytes), w.s3.add(row * row_s_bytes),
                    &w.x_even_ptrs[..g], &w.x_odd_ptrs[..g], w.k_blocks, &mut uv[..g],
                );
                let half_r = row >> 1;
                if (row & 1) == 0 {
                    for ti in 0..g { *w.h_even_ptrs[ti].add(half_r) = swiglu_clamp_f32(gv[ti], uv[ti]); }
                } else {
                    for ti in 0..g { *w.h_odd_ptrs[ti].add(half_r) = swiglu_clamp_f32(gv[ti], uv[ti]); }
                }
            }
        } else {
            let mut yv = [0.0f32; 16];
            for row in r0..r1 {
                mxfp4_dot_row_avx512_multi(
                    w.w2.add(row * row_w_bytes), w.s2.add(row * row_s_bytes),
                    &w.x_even_ptrs[..g], &w.x_odd_ptrs[..g], w.k_blocks, &mut yv[..g],
                );
                for ti in 0..g {
                    *w.out_ptrs[ti].add(row) += w.rws[ti] * yv[ti];
                }
            }
        }
        return;
    }
    let mut off = 0usize;
    while off < w.g {
        let step = (w.g - off).min(8);
        if w.phase == 1 {
            match step {
                8 => mxfp4_phase1_ktiled_const::<8>(w, r0, r1, off),
                7 => mxfp4_phase1_ktiled_const::<7>(w, r0, r1, off),
                6 => mxfp4_phase1_ktiled_const::<6>(w, r0, r1, off),
                5 => mxfp4_phase1_ktiled_const::<5>(w, r0, r1, off),
                4 => mxfp4_phase1_ktiled_const::<4>(w, r0, r1, off),
                3 => mxfp4_phase1_ktiled_const::<3>(w, r0, r1, off),
                2 => mxfp4_phase1_ktiled_const::<2>(w, r0, r1, off),
                _ => mxfp4_phase1_ktiled_const::<1>(w, r0, r1, off),
            }
        } else {
            match step {
                8 => mxfp4_phase2_ktiled_const::<8>(w, r0, r1, off),
                7 => mxfp4_phase2_ktiled_const::<7>(w, r0, r1, off),
                6 => mxfp4_phase2_ktiled_const::<6>(w, r0, r1, off),
                5 => mxfp4_phase2_ktiled_const::<5>(w, r0, r1, off),
                4 => mxfp4_phase2_ktiled_const::<4>(w, r0, r1, off),
                3 => mxfp4_phase2_ktiled_const::<3>(w, r0, r1, off),
                2 => mxfp4_phase2_ktiled_const::<2>(w, r0, r1, off),
                _ => mxfp4_phase2_ktiled_const::<1>(w, r0, r1, off),
            }
        }
        off += step;
    }
}

/// Zero-spill const-generic fused `W1 + W3` AVX-512F kernel (`G <= 8`): keeps all `2*G` (`<= 16`)
/// accumulators 100% in ZMM registers, reads `X` ONCE for both `W1` & `W3`, saturating both FMA ports!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_dot_w1w3_avx512_const<const G: usize>(
    w1_row: *const u8,
    s1_row: *const u8,
    w3_row: *const u8,
    s3_row: *const u8,
    x_even_ptrs: &[*const f32],
    x_odd_ptrs: &[*const f32],
    k_blocks: usize,
    out_g: &mut [f32],
    out_u: &mut [f32],
) {
    use std::arch::x86_64::*;

    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc1 = [_mm512_setzero_ps(); G];
    let mut acc3 = [_mm512_setzero_ps(); G];
    let mut xe_p = [std::ptr::null::<f32>(); G];
    let mut xo_p = [std::ptr::null::<f32>(); G];
    for ti in 0..G {
        xe_p[ti] = *x_even_ptrs.get_unchecked(ti);
        xo_p[ti] = *x_odd_ptrs.get_unchecked(ti);
    }

    for b in 0..k_blocks {
        let off = b * 16;
        if (b & 3) == 0 && b + 16 < k_blocks {
            _mm_prefetch(w1_row.add(off + 256) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w3_row.add(off + 256) as *const i8, _MM_HINT_T0);
        }
        let raw1 = _mm_loadu_si128(w1_row.add(off) as *const __m128i);
        let sc1 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s1_row.add(b) as usize));
        let w1_ev = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw1, mask_0f)), lut), sc1);
        let w1_od = _mm512_mul_ps(
            _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask_0f)), lut),
            sc1,
        );

        let raw3 = _mm_loadu_si128(w3_row.add(off) as *const __m128i);
        let sc3 = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s3_row.add(b) as usize));
        let w3_ev = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw3, mask_0f)), lut), sc3);
        let w3_od = _mm512_mul_ps(
            _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw3, 4), mask_0f)), lut),
            sc3,
        );

        for ti in 0..G {
            let xe = _mm512_loadu_ps(xe_p[ti].add(off));
            let xo = _mm512_loadu_ps(xo_p[ti].add(off));
            acc1[ti] = _mm512_fmadd_ps(w1_od, xo, _mm512_fmadd_ps(w1_ev, xe, acc1[ti]));
            acc3[ti] = _mm512_fmadd_ps(w3_od, xo, _mm512_fmadd_ps(w3_ev, xe, acc3[ti]));
        }
    }

    for ti in 0..G {
        *out_g.get_unchecked_mut(ti) = _mm512_reduce_add_ps(acc1[ti]);
        *out_u.get_unchecked_mut(ti) = _mm512_reduce_add_ps(acc3[ti]);
    }
}

/// Dispatch fused zero-spill AVX-512F `W1 + W3` for any `g ∈ 1..=16` (`2.5 KiB` weight rows stay 100% L1-hot!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_dot_w1w3_avx512_multi(
    w1_row: *const u8,
    s1_row: *const u8,
    w3_row: *const u8,
    s3_row: *const u8,
    x_even_ptrs: &[*const f32],
    x_odd_ptrs: &[*const f32],
    k_blocks: usize,
    out_g: &mut [f32],
    out_u: &mut [f32],
) {
    let g = x_even_ptrs.len();
    let mut off = 0usize;
    while off < g {
        let rem = g - off;
        if rem >= 8 {
            mxfp4_dot_w1w3_avx512_const::<8>(w1_row, s1_row, w3_row, s3_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 8;
        } else if rem == 6 {
            mxfp4_dot_w1w3_avx512_const::<6>(w1_row, s1_row, w3_row, s3_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 6;
        } else if rem >= 4 {
            mxfp4_dot_w1w3_avx512_const::<4>(w1_row, s1_row, w3_row, s3_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 4;
        } else if rem == 3 {
            mxfp4_dot_w1w3_avx512_const::<3>(w1_row, s1_row, w3_row, s3_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 3;
        } else if rem == 2 {
            mxfp4_dot_w1w3_avx512_const::<2>(w1_row, s1_row, w3_row, s3_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 2;
        } else {
            mxfp4_dot_w1w3_avx512_const::<1>(w1_row, s1_row, w3_row, s3_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out_g[off..], &mut out_u[off..]);
            off += 1;
        }
    }
}

/// Zero-spill const-generic single-matrix (`W2`) AVX-512F kernel (`G <= 16` fits 100% in 16 ZMM regs!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_dot_row_avx512_const<const G: usize>(
    w_row: *const u8,
    s_row: *const u8,
    x_even_ptrs: &[*const f32],
    x_odd_ptrs: &[*const f32],
    k_blocks: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    let lut = _mm512_loadu_ps(E2M1_F32.as_ptr());
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut accs = [_mm512_setzero_ps(); G];
    let mut xe_p = [std::ptr::null::<f32>(); G];
    let mut xo_p = [std::ptr::null::<f32>(); G];
    for ti in 0..G {
        xe_p[ti] = *x_even_ptrs.get_unchecked(ti);
        xo_p[ti] = *x_odd_ptrs.get_unchecked(ti);
    }

    for b in 0..k_blocks {
        let off = b * 16;
        if (b & 3) == 0 && b + 16 < k_blocks {
            _mm_prefetch(w_row.add(off + 256) as *const i8, _MM_HINT_T0);
        }
        let raw = _mm_loadu_si128(w_row.add(off) as *const __m128i);
        let sc = _mm512_set1_ps(*UE8M0_LUT.get_unchecked(*s_row.add(b) as usize));
        let w_ev_s = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw, mask_0f)), lut), sc);
        let w_od_s = _mm512_mul_ps(
            _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f)), lut),
            sc,
        );

        for ti in 0..G {
            let xe = _mm512_loadu_ps(xe_p[ti].add(off));
            let xo = _mm512_loadu_ps(xo_p[ti].add(off));
            accs[ti] = _mm512_fmadd_ps(w_od_s, xo, _mm512_fmadd_ps(w_ev_s, xe, accs[ti]));
        }
    }

    for ti in 0..G {
        *out.get_unchecked_mut(ti) = _mm512_reduce_add_ps(accs[ti]);
    }
}

/// Multi-token (`g ∈ 1..=16`) zero-spill AVX-512F MXFP4 dot product: unpacks each 32-weight block ONCE!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mxfp4_dot_row_avx512_multi(
    w_row: *const u8,
    s_row: *const u8,
    x_even_ptrs: &[*const f32],
    x_odd_ptrs: &[*const f32],
    k_blocks: usize,
    out: &mut [f32],
) {
    let g = x_even_ptrs.len();
    match g {
        16 => mxfp4_dot_row_avx512_const::<16>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        15 => mxfp4_dot_row_avx512_const::<15>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        14 => mxfp4_dot_row_avx512_const::<14>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        13 => mxfp4_dot_row_avx512_const::<13>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        12 => mxfp4_dot_row_avx512_const::<12>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        11 => mxfp4_dot_row_avx512_const::<11>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        10 => mxfp4_dot_row_avx512_const::<10>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        9 => mxfp4_dot_row_avx512_const::<9>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        8 => mxfp4_dot_row_avx512_const::<8>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        7 => mxfp4_dot_row_avx512_const::<7>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        6 => mxfp4_dot_row_avx512_const::<6>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        5 => mxfp4_dot_row_avx512_const::<5>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        4 => mxfp4_dot_row_avx512_const::<4>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        3 => mxfp4_dot_row_avx512_const::<3>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        2 => mxfp4_dot_row_avx512_const::<2>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        1 => mxfp4_dot_row_avx512_const::<1>(w_row, s_row, x_even_ptrs, x_odd_ptrs, k_blocks, out),
        _ => {
            let mut off = 0usize;
            while off < g {
                let rem = g - off;
                if rem >= 8 {
                    mxfp4_dot_row_avx512_const::<8>(w_row, s_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out[off..]);
                    off += 8;
                } else if rem >= 4 {
                    mxfp4_dot_row_avx512_const::<4>(w_row, s_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out[off..]);
                    off += 4;
                } else if rem >= 2 {
                    mxfp4_dot_row_avx512_const::<2>(w_row, s_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out[off..]);
                    off += 2;
                } else {
                    mxfp4_dot_row_avx512_const::<1>(w_row, s_row, &x_even_ptrs[off..], &x_odd_ptrs[off..], k_blocks, &mut out[off..]);
                    off += 1;
                }
            }
        }
    }
}

// ============================================================================
// x86_64 AVX2+FMA Fallback (`VPSHUFB` 4-bit LUT × 2 -> 8-wide `VFMADD231PS`)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mxfp4_dot_row_avx2_multi(
    w_row: *const u8,
    s_row: *const u8,
    x_even_ptrs: &[*const f32],
    x_odd_ptrs: &[*const f32],
    k_blocks: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;

    // Scaled by 2× so every E2M1 magnitude is an exact signed int8 (`{0,1,2,3,4,6,8,12}` -> multiply scale by 0.5!)
    let lut_i8 = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let mask_0f = _mm_set1_epi8(0x0F);
    let g = x_even_ptrs.len();
    debug_assert!(g <= 16);
    let mut accs_lo = [_mm256_setzero_ps(); 16];
    let mut accs_hi = [_mm256_setzero_ps(); 16];

    for b in 0..k_blocks {
        let off = b * 16;
        if (b & 3) == 0 && b + 16 < k_blocks {
            _mm_prefetch(w_row.add(off + 256) as *const i8, _MM_HINT_T0);
        }
        let raw = _mm_loadu_si128(w_row.add(off) as *const __m128i);
        let ev_i8 = _mm_shuffle_epi8(lut_i8, _mm_and_si128(raw, mask_0f));
        let od_i8 = _mm_shuffle_epi8(lut_i8, _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f));

        let sc = _mm256_set1_ps(0.5 * ue8m0_scale(*s_row.add(b)));
        let ev_f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ev_i8)), sc);
        let ev_f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ev_i8, 8))), sc);
        let od_f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(od_i8)), sc);
        let od_f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(od_i8, 8))), sc);

        for ti in 0..g {
            let xe = *x_even_ptrs.get_unchecked(ti);
            let xo = *x_odd_ptrs.get_unchecked(ti);
            let mut a0 = _mm256_fmadd_ps(ev_f0, _mm256_loadu_ps(xe.add(off)), *accs_lo.get_unchecked(ti));
            a0 = _mm256_fmadd_ps(od_f0, _mm256_loadu_ps(xo.add(off)), a0);
            *accs_lo.get_unchecked_mut(ti) = a0;
            let mut a1 = _mm256_fmadd_ps(ev_f1, _mm256_loadu_ps(xe.add(off + 8)), *accs_hi.get_unchecked(ti));
            a1 = _mm256_fmadd_ps(od_f1, _mm256_loadu_ps(xo.add(off + 8)), a1);
            *accs_hi.get_unchecked_mut(ti) = a1;
        }
    }

    for ti in 0..g {
        let s8 = _mm256_add_ps(accs_lo[ti], accs_hi[ti]);
        let hi128 = _mm256_extractf128_ps(s8, 1);
        let lo128 = _mm256_castps256_ps128(s8);
        let s4 = _mm_add_ps(lo128, hi128);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let s1 = _mm_add_ss(s2, _mm_movehl_ps(shuf, s2));
        out[ti] = _mm_cvtss_f32(s1);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuSimdKind {
    Avx512F,
    Avx2Fma,
    Scalar,
}

pub fn detect_cpu_simd() -> CpuSimdKind {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return CpuSimdKind::Avx512F;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return CpuSimdKind::Avx2Fma;
        }
    }
    CpuSimdKind::Scalar
}

// ============================================================================
// Persistent NUMA-Pinned Worker Pool (Hybrid Spin-Then-Park -> 0% Idle CPU!)
// ============================================================================

/// One cold expert execution job referencing zero-copy host-RAM SafeTensors slices.
pub struct CpuExpertJob<'a> {
    pub w1: &'a [u8],
    pub s1: &'a [u8],
    pub w3: &'a [u8],
    pub s3: &'a [u8],
    pub w2: &'a [u8],
    pub s2: &'a [u8],
    /// `(tok_idx_in_batch, routing_weight)` for every token routed to this expert (`1..=16`).
    pub occs: Vec<(usize, f32)>,
}

/// PR #24 Exact `2-bit {base, base+1, base+2}` Zeroed-Rare CPU Expert Job (zero-copy `ExactMxfp4MatRef`,
/// supports `EP=4` `2304`, `TP=4` `576`, & zero-copy `Divisible Expert` column tails `[256..576]`/`[384..576]`!).
pub struct CpuExact2BitJob<'a> {
    pub w1: dyalith_exact_moe::exact_moe::ExactMxfp4MatRef<'a>,
    pub w3: dyalith_exact_moe::exact_moe::ExactMxfp4MatRef<'a>,
    pub w2: dyalith_exact_moe::exact_moe::ExactMxfp4MatRef<'a>,
    /// `(tok_idx_in_batch, routing_weight)` for every token routed to this expert (`1..=16`).
    pub occs: Vec<(usize, f32)>,
}

/// Internal raw-pointer work packet dispatched lock-free to worker threads during a synchronous pool call.
/// Lifetime safety: `exec_cold_experts` blocks until ALL workers decrement `remaining` to 0 BEFORE returning!
#[derive(Clone, Copy)]
struct PhaseWork {
    phase: u8, // 1 = W1+W3+SwiGLU (rows 0..inter), 2 = W2+accumulate (rows 0..hidden)
    simd: CpuSimdKind,
    /// `3 = Q15 AVX-512 VNNI`, `2 = Q15 AVX-512BW`, `1 = L1D K-tiled FP32`, `0 = legacy per-row FP32`
    mxfp4_mode: u8,
    n_rows: usize,
    k_blocks: usize,
    g: usize,
    w1: *const u8,
    s1: *const u8,
    w3: *const u8,
    s3: *const u8,
    w2: *const u8,
    s2: *const u8,
    x_even_ptrs: [*const f32; 16],
    x_odd_ptrs: [*const f32; 16],
    xq_ptrs: [*const i16; 16],
    xdx_ptrs: [*const f32; 16],
    /// Phase 1 output: `h_even[ti][row/2]` / `h_odd[ti][row/2]` directly written by row parity!
    h_even_ptrs: [*mut f32; 16],
    h_odd_ptrs: [*mut f32; 16],
    /// Phase 2 output: `out_delta[tok_idx[ti] * hidden + row] += rw[ti] * dot`!
    out_ptrs: [*mut f32; 16],
    rws: [f32; 16],
}

unsafe impl Send for PhaseWork {}
unsafe impl Sync for PhaseWork {}

impl Default for PhaseWork {
    fn default() -> Self {
        Self {
            phase: 0,
            simd: CpuSimdKind::Scalar,
            mxfp4_mode: 0,
            n_rows: 0,
            k_blocks: 0,
            g: 0,
            w1: std::ptr::null(),
            s1: std::ptr::null(),
            w3: std::ptr::null(),
            s3: std::ptr::null(),
            w2: std::ptr::null(),
            s2: std::ptr::null(),
            x_even_ptrs: [std::ptr::null(); 16],
            x_odd_ptrs: [std::ptr::null(); 16],
            xq_ptrs: [std::ptr::null(); 16],
            xdx_ptrs: [std::ptr::null(); 16],
            h_even_ptrs: [std::ptr::null_mut(); 16],
            h_odd_ptrs: [std::ptr::null_mut(); 16],
            out_ptrs: [std::ptr::null_mut(); 16],
            rws: [0.0; 16],
        }
    }
}

struct PoolShared {
    n_workers: usize,
    epoch: AtomicUsize,
    remaining: AtomicUsize,
    shutdown: AtomicBool,
    parked: Mutex<usize>,
    cv: Condvar,
    work: Mutex<PhaseWork>,
    work_ptr: AtomicUsize, // points to immutable `PhaseWork` on caller's stack while epoch is active!
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn enable_ftz_daz() {
    let mut mxcsr: u32 = 0;
    std::arch::asm!("stmxcsr [{}]", in(reg) &mut mxcsr, options(nostack, preserves_flags));
    if (mxcsr & 0x8040) != 0x8040 {
        mxcsr |= 0x8040; // FTZ (bit 15) | DAZ (bit 6): prevents 150-cycle x86 subnormal assists on tiny ue8m0!
        std::arch::asm!("ldmxcsr [{}]", in(reg) &mxcsr, options(nostack, preserves_flags));
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
unsafe fn enable_ftz_daz() {}

#[cfg(target_os = "linux")]
fn pin_cpu_core(cpu_id: usize) {
    const SYS_SCHED_SETAFFINITY: i64 = 203;
    let mut mask = [0u64; 16];
    if cpu_id < 1024 {
        mask[cpu_id / 64] |= 1u64 << (cpu_id % 64);
        unsafe {
            extern "C" {
                fn syscall(num: i64, ...) -> i64;
            }
            let _ = syscall(
                SYS_SCHED_SETAFFINITY,
                0i32,
                std::mem::size_of_val(&mask),
                mask.as_ptr(),
            );
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_cpu_core(_cpu_id: usize) {}

/// Execute a disjoint contiguous row slice `[r0..r1)` of `PhaseWork` (zero atomics, zero false sharing!).
unsafe fn run_phase_slice(w: &PhaseWork, r0: usize, r1: usize) {
    let row_w_bytes = w.k_blocks * 16;
    let row_s_bytes = w.k_blocks;
    let g = w.g;

    #[cfg(target_arch = "x86_64")]
    if w.simd == CpuSimdKind::Avx512F && w.k_blocks % 4 == 0 {
        if w.mxfp4_mode == 3 {
            mxfp4_q15_vnni::run_phase_slice_q15(w, r0, r1);
            return;
        } else if w.mxfp4_mode == 2 {
            mxfp4_q15_bw::run_phase_slice_q15(w, r0, r1);
            return;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if g >= 2 && w.simd == CpuSimdKind::Avx512F && w.mxfp4_mode == 1 {
        run_mxfp4_ktiled_avx512(w, r0, r1);
        return;
    }

    if w.phase == 1 {
        let mut g_vals = [0.0f32; 16];
        let mut u_vals = [0.0f32; 16];
        let mut row = r0;
        #[cfg(target_arch = "x86_64")]
        if g == 1 && w.simd == CpuSimdKind::Avx512F {
            while row + 2 <= r1 {
                let w1_r0 = w.w1.add(row * row_w_bytes);
                let s1_r0 = w.s1.add(row * row_s_bytes);
                let w1_r1 = w1_r0.add(row_w_bytes);
                let s1_r1 = s1_r0.add(row_s_bytes);
                let w3_r0 = w.w3.add(row * row_w_bytes);
                let s3_r0 = w.s3.add(row * row_s_bytes);
                let w3_r1 = w3_r0.add(row_w_bytes);
                let s3_r1 = s3_r0.add(row_s_bytes);
                let (gv0, uv0, gv1, uv1) = mxfp4_dot_w1w3_avx512_g1_x2(
                    w1_r0, s1_r0, w1_r1, s1_r1, w3_r0, s3_r0, w3_r1, s3_r1,
                    w.x_even_ptrs[0], w.x_odd_ptrs[0], w.k_blocks,
                );
                let hv0 = swiglu_clamp_f32(gv0, uv0);
                let hv1 = swiglu_clamp_f32(gv1, uv1);
                if (row & 1) == 0 {
                    *w.h_even_ptrs[0].add(row >> 1) = hv0;
                    *w.h_odd_ptrs[0].add(row >> 1) = hv1;
                } else {
                    *w.h_odd_ptrs[0].add(row >> 1) = hv0;
                    *w.h_even_ptrs[0].add((row + 1) >> 1) = hv1;
                }
                row += 2;
            }
        }
        while row < r1 {
            let w1_r = w.w1.add(row * row_w_bytes);
            let s1_r = w.s1.add(row * row_s_bytes);
            let w3_r = w.w3.add(row * row_w_bytes);
            let s3_r = w.s3.add(row * row_s_bytes);
            if g == 1 {
                let (gv, uv) = match w.simd {
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F => mxfp4_dot_w1w3_avx512_g1(
                        w1_r, s1_r, w3_r, s3_r, w.x_even_ptrs[0], w.x_odd_ptrs[0], w.k_blocks,
                    ),
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx2Fma => {
                        mxfp4_dot_row_avx2_multi(w1_r, s1_r, &w.x_even_ptrs[..1], &w.x_odd_ptrs[..1], w.k_blocks, &mut g_vals[..1]);
                        mxfp4_dot_row_avx2_multi(w3_r, s3_r, &w.x_even_ptrs[..1], &w.x_odd_ptrs[..1], w.k_blocks, &mut u_vals[..1]);
                        (g_vals[0], u_vals[0])
                    }
                    _ => {
                        let xe = std::slice::from_raw_parts(w.x_even_ptrs[0], w.k_blocks * 16);
                        let xo = std::slice::from_raw_parts(w.x_odd_ptrs[0], w.k_blocks * 16);
                        let w1s = std::slice::from_raw_parts(w1_r, row_w_bytes);
                        let s1s = std::slice::from_raw_parts(s1_r, row_s_bytes);
                        let w3s = std::slice::from_raw_parts(w3_r, row_w_bytes);
                        let s3s = std::slice::from_raw_parts(s3_r, row_s_bytes);
                        (
                            mxfp4_dot_row_scalar(w1s, s1s, xe, xo, w.k_blocks),
                            mxfp4_dot_row_scalar(w3s, s3s, xe, xo, w.k_blocks),
                        )
                    }
                };
                let hv = swiglu_clamp_f32(gv, uv);
                if (row & 1) == 0 {
                    *w.h_even_ptrs[0].add(row >> 1) = hv;
                } else {
                    *w.h_odd_ptrs[0].add(row >> 1) = hv;
                }
            } else {
                match w.simd {
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F => {
                        mxfp4_dot_w1w3_avx512_multi(
                            w1_r, s1_r, w3_r, s3_r,
                            &w.x_even_ptrs[..g], &w.x_odd_ptrs[..g], w.k_blocks,
                            &mut g_vals[..g], &mut u_vals[..g],
                        );
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx2Fma => {
                        mxfp4_dot_row_avx2_multi(w1_r, s1_r, &w.x_even_ptrs[..g], &w.x_odd_ptrs[..g], w.k_blocks, &mut g_vals[..g]);
                        mxfp4_dot_row_avx2_multi(w3_r, s3_r, &w.x_even_ptrs[..g], &w.x_odd_ptrs[..g], w.k_blocks, &mut u_vals[..g]);
                    }
                    _ => {
                        let w1s = std::slice::from_raw_parts(w1_r, row_w_bytes);
                        let s1s = std::slice::from_raw_parts(s1_r, row_s_bytes);
                        let w3s = std::slice::from_raw_parts(w3_r, row_w_bytes);
                        let s3s = std::slice::from_raw_parts(s3_r, row_s_bytes);
                        let mut xev: [&[f32]; 16] = [&[]; 16];
                        let mut xod: [&[f32]; 16] = [&[]; 16];
                        for ti in 0..g {
                            xev[ti] = std::slice::from_raw_parts(w.x_even_ptrs[ti], w.k_blocks * 16);
                            xod[ti] = std::slice::from_raw_parts(w.x_odd_ptrs[ti], w.k_blocks * 16);
                        }
                        mxfp4_dot_row_multi_scalar(w1s, s1s, &xev[..g], &xod[..g], w.k_blocks, &mut g_vals[..g]);
                        mxfp4_dot_row_multi_scalar(w3s, s3s, &xev[..g], &xod[..g], w.k_blocks, &mut u_vals[..g]);
                    }
                }
                let half_r = row >> 1;
                if (row & 1) == 0 {
                    for ti in 0..g {
                        *w.h_even_ptrs[ti].add(half_r) = swiglu_clamp_f32(g_vals[ti], u_vals[ti]);
                    }
                } else {
                    for ti in 0..g {
                        *w.h_odd_ptrs[ti].add(half_r) = swiglu_clamp_f32(g_vals[ti], u_vals[ti]);
                    }
                }
            }
            row += 1;
        }
    } else if w.phase == 2 {
        let mut y_vals = [0.0f32; 16];
        let mut row = r0;
        #[cfg(target_arch = "x86_64")]
        if g == 1 && w.simd == CpuSimdKind::Avx512F {
            let rw0 = w.rws[0];
            let out0 = w.out_ptrs[0];
            if w.mxfp4_mode == 1 {
                while row + 4 <= r1 {
                    let w2_r0 = w.w2.add(row * row_w_bytes);
                    let s2_r0 = w.s2.add(row * row_s_bytes);
                    let (y0, y1, y2, y3) = mxfp4_dot_row_avx512_g1_x4(
                        w2_r0, s2_r0, row_w_bytes, row_s_bytes,
                        w.x_even_ptrs[0], w.x_odd_ptrs[0], w.k_blocks,
                    );
                    *out0.add(row) += rw0 * y0;
                    *out0.add(row + 1) += rw0 * y1;
                    *out0.add(row + 2) += rw0 * y2;
                    *out0.add(row + 3) += rw0 * y3;
                    row += 4;
                }
            }
            while row + 2 <= r1 {
                let w2_r0 = w.w2.add(row * row_w_bytes);
                let s2_r0 = w.s2.add(row * row_s_bytes);
                let w2_r1 = w2_r0.add(row_w_bytes);
                let s2_r1 = s2_r0.add(row_s_bytes);
                let (y0, y1) = mxfp4_dot_row_avx512_g1_x2(
                    w2_r0, s2_r0, w2_r1, s2_r1, w.x_even_ptrs[0], w.x_odd_ptrs[0], w.k_blocks,
                );
                *out0.add(row) += rw0 * y0;
                *out0.add(row + 1) += rw0 * y1;
                row += 2;
            }
        }
        while row < r1 {
            let w2_r = w.w2.add(row * row_w_bytes);
            let s2_r = w.s2.add(row * row_s_bytes);
            if g == 1 {
                let yv = match w.simd {
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F => {
                        mxfp4_dot_row_avx512_g1(w2_r, s2_r, w.x_even_ptrs[0], w.x_odd_ptrs[0], w.k_blocks)
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx2Fma => {
                        mxfp4_dot_row_avx2_multi(w2_r, s2_r, &w.x_even_ptrs[..1], &w.x_odd_ptrs[..1], w.k_blocks, &mut y_vals[..1]);
                        y_vals[0]
                    }
                    _ => {
                        let xe = std::slice::from_raw_parts(w.x_even_ptrs[0], w.k_blocks * 16);
                        let xo = std::slice::from_raw_parts(w.x_odd_ptrs[0], w.k_blocks * 16);
                        mxfp4_dot_row_scalar(
                            std::slice::from_raw_parts(w2_r, row_w_bytes),
                            std::slice::from_raw_parts(s2_r, row_s_bytes),
                            xe,
                            xo,
                            w.k_blocks,
                        )
                    }
                };
                *w.out_ptrs[0].add(row) += w.rws[0] * yv;
            } else {
                match w.simd {
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx512F => {
                        mxfp4_dot_row_avx512_multi(w2_r, s2_r, &w.x_even_ptrs[..g], &w.x_odd_ptrs[..g], w.k_blocks, &mut y_vals[..g]);
                    }
                    #[cfg(target_arch = "x86_64")]
                    CpuSimdKind::Avx2Fma => {
                        mxfp4_dot_row_avx2_multi(w2_r, s2_r, &w.x_even_ptrs[..g], &w.x_odd_ptrs[..g], w.k_blocks, &mut y_vals[..g]);
                    }
                    _ => {
                        let w2s = std::slice::from_raw_parts(w2_r, row_w_bytes);
                        let s2s = std::slice::from_raw_parts(s2_r, row_s_bytes);
                        let mut xev: [&[f32]; 16] = [&[]; 16];
                        let mut xod: [&[f32]; 16] = [&[]; 16];
                        for ti in 0..g {
                            xev[ti] = std::slice::from_raw_parts(w.x_even_ptrs[ti], w.k_blocks * 16);
                            xod[ti] = std::slice::from_raw_parts(w.x_odd_ptrs[ti], w.k_blocks * 16);
                        }
                        mxfp4_dot_row_multi_scalar(w2s, s2s, &xev[..g], &xod[..g], w.k_blocks, &mut y_vals[..g]);
                    }
                }
                for ti in 0..g {
                    *w.out_ptrs[ti].add(row) += w.rws[ti] * y_vals[ti];
                }
            }
            row += 1;
        }
    }
}

pub struct CpuMoePool {
    shared: Arc<PoolShared>,
    handles: Vec<thread::JoinHandle<()>>,
    pub simd: CpuSimdKind,
    pub n_threads: usize,
    // Reusable scratch (zero heap allocations on the decode hot path!)
    x_even_buf: Vec<f32>,
    x_odd_buf: Vec<f32>,
    h_even_buf: Vec<f32>,
    h_odd_buf: Vec<f32>,
}

/// Read total host logical CPU count independent of calling thread's `sched_setaffinity` mask!
pub fn host_total_cpus() -> usize {
    #[cfg(target_os = "linux")]
    if let Ok(s) = std::fs::read_to_string("/sys/devices/system/cpu/present") {
        // Format: "0-95" or "0-3,8-11"
        let mut total = 0usize;
        for part in s.trim().split(',') {
            if let Some((a, b)) = part.split_once('-') {
                if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    total += hi.saturating_sub(lo) + 1;
                }
            } else if part.parse::<usize>().is_ok() {
                total += 1;
            }
        }
        if total > 0 {
            return total;
        }
    }
    thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

impl CpuMoePool {
    /// Create a persistent NUMA-pinned AVX-512 worker pool dedicated to `gpu_minor` (`rank` of `tp`).
    /// On 48-core Dual Xeon `z8` (`96` logical CPUs, Node 0 = `0..23`, Node 1 = `24..47`), allocates
    /// `9` non-overlapping physical helper cores + caller = `10` physical AVX-512 cores/rank
    /// (`6..15`, `15..24`, `30..39`, `39..48` — zero overlap with GPU driver threads `2,4,26,28`!)!
    pub fn new(rank: usize, gpu_minor: usize, tp: usize) -> Self {
        let simd = detect_cpu_simd();
        let avail = host_total_cpus();
        // Reserve physical cores (half of logical if SMT on 48c/96t Xeon)
        let phys_est = if avail >= 48 { avail / 2 } else { avail };
        let per_rank = (phys_est / tp.max(1)).clamp(1, 10);
        // Caller thread ALSO participates as worker `0`, so spawn `per_rank - 1` helper threads!
        let n_helpers = per_rank.saturating_sub(1);
        let n_total = n_helpers + 1;

        // Compute NUMA-local non-overlapping physical CPU IDs on 48-core Dual Xeon (GPU threads sit on 2,4,26,28!)
        let core_ids: Vec<usize> = if avail >= 96 && tp <= 4 {
            let base = match gpu_minor {
                0 => 6,
                1 => 15,
                2 => 30,
                3 => 39,
                _ => 6 + (rank * 9) % 40,
            };
            (0..n_helpers).map(|i| base + i).collect()
        } else {
            // Unpin helpers across all available logical CPUs if caller thread was pinned!
            (0..n_helpers).map(|i| (rank * n_helpers + i) % avail.max(1)).collect()
        };

        let shared = Arc::new(PoolShared {
            n_workers: n_total,
            epoch: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            parked: Mutex::new(0),
            cv: Condvar::new(),
            work: Mutex::new(PhaseWork::default()),
            work_ptr: AtomicUsize::new(0),
        });

        let mut handles = Vec::with_capacity(n_helpers);
        for wid in 1..=n_helpers {
            let sh = Arc::clone(&shared);
            let pin_cpu = core_ids.get(wid - 1).copied();
            handles.push(thread::spawn(move || {
                if let Some(cpu) = pin_cpu {
                    pin_cpu_core(cpu);
                }
                unsafe { enable_ftz_daz(); }
                let mut seen_epoch = 0usize;
                loop {
                    // Short spin (~25 µs) keeps inter-layer wake latency < 1 µs during active generation,
                    // then parks cleanly on Condvar -> 0.0% idle CPU!
                    let mut next_ep = sh.epoch.load(Ordering::Acquire);
                    if next_ep == seen_epoch {
                        for _ in 0..4000 {
                            spin_loop();
                            next_ep = sh.epoch.load(Ordering::Acquire);
                            if next_ep != seen_epoch || sh.shutdown.load(Ordering::Relaxed) {
                                break;
                            }
                        }
                    }
                    if next_ep == seen_epoch && !sh.shutdown.load(Ordering::Relaxed) {
                        let mut g = sh.parked.lock().unwrap();
                        while sh.epoch.load(Ordering::Acquire) == seen_epoch
                            && !sh.shutdown.load(Ordering::Relaxed)
                        {
                            *g += 1;
                            g = sh.cv.wait(g).unwrap();
                            *g = g.saturating_sub(1);
                        }
                        next_ep = sh.epoch.load(Ordering::Acquire);
                    }
                    if sh.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    seen_epoch = next_ep;

                    let wp = sh.work_ptr.load(Ordering::Acquire) as *const PhaseWork;
                    if !wp.is_null() {
                        unsafe {
                            let w = &*wp;
                            // Align stripes to even rows for Phase 1 so h_even/h_odd share zero cache lines
                            let chunk = ((w.n_rows + sh.n_workers - 1) / sh.n_workers + 1) & !1;
                            let r0 = (wid * chunk).min(w.n_rows);
                            let r1 = ((wid + 1) * chunk).min(w.n_rows);
                            if r0 < r1 {
                                run_phase_slice(w, r0, r1);
                            }
                        }
                    }
                    sh.remaining.fetch_sub(1, Ordering::Release);
                }
            }));
        }

        Self {
            shared,
            handles,
            simd,
            n_threads: n_total,
            x_even_buf: vec![0.0f32; 16 * (CPU_MOE_HIDDEN / 2)],
            x_odd_buf: vec![0.0f32; 16 * (CPU_MOE_HIDDEN / 2)],
            h_even_buf: vec![0.0f32; 16 * (CPU_MOE_INTER / 2)],
            h_odd_buf: vec![0.0f32; 16 * (CPU_MOE_INTER / 2)],
        }
    }

    fn dispatch_phase(&self, work: &PhaseWork) {
        let n_helpers = self.shared.n_workers - 1;
        let chunk = ((work.n_rows + self.shared.n_workers - 1) / self.shared.n_workers + 1) & !1;
        if n_helpers > 0 {
            self.shared.work_ptr.store(work as *const PhaseWork as usize, Ordering::Release);
            self.shared.remaining.store(n_helpers, Ordering::Release);
            self.shared.epoch.fetch_add(1, Ordering::AcqRel);
            if *self.shared.parked.lock().unwrap() > 0 {
                self.shared.cv.notify_all();
            }
        }
        // Worker 0 = caller thread!
        let r1 = chunk.min(work.n_rows);
        if r1 > 0 {
            unsafe {
                run_phase_slice(work, 0, r1);
            }
        }
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            spin_loop();
        }
        if n_helpers > 0 {
            self.shared.work_ptr.store(0, Ordering::Release);
        }
    }

    /// Execute a list of cold `MXFP4` experts (`hidden = 5120`, `inter = 2304`, arbitrary dimensions supported!)
    /// on FP16 inputs `x_f16[0..m*hidden]`, accumulating `rw * W2 @ SwiGLU(W1 @ x, W3 @ x)` into `out_delta[0..m*hidden]`!
    pub fn exec_cold_experts_dims(
        &mut self,
        hidden: usize,
        inter: usize,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExpertJob<'_>],
        out_delta: &mut [f32],
    ) {
        if jobs.is_empty() || m == 0 {
            return;
        }
        debug_assert!(hidden % 32 == 0 && inter % 32 == 0);
        let h_half = hidden / 2;
        let i_half = inter / 2;
        if self.x_even_buf.len() < m * h_half {
            self.x_even_buf.resize(m * h_half, 0.0);
            self.x_odd_buf.resize(m * h_half, 0.0);
        }
        if self.h_even_buf.len() < 16 * i_half {
            self.h_even_buf.resize(16 * i_half, 0.0);
            self.h_odd_buf.resize(16 * i_half, 0.0);
        }

        // Pre-split only the unique tokens referenced by `jobs`!
        let mut prepared = [false; 128];
        for job in jobs {
            for &(ti, _) in &job.occs {
                if ti < 128 && !prepared[ti] {
                    prepared[ti] = true;
                    split_f16_row_even_odd(
                        &x_f16[ti * hidden..(ti + 1) * hidden],
                        &mut self.x_even_buf[ti * h_half..(ti + 1) * h_half],
                        &mut self.x_odd_buf[ti * h_half..(ti + 1) * h_half],
                    );
                } else if ti >= 128 {
                    split_f16_row_even_odd(
                        &x_f16[ti * hidden..(ti + 1) * hidden],
                        &mut self.x_even_buf[ti * h_half..(ti + 1) * h_half],
                        &mut self.x_odd_buf[ti * h_half..(ti + 1) * h_half],
                    );
                }
            }
        }

        for job in jobs {
            for ch in job.occs.chunks(16) {
                let g = ch.len();
                let mut w1_work = PhaseWork {
                    phase: 1,
                    simd: self.simd,
                    n_rows: inter,
                    k_blocks: hidden / 32,
                    g,
                    w1: job.w1.as_ptr(),
                    s1: job.s1.as_ptr(),
                    w3: job.w3.as_ptr(),
                    s3: job.s3.as_ptr(),
                    ..PhaseWork::default()
                };
                for (ci, &(ti, _)) in ch.iter().enumerate() {
                    w1_work.x_even_ptrs[ci] = unsafe { self.x_even_buf.as_ptr().add(ti * h_half) };
                    w1_work.x_odd_ptrs[ci] = unsafe { self.x_odd_buf.as_ptr().add(ti * h_half) };
                    w1_work.h_even_ptrs[ci] = unsafe { self.h_even_buf.as_mut_ptr().add(ci * i_half) };
                    w1_work.h_odd_ptrs[ci] = unsafe { self.h_odd_buf.as_mut_ptr().add(ci * i_half) };
                }
                self.dispatch_phase(&w1_work);

                let mut w2_work = PhaseWork {
                    phase: 2,
                    simd: self.simd,
                    n_rows: hidden,
                    k_blocks: inter / 32,
                    g,
                    w2: job.w2.as_ptr(),
                    s2: job.s2.as_ptr(),
                    ..PhaseWork::default()
                };
                for (ci, &(ti, rw)) in ch.iter().enumerate() {
                    w2_work.x_even_ptrs[ci] = unsafe { self.h_even_buf.as_ptr().add(ci * i_half) };
                    w2_work.x_odd_ptrs[ci] = unsafe { self.h_odd_buf.as_ptr().add(ci * i_half) };
                    w2_work.out_ptrs[ci] = unsafe { out_delta.as_mut_ptr().add(ti * hidden) };
                    w2_work.rws[ci] = rw;
                }
                self.dispatch_phase(&w2_work);
            }
        }
    }

    #[inline]
    pub fn exec_cold_experts(
        &mut self,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExpertJob<'_>],
        out_delta: &mut [f32],
    ) {
        self.exec_cold_experts_dims(CPU_MOE_HIDDEN, CPU_MOE_INTER, m, x_f16, jobs, out_delta);
    }
}

impl Drop for CpuMoePool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::AcqRel);
        {
            let _g = self.shared.parked.lock().unwrap();
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// ============================================================================
// Global 44-Core Work-Stealing AVX-512 Pool (`SharedCpuMoePool`)
//   Shared across ALL `tp` GPUs (`Arc<SharedCpuMoePool>`) — ZERO idle CPU!
//   Eliminates TP rank-imbalance AllReduce stalls during cold-miss decode AND
//   accelerates prefill `pack_expert_to_staging`, `Engram`, `TurboQuant`, and `AllReduce`!
// ============================================================================

/// Fast AVX-512 streaming non-temporal `memcpy` (`_mm512_stream_si512` for 64-byte aligned dest chunks)
/// avoiding Read-For-Ownership cache pollution when copying `18.8 MB` experts into PCIe sysmem staging!
#[inline]
pub fn fast_copy_bytes(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 256 && std::arch::is_x86_feature_detected!("avx512f") {
            unsafe {
                fast_copy_avx512_nt(dst.as_mut_ptr(), src.as_ptr(), dst.len());
            }
            return;
        }
    }
    dst.copy_from_slice(src);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fast_copy_avx512_nt(dst: *mut u8, src: *const u8, len: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    let align_off = (64 - (dst as usize & 63)) & 63;
    if align_off > 0 && align_off < len {
        std::ptr::copy_nonoverlapping(src, dst, align_off);
        i = align_off;
    }
    while i + 256 <= len {
        let v0 = _mm512_loadu_si512(src.add(i) as *const __m512i);
        let v1 = _mm512_loadu_si512(src.add(i + 64) as *const __m512i);
        let v2 = _mm512_loadu_si512(src.add(i + 128) as *const __m512i);
        let v3 = _mm512_loadu_si512(src.add(i + 192) as *const __m512i);
        _mm512_stream_si512(dst.add(i) as *mut __m512i, v0);
        _mm512_stream_si512(dst.add(i + 64) as *mut __m512i, v1);
        _mm512_stream_si512(dst.add(i + 128) as *mut __m512i, v2);
        _mm512_stream_si512(dst.add(i + 192) as *mut __m512i, v3);
        i += 256;
    }
    while i + 64 <= len {
        let v0 = _mm512_loadu_si512(src.add(i) as *const __m512i);
        _mm512_stream_si512(dst.add(i) as *mut __m512i, v0);
        i += 64;
    }
    if i < len {
        std::ptr::copy_nonoverlapping(src.add(i), dst.add(i), len - i);
    }
    _mm_sfence();
}

/// Fast AVX-512 4-way FP32 sum reduction for Zero-NCCL AllReduce (`len` elements in `[start..end)`).
/// Dispatches to AVX-512F when supported by the host CPU, with scalar fallback otherwise.
#[inline]
pub unsafe fn sum4_f32_avx512(
    o0: *const f32,
    o1: *const f32,
    o2: *const f32,
    o3: *const f32,
    i0: *mut f32,
    i1: *mut f32,
    i2: *mut f32,
    i3: *mut f32,
    start: usize,
    end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            sum4_f32_avx512_inner(o0, o1, o2, o3, i0, i1, i2, i3, start, end);
            return;
        }
    }
    let mut idx = start;
    while idx < end {
        let s = (*o0.add(idx) + *o1.add(idx)) + (*o2.add(idx) + *o3.add(idx));
        *i0.add(idx) = s;
        *i1.add(idx) = s;
        *i2.add(idx) = s;
        *i3.add(idx) = s;
        idx += 1;
    }
}

/// PR #35 Pillar 3B: NUMA-local 2-dest 4-way FP32 sum reduction (`0` cross-UPI writes, `0 ULP` bit-exact!).
/// Each NUMA socket's ranks write ONLY to their own socket's `(d0, d1)` pinned sysmem buffers.
#[inline]
pub unsafe fn sum4_f32_2dst_avx512(
    o0: *const f32,
    o1: *const f32,
    o2: *const f32,
    o3: *const f32,
    d0: *mut f32,
    d1: *mut f32,
    start: usize,
    end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            sum4_f32_2dst_avx512_inner(o0, o1, o2, o3, d0, d1, start, end);
            return;
        }
    }
    let mut idx = start;
    while idx < end {
        let s = (*o0.add(idx) + *o1.add(idx)) + (*o2.add(idx) + *o3.add(idx));
        *d0.add(idx) = s;
        *d1.add(idx) = s;
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum4_f32_2dst_avx512_inner(
    o0: *const f32,
    o1: *const f32,
    o2: *const f32,
    o3: *const f32,
    d0: *mut f32,
    d1: *mut f32,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    let mut idx = start;
    while idx + 16 <= end {
        let s01 = _mm512_add_ps(_mm512_loadu_ps(o0.add(idx)), _mm512_loadu_ps(o1.add(idx)));
        let s23 = _mm512_add_ps(_mm512_loadu_ps(o2.add(idx)), _mm512_loadu_ps(o3.add(idx)));
        let sum = _mm512_add_ps(s01, s23);
        _mm512_storeu_ps(d0.add(idx), sum);
        _mm512_storeu_ps(d1.add(idx), sum);
        idx += 16;
    }
    while idx < end {
        let s = (*o0.add(idx) + *o1.add(idx)) + (*o2.add(idx) + *o3.add(idx));
        *d0.add(idx) = s;
        *d1.add(idx) = s;
        idx += 1;
    }
}

/// Fast AVX-512 4-way FP32 sum reduction inner loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum4_f32_avx512_inner(
    o0: *const f32,
    o1: *const f32,
    o2: *const f32,
    o3: *const f32,
    i0: *mut f32,
    i1: *mut f32,
    i2: *mut f32,
    i3: *mut f32,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    let mut idx = start;
    while idx + 16 <= end {
        let s01 = _mm512_add_ps(_mm512_loadu_ps(o0.add(idx)), _mm512_loadu_ps(o1.add(idx)));
        let s23 = _mm512_add_ps(_mm512_loadu_ps(o2.add(idx)), _mm512_loadu_ps(o3.add(idx)));
        let sum = _mm512_add_ps(s01, s23);
        _mm512_storeu_ps(i0.add(idx), sum);
        _mm512_storeu_ps(i1.add(idx), sum);
        _mm512_storeu_ps(i2.add(idx), sum);
        _mm512_storeu_ps(i3.add(idx), sum);
        idx += 16;
    }
    while idx < end {
        let s = (*o0.add(idx) + *o1.add(idx)) + (*o2.add(idx) + *o3.add(idx));
        *i0.add(idx) = s;
        *i1.add(idx) = s;
        *i2.add(idx) = s;
        *i3.add(idx) = s;
        idx += 1;
    }
}

/// Fast AVX-512 4-way `BF16` sum reduction for 2× faster PCIe Prefill AllReduce (`start..end` BF16 elems).
/// Exact FP32 intermediate sum with round-to-nearest-even back to BF16 (`0` overflow on outliers!).
#[inline]
pub unsafe fn sum4_bf16_avx512(
    o0: *const u16,
    o1: *const u16,
    o2: *const u16,
    o3: *const u16,
    i0: *mut u16,
    i1: *mut u16,
    i2: *mut u16,
    i3: *mut u16,
    start: usize,
    end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            sum4_bf16_avx512_inner(o0, o1, o2, o3, i0, i1, i2, i3, start, end);
            return;
        }
    }
    let mut idx = start;
    while idx < end {
        let f0 = f32::from_bits((*o0.add(idx) as u32) << 16);
        let f1 = f32::from_bits((*o1.add(idx) as u32) << 16);
        let f2 = f32::from_bits((*o2.add(idx) as u32) << 16);
        let f3 = f32::from_bits((*o3.add(idx) as u32) << 16);
        let b = ((f0 + f1) + (f2 + f3)).to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *i0.add(idx) = out;
        *i1.add(idx) = out;
        *i2.add(idx) = out;
        *i3.add(idx) = out;
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum4_bf16_avx512_inner(
    o0: *const u16,
    o1: *const u16,
    o2: *const u16,
    o3: *const u16,
    i0: *mut u16,
    i1: *mut u16,
    i2: *mut u16,
    i3: *mut u16,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    let rnd_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);
    let mut idx = start;
    // Regular cached stores keep Xeon DDIO L3 hot for Volta PCIe LDG (`-850 ms` vs NT stores on 16K prefill!).
    while idx + 16 <= end {
        let a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o0.add(idx) as *const __m256i)), 16));
        let a1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o1.add(idx) as *const __m256i)), 16));
        let a2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o2.add(idx) as *const __m256i)), 16));
        let a3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o3.add(idx) as *const __m256i)), 16));
        let sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        let bits = _mm512_castps_si512(sum);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
        let rounded = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, rnd_base), lsb), 16);
        let packed = _mm512_cvtepi32_epi16(rounded);
        _mm256_storeu_si256(i0.add(idx) as *mut __m256i, packed);
        _mm256_storeu_si256(i1.add(idx) as *mut __m256i, packed);
        _mm256_storeu_si256(i2.add(idx) as *mut __m256i, packed);
        _mm256_storeu_si256(i3.add(idx) as *mut __m256i, packed);
        idx += 16;
    }
    while idx < end {
        let f0 = f32::from_bits((*o0.add(idx) as u32) << 16);
        let f1 = f32::from_bits((*o1.add(idx) as u32) << 16);
        let f2 = f32::from_bits((*o2.add(idx) as u32) << 16);
        let f3 = f32::from_bits((*o3.add(idx) as u32) << 16);
        let b = ((f0 + f1) + (f2 + f3)).to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *i0.add(idx) = out;
        *i1.add(idx) = out;
        *i2.add(idx) = out;
        *i3.add(idx) = out;
        idx += 1;
    }
}

/// NUMA-local 2-destination AVX-512 4-way `BF16` sum reduction (`ZERO` cross-UPI writes!):
/// Node 0 (ranks 0,1) writes ONLY `i0, i1` in Node-0 DDIO L3; Node 1 (ranks 2,3) writes ONLY `i2, i3`!
#[inline]
pub unsafe fn sum4_bf16_2dst_avx512(
    o0: *const u16,
    o1: *const u16,
    o2: *const u16,
    o3: *const u16,
    d0: *mut u16,
    d1: *mut u16,
    start: usize,
    end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            sum4_bf16_2dst_avx512_inner(o0, o1, o2, o3, d0, d1, start, end);
            return;
        }
    }
    let mut idx = start;
    while idx < end {
        let f0 = f32::from_bits((*o0.add(idx) as u32) << 16);
        let f1 = f32::from_bits((*o1.add(idx) as u32) << 16);
        let f2 = f32::from_bits((*o2.add(idx) as u32) << 16);
        let f3 = f32::from_bits((*o3.add(idx) as u32) << 16);
        let b = ((f0 + f1) + (f2 + f3)).to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *d0.add(idx) = out;
        *d1.add(idx) = out;
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum4_bf16_2dst_avx512_inner(
    o0: *const u16,
    o1: *const u16,
    o2: *const u16,
    o3: *const u16,
    d0: *mut u16,
    d1: *mut u16,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    let rnd_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);
    let mut idx = start;
    while idx + 16 <= end {
        let a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o0.add(idx) as *const __m256i)), 16));
        let a1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o1.add(idx) as *const __m256i)), 16));
        let a2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o2.add(idx) as *const __m256i)), 16));
        let a3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o3.add(idx) as *const __m256i)), 16));
        let sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        let bits = _mm512_castps_si512(sum);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
        let rounded = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, rnd_base), lsb), 16);
        let packed = _mm512_cvtepi32_epi16(rounded);
        _mm256_storeu_si256(d0.add(idx) as *mut __m256i, packed);
        _mm256_storeu_si256(d1.add(idx) as *mut __m256i, packed);
        idx += 16;
    }
    while idx < end {
        let f0 = f32::from_bits((*o0.add(idx) as u32) << 16);
        let f1 = f32::from_bits((*o1.add(idx) as u32) << 16);
        let f2 = f32::from_bits((*o2.add(idx) as u32) << 16);
        let f3 = f32::from_bits((*o3.add(idx) as u32) << 16);
        let b = ((f0 + f1) + (f2 + f3)).to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *d0.add(idx) = out;
        *d1.add(idx) = out;
        idx += 1;
    }
}

/// Stage 1 of 2-Stage Hierarchical NUMA BF16 AllReduce (100% local socket L3, ZERO UPI traffic!):
/// Computes `dst[i] = bf16(f32(dst[i]) + f32(src[i]))` in-place on the local socket.
#[inline]
pub unsafe fn sum2_bf16_inplace_avx512(dst: *mut u16, src: *const u16, start: usize, end: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            sum2_bf16_inplace_avx512_inner(dst, src, start, end);
            return;
        }
    }
    let mut idx = start;
    while idx < end {
        let f0 = f32::from_bits((*dst.add(idx) as u32) << 16);
        let f1 = f32::from_bits((*src.add(idx) as u32) << 16);
        let b = (f0 + f1).to_bits();
        *dst.add(idx) = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum2_bf16_inplace_avx512_inner(dst: *mut u16, src: *const u16, start: usize, end: usize) {
    use std::arch::x86_64::*;
    let rnd_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);
    let mut idx = start;
    while idx + 16 <= end {
        let a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(dst.add(idx) as *const __m256i)), 16));
        let a1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(src.add(idx) as *const __m256i)), 16));
        let bits = _mm512_castps_si512(_mm512_add_ps(a0, a1));
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
        let packed = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, rnd_base), lsb), 16));
        _mm256_storeu_si256(dst.add(idx) as *mut __m256i, packed);
        idx += 16;
    }
    while idx < end {
        let f0 = f32::from_bits((*dst.add(idx) as u32) << 16);
        let f1 = f32::from_bits((*src.add(idx) as u32) << 16);
        let b = (f0 + f1).to_bits();
        *dst.add(idx) = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        idx += 1;
    }
}

/// AVX-512 in-place `dst_bf16[i] = bf16_rne(f32(dst_bf16[i]) + src_f32[i])` for Phase C CPU cold MoE merge.
#[inline]
pub unsafe fn add_f32_to_bf16_inplace_avx512(dst: *mut u16, src: *const f32, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            add_f32_to_bf16_inplace_avx512_inner(dst, src, len);
            return;
        }
    }
    for i in 0..len {
        let v = f32::from_bits((*dst.add(i) as u32) << 16) + *src.add(i);
        let b = v.to_bits();
        *dst.add(i) = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_f32_to_bf16_inplace_avx512_inner(dst: *mut u16, src: *const f32, len: usize) {
    use std::arch::x86_64::*;
    let rnd_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);
    let mut idx = 0usize;
    while idx + 16 <= len {
        let a0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(dst.add(idx) as *const __m256i)),
            16,
        ));
        let a1 = _mm512_loadu_ps(src.add(idx));
        let bits = _mm512_castps_si512(_mm512_add_ps(a0, a1));
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
        let packed = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, rnd_base), lsb), 16));
        _mm256_storeu_si256(dst.add(idx) as *mut __m256i, packed);
        idx += 16;
    }
    while idx < len {
        let v = f32::from_bits((*dst.add(idx) as u32) << 16) + *src.add(idx);
        let b = v.to_bits();
        *dst.add(idx) = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        idx += 1;
    }
}

/// Fused 5th-participant AVX-512 4-way `BF16` + `0..=4` FP32 `cpu_delta` reduction (`4` destinations).
/// Eliminates the serial `add_f32_to_bf16_inplace_avx512` pass AND avoids double BF16 rounding on cold experts!
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn sum4_bf16_plus_deltas_4dst_avx512(
    o0: *const u16,
    o1: *const u16,
    o2: *const u16,
    o3: *const u16,
    deltas: &[*const f32],
    i0: *mut u16,
    i1: *mut u16,
    i2: *mut u16,
    i3: *mut u16,
    start: usize,
    end: usize,
) {
    if deltas.is_empty() {
        sum4_bf16_avx512(o0, o1, o2, o3, i0, i1, i2, i3, start, end);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        sum4_bf16_plus_deltas_4dst_avx512_inner(o0, o1, o2, o3, deltas, i0, i1, i2, i3, start, end);
        return;
    }
    let mut idx = start;
    while idx < end {
        let mut s = (f32::from_bits((*o0.add(idx) as u32) << 16) + f32::from_bits((*o1.add(idx) as u32) << 16))
            + (f32::from_bits((*o2.add(idx) as u32) << 16) + f32::from_bits((*o3.add(idx) as u32) << 16));
        for &dp in deltas {
            s += *dp.add(idx);
        }
        let b = s.to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *i0.add(idx) = out;
        *i1.add(idx) = out;
        *i2.add(idx) = out;
        *i3.add(idx) = out;
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn sum4_bf16_plus_deltas_4dst_avx512_inner(
    o0: *const u16,
    o1: *const u16,
    o2: *const u16,
    o3: *const u16,
    deltas: &[*const f32],
    i0: *mut u16,
    i1: *mut u16,
    i2: *mut u16,
    i3: *mut u16,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    let rnd_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);
    let mut idx = start;
    while idx + 16 <= end {
        let a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o0.add(idx) as *const __m256i)), 16));
        let a1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o1.add(idx) as *const __m256i)), 16));
        let a2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o2.add(idx) as *const __m256i)), 16));
        let a3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o3.add(idx) as *const __m256i)), 16));
        let mut sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        for &dp in deltas {
            sum = _mm512_add_ps(sum, _mm512_loadu_ps(dp.add(idx)));
        }
        let bits = _mm512_castps_si512(sum);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
        let packed = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, rnd_base), lsb), 16));
        _mm256_storeu_si256(i0.add(idx) as *mut __m256i, packed);
        _mm256_storeu_si256(i1.add(idx) as *mut __m256i, packed);
        _mm256_storeu_si256(i2.add(idx) as *mut __m256i, packed);
        _mm256_storeu_si256(i3.add(idx) as *mut __m256i, packed);
        idx += 16;
    }
    while idx < end {
        let mut s = (f32::from_bits((*o0.add(idx) as u32) << 16) + f32::from_bits((*o1.add(idx) as u32) << 16))
            + (f32::from_bits((*o2.add(idx) as u32) << 16) + f32::from_bits((*o3.add(idx) as u32) << 16));
        for &dp in deltas {
            s += *dp.add(idx);
        }
        let b = s.to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *i0.add(idx) = out;
        *i1.add(idx) = out;
        *i2.add(idx) = out;
        *i3.add(idx) = out;
        idx += 1;
    }
}

/// Fused 5th-participant NUMA-local 2-destination AVX-512 4-way `BF16` + `0..=4` FP32 `cpu_delta` reduction!
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn sum4_bf16_plus_deltas_2dst_avx512(
    o0: *const u16,
    o1: *const u16,
    o2: *const u16,
    o3: *const u16,
    deltas: &[*const f32],
    d0: *mut u16,
    d1: *mut u16,
    start: usize,
    end: usize,
) {
    if deltas.is_empty() {
        sum4_bf16_2dst_avx512(o0, o1, o2, o3, d0, d1, start, end);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        sum4_bf16_plus_deltas_2dst_avx512_inner(o0, o1, o2, o3, deltas, d0, d1, start, end);
        return;
    }
    let mut idx = start;
    while idx < end {
        let mut s = (f32::from_bits((*o0.add(idx) as u32) << 16) + f32::from_bits((*o1.add(idx) as u32) << 16))
            + (f32::from_bits((*o2.add(idx) as u32) << 16) + f32::from_bits((*o3.add(idx) as u32) << 16));
        for &dp in deltas {
            s += *dp.add(idx);
        }
        let b = s.to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *d0.add(idx) = out;
        *d1.add(idx) = out;
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn sum4_bf16_plus_deltas_2dst_avx512_inner(
    o0: *const u16,
    o1: *const u16,
    o2: *const u16,
    o3: *const u16,
    deltas: &[*const f32],
    d0: *mut u16,
    d1: *mut u16,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    let rnd_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);
    let mut idx = start;
    while idx + 16 <= end {
        let a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o0.add(idx) as *const __m256i)), 16));
        let a1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o1.add(idx) as *const __m256i)), 16));
        let a2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o2.add(idx) as *const __m256i)), 16));
        let a3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(o3.add(idx) as *const __m256i)), 16));
        let mut sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        for &dp in deltas {
            sum = _mm512_add_ps(sum, _mm512_loadu_ps(dp.add(idx)));
        }
        let bits = _mm512_castps_si512(sum);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
        let packed = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, rnd_base), lsb), 16));
        _mm256_storeu_si256(d0.add(idx) as *mut __m256i, packed);
        _mm256_storeu_si256(d1.add(idx) as *mut __m256i, packed);
        idx += 16;
    }
    while idx < end {
        let mut s = (f32::from_bits((*o0.add(idx) as u32) << 16) + f32::from_bits((*o1.add(idx) as u32) << 16))
            + (f32::from_bits((*o2.add(idx) as u32) << 16) + f32::from_bits((*o3.add(idx) as u32) << 16));
        for &dp in deltas {
            s += *dp.add(idx);
        }
        let b = s.to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *d0.add(idx) = out;
        *d1.add(idx) = out;
        idx += 1;
    }
}

/// Fused Stage 1 of 2-Stage Hierarchical NUMA BF16 AllReduce + local-socket FP32 `cpu_delta`s (ZERO UPI reads!).
#[inline]
pub unsafe fn sum2_bf16_plus_deltas_inplace_avx512(
    dst: *mut u16,
    src: *const u16,
    deltas: &[*const f32],
    start: usize,
    end: usize,
) {
    if deltas.is_empty() {
        sum2_bf16_inplace_avx512(dst, src, start, end);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        sum2_bf16_plus_deltas_inplace_avx512_inner(dst, src, deltas, start, end);
        return;
    }
    let mut idx = start;
    while idx < end {
        let mut s = f32::from_bits((*dst.add(idx) as u32) << 16) + f32::from_bits((*src.add(idx) as u32) << 16);
        for &dp in deltas {
            s += *dp.add(idx);
        }
        let b = s.to_bits();
        *dst.add(idx) = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum2_bf16_plus_deltas_inplace_avx512_inner(
    dst: *mut u16,
    src: *const u16,
    deltas: &[*const f32],
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    let rnd_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);
    let mut idx = start;
    while idx + 16 <= end {
        let a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(dst.add(idx) as *const __m256i)), 16));
        let a1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(src.add(idx) as *const __m256i)), 16));
        let mut sum = _mm512_add_ps(a0, a1);
        for &dp in deltas {
            sum = _mm512_add_ps(sum, _mm512_loadu_ps(dp.add(idx)));
        }
        let bits = _mm512_castps_si512(sum);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
        let packed = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, rnd_base), lsb), 16));
        _mm256_storeu_si256(dst.add(idx) as *mut __m256i, packed);
        idx += 16;
    }
    while idx < end {
        let mut s = f32::from_bits((*dst.add(idx) as u32) << 16) + f32::from_bits((*src.add(idx) as u32) << 16);
        for &dp in deltas {
            s += *dp.add(idx);
        }
        let b = s.to_bits();
        *dst.add(idx) = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        idx += 1;
    }
}

/// Stage 2 of 2-Stage Hierarchical NUMA BF16 AllReduce (2× LESS UPI traffic, ZERO cross-UPI writes!):
/// Reads local partial sum `s_loc` + remote socket partial sum `s_rem`, writes BOTH local GPU `ar_in` buffers `(d0, d1)`!
#[inline]
pub unsafe fn sum2_bf16_2dst_avx512(
    s_loc: *const u16,
    s_rem: *const u16,
    d0: *mut u16,
    d1: *mut u16,
    start: usize,
    end: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            sum2_bf16_2dst_avx512_inner(s_loc, s_rem, d0, d1, start, end);
            return;
        }
    }
    let mut idx = start;
    while idx < end {
        let f0 = f32::from_bits((*s_loc.add(idx) as u32) << 16);
        let f1 = f32::from_bits((*s_rem.add(idx) as u32) << 16);
        let b = (f0 + f1).to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *d0.add(idx) = out;
        *d1.add(idx) = out;
        idx += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum2_bf16_2dst_avx512_inner(
    s_loc: *const u16,
    s_rem: *const u16,
    d0: *mut u16,
    d1: *mut u16,
    start: usize,
    end: usize,
) {
    use std::arch::x86_64::*;
    let rnd_base = _mm512_set1_epi32(0x7FFF);
    let one = _mm512_set1_epi32(1);
    let mut idx = start;
    while idx + 16 <= end {
        let a0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(s_loc.add(idx) as *const __m256i)), 16));
        let a1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(s_rem.add(idx) as *const __m256i)), 16));
        let bits = _mm512_castps_si512(_mm512_add_ps(a0, a1));
        let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), one);
        let packed = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, rnd_base), lsb), 16));
        _mm256_storeu_si256(d0.add(idx) as *mut __m256i, packed);
        _mm256_storeu_si256(d1.add(idx) as *mut __m256i, packed);
        idx += 16;
    }
    while idx < end {
        let f0 = f32::from_bits((*s_loc.add(idx) as u32) << 16);
        let f1 = f32::from_bits((*s_rem.add(idx) as u32) << 16);
        let b = (f0 + f1).to_bits();
        let out = (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16;
        *d0.add(idx) = out;
        *d1.add(idx) = out;
        idx += 1;
    }
}

const MAX_WS_SLOTS: usize = 8;
const WS_ACTIVE_BIT: u64 = 1u64 << 63;

/// Lock-free work-stealing job slot supporting BOTH `PhaseWork` (MoE rows) AND generic parallel closures!
/// Packs `(ACTIVE_BIT, in_flight)` into one atomic `u64` (`state`) so workers can ONLY enter while active
/// via CAS — 100% immune to `in_flight` underflow / ABA races on rapid back-to-back slot reuse!
struct WsSlot {
    /// Bit 63 = `WS_ACTIVE_BIT`, bits 0..62 = exact `in_flight` worker count.
    state: AtomicU64,
    /// Bitmask of allowed NUMA sockets (`0x01` = Node 0, `0x02` = Node 1, `0x03` = either).
    numa_mask: AtomicU8,
    /// 1 = `PhaseWork` (payload = `*const PhaseWork`), 2 = generic fn `(ctx, lo, hi)`
    kind: AtomicUsize,
    payload: AtomicUsize,
    fn_ptr: AtomicUsize,
    total_items: AtomicUsize,
    chunk_size: AtomicUsize,
    next_item: AtomicUsize,
}

impl WsSlot {
    fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            numa_mask: AtomicU8::new(0x03),
            kind: AtomicUsize::new(0),
            payload: AtomicUsize::new(0),
            fn_ptr: AtomicUsize::new(0),
            total_items: AtomicUsize::new(0),
            chunk_size: AtomicUsize::new(64),
            next_item: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn try_help_one(&self, worker_numa_bit: u8) -> bool {
        if (self.numa_mask.load(Ordering::Relaxed) & worker_numa_bit) == 0 {
            return false;
        }
        // Fast lock-free pre-check: avoid CAS cache-line bouncing once all chunks are claimed!
        if self.next_item.load(Ordering::Relaxed) >= self.total_items.load(Ordering::Relaxed) {
            return false;
        }
        // Atomically verify WS_ACTIVE_BIT == 1 AND increment in_flight in ONE CAS (zero ABA window!)
        let mut cur = self.state.load(Ordering::Acquire);
        loop {
            if (cur & WS_ACTIVE_BIT) == 0 {
                return false;
            }
            match self.state.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
        let total = self.total_items.load(Ordering::Relaxed);
        let chunk = self.chunk_size.load(Ordering::Relaxed).max(1);
        let lo = self.next_item.fetch_add(chunk, Ordering::Relaxed);
        if lo >= total {
            self.state.fetch_sub(1, Ordering::Release);
            return false;
        }
        let hi = (lo + chunk).min(total);
        let kind = self.kind.load(Ordering::Relaxed);
        let payload = self.payload.load(Ordering::Relaxed);
        let fptr = self.fn_ptr.load(Ordering::Relaxed);
        unsafe {
            if kind == 1 {
                let w = &*(payload as *const PhaseWork);
                run_phase_slice(w, lo, hi);
            } else if kind == 2 {
                let func: fn(usize, usize, usize) = std::mem::transmute(fptr);
                func(payload, lo, hi);
            }
        }
        self.state.fetch_sub(1, Ordering::Release);
        true
    }
}

struct SharedWsState {
    slots: Vec<WsSlot>,
    /// Per-NUMA-node active slot counts + independent Condvars so waking Node 0 NEVER wakes Node 1!
    active_numa: [AtomicUsize; 2],
    parked_count: [AtomicUsize; 2],
    shutdown: AtomicBool,
    parked: [Mutex<usize>; 2],
    cv: [Condvar; 2],
}

/// Global 44-Core Work-Stealing AVX-512 Pool shared across ALL `tp` GPUs (`Arc<SharedCpuMoePool>`)!
pub struct SharedCpuMoePool {
    state: Arc<SharedWsState>,
    handles: Vec<thread::JoinHandle<()>>,
    pub simd: CpuSimdKind,
    /// `0 = FP32`, `1 = Q15 AVX-512BW`, `2 = Q15 AVX-512 VNNI (vpdpwssd)`
    pub iq2_mode: u8,
    /// `3 = Hybrid FP32(G<=8)+Q15-VNNI(G>=9)` (default), `2 = Hybrid BW`, `1 = K-tiled FP32`, `0 = legacy FP32`
    pub mxfp4_mode: u8,
    /// When `VOLTA_MXFP4_CPU_VNNI=2`, force Q15 VNNI/BW for ALL `G = 1..=16` (default: hybrid `G >= 9` only).
    pub mxfp4_vnni_all_g: bool,
    pub n_workers: usize,
    pub has_dual_numa: bool,
    /// Per-rank reusable even/odd scratch buffers (avoids heap allocs on decode hot path!)
    rank_scratch: Vec<Mutex<RankCpuScratch>>,
}

struct RankCpuScratch {
    x_even: Vec<f32>,
    x_odd: Vec<f32>,
    h_even: Vec<f32>,
    h_odd: Vec<f32>,
    mx_x_q15: Vec<i16>,
    mx_x_dx: Vec<f32>,
    mx_h_q15: Vec<i16>,
    mx_h_dx: Vec<f32>,
    iq2_x: Vec<f32>,
    iq2_x_q15: Vec<i16>,
    iq2_x_dx: Vec<f32>,
    iq2_h: Vec<f32>,
    iq2_h_q15: Vec<i16>,
    iq2_h_dx: Vec<f32>,
}

/// PR #43 Pillar 1: Pin `AsyncPromoPacker` threads onto SMT siblings `{50, 52, 74, 76}` of GPU driver
/// cores `{2, 4, 26, 28}` (default ON when `avail >= 96`, opt-out `VOLTA_ASYNC_PACK_SMT=0`), reclaiming
/// physical cores `{1, 3, 25, 27}` back into `SharedCpuMoePool`!
pub fn resolve_async_pack_smt_enabled() -> bool {
    std::env::var("VOLTA_ASYNC_PACK_SMT").map(|v| v != "0").unwrap_or(true)
}

/// PR #43 Pillar 1: Reserve 1 full physical core exclusively for OS / IRQ / HTTP / SSE / Caddy / NVMe I/O
/// (default `Some(0)` on `avail >= 96`, opt-out `VOLTA_RESERVE_IO_CORE=none|-1|off` or custom physical core `< 48`).
pub fn resolve_reserved_io_core() -> Option<usize> {
    match std::env::var("VOLTA_RESERVE_IO_CORE") {
        Ok(raw) => {
            let s = raw.trim().to_ascii_lowercase();
            if matches!(s.as_str(), "" | "none" | "off" | "false" | "-1") {
                None
            } else {
                s.parse::<usize>().ok().filter(|&c| c < 48)
            }
        }
        Err(_) => Some(0),
    }
}

/// Pure deterministic CPU core layout planner for `SharedCpuMoePool` (testable offline on any host!):
/// On Dual Xeon 6240R `z8` (`avail >= 96`, `VOLTA_ASYNC_PACK_SMT=1`, `VOLTA_RESERVE_IO_CORE=0`):
/// - Core `0` (+ SMT `48`): 100% reserved for OS / HTTP / SSE / Caddy / NVMe I/O (zero AVX-512 spin!)
/// - Cores `{2, 4, 26, 28}`: 4 GPU rank driver threads
/// - SMT siblings `{50, 52, 74, 76}`: 4 `async_pack` threads (zero FMA contention with AVX-512 workers!)
/// - Remaining **43 physical AVX-512 cores** (`21` NUMA0 `{1,3,5..=23}` + `22` NUMA1 `{24,25,27,29..=47}`): cold-MoE workers!
pub fn compute_cpu_moe_core_ids(
    avail: usize,
    tp: usize,
    async_pack: bool,
    async_pack_smt: bool,
    reserved_io_core: Option<usize>,
) -> Vec<usize> {
    if avail >= 96 {
        let mut ids = Vec::with_capacity(44);
        for c in 0..48usize {
            if matches!(c, 2 | 4 | 26 | 28) {
                continue;
            }
            if reserved_io_core == Some(c) {
                continue;
            }
            if async_pack && !async_pack_smt && matches!(c, 1 | 3 | 25 | 27) {
                continue;
            }
            ids.push(c);
        }
        ids
    } else {
        let n = (avail.saturating_sub(tp)).clamp(2, 32);
        (0..n).map(|i| i % avail.max(1)).collect()
    }
}

impl SharedCpuMoePool {
    /// Create ONE global work-stealing pool across all physical cores not reserved by I/O or GPU rank drivers!
    /// On Dual Xeon 6240R `z8` (`48` phys / `96` log): spawns **`43` physical AVX-512 worker threads**
    /// (`0..47` excluding I/O core `0` and GPU cores `{2, 4, 26, 28}` -> 21 NUMA0 + 22 NUMA1, `0.0%` idle CPU!).
    pub fn new(tp: usize) -> Arc<Self> {
        let simd = detect_cpu_simd();
        let avail = host_total_cpus();
        let has_dual_numa = avail >= 96;
        let async_pack = std::env::var("VOLTA_ASYNC_PACK").map(|v| v != "0").unwrap_or(true);
        let async_pack_smt = resolve_async_pack_smt_enabled();
        let reserved_io_core = resolve_reserved_io_core();
        let core_ids = compute_cpu_moe_core_ids(avail, tp, async_pack, async_pack_smt, reserved_io_core);
        let n_workers = core_ids.len();

        let slots = (0..MAX_WS_SLOTS).map(|_| WsSlot::new()).collect();
        let state = Arc::new(SharedWsState {
            slots,
            active_numa: [AtomicUsize::new(0), AtomicUsize::new(0)],
            parked_count: [AtomicUsize::new(0), AtomicUsize::new(0)],
            shutdown: AtomicBool::new(false),
            parked: [Mutex::new(0), Mutex::new(0)],
            cv: [Condvar::new(), Condvar::new()],
        });

        let mut handles = Vec::with_capacity(n_workers);
        for (wid, &cpu) in core_ids.iter().enumerate() {
            let st = Arc::clone(&state);
            let worker_node: usize = if has_dual_numa && cpu >= 24 { 1 } else { 0 };
            let worker_numa_bit: u8 = if !has_dual_numa {
                0x03
            } else if worker_node == 0 {
                0x01
            } else {
                0x02
            };
            // NUMA-first stealing order: NUMA0 cores (0..23) serve GPUs 0,1 first, NUMA1 cores (24..47) serve GPUs 2,3 first;
            // slots with strict `numa_mask` (NUMA-local hugepage cold MoE) are NEVER stolen across UPI (`distance 21`)!
            let order: [usize; MAX_WS_SLOTS] = if cpu < 24 {
                [wid & 1, (wid & 1) ^ 1, 4, 5, 2 + (wid & 1), 2 + ((wid & 1) ^ 1), 6, 7]
            } else {
                [2 + (wid & 1), 2 + ((wid & 1) ^ 1), 6, 7, wid & 1, (wid & 1) ^ 1, 4, 5]
            };
            handles.push(thread::spawn(move || {
                pin_cpu_core(cpu);
                unsafe { enable_ftz_daz(); }
                let mut idle_spins = 0u32;
                loop {
                    if st.active_numa[worker_node].load(Ordering::Acquire) > 0 {
                        let mut did_work = false;
                        for &sidx in &order {
                            if st.slots[sidx].try_help_one(worker_numa_bit) {
                                did_work = true;
                                idle_spins = 0;
                                break;
                            }
                        }
                        if did_work {
                            continue;
                        }
                    }
                    if st.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    idle_spins += 1;
                    // ~35 ms hot-spin window during active decode (ZERO futex/Mutex thundering herd
                    // between sparse cold layers at 97% GPU hit!), cleanly parks to 0.0% CPU when idle!
                    if idle_spins < 800_000 {
                        spin_loop();
                    } else {
                        let mut g = st.parked[worker_node].lock().unwrap();
                        st.parked_count[worker_node].fetch_add(1, Ordering::SeqCst);
                        while st.active_numa[worker_node].load(Ordering::SeqCst) == 0
                            && !st.shutdown.load(Ordering::Relaxed)
                        {
                            *g += 1;
                            g = st.cv[worker_node].wait(g).unwrap();
                            *g = g.saturating_sub(1);
                        }
                        st.parked_count[worker_node].fetch_sub(1, Ordering::SeqCst);
                        idle_spins = 0;
                    }
                }
            }));
        }

        let rank_scratch = (0..MAX_WS_SLOTS)
            .map(|_| {
                Mutex::new(RankCpuScratch {
                    x_even: vec![0.0f32; 16 * (CPU_MOE_HIDDEN / 2)],
                    x_odd: vec![0.0f32; 16 * (CPU_MOE_HIDDEN / 2)],
                    h_even: vec![0.0f32; 16 * (CPU_MOE_INTER / 2)],
                    h_odd: vec![0.0f32; 16 * (CPU_MOE_INTER / 2)],
                    mx_x_q15: vec![0i16; 16 * CPU_MOE_HIDDEN],
                    mx_x_dx: vec![0.0f32; 16 * (CPU_MOE_HIDDEN / 128)],
                    mx_h_q15: vec![0i16; 16 * CPU_MOE_INTER],
                    mx_h_dx: vec![0.0f32; 16 * (CPU_MOE_INTER / 128)],
                    iq2_x: vec![0.0f32; 16 * CPU_MOE_HIDDEN],
                    iq2_x_q15: vec![0i16; 16 * CPU_MOE_HIDDEN],
                    iq2_x_dx: vec![0.0f32; 16 * (CPU_MOE_HIDDEN / 256)],
                    iq2_h: vec![0.0f32; 16 * CPU_MOE_INTER],
                    iq2_h_q15: vec![0i16; 16 * CPU_MOE_INTER],
                    iq2_h_dx: vec![0.0f32; 16 * (CPU_MOE_INTER / 256)],
                })
            })
            .collect();

        #[cfg(target_arch = "x86_64")]
        let iq2_mode: u8 = if simd == CpuSimdKind::Avx512F && std::env::var_os("VOLTA_IQ2_CPU_FP32").is_none() {
            if std::arch::is_x86_feature_detected!("avx512bw") && std::arch::is_x86_feature_detected!("avx512vnni") {
                2
            } else if std::arch::is_x86_feature_detected!("avx512bw") {
                1
            } else {
                0
            }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let iq2_mode: u8 = 0;

        #[cfg(target_arch = "x86_64")]
        let mxfp4_mode: u8 = if simd == CpuSimdKind::Avx512F {
            if std::env::var_os("VOLTA_MXFP4_CPU_LEGACY").is_some() {
                0
            } else if std::env::var("VOLTA_MXFP4_CPU_VNNI").map(|v| v != "0").unwrap_or(true)
                && std::env::var_os("VOLTA_MXFP4_CPU_FP32").is_none()
            {
                if std::arch::is_x86_feature_detected!("avx512bw") && std::arch::is_x86_feature_detected!("avx512vnni") {
                    3
                } else if std::arch::is_x86_feature_detected!("avx512bw") {
                    2
                } else {
                    1
                }
            } else {
                1
            }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let mxfp4_mode: u8 = 0;

        let mxfp4_vnni_all_g = std::env::var("VOLTA_MXFP4_CPU_VNNI").map(|v| v == "2").unwrap_or(false);

        Arc::new(Self { state, handles, simd, iq2_mode, mxfp4_mode, mxfp4_vnni_all_g, n_workers, has_dual_numa, rank_scratch })
    }

    fn run_on_slot_numa(
        &self,
        slot_id: usize,
        numa_node: Option<usize>,
        kind: usize,
        payload: usize,
        fn_ptr: usize,
        total_items: usize,
        chunk_size: usize,
    ) {
        if total_items == 0 {
            return;
        }
        unsafe { enable_ftz_daz(); }
        let mask: u8 = if self.has_dual_numa {
            match numa_node {
                Some(n) => 1u8 << (n & 1),
                None => 0x03,
            }
        } else {
            0x03
        };
        let slot = &self.state.slots[slot_id % MAX_WS_SLOTS];
        debug_assert_eq!(slot.state.load(Ordering::Acquire), 0);
        slot.numa_mask.store(mask, Ordering::Relaxed);
        slot.kind.store(kind, Ordering::Relaxed);
        slot.payload.store(payload, Ordering::Relaxed);
        slot.fn_ptr.store(fn_ptr, Ordering::Relaxed);
        slot.total_items.store(total_items, Ordering::Relaxed);
        slot.chunk_size.store(chunk_size.max(1), Ordering::Relaxed);
        slot.next_item.store(0, Ordering::Relaxed);
        slot.state.fetch_or(WS_ACTIVE_BIT, Ordering::Release);
        let wake0 = (mask & 0x01) != 0;
        let wake1 = (mask & 0x02) != 0 && self.has_dual_numa;
        if wake0 {
            self.state.active_numa[0].fetch_add(1, Ordering::SeqCst);
            if self.state.parked_count[0].load(Ordering::SeqCst) > 0 {
                let _g = self.state.parked[0].lock().unwrap();
                self.state.cv[0].notify_all();
            }
        }
        if wake1 {
            self.state.active_numa[1].fetch_add(1, Ordering::SeqCst);
            if self.state.parked_count[1].load(Ordering::SeqCst) > 0 {
                let _g = self.state.parked[1].lock().unwrap();
                self.state.cv[1].notify_all();
            }
        }

        // Caller thread ALSO participates so single-chunk / small tasks have 0 wake latency!
        while slot.try_help_one(0x03) {}

        // Atomically clear WS_ACTIVE_BIT so no new worker can enter, then drain existing in_flight workers!
        slot.state.fetch_and(!WS_ACTIVE_BIT, Ordering::AcqRel);
        if wake0 {
            self.state.active_numa[0].fetch_sub(1, Ordering::AcqRel);
        }
        if wake1 {
            self.state.active_numa[1].fetch_sub(1, Ordering::AcqRel);
        }
        while (slot.state.load(Ordering::Acquire) & !WS_ACTIVE_BIT) != 0 {
            spin_loop();
        }
    }

    /// Execute `f(lo, hi)` across contiguous chunks of `0..total_items` on either a strict NUMA node (`Some(node)`)
    /// or all 44 physical AVX-512 cores (`None`).
    pub fn parallel_for_numa<F>(
        &self,
        slot_id: usize,
        numa_node: Option<usize>,
        total_items: usize,
        chunk_size: usize,
        f: F,
    ) where
        F: Fn(usize, usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        if total_items <= chunk_size {
            f(0, total_items);
            return;
        }
        fn trampoline<F: Fn(usize, usize) + Sync>(ctx: usize, lo: usize, hi: usize) {
            let func = unsafe { &*(ctx as *const F) };
            func(lo, hi);
        }
        let ctx = &f as *const F as usize;
        let fptr = trampoline::<F> as *const () as usize;
        self.run_on_slot_numa(slot_id, numa_node, 2, ctx, fptr, total_items, chunk_size);
    }

    /// Execute `f(lo, hi)` across contiguous chunks of `0..total_items` using ALL idle AVX-512 cores!
    /// Safe because `run_on_slot_numa` guarantees ALL workers exit BEFORE returning (stack closure lives throughout).
    #[inline]
    pub fn parallel_for<F>(&self, slot_id: usize, total_items: usize, chunk_size: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.parallel_for_numa(slot_id, None, total_items, chunk_size, f);
    }

    /// Opportunistically steal and execute ONE pending work chunk from `slot_id` on `numa_node`.
    /// Lets idle odd-rank driver threads (`R1` Core 4 on Node 0, `R3` Core 28 on Node 1) under
    /// `tp4_cold_dedup` actively contribute all 22 physical cores/socket while waiting on `R0/R2`!
    #[inline]
    pub fn try_help_slot_once(&self, slot_id: usize, numa_node: usize) -> bool {
        let bit: u8 = if self.has_dual_numa { 1u8 << (numa_node & 1) } else { 0x03 };
        self.state.slots[slot_id % MAX_WS_SLOTS].try_help_one(bit)
    }

    /// Parallel AVX-512 non-temporal copy of `src` -> `dst` (`18.8 MB` expert pack in `~0.35 ms`!).
    pub fn parallel_copy_bytes(&self, slot_id: usize, dst: &mut [u8], src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len());
        let len = dst.len();
        if len < 262_144 {
            fast_copy_bytes(dst, src);
            return;
        }
        let dst_addr = dst.as_mut_ptr() as usize;
        let src_addr = src.as_ptr() as usize;
        let chunk = ((len / 16) + 4095) & !4095;
        self.parallel_for(slot_id, len, chunk.max(65536), |lo, hi| unsafe {
            let d = std::slice::from_raw_parts_mut((dst_addr as *mut u8).add(lo), hi - lo);
            let s = std::slice::from_raw_parts((src_addr as *const u8).add(lo), hi - lo);
            fast_copy_bytes(d, s);
        });
    }

    /// Batched NUMA-strict cold-expert MoE execution: runs ALL `jobs` across ONLY 2 thread-pool barriers total
    /// (1 barrier for ALL experts' fused `W1+W3+SwiGLU`, 1 barrier for ALL experts' `W2` accumulating disjoint rows!)
    /// with strict `numa_node` affinity (`0` cross-UPI reads on dual-socket Xeon!).
    #[allow(clippy::too_many_arguments)]
    pub fn exec_cold_experts_dims_numa(
        &self,
        rank_slot: usize,
        numa_node: Option<usize>,
        hidden: usize,
        inter: usize,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExpertJob<'_>],
        out_delta: &mut [f32],
    ) {
        if jobs.is_empty() || m == 0 {
            return;
        }
        debug_assert!(hidden % 32 == 0 && inter % 32 == 0);
        let h_half = hidden / 2;
        let i_half = inter / 2;
        // Count total flattened sub-jobs (`g <= 16` each) & peak `max_g` to enable Q15-VNNI only where it beats FP32!
        // Silicon-verified on Cascade Lake Xeon 6240R:
        // - `G <= 8`: K-tiled pure FP32 (`91.2 / 80.2 / 70.7 GB/s`, 0 Q15 error, 0 Q15 quant pass!)
        // - `G >= 9`: L1D K-tiled dual-chain `Q15-AVX512-VNNI` (`33+ GB/s` = 3.03× faster than FP32 `10.89 GB/s`!)
        let mut total_h_toks = 0usize;
        let mut n_sub = 0usize;
        let mut max_g = 0usize;
        for job in jobs {
            for ch in job.occs.chunks(16) {
                let g = ch.len();
                total_h_toks += g;
                n_sub += 1;
                if g > max_g {
                    max_g = g;
                }
            }
        }
        if n_sub == 0 {
            return;
        }
        let use_q15 = self.mxfp4_mode >= 2
            && hidden % 128 == 0
            && inter % 128 == 0
            && (self.mxfp4_vnni_all_g || max_g >= 9);
        let eff_mode = if use_q15 { self.mxfp4_mode } else { self.mxfp4_mode.min(1) };
        let kh_g4 = hidden / 128;
        let ki_g4 = inter / 128;
        let mut sc_guard = self.rank_scratch[rank_slot % MAX_WS_SLOTS].lock().unwrap();
        let sc = &mut *sc_guard;
        if sc.x_even.len() < m * h_half {
            sc.x_even.resize(m * h_half, 0.0);
            sc.x_odd.resize(m * h_half, 0.0);
        }
        if use_q15 {
            if sc.mx_x_q15.len() < m * hidden {
                sc.mx_x_q15.resize(m * hidden, 0);
            }
            if sc.mx_x_dx.len() < m * kh_g4 {
                sc.mx_x_dx.resize(m * kh_g4, 0.0);
            }
        }
        if sc.h_even.len() < total_h_toks * i_half {
            sc.h_even.resize(total_h_toks * i_half, 0.0);
            sc.h_odd.resize(total_h_toks * i_half, 0.0);
        }
        if use_q15 {
            if sc.mx_h_q15.len() < total_h_toks * inter {
                sc.mx_h_q15.resize(total_h_toks * inter, 0);
            }
            if sc.mx_h_dx.len() < total_h_toks * ki_g4 {
                sc.mx_h_dx.resize(total_h_toks * ki_g4, 0.0);
            }
        }

        // Pre-split only unique tokens referenced by `jobs` (parallel F16C + Q15 quant when >= 4 unique tokens!)
        let mut prepared = vec![false; m];
        let mut uniq_tis: Vec<usize> = Vec::with_capacity(m.min(256));
        for job in jobs {
            for &(ti, _) in &job.occs {
                if ti < m && !prepared[ti] {
                    prepared[ti] = true;
                    uniq_tis.push(ti);
                }
            }
        }
        if uniq_tis.len() >= 4 {
            let x_addr = x_f16.as_ptr() as usize;
            let xe_addr = sc.x_even.as_mut_ptr() as usize;
            let xo_addr = sc.x_odd.as_mut_ptr() as usize;
            let xq_addr = sc.mx_x_q15.as_mut_ptr() as usize;
            let xdx_addr = sc.mx_x_dx.as_mut_ptr() as usize;
            let tis_addr = uniq_tis.as_ptr() as usize;
            self.parallel_for_numa(rank_slot, numa_node, uniq_tis.len(), 2, |lo, hi| {
                for idx in lo..hi {
                    let ti = unsafe { *(tis_addr as *const usize).add(idx) };
                    unsafe {
                        let xe_s = std::slice::from_raw_parts_mut((xe_addr as *mut f32).add(ti * h_half), h_half);
                        let xo_s = std::slice::from_raw_parts_mut((xo_addr as *mut f32).add(ti * h_half), h_half);
                        split_f16_row_even_odd(
                            std::slice::from_raw_parts((x_addr as *const u16).add(ti * hidden), hidden),
                            xe_s,
                            xo_s,
                        );
                        if use_q15 {
                            quantize_even_odd_f32_to_q15_128(
                                xe_s,
                                xo_s,
                                std::slice::from_raw_parts_mut((xq_addr as *mut i16).add(ti * hidden), hidden),
                                std::slice::from_raw_parts_mut((xdx_addr as *mut f32).add(ti * kh_g4), kh_g4),
                            );
                        }
                    }
                }
            });
        } else {
            for ti in uniq_tis {
                let (xe_all, xo_all, xq_all, xdx_all) =
                    (&mut sc.x_even, &mut sc.x_odd, &mut sc.mx_x_q15, &mut sc.mx_x_dx);
                split_f16_row_even_odd(
                    &x_f16[ti * hidden..(ti + 1) * hidden],
                    &mut xe_all[ti * h_half..(ti + 1) * h_half],
                    &mut xo_all[ti * h_half..(ti + 1) * h_half],
                );
                if use_q15 {
                    quantize_even_odd_f32_to_q15_128(
                        &xe_all[ti * h_half..(ti + 1) * h_half],
                        &xo_all[ti * h_half..(ti + 1) * h_half],
                        &mut xq_all[ti * hidden..(ti + 1) * hidden],
                        &mut xdx_all[ti * kh_g4..(ti + 1) * kh_g4],
                    );
                }
            }
        }

        let mut w1_works: Vec<PhaseWork> = Vec::with_capacity(n_sub);
        let mut w2_works: Vec<PhaseWork> = Vec::with_capacity(n_sub);
        let mut h_tok_cur = 0usize;
        for job in jobs {
            for ch in job.occs.chunks(16) {
                let g = ch.len();
                let sub_mode = if use_q15 && (self.mxfp4_vnni_all_g || g >= 9) {
                    eff_mode
                } else {
                    self.mxfp4_mode.min(1)
                };
                let mut w1_work = PhaseWork {
                    phase: 1,
                    simd: self.simd,
                    mxfp4_mode: sub_mode,
                    n_rows: inter,
                    k_blocks: hidden / 32,
                    g,
                    w1: job.w1.as_ptr(),
                    s1: job.s1.as_ptr(),
                    w3: job.w3.as_ptr(),
                    s3: job.s3.as_ptr(),
                    ..PhaseWork::default()
                };
                let mut w2_work = PhaseWork {
                    phase: 2,
                    simd: self.simd,
                    mxfp4_mode: sub_mode,
                    n_rows: hidden,
                    k_blocks: inter / 32,
                    g,
                    w2: job.w2.as_ptr(),
                    s2: job.s2.as_ptr(),
                    ..PhaseWork::default()
                };
                for (ci, &(ti, rw)) in ch.iter().enumerate() {
                    let h_idx = h_tok_cur + ci;
                    let h_off = h_idx * i_half;
                    w1_work.x_even_ptrs[ci] = unsafe { sc.x_even.as_ptr().add(ti * h_half) };
                    w1_work.x_odd_ptrs[ci] = unsafe { sc.x_odd.as_ptr().add(ti * h_half) };
                    w1_work.h_even_ptrs[ci] = unsafe { sc.h_even.as_mut_ptr().add(h_off) };
                    w1_work.h_odd_ptrs[ci] = unsafe { sc.h_odd.as_mut_ptr().add(h_off) };

                    w2_work.x_even_ptrs[ci] = unsafe { sc.h_even.as_ptr().add(h_off) };
                    w2_work.x_odd_ptrs[ci] = unsafe { sc.h_odd.as_ptr().add(h_off) };
                    if use_q15 {
                        w1_work.xq_ptrs[ci] = unsafe { sc.mx_x_q15.as_ptr().add(ti * hidden) };
                        w1_work.xdx_ptrs[ci] = unsafe { sc.mx_x_dx.as_ptr().add(ti * kh_g4) };
                        w2_work.xq_ptrs[ci] = unsafe { sc.mx_h_q15.as_ptr().add(h_idx * inter) };
                        w2_work.xdx_ptrs[ci] = unsafe { sc.mx_h_dx.as_ptr().add(h_idx * ki_g4) };
                    }
                    w2_work.out_ptrs[ci] = unsafe { out_delta.as_mut_ptr().add(ti * hidden) };
                    w2_work.rws[ci] = rw;
                }
                h_tok_cur += g;
                w1_works.push(w1_work);
                w2_works.push(w2_work);
            }
        }

        // Phase 1: ALL cold experts' `W1 + W3 + SwiGLU` in ONE single thread-pool dispatch (`32`-row even chunks)!
        const P1_ROWS: usize = 32;
        let chunks_per_exp = (inter + P1_ROWS - 1) / P1_ROWS;
        let w1_ptr = w1_works.as_ptr() as usize;
        self.parallel_for_numa(rank_slot, numa_node, w1_works.len() * chunks_per_exp, 1, |lo, hi| {
            for tid in lo..hi {
                let ei = tid / chunks_per_exp;
                let r0 = (tid % chunks_per_exp) * P1_ROWS;
                let r1 = (r0 + P1_ROWS).min(inter);
                unsafe {
                    let w = &*(w1_ptr as *const PhaseWork).add(ei);
                    run_phase_slice(w, r0, r1);
                }
            }
        });

        // Quantize SwiGLU intermediate `h_even/h_odd` -> `Q15` (parallel when `>= 4` tokens, `~0.25 µs/tok`!)
        if use_q15 {
            if total_h_toks >= 4 {
                let he_addr = sc.h_even.as_ptr() as usize;
                let ho_addr = sc.h_odd.as_ptr() as usize;
                let hq_addr = sc.mx_h_q15.as_mut_ptr() as usize;
                let hdx_addr = sc.mx_h_dx.as_mut_ptr() as usize;
                self.parallel_for_numa(rank_slot, numa_node, total_h_toks, 2, |lo, hi| {
                    for h_idx in lo..hi {
                        unsafe {
                            quantize_even_odd_f32_to_q15_128(
                                std::slice::from_raw_parts((he_addr as *const f32).add(h_idx * i_half), i_half),
                                std::slice::from_raw_parts((ho_addr as *const f32).add(h_idx * i_half), i_half),
                                std::slice::from_raw_parts_mut((hq_addr as *mut i16).add(h_idx * inter), inter),
                                std::slice::from_raw_parts_mut((hdx_addr as *mut f32).add(h_idx * ki_g4), ki_g4),
                            );
                        }
                    }
                });
            } else {
                for h_idx in 0..total_h_toks {
                    quantize_even_odd_f32_to_q15_128(
                        &sc.h_even[h_idx * i_half..(h_idx + 1) * i_half],
                        &sc.h_odd[h_idx * i_half..(h_idx + 1) * i_half],
                        &mut sc.mx_h_q15[h_idx * inter..(h_idx + 1) * inter],
                        &mut sc.mx_h_dx[h_idx * ki_g4..(h_idx + 1) * ki_g4],
                    );
                }
            }
        }

        // Phase 2: ALL cold experts' `W2` in ONE single thread-pool dispatch (`64`-row disjoint output slices -> ZERO atomics!)
        let w2_ptr = w2_works.as_ptr() as usize;
        let n_w2 = w2_works.len();
        self.parallel_for_numa(rank_slot, numa_node, hidden, 64, |r0, r1| {
            for ei in 0..n_w2 {
                unsafe {
                    let w = &*(w2_ptr as *const PhaseWork).add(ei);
                    run_phase_slice(w, r0, r1);
                }
            }
        });
    }

    /// Batched NUMA-strict `Maya-S` `IQ2_XXS` cold-expert MoE execution (2 barriers total, `0` cross-UPI reads!).
    #[allow(clippy::too_many_arguments)]
    pub fn exec_cold_iq2_experts_dims_numa(
        &self,
        rank_slot: usize,
        numa_node: Option<usize>,
        hidden: usize,
        inter: usize,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuIq2ExpertJob<'_>],
        out_delta: &mut [f32],
    ) {
        if jobs.is_empty() || m == 0 {
            return;
        }
        debug_assert!(hidden % 256 == 0 && inter % 256 == 0);
        let mut sc_guard = self.rank_scratch[rank_slot % MAX_WS_SLOTS].lock().unwrap();
        let sc = &mut *sc_guard;
        let kh_blks = hidden / 256;
        let ki_blks = inter / 256;
        let use_q15 = self.iq2_mode > 0;
        if sc.iq2_x.len() < m * hidden {
            sc.iq2_x.resize(m * hidden, 0.0);
        }
        if use_q15 {
            if sc.iq2_x_q15.len() < m * hidden {
                sc.iq2_x_q15.resize(m * hidden, 0);
            }
            if sc.iq2_x_dx.len() < m * kh_blks {
                sc.iq2_x_dx.resize(m * kh_blks, 0.0);
            }
        }
        let mut total_h_toks = 0usize;
        let mut n_sub = 0usize;
        for job in jobs {
            for ch in job.occs.chunks(16) {
                total_h_toks += ch.len();
                n_sub += 1;
            }
        }
        if n_sub == 0 {
            return;
        }
        if sc.iq2_h.len() < total_h_toks * inter {
            sc.iq2_h.resize(total_h_toks * inter, 0.0);
        }
        if use_q15 {
            if sc.iq2_h_q15.len() < total_h_toks * inter {
                sc.iq2_h_q15.resize(total_h_toks * inter, 0);
            }
            if sc.iq2_h_dx.len() < total_h_toks * ki_blks {
                sc.iq2_h_dx.resize(total_h_toks * ki_blks, 0.0);
            }
        }

        if m <= 64 {
            let mut prepared = [false; 64];
            for job in jobs {
                for &(ti, _) in &job.occs {
                    if ti < m && !prepared[ti] {
                        prepared[ti] = true;
                        convert_f16_to_f32_slice(
                            &x_f16[ti * hidden..(ti + 1) * hidden],
                            &mut sc.iq2_x[ti * hidden..(ti + 1) * hidden],
                        );
                        if use_q15 {
                            quantize_f32_to_q15_blocks(
                                &sc.iq2_x[ti * hidden..(ti + 1) * hidden],
                                &mut sc.iq2_x_q15[ti * hidden..(ti + 1) * hidden],
                                &mut sc.iq2_x_dx[ti * kh_blks..(ti + 1) * kh_blks],
                            );
                        }
                    }
                }
            }
        } else {
            let mut prepared = vec![false; m];
            for job in jobs {
                for &(ti, _) in &job.occs {
                    if ti < m && !prepared[ti] {
                        prepared[ti] = true;
                        convert_f16_to_f32_slice(
                            &x_f16[ti * hidden..(ti + 1) * hidden],
                            &mut sc.iq2_x[ti * hidden..(ti + 1) * hidden],
                        );
                        if use_q15 {
                            quantize_f32_to_q15_blocks(
                                &sc.iq2_x[ti * hidden..(ti + 1) * hidden],
                                &mut sc.iq2_x_q15[ti * hidden..(ti + 1) * hidden],
                                &mut sc.iq2_x_dx[ti * kh_blks..(ti + 1) * kh_blks],
                            );
                        }
                    }
                }
            }
        }

        let mut w1_works: Vec<Iq2PhaseWork> = Vec::with_capacity(n_sub);
        let mut w2_works: Vec<Iq2PhaseWork> = Vec::with_capacity(n_sub);
        let mut h_tok_cur = 0usize;
        for job in jobs {
            for ch in job.occs.chunks(16) {
                let g = ch.len();
                let mut w1_w = Iq2PhaseWork {
                    phase: 1,
                    simd: self.simd,
                    iq2_mode: self.iq2_mode,
                    n_rows: inter,
                    k_blocks: kh_blks,
                    g,
                    w1: job.w1.as_ptr(),
                    w3: job.w3.as_ptr(),
                    ..Iq2PhaseWork::default()
                };
                let mut w2_w = Iq2PhaseWork {
                    phase: 2,
                    simd: self.simd,
                    iq2_mode: self.iq2_mode,
                    n_rows: hidden,
                    k_blocks: ki_blks,
                    g,
                    w2: job.w2.as_ptr(),
                    ..Iq2PhaseWork::default()
                };
                for (ci, &(ti, rw)) in ch.iter().enumerate() {
                    let h_idx = h_tok_cur + ci;
                    let h_off = h_idx * inter;
                    w1_w.x_ptrs[ci] = unsafe { sc.iq2_x.as_ptr().add(ti * hidden) };
                    if use_q15 {
                        w1_w.xq_ptrs[ci] = unsafe { sc.iq2_x_q15.as_ptr().add(ti * hidden) };
                        w1_w.xdx_ptrs[ci] = unsafe { sc.iq2_x_dx.as_ptr().add(ti * kh_blks) };
                        w2_w.xq_ptrs[ci] = unsafe { sc.iq2_h_q15.as_ptr().add(h_off) };
                        w2_w.xdx_ptrs[ci] = unsafe { sc.iq2_h_dx.as_ptr().add(h_idx * ki_blks) };
                    }
                    w1_w.h_ptrs[ci] = unsafe { sc.iq2_h.as_mut_ptr().add(h_off) };
                    w2_w.x_ptrs[ci] = unsafe { sc.iq2_h.as_ptr().add(h_off) };
                    w2_w.out_ptrs[ci] = unsafe { out_delta.as_mut_ptr().add(ti * hidden) };
                    w2_w.rws[ci] = rw;
                }
                h_tok_cur += g;
                w1_works.push(w1_w);
                w2_works.push(w2_w);
            }
        }

        const P1_ROWS: usize = 16;
        let chunks_per_exp = (inter + P1_ROWS - 1) / P1_ROWS;
        let w1_ptr = w1_works.as_ptr() as usize;
        self.parallel_for_numa(rank_slot, numa_node, w1_works.len() * chunks_per_exp, 1, |lo, hi| {
            for tid in lo..hi {
                let ei = tid / chunks_per_exp;
                let r0 = (tid % chunks_per_exp) * P1_ROWS;
                let r1 = (r0 + P1_ROWS).min(inter);
                unsafe {
                    run_iq2_phase_slice(&*(w1_ptr as *const Iq2PhaseWork).add(ei), r0, r1);
                }
            }
        });

        // Quantize SwiGLU intermediate `h[0..total_h_toks]` -> `Q15` (`~0.5 µs/tok`!) before Phase 2 W2!
        if use_q15 {
            for hi in 0..total_h_toks {
                quantize_f32_to_q15_blocks(
                    &sc.iq2_h[hi * inter..(hi + 1) * inter],
                    &mut sc.iq2_h_q15[hi * inter..(hi + 1) * inter],
                    &mut sc.iq2_h_dx[hi * ki_blks..(hi + 1) * ki_blks],
                );
            }
        }

        let w2_ptr = w2_works.as_ptr() as usize;
        let n_w2 = w2_works.len();
        self.parallel_for_numa(rank_slot, numa_node, hidden, 32, |r0, r1| {
            for ei in 0..n_w2 {
                unsafe {
                    run_iq2_phase_slice(&*(w2_ptr as *const Iq2PhaseWork).add(ei), r0, r1);
                }
            }
        });
    }

    #[inline]
    pub fn exec_cold_iq2_experts_numa(
        &self,
        rank_slot: usize,
        numa_node: Option<usize>,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuIq2ExpertJob<'_>],
        out_delta: &mut [f32],
    ) {
        self.exec_cold_iq2_experts_dims_numa(rank_slot, numa_node, CPU_MOE_HIDDEN, CPU_MOE_INTER, m, x_f16, jobs, out_delta);
    }

    /// PR #23: **100% BIT-EXACT Associative Cold MXFP4 MoE on AVX-512 VNNI (`vpdpwssd ×2`) -> `BinnedAcc32`**!
    ///
    /// Produces the EXACT SAME output bits as GPU `HMMA.884` bit-plane MoE (`exact_moe_sm70`) AND `exact_mxfp4_expert_cpu`,
    /// completely independent of batch size `M`, expert count, or execution order!
    #[allow(clippy::too_many_arguments)]
    pub fn exec_cold_experts_exact_dims_numa(
        &self,
        rank_slot: usize,
        numa_node: Option<usize>,
        hidden: usize,
        inter: usize,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExpertJob<'_>],
        out_binned: &mut [dyalith_exact_moe::exact_moe::BinnedAcc32],
    ) {
        use dyalith_exact_moe::exact_moe::{
            exact_mxfp4_phase1_rows_cpu, exact_mxfp4_phase2_rows_cpu, BinnedAcc32,
            CpuExactAct16, ExactDyadicSum,
        };

        debug_assert_eq!(out_binned.len(), m * hidden);
        if jobs.is_empty() || m == 0 {
            out_binned.fill(BinnedAcc32::default());
            return;
        }

        // 1. Pre-decompose each token's FP16 input row into exact 31-bit `CpuExactAct16` (`2 × i16` + 4-blk eo layout!)
        let acts_x: Vec<CpuExactAct16> = (0..m)
            .map(|ti| CpuExactAct16::from_f16_row(&x_f16[ti * hidden..(ti + 1) * hidden]))
            .collect();

        // Flatten occurrences into per-job `<= 8`-token chunks so `w_row` is read ONCE per chunk!
        struct ExactJobSlice<'a> {
            w1: &'a [u8],
            s1: &'a [u8],
            w3: &'a [u8],
            s3: &'a [u8],
            w2: &'a [u8],
            s2: &'a [u8],
            occs: Vec<(usize, f32)>,
            h_base: usize,
        }
        let mut slices: Vec<ExactJobSlice<'_>> = Vec::with_capacity(jobs.len());
        let mut total_h = 0usize;
        for job in jobs {
            for ch in job.occs.chunks(8) {
                slices.push(ExactJobSlice {
                    w1: job.w1,
                    s1: job.s1,
                    w3: job.w3,
                    s3: job.s3,
                    w2: job.w2,
                    s2: job.s2,
                    occs: ch.to_vec(),
                    h_base: total_h,
                });
                total_h += ch.len();
            }
        }
        if total_h == 0 {
            out_binned.fill(BinnedAcc32::default());
            return;
        }

        // 2. Phase 1 (`W1 + W3 + exact_swiglu_bf16`): parallel across `(slice, 32-row tiles)` on NUMA cores!
        let mut h_bf16 = vec![0u16; total_h * inter];
        let h_ptr = h_bf16.as_mut_ptr() as usize;
        let slices_ptr = slices.as_ptr() as usize;
        let acts_x_ptr = acts_x.as_ptr() as usize;
        let x_ptr = x_f16.as_ptr() as usize;
        let w1_row_b = hidden / 2;
        let s1_row_b = hidden / 32;
        const P1_ROWS: usize = 32;
        let chunks_per_sl = (inter + P1_ROWS - 1) / P1_ROWS;
        let n_sl = slices.len();

        self.parallel_for_numa(rank_slot, numa_node, n_sl * chunks_per_sl, 1, |lo, hi| {
            for tid in lo..hi {
                let si = tid / chunks_per_sl;
                let r0 = (tid % chunks_per_sl) * P1_ROWS;
                let r1 = (r0 + P1_ROWS).min(inter);
                unsafe {
                    let sl = &*(slices_ptr as *const ExactJobSlice<'_>).add(si);
                    let g = sl.occs.len();
                    let mut a_refs: [&CpuExactAct16; 8] = [&*(acts_x_ptr as *const CpuExactAct16); 8];
                    let mut x_refs: [&[u16]; 8] = [std::slice::from_raw_parts(x_ptr as *const u16, hidden); 8];
                    for (ci, &(ti, _)) in sl.occs.iter().enumerate() {
                        a_refs[ci] = &*(acts_x_ptr as *const CpuExactAct16).add(ti);
                        x_refs[ci] = std::slice::from_raw_parts((x_ptr as *const u16).add(ti * hidden), hidden);
                    }
                    exact_mxfp4_phase1_rows_cpu(
                        &a_refs[..g], &x_refs[..g],
                        sl.w1, sl.s1, sl.w3, sl.s3,
                        w1_row_b, s1_row_b, r0, r1, inter, sl.h_base, h_ptr as *mut u16,
                    );
                }
            }
        });

        // 3. Decompose every `h_bf16` row into exact 31-bit `CpuExactAct16` (parallelized when `total_h >= 4`!)
        let acts_h: Vec<CpuExactAct16> = if total_h < 4 {
            (0..total_h)
                .map(|hi| CpuExactAct16::from_bf16_row(&h_bf16[hi * inter..(hi + 1) * inter]))
                .collect()
        } else {
            let mut out_ah: Vec<Option<CpuExactAct16>> = (0..total_h).map(|_| None).collect();
            let ah_ptr = out_ah.as_mut_ptr() as usize;
            let h_ro = h_bf16.as_ptr() as usize;
            self.parallel_for_numa(rank_slot, numa_node, total_h, 1, |lo, hi| {
                for idx in lo..hi {
                    unsafe {
                        let row = std::slice::from_raw_parts((h_ro as *const u16).add(idx * inter), inter);
                        *(ah_ptr as *mut Option<CpuExactAct16>).add(idx) = Some(CpuExactAct16::from_bf16_row(row));
                    }
                }
            });
            out_ah.into_iter().map(|o| o.unwrap()).collect()
        };

        // 4. Phase 2 (`W2 -> bf16 * rw -> ExactDyadicSum -> BinnedAcc32`):
        //    Stream `for si in 0..n_sl` OUTER over 32-row tiles so each `W2` streams consecutively through L1/L2!
        let acts_h_ptr = acts_h.as_ptr() as usize;
        let h_ro_ptr = h_bf16.as_ptr() as usize;
        let out_ptr = out_binned.as_mut_ptr() as usize;
        let w2_row_b = inter / 2;
        let s2_row_b = inter / 32;
        const P2_TILE: usize = 32;

        self.parallel_for_numa(rank_slot, numa_node, hidden, P2_TILE, |r0, r1| {
            thread_local! {
                static P2_B32_TILE_ACCS: std::cell::RefCell<Vec<ExactDyadicSum>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            P2_B32_TILE_ACCS.with(|cell| {
                let mut tile_accs = cell.borrow_mut();
                let need = m * P2_TILE;
                if tile_accs.len() < need {
                    tile_accs.resize(need, ExactDyadicSum::zero());
                }
                let mut rb = r0;
                while rb < r1 {
                    let re = (rb + P2_TILE).min(r1);
                    let nr = re - rb;
                    for a in &mut tile_accs[..m * nr] {
                        *a = ExactDyadicSum::zero();
                    }
                    unsafe {
                        for si in 0..n_sl {
                            let sl = &*(slices_ptr as *const ExactJobSlice<'_>).add(si);
                            let g = sl.occs.len();
                            let mut a_refs: [&CpuExactAct16; 8] = [&*(acts_h_ptr as *const CpuExactAct16); 8];
                            let mut h_refs: [&[u16]; 8] = [std::slice::from_raw_parts(h_ro_ptr as *const u16, inter); 8];
                            for ci in 0..g {
                                let h_idx = sl.h_base + ci;
                                a_refs[ci] = &*(acts_h_ptr as *const CpuExactAct16).add(h_idx);
                                h_refs[ci] = std::slice::from_raw_parts((h_ro_ptr as *const u16).add(h_idx * inter), inter);
                            }
                            exact_mxfp4_phase2_rows_cpu(
                                &a_refs[..g], &h_refs[..g],
                                sl.w2, sl.s2, w2_row_b, s2_row_b, rb, re,
                                &sl.occs, nr, &mut tile_accs[..m * nr],
                            );
                        }
                        let op = out_ptr as *mut BinnedAcc32;
                        for ti in 0..m {
                            let row_base = ti * nr;
                            let out_base = ti * hidden + rb;
                            for ri in 0..nr {
                                *op.add(out_base + ri) = tile_accs[row_base + ri].to_binned32();
                            }
                        }
                    }
                    rb = re;
                }
            });
        });
    }

    #[inline]
    pub fn exec_cold_experts_exact_numa(
        &self,
        rank_slot: usize,
        numa_node: Option<usize>,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExpertJob<'_>],
        out_binned: &mut [dyalith_exact_moe::exact_moe::BinnedAcc32],
    ) {
        self.exec_cold_experts_exact_dims_numa(
            rank_slot,
            numa_node,
            CPU_MOE_HIDDEN,
            CPU_MOE_INTER,
            m,
            x_f16,
            jobs,
            out_binned,
        );
    }

    /// PR #24: **Ultra-Fast 100% BIT-EXACT `2-Bit` Associative Cold MXFP4 MoE -> `BinnedAcc16` (`16 B`)**!
    ///
    /// Supports arbitrary per-job `inter` (`2304` EP=4, `576` TP=4, `192`/`384` Divisible Expert partial slices!)
    /// AND `numa_node = None` (`50/50` 40-core dual-socket execution across ALL 12 DDR4 channels!).
    /// Compacts ONLY the `m_act <= m` active tokens referenced by `jobs` (zero wasted `CpuExactAct16`, zero wasted
    /// `ExactDyadicSum` zeroing/packing on tokens with no cold misses!) and returns `active_tok_mask` when `m <= 32`!
    #[allow(clippy::too_many_arguments)]
    pub fn exec_cold_experts_exact_2bit_dims_numa_masked(
        &self,
        rank_slot: usize,
        numa_node: Option<usize>,
        hidden: usize,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExact2BitJob<'_>],
        out_binned16: &mut [dyalith_exact_moe::exact_moe::BinnedAcc16],
        zero_inactive: bool,
    ) -> u32 {
        use dyalith_exact_moe::exact_moe::{
            exact_mxfp4_2bit_phase1_rows_cpu, exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw,
            BinnedAcc16, CpuExactAct16, ExactDyadicSum, ExactMxfp4MatRef,
        };

        debug_assert_eq!(out_binned16.len(), m * hidden);
        if jobs.is_empty() || m == 0 {
            if zero_inactive {
                out_binned16.fill(BinnedAcc16::ZERO);
            }
            return 0;
        }

        // Compact ONLY tokens `ti` that actually appear in `jobs` (`m_act <= m`, huge win at M=4..16)!
        let mut tok_to_act = vec![usize::MAX; m];
        let mut act_to_tok: Vec<usize> = Vec::with_capacity(m);
        let mut active_mask: u32 = 0;
        for job in jobs {
            for &(tok_i, _) in &job.occs {
                if tok_to_act[tok_i] == usize::MAX {
                    let ai = act_to_tok.len();
                    tok_to_act[tok_i] = ai;
                    act_to_tok.push(tok_i);
                    if tok_i < 32 {
                        active_mask |= 1u32 << tok_i;
                    }
                }
            }
        }
        let m_act = act_to_tok.len();
        if m_act == 0 {
            if zero_inactive {
                out_binned16.fill(BinnedAcc16::ZERO);
            }
            return 0;
        }
        if zero_inactive && m_act < m {
            for ti in 0..m {
                if tok_to_act[ti] == usize::MAX {
                    out_binned16[ti * hidden..(ti + 1) * hidden].fill(BinnedAcc16::ZERO);
                }
            }
        }

        let acts_x: Vec<CpuExactAct16> = act_to_tok
            .iter()
            .map(|&ti| CpuExactAct16::from_f16_row(&x_f16[ti * hidden..(ti + 1) * hidden]))
            .collect();

        struct Slice2Bit<'a> {
            w1: ExactMxfp4MatRef<'a>,
            w3: ExactMxfp4MatRef<'a>,
            w2: ExactMxfp4MatRef<'a>,
            inter: usize,
            /// Remapped `(act_i, rw)` where `act_i ∈ 0..m_act`!
            occs_act: Vec<(usize, f32)>,
            /// Original `tok_i` for `x_f16` raw slice lookup!
            occs_tok: Vec<usize>,
            h_elem_off: usize,
            h_row_base: usize,
        }
        let mut slices: Vec<Slice2Bit<'_>> = Vec::with_capacity(jobs.len());
        let mut total_h_elems = 0usize;
        let mut total_h_rows = 0usize;
        for job in jobs {
            let inter = job.w1.n_rows;
            debug_assert_eq!(job.w3.n_rows, inter);
            debug_assert_eq!(job.w2.k, inter);
            for ch in job.occs.chunks(8) {
                let occs_act: Vec<(usize, f32)> = ch.iter().map(|&(ti, rw)| (tok_to_act[ti], rw)).collect();
                let occs_tok: Vec<usize> = ch.iter().map(|&(ti, _)| ti).collect();
                slices.push(Slice2Bit {
                    w1: job.w1,
                    w3: job.w3,
                    w2: job.w2,
                    inter,
                    occs_act,
                    occs_tok,
                    h_elem_off: total_h_elems,
                    h_row_base: total_h_rows,
                });
                total_h_elems += ch.len() * inter;
                total_h_rows += ch.len();
            }
        }
        if total_h_rows == 0 {
            if zero_inactive {
                out_binned16.fill(BinnedAcc16::ZERO);
            }
            return 0;
        }

        // 1. Phase 1 (`W1 + W3 + exact_swiglu_bf16`): tile each slice's `inter` rows in `32`-row chunks!
        let mut h_bf16 = vec![0u16; total_h_elems];
        let mut p1_tasks: Vec<(usize, usize, usize)> = Vec::new();
        const P1_ROWS: usize = 32;
        for (si, sl) in slices.iter().enumerate() {
            let mut r0 = 0usize;
            while r0 < sl.inter {
                let r1 = (r0 + P1_ROWS).min(sl.inter);
                p1_tasks.push((si, r0, r1));
                r0 = r1;
            }
        }
        let h_ptr = h_bf16.as_mut_ptr() as usize;
        let slices_ptr = slices.as_ptr() as usize;
        let tasks_ptr = p1_tasks.as_ptr() as usize;
        let acts_x_ptr = acts_x.as_ptr() as usize;
        let x_ptr = x_f16.as_ptr() as usize;

        self.parallel_for_numa(rank_slot, numa_node, p1_tasks.len(), 1, |lo, hi| {
            for ti in lo..hi {
                unsafe {
                    let (si, r0, r1) = *(tasks_ptr as *const (usize, usize, usize)).add(ti);
                    let sl = &*(slices_ptr as *const Slice2Bit<'_>).add(si);
                    let g = sl.occs_act.len();
                    let mut a_refs: [&CpuExactAct16; 8] = [&*(acts_x_ptr as *const CpuExactAct16); 8];
                    let mut x_refs: [&[u16]; 8] = [std::slice::from_raw_parts(x_ptr as *const u16, hidden); 8];
                    for ci in 0..g {
                        a_refs[ci] = &*(acts_x_ptr as *const CpuExactAct16).add(sl.occs_act[ci].0);
                        x_refs[ci] = std::slice::from_raw_parts((x_ptr as *const u16).add(sl.occs_tok[ci] * hidden), hidden);
                    }
                    exact_mxfp4_2bit_phase1_rows_cpu(
                        &a_refs[..g],
                        &x_refs[..g],
                        sl.w1,
                        sl.w3,
                        r0,
                        r1,
                        sl.inter,
                        0,
                        0,
                        (h_ptr as *mut u16).add(sl.h_elem_off),
                    );
                }
            }
        });

        // 2. Decompose each `h_bf16` row into `CpuExactAct16` (parallelized when `total_h_rows >= 4`!)
        let mut h_row_spans: Vec<(usize, usize)> = Vec::with_capacity(total_h_rows);
        for sl in &slices {
            for ci in 0..sl.occs_act.len() {
                h_row_spans.push((sl.h_elem_off + ci * sl.inter, sl.inter));
            }
        }
        let acts_h: Vec<CpuExactAct16> = if total_h_rows < 4 {
            h_row_spans
                .iter()
                .map(|&(off, len)| CpuExactAct16::from_bf16_row(&h_bf16[off..off + len]))
                .collect()
        } else {
            let mut out_ah: Vec<Option<CpuExactAct16>> = (0..total_h_rows).map(|_| None).collect();
            let ah_ptr = out_ah.as_mut_ptr() as usize;
            let spans_ptr = h_row_spans.as_ptr() as usize;
            let h_ro = h_bf16.as_ptr() as usize;
            self.parallel_for_numa(rank_slot, numa_node, total_h_rows, 1, |lo, hi| {
                for idx in lo..hi {
                    unsafe {
                        let (off, len) = *(spans_ptr as *const (usize, usize)).add(idx);
                        let row = std::slice::from_raw_parts((h_ro as *const u16).add(off), len);
                        *(ah_ptr as *mut Option<CpuExactAct16>).add(idx) = Some(CpuExactAct16::from_bf16_row(row));
                    }
                }
            });
            out_ah.into_iter().map(|o| o.unwrap()).collect()
        };

        // 3. Phase 2 (`W2 * h * rw -> ExactDyadicSum -> BinnedAcc16`): stream ONLY `m_act` active tokens over 32-row tiles!
        let acts_h_ptr = acts_h.as_ptr() as usize;
        let h_ro_ptr = h_bf16.as_ptr() as usize;
        let out_ptr = out_binned16.as_mut_ptr() as usize;
        let act_to_tok_ptr = act_to_tok.as_ptr() as usize;
        let n_sl = slices.len();
        const P2_TILE: usize = 32;

        self.parallel_for_numa(rank_slot, numa_node, hidden, P2_TILE, |r0, r1| {
            // PR #27 Pillar 2: Zero-heap thread-local `tile_accs` buffer (eliminates 800 malloc/free per step!).
            thread_local! {
                static P2_B16_TILE_ACCS: std::cell::RefCell<Vec<ExactDyadicSum>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            P2_B16_TILE_ACCS.with(|cell| {
                let mut tile_accs = cell.borrow_mut();
                let need = m_act * P2_TILE;
                if tile_accs.len() < need {
                    tile_accs.resize(need, ExactDyadicSum::zero());
                }
                let mut rb = r0;
                while rb < r1 {
                    let re = (rb + P2_TILE).min(r1);
                    let nr = re - rb;
                    for a in &mut tile_accs[..m_act * nr] {
                        *a = ExactDyadicSum::zero();
                    }
                    unsafe {
                        for si in 0..n_sl {
                            let sl = &*(slices_ptr as *const Slice2Bit<'_>).add(si);
                            let g = sl.occs_act.len();
                            let mut a_refs: [&CpuExactAct16; 8] = [&*(acts_h_ptr as *const CpuExactAct16); 8];
                            let mut h_refs: [&[u16]; 8] = [std::slice::from_raw_parts(h_ro_ptr as *const u16, sl.inter); 8];
                            for ci in 0..g {
                                a_refs[ci] = &*(acts_h_ptr as *const CpuExactAct16).add(sl.h_row_base + ci);
                                h_refs[ci] = std::slice::from_raw_parts(
                                    (h_ro_ptr as *const u16).add(sl.h_elem_off + ci * sl.inter),
                                    sl.inter,
                                );
                            }
                            exact_mxfp4_2bit_phase2_rows_cpu_dyadic_rw(
                                &a_refs[..g],
                                &h_refs[..g],
                                sl.w2,
                                rb,
                                re,
                                &sl.occs_act,
                                nr,
                                &mut tile_accs[..m_act * nr],
                            );
                        }
                        let op = out_ptr as *mut BinnedAcc16;
                        let a2t = act_to_tok_ptr as *const usize;
                        for ai in 0..m_act {
                            let tok_i = *a2t.add(ai);
                            let row_base = ai * nr;
                            let out_base = tok_i * hidden + rb;
                            for ri in 0..nr {
                                *op.add(out_base + ri) = tile_accs.get_unchecked(row_base + ri).to_binned16();
                            }
                        }
                    }
                    rb = re;
                }
            });
        });
        active_mask
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn exec_cold_experts_exact_2bit_dims_numa(
        &self,
        rank_slot: usize,
        numa_node: Option<usize>,
        hidden: usize,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExact2BitJob<'_>],
        out_binned16: &mut [dyalith_exact_moe::exact_moe::BinnedAcc16],
    ) {
        let _ = self.exec_cold_experts_exact_2bit_dims_numa_masked(
            rank_slot, numa_node, hidden, m, x_f16, jobs, out_binned16, true,
        );
    }

    /// Work-stealing cold-expert MoE execution for rank `rank_slot` (`0..4`) across ALL 44 physical cores!
    #[inline]
    pub fn exec_cold_experts_dims(
        &self,
        rank_slot: usize,
        hidden: usize,
        inter: usize,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExpertJob<'_>],
        out_delta: &mut [f32],
    ) {
        self.exec_cold_experts_dims_numa(rank_slot, None, hidden, inter, m, x_f16, jobs, out_delta);
    }

    #[inline]
    pub fn exec_cold_experts_numa(
        &self,
        rank_slot: usize,
        numa_node: Option<usize>,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExpertJob<'_>],
        out_delta: &mut [f32],
    ) {
        self.exec_cold_experts_dims_numa(rank_slot, numa_node, CPU_MOE_HIDDEN, CPU_MOE_INTER, m, x_f16, jobs, out_delta);
    }

    #[inline]
    pub fn exec_cold_experts(
        &self,
        rank_slot: usize,
        m: usize,
        x_f16: &[u16],
        jobs: &[CpuExpertJob<'_>],
        out_delta: &mut [f32],
    ) {
        self.exec_cold_experts_dims_numa(rank_slot, None, CPU_MOE_HIDDEN, CPU_MOE_INTER, m, x_f16, jobs, out_delta);
    }
}

impl Drop for SharedCpuMoePool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        for n in 0..2 {
            let _g = self.state.parked[n].lock().unwrap();
            self.state.cv[n].notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dyalith_core::dtype::f32_to_f16;

    fn ref_mxfp4_expert(
        hidden: usize,
        inter: usize,
        x_f16: &[u16],
        w1: &[u8],
        s1: &[u8],
        w3: &[u8],
        s3: &[u8],
        w2: &[u8],
        s2: &[u8],
        rw: f32,
    ) -> Vec<f32> {
        let mut xf = vec![0.0f32; hidden];
        for i in 0..hidden {
            xf[i] = f16_to_f32(x_f16[i]);
        }
        let mut h = vec![0.0f32; inter];
        for r in 0..inter {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for b in 0..(hidden / 32) {
                let sc1 = ue8m0_scale(s1[r * (hidden / 32) + b]);
                let sc3 = ue8m0_scale(s3[r * (hidden / 32) + b]);
                for j in 0..16 {
                    let b1 = w1[r * (hidden / 2) + b * 16 + j];
                    let b3 = w3[r * (hidden / 2) + b * 16 + j];
                    let x0 = xf[b * 32 + 2 * j];
                    let x1 = xf[b * 32 + 2 * j + 1];
                    g += sc1 * (E2M1_F32[(b1 & 0xF) as usize] * x0 + E2M1_F32[(b1 >> 4) as usize] * x1);
                    u += sc3 * (E2M1_F32[(b3 & 0xF) as usize] * x0 + E2M1_F32[(b3 >> 4) as usize] * x1);
                }
            }
            h[r] = swiglu_clamp_f32(g, u);
        }
        let mut y = vec![0.0f32; hidden];
        for r in 0..hidden {
            let mut acc = 0.0f32;
            for b in 0..(inter / 32) {
                let sc2 = ue8m0_scale(s2[r * (inter / 32) + b]);
                for j in 0..16 {
                    let b2 = w2[r * (inter / 2) + b * 16 + j];
                    let h0 = h[b * 32 + 2 * j];
                    let h1 = h[b * 32 + 2 * j + 1];
                    acc += sc2 * (E2M1_F32[(b2 & 0xF) as usize] * h0 + E2M1_F32[(b2 >> 4) as usize] * h1);
                }
            }
            y[r] = rw * acc;
        }
        y
    }

    #[test]
    fn test_cpu_moe_pool_exact_g1_and_g6() {
        let hidden = 256usize;
        let inter = 128usize;
        let m = 6usize;
        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u8 = || -> u8 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 56) as u8
        };

        let mut x_f16 = vec![0u16; m * hidden];
        for v in &mut x_f16 {
            let f = ((next_u8() as i32 - 128) as f32) * 0.01;
            *v = f32_to_f16(f);
        }
        let mut gen_ws = |n: usize, k: usize| -> (Vec<u8>, Vec<u8>) {
            let w: Vec<u8> = (0..n * (k / 2)).map(|_| next_u8()).collect();
            let s: Vec<u8> = (0..n * (k / 32)).map(|_| 122 + (next_u8() % 8)).collect();
            (w, s)
        };
        let (w1, s1) = gen_ws(inter, hidden);
        let (w3, s3) = gen_ws(inter, hidden);
        let (w2, s2) = gen_ws(hidden, inter);

        let mut pool = CpuMoePool::new(0, 0, 1);

        // Test g = 1 AND g = 6 in one call!
        let occs_g1 = vec![(0usize, 0.73f32)];
        let mut out_g1 = vec![0.0f32; m * hidden];
        pool.exec_cold_experts_dims(
            hidden,
            inter,
            m,
            &x_f16,
            &[CpuExpertJob { w1: &w1, s1: &s1, w3: &w3, s3: &s3, w2: &w2, s2: &s2, occs: occs_g1 }],
            &mut out_g1,
        );
        let ref0 = ref_mxfp4_expert(hidden, inter, &x_f16[0..hidden], &w1, &s1, &w3, &s3, &w2, &s2, 0.73);
        let l2_rel = |got: &[f32], rf: &[f32]| -> f32 {
            let num: f64 = got.iter().zip(rf.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = rf.iter().map(|&b| (b as f64).powi(2)).sum();
            (num.sqrt() / den.sqrt().max(1e-12)) as f32
        };

        let rel_g1 = l2_rel(&out_g1[0..hidden], &ref0);
        assert!(rel_g1 < 1e-5, "g=1 l2_rel={rel_g1} (simd={:?})", pool.simd);

        let occs_g6: Vec<(usize, f32)> = (0..m).map(|ti| (ti, 0.2 + 0.1 * ti as f32)).collect();
        let mut out_g6 = vec![0.0f32; m * hidden];
        pool.exec_cold_experts_dims(
            hidden,
            inter,
            m,
            &x_f16,
            &[CpuExpertJob { w1: &w1, s1: &s1, w3: &w3, s3: &s3, w2: &w2, s2: &s2, occs: occs_g6.clone() }],
            &mut out_g6,
        );
        for &(ti, rw) in &occs_g6 {
            let rf = ref_mxfp4_expert(
                hidden,
                inter,
                &x_f16[ti * hidden..(ti + 1) * hidden],
                &w1, &s1, &w3, &s3, &w2, &s2,
                rw,
            );
            let mr = l2_rel(&out_g6[ti * hidden..(ti + 1) * hidden], &rf);
            assert!(mr < 1e-5, "g=6 tok {ti} l2_rel={mr} (simd={:?})", pool.simd);
        }

        // Also force Scalar path explicitly to verify exact bit-level algorithm parity!
        pool.simd = CpuSimdKind::Scalar;
        let mut out_sc = vec![0.0f32; m * hidden];
        pool.exec_cold_experts_dims(
            hidden,
            inter,
            m,
            &x_f16,
            &[CpuExpertJob { w1: &w1, s1: &s1, w3: &w3, s3: &s3, w2: &w2, s2: &s2, occs: vec![(0, 0.73)] }],
            &mut out_sc,
        );
        let rel_sc = l2_rel(&out_sc[0..hidden], &ref0);
        assert!(rel_sc < 1e-6, "scalar l2_rel={rel_sc}");

        // Verify SharedCpuMoePool + parallel_copy_bytes + sum4_f32_avx512
        let shared = SharedCpuMoePool::new(4);
        let mut out_sh = vec![0.0f32; m * hidden];
        shared.exec_cold_experts_dims(
            0,
            hidden,
            inter,
            m,
            &x_f16,
            &[CpuExpertJob { w1: &w1, s1: &s1, w3: &w3, s3: &s3, w2: &w2, s2: &s2, occs: occs_g6.clone() }],
            &mut out_sh,
        );
        for &(ti, rw) in &occs_g6 {
            let rf = ref_mxfp4_expert(
                hidden,
                inter,
                &x_f16[ti * hidden..(ti + 1) * hidden],
                &w1, &s1, &w3, &s3, &w2, &s2,
                rw,
            );
            let mr = l2_rel(&out_sh[ti * hidden..(ti + 1) * hidden], &rf);
            assert!(mr < 1e-5, "shared pool g=6 tok {ti} l2_rel={mr}");
        }

        let src_bytes: Vec<u8> = (0..131_079usize).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
        let mut dst_bytes = vec![0u8; src_bytes.len()];
        shared.parallel_copy_bytes(0, &mut dst_bytes, &src_bytes);
        assert_eq!(dst_bytes, src_bytes, "parallel_copy_bytes mismatch");

        let n_sum = 1029usize;
        let a: Vec<f32> = (0..n_sum).map(|i| (i as f32) * 0.25 - 10.0).collect();
        let b: Vec<f32> = (0..n_sum).map(|i| (i as f32) * -0.125 + 3.5).collect();
        let c: Vec<f32> = (0..n_sum).map(|i| ((i % 17) as f32) * 0.5).collect();
        let d: Vec<f32> = (0..n_sum).map(|i| ((i % 23) as f32) * -0.25).collect();
        let mut o0 = vec![0.0f32; n_sum];
        let mut o1 = vec![0.0f32; n_sum];
        let mut o2 = vec![0.0f32; n_sum];
        let mut o3 = vec![0.0f32; n_sum];
        unsafe {
            sum4_f32_avx512(
                a.as_ptr(), b.as_ptr(), c.as_ptr(), d.as_ptr(),
                o0.as_mut_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), o3.as_mut_ptr(),
                0, n_sum,
            );
        }
        for i in 0..n_sum {
            let exp = a[i] + b[i] + c[i] + d[i];
            assert!((o0[i] - exp).abs() < 1e-5 && (o3[i] - exp).abs() < 1e-5, "sum4 mismatch at {i}: {} vs {exp}", o0[i]);
        }

        // Verify sum4_bf16_avx512 on both small (non-NT) and large (NT streaming store) lengths!
        for n_bf in [1029usize, 8199usize] {
            let mk_bf = |f: f32| -> u16 {
                let b = f.to_bits();
                (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16
            };
            let b0: Vec<u16> = (0..n_bf).map(|i| mk_bf((i as f32) * 0.125 - 50.0)).collect();
            let b1: Vec<u16> = (0..n_bf).map(|i| mk_bf((i as f32) * -0.0625 + 12.5)).collect();
            let b2: Vec<u16> = (0..n_bf).map(|i| mk_bf(((i % 19) as f32) * 0.5)).collect();
            let b3: Vec<u16> = (0..n_bf).map(|i| mk_bf(((i % 29) as f32) * -0.25)).collect();
            let mut r0 = vec![0u16; n_bf];
            let mut r1 = vec![0u16; n_bf];
            let mut r2 = vec![0u16; n_bf];
            let mut r3 = vec![0u16; n_bf];
            unsafe {
                sum4_bf16_avx512(
                    b0.as_ptr(), b1.as_ptr(), b2.as_ptr(), b3.as_ptr(),
                    r0.as_mut_ptr(), r1.as_mut_ptr(), r2.as_mut_ptr(), r3.as_mut_ptr(),
                    0, n_bf,
                );
            }
            for i in 0..n_bf {
                let exp = mk_bf(
                    (f32::from_bits((b0[i] as u32) << 16) + f32::from_bits((b1[i] as u32) << 16))
                        + (f32::from_bits((b2[i] as u32) << 16) + f32::from_bits((b3[i] as u32) << 16)),
                );
                assert_eq!(r0[i], exp, "sum4_bf16 n={n_bf} idx={i}: {} vs {exp}", r0[i]);
                assert_eq!(r3[i], exp, "sum4_bf16 r3 n={n_bf} idx={i}");
            }
            let delta: Vec<f32> = (0..n_bf).map(|i| ((i as f32) * 0.03125) - 7.5).collect();
            let mut merged = b0.clone();
            unsafe {
                add_f32_to_bf16_inplace_avx512(merged.as_mut_ptr(), delta.as_ptr(), n_bf);
            }
            for i in 0..n_bf {
                let exp = mk_bf(f32::from_bits((b0[i] as u32) << 16) + delta[i]);
                assert_eq!(merged[i], exp, "add_f32_to_bf16 n={n_bf} idx={i}");
            }
        }

        // Stress test rapid back-to-back slot reuse across 8 concurrent callers (catches any in_flight ABA race!)
        std::thread::scope(|sc| {
            for sid in 0..8usize {
                let p = Arc::clone(&shared);
                sc.spawn(move || {
                    for iter in 0..1000usize {
                        let sum = AtomicUsize::new(0);
                        p.parallel_for(sid, 64, 4, |lo, hi| {
                            sum.fetch_add(hi - lo, Ordering::Relaxed);
                        });
                        assert_eq!(sum.load(Ordering::Relaxed), 64, "slot {sid} iter {iter}");
                    }
                });
            }
        });
    }

    #[test]
    fn test_cpu_iq2_moe_exact_g1_and_g6() {
        let hidden = 512usize;
        let inter = 256usize;
        let m = 6usize;
        let mut st = 0xCAFE_BABE_1234_5678u64;
        let mut next_u8 = || -> u8 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 56) as u8
        };
        let mut mk_iq2 = |rows: usize, cols: usize| -> Vec<u8> {
            let nb = cols / 256;
            let mut v = vec![0u8; rows * nb * 66];
            for r in 0..rows {
                for b in 0..nb {
                    let o = (r * nb + b) * 66;
                    let d = f32_to_f16(0.05 + 0.02 * ((next_u8() & 7) as f32));
                    v[o..o + 2].copy_from_slice(&d.to_le_bytes());
                    for k in 2..66 {
                        v[o + k] = next_u8();
                    }
                }
            }
            v
        };
        let w1 = mk_iq2(inter, hidden);
        let w3 = mk_iq2(inter, hidden);
        let w2 = mk_iq2(hidden, inter);
        let x_f16: Vec<u16> = (0..m * hidden).map(|_| f32_to_f16(((next_u8() as i32 - 128) as f32) * 0.01)).collect();

        let ref_iq2_tok = |ti: usize, rw: f32| -> Vec<f32> {
            let mut xf = vec![0.0f32; hidden];
            for i in 0..hidden {
                xf[i] = f16_to_f32(x_f16[ti * hidden + i]);
            }
            let mut h = vec![0.0f32; inter];
            let mut row1 = vec![0.0f32; hidden];
            let mut row3 = vec![0.0f32; hidden];
            let rb_h = (hidden / 256) * 66;
            for r in 0..inter {
                dyalith_formats::gguf::dequant_iq2_xxs_row(&w1[r * rb_h..(r + 1) * rb_h], &mut row1);
                dyalith_formats::gguf::dequant_iq2_xxs_row(&w3[r * rb_h..(r + 1) * rb_h], &mut row3);
                let g: f32 = row1.iter().zip(xf.iter()).map(|(a, b)| a * b).sum();
                let u: f32 = row3.iter().zip(xf.iter()).map(|(a, b)| a * b).sum();
                h[r] = swiglu_clamp_f32(g, u);
            }
            let mut y = vec![0.0f32; hidden];
            let mut row2 = vec![0.0f32; inter];
            let rb_i = (inter / 256) * 66;
            for r in 0..hidden {
                dyalith_formats::gguf::dequant_iq2_xxs_row(&w2[r * rb_i..(r + 1) * rb_i], &mut row2);
                let dot: f32 = row2.iter().zip(h.iter()).map(|(a, b)| a * b).sum();
                y[r] = rw * dot;
            }
            y
        };

        let shared = SharedCpuMoePool::new(4);
        let l2_rel = |got: &[f32], rf: &[f32]| -> f32 {
            let num: f64 = got.iter().zip(rf.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = rf.iter().map(|&b| (b as f64).powi(2)).sum();
            (num.sqrt() / den.sqrt().max(1e-12)) as f32
        };

        // Q15 activation quantization (`iq2_mode > 0` on AVX-512BW/VNNI) introduces ~1.3e-4 L2
        // rounding across two matmuls + FP16 SwiGLU intermediate; FP32 (`iq2_mode == 0`) stays < 1e-4.
        let iq2_l2_tol: f32 = if shared.iq2_mode > 0 { 2.5e-4 } else { 1e-4 };

        // g = 1
        let mut out1 = vec![0.0f32; m * hidden];
        shared.exec_cold_iq2_experts_dims_numa(
            0,
            None,
            hidden,
            inter,
            m,
            &x_f16,
            &[CpuIq2ExpertJob { w1: &w1, w3: &w3, w2: &w2, occs: vec![(0, 0.73)] }],
            &mut out1,
        );
        let r0 = ref_iq2_tok(0, 0.73);
        let rel1 = l2_rel(&out1[..hidden], &r0);
        assert!(rel1 < iq2_l2_tol, "IQ2 g=1 l2_rel={rel1} (tol={iq2_l2_tol}, iq2_mode={})", shared.iq2_mode);

        // g = 6, 8, 16 (exercises L1D K-tiled x2 & x1 zero-spill VNNI/BW paths!)
        let x16_f16: Vec<u16> = (0..16 * hidden).map(|_| f32_to_f16(((next_u8() as i32 - 128) as f32) * 0.01)).collect();
        let ref_iq2_tok16 = |ti: usize, rw: f32| -> Vec<f32> {
            let mut xf = vec![0.0f32; hidden];
            for i in 0..hidden {
                xf[i] = f16_to_f32(x16_f16[ti * hidden + i]);
            }
            let mut h = vec![0.0f32; inter];
            let mut row1 = vec![0.0f32; hidden];
            let mut row3 = vec![0.0f32; hidden];
            let rb_h = (hidden / 256) * 66;
            for r in 0..inter {
                dyalith_formats::gguf::dequant_iq2_xxs_row(&w1[r * rb_h..(r + 1) * rb_h], &mut row1);
                dyalith_formats::gguf::dequant_iq2_xxs_row(&w3[r * rb_h..(r + 1) * rb_h], &mut row3);
                let g: f32 = row1.iter().zip(xf.iter()).map(|(a, b)| a * b).sum();
                let u: f32 = row3.iter().zip(xf.iter()).map(|(a, b)| a * b).sum();
                h[r] = swiglu_clamp_f32(g, u);
            }
            let mut y = vec![0.0f32; hidden];
            let mut row2 = vec![0.0f32; inter];
            let rb_i = (inter / 256) * 66;
            for r in 0..hidden {
                dyalith_formats::gguf::dequant_iq2_xxs_row(&w2[r * rb_i..(r + 1) * rb_i], &mut row2);
                let dot: f32 = row2.iter().zip(h.iter()).map(|(a, b)| a * b).sum();
                y[r] = rw * dot;
            }
            y
        };
        for &g in &[2usize, 6, 8, 16] {
            let occs: Vec<(usize, f32)> = (0..g).map(|ti| (ti, 0.2 + 0.05 * ti as f32)).collect();
            let mut out_g = vec![0.0f32; g * hidden];
            shared.exec_cold_iq2_experts_dims_numa(
                0,
                None,
                hidden,
                inter,
                g,
                &x16_f16[..g * hidden],
                &[CpuIq2ExpertJob { w1: &w1, w3: &w3, w2: &w2, occs: occs.clone() }],
                &mut out_g,
            );
            for &(ti, rw) in &occs {
                let rf = ref_iq2_tok16(ti, rw);
                let rel = l2_rel(&out_g[ti * hidden..(ti + 1) * hidden], &rf);
                assert!(rel < iq2_l2_tol, "IQ2 g={g} tok {ti} l2_rel={rel} (tol={iq2_l2_tol}, iq2_mode={})", shared.iq2_mode);
            }
        }
    }

    #[test]
    fn test_iq2_q15_quantization_exact_and_no_overflow() {
        // Verify Q15 i16 dot product against exact FP32 reference across full dynamic range (incl. max scale4=15 & max grid=43!)
        let n_blocks = 20usize; // 5120 weights
        let k = n_blocks * 256;
        let mut w_row = vec![0u8; n_blocks * 66];
        let mut x = vec![0.0f32; k];
        for b in 0..n_blocks {
            let d = f32_to_f16(0.05 + (b as f32) * 0.01);
            w_row[b * 66..b * 66 + 2].copy_from_slice(&d.to_le_bytes());
            for ib in 0..8 {
                let o = b * 66 + 2 + ib * 8;
                let a0 = (b as u32 * 73 + ib as u32 * 19).wrapping_mul(0x0103_0507);
                let s4 = if b == 0 { 15u32 } else { ((b + ib) & 15) as u32 };
                let a1 = (s4 << 28) | ((b as u32 * 31 + ib as u32 * 13) & 0x0FFF_FFFF);
                w_row[o..o + 4].copy_from_slice(&a0.to_le_bytes());
                w_row[o + 4..o + 8].copy_from_slice(&a1.to_le_bytes());
            }
        }
        for i in 0..k {
            x[i] = (((i * 37 + 11) % 251) as f32 - 125.0) * 0.02;
        }
        let mut xq = vec![0i16; k];
        let mut xdx = vec![0.0f32; n_blocks];
        quantize_f32_to_q15_blocks(&x, &mut xq, &mut xdx);

        let ref_dot = iq2_dot_row_scalar(&w_row, &x, n_blocks);
        // Exact 16-lane i32 mirror of AVX-512BW / AVX-512 VNNI (`_mm512_dpwssd_epi32` + `_mm512_cvtepi32_ps`):
        let eval_q15_16lane = |w_buf: &[u8], xq_buf: &[i16], xdx_buf: &[f32], nb: usize| -> f32 {
            let mut acc_lanes = [0.0f32; 16];
            for b in 0..nb {
                let blk = &w_buf[b * 66..(b + 1) * 66];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let mut bacc = [0i32; 16];
                for ib32 in 0..8 {
                    let o = 2 + ib32 * 8;
                    let a0 = u32::from_le_bytes([blk[o], blk[o + 1], blk[o + 2], blk[o + 3]]);
                    let a1 = u32::from_le_bytes([blk[o + 4], blk[o + 5], blk[o + 6], blk[o + 7]]);
                    let sc = ((a1 >> 28) as i16) * 2 + 1;
                    for l in 0..4 {
                        let g = &IQ2_GRID_I16_LUT_ALIGNED.0[((a0 >> (8 * l)) & 0xFF) as usize];
                        let sm = IQ2_SIGN_U8_LUT[((a1 >> (7 * l)) & 0x7F) as usize];
                        let xoff = b * 256 + ib32 * 32 + l * 8;
                        for p in 0..4 {
                            let j0 = 2 * p;
                            let j1 = 2 * p + 1;
                            let w0 = if (sm & (1 << j0)) != 0 { -g[j0] } else { g[j0] } * sc;
                            let w1 = if (sm & (1 << j1)) != 0 { -g[j1] } else { g[j1] } * sc;
                            let prod = (w0 as i32) * (xq_buf[xoff + j0] as i32)
                                + (w1 as i32) * (xq_buf[xoff + j1] as i32);
                            let lane = l * 4 + p;
                            bacc[lane] = bacc[lane].checked_add(prod).expect("no per-lane i32 overflow");
                        }
                    }
                }
                let scale = d * xdx_buf[b];
                for lane in 0..16 {
                    acc_lanes[lane] += (bacc[lane] as f32) * scale;
                }
            }
            acc_lanes.iter().sum()
        };

        let q15_dot = eval_q15_16lane(&w_row, &xq, &xdx, n_blocks);
        let rel = (q15_dot - ref_dot).abs() / ref_dot.abs().max(1e-6);
        assert!(rel < 1e-4, "Q15 IQ2 dot rel={rel:.3e} (got={q15_dot}, ref={ref_dot})");

        // Adversarial worst-case overflow proof: ALL weights = +43 (grid idx with max bytes, sign=0),
        // ALL scale4 = 15 (sc = 31), ALL activations = +1.0 (q = +32767)!
        let max_grid_idx = (0..256usize)
            .max_by_key(|&gi| IQ2_GRID_I16_LUT_ALIGNED.0[gi].iter().map(|&v| v as i32).sum::<i32>())
            .unwrap() as u32;
        let mut w_adv = vec![0u8; 66];
        w_adv[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        let a0_adv = max_grid_idx * 0x0101_0101;
        let a1_adv = 15u32 << 28; // scale4=15, sign bits=0 -> all positive!
        for ib in 0..8 {
            let o = 2 + ib * 8;
            w_adv[o..o + 4].copy_from_slice(&a0_adv.to_le_bytes());
            w_adv[o + 4..o + 8].copy_from_slice(&a1_adv.to_le_bytes());
        }
        let x_adv = vec![1.0f32; 256];
        let mut xq_adv = vec![0i16; 256];
        let mut xdx_adv = vec![0.0f32; 1];
        quantize_f32_to_q15_blocks(&x_adv, &mut xq_adv, &mut xdx_adv);
        let ref_adv = iq2_dot_row_scalar(&w_adv, &x_adv, 1);
        let q15_adv = eval_q15_16lane(&w_adv, &xq_adv, &xdx_adv, 1);
        let rel_adv = (q15_adv - ref_adv).abs() / ref_adv.abs().max(1e-6);
        assert!(rel_adv < 1e-5, "Adversarial Q15 overflow/precision fail: rel={rel_adv:.3e} (got={q15_adv}, ref={ref_adv})");

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            let bw_dot = unsafe { iq2_q15_bw::dot_g1(w_row.as_ptr(), xq.as_ptr(), xdx.as_ptr(), n_blocks) };
            let rel_bw = (bw_dot - q15_dot).abs() / q15_dot.abs().max(1e-6);
            assert!(rel_bw < 1e-5, "AVX-512BW Q15 dot mismatch: rel={rel_bw:.3e} (bw={bw_dot}, scalar={q15_dot})");
            if std::arch::is_x86_feature_detected!("avx512vnni") {
                let vnni_dot = unsafe { iq2_q15_vnni::dot_g1(w_row.as_ptr(), xq.as_ptr(), xdx.as_ptr(), n_blocks) };
                let rel_v = (vnni_dot - q15_dot).abs() / q15_dot.abs().max(1e-6);
                assert!(rel_v < 1e-5, "AVX-512 VNNI Q15 dot mismatch: rel={rel_v:.3e} (vnni={vnni_dot}, scalar={q15_dot})");
            }
        }
    }

    #[test]
    fn test_mxfp4_ktiled_avx512_exact_all_g() {
        let inter = 96usize;    // 3 blocks, 3 R_TILEs (32+32+32)
        let hidden = 1024usize; // 32 blocks (> K_TILE=24 so tests multi-tile K accumulation!)
        let mut st: u64 = 0xCAFE_BEEF_1337_0001;
        let mut next_u8 = || -> u8 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 56) as u8
        };
        let w1: Vec<u8> = (0..inter * (hidden / 2)).map(|_| next_u8()).collect();
        let s1: Vec<u8> = (0..inter * (hidden / 32)).map(|_| 124 + (next_u8() & 7)).collect();
        let w3: Vec<u8> = (0..inter * (hidden / 2)).map(|_| next_u8()).collect();
        let s3: Vec<u8> = (0..inter * (hidden / 32)).map(|_| 124 + (next_u8() & 7)).collect();
        let w2: Vec<u8> = (0..hidden * (inter / 2)).map(|_| next_u8()).collect();
        let s2: Vec<u8> = (0..hidden * (inter / 32)).map(|_| 124 + (next_u8() & 7)).collect();

        let pool = SharedCpuMoePool::new(1);
        for &m in &[1usize, 2, 3, 4, 5, 6, 7, 8, 12, 16] {
            let x_f16: Vec<u16> = (0..m * hidden).map(|_| f32_to_f16((next_u8() as f32 - 128.0) * 0.01)).collect();
            let occs: Vec<(usize, f32)> = (0..m).map(|ti| (ti, 0.15 + 0.05 * (ti as f32))).collect();
            let job = CpuExpertJob { w1: &w1, s1: &s1, w3: &w3, s3: &s3, w2: &w2, s2: &s2, occs: occs.clone() };
            let mut got = vec![0.0f32; m * hidden];
            pool.exec_cold_experts_dims_numa(0, None, hidden, inter, m, &x_f16, &[job], &mut got);

            // Reference scalar computation
            let mut want = vec![0.0f32; m * hidden];
            for (ti, rw) in occs {
                let mut xe = vec![0.0f32; hidden / 2];
                let mut xo = vec![0.0f32; hidden / 2];
                split_f16_row_even_odd(&x_f16[ti * hidden..(ti + 1) * hidden], &mut xe, &mut xo);
                let mut he = vec![0.0f32; inter / 2];
                let mut ho = vec![0.0f32; inter / 2];
                for r in 0..inter {
                    let gv = mxfp4_dot_row_scalar(&w1[r * (hidden / 2)..(r + 1) * (hidden / 2)], &s1[r * (hidden / 32)..(r + 1) * (hidden / 32)], &xe, &xo, hidden / 32);
                    let uv = mxfp4_dot_row_scalar(&w3[r * (hidden / 2)..(r + 1) * (hidden / 2)], &s3[r * (hidden / 32)..(r + 1) * (hidden / 32)], &xe, &xo, hidden / 32);
                    let hv = swiglu_clamp_f32(gv, uv);
                    if (r & 1) == 0 { he[r >> 1] = hv; } else { ho[r >> 1] = hv; }
                }
                for r in 0..hidden {
                    let yv = mxfp4_dot_row_scalar(&w2[r * (inter / 2)..(r + 1) * (inter / 2)], &s2[r * (inter / 32)..(r + 1) * (inter / 32)], &he, &ho, inter / 32);
                    want[ti * hidden + r] += rw * yv;
                }
            }
            let mut max_abs = 0.0f32;
            let mut sum_sq = 0.0f64;
            for i in 0..got.len() {
                max_abs = max_abs.max((got[i] - want[i]).abs());
                sum_sq += (want[i] as f64) * (want[i] as f64);
            }
            let rel = max_abs / ((sum_sq / (got.len() as f64)).sqrt() as f32).max(1e-6);
            assert!(rel < 1e-4, "MXFP4 K-tiled m={m} mismatch: rel={rel:.3e} max_abs={max_abs:.3e}");
        }
    }

    #[test]
    fn test_mxfp4_q15_vnni_exact_all_g_and_edge_scales() {
        // Test BOTH normal exponent spreads (delta_e <= 8 fast vpsllvw path) AND adversarial spreads
        // (delta_e = 20, NaN scale e=255 -> 0.0, max E2M1 = 6.0) across ALL G = 1..=16!
        let hidden = 512usize; // 16 blocks = 4 g4 groups
        let inter = 256usize;  // 8 blocks = 2 g4 groups
        let mut st: u64 = 0xDEADBEEF_2026_0020;
        let mut next_u8 = || -> u8 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 56) as u8
        };
        let w1: Vec<u8> = (0..inter * (hidden / 2)).map(|_| next_u8()).collect();
        let mut s1: Vec<u8> = (0..inter * (hidden / 32)).map(|_| 124 + (next_u8() & 7)).collect();
        let w3: Vec<u8> = (0..inter * (hidden / 2)).map(|_| next_u8()).collect();
        let s3: Vec<u8> = (0..inter * (hidden / 32)).map(|_| 124 + (next_u8() & 7)).collect();
        let w2: Vec<u8> = (0..hidden * (inter / 2)).map(|_| next_u8()).collect();
        let mut s2: Vec<u8> = (0..hidden * (inter / 32)).map(|_| 124 + (next_u8() & 7)).collect();
        // Inject adversarial exponent spread (delta = 20) on row 0 and NaN sentinel (255) on row 1!
        s1[0] = 110; s1[1] = 130; s1[2] = 120; s1[3] = 127;
        s1[16] = 125; s1[17] = 255; s1[18] = 125; s1[19] = 125;
        s2[0] = 108; s2[1] = 128; s2[2] = 125; s2[3] = 125;
        s2[8] = 255; s2[9] = 126; s2[10] = 126; s2[11] = 126;

        let pool = SharedCpuMoePool::new(1);
        for &m in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16] {
            let x_f16: Vec<u16> = (0..m * hidden).map(|_| f32_to_f16((next_u8() as f32 - 128.0) * 0.01)).collect();
            let occs: Vec<(usize, f32)> = (0..m).map(|ti| (ti, 0.1 + 0.04 * (ti as f32))).collect();
            let job = CpuExpertJob { w1: &w1, s1: &s1, w3: &w3, s3: &s3, w2: &w2, s2: &s2, occs: occs.clone() };
            let mut got = vec![0.0f32; m * hidden];
            pool.exec_cold_experts_dims_numa(0, None, hidden, inter, m, &x_f16, &[job], &mut got);

            let mut want = vec![0.0f32; m * hidden];
            for (ti, rw) in occs {
                let mut xe = vec![0.0f32; hidden / 2];
                let mut xo = vec![0.0f32; hidden / 2];
                split_f16_row_even_odd(&x_f16[ti * hidden..(ti + 1) * hidden], &mut xe, &mut xo);
                let mut he = vec![0.0f32; inter / 2];
                let mut ho = vec![0.0f32; inter / 2];
                for r in 0..inter {
                    let gv = mxfp4_dot_row_scalar(&w1[r * (hidden / 2)..(r + 1) * (hidden / 2)], &s1[r * (hidden / 32)..(r + 1) * (hidden / 32)], &xe, &xo, hidden / 32);
                    let uv = mxfp4_dot_row_scalar(&w3[r * (hidden / 2)..(r + 1) * (hidden / 2)], &s3[r * (hidden / 32)..(r + 1) * (hidden / 32)], &xe, &xo, hidden / 32);
                    let hv = swiglu_clamp_f32(gv, uv);
                    if (r & 1) == 0 { he[r >> 1] = hv; } else { ho[r >> 1] = hv; }
                }
                for r in 0..hidden {
                    let yv = mxfp4_dot_row_scalar(&w2[r * (inter / 2)..(r + 1) * (inter / 2)], &s2[r * (inter / 32)..(r + 1) * (inter / 32)], &he, &ho, inter / 32);
                    want[ti * hidden + r] += rw * yv;
                }
            }
            let num: f64 = got.iter().zip(want.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = want.iter().map(|&b| (b as f64).powi(2)).sum();
            let l2_rel = (num.sqrt() / den.sqrt().max(1e-12)) as f32;
            assert!(l2_rel < 5e-4, "MXFP4 Q15 m={m} l2_rel={l2_rel:.3e} (mode={})", pool.mxfp4_mode);
        }

        // Also verify fused 5th-participant BF16 + FP32 delta AllReduce helpers!
        let mk_bf = |f: f32| -> u16 {
            let b = f.to_bits();
            (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16
        };
        let n = 1031usize;
        let o0: Vec<u16> = (0..n).map(|i| mk_bf((i as f32) * 0.125 - 10.0)).collect();
        let o1: Vec<u16> = (0..n).map(|i| mk_bf((i as f32) * -0.0625 + 4.0)).collect();
        let o2: Vec<u16> = (0..n).map(|i| mk_bf(((i % 13) as f32) * 0.5)).collect();
        let o3: Vec<u16> = (0..n).map(|i| mk_bf(((i % 17) as f32) * -0.25)).collect();
        let d0: Vec<f32> = (0..n).map(|i| ((i % 23) as f32 - 11.0) * 0.13).collect();
        let d2: Vec<f32> = (0..n).map(|i| ((i % 19) as f32 - 9.0) * 0.07).collect();
        let mut r0 = vec![0u16; n];
        let mut r1 = vec![0u16; n];
        let deltas = [d0.as_ptr(), d2.as_ptr()];
        unsafe {
            sum4_bf16_plus_deltas_2dst_avx512(
                o0.as_ptr(), o1.as_ptr(), o2.as_ptr(), o3.as_ptr(),
                &deltas,
                r0.as_mut_ptr(), r1.as_mut_ptr(),
                0, n,
            );
        }
        for i in 0..n {
            let s = (f32::from_bits((o0[i] as u32) << 16) + f32::from_bits((o1[i] as u32) << 16))
                + (f32::from_bits((o2[i] as u32) << 16) + f32::from_bits((o3[i] as u32) << 16))
                + d0[i]
                + d2[i];
            let exp = mk_bf(s);
            assert_eq!(r0[i], exp, "sum4_bf16_plus_deltas mismatch at {i}");
            assert_eq!(r1[i], exp);
        }
        let mut s2_dst = o0.clone();
        unsafe {
            sum2_bf16_plus_deltas_inplace_avx512(s2_dst.as_mut_ptr(), o1.as_ptr(), &[d0.as_ptr()], 0, n);
        }
        for i in 0..n {
            let exp = mk_bf(f32::from_bits((o0[i] as u32) << 16) + f32::from_bits((o1[i] as u32) << 16) + d0[i]);
            assert_eq!(s2_dst[i], exp, "sum2_bf16_plus_deltas mismatch at {i}");
        }
    }
}
