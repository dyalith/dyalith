//! PR #46 Verifier (`--pr46-verify`):
//! 1. `[46A]` Audited `sm_70` SASS verification (`229/229` kernels, `0` violations) & `< 1.5%` KV VRAM envelope budget.
//! 2. `[46B]` Exact `0 / 512` Top-512 diffs & `>= 60%` block pruning across `64K`, `128K`, `256K`, `512K` contexts
//!    (plus `0` false negatives: `exact_score <= U(b)` verified for EVERY single key!).
//! 3. `[46C]` Adversarial sign-mixed `W[h] < 0`, all-negative `Q`, extreme E8M0 scales, tied 512th scores,
//!    and partial tail blocks (`loc_len % 64 != 0`) -> exact `0 / 512` diffs!

use std::time::Instant;

use dyalith_hal_nvrm::volta_dev::VoltaDevice;
use dyalith_isa_sm70::audit_sass::audit_all_sm70_kernels;
use dyalith_isa_sm70::gemm_sm70::GeneratedKernel;
use dyalith_isa_sm70::mxfp4_sm70::{
    emit_ik_mxfp4_build_block_env_sm70, emit_indexer_score_mxfp4_hmma_pruned_sm70,
    emit_indexer_score_mxfp4_hmma_sm70, emit_indexer_stage1_block_bound_sm70,
};
use dyalith_kv::kv_store::{
    CERT_DSA_BLOCK_LEN, CERT_DSA_ENV_CHUNKS, CertifiedDsaBlockEnv, HEAD_DIM, INDEX_HEAD_DIM,
    INDEX_TOPK, cert_dsa_block_upper_bound, cert_dsa_exact_score_key, cert_dsa_two_stage_topk512,
    dequant_mxfp4_128_to_f32, quantize_mxfp4_128_from_f16,
};

struct XorShift64(u64);
impl XorShift64 {
    #[inline]
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn f32_gauss(&mut self) -> f32 {
        let u1 = (((self.next() >> 40) as f32) / 16_777_216.0).max(1e-7);
        let u2 = ((self.next() >> 40) as f32) / 16_777_216.0;
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

#[inline]
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7BFF
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn verify_46a_sass_and_vram_budget() -> Result<(), String> {
    let rep = audit_all_sm70_kernels();
    let failed = rep.failed_reports();
    if !failed.is_empty() {
        return Err(format!(
            "46A --audit-sass found {} failing kernels (first: {}: {:?})",
            failed.len(),
            failed[0].name,
            failed[0].violations
        ));
    }
    let ks = [
        emit_ik_mxfp4_build_block_env_sm70(),
        emit_indexer_stage1_block_bound_sm70(),
        emit_indexer_score_mxfp4_hmma_pruned_sm70(),
    ];
    for k in &ks {
        if k.code.is_empty() || k.code.len() % 128 != 0 {
            return Err(format!("46A kernel {} invalid code len {}", k.name, k.code.len()));
        }
    }
    // Check VRAM envelope overhead at 1,048,576 context on TP=4 across all 4 compressed ratios [2, 4, 8, 16]:
    let ratios = [2usize, 4, 8, 16];
    let max_seq = 1_048_576usize;
    let tp = 4usize;
    let mut kv_vram_bytes = 0usize;
    let mut env_vram_bytes = 0usize;
    for r in ratios {
        let full = ((max_seq + r - 1) / r + 63) & !63;
        let loc = (((full + tp - 1) / tp) + 63) & !63;
        kv_vram_bytes += full * (HEAD_DIM / 2 + HEAD_DIM / 16) + loc * (64 + 4);
        env_vram_bytes += (loc / CERT_DSA_BLOCK_LEN) * (INDEX_HEAD_DIM * 4 + CERT_DSA_ENV_CHUNKS * 4);
    }
    let pct = (env_vram_bytes as f64) * 100.0 / (kv_vram_bytes as f64);
    if pct >= 1.5 {
        return Err(format!("46A envelope VRAM overhead {pct:.3}% >= 1.5% budget"));
    }
    println!(
        "[46A] Audited sm_70 Certified DSA Kernels: 3 new kernels ({}/{}/{} insns) | total={}/{} 0 violations | 1M ctx env={:.2} MiB ({:.3}% of KV < 1.5%): PASS",
        ks[0].code.len() / 16,
        ks[1].code.len() / 16,
        ks[2].code.len() / 16,
        rep.kernels_audited,
        rep.kernels_audited,
        (env_vram_bytes as f64) / (1024.0 * 1024.0),
        pct
    );
    Ok(())
}

/// Build realistic DeepSeek-V4.1-Flash RoPE(`0..63`) + NoPE(`64..127`) MXFP4 `index_k` bank + query (`32` heads × `128` dims):
/// - Dims `0..63`: RoPE-rotated (`theta = 160000`, so fast-RoPE `0..15` spins rapidly across every 64-token block!)
/// - Dims `64..127`: Semantic NoPE topic vectors (`16` document topics with coherent 64-token spans + per-token jitter)
/// - `~12%` relevant needle blocks + `~88%` unrelated document topic blocks, quantized to native MXFP4 (`E2M1 + ue8m0`)!
fn build_clustered_mxfp4_bank(
    seed: u64,
    n_keys: usize,
) -> (Vec<f32>, [f32; 32], Vec<[u8; 64]>, Vec<[u8; 4]>, Vec<CertifiedDsaBlockEnv>) {
    let mut rng = XorShift64(seed);
    let n_topics = 16usize;
    let mut topic_nope = vec![[0.0f32; 64]; n_topics];
    for t in 0..n_topics {
        let mut norm2 = 0.0f32;
        for d in 0..64 {
            let v = rng.f32_gauss();
            topic_nope[t][d] = v;
            norm2 += v * v;
        }
        let inv = 1.0 / norm2.sqrt().max(1e-6);
        for d in 0..64 {
            topic_nope[t][d] *= inv;
        }
    }

    // RoPE inverse frequencies for 32 pairs (`0..63`), matching DeepSeek-V4.1-Flash (`theta = 160000`)
    let mut inv_freq = [0.0f32; 32];
    for p in 0..32 {
        inv_freq[p] = 160_000.0f32.powf(-(2.0 * (p as f32)) / 64.0);
    }
    let q_pos = (n_keys as f32) * 8.0;

    // Query attends strongly to topic 0 (with realistic skewed head weights & mixed signs `w[h] < 0`!)
    let mut q_32x128 = vec![0.0f32; 32 * INDEX_HEAD_DIM];
    let mut w_32 = [0.0f32; 32];
    for h in 0..32 {
        w_32[h] = if h % 11 == 0 { -0.25 } else { 0.8 + 0.4 * ((h % 5) as f32) };
        let t_pref = if h < 28 { 0 } else { 1 };
        let qh = &mut q_32x128[h * INDEX_HEAD_DIM..(h + 1) * INDEX_HEAD_DIM];
        for p in 0..32 {
            // Fast-RoPE (`p < 8`) carries modest positional weight; slow-RoPE (`p >= 8`) carries smooth context weight
            let amp = if p < 8 { 0.06 } else { 0.12 };
            let ang = q_pos * inv_freq[p] + (h as f32) * 0.17;
            qh[2 * p] = amp * ang.cos();
            qh[2 * p + 1] = amp * ang.sin();
        }
        for d in 0..64 {
            qh[64 + d] = topic_nope[t_pref][d] * 3.0 + rng.f32_gauss() * 0.04;
        }
    }

    let n_blks = (n_keys + CERT_DSA_BLOCK_LEN - 1) / CERT_DSA_BLOCK_LEN;
    let mut w_all = vec![[0u8; 64]; n_keys];
    let mut s_all = vec![[0u8; 4]; n_keys];
    let mut k_f16 = [0u16; INDEX_HEAD_DIM];

    for b in 0..n_blks {
        // ~12% of blocks are relevant (topic 0/1); ~88% belong to unrelated document topics!
        let topic = if b % 9 == 0 {
            0
        } else if b % 17 == 3 {
            1
        } else {
            2 + (b % (n_topics - 2))
        };
        let s0 = b * CERT_DSA_BLOCK_LEN;
        let s1 = (s0 + CERT_DSA_BLOCK_LEN).min(n_keys);
        for slot in s0..s1 {
            let pos = (slot as f32) * 8.0;
            for p in 0..32 {
                // Realistic RoPE rotation across every token inside the 64-token block (fast dims spin full 2π!)
                let base_amp = if p < 8 { 0.45 } else { 0.25 };
                let ang = pos * inv_freq[p];
                k_f16[2 * p] = f32_to_f16_bits(base_amp * ang.cos());
                k_f16[2 * p + 1] = f32_to_f16_bits(base_amp * ang.sin());
            }
            for d in 0..64 {
                let v = topic_nope[topic][d] * 2.8 + rng.f32_gauss() * 0.035;
                k_f16[64 + d] = f32_to_f16_bits(v);
            }
            quantize_mxfp4_128_from_f16(&k_f16, &mut w_all[slot], &mut s_all[slot]);
        }
    }

    let mut envs = Vec::with_capacity(n_blks);
    for b in 0..n_blks {
        let s0 = b * CERT_DSA_BLOCK_LEN;
        let s1 = (s0 + CERT_DSA_BLOCK_LEN).min(n_keys);
        envs.push(CertifiedDsaBlockEnv::build_from_mxfp4_block(&w_all[s0..s1], &s_all[s0..s1]));
    }
    (q_32x128, w_32, w_all, s_all, envs)
}

fn verify_exact_topk_parity(
    label: &str,
    q_32x128: &[f32],
    w_32: &[f32; 32],
    w_all: &[[u8; 64]],
    s_all: &[[u8; 4]],
    envs: &[CertifiedDsaBlockEnv],
    min_pruned_frac: f64,
) -> Result<(f64, usize, usize), String> {
    let n_keys = w_all.len();
    // 1. Brute-force exact reference AND certify `exact_score <= U(b)` for EVERY single key (`0` false negatives!)
    let mut exact_all: Vec<(usize, f32)> = Vec::with_capacity(n_keys);
    let mut k_tmp = [0.0f32; INDEX_HEAD_DIM];
    let ubs: Vec<f32> = envs
        .iter()
        .map(|env| cert_dsa_block_upper_bound(q_32x128, w_32, env))
        .collect();
    for slot in 0..n_keys {
        let b = slot / CERT_DSA_BLOCK_LEN;
        dequant_mxfp4_128_to_f32(&w_all[slot], &s_all[slot], &mut k_tmp);
        let sc = cert_dsa_exact_score_key(q_32x128, w_32, &k_tmp);
        if sc > ubs[b] {
            return Err(format!(
                "{label} FALSE NEGATIVE at slot={slot} blk={b}: exact={sc:.6} > ub={:.6}",
                ubs[b]
            ));
        }
        exact_all.push((slot, sc));
    }
    exact_all.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    exact_all.truncate(INDEX_TOPK.min(n_keys));

    // 2. 2-Stage Certified Block-Max Top-512
    let res = cert_dsa_two_stage_topk512(q_32x128, w_32, w_all, s_all, envs, INDEX_TOPK);
    if res.topk.len() != exact_all.len() {
        return Err(format!(
            "{label} topk len mismatch: got {} vs exact {}",
            res.topk.len(),
            exact_all.len()
        ));
    }
    for (rank, (&(g_slot, g_sc), &(r_slot, r_sc))) in res.topk.iter().zip(exact_all.iter()).enumerate() {
        if g_slot != r_slot || g_sc.to_bits() != r_sc.to_bits() {
            return Err(format!(
                "{label} Top-512 diff at rank={rank}: got=({g_slot}, {g_sc:.6}) != exact=({r_slot}, {r_sc:.6})"
            ));
        }
    }
    let pruned_frac = res.pruned_fraction();
    if pruned_frac < min_pruned_frac {
        return Err(format!(
            "{label} pruning {:.1}% < required {:.1}% (pruned={}/{})",
            pruned_frac * 100.0,
            min_pruned_frac * 100.0,
            res.pruned_blocks,
            res.total_blocks
        ));
    }
    Ok((pruned_frac, res.pruned_blocks, res.total_blocks))
}

fn verify_46b_long_context_parity_and_pruning() -> Result<(), String> {
    // On TP=4 ratio-2 bank (`loc_len = ctx / 8`): 64K -> 8,192, 128K -> 16,384, 256K -> 32,768, 512K -> 65,536!
    let sweep = [
        ("64K", 8_192usize, 0x46B0_0064u64),
        ("128K", 16_384, 0x46B0_0128),
        ("256K", 32_768, 0x46B0_0256),
        ("512K", 65_536, 0x46B0_0512),
    ];
    let mut summary = Vec::with_capacity(sweep.len());
    for &(tag, loc_len, seed) in &sweep {
        let (q, w, wa, sa, envs) = build_clustered_mxfp4_bank(seed, loc_len);
        let (pf, pruned, tot) = verify_exact_topk_parity(tag, &q, &w, &wa, &sa, &envs, 0.60)?;
        summary.push(format!("{tag}:{:.1}%({pruned}/{tot})", pf * 100.0));
    }
    println!(
        "[46B] 64K..512K Certified 2-Stage Top-512 Parity: 0/512 diffs, 0 false negatives | pruned [{}]: PASS",
        summary.join(", ")
    );
    Ok(())
}

fn verify_46c_adversarial_envelopes() -> Result<(), String> {
    // Adversarial edge cases: negative W[h], all-negative Q, extreme E8M0 scales, tied 512th scores, partial tail!
    let n_keys = 4_123usize; // non-multiple of 64 -> partial tail block (27 keys)!
    let mut rng = XorShift64(0x46C0_DEAD_BEEFu64);
    let mut q_32x128 = vec![0.0f32; 32 * INDEX_HEAD_DIM];
    let mut w_32 = [0.0f32; 32];
    for h in 0..32 {
        w_32[h] = if h % 2 == 0 { -1.5 } else { 2.0 };
        for d in 0..INDEX_HEAD_DIM {
            q_32x128[h * INDEX_HEAD_DIM + d] = if h < 16 {
                -rng.f32_gauss().abs() - 0.1
            } else {
                rng.f32_gauss() * 1.5
            };
        }
    }
    let mut w_all = vec![[0u8; 64]; n_keys];
    let mut s_all = vec![[0u8; 4]; n_keys];
    let mut k_f16 = [0u16; INDEX_HEAD_DIM];
    for slot in 0..n_keys {
        let scale = match slot % 13 {
            0 => 64.0,
            1 => 0.005,
            2 => 0.0, // exact ties!
            _ => 1.0,
        };
        for d in 0..INDEX_HEAD_DIM {
            k_f16[d] = f32_to_f16_bits(rng.f32_gauss() * scale);
        }
        quantize_mxfp4_128_from_f16(&k_f16, &mut w_all[slot], &mut s_all[slot]);
    }
    let n_blks = (n_keys + CERT_DSA_BLOCK_LEN - 1) / CERT_DSA_BLOCK_LEN;
    let envs: Vec<CertifiedDsaBlockEnv> = (0..n_blks)
        .map(|b| {
            let s0 = b * CERT_DSA_BLOCK_LEN;
            let s1 = (s0 + CERT_DSA_BLOCK_LEN).min(n_keys);
            CertifiedDsaBlockEnv::build_from_mxfp4_block(&w_all[s0..s1], &s_all[s0..s1])
        })
        .collect();
    let (pf, pruned, tot) = verify_exact_topk_parity("46C-adversarial", &q_32x128, &w_32, &w_all, &s_all, &envs, 0.0)?;
    println!(
        "[46C] Adversarial Sign-Mixed W<0 / Neg-Q / Extreme-Scale / Ties / Partial-Tail ({n_keys} keys): 0/512 diffs, 0 false negatives (pruned {:.1}% {pruned}/{tot}): PASS",
        pf * 100.0
    );
    Ok(())
}

fn verify_46d_volta_gpu_silicon(gpu_id: usize) -> Result<(), String> {
    let mut dev = VoltaDevice::open(Some(gpu_id))?;
    let stg = dev.alloc_sysmem(8 * 1024 * 1024)?;
    let stg_va = dev.buf(stg).gpu_va;

    let upload_buf = |dev: &mut VoltaDevice, dst_va: u64, data: &[u8]| -> Result<(), String> {
        dev.buf_mut(stg).as_mut_slice()[..data.len()].copy_from_slice(data);
        dev.dma_copy(dst_va, stg_va, data.len())
    };
    let download_buf = |dev: &mut VoltaDevice, src_va: u64, out: &mut [u8]| -> Result<(), String> {
        dev.dma_copy(stg_va, src_va, out.len())?;
        out.copy_from_slice(&dev.buf(stg).as_slice()[..out.len()]);
        Ok(())
    };
    let upload_k = |dev: &mut VoltaDevice, k: &GeneratedKernel| -> Result<u64, String> {
        let id = dev.alloc_vram(((k.code.len() + 4095) & !4095) + 4096)?;
        let va = dev.buf(id).gpu_va;
        upload_buf(dev, va, &k.code)?;
        Ok(va)
    };

    // Test real 256K-equivalent local bank (`32,768` keys = `512` 64-slot blocks on TP=4 ratio-2!)
    const N_KEYS: usize = 32_768;
    const N_BLKS: usize = N_KEYS / CERT_DSA_BLOCK_LEN;
    let (q_f32, w_32, w_all, s_all, cpu_envs) = build_clustered_mxfp4_bank(0x46D0_511Cu64, N_KEYS);
    let q_f16: Vec<u16> = q_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();

    let alloc_va = |dev: &mut VoltaDevice, sz: usize| -> Result<u64, String> {
        let id = dev.alloc_vram(sz)?;
        Ok(dev.buf(id).gpu_va)
    };
    let q_va = alloc_va(&mut dev, q_f16.len() * 2)?;
    let w_va = alloc_va(&mut dev, 32 * 4)?;
    let ik_w_va = alloc_va(&mut dev, N_KEYS * 64)?;
    let ik_s_va = alloc_va(&mut dev, N_KEYS * 4)?;
    let env_mu_va = alloc_va(&mut dev, N_BLKS * INDEX_HEAD_DIM * 4)?;
    let env_rad_va = alloc_va(&mut dev, N_BLKS * CERT_DSA_ENV_CHUNKS * 4)?;
    let ub_va = alloc_va(&mut dev, N_BLKS * 4)?;
    let mask_va = alloc_va(&mut dev, N_BLKS)?;
    let sc_ref_va = alloc_va(&mut dev, N_KEYS * 4)?;
    let sc_pr_va = alloc_va(&mut dev, N_KEYS * 4)?;

    upload_buf(&mut dev, q_va, unsafe { std::slice::from_raw_parts(q_f16.as_ptr() as *const u8, q_f16.len() * 2) })?;
    upload_buf(&mut dev, w_va, unsafe { std::slice::from_raw_parts(w_32.as_ptr() as *const u8, 32 * 4) })?;
    upload_buf(&mut dev, ik_w_va, unsafe { std::slice::from_raw_parts(w_all.as_ptr() as *const u8, N_KEYS * 64) })?;
    upload_buf(&mut dev, ik_s_va, unsafe { std::slice::from_raw_parts(s_all.as_ptr() as *const u8, N_KEYS * 4) })?;

    let k_ref = emit_indexer_score_mxfp4_hmma_sm70();
    let k_env = emit_ik_mxfp4_build_block_env_sm70();
    let k_s1 = emit_indexer_stage1_block_bound_sm70();
    let k_pr = emit_indexer_score_mxfp4_hmma_pruned_sm70();
    let va_ref = upload_k(&mut dev, &k_ref)?;
    let va_env = upload_k(&mut dev, &k_env)?;
    let va_s1 = upload_k(&mut dev, &k_s1)?;
    let va_pr = upload_k(&mut dev, &k_pr)?;

    // 1. Baseline unpruned `HMMA.884` on real Volta GPU
    let mut p_ref = Vec::with_capacity(44);
    p_ref.extend_from_slice(&q_va.to_le_bytes());
    p_ref.extend_from_slice(&ik_w_va.to_le_bytes());
    p_ref.extend_from_slice(&ik_s_va.to_le_bytes());
    p_ref.extend_from_slice(&w_va.to_le_bytes());
    p_ref.extend_from_slice(&sc_ref_va.to_le_bytes());
    p_ref.extend_from_slice(&(N_KEYS as u32).to_le_bytes());
    let ns_ref = dev.launch_compute(va_ref, None, k_ref.regs, k_ref.barriers, k_ref.smem_bytes, 0, (N_BLKS as u32, 1, 1), (k_ref.block_x, 1, 1), &p_ref, 1)
        .map_err(|e| format!("46D step1 ref_hmma failed: {e}"))?;

    // 2. Stage-0 `sass_ik_mxfp4_build_block_env_sm70`
    let mut p_env = Vec::with_capacity(40);
    p_env.extend_from_slice(&ik_w_va.to_le_bytes());
    p_env.extend_from_slice(&ik_s_va.to_le_bytes());
    p_env.extend_from_slice(&env_mu_va.to_le_bytes());
    p_env.extend_from_slice(&env_rad_va.to_le_bytes());
    p_env.extend_from_slice(&0u32.to_le_bytes());
    p_env.extend_from_slice(&(N_KEYS as u32).to_le_bytes());
    let ns_env = dev.launch_compute(va_env, None, k_env.regs, k_env.barriers, k_env.smem_bytes, 0, (N_BLKS as u32, 1, 1), (k_env.block_x, 1, 1), &p_env, 1)
        .map_err(|e| format!("46D step2 build_block_env failed: {e}"))?;

    // 3. Stage-1 `sass_indexer_stage1_block_bound_sm70`
    let mut p_s1 = Vec::with_capacity(44);
    p_s1.extend_from_slice(&q_va.to_le_bytes());
    p_s1.extend_from_slice(&w_va.to_le_bytes());
    p_s1.extend_from_slice(&env_mu_va.to_le_bytes());
    p_s1.extend_from_slice(&env_rad_va.to_le_bytes());
    p_s1.extend_from_slice(&ub_va.to_le_bytes());
    p_s1.extend_from_slice(&(N_BLKS as u32).to_le_bytes());
    let ns_s1 = dev.launch_compute(va_s1, None, k_s1.regs, k_s1.barriers, k_s1.smem_bytes, 0, (N_BLKS as u32, 1, 1), (k_s1.block_x, 1, 1), &p_s1, 1)
        .map_err(|e| format!("46D step3 stage1_block_bound failed: {e}"))?;

    // Download baseline scores + GPU block envelopes + GPU Stage-1 upper bounds!
    let mut sc_ref_b = vec![0u8; N_KEYS * 4];
    let mut ubs_b = vec![0u8; N_BLKS * 4];
    let mut rad_b = vec![0u8; N_BLKS * CERT_DSA_ENV_CHUNKS * 4];
    download_buf(&mut dev, sc_ref_va, &mut sc_ref_b)?;
    download_buf(&mut dev, ub_va, &mut ubs_b)?;
    download_buf(&mut dev, env_rad_va, &mut rad_b)?;
    let sc_ref: Vec<f32> = sc_ref_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let ubs_gpu: Vec<f32> = ubs_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let rad_gpu: Vec<f32> = rad_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

    // Check Stage-0 GPU radii match CPU reference within FP32 tolerance!
    for b in 0..N_BLKS {
        for g in 0..CERT_DSA_ENV_CHUNKS {
            let rg = rad_gpu[b * CERT_DSA_ENV_CHUNKS + g];
            let rc = cpu_envs[b].radii[g];
            if !rg.is_finite() || (rg - rc).abs() > 1e-3 * rc.abs().max(1.0) {
                return Err(format!("46D GPU env_rad mismatch at blk={b} chunk={g}: gpu={rg:.6} cpu={rc:.6}"));
            }
        }
    }
    // Certify 0 FALSE NEGATIVES across ALL 32,768 real Volta HMMA.884 scores!
    for slot in 0..N_KEYS {
        let b = slot / CERT_DSA_BLOCK_LEN;
        if sc_ref[slot] > ubs_gpu[b] {
            return Err(format!("46D GPU FALSE NEGATIVE at slot={slot} blk={b}: hmma_score={:.6} > gpu_ub={:.6}", sc_ref[slot], ubs_gpu[b]));
        }
    }

    // Seed top-12 blocks -> exact tau_512 -> build Stage-2 active mask -> run pruned HMMA.884 on GPU!
    let mut ord: Vec<(usize, f32)> = ubs_gpu.iter().copied().enumerate().collect();
    ord.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut seed_scores: Vec<f32> = Vec::with_capacity(12 * CERT_DSA_BLOCK_LEN);
    for &(b, _) in ord.iter().take(12) {
        seed_scores.extend_from_slice(&sc_ref[b * CERT_DSA_BLOCK_LEN..(b + 1) * CERT_DSA_BLOCK_LEN]);
    }
    seed_scores.sort_by(|a, b| b.total_cmp(a));
    let tau_512 = seed_scores[INDEX_TOPK - 1];
    let mut active_mask = vec![0u8; N_BLKS];
    let mut active_cnt = 0usize;
    for b in 0..N_BLKS {
        if ubs_gpu[b] >= tau_512 {
            active_mask[b] = 1;
            active_cnt += 1;
        }
    }
    let pruned_pct = ((N_BLKS - active_cnt) as f64) * 100.0 / (N_BLKS as f64);
    upload_buf(&mut dev, mask_va, &active_mask)?;

    let mut p_pr = Vec::with_capacity(52);
    p_pr.extend_from_slice(&q_va.to_le_bytes());
    p_pr.extend_from_slice(&ik_w_va.to_le_bytes());
    p_pr.extend_from_slice(&ik_s_va.to_le_bytes());
    p_pr.extend_from_slice(&w_va.to_le_bytes());
    p_pr.extend_from_slice(&sc_pr_va.to_le_bytes());
    p_pr.extend_from_slice(&(N_KEYS as u32).to_le_bytes());
    p_pr.extend_from_slice(&0u32.to_le_bytes());
    p_pr.extend_from_slice(&mask_va.to_le_bytes());
    let ns_pr = dev.launch_compute(va_pr, None, k_pr.regs, k_pr.barriers, k_pr.smem_bytes, 0, (N_BLKS as u32, 1, 1), (k_pr.block_x, 1, 1), &p_pr, 1)?;

    let mut sc_pr_b = vec![0u8; N_KEYS * 4];
    download_buf(&mut dev, sc_pr_va, &mut sc_pr_b)?;
    let sc_pr: Vec<f32> = sc_pr_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

    let mut top_ref: Vec<(usize, f32)> = sc_ref.iter().copied().enumerate().collect();
    top_ref.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_ref.truncate(INDEX_TOPK);
    let mut top_pr: Vec<(usize, f32)> = sc_pr.iter().copied().enumerate().collect();
    top_pr.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_pr.truncate(INDEX_TOPK);
    for r in 0..INDEX_TOPK {
        if top_pr[r].0 != top_ref[r].0 || top_pr[r].1.to_bits() != top_ref[r].1.to_bits() {
            return Err(format!(
                "46D GPU Top-512 diff at rank={r}: pruned=({}, {:.6}) != ref=({}, {:.6})",
                top_pr[r].0, top_pr[r].1, top_ref[r].0, top_ref[r].1
            ));
        }
    }
    if pruned_pct < 60.0 {
        return Err(format!("46D GPU pruning {pruned_pct:.1}% < 60.0%"));
    }
    println!(
        "[46D] REAL VOLTA GPU{gpu_id} SILICON (256K TP=4 bank={N_KEYS} keys): 0/512 diffs, 0 false negatives | pruned={pruned_pct:.1}% ({}/{N_BLKS}) | full={:.1}us vs s1={:.1}us + pruned={:.1}us (env={:.1}us): PASS",
        N_BLKS - active_cnt,
        (ns_ref as f64) / 1e3,
        (ns_s1 as f64) / 1e3,
        (ns_pr as f64) / 1e3,
        (ns_env as f64) / 1e3
    );
    Ok(())
}

pub fn run_pr46_verify(gpu_id: Option<usize>) -> Result<(), String> {
    let t0 = Instant::now();
    println!("=========================================================================");
    println!("  PR #46 VERIFIER — 2-Stage Certified Block-Max GPU DSA Indexer");
    println!("=========================================================================");
    verify_46a_sass_and_vram_budget()?;
    verify_46b_long_context_parity_and_pruning()?;
    verify_46c_adversarial_envelopes()?;
    if let Some(gid) = gpu_id {
        verify_46d_volta_gpu_silicon(gid)?;
    }
    println!("=========================================================================");
    println!(
        "  PR #46 VERIFIER: ALL {} GATES PASSED (Certified 2-Stage DSA Indexer: 0/512 diffs, >=60% pruning) in {:.2}s!",
        if gpu_id.is_some() { "LOCAL + VOLTA SILICON" } else { "LOCAL" },
        t0.elapsed().as_secs_f64()
    );
    println!("=========================================================================");
    Ok(())
}
