//! Chunkwise Parallel Gated DeltaNet Prefill via WY Representation (`chunk_size = 32 | 64`).
//!
//! ## Scientific Lineage
//! - **C. H. Bischof & C. Van Loan** (*SIAM J. Sci. Stat. Comput.* 8(1):s2–s13, 1987) — compact
//!   WY representation of products of Householder-like rank-1 updates `(I - β_t k_t k_tᵀ)`.
//! - **D. K. Faddeev & V. N. Faddeeva** (*Computational Methods of Linear Algebra*, Leningrad /
//!   Moscow, 1960–1963) — exact triangular forward-substitution and numerically stable matrix
//!   factorization principles.
//! - **S. Yang, B. Wang, Y. Zhang, Y. Shen, & Y. Kim** (*Gated Delta Networks*, 2024–2025),
//!   **FLA / FlashQLA**, and **SGLang** chunkwise parallel DeltaNet (2025–2026) — chunkwise
//!   WY transform converting recurrent `M=1` state updates into dense GEMMs ready for
//!   Volta `HMMA.884` Tensor Core offload. See `FOUNDATIONS.md`.
//!
//! Pure `std` Rust — zero external crates, zero CUDA, zero unsafe code.
//!
//! ## Mathematical Equivalence
//! Given per-head state `S ∈ R^{D_v × D_k}` (row-major `[h, j, i]`), step recurrence at token `t` is:
//! - `g_t = softplus(α_t + dt_bias_h) * ssm_a_h` (`<= 0` when `ssm_a_h <= 0`)
//! - `γ_t = exp(g_t)`, `β_t = sigmoid(β_raw_t)`
//! - `S_t = γ_t S_{t-1} + β_t (v_t - γ_t S_{t-1} k_t) k_tᵀ`
//! - `o_t = S_t q_t`
//!
//! Inside a chunk of length `C <= chunk_size`, define cumulative log-decay `G_t = Σ_{r=0..t} g_r`:
//! - Strictly lower-triangular interaction matrix `L_{t,s} = β_t · exp(G_t - G_s) · (k_sᵀ k_t)` (`t > s`).
//! - Solve `(I + L) U = diag(β) V` and `(I + L) W = diag(β · exp(G)) K` via forward substitution.
//! - Effective delta matrix `D = U - W S_0ᵀ` (dense GEMM `[C, D_k] × [D_k, D_v]`).
//! - Causal intra-chunk matrix `A_{t,s} = exp(G_t - G_s) · (q_tᵀ k_s)` for `t >= s` (`0` for `t < s`).
//! - Chunk outputs `O = (diag(exp(G)) Q) S_0ᵀ + A D` (dense GEMMs!).
//! - Final chunk state `S_C = exp(G_{C-1}) S_0 + Dᵀ (diag(exp(G_{C-1} - G)) K)` (dense GEMM!).
//!
//! Computing `exp(G_t - G_s)` directly (never dividing `exp(G_t) / exp(G_s)`) prevents `0/0 = NaN`
//! under steep exponential decays.

/// Mapping from value head index `h ∈ 0..h_v` to shared query/key head index `kh ∈ 0..h_k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadMapping {
    /// `kh = h % h_k` (matches Dyalith `deltanet_step_d128` kernel convention).
    Modulo,
    /// `kh = h / (h_v / h_k)` (contiguous grouped-query layout).
    Grouped,
}

impl HeadMapping {
    #[inline]
    pub fn key_head(self, v_head: usize, h_v: usize, h_k: usize) -> usize {
        match self {
            Self::Modulo => v_head % h_k,
            Self::Grouped => v_head / (h_v / h_k),
        }
    }
}

/// Model geometry and chunking parameters for Gated DeltaNet WY prefill.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaNetConfig {
    /// Number of value heads (e.g. `32` for `Qwen3.5-9B`, `48` for `Qwen3.8-27B`).
    pub h_v: usize,
    /// Number of query/key heads (e.g. `16`).
    pub h_k: usize,
    /// Key / state column dimension (`128`).
    pub d_k: usize,
    /// Value / state row dimension (`128`).
    pub d_v: usize,
    /// Chunk size (`32` or `64`).
    pub chunk_size: usize,
    /// Epsilon used for L2 normalization floor of `q` and `k`.
    pub norm_eps: f32,
    /// Value-head to key-head mapping convention.
    pub head_map: HeadMapping,
}

impl DeltaNetConfig {
    /// Preset for `Qwen3.5-9B` DeltaNet layers (`H_v=32, H_k=16, D=128`).
    pub const fn qwen35_9b(chunk_size: usize) -> Self {
        Self {
            h_v: 32,
            h_k: 16,
            d_k: 128,
            d_v: 128,
            chunk_size,
            norm_eps: 1e-6,
            head_map: HeadMapping::Modulo,
        }
    }

    /// Preset for `Qwen3.8-27B` DeltaNet layers (`H_v=48, H_k=16, D=128`).
    pub const fn qwen38_27b(chunk_size: usize) -> Self {
        Self {
            h_v: 48,
            h_k: 16,
            d_k: 128,
            d_v: 128,
            chunk_size,
            norm_eps: 1e-6,
            head_map: HeadMapping::Modulo,
        }
    }

    /// Validate geometry invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.h_v == 0 || self.h_k == 0 || self.h_v % self.h_k != 0 {
            return Err(format!("h_v={} must be a positive multiple of h_k={}", self.h_v, self.h_k));
        }
        if self.d_k == 0 || self.d_v == 0 {
            return Err("d_k and d_v must be > 0".to_string());
        }
        if !matches!(self.chunk_size, 32 | 64) {
            return Err(format!("chunk_size={} must be 32 or 64", self.chunk_size));
        }
        Ok(())
    }

    /// Width of one token's packed `[Q | K | V]` slice.
    #[inline]
    pub const fn qkv_stride(&self) -> usize {
        self.h_k * self.d_k + self.h_k * self.d_k + self.h_v * self.d_v
    }

    /// Total elements in the recurrent state buffer `[h_v, d_v, d_k]`.
    #[inline]
    pub const fn state_len(&self) -> usize {
        self.h_v * self.d_v * self.d_k
    }
}

/// Workspace buffers holding dense GEMM operands for one chunk (reusable across chunks/heads).
pub struct WyChunkWorkspace {
    pub q_norm: Vec<f32>,    // [C, d_k]
    pub k_norm: Vec<f32>,    // [C, d_k]
    pub v_buf: Vec<f32>,     // [C, d_v]
    pub g_cum: Vec<f64>,     // [C]
    pub beta_sig: Vec<f32>,  // [C]
    pub l_mat: Vec<f32>,     // [C, C] strictly lower triangular
    pub u_mat: Vec<f32>,     // [C, d_v]
    pub w_mat: Vec<f32>,     // [C, d_k]
    pub d_mat: Vec<f32>,     // [C, d_v]
    pub a_mat: Vec<f32>,     // [C, C] lower triangular (inclusive)
    pub q_scaled: Vec<f32>,  // [C, d_k] = diag(exp(G)) * Q
    pub k_tail: Vec<f32>,    // [C, d_k] = diag(exp(G_{C-1} - G)) * K
}

impl WyChunkWorkspace {
    pub fn new(cfg: &DeltaNetConfig) -> Self {
        let c = cfg.chunk_size;
        Self {
            q_norm: vec![0.0; c * cfg.d_k],
            k_norm: vec![0.0; c * cfg.d_k],
            v_buf: vec![0.0; c * cfg.d_v],
            g_cum: vec![0.0; c],
            beta_sig: vec![0.0; c],
            l_mat: vec![0.0; c * c],
            u_mat: vec![0.0; c * cfg.d_v],
            w_mat: vec![0.0; c * cfg.d_k],
            d_mat: vec![0.0; c * cfg.d_v],
            a_mat: vec![0.0; c * c],
            q_scaled: vec![0.0; c * cfg.d_k],
            k_tail: vec![0.0; c * cfg.d_k],
        }
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Normalize `q` (`1 / (||q|| * sqrt(d_k))`) and `k` (`1 / ||k||`) matching `deltanet_step_d128`.
#[inline]
fn normalize_qk(q_raw: &[f32], k_raw: &[f32], eps: f32, q_out: &mut [f32], k_out: &mut [f32]) {
    let dk = q_raw.len();
    let q_n = q_raw.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
    let k_n = k_raw.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
    let q_scale = 1.0 / (q_n * (dk as f32).sqrt());
    let k_scale = 1.0 / k_n;
    for i in 0..dk {
        q_out[i] = q_raw[i] * q_scale;
        k_out[i] = k_raw[i] * k_scale;
    }
}

/// Dense matrix multiply helper `C[m, n] = A[m, k] * B[n, k]^T` (row-major, ready for `HMMA.884` swap).
#[inline]
fn gemm_nt(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        let o_row = &mut out[r * n..(r + 1) * n];
        for c in 0..n {
            let b_row = &b[c * k..(c + 1) * k];
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += a_row[i] * b_row[i];
            }
            o_row[c] = acc;
        }
    }
}

/// Dense matrix multiply-accumulate `C[m, n] += A[m, k] * B[k, n]`.
#[inline]
fn gemm_nn_add(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        let o_row = &mut out[r * n..(r + 1) * n];
        for i in 0..k {
            let av = a_row[i];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[i * n..(i + 1) * n];
            for c in 0..n {
                o_row[c] += av * b_row[c];
            }
        }
    }
}

/// Dense matrix multiply-accumulate `C[n, k] += A[m, n]^T * B[m, k]` (state update GEMM).
#[inline]
fn gemm_tn_add(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    for t in 0..m {
        let a_row = &a[t * n..(t + 1) * n];
        let b_row = &b[t * k..(t + 1) * k];
        for j in 0..n {
            let aj = a_row[j];
            let o_row = &mut out[j * k..(j + 1) * k];
            for i in 0..k {
                o_row[i] += aj * b_row[i];
            }
        }
    }
}

/// Unit lower-triangular forward substitution: solve `(I + L) X = B` in-place on `X`.
/// `l_mat` has stride `c`, strictly lower entries at `t > s`.
#[inline]
fn solve_unit_lower_inplace(l_mat: &[f32], x: &mut [f32], c: usize, cols: usize) {
    for t in 1..c {
        let l_row = &l_mat[t * c..t * c + t];
        let (prev_rows, cur_tail) = x.split_at_mut(t * cols);
        let x_cur = &mut cur_tail[..cols];
        for (s, &lts) in l_row.iter().enumerate() {
            if lts == 0.0 {
                continue;
            }
            let x_prev = &prev_rows[s * cols..(s + 1) * cols];
            for col in 0..cols {
                x_cur[col] -= lts * x_prev[col];
            }
        }
    }
}

/// Reference token-by-token (`M=1`) recurrent Gated DeltaNet over sequence length `seq_len`.
///
/// Layout:
/// - `qkv`: `[seq_len, qkv_stride]` (`Q[h_k*d_k] | K[h_k*d_k] | V[h_v*d_v]`)
/// - `alpha`: `[seq_len, h_v]`
/// - `beta`: `[seq_len, h_v]`
/// - `dt_bias`: `[h_v]`
/// - `ssm_a`: `[h_v]`
/// - `state`: `[h_v, d_v, d_k]` (updated in place)
/// - `out`: `[seq_len, h_v * d_v]`
#[allow(clippy::too_many_arguments)]
pub fn deltanet_recurrent_ref(
    cfg: &DeltaNetConfig,
    qkv: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    seq_len: usize,
    state: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    cfg.validate()?;
    let stride = cfg.qkv_stride();
    let v_off = 2 * cfg.h_k * cfg.d_k;
    let out_stride = cfg.h_v * cfg.d_v;
    if qkv.len() != seq_len * stride
        || alpha.len() != seq_len * cfg.h_v
        || beta.len() != seq_len * cfg.h_v
        || dt_bias.len() != cfg.h_v
        || ssm_a.len() != cfg.h_v
        || state.len() != cfg.state_len()
        || out.len() != seq_len * out_stride
    {
        return Err("deltanet_recurrent_ref: input/output buffer shape mismatch".to_string());
    }

    let mut q = vec![0.0f32; cfg.d_k];
    let mut k = vec![0.0f32; cfg.d_k];
    for t in 0..seq_len {
        let tok_qkv = &qkv[t * stride..(t + 1) * stride];
        let tok_a = &alpha[t * cfg.h_v..(t + 1) * cfg.h_v];
        let tok_b = &beta[t * cfg.h_v..(t + 1) * cfg.h_v];
        let tok_o = &mut out[t * out_stride..(t + 1) * out_stride];

        for h in 0..cfg.h_v {
            let kh = cfg.head_map.key_head(h, cfg.h_v, cfg.h_k);
            let q_raw = &tok_qkv[kh * cfg.d_k..(kh + 1) * cfg.d_k];
            let k_raw = &tok_qkv[cfg.h_k * cfg.d_k + kh * cfg.d_k..cfg.h_k * cfg.d_k + (kh + 1) * cfg.d_k];
            let v_raw = &tok_qkv[v_off + h * cfg.d_v..v_off + (h + 1) * cfg.d_v];
            normalize_qk(q_raw, k_raw, cfg.norm_eps, &mut q, &mut k);

            let g = softplus(tok_a[h] + dt_bias[h]) * ssm_a[h];
            let decay = g.exp();
            let bsig = sigmoid(tok_b[h]);
            let s_head = &mut state[h * cfg.d_v * cfg.d_k..(h + 1) * cfg.d_v * cfg.d_k];

            for j in 0..cfg.d_v {
                let row = &mut s_head[j * cfg.d_k..(j + 1) * cfg.d_k];
                let mut sk = 0.0f32;
                for i in 0..cfg.d_k {
                    row[i] *= decay;
                    sk += row[i] * k[i];
                }
                let delta = (v_raw[j] - sk) * bsig;
                let mut acc = 0.0f32;
                for i in 0..cfg.d_k {
                    row[i] += k[i] * delta;
                    acc += row[i] * q[i];
                }
                tok_o[h * cfg.d_v + j] = acc;
            }
        }
    }
    Ok(())
}

/// Chunkwise parallel WY-representation Gated DeltaNet prefill (`chunk_size = 32 | 64`).
///
/// Processes each chunk via:
/// 1. Lower-triangular interaction matrix `L` and forward-substitution solves for `W` and `U`.
/// 2. Dense GEMMs for `D = U - W S₀ᵀ`, `O = (diag(exp(G)) Q) S₀ᵀ + A D`, and
///    `S_C = exp(G_{C-1}) S₀ + Dᵀ (diag(exp(G_{C-1} - G)) K)`.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_wy_prefill(
    cfg: &DeltaNetConfig,
    qkv: &[f32],
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
    seq_len: usize,
    state: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    cfg.validate()?;
    let stride = cfg.qkv_stride();
    let v_off = 2 * cfg.h_k * cfg.d_k;
    let out_stride = cfg.h_v * cfg.d_v;
    if qkv.len() != seq_len * stride
        || alpha.len() != seq_len * cfg.h_v
        || beta.len() != seq_len * cfg.h_v
        || dt_bias.len() != cfg.h_v
        || ssm_a.len() != cfg.h_v
        || state.len() != cfg.state_len()
        || out.len() != seq_len * out_stride
    {
        return Err("deltanet_wy_prefill: input/output buffer shape mismatch".to_string());
    }
    if seq_len == 0 {
        return Ok(());
    }

    let mut ws = WyChunkWorkspace::new(cfg);
    let mut o_chunk = vec![0.0f32; cfg.chunk_size * cfg.d_v];
    let mut ws0 = vec![0.0f32; cfg.chunk_size * cfg.d_v];

    let mut chunk_start = 0usize;
    while chunk_start < seq_len {
        let c = (seq_len - chunk_start).min(cfg.chunk_size);
        let c_dk = c * cfg.d_k;
        let c_dv = c * cfg.d_v;
        let c_sq = c * c;

        for h in 0..cfg.h_v {
            let kh = cfg.head_map.key_head(h, cfg.h_v, cfg.h_k);
            let mut g_acc = 0.0f64;

            // 1. Gather normalized Q, K, raw V, cumulative log-decay G, and beta_sig for this chunk.
            for t in 0..c {
                let abs_t = chunk_start + t;
                let tok_qkv = &qkv[abs_t * stride..(abs_t + 1) * stride];
                let q_raw = &tok_qkv[kh * cfg.d_k..(kh + 1) * cfg.d_k];
                let k_raw = &tok_qkv[cfg.h_k * cfg.d_k + kh * cfg.d_k..cfg.h_k * cfg.d_k + (kh + 1) * cfg.d_k];
                let v_raw = &tok_qkv[v_off + h * cfg.d_v..v_off + (h + 1) * cfg.d_v];

                normalize_qk(
                    q_raw,
                    k_raw,
                    cfg.norm_eps,
                    &mut ws.q_norm[t * cfg.d_k..(t + 1) * cfg.d_k],
                    &mut ws.k_norm[t * cfg.d_k..(t + 1) * cfg.d_k],
                );
                ws.v_buf[t * cfg.d_v..(t + 1) * cfg.d_v].copy_from_slice(v_raw);

                let g_step = (softplus(alpha[abs_t * cfg.h_v + h] + dt_bias[h]) * ssm_a[h]) as f64;
                g_acc += g_step;
                ws.g_cum[t] = g_acc;
                ws.beta_sig[t] = sigmoid(beta[abs_t * cfg.h_v + h]);
            }

            // 2. Build strictly lower-triangular interaction matrix L and causal intra-chunk A.
            ws.l_mat[..c_sq].fill(0.0);
            ws.a_mat[..c_sq].fill(0.0);
            for t in 0..c {
                let bt = ws.beta_sig[t];
                let gt = ws.g_cum[t];
                let qt = &ws.q_norm[t * cfg.d_k..(t + 1) * cfg.d_k];
                let kt = &ws.k_norm[t * cfg.d_k..(t + 1) * cfg.d_k];
                for s in 0..=t {
                    let gs = ws.g_cum[s];
                    let decay_ts = (gt - gs).exp() as f32;
                    let ks = &ws.k_norm[s * cfg.d_k..(s + 1) * cfg.d_k];
                    let mut qk = 0.0f32;
                    for i in 0..cfg.d_k {
                        qk += qt[i] * ks[i];
                    }
                    ws.a_mat[t * c + s] = decay_ts * qk;

                    if s < t {
                        let mut kk = 0.0f32;
                        for i in 0..cfg.d_k {
                            kk += ks[i] * kt[i];
                        }
                        ws.l_mat[t * c + s] = bt * decay_ts * kk;
                    }
                }
            }

            // 3. Build WY right-hand sides and solve (I + L) U = diag(β) V, (I + L) W = diag(β exp(G)) K.
            let g_last = ws.g_cum[c - 1];
            for t in 0..c {
                let bt = ws.beta_sig[t];
                let decay_t = ws.g_cum[t].exp() as f32;
                let tail_t = (g_last - ws.g_cum[t]).exp() as f32;

                let v_row = &ws.v_buf[t * cfg.d_v..(t + 1) * cfg.d_v];
                let u_row = &mut ws.u_mat[t * cfg.d_v..(t + 1) * cfg.d_v];
                for j in 0..cfg.d_v {
                    u_row[j] = bt * v_row[j];
                }

                let k_row = &ws.k_norm[t * cfg.d_k..(t + 1) * cfg.d_k];
                let q_row = &ws.q_norm[t * cfg.d_k..(t + 1) * cfg.d_k];
                let w_row = &mut ws.w_mat[t * cfg.d_k..(t + 1) * cfg.d_k];
                let qs_row = &mut ws.q_scaled[t * cfg.d_k..(t + 1) * cfg.d_k];
                let kt_row = &mut ws.k_tail[t * cfg.d_k..(t + 1) * cfg.d_k];
                let b_decay_t = bt * decay_t;
                for i in 0..cfg.d_k {
                    w_row[i] = b_decay_t * k_row[i];
                    qs_row[i] = decay_t * q_row[i];
                    kt_row[i] = tail_t * k_row[i];
                }
            }

            solve_unit_lower_inplace(&ws.l_mat[..c_sq], &mut ws.u_mat[..c_dv], c, cfg.d_v);
            solve_unit_lower_inplace(&ws.l_mat[..c_sq], &mut ws.w_mat[..c_dk], c, cfg.d_k);

            // 4. Dense GEMMs against incoming state S₀[d_v, d_k].
            let s_head = &mut state[h * cfg.d_v * cfg.d_k..(h + 1) * cfg.d_v * cfg.d_k];

            // D = U - W * S₀ᵀ
            gemm_nt(&ws.w_mat[..c_dk], s_head, &mut ws0[..c_dv], c, cfg.d_v, cfg.d_k);
            for idx in 0..c_dv {
                ws.d_mat[idx] = ws.u_mat[idx] - ws0[idx];
            }

            // O = (diag(exp(G)) Q) * S₀ᵀ + A * D
            gemm_nt(&ws.q_scaled[..c_dk], s_head, &mut o_chunk[..c_dv], c, cfg.d_v, cfg.d_k);
            gemm_nn_add(&ws.a_mat[..c_sq], &ws.d_mat[..c_dv], &mut o_chunk[..c_dv], c, cfg.d_v, c);

            // Scatter chunk outputs [c, d_v] -> out[chunk_start..chunk_start+c, h, d_v].
            for t in 0..c {
                let dst = &mut out[(chunk_start + t) * out_stride + h * cfg.d_v
                    ..(chunk_start + t) * out_stride + (h + 1) * cfg.d_v];
                dst.copy_from_slice(&o_chunk[t * cfg.d_v..(t + 1) * cfg.d_v]);
            }

            // S_C = exp(G_{C-1}) * S₀ + Dᵀ * (diag(exp(G_{C-1} - G)) K)
            let chunk_decay = g_last.exp() as f32;
            for sv in s_head.iter_mut() {
                *sv *= chunk_decay;
            }
            gemm_tn_add(&ws.d_mat[..c_dv], &ws.k_tail[..c_dk], s_head, c, cfg.d_v, cfg.d_k);
        }

        chunk_start += c;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn verify_equivalence(cfg: DeltaNetConfig, seq_len: usize, seed: u64) {
        let mut rng = seed;
        let stride = cfg.qkv_stride();
        let qkv: Vec<f32> = (0..seq_len * stride).map(|_| lcg(&mut rng) * 0.9).collect();
        let alpha: Vec<f32> = (0..seq_len * cfg.h_v).map(|_| -0.6 + lcg(&mut rng) * 1.2).collect();
        let beta: Vec<f32> = (0..seq_len * cfg.h_v).map(|_| lcg(&mut rng) * 2.0).collect();
        let dt_bias: Vec<f32> = (0..cfg.h_v).map(|i| 0.1 + (i as f32) * 0.02).collect();
        let ssm_a: Vec<f32> = (0..cfg.h_v).map(|i| -0.05 - (i as f32) * 0.008).collect();
        let state0: Vec<f32> = (0..cfg.state_len()).map(|_| lcg(&mut rng) * 0.15).collect();

        let mut s_ref = state0.clone();
        let mut s_wy = state0;
        let mut o_ref = vec![0.0f32; seq_len * cfg.h_v * cfg.d_v];
        let mut o_wy = vec![0.0f32; seq_len * cfg.h_v * cfg.d_v];

        deltanet_recurrent_ref(&cfg, &qkv, &alpha, &beta, &dt_bias, &ssm_a, seq_len, &mut s_ref, &mut o_ref)
            .unwrap();
        deltanet_wy_prefill(&cfg, &qkv, &alpha, &beta, &dt_bias, &ssm_a, seq_len, &mut s_wy, &mut o_wy)
            .unwrap();

        let max_o = o_ref
            .iter()
            .zip(&o_wy)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_s = s_ref
            .iter()
            .zip(&s_wy)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_o < 1e-4 && max_s < 1e-4,
            "mismatch for h_v={} h_k={} chunk={} L={seq_len}: max_o={max_o:.3e} max_s={max_s:.3e}",
            cfg.h_v,
            cfg.h_k,
            cfg.chunk_size
        );
    }

    #[test]
    fn test_wy_matches_recurrent_qwen35_9b_hv32_hk16() {
        for chunk_size in [32usize, 64] {
            let cfg = DeltaNetConfig::qwen35_9b(chunk_size);
            for (i, &seq_len) in [1usize, 17, 32, 64, 137].iter().enumerate() {
                verify_equivalence(cfg, seq_len, 0x35_09_0000 + (chunk_size as u64) * 100 + i as u64);
            }
        }
    }

    #[test]
    fn test_wy_matches_recurrent_qwen38_27b_hv48_hk16() {
        for chunk_size in [32usize, 64] {
            let cfg = DeltaNetConfig::qwen38_27b(chunk_size);
            for (i, &seq_len) in [1usize, 17, 32, 64, 137].iter().enumerate() {
                verify_equivalence(cfg, seq_len, 0x38_27_0000 + (chunk_size as u64) * 100 + i as u64);
            }
        }
    }

    #[test]
    fn test_wy_extreme_decay_no_nan_and_grouped_mapping() {
        let mut cfg = DeltaNetConfig::qwen35_9b(64);
        cfg.head_map = HeadMapping::Grouped;
        let seq_len = 64usize;
        let mut rng = 0xBAD0_DEC0_1234_5678u64;
        let qkv: Vec<f32> = (0..seq_len * cfg.qkv_stride()).map(|_| lcg(&mut rng)).collect();
        let alpha: Vec<f32> = (0..seq_len * cfg.h_v).map(|_| 12.0).collect(); // strong decay!
        let beta: Vec<f32> = (0..seq_len * cfg.h_v).map(|_| 3.0).collect();
        let dt_bias = vec![0.5f32; cfg.h_v];
        let ssm_a = vec![-2.0f32; cfg.h_v]; // g_step ~ -25/tok -> exp(G_63) underflows to 0
        let state0: Vec<f32> = (0..cfg.state_len()).map(|_| lcg(&mut rng) * 0.2).collect();

        let mut s_ref = state0.clone();
        let mut s_wy = state0;
        let mut o_ref = vec![0.0f32; seq_len * cfg.h_v * cfg.d_v];
        let mut o_wy = vec![0.0f32; seq_len * cfg.h_v * cfg.d_v];

        deltanet_recurrent_ref(&cfg, &qkv, &alpha, &beta, &dt_bias, &ssm_a, seq_len, &mut s_ref, &mut o_ref)
            .unwrap();
        deltanet_wy_prefill(&cfg, &qkv, &alpha, &beta, &dt_bias, &ssm_a, seq_len, &mut s_wy, &mut o_wy)
            .unwrap();

        assert!(o_wy.iter().all(|v| v.is_finite()) && s_wy.iter().all(|v| v.is_finite()));
        let max_o = o_ref.iter().zip(&o_wy).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_s = s_ref.iter().zip(&s_wy).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_o < 1e-4 && max_s < 1e-4, "extreme decay mismatch: o={max_o:.3e} s={max_s:.3e}");
    }
}
