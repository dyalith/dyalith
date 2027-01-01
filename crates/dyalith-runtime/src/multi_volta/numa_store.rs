use std::ptr;

use dyalith_exact_moe::exact_moe::{
    repack_s_2bit_to_hmma16, repack_w_dense_to_hmma16, ExactMxfp4MatRef, RareBlock24,
};
use dyalith_spec::expert_layout::{
    Expert2BitLayout, EXP_IQ2_STRIDE, EXP_IQ2_TOTAL_BYTES, EXP_IQ2_W_BYTES,
    EXP_PACKED_STRIDE, EXP_S1_BYTES, EXP_S2_BYTES, EXP_TOTAL_BYTES, EXP_W1_BYTES,
    EXP_W2_BYTES,
};
use dyalith_formats::safetensors::SafeTensorsSet;

use super::allreduce::AllReduceHub;

// ============================================================================
// NUMA-Local 2 MiB Hugepage Cold-Expert RAM Store (`SYS_mbind=237` + `MADV_HUGEPAGE`)
// ============================================================================

/// Contiguous, 2 MiB-aligned, NUMA-pinned host RAM slab holding ALL local routed experts for one GPU rank.
/// Eliminates Linux Node-0 page-cache skew (`2.1×` cross-UPI DDR4 penalty) and turns every expert DMA pack
/// into ONE contiguous AVX-512 stream!
pub struct NumaExpertStore {
    raw_ptr: *mut u8,
    raw_len: usize,
    base_ptr: *mut u8,
    pub numa_node: usize,
    pub mbind_ok: bool,
    pub num_layers: usize,
    pub local_e: usize,
    pub e_start: usize,
    pub expert_bytes: usize,
    pub expert_stride: usize,
}

unsafe impl Send for NumaExpertStore {}
unsafe impl Sync for NumaExpertStore {}

impl NumaExpertStore {
    /// Allocate a 2 MiB-aligned anonymous slab bound strictly to `numa_node` (`SYS_mbind=237` + `MADV_HUGEPAGE=14`).
    pub fn allocate(
        numa_node: usize,
        num_layers: usize,
        local_e: usize,
        e_start: usize,
        expert_bytes: usize,
        expert_stride: usize,
    ) -> Result<Self, String> {
        let total_slots = num_layers * local_e;
        let data_len = total_slots
            .checked_mul(expert_stride)
            .ok_or_else(|| "NumaExpertStore size overflow".to_string())?;
        let align_2m = 2usize * 1024 * 1024;
        let aligned_len = ((data_len.max(align_2m) + align_2m - 1) / align_2m) * align_2m;
        let raw_len = aligned_len + align_2m;

        const PROT_RW: i32 = 1 | 2;
        const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
        const MAP_FAILED: *mut u8 = !0usize as *mut u8;
        #[cfg(target_os = "linux")]
        const MADV_HUGEPAGE: i32 = 14;
        #[cfg(target_os = "linux")]
        const SYS_MBIND: i64 = 237;
        #[cfg(target_os = "linux")]
        const MPOL_BIND: i32 = 2;
        #[cfg(target_os = "linux")]
        const MPOL_MF_STRICT: u32 = 1;

        extern "C" {
            fn mmap(addr: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
            fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
            #[cfg(target_os = "linux")]
            fn syscall(num: i64, ...) -> i64;
        }

        let raw_ptr = unsafe { mmap(ptr::null_mut(), raw_len, PROT_RW, MAP_PRIVATE_ANON, -1, 0) };
        if raw_ptr == MAP_FAILED || raw_ptr.is_null() {
            return Err(format!(
                "NumaExpertStore mmap({:.2} GiB, node={numa_node}) failed",
                (raw_len as f64) / 1073741824.0
            ));
        }
        let raw_addr = raw_ptr as usize;
        let aligned_addr = (raw_addr + align_2m - 1) & !(align_2m - 1);
        let base_ptr = aligned_addr as *mut u8;

        #[cfg(target_os = "linux")]
        let mbind_ok = unsafe {
            let _ = madvise(base_ptr, aligned_len, MADV_HUGEPAGE);
            let nodemask: u64 = 1u64 << (numa_node.min(62));
            let rc = syscall(
                SYS_MBIND,
                base_ptr,
                aligned_len,
                MPOL_BIND,
                &nodemask as *const u64,
                64usize,
                MPOL_MF_STRICT,
            );
            rc == 0
        };
        #[cfg(not(target_os = "linux"))]
        let mbind_ok = false;

        Ok(Self {
            raw_ptr,
            raw_len,
            base_ptr,
            numa_node,
            mbind_ok,
            num_layers,
            local_e,
            e_start,
            expert_bytes,
            expert_stride,
        })
    }

    /// Populate ALL `num_layers * local_e` MXFP4 experts for this rank in parallel on `numa_node`
    /// so every single 2 MiB THP page faults locally onto this GPU's socket DDR4!
    /// Evicts source expert shard page cache BEFORE and DURING loading so Node-0 page reclaim NEVER
    /// evicts the `189.2 GiB` Engram shards!
    pub fn load_mxfp4_from_safetensors(
        numa_node: usize,
        num_layers: usize,
        local_e: usize,
        e_start: usize,
        weights: &SafeTensorsSet,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        rank_slot: usize,
    ) -> Result<Self, String> {
        let store = Self::allocate(
            numa_node,
            num_layers,
            local_e,
            e_start,
            EXP_TOTAL_BYTES,
            EXP_PACKED_STRIDE,
        )?;
        let total = num_layers * local_e;
        // Pre-resolve zero-copy source pointers on main thread so parallel copy workers do zero HashMap lookups!
        let mut srcs: Vec<[usize; 6]> = Vec::with_capacity(total);
        for l in 0..num_layers {
            for le in 0..local_e {
                let eid = e_start + le;
                let pfx = format!("layers.{l}.ffn.experts.{eid}");
                let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
                let s1 = weights.bytes(&format!("{pfx}.w1.scale"))?.1;
                let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
                let s3 = weights.bytes(&format!("{pfx}.w3.scale"))?.1;
                let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
                let s2 = weights.bytes(&format!("{pfx}.w2.scale"))?.1;
                srcs.push([
                    w1.as_ptr() as usize,
                    s1.as_ptr() as usize,
                    w3.as_ptr() as usize,
                    s3.as_ptr() as usize,
                    w2.as_ptr() as usize,
                    s2.as_ptr() as usize,
                ]);
            }
        }
        let base_addr = store.base_ptr as usize;
        let stride = store.expert_stride;
        let srcs_addr = srcs.as_ptr() as usize;
        // Stream in 4-layer waves, releasing expert shard page cache after each wave (Rank 0) so transient
        // OS page cache never exceeds ~27 GiB and NEVER triggers Node-0 reclaim against Engram!
        for l0 in (0..num_layers).step_by(4) {
            let l1 = (l0 + 4).min(num_layers);
            let i0 = l0 * local_e;
            let i1 = l1 * local_e;
            pool.parallel_for_numa(rank_slot, Some(numa_node), i1 - i0, 4, |lo, hi| {
                for rel in lo..hi {
                    let idx = i0 + rel;
                    unsafe {
                        let s = *(srcs_addr as *const [usize; 6]).add(idx);
                        let dst = (base_addr as *mut u8).add(idx * stride);
                        let mut off = 0usize;
                        let copy_seg = |dst_p: *mut u8, src_p: usize, len: usize| {
                            let d = std::slice::from_raw_parts_mut(dst_p, len);
                            let src_sl = std::slice::from_raw_parts(src_p as *const u8, len);
                            dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(d, src_sl);
                        };
                        copy_seg(dst.add(off), s[0], EXP_W1_BYTES); off += EXP_W1_BYTES;
                        copy_seg(dst.add(off), s[1], EXP_S1_BYTES); off += EXP_S1_BYTES;
                        copy_seg(dst.add(off), s[2], EXP_W1_BYTES); off += EXP_W1_BYTES;
                        copy_seg(dst.add(off), s[3], EXP_S1_BYTES); off += EXP_S1_BYTES;
                        copy_seg(dst.add(off), s[4], EXP_W2_BYTES); off += EXP_W2_BYTES;
                        copy_seg(dst.add(off), s[5], EXP_S2_BYTES);
                    }
                }
            });
            if rank_slot == 0 {
                weights.evict_expert_page_cache();
            }
        }
        Ok(store)
    }

    /// Populate ALL `num_layers * local_e` `Maya-S` `IQ2_XXS` experts (`9.12 MiB` each, `32.7 GiB/GPU`)
    /// in parallel on `numa_node` (`SYS_mbind=237` + `MADV_HUGEPAGE=14`)!
    pub fn load_iq2_from_manifest(
        numa_node: usize,
        num_layers: usize,
        local_e: usize,
        e_start: usize,
        weights: &SafeTensorsSet,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        rank_slot: usize,
    ) -> Result<Self, String> {
        let store = Self::allocate(
            numa_node,
            num_layers,
            local_e,
            e_start,
            EXP_IQ2_TOTAL_BYTES,
            EXP_IQ2_STRIDE,
        )?;
        let total = num_layers * local_e;
        let mut srcs: Vec<[usize; 3]> = Vec::with_capacity(total);
        for l in 0..num_layers {
            for le in 0..local_e {
                let eid = e_start + le;
                let pfx = format!("layers.{l}.ffn.experts.{eid}");
                let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
                let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
                let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
                srcs.push([w1.as_ptr() as usize, w3.as_ptr() as usize, w2.as_ptr() as usize]);
            }
        }
        let base_addr = store.base_ptr as usize;
        let stride = store.expert_stride;
        let srcs_addr = srcs.as_ptr() as usize;
        for l0 in (0..num_layers).step_by(8) {
            let l1 = (l0 + 8).min(num_layers);
            let i0 = l0 * local_e;
            let i1 = l1 * local_e;
            pool.parallel_for_numa(rank_slot, Some(numa_node), i1 - i0, 4, |lo, hi| {
                for rel in lo..hi {
                    let idx = i0 + rel;
                    unsafe {
                        let s = *(srcs_addr as *const [usize; 3]).add(idx);
                        let dst = (base_addr as *mut u8).add(idx * stride);
                        for k in 0..3usize {
                            let d = std::slice::from_raw_parts_mut(dst.add(k * EXP_IQ2_W_BYTES), EXP_IQ2_W_BYTES);
                            let src_sl = std::slice::from_raw_parts(s[k] as *const u8, EXP_IQ2_W_BYTES);
                            dyalith_cpu::cpu_moe_avx512::fast_copy_bytes(d, src_sl);
                        }
                    }
                }
            });
            if rank_slot == 0 {
                weights.evict_expert_page_cache();
            }
        }
        Ok(store)
    }

    #[inline]
    fn slot_offset(&self, layer: usize, eid: u16) -> Option<usize> {
        let e = eid as usize;
        if layer < self.num_layers && e >= self.e_start && e < self.e_start + self.local_e {
            Some((layer * self.local_e + (e - self.e_start)) * self.expert_stride)
        } else {
            None
        }
    }

    /// Contiguous packed expert bytes (`EXP_TOTAL_BYTES` for MXFP4 or `EXP_IQ2_TOTAL_BYTES` for IQ2_XXS).
    #[inline]
    pub fn packed_bytes(&self, layer: usize, eid: u16) -> Option<&[u8]> {
        let off = self.slot_offset(layer, eid)?;
        unsafe { Some(std::slice::from_raw_parts(self.base_ptr.add(off), self.expert_bytes)) }
    }

    /// Zero-copy NUMA-local `(w1, s1, w3, s3, w2, s2)` slices for MXFP4 AVX-512 cold MoE.
    #[inline]
    pub fn mxfp4_slices(&self, layer: usize, eid: u16) -> Option<(&[u8], &[u8], &[u8], &[u8], &[u8], &[u8])> {
        let b = self.packed_bytes(layer, eid)?;
        debug_assert!(b.len() >= EXP_TOTAL_BYTES);
        let o0 = 0usize;
        let o1 = o0 + EXP_W1_BYTES;
        let o2 = o1 + EXP_S1_BYTES;
        let o3 = o2 + EXP_W1_BYTES;
        let o4 = o3 + EXP_S1_BYTES;
        let o5 = o4 + EXP_W2_BYTES;
        Some((
            &b[o0..o1],
            &b[o1..o2],
            &b[o2..o3],
            &b[o3..o4],
            &b[o4..o5],
            &b[o5..o5 + EXP_S2_BYTES],
        ))
    }

    /// Zero-copy NUMA-local `(w1, w3, w2)` slices for `IQ2_XXS` AVX-512 cold MoE.
    #[inline]
    pub fn iq2_slices(&self, layer: usize, eid: u16) -> Option<(&[u8], &[u8], &[u8])> {
        let b = self.packed_bytes(layer, eid)?;
        debug_assert!(b.len() >= EXP_IQ2_TOTAL_BYTES);
        Some((
            &b[0..EXP_IQ2_W_BYTES],
            &b[EXP_IQ2_W_BYTES..2 * EXP_IQ2_W_BYTES],
            &b[2 * EXP_IQ2_W_BYTES..3 * EXP_IQ2_W_BYTES],
        ))
    }

    pub fn total_bytes(&self) -> usize {
        self.num_layers * self.local_e * self.expert_stride
    }
}

impl Drop for NumaExpertStore {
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

// ============================================================================
// PR #24 Exact `2-bit {base, base+1, base+2}` Zeroed-Rare Layout, NUMA-Local
// Hugepage Store (`NumaExpertStore2Bit`), & VRAM Pool (`VramExpertPool2Bit`)
// ============================================================================

/// Fixed-stride byte layout for one `2-bit` zeroed-rare MXFP4 expert (or `TP=4` quarter-expert!).
/// Extension trait keeping `Expert2BitLayout::pack_slot_to_hmma16_staging` inside `dyalith-runtime`
/// (since it delegates to `dyalith_exact_moe::{repack_w_dense_to_hmma16, repack_s_2bit_to_hmma16}`).
pub trait Expert2BitLayoutPackExt {
    fn pack_slot_to_hmma16_staging(&self, stg: &mut [u8], src: &[u8]);
}

impl Expert2BitLayoutPackExt for Expert2BitLayout {
        /// PR #25: Repack one `2-bit` expert from row-major NUMA hugepages (`src`) into `W_hmma + S_hmma`
        /// pinned staging (`stg[..off_meta64]`, IDENTICAL byte size & Divisible-Expert chunk offsets!).
        fn pack_slot_to_hmma16_staging(&self, stg: &mut [u8], src: &[u8]) {
            let l = self;
            repack_w_dense_to_hmma16(
                &mut stg[l.off_w1..l.off_w1 + l.w1_bytes],
                &src[l.off_w1..l.off_w1 + l.w1_bytes],
                l.inter_loc,
                l.hidden,
            );
            repack_s_2bit_to_hmma16(
                &mut stg[l.off_s1..l.off_s1 + l.s1_bytes],
                &src[l.off_s1..l.off_s1 + l.s1_bytes],
                l.inter_loc,
                l.s1_row_stride,
            );
            repack_w_dense_to_hmma16(
                &mut stg[l.off_w3..l.off_w3 + l.w1_bytes],
                &src[l.off_w3..l.off_w3 + l.w1_bytes],
                l.inter_loc,
                l.hidden,
            );
            repack_s_2bit_to_hmma16(
                &mut stg[l.off_s3..l.off_s3 + l.s1_bytes],
                &src[l.off_s3..l.off_s3 + l.s1_bytes],
                l.inter_loc,
                l.s1_row_stride,
            );
            repack_w_dense_to_hmma16(
                &mut stg[l.off_w2..l.off_w2 + l.w2_bytes],
                &src[l.off_w2..l.off_w2 + l.w2_bytes],
                l.hidden,
                l.inter_loc,
            );
            repack_s_2bit_to_hmma16(
                &mut stg[l.off_s2..l.off_s2 + l.s2_bytes],
                &src[l.off_s2..l.off_s2 + l.s2_bytes],
                l.hidden,
                l.s2_row_stride,
            );
            stg[l.off_ro1..l.off_meta64].copy_from_slice(&src[l.off_ro1..l.off_meta64]);
        }
}

/// PR #35 (`OBS-23`): Expand a `NumaExpertStore2Bit` row-major matrix `(w_dense, s_2bit, rare_blocks)`
/// directly into bit-exact raw row-major MXFP4 `(w_dst, s_dst)` — ZERO `W_hmma` bit-shuffle and
/// ZERO GPU `push_reconstruct_2bit_expert` unpack (`0` byte difference vs original raw MXFP4!).
pub fn expand_2bit_mat_to_raw_mxfp4(
    w_dst: &mut [u8],
    s_dst: &mut [u8],
    mat: &ExactMxfp4MatRef<'_>,
) {
    expand_2bit_mat_rows_to_raw_mxfp4(w_dst, s_dst, mat, 0, mat.n_rows);
}

/// Row-range worker for parallel NUMA-local row-major raw-MXFP4 expansion (`lo_row..hi_row`).
#[inline]
pub fn expand_2bit_mat_rows_to_raw_mxfp4(
    w_dst: &mut [u8],
    s_dst: &mut [u8],
    mat: &ExactMxfp4MatRef<'_>,
    lo_row: usize,
    hi_row: usize,
) {
    let nb = mat.k / 32;
    let w_row_b = mat.k / 2;
    let s_stride = mat.s_row_stride;
    let base = mat.base_e8m0;
    let w_src_lo = lo_row * mat.w_row_stride + mat.w_col_byte_off;
    let w_dst_lo = lo_row * w_row_b;
    let n_rows = hi_row.saturating_sub(lo_row);
    if n_rows == 0 {
        return;
    }
    if mat.w_row_stride == w_row_b && mat.w_col_byte_off == 0 {
        // Temporal copy (NOT non-temporal streaming!) so `stg_id` stays HOT in Xeon L3 DDIO
        // for immediate `COPY2` PCIe H2D DMA and avoids per-block `_mm_sfence()` overhead!
        w_dst[w_dst_lo..w_dst_lo + n_rows * w_row_b]
            .copy_from_slice(&mat.w_dense[w_src_lo..w_src_lo + n_rows * w_row_b]);
    } else {
        for r in lo_row..hi_row {
            let so = r * mat.w_row_stride + mat.w_col_byte_off;
            let doff = r * w_row_b;
            w_dst[doff..doff + w_row_b].copy_from_slice(&mat.w_dense[so..so + w_row_b]);
        }
    }
    let lut = [base, base.wrapping_add(1), base.wrapping_add(2), base];
    let nb4 = nb / 4;
    for r in lo_row..hi_row {
        let s_row = &mat.s_2bit[r * s_stride + mat.s_col_byte_off..];
        let d_row = &mut s_dst[r * nb..(r + 1) * nb];
        for q in 0..nb4 {
            let byte = s_row[q];
            let o = q * 4;
            d_row[o] = lut[(byte & 3) as usize];
            d_row[o + 1] = lut[((byte >> 2) & 3) as usize];
            d_row[o + 2] = lut[((byte >> 4) & 3) as usize];
            d_row[o + 3] = lut[((byte >> 6) & 3) as usize];
        }
        for b in (nb4 * 4)..nb {
            let delta = (s_row[b >> 2] >> ((b & 3) * 2)) & 3;
            d_row[b] = lut[delta as usize];
        }
        let rb_lo = mat.row_rare_off[r] as usize;
        let rb_hi = mat.row_rare_off[r + 1] as usize;
        for rb in &mat.rare_blocks[rb_lo..rb_hi] {
            let kblk = rb.kblk.saturating_sub(mat.k_blk_off) as usize;
            if kblk < nb {
                let wo = r * w_row_b + kblk * 16;
                w_dst[wo..wo + 16].copy_from_slice(&rb.w16);
                d_row[kblk] = rb.e8m0;
            }
        }
    }
}

/// Pack a row-sliced `(w, s)` matrix `[n_rows, k]` (`w_row_src_stride = k/2`, `s_row_src_stride = k/32`, optional column offset
/// for `W2` TP slicing!) directly into contiguous `dst_w / dst_s / dst_ro` slices, returning `(base_e8m0, rare_blocks)`.
#[allow(clippy::too_many_arguments)]
fn pack_2bit_mat_into_slices(
    n_rows: usize,
    k: usize,
    w_src: &[u8],
    w_src_row_stride: usize,
    w_src_col_off: usize,
    s_src: &[u8],
    s_src_row_stride: usize,
    s_src_col_off: usize,
    s_dst_row_stride: usize,
    dst_w: &mut [u8],
    dst_s: &mut [u8],
    dst_ro: &mut [u8],
) -> (u8, Vec<RareBlock24>) {
    let nb = k / 32;
    let w_row_b = k / 2;
    let mut hist = [0u32; 256];
    for r in 0..n_rows {
        let sr = &s_src[r * s_src_row_stride + s_src_col_off..r * s_src_row_stride + s_src_col_off + nb];
        for &sb in sr {
            hist[sb as usize] += 1;
        }
    }
    let mut best_base = 120u8;
    let mut best_cov = 0u32;
    for b in 100usize..=145usize {
        let cov = hist[b] + hist[b + 1] + hist[b + 2];
        if cov > best_cov {
            best_cov = cov;
            best_base = b as u8;
        }
    }
    dst_s.fill(0);
    let mut rare_blocks = Vec::new();
    dst_ro[0..4].copy_from_slice(&0u32.to_le_bytes());

    for r in 0..n_rows {
        let ws = &w_src[r * w_src_row_stride + w_src_col_off..r * w_src_row_stride + w_src_col_off + w_row_b];
        let ss = &s_src[r * s_src_row_stride + s_src_col_off..r * s_src_row_stride + s_src_col_off + nb];
        let wd = &mut dst_w[r * w_row_b..(r + 1) * w_row_b];
        wd.copy_from_slice(ws);
        let sd = &mut dst_s[r * s_dst_row_stride..(r + 1) * s_dst_row_stride];
        for b in 0..nb {
            let sv = ss[b];
            let d = sv.wrapping_sub(best_base);
            if d <= 2 {
                sd[b >> 2] |= d << ((b & 3) * 2);
            } else {
                let mut w16 = [0u8; 16];
                w16.copy_from_slice(&wd[b * 16..(b + 1) * 16]);
                wd[b * 16..(b + 1) * 16].fill(0);
                rare_blocks.push(RareBlock24 {
                    row: r as u16,
                    kblk: b as u16,
                    e8m0: sv,
                    _pad: [0; 3],
                    w16,
                });
            }
        }
        let off_u32 = rare_blocks.len() as u32;
        dst_ro[(r + 1) * 4..(r + 2) * 4].copy_from_slice(&off_u32.to_le_bytes());
    }
    (best_base, rare_blocks)
}

/// NUMA-local `2 MiB` hugepage cold-expert store holding ALL local routed experts for one rank in PR #24's
/// **Exact `2-bit {base, base+1, base+2}` Zeroed-Rare** container (`259.7 GiB` total across 4 ranks in `TP=4`!).
///
/// - `130 GiB` Node 0 (GPUs 0,1) + `130 GiB` Node 1 (GPUs 2,3) -> ZERO cross-UPI reads for CPU cold MoE AND PCIe DMA!
/// - Zero-copy `expert_view(layer, eid)` and zero-copy Divisible tail `expert_div_tail_view(layer, eid, div_k)`!
/// - All `RareBlock24` records (`~8.6 MiB/rank` across all 40×384 experts!) live in one contiguous `all_rare_blocks` vec!
pub struct NumaExpertStore2Bit {
    raw_ptr: *mut u8,
    raw_len: usize,
    base_ptr: *mut u8,
    pub numa_node: usize,
    pub mbind_ok: bool,
    pub num_layers: usize,
    pub local_e: usize,
    pub e_start: usize,
    pub layout: Expert2BitLayout,
    pub all_rare_blocks: Vec<RareBlock24>,
    /// Per-slot `[rb1_off, rb1_len, rb3_off, rb3_len, rb2_off, rb2_len]` indices into `all_rare_blocks`.
    pub rare_spans: Vec<[u32; 6]>,
}

unsafe impl Send for NumaExpertStore2Bit {}
unsafe impl Sync for NumaExpertStore2Bit {}

impl NumaExpertStore2Bit {
    pub fn allocate(
        numa_node: usize,
        num_layers: usize,
        local_e: usize,
        e_start: usize,
        layout: Expert2BitLayout,
    ) -> Result<Self, String> {
        let total_slots = num_layers * local_e;
        let data_len = total_slots
            .checked_mul(layout.slot_stride)
            .ok_or_else(|| "NumaExpertStore2Bit size overflow".to_string())?;
        let align_2m = 2usize * 1024 * 1024;
        let aligned_len = ((data_len.max(align_2m) + align_2m - 1) / align_2m) * align_2m;
        let raw_len = aligned_len + align_2m;

        const PROT_RW: i32 = 1 | 2;
        const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
        const MAP_FAILED: *mut u8 = !0usize as *mut u8;
        #[cfg(target_os = "linux")]
        const MADV_HUGEPAGE: i32 = 14;
        #[cfg(target_os = "linux")]
        const SYS_MBIND: i64 = 237;
        #[cfg(target_os = "linux")]
        const MPOL_BIND: i32 = 2;
        #[cfg(target_os = "linux")]
        const MPOL_MF_STRICT: u32 = 1;

        extern "C" {
            fn mmap(addr: *mut u8, length: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
            fn madvise(addr: *mut u8, length: usize, advice: i32) -> i32;
            #[cfg(target_os = "linux")]
            fn syscall(num: i64, ...) -> i64;
        }

        let raw_ptr = unsafe { mmap(ptr::null_mut(), raw_len, PROT_RW, MAP_PRIVATE_ANON, -1, 0) };
        if raw_ptr == MAP_FAILED || raw_ptr.is_null() {
            return Err(format!(
                "NumaExpertStore2Bit mmap({:.2} GiB, node={numa_node}) failed",
                (raw_len as f64) / 1073741824.0
            ));
        }
        let aligned_addr = ((raw_ptr as usize) + align_2m - 1) & !(align_2m - 1);
        let base_ptr = aligned_addr as *mut u8;

        #[cfg(target_os = "linux")]
        let mbind_ok = unsafe {
            let _ = madvise(base_ptr, aligned_len, MADV_HUGEPAGE);
            let nodemask: u64 = 1u64 << (numa_node.min(62));
            let rc = syscall(
                SYS_MBIND,
                base_ptr,
                aligned_len,
                MPOL_BIND,
                &nodemask as *const u64,
                64usize,
                MPOL_MF_STRICT,
            );
            rc == 0
        };
        #[cfg(not(target_os = "linux"))]
        let mbind_ok = false;

        Ok(Self {
            raw_ptr,
            raw_len,
            base_ptr,
            numa_node,
            mbind_ok,
            num_layers,
            local_e,
            e_start,
            layout,
            all_rare_blocks: Vec::new(),
            rare_spans: vec![[0u32; 6]; total_slots],
        })
    }

    /// Pack ALL `num_layers * local_e` MXFP4 experts (full `2304` in EP or `576` quarter-slice in TP=4!) from
    /// `SafeTensorsSet` directly into NUMA-local 2 MiB hugepages in 4-layer waves, evicting source expert page cache
    /// after EVERY wave so `189.1 GiB` Engram stays 100% resident!
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_safetensors(
        numa_node: usize,
        num_layers: usize,
        local_e: usize,
        e_start: usize,
        layout: Expert2BitLayout,
        weights: &SafeTensorsSet,
        pool: &dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool,
        rank_slot: usize,
        hub: &AllReduceHub,
    ) -> Result<Self, String> {
        let mut store = Self::allocate(numa_node, num_layers, local_e, e_start, layout)?;
        let total = num_layers * local_e;
        let mut srcs: Vec<[usize; 6]> = Vec::with_capacity(total);
        for l in 0..num_layers {
            for le in 0..local_e {
                let eid = e_start + le;
                let pfx = format!("layers.{l}.ffn.experts.{eid}");
                let w1 = weights.bytes(&format!("{pfx}.w1.weight"))?.1;
                let s1 = weights.bytes(&format!("{pfx}.w1.scale"))?.1;
                let w3 = weights.bytes(&format!("{pfx}.w3.weight"))?.1;
                let s3 = weights.bytes(&format!("{pfx}.w3.scale"))?.1;
                let w2 = weights.bytes(&format!("{pfx}.w2.weight"))?.1;
                let s2 = weights.bytes(&format!("{pfx}.w2.scale"))?.1;
                srcs.push([
                    w1.as_ptr() as usize,
                    s1.as_ptr() as usize,
                    w3.as_ptr() as usize,
                    s3.as_ptr() as usize,
                    w2.as_ptr() as usize,
                    s2.as_ptr() as usize,
                ]);
            }
        }

        let mut per_slot_rare: Vec<(Vec<RareBlock24>, Vec<RareBlock24>, Vec<RareBlock24>)> =
            (0..total).map(|_| (Vec::new(), Vec::new(), Vec::new())).collect();
        let base_addr = store.base_ptr as usize;
        let srcs_addr = srcs.as_ptr() as usize;
        let rare_addr = per_slot_rare.as_mut_ptr() as usize;
        let full_w2_row_b = 2304 / 2;
        let full_s2_row_b = 2304 / 32;
        let full_w1_row_b = layout.hidden / 2;
        let full_s1_row_b = layout.hidden / 32;

        for l0 in (0..num_layers).step_by(4) {
            let l1 = (l0 + 4).min(num_layers);
            let i0 = l0 * local_e;
            let i1 = l1 * local_e;
            pool.parallel_for_numa(rank_slot, Some(numa_node), i1 - i0, 4, |lo, hi| {
                for rel in lo..hi {
                    let idx = i0 + rel;
                    unsafe {
                        let s = *(srcs_addr as *const [usize; 6]).add(idx);
                        let slot_sl = std::slice::from_raw_parts_mut(
                            (base_addr as *mut u8).add(idx * layout.slot_stride),
                            layout.slot_total_bytes,
                        );
                        let w1_all = std::slice::from_raw_parts(s[0] as *const u8, EXP_W1_BYTES);
                        let s1_all = std::slice::from_raw_parts(s[1] as *const u8, EXP_S1_BYTES);
                        let w3_all = std::slice::from_raw_parts(s[2] as *const u8, EXP_W1_BYTES);
                        let s3_all = std::slice::from_raw_parts(s[3] as *const u8, EXP_S1_BYTES);
                        let w2_all = std::slice::from_raw_parts(s[4] as *const u8, EXP_W2_BYTES);
                        let s2_all = std::slice::from_raw_parts(s[5] as *const u8, EXP_S2_BYTES);

                        let (b1, rb1) = {
                            let (before_ro, after_ro) = slot_sl.split_at_mut(layout.off_ro1);
                            let (w1_d, rest) = before_ro.split_at_mut(layout.off_s1);
                            let s1_d = &mut rest[..layout.s1_bytes];
                            let ro1_d = &mut after_ro[..layout.ro1_bytes];
                            pack_2bit_mat_into_slices(
                                layout.inter_loc,
                                layout.hidden,
                                &w1_all[layout.col_start * full_w1_row_b..],
                                full_w1_row_b,
                                0,
                                &s1_all[layout.col_start * full_s1_row_b..],
                                full_s1_row_b,
                                0,
                                layout.s1_row_stride,
                                w1_d,
                                s1_d,
                                ro1_d,
                            )
                        };
                        let (b3, rb3) = {
                            let (before_ro, after_ro) = slot_sl.split_at_mut(layout.off_ro3);
                            let w3_s3 = &mut before_ro[layout.off_w3..layout.off_w2];
                            let (w3_d, s3_d) = w3_s3.split_at_mut(layout.w1_bytes);
                            let ro3_d = &mut after_ro[..layout.ro1_bytes];
                            pack_2bit_mat_into_slices(
                                layout.inter_loc,
                                layout.hidden,
                                &w3_all[layout.col_start * full_w1_row_b..],
                                full_w1_row_b,
                                0,
                                &s3_all[layout.col_start * full_s1_row_b..],
                                full_s1_row_b,
                                0,
                                layout.s1_row_stride,
                                w3_d,
                                s3_d,
                                ro3_d,
                            )
                        };
                        let (b2, rb2) = {
                            let (before_ro, after_ro) = slot_sl.split_at_mut(layout.off_ro2);
                            let w2_s2 = &mut before_ro[layout.off_w2..layout.off_w2 + layout.w2_bytes + layout.s2_bytes];
                            let (w2_d, s2_d) = w2_s2.split_at_mut(layout.w2_bytes);
                            let ro2_d = &mut after_ro[..layout.ro2_bytes];
                            pack_2bit_mat_into_slices(
                                layout.hidden,
                                layout.inter_loc,
                                w2_all,
                                full_w2_row_b,
                                layout.col_start / 2,
                                s2_all,
                                full_s2_row_b,
                                layout.col_start / 32,
                                layout.s2_row_stride,
                                w2_d,
                                s2_d,
                                ro2_d,
                            )
                        };
                        let base_packed: u32 = (b1 as u32) | ((b3 as u32) << 8) | ((b2 as u32) << 16);
                        slot_sl[layout.off_meta64..layout.off_meta64 + 64].fill(0);
                        slot_sl[layout.off_meta64 + 48..layout.off_meta64 + 52]
                            .copy_from_slice(&base_packed.to_le_bytes());
                        *(rare_addr as *mut (Vec<RareBlock24>, Vec<RareBlock24>, Vec<RareBlock24>)).add(idx) =
                            (rb1, rb3, rb2);
                    }
                }
            });
            hub.barrier();
            if rank_slot == 0 {
                weights.evict_expert_page_cache();
            }
            hub.barrier();
        }

        let total_rare: usize = per_slot_rare.iter().map(|(a, b, c)| a.len() + b.len() + c.len()).sum();
        store.all_rare_blocks = Vec::with_capacity(total_rare.max(1));
        for (idx, (rb1, rb3, rb2)) in per_slot_rare.into_iter().enumerate() {
            let o1 = store.all_rare_blocks.len() as u32;
            let l1 = rb1.len() as u32;
            store.all_rare_blocks.extend(rb1);
            let o3 = store.all_rare_blocks.len() as u32;
            let l3 = rb3.len() as u32;
            store.all_rare_blocks.extend(rb3);
            let o2 = store.all_rare_blocks.len() as u32;
            let l2 = rb2.len() as u32;
            store.all_rare_blocks.extend(rb2);
            store.rare_spans[idx] = [o1, l1, o3, l3, o2, l2];
        }
        Ok(store)
    }

    /// Build a small synthetic `NumaExpertStore2Bit` directly from raw slices (for unit tests without disk I/O!).
    pub fn from_raw_experts_for_test(
        numa_node: usize,
        num_layers: usize,
        local_e: usize,
        e_start: usize,
        layout: Expert2BitLayout,
        full_inter: usize,
        raw_fn: impl Fn(usize, usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>),
    ) -> Result<Self, String> {
        let mut store = Self::allocate(numa_node, num_layers, local_e, e_start, layout)?;
        let full_w2_row_b = full_inter / 2;
        let full_s2_row_b = full_inter / 32;
        let full_w1_row_b = layout.hidden / 2;
        let full_s1_row_b = layout.hidden / 32;
        for l in 0..num_layers {
            for le in 0..local_e {
                let idx = l * local_e + le;
                let (w1, s1, w3, s3, w2, s2) = raw_fn(l, e_start + le);
                let slot_sl = unsafe {
                    std::slice::from_raw_parts_mut(
                        store.base_ptr.add(idx * layout.slot_stride),
                        layout.slot_total_bytes,
                    )
                };
                let (b1, rb1) = {
                    let (before_ro, after_ro) = slot_sl.split_at_mut(layout.off_ro1);
                    let (w1_d, rest) = before_ro.split_at_mut(layout.off_s1);
                    let s1_d = &mut rest[..layout.s1_bytes];
                    let ro1_d = &mut after_ro[..layout.ro1_bytes];
                    pack_2bit_mat_into_slices(
                        layout.inter_loc, layout.hidden,
                        &w1[layout.col_start * full_w1_row_b..], full_w1_row_b, 0,
                        &s1[layout.col_start * full_s1_row_b..], full_s1_row_b, 0,
                        layout.s1_row_stride, w1_d, s1_d, ro1_d,
                    )
                };
                let (b3, rb3) = {
                    let (before_ro, after_ro) = slot_sl.split_at_mut(layout.off_ro3);
                    let w3_s3 = &mut before_ro[layout.off_w3..layout.off_w2];
                    let (w3_d, s3_d) = w3_s3.split_at_mut(layout.w1_bytes);
                    let ro3_d = &mut after_ro[..layout.ro1_bytes];
                    pack_2bit_mat_into_slices(
                        layout.inter_loc, layout.hidden,
                        &w3[layout.col_start * full_w1_row_b..], full_w1_row_b, 0,
                        &s3[layout.col_start * full_s1_row_b..], full_s1_row_b, 0,
                        layout.s1_row_stride, w3_d, s3_d, ro3_d,
                    )
                };
                let (b2, rb2) = {
                    let (before_ro, after_ro) = slot_sl.split_at_mut(layout.off_ro2);
                    let w2_s2 = &mut before_ro[layout.off_w2..layout.off_w2 + layout.w2_bytes + layout.s2_bytes];
                    let (w2_d, s2_d) = w2_s2.split_at_mut(layout.w2_bytes);
                    let ro2_d = &mut after_ro[..layout.ro2_bytes];
                    pack_2bit_mat_into_slices(
                        layout.hidden, layout.inter_loc,
                        &w2, full_w2_row_b, layout.col_start / 2,
                        &s2, full_s2_row_b, layout.col_start / 32,
                        layout.s2_row_stride, w2_d, s2_d, ro2_d,
                    )
                };
                let base_packed: u32 = (b1 as u32) | ((b3 as u32) << 8) | ((b2 as u32) << 16);
                slot_sl[layout.off_meta64..layout.off_meta64 + 64].fill(0);
                slot_sl[layout.off_meta64 + 48..layout.off_meta64 + 52].copy_from_slice(&base_packed.to_le_bytes());
                let o1 = store.all_rare_blocks.len() as u32;
                let l1 = rb1.len() as u32;
                store.all_rare_blocks.extend(rb1);
                let o3 = store.all_rare_blocks.len() as u32;
                let l3 = rb3.len() as u32;
                store.all_rare_blocks.extend(rb3);
                let o2 = store.all_rare_blocks.len() as u32;
                let l2 = rb2.len() as u32;
                store.all_rare_blocks.extend(rb2);
                store.rare_spans[idx] = [o1, l1, o3, l3, o2, l2];
            }
        }
        Ok(store)
    }

    #[inline]
    pub fn slot_index(&self, layer: usize, eid: u16) -> Option<usize> {
        let e = eid as usize;
        if layer < self.num_layers && e >= self.e_start && e < self.e_start + self.local_e {
            Some(layer * self.local_e + (e - self.e_start))
        } else {
            None
        }
    }

    #[inline]
    pub fn slot_bytes(&self, layer: usize, eid: u16) -> Option<&[u8]> {
        let idx = self.slot_index(layer, eid)?;
        unsafe {
            Some(std::slice::from_raw_parts(
                self.base_ptr.add(idx * self.layout.slot_stride),
                self.layout.slot_total_bytes,
            ))
        }
    }

    #[inline]
    pub fn base_packed(&self, layer: usize, eid: u16) -> Option<u32> {
        let b = self.slot_bytes(layer, eid)?;
        let o = self.layout.off_meta64 + 48;
        Some(u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]))
    }

    #[inline]
    pub fn rare_span(&self, layer: usize, eid: u16) -> Option<[u32; 6]> {
        let idx = self.slot_index(layer, eid)?;
        Some(self.rare_spans[idx])
    }

    /// Zero-copy borrowed `(w1, w3, w2)` views directly into NUMA-local hugepage RAM for AVX-512 cold MoE!
    #[inline]
    pub fn expert_view(&self, layer: usize, eid: u16) -> Option<(ExactMxfp4MatRef<'_>, ExactMxfp4MatRef<'_>, ExactMxfp4MatRef<'_>)> {
        self.expert_div_tail_view(layer, eid, 0)
    }

    /// Zero-copy borrowed `(w1, w3, w2)` views for **Divisible Expert** column tail `[div_k .. inter_loc]` (`div_k % 128 == 0`)!
    /// When `div_k == 0`, returns the full `[0..inter_loc]` expert; when `div_k > 0`, returns exact remainder `[div_k..inter_loc]`
    /// with ZERO copies and ZERO allocations!
    #[inline]
    pub fn expert_div_tail_view(
        &self,
        layer: usize,
        eid: u16,
        div_k: usize,
    ) -> Option<(ExactMxfp4MatRef<'_>, ExactMxfp4MatRef<'_>, ExactMxfp4MatRef<'_>)> {
        let idx = self.slot_index(layer, eid)?;
        let l = self.layout;
        debug_assert!(div_k < l.inter_loc && div_k % 128 == 0);
        let b = unsafe {
            std::slice::from_raw_parts(self.base_ptr.add(idx * l.slot_stride), l.slot_total_bytes)
        };
        let bp = u32::from_le_bytes([
            b[l.off_meta64 + 48],
            b[l.off_meta64 + 49],
            b[l.off_meta64 + 50],
            b[l.off_meta64 + 51],
        ]);
        let b1 = (bp & 0xFF) as u8;
        let b3 = ((bp >> 8) & 0xFF) as u8;
        let b2 = ((bp >> 16) & 0xFF) as u8;
        let sp = self.rare_spans[idx];
        let rb1 = &self.all_rare_blocks[sp[0] as usize..(sp[0] + sp[1]) as usize];
        let rb3 = &self.all_rare_blocks[sp[2] as usize..(sp[2] + sp[3]) as usize];
        let rb2 = &self.all_rare_blocks[sp[4] as usize..(sp[4] + sp[5]) as usize];
        let ro1_all: &[u32] = unsafe {
            std::slice::from_raw_parts(b.as_ptr().add(l.off_ro1) as *const u32, l.inter_loc + 1)
        };
        let ro3_all: &[u32] = unsafe {
            std::slice::from_raw_parts(b.as_ptr().add(l.off_ro3) as *const u32, l.inter_loc + 1)
        };
        let ro2_all: &[u32] = unsafe {
            std::slice::from_raw_parts(b.as_ptr().add(l.off_ro2) as *const u32, l.hidden + 1)
        };
        let w1_row_b = l.hidden / 2;
        let rem_inter = l.inter_loc - div_k;
        let v1 = ExactMxfp4MatRef {
            n_rows: rem_inter,
            k: l.hidden,
            base_e8m0: b1,
            w_row_stride: w1_row_b,
            w_col_byte_off: 0,
            s_row_stride: l.s1_row_stride,
            s_col_byte_off: 0,
            k_blk_off: 0,
            w_dense: &b[l.off_w1 + div_k * w1_row_b..l.off_w1 + l.w1_bytes],
            s_2bit: &b[l.off_s1 + div_k * l.s1_row_stride..l.off_s1 + l.s1_bytes],
            row_rare_off: &ro1_all[div_k..=l.inter_loc],
            rare_blocks: rb1,
        };
        let v3 = ExactMxfp4MatRef {
            n_rows: rem_inter,
            k: l.hidden,
            base_e8m0: b3,
            w_row_stride: w1_row_b,
            w_col_byte_off: 0,
            s_row_stride: l.s1_row_stride,
            s_col_byte_off: 0,
            k_blk_off: 0,
            w_dense: &b[l.off_w3 + div_k * w1_row_b..l.off_w3 + l.w1_bytes],
            s_2bit: &b[l.off_s3 + div_k * l.s1_row_stride..l.off_s3 + l.s1_bytes],
            row_rare_off: &ro3_all[div_k..=l.inter_loc],
            rare_blocks: rb3,
        };
        let v2 = ExactMxfp4MatRef {
            n_rows: l.hidden,
            k: rem_inter,
            base_e8m0: b2,
            w_row_stride: l.inter_loc / 2,
            w_col_byte_off: div_k / 2,
            s_row_stride: l.s2_row_stride,
            s_col_byte_off: div_k / 128,
            k_blk_off: (div_k / 32) as u16,
            w_dense: &b[l.off_w2..l.off_w2 + l.w2_bytes],
            s_2bit: &b[l.off_s2..l.off_s2 + l.s2_bytes],
            row_rare_off: ro2_all,
            rare_blocks: rb2,
        };
        Some((v1, v3, v2))
    }

    pub fn total_bytes(&self) -> usize {
        self.num_layers * self.local_e * self.layout.slot_stride
            + self.all_rare_blocks.len() * std::mem::size_of::<RareBlock24>()
    }
}

impl Drop for NumaExpertStore2Bit {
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
