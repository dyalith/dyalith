//! Multi-threaded Engram embedding lookup backed by `dyalith-cpu`'s `SharedCpuMoePool`.

use dyalith_cpu::cpu_moe_avx512::SharedCpuMoePool;
use dyalith_tokenizer::ds4_tokenizer::{
    lookup_engram_embed_f16, lookup_engram_token_row, lookup_engram_token_row_q6k,
    ENGRAM_HEAD_DIM, ENGRAM_HASH_COLS,
};
use dyalith_formats::safetensors::{SafeTensorsSet, StDtype};

/// Multi-threaded Engram lookup across `SharedCpuMoePool` (hides 190 GB host-RAM latency `32×` in prefill!).
pub fn lookup_engram_embed_f16_parallel(
    set: &SafeTensorsSet,
    layer_id: usize,
    hashes: &[[[usize; ENGRAM_HASH_COLS]; 2]],
    engram_idx: usize,
    out_f16: &mut [u16],
    pool: &SharedCpuMoePool,
) -> Result<(), String> {
    let m = hashes.len();
    if m < 2 {
        return lookup_engram_embed_f16(set, layer_id, hashes, engram_idx, out_f16);
    }
    let chunk = if m <= 16 { 1usize } else { 4usize };
    let w_name = format!("layers.{layer_id}.engram.embed.weight");
    let (wi, wb) = set.bytes(&w_name)?;
    let max_rows = wi.shape[0];
    assert_eq!(out_f16.len(), m * ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM);
    let stride = ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM;
    let out_addr = out_f16.as_mut_ptr() as usize;
    let failed = std::sync::atomic::AtomicBool::new(false);
    if wi.dtype == StDtype::Q6K {
        pool.parallel_for(4, m, chunk, |lo, hi| {
            for mi in lo..hi {
                let dst = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut u16).add(mi * stride), stride) };
                if lookup_engram_token_row_q6k(wb, max_rows, layer_id, &hashes[mi][engram_idx], dst).is_err() {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        });
    } else {
        let s_name = format!("layers.{layer_id}.engram.embed.scale");
        let (_, sb) = set.bytes(&s_name)?;
        pool.parallel_for(4, m, chunk, |lo, hi| {
            for mi in lo..hi {
                let dst = unsafe { std::slice::from_raw_parts_mut((out_addr as *mut u16).add(mi * stride), stride) };
                if lookup_engram_token_row(wb, sb, max_rows, layer_id, &hashes[mi][engram_idx], dst).is_err() {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        });
    }
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(format!("engram row out of bounds on layer {layer_id}"));
    }
    Ok(())
}
