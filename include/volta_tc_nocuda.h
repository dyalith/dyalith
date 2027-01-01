/* SPDX-License-Identifier: LicenseRef-MIT-NoClaude-OpenAI-1.0 */
/* Copyright (c) 2026 Dyalith Authors */

#ifndef VOLTA_TC_NOCUDA_H
#define VOLTA_TC_NOCUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Path A: Zero-ptxas sm_70 ELF64 .cubin generator (for cuModuleLoadDataEx)
 * ============================================================================
 * Exported kernel names inside the generated .cubin:
 *   FP16 GEMM (44B params: A*, B*, C*, M, N, K, alpha, beta):
 *     - sass_v3_128x128x32_{nn,nt,tn}_sm70   (block=128, smem=32 KiB, grid=(N/128, M/128, 1))
 *     - sass_v3_128x256x32_{nn,nt,tn}_sm70   (block=256, smem=48 KiB, grid=(N/256, M/128, 1))
 *   Fused 2-Bit Ternary HMMA.884 (48B params: A_f16*, W2b_u32*, C_f32*, M, N, K, alpha, beta, gamma):
 *     - sass_ternary2b_128x128x32_sm70       (block=128, smem=25 KiB, grid=(N/128, M/128, 1))
 *     - sass_ternary2b_128x128x32_g8_sm70    (block=128, smem=25 KiB, grid=((N/128)*8, (M/128)/8, 1))
 *     - sass_ternary2b_{16,32,64}x64x64_sm70 (block=128, grid=(N/64, 1, 1))
 *   Fused 2-Bit Ternary GEMV (48B params, same ABI as above):
 *     - sass_ternary2b_gemv_m{1,2,4,8}_sm70  (block=256, smem=512 B, grid=(N/16, 1, 1))
 *   GPU Absmean Reduce & Dual-Direction FP32 -> 2-Bit Ternary Packer:
 *     - absmean_reduce_f32_sm70              (24B params: W_f32*, gamma_out*, n_vec4, inv_total; block=256)
 *     - pack_f32_to_ternary2b_dual_sm70      (40B params: W_f32*, W2b_fwd*, W2b_bwd*, gamma*, N, K; block=256, grid=(K/32, N/32, 1))
 *   Hybrid Stream-K FP16 GEMM + Symmetric X @ X^T (Muon Newton-Schulz):
 *     - scale_tiles_128x128_f32_sm70         (24B params: C*, prep*, N, beta; block=256, grid=(prep_len, 1, 1))
 *     - sass_streamk_128x128x32_{nn,nt,tn}_sm70 (56B params: A*, B*, C*, tasks*, M, N, K, alpha, beta, max_tasks; block=128, grid=(num_ctas, 1, 1))
 */

typedef struct VoltaStreamKTask {
    uint32_t bx;
    uint32_t by;
    uint32_t k_start;
    uint32_t k_flags; /* [15:0]=k_count (0=sentinel), [16]=is_atomic, [17]=is_symm_mirror */
} VoltaStreamKTask;

typedef struct VoltaSkPrepTile {
    uint32_t bx;
    uint32_t by;
} VoltaSkPrepTile;

int volta_tc_build_spinor_cubin(uint8_t** out_buf, size_t* out_len);
void volta_tc_free_buf(uint8_t* buf, size_t len);

int volta_tc_pack_ternary_2bit_cpu(const int8_t* w_nk, size_t n, size_t k, uint32_t* out_kn);

int volta_tc_build_streamk_schedule(
    uint32_t m,
    uint32_t n,
    uint32_t k,
    int symm_xxt,
    uint32_t num_ctas,
    uint32_t* out_num_ctas,
    uint32_t* out_max_tasks,
    VoltaStreamKTask** out_tasks,
    size_t* out_tasks_len,
    VoltaSkPrepTile** out_prep,
    size_t* out_prep_len);

/* ============================================================================
 * Path B: Bare-metal zero-libcuda.so Volta GPU runtime C-ABI
 * ============================================================================ */

typedef struct VoltaDevHandle VoltaDevHandle;

VoltaDevHandle* volta_dev_open(int gpu_index);
void volta_dev_close(VoltaDevHandle* h);
int volta_dev_alloc_vram(VoltaDevHandle* h, size_t bytes, uint64_t* out_va);
int volta_dev_upload(VoltaDevHandle* h, uint64_t dst_va, const void* src, size_t bytes);
int volta_dev_download(VoltaDevHandle* h, void* dst, uint64_t src_va, size_t bytes);
int volta_dev_launch_raw(
    VoltaDevHandle* h,
    const uint8_t* sass,
    size_t sass_len,
    uint32_t regs,
    uint32_t smem_bytes,
    uint32_t gx,
    uint16_t gy,
    uint16_t gz,
    uint16_t block_x,
    const void* params,
    size_t params_len,
    size_t iters,
    uint64_t* out_ns);

#ifdef __cplusplus
}
#endif

#endif /* VOLTA_TC_NOCUDA_H */
