#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

void VkTrCtx::dispatch_op(VkPipeline pipe, const uint32_t p[16], const VkTBuf* const bufs[8],
                 uint32_t gx, uint32_t gy, uint32_t gz, bool emit_bar,
                 const VkTBuf* b8) {
    const VkTBuf* bufs9[9];
    for (uint32_t i = 0; i < 8u; i++) bufs9[i] = bufs[i];
    bufs9[8] = b8 ? b8 : &dummy;
    VkDescriptorSet ds = get_ds(false, bufs9, 9u);
    if (!ds) return;
    int bkt = 8; /* misc_ops */
    if (pipe == p_zero || pipe == p_ste_f16) bkt = 0;
    else if (cur_wmma_bkt == 9 && (pipe == p_axpby || pipe == p_cast_f16)) bkt = 9;
    else if (pipe == p_cast_f16) bkt = 1;
    else if (pipe == p_splitk_accum) bkt = 3;
    else if (pipe == p_attn_f || pipe == p_fa_wmma_f[0] || pipe == p_fa_wmma_f[1] || pipe == p_fa_wmma_f[2]) bkt = 5;
    else if (pipe == p_attn_pre_d || pipe == p_attn_dq || pipe == p_attn_dkv ||
             pipe == p_fa_wmma_dq[0] || pipe == p_fa_wmma_dq[1] || pipe == p_fa_wmma_dq[2] ||
             pipe == p_fa_wmma_dkv[0] || pipe == p_fa_wmma_dkv[1] || pipe == p_fa_wmma_dkv[2]) bkt = 6;
    else if (pipe == p_rms_f || pipe == p_add_rms_f || pipe == p_rms_dx || pipe == p_rms_dw ||
             pipe == p_ar_fwd || pipe == p_ar_bwd_dx || pipe == p_ar_bwd_dw) bkt = 7;
    else if (pipe == p_gnorm || pipe == p_reduce_sum || pipe == p_adamw || pipe == p_muon_prep || pipe == p_muon_scale ||
             pipe == p_normuon_apply || pipe == p_muon_aol_rows || pipe == p_muon_aol_apply || pipe == p_muon_aol_x ||
             pipe == p_moe_gate_center) bkt = 9;
    uint32_t pt = prof_t0();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_op, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, pl_op, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, p);
    vkCmdDispatch(cb, gx, gy, gz);
    if (emit_bar) bar();
    prof_t1(pt, bkt);
}

void VkTrCtx::dispatch_wmma(uint32_t mode, const VkTBuf* A, const VkTBuf* B, VkTBuf* C,
                   uint32_t M, uint32_t N, uint32_t K, uint32_t accum,
                   bool emit_bar, bool force_64, uint32_t batch_z,
                   const VkTBuf* cnt_buf, uint32_t dyn_mode) {
    const VkTBuf* bufs[4] = { A, B, C, cnt_buf ? cnt_buf : &dummy };
    VkDescriptorSet ds = get_ds(true, bufs, 4u);
    if (!ds) return;
    uint32_t tiles128 = ((M + 127u) / 128u) * ((N + 127u) / 128u) * batch_z;
    bool use_64 = force_64 || (tiles128 < 24u);
    uint32_t pt = prof_t0();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_64 ? p_wmma64[mode] : p_wmma[mode]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_wmma, 0, 1, &ds, 0, nullptr);
    VkWmmaPushTr pc = { M, N, K, accum, cnt_buf ? dyn_mode : 0u };
    vkCmdPushConstants(cb, pl_wmma, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    if (use_64) vkCmdDispatch(cb, (N + 63u) / 64u, (M + 63u) / 64u, batch_z);
    else        vkCmdDispatch(cb, (N + 127u) / 128u, (M + 127u) / 128u, batch_z);
    if (emit_bar) bar();
    prof_t1(pt, cur_wmma_bkt);
}

void VkTrCtx::dispatch_wmma_tn_sk(const VkTBuf* A, const VkTBuf* B, VkTBuf* partial_C,
                         uint32_t M, uint32_t N, uint32_t K, uint32_t sk,
                         bool emit_bar, bool force_64) {
    const VkTBuf* bufs[4] = { A, B, partial_C, &dummy };
    VkDescriptorSet ds = get_ds(true, bufs, 4u);
    if (!ds) return;
    uint32_t t128 = ((M + 127u) / 128u) * ((N + 127u) / 128u) * sk;
    bool use_64 = force_64 || (t128 < 96u);
    uint32_t pt = prof_t0();
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_64 ? p_wmma64_tn_sk : p_wmma_tn_sk);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_wmma, 0, 1, &ds, 0, nullptr);
    VkWmmaPushTr pc = { M, N, K, 0u, 0u };
    vkCmdPushConstants(cb, pl_wmma, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    if (use_64) vkCmdDispatch(cb, (N + 63u) / 64u, (M + 63u) / 64u, sk);
    else        vkCmdDispatch(cb, (N + 127u) / 128u, (M + 127u) / 128u, sk);
    if (emit_bar) bar();
    prof_t1(pt, 3);
}

void VkTrCtx::splitk_accum(const VkTBuf* partial_C, VkTBuf* dst_C, uint32_t MN, uint32_t sk, uint32_t accum, bool emit_bar) {
    uint32_t p[16] = { MN, sk, accum };
    const VkTBuf* b[8] = { partial_C, dst_C };
    dispatch_op(p_splitk_accum, p, b, (MN + 1023u) / 1024u, 1u, 1u, emit_bar);
}

void VkTrCtx::ar_fwd(const VkTBuf* pool, const VkTBuf* part, const VkTBuf* w_q, VkTBuf* y_out, VkTBuf* meta,
            uint32_t BS, uint32_t d, uint32_t n_comp, uint32_t has_p, float eps, bool emit_bar,
            const VkTBuf* rms_w, VkTBuf* inv_rms, VkTBuf* y_f16,
            uint32_t pool_f16) {
    uint32_t p[16] = { BS, d, n_comp, has_p, vk_as_u32(eps), rms_w ? 1u : 0u, pool_f16 };
    const VkTBuf* b[8] = { pool, part, w_q, y_out, meta, rms_w, inv_rms, y_f16 };
    dispatch_op(p_ar_fwd, p, b, BS, 1u, 1u, emit_bar);
}

void VkTrCtx::ar_bwd_dx(const VkTBuf* pool, const VkTBuf* part, const VkTBuf* w_q, const VkTBuf* dy,
               const VkTBuf* meta, VkTBuf* d_pool, VkTBuf* d_part, VkTBuf* dz,
               uint32_t BS, uint32_t d, uint32_t n_comp, uint32_t has_p, bool emit_bar,
               uint32_t pool_f16) {
    uint32_t p[16] = { BS, d, n_comp, has_p, 0u, 0u, pool_f16 };
    const VkTBuf* b[8] = { pool, part, w_q, dy, meta, d_pool, d_part, dz };
    dispatch_op(p_ar_bwd_dx, p, b, BS, 1u, 1u, emit_bar);
}

void VkTrCtx::ar_bwd_dw(const VkTBuf* pool, const VkTBuf* part, const VkTBuf* meta, const VkTBuf* dz,
               VkTBuf* dw_q, uint32_t BS, uint32_t d, uint32_t n_comp, uint32_t has_p, bool emit_bar,
               uint32_t pool_f16) {
    uint32_t p[16] = { BS, d, n_comp, has_p, 0u, 0u, pool_f16 };
    const VkTBuf* b[8] = { pool, part, meta, dz, dw_q };
    dispatch_op(p_ar_bwd_dw, p, b, (d + 31u) / 32u, 1u, 1u, emit_bar);
}

void VkTrCtx::cast_f16(const VkTBuf* src, VkTBuf* dst, uint32_t R, uint32_t C, uint32_t R_pad, uint32_t C_pad, bool emit_bar) {
    uint32_t p[16] = { R, C, R_pad, C_pad };
    const VkTBuf* b[8] = { src, dst };
    uint32_t total_u32 = R_pad * (C_pad >> 1);
    dispatch_op(p_cast_f16, p, b, (total_u32 + 511u) / 512u, 1u, 1u, emit_bar);
}

void VkTrCtx::ste_f16(const VkTBuf* W, VkTBuf* W_f16, uint32_t R, uint32_t C, uint32_t R_pad, uint32_t C_pad, float alpha, bool emit_bar) {
    uint32_t p[16] = { R, C, R_pad, C_pad, vk_as_u32(alpha) };
    const VkTBuf* b[8] = { W, W_f16 };
    dispatch_op(p_ste_f16, p, b, R_pad, 1u, 1u, emit_bar);
}

/* Mixed-precision GEMM: casts FP32 inputs (unless pre-cast FP16 passed) and dispatches WMMA.
 * Shapes contract: M, N, K multiples of 16 (caller passes padded dimensions for V_pad). */
void VkTrCtx::wmma_gemm_f32(const VkTBuf* A_f32, const VkTBuf* A_f16_pre,
                   const VkTBuf* B_f32, const VkTBuf* B_f16_pre,
                   VkTBuf* C_f32, uint32_t M, uint32_t N, uint32_t K,
                   uint32_t mode, uint32_t accum,
                   uint32_t A_real_r, uint32_t B_real_r) {
    uint32_t aR = (mode == 2u) ? K : M;
    uint32_t aC = (mode == 2u) ? M : K;
    uint32_t bR = (mode == 1u) ? N : K;
    uint32_t bC = (mode == 1u) ? K : N;
    const VkTBuf* pA = A_f16_pre;
    const VkTBuf* pB = B_f16_pre;
    if (!pA) {
        ensure_f16(&f16_A, (VkDeviceSize)aR * aC * 2ULL);
        cast_f16(A_f32, &f16_A, A_real_r ? A_real_r : aR, aC, aR, aC);
        pA = &f16_A;
    }
    if (!pB) {
        ensure_f16(&f16_B, (VkDeviceSize)bR * bC * 2ULL);
        cast_f16(B_f32, &f16_B, B_real_r ? B_real_r : bR, bC, bR, bC);
        pB = &f16_B;
    }
    dispatch_wmma(mode, pA, pB, C_f32, M, N, K, accum);
}

void VkTrCtx::zero(VkTBuf* dst, uint32_t n, bool emit_bar, uint32_t fill_val) {
    uint32_t p[16] = { n, fill_val }; const VkTBuf* b[8] = { dst };
    dispatch_op(p_zero, p, b, (n + 1023u) / 1024u, 1u, 1u, emit_bar);
}
void VkTrCtx::add_scaled(VkTBuf* dst, const VkTBuf* src, uint32_t n, float sc) {
    uint32_t p[16] = { n, vk_as_u32(sc) }; const VkTBuf* b[8] = { dst, src };
    dispatch_op(p_add, p, b, (n + 1023u) / 1024u);
}
void VkTrCtx::axpby(VkTBuf* dst, const VkTBuf* x, const VkTBuf* y, uint32_t n, float a, float b_sc,
           bool emit_bar, VkTBuf* f16_dst, uint32_t f16_mode) {
    uint32_t p[16] = { n, vk_as_u32(a), vk_as_u32(b_sc), f16_dst ? f16_mode : 0u };
    const VkTBuf* b[8] = { dst, x, y, f16_dst };
    dispatch_op(p_axpby, p, b, (n + 1023u) / 1024u, 1u, 1u, emit_bar);
}
void VkTrCtx::add_rms_fwd(const VkTBuf* x_a, const VkTBuf* x_b, const VkTBuf* W,
                 VkTBuf* x_out, VkTBuf* y_norm, VkTBuf* inv_r, uint32_t BS, uint32_t n, float eps,
                 VkTBuf* f16_dst, bool emit_bar, uint32_t f16_mode) {
    uint32_t p[16] = { BS, n, vk_as_u32(eps), f16_dst ? f16_mode : 0u };
    const VkTBuf* b[8] = { x_a, x_b, W, x_out, y_norm, inv_r, f16_dst };
    dispatch_op(p_add_rms_f, p, b, BS, 1u, 1u, emit_bar);
}
void VkTrCtx::rms_fwd(const VkTBuf* X, const VkTBuf* W, VkTBuf* Y, VkTBuf* inv_r, uint32_t BS, uint32_t n, float eps, uint32_t has_w,
             VkTBuf* f16_dst, bool emit_bar, uint32_t f16_mode) {
    uint32_t p[16] = { BS, n, vk_as_u32(eps), has_w, f16_dst ? f16_mode : 0u };
    const VkTBuf* b[8] = { X, W, Y, inv_r, f16_dst };
    dispatch_op(p_rms_f, p, b, BS, 1u, 1u, emit_bar);
}
void VkTrCtx::rms_bwd_dx(const VkTBuf* dY, const VkTBuf* X, const VkTBuf* W, const VkTBuf* inv_r, VkTBuf* dX,
                uint32_t BS, uint32_t n, uint32_t accum, uint32_t has_w, bool emit_bar,
                VkTBuf* f16_dst) {
    uint32_t p[16] = { BS, n, accum, has_w, f16_dst ? 1u : 0u };
    const VkTBuf* b[8] = { dY, X, W, inv_r, dX, f16_dst };
    dispatch_op(p_rms_dx, p, b, BS, 1u, 1u, emit_bar);
}
void VkTrCtx::rms_bwd_dw(const VkTBuf* dY, const VkTBuf* X, const VkTBuf* inv_r, VkTBuf* dW, uint32_t BS, uint32_t n, bool emit_bar) {
    uint32_t p[16] = { BS, n };
    const VkTBuf* b[8] = { dY, X, inv_r, dW };
    dispatch_op(p_rms_dw, p, b, (n + 31u) / 32u, 1u, 1u, emit_bar);
}
void VkTrCtx::rope(VkTBuf* QK, const VkTBuf* rcos, const VkTBuf* rsin, uint32_t BS, uint32_t S, uint32_t nh, uint32_t hd, uint32_t is_bwd, bool emit_bar,
          VkTBuf* f16_dst, uint32_t f16_mode) {
    uint32_t p[16] = { BS, S, nh, hd, is_bwd, f16_dst ? f16_mode : 0u };
    const VkTBuf* b[8] = { rcos, rsin, QK, f16_dst };
    dispatch_op(p_rope, p, b, (BS * nh + 3u) / 4u, 1u, 1u, emit_bar);
}
void VkTrCtx::attn_pre_d(const VkTBuf* O, const VkTBuf* dO, VkTBuf* Dvec, uint32_t BS_nh, uint32_t hd,
                bool emit_bar, uint32_t o_is_f16) {
    uint32_t p[16] = { BS_nh, hd, o_is_f16 };
    const VkTBuf* b[8] = { O, dO, Dvec };
    dispatch_op(p_attn_pre_d, p, b, (BS_nh + 3u) / 4u, 1u, 1u, emit_bar);
}
void VkTrCtx::attn_fwd(const VkTBuf* Q, const VkTBuf* K, const VkTBuf* V, VkTBuf* O, VkTBuf* LSE,
              uint32_t B, uint32_t S, uint32_t nh, uint32_t n_kv, uint32_t hd, VkTBuf* o_f16,
              const VkTBuf* doc_id, uint32_t use_doc) {
    int hi = fa_hd_idx(hd);
    uint32_t p[16] = { B, S, nh, n_kv, hd, o_f16 ? 1u : 0u, doc_id ? use_doc : 0u };
    const VkTBuf* b[8] = { Q, K, V, O, LSE, o_f16 };
    if (hi >= 0 && S >= 16u) {
        uint32_t br = (hd == 128u) ? 32u : 64u;
        dispatch_op(p_fa_wmma_f[hi], p, b, (S + br - 1u) / br, nh, B, true, doc_id);
    } else {
        dispatch_op(p_attn_f, p, b, (S + 3u) / 4u, nh, B, true, doc_id);
        if (o_f16) cast_f16(O, o_f16, B * S, nh * hd, B * S, nh * hd);
    }
}
void VkTrCtx::attn_bwd_dq(const VkTBuf* Q, const VkTBuf* K, const VkTBuf* V, const VkTBuf* O, const VkTBuf* dO,
                 const VkTBuf* LSE, VkTBuf* dQ, VkTBuf* Dvec,
                 uint32_t B, uint32_t S, uint32_t nh, uint32_t n_kv, uint32_t hd, bool emit_bar,
                 const VkTBuf* doc_id, uint32_t use_doc) {
    int hi = fa_hd_idx(hd);
    uint32_t p[16] = { B, S, nh, n_kv, hd, vk_as_u32(fa_grad_scale(B, S)), doc_id ? use_doc : 0u };
    const VkTBuf* b[8] = { Q, K, V, O, dO, LSE, dQ, Dvec };
    if (hi >= 0 && S >= 16u) dispatch_op(p_fa_wmma_dq[hi], p, b, (S + 63u) / 64u, nh, B, emit_bar, doc_id);
    else dispatch_op(p_attn_dq, p, b, (S + 3u) / 4u, nh, B, emit_bar, doc_id);
}
void VkTrCtx::attn_bwd_dkv(const VkTBuf* Q, const VkTBuf* K, const VkTBuf* V, const VkTBuf* dO,
                  const VkTBuf* LSE, const VkTBuf* Dvec, VkTBuf* dK, VkTBuf* dV,
                  uint32_t B, uint32_t S, uint32_t nh, uint32_t n_kv, uint32_t hd, bool emit_bar,
                  const VkTBuf* doc_id, uint32_t use_doc) {
    int hi = fa_hd_idx(hd);
    uint32_t p[16] = { B, S, nh, n_kv, hd, vk_as_u32(fa_grad_scale(B, S)), doc_id ? use_doc : 0u };
    const VkTBuf* b[8] = { Q, K, V, dO, LSE, Dvec, dK, dV };
    if (hi >= 0 && S >= 16u) dispatch_op(p_fa_wmma_dkv[hi], p, b, (S + 63u) / 64u, n_kv, B, emit_bar, doc_id);
    else dispatch_op(p_attn_dkv, p, b, (S + 3u) / 4u, n_kv, B, emit_bar, doc_id);
}
uint32_t VkTrCtx::gnorm_part(const VkTBuf* G, VkTBuf* part_buf, uint32_t n, uint32_t dst_off, bool emit_bar) {
    uint32_t gx = (n + 1023u) / 1024u;
    if (gx < 1u) gx = 1u;
    if (gx > 256u) gx = 256u;
    uint32_t p[16] = { n, dst_off, gx };
    const VkTBuf* b[8] = { G, part_buf };
    dispatch_op(p_gnorm, p, b, gx, 1u, 1u, emit_bar);
    return gx;
}
void VkTrCtx::reduce_sum(const VkTBuf* part_buf, VkTBuf* out_buf, uint32_t count, uint32_t src_base,
                uint32_t src_stride, uint32_t dst_base, uint32_t batch, bool emit_bar) {
    uint32_t p[16] = { count, src_base, src_stride, dst_base };
    const VkTBuf* b[8] = { part_buf, out_buf };
    dispatch_op(p_reduce_sum, p, b, batch, 1u, 1u, emit_bar);
}
void VkTrCtx::adamw(VkTBuf* W, VkTBuf* M, VkTBuf* V, const VkTBuf* G, uint32_t n,
           float lr, float wd, float bc1, float bc2, float gs, bool emit_bar) {
    uint32_t p[16] = { n, vk_as_u32(lr), vk_as_u32(0.9f), vk_as_u32(0.95f),
                       vk_as_u32(1e-8f), vk_as_u32(wd), vk_as_u32(bc1), vk_as_u32(bc2), vk_as_u32(gs) };
    const VkTBuf* b[8] = { G, W, M, V };
    dispatch_op(p_adamw, p, b, (n + 1023u) / 1024u, 1u, 1u, emit_bar);
}


#endif
