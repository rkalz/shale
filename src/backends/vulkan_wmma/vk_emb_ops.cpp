#include "backends/vulkan_wmma/vk_emb_ctx.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

static inline uint32_t op_f2u(float f) { uint32_t u = 0u; memcpy(&u, &f, 4); return u; }
static inline uint32_t op_p16(int x) { return (uint32_t)((x + 15) & ~15); }

void VkEmbCtx::fwd_packed(int N_seq) {
    uint32_t BS = (uint32_t)(N_seq * S);
    uint32_t BSp = op_p16((int)BS);
    uint32_t du = (uint32_t)d, fu = (uint32_t)ff, nhu = (uint32_t)nh, hdu = (uint32_t)hd;
    uint32_t eps_u = op_f2u(eps), th_u = op_f2u(rope_theta), isq_u = op_f2u(1.0f / sqrtf((float)hd));
    begin_cmd();
    {
        VkBuffer bs[3] = { w_tok.buf, a_tok_ids.buf, a_xin[0].buf };
        uint32_t pc[2] = { BS, du };
        d_op(p_emb_fwd, BS, 1u, 1u, bs, 3u, pc, 2u);
        barrier();
    }
    for (int l = 0; l < L; l++) {
        VkBuffer x_in = a_xin[l].buf;
        VkBuffer x_nxt = (l + 1 < L) ? a_xin[l + 1].buf : a_xout.buf;
        {
            VkBuffer bs[5] = { x_in, w_ln1[l].buf, a_nx1[l].buf, a_inv1[l].buf, s_dummy.buf };
            uint32_t pc[5] = { BS, du, eps_u, 1u, 0u };
            d_op(p_rms_fwd, BS, 1u, 1u, bs, 5u, pc, 5u);
            barrier();
        }
        d_cast_f16(a_nx1[l].buf, h_a.buf, BS, du, BSp, du);
        d_cast_f16(w_wq[l].buf, h_b.buf, du, du, du, du); barrier();
        d_wmma(1, BSp, du, du, 0u, h_a.buf, h_b.buf, a_qr[l].buf); barrier();
        d_cast_f16(w_wk[l].buf, h_b.buf, du, du, du, du); barrier();
        d_wmma(1, BSp, du, du, 0u, h_a.buf, h_b.buf, a_kr[l].buf); barrier();
        d_cast_f16(w_wv[l].buf, h_b.buf, du, du, du, du); barrier();
        d_wmma(1, BSp, du, du, 0u, h_a.buf, h_b.buf, a_v[l].buf); barrier();
        {
            uint32_t gx = (BS * nhu * (hdu >> 1) + 255u) / 256u;
            uint32_t pc[6] = { BS, (uint32_t)S, nhu, hdu, th_u, 0u };
            VkBuffer bq[1] = { a_qr[l].buf }, bk[1] = { a_kr[l].buf };
            d_op(p_rope, gx, 1u, 1u, bq, 1u, pc, 6u);
            d_op(p_rope, gx, 1u, 1u, bk, 1u, pc, 6u);
            barrier();
            VkBuffer bqk[3] = { a_qr[l].buf, a_q[l].buf, a_qinv[l].buf };
            VkBuffer bkk[3] = { a_kr[l].buf, a_k[l].buf, a_kinv[l].buf };
            uint32_t pcn[4] = { BS, nhu, hdu, eps_u };
            d_op(p_qknorm_fwd, BS * nhu, 1u, 1u, bqk, 3u, pcn, 4u);
            d_op(p_qknorm_fwd, BS * nhu, 1u, 1u, bkk, 3u, pcn, 4u);
            barrier();
        }
        {
            VkBuffer bs[6] = { a_q[l].buf, a_k[l].buf, a_v[l].buf, a_seq_lens.buf, a_ao[l].buf, a_p[l].buf };
            uint32_t pc[5] = { (uint32_t)N_seq, (uint32_t)S, nhu, hdu, isq_u };
            d_op(p_attn_fwd, (uint32_t)S, (uint32_t)N_seq * nhu, 1u, bs, 6u, pc, 5u);
            barrier();
        }
        d_cast_f16(a_ao[l].buf, h_a.buf, BS, du, BSp, du);
        d_cast_f16(w_wo[l].buf, h_b.buf, du, du, du, du); barrier();
        d_wmma(1, BSp, du, du, 0u, h_a.buf, h_b.buf, a_xmid[l].buf); barrier();
        d_add(a_xmid[l].buf, x_in, BS * du, 1.0f); barrier();
        {
            VkBuffer bs[5] = { a_xmid[l].buf, w_ln2[l].buf, a_nx2[l].buf, a_inv2[l].buf, s_dummy.buf };
            uint32_t pc[5] = { BS, du, eps_u, 1u, 0u };
            d_op(p_rms_fwd, BS, 1u, 1u, bs, 5u, pc, 5u);
            barrier();
        }
        d_cast_f16(a_nx2[l].buf, h_a.buf, BS, du, BSp, du);
        d_cast_f16(w_w1[l].buf, h_b.buf, fu, du, fu, du); barrier();
        d_wmma(1, BSp, fu, du, 0u, h_a.buf, h_b.buf, a_g1[l].buf); barrier();
        d_cast_f16(w_w3[l].buf, h_b.buf, fu, du, fu, du); barrier();
        d_wmma(1, BSp, fu, du, 0u, h_a.buf, h_b.buf, a_g3[l].buf); barrier();
        {
            VkBuffer bs[3] = { a_g1[l].buf, a_g3[l].buf, a_glu[l].buf };
            uint32_t n = BS * fu;
            d_op(p_swiglu_fwd, (n + 255u) / 256u, 1u, 1u, bs, 3u, &n, 1u);
            barrier();
        }
        d_cast_f16(a_glu[l].buf, h_a.buf, BS, fu, BSp, fu);
        d_cast_f16(w_w2[l].buf, h_b.buf, du, fu, du, fu); barrier();
        d_wmma(1, BSp, du, fu, 0u, h_a.buf, h_b.buf, x_nxt); barrier();
        d_add(x_nxt, a_xmid[l].buf, BS * du, 1.0f); barrier();
    }
    {
        VkBuffer bs[5] = { a_xout.buf, w_lnf.buf, a_xfin.buf, a_finv.buf, s_dummy.buf };
        uint32_t pc[5] = { BS, du, eps_u, 1u, 0u };
        d_op(p_rms_fwd, BS, 1u, 1u, bs, 5u, pc, 5u);
        barrier();
        VkBuffer bp[4] = { a_xfin.buf, a_seq_lens.buf, a_vec.buf, a_nrm.buf };
        uint32_t pp[3] = { (uint32_t)N_seq, (uint32_t)S, du };
        d_op(p_pool_fwd, (uint32_t)N_seq, 1u, 1u, bp, 4u, pp, 3u);
    }
    end_submit_wait();
}

void VkEmbCtx::bwd_packed(int N_seq) {
    uint32_t BS = (uint32_t)(N_seq * S);
    uint32_t BSp = op_p16((int)BS);
    uint32_t du = (uint32_t)d, fu = (uint32_t)ff, nhu = (uint32_t)nh, hdu = (uint32_t)hd;
    uint32_t th_u = op_f2u(rope_theta), isq_u = op_f2u(1.0f / sqrtf((float)hd));
    begin_cmd();
    d_zero(g_tok.buf, (uint32_t)V * du);
    d_zero(g_lnf.buf, du);
    for (int l = 0; l < L; l++) {
        d_zero(g_ln1[l].buf, du); d_zero(g_wq[l].buf, du * du); d_zero(g_wk[l].buf, du * du);
        d_zero(g_wv[l].buf, du * du); d_zero(g_wo[l].buf, du * du); d_zero(g_ln2[l].buf, du);
        d_zero(g_w1[l].buf, fu * du); d_zero(g_w3[l].buf, fu * du); d_zero(g_w2[l].buf, du * fu);
    }
    barrier();
    {
        VkBuffer bp[5] = { a_dvec.buf, a_vec.buf, a_nrm.buf, a_seq_lens.buf, t_dnx.buf };
        uint32_t pp[3] = { (uint32_t)N_seq, (uint32_t)S, du };
        d_op(p_pool_bwd, (uint32_t)N_seq, 1u, 1u, bp, 5u, pp, 3u); barrier();
        VkBuffer bdx[6] = { t_dnx.buf, a_xout.buf, w_lnf.buf, a_finv.buf, t_dx.buf, s_dummy.buf };
        uint32_t pdx[5] = { BS, du, 0u, 1u, 0u };
        d_op(p_rms_bwd_dx, BS, 1u, 1u, bdx, 6u, pdx, 5u);
        VkBuffer bdw[4] = { t_dnx.buf, a_xout.buf, a_finv.buf, g_lnf.buf };
        uint32_t pdw[2] = { BS, du };
        d_op(p_rms_bwd_dw, (du + 31u) / 32u, 1u, 1u, bdw, 4u, pdw, 2u);
        barrier();
    }
    for (int l = L - 1; l >= 0; l--) {
        d_cast_f16(t_dx.buf, h_a.buf, BS, du, BSp, du);
        d_cast_f16(a_glu[l].buf, h_b.buf, BS, fu, BSp, fu); barrier();
        d_wmma(2, du, fu, BSp, 1u, h_a.buf, h_b.buf, g_w2[l].buf); barrier();
        d_cast_f16(w_w2[l].buf, h_b.buf, du, fu, du, fu); barrier();
        d_wmma(0, BSp, fu, du, 0u, h_a.buf, h_b.buf, t_dglu.buf); barrier();
        {
            VkBuffer bs[5] = { t_dglu.buf, a_g1[l].buf, a_g3[l].buf, t_dg1.buf, t_dg3.buf };
            uint32_t n = BS * fu;
            d_op(p_swiglu_bwd, (n + 255u) / 256u, 1u, 1u, bs, 5u, &n, 1u);
            barrier();
        }
        d_cast_f16(a_nx2[l].buf, h_b.buf, BS, du, BSp, du);
        d_cast_f16(t_dg1.buf, h_a.buf, BS, fu, BSp, fu); barrier();
        d_wmma(2, fu, du, BSp, 1u, h_a.buf, h_b.buf, g_w1[l].buf); barrier();
        d_cast_f16(w_w1[l].buf, h_b.buf, fu, du, fu, du); barrier();
        d_wmma(0, BSp, du, fu, 0u, h_a.buf, h_b.buf, t_dnx.buf); barrier();
        d_cast_f16(a_nx2[l].buf, h_b.buf, BS, du, BSp, du);
        d_cast_f16(t_dg3.buf, h_a.buf, BS, fu, BSp, fu); barrier();
        d_wmma(2, fu, du, BSp, 1u, h_a.buf, h_b.buf, g_w3[l].buf); barrier();
        d_cast_f16(w_w3[l].buf, h_b.buf, fu, du, fu, du); barrier();
        d_wmma(0, BSp, du, fu, 1u, h_a.buf, h_b.buf, t_dnx.buf); barrier();
        {
            VkBuffer bcp[2] = { t_dxp.buf, t_dx.buf };
            d_zero(t_dxp.buf, BS * du); barrier();
            d_add(bcp[0], bcp[1], BS * du, 1.0f); barrier();
            VkBuffer bdx[6] = { t_dnx.buf, a_xmid[l].buf, w_ln2[l].buf, a_inv2[l].buf, t_dxp.buf, s_dummy.buf };
            uint32_t pdx[5] = { BS, du, 1u, 1u, 0u };
            d_op(p_rms_bwd_dx, BS, 1u, 1u, bdx, 6u, pdx, 5u);
            VkBuffer bdw[4] = { t_dnx.buf, a_xmid[l].buf, a_inv2[l].buf, g_ln2[l].buf };
            uint32_t pdw[2] = { BS, du };
            d_op(p_rms_bwd_dw, (du + 31u) / 32u, 1u, 1u, bdw, 4u, pdw, 2u);
            barrier();
        }
        d_cast_f16(t_dxp.buf, h_a.buf, BS, du, BSp, du);
        d_cast_f16(a_ao[l].buf, h_b.buf, BS, du, BSp, du); barrier();
        d_wmma(2, du, du, BSp, 1u, h_a.buf, h_b.buf, g_wo[l].buf); barrier();
        d_cast_f16(w_wo[l].buf, h_b.buf, du, du, du, du); barrier();
        d_wmma(0, BSp, du, du, 0u, h_a.buf, h_b.buf, t_dao.buf); barrier();
        {
            VkBuffer bq[7] = { t_dao.buf, a_k[l].buf, a_v[l].buf, a_p[l].buf, a_seq_lens.buf, t_dq.buf, t_drow.buf };
            VkBuffer bk[8] = { t_dao.buf, a_q[l].buf, a_v[l].buf, a_p[l].buf, a_seq_lens.buf, t_dk.buf, t_dv.buf, t_drow.buf };
            uint32_t pc[5] = { (uint32_t)N_seq, (uint32_t)S, nhu, hdu, isq_u };
            d_op(p_attn_bwd_dq, (uint32_t)S, (uint32_t)N_seq * nhu, 1u, bq, 7u, pc, 5u);
            barrier();
            d_op(p_attn_bwd_dkv, (uint32_t)S, (uint32_t)N_seq * nhu, 1u, bk, 8u, pc, 5u);
            barrier();
            VkBuffer bnq[4] = { t_dq.buf, a_qr[l].buf, a_qinv[l].buf, t_dqr.buf };
            VkBuffer bnk[4] = { t_dk.buf, a_kr[l].buf, a_kinv[l].buf, t_dkr.buf };
            uint32_t pcn[3] = { BS, nhu, hdu };
            d_op(p_qknorm_bwd, BS * nhu, 1u, 1u, bnq, 4u, pcn, 3u);
            d_op(p_qknorm_bwd, BS * nhu, 1u, 1u, bnk, 4u, pcn, 3u);
            barrier();
            uint32_t gx = (BS * nhu * (hdu >> 1) + 255u) / 256u;
            uint32_t pcr[6] = { BS, (uint32_t)S, nhu, hdu, th_u, 1u };
            VkBuffer brq[1] = { t_dqr.buf }, brk[1] = { t_dkr.buf };
            d_op(p_rope, gx, 1u, 1u, brq, 1u, pcr, 6u);
            d_op(p_rope, gx, 1u, 1u, brk, 1u, pcr, 6u);
            barrier();
        }
        d_cast_f16(a_nx1[l].buf, h_b.buf, BS, du, BSp, du);
        d_cast_f16(t_dqr.buf, h_a.buf, BS, du, BSp, du); barrier();
        d_wmma(2, du, du, BSp, 1u, h_a.buf, h_b.buf, g_wq[l].buf); barrier();
        d_cast_f16(w_wq[l].buf, h_b.buf, du, du, du, du); barrier();
        d_wmma(0, BSp, du, du, 0u, h_a.buf, h_b.buf, t_dnx.buf); barrier();
        d_cast_f16(a_nx1[l].buf, h_b.buf, BS, du, BSp, du);
        d_cast_f16(t_dkr.buf, h_a.buf, BS, du, BSp, du); barrier();
        d_wmma(2, du, du, BSp, 1u, h_a.buf, h_b.buf, g_wk[l].buf); barrier();
        d_cast_f16(w_wk[l].buf, h_b.buf, du, du, du, du); barrier();
        d_wmma(0, BSp, du, du, 1u, h_a.buf, h_b.buf, t_dnx.buf); barrier();
        d_cast_f16(a_nx1[l].buf, h_b.buf, BS, du, BSp, du);
        d_cast_f16(t_dv.buf, h_a.buf, BS, du, BSp, du); barrier();
        d_wmma(2, du, du, BSp, 1u, h_a.buf, h_b.buf, g_wv[l].buf); barrier();
        d_cast_f16(w_wv[l].buf, h_b.buf, du, du, du, du); barrier();
        d_wmma(0, BSp, du, du, 1u, h_a.buf, h_b.buf, t_dnx.buf); barrier();
        {
            VkBuffer bdx[6] = { t_dnx.buf, a_xin[l].buf, w_ln1[l].buf, a_inv1[l].buf, t_dxp.buf, s_dummy.buf };
            uint32_t pdx[5] = { BS, du, 1u, 1u, 0u };
            d_op(p_rms_bwd_dx, BS, 1u, 1u, bdx, 6u, pdx, 5u);
            VkBuffer bdw[4] = { t_dnx.buf, a_xin[l].buf, a_inv1[l].buf, g_ln1[l].buf };
            uint32_t pdw[2] = { BS, du };
            d_op(p_rms_bwd_dw, (du + 31u) / 32u, 1u, 1u, bdw, 4u, pdw, 2u);
            barrier();
            d_zero(t_dx.buf, BS * du); barrier();
            d_add(t_dx.buf, t_dxp.buf, BS * du, 1.0f); barrier();
        }
    }
    {
        VkBuffer bs[3] = { t_dx.buf, a_tok_ids.buf, g_tok.buf };
        uint32_t pc[3] = { BS, du, 0u };
        d_op(p_emb_bwd, BS, 1u, 1u, bs, 3u, pc, 3u);
    }
    end_submit_wait();
}

static void emb_gnorm_one(VkEmbCtx* c, VkBuffer g, uint32_t n, uint32_t slot) {
    uint32_t gx = (n + 255u) / 256u;
    if (gx > 256u) gx = 256u;
    VkBuffer bs[2] = { g, c->s_partials.buf };
    uint32_t pc[3] = { n, slot * 256u, gx };
    c->d_op(c->p_gnorm, gx, 1u, 1u, bs, 2u, pc, 3u);
    c->barrier();
    VkBuffer br[2] = { c->s_partials.buf, c->s_gsum.buf };
    uint32_t pr[4] = { gx, slot * 256u, 256u, slot };
    c->d_op(c->p_reduce_sum, 1u, 1u, 1u, br, 2u, pr, 4u);
}

float VkEmbCtx::grad_norm_sq() {
    uint32_t du = (uint32_t)d, fu = (uint32_t)ff, dd = du * du, fd = fu * du, slot = 0u;
    begin_cmd();
    emb_gnorm_one(this, g_tok.buf, (uint32_t)V * du, slot++);
    emb_gnorm_one(this, g_lnf.buf, du, slot++);
    for (int l = 0; l < L; l++) {
        emb_gnorm_one(this, g_ln1[l].buf, du, slot++); emb_gnorm_one(this, g_ln2[l].buf, du, slot++);
        emb_gnorm_one(this, g_wq[l].buf, dd, slot++);  emb_gnorm_one(this, g_wk[l].buf, dd, slot++);
        emb_gnorm_one(this, g_wv[l].buf, dd, slot++);  emb_gnorm_one(this, g_wo[l].buf, dd, slot++);
        emb_gnorm_one(this, g_w1[l].buf, fd, slot++);  emb_gnorm_one(this, g_w3[l].buf, fd, slot++);
        emb_gnorm_one(this, g_w2[l].buf, fd, slot++);
    }
    end_submit_wait();
    float out[256] = {};
    download_f32(s_gsum, out, slot);
    double ss = 0.0;
    for (uint32_t i = 0; i < slot; i++) ss += (double)out[i];
    return (float)ss;
}

static void emb_adam_one(VkEmbCtx* c, VkEmbBuf& w, VkEmbBuf& g, VkEmbBuf& m, VkEmbBuf& v,
                         uint32_t n, float lr, float wd, float bc1, float bc2, float gs) {
    VkBuffer bs[4] = { g.buf, w.buf, m.buf, v.buf };
    uint32_t pc[9] = { n, op_f2u(lr), op_f2u(0.9f), op_f2u(0.999f), op_f2u(1e-8f),
                       op_f2u(wd), op_f2u(bc1), op_f2u(bc2), op_f2u(gs) };
    c->d_op(c->p_adamw, (n + 1023u) / 1024u, 1u, 1u, bs, 4u, pc, 9u);
}

void VkEmbCtx::adamw_step(int iter_idx, float lr, float wd, float max_norm) {
    float gn = sqrtf(grad_norm_sq());
    float gs = (max_norm > 0.0f && gn > max_norm) ? (max_norm / gn) : 1.0f;
    float bc1 = 1.0f - powf(0.9f, (float)iter_idx);
    float bc2 = 1.0f - powf(0.999f, (float)iter_idx);
    uint32_t du = (uint32_t)d, fu = (uint32_t)ff, dd = du * du, fd = fu * du;
    begin_cmd();
    emb_adam_one(this, w_tok, g_tok, m_tok, v_tok, (uint32_t)V * du, lr, wd, bc1, bc2, gs);
    emb_adam_one(this, w_lnf, g_lnf, m_lnf, v_lnf, du, lr, 0.0f, bc1, bc2, gs);
    for (int l = 0; l < L; l++) {
        emb_adam_one(this, w_ln1[l], g_ln1[l], m_ln1[l], v_ln1[l], du, lr, 0.0f, bc1, bc2, gs);
        emb_adam_one(this, w_ln2[l], g_ln2[l], m_ln2[l], v_ln2[l], du, lr, 0.0f, bc1, bc2, gs);
        emb_adam_one(this, w_wq[l], g_wq[l], m_wq[l], v_wq[l], dd, lr, wd, bc1, bc2, gs);
        emb_adam_one(this, w_wk[l], g_wk[l], m_wk[l], v_wk[l], dd, lr, wd, bc1, bc2, gs);
        emb_adam_one(this, w_wv[l], g_wv[l], m_wv[l], v_wv[l], dd, lr, wd, bc1, bc2, gs);
        emb_adam_one(this, w_wo[l], g_wo[l], m_wo[l], v_wo[l], dd, lr, wd, bc1, bc2, gs);
        emb_adam_one(this, w_w1[l], g_w1[l], m_w1[l], v_w1[l], fd, lr, wd, bc1, bc2, gs);
        emb_adam_one(this, w_w3[l], g_w3[l], m_w3[l], v_w3[l], fd, lr, wd, bc1, bc2, gs);
        emb_adam_one(this, w_w2[l], g_w2[l], m_w2[l], v_w2[l], fd, lr, wd, bc1, bc2, gs);
    }
    end_submit_wait();
}

#endif /* SIL_HAVE_VULKAN_WMMA && defined(_WIN32) */
