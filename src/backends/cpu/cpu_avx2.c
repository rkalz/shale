#include "backends/cpu/cpu_avx2_internal.h"

#if SIL_HAVE_X86_AVX2

static int32_t avx2_forward_token_internal(SilAvx2State* st, int32_t token, int32_t pos, float* out_logits, int skip_lm_head) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t half_hd = c->head_dim / 2;

    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    memcpy(st->x, m->token_emb + (size_t)token * (size_t)d, (size_t)d * sizeof(float));
    const float* rcos = st->rope_cos + (size_t)pos * (size_t)half_hd;
    const float* rsin = st->rope_sin + (size_t)pos * (size_t)half_hd;
    int use_ar = (c->arch_flags & SIL_FLAG_ATTNRES) != 0;
    int32_t ar_n_comp = 0, ar_has_p = 0, ar_s_blk = sil_attnres_block_size(c->n_layers);
    if (use_ar) {
        memcpy(st->ar_pool, st->x, (size_t)d * sizeof(float));
        ar_n_comp = 1;
        ar_has_p = 0;
    }

    for (int32_t l = 0; l < c->n_layers; l++) {
        const SilLayer* L = &m->layers[l];
        const Avx2LayerPack* P = st->lpack ? &st->lpack[l] : NULL;
        if (use_ar) {
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            if (ar_has_p) srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_att, d, c->rms_eps);
        }

        avx2_rmsnorm(st->xb, st->x, L->rms_att, d, c->rms_eps);

        /* Fused QKV input prep + parallel GEMV */
        avx2_prepare_input_scratch(st, &L->wq, st->xb);
        st->task_w = &L->wq; st->task_pw = P ? &P->wq : NULL; st->task_y = st->q;
        st->task_w2 = &L->wk; st->task_pw2 = P ? &P->wk : NULL; st->task_y2 = st->k;
        st->task_w3 = &L->wv; st->task_pw3 = P ? &P->wv : NULL; st->task_y3 = st->v;
        st->task_x = st->xb;
        avx2_dispatch_parallel(st, TASK_GEMV_QKV);

        sil_layer_rope_apply(st->q, c->n_heads, c->head_dim, rcos, rsin);
        sil_layer_rope_apply(st->k, c->n_kv_heads, c->head_dim, rcos, rsin);
        if (c->arch_flags & SIL_FLAG_QKNORM) {
            sil_layer_qknorm_apply(st->q, c->n_heads, c->head_dim, c->rms_eps);
            sil_layer_qknorm_apply(st->k, c->n_kv_heads, c->head_dim, c->rms_eps);
        }
        if (c->arch_flags & SIL_FLAG_VRES) {
            sil_layer_vres_apply(st->v, st->v0_cur, kv_dim, l);
        }
        if (st->attn_obs && st->attn_obs->on_qkv) {
            st->attn_obs->on_qkv(l, pos, st->q, st->k, st->v,
                                 c->n_heads, c->n_kv_heads, c->head_dim,
                                 st->attn_obs->user);
        }

        avx2_kv_store(st, l, pos, st->k, st->v);
        if (st->sieve_kv) {
            sil_sieve_rt_record_q(st->sieve_kv, l, st->q, c->n_heads, c->head_dim);
            sil_sieve_rt_ensure_index(st->sieve_kv, l, pos, st->kv_type,
                                      st->k_cache, st->k_cache_f16, st->k_cache_i8, st->k_scales);
        }

        st->task_layer = l;
        st->task_pos = pos;
        avx2_dispatch_parallel(st, TASK_ATTN);

        if (c->use_subln) avx2_rmsnorm(st->xb2, st->xb2, L->rms_sub_att, c->n_heads * c->head_dim, c->rms_eps);
        avx2_run_gemv(st, &L->wo, P ? &P->wo : NULL, st->xb2, st->xb);
        if (use_ar) {
            if (!ar_has_p) { memcpy(st->ar_p, st->xb, (size_t)d * sizeof(float)); ar_has_p = 1; }
            else { avx2_residual_add(st->ar_p, st->xb, d); }
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_ffn, d, c->rms_eps);
        } else {
            avx2_residual_add(st->x, st->xb, d);
        }

        /* FFN (dense or Fine-Grained Sparse MoE) */
        avx2_rmsnorm(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
        if (L->is_moe) {
            float* dst = use_ar ? st->ar_p : st->x;
            if (L->w1.rows > 0) {
                int32_t ff = L->w1.rows;
                if (c->arch_flags & SIL_FLAG_SILU) {
                    avx2_prepare_input_scratch(st, &L->w1, st->xb);
                    st->task_w = &L->w1; st->task_pw = P ? &P->w1 : NULL; st->task_x = st->xb; st->task_y = st->hb;
                    avx2_dispatch_parallel(st, TASK_GEMV);
                    st->task_w = &L->w3; st->task_pw = P ? &P->w3 : NULL; st->task_y = st->hb2;
                    avx2_dispatch_parallel(st, TASK_GEMV);
                    sil_layer_silu_mul_inplace(st->hb, st->hb2, ff);
                } else {
                    avx2_run_gemv(st, &L->w1, P ? &P->w1 : NULL, st->xb, st->hb);
                    if (L->w3.quant_type == SIL_QUANT_T158 && !st->fast_vnni) avx2_build_t158_lut_f32(st->xb, d, st->t158_lut);
                    for (int i = 0; i < st->num_threads; i++) st->worker_zeros[i] = 0;
                    st->task_layer = l; st->task_w = &L->w3; st->task_pw = P ? &P->w3 : NULL;
                    avx2_dispatch_parallel(st, TASK_FFN_RELU2_W3);
                    uint64_t zeros = 0;
                    for (int i = 0; i < st->num_threads; i++) zeros += st->worker_zeros[i];
                    st->ffn_zero_count += zeros;
                    st->ffn_total_count += (uint64_t)ff;
                }
                if (c->use_subln && L->rms_sub_ffn) avx2_rmsnorm(st->hb, st->hb, L->rms_sub_ffn, ff, c->rms_eps);
                avx2_run_gemv(st, &L->w2, P ? &P->w2 : NULL, st->hb, st->moe_tmp);
                avx2_residual_add(dst, st->moe_tmp, d);
            }
            const SilMoeObserver* obs = st->moe_obs;
            int32_t top_idx[SIL_MOE_MAX_TOPK];
            float top_w[SIL_MOE_MAX_TOPK];
            sil_layer_moe_route(st->xb, L->router_w, L->router_bias, d, m->moe.n_experts, m->moe.top_k, top_idx, top_w);
            SilMoeRouteInfo info;
            if (obs && obs->on_route) {
                memset(&info, 0, sizeof(info));
                info.layer = l;
                info.n_experts = m->moe.n_experts;
                info.top_k = m->moe.top_k;
                info.token_id = token;
                info.pos = pos;
                info.router_entropy = sil_layer_moe_router_entropy(st->xb, L->router_w, d, m->moe.n_experts);
            }
            for (int32_t j = 0; j < m->moe.top_k; j++) {
                int32_t e = top_idx[j];
                float w = top_w[j];
                if (obs && obs->on_route) {
                    info.top_idx[j] = e;
                    info.top_w[j] = w;
                }
                if (obs && obs->ko_layer == l && obs->ko_expert == e) {
                    continue;
                }
                const SilMatrix* ew1 = &L->exp_w1[e];
                const SilMatrix* ew3 = &L->exp_w3[e];
                const SilMatrix* ew2 = &L->exp_w2[e];
                const T158Packed32* pw1 = (P && P->ew1) ? &P->ew1[e] : NULL;
                const T158Packed32* pw3 = (P && P->ew3) ? &P->ew3[e] : NULL;
                const T158Packed32* pw2 = (P && P->ew2) ? &P->ew2[e] : NULL;
                int32_t ff = ew1->rows;
                uint64_t zeros = 0;
                if (c->arch_flags & SIL_FLAG_SILU) {
                    avx2_prepare_input_scratch(st, ew1, st->xb);
                    st->task_w = ew1; st->task_pw = pw1; st->task_x = st->xb; st->task_y = st->hb;
                    avx2_dispatch_parallel(st, TASK_GEMV);
                    st->task_w = ew3; st->task_pw = pw3; st->task_y = st->hb2;
                    avx2_dispatch_parallel(st, TASK_GEMV);
                    sil_layer_silu_mul_inplace(st->hb, st->hb2, ff);
                } else {
                    avx2_run_gemv(st, ew1, pw1, st->xb, st->hb);
                    if (ew3->quant_type == SIL_QUANT_T158 && !st->fast_vnni) avx2_build_t158_lut_f32(st->xb, d, st->t158_lut);
                    for (int i = 0; i < st->num_threads; i++) st->worker_zeros[i] = 0;
                    st->task_layer = l; st->task_w = ew3; st->task_pw = pw3;
                    avx2_dispatch_parallel(st, TASK_FFN_RELU2_W3);
                    for (int i = 0; i < st->num_threads; i++) zeros += st->worker_zeros[i];
                    st->ffn_zero_count += zeros;
                    st->ffn_total_count += (uint64_t)ff;
                }
                avx2_run_gemv(st, ew2, pw2, st->hb, st->moe_tmp);
                for (int32_t i = 0; i < d; i++) dst[i] += w * st->moe_tmp[i];
                if (obs && obs->on_route) {
                    double nsq = 0.0;
                    for (int32_t i = 0; i < d; i++) nsq += (double)st->moe_tmp[i] * (double)st->moe_tmp[i];
                    float l2 = (float)sqrt(nsq);
                    info.out_l2[j] = l2;
                    info.active_frac[j] = (c->arch_flags & SIL_FLAG_SILU)
                        ? 1.0f
                        : ((float)(ff > (int32_t)zeros ? (ff - (int32_t)zeros) : 0) / (float)(ff > 0 ? ff : 1));
                    if (st->moe_obs_prev) {
                        if (j == 0) {
                            memcpy(st->moe_obs_prev, st->moe_tmp, (size_t)d * sizeof(float));
                        } else if (j == 1) {
                            double dot = 0.0;
                            for (int32_t i = 0; i < d; i++) dot += (double)st->moe_obs_prev[i] * (double)st->moe_tmp[i];
                            info.top2_cos = (float)(dot / ((double)info.out_l2[0] * (double)l2 + 1e-12));
                        }
                    }
                }
            }
            if (obs && obs->on_route) obs->on_route(&info, obs->user);
            if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == c->n_layers - 1))) {
                memcpy(st->ar_pool + (size_t)ar_n_comp * d, st->ar_p, (size_t)d * sizeof(float));
                ar_n_comp++;
                ar_has_p = 0;
            }
            continue;
        }
        if (c->arch_flags & SIL_FLAG_SILU) {
            avx2_prepare_input_scratch(st, &L->w1, st->xb);
            st->task_w = &L->w1; st->task_pw = P ? &P->w1 : NULL; st->task_x = st->xb; st->task_y = st->hb;
            avx2_dispatch_parallel(st, TASK_GEMV);
            st->task_w = &L->w3; st->task_pw = P ? &P->w3 : NULL; st->task_y = st->hb2;
            avx2_dispatch_parallel(st, TASK_GEMV);
            sil_layer_silu_mul_inplace(st->hb, st->hb2, c->d_ff);
            if (c->use_subln) avx2_rmsnorm(st->hb, st->hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
            avx2_run_gemv(st, &L->w2, P ? &P->w2 : NULL, st->hb, st->xb);
        } else {
            avx2_run_gemv(st, &L->w1, P ? &P->w1 : NULL, st->xb, st->hb);
            if (L->w3.quant_type == SIL_QUANT_T158 && !st->fast_vnni) {
                avx2_build_t158_lut_f32(st->xb, d, st->t158_lut);
            }
            for (int i = 0; i < st->num_threads; i++) st->worker_zeros[i] = 0;
            st->task_layer = l;
            st->task_w = &L->w3;
            st->task_pw = P ? &P->w3 : NULL;
            avx2_dispatch_parallel(st, TASK_FFN_RELU2_W3);
            uint64_t zeros = 0;
            for (int i = 0; i < st->num_threads; i++) zeros += st->worker_zeros[i];
            st->ffn_zero_count += zeros;
            st->ffn_total_count += (uint64_t)c->d_ff;

            if (c->use_subln) avx2_rmsnorm(st->hb, st->hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);

            int32_t na = 0;
            for (int32_t i = 0; i < c->d_ff; i++) {
                if (st->hb[i] != 0.0f) st->active_idx[na++] = i;
            }
            if (!st->fast_vnni && P && P->w2_col.col_major && na * 5 <= c->d_ff * 2) {
                avx2_gemv_t158_sparse_col(&P->w2_col, st->hb, st->active_idx, na, st->xb);
            } else {
                avx2_run_gemv(st, &L->w2, P ? &P->w2 : NULL, st->hb, st->xb);
            }
        }
        if (use_ar) {
            avx2_residual_add(st->ar_p, st->xb, d);
            if (((l + 1) % ar_s_blk == 0) || (l == c->n_layers - 1)) {
                memcpy(st->ar_pool + (size_t)ar_n_comp * d, st->ar_p, (size_t)d * sizeof(float));
                ar_n_comp++;
                ar_has_p = 0;
            }
        } else {
            avx2_residual_add(st->x, st->xb, d);
        }
    }

    if (skip_lm_head) return 0;
    if (use_ar) {
        float* srcs[SIL_ATTNRES_MAX_SRC];
        for (int32_t k = 0; k < ar_n_comp; k++) srcs[k] = st->ar_pool + (size_t)k * d;
        sil_layer_attnres_forward(st->x, srcs, ar_n_comp, m->attnres_final, d, c->rms_eps);
    }
    avx2_rmsnorm(st->xb, st->x, m->rms_final, d, c->rms_eps);
    avx2_run_gemv(st, &m->lm_head, st->lm_head_pack.data ? &st->lm_head_pack : NULL, st->xb, st->logits);
    return sil_layer_softcap_and_argmax(st->logits, c->vocab_size, c->arch_flags, out_logits);
}

int32_t avx2_forward_token(SilAvx2State* st, int32_t token, int32_t pos, float* out_logits) {
    return avx2_forward_token_internal(st, token, pos, out_logits, 0);
}

int avx2_prefill_tokens(SilAvx2State* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!st || !tokens || n_tokens <= 0) return 0;
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    if (start_pos < 0 || start_pos + n_tokens > c->max_seq_len) return -1;
    int32_t d = c->d_model;
    int32_t q_dim = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t half_hd = c->head_dim / 2;

    int i = 0;
    if (c->arch_flags & SIL_FLAG_MOE) {
        for (; i < n_tokens; i++) {
            avx2_forward_token_internal(st, tokens[i], start_pos + i, NULL, 1);
        }
        return 0;
    }
    int use_ar = (c->arch_flags & SIL_FLAG_ATTNRES) != 0;
    int32_t ar_s_blk = sil_attnres_block_size(c->n_layers);
    while (i + AVX2_PREFILL_K <= n_tokens) {
        int K = AVX2_PREFILL_K;
        int32_t ar_n_comp = 0, ar_has_p = 0;
        for (int kk = 0; kk < K; kk++) {
            int32_t tok = tokens[i + kk];
            if (tok < 0 || tok >= c->vocab_size) tok = 0;
            memcpy(st->px + (size_t)kk * d, m->token_emb + (size_t)tok * d, (size_t)d * sizeof(float));
        }
        if (use_ar) {
            memcpy(st->par_pool, st->px, (size_t)K * (size_t)d * sizeof(float));
            ar_n_comp = 1;
            ar_has_p = 0;
        }
        for (int32_t l = 0; l < c->n_layers; l++) {
            const SilLayer* L = &m->layers[l];
            for (int kk = 0; kk < K; kk++) {
                if (use_ar) {
                    float* srcs[SIL_ATTNRES_MAX_SRC];
                    int32_t ns = 0;
                    for (int32_t s = 0; s < ar_n_comp; s++) srcs[ns++] = st->par_pool + ((size_t)s * (size_t)K + (size_t)kk) * d;
                    if (ar_has_p) srcs[ns++] = st->par_p + (size_t)kk * d;
                    sil_layer_attnres_forward(st->px + (size_t)kk * d, srcs, ns, L->attnres_att, d, c->rms_eps);
                }
                avx2_rmsnorm(st->pxb + (size_t)kk * d, st->px + (size_t)kk * d, L->rms_att, d, c->rms_eps);
            }
            if (L->wq.quant_type == SIL_QUANT_T158) {
                size_t lstr = (size_t)(L->wq.padded_cols / 5) * 256u;
                for (int kk = 0; kk < K; kk++) {
                    avx2_build_t158_lut_f32(st->pxb + (size_t)kk * d, d, st->t158_lut_k + (size_t)kk * lstr);
                }
            }
            st->task_k = K;
            st->task_x = st->pxb; st->task_stride_x = d;
            st->task_w = &L->wq; st->task_y = st->pq; st->task_stride_y = q_dim;
            avx2_dispatch_parallel(st, TASK_GEMM_K);
            st->task_w = &L->wk; st->task_y = st->pk; st->task_stride_y = kv_dim;
            avx2_dispatch_parallel(st, TASK_GEMM_K);
            st->task_w = &L->wv; st->task_y = st->pv; st->task_stride_y = kv_dim;
            avx2_dispatch_parallel(st, TASK_GEMM_K);

            for (int kk = 0; kk < K; kk++) {
                int32_t p = start_pos + i + kk;
                const float* rcos = st->rope_cos + (size_t)p * half_hd;
                const float* rsin = st->rope_sin + (size_t)p * half_hd;
                float* qk = st->pq + (size_t)kk * q_dim;
                float* kk_p = st->pk + (size_t)kk * kv_dim;
                float* vk_p = st->pv + (size_t)kk * kv_dim;
                sil_layer_rope_apply(qk, c->n_heads, c->head_dim, rcos, rsin);
                sil_layer_rope_apply(kk_p, c->n_kv_heads, c->head_dim, rcos, rsin);
                if (c->arch_flags & SIL_FLAG_QKNORM) {
                    sil_layer_qknorm_apply(qk, c->n_heads, c->head_dim, c->rms_eps);
                    sil_layer_qknorm_apply(kk_p, c->n_kv_heads, c->head_dim, c->rms_eps);
                }
                if (c->arch_flags & SIL_FLAG_VRES) {
                    sil_layer_vres_apply(vk_p, st->pv0 + (size_t)kk * kv_dim, kv_dim, l);
                }
                avx2_kv_store(st, l, p, kk_p, vk_p);
                memcpy(st->q, qk, (size_t)q_dim * sizeof(float));
                st->task_layer = l;
                st->task_pos = p;
                avx2_dispatch_parallel(st, TASK_ATTN);
                if (c->use_subln) avx2_rmsnorm(st->xb2, st->xb2, L->rms_sub_att, q_dim, c->rms_eps);
                memcpy(st->pxb2 + (size_t)kk * q_dim, st->xb2, (size_t)q_dim * sizeof(float));
            }

            if (L->wo.quant_type == SIL_QUANT_T158) {
                size_t lstr = (size_t)(L->wo.padded_cols / 5) * 256u;
                for (int kk = 0; kk < K; kk++) {
                    avx2_build_t158_lut_f32(st->pxb2 + (size_t)kk * q_dim, q_dim, st->t158_lut_k + (size_t)kk * lstr);
                }
            }
            st->task_k = K;
            st->task_w = &L->wo; st->task_x = st->pxb2; st->task_stride_x = q_dim;
            st->task_y = st->pxb; st->task_stride_y = d;
            avx2_dispatch_parallel(st, TASK_GEMM_K);
            for (int kk = 0; kk < K; kk++) {
                if (use_ar) {
                    if (!ar_has_p) memcpy(st->par_p + (size_t)kk * d, st->pxb + (size_t)kk * d, (size_t)d * sizeof(float));
                    else avx2_residual_add(st->par_p + (size_t)kk * d, st->pxb + (size_t)kk * d, d);
                } else {
                    avx2_residual_add(st->px + (size_t)kk * d, st->pxb + (size_t)kk * d, d);
                }
            }
            if (use_ar) ar_has_p = 1;
            for (int kk = 0; kk < K; kk++) {
                if (use_ar) {
                    float* srcs[SIL_ATTNRES_MAX_SRC];
                    int32_t ns = 0;
                    for (int32_t s = 0; s < ar_n_comp; s++) srcs[ns++] = st->par_pool + ((size_t)s * (size_t)K + (size_t)kk) * d;
                    srcs[ns++] = st->par_p + (size_t)kk * d;
                    sil_layer_attnres_forward(st->px + (size_t)kk * d, srcs, ns, L->attnres_ffn, d, c->rms_eps);
                }
                avx2_rmsnorm(st->pxb + (size_t)kk * d, st->px + (size_t)kk * d, L->rms_ffn, d, c->rms_eps);
            }
            if (L->w1.quant_type == SIL_QUANT_T158) {
                size_t lstr = (size_t)(L->w1.padded_cols / 5) * 256u;
                for (int kk = 0; kk < K; kk++) {
                    avx2_build_t158_lut_f32(st->pxb + (size_t)kk * d, d, st->t158_lut_k + (size_t)kk * lstr);
                }
            }
            st->task_x = st->pxb; st->task_stride_x = d;
            st->task_w = &L->w1; st->task_y = st->phb; st->task_stride_y = c->d_ff;
            avx2_dispatch_parallel(st, TASK_GEMM_K);
            st->task_w = &L->w3; st->task_y = st->phb2; st->task_stride_y = c->d_ff;
            avx2_dispatch_parallel(st, TASK_GEMM_K);
            for (int kk = 0; kk < K; kk++) {
                float* g = st->phb + (size_t)kk * c->d_ff;
                float* u = st->phb2 + (size_t)kk * c->d_ff;
                if (c->arch_flags & SIL_FLAG_SILU) {
                    sil_layer_silu_mul_inplace(g, u, c->d_ff);
                } else {
                    for (int32_t j = 0; j < c->d_ff; j++) {
                        float v = g[j];
                        g[j] = (v > 0.0f) ? (v * v * u[j]) : 0.0f;
                    }
                }
                if (c->use_subln) avx2_rmsnorm(g, g, L->rms_sub_ffn, c->d_ff, c->rms_eps);
            }
            if (L->w2.quant_type == SIL_QUANT_T158) {
                size_t lstr = (size_t)(L->w2.padded_cols / 5) * 256u;
                for (int kk = 0; kk < K; kk++) {
                    avx2_build_t158_lut_f32(st->phb + (size_t)kk * c->d_ff, c->d_ff, st->t158_lut_k + (size_t)kk * lstr);
                }
            }
            st->task_x = st->phb; st->task_stride_x = c->d_ff;
            st->task_w = &L->w2; st->task_y = st->pxb; st->task_stride_y = d;
            avx2_dispatch_parallel(st, TASK_GEMM_K);
            for (int kk = 0; kk < K; kk++) {
                if (use_ar) {
                    avx2_residual_add(st->par_p + (size_t)kk * d, st->pxb + (size_t)kk * d, d);
                } else {
                    avx2_residual_add(st->px + (size_t)kk * d, st->pxb + (size_t)kk * d, d);
                }
            }
            if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == c->n_layers - 1))) {
                memcpy(st->par_pool + (size_t)ar_n_comp * (size_t)K * (size_t)d, st->par_p, (size_t)K * (size_t)d * sizeof(float));
                ar_n_comp++;
                ar_has_p = 0;
            }
        }
        i += K;
    }
    for (; i < n_tokens; i++) {
        avx2_forward_token_internal(st, tokens[i], start_pos + i, NULL, 1);
    }
    return 0;
}


#endif /* SIL_HAVE_X86_AVX2 */
