#include "backends/cpu/cpu_avx1_internal.h"

#if SIL_HAVE_X86_AVX1

static int32_t cpu_forward_token_internal(SilCpuState* st, int32_t token, int32_t pos, float* out_logits, int skip_lm_head) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    int32_t hd = c->head_dim;
    int32_t half_hd = hd / 2;

    if (token < 0 || token >= c->vocab_size) token = 0;
    memcpy(st->x, m->token_emb + (size_t)token * d, (size_t)d * sizeof(float));

    const float* rcos = st->rope_cos + (size_t)pos * half_hd;
    const float* rsin = st->rope_sin + (size_t)pos * half_hd;
    float inv_sqrt_hd = 1.0f / sqrtf((float)c->head_dim);
    int use_ar = (c->arch_flags & SIL_FLAG_ATTNRES) != 0;
    int32_t ar_n_comp = 0, ar_has_p = 0, ar_s_blk = sil_attnres_block_size(c->n_layers);
    if (use_ar) {
        memcpy(st->ar_pool, st->x, (size_t)d * sizeof(float));
        ar_n_comp = 1;
        ar_has_p = 0;
    }

    for (int32_t l = 0; l < c->n_layers; l++) {
        const SilLayer* L = &m->layers[l];
        if (use_ar) {
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            if (ar_has_p) srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_att, d, c->rms_eps);
        }
        cpu_avx1_rmsnorm(st->xb, st->x, L->rms_att, d, c->rms_eps);

        /* Q, K, V projections (T158 shares LUT since xb is identical!) */
        if (st->fast_int8 && st->p_layers && L->wq.quant_type == SIL_QUANT_T158) {
            cpu_avx1_build_t158_int8_lut(st->xb, d, st->t158_lut_u8, st->t158_act_scales);
            CpuInt8GemvCtx c0 = { &st->p_layers[l * 7 + 0], L->wq.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->q };
            CpuInt8GemvCtx c1 = { &st->p_layers[l * 7 + 1], L->wk.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->k };
            CpuInt8GemvCtx c2 = { &st->p_layers[l * 7 + 2], L->wv.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->v };
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &c0);
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &c1);
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &c2);
        } else if (L->wq.quant_type == SIL_QUANT_T158) {
            cpu_avx1_build_t158_lut_parallel(st, st->xb, d);
            CpuGemvCtx c0 = { &L->wq, st->xb, st->t158_lut, NULL, st->q };
            CpuGemvCtx c1 = { &L->wk, st->xb, st->t158_lut, NULL, st->k };
            CpuGemvCtx c2 = { &L->wv, st->xb, st->t158_lut, NULL, st->v };
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_worker, &c0);
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_worker, &c1);
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_worker, &c2);
        } else {
            cpu_gemv(st, &L->wq, st->xb, st->q);
            cpu_gemv(st, &L->wk, st->xb, st->k);
            cpu_gemv(st, &L->wv, st->xb, st->v);
        }

        cpu_avx1_attn_kv(st, l, pos, st->q, st->k, st->v, st->xb2, rcos, rsin, inv_sqrt_hd);

        if (c->use_subln) cpu_avx1_rmsnorm(st->xb2, st->xb2, L->rms_sub_att, c->n_heads * hd, c->rms_eps);
        if (st->fast_int8 && st->p_layers && L->wo.quant_type == SIL_QUANT_T158) {
            cpu_avx1_build_t158_int8_lut(st->xb2, c->n_heads * hd, st->t158_lut_u8, st->t158_act_scales);
            CpuInt8GemvCtx co = { &st->p_layers[l * 7 + 3], L->wo.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->xb };
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &co);
        } else {
            cpu_gemv(st, &L->wo, st->xb2, st->xb);
        }
        if (use_ar) {
            if (!ar_has_p) { memcpy(st->ar_p, st->xb, (size_t)d * sizeof(float)); ar_has_p = 1; }
            else { residual_add_avx1(st->ar_p, st->xb, d); }
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_ffn, d, c->rms_eps);
        } else {
            residual_add_avx1(st->x, st->xb, d);
        }

        if (c->arch_flags & SIL_FLAG_SILU) {
            cpu_avx1_ffn_compat_silu(st, l, L, use_ar ? st->ar_p : st->x);
        } else {
            cpu_avx1_ffn_sparse_relu2(st, l, L, use_ar ? st->ar_p : st->x);
        }
        if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == c->n_layers - 1))) {
            memcpy(st->ar_pool + (size_t)ar_n_comp * d, st->ar_p, (size_t)d * sizeof(float));
            ar_n_comp++;
            ar_has_p = 0;
        }
    }
    if (skip_lm_head) return 0;

    if (use_ar) {
        float* srcs[SIL_ATTNRES_MAX_SRC];
        for (int32_t k = 0; k < ar_n_comp; k++) srcs[k] = st->ar_pool + (size_t)k * d;
        sil_layer_attnres_forward(st->x, srcs, ar_n_comp, m->attnres_final, d, c->rms_eps);
    }
    cpu_avx1_rmsnorm(st->xb, st->x, m->rms_final, d, c->rms_eps);
    if (st->fast_int8 && st->p_layers && m->lm_head.quant_type == SIL_QUANT_T158) {
        cpu_avx1_build_t158_int8_lut(st->xb, d, st->t158_lut_u8, st->t158_act_scales);
        CpuInt8GemvCtx clm = { &st->p_lm_head, m->lm_head.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->logits };
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &clm);
    } else {
        cpu_gemv(st, &m->lm_head, st->xb, st->logits);
    }
    int32_t tok_out = sil_layer_softcap_and_argmax(st->logits, c->vocab_size, c->arch_flags, out_logits);
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(m));
#endif
    return tok_out;
}

int32_t cpu_forward_token(SilCpuState* st, int32_t token, int32_t pos, float* out_logits) {
    return cpu_forward_token_internal(st, token, pos, out_logits, 0);
}

static void cpu_prefill_t158_int8_batch4(SilCpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d       = c->d_model;
    int32_t q_dim   = c->n_heads * c->head_dim;
    int32_t kv_dim  = c->n_kv_heads * c->head_dim;
    int32_t half_hd = c->head_dim / 2;
    int32_t d_ff    = c->d_ff;
    float inv_sqrt_hd = 1.0f / sqrtf((float)c->head_dim);

    int32_t max_in = d;
    if (q_dim > max_in) max_in = q_dim;
    if (d_ff > max_in) max_in = d_ff;
    int32_t max_blocks = ((max_in + 79) / 80);

    float*   x_b[4];
    float*   xb_b[4];
    float*   xb2_b[4];
    float*   hb_b[4];
    float*   q_b[4];
    float*   k_b[4];
    float*   v_b[4];
    float*   v0_b[4];
    uint8_t* lut_rw[4];
    float*   sc_rw[4];
    const uint8_t* lut_ro[4];
    const float*   sc_ro[4];

    for (int t = 0; t < 4; t++) {
        x_b[t]    = (float*)sil_alloc_aligned((size_t)d * sizeof(float));
        xb_b[t]   = (float*)sil_alloc_aligned((size_t)d * sizeof(float));
        xb2_b[t]  = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
        hb_b[t]   = (float*)sil_alloc_aligned((size_t)d_ff * sizeof(float));
        q_b[t]    = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
        k_b[t]    = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
        v_b[t]    = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
        v0_b[t]   = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
        lut_rw[t] = (uint8_t*)sil_alloc_aligned((size_t)max_blocks * 640u);
        sc_rw[t]  = (float*)sil_alloc_aligned((size_t)max_blocks * sizeof(float));
        lut_ro[t] = lut_rw[t];
        sc_ro[t]  = sc_rw[t];
    }

    int idx = 0;
    for (; idx + 3 < n_tokens; idx += 4) {
        int32_t base_pos = start_pos + idx;
        for (int t = 0; t < 4; t++) {
            int32_t tok = tokens[idx + t];
            if (tok < 0 || tok >= c->vocab_size) tok = 0;
            memcpy(x_b[t], m->token_emb + (size_t)tok * d, (size_t)d * sizeof(float));
        }

        for (int32_t l = 0; l < c->n_layers; l++) {
            const SilLayer* L = &m->layers[l];
            for (int t = 0; t < 4; t++) {
                cpu_avx1_rmsnorm(xb_b[t], x_b[t], L->rms_att, d, c->rms_eps);
                cpu_avx1_build_t158_int8_lut(xb_b[t], d, lut_rw[t], sc_rw[t]);
            }

            CpuInt8Batch4Ctx cqkv = { NULL, NULL, { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { NULL, NULL, NULL, NULL }, { NULL, NULL, NULL, NULL } };
            cqkv.pm = &st->p_layers[l * 7 + 0]; cqkv.scales = L->wq.scales;
            for (int t = 0; t < 4; t++) cqkv.y[t] = q_b[t];
            cpu_avx1_parallel_for(st, cpu_avx1_gemm_t158_int8_batch4_worker, &cqkv);

            cqkv.pm = &st->p_layers[l * 7 + 1]; cqkv.scales = L->wk.scales;
            for (int t = 0; t < 4; t++) cqkv.y[t] = k_b[t];
            cpu_avx1_parallel_for(st, cpu_avx1_gemm_t158_int8_batch4_worker, &cqkv);

            cqkv.pm = &st->p_layers[l * 7 + 2]; cqkv.scales = L->wv.scales;
            for (int t = 0; t < 4; t++) cqkv.y[t] = v_b[t];
            cpu_avx1_parallel_for(st, cpu_avx1_gemm_t158_int8_batch4_worker, &cqkv);

            for (int t = 0; t < 4; t++) {
                int32_t pos = base_pos + t;
                const float* rcos = st->rope_cos + (size_t)pos * half_hd;
                const float* rsin = st->rope_sin + (size_t)pos * half_hd;
                if ((c->arch_flags & SIL_FLAG_VRES) && l > 0) {
                    memcpy(st->v0_cur, v0_b[t], (size_t)kv_dim * sizeof(float));
                }
                cpu_avx1_attn_kv(st, l, pos, q_b[t], k_b[t], v_b[t], xb2_b[t], rcos, rsin, inv_sqrt_hd);
                if ((c->arch_flags & SIL_FLAG_VRES) && l == 0) {
                    memcpy(v0_b[t], st->v0_cur, (size_t)kv_dim * sizeof(float));
                }
                if (c->use_subln) cpu_avx1_rmsnorm(xb2_b[t], xb2_b[t], L->rms_sub_att, q_dim, c->rms_eps);
                cpu_avx1_build_t158_int8_lut(xb2_b[t], q_dim, lut_rw[t], sc_rw[t]);
            }

            CpuInt8Batch4Ctx cwo = { &st->p_layers[l * 7 + 3], L->wo.scales,
                                     { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { NULL, NULL, NULL, NULL },
                                     { xb_b[0], xb_b[1], xb_b[2], xb_b[3] } };
            cpu_avx1_parallel_for(st, cpu_avx1_gemm_t158_int8_batch4_worker, &cwo);

            for (int t = 0; t < 4; t++) {
                residual_add_avx1(x_b[t], xb_b[t], d);
                cpu_avx1_rmsnorm(xb_b[t], x_b[t], L->rms_ffn, d, c->rms_eps);
                cpu_avx1_build_t158_int8_lut(xb_b[t], d, lut_rw[t], sc_rw[t]);
            }

            CpuInt8Batch4Ctx cw1 = { &st->p_layers[l * 7 + 4], L->w1.scales,
                                     { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { NULL, NULL, NULL, NULL },
                                     { hb_b[0], hb_b[1], hb_b[2], hb_b[3] } };
            cpu_avx1_parallel_for(st, cpu_avx1_gemm_t158_int8_batch4_worker, &cw1);

            for (int t = 0; t < 4; t++) {
                uint64_t zeros = 0;
                for (int32_t i = 0; i < d_ff; i++) {
                    if (hb_b[t][i] <= 0.0f) zeros++;
                }
                st->ffn_zero_count += zeros;
                st->ffn_total_count += (uint64_t)d_ff;
            }

            CpuInt8Batch4Ctx cw3 = { &st->p_layers[l * 7 + 5], L->w3.scales,
                                     { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { hb_b[0], hb_b[1], hb_b[2], hb_b[3] },
                                     { hb_b[0], hb_b[1], hb_b[2], hb_b[3] } };
            cpu_avx1_parallel_for(st, cpu_avx1_gemm_t158_int8_sparse_glu_batch4_worker, &cw3);

            for (int t = 0; t < 4; t++) {
                if (c->use_subln) cpu_avx1_rmsnorm(hb_b[t], hb_b[t], L->rms_sub_ffn, d_ff, c->rms_eps);
                cpu_avx1_build_t158_int8_lut(hb_b[t], d_ff, lut_rw[t], sc_rw[t]);
            }

            CpuInt8Batch4Ctx cw2 = { &st->p_layers[l * 7 + 6], L->w2.scales,
                                     { lut_ro[0], lut_ro[1], lut_ro[2], lut_ro[3] },
                                     { sc_ro[0], sc_ro[1], sc_ro[2], sc_ro[3] },
                                     { NULL, NULL, NULL, NULL },
                                     { xb_b[0], xb_b[1], xb_b[2], xb_b[3] } };
            cpu_avx1_parallel_for(st, cpu_avx1_gemm_t158_int8_batch4_worker, &cw2);

            for (int t = 0; t < 4; t++) {
                residual_add_avx1(x_b[t], xb_b[t], d);
            }
        }
    }

    for (int t = 0; t < 4; t++) {
        sil_free_aligned(x_b[t]);
        sil_free_aligned(xb_b[t]);
        sil_free_aligned(xb2_b[t]);
        sil_free_aligned(hb_b[t]);
        sil_free_aligned(q_b[t]);
        sil_free_aligned(k_b[t]);
        sil_free_aligned(v_b[t]);
        sil_free_aligned(v0_b[t]);
        sil_free_aligned(lut_rw[t]);
        sil_free_aligned(sc_rw[t]);
    }

    for (; idx < n_tokens; idx++) {
        cpu_forward_token_internal(st, tokens[idx], start_pos + idx, NULL, 1);
    }
}

int cpu_prefill_tokens(SilCpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!st || !tokens || n_tokens <= 0) return 0;
    const SilConfig* c = &st->m->cfg;
    if (start_pos < 0 || start_pos + n_tokens > c->max_seq_len) return -1;
    if (st->fast_int8 && st->p_layers && !(c->arch_flags & (SIL_FLAG_SILU | SIL_FLAG_ATTNRES | SIL_FLAG_MOE)) && n_tokens >= 4 && c->n_layers > 0 &&
        st->m->layers[0].wq.quant_type == SIL_QUANT_T158) {
        cpu_prefill_t158_int8_batch4(st, tokens, n_tokens, start_pos);
        return 0;
    }
    for (int i = 0; i < n_tokens; i++) {
        cpu_forward_token_internal(st, tokens[i], start_pos + i, NULL, 1);
    }
    return 0;
}

#else /* !SIL_HAVE_X86_AVX1: cleanly delegate default CPU calls to portable ISO C99 backend */

SilCpuState* cpu_state_create_opts(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type) {
    return (SilCpuState*)cpu_scalar_create_kv(m, num_threads, fast_int8, kv_type);
}
SilCpuState* cpu_state_create_ex(const SilModel* m, int num_threads, int fast_int8) {
    return (SilCpuState*)cpu_scalar_create(m, num_threads, fast_int8);
}
SilCpuState* cpu_state_create(const SilModel* m, int num_threads) {
    return (SilCpuState*)cpu_scalar_create(m, num_threads, 0);
}
void   cpu_state_free(SilCpuState* st) { cpu_scalar_free((SilScalarState*)st); }
void   cpu_state_reset_kv(SilCpuState* st) { cpu_scalar_reset_kv((SilScalarState*)st); }
int    cpu_state_save_kv(const SilCpuState* st, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    return cpu_scalar_save_kv((const SilScalarState*)st, path, n_tokens, prefix_hash);
}
int    cpu_state_load_kv(SilCpuState* st, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    return cpu_scalar_load_kv((SilScalarState*)st, path, out_n_tokens, out_prefix_hash);
}
int32_t cpu_forward_token(SilCpuState* st, int32_t token, int32_t pos, float* out_logits) {
    return cpu_scalar_forward_token((SilScalarState*)st, token, pos, out_logits);
}
int cpu_prefill_tokens(SilCpuState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    return cpu_scalar_prefill_tokens((SilScalarState*)st, tokens, n_tokens, start_pos);
}
void   cpu_build_t158_lut(const float* x, int32_t cols, float* lut_out) {
    cpu_scalar_build_t158_lut(x, cols, lut_out);
}
void   cpu_gemv(SilCpuState* st, const SilMatrix* w, const float* x, float* y) {
    cpu_scalar_gemv((SilScalarState*)st, w, x, y);
}
double cpu_get_ffn_sparsity(const SilCpuState* st) {
    return cpu_scalar_get_ffn_sparsity((const SilScalarState*)st);
}
#endif
