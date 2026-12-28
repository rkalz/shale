#include "backends/cpu/cpu_avx1_internal.h"

#if SIL_HAVE_X86_AVX1

void cpu_avx1_attn_kv(SilCpuState* st, int32_t l, int32_t pos,
                             float* q, float* k, float* v, float* xb2,
                             const float* rcos, const float* rsin, float inv_sqrt_hd) {
    const SilConfig* c = &st->m->cfg;
    int32_t kv_dim  = c->n_kv_heads * c->head_dim;
    int32_t kv_mul  = c->n_heads / c->n_kv_heads;
    int32_t hd      = c->head_dim;

    rope_apply_avx1(q, c->n_heads, hd, rcos, rsin);
    rope_apply_avx1(k, c->n_kv_heads, hd, rcos, rsin);
    if (c->arch_flags & SIL_FLAG_QKNORM) {
        sil_layer_qknorm_apply(q, c->n_heads, hd, c->rms_eps);
        sil_layer_qknorm_apply(k, c->n_kv_heads, hd, c->rms_eps);
    }
    if (c->arch_flags & SIL_FLAG_VRES) {
        sil_layer_vres_apply(v, st->v0_cur, kv_dim, l);
    }

    size_t layer_off = (size_t)l * c->max_seq_len * kv_dim;
    size_t slot_off  = layer_off + (size_t)pos * kv_dim;
    if (st->kv_type == SIL_KV_FP16) {
        uint16_t* kd = st->k_cache_f16 + slot_off;
        uint16_t* vd = st->v_cache_f16 + slot_off;
        int32_t i = 0;
        for (; i + 7 < kv_dim; i += 8) {
            _mm_storeu_si128((__m128i*)(kd + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + i), _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128((__m128i*)(vd + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), _MM_FROUND_TO_NEAREST_INT));
        }
        for (; i < kv_dim; i++) {
            kd[i] = sil_fp32_to_fp16(k[i]);
            vd[i] = sil_fp32_to_fp16(v[i]);
        }
    } else if (st->kv_type == SIL_KV_INT8) {
        size_t s_off = ((size_t)l * c->max_seq_len + pos) * c->n_kv_heads;
        sil_layer_kv_quant_i8(k, c->n_kv_heads, hd, st->k_cache_i8 + slot_off, st->k_scales + s_off);
        sil_layer_kv_quant_i8(v, c->n_kv_heads, hd, st->v_cache_i8 + slot_off, st->v_scales + s_off);
    } else {
        memcpy(st->k_cache + slot_off, k, (size_t)kv_dim * sizeof(float));
        memcpy(st->v_cache + slot_off, v, (size_t)kv_dim * sizeof(float));
    }

    for (int32_t h = 0; h < c->n_heads; h++) {
        const float* qh = q + h * hd;
        int32_t kvh = h / kv_mul;
        float* ah = st->att + h * c->max_seq_len;
        float max_s = -1e30f;
        if (st->kv_type == SIL_KV_FP32) {
            for (int32_t t = 0; t <= pos; t++) {
                const float* kh = st->k_cache + layer_off + (size_t)t * kv_dim + kvh * hd;
                __m256 acc = _mm256_setzero_ps();
                int32_t i = 0;
                for (; i + 7 < hd; i += 8) {
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(kh + i)));
                }
                float dot = hsum_avx(acc);
                for (; i < hd; i++) dot += qh[i] * kh[i];
                dot *= inv_sqrt_hd;
                ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
        } else if (st->kv_type == SIL_KV_FP16) {
            for (int32_t t = 0; t <= pos; t++) {
                const uint16_t* kh = st->k_cache_f16 + layer_off + (size_t)t * kv_dim + kvh * hd;
                __m256 acc = _mm256_setzero_ps();
                int32_t i = 0;
                for (; i + 7 < hd; i += 8) {
                    __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(kh + i)));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(qh + i), vk));
                }
                float dot = hsum_avx(acc);
                for (; i < hd; i++) dot += qh[i] * sil_fp16_to_fp32(kh[i]);
                dot *= inv_sqrt_hd;
                ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
        } else {
            for (int32_t t = 0; t <= pos; t++) {
                const int8_t* kh = st->k_cache_i8 + layer_off + (size_t)t * kv_dim + kvh * hd;
                float ks = st->k_scales[((size_t)l * c->max_seq_len + t) * c->n_kv_heads + kvh];
                __m128 acc4 = _mm_setzero_ps();
                int32_t i = 0;
                for (; i + 3 < hd; i += 4) {
                    int32_t packed;
                    memcpy(&packed, kh + i, sizeof(int32_t));
                    __m128 vf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(packed)));
                    acc4 = _mm_add_ps(acc4, _mm_mul_ps(_mm_loadu_ps(qh + i), vf));
                }
                acc4 = _mm_hadd_ps(acc4, acc4);
                acc4 = _mm_hadd_ps(acc4, acc4);
                float dot = _mm_cvtss_f32(acc4);
                for (; i < hd; i++) dot += qh[i] * (float)kh[i];
                dot *= ks * inv_sqrt_hd;
                ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
        }
        sil_layer_softmax_inplace(ah, pos + 1, max_s);

        float* oh = xb2 + h * hd;
        memset(oh, 0, (size_t)hd * sizeof(float));
        if (st->kv_type == SIL_KV_FP32) {
            for (int32_t t = 0; t <= pos; t++) {
                const float* vh = st->v_cache + layer_off + (size_t)t * kv_dim + kvh * hd;
                float a = ah[t];
                __m256 va = _mm256_set1_ps(a);
                int32_t i = 0;
                for (; i + 7 < hd; i += 8) {
                    __m256 ov = _mm256_loadu_ps(oh + i);
                    ov = _mm256_add_ps(ov, _mm256_mul_ps(va, _mm256_loadu_ps(vh + i)));
                    _mm256_storeu_ps(oh + i, ov);
                }
                for (; i < hd; i++) oh[i] += a * vh[i];
            }
        } else if (st->kv_type == SIL_KV_FP16) {
            for (int32_t t = 0; t <= pos; t++) {
                const uint16_t* vh = st->v_cache_f16 + layer_off + (size_t)t * kv_dim + kvh * hd;
                float a = ah[t];
                __m256 va = _mm256_set1_ps(a);
                int32_t i = 0;
                for (; i + 7 < hd; i += 8) {
                    __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(vh + i)));
                    __m256 ov = _mm256_loadu_ps(oh + i);
                    ov = _mm256_add_ps(ov, _mm256_mul_ps(va, vv));
                    _mm256_storeu_ps(oh + i, ov);
                }
                for (; i < hd; i++) oh[i] += a * sil_fp16_to_fp32(vh[i]);
            }
        } else {
            for (int32_t t = 0; t <= pos; t++) {
                const int8_t* vh = st->v_cache_i8 + layer_off + (size_t)t * kv_dim + kvh * hd;
                float av = ah[t] * st->v_scales[((size_t)l * c->max_seq_len + t) * c->n_kv_heads + kvh];
                __m128 vav = _mm_set1_ps(av);
                int32_t i = 0;
                for (; i + 3 < hd; i += 4) {
                    int32_t packed;
                    memcpy(&packed, vh + i, sizeof(int32_t));
                    __m128 vf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(packed)));
                    __m128 ov = _mm_loadu_ps(oh + i);
                    _mm_storeu_ps(oh + i, _mm_add_ps(ov, _mm_mul_ps(vav, vf)));
                }
                for (; i < hd; i++) oh[i] += av * (float)vh[i];
            }
        }
    }
    _mm256_zeroupper();
}

static void cpu_avx1_ffn_expert(SilCpuState* st, const SilMatrix* w1, const SilMatrix* w3, const SilMatrix* w2,
                                const float* x_norm, float* out_buf) {
    const SilConfig* c = &st->m->cfg;
    int32_t d = c->d_model;
    int32_t ff = w1->rows;
    if (c->arch_flags & SIL_FLAG_SILU) {
        if (w1->quant_type == SIL_QUANT_T158) {
            cpu_avx1_build_t158_lut_parallel(st, x_norm, d);
            CpuGemvCtx cw1 = { w1, x_norm, st->t158_lut, NULL, st->hb };
            CpuGemvCtx cw3 = { w3, x_norm, st->t158_lut, NULL, st->hb2 };
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_worker, &cw1);
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_worker, &cw3);
        } else {
            cpu_gemv(st, w1, x_norm, st->hb);
            cpu_gemv(st, w3, x_norm, st->hb2);
        }
        sil_layer_silu_mul_inplace(st->hb, st->hb2, ff);
    } else {
        cpu_gemv(st, w1, x_norm, st->hb);
        uint64_t zeros = 0;
        for (int32_t i = 0; i < ff; i++) if (st->hb[i] <= 0.0f) zeros++;
        st->ffn_zero_count += zeros;
        st->ffn_total_count += (uint64_t)ff;
        CpuGemvCtx cf = { w3, x_norm, st->t158_lut, st->hb, st->hb };
        if (w3->quant_type == SIL_QUANT_T158) cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_sparse_glu_worker, &cf);
        else if (w3->quant_type == SIL_QUANT_Q4_0) cpu_avx1_parallel_for(st, cpu_avx1_gemv_q4_0_sparse_glu_worker, &cf);
        else cpu_avx1_parallel_for(st, cpu_avx1_gemv_fp32_sparse_glu_worker, &cf);
    }
    cpu_gemv(st, w2, st->hb, out_buf);
}

void cpu_avx1_ffn_moe(SilCpuState* st, const SilLayer* L, float* res_dst) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    cpu_avx1_rmsnorm(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
    if (L->w1.rows > 0) {
        cpu_avx1_ffn_expert(st, &L->w1, &L->w3, &L->w2, st->xb, st->moe_tmp);
        residual_add_avx1(res_dst, st->moe_tmp, d);
    }
    int32_t top_idx[SIL_MOE_MAX_TOPK];
    float top_w[SIL_MOE_MAX_TOPK];
    sil_layer_moe_route(st->xb, L->router_w, L->router_bias, d, m->moe.n_experts, m->moe.top_k, top_idx, top_w);
    for (int32_t j = 0; j < m->moe.top_k; j++) {
        int32_t e = top_idx[j];
        float w = top_w[j];
        cpu_avx1_ffn_expert(st, &L->exp_w1[e], &L->exp_w3[e], &L->exp_w2[e], st->xb, st->moe_tmp);
        for (int32_t i = 0; i < d; i++) res_dst[i] += w * st->moe_tmp[i];
    }
}

/* Shale-bespoke FFN: ReLU^2 gate-driven W3 zero-skipping + dual-side sparse W2^T + SubLN */
void cpu_avx1_ffn_sparse_relu2(SilCpuState* st, int32_t l, const SilLayer* L, float* res_dst) {
    if (L->is_moe) { cpu_avx1_ffn_moe(st, L, res_dst); return; }
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    cpu_avx1_rmsnorm(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
    if (st->fast_int8 && st->p_layers && L->w1.quant_type == SIL_QUANT_T158) {
        cpu_avx1_build_t158_int8_lut(st->xb, d, st->t158_lut_u8, st->t158_act_scales);
        CpuInt8GemvCtx cw1 = { &st->p_layers[l * 7 + 4], L->w1.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->hb };
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &cw1);
    } else {
        cpu_gemv(st, &L->w1, st->xb, st->hb);
    }

    uint64_t zeros = 0;
    for (int32_t i = 0; i < c->d_ff; i++) {
        if (st->hb[i] <= 0.0f) zeros++;
    }
    st->ffn_zero_count += zeros;
    st->ffn_total_count += (uint64_t)c->d_ff;

    CpuGemvCtx cf = { &L->w3, st->xb, st->t158_lut, st->hb, st->hb };
    if (st->fast_int8 && st->p_layers && L->w3.quant_type == SIL_QUANT_T158) {
        CpuInt8GemvCtx cw3 = { &st->p_layers[l * 7 + 5], L->w3.scales, st->t158_lut_u8, st->t158_act_scales, st->hb, st->hb };
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_sparse_glu_worker, &cw3);
    } else if (L->w3.quant_type == SIL_QUANT_T158) {
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_sparse_glu_worker, &cf); /* reuses W1's t158_lut! */
    } else if (L->w3.quant_type == SIL_QUANT_Q4_0) {
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_q4_0_sparse_glu_worker, &cf);
    } else {
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_fp32_sparse_glu_worker, &cf);
    }

    if (c->use_subln) cpu_avx1_rmsnorm(st->hb, st->hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
    if (L->w2.quant_type == SIL_QUANT_T158 && st->w2_col_t158 && st->w2_col_t158[l]) {
        int32_t na = 0;
        for (int32_t i = 0; i < c->d_ff; i++) {
            float hv = st->hb[i];
            if (hv != 0.0f) {
                st->nz_idx[na] = i;
                st->nz_val[na] = hv;
                na++;
            }
        }
        if (na == 0) {
            return;
        }
        if (na * 5 <= c->d_ff * 2) {
            CpuW2SparseCtx w2c = { st->w2_col_t158[l], L->w2.scales, st->nz_idx, st->nz_val, res_dst, d, st->w2_col_stride, na };
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_w2_sparse_col_t158_worker, &w2c);
            return;
        }
        if (st->fast_int8 && st->p_layers) {
            cpu_avx1_build_t158_int8_lut(st->hb, c->d_ff, st->t158_lut_u8, st->t158_act_scales);
            CpuInt8GemvCtx cw2 = { &st->p_layers[l * 7 + 6], L->w2.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->xb };
            cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &cw2);
            residual_add_avx1(res_dst, st->xb, d);
            return;
        }
    }
    cpu_gemv(st, &L->w2, st->hb, st->xb);
    residual_add_avx1(res_dst, st->xb, d);
}

/* External-model compatibility FFN: standard dense SiLU SwiGLU + W2 residual */
void cpu_avx1_ffn_compat_silu(SilCpuState* st, int32_t l, const SilLayer* L, float* res_dst) {
    if (L->is_moe) { cpu_avx1_ffn_moe(st, L, res_dst); return; }
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    cpu_avx1_rmsnorm(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
    if (st->fast_int8 && st->p_layers && L->w1.quant_type == SIL_QUANT_T158) {
        cpu_avx1_build_t158_int8_lut(st->xb, d, st->t158_lut_u8, st->t158_act_scales);
        CpuInt8GemvCtx cw1 = { &st->p_layers[l * 7 + 4], L->w1.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->hb };
        CpuInt8GemvCtx cw3 = { &st->p_layers[l * 7 + 5], L->w3.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->hb2 };
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &cw1);
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &cw3);
    } else if (L->w1.quant_type == SIL_QUANT_T158) {
        cpu_avx1_build_t158_lut_parallel(st, st->xb, d);
        CpuGemvCtx cw1 = { &L->w1, st->xb, st->t158_lut, NULL, st->hb };
        CpuGemvCtx cw3 = { &L->w3, st->xb, st->t158_lut, NULL, st->hb2 };
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_worker, &cw1);
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_worker, &cw3);
    } else {
        cpu_gemv(st, &L->w1, st->xb, st->hb);
        cpu_gemv(st, &L->w3, st->xb, st->hb2);
    }
    sil_layer_silu_mul_inplace(st->hb, st->hb2, c->d_ff);
    if (c->use_subln) cpu_avx1_rmsnorm(st->hb, st->hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
    if (st->fast_int8 && st->p_layers && L->w2.quant_type == SIL_QUANT_T158) {
        cpu_avx1_build_t158_int8_lut(st->hb, c->d_ff, st->t158_lut_u8, st->t158_act_scales);
        CpuInt8GemvCtx cw2 = { &st->p_layers[l * 7 + 6], L->w2.scales, st->t158_lut_u8, st->t158_act_scales, NULL, st->xb };
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_int8_worker, &cw2);
    } else {
        cpu_gemv(st, &L->w2, st->hb, st->xb);
    }
    residual_add_avx1(res_dst, st->xb, d);
}


#endif /* SIL_HAVE_X86_AVX1 */
