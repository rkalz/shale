#include "backends/cpu/cpu_scalar_internal.h"


void cpu_scalar_build_t158_lut(const float* x, int32_t cols, float* lut_out) {
    int32_t ng = (cols + 4) / 5;
    for (int32_t g = 0; g < ng; g++) {
        int32_t c = g * 5;
        float x0 = (c + 0 < cols) ? x[c + 0] : 0.0f;
        float x1 = (c + 1 < cols) ? x[c + 1] : 0.0f;
        float x2 = (c + 2 < cols) ? x[c + 2] : 0.0f;
        float x3 = (c + 3 < cols) ? x[c + 3] : 0.0f;
        float x4 = (c + 4 < cols) ? x[c + 4] : 0.0f;
        float* l = lut_out + (size_t)g * 256u;
        int idx = 0;
        for (int t4 = -1; t4 <= 1; t4++) {
            float s4 = t4 * x4;
            for (int t3 = -1; t3 <= 1; t3++) {
                float s3 = s4 + t3 * x3;
                for (int t2 = -1; t2 <= 1; t2++) {
                    float s2 = s3 + t2 * x2;
                    for (int t1 = -1; t1 <= 1; t1++) {
                        float s1 = s2 + t1 * x1;
                        l[idx++] = s1 - x0;
                        l[idx++] = s1;
                        l[idx++] = s1 + x0;
                    }
                }
            }
        }
        while (idx < 256) l[idx++] = 0.0f;
    }
}

void scalar_gemv_row(const SilMatrix* w, const float* x, const float* lut, int32_t r, float* out_val) {
    if (w->quant_type == SIL_QUANT_FP32) {
        const float* row = w->f32 + (size_t)r * w->cols;
        float s = 0.0f;
        for (int32_t c = 0; c < w->cols; c++) s += row[c] * x[c];
        *out_val = s;
    } else if (w->quant_type == SIL_QUANT_FP16) {
        const uint16_t* row = w->f16 + (size_t)r * w->cols;
        float s = 0.0f;
        for (int32_t c = 0; c < w->cols; c++) s += sil_fp16_to_fp32(row[c]) * x[c];
        *out_val = s;
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        int32_t nb = w->padded_cols / 32;
        int32_t row_qb = w->padded_cols / 2;
        const uint8_t* qrow = w->qs + (size_t)r * row_qb;
        const uint16_t* srow = w->scales + (size_t)r * nb;
        float tot = 0.0f;
        for (int32_t b = 0; b < nb; b++) {
            float sc = sil_fp16_to_fp32(srow[b]);
            const uint8_t* qb = qrow + (size_t)b * 16u;
            const float* xb = x + (size_t)b * 32u;
            float bs = 0.0f;
            for (int32_t i = 0; i < 16; i++) {
                uint8_t byte = qb[i];
                int32_t q0 = (int32_t)(byte & 0x0Fu) - 8;
                int32_t q1 = (int32_t)(byte >> 4) - 8;
                bs += (float)q0 * xb[2 * i] + (float)q1 * xb[2 * i + 1];
            }
            tot += bs * sc;
        }
        *out_val = tot;
    } else {
        int32_t ng = w->padded_cols / 5;
        const uint8_t* qrow = w->qs + (size_t)r * ng;
        float sum = 0.0f;
        for (int32_t g = 0; g < ng; g++) {
            sum += lut[(size_t)g * 256u + qrow[g]];
        }
        *out_val = sum * sil_fp16_to_fp32(w->scales[r]);
    }
}

void cpu_scalar_gemv(SilScalarState* st, const SilMatrix* w, const float* x, float* y) {
    if (w->quant_type == SIL_QUANT_T158) {
        cpu_scalar_build_t158_lut(x, w->cols, st->t158_lut);
    }
    for (int32_t r = 0; r < w->rows; r++) {
        scalar_gemv_row(w, x, st->t158_lut, r, &y[r]);
    }
}

static void scalar_ffn_mat_step(SilScalarState* st, const SilMatrix* w1, const SilMatrix* w3, const SilMatrix* w2,
                                const float* rms_sub_ffn, const float* x_norm, float* out_buf,
                                uint64_t* out_zeros, int accum_stats) {
    const SilConfig* c = &st->m->cfg;
    int32_t d = c->d_model;
    int32_t ff = w1->rows;
    uint64_t zeros = 0;
    if (c->arch_flags & SIL_FLAG_SILU) {
        cpu_scalar_gemv(st, w1, x_norm, st->hb);
        cpu_scalar_gemv(st, w3, x_norm, st->hb2);
        sil_layer_silu_mul_inplace(st->hb, st->hb2, ff);
    } else {
        cpu_scalar_gemv(st, w1, x_norm, st->hb);
        if (w3->quant_type == SIL_QUANT_T158) cpu_scalar_build_t158_lut(x_norm, d, st->t158_lut);
        for (int32_t r = 0; r < ff; r++) {
            float g = st->hb[r];
            if (g <= 0.0f) {
                st->hb[r] = 0.0f;
                zeros++;
            } else {
                float u = 0.0f;
                scalar_gemv_row(w3, x_norm, st->t158_lut, r, &u);
                st->hb[r] = (g * g) * u;
            }
        }
        if (accum_stats) {
            st->ffn_zero_count += zeros;
            st->ffn_total_count += (uint64_t)ff;
        }
    }
    if (out_zeros) *out_zeros = zeros;
    if (c->use_subln && rms_sub_ffn) sil_layer_rmsnorm_scalar(st->hb, st->hb, rms_sub_ffn, ff, c->rms_eps);
    cpu_scalar_gemv(st, w2, st->hb, out_buf);
}

/* Shale-bespoke FFN: sparse ReLU^2 gate-driven W3 zero-skipping + SubLN + W2 residual */
void scalar_ffn_shale_sparse_relu2(SilScalarState* st, const SilLayer* L, float* res_dst,
                                          int32_t layer_idx, int32_t token_id, int32_t pos) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    sil_layer_rmsnorm_scalar(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
    if (L->w1.rows > 0) {
        scalar_ffn_mat_step(st, &L->w1, &L->w3, &L->w2, L->rms_sub_ffn, st->xb, st->moe_tmp ? st->moe_tmp : st->xb, NULL, 1);
        sil_layer_residual_add(res_dst, st->moe_tmp ? st->moe_tmp : st->xb, d);
    }
    if (L->is_moe) {
        const SilMoeObserver* obs = st->moe_obs;
        int32_t top_idx[SIL_MOE_MAX_TOPK];
        float top_w[SIL_MOE_MAX_TOPK];
        sil_layer_moe_route(st->xb, L->router_w, L->router_bias, d, m->moe.n_experts, m->moe.top_k, top_idx, top_w);
        SilMoeRouteInfo info;
        if (obs && obs->on_route) {
            memset(&info, 0, sizeof(info));
            info.layer = layer_idx;
            info.n_experts = m->moe.n_experts;
            info.top_k = m->moe.top_k;
            info.token_id = token_id;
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
            if (obs && obs->ko_layer == layer_idx && obs->ko_expert == e) {
                continue;
            }
            uint64_t zeros = 0;
            scalar_ffn_mat_step(st, &L->exp_w1[e], &L->exp_w3[e], &L->exp_w2[e], NULL, st->xb, st->moe_tmp, &zeros, 1);
            for (int32_t i = 0; i < d; i++) res_dst[i] += w * st->moe_tmp[i];
            if (obs && obs->on_route) {
                double nsq = 0.0;
                for (int32_t i = 0; i < d; i++) nsq += (double)st->moe_tmp[i] * (double)st->moe_tmp[i];
                float l2 = (float)sqrt(nsq);
                info.out_l2[j] = l2;
                int32_t ff = L->exp_w1[e].rows;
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
    }
}

/* External-model compatibility FFN: standard dense SiLU SwiGLU + W2 residual */
void scalar_ffn_compat_silu(SilScalarState* st, const SilLayer* L, float* res_dst,
                                   int32_t layer_idx, int32_t token_id, int32_t pos) {
    scalar_ffn_shale_sparse_relu2(st, L, res_dst, layer_idx, token_id, pos);
}

