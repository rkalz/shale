#include "backends/cpu/cpu_scalar.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct SilScalarState {
    const SilModel* m;
    float* rope_cos;
    float* rope_sin;
    float* x;
    float* xb;
    float* xb2;
    float* hb;
    float* hb2;
    float* q;
    float* k;
    float* v;
    float* att;
    float* logits;
    float* t158_lut;
    SilKvType kv_type;
    float*    k_cache;
    float*    v_cache;
    uint16_t* k_cache_f16;
    uint16_t* v_cache_f16;
    int8_t*   k_cache_i8;
    int8_t*   v_cache_i8;
    float*    k_scales;
    float*    v_scales;
    float*    v0_cur;
    uint64_t ffn_zero_count;
    uint64_t ffn_total_count;
};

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

static void scalar_rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps) {
    float ss = 0.0f;
    for (int32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int32_t i = 0; i < n; i++) o[i] = x[i] * inv * w[i];
}

static void scalar_gemv_row(const SilMatrix* w, const float* x, const float* lut, int32_t r, float* out_val) {
    if (w->quant_type == SIL_QUANT_FP32) {
        const float* row = w->f32 + (size_t)r * w->cols;
        float s = 0.0f;
        for (int32_t c = 0; c < w->cols; c++) s += row[c] * x[c];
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

static void scalar_quant_kv_i8(const float* src, int32_t n_kv, int32_t hd, int8_t* dst, float* scales) {
    for (int32_t h = 0; h < n_kv; h++) {
        const float* x = src + (size_t)h * hd;
        float mx = 0.0f;
        for (int32_t i = 0; i < hd; i++) {
            float a = fabsf(x[i]);
            if (a > mx) mx = a;
        }
        float s = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
        float inv_s = 1.0f / s;
        scales[h] = s;
        int8_t* qd = dst + (size_t)h * hd;
        for (int32_t i = 0; i < hd; i++) {
            float v = x[i] * inv_s;
            int32_t q = (int32_t)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            qd[i] = (int8_t)q;
        }
    }
}

SilScalarState* cpu_scalar_create_kv(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type) {
    (void)num_threads; (void)fast_int8;
    SilScalarState* st = (SilScalarState*)sil_alloc_aligned(sizeof(SilScalarState));
    if (!st) return NULL;
    st->m = m;
    st->kv_type = kv_type;
    const SilConfig* c = &m->cfg;
    int32_t q_dim  = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;

    st->x      = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
    st->xb     = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
    st->xb2    = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
    st->hb     = (float*)sil_alloc_aligned((size_t)c->d_ff * sizeof(float));
    st->hb2    = (float*)sil_alloc_aligned((size_t)c->d_ff * sizeof(float));
    st->q      = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
    st->k      = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
    st->v      = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
    st->v0_cur = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
    st->att    = (float*)sil_alloc_aligned((size_t)c->n_heads * c->max_seq_len * sizeof(float));
    st->logits = (float*)sil_alloc_aligned((size_t)c->vocab_size * sizeof(float));

    int32_t max_in = c->d_model;
    if (q_dim > max_in) max_in = q_dim;
    if (c->d_ff > max_in) max_in = c->d_ff;
    int32_t max_pcols = ((max_in + 79) / 80) * 80;
    st->t158_lut = (float*)sil_alloc_aligned((size_t)(max_pcols / 5) * 256u * sizeof(float));

    size_t kv_elems = (size_t)c->n_layers * c->max_seq_len * kv_dim;
    if (kv_type == SIL_KV_FP16) {
        st->k_cache_f16 = (uint16_t*)sil_alloc_aligned(kv_elems * sizeof(uint16_t));
        st->v_cache_f16 = (uint16_t*)sil_alloc_aligned(kv_elems * sizeof(uint16_t));
    } else if (kv_type == SIL_KV_INT8) {
        size_t s_elems = (size_t)c->n_layers * c->max_seq_len * c->n_kv_heads;
        st->k_cache_i8 = (int8_t*)sil_alloc_aligned(kv_elems * sizeof(int8_t));
        st->v_cache_i8 = (int8_t*)sil_alloc_aligned(kv_elems * sizeof(int8_t));
        st->k_scales   = (float*)sil_alloc_aligned(s_elems * sizeof(float));
        st->v_scales   = (float*)sil_alloc_aligned(s_elems * sizeof(float));
    } else {
        st->k_cache = (float*)sil_alloc_aligned(kv_elems * sizeof(float));
        st->v_cache = (float*)sil_alloc_aligned(kv_elems * sizeof(float));
    }

    int32_t half_hd = c->head_dim / 2;
    st->rope_cos = (float*)sil_alloc_aligned((size_t)c->max_seq_len * half_hd * sizeof(float));
    st->rope_sin = (float*)sil_alloc_aligned((size_t)c->max_seq_len * half_hd * sizeof(float));
    for (int32_t p = 0; p < c->max_seq_len; p++) {
        for (int32_t i = 0; i < half_hd; i++) {
            float freq = 1.0f / powf(c->rope_theta, (float)(2 * i) / (float)c->head_dim);
            float ang = (float)p * freq;
            st->rope_cos[p * half_hd + i] = cosf(ang);
            st->rope_sin[p * half_hd + i] = sinf(ang);
        }
    }
    return st;
}

SilScalarState* cpu_scalar_create(const SilModel* m, int num_threads, int fast_int8) {
    return cpu_scalar_create_kv(m, num_threads, fast_int8, SIL_KV_FP32);
}

void cpu_scalar_free(SilScalarState* st) {
    if (!st) return;
    sil_free_aligned(st->rope_cos);
    sil_free_aligned(st->rope_sin);
    sil_free_aligned(st->x);
    sil_free_aligned(st->xb);
    sil_free_aligned(st->xb2);
    sil_free_aligned(st->hb);
    sil_free_aligned(st->hb2);
    sil_free_aligned(st->q);
    sil_free_aligned(st->k);
    sil_free_aligned(st->v);
    sil_free_aligned(st->v0_cur);
    sil_free_aligned(st->att);
    sil_free_aligned(st->logits);
    sil_free_aligned(st->t158_lut);
    sil_free_aligned(st->k_cache);
    sil_free_aligned(st->v_cache);
    sil_free_aligned(st->k_cache_f16);
    sil_free_aligned(st->v_cache_f16);
    sil_free_aligned(st->k_cache_i8);
    sil_free_aligned(st->v_cache_i8);
    sil_free_aligned(st->k_scales);
    sil_free_aligned(st->v_scales);
    sil_free_aligned(st);
}

void cpu_scalar_reset_kv(SilScalarState* st) {
    if (!st) return;
    const SilConfig* c = &st->m->cfg;
    size_t kv_elems = (size_t)c->n_layers * c->max_seq_len * (c->n_kv_heads * c->head_dim);
    if (st->k_cache) { memset(st->k_cache, 0, kv_elems * sizeof(float)); memset(st->v_cache, 0, kv_elems * sizeof(float)); }
    if (st->k_cache_f16) { memset(st->k_cache_f16, 0, kv_elems * sizeof(uint16_t)); memset(st->v_cache_f16, 0, kv_elems * sizeof(uint16_t)); }
    if (st->k_cache_i8) {
        size_t s_elems = (size_t)c->n_layers * c->max_seq_len * c->n_kv_heads;
        memset(st->k_cache_i8, 0, kv_elems); memset(st->v_cache_i8, 0, kv_elems);
        memset(st->k_scales, 0, s_elems * sizeof(float)); memset(st->v_scales, 0, s_elems * sizeof(float));
    }
    st->ffn_zero_count = 0;
    st->ffn_total_count = 0;
}

double cpu_scalar_get_ffn_sparsity(const SilScalarState* st) {
    if (!st || st->ffn_total_count == 0) return 0.0;
    return 100.0 * (double)st->ffn_zero_count / (double)st->ffn_total_count;
}

static int32_t cpu_scalar_forward_token_internal(SilScalarState* st, int32_t token, int32_t pos, float* out_logits, int skip_lm_head) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t kv_mul = c->n_heads / c->n_kv_heads;
    int32_t half_hd = c->head_dim / 2;
    float inv_sqrt_hd = 1.0f / sqrtf((float)c->head_dim);

    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    memcpy(st->x, m->token_emb + (size_t)token * d, (size_t)d * sizeof(float));
    const float* rcos = st->rope_cos + (size_t)pos * half_hd;
    const float* rsin = st->rope_sin + (size_t)pos * half_hd;

    for (int32_t l = 0; l < c->n_layers; l++) {
        const SilLayer* L = &m->layers[l];
        scalar_rmsnorm(st->xb, st->x, L->rms_att, d, c->rms_eps);

        if (L->wq.quant_type == SIL_QUANT_T158) {
            cpu_scalar_build_t158_lut(st->xb, d, st->t158_lut);
            for (int32_t r = 0; r < L->wq.rows; r++) scalar_gemv_row(&L->wq, st->xb, st->t158_lut, r, &st->q[r]);
            for (int32_t r = 0; r < L->wk.rows; r++) scalar_gemv_row(&L->wk, st->xb, st->t158_lut, r, &st->k[r]);
            for (int32_t r = 0; r < L->wv.rows; r++) scalar_gemv_row(&L->wv, st->xb, st->t158_lut, r, &st->v[r]);
        } else {
            cpu_scalar_gemv(st, &L->wq, st->xb, st->q);
            cpu_scalar_gemv(st, &L->wk, st->xb, st->k);
            cpu_scalar_gemv(st, &L->wv, st->xb, st->v);
        }

        for (int32_t h = 0; h < c->n_heads; h++) {
            float* qh = st->q + h * c->head_dim;
            for (int32_t i = 0; i < half_hd; i++) {
                float q0 = qh[i], q1 = qh[i + half_hd];
                qh[i]           = q0 * rcos[i] - q1 * rsin[i];
                qh[i + half_hd] = q0 * rsin[i] + q1 * rcos[i];
            }
        }
        for (int32_t h = 0; h < c->n_kv_heads; h++) {
            float* kh = st->k + h * c->head_dim;
            for (int32_t i = 0; i < half_hd; i++) {
                float k0 = kh[i], k1 = kh[i + half_hd];
                kh[i]           = k0 * rcos[i] - k1 * rsin[i];
                kh[i + half_hd] = k0 * rsin[i] + k1 * rcos[i];
            }
        }
        if (c->arch_flags & SIL_FLAG_QKNORM) {
            for (int32_t h = 0; h < c->n_heads; h++) {
                float* qh = st->q + h * c->head_dim;
                float ss = 0.0f;
                for (int32_t i = 0; i < c->head_dim; i++) ss += qh[i] * qh[i];
                float inv = 1.0f / sqrtf(ss / (float)c->head_dim + c->rms_eps);
                for (int32_t i = 0; i < c->head_dim; i++) qh[i] *= inv;
            }
            for (int32_t h = 0; h < c->n_kv_heads; h++) {
                float* kh = st->k + h * c->head_dim;
                float ss = 0.0f;
                for (int32_t i = 0; i < c->head_dim; i++) ss += kh[i] * kh[i];
                float inv = 1.0f / sqrtf(ss / (float)c->head_dim + c->rms_eps);
                for (int32_t i = 0; i < c->head_dim; i++) kh[i] *= inv;
            }
        }
        if (c->arch_flags & SIL_FLAG_VRES) {
            if (l == 0) {
                memcpy(st->v0_cur, st->v, (size_t)kv_dim * sizeof(float));
            } else {
                for (int32_t i = 0; i < kv_dim; i++) st->v[i] = 0.5f * (st->v[i] + st->v0_cur[i]);
            }
        }

        size_t layer_off = (size_t)l * c->max_seq_len * kv_dim;
        size_t slot_off  = layer_off + (size_t)pos * kv_dim;
        if (st->kv_type == SIL_KV_FP16) {
            uint16_t* kd = st->k_cache_f16 + slot_off;
            uint16_t* vd = st->v_cache_f16 + slot_off;
            for (int32_t i = 0; i < kv_dim; i++) {
                kd[i] = sil_fp32_to_fp16(st->k[i]);
                vd[i] = sil_fp32_to_fp16(st->v[i]);
            }
        } else if (st->kv_type == SIL_KV_INT8) {
            size_t s_off = ((size_t)l * c->max_seq_len + pos) * c->n_kv_heads;
            scalar_quant_kv_i8(st->k, c->n_kv_heads, c->head_dim, st->k_cache_i8 + slot_off, st->k_scales + s_off);
            scalar_quant_kv_i8(st->v, c->n_kv_heads, c->head_dim, st->v_cache_i8 + slot_off, st->v_scales + s_off);
        } else {
            memcpy(st->k_cache + slot_off, st->k, (size_t)kv_dim * sizeof(float));
            memcpy(st->v_cache + slot_off, st->v, (size_t)kv_dim * sizeof(float));
        }

        int32_t hd = c->head_dim;
        for (int32_t h = 0; h < c->n_heads; h++) {
            const float* qh = st->q + h * hd;
            int32_t kvh = h / kv_mul;
            float* ah = st->att + h * c->max_seq_len;
            float max_s = -1e30f;
            for (int32_t t = 0; t <= pos; t++) {
                float dot = 0.0f;
                size_t toff = layer_off + (size_t)t * kv_dim + (size_t)kvh * hd;
                if (st->kv_type == SIL_KV_FP16) {
                    const uint16_t* kh = st->k_cache_f16 + toff;
                    for (int32_t i = 0; i < hd; i++) dot += qh[i] * sil_fp16_to_fp32(kh[i]);
                    dot *= inv_sqrt_hd;
                } else if (st->kv_type == SIL_KV_INT8) {
                    const int8_t* kh = st->k_cache_i8 + toff;
                    float ks = st->k_scales[((size_t)l * c->max_seq_len + t) * c->n_kv_heads + kvh];
                    for (int32_t i = 0; i < hd; i++) dot += qh[i] * (float)kh[i];
                    dot *= ks * inv_sqrt_hd;
                } else {
                    const float* kh = st->k_cache + toff;
                    for (int32_t i = 0; i < hd; i++) dot += qh[i] * kh[i];
                    dot *= inv_sqrt_hd;
                }
                ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            for (int32_t t = 0; t <= pos; t++) {
                float e = expf(ah[t] - max_s);
                ah[t] = e;
                sum_e += e;
            }
            float inv_se = 1.0f / sum_e;
            for (int32_t t = 0; t <= pos; t++) ah[t] *= inv_se;

            float* oh = st->xb2 + h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (int32_t t = 0; t <= pos; t++) {
                float a = ah[t];
                size_t toff = layer_off + (size_t)t * kv_dim + (size_t)kvh * hd;
                if (st->kv_type == SIL_KV_FP16) {
                    const uint16_t* vh = st->v_cache_f16 + toff;
                    for (int32_t i = 0; i < hd; i++) oh[i] += a * sil_fp16_to_fp32(vh[i]);
                } else if (st->kv_type == SIL_KV_INT8) {
                    const int8_t* vh = st->v_cache_i8 + toff;
                    float av = a * st->v_scales[((size_t)l * c->max_seq_len + t) * c->n_kv_heads + kvh];
                    for (int32_t i = 0; i < hd; i++) oh[i] += av * (float)vh[i];
                } else {
                    const float* vh = st->v_cache + toff;
                    for (int32_t i = 0; i < hd; i++) oh[i] += a * vh[i];
                }
            }
        }

        if (c->use_subln) scalar_rmsnorm(st->xb2, st->xb2, L->rms_sub_att, c->n_heads * hd, c->rms_eps);
        cpu_scalar_gemv(st, &L->wo, st->xb2, st->xb);
        for (int32_t i = 0; i < d; i++) st->x[i] += st->xb[i];

        scalar_rmsnorm(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
        cpu_scalar_gemv(st, &L->w1, st->xb, st->hb);
        uint64_t zeros = 0;
        if (L->w3.quant_type == SIL_QUANT_T158) cpu_scalar_build_t158_lut(st->xb, d, st->t158_lut);
        for (int32_t r = 0; r < c->d_ff; r++) {
            float g = st->hb[r];
            if (g <= 0.0f) {
                st->hb[r] = 0.0f;
                zeros++;
            } else {
                float u = 0.0f;
                scalar_gemv_row(&L->w3, st->xb, st->t158_lut, r, &u);
                st->hb[r] = (g * g) * u;
            }
        }
        st->ffn_zero_count += zeros;
        st->ffn_total_count += (uint64_t)c->d_ff;

        if (c->use_subln) scalar_rmsnorm(st->hb, st->hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
        cpu_scalar_gemv(st, &L->w2, st->hb, st->xb);
        for (int32_t i = 0; i < d; i++) st->x[i] += st->xb[i];
    }
    if (skip_lm_head) return 0;

    scalar_rmsnorm(st->xb, st->x, m->rms_final, d, c->rms_eps);
    cpu_scalar_gemv(st, &m->lm_head, st->xb, st->logits);
    if (c->arch_flags & SIL_FLAG_SOFTCAP) {
        for (int32_t i = 0; i < c->vocab_size; i++) {
            st->logits[i] = SIL_SOFTCAP_VAL * tanhf(st->logits[i] / SIL_SOFTCAP_VAL);
        }
    }
    if (out_logits) memcpy(out_logits, st->logits, (size_t)c->vocab_size * sizeof(float));

    int32_t best = 0;
    float best_v = st->logits[0];
    for (int32_t i = 1; i < c->vocab_size; i++) {
        if (st->logits[i] > best_v) { best_v = st->logits[i]; best = i; }
    }
    return best;
}

int32_t cpu_scalar_forward_token(SilScalarState* st, int32_t token, int32_t pos, float* out_logits) {
    return cpu_scalar_forward_token_internal(st, token, pos, out_logits, 0);
}

int cpu_scalar_prefill_tokens(SilScalarState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!st || !tokens || n_tokens <= 0) return 0;
    const SilConfig* c = &st->m->cfg;
    if (start_pos < 0 || start_pos + n_tokens > c->max_seq_len) return -1;
    for (int i = 0; i < n_tokens; i++) {
        cpu_scalar_forward_token_internal(st, tokens[i], start_pos + i, NULL, 1);
    }
    return 0;
}
