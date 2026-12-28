/* Shale WASM RoPE, QKNorm, GQA attention, FFN (SwiGLU / ReLU^2 sparse), and argmax. */
#include "wasm_internal.h"

void wasm_rope(float* vec, int32_t nh, int32_t hd, const float* rc, const float* rs) {
    int32_t half = hd / 2;
    for (int32_t h = 0; h < nh; h++) {
        float* vh = vec + (size_t)h * hd;
        int32_t i = 0;
#ifdef __wasm_simd128__
        for (; i + 3 < half; i += 4) {
            v128_t v0 = wasm_v128_load(vh + i);
            v128_t v1 = wasm_v128_load(vh + i + half);
            v128_t c  = wasm_v128_load(rc + i);
            v128_t s  = wasm_v128_load(rs + i);
            wasm_v128_store(vh + i,        wasm_f32x4_sub(wasm_f32x4_mul(v0, c), wasm_f32x4_mul(v1, s)));
            wasm_v128_store(vh + i + half, wasm_f32x4_add(wasm_f32x4_mul(v0, s), wasm_f32x4_mul(v1, c)));
        }
#endif
        for (; i < half; i++) {
            float v0 = vh[i], v1 = vh[i + half];
            vh[i] = v0 * rc[i] - v1 * rs[i];
            vh[i + half] = v0 * rs[i] + v1 * rc[i];
        }
    }
}

void wasm_qknorm(float* vec, int32_t nh, int32_t hd, float eps) {
    for (int32_t h = 0; h < nh; h++) {
        float* vh = vec + (size_t)h * hd;
#ifdef __wasm_simd128__
        v128_t a = wasm_f32x4_splat(0.0f);
        int32_t i = 0;
        for (; i + 3 < hd; i += 4) {
            v128_t v = wasm_v128_load(vh + i);
            a = wasm_f32x4_add(a, wasm_f32x4_mul(v, v));
        }
        float ss = wasm_hsum_f32x4(a);
        for (; i < hd; i++) ss += vh[i] * vh[i];
        float inv = 1.0f / SQRTF(ss / (float)hd + eps);
        v128_t vinv = wasm_f32x4_splat(inv);
        i = 0;
        for (; i + 3 < hd; i += 4) wasm_v128_store(vh + i, wasm_f32x4_mul(wasm_v128_load(vh + i), vinv));
        for (; i < hd; i++) vh[i] *= inv;
#else
        float ss = 0.0f;
        for (int32_t i = 0; i < hd; i++) ss += vh[i] * vh[i];
        float inv = 1.0f / SQRTF(ss / (float)hd + eps);
        for (int32_t i = 0; i < hd; i++) vh[i] *= inv;
#endif
    }
}

void wasm_attention_head(int32_t h, int32_t pos, size_t layer_off, const float* q_in, float* out_xb2) {
    const Cfg* c = &g_cfg;
    int32_t hd = c->head_dim, kvdim = c->n_kv_heads * hd, kv_mul = c->n_heads / c->n_kv_heads;
    float inv_sqrt_hd = 1.0f / SQRTF((float)hd);
    const float* qh = q_in + (size_t)h * hd;
    int32_t kvh = h / kv_mul;
    float* ah = g_att + (size_t)h * c->max_seq_len;
    const float* kc_base = g_kc + layer_off + (size_t)kvh * hd;
    const float* vc_base = g_vc + layer_off + (size_t)kvh * hd;
    float max_s = -1e30f;

    for (int32_t t = 0; t <= pos; t++) {
        const float* kh = kc_base + (size_t)t * kvdim;
#ifdef __wasm_simd128__
        v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f);
        int32_t i = 0;
        for (; i + 7 < hd; i += 8) {
            a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(qh + i),     wasm_v128_load(kh + i)));
            a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(qh + i + 4), wasm_v128_load(kh + i + 4)));
        }
        float dot = wasm_hsum_f32x4(wasm_f32x4_add(a0, a1));
        for (; i < hd; i++) dot += qh[i] * kh[i];
#else
        float dot = 0.0f;
        for (int32_t i = 0; i < hd; i++) dot += qh[i] * kh[i];
#endif
        dot *= inv_sqrt_hd;
        ah[t] = dot;
        if (dot > max_s) max_s = dot;
    }
    float sum_e = 0.0f;
    for (int32_t t = 0; t <= pos; t++) { float e = js_expf(ah[t] - max_s); ah[t] = e; sum_e += e; }
    float inv_se = 1.0f / sum_e;
    float* oh = out_xb2 + (size_t)h * hd;
    wasm_zero(oh, (size_t)hd * sizeof(float));
    for (int32_t t = 0; t <= pos; t++) {
        float a = ah[t] * inv_se;
        const float* vh = vc_base + (size_t)t * kvdim;
#ifdef __wasm_simd128__
        v128_t va = wasm_f32x4_splat(a);
        int32_t i = 0;
        for (; i + 7 < hd; i += 8) {
            wasm_v128_store(oh + i,     wasm_f32x4_add(wasm_v128_load(oh + i),     wasm_f32x4_mul(va, wasm_v128_load(vh + i))));
            wasm_v128_store(oh + i + 4, wasm_f32x4_add(wasm_v128_load(oh + i + 4), wasm_f32x4_mul(va, wasm_v128_load(vh + i + 4))));
        }
        for (; i < hd; i++) oh[i] += a * vh[i];
#else
        for (int32_t i = 0; i < hd; i++) oh[i] += a * vh[i];
#endif
    }
}

void wasm_attention_eval(int32_t pos, size_t layer_off, const float* q_in, float* out_xb2) {
    const Cfg* c = &g_cfg;
#ifdef __wasm_atomics__
    if (g_pool.n_threads > 1 && c->n_heads >= 4 && pos >= 32) {
        g_pool.pos = pos;
        g_pool.layer_off = layer_off;
        g_pool.x0 = q_in;
        g_pool.y0 = out_xb2;
        wasm_pool_dispatch(POOL_JOB_ATTN, c->n_heads);
        return;
    }
#endif
    for (int32_t h = 0; h < c->n_heads; h++) {
        wasm_attention_head(h, pos, layer_off, q_in, out_xb2);
    }
}

/* Evaluate W1 + W3 + GLU into `hb` using `xb` (reusing the activation LUT / Q4 quantization across W1 & W3!). */
uint64_t wasm_ffn_up_glu(const Layer* L, const float* xb, float* hb, float* hb2, int record_sparsity) {
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model, ff = c->d_ff;
    if (c->arch_flags & FLAG_SILU) {
#ifdef __wasm_atomics__
        if (g_pool.n_threads > 1 && ff > POOL_UNIT_ROWS && (int64_t)ff * d >= 4096) {
            int need_lut = (L->w1.qt == QUANT_T158 && (!L->w1.pk.qs || !L->w3.pk.qs)) ? 1 : 0;
            wasm_prep_mat_act(&L->w1, xb, need_lut);
            g_pool.w0 = &L->w1; g_pool.w1 = &L->w3;
            g_pool.x0 = xb;
            g_pool.y0 = hb; g_pool.y1 = hb2;
            wasm_pool_dispatch(POOL_JOB_FFN_SWIGLU, (ff + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS);
            return 0;
        }
#endif
#ifdef __wasm_simd128__
        if (L->w1.qt == QUANT_Q4_0) {
            wasm_quantize_q4_act(xb, d, L->w1.pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
            wasm_gemv_q4_prequant(&L->w1, g_q4_qxe, g_q4_qxo, g_q4_xsc, hb);
            wasm_gemv_q4_prequant(&L->w3, g_q4_qxe, g_q4_qxo, g_q4_xsc, hb2);
        } else if (L->w1.qt == QUANT_T158 && L->w1.pk.qs && L->w3.pk.qs) {
            wasm_build_t158_i16_lut(xb, d, g_t158_i16_lut, g_t158_act_sc);
            wasm_eval_t158_packed_mat(&L->w1, g_t158_i16_lut, g_t158_act_sc, hb);
            wasm_eval_t158_packed_mat(&L->w3, g_t158_i16_lut, g_t158_act_sc, hb2);
        } else
#endif
        {
            wasm_gemv(&L->w1, xb, hb);
            wasm_gemv(&L->w3, xb, hb2);
        }
        for (int32_t i = 0; i < ff; i++) {
            float g = hb[i];
            hb[i] = (g / (1.0f + js_expf(-g))) * hb2[i];
        }
        return 0;
    }

    uint64_t zeros = 0;
#ifdef __wasm_simd128__
    if (L->w1.qt == QUANT_T158 && L->w1.pk.qs) {
#ifdef __wasm_atomics__
        if (g_pool.n_threads > 1 && ff > POOL_UNIT_ROWS) {
            wasm_gemv(&L->w1, xb, hb);
            int32_t na = 0;
            for (int32_t rr = 0; rr < ff; rr++) {
                if (hb[rr] <= 0.0f) { hb[rr] = 0.0f; zeros++; }
                else g_nz_idx[na++] = rr;
            }
            if (na > 0) {
                wasm_build_lut(xb, L->w3.cols, g_lut);
                if (na > 32) {
                    g_pool.w0 = &L->w3;
                    g_pool.y0 = hb;
                    g_pool.na = na;
                    wasm_pool_dispatch(POOL_JOB_W3_SPARSE_T158, (na + 31) / 32);
                } else {
                    wasm_eval_t158_sparse_w3_batch(&L->w3, g_lut, hb, g_nz_idx, na);
                }
            }
        } else
#endif
        {
            wasm_build_t158_i16_lut(xb, d, g_t158_i16_lut, g_t158_act_sc);
            wasm_eval_t158_packed_mat(&L->w1, g_t158_i16_lut, g_t158_act_sc, hb);
            zeros = wasm_eval_t158_sparse_w3_lut(&L->w3, xb, g_lut, hb);
        }
    } else if (L->w1.qt == QUANT_Q4_0) {
        wasm_quantize_q4_act(xb, d, L->w1.pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
        wasm_gemv_q4_prequant(&L->w1, g_q4_qxe, g_q4_qxo, g_q4_xsc, hb);
        for (int32_t r = 0; r < ff; r++) {
            float g = hb[r];
            if (g <= 0.0f) { hb[r] = 0.0f; zeros++; }
            else hb[r] = (g * g) * wasm_gemv_q4_single_row(&L->w3, g_q4_qxe, g_q4_qxo, g_q4_xsc, r);
        }
    } else
#endif
    {
        if (L->w1.qt == QUANT_T158) {
            wasm_build_lut(xb, d, g_lut);
            wasm_gemv_t158_lut_blocked(&L->w1, g_lut, hb);
        } else {
            wasm_gemv(&L->w1, xb, hb);
        }
        for (int32_t r = 0; r < ff; r++) {
            float g = hb[r];
            if (g <= 0.0f) { hb[r] = 0.0f; zeros++; }
            else hb[r] = (g * g) * wasm_gemv_row_fallback(&L->w3, xb, g_lut, r);
        }
    }
    if (record_sparsity) {
        g_ffn_zero += zeros;
        g_ffn_total += (uint64_t)ff;
    }
    return zeros;
}

void wasm_ffn_down_w2(const Layer* L, const float* hb, float* xb_out) {
#ifdef __wasm_simd128__
    const Cfg* c = &g_cfg;
    if (L->w2_col && !(c->arch_flags & FLAG_SILU)) {
        int32_t na = 0;
        for (int32_t k = 0; k < c->d_ff; k++) {
            float v = hb[k];
            if (v != 0.0f) {
                g_nz_idx[na] = k;
                g_nz_val[na] = v;
                na++;
            }
        }
        if (na == 0) {
            wasm_zero(xb_out, (size_t)c->d_model * sizeof(float));
            return;
        }
        /* Take exact FP32 sparse W2^T column kernel when >= 60% sparse (na * 5 <= d_ff * 2) */
        if (na * 5 <= c->d_ff * 2) {
#ifdef __wasm_atomics__
            if (g_pool.n_threads > 1 && c->d_model > 64) {
                g_pool.layer = L;
                g_pool.y0 = xb_out;
                g_pool.na = na;
                wasm_pool_dispatch(POOL_JOB_W2_SPARSE_COL, (c->d_model + 63) / 64);
                return;
            }
#endif
            wasm_gemv_w2_sparse_col_simd(L->w2_col, L->w2.sc, g_nz_idx, g_nz_val, na, c->d_model, g_w2_stride, xb_out);
            return;
        }
    }
#endif
    wasm_gemv(&L->w2, hb, xb_out);
}

void wasm_ffn(const Layer* L) {
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model;
    wasm_rmsnorm(g_xb, g_x, L->rms_ffn, d, c->rms_eps);
    wasm_ffn_up_glu(L, g_xb, g_hb, g_hb2, 1);
    if (c->use_subln) wasm_rmsnorm(g_hb, g_hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
    wasm_ffn_down_w2(L, g_hb, g_xb);
    wasm_vec_add_inplace(g_x, g_xb, d);
}

int32_t wasm_argmax_f32(const float* v, int32_t n) {
    int32_t best = 0;
    float bv = v[0];
#ifdef __wasm_simd128__
    v128_t vbv = wasm_f32x4_splat(bv);
    int32_t i = 4;
    for (int32_t k = 1; k < 4 && k < n; k++) {
        if (v[k] > bv) { bv = v[k]; best = k; }
    }
    vbv = wasm_f32x4_splat(bv);
    for (; i + 3 < n; i += 4) {
        v128_t cur = wasm_v128_load(v + i);
        if (wasm_i32x4_bitmask(wasm_f32x4_gt(cur, vbv))) {
            for (int32_t k = 0; k < 4; k++) {
                if (v[i + k] > bv) { bv = v[i + k]; best = i + k; }
            }
            vbv = wasm_f32x4_splat(bv);
        }
    }
    for (; i < n; i++) if (v[i] > bv) { bv = v[i]; best = i; }
#else
    for (int32_t i = 1; i < n; i++) if (v[i] > bv) { bv = v[i]; best = i; }
#endif
    return best;
}
