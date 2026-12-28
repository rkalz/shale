/* Shale WASM GEMV / batched GEMM dispatchers for Q4_0, T158, and FP32 matrices. */
#include "wasm_internal.h"

#ifdef __wasm_simd128__
#define Q4_DOT_WEIGHTS(lo, hi, qxe0, qxe1, qxo0, qxo1) \
    wasm_i32x4_add( \
        wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(lo), qxe0), \
                       wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(lo), qxe1)), \
        wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(hi), qxo0), \
                       wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(hi), qxo1)))

void wasm_gemv_q4_prequant_range(const Mat* w, const int16_t* qxe, const int16_t* qxo,
                                 const float* xsc, float* y, int32_t r_start, int32_t r_end) {
    int32_t nb = w->pcols / 32, row_qb = w->pcols / 2;
    if (r_end > w->rows) r_end = w->rows;
    const v128_t mask0f = wasm_i8x16_splat(0x0F);
    const v128_t bias8  = wasm_i8x16_splat(8);

    int32_t r = r_start;
    for (; r + 3 < r_end; r += 4) {
        const uint8_t* qr0 = w->qs + (size_t)r * (size_t)row_qb;
        const uint8_t* qr1 = qr0 + row_qb;
        const uint8_t* qr2 = qr1 + row_qb;
        const uint8_t* qr3 = qr2 + row_qb;
        const uint16_t* sr0 = w->sc + (size_t)r * (size_t)nb;
        const uint16_t* sr1 = sr0 + nb;
        const uint16_t* sr2 = sr1 + nb;
        const uint16_t* sr3 = sr2 + nb;
        v128_t acc0 = wasm_f32x4_splat(0.0f), acc1 = wasm_f32x4_splat(0.0f);
        v128_t acc2 = wasm_f32x4_splat(0.0f), acc3 = wasm_f32x4_splat(0.0f);

        for (int32_t b = 0; b < nb; b++) {
            float xs = xsc[b];
            if (xs == 0.0f) continue;
            v128_t xe0 = wasm_v128_load(qxe + (size_t)b * 16u + 0);
            v128_t xe1 = wasm_v128_load(qxe + (size_t)b * 16u + 8);
            v128_t xo0 = wasm_v128_load(qxo + (size_t)b * 16u + 0);
            v128_t xo1 = wasm_v128_load(qxo + (size_t)b * 16u + 8);
            size_t boff = (size_t)b * 16u;

            #define Q4_ACC_ROW(qr, sr, acc) do { \
                v128_t _raw = wasm_v128_load((qr) + boff); \
                v128_t _lo = wasm_i8x16_sub(wasm_v128_and(_raw, mask0f), bias8); \
                v128_t _hi = wasm_i8x16_sub(wasm_v128_and(wasm_u16x8_shr(_raw, 4), mask0f), bias8); \
                v128_t _d = Q4_DOT_WEIGHTS(_lo, _hi, xe0, xe1, xo0, xo1); \
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(_d), wasm_f32x4_splat(wasm_fp16_to_fp32((sr)[b]) * xs))); \
            } while (0)
            Q4_ACC_ROW(qr0, sr0, acc0);
            Q4_ACC_ROW(qr1, sr1, acc1);
            Q4_ACC_ROW(qr2, sr2, acc2);
            Q4_ACC_ROW(qr3, sr3, acc3);
            #undef Q4_ACC_ROW
        }
        y[r + 0] = wasm_hsum_f32x4(acc0);
        y[r + 1] = wasm_hsum_f32x4(acc1);
        y[r + 2] = wasm_hsum_f32x4(acc2);
        y[r + 3] = wasm_hsum_f32x4(acc3);
    }
    for (; r < r_end; r++) {
        const uint8_t* qr = w->qs + (size_t)r * (size_t)row_qb;
        const uint16_t* sr = w->sc + (size_t)r * (size_t)nb;
        v128_t acc = wasm_f32x4_splat(0.0f);
        for (int32_t b = 0; b < nb; b++) {
            float xs = xsc[b];
            if (xs == 0.0f) continue;
            v128_t xe0 = wasm_v128_load(qxe + (size_t)b * 16u + 0);
            v128_t xe1 = wasm_v128_load(qxe + (size_t)b * 16u + 8);
            v128_t xo0 = wasm_v128_load(qxo + (size_t)b * 16u + 0);
            v128_t xo1 = wasm_v128_load(qxo + (size_t)b * 16u + 8);
            v128_t raw = wasm_v128_load(qr + (size_t)b * 16u);
            v128_t lo = wasm_i8x16_sub(wasm_v128_and(raw, mask0f), bias8);
            v128_t hi = wasm_i8x16_sub(wasm_v128_and(wasm_u16x8_shr(raw, 4), mask0f), bias8);
            v128_t d = Q4_DOT_WEIGHTS(lo, hi, xe0, xe1, xo0, xo1);
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d), wasm_f32x4_splat(wasm_fp16_to_fp32(sr[b]) * xs)));
        }
        y[r] = wasm_hsum_f32x4(acc);
    }
}

void wasm_gemv_q4_prequant(const Mat* w, const int16_t* qxe, const int16_t* qxo,
                           const float* xsc, float* y) {
    wasm_gemv_q4_prequant_range(w, qxe, qxo, xsc, y, 0, w->rows);
}

float wasm_gemv_q4_single_row(const Mat* w, const int16_t* qxe, const int16_t* qxo,
                              const float* xsc, int32_t r) {
    int32_t nb = w->pcols / 32, row_qb = w->pcols / 2;
    const v128_t mask0f = wasm_i8x16_splat(0x0F);
    const v128_t bias8  = wasm_i8x16_splat(8);
    const uint8_t* qr = w->qs + (size_t)r * (size_t)row_qb;
    const uint16_t* sr = w->sc + (size_t)r * (size_t)nb;
    v128_t acc = wasm_f32x4_splat(0.0f);
    for (int32_t b = 0; b < nb; b++) {
        float xs = xsc[b];
        if (xs == 0.0f) continue;
        v128_t xe0 = wasm_v128_load(qxe + (size_t)b * 16u + 0);
        v128_t xe1 = wasm_v128_load(qxe + (size_t)b * 16u + 8);
        v128_t xo0 = wasm_v128_load(qxo + (size_t)b * 16u + 0);
        v128_t xo1 = wasm_v128_load(qxo + (size_t)b * 16u + 8);
        v128_t raw = wasm_v128_load(qr + (size_t)b * 16u);
        v128_t lo = wasm_i8x16_sub(wasm_v128_and(raw, mask0f), bias8);
        v128_t hi = wasm_i8x16_sub(wasm_v128_and(wasm_u16x8_shr(raw, 4), mask0f), bias8);
        v128_t d = Q4_DOT_WEIGHTS(lo, hi, xe0, xe1, xo0, xo1);
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d), wasm_f32x4_splat(wasm_fp16_to_fp32(sr[b]) * xs)));
    }
    return wasm_hsum_f32x4(acc);
}

void wasm_gemv_fp32_simd_range(const Mat* w, const float* x, float* y, int32_t r_start, int32_t r_end) {
    int32_t cols = w->cols;
    if (r_end > w->rows) r_end = w->rows;
    int32_t r = r_start;
    for (; r + 3 < r_end; r += 4) {
        const float* r0 = w->f32 + (size_t)(r + 0) * cols;
        const float* r1 = r0 + cols;
        const float* r2 = r1 + cols;
        const float* r3 = r2 + cols;
        v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f);
        v128_t a2 = wasm_f32x4_splat(0.0f), a3 = wasm_f32x4_splat(0.0f);
        int32_t c = 0;
        for (; c + 3 < cols; c += 4) {
            v128_t vx = wasm_v128_load(x + c);
            a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(r0 + c), vx));
            a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(r1 + c), vx));
            a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(wasm_v128_load(r2 + c), vx));
            a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(wasm_v128_load(r3 + c), vx));
        }
        float s0 = wasm_hsum_f32x4(a0), s1 = wasm_hsum_f32x4(a1);
        float s2 = wasm_hsum_f32x4(a2), s3 = wasm_hsum_f32x4(a3);
        for (; c < cols; c++) {
            float xc = x[c];
            s0 += r0[c] * xc; s1 += r1[c] * xc; s2 += r2[c] * xc; s3 += r3[c] * xc;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r_end; r++) {
        const float* row = w->f32 + (size_t)r * cols;
        v128_t a0 = wasm_f32x4_splat(0.0f);
        int32_t c = 0;
        for (; c + 3 < cols; c += 4) a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(row + c), wasm_v128_load(x + c)));
        float s = wasm_hsum_f32x4(a0);
        for (; c < cols; c++) s += row[c] * x[c];
        y[r] = s;
    }
}

void wasm_gemv_fp32_simd(const Mat* w, const float* x, float* y) {
    wasm_gemv_fp32_simd_range(w, x, y, 0, w->rows);
}
#endif /* __wasm_simd128__ */

float wasm_gemv_row_fallback(const Mat* w, const float* x, const float* lut, int32_t r) {
    if (w->qt == QUANT_FP32) {
        const float* row = w->f32 + (size_t)r * w->cols;
#ifdef __wasm_simd128__
        v128_t a = wasm_f32x4_splat(0.0f);
        int32_t c = 0;
        for (; c + 3 < w->cols; c += 4) a = wasm_f32x4_add(a, wasm_f32x4_mul(wasm_v128_load(row + c), wasm_v128_load(x + c)));
        float s = wasm_hsum_f32x4(a);
        for (; c < w->cols; c++) s += row[c] * x[c];
        return s;
#else
        float s = 0.0f;
        for (int32_t c = 0; c < w->cols; c++) s += row[c] * x[c];
        return s;
#endif
    } else if (w->qt == QUANT_Q4_0) {
        int32_t nb = w->pcols / 32;
        const uint8_t* qrow = w->qs + (size_t)r * (w->pcols / 2);
        const uint16_t* srow = w->sc + (size_t)r * nb;
        float tot = 0.0f;
        for (int32_t b = 0; b < nb; b++) {
            float sc = wasm_fp16_to_fp32(srow[b]);
            const uint8_t* qb = qrow + (size_t)b * 16u;
            const float* xb = x + (size_t)b * 32u;
            float bs = 0.0f;
            for (int32_t i = 0; i < 16; i++) {
                uint8_t byte = qb[i];
                float x0 = (b * 32 + 2 * i + 0 < w->cols) ? xb[2 * i + 0] : 0.0f;
                float x1 = (b * 32 + 2 * i + 1 < w->cols) ? xb[2 * i + 1] : 0.0f;
                bs += (float)((int32_t)(byte & 0x0Fu) - 8) * x0 +
                      (float)((int32_t)(byte >> 4) - 8) * x1;
            }
            tot += bs * sc;
        }
        return tot;
    } else {
        int32_t ng = w->pcols / 5;
        const uint8_t* qrow = w->qs + (size_t)r * ng;
        float sum = 0.0f;
        for (int32_t g = 0; g < ng; g++) sum += lut[((size_t)g << 8) + qrow[g]];
        return sum * wasm_fp16_to_fp32(w->sc[r]);
    }
}

void wasm_prep_mat_act(const Mat* w, const float* x, int need_lut_fallback) {
    if (w->qt == QUANT_T158) {
#ifdef __wasm_simd128__
        if (w->pk.qs) wasm_build_t158_i16_lut(x, w->cols, g_t158_i16_lut, g_t158_act_sc);
        if (!w->pk.qs || need_lut_fallback) wasm_build_lut(x, w->cols, g_lut);
#else
        (void)need_lut_fallback;
        wasm_build_lut(x, w->cols, g_lut);
#endif
    } else if (w->qt == QUANT_Q4_0) {
        (void)need_lut_fallback;
#ifdef __wasm_simd128__
        wasm_quantize_q4_act(x, w->cols, w->pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
#endif
    } else {
        (void)x;
        (void)need_lut_fallback;
    }
}

void wasm_eval_mat_range_prepped(const Mat* w, const float* x, float* y, int32_t r0, int32_t r1) {
    if (r0 >= w->rows) return;
    if (r1 > w->rows) r1 = w->rows;
#ifdef __wasm_simd128__
    if (w->qt == QUANT_T158) {
        if (w->pk.qs) wasm_eval_t158_packed_range(w, g_t158_i16_lut, g_t158_act_sc, y, r0 >> 4, (r1 + 15) >> 4);
        else wasm_gemv_t158_lut_range(w, g_lut, y, r0, r1);
        return;
    }
    if (w->qt == QUANT_Q4_0) {
        wasm_gemv_q4_prequant_range(w, g_q4_qxe, g_q4_qxo, g_q4_xsc, y, r0, r1);
        return;
    }
    wasm_gemv_fp32_simd_range(w, x, y, r0, r1);
#else
    if (w->qt == QUANT_T158) {
        wasm_gemv_t158_lut_range(w, g_lut, y, r0, r1);
        return;
    }
    for (int32_t r = r0; r < r1; r++) y[r] = wasm_gemv_row_fallback(w, x, g_lut, r);
#endif
}

void wasm_gemv(const Mat* w, const float* x, float* y) {
#ifdef __wasm_atomics__
    if (g_pool.n_threads > 1 && w->rows > POOL_UNIT_ROWS && (int64_t)w->rows * (int64_t)w->cols >= 4096) {
        wasm_prep_mat_act(w, x, 0);
        g_pool.w0 = w;
        g_pool.x0 = x;
        g_pool.y0 = y;
        wasm_pool_dispatch(POOL_JOB_GEMV, (w->rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS);
        return;
    }
#endif
#ifdef __wasm_simd128__
    if (w->qt == QUANT_T158) {
        if (w->pk.qs) {
            wasm_build_t158_i16_lut(x, w->cols, g_t158_i16_lut, g_t158_act_sc);
            wasm_eval_t158_packed_mat(w, g_t158_i16_lut, g_t158_act_sc, y);
        } else {
            wasm_build_lut(x, w->cols, g_lut);
            wasm_gemv_t158_lut_blocked(w, g_lut, y);
        }
        return;
    }
    if (w->qt == QUANT_Q4_0) {
        wasm_quantize_q4_act(x, w->cols, w->pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
        wasm_gemv_q4_prequant(w, g_q4_qxe, g_q4_qxo, g_q4_xsc, y);
        return;
    }
    wasm_gemv_fp32_simd(w, x, y);
#else
    if (w->qt == QUANT_T158) {
        wasm_build_lut(x, w->cols, g_lut);
        wasm_gemv_t158_lut_blocked(w, g_lut, y);
        return;
    }
    for (int32_t r = 0; r < w->rows; r++) y[r] = wasm_gemv_row_fallback(w, x, g_lut, r);
#endif
}

void wasm_gemv_qkv(const Layer* L, const float* xb, float* q, float* k, float* v) {
#ifdef __wasm_atomics__
    if (g_pool.n_threads > 1) {
        int32_t uq = (L->wq.rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS;
        int32_t uk = (L->wk.rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS;
        int32_t uv = (L->wv.rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS;
        if (uq + uk + uv >= 2 && (int64_t)(L->wq.rows + L->wk.rows + L->wv.rows) * L->wq.cols >= 4096) {
            int need_lut = (L->wq.qt == QUANT_T158 && (!L->wq.pk.qs || !L->wk.pk.qs || !L->wv.pk.qs)) ? 1 : 0;
            wasm_prep_mat_act(&L->wq, xb, need_lut);
            g_pool.w0 = &L->wq; g_pool.w1 = &L->wk; g_pool.w2 = &L->wv;
            g_pool.x0 = xb;
            g_pool.y0 = q; g_pool.y1 = k; g_pool.y2 = v;
            g_pool.uq = uq; g_pool.uk = uk; g_pool.uv = uv;
            wasm_pool_dispatch(POOL_JOB_QKV, uq + uk + uv);
            return;
        }
    }
#endif
#ifdef __wasm_simd128__
    if (L->wq.qt == QUANT_T158 && L->wq.pk.qs && L->wk.pk.qs && L->wv.pk.qs) {
        wasm_build_t158_i16_lut(xb, L->wq.cols, g_t158_i16_lut, g_t158_act_sc);
        wasm_eval_t158_packed_mat(&L->wq, g_t158_i16_lut, g_t158_act_sc, q);
        wasm_eval_t158_packed_mat(&L->wk, g_t158_i16_lut, g_t158_act_sc, k);
        wasm_eval_t158_packed_mat(&L->wv, g_t158_i16_lut, g_t158_act_sc, v);
        return;
    }
    if (L->wq.qt == QUANT_Q4_0) {
        wasm_quantize_q4_act(xb, L->wq.cols, L->wq.pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
        wasm_gemv_q4_prequant(&L->wq, g_q4_qxe, g_q4_qxo, g_q4_xsc, q);
        wasm_gemv_q4_prequant(&L->wk, g_q4_qxe, g_q4_qxo, g_q4_xsc, k);
        wasm_gemv_q4_prequant(&L->wv, g_q4_qxe, g_q4_qxo, g_q4_xsc, v);
        return;
    }
#endif
    if (L->wq.qt == QUANT_T158) {
        wasm_build_lut(xb, L->wq.cols, g_lut);
        wasm_gemv_t158_lut_blocked(&L->wq, g_lut, q);
        wasm_gemv_t158_lut_blocked(&L->wk, g_lut, k);
        wasm_gemv_t158_lut_blocked(&L->wv, g_lut, v);
    } else {
        wasm_gemv(&L->wq, xb, q);
        wasm_gemv(&L->wk, xb, k);
        wasm_gemv(&L->wv, xb, v);
    }
}

#ifdef __wasm_simd128__
/* Multi-token batched GEMM (`cnt` tokens <= PREFILL_B) sharing weight loads across tokens during prefill. */
void wasm_gemm_batch_range_prepped(const Mat* w, const float* x_batch, int32_t x_stride,
                                   float* y_batch, int32_t y_stride, int32_t cnt,
                                   int32_t r0, int32_t r1) {
    if (r0 >= w->rows) return;
    if (r1 > w->rows) r1 = w->rows;
    if (w->qt == QUANT_Q4_0) {
        int32_t nb = w->pcols / 32, row_qb = w->pcols / 2;
        size_t q_stride = (size_t)g_max_q4_blks * 16u;
        size_t s_stride = (size_t)g_max_q4_blks;
        const v128_t mask0f = wasm_i8x16_splat(0x0F);
        const v128_t bias8  = wasm_i8x16_splat(8);
        for (int32_t r = r0; r < r1; r++) {
            const uint8_t* qr = w->qs + (size_t)r * (size_t)row_qb;
            const uint16_t* sr = w->sc + (size_t)r * (size_t)nb;
            v128_t acc[PREFILL_B];
            for (int32_t t = 0; t < cnt; t++) acc[t] = wasm_f32x4_splat(0.0f);
            for (int32_t b = 0; b < nb; b++) {
                v128_t raw = wasm_v128_load(qr + (size_t)b * 16u);
                v128_t lo = wasm_i8x16_sub(wasm_v128_and(raw, mask0f), bias8);
                v128_t hi = wasm_i8x16_sub(wasm_v128_and(wasm_u16x8_shr(raw, 4), mask0f), bias8);
                v128_t wlo0 = wasm_i16x8_extend_low_i8x16(lo), wlo1 = wasm_i16x8_extend_high_i8x16(lo);
                v128_t whi0 = wasm_i16x8_extend_low_i8x16(hi), whi1 = wasm_i16x8_extend_high_i8x16(hi);
                float wsc = wasm_fp16_to_fp32(sr[b]);
                for (int32_t t = 0; t < cnt; t++) {
                    float xs = g_q4_xsc[(size_t)t * s_stride + b];
                    if (xs == 0.0f) continue;
                    const int16_t* pe = g_q4_qxe + (size_t)t * q_stride + (size_t)b * 16u;
                    const int16_t* po = g_q4_qxo + (size_t)t * q_stride + (size_t)b * 16u;
                    v128_t d = wasm_i32x4_add(
                        wasm_i32x4_add(wasm_i32x4_dot_i16x8(wlo0, wasm_v128_load(pe)), wasm_i32x4_dot_i16x8(wlo1, wasm_v128_load(pe + 8))),
                        wasm_i32x4_add(wasm_i32x4_dot_i16x8(whi0, wasm_v128_load(po)), wasm_i32x4_dot_i16x8(whi1, wasm_v128_load(po + 8))));
                    acc[t] = wasm_f32x4_add(acc[t], wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d), wasm_f32x4_splat(wsc * xs)));
                }
            }
            for (int32_t t = 0; t < cnt; t++) y_batch[(size_t)t * y_stride + r] = wasm_hsum_f32x4(acc[t]);
        }
        return;
    }
    if (w->qt == QUANT_T158 && w->pk.qs) {
        const PackedT158* pm = &w->pk;
        size_t l_stride = (size_t)g_max_t158_blks * 320u;
        size_t s_stride = (size_t)g_max_t158_blks;
        const v128_t mask0f = wasm_i8x16_splat(0x0F);
        int32_t rb0 = r0 >> 4, rb1 = (r1 + 15) >> 4;
        if (rb1 > pm->n_rb) rb1 = pm->n_rb;
        int32_t n_blocks = pm->n_blocks, n_quads = pm->n_quads, rows = w->rows;
        float tmp[16];
        for (int32_t rb = rb0; rb < rb1; rb++) {
            const uint8_t* base0 = pm->qs + (size_t)rb * (size_t)n_quads * 16u;
            v128_t f0[PREFILL_B], f1[PREFILL_B], f2[PREFILL_B], f3[PREFILL_B];
            for (int32_t t = 0; t < cnt; t++) f0[t] = f1[t] = f2[t] = f3[t] = wasm_f32x4_splat(0.0f);
            for (int32_t blk = 0; blk < n_blocks; blk++) {
                const uint8_t* wp0 = base0 + (size_t)blk * 5u * 16u;
                v128_t si0[PREFILL_B], si1[PREFILL_B], si2[PREFILL_B], si3[PREFILL_B];
                for (int32_t t = 0; t < cnt; t++) si0[t] = si1[t] = si2[t] = si3[t] = wasm_i32x4_splat(0);
                for (int32_t q = 0; q < 5; q++) {
                    v128_t wv = wasm_v128_load(wp0 + q * 16);
                    v128_t idx0 = wasm_v128_and(wv, mask0f);
                    v128_t idx1 = wasm_v128_and(wasm_u16x8_shr(wv, 4), mask0f);
                    for (int32_t t = 0; t < cnt; t++) {
                        const uint8_t* lp = g_t158_i16_lut + (size_t)t * l_stride + (size_t)blk * 320u + q * 64;
                        v128_t lo0 = wasm_i8x16_swizzle(wasm_v128_load(lp + 0),  idx0);
                        v128_t hi0 = wasm_i8x16_swizzle(wasm_v128_load(lp + 16), idx0);
                        v128_t lo1 = wasm_i8x16_swizzle(wasm_v128_load(lp + 32), idx1);
                        v128_t hi1 = wasm_i8x16_swizzle(wasm_v128_load(lp + 48), idx1);
                        v128_t p0l = wasm_i8x16_shuffle(lo0, hi0, 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23);
                        v128_t p1l = wasm_i8x16_shuffle(lo1, hi1, 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23);
                        v128_t p0h = wasm_i8x16_shuffle(lo0, hi0, 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31);
                        v128_t p1h = wasm_i8x16_shuffle(lo1, hi1, 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31);
                        si0[t] = wasm_i32x4_add(si0[t], wasm_i32x4_add(wasm_i32x4_extend_low_i16x8(p0l),  wasm_i32x4_extend_low_i16x8(p1l)));
                        si1[t] = wasm_i32x4_add(si1[t], wasm_i32x4_add(wasm_i32x4_extend_high_i16x8(p0l), wasm_i32x4_extend_high_i16x8(p1l)));
                        si2[t] = wasm_i32x4_add(si2[t], wasm_i32x4_add(wasm_i32x4_extend_low_i16x8(p0h),  wasm_i32x4_extend_low_i16x8(p1h)));
                        si3[t] = wasm_i32x4_add(si3[t], wasm_i32x4_add(wasm_i32x4_extend_high_i16x8(p0h), wasm_i32x4_extend_high_i16x8(p1h)));
                    }
                }
                for (int32_t t = 0; t < cnt; t++) {
                    float sc = g_t158_act_sc[(size_t)t * s_stride + blk];
                    if (sc == 0.0f) continue;
                    v128_t vsc = wasm_f32x4_splat(sc);
                    T158_I32_TO_F32_ACC(si0[t], si1[t], si2[t], si3[t], vsc, f0[t], f1[t], f2[t], f3[t]);
                }
            }
            int32_t rbase = rb * 16;
            int32_t rn = (rbase + 16 <= rows) ? 16 : (rows - rbase);
            for (int32_t t = 0; t < cnt; t++) {
                wasm_v128_store(tmp + 0, f0[t]); wasm_v128_store(tmp + 4, f1[t]);
                wasm_v128_store(tmp + 8, f2[t]); wasm_v128_store(tmp + 12, f3[t]);
                float* yt = y_batch + (size_t)t * y_stride + rbase;
                for (int32_t i = 0; i < rn; i++) yt[i] = tmp[i] * wasm_fp16_to_fp32(w->sc[rbase + i]);
            }
        }
        return;
    }
    if (w->qt == QUANT_FP32) {
        int32_t cols = w->cols;
        for (int32_t r = r0; r < r1; r++) {
            const float* row = w->f32 + (size_t)r * cols;
            v128_t acc[PREFILL_B];
            for (int32_t t = 0; t < cnt; t++) acc[t] = wasm_f32x4_splat(0.0f);
            int32_t c = 0;
            for (; c + 3 < cols; c += 4) {
                v128_t vw = wasm_v128_load(row + c);
                for (int32_t t = 0; t < cnt; t++) {
                    acc[t] = wasm_f32x4_add(acc[t], wasm_f32x4_mul(vw, wasm_v128_load(x_batch + (size_t)t * x_stride + c)));
                }
            }
            for (int32_t t = 0; t < cnt; t++) {
                float s = wasm_hsum_f32x4(acc[t]);
                for (int32_t k = c; k < cols; k++) s += row[k] * x_batch[(size_t)t * x_stride + k];
                y_batch[(size_t)t * y_stride + r] = s;
            }
        }
        return;
    }
    (void)x_batch; (void)x_stride; (void)y_batch; (void)y_stride; (void)cnt;
}

void wasm_gemm_batch(const Mat* w, const float* x_batch, int32_t x_stride,
                     float* y_batch, int32_t y_stride, int32_t cnt) {
    if (cnt == 1) {
        wasm_gemv(w, x_batch, y_batch);
        return;
    }
    if (w->qt == QUANT_Q4_0) {
        size_t q_stride = (size_t)g_max_q4_blks * 16u;
        size_t s_stride = (size_t)g_max_q4_blks;
        for (int32_t t = 0; t < cnt; t++) {
            wasm_quantize_q4_act(x_batch + (size_t)t * x_stride, w->cols, w->pcols,
                                 g_q4_qxe + (size_t)t * q_stride, g_q4_qxo + (size_t)t * q_stride,
                                 g_q4_xsc + (size_t)t * s_stride);
        }
    } else if (w->qt == QUANT_T158 && w->pk.qs) {
        size_t l_stride = (size_t)g_max_t158_blks * 320u;
        size_t s_stride = (size_t)g_max_t158_blks;
        for (int32_t t = 0; t < cnt; t++) {
            wasm_build_t158_i16_lut(x_batch + (size_t)t * x_stride, w->cols,
                                    g_t158_i16_lut + (size_t)t * l_stride, g_t158_act_sc + (size_t)t * s_stride);
        }
    } else if (w->qt != QUANT_FP32) {
        for (int32_t t = 0; t < cnt; t++) {
            wasm_gemv(w, x_batch + (size_t)t * x_stride, y_batch + (size_t)t * y_stride);
        }
        return;
    }
#ifdef __wasm_atomics__
    if (g_pool.n_threads > 1 && w->rows > POOL_UNIT_ROWS) {
        g_pool.w0 = w;
        g_pool.x0 = x_batch;
        g_pool.y0 = y_batch;
        g_pool.x_stride = x_stride;
        g_pool.y_stride = y_stride;
        g_pool.cnt = cnt;
        wasm_pool_dispatch(POOL_JOB_GEMM_BATCH, (w->rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS);
        return;
    }
#endif
    wasm_gemm_batch_range_prepped(w, x_batch, x_stride, y_batch, y_stride, cnt, 0, w->rows);
}
#endif /* __wasm_simd128__ */
