/* Shale WASM SIMD128 T158 packed swizzle, sparse W3 LUT, and sparse W2^T column kernels. */
#include "wasm_internal.h"

#ifdef __wasm_simd128__
void wasm_eval_t158_packed_range(const Mat* w, const uint8_t* lut_i16, const float* act_scales,
                                 float* y, int32_t rb_start, int32_t rb_end) {
    const PackedT158* pm = &w->pk;
    const v128_t mask0f = wasm_i8x16_splat(0x0F);
    int32_t n_blocks = pm->n_blocks, n_quads = pm->n_quads, rows = w->rows;
    if (rb_end > pm->n_rb) rb_end = pm->n_rb;
    float tmp[32];

    int32_t rb = rb_start;
    /* 2-row-block (32 rows) inner loop sharing LUT vector loads */
    for (; rb + 1 < rb_end; rb += 2) {
        const uint8_t* base0 = pm->qs + (size_t)rb * (size_t)n_quads * 16u;
        const uint8_t* base1 = base0 + (size_t)n_quads * 16u;
        v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f), a2 = wasm_f32x4_splat(0.0f), a3 = wasm_f32x4_splat(0.0f);
        v128_t b0 = wasm_f32x4_splat(0.0f), b1 = wasm_f32x4_splat(0.0f), b2 = wasm_f32x4_splat(0.0f), b3 = wasm_f32x4_splat(0.0f);

        for (int32_t blk = 0; blk < n_blocks; blk++) {
            float sc = act_scales[blk];
            if (sc == 0.0f) continue;
            const uint8_t* lp = lut_i16 + (size_t)blk * 320u;
            const uint8_t* wp0 = base0 + (size_t)blk * 5u * 16u;
            const uint8_t* wp1 = base1 + (size_t)blk * 5u * 16u;
            v128_t s0_0 = wasm_i32x4_splat(0), s0_1 = wasm_i32x4_splat(0), s0_2 = wasm_i32x4_splat(0), s0_3 = wasm_i32x4_splat(0);
            v128_t s1_0 = wasm_i32x4_splat(0), s1_1 = wasm_i32x4_splat(0), s1_2 = wasm_i32x4_splat(0), s1_3 = wasm_i32x4_splat(0);
            for (int32_t q = 0; q < 5; q++) {
                v128_t l0_lo = wasm_v128_load(lp + q * 64 + 0);
                v128_t l0_hi = wasm_v128_load(lp + q * 64 + 16);
                v128_t l1_lo = wasm_v128_load(lp + q * 64 + 32);
                v128_t l1_hi = wasm_v128_load(lp + q * 64 + 48);
                T158_SWIZZLE_QUAD_I32(wp0 + q * 16, l0_lo, l0_hi, l1_lo, l1_hi, mask0f, s0_0, s0_1, s0_2, s0_3);
                T158_SWIZZLE_QUAD_I32(wp1 + q * 16, l0_lo, l0_hi, l1_lo, l1_hi, mask0f, s1_0, s1_1, s1_2, s1_3);
            }
            v128_t vsc = wasm_f32x4_splat(sc);
            T158_I32_TO_F32_ACC(s0_0, s0_1, s0_2, s0_3, vsc, a0, a1, a2, a3);
            T158_I32_TO_F32_ACC(s1_0, s1_1, s1_2, s1_3, vsc, b0, b1, b2, b3);
        }
        wasm_v128_store(tmp + 0,  a0); wasm_v128_store(tmp + 4,  a1);
        wasm_v128_store(tmp + 8,  a2); wasm_v128_store(tmp + 12, a3);
        wasm_v128_store(tmp + 16, b0); wasm_v128_store(tmp + 20, b1);
        wasm_v128_store(tmp + 24, b2); wasm_v128_store(tmp + 28, b3);
        int32_t rbase = rb * 16;
        int32_t rn = (rbase + 32 <= rows) ? 32 : (rows - rbase);
        for (int32_t i = 0; i < rn; i++) y[rbase + i] = tmp[i] * wasm_fp16_to_fp32(w->sc[rbase + i]);
    }

    for (; rb < rb_end; rb++) {
        const uint8_t* base0 = pm->qs + (size_t)rb * (size_t)n_quads * 16u;
        v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f), a2 = wasm_f32x4_splat(0.0f), a3 = wasm_f32x4_splat(0.0f);
        for (int32_t blk = 0; blk < n_blocks; blk++) {
            float sc = act_scales[blk];
            if (sc == 0.0f) continue;
            const uint8_t* lp = lut_i16 + (size_t)blk * 320u;
            const uint8_t* wp0 = base0 + (size_t)blk * 5u * 16u;
            v128_t s0_0 = wasm_i32x4_splat(0), s0_1 = wasm_i32x4_splat(0), s0_2 = wasm_i32x4_splat(0), s0_3 = wasm_i32x4_splat(0);
            for (int32_t q = 0; q < 5; q++) {
                v128_t l0_lo = wasm_v128_load(lp + q * 64 + 0);
                v128_t l0_hi = wasm_v128_load(lp + q * 64 + 16);
                v128_t l1_lo = wasm_v128_load(lp + q * 64 + 32);
                v128_t l1_hi = wasm_v128_load(lp + q * 64 + 48);
                T158_SWIZZLE_QUAD_I32(wp0 + q * 16, l0_lo, l0_hi, l1_lo, l1_hi, mask0f, s0_0, s0_1, s0_2, s0_3);
            }
            v128_t vsc = wasm_f32x4_splat(sc);
            T158_I32_TO_F32_ACC(s0_0, s0_1, s0_2, s0_3, vsc, a0, a1, a2, a3);
        }
        wasm_v128_store(tmp + 0, a0); wasm_v128_store(tmp + 4, a1);
        wasm_v128_store(tmp + 8, a2); wasm_v128_store(tmp + 12, a3);
        int32_t rbase = rb * 16;
        int32_t rn = (rbase + 16 <= rows) ? 16 : (rows - rbase);
        for (int32_t i = 0; i < rn; i++) y[rbase + i] = tmp[i] * wasm_fp16_to_fp32(w->sc[rbase + i]);
    }
}

void wasm_eval_t158_packed_mat(const Mat* w, const uint8_t* lut_i16, const float* act_scales, float* y) {
    wasm_eval_t158_packed_range(w, lut_i16, act_scales, y, 0, w->pk.n_rb);
}

/* Exact ReLU^2 gate-driven sparse W3 evaluation: compacts active rows (`hb[r] > 0`) into 32-row batches
 * and runs 4-row-unrolled 16 KB L1d-blocked T-MAC lookups, skipping 100% of dead W3 rows (~80% on Shale). */
void wasm_eval_t158_sparse_w3_batch(const Mat* w3, const float* lut, float* hb,
                                    const int32_t* act, int32_t na) {
    int32_t ng = w3->pcols / 5;
    float acc[32];
    for (int32_t i = 0; i < na; i++) acc[i] = 0.0f;
    for (int32_t g0 = 0; g0 < ng; g0 += 16) {
        int32_t g_end = (g0 + 16 <= ng) ? (g0 + 16) : ng;
        int32_t i = 0;
        for (; i + 3 < na; i += 4) {
            const uint8_t* q0 = w3->qs + (size_t)act[i + 0] * (size_t)ng;
            const uint8_t* q1 = w3->qs + (size_t)act[i + 1] * (size_t)ng;
            const uint8_t* q2 = w3->qs + (size_t)act[i + 2] * (size_t)ng;
            const uint8_t* q3 = w3->qs + (size_t)act[i + 3] * (size_t)ng;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int32_t g = g0; g < g_end; g++) {
                const float* lg = lut + ((size_t)g << 8);
                a0 += lg[q0[g]]; a1 += lg[q1[g]]; a2 += lg[q2[g]]; a3 += lg[q3[g]];
            }
            acc[i + 0] += a0; acc[i + 1] += a1; acc[i + 2] += a2; acc[i + 3] += a3;
        }
        for (; i < na; i++) {
            const uint8_t* qr = w3->qs + (size_t)act[i] * (size_t)ng;
            float s = 0.0f;
            for (int32_t g = g0; g < g_end; g++) s += lut[((size_t)g << 8) + qr[g]];
            acc[i] += s;
        }
    }
    for (int32_t i = 0; i < na; i++) {
        int32_t r = act[i];
        float g = hb[r];
        hb[r] = (g * g) * (acc[i] * wasm_fp16_to_fp32(w3->sc[r]));
    }
}

uint64_t wasm_eval_t158_sparse_w3_lut(const Mat* w3, const float* xb, float* lut, float* hb) {
    int32_t rows = w3->rows;
    uint64_t zeros = 0;
    int32_t act[32];
    int32_t na = 0;
    int lut_ready = 0;

    for (int32_t rr = 0; rr <= rows; rr++) {
        if (rr < rows) {
            if (hb[rr] <= 0.0f) { hb[rr] = 0.0f; zeros++; continue; }
            act[na++] = rr;
            if (na < 32) continue;
        }
        if (na == 0) continue;
        if (!lut_ready) { wasm_build_lut(xb, w3->cols, lut); lut_ready = 1; }
        wasm_eval_t158_sparse_w3_batch(w3, lut, hb, act, na);
        na = 0;
    }
    return zeros;
}

/* Exact FP32 Dual-Side Sparse W2^T column accumulation (`hb` has `na` active non-zeros). */
void wasm_gemv_w2_sparse_col_range(const int8_t* w2t, const uint16_t* scales,
                                   const int32_t* nz_idx, const float* nz_val, int32_t na,
                                   int32_t r_start, int32_t r_end, int32_t stride, float* y_out) {
    float tmp[64];
    int32_t rb = r_start;
    #define SPW2_16(off, f0, f1, f2, f3) do { \
        v128_t _m = wasm_v128_load(col + (off)); \
        v128_t _ml = wasm_i16x8_extend_low_i8x16(_m); \
        v128_t _mh = wasm_i16x8_extend_high_i8x16(_m); \
        f0 = wasm_f32x4_add(f0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(_ml)), vh)); \
        f1 = wasm_f32x4_add(f1, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(_ml)), vh)); \
        f2 = wasm_f32x4_add(f2, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(_mh)), vh)); \
        f3 = wasm_f32x4_add(f3, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(_mh)), vh)); \
    } while (0)

    for (; rb + 63 < r_end; rb += 64) {
        v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f), a2 = wasm_f32x4_splat(0.0f), a3 = wasm_f32x4_splat(0.0f);
        v128_t a4 = wasm_f32x4_splat(0.0f), a5 = wasm_f32x4_splat(0.0f), a6 = wasm_f32x4_splat(0.0f), a7 = wasm_f32x4_splat(0.0f);
        v128_t a8 = wasm_f32x4_splat(0.0f), a9 = wasm_f32x4_splat(0.0f), a10 = wasm_f32x4_splat(0.0f), a11 = wasm_f32x4_splat(0.0f);
        v128_t a12 = wasm_f32x4_splat(0.0f), a13 = wasm_f32x4_splat(0.0f), a14 = wasm_f32x4_splat(0.0f), a15 = wasm_f32x4_splat(0.0f);
        for (int32_t k = 0; k < na; k++) {
            const int8_t* col = w2t + (size_t)nz_idx[k] * (size_t)stride + rb;
            v128_t vh = wasm_f32x4_splat(nz_val[k]);
            SPW2_16(0,  a0,  a1,  a2,  a3);
            SPW2_16(16, a4,  a5,  a6,  a7);
            SPW2_16(32, a8,  a9,  a10, a11);
            SPW2_16(48, a12, a13, a14, a15);
        }
        wasm_v128_store(tmp + 0,  a0);  wasm_v128_store(tmp + 4,  a1);  wasm_v128_store(tmp + 8,  a2);  wasm_v128_store(tmp + 12, a3);
        wasm_v128_store(tmp + 16, a4);  wasm_v128_store(tmp + 20, a5);  wasm_v128_store(tmp + 24, a6);  wasm_v128_store(tmp + 28, a7);
        wasm_v128_store(tmp + 32, a8);  wasm_v128_store(tmp + 36, a9);  wasm_v128_store(tmp + 40, a10); wasm_v128_store(tmp + 44, a11);
        wasm_v128_store(tmp + 48, a12); wasm_v128_store(tmp + 52, a13); wasm_v128_store(tmp + 56, a14); wasm_v128_store(tmp + 60, a15);
        for (int32_t i = 0; i < 64; i++) y_out[rb + i] = tmp[i] * wasm_fp16_to_fp32(scales[rb + i]);
    }
    for (; rb < r_end; rb += 16) {
        v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f), a2 = wasm_f32x4_splat(0.0f), a3 = wasm_f32x4_splat(0.0f);
        for (int32_t k = 0; k < na; k++) {
            const int8_t* col = w2t + (size_t)nz_idx[k] * (size_t)stride + rb;
            v128_t vh = wasm_f32x4_splat(nz_val[k]);
            SPW2_16(0, a0, a1, a2, a3);
        }
        wasm_v128_store(tmp + 0, a0); wasm_v128_store(tmp + 4, a1);
        wasm_v128_store(tmp + 8, a2); wasm_v128_store(tmp + 12, a3);
        int32_t rn = (rb + 16 <= r_end) ? 16 : (r_end - rb);
        for (int32_t i = 0; i < rn; i++) y_out[rb + i] = tmp[i] * wasm_fp16_to_fp32(scales[rb + i]);
    }
    #undef SPW2_16
}

void wasm_gemv_w2_sparse_col_simd(const int8_t* w2t, const uint16_t* scales,
                                  const int32_t* nz_idx, const float* nz_val, int32_t na,
                                  int32_t d_model, int32_t stride, float* y_out) {
    wasm_gemv_w2_sparse_col_range(w2t, scales, nz_idx, nz_val, na, 0, d_model, stride, y_out);
}
#else
/* Keep translation unit non-empty under scalar (non-SIMD) builds. */
#endif /* __wasm_simd128__ */

/* L1d-blocked 32-row x 16-group T158 FP32 LUT GEMV (fallback when packed tiles are omitted or WASM_SIMD=0) */
void wasm_gemv_t158_lut_range(const Mat* w, const float* lut, float* y, int32_t r_start, int32_t r_end) {
    int32_t ng = w->pcols / 5;
    if (r_end > w->rows) r_end = w->rows;
    float acc[32];
    for (int32_t rb = r_start; rb < r_end; rb += 32) {
        int32_t rn = (rb + 32 <= r_end) ? 32 : (r_end - rb);
        for (int32_t i = 0; i < rn; i++) acc[i] = 0.0f;
        for (int32_t g0 = 0; g0 < ng; g0 += 16) {
            int32_t g_end = (g0 + 16 <= ng) ? (g0 + 16) : ng;
            int32_t i = 0;
            for (; i + 3 < rn; i += 4) {
                const uint8_t* q0 = w->qs + (size_t)(rb + i + 0) * ng;
                const uint8_t* q1 = q0 + ng;
                const uint8_t* q2 = q1 + ng;
                const uint8_t* q3 = q2 + ng;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int32_t g = g0; g < g_end; g++) {
                    const float* lg = lut + ((size_t)g << 8);
                    a0 += lg[q0[g]]; a1 += lg[q1[g]]; a2 += lg[q2[g]]; a3 += lg[q3[g]];
                }
                acc[i + 0] += a0; acc[i + 1] += a1; acc[i + 2] += a2; acc[i + 3] += a3;
            }
            for (; i < rn; i++) {
                const uint8_t* qr = w->qs + (size_t)(rb + i) * ng;
                float s = 0.0f;
                for (int32_t g = g0; g < g_end; g++) s += lut[((size_t)g << 8) + qr[g]];
                acc[i] += s;
            }
        }
        for (int32_t i = 0; i < rn; i++) y[rb + i] = acc[i] * wasm_fp16_to_fp32(w->sc[rb + i]);
    }
}

void wasm_gemv_t158_lut_blocked(const Mat* w, const float* lut, float* y) {
    wasm_gemv_t158_lut_range(w, lut, y, 0, w->rows);
}
