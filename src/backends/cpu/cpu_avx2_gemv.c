#include "backends/cpu/cpu_avx2_internal.h"

#if SIL_HAVE_X86_AVX2

float gemv_q4_0_row_f32(const SilMatrix* w, const float* x, int32_t r) {
    int32_t nb = w->padded_cols / 32;
    int32_t row_qb = w->padded_cols / 2;
    const uint8_t* qrow = w->qs + (size_t)r * (size_t)row_qb;
    const uint16_t* srow = w->scales + (size_t)r * (size_t)nb;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8   = _mm_set1_epi8(8);
    __m256 acc = _mm256_setzero_ps();
    for (int32_t b = 0; b < nb; b++) {
        float sc = f16_to_f32_fast(srow[b]);
        __m128i raw = _mm_loadu_si128((const __m128i*)(qrow + (size_t)b * 16u));
        __m128i lo  = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), bias8);
        __m128i hi  = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), bias8);
        /* Interleave back to [q0, q1, q2, q3, ...] matching silicon_format.c */
        __m128i i0  = _mm_unpacklo_epi8(lo, hi);
        __m128i i1  = _mm_unpackhi_epi8(lo, hi);
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i0));
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(i0, 8)));
        __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i1));
        __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(i1, 8)));
        const float* xb = x + (size_t)b * 32u;
        __m256 bs = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0));
        bs = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8),  bs);
        bs = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), bs);
        bs = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), bs);
        acc = _mm256_fmadd_ps(bs, _mm256_set1_ps(sc), acc);
    }
    return hsum256_ps(acc);
}

/* Fast Q4_0 using unsigned nibbles (0..15) x signed int8 activations via AVX-VNNI vpdpbusd */
float gemv_q4_0_row_vnni(const SilMatrix* w, const int8_t* xq,
                                       const float* xsc, const int32_t* xsum, int32_t r) {
    int32_t nb = w->padded_cols / 32;
    int32_t row_qb = w->padded_cols / 2;
    const uint8_t* qrow = w->qs + (size_t)r * (size_t)row_qb;
    const uint16_t* srow = w->scales + (size_t)r * (size_t)nb;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    float tot = 0.0f;
    for (int32_t b = 0; b < nb; b++) {
        __m128i raw = _mm_loadu_si128((const __m128i*)(qrow + (size_t)b * 16u));
        __m128i lo  = _mm_and_si128(raw, mask_lo);
        __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
        __m256i wu  = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
        __m256i xs  = _mm256_loadu_si256((const __m256i*)(xq + (size_t)b * 32u));
        __m256i acc_i;
#if SIL_HAVE_X86_AVXVNNI
        acc_i = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xs);
        (void)ones16;
#else
        __m256i p16 = _mm256_maddubs_epi16(wu, xs);
        acc_i = _mm256_madd_epi16(p16, ones16);
#endif
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc_i), _mm256_extracti128_si256(acc_i, 1));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
        int32_t dot = _mm_cvtsi128_si32(s128) - 8 * xsum[b];
        tot += (float)dot * f16_to_f32_fast(srow[b]) * xsc[b];
    }
    return tot;
}

static inline float q4_0_vnni_block(const uint8_t* qp, uint16_t sc_h, __m256i xs,
                                    int32_t bias, float xsf, __m128i mask_lo, __m256i ones16) {
    __m128i raw = _mm_loadu_si128((const __m128i*)qp);
    __m128i lo  = _mm_and_si128(raw, mask_lo);
    __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);
    __m256i wu  = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
#if SIL_HAVE_X86_AVXVNNI
    __m256i acc_i = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xs);
    (void)ones16;
#else
    __m256i acc_i = _mm256_madd_epi16(_mm256_maddubs_epi16(wu, xs), ones16);
#endif
    __m128i a128 = _mm_add_epi32(_mm256_castsi256_si128(acc_i), _mm256_extracti128_si256(acc_i, 1));
    a128 = _mm_add_epi32(a128, _mm_srli_si128(a128, 8));
    a128 = _mm_add_epi32(a128, _mm_srli_si128(a128, 4));
    return (float)(_mm_cvtsi128_si32(a128) - bias) * f16_to_f32_fast(sc_h) * xsf;
}

void avx2_gemv_q4_0_rows_vnni(const SilMatrix* w, const int8_t* xq,
                                const float* xsc, const int32_t* xsum,
                                float* y, int32_t r0, int32_t r1) {
    int32_t nb = w->padded_cols / 32;
    int32_t row_qb = w->padded_cols / 2;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    int32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* q0 = w->qs + (size_t)(r + 0) * (size_t)row_qb;
        const uint8_t* q1 = w->qs + (size_t)(r + 1) * (size_t)row_qb;
        const uint8_t* q2 = w->qs + (size_t)(r + 2) * (size_t)row_qb;
        const uint8_t* q3 = w->qs + (size_t)(r + 3) * (size_t)row_qb;
        const uint16_t* s0 = w->scales + (size_t)(r + 0) * (size_t)nb;
        const uint16_t* s1 = w->scales + (size_t)(r + 1) * (size_t)nb;
        const uint16_t* s2 = w->scales + (size_t)(r + 2) * (size_t)nb;
        const uint16_t* s3 = w->scales + (size_t)(r + 3) * (size_t)nb;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (int32_t b = 0; b < nb; b++) {
            size_t boff = (size_t)b * 16u;
            if (b + 4 < nb) {
                size_t poff = (size_t)(b + 4) * 16u;
                _mm_prefetch((const char*)(q0 + poff), _MM_HINT_T0);
                _mm_prefetch((const char*)(q1 + poff), _MM_HINT_T0);
                _mm_prefetch((const char*)(q2 + poff), _MM_HINT_T0);
                _mm_prefetch((const char*)(q3 + poff), _MM_HINT_T0);
            }
            __m256i xs = _mm256_loadu_si256((const __m256i*)(xq + (size_t)b * 32u));
            float xsf = xsc[b];
            int32_t bias = 8 * xsum[b];
            t0 += q4_0_vnni_block(q0 + boff, s0[b], xs, bias, xsf, mask_lo, ones16);
            t1 += q4_0_vnni_block(q1 + boff, s1[b], xs, bias, xsf, mask_lo, ones16);
            t2 += q4_0_vnni_block(q2 + boff, s2[b], xs, bias, xsf, mask_lo, ones16);
            t3 += q4_0_vnni_block(q3 + boff, s3[b], xs, bias, xsf, mask_lo, ones16);
        }
        y[r + 0] = t0; y[r + 1] = t1; y[r + 2] = t2; y[r + 3] = t3;
    }
    for (; r < r1; r++) y[r] = gemv_q4_0_row_vnni(w, xq, xsc, xsum, r);
}

/* L1d-blocked exact FP32 T158 T-MAC GEMV */
void avx2_gemv_t158_rows_f32(const SilMatrix* w, const float* lut, float* y, int32_t r0, int32_t r1) {
    int32_t ng = w->padded_cols / 5;
    int32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* q0 = w->qs + (size_t)(r + 0) * (size_t)ng;
        const uint8_t* q1 = w->qs + (size_t)(r + 1) * (size_t)ng;
        const uint8_t* q2 = w->qs + (size_t)(r + 2) * (size_t)ng;
        const uint8_t* q3 = w->qs + (size_t)(r + 3) * (size_t)ng;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int32_t g0 = 0; g0 < ng; g0 += AVX2_LUT_BLOCK_G) {
            int32_t g1 = g0 + AVX2_LUT_BLOCK_G;
            if (g1 > ng) g1 = ng;
            for (int32_t g = g0; g < g1; g++) {
                const float* lg = lut + (size_t)g * 256u;
                a0 += lg[q0[g]];
                a1 += lg[q1[g]];
                a2 += lg[q2[g]];
                a3 += lg[q3[g]];
            }
        }
        y[r + 0] = a0 * f16_to_f32_fast(w->scales[r + 0]);
        y[r + 1] = a1 * f16_to_f32_fast(w->scales[r + 1]);
        y[r + 2] = a2 * f16_to_f32_fast(w->scales[r + 2]);
        y[r + 3] = a3 * f16_to_f32_fast(w->scales[r + 3]);
    }
    for (; r < r1; r++) {
        const uint8_t* qr = w->qs + (size_t)r * (size_t)ng;
        float a = 0.0f;
        for (int32_t g = 0; g < ng; g++) a += lut[(size_t)g * 256u + qr[g]];
        y[r] = a * f16_to_f32_fast(w->scales[r]);
    }
}

/* 32-row 256-bit vpshufb INT8 LUT T158 GEMV (bias=63, 2x Ivy Bridge width) */
void avx2_gemv_t158_rows_vpshufb(const T158Packed32* pw, const uint8_t* lut_u8,
                                   const float* grp_scales, float* y, int32_t r0, int32_t r1) {
    int32_t b0 = r0 >> 5;
    int32_t b1 = (r1 + 31) >> 5;
    if (b1 > pw->n_blocks) b1 = pw->n_blocks;
    int32_t n_pbytes = pw->n_pbytes;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones_i8 = _mm256_set1_epi8(1);
    const __m256i ones_16 = _mm256_set1_epi16(1);

    for (int32_t rb = b0; rb < b1; rb++) {
        const uint8_t* blk = pw->data + (size_t)rb * (size_t)n_pbytes * 32u;
        __m256 f0 = _mm256_setzero_ps();
        __m256 f1 = _mm256_setzero_ps();
        __m256 f2 = _mm256_setzero_ps();
        __m256 f3 = _mm256_setzero_ps();

        int32_t n_grps = (n_pbytes + AVX2_VPSHUFB_GRP_PB - 1) / AVX2_VPSHUFB_GRP_PB;
        for (int32_t g = 0; g < n_grps; g++) {
            int32_t pb0 = g * AVX2_VPSHUFB_GRP_PB;
            int32_t pb1 = pb0 + AVX2_VPSHUFB_GRP_PB;
            if (pb1 > n_pbytes) pb1 = n_pbytes;
            int32_t cnt = pb1 - pb0;
            /* Accumulate pair sums in int16 (max 64 * 250 = 16000 < 32767) */
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            int32_t pb = pb0;
            for (; pb + 2 <= pb1; pb += 2) {
                if (pb + 4 < n_pbytes) {
                    _mm_prefetch((const char*)(blk + (size_t)(pb + 4) * 32u), _MM_HINT_T0);
                }
                const uint8_t* wp0 = blk + (size_t)pb * 32u;
                const uint8_t* wp1 = blk + (size_t)(pb + 1) * 32u;
                __m256i raw0 = _mm256_loadu_si256((const __m256i*)wp0);
                __m256i raw1 = _mm256_loadu_si256((const __m256i*)wp1);
                __m256i l00 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut_u8 + ((size_t)pb * 2u + 0u) * 16u)));
                __m256i l01 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut_u8 + ((size_t)pb * 2u + 1u) * 16u)));
                __m256i l10 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut_u8 + ((size_t)(pb + 1) * 2u + 0u) * 16u)));
                __m256i l11 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut_u8 + ((size_t)(pb + 1) * 2u + 1u) * 16u)));
                __m256i s0 = _mm256_add_epi8(
                    _mm256_shuffle_epi8(l00, _mm256_and_si256(raw0, mask_lo)),
                    _mm256_shuffle_epi8(l01, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask_lo)));
                __m256i s1 = _mm256_add_epi8(
                    _mm256_shuffle_epi8(l10, _mm256_and_si256(raw1, mask_lo)),
                    _mm256_shuffle_epi8(l11, _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask_lo)));
                acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(s0, s1), ones_i8));
                acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(s0, s1), ones_i8));
            }
            for (; pb < pb1; pb++) {
                const uint8_t* wp0 = blk + (size_t)pb * 32u;
                __m256i raw0 = _mm256_loadu_si256((const __m256i*)wp0);
                __m256i l00 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut_u8 + ((size_t)pb * 2u + 0u) * 16u)));
                __m256i l01 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(lut_u8 + ((size_t)pb * 2u + 1u) * 16u)));
                __m256i s0 = _mm256_add_epi8(
                    _mm256_shuffle_epi8(l00, _mm256_and_si256(raw0, mask_lo)),
                    _mm256_shuffle_epi8(l01, _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask_lo)));
                __m256i z = _mm256_setzero_si256();
                acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(s0, z), ones_i8));
                acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(s0, z), ones_i8));
            }
            (void)ones_16;
            /* Note lane layout after unpacklo/hi inside 128-bit lanes:
             * acc0 lo128 = rows 0..7   (int16), acc0 hi128 = rows 16..23 (int16)
             * acc1 lo128 = rows 8..15  (int16), acc1 hi128 = rows 24..31 (int16) */
            __m256i bias = _mm256_set1_epi32(cnt * 2 * 63);
            __m256 gsc = _mm256_set1_ps(grp_scales[g]);
            __m256i i0 = _mm256_sub_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc0)), bias);
            __m256i i1 = _mm256_sub_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc1)), bias);
            __m256i i2 = _mm256_sub_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc0, 1)), bias);
            __m256i i3 = _mm256_sub_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc1, 1)), bias);
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i0), gsc, f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i1), gsc, f1);
            f2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i2), gsc, f2);
            f3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(i3), gsc, f3);
        }
        const float* rs = pw->row_scales + (size_t)rb * 32u;
        f0 = _mm256_mul_ps(f0, _mm256_loadu_ps(rs + 0));
        f1 = _mm256_mul_ps(f1, _mm256_loadu_ps(rs + 8));
        f2 = _mm256_mul_ps(f2, _mm256_loadu_ps(rs + 16));
        f3 = _mm256_mul_ps(f3, _mm256_loadu_ps(rs + 24));
        int32_t base = rb * 32;
        if (base + 32 <= pw->rows && base >= r0 && base + 32 <= r1) {
            _mm256_storeu_ps(y + base + 0,  f0);
            _mm256_storeu_ps(y + base + 8,  f1);
            _mm256_storeu_ps(y + base + 16, f2);
            _mm256_storeu_ps(y + base + 24, f3);
        } else {
            float tmp[32];
            _mm256_storeu_ps(tmp + 0,  f0);
            _mm256_storeu_ps(tmp + 8,  f1);
            _mm256_storeu_ps(tmp + 16, f2);
            _mm256_storeu_ps(tmp + 24, f3);
            for (int32_t i = 0; i < 32; i++) {
                int32_t rr = base + i;
                if (rr >= r0 && rr < r1 && rr < pw->rows) y[rr] = tmp[i];
            }
        }
    }
}

/* Exact sparse column-major W2^T (active fraction <= 40%) */
void avx2_gemv_t158_sparse_col(const T158SparseCol* sp, const float* hb,
                                 const int32_t* active, int32_t na, float* y) {
    int32_t rows = sp->rows;
    int32_t pad = sp->pad_rows;
    memset(y, 0, (size_t)rows * sizeof(float));
    for (int32_t i = 0; i < na; i++) {
        int32_t c = active[i];
        float hv = hb[c];
        __m256 hvec = _mm256_set1_ps(hv);
        const int8_t* col = sp->col_major + (size_t)c * (size_t)pad;
        for (int32_t r = 0; r < pad; r += 8) {
            __m128i w8 = _mm_loadl_epi64((const __m128i*)(col + r));
            __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
            __m256 yv = _mm256_loadu_ps(y + r);
            _mm256_storeu_ps(y + r, _mm256_fmadd_ps(wf, hvec, yv));
        }
    }
    for (int32_t r = 0; r < rows; r += 8) {
        if (r + 8 <= rows) {
            _mm256_storeu_ps(y + r, _mm256_mul_ps(_mm256_loadu_ps(y + r), _mm256_loadu_ps(sp->row_scales + r)));
        } else {
            for (int32_t rr = r; rr < rows; rr++) y[rr] *= sp->row_scales[rr];
        }
    }
}

void avx2_dispatch_gemv_range(const SilAvx2State* st, const SilMatrix* w, const T158Packed32* pw,
                                const float* x, float* y, int32_t r0, int32_t r1) {
    if (r0 >= r1) return;
    if (w->quant_type == SIL_QUANT_FP32) {
        avx2_gemv_fp32_rows(w, x, y, r0, r1);
    } else if (w->quant_type == SIL_QUANT_FP16) {
        avx2_gemv_fp16_rows(w, x, y, r0, r1);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        if (st->fast_vnni) {
            avx2_gemv_q4_0_rows_vnni(w, st->xq_i8, st->xq_scales, st->xq_sums, y, r0, r1);
        } else {
            for (int32_t r = r0; r < r1; r++) y[r] = gemv_q4_0_row_f32(w, x, r);
        }
    } else {
        if (st->fast_vnni && pw && pw->data) {
            avx2_gemv_t158_rows_vpshufb(pw, st->i8_lut_u8, st->i8_pair_scales, y, r0, r1);
        } else {
            avx2_gemv_t158_rows_f32(w, st->t158_lut, y, r0, r1);
        }
    }
}

/* ---------------- Vectorized RMSNorm / Attention / Residual ---------------- */


#endif /* SIL_HAVE_X86_AVX2 */
