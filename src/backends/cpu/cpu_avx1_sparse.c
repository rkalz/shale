#include "backends/cpu/cpu_avx1_internal.h"

#if SIL_HAVE_X86_AVX1

void cpu_avx1_gemv_fp32_sparse_glu_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    const float* gate = ctx->gate;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t cols = w->cols;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    for (int32_t r = r0; r < r1; r++) {
        float g = gate[r];
        if (g <= 0.0f) { y[r] = 0.0f; continue; }
        const float* row = w->f32 + (size_t)r * cols;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 15 < cols; c += 16) {
            _mm_prefetch((const char*)(row + c + 64), _MM_HINT_T0);
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(row + c),     _mm256_loadu_ps(x + c)));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(row + c + 8), _mm256_loadu_ps(x + c + 8)));
        }
        float sum = hsum_avx(_mm256_add_ps(acc0, acc1));
        for (; c < cols; c++) sum += row[c] * x[c];
        y[r] = (g * g) * sum;
    }
    _mm256_zeroupper();
}

void cpu_avx1_gemv_q4_0_sparse_glu_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    const float* gate = ctx->gate;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t pcols = w->padded_cols;
    int32_t nb = pcols / 32;
    int32_t row_qbytes = pcols / 2;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8  = _mm_set1_epi8(8);

    int32_t act[256];
    int32_t na = 0;
    for (int32_t rr = r0; rr <= r1; rr++) {
        if (rr < r1) {
            if (gate[rr] <= 0.0f) { y[rr] = 0.0f; continue; }
            act[na++] = rr;
            if (na < 256) continue;
        }
        int32_t i = 0;
        for (; i + 1 < na; i += 2) {
            int32_t ra = act[i], rb = act[i + 1];
            const uint8_t* qrow0 = w->qs + (size_t)ra * row_qbytes;
            const uint8_t* qrow1 = w->qs + (size_t)rb * row_qbytes;
            const uint16_t* srow0 = w->scales + (size_t)ra * nb;
            const uint16_t* srow1 = w->scales + (size_t)rb * nb;
            float tot0 = 0.0f, tot1 = 0.0f;
            for (int32_t b = 0; b < nb; b++) {
                const float* xb = x + b * 32;
                __m256 xv0 = _mm256_loadu_ps(xb + 0);
                __m256 xv1 = _mm256_loadu_ps(xb + 8);
                __m256 xv2 = _mm256_loadu_ps(xb + 16);
                __m256 xv3 = _mm256_loadu_ps(xb + 24);

                __m128i raw0 = _mm_loadu_si128((const __m128i*)(qrow0 + b * 16));
                __m128i lo0 = _mm_sub_epi8(_mm_and_si128(raw0, mask0f), bias8);
                __m128i hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw0, 4), mask0f), bias8);
                __m128i a0_15 = _mm_unpacklo_epi8(lo0, hi0);
                __m128i a16_31 = _mm_unpackhi_epi8(lo0, hi0);

                __m128i raw1 = _mm_loadu_si128((const __m128i*)(qrow1 + b * 16));
                __m128i lo1 = _mm_sub_epi8(_mm_and_si128(raw1, mask0f), bias8);
                __m128i hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw1, 4), mask0f), bias8);
                __m128i b0_15 = _mm_unpacklo_epi8(lo1, hi1);
                __m128i b16_31 = _mm_unpackhi_epi8(lo1, hi1);

                #define Q4_DOT_SPARSE(w015, w1631, out_sum) do { \
                    __m256 fw0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w015))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 4))), 1); \
                    __m256 fw1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 12))), 1); \
                    __m256 fw2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w1631))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 4))), 1); \
                    __m256 fw3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 12))), 1); \
                    __m256 bs = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(fw0, xv0), _mm256_mul_ps(fw1, xv1)), \
                                              _mm256_add_ps(_mm256_mul_ps(fw2, xv2), _mm256_mul_ps(fw3, xv3))); \
                    out_sum += hsum_avx(bs); \
                } while(0)

                float d0 = 0.0f, d1 = 0.0f;
                Q4_DOT_SPARSE(a0_15, a16_31, d0);
                Q4_DOT_SPARSE(b0_15, b16_31, d1);
                #undef Q4_DOT_SPARSE
                tot0 += d0 * _cvtsh_ss(srow0[b]);
                tot1 += d1 * _cvtsh_ss(srow1[b]);
            }
            float ga = gate[ra], gb = gate[rb];
            y[ra] = (ga * ga) * tot0;
            y[rb] = (gb * gb) * tot1;
        }
        for (; i < na; i++) {
            int32_t ra = act[i];
            const uint8_t* qrow = w->qs + (size_t)ra * row_qbytes;
            const uint16_t* srow = w->scales + (size_t)ra * nb;
            float total = 0.0f;
            for (int32_t b = 0; b < nb; b++) {
                const float* xb = x + b * 32;
                __m128i raw = _mm_loadu_si128((const __m128i*)(qrow + b * 16));
                __m128i lo_b = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
                __m128i hi_b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);
                __m128i w0_15  = _mm_unpacklo_epi8(lo_b, hi_b);
                __m128i w16_31 = _mm_unpackhi_epi8(lo_b, hi_b);
                __m256 fw0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w0_15))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 4))), 1);
                __m256 fw1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 12))), 1);
                __m256 fw2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w16_31))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 4))), 1);
                __m256 fw3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 12))), 1);
                __m256 bsum = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(fw0, _mm256_loadu_ps(xb + 0)), _mm256_mul_ps(fw1, _mm256_loadu_ps(xb + 8))),
                                            _mm256_add_ps(_mm256_mul_ps(fw2, _mm256_loadu_ps(xb + 16)), _mm256_mul_ps(fw3, _mm256_loadu_ps(xb + 24))));
                total += hsum_avx(bsum) * _cvtsh_ss(srow[b]);
            }
            float ga = gate[ra];
            y[ra] = (ga * ga) * total;
        }
        na = 0;
    }
    _mm256_zeroupper();
}

void cpu_avx1_gemv_t158_sparse_glu_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* lut = ctx->lut;
    const float* gate = ctx->gate;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t ng = w->padded_cols / 5;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    int32_t act[32];
    float acc[32];
    int32_t na = 0;
    for (int32_t rr = r0; rr <= r1; rr++) {
        if (rr < r1) {
            if (gate[rr] <= 0.0f) { y[rr] = 0.0f; continue; }
            act[na++] = rr;
            if (na < 32) continue;
        }
        if (na == 0) continue;
        for (int32_t i = 0; i < na; i++) acc[i] = 0.0f;

        for (int32_t g0 = 0; g0 < ng; g0 += 16) {
            int32_t g_end = (g0 + 16 <= ng) ? (g0 + 16) : ng;
            int32_t i = 0;
            for (; i + 3 < na; i += 4) {
                const uint8_t* q0 = w->qs + (size_t)act[i + 0] * ng;
                const uint8_t* q1 = w->qs + (size_t)act[i + 1] * ng;
                const uint8_t* q2 = w->qs + (size_t)act[i + 2] * ng;
                const uint8_t* q3 = w->qs + (size_t)act[i + 3] * ng;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                for (int32_t g = g0; g < g_end; g += 4) {
                    const float* l0 = lut + ((size_t)(g + 0) << 8);
                    const float* l1 = lut + ((size_t)(g + 1) << 8);
                    const float* l2 = lut + ((size_t)(g + 2) << 8);
                    const float* l3 = lut + ((size_t)(g + 3) << 8);
                    a0 += l0[q0[g + 0]] + l1[q0[g + 1]]; b0 += l2[q0[g + 2]] + l3[q0[g + 3]];
                    a1 += l0[q1[g + 0]] + l1[q1[g + 1]]; b1 += l2[q1[g + 2]] + l3[q1[g + 3]];
                    a2 += l0[q2[g + 0]] + l1[q2[g + 1]]; b2 += l2[q2[g + 2]] + l3[q2[g + 3]];
                    a3 += l0[q3[g + 0]] + l1[q3[g + 1]]; b3 += l2[q3[g + 2]] + l3[q3[g + 3]];
                }
                acc[i + 0] += a0 + b0;
                acc[i + 1] += a1 + b1;
                acc[i + 2] += a2 + b2;
                acc[i + 3] += a3 + b3;
            }
            for (; i < na; i++) {
                const uint8_t* qrow = w->qs + (size_t)act[i] * ng;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int32_t g = g0; g + 3 < g_end; g += 4) {
                    const float* lb = lut + ((size_t)g << 8);
                    const uint8_t* q = qrow + g;
                    s0 += lb[(0 << 8) + q[0]];
                    s1 += lb[(1 << 8) + q[1]];
                    s2 += lb[(2 << 8) + q[2]];
                    s3 += lb[(3 << 8) + q[3]];
                }
                acc[i] += (s0 + s1) + (s2 + s3);
            }
        }
        for (int32_t i = 0; i < na; i++) {
            int32_t ra = act[i];
            float ga = gate[ra];
            y[ra] = (ga * ga) * (acc[i] * _cvtsh_ss(w->scales[ra]));
        }
        na = 0;
    }
}


void cpu_avx1_gemv_w2_sparse_col_t158_worker(void* vctx, int tid, int nthreads) {
    CpuW2SparseCtx* ctx = (CpuW2SparseCtx*)vctx;
    int32_t d = ctx->d_model;
    int32_t nvec = (d + 7) >> 3;
    int32_t v0 = (nvec * tid) / nthreads;
    int32_t v1 = (nvec * (tid + 1)) / nthreads;
    int32_t r0 = v0 << 3;
    int32_t r1 = v1 << 3;
    if (r1 > d) r1 = d;
    if (r0 >= r1) return;

    const int8_t* w2t = ctx->w2t;
    const uint16_t* scales = ctx->scales;
    const int32_t* nz_idx = ctx->nz_idx;
    const float* nz_val = ctx->nz_val;
    float* x_out = ctx->x_out;
    int32_t stride = ctx->stride;
    int32_t na = ctx->na;

    #define SPW2_ACC(v128, va, vb) do { \
        __m256 _f0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(v128))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v128, 4))), 1); \
        __m256 _f1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v128, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(v128, 12))), 1); \
        va = _mm256_add_ps(va, _mm256_mul_ps(_f0, vh)); \
        vb = _mm256_add_ps(vb, _mm256_mul_ps(_f1, vh)); \
    } while (0)

    int32_t rb = r0;
    for (; rb + 63 < r1; rb += 64) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
        for (int32_t k = 0; k < na; k++) {
            const int8_t* col = w2t + (size_t)nz_idx[k] * stride + rb;
            __m256 vh = _mm256_set1_ps(nz_val[k]);
            __m128i m0 = _mm_loadu_si128((const __m128i*)(col + 0));
            __m128i m1 = _mm_loadu_si128((const __m128i*)(col + 16));
            __m128i m2 = _mm_loadu_si128((const __m128i*)(col + 32));
            __m128i m3 = _mm_loadu_si128((const __m128i*)(col + 48));
            SPW2_ACC(m0, a0, a1);
            SPW2_ACC(m1, a2, a3);
            SPW2_ACC(m2, a4, a5);
            SPW2_ACC(m3, a6, a7);
        }
        float tmp[64];
        _mm256_storeu_ps(tmp + 0,  a0); _mm256_storeu_ps(tmp + 8,  a1);
        _mm256_storeu_ps(tmp + 16, a2); _mm256_storeu_ps(tmp + 24, a3);
        _mm256_storeu_ps(tmp + 32, a4); _mm256_storeu_ps(tmp + 40, a5);
        _mm256_storeu_ps(tmp + 48, a6); _mm256_storeu_ps(tmp + 56, a7);
        for (int32_t i = 0; i < 64; i++) {
            x_out[rb + i] += tmp[i] * _cvtsh_ss(scales[rb + i]);
        }
    }
    #undef SPW2_ACC

    for (; rb + 7 < r1; rb += 8) {
        __m256 a0 = _mm256_setzero_ps();
        for (int32_t k = 0; k < na; k++) {
            const int8_t* col = w2t + (size_t)nz_idx[k] * stride + rb;
            __m128i m0 = _mm_loadl_epi64((const __m128i*)col);
            __m256 f0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(m0))),
                                             _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(m0, 4))), 1);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(f0, _mm256_set1_ps(nz_val[k])));
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, a0);
        for (int32_t i = 0; i < 8; i++) {
            x_out[rb + i] += tmp[i] * _cvtsh_ss(scales[rb + i]);
        }
    }
    for (; rb < r1; rb++) {
        float acc = 0.0f;
        for (int32_t k = 0; k < na; k++) {
            acc += (float)w2t[(size_t)nz_idx[k] * stride + rb] * nz_val[k];
        }
        x_out[rb] += acc * _cvtsh_ss(scales[rb]);
    }
    _mm256_zeroupper();
}


#endif /* SIL_HAVE_X86_AVX1 */
