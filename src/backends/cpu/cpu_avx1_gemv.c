#include "backends/cpu/cpu_avx1_internal.h"

#if SIL_HAVE_X86_AVX1

void cpu_avx1_rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        __m256 v1 = _mm256_loadu_ps(x + i + 8);
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(v0, v0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(v1, v1));
    }
    float ss = hsum_avx(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; i < n; i++) o[i] = x[i] * inv * w[i];
    _mm256_zeroupper();
}

/* Branchless Zero-Multiply T158-TMAC LUT builder: power-of-2 stride 256 floats/group */
static void build_t158_lut_range(const float* x, int32_t cols, int32_t g0, int32_t g1, float* lut_out) {
    for (int32_t g = g0; g < g1; g++) {
        int32_t base = g * 5;
        float x0 = (base + 0 < cols) ? x[base + 0] : 0.0f;
        float x1 = (base + 1 < cols) ? x[base + 1] : 0.0f;
        float x2 = (base + 2 < cols) ? x[base + 2] : 0.0f;
        float x3 = (base + 3 < cols) ? x[base + 3] : 0.0f;
        float x4 = (base + 4 < cols) ? x[base + 4] : 0.0f;

        float a0[3] = { -x0, 0.0f, x0 };
        float a1[3] = { -x1, 0.0f, x1 };
        float a2[3] = { -x2, 0.0f, x2 };
        float a3[3] = { -x3, 0.0f, x3 };
        float a4[3] = { -x4, 0.0f, x4 };

        float t3[32];
        for (int i2 = 0; i2 < 3; i2++) {
            for (int i1 = 0; i1 < 3; i1++) {
                float s12 = a1[i1] + a2[i2];
                int idx = i2 * 9 + i1 * 3;
                t3[idx + 0] = s12 + a0[0];
                t3[idx + 1] = s12;
                t3[idx + 2] = s12 + a0[2];
            }
        }
        float* dst = lut_out + ((size_t)g << 8);
        for (int i4 = 0; i4 < 3; i4++) {
            for (int i3 = 0; i3 < 3; i3++) {
                float bias = a3[i3] + a4[i4];
                float* d = dst + i4 * 81 + i3 * 27;
                __m256 vb = _mm256_set1_ps(bias);
                _mm256_storeu_ps(d + 0,  _mm256_add_ps(_mm256_loadu_ps(t3 + 0),  vb));
                _mm256_storeu_ps(d + 8,  _mm256_add_ps(_mm256_loadu_ps(t3 + 8),  vb));
                _mm256_storeu_ps(d + 16, _mm256_add_ps(_mm256_loadu_ps(t3 + 16), vb));
                d[24] = t3[24] + bias;
                d[25] = t3[25] + bias;
                d[26] = t3[26] + bias;
            }
        }
    }
    _mm256_zeroupper();
}

void cpu_build_t158_lut(const float* x, int32_t cols, float* lut_out) {
    int32_t pcols = ((cols + 79) / 80) * 80;
    build_t158_lut_range(x, cols, 0, pcols / 5, lut_out);
}


static void lut_build_worker(void* vctx, int tid, int nthreads) {
    CpuLutCtx* ctx = (CpuLutCtx*)vctx;
    int32_t g0 = (ctx->ng * tid) / nthreads;
    int32_t g1 = (ctx->ng * (tid + 1)) / nthreads;
    build_t158_lut_range(ctx->x, ctx->cols, g0, g1, ctx->lut);
}

void cpu_avx1_build_t158_lut_parallel(SilCpuState* st, const float* x, int32_t cols) {
    int32_t pcols = ((cols + 79) / 80) * 80;
    int32_t ng = pcols / 5;
    if (st->num_threads <= 1 || ng < 16) {
        build_t158_lut_range(x, cols, 0, ng, st->t158_lut);
        return;
    }
    CpuLutCtx lctx = { x, cols, ng, st->t158_lut };
    cpu_avx1_parallel_for(st, lut_build_worker, &lctx);
}


void cpu_avx1_gemv_fp32_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t cols = w->cols;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    for (int32_t r = r0; r < r1; r++) {
        const float* row = w->f32 + (size_t)r * cols;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 15 < cols; c += 16) {
            _mm_prefetch((const char*)(row + c + 64), _MM_HINT_T0);
            __m256 w0 = _mm256_loadu_ps(row + c);
            __m256 x0 = _mm256_loadu_ps(x + c);
            __m256 w1 = _mm256_loadu_ps(row + c + 8);
            __m256 x1 = _mm256_loadu_ps(x + c + 8);
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w0, x0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w1, x1));
        }
        float sum = hsum_avx(_mm256_add_ps(acc0, acc1));
        for (; c < cols; c++) sum += row[c] * x[c];
        y[r] = sum;
    }
    _mm256_zeroupper();
}

void cpu_avx1_gemv_q4_0_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t cols = w->cols;
    int32_t pcols = w->padded_cols;
    int32_t nb = pcols / 32;
    int32_t row_qbytes = pcols / 2;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8  = _mm_set1_epi8(8);

    int32_t r = r0;
    /* 2-row blocked Q4_0: share x vector loads across 2 rows */
    for (; r + 1 < r1; r += 2) {
        const uint8_t* qrow0 = w->qs + (size_t)r * row_qbytes;
        const uint8_t* qrow1 = qrow0 + row_qbytes;
        const uint16_t* srow0 = w->scales + (size_t)r * nb;
        const uint16_t* srow1 = srow0 + nb;
        float tot0 = 0.0f, tot1 = 0.0f;

        for (int32_t b = 0; b < nb; b++) {
            float sc0 = _cvtsh_ss(srow0[b]);
            float sc1 = _cvtsh_ss(srow1[b]);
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

            #define Q4_DOT_ROW(w015, w1631, out_sum) do { \
                __m256 fw0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w015))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 4))), 1); \
                __m256 fw1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w015, 12))), 1); \
                __m256 fw2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(w1631))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 4))), 1); \
                __m256 fw3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 8)))), _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w1631, 12))), 1); \
                __m256 bs = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(fw0, xv0), _mm256_mul_ps(fw1, xv1)), \
                                          _mm256_add_ps(_mm256_mul_ps(fw2, xv2), _mm256_mul_ps(fw3, xv3))); \
                out_sum += hsum_avx(bs); \
            } while(0)

            float d0 = 0.0f, d1 = 0.0f;
            Q4_DOT_ROW(a0_15, a16_31, d0);
            Q4_DOT_ROW(b0_15, b16_31, d1);
            #undef Q4_DOT_ROW
            tot0 += d0 * sc0;
            tot1 += d1 * sc1;
        }
        y[r]     = tot0;
        y[r + 1] = tot1;
    }

    for (; r < r1; r++) {
        const uint8_t* qrow = w->qs + (size_t)r * row_qbytes;
        const uint16_t* srow = w->scales + (size_t)r * nb;
        float total = 0.0f;

        for (int32_t b = 0; b < nb; b++) {
            float scale = _cvtsh_ss(srow[b]);
            const uint8_t* qb = qrow + b * 16;
            const float* xb = x + b * 32;

            __m128i raw = _mm_loadu_si128((const __m128i*)qb);
            __m128i lo_b = _mm_sub_epi8(_mm_and_si128(raw, mask0f), bias8);
            __m128i hi_b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), bias8);

            __m128i w0_15 = _mm_unpacklo_epi8(lo_b, hi_b);
            __m128i w16_31 = _mm_unpackhi_epi8(lo_b, hi_b);

            __m128 f0 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(w0_15));
            __m128 f1 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 4)));
            __m256 fw0 = _mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1);

            __m128 f2 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 8)));
            __m128 f3 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w0_15, 12)));
            __m256 fw1 = _mm256_insertf128_ps(_mm256_castps128_ps256(f2), f3, 1);

            __m128 f4 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(w16_31));
            __m128 f5 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 4)));
            __m256 fw2 = _mm256_insertf128_ps(_mm256_castps128_ps256(f4), f5, 1);

            __m128 f6 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 8)));
            __m128 f7 = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(w16_31, 12)));
            __m256 fw3 = _mm256_insertf128_ps(_mm256_castps128_ps256(f6), f7, 1);

            __m256 bsum = _mm256_mul_ps(fw0, _mm256_loadu_ps(xb + 0));
            bsum = _mm256_add_ps(bsum, _mm256_mul_ps(fw1, _mm256_loadu_ps(xb + 8)));
            bsum = _mm256_add_ps(bsum, _mm256_mul_ps(fw2, _mm256_loadu_ps(xb + 16)));
            bsum = _mm256_add_ps(bsum, _mm256_mul_ps(fw3, _mm256_loadu_ps(xb + 24)));

            total += hsum_avx(bsum) * scale;
        }
        (void)cols;
        y[r] = total;
    }
    _mm256_zeroupper();
}

void cpu_avx1_gemv_t158_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* lut = ctx->lut;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t ng = w->padded_cols / 5;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;

    /* 32-row x 16-group (16 KB LUT slice) L1d cache-blocked T158-TMAC lookup */
    float acc[32];
    for (int32_t rb = r0; rb < r1; rb += 32) {
        int32_t rn = (rb + 32 <= r1) ? 32 : (r1 - rb);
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
            for (; i < rn; i++) {
                const uint8_t* qrow = w->qs + (size_t)(rb + i) * ng;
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
        for (int32_t i = 0; i < rn; i++) {
            y[rb + i] = acc[i] * _cvtsh_ss(w->scales[rb + i]);
        }
    }
}

void cpu_avx1_gemv_fp16_worker(void* vctx, int tid, int nthreads) {
    CpuGemvCtx* ctx = (CpuGemvCtx*)vctx;
    const SilMatrix* w = ctx->w;
    const float* x = ctx->x;
    float* y = ctx->y;
    int32_t rows = w->rows;
    int32_t cols = w->cols;
    int32_t r0 = (rows * tid) / nthreads;
    int32_t r1 = (rows * (tid + 1)) / nthreads;
    for (int32_t r = r0; r < r1; r++) {
        const uint16_t* row = w->f16 + (size_t)r * cols;
        int32_t c = 0;
        float sum = 0.0f;
#ifdef __F16C__
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (; c + 15 < cols; c += 16) {
            _mm_prefetch((const char*)(row + c + 64), _MM_HINT_T0);
            __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + c)));
            __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + c + 8)));
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w0, _mm256_loadu_ps(x + c)));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w1, _mm256_loadu_ps(x + c + 8)));
        }
        sum = hsum_avx(_mm256_add_ps(acc0, acc1));
#endif
        for (; c < cols; c++) sum += sil_fp16_to_fp32(row[c]) * x[c];
        y[r] = sum;
    }
    _mm256_zeroupper();
}

void cpu_gemv(SilCpuState* st, const SilMatrix* w, const float* x, float* y) {
    CpuGemvCtx ctx;
    ctx.w = w;
    ctx.x = x;
    ctx.lut = st->t158_lut;
    ctx.gate = NULL;
    ctx.y = y;
    if (w->quant_type == SIL_QUANT_FP32) {
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_fp32_worker, &ctx);
    } else if (w->quant_type == SIL_QUANT_FP16) {
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_fp16_worker, &ctx);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_q4_0_worker, &ctx);
    } else if (w->quant_type == SIL_QUANT_T158) {
        cpu_avx1_build_t158_lut_parallel(st, x, w->cols);
        cpu_avx1_parallel_for(st, cpu_avx1_gemv_t158_worker, &ctx);
    }
}

/* Exact ReLU^2 Gate-Driven Sparse W3*gate+GLU workers (skips dead rows where gate[r] <= 0.0f) */

#endif /* SIL_HAVE_X86_AVX1 */
