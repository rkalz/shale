#include "backends/cpu/cpu_avx2_internal.h"

#if SIL_HAVE_X86_AVX2

static void unpack_t158_byte(uint8_t b, int8_t trits[5]) {
    uint32_t v = (uint32_t)b;
    for (int k = 0; k < 5; k++) {
        uint32_t d = v % 3u;
        v /= 3u;
        trits[k] = (int8_t)((int)d - 1);
    }
}

void avx2_pack_t158_32(const SilMatrix* w, T158Packed32* dst) {
    memset(dst, 0, sizeof(*dst));
    if (!w || w->quant_type != SIL_QUANT_T158 || !w->qs) return;
    int32_t rows = w->rows;
    int32_t pcols = w->padded_cols;
    int32_t ng = pcols / 5;
    int32_t n_pairs = pcols / 2;    /* pcols is multiple of 80 -> multiple of 4 */
    int32_t n_pbytes = n_pairs / 2; /* pcols / 4 */
    int32_t n_blocks = (rows + 31) / 32;

    dst->rows = rows;
    dst->cols = w->cols;
    dst->padded_cols = pcols;
    dst->n_pbytes = n_pbytes;
    dst->n_blocks = n_blocks;
    dst->data = (uint8_t*)sil_os_alloc_aligned((size_t)n_blocks * (size_t)n_pbytes * 32u, 64);
    dst->row_scales = (float*)sil_os_alloc_aligned((size_t)n_blocks * 32u * sizeof(float), 64);
    if (!dst->data || !dst->row_scales) {
        sil_os_free_aligned(dst->data);
        sil_os_free_aligned(dst->row_scales);
        memset(dst, 0, sizeof(*dst));
        return;
    }

    int8_t* row_t = (int8_t*)malloc((size_t)pcols);
    if (!row_t) return;
    for (int32_t r = 0; r < rows; r++) {
        const uint8_t* qrow = w->qs + (size_t)r * (size_t)ng;
        for (int32_t g = 0; g < ng; g++) {
            unpack_t158_byte(qrow[g], row_t + g * 5);
        }
        int32_t rb = r >> 5;
        int32_t rl = r & 31;
        dst->row_scales[(size_t)rb * 32u + (size_t)rl] = sil_fp16_to_fp32(w->scales[r]);
        uint8_t* blk = dst->data + (size_t)rb * (size_t)n_pbytes * 32u;
        for (int32_t pb = 0; pb < n_pbytes; pb++) {
            int32_t c0 = pb * 4;
            int32_t lo_code = (row_t[c0 + 0] + 1) + 3 * (row_t[c0 + 1] + 1); /* 0..8 */
            int32_t hi_code = (row_t[c0 + 2] + 1) + 3 * (row_t[c0 + 3] + 1); /* 0..8 */
            blk[(size_t)pb * 32u + (size_t)rl] = (uint8_t)(lo_code | (hi_code << 4));
        }
    }
    free(row_t);
}

void avx2_free_t158_32(T158Packed32* p) {
    if (!p) return;
    sil_os_free_aligned(p->data);
    sil_os_free_aligned(p->row_scales);
    memset(p, 0, sizeof(*p));
}

void avx2_pack_t158_sparse_col(const SilMatrix* w, T158SparseCol* dst) {
    memset(dst, 0, sizeof(*dst));
    if (!w || w->quant_type != SIL_QUANT_T158 || !w->qs) return;
    int32_t rows = w->rows;
    int32_t cols = w->cols;
    int32_t pad_rows = (rows + 7) & ~7;
    int32_t ng = w->padded_cols / 5;

    dst->rows = rows;
    dst->cols = cols;
    dst->pad_rows = pad_rows;
    dst->col_major = (int8_t*)sil_os_alloc_aligned((size_t)cols * (size_t)pad_rows, 64);
    dst->row_scales = (float*)sil_os_alloc_aligned((size_t)pad_rows * sizeof(float), 64);
    if (!dst->col_major || !dst->row_scales) {
        sil_os_free_aligned(dst->col_major);
        sil_os_free_aligned(dst->row_scales);
        memset(dst, 0, sizeof(*dst));
        return;
    }
    int8_t* row_t = (int8_t*)malloc((size_t)w->padded_cols);
    if (!row_t) return;
    for (int32_t r = 0; r < rows; r++) {
        const uint8_t* qrow = w->qs + (size_t)r * (size_t)ng;
        for (int32_t g = 0; g < ng; g++) unpack_t158_byte(qrow[g], row_t + g * 5);
        for (int32_t c = 0; c < cols; c++) {
            dst->col_major[(size_t)c * (size_t)pad_rows + (size_t)r] = row_t[c];
        }
        dst->row_scales[r] = sil_fp16_to_fp32(w->scales[r]);
    }
    free(row_t);
}

void avx2_free_t158_sparse_col(T158SparseCol* p) {
    if (!p) return;
    sil_os_free_aligned(p->col_major);
    sil_os_free_aligned(p->row_scales);
    memset(p, 0, sizeof(*p));
}

/* ---------------- LUT Builders ---------------- */

void avx2_build_t158_lut_f32(const float* x, int32_t cols, float* lut_out) {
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

/* Group-quantized INT8 pair LUT (bias=63, range [1..125] -> sum of 2 bytes in [2..250]).
 * Every 32 pairs (64 cols = 16 pbytes) shares one float scale. */
void avx2_build_t158_lut_u8(const float* x, int32_t cols, int32_t pcols,
                              uint8_t* lut_u8, float* grp_scales) {
    int32_t n_pbytes = pcols / 4;
    int32_t n_grps = (n_pbytes + AVX2_VPSHUFB_GRP_PB - 1) / AVX2_VPSHUFB_GRP_PB;
    for (int32_t g = 0; g < n_grps; g++) {
        int32_t pb0 = g * AVX2_VPSHUFB_GRP_PB;
        int32_t pb1 = pb0 + AVX2_VPSHUFB_GRP_PB;
        if (pb1 > n_pbytes) pb1 = n_pbytes;
        float amax = 0.0f;
        for (int32_t pb = pb0; pb < pb1; pb++) {
            int32_t c = pb * 4;
            float x0 = (c + 0 < cols) ? fabsf(x[c + 0]) : 0.0f;
            float x1 = (c + 1 < cols) ? fabsf(x[c + 1]) : 0.0f;
            float x2 = (c + 2 < cols) ? fabsf(x[c + 2]) : 0.0f;
            float x3 = (c + 3 < cols) ? fabsf(x[c + 3]) : 0.0f;
            float s0 = x0 + x1;
            float s1 = x2 + x3;
            if (s0 > amax) amax = s0;
            if (s1 > amax) amax = s1;
        }
        float sc = (amax > 1e-12f) ? (amax / 62.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        grp_scales[g] = sc;
        for (int32_t pb = pb0; pb < pb1; pb++) {
            int32_t c = pb * 4;
            for (int h = 0; h < 2; h++) {
                float xa = (c + 2 * h + 0 < cols) ? x[c + 2 * h + 0] : 0.0f;
                float xb = (c + 2 * h + 1 < cols) ? x[c + 2 * h + 1] : 0.0f;
                uint8_t* dst = lut_u8 + ((size_t)pb * 2u + (size_t)h) * 16u;
                int idx = 0;
                for (int t1 = -1; t1 <= 1; t1++) {
                    for (int t0 = -1; t0 <= 1; t0++) {
                        float val = ((float)t0 * xa + (float)t1 * xb) * inv_sc;
                        int32_t qv = (int32_t)(val >= 0.0f ? (val + 0.5f) : (val - 0.5f)) + 63;
                        if (qv < 1) qv = 1;
                        if (qv > 125) qv = 125;
                        dst[idx++] = (uint8_t)qv;
                    }
                }
                while (idx < 16) dst[idx++] = 63;
            }
        }
    }
}

/* Quantize activation vector x into Q4_0-compatible per-32 int8 blocks for AVX-VNNI vpdpbusd */
void avx2_quantize_x_i8_blocks(const float* x, int32_t cols, int32_t pcols,
                                 int8_t* xq, float* xsc, int32_t* xsum) {
    int32_t nb = pcols / 32;
    for (int32_t b = 0; b < nb; b++) {
        int32_t base = b * 32;
        float amax = 0.0f;
        for (int32_t i = 0; i < 32; i++) {
            float v = (base + i < cols) ? fabsf(x[base + i]) : 0.0f;
            if (v > amax) amax = v;
        }
        float s = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv_s = 1.0f / s;
        xsc[b] = s;
        int32_t sum = 0;
        for (int32_t i = 0; i < 32; i++) {
            float v = (base + i < cols) ? (x[base + i] * inv_s) : 0.0f;
            int32_t qv = (int32_t)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            xq[base + i] = (int8_t)qv;
            sum += qv;
        }
        xsum[b] = sum;
    }
}

/* ---------------- Vectorized AVX2 / FMA3 / AVX-VNNI GEMV Kernels ---------------- */

float gemv_fp32_row(const float* row, const float* x, int32_t cols) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    int32_t c = 0;
    for (; c + 16 <= cols; c += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c),     _mm256_loadu_ps(x + c),     a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c + 8), _mm256_loadu_ps(x + c + 8), a1);
    }
    for (; c + 8 <= cols; c += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(x + c), a0);
    }
    float sum = hsum256_ps(_mm256_add_ps(a0, a1));
    for (; c < cols; c++) sum += row[c] * x[c];
    return sum;
}

void avx2_gemv_fp32_rows(const SilMatrix* w, const float* x, float* y, int32_t r0, int32_t r1) {
    int32_t cols = w->cols;
    int32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const float* p0 = w->f32 + (size_t)(r + 0) * cols;
        const float* p1 = w->f32 + (size_t)(r + 1) * cols;
        const float* p2 = w->f32 + (size_t)(r + 2) * cols;
        const float* p3 = w->f32 + (size_t)(r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 xv = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + c), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + c), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + c), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + c), xv, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; c < cols; c++) {
            float xv = x[c];
            s0 += p0[c] * xv; s1 += p1[c] * xv; s2 += p2[c] * xv; s3 += p3[c] * xv;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; r++) {
        y[r] = gemv_fp32_row(w->f32 + (size_t)r * cols, x, cols);
    }
}

void avx2_gemv_fp16_rows(const SilMatrix* w, const float* x, float* y, int32_t r0, int32_t r1) {
    int32_t cols = w->cols;
    int32_t r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint16_t* p0 = w->f16 + (size_t)(r + 0) * cols;
        const uint16_t* p1 = w->f16 + (size_t)(r + 1) * cols;
        const uint16_t* p2 = w->f16 + (size_t)(r + 2) * cols;
        const uint16_t* p3 = w->f16 + (size_t)(r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 xv = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p0 + c))), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p1 + c))), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p2 + c))), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p3 + c))), xv, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; c < cols; c++) {
            float xv = x[c];
            s0 += f16_to_f32_fast(p0[c]) * xv;
            s1 += f16_to_f32_fast(p1[c]) * xv;
            s2 += f16_to_f32_fast(p2[c]) * xv;
            s3 += f16_to_f32_fast(p3[c]) * xv;
        }
        y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    }
    for (; r < r1; r++) {
        const uint16_t* p = w->f16 + (size_t)r * cols;
        __m256 acc = _mm256_setzero_ps();
        int32_t c = 0;
        for (; c + 8 <= cols; c += 8) {
            acc = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p + c))),
                                 _mm256_loadu_ps(x + c), acc);
        }
        float s = hsum256_ps(acc);
        for (; c < cols; c++) s += f16_to_f32_fast(p[c]) * x[c];
        y[r] = s;
    }
}

/* Exact Q4_0 interleaved [even, odd] nibble dot product using AVX2 + FMA3 + F16C */

#endif /* SIL_HAVE_X86_AVX2 */
