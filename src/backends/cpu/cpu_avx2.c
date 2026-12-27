#include "backends/cpu/cpu_avx2.h"
#include "core/platform.h"
#include "layers/norm.h"
#include "layers/rope.h"
#include "layers/kv_cache.h"
#include "layers/activation.h"
#include "layers/attnres.h"
#include "layers/moe.h"

#if SIL_HAVE_X86_AVX2

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AVX2_MAX_THREADS    24
#define AVX2_LUT_BLOCK_G    32   /* 32 * 256 * 4 B = 32 KB (fits Raptor Lake 48 KB L1d) */
#define AVX2_PREFILL_K      4
#define AVX2_VPSHUFB_GRP_PB 64   /* 64 pbytes = 256 cols/group; max int16 = 64*250 = 16000 < 32767 */

/* Pre-packed T158 matrix for 32-row 256-bit vpshufb INT8 LUT path.
 * Each 80-col chunk = 40 trit-pairs = 20 packed nibble bytes (lo=pair 2j, hi=pair 2j+1).
 * Stored in [row_block (32 rows)][pair_byte (n_pairs/2)][32 rows]. */
typedef struct {
    int32_t  rows;
    int32_t  cols;
    int32_t  padded_cols;
    int32_t  n_pbytes;     /* padded_cols / 4 */
    int32_t  n_blocks;     /* ceil(rows / 32) */
    uint8_t* data;         /* [n_blocks][n_pbytes][32] */
    float*   row_scales;   /* [n_blocks * 32] */
} T158Packed32;

/* Column-major int8 sparse W2^T for exact ReLU^2 zero-skipping when active <= 40% */
typedef struct {
    int32_t rows;          /* d_model */
    int32_t cols;          /* d_ff */
    int32_t pad_rows;      /* multiple of 8 */
    int8_t* col_major;     /* [cols][pad_rows] in {-1, 0, +1} */
    float*  row_scales;    /* [rows] */
} T158SparseCol;

typedef struct {
    T158Packed32  wq, wk, wv, wo, w1, w3, w2;
    T158SparseCol w2_col;
    T158Packed32* ew1;
    T158Packed32* ew3;
    T158Packed32* ew2;
} Avx2LayerPack;

/* Thread pool task descriptors */
typedef enum {
    TASK_NONE = 0,
    TASK_GEMV = 1,
    TASK_GEMV_QKV = 2,
    TASK_ATTN = 3,
    TASK_FFN_RELU2_W3 = 4,
    TASK_GEMM_K = 5,
    TASK_STOP = 99
} Avx2TaskKind;

struct SilAvx2State;

typedef struct {
    struct SilAvx2State* st;
    int tid;
    SilThread handle;
} Avx2Worker;

struct SilAvx2State {
    const SilModel* m;
    int fast_vnni;
    int num_threads;
    SilKvType kv_type;

    Avx2LayerPack* lpack;
    T158Packed32   lm_head_pack;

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
    float* v0_cur;
    float* ar_pool;
    float* ar_p;
    float* moe_tmp;
    float* moe_obs_prev;
    const SilMoeObserver* moe_obs;
    float* att;          /* [n_heads * max_seq_len] */
    float* logits;

    /* Prefill K=4 buffers */
    float* px;           /* [K * d_model] */
    float* pxb;          /* [K * d_model] */
    float* pxb2;         /* [K * q_dim] */
    float* phb;          /* [K * d_ff] */
    float* phb2;         /* [K * d_ff] */
    float* pq;           /* [K * q_dim] */
    float* pk;           /* [K * kv_dim] */
    float* pv;           /* [K * kv_dim] */
    float* pv0;          /* [K * kv_dim] */
    float* par_pool;     /* [SIL_ATTNRES_MAX_SRC * K * d_model] */
    float* par_p;        /* [K * d_model] */

    /* LUT / activation scratch */
    float*   t158_lut;       /* [max_ng * 256] */
    float*   t158_lut_k;     /* [K * max_ng * 256] */
    uint8_t* i8_lut_u8;      /* [max_pairs * 16] biased by +63 */
    float*   i8_pair_scales; /* [max_pbytes / 16 + 4] group scales */
    int8_t*  xq_i8;          /* [max_pcols] quantized activation for Q4_0 AVX-VNNI */
    float*   xq_scales;      /* [max_pcols / 32] */
    int32_t* xq_sums;        /* [max_pcols / 32] */
    int32_t* active_idx;     /* [d_ff] active indices for ReLU^2 sparse W2^T */
    int32_t  active_count;

    /* KV caches */
    float*    k_cache;
    float*    v_cache;
    uint16_t* k_cache_f16;
    uint16_t* v_cache_f16;
    int8_t*   k_cache_i8;
    int8_t*   v_cache_i8;
    float*    k_scales;
    float*    v_scales;

    uint64_t ffn_zero_count;
    uint64_t ffn_total_count;

    /* Thread pool */
    Avx2Worker workers[AVX2_MAX_THREADS];
    int         pin_cpus[AVX2_MAX_THREADS];
    int         n_pcores;
    int         use_work_stealing;
    SilAtomic32 task_gen;
    SilAtomic32 task_done;
    SilAtomic32 task_next;
#if defined(_WIN32) && !defined(SIL_XBOX_UWP)
    DWORD_PTR   orig_main_aff;
#elif defined(__linux__) && defined(_GNU_SOURCE) && !defined(SIL_SINGLE_THREAD)
    cpu_set_t   orig_main_aff;
    int         has_orig_aff;
#endif
    int32_t     task_kind;
    int32_t     task_k;
    int32_t     task_pos;
    int32_t     task_layer;
    const SilMatrix* task_w;
    const SilMatrix* task_w2;
    const SilMatrix* task_w3;
    const T158Packed32* task_pw;
    const T158Packed32* task_pw2;
    const T158Packed32* task_pw3;
    const float* task_x;
    float*       task_y;
    float*       task_y2;
    float*       task_y3;
    int32_t      task_stride_x;
    int32_t      task_stride_y;
    uint64_t     worker_zeros[AVX2_MAX_THREADS];
};

/* ---------------- Horizontal sum & F16C helpers ---------------- */

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline float f16_to_f32_fast(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

static inline uint16_t f32_to_f16_fast(float f) {
    __m128 v = _mm_set_ss(f);
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

/* ---------------- T158 packing (32-row nibble pairs + sparse W2^T) ---------------- */

static void unpack_t158_byte(uint8_t b, int8_t trits[5]) {
    uint32_t v = (uint32_t)b;
    for (int k = 0; k < 5; k++) {
        uint32_t d = v % 3u;
        v /= 3u;
        trits[k] = (int8_t)((int)d - 1);
    }
}

static void pack_t158_32(const SilMatrix* w, T158Packed32* dst) {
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

static void free_t158_32(T158Packed32* p) {
    if (!p) return;
    sil_os_free_aligned(p->data);
    sil_os_free_aligned(p->row_scales);
    memset(p, 0, sizeof(*p));
}

static void pack_t158_sparse_col(const SilMatrix* w, T158SparseCol* dst) {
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

static void free_t158_sparse_col(T158SparseCol* p) {
    if (!p) return;
    sil_os_free_aligned(p->col_major);
    sil_os_free_aligned(p->row_scales);
    memset(p, 0, sizeof(*p));
}

/* ---------------- LUT Builders ---------------- */

static void build_t158_lut_f32(const float* x, int32_t cols, float* lut_out) {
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
static void build_t158_lut_u8(const float* x, int32_t cols, int32_t pcols,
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
static void quantize_x_i8_blocks(const float* x, int32_t cols, int32_t pcols,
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

static inline float gemv_fp32_row(const float* row, const float* x, int32_t cols) {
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

static void gemv_fp32_rows(const SilMatrix* w, const float* x, float* y, int32_t r0, int32_t r1) {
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

static void gemv_fp16_rows(const SilMatrix* w, const float* x, float* y, int32_t r0, int32_t r1) {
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
static inline float gemv_q4_0_row_f32(const SilMatrix* w, const float* x, int32_t r) {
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
static inline float gemv_q4_0_row_vnni(const SilMatrix* w, const int8_t* xq,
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

static void gemv_q4_0_rows_vnni(const SilMatrix* w, const int8_t* xq,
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
static void gemv_t158_rows_f32(const SilMatrix* w, const float* lut, float* y, int32_t r0, int32_t r1) {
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
static void gemv_t158_rows_vpshufb(const T158Packed32* pw, const uint8_t* lut_u8,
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
static void gemv_t158_sparse_col(const T158SparseCol* sp, const float* hb,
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

static void dispatch_gemv_range(const SilAvx2State* st, const SilMatrix* w, const T158Packed32* pw,
                                const float* x, float* y, int32_t r0, int32_t r1) {
    if (r0 >= r1) return;
    if (w->quant_type == SIL_QUANT_FP32) {
        gemv_fp32_rows(w, x, y, r0, r1);
    } else if (w->quant_type == SIL_QUANT_FP16) {
        gemv_fp16_rows(w, x, y, r0, r1);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        if (st->fast_vnni) {
            gemv_q4_0_rows_vnni(w, st->xq_i8, st->xq_scales, st->xq_sums, y, r0, r1);
        } else {
            for (int32_t r = r0; r < r1; r++) y[r] = gemv_q4_0_row_f32(w, x, r);
        }
    } else {
        if (st->fast_vnni && pw && pw->data) {
            gemv_t158_rows_vpshufb(pw, st->i8_lut_u8, st->i8_pair_scales, y, r0, r1);
        } else {
            gemv_t158_rows_f32(w, st->t158_lut, y, r0, r1);
        }
    }
}

/* ---------------- Vectorized RMSNorm / Attention / Residual ---------------- */

static void avx2_rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps) {
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(xv, xv, acc);
    }
    float ss = hsum256_ps(acc);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 inv_v = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 ov = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), inv_v), _mm256_loadu_ps(w + i));
        _mm256_storeu_ps(o + i, ov);
    }
    for (; i < n; i++) o[i] = x[i] * inv * w[i];
}

static void avx2_residual_add(float* x, const float* delta, int32_t n) {
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(delta + i)));
    }
    for (; i < n; i++) x[i] += delta[i];
}

static void avx2_attn_head(SilAvx2State* st, int32_t l, int32_t pos, int32_t h) {
    const SilConfig* c = &st->m->cfg;
    int32_t hd = c->head_dim;
    int32_t kv_dim = c->n_kv_heads * hd;
    int32_t kv_mul = c->n_heads / c->n_kv_heads;
    int32_t kvh = h / kv_mul;
    float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
    size_t layer_off = (size_t)l * (size_t)c->max_seq_len * (size_t)kv_dim;
    const float* qh = st->q + (size_t)h * (size_t)hd;
    float* ah = st->att + (size_t)h * (size_t)c->max_seq_len;
    float max_s = -1e30f;

    for (int32_t t = 0; t <= pos; t++) {
        size_t toff = layer_off + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
        float dot = 0.0f;
        if (st->kv_type == SIL_KV_FP16) {
            const uint16_t* kh = st->k_cache_f16 + toff;
            __m256 acc = _mm256_setzero_ps();
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(kh + i)));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), kv, acc);
            }
            dot = hsum256_ps(acc);
            for (; i < hd; i++) dot += qh[i] * f16_to_f32_fast(kh[i]);
            dot *= inv_sqrt_hd;
        } else if (st->kv_type == SIL_KV_INT8) {
            const int8_t* kh = st->k_cache_i8 + toff;
            float ks = st->k_scales[((size_t)l * (size_t)c->max_seq_len + (size_t)t) * (size_t)c->n_kv_heads + (size_t)kvh];
            __m256 acc = _mm256_setzero_ps();
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                __m256 kv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(kh + i))));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), kv, acc);
            }
            dot = hsum256_ps(acc);
            for (; i < hd; i++) dot += qh[i] * (float)kh[i];
            dot *= ks * inv_sqrt_hd;
        } else {
            const float* kh = st->k_cache + toff;
            __m256 acc = _mm256_setzero_ps();
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(kh + i), acc);
            }
            dot = hsum256_ps(acc);
            for (; i < hd; i++) dot += qh[i] * kh[i];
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
    float inv_e = 1.0f / sum_e;
    for (int32_t t = 0; t <= pos; t++) ah[t] *= inv_e;

    float* oh = st->xb2 + (size_t)h * (size_t)hd;
    memset(oh, 0, (size_t)hd * sizeof(float));
    for (int32_t t = 0; t <= pos; t++) {
        float a = ah[t];
        size_t toff = layer_off + (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
        if (st->kv_type == SIL_KV_FP16) {
            const uint16_t* vh = st->v_cache_f16 + toff;
            __m256 av = _mm256_set1_ps(a);
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(vh + i)));
                _mm256_storeu_ps(oh + i, _mm256_fmadd_ps(av, vv, _mm256_loadu_ps(oh + i)));
            }
            for (; i < hd; i++) oh[i] += a * f16_to_f32_fast(vh[i]);
        } else if (st->kv_type == SIL_KV_INT8) {
            const int8_t* vh = st->v_cache_i8 + toff;
            float av_s = a * st->v_scales[((size_t)l * (size_t)c->max_seq_len + (size_t)t) * (size_t)c->n_kv_heads + (size_t)kvh];
            __m256 av = _mm256_set1_ps(av_s);
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                __m256 vv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(vh + i))));
                _mm256_storeu_ps(oh + i, _mm256_fmadd_ps(av, vv, _mm256_loadu_ps(oh + i)));
            }
            for (; i < hd; i++) oh[i] += av_s * (float)vh[i];
        } else {
            const float* vh = st->v_cache + toff;
            __m256 av = _mm256_set1_ps(a);
            int32_t i = 0;
            for (; i + 8 <= hd; i += 8) {
                _mm256_storeu_ps(oh + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(vh + i), _mm256_loadu_ps(oh + i)));
            }
            for (; i < hd; i++) oh[i] += a * vh[i];
        }
    }
}

/* ---------------- Worker Thread Pool & Spin Barrier ---------------- */

static void run_task_slice(SilAvx2State* st, int tid) {
    int nt = st->num_threads;
    switch ((Avx2TaskKind)st->task_kind) {
        case TASK_GEMV: {
            int32_t rows = st->task_w->rows;
            if (nt <= 1) {
                dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, 0, rows);
            } else if (!st->use_work_stealing) {
                int32_t chunk = (st->fast_vnni && st->task_w->quant_type == SIL_QUANT_T158)
                    ? ((((rows + nt - 1) / nt) + 31) & ~31)
                    : ((rows + nt - 1) / nt);
                int32_t r0 = tid * chunk;
                int32_t r1 = r0 + chunk;
                if (r1 > rows) r1 = rows;
                dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, r0, r1);
            } else {
                int32_t blk = (st->fast_vnni && st->task_w->quant_type == SIL_QUANT_T158) ? 32 :
                              ((rows < nt * 32) ? 16 : 32);
                for (;;) {
                    int32_t r0 = sil_atomic_fetch_add(&st->task_next, blk);
                    if (r0 >= rows) break;
                    int32_t r1 = r0 + blk;
                    if (r1 > rows) r1 = rows;
                    dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, r0, r1);
                }
            }
            break;
        }
        case TASK_GEMV_QKV: {
            int32_t rq = st->task_w->rows;
            int32_t rk = st->task_w2->rows;
            int32_t rv = st->task_w3->rows;
            if (nt <= 1) {
                dispatch_gemv_range(st, st->task_w,  st->task_pw,  st->task_x, st->task_y,  0, rq);
                dispatch_gemv_range(st, st->task_w2, st->task_pw2, st->task_x, st->task_y2, 0, rk);
                dispatch_gemv_range(st, st->task_w3, st->task_pw3, st->task_x, st->task_y3, 0, rv);
            } else if (!st->use_work_stealing) {
                int32_t qc = (rq + nt - 1) / nt;
                if (st->fast_vnni && st->task_w->quant_type == SIL_QUANT_T158) qc = (qc + 31) & ~31;
                int32_t qr0 = tid * qc, qr1 = qr0 + qc; if (qr1 > rq) qr1 = rq;
                dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, qr0, qr1);

                int32_t kc = (rk + nt - 1) / nt;
                if (st->fast_vnni && st->task_w2->quant_type == SIL_QUANT_T158) kc = (kc + 31) & ~31;
                int32_t kr0 = tid * kc, kr1 = kr0 + kc; if (kr1 > rk) kr1 = rk;
                dispatch_gemv_range(st, st->task_w2, st->task_pw2, st->task_x, st->task_y2, kr0, kr1);

                int32_t vc = (rv + nt - 1) / nt;
                if (st->fast_vnni && st->task_w3->quant_type == SIL_QUANT_T158) vc = (vc + 31) & ~31;
                int32_t vr0 = tid * vc, vr1 = vr0 + vc; if (vr1 > rv) vr1 = rv;
                dispatch_gemv_range(st, st->task_w3, st->task_pw3, st->task_x, st->task_y3, vr0, vr1);
            } else {
                int32_t nq = (rq + 31) / 32;
                int32_t nk = (rk + 31) / 32;
                int32_t nv = (rv + 31) / 32;
                int32_t ntot = nq + nk + nv;
                for (;;) {
                    int32_t cid = sil_atomic_fetch_add(&st->task_next, 1);
                    if (cid >= ntot) break;
                    if (cid < nq) {
                        int32_t r0 = cid * 32, r1 = r0 + 32; if (r1 > rq) r1 = rq;
                        dispatch_gemv_range(st, st->task_w, st->task_pw, st->task_x, st->task_y, r0, r1);
                    } else if (cid < nq + nk) {
                        int32_t r0 = (cid - nq) * 32, r1 = r0 + 32; if (r1 > rk) r1 = rk;
                        dispatch_gemv_range(st, st->task_w2, st->task_pw2, st->task_x, st->task_y2, r0, r1);
                    } else {
                        int32_t r0 = (cid - nq - nk) * 32, r1 = r0 + 32; if (r1 > rv) r1 = rv;
                        dispatch_gemv_range(st, st->task_w3, st->task_pw3, st->task_x, st->task_y3, r0, r1);
                    }
                }
            }
            break;
        }
        case TASK_ATTN: {
            int32_t nh = st->m->cfg.n_heads;
            for (int32_t h = tid; h < nh; h += nt) {
                avx2_attn_head(st, st->task_layer, st->task_pos, h);
            }
            break;
        }
        case TASK_FFN_RELU2_W3: {
            int32_t d_ff = st->task_w->rows;
            uint64_t zeros = 0;
            const SilMatrix* w3 = st->task_w;
            const T158Packed32* pw3 = st->task_pw;
            int32_t static_chunk = (d_ff + nt - 1) / nt;
            int32_t once = 0;
            for (;;) {
                int32_t r0, r1;
                if (!st->use_work_stealing) {
                    if (once) break;
                    once = 1;
                    r0 = tid * static_chunk;
                    r1 = r0 + static_chunk;
                    if (r1 > d_ff) r1 = d_ff;
                } else {
                    r0 = sil_atomic_fetch_add(&st->task_next, 32);
                    if (r0 >= d_ff) break;
                    r1 = r0 + 32;
                    if (r1 > d_ff) r1 = d_ff;
                }
                for (int32_t r = r0; r < r1; r++) {
                    float g = st->hb[r];
                    if (g <= 0.0f) {
                        st->hb[r] = 0.0f;
                        zeros++;
                    } else {
                        float u = 0.0f;
                        if (w3->quant_type == SIL_QUANT_FP32) {
                            u = gemv_fp32_row(w3->f32 + (size_t)r * w3->cols, st->xb, w3->cols);
                        } else if (w3->quant_type == SIL_QUANT_Q4_0) {
                            u = st->fast_vnni
                                ? gemv_q4_0_row_vnni(w3, st->xq_i8, st->xq_scales, st->xq_sums, r)
                                : gemv_q4_0_row_f32(w3, st->xb, r);
                        } else if (st->fast_vnni && pw3 && pw3->data) {
                            /* Fast sparse active-row dot product using the already-built INT8 pair LUT */
                            int32_t rb = r >> 5;
                            int32_t rl = r & 31;
                            int32_t npb = pw3->n_pbytes;
                            const uint8_t* blk = pw3->data + (size_t)rb * (size_t)npb * 32u;
                            float acc = 0.0f;
                            int32_t n_grps = (npb + AVX2_VPSHUFB_GRP_PB - 1) / AVX2_VPSHUFB_GRP_PB;
                            for (int32_t gg = 0; gg < n_grps; gg++) {
                                int32_t pb0 = gg * AVX2_VPSHUFB_GRP_PB;
                                int32_t pb1 = pb0 + AVX2_VPSHUFB_GRP_PB;
                                if (pb1 > npb) pb1 = npb;
                                int32_t isum = 0;
                                for (int32_t pb = pb0; pb < pb1; pb++) {
                                    uint8_t byte = blk[(size_t)pb * 32u + (size_t)rl];
                                    isum += (int32_t)st->i8_lut_u8[((size_t)pb * 2u + 0u) * 16u + (byte & 0x0Fu)];
                                    isum += (int32_t)st->i8_lut_u8[((size_t)pb * 2u + 1u) * 16u + (byte >> 4)];
                                }
                                isum -= (pb1 - pb0) * 2 * 63;
                                acc += (float)isum * st->i8_pair_scales[gg];
                            }
                            u = acc * pw3->row_scales[(size_t)rb * 32u + (size_t)rl];
                        } else {
                            int32_t ng = w3->padded_cols / 5;
                            const uint8_t* qr = w3->qs + (size_t)r * (size_t)ng;
                            float s = 0.0f;
                            for (int32_t gg = 0; gg < ng; gg++) s += st->t158_lut[(size_t)gg * 256u + qr[gg]];
                            u = s * f16_to_f32_fast(w3->scales[r]);
                        }
                        st->hb[r] = (g * g) * u;
                    }
                }
            }
            st->worker_zeros[tid] = zeros;
            break;
        }
        case TASK_GEMM_K: {
            int32_t K = st->task_k;
            int32_t rows = st->task_w->rows;
            int32_t chunk = (rows + nt - 1) / nt;
            int32_t r0 = tid * chunk, r1 = r0 + chunk;
            if (r1 > rows) r1 = rows;
            const SilMatrix* w = st->task_w;
            for (int32_t r = r0; r < r1; r++) {
                if (w->quant_type == SIL_QUANT_FP32) {
                    const float* wr = w->f32 + (size_t)r * w->cols;
                    for (int32_t kk = 0; kk < K; kk++) {
                        st->task_y[(size_t)kk * st->task_stride_y + r] =
                            gemv_fp32_row(wr, st->task_x + (size_t)kk * st->task_stride_x, w->cols);
                    }
                } else if (w->quant_type == SIL_QUANT_Q4_0) {
                    for (int32_t kk = 0; kk < K; kk++) {
                        st->task_y[(size_t)kk * st->task_stride_y + r] =
                            gemv_q4_0_row_f32(w, st->task_x + (size_t)kk * st->task_stride_x, r);
                    }
                } else {
                    int32_t ng = w->padded_cols / 5;
                    const uint8_t* qr = w->qs + (size_t)r * (size_t)ng;
                    float sc = f16_to_f32_fast(w->scales[r]);
                    float acc[AVX2_PREFILL_K] = {0};
                    size_t lut_stride = (size_t)ng * 256u;
                    for (int32_t g = 0; g < ng; g++) {
                        uint8_t idx = qr[g];
                        size_t goff = (size_t)g * 256u + idx;
                        for (int32_t kk = 0; kk < K; kk++) {
                            acc[kk] += st->t158_lut_k[(size_t)kk * lut_stride + goff];
                        }
                    }
                    for (int32_t kk = 0; kk < K; kk++) {
                        st->task_y[(size_t)kk * st->task_stride_y + r] = acc[kk] * sc;
                    }
                }
            }
            break;
        }
        default: break;
    }
}

static SilThreadRet SIL_THREAD_CALL avx2_worker_entry(void* arg) {
    Avx2Worker* wk = (Avx2Worker*)arg;
    SilAvx2State* st = wk->st;
    int32_t my_gen = 0;
    for (;;) {
        int32_t g;
        uint32_t spins = 0;
        while ((g = sil_atomic_load(&st->task_gen)) == my_gen) {
            sil_cpu_pause();
            if (++spins >= 65536u && (spins & 1023u) == 0u) sil_thread_yield();
        }
        my_gen = g;
        if (st->task_kind == TASK_STOP) break;
        run_task_slice(st, wk->tid);
        sil_atomic_inc(&st->task_done);
    }
    return 0;
}

static void dispatch_parallel(SilAvx2State* st, Avx2TaskKind kind) {
    st->task_kind = (int32_t)kind;
    if (st->num_threads <= 1) {
        run_task_slice(st, 0);
        return;
    }
    sil_atomic_store(&st->task_done, 0);
    sil_atomic_store(&st->task_next, 0);
    sil_mem_barrier();
    sil_atomic_inc(&st->task_gen);
    run_task_slice(st, 0);
    int32_t need = st->num_threads - 1;
    uint32_t spins = 0;
    while (sil_atomic_load(&st->task_done) < need) {
        sil_cpu_pause();
        if (++spins >= 65536u && (spins & 1023u) == 0u) sil_thread_yield();
    }
}

static void prepare_input_scratch(SilAvx2State* st, const SilMatrix* w, const float* x) {
    if (w->quant_type == SIL_QUANT_T158) {
        if (st->fast_vnni) {
            build_t158_lut_u8(x, w->cols, w->padded_cols, st->i8_lut_u8, st->i8_pair_scales);
        } else {
            build_t158_lut_f32(x, w->cols, st->t158_lut);
        }
    } else if (w->quant_type == SIL_QUANT_Q4_0 && st->fast_vnni) {
        quantize_x_i8_blocks(x, w->cols, w->padded_cols, st->xq_i8, st->xq_scales, st->xq_sums);
    }
}

static void run_gemv(SilAvx2State* st, const SilMatrix* w, const T158Packed32* pw, const float* x, float* y) {
    prepare_input_scratch(st, w, x);
    st->task_w = w;
    st->task_pw = pw;
    st->task_x = x;
    st->task_y = y;
    dispatch_parallel(st, TASK_GEMV);
}

/* ---------------- KV Store Helper ---------------- */

static void avx2_kv_store(SilAvx2State* st, int32_t l, int32_t pos, const float* k, const float* v) {
    const SilConfig* c = &st->m->cfg;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    size_t slot_off = ((size_t)l * (size_t)c->max_seq_len + (size_t)pos) * (size_t)kv_dim;
    if (st->kv_type == SIL_KV_FP16) {
        uint16_t* kd = st->k_cache_f16 + slot_off;
        uint16_t* vd = st->v_cache_f16 + slot_off;
        int32_t i = 0;
        for (; i + 8 <= kv_dim; i += 8) {
            _mm_storeu_si128((__m128i*)(kd + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128((__m128i*)(vd + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        for (; i < kv_dim; i++) {
            kd[i] = f32_to_f16_fast(k[i]);
            vd[i] = f32_to_f16_fast(v[i]);
        }
    } else if (st->kv_type == SIL_KV_INT8) {
        size_t s_off = ((size_t)l * (size_t)c->max_seq_len + (size_t)pos) * (size_t)c->n_kv_heads;
        sil_layer_kv_quant_i8(k, c->n_kv_heads, c->head_dim, st->k_cache_i8 + slot_off, st->k_scales + s_off);
        sil_layer_kv_quant_i8(v, c->n_kv_heads, c->head_dim, st->v_cache_i8 + slot_off, st->v_scales + s_off);
    } else {
        memcpy(st->k_cache + slot_off, k, (size_t)kv_dim * sizeof(float));
        memcpy(st->v_cache + slot_off, v, (size_t)kv_dim * sizeof(float));
    }
}

/* ---------------- Public Lifecycle ---------------- */

SilAvx2State* avx2_state_create_opts(const SilModel* m, int num_threads, int fast_vnni, SilKvType kv_type) {
    if (!m) return NULL;
    SilAvx2State* st = (SilAvx2State*)sil_os_alloc_aligned(sizeof(SilAvx2State), 64);
    if (!st) return NULL;
    st->m = m;
    st->fast_vnni = fast_vnni ? 1 : 0;
    st->kv_type = kv_type;
    int n_avail = sil_cpu_build_pin_order(st->pin_cpus, AVX2_MAX_THREADS, &st->n_pcores);
    if (num_threads <= 0) {
        size_t act = sil_model_active_bytes(m);
        if (act < 4u * 1024u * 1024u) num_threads = 2;
        else if (act < 25u * 1024u * 1024u) num_threads = 4;
        else num_threads = (st->n_pcores > 0) ? st->n_pcores : 8;
    }
    if (num_threads > AVX2_MAX_THREADS) num_threads = AVX2_MAX_THREADS;
    if (n_avail > 0 && num_threads > n_avail) num_threads = n_avail;
#ifdef SIL_SINGLE_THREAD
    num_threads = 1;
#endif
    st->num_threads = num_threads;
#if defined(__linux__)
    st->use_work_stealing = (st->num_threads > 1) ? 1 : 0;
#else
    st->use_work_stealing = (st->num_threads > 2 * st->n_pcores) ? 1 : 0;
#endif

    const SilConfig* c = &m->cfg;
    int32_t q_dim = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t d = c->d_model;

    int32_t max_ff = c->d_ff;
    if (c->arch_flags & SIL_FLAG_MOE) {
        if (m->moe.d_ff_shared > max_ff) max_ff = m->moe.d_ff_shared;
        if (m->moe.d_ff_expert > max_ff) max_ff = m->moe.d_ff_expert;
    }
    st->x      = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
    st->xb     = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
    st->xb2    = (float*)sil_os_alloc_aligned((size_t)q_dim * sizeof(float), 64);
    st->hb     = (float*)sil_os_alloc_aligned((size_t)max_ff * sizeof(float), 64);
    st->hb2    = (float*)sil_os_alloc_aligned((size_t)max_ff * sizeof(float), 64);
    if (c->arch_flags & SIL_FLAG_MOE) {
        st->moe_tmp = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
        st->moe_obs_prev = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
    }
    st->q      = (float*)sil_os_alloc_aligned((size_t)q_dim * sizeof(float), 64);
    st->k      = (float*)sil_os_alloc_aligned((size_t)kv_dim * sizeof(float), 64);
    st->v      = (float*)sil_os_alloc_aligned((size_t)kv_dim * sizeof(float), 64);
    st->v0_cur = (float*)sil_os_alloc_aligned((size_t)kv_dim * sizeof(float), 64);
    if (c->arch_flags & SIL_FLAG_ATTNRES) {
        st->ar_pool = (float*)sil_os_alloc_aligned((size_t)SIL_ATTNRES_MAX_SRC * (size_t)d * sizeof(float), 64);
        st->ar_p    = (float*)sil_os_alloc_aligned((size_t)d * sizeof(float), 64);
    }
    st->att    = (float*)sil_os_alloc_aligned((size_t)c->n_heads * (size_t)c->max_seq_len * sizeof(float), 64);
    st->logits = (float*)sil_os_alloc_aligned((size_t)c->vocab_size * sizeof(float), 64);

    st->px   = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)d * sizeof(float), 64);
    st->pxb  = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)d * sizeof(float), 64);
    st->pxb2 = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)q_dim * sizeof(float), 64);
    st->phb  = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)max_ff * sizeof(float), 64);
    st->phb2 = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)max_ff * sizeof(float), 64);
    st->pq   = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)q_dim * sizeof(float), 64);
    st->pk   = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)kv_dim * sizeof(float), 64);
    st->pv   = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)kv_dim * sizeof(float), 64);
    st->pv0  = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)kv_dim * sizeof(float), 64);
    if (c->arch_flags & SIL_FLAG_ATTNRES) {
        st->par_pool = (float*)sil_os_alloc_aligned((size_t)SIL_ATTNRES_MAX_SRC * (size_t)AVX2_PREFILL_K * (size_t)d * sizeof(float), 64);
        st->par_p    = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)d * sizeof(float), 64);
    }

    int32_t max_in = d;
    if (q_dim > max_in) max_in = q_dim;
    if (max_ff > max_in) max_in = max_ff;
    int32_t max_pcols = ((max_in + 79) / 80) * 80;
    int32_t max_ng = max_pcols / 5;
    st->t158_lut       = (float*)sil_os_alloc_aligned((size_t)max_ng * 256u * sizeof(float), 64);
    st->t158_lut_k     = (float*)sil_os_alloc_aligned((size_t)AVX2_PREFILL_K * (size_t)max_ng * 256u * sizeof(float), 64);
    st->i8_lut_u8      = (uint8_t*)sil_os_alloc_aligned((size_t)(max_pcols / 2) * 16u, 64);
    st->i8_pair_scales = (float*)sil_os_alloc_aligned((size_t)(max_pcols / 4 + 16) * sizeof(float), 64);
    st->xq_i8          = (int8_t*)sil_os_alloc_aligned((size_t)max_pcols, 64);
    st->xq_scales      = (float*)sil_os_alloc_aligned((size_t)(max_pcols / 32 + 4) * sizeof(float), 64);
    st->xq_sums        = (int32_t*)sil_os_alloc_aligned((size_t)(max_pcols / 32 + 4) * sizeof(int32_t), 64);
    st->active_idx     = (int32_t*)sil_os_alloc_aligned((size_t)max_ff * sizeof(int32_t), 64);

    size_t kv_elems = (size_t)c->n_layers * (size_t)c->max_seq_len * (size_t)kv_dim;
    if (kv_type == SIL_KV_FP16) {
        st->k_cache_f16 = (uint16_t*)sil_os_alloc_aligned(kv_elems * sizeof(uint16_t), 64);
        st->v_cache_f16 = (uint16_t*)sil_os_alloc_aligned(kv_elems * sizeof(uint16_t), 64);
    } else if (kv_type == SIL_KV_INT8) {
        size_t s_elems = (size_t)c->n_layers * (size_t)c->max_seq_len * (size_t)c->n_kv_heads;
        st->k_cache_i8 = (int8_t*)sil_os_alloc_aligned(kv_elems, 64);
        st->v_cache_i8 = (int8_t*)sil_os_alloc_aligned(kv_elems, 64);
        st->k_scales   = (float*)sil_os_alloc_aligned(s_elems * sizeof(float), 64);
        st->v_scales   = (float*)sil_os_alloc_aligned(s_elems * sizeof(float), 64);
    } else {
        st->k_cache = (float*)sil_os_alloc_aligned(kv_elems * sizeof(float), 64);
        st->v_cache = (float*)sil_os_alloc_aligned(kv_elems * sizeof(float), 64);
    }

    int32_t half_hd = c->head_dim / 2;
    st->rope_cos = (float*)sil_os_alloc_aligned((size_t)c->max_seq_len * (size_t)half_hd * sizeof(float), 64);
    st->rope_sin = (float*)sil_os_alloc_aligned((size_t)c->max_seq_len * (size_t)half_hd * sizeof(float), 64);
    sil_layer_rope_build_tables(st->rope_cos, st->rope_sin, c->max_seq_len, c->head_dim, c->rope_theta);

    /* Pre-pack T158 matrices for 256-bit vpshufb INT8 + sparse W2^T */
    st->lpack = (Avx2LayerPack*)calloc((size_t)c->n_layers, sizeof(Avx2LayerPack));
    if (st->lpack && c->quant_type == SIL_QUANT_T158) {
        for (int32_t l = 0; l < c->n_layers; l++) {
            const SilLayer* L = &m->layers[l];
            Avx2LayerPack* P = &st->lpack[l];
            if (st->fast_vnni) {
                pack_t158_32(&L->wq, &P->wq);
                pack_t158_32(&L->wk, &P->wk);
                pack_t158_32(&L->wv, &P->wv);
                pack_t158_32(&L->wo, &P->wo);
                if (L->w1.rows > 0) {
                    pack_t158_32(&L->w1, &P->w1);
                    pack_t158_32(&L->w3, &P->w3);
                    pack_t158_32(&L->w2, &P->w2);
                }
                if (L->is_moe) {
                    int32_t E = m->moe.n_experts;
                    P->ew1 = (T158Packed32*)calloc((size_t)E, sizeof(T158Packed32));
                    P->ew3 = (T158Packed32*)calloc((size_t)E, sizeof(T158Packed32));
                    P->ew2 = (T158Packed32*)calloc((size_t)E, sizeof(T158Packed32));
                    if (P->ew1 && P->ew3 && P->ew2) {
                        for (int32_t e = 0; e < E; e++) {
                            pack_t158_32(&L->exp_w1[e], &P->ew1[e]);
                            pack_t158_32(&L->exp_w3[e], &P->ew3[e]);
                            pack_t158_32(&L->exp_w2[e], &P->ew2[e]);
                        }
                    }
                }
            }
            if (!L->is_moe && !(c->arch_flags & SIL_FLAG_SILU) && L->w2.rows > 0 && (size_t)d * (size_t)L->w2.cols <= (64u * 1024u * 1024u)) {
                pack_t158_sparse_col(&L->w2, &P->w2_col);
            }
        }
        if (st->fast_vnni) {
            pack_t158_32(&m->lm_head, &st->lm_head_pack);
        }
    }

    for (int i = 0; i < st->num_threads; i++) {
        st->workers[i].st = st;
        st->workers[i].tid = i;
    }
    if (st->num_threads > 1) {
#if defined(_WIN32) && !defined(SIL_XBOX_UWP)
        st->orig_main_aff = SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1ULL << st->pin_cpus[0]);
#elif defined(__linux__) && defined(_GNU_SOURCE) && !defined(SIL_SINGLE_THREAD)
        CPU_ZERO(&st->orig_main_aff);
        if (pthread_getaffinity_np(pthread_self(), sizeof(st->orig_main_aff), &st->orig_main_aff) == 0) {
            st->has_orig_aff = 1;
        }
        sil_thread_pin_current(st->pin_cpus[0]);
#endif
    }
    for (int i = 1; i < st->num_threads; i++) {
        st->workers[i].handle = sil_thread_create(avx2_worker_entry, &st->workers[i]);
        if (i < n_avail) sil_thread_pin_and_boost(st->workers[i].handle, st->pin_cpus[i]);
    }
    return st;
}

SilAvx2State* avx2_state_create(const SilModel* m, int num_threads) {
    return avx2_state_create_opts(m, num_threads, 0, SIL_KV_FP32);
}

void avx2_state_free(SilAvx2State* st) {
    if (!st) return;
    if (st->num_threads > 1) {
        st->task_kind = (int32_t)TASK_STOP;
        sil_mem_barrier();
        sil_atomic_inc(&st->task_gen);
        for (int i = 1; i < st->num_threads; i++) {
            sil_thread_join(st->workers[i].handle);
        }
#if defined(_WIN32) && !defined(SIL_XBOX_UWP)
        if (st->orig_main_aff != 0) SetThreadAffinityMask(GetCurrentThread(), st->orig_main_aff);
#elif defined(__linux__) && defined(_GNU_SOURCE) && !defined(SIL_SINGLE_THREAD)
        if (st->has_orig_aff) pthread_setaffinity_np(pthread_self(), sizeof(st->orig_main_aff), &st->orig_main_aff);
#endif
    }
    if (st->lpack) {
        for (int32_t l = 0; l < st->m->cfg.n_layers; l++) {
            free_t158_32(&st->lpack[l].wq);
            free_t158_32(&st->lpack[l].wk);
            free_t158_32(&st->lpack[l].wv);
            free_t158_32(&st->lpack[l].wo);
            free_t158_32(&st->lpack[l].w1);
            free_t158_32(&st->lpack[l].w3);
            free_t158_32(&st->lpack[l].w2);
            free_t158_sparse_col(&st->lpack[l].w2_col);
            if (st->m->layers[l].is_moe) {
                int32_t E = st->m->moe.n_experts;
                if (st->lpack[l].ew1) { for (int32_t e = 0; e < E; e++) free_t158_32(&st->lpack[l].ew1[e]); free(st->lpack[l].ew1); }
                if (st->lpack[l].ew3) { for (int32_t e = 0; e < E; e++) free_t158_32(&st->lpack[l].ew3[e]); free(st->lpack[l].ew3); }
                if (st->lpack[l].ew2) { for (int32_t e = 0; e < E; e++) free_t158_32(&st->lpack[l].ew2[e]); free(st->lpack[l].ew2); }
            }
        }
        free(st->lpack);
    }
    free_t158_32(&st->lm_head_pack);
    sil_os_free_aligned(st->rope_cos);
    sil_os_free_aligned(st->rope_sin);
    sil_os_free_aligned(st->x);
    sil_os_free_aligned(st->xb);
    sil_os_free_aligned(st->xb2);
    sil_os_free_aligned(st->hb);
    sil_os_free_aligned(st->hb2);
    sil_os_free_aligned(st->q);
    sil_os_free_aligned(st->k);
    sil_os_free_aligned(st->v);
    sil_os_free_aligned(st->v0_cur);
    sil_os_free_aligned(st->ar_pool);
    sil_os_free_aligned(st->ar_p);
    sil_os_free_aligned(st->moe_tmp);
    sil_os_free_aligned(st->moe_obs_prev);
    sil_os_free_aligned(st->att);
    sil_os_free_aligned(st->logits);
    sil_os_free_aligned(st->px);
    sil_os_free_aligned(st->pxb);
    sil_os_free_aligned(st->pxb2);
    sil_os_free_aligned(st->phb);
    sil_os_free_aligned(st->phb2);
    sil_os_free_aligned(st->pq);
    sil_os_free_aligned(st->pk);
    sil_os_free_aligned(st->pv);
    sil_os_free_aligned(st->pv0);
    sil_os_free_aligned(st->par_pool);
    sil_os_free_aligned(st->par_p);
    sil_os_free_aligned(st->t158_lut);
    sil_os_free_aligned(st->t158_lut_k);
    sil_os_free_aligned(st->i8_lut_u8);
    sil_os_free_aligned(st->i8_pair_scales);
    sil_os_free_aligned(st->xq_i8);
    sil_os_free_aligned(st->xq_scales);
    sil_os_free_aligned(st->xq_sums);
    sil_os_free_aligned(st->active_idx);
    sil_os_free_aligned(st->k_cache);
    sil_os_free_aligned(st->v_cache);
    sil_os_free_aligned(st->k_cache_f16);
    sil_os_free_aligned(st->v_cache_f16);
    sil_os_free_aligned(st->k_cache_i8);
    sil_os_free_aligned(st->v_cache_i8);
    sil_os_free_aligned(st->k_scales);
    sil_os_free_aligned(st->v_scales);
    sil_os_free_aligned(st);
}

void avx2_state_reset_kv(SilAvx2State* st) {
    if (!st) return;
    const SilConfig* c = &st->m->cfg;
    size_t kv_elems = (size_t)c->n_layers * (size_t)c->max_seq_len * (size_t)(c->n_kv_heads * c->head_dim);
    if (st->k_cache) { memset(st->k_cache, 0, kv_elems * sizeof(float)); memset(st->v_cache, 0, kv_elems * sizeof(float)); }
    if (st->k_cache_f16) { memset(st->k_cache_f16, 0, kv_elems * sizeof(uint16_t)); memset(st->v_cache_f16, 0, kv_elems * sizeof(uint16_t)); }
    if (st->k_cache_i8) {
        size_t s_elems = (size_t)c->n_layers * (size_t)c->max_seq_len * (size_t)c->n_kv_heads;
        memset(st->k_cache_i8, 0, kv_elems); memset(st->v_cache_i8, 0, kv_elems);
        memset(st->k_scales, 0, s_elems * sizeof(float)); memset(st->v_scales, 0, s_elems * sizeof(float));
    }
    st->ffn_zero_count = 0;
    st->ffn_total_count = 0;
}

int avx2_state_save_kv(const SilAvx2State* st, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    if (!st) return -1;
    const void* kb = (st->kv_type == SIL_KV_FP16) ? (const void*)st->k_cache_f16
                   : (st->kv_type == SIL_KV_INT8) ? (const void*)st->k_cache_i8 : (const void*)st->k_cache;
    const void* vb = (st->kv_type == SIL_KV_FP16) ? (const void*)st->v_cache_f16
                   : (st->kv_type == SIL_KV_INT8) ? (const void*)st->v_cache_i8 : (const void*)st->v_cache;
    return sil_kv_snapshot_write(path, &st->m->cfg, st->kv_type, n_tokens, prefix_hash,
                                 kb, vb, st->k_scales, st->v_scales);
}

int avx2_state_load_kv(SilAvx2State* st, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    if (!st) return -1;
    avx2_state_reset_kv(st);
    void* kb = (st->kv_type == SIL_KV_FP16) ? (void*)st->k_cache_f16
             : (st->kv_type == SIL_KV_INT8) ? (void*)st->k_cache_i8 : (void*)st->k_cache;
    void* vb = (st->kv_type == SIL_KV_FP16) ? (void*)st->v_cache_f16
             : (st->kv_type == SIL_KV_INT8) ? (void*)st->v_cache_i8 : (void*)st->v_cache;
    return sil_kv_snapshot_read(path, &st->m->cfg, st->kv_type, out_n_tokens, out_prefix_hash,
                                kb, vb, st->k_scales, st->v_scales);
}

void avx2_set_moe_observer(SilAvx2State* st, const SilMoeObserver* obs) {
    if (st) st->moe_obs = obs;
}

double avx2_get_ffn_sparsity(const SilAvx2State* st) {
    if (!st || st->ffn_total_count == 0) return 0.0;
    return 100.0 * (double)st->ffn_zero_count / (double)st->ffn_total_count;
}

/* ---------------- Forward Pass ---------------- */

static int32_t avx2_forward_token_internal(SilAvx2State* st, int32_t token, int32_t pos, float* out_logits, int skip_lm_head) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t half_hd = c->head_dim / 2;

    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    memcpy(st->x, m->token_emb + (size_t)token * (size_t)d, (size_t)d * sizeof(float));
    const float* rcos = st->rope_cos + (size_t)pos * (size_t)half_hd;
    const float* rsin = st->rope_sin + (size_t)pos * (size_t)half_hd;
    int use_ar = (c->arch_flags & SIL_FLAG_ATTNRES) != 0;
    int32_t ar_n_comp = 0, ar_has_p = 0, ar_s_blk = sil_attnres_block_size(c->n_layers);
    if (use_ar) {
        memcpy(st->ar_pool, st->x, (size_t)d * sizeof(float));
        ar_n_comp = 1;
        ar_has_p = 0;
    }

    for (int32_t l = 0; l < c->n_layers; l++) {
        const SilLayer* L = &m->layers[l];
        const Avx2LayerPack* P = st->lpack ? &st->lpack[l] : NULL;
        if (use_ar) {
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            if (ar_has_p) srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_att, d, c->rms_eps);
        }

        avx2_rmsnorm(st->xb, st->x, L->rms_att, d, c->rms_eps);

        /* Fused QKV input prep + parallel GEMV */
        prepare_input_scratch(st, &L->wq, st->xb);
        st->task_w = &L->wq; st->task_pw = P ? &P->wq : NULL; st->task_y = st->q;
        st->task_w2 = &L->wk; st->task_pw2 = P ? &P->wk : NULL; st->task_y2 = st->k;
        st->task_w3 = &L->wv; st->task_pw3 = P ? &P->wv : NULL; st->task_y3 = st->v;
        st->task_x = st->xb;
        dispatch_parallel(st, TASK_GEMV_QKV);

        sil_layer_rope_apply(st->q, c->n_heads, c->head_dim, rcos, rsin);
        sil_layer_rope_apply(st->k, c->n_kv_heads, c->head_dim, rcos, rsin);
        if (c->arch_flags & SIL_FLAG_QKNORM) {
            sil_layer_qknorm_apply(st->q, c->n_heads, c->head_dim, c->rms_eps);
            sil_layer_qknorm_apply(st->k, c->n_kv_heads, c->head_dim, c->rms_eps);
        }
        if (c->arch_flags & SIL_FLAG_VRES) {
            sil_layer_vres_apply(st->v, st->v0_cur, kv_dim, l);
        }

        avx2_kv_store(st, l, pos, st->k, st->v);

        st->task_layer = l;
        st->task_pos = pos;
        dispatch_parallel(st, TASK_ATTN);

        if (c->use_subln) avx2_rmsnorm(st->xb2, st->xb2, L->rms_sub_att, c->n_heads * c->head_dim, c->rms_eps);
        run_gemv(st, &L->wo, P ? &P->wo : NULL, st->xb2, st->xb);
        if (use_ar) {
            if (!ar_has_p) { memcpy(st->ar_p, st->xb, (size_t)d * sizeof(float)); ar_has_p = 1; }
            else { avx2_residual_add(st->ar_p, st->xb, d); }
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_ffn, d, c->rms_eps);
        } else {
            avx2_residual_add(st->x, st->xb, d);
        }

        /* FFN (dense or Fine-Grained Sparse MoE) */
        avx2_rmsnorm(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
        if (L->is_moe) {
            float* dst = use_ar ? st->ar_p : st->x;
            if (L->w1.rows > 0) {
                int32_t ff = L->w1.rows;
                if (c->arch_flags & SIL_FLAG_SILU) {
                    prepare_input_scratch(st, &L->w1, st->xb);
                    st->task_w = &L->w1; st->task_pw = P ? &P->w1 : NULL; st->task_x = st->xb; st->task_y = st->hb;
                    dispatch_parallel(st, TASK_GEMV);
                    st->task_w = &L->w3; st->task_pw = P ? &P->w3 : NULL; st->task_y = st->hb2;
                    dispatch_parallel(st, TASK_GEMV);
                    sil_layer_silu_mul_inplace(st->hb, st->hb2, ff);
                } else {
                    run_gemv(st, &L->w1, P ? &P->w1 : NULL, st->xb, st->hb);
                    if (L->w3.quant_type == SIL_QUANT_T158 && !st->fast_vnni) build_t158_lut_f32(st->xb, d, st->t158_lut);
                    for (int i = 0; i < st->num_threads; i++) st->worker_zeros[i] = 0;
                    st->task_layer = l; st->task_w = &L->w3; st->task_pw = P ? &P->w3 : NULL;
                    dispatch_parallel(st, TASK_FFN_RELU2_W3);
                    uint64_t zeros = 0;
                    for (int i = 0; i < st->num_threads; i++) zeros += st->worker_zeros[i];
                    st->ffn_zero_count += zeros;
                    st->ffn_total_count += (uint64_t)ff;
                }
                if (c->use_subln && L->rms_sub_ffn) avx2_rmsnorm(st->hb, st->hb, L->rms_sub_ffn, ff, c->rms_eps);
                run_gemv(st, &L->w2, P ? &P->w2 : NULL, st->hb, st->moe_tmp);
                avx2_residual_add(dst, st->moe_tmp, d);
            }
            const SilMoeObserver* obs = st->moe_obs;
            int32_t top_idx[SIL_MOE_MAX_TOPK];
            float top_w[SIL_MOE_MAX_TOPK];
            sil_layer_moe_route(st->xb, L->router_w, L->router_bias, d, m->moe.n_experts, m->moe.top_k, top_idx, top_w);
            SilMoeRouteInfo info;
            if (obs && obs->on_route) {
                memset(&info, 0, sizeof(info));
                info.layer = l;
                info.n_experts = m->moe.n_experts;
                info.top_k = m->moe.top_k;
                info.token_id = token;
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
                if (obs && obs->ko_layer == l && obs->ko_expert == e) {
                    continue;
                }
                const SilMatrix* ew1 = &L->exp_w1[e];
                const SilMatrix* ew3 = &L->exp_w3[e];
                const SilMatrix* ew2 = &L->exp_w2[e];
                const T158Packed32* pw1 = (P && P->ew1) ? &P->ew1[e] : NULL;
                const T158Packed32* pw3 = (P && P->ew3) ? &P->ew3[e] : NULL;
                const T158Packed32* pw2 = (P && P->ew2) ? &P->ew2[e] : NULL;
                int32_t ff = ew1->rows;
                uint64_t zeros = 0;
                if (c->arch_flags & SIL_FLAG_SILU) {
                    prepare_input_scratch(st, ew1, st->xb);
                    st->task_w = ew1; st->task_pw = pw1; st->task_x = st->xb; st->task_y = st->hb;
                    dispatch_parallel(st, TASK_GEMV);
                    st->task_w = ew3; st->task_pw = pw3; st->task_y = st->hb2;
                    dispatch_parallel(st, TASK_GEMV);
                    sil_layer_silu_mul_inplace(st->hb, st->hb2, ff);
                } else {
                    run_gemv(st, ew1, pw1, st->xb, st->hb);
                    if (ew3->quant_type == SIL_QUANT_T158 && !st->fast_vnni) build_t158_lut_f32(st->xb, d, st->t158_lut);
                    for (int i = 0; i < st->num_threads; i++) st->worker_zeros[i] = 0;
                    st->task_layer = l; st->task_w = ew3; st->task_pw = pw3;
                    dispatch_parallel(st, TASK_FFN_RELU2_W3);
                    for (int i = 0; i < st->num_threads; i++) zeros += st->worker_zeros[i];
                    st->ffn_zero_count += zeros;
                    st->ffn_total_count += (uint64_t)ff;
                }
                run_gemv(st, ew2, pw2, st->hb, st->moe_tmp);
                for (int32_t i = 0; i < d; i++) dst[i] += w * st->moe_tmp[i];
                if (obs && obs->on_route) {
                    double nsq = 0.0;
                    for (int32_t i = 0; i < d; i++) nsq += (double)st->moe_tmp[i] * (double)st->moe_tmp[i];
                    float l2 = (float)sqrt(nsq);
                    info.out_l2[j] = l2;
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
            if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == c->n_layers - 1))) {
                memcpy(st->ar_pool + (size_t)ar_n_comp * d, st->ar_p, (size_t)d * sizeof(float));
                ar_n_comp++;
                ar_has_p = 0;
            }
            continue;
        }
        if (c->arch_flags & SIL_FLAG_SILU) {
            prepare_input_scratch(st, &L->w1, st->xb);
            st->task_w = &L->w1; st->task_pw = P ? &P->w1 : NULL; st->task_x = st->xb; st->task_y = st->hb;
            dispatch_parallel(st, TASK_GEMV);
            st->task_w = &L->w3; st->task_pw = P ? &P->w3 : NULL; st->task_y = st->hb2;
            dispatch_parallel(st, TASK_GEMV);
            sil_layer_silu_mul_inplace(st->hb, st->hb2, c->d_ff);
            if (c->use_subln) avx2_rmsnorm(st->hb, st->hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
            run_gemv(st, &L->w2, P ? &P->w2 : NULL, st->hb, st->xb);
        } else {
            run_gemv(st, &L->w1, P ? &P->w1 : NULL, st->xb, st->hb);
            if (L->w3.quant_type == SIL_QUANT_T158 && !st->fast_vnni) {
                build_t158_lut_f32(st->xb, d, st->t158_lut);
            }
            for (int i = 0; i < st->num_threads; i++) st->worker_zeros[i] = 0;
            st->task_layer = l;
            st->task_w = &L->w3;
            st->task_pw = P ? &P->w3 : NULL;
            dispatch_parallel(st, TASK_FFN_RELU2_W3);
            uint64_t zeros = 0;
            for (int i = 0; i < st->num_threads; i++) zeros += st->worker_zeros[i];
            st->ffn_zero_count += zeros;
            st->ffn_total_count += (uint64_t)c->d_ff;

            if (c->use_subln) avx2_rmsnorm(st->hb, st->hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);

            int32_t na = 0;
            for (int32_t i = 0; i < c->d_ff; i++) {
                if (st->hb[i] != 0.0f) st->active_idx[na++] = i;
            }
            if (!st->fast_vnni && P && P->w2_col.col_major && na * 5 <= c->d_ff * 2) {
                gemv_t158_sparse_col(&P->w2_col, st->hb, st->active_idx, na, st->xb);
            } else {
                run_gemv(st, &L->w2, P ? &P->w2 : NULL, st->hb, st->xb);
            }
        }
        if (use_ar) {
            avx2_residual_add(st->ar_p, st->xb, d);
            if (((l + 1) % ar_s_blk == 0) || (l == c->n_layers - 1)) {
                memcpy(st->ar_pool + (size_t)ar_n_comp * d, st->ar_p, (size_t)d * sizeof(float));
                ar_n_comp++;
                ar_has_p = 0;
            }
        } else {
            avx2_residual_add(st->x, st->xb, d);
        }
    }

    if (skip_lm_head) return 0;
    if (use_ar) {
        float* srcs[SIL_ATTNRES_MAX_SRC];
        for (int32_t k = 0; k < ar_n_comp; k++) srcs[k] = st->ar_pool + (size_t)k * d;
        sil_layer_attnres_forward(st->x, srcs, ar_n_comp, m->attnres_final, d, c->rms_eps);
    }
    avx2_rmsnorm(st->xb, st->x, m->rms_final, d, c->rms_eps);
    run_gemv(st, &m->lm_head, st->lm_head_pack.data ? &st->lm_head_pack : NULL, st->xb, st->logits);
    return sil_layer_softcap_and_argmax(st->logits, c->vocab_size, c->arch_flags, out_logits);
}

int32_t avx2_forward_token(SilAvx2State* st, int32_t token, int32_t pos, float* out_logits) {
    return avx2_forward_token_internal(st, token, pos, out_logits, 0);
}

int avx2_prefill_tokens(SilAvx2State* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!st || !tokens || n_tokens <= 0) return 0;
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    if (start_pos < 0 || start_pos + n_tokens > c->max_seq_len) return -1;
    int32_t d = c->d_model;
    int32_t q_dim = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t half_hd = c->head_dim / 2;

    int i = 0;
    if (c->arch_flags & SIL_FLAG_MOE) {
        for (; i < n_tokens; i++) {
            avx2_forward_token_internal(st, tokens[i], start_pos + i, NULL, 1);
        }
        return 0;
    }
    int use_ar = (c->arch_flags & SIL_FLAG_ATTNRES) != 0;
    int32_t ar_s_blk = sil_attnres_block_size(c->n_layers);
    while (i + AVX2_PREFILL_K <= n_tokens) {
        int K = AVX2_PREFILL_K;
        int32_t ar_n_comp = 0, ar_has_p = 0;
        for (int kk = 0; kk < K; kk++) {
            int32_t tok = tokens[i + kk];
            if (tok < 0 || tok >= c->vocab_size) tok = 0;
            memcpy(st->px + (size_t)kk * d, m->token_emb + (size_t)tok * d, (size_t)d * sizeof(float));
        }
        if (use_ar) {
            memcpy(st->par_pool, st->px, (size_t)K * (size_t)d * sizeof(float));
            ar_n_comp = 1;
            ar_has_p = 0;
        }
        for (int32_t l = 0; l < c->n_layers; l++) {
            const SilLayer* L = &m->layers[l];
            for (int kk = 0; kk < K; kk++) {
                if (use_ar) {
                    float* srcs[SIL_ATTNRES_MAX_SRC];
                    int32_t ns = 0;
                    for (int32_t s = 0; s < ar_n_comp; s++) srcs[ns++] = st->par_pool + ((size_t)s * (size_t)K + (size_t)kk) * d;
                    if (ar_has_p) srcs[ns++] = st->par_p + (size_t)kk * d;
                    sil_layer_attnres_forward(st->px + (size_t)kk * d, srcs, ns, L->attnres_att, d, c->rms_eps);
                }
                avx2_rmsnorm(st->pxb + (size_t)kk * d, st->px + (size_t)kk * d, L->rms_att, d, c->rms_eps);
            }
            if (L->wq.quant_type == SIL_QUANT_T158) {
                size_t lstr = (size_t)(L->wq.padded_cols / 5) * 256u;
                for (int kk = 0; kk < K; kk++) {
                    build_t158_lut_f32(st->pxb + (size_t)kk * d, d, st->t158_lut_k + (size_t)kk * lstr);
                }
            }
            st->task_k = K;
            st->task_x = st->pxb; st->task_stride_x = d;
            st->task_w = &L->wq; st->task_y = st->pq; st->task_stride_y = q_dim;
            dispatch_parallel(st, TASK_GEMM_K);
            st->task_w = &L->wk; st->task_y = st->pk; st->task_stride_y = kv_dim;
            dispatch_parallel(st, TASK_GEMM_K);
            st->task_w = &L->wv; st->task_y = st->pv; st->task_stride_y = kv_dim;
            dispatch_parallel(st, TASK_GEMM_K);

            for (int kk = 0; kk < K; kk++) {
                int32_t p = start_pos + i + kk;
                const float* rcos = st->rope_cos + (size_t)p * half_hd;
                const float* rsin = st->rope_sin + (size_t)p * half_hd;
                float* qk = st->pq + (size_t)kk * q_dim;
                float* kk_p = st->pk + (size_t)kk * kv_dim;
                float* vk_p = st->pv + (size_t)kk * kv_dim;
                sil_layer_rope_apply(qk, c->n_heads, c->head_dim, rcos, rsin);
                sil_layer_rope_apply(kk_p, c->n_kv_heads, c->head_dim, rcos, rsin);
                if (c->arch_flags & SIL_FLAG_QKNORM) {
                    sil_layer_qknorm_apply(qk, c->n_heads, c->head_dim, c->rms_eps);
                    sil_layer_qknorm_apply(kk_p, c->n_kv_heads, c->head_dim, c->rms_eps);
                }
                if (c->arch_flags & SIL_FLAG_VRES) {
                    sil_layer_vres_apply(vk_p, st->pv0 + (size_t)kk * kv_dim, kv_dim, l);
                }
                avx2_kv_store(st, l, p, kk_p, vk_p);
                memcpy(st->q, qk, (size_t)q_dim * sizeof(float));
                st->task_layer = l;
                st->task_pos = p;
                dispatch_parallel(st, TASK_ATTN);
                if (c->use_subln) avx2_rmsnorm(st->xb2, st->xb2, L->rms_sub_att, q_dim, c->rms_eps);
                memcpy(st->pxb2 + (size_t)kk * q_dim, st->xb2, (size_t)q_dim * sizeof(float));
            }

            if (L->wo.quant_type == SIL_QUANT_T158) {
                size_t lstr = (size_t)(L->wo.padded_cols / 5) * 256u;
                for (int kk = 0; kk < K; kk++) {
                    build_t158_lut_f32(st->pxb2 + (size_t)kk * q_dim, q_dim, st->t158_lut_k + (size_t)kk * lstr);
                }
            }
            st->task_k = K;
            st->task_w = &L->wo; st->task_x = st->pxb2; st->task_stride_x = q_dim;
            st->task_y = st->pxb; st->task_stride_y = d;
            dispatch_parallel(st, TASK_GEMM_K);
            for (int kk = 0; kk < K; kk++) {
                if (use_ar) {
                    if (!ar_has_p) memcpy(st->par_p + (size_t)kk * d, st->pxb + (size_t)kk * d, (size_t)d * sizeof(float));
                    else avx2_residual_add(st->par_p + (size_t)kk * d, st->pxb + (size_t)kk * d, d);
                } else {
                    avx2_residual_add(st->px + (size_t)kk * d, st->pxb + (size_t)kk * d, d);
                }
            }
            if (use_ar) ar_has_p = 1;
            for (int kk = 0; kk < K; kk++) {
                if (use_ar) {
                    float* srcs[SIL_ATTNRES_MAX_SRC];
                    int32_t ns = 0;
                    for (int32_t s = 0; s < ar_n_comp; s++) srcs[ns++] = st->par_pool + ((size_t)s * (size_t)K + (size_t)kk) * d;
                    srcs[ns++] = st->par_p + (size_t)kk * d;
                    sil_layer_attnres_forward(st->px + (size_t)kk * d, srcs, ns, L->attnres_ffn, d, c->rms_eps);
                }
                avx2_rmsnorm(st->pxb + (size_t)kk * d, st->px + (size_t)kk * d, L->rms_ffn, d, c->rms_eps);
            }
            if (L->w1.quant_type == SIL_QUANT_T158) {
                size_t lstr = (size_t)(L->w1.padded_cols / 5) * 256u;
                for (int kk = 0; kk < K; kk++) {
                    build_t158_lut_f32(st->pxb + (size_t)kk * d, d, st->t158_lut_k + (size_t)kk * lstr);
                }
            }
            st->task_x = st->pxb; st->task_stride_x = d;
            st->task_w = &L->w1; st->task_y = st->phb; st->task_stride_y = c->d_ff;
            dispatch_parallel(st, TASK_GEMM_K);
            st->task_w = &L->w3; st->task_y = st->phb2; st->task_stride_y = c->d_ff;
            dispatch_parallel(st, TASK_GEMM_K);
            for (int kk = 0; kk < K; kk++) {
                float* g = st->phb + (size_t)kk * c->d_ff;
                float* u = st->phb2 + (size_t)kk * c->d_ff;
                if (c->arch_flags & SIL_FLAG_SILU) {
                    sil_layer_silu_mul_inplace(g, u, c->d_ff);
                } else {
                    for (int32_t j = 0; j < c->d_ff; j++) {
                        float v = g[j];
                        g[j] = (v > 0.0f) ? (v * v * u[j]) : 0.0f;
                    }
                }
                if (c->use_subln) avx2_rmsnorm(g, g, L->rms_sub_ffn, c->d_ff, c->rms_eps);
            }
            if (L->w2.quant_type == SIL_QUANT_T158) {
                size_t lstr = (size_t)(L->w2.padded_cols / 5) * 256u;
                for (int kk = 0; kk < K; kk++) {
                    build_t158_lut_f32(st->phb + (size_t)kk * c->d_ff, c->d_ff, st->t158_lut_k + (size_t)kk * lstr);
                }
            }
            st->task_x = st->phb; st->task_stride_x = c->d_ff;
            st->task_w = &L->w2; st->task_y = st->pxb; st->task_stride_y = d;
            dispatch_parallel(st, TASK_GEMM_K);
            for (int kk = 0; kk < K; kk++) {
                if (use_ar) {
                    avx2_residual_add(st->par_p + (size_t)kk * d, st->pxb + (size_t)kk * d, d);
                } else {
                    avx2_residual_add(st->px + (size_t)kk * d, st->pxb + (size_t)kk * d, d);
                }
            }
            if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == c->n_layers - 1))) {
                memcpy(st->par_pool + (size_t)ar_n_comp * (size_t)K * (size_t)d, st->par_p, (size_t)K * (size_t)d * sizeof(float));
                ar_n_comp++;
                ar_has_p = 0;
            }
        }
        i += K;
    }
    for (; i < n_tokens; i++) {
        avx2_forward_token_internal(st, tokens[i], start_pos + i, NULL, 1);
    }
    return 0;
}

#endif /* SIL_HAVE_X86_AVX2 */
