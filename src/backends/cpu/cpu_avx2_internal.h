#ifndef SIL_CPU_AVX2_INTERNAL_H
#define SIL_CPU_AVX2_INTERNAL_H

#include "backends/cpu/cpu_avx2.h"
#include "core/platform.h"
#include "layers/norm.h"
#include "layers/rope.h"
#include "layers/kv_cache.h"
#include "layers/activation.h"
#include "layers/attnres.h"
#include "layers/moe.h"
#include "runtime/sieve_kv_runtime.h"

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
    const SilMoeObserver*  moe_obs;
    const SilAttnObserver* attn_obs;
    SilSieveKvRt*          sieve_kv;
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

void avx2_pack_t158_32(const SilMatrix* w, T158Packed32* dst);
void avx2_free_t158_32(T158Packed32* p);
void avx2_pack_t158_sparse_col(const SilMatrix* w, T158SparseCol* dst);
void avx2_free_t158_sparse_col(T158SparseCol* p);
void avx2_build_t158_lut_f32(const float* x, int32_t cols, float* lut_out);
void avx2_build_t158_lut_u8(const float* x, int32_t cols, int32_t pcols, uint8_t* lut_u8, float* pair_scales);
void avx2_quantize_x_i8_blocks(const float* x, int32_t cols, int32_t pcols, int8_t* xq, float* scales, int32_t* sums);
void avx2_gemv_fp32_rows(const SilMatrix* w, const float* x, float* y, int32_t r0, int32_t r1);
float gemv_fp32_row(const float* row, const float* x, int32_t cols);
float gemv_q4_0_row_f32(const SilMatrix* w, const float* x, int32_t r);
float gemv_q4_0_row_vnni(const SilMatrix* w, const int8_t* xq, const float* xsc, const int32_t* xsum, int32_t r);
void avx2_gemv_fp16_rows(const SilMatrix* w, const float* x, float* y, int32_t r0, int32_t r1);
void avx2_gemv_q4_0_rows_vnni(const SilMatrix* w, const int8_t* xq, const float* x_sc, const int32_t* x_sums, float* y, int32_t r0, int32_t r1);
void avx2_gemv_t158_rows_f32(const SilMatrix* w, const float* lut, float* y, int32_t r0, int32_t r1);
void avx2_gemv_t158_rows_vpshufb(const T158Packed32* pw, const uint8_t* lut_u8, const float* pair_scales, float* y, int32_t r0, int32_t r1);
void avx2_gemv_t158_sparse_col(const T158SparseCol* sp, const float* hb, const int32_t* active_idx, int32_t n_active, float* y);
void avx2_dispatch_gemv_range(const SilAvx2State* st, const SilMatrix* w, const T158Packed32* pw, const float* x, float* y, int32_t r0, int32_t r1);
void avx2_rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps);
void avx2_residual_add(float* x, const float* delta, int32_t n);
void avx2_attn_head(SilAvx2State* st, int32_t l, int32_t pos, int32_t h);
SilThreadRet SIL_THREAD_CALL avx2_worker_entry(void* arg);
void avx2_dispatch_parallel(SilAvx2State* st, Avx2TaskKind kind);
void avx2_prepare_input_scratch(SilAvx2State* st, const SilMatrix* w, const float* x);
void avx2_run_gemv(SilAvx2State* st, const SilMatrix* w, const T158Packed32* pw, const float* x, float* y);
void avx2_kv_store(SilAvx2State* st, int32_t l, int32_t pos, const float* k, const float* v);

#endif /* SIL_HAVE_X86_AVX2 */
#endif
