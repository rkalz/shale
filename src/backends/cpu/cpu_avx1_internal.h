#ifndef SIL_CPU_AVX1_INTERNAL_H
#define SIL_CPU_AVX1_INTERNAL_H

#include "backends/cpu/cpu_avx1.h"
#include "backends/cpu/cpu_jaguar.h"
#include "core/platform.h"
#if defined(SIL_XBOX_UWP)
#include "ui/xbox_uwp/xbox_runner.h"
#endif
#include "backends/cpu/cpu_scalar.h"
#include "layers/norm.h"
#include "layers/rope.h"
#include "layers/kv_cache.h"
#include "layers/attention.h"
#include "layers/activation.h"
#include "layers/attnres.h"
#include "layers/moe.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#if SIL_HAVE_X86_AVX1
#include <immintrin.h>

#define MAX_CPU_WORKERS 8

typedef void (*CpuTaskFn)(void* ctx, int tid, int nthreads);

typedef struct {
    SilThread    thread;
    int          tid;
    SilCpuState* owner;
} CpuWorker;

typedef struct {
    uint8_t* qs;       /* [n_rb * n_quads * 16], 64-byte aligned */
    int32_t  rows;
    int32_t  n_rb;     /* (rows + 15) / 16 */
    int32_t  n_blocks; /* pcols / 80 */
    int32_t  n_quads;  /* pcols / 4 (always n_blocks * 20) */
} SilT158Int8Mat;

struct SilCpuState {
    const SilModel* m;
    int num_threads;
    int fast_int8;

    /* Spin-barrier worker pool (64-byte padded around done_count for multi-cluster L2) */
    CpuWorker    workers[MAX_CPU_WORKERS];
    SilAtomic32  job_seq;
    SilAtomic32  shutdown;
    CpuTaskFn    cur_fn;
    void*        cur_ctx;
    uint8_t      _pad_barrier_pre[64];
    SilAtomic32  done_count;
    uint8_t      _pad_barrier_post[64];

    /* Precomputed RoPE cos/sin tables [max_seq_len * (head_dim/2)] */
    float* rope_cos;
    float* rope_sin;

    /* Activation scratch buffers (64-byte aligned) */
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
    float* t158_lut; /* [max_groups * 243] */

    /* KV cache: [n_layers * max_seq_len * kv_dim] */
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
    float*    ar_pool;
    float*    ar_p;
    float*    moe_tmp;

    /* PowerInfer/TurboSparse dual-side sparse W2^T column-major cache (T158) */
    int8_t** w2_col_t158;
    int32_t  w2_col_stride;
    int32_t* nz_idx;
    float*   nz_val;

    /* SSSE3 pshufb 16-way INT8 LUT cache (--fast-int8, T158 only) */
    uint8_t*       t158_lut_u8;
    float*         t158_act_scales;
    SilT158Int8Mat* p_layers;
    SilT158Int8Mat  p_lm_head;

    /* PowerInfer/TurboSparse exact ReLU^2 activation sparsity telemetry */
    uint64_t ffn_zero_count;
    uint64_t ffn_total_count;
};

typedef struct {
    const float* x;
    int32_t cols;
    int32_t ng;
    float* lut;
} CpuLutCtx;

typedef struct {
    const SilMatrix* w;
    const float*     x;
    const float*     lut;
    const float*     gate;
    float*           y;
} CpuGemvCtx;

typedef struct {
    const int8_t*   w2t;
    const uint16_t* scales;
    const int32_t*  nz_idx;
    const float*    nz_val;
    float*          x_out;
    int32_t         d_model;
    int32_t         stride;
    int32_t         na;
} CpuW2SparseCtx;

typedef struct {
    const SilT158Int8Mat* pm;
    const uint16_t*       scales;
    const uint8_t*        lut_u8;
    const float*          act_scales;
    const float*          gate;
    float*                y;
} CpuInt8GemvCtx;

typedef struct {
    const SilT158Int8Mat* pm;
    const uint16_t*       scales;
    const uint8_t*        lut_u8[4];
    const float*          act_scales[4];
    const float*          gate[4];
    float*                y[4];
} CpuInt8Batch4Ctx;

static inline float hsum_avx(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline uint8_t quant_u8_bias63(float v) {
    int iv = (int)(v + 63.5f);
    if (iv < 0) iv = 0;
    else if (iv > 126) iv = 126;
    return (uint8_t)iv;
}

static inline void residual_add_avx1(float* x, const float* delta, int32_t n) {
    int32_t i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vd = _mm256_loadu_ps(delta + i);
        _mm256_storeu_ps(x + i, _mm256_add_ps(vx, vd));
    }
    _mm256_zeroupper();
    for (; i < n; i++) x[i] += delta[i];
}

static inline void rope_apply_avx1(float* vec, int32_t n_heads, int32_t head_dim,
                                   const float* rcos, const float* rsin) {
    int32_t half_hd = head_dim / 2;
    for (int32_t h = 0; h < n_heads; h++) {
        float* vh = vec + (size_t)h * head_dim;
        int32_t i = 0;
        for (; i + 7 < half_hd; i += 8) {
            __m256 v0 = _mm256_loadu_ps(vh + i);
            __m256 v1 = _mm256_loadu_ps(vh + i + half_hd);
            __m256 vc = _mm256_loadu_ps(rcos + i);
            __m256 vs = _mm256_loadu_ps(rsin + i);
            __m256 r0 = _mm256_sub_ps(_mm256_mul_ps(v0, vc), _mm256_mul_ps(v1, vs));
            __m256 r1 = _mm256_add_ps(_mm256_mul_ps(v0, vs), _mm256_mul_ps(v1, vc));
            _mm256_storeu_ps(vh + i, r0);
            _mm256_storeu_ps(vh + i + half_hd, r1);
        }
        for (; i < half_hd; i++) {
            float v0 = vh[i];
            float v1 = vh[i + half_hd];
            vh[i]           = v0 * rcos[i] - v1 * rsin[i];
            vh[i + half_hd] = v0 * rsin[i] + v1 * rcos[i];
        }
    }
    _mm256_zeroupper();
}

/* Shared RoPE + QKNorm/VRes + KV cache store + Causal GQA Attention helper */
void cpu_avx1_parallel_for(SilCpuState* st, CpuTaskFn fn, void* ctx);
void cpu_avx1_rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps);
void cpu_avx1_build_t158_lut_parallel(SilCpuState* st, const float* x, int32_t cols);
void cpu_avx1_gemv_fp32_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemv_q4_0_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemv_t158_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemv_fp16_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemv_fp32_sparse_glu_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemv_q4_0_sparse_glu_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemv_t158_sparse_glu_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemv_w2_sparse_col_t158_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_build_t158_int8_lut(const float* x, int32_t cols, uint8_t* lut_u8, float* act_scales);
void cpu_avx1_gemv_t158_int8_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemv_t158_int8_sparse_glu_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemm_t158_int8_batch4_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_gemm_t158_int8_sparse_glu_batch4_worker(void* vctx, int tid, int nthreads);
void cpu_avx1_attn_kv(SilCpuState* st, int32_t l, int32_t pos,
                      float* q, float* k, float* v, float* xb2,
                      const float* rcos, const float* rsin, float inv_sqrt_hd);
void cpu_avx1_ffn_moe(SilCpuState* st, const SilLayer* L, float* res_dst);
void cpu_avx1_ffn_sparse_relu2(SilCpuState* st, int32_t l, const SilLayer* L, float* res_dst);
void cpu_avx1_ffn_compat_silu(SilCpuState* st, int32_t l, const SilLayer* L, float* res_dst);

#endif /* SIL_HAVE_X86_AVX1 */
#endif
