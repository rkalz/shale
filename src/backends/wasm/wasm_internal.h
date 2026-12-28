/* Internal declarations shared across src/backends/wasm/ modules. */
#ifndef SHALE_WASM_INTERNAL_H
#define SHALE_WASM_INTERNAL_H

#include <stdint.h>
#include <stddef.h>
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#define EXPORT __attribute__((visibility("default"), used))
#define IMPORT(name) __attribute__((import_module("env"), import_name(name)))

IMPORT("expf")   extern float  js_expf(float);
IMPORT("tanhf")  extern float  js_tanhf(float);
IMPORT("powf")   extern float  js_powf(float, float);
IMPORT("sinf")   extern float  js_sinf(float);
IMPORT("cosf")   extern float  js_cosf(float);
IMPORT("now_ms") extern double js_now_ms(void);

#define SQRTF(x) __builtin_sqrtf(x)
#define FABSF(x) __builtin_fabsf(x)

#define SIL_MAGIC    0x314C4953u
#define QUANT_FP32   0
#define QUANT_Q4_0   1
#define QUANT_T158   2
#define FLAG_QKNORM  (1u << 0)
#define FLAG_VRES    (1u << 1)
#define FLAG_SOFTCAP (1u << 2)
#define FLAG_SILU    (1u << 3)
#define PREFILL_B    4

#define MAX_POOL_THREADS 16
#define POOL_UNIT_ROWS   32

typedef struct {
    uint32_t magic, version;
    int32_t vocab_size, d_model, n_layers, n_heads, n_kv_heads, head_dim, d_ff, max_seq_len;
    float rope_theta, rms_eps;
    int32_t quant_type, tied_embeddings, use_subln;
    uint32_t arch_flags;
} Cfg;

typedef struct {
    uint8_t* qs;       /* [n_rb * n_quads * 16], 16-byte aligned; 0 if not packed */
    int32_t  rows;
    int32_t  n_rb;     /* (rows + 15) / 16 */
    int32_t  n_blocks; /* pcols / 20 */
    int32_t  n_quads;  /* pcols / 4 */
} PackedT158;

typedef struct {
    int32_t rows, cols, pcols, qt;
    const float*    f32;
    const uint8_t*  qs;
    const uint16_t* sc;
    PackedT158      pk;
} Mat;

typedef struct {
    const float *rms_att, *rms_ffn, *rms_sub_att, *rms_sub_ffn;
    Mat wq, wk, wv, wo, w1, w3, w2;
    int8_t* w2_col; /* optional [d_ff * g_w2_stride] column-major unpacked W2^T */
} Layer;

/* ---------------- inline helpers ---------------- */
static inline float wasm_fp16_to_fp32(uint16_t h) {
    uint32_t exp = h & 0x7C00u;
    if (__builtin_expect(exp != 0u && exp != 0x7C00u, 1)) {
        union { uint32_t u; float f; } c;
        c.u = ((uint32_t)(h & 0x8000u) << 16) | (((uint32_t)(h & 0x7FFFu) + 0x1C000u) << 13);
        return c.f;
    }
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (man == 0u) bits = sign;
        else {
            int e = -1;
            do { e++; man <<= 1; } while (!(man & 0x400u));
            man &= 0x3FFu;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (man << 13);
        }
    } else {
        bits = sign | 0x7F800000u | (man << 13);
    }
    union { uint32_t u; float f; } c;
    c.u = bits;
    return c.f;
}

static inline size_t wasm_align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

static inline void wasm_zero(void* p, size_t n) {
    if (n) __builtin_memset(p, 0, n);
}

static inline void wasm_copyf(float* d, const float* s, size_t n) {
    if (n) __builtin_memcpy(d, s, n * sizeof(float));
}

#ifdef __wasm_simd128__
static inline float wasm_hsum_f32x4(v128_t v) {
    v128_t shuf = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    v128_t s = wasm_f32x4_add(v, shuf);
    s = wasm_f32x4_add(s, wasm_i32x4_shuffle(s, s, 1, 0, 3, 2));
    return wasm_f32x4_extract_lane(s, 0);
}

#define T158_SWIZZLE_QUAD_I32(wp_ptr, l0_lo, l0_hi, l1_lo, l1_hi, mask0f, i0, i1, i2, i3) do { \
    v128_t _w = wasm_v128_load(wp_ptr); \
    v128_t _idx0 = wasm_v128_and(_w, mask0f); \
    v128_t _idx1 = wasm_v128_and(wasm_u16x8_shr(_w, 4), mask0f); \
    v128_t _lo0 = wasm_i8x16_swizzle(l0_lo, _idx0); \
    v128_t _hi0 = wasm_i8x16_swizzle(l0_hi, _idx0); \
    v128_t _lo1 = wasm_i8x16_swizzle(l1_lo, _idx1); \
    v128_t _hi1 = wasm_i8x16_swizzle(l1_hi, _idx1); \
    v128_t _p0l = wasm_i8x16_shuffle(_lo0, _hi0, 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23); \
    v128_t _p1l = wasm_i8x16_shuffle(_lo1, _hi1, 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23); \
    v128_t _p0h = wasm_i8x16_shuffle(_lo0, _hi0, 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31); \
    v128_t _p1h = wasm_i8x16_shuffle(_lo1, _hi1, 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31); \
    i0 = wasm_i32x4_add(i0, wasm_i32x4_add(wasm_i32x4_extend_low_i16x8(_p0l),  wasm_i32x4_extend_low_i16x8(_p1l))); \
    i1 = wasm_i32x4_add(i1, wasm_i32x4_add(wasm_i32x4_extend_high_i16x8(_p0l), wasm_i32x4_extend_high_i16x8(_p1l))); \
    i2 = wasm_i32x4_add(i2, wasm_i32x4_add(wasm_i32x4_extend_low_i16x8(_p0h),  wasm_i32x4_extend_low_i16x8(_p1h))); \
    i3 = wasm_i32x4_add(i3, wasm_i32x4_add(wasm_i32x4_extend_high_i16x8(_p0h), wasm_i32x4_extend_high_i16x8(_p1h))); \
} while (0)

#define T158_I32_TO_F32_ACC(i0, i1, i2, i3, vsc, f0, f1, f2, f3) do { \
    f0 = wasm_f32x4_add(f0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(i0), vsc)); \
    f1 = wasm_f32x4_add(f1, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(i1), vsc)); \
    f2 = wasm_f32x4_add(f2, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(i2), vsc)); \
    f3 = wasm_f32x4_add(f3, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(i3), vsc)); \
} while (0)
#endif /* __wasm_simd128__ */

/* ---------------- shared engine state (defined in wasm_mem.c) ---------------- */
extern Cfg g_cfg;
extern const uint8_t* g_blob;
extern size_t g_blob_len;
extern const float* g_tok_emb;
extern const float* g_rms_final;
extern Mat g_head;
extern Layer* g_layers;

extern int g_first_layer;
extern int g_last_layer;
extern int g_has_emb;
extern int g_has_head;
extern float *g_x, *g_xb, *g_xb2, *g_hb, *g_hb2, *g_q, *g_k, *g_v, *g_v0, *g_att, *g_logits, *g_lut;
extern float *g_kc, *g_vc, *g_rcos, *g_rsin;
extern uint64_t g_ffn_zero, g_ffn_total;

extern uint8_t* g_t158_i16_lut;
extern float*   g_t158_act_sc;
extern int16_t* g_q4_qxe;
extern int16_t* g_q4_qxo;
extern float*   g_q4_xsc;
extern int32_t* g_nz_idx;
extern float*   g_nz_val;
#ifdef __wasm_simd128__
extern int32_t  g_w2_stride;
#endif
extern int32_t  g_max_t158_blks;
extern int32_t  g_max_q4_blks;

extern float *g_bx, *g_bxb, *g_bxb2, *g_bhb, *g_bhb2, *g_bq, *g_bk, *g_bv;

/* ---------------- wasm_mem.c ---------------- */
void* wasm_bump(size_t n);

/* ---------------- wasm_quant.c ---------------- */
void wasm_rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps);
void wasm_vec_add_inplace(float* dst, const float* src, int32_t n);
void wasm_build_lut(const float* x, int32_t cols, float* lut);
#ifdef __wasm_simd128__
void wasm_build_t158_i16_lut(const float* x, int32_t cols, uint8_t* lut_out, float* act_scales);
void wasm_quantize_q4_act(const float* x, int32_t cols, int32_t pcols,
                          int16_t* qxe_out, int16_t* qxo_out, float* xsc_out);
#endif

/* ---------------- wasm_t158.c ---------------- */
#ifdef __wasm_simd128__
void wasm_eval_t158_packed_range(const Mat* w, const uint8_t* lut_i16, const float* act_scales,
                                 float* y, int32_t rb_start, int32_t rb_end);
void wasm_eval_t158_packed_mat(const Mat* w, const uint8_t* lut_i16, const float* act_scales, float* y);
void wasm_eval_t158_sparse_w3_batch(const Mat* w3, const float* lut, float* hb,
                                    const int32_t* act, int32_t na);
uint64_t wasm_eval_t158_sparse_w3_lut(const Mat* w3, const float* xb, float* lut, float* hb);
void wasm_gemv_w2_sparse_col_range(const int8_t* w2t, const uint16_t* scales,
                                   const int32_t* nz_idx, const float* nz_val, int32_t na,
                                   int32_t r_start, int32_t r_end, int32_t stride, float* y_out);
void wasm_gemv_w2_sparse_col_simd(const int8_t* w2t, const uint16_t* scales,
                                  const int32_t* nz_idx, const float* nz_val, int32_t na,
                                  int32_t d_model, int32_t stride, float* y_out);
#endif

/* ---------------- wasm_gemv.c ---------------- */
#ifdef __wasm_simd128__
void wasm_gemv_q4_prequant_range(const Mat* w, const int16_t* qxe, const int16_t* qxo,
                                 const float* xsc, float* y, int32_t r_start, int32_t r_end);
void wasm_gemv_q4_prequant(const Mat* w, const int16_t* qxe, const int16_t* qxo,
                           const float* xsc, float* y);
float wasm_gemv_q4_single_row(const Mat* w, const int16_t* qxe, const int16_t* qxo,
                              const float* xsc, int32_t r);
void wasm_gemv_fp32_simd_range(const Mat* w, const float* x, float* y, int32_t r_start, int32_t r_end);
void wasm_gemv_fp32_simd(const Mat* w, const float* x, float* y);
void wasm_gemm_batch_range_prepped(const Mat* w, const float* x_batch, int32_t x_stride,
                                   float* y_batch, int32_t y_stride, int32_t cnt,
                                   int32_t r0, int32_t r1);
void wasm_gemm_batch(const Mat* w, const float* x_batch, int32_t x_stride,
                     float* y_batch, int32_t y_stride, int32_t cnt);
#endif
void wasm_gemv_t158_lut_range(const Mat* w, const float* lut, float* y, int32_t r_start, int32_t r_end);
void wasm_gemv_t158_lut_blocked(const Mat* w, const float* lut, float* y);
float wasm_gemv_row_fallback(const Mat* w, const float* x, const float* lut, int32_t r);
void wasm_prep_mat_act(const Mat* w, const float* x, int need_lut_fallback);
void wasm_eval_mat_range_prepped(const Mat* w, const float* x, float* y, int32_t r0, int32_t r1);
void wasm_gemv(const Mat* w, const float* x, float* y);
void wasm_gemv_qkv(const Layer* L, const float* xb, float* q, float* k, float* v);

/* ---------------- wasm_pool.c ---------------- */
#ifdef __wasm_atomics__
enum {
    POOL_JOB_NONE           = 0,
    POOL_JOB_GEMV           = 1,
    POOL_JOB_QKV            = 2,
    POOL_JOB_FFN_SWIGLU     = 3,
    POOL_JOB_W3_SPARSE_T158 = 4,
    POOL_JOB_W2_SPARSE_COL  = 5,
    POOL_JOB_GEMM_BATCH     = 6,
    POOL_JOB_ATTN           = 7
};

typedef struct __attribute__((aligned(64))) {
    int32_t active;
    int32_t shutdown;
    int32_t seq;
    int32_t sleeping_workers;
    int32_t master_waiting;
    int32_t can_master_wait;
    int32_t oversubscribed;
    int32_t n_threads;
    int32_t _pad0[8];

    /* Hot work-stealing counter on its own 64B cache line */
    int32_t next_unit;
    int32_t total_units;
    int32_t done_workers;
    int32_t job_kind;
    int32_t _pad1[12];

    /* Job descriptor (written by coordinator before bumping `seq`) */
    const Mat*   w0;
    const Mat*   w1;
    const Mat*   w2;
    const Layer* layer;
    const float* x0;
    float*       y0;
    float*       y1;
    float*       y2;
    int32_t      uq, uk, uv;
    int32_t      na;
    int32_t      x_stride, y_stride, cnt;
    int32_t      pos;
    size_t       layer_off;

    /* Per-worker claimed-unit counters (64B strided to prevent false sharing) */
    uint32_t     worker_units[MAX_POOL_THREADS * 16];
} PoolState;

extern PoolState g_pool;
void wasm_pool_dispatch(int32_t job_kind, int32_t total_units);
#endif
void wasm_pool_enter(void);
void wasm_pool_leave(void);

/* ---------------- wasm_attn.c ---------------- */
void wasm_rope(float* vec, int32_t nh, int32_t hd, const float* rc, const float* rs);
void wasm_qknorm(float* vec, int32_t nh, int32_t hd, float eps);
void wasm_attention_head(int32_t h, int32_t pos, size_t layer_off, const float* q_in, float* out_xb2);
void wasm_attention_eval(int32_t pos, size_t layer_off, const float* q_in, float* out_xb2);
uint64_t wasm_ffn_up_glu(const Layer* L, const float* xb, float* hb, float* hb2, int record_sparsity);
void wasm_ffn_down_w2(const Layer* L, const float* hb, float* xb_out);
void wasm_ffn(const Layer* L);
int32_t wasm_argmax_f32(const float* v, int32_t n);

#endif /* SHALE_WASM_INTERNAL_H */
