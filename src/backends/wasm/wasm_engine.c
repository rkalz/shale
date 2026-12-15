/* Shale WebAssembly inference engine (freestanding wasm32, no libc, no Emscripten).
 *
 * Mirrors src/backends/cpu/cpu_scalar.c op-for-op (with WASM SIMD128 microkernels when
 * compiled with -msimd128):
 *   - T158: 16-row interleaved Dual-Swizzle (`i8x16.swizzle`) signed INT16 T-MAC LUT,
 *     ReLU^2 dead-block/row zero-skipping on W3, and exact FP32 Dual-Side Sparse W2^T
 *     column accumulation (at >= 60% FFN sparsity), falling back cleanly to 4-row
 *     L1d-blocked exact FP32 T-MAC when unpacked buffers are omitted.
 *   - Q4_0: zero-copy 4-row-blocked `i32x4.dot_i16x8_s` microkernel over per-32-column
 *     15-bit deinterleaved activation blocks (`0` extra weight memory) + B=4 batched
 *     multi-token prefill GEMM.
 *   - FP32: 4-row-blocked `f32x4` GEMV + B=4 batched prefill GEMM, plus SIMD128
 *     RMSNorm, RoPE, QKNorm, GQA Attention (Q*K dot & V FMA), and Argmax.
 *
 * Build: scripts/web/build_wasm.sh   (clang --target=wasm32 -msimd128 + wasm-ld)
 */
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

#define SIL_MAGIC   0x314C4953u
#define QUANT_FP32  0
#define QUANT_Q4_0  1
#define QUANT_T158  2
#define FLAG_QKNORM  (1u << 0)
#define FLAG_VRES    (1u << 1)
#define FLAG_SOFTCAP (1u << 2)
#define FLAG_SILU    (1u << 3)
#define PREFILL_B    4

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
    int32_t  n_blocks; /* pcols / 80 */
    int32_t  n_quads;  /* pcols / 4 (n_blocks * 20) */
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
    int8_t* w2_col; /* optional [d_ff * g_w2_stride] column-major unpacked W2^T for ReLU^2 sparse bypass */
} Layer;

/* ---------------- bump allocator over wasm linear memory ---------------- */
extern unsigned char __heap_base;
static uintptr_t g_heap_top = 0;
static uintptr_t g_heap_mark = 0;

static void* bump(size_t n) {
    if (!g_heap_top) g_heap_top = ((uintptr_t)&__heap_base + 15u) & ~(uintptr_t)15u;
    uintptr_t p = g_heap_top;
    uintptr_t end = p + ((n + 15u) & ~(size_t)15u);
    size_t have = (size_t)__builtin_wasm_memory_size(0) * 65536u;
    if (end > have) {
        size_t need_pages = (end - have + 65535u) / 65536u;
        if (__builtin_wasm_memory_grow(0, need_pages) == (size_t)-1) return 0;
    }
    g_heap_top = end;
    return (void*)p;
}

static void zero(void* p, size_t n) {
    if (n) __builtin_memset(p, 0, n);
}
static void copyf(float* d, const float* s, size_t n) {
    if (n) __builtin_memcpy(d, s, n * sizeof(float));
}

/* ---------------- engine state ---------------- */
static Cfg g_cfg;
static const uint8_t* g_blob;
static size_t g_blob_len;
static const float* g_tok_emb;
static const float* g_rms_final;
static Mat g_head;
static Layer* g_layers;

static int g_first_layer; /* first layer resident + with KV allocated */
static int g_last_layer;  /* one past last layer resident + with KV allocated */
static int g_has_emb;     /* 1 if token_emb is resident in g_blob */
static int g_has_head;    /* 1 if rms_final + lm_head are resident in g_blob */
static float *g_x, *g_xb, *g_xb2, *g_hb, *g_hb2, *g_q, *g_k, *g_v, *g_v0, *g_att, *g_logits, *g_lut;
static float *g_kc, *g_vc, *g_rcos, *g_rsin;
static uint64_t g_ffn_zero, g_ffn_total;

/* SIMD128 & batched-prefill scratch */
static uint8_t* g_t158_i16_lut;   /* [PREFILL_B][max_blocks * 1280] (lo/hi 16B swizzle pairs) */
static float*   g_t158_act_sc;    /* [PREFILL_B][max_blocks] */
static int16_t* g_q4_qxe;         /* [PREFILL_B][max_q4_blocks * 16] */
static int16_t* g_q4_qxo;         /* [PREFILL_B][max_q4_blocks * 16] */
static float*   g_q4_xsc;         /* [PREFILL_B][max_q4_blocks] */
static int32_t* g_nz_idx;         /* [d_ff] active FFN indices */
static float*   g_nz_val;         /* [d_ff] active FFN values */
#ifdef __wasm_simd128__
static int32_t  g_w2_stride;      /* (d_model + 15) & ~15 */
#endif
static int32_t  g_max_t158_blks;
static int32_t  g_max_q4_blks;

/* Multi-token prefill batch buffers [PREFILL_B * dim] */
static float *g_bx, *g_bxb, *g_bxb2, *g_bhb, *g_bhb2, *g_bq, *g_bk, *g_bv;

static inline float fp16_to_fp32(uint16_t h) {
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
    union { uint32_t u; float f; } c; c.u = bits;
    return c.f;
}

static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static int take_mat(Mat* m, size_t* cur, int32_t rows, int32_t cols, int32_t qt) {
    m->rows = rows; m->cols = cols; m->qt = qt;
    m->f32 = 0; m->qs = 0; m->sc = 0;
    zero(&m->pk, sizeof(m->pk));
    if (qt == QUANT_FP32) {
        m->pcols = cols;
        size_t n = (size_t)rows * cols * 4u;
        if (*cur + n > g_blob_len) return -1;
        m->f32 = (const float*)(g_blob + *cur);
        *cur += n;
    } else {
        size_t qb, sc;
        if (qt == QUANT_Q4_0) {
            m->pcols = (int32_t)align_up((size_t)cols, 32);
            qb = align_up((size_t)rows * (m->pcols / 2), 128);
            sc = align_up((size_t)rows * (m->pcols / 32), 64);
        } else if (qt == QUANT_T158) {
            m->pcols = ((cols + 79) / 80) * 80;
            qb = align_up((size_t)rows * (m->pcols / 5), 128);
            sc = align_up((size_t)rows, 64);
        } else return -1;
        if (*cur + qb + sc * 2u > g_blob_len) return -1;
        m->qs = g_blob + *cur; *cur += qb;
        m->sc = (const uint16_t*)(g_blob + *cur); *cur += sc * 2u;
    }
    return 0;
}

#ifdef __wasm_simd128__
static int pack_t158_mat(Mat* m, int8_t* trits_scratch) {
    if (m->qt != QUANT_T158 || !m->qs || m->rows <= 0) return 0;
    int32_t pcols = m->pcols;
    int32_t n_rb = (m->rows + 15) / 16;
    int32_t n_blocks = pcols / 20;
    int32_t n_quads = pcols / 4;
    size_t qbytes = (size_t)n_rb * (size_t)n_quads * 16u;
    uint8_t* dst = (uint8_t*)bump(qbytes);
    if (!dst) return -1;
    __builtin_memset(dst, 0x44, qbytes); /* 0x44 => pair (4,4) => trits (0,0,0,0) */

    int32_t ng = pcols / 5;
    for (int32_t r = 0; r < m->rows; r++) {
        const uint8_t* qrow = m->qs + (size_t)r * ng;
        for (int32_t g = 0; g < ng; g++) {
            uint32_t b = qrow[g];
            int32_t base = g * 5;
            uint32_t q0 = (b * 171u) >> 9; uint32_t t0 = b - q0 * 3u;
            uint32_t q1 = (q0 * 171u) >> 9; uint32_t t1 = q0 - q1 * 3u;
            uint32_t q2 = (q1 * 171u) >> 9; uint32_t t2 = q1 - q2 * 3u;
            uint32_t q3 = (q2 * 171u) >> 9; uint32_t t3 = q2 - q3 * 3u;
            uint32_t t4 = q3;
            trits_scratch[base + 0] = (base + 0 < m->cols) ? (int8_t)((int32_t)t0 - 1) : 0;
            trits_scratch[base + 1] = (base + 1 < m->cols) ? (int8_t)((int32_t)t1 - 1) : 0;
            trits_scratch[base + 2] = (base + 2 < m->cols) ? (int8_t)((int32_t)t2 - 1) : 0;
            trits_scratch[base + 3] = (base + 3 < m->cols) ? (int8_t)((int32_t)t3 - 1) : 0;
            trits_scratch[base + 4] = (base + 4 < m->cols) ? (int8_t)((int32_t)t4 - 1) : 0;
        }
        size_t rb_base = ((size_t)(r >> 4) * (size_t)n_quads) * 16u + (size_t)(r & 15);
        for (int32_t q = 0; q < n_quads; q++) {
            uint8_t lo = (uint8_t)((trits_scratch[4 * q + 0] + 1) + 3 * (trits_scratch[4 * q + 1] + 1));
            uint8_t hi = (uint8_t)((trits_scratch[4 * q + 2] + 1) + 3 * (trits_scratch[4 * q + 3] + 1));
            dst[rb_base + (size_t)q * 16u] = (uint8_t)(lo | (hi << 4));
        }
    }
    m->pk.qs = dst;
    m->pk.rows = m->rows;
    m->pk.n_rb = n_rb;
    m->pk.n_blocks = n_blocks;
    m->pk.n_quads = n_quads;
    return 0;
}

static int8_t* unpack_w2_col_t158(const Mat* w2, int32_t d_model, int32_t d_ff, int32_t stride) {
    if (w2->qt != QUANT_T158 || !w2->qs) return 0;
    size_t nbytes = (size_t)d_ff * (size_t)stride;
    int8_t* wt = (int8_t*)bump(nbytes);
    if (!wt) return 0;
    zero(wt, nbytes);
    int32_t ng = w2->pcols / 5;
    for (int32_t r = 0; r < d_model; r++) {
        const uint8_t* qrow = w2->qs + (size_t)r * ng;
        for (int32_t g = 0; g < ng; g++) {
            uint32_t b = qrow[g];
            int32_t base = g * 5;
            uint32_t q0 = (b * 171u) >> 9; uint32_t t0 = b - q0 * 3u;
            uint32_t q1 = (q0 * 171u) >> 9; uint32_t t1 = q0 - q1 * 3u;
            uint32_t q2 = (q1 * 171u) >> 9; uint32_t t2 = q1 - q2 * 3u;
            uint32_t q3 = (q2 * 171u) >> 9; uint32_t t3 = q2 - q3 * 3u;
            uint32_t t4 = q3;
            if (base + 0 < d_ff) wt[(size_t)(base + 0) * stride + r] = (int8_t)((int32_t)t0 - 1);
            if (base + 1 < d_ff) wt[(size_t)(base + 1) * stride + r] = (int8_t)((int32_t)t1 - 1);
            if (base + 2 < d_ff) wt[(size_t)(base + 2) * stride + r] = (int8_t)((int32_t)t2 - 1);
            if (base + 3 < d_ff) wt[(size_t)(base + 3) * stride + r] = (int8_t)((int32_t)t3 - 1);
            if (base + 4 < d_ff) wt[(size_t)(base + 4) * stride + r] = (int8_t)((int32_t)t4 - 1);
        }
    }
    return wt;
}
#endif

/* ---------------- exports: memory + load ---------------- */
EXPORT void* shale_alloc(uint32_t bytes) { return bump(bytes); }
EXPORT void shale_heap_mark(void) { g_heap_mark = g_heap_top; }
EXPORT void shale_heap_release(void) { if (g_heap_mark) g_heap_top = g_heap_mark; }

/* Load a sliced .sil image containing:
 *   [Cfg (64B)] + [tok_emb if has_emb] + [rms_final + head if has_head] + [layers[first_layer .. last_layer)] */
EXPORT int32_t shale_load_slice(const uint8_t* blob, uint32_t len,
                                int32_t first_layer, int32_t last_layer,
                                int32_t has_emb, int32_t has_head) {
    g_blob = blob; g_blob_len = len;
    if (len < sizeof(Cfg)) return -1;
    const Cfg* c = (const Cfg*)blob;
    g_cfg = *c;
    if (g_cfg.magic != SIL_MAGIC || g_cfg.version != 1u) return -2;
    if (g_cfg.n_kv_heads <= 0 || g_cfg.n_heads % g_cfg.n_kv_heads) return -3;
    if (first_layer < 0 || last_layer < first_layer || last_layer > g_cfg.n_layers) return -3;

    g_first_layer = first_layer;
    g_last_layer = last_layer;
    g_has_emb = has_emb ? 1 : 0;
    g_has_head = has_head ? 1 : 0;

    size_t cur = sizeof(Cfg);
    if (g_has_emb) {
        size_t emb_n = (size_t)g_cfg.vocab_size * g_cfg.d_model * 4u;
        if (cur + emb_n > len) return -4;
        g_tok_emb = (const float*)(blob + cur);
        cur += emb_n;
    } else {
        g_tok_emb = 0;
    }

    if (g_has_head) {
        size_t rms_n = (size_t)g_cfg.d_model * 4u;
        if (cur + rms_n > len) return -4;
        g_rms_final = (const float*)(blob + cur);
        cur += rms_n;
        if (take_mat(&g_head, &cur, g_cfg.vocab_size, g_cfg.d_model, g_cfg.quant_type)) return -5;
    } else {
        g_rms_final = 0;
        zero(&g_head, sizeof(g_head));
    }

    g_layers = (Layer*)bump(sizeof(Layer) * (size_t)g_cfg.n_layers);
    if (!g_layers) return -6;
    zero(g_layers, sizeof(Layer) * (size_t)g_cfg.n_layers);

    int32_t qdim = g_cfg.n_heads * g_cfg.head_dim, kvdim = g_cfg.n_kv_heads * g_cfg.head_dim;
    int32_t d = g_cfg.d_model, ff = g_cfg.d_ff, qt = g_cfg.quant_type;
    for (int32_t l = first_layer; l < last_layer; l++) {
        Layer* L = &g_layers[l];
        size_t dn = (size_t)d * 4u;
        if (cur + 2 * dn > len) return -7;
        L->rms_att = (const float*)(blob + cur); cur += dn;
        L->rms_ffn = (const float*)(blob + cur); cur += dn;
        L->rms_sub_att = L->rms_sub_ffn = 0;
        if (g_cfg.use_subln) {
            size_t a = (size_t)qdim * 4u, b = (size_t)ff * 4u;
            if (cur + a + b > len) return -7;
            L->rms_sub_att = (const float*)(blob + cur); cur += a;
            L->rms_sub_ffn = (const float*)(blob + cur); cur += b;
        }
        if (take_mat(&L->wq, &cur, qdim, d, qt) || take_mat(&L->wk, &cur, kvdim, d, qt) ||
            take_mat(&L->wv, &cur, kvdim, d, qt) || take_mat(&L->wo, &cur, d, qdim, qt) ||
            take_mat(&L->w1, &cur, ff, d, qt)    || take_mat(&L->w3, &cur, ff, d, qt) ||
            take_mat(&L->w2, &cur, d, ff, qt)) return -8;
    }
    return 0;
}

EXPORT int32_t shale_load(const uint8_t* blob, uint32_t len) {
    if (len < sizeof(Cfg)) return -1;
    const Cfg* c = (const Cfg*)blob;
    return shale_load_slice(blob, len, 0, c->n_layers, 1, 1);
}

/* Allocate scratch + KV (+ SIMD packed T158 tiles when <= 64 MiB) for layers [first_layer, last_layer). */
EXPORT int32_t shale_create_range(int32_t first_layer, int32_t last_layer) {
    const Cfg* c = &g_cfg;
    if (first_layer < 0) first_layer = 0;
    if (first_layer > c->n_layers) first_layer = c->n_layers;
    if (last_layer < first_layer) last_layer = first_layer;
    if (last_layer > c->n_layers) last_layer = c->n_layers;
    g_first_layer = first_layer;
    g_last_layer = last_layer;
    int32_t qdim = c->n_heads * c->head_dim, kvdim = c->n_kv_heads * c->head_dim;
    int32_t half = c->head_dim / 2;
    g_x   = (float*)bump((size_t)c->d_model * 4u);
    g_xb  = (float*)bump((size_t)c->d_model * 4u);
    g_xb2 = (float*)bump((size_t)qdim * 4u);
    g_hb  = (float*)bump((size_t)c->d_ff * 4u);
    g_hb2 = (float*)bump((size_t)c->d_ff * 4u);
    g_q   = (float*)bump((size_t)qdim * 4u);
    g_k   = (float*)bump((size_t)kvdim * 4u);
    g_v   = (float*)bump((size_t)kvdim * 4u);
    g_v0  = (float*)bump((size_t)kvdim * 4u);
    g_att = (float*)bump((size_t)c->n_heads * c->max_seq_len * 4u);
    g_logits = (float*)bump(g_has_head ? (size_t)c->vocab_size * 4u : 16u);

    int32_t mx = c->d_model;
    if (qdim > mx) mx = qdim;
    if (c->d_ff > mx) mx = c->d_ff;
    int32_t max_t158_pcols = ((mx + 79) / 80) * 80;
    int32_t max_q4_pcols = (int32_t)align_up((size_t)mx, 32);
    g_max_t158_blks = max_t158_pcols / 20;
    g_max_q4_blks = max_q4_pcols / 32;

    g_lut = (float*)bump((size_t)(max_t158_pcols / 5) * 256u * 4u);
    g_t158_i16_lut = (uint8_t*)bump((size_t)PREFILL_B * (size_t)g_max_t158_blks * 320u);
    g_t158_act_sc  = (float*)bump((size_t)PREFILL_B * (size_t)g_max_t158_blks * 4u);
    g_q4_qxe = (int16_t*)bump((size_t)PREFILL_B * (size_t)g_max_q4_blks * 16u * sizeof(int16_t));
    g_q4_qxo = (int16_t*)bump((size_t)PREFILL_B * (size_t)g_max_q4_blks * 16u * sizeof(int16_t));
    g_q4_xsc = (float*)bump((size_t)PREFILL_B * (size_t)g_max_q4_blks * sizeof(float));
    g_nz_idx = (int32_t*)bump((size_t)c->d_ff * sizeof(int32_t));
    g_nz_val = (float*)bump((size_t)c->d_ff * sizeof(float));

    g_bx   = (float*)bump((size_t)PREFILL_B * (size_t)c->d_model * 4u);
    g_bxb  = (float*)bump((size_t)PREFILL_B * (size_t)c->d_model * 4u);
    g_bxb2 = (float*)bump((size_t)PREFILL_B * (size_t)qdim * 4u);
    g_bhb  = (float*)bump((size_t)PREFILL_B * (size_t)c->d_ff * 4u);
    g_bhb2 = (float*)bump((size_t)PREFILL_B * (size_t)c->d_ff * 4u);
    g_bq   = (float*)bump((size_t)PREFILL_B * (size_t)qdim * 4u);
    g_bk   = (float*)bump((size_t)PREFILL_B * (size_t)kvdim * 4u);
    g_bv   = (float*)bump((size_t)PREFILL_B * (size_t)kvdim * 4u);

    size_t kv_n = (size_t)(last_layer - first_layer) * c->max_seq_len * kvdim;
    g_kc = (float*)bump(kv_n * 4u + 16u);
    g_vc = (float*)bump(kv_n * 4u + 16u);
    g_rcos = (float*)bump((size_t)c->max_seq_len * half * 4u);
    g_rsin = (float*)bump((size_t)c->max_seq_len * half * 4u);
    if (!g_x || !g_xb || !g_xb2 || !g_hb || !g_hb2 || !g_q || !g_k || !g_v || !g_v0 || !g_att ||
        !g_logits || !g_lut || !g_t158_i16_lut || !g_t158_act_sc || !g_q4_qxe || !g_q4_qxo ||
        !g_q4_xsc || !g_nz_idx || !g_nz_val || !g_bx || !g_bxb || !g_bxb2 || !g_bhb || !g_bhb2 ||
        !g_bq || !g_bk || !g_bv || !g_kc || !g_vc || !g_rcos || !g_rsin) return -1;

    if (g_heap_mark) { zero(g_kc, kv_n * 4u); zero(g_vc, kv_n * 4u); zero(g_v0, (size_t)kvdim * 4u); }
    for (int32_t p = 0; p < c->max_seq_len; p++) {
        for (int32_t i = 0; i < half; i++) {
            float freq = 1.0f / js_powf(c->rope_theta, (float)(2 * i) / (float)c->head_dim);
            float ang = (float)p * freq;
            g_rcos[(size_t)p * half + i] = js_cosf(ang);
            g_rsin[(size_t)p * half + i] = js_sinf(ang);
        }
    }

#ifdef __wasm_simd128__
    g_w2_stride = (c->d_model + 15) & ~15;
    if (c->quant_type == QUANT_T158) {
        int32_t nL = last_layer - first_layer;
        size_t est_pack = (size_t)nL * (size_t)(2 * qdim * c->d_model + 2 * kvdim * c->d_model + 3 * c->d_ff * c->d_model) / 4u
                        + (g_has_head ? (size_t)c->vocab_size * (size_t)c->d_model / 4u : 0u);
        /* Pre-pack 16-row swizzle tiles for models <= 64 MiB packed (covers all Shale 2M/13M/25M/50M models). */
        if (est_pack <= 64u * 1024u * 1024u) {
            uintptr_t save_top = g_heap_top;
            int8_t* trits = (int8_t*)bump((size_t)max_t158_pcols);
            if (trits) {
                int ok = 1;
                if (g_has_head && pack_t158_mat(&g_head, trits) != 0) ok = 0;
                int is_silu = (c->arch_flags & FLAG_SILU) ? 1 : 0;
                for (int32_t l = first_layer; ok && l < last_layer; l++) {
                    Layer* L = &g_layers[l];
                    if (pack_t158_mat(&L->wq, trits) || pack_t158_mat(&L->wk, trits) ||
                        pack_t158_mat(&L->wv, trits) || pack_t158_mat(&L->wo, trits) ||
                        pack_t158_mat(&L->w1, trits)) ok = 0;
                    if (ok && is_silu) {
                        if (pack_t158_mat(&L->w3, trits) || pack_t158_mat(&L->w2, trits)) ok = 0;
                    } else if (ok) {
                        L->w2_col = unpack_w2_col_t158(&L->w2, c->d_model, c->d_ff, g_w2_stride);
                        if (!L->w2_col && pack_t158_mat(&L->w2, trits)) ok = 0;
                    }
                }
                if (!ok) {
                    g_heap_top = save_top;
                    zero(&g_head.pk, sizeof(g_head.pk));
                    for (int32_t l = first_layer; l < last_layer; l++) {
                        Layer* L = &g_layers[l];
                        zero(&L->wq.pk, sizeof(PackedT158)); zero(&L->wk.pk, sizeof(PackedT158));
                        zero(&L->wv.pk, sizeof(PackedT158)); zero(&L->wo.pk, sizeof(PackedT158));
                        zero(&L->w1.pk, sizeof(PackedT158)); zero(&L->w3.pk, sizeof(PackedT158));
                        zero(&L->w2.pk, sizeof(PackedT158)); L->w2_col = 0;
                    }
                }
            }
        }
    }
#endif

    g_ffn_zero = g_ffn_total = 0;
    return 0;
}

EXPORT int32_t shale_create(int32_t first_layer) {
    return shale_create_range(first_layer, g_last_layer ? g_last_layer : g_cfg.n_layers);
}

EXPORT void shale_reset_kv(void) {
    const Cfg* c = &g_cfg;
    size_t n = (size_t)(g_last_layer - g_first_layer) * c->max_seq_len * c->n_kv_heads * c->head_dim;
    zero(g_kc, n * 4u); zero(g_vc, n * 4u);
    g_ffn_zero = g_ffn_total = 0;
}

EXPORT float* shale_kv_ptr(int32_t which, int32_t layer) {
    if (layer < g_first_layer || layer >= g_last_layer) return 0;
    size_t off = (size_t)(layer - g_first_layer) * g_cfg.max_seq_len * g_cfg.n_kv_heads * g_cfg.head_dim;
    return (which ? g_vc : g_kc) + off;
}
EXPORT float* shale_x_ptr(void)        { return g_x; }
EXPORT float* shale_v0_ptr(void)       { return g_v0; }
EXPORT float* shale_logits_ptr(void)   { return g_logits; }
EXPORT float* shale_rope_cos_ptr(void) { return g_rcos; }
EXPORT float* shale_rope_sin_ptr(void) { return g_rsin; }
EXPORT double shale_ffn_sparsity(void) {
    return g_ffn_total ? 100.0 * (double)g_ffn_zero / (double)g_ffn_total : 0.0;
}

/* ---------------- SIMD128 helpers & math kernels ---------------- */
#ifdef __wasm_simd128__
static inline float hsum_f32x4(v128_t v) {
    v128_t shuf = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    v128_t s = wasm_f32x4_add(v, shuf);
    s = wasm_f32x4_add(s, wasm_i32x4_shuffle(s, s, 1, 0, 3, 2));
    return wasm_f32x4_extract_lane(s, 0);
}
#endif

static void rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps) {
#ifdef __wasm_simd128__
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    int32_t i = 0;
    for (; i + 7 < n; i += 8) {
        v128_t v0 = wasm_v128_load(x + i);
        v128_t v1 = wasm_v128_load(x + i + 4);
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(v0, v0));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(v1, v1));
    }
    float ss = hsum_f32x4(wasm_f32x4_add(acc0, acc1));
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / SQRTF(ss / (float)n + eps);
    v128_t vinv = wasm_f32x4_splat(inv);
    i = 0;
    for (; i + 3 < n; i += 4) {
        v128_t vx = wasm_v128_load(x + i);
        v128_t vw = wasm_v128_load(w + i);
        wasm_v128_store(o + i, wasm_f32x4_mul(wasm_f32x4_mul(vx, vinv), vw));
    }
    for (; i < n; i++) o[i] = x[i] * inv * w[i];
#else
    float ss = 0.0f;
    for (int32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / SQRTF(ss / (float)n + eps);
    for (int32_t i = 0; i < n; i++) o[i] = x[i] * inv * w[i];
#endif
}

static void vec_add_inplace(float* dst, const float* src, int32_t n) {
#ifdef __wasm_simd128__
    int32_t i = 0;
    for (; i + 3 < n; i += 4) {
        wasm_v128_store(dst + i, wasm_f32x4_add(wasm_v128_load(dst + i), wasm_v128_load(src + i)));
    }
    for (; i < n; i++) dst[i] += src[i];
#else
    for (int32_t i = 0; i < n; i++) dst[i] += src[i];
#endif
}

/* Zero-multiply T158 FP32 LUT builder (used by scalar build and unpacked fallback) */
static void build_lut(const float* x, int32_t cols, float* lut) {
    int32_t ng = ((cols + 79) / 80) * 16;
    for (int32_t g = 0; g < ng; g++) {
        int32_t c = g * 5;
        float x0 = (c + 0 < cols) ? x[c + 0] : 0.0f;
        float x1 = (c + 1 < cols) ? x[c + 1] : 0.0f;
        float x2 = (c + 2 < cols) ? x[c + 2] : 0.0f;
        float x3 = (c + 3 < cols) ? x[c + 3] : 0.0f;
        float x4 = (c + 4 < cols) ? x[c + 4] : 0.0f;
        float a0[3] = { -x0, 0.0f, x0 };
        float a1[3] = { -x1, 0.0f, x1 };
        float a2[3] = { -x2, 0.0f, x2 };
        float a3[3] = { -x3, 0.0f, x3 };
        float a4[3] = { -x4, 0.0f, x4 };
        float t3[28];
        for (int i2 = 0; i2 < 3; i2++) {
            for (int i1 = 0; i1 < 3; i1++) {
                float s12 = a1[i1] + a2[i2];
                int idx = i2 * 9 + i1 * 3;
                t3[idx + 0] = s12 + a0[0];
                t3[idx + 1] = s12;
                t3[idx + 2] = s12 + a0[2];
            }
        }
        t3[27] = 0.0f;
        float* dst = lut + ((size_t)g << 8);
        for (int i4 = 0; i4 < 3; i4++) {
            for (int i3 = 0; i3 < 3; i3++) {
                float bias = a3[i3] + a4[i4];
                float* d = dst + i4 * 81 + i3 * 27;
#ifdef __wasm_simd128__
                v128_t vb = wasm_f32x4_splat(bias);
                for (int k = 0; k < 24; k += 4) {
                    wasm_v128_store(d + k, wasm_f32x4_add(wasm_v128_load(t3 + k), vb));
                }
                d[24] = t3[24] + bias;
                d[25] = t3[25] + bias;
                d[26] = t3[26] + bias;
#else
                for (int k = 0; k < 27; k++) d[k] = t3[k] + bias;
#endif
            }
        }
        for (int idx = 243; idx < 256; idx++) dst[idx] = 0.0f;
    }
}

#ifdef __wasm_simd128__
static inline int16_t round_i16_clamped(float v, int32_t lim) {
    int32_t iv = (v >= 0.0f) ? (int32_t)(v + 0.5f) : (int32_t)(v - 0.5f);
    if (iv > lim) iv = lim;
    else if (iv < -lim) iv = -lim;
    return (int16_t)iv;
}

/* Build per-40-col 15-bit Dual-Byte INT16 swizzle LUT (`[-16383, +16383]` per pair => `2 * 16383 = 32,766 <= 32,767` per quad).
 * Layout per 40-col block (`640` bytes = `10` quads * `64` bytes):
 *   quad q: [pair0_lo (16B), pair0_hi (16B), pair1_lo (16B), pair1_hi (16B)] */
static void build_t158_i16_lut(const float* x, int32_t cols, uint8_t* lut_out, float* act_scales) {
    int32_t pcols = ((cols + 79) / 80) * 80;
    int32_t n_blocks = pcols / 20;
    for (int32_t blk = 0; blk < n_blocks; blk++) {
        int32_t bstart = blk * 20;
        float max_pair = 0.0f;
        for (int32_t p = 0; p < 10; p++) {
            int32_t c0 = bstart + 2 * p;
            float x0 = (c0 + 0 < cols) ? FABSF(x[c0 + 0]) : 0.0f;
            float x1 = (c0 + 1 < cols) ? FABSF(x[c0 + 1]) : 0.0f;
            float s = x0 + x1;
            if (s > max_pair) max_pair = s;
        }
        uint8_t* blk_dst = lut_out + (size_t)blk * 320u;
        if (max_pair < 1e-12f) {
            act_scales[blk] = 0.0f;
            continue;
        }
        float inv_s = 32767.0f / max_pair;
        act_scales[blk] = max_pair / 32767.0f;
        for (int32_t p = 0; p < 10; p++) {
            int32_t c0 = bstart + 2 * p;
            float qa = ((c0 + 0 < cols) ? x[c0 + 0] : 0.0f) * inv_s;
            float qb = ((c0 + 1 < cols) ? x[c0 + 1] : 0.0f) * inv_s;
            uint8_t* d_lo = blk_dst + (size_t)p * 32u;
            uint8_t* d_hi = d_lo + 16u;
            int16_t vals[9];
            vals[0] = round_i16_clamped(-qa - qb, 32767);
            vals[1] = round_i16_clamped(-qb,      32767);
            vals[2] = round_i16_clamped( qa - qb, 32767);
            vals[3] = round_i16_clamped(-qa,      32767);
            vals[4] = 0;
            vals[5] = round_i16_clamped( qa,      32767);
            vals[6] = round_i16_clamped(-qa + qb, 32767);
            vals[7] = round_i16_clamped( qb,      32767);
            vals[8] = round_i16_clamped( qa + qb, 32767);
            v128_t z = wasm_i8x16_splat(0);
            wasm_v128_store(d_lo, z);
            wasm_v128_store(d_hi, z);
            for (int k = 0; k < 9; k++) {
                uint16_t u = (uint16_t)vals[k];
                d_lo[k] = (uint8_t)(u & 0xFFu);
                d_hi[k] = (uint8_t)(u >> 8);
            }
        }
    }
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

static void eval_t158_packed_range(const Mat* w, const uint8_t* lut_i16, const float* act_scales, float* y, int32_t rb_start, int32_t rb_end) {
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
        for (int32_t i = 0; i < rn; i++) y[rbase + i] = tmp[i] * fp16_to_fp32(w->sc[rbase + i]);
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
        for (int32_t i = 0; i < rn; i++) y[rbase + i] = tmp[i] * fp16_to_fp32(w->sc[rbase + i]);
    }
}

static inline void eval_t158_packed_mat(const Mat* w, const uint8_t* lut_i16, const float* act_scales, float* y) {
    eval_t158_packed_range(w, lut_i16, act_scales, y, 0, w->pk.n_rb);
}

/* Exact ReLU^2 gate-driven sparse W3 evaluation: compacts active rows (`hb[r] > 0`) into 32-row batches
 * and runs 4-row-unrolled 16 KB L1d-blocked T-MAC lookups, skipping 100% of dead W3 rows (~80% on Shale). */
static void eval_t158_sparse_w3_batch(const Mat* w3, const float* lut, float* hb, const int32_t* act, int32_t na) {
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
        hb[r] = (g * g) * (acc[i] * fp16_to_fp32(w3->sc[r]));
    }
}

static uint64_t eval_t158_sparse_w3_lut(const Mat* w3, const float* xb, float* lut, float* hb) {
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
        if (!lut_ready) { build_lut(xb, w3->cols, lut); lut_ready = 1; }
        eval_t158_sparse_w3_batch(w3, lut, hb, act, na);
        na = 0;
    }
    return zeros;
}

/* Exact FP32 Dual-Side Sparse W2^T column accumulation (`hb` has `na` active non-zeros). */
static void gemv_w2_sparse_col_range(const int8_t* w2t, const uint16_t* scales,
                                     const int32_t* nz_idx, const float* nz_val, int32_t na,
                                     int32_t r_start, int32_t r_end, int32_t stride, float* y_out) {
    float tmp[64];
    int32_t rb = r_start;
    for (; rb + 63 < r_end; rb += 64) {
        v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f), a2 = wasm_f32x4_splat(0.0f), a3 = wasm_f32x4_splat(0.0f);
        v128_t a4 = wasm_f32x4_splat(0.0f), a5 = wasm_f32x4_splat(0.0f), a6 = wasm_f32x4_splat(0.0f), a7 = wasm_f32x4_splat(0.0f);
        v128_t a8 = wasm_f32x4_splat(0.0f), a9 = wasm_f32x4_splat(0.0f), a10 = wasm_f32x4_splat(0.0f), a11 = wasm_f32x4_splat(0.0f);
        v128_t a12 = wasm_f32x4_splat(0.0f), a13 = wasm_f32x4_splat(0.0f), a14 = wasm_f32x4_splat(0.0f), a15 = wasm_f32x4_splat(0.0f);
        for (int32_t k = 0; k < na; k++) {
            const int8_t* col = w2t + (size_t)nz_idx[k] * (size_t)stride + rb;
            v128_t vh = wasm_f32x4_splat(nz_val[k]);
            #define SPW2_16(off, f0, f1, f2, f3) do { \
                v128_t _m = wasm_v128_load(col + (off)); \
                v128_t _ml = wasm_i16x8_extend_low_i8x16(_m); \
                v128_t _mh = wasm_i16x8_extend_high_i8x16(_m); \
                f0 = wasm_f32x4_add(f0, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(_ml)), vh)); \
                f1 = wasm_f32x4_add(f1, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(_ml)), vh)); \
                f2 = wasm_f32x4_add(f2, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(_mh)), vh)); \
                f3 = wasm_f32x4_add(f3, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(_mh)), vh)); \
            } while (0)
            SPW2_16(0,  a0,  a1,  a2,  a3);
            SPW2_16(16, a4,  a5,  a6,  a7);
            SPW2_16(32, a8,  a9,  a10, a11);
            SPW2_16(48, a12, a13, a14, a15);
        }
        wasm_v128_store(tmp + 0,  a0);  wasm_v128_store(tmp + 4,  a1);  wasm_v128_store(tmp + 8,  a2);  wasm_v128_store(tmp + 12, a3);
        wasm_v128_store(tmp + 16, a4);  wasm_v128_store(tmp + 20, a5);  wasm_v128_store(tmp + 24, a6);  wasm_v128_store(tmp + 28, a7);
        wasm_v128_store(tmp + 32, a8);  wasm_v128_store(tmp + 36, a9);  wasm_v128_store(tmp + 40, a10); wasm_v128_store(tmp + 44, a11);
        wasm_v128_store(tmp + 48, a12); wasm_v128_store(tmp + 52, a13); wasm_v128_store(tmp + 56, a14); wasm_v128_store(tmp + 60, a15);
        for (int32_t i = 0; i < 64; i++) y_out[rb + i] = tmp[i] * fp16_to_fp32(scales[rb + i]);
    }
    for (; rb < r_end; rb += 16) {
        v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f), a2 = wasm_f32x4_splat(0.0f), a3 = wasm_f32x4_splat(0.0f);
        for (int32_t k = 0; k < na; k++) {
            const int8_t* col = w2t + (size_t)nz_idx[k] * (size_t)stride + rb;
            v128_t vh = wasm_f32x4_splat(nz_val[k]);
            SPW2_16(0, a0, a1, a2, a3);
        }
        #undef SPW2_16
        wasm_v128_store(tmp + 0, a0); wasm_v128_store(tmp + 4, a1);
        wasm_v128_store(tmp + 8, a2); wasm_v128_store(tmp + 12, a3);
        int32_t rn = (rb + 16 <= r_end) ? 16 : (r_end - rb);
        for (int32_t i = 0; i < rn; i++) y_out[rb + i] = tmp[i] * fp16_to_fp32(scales[rb + i]);
    }
}

static inline void gemv_w2_sparse_col_simd(const int8_t* w2t, const uint16_t* scales,
                                           const int32_t* nz_idx, const float* nz_val, int32_t na,
                                           int32_t d_model, int32_t stride, float* y_out) {
    gemv_w2_sparse_col_range(w2t, scales, nz_idx, nz_val, na, 0, d_model, stride, y_out);
}

/* Quantize activation `x` into per-32-element deinterleaved 15-bit `int16_t` blocks for `i32x4.dot_i16x8_s` Q4_0 GEMV/GEMM. */
static void quantize_q4_act(const float* x, int32_t cols, int32_t pcols,
                            int16_t* qxe_out, int16_t* qxo_out, float* xsc_out) {
    int32_t nb = pcols / 32;
    for (int32_t b = 0; b < nb; b++) {
        int32_t base = b * 32;
        float max_abs = 0.0f;
        if (base + 32 <= cols) {
            v128_t vm0 = wasm_f32x4_abs(wasm_v128_load(x + base + 0));
            v128_t vm1 = wasm_f32x4_abs(wasm_v128_load(x + base + 4));
            vm0 = wasm_f32x4_max(vm0, wasm_f32x4_abs(wasm_v128_load(x + base + 8)));
            vm1 = wasm_f32x4_max(vm1, wasm_f32x4_abs(wasm_v128_load(x + base + 12)));
            vm0 = wasm_f32x4_max(vm0, wasm_f32x4_abs(wasm_v128_load(x + base + 16)));
            vm1 = wasm_f32x4_max(vm1, wasm_f32x4_abs(wasm_v128_load(x + base + 20)));
            vm0 = wasm_f32x4_max(vm0, wasm_f32x4_abs(wasm_v128_load(x + base + 24)));
            vm1 = wasm_f32x4_max(vm1, wasm_f32x4_abs(wasm_v128_load(x + base + 28)));
            v128_t vm = wasm_f32x4_max(vm0, vm1);
            float a = wasm_f32x4_extract_lane(vm, 0), c = wasm_f32x4_extract_lane(vm, 1);
            float d = wasm_f32x4_extract_lane(vm, 2), e = wasm_f32x4_extract_lane(vm, 3);
            max_abs = a > c ? a : c;
            if (d > max_abs) max_abs = d;
            if (e > max_abs) max_abs = e;
        } else {
            for (int32_t i = 0; i < 32; i++) {
                float v = (base + i < cols) ? FABSF(x[base + i]) : 0.0f;
                if (v > max_abs) max_abs = v;
            }
        }
        int16_t* dst_e = qxe_out + (size_t)b * 16u;
        int16_t* dst_o = qxo_out + (size_t)b * 16u;
        if (max_abs < 1e-12f) {
            xsc_out[b] = 0.0f;
            zero(dst_e, 16u * sizeof(int16_t));
            zero(dst_o, 16u * sizeof(int16_t));
            continue;
        }
        float inv_s = 16384.0f / max_abs;
        xsc_out[b] = max_abs / 16384.0f;
        for (int32_t i = 0; i < 16; i++) {
            float xe = (base + 2 * i + 0 < cols) ? x[base + 2 * i + 0] * inv_s : 0.0f;
            float xo = (base + 2 * i + 1 < cols) ? x[base + 2 * i + 1] * inv_s : 0.0f;
            dst_e[i] = round_i16_clamped(xe, 16384);
            dst_o[i] = round_i16_clamped(xo, 16384);
        }
    }
}

#define Q4_DOT_WEIGHTS(lo, hi, qxe0, qxe1, qxo0, qxo1) \
    wasm_i32x4_add( \
        wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(lo), qxe0), \
                       wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(lo), qxe1)), \
        wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(hi), qxo0), \
                       wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(hi), qxo1)))

static void gemv_q4_prequant_range(const Mat* w, const int16_t* qxe, const int16_t* qxo, const float* xsc, float* y, int32_t r_start, int32_t r_end) {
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

            #define Q4_STEP_ROW(qr, sr, acc) do { \
                v128_t _raw = wasm_v128_load((qr) + boff); \
                v128_t _lo = wasm_i8x16_sub(wasm_v128_and(_raw, mask0f), bias8); \
                v128_t _hi = wasm_i8x16_sub(wasm_v128_and(wasm_u16x8_shr(_raw, 4), mask0f), bias8); \
                v128_t _d = Q4_DOT_WEIGHTS(_lo, _hi, xe0, xe1, xo0, xo1); \
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(_d), wasm_f32x4_splat(fp16_to_fp32((sr)[b]) * xs))); \
            } while (0)
            Q4_STEP_ROW(qr0, sr0, acc0);
            Q4_STEP_ROW(qr1, sr1, acc1);
            Q4_STEP_ROW(qr2, sr2, acc2);
            Q4_STEP_ROW(qr3, sr3, acc3);
            #undef Q4_STEP_ROW
        }
        y[r + 0] = hsum_f32x4(acc0);
        y[r + 1] = hsum_f32x4(acc1);
        y[r + 2] = hsum_f32x4(acc2);
        y[r + 3] = hsum_f32x4(acc3);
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
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d), wasm_f32x4_splat(fp16_to_fp32(sr[b]) * xs)));
        }
        y[r] = hsum_f32x4(acc);
    }
}

static inline void gemv_q4_prequant(const Mat* w, const int16_t* qxe, const int16_t* qxo, const float* xsc, float* y) {
    gemv_q4_prequant_range(w, qxe, qxo, xsc, y, 0, w->rows);
}

static float gemv_q4_single_row(const Mat* w, const int16_t* qxe, const int16_t* qxo, const float* xsc, int32_t r) {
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
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_convert_i32x4(d), wasm_f32x4_splat(fp16_to_fp32(sr[b]) * xs)));
    }
    return hsum_f32x4(acc);
}

static void gemv_fp32_simd_range(const Mat* w, const float* x, float* y, int32_t r_start, int32_t r_end) {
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
        float s0 = hsum_f32x4(a0), s1 = hsum_f32x4(a1), s2 = hsum_f32x4(a2), s3 = hsum_f32x4(a3);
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
        float s = hsum_f32x4(a0);
        for (; c < cols; c++) s += row[c] * x[c];
        y[r] = s;
    }
}

static inline void gemv_fp32_simd(const Mat* w, const float* x, float* y) {
    gemv_fp32_simd_range(w, x, y, 0, w->rows);
}
#endif /* __wasm_simd128__ */

/* L1d-blocked 32-row x 16-group T158 FP32 LUT GEMV (fallback when T158 packed tiles are omitted or WASM_SIMD=0) */
static void gemv_t158_lut_range(const Mat* w, const float* lut, float* y, int32_t r_start, int32_t r_end) {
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
        for (int32_t i = 0; i < rn; i++) y[rb + i] = acc[i] * fp16_to_fp32(w->sc[rb + i]);
    }
}

static inline void gemv_t158_lut_blocked(const Mat* w, const float* lut, float* y) {
    gemv_t158_lut_range(w, lut, y, 0, w->rows);
}

static float gemv_row_fallback(const Mat* w, const float* x, const float* lut, int32_t r) {
    if (w->qt == QUANT_FP32) {
        const float* row = w->f32 + (size_t)r * w->cols;
#ifdef __wasm_simd128__
        v128_t a = wasm_f32x4_splat(0.0f);
        int32_t c = 0;
        for (; c + 3 < w->cols; c += 4) a = wasm_f32x4_add(a, wasm_f32x4_mul(wasm_v128_load(row + c), wasm_v128_load(x + c)));
        float s = hsum_f32x4(a);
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
            float sc = fp16_to_fp32(srow[b]);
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
        return sum * fp16_to_fp32(w->sc[r]);
    }
}


/* ---------------- SharedArrayBuffer Multi-Worker Thread Pool (-matomics) ---------------- */
#ifdef __wasm_atomics__
#define MAX_POOL_THREADS 16
#define POOL_UNIT_ROWS   32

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

static PoolState g_pool;
static int32_t   g_pool_depth = 0;

static inline void pool_enter(void) {
    if (g_pool.n_threads <= 1) return;
    if (g_pool_depth++ == 0) {
        __atomic_store_n(&g_pool.active, 1, __ATOMIC_RELEASE);
    }
}

static inline void pool_leave(void) {
    if (g_pool.n_threads <= 1) return;
    if (--g_pool_depth <= 0) {
        g_pool_depth = 0;
        __atomic_store_n(&g_pool.active, 0, __ATOMIC_RELEASE);
    }
}

static void prep_mat_act(const Mat* w, const float* x, int need_lut_fallback) {
    if (w->qt == QUANT_T158) {
#ifdef __wasm_simd128__
        if (w->pk.qs) build_t158_i16_lut(x, w->cols, g_t158_i16_lut, g_t158_act_sc);
        if (!w->pk.qs || need_lut_fallback) build_lut(x, w->cols, g_lut);
#else
        (void)need_lut_fallback;
        build_lut(x, w->cols, g_lut);
#endif
    } else if (w->qt == QUANT_Q4_0) {
        (void)need_lut_fallback;
#ifdef __wasm_simd128__
        quantize_q4_act(x, w->cols, w->pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
#endif
    } else {
        (void)x;
        (void)need_lut_fallback;
    }
}

static void eval_mat_range_prepped(const Mat* w, const float* x, float* y, int32_t r0, int32_t r1) {
    if (r0 >= w->rows) return;
    if (r1 > w->rows) r1 = w->rows;
#ifdef __wasm_simd128__
    if (w->qt == QUANT_T158) {
        if (w->pk.qs) eval_t158_packed_range(w, g_t158_i16_lut, g_t158_act_sc, y, r0 >> 4, (r1 + 15) >> 4);
        else gemv_t158_lut_range(w, g_lut, y, r0, r1);
        return;
    }
    if (w->qt == QUANT_Q4_0) {
        gemv_q4_prequant_range(w, g_q4_qxe, g_q4_qxo, g_q4_xsc, y, r0, r1);
        return;
    }
    gemv_fp32_simd_range(w, x, y, r0, r1);
#else
    if (w->qt == QUANT_T158) {
        gemv_t158_lut_range(w, g_lut, y, r0, r1);
        return;
    }
    for (int32_t r = r0; r < r1; r++) y[r] = gemv_row_fallback(w, x, g_lut, r);
#endif
}

static void attention_head(int32_t h, int32_t pos, size_t layer_off, const float* q_in, float* out_xb2);
#ifdef __wasm_simd128__
static void gemm_batch_range_prepped(const Mat* w, const float* x_batch, int32_t x_stride,
                                     float* y_batch, int32_t y_stride, int32_t cnt,
                                     int32_t r0, int32_t r1);
#endif

static void pool_exec_unit(int32_t job, int32_t u) {
    switch (job) {
        case POOL_JOB_GEMV: {
            int32_t r0 = u * POOL_UNIT_ROWS;
            eval_mat_range_prepped(g_pool.w0, g_pool.x0, g_pool.y0, r0, r0 + POOL_UNIT_ROWS);
            break;
        }
        case POOL_JOB_QKV: {
            if (u < g_pool.uq) {
                int32_t r0 = u * POOL_UNIT_ROWS;
                eval_mat_range_prepped(g_pool.w0, g_pool.x0, g_pool.y0, r0, r0 + POOL_UNIT_ROWS);
            } else if (u < g_pool.uq + g_pool.uk) {
                int32_t r0 = (u - g_pool.uq) * POOL_UNIT_ROWS;
                eval_mat_range_prepped(g_pool.w1, g_pool.x0, g_pool.y1, r0, r0 + POOL_UNIT_ROWS);
            } else {
                int32_t r0 = (u - g_pool.uq - g_pool.uk) * POOL_UNIT_ROWS;
                eval_mat_range_prepped(g_pool.w2, g_pool.x0, g_pool.y2, r0, r0 + POOL_UNIT_ROWS);
            }
            break;
        }
        case POOL_JOB_FFN_SWIGLU: {
            int32_t r0 = u * POOL_UNIT_ROWS;
            int32_t r1 = r0 + POOL_UNIT_ROWS;
            if (r1 > g_pool.w0->rows) r1 = g_pool.w0->rows;
            eval_mat_range_prepped(g_pool.w0, g_pool.x0, g_pool.y0, r0, r1);
            eval_mat_range_prepped(g_pool.w1, g_pool.x0, g_pool.y1, r0, r1);
            float* hb = g_pool.y0;
            const float* hb2 = g_pool.y1;
            for (int32_t i = r0; i < r1; i++) {
                float g = hb[i];
                hb[i] = (g / (1.0f + js_expf(-g))) * hb2[i];
            }
            break;
        }
        case POOL_JOB_W3_SPARSE_T158: {
#ifdef __wasm_simd128__
            int32_t base = u * 32;
            int32_t cnt = (base + 32 <= g_pool.na) ? 32 : (g_pool.na - base);
            if (cnt > 0) eval_t158_sparse_w3_batch(g_pool.w0, g_lut, g_pool.y0, g_nz_idx + base, cnt);
#endif
            break;
        }
        case POOL_JOB_W2_SPARSE_COL: {
#ifdef __wasm_simd128__
            int32_t r0 = u * 64;
            int32_t r1 = r0 + 64;
            if (r1 > g_cfg.d_model) r1 = g_cfg.d_model;
            gemv_w2_sparse_col_range(g_pool.layer->w2_col, g_pool.layer->w2.sc,
                                     g_nz_idx, g_nz_val, g_pool.na, r0, r1, g_w2_stride, g_pool.y0);
#endif
            break;
        }
        case POOL_JOB_GEMM_BATCH: {
#ifdef __wasm_simd128__
            int32_t r0 = u * POOL_UNIT_ROWS;
            int32_t r1 = r0 + POOL_UNIT_ROWS;
            if (r1 > g_pool.w0->rows) r1 = g_pool.w0->rows;
            gemm_batch_range_prepped(g_pool.w0, g_pool.x0, g_pool.x_stride,
                                     g_pool.y0, g_pool.y_stride, g_pool.cnt, r0, r1);
#endif
            break;
        }
        case POOL_JOB_ATTN: {
            attention_head(u, g_pool.pos, g_pool.layer_off, g_pool.x0, g_pool.y0);
            break;
        }
        default: break;
    }
}

static void pool_drain(int32_t tid) {
    int32_t job = g_pool.job_kind;
    int32_t tot = g_pool.total_units;
    uint32_t claimed = 0;
    for (;;) {
        int32_t u = __atomic_fetch_add(&g_pool.next_unit, 1, __ATOMIC_RELAXED);
        if (u >= tot) break;
        pool_exec_unit(job, u);
        claimed++;
    }
    if (claimed && tid >= 0 && tid < MAX_POOL_THREADS) {
        g_pool.worker_units[tid * 16] += claimed;
    }
}

static void pool_dispatch(int32_t job_kind, int32_t total_units) {
    if (total_units <= 0) return;
    if (g_pool.n_threads <= 1 || total_units == 1) {
        g_pool.job_kind = job_kind;
        g_pool.total_units = total_units;
        for (int32_t u = 0; u < total_units; u++) pool_exec_unit(job_kind, u);
        g_pool.worker_units[0] += (uint32_t)total_units;
        return;
    }
    int was_inactive = (g_pool_depth == 0);
    if (was_inactive) pool_enter();

    int32_t need = g_pool.n_threads - 1;
    g_pool.job_kind = job_kind;
    g_pool.total_units = total_units;
    __atomic_store_n(&g_pool.next_unit, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_pool.done_workers, 0, __ATOMIC_RELAXED);
    __atomic_add_fetch(&g_pool.seq, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_pool.sleeping_workers, __ATOMIC_SEQ_CST) > 0) {
        __builtin_wasm_memory_atomic_notify(&g_pool.seq, (uint32_t)need);
    }

    pool_drain(0);

    for (;;) {
        int32_t d = __atomic_load_n(&g_pool.done_workers, __ATOMIC_ACQUIRE);
        if (d >= need) break;
        int spins = 0;
        int m_limit = g_pool.oversubscribed ? 512 : 262144;
        while (spins < m_limit) {
            d = __atomic_load_n(&g_pool.done_workers, __ATOMIC_ACQUIRE);
            if (d >= need) break;
            spins++;
        }
        if (d >= need) break;
        if (g_pool.can_master_wait) {
            __atomic_store_n(&g_pool.master_waiting, 1, __ATOMIC_SEQ_CST);
            d = __atomic_load_n(&g_pool.done_workers, __ATOMIC_SEQ_CST);
            if (d < need) {
                __builtin_wasm_memory_atomic_wait32(&g_pool.done_workers, d, 1000000LL);
            }
            __atomic_store_n(&g_pool.master_waiting, 0, __ATOMIC_SEQ_CST);
            /* Also poke any worker that might have gone to sleep right before seq incremented */
            if (__atomic_load_n(&g_pool.sleeping_workers, __ATOMIC_SEQ_CST) > 0) {
                __builtin_wasm_memory_atomic_notify(&g_pool.seq, (uint32_t)need);
            }
        }
    }

    if (was_inactive) pool_leave();
}

/* Allocate 64-KiB disjoint C stacks for helper workers 1..n_threads-1 and configure pool size. */
EXPORT int32_t shale_pool_init(int32_t n_threads, uint32_t* out_stack_tops) {
    if (n_threads <= 1) {
        g_pool.n_threads = 1;
        return 1;
    }
    if (n_threads > MAX_POOL_THREADS) n_threads = MAX_POOL_THREADS;
    for (int32_t t = 1; t < n_threads; t++) {
        uint8_t* stk = (uint8_t*)bump(65536u);
        if (!stk) return -1;
        uintptr_t top = ((uintptr_t)stk + 65536u) & ~(uintptr_t)15u;
        if (out_stack_tops) out_stack_tops[t - 1] = (uint32_t)top;
    }
    zero(&g_pool, sizeof(g_pool));
    g_pool.n_threads = n_threads;
    g_pool.can_master_wait = 1;
    g_pool_depth = 0;
    return n_threads;
}

EXPORT void shale_pool_set_master_wait(int32_t can_wait) {
    g_pool.can_master_wait = can_wait ? 1 : 0;
}

EXPORT void shale_pool_set_oversubscribed(int32_t over) {
    g_pool.oversubscribed = over ? 1 : 0;
}

EXPORT int32_t shale_pool_threads(void) {
    return g_pool.n_threads > 1 ? g_pool.n_threads : 1;
}

EXPORT uint32_t shale_pool_worker_units(int32_t tid) {
    if (tid < 0 || tid >= MAX_POOL_THREADS) return 0;
    return g_pool.worker_units[tid * 16];
}

EXPORT void shale_pool_reset_stats(void) {
    for (int32_t t = 0; t < MAX_POOL_THREADS; t++) g_pool.worker_units[t * 16] = 0;
}

EXPORT void shale_pool_shutdown(void) {
    __atomic_store_n(&g_pool.shutdown, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&g_pool.active, 0, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&g_pool.seq, 1, __ATOMIC_SEQ_CST);
    __builtin_wasm_memory_atomic_notify(&g_pool.seq, (uint32_t)MAX_POOL_THREADS);
}

EXPORT void shale_worker_loop(int32_t tid) {
    int32_t last_seq = 0;
    for (;;) {
        int32_t cur_seq = __atomic_load_n(&g_pool.seq, __ATOMIC_ACQUIRE);
        if (cur_seq == last_seq) {
            int is_over = g_pool.oversubscribed;
            int is_act = __atomic_load_n(&g_pool.active, __ATOMIC_RELAXED);
            int spin_limit = is_over ? (is_act ? 512 : 0) : (is_act ? 262144 : 131072);
            for (int s = 0; s < spin_limit; s++) {
                if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_RELAXED)) return;
                cur_seq = __atomic_load_n(&g_pool.seq, __ATOMIC_ACQUIRE);
                if (cur_seq != last_seq) break;
            }
            if (cur_seq == last_seq) {
                if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE)) return;
                __atomic_add_fetch(&g_pool.sleeping_workers, 1, __ATOMIC_SEQ_CST);
                cur_seq = __atomic_load_n(&g_pool.seq, __ATOMIC_SEQ_CST);
                if (cur_seq == last_seq && !__atomic_load_n(&g_pool.shutdown, __ATOMIC_SEQ_CST)) {
                    __builtin_wasm_memory_atomic_wait32(&g_pool.seq, last_seq, -1);
                }
                __atomic_sub_fetch(&g_pool.sleeping_workers, 1, __ATOMIC_SEQ_CST);
                if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE)) return;
                continue;
            }
        }
        if (__atomic_load_n(&g_pool.shutdown, __ATOMIC_ACQUIRE)) return;
        last_seq = cur_seq;
        pool_drain(tid);
        int32_t d = __atomic_add_fetch(&g_pool.done_workers, 1, __ATOMIC_SEQ_CST);
        if (d >= g_pool.n_threads - 1 && __atomic_load_n(&g_pool.master_waiting, __ATOMIC_SEQ_CST)) {
            __builtin_wasm_memory_atomic_notify(&g_pool.done_workers, 1u);
        }
    }
}
#endif /* __wasm_atomics__ */

static void gemv(const Mat* w, const float* x, float* y) {
#ifdef __wasm_atomics__
    if (g_pool.n_threads > 1 && w->rows > POOL_UNIT_ROWS && (int64_t)w->rows * (int64_t)w->cols >= 4096) {
        prep_mat_act(w, x, 0);
        g_pool.w0 = w;
        g_pool.x0 = x;
        g_pool.y0 = y;
        pool_dispatch(POOL_JOB_GEMV, (w->rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS);
        return;
    }
#endif
#ifdef __wasm_simd128__
    if (w->qt == QUANT_T158) {
        if (w->pk.qs) {
            build_t158_i16_lut(x, w->cols, g_t158_i16_lut, g_t158_act_sc);
            eval_t158_packed_mat(w, g_t158_i16_lut, g_t158_act_sc, y);
        } else {
            build_lut(x, w->cols, g_lut);
            gemv_t158_lut_blocked(w, g_lut, y);
        }
        return;
    }
    if (w->qt == QUANT_Q4_0) {
        quantize_q4_act(x, w->cols, w->pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
        gemv_q4_prequant(w, g_q4_qxe, g_q4_qxo, g_q4_xsc, y);
        return;
    }
    gemv_fp32_simd(w, x, y);
#else
    if (w->qt == QUANT_T158) {
        build_lut(x, w->cols, g_lut);
        gemv_t158_lut_blocked(w, g_lut, y);
        return;
    }
    for (int32_t r = 0; r < w->rows; r++) y[r] = gemv_row_fallback(w, x, g_lut, r);
#endif
}

static void gemv_qkv(const Layer* L, const float* xb, float* q, float* k, float* v) {
#ifdef __wasm_atomics__
    if (g_pool.n_threads > 1) {
        int32_t uq = (L->wq.rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS;
        int32_t uk = (L->wk.rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS;
        int32_t uv = (L->wv.rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS;
        if (uq + uk + uv >= 2 && (int64_t)(L->wq.rows + L->wk.rows + L->wv.rows) * L->wq.cols >= 4096) {
            int need_lut = (L->wq.qt == QUANT_T158 && (!L->wq.pk.qs || !L->wk.pk.qs || !L->wv.pk.qs)) ? 1 : 0;
            prep_mat_act(&L->wq, xb, need_lut);
            g_pool.w0 = &L->wq; g_pool.w1 = &L->wk; g_pool.w2 = &L->wv;
            g_pool.x0 = xb;
            g_pool.y0 = q; g_pool.y1 = k; g_pool.y2 = v;
            g_pool.uq = uq; g_pool.uk = uk; g_pool.uv = uv;
            pool_dispatch(POOL_JOB_QKV, uq + uk + uv);
            return;
        }
    }
#endif
#ifdef __wasm_simd128__
    if (L->wq.qt == QUANT_T158 && L->wq.pk.qs && L->wk.pk.qs && L->wv.pk.qs) {
        build_t158_i16_lut(xb, L->wq.cols, g_t158_i16_lut, g_t158_act_sc);
        eval_t158_packed_mat(&L->wq, g_t158_i16_lut, g_t158_act_sc, q);
        eval_t158_packed_mat(&L->wk, g_t158_i16_lut, g_t158_act_sc, k);
        eval_t158_packed_mat(&L->wv, g_t158_i16_lut, g_t158_act_sc, v);
        return;
    }
    if (L->wq.qt == QUANT_Q4_0) {
        quantize_q4_act(xb, L->wq.cols, L->wq.pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
        gemv_q4_prequant(&L->wq, g_q4_qxe, g_q4_qxo, g_q4_xsc, q);
        gemv_q4_prequant(&L->wk, g_q4_qxe, g_q4_qxo, g_q4_xsc, k);
        gemv_q4_prequant(&L->wv, g_q4_qxe, g_q4_qxo, g_q4_xsc, v);
        return;
    }
#endif
    if (L->wq.qt == QUANT_T158) {
        build_lut(xb, L->wq.cols, g_lut);
        gemv_t158_lut_blocked(&L->wq, g_lut, q);
        gemv_t158_lut_blocked(&L->wk, g_lut, k);
        gemv_t158_lut_blocked(&L->wv, g_lut, v);
    } else {
        gemv(&L->wq, xb, q);
        gemv(&L->wk, xb, k);
        gemv(&L->wv, xb, v);
    }
}

#ifdef __wasm_simd128__
/* Multi-token batched GEMM (`cnt` tokens <= PREFILL_B) sharing weight loads across tokens during prefill. */
static void gemm_batch_range_prepped(const Mat* w, const float* x_batch, int32_t x_stride,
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
                float wsc = fp16_to_fp32(sr[b]);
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
            for (int32_t t = 0; t < cnt; t++) y_batch[(size_t)t * y_stride + r] = hsum_f32x4(acc[t]);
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
            for (int32_t t = 0; t < cnt; t++) {
                f0[t] = f1[t] = f2[t] = f3[t] = wasm_f32x4_splat(0.0f);
            }
            for (int32_t blk = 0; blk < n_blocks; blk++) {
                const uint8_t* wp0 = base0 + (size_t)blk * 5u * 16u;
                v128_t si0[PREFILL_B], si1[PREFILL_B], si2[PREFILL_B], si3[PREFILL_B];
                for (int32_t t = 0; t < cnt; t++) {
                    si0[t] = si1[t] = si2[t] = si3[t] = wasm_i32x4_splat(0);
                }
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
                for (int32_t i = 0; i < rn; i++) yt[i] = tmp[i] * fp16_to_fp32(w->sc[rbase + i]);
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
                float s = hsum_f32x4(acc[t]);
                for (int32_t k = c; k < cols; k++) s += row[k] * x_batch[(size_t)t * x_stride + k];
                y_batch[(size_t)t * y_stride + r] = s;
            }
        }
        return;
    }
    (void)x_batch; (void)x_stride; (void)y_batch; (void)y_stride; (void)cnt;
}

static void gemm_batch(const Mat* w, const float* x_batch, int32_t x_stride, float* y_batch, int32_t y_stride, int32_t cnt) {
    if (cnt == 1) {
        gemv(w, x_batch, y_batch);
        return;
    }
    if (w->qt == QUANT_Q4_0) {
        size_t q_stride = (size_t)g_max_q4_blks * 16u;
        size_t s_stride = (size_t)g_max_q4_blks;
        for (int32_t t = 0; t < cnt; t++) {
            quantize_q4_act(x_batch + (size_t)t * x_stride, w->cols, w->pcols,
                            g_q4_qxe + (size_t)t * q_stride, g_q4_qxo + (size_t)t * q_stride,
                            g_q4_xsc + (size_t)t * s_stride);
        }
    } else if (w->qt == QUANT_T158 && w->pk.qs) {
        size_t l_stride = (size_t)g_max_t158_blks * 320u;
        size_t s_stride = (size_t)g_max_t158_blks;
        for (int32_t t = 0; t < cnt; t++) {
            build_t158_i16_lut(x_batch + (size_t)t * x_stride, w->cols,
                               g_t158_i16_lut + (size_t)t * l_stride, g_t158_act_sc + (size_t)t * s_stride);
        }
    } else if (w->qt != QUANT_FP32) {
        for (int32_t t = 0; t < cnt; t++) {
            gemv(w, x_batch + (size_t)t * x_stride, y_batch + (size_t)t * y_stride);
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
        pool_dispatch(POOL_JOB_GEMM_BATCH, (w->rows + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS);
        return;
    }
#endif
    gemm_batch_range_prepped(w, x_batch, x_stride, y_batch, y_stride, cnt, 0, w->rows);
}
#endif

static void rope(float* vec, int32_t nh, int32_t hd, const float* rc, const float* rs) {
    int32_t half = hd / 2;
    for (int32_t h = 0; h < nh; h++) {
        float* vh = vec + (size_t)h * hd;
        int32_t i = 0;
#ifdef __wasm_simd128__
        for (; i + 3 < half; i += 4) {
            v128_t v0 = wasm_v128_load(vh + i);
            v128_t v1 = wasm_v128_load(vh + i + half);
            v128_t c  = wasm_v128_load(rc + i);
            v128_t s  = wasm_v128_load(rs + i);
            wasm_v128_store(vh + i,        wasm_f32x4_sub(wasm_f32x4_mul(v0, c), wasm_f32x4_mul(v1, s)));
            wasm_v128_store(vh + i + half, wasm_f32x4_add(wasm_f32x4_mul(v0, s), wasm_f32x4_mul(v1, c)));
        }
#endif
        for (; i < half; i++) {
            float v0 = vh[i], v1 = vh[i + half];
            vh[i] = v0 * rc[i] - v1 * rs[i];
            vh[i + half] = v0 * rs[i] + v1 * rc[i];
        }
    }
}

static void qknorm(float* vec, int32_t nh, int32_t hd, float eps) {
    for (int32_t h = 0; h < nh; h++) {
        float* vh = vec + (size_t)h * hd;
#ifdef __wasm_simd128__
        v128_t a = wasm_f32x4_splat(0.0f);
        int32_t i = 0;
        for (; i + 3 < hd; i += 4) {
            v128_t v = wasm_v128_load(vh + i);
            a = wasm_f32x4_add(a, wasm_f32x4_mul(v, v));
        }
        float ss = hsum_f32x4(a);
        for (; i < hd; i++) ss += vh[i] * vh[i];
        float inv = 1.0f / SQRTF(ss / (float)hd + eps);
        v128_t vinv = wasm_f32x4_splat(inv);
        i = 0;
        for (; i + 3 < hd; i += 4) wasm_v128_store(vh + i, wasm_f32x4_mul(wasm_v128_load(vh + i), vinv));
        for (; i < hd; i++) vh[i] *= inv;
#else
        float ss = 0.0f;
        for (int32_t i = 0; i < hd; i++) ss += vh[i] * vh[i];
        float inv = 1.0f / SQRTF(ss / (float)hd + eps);
        for (int32_t i = 0; i < hd; i++) vh[i] *= inv;
#endif
    }
}

static void attention_head(int32_t h, int32_t pos, size_t layer_off, const float* q_in, float* out_xb2) {
    const Cfg* c = &g_cfg;
    int32_t hd = c->head_dim, kvdim = c->n_kv_heads * hd, kv_mul = c->n_heads / c->n_kv_heads;
    float inv_sqrt_hd = 1.0f / SQRTF((float)hd);
    {
        const float* qh = q_in + (size_t)h * hd;
        int32_t kvh = h / kv_mul;
        float* ah = g_att + (size_t)h * c->max_seq_len;
        const float* kc_base = g_kc + layer_off + (size_t)kvh * hd;
        const float* vc_base = g_vc + layer_off + (size_t)kvh * hd;
        float max_s = -1e30f;

        for (int32_t t = 0; t <= pos; t++) {
            const float* kh = kc_base + (size_t)t * kvdim;
#ifdef __wasm_simd128__
            v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f);
            int32_t i = 0;
            for (; i + 7 < hd; i += 8) {
                a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(qh + i),     wasm_v128_load(kh + i)));
                a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(qh + i + 4), wasm_v128_load(kh + i + 4)));
            }
            float dot = hsum_f32x4(wasm_f32x4_add(a0, a1));
            for (; i < hd; i++) dot += qh[i] * kh[i];
#else
            float dot = 0.0f;
            for (int32_t i = 0; i < hd; i++) dot += qh[i] * kh[i];
#endif
            dot *= inv_sqrt_hd;
            ah[t] = dot;
            if (dot > max_s) max_s = dot;
        }
        float sum_e = 0.0f;
        for (int32_t t = 0; t <= pos; t++) { float e = js_expf(ah[t] - max_s); ah[t] = e; sum_e += e; }
        float inv_se = 1.0f / sum_e;
        float* oh = out_xb2 + (size_t)h * hd;
        zero(oh, (size_t)hd * sizeof(float));
        for (int32_t t = 0; t <= pos; t++) {
            float a = ah[t] * inv_se;
            const float* vh = vc_base + (size_t)t * kvdim;
#ifdef __wasm_simd128__
            v128_t va = wasm_f32x4_splat(a);
            int32_t i = 0;
            for (; i + 7 < hd; i += 8) {
                wasm_v128_store(oh + i,     wasm_f32x4_add(wasm_v128_load(oh + i),     wasm_f32x4_mul(va, wasm_v128_load(vh + i))));
                wasm_v128_store(oh + i + 4, wasm_f32x4_add(wasm_v128_load(oh + i + 4), wasm_f32x4_mul(va, wasm_v128_load(vh + i + 4))));
            }
            for (; i < hd; i++) oh[i] += a * vh[i];
#else
            for (int32_t i = 0; i < hd; i++) oh[i] += a * vh[i];
#endif
        }
    }
}

static void attention_step(int32_t pos, size_t layer_off, const float* q_in, float* out_xb2) {
    const Cfg* c = &g_cfg;
#ifdef __wasm_atomics__
    if (g_pool.n_threads > 1 && c->n_heads >= 4 && pos >= 32) {
        g_pool.pos = pos;
        g_pool.layer_off = layer_off;
        g_pool.x0 = q_in;
        g_pool.y0 = out_xb2;
        pool_dispatch(POOL_JOB_ATTN, c->n_heads);
        return;
    }
#endif
    for (int32_t h = 0; h < c->n_heads; h++) {
        attention_head(h, pos, layer_off, q_in, out_xb2);
    }
}

/* Evaluate W1 + W3 + GLU into `hb` using `xb` (reusing the activation LUT / Q4 quantization across W1 & W3!). */
static uint64_t ffn_up_glu(const Layer* L, const float* xb, float* hb, float* hb2, int record_sparsity) {
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model, ff = c->d_ff;
    if (c->arch_flags & FLAG_SILU) {
#ifdef __wasm_atomics__
        if (g_pool.n_threads > 1 && ff > POOL_UNIT_ROWS && (int64_t)ff * d >= 4096) {
            int need_lut = (L->w1.qt == QUANT_T158 && (!L->w1.pk.qs || !L->w3.pk.qs)) ? 1 : 0;
            prep_mat_act(&L->w1, xb, need_lut);
            g_pool.w0 = &L->w1; g_pool.w1 = &L->w3;
            g_pool.x0 = xb;
            g_pool.y0 = hb; g_pool.y1 = hb2;
            pool_dispatch(POOL_JOB_FFN_SWIGLU, (ff + POOL_UNIT_ROWS - 1) / POOL_UNIT_ROWS);
            return 0;
        }
#endif
#ifdef __wasm_simd128__
        if (L->w1.qt == QUANT_Q4_0) {
            quantize_q4_act(xb, d, L->w1.pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
            gemv_q4_prequant(&L->w1, g_q4_qxe, g_q4_qxo, g_q4_xsc, hb);
            gemv_q4_prequant(&L->w3, g_q4_qxe, g_q4_qxo, g_q4_xsc, hb2);
        } else if (L->w1.qt == QUANT_T158 && L->w1.pk.qs && L->w3.pk.qs) {
            build_t158_i16_lut(xb, d, g_t158_i16_lut, g_t158_act_sc);
            eval_t158_packed_mat(&L->w1, g_t158_i16_lut, g_t158_act_sc, hb);
            eval_t158_packed_mat(&L->w3, g_t158_i16_lut, g_t158_act_sc, hb2);
        } else
#endif
        {
            gemv(&L->w1, xb, hb);
            gemv(&L->w3, xb, hb2);
        }
        for (int32_t i = 0; i < ff; i++) {
            float g = hb[i];
            hb[i] = (g / (1.0f + js_expf(-g))) * hb2[i];
        }
        return 0;
    }

    uint64_t zeros = 0;
#ifdef __wasm_simd128__
    if (L->w1.qt == QUANT_T158 && L->w1.pk.qs) {
#ifdef __wasm_atomics__
        if (g_pool.n_threads > 1 && ff > POOL_UNIT_ROWS) {
            gemv(&L->w1, xb, hb);
            int32_t na = 0;
            for (int32_t rr = 0; rr < ff; rr++) {
                if (hb[rr] <= 0.0f) { hb[rr] = 0.0f; zeros++; }
                else g_nz_idx[na++] = rr;
            }
            if (na > 0) {
                build_lut(xb, L->w3.cols, g_lut);
                if (na > 32) {
                    g_pool.w0 = &L->w3;
                    g_pool.y0 = hb;
                    g_pool.na = na;
                    pool_dispatch(POOL_JOB_W3_SPARSE_T158, (na + 31) / 32);
                } else {
                    eval_t158_sparse_w3_batch(&L->w3, g_lut, hb, g_nz_idx, na);
                }
            }
        } else
#endif
        {
            build_t158_i16_lut(xb, d, g_t158_i16_lut, g_t158_act_sc);
            eval_t158_packed_mat(&L->w1, g_t158_i16_lut, g_t158_act_sc, hb);
            zeros = eval_t158_sparse_w3_lut(&L->w3, xb, g_lut, hb);
        }
    } else if (L->w1.qt == QUANT_Q4_0) {
        quantize_q4_act(xb, d, L->w1.pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
        gemv_q4_prequant(&L->w1, g_q4_qxe, g_q4_qxo, g_q4_xsc, hb);
        for (int32_t r = 0; r < ff; r++) {
            float g = hb[r];
            if (g <= 0.0f) { hb[r] = 0.0f; zeros++; }
            else hb[r] = (g * g) * gemv_q4_single_row(&L->w3, g_q4_qxe, g_q4_qxo, g_q4_xsc, r);
        }
    } else
#endif
    {
        if (L->w1.qt == QUANT_T158) {
            build_lut(xb, d, g_lut);
            gemv_t158_lut_blocked(&L->w1, g_lut, hb);
        } else {
            gemv(&L->w1, xb, hb);
        }
        for (int32_t r = 0; r < ff; r++) {
            float g = hb[r];
            if (g <= 0.0f) { hb[r] = 0.0f; zeros++; }
            else hb[r] = (g * g) * gemv_row_fallback(&L->w3, xb, g_lut, r);
        }
    }
    if (record_sparsity) {
        g_ffn_zero += zeros;
        g_ffn_total += (uint64_t)ff;
    }
    return zeros;
}

static void ffn_down_w2(const Layer* L, const float* hb, float* xb_out) {
#ifdef __wasm_simd128__
    const Cfg* c = &g_cfg;
    if (L->w2_col && !(c->arch_flags & FLAG_SILU)) {
        int32_t na = 0;
        for (int32_t k = 0; k < c->d_ff; k++) {
            float v = hb[k];
            if (v != 0.0f) {
                g_nz_idx[na] = k;
                g_nz_val[na] = v;
                na++;
            }
        }
        if (na == 0) {
            zero(xb_out, (size_t)c->d_model * sizeof(float));
            return;
        }
        /* Take exact FP32 sparse W2^T column kernel when >= 60% sparse (na * 5 <= d_ff * 2) */
        if (na * 5 <= c->d_ff * 2) {
#ifdef __wasm_atomics__
            if (g_pool.n_threads > 1 && c->d_model > 64) {
                g_pool.layer = L;
                g_pool.y0 = xb_out;
                g_pool.na = na;
                pool_dispatch(POOL_JOB_W2_SPARSE_COL, (c->d_model + 63) / 64);
                return;
            }
#endif
            gemv_w2_sparse_col_simd(L->w2_col, L->w2.sc, g_nz_idx, g_nz_val, na, c->d_model, g_w2_stride, xb_out);
            return;
        }
    }
#endif
    gemv(&L->w2, hb, xb_out);
}

static void ffn(const Layer* L) {
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model;
    rmsnorm(g_xb, g_x, L->rms_ffn, d, c->rms_eps);
    ffn_up_glu(L, g_xb, g_hb, g_hb2, 1);
    if (c->use_subln) rmsnorm(g_hb, g_hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
    ffn_down_w2(L, g_hb, g_xb);
    vec_add_inplace(g_x, g_xb, d);
}

static int32_t clamp_pos(int32_t pos) {
    if (pos < 0) pos = 0;
    if (pos >= g_cfg.max_seq_len) pos = g_cfg.max_seq_len - 1;
    return pos;
}

EXPORT void shale_embed(int32_t token) {
    const Cfg* c = &g_cfg;
    if (!g_has_emb || !g_tok_emb) return;
    if (token < 0 || token >= c->vocab_size) token = 0;
    copyf(g_x, g_tok_emb + (size_t)token * c->d_model, (size_t)c->d_model);
}

/* Run transformer layers [l0, l1) on the residual stream in shale_x_ptr(). */
EXPORT int32_t shale_layers(int32_t pos, int32_t l0, int32_t l1) {
    const Cfg* c = &g_cfg;
    if (l0 < g_first_layer || l1 > g_last_layer || l0 > l1) return -1;
#ifdef __wasm_atomics__
    pool_enter();
#endif
    pos = clamp_pos(pos);
    int32_t d = c->d_model, hd = c->head_dim;
    int32_t kvdim = c->n_kv_heads * hd;
    int32_t half = hd / 2;
    const float* rc = g_rcos + (size_t)pos * half;
    const float* rs = g_rsin + (size_t)pos * half;

    for (int32_t l = l0; l < l1; l++) {
        const Layer* L = &g_layers[l];
        rmsnorm(g_xb, g_x, L->rms_att, d, c->rms_eps);
        gemv_qkv(L, g_xb, g_q, g_k, g_v);
        rope(g_q, c->n_heads, hd, rc, rs);
        rope(g_k, c->n_kv_heads, hd, rc, rs);
        if (c->arch_flags & FLAG_QKNORM) {
            qknorm(g_q, c->n_heads, hd, c->rms_eps);
            qknorm(g_k, c->n_kv_heads, hd, c->rms_eps);
        }
        if (c->arch_flags & FLAG_VRES) {
            if (l == 0) copyf(g_v0, g_v, (size_t)kvdim);
            else {
#ifdef __wasm_simd128__
                v128_t half_v = wasm_f32x4_splat(0.5f);
                int32_t i = 0;
                for (; i + 3 < kvdim; i += 4) {
                    wasm_v128_store(g_v + i, wasm_f32x4_mul(half_v, wasm_f32x4_add(wasm_v128_load(g_v + i), wasm_v128_load(g_v0 + i))));
                }
                for (; i < kvdim; i++) g_v[i] = 0.5f * (g_v[i] + g_v0[i]);
#else
                for (int32_t i = 0; i < kvdim; i++) g_v[i] = 0.5f * (g_v[i] + g_v0[i]);
#endif
            }
        }
        size_t layer_off = (size_t)(l - g_first_layer) * c->max_seq_len * kvdim;
        copyf(g_kc + layer_off + (size_t)pos * kvdim, g_k, (size_t)kvdim);
        copyf(g_vc + layer_off + (size_t)pos * kvdim, g_v, (size_t)kvdim);

        attention_step(pos, layer_off, g_q, g_xb2);
        if (c->use_subln) rmsnorm(g_xb2, g_xb2, L->rms_sub_att, c->n_heads * hd, c->rms_eps);
        gemv(&L->wo, g_xb2, g_xb);
        vec_add_inplace(g_x, g_xb, d);
        ffn(L);
    }
#ifdef __wasm_atomics__
    pool_leave();
#endif
    return 0;
}

static int32_t argmax_f32(const float* v, int32_t n) {
    int32_t best = 0;
    float bv = v[0];
#ifdef __wasm_simd128__
    v128_t vbv = wasm_f32x4_splat(bv);
    int32_t i = 4;
    for (int32_t k = 1; k < 4 && k < n; k++) {
        if (v[k] > bv) { bv = v[k]; best = k; }
    }
    vbv = wasm_f32x4_splat(bv);
    for (; i + 3 < n; i += 4) {
        v128_t cur = wasm_v128_load(v + i);
        if (wasm_i32x4_bitmask(wasm_f32x4_gt(cur, vbv))) {
            for (int32_t k = 0; k < 4; k++) {
                if (v[i + k] > bv) { bv = v[i + k]; best = i + k; }
            }
            vbv = wasm_f32x4_splat(bv);
        }
    }
    for (; i < n; i++) if (v[i] > bv) { bv = v[i]; best = i; }
#else
    for (int32_t i = 1; i < n; i++) if (v[i] > bv) { bv = v[i]; best = i; }
#endif
    return best;
}

/* Final RMSNorm + lm_head (+ softcap); returns greedy argmax, logits at shale_logits_ptr(). */
EXPORT int32_t shale_head(void) {
    const Cfg* c = &g_cfg;
    if (!g_has_head || !g_rms_final) return -1;
    rmsnorm(g_xb, g_x, g_rms_final, c->d_model, c->rms_eps);
    gemv(&g_head, g_xb, g_logits);
    if (c->arch_flags & FLAG_SOFTCAP) {
        for (int32_t i = 0; i < c->vocab_size; i++) g_logits[i] = 30.0f * js_tanhf(g_logits[i] / 30.0f);
    }
    return argmax_f32(g_logits, c->vocab_size);
}

EXPORT int32_t shale_head_penalized(const int32_t* recent, int32_t n_recent, float rep_pen) {
    const Cfg* c = &g_cfg;
    if (!g_has_head || !g_rms_final) return -1;
    rmsnorm(g_xb, g_x, g_rms_final, c->d_model, c->rms_eps);
    gemv(&g_head, g_xb, g_logits);
    if (c->arch_flags & FLAG_SOFTCAP) {
        for (int32_t i = 0; i < c->vocab_size; i++) g_logits[i] = 30.0f * js_tanhf(g_logits[i] / 30.0f);
    }
    if (rep_pen > 1.0f && recent && n_recent > 0) {
        for (int32_t i = 0; i < n_recent; i++) {
            int32_t id = recent[i];
            if (id >= 0 && id < c->vocab_size) {
                float lv = g_logits[id];
                g_logits[id] = (lv > 0.0f) ? (lv / rep_pen) : (lv * rep_pen);
            }
        }
    }
    return argmax_f32(g_logits, c->vocab_size);
}

EXPORT int32_t shale_forward(int32_t token, int32_t pos) {
    if (!g_has_emb || !g_has_head) return -1;
#ifdef __wasm_atomics__
    pool_enter();
#endif
    shale_embed(token);
    int32_t rc = shale_layers(pos, g_first_layer, g_last_layer);
    int32_t out = rc ? -1 : shale_head();
#ifdef __wasm_atomics__
    pool_leave();
#endif
    return out;
}

EXPORT int32_t shale_forward_penalized(int32_t token, int32_t pos, const int32_t* recent, int32_t n_recent, float rep_pen) {
    if (!g_has_emb || !g_has_head) return -1;
#ifdef __wasm_atomics__
    pool_enter();
#endif
    shale_embed(token);
    int32_t rc = shale_layers(pos, g_first_layer, g_last_layer);
    int32_t out = rc ? -1 : shale_head_penalized(recent, n_recent, rep_pen);
#ifdef __wasm_atomics__
    pool_leave();
#endif
    return out;
}

/* Multi-token greedy decode burst: executes `steps` consecutive greedy tokens inside one WASM call. */
EXPORT int32_t shale_forward_burst(int32_t first_token, int32_t start_pos, int32_t steps, int32_t* out_tokens) {
    if (!g_has_emb || !g_has_head || !out_tokens || steps <= 0) return -1;
    if (start_pos < 0 || start_pos + steps > g_cfg.max_seq_len) return -1;
#ifdef __wasm_atomics__
    pool_enter();
#endif
    int32_t tok = first_token;
    int32_t res = steps;
    for (int32_t s = 0; s < steps; s++) {
        tok = shale_forward(tok, start_pos + s);
        if (tok < 0) { res = -1; break; }
        out_tokens[s] = tok;
    }
#ifdef __wasm_atomics__
    pool_leave();
#endif
    return res;
}

#ifdef __wasm_simd128__
/* Run layers [l0, l1) across `cnt` (1..PREFILL_B) consecutive tokens already loaded in `g_bx[0..cnt-1]`. */
static void run_layers_chunk_simd(int32_t start_pos, int32_t cnt, int32_t l0, int32_t l1,
                                  const float* v0_batch /* optional [cnt * kvdim] when l0 > 0 && VRES */) {
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model, hd = c->head_dim, qdim = c->n_heads * hd, kvdim = c->n_kv_heads * hd, ff = c->d_ff;
    int32_t half = hd / 2;
    int32_t vres = (c->arch_flags & FLAG_VRES) ? 1 : 0;

    for (int32_t l = l0; l < l1; l++) {
        const Layer* L = &g_layers[l];
        for (int32_t t = 0; t < cnt; t++) {
            rmsnorm(g_bxb + (size_t)t * d, g_bx + (size_t)t * d, L->rms_att, d, c->rms_eps);
        }
        gemm_batch(&L->wq, g_bxb, d, g_bq, qdim, cnt);
        gemm_batch(&L->wk, g_bxb, d, g_bk, kvdim, cnt);
        gemm_batch(&L->wv, g_bxb, d, g_bv, kvdim, cnt);

        size_t layer_off = (size_t)(l - g_first_layer) * c->max_seq_len * kvdim;
        for (int32_t t = 0; t < cnt; t++) {
            int32_t pos = clamp_pos(start_pos + t);
            const float* rc = g_rcos + (size_t)pos * half;
            const float* rs = g_rsin + (size_t)pos * half;
            float* qt = g_bq + (size_t)t * qdim;
            float* kt = g_bk + (size_t)t * kvdim;
            float* vt = g_bv + (size_t)t * kvdim;
            rope(qt, c->n_heads, hd, rc, rs);
            rope(kt, c->n_kv_heads, hd, rc, rs);
            if (c->arch_flags & FLAG_QKNORM) {
                qknorm(qt, c->n_heads, hd, c->rms_eps);
                qknorm(kt, c->n_kv_heads, hd, c->rms_eps);
            }
            if (vres) {
                float* v0t = v0_batch ? (float*)(v0_batch + (size_t)t * kvdim) : (g_v0);
                if (l == 0) {
                    if (v0_batch) copyf(v0t, vt, (size_t)kvdim);
                    copyf(g_v0, vt, (size_t)kvdim);
                } else {
                    const float* v0src = v0_batch ? (v0_batch + (size_t)t * kvdim) : g_v0;
                    for (int32_t i = 0; i < kvdim; i++) vt[i] = 0.5f * (vt[i] + v0src[i]);
                }
            }
            copyf(g_kc + layer_off + (size_t)pos * kvdim, kt, (size_t)kvdim);
            copyf(g_vc + layer_off + (size_t)pos * kvdim, vt, (size_t)kvdim);
            float* xb2t = g_bxb2 + (size_t)t * qdim;
            attention_step(pos, layer_off, qt, xb2t);
            if (c->use_subln) rmsnorm(xb2t, xb2t, L->rms_sub_att, qdim, c->rms_eps);
        }

        gemm_batch(&L->wo, g_bxb2, qdim, g_bxb, d, cnt);
        for (int32_t t = 0; t < cnt; t++) {
            vec_add_inplace(g_bx + (size_t)t * d, g_bxb + (size_t)t * d, d);
            rmsnorm(g_bxb + (size_t)t * d, g_bx + (size_t)t * d, L->rms_ffn, d, c->rms_eps);
        }

        if (c->arch_flags & FLAG_SILU) {
            gemm_batch(&L->w1, g_bxb, d, g_bhb, ff, cnt);
            gemm_batch(&L->w3, g_bxb, d, g_bhb2, ff, cnt);
            for (int32_t t = 0; t < cnt; t++) {
                float* hbt = g_bhb + (size_t)t * ff;
                const float* hb2t = g_bhb2 + (size_t)t * ff;
                for (int32_t i = 0; i < ff; i++) {
                    float g = hbt[i];
                    hbt[i] = (g / (1.0f + js_expf(-g))) * hb2t[i];
                }
                if (c->use_subln) rmsnorm(hbt, hbt, L->rms_sub_ffn, ff, c->rms_eps);
            }
            gemm_batch(&L->w2, g_bhb, ff, g_bxb, d, cnt);
            for (int32_t t = 0; t < cnt; t++) {
                vec_add_inplace(g_bx + (size_t)t * d, g_bxb + (size_t)t * d, d);
            }
        } else {
            gemm_batch(&L->w1, g_bxb, d, g_bhb, ff, cnt);
            for (int32_t t = 0; t < cnt; t++) {
                const float* xbt = g_bxb + (size_t)t * d;
                float* hbt = g_bhb + (size_t)t * ff;
                uint64_t zeros = 0;
                if (L->w3.qt == QUANT_T158) {
                    zeros = eval_t158_sparse_w3_lut(&L->w3, xbt, g_lut, hbt);
                } else if (L->w3.qt == QUANT_Q4_0) {
                    quantize_q4_act(xbt, d, L->w3.pcols, g_q4_qxe, g_q4_qxo, g_q4_xsc);
                    for (int32_t r = 0; r < ff; r++) {
                        float g = hbt[r];
                        if (g <= 0.0f) { hbt[r] = 0.0f; zeros++; }
                        else hbt[r] = (g * g) * gemv_q4_single_row(&L->w3, g_q4_qxe, g_q4_qxo, g_q4_xsc, r);
                    }
                } else {
                    for (int32_t r = 0; r < ff; r++) {
                        float g = hbt[r];
                        if (g <= 0.0f) { hbt[r] = 0.0f; zeros++; }
                        else hbt[r] = (g * g) * gemv_row_fallback(&L->w3, xbt, g_lut, r);
                    }
                }
                g_ffn_zero += zeros;
                g_ffn_total += (uint64_t)ff;
                if (c->use_subln) rmsnorm(hbt, hbt, L->rms_sub_ffn, ff, c->rms_eps);
                ffn_down_w2(L, hbt, g_bxb + (size_t)t * d);
                vec_add_inplace(g_bx + (size_t)t * d, g_bxb + (size_t)t * d, d);
            }
        }
    }
    copyf(g_x, g_bx + (size_t)(cnt - 1) * d, (size_t)d);
}
#endif

/* Prefill: run all layers for n tokens without computing logits. */
static int32_t shale_prefill_inner(const int32_t* tokens, int32_t n, int32_t start) {
#ifdef __wasm_simd128__
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model, kvdim = c->n_kv_heads * c->head_dim;
    float v0_batch[PREFILL_B * 2048];
    int32_t use_v0_batch = ((c->arch_flags & FLAG_VRES) && kvdim <= 2048) ? 1 : 0;
    int32_t i = 0;
    for (; i + 1 < n; ) {
        if ((c->arch_flags & FLAG_VRES) && !use_v0_batch) break;
        int32_t cnt = (n - i >= PREFILL_B) ? PREFILL_B : (n - i);
        for (int32_t t = 0; t < cnt; t++) {
            int32_t tok = tokens[i + t];
            if (tok < 0 || tok >= c->vocab_size) tok = 0;
            copyf(g_bx + (size_t)t * d, g_tok_emb + (size_t)tok * d, (size_t)d);
        }
        run_layers_chunk_simd(start + i, cnt, g_first_layer, g_last_layer, use_v0_batch ? v0_batch : 0);
        if (use_v0_batch) copyf(g_v0, v0_batch + (size_t)(cnt - 1) * kvdim, (size_t)kvdim);
        i += cnt;
    }
    for (; i < n; i++) {
        shale_embed(tokens[i]);
        if (shale_layers(start + i, g_first_layer, g_last_layer)) return -1;
    }
    return 0;
#else
    for (int32_t i = 0; i < n; i++) {
        shale_embed(tokens[i]);
        if (shale_layers(start + i, g_first_layer, g_last_layer)) return -1;
    }
    return 0;
#endif
}

EXPORT int32_t shale_prefill(const int32_t* tokens, int32_t n, int32_t start) {
    if (!g_has_emb) return -1;
    if (start < 0 || start + n > g_cfg.max_seq_len) return -1;
#ifdef __wasm_atomics__
    pool_enter();
#endif
    int32_t rc = shale_prefill_inner(tokens, n, start);
#ifdef __wasm_atomics__
    pool_leave();
#endif
    return rc;
}

/* Hybrid pipelined prefill: run layers [l0, l1) across `count` consecutive positions starting at
 * `start_pos`, reading packed per-token hidden states [x_0, (v0_0), x_1, (v0_1), ...] from `packed_xv0`. */
static int32_t shale_layers_batch_inner(int32_t start_pos, int32_t count, int32_t l0, int32_t l1, const float* packed_xv0) {
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model;
    int32_t kvdim = c->n_kv_heads * c->head_dim;
    int32_t vres = (c->arch_flags & FLAG_VRES) ? 1 : 0;
    const float* src = packed_xv0;
#ifdef __wasm_simd128__
    if (!vres || kvdim <= 2048) {
        float v0_batch[PREFILL_B * 2048];
        int32_t i = 0;
        while (i < count) {
            int32_t cnt = (count - i >= PREFILL_B) ? PREFILL_B : (count - i);
            for (int32_t t = 0; t < cnt; t++) {
                copyf(g_bx + (size_t)t * d, src, (size_t)d);
                src += d;
                if (vres) {
                    copyf(v0_batch + (size_t)t * kvdim, src, (size_t)kvdim);
                    src += kvdim;
                }
            }
            run_layers_chunk_simd(start_pos + i, cnt, l0, l1, vres ? v0_batch : 0);
            if (vres) copyf(g_v0, v0_batch + (size_t)(cnt - 1) * kvdim, (size_t)kvdim);
            i += cnt;
        }
        return 0;
    }
#endif
    for (int32_t i = 0; i < count; i++) {
        copyf(g_x, src, (size_t)d);
        src += d;
        if (vres) {
            copyf(g_v0, src, (size_t)kvdim);
            src += kvdim;
        }
        if (shale_layers(start_pos + i, l0, l1)) return -1;
    }
    return 0;
}

EXPORT int32_t shale_layers_batch(int32_t start_pos, int32_t count, int32_t l0, int32_t l1, const float* packed_xv0) {
    const Cfg* c = &g_cfg;
    if (count < 0 || start_pos < 0 || start_pos + count > c->max_seq_len) return -1;
    if (l0 < g_first_layer || l1 > g_last_layer || l0 > l1) return -1;
#ifdef __wasm_atomics__
    pool_enter();
#endif
    int32_t rc = shale_layers_batch_inner(start_pos, count, l0, l1, packed_xv0);
#ifdef __wasm_atomics__
    pool_leave();
#endif
    return rc;
}

/* Decode profiler using Shale's 10-bucket keys:
 *   0=Emb, 1=RMS, 2=Wqkv, 3=RoPE, 4=Attn, 5=Wo, 6=FFN, 7=W2, 8=LMH, 9=Arg */
EXPORT int32_t shale_profile_step(int32_t token, int32_t pos, int32_t l0, int32_t l1,
                                  int32_t do_emb, int32_t do_head, int32_t reps,
                                  double* out_cats, double* out_layers) {
    const Cfg* c = &g_cfg;
    if (l0 < g_first_layer || l1 > g_last_layer || l0 > l1) return -1;
    if ((do_emb && !g_has_emb) || (do_head && !g_has_head)) return -1;
    if (reps < 1) reps = 1;
    double inv_reps = 1.0 / (double)reps;
    for (int i = 0; i < 10; i++) out_cats[i] = 0.0;

    int32_t d = c->d_model, hd = c->head_dim;
    int32_t qdim = c->n_heads * hd, kvdim = c->n_kv_heads * hd;
    int32_t half = hd / 2;
    pos = clamp_pos(pos);
    const float* rc = g_rcos + (size_t)pos * half;
    const float* rs = g_rsin + (size_t)pos * half;

    float* x_save = (float*)bump((size_t)d * 4u);
    float* q_save = (float*)bump((size_t)qdim * 4u);
    float* k_save = (float*)bump((size_t)kvdim * 4u);
    float* v_save = (float*)bump((size_t)kvdim * 4u);
    int32_t sub_max = qdim > c->d_ff ? qdim : c->d_ff;
    float* sub_save = c->use_subln ? (float*)bump((size_t)sub_max * 4u) : 0;
    float* logits_save = (do_head && (c->arch_flags & FLAG_SOFTCAP) && reps > 1)
        ? (float*)bump((size_t)c->vocab_size * 4u) : 0;
    if (!x_save || !q_save || !k_save || !v_save || (c->use_subln && !sub_save)) return -1;
#ifdef __wasm_atomics__
    pool_enter();
#endif

    double t0, dt;
    if (do_emb) {
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) shale_embed(token);
        out_cats[0] += (js_now_ms() - t0) * inv_reps;
    }

    for (int32_t l = l0; l < l1; l++) {
        double layer_ms = 0.0;
        const Layer* L = &g_layers[l];
        copyf(x_save, g_x, (size_t)d);

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) rmsnorm(g_xb, x_save, L->rms_att, d, c->rms_eps);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) gemv_qkv(L, g_xb, g_q, g_k, g_v);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[2] += dt; layer_ms += dt;
        copyf(q_save, g_q, (size_t)qdim);
        copyf(k_save, g_k, (size_t)kvdim);
        copyf(v_save, g_v, (size_t)kvdim);

        size_t layer_off = (size_t)(l - g_first_layer) * c->max_seq_len * kvdim;
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            if (rep > 0) {
                copyf(g_q, q_save, (size_t)qdim);
                copyf(g_k, k_save, (size_t)kvdim);
                copyf(g_v, v_save, (size_t)kvdim);
            }
            rope(g_q, c->n_heads, hd, rc, rs);
            rope(g_k, c->n_kv_heads, hd, rc, rs);
            if (c->arch_flags & FLAG_QKNORM) {
                qknorm(g_q, c->n_heads, hd, c->rms_eps);
                qknorm(g_k, c->n_kv_heads, hd, c->rms_eps);
            }
            if (c->arch_flags & FLAG_VRES) {
                if (l == 0) copyf(g_v0, g_v, (size_t)kvdim);
                else for (int32_t i = 0; i < kvdim; i++) g_v[i] = 0.5f * (g_v[i] + g_v0[i]);
            }
            copyf(g_kc + layer_off + (size_t)pos * kvdim, g_k, (size_t)kvdim);
            copyf(g_vc + layer_off + (size_t)pos * kvdim, g_v, (size_t)kvdim);
        }
        dt = (js_now_ms() - t0) * inv_reps; out_cats[3] += dt; layer_ms += dt;

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) attention_step(pos, layer_off, g_q, g_xb2);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[4] += dt; layer_ms += dt;

        if (c->use_subln) {
            copyf(sub_save, g_xb2, (size_t)qdim);
            t0 = js_now_ms();
            for (int32_t rep = 0; rep < reps; rep++) rmsnorm(g_xb2, sub_save, L->rms_sub_att, qdim, c->rms_eps);
            dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;
        }
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            gemv(&L->wo, g_xb2, g_xb);
            copyf(g_x, x_save, (size_t)d);
            vec_add_inplace(g_x, g_xb, d);
        }
        dt = (js_now_ms() - t0) * inv_reps; out_cats[5] += dt; layer_ms += dt;
        copyf(x_save, g_x, (size_t)d);

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) rmsnorm(g_xb, x_save, L->rms_ffn, d, c->rms_eps);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) ffn_up_glu(L, g_xb, g_hb, g_hb2, rep == 0);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[6] += dt; layer_ms += dt;

        if (c->use_subln) {
            copyf(sub_save, g_hb, (size_t)c->d_ff);
            t0 = js_now_ms();
            for (int32_t rep = 0; rep < reps; rep++) rmsnorm(g_hb, sub_save, L->rms_sub_ffn, c->d_ff, c->rms_eps);
            dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;
        }
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            ffn_down_w2(L, g_hb, g_xb);
            copyf(g_x, x_save, (size_t)d);
            vec_add_inplace(g_x, g_xb, d);
        }
        dt = (js_now_ms() - t0) * inv_reps; out_cats[7] += dt; layer_ms += dt;
        if (out_layers) out_layers[l - l0] = layer_ms;
    }

    if (do_head) {
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) rmsnorm(g_xb, g_x, g_rms_final, c->d_model, c->rms_eps);
        out_cats[1] += (js_now_ms() - t0) * inv_reps;

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) gemv(&g_head, g_xb, g_logits);
        out_cats[8] += (js_now_ms() - t0) * inv_reps;

        if (logits_save) copyf(logits_save, g_logits, (size_t)c->vocab_size);
        int32_t best = 0;
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            if (c->arch_flags & FLAG_SOFTCAP) {
                const float* src_l = logits_save ? logits_save : g_logits;
                for (int32_t i = 0; i < c->vocab_size; i++) g_logits[i] = 30.0f * js_tanhf(src_l[i] / 30.0f);
            }
            best = argmax_f32(g_logits, c->vocab_size);
        }
        out_cats[9] += (js_now_ms() - t0) * inv_reps;
#ifdef __wasm_atomics__
        pool_leave();
#endif
        return best;
    }
#ifdef __wasm_atomics__
    pool_leave();
#endif
    return 0;
}
