/* Shale WebAssembly inference engine (freestanding wasm32, no libc, no Emscripten).
 *
 * Mirrors src/backends/cpu/cpu_scalar.c op-for-op (same accumulation order) so
 * results match the portable ISO C99 reference up to the 1-ulp differences in
 * the JS-imported transcendental functions.  Weights are consumed zero-copy
 * straight out of a .sil blob that the host placed in linear memory.
 *
 * Differences from the native scalar backend (documented in docs/ports/web.md):
 *   - FP32 KV cache only (no FP16 / INT8 KV).
 *   - Inference only (no training).
 *
 * The API is deliberately layer-granular (embed / layers[l0,l1) / head) so the
 * host can split a model between WebGPU and WASM ("hybrid" mode).
 *
 * Build: scripts/web/build_wasm.sh   (clang --target=wasm32 + wasm-ld)
 */
#include <stdint.h>
#include <stddef.h>

#define EXPORT __attribute__((visibility("default"), used))
#define IMPORT(name) __attribute__((import_module("env"), import_name(name)))

IMPORT("expf")  extern float js_expf(float);
IMPORT("tanhf") extern float js_tanhf(float);
IMPORT("powf")  extern float js_powf(float, float);
IMPORT("sinf")   extern float  js_sinf(float);
IMPORT("cosf")   extern float  js_cosf(float);
IMPORT("now_ms") extern double js_now_ms(void);

#define SQRTF(x) __builtin_sqrtf(x)
#define FABSF(x) __builtin_fabsf(x)

#define SIL_MAGIC 0x314C4953u
#define QUANT_FP32 0
#define QUANT_Q4_0 1
#define QUANT_T158 2
#define FLAG_QKNORM (1u << 0)
#define FLAG_VRES   (1u << 1)
#define FLAG_SOFTCAP (1u << 2)
#define FLAG_SILU   (1u << 3)

typedef struct {
    uint32_t magic, version;
    int32_t vocab_size, d_model, n_layers, n_heads, n_kv_heads, head_dim, d_ff, max_seq_len;
    float rope_theta, rms_eps;
    int32_t quant_type, tied_embeddings, use_subln;
    uint32_t arch_flags;
} Cfg;

typedef struct {
    int32_t rows, cols, pcols, qt;
    const float* f32;
    const uint8_t* qs;
    const uint16_t* sc;
} Mat;

typedef struct {
    const float *rms_att, *rms_ffn, *rms_sub_att, *rms_sub_ffn;
    Mat wq, wk, wv, wo, w1, w3, w2;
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

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            int e = -1;
            do { e++; man <<= 1; } while (!(man & 0x400u));
            man &= 0x3FFu;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    union { uint32_t u; float f; } c; c.u = bits;
    return c.f;
}

static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static int take_mat(Mat* m, size_t* cur, int32_t rows, int32_t cols, int32_t qt) {
    m->rows = rows; m->cols = cols; m->qt = qt;
    m->f32 = 0; m->qs = 0; m->sc = 0;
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

/* ---------------- exports: memory + load ---------------- */
EXPORT void* shale_alloc(uint32_t bytes) { return bump(bytes); }
EXPORT void shale_heap_mark(void) { g_heap_mark = g_heap_top; }
EXPORT void shale_heap_release(void) { if (g_heap_mark) g_heap_top = g_heap_mark; }

/* Load a sliced .sil image containing:
 *   [Cfg (64B)] + [tok_emb if has_emb] + [rms_final + head if has_head] + [layers[first_layer .. last_layer)]
 * Enables zero-waste partial WASM residency (1-layer CPU calibration probes, [s_pipe, N) pipeline tails,
 * and disjoint [s, N) fixed splits) without copying unused embeddings or GPU-owned lower layers. */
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

/* Allocate scratch + KV for layers [first_layer, last_layer). */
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
    int32_t mx = c->d_model; if (qdim > mx) mx = qdim; if (c->d_ff > mx) mx = c->d_ff;
    g_lut = (float*)bump((size_t)(((mx + 79) / 80) * 80 / 5) * 256u * 4u);
    size_t kv_n = (size_t)(last_layer - first_layer) * c->max_seq_len * kvdim;
    g_kc = (float*)bump(kv_n * 4u + 16u);
    g_vc = (float*)bump(kv_n * 4u + 16u);
    g_rcos = (float*)bump((size_t)c->max_seq_len * half * 4u);
    g_rsin = (float*)bump((size_t)c->max_seq_len * half * 4u);
    if (!g_x || !g_xb || !g_xb2 || !g_hb || !g_hb2 || !g_q || !g_k || !g_v || !g_v0 || !g_att ||
        !g_logits || !g_lut || !g_kc || !g_vc || !g_rcos || !g_rsin) return -1;
    /* Freshly grown WASM linear memory is guaranteed zero-initialized by the spec; only clear if reusing heap. */
    if (g_heap_mark) { zero(g_kc, kv_n * 4u); zero(g_vc, kv_n * 4u); zero(g_v0, (size_t)kvdim * 4u); }
    for (int32_t p = 0; p < c->max_seq_len; p++)
        for (int32_t i = 0; i < half; i++) {
            float freq = 1.0f / js_powf(c->rope_theta, (float)(2 * i) / (float)c->head_dim);
            float ang = (float)p * freq;
            g_rcos[(size_t)p * half + i] = js_cosf(ang);
            g_rsin[(size_t)p * half + i] = js_sinf(ang);
        }
    g_ffn_zero = g_ffn_total = 0;
    return 0;
}

/* Allocate scratch + KV for layers [first_layer, g_last_layer). */
EXPORT int32_t shale_create(int32_t first_layer) {
    return shale_create_range(first_layer, g_last_layer ? g_last_layer : g_cfg.n_layers);
}

EXPORT void shale_reset_kv(void) {
    const Cfg* c = &g_cfg;
    size_t n = (size_t)(g_last_layer - g_first_layer) * c->max_seq_len * c->n_kv_heads * c->head_dim;
    zero(g_kc, n * 4u); zero(g_vc, n * 4u);
    g_ffn_zero = g_ffn_total = 0;
}

/* base of the K (which=0) or V (which=1) cache of `layer` ([max_seq][kv_dim] floats) */
EXPORT float* shale_kv_ptr(int32_t which, int32_t layer) {
    if (layer < g_first_layer || layer >= g_last_layer) return 0;
    size_t off = (size_t)(layer - g_first_layer) * g_cfg.max_seq_len * g_cfg.n_kv_heads * g_cfg.head_dim;
    return (which ? g_vc : g_kc) + off;
}
EXPORT float* shale_x_ptr(void)      { return g_x; }
EXPORT float* shale_v0_ptr(void)     { return g_v0; }
EXPORT float* shale_logits_ptr(void) { return g_logits; }
EXPORT float* shale_rope_cos_ptr(void) { return g_rcos; }
EXPORT float* shale_rope_sin_ptr(void) { return g_rsin; }
EXPORT double shale_ffn_sparsity(void) {
    return g_ffn_total ? 100.0 * (double)g_ffn_zero / (double)g_ffn_total : 0.0;
}

/* ---------------- math kernels ---------------- */
static void rmsnorm(float* o, const float* x, const float* w, int32_t n, float eps) {
    float ss = 0.0f;
    for (int32_t i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / SQRTF(ss / (float)n + eps);
    for (int32_t i = 0; i < n; i++) o[i] = x[i] * inv * w[i];
}

static void build_lut(const float* x, int32_t cols, float* lut) {
    int32_t ng = (cols + 4) / 5;
    for (int32_t g = 0; g < ng; g++) {
        int32_t c = g * 5;
        float x0 = (c + 0 < cols) ? x[c + 0] : 0.0f;
        float x1 = (c + 1 < cols) ? x[c + 1] : 0.0f;
        float x2 = (c + 2 < cols) ? x[c + 2] : 0.0f;
        float x3 = (c + 3 < cols) ? x[c + 3] : 0.0f;
        float x4 = (c + 4 < cols) ? x[c + 4] : 0.0f;
        float* l = lut + (size_t)g * 256u;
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

static float gemv_row(const Mat* w, const float* x, const float* lut, int32_t r) {
    if (w->qt == QUANT_FP32) {
        const float* row = w->f32 + (size_t)r * w->cols;
        float s = 0.0f;
        for (int32_t c = 0; c < w->cols; c++) s += row[c] * x[c];
        return s;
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
                bs += (float)((int32_t)(byte & 0x0Fu) - 8) * xb[2 * i] +
                      (float)((int32_t)(byte >> 4) - 8) * xb[2 * i + 1];
            }
            tot += bs * sc;
        }
        return tot;
    } else {
        int32_t ng = w->pcols / 5;
        const uint8_t* qrow = w->qs + (size_t)r * ng;
        float sum = 0.0f;
        for (int32_t g = 0; g < ng; g++) sum += lut[(size_t)g * 256u + qrow[g]];
        return sum * fp16_to_fp32(w->sc[r]);
    }
}

static void gemv(const Mat* w, const float* x, float* y) {
    if (w->qt == QUANT_T158) build_lut(x, w->cols, g_lut);
    for (int32_t r = 0; r < w->rows; r++) y[r] = gemv_row(w, x, g_lut, r);
}

static void rope(float* vec, int32_t nh, int32_t hd, const float* rc, const float* rs) {
    int32_t half = hd / 2;
    for (int32_t h = 0; h < nh; h++) {
        float* vh = vec + (size_t)h * hd;
        for (int32_t i = 0; i < half; i++) {
            float v0 = vh[i], v1 = vh[i + half];
            vh[i] = v0 * rc[i] - v1 * rs[i];
            vh[i + half] = v0 * rs[i] + v1 * rc[i];
        }
    }
}

static void qknorm(float* vec, int32_t nh, int32_t hd, float eps) {
    for (int32_t h = 0; h < nh; h++) {
        float* vh = vec + (size_t)h * hd;
        float ss = 0.0f;
        for (int32_t i = 0; i < hd; i++) ss += vh[i] * vh[i];
        float inv = 1.0f / SQRTF(ss / (float)hd + eps);
        for (int32_t i = 0; i < hd; i++) vh[i] *= inv;
    }
}

static void ffn(const Layer* L) {
    const Cfg* c = &g_cfg;
    int32_t d = c->d_model;
    rmsnorm(g_xb, g_x, L->rms_ffn, d, c->rms_eps);
    gemv(&L->w1, g_xb, g_hb);
    if (c->arch_flags & FLAG_SILU) {
        gemv(&L->w3, g_xb, g_hb2);
        for (int32_t i = 0; i < c->d_ff; i++) {
            float g = g_hb[i];
            g_hb[i] = (g / (1.0f + js_expf(-g))) * g_hb2[i];
        }
    } else {
        uint64_t zeros = 0;
        if (L->w3.qt == QUANT_T158) build_lut(g_xb, d, g_lut);
        for (int32_t r = 0; r < c->d_ff; r++) {
            float g = g_hb[r];
            if (g <= 0.0f) { g_hb[r] = 0.0f; zeros++; }
            else g_hb[r] = (g * g) * gemv_row(&L->w3, g_xb, g_lut, r);
        }
        g_ffn_zero += zeros;
        g_ffn_total += (uint64_t)c->d_ff;
    }
    if (c->use_subln) rmsnorm(g_hb, g_hb, L->rms_sub_ffn, c->d_ff, c->rms_eps);
    gemv(&L->w2, g_hb, g_xb);
    for (int32_t i = 0; i < d; i++) g_x[i] += g_xb[i];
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

/* Run transformer layers [l0, l1) on the residual stream in shale_x_ptr().
 * Requires [l0, l1) within [g_first_layer, g_last_layer]. */
EXPORT int32_t shale_layers(int32_t pos, int32_t l0, int32_t l1) {
    const Cfg* c = &g_cfg;
    if (l0 < g_first_layer || l1 > g_last_layer || l0 > l1) return -1;
    pos = clamp_pos(pos);
    int32_t d = c->d_model, hd = c->head_dim;
    int32_t kvdim = c->n_kv_heads * hd, kv_mul = c->n_heads / c->n_kv_heads;
    int32_t half = hd / 2;
    float inv_sqrt_hd = 1.0f / SQRTF((float)hd);
    const float* rc = g_rcos + (size_t)pos * half;
    const float* rs = g_rsin + (size_t)pos * half;

    for (int32_t l = l0; l < l1; l++) {
        const Layer* L = &g_layers[l];
        rmsnorm(g_xb, g_x, L->rms_att, d, c->rms_eps);
        if (L->wq.qt == QUANT_T158) {
            build_lut(g_xb, d, g_lut);
            for (int32_t r = 0; r < L->wq.rows; r++) g_q[r] = gemv_row(&L->wq, g_xb, g_lut, r);
            for (int32_t r = 0; r < L->wk.rows; r++) g_k[r] = gemv_row(&L->wk, g_xb, g_lut, r);
            for (int32_t r = 0; r < L->wv.rows; r++) g_v[r] = gemv_row(&L->wv, g_xb, g_lut, r);
        } else {
            gemv(&L->wq, g_xb, g_q); gemv(&L->wk, g_xb, g_k); gemv(&L->wv, g_xb, g_v);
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
        size_t layer_off = (size_t)(l - g_first_layer) * c->max_seq_len * kvdim;
        copyf(g_kc + layer_off + (size_t)pos * kvdim, g_k, (size_t)kvdim);
        copyf(g_vc + layer_off + (size_t)pos * kvdim, g_v, (size_t)kvdim);

        for (int32_t h = 0; h < c->n_heads; h++) {
            const float* qh = g_q + h * hd;
            int32_t kvh = h / kv_mul;
            float* ah = g_att + (size_t)h * c->max_seq_len;
            float max_s = -1e30f;
            for (int32_t t = 0; t <= pos; t++) {
                const float* kh = g_kc + layer_off + (size_t)t * kvdim + (size_t)kvh * hd;
                float dot = 0.0f;
                for (int32_t i = 0; i < hd; i++) dot += qh[i] * kh[i];
                dot *= inv_sqrt_hd;
                ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
            for (int32_t t = 0; t <= pos; t++) { float e = js_expf(ah[t] - max_s); ah[t] = e; sum_e += e; }
            float inv_se = 1.0f / sum_e;
            for (int32_t t = 0; t <= pos; t++) ah[t] *= inv_se;
            float* oh = g_xb2 + h * hd;
            for (int32_t i = 0; i < hd; i++) oh[i] = 0.0f;
            for (int32_t t = 0; t <= pos; t++) {
                float a = ah[t];
                const float* vh = g_vc + layer_off + (size_t)t * kvdim + (size_t)kvh * hd;
                for (int32_t i = 0; i < hd; i++) oh[i] += a * vh[i];
            }
        }
        if (c->use_subln) rmsnorm(g_xb2, g_xb2, L->rms_sub_att, c->n_heads * hd, c->rms_eps);
        gemv(&L->wo, g_xb2, g_xb);
        for (int32_t i = 0; i < d; i++) g_x[i] += g_xb[i];
        ffn(L);
    }
    return 0;
}

/* Final RMSNorm + lm_head (+ softcap); returns greedy argmax, logits at shale_logits_ptr(). */
EXPORT int32_t shale_head(void) {
    const Cfg* c = &g_cfg;
    if (!g_has_head || !g_rms_final) return -1;
    rmsnorm(g_xb, g_x, g_rms_final, c->d_model, c->rms_eps);
    gemv(&g_head, g_xb, g_logits);
    if (c->arch_flags & FLAG_SOFTCAP)
        for (int32_t i = 0; i < c->vocab_size; i++) g_logits[i] = 30.0f * js_tanhf(g_logits[i] / 30.0f);
    int32_t best = 0; float bv = g_logits[0];
    for (int32_t i = 1; i < c->vocab_size; i++) if (g_logits[i] > bv) { bv = g_logits[i]; best = i; }
    return best;
}

EXPORT int32_t shale_forward(int32_t token, int32_t pos) {
    if (!g_has_emb || !g_has_head) return -1;
    shale_embed(token);
    if (shale_layers(pos, g_first_layer, g_last_layer)) return -1;
    return shale_head();
}

/* Prefill: run all layers for n tokens without computing logits. */
EXPORT int32_t shale_prefill(const int32_t* tokens, int32_t n, int32_t start) {
    if (!g_has_emb) return -1;
    if (start < 0 || start + n > g_cfg.max_seq_len) return -1;
    for (int32_t i = 0; i < n; i++) {
        shale_embed(tokens[i]);
        if (shale_layers(start + i, g_first_layer, g_last_layer)) return -1;
    }
    return 0;
}

/* Hybrid pipelined prefill: run layers [l0, l1) across `count` consecutive positions starting at
 * `start_pos`, reading packed per-token hidden states [x_0, (v0_0), x_1, (v0_1), ...] from `packed_xv0`. */
EXPORT int32_t shale_layers_batch(int32_t start_pos, int32_t count, int32_t l0, int32_t l1, const float* packed_xv0) {
    const Cfg* c = &g_cfg;
    if (count < 0 || start_pos < 0 || start_pos + count > c->max_seq_len) return -1;
    if (l0 < g_first_layer || l1 > g_last_layer || l0 > l1) return -1;
    int32_t d = c->d_model;
    int32_t kvdim = c->n_kv_heads * c->head_dim;
    int32_t vres = (c->arch_flags & FLAG_VRES) ? 1 : 0;
    const float* src = packed_xv0;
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

/* Decode profiler using Shale's 10-bucket keys:
 *   0=Emb, 1=RMS, 2=Wqkv, 3=RoPE, 4=Attn, 5=Wo, 6=FFN, 7=W2, 8=LMH, 9=Arg
 * Repeats each kernel bucket `reps` times inside one timer bracket (preserving exact input/output
 * state) so even sub-millisecond models achieve microsecond resolution across coarsened browser clocks. */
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
    int32_t qdim = c->n_heads * hd, kvdim = c->n_kv_heads * hd, kv_mul = c->n_heads / c->n_kv_heads;
    int32_t half = hd / 2;
    float inv_sqrt_hd = 1.0f / SQRTF((float)hd);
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
        for (int32_t rep = 0; rep < reps; rep++) {
            if (L->wq.qt == QUANT_T158) {
                build_lut(g_xb, d, g_lut);
                for (int32_t r = 0; r < L->wq.rows; r++) g_q[r] = gemv_row(&L->wq, g_xb, g_lut, r);
                for (int32_t r = 0; r < L->wk.rows; r++) g_k[r] = gemv_row(&L->wk, g_xb, g_lut, r);
                for (int32_t r = 0; r < L->wv.rows; r++) g_v[r] = gemv_row(&L->wv, g_xb, g_lut, r);
            } else {
                gemv(&L->wq, g_xb, g_q); gemv(&L->wk, g_xb, g_k); gemv(&L->wv, g_xb, g_v);
            }
        }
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
        for (int32_t rep = 0; rep < reps; rep++) {
            for (int32_t h = 0; h < c->n_heads; h++) {
                const float* qh = g_q + h * hd;
                int32_t kvh = h / kv_mul;
                float* ah = g_att + (size_t)h * c->max_seq_len;
                float max_s = -1e30f;
                for (int32_t t = 0; t <= pos; t++) {
                    const float* kh = g_kc + layer_off + (size_t)t * kvdim + (size_t)kvh * hd;
                    float dot = 0.0f;
                    for (int32_t i = 0; i < hd; i++) dot += qh[i] * kh[i];
                    dot *= inv_sqrt_hd;
                    ah[t] = dot;
                    if (dot > max_s) max_s = dot;
                }
                float sum_e = 0.0f;
                for (int32_t t = 0; t <= pos; t++) { float e = js_expf(ah[t] - max_s); ah[t] = e; sum_e += e; }
                float inv_se = 1.0f / sum_e;
                for (int32_t t = 0; t <= pos; t++) ah[t] *= inv_se;
                float* oh = g_xb2 + h * hd;
                for (int32_t i = 0; i < hd; i++) oh[i] = 0.0f;
                for (int32_t t = 0; t <= pos; t++) {
                    float a = ah[t];
                    const float* vh = g_vc + layer_off + (size_t)t * kvdim + (size_t)kvh * hd;
                    for (int32_t i = 0; i < hd; i++) oh[i] += a * vh[i];
                }
            }
        }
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
            for (int32_t i = 0; i < d; i++) g_x[i] = x_save[i] + g_xb[i];
        }
        dt = (js_now_ms() - t0) * inv_reps; out_cats[5] += dt; layer_ms += dt;
        copyf(x_save, g_x, (size_t)d);

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) rmsnorm(g_xb, x_save, L->rms_ffn, d, c->rms_eps);
        dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;

        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            gemv(&L->w1, g_xb, g_hb);
            if (c->arch_flags & FLAG_SILU) {
                gemv(&L->w3, g_xb, g_hb2);
                for (int32_t i = 0; i < c->d_ff; i++) {
                    float g = g_hb[i];
                    g_hb[i] = (g / (1.0f + js_expf(-g))) * g_hb2[i];
                }
            } else {
                uint64_t zeros = 0;
                if (L->w3.qt == QUANT_T158) build_lut(g_xb, d, g_lut);
                for (int32_t r = 0; r < c->d_ff; r++) {
                    float g = g_hb[r];
                    if (g <= 0.0f) { g_hb[r] = 0.0f; zeros++; }
                    else g_hb[r] = (g * g) * gemv_row(&L->w3, g_xb, g_lut, r);
                }
                if (rep == 0) {
                    g_ffn_zero += zeros;
                    g_ffn_total += (uint64_t)c->d_ff;
                }
            }
        }
        dt = (js_now_ms() - t0) * inv_reps; out_cats[6] += dt; layer_ms += dt;

        if (c->use_subln) {
            copyf(sub_save, g_hb, (size_t)c->d_ff);
            t0 = js_now_ms();
            for (int32_t rep = 0; rep < reps; rep++) rmsnorm(g_hb, sub_save, L->rms_sub_ffn, c->d_ff, c->rms_eps);
            dt = (js_now_ms() - t0) * inv_reps; out_cats[1] += dt; layer_ms += dt;
        }
        t0 = js_now_ms();
        for (int32_t rep = 0; rep < reps; rep++) {
            gemv(&L->w2, g_hb, g_xb);
            for (int32_t i = 0; i < d; i++) g_x[i] = x_save[i] + g_xb[i];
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
            best = 0;
            float bv = g_logits[0];
            for (int32_t i = 1; i < c->vocab_size; i++) if (g_logits[i] > bv) { bv = g_logits[i]; best = i; }
        }
        out_cats[9] += (js_now_ms() - t0) * inv_reps;
        return best;
    }
    return 0;
}
