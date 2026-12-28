/* Shale WASM bump allocator, global engine state, model loading, and memory exports. */
#include "wasm_internal.h"

/* ---------------- bump allocator over wasm linear memory ---------------- */
extern unsigned char __heap_base;
static uintptr_t g_heap_top = 0;
static uintptr_t g_heap_mark = 0;

void* wasm_bump(size_t n) {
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

/* ---------------- engine state ---------------- */
Cfg g_cfg;
const uint8_t* g_blob;
size_t g_blob_len;
const float* g_tok_emb;
const float* g_rms_final;
Mat g_head;
Layer* g_layers;

int g_first_layer; /* first layer resident + with KV allocated */
int g_last_layer;  /* one past last layer resident + with KV allocated */
int g_has_emb;     /* 1 if token_emb is resident in g_blob */
int g_has_head;    /* 1 if rms_final + lm_head are resident in g_blob */
float *g_x, *g_xb, *g_xb2, *g_hb, *g_hb2, *g_q, *g_k, *g_v, *g_v0, *g_att, *g_logits, *g_lut;
float *g_kc, *g_vc, *g_rcos, *g_rsin;
uint64_t g_ffn_zero, g_ffn_total;

/* SIMD128 & batched-prefill scratch */
uint8_t* g_t158_i16_lut;   /* [PREFILL_B][max_blocks * 1280] (lo/hi 16B swizzle pairs) */
float*   g_t158_act_sc;    /* [PREFILL_B][max_blocks] */
int16_t* g_q4_qxe;         /* [PREFILL_B][max_q4_blocks * 16] */
int16_t* g_q4_qxo;         /* [PREFILL_B][max_q4_blocks * 16] */
float*   g_q4_xsc;         /* [PREFILL_B][max_q4_blocks] */
int32_t* g_nz_idx;         /* [d_ff] active FFN indices */
float*   g_nz_val;         /* [d_ff] active FFN values */
#ifdef __wasm_simd128__
int32_t  g_w2_stride;      /* (d_model + 15) & ~15 */
#endif
int32_t  g_max_t158_blks;
int32_t  g_max_q4_blks;

/* Multi-token prefill batch buffers [PREFILL_B * dim] */
float *g_bx, *g_bxb, *g_bxb2, *g_bhb, *g_bhb2, *g_bq, *g_bk, *g_bv;

static int take_mat(Mat* m, size_t* cur, int32_t rows, int32_t cols, int32_t qt) {
    m->rows = rows; m->cols = cols; m->qt = qt;
    m->f32 = 0; m->qs = 0; m->sc = 0;
    wasm_zero(&m->pk, sizeof(m->pk));
    if (qt == QUANT_FP32) {
        m->pcols = cols;
        size_t n = (size_t)rows * cols * 4u;
        if (*cur + n > g_blob_len) return -1;
        m->f32 = (const float*)(g_blob + *cur);
        *cur += n;
    } else {
        size_t qb, sc;
        if (qt == QUANT_Q4_0) {
            m->pcols = (int32_t)wasm_align_up((size_t)cols, 32);
            qb = wasm_align_up((size_t)rows * (m->pcols / 2), 128);
            sc = wasm_align_up((size_t)rows * (m->pcols / 32), 64);
        } else if (qt == QUANT_T158) {
            m->pcols = ((cols + 79) / 80) * 80;
            qb = wasm_align_up((size_t)rows * (m->pcols / 5), 128);
            sc = wasm_align_up((size_t)rows, 64);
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
    uint8_t* dst = (uint8_t*)wasm_bump(qbytes);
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
    int8_t* wt = (int8_t*)wasm_bump(nbytes);
    if (!wt) return 0;
    wasm_zero(wt, nbytes);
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
EXPORT void* shale_alloc(uint32_t bytes) { return wasm_bump(bytes); }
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
        wasm_zero(&g_head, sizeof(g_head));
    }

    g_layers = (Layer*)wasm_bump(sizeof(Layer) * (size_t)g_cfg.n_layers);
    if (!g_layers) return -6;
    wasm_zero(g_layers, sizeof(Layer) * (size_t)g_cfg.n_layers);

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
    g_x   = (float*)wasm_bump((size_t)c->d_model * 4u);
    g_xb  = (float*)wasm_bump((size_t)c->d_model * 4u);
    g_xb2 = (float*)wasm_bump((size_t)qdim * 4u);
    g_hb  = (float*)wasm_bump((size_t)c->d_ff * 4u);
    g_hb2 = (float*)wasm_bump((size_t)c->d_ff * 4u);
    g_q   = (float*)wasm_bump((size_t)qdim * 4u);
    g_k   = (float*)wasm_bump((size_t)kvdim * 4u);
    g_v   = (float*)wasm_bump((size_t)kvdim * 4u);
    g_v0  = (float*)wasm_bump((size_t)kvdim * 4u);
    g_att = (float*)wasm_bump((size_t)c->n_heads * c->max_seq_len * 4u);
    g_logits = (float*)wasm_bump(g_has_head ? (size_t)c->vocab_size * 4u : 16u);

    int32_t mx = c->d_model;
    if (qdim > mx) mx = qdim;
    if (c->d_ff > mx) mx = c->d_ff;
    int32_t max_t158_pcols = ((mx + 79) / 80) * 80;
    int32_t max_q4_pcols = (int32_t)wasm_align_up((size_t)mx, 32);
    g_max_t158_blks = max_t158_pcols / 20;
    g_max_q4_blks = max_q4_pcols / 32;

    g_lut = (float*)wasm_bump((size_t)(max_t158_pcols / 5) * 256u * 4u);
    g_t158_i16_lut = (uint8_t*)wasm_bump((size_t)PREFILL_B * (size_t)g_max_t158_blks * 320u);
    g_t158_act_sc  = (float*)wasm_bump((size_t)PREFILL_B * (size_t)g_max_t158_blks * 4u);
    g_q4_qxe = (int16_t*)wasm_bump((size_t)PREFILL_B * (size_t)g_max_q4_blks * 16u * sizeof(int16_t));
    g_q4_qxo = (int16_t*)wasm_bump((size_t)PREFILL_B * (size_t)g_max_q4_blks * 16u * sizeof(int16_t));
    g_q4_xsc = (float*)wasm_bump((size_t)PREFILL_B * (size_t)g_max_q4_blks * sizeof(float));
    g_nz_idx = (int32_t*)wasm_bump((size_t)c->d_ff * sizeof(int32_t));
    g_nz_val = (float*)wasm_bump((size_t)c->d_ff * sizeof(float));

    g_bx   = (float*)wasm_bump((size_t)PREFILL_B * (size_t)c->d_model * 4u);
    g_bxb  = (float*)wasm_bump((size_t)PREFILL_B * (size_t)c->d_model * 4u);
    g_bxb2 = (float*)wasm_bump((size_t)PREFILL_B * (size_t)qdim * 4u);
    g_bhb  = (float*)wasm_bump((size_t)PREFILL_B * (size_t)c->d_ff * 4u);
    g_bhb2 = (float*)wasm_bump((size_t)PREFILL_B * (size_t)c->d_ff * 4u);
    g_bq   = (float*)wasm_bump((size_t)PREFILL_B * (size_t)qdim * 4u);
    g_bk   = (float*)wasm_bump((size_t)PREFILL_B * (size_t)kvdim * 4u);
    g_bv   = (float*)wasm_bump((size_t)PREFILL_B * (size_t)kvdim * 4u);

    size_t kv_n = (size_t)(last_layer - first_layer) * c->max_seq_len * kvdim;
    g_kc = (float*)wasm_bump(kv_n * 4u + 16u);
    g_vc = (float*)wasm_bump(kv_n * 4u + 16u);
    g_rcos = (float*)wasm_bump((size_t)c->max_seq_len * half * 4u);
    g_rsin = (float*)wasm_bump((size_t)c->max_seq_len * half * 4u);
    if (!g_x || !g_xb || !g_xb2 || !g_hb || !g_hb2 || !g_q || !g_k || !g_v || !g_v0 || !g_att ||
        !g_logits || !g_lut || !g_t158_i16_lut || !g_t158_act_sc || !g_q4_qxe || !g_q4_qxo ||
        !g_q4_xsc || !g_nz_idx || !g_nz_val || !g_bx || !g_bxb || !g_bxb2 || !g_bhb || !g_bhb2 ||
        !g_bq || !g_bk || !g_bv || !g_kc || !g_vc || !g_rcos || !g_rsin) return -1;

    if (g_heap_mark) { wasm_zero(g_kc, kv_n * 4u); wasm_zero(g_vc, kv_n * 4u); wasm_zero(g_v0, (size_t)kvdim * 4u); }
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
            int8_t* trits = (int8_t*)wasm_bump((size_t)max_t158_pcols);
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
                    wasm_zero(&g_head.pk, sizeof(g_head.pk));
                    for (int32_t l = first_layer; l < last_layer; l++) {
                        Layer* L = &g_layers[l];
                        wasm_zero(&L->wq.pk, sizeof(PackedT158)); wasm_zero(&L->wk.pk, sizeof(PackedT158));
                        wasm_zero(&L->wv.pk, sizeof(PackedT158)); wasm_zero(&L->wo.pk, sizeof(PackedT158));
                        wasm_zero(&L->w1.pk, sizeof(PackedT158)); wasm_zero(&L->w3.pk, sizeof(PackedT158));
                        wasm_zero(&L->w2.pk, sizeof(PackedT158)); L->w2_col = 0;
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
    wasm_zero(g_kc, n * 4u); wasm_zero(g_vc, n * 4u);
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
