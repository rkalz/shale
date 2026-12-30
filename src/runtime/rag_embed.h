#ifndef SIL_RAG_EMBED_H
#define SIL_RAG_EMBED_H

/* Header-only pure ISO C99 bidirectional Transformer embedder (.silemb v1)
 * for Shale-native Hybrid BM25F + Binary/Int8 Dense Retrieval (SILRAG v2).
 * Zero external dependencies and zero extra .c link units. */

#include "core/bpe.h"
#include "runtime/rag.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
#include <immintrin.h>
#endif

#define SIL_EMB_MAGIC   0x424D4553u /* "SEMB" */
#define SIL_EMB_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t  n_layers;
    int32_t  d_model;
    int32_t  n_heads;
    int32_t  head_dim;
    int32_t  d_ff;
    int32_t  vocab_size;
    int32_t  max_seq;
    uint32_t flags;       /* bit0: qknorm */
    float    rope_theta;
    float    rms_eps;
    uint32_t reserved[4];
} SilEmbHeader; /* 64 bytes */

typedef struct {
    SilEmbHeader hdr;
    float* tok_emb;   /* [V, d] */
    float* ln1;       /* [L, d] */
    float* wq;        /* [L, d, d] */
    float* wk;        /* [L, d, d] */
    float* wv;        /* [L, d, d] */
    float* wo;        /* [L, d, d] */
    float* ln2;       /* [L, d] */
    float* w1;        /* [L, d_ff, d] */
    float* w3;        /* [L, d_ff, d] */
    float* w2;        /* [L, d, d_ff] */
    float* ln_f;      /* [d] */
    float* rope_cos;  /* [max_seq, head_dim/2] precomputed */
    float* rope_sin;  /* [max_seq, head_dim/2] precomputed */
} SilEmbModel;

static inline size_t sil_emb_layer_floats(const SilEmbHeader* h, int* out_d, int* out_ff) {
    *out_d = h->d_model;
    *out_ff = h->d_ff;
    size_t d = (size_t)h->d_model;
    size_t ff = (size_t)h->d_ff;
    return d + 4u * d * d + d + 3u * ff * d;
}

static inline void sil_emb_free(SilEmbModel* m) {
    if (!m) return;
    free(m->tok_emb);
    free(m->ln1); free(m->wq); free(m->wk); free(m->wv); free(m->wo);
    free(m->ln2); free(m->w1); free(m->w3); free(m->w2); free(m->ln_f);
    free(m->rope_cos); free(m->rope_sin);
    free(m);
}

static inline int sil_emb_init_rope_tables(SilEmbModel* m) {
    const SilEmbHeader* h = &m->hdr;
    int half = h->head_dim >> 1;
    if (half <= 0 || h->max_seq <= 0) return 0;
    size_t n = (size_t)h->max_seq * (size_t)half;
    free(m->rope_cos); free(m->rope_sin);
    m->rope_cos = (float*)malloc(n * sizeof(float));
    m->rope_sin = (float*)malloc(n * sizeof(float));
    if (!m->rope_cos || !m->rope_sin) {
        free(m->rope_cos); free(m->rope_sin); m->rope_cos = NULL; m->rope_sin = NULL;
        return -1;
    }
    float theta = (h->rope_theta > 0.0f) ? h->rope_theta : 10000.0f;
    for (int i = 0; i < half; i++) {
        float freq = powf(theta, -2.0f * (float)i / (float)h->head_dim);
        for (int p = 0; p < h->max_seq; p++) {
            float ang = (float)p * freq;
            m->rope_cos[(size_t)p * (size_t)half + (size_t)i] = cosf(ang);
            m->rope_sin[(size_t)p * (size_t)half + (size_t)i] = sinf(ang);
        }
    }
    return 0;
}

static inline int sil_emb_alloc_weights(SilEmbModel* m) {
    const SilEmbHeader* h = &m->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff, V = (size_t)h->vocab_size;
    m->tok_emb = (float*)calloc(V * d, sizeof(float));
    m->ln1 = (float*)calloc(L * d, sizeof(float)); m->ln2 = (float*)calloc(L * d, sizeof(float));
    m->wq = (float*)calloc(L * d * d, sizeof(float)); m->wk = (float*)calloc(L * d * d, sizeof(float));
    m->wv = (float*)calloc(L * d * d, sizeof(float)); m->wo = (float*)calloc(L * d * d, sizeof(float));
    m->w1 = (float*)calloc(L * ff * d, sizeof(float)); m->w3 = (float*)calloc(L * ff * d, sizeof(float));
    m->w2 = (float*)calloc(L * d * ff, sizeof(float)); m->ln_f = (float*)calloc(d, sizeof(float));
    if (!m->tok_emb || !m->ln1 || !m->wq || !m->wk || !m->wv || !m->wo ||
        !m->ln2 || !m->w1 || !m->w3 || !m->w2 || !m->ln_f) return -1;
    return sil_emb_init_rope_tables(m);
}

static inline float sil_emb_rng_f(uint32_t* st, float scale) {
    uint32_t x = *st;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x;
    return ((float)(x & 0xFFFFFFu) / (float)0x800000u - 1.0f) * scale;
}

static inline SilEmbModel* sil_emb_create_synthetic(int n_layers, int d_model, int n_heads,
                                                    int d_ff, int vocab_size, int max_seq,
                                                    uint32_t seed) {
    if (n_layers <= 0 || d_model <= 0 || n_heads <= 0 || (d_model % n_heads) != 0 ||
        d_ff <= 0 || vocab_size <= 0 || max_seq <= 0) return NULL;
    SilEmbModel* m = (SilEmbModel*)calloc(1, sizeof(SilEmbModel));
    if (!m) return NULL;
    m->hdr.magic = SIL_EMB_MAGIC;
    m->hdr.version = SIL_EMB_VERSION;
    m->hdr.n_layers = n_layers;
    m->hdr.d_model = d_model;
    m->hdr.n_heads = n_heads;
    m->hdr.head_dim = d_model / n_heads;
    m->hdr.d_ff = d_ff;
    m->hdr.vocab_size = vocab_size;
    m->hdr.max_seq = max_seq;
    m->hdr.flags = 1u; /* qknorm */
    m->hdr.rope_theta = 10000.0f;
    m->hdr.rms_eps = 1e-5f;
    if (sil_emb_alloc_weights(m) != 0) { sil_emb_free(m); return NULL; }
    uint32_t st = seed ? seed : 1337u;
    size_t L = (size_t)n_layers, d = (size_t)d_model, ff = (size_t)d_ff, V = (size_t)vocab_size;
    float sd = 1.0f / sqrtf((float)d), sff = 1.0f / sqrtf((float)ff);
    for (size_t i = 0; i < V * d; i++) m->tok_emb[i] = sil_emb_rng_f(&st, 0.25f);
    for (size_t i = 0; i < L * d; i++) { m->ln1[i] = 1.0f; m->ln2[i] = 1.0f; }
    for (size_t i = 0; i < d; i++) m->ln_f[i] = 1.0f;
    for (size_t i = 0; i < L * d * d; i++) {
        m->wq[i] = sil_emb_rng_f(&st, sd); m->wk[i] = sil_emb_rng_f(&st, sd);
        m->wv[i] = sil_emb_rng_f(&st, sd); m->wo[i] = sil_emb_rng_f(&st, sd);
    }
    for (size_t i = 0; i < L * ff * d; i++) {
        m->w1[i] = sil_emb_rng_f(&st, sd); m->w3[i] = sil_emb_rng_f(&st, sd);
        m->w2[i] = sil_emb_rng_f(&st, sff);
    }
    return m;
}

static inline int sil_emb_save(const SilEmbModel* m, const char* path) {
    if (!m || !path || !path[0] || sizeof(SilEmbHeader) != 64u) return -1;
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    const SilEmbHeader* h = &m->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff, V = (size_t)h->vocab_size;
    int err = (fwrite(h, 1, sizeof(*h), f) != sizeof(*h));
    if (!err) err |= (fwrite(m->tok_emb, sizeof(float), V * d, f) != V * d);
    for (size_t l = 0; !err && l < L; l++) {
        err |= (fwrite(m->ln1 + l * d, sizeof(float), d, f) != d);
        err |= (fwrite(m->wq + l * d * d, sizeof(float), d * d, f) != d * d) ||
               (fwrite(m->wk + l * d * d, sizeof(float), d * d, f) != d * d) ||
               (fwrite(m->wv + l * d * d, sizeof(float), d * d, f) != d * d) ||
               (fwrite(m->wo + l * d * d, sizeof(float), d * d, f) != d * d);
        err |= (fwrite(m->ln2 + l * d, sizeof(float), d, f) != d);
        err |= (fwrite(m->w1 + l * ff * d, sizeof(float), ff * d, f) != ff * d) ||
               (fwrite(m->w3 + l * ff * d, sizeof(float), ff * d, f) != ff * d) ||
               (fwrite(m->w2 + l * d * ff, sizeof(float), d * ff, f) != d * ff);
    }
    if (!err) err |= (fwrite(m->ln_f, sizeof(float), d, f) != d);
    err |= (fclose(f) != 0);
    return err ? -1 : 0;
}

static inline SilEmbModel* sil_emb_load(const char* path) {
    if (!path || !path[0] || sizeof(SilEmbHeader) != 64u) return NULL;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    SilEmbHeader h;
    if (fread(&h, 1, sizeof(h), f) != sizeof(h) ||
        h.magic != SIL_EMB_MAGIC || h.version != SIL_EMB_VERSION ||
        h.n_layers <= 0 || h.d_model <= 0 || h.n_heads <= 0 ||
        h.head_dim <= 0 || h.n_heads * h.head_dim != h.d_model ||
        h.d_ff <= 0 || h.vocab_size <= 0 || h.max_seq <= 0) {
        fclose(f); return NULL;
    }
    SilEmbModel* m = (SilEmbModel*)calloc(1, sizeof(SilEmbModel));
    if (!m) { fclose(f); return NULL; }
    m->hdr = h;
    if (sil_emb_alloc_weights(m) != 0) { sil_emb_free(m); fclose(f); return NULL; }
    size_t L = (size_t)h.n_layers, d = (size_t)h.d_model;
    size_t ff = (size_t)h.d_ff, V = (size_t)h.vocab_size;
    int err = (fread(m->tok_emb, sizeof(float), V * d, f) != V * d);
    for (size_t l = 0; !err && l < L; l++) {
        err |= (fread(m->ln1 + l * d, sizeof(float), d, f) != d);
        err |= (fread(m->wq + l * d * d, sizeof(float), d * d, f) != d * d);
        err |= (fread(m->wk + l * d * d, sizeof(float), d * d, f) != d * d);
        err |= (fread(m->wv + l * d * d, sizeof(float), d * d, f) != d * d);
        err |= (fread(m->wo + l * d * d, sizeof(float), d * d, f) != d * d);
        err |= (fread(m->ln2 + l * d, sizeof(float), d, f) != d);
        err |= (fread(m->w1 + l * ff * d, sizeof(float), ff * d, f) != ff * d);
        err |= (fread(m->w3 + l * ff * d, sizeof(float), ff * d, f) != ff * d);
        err |= (fread(m->w2 + l * d * ff, sizeof(float), d * ff, f) != d * ff);
    }
    if (!err) err |= (fread(m->ln_f, sizeof(float), d, f) != d);
    fclose(f);
    if (err) { sil_emb_free(m); return NULL; }
    return m;
}

static inline void sil_emb_rmsnorm(const float* x, const float* w, int d, float eps, float* y) {
    float ss = 0.0f;
    for (int i = 0; i < d; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)d + eps);
    for (int i = 0; i < d; i++) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
static inline float sil_emb_hsum256(__m256 v) {
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    return _mm_cvtss_f32(s4);
}
#endif

static inline void sil_emb_matvec(const float* w, const float* x, int rows, int cols, float* y) {
    int r = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
    for (; r + 4 <= rows; r += 4) {
        const float* w0 = w + (size_t)r * (size_t)cols, *w1 = w0 + cols, *w2 = w1 + cols, *w3 = w2 + cols;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m256 vx = _mm256_loadu_ps(x + c);
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), vx, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), vx, s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), vx, s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), vx, s3);
        }
        float a0 = sil_emb_hsum256(s0), a1 = sil_emb_hsum256(s1), a2 = sil_emb_hsum256(s2), a3 = sil_emb_hsum256(s3);
        for (; c < cols; c++) { float xc = x[c]; a0 += w0[c] * xc; a1 += w1[c] * xc; a2 += w2[c] * xc; a3 += w3[c] * xc; }
        y[r] = a0; y[r + 1] = a1; y[r + 2] = a2; y[r + 3] = a3;
    }
#endif
    for (; r < rows; r++) {
        const float* wr = w + (size_t)r * (size_t)cols;
        float acc = 0.0f;
        int c = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
        __m256 vsum = _mm256_setzero_ps();
        for (; c + 8 <= cols; c += 8)
            vsum = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), vsum);
        acc = sil_emb_hsum256(vsum);
#endif
        for (; c < cols; c++) acc += wr[c] * x[c];
        y[r] = acc;
    }
}

static inline void sil_emb_rope_tab(float* v, int n_heads, int hd, int pos,
                                    const float* cos_t, const float* sin_t) {
    int half = hd >> 1;
    const float* cp = cos_t + (size_t)pos * (size_t)half;
    const float* sp = sin_t + (size_t)pos * (size_t)half;
    for (int h = 0; h < n_heads; h++) {
        float* vh = v + (size_t)h * (size_t)hd;
        for (int i = 0; i < half; i++) {
            float cs = cp[i], sn = sp[i];
            float a = vh[i], b = vh[i + half];
            vh[i] = a * cs - b * sn;
            vh[i + half] = a * sn + b * cs;
        }
    }
}

static inline void sil_emb_rope(float* v, int n_heads, int hd, int pos, float theta) {
    int half = hd >> 1;
    for (int h = 0; h < n_heads; h++) {
        float* vh = v + (size_t)h * (size_t)hd;
        for (int i = 0; i < half; i++) {
            float freq = powf(theta, -2.0f * (float)i / (float)hd);
            float ang = (float)pos * freq;
            float cs = cosf(ang), sn = sinf(ang);
            float a = vh[i], b = vh[i + half];
            vh[i] = a * cs - b * sn;
            vh[i + half] = a * sn + b * cs;
        }
    }
}

/* Full bidirectional (non-causal) forward pass + mean-pool + L2 normalize. */
static inline int sil_emb_encode_tokens(const SilEmbModel* m, const int32_t* toks, int n_tok, float* out_vec) {
    if (!m || !toks || n_tok <= 0 || !out_vec) return -1;
    const SilEmbHeader* h = &m->hdr;
    int d = h->d_model, ff = h->d_ff, nh = h->n_heads, hd = h->head_dim, V = h->vocab_size;
    int T = (n_tok > h->max_seq) ? h->max_seq : n_tok;
    float* x = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* nx = (float*)calloc((size_t)d, sizeof(float));
    float* q = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* k = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* v = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* ao = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* sc = (float*)calloc((size_t)T, sizeof(float));
    float* g1 = (float*)calloc((size_t)ff, sizeof(float));
    float* g3 = (float*)calloc((size_t)ff, sizeof(float));
    if (!x || !nx || !q || !k || !v || !ao || !sc || !g1 || !g3) {
        free(x); free(nx); free(q); free(k); free(v); free(ao); free(sc); free(g1); free(g3);
        return -1;
    }
    for (int t = 0; t < T; t++) {
        int32_t tid = toks[t];
        if (tid < 0 || tid >= V) tid = 0;
        memcpy(x + (size_t)t * (size_t)d, m->tok_emb + (size_t)tid * (size_t)d, (size_t)d * sizeof(float));
    }
    float inv_sqrt = 1.0f / sqrtf((float)hd);
    for (int l = 0; l < h->n_layers; l++) {
        const float* ln1 = m->ln1 + (size_t)l * (size_t)d;
        const float* wq = m->wq + (size_t)l * (size_t)d * (size_t)d;
        const float* wk = m->wk + (size_t)l * (size_t)d * (size_t)d;
        const float* wv = m->wv + (size_t)l * (size_t)d * (size_t)d;
        const float* wo = m->wo + (size_t)l * (size_t)d * (size_t)d;
        const float* ln2 = m->ln2 + (size_t)l * (size_t)d;
        const float* w1 = m->w1 + (size_t)l * (size_t)ff * (size_t)d;
        const float* w3 = m->w3 + (size_t)l * (size_t)ff * (size_t)d;
        const float* w2 = m->w2 + (size_t)l * (size_t)d * (size_t)ff;
        for (int t = 0; t < T; t++) {
            sil_emb_rmsnorm(x + (size_t)t * (size_t)d, ln1, d, h->rms_eps, nx);
            float* qt = q + (size_t)t * (size_t)d;
            float* kt = k + (size_t)t * (size_t)d;
            float* vt = v + (size_t)t * (size_t)d;
            sil_emb_matvec(wq, nx, d, d, qt);
            sil_emb_matvec(wk, nx, d, d, kt);
            sil_emb_matvec(wv, nx, d, d, vt);
            if (m->rope_cos && m->rope_sin) {
                sil_emb_rope_tab(qt, nh, hd, t, m->rope_cos, m->rope_sin);
                sil_emb_rope_tab(kt, nh, hd, t, m->rope_cos, m->rope_sin);
            } else {
                sil_emb_rope(qt, nh, hd, t, h->rope_theta);
                sil_emb_rope(kt, nh, hd, t, h->rope_theta);
            }
            if (h->flags & 1u) {
                for (int hi = 0; hi < nh; hi++) {
                    sil_emb_rmsnorm(qt + (size_t)hi * (size_t)hd, NULL, hd, h->rms_eps, qt + (size_t)hi * (size_t)hd);
                    sil_emb_rmsnorm(kt + (size_t)hi * (size_t)hd, NULL, hd, h->rms_eps, kt + (size_t)hi * (size_t)hd);
                }
            }
        }
        /* Bidirectional attention: every query t attends to all keys j in [0, T) */
        for (int t = 0; t < T; t++) {
            float* at = ao + (size_t)t * (size_t)d;
            for (int hi = 0; hi < nh; hi++) {
                const float* qh = q + (size_t)t * (size_t)d + (size_t)hi * (size_t)hd;
                float mx = -1e30f;
                for (int j = 0; j < T; j++) {
                    const float* kh = k + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    float dot = 0.0f;
                    for (int i = 0; i < hd; i++) dot += qh[i] * kh[i];
                    sc[j] = dot * inv_sqrt;
                    if (sc[j] > mx) mx = sc[j];
                }
                float se = 0.0f;
                for (int j = 0; j < T; j++) { sc[j] = expf(sc[j] - mx); se += sc[j]; }
                float inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;
                float* ah = at + (size_t)hi * (size_t)hd;
                for (int i = 0; i < hd; i++) ah[i] = 0.0f;
                for (int j = 0; j < T; j++) {
                    float w = sc[j] * inv_se;
                    const float* vh = v + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    for (int i = 0; i < hd; i++) ah[i] += w * vh[i];
                }
            }
            sil_emb_matvec(wo, at, d, d, nx);
            float* xt = x + (size_t)t * (size_t)d;
            for (int i = 0; i < d; i++) xt[i] += nx[i];
            sil_emb_rmsnorm(xt, ln2, d, h->rms_eps, nx);
            sil_emb_matvec(w1, nx, ff, d, g1);
            sil_emb_matvec(w3, nx, ff, d, g3);
            for (int i = 0; i < ff; i++) g1[i] = (g1[i] / (1.0f + expf(-g1[i]))) * g3[i];
            sil_emb_matvec(w2, g1, d, ff, nx);
            for (int i = 0; i < d; i++) xt[i] += nx[i];
        }
    }
    for (int i = 0; i < d; i++) out_vec[i] = 0.0f;
    for (int t = 0; t < T; t++) {
        sil_emb_rmsnorm(x + (size_t)t * (size_t)d, m->ln_f, d, h->rms_eps, nx);
        for (int i = 0; i < d; i++) out_vec[i] += nx[i];
    }
    float ss = 0.0f;
    for (int i = 0; i < d; i++) { out_vec[i] /= (float)T; ss += out_vec[i] * out_vec[i]; }
    float inv_n = (ss > 1e-12f) ? (1.0f / sqrtf(ss)) : 0.0f;
    for (int i = 0; i < d; i++) out_vec[i] *= inv_n;
    free(x); free(nx); free(q); free(k); free(v); free(ao); free(sc); free(g1); free(g3);
    return 0;
}

static inline int sil_emb_encode_text(const SilEmbModel* m, const SilBpe* bpe, const char* text, float* out_vec) {
    if (!m || !bpe || !text || !out_vec) return -1;
    int cap = m->hdr.max_seq;
    int32_t* toks = (int32_t*)malloc((size_t)(cap + 16) * sizeof(int32_t));
    if (!toks) return -1;
    int n = bpe_encode(bpe, text, strlen(text), toks, cap);
    if (n <= 0) { toks[0] = 0; n = 1; }
    int rc = sil_emb_encode_tokens(m, toks, n, out_vec);
    free(toks);
    return rc;
}

static inline int sil_rag_query_auto(const SilRagIndex* idx, const SilEmbModel* emb, const SilBpe* bpe,
                                     const char* query, int top_k, char* out_buf, size_t out_cap) {
    if (!idx || !query || !out_buf || out_cap == 0u) return 0;
    if (emb && bpe && emb->hdr.d_model > 0 && emb->hdr.d_model <= 2048) {
        int dim = emb->hdr.d_model;
        float* qv = (float*)malloc((size_t)dim * sizeof(float));
        if (qv && sil_emb_encode_text(emb, bpe, query, qv) == 0) {
            int hits = sil_rag_query_hybrid(idx, query, qv, dim, top_k, out_buf, out_cap);
            free(qv);
            return hits;
        }
        free(qv);
    }
    return sil_rag_query(idx, query, top_k, out_buf, out_cap);
}

static inline int sil_emb_run_self_test(void) {
    printf("[SELF-TEST-RAG-EMBED] Running bidirectional .silemb v1 encoder checks...\n");
    int fail = 0;
    const char* pe = "shale_emb_test.silemb";
    const char* pr = "shale_emb_rag_v2.silrag";
    SilEmbModel* m = sil_emb_create_synthetic(2, 64, 4, 128, 256, 32, 42u);
    SilEmbModel* m2 = NULL;
    if (!m || sil_emb_save(m, pe) != 0 || (m2 = sil_emb_load(pe)) == NULL) {
        printf("  [FAIL] save/load .silemb\n");
        sil_emb_free(m); sil_emb_free(m2); remove(pe);
        return 1;
    }
    int32_t ta[4] = { 5, 11, 23, 41 };
    int32_t tb[4] = { 5, 11, 23, 99 };
    float va[64], va2[64], vb[64];
    sil_emb_encode_tokens(m, ta, 4, va);
    sil_emb_encode_tokens(m2, ta, 4, va2);
    sil_emb_encode_tokens(m2, tb, 4, vb);
    float rt_err = 0.0f, norm_sq = 0.0f, bi_diff = 0.0f;
    for (int i = 0; i < 64; i++) {
        float e = fabsf(va[i] - va2[i]);
        if (e > rt_err) rt_err = e;
        norm_sq += va[i] * va[i];
        bi_diff += fabsf(va[i] - vb[i]);
    }
    int ok_rt = (rt_err == 0.0f);
    int ok_nrm = (fabsf(sqrtf(norm_sq) - 1.0f) < 1e-5f);
    int ok_bi = (bi_diff > 1e-3f);
    printf("  [%s] .silemb save/load bit-exact | max_err=%.2e\n", ok_rt ? "PASS" : "FAIL", rt_err);
    printf("  [%s] unit L2 norm | norm=%.6f\n", ok_nrm ? "PASS" : "FAIL", sqrtf(norm_sq));
    printf("  [%s] bidirectional attention sensitive to suffix | l1_diff=%.4f\n", ok_bi ? "PASS" : "FAIL", bi_diff);
    if (!ok_rt || !ok_nrm || !ok_bi) fail = 1;

    const char* corp =
        "[Wiki | Target Alpha] Apollo seventeen landed in December nineteen seventy two.\n\n"
        "[Wiki | Noise Beta] Bicycles use gears, chains, and brake calipers.\n\n"
        "[Wiki | Noise Gamma] Oranges grow on evergreen citrus trees.\n\n"
        "[Wiki | Noise Delta] Quarks interact via the strong nuclear force.\n";
    SilRagIndex* mem = sil_rag_load_buffer(corp, strlen(corp));
    float dvecs[4 * 64];
    for (int d = 0; d < 4; d++) {
        int32_t dt[4] = { 10 + d * 7, 20 + d * 5, 30 + d * 3, 40 + d };
        sil_emb_encode_tokens(m2, dt, 4, dvecs + d * 64);
    }
    int ok_hy = 0;
    if (mem && sil_rag_save_v2(mem, pr, dvecs, 64, 1, 60u) == 0) {
        SilRagIndex* r2 = sil_rag_load(pr);
        int32_t qt[4] = { 10, 20, 30, 40 };
        float qv[64];
        char buf[512];
        sil_emb_encode_tokens(m2, qt, 4, qv);
        int hits = r2 ? sil_rag_query_hybrid(r2, "unrelated lunar phrase", qv, 64, 1, buf, sizeof(buf)) : 0;
        ok_hy = (hits >= 1 && strstr(buf, "Target Alpha") != NULL);
        sil_rag_free(r2);
    }
    sil_rag_free(mem);
    printf("  [%s] end-to-end .silemb -> SILRAG v2 hybrid rank #1\n", ok_hy ? "PASS" : "FAIL");
    if (!ok_hy) fail = 1;
    sil_emb_free(m); sil_emb_free(m2);
    remove(pe); remove(pr);
    printf("[SELF-TEST-RAG-EMBED] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

#endif
