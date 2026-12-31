#ifndef SIL_TRAIN_EMBEDDER_OPS_H
#define SIL_TRAIN_EMBEDDER_OPS_H

/* Exact forward (with activation cache) and analytical backward pass for the
 * bidirectional SilEmbModel (RMSNorm + RoPE + QK-Norm + full non-causal MHA
 * + SwiGLU + final RMSNorm + mean-pool + L2 norm). Zero external deps. */

#include "runtime/rag_embed.h"

typedef struct {
    int      T, L, d, ff, nh, hd;
    float    norm_u;
    int32_t* toks;     /* [T] */
    float*   x_in;     /* [L, T, d] */
    float*   nx1;      /* [L, T, d] */
    float*   q_raw;    /* [L, T, d] post-rope, pre-qknorm */
    float*   k_raw;    /* [L, T, d] post-rope, pre-qknorm */
    float*   q;        /* [L, T, d] post-qknorm */
    float*   k;        /* [L, T, d] post-qknorm */
    float*   v;        /* [L, T, d] */
    float*   attn_p;   /* [L, nh, T, T] */
    float*   ao;       /* [L, T, d] */
    float*   x_mid;    /* [L, T, d] */
    float*   nx2;      /* [L, T, d] */
    float*   g1;       /* [L, T, ff] */
    float*   g3;       /* [L, T, ff] */
    float*   glu;      /* [L, T, ff] */
    float*   x_out;    /* [T, d] */
    float*   u_raw;    /* [d] pre-L2 mean pool */
    float*   vec;      /* [d] L2-normalized output */
} SilEmbCache;

static inline void sil_emb_cache_free(SilEmbCache* c) {
    if (!c) return;
    free(c->toks); free(c->x_in); free(c->nx1);
    free(c->q_raw); free(c->k_raw); free(c->q); free(c->k); free(c->v);
    free(c->attn_p); free(c->ao); free(c->x_mid); free(c->nx2);
    free(c->g1); free(c->g3); free(c->glu); free(c->x_out);
    free(c->u_raw); free(c->vec);
    memset(c, 0, sizeof(*c));
}

static inline int sil_emb_cache_alloc(SilEmbCache* c, const SilEmbHeader* h, int T) {
    memset(c, 0, sizeof(*c));
    c->T = T; c->L = h->n_layers; c->d = h->d_model;
    c->ff = h->d_ff; c->nh = h->n_heads; c->hd = h->head_dim;
    size_t LTd = (size_t)c->L * (size_t)T * (size_t)c->d;
    size_t LTf = (size_t)c->L * (size_t)T * (size_t)c->ff;
    size_t LhTT = (size_t)c->L * (size_t)c->nh * (size_t)T * (size_t)T;
    size_t Td = (size_t)T * (size_t)c->d;
    c->toks   = (int32_t*)calloc((size_t)T, sizeof(int32_t));
    c->x_in   = (float*)calloc(LTd, sizeof(float));
    c->nx1    = (float*)calloc(LTd, sizeof(float));
    c->q_raw  = (float*)calloc(LTd, sizeof(float));
    c->k_raw  = (float*)calloc(LTd, sizeof(float));
    c->q      = (float*)calloc(LTd, sizeof(float));
    c->k      = (float*)calloc(LTd, sizeof(float));
    c->v      = (float*)calloc(LTd, sizeof(float));
    c->attn_p = (float*)calloc(LhTT, sizeof(float));
    c->ao     = (float*)calloc(LTd, sizeof(float));
    c->x_mid  = (float*)calloc(LTd, sizeof(float));
    c->nx2    = (float*)calloc(LTd, sizeof(float));
    c->g1     = (float*)calloc(LTf, sizeof(float));
    c->g3     = (float*)calloc(LTf, sizeof(float));
    c->glu    = (float*)calloc(LTf, sizeof(float));
    c->x_out  = (float*)calloc(Td, sizeof(float));
    c->u_raw  = (float*)calloc((size_t)c->d, sizeof(float));
    c->vec    = (float*)calloc((size_t)c->d, sizeof(float));
    if (!c->toks || !c->x_in || !c->nx1 || !c->q_raw || !c->k_raw || !c->q || !c->k ||
        !c->v || !c->attn_p || !c->ao || !c->x_mid || !c->nx2 || !c->g1 || !c->g3 ||
        !c->glu || !c->x_out || !c->u_raw || !c->vec) {
        sil_emb_cache_free(c);
        return -1;
    }
    return 0;
}

static inline void sil_emb_rmsnorm_bwd(const float* x, const float* w, const float* dy,
                                       int d, float eps, float* dx, float* dw) {
    float ss = 0.0f, dot = 0.0f;
    for (int i = 0; i < d; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)d + eps);
    for (int i = 0; i < d; i++) {
        float wi = w ? w[i] : 1.0f;
        if (dw) dw[i] += dy[i] * (x[i] * inv);
        dot += (dy[i] * wi) * x[i];
    }
    float coeff = (inv * inv / (float)d) * dot;
    for (int i = 0; i < d; i++) {
        float wi = w ? w[i] : 1.0f;
        dx[i] += inv * (dy[i] * wi - x[i] * coeff);
    }
}

static inline void sil_emb_rope_bwd_tab(float* dv, int nh, int hd, int pos,
                                        const float* cos_t, const float* sin_t) {
    int half = hd >> 1;
    const float* cp = cos_t + (size_t)pos * (size_t)half;
    const float* sp = sin_t + (size_t)pos * (size_t)half;
    for (int h = 0; h < nh; h++) {
        float* vh = dv + (size_t)h * (size_t)hd;
        for (int i = 0; i < half; i++) {
            float cs = cp[i], sn = sp[i];
            float r0 = vh[i], r1 = vh[i + half];
            vh[i] = r0 * cs + r1 * sn;
            vh[i + half] = -r0 * sn + r1 * cs;
        }
    }
}

static inline void sil_emb_rope_bwd(float* dv, int nh, int hd, int pos, float theta) {
    int half = hd >> 1;
    for (int h = 0; h < nh; h++) {
        float* vh = dv + (size_t)h * (size_t)hd;
        for (int i = 0; i < half; i++) {
            float ang = (float)pos * powf(theta, -2.0f * (float)i / (float)hd);
            float cs = cosf(ang), sn = sinf(ang);
            float r0 = vh[i], r1 = vh[i + half];
            vh[i] = r0 * cs + r1 * sn;
            vh[i + half] = -r0 * sn + r1 * cs;
        }
    }
}

static inline void sil_emb_matvec_bwd(const float* w, const float* x, const float* dy,
                                      int rows, int cols, float* dw, float* dx) {
    for (int r = 0; r < rows; r++) {
        float dr = dy[r];
        if (dr == 0.0f) continue;
        const float* wr = w + (size_t)r * (size_t)cols;
        float* dwr = dw + (size_t)r * (size_t)cols;
        int c = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
        __m256 vdr = _mm256_set1_ps(dr);
        for (; c + 8 <= cols; c += 8) {
            _mm256_storeu_ps(dwr + c, _mm256_fmadd_ps(vdr, _mm256_loadu_ps(x + c), _mm256_loadu_ps(dwr + c)));
            _mm256_storeu_ps(dx + c, _mm256_fmadd_ps(vdr, _mm256_loadu_ps(wr + c), _mm256_loadu_ps(dx + c)));
        }
#endif
        for (; c < cols; c++) {
            dwr[c] += dr * x[c];
            dx[c] += dr * wr[c];
        }
    }
}

static inline int sil_emb_fwd_cache(const SilEmbModel* m, const int32_t* toks, int n_tok,
                                    SilEmbCache* c) {
    const SilEmbHeader* h = &m->hdr;
    int T = (n_tok > h->max_seq) ? h->max_seq : n_tok;
    if (T <= 0) return -1;
    if (sil_emb_cache_alloc(c, h, T) != 0) return -1;
    int L = h->n_layers, d = h->d_model, ff = h->d_ff, nh = h->n_heads, hd = h->head_dim, V = h->vocab_size;
    float inv_sqrt = 1.0f / sqrtf((float)hd);
    float* tmp = (float*)calloc((size_t)d, sizeof(float));
    if (!tmp) { sil_emb_cache_free(c); return -1; }

    for (int t = 0; t < T; t++) {
        int32_t tid = (toks[t] >= 0 && toks[t] < V) ? toks[t] : 0;
        c->toks[t] = tid;
        memcpy(c->x_in + (size_t)t * (size_t)d, m->tok_emb + (size_t)tid * (size_t)d, (size_t)d * sizeof(float));
    }
    for (int l = 0; l < L; l++) {
        float* xl = c->x_in + (size_t)l * (size_t)T * (size_t)d;
        float* n1l = c->nx1 + (size_t)l * (size_t)T * (size_t)d;
        float* qrl = c->q_raw + (size_t)l * (size_t)T * (size_t)d;
        float* krl = c->k_raw + (size_t)l * (size_t)T * (size_t)d;
        float* ql = c->q + (size_t)l * (size_t)T * (size_t)d;
        float* kl = c->k + (size_t)l * (size_t)T * (size_t)d;
        float* vl = c->v + (size_t)l * (size_t)T * (size_t)d;
        float* aol = c->ao + (size_t)l * (size_t)T * (size_t)d;
        float* xml = c->x_mid + (size_t)l * (size_t)T * (size_t)d;
        float* n2l = c->nx2 + (size_t)l * (size_t)T * (size_t)d;
        float* g1l = c->g1 + (size_t)l * (size_t)T * (size_t)ff;
        float* g3l = c->g3 + (size_t)l * (size_t)T * (size_t)ff;
        float* glul = c->glu + (size_t)l * (size_t)T * (size_t)ff;
        float* x_nxt = (l + 1 < L) ? (c->x_in + (size_t)(l + 1) * (size_t)T * (size_t)d) : c->x_out;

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
            float* xt = xl + (size_t)t * (size_t)d;
            float* nt = n1l + (size_t)t * (size_t)d;
            float* qrt = qrl + (size_t)t * (size_t)d;
            float* krt = krl + (size_t)t * (size_t)d;
            float* qt = ql + (size_t)t * (size_t)d;
            float* kt = kl + (size_t)t * (size_t)d;
            float* vt = vl + (size_t)t * (size_t)d;
            sil_emb_rmsnorm(xt, ln1, d, h->rms_eps, nt);
            sil_emb_matvec(wq, nt, d, d, qrt);
            sil_emb_matvec(wk, nt, d, d, krt);
            sil_emb_matvec(wv, nt, d, d, vt);
            if (m->rope_cos && m->rope_sin) {
                sil_emb_rope_tab(qrt, nh, hd, t, m->rope_cos, m->rope_sin);
                sil_emb_rope_tab(krt, nh, hd, t, m->rope_cos, m->rope_sin);
            } else {
                sil_emb_rope(qrt, nh, hd, t, h->rope_theta);
                sil_emb_rope(krt, nh, hd, t, h->rope_theta);
            }
            if (h->flags & 1u) {
                for (int hi = 0; hi < nh; hi++) {
                    sil_emb_rmsnorm(qrt + (size_t)hi * (size_t)hd, NULL, hd, h->rms_eps, qt + (size_t)hi * (size_t)hd);
                    sil_emb_rmsnorm(krt + (size_t)hi * (size_t)hd, NULL, hd, h->rms_eps, kt + (size_t)hi * (size_t)hd);
                }
            } else {
                memcpy(qt, qrt, (size_t)d * sizeof(float));
                memcpy(kt, krt, (size_t)d * sizeof(float));
            }
        }
        for (int t = 0; t < T; t++) {
            float* at = aol + (size_t)t * (size_t)d;
            for (int hi = 0; hi < nh; hi++) {
                const float* qh = ql + (size_t)t * (size_t)d + (size_t)hi * (size_t)hd;
                float* pr = c->attn_p + (((size_t)l * (size_t)nh + (size_t)hi) * (size_t)T + (size_t)t) * (size_t)T;
                float mx = -1e30f;
                for (int j = 0; j < T; j++) {
                    const float* kh = kl + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    float dot = 0.0f;
                    int i = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
                    __m256 vd = _mm256_setzero_ps();
                    for (; i + 8 <= hd; i += 8)
                        vd = _mm256_fmadd_ps(_mm256_loadu_ps(qh + i), _mm256_loadu_ps(kh + i), vd);
                    dot = sil_emb_hsum256(vd);
#endif
                    for (; i < hd; i++) dot += qh[i] * kh[i];
                    pr[j] = dot * inv_sqrt;
                    if (pr[j] > mx) mx = pr[j];
                }
                float se = 0.0f;
                for (int j = 0; j < T; j++) { pr[j] = expf(pr[j] - mx); se += pr[j]; }
                float inv_se = (se > 0.0f) ? (1.0f / se) : 0.0f;
                for (int j = 0; j < T; j++) pr[j] *= inv_se;
                float* ah = at + (size_t)hi * (size_t)hd;
                for (int i = 0; i < hd; i++) ah[i] = 0.0f;
                for (int j = 0; j < T; j++) {
                    const float* vh = vl + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    float w = pr[j];
                    int i = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
                    __m256 vw = _mm256_set1_ps(w);
                    for (; i + 8 <= hd; i += 8)
                        _mm256_storeu_ps(ah + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + i), _mm256_loadu_ps(ah + i)));
#endif
                    for (; i < hd; i++) ah[i] += w * vh[i];
                }
            }
            sil_emb_matvec(wo, at, d, d, tmp);
            const float* xt = xl + (size_t)t * (size_t)d;
            float* xmt = xml + (size_t)t * (size_t)d;
            for (int i = 0; i < d; i++) xmt[i] = xt[i] + tmp[i];
            float* n2t = n2l + (size_t)t * (size_t)d;
            float* g1t = g1l + (size_t)t * (size_t)ff;
            float* g3t = g3l + (size_t)t * (size_t)ff;
            float* glt = glul + (size_t)t * (size_t)ff;
            sil_emb_rmsnorm(xmt, ln2, d, h->rms_eps, n2t);
            sil_emb_matvec(w1, n2t, ff, d, g1t);
            sil_emb_matvec(w3, n2t, ff, d, g3t);
            for (int i = 0; i < ff; i++) glt[i] = (g1t[i] / (1.0f + expf(-g1t[i]))) * g3t[i];
            sil_emb_matvec(w2, glt, d, ff, tmp);
            float* xnt = x_nxt + (size_t)t * (size_t)d;
            for (int i = 0; i < d; i++) xnt[i] = xmt[i] + tmp[i];
        }
    }
    for (int i = 0; i < d; i++) c->u_raw[i] = 0.0f;
    for (int t = 0; t < T; t++) {
        sil_emb_rmsnorm(c->x_out + (size_t)t * (size_t)d, m->ln_f, d, h->rms_eps, tmp);
        for (int i = 0; i < d; i++) c->u_raw[i] += tmp[i];
    }
    float ss = 0.0f;
    for (int i = 0; i < d; i++) { c->u_raw[i] /= (float)T; ss += c->u_raw[i] * c->u_raw[i]; }
    c->norm_u = sqrtf(ss);
    float inv_n = (c->norm_u > 1e-12f) ? (1.0f / c->norm_u) : 0.0f;
    for (int i = 0; i < d; i++) c->vec[i] = c->u_raw[i] * inv_n;
    free(tmp);
    return 0;
}

static inline void sil_emb_bwd_cache(const SilEmbModel* m, SilEmbCache* c,
                                     const float* d_vec, SilEmbModel* g) {
    const SilEmbHeader* h = &m->hdr;
    int T = c->T, L = c->L, d = c->d, ff = c->ff, nh = c->nh, hd = c->hd;
    float inv_sqrt = 1.0f / sqrtf((float)hd);
    float* du = (float*)calloc((size_t)d, sizeof(float));
    float* dx = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* dx_prev = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* dq = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* dk = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* dv = (float*)calloc((size_t)T * (size_t)d, sizeof(float));
    float* dqr = (float*)calloc((size_t)d, sizeof(float));
    float* dkr = (float*)calloc((size_t)d, sizeof(float));
    float* dnx = (float*)calloc((size_t)d, sizeof(float));
    float* dao = (float*)calloc((size_t)d, sizeof(float));
    float* dglu = (float*)calloc((size_t)ff, sizeof(float));
    float* dg1 = (float*)calloc((size_t)ff, sizeof(float));
    float* dg3 = (float*)calloc((size_t)ff, sizeof(float));
    float* dp = (float*)calloc((size_t)T, sizeof(float));
    float* dsc = (float*)calloc((size_t)T, sizeof(float));
    if (!du || !dx || !dx_prev || !dq || !dk || !dv || !dqr || !dkr || !dnx || !dao || !dglu || !dg1 || !dg3 || !dp || !dsc) {
        free(du); free(dx); free(dx_prev); free(dq); free(dk); free(dv);
        free(dqr); free(dkr); free(dnx); free(dao); free(dglu); free(dg1); free(dg3); free(dp); free(dsc);
        return;
    }
    /* L2-normalize backward: du = (d_vec - vec * dot(vec, d_vec)) / norm_u */
    float vd = 0.0f;
    for (int i = 0; i < d; i++) vd += c->vec[i] * d_vec[i];
    float inv_n = (c->norm_u > 1e-12f) ? (1.0f / (c->norm_u * (float)T)) : 0.0f;
    for (int i = 0; i < d; i++) du[i] = (d_vec[i] - c->vec[i] * vd) * inv_n;
    for (int t = 0; t < T; t++) {
        sil_emb_rmsnorm_bwd(c->x_out + (size_t)t * (size_t)d, m->ln_f, du, d, h->rms_eps,
                            dx + (size_t)t * (size_t)d, g->ln_f);
    }
    for (int l = L - 1; l >= 0; l--) {
        const float* xl = c->x_in + (size_t)l * (size_t)T * (size_t)d;
        const float* n1l = c->nx1 + (size_t)l * (size_t)T * (size_t)d;
        const float* qrl = c->q_raw + (size_t)l * (size_t)T * (size_t)d;
        const float* krl = c->k_raw + (size_t)l * (size_t)T * (size_t)d;
        const float* ql = c->q + (size_t)l * (size_t)T * (size_t)d;
        const float* kl = c->k + (size_t)l * (size_t)T * (size_t)d;
        const float* vl = c->v + (size_t)l * (size_t)T * (size_t)d;
        const float* aol = c->ao + (size_t)l * (size_t)T * (size_t)d;
        const float* xml = c->x_mid + (size_t)l * (size_t)T * (size_t)d;
        const float* n2l = c->nx2 + (size_t)l * (size_t)T * (size_t)d;
        const float* g1l = c->g1 + (size_t)l * (size_t)T * (size_t)ff;
        const float* g3l = c->g3 + (size_t)l * (size_t)T * (size_t)ff;
        const float* glul = c->glu + (size_t)l * (size_t)T * (size_t)ff;

        const float* ln1 = m->ln1 + (size_t)l * (size_t)d;
        const float* wq = m->wq + (size_t)l * (size_t)d * (size_t)d;
        const float* wk = m->wk + (size_t)l * (size_t)d * (size_t)d;
        const float* wv = m->wv + (size_t)l * (size_t)d * (size_t)d;
        const float* wo = m->wo + (size_t)l * (size_t)d * (size_t)d;
        const float* ln2 = m->ln2 + (size_t)l * (size_t)d;
        const float* w1 = m->w1 + (size_t)l * (size_t)ff * (size_t)d;
        const float* w3 = m->w3 + (size_t)l * (size_t)ff * (size_t)d;
        const float* w2 = m->w2 + (size_t)l * (size_t)d * (size_t)ff;

        float* gln1 = g->ln1 + (size_t)l * (size_t)d;
        float* gwq = g->wq + (size_t)l * (size_t)d * (size_t)d;
        float* gwk = g->wk + (size_t)l * (size_t)d * (size_t)d;
        float* gwv = g->wv + (size_t)l * (size_t)d * (size_t)d;
        float* gwo = g->wo + (size_t)l * (size_t)d * (size_t)d;
        float* gln2 = g->ln2 + (size_t)l * (size_t)d;
        float* gw1 = g->w1 + (size_t)l * (size_t)ff * (size_t)d;
        float* gw3 = g->w3 + (size_t)l * (size_t)ff * (size_t)d;
        float* gw2 = g->w2 + (size_t)l * (size_t)d * (size_t)ff;

        memset(dx_prev, 0, (size_t)T * (size_t)d * sizeof(float));
        memset(dq, 0, (size_t)T * (size_t)d * sizeof(float));
        memset(dk, 0, (size_t)T * (size_t)d * sizeof(float));
        memset(dv, 0, (size_t)T * (size_t)d * sizeof(float));

        for (int t = 0; t < T; t++) {
            const float* dxt = dx + (size_t)t * (size_t)d;
            memset(dglu, 0, (size_t)ff * sizeof(float));
            sil_emb_matvec_bwd(w2, glul + (size_t)t * (size_t)ff, dxt, d, ff, gw2, dglu);
            const float* g1t = g1l + (size_t)t * (size_t)ff;
            const float* g3t = g3l + (size_t)t * (size_t)ff;
            for (int i = 0; i < ff; i++) {
                float sg = 1.0f / (1.0f + expf(-g1t[i]));
                dg3[i] = dglu[i] * (g1t[i] * sg);
                dg1[i] = dglu[i] * g3t[i] * sg * (1.0f + g1t[i] * (1.0f - sg));
            }
            memset(dnx, 0, (size_t)d * sizeof(float));
            sil_emb_matvec_bwd(w1, n2l + (size_t)t * (size_t)d, dg1, ff, d, gw1, dnx);
            sil_emb_matvec_bwd(w3, n2l + (size_t)t * (size_t)d, dg3, ff, d, gw3, dnx);
            float* dxmt = dx_prev + (size_t)t * (size_t)d;
            memcpy(dxmt, dxt, (size_t)d * sizeof(float));
            sil_emb_rmsnorm_bwd(xml + (size_t)t * (size_t)d, ln2, dnx, d, h->rms_eps, dxmt, gln2);

            memset(dao, 0, (size_t)d * sizeof(float));
            sil_emb_matvec_bwd(wo, aol + (size_t)t * (size_t)d, dxmt, d, d, gwo, dao);
            for (int hi = 0; hi < nh; hi++) {
                const float* ah = dao + (size_t)hi * (size_t)hd;
                const float* pr = c->attn_p + (((size_t)l * (size_t)nh + (size_t)hi) * (size_t)T + (size_t)t) * (size_t)T;
                float dot_p = 0.0f;
                for (int j = 0; j < T; j++) {
                    const float* vh = vl + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    float* dvh = dv + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    float pj = pr[j], s = 0.0f;
                    int i = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
                    __m256 vs = _mm256_setzero_ps(), vpj = _mm256_set1_ps(pj);
                    for (; i + 8 <= hd; i += 8) {
                        __m256 vah = _mm256_loadu_ps(ah + i);
                        vs = _mm256_fmadd_ps(vah, _mm256_loadu_ps(vh + i), vs);
                        _mm256_storeu_ps(dvh + i, _mm256_fmadd_ps(vpj, vah, _mm256_loadu_ps(dvh + i)));
                    }
                    s = sil_emb_hsum256(vs);
#endif
                    for (; i < hd; i++) { s += ah[i] * vh[i]; dvh[i] += pj * ah[i]; }
                    dp[j] = s; dot_p += pj * s;
                }
                float* dqh = dq + (size_t)t * (size_t)d + (size_t)hi * (size_t)hd;
                const float* qh = ql + (size_t)t * (size_t)d + (size_t)hi * (size_t)hd;
                for (int j = 0; j < T; j++) {
                    float ds = pr[j] * (dp[j] - dot_p) * inv_sqrt;
                    const float* kh = kl + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    float* dkh = dk + (size_t)j * (size_t)d + (size_t)hi * (size_t)hd;
                    int i = 0;
#if defined(__AVX2__) && !defined(SIL_NO_X86_SIMD)
                    __m256 vds = _mm256_set1_ps(ds);
                    for (; i + 8 <= hd; i += 8) {
                        _mm256_storeu_ps(dqh + i, _mm256_fmadd_ps(vds, _mm256_loadu_ps(kh + i), _mm256_loadu_ps(dqh + i)));
                        _mm256_storeu_ps(dkh + i, _mm256_fmadd_ps(vds, _mm256_loadu_ps(qh + i), _mm256_loadu_ps(dkh + i)));
                    }
#endif
                    for (; i < hd; i++) { dqh[i] += ds * kh[i]; dkh[i] += ds * qh[i]; }
                }
            }
        }
        for (int t = 0; t < T; t++) {
            float* dqt = dq + (size_t)t * (size_t)d;
            float* dkt = dk + (size_t)t * (size_t)d;
            if (h->flags & 1u) {
                memset(dqr, 0, (size_t)d * sizeof(float));
                memset(dkr, 0, (size_t)d * sizeof(float));
                for (int hi = 0; hi < nh; hi++) {
                    sil_emb_rmsnorm_bwd(qrl + (size_t)t * (size_t)d + (size_t)hi * (size_t)hd, NULL,
                                        dqt + (size_t)hi * (size_t)hd, hd, h->rms_eps,
                                        dqr + (size_t)hi * (size_t)hd, NULL);
                    sil_emb_rmsnorm_bwd(krl + (size_t)t * (size_t)d + (size_t)hi * (size_t)hd, NULL,
                                        dkt + (size_t)hi * (size_t)hd, hd, h->rms_eps,
                                        dkr + (size_t)hi * (size_t)hd, NULL);
                }
            } else {
                memcpy(dqr, dqt, (size_t)d * sizeof(float));
                memcpy(dkr, dkt, (size_t)d * sizeof(float));
            }
            if (m->rope_cos && m->rope_sin) {
                sil_emb_rope_bwd_tab(dqr, nh, hd, t, m->rope_cos, m->rope_sin);
                sil_emb_rope_bwd_tab(dkr, nh, hd, t, m->rope_cos, m->rope_sin);
            } else {
                sil_emb_rope_bwd(dqr, nh, hd, t, h->rope_theta);
                sil_emb_rope_bwd(dkr, nh, hd, t, h->rope_theta);
            }
            memset(dnx, 0, (size_t)d * sizeof(float));
            const float* nt = n1l + (size_t)t * (size_t)d;
            sil_emb_matvec_bwd(wq, nt, dqr, d, d, gwq, dnx);
            sil_emb_matvec_bwd(wk, nt, dkr, d, d, gwk, dnx);
            sil_emb_matvec_bwd(wv, nt, dv + (size_t)t * (size_t)d, d, d, gwv, dnx);
            float* out_dx = dx_prev + (size_t)t * (size_t)d;
            sil_emb_rmsnorm_bwd(xl + (size_t)t * (size_t)d, ln1, dnx, d, h->rms_eps, out_dx, gln1);
        }
        memcpy(dx, dx_prev, (size_t)T * (size_t)d * sizeof(float));
    }
    if (g->tok_emb) {
        for (int t = 0; t < T; t++) {
            float* dte = g->tok_emb + (size_t)c->toks[t] * (size_t)d;
            const float* dxt = dx + (size_t)t * (size_t)d;
            for (int i = 0; i < d; i++) dte[i] += dxt[i];
        }
    } else {
        memcpy(c->x_out, dx, (size_t)T * (size_t)d * sizeof(float));
    }
    free(du); free(dx); free(dx_prev); free(dq); free(dk); free(dv);
    free(dqr); free(dkr); free(dnx); free(dao); free(dglu); free(dg1); free(dg3); free(dp); free(dsc);
}

#endif
