#ifndef SIL_TRAIN_EMBEDDER_OPT_H
#define SIL_TRAIN_EMBEDDER_OPT_H

/* Multi-threaded forward/backward/AdamW/eval helpers, layer-only gradient
 * clones, sparse tok_emb scatter/norm, and atomic .silemb v1 checkpoint save. */

#include "runtime/rag_embed_data.h"
#include "train/train_embedder_ops.h"

static inline void sil_emb_zero_layers(SilEmbModel* m) {
    const SilEmbHeader* h = &m->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff;
    memset(m->ln1, 0, L * d * sizeof(float));
    memset(m->wq,  0, L * d * d * sizeof(float));
    memset(m->wk,  0, L * d * d * sizeof(float));
    memset(m->wv,  0, L * d * d * sizeof(float));
    memset(m->wo,  0, L * d * d * sizeof(float));
    memset(m->ln2, 0, L * d * sizeof(float));
    memset(m->w1,  0, L * ff * d * sizeof(float));
    memset(m->w3,  0, L * ff * d * sizeof(float));
    memset(m->w2,  0, L * d * ff * sizeof(float));
    memset(m->ln_f, 0, d * sizeof(float));
}

static inline void sil_emb_accum_layers(SilEmbModel* dst, const SilEmbModel* src) {
    const SilEmbHeader* h = &dst->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff;
    for (size_t i = 0; i < L * d; i++) { dst->ln1[i] += src->ln1[i]; dst->ln2[i] += src->ln2[i]; }
    for (size_t i = 0; i < L * d * d; i++) {
        dst->wq[i] += src->wq[i]; dst->wk[i] += src->wk[i];
        dst->wv[i] += src->wv[i]; dst->wo[i] += src->wo[i];
    }
    for (size_t i = 0; i < L * ff * d; i++) {
        dst->w1[i] += src->w1[i]; dst->w3[i] += src->w3[i]; dst->w2[i] += src->w2[i];
    }
    for (size_t i = 0; i < d; i++) dst->ln_f[i] += src->ln_f[i];
}

static inline SilEmbModel* sil_emb_clone_layer_grads(const SilEmbModel* src) {
    SilEmbModel* z = (SilEmbModel*)calloc(1, sizeof(SilEmbModel));
    if (!z) return NULL;
    z->hdr = src->hdr;
    const SilEmbHeader* h = &z->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff;
    z->ln1  = (float*)calloc(L * d, sizeof(float));
    z->wq   = (float*)calloc(L * d * d, sizeof(float));
    z->wk   = (float*)calloc(L * d * d, sizeof(float));
    z->wv   = (float*)calloc(L * d * d, sizeof(float));
    z->wo   = (float*)calloc(L * d * d, sizeof(float));
    z->ln2  = (float*)calloc(L * d, sizeof(float));
    z->w1   = (float*)calloc(L * ff * d, sizeof(float));
    z->w3   = (float*)calloc(L * ff * d, sizeof(float));
    z->w2   = (float*)calloc(L * d * ff, sizeof(float));
    z->ln_f = (float*)calloc(d, sizeof(float));
    if (!z->ln1 || !z->wq || !z->wk || !z->wv || !z->wo ||
        !z->ln2 || !z->w1 || !z->w3 || !z->w2 || !z->ln_f) {
        sil_emb_free(z);
        return NULL;
    }
    return z;
}

static inline void sil_emb_scatter_one_cache(const SilEmbCache* c, int d, int V,
                                             float* g_tok, uint8_t* seen,
                                             int32_t* touched, int* n_touched) {
    for (int t = 0; t < c->T; t++) {
        int32_t tid = c->toks[t];
        if (tid < 0 || tid >= V) continue;
        if (!seen[tid]) { seen[tid] = 1u; touched[(*n_touched)++] = tid; }
        float* dst = g_tok + (size_t)tid * (size_t)d;
        const float* src = c->x_out + (size_t)t * (size_t)d;
        for (int i = 0; i < d; i++) dst[i] += src[i];
    }
}

static inline void sil_emb_scatter_tok_grads(const SilEmbCache* qcs, const SilEmbCache* pcs,
                                             const SilEmbCache* ncs, const uint8_t* has_n,
                                             int B, int d, int V, float* g_tok,
                                             uint8_t* seen, int32_t* touched, int* n_touched) {
    for (int i = 0; i < B; i++) {
        sil_emb_scatter_one_cache(&qcs[i], d, V, g_tok, seen, touched, n_touched);
        sil_emb_scatter_one_cache(&pcs[i], d, V, g_tok, seen, touched, n_touched);
        if (ncs && has_n && has_n[i])
            sil_emb_scatter_one_cache(&ncs[i], d, V, g_tok, seen, touched, n_touched);
    }
}

static inline void sil_emb_zero_touched_tok(float* g_tok, int d, uint8_t* seen,
                                            const int32_t* touched, int n_touched) {
    for (int k = 0; k < n_touched; k++) {
        int32_t tid = touched[k];
        memset(g_tok + (size_t)tid * (size_t)d, 0, (size_t)d * sizeof(float));
        seen[tid] = 0u;
    }
}

static inline float sil_emb_grad_norm_sq_sparse(const SilEmbModel* g,
                                                const int32_t* touched, int n_touched) {
    const SilEmbHeader* h = &g->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff;
    double ss = 0.0;
    for (int k = 0; k < n_touched; k++) {
        const float* row = g->tok_emb + (size_t)touched[k] * d;
        for (size_t i = 0; i < d; i++) ss += (double)row[i] * row[i];
    }
    for (size_t i = 0; i < L * d; i++) ss += (double)g->ln1[i] * g->ln1[i] + (double)g->ln2[i] * g->ln2[i];
    for (size_t i = 0; i < L * d * d; i++) {
        ss += (double)g->wq[i] * g->wq[i] + (double)g->wk[i] * g->wk[i]
            + (double)g->wv[i] * g->wv[i] + (double)g->wo[i] * g->wo[i];
    }
    for (size_t i = 0; i < L * ff * d; i++) {
        ss += (double)g->w1[i] * g->w1[i] + (double)g->w3[i] * g->w3[i] + (double)g->w2[i] * g->w2[i];
    }
    for (size_t i = 0; i < d; i++) ss += (double)g->ln_f[i] * g->ln_f[i];
    return (float)ss;
}

static inline void sil_emb_adamw_buf_opt(float* w, const float* g, float* m1, float* m2,
                                         size_t n, float lr, float wd, float bc1, float bc2, float gscale) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float wd_f = 1.0f - lr * wd;
    for (size_t i = 0; i < n; i++) {
        float gi = g[i] * gscale;
        float nm1 = b1 * m1[i] + (1.0f - b1) * gi;
        float nm2 = b2 * m2[i] + (1.0f - b2) * gi * gi;
        m1[i] = nm1; m2[i] = nm2;
        if (wd > 0.0f) w[i] *= wd_f;
        w[i] -= lr * (nm1 / bc1) / (sqrtf(nm2 / bc2) + eps);
    }
}

typedef struct {
    SilEmbModel*       m;
    const SilEmbModel* g;
    SilEmbModel*       a1;
    SilEmbModel*       a2;
    size_t             start, count;
    float              lr, wd, bc1, bc2, gs;
} SilEmbAdamCtx;

static inline void sil_emb_adamw_tok_range(const SilEmbAdamCtx* c) {
    sil_emb_adamw_buf_opt(c->m->tok_emb + c->start, c->g->tok_emb + c->start,
                          c->a1->tok_emb + c->start, c->a2->tok_emb + c->start,
                          c->count, c->lr, c->wd, c->bc1, c->bc2, c->gs);
}

#if !defined(SIL_SINGLE_THREAD)
static SilThreadRet SIL_THREAD_CALL sil_emb_adamw_tok_worker(void* arg) {
    sil_emb_adamw_tok_range((const SilEmbAdamCtx*)arg);
    return 0;
}
#endif

static inline void sil_emb_adamw_update_mt(SilEmbModel* m, const SilEmbModel* g,
                                           SilEmbModel* a1, SilEmbModel* a2,
                                           const int32_t* touched, int n_touched,
                                           int iter_idx, float lr, float wd, float max_norm, int nt) {
    float gnorm = sqrtf(sil_emb_grad_norm_sq_sparse(g, touched, n_touched));
    float gs = (max_norm > 0.0f && gnorm > max_norm) ? (max_norm / gnorm) : 1.0f;
    float bc1 = 1.0f - powf(0.9f, (float)iter_idx);
    float bc2 = 1.0f - powf(0.999f, (float)iter_idx);
    const SilEmbHeader* h = &m->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff, V = (size_t)h->vocab_size;
    size_t total_tok = V * d;
    if (nt > 32) nt = 32;
#if !defined(SIL_SINGLE_THREAD)
    if (nt > 1 && total_tok >= 65536u) {
        SilEmbAdamCtx ctxs[32];
        SilThread ths[32];
        size_t chunk = (total_tok + (size_t)nt - 1u) / (size_t)nt;
        int used = 0;
        for (int t = 0; t < nt; t++) {
            size_t st = (size_t)t * chunk;
            if (st >= total_tok) break;
            size_t cnt = (st + chunk <= total_tok) ? chunk : (total_tok - st);
            ctxs[used].m = m; ctxs[used].g = g; ctxs[used].a1 = a1; ctxs[used].a2 = a2;
            ctxs[used].start = st; ctxs[used].count = cnt;
            ctxs[used].lr = lr; ctxs[used].wd = wd; ctxs[used].bc1 = bc1; ctxs[used].bc2 = bc2; ctxs[used].gs = gs;
            ths[used] = sil_thread_create(sil_emb_adamw_tok_worker, &ctxs[used]);
            used++;
        }
        sil_emb_adamw_buf_opt(m->ln1, g->ln1, a1->ln1, a2->ln1, L * d, lr, 0.0f, bc1, bc2, gs);
        sil_emb_adamw_buf_opt(m->ln2, g->ln2, a1->ln2, a2->ln2, L * d, lr, 0.0f, bc1, bc2, gs);
        sil_emb_adamw_buf_opt(m->ln_f, g->ln_f, a1->ln_f, a2->ln_f, d, lr, 0.0f, bc1, bc2, gs);
        sil_emb_adamw_buf_opt(m->wq, g->wq, a1->wq, a2->wq, L * d * d, lr, wd, bc1, bc2, gs);
        sil_emb_adamw_buf_opt(m->wk, g->wk, a1->wk, a2->wk, L * d * d, lr, wd, bc1, bc2, gs);
        sil_emb_adamw_buf_opt(m->wv, g->wv, a1->wv, a2->wv, L * d * d, lr, wd, bc1, bc2, gs);
        sil_emb_adamw_buf_opt(m->wo, g->wo, a1->wo, a2->wo, L * d * d, lr, wd, bc1, bc2, gs);
        sil_emb_adamw_buf_opt(m->w1, g->w1, a1->w1, a2->w1, L * ff * d, lr, wd, bc1, bc2, gs);
        sil_emb_adamw_buf_opt(m->w3, g->w3, a1->w3, a2->w3, L * ff * d, lr, wd, bc1, bc2, gs);
        sil_emb_adamw_buf_opt(m->w2, g->w2, a1->w2, a2->w2, L * d * ff, lr, wd, bc1, bc2, gs);
        for (int t = 0; t < used; t++) sil_thread_join(ths[t]);
        return;
    }
#else
    (void)nt;
#endif
    sil_emb_adamw_buf_opt(m->tok_emb, g->tok_emb, a1->tok_emb, a2->tok_emb, total_tok, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->ln1, g->ln1, a1->ln1, a2->ln1, L * d, lr, 0.0f, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->ln2, g->ln2, a1->ln2, a2->ln2, L * d, lr, 0.0f, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->ln_f, g->ln_f, a1->ln_f, a2->ln_f, d, lr, 0.0f, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->wq, g->wq, a1->wq, a2->wq, L * d * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->wk, g->wk, a1->wk, a2->wk, L * d * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->wv, g->wv, a1->wv, a2->wv, L * d * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->wo, g->wo, a1->wo, a2->wo, L * d * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->w1, g->w1, a1->w1, a2->w1, L * ff * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->w3, g->w3, a1->w3, a2->w3, L * ff * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf_opt(m->w2, g->w2, a1->w2, a2->w2, L * d * ff, lr, wd, bc1, bc2, gs);
}

typedef struct {
    const SilEmbModel*   m;
    const SilEmbDataSet* ds;
    const uint32_t*      bidx;
    SilEmbCache*         qcs;
    SilEmbCache*         pcs;
    SilEmbCache*         ncs;
    uint8_t*             has_n;
    int                  B, ms, tid, n_thr;
} SilEmbFwdCtx;

static inline void sil_emb_fwd_range(SilEmbFwdCtx* c) {
    int32_t tok[1024];
    int cap = (c->ms <= 1024) ? c->ms : 1024;
    int is_v2 = (c->ds->hdr.version == SIL_EMBD_VERSION_V2) ? 1 : 0;
    size_t off = is_v2 ? 3u : 2u, sm = (size_t)c->ds->hdr.max_seq;
    for (int i = c->tid; i < c->B; i += c->n_thr) {
        const uint16_t* r = c->ds->data + (size_t)c->bidx[i] * c->ds->rec_u16;
        int nq = (r[0] > cap) ? cap : (r[0] > 0 ? r[0] : 1);
        int np = (r[1] > cap) ? cap : (r[1] > 0 ? r[1] : 1);
        for (int k = 0; k < nq; k++) tok[k] = (int32_t)r[off + k];
        sil_emb_fwd_cache(c->m, tok, nq, &c->qcs[i]);
        for (int k = 0; k < np; k++) tok[k] = (int32_t)r[off + sm + k];
        sil_emb_fwd_cache(c->m, tok, np, &c->pcs[i]);
        if (c->ncs && c->has_n) {
            if (is_v2 && r[2] > 0u) {
                int nn = (r[2] > cap) ? cap : (int)r[2];
                for (int k = 0; k < nn; k++) tok[k] = (int32_t)r[off + 2u * sm + k];
                sil_emb_fwd_cache(c->m, tok, nn, &c->ncs[i]);
                c->has_n[i] = 1u;
            } else {
                c->has_n[i] = 0u;
            }
        }
    }
}

#if !defined(SIL_SINGLE_THREAD)
static SilThreadRet SIL_THREAD_CALL sil_emb_fwd_worker(void* arg) {
    sil_emb_fwd_range((SilEmbFwdCtx*)arg);
    return 0;
}
#endif

static inline void sil_emb_fwd_batch_mt(const SilEmbModel* m, const SilEmbDataSet* ds,
                                        const uint32_t* bidx, SilEmbCache* qcs, SilEmbCache* pcs,
                                        SilEmbCache* ncs, uint8_t* has_n, int B, int ms, int nt) {
#if !defined(SIL_SINGLE_THREAD)
    if (nt > 1 && B >= 2) {
        int u = (nt < 32) ? nt : 32;
        if (u > B) u = B;
        SilEmbFwdCtx ctxs[32];
        SilThread ths[32];
        for (int t = 0; t < u; t++) {
            ctxs[t].m = m; ctxs[t].ds = ds; ctxs[t].bidx = bidx;
            ctxs[t].qcs = qcs; ctxs[t].pcs = pcs; ctxs[t].ncs = ncs; ctxs[t].has_n = has_n;
            ctxs[t].B = B; ctxs[t].ms = ms; ctxs[t].tid = t; ctxs[t].n_thr = u;
            ths[t] = sil_thread_create(sil_emb_fwd_worker, &ctxs[t]);
        }
        for (int t = 0; t < u; t++) sil_thread_join(ths[t]);
        return;
    }
#else
    (void)nt;
#endif
    SilEmbFwdCtx c0 = { m, ds, bidx, qcs, pcs, ncs, has_n, B, ms, 0, 1 };
    sil_emb_fwd_range(&c0);
}

typedef struct {
    const SilEmbModel* m;
    SilEmbCache*       qcs;
    SilEmbCache*       pcs;
    SilEmbCache*       ncs;
    const uint8_t*     has_n;
    const float*       dQ;
    const float*       dP;
    const float*       dN;
    SilEmbModel*       grad;
    int                B, d, tid, n_thr;
} SilEmbBwdCtx;

static inline void sil_emb_bwd_range(SilEmbBwdCtx* c) {
    sil_emb_zero_layers(c->grad);
    for (int i = c->tid; i < c->B; i += c->n_thr) {
        sil_emb_bwd_cache(c->m, &c->qcs[i], c->dQ + (size_t)i * (size_t)c->d, c->grad);
        sil_emb_bwd_cache(c->m, &c->pcs[i], c->dP + (size_t)i * (size_t)c->d, c->grad);
        if (c->ncs && c->has_n && c->dN && c->has_n[i])
            sil_emb_bwd_cache(c->m, &c->ncs[i], c->dN + (size_t)i * (size_t)c->d, c->grad);
    }
}

#if !defined(SIL_SINGLE_THREAD)
static SilThreadRet SIL_THREAD_CALL sil_emb_bwd_worker(void* arg) {
    sil_emb_bwd_range((SilEmbBwdCtx*)arg);
    return 0;
}
#endif

static inline void sil_emb_bwd_batch_mt(const SilEmbModel* m, SilEmbCache* qcs, SilEmbCache* pcs,
                                        SilEmbCache* ncs, const uint8_t* has_n,
                                        const float* dQ, const float* dP, const float* dN, int B,
                                        SilEmbModel* g_main, SilEmbModel** tg_workers, int nt,
                                        uint8_t* seen, int32_t* touched, int* n_touched) {
    int d = m->hdr.d_model, V = m->hdr.vocab_size;
    *n_touched = 0;
#if !defined(SIL_SINGLE_THREAD)
    if (nt > 1 && B >= 2) {
        int u = (nt < 32) ? nt : 32;
        if (u > B) u = B;
        SilEmbBwdCtx ctxs[32];
        SilThread ths[32];
        for (int t = 0; t < u; t++) {
            ctxs[t].m = m; ctxs[t].qcs = qcs; ctxs[t].pcs = pcs; ctxs[t].ncs = ncs; ctxs[t].has_n = has_n;
            ctxs[t].dQ = dQ; ctxs[t].dP = dP; ctxs[t].dN = dN;
            ctxs[t].grad = tg_workers[t]; ctxs[t].B = B; ctxs[t].d = d; ctxs[t].tid = t; ctxs[t].n_thr = u;
            ths[t] = sil_thread_create(sil_emb_bwd_worker, &ctxs[t]);
        }
        for (int t = 0; t < u; t++) sil_thread_join(ths[t]);
        sil_emb_zero_layers(g_main);
        for (int t = 0; t < u; t++) sil_emb_accum_layers(g_main, tg_workers[t]);
        sil_emb_scatter_tok_grads(qcs, pcs, ncs, has_n, B, d, V, g_main->tok_emb, seen, touched, n_touched);
        return;
    }
#else
    (void)nt;
#endif
    SilEmbBwdCtx c0 = { m, qcs, pcs, ncs, has_n, dQ, dP, dN, tg_workers[0], B, d, 0, 1 };
    sil_emb_bwd_range(&c0);
    sil_emb_zero_layers(g_main);
    sil_emb_accum_layers(g_main, tg_workers[0]);
    sil_emb_scatter_tok_grads(qcs, pcs, ncs, has_n, B, d, V, g_main->tok_emb, seen, touched, n_touched);
}

typedef struct {
    const SilEmbModel*   m;
    const SilEmbDataSet* val;
    float *Q, *P, *Nvec;
    uint8_t*             has_n;
    int                  N, d, ms, tid, n_thr;
} SilEmbEvalCtx;

static inline void sil_emb_eval_enc_range(const SilEmbEvalCtx* c) {
    int32_t tok[1024];
    int cap = (c->ms <= 1024) ? c->ms : 1024;
    int is_v2 = (c->val->hdr.version == SIL_EMBD_VERSION_V2) ? 1 : 0;
    size_t off = is_v2 ? 3u : 2u, sm = (size_t)c->val->hdr.max_seq;
    for (int i = c->tid; i < c->N; i += c->n_thr) {
        const uint16_t* r = c->val->data + (size_t)i * c->val->rec_u16;
        int nq = (r[0] > cap) ? cap : (r[0] > 0 ? r[0] : 1);
        int np = (r[1] > cap) ? cap : (r[1] > 0 ? r[1] : 1);
        for (int k = 0; k < nq; k++) tok[k] = (int32_t)r[off + k];
        sil_emb_encode_tokens(c->m, tok, nq, c->Q + (size_t)i * (size_t)c->d);
        for (int k = 0; k < np; k++) tok[k] = (int32_t)r[off + sm + k];
        sil_emb_encode_tokens(c->m, tok, np, c->P + (size_t)i * (size_t)c->d);
        if (c->Nvec && c->has_n && is_v2 && r[2] > 0u) {
            int nn = (r[2] > cap) ? cap : (int)r[2];
            for (int k = 0; k < nn; k++) tok[k] = (int32_t)r[off + 2u * sm + k];
            sil_emb_encode_tokens(c->m, tok, nn, c->Nvec + (size_t)i * (size_t)c->d);
            c->has_n[i] = 1u;
        } else if (c->has_n) {
            c->has_n[i] = 0u;
        }
    }
}

#if !defined(SIL_SINGLE_THREAD)
static SilThreadRet SIL_THREAD_CALL sil_emb_eval_enc_worker(void* arg) {
    sil_emb_eval_enc_range((const SilEmbEvalCtx*)arg);
    return 0;
}
#endif

static inline void sil_emb_eval_mrr_mt(const SilEmbModel* m, const SilEmbDataSet* val,
                                       int max_n, int nt, float* out_mrr10, float* out_r1, float* out_hn_acc) {
    int N = (int)val->hdr.n_pairs;
    if (max_n > 0 && N > max_n) N = max_n;
    if (N <= 1) { *out_mrr10 = 0.0f; *out_r1 = 0.0f; if (out_hn_acc) *out_hn_acc = -1.0f; return; }
    int d = m->hdr.d_model, ms = (m->hdr.max_seq < (int)val->hdr.max_seq) ? m->hdr.max_seq : (int)val->hdr.max_seq;
    int is_v2 = (val->hdr.version == SIL_EMBD_VERSION_V2) ? 1 : 0;
    float* Q = (float*)malloc((size_t)N * (size_t)d * sizeof(float));
    float* P = (float*)malloc((size_t)N * (size_t)d * sizeof(float));
    float* Nv = is_v2 ? (float*)malloc((size_t)N * (size_t)d * sizeof(float)) : NULL;
    uint8_t* hn = is_v2 ? (uint8_t*)calloc((size_t)N, 1u) : NULL;
    if (!Q || !P) { free(Q); free(P); free(Nv); free(hn); *out_mrr10 = 0.0f; *out_r1 = 0.0f; if (out_hn_acc) *out_hn_acc = -1.0f; return; }
#if !defined(SIL_SINGLE_THREAD)
    if (nt > 1 && N >= 4) {
        int u = (nt < 32) ? nt : 32;
        if (u > N) u = N;
        SilEmbEvalCtx ctxs[32];
        SilThread ths[32];
        for (int t = 0; t < u; t++) {
            ctxs[t].m = m; ctxs[t].val = val; ctxs[t].Q = Q; ctxs[t].P = P; ctxs[t].Nvec = Nv; ctxs[t].has_n = hn;
            ctxs[t].N = N; ctxs[t].d = d; ctxs[t].ms = ms; ctxs[t].tid = t; ctxs[t].n_thr = u;
            ths[t] = sil_thread_create(sil_emb_eval_enc_worker, &ctxs[t]);
        }
        for (int t = 0; t < u; t++) sil_thread_join(ths[t]);
    } else
#else
    (void)nt;
#endif
    {
        SilEmbEvalCtx c0 = { m, val, Q, P, Nv, hn, N, d, ms, 0, 1 };
        sil_emb_eval_enc_range(&c0);
    }
    float mrr = 0.0f, r1 = 0.0f;
    int hn_cnt = 0, hn_win = 0;
    for (int i = 0; i < N; i++) {
        float gold = 0.0f;
        for (int k = 0; k < d; k++) gold += Q[i * d + k] * P[i * d + k];
        int rank = 1;
        for (int j = 0; j < N; j++) {
            if (j == i) continue;
            float s = 0.0f;
            for (int k = 0; k < d; k++) s += Q[i * d + k] * P[j * d + k];
            if (s >= gold) rank++;
        }
        if (rank == 1) r1 += 1.0f;
        if (rank <= 10) mrr += 1.0f / (float)rank;
        if (Nv && hn && hn[i]) {
            float ns = 0.0f;
            for (int k = 0; k < d; k++) ns += Q[i * d + k] * Nv[i * d + k];
            hn_cnt++;
            if (gold > ns) hn_win++;
        }
    }
    free(Q); free(P); free(Nv); free(hn);
    *out_mrr10 = mrr / (float)N;
    *out_r1 = r1 / (float)N;
    if (out_hn_acc) *out_hn_acc = (hn_cnt > 0) ? ((float)hn_win / (float)hn_cnt) : -1.0f;
}

static inline int sil_emb_save_atomic(const SilEmbModel* m, const char* path) {
    if (!m || !path || !path[0]) return -1;
    char tmp[1024];
    int tl = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (tl <= 0 || tl >= (int)sizeof(tmp)) return sil_emb_save(m, path);
    if (sil_emb_save(m, tmp) != 0) { remove(tmp); return -1; }
    remove(path);
    if (rename(tmp, path) != 0) { remove(tmp); return -1; }
    return 0;
}

#endif
