#ifndef SIL_TRAIN_EMBEDDER_H
#define SIL_TRAIN_EMBEDDER_H

/* Pure ISO C99 + multi-threaded AVX2 trainer for Shale's bidirectional contrastive
 * embedder (.silemb v1). ZERO PyTorch, ZERO external ML libraries, ZERO external weights.
 * Loss: symmetric in-batch InfoNCE + Matryoshka (d/2 & d) + STE binary sign reg. */

#include "runtime/rag_embed_data.h"
#include "train/train_embedder_ops.h"

typedef struct {
    int   n_layers, d_model, n_heads, d_ff, max_seq, batch, n_iters, eval_every, n_threads;
    float lr, wd, temp, mat_w, bin_w;
    uint32_t seed;
} SilEmbTrainCfg;

static inline void sil_emb_zero_model(SilEmbModel* m) {
    const SilEmbHeader* h = &m->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff, V = (size_t)h->vocab_size;
    memset(m->tok_emb, 0, V * d * sizeof(float));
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

static inline void sil_emb_accum_model(SilEmbModel* dst, const SilEmbModel* src) {
    const SilEmbHeader* h = &dst->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff, V = (size_t)h->vocab_size;
    for (size_t i = 0; i < V * d; i++) dst->tok_emb[i] += src->tok_emb[i];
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

static inline SilEmbModel* sil_emb_clone_zero(const SilEmbModel* src) {
    SilEmbModel* z = (SilEmbModel*)calloc(1, sizeof(SilEmbModel));
    if (!z) return NULL;
    z->hdr = src->hdr;
    if (sil_emb_alloc_weights(z) != 0) { sil_emb_free(z); return NULL; }
    return z;
}

static inline float sil_emb_grad_norm_sq(const SilEmbModel* g) {
    const SilEmbHeader* h = &g->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff, V = (size_t)h->vocab_size;
    double ss = 0.0;
    for (size_t i = 0; i < V * d; i++) ss += (double)g->tok_emb[i] * g->tok_emb[i];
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

static inline void sil_emb_adamw_buf(float* w, const float* g, float* m1, float* m2,
                                     size_t n, float lr, float wd, float bc1, float bc2, float gscale) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    for (size_t i = 0; i < n; i++) {
        float gi = g[i] * gscale;
        m1[i] = b1 * m1[i] + (1.0f - b1) * gi;
        m2[i] = b2 * m2[i] + (1.0f - b2) * gi * gi;
        float mh = m1[i] / bc1;
        float vh = m2[i] / bc2;
        if (wd > 0.0f) w[i] *= (1.0f - lr * wd);
        w[i] -= lr * mh / (sqrtf(vh) + eps);
    }
}

static inline void sil_emb_adamw_update(SilEmbModel* m, const SilEmbModel* g,
                                        SilEmbModel* a1, SilEmbModel* a2,
                                        int iter_idx, float lr, float wd, float max_norm) {
    float gnorm = sqrtf(sil_emb_grad_norm_sq(g));
    float gs = (max_norm > 0.0f && gnorm > max_norm) ? (max_norm / gnorm) : 1.0f;
    float bc1 = 1.0f - powf(0.9f, (float)iter_idx);
    float bc2 = 1.0f - powf(0.999f, (float)iter_idx);
    const SilEmbHeader* h = &m->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff, V = (size_t)h->vocab_size;
    sil_emb_adamw_buf(m->tok_emb, g->tok_emb, a1->tok_emb, a2->tok_emb, V * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf(m->ln1, g->ln1, a1->ln1, a2->ln1, L * d, lr, 0.0f, bc1, bc2, gs);
    sil_emb_adamw_buf(m->ln2, g->ln2, a1->ln2, a2->ln2, L * d, lr, 0.0f, bc1, bc2, gs);
    sil_emb_adamw_buf(m->ln_f, g->ln_f, a1->ln_f, a2->ln_f, d, lr, 0.0f, bc1, bc2, gs);
    sil_emb_adamw_buf(m->wq, g->wq, a1->wq, a2->wq, L * d * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf(m->wk, g->wk, a1->wk, a2->wk, L * d * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf(m->wv, g->wv, a1->wv, a2->wv, L * d * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf(m->wo, g->wo, a1->wo, a2->wo, L * d * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf(m->w1, g->w1, a1->w1, a2->w1, L * ff * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf(m->w3, g->w3, a1->w3, a2->w3, L * ff * d, lr, wd, bc1, bc2, gs);
    sil_emb_adamw_buf(m->w2, g->w2, a1->w2, a2->w2, L * d * ff, lr, wd, bc1, bc2, gs);
}

/* Symmetric InfoNCE + optional Matryoshka (d/2) + optional STE binary reg. */
static inline float sil_emb_infonce_grad(const float* Q, const float* P, int B, int d,
                                         float temp, float weight, float* dQ, float* dP) {
    float inv_t = 1.0f / temp;
    float* sim = (float*)malloc((size_t)B * (size_t)B * sizeof(float));
    float* pr = (float*)malloc((size_t)B * sizeof(float));
    if (!sim || !pr) { free(sim); free(pr); return 0.0f; }
    for (int i = 0; i < B; i++) {
        for (int j = 0; j < B; j++) {
            float dot = 0.0f;
            for (int k = 0; k < d; k++) dot += Q[i * d + k] * P[j * d + k];
            sim[i * B + j] = dot * inv_t;
        }
    }
    float loss = 0.0f, sc = 0.5f * weight / (float)B;
    for (int i = 0; i < B; i++) {
        float mx = -1e30f;
        for (int j = 0; j < B; j++) if (sim[i * B + j] > mx) mx = sim[i * B + j];
        float se = 0.0f;
        for (int j = 0; j < B; j++) { pr[j] = expf(sim[i * B + j] - mx); se += pr[j]; }
        for (int j = 0; j < B; j++) pr[j] /= se;
        loss -= logf(pr[i] > 1e-12f ? pr[i] : 1e-12f);
        for (int j = 0; j < B; j++) {
            float gs = sc * (pr[j] - (j == i ? 1.0f : 0.0f)) * inv_t;
            for (int k = 0; k < d; k++) { dQ[i * d + k] += gs * P[j * d + k]; dP[j * d + k] += gs * Q[i * d + k]; }
        }
    }
    for (int j = 0; j < B; j++) {
        float mx = -1e30f;
        for (int i = 0; i < B; i++) if (sim[i * B + j] > mx) mx = sim[i * B + j];
        float se = 0.0f;
        for (int i = 0; i < B; i++) { pr[i] = expf(sim[i * B + j] - mx); se += pr[i]; }
        for (int i = 0; i < B; i++) pr[i] /= se;
        loss -= logf(pr[j] > 1e-12f ? pr[j] : 1e-12f);
        for (int i = 0; i < B; i++) {
            float gs = sc * (pr[i] - (i == j ? 1.0f : 0.0f)) * inv_t;
            for (int k = 0; k < d; k++) { dQ[i * d + k] += gs * P[j * d + k]; dP[j * d + k] += gs * Q[i * d + k]; }
        }
    }
    free(sim); free(pr);
    return (0.5f * weight / (float)B) * loss;
}

static inline float sil_emb_batch_loss_and_grads(const SilEmbCache* qcs, const SilEmbCache* pcs,
                                                 int B, int d, float temp, float mat_w, float bin_w,
                                                 float* dQ, float* dP) {
    float* Q = (float*)malloc((size_t)B * (size_t)d * sizeof(float));
    float* P = (float*)malloc((size_t)B * (size_t)d * sizeof(float));
    memset(dQ, 0, (size_t)B * (size_t)d * sizeof(float));
    memset(dP, 0, (size_t)B * (size_t)d * sizeof(float));
    for (int i = 0; i < B; i++) {
        memcpy(Q + (size_t)i * (size_t)d, qcs[i].vec, (size_t)d * sizeof(float));
        memcpy(P + (size_t)i * (size_t)d, pcs[i].vec, (size_t)d * sizeof(float));
    }
    float loss = sil_emb_infonce_grad(Q, P, B, d, temp, 1.0f, dQ, dP);
    if (mat_w > 0.0f && d >= 16) {
        int dm = d / 2;
        float* Qm = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
        float* Pm = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
        float* dQm = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
        float* dPm = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
        float* nq = (float*)calloc((size_t)B, sizeof(float));
        float* np = (float*)calloc((size_t)B, sizeof(float));
        for (int i = 0; i < B; i++) {
            float sq = 0.0f, sp = 0.0f;
            for (int k = 0; k < dm; k++) { sq += Q[i * d + k] * Q[i * d + k]; sp += P[i * d + k] * P[i * d + k]; }
            nq[i] = sqrtf(sq); np[i] = sqrtf(sp);
            for (int k = 0; k < dm; k++) {
                Qm[i * dm + k] = (nq[i] > 1e-12f) ? (Q[i * d + k] / nq[i]) : 0.0f;
                Pm[i * dm + k] = (np[i] > 1e-12f) ? (P[i * d + k] / np[i]) : 0.0f;
            }
        }
        loss += sil_emb_infonce_grad(Qm, Pm, B, dm, temp, mat_w, dQm, dPm);
        for (int i = 0; i < B; i++) {
            float dotq = 0.0f, dotp = 0.0f;
            for (int k = 0; k < dm; k++) {
                dotq += Qm[i * dm + k] * dQm[i * dm + k];
                dotp += Pm[i * dm + k] * dPm[i * dm + k];
            }
            for (int k = 0; k < dm; k++) {
                if (nq[i] > 1e-12f) dQ[i * d + k] += (dQm[i * dm + k] - Qm[i * dm + k] * dotq) / nq[i];
                if (np[i] > 1e-12f) dP[i * d + k] += (dPm[i * dm + k] - Pm[i * dm + k] * dotp) / np[i];
            }
        }
        free(Qm); free(Pm); free(dQm); free(dPm); free(nq); free(np);
    }
    if (bin_w > 0.0f) {
        float bs = 2.0f * bin_w / (float)(B * d);
        for (int i = 0; i < B * d; i++) {
            float sq = (Q[i] >= 0.0f) ? 1.0f : -1.0f;
            float sp = (P[i] >= 0.0f) ? 1.0f : -1.0f;
            loss += (bin_w / (float)(B * d)) * ((Q[i] - sq) * (Q[i] - sq) + (P[i] - sp) * (P[i] - sp));
            dQ[i] += bs * (Q[i] - sq);
            dP[i] += bs * (P[i] - sp);
        }
    }
    free(Q); free(P);
    return loss;
}

typedef struct {
    const SilEmbModel* m;
    const SilEmbCache* qcs;
    const SilEmbCache* pcs;
    const float*       dQ;
    const float*       dP;
    SilEmbModel*       grad;
    int                B, d, tid, n_thr;
} SilEmbBwdCtx;

static inline void sil_emb_bwd_range(SilEmbBwdCtx* c) {
    sil_emb_zero_model(c->grad);
    for (int i = c->tid; i < c->B; i += c->n_thr) {
        sil_emb_bwd_cache(c->m, &c->qcs[i], c->dQ + (size_t)i * (size_t)c->d, c->grad);
        sil_emb_bwd_cache(c->m, &c->pcs[i], c->dP + (size_t)i * (size_t)c->d, c->grad);
    }
}

#if !defined(SIL_SINGLE_THREAD)
static SilThreadRet SIL_THREAD_CALL sil_emb_bwd_worker(void* arg) {
    sil_emb_bwd_range((SilEmbBwdCtx*)arg);
    return 0;
}
#endif

static inline void sil_emb_eval_mrr(const SilEmbModel* m, const SilEmbDataSet* val, int max_n,
                                    float* out_mrr10, float* out_r1) {
    int N = (int)val->hdr.n_pairs;
    if (max_n > 0 && N > max_n) N = max_n;
    if (N <= 1) { *out_mrr10 = 0.0f; *out_r1 = 0.0f; return; }
    int d = m->hdr.d_model, ms = (int)val->hdr.max_seq;
    float* Q = (float*)malloc((size_t)N * (size_t)d * sizeof(float));
    float* P = (float*)malloc((size_t)N * (size_t)d * sizeof(float));
    int32_t* tok = (int32_t*)malloc((size_t)ms * sizeof(int32_t));
    if (!Q || !P || !tok) { free(Q); free(P); free(tok); *out_mrr10 = 0.0f; *out_r1 = 0.0f; return; }
    for (int i = 0; i < N; i++) {
        const uint16_t* r = val->data + (size_t)i * val->rec_u16;
        int nq = r[0], np = r[1];
        if (nq > ms) nq = ms;
        if (np > ms) np = ms;
        for (int k = 0; k < nq; k++) tok[k] = (int32_t)r[2 + k];
        sil_emb_encode_tokens(m, tok, nq > 0 ? nq : 1, Q + (size_t)i * (size_t)d);
        for (int k = 0; k < np; k++) tok[k] = (int32_t)r[2 + ms + k];
        sil_emb_encode_tokens(m, tok, np > 0 ? np : 1, P + (size_t)i * (size_t)d);
    }
    float mrr = 0.0f, r1 = 0.0f;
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
    }
    free(Q); free(P); free(tok);
    *out_mrr10 = mrr / (float)N;
    *out_r1 = r1 / (float)N;
}

static inline int sil_emb_train_self_test(void) {
    printf("  [GRAD-CHECK] Running central finite-difference + synthetic overfit checks...\n");
    SilEmbModel* m = sil_emb_create_synthetic(2, 16, 2, 32, 64, 16, 99u);
    SilEmbModel* g = sil_emb_clone_zero(m);
    if (!m || !g) { sil_emb_free(m); sil_emb_free(g); return 1; }
    int32_t qt[2][4] = { { 3, 7, 11, 15 }, { 21, 25, 29, 33 } };
    int32_t pt[2][4] = { { 4, 8, 12, 16 }, { 22, 26, 30, 34 } };
    SilEmbCache qcs[2], pcs[2];
    float dQ[32], dP[32];
    for (int i = 0; i < 2; i++) {
        sil_emb_fwd_cache(m, qt[i], 4, &qcs[i]);
        sil_emb_fwd_cache(m, pt[i], 4, &pcs[i]);
    }
    (void)sil_emb_batch_loss_and_grads(qcs, pcs, 2, 16, 0.1f, 0.5f, 0.0f, dQ, dP);
    for (int i = 0; i < 2; i++) {
        sil_emb_bwd_cache(m, &qcs[i], dQ + i * 16, g);
        sil_emb_bwd_cache(m, &pcs[i], dP + i * 16, g);
        sil_emb_cache_free(&qcs[i]); sil_emb_cache_free(&pcs[i]);
    }
    float eps = 1e-3f, max_rel = 0.0f;
    float* ptrs[4] = { &m->tok_emb[3 * 16 + 2], &m->wq[5], &m->w1[7], &m->ln_f[1] };
    float  agrs[4] = { g->tok_emb[3 * 16 + 2],  g->wq[5],  g->w1[7],  g->ln_f[1] };
    for (int p = 0; p < 4; p++) {
        float orig = *ptrs[p];
        float lp = 0.0f, lm = 0.0f;
        for (int sg = -1; sg <= 1; sg += 2) {
            *ptrs[p] = orig + (float)sg * eps;
            for (int i = 0; i < 2; i++) {
                sil_emb_fwd_cache(m, qt[i], 4, &qcs[i]);
                sil_emb_fwd_cache(m, pt[i], 4, &pcs[i]);
            }
            float lv = sil_emb_batch_loss_and_grads(qcs, pcs, 2, 16, 0.1f, 0.5f, 0.0f, dQ, dP);
            for (int i = 0; i < 2; i++) { sil_emb_cache_free(&qcs[i]); sil_emb_cache_free(&pcs[i]); }
            if (sg > 0) lp = lv; else lm = lv;
        }
        *ptrs[p] = orig;
        float num = (lp - lm) / (2.0f * eps);
        float denom = fabsf(num) + fabsf(agrs[p]);
        float rel = (denom > 1e-5f) ? (fabsf(num - agrs[p]) / denom) : 0.0f;
        if (rel > max_rel) max_rel = rel;
    }
    int ok_grad = (max_rel < 1e-2f);
    printf("  [%s] finite-diff gradient check (tok_emb,wq,w1,ln_f) | max_rel_err=%.2e\n",
           ok_grad ? "PASS" : "FAIL", max_rel);

    /* 8-pair synthetic contrastive overfit check */
    SilEmbModel* a1 = sil_emb_clone_zero(m);
    SilEmbModel* a2 = sil_emb_clone_zero(m);
    SilEmbCache oq[8], op[8];
    float odQ[128], odP[128], l_init = 0.0f, l_end = 0.0f;
    for (int it = 1; it <= 30; it++) {
        sil_emb_zero_model(g);
        for (int i = 0; i < 8; i++) {
            int32_t q8[4] = { 1 + i * 3, 2 + i * 3, 3 + i * 3, 4 + i * 3 };
            int32_t p8[4] = { 30 + i * 3, 31 + i * 3, 32 + i * 3, 33 + i * 3 };
            sil_emb_fwd_cache(m, q8, 4, &oq[i]);
            sil_emb_fwd_cache(m, p8, 4, &op[i]);
        }
        float lv = sil_emb_batch_loss_and_grads(oq, op, 8, 16, 0.1f, 0.5f, 0.05f, odQ, odP);
        if (it == 1) l_init = lv;
        l_end = lv;
        for (int i = 0; i < 8; i++) {
            sil_emb_bwd_cache(m, &oq[i], odQ + i * 16, g);
            sil_emb_bwd_cache(m, &op[i], odP + i * 16, g);
            sil_emb_cache_free(&oq[i]); sil_emb_cache_free(&op[i]);
        }
        sil_emb_adamw_update(m, g, a1, a2, it, 0.03f, 0.0f, 1.0f);
    }
    int ok_ovf = (l_end < 0.25f * l_init);
    printf("  [%s] synthetic 8-pair InfoNCE overfit | init=%.3f final=%.3f\n",
           ok_ovf ? "PASS" : "FAIL", l_init, l_end);
    sil_emb_free(m); sil_emb_free(g); sil_emb_free(a1); sil_emb_free(a2);
    return (ok_grad && ok_ovf) ? 0 : 1;
}

static inline int sil_emb_train_run(const char* train_bin, const char* val_bin,
                                    const char* out_path, const SilEmbTrainCfg* cfg) {
    SilEmbDataSet tr, va;
    if (sil_embd_load(train_bin, &tr) != 0 || tr.hdr.n_pairs == 0u) {
        fprintf(stderr, "[EMB-TRAIN] Failed to load train bin: %s\n", train_bin);
        return 1;
    }
    int has_val = (val_bin && val_bin[0] && sil_embd_load(val_bin, &va) == 0 && va.hdr.n_pairs > 0u);
    int vsz = (int)tr.hdr.vocab_size;
    int ms = (cfg->max_seq > 0 && cfg->max_seq <= (int)tr.hdr.max_seq) ? cfg->max_seq : (int)tr.hdr.max_seq;
    int B = (cfg->batch > 0 && (uint32_t)cfg->batch <= tr.hdr.n_pairs) ? cfg->batch : 16;
    int nt = (cfg->n_threads > 0) ? cfg->n_threads : 1;
    if (nt > 32) nt = 32;
    SilEmbModel* m = sil_emb_create_synthetic(cfg->n_layers, cfg->d_model, cfg->n_heads, cfg->d_ff, vsz, ms, cfg->seed);
    SilEmbModel* g = m ? sil_emb_clone_zero(m) : NULL;
    SilEmbModel* a1 = m ? sil_emb_clone_zero(m) : NULL;
    SilEmbModel* a2 = m ? sil_emb_clone_zero(m) : NULL;
    SilEmbModel* tg[32];
    memset(tg, 0, sizeof(tg));
    if (!m || !g || !a1 || !a2) {
        sil_emb_free(m); sil_emb_free(g); sil_emb_free(a1); sil_emb_free(a2);
        sil_embd_free(&tr); if (has_val) sil_embd_free(&va);
        return 1;
    }
    for (int t = 0; t < nt; t++) tg[t] = (t == 0) ? g : sil_emb_clone_zero(m);
    SilEmbCache* qcs = (SilEmbCache*)calloc((size_t)B, sizeof(SilEmbCache));
    SilEmbCache* pcs = (SilEmbCache*)calloc((size_t)B, sizeof(SilEmbCache));
    float* dQ = (float*)calloc((size_t)B * (size_t)cfg->d_model, sizeof(float));
    float* dP = (float*)calloc((size_t)B * (size_t)cfg->d_model, sizeof(float));
    int32_t* tok = (int32_t*)calloc((size_t)ms, sizeof(int32_t));
    uint32_t rng = cfg->seed ? cfg->seed : 2026u;
    float best_mrr = -1.0f;
    int warmup = (cfg->n_iters / 10 > 0) ? (cfg->n_iters / 10) : 1;
    double t0 = sil_now_sec();
    printf("[EMB-TRAIN] Pure C99 | L=%d d=%d h=%d ff=%d V=%d S=%d | B=%d iters=%d thr=%d | tr=%u va=%u\n",
           cfg->n_layers, cfg->d_model, cfg->n_heads, cfg->d_ff, vsz, ms, B, cfg->n_iters, nt,
           tr.hdr.n_pairs, has_val ? va.hdr.n_pairs : 0u);
    for (int it = 1; it <= cfg->n_iters; it++) {
        float lr_now = (it <= warmup)
            ? (cfg->lr * (float)it / (float)warmup)
            : (cfg->lr * 0.5f * (1.0f + cosf(3.14159265f * (float)(it - warmup) / (float)(cfg->n_iters - warmup + 1))));
        for (int i = 0; i < B; i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            uint32_t idx = rng % tr.hdr.n_pairs;
            const uint16_t* r = tr.data + (size_t)idx * tr.rec_u16;
            int nq = (r[0] > ms) ? ms : (r[0] > 0 ? r[0] : 1);
            int np = (r[1] > ms) ? ms : (r[1] > 0 ? r[1] : 1);
            for (int k = 0; k < nq; k++) tok[k] = (int32_t)r[2 + k];
            sil_emb_fwd_cache(m, tok, nq, &qcs[i]);
            for (int k = 0; k < np; k++) tok[k] = (int32_t)r[2 + tr.hdr.max_seq + k];
            sil_emb_fwd_cache(m, tok, np, &pcs[i]);
        }
        float loss = sil_emb_batch_loss_and_grads(qcs, pcs, B, cfg->d_model, cfg->temp, cfg->mat_w, cfg->bin_w, dQ, dP);
#if !defined(SIL_SINGLE_THREAD)
        if (nt > 1) {
            SilEmbBwdCtx ctxs[32];
            SilThread ths[32];
            for (int t = 0; t < nt; t++) {
                ctxs[t].m = m; ctxs[t].qcs = qcs; ctxs[t].pcs = pcs; ctxs[t].dQ = dQ; ctxs[t].dP = dP;
                ctxs[t].grad = tg[t]; ctxs[t].B = B; ctxs[t].d = cfg->d_model; ctxs[t].tid = t; ctxs[t].n_thr = nt;
                ths[t] = sil_thread_create(sil_emb_bwd_worker, &ctxs[t]);
            }
            for (int t = 0; t < nt; t++) sil_thread_join(ths[t]);
            for (int t = 1; t < nt; t++) sil_emb_accum_model(g, tg[t]);
        } else
#endif
        {
            SilEmbBwdCtx c0 = { m, qcs, pcs, dQ, dP, g, B, cfg->d_model, 0, 1 };
            sil_emb_bwd_range(&c0);
        }
        for (int i = 0; i < B; i++) { sil_emb_cache_free(&qcs[i]); sil_emb_cache_free(&pcs[i]); }
        sil_emb_adamw_update(m, g, a1, a2, it, lr_now, cfg->wd, 1.0f);
        if (it == 1 || it == cfg->n_iters || (cfg->eval_every > 0 && (it % cfg->eval_every) == 0)) {
            float mrr = 0.0f, r1 = 0.0f;
            if (has_val) sil_emb_eval_mrr(m, &va, 128, &mrr, &r1);
            printf("  [EMB-IT] %4d/%d | loss=%.4f | lr=%.2e | val_mrr10=%.4f r@1=%.3f | %.1fs\n",
                   it, cfg->n_iters, loss, lr_now, mrr, r1, sil_now_sec() - t0);
            fflush(stdout);
            if (!has_val || mrr >= best_mrr) {
                best_mrr = mrr;
                sil_emb_save(m, out_path);
            }
        }
    }
    for (int t = 1; t < nt; t++) sil_emb_free(tg[t]);
    free(qcs); free(pcs); free(dQ); free(dP); free(tok);
    sil_emb_free(m); sil_emb_free(g); sil_emb_free(a1); sil_emb_free(a2);
    sil_embd_free(&tr); if (has_val) sil_embd_free(&va);
    return 0;
}

#endif
