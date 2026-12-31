#ifndef SIL_TRAIN_EMBEDDER_H
#define SIL_TRAIN_EMBEDDER_H

/* Pure ISO C99 + multi-threaded AVX2 trainer for Shale's bidirectional contrastive
 * embedder (.silemb v1). ZERO PyTorch, ZERO external ML libraries, ZERO external weights.
 * Loss: symmetric or hard-negative rectangular InfoNCE + Matryoshka (d/2 & d) + binary reg. */

#include "train/train_embedder_opt.h"

typedef struct {
    int         n_layers, d_model, n_heads, d_ff, max_seq, batch, n_iters, eval_every, n_threads;
    float       lr, wd, temp, mat_w, bin_w;
    uint32_t    seed;
    const char* resume_path;
    int         lowercase;
} SilEmbTrainCfg;

static inline void sil_emb_zero_model(SilEmbModel* m) {
    memset(m->tok_emb, 0, (size_t)m->hdr.vocab_size * (size_t)m->hdr.d_model * sizeof(float));
    sil_emb_zero_layers(m);
}

static inline SilEmbModel* sil_emb_clone_zero(const SilEmbModel* src) {
    SilEmbModel* z = (SilEmbModel*)calloc(1, sizeof(SilEmbModel));
    if (!z) return NULL;
    z->hdr = src->hdr;
    if (sil_emb_alloc_weights(z) != 0) { sil_emb_free(z); return NULL; }
    return z;
}

static inline uint32_t sil_emb_xorshift32(uint32_t* st) {
    uint32_t x = *st; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *st = x; return x;
}

static inline void sil_emb_shuffle_u32(uint32_t* arr, uint32_t n, uint32_t* rng) {
    for (uint32_t i = n; i > 1u; i--) {
        uint32_t j = sil_emb_xorshift32(rng) % i, tmp = arr[i - 1u];
        arr[i - 1u] = arr[j]; arr[j] = tmp;
    }
}

/* Rectangular Q->D InfoNCE: Q[B,d], D[M,d] with M>=B; target for query i is D[i]. */
static inline float sil_emb_infonce_rect_grad(const float* Q, const float* D, int B, int M, int d,
                                              float temp, float weight, float* dQ, float* dD) {
    float inv_t = 1.0f / temp;
    float* sim = (float*)malloc((size_t)B * (size_t)M * sizeof(float));
    float* pr = (float*)malloc((size_t)M * sizeof(float));
    if (!sim || !pr) { free(sim); free(pr); return 0.0f; }
    for (int i = 0; i < B; i++) {
        for (int j = 0; j < M; j++) {
            float dot = 0.0f;
            for (int k = 0; k < d; k++) dot += Q[i * d + k] * D[j * d + k];
            sim[i * M + j] = dot * inv_t;
        }
    }
    float loss = 0.0f, sc = weight / (float)B;
    for (int i = 0; i < B; i++) {
        float mx = -1e30f;
        for (int j = 0; j < M; j++) if (sim[i * M + j] > mx) mx = sim[i * M + j];
        float se = 0.0f;
        for (int j = 0; j < M; j++) { pr[j] = expf(sim[i * M + j] - mx); se += pr[j]; }
        for (int j = 0; j < M; j++) pr[j] /= se;
        loss -= logf(pr[i] > 1e-12f ? pr[i] : 1e-12f);
        for (int j = 0; j < M; j++) {
            float gs = sc * (pr[j] - (j == i ? 1.0f : 0.0f)) * inv_t;
            for (int k = 0; k < d; k++) { dQ[i * d + k] += gs * D[j * d + k]; dD[j * d + k] += gs * Q[i * d + k]; }
        }
    }
    free(sim); free(pr);
    return (weight / (float)B) * loss;
}

static inline float sil_emb_infonce_grad(const float* Q, const float* P, int B, int d,
                                         float temp, float weight, float* dQ, float* dP) {
    float l1 = sil_emb_infonce_rect_grad(Q, P, B, B, d, temp, 0.5f * weight, dQ, dP);
    float l2 = sil_emb_infonce_rect_grad(P, Q, B, B, d, temp, 0.5f * weight, dP, dQ);
    return l1 + l2;
}

static inline float sil_emb_triplet_loss_core(const float* Q, const float* D, int B, int M, int d,
                                              float temp, float weight, float* dQ, float* dD) {
    if (M > B) {
        float l1 = sil_emb_infonce_rect_grad(Q, D, B, M, d, temp, 0.7f * weight, dQ, dD);
        float l2 = sil_emb_infonce_rect_grad(D, Q, B, B, d, temp, 0.3f * weight, dD, dQ);
        return l1 + l2;
    }
    return sil_emb_infonce_grad(Q, D, B, d, temp, weight, dQ, dD);
}

static inline float sil_emb_triplet_loss_and_grads(const SilEmbCache* qcs, const SilEmbCache* pcs,
                                                   const SilEmbCache* ncs, const uint8_t* has_n,
                                                   int B, int d, float temp, float mat_w, float bin_w,
                                                   float* dQ, float* dP, float* dN) {
    int n_neg = 0;
    if (ncs && has_n) for (int i = 0; i < B; i++) if (has_n[i]) n_neg++;
    int M = B + n_neg;
    int* nmap = (int*)malloc((size_t)(B > 0 ? B : 1) * sizeof(int));
    float* Q = (float*)malloc((size_t)B * (size_t)d * sizeof(float));
    float* D = (float*)malloc((size_t)M * (size_t)d * sizeof(float));
    float* dD = (float*)calloc((size_t)M * (size_t)d, sizeof(float));
    memset(dQ, 0, (size_t)B * (size_t)d * sizeof(float));
    memset(dP, 0, (size_t)B * (size_t)d * sizeof(float));
    if (dN) memset(dN, 0, (size_t)B * (size_t)d * sizeof(float));
    for (int i = 0; i < B; i++) {
        memcpy(Q + (size_t)i * (size_t)d, qcs[i].vec, (size_t)d * sizeof(float));
        memcpy(D + (size_t)i * (size_t)d, pcs[i].vec, (size_t)d * sizeof(float));
    }
    int wi = B;
    for (int i = 0; i < B; i++) {
        if (ncs && has_n && has_n[i]) {
            nmap[i] = wi;
            memcpy(D + (size_t)wi * (size_t)d, ncs[i].vec, (size_t)d * sizeof(float));
            wi++;
        } else nmap[i] = -1;
    }
    float loss = sil_emb_triplet_loss_core(Q, D, B, M, d, temp, 1.0f, dQ, dD);
    if (mat_w > 0.0f && d >= 16) {
        int m_dims[4];
        int n_sub = 0;
        if (d >= 128) {
            static const int cand[3] = { 64, 128, 256 };
            for (int ci = 0; ci < 3; ci++) if (cand[ci] < d) m_dims[n_sub++] = cand[ci];
        } else {
            m_dims[n_sub++] = d / 2;
        }
        float sub_w = mat_w / (float)(n_sub > 0 ? n_sub : 1);
        float* nq = (float*)calloc((size_t)B, sizeof(float));
        float* nd = (float*)calloc((size_t)M, sizeof(float));
        for (int mi = 0; mi < n_sub; mi++) {
            int dm = m_dims[mi];
            float* Qm = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
            float* Dm = (float*)calloc((size_t)M * (size_t)dm, sizeof(float));
            float* dQm = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
            float* dDm = (float*)calloc((size_t)M * (size_t)dm, sizeof(float));
            if (Qm && Dm && dQm && dDm && nq && nd) {
                for (int i = 0; i < B; i++) {
                    float s = 0.0f; for (int k = 0; k < dm; k++) s += Q[i * d + k] * Q[i * d + k];
                    nq[i] = sqrtf(s);
                    for (int k = 0; k < dm; k++) Qm[i * dm + k] = (nq[i] > 1e-12f) ? (Q[i * d + k] / nq[i]) : 0.0f;
                }
                for (int j = 0; j < M; j++) {
                    float s = 0.0f; for (int k = 0; k < dm; k++) s += D[j * d + k] * D[j * d + k];
                    nd[j] = sqrtf(s);
                    for (int k = 0; k < dm; k++) Dm[j * dm + k] = (nd[j] > 1e-12f) ? (D[j * d + k] / nd[j]) : 0.0f;
                }
                loss += sil_emb_triplet_loss_core(Qm, Dm, B, M, dm, temp, sub_w, dQm, dDm);
                for (int i = 0; i < B; i++) {
                    float dot = 0.0f; for (int k = 0; k < dm; k++) dot += Qm[i * dm + k] * dQm[i * dm + k];
                    for (int k = 0; k < dm; k++) if (nq[i] > 1e-12f) dQ[i * d + k] += (dQm[i * dm + k] - Qm[i * dm + k] * dot) / nq[i];
                }
                for (int j = 0; j < M; j++) {
                    float dot = 0.0f; for (int k = 0; k < dm; k++) dot += Dm[j * dm + k] * dDm[j * dm + k];
                    for (int k = 0; k < dm; k++) if (nd[j] > 1e-12f) dD[j * d + k] += (dDm[j * dm + k] - Dm[j * dm + k] * dot) / nd[j];
                }
            }
            free(Qm); free(Dm); free(dQm); free(dDm);
        }
        free(nq); free(nd);
    }
    if (bin_w > 0.0f) {
        float inv_sd = 1.0f / sqrtf((float)d), bw = bin_w / (float)B, bs = 2.0f * bw;
        for (int i = 0; i < B * d; i++) {
            float sq = (Q[i] >= 0.0f) ? inv_sd : -inv_sd, eq = Q[i] - sq;
            loss += bw * eq * eq; dQ[i] += bs * eq;
        }
        for (int j = 0; j < M * d; j++) {
            float sd = (D[j] >= 0.0f) ? inv_sd : -inv_sd, ed = D[j] - sd;
            loss += bw * ed * ed; dD[j] += bs * ed;
        }
    }
    memcpy(dP, dD, (size_t)B * (size_t)d * sizeof(float));
    if (dN) for (int i = 0; i < B; i++) if (nmap[i] >= 0) memcpy(dN + (size_t)i * (size_t)d, dD + (size_t)nmap[i] * (size_t)d, (size_t)d * sizeof(float));
    free(nmap); free(Q); free(D); free(dD);
    return loss;
}

static inline float sil_emb_max_diff_model(const SilEmbModel* a, const SilEmbModel* b) {
    const SilEmbHeader* h = &a->hdr;
    size_t L = (size_t)h->n_layers, d = (size_t)h->d_model, ff = (size_t)h->d_ff, V = (size_t)h->vocab_size;
    float mx = 0.0f, df;
    for (size_t i = 0; i < V * d; i++) if ((df = fabsf(a->tok_emb[i] - b->tok_emb[i])) > mx) mx = df;
    for (size_t i = 0; i < L * d; i++) {
        if ((df = fabsf(a->ln1[i] - b->ln1[i])) > mx) mx = df;
        if ((df = fabsf(a->ln2[i] - b->ln2[i])) > mx) mx = df;
    }
    for (size_t i = 0; i < L * d * d; i++) {
        if ((df = fabsf(a->wq[i] - b->wq[i])) > mx) mx = df;
        if ((df = fabsf(a->wk[i] - b->wk[i])) > mx) mx = df;
        if ((df = fabsf(a->wv[i] - b->wv[i])) > mx) mx = df;
        if ((df = fabsf(a->wo[i] - b->wo[i])) > mx) mx = df;
    }
    for (size_t i = 0; i < L * ff * d; i++) {
        if ((df = fabsf(a->w1[i] - b->w1[i])) > mx) mx = df;
        if ((df = fabsf(a->w3[i] - b->w3[i])) > mx) mx = df;
        if ((df = fabsf(a->w2[i] - b->w2[i])) > mx) mx = df;
    }
    for (size_t i = 0; i < d; i++) if ((df = fabsf(a->ln_f[i] - b->ln_f[i])) > mx) mx = df;
    return mx;
}

static inline int sil_emb_train_self_test(void) {
    printf("  [GRAD-CHECK] Running finite-diff (pair + hard-neg triplet) + overfit + MT/ST checks...\n");
    SilEmbModel* m = sil_emb_create_synthetic(2, 16, 2, 32, 64, 16, 99u);
    SilEmbModel* g = sil_emb_clone_zero(m);
    SilEmbModel* g_mt = sil_emb_clone_zero(m);
    SilEmbModel* tw[4];
    for (int t = 0; t < 4; t++) tw[t] = m ? sil_emb_clone_layer_grads(m) : NULL;
    if (!m || !g || !g_mt || !tw[0] || !tw[1] || !tw[2] || !tw[3]) {
        for (int t = 0; t < 4; t++) sil_emb_free(tw[t]);
        sil_emb_free(m); sil_emb_free(g); sil_emb_free(g_mt); return 1;
    }
    int32_t qt[2][4] = { { 3, 7, 11, 15 }, { 21, 25, 29, 33 } };
    int32_t pt[2][4] = { { 4, 8, 12, 16 }, { 22, 26, 30, 34 } };
    int32_t nt_t[2][4] = { { 5, 9, 13, 17 }, { 23, 27, 31, 35 } };
    uint8_t hn2[2] = { 1u, 1u };
    SilEmbCache qcs[2], pcs[2], ncs[2];
    float dQ[32], dP[32], dN[32], eps = 1e-3f;
    int ok_grad = 1;
    for (int mode = 0; mode < 2; mode++) {
        sil_emb_zero_model(g);
        for (int i = 0; i < 2; i++) {
            sil_emb_fwd_cache(m, qt[i], 4, &qcs[i]);
            sil_emb_fwd_cache(m, pt[i], 4, &pcs[i]);
            if (mode) sil_emb_fwd_cache(m, nt_t[i], 4, &ncs[i]);
        }
        (void)sil_emb_triplet_loss_and_grads(qcs, pcs, mode ? ncs : NULL, mode ? hn2 : NULL,
                                             2, 16, 0.1f, 0.5f, 0.05f, dQ, dP, mode ? dN : NULL);
        for (int i = 0; i < 2; i++) {
            sil_emb_bwd_cache(m, &qcs[i], dQ + i * 16, g);
            sil_emb_bwd_cache(m, &pcs[i], dP + i * 16, g);
            if (mode) sil_emb_bwd_cache(m, &ncs[i], dN + i * 16, g);
            sil_emb_cache_free(&qcs[i]); sil_emb_cache_free(&pcs[i]); if (mode) sil_emb_cache_free(&ncs[i]);
        }
        float max_rel = 0.0f;
        float* ptrs[4] = { &m->tok_emb[3 * 16 + 2], &m->wq[5], &m->w1[7], &m->ln_f[1] };
        float  agrs[4] = { g->tok_emb[3 * 16 + 2],  g->wq[5],  g->w1[7],  g->ln_f[1] };
        for (int p = 0; p < 4; p++) {
            float orig = *ptrs[p], lp = 0.0f, lm = 0.0f;
            for (int sg = -1; sg <= 1; sg += 2) {
                *ptrs[p] = orig + (float)sg * eps;
                for (int i = 0; i < 2; i++) {
                    sil_emb_fwd_cache(m, qt[i], 4, &qcs[i]);
                    sil_emb_fwd_cache(m, pt[i], 4, &pcs[i]);
                    if (mode) sil_emb_fwd_cache(m, nt_t[i], 4, &ncs[i]);
                }
                float lv = sil_emb_triplet_loss_and_grads(qcs, pcs, mode ? ncs : NULL, mode ? hn2 : NULL,
                                                          2, 16, 0.1f, 0.5f, 0.05f, dQ, dP, mode ? dN : NULL);
                for (int i = 0; i < 2; i++) { sil_emb_cache_free(&qcs[i]); sil_emb_cache_free(&pcs[i]); if (mode) sil_emb_cache_free(&ncs[i]); }
                if (sg > 0) lp = lv; else lm = lv;
            }
            *ptrs[p] = orig;
            float num = (lp - lm) / (2.0f * eps), denom = fabsf(num) + fabsf(agrs[p]);
            float rel = (denom > 1e-5f) ? (fabsf(num - agrs[p]) / denom) : 0.0f;
            if (rel > max_rel) max_rel = rel;
        }
        int ok = (max_rel < 1e-2f);
        if (!ok) ok_grad = 0;
        printf("  [%s] finite-diff %s | max_rel_err=%.2e\n",
               ok ? "PASS" : "FAIL", mode ? "hard-neg triplet (B=2,M=4)" : "pair InfoNCE (B=2)", max_rel);
    }

    char norm_out[256];
    sil_emb_normalize_text("[Wiki | United Nations] The UN Charter.", norm_out, sizeof(norm_out), 1);
    int ok_norm = (strcmp(norm_out, "united nations: the un charter.") == 0);
    printf("  [%s] header+lowercase normalize | got=\"%s\"\n", ok_norm ? "PASS" : "FAIL", norm_out);

    /* Multi-dim Matryoshka finite-diff check at d=192 -> active sub-dims {64, 128} */
    int ok_mat = 0;
    {
        const int dm = 192;
        SilEmbCache mq[2], mp[2], mn[2];
        float mdQ[2 * 192], mdP[2 * 192], mdN[2 * 192], m_eps = 1e-3f;
        memset(mq, 0, sizeof(mq)); memset(mp, 0, sizeof(mp)); memset(mn, 0, sizeof(mn));
        for (int i = 0; i < 2; i++) {
            mq[i].vec = (float*)calloc((size_t)dm, sizeof(float));
            mp[i].vec = (float*)calloc((size_t)dm, sizeof(float));
            mn[i].vec = (float*)calloc((size_t)dm, sizeof(float));
            float sq = 0.0f, sp = 0.0f, sn = 0.0f;
            for (int k = 0; k < dm; k++) {
                mq[i].vec[k] = sinf((float)(k * 3 + i * 17 + 1) * 0.19f);
                mp[i].vec[k] = cosf((float)(k * 5 + i * 11 + 2) * 0.13f);
                mn[i].vec[k] = sinf((float)(k * 7 + i * 23 + 3) * 0.11f);
                sq += mq[i].vec[k] * mq[i].vec[k]; sp += mp[i].vec[k] * mp[i].vec[k]; sn += mn[i].vec[k] * mn[i].vec[k];
            }
            for (int k = 0; k < dm; k++) { mq[i].vec[k] /= sqrtf(sq); mp[i].vec[k] /= sqrtf(sp); mn[i].vec[k] /= sqrtf(sn); }
        }
        (void)sil_emb_triplet_loss_and_grads(mq, mp, mn, hn2, 2, dm, 0.1f, 0.6f, 0.05f, mdQ, mdP, mdN);
        static const int probe[3] = { 5, 90, 160 }; /* exercises 64, 128, and full-only */
        float m_rel = 0.0f;
        for (int pi = 0; pi < 3; pi++) {
            int idx = probe[pi];
            float orig = mq[0].vec[idx], lp = 0.0f, lm = 0.0f, ag = mdQ[idx];
            mq[0].vec[idx] = orig + m_eps;
            lp = sil_emb_triplet_loss_and_grads(mq, mp, mn, hn2, 2, dm, 0.1f, 0.6f, 0.05f, mdP, mdN, NULL);
            mq[0].vec[idx] = orig - m_eps;
            lm = sil_emb_triplet_loss_and_grads(mq, mp, mn, hn2, 2, dm, 0.1f, 0.6f, 0.05f, mdP, mdN, NULL);
            mq[0].vec[idx] = orig;
            float num = (lp - lm) / (2.0f * m_eps), den = fabsf(num) + fabsf(ag);
            float rel = (den > 1e-5f) ? (fabsf(num - ag) / den) : 0.0f;
            if (rel > m_rel) m_rel = rel;
        }
        ok_mat = (m_rel < 1e-2f);
        printf("  [%s] finite-diff multi-dim Matryoshka (d=192 -> {64,128}) | max_rel_err=%.2e\n",
               ok_mat ? "PASS" : "FAIL", m_rel);
        for (int i = 0; i < 2; i++) { free(mq[i].vec); free(mp[i].vec); free(mn[i].vec); }
    }

    SilEmbCache pq[8], pp[8], pn[8];
    uint8_t hn8[8] = { 1, 0, 1, 1, 0, 1, 1, 1 }, seen[64] = { 0 };
    int32_t touched[64]; int n_touched = 0;
    float pdQ[128], pdP[128], pdN[128];
    sil_emb_zero_model(g); sil_emb_zero_model(g_mt);
    for (int i = 0; i < 8; i++) {
        int32_t q8[4] = { 1 + i * 3, 2 + i * 3, 3 + i * 3, 4 + i * 3 };
        int32_t p8[4] = { 30 + i * 3, 31 + i * 3, 32 + i * 3, 33 + i * 3 };
        int32_t n8[4] = { 10 + i * 2, 11 + i * 2, 12 + i * 2, 13 + i * 2 };
        sil_emb_fwd_cache(m, q8, 4, &pq[i]); sil_emb_fwd_cache(m, p8, 4, &pp[i]);
        if (hn8[i]) sil_emb_fwd_cache(m, n8, 4, &pn[i]);
    }
    (void)sil_emb_triplet_loss_and_grads(pq, pp, pn, hn8, 8, 16, 0.1f, 0.5f, 0.05f, pdQ, pdP, pdN);
    for (int i = 0; i < 8; i++) {
        sil_emb_bwd_cache(m, &pq[i], pdQ + i * 16, g);
        sil_emb_bwd_cache(m, &pp[i], pdP + i * 16, g);
        if (hn8[i]) sil_emb_bwd_cache(m, &pn[i], pdN + i * 16, g);
    }
    sil_emb_bwd_batch_mt(m, pq, pp, pn, hn8, pdQ, pdP, pdN, 8, g_mt, tw, 4, seen, touched, &n_touched);
    for (int i = 0; i < 8; i++) { sil_emb_cache_free(&pq[i]); sil_emb_cache_free(&pp[i]); if (hn8[i]) sil_emb_cache_free(&pn[i]); }
    float mt_diff = sil_emb_max_diff_model(g, g_mt);
    int ok_mt = (mt_diff < 1e-5f);
    printf("  [%s] MT(4 thr) vs ST triplet sparse grad parity | max_abs_diff=%.2e touched=%d\n",
           ok_mt ? "PASS" : "FAIL", mt_diff, n_touched);

    SilEmbModel* a1 = sil_emb_clone_zero(m); SilEmbModel* a2 = sil_emb_clone_zero(m);
    float l_init = 0.0f, l_end = 0.0f;
    for (int it = 1; it <= 30; it++) {
        sil_emb_zero_model(g);
        for (int i = 0; i < 8; i++) {
            int32_t q8[4] = { 1 + i * 3, 2 + i * 3, 3 + i * 3, 4 + i * 3 };
            int32_t p8[4] = { 30 + i * 3, 31 + i * 3, 32 + i * 3, 33 + i * 3 };
            int32_t n8[4] = { 10 + i * 2, 11 + i * 2, 12 + i * 2, 13 + i * 2 };
            sil_emb_fwd_cache(m, q8, 4, &pq[i]); sil_emb_fwd_cache(m, p8, 4, &pp[i]);
            if (hn8[i]) sil_emb_fwd_cache(m, n8, 4, &pn[i]);
        }
        float lv = sil_emb_triplet_loss_and_grads(pq, pp, pn, hn8, 8, 16, 0.1f, 0.5f, 0.05f, pdQ, pdP, pdN);
        if (it == 1) l_init = lv;
        l_end = lv;
        sil_emb_bwd_batch_mt(m, pq, pp, pn, hn8, pdQ, pdP, pdN, 8, g, tw, 4, seen, touched, &n_touched);
        for (int i = 0; i < 8; i++) { sil_emb_cache_free(&pq[i]); sil_emb_cache_free(&pp[i]); if (hn8[i]) sil_emb_cache_free(&pn[i]); }
        sil_emb_adamw_update_mt(m, g, a1, a2, touched, n_touched, it, 0.03f, 0.0f, 1.0f, 2);
        sil_emb_zero_touched_tok(g->tok_emb, 16, seen, touched, n_touched);
    }
    int ok_ovf = (l_end < 0.25f * l_init);
    printf("  [%s] synthetic 8-triplet overfit | init=%.3f final=%.3f\n",
           ok_ovf ? "PASS" : "FAIL", l_init, l_end);
    for (int t = 0; t < 4; t++) sil_emb_free(tw[t]);
    sil_emb_free(m); sil_emb_free(g); sil_emb_free(g_mt); sil_emb_free(a1); sil_emb_free(a2);
    return (ok_grad && ok_norm && ok_mat && ok_mt && ok_ovf) ? 0 : 1;
}

static inline int sil_emb_train_run(const char* train_bin, const char* val_bin,
                                    const char* out_path, const SilEmbTrainCfg* cfg) {
    SilEmbDataSet tr, va;
    if (sil_embd_load(train_bin, &tr) != 0 || tr.hdr.n_pairs == 0u) {
        fprintf(stderr, "[EMB-TRAIN] Failed to load train bin: %s\n", train_bin); return 1;
    }
    int has_val = (val_bin && val_bin[0] && sil_embd_load(val_bin, &va) == 0 && va.hdr.n_pairs > 0u);
    int is_v2 = (tr.hdr.version == SIL_EMBD_VERSION_V2) ? 1 : 0;
    int vsz = (int)tr.hdr.vocab_size;
    int ms = (cfg->max_seq > 0 && cfg->max_seq <= (int)tr.hdr.max_seq) ? cfg->max_seq : (int)tr.hdr.max_seq;
    int B = (cfg->batch > 0 && (uint32_t)cfg->batch <= tr.hdr.n_pairs) ? cfg->batch : 16;
    int nt = (cfg->n_threads > 0) ? cfg->n_threads : 1;
    if (nt > 32) nt = 32;
    SilEmbModel* m = NULL;
    if (cfg->resume_path && cfg->resume_path[0]) {
        m = sil_emb_load(cfg->resume_path);
        if (!m || m->hdr.vocab_size != vsz || m->hdr.max_seq < ms) {
            fprintf(stderr, "[EMB-TRAIN] Invalid --resume checkpoint: %s\n", cfg->resume_path);
            sil_emb_free(m); sil_embd_free(&tr); if (has_val) sil_embd_free(&va); return 1;
        }
        ms = (ms < m->hdr.max_seq) ? ms : m->hdr.max_seq;
    } else {
        m = sil_emb_create_synthetic(cfg->n_layers, cfg->d_model, cfg->n_heads, cfg->d_ff, vsz, ms, cfg->seed);
    }
    if (m && cfg->lowercase) m->hdr.flags |= SIL_EMB_FLAG_LOWERCASE;
    int dm = m ? m->hdr.d_model : cfg->d_model;
    SilEmbModel* g = m ? sil_emb_clone_zero(m) : NULL;
    SilEmbModel* a1 = m ? sil_emb_clone_zero(m) : NULL;
    SilEmbModel* a2 = m ? sil_emb_clone_zero(m) : NULL;
    SilEmbModel* tg[32]; memset(tg, 0, sizeof(tg));
    int tw_ok = 1;
    if (m) { for (int t = 0; t < nt; t++) { tg[t] = sil_emb_clone_layer_grads(m); if (!tg[t]) tw_ok = 0; } }
    uint32_t* perm = (uint32_t*)malloc((size_t)tr.hdr.n_pairs * sizeof(uint32_t));
    uint32_t* bidx = (uint32_t*)malloc((size_t)B * sizeof(uint32_t));
    uint8_t* seen = (uint8_t*)calloc((size_t)vsz, 1u);
    int32_t* touched = (int32_t*)malloc((size_t)vsz * sizeof(int32_t));
    SilEmbCache* qcs = (SilEmbCache*)calloc((size_t)B, sizeof(SilEmbCache));
    SilEmbCache* pcs = (SilEmbCache*)calloc((size_t)B, sizeof(SilEmbCache));
    SilEmbCache* ncs = is_v2 ? (SilEmbCache*)calloc((size_t)B, sizeof(SilEmbCache)) : NULL;
    uint8_t* has_n = is_v2 ? (uint8_t*)calloc((size_t)B, 1u) : NULL;
    float* dQ = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
    float* dP = (float*)calloc((size_t)B * (size_t)dm, sizeof(float));
    float* dN = is_v2 ? (float*)calloc((size_t)B * (size_t)dm, sizeof(float)) : NULL;
    if (!m || !g || !a1 || !a2 || !tw_ok || !perm || !bidx || !seen || !touched || !qcs || !pcs || !dQ || !dP || (is_v2 && (!ncs || !has_n || !dN))) {
        for (int t = 0; t < nt; t++) sil_emb_free(tg[t]);
        free(perm); free(bidx); free(seen); free(touched); free(qcs); free(pcs); free(ncs); free(has_n); free(dQ); free(dP); free(dN);
        sil_emb_free(m); sil_emb_free(g); sil_emb_free(a1); sil_emb_free(a2);
        sil_embd_free(&tr); if (has_val) sil_embd_free(&va); return 1;
    }
    uint32_t rng = cfg->seed ? cfg->seed : 2026u, cursor = 0u;
    for (uint32_t i = 0; i < tr.hdr.n_pairs; i++) perm[i] = i;
    sil_emb_shuffle_u32(perm, tr.hdr.n_pairs, &rng);
    int epoch = 1, warmup = (cfg->n_iters / 20 > 0) ? (cfg->n_iters / 20) : 1;
    if (warmup > 200) warmup = 200;
    float best_score = -1.0f, min_lr = cfg->lr * 0.05f;
    double t0 = sil_now_sec();
    printf("[EMB-TRAIN] Pure C99 AVX2 | fmt=v%u lower=%d | L=%d d=%d h=%d ff=%d V=%d S=%d | B=%d iters=%d thr=%d | lr=%.2e wd=%.3f temp=%.3f mat=%.2f bin=%.2f | tr=%u va=%u\n",
           tr.hdr.version, (m->hdr.flags & SIL_EMB_FLAG_LOWERCASE) ? 1 : 0, m->hdr.n_layers, dm, m->hdr.n_heads, m->hdr.d_ff,
           vsz, ms, B, cfg->n_iters, nt, cfg->lr, cfg->wd, cfg->temp, cfg->mat_w, cfg->bin_w,
           tr.hdr.n_pairs, has_val ? va.hdr.n_pairs : 0u);
    fflush(stdout);
    for (int it = 1; it <= cfg->n_iters; it++) {
        float lr_now = (it <= warmup) ? (cfg->lr * (float)it / (float)warmup)
            : (min_lr + 0.5f * (cfg->lr - min_lr) * (1.0f + cosf(3.14159265f * (float)(it - warmup) / (float)(cfg->n_iters - warmup + 1))));
        if (cursor + (uint32_t)B > tr.hdr.n_pairs) { sil_emb_shuffle_u32(perm, tr.hdr.n_pairs, &rng); cursor = 0u; epoch++; }
        for (int i = 0; i < B; i++) bidx[i] = perm[cursor++];
        sil_emb_fwd_batch_mt(m, &tr, bidx, qcs, pcs, ncs, has_n, B, ms, nt);
        float loss = sil_emb_triplet_loss_and_grads(qcs, pcs, ncs, has_n, B, dm, cfg->temp, cfg->mat_w, cfg->bin_w, dQ, dP, dN);
        int n_touched = 0;
        sil_emb_bwd_batch_mt(m, qcs, pcs, ncs, has_n, dQ, dP, dN, B, g, tg, nt, seen, touched, &n_touched);
        for (int i = 0; i < B; i++) {
            sil_emb_cache_free(&qcs[i]); sil_emb_cache_free(&pcs[i]);
            if (is_v2 && has_n[i]) sil_emb_cache_free(&ncs[i]);
        }
        sil_emb_adamw_update_mt(m, g, a1, a2, touched, n_touched, it, lr_now, cfg->wd, 1.0f, nt);
        sil_emb_zero_touched_tok(g->tok_emb, dm, seen, touched, n_touched);
        if (it == 1 || it == cfg->n_iters || (cfg->eval_every > 0 && (it % cfg->eval_every) == 0)) {
            float mrr = 0.0f, r1 = 0.0f, hn_acc = -1.0f;
            if (has_val) sil_emb_eval_mrr_mt(m, &va, 500, nt, &mrr, &r1, &hn_acc);
            float score = (hn_acc >= 0.0f) ? (0.5f * mrr + 0.5f * hn_acc) : mrr;
            double dt = sil_now_sec() - t0;
            if (hn_acc >= 0.0f)
                printf("  [EMB-IT] %5d/%d ep=%d | loss=%.4f | lr=%.2e | val_mrr10=%.4f r@1=%.3f hn_acc=%.3f | %.2f it/s | %.1fs\n",
                       it, cfg->n_iters, epoch, loss, lr_now, mrr, r1, hn_acc, (dt > 0.0) ? ((double)it / dt) : 0.0, dt);
            else
                printf("  [EMB-IT] %5d/%d ep=%d | loss=%.4f | lr=%.2e | val_mrr10=%.4f r@1=%.3f | %.2f it/s | %.1fs\n",
                       it, cfg->n_iters, epoch, loss, lr_now, mrr, r1, (dt > 0.0) ? ((double)it / dt) : 0.0, dt);
            fflush(stdout);
            if (!has_val || score >= best_score) { best_score = score; sil_emb_save_atomic(m, out_path); }
        }
    }
    for (int t = 0; t < nt; t++) sil_emb_free(tg[t]);
    free(perm); free(bidx); free(seen); free(touched); free(qcs); free(pcs); free(ncs); free(has_n); free(dQ); free(dP); free(dN);
    sil_emb_free(m); sil_emb_free(g); sil_emb_free(a1); sil_emb_free(a2);
    sil_embd_free(&tr); if (has_val) sil_embd_free(&va);
    return 0;
}

#endif
