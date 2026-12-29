#ifndef SIL_SIEVE_ATTN_H
#define SIL_SIEVE_ATTN_H

/* SIEVE: Estimate-Aware Clustering in the Query-Induced Space for Sparse Attention
 * (arXiv:2612.40324, ICLR 2027)
 *
 * Pure ISO C99 header-only CPU reference prototype (C & C++ compatible, zero GPU/OS deps).
 * Clusters KV keys under a regularized query second-moment metric (Sigma = E[q q^T] + reg*I)
 * using Cholesky whitening (k_tilde = L^T k) and query-induced importance weights so high-logit
 * needle keys are not diluted by orthogonal-subspace distractors. Decode-time scoring uses
 * original-space weighted centroids q^T c_j with zero extra whitening cost.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int     n_keys;
    int     dim;
    int     n_clusters;
    float*  centroids;    /* [n_clusters * dim] original-space weighted centroids */
    int*    assign;       /* [n_keys] cluster index per key */
    int*    counts;       /* [n_clusters] keys assigned to cluster */
    int*    offsets;      /* [n_clusters + 1] CSR offsets into members */
    int*    members;      /* [n_keys] CSR key indices sorted by cluster */
    float*  weights;      /* [n_keys] bounded query-induced importance weights */
} SilSieveIndex;

static inline uint32_t sil_sieve_rng_next(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}
static inline float sil_sieve_rng_uni(uint32_t* s) {
    return (float)(sil_sieve_rng_next(s) & 0xFFFFFFu) / (float)0x1000000u;
}
static inline float sil_sieve_rng_gauss(uint32_t* s) {
    float u1 = sil_sieve_rng_uni(s);
    float u2 = sil_sieve_rng_uni(s);
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}
static inline void sil_sieve_free(SilSieveIndex* idx) {
    if (!idx) return;
    free(idx->centroids); free(idx->assign); free(idx->counts);
    free(idx->offsets); free(idx->members); free(idx->weights);
    memset(idx, 0, sizeof(*idx));
}

/* Computes query mean [d] and lower-triangular Cholesky factor L [d*d] of Sigma = E[q q^T] + reg*I. */
static inline int sil_sieve_fit_metric(const float* queries, int n_q, int d, float reg,
                                       float* mean_out, float* chol_out) {
    if (!queries || n_q <= 0 || d <= 0 || !mean_out || !chol_out) return -1;
    double* sigma = (double*)calloc((size_t)d * (size_t)d, sizeof(double));
    double* mu = (double*)calloc((size_t)d, sizeof(double));
    if (!sigma || !mu) { free(sigma); free(mu); return -1; }

    for (int i = 0; i < n_q; i++) {
        const float* q = queries + (size_t)i * (size_t)d;
        for (int r = 0; r < d; r++) {
            double qr = (double)q[r];
            mu[r] += qr;
            for (int c = 0; c <= r; c++) {
                sigma[(size_t)r * (size_t)d + (size_t)c] += qr * (double)q[c];
            }
        }
    }
    double inv_n = 1.0 / (double)n_q;
    for (int r = 0; r < d; r++) {
        mean_out[r] = (float)(mu[r] * inv_n);
        for (int c = 0; c <= r; c++) {
            double v = sigma[(size_t)r * (size_t)d + (size_t)c] * inv_n;
            if (r == c) v += (double)((reg > 1e-6f) ? reg : 1e-6f);
            sigma[(size_t)r * (size_t)d + (size_t)c] = v;
        }
    }
    /* Lower-triangular Cholesky: Sigma = L * L^T */
    memset(chol_out, 0, (size_t)d * (size_t)d * sizeof(float));
    for (int r = 0; r < d; r++) {
        for (int c = 0; c <= r; c++) {
            double sum = sigma[(size_t)r * (size_t)d + (size_t)c];
            for (int k = 0; k < c; k++) {
                sum -= (double)chol_out[(size_t)r * (size_t)d + (size_t)k] *
                       (double)chol_out[(size_t)c * (size_t)d + (size_t)k];
            }
            if (r == c) {
                if (sum < 1e-12) sum = 1e-12;
                chol_out[(size_t)r * (size_t)d + (size_t)c] = (float)sqrt(sum);
            } else {
                float diag = chol_out[(size_t)c * (size_t)d + (size_t)c];
                chol_out[(size_t)r * (size_t)d + (size_t)c] = (float)(sum / (double)diag);
            }
        }
    }
    free(sigma);
    free(mu);
    return 0;
}

/* Whitens key vector: out = L^T * k (since L is lower-triangular, out[j] = sum_{r>=j} L[r,j] * k[r]). */
static inline void sil_sieve_whiten_key(const float* k, const float* chol_L, int d, float* out) {
    for (int j = 0; j < d; j++) {
        double acc = 0.0;
        for (int r = j; r < d; r++) {
            acc += (double)chol_L[(size_t)r * (size_t)d + (size_t)j] * (double)k[r];
        }
        out[j] = (float)acc;
    }
}

/* Builds CSR cluster index with weighted k-means++ in whitened space (NULL chol_L -> isotropic baseline). */
static inline int sil_sieve_build_index(const float* K, int T, int d, int n_clusters,
                                        const float* q_mean, const float* chol_L,
                                        float imp_temp, int max_iters, SilSieveIndex* out) {
    if (!K || T <= 0 || d <= 0 || n_clusters <= 0 || !out) return -1;
    if (n_clusters > T) n_clusters = T;
    if (max_iters < 1) max_iters = 1;
    memset(out, 0, sizeof(*out));
    out->n_keys = T;
    out->dim = d;
    out->n_clusters = n_clusters;

    size_t kd_sz = (size_t)T * (size_t)d;
    size_t cd_sz = (size_t)n_clusters * (size_t)d;
    float* wk = (float*)malloc(kd_sz * sizeof(float));
    float* wc = (float*)malloc(cd_sz * sizeof(float));
    float* d2 = (float*)malloc((size_t)T * sizeof(float));
    float* wsum = (float*)malloc((size_t)n_clusters * sizeof(float));
    float* scores = (float*)malloc((size_t)T * sizeof(float));
    out->centroids = (float*)calloc(cd_sz, sizeof(float));
    out->assign = (int*)calloc((size_t)T, sizeof(int));
    out->counts = (int*)calloc((size_t)n_clusters, sizeof(int));
    out->offsets = (int*)calloc((size_t)(n_clusters + 1), sizeof(int));
    out->members = (int*)calloc((size_t)T, sizeof(int));
    out->weights = (float*)malloc((size_t)T * sizeof(float));
    if (!wk || !wc || !d2 || !wsum || !scores ||
        !out->centroids || !out->assign || !out->counts ||
        !out->offsets || !out->members || !out->weights) {
        free(wk); free(wc); free(d2); free(wsum); free(scores);
        sil_sieve_free(out);
        return -1;
    }

    double sm = 0.0, sm2 = 0.0;
    for (int t = 0; t < T; t++) {
        const float* kt = K + (size_t)t * (size_t)d;
        float* wt = wk + (size_t)t * (size_t)d;
        if (chol_L) {
            sil_sieve_whiten_key(kt, chol_L, d, wt);
        } else {
            memcpy(wt, kt, (size_t)d * sizeof(float));
        }
        double n2 = 0.0, md = 0.0;
        for (int j = 0; j < d; j++) {
            n2 += (double)wt[j] * (double)wt[j];
            if (q_mean) md += (double)q_mean[j] * (double)kt[j];
        }
        float sc = (float)(md + sqrt(n2));
        scores[t] = sc;
        sm += (double)sc;
        sm2 += (double)sc * (double)sc;
    }
    double mean_s = sm / (double)T;
    double var_s = (sm2 / (double)T) - mean_s * mean_s;
    double std_s = sqrt((var_s > 0.0) ? var_s : 0.0);
    for (int t = 0; t < T; t++) {
        if (imp_temp > 0.0f && chol_L) {
            double z = ((double)scores[t] - mean_s) / (std_s + 1e-6);
            double ex = (double)imp_temp * z;
            if (ex > 3.0) ex = 3.0;
            if (ex < -3.0) ex = -3.0;
            out->weights[t] = (float)exp(ex);
        } else {
            out->weights[t] = 1.0f;
        }
    }
    free(scores);

    /* Deterministic weighted k-means++ seeding in whitened space */
    uint32_t rng = 0x51E7E202u;
    int first = 0;
    float best_w = out->weights[0];
    for (int t = 1; t < T; t++) {
        if (out->weights[t] > best_w) { best_w = out->weights[t]; first = t; }
    }
    memcpy(wc, wk + (size_t)first * (size_t)d, (size_t)d * sizeof(float));
    for (int t = 0; t < T; t++) d2[t] = 1e30f;

    for (int c = 1; c < n_clusters; c++) {
        const float* prev = wc + (size_t)(c - 1) * (size_t)d;
        double tot = 0.0;
        for (int t = 0; t < T; t++) {
            const float* wt = wk + (size_t)t * (size_t)d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float df = wt[j] - prev[j];
                dist += df * df;
            }
            if (dist < d2[t]) d2[t] = dist;
            tot += (double)out->weights[t] * (double)d2[t];
        }
        int pick = c % T;
        if (tot > 1e-12) {
            double target = (double)sil_sieve_rng_uni(&rng) * tot;
            double acc = 0.0;
            for (int t = 0; t < T; t++) {
                acc += (double)out->weights[t] * (double)d2[t];
                if (acc >= target) { pick = t; break; }
            }
        }
        memcpy(wc + (size_t)c * (size_t)d, wk + (size_t)pick * (size_t)d, (size_t)d * sizeof(float));
    }

    for (int it = 0; it < max_iters; it++) {
        int changed = 0;
        for (int t = 0; t < T; t++) {
            const float* wt = wk + (size_t)t * (size_t)d;
            int best_c = 0;
            float best_d = 1e30f;
            for (int c = 0; c < n_clusters; c++) {
                const float* cc = wc + (size_t)c * (size_t)d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float df = wt[j] - cc[j];
                    dist += df * df;
                }
                if (dist < best_d) { best_d = dist; best_c = c; }
            }
            if (out->assign[t] != best_c) { out->assign[t] = best_c; changed++; }
        }
        memset(wc, 0, cd_sz * sizeof(float));
        memset(wsum, 0, (size_t)n_clusters * sizeof(float));
        for (int t = 0; t < T; t++) {
            int c = out->assign[t];
            float wt_val = out->weights[t];
            const float* wt = wk + (size_t)t * (size_t)d;
            float* cc = wc + (size_t)c * (size_t)d;
            wsum[c] += wt_val;
            for (int j = 0; j < d; j++) cc[j] += wt_val * wt[j];
        }
        for (int c = 0; c < n_clusters; c++) {
            if (wsum[c] > 1e-12f) {
                float inv = 1.0f / wsum[c];
                float* cc = wc + (size_t)c * (size_t)d;
                for (int j = 0; j < d; j++) cc[j] *= inv;
            }
        }
        if (it > 0 && changed == 0) break;
    }

    /* Accumulate original-space weighted centroids & CSR membership table */
    memset(out->centroids, 0, cd_sz * sizeof(float));
    memset(wsum, 0, (size_t)n_clusters * sizeof(float));
    memset(out->counts, 0, (size_t)n_clusters * sizeof(int));
    for (int t = 0; t < T; t++) {
        int c = out->assign[t];
        float wt_val = out->weights[t];
        const float* kt = K + (size_t)t * (size_t)d;
        float* oc = out->centroids + (size_t)c * (size_t)d;
        wsum[c] += wt_val;
        out->counts[c]++;
        for (int j = 0; j < d; j++) oc[j] += wt_val * kt[j];
    }
    for (int c = 0; c < n_clusters; c++) {
        out->offsets[c + 1] = out->offsets[c] + out->counts[c];
        if (wsum[c] > 1e-12f) {
            float inv = 1.0f / wsum[c];
            float* oc = out->centroids + (size_t)c * (size_t)d;
            for (int j = 0; j < d; j++) oc[j] *= inv;
        }
    }
    int* cur = (int*)malloc((size_t)n_clusters * sizeof(int));
    if (cur) {
        memcpy(cur, out->offsets, (size_t)n_clusters * sizeof(int));
        for (int t = 0; t < T; t++) out->members[cur[out->assign[t]]++] = t;
        free(cur);
    }

    free(wk); free(wc); free(d2); free(wsum);
    return 0;
}

static inline void sil_sieve_exact_subset_attn(const float* K, const float* V, int d,
                                               const float* q, const int* sel, int n_sel,
                                               float* out) {
    float inv_sq = 1.0f / sqrtf((float)d);
    float* sc = (float*)malloc((size_t)n_sel * sizeof(float));
    if (!sc) return;
    float mx = -1e30f;
    for (int i = 0; i < n_sel; i++) {
        const float* kt = K + (size_t)sel[i] * (size_t)d;
        double dot = 0.0;
        for (int j = 0; j < d; j++) dot += (double)q[j] * (double)kt[j];
        float v = (float)dot * inv_sq;
        sc[i] = v;
        if (v > mx) mx = v;
    }
    double denom = 0.0;
    for (int i = 0; i < n_sel; i++) {
        float p = expf(sc[i] - mx);
        sc[i] = p;
        denom += (double)p;
    }
    float inv_d = (denom > 0.0) ? (float)(1.0 / denom) : 0.0f;
    memset(out, 0, (size_t)d * sizeof(float));
    for (int i = 0; i < n_sel; i++) {
        float p = sc[i] * inv_d;
        const float* vt = V + (size_t)sel[i] * (size_t)d;
        for (int j = 0; j < d; j++) out[j] += p * vt[j];
    }
    free(sc);
}

static inline int sil_sieve_attend(const SilSieveIndex* idx, const float* K, const float* V,
                                   int T, int d, const float* q, int budget, int recent_win,
                                   float* out, int* out_selected) {
    if (!K || !V || !q || !out || T <= 0 || d <= 0) return -1;
    if (budget >= T || !idx) {
        int* all_ids = (int*)malloc((size_t)T * sizeof(int));
        if (!all_ids) return -1;
        for (int t = 0; t < T; t++) all_ids[t] = t;
        sil_sieve_exact_subset_attn(K, V, d, q, all_ids, T, out);
        free(all_ids);
        if (out_selected) *out_selected = T;
        return 0;
    }
    if (recent_win < 0) recent_win = 0;
    if (recent_win > budget) recent_win = budget;
    int C = idx->n_clusters;
    float* cscore = (float*)malloc((size_t)C * sizeof(float));
    int* corder = (int*)malloc((size_t)C * sizeof(int));
    uint8_t* mark = (uint8_t*)calloc((size_t)T, sizeof(uint8_t));
    int* sel = (int*)malloc((size_t)T * sizeof(int));
    if (!cscore || !corder || !mark || !sel) {
        free(cscore); free(corder); free(mark); free(sel);
        return -1;
    }
    for (int c = 0; c < C; c++) {
        const float* cc = idx->centroids + (size_t)c * (size_t)d;
        double dot = 0.0;
        for (int j = 0; j < d; j++) dot += (double)q[j] * (double)cc[j];
        cscore[c] = (float)dot;
        corder[c] = c;
    }
    for (int i = 1; i < C; i++) {
        int key = corder[i];
        float ks = cscore[key];
        int j = i - 1;
        while (j >= 0 && cscore[corder[j]] < ks) { corder[j + 1] = corder[j]; j--; }
        corder[j + 1] = key;
    }
    int n_sel = 0;
    int rec_start = T - recent_win;
    for (int t = rec_start; t < T; t++) { mark[t] = 1u; sel[n_sel++] = t; }
    for (int ci = 0; ci < C && n_sel < budget; ci++) {
        int c = corder[ci];
        for (int p = idx->offsets[c]; p < idx->offsets[c + 1] && n_sel < budget; p++) {
            int t = idx->members[p];
            if (!mark[t]) { mark[t] = 1u; sel[n_sel++] = t; }
        }
    }
    sil_sieve_exact_subset_attn(K, V, d, q, sel, n_sel, out);
    if (out_selected) *out_selected = n_sel;
    free(cscore); free(corder); free(mark); free(sel);
    return 0;
}

static inline int sil_sieve_run_ablation_test(int verbose) {
    enum { T = 512, D = 32, C = 32, N_FIT_Q = 128, N_TEST_Q = 32, N_NEEDLES = 8, BUDGET = 48, RECENT = 8 };
    uint32_t rng = 0x26124032u;
    float* K = (float*)calloc((size_t)T * D, sizeof(float));
    float* V = (float*)calloc((size_t)T * D, sizeof(float));
    float* Qfit = (float*)calloc((size_t)N_FIT_Q * D, sizeof(float));
    float* Qtest = (float*)calloc((size_t)N_TEST_Q * D, sizeof(float));
    int needle_pos[N_NEEDLES];
    for (int i = 0; i < N_NEEDLES; i++) needle_pos[i] = 32 + i * 52;

    /* Anisotropic queries: high energy in dims [0..3], tiny noise in [4..31] */
    for (int i = 0; i < N_FIT_Q; i++) {
        float* q = Qfit + (size_t)i * D;
        for (int j = 0; j < 4; j++) q[j] = 2.8f * sil_sieve_rng_gauss(&rng);
        for (int j = 4; j < D; j++) q[j] = 0.08f * sil_sieve_rng_gauss(&rng);
    }
    /* Distractor keys dominate orthogonal subspace [4..31] with 8 macro-clusters */
    for (int t = 0; t < T; t++) {
        float* k = K + (size_t)t * D;
        float* v = V + (size_t)t * D;
        int grp = t % 8;
        for (int j = 0; j < 4; j++) k[j] = 0.20f * sil_sieve_rng_gauss(&rng);
        for (int j = 4; j < D; j++) k[j] = 2.4f * ((j % 8 == grp) ? 1.0f : -0.35f) + 0.35f * sil_sieve_rng_gauss(&rng);
        for (int j = 0; j < D; j++) v[j] = 0.25f * sil_sieve_rng_gauss(&rng);
    }
    /* Plant 8 needle keys sharing distractor orthogonal coords but strong distinct signal in [0..3] */
    for (int i = 0; i < N_NEEDLES; i++) {
        float* k = K + (size_t)needle_pos[i] * D;
        float* v = V + (size_t)needle_pos[i] * D;
        int d0 = i % 4;
        float sgn = (i < 4) ? 1.0f : -1.0f;
        for (int j = 0; j < 4; j++) k[j] = (j == d0) ? (5.5f * sgn) : 0.05f;
        for (int j = 0; j < D; j++) v[j] = (j == (i % D)) ? 4.0f : 0.0f;
    }
    for (int i = 0; i < N_TEST_Q; i++) {
        float* q = Qtest + (size_t)i * D;
        int ni = i % N_NEEDLES;
        int d0 = ni % 4;
        float sgn = (ni < 4) ? 1.0f : -1.0f;
        for (int j = 0; j < 4; j++) q[j] = (j == d0) ? (11.0f * sgn) : 0.10f * sil_sieve_rng_gauss(&rng);
        for (int j = 4; j < D; j++) q[j] = 0.06f * sil_sieve_rng_gauss(&rng);
    }

    float mu[D], chol[D * D];
    sil_sieve_fit_metric(Qfit, N_FIT_Q, D, 1e-3f, mu, chol);
    SilSieveIndex idx_ang, idx_sieve;
    sil_sieve_build_index(K, T, D, C, NULL, NULL, 0.0f, 16, &idx_ang);
    sil_sieve_build_index(K, T, D, C, mu, chol, 1.5f, 16, &idx_sieve);

    float o_full[D], o_ang[D], o_sieve[D];
    double mse_ang = 0.0, mse_sieve = 0.0;
    float max_full_err = 0.0f;
    int hit_ang = 0, hit_sieve = 0;
    for (int i = 0; i < N_TEST_Q; i++) {
        const float* q = Qtest + (size_t)i * D;
        int np = needle_pos[i % N_NEEDLES];
        int n_sel_full = 0, n_sel_a = 0, n_sel_s = 0;
        sil_sieve_attend(&idx_sieve, K, V, T, D, q, T, RECENT, o_full, &n_sel_full);
        sil_sieve_attend(&idx_ang, K, V, T, D, q, BUDGET, RECENT, o_ang, &n_sel_a);
        sil_sieve_attend(&idx_sieve, K, V, T, D, q, BUDGET, RECENT, o_sieve, &n_sel_s);
        float o_ref[D];
        sil_sieve_attend(NULL, K, V, T, D, q, T, RECENT, o_ref, NULL);
        for (int j = 0; j < D; j++) {
            float ef = fabsf(o_full[j] - o_ref[j]);
            if (ef > max_full_err) max_full_err = ef;
            double da = (double)(o_ang[j] - o_full[j]);
            double ds = (double)(o_sieve[j] - o_full[j]);
            mse_ang += da * da;
            mse_sieve += ds * ds;
        }
        /* Check whether the needle key's assigned cluster is inside top-selected clusters */
        int ca = idx_ang.assign[np], cs = idx_sieve.assign[np];
        float s_ca = 0.0f, s_cs = 0.0f;
        for (int j = 0; j < D; j++) {
            s_ca += q[j] * idx_ang.centroids[(size_t)ca * D + j];
            s_cs += q[j] * idx_sieve.centroids[(size_t)cs * D + j];
        }
        int rank_a = 0, rank_s = 0;
        for (int c = 0; c < C; c++) {
            float sa = 0.0f, ss = 0.0f;
            for (int j = 0; j < D; j++) {
                sa += q[j] * idx_ang.centroids[(size_t)c * D + j];
                ss += q[j] * idx_sieve.centroids[(size_t)c * D + j];
            }
            if (sa > s_ca) rank_a++;
            if (ss > s_cs) rank_s++;
        }
        if (rank_a == 0) hit_ang++;
        if (rank_s == 0) hit_sieve++;
    }
    mse_ang /= (double)(N_TEST_Q * D);
    mse_sieve /= (double)(N_TEST_Q * D);
    float rec_ang = (float)hit_ang / (float)N_TEST_Q;
    float rec_sieve = (float)hit_sieve / (float)N_TEST_Q;

    int ok_exact = (max_full_err < 1e-6f);
    int ok_mse = (mse_sieve < 0.25 * mse_ang && mse_sieve < 1e-3);
    int ok_rec = (rec_sieve >= 0.90f && hit_sieve > hit_ang);
    if (verbose) {
        printf("  [%s] exact full-budget parity          | max_err=%.8f\n", ok_exact ? "PASS" : "FAIL", max_full_err);
        printf("  [%s] SIEVE vs isotropic k-means MSE    | sieve=%.6f ang=%.6f (%.1fx lower)\n",
               ok_mse ? "PASS" : "FAIL", mse_sieve, mse_ang, mse_ang / (mse_sieve + 1e-12));
        printf("  [%s] SIEVE needle cluster top-1 recall | sieve=%.1f%% (%d/%d) vs ang=%.1f%% (%d/%d)\n",
               ok_rec ? "PASS" : "FAIL", 100.0f * rec_sieve, hit_sieve, N_TEST_Q,
               100.0f * rec_ang, hit_ang, N_TEST_Q);
    }

    sil_sieve_free(&idx_ang);
    sil_sieve_free(&idx_sieve);
    free(K); free(V); free(Qfit); free(Qtest);
    return (ok_exact && ok_mse && ok_rec) ? 0 : 1;
}

#ifdef __cplusplus
}
#endif

#endif /* SIL_SIEVE_ATTN_H */
