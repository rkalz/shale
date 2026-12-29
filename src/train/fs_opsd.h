#ifndef SIL_FS_OPSD_H
#define SIL_FS_OPSD_H

/* FS-OPSD: Fork-Sensitive On-Policy Self-Distillation (arXiv:2612.42611)
 *
 * Pure ISO C99 header-only reference prototype (C & C++ compatible, zero external deps).
 * Separates entropy-gated source selection from target reshaping:
 *   - At high-entropy "fork" states, gate -> 0 so supervision comes from the unprivileged
 *     self-teacher (preserving exploration across competing valid continuations).
 *   - At low-entropy "lock" states, gate -> 1 so supervision comes from the solution-
 *     conditioned privileged self-teacher (sharpening accuracy without external teachers).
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
    float entropy_tau;    /* Normalized entropy H/log(V) midpoint in (0, 1) */
    float gate_sharpness; /* Sigmoid transition width (smaller = sharper fork/lock split) */
    float kl_clip;        /* Symmetric per-token advantage clip magnitude */
    float unpriv_scale;   /* Weight on unprivileged self-teacher advantage at fork states */
} SilFsOpsdCfg;

static inline SilFsOpsdCfg sil_fs_opsd_cfg_default(void) {
    SilFsOpsdCfg cfg;
    cfg.entropy_tau = 0.55f;
    cfg.gate_sharpness = 0.12f;
    cfg.kl_clip = 2.0f;
    cfg.unpriv_scale = 1.0f;
    return cfg;
}

static inline void sil_fs_opsd_softmax(const float* logits, int V, float* out_p) {
    float mx = logits[0];
    for (int i = 1; i < V; i++) {
        if (logits[i] > mx) mx = logits[i];
    }
    double denom = 0.0;
    for (int i = 0; i < V; i++) {
        float e = expf(logits[i] - mx);
        out_p[i] = e;
        denom += (double)e;
    }
    float inv = (denom > 0.0) ? (float)(1.0 / denom) : 0.0f;
    for (int i = 0; i < V; i++) out_p[i] *= inv;
}

/* Normalized Shannon entropy H(p) / log(V) in [0, 1] (vocab-size invariant). */
static inline float sil_fs_opsd_norm_entropy(const float* logits, int V) {
    if (!logits || V <= 1) return 0.0f;
    float mx = logits[0];
    for (int i = 1; i < V; i++) {
        if (logits[i] > mx) mx = logits[i];
    }
    double denom = 0.0;
    double weighted = 0.0;
    for (int i = 0; i < V; i++) {
        double d = (double)(logits[i] - mx);
        double e = exp(d);
        denom += e;
        weighted += e * d;
    }
    if (denom <= 0.0) return 0.0f;
    double h = log(denom) - (weighted / denom);
    if (h < 0.0) h = 0.0;
    double hn = h / log((double)V);
    if (hn > 1.0) hn = 1.0;
    return (float)hn;
}

/* Smooth gate in (0, 1): ~0 at high-entropy forks (unprivileged), ~1 at low-entropy locks (privileged). */
static inline float sil_fs_opsd_fork_gate(float norm_ent, const SilFsOpsdCfg* cfg) {
    float tau = cfg ? cfg->entropy_tau : 0.55f;
    float sharp = (cfg && cfg->gate_sharpness > 1e-4f) ? cfg->gate_sharpness : 0.12f;
    float x = (norm_ent - tau) / sharp;
    if (x > 20.0f) return 0.0f;
    if (x < -20.0f) return 1.0f;
    return 1.0f / (1.0f + expf(x));
}

/* Clipped per-token advantage compatible with Shale's GRPO tok_adv channel. */
static inline float sil_fs_opsd_token_adv(float lp_student, float lp_unpriv, float lp_priv,
                                          float norm_ent, const SilFsOpsdCfg* cfg) {
    float g = sil_fs_opsd_fork_gate(norm_ent, cfg);
    float us = cfg ? cfg->unpriv_scale : 1.0f;
    float clip = (cfg && cfg->kl_clip > 0.0f) ? cfg->kl_clip : 2.0f;
    float adv = g * (lp_priv - lp_student) + (1.0f - g) * us * (lp_unpriv - lp_student);
    if (adv > clip) adv = clip;
    if (adv < -clip) adv = -clip;
    return adv;
}

/* Convex blend of unprivileged and solution-conditioned self-teacher target distributions. */
static inline void sil_fs_opsd_blend_probs(const float* p_unpriv, const float* p_priv,
                                           int V, float gate, float* out_p) {
    float g = (gate < 0.0f) ? 0.0f : ((gate > 1.0f) ? 1.0f : gate);
    float ig = 1.0f - g;
    for (int i = 0; i < V; i++) {
        out_p[i] = ig * p_unpriv[i] + g * p_priv[i];
    }
}

static inline double sil_fs_opsd_prob_entropy(const float* p, int V) {
    double h = 0.0;
    for (int i = 0; i < V; i++) {
        if (p[i] > 1e-12f) h -= (double)p[i] * log((double)p[i]);
    }
    return h;
}

/* Deterministic CPU ablation: compares Vanilla OPSD (always privileged) vs. FS-OPSD (entropy-gated)
 * on competing two-branch fork states and forced lock states. Returns 0 on PASS, nonzero on FAIL. */
static inline int sil_fs_opsd_run_ablation_test(int verbose) {
    enum { V = 16, N_FORK = 32, N_LOCK = 32, ITERS = 20 };
    SilFsOpsdCfg cfg = sil_fs_opsd_cfg_default();
    int fail = 0;

    float l_uni[V], l_oh[V];
    for (int i = 0; i < V; i++) {
        l_uni[i] = 0.0f;
        l_oh[i] = (i == 0) ? 40.0f : -40.0f;
    }
    float h_uni = sil_fs_opsd_norm_entropy(l_uni, V);
    float h_oh = sil_fs_opsd_norm_entropy(l_oh, V);
    float g_uni = sil_fs_opsd_fork_gate(h_uni, &cfg);
    float g_oh = sil_fs_opsd_fork_gate(h_oh, &cfg);
    int bounds_ok = (fabsf(h_uni - 1.0f) < 1e-4f) && (fabsf(h_oh) < 1e-4f) &&
                    (g_uni < 0.05f) && (g_oh > 0.95f);
    if (!bounds_ok) fail = 1;
    if (verbose) {
        printf("  [%s] entropy/gate bounds              | H_uni=%.4f g=%.4f | H_oh=%.4f g=%.4f\n",
               bounds_ok ? "PASS" : "FAIL", h_uni, g_uni, h_oh, g_oh);
    }

    /* Fork states: unprivileged self-teacher favors two equal valid branches (0 and 1);
     * privileged solution collapses onto branch 0 only.
     * Lock states: unprivileged self-teacher is peaked on branch 3 (drifted), while
     * privileged solution correctly picks branch 2. */
    float fork_u[V], fork_p[V], lock_u[V], lock_p[V];
    float pu_f[V], pp_f[V], pu_l[V], pp_l[V];
    float tgt_fs[V], p_van[V], p_fs[V];
    for (int i = 0; i < V; i++) {
        fork_u[i] = (i == 0 || i == 1) ? 2.5f : ((i < 6) ? 1.8f : 0.6f);
        fork_p[i] = (i == 0) ? 6.0f : -2.0f;
        lock_u[i] = (i == 3) ? 4.5f : -1.0f;
        lock_p[i] = (i == 2) ? 6.5f : -2.0f;
    }
    sil_fs_opsd_softmax(fork_u, V, pu_f);
    sil_fs_opsd_softmax(fork_p, V, pp_f);
    sil_fs_opsd_softmax(lock_u, V, pu_l);
    sil_fs_opsd_softmax(lock_p, V, pp_l);

    float h_fork = sil_fs_opsd_norm_entropy(fork_u, V);
    float h_lock = sil_fs_opsd_norm_entropy(lock_u, V);
    float g_fork = sil_fs_opsd_fork_gate(h_fork, &cfg);
    float g_lock = sil_fs_opsd_fork_gate(h_lock, &cfg);
    int split_ok = (g_fork < 0.15f) && (g_lock > 0.85f);
    if (!split_ok) fail = 1;
    if (verbose) {
        printf("  [%s] fork/lock gate separation        | H_fork=%.3f g=%.3f | H_lock=%.3f g=%.3f\n",
               split_ok ? "PASS" : "FAIL", h_fork, g_fork, h_lock, g_lock);
    }

    /* Check advantage clipping and sign consistency */
    float adv_pos = sil_fs_opsd_token_adv(-3.0f, -2.5f, -0.1f, h_lock, &cfg);
    float adv_neg = sil_fs_opsd_token_adv(-0.1f, -2.5f, -4.0f, h_lock, &cfg);
    int adv_ok = (adv_pos > 1.5f && adv_pos <= cfg.kl_clip + 1e-5f) &&
                 (adv_neg < -1.5f && adv_neg >= -cfg.kl_clip - 1e-5f);
    if (!adv_ok) fail = 1;

    float base_fork_ent = (float)sil_fs_opsd_prob_entropy(pu_f, V);
    double sum_van_b2 = 0.0, sum_fs_b2 = 0.0;
    double sum_van_fent = 0.0, sum_fs_fent = 0.0;
    int van_lock_ok = 0, fs_lock_ok = 0;
    const float lr = 0.65f;

    for (int s = 0; s < N_FORK; s++) {
        float lv[V], lf[V];
        for (int i = 0; i < V; i++) {
            float jitter = 0.05f * (float)(((s * 7 + i * 13) % 5) - 2);
            lv[i] = fork_u[i] + jitter;
            lf[i] = fork_u[i] + jitter;
        }
        sil_fs_opsd_blend_probs(pu_f, pp_f, V, g_fork, tgt_fs);
        for (int it = 0; it < ITERS; it++) {
            sil_fs_opsd_softmax(lv, V, p_van);
            sil_fs_opsd_softmax(lf, V, p_fs);
            for (int i = 0; i < V; i++) {
                lv[i] -= lr * (p_van[i] - pp_f[i]);
                lf[i] -= lr * (p_fs[i]  - tgt_fs[i]);
            }
        }
        sil_fs_opsd_softmax(lv, V, p_van);
        sil_fs_opsd_softmax(lf, V, p_fs);
        sum_van_b2 += (double)p_van[1];
        sum_fs_b2  += (double)p_fs[1];
        sum_van_fent += sil_fs_opsd_prob_entropy(p_van, V);
        sum_fs_fent  += sil_fs_opsd_prob_entropy(p_fs, V);
    }

    for (int s = 0; s < N_LOCK; s++) {
        float lv[V], lf[V];
        for (int i = 0; i < V; i++) {
            float jitter = 0.05f * (float)(((s * 11 + i * 5) % 5) - 2);
            lv[i] = lock_u[i] + jitter;
            lf[i] = lock_u[i] + jitter;
        }
        sil_fs_opsd_blend_probs(pu_l, pp_l, V, g_lock, tgt_fs);
        for (int it = 0; it < ITERS; it++) {
            sil_fs_opsd_softmax(lv, V, p_van);
            sil_fs_opsd_softmax(lf, V, p_fs);
            for (int i = 0; i < V; i++) {
                lv[i] -= lr * (p_van[i] - pp_l[i]);
                lf[i] -= lr * (p_fs[i]  - tgt_fs[i]);
            }
        }
        sil_fs_opsd_softmax(lv, V, p_van);
        sil_fs_opsd_softmax(lf, V, p_fs);
        int bv = 0, bf = 0;
        for (int i = 1; i < V; i++) {
            if (p_van[i] > p_van[bv]) bv = i;
            if (p_fs[i]  > p_fs[bf])  bf = i;
        }
        if (bv == 2) van_lock_ok++;
        if (bf == 2) fs_lock_ok++;
    }

    double van_b2 = sum_van_b2 / (double)N_FORK;
    double fs_b2  = sum_fs_b2  / (double)N_FORK;
    double van_er = (sum_van_fent / (double)N_FORK) / (double)base_fork_ent;
    double fs_er  = (sum_fs_fent  / (double)N_FORK) / (double)base_fork_ent;
    int fork_ok = (fs_er >= 0.80) && (van_er < 0.25) && (fs_b2 > van_b2 * 5.0);
    int lock_ok = (fs_lock_ok == N_LOCK) && (van_lock_ok == N_LOCK);
    if (!fork_ok || !lock_ok) fail = 1;
    if (verbose) {
        printf("  [%s] fork exploration preserved       | ent_ret: fs=%.2f vs van=%.2f | p(b2): fs=%.3f vs van=%.3f\n",
               fork_ok ? "PASS" : "FAIL", fs_er, van_er, fs_b2, van_b2);
        printf("  [%s] lock accuracy recovered          | fs=%d/%d vs van=%d/%d\n",
               lock_ok ? "PASS" : "FAIL", fs_lock_ok, N_LOCK, van_lock_ok, N_LOCK);
        printf("  [%s] token advantage clipping         | pos=%.3f neg=%.3f\n",
               adv_ok ? "PASS" : "FAIL", adv_pos, adv_neg);
    }
    return fail;
}

#ifdef __cplusplus
}
#endif

#endif /* SIL_FS_OPSD_H */
