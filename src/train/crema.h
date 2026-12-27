#ifndef SIL_CREMA_H
#define SIL_CREMA_H

/* CREMA: Score-Centred REINFORCE with KL-to-EMA (arXiv:2612.40955, Aitchison 2026)
 *
 * Pure ISO C99 math helper (C & C++ compatible, zero GPU/OS dependencies).
 * Eliminates importance-sampling ratios and MoE router-replay buffers under
 * trainer-generator mismatch (e.g. T158 rollouts updating FP32 weights):
 *
 *   delta_t  = clamp(ce_ref[t] - ce_cur[t], -kl_clip, +kl_clip)
 *            = log pi_theta(y_t) - log pi_ref(y_t)
 *   w_raw[t] = adv[t] - beta_kl * delta_t
 *   w[t]     = score_center ? (w_raw[t] - mean(w_raw)) : w_raw[t]
 *
 * At the exact KL-regularized Boltzmann optimum pi*(a) ~ pi_ref(a) * exp(A(a)/beta),
 * delta_t = A(a)/beta - log Z, so w_raw[t] = +beta * log Z is constant across actions.
 * Score-centring cancels that constant identically regardless of pi_gen, making pi*
 * an exact zero-gradient fixed point even under severe off-policy staleness.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline double sil_crema_compute_scales(const int32_t* tgt,
                                              const float* adv,
                                              const float* ce_cur,
                                              const float* ce_ref,
                                              uint32_t n,
                                              float beta_kl,
                                              float kl_clip,
                                              int score_center,
                                              double scale_mult,
                                              float* out_scales,
                                              double* out_mean_kl,
                                              double* out_mean_drift) {
    double sum_w = 0.0;
    double sum_kl = 0.0;
    uint32_t n_valid = 0u;
    double clip = (kl_clip > 0.0f) ? (double)kl_clip : 10.0;

    for (uint32_t i = 0u; i < n; i++) {
        if (tgt[i] < 0) {
            out_scales[i] = 0.0f;
            continue;
        }
        double delta = (double)ce_ref[i] - (double)ce_cur[i];
        if (delta > clip) delta = clip;
        else if (delta < -clip) delta = -clip;
        double w_raw = (double)adv[i] - (double)beta_kl * delta;
        double kl_k3 = exp(-delta) - 1.0 + delta;
        out_scales[i] = (float)w_raw;
        sum_w += w_raw;
        sum_kl += kl_k3;
        n_valid++;
    }

    double mean_w = (n_valid > 0u) ? (sum_w / (double)n_valid) : 0.0;
    double mean_kl = (n_valid > 0u) ? (sum_kl / (double)n_valid) : 0.0;

    for (uint32_t i = 0u; i < n; i++) {
        if (tgt[i] < 0) continue;
        double w = (double)out_scales[i] - (score_center ? mean_w : 0.0);
        out_scales[i] = (float)(w * scale_mult);
    }

    if (out_mean_kl) *out_mean_kl = mean_kl;
    if (out_mean_drift) *out_mean_drift = mean_w;
    return mean_kl;
}

/* Softmax helper for the self-contained 16-action ablation test */
static inline void sil_crema_softmax16(const double logits[16], double probs[16]) {
    double mx = logits[0];
    for (int a = 1; a < 16; a++) if (logits[a] > mx) mx = logits[a];
    double s = 0.0;
    for (int a = 0; a < 16; a++) { probs[a] = exp(logits[a] - mx); s += probs[a]; }
    double inv = 1.0 / s;
    for (int a = 0; a < 16; a++) probs[a] *= inv;
}

/* Deterministic 4-way off-policy 3-policy RL ablation + EMA stability check.
 * Uses sil_crema_compute_scales() directly on a stratified batch reproducing pi_gen.
 * Returns 0 if all theoretical invariants hold, non-zero otherwise. */
static inline int sil_crema_run_ablation_test(int verbose) {
    enum { K = 16, NSAMP = 512, STEPS = 4000 };
    const double beta = 0.5;
    const double lr = 0.35;

    /* Distinct reference, shifted/stale generator (full support, ~15x skew), and structured reward/advantage */
    double ref_logits[K];
    double gen_logits[K];
    double adv_act[K];
    for (int a = 0; a < K; a++) {
        ref_logits[a] = 0.14 * (double)(a - 7) - 0.015 * (double)((a - 6) * (a - 6));
        /* Strong trainer-generator mismatch: pi_gen is heavily skewed toward low-index actions with full support */
        gen_logits[a] = -0.16 * (double)(a - 6) + ((a < 4) ? 0.5 : 0.0);
        adv_act[a] = (double)((a % 5 == 0) ? 1.0 : ((a % 3 == 0) ? 0.4 : -0.4));
        if (a == 12) adv_act[a] = 1.6; /* Unique highest-reward action */
    }
    adv_act[12] = 1.6;

    double pi_ref[K], pi_gen[K], pi_star[K];
    sil_crema_softmax16(ref_logits, pi_ref);
    sil_crema_softmax16(gen_logits, pi_gen);

    /* Exact analytical Boltzmann target: pi*(a) ~ pi_ref(a) * exp(A(a) / beta) */
    double star_logits[K];
    for (int a = 0; a < K; a++) star_logits[a] = ref_logits[a] + adv_act[a] / beta;
    sil_crema_softmax16(star_logits, pi_star);

    /* Build deterministic stratified sample matching pi_gen (largest-remainder method) */
    int32_t samp_act[NSAMP];
    int counts[K];
    double rem[K];
    int assigned = 0;
    for (int a = 0; a < K; a++) {
        double exact = pi_gen[a] * (double)NSAMP;
        counts[a] = (int)floor(exact);
        rem[a] = exact - (double)counts[a];
        assigned += counts[a];
    }
    while (assigned < NSAMP) {
        int best = 0;
        for (int a = 1; a < K; a++) if (rem[a] > rem[best]) best = a;
        counts[best]++;
        rem[best] = -1.0;
        assigned++;
    }
    int pos = 0;
    for (int a = 0; a < K; a++) {
        for (int c = 0; c < counts[a]; c++) samp_act[pos++] = a;
    }

    float ce_ref_s[NSAMP], adv_s[NSAMP], ce_cur_s[NSAMP], scales_s[NSAMP];
    for (int i = 0; i < NSAMP; i++) {
        int a = samp_act[i];
        ce_ref_s[i] = (float)(-log(pi_ref[a] > 1e-30 ? pi_ref[a] : 1e-30));
        adv_s[i] = (float)adv_act[a];
    }

    struct ModeCfg { const char* name; float beta; int center; } modes[4] = {
        { "Plain REINFORCE",          0.0f,        0 },
        { "REINFORCE+KL (no-center)", (float)beta, 0 },
        { "Score-center only",        0.0f,        1 },
        { "Full CREMA (KL+center)",   (float)beta, 1 },
    };

    double max_err[4] = {0}, max_p[4] = {0};
    for (int m = 0; m < 4; m++) {
        double theta[K];
        for (int a = 0; a < K; a++) theta[a] = ref_logits[a];
        double kl_m = 0.0;
        for (int st = 0; st < STEPS; st++) {
            double pi[K];
            sil_crema_softmax16(theta, pi);
            for (int i = 0; i < NSAMP; i++) {
                int a = samp_act[i];
                ce_cur_s[i] = (float)(-log(pi[a] > 1e-30 ? pi[a] : 1e-30));
            }
            sil_crema_compute_scales(samp_act, adv_s, ce_cur_s, ce_ref_s, (uint32_t)NSAMP,
                                     modes[m].beta, 10.0f, modes[m].center,
                                     1.0 / (double)NSAMP, scales_s, &kl_m, NULL);
            double grad[K];
            for (int a = 0; a < K; a++) grad[a] = 0.0;
            for (int i = 0; i < NSAMP; i++) {
                int y = samp_act[i];
                double w = (double)scales_s[i];
                for (int a = 0; a < K; a++) {
                    double dlog = ((a == y) ? 1.0 : 0.0) - pi[a];
                    grad[a] += w * dlog;
                }
            }
            for (int a = 0; a < K; a++) theta[a] += lr * grad[a];
        }
        double pi_f[K];
        sil_crema_softmax16(theta, pi_f);
        double me = 0.0, mp = 0.0;
        for (int a = 0; a < K; a++) {
            double e = fabs(pi_f[a] - pi_star[a]);
            if (e > me) me = e;
            if (pi_f[a] > mp) mp = pi_f[a];
        }
        max_err[m] = me;
        max_p[m] = mp;
        if (verbose) {
            printf("  [CREMA-ABL] %-26s | max_err_vs_pi*=%.6f | max_p=%.4f | k3_kl=%.4f\n",
                   modes[m].name, me, mp, kl_m);
        }
    }

    /* EMA-reference stability check: theta_ema <- (1 - alpha) * theta_ema + alpha * theta */
    double theta[K], theta_ema[K];
    for (int a = 0; a < K; a++) { theta[a] = ref_logits[a]; theta_ema[a] = ref_logits[a]; }
    const double alpha = 0.05;
    double r0 = 0.0, r1 = 0.0, ema_kl = 0.0;
    {
        double pi0[K];
        sil_crema_softmax16(theta, pi0);
        for (int a = 0; a < K; a++) r0 += pi0[a] * adv_act[a];
    }
    int ema_finite = 1;
    for (int st = 0; st < 200; st++) {
        double pi[K], pi_ema[K];
        sil_crema_softmax16(theta, pi);
        sil_crema_softmax16(theta_ema, pi_ema);
        for (int i = 0; i < NSAMP; i++) {
            int a = samp_act[i];
            ce_cur_s[i] = (float)(-log(pi[a] > 1e-30 ? pi[a] : 1e-30));
            ce_ref_s[i] = (float)(-log(pi_ema[a] > 1e-30 ? pi_ema[a] : 1e-30));
        }
        sil_crema_compute_scales(samp_act, adv_s, ce_cur_s, ce_ref_s, (uint32_t)NSAMP,
                                 (float)beta, 10.0f, 1, 1.0 / (double)NSAMP,
                                 scales_s, &ema_kl, NULL);
        double grad[K];
        for (int a = 0; a < K; a++) grad[a] = 0.0;
        for (int i = 0; i < NSAMP; i++) {
            int y = samp_act[i];
            double w = (double)scales_s[i];
            for (int a = 0; a < K; a++) grad[a] += w * (((a == y) ? 1.0 : 0.0) - pi[a]);
        }
        for (int a = 0; a < K; a++) {
            theta[a] += 0.1 * grad[a];
            theta_ema[a] = (1.0 - alpha) * theta_ema[a] + alpha * theta[a];
            if (!isfinite(theta[a]) || !isfinite(theta_ema[a])) ema_finite = 0;
        }
    }
    double pi_end[K];
    sil_crema_softmax16(theta, pi_end);
    double max_p_ema = 0.0;
    for (int a = 0; a < K; a++) {
        r1 += pi_end[a] * adv_act[a];
        if (pi_end[a] > max_p_ema) max_p_ema = pi_end[a];
    }
    if (verbose) {
        printf("  [CREMA-EMA] reward=%.4f -> %.4f | k3_kl=%.4f | max_p=%.4f | finite=%d\n",
               r0, r1, ema_kl, max_p_ema, ema_finite);
    }

    int ok_plain   = (max_err[0] > 0.10);
    int ok_nocent  = (max_err[1] > 0.01);
    int ok_nokl    = (max_p[2] > 0.99);
    int ok_crema   = (max_err[3] < 1e-3);
    int ok_ema     = (ema_finite && r1 > r0 + 0.30 && isfinite(ema_kl) && ema_kl < 1.0 && max_p_ema < 0.99);

    if (verbose) {
        printf("  [%s] CREMA plain_err>0.10=%d | nocent_drift>0.01=%d | nokl_collapse>0.99=%d | crema_err<1e-3=%d | ema_stable=%d\n",
               (ok_plain && ok_nocent && ok_nokl && ok_crema && ok_ema) ? "PASS" : "FAIL",
               ok_plain, ok_nocent, ok_nokl, ok_crema, ok_ema);
    }
    return (ok_plain && ok_nocent && ok_nokl && ok_crema && ok_ema) ? 0 : 1;
}

#ifdef __cplusplus
}
#endif

#endif /* SIL_CREMA_H */
