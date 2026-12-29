#include "eval/eval_internal.h"
#include "runtime/sieve_attn.h"

typedef struct {
    int32_t  n_sel_layers;
    int32_t  layer_map[64];   /* layer_idx -> slot in [0..n_sel_layers), or -1 */
    int32_t  t_ctx;
    int32_t  t_eval;
    int32_t  n_heads;
    int32_t  n_kv_heads;
    int32_t  hd;
    float*   k_ctx;           /* [n_sel][t_ctx][n_kv_heads][hd] */
    float*   v_ctx;           /* [n_sel][t_ctx][n_kv_heads][hd] */
    float*   q_cal;           /* [n_sel][t_ctx][n_heads][hd] */
    float*   q_eval;          /* [n_sel][t_eval][n_heads][hd] */
} SieveCapture;

static void sieve_capture_cb(int32_t layer, int32_t pos,
                             const float* q, const float* k, const float* v,
                             int32_t n_heads, int32_t n_kv_heads, int32_t hd,
                             void* user) {
    SieveCapture* cap = (SieveCapture*)user;
    if (!cap || layer < 0 || layer >= 64) return;
    int32_t slot = cap->layer_map[layer];
    if (slot < 0) return;
    size_t q_dim = (size_t)n_heads * (size_t)hd;
    size_t kv_dim = (size_t)n_kv_heads * (size_t)hd;
    if (pos < cap->t_ctx) {
        size_t ko = ((size_t)slot * (size_t)cap->t_ctx + (size_t)pos) * kv_dim;
        size_t qo = ((size_t)slot * (size_t)cap->t_ctx + (size_t)pos) * q_dim;
        memcpy(cap->k_ctx + ko, k, kv_dim * sizeof(float));
        memcpy(cap->v_ctx + ko, v, kv_dim * sizeof(float));
        memcpy(cap->q_cal + qo, q, q_dim * sizeof(float));
    } else if (pos < cap->t_ctx + cap->t_eval) {
        size_t ep = (size_t)(pos - cap->t_ctx);
        size_t qo = ((size_t)slot * (size_t)cap->t_eval + ep) * q_dim;
        memcpy(cap->q_eval + qo, q, q_dim * sizeof(float));
    }
}

typedef struct {
    double mse;
    double cos;
    double mass;
    double rec_nr;
    double rec_ns;
    int    n_q;
} SieveMetrics;

static void sieve_metrics_add(SieveMetrics* dst, const SieveMetrics* src) {
    dst->mse    += src->mse;
    dst->cos    += src->cos;
    dst->mass   += src->mass;
    dst->rec_nr += src->rec_nr;
    dst->rec_ns += src->rec_ns;
    dst->n_q    += src->n_q;
}

static void sieve_select_budget(const SilSieveIndex* idx, int T, int d,
                                const float* q, int budget, int recent_win,
                                uint8_t* mark, int* sel, int* out_n_sel,
                                float* cscore, int* corder) {
    int C = idx->n_clusters;
    if (budget > T) budget = T;
    if (recent_win < 0) recent_win = 0;
    if (recent_win > budget) recent_win = budget;
    memset(mark, 0, (size_t)T);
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
    for (int t = T - recent_win; t < T; t++) { mark[t] = 1u; sel[n_sel++] = t; }
    for (int ci = 0; ci < C && n_sel < budget; ci++) {
        int c = corder[ci];
        for (int p = idx->offsets[c]; p < idx->offsets[c + 1] && n_sel < budget; p++) {
            int t = idx->members[p];
            if (!mark[t]) { mark[t] = 1u; sel[n_sel++] = t; }
        }
    }
    *out_n_sel = n_sel;
}

static void sieve_eval_one(const SilSieveIndex* idx, const float* K, const float* V,
                           int T, int d, const float* q, int budget, int recent_win,
                           const float* p_full, const float* o_full, double o_full_norm2,
                           int peak_nr, int peak_ns,
                           uint8_t* mark, int* sel, float* cscore, int* corder,
                           float* o_sp, SieveMetrics* acc) {
    int n_sel = 0;
    sieve_select_budget(idx, T, d, q, budget, recent_win, mark, sel, &n_sel, cscore, corder);
    sil_sieve_exact_subset_attn(K, V, d, q, sel, n_sel, o_sp);

    double se = 0.0, dot = 0.0, sp2 = 0.0, mass = 0.0;
    for (int j = 0; j < d; j++) {
        double df = (double)o_sp[j] - (double)o_full[j];
        se  += df * df;
        dot += (double)o_sp[j] * (double)o_full[j];
        sp2 += (double)o_sp[j] * (double)o_sp[j];
    }
    for (int i = 0; i < n_sel; i++) mass += (double)p_full[sel[i]];

    acc->mse    += se / (double)d;
    acc->cos    += dot / (sqrt(sp2 * o_full_norm2) + 1e-12);
    acc->mass   += mass;
    acc->rec_nr += (peak_nr >= 0 && mark[peak_nr]) ? 1.0 : 0.0;
    acc->rec_ns += (peak_ns >= 0 && mark[peak_ns]) ? 1.0 : 0.0;
    acc->n_q++;
}

static double sieve_effective_rank(const float* queries, int n_q, int d) {
    double* sig = (double*)calloc((size_t)d * (size_t)d, sizeof(double));
    if (!sig || n_q <= 0) { free(sig); return (double)d; }
    for (int i = 0; i < n_q; i++) {
        const float* q = queries + (size_t)i * (size_t)d;
        for (int r = 0; r < d; r++) {
            double qr = (double)q[r];
            for (int c = 0; c < d; c++) sig[(size_t)r * (size_t)d + (size_t)c] += qr * (double)q[c];
        }
    }
    double inv = 1.0 / (double)n_q;
    double tr = 0.0, tr2 = 0.0;
    for (int r = 0; r < d; r++) {
        tr += sig[(size_t)r * (size_t)d + (size_t)r] * inv;
        for (int c = 0; c < d; c++) {
            double v = sig[(size_t)r * (size_t)d + (size_t)c] * inv;
            tr2 += v * v;
        }
    }
    free(sig);
    return (tr2 > 1e-18) ? ((tr * tr) / tr2) : (double)d;
}

static char* sieve_read_prefix(const char* path, size_t max_bytes, size_t* out_len) {
    *out_len = 0;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    char* buf = (char*)malloc(max_bytes + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t nr = fread(buf, 1, max_bytes, f);
    fclose(f);
    buf[nr] = '\0';
    *out_len = nr;
    return buf;
}

int eval_bench_sieve(const char* model_path, const char* bpe_path, const char* corpus_path,
                     const char* backend_name, int num_threads,
                     int seq_tokens, int n_clusters, int budget, int recent_win,
                     float imp_temp, float reg,
                     const int* req_layers, int n_req_layers) {
    double t0 = sil_now_sec();
    (void)num_threads;
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[BENCH-SIEVE] Failed to load model or BPE.\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (seq_tokens < 64) seq_tokens = 512;
    if (seq_tokens > 4096) seq_tokens = 4096;
    if (m->cfg.max_seq_len < seq_tokens) m->cfg.max_seq_len = seq_tokens;
    if (m->cfg.n_layers > 64) {
        fprintf(stderr, "[BENCH-SIEVE] Model has >64 layers (%d), unsupported.\n", m->cfg.n_layers);
        bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    size_t raw_len = 0;
    char* raw_txt = sieve_read_prefix(corpus_path, 262144u, &raw_len);
    if (!raw_txt || raw_len == 0) {
        fprintf(stderr, "[BENCH-SIEVE] Cannot read corpus: %s\n", corpus_path);
        free(raw_txt); bpe_free(bpe); sil_model_free(m);
        return 1;
    }
    int32_t* toks = (int32_t*)malloc((size_t)(seq_tokens + 16) * sizeof(int32_t));
    if (!toks) { free(raw_txt); bpe_free(bpe); sil_model_free(m); return 1; }
    int32_t bos = eval_bos_id(bpe);
    int n_tok = 0;
    if (bos >= 0) toks[n_tok++] = bos;
    size_t max_enc = (size_t)(seq_tokens - n_tok);
    int32_t* enc = (int32_t*)malloc((raw_len + 16u) * sizeof(int32_t));
    if (!enc) { free(toks); free(raw_txt); bpe_free(bpe); sil_model_free(m); return 1; }
    int n_enc = bpe_encode(bpe, raw_txt, raw_len, enc, (int32_t)(raw_len + 16u));
    free(raw_txt);
    for (int i = 0; i < n_enc && (size_t)i < max_enc; i++) toks[n_tok++] = enc[i];
    free(enc);
    if (n_tok < 64) {
        fprintf(stderr, "[BENCH-SIEVE] Corpus yielded too few tokens (%d).\n", n_tok);
        free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }
    if (n_tok < seq_tokens) seq_tokens = n_tok;

    int sel_layers[64];
    int n_sel = 0;
    if (n_req_layers > 0) {
        for (int i = 0; i < n_req_layers && n_sel < 64; i++) {
            int li = req_layers[i];
            if (li >= 0 && li < m->cfg.n_layers) sel_layers[n_sel++] = li;
        }
    } else {
        int L = m->cfg.n_layers;
        int cand[5] = { 0, L / 4, L / 2, (3 * L) / 4, L - 1 };
        for (int i = 0; i < 5; i++) {
            int dup = 0;
            for (int j = 0; j < n_sel; j++) if (sel_layers[j] == cand[i]) { dup = 1; break; }
            if (!dup && cand[i] >= 0 && cand[i] < L) sel_layers[n_sel++] = cand[i];
        }
    }
    if (n_sel == 0) {
        free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    int32_t t_ctx = (seq_tokens * 3) / 4;
    int32_t t_eval = seq_tokens - t_ctx;
    int32_t nh = m->cfg.n_heads;
    int32_t nkvh = m->cfg.n_kv_heads;
    int32_t hd = m->cfg.head_dim;
    int32_t gqa = (nkvh > 0) ? (nh / nkvh) : 1;
    if (n_clusters < 2) n_clusters = 32;
    if (n_clusters > t_ctx) n_clusters = t_ctx;
    if (budget < 1) budget = 64;
    if (budget > t_ctx) budget = t_ctx;
    if (recent_win < 0) recent_win = 0;
    if (recent_win > budget) recent_win = budget;

    SieveCapture cap;
    memset(&cap, 0, sizeof(cap));
    cap.n_sel_layers = n_sel;
    for (int i = 0; i < 64; i++) cap.layer_map[i] = -1;
    for (int i = 0; i < n_sel; i++) cap.layer_map[sel_layers[i]] = i;
    cap.t_ctx = t_ctx; cap.t_eval = t_eval;
    cap.n_heads = nh; cap.n_kv_heads = nkvh; cap.hd = hd;
    size_t kv_sz = (size_t)n_sel * (size_t)t_ctx * (size_t)nkvh * (size_t)hd;
    size_t qc_sz = (size_t)n_sel * (size_t)t_ctx * (size_t)nh * (size_t)hd;
    size_t qe_sz = (size_t)n_sel * (size_t)t_eval * (size_t)nh * (size_t)hd;
    cap.k_ctx  = (float*)calloc(kv_sz, sizeof(float));
    cap.v_ctx  = (float*)calloc(kv_sz, sizeof(float));
    cap.q_cal  = (float*)calloc(qc_sz, sizeof(float));
    cap.q_eval = (float*)calloc(qe_sz, sizeof(float));
    float* logits = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
    if (!cap.k_ctx || !cap.v_ctx || !cap.q_cal || !cap.q_eval || !logits) {
        fprintf(stderr, "[BENCH-SIEVE] Out of memory allocating Q/K/V capture buffers.\n");
        free(cap.k_ctx); free(cap.v_ctx); free(cap.q_cal); free(cap.q_eval);
        free(logits); free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    SilAttnObserver obs;
    obs.on_qkv = sieve_capture_cb;
    obs.user = &cap;

    int use_avx2 = 0;
    void* eng = NULL;
#if SIL_HAVE_X86_AVX2
    if (!backend_name || strcmp(backend_name, "avx2_vnni") == 0 || strcmp(backend_name, "avx2") == 0) {
        int fast_v = (!backend_name || strcmp(backend_name, "avx2_vnni") == 0) ? 1 : 0;
        eng = avx2_state_create_opts(m, num_threads > 0 ? num_threads : 8, fast_v, SIL_KV_FP32);
        if (eng) use_avx2 = 1;
    }
#endif
    if (!eng) {
        eng = cpu_scalar_create_kv(m, 1, 0, SIL_KV_FP32);
    }
    if (!eng) {
        fprintf(stderr, "[BENCH-SIEVE] Failed to initialize CPU backend.\n");
        free(cap.k_ctx); free(cap.v_ctx); free(cap.q_cal); free(cap.q_eval);
        free(logits); free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    if (use_avx2) {
#if SIL_HAVE_X86_AVX2
        avx2_set_attn_observer((SilAvx2State*)eng, &obs);
        for (int p = 0; p < seq_tokens; p++) avx2_forward_token((SilAvx2State*)eng, toks[p], p, logits);
        avx2_set_attn_observer((SilAvx2State*)eng, NULL);
        avx2_state_free((SilAvx2State*)eng);
#endif
    } else {
        cpu_scalar_set_attn_observer((SilScalarState*)eng, &obs);
        for (int p = 0; p < seq_tokens; p++) cpu_scalar_forward_token((SilScalarState*)eng, toks[p], p, logits);
        cpu_scalar_set_attn_observer((SilScalarState*)eng, NULL);
        cpu_scalar_free((SilScalarState*)eng);
    }
    double t_fwd = sil_now_sec() - t0;
    printf("[BENCH-SIEVE] model=%s | backend=%s | T=%d (ctx=%d eval=%d) | C=%d budget=%d recent=%d | imp_temp=%.2f reg=%.3g | fwd=%.2fs\n",
           model_path, use_avx2 ? (backend_name ? backend_name : "avx2_vnni") : "scalar",
           seq_tokens, t_ctx, t_eval, n_clusters, budget, recent_win, imp_temp, reg, t_fwd);
    printf("  layer  r_eff/d  |  iso_mse   iso_cos  iso_mass  iso_nr%%  iso_ns%%  |  wht_mse   wht_cos  wht_mass  wht_nr%%  wht_ns%%  |  sv_mse    sv_cos   sv_mass   sv_nr%%   sv_ns%%\n");

    float* K_h = (float*)malloc((size_t)t_ctx * (size_t)hd * sizeof(float));
    float* V_h = (float*)malloc((size_t)t_ctx * (size_t)hd * sizeof(float));
    float* Q_c = (float*)malloc((size_t)t_ctx * (size_t)gqa * (size_t)hd * sizeof(float));
    float* q_mean = (float*)malloc((size_t)hd * sizeof(float));
    float* chol_L = (float*)malloc((size_t)hd * (size_t)hd * sizeof(float));
    float* sc_buf = (float*)malloc((size_t)t_ctx * sizeof(float));
    float* p_full = (float*)malloc((size_t)t_ctx * sizeof(float));
    float* o_full = (float*)malloc((size_t)hd * sizeof(float));
    float* o_sp   = (float*)malloc((size_t)hd * sizeof(float));
    uint8_t* mark = (uint8_t*)malloc((size_t)t_ctx);
    int* sel      = (int*)malloc((size_t)t_ctx * sizeof(int));
    float* cscore = (float*)malloc((size_t)n_clusters * sizeof(float));
    int* corder   = (int*)malloc((size_t)n_clusters * sizeof(int));
    float inv_sq = 1.0f / sqrtf((float)hd);

    SieveMetrics tot_iso = {0}, tot_wht = {0}, tot_sv = {0};
    double tot_reff = 0.0;
    int nr_end = t_ctx - recent_win;
    int ns_start = (nr_end > 4) ? 4 : 0;

    for (int sl = 0; sl < n_sel; sl++) {
        SieveMetrics lm_iso = {0}, lm_wht = {0}, lm_sv = {0};
        double l_reff = 0.0;
        for (int kvh = 0; kvh < nkvh; kvh++) {
            for (int t = 0; t < t_ctx; t++) {
                size_t src = (((size_t)sl * (size_t)t_ctx + (size_t)t) * (size_t)nkvh + (size_t)kvh) * (size_t)hd;
                memcpy(K_h + (size_t)t * (size_t)hd, cap.k_ctx + src, (size_t)hd * sizeof(float));
                memcpy(V_h + (size_t)t * (size_t)hd, cap.v_ctx + src, (size_t)hd * sizeof(float));
            }
            int n_cal = 0;
            for (int t = 0; t < t_ctx; t++) {
                for (int g = 0; g < gqa; g++) {
                    int h = kvh * gqa + g;
                    size_t src = (((size_t)sl * (size_t)t_ctx + (size_t)t) * (size_t)nh + (size_t)h) * (size_t)hd;
                    memcpy(Q_c + (size_t)n_cal * (size_t)hd, cap.q_cal + src, (size_t)hd * sizeof(float));
                    n_cal++;
                }
            }
            l_reff += sieve_effective_rank(Q_c, n_cal, hd) / (double)hd;
            sil_sieve_fit_metric(Q_c, n_cal, hd, reg, q_mean, chol_L);

            SilSieveIndex idx_iso, idx_wht, idx_sv;
            sil_sieve_build_index(K_h, t_ctx, hd, n_clusters, NULL, NULL, 0.0f, 15, &idx_iso);
            sil_sieve_build_index(K_h, t_ctx, hd, n_clusters, q_mean, chol_L, 0.0f, 15, &idx_wht);
            sil_sieve_build_index(K_h, t_ctx, hd, n_clusters, q_mean, chol_L, imp_temp, 15, &idx_sv);

            for (int et = 0; et < t_eval; et++) {
                for (int g = 0; g < gqa; g++) {
                    int h = kvh * gqa + g;
                    const float* q = cap.q_eval + (((size_t)sl * (size_t)t_eval + (size_t)et) * (size_t)nh + (size_t)h) * (size_t)hd;
                    float mx = -1e30f;
                    int peak_nr = -1, peak_ns = -1;
                    float mx_nr = -1e30f, mx_ns = -1e30f;
                    for (int t = 0; t < t_ctx; t++) {
                        const float* kt = K_h + (size_t)t * (size_t)hd;
                        double dot = 0.0;
                        for (int j = 0; j < hd; j++) dot += (double)q[j] * (double)kt[j];
                        float s = (float)dot * inv_sq;
                        sc_buf[t] = s;
                        if (s > mx) mx = s;
                        if (t < nr_end && s > mx_nr) { mx_nr = s; peak_nr = t; }
                        if (t >= ns_start && t < nr_end && s > mx_ns) { mx_ns = s; peak_ns = t; }
                    }
                    double denom = 0.0;
                    for (int t = 0; t < t_ctx; t++) {
                        float e = expf(sc_buf[t] - mx);
                        p_full[t] = e;
                        denom += (double)e;
                    }
                    float inv_d = (denom > 0.0) ? (float)(1.0 / denom) : 0.0f;
                    memset(o_full, 0, (size_t)hd * sizeof(float));
                    for (int t = 0; t < t_ctx; t++) {
                        float p = p_full[t] * inv_d;
                        p_full[t] = p;
                        const float* vt = V_h + (size_t)t * (size_t)hd;
                        for (int j = 0; j < hd; j++) o_full[j] += p * vt[j];
                    }
                    double of2 = 0.0;
                    for (int j = 0; j < hd; j++) of2 += (double)o_full[j] * (double)o_full[j];

                    sieve_eval_one(&idx_iso, K_h, V_h, t_ctx, hd, q, budget, recent_win, p_full, o_full, of2, peak_nr, peak_ns, mark, sel, cscore, corder, o_sp, &lm_iso);
                    sieve_eval_one(&idx_wht, K_h, V_h, t_ctx, hd, q, budget, recent_win, p_full, o_full, of2, peak_nr, peak_ns, mark, sel, cscore, corder, o_sp, &lm_wht);
                    sieve_eval_one(&idx_sv,  K_h, V_h, t_ctx, hd, q, budget, recent_win, p_full, o_full, of2, peak_nr, peak_ns, mark, sel, cscore, corder, o_sp, &lm_sv);
                }
            }
            sil_sieve_free(&idx_iso);
            sil_sieve_free(&idx_wht);
            sil_sieve_free(&idx_sv);
        }
        double inv_q = 1.0 / (double)(lm_iso.n_q > 0 ? lm_iso.n_q : 1);
        double reff = l_reff / (double)(nkvh > 0 ? nkvh : 1);
        tot_reff += reff;
        printf("  L%-4d  %6.3f  | %8.6f  %7.4f  %8.4f  %6.2f%%  %6.2f%%  | %8.6f  %7.4f  %8.4f  %6.2f%%  %6.2f%%  | %8.6f  %7.4f  %8.4f  %6.2f%%  %6.2f%%\n",
               sel_layers[sl], reff,
               lm_iso.mse * inv_q, lm_iso.cos * inv_q, lm_iso.mass * inv_q, 100.0 * lm_iso.rec_nr * inv_q, 100.0 * lm_iso.rec_ns * inv_q,
               lm_wht.mse * inv_q, lm_wht.cos * inv_q, lm_wht.mass * inv_q, 100.0 * lm_wht.rec_nr * inv_q, 100.0 * lm_wht.rec_ns * inv_q,
               lm_sv.mse  * inv_q, lm_sv.cos  * inv_q, lm_sv.mass  * inv_q, 100.0 * lm_sv.rec_nr  * inv_q, 100.0 * lm_sv.rec_ns  * inv_q);
        sieve_metrics_add(&tot_iso, &lm_iso);
        sieve_metrics_add(&tot_wht, &lm_wht);
        sieve_metrics_add(&tot_sv,  &lm_sv);
    }
    double inv_tot = 1.0 / (double)(tot_iso.n_q > 0 ? tot_iso.n_q : 1);
    printf("  MEAN   %6.3f  | %8.6f  %7.4f  %8.4f  %6.2f%%  %6.2f%%  | %8.6f  %7.4f  %8.4f  %6.2f%%  %6.2f%%  | %8.6f  %7.4f  %8.4f  %6.2f%%  %6.2f%%\n",
           tot_reff / (double)n_sel,
           tot_iso.mse * inv_tot, tot_iso.cos * inv_tot, tot_iso.mass * inv_tot, 100.0 * tot_iso.rec_nr * inv_tot, 100.0 * tot_iso.rec_ns * inv_tot,
           tot_wht.mse * inv_tot, tot_wht.cos * inv_tot, tot_wht.mass * inv_tot, 100.0 * tot_wht.rec_nr * inv_tot, 100.0 * tot_wht.rec_ns * inv_tot,
           tot_sv.mse  * inv_tot, tot_sv.cos  * inv_tot, tot_sv.mass  * inv_tot, 100.0 * tot_sv.rec_nr  * inv_tot, 100.0 * tot_sv.rec_ns  * inv_tot);

    free(K_h); free(V_h); free(Q_c); free(q_mean); free(chol_L);
    free(sc_buf); free(p_full); free(o_full); free(o_sp);
    free(mark); free(sel); free(cscore); free(corder);
    free(cap.k_ctx); free(cap.v_ctx); free(cap.q_cal); free(cap.q_eval);
    free(logits); free(toks); bpe_free(bpe); sil_model_free(m);
    return 0;
}
