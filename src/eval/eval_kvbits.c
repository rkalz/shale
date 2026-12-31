#include "eval/eval_kvbits_internal.h"


static void kvbits_capture_cb(int32_t layer, int32_t pos,
                              const float* q, const float* k, const float* v,
                              int32_t n_heads, int32_t n_kv_heads, int32_t hd,
                              void* user) {
    KvBitsCapture* cap = (KvBitsCapture*)user;
    if (!cap || layer < 0 || layer >= cap->n_layers || pos < 0 || pos >= cap->t_total) return;
    size_t q_dim = (size_t)n_heads * (size_t)hd;
    size_t kv_dim = (size_t)n_kv_heads * (size_t)hd;
    size_t kv_off = ((size_t)layer * (size_t)cap->t_total + (size_t)pos) * kv_dim;
    size_t q_off  = ((size_t)layer * (size_t)cap->t_total + (size_t)pos) * q_dim;
    memcpy(cap->k_all + kv_off, k, kv_dim * sizeof(float));
    memcpy(cap->v_all + kv_off, v, kv_dim * sizeof(float));
    memcpy(cap->q_all + q_off,  q, q_dim * sizeof(float));
}

int eval_bench_kvbits(const char* model_path, const char* bpe_path, const char* corpus_path,
                      const char* backend_name, int num_threads,
                      int total_tokens, int fit_tokens, int ctx_tokens,
                      int code_dim, int n_sectors, int span, float ridge, int pre_rope) {
    double t0 = sil_now_sec();
    (void)backend_name;
    (void)num_threads;
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[BENCH-KVBITS] Failed to load model or BPE.\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (total_tokens < 128) total_tokens = 896;
    if (total_tokens > 4096) total_tokens = 4096;
    if (fit_tokens < 64 || fit_tokens >= total_tokens - 64) fit_tokens = (total_tokens * 4) / 7;
    if (ctx_tokens < 32 || fit_tokens + ctx_tokens >= total_tokens - 16) ctx_tokens = (total_tokens - fit_tokens) * 2 / 3;
    int t_eval = total_tokens - fit_tokens - ctx_tokens;
    if (m->cfg.max_seq_len < total_tokens) m->cfg.max_seq_len = total_tokens;

    int L = m->cfg.n_layers;
    int nh = m->cfg.n_heads;
    int nkvh = m->cfg.n_kv_heads;
    int hd = m->cfg.head_dim;
    int kv_dim = nkvh * hd;
    int q_dim = nh * hd;
    int gqa = (nkvh > 0) ? (nh / nkvh) : 1;

    if (n_sectors < 1) n_sectors = 8;
    if (n_sectors > L) n_sectors = L;
    while (L % n_sectors != 0 && n_sectors > 1) n_sectors--;
    if (span < 1) span = 3;
    if (span > n_sectors) span = n_sectors;
    int sub_dim = (code_dim / n_sectors) & ~1;
    if (sub_dim < 2) sub_dim = 2;
    code_dim = sub_dim * n_sectors;
    int sector_dim = span * sub_dim;
    if (sector_dim > code_dim) sector_dim = code_dim;
    int sector_stride = (code_dim / L) & ~1;
    if (sector_stride < 2) sector_stride = 2;

    size_t raw_len = 0;
    char* raw_txt = kvb_read_prefix(corpus_path, 262144u, &raw_len);
    if (!raw_txt || raw_len == 0) {
        fprintf(stderr, "[BENCH-KVBITS] Cannot read corpus: %s\n", corpus_path);
        free(raw_txt); bpe_free(bpe); sil_model_free(m);
        return 1;
    }
    int32_t* toks = (int32_t*)malloc((size_t)(total_tokens + 16) * sizeof(int32_t));
    int32_t* enc  = (int32_t*)malloc((raw_len + 16u) * sizeof(int32_t));
    if (!toks || !enc) { free(toks); free(enc); free(raw_txt); bpe_free(bpe); sil_model_free(m); return 1; }
    int n_tok = 0;
    int32_t bos = eval_bos_id(bpe);
    if (bos >= 0) toks[n_tok++] = bos;
    int n_enc = bpe_encode(bpe, raw_txt, raw_len, enc, (int32_t)(raw_len + 16u));
    free(raw_txt);
    for (int i = 0; i < n_enc && n_tok < total_tokens; i++) toks[n_tok++] = enc[i];
    free(enc);
    if (n_tok < total_tokens) {
        fprintf(stderr, "[BENCH-KVBITS] Corpus yielded %d tokens < %d.\n", n_tok, total_tokens);
        free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    KvBitsCapture cap = { L, total_tokens, nh, nkvh, hd, NULL, NULL, NULL };
    cap.k_all = (float*)calloc((size_t)L * (size_t)total_tokens * (size_t)kv_dim, sizeof(float));
    cap.v_all = (float*)calloc((size_t)L * (size_t)total_tokens * (size_t)kv_dim, sizeof(float));
    cap.q_all = (float*)calloc((size_t)L * (size_t)total_tokens * (size_t)q_dim,  sizeof(float));
    float* logits = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
    if (!cap.k_all || !cap.v_all || !cap.q_all || !logits) {
        fprintf(stderr, "[BENCH-KVBITS] OOM allocating Q/K/V capture buffers.\n");
        free(cap.k_all); free(cap.v_all); free(cap.q_all); free(logits);
        free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    SilAttnObserver obs = { kvbits_capture_cb, &cap };
    int use_avx2 = 0;
    void* eng = NULL;
#if SIL_HAVE_X86_AVX2
    if (!backend_name || strcmp(backend_name, "avx2_vnni") == 0 || strcmp(backend_name, "avx2") == 0) {
        int fast_v = (!backend_name || strcmp(backend_name, "avx2_vnni") == 0) ? 1 : 0;
        eng = avx2_state_create_opts(m, num_threads > 0 ? num_threads : 8, fast_v, SIL_KV_FP32);
        if (eng) use_avx2 = 1;
    }
#endif
    if (!eng) eng = cpu_scalar_create_kv(m, 1, 0, SIL_KV_FP32);
    if (!eng) {
        free(cap.k_all); free(cap.v_all); free(cap.q_all); free(logits);
        free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }
    if (use_avx2) {
#if SIL_HAVE_X86_AVX2
        avx2_set_attn_observer((SilAvx2State*)eng, &obs);
        for (int p = 0; p < total_tokens; p++) avx2_forward_token((SilAvx2State*)eng, toks[p], p, logits);
        avx2_set_attn_observer((SilAvx2State*)eng, NULL);
        avx2_state_free((SilAvx2State*)eng);
#endif
    } else {
        cpu_scalar_set_attn_observer((SilScalarState*)eng, &obs);
        for (int p = 0; p < total_tokens; p++) cpu_scalar_forward_token((SilScalarState*)eng, toks[p], p, logits);
        cpu_scalar_set_attn_observer((SilScalarState*)eng, NULL);
        cpu_scalar_free((SilScalarState*)eng);
    }
    free(logits);
    free(toks);
    double t_fwd = sil_now_sec() - t0;

    /* For pre-RoPE K mode, keep post-RoPE K for ground-truth attention and un-rotate cap.k_all. */
    float* k_post = cap.k_all;
    float rope_theta = m->cfg.rope_theta;
    if (pre_rope) {
        size_t kv_tot = (size_t)L * (size_t)total_tokens * (size_t)kv_dim;
        k_post = (float*)malloc(kv_tot * sizeof(float));
        if (!k_post) {
            fprintf(stderr, "[BENCH-KVBITS] OOM allocating k_post buffer.\n");
            free(cap.k_all); free(cap.v_all); free(cap.q_all);
            bpe_free(bpe); sil_model_free(m);
            return 1;
        }
        memcpy(k_post, cap.k_all, kv_tot * sizeof(float));
        for (int l = 0; l < L; l++) {
            for (int p = 0; p < total_tokens; p++) {
                kvb_apply_rope_pos(cap.k_all + ((size_t)l * (size_t)total_tokens + (size_t)p) * (size_t)kv_dim,
                                   nkvh, hd, p, rope_theta, 1);
            }
        }
    }

    /* Encode fit & ctx tokens into shared cross-layer latent codes and pack INT4 caches. */
    int lps = L / n_sectors;
    int D_s = lps * 2 * kv_dim;
    float* X_fit = (float*)malloc((size_t)fit_tokens * (size_t)D_s * sizeof(float));
    float* X_ctx = (float*)malloc((size_t)ctx_tokens * (size_t)D_s * sizeof(float));
    float* U_s   = (float*)malloc((size_t)D_s * (size_t)sub_dim * sizeof(float));
    float* Z_fit_raw = (float*)calloc((size_t)fit_tokens * (size_t)code_dim, sizeof(float));
    float* Z_ctx_raw = (float*)calloc((size_t)ctx_tokens * (size_t)code_dim, sizeof(float));
    SilKvBitsCache cache_fit, cache_ctx;
    int init_ok = (X_fit && X_ctx && U_s && Z_fit_raw && Z_ctx_raw &&
                   sil_kvbits_init(&cache_fit, L, fit_tokens, code_dim, sector_dim, sector_stride, hd) == 0 &&
                   sil_kvbits_init(&cache_ctx, L, ctx_tokens, code_dim, sector_dim, sector_stride, hd) == 0);
    if (!init_ok) {
        fprintf(stderr, "[BENCH-KVBITS] Failed allocating latent encoder/cache buffers.\n");
        sil_kvbits_free(&cache_fit); sil_kvbits_free(&cache_ctx);
        free(X_fit); free(X_ctx); free(U_s); free(Z_fit_raw); free(Z_ctx_raw);
        free(cap.k_all); free(cap.v_all); free(cap.q_all);
        bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    for (int s = 0; s < n_sectors; s++) {
        int l0 = s * lps;
        int l1 = l0 + lps;
        kvb_build_sector_rows(&cap, l0, l1, 0, fit_tokens, X_fit);
        kvb_build_sector_rows(&cap, l0, l1, fit_tokens, ctx_tokens, X_ctx);
        kvb_fit_sector_basis(X_fit, fit_tokens, D_s, sub_dim, 0x26124050u + (uint32_t)s * 97u, U_s);
        for (int t = 0; t < fit_tokens; t++) {
            const float* xt = X_fit + (size_t)t * (size_t)D_s;
            float* zt = Z_fit_raw + (size_t)t * (size_t)code_dim + (size_t)s * (size_t)sub_dim;
            for (int r = 0; r < sub_dim; r++) {
                double acc = 0.0;
                for (int d = 0; d < D_s; d++) acc += (double)xt[d] * (double)U_s[(size_t)d * (size_t)sub_dim + (size_t)r];
                zt[r] = (float)acc;
            }
        }
        for (int t = 0; t < ctx_tokens; t++) {
            const float* xt = X_ctx + (size_t)t * (size_t)D_s;
            float* zt = Z_ctx_raw + (size_t)t * (size_t)code_dim + (size_t)s * (size_t)sub_dim;
            for (int r = 0; r < sub_dim; r++) {
                double acc = 0.0;
                for (int d = 0; d < D_s; d++) acc += (double)xt[d] * (double)U_s[(size_t)d * (size_t)sub_dim + (size_t)r];
                zt[r] = (float)acc;
            }
        }
    }
    free(X_fit); free(X_ctx); free(U_s);

    for (int t = 0; t < fit_tokens; t++) sil_kvbits_pack_token(&cache_fit, t, Z_fit_raw + (size_t)t * (size_t)code_dim);
    for (int t = 0; t < ctx_tokens; t++) sil_kvbits_pack_token(&cache_ctx, t, Z_ctx_raw + (size_t)t * (size_t)code_dim);

    size_t fp16_b = (size_t)L * 2u * (size_t)kv_dim * 2u;
    size_t fp32_b = fp16_b * 2u;
    size_t i4_b   = cache_ctx.bytes_per_tok + sizeof(float);
    double comp16 = (double)fp16_b / (double)i4_b;
    double comp32 = (double)fp32_b / (double)i4_b;
    double bw_ratio = (double)(2u * (size_t)kv_dim * 2u) / (double)((size_t)(sector_dim / 2) + sizeof(float));

    printf("[BENCH-KVBITS] mode=%s | model=%s | L=%d | fit=%d ctx=%d eval=%d | code_dim=%d sectors=%d span=%d (sector_dim=%d stride=%d) | ridge=%.3g | fwd=%.2fs\n",
           pre_rope ? "pre-rope" : "post-rope", model_path, L, fit_tokens, ctx_tokens, t_eval, code_dim, n_sectors, span, sector_dim, sector_stride, ridge, t_fwd);
    printf("  mem: %zu B/tok (vs %zu B FP16 = %.1fx | vs %zu B FP32 = %.1fx) | per-layer BW vs FP16 = %.2fx\n",
           i4_b, fp16_b, comp16, fp32_b, comp32, bw_ratio);
    printf("  layer  k_cos_f  k_cos_i4  v_cos_f  v_cos_i4  |  f32_mse   f32_cos  f32_pk%%  |  i4_mse    i4_cos   i4_pk%%\n");

    float* Z_fit = (float*)malloc((size_t)fit_tokens * (size_t)sector_dim * sizeof(float));
    double* G    = (double*)malloc((size_t)sector_dim * (size_t)sector_dim * sizeof(double));
    double* Lc   = (double*)malloc((size_t)sector_dim * (size_t)sector_dim * sizeof(double));
    double* rhs  = (double*)malloc((size_t)sector_dim * sizeof(double));
    double* sol  = (double*)malloc((size_t)sector_dim * sizeof(double));
    double* tmp  = (double*)malloc((size_t)sector_dim * sizeof(double));
    float* D_k   = (float*)malloc((size_t)hd * (size_t)sector_dim * sizeof(float));
    float* D_v   = (float*)malloc((size_t)hd * (size_t)sector_dim * sizeof(float));
    float* z_tmp = (float*)malloc((size_t)sector_dim * sizeof(float));
    float* q_til = (float*)malloc((size_t)sector_dim * sizeof(float));
    float* rec   = (float*)malloc((size_t)hd * sizeof(float));
    float* sc    = (float*)malloc((size_t)ctx_tokens * sizeof(float));
    float* o_full = (float*)malloc((size_t)hd * sizeof(float));
    float* o_f32  = (float*)malloc((size_t)hd * sizeof(float));
    float* o_i4   = (float*)malloc((size_t)hd * sizeof(float));
    float* o_mat  = (float*)malloc((size_t)hd * sizeof(float));
    float* kh_f32 = pre_rope ? (float*)malloc((size_t)ctx_tokens * (size_t)hd * sizeof(float)) : NULL;
    float* kh_i4  = pre_rope ? (float*)malloc((size_t)ctx_tokens * (size_t)hd * sizeof(float)) : NULL;
    float* vh_f32 = pre_rope ? (float*)malloc((size_t)ctx_tokens * (size_t)hd * sizeof(float)) : NULL;
    float* vh_i4  = pre_rope ? (float*)malloc((size_t)ctx_tokens * (size_t)hd * sizeof(float)) : NULL;
    float inv_sq = 1.0f / sqrtf((float)hd);

    double tot_kf = 0.0, tot_ki = 0.0, tot_vf = 0.0, tot_vi = 0.0;
    double tot_fmse = 0.0, tot_fcos = 0.0, tot_fpk = 0.0;
    double tot_imse = 0.0, tot_icos = 0.0, tot_ipk = 0.0;
    double max_parity_err = 0.0;
    int64_t tot_q = 0, tot_kv_n = 0;

    for (int l = 0; l < L; l++) {
        int off = sil_kvbits_sector_offset(&cache_fit, l);
        for (int t = 0; t < fit_tokens; t++) {
            sil_kvbits_unpack_sector(&cache_fit, t, l, Z_fit + (size_t)t * (size_t)sector_dim);
        }
        memset(G, 0, (size_t)sector_dim * (size_t)sector_dim * sizeof(double));
        for (int t = 0; t < fit_tokens; t++) {
            const float* zt = Z_fit + (size_t)t * (size_t)sector_dim;
            for (int r = 0; r < sector_dim; r++) {
                double zr = (double)zt[r];
                double* Gr = G + (size_t)r * (size_t)sector_dim;
                for (int c = 0; c <= r; c++) Gr[c] += zr * (double)zt[c];
            }
        }
        for (int r = 0; r < sector_dim; r++) G[(size_t)r * (size_t)sector_dim + (size_t)r] += (double)ridge;
        kvb_cholesky(G, sector_dim, Lc);

        double l_kf = 0.0, l_ki = 0.0, l_vf = 0.0, l_vi = 0.0;
        double l_fmse = 0.0, l_fcos = 0.0, l_fpk = 0.0;
        double l_imse = 0.0, l_icos = 0.0, l_ipk = 0.0;
        int l_q = 0, l_kv_n = 0;

        for (int kvh = 0; kvh < nkvh; kvh++) {
            for (int j = 0; j < hd; j++) {
                /* Solve K decoder row j */
                memset(rhs, 0, (size_t)sector_dim * sizeof(double));
                for (int t = 0; t < fit_tokens; t++) {
                    double y = (double)cap.k_all[((size_t)l * (size_t)total_tokens + (size_t)t) * (size_t)kv_dim + (size_t)kvh * (size_t)hd + (size_t)j];
                    const float* zt = Z_fit + (size_t)t * (size_t)sector_dim;
                    for (int r = 0; r < sector_dim; r++) rhs[r] += (double)zt[r] * y;
                }
                kvb_chol_solve(Lc, sector_dim, rhs, sol, tmp);
                for (int r = 0; r < sector_dim; r++) D_k[(size_t)j * (size_t)sector_dim + (size_t)r] = (float)sol[r];
                /* Solve V decoder row j */
                memset(rhs, 0, (size_t)sector_dim * sizeof(double));
                for (int t = 0; t < fit_tokens; t++) {
                    double y = (double)cap.v_all[((size_t)l * (size_t)total_tokens + (size_t)t) * (size_t)kv_dim + (size_t)kvh * (size_t)hd + (size_t)j];
                    const float* zt = Z_fit + (size_t)t * (size_t)sector_dim;
                    for (int r = 0; r < sector_dim; r++) rhs[r] += (double)zt[r] * y;
                }
                kvb_chol_solve(Lc, sector_dim, rhs, sol, tmp);
                for (int r = 0; r < sector_dim; r++) D_v[(size_t)j * (size_t)sector_dim + (size_t)r] = (float)sol[r];
            }

            /* Unseen T_ctx K/V reconstruction cosine (+ precomputed rotated K_hat when pre_rope). */
            for (int t = 0; t < ctx_tokens; t++) {
                const float* kt = cap.k_all + ((size_t)l * (size_t)total_tokens + (size_t)(fit_tokens + t)) * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
                const float* vt = cap.v_all + ((size_t)l * (size_t)total_tokens + (size_t)(fit_tokens + t)) * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
                const float* zr = Z_ctx_raw + (size_t)t * (size_t)code_dim;
                for (int s = 0; s < sector_dim; s++) z_tmp[s] = zr[(off + s) % code_dim];
                for (int j = 0; j < hd; j++) { double a = 0.0; for (int s = 0; s < sector_dim; s++) a += (double)D_k[(size_t)j * sector_dim + s] * z_tmp[s]; rec[j] = (float)a; }
                l_kf += kvb_cos(rec, kt, hd);
                if (pre_rope) { memcpy(kh_f32 + (size_t)t * hd, rec, (size_t)hd * sizeof(float)); kvb_apply_rope_pos(kh_f32 + (size_t)t * hd, 1, hd, fit_tokens + t, rope_theta, 0); }
                for (int j = 0; j < hd; j++) { double a = 0.0; for (int s = 0; s < sector_dim; s++) a += (double)D_v[(size_t)j * sector_dim + s] * z_tmp[s]; rec[j] = (float)a; }
                l_vf += kvb_cos(rec, vt, hd);
                if (pre_rope) memcpy(vh_f32 + (size_t)t * hd, rec, (size_t)hd * sizeof(float));

                sil_kvbits_unpack_sector(&cache_ctx, t, l, z_tmp);
                for (int j = 0; j < hd; j++) { double a = 0.0; for (int s = 0; s < sector_dim; s++) a += (double)D_k[(size_t)j * sector_dim + s] * z_tmp[s]; rec[j] = (float)a; }
                l_ki += kvb_cos(rec, kt, hd);
                if (pre_rope) { memcpy(kh_i4 + (size_t)t * hd, rec, (size_t)hd * sizeof(float)); kvb_apply_rope_pos(kh_i4 + (size_t)t * hd, 1, hd, fit_tokens + t, rope_theta, 0); }
                for (int j = 0; j < hd; j++) { double a = 0.0; for (int s = 0; s < sector_dim; s++) a += (double)D_v[(size_t)j * sector_dim + s] * z_tmp[s]; rec[j] = (float)a; }
                l_vi += kvb_cos(rec, vt, hd);
                if (pre_rope) memcpy(vh_i4 + (size_t)t * hd, rec, (size_t)hd * sizeof(float));
                l_kv_n++;
            }

            /* Unseen T_eval attention over unseen T_ctx */
            for (int et = 0; et < t_eval; et++) {
                int pos = fit_tokens + ctx_tokens + et;
                for (int g = 0; g < gqa; g++) {
                    int h = kvh * gqa + g;
                    const float* q = cap.q_all + ((size_t)l * (size_t)total_tokens + (size_t)pos) * (size_t)q_dim + (size_t)h * (size_t)hd;
                    float mx = -1e30f;
                    int pk_full = 0;
                    for (int t = 0; t < ctx_tokens; t++) {
                        const float* kt = k_post + ((size_t)l * (size_t)total_tokens + (size_t)(fit_tokens + t)) * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
                        double d0 = 0.0;
                        for (int j = 0; j < hd; j++) d0 += (double)q[j] * (double)kt[j];
                        float v = (float)d0 * inv_sq;
                        sc[t] = v;
                        if (v > mx) { mx = v; pk_full = t; }
                    }
                    double den = 0.0;
                    for (int t = 0; t < ctx_tokens; t++) { float e = expf(sc[t] - mx); sc[t] = e; den += (double)e; }
                    float inv_d = (den > 0.0) ? (float)(1.0 / den) : 0.0f;
                    memset(o_full, 0, (size_t)hd * sizeof(float));
                    for (int t = 0; t < ctx_tokens; t++) {
                        float p = sc[t] * inv_d;
                        const float* vt = cap.v_all + ((size_t)l * (size_t)total_tokens + (size_t)(fit_tokens + t)) * (size_t)kv_dim + (size_t)kvh * (size_t)hd;
                        for (int j = 0; j < hd; j++) o_full[j] += p * vt[j];
                    }

                    int pk_f = 0, pk_i = 0;
                    if (pre_rope) {
                        float mx_f = -1e30f, mx_i = -1e30f;
                        for (int t = 0; t < ctx_tokens; t++) {
                            double df = 0.0;
                            const float* kf = kh_f32 + (size_t)t * hd;
                            for (int j = 0; j < hd; j++) df += (double)q[j] * (double)kf[j];
                            float v = (float)df * inv_sq;
                            sc[t] = v;
                            if (v > mx_f) { mx_f = v; pk_f = t; }
                        }
                        double fd = 0.0;
                        for (int t = 0; t < ctx_tokens; t++) { float e = expf(sc[t] - mx_f); sc[t] = e; fd += (double)e; }
                        float inv_fd = (fd > 0.0) ? (float)(1.0 / fd) : 0.0f;
                        memset(o_f32, 0, (size_t)hd * sizeof(float));
                        for (int t = 0; t < ctx_tokens; t++) {
                            float p = sc[t] * inv_fd;
                            const float* vf = vh_f32 + (size_t)t * hd;
                            for (int j = 0; j < hd; j++) o_f32[j] += p * vf[j];
                        }
                        for (int t = 0; t < ctx_tokens; t++) {
                            double di = 0.0;
                            const float* ki = kh_i4 + (size_t)t * hd;
                            for (int j = 0; j < hd; j++) di += (double)q[j] * (double)ki[j];
                            float v = (float)di * inv_sq;
                            sc[t] = v;
                            if (v > mx_i) { mx_i = v; pk_i = t; }
                        }
                        double id = 0.0;
                        for (int t = 0; t < ctx_tokens; t++) { float e = expf(sc[t] - mx_i); sc[t] = e; id += (double)e; }
                        float inv_id = (id > 0.0) ? (float)(1.0 / id) : 0.0f;
                        memset(o_i4, 0, (size_t)hd * sizeof(float));
                        for (int t = 0; t < ctx_tokens; t++) {
                            float p = sc[t] * inv_id;
                            const float* vi = vh_i4 + (size_t)t * hd;
                            for (int j = 0; j < hd; j++) o_i4[j] += p * vi[j];
                        }
                    } else {
                        /* Folded FP32 latent attention (exact equivalent of materialized Z_ctx_raw). */
                        for (int s = 0; s < sector_dim; s++) {
                            double acc = 0.0;
                            for (int j = 0; j < hd; j++) {
                                acc += (double)q[j] * (double)D_k[(size_t)j * (size_t)sector_dim + (size_t)s];
                            }
                            q_til[s] = (float)acc;
                        }
                        float mx_f = -1e30f, mx_i = -1e30f;
                        for (int t = 0; t < ctx_tokens; t++) {
                            const float* zr = Z_ctx_raw + (size_t)t * (size_t)code_dim;
                            sil_kvbits_unpack_sector(&cache_ctx, t, l, z_tmp);
                            double df = 0.0, di = 0.0;
                            for (int s = 0; s < sector_dim; s++) {
                                double qt = (double)q_til[s];
                                df += qt * (double)zr[(off + s) % code_dim];
                                di += qt * (double)z_tmp[s];
                            }
                            sc[t] = (float)df * inv_sq;
                            if ((float)df > mx_f) { mx_f = (float)df; pk_f = t; }
                            if ((float)di > mx_i) { mx_i = (float)di; pk_i = t; }
                        }
                        double fden = 0.0;
                        for (int t = 0; t < ctx_tokens; t++) { float e = expf(sc[t] - mx_f * inv_sq); sc[t] = e; fden += (double)e; }
                        float inv_fd = (fden > 0.0) ? (float)(1.0 / fden) : 0.0f;
                        memset(z_tmp, 0, (size_t)sector_dim * sizeof(float));
                        for (int t = 0; t < ctx_tokens; t++) {
                            float p = sc[t] * inv_fd;
                            const float* zr = Z_ctx_raw + (size_t)t * (size_t)code_dim;
                            for (int s = 0; s < sector_dim; s++) z_tmp[s] += p * zr[(off + s) % code_dim];
                        }
                        for (int j = 0; j < hd; j++) {
                            double acc = 0.0;
                            for (int s = 0; s < sector_dim; s++) acc += (double)D_v[(size_t)j * (size_t)sector_dim + (size_t)s] * (double)z_tmp[s];
                            o_f32[j] = (float)acc;
                        }
                        sil_kvbits_attend_codespace(&cache_ctx, l, q, D_k, D_v, o_i4);
                        if (et == 0 && g == 0) {
                            sil_kvbits_attend_materialized(&cache_ctx, l, q, D_k, D_v, NULL, o_mat);
                            for (int j = 0; j < hd; j++) {
                                double pe = fabs((double)o_i4[j] - (double)o_mat[j]);
                                if (pe > max_parity_err) max_parity_err = pe;
                            }
                        }
                    }
                    double fse = 0.0, ise = 0.0;
                    for (int j = 0; j < hd; j++) {
                        double d1 = (double)o_f32[j] - (double)o_full[j];
                        double d2 = (double)o_i4[j]  - (double)o_full[j];
                        fse += d1 * d1;
                        ise += d2 * d2;
                    }
                    l_fmse += fse / (double)hd;
                    l_imse += ise / (double)hd;
                    l_fcos += kvb_cos(o_f32, o_full, hd);
                    l_icos += kvb_cos(o_i4,  o_full, hd);
                    l_fpk  += (pk_f == pk_full) ? 1.0 : 0.0;
                    l_ipk  += (pk_i == pk_full) ? 1.0 : 0.0;
                    l_q++;
                }
            }
        }
        tot_kf += l_kf; tot_ki += l_ki; tot_vf += l_vf; tot_vi += l_vi;
        tot_fmse += l_fmse; tot_fcos += l_fcos; tot_fpk += l_fpk;
        tot_imse += l_imse; tot_icos += l_icos; tot_ipk += l_ipk;
        tot_q += l_q; tot_kv_n += l_kv_n;

        if (l % 4 == 0 || l == L - 1) {
            double ik = 1.0 / (double)l_kv_n, iq = 1.0 / (double)l_q;
            printf("  L%-4d   %6.4f    %6.4f   %6.4f    %6.4f  | %8.5f   %6.4f   %5.1f%%  | %8.5f   %6.4f   %5.1f%%\n",
                   l, l_kf * ik, l_ki * ik, l_vf * ik, l_vi * ik,
                   l_fmse * iq, l_fcos * iq, 100.0 * l_fpk * iq,
                   l_imse * iq, l_icos * iq, 100.0 * l_ipk * iq);
        }
    }
    double ik = 1.0 / (double)tot_kv_n, iq = 1.0 / (double)tot_q;
    printf("  MEAN    %6.4f    %6.4f   %6.4f    %6.4f  | %8.5f   %6.4f   %5.1f%%  | %8.5f   %6.4f   %5.1f%%\n",
           tot_kf * ik, tot_ki * ik, tot_vf * ik, tot_vi * ik,
           tot_fmse * iq, tot_fcos * iq, 100.0 * tot_fpk * iq,
           tot_imse * iq, tot_icos * iq, 100.0 * tot_ipk * iq);
    printf("  parity(codespace vs materialized): max_err=%.8f | elapsed=%.2fs\n",
           max_parity_err, sil_now_sec() - t0);

    free(Z_fit); free(G); free(Lc); free(rhs); free(sol); free(tmp);
    free(D_k); free(D_v); free(z_tmp); free(q_til); free(rec); free(sc);
    free(o_full); free(o_f32); free(o_i4); free(o_mat);
    free(kh_f32); free(kh_i4); free(vh_f32); free(vh_i4);
    if (pre_rope) free(k_post);
    sil_kvbits_free(&cache_fit); sil_kvbits_free(&cache_ctx);
    free(Z_fit_raw); free(Z_ctx_raw);
    free(cap.k_all); free(cap.v_all); free(cap.q_all);
    bpe_free(bpe); sil_model_free(m);
    return 0;
}
