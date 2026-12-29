#include "eval/eval_internal.h"
#include "train/fs_opsd.h"

typedef struct {
    float   base_adv;
    char*   stu_txt;  size_t su_len;
    char*   rsp_txt;  size_t rs_len;
    float*  lp_stu;
    float*  lp_prv;
    float*  h_norm;
    int32_t nr;
} FsOpsdRow;

static int fs_opsd_cmp_float(const void* a, const void* b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    return (fa < fb) ? -1 : ((fa > fb) ? 1 : 0);
}

static float fs_opsd_pct(const float* sorted, size_t n, float q) {
    if (!sorted || n == 0u) return 0.0f;
    double idx = (double)q * (double)(n - 1u);
    size_t lo = (size_t)idx;
    size_t hi = (lo + 1u < n) ? (lo + 1u) : lo;
    float frac = (float)(idx - (double)lo);
    return sorted[lo] * (1.0f - frac) + sorted[hi] * frac;
}

static int fs_opsd_score_seq(SilEngine* eng, const int32_t* ptoks, int32_t np,
                             const int32_t* rtoks, int32_t nr, int32_t bos,
                             int32_t V, int32_t max_seq, float* logits,
                             float* out_lp, float* out_h) {
    sil_engine_reset_kv(eng);
    if (np + nr + 1 > max_seq) {
        int32_t keep_p = max_seq - nr - 1;
        if (keep_p < 0) return -1;
        ptoks += (np - keep_p);
        np = keep_p;
    }
    int32_t pos = 0;
    sil_engine_forward_token(eng, bos, pos++, logits);
    if (np > 0) {
        if (np > 1) {
            sil_engine_prefill(eng, ptoks, np - 1, pos);
            pos += (np - 1);
        }
        sil_engine_forward_token(eng, ptoks[np - 1], pos++, logits);
    }
    for (int32_t j = 0; j < nr; j++) {
        out_lp[j] = eval_compute_logprob_and_ranks(logits, V, rtoks[j], NULL, NULL);
        if (out_h) out_h[j] = sil_fs_opsd_norm_entropy(logits, V);
        if (j + 1 < nr) {
            sil_engine_forward_token(eng, rtoks[j], pos++, logits);
        }
    }
    return 0;
}

/* Input TSV:  <base_adv>\t<student_prompt_esc>\t<priv_prompt_esc>\t<resp_esc>
 * Output TSV: <base_adv>\t<student_prompt_esc>\t<resp_esc>\t<csv_tok_advs>
 * Passing tau <= 0 enables quantile auto-tau (p75); sharp <= 0 uses 0.25*(p90-p10). */
int eval_score_fs_opsd_tsv(const char* model_path, const char* bpe_path,
                           const char* in_tsv_path, const char* out_tsv_path,
                           const char* backend_name, int num_threads,
                           int ctx_override, SilKvType kv_type,
                           float tau, float sharp, float clip,
                           float blend, float unpriv_scale) {
    double t0 = sil_now_sec();
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[FS-OPSD] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (ctx_override >= 64 && ctx_override <= 8192) m->cfg.max_seq_len = ctx_override;
    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
    int nt = (num_threads > 0) ? num_threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, 0, kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "[FS-OPSD] Failed to create backend '%s'\n", be);
        bpe_free(bpe); sil_model_free(m);
        return 1;
    }
    FILE* fin = fopen(in_tsv_path, "rb");
    FILE* fout = fopen(out_tsv_path, "wb");
    if (!fin || !fout) {
        fprintf(stderr, "[FS-OPSD] Cannot open input/output TSV: %s -> %s\n", in_tsv_path, out_tsv_path);
        if (fin) fclose(fin);
        if (fout) fclose(fout);
        sil_engine_free(eng); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    int32_t V = m->cfg.vocab_size;
    int32_t max_seq = m->cfg.max_seq_len;
    int32_t tok_cap = max_seq + 512;
    int32_t bos = eval_bos_id(bpe);
    size_t txt_cap = 65536u;

    float* logits = (float*)malloc((size_t)V * sizeof(float));
    float* lp_stu = (float*)malloc((size_t)tok_cap * sizeof(float));
    float* lp_prv = (float*)malloc((size_t)tok_cap * sizeof(float));
    float* h_norm = (float*)malloc((size_t)tok_cap * sizeof(float));
    int32_t* p_stu = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    int32_t* p_prv = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    int32_t* rtoks = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    char* stu_buf = (char*)malloc(txt_cap);
    char* prv_buf = (char*)malloc(txt_cap);
    char* rsp_buf = (char*)malloc(txt_cap);
    char* line = NULL;
    size_t line_cap = 0, line_len = 0;

    size_t rcap = 64u, n_rows = 0u, n_toks = 0u, h_cap = 1024u;
    FsOpsdRow* rows = (FsOpsdRow*)calloc(rcap, sizeof(FsOpsdRow));
    float* all_h = (float*)malloc(h_cap * sizeof(float));

    if (!logits || !lp_stu || !lp_prv || !h_norm || !p_stu || !p_prv || !rtoks ||
        !stu_buf || !prv_buf || !rsp_buf || !rows || !all_h) {
        fprintf(stderr, "[FS-OPSD] OOM allocating scoring buffers\n");
        free(logits); free(lp_stu); free(lp_prv); free(h_norm);
        free(p_stu); free(p_prv); free(rtoks);
        free(stu_buf); free(prv_buf); free(rsp_buf); free(line);
        free(rows); free(all_h);
        fclose(fout); fclose(fin);
        sil_engine_free(eng); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    for (;;) {
        int rc = eval_read_line_dyn(fin, &line, &line_cap, &line_len);
        if (rc <= 0) break;
        if (line_len == 0) continue;
        char* t1 = strchr(line, '\t');
        char* t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
        char* t3 = t2 ? strchr(t2 + 1, '\t') : NULL;
        if (!t1 || !t2 || !t3) continue;
        *t1 = '\0'; *t2 = '\0'; *t3 = '\0';
        char* ep = NULL;
        float base_adv = (float)strtod(line, &ep);
        if (ep == line || !isfinite(base_adv)) continue;

        size_t slen = strlen(t1 + 1), plen = strlen(t2 + 1), rlen = strlen(t3 + 1);
        size_t need = slen > plen ? slen : plen;
        if (rlen > need) need = rlen;
        if (need + 4u > txt_cap) {
            size_t ncap = need + 1024u;
            char* ns = (char*)realloc(stu_buf, ncap);
            char* np = (char*)realloc(prv_buf, ncap);
            char* nr = (char*)realloc(rsp_buf, ncap);
            if (!ns || !np || !nr) break;
            stu_buf = ns; prv_buf = np; rsp_buf = nr; txt_cap = ncap;
        }
        size_t su_len = eval_unescape_tsv(t1 + 1, slen, stu_buf, txt_cap);
        size_t pr_len = eval_unescape_tsv(t2 + 1, plen, prv_buf, txt_cap);
        size_t rs_len = eval_unescape_tsv(t3 + 1, rlen, rsp_buf, txt_cap);
        if (su_len == 0 || pr_len == 0 || rs_len == 0) continue;

        int32_t np_s = bpe_encode(bpe, stu_buf, su_len, p_stu, tok_cap);
        int32_t np_p = bpe_encode(bpe, prv_buf, pr_len, p_prv, tok_cap);
        int32_t nr_t = bpe_encode(bpe, rsp_buf, rs_len, rtoks, tok_cap);
        if (np_s < 1 || np_p < 1 || nr_t < 1) continue;
        if (nr_t > max_seq - 2) nr_t = max_seq - 2;
        if (nr_t < 1) continue;

        if (fs_opsd_score_seq(eng, p_stu, np_s, rtoks, nr_t, bos, V, max_seq, logits, lp_stu, h_norm) != 0) continue;
        if (fs_opsd_score_seq(eng, p_prv, np_p, rtoks, nr_t, bos, V, max_seq, logits, lp_prv, NULL) != 0) continue;

        if (n_rows >= rcap) {
            rcap *= 2u;
            FsOpsdRow* nrw = (FsOpsdRow*)realloc(rows, rcap * sizeof(FsOpsdRow));
            if (!nrw) break;
            rows = nrw;
        }
        if (n_toks + (size_t)nr_t > h_cap) {
            while (n_toks + (size_t)nr_t > h_cap) h_cap *= 2u;
            float* nah = (float*)realloc(all_h, h_cap * sizeof(float));
            if (!nah) break;
            all_h = nah;
        }
        FsOpsdRow* rr = &rows[n_rows];
        rr->base_adv = base_adv;
        rr->su_len = su_len;
        rr->rs_len = rs_len;
        rr->nr = nr_t;
        rr->stu_txt = (char*)malloc(su_len + 1u);
        rr->rsp_txt = (char*)malloc(rs_len + 1u);
        rr->lp_stu = (float*)malloc((size_t)nr_t * sizeof(float));
        rr->lp_prv = (float*)malloc((size_t)nr_t * sizeof(float));
        rr->h_norm = (float*)malloc((size_t)nr_t * sizeof(float));
        if (!rr->stu_txt || !rr->rsp_txt || !rr->lp_stu || !rr->lp_prv || !rr->h_norm) {
            free(rr->stu_txt); free(rr->rsp_txt); free(rr->lp_stu); free(rr->lp_prv); free(rr->h_norm);
            break;
        }
        memcpy(rr->stu_txt, stu_buf, su_len + 1u);
        memcpy(rr->rsp_txt, rsp_buf, rs_len + 1u);
        memcpy(rr->lp_stu, lp_stu, (size_t)nr_t * sizeof(float));
        memcpy(rr->lp_prv, lp_prv, (size_t)nr_t * sizeof(float));
        memcpy(rr->h_norm, h_norm, (size_t)nr_t * sizeof(float));
        memcpy(all_h + n_toks, h_norm, (size_t)nr_t * sizeof(float));
        n_toks += (size_t)nr_t;
        n_rows++;
    }

    float p10 = 0.0f, p25 = 0.0f, p50 = 0.0f, p75 = 0.0f, p90 = 0.0f;
    if (n_toks > 0u) {
        qsort(all_h, n_toks, sizeof(float), fs_opsd_cmp_float);
        p10 = fs_opsd_pct(all_h, n_toks, 0.10f);
        p25 = fs_opsd_pct(all_h, n_toks, 0.25f);
        p50 = fs_opsd_pct(all_h, n_toks, 0.50f);
        p75 = fs_opsd_pct(all_h, n_toks, 0.75f);
        p90 = fs_opsd_pct(all_h, n_toks, 0.90f);
    }

    int auto_tau = (tau <= 0.0f);
    int auto_sharp = (sharp <= 0.0f);
    SilFsOpsdCfg cfg = sil_fs_opsd_cfg_default();
    cfg.entropy_tau = auto_tau ? p75 : tau;
    float spread = 0.25f * (p90 - p10);
    if (spread < 0.02f) spread = 0.02f;
    cfg.gate_sharpness = auto_sharp ? spread : sharp;
    if (clip > 0.0f) cfg.kl_clip = clip;
    cfg.unpriv_scale = unpriv_scale;

    double sum_h = 0.0, sum_g = 0.0;
    size_t n_fork = 0u;
    for (size_t i = 0u; i < n_rows; i++) {
        FsOpsdRow* rr = &rows[i];
        fprintf(fout, "%.6f\t", rr->base_adv);
        eval_write_escaped_tsv(fout, rr->stu_txt, rr->su_len);
        fputc('\t', fout);
        eval_write_escaped_tsv(fout, rr->rsp_txt, rr->rs_len);
        fputc('\t', fout);
        for (int32_t j = 0; j < rr->nr; j++) {
            float g = sil_fs_opsd_fork_gate(rr->h_norm[j], &cfg);
            if (g < 0.5f) n_fork++;
            float fs_a = sil_fs_opsd_token_adv(rr->lp_stu[j], rr->lp_stu[j], rr->lp_prv[j], rr->h_norm[j], &cfg);
            float tot = rr->base_adv + blend * fs_a;
            if (!isfinite(tot)) tot = rr->base_adv;
            if (tot > cfg.kl_clip) tot = cfg.kl_clip;
            if (tot < -cfg.kl_clip) tot = -cfg.kl_clip;
            fprintf(fout, "%s%.5f", j ? "," : "", tot);
            sum_h += (double)rr->h_norm[j];
            sum_g += (double)g;
        }
        fputc('\n', fout);
        free(rr->stu_txt); free(rr->rsp_txt);
        free(rr->lp_stu); free(rr->lp_prv); free(rr->h_norm);
    }
    fflush(fout);

    double dt = sil_now_sec() - t0;
    printf("[FS-OPSD] rows=%zu | toks=%zu | H_p10=%.4f p25=%.4f p50=%.4f p75=%.4f p90=%.4f\n",
           n_rows, n_toks, p10, p25, p50, p75, p90);
    printf("[FS-OPSD] mode=%s | tau=%.4f sharp=%.4f | mean_H=%.4f mean_gate=%.4f fork_frac=%.1f%% | blend=%.3f | backend=%s | elapsed=%.2fs\n",
           (auto_tau || auto_sharp) ? "auto-q75" : "fixed",
           cfg.entropy_tau, cfg.gate_sharpness,
           n_toks ? (sum_h / (double)n_toks) : 0.0,
           n_toks ? (sum_g / (double)n_toks) : 0.0,
           n_toks ? (100.0 * (double)n_fork / (double)n_toks) : 0.0,
           blend, sil_engine_name(eng), dt);
    fflush(stdout);

    free(all_h); free(rows);
    free(logits); free(lp_stu); free(lp_prv); free(h_norm);
    free(p_stu); free(p_prv); free(rtoks);
    free(stu_buf); free(prv_buf); free(rsp_buf); free(line);
    fclose(fout); fclose(fin);
    sil_engine_free(eng); bpe_free(bpe); sil_model_free(m);
    return (n_rows > 0) ? 0 : 1;
}
