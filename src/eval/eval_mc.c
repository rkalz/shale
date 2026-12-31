#include "eval/eval_internal.h"

int eval_score_mc_tsv_ex(const char* model_path, const char* bpe_path,
                         const char* in_tsv_path, const char* out_tsv_path,
                         const char* backend_name, int num_threads,
                         int max_items, int ctx_override, SilKvType kv_type) {
    double t0 = sil_now_sec();
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[SCORE-MC] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (ctx_override >= 64 && ctx_override <= 8192) {
        m->cfg.max_seq_len = ctx_override;
    }
    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
    int nt = (num_threads > 0) ? num_threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, 0, kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "[SCORE-MC] Failed to create backend '%s'\n", be);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }
    FILE* fin = fopen(in_tsv_path, "rb");
    FILE* fout = fopen(out_tsv_path, "wb");
    if (!fin || !fout) {
        fprintf(stderr, "[SCORE-MC] Cannot open input/output TSV: %s -> %s\n", in_tsv_path, out_tsv_path);
        if (fin) fclose(fin);
        if (fout) fclose(fout);
        sil_engine_free(eng);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    int32_t V = m->cfg.vocab_size;
    int32_t max_seq = m->cfg.max_seq_len;
    int32_t tok_cap = max_seq + 512;
    int32_t bos = eval_bos_id(bpe);
    float* logits = (float*)malloc((size_t)V * sizeof(float));
    float* shared_logits = (float*)malloc((size_t)V * sizeof(float));
    int32_t* ptoks = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    int32_t* c_ftoks[8];
    for (int c = 0; c < 8; c++) c_ftoks[c] = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    char* line = NULL;
    size_t line_cap = 0, line_len = 0;
    size_t txt_cap = 65536u;
    char* prompt_buf = (char*)malloc(txt_cap);
    char* choice_buf = (char*)malloc(txt_cap);
    char* full_buf = (char*)malloc(txt_cap * 2u);

    int total = 0, ok_raw = 0, ok_norm = 0;
    for (;;) {
        if (max_items > 0 && total >= max_items) break;
        int rc = eval_read_line_dyn(fin, &line, &line_cap, &line_len);
        if (rc <= 0) break;
        if (line_len == 0) continue;

        /* Split up to 11 tab fields: id, gold_idx, prompt, choice0..choice7 */
        char* fields[11];
        size_t flens[11];
        int nflds = 0;
        char* p = line;
        while (nflds < 11) {
            char* tab = strchr(p, '\t');
            fields[nflds] = p;
            if (!tab) {
                flens[nflds] = strlen(p);
                nflds++;
                break;
            }
            flens[nflds] = (size_t)(tab - p);
            *tab = '\0';
            nflds++;
            p = tab + 1;
        }
        if (nflds < 5) continue;
        int gold_idx = atoi(fields[1]);
        int n_choices = nflds - 3;
        if (n_choices > 8) n_choices = 8;

        size_t plen_raw = eval_unescape_tsv(fields[2], flens[2], prompt_buf, txt_cap);
        ptoks[0] = bos;
        int32_t np = 1 + bpe_encode(bpe, prompt_buf, plen_raw, ptoks + 1, tok_cap - 1);

        int32_t c_nf[8] = {0}, c_lcp[8] = {0};
        size_t c_clen[8] = {0};
        int any_overflow = 0;
        int32_t shared_pref = -1;
        for (int c = 0; c < n_choices; c++) {
            size_t clen_raw = eval_unescape_tsv(fields[3 + c], flens[3 + c], choice_buf, txt_cap);
            c_clen[c] = clen_raw;
            size_t full_len = plen_raw + clen_raw;
            if (full_len + 1u >= txt_cap * 2u) full_len = txt_cap * 2u - 2u;
            size_t copy_p = (plen_raw < full_len) ? plen_raw : full_len;
            size_t copy_c = full_len - copy_p;
            memcpy(full_buf, prompt_buf, copy_p);
            memcpy(full_buf + copy_p, choice_buf, copy_c);
            full_buf[full_len] = '\0';

            c_ftoks[c][0] = bos;
            int32_t nf = 1 + bpe_encode(bpe, full_buf, full_len, c_ftoks[c] + 1, tok_cap - 1);
            int32_t lcp = 0;
            int32_t min_n = (np < nf) ? np : nf;
            while (lcp < min_n && ptoks[lcp] == c_ftoks[c][lcp]) lcp++;
            if (lcp < 1) lcp = 1;
            if (lcp >= nf) lcp = (nf > 1) ? (nf - 1) : 1;

            if (nf > max_seq) {
                any_overflow = 1;
                int32_t drop = nf - max_seq;
                memmove(c_ftoks[c], c_ftoks[c] + drop, (size_t)max_seq * sizeof(int32_t));
                nf = max_seq;
                lcp = (lcp > drop) ? (lcp - drop) : 1;
                if (lcp >= nf) lcp = (nf > 1) ? (nf - 1) : 1;
            }
            c_nf[c] = nf;
            c_lcp[c] = lcp;
            int32_t sp = lcp - 1;
            if (shared_pref < 0 || sp < shared_pref) shared_pref = sp;
        }

        /* Shared-prompt KV prefix rewind + cached last-token logits (prefills prompt once/item!) */
        int use_shared = (!any_overflow && shared_pref >= 0 && shared_logits != NULL);
        if (use_shared) {
            sil_engine_reset_kv(eng);
            if (shared_pref > 0) {
                sil_engine_prefill(eng, ptoks, shared_pref, 0);
            }
            sil_engine_forward_token(eng, ptoks[shared_pref], shared_pref, shared_logits);
        }

        double raw_sc[8];
        double norm_sc[8];
        int pred_raw = 0, pred_norm = 0;
        for (int c = 0; c < n_choices; c++) {
            int32_t nf = c_nf[c];
            int32_t lcp = c_lcp[c];
            const int32_t* ftoks = c_ftoks[c];
            size_t clen_raw = c_clen[c];
            double sum_lp = 0.0;
            if (nf >= 2) {
                if (use_shared) {
                    int32_t start_pos = shared_pref;
                    if (lcp - 1 == shared_pref) {
                        sum_lp += (double)eval_compute_logprob_and_ranks(shared_logits, V, ftoks[shared_pref + 1], NULL, NULL);
                        start_pos = shared_pref + 1;
                    }
                    for (int32_t pos = start_pos; pos < nf - 1; pos++) {
                        sil_engine_forward_token(eng, ftoks[pos], pos, logits);
                        if (pos >= lcp - 1) {
                            sum_lp += (double)eval_compute_logprob_and_ranks(logits, V, ftoks[pos + 1], NULL, NULL);
                        }
                    }
                } else {
                    sil_engine_reset_kv(eng);
                    if (lcp > 1) sil_engine_prefill(eng, ftoks, lcp - 1, 0);
                    for (int32_t pos = lcp - 1; pos < nf - 1; pos++) {
                        sil_engine_forward_token(eng, ftoks[pos], pos, logits);
                        sum_lp += (double)eval_compute_logprob_and_ranks(logits, V, ftoks[pos + 1], NULL, NULL);
                    }
                }
            }
            raw_sc[c] = sum_lp;
            norm_sc[c] = sum_lp / (double)((clen_raw > 0u) ? clen_raw : 1u);
            if (raw_sc[c] > raw_sc[pred_raw]) pred_raw = c;
            if (norm_sc[c] > norm_sc[pred_norm]) pred_norm = c;
        }

        if (pred_raw == gold_idx) ok_raw++;
        if (pred_norm == gold_idx) ok_norm++;
        total++;

        fprintf(fout, "%s\t%d\t%d\t%d\t", fields[0], gold_idx, pred_raw, pred_norm);
        for (int c = 0; c < n_choices; c++) {
            fprintf(fout, "%s%.6f", c ? "," : "", raw_sc[c]);
        }
        fputc('\t', fout);
        for (int c = 0; c < n_choices; c++) {
            fprintf(fout, "%s%.6f", c ? "," : "", norm_sc[c]);
        }
        fputc('\n', fout);
        fflush(fout);
    }

    double dt = sil_now_sec() - t0;
    printf("[SCORE-MC] N=%d | acc_raw=%.2f%% (%d/%d) | acc_norm=%.2f%% (%d/%d) | backend=%s | threads=%d | elapsed=%.2fs\n",
           total,
           total > 0 ? (100.0 * (double)ok_raw / (double)total) : 0.0, ok_raw, total,
           total > 0 ? (100.0 * (double)ok_norm / (double)total) : 0.0, ok_norm, total,
           sil_engine_name(eng), nt, dt);
    fflush(stdout);

    free(full_buf); free(choice_buf); free(prompt_buf); free(line);
    for (int c = 0; c < 8; c++) free(c_ftoks[c]);
    free(ptoks); free(shared_logits); free(logits);
    fclose(fout); fclose(fin);
    sil_engine_free(eng);
    bpe_free(bpe);
    sil_model_free(m);
    return 0;
}

int eval_score_mc_tsv(const char* model_path, const char* bpe_path,
                      const char* in_tsv_path, const char* out_tsv_path,
                      const char* backend_name, int num_threads,
                      int max_items, int ctx_override) {
    return eval_score_mc_tsv_ex(model_path, bpe_path, in_tsv_path, out_tsv_path,
                                backend_name, num_threads, max_items, ctx_override, SIL_KV_FP32);
}

