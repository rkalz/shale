#include "eval/eval_internal.h"
#include "runtime/sieve_kv_runtime.h"

typedef struct {
    const char* label;
    int         use_sparse;
    int         use_iso;
    double      nll_sum;
    double      elapsed_sum;
    int         tok_sum;
    int         scored_sum;
    int         niah_ok;
    int         niah_tot;
} SieveModeRes;

static int eval_sieve_run_window(SilEngine* eng, const SilConfig* cfg,
                                 const int32_t* toks, int n_prefill, int n_eval,
                                 int budget, int recent_win, int n_clusters,
                                 float imp_temp, int dense_layers,
                                 int use_sparse, int use_iso,
                                 const int32_t* niah_toks, int niah_len,
                                 int32_t niah_ans_tok, float* logits,
                                 SieveModeRes* acc) {
    int32_t V = cfg->vocab_size;
    if (use_sparse) {
        if (sil_engine_set_sieve_kv(eng, budget, recent_win, n_clusters, imp_temp, dense_layers, use_iso) != 0) {
            return -1;
        }
    } else {
        sil_engine_set_sieve_kv(eng, 0, 0, 0, 0.0f, 0, 0);
    }

    sil_engine_reset_kv(eng);
    double t0 = sil_now_sec();
    for (int i = 0; i < n_prefill; i++) {
        sil_engine_forward_token(eng, toks[i], i, NULL);
    }
    double sum_nll = 0.0;
    for (int j = 0; j < n_eval; j++) {
        int pos = n_prefill + j;
        sil_engine_forward_token(eng, toks[pos - 1], pos - 1, logits);
        float lp = eval_compute_logprob_and_ranks(logits, V, toks[pos], NULL, NULL);
        sum_nll -= (double)lp;
    }
    acc->elapsed_sum += sil_now_sec() - t0;
    acc->nll_sum += sum_nll;
    acc->tok_sum += (n_prefill + n_eval);
    acc->scored_sum += n_eval;
    acc->use_sparse = use_sparse;
    acc->use_iso = use_iso;

    if (niah_toks && niah_len > 2) {
        sil_engine_reset_kv(eng);
        for (int i = 0; i < niah_len - 1; i++) {
            sil_engine_forward_token(eng, niah_toks[i], i, NULL);
        }
        int32_t pred = sil_engine_forward_token(eng, niah_toks[niah_len - 1], niah_len - 1, logits);
        acc->niah_ok += (pred == niah_ans_tok) ? 1 : 0;
        acc->niah_tot += 1;
    }
    return 0;
}

int eval_sieve_ppl(const char* model_path, const char* bpe_path, const char* corpus_path,
                   const char* backend_name, int num_threads, int ctx_override,
                   int prefill_tokens, int eval_tokens, int budget, int recent_win,
                   int n_clusters, float imp_temp, int dense_layers, int n_windows) {
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[SIEVE-PPL] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (ctx_override >= 128 && ctx_override <= 8192) m->cfg.max_seq_len = ctx_override;
    if (n_windows < 1) n_windows = 1;
    FILE* fc = fopen(corpus_path, "rb");
    if (!fc) {
        fprintf(stderr, "[SIEVE-PPL] Cannot open corpus: %s\n", corpus_path);
        bpe_free(bpe); sil_model_free(m);
        return 1;
    }
    size_t cap_bytes = 524288u;
    char* text = (char*)malloc(cap_bytes + 1u);
    size_t nread = fread(text, 1, cap_bytes, fc);
    fclose(fc);
    text[nread] = '\0';

    int need_tot = prefill_tokens + eval_tokens + 4;
    if (need_tot > m->cfg.max_seq_len) {
        prefill_tokens = m->cfg.max_seq_len - eval_tokens - 4;
    }
    if (prefill_tokens < 64 || eval_tokens < 16) {
        fprintf(stderr, "[SIEVE-PPL] Sequence too short for ctx=%d\n", m->cfg.max_seq_len);
        free(text); bpe_free(bpe); sil_model_free(m);
        return 1;
    }
    int win_len = prefill_tokens + eval_tokens;
    int max_toks = n_windows * win_len + 64;
    int32_t* toks = (int32_t*)malloc((size_t)max_toks * sizeof(int32_t));
    int32_t ntok = bpe_encode(bpe, text, nread, toks, max_toks);
    free(text);
    int actual_w = ntok / win_len;
    if (actual_w < 1) {
        fprintf(stderr, "[SIEVE-PPL] Corpus produced %d tokens, need >= %d\n", ntok, win_len);
        free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }
    if (actual_w > n_windows) actual_w = n_windows;

    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
    int nt = (num_threads > 0) ? num_threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, 0, SIL_KV_FP32, "kernels");
    float* logits = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
    int32_t* niah_toks = (int32_t*)malloc((size_t)(win_len + 8) * sizeof(int32_t));
    if (!eng || !logits || !niah_toks) {
        fprintf(stderr, "[SIEVE-PPL] Failed to create backend '%s' or alloc scratch\n", be);
        if (eng) sil_engine_free(eng);
        free(niah_toks); free(logits); free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    printf("[SIEVE-PPL] model=%s | backend=%s | ctx=%d | windows=%d | prefill=%d eval=%d | budget=%d recent=%d C=%d imp_temp=%.2f dense_L=%d\n",
           model_path, sil_engine_name(eng), m->cfg.max_seq_len, actual_w,
           prefill_tokens, eval_tokens, budget, recent_win, n_clusters, imp_temp, dense_layers);

    SieveModeRes res[3];
    memset(res, 0, sizeof(res));
    res[0].label = "dense";
    res[1].label = "iso";
    res[2].label = "sieve";

    for (int w = 0; w < actual_w; w++) {
        const int32_t* wt = toks + (size_t)w * (size_t)win_len;
        int niah_len = (win_len > m->cfg.max_seq_len - 1) ? (m->cfg.max_seq_len - 1) : win_len;
        memcpy(niah_toks, wt, (size_t)niah_len * sizeof(int32_t));
        int32_t ans_tok = wt[niah_len / 5];
        if (niah_len > 32) {
            int probe_pos = niah_len / 5;
            for (int k = 0; k < 6; k++) niah_toks[niah_len - 6 + k] = wt[probe_pos - 6 + k];
            ans_tok = wt[probe_pos];
        }
        eval_sieve_run_window(eng, &m->cfg, wt, prefill_tokens, eval_tokens,
                              budget, recent_win, n_clusters, imp_temp, dense_layers,
                              0, 0, niah_toks, niah_len, ans_tok, logits, &res[0]);
        eval_sieve_run_window(eng, &m->cfg, wt, prefill_tokens, eval_tokens,
                              budget, recent_win, n_clusters, imp_temp, dense_layers,
                              1, 1, niah_toks, niah_len, ans_tok, logits, &res[1]);
        eval_sieve_run_window(eng, &m->cfg, wt, prefill_tokens, eval_tokens,
                              budget, recent_win, n_clusters, imp_temp, dense_layers,
                              1, 0, niah_toks, niah_len, ans_tok, logits, &res[2]);
    }

    double base_ppl = exp((res[0].nll_sum / (double)(res[0].scored_sum > 0 ? res[0].scored_sum : 1)));
    for (int i = 0; i < 3; i++) {
        double nll = res[i].nll_sum / (double)(res[i].scored_sum > 0 ? res[i].scored_sum : 1);
        double ppl = exp(nll > 20.0 ? 20.0 : nll);
        double tps = (res[i].elapsed_sum > 1e-6) ? ((double)res[i].tok_sum / res[i].elapsed_sum) : 0.0;
        printf("  %-6s | nll=%.4f | ppl=%.3f (%+.3f) | niah=%d/%d | %.1f tok/s | %.2fs\n",
               res[i].label, nll, ppl, ppl - base_ppl, res[i].niah_ok, res[i].niah_tot, tps, res[i].elapsed_sum);
    }
    fflush(stdout);

    sil_engine_free(eng);
    free(niah_toks); free(logits); free(toks);
    bpe_free(bpe); sil_model_free(m);
    return 0;
}
