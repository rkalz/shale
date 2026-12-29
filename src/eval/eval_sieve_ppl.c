#include "eval/eval_internal.h"
#include "runtime/sieve_kv_runtime.h"

typedef struct {
    const char* label;
    int         use_sparse;
    int         use_iso;
    double      nll;
    double      ppl;
    double      tok_s;
    double      elapsed;
} SieveModeRes;

static int eval_sieve_run_mode(SilEngine* eng, const SilConfig* cfg,
                               const int32_t* toks, int n_prefill, int n_eval,
                               int budget, int recent_win, int n_clusters,
                               float imp_temp, int dense_layers,
                               int use_sparse, int use_iso,
                               int32_t* out_niah_ok, int n_niah,
                               const int32_t* niah_toks, int niah_len,
                               int32_t niah_ans_tok,
                               SieveModeRes* out_res) {
    int32_t V = cfg->vocab_size;
    float* logits = (float*)malloc((size_t)V * sizeof(float));
    if (!logits) return -1;

    if (use_sparse) {
        if (sil_engine_set_sieve_kv(eng, budget, recent_win, n_clusters, imp_temp, dense_layers, use_iso) != 0) {
            free(logits);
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
    double dt = sil_now_sec() - t0;
    out_res->elapsed = dt;
    out_res->tok_s = (dt > 1e-6) ? ((double)(n_prefill + n_eval) / dt) : 0.0;
    out_res->nll = sum_nll / (double)((n_eval > 0) ? n_eval : 1);
    out_res->ppl = exp(out_res->nll > 20.0 ? 20.0 : out_res->nll);
    out_res->use_sparse = use_sparse;
    out_res->use_iso = use_iso;

    if (out_niah_ok && n_niah > 0 && niah_toks && niah_len > 2) {
        sil_engine_reset_kv(eng);
        for (int i = 0; i < niah_len - 1; i++) {
            sil_engine_forward_token(eng, niah_toks[i], i, NULL);
        }
        int32_t pred = sil_engine_forward_token(eng, niah_toks[niah_len - 1], niah_len - 1, logits);
        *out_niah_ok = (pred == niah_ans_tok) ? 1 : 0;
    }
    free(logits);
    return 0;
}

int eval_sieve_ppl(const char* model_path, const char* bpe_path, const char* corpus_path,
                   const char* backend_name, int num_threads, int ctx_override,
                   int prefill_tokens, int eval_tokens, int budget, int recent_win,
                   int n_clusters, float imp_temp, int dense_layers) {
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[SIEVE-PPL] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (ctx_override >= 128 && ctx_override <= 8192) {
        m->cfg.max_seq_len = ctx_override;
    }
    FILE* fc = fopen(corpus_path, "rb");
    if (!fc) {
        fprintf(stderr, "[SIEVE-PPL] Cannot open corpus: %s\n", corpus_path);
        bpe_free(bpe); sil_model_free(m);
        return 1;
    }
    size_t cap_bytes = 262144u;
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

    int32_t* toks = (int32_t*)malloc((size_t)(m->cfg.max_seq_len + 64) * sizeof(int32_t));
    int32_t ntok = bpe_encode(bpe, text, nread, toks, m->cfg.max_seq_len);
    free(text);
    if (ntok < prefill_tokens + eval_tokens) {
        fprintf(stderr, "[SIEVE-PPL] Corpus produced %d tokens, need %d\n", ntok, prefill_tokens + eval_tokens);
        free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    /* Build a deterministic in-corpus repeat-key NIAH probe at ~20% depth */
    int niah_len = prefill_tokens + eval_tokens;
    if (niah_len > m->cfg.max_seq_len - 1) niah_len = m->cfg.max_seq_len - 1;
    int32_t* niah_toks = (int32_t*)malloc((size_t)(niah_len + 8) * sizeof(int32_t));
    memcpy(niah_toks, toks, (size_t)niah_len * sizeof(int32_t));
    int32_t ans_tok = toks[niah_len / 5];
    if (niah_len > 32) {
        int probe_pos = niah_len / 5;
        for (int k = 0; k < 6; k++) niah_toks[niah_len - 6 + k] = toks[probe_pos - 6 + k];
        ans_tok = toks[probe_pos];
    }

    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
    int nt = (num_threads > 0) ? num_threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, 0, SIL_KV_FP32, "kernels");
    if (!eng) {
        fprintf(stderr, "[SIEVE-PPL] Failed to create backend '%s'\n", be);
        free(niah_toks); free(toks); bpe_free(bpe); sil_model_free(m);
        return 1;
    }

    printf("[SIEVE-PPL] model=%s | backend=%s | ctx=%d | prefill=%d eval=%d | budget=%d recent=%d C=%d imp_temp=%.2f dense_L=%d\n",
           model_path, sil_engine_name(eng), m->cfg.max_seq_len,
           prefill_tokens, eval_tokens, budget, recent_win, n_clusters, imp_temp, dense_layers);

    SieveModeRes res[3];
    int32_t niah_ok[3] = {0, 0, 0};
    memset(res, 0, sizeof(res));
    res[0].label = "dense";
    res[1].label = "iso";
    res[2].label = "sieve";

    eval_sieve_run_mode(eng, &m->cfg, toks, prefill_tokens, eval_tokens,
                        budget, recent_win, n_clusters, imp_temp, dense_layers,
                        0, 0, &niah_ok[0], 1, niah_toks, niah_len, ans_tok, &res[0]);
    eval_sieve_run_mode(eng, &m->cfg, toks, prefill_tokens, eval_tokens,
                        budget, recent_win, n_clusters, imp_temp, dense_layers,
                        1, 1, &niah_ok[1], 1, niah_toks, niah_len, ans_tok, &res[1]);
    eval_sieve_run_mode(eng, &m->cfg, toks, prefill_tokens, eval_tokens,
                        budget, recent_win, n_clusters, imp_temp, dense_layers,
                        1, 0, &niah_ok[2], 1, niah_toks, niah_len, ans_tok, &res[2]);

    for (int i = 0; i < 3; i++) {
        double dppl = res[i].ppl - res[0].ppl;
        printf("  %-6s | nll=%.4f | ppl=%.3f (%+.3f) | niah=%d/1 | %.1f tok/s | %.2fs\n",
               res[i].label, res[i].nll, res[i].ppl, dppl, niah_ok[i], res[i].tok_s, res[i].elapsed);
    }
    fflush(stdout);

    sil_engine_free(eng);
    free(niah_toks);
    free(toks);
    bpe_free(bpe);
    sil_model_free(m);
    return 0;
}
