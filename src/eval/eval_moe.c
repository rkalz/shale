#include "eval/eval_internal.h"

/* ---- Fine-Grained Sparse MoE Inspector (--inspect-moe) & Clone-and-Split ---- */

#define MOE_INS_MAX_CATS   32
#define MOE_INS_TOP_TOKS   6
#define MOE_INS_MAX_DOCS   256

typedef struct {
    int32_t tok_id;
    float   score;
} MoeTopTok;

typedef struct {
    char     name[64];
    int32_t* toks;
    int32_t  n_toks;
    int32_t  cap_toks;
    int32_t* doc_off;
    int32_t* doc_len;
    int32_t  n_docs;
    int32_t  cap_docs;
    double   nll_sum;
    uint64_t eval_toks;
    uint64_t eval_bytes;
} MoeInsCat;

typedef struct {
    int32_t n_layers;
    int32_t n_experts;
    int32_t top_k;
    int32_t n_cats;
    int32_t cur_cat;
    int32_t prev_moe_layer;
    int32_t prev_top1;
    uint64_t* freq;         /* [L][E][C] */
    double*   ramp_sum;     /* [L][E][C] */
    double*   act_sum;      /* [L][E] */
    uint64_t* act_cnt;      /* [L][E] */
    double*   ent_sum;      /* [L] */
    uint64_t* route_toks;   /* [L] */
    uint64_t* coact;        /* [L][E][E] */
    double*   peep_cos_sum; /* [L][E][E] */
    uint64_t* markov;       /* [L][E_prev][E_cur] */
    MoeTopTok* top_toks;    /* [L][E][MOE_INS_TOP_TOKS] */
} MoeInsStats;

static void moe_ins_on_route(const SilMoeRouteInfo* info, void* user) {
    MoeInsStats* s = (MoeInsStats*)user;
    if (!s || !info) return;
    int32_t l = info->layer;
    int32_t E = s->n_experts;
    int32_t C = s->n_cats;
    int32_t c = s->cur_cat;
    if (l < 0 || l >= s->n_layers || c < 0 || c >= C) return;

    s->ent_sum[l] += (double)info->router_entropy;
    s->route_toks[l]++;

    int32_t tk = info->top_k;
    if (tk > SIL_MOE_MAX_TOPK) tk = SIL_MOE_MAX_TOPK;
    for (int32_t j = 0; j < tk; j++) {
        int32_t e = info->top_idx[j];
        if (e < 0 || e >= E) continue;
        float w = info->top_w[j];
        float ramp = w * info->out_l2[j];
        s->freq[((size_t)l * E + e) * C + c]++;
        s->ramp_sum[((size_t)l * E + e) * C + c] += (double)ramp;
        s->act_sum[(size_t)l * E + e] += (double)info->active_frac[j];
        s->act_cnt[(size_t)l * E + e]++;

        MoeTopTok* tt = s->top_toks + ((size_t)l * E + e) * MOE_INS_TOP_TOKS;
        int dup = -1;
        int min_i = 0;
        for (int k = 0; k < MOE_INS_TOP_TOKS; k++) {
            if (tt[k].tok_id == info->token_id) { dup = k; break; }
            if (tt[k].score < tt[min_i].score) min_i = k;
        }
        if (dup >= 0) {
            if (ramp > tt[dup].score) tt[dup].score = ramp;
        } else if (ramp > tt[min_i].score) {
            tt[min_i].tok_id = info->token_id;
            tt[min_i].score = ramp;
        }
    }
    if (tk >= 2) {
        int32_t e0 = info->top_idx[0];
        int32_t e1 = info->top_idx[1];
        if (e0 >= 0 && e0 < E && e1 >= 0 && e1 < E) {
            size_t base = (size_t)l * E * E;
            s->coact[base + (size_t)e0 * E + e1]++;
            s->coact[base + (size_t)e1 * E + e0]++;
            s->peep_cos_sum[base + (size_t)e0 * E + e1] += (double)info->top2_cos;
            s->peep_cos_sum[base + (size_t)e1 * E + e0] += (double)info->top2_cos;
        }
    }
    if (tk >= 1) {
        int32_t top1 = info->top_idx[0];
        if (s->prev_moe_layer >= 0 && s->prev_top1 >= 0 && s->prev_top1 < E && top1 >= 0 && top1 < E && l > s->prev_moe_layer) {
            s->markov[((size_t)l * E + s->prev_top1) * E + top1]++;
        }
        s->prev_moe_layer = l;
        s->prev_top1 = top1;
    }
}

static void moe_json_esc_fputs(FILE* f, const char* s, size_t len) {
    fputc('"', f);
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"')       fputs("\\\"", f);
        else if (c == '\\') fputs("\\\\", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c >= 32 && c < 127) fputc((int)c, f);
        else if (c >= 128)  fputc((int)c, f);
    }
    fputc('"', f);
}

static void moe_run_reset(int use_avx2, void* eng) {
#if SIL_HAVE_X86_AVX2
    if (use_avx2) { avx2_state_reset_kv((SilAvx2State*)eng); return; }
#else
    (void)use_avx2;
#endif
    cpu_scalar_reset_kv((SilScalarState*)eng);
}

static void moe_run_set_obs(int use_avx2, void* eng, const SilMoeObserver* obs) {
#if SIL_HAVE_X86_AVX2
    if (use_avx2) { avx2_set_moe_observer((SilAvx2State*)eng, obs); return; }
#else
    (void)use_avx2;
#endif
    cpu_scalar_set_moe_observer((SilScalarState*)eng, obs);
}

static int32_t moe_run_fwd(int use_avx2, void* eng, int32_t tok, int32_t pos, float* out_logits) {
#if SIL_HAVE_X86_AVX2
    if (use_avx2) return avx2_forward_token((SilAvx2State*)eng, tok, pos, out_logits);
#else
    (void)use_avx2;
#endif
    return cpu_scalar_forward_token((SilScalarState*)eng, tok, pos, out_logits);
}

int eval_inspect_moe(const char* model_path, const char* bpe_path,
                     const char* probes_tsv_path, const char* out_json_path,
                     const char* backend_name, int num_threads,
                     int max_toks_per_cat, int do_knockout, int ko_toks_per_cat) {
    double t0 = sil_now_sec();
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[INSPECT-MOE] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (!(m->cfg.arch_flags & SIL_FLAG_MOE) || m->moe.n_experts <= 0) {
        fprintf(stderr, "[INSPECT-MOE] Model is not a Sparse MoE model (SIL_FLAG_MOE not set).\n");
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }
    FILE* fin = fopen(probes_tsv_path, "rb");
    if (!fin) {
        fprintf(stderr, "[INSPECT-MOE] Cannot open probes TSV: %s\n", probes_tsv_path);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    if (max_toks_per_cat <= 0) max_toks_per_cat = 1024;
    if (ko_toks_per_cat <= 0) ko_toks_per_cat = 64;
    int32_t win_max = (m->cfg.max_seq_len < 256) ? m->cfg.max_seq_len : 256;
    int32_t V = m->cfg.vocab_size;
    int32_t L = m->cfg.n_layers;
    int32_t E = m->moe.n_experts;
    int32_t bos = eval_bos_id(bpe);

    MoeInsCat* cats = (MoeInsCat*)calloc(MOE_INS_MAX_CATS, sizeof(MoeInsCat));
    int32_t n_cats = 0;
    char* line = NULL;
    size_t line_cap = 0, line_len = 0;
    size_t txt_cap = 65536u;
    char* txt_buf = (char*)malloc(txt_cap);
    int32_t* tok_tmp = (int32_t*)malloc((size_t)(win_max + 32) * sizeof(int32_t));

    while (eval_read_line_dyn(fin, &line, &line_cap, &line_len) > 0) {
        if (line_len == 0) continue;
        char* tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        const char* cname = line;
        const char* tesc = tab + 1;
        size_t tesc_len = strlen(tesc);
        if (tesc_len + 2u > txt_cap) {
            size_t nc = tesc_len + 64u;
            char* nb = (char*)realloc(txt_buf, nc);
            if (!nb) break;
            txt_buf = nb;
            txt_cap = nc;
        }
        size_t tlen = eval_unescape_tsv(tesc, tesc_len, txt_buf, txt_cap);
        if (tlen < 4) continue;

        int32_t ci = -1;
        for (int32_t i = 0; i < n_cats; i++) {
            if (strcmp(cats[i].name, cname) == 0) { ci = i; break; }
        }
        if (ci < 0) {
            if (n_cats >= MOE_INS_MAX_CATS) continue;
            ci = n_cats++;
            snprintf(cats[ci].name, sizeof(cats[ci].name), "%s", cname);
        }
        MoeInsCat* ct = &cats[ci];
        if (ct->n_toks >= max_toks_per_cat || ct->n_docs >= MOE_INS_MAX_DOCS) continue;

        int32_t rem = max_toks_per_cat - ct->n_toks;
        int32_t cap_enc = (rem < win_max) ? rem : win_max;
        if (cap_enc < 2) continue;
        int32_t nt = bpe_encode(bpe, txt_buf, tlen, tok_tmp, cap_enc);
        if (nt < 2) continue;
        if (ct->n_toks + nt > ct->cap_toks) {
            int32_t nc = (ct->cap_toks > 0) ? (ct->cap_toks * 2) : 256;
            while (nc < ct->n_toks + nt) nc *= 2;
            ct->toks = (int32_t*)realloc(ct->toks, (size_t)nc * sizeof(int32_t));
            ct->cap_toks = nc;
        }
        if (ct->n_docs >= ct->cap_docs) {
            int32_t nc = (ct->cap_docs > 0) ? (ct->cap_docs * 2) : 16;
            ct->doc_off = (int32_t*)realloc(ct->doc_off, (size_t)nc * sizeof(int32_t));
            ct->doc_len = (int32_t*)realloc(ct->doc_len, (size_t)nc * sizeof(int32_t));
            ct->cap_docs = nc;
        }
        ct->doc_off[ct->n_docs] = ct->n_toks;
        ct->doc_len[ct->n_docs] = nt;
        memcpy(ct->toks + ct->n_toks, tok_tmp, (size_t)nt * sizeof(int32_t));
        ct->n_toks += nt;
        ct->n_docs++;
    }
    fclose(fin);
    free(tok_tmp);
    free(txt_buf);
    free(line);

    if (n_cats <= 0) {
        fprintf(stderr, "[INSPECT-MOE] No valid <category>\\t<text> probes found in %s\n", probes_tsv_path);
        free(cats);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    int use_avx2 = 0;
    void* eng = NULL;
    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
#if SIL_HAVE_X86_AVX2
    if (strcmp(be, "scalar") != 0) {
        int fast_vnni = (strcmp(be, "avx2") != 0) ? 1 : 0;
        int nt = (num_threads > 0) ? num_threads : 4;
        eng = avx2_state_create_opts(m, nt, fast_vnni, SIL_KV_FP32);
        if (eng) use_avx2 = 1;
    }
#else
    (void)be; (void)num_threads;
#endif
    if (!eng) {
        eng = cpu_scalar_create_kv(m, 1, 0, SIL_KV_FP32);
        use_avx2 = 0;
    }
    if (!eng) {
        fprintf(stderr, "[INSPECT-MOE] Failed to initialize CPU engine.\n");
        for (int32_t c = 0; c < n_cats; c++) { free(cats[c].toks); free(cats[c].doc_off); free(cats[c].doc_len); }
        free(cats);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    MoeInsStats stats;
    memset(&stats, 0, sizeof(stats));
    stats.n_layers = L;
    stats.n_experts = E;
    stats.top_k = m->moe.top_k;
    stats.n_cats = n_cats;
    stats.freq         = (uint64_t*)calloc((size_t)L * E * n_cats, sizeof(uint64_t));
    stats.ramp_sum     = (double*)calloc((size_t)L * E * n_cats, sizeof(double));
    stats.act_sum      = (double*)calloc((size_t)L * E, sizeof(double));
    stats.act_cnt      = (uint64_t*)calloc((size_t)L * E, sizeof(uint64_t));
    stats.ent_sum      = (double*)calloc((size_t)L, sizeof(double));
    stats.route_toks   = (uint64_t*)calloc((size_t)L, sizeof(uint64_t));
    stats.coact        = (uint64_t*)calloc((size_t)L * E * E, sizeof(uint64_t));
    stats.peep_cos_sum = (double*)calloc((size_t)L * E * E, sizeof(double));
    stats.markov       = (uint64_t*)calloc((size_t)L * E * E, sizeof(uint64_t));
    stats.top_toks     = (MoeTopTok*)calloc((size_t)L * E * MOE_INS_TOP_TOKS, sizeof(MoeTopTok));
    for (size_t i = 0; i < (size_t)L * E * MOE_INS_TOP_TOKS; i++) {
        stats.top_toks[i].tok_id = -1;
        stats.top_toks[i].score = -1.0f;
    }
    float* logits = (float*)malloc((size_t)V * sizeof(float));

    /* Pass 1: single-pass profiling across all sub-domain probes */
    SilMoeObserver obs;
    obs.ko_layer = -1;
    obs.ko_expert = -1;
    obs.on_route = moe_ins_on_route;
    obs.user = &stats;
    moe_run_set_obs(use_avx2, eng, &obs);

    for (int32_t c = 0; c < n_cats; c++) {
        stats.cur_cat = c;
        MoeInsCat* ct = &cats[c];
        for (int32_t di = 0; di < ct->n_docs; di++) {
            const int32_t* dt = ct->toks + ct->doc_off[di];
            int32_t dn = ct->doc_len[di];
            if (dn < 2) continue;
            moe_run_reset(use_avx2, eng);
            for (int32_t p = 0; p < dn - 1 && p < win_max - 1; p++) {
                stats.prev_moe_layer = -1;
                stats.prev_top1 = -1;
                moe_run_fwd(use_avx2, eng, dt[p], p, logits);
                int32_t tgt = dt[p + 1];
                if (tgt >= 0 && tgt < V) {
                    float lp = eval_compute_logprob_and_ranks(logits, V, tgt, NULL, NULL);
                    ct->nll_sum -= (double)lp;
                    ct->eval_toks++;
                    int32_t plen = 0;
                    const char* piece = bpe_decode_token(bpe, tgt, &plen);
                    if (piece && plen > 0) ct->eval_bytes += (uint64_t)plen;
                }
            }
        }
    }
    (void)bos;

    /* Pass 2: optional single-expert knockout (dLoss) ablation */
    double* ko_base_nll = NULL;
    double* ko_dloss_cat = NULL; /* [L][E][C] */
    double* ko_dloss_all = NULL; /* [L][E] */
    uint64_t* ko_tok_cnt = NULL;
    if (do_knockout) {
        ko_base_nll  = (double*)calloc((size_t)n_cats, sizeof(double));
        ko_dloss_cat = (double*)calloc((size_t)L * E * n_cats, sizeof(double));
        ko_dloss_all = (double*)calloc((size_t)L * E, sizeof(double));
        ko_tok_cnt   = (uint64_t*)calloc((size_t)n_cats, sizeof(uint64_t));

        SilMoeObserver kobs;
        kobs.on_route = NULL;
        kobs.user = NULL;
        kobs.ko_layer = -1;
        kobs.ko_expert = -1;
        moe_run_set_obs(use_avx2, eng, &kobs);

        uint64_t ko_tot = 0;
        for (int32_t c = 0; c < n_cats; c++) {
            MoeInsCat* ct = &cats[c];
            int32_t used = 0;
            for (int32_t di = 0; di < ct->n_docs && used < ko_toks_per_cat; di++) {
                const int32_t* dt = ct->toks + ct->doc_off[di];
                int32_t dn = ct->doc_len[di];
                int32_t lim = ko_toks_per_cat - used;
                if (dn - 1 > lim) dn = lim + 1;
                if (dn < 2) continue;
                moe_run_reset(use_avx2, eng);
                for (int32_t p = 0; p < dn - 1 && p < win_max - 1; p++) {
                    moe_run_fwd(use_avx2, eng, dt[p], p, logits);
                    int32_t tgt = dt[p + 1];
                    if (tgt >= 0 && tgt < V) {
                        ko_base_nll[c] -= (double)eval_compute_logprob_and_ranks(logits, V, tgt, NULL, NULL);
                        ko_tok_cnt[c]++;
                        used++;
                    }
                }
            }
            if (ko_tok_cnt[c] > 0) {
                ko_base_nll[c] /= (double)ko_tok_cnt[c];
                ko_tot += ko_tok_cnt[c];
            }
        }

        for (int32_t l = 0; l < L; l++) {
            if (!m->layers[l].is_moe) continue;
            for (int32_t e = 0; e < E; e++) {
                kobs.ko_layer = l;
                kobs.ko_expert = e;
                moe_run_set_obs(use_avx2, eng, &kobs);
                double sum_dl = 0.0;
                for (int32_t c = 0; c < n_cats; c++) {
                    if (ko_tok_cnt[c] == 0) continue;
                    MoeInsCat* ct = &cats[c];
                    double nll = 0.0;
                    int32_t used = 0;
                    for (int32_t di = 0; di < ct->n_docs && used < ko_toks_per_cat; di++) {
                        const int32_t* dt = ct->toks + ct->doc_off[di];
                        int32_t dn = ct->doc_len[di];
                        int32_t lim = ko_toks_per_cat - used;
                        if (dn - 1 > lim) dn = lim + 1;
                        if (dn < 2) continue;
                        moe_run_reset(use_avx2, eng);
                        for (int32_t p = 0; p < dn - 1 && p < win_max - 1; p++) {
                            moe_run_fwd(use_avx2, eng, dt[p], p, logits);
                            int32_t tgt = dt[p + 1];
                            if (tgt >= 0 && tgt < V) {
                                nll -= (double)eval_compute_logprob_and_ranks(logits, V, tgt, NULL, NULL);
                                used++;
                            }
                        }
                    }
                    double dloss = (nll / (double)ko_tok_cnt[c]) - ko_base_nll[c];
                    ko_dloss_cat[((size_t)l * E + e) * n_cats + c] = dloss;
                    sum_dl += dloss * (double)ko_tok_cnt[c];
                }
                if (ko_tot > 0) ko_dloss_all[(size_t)l * E + e] = sum_dl / (double)ko_tot;
            }
        }
    }
    moe_run_set_obs(use_avx2, eng, NULL);

    /* Write JSON report */
    FILE* fo = out_json_path ? fopen(out_json_path, "wb") : NULL;
    if (out_json_path && !fo) {
        fprintf(stderr, "[INSPECT-MOE] Cannot write JSON report: %s\n", out_json_path);
    }
    double ideal_pct = 100.0 / (double)E;
    if (fo) {
        fputs("{\"available\":true,\"model\":", fo);
        moe_json_esc_fputs(fo, model_path, strlen(model_path));
        fprintf(fo, ",\"n_layers\":%d,\"n_experts\":%d,\"top_k\":%d,\"first_moe_layer\":%d,"
                    "\"ideal_load_pct\":%.3f,\"has_knockout\":%s,\"elapsed_s\":%.2f,\"categories\":[",
                L, E, m->moe.top_k, m->moe.first_moe_layer, ideal_pct,
                do_knockout ? "true" : "false", sil_now_sec() - t0);
        for (int32_t c = 0; c < n_cats; c++) {
            double loss = cats[c].eval_toks ? (cats[c].nll_sum / (double)cats[c].eval_toks) : 0.0;
            double ppl = cats[c].eval_toks ? exp(loss) : 0.0;
            double bpb = (cats[c].eval_bytes > 0) ? (cats[c].nll_sum / ((double)cats[c].eval_bytes * 0.6931471805599453)) : 0.0;
            if (c) fputc(',', fo);
            fputs("{\"name\":", fo);
            moe_json_esc_fputs(fo, cats[c].name, strlen(cats[c].name));
            fprintf(fo, ",\"tokens\":%llu,\"loss\":%.4f,\"ppl\":%.2f,\"bpb\":%.4f}",
                    (unsigned long long)cats[c].eval_toks, loss, ppl, bpb);
        }
        fputs("],\"layers\":[", fo);
        int wrote_l = 0;
        for (int32_t l = 0; l < L; l++) {
            if (!m->layers[l].is_moe) continue;
            if (wrote_l++) fputc(',', fo);
            double ent = stats.route_toks[l] ? (stats.ent_sum[l] / (double)stats.route_toks[l]) : 0.0;
            double denom = (double)(stats.route_toks[l] > 0 ? stats.route_toks[l] : 1u) * (double)m->moe.top_k;
            fprintf(fo, "{\"layer\":%d,\"entropy\":%.4f,\"tokens\":%llu,\"experts\":[",
                    l, ent, (unsigned long long)stats.route_toks[l]);
            for (int32_t e = 0; e < E; e++) {
                uint64_t ef = 0;
                double eramp = 0.0;
                int32_t top_c = 0;
                double top_cr = -1.0;
                for (int32_t c = 0; c < n_cats; c++) {
                    ef += stats.freq[((size_t)l * E + e) * n_cats + c];
                    double r = stats.ramp_sum[((size_t)l * E + e) * n_cats + c];
                    eramp += r;
                    if (r > top_cr) { top_cr = r; top_c = c; }
                }
                double load_pct = 100.0 * (double)ef / denom;
                double avg_ramp = ef ? (eramp / (double)ef) : 0.0;
                double act_pct = stats.act_cnt[(size_t)l * E + e]
                    ? (100.0 * stats.act_sum[(size_t)l * E + e] / (double)stats.act_cnt[(size_t)l * E + e]) : 0.0;
                double ko = (do_knockout && ko_dloss_all) ? ko_dloss_all[(size_t)l * E + e] : 0.0;
                double top_share = (eramp > 1e-12) ? (top_cr / eramp) : 0.0;
                const char* role = "generalist";
                if (load_pct < ideal_pct * 0.25 || (do_knockout && ko < 0.002 && load_pct < ideal_pct * 1.1)) role = "weak";
                else if (do_knockout && ko > 0.08 && top_share < 0.25) role = "bottleneck";
                else if (top_share >= 0.18) role = "specialist";

                if (e) fputc(',', fo);
                fprintf(fo, "{\"e\":%d,\"pct\":%.2f,\"ramp\":%.4f,\"act_pct\":%.1f,\"ko_dloss\":%.5f,"
                            "\"role\":\"%s\",\"top_cat\":%d,\"top_share\":%.3f,\"by_cat_pct\":[",
                        e, load_pct, avg_ramp, act_pct, ko, role, top_c, top_share);
                for (int32_t c = 0; c < n_cats; c++) {
                    uint64_t cf = stats.freq[((size_t)l * E + e) * n_cats + c];
                    double c_tot = 0.0;
                    for (int32_t ee = 0; ee < E; ee++) c_tot += (double)stats.freq[((size_t)l * E + ee) * n_cats + c];
                    fprintf(fo, "%s%.2f", c ? "," : "", c_tot > 0.0 ? (100.0 * (double)cf / c_tot) : 0.0);
                }
                fputs("],\"by_cat_ramp\":[", fo);
                for (int32_t c = 0; c < n_cats; c++) {
                    uint64_t cf = stats.freq[((size_t)l * E + e) * n_cats + c];
                    double cr = stats.ramp_sum[((size_t)l * E + e) * n_cats + c];
                    fprintf(fo, "%s%.4f", c ? "," : "", cf ? (cr / (double)cf) : 0.0);
                }
                fputs("],\"by_cat_ko\":[", fo);
                for (int32_t c = 0; c < n_cats; c++) {
                    double ck = (do_knockout && ko_dloss_cat) ? ko_dloss_cat[((size_t)l * E + e) * n_cats + c] : 0.0;
                    fprintf(fo, "%s%.5f", c ? "," : "", ck);
                }
                fputs("],\"top_tokens\":[", fo);
                const MoeTopTok* tt = stats.top_toks + ((size_t)l * E + e) * MOE_INS_TOP_TOKS;
                int wt = 0;
                for (int k = 0; k < MOE_INS_TOP_TOKS; k++) {
                    if (tt[k].tok_id < 0) continue;
                    int32_t plen = 0;
                    const char* ps = bpe_decode_token(bpe, tt[k].tok_id, &plen);
                    if (!ps || plen <= 0) continue;
                    if (wt++) fputc(',', fo);
                    moe_json_esc_fputs(fo, ps, (size_t)plen);
                }
                fputs("]}", fo);
            }
            /* HOPE/PEEP top co-activated pairs (>50% overlap or top 3) */
            fputs("],\"redundant_pairs\":[", fo);
            int wp = 0;
            for (int32_t a = 0; a < E; a++) {
                uint64_t ca = stats.act_cnt[(size_t)l * E + a];
                for (int32_t b = a + 1; b < E; b++) {
                    uint64_t cb = stats.act_cnt[(size_t)l * E + b];
                    uint64_t mn = (ca < cb) ? ca : cb;
                    if (mn == 0) continue;
                    uint64_t co = stats.coact[(size_t)l * E * E + (size_t)a * E + b];
                    double ov = (double)co / (double)mn;
                    if (ov >= 0.60) {
                        double cos_m = co ? (stats.peep_cos_sum[(size_t)l * E * E + (size_t)a * E + b] / (double)co) : 0.0;
                        if (wp++) fputc(',', fo);
                        fprintf(fo, "{\"a\":%d,\"b\":%d,\"overlap\":%.3f,\"cos\":%.3f}", a, b, ov, cos_m);
                    }
                }
            }
            fputs("]}", fo);
        }
        fputs("],\"recommendations\":[", fo);
        fprintf(fo, "\"Use RAMP (w*||E||) and Knockout dLoss together to separate bias-pushed filler from true specialists.\"]}\n");
        fclose(fo);
    }

    printf("[INSPECT-MOE] Model=%s | L=%d E=%d top_k=%d | cats=%d | knockout=%s | elapsed=%.2fs%s%s\n",
           model_path, L, E, m->moe.top_k, n_cats, do_knockout ? "ON" : "OFF", sil_now_sec() - t0,
           out_json_path ? " -> " : "", out_json_path ? out_json_path : "");
    for (int32_t c = 0; c < n_cats; c++) {
        double loss = cats[c].eval_toks ? (cats[c].nll_sum / (double)cats[c].eval_toks) : 0.0;
        printf("  cat %-22s | tok=%4llu | loss=%.3f | ppl=%.2f\n",
               cats[c].name, (unsigned long long)cats[c].eval_toks, loss, cats[c].eval_toks ? exp(loss) : 0.0);
    }
    fflush(stdout);

    free(ko_tok_cnt); free(ko_dloss_all); free(ko_dloss_cat); free(ko_base_nll);
    free(logits);
    free(stats.top_toks); free(stats.markov); free(stats.peep_cos_sum); free(stats.coact);
    free(stats.route_toks); free(stats.ent_sum); free(stats.act_cnt); free(stats.act_sum);
    free(stats.ramp_sum); free(stats.freq);
#if SIL_HAVE_X86_AVX2
    if (use_avx2) avx2_state_free((SilAvx2State*)eng);
    else cpu_scalar_free((SilScalarState*)eng);
#else
    cpu_scalar_free((SilScalarState*)eng);
#endif
    for (int32_t c = 0; c < n_cats; c++) { free(cats[c].toks); free(cats[c].doc_off); free(cats[c].doc_len); }
    free(cats);
    bpe_free(bpe);
    sil_model_free(m);
    return 0;
}
