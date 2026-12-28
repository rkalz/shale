#include "eval/eval_internal.h"

static int eval_gen_batch_run_file(const SilModel* m, const SilBpe* bpe, SilEngine* eng,
                                   const char* in_tsv_path, const char* out_tsv_path,
                                   int max_new, int n_samples, float temp, float top_p,
                                   float min_p, float rep_pen, uint32_t seed,
                                   int chat_fmt, const char* const* stops, int n_stops,
                                   int* out_n_prompts, unsigned long long* out_gen_toks) {
    FILE* fin = fopen(in_tsv_path, "rb");
    FILE* fout = fopen(out_tsv_path, "wb");
    if (!fin || !fout) {
        fprintf(stderr, "[GEN-BATCH] Cannot open input/output TSV: %s -> %s\n", in_tsv_path, out_tsv_path);
        if (fin) fclose(fin);
        if (fout) fclose(fout);
        return 1;
    }

    int32_t V = m->cfg.vocab_size;
    int32_t max_seq = m->cfg.max_seq_len;
    int32_t tok_cap = max_seq + 512;
    int32_t bos = eval_bos_id(bpe);
    int use_gpu_burst_sample = (sil_engine_can_burst_sample(eng) &&
                                fabsf(rep_pen - 1.0f) < 1e-6f &&
                                (temp <= 1e-5f || min_p > 0.0f || top_p >= 0.999f));
    int use_gpu_burst_batch = (use_gpu_burst_sample && sil_engine_can_burst_batch(eng));
    int need_logits = (!use_gpu_burst_sample && (temp > 1e-5f || rep_pen > 1.0001f));
    float* logits = need_logits ? (float*)malloc((size_t)V * sizeof(float)) : NULL;
    float* first_logits = (logits && n_samples > 1) ? (float*)malloc((size_t)V * sizeof(float)) : NULL;
    int32_t* ptoks = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    int32_t* history = (int32_t*)malloc((size_t)tok_cap * sizeof(int32_t));
    char* line = NULL;
    size_t line_cap = 0, line_len = 0;
    size_t txt_cap = 65536u;
    size_t out_cap = 32768u;
    char* prompt_buf = (char*)malloc(txt_cap);
    char* out_buf = (char*)malloc(out_cap);
    char* b_out_bufs[8] = {0};
    if (use_gpu_burst_batch && n_samples > 1) {
        int alloc_ok = 1;
        for (int s = 0; s < 8; s++) {
            b_out_bufs[s] = (char*)malloc(out_cap);
            if (!b_out_bufs[s]) alloc_ok = 0;
        }
        if (!alloc_ok) {
            for (int s = 0; s < 8; s++) { free(b_out_bufs[s]); b_out_bufs[s] = NULL; }
            use_gpu_burst_batch = 0;
        }
    }

    int n_prompts = 0;
    unsigned long long total_gen_toks = 0ULL;
    const char* chat_stops[4] = {
        (bpe->chat_style == BPE_CHAT_ZEPHYR) ? "\n<|user|>" : "\nUser:",
        "<|endoftext|>",
        "<|im_end|>",
        "\n<|im_start|>"
    };

    for (;;) {
        int rc = eval_read_line_dyn(fin, &line, &line_cap, &line_len);
        if (rc <= 0) break;
        if (line_len == 0) continue;
        char* tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = '\0';
        const char* item_id = line;
        const char* p_esc = tab + 1;
        size_t esc_len = strlen(p_esc);
        if (esc_len + 1u > txt_cap) {
            size_t new_cap = esc_len + 1024u;
            char* nb = (char*)realloc(prompt_buf, new_cap);
            if (!nb) {
                fprintf(stderr, "[GEN-BATCH] OOM growing prompt_buf to %zu\n", new_cap);
                break;
            }
            prompt_buf = nb;
            txt_cap = new_cap;
        }
        size_t plen_raw = eval_unescape_tsv(p_esc, esc_len, prompt_buf, txt_cap);

        char* fmt = chat_fmt ? eval_format_chat_prompt(bpe, prompt_buf) : NULL;
        const char* use_p = fmt ? fmt : prompt_buf;
        size_t use_len = fmt ? strlen(fmt) : plen_raw;

        int use_bos = (bpe->add_bos && bpe->bos_id >= 0);
        int32_t off = use_bos ? 1 : 0;
        if (use_bos) ptoks[0] = bos;
        int32_t n_enc = bpe_encode(bpe, use_p, use_len, ptoks + off, tok_cap - off);
        int32_t plen = off + n_enc;
        if (plen < 1) { ptoks[0] = bos; plen = 1; }
        if (plen >= max_seq - 16) {
            int32_t keep = (max_seq > 32) ? (max_seq - 16) : 16;
            if (keep > plen) keep = plen;
            memmove(ptoks, ptoks + (plen - keep), (size_t)keep * sizeof(int32_t));
            plen = keep;
        }
        if (fmt) free(fmt);

        /* Shared-prefix KV prefill + cached first-token logits (prefills prompt once for all n_samples!) */
        int32_t n_pre = plen - 1;
        sil_engine_reset_kv(eng);
        if (n_pre > 0) sil_engine_prefill(eng, ptoks, n_pre, 0);
        int use_first_cache = (first_logits != NULL && n_samples > 1);
        if (use_first_cache) {
            sil_engine_forward_token(eng, ptoks[n_pre], n_pre, first_logits);
        }

        int k_done = 0;
        if (n_samples > 1 && use_gpu_burst_batch) {
            for (int k0 = 0; k0 < n_samples; ) {
                int B = n_samples - k0;
                if (B > 8) B = 8;
                int32_t b_tok[8];
                size_t b_out_len[8];
                int b_gen[8];
                int b_stopped[8];
                for (int s = 0; s < B; s++) {
                    b_tok[s] = ptoks[n_pre];
                    b_out_len[s] = 0;
                    b_out_bufs[s][0] = '\0';
                    b_gen[s] = 0;
                    b_stopped[s] = 0;
                }
                uint32_t grp_rng = seed
                    ? (seed ^ ((uint32_t)(n_prompts * 2654435761u) + (uint32_t)(k0 * 40503u)))
                    : (1337u ^ ((uint32_t)(n_prompts * 2654435761u) + (uint32_t)(k0 * 40503u)));
                if (grp_rng == 0u) grp_rng = 1u;
                int32_t pos = n_pre;
                int batch_ok = 1;
                for (int step = 0; step < max_new && pos < max_seq - 1; ) {
                    int any_active = 0;
                    for (int s = 0; s < B; s++) if (!b_stopped[s]) { any_active = 1; break; }
                    if (!any_active) break;
                    int chunk = max_new - step;
                    if (chunk > 32) chunk = 32;
                    if (pos + chunk > max_seq - 1) chunk = max_seq - 1 - pos;
                    if (chunk <= 0) break;
                    grp_rng ^= grp_rng << 13; grp_rng ^= grp_rng >> 17; grp_rng ^= grp_rng << 5;
                    int32_t btoks[32 * 8];
                    int brc = sil_engine_forward_burst_batch(eng, b_tok, pos, B, chunk,
                                                             (step == 0) ? 1 : 0,
                                                             temp, min_p, grp_rng, btoks);
                    if (brc != 0) {
                        use_gpu_burst_batch = 0;
                        batch_ok = 0;
                        break;
                    }
                    for (int bi = 0; bi < chunk; bi++) {
                        for (int s = 0; s < B; s++) {
                            if (b_stopped[s]) continue;
                            int32_t next = btoks[bi * B + s];
                            b_gen[s]++;
                            if (bpe_is_stop(bpe, next)) { b_stopped[s] = 1; continue; }
                            int32_t piece_len = 0;
                            const char* piece = bpe_decode_token(bpe, next, &piece_len);
                            if (piece && piece_len > 0) {
                                size_t avail = out_cap - 1u - b_out_len[s];
                                size_t cp = ((size_t)piece_len < avail) ? (size_t)piece_len : avail;
                                if (cp > 0) {
                                    memcpy(b_out_bufs[s] + b_out_len[s], piece, cp);
                                    b_out_len[s] += cp;
                                    b_out_bufs[s][b_out_len[s]] = '\0';
                                }
                                const char* hit = NULL;
                                if (chat_fmt) {
                                    for (int st = 0; st < 4; st++) {
                                        const char* h = strstr(b_out_bufs[s], chat_stops[st]);
                                        if (h && (!hit || h < hit)) hit = h;
                                    }
                                }
                                if (stops && n_stops > 0) {
                                    for (int st = 0; st < n_stops; st++) {
                                        if (!stops[st] || !stops[st][0]) continue;
                                        const char* h = strstr(b_out_bufs[s], stops[st]);
                                        if (h && (!hit || h < hit)) hit = h;
                                    }
                                }
                                if (hit) {
                                    b_out_len[s] = (size_t)(hit - b_out_bufs[s]);
                                    b_out_bufs[s][b_out_len[s]] = '\0';
                                    b_stopped[s] = 1;
                                    continue;
                                }
                            }
                            b_tok[s] = next;
                        }
                    }
                    pos += chunk;
                    step += chunk;
                }
                if (!batch_ok) break;
                for (int s = 0; s < B; s++) {
                    total_gen_toks += (unsigned long long)b_gen[s];
                    fprintf(fout, "%s\t%d\t%d\t", item_id, k0 + s, b_gen[s]);
                    eval_write_escaped_tsv(fout, b_out_bufs[s], b_out_len[s]);
                    fputc('\n', fout);
                }
                fflush(fout);
                k0 += B;
                k_done = k0;
            }
        }

        for (int k = k_done; k < n_samples; k++) {
            uint32_t rng = seed ? (seed ^ ((uint32_t)(n_prompts * 2654435761u) + (uint32_t)(k * 40503u)))
                                : (1337u ^ ((uint32_t)(n_prompts * 2654435761u) + (uint32_t)(k * 40503u)));
            if (rng == 0u) rng = 1u;

            if (n_samples > 1 && !use_first_cache && !use_gpu_burst_sample) {
                /* Greedy multi-sample fallback (uncommon): keep KV consistent */
                sil_engine_reset_kv(eng);
                if (n_pre > 0) sil_engine_prefill(eng, ptoks, n_pre, 0);
            }
            int hist_len = 0;
            for (int32_t i = 0; i < plen && hist_len < tok_cap; i++) history[hist_len++] = ptoks[i];
            int32_t pos = n_pre;
            int32_t tok = ptoks[n_pre];

            size_t out_len = 0;
            out_buf[0] = '\0';
            int gen = 0;
            int can_burst = (!logits && (use_gpu_burst_sample || sil_engine_can_burst(eng)));
            for (int step = 0; step < max_new && pos < max_seq - 1; ) {
                int stopped = 0;
                if (can_burst) {
                    int chunk = max_new - step;
                    if (chunk > 32) chunk = 32;
                    if (pos + chunk > max_seq - 1) chunk = max_seq - 1 - pos;
                    int32_t btoks[32];
                    int brc = -1;
                    if (chunk > 0) {
                        if (use_gpu_burst_sample) {
                            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                            brc = sil_engine_forward_burst_sample(eng, tok, pos, chunk, temp, min_p, rng, btoks);
                        } else {
                            brc = sil_engine_forward_burst(eng, tok, pos, chunk, btoks);
                        }
                    }
                    if (brc == 0) {
                        for (int bi = 0; bi < chunk; bi++) {
                            int32_t next = btoks[bi];
                            if (hist_len < tok_cap) history[hist_len++] = next;
                            pos++; step++; gen++;
                            if (bpe_is_stop(bpe, next)) { stopped = 1; break; }
                            int32_t piece_len = 0;
                            const char* piece = bpe_decode_token(bpe, next, &piece_len);
                            if (piece && piece_len > 0) {
                                size_t avail = out_cap - 1u - out_len;
                                size_t cp = ((size_t)piece_len < avail) ? (size_t)piece_len : avail;
                                if (cp > 0) {
                                    memcpy(out_buf + out_len, piece, cp);
                                    out_len += cp;
                                    out_buf[out_len] = '\0';
                                }
                                const char* hit = NULL;
                                if (chat_fmt) {
                                    for (int s = 0; s < 4; s++) {
                                        const char* h = strstr(out_buf, chat_stops[s]);
                                        if (h && (!hit || h < hit)) hit = h;
                                    }
                                }
                                if (stops && n_stops > 0) {
                                    for (int s = 0; s < n_stops; s++) {
                                        if (!stops[s] || !stops[s][0]) continue;
                                        const char* h = strstr(out_buf, stops[s]);
                                        if (h && (!hit || h < hit)) hit = h;
                                    }
                                }
                                if (hit) {
                                    out_len = (size_t)(hit - out_buf);
                                    out_buf[out_len] = '\0';
                                    stopped = 1;
                                    break;
                                }
                            }
                            tok = next;
                        }
                        if (stopped) break;
                        continue;
                    }
                    can_burst = 0;
                }
                int32_t next;
                if (step == 0 && use_first_cache) {
                    memcpy(logits, first_logits, (size_t)V * sizeof(float));
                    next = eval_sample_logits(logits, V, temp, top_p, min_p, rep_pen, history, hist_len, &rng);
                } else {
                    next = sil_engine_forward_token(eng, tok, pos, logits);
                    if (logits) {
                        next = eval_sample_logits(logits, V, temp, top_p, min_p, rep_pen, history, hist_len, &rng);
                    }
                }
                if (hist_len < tok_cap) history[hist_len++] = next;
                pos++; step++; gen++;
                if (bpe_is_stop(bpe, next)) break;
                int32_t piece_len = 0;
                const char* piece = bpe_decode_token(bpe, next, &piece_len);
                if (piece && piece_len > 0) {
                    size_t avail = out_cap - 1u - out_len;
                    size_t cp = ((size_t)piece_len < avail) ? (size_t)piece_len : avail;
                    if (cp > 0) {
                        memcpy(out_buf + out_len, piece, cp);
                        out_len += cp;
                        out_buf[out_len] = '\0';
                    }
                    const char* hit = NULL;
                    if (chat_fmt) {
                        for (int s = 0; s < 4; s++) {
                            const char* h = strstr(out_buf, chat_stops[s]);
                            if (h && (!hit || h < hit)) hit = h;
                        }
                    }
                    if (stops && n_stops > 0) {
                        for (int s = 0; s < n_stops; s++) {
                            if (!stops[s] || !stops[s][0]) continue;
                            const char* h = strstr(out_buf, stops[s]);
                            if (h && (!hit || h < hit)) hit = h;
                        }
                    }
                    if (hit) {
                        out_len = (size_t)(hit - out_buf);
                        out_buf[out_len] = '\0';
                        break;
                    }
                }
                tok = next;
            }
            total_gen_toks += (unsigned long long)gen;
            fprintf(fout, "%s\t%d\t%d\t", item_id, k, gen);
            eval_write_escaped_tsv(fout, out_buf, out_len);
            fputc('\n', fout);
            fflush(fout);
        }
        n_prompts++;
    }

    for (int s = 0; s < 8; s++) free(b_out_bufs[s]);
    free(out_buf); free(prompt_buf); free(line);
    free(history); free(ptoks); free(first_logits); free(logits);
    fclose(fout); fclose(fin);
    if (out_n_prompts) *out_n_prompts = n_prompts;
    if (out_gen_toks) *out_gen_toks = total_gen_toks;
    return 0;
}

int eval_gen_batch_tsv(const char* model_path, const char* bpe_path,
                       const char* in_tsv_path, const char* out_tsv_path,
                       const char* backend_name, int num_threads,
                       int max_new, int n_samples, float temp, float top_p,
                       float min_p, float rep_pen, uint32_t seed,
                       int chat_fmt, int ctx_override,
                       const char* const* stops, int n_stops) {
    double t0 = sil_now_sec();
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[GEN-BATCH] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (ctx_override >= 64 && ctx_override <= 8192) {
        m->cfg.max_seq_len = ctx_override;
    }
    if (max_new < 1) max_new = 128;
    if (n_samples < 1) n_samples = 1;
    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
    int nt = (num_threads > 0) ? num_threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, 0, SIL_KV_FP32, "kernels");
    if (!eng) {
        fprintf(stderr, "[GEN-BATCH] Failed to create backend '%s'\n", be);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    int n_prompts = 0;
    unsigned long long total_gen_toks = 0ULL;
    int rc = eval_gen_batch_run_file(m, bpe, eng, in_tsv_path, out_tsv_path,
                                     max_new, n_samples, temp, top_p, min_p, rep_pen,
                                     seed, chat_fmt, stops, n_stops,
                                     &n_prompts, &total_gen_toks);
    double dt = sil_now_sec() - t0;
    if (rc == 0) {
        printf("[GEN-BATCH] prompts=%d | samples=%d | gen_toks=%llu | %.2f tok/s | backend=%s | threads=%d | elapsed=%.2fs\n",
               n_prompts, n_samples, total_gen_toks,
               (double)total_gen_toks / (dt > 1e-6 ? dt : 1e-6),
               sil_engine_name(eng), nt, dt);
        fflush(stdout);
    }

    sil_engine_free(eng);
    bpe_free(bpe);
    sil_model_free(m);
    return rc;
}

int eval_gen_batch_server(const char* model_path, const char* bpe_path,
                          const char* backend_name, int num_threads,
                          int max_new, int n_samples, float temp, float top_p,
                          float min_p, float rep_pen, uint32_t seed,
                          int chat_fmt, int ctx_override,
                          const char* const* stops, int n_stops) {
    SilModel* m = sil_model_load(model_path);
    SilBpe* bpe = bpe_load(bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[GEN-SERVER] Failed to load model or BPE!\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (ctx_override >= 64 && ctx_override <= 8192) {
        m->cfg.max_seq_len = ctx_override;
    }
    if (max_new < 1) max_new = 128;
    if (n_samples < 1) n_samples = 1;
    const char* be = (backend_name && backend_name[0]) ? backend_name : "avx2_vnni";
    int nt = (num_threads > 0) ? num_threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, 0, SIL_KV_FP32, "kernels");
    if (!eng) {
        fprintf(stderr, "[GEN-SERVER] Failed to create backend '%s'\n", be);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    printf("READY\n");
    fflush(stdout);

    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strcmp(line, "QUIT") == 0) break;

        char* tab1 = strchr(line, '\t');
        if (!tab1) {
            printf("ERR\n");
            fflush(stdout);
            continue;
        }
        *tab1 = '\0';
        const char* in_tsv = line;
        char* out_tsv = tab1 + 1;
        uint32_t req_seed = seed;
        char* tab2 = strchr(out_tsv, '\t');
        if (tab2) {
            *tab2 = '\0';
            req_seed = (uint32_t)strtoul(tab2 + 1, NULL, 10);
        }

        int n_prompts = 0;
        unsigned long long total_gen_toks = 0ULL;
        int rc = eval_gen_batch_run_file(m, bpe, eng, in_tsv, out_tsv,
                                         max_new, n_samples, temp, top_p, min_p, rep_pen,
                                         req_seed, chat_fmt, stops, n_stops,
                                         &n_prompts, &total_gen_toks);
        if (rc == 0) {
            printf("OK %d %llu\n", n_prompts, total_gen_toks);
        } else {
            printf("ERR\n");
        }
        fflush(stdout);
    }

    sil_engine_free(eng);
    bpe_free(bpe);
    sil_model_free(m);
    return 0;
}

