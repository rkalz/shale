#include "cli/cli_internal.h"

static char* format_chat_prompt_alloc(const SilBpe* bpe, const char* prompt, int is_first) {
    size_t fl = strlen(prompt) + 160u;
    char* buf = (char*)malloc(fl);
    int32_t cs = bpe ? bpe->chat_style : BPE_CHAT_SHALE;
    if (cs == BPE_CHAT_CHATML) {
        if (is_first) {
            snprintf(buf, fl,
                     "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n"
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
        } else {
            snprintf(buf, fl, "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
        }
    } else if (cs == BPE_CHAT_ZEPHYR) {
        if (is_first) {
            snprintf(buf, fl,
                     "<|system|>\nYou are a helpful assistant.</s>\n"
                     "<|user|>\n%s</s>\n<|assistant|>\n", prompt);
        } else {
            snprintf(buf, fl, "\n<|user|>\n%s</s>\n<|assistant|>\n", prompt);
        }
    } else {
        snprintf(buf, fl, is_first ? "User: %s\nAssistant: " : "\nUser: %s\nAssistant: ", prompt);
    }
    return buf;
}

static int32_t encode_turn_prompt(const SilBpe* bpe, const char* text, int prepend_bos, int32_t* out_ids, int32_t cap) {
    int use_bos = (prepend_bos && bpe && bpe->add_bos && bpe->bos_id >= 0 && cap > 1);
    int32_t off = use_bos ? 1 : 0;
    int32_t n = bpe_encode(bpe, text, strlen(text), out_ids + off, cap - off);
    if (n <= 0) {
        if (use_bos) { out_ids[0] = bpe->bos_id; return 1; }
        out_ids[0] = (bpe && bpe->eos_id >= 0) ? bpe->eos_id : 0;
        return 1;
    }
    if (use_bos) {
        if (out_ids[1] == bpe->bos_id) {
            memmove(out_ids, out_ids + 1, (size_t)n * sizeof(int32_t));
            return n;
        }
        out_ids[0] = bpe->bos_id;
        return n + 1;
    }
    return n;
}

static int stream_chat_chunk(const SilBpe* bpe, char* hold, int* hold_len, int hold_cap,
                             const char* piece, int32_t plen, int chat_fmt) {
    if (!piece || plen <= 0) return 0;
    if (!chat_fmt) {
        fwrite(piece, 1, (size_t)plen, stdout);
        fflush(stdout);
        return 0;
    }
    int avail = hold_cap - 1 - *hold_len;
    if (plen > avail) {
        int drop = (*hold_len > 16) ? (*hold_len - 16) : *hold_len;
        if (drop > 0) {
            fwrite(hold, 1, (size_t)drop, stdout);
            memmove(hold, hold + drop, (size_t)(*hold_len - drop));
            *hold_len -= drop;
        }
        avail = hold_cap - 1 - *hold_len;
        if (plen > avail) {
            if (*hold_len > 0) {
                fwrite(hold, 1, (size_t)(*hold_len), stdout);
                *hold_len = 0;
            }
            fwrite(piece, 1, (size_t)plen, stdout);
            fflush(stdout);
            return 0;
        }
    }
    memcpy(hold + *hold_len, piece, (size_t)plen);
    *hold_len += plen;
    hold[*hold_len] = '\0';

    const char* stops[4] = {
        (bpe->chat_style == BPE_CHAT_ZEPHYR) ? "\n<|user|>" : "\nUser:",
        "<|endoftext|>",
        "\n<|im_start|>",
        "\n<|user|>"
    };
    const char* hit = NULL;
    for (int s = 0; s < 4; s++) {
        const char* p = strstr(hold, stops[s]);
        if (p && (!hit || p < hit)) hit = p;
    }
    if (hit) {
        size_t safe = (size_t)(hit - hold);
        if (safe > 0) fwrite(hold, 1, safe, stdout);
        fflush(stdout);
        *hold_len = 0;
        return 1;
    }
    if (*hold_len > 15) {
        int safe = *hold_len - 15;
        fwrite(hold, 1, (size_t)safe, stdout);
        fflush(stdout);
        memmove(hold, hold + safe, 15u);
        *hold_len = 15;
        hold[15] = '\0';
    }
    return 0;
}

static int rag_has_noninitial_cap(const char* q) {
    int word_idx = 0;
    int in_word = 0;
    for (size_t i = 0u; q[i]; i++) {
        unsigned char c = (unsigned char)q[i];
        int is_alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (is_alnum) {
            if (!in_word) {
                if (word_idx > 0 && c >= 'A' && c <= 'Z') return 1;
                in_word = 1;
            }
        } else {
            if (in_word) { word_idx++; in_word = 0; }
            if (c == '.' || c == '?' || c == '!' || c == '\n') word_idx = 0;
        }
    }
    return 0;
}

static int rag_should_skip_query(const char* q) {
    if (!q) return 1;
    while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
    if (!*q) return 1;
    char low[256];
    size_t len = 0u;
    while (q[len] && len + 1u < sizeof(low)) {
        unsigned char c = (unsigned char)q[len];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
        low[len++] = (char)c;
    }
    while (len > 0u && (low[len - 1u] == ' ' || low[len - 1u] == '\t' ||
                        low[len - 1u] == '\r' || low[len - 1u] == '\n' ||
                        low[len - 1u] == '?' || low[len - 1u] == '!' || low[len - 1u] == '.')) {
        len--;
    }
    low[len] = '\0';

    /* 1. Short greetings / acknowledgements */
    static const char* const GREETINGS[] = {
        "hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "bye",
        "good morning", "good night"
    };
    for (size_t i = 0u; i < sizeof(GREETINGS) / sizeof(GREETINGS[0]); i++) {
        if (strcmp(low, GREETINGS[i]) == 0) return 1;
    }

    /* 2. Assistant / conversation self-reference */
    if (strcmp(low, "who are you") == 0 || strcmp(low, "what are you") == 0 ||
        strstr(low, "our chat") || strstr(low, "this chat") ||
        strstr(low, "our conversation") || strstr(low, "this conversation")) {
        return 1;
    }

    /* 3. Pure creative-generation imperative without a named topic entity */
    static const char* const CREATIVE_VERBS[] = {
        "write ", "compose ", "draft ", "make up ", "tell me a "
    };
    static const char* const CREATIVE_FORMS[] = {
        "poem", "haiku", "sonnet", "limerick", "story", "song", "lyrics", "joke", "riddle"
    };
    int has_verb = 0;
    for (size_t i = 0u; i < sizeof(CREATIVE_VERBS) / sizeof(CREATIVE_VERBS[0]); i++) {
        if (strncmp(low, CREATIVE_VERBS[i], strlen(CREATIVE_VERBS[i])) == 0) { has_verb = 1; break; }
    }
    if (has_verb && !rag_has_noninitial_cap(q)) {
        for (size_t i = 0u; i < sizeof(CREATIVE_FORMS) / sizeof(CREATIVE_FORMS[0]); i++) {
            if (strstr(low, CREATIVE_FORMS[i]) != NULL) return 1;
        }
    }
    return 0;
}

void run_generate(const SilModel* m, const SilBpe* bpe, const char* backend_str,
                         const char* draft_path, const SilRagIndex* rag, int rag_k,
                         const char* rag_query, const char* prompt, int max_new,
                         float temp, float top_p, float min_p, float rep_pen, int no_rep_n, int fast_int8,
                         SilKvType kv_type, uint32_t seed, int chat_fmt) {
    int32_t cap = m->cfg.max_seq_len > 512 ? m->cfg.max_seq_len : 512;
    int32_t* ptoks = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    char* rag_comb = NULL;
    const char* eff_prompt = prompt;
    if (rag) {
        size_t rcap = (rag_k <= 1) ? 800u : ((size_t)rag_k * 768u);
        size_t rmax = (size_t)cap * 2u;
        if (rmax > 3200u) rmax = 3200u;
        if (rcap > rmax) rcap = rmax;
        if (rcap < 440u) rcap = 440u;
        char* rdoc = (char*)malloc(rcap);
        if (rdoc) {
            const char* last_u = NULL;
            if (chat_fmt) {
                const char* scan = prompt;
                while ((scan = strstr(scan, "\nUser: ")) != NULL) {
                    last_u = scan;
                    scan += 7;
                }
            }
            const char* rq = (rag_query && rag_query[0]) ? rag_query : (last_u ? (last_u + 7) : prompt);
            if (!rag_should_skip_query(rq) && sil_rag_query(rag, rq, rag_k, rdoc, rcap) > 0) {
                size_t rl = strlen(rdoc) + strlen(prompt) + 32u;
                rag_comb = (char*)malloc(rl);
                if (rag_comb) {
                    if (chat_fmt && last_u != NULL) {
                        size_t pre_len = (size_t)((last_u + 7) - prompt);
                        snprintf(rag_comb, rl, "%.*sContext: %s\nQuestion: %s",
                                 (int)pre_len, prompt, rdoc, last_u + 7);
                    } else {
                        snprintf(rag_comb, rl, "Context: %s\nQuestion: %s", rdoc, prompt);
                    }
                    eff_prompt = rag_comb;
                }
            }
            free(rdoc);
        }
    }
    char* fmt_buf = NULL;
    const char* use_prompt = eff_prompt;
    if (chat_fmt) {
        fmt_buf = format_chat_prompt_alloc(bpe, eff_prompt, 1);
        use_prompt = fmt_buf;
    }
    int32_t plen = encode_turn_prompt(bpe, use_prompt, 1, ptoks, cap);

    printf("%s", chat_fmt ? use_prompt : eff_prompt);
    fflush(stdout);
    free(fmt_buf);
    free(rag_comb);

    if (strcmp(backend_str, "spec_cpu") == 0 || strcmp(backend_str, "spec_hd4000") == 0 || strcmp(backend_str, "spec_3way") == 0) {
        if (!draft_path) { fprintf(stderr, "\n[GEN] --draft required for speculative backend!\n"); free(ptoks); return; }
        SilModel* dm = sil_model_load(draft_path);
        if (dm && m->cfg.max_seq_len > dm->cfg.max_seq_len) dm->cfg.max_seq_len = m->cfg.max_seq_len;
        SpecDraftDevice sdev = SPEC_DRAFT_CPU_AVX1;
        if (strcmp(backend_str, "spec_hd4000") == 0) sdev = SPEC_DRAFT_HD4000;
        else if (strcmp(backend_str, "spec_3way") == 0) sdev = SPEC_DRAFT_3WAY;
        SpecEngine* se = spec_engine_create(m, dm, sdev, 4, "kernels");
        if (!se) { fprintf(stderr, "\n[GEN] Speculative backend requires OpenCL.\n"); if (dm) sil_model_free(dm); free(ptoks); return; }
        int32_t* out = (int32_t*)malloc((size_t)max_new * sizeof(int32_t));
        int gen = spec_generate(se, ptoks, plen, max_new, out);
        for (int i = 0; i < gen; i++) {
            if (bpe_is_stop(bpe, out[i])) break;
            int32_t len = 0;
            const char* s = bpe_decode_token(bpe, out[i], &len);
            fwrite(s, 1, (size_t)len, stdout);
        }
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s, draft accept %.1f%% | ctx=%d)\n",
               gen, se->elapsed_sec, gen / se->elapsed_sec,
               se->total_drafted > 0 ? 100.0 * se->total_accepted / se->total_drafted : 0.0,
               m->cfg.max_seq_len);
        free(out);
        spec_engine_free(se);
        sil_model_free(dm);
        free(ptoks);
        return;
    }

    SilEngine* eng = sil_engine_create_ex(m, backend_str, 4, fast_int8, kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "\n[GEN] Failed to initialize backend '%s'.\n", backend_str);
        free(ptoks);
        return;
    }

    int need_logits = (temp > 1e-5f || rep_pen > 1.0001f || no_rep_n >= 2);
    float* logits = need_logits ? (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float)) : NULL;
    int32_t* history = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int hist_len = 0;
    uint32_t rng = seed ? seed : sil_seed_from_clock();
    int32_t pos = 0, tok = ptoks[0];
    int n_pre = plen - 1;
    if (n_pre > m->cfg.max_seq_len - 1) n_pre = m->cfg.max_seq_len - 1;
    if (n_pre < 0) n_pre = 0;
    double dt_pre = 0.0;
    if (n_pre > 0) {
        double tp0 = wall_sec();
        sil_engine_prefill(eng, ptoks, n_pre, 0);
        dt_pre = wall_sec() - tp0;
        pos = n_pre;
    }
    tok = ptoks[n_pre];
    double t0 = wall_sec();
    int gen = 0;
    char hold[48] = {0};
    int hold_len = 0;
    for (int i = 0; i < max_new && pos < m->cfg.max_seq_len - 1; i++) {
        int32_t next = sil_engine_forward_token(eng, tok, pos, logits);
        if (logits) next = sample_logits(logits, m->cfg.vocab_size, temp, top_p, min_p, rep_pen, history, hist_len, no_rep_n, &rng);
        if (hist_len < cap) history[hist_len++] = next;
        pos++;
        gen++;
        if (bpe_is_stop(bpe, next)) break;
        int32_t len = 0;
        const char* s = bpe_decode_token(bpe, next, &len);
        if (stream_chat_chunk(bpe, hold, &hold_len, (int)sizeof(hold), s, len, chat_fmt)) break;
        tok = next;
    }
    if (hold_len > 0) { fwrite(hold, 1, (size_t)hold_len, stdout); fflush(stdout); }
    double dt = wall_sec() - t0;
    if (n_pre > 0 && dt_pre > 1e-9) {
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s | prefill=%d tok %.2f tok/s | backend=%s | kv=%s | ctx=%d)\n",
               gen, dt, gen / (dt > 1e-6 ? dt : 1e-6), n_pre, (double)n_pre / dt_pre,
               sil_engine_name(eng), sil_kv_name(kv_type), m->cfg.max_seq_len);
    } else {
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s | backend=%s | kv=%s | ctx=%d)\n",
               gen, dt, gen / (dt > 1e-6 ? dt : 1e-6), sil_engine_name(eng), sil_kv_name(kv_type), m->cfg.max_seq_len);
    }
    free(history);
    free(ptoks);
    free(logits);
    sil_engine_free(eng);
}

void run_chat_session(const SilModel* m, const SilBpe* bpe, const char* backend_str,
                             const char* draft_path, const SilRagIndex* rag, int rag_k, int max_new,
                             float temp, float top_p, float min_p, float rep_pen, int no_rep_n,
                             int fast_int8, SilKvType kv_type, uint32_t seed, int chat_fmt) {
    char line[512];
    if (strcmp(backend_str, "spec_cpu") == 0 || strcmp(backend_str, "spec_hd4000") == 0 || strcmp(backend_str, "spec_3way") == 0) {
        printf("[CHAT] Note: speculative backend resets KV per turn (temp=%.2f, ctx=%d | /quit or empty line to quit):\n",
               temp, m->cfg.max_seq_len);
        for (;;) {
            printf("\nPrompt> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            size_t l = strlen(line);
            while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
            if (l == 0 || strcmp(line, "/quit") == 0) break;
            run_generate(m, bpe, backend_str, draft_path, rag, rag_k, NULL, line, max_new, temp, top_p, min_p, rep_pen, no_rep_n, fast_int8, kv_type, seed, chat_fmt);
        }
        return;
    }

    SilEngine* eng = sil_engine_create_ex(m, backend_str, 4, fast_int8, kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "[CHAT] Failed to initialize backend '%s'.\n", backend_str);
        return;
    }

    int32_t cap = m->cfg.max_seq_len > 512 ? m->cfg.max_seq_len : 512;
    int32_t* ptoks = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int32_t* history = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int need_logits = (temp > 1e-5f || rep_pen > 1.0001f || no_rep_n >= 2);
    float* logits = need_logits ? (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float)) : NULL;
    uint32_t rng = seed ? seed : sil_seed_from_clock();
    int32_t pos = 0;
    int hist_len = 0;
    int turn = 0;
    double kv_mb = (double)sil_kv_cache_bytes(&m->cfg, kv_type) / (1024.0 * 1024.0);

    printf("Shale Persistent Multi-Turn Chat (backend=%s, kv=%s %.2f MB, ctx=%d, temp=%.2f, top-p=%.2f, min-p=%.2f, rep-pen=%.2f | /reset /stats /quit):\n",
           sil_engine_name(eng), sil_kv_name(kv_type), kv_mb, m->cfg.max_seq_len, temp, top_p, min_p, rep_pen);

    for (;;) {
        printf("\nPrompt> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (l == 0 || strcmp(line, "/quit") == 0) break;

        if (strcmp(line, "/reset") == 0) {
            sil_engine_reset_kv(eng);
            pos = 0;
            hist_len = 0;
            turn = 0;
            printf("[CHAT] KV cache reset (pos=0/%d).\n", m->cfg.max_seq_len);
            continue;
        }
        if (strcmp(line, "/stats") == 0) {
            printf("[CHAT] turns=%d | pos=%d/%d | backend=%s | kv=%s (%.2f MB)\n",
                   turn, pos, m->cfg.max_seq_len, sil_engine_name(eng), sil_kv_name(kv_type), kv_mb);
            continue;
        }

        char* rag_comb = NULL;
        const char* eff_line = line;
        if (rag) {
            size_t rcap = (rag_k <= 1) ? 800u : ((size_t)rag_k * 768u);
            size_t rmax = (size_t)cap * 2u;
            if (rmax > 3200u) rmax = 3200u;
            if (rcap > rmax) rcap = rmax;
            if (rcap < 440u) rcap = 440u;
            char* rdoc = (char*)malloc(rcap);
            if (rdoc) {
                if (!rag_should_skip_query(line) && sil_rag_query(rag, line, rag_k, rdoc, rcap) > 0) {
                    size_t rl = strlen(rdoc) + l + 32u;
                    rag_comb = (char*)malloc(rl);
                    if (rag_comb) {
                        snprintf(rag_comb, rl, "Context: %s\nQuestion: %s", rdoc, line);
                        eff_line = rag_comb;
                    }
                }
                free(rdoc);
            }
        }
        char* fmt_buf = NULL;
        if (chat_fmt) {
            fmt_buf = format_chat_prompt_alloc(bpe, eff_line, (pos == 0));
        } else {
            size_t fl = strlen(eff_line) + 8u;
            fmt_buf = (char*)malloc(fl);
            snprintf(fmt_buf, fl, (pos == 0) ? "%s" : "\n%s", eff_line);
        }
        int32_t plen = encode_turn_prompt(bpe, fmt_buf, (pos == 0), ptoks, cap);

        if (pos + plen + 16 >= m->cfg.max_seq_len) {
            printf("[CHAT] Context window nearly full (%d/%d) -- auto-resetting KV cache.\n", pos, m->cfg.max_seq_len);
            sil_engine_reset_kv(eng);
            pos = 0;
            hist_len = 0;
            turn = 0;
            free(fmt_buf);
            if (chat_fmt) {
                fmt_buf = format_chat_prompt_alloc(bpe, eff_line, 1);
            } else {
                size_t fl = strlen(eff_line) + 8u;
                fmt_buf = (char*)malloc(fl);
                snprintf(fmt_buf, fl, "%s", eff_line);
            }
            plen = encode_turn_prompt(bpe, fmt_buf, 1, ptoks, cap);
        }
        free(fmt_buf);
        free(rag_comb);

        hist_len = 0;
        int n_pre = plen - 1;
        if (n_pre > m->cfg.max_seq_len - 1 - pos) n_pre = m->cfg.max_seq_len - 1 - pos;
        if (n_pre < 0) n_pre = 0;
        double tp0 = wall_sec();
        if (n_pre > 0) {
            sil_engine_prefill(eng, ptoks, n_pre, pos);
            pos += n_pre;
        }
        double dt_pre = wall_sec() - tp0;

        int32_t tok = ptoks[n_pre];
        double t0 = wall_sec();
        int gen = 0;
        char hold[48] = {0};
        int hold_len = 0;
        for (int i = 0; i < max_new && pos < m->cfg.max_seq_len - 1; i++) {
            int32_t next = sil_engine_forward_token(eng, tok, pos, logits);
            if (logits) next = sample_logits(logits, m->cfg.vocab_size, temp, top_p, min_p, rep_pen, history, hist_len, no_rep_n, &rng);
            if (hist_len < cap) history[hist_len++] = next;
            pos++;
            gen++;
            if (bpe_is_stop(bpe, next)) break;
            int32_t len = 0;
            const char* s = bpe_decode_token(bpe, next, &len);
            if (stream_chat_chunk(bpe, hold, &hold_len, (int)sizeof(hold), s, len, chat_fmt)) break;
            tok = next;
        }
        if (hold_len > 0) { fwrite(hold, 1, (size_t)hold_len, stdout); fflush(stdout); }
        double dt = wall_sec() - t0;
        turn++;
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s | prefill=%d tok %.2f tok/s | pos=%d/%d | backend=%s | kv=%s)\n",
               gen, dt, gen / (dt > 1e-6 ? dt : 1e-6), n_pre, n_pre / (dt_pre > 1e-6 ? dt_pre : 1e-6),
               pos, m->cfg.max_seq_len, sil_engine_name(eng), sil_kv_name(kv_type));
    }

    free(logits);
    free(history);
    free(ptoks);
    sil_engine_free(eng);
}

