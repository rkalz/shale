#include "runtime/server_internal.h"

#ifdef SIL_HAVE_SERVER

static int srv_ci_has(const char* low, const char* needle) {
    return strstr(low, needle) != NULL;
}

static int srv_count_words_and_cap(const char* s, int* out_has_cap_ent) {
    int words = 0, in_w = 0, has_cap = 0;
    for (size_t i = 0; s[i]; i++) {
        unsigned char c = (unsigned char)s[i];
        int sp = (c == ' ' || c == '\t' || c == '\r' || c == '\n');
        if (!sp && !in_w) {
            if (words > 0 && c >= 'A' && c <= 'Z') has_cap = 1;
            words++;
            in_w = 1;
        } else if (sp) {
            in_w = 0;
        }
    }
    if (out_has_cap_ent) *out_has_cap_ent = has_cap;
    return words;
}

static void srv_to_lower_trim(const char* src, char* dst, size_t cap) {
    size_t len = 0;
    while (*src == ' ' || *src == '\t' || *src == '\r' || *src == '\n') src++;
    while (src[len] && len + 1u < cap) {
        unsigned char c = (unsigned char)src[len];
        dst[len++] = (char)((c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c);
    }
    while (len > 0u && (dst[len - 1u] == ' ' || dst[len - 1u] == '\t' ||
                        dst[len - 1u] == '\r' || dst[len - 1u] == '\n' ||
                        dst[len - 1u] == '?' || dst[len - 1u] == '!' ||
                        dst[len - 1u] == '.' || dst[len - 1u] == ',')) {
        len--;
    }
    dst[len] = '\0';
}

static int srv_is_short_banter(const char* s) {
    if (!s) return 1;
    char low[256];
    srv_to_lower_trim(s, low, sizeof(low));
    if (!low[0]) return 1;
    static const char* const BANTER[] = {
        "i just lost it", "what do you mean", "u sure", "are you sure",
        "know what", "cmon guess", "thats wild", "that's wild", "why tho",
        "really", "seriously", "wait what", "just kidding", "never mind",
        "nevermind", "lol", "haha", "hahaha", "hmm", "wait", "nah",
        "no way", "for real", "oh really", "fair enough", "good point",
        "makes sense", "got it", "i see", "nice one", "sounds good",
        "nothing much", "not much", "same here", "me too", "why not"
    };
    for (size_t i = 0; i < sizeof(BANTER) / sizeof(BANTER[0]); i++) {
        if (strcmp(low, BANTER[i]) == 0) return 1;
    }
    int has_cap = 0;
    int words = srv_count_words_and_cap(s, &has_cap);
    if (words <= 2 && !has_cap) {
        for (size_t i = 0; s[i]; i++) {
            if (s[i] >= '0' && s[i] <= '9') return 0;
        }
        return 1;
    }
    return 0;
}

static int srv_needs_context_expand(const char* s) {
    char low[512];
    srv_to_lower_trim(s, low, sizeof(low));
    if (!low[0]) return 0;
    static const char* const ANAPHORA[] = {
        "that year", "that game", "that console", "that movie", "that book",
        "that one", "that mission", "the series", "the franchise", "the sequel",
        "who made it", "who created it", "what else came out", "when was it",
        "tell me about it", "tell me more", "what about it", "how about it"
    };
    for (size_t i = 0; i < sizeof(ANAPHORA) / sizeof(ANAPHORA[0]); i++) {
        if (srv_ci_has(low, ANAPHORA[i])) return 1;
    }
    if (srv_ci_has(low, " it ") || srv_ci_has(low, " they ") || srv_ci_has(low, " them ") ||
        srv_ci_has(low, " that ") || srv_ci_has(low, " its ") || srv_ci_has(low, " their ") ||
        (strlen(low) >= 3u && strcmp(low + strlen(low) - 3u, " it") == 0) ||
        (strlen(low) >= 5u && strcmp(low + strlen(low) - 5u, " that") == 0)) {
        return 1;
    }
    int has_cap = 0;
    int words = srv_count_words_and_cap(s, &has_cap);
    return (words < 4 && !has_cap) ? 1 : 0;
}

static void srv_build_contextual_rag_query(const SrvReq* req, int last_user, char* out, size_t cap) {
    const char* cur = req->msgs[last_user].content;
    if (last_user > 0 && srv_needs_context_expand(cur)) {
        for (int i = last_user - 1; i >= 0; i--) {
            if (strcmp(req->msgs[i].role, "user") != 0) continue;
            const char* prev = req->msgs[i].content;
            if (!prev || !prev[0] || srv_is_short_banter(prev)) continue;
            size_t plen = strlen(prev);
            if (plen > 180u) plen = 180u;
            snprintf(out, cap, "%.*s %s", (int)plen, prev, cur);
            return;
        }
    }
    snprintf(out, cap, "%s", cur);
}

int srv_format_chat_prompt(const SilBpe* bpe, SilRagIndex* rag, const SilEmbModel* rag_emb, SrvReq* req, SrvBuf* out, SrvBuf* rag_ctx_out) {
    sbuf_clear(out);
    if (rag_ctx_out) sbuf_clear(rag_ctx_out);
    int last_user = -1;
    for (int i = req->n_msgs - 1; i >= 0; i--) {
        if (strcmp(req->msgs[i].role, "user") == 0) { last_user = i; break; }
    }
    SrvBuf sys_buf, rag_user;
    sbuf_init(&sys_buf);
    sbuf_init(&rag_user);
    for (int i = 0; i < req->n_msgs; i++) {
        if (strcmp(req->msgs[i].role, "system") == 0) {
            if (sys_buf.len > 0) sbuf_puts(&sys_buf, "\n");
            sbuf_puts(&sys_buf, req->msgs[i].content);
        }
    }

    int use_rag_now = (req->use_rag && rag && last_user >= 0 &&
                       !sil_rag_should_skip_query(req->msgs[last_user].content) &&
                       !srv_is_short_banter(req->msgs[last_user].content));
    if (use_rag_now) {
        char qbuf[512];
        char rdoc[4096];
        srv_build_contextual_rag_query(req, last_user, qbuf, sizeof(qbuf));
        int nr = sil_rag_query_auto(rag, rag_emb, bpe, qbuf, req->rag_k, rdoc, sizeof(rdoc));
        if (nr > 0) {
            if (rag_ctx_out) sbuf_puts(rag_ctx_out, rdoc);
            sbuf_puts(&rag_user, "Context: ");
            sbuf_puts(&rag_user, rdoc);
            sbuf_puts(&rag_user, "\nQuestion: ");
            sbuf_puts(&rag_user, req->msgs[last_user].content);
        } else {
            use_rag_now = 0;
        }
    }

    int sys_injected = 0;
    for (int i = 0; i < req->n_msgs; i++) {
        const char* role = req->msgs[i].role;
        const char* text = (use_rag_now && i == last_user) ? rag_user.data : req->msgs[i].content;
        if (bpe->chat_style == BPE_CHAT_CHATML) {
            sbuf_puts(out, "<|im_start|>");
            sbuf_puts(out, role);
            sbuf_puts(out, "\n");
            sbuf_puts(out, text);
            sbuf_puts(out, "<|im_end|>\n");
        } else if (bpe->chat_style == BPE_CHAT_ZEPHYR) {
            if (strcmp(role, "system") == 0) sbuf_puts(out, "<|system|>\n");
            else if (strcmp(role, "assistant") == 0) sbuf_puts(out, "<|assistant|>\n");
            else sbuf_puts(out, "<|user|>\n");
            sbuf_puts(out, text);
            sbuf_puts(out, "</s>\n");
        } else {
            if (strcmp(role, "system") == 0) continue;
            if (strcmp(role, "assistant") == 0) {
                sbuf_puts(out, "Assistant: ");
                sbuf_puts(out, text);
                sbuf_puts(out, "\n");
            } else {
                sbuf_puts(out, "User: ");
                if (!sys_injected && sys_buf.len > 0) {
                    sbuf_puts(out, sys_buf.data);
                    sbuf_puts(out, "\n");
                    sys_injected = 1;
                }
                sbuf_puts(out, text);
                sbuf_puts(out, "\n");
            }
        }
    }
    if (bpe->chat_style == BPE_CHAT_CHATML) {
        sbuf_puts(out, "<|im_start|>assistant\n");
        srv_add_stop(req, "<|im_end|>", 10u);
        srv_add_stop(req, "\n<|im_start|>", 13u);
    } else if (bpe->chat_style == BPE_CHAT_ZEPHYR) {
        sbuf_puts(out, "<|assistant|>\n");
        srv_add_stop(req, "\n<|user|>", 9u);
        srv_add_stop(req, "</s>", 4u);
    } else {
        if (!sys_injected && sys_buf.len > 0) {
            sbuf_puts(out, "User: ");
            sbuf_puts(out, sys_buf.data);
            sbuf_puts(out, "\n");
        }
        sbuf_puts(out, "Assistant: ");
        srv_add_stop(req, "\nUser:", 6u);
        srv_add_stop(req, "\nQuestion:", 10u);
        srv_add_stop(req, "<|endoftext|>", 13u);
    }
    sbuf_free(&sys_buf);
    sbuf_free(&rag_user);
    return 0;
}

/* ---------------- Persistent Server State ---------------- */

int32_t srv_common_prefix(const int32_t* a, int32_t na, const int32_t* b, int32_t nb) {
    int32_t lim = (na < nb) ? na : nb;
    int32_t i = 0;
    while (i < lim && a[i] == b[i]) i++;
    return i;
}


int32_t srv_kv_prefill_with_cache(SrvState* st, int32_t n_pre, double* out_prefill_ms) {
    double t_pf0 = sil_now_sec();
    int32_t lcp = srv_common_prefix(st->kv_toks, st->kv_len, st->ptoks, n_pre);
    if (lcp == 0) {
        st->kv_misses++;
        sil_engine_reset_kv(st->eng);
        if (n_pre > 0) sil_engine_prefill(st->eng, st->ptoks, n_pre, 0);
    } else {
        st->kv_hits++;
        if (n_pre > lcp) {
            sil_engine_prefill(st->eng, st->ptoks + lcp, n_pre - lcp, lcp);
        }
    }
    if (n_pre > 0) memcpy(st->kv_toks, st->ptoks, (size_t)n_pre * sizeof(int32_t));
    st->kv_len = n_pre;
    if (out_prefill_ms) *out_prefill_ms = (sil_now_sec() - t_pf0) * 1000.0;
    return lcp;
}
#endif /* SIL_HAVE_SERVER */
