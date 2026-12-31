#include "runtime/server_internal.h"

#ifdef SIL_HAVE_SERVER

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

    int use_rag_now = (req->use_rag && rag && last_user >= 0 && !sil_rag_should_skip_query(req->msgs[last_user].content));
    if (use_rag_now) {
        char rdoc[4096];
        int nr = sil_rag_query_auto(rag, rag_emb, bpe, req->msgs[last_user].content, req->rag_k, rdoc, sizeof(rdoc));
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
