#include "runtime/server_internal.h"

#ifdef SIL_HAVE_SERVER

static int srv_cmp_cand_desc(const void* a, const void* b) {
    float pa = ((const SrvCand*)a)->p;
    float pb = ((const SrvCand*)b)->p;
    return (pb > pa) - (pb < pa);
}

static int32_t srv_sample_logits(const float* src_logits, float* work_logits, float* probs,
                                 SrvCand* cands, int32_t V, float temp, float top_p, float min_p,
                                 float rep_pen, const int32_t* history, int hist_len,
                                 int no_rep_n, const SilGrammarState* gstate, const SilBpe* bpe,
                                 uint32_t* rng) {
    memcpy(work_logits, src_logits, (size_t)V * sizeof(float));
    if (no_rep_n >= 2 && history && hist_len >= no_rep_n) {
        int ctx_n = no_rep_n - 1;
        int32_t* banned = (int32_t*)malloc((size_t)hist_len * sizeof(int32_t));
        if (banned) {
            int nb = 0;
            for (int i = 0; i + no_rep_n <= hist_len; i++) {
                int match = 1;
                for (int k = 0; k < ctx_n; k++) {
                    if (history[i + k] != history[hist_len - ctx_n + k]) { match = 0; break; }
                }
                if (match) {
                    int32_t cand = history[i + ctx_n];
                    int dup = 0;
                    for (int b = 0; b < nb; b++) if (banned[b] == cand) { dup = 1; break; }
                    if (!dup && cand >= 0 && cand < V) banned[nb++] = cand;
                }
            }
            if (nb > 0 && nb < V) {
                for (int b = 0; b < nb; b++) work_logits[banned[b]] = -1e30f;
            }
            free(banned);
        }
    }
    if (rep_pen > 1.0001f && history && hist_len > 0) {
        int start = (hist_len > 64) ? (hist_len - 64) : 0;
        for (int i = start; i < hist_len; i++) {
            int32_t t = history[i];
            if (t < 0 || t >= V) continue;
            int dup = 0;
            for (int j = start; j < i; j++) if (history[j] == t) { dup = 1; break; }
            if (!dup) {
                work_logits[t] = (work_logits[t] > 0.0f)
                    ? (work_logits[t] / rep_pen)
                    : (work_logits[t] * rep_pen);
            }
        }
    }
    if (gstate && gstate->mode != SIL_GRAMMAR_NONE) {
        (void)sil_grammar_mask_logits(gstate, bpe, work_logits, V);
    }
    if (temp <= 1e-5f) {
        int32_t bi = 0;
        float bv = work_logits[0];
        for (int32_t i = 1; i < V; i++) if (work_logits[i] > bv) { bv = work_logits[i]; bi = i; }
        return bi;
    }
    float mx = work_logits[0];
    for (int32_t i = 1; i < V; i++) if (work_logits[i] > mx) mx = work_logits[i];
    double sum = 0.0;
    float max_p = 0.0f;
    for (int32_t i = 0; i < V; i++) {
        float p = expf((work_logits[i] - mx) / temp);
        probs[i] = p;
        sum += (double)p;
        if (p > max_p) max_p = p;
    }
    float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
    float eff_min_p = (min_p > 0.0f) ? ((min_p > 0.99f) ? 0.99f : min_p) : 1e-4f;
    float p_thresh = (max_p * inv_sum) * eff_min_p;
    int nc = 0;
    for (int32_t i = 0; i < V; i++) {
        float pn = probs[i] * inv_sum;
        if (pn >= p_thresh) {
            cands[nc].id = i;
            cands[nc].p  = pn;
            nc++;
        }
    }
    if (nc == 0) {
        int32_t bi = 0;
        float bv = work_logits[0];
        for (int32_t i = 1; i < V; i++) if (work_logits[i] > bv) { bv = work_logits[i]; bi = i; }
        return bi;
    }
    qsort(cands, (size_t)nc, sizeof(SrvCand), srv_cmp_cand_desc);

    float limit = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    double kept_sum = 0.0;
    int kept = 0;
    for (int i = 0; i < nc; i++) {
        kept_sum += (double)cands[i].p;
        kept++;
        if (kept >= 1 && (float)kept_sum >= limit) break;
    }
    *rng ^= *rng << 13; *rng ^= *rng >> 17; *rng ^= *rng << 5;
    double r = ((double)(*rng & 0xFFFFFFu) / (double)0x1000000u) * kept_sum;
    double cdf = 0.0;
    int32_t sel = cands[kept - 1].id;
    for (int i = 0; i < kept; i++) {
        cdf += (double)cands[i].p;
        if (cdf >= r) { sel = cands[i].id; break; }
    }
    return sel;
}

/* ---------------- Stop string matching ---------------- */

static size_t srv_find_stop(const char* text, size_t len, const SrvReq* req, int* out_matched) {
    *out_matched = 0;
    size_t best = len;
    for (int i = 0; i < req->n_stops; i++) {
        const char* st = req->stops[i];
        size_t slen = strlen(st);
        if (slen == 0 || slen > len) continue;
        const char* hit = strstr(text, st);
        if (hit) {
            size_t pos = (size_t)(hit - text);
            if (!*out_matched || pos < best) {
                best = pos;
                *out_matched = 1;
            }
        }
    }
    return best;
}

static size_t srv_max_stop_len(const SrvReq* req) {
    size_t mx = 0;
    for (int i = 0; i < req->n_stops; i++) { size_t sl = strlen(req->stops[i]); if (sl > mx) mx = sl; }
    return mx;
}

static int srv_append_burst_tok(SrvState* st, const SrvReq* req, SrvBuf* out,
                                int32_t next, int* gen_count, int* total_gen, const char** reason) {
    (*gen_count)++; (*total_gen)++;
    if (bpe_is_stop(st->bpe, next)) { *reason = "stop"; return 1; }
    int32_t piece_len = 0;
    const char* piece = bpe_decode_token(st->bpe, next, &piece_len);
    if (piece && piece_len > 0) {
        sbuf_append(out, piece, (size_t)piece_len);
        int matched = 0;
        size_t cut = srv_find_stop(out->data, out->len, req, &matched);
        if (matched) { out->len = cut; out->data[cut] = '\0'; *reason = "stop"; return 1; }
    }
    return 0;
}

/* ---------------- Chat formatting ---------------- */

static int srv_emit_sse_chunk(SrvSock cs, int is_chat, const char* req_id, long created,
                              const char* model_id, int idx, const char* delta, size_t dlen,
                              const char* finish_reason, int send_role) {
    SrvBuf j;
    sbuf_init(&j);
    char hdr[320];
    if (is_chat) {
        snprintf(hdr, sizeof(hdr),
                 "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
                 req_id, created);
        sbuf_puts(&j, hdr);
        sbuf_append_json_str(&j, model_id, strlen(model_id));
        char mid[64];
        snprintf(mid, sizeof(mid), ",\"choices\":[{\"index\":%d,\"delta\":{", idx);
        sbuf_puts(&j, mid);
        int need_comma = 0;
        if (send_role) {
            sbuf_puts(&j, "\"role\":\"assistant\"");
            need_comma = 1;
        }
        if (delta && dlen > 0) {
            if (need_comma) sbuf_putc(&j, ',');
            sbuf_puts(&j, "\"content\":");
            sbuf_append_json_str(&j, delta, dlen);
        }
        sbuf_puts(&j, "},\"finish_reason\":");
        if (finish_reason) sbuf_append_json_str(&j, finish_reason, strlen(finish_reason));
        else sbuf_puts(&j, "null");
        sbuf_puts(&j, "}]}");
    } else {
        snprintf(hdr, sizeof(hdr),
                 "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":",
                 req_id, created);
        sbuf_puts(&j, hdr);
        sbuf_append_json_str(&j, model_id, strlen(model_id));
        char mid[64];
        snprintf(mid, sizeof(mid), ",\"choices\":[{\"index\":%d,\"text\":", idx);
        sbuf_puts(&j, mid);
        sbuf_append_json_str(&j, delta ? delta : "", delta ? dlen : 0u);
        sbuf_puts(&j, ",\"finish_reason\":");
        if (finish_reason) sbuf_append_json_str(&j, finish_reason, strlen(finish_reason));
        else sbuf_puts(&j, "null");
        sbuf_puts(&j, "}]}");
    }
    int rc = srv_send_sse_data(cs, j.data ? j.data : "{}", j.len);
    sbuf_free(&j);
    return rc;
}

void srv_handle_completion(SrvState* st, SrvSock cs, int is_chat, const SrvReq* req_in) {
    SrvReq req = *req_in;
    SrvBuf prompt_buf, rag_ctx_buf;
    sbuf_init(&prompt_buf);
    sbuf_init(&rag_ctx_buf);
    if (is_chat) {
        if (req.n_msgs == 0) {
            sbuf_free(&rag_ctx_buf);
            sbuf_free(&prompt_buf);
            srv_send_error(cs, 400, "Missing or empty 'messages' array");
            return;
        }
        srv_format_chat_prompt(st->bpe, st->rag, st->rag_emb, st->rag_gate, &req, &prompt_buf, &rag_ctx_buf);
    } else {
        if (req.prompt.len == 0) {
            sbuf_free(&rag_ctx_buf);
            sbuf_free(&prompt_buf);
            srv_send_error(cs, 400, "Missing or empty 'prompt'");
            return;
        }
        sbuf_append(&prompt_buf, req.prompt.data, req.prompt.len);
    }

    int use_bos = (st->bpe->add_bos && st->bpe->bos_id >= 0);
    int32_t off = use_bos ? 1 : 0;
    if (use_bos) st->ptoks[0] = st->bpe->bos_id;
    int32_t n_enc = bpe_encode(st->bpe, prompt_buf.data, prompt_buf.len,
                               st->ptoks + off, st->max_seq + 512 - off);
    int32_t plen = off + n_enc;
    if (plen < 1) { st->ptoks[0] = BPE_EOS_ID; plen = 1; }
    if (plen >= st->max_seq - 16) {
        int32_t keep = (st->max_seq > 32) ? (st->max_seq - 16) : 16;
        if (keep > plen) keep = plen;
        memmove(st->ptoks, st->ptoks + (plen - keep), (size_t)keep * sizeof(int32_t));
        plen = keep;
    }
    int32_t n_pre = plen - 1;
    int max_gen = req.max_tokens;
    if (max_gen > st->max_seq - 1 - n_pre) max_gen = st->max_seq - 1 - n_pre;
    if (max_gen < 1) max_gen = 1;

    double prefill_ms = 0.0;
    int32_t lcp = srv_kv_prefill_with_cache(st, n_pre, &prefill_ms);
    int32_t prefilled_toks = n_pre - lcp;

    st->requests++;
    char req_id[48];
    snprintf(req_id, sizeof(req_id), "shale-%llu", st->requests);
    long created = (long)time(NULL);
    uint32_t base_seed = req.has_seed ? req.seed : (uint32_t)(1337u ^ (st->requests * 2654435761u));
    if (base_seed == 0u) base_seed = 1u;

    SrvBuf outs[SRV_MAX_CHOICES];
    const char* reasons[SRV_MAX_CHOICES];
    int gen_counts[SRV_MAX_CHOICES];
    for (int c = 0; c < req.n; c++) {
        sbuf_init(&outs[c]);
        reasons[c] = "length";
        gen_counts[c] = 0;
    }

    int burst_ok_opts = (!req.stream && req.grammar == SIL_GRAMMAR_NONE &&
                         fabsf(req.rep_pen - 1.0f) < 1e-6f && req.no_rep_n == 0 &&
                         (req.temp <= 1e-5f || req.min_p > 0.0f || req.top_p >= 0.999f));
    int can_burst_batch = (req.n > 1 && burst_ok_opts && sil_engine_can_burst_batch(st->eng));
    int can_burst_single = (req.n == 1 && burst_ok_opts && sil_engine_can_burst_sample(st->eng));

    double t_dec0 = sil_now_sec();
    int total_gen_toks = 0;
    size_t max_sl = srv_max_stop_len(&req);

    if (req.stream && srv_send_sse_headers(cs) != 0) {
        for (int c = 0; c < req.n; c++) sbuf_free(&outs[c]);
        sbuf_free(&prompt_buf);
        return;
    }

    if (can_burst_batch) {
        int B = req.n, b_stopped[SRV_MAX_CHOICES];
        int32_t b_tok[SRV_MAX_CHOICES];
        for (int s = 0; s < B; s++) { b_tok[s] = st->ptoks[n_pre]; b_stopped[s] = 0; }
        uint32_t grp_rng = base_seed;
        int32_t pos = n_pre;
        for (int produced = 0; produced < max_gen && pos < st->max_seq - 1; ) {
            int any_active = 0;
            for (int s = 0; s < B; s++) if (!b_stopped[s]) { any_active = 1; break; }
            if (!any_active) break;
            int chunk = max_gen - produced;
            if (chunk > 32) chunk = 32;
            if (pos + chunk > st->max_seq - 1) chunk = st->max_seq - 1 - pos;
            if (chunk <= 0) break;
            grp_rng ^= grp_rng << 13; grp_rng ^= grp_rng >> 17; grp_rng ^= grp_rng << 5;
            int32_t btoks[32 * SRV_MAX_CHOICES];
            if (sil_engine_forward_burst_batch(st->eng, b_tok, pos, B, chunk,
                                               (produced == 0) ? 1 : 0,
                                               req.temp, req.min_p, grp_rng, btoks) != 0) {
                can_burst_batch = 0;
                break;
            }
            for (int bi = 0; bi < chunk; bi++)
                for (int s = 0; s < B; s++)
                    if (!b_stopped[s] && srv_append_burst_tok(st, &req, &outs[s], btoks[bi * B + s],
                                                              &gen_counts[s], &total_gen_toks, &reasons[s]))
                        b_stopped[s] = 1;
            for (int s = 0; s < B; s++) b_tok[s] = btoks[(chunk - 1) * B + s];
            pos += chunk; produced += chunk;
        }
        if (!can_burst_batch) {
            for (int s = 0; s < B; s++) { sbuf_clear(&outs[s]); reasons[s] = "length"; gen_counts[s] = 0; }
            total_gen_toks = 0;
            sil_engine_reset_kv(st->eng);
            if (n_pre > 0) sil_engine_prefill(st->eng, st->ptoks, n_pre, 0);
            st->kv_len = n_pre;
        }
    }

    if (can_burst_single) {
        int32_t cur_tok = st->ptoks[n_pre], pos = n_pre;
        uint32_t rng = base_seed ? base_seed : 1u;
        int stopped = 0;
        for (int produced = 0; !stopped && produced < max_gen && pos < st->max_seq - 1; ) {
            int chunk = max_gen - produced;
            if (chunk > 32) chunk = 32;
            if (pos + chunk > st->max_seq - 1) chunk = st->max_seq - 1 - pos;
            if (chunk <= 0) break;
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            int32_t btoks[32];
            if (sil_engine_forward_burst_sample(st->eng, cur_tok, pos, chunk,
                                                req.temp, req.min_p, rng, btoks) != 0) {
                can_burst_single = 0;
                break;
            }
            if (pos < st->max_seq) st->kv_toks[pos] = cur_tok;
            for (int j = 0; j + 1 < chunk && pos + 1 + j < st->max_seq; j++) st->kv_toks[pos + 1 + j] = btoks[j];
            st->kv_len = pos + chunk;
            for (int bi = 0; bi < chunk; bi++)
                if (srv_append_burst_tok(st, &req, &outs[0], btoks[bi],
                                         &gen_counts[0], &total_gen_toks, &reasons[0])) { stopped = 1; break; }
            cur_tok = btoks[chunk - 1]; pos += chunk; produced += chunk;
        }
        if (!can_burst_single) {
            sbuf_clear(&outs[0]); reasons[0] = "length"; gen_counts[0] = 0; total_gen_toks = 0;
            sil_engine_reset_kv(st->eng);
            if (n_pre > 0) sil_engine_prefill(st->eng, st->ptoks, n_pre, 0);
            st->kv_len = n_pre;
        }
    }

    if (!can_burst_batch && !can_burst_single) {
        /* Cache first-token logits once when n > 1 (or step == 0 for n == 1) */
        sil_engine_forward_token(st->eng, st->ptoks[n_pre], n_pre, st->first_logits);
        st->kv_toks[n_pre] = st->ptoks[n_pre];
        st->kv_len = n_pre + 1;

        for (int c = 0; c < req.n; c++) {
            uint32_t rng = base_seed ^ ((uint32_t)c * 40503u + 0x9e3779b9u);
            if (rng == 0u) rng = 1u;
            int hist_len = 0;

            if (req.stream && is_chat) {
                if (srv_emit_sse_chunk(cs, 1, req_id, created, st->model_id, c, NULL, 0u, NULL, 1) != 0) break;
            }

            size_t emitted = 0;
            int32_t pos = n_pre;
            SilGrammarState gstate;
            sil_grammar_init(&gstate, req.grammar);
            for (int step = 0; step < max_gen && pos < st->max_seq - 1; step++) {
                const float* cur_logits = (step == 0) ? st->first_logits : st->logits;
                int32_t next = srv_sample_logits(cur_logits, st->work_logits, st->probs, st->cands,
                                                 st->V, req.temp, req.top_p, req.min_p, req.rep_pen,
                                                 st->history, hist_len, req.no_rep_n,
                                                 &gstate, st->bpe, &rng);
                gen_counts[c]++;
                total_gen_toks++;
                if (bpe_is_stop(st->bpe, next)) {
                    reasons[c] = "stop";
                    break;
                }
                if (gstate.mode != SIL_GRAMMAR_NONE) {
                    (void)sil_grammar_accept_token(&gstate, st->bpe, next);
                }
                int32_t piece_len = 0;
                const char* piece = bpe_decode_token(st->bpe, next, &piece_len);
                if (piece && piece_len > 0) {
                    sbuf_append(&outs[c], piece, (size_t)piece_len);
                    int matched = 0;
                    size_t cut = srv_find_stop(outs[c].data, outs[c].len, &req, &matched);
                    if (matched) {
                        outs[c].len = cut;
                        outs[c].data[cut] = '\0';
                        reasons[c] = "stop";
                        if (req.stream && outs[c].len > emitted) {
                            (void)srv_emit_sse_chunk(cs, is_chat, req_id, created, st->model_id,
                                                     c, outs[c].data + emitted, outs[c].len - emitted,
                                                     NULL, 0);
                            emitted = outs[c].len;
                        }
                        break;
                    }
                    if (req.stream) {
                        size_t hold = (max_sl > 1u) ? (max_sl - 1u) : 0u;
                        if (outs[c].len > emitted + hold) {
                            size_t send_n = outs[c].len - emitted - hold;
                            if (srv_emit_sse_chunk(cs, is_chat, req_id, created, st->model_id,
                                                     c, outs[c].data + emitted, send_n, NULL, 0) != 0) {
                                break;
                            }
                            emitted += send_n;
                        }
                    }
                }
                if (hist_len < st->max_seq + 512) st->history[hist_len++] = next;
                if (step + 1 < max_gen && pos + 1 < st->max_seq - 1) {
                    pos++;
                    sil_engine_forward_token(st->eng, next, pos, st->logits);
                    if (req.n == 1) {
                        st->kv_toks[pos] = next;
                        st->kv_len = pos + 1;
                    }
                }
            }
            if (req.stream) {
                if (outs[c].len > emitted) {
                    (void)srv_emit_sse_chunk(cs, is_chat, req_id, created, st->model_id,
                                             c, outs[c].data + emitted, outs[c].len - emitted,
                                             NULL, 0);
                }
                (void)srv_emit_sse_chunk(cs, is_chat, req_id, created, st->model_id,
                                         c, NULL, 0u, reasons[c], 0);
            }
        }
        if (req.n > 1) {
            /* Slots 0..n_pre still hold the exact prompt prefix */
            st->kv_len = n_pre + 1;
        }
    }

    double decode_ms = (sil_now_sec() - t_dec0) * 1000.0;
    double tok_s = (decode_ms > 0.001) ? ((double)total_gen_toks / (decode_ms * 0.001)) : 0.0;

    if (req.stream) {
        (void)srv_send_all(cs, "data: [DONE]\n\n", 14u);
        for (int c = 0; c < req.n; c++) sbuf_free(&outs[c]);
        sbuf_free(&rag_ctx_buf);
        sbuf_free(&prompt_buf);
        return;
    }

    SrvBuf resp;
    sbuf_init(&resp);
    char hdr[320];
    snprintf(hdr, sizeof(hdr),
             "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":",
             req_id, is_chat ? "chat.completion" : "text_completion", created);
    sbuf_puts(&resp, hdr);
    sbuf_append_json_str(&resp, st->model_id, strlen(st->model_id));
    sbuf_puts(&resp, ",\"choices\":[");
    for (int c = 0; c < req.n; c++) {
        if (c > 0) sbuf_putc(&resp, ',');
        char cb[64];
        if (is_chat) {
            snprintf(cb, sizeof(cb), "{\"index\":%d,\"message\":{\"role\":\"assistant\",\"content\":", c);
            sbuf_puts(&resp, cb);
            sbuf_append_json_str(&resp, outs[c].data ? outs[c].data : "", outs[c].len);
            sbuf_puts(&resp, "},\"finish_reason\":");
        } else {
            snprintf(cb, sizeof(cb), "{\"index\":%d,\"text\":", c);
            sbuf_puts(&resp, cb);
            sbuf_append_json_str(&resp, outs[c].data ? outs[c].data : "", outs[c].len);
            sbuf_puts(&resp, ",\"finish_reason\":");
        }
        sbuf_append_json_str(&resp, reasons[c], strlen(reasons[c]));
        sbuf_putc(&resp, '}');
    }
    char tail[512];
    snprintf(tail, sizeof(tail),
             "],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
             "\"shale_stats\":{\"prefill_tokens\":%d,\"cached_prefix_tokens\":%d,"
             "\"prefill_ms\":%.3f,\"decode_ms\":%.3f,\"tok_per_sec\":%.2f,\"backend\":\"%s\",\"rag_context\":",
             plen, total_gen_toks, plen + total_gen_toks,
             prefilled_toks, lcp, prefill_ms, decode_ms, tok_s, sil_engine_name(st->eng));
    sbuf_puts(&resp, tail);
    sbuf_append_json_str(&resp, rag_ctx_buf.data ? rag_ctx_buf.data : "", rag_ctx_buf.len);
    sbuf_puts(&resp, "}}");

    srv_send_http(cs, 200, "application/json", resp.data ? resp.data : "{}", resp.len);
    sbuf_free(&resp);
    for (int c = 0; c < req.n; c++) sbuf_free(&outs[c]);
    sbuf_free(&rag_ctx_buf);
    sbuf_free(&prompt_buf);
}

#endif /* SIL_HAVE_SERVER */
