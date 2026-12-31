#include "cli/cli_internal.h"

static int sft_jparse_line_orpo(const char* line, char** out_p, size_t* out_pl,
                                char** out_w, size_t* out_wl,
                                char** out_l, size_t* out_ll) {
    *out_p = NULL; *out_pl = 0;
    *out_w = NULL; *out_wl = 0;
    *out_l = NULL; *out_ll = 0;
    const char* p = sft_jws(line);
    if (*p != '{') return -1;
    p++;
    char *pr = NULL, *ch = NULL, *rj = NULL;
    size_t prl = 0, chl = 0, rjl = 0;
    while (*p) {
        p = sft_jws(p);
        if (*p == '}') { p++; break; }
        char* k = NULL;
        p = sft_jparse_str(p, &k, NULL);
        if (!p) break;
        p = sft_jws(p);
        if (*p != ':') { free(k); p = NULL; break; }
        p++;
        p = sft_jws(p);
        if (strcmp(k, "prompt") == 0 && *p == '"') {
            free(pr);
            p = sft_jparse_str(p, &pr, &prl);
        } else if (strcmp(k, "chosen") == 0 && *p == '"') {
            free(ch);
            p = sft_jparse_str(p, &ch, &chl);
        } else if (strcmp(k, "rejected") == 0 && *p == '"') {
            free(rj);
            p = sft_jparse_str(p, &rj, &rjl);
        } else {
            p = sft_jskip(p);
        }
        free(k);
        if (!p) break;
        p = sft_jws(p);
        if (*p == ',') p++;
    }
    if (p && pr && ch && rj && prl > 0u && chl > 0u && rjl > 0u) {
        *out_p = pr; *out_pl = prl;
        *out_w = ch; *out_wl = chl;
        *out_l = rj; *out_ll = rjl;
        return 0;
    }
    free(pr); free(ch); free(rj);
    return -1;
}


int load_orpo_dataset(const SilBpe* bpe, const char* path, int32_t S,
                             int32_t** out_w_in, int32_t** out_w_tgt,
                             int32_t** out_l_in, int32_t** out_l_tgt, size_t* out_n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[ORPO] Cannot open %s\n", path); return -1; }
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    int64_t fsz = (int64_t)_ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#elif !defined(__STRICT_ANSI__) || defined(_POSIX_C_SOURCE) || defined(_GNU_SOURCE)
    fseeko(f, 0, SEEK_END);
    int64_t fsz = (int64_t)ftello(f);
    fseeko(f, 0, SEEK_SET);
#else
    fseek(f, 0, SEEK_END);
    int64_t fsz = (int64_t)ftell(f);
    fseek(f, 0, SEEK_SET);
#endif
    if (fsz <= 0) { fclose(f); return -1; }
    char* raw = (char*)malloc((size_t)fsz + 2u);
    if (!raw) { fclose(f); fprintf(stderr, "[ORPO] OOM reading %s\n", path); return -1; }
    size_t nr_read = fread(raw, 1, (size_t)fsz, f);
    fclose(f);

    char* clean = (char*)malloc(nr_read + 2u);
    if (!clean) { free(raw); fprintf(stderr, "[ORPO] OOM cleaning %s\n", path); return -1; }
    size_t clen = 0;
    for (size_t i = 0; i < nr_read; i++) {
        if (raw[i] != '\r') clean[clen++] = raw[i];
    }
    clean[clen] = '\0';
    free(raw);

    typedef struct {
        const char* p_start;
        size_t      p_len;
        const char* w_start;
        size_t      w_len;
        const char* l_start;
        size_t      l_len;
        int         owned;
    } OrpoSpan;

    size_t span_cap = 1024u, n_spans = 0u;
    OrpoSpan* spans = (OrpoSpan*)malloc(span_cap * sizeof(OrpoSpan));
    if (!spans) { free(clean); fprintf(stderr, "[ORPO] OOM allocating spans\n"); return -1; }
    int is_jsonl = sft_is_jsonl(path, clean);
    char* cur = clean;
    if (is_jsonl) {
        while (*cur) {
            char* nl = strchr(cur, '\n');
            if (nl) *nl = '\0';
            char *jp = NULL, *jw = NULL, *jl = NULL;
            size_t jpl = 0, jwl = 0, jll = 0;
            if (sft_jparse_line_orpo(cur, &jp, &jpl, &jw, &jwl, &jl, &jll) == 0) {
                if (n_spans >= span_cap) {
                    span_cap *= 2u;
                    OrpoSpan* ns = (OrpoSpan*)realloc(spans, span_cap * sizeof(OrpoSpan));
                    if (!ns) { free(jp); free(jw); free(jl); break; }
                    spans = ns;
                }
                spans[n_spans].p_start = jp;
                spans[n_spans].p_len   = jpl;
                spans[n_spans].w_start = jw;
                spans[n_spans].w_len   = jwl;
                spans[n_spans].l_start = jl;
                spans[n_spans].l_len   = jll;
                spans[n_spans].owned   = 1;
                n_spans++;
            }
            cur = nl ? (nl + 1) : (cur + strlen(cur));
        }
    } else {
        while (*cur) {
            while (*cur == '\n' || *cur == ' ' || *cur == '\t') cur++;
            if (!*cur) break;
            char* end = strstr(cur, "\n\n");
            if (end) *end = '\0';
            else end = cur + strlen(cur);

            char* ch = strstr(cur, "\nChosen:");
            char* rj = ch ? strstr(ch + 8, "\nRejected:") : NULL;
            if (ch && rj) {
                size_t raw_plen = (size_t)(ch - cur);
                const char* wptr = ch + 8;
                if (*wptr == ' ') wptr++;
                size_t wlen = (size_t)(rj - wptr);
                const char* lptr = rj + 10;
                if (*lptr == ' ') lptr++;
                size_t llen = strlen(lptr);
                if (raw_plen > 0 && wlen > 0 && llen > 0) {
                    if (n_spans >= span_cap) {
                        span_cap *= 2u;
                        spans = (OrpoSpan*)realloc(spans, span_cap * sizeof(OrpoSpan));
                    }
                    spans[n_spans].p_start = cur;
                    spans[n_spans].p_len   = raw_plen;
                    spans[n_spans].w_start = wptr;
                    spans[n_spans].w_len   = wlen;
                    spans[n_spans].l_start = lptr;
                    spans[n_spans].l_len   = llen;
                    spans[n_spans].owned   = 0;
                    n_spans++;
                }
            }
            cur = (*end == '\0' && (size_t)(end - clean) < clen) ? (end + 2) : end;
        }
    }

    /* Deterministic Fisher-Yates shuffle so packed rows mix domains evenly */
    uint32_t rng = 20260402u;
    for (size_t i = n_spans; i > 1; i--) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        size_t j = (size_t)(rng % (uint32_t)i);
        OrpoSpan tmp = spans[i - 1];
        spans[i - 1] = spans[j];
        spans[j] = tmp;
    }

    size_t cap = 64u, count = 0u, packed_pairs = 0u;
    uint64_t real_w = 0ULL, real_l = 0ULL;
    int32_t* w_in  = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* w_tgt = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* l_in  = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* l_tgt = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* ptoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int32_t* wtoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int32_t* ltoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    size_t pb_cap = 4096u;
    char* pbuf = (char*)malloc(pb_cap);
    int have_row = 0;
    int32_t cur_w = 0, cur_l = 0;

    for (size_t si = 0; si < n_spans; si++) {
        size_t need_pb = spans[si].p_len + 24u;
        if (need_pb > pb_cap) {
            pb_cap = need_pb * 2u;
            pbuf = (char*)realloc(pbuf, pb_cap);
        }
        memcpy(pbuf, spans[si].p_start, spans[si].p_len);
        size_t full_plen = spans[si].p_len;
        int has_asst_suf = ((full_plen >= 11u && memcmp(pbuf + full_plen - 11u, "Assistant: ", 11u) == 0) ||
                            (full_plen >= 10u && memcmp(pbuf + full_plen - 10u, "Assistant:", 10u) == 0));
        if (!has_asst_suf) {
            memcpy(pbuf + full_plen, "\nAssistant: ", 13u);
            full_plen += 12u;
        } else {
            pbuf[full_plen] = '\0';
        }

        int32_t np = bpe_encode(bpe, pbuf, full_plen, ptoks, S - 3);
        int32_t nw = bpe_encode(bpe, spans[si].w_start, spans[si].w_len, wtoks, S);
        int32_t nl = bpe_encode(bpe, spans[si].l_start, spans[si].l_len, ltoks, S);
        if (np < 1 || nw < 1 || nl < 1) continue;
        if (np + nw > S - 1) nw = (S - 1) - np;
        if (np + nl > S - 1) nl = (S - 1) - np;
        if (nw < 1 || nl < 1) continue;
        sanitize_content_toks(ptoks, np);
        sanitize_content_toks(wtoks, nw);
        sanitize_content_toks(ltoks, nl);

        int32_t need_w = np + nw + 1;
        int32_t need_l = np + nl + 1;
        if (have_row && (cur_w + need_w > S || cur_l + need_l > S)) {
            count++;
            have_row = 0;
            cur_w = 0;
            cur_l = 0;
        }
        if (!have_row) {
            if (count >= cap) {
                cap *= 2u;
                w_in  = (int32_t*)realloc(w_in,  cap * (size_t)S * sizeof(int32_t));
                w_tgt = (int32_t*)realloc(w_tgt, cap * (size_t)S * sizeof(int32_t));
                l_in  = (int32_t*)realloc(l_in,  cap * (size_t)S * sizeof(int32_t));
                l_tgt = (int32_t*)realloc(l_tgt, cap * (size_t)S * sizeof(int32_t));
            }
            int32_t* rw_i = w_in  + count * (size_t)S;
            int32_t* rw_t = w_tgt + count * (size_t)S;
            int32_t* rl_i = l_in  + count * (size_t)S;
            int32_t* rl_t = l_tgt + count * (size_t)S;
            for (int32_t k = 0; k < S; k++) {
                rw_i[k] = BPE_EOS_ID; rw_t[k] = -1;
                rl_i[k] = BPE_EOS_ID; rl_t[k] = -1;
            }
            have_row = 1;
            cur_w = 0;
            cur_l = 0;
        }

        int32_t* dw_i = w_in  + count * (size_t)S + cur_w;
        int32_t* dw_t = w_tgt + count * (size_t)S + cur_w;
        for (int32_t k = 0; k < np - 1; k++) { dw_i[k] = ptoks[k]; dw_t[k] = -1; }
        dw_i[np - 1] = ptoks[np - 1]; dw_t[np - 1] = wtoks[0];
        for (int32_t j = 0; j < nw - 1; j++) { dw_i[np + j] = wtoks[j]; dw_t[np + j] = wtoks[j + 1]; }
        dw_i[np + nw - 1] = wtoks[nw - 1]; dw_t[np + nw - 1] = BPE_EOS_ID;
        dw_i[np + nw]     = BPE_EOS_ID;    dw_t[np + nw]     = -1;

        int32_t* dl_i = l_in  + count * (size_t)S + cur_l;
        int32_t* dl_t = l_tgt + count * (size_t)S + cur_l;
        for (int32_t k = 0; k < np - 1; k++) { dl_i[k] = ptoks[k]; dl_t[k] = -1; }
        dl_i[np - 1] = ptoks[np - 1]; dl_t[np - 1] = ltoks[0];
        for (int32_t j = 0; j < nl - 1; j++) { dl_i[np + j] = ltoks[j]; dl_t[np + j] = ltoks[j + 1]; }
        dl_i[np + nl - 1] = ltoks[nl - 1]; dl_t[np + nl - 1] = BPE_EOS_ID;
        dl_i[np + nl]     = BPE_EOS_ID;    dl_t[np + nl]     = -1;

        cur_w += need_w;
        cur_l += need_l;
        real_w += (uint64_t)need_w;
        real_l += (uint64_t)need_l;
        packed_pairs++;
    }
    if (have_row && (cur_w > 0 || cur_l > 0)) count++;

    printf("[ORPO] Packed %zu pairs (format=%s) -> %zu rows (S=%d, fill_w=%.1f%%, fill_l=%.1f%%, eot_sep=%d)\n",
           packed_pairs, is_jsonl ? "jsonl" : "txt", count, S,
           count ? (100.0 * (double)real_w / ((double)count * (double)S)) : 0.0,
           count ? (100.0 * (double)real_l / ((double)count * (double)S)) : 0.0,
           BPE_EOS_ID);

    for (size_t si = 0; si < n_spans; si++) {
        if (spans[si].owned) {
            free((char*)spans[si].p_start);
            free((char*)spans[si].w_start);
            free((char*)spans[si].l_start);
        }
    }
    free(pbuf); free(spans); free(ptoks); free(wtoks); free(ltoks); free(clean);
    *out_w_in = w_in; *out_w_tgt = w_tgt;
    *out_l_in = l_in; *out_l_tgt = l_tgt;
    *out_n    = count;
    return (count > 0) ? 0 : -1;
}

static size_t unescape_tsv_field(const char* src, size_t slen, char* dst, size_t dst_cap) {
    size_t j = 0;
    for (size_t i = 0; i < slen && j + 1u < dst_cap; i++) {
        if (src[i] == '\\' && i + 1u < slen) {
            char nxt = src[i + 1u];
            if (nxt == 'n')      { dst[j++] = '\n'; i++; }
            else if (nxt == 't') { dst[j++] = '\t'; i++; }
            else if (nxt == 'r') { dst[j++] = '\r'; i++; }
            else if (nxt == '\\'){ dst[j++] = '\\'; i++; }
            else                 { dst[j++] = src[i]; }
        } else {
            dst[j++] = src[i];
        }
    }
    if (dst_cap > 0) dst[j] = '\0';
    return j;
}

/* Format per line: <advantage_float>\t<prompt_esc>\t<response_esc>[\t<csv_tok_advs>] */
int load_grpo_dataset(const SilBpe* bpe, const char* path, int32_t S,
                             int32_t** out_in, int32_t** out_tgt,
                             float** out_adv, float** out_tok_adv, size_t* out_n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[GRPO] Cannot open %s\n", path); return -1; }

    typedef struct {
        float  adv;
        char*  prompt; size_t plen;
        char*  resp;   size_t rlen;
        float* tok_adv; int n_tok_adv;
    } GrpoRec;

    size_t rcap = 128u, n_recs = 0u;
    GrpoRec* recs = (GrpoRec*)malloc(rcap * sizeof(GrpoRec));
    size_t lcap = 16384u, tcap = 16384u;
    char* line = (char*)malloc(lcap);
    char* pbuf = (char*)malloc(tcap);
    char* rbuf = (char*)malloc(tcap);
    if (!recs || !line || !pbuf || !rbuf) {
        free(recs); free(line); free(pbuf); free(rbuf);
        fclose(f);
        return -1;
    }

    for (;;) {
        size_t len = 0;
        int ch = 0;
        while ((ch = fgetc(f)) != EOF) {
            if (ch == '\n') break;
            if (ch == '\r') continue;
            if (len + 2u >= lcap) {
                size_t nlcap = lcap * 2u;
                char* nl = (char*)realloc(line, nlcap);
                if (!nl) break;
                line = nl;
                lcap = nlcap;
            }
            line[len++] = (char)ch;
        }
        if (ch == EOF && len == 0) break;
        line[len] = '\0';
        if (len == 0) continue;

        char* t1 = strchr(line, '\t');
        char* t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
        if (!t1 || !t2) continue;
        *t1 = '\0'; *t2 = '\0';
        char* t3 = strchr(t2 + 1, '\t');
        if (t3) *t3++ = '\0';
        char* endp = NULL;
        float adv = (float)strtod(line, &endp);
        if (endp == line || !isfinite(adv)) continue;

        const char* pes = t1 + 1;
        const char* res = t2 + 1;
        size_t pe_len = strlen(pes);
        size_t re_len = strlen(res);
        if (pe_len + 2u > tcap || re_len + 2u > tcap) {
            size_t nt = (pe_len > re_len ? pe_len : re_len) + 64u;
            char* npb = (char*)realloc(pbuf, nt);
            char* nrb = (char*)realloc(rbuf, nt);
            if (!npb || !nrb) break;
            pbuf = npb; rbuf = nrb; tcap = nt;
        }
        size_t plen = unescape_tsv_field(pes, pe_len, pbuf, tcap);
        size_t rlen = unescape_tsv_field(res, re_len, rbuf, tcap);
        if (plen == 0 || rlen == 0) continue;

        if (n_recs >= rcap) {
            rcap *= 2u;
            recs = (GrpoRec*)realloc(recs, rcap * sizeof(GrpoRec));
        }
        char* pc = (char*)malloc(plen + 1u);
        char* rc = (char*)malloc(rlen + 1u);
        memcpy(pc, pbuf, plen + 1u);
        memcpy(rc, rbuf, rlen + 1u);
        float* ta = NULL; int n_ta = 0, ta_cap = 0;
        for (const char* p = (t3 && *t3) ? t3 : NULL; p && *p; ) {
            char* ep = NULL; float v = (float)strtod(p, &ep);
            if (ep == p || !isfinite(v)) break;
            if (n_ta >= ta_cap) {
                ta_cap = ta_cap ? ta_cap * 2 : 64;
                float* nta = (float*)realloc(ta, (size_t)ta_cap * sizeof(float));
                if (!nta) { free(ta); ta = NULL; n_ta = 0; break; }
                ta = nta;
            }
            ta[n_ta++] = v;
            p = (*ep == ',') ? (ep + 1) : NULL;
        }
        recs[n_recs].adv = adv; recs[n_recs].prompt = pc; recs[n_recs].plen = plen;
        recs[n_recs].resp = rc; recs[n_recs].rlen = rlen;
        recs[n_recs].tok_adv = ta; recs[n_recs].n_tok_adv = n_ta;
        n_recs++;
    }
    fclose(f);
    free(rbuf); free(pbuf); free(line);

    /* Deterministic Fisher-Yates shuffle so packed rows mix prompts & advantages */
    uint32_t rng = 20260403u;
    for (size_t i = n_recs; i > 1; i--) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        size_t j = (size_t)(rng % (uint32_t)i);
        GrpoRec tmp = recs[i - 1];
        recs[i - 1] = recs[j];
        recs[j] = tmp;
    }

    size_t cap = 64u, count = 0u, packed_rollouts = 0u, tok_weighted = 0u;
    uint64_t total_real_toks = 0ULL;
    int32_t* in_arr      = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* tgt_arr     = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    float*   adv_arr     = (float*)malloc(cap * sizeof(float));
    float*   tok_adv_arr = (float*)malloc(cap * (size_t)S * sizeof(float));
    int32_t* ptoks       = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int32_t* rtoks       = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int have_row = 0;
    int32_t cur_pos = 0;

    for (size_t ri = 0; ri < n_recs; ri++) {
        int32_t np = bpe_encode(bpe, recs[ri].prompt, recs[ri].plen, ptoks, S - 3);
        int32_t nr = bpe_encode(bpe, recs[ri].resp,   recs[ri].rlen, rtoks, S);
        if (np < 1 || nr < 1) continue;
        if (np + nr > S - 1) nr = (S - 1) - np;
        if (nr < 1) continue;
        sanitize_content_toks(ptoks, np);
        sanitize_content_toks(rtoks, nr);
        int32_t need = np + nr + 1;

        if (have_row && cur_pos + need > S) {
            count++;
            have_row = 0;
            cur_pos = 0;
        }
        if (!have_row) {
            if (count >= cap) {
                cap *= 2u;
                in_arr      = (int32_t*)realloc(in_arr,      cap * (size_t)S * sizeof(int32_t));
                tgt_arr     = (int32_t*)realloc(tgt_arr,     cap * (size_t)S * sizeof(int32_t));
                adv_arr     = (float*)realloc(adv_arr,       cap * sizeof(float));
                tok_adv_arr = (float*)realloc(tok_adv_arr,   cap * (size_t)S * sizeof(float));
            }
            int32_t* r_i = in_arr      + count * (size_t)S;
            int32_t* r_t = tgt_arr     + count * (size_t)S;
            float*   r_a = tok_adv_arr + count * (size_t)S;
            for (int32_t k = 0; k < S; k++) { r_i[k] = BPE_EOS_ID; r_t[k] = -1; r_a[k] = 0.0f; }
            adv_arr[count] = 1.0f;
            have_row = 1;
            cur_pos = 0;
        }

        int32_t* di = in_arr      + count * (size_t)S + cur_pos;
        int32_t* dt = tgt_arr     + count * (size_t)S + cur_pos;
        float*   da = tok_adv_arr + count * (size_t)S + cur_pos;
        float adv = recs[ri].adv;
        const float* ta = recs[ri].tok_adv;
        int n_ta = recs[ri].n_tok_adv;
        if (n_ta > 0) tok_weighted++;
        for (int32_t k = 0; k < np - 1; k++) { di[k] = ptoks[k]; dt[k] = -1; da[k] = 0.0f; }
        di[np - 1] = ptoks[np - 1]; dt[np - 1] = rtoks[0];
        da[np - 1] = (n_ta > 0) ? ta[0] : adv;
        for (int32_t j = 0; j < nr - 1; j++) {
            di[np + j] = rtoks[j];
            dt[np + j] = rtoks[j + 1];
            da[np + j] = (j + 1 < n_ta) ? ta[j + 1] : adv;
        }
        di[np + nr - 1] = rtoks[nr - 1]; dt[np + nr - 1] = BPE_EOS_ID;
        da[np + nr - 1] = (nr < n_ta) ? ta[nr] : adv;
        di[np + nr]     = BPE_EOS_ID;    dt[np + nr]     = -1;         da[np + nr]     = 0.0f;

        cur_pos += need;
        total_real_toks += (uint64_t)need;
        packed_rollouts++;
    }
    if (have_row && cur_pos > 0) count++;

    printf("[GRPO] Packed %zu rollouts -> %zu rows (S=%d, fill=%.1f%%, eot_sep=%d, tok_weighted=%zu)\n",
           packed_rollouts, count, S,
           count ? (100.0 * (double)total_real_toks / ((double)count * (double)S)) : 0.0,
           BPE_EOS_ID, tok_weighted);

    for (size_t ri = 0; ri < n_recs; ri++) { free(recs[ri].prompt); free(recs[ri].resp); free(recs[ri].tok_adv); }
    free(recs);
    free(rtoks); free(ptoks);
    *out_in      = in_arr;
    *out_tgt     = tgt_arr;
    *out_adv     = adv_arr;
    *out_tok_adv = tok_adv_arr;
    *out_n       = count;
    return (count > 0) ? 0 : -1;
}

