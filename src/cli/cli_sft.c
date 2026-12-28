#include "cli/cli_internal.h"

int sft_is_jsonl(const char* path, const char* content) {
    if (path) {
        size_t n = strlen(path);
        if (n >= 6u) {
            const char* ext = path + n - 6u;
            if ((ext[0] == '.') &&
                (ext[1] == 'j' || ext[1] == 'J') &&
                (ext[2] == 's' || ext[2] == 'S') &&
                (ext[3] == 'o' || ext[3] == 'O') &&
                (ext[4] == 'n' || ext[4] == 'N') &&
                (ext[5] == 'l' || ext[5] == 'L')) {
                return 1;
            }
        }
    }
    if (content) {
        const char* p = content;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == '{') return 1;
    }
    return 0;
}

const char* sft_jws(const char* p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static int sft_jhex4(const char* p, uint32_t* out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = (unsigned char)p[i];
        uint32_t d;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = 10u + (uint32_t)(c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10u + (uint32_t)(c - 'A');
        else return -1;
        v = (v << 4) | d;
    }
    *out = v;
    return 0;
}

static int sft_jbuf_push(char** buf, size_t* len, size_t* cap, const char* s, size_t n) {
    if (*len + n + 1u > *cap) {
        size_t nc = (*cap > 0u) ? *cap : 128u;
        while (nc < *len + n + 1u) nc *= 2u;
        char* nb = (char*)realloc(*buf, nc);
        if (!nb) return -1;
        *buf = nb;
        *cap = nc;
    }
    if (n > 0u) memcpy(*buf + *len, s, n);
    *len += n;
    (*buf)[*len] = '\0';
    return 0;
}

const char* sft_jparse_str(const char* p, char** out_str, size_t* out_len) {
    p = sft_jws(p);
    if (*p != '"') return NULL;
    p++;
    char* buf = NULL;
    size_t len = 0, cap = 0;
    if (out_str) {
        buf = (char*)malloc(128u);
        if (!buf) return NULL;
        buf[0] = '\0';
        cap = 128u;
    }
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            if (!*p) { free(buf); return NULL; }
            char ch = *p++;
            if (ch == 'u') {
                uint32_t cp = 0;
                if (sft_jhex4(p, &cp) != 0) { free(buf); return NULL; }
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p[0] == '\\' && p[1] == 'u') {
                    uint32_t lo = 0;
                    if (sft_jhex4(p + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (out_str) {
                    char u8[4];
                    size_t un = 0;
                    if (cp <= 0x7Fu) { u8[0] = (char)cp; un = 1u; }
                    else if (cp <= 0x7FFu) {
                        u8[0] = (char)(0xC0u | (cp >> 6));
                        u8[1] = (char)(0x80u | (cp & 0x3Fu));
                        un = 2u;
                    } else if (cp <= 0xFFFFu) {
                        u8[0] = (char)(0xE0u | (cp >> 12));
                        u8[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        u8[2] = (char)(0x80u | (cp & 0x3Fu));
                        un = 3u;
                    } else {
                        u8[0] = (char)(0xF0u | (cp >> 18));
                        u8[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
                        u8[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        u8[3] = (char)(0x80u | (cp & 0x3Fu));
                        un = 4u;
                    }
                    if (sft_jbuf_push(&buf, &len, &cap, u8, un) != 0) { free(buf); return NULL; }
                }
            } else {
                char u;
                switch (ch) {
                    case '"':  u = '"';  break;
                    case '\\': u = '\\'; break;
                    case '/':  u = '/';  break;
                    case 'b':  u = '\b'; break;
                    case 'f':  u = '\f'; break;
                    case 'n':  u = '\n'; break;
                    case 'r':  u = '\r'; break;
                    case 't':  u = '\t'; break;
                    default:   u = ch;   break;
                }
                if (out_str && sft_jbuf_push(&buf, &len, &cap, &u, 1u) != 0) { free(buf); return NULL; }
            }
        } else {
            if (out_str && sft_jbuf_push(&buf, &len, &cap, p, 1u) != 0) { free(buf); return NULL; }
            p++;
        }
    }
    if (*p != '"') { free(buf); return NULL; }
    if (out_str) {
        *out_str = buf;
        if (out_len) *out_len = len;
    }
    return p + 1;
}

const char* sft_jskip(const char* p) {
    p = sft_jws(p);
    if (*p == '"') return sft_jparse_str(p, NULL, NULL);
    if (*p == '{' || *p == '[') {
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') {
                p = sft_jparse_str(p, NULL, NULL);
                if (!p) return NULL;
                continue;
            }
            if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    if (strncmp(p, "true", 4) == 0) return p + 4;
    if (strncmp(p, "false", 5) == 0) return p + 5;
    if (strncmp(p, "null", 4) == 0) return p + 4;
    char* end = NULL;
    (void)strtod(p, &end);
    return (end && end > p) ? end : NULL;
}

static const char* sft_jparse_messages(const char* p, char** out_p, size_t* out_pl,
                                       char** out_r, size_t* out_rl) {
    *out_p = NULL; *out_pl = 0;
    *out_r = NULL; *out_rl = 0;
    p = sft_jws(p);
    if (*p != '[') return NULL;
    p++;
    char* roles[64];
    char* texts[64];
    size_t tlens[64];
    int nm = 0;
    while (*p) {
        p = sft_jws(p);
        if (*p == ']') { p++; break; }
        if (*p != '{') { p = NULL; break; }
        p++;
        char* role = NULL;
        char* text = NULL;
        size_t tlen = 0;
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
            if (strcmp(k, "role") == 0 && *p == '"') {
                free(role);
                p = sft_jparse_str(p, &role, NULL);
            } else if (strcmp(k, "content") == 0 && *p == '"') {
                free(text);
                p = sft_jparse_str(p, &text, &tlen);
            } else {
                p = sft_jskip(p);
            }
            free(k);
            if (!p) break;
            p = sft_jws(p);
            if (*p == ',') p++;
        }
        if (!p) { free(role); free(text); break; }
        if (role && text && nm < 64) {
            roles[nm] = role;
            texts[nm] = text;
            tlens[nm] = tlen;
            nm++;
        } else {
            free(role);
            free(text);
        }
        p = sft_jws(p);
        if (*p == ',') p++;
    }
    if (p && nm >= 2) {
        int last_a = -1;
        for (int i = nm - 1; i >= 0; i--) {
            if (strcmp(roles[i], "assistant") == 0) { last_a = i; break; }
        }
        if (last_a > 0 && tlens[last_a] > 0u) {
            char* pbuf = NULL;
            size_t plen = 0, pcap = 0;
            char* sbuf = NULL;
            size_t slen = 0, scap = 0;
            for (int i = 0; i < last_a; i++) {
                if (strcmp(roles[i], "system") == 0) {
                    if (slen > 0u) sft_jbuf_push(&sbuf, &slen, &scap, "\n", 1u);
                    sft_jbuf_push(&sbuf, &slen, &scap, texts[i], tlens[i]);
                }
            }
            int sys_used = 0;
            for (int i = 0; i < last_a; i++) {
                if (strcmp(roles[i], "system") == 0) continue;
                if (strcmp(roles[i], "assistant") == 0) {
                    sft_jbuf_push(&pbuf, &plen, &pcap, "Assistant: ", 11u);
                    sft_jbuf_push(&pbuf, &plen, &pcap, texts[i], tlens[i]);
                    sft_jbuf_push(&pbuf, &plen, &pcap, "\n", 1u);
                } else {
                    sft_jbuf_push(&pbuf, &plen, &pcap, "User: ", 6u);
                    if (!sys_used && slen > 0u) {
                        sft_jbuf_push(&pbuf, &plen, &pcap, sbuf, slen);
                        sft_jbuf_push(&pbuf, &plen, &pcap, "\n", 1u);
                        sys_used = 1;
                    }
                    sft_jbuf_push(&pbuf, &plen, &pcap, texts[i], tlens[i]);
                    sft_jbuf_push(&pbuf, &plen, &pcap, "\n", 1u);
                }
            }
            if (!sys_used && slen > 0u) {
                sft_jbuf_push(&pbuf, &plen, &pcap, "User: ", 6u);
                sft_jbuf_push(&pbuf, &plen, &pcap, sbuf, slen);
                sft_jbuf_push(&pbuf, &plen, &pcap, "\n", 1u);
            }
            free(sbuf);
            sft_jbuf_push(&pbuf, &plen, &pcap, "Assistant: ", 11u);
            *out_p = pbuf;
            *out_pl = plen;
            *out_r = texts[last_a];
            *out_rl = tlens[last_a];
            texts[last_a] = NULL;
        }
    }
    for (int i = 0; i < nm; i++) {
        free(roles[i]);
        free(texts[i]);
    }
    return p;
}

static int sft_jparse_line_pair(const char* line, char** out_p, size_t* out_pl,
                                char** out_r, size_t* out_rl) {
    *out_p = NULL; *out_pl = 0;
    *out_r = NULL; *out_rl = 0;
    const char* p = sft_jws(line);
    if (*p != '{') return -1;
    p++;
    char *pr = NULL, *rs = NULL, *mp = NULL, *mr = NULL;
    size_t prl = 0, rsl = 0, mpl = 0, mrl = 0;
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
        if (strcmp(k, "messages") == 0 && *p == '[') {
            free(mp); free(mr);
            p = sft_jparse_messages(p, &mp, &mpl, &mr, &mrl);
        } else if (strcmp(k, "prompt") == 0 && *p == '"') {
            free(pr);
            p = sft_jparse_str(p, &pr, &prl);
        } else if ((strcmp(k, "response") == 0 || strcmp(k, "completion") == 0 ||
                    strcmp(k, "output") == 0) && *p == '"') {
            free(rs);
            p = sft_jparse_str(p, &rs, &rsl);
        } else {
            p = sft_jskip(p);
        }
        free(k);
        if (!p) break;
        p = sft_jws(p);
        if (*p == ',') p++;
    }
    if (p && mp && mr && mpl > 0u && mrl > 0u) {
        free(pr); free(rs);
        *out_p = mp; *out_pl = mpl;
        *out_r = mr; *out_rl = mrl;
        return 0;
    }
    free(mp); free(mr);
    if (p && pr && rs && prl > 0u && rsl > 0u) {
        *out_p = pr; *out_pl = prl;
        *out_r = rs; *out_rl = rsl;
        return 0;
    }
    free(pr); free(rs);
    return -1;
}


int load_sft_dataset(const SilBpe* bpe, const char* path, int32_t S,
                            int32_t** out_in, int32_t** out_tgt, size_t* out_n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[SFT] Cannot open %s\n", path); return -1; }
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
    if (!raw) { fclose(f); fprintf(stderr, "[SFT] OOM reading %s\n", path); return -1; }
    size_t nr_read = fread(raw, 1, (size_t)fsz, f);
    fclose(f);

    /* Strip \r into clean \n text */
    char* clean = (char*)malloc(nr_read + 2u);
    if (!clean) { free(raw); fprintf(stderr, "[SFT] OOM cleaning %s\n", path); return -1; }
    size_t clen = 0;
    for (size_t i = 0; i < nr_read; i++) {
        if (raw[i] != '\r') clean[clen++] = raw[i];
    }
    clean[clen] = '\0';
    free(raw);

    typedef struct {
        const char* start;
        size_t      plen_b;
        const char* split;
        size_t      rlen_b;
        int         owned;
    } SftSpan;

    size_t span_cap = 1024, n_spans = 0;
    SftSpan* spans = (SftSpan*)malloc(span_cap * sizeof(SftSpan));
    if (!spans) { free(clean); fprintf(stderr, "[SFT] OOM allocating spans\n"); return -1; }

    int is_jsonl = sft_is_jsonl(path, clean);
    char* cur = clean;
    if (is_jsonl) {
        while (*cur) {
            char* nl = strchr(cur, '\n');
            if (nl) *nl = '\0';
            char *jp = NULL, *jr = NULL;
            size_t jpl = 0, jrl = 0;
            if (sft_jparse_line_pair(cur, &jp, &jpl, &jr, &jrl) == 0) {
                if (n_spans >= span_cap) {
                    span_cap *= 2u;
                    SftSpan* ns = (SftSpan*)realloc(spans, span_cap * sizeof(SftSpan));
                    if (!ns) { free(jp); free(jr); break; }
                    spans = ns;
                }
                spans[n_spans].start  = jp;
                spans[n_spans].plen_b = jpl;
                spans[n_spans].split  = jr;
                spans[n_spans].rlen_b = jrl;
                spans[n_spans].owned  = 1;
                n_spans++;
            }
            cur = nl ? (nl + 1) : (cur + strlen(cur));
        }
    } else {
        while (*cur) {
            while (*cur == '\n' || *cur == ' ' || *cur == '\t') cur++;
            if (!*cur) break;
            char* end = strstr(cur, "\n\n");
            if (end) { *end = '\0'; }
            else { end = cur + strlen(cur); }

            const char* asst_nl = strstr(cur, "\nAssistant:");
            const char* asst = asst_nl ? (asst_nl + 1) : strstr(cur, "Assistant:");
            if (asst) {
                const char* split = asst + 10; /* include "Assistant:" */
                if (*split == ' ') split++;    /* and trailing space */
                size_t plen_b = (size_t)(split - cur);
                size_t rlen_b = strlen(split);
                if (plen_b > 0 && rlen_b > 0) {
                    if (n_spans >= span_cap) {
                        span_cap *= 2u;
                        SftSpan* ns = (SftSpan*)realloc(spans, span_cap * sizeof(SftSpan));
                        if (!ns) { free(spans); free(clean); fprintf(stderr, "[SFT] OOM growing spans\n"); return -1; }
                        spans = ns;
                    }
                    spans[n_spans].start  = cur;
                    spans[n_spans].plen_b = plen_b;
                    spans[n_spans].split  = split;
                    spans[n_spans].rlen_b = rlen_b;
                    spans[n_spans].owned  = 0;
                    n_spans++;
                }
            }
            cur = (*end == '\0' && (size_t)(end - clean) < clen) ? (end + 2) : end;
        }
    }

    /* Deterministic Fisher-Yates shuffle so packed rows mix domains evenly */
    uint32_t rng = 20260401u;
    for (size_t i = n_spans; i > 1; i--) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        size_t j = (size_t)(rng % (uint32_t)i);
        SftSpan tmp = spans[i - 1];
        spans[i - 1] = spans[j];
        spans[j] = tmp;
    }

    size_t cap = 64, count = 0, packed_pairs = 0;
    uint64_t total_real_toks = 0;
    int32_t* in_arr  = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* tgt_arr = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* ptoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int32_t* rtoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int have_row = 0;
    int32_t cur_pos = 0;

    for (size_t si = 0; si < n_spans; si++) {
        int32_t np = bpe_encode(bpe, spans[si].start, spans[si].plen_b, ptoks, S - 2);
        int32_t nr = bpe_encode(bpe, spans[si].split, spans[si].rlen_b, rtoks, S);
        if (np < 1 || nr < 1) continue;
        if (np + nr > S - 1) nr = (S - 1) - np;
        if (nr < 1) continue;
        sanitize_content_toks(ptoks, np);
        sanitize_content_toks(rtoks, nr);
        int32_t need = np + nr + 1; /* +1 trailing BPE_EOS_ID separator for doc_id mask */

        if (have_row && cur_pos + need > S) {
            count++;
            have_row = 0;
            cur_pos = 0;
        }
        if (!have_row) {
            if (count >= cap) {
                cap *= 2u;
                in_arr  = (int32_t*)realloc(in_arr,  cap * (size_t)S * sizeof(int32_t));
                tgt_arr = (int32_t*)realloc(tgt_arr, cap * (size_t)S * sizeof(int32_t));
            }
            int32_t* r_i = in_arr  + count * (size_t)S;
            int32_t* r_t = tgt_arr + count * (size_t)S;
            for (int32_t k = 0; k < S; k++) { r_i[k] = BPE_EOS_ID; r_t[k] = -1; }
            have_row = 1;
            cur_pos = 0;
        }

        int32_t* dst_i = in_arr  + count * (size_t)S;
        int32_t* dst_t = tgt_arr + count * (size_t)S;
        int32_t off = cur_pos;
        for (int32_t k = 0; k < np - 1; k++) { dst_i[off + k] = ptoks[k]; dst_t[off + k] = -1; }
        dst_i[off + np - 1] = ptoks[np - 1];
        dst_t[off + np - 1] = rtoks[0];
        for (int32_t j = 0; j < nr - 1; j++) {
            dst_i[off + np + j] = rtoks[j];
            dst_t[off + np + j] = rtoks[j + 1];
        }
        dst_i[off + np + nr - 1] = rtoks[nr - 1];
        dst_t[off + np + nr - 1] = BPE_EOS_ID;
        dst_i[off + np + nr]     = BPE_EOS_ID;
        dst_t[off + np + nr]     = -1;

        cur_pos += need;
        total_real_toks += (uint64_t)need;
        packed_pairs++;
    }
    if (have_row && cur_pos > 0) count++;

    printf("[SFT] Packed %zu pairs (format=%s) -> %zu sequences (S=%d, fill=%.1f%%, eot_sep=%d)\n",
           packed_pairs, is_jsonl ? "jsonl" : "txt", count, S,
           count ? (100.0 * (double)total_real_toks / ((double)count * (double)S)) : 0.0,
           BPE_EOS_ID);

    for (size_t si = 0; si < n_spans; si++) {
        if (spans[si].owned) {
            free((char*)spans[si].start);
            free((char*)spans[si].split);
        }
    }
    free(spans); free(ptoks); free(rtoks); free(clean);
    *out_in  = in_arr;
    *out_tgt = tgt_arr;
    *out_n   = count;
    return (count > 0) ? 0 : -1;
}

