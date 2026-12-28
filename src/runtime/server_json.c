#include "runtime/server_internal.h"

#ifdef SIL_HAVE_SERVER

void sbuf_init(SrvBuf* b) {
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

void sbuf_free(SrvBuf* b) {
    free(b->data);
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

void sbuf_clear(SrvBuf* b) {
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

int sbuf_reserve(SrvBuf* b, size_t need) {
    if (need + 1u <= b->cap) return 0;
    size_t nc = b->cap ? b->cap : 256u;
    while (nc < need + 1u) {
        if (nc > (size_t)64u * 1024u * 1024u) return -1;
        nc *= 2u;
    }
    char* nd = (char*)realloc(b->data, nc);
    if (!nd) return -1;
    b->data = nd;
    b->cap  = nc;
    return 0;
}

int sbuf_append(SrvBuf* b, const char* s, size_t n) {
    if (sbuf_reserve(b, b->len + n) != 0) return -1;
    if (n > 0) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

int sbuf_puts(SrvBuf* b, const char* s) {
    return sbuf_append(b, s, strlen(s));
}

int sbuf_putc(SrvBuf* b, char c) {
    return sbuf_append(b, &c, 1u);
}

int sbuf_append_json_esc(SrvBuf* b, const char* s, size_t n) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  if (sbuf_append(b, "\\\"", 2u) != 0) return -1; i++; break;
            case '\\': if (sbuf_append(b, "\\\\", 2u) != 0) return -1; i++; break;
            case '\b': if (sbuf_append(b, "\\b", 2u) != 0) return -1; i++; break;
            case '\f': if (sbuf_append(b, "\\f", 2u) != 0) return -1; i++; break;
            case '\n': if (sbuf_append(b, "\\n", 2u) != 0) return -1; i++; break;
            case '\r': if (sbuf_append(b, "\\r", 2u) != 0) return -1; i++; break;
            case '\t': if (sbuf_append(b, "\\t", 2u) != 0) return -1; i++; break;
            default:
                if (c < 0x20u) {
                    char esc[6] = { '\\', 'u', '0', '0', hex[(c >> 4) & 0xFu], hex[c & 0xFu] };
                    if (sbuf_append(b, esc, 6u) != 0) return -1;
                    i++;
                } else if (c < 0x80u) {
                    if (sbuf_putc(b, (char)c) != 0) return -1;
                    i++;
                } else if ((c & 0xE0u) == 0xC0u && i + 1u < n &&
                           ((unsigned char)s[i + 1u] & 0xC0u) == 0x80u && c >= 0xC2u) {
                    if (sbuf_append(b, s + i, 2u) != 0) return -1;
                    i += 2u;
                } else if ((c & 0xF0u) == 0xE0u && i + 2u < n &&
                           ((unsigned char)s[i + 1u] & 0xC0u) == 0x80u &&
                           ((unsigned char)s[i + 2u] & 0xC0u) == 0x80u) {
                    if (sbuf_append(b, s + i, 3u) != 0) return -1;
                    i += 3u;
                } else if ((c & 0xF8u) == 0xF0u && i + 3u < n && c <= 0xF4u &&
                           ((unsigned char)s[i + 1u] & 0xC0u) == 0x80u &&
                           ((unsigned char)s[i + 2u] & 0xC0u) == 0x80u &&
                           ((unsigned char)s[i + 3u] & 0xC0u) == 0x80u) {
                    if (sbuf_append(b, s + i, 4u) != 0) return -1;
                    i += 4u;
                } else {
                    /* Invalid/lone UTF-8 byte (e.g. byte-level BPE piece): emit U+FFFD */
                    if (sbuf_append(b, "\xEF\xBF\xBD", 3u) != 0) return -1;
                    i++;
                }
                break;
        }
    }
    return 0;
}

int sbuf_append_json_str(SrvBuf* b, const char* s, size_t n) {
    if (sbuf_putc(b, '"') != 0) return -1;
    if (sbuf_append_json_esc(b, s, n) != 0) return -1;
    return sbuf_putc(b, '"');
}

/* ---------------- Socket I/O ---------------- */


static const char* json_ws(const char* p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static int json_hex4(const char* p, uint32_t* out) {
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

static int json_append_utf8(SrvBuf* out, uint32_t cp) {
    char buf[4];
    if (cp <= 0x7Fu) {
        buf[0] = (char)cp;
        return sbuf_append(out, buf, 1u);
    } else if (cp <= 0x7FFu) {
        buf[0] = (char)(0xC0u | (cp >> 6));
        buf[1] = (char)(0x80u | (cp & 0x3Fu));
        return sbuf_append(out, buf, 2u);
    } else if (cp <= 0xFFFFu) {
        buf[0] = (char)(0xE0u | (cp >> 12));
        buf[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[2] = (char)(0x80u | (cp & 0x3Fu));
        return sbuf_append(out, buf, 3u);
    } else if (cp <= 0x10FFFFu) {
        buf[0] = (char)(0xF0u | (cp >> 18));
        buf[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        buf[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[3] = (char)(0x80u | (cp & 0x3Fu));
        return sbuf_append(out, buf, 4u);
    }
    return sbuf_putc(out, '?');
}

static const char* json_parse_string(const char* p, SrvBuf* out) {
    p = json_ws(p);
    if (*p != '"') return NULL;
    p++;
    if (out) sbuf_clear(out);
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            if (!*p) return NULL;
            char ch = *p++;
            if (ch == 'u') {
                uint32_t cp = 0;
                if (json_hex4(p, &cp) != 0) return NULL;
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p[0] == '\\' && p[1] == 'u') {
                    uint32_t lo = 0;
                    if (json_hex4(p + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (out && json_append_utf8(out, cp) != 0) return NULL;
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
                if (out && sbuf_putc(out, u) != 0) return NULL;
            }
        } else {
            if (out && sbuf_putc(out, *p) != 0) return NULL;
            p++;
        }
    }
    if (*p != '"') return NULL;
    return p + 1;
}

static const char* json_skip_value(const char* p) {
    p = json_ws(p);
    if (*p == '"') return json_parse_string(p, NULL);
    if (*p == '{' || *p == '[') {
        char close_ch = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') {
                p = json_parse_string(p, NULL);
                if (!p) return NULL;
                continue;
            }
            if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') {
                depth--;
                if (depth == 0 && *p != close_ch) return NULL;
            }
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


void srv_req_init(SrvReq* r, int is_chat, int default_rag_k) {
    memset(r, 0, sizeof(*r));
    sbuf_init(&r->prompt);
    r->max_tokens = 256;
    r->temp       = is_chat ? 0.7f : 0.0f;
    r->top_p      = 1.0f;
    r->min_p      = is_chat ? 0.05f : 0.0f;
    r->rep_pen    = 1.0f;
    r->no_rep_n   = 0;
    r->n          = 1;
    r->rag_k      = default_rag_k > 0 ? default_rag_k : 1;
}

void srv_req_free(SrvReq* r) {
    sbuf_free(&r->prompt);
    for (int i = 0; i < r->n_msgs; i++) {
        free(r->msgs[i].role);
        free(r->msgs[i].content);
    }
    r->n_msgs = 0;
}

static const char* json_parse_messages(const char* p, SrvReq* r) {
    p = json_ws(p);
    if (*p != '[') return NULL;
    p++;
    SrvBuf key, val;
    sbuf_init(&key);
    sbuf_init(&val);
    while (*p) {
        p = json_ws(p);
        if (*p == ']') { p++; break; }
        if (*p != '{') { p = NULL; break; }
        p++;
        char* role = NULL;
        char* content = NULL;
        while (*p) {
            p = json_ws(p);
            if (*p == '}') { p++; break; }
            p = json_parse_string(p, &key);
            if (!p) break;
            p = json_ws(p);
            if (*p != ':') { p = NULL; break; }
            p++;
            p = json_ws(p);
            if (key.data && strcmp(key.data, "role") == 0 && *p == '"') {
                p = json_parse_string(p, &val);
                if (!p) break;
                free(role);
                role = (char*)malloc(val.len + 1u);
                if (role) memcpy(role, val.data ? val.data : "", val.len + 1u);
            } else if (key.data && strcmp(key.data, "content") == 0 && *p == '"') {
                p = json_parse_string(p, &val);
                if (!p) break;
                free(content);
                content = (char*)malloc(val.len + 1u);
                if (content) memcpy(content, val.data ? val.data : "", val.len + 1u);
            } else {
                p = json_skip_value(p);
                if (!p) break;
            }
            p = json_ws(p);
            if (*p == ',') p++;
        }
        if (!p) { free(role); free(content); break; }
        if (role && content && r->n_msgs < SRV_MAX_MESSAGES) {
            r->msgs[r->n_msgs].role    = role;
            r->msgs[r->n_msgs].content = content;
            r->n_msgs++;
        } else {
            free(role);
            free(content);
        }
        p = json_ws(p);
        if (*p == ',') p++;
    }
    sbuf_free(&key);
    sbuf_free(&val);
    return p;
}

void srv_add_stop(SrvReq* r, const char* s, size_t n) {
    if (!s || n == 0 || r->n_stops >= SRV_MAX_STOPS) return;
    if (n >= SRV_MAX_STOP_LEN) n = SRV_MAX_STOP_LEN - 1u;
    for (int i = 0; i < r->n_stops; i++) {
        if (strlen(r->stops[i]) == n && memcmp(r->stops[i], s, n) == 0) return;
    }
    memcpy(r->stops[r->n_stops], s, n);
    r->stops[r->n_stops][n] = '\0';
    r->n_stops++;
}

int json_parse_request(const char* body, SrvReq* r) {
    const char* p = json_ws(body);
    if (*p != '{') return -1;
    p++;
    SrvBuf key, str;
    sbuf_init(&key);
    sbuf_init(&str);
    while (*p) {
        p = json_ws(p);
        if (*p == '}') { p++; break; }
        p = json_parse_string(p, &key);
        if (!p) { sbuf_free(&key); sbuf_free(&str); return -1; }
        p = json_ws(p);
        if (*p != ':') { sbuf_free(&key); sbuf_free(&str); return -1; }
        p++;
        p = json_ws(p);
        const char* k = key.data ? key.data : "";

        if (strcmp(k, "prompt") == 0 && *p == '"') {
            p = json_parse_string(p, &r->prompt);
        } else if (strcmp(k, "messages") == 0 && *p == '[') {
            p = json_parse_messages(p, r);
        } else if (strcmp(k, "stop") == 0) {
            if (*p == '"') {
                p = json_parse_string(p, &str);
                if (p && str.data) srv_add_stop(r, str.data, str.len);
            } else if (*p == '[') {
                p++;
                while (*p) {
                    p = json_ws(p);
                    if (*p == ']') { p++; break; }
                    if (*p == '"') {
                        p = json_parse_string(p, &str);
                        if (!p) break;
                        if (str.data) srv_add_stop(r, str.data, str.len);
                    } else {
                        p = json_skip_value(p);
                        if (!p) break;
                    }
                    p = json_ws(p);
                    if (*p == ',') p++;
                }
            } else {
                p = json_skip_value(p);
            }
        } else if (strcmp(k, "max_tokens") == 0 || strcmp(k, "max_completion_tokens") == 0) {
            char* end = NULL;
            double v = strtod(p, &end);
            if (!end || end == p) { p = NULL; break; }
            int mv = (int)v;
            if (mv < 1) mv = 1;
            if (mv > 4096) mv = 4096;
            r->max_tokens = mv;
            p = end;
        } else if (strcmp(k, "temperature") == 0) {
            char* end = NULL;
            double v = strtod(p, &end);
            if (!end || end == p) { p = NULL; break; }
            r->temp = (float)(v < 0.0 ? 0.0 : (v > 2.0 ? 2.0 : v));
            p = end;
        } else if (strcmp(k, "top_p") == 0) {
            char* end = NULL;
            double v = strtod(p, &end);
            if (!end || end == p) { p = NULL; break; }
            r->top_p = (float)(v < 0.05 ? 0.05 : (v > 1.0 ? 1.0 : v));
            p = end;
        } else if (strcmp(k, "min_p") == 0) {
            char* end = NULL;
            double v = strtod(p, &end);
            if (!end || end == p) { p = NULL; break; }
            r->min_p = (float)(v < 0.0 ? 0.0 : (v > 0.99 ? 0.99 : v));
            p = end;
        } else if (strcmp(k, "repeat_penalty") == 0) {
            char* end = NULL;
            double v = strtod(p, &end);
            if (!end || end == p) { p = NULL; break; }
            r->rep_pen = (float)(v < 1.0 ? 1.0 : (v > 2.0 ? 2.0 : v));
            p = end;
        } else if (strcmp(k, "no_repeat_ngram") == 0) {
            char* end = NULL;
            double v = strtod(p, &end);
            if (!end || end == p) { p = NULL; break; }
            r->no_rep_n = (int)v;
            if (r->no_rep_n < 0) r->no_rep_n = 0;
            if (r->no_rep_n > 8) r->no_rep_n = 8;
            p = end;
        } else if (strcmp(k, "n") == 0) {
            char* end = NULL;
            double v = strtod(p, &end);
            if (!end || end == p) { p = NULL; break; }
            int nv = (int)v;
            if (nv < 1) nv = 1;
            if (nv > SRV_MAX_CHOICES) nv = SRV_MAX_CHOICES;
            r->n = nv;
            p = end;
        } else if (strcmp(k, "seed") == 0) {
            if (strncmp(p, "null", 4) == 0) {
                p += 4;
            } else {
                char* end = NULL;
                unsigned long long sv = strtoull(p, &end, 10);
                if (!end || end == p) { p = NULL; break; }
                r->seed = (uint32_t)sv;
                r->has_seed = 1;
                p = end;
            }
        } else if (strcmp(k, "stream") == 0) {
            if (strncmp(p, "true", 4) == 0) { r->stream = 1; p += 4; }
            else if (strncmp(p, "false", 5) == 0) { r->stream = 0; p += 5; }
            else { p = json_skip_value(p); }
        } else if (strcmp(k, "use_rag") == 0) {
            if (strncmp(p, "true", 4) == 0) { r->use_rag = 1; p += 4; }
            else if (strncmp(p, "false", 5) == 0) { r->use_rag = 0; p += 5; }
            else { p = json_skip_value(p); }
        } else if (strcmp(k, "rag_k") == 0) {
            char* end = NULL;
            double v = strtod(p, &end);
            if (!end || end == p) { p = NULL; break; }
            int rk = (int)v;
            if (rk < 1) rk = 1;
            if (rk > 8) rk = 8;
            r->rag_k = rk;
            p = end;
        } else if (strcmp(k, "grammar") == 0 && *p == '"') {
            p = json_parse_string(p, &str);
            if (p && str.data) r->grammar = sil_grammar_parse_mode(str.data);
        } else if (strcmp(k, "response_format") == 0 && *p == '{') {
            p++;
            SrvBuf rfk, rfv;
            sbuf_init(&rfk);
            sbuf_init(&rfv);
            while (*p) {
                p = json_ws(p);
                if (*p == '}') { p++; break; }
                p = json_parse_string(p, &rfk);
                if (!p) break;
                p = json_ws(p);
                if (*p != ':') { p = NULL; break; }
                p++;
                p = json_ws(p);
                if (rfk.data && strcmp(rfk.data, "type") == 0 && *p == '"') {
                    p = json_parse_string(p, &rfv);
                    if (p && rfv.data && strcmp(rfv.data, "json_object") == 0) {
                        r->grammar = SIL_GRAMMAR_JSON;
                    }
                } else {
                    p = json_skip_value(p);
                }
                if (!p) break;
                p = json_ws(p);
                if (*p == ',') p++;
            }
            sbuf_free(&rfk);
            sbuf_free(&rfv);
        } else {
            p = json_skip_value(p);
        }
        if (!p) { sbuf_free(&key); sbuf_free(&str); return -1; }
        p = json_ws(p);
        if (*p == ',') p++;
    }
    sbuf_free(&key);
    sbuf_free(&str);
    return p ? 0 : -1;
}

#endif /* SIL_HAVE_SERVER */
