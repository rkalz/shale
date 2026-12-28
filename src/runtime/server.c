#include "runtime/server.h"

#ifdef SIL_HAVE_SERVER

#include "backends/backend.h"
#include "core/bpe.h"
#include "core/platform.h"
#include "runtime/rag.h"
#include "runtime/grammar.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
typedef SOCKET SrvSock;
#define SRV_INVALID_SOCK INVALID_SOCKET
#define srv_close(s) closesocket(s)
#else
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
typedef int SrvSock;
#define SRV_INVALID_SOCK (-1)
#define srv_close(s) close(s)
#endif

#include <ctype.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SRV_MAX_BODY      (4u * 1024u * 1024u)
#define SRV_MAX_HDR       (64u * 1024u)
#define SRV_MAX_STOPS     8
#define SRV_MAX_STOP_LEN  128
#define SRV_MAX_CHOICES   8
#define SRV_MAX_MESSAGES  128

static volatile sig_atomic_t g_srv_stop = 0;

static void srv_on_signal(int sig) {
    (void)sig;
    g_srv_stop = 1;
}

/* ---------------- Dynamic byte buffer ---------------- */

typedef struct {
    char*  data;
    size_t len;
    size_t cap;
} SrvBuf;

static void sbuf_init(SrvBuf* b) {
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

static void sbuf_free(SrvBuf* b) {
    free(b->data);
    b->data = NULL;
    b->len  = 0;
    b->cap  = 0;
}

static void sbuf_clear(SrvBuf* b) {
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

static int sbuf_reserve(SrvBuf* b, size_t need) {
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

static int sbuf_append(SrvBuf* b, const char* s, size_t n) {
    if (sbuf_reserve(b, b->len + n) != 0) return -1;
    if (n > 0) memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

static int sbuf_puts(SrvBuf* b, const char* s) {
    return sbuf_append(b, s, strlen(s));
}

static int sbuf_putc(SrvBuf* b, char c) {
    return sbuf_append(b, &c, 1u);
}

static int sbuf_append_json_esc(SrvBuf* b, const char* s, size_t n) {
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

static int sbuf_append_json_str(SrvBuf* b, const char* s, size_t n) {
    if (sbuf_putc(b, '"') != 0) return -1;
    if (sbuf_append_json_esc(b, s, n) != 0) return -1;
    return sbuf_putc(b, '"');
}

/* ---------------- Socket I/O ---------------- */

static int srv_send_all(SrvSock s, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > 65536u) chunk = 65536u;
#ifdef _WIN32
        int n = send(s, data + off, (int)chunk, 0);
#else
        ssize_t n = send(s, data + off, chunk, 0);
#endif
        if (n <= 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

static const char* srv_status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default:  return "Error";
    }
}

static void srv_send_http(SrvSock s, int code, const char* ctype, const char* body, size_t body_len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                        "Connection: close\r\n\r\n",
                        code, srv_status_text(code), ctype, body_len);
    if (hlen > 0) (void)srv_send_all(s, hdr, (size_t)hlen);
    if (body && body_len > 0) (void)srv_send_all(s, body, body_len);
}

static void srv_send_error(SrvSock s, int code, const char* msg) {
    SrvBuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"error\":{\"message\":");
    sbuf_append_json_str(&b, msg, strlen(msg));
    sbuf_puts(&b, ",\"type\":\"invalid_request_error\"}}");
    srv_send_http(s, code, "application/json", b.data ? b.data : "{}", b.len);
    sbuf_free(&b);
}

static int srv_send_sse_headers(SrvSock s) {
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return srv_send_all(s, hdr, sizeof(hdr) - 1u);
}

static int srv_send_sse_data(SrvSock s, const char* json, size_t len) {
    if (srv_send_all(s, "data: ", 6u) != 0) return -1;
    if (srv_send_all(s, json, len) != 0) return -1;
    return srv_send_all(s, "\n\n", 2u);
}

static int srv_ascii_ncasecmp(const char* a, const char* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int ca = tolower((unsigned char)a[i]);
        int cb = tolower((unsigned char)b[i]);
        if (ca != cb) return ca - cb;
    }
    return 0;
}

/* Reads one HTTP/1.1 request (headers + Content-Length body up to SRV_MAX_BODY). */
static int srv_read_request(SrvSock s, char* method, size_t method_cap,
                            char* path, size_t path_cap,
                            SrvBuf* body, int* out_too_large) {
    *out_too_large = 0;
    sbuf_clear(body);
    SrvBuf raw;
    sbuf_init(&raw);

    char tmp[8192];
    size_t hdr_end = 0;
    int found_hdr = 0;
    while (!found_hdr) {
        if (raw.len >= SRV_MAX_HDR) {
            sbuf_free(&raw);
            *out_too_large = 1;
            return -1;
        }
#ifdef _WIN32
        int nr = recv(s, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t nr = recv(s, tmp, sizeof(tmp), 0);
#endif
        if (nr <= 0) {
            sbuf_free(&raw);
            return -1;
        }
        if (sbuf_append(&raw, tmp, (size_t)nr) != 0) {
            sbuf_free(&raw);
            return -1;
        }
        const char* p = strstr(raw.data, "\r\n\r\n");
        if (p) {
            hdr_end = (size_t)(p - raw.data) + 4u;
            found_hdr = 1;
        }
    }

    const char* line_end = strstr(raw.data, "\r\n");
    if (!line_end) {
        sbuf_free(&raw);
        return -1;
    }
    const char* sp1 = (const char*)memchr(raw.data, ' ', (size_t)(line_end - raw.data));
    if (!sp1) { sbuf_free(&raw); return -1; }
    size_t mlen = (size_t)(sp1 - raw.data);
    if (mlen >= method_cap) mlen = method_cap - 1u;
    memcpy(method, raw.data, mlen);
    method[mlen] = '\0';

    const char* p0 = sp1 + 1;
    const char* sp2 = (const char*)memchr(p0, ' ', (size_t)(line_end - p0));
    if (!sp2) { sbuf_free(&raw); return -1; }
    size_t plen = (size_t)(sp2 - p0);
    const char* qmark = (const char*)memchr(p0, '?', plen);
    if (qmark) plen = (size_t)(qmark - p0);
    if (plen >= path_cap) plen = path_cap - 1u;
    memcpy(path, p0, plen);
    path[plen] = '\0';

    size_t content_len = 0;
    const char* h = line_end + 2;
    while (h < raw.data + hdr_end - 2) {
        const char* hend = strstr(h, "\r\n");
        if (!hend) break;
        size_t hlen = (size_t)(hend - h);
        if (hlen >= 15u && srv_ascii_ncasecmp(h, "content-length:", 15u) == 0) {
            const char* v = h + 15;
            while (v < hend && (*v == ' ' || *v == '\t')) v++;
            unsigned long long cl = strtoull(v, NULL, 10);
            if (cl > SRV_MAX_BODY) {
                sbuf_free(&raw);
                *out_too_large = 1;
                return -1;
            }
            content_len = (size_t)cl;
        }
        h = hend + 2;
    }

    size_t have_body = raw.len - hdr_end;
    if (have_body > 0) {
        size_t take = (content_len > 0 && have_body > content_len) ? content_len : have_body;
        if (sbuf_append(body, raw.data + hdr_end, take) != 0) {
            sbuf_free(&raw);
            return -1;
        }
    }
    sbuf_free(&raw);

    while (body->len < content_len) {
        size_t rem = content_len - body->len;
        if (rem > sizeof(tmp)) rem = sizeof(tmp);
#ifdef _WIN32
        int nr = recv(s, tmp, (int)rem, 0);
#else
        ssize_t nr = recv(s, tmp, rem, 0);
#endif
        if (nr <= 0) return -1;
        if (sbuf_append(body, tmp, (size_t)nr) != 0) return -1;
    }
    return 0;
}

/* ---------------- Strict minimal JSON parser ---------------- */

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

typedef struct {
    char* role;
    char* content;
} SrvMsg;

typedef struct {
    SrvBuf   prompt;
    SrvMsg   msgs[SRV_MAX_MESSAGES];
    int      n_msgs;
    int      max_tokens;
    float    temp;
    float    top_p;
    float    min_p;
    float    rep_pen;
    int      no_rep_n;
    int      n;
    char     stops[SRV_MAX_STOPS][SRV_MAX_STOP_LEN];
    int      n_stops;
    uint32_t seed;
    int      has_seed;
    int      stream;
    int      use_rag;
    int      rag_k;
    SilGrammarMode grammar;
} SrvReq;

static void srv_req_init(SrvReq* r, int is_chat, int default_rag_k) {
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

static void srv_req_free(SrvReq* r) {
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

static void srv_add_stop(SrvReq* r, const char* s, size_t n) {
    if (!s || n == 0 || r->n_stops >= SRV_MAX_STOPS) return;
    if (n >= SRV_MAX_STOP_LEN) n = SRV_MAX_STOP_LEN - 1u;
    for (int i = 0; i < r->n_stops; i++) {
        if (strlen(r->stops[i]) == n && memcmp(r->stops[i], s, n) == 0) return;
    }
    memcpy(r->stops[r->n_stops], s, n);
    r->stops[r->n_stops][n] = '\0';
    r->n_stops++;
}

static int json_parse_request(const char* body, SrvReq* r) {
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

/* ---------------- Sampling (mirrors main.c without token-0 bypass) ---------------- */

typedef struct {
    int32_t id;
    float   p;
} SrvCand;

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
    for (int i = 0; i < req->n_stops; i++) {
        size_t sl = strlen(req->stops[i]);
        if (sl > mx) mx = sl;
    }
    return mx;
}

/* ---------------- Chat formatting ---------------- */

static int srv_format_chat_prompt(const SilBpe* bpe, SilRagIndex* rag, SrvReq* req, SrvBuf* out) {
    sbuf_clear(out);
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

    int use_rag_now = (req->use_rag && rag && last_user >= 0);
    if (use_rag_now) {
        char rdoc[4096];
        int nr = sil_rag_query(rag, req->msgs[last_user].content, req->rag_k, rdoc, sizeof(rdoc));
        if (nr > 0) {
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
        srv_add_stop(req, "<|endoftext|>", 13u);
    }
    sbuf_free(&sys_buf);
    sbuf_free(&rag_user);
    return 0;
}

/* ---------------- Persistent Server State ---------------- */

typedef struct {
    SilModel*           m;
    SilBpe*             bpe;
    SilEngine*          eng;
    SilRagIndex*        rag;
    char                model_id[256];
    const char*         kv_name;
    int32_t             V;
    int32_t             max_seq;
    int32_t*            kv_toks;
    int32_t             kv_len;
    int32_t*            ptoks;
    int32_t*            history;
    float*              logits;
    float*              first_logits;
    float*              work_logits;
    float*              probs;
    SrvCand*            cands;
    unsigned long long  requests;
    unsigned long long  kv_hits;
    unsigned long long  kv_misses;
} SrvState;

static int32_t srv_common_prefix(const int32_t* a, int32_t na, const int32_t* b, int32_t nb) {
    int32_t lim = (na < nb) ? na : nb;
    int32_t i = 0;
    while (i < lim && a[i] == b[i]) i++;
    return i;
}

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

static void srv_handle_completion(SrvState* st, SrvSock cs, int is_chat, const SrvReq* req_in) {
    SrvReq req = *req_in;
    SrvBuf prompt_buf;
    sbuf_init(&prompt_buf);
    if (is_chat) {
        if (req.n_msgs == 0) {
            sbuf_free(&prompt_buf);
            srv_send_error(cs, 400, "Missing or empty 'messages' array");
            return;
        }
        srv_format_chat_prompt(st->bpe, st->rag, &req, &prompt_buf);
    } else {
        if (req.prompt.len == 0) {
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

    /* Automatic in-memory LCP KV prefix cache */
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
    double prefill_ms = (sil_now_sec() - t_pf0) * 1000.0;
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

    int can_burst_batch = (req.n > 1 && !req.stream &&
                           req.grammar == SIL_GRAMMAR_NONE &&
                           sil_engine_can_burst_batch(st->eng) &&
                           fabsf(req.rep_pen - 1.0f) < 1e-6f &&
                           req.no_rep_n == 0 &&
                           (req.temp <= 1e-5f || req.min_p > 0.0f || req.top_p >= 0.999f));

    double t_dec0 = sil_now_sec();
    int total_gen_toks = 0;
    size_t max_sl = srv_max_stop_len(&req);

    if (req.stream) {
        if (srv_send_sse_headers(cs) != 0) {
            for (int c = 0; c < req.n; c++) sbuf_free(&outs[c]);
            sbuf_free(&prompt_buf);
            return;
        }
    }

    if (can_burst_batch) {
        int B = req.n;
        int32_t b_tok[SRV_MAX_CHOICES];
        int b_stopped[SRV_MAX_CHOICES];
        for (int s = 0; s < B; s++) {
            b_tok[s] = st->ptoks[n_pre];
            b_stopped[s] = 0;
        }
        uint32_t grp_rng = base_seed;
        int32_t pos = n_pre;
        for (int step = 0; step < max_gen && pos < st->max_seq - 1; ) {
            int any_active = 0;
            for (int s = 0; s < B; s++) if (!b_stopped[s]) { any_active = 1; break; }
            if (!any_active) break;
            int chunk = max_gen - step;
            if (chunk > 32) chunk = 32;
            if (pos + chunk > st->max_seq - 1) chunk = st->max_seq - 1 - pos;
            if (chunk <= 0) break;
            grp_rng ^= grp_rng << 13; grp_rng ^= grp_rng >> 17; grp_rng ^= grp_rng << 5;
            int32_t btoks[32 * SRV_MAX_CHOICES];
            if (sil_engine_forward_burst_batch(st->eng, b_tok, pos, B, chunk,
                                               (step == 0) ? 1 : 0,
                                               req.temp, req.min_p, grp_rng, btoks) != 0) {
                can_burst_batch = 0;
                break;
            }
            for (int bi = 0; bi < chunk; bi++) {
                for (int s = 0; s < B; s++) {
                    if (b_stopped[s]) continue;
                    int32_t next = btoks[bi * B + s];
                    gen_counts[s]++;
                    total_gen_toks++;
                    if (bpe_is_stop(st->bpe, next)) {
                        b_stopped[s] = 1;
                        reasons[s] = "stop";
                        continue;
                    }
                    int32_t piece_len = 0;
                    const char* piece = bpe_decode_token(st->bpe, next, &piece_len);
                    if (piece && piece_len > 0) {
                        sbuf_append(&outs[s], piece, (size_t)piece_len);
                        int matched = 0;
                        size_t cut = srv_find_stop(outs[s].data, outs[s].len, &req, &matched);
                        if (matched) {
                            outs[s].len = cut;
                            outs[s].data[cut] = '\0';
                            b_stopped[s] = 1;
                            reasons[s] = "stop";
                        }
                    }
                }
            }
            for (int s = 0; s < B; s++) b_tok[s] = btoks[(chunk - 1) * B + s];
            pos += chunk;
            step += chunk;
        }
        if (!can_burst_batch) {
            /* Reset outputs and re-establish prefix before general fallback */
            for (int s = 0; s < B; s++) {
                sbuf_clear(&outs[s]);
                reasons[s] = "length";
                gen_counts[s] = 0;
            }
            total_gen_toks = 0;
            sil_engine_reset_kv(st->eng);
            if (n_pre > 0) sil_engine_prefill(st->eng, st->ptoks, n_pre, 0);
            st->kv_len = n_pre;
        }
    }

    if (!can_burst_batch) {
        /* Cache first-token logits once when n > 1 (or step == 0 for n == 1) */
        sil_engine_forward_token(st->eng, st->ptoks[n_pre], n_pre, st->first_logits);
        st->kv_toks[n_pre] = st->ptoks[n_pre];
        st->kv_len = n_pre + 1;

        for (int c = 0; c < req.n; c++) {
            uint32_t rng = base_seed ^ ((uint32_t)c * 40503u + 0x9e3779b9u);
            if (rng == 0u) rng = 1u;
            int hist_len = 0;
            int32_t keep_p = (plen < st->max_seq) ? plen : st->max_seq;
            memcpy(st->history, st->ptoks, (size_t)keep_p * sizeof(int32_t));
            hist_len = keep_p;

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
             "\"prefill_ms\":%.3f,\"decode_ms\":%.3f,\"tok_per_sec\":%.2f,\"backend\":\"%s\"}}",
             plen, total_gen_toks, plen + total_gen_toks,
             prefilled_toks, lcp, prefill_ms, decode_ms, tok_s, sil_engine_name(st->eng));
    sbuf_puts(&resp, tail);

    srv_send_http(cs, 200, "application/json", resp.data ? resp.data : "{}", resp.len);
    sbuf_free(&resp);
    for (int c = 0; c < req.n; c++) sbuf_free(&outs[c]);
    sbuf_free(&prompt_buf);
}

static void srv_handle_health(SrvState* st, SrvSock cs) {
    char buf[512];
    int n = snprintf(buf, sizeof(buf),
                     "{\"status\":\"ok\",\"model\":\"%s\",\"backend\":\"%s\",\"kv\":\"%s\","
                     "\"ctx\":%d,\"kv_cache_tokens\":%d,\"kv_cache_hits\":%llu,"
                     "\"kv_cache_misses\":%llu,\"requests\":%llu,\"rag_loaded\":%s}",
                     st->model_id, sil_engine_name(st->eng), st->kv_name,
                     st->max_seq, st->kv_len, st->kv_hits, st->kv_misses,
                     st->requests, st->rag ? "true" : "false");
    srv_send_http(cs, 200, "application/json", buf, (size_t)(n > 0 ? n : 0));
}

static void srv_handle_models(SrvState* st, SrvSock cs) {
    SrvBuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    sbuf_append_json_str(&b, st->model_id, strlen(st->model_id));
    sbuf_puts(&b, ",\"object\":\"model\",\"owned_by\":\"shale\"}]}");
    srv_send_http(cs, 200, "application/json", b.data ? b.data : "{}", b.len);
    sbuf_free(&b);
}

static const char* srv_kv_name(SilKvType kv) {
    if (kv == SIL_KV_FP16) return "fp16";
    if (kv == SIL_KV_INT8) return "int8";
    return "fp32";
}

static const char* srv_basename(const char* p) {
    const char* s1 = strrchr(p, '/');
    const char* s2 = strrchr(p, '\\');
    const char* b = (s1 && s2) ? ((s1 > s2) ? s1 + 1 : s2 + 1) : (s1 ? s1 + 1 : (s2 ? s2 + 1 : p));
    return (b && b[0]) ? b : p;
}

int sil_serve_run(const SilServeConfig* cfg) {
    if (!cfg || !cfg->model_path || !cfg->bpe_path) return 1;

    SilModel* m = sil_model_load(cfg->model_path);
    SilBpe* bpe = bpe_load(cfg->bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[SERVE] Failed to load model or BPE.\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (cfg->ctx_override >= 64 && cfg->ctx_override <= 8192) {
        m->cfg.max_seq_len = cfg->ctx_override;
    }
    const char* be = (cfg->backend && cfg->backend[0]) ? cfg->backend : "avx2_vnni";
    int nt = (cfg->threads > 0) ? cfg->threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, cfg->fast_int8, cfg->kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "[SERVE] Failed to create backend '%s'.\n", be);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    SilRagIndex* rag = NULL;
    if (cfg->rag_path && cfg->rag_path[0]) {
        rag = sil_rag_load(cfg->rag_path);
        if (!rag) {
            fprintf(stderr, "[SERVE] Failed to load RAG pack '%s'.\n", cfg->rag_path);
            sil_engine_free(eng);
            bpe_free(bpe);
            sil_model_free(m);
            return 1;
        }
    }

    SrvState st;
    memset(&st, 0, sizeof(st));
    st.m       = m;
    st.bpe     = bpe;
    st.eng     = eng;
    st.rag     = rag;
    st.kv_name = srv_kv_name(cfg->kv_type);
    st.V       = m->cfg.vocab_size;
    st.max_seq = m->cfg.max_seq_len;
    const char* mid = (cfg->model_id && cfg->model_id[0]) ? cfg->model_id : srv_basename(cfg->model_path);
    snprintf(st.model_id, sizeof(st.model_id), "%s", mid);

    st.kv_toks      = (int32_t*)calloc((size_t)(st.max_seq + 64), sizeof(int32_t));
    st.ptoks        = (int32_t*)malloc((size_t)(st.max_seq + 512) * sizeof(int32_t));
    st.history      = (int32_t*)malloc((size_t)(st.max_seq + 512) * sizeof(int32_t));
    st.logits       = (float*)malloc((size_t)st.V * sizeof(float));
    st.first_logits = (float*)malloc((size_t)st.V * sizeof(float));
    st.work_logits  = (float*)malloc((size_t)st.V * sizeof(float));
    st.probs        = (float*)malloc((size_t)st.V * sizeof(float));
    st.cands        = (SrvCand*)malloc((size_t)st.V * sizeof(SrvCand));
    if (!st.kv_toks || !st.ptoks || !st.history || !st.logits ||
        !st.first_logits || !st.work_logits || !st.probs || !st.cands) {
        fprintf(stderr, "[SERVE] Out of memory allocating server buffers.\n");
        free(st.kv_toks); free(st.ptoks); free(st.history);
        free(st.logits); free(st.first_logits); free(st.work_logits);
        free(st.probs); free(st.cands);
        if (rag) sil_rag_free(rag);
        sil_engine_free(eng);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[SERVE] WSAStartup failed.\n");
        return 1;
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    g_srv_stop = 0;
    signal(SIGINT, srv_on_signal);
#ifdef SIGTERM
    signal(SIGTERM, srv_on_signal);
#endif

    SrvSock ls = socket(AF_INET, SOCK_STREAM, 0);
    if (ls == SRV_INVALID_SOCK) {
        fprintf(stderr, "[SERVE] socket() failed.\n");
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof(one));

    const char* host = (cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1";
    int port = (cfg->port > 0) ? cfg->port : 8080;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (bind(ls, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "[SERVE] bind(%s:%d) failed.\n", host, port);
        srv_close(ls);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }
    if (listen(ls, 16) != 0) {
        fprintf(stderr, "[SERVE] listen() failed.\n");
        srv_close(ls);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    printf("[SHALE-SERVE] Listening on http://%s:%d | model=%s | backend=%s | kv=%s | ctx=%d | rag=%d\n",
           host, port, st.model_id, sil_engine_name(eng), st.kv_name, st.max_seq,
           rag ? sil_rag_doc_count(rag) : 0);
    fflush(stdout);

    SrvBuf body;
    sbuf_init(&body);
    while (!g_srv_stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(ls, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 250000;
        int sr = select((int)ls + 1, &rfds, NULL, NULL, &tv);
        if (sr <= 0) continue;

        struct sockaddr_in caddr;
        socklen_t clen = (socklen_t)sizeof(caddr);
        SrvSock cs = accept(ls, (struct sockaddr*)&caddr, &clen);
        if (cs == SRV_INVALID_SOCK) continue;

        char method[16], path[256];
        int too_large = 0;
        if (srv_read_request(cs, method, sizeof(method), path, sizeof(path), &body, &too_large) != 0) {
            if (too_large) srv_send_error(cs, 413, "Request body exceeds 4 MB limit");
            srv_close(cs);
            continue;
        }
        if (strcmp(method, "OPTIONS") == 0) {
            srv_send_http(cs, 204, "text/plain", "", 0u);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
            srv_handle_health(&st, cs);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
            srv_handle_models(&st, cs);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/completions") == 0) {
            SrvReq req;
            srv_req_init(&req, 0, cfg->rag_k);
            if (!body.data || json_parse_request(body.data, &req) != 0) {
                srv_send_error(cs, 400, "Invalid JSON body");
            } else {
                srv_handle_completion(&st, cs, 0, &req);
            }
            srv_req_free(&req);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
            SrvReq req;
            srv_req_init(&req, 1, cfg->rag_k);
            if (!body.data || json_parse_request(body.data, &req) != 0) {
                srv_send_error(cs, 400, "Invalid JSON body");
            } else {
                srv_handle_completion(&st, cs, 1, &req);
            }
            srv_req_free(&req);
        } else {
            srv_send_error(cs, 404, "Not found");
        }
        srv_close(cs);
    }

    sbuf_free(&body);
    srv_close(ls);
#ifdef _WIN32
    WSACleanup();
#endif
    free(st.kv_toks); free(st.ptoks); free(st.history);
    free(st.logits); free(st.first_logits); free(st.work_logits);
    free(st.probs); free(st.cands);
    if (rag) sil_rag_free(rag);
    sil_engine_free(eng);
    bpe_free(bpe);
    sil_model_free(m);
    printf("[SHALE-SERVE] Stopped cleanly.\n");
    return 0;
}

#else
#include <stdio.h>
int sil_serve_run(const SilServeConfig* cfg) {
    (void)cfg;
    fprintf(stderr, "[SERVE] Built without SIL_HAVE_SERVER.\n");
    return 1;
}
#endif
