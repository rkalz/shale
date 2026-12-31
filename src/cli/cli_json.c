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

int sft_jbuf_push(char** buf, size_t* len, size_t* cap, const char* s, size_t n) {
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

