#include "ui/xbox_uwp/xbox_server_internal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void xbox_srv_detect_lan_ip(char* out, size_t out_sz) {
    snprintf(out, out_sz, "0.0.0.0");
    SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s != INVALID_SOCKET) {
        struct sockaddr_in dst;
        memset(&dst, 0, sizeof(dst));
        dst.sin_family = AF_INET;
        dst.sin_port = htons(80);
        inet_pton(AF_INET, "192.0.2.1", &dst.sin_addr);
        if (connect(s, (struct sockaddr*)&dst, sizeof(dst)) == 0) {
            struct sockaddr_in name;
            int namelen = (int)sizeof(name);
            if (getsockname(s, (struct sockaddr*)&name, &namelen) == 0) {
                inet_ntop(AF_INET, &name.sin_addr, out, (socklen_t)out_sz);
            }
        }
        closesocket(s);
    }
}

void xbox_srv_send_all(SOCKET s, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        int n = send(s, data + off, (int)((len - off > 65536) ? 65536 : (len - off)), 0);
        if (n <= 0) break;
        off += (size_t)n;
    }
}

const char* xbox_srv_http_status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 409: return "Conflict";
        case 500: return "Internal Server Error";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        default:  return "Error";
    }
}

void xbox_srv_send_http_ex(SOCKET s, int code, const char* ctype,
                           const char* extra_hdr, const char* body, size_t body_len) {
    char hdr[512];
    const char* msg = xbox_srv_http_status_text(code);
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "%s"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n",
                        code, msg, ctype, body_len, extra_hdr ? extra_hdr : "");
    if (hlen > 0 && body && body_len > 0 && (size_t)hlen + body_len <= 131072u) {
        char* pkt = (char*)malloc((size_t)hlen + body_len);
        if (pkt) {
            memcpy(pkt, hdr, (size_t)hlen);
            memcpy(pkt + hlen, body, body_len);
            xbox_srv_send_all(s, pkt, (size_t)hlen + body_len);
            free(pkt);
            return;
        }
    }
    xbox_srv_send_all(s, hdr, (size_t)hlen);
    if (body && body_len > 0) xbox_srv_send_all(s, body, body_len);
}

void xbox_srv_send_http(SOCKET s, int code, const char* ctype,
                        const char* body, size_t body_len) {
    xbox_srv_send_http_ex(s, code, ctype, NULL, body, body_len);
}

void xbox_srv_send_http_parts(SOCKET s, int code, const char* ctype,
                              const char* const* parts, size_t count) {
    size_t total_len = 0;
    for (size_t i = 0; i < count; i++) total_len += strlen(parts[i]);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n",
                        code, xbox_srv_http_status_text(code), ctype, total_len);
    if (hlen > 0 && (size_t)hlen + total_len <= 131072u) {
        char* pkt = (char*)malloc((size_t)hlen + total_len);
        if (pkt) {
            size_t pos = (size_t)hlen;
            memcpy(pkt, hdr, pos);
            for (size_t i = 0; i < count; i++) {
                size_t plen = strlen(parts[i]);
                if (plen > 0) {
                    memcpy(pkt + pos, parts[i], plen);
                    pos += plen;
                }
            }
            xbox_srv_send_all(s, pkt, pos);
            free(pkt);
            return;
        }
    }
    xbox_srv_send_all(s, hdr, (size_t)hlen);
    for (size_t i = 0; i < count; i++) {
        size_t plen = strlen(parts[i]);
        if (plen > 0) xbox_srv_send_all(s, parts[i], plen);
    }
}

void xbox_srv_json_escape(const char* src, char* dst, size_t dst_sz) {
    size_t j = 0;
    for (size_t i = 0; src && src[i] && j + 6 < dst_sz; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') { dst[j++] = '\\'; dst[j++] = (char)c; }
        else if (c == '\n') { dst[j++] = '\\'; dst[j++] = 'n'; }
        else if (c == '\r') { dst[j++] = '\\'; dst[j++] = 'r'; }
        else if (c == '\t') { dst[j++] = '\\'; dst[j++] = 't'; }
        else if (c >= 32 && c < 127) { dst[j++] = (char)c; }
        else if (c >= 0x80) { dst[j++] = '?'; }
    }
    dst[j] = '\0';
}

void xbox_srv_url_decode(const char* src, char* dst, size_t dst_sz) {
    size_t j = 0;
    for (size_t i = 0; src && src[i] && j + 1 < dst_sz; i++) {
        if (src[i] == '%' && isxdigit((unsigned char)src[i + 1]) && isxdigit((unsigned char)src[i + 2])) {
            char hex[3] = { src[i + 1], src[i + 2], '\0' };
            dst[j++] = (char)strtol(hex, NULL, 16);
            i += 2;
        } else if (src[i] == '+') {
            dst[j++] = ' ';
        } else {
            dst[j++] = src[i];
        }
    }
    dst[j] = '\0';
}

int xbox_srv_query_param(const char* query, const char* key, char* out, size_t out_sz) {
    if (!query || !key) return 0;
    size_t klen = strlen(key);
    const char* p = query;
    while (*p) {
        const char* eq = strchr(p, '=');
        const char* amp = strchr(p, '&');
        if (!amp) amp = p + strlen(p);
        if (eq && eq < amp && (size_t)(eq - p) == klen && _strnicmp(p, key, klen) == 0) {
            char raw[1024];
            size_t vlen = (size_t)(amp - (eq + 1));
            if (vlen >= sizeof(raw)) vlen = sizeof(raw) - 1;
            memcpy(raw, eq + 1, vlen);
            raw[vlen] = '\0';
            xbox_srv_url_decode(raw, out, out_sz);
            return 1;
        }
        p = (*amp == '&') ? (amp + 1) : amp;
    }
    return 0;
}

void xbox_srv_sanitize_basename(const char* in, char* out, size_t out_sz) {
    const char* base = in;
    for (const char* p = in; p && *p; p++) {
        if (*p == '/' || *p == '\\') base = p + 1;
    }
    size_t j = 0;
    for (size_t i = 0; base && base[i] && j + 1 < out_sz; i++) {
        char c = base[i];
        if (c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') continue;
        out[j++] = c;
    }
    out[j] = '\0';
    if (strcmp(out, ".") == 0 || strcmp(out, "..") == 0) out[0] = '\0';
}

void xbox_srv_json_str_field(const char* json, const char* key, char* out, size_t out_sz) {
    out[0] = '\0';
    if (!json || !key) return;
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return;
    p = strchr(p + strlen(pat), ':');
    if (!p) return;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return;
    p++;
    size_t j = 0;
    while (*p && *p != '"' && j + 1 < out_sz) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[j++] = '\n';
            else if (*p == 't') out[j++] = '\t';
            else out[j++] = *p;
            p++;
        } else {
            out[j++] = *p++;
        }
    }
    out[j] = '\0';
}

int xbox_srv_json_int_field(const char* json, const char* key, int def_val) {
    if (!json || !key) return def_val;
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char* p = strstr(json, pat);
    if (!p) return def_val;
    p = strchr(p + strlen(pat), ':');
    if (!p) return def_val;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == '-' || isdigit((unsigned char)*p)) return atoi(p);
    return def_val;
}

size_t xbox_srv_append_json_float_arr(char* dst, size_t pos, size_t cap, const char* key,
                                      const float* arr, int n, int start, int mod, const char* fmt) {
    pos += (size_t)snprintf(dst + pos, cap - pos, "\"%s\":[", key);
    for (int i = 0; i < n && pos + 32 < cap; i++) {
        int idx = (mod > 0) ? ((start + i) % mod) : i;
        if (i) pos += (size_t)snprintf(dst + pos, cap - pos, ",");
        pos += (size_t)snprintf(dst + pos, cap - pos, fmt, arr[idx]);
    }
    pos += (size_t)snprintf(dst + pos, cap - pos, "],");
    return pos;
}
