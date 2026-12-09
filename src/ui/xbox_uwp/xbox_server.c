#include "ui/xbox_uwp/xbox_server.h"
#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_log.h"
#include "ui/xbox_uwp/xbox_ui.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static SOCKET        g_listen_sock = INVALID_SOCKET;
static HANDLE        g_srv_thread = NULL;
static volatile LONG g_srv_stop = 0;
static int           g_srv_port = 8080;

static void detect_lan_ip(char* out, size_t out_sz) {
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

static void send_all(SOCKET s, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        int n = send(s, data + off, (int)((len - off > 65536) ? 65536 : (len - off)), 0);
        if (n <= 0) break;
        off += (size_t)n;
    }
}

static void send_http(SOCKET s, int code, const char* ctype, const char* body, size_t body_len) {
    char hdr[512];
    const char* msg = (code == 200) ? "OK" : (code == 400 ? "Bad Request" : (code == 404 ? "Not Found" : "Conflict"));
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n",
                        code, msg, ctype, body_len);
    send_all(s, hdr, (size_t)hlen);
    if (body && body_len > 0) send_all(s, body, body_len);
}

static void json_escape(const char* src, char* dst, size_t dst_sz) {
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

static void url_decode(const char* src, char* dst, size_t dst_sz) {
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

static int query_param(const char* query, const char* key, char* out, size_t out_sz) {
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
            url_decode(raw, out, out_sz);
            return 1;
        }
        p = (*amp == '&') ? (amp + 1) : amp;
    }
    return 0;
}

static void sanitize_basename(const char* in, char* out, size_t out_sz) {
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

static void json_str_field(const char* json, const char* key, char* out, size_t out_sz) {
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

static int json_int_field(const char* json, const char* key, int def_val) {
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

static const char* g_index_html =
"<!doctype html><html><head><meta charset='utf-8'><title>Shale Xbox One S</title>"
"<style>body{background:#0e1117;color:#e6edf3;font-family:monospace;max-width:960px;margin:24px auto;padding:0 16px}"
"button,input,select{background:#161b22;color:#e6edf3;border:1px solid #2d3542;padding:8px 12px;font-family:monospace}"
"button{cursor:pointer;background:#238636;border-color:#2ea043}pre{background:#161b22;padding:12px;border:1px solid #2d3542;max-height:360px;overflow:auto}</style></head>"
"<body><h2>Shale // Xbox One S Control</h2>"
"<div id='st'>Loading...</div><p>"
"<button onclick=\"runCmd('self-test')\">Self-Test</button> "
"<button onclick=\"runCmd('bench-shapes')\">Bench Shapes</button> "
"<button onclick=\"runCmd('bench')\">Bench Model</button> "
"<button onclick=\"runCmd('verify')\">Verify Model</button> "
"<button onclick=\"runCmd('stop')\" style='background:#da3633'>Stop</button></p>"
"<p><input id='pr' style='width:65%' value='Once upon a time, there was a little '>"
"<button onclick='runGen()'>Generate</button></p>"
"<p><input type='file' id='uf'><button onclick='upFile()'>Upload to LocalFolder</button></p>"
"<pre id='logs'></pre>"
"<script>"
"async function refresh(){let s=await(await fetch('/status')).json();"
"document.getElementById('st').innerText=`Job: ${s.job} | ${s.status} | ${s.tok_s.toFixed(2)} tok/s | D3D12:${s.d3d12_hw}`;"
"document.getElementById('logs').innerText=await(await fetch('/logs')).text();}"
"async function runCmd(c){await fetch('/run',{method:'POST',body:JSON.stringify({cmd:c})});refresh();}"
"async function runGen(){await fetch('/run',{method:'POST',body:JSON.stringify({cmd:'generate',prompt:document.getElementById('pr').value})});refresh();}"
"async function upFile(){let f=document.getElementById('uf').files[0];if(!f)return;"
"await fetch('/upload?name='+encodeURIComponent(f.name),{method:'POST',body:f});alert('Uploaded '+f.name);refresh();}"
"setInterval(refresh,1500);refresh();"
"</script></body></html>";

static void handle_client(SOCKET cs) {
    char hdr[8192];
    int total = 0;
    int hdr_end = -1;
    while (total < (int)sizeof(hdr) - 1) {
        int n = recv(cs, hdr + total, (int)sizeof(hdr) - 1 - total, 0);
        if (n <= 0) break;
        total += n;
        hdr[total] = '\0';
        char* p = strstr(hdr, "\r\n\r\n");
        if (p) { hdr_end = (int)(p - hdr) + 4; break; }
    }
    if (hdr_end < 0) { closesocket(cs); return; }

    char method[16] = {0}, target[1024] = {0};
    sscanf(hdr, "%15s %1023s", method, target);
    char* qm = strchr(target, '?');
    const char* query = qm ? (qm + 1) : "";
    if (qm) *qm = '\0';

    long long content_len = 0;
    const char* clp = hdr;
    while (*clp && clp < hdr + hdr_end) {
        if (_strnicmp(clp, "Content-Length:", 15) == 0) {
            content_len = _atoi64(clp + 15);
            break;
        }
        const char* nl = strstr(clp, "\r\n");
        if (!nl) break;
        clp = nl + 2;
    }

    int already = total - hdr_end;
    if (strcmp(method, "POST") == 0 && strcmp(target, "/upload") == 0) {
        char raw_name[256] = {0}, safe_name[256] = {0};
        query_param(query, "name", raw_name, sizeof(raw_name));
        sanitize_basename(raw_name, safe_name, sizeof(safe_name));
        if (!safe_name[0]) {
            send_http(cs, 400, "application/json", "{\"error\":\"missing name\"}", 24);
            closesocket(cs);
            return;
        }
        XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
        if (!snap) {
            send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
            closesocket(cs);
            return;
        }
        xbox_runner_get_snapshot(snap);
        char dst_path[512];
        snprintf(dst_path, sizeof(dst_path), "%s\\%s", snap->hw.local_dir, safe_name);
        free(snap);
        FILE* f = fopen(dst_path, "wb");
        if (!f) {
            send_http(cs, 500, "application/json", "{\"error\":\"open failed\"}", 23);
            closesocket(cs);
            return;
        }
        if (already > 0) fwrite(hdr + hdr_end, 1, (size_t)already, f);
        long long rem = content_len - already;
        char buf[32768];
        while (rem > 0) {
            int want = (rem > (long long)sizeof(buf)) ? (int)sizeof(buf) : (int)rem;
            int n = recv(cs, buf, want, 0);
            if (n <= 0) break;
            fwrite(buf, 1, (size_t)n, f);
            rem -= n;
        }
        fclose(f);
        xbox_runner_rescan_files();
        xbox_log_printf("[LAN] Uploaded %s (%lld bytes)\n", safe_name, content_len);
        send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
        closesocket(cs);
        return;
    }

    /* Read small POST body for /run */
    char* body = NULL;
    size_t body_len = 0;
    if (content_len > 0 && content_len < 65536) {
        body = (char*)calloc((size_t)content_len + 1u, 1);
        if (already > 0) {
            size_t cp = (size_t)already < (size_t)content_len ? (size_t)already : (size_t)content_len;
            memcpy(body, hdr + hdr_end, cp);
            body_len = cp;
        }
        while (body_len < (size_t)content_len) {
            int n = recv(cs, body + body_len, (int)((size_t)content_len - body_len), 0);
            if (n <= 0) break;
            body_len += (size_t)n;
        }
        body[body_len] = '\0';
    }

    if (strcmp(target, "/") == 0) {
        send_http(cs, 200, "text/html", g_index_html, strlen(g_index_html));
    } else if (strcmp(target, "/status") == 0) {
        XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
        if (!snap) {
            send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
            free(body);
            closesocket(cs);
            return;
        }
        xbox_runner_get_snapshot(snap);
        char est[512], egpu[256], etr[2048];
        json_escape(snap->status_text, est, sizeof(est));
        json_escape(snap->hw.gpu_name, egpu, sizeof(egpu));
        size_t tlen = strlen(snap->transcript);
        const char* ttail = (tlen > 900) ? (snap->transcript + tlen - 900) : snap->transcript;
        while (*ttail && (((unsigned char)*ttail & 0xC0u) == 0x80u)) ttail++;
        json_escape(ttail, etr, sizeof(etr));
        char* resp = (char*)malloc(4096);
        int lidx = (snap->perf.hist_head + XBOX_PERF_SAMPLES - 1) % XBOX_PERF_SAMPLES;
        float cpu_pct = (snap->perf.hist_count > 0) ? snap->perf.cpu_total_pct[lidx] : 0.0f;
        float gpu_pct = (snap->perf.hist_count > 0) ? snap->perf.gpu_compute_pct[lidx] : 0.0f;
        float mem_mb  = (snap->perf.hist_count > 0) ? snap->perf.mem_used_mb[lidx] : 0.0f;
        float vram_mb = (snap->perf.hist_count > 0) ? snap->perf.gpu_vram_mb[lidx] : 0.0f;
        int rn = snprintf(resp, 4096,
                          "{\"busy\":%s,\"job\":\"%s\",\"status\":\"%s\",\"rc\":%d,"
                          "\"tok_s\":%.3f,\"sparsity\":%.4f,\"gen_tokens\":%d,"
                          "\"cpu_pct\":%.1f,\"gpu_pct\":%.1f,\"mem_used_mb\":%.1f,\"mem_limit_mb\":%u,\"gpu_vram_mb\":%.1f,"
                          "\"train_step\":%d,\"train_loss\":%.4f,"
                          "\"d3d12_hw\":%s,\"gpu\":\"%s\",\"cpu_cores\":%d,\"threads\":%d,"
                          "\"models\":%d,\"bpes\":%d,\"corpora\":%d,\"transcript\":\"%s\"}",
                          snap->busy ? "true" : "false", xbox_job_name(snap->active_job), est, snap->last_rc,
                          snap->last_tok_s, snap->last_sparsity, snap->gen_tokens,
                          cpu_pct, gpu_pct, mem_mb, snap->perf.mem_limit_mb, vram_mb,
                          snap->train_cur_step, snap->train_loss,
                          snap->hw.d3d12_hw_ok ? "true" : "false", egpu, snap->hw.cpu_cores, snap->num_threads,
                          snap->n_models, snap->n_bpes, snap->n_corpora, etr);
        send_http(cs, 200, "application/json", resp, (size_t)rn);
        free(resp);
        free(snap);
    } else if (strcmp(target, "/logs") == 0) {
        char* lbuf = (char*)malloc(65536);
        int tot = 0;
        size_t ln = xbox_log_copy_lines(lbuf, 65536, 200, &tot);
        send_http(cs, 200, "text/plain", lbuf, ln);
        free(lbuf);
    } else if (strcmp(target, "/models") == 0) {
        XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
        if (!snap) {
            send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
            free(body);
            closesocket(cs);
            return;
        }
        xbox_runner_get_snapshot(snap);
        char* resp = (char*)malloc(16384);
        size_t pos = 0;
        pos += (size_t)snprintf(resp + pos, 16384 - pos, "{\"models\":[");
        for (int i = 0; i < snap->n_models && pos + 256 < 16384; i++) {
            char en[256];
            json_escape(snap->models[i].name, en, sizeof(en));
            pos += (size_t)snprintf(resp + pos, 16384 - pos,
                                    "%s{\"name\":\"%s\",\"d_model\":%d,\"n_layers\":%d,\"vocab_size\":%d,\"quant\":\"%s\",\"bytes\":%llu}",
                                    i ? "," : "", en, snap->models[i].d_model, snap->models[i].n_layers,
                                    snap->models[i].vocab_size, snap->models[i].quant_name,
                                    (unsigned long long)snap->models[i].size_bytes);
        }
        pos += (size_t)snprintf(resp + pos, 16384 - pos, "],\"bpes\":[");
        for (int i = 0; i < snap->n_bpes && pos + 256 < 16384; i++) {
            char en[256];
            json_escape(snap->bpes[i].name, en, sizeof(en));
            pos += (size_t)snprintf(resp + pos, 16384 - pos, "%s\"%s\"", i ? "," : "", en);
        }
        pos += (size_t)snprintf(resp + pos, 16384 - pos, "]}");
        send_http(cs, 200, "application/json", resp, pos);
        free(resp);
        free(snap);
    } else if (strcmp(target, "/download") == 0) {
        char raw_name[256] = {0}, safe_name[256] = {0};
        query_param(query, "name", raw_name, sizeof(raw_name));
        sanitize_basename(raw_name, safe_name, sizeof(safe_name));
        XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
        char src_path[512] = {0};
        if (snap) {
            xbox_runner_get_snapshot(snap);
            snprintf(src_path, sizeof(src_path), "%s\\%s", snap->hw.local_dir, safe_name);
            free(snap);
        }
        FILE* f = safe_name[0] ? fopen(src_path, "rb") : NULL;
        if (!f) {
            send_http(cs, 404, "application/json", "{\"error\":\"not found\"}", 21);
        } else {
            fseek(f, 0, SEEK_END);
            long fsz = ftell(f);
            fseek(f, 0, SEEK_SET);
            char* fbuf = (fsz > 0) ? (char*)malloc((size_t)fsz) : NULL;
            if (fbuf) {
                size_t nr = fread(fbuf, 1, (size_t)fsz, f);
                send_http(cs, 200, "application/octet-stream", fbuf, nr);
                free(fbuf);
            } else {
                send_http(cs, 200, "application/octet-stream", "", 0);
            }
            fclose(f);
        }
    } else if (strcmp(target, "/fetch") == 0 && strcmp(method, "POST") == 0) {
        char url[512] = {0}, raw_name[256] = {0}, safe_name[256] = {0};
        if (body && body[0]) {
            json_str_field(body, "url", url, sizeof(url));
            json_str_field(body, "name", raw_name, sizeof(raw_name));
        }
        const char* p = (strncmp(url, "http://", 7) == 0) ? (url + 7) : NULL;
        if (!p || !p[0]) {
            send_http(cs, 400, "application/json", "{\"error\":\"invalid http:// url\"}", 31);
            free(body); closesocket(cs); return;
        }
        const char* slash = strchr(p, '/');
        char hostport[128] = {0};
        const char* path = slash ? slash : "/";
        size_t hplen = slash ? (size_t)(slash - p) : strlen(p);
        if (hplen == 0 || hplen >= sizeof(hostport)) {
            send_http(cs, 400, "application/json", "{\"error\":\"bad host\"}", 20);
            free(body); closesocket(cs); return;
        }
        memcpy(hostport, p, hplen);
        hostport[hplen] = '\0';
        char* colon = strchr(hostport, ':');
        const char* port_str = "80";
        if (colon) { *colon = '\0'; port_str = colon + 1; }
        if (!raw_name[0]) {
            const char* ls = strrchr(path, '/');
            snprintf(raw_name, sizeof(raw_name), "%s", (ls && ls[1]) ? (ls + 1) : "download.bin");
        }
        sanitize_basename(raw_name, safe_name, sizeof(safe_name));
        struct addrinfo hints = {0}, *res = NULL;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (!safe_name[0] || getaddrinfo(hostport, port_str, &hints, &res) != 0 || !res) {
            send_http(cs, 400, "application/json", "{\"error\":\"resolve failed\"}", 26);
            free(body); closesocket(cs); return;
        }
        SOCKET ds = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (ds == INVALID_SOCKET || connect(ds, res->ai_addr, (int)res->ai_addrlen) != 0) {
            if (ds != INVALID_SOCKET) closesocket(ds);
            freeaddrinfo(res);
            send_http(cs, 502, "application/json", "{\"error\":\"connect failed\"}", 26);
            free(body); closesocket(cs); return;
        }
        freeaddrinfo(res);
        char req_hdr[768];
        int rhl = snprintf(req_hdr, sizeof(req_hdr),
                           "GET %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n",
                           path, hostport, port_str);
        send_all(ds, req_hdr, (size_t)rhl);
        XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
        char dst_path[512] = {0};
        if (snap) {
            xbox_runner_get_snapshot(snap);
            snprintf(dst_path, sizeof(dst_path), "%s\\%s", snap->hw.local_dir, safe_name);
            free(snap);
        }
        FILE* f = dst_path[0] ? fopen(dst_path, "wb") : NULL;
        if (!f) {
            closesocket(ds);
            send_http(cs, 500, "application/json", "{\"error\":\"open failed\"}", 23);
            free(body); closesocket(cs); return;
        }
        char* rbuf = (char*)malloc(32768);
        size_t total_bytes = 0;
        int hdr_done = 0, hpos = 0;
        char hbuf[4096];
        for (;;) {
            int n = recv(ds, rbuf, 32768, 0);
            if (n <= 0) break;
            if (!hdr_done) {
                int cp = (n < (int)sizeof(hbuf) - 1 - hpos) ? n : ((int)sizeof(hbuf) - 1 - hpos);
                memcpy(hbuf + hpos, rbuf, (size_t)cp);
                hpos += cp;
                hbuf[hpos] = '\0';
                char* hend = strstr(hbuf, "\r\n\r\n");
                if (hend) {
                    hdr_done = 1;
                    int hlen = (int)(hend - hbuf) + 4;
                    int extra = hpos - hlen;
                    if (extra > 0) { fwrite(hbuf + hlen, 1, (size_t)extra, f); total_bytes += (size_t)extra; }
                    if (n > cp) { fwrite(rbuf + cp, 1, (size_t)(n - cp), f); total_bytes += (size_t)(n - cp); }
                }
            } else {
                fwrite(rbuf, 1, (size_t)n, f);
                total_bytes += (size_t)n;
            }
        }
        free(rbuf);
        fclose(f);
        closesocket(ds);
        xbox_runner_rescan_files();
        xbox_log_printf("[LAN] Fetched %s (%zu bytes) from %s:%s\n", safe_name, total_bytes, hostport, port_str);
        char resp[384];
        int rn = snprintf(resp, sizeof(resp), "{\"ok\":true,\"name\":\"%s\",\"bytes\":%zu}", safe_name, total_bytes);
        send_http(cs, 200, "application/json", resp, (size_t)rn);
    } else if (strcmp(target, "/run") == 0 && strcmp(method, "POST") == 0) {
        char cmd[64] = {0}, model[256] = {0}, bpe[256] = {0}, corpus[256] = {0}, prompt[XBOX_MAX_PROMPT] = {0}, backend[32] = {0};
        int threads = 0, tokens = 0;
        if (body && body[0]) {
            json_str_field(body, "cmd", cmd, sizeof(cmd));
            json_str_field(body, "model", model, sizeof(model));
            json_str_field(body, "bpe", bpe, sizeof(bpe));
            json_str_field(body, "corpus", corpus, sizeof(corpus));
            json_str_field(body, "prompt", prompt, sizeof(prompt));
            json_str_field(body, "backend", backend, sizeof(backend));
            threads = json_int_field(body, "threads", 0);
            tokens = json_int_field(body, "tokens", 0);
        }
        if (!cmd[0]) query_param(query, "cmd", cmd, sizeof(cmd));

        if (strcmp(cmd, "stop") == 0) {
            xbox_runner_request_stop();
            send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
        } else if (strcmp(cmd, "train") == 0) {
            int tsz = body ? json_int_field(body, "size", 2) : 2;
            int tsteps = body ? json_int_field(body, "steps", 200) : 200;
            int tqat = body ? json_int_field(body, "qat", 1) : 1;
            int tga = body ? json_int_field(body, "grad_accum", 1) : 1;
            int tdual = body ? json_int_field(body, "dual", 0) : 0;
            int tcpuga = body ? json_int_field(body, "cpu_ga", 0) : 0;
            if (xbox_runner_start_train_ex(corpus, bpe, tsz, tsteps, tqat, tga, tdual, tcpuga) == 0) {
                send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
            } else {
                send_http(cs, 409, "application/json", "{\"error\":\"runner busy\"}", 23);
            }
        } else {
            XboxJobType jt = XBOX_JOB_NONE;
            if (strcmp(cmd, "self-test") == 0) jt = XBOX_JOB_SELF_TEST;
            else if (strcmp(cmd, "backends") == 0) jt = XBOX_JOB_BACKENDS;
            else if (strcmp(cmd, "bench-shapes") == 0) jt = XBOX_JOB_BENCH_SHAPES;
            else if (strcmp(cmd, "bench") == 0) jt = XBOX_JOB_BENCH;
            else if (strcmp(cmd, "verify") == 0) jt = XBOX_JOB_VERIFY;
            else if (strcmp(cmd, "eval") == 0) jt = XBOX_JOB_EVAL;
            else if (strcmp(cmd, "generate") == 0) jt = XBOX_JOB_GENERATE;
            else if (strcmp(cmd, "train-check") == 0) jt = XBOX_JOB_TRAIN_CHECK;

            if (jt == XBOX_JOB_NONE) {
                send_http(cs, 400, "application/json", "{\"error\":\"unknown cmd\"}", 23);
            } else if (xbox_runner_start_job(jt, model, bpe, corpus, prompt, backend, threads, tokens) == 0) {
                send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
            } else {
                send_http(cs, 409, "application/json", "{\"error\":\"runner busy\"}", 23);
            }
        }
    } else if (strcmp(target, "/view") == 0 && (strcmp(method, "POST") == 0 || strcmp(method, "GET") == 0)) {
        char vname[64] = {0};
        if (body && body[0]) json_str_field(body, "view", vname, sizeof(vname));
        if (!vname[0]) query_param(query, "name", vname, sizeof(vname));
        if (!vname[0]) query_param(query, "view", vname, sizeof(vname));
        if (xbox_ui_set_view(vname) == 0) {
            char resp[128];
            int rn = snprintf(resp, sizeof(resp), "{\"ok\":true,\"view\":\"%s\"}", vname);
            send_http(cs, 200, "application/json", resp, (size_t)rn);
        } else {
            send_http(cs, 400, "application/json", "{\"error\":\"unknown view\"}", 24);
        }
    } else {
        send_http(cs, 404, "application/json", "{\"error\":\"not found\"}", 21);
    }

    free(body);
    closesocket(cs);
}

static DWORD WINAPI server_proc(LPVOID param) {
    (void)param;
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        xbox_log_printf("[LAN] WSAStartup failed.\n");
        return 1;
    }

    char ip[64];
    detect_lan_ip(ip, sizeof(ip));
    xbox_runner_set_lan_info(ip, g_srv_port);

    g_listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (g_listen_sock == INVALID_SOCKET) {
        xbox_log_printf("[LAN] socket() failed.\n");
        WSACleanup();
        return 1;
    }

    int opt = 1;
    setsockopt(g_listen_sock, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((u_short)g_srv_port);

    if (bind(g_listen_sock, (struct sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR ||
        listen(g_listen_sock, 8) == SOCKET_ERROR) {
        xbox_log_printf("[LAN] bind/listen on port %d failed (err=%d).\n", g_srv_port, WSAGetLastError());
        closesocket(g_listen_sock);
        g_listen_sock = INVALID_SOCKET;
        WSACleanup();
        return 1;
    }

    xbox_log_printf("[LAN] HTTP control server listening on http://%s:%d/\n", ip, g_srv_port);
    while (!InterlockedCompareExchange(&g_srv_stop, 0, 0)) {
        SOCKET cs = accept(g_listen_sock, NULL, NULL);
        if (cs == INVALID_SOCKET) break;
        handle_client(cs);
    }

    if (g_listen_sock != INVALID_SOCKET) {
        closesocket(g_listen_sock);
        g_listen_sock = INVALID_SOCKET;
    }
    WSACleanup();
    return 0;
}

void xbox_server_start(int port) {
    if (g_srv_thread) return;
    g_srv_port = (port > 0) ? port : 8080;
    g_srv_stop = 0;
    g_srv_thread = CreateThread(NULL, 0, server_proc, NULL, 0, NULL);
}

void xbox_server_stop(void) {
    if (!g_srv_thread) return;
    InterlockedExchange(&g_srv_stop, 1);
    if (g_listen_sock != INVALID_SOCKET) {
        closesocket(g_listen_sock);
        g_listen_sock = INVALID_SOCKET;
    }
    WaitForSingleObject(g_srv_thread, 2000);
    CloseHandle(g_srv_thread);
    g_srv_thread = NULL;
}
