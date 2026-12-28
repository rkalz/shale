#include "ui/xbox_uwp/xbox_server_internal.h"
#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_log.h"
#include "core/platform.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void xbox_srv_handle_upload(SOCKET cs, const char* query, const char* hdr,
                            int hdr_end, int total, long long content_len) {
    char raw_name[256] = {0}, safe_name[256] = {0};
    xbox_srv_query_param(query, "name", raw_name, sizeof(raw_name));
    xbox_srv_sanitize_basename(raw_name, safe_name, sizeof(safe_name));
    if (!safe_name[0]) {
        xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"missing name\"}", 24);
        return;
    }
    XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
    if (!snap) {
        xbox_srv_send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
        return;
    }
    xbox_runner_get_snapshot(snap);
    char dst_path[512], tmp_path[560];
    snprintf(dst_path, sizeof(dst_path), "%s\\%s", snap->hw.local_dir, safe_name);
    snprintf(tmp_path, sizeof(tmp_path), "%s\\.%s.part.%lu", snap->hw.local_dir, safe_name, (unsigned long)GetCurrentThreadId());
    free(snap);
    {
        DWORD up_rtv = 30000;
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, (const char*)&up_rtv, sizeof(up_rtv));
    }
    char* buf = (char*)malloc(65536);
    FILE* f = buf ? fopen(tmp_path, "wb") : NULL;
    if (!f) {
        free(buf);
        xbox_srv_send_http(cs, 500, "application/json", "{\"error\":\"open failed\"}", 23);
        return;
    }
    int already = total - hdr_end;
    double up_t0 = sil_now_sec();
    int io_slot = xbox_runner_io_begin("UPLOAD", safe_name, "LAN Client", (content_len > 0) ? (uint64_t)content_len : 0);
    uint64_t up_done = 0;
    if (already > 0) {
        size_t wr = (content_len > 0 && (long long)already > content_len) ? (size_t)content_len : (size_t)already;
        if (wr > 0) {
            fwrite(hdr + hdr_end, 1, wr, f);
            up_done += (uint64_t)wr;
            xbox_telemetry_add_net_bytes((uint64_t)wr);
        }
    }
    long long rem = (content_len > (long long)up_done) ? (content_len - (long long)up_done) : 0;
    while (rem > 0) {
        int want = (rem > 65536) ? 65536 : (int)rem;
        int n = recv(cs, buf, want, 0);
        if (n <= 0) break;
        fwrite(buf, 1, (size_t)n, f);
        rem -= n;
        up_done += (uint64_t)n;
        xbox_telemetry_add_net_bytes((uint64_t)n);
        if ((up_done & 0x3FFFFu) < 65536u) {
            double el = sil_now_sec() - up_t0;
            xbox_runner_io_progress(io_slot, up_done, (el > 1e-6) ? ((double)up_done / (1024.0 * 1024.0) / el) : 0.0);
        }
    }
    free(buf);
    int ok = (rem == 0 && !ferror(f)) ? 1 : 0;
    fclose(f);
    if (ok) {
        xbox_srv_lock_replace();
        if (sil_atomic_replace_file(tmp_path, dst_path) != 0) ok = 0;
        xbox_srv_unlock_replace();
    }
    if (!ok) remove(tmp_path);
    {
        double el = sil_now_sec() - up_t0;
        double mbs = (el > 1e-6) ? ((double)up_done / (1024.0 * 1024.0) / el) : 0.0;
        xbox_runner_io_progress(io_slot, up_done, mbs);
        xbox_runner_io_end(io_slot, up_done, ok);
    }
    if (ok) {
        xbox_runner_rescan_files();
        xbox_log_printf("[LAN] Uploaded %s (%llu bytes)\n", safe_name, (unsigned long long)up_done);
        char resp[384];
        int rn = snprintf(resp, sizeof(resp), "{\"ok\":true,\"name\":\"%s\",\"bytes\":%llu}", safe_name, (unsigned long long)up_done);
        xbox_srv_send_http(cs, 200, "application/json", resp, (size_t)rn);
    } else {
        xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"upload incomplete\"}", 29);
    }
}

void xbox_srv_handle_lan_catalog(SOCKET cs, const char* query) {
    char url[512] = {0};
    xbox_srv_query_param(query, "url", url, sizeof(url));
    const char* p = (strncmp(url, "http://", 7) == 0) ? (url + 7) : NULL;
    if (!p || !p[0]) {
        xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"invalid http:// url\"}", 31);
        return;
    }
    const char* slash = strchr(p, '/');
    char hostport[128] = {0};
    const char* path = slash ? slash : "/";
    size_t hplen = slash ? (size_t)(slash - p) : strlen(p);
    if (hplen == 0 || hplen >= sizeof(hostport)) {
        xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"bad host\"}", 20);
        return;
    }
    memcpy(hostport, p, hplen);
    hostport[hplen] = '\0';
    char* colon = strchr(hostport, ':');
    const char* port_str = "80";
    if (colon) { *colon = '\0'; port_str = colon + 1; }
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(hostport, port_str, &hints, &res) != 0 || !res) {
        xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"resolve failed\"}", 26);
        return;
    }
    SOCKET ds = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    DWORD dtv = 5000;
    if (ds != INVALID_SOCKET) {
        setsockopt(ds, SOL_SOCKET, SO_RCVTIMEO, (const char*)&dtv, sizeof(dtv));
        setsockopt(ds, SOL_SOCKET, SO_SNDTIMEO, (const char*)&dtv, sizeof(dtv));
    }
    if (ds == INVALID_SOCKET || connect(ds, res->ai_addr, (int)res->ai_addrlen) != 0) {
        if (ds != INVALID_SOCKET) closesocket(ds);
        freeaddrinfo(res);
        xbox_srv_send_http(cs, 502, "application/json", "{\"error\":\"connect failed\"}", 26);
        return;
    }
    freeaddrinfo(res);
    char req_hdr[768];
    int rhl = snprintf(req_hdr, sizeof(req_hdr),
                       "GET %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n",
                       path, hostport, port_str);
    xbox_srv_send_all(ds, req_hdr, (size_t)rhl);
    char* raw = (char*)malloc(65536);
    size_t rpos = 0;
    if (raw) {
        while (rpos + 1 < 65536) {
            int n = recv(ds, raw + rpos, (int)(65535 - rpos), 0);
            if (n <= 0) break;
            rpos += (size_t)n;
        }
        raw[rpos] = '\0';
    }
    closesocket(ds);
    char* resp = (char*)malloc(65536);
    if (!raw || !resp) {
        free(raw); free(resp);
        xbox_srv_send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
        return;
    }
    char* hend = strstr(raw, "\r\n\r\n");
    char* text = hend ? (hend + 4) : raw;
    size_t out_pos = (size_t)snprintf(resp, 65536, "{\"ok\":true,\"urls\":[");
    int first = 1;
    char* line = text;
    while (line && *line && out_pos + 600 < 65536) {
        char* nl = strpbrk(line, "\r\n");
        if (nl) *nl = '\0';
        while (*line == ' ' || *line == '\t') line++;
        if (strncmp(line, "http://", 7) == 0) {
            char eu[512];
            xbox_srv_json_escape(line, eu, sizeof(eu));
            out_pos += (size_t)snprintf(resp + out_pos, 65536 - out_pos, "%s\"%s\"", first ? "" : ",", eu);
            first = 0;
        }
        if (!nl) break;
        line = nl + 1;
        while (*line == '\r' || *line == '\n') line++;
    }
    out_pos += (size_t)snprintf(resp + out_pos, 65536 - out_pos, "]}");
    xbox_srv_send_http(cs, 200, "application/json", resp, out_pos);
    free(raw);
    free(resp);
}

void xbox_srv_handle_download(SOCKET cs, const char* query) {
    char raw_name[256] = {0}, safe_name[256] = {0};
    xbox_srv_query_param(query, "name", raw_name, sizeof(raw_name));
    xbox_srv_sanitize_basename(raw_name, safe_name, sizeof(safe_name));
    XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
    char src_path[512] = {0};
    if (snap) {
        xbox_runner_get_snapshot(snap);
        snprintf(src_path, sizeof(src_path), "%s\\%s", snap->hw.local_dir, safe_name);
        free(snap);
    }
    FILE* f = safe_name[0] ? fopen(src_path, "rb") : NULL;
    if (!f) {
        xbox_srv_send_http(cs, 404, "application/json", "{\"error\":\"not found\"}", 21);
    } else {
        fseek(f, 0, SEEK_END);
        long fsz = ftell(f);
        fseek(f, 0, SEEK_SET);
        char* fbuf = (fsz > 0) ? (char*)malloc((size_t)fsz) : NULL;
        if (fbuf) {
            size_t nr = fread(fbuf, 1, (size_t)fsz, f);
            xbox_srv_send_http(cs, 200, "application/octet-stream", fbuf, nr);
            free(fbuf);
        } else {
            xbox_srv_send_http(cs, 200, "application/octet-stream", "", 0);
        }
        fclose(f);
    }
}

void xbox_srv_handle_cso(SOCKET cs, const char* query) {
    char raw_name[256] = {0}, safe_name[256] = {0};
    xbox_srv_query_param(query, "name", raw_name, sizeof(raw_name));
    xbox_srv_sanitize_basename(raw_name, safe_name, sizeof(safe_name));
    XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
    char cso_dir[540] = {0};
    if (snap) {
        xbox_runner_get_snapshot(snap);
        snprintf(cso_dir, sizeof(cso_dir), "%s\\dxbc_cache", snap->hw.local_dir);
        free(snap);
    }
    if (safe_name[0] && cso_dir[0]) {
        char src_path[560];
        snprintf(src_path, sizeof(src_path), "%s\\%s", cso_dir, safe_name);
        FILE* f = fopen(src_path, "rb");
        if (!f) {
            xbox_srv_send_http(cs, 404, "application/json", "{\"error\":\"not found\"}", 21);
        } else {
            fseek(f, 0, SEEK_END);
            long fsz = ftell(f);
            fseek(f, 0, SEEK_SET);
            char* fbuf = (fsz > 0) ? (char*)malloc((size_t)fsz) : NULL;
            if (fbuf) {
                size_t nr = fread(fbuf, 1, (size_t)fsz, f);
                xbox_srv_send_http(cs, 200, "application/octet-stream", fbuf, nr);
                free(fbuf);
            } else {
                xbox_srv_send_http(cs, 200, "application/octet-stream", "", 0);
            }
            fclose(f);
        }
    } else if (cso_dir[0]) {
        char pat[560];
        snprintf(pat, sizeof(pat), "%s\\*.cso", cso_dir);
        WIN32_FIND_DATAA fd;
        HANDLE hf = FindFirstFileA(pat, &fd);
        const size_t resp_cap = 262144;
        char* resp = (char*)malloc(resp_cap);
        if (!resp) {
            if (hf != INVALID_HANDLE_VALUE) FindClose(hf);
            xbox_srv_send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
        } else {
            size_t pos = 0;
            pos += (size_t)snprintf(resp + pos, resp_cap - pos, "{\"files\":[");
            int first = 1;
            if (hf != INVALID_HANDLE_VALUE) {
                do {
                    if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                        char en[256];
                        xbox_srv_json_escape(fd.cFileName, en, sizeof(en));
                        if (pos + 260 < resp_cap) {
                            pos += (size_t)snprintf(resp + pos, resp_cap - pos, "%s\"%s\"", first ? "" : ",", en);
                            first = 0;
                        }
                    }
                } while (FindNextFileA(hf, &fd));
                FindClose(hf);
            }
            pos += (size_t)snprintf(resp + pos, resp_cap - pos, "]}");
            xbox_srv_send_http(cs, 200, "application/json", resp, pos);
            free(resp);
        }
    } else {
        xbox_srv_send_http(cs, 500, "application/json", "{\"error\":\"no local_dir\"}", 24);
    }
}

void xbox_srv_handle_fetch(SOCKET cs, const char* body) {
    char url[512] = {0}, raw_name[256] = {0}, safe_name[256] = {0};
    if (body && body[0]) {
        xbox_srv_json_str_field(body, "url", url, sizeof(url));
        xbox_srv_json_str_field(body, "name", raw_name, sizeof(raw_name));
    }
    const char* p = (strncmp(url, "http://", 7) == 0) ? (url + 7) : NULL;
    if (!p || !p[0]) {
        xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"invalid http:// url\"}", 31);
        return;
    }
    const char* slash = strchr(p, '/');
    char hostport[128] = {0};
    const char* path = slash ? slash : "/";
    size_t hplen = slash ? (size_t)(slash - p) : strlen(p);
    if (hplen == 0 || hplen >= sizeof(hostport)) {
        xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"bad host\"}", 20);
        return;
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
    xbox_srv_sanitize_basename(raw_name, safe_name, sizeof(safe_name));
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (!safe_name[0] || getaddrinfo(hostport, port_str, &hints, &res) != 0 || !res) {
        xbox_srv_send_http(cs, 400, "application/json", "{\"error\":\"resolve failed\"}", 26);
        return;
    }
    SOCKET ds = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    {
        DWORD dtv = 30000;
        if (ds != INVALID_SOCKET) {
            setsockopt(ds, SOL_SOCKET, SO_RCVTIMEO, (const char*)&dtv, sizeof(dtv));
            setsockopt(ds, SOL_SOCKET, SO_SNDTIMEO, (const char*)&dtv, sizeof(dtv));
        }
    }
    if (ds == INVALID_SOCKET || connect(ds, res->ai_addr, (int)res->ai_addrlen) != 0) {
        if (ds != INVALID_SOCKET) closesocket(ds);
        freeaddrinfo(res);
        xbox_srv_send_http(cs, 502, "application/json", "{\"error\":\"connect failed\"}", 26);
        return;
    }
    freeaddrinfo(res);
    char req_hdr[768];
    int rhl = snprintf(req_hdr, sizeof(req_hdr),
                       "GET %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n",
                       path, hostport, port_str);
    xbox_srv_send_all(ds, req_hdr, (size_t)rhl);
    XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
    char dst_path[512] = {0}, tmp_path[560] = {0};
    if (snap) {
        xbox_runner_get_snapshot(snap);
        snprintf(dst_path, sizeof(dst_path), "%s\\%s", snap->hw.local_dir, safe_name);
        snprintf(tmp_path, sizeof(tmp_path), "%s\\.%s.part.%lu", snap->hw.local_dir, safe_name, (unsigned long)GetCurrentThreadId());
        free(snap);
    }
    char* rbuf = (char*)malloc(65536);
    FILE* f = (tmp_path[0] && rbuf) ? fopen(tmp_path, "wb") : NULL;
    if (!f) {
        free(rbuf);
        closesocket(ds);
        xbox_srv_send_http(cs, 500, "application/json", "{\"error\":\"open failed\"}", 23);
        return;
    }
    size_t total_bytes = 0, last_prog = 0;
    int hdr_done = 0, hpos = 0, io_slot = -1;
    uint64_t fetch_total = 0;
    double ft0 = sil_now_sec();
    char hbuf[4096];
    for (;;) {
        int n = recv(ds, rbuf, 65536, 0);
        if (n <= 0) break;
        if (!hdr_done) {
            int cp = (n < (int)sizeof(hbuf) - 1 - hpos) ? n : ((int)sizeof(hbuf) - 1 - hpos);
            memcpy(hbuf + hpos, rbuf, (size_t)cp);
            hpos += cp;
            hbuf[hpos] = '\0';
            char* hend = strstr(hbuf, "\r\n\r\n");
            if (hend) {
                hdr_done = 1;
                const char* hp = hbuf;
                while (hp < hend) {
                    if (_strnicmp(hp, "Content-Length:", 15) == 0) {
                        fetch_total = (uint64_t)_strtoui64(hp + 15, NULL, 10);
                        break;
                    }
                    const char* nl = strstr(hp, "\r\n");
                    if (!nl) break;
                    hp = nl + 2;
                }
                io_slot = xbox_runner_io_begin("FETCH", safe_name, hostport, fetch_total);
                int hlen = (int)(hend - hbuf) + 4;
                int extra = hpos - hlen;
                if (extra > 0) { fwrite(hbuf + hlen, 1, (size_t)extra, f); total_bytes += (size_t)extra; xbox_telemetry_add_net_bytes((uint64_t)extra); }
                if (n > cp) { fwrite(rbuf + cp, 1, (size_t)(n - cp), f); total_bytes += (size_t)(n - cp); xbox_telemetry_add_net_bytes((uint64_t)(n - cp)); }
            }
        } else {
            fwrite(rbuf, 1, (size_t)n, f);
            total_bytes += (size_t)n;
            xbox_telemetry_add_net_bytes((uint64_t)n);
            if (total_bytes - last_prog >= 262144u) {
                last_prog = total_bytes;
                double el = sil_now_sec() - ft0;
                xbox_runner_io_progress(io_slot, (uint64_t)total_bytes, (el > 1e-6) ? ((double)total_bytes / (1024.0 * 1024.0) / el) : 0.0);
            }
        }
    }
    free(rbuf);
    int ok = (hdr_done && total_bytes > 0 && (fetch_total == 0 || (uint64_t)total_bytes >= fetch_total) && !ferror(f)) ? 1 : 0;
    fclose(f);
    closesocket(ds);
    if (!hdr_done) io_slot = xbox_runner_io_begin("FETCH", safe_name, hostport, 0);
    if (ok) {
        xbox_srv_lock_replace();
        if (sil_atomic_replace_file(tmp_path, dst_path) != 0) ok = 0;
        xbox_srv_unlock_replace();
    }
    if (!ok) remove(tmp_path);
    {
        double el = sil_now_sec() - ft0;
        double mbs = (el > 1e-6) ? ((double)total_bytes / (1024.0 * 1024.0) / el) : 0.0;
        xbox_runner_io_progress(io_slot, (uint64_t)total_bytes, mbs);
        xbox_runner_io_end(io_slot, (uint64_t)total_bytes, ok);
    }
    if (ok) {
        xbox_runner_rescan_files();
        xbox_log_printf("[LAN] Fetched %s (%zu bytes) from %s:%s\n", safe_name, total_bytes, hostport, port_str);
        char resp[384];
        int rn = snprintf(resp, sizeof(resp), "{\"ok\":true,\"name\":\"%s\",\"bytes\":%zu}", safe_name, total_bytes);
        xbox_srv_send_http(cs, 200, "application/json", resp, (size_t)rn);
    } else {
        xbox_srv_send_http(cs, 502, "application/json", "{\"error\":\"fetch incomplete\"}", 28);
    }
}
