#include "ui/xbox_uwp/xbox_server.h"
#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_log.h"
#include "ui/xbox_uwp/xbox_ui.h"
#include "core/platform.h"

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

#define XBOX_MAX_HTTP_CLIENTS 32

static SOCKET           g_listen_sock = INVALID_SOCKET;
static HANDLE           g_srv_thread = NULL;
static volatile LONG    g_srv_stop = 0;
static volatile LONG    g_active_clients = 0;
static int              g_srv_port = 8080;
static CRITICAL_SECTION g_replace_cs;
static int              g_replace_cs_inited = 0;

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

static const char* http_status_text(int code) {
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

static void send_http_ex(SOCKET s, int code, const char* ctype, const char* extra_hdr, const char* body, size_t body_len) {
    char hdr[512];
    const char* msg = http_status_text(code);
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
            send_all(s, pkt, (size_t)hlen + body_len);
            free(pkt);
            return;
        }
    }
    send_all(s, hdr, (size_t)hlen);
    if (body && body_len > 0) send_all(s, body, body_len);
}

static void send_http(SOCKET s, int code, const char* ctype, const char* body, size_t body_len) {
    send_http_ex(s, code, ctype, NULL, body, body_len);
}

static void send_http_parts(SOCKET s, int code, const char* ctype, const char* const* parts, size_t count) {
    size_t total_len = 0;
    for (size_t i = 0; i < count; i++) total_len += strlen(parts[i]);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n",
                        code, http_status_text(code), ctype, total_len);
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
            send_all(s, pkt, pos);
            free(pkt);
            return;
        }
    }
    send_all(s, hdr, (size_t)hlen);
    for (size_t i = 0; i < count; i++) {
        size_t plen = strlen(parts[i]);
        if (plen > 0) send_all(s, parts[i], plen);
    }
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

static const char* const g_index_parts[] = {
"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
"<title>Shale // Xbox One S</title><style>"
"*{box-sizing:border-box}html,body{height:100%;margin:0;overflow:hidden}body{display:flex;flex-direction:column;background:#0e1117;color:#e6edf3;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}"
"@media(max-width:960px){html,body{height:auto;overflow:auto}.wrap{grid-template-columns:1fr;flex:none;height:auto}.tm{min-height:560px}}"
".top{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;padding:10px 14px;background:#161b22;border-bottom:1px solid #2d3542;flex-shrink:0}"
".brand{font-size:15px;font-weight:700;color:#58a6ff}.sub{color:#8b949e;font-size:12px}"
".tabs,.views{display:flex;flex-wrap:wrap;gap:6px;align-items:center}"
"button,input,select{background:#1c232d;color:#e6edf3;border:1px solid #30363d;border-radius:4px;padding:6px 10px;font-family:inherit;font-size:12px}"
"button{cursor:pointer}button:hover{border-color:#58a6ff}button.act{background:#1f6feb;border-color:#388bfd;color:#fff}"
"button.go{background:#238636;border-color:#2ea043}button.stop{background:#da3633;border-color:#f85149}"
".wrap{width:100%;flex:1;min-height:0;padding:10px 12px;display:grid;grid-template-columns:minmax(520px,1.35fr) minmax(380px,1fr);gap:10px}"
"@media(max-width:960px){.wrap{grid-template-columns:1fr;flex:none;height:auto}}"
".tm{display:grid;grid-template-columns:215px 1fr;gap:10px;background:#161b22;border:1px solid #2d3542;border-radius:6px;padding:10px;min-height:0;overflow:hidden}"
"@media(max-width:760px){.tm{grid-template-columns:1fr}}"
".right-col{display:flex;flex-direction:column;gap:8px;min-height:0}"
".cards{display:flex;flex-direction:column;gap:6px;min-height:0;height:100%}"
".card{flex:1;max-height:84px;min-height:52px;display:flex;align-items:center;justify-content:space-between;gap:6px;padding:7px 9px;background:#0e1117;border:1px solid #2d3542;border-radius:5px;cursor:pointer}"
".card.sel{border-color:#58a6ff;background:#132032}.card-t{font-weight:700;font-size:12px}.card-s{font-size:11px;color:#8b949e}"
".sys-box{flex:1;min-height:110px;background:#0e1117;border:1px solid #2d3542;border-radius:5px;padding:8px 9px;display:flex;flex-direction:column;gap:4px;overflow-y:auto;font-size:11px}"
".sys-h{font-weight:700;color:#8b949e;font-size:10px;text-transform:uppercase;letter-spacing:.4px;margin-bottom:2px}"
".sys-r{display:flex;justify-content:space-between;gap:6px;border-bottom:1px solid #161b22;padding-bottom:3px}.sys-k{color:#8b949e}.sys-v{color:#e6edf3;font-weight:600;text-align:right}"
".spark{width:64px;height:32px;flex-shrink:0}"
".det{display:flex;flex-direction:column;gap:8px;min-width:0;min-height:0;height:100%}"
".det-hdr{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;flex-shrink:0}"
".det-title{font-size:15px;font-weight:700}.det-sub{color:#8b949e;font-size:12px}"
".cv-wrap{position:relative;flex:1.25;min-height:140px;background:#0b0f14;border:1px solid #2d3542;border-radius:4px;overflow:hidden}"
".main-cv{position:absolute;inset:0;width:100%;height:100%;display:block}"
".cores{flex:1;min-height:130px;display:grid;grid-template-columns:repeat(3,1fr);grid-template-rows:repeat(2,1fr);gap:6px}"
"@media(max-width:720px){.cores{grid-template-columns:repeat(2,1fr);grid-template-rows:repeat(3,1fr)}}"
".core-box{background:#0b0f14;border:1px solid #2d3542;border-radius:4px;padding:5px 7px;display:flex;flex-direction:column;min-height:0}"
".core-lbl{display:flex;justify-content:space-between;font-size:11px;color:#8b949e;margin-bottom:3px;flex-shrink:0}"
".core-cv-wrap{position:relative;flex:1;min-height:36px}"
".core-cv{position:absolute;inset:0;width:100%;height:100%;display:block}"
".stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:6px;flex-shrink:0}"
".stat{background:#0e1117;border:1px solid #2d3542;border-radius:4px;padding:6px 8px}"
".stat-k{font-size:11px;color:#8b949e}.stat-v{font-size:13px;font-weight:700;margin-top:2px}"
".panel{background:#161b22;border:1px solid #2d3542;border-radius:6px;padding:9px 11px;display:flex;flex-direction:column;gap:7px}"
".log-panel{flex:1;min-height:0}"
".bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;justify-content:space-between}"
".row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}"
"pre#logs{margin:0;background:#0b0f14;border:1px solid #2d3542;border-radius:4px;padding:9px;flex:1;min-height:220px;overflow-y:auto;white-space:pre-wrap;word-break:break-word;font-size:12px;line-height:1.38;color:#c9d1d9}"
".ctabs{display:flex;flex-wrap:wrap;gap:5px;border-bottom:1px solid #2d3542;padding-bottom:6px}"
".ctab{padding:4px 9px;font-size:11px;background:#0e1117}.ctab.act{background:#1f6feb;border-color:#388bfd;color:#fff}"
".chat-box{background:#0b0f14;border:1px solid #2d3542;border-radius:4px;padding:6px 8px;max-height:76px;overflow-y:auto;font-size:11px;color:#c9d1d9;white-space:pre-wrap}"
".lan-list{max-height:110px;overflow-y:auto;display:flex;flex-direction:column;gap:4px;background:#0b0f14;border:1px solid #2d3542;border-radius:4px;padding:6px}"
".lan-it{display:flex;justify-content:space-between;align-items:center;gap:6px;font-size:11px;border-bottom:1px solid #161b22;padding-bottom:3px}"
".hide{display:none!important}"
".disc-ov{position:fixed;inset:0;z-index:9999;background:rgba(13,17,23,.86);backdrop-filter:blur(4px);display:flex;align-items:center;justify-content:center;padding:16px}"
".disc-box{width:min(420px,100%);background:#161b22;border:1px solid #30363d;border-radius:8px;padding:20px 22px;text-align:center;box-shadow:0 12px 32px rgba(0,0,0,.55)}"
".disc-spin{width:34px;height:34px;margin:0 auto 12px;border:3px solid #30363d;border-top-color:#58a6ff;border-radius:50%;animation:dspin .9s linear infinite}"
".disc-spin.ok{border-color:#3fb950;border-top-color:#3fb950;animation:none}"
"@keyframes dspin{to{transform:rotate(360deg)}}"
".disc-t{font-size:15px;font-weight:700;color:#e6edf3;margin-bottom:6px}"
".disc-m{font-size:12px;color:#8b949e;line-height:1.45;margin-bottom:10px}"
".disc-s{font-size:11px;color:#58a6ff;margin-bottom:14px}"
"</style></head><body>",
"<div class='disc-ov hide' id='discOv' role='dialog' aria-live='polite'>"
"<div class='disc-box'>"
"<div class='disc-spin' id='discSpin'></div>"
"<div class='disc-t' id='discTitle'>Disconnected from Xbox One S</div>"
"<div class='disc-m' id='discMsg'>Waiting for the Shale Xbox app to come back online. This page will refresh automatically once reconnected.</div>"
"<div class='disc-s' id='discStat'>Reconnecting...</div>"
"<div class='row' style='justify-content:center'>"
"<button class='act' onclick='retryNow()'>Retry Now</button>"
"<button onclick='location.reload()'>Reload Page</button>"
"</div></div></div>",

"<div class='top'><div><div class='brand'>Shale // Xbox One S Control</div>"
"<div class='sub' id='st'>Connecting to Xbox...</div></div>"
"<div class='tabs'>"
"<button id='m_split' class='act' onclick=\"setMode('split')\">Split (TM + Logs)</button>"
"<button id='m_tm' onclick=\"setMode('tm')\">Task Manager</button>"
"<button id='m_logs' onclick=\"setMode('logs')\">Controls & Logs</button>"
"<span style='color:#30363d'>|</span><span class='sub'>TV:</span>"
"<button onclick=\"setTv('logs')\">Logs</button>"
"<button onclick=\"setTv('performance')\">Perf</button>"
"<button onclick=\"setTv('dashboard')\">Dash</button>"
"<button onclick=\"setTv('chat')\">Chat</button>"
"<button onclick=\"setTv('train')\">Train</button>"
"<button onclick=\"setTv('io')\">I/O</button>"
"</div></div>"
"<div class='wrap' id='wrap'>"
"<div class='tm' id='tmPanel'>"
"<div class='cards' id='cards'>"
"<div class='card sel' id='c_cpu' onclick=\"selMetric('cpu')\"><div><div class='card-t'>CPU</div><div class='card-s' id='cs_cpu'>0%</div></div><canvas class='spark' id='sp_cpu'></canvas></div>"
"<div class='card' id='c_mem' onclick=\"selMetric('mem')\"><div><div class='card-t'>Memory &amp; DDR3 BW</div><div class='card-s' id='cs_mem'>0 MB</div></div><canvas class='spark' id='sp_mem'></canvas></div>"
"<div class='card' id='c_gpu' onclick=\"selMetric('gpu')\"><div><div class='card-t'>GPU (GCN 1.1)</div><div class='card-s' id='cs_gpu'>0%</div></div><canvas class='spark' id='sp_gpu'></canvas></div>"
"<div class='card' id='c_net' onclick=\"selMetric('net')\"><div><div class='card-t'>Network (LAN)</div><div class='card-s' id='cs_net'>0 MB/s</div></div><canvas class='spark' id='sp_net'></canvas></div>"
"<div class='card' id='c_eng' onclick=\"selMetric('eng')\"><div><div class='card-t'>Shale Engine</div><div class='card-s' id='cs_eng'>Idle</div></div><canvas class='spark' id='sp_eng'></canvas></div>"
"<div class='sys-box' id='sysBox'></div>"
"</div>"
"<div class='det'>"
"<div class='det-hdr'><div class='det-title' id='dt_t'>CPU</div><div class='det-sub' id='dt_s'>AMD Jaguar 6C @ 1.75 GHz</div></div>"
"<div class='cv-wrap'><canvas class='main-cv' id='mainCv'></canvas></div>"
"<div class='cores' id='coresGrid'></div>"
"<div class='stats' id='statsGrid'></div>"
"</div></div>",

"<div class='right-col' id='rightCol'>"
"<div class='panel' id='ctrlPanel'>"
"<div class='bar'><div class='ctabs'>"
"<button class='ctab act' id='ct_run' onclick=\"setCtab('run')\">Run &amp; Chat</button>"
"<button class='ctab' id='ct_trn' onclick=\"setCtab('trn')\">Train</button>"
"<button class='ctab' id='ct_spc' onclick=\"setCtab('spc')\">Spec Decode</button>"
"<button class='ctab' id='ct_lan' onclick=\"setCtab('lan')\">Models &amp; LAN</button>"
"</div><div class='row'>"
"<button class='stop' onclick=\"runCmd('stop')\">Stop</button>"
"</div></div>"
"<div id='cp_run' class='panel' style='padding:0;border:0;background:transparent'>"
"<div class='row'>"
"<select id='r_mod' style='flex:1.2;min-width:120px'></select>"
"<select id='r_bpe' style='flex:1;min-width:100px'></select>"
"<select id='r_bk'><option value='d3d12'>d3d12</option><option value='jaguar_int8'>jaguar_int8</option><option value='jaguar'>jaguar</option><option value='scalar'>scalar</option></select>"
"<input id='r_tok' type='number' value='64' min='8' max='512' style='width:62px' title='Max tokens'>"
"</div>"
"<div class='row'>"
"<button class='go' onclick=\"runSelCmd('self-test')\">Self-Test</button>"
"<button onclick=\"runSelCmd('bench-shapes')\">Bench Shapes</button>"
"<button onclick=\"runSelCmd('bench')\">Bench</button>"
"<button onclick=\"runSelCmd('verify')\">Verify</button>"
"<button onclick=\"runSelCmd('eval')\">Eval</button>"
"<button onclick=\"runSelCmd('eval-useful')\">Eval Useful</button>"
"<button onclick=\"runSelCmd('train-check')\">Train Check</button>"
"</div>"
"<div class='row'>"
"<input id='pr' style='flex:1;min-width:160px' value='Once upon a time, there was a little '>"
"<button class='go' onclick='runGen()'>Generate</button>"
"</div>"
"<div class='chat-box hide' id='chatBox'></div>"
"</div>"
"<div id='cp_trn' class='panel hide' style='padding:0;border:0;background:transparent'>"
"<div class='row'>"
"<select id='t_sz'><option value='2'>2M</option><option value='13'>13M</option><option value='25' selected>25M</option></select>"
"<input id='t_st' type='number' value='100' min='10' max='5000' style='width:68px' title='Steps'>"
"<input id='t_b' type='number' value='4' min='1' max='16' style='width:50px' title='Batch'>"
"<input id='t_ga' type='number' value='4' min='1' max='32' style='width:50px' title='Grad accum'>"
"<select id='t_opt'><option value='adamw'>AdamW</option><option value='muon'>Muon</option></select>"
"<label class='sub'><input type='checkbox' id='t_qat' checked> QAT</label>"
"<label class='sub'><input type='checkbox' id='t_res'> Resume</label>"
"<label class='sub'><input type='checkbox' id='t_prf'> Profile</label>"
"</div>"
"<div class='row'>"
"<select id='t_cor' style='flex:1;min-width:110px'></select>"
"<select id='t_bpe' style='flex:1;min-width:110px'></select>"
"<button class='go' onclick='runTrain()'>Start Train</button>"
"<span class='sub' id='trSt'>Idle</span>"
"</div></div>"
"<div id='cp_spc' class='panel hide' style='padding:0;border:0;background:transparent'>"
"<div class='row'>"
"<select id='s_tgt' style='flex:1;min-width:110px'></select>"
"<select id='s_dft' style='flex:1;min-width:110px'></select>"
"<select id='s_bpe' style='flex:1;min-width:100px'></select>"
"<select id='s_dev'><option value='jaguar'>Jaguar CPU</option><option value='d3d12'>GCN D3D12</option></select>"
"<input id='s_k' type='number' value='4' min='1' max='7' style='width:48px' title='Draft k'>"
"<label class='sub'><input type='checkbox' id='s_ver' checked> Verify</label>"
"</div>"
"<div class='row'>"
"<input id='s_pr' style='flex:1;min-width:160px' value='Once upon a time, there was a little '>"
"<button class='go' onclick='runSpec()'>Run Spec Decode</button>"
"</div></div>"
"<div id='cp_lan' class='panel hide' style='padding:0;border:0;background:transparent'>"
"<div class='row'>"
"<input type='file' id='uf' multiple style='flex:1;min-width:140px'><button onclick='upFile()'>Upload</button>"
"<button onclick='loadCatalog()'>Refresh Local</button>"
"</div>"
"<div class='row'>"
"<input id='lanUrl' style='flex:1;min-width:160px' value='http://192.168.4.52:8080/manifest.txt'>"
"<input id='lanFilt' placeholder='filter (.sil, v3...)' style='width:120px' oninput='renderLan()'>"
"<button class='go' onclick='browseLan()'>Browse LAN</button>"
"</div>"
"<div class='lan-list hide' id='lanList'></div>"
"</div>"
"</div>"
"<div class='panel log-panel' id='logPanel'>"
"<div class='bar'><div class='row'><strong>Live Console Output</strong><span class='sub' id='logInfo'>seq=0</span></div>"
"<div class='row'>"
"<label style='display:flex;align-items:center;gap:4px;cursor:pointer'><input type='checkbox' id='autoScr' checked> Auto-scroll</label>"
"<button onclick='scrollBottom()'>Bottom</button>"
"<button onclick='clearLogs()'>Clear</button>"
"</div></div>"
"<pre id='logs'></pre>"
"</div></div></div>",

"<script>"
"let mode='split',metric='cpu',perf=null,logSeq=null,logBuf='';"
"const logEl=document.getElementById('logs'),autoEl=document.getElementById('autoScr');"
"logEl.addEventListener('scroll',()=>{const atBot=(logEl.scrollHeight-logEl.scrollTop-logEl.clientHeight)<28;"
"if(!atBot&&autoEl.checked)autoEl.checked=false;else if(atBot&&!autoEl.checked)autoEl.checked=true;});"
"function scrollBottom(){autoEl.checked=true;logEl.scrollTop=logEl.scrollHeight;}"
"function clearLogs(){logBuf='';logEl.textContent='';}"
"function setMode(m){mode=m;const w=document.getElementById('wrap');"
"['split','tm','logs'].forEach(k=>document.getElementById('m_'+k).classList.toggle('act',k===m));"
"document.getElementById('tmPanel').classList.toggle('hide',m==='logs');"
"document.getElementById('rightCol').classList.toggle('hide',m==='tm');"
"w.style.gridTemplateColumns=(m==='split')?'':'1fr';"
"if(autoEl.checked)scrollBottom();requestAnimationFrame(()=>{if(perf)drawPerf();});}"
"window.addEventListener('resize',()=>{if(perf)drawPerf();});"
"if(window.ResizeObserver){new ResizeObserver(()=>{if(perf)drawPerf();}).observe(document.getElementById('tmPanel'));}"
"function selMetric(m){metric=m;['cpu','mem','gpu','net','eng'].forEach(k=>document.getElementById('c_'+k).classList.toggle('sel',k===m));if(perf)drawPerf();}"
"function drawChart(cv,arr,maxV,stroke,fill,grid,arr2,stroke2){"
"const dpr=window.devicePixelRatio||1,w=cv.clientWidth||300,h=cv.clientHeight||120;"
"if(cv.width!==Math.floor(w*dpr)||cv.height!==Math.floor(h*dpr)){cv.width=Math.floor(w*dpr);cv.height=Math.floor(h*dpr);}"
"const ctx=cv.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);"
"if(grid){ctx.strokeStyle='#1f2630';ctx.lineWidth=1;for(let i=1;i<4;i++){let y=(h*i)/4;ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke();}}"
"const n=arr?arr.length:0;if(n<1)return;const mv=maxV>0?maxV:1;"
"const pts=(a,col,fl)=>{ctx.beginPath();for(let i=0;i<a.length;i++){let x=(a.length===1)?w:(i/(a.length-1))*w;"
"let v=Math.max(0,Math.min(mv,a[i]));let y=h-(v/mv)*(h-4)-2;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}"
"if(fl){ctx.lineTo(w,h);ctx.lineTo(0,h);ctx.closePath();ctx.fillStyle=fl;ctx.fill();ctx.beginPath();"
"for(let i=0;i<a.length;i++){let x=(a.length===1)?w:(i/(a.length-1))*w;let v=Math.max(0,Math.min(mv,a[i]));let y=h-(v/mv)*(h-4)-2;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);}}"
"ctx.strokeStyle=col;ctx.lineWidth=1.8;ctx.stroke();};"
"pts(arr,stroke,fill);if(arr2&&arr2.length)pts(arr2,stroke2,null);}"
"function last(a){return(a&&a.length)?a[a.length-1]:0;}"
"function statHtml(kv){return kv.map(([k,v])=>`<div class='stat'><div class='stat-k'>${k}</div><div class='stat-v'>${v}</div></div>`).join('');}",

"function drawPerf(){if(!perf)return;const p=perf;"
"const cCur=last(p.cpu_total),mCur=last(p.mem_mb),bwCur=last(p.mem_bw),gCur=last(p.gpu_pct),vCur=last(p.vram_mb),nCur=last(p.net_mbs),tCur=last(p.tok_s);"
"document.getElementById('cs_cpu').textContent=`${cCur.toFixed(1)}% (${p.threads||6}T)`;"
"document.getElementById('cs_mem').textContent=`${mCur.toFixed(0)}/${p.mem_limit_mb} MB | ${bwCur.toFixed(1)} GB/s`;"
"document.getElementById('cs_gpu').textContent=`${gCur.toFixed(1)}% | ${vCur.toFixed(0)} MB`;"
"document.getElementById('cs_net').textContent=`${nCur.toFixed(1)} MB/s`;"
"document.getElementById('cs_eng').textContent=p.busy?`${p.tok_s_cur.toFixed(1)} tok/s`:(p.train_step>0?`loss ${p.train_loss_cur.toFixed(3)}`:'Idle');"
"drawChart(document.getElementById('sp_cpu'),p.cpu_total,100,'#58a6ff','rgba(88,166,255,0.2)',false);"
"drawChart(document.getElementById('sp_mem'),p.mem_mb,p.mem_limit_mb||5120,'#a371f7','rgba(163,113,247,0.2)',false);"
"drawChart(document.getElementById('sp_gpu'),p.gpu_pct,100,'#3fb950','rgba(63,185,80,0.2)',false);"
"drawChart(document.getElementById('sp_net'),p.net_mbs,Math.max(10,p.net_peak||10),'#d29922','rgba(210,153,34,0.2)',false);"
"drawChart(document.getElementById('sp_eng'),p.train_loss.length?p.train_loss:p.tok_s,p.train_loss.length?Math.max(10,...p.train_loss):Math.max(50,...p.tok_s,1),'#f778ba','rgba(247,120,186,0.2)',false);"
"const cg=document.getElementById('coresGrid'),sg=document.getElementById('statsGrid'),mc=document.getElementById('mainCv');"
"if(metric==='cpu'){document.getElementById('dt_t').textContent='CPU (AMD Jaguar 6C @ 1.75 GHz)';document.getElementById('dt_s').textContent=`Active threads: ${p.threads} | UI frame #${p.ui_frame}`;"
"drawChart(mc,p.cpu_total,100,'#58a6ff','rgba(88,166,255,0.2)',true);"
"cg.classList.remove('hide');if(cg.children.length!==6){cg.innerHTML=[0,1,2,3,4,5].map(i=>`<div class='core-box'><div class='core-lbl'><span>Core ${i}${i===0?' [UI]':''}</span><span id='cl_${i}'>0%</span></div><div class='core-cv-wrap'><canvas class='core-cv' id='cc_${i}'></canvas></div></div>`).join('');}"
"for(let i=0;i<6;i++){const ca=p.cpu_cores[i]||[];document.getElementById('cl_'+i).textContent=`${last(ca).toFixed(0)}%`;drawChart(document.getElementById('cc_'+i),ca,100,i===0?'#79c0ff':'#58a6ff','rgba(88,166,255,0.16)',true);}"
"sg.innerHTML=statHtml([['Utilization',cCur.toFixed(1)+'%'],['Cores',p.cpu_cores_n||6],['Compute Threads',p.threads],['UI Frame',p.ui_frame]]);}"
"else{cg.classList.add('hide');"
"if(metric==='mem'){document.getElementById('dt_t').textContent='Memory & DDR3-2133 Bandwidth';document.getElementById('dt_s').textContent=`${mCur.toFixed(1)} / ${p.mem_limit_mb} MB | ${bwCur.toFixed(2)} / 68.3 GB/s`;"
"drawChart(mc,p.mem_mb,p.mem_limit_mb||5120,'#a371f7','rgba(163,113,247,0.2)',true,p.mem_bw.map(x=>x*(p.mem_limit_mb||5120)/68.3),'#39d353');"
"sg.innerHTML=statHtml([['App Memory',`${mCur.toFixed(1)} MB`],['Game Mode Limit',`${p.mem_limit_mb} MB`],['DDR3 BW',`${bwCur.toFixed(2)} GB/s (${(bwCur/68.3*100).toFixed(1)}%)`],['Peak DDR3 BW',`${(p.mem_bw_peak||0).toFixed(2)} GB/s`]]);}"
"else if(metric==='gpu'){document.getElementById('dt_t').textContent=`GPU (${p.gpu_name||'GCN 1.1 12 CU'})`;document.getElementById('dt_s').textContent=`Compute: ${gCur.toFixed(1)}% | VRAM: ${vCur.toFixed(1)} / ${p.gpu_budget_mb} MB`;"
"drawChart(mc,p.gpu_pct,100,'#3fb950','rgba(63,185,80,0.2)',true);"
"sg.innerHTML=statHtml([['Compute',`${gCur.toFixed(1)}%`],['GPU Memory',`${vCur.toFixed(1)} MB`],['GPU Budget',`${p.gpu_budget_mb} MB`],['Adapter',p.gpu_name||'SraKmd']]);}"
"else if(metric==='net'){document.getElementById('dt_t').textContent='Network (LAN HTTP)';document.getElementById('dt_s').textContent=`${nCur.toFixed(2)} MB/s | Total: ${(p.net_total_mb||0).toFixed(1)} MB`;"
"drawChart(mc,p.net_mbs,Math.max(10,p.net_peak||10),'#d29922','rgba(210,153,34,0.2)',true);"
"sg.innerHTML=statHtml([['Throughput',`${nCur.toFixed(2)} MB/s`],['Peak',`${(p.net_peak||0).toFixed(2)} MB/s`],['Total Xfer',`${(p.net_total_mb||0).toFixed(1)} MB`],['Active I/O',p.io_active_count?`${p.io_op}: ${p.io_name}`:'None']]);}"
"else{const tr=p.train_loss.length>0;document.getElementById('dt_t').textContent=tr?'Shale Training Loss':'Shale Engine Throughput';document.getElementById('dt_s').textContent=`Job: ${p.job} | ${p.status}`;"
"drawChart(mc,tr?p.train_loss:p.tok_s,tr?Math.max(10,...p.train_loss):Math.max(50,...p.tok_s,1),'#f778ba','rgba(247,120,186,0.2)',true);"
"const engStats=[['Decode',`${(p.tok_s_cur||0).toFixed(2)} tok/s`],['Prefill',`${(p.prefill_tok_s||0).toFixed(1)} tok/s`],['Train Step',`${p.train_step}/${p.train_steps}`],['Train Loss',`${(p.train_loss_cur||0).toFixed(4)}`]];"
"if(p.train_val_loss>0){engStats.push(['ValLoss',p.train_val_loss.toFixed(4)],['ValPPL',p.train_val_ppl.toFixed(2)]);}"
"sg.innerHTML=statHtml(engStats);}}"
"let lastSg='',lastSb='';"
"const setH=(el,h,prev)=>{if(el&&h!==prev){el.innerHTML=h;return h;}return prev;};"
"lastSg=setH(sg,sg.innerHTML,lastSg);"
"const sb=document.getElementById('sysBox');if(sb){const trStr=p.train_steps>0?`${p.train_step}/${p.train_steps} (${p.train_loss_cur.toFixed(3)})`:'Idle';"
"const valStr=p.train_val_loss>0?`${p.train_val_loss.toFixed(3)} / ${p.train_val_ppl.toFixed(1)}`:'-';"
"const ioStr=p.io_active_count?`${p.io_op}: ${p.io_name}`:'None';"
"const sh=`<div class='sys-h'>Xbox One S Overview</div>`"
"+[['HW','Jaguar 6C / GCN 1.1 12CU'],['Job',p.job],['Engine',`${p.tok_s_cur.toFixed(1)} / ${(p.prefill_tok_s||0).toFixed(0)} tok/s`],"
"['Train',trStr],['ValLoss/PPL',valStr],['DDR3 Peak',`${(p.mem_bw_peak||0).toFixed(2)} GB/s`],['Active I/O',ioStr]]"
".map(([k,v])=>`<div class='sys-r'><span class='sys-k'>${k}</span><span class='sys-v'>${v}</span></div>`).join('');"
"lastSb=setH(sb,sh,lastSb);}}",

"async function fetchT(u,opt,ms=4000){const c=new AbortController();const t=setTimeout(()=>c.abort(),ms);"
"try{return await fetch(u,{cache:'no-store',...(opt||{}),signal:c.signal});}finally{clearTimeout(t);}}"
"let perfBusy=false,logsBusy=false,failCnt=0,isDisc=false,discAt=0,discTries=0,reloading=false;"
"function showDisc(){const ov=document.getElementById('discOv'),sp=document.getElementById('discSpin'),ti=document.getElementById('discTitle'),ms=document.getElementById('discMsg'),ds=document.getElementById('discStat');"
"if(!isDisc){isDisc=true;discAt=Date.now();}"
"const sec=Math.max(0,Math.floor((Date.now()-discAt)/1000));"
"if(sp)sp.classList.remove('ok');if(ti)ti.textContent='Disconnected from Xbox One S';"
"if(ms)ms.textContent='Waiting for the Shale Xbox app to come back online. This page will refresh automatically once reconnected.';"
"if(ds)ds.textContent=`Reconnecting... attempt #${discTries} (${sec}s)`;"
"if(ov)ov.classList.remove('hide');"
"document.getElementById('st').textContent=`Disconnected from Xbox — reconnecting (#${discTries})...`;}"
"function onReconnected(){if(reloading)return;reloading=true;isDisc=false;failCnt=0;"
"const ov=document.getElementById('discOv'),sp=document.getElementById('discSpin'),ti=document.getElementById('discTitle'),ms=document.getElementById('discMsg'),ds=document.getElementById('discStat');"
"if(sp)sp.classList.add('ok');if(ti)ti.textContent='Reconnected!';"
"if(ms)ms.textContent='Xbox app is back online. Refreshing page...';"
"if(ds)ds.textContent='Reloading...';"
"if(ov)ov.classList.remove('hide');"
"document.getElementById('st').textContent='Reconnected! Refreshing...';"
"setTimeout(()=>location.reload(),250);}"
"async function retryNow(){if(reloading)return;if(isDisc){discTries++;showDisc();}await pollPerf();}"
"async function pollPerf(){if(perfBusy||reloading)return;perfBusy=true;try{const r=await fetchT('/perf',null,isDisc?2500:4000);"
"if(!r.ok)throw new Error('HTTP '+r.status);"
"if(isDisc){onReconnected();return;}"
"failCnt=0;perf=await r.json();"
"document.getElementById('st').textContent=`Job: ${perf.job} | ${perf.status} | CPU:${last(perf.cpu_total).toFixed(0)}% GPU:${last(perf.gpu_pct).toFixed(0)}% RAM:${last(perf.mem_mb).toFixed(0)}/${perf.mem_limit_mb}MB | ${perf.tok_s_cur.toFixed(1)} tok/s`;"
"drawPerf();}catch(e){failCnt++;if(isDisc){discTries++;showDisc();}else if(failCnt>=2){discTries=1;showDisc();}else{document.getElementById('st').textContent='Connection interrupted — reconnecting...';}}finally{perfBusy=false;}}"
"async function pollLogs(){if(logsBusy||isDisc||reloading)return;logsBusy=true;try{const q=(logSeq===null)?'/logs':'/logs?since='+logSeq;const r=await fetchT(q);"
"const nxt=r.headers.get('x-log-next');const txt=await r.text();"
"if(nxt!==null){const nv=parseInt(nxt,10);if(logSeq!==null&&nv<logSeq){logBuf='';logEl.textContent='';}logSeq=nv;}"
"else if(logSeq===null)logSeq=0;"
"if(txt){logBuf+=txt;if(logBuf.length>200000)logBuf=logBuf.slice(-160000);logEl.textContent=logBuf;"
"if(autoEl.checked)logEl.scrollTop=logEl.scrollHeight;}"
"document.getElementById('logInfo').textContent=`seq=${logSeq}`;}catch(e){}finally{logsBusy=false;}}"
"async function runCmd(c){await fetchT('/run',{method:'POST',body:JSON.stringify({cmd:c})});pollPerf();pollLogs();}"
"function setCtab(t){['run','trn','spc','lan'].forEach(k=>{document.getElementById('ct_'+k).classList.toggle('act',k===t);"
"document.getElementById('cp_'+k).classList.toggle('hide',k!==t);});}"
"function fillSel(id,items,def){const el=document.getElementById(id);if(!el)return;const prev=el.value;"
"el.innerHTML=items.map(x=>`<option value='${x}'>${x}</option>`).join('');"
"if(prev&&items.includes(prev))el.value=prev;else if(def&&items.includes(def))el.value=def;}"
"async function loadCatalog(){try{const d=await(await fetchT('/models')).json();"
"const ms=(d.models||[]).map(m=>m.name),bs=d.bpes||[],cs=d.corpora||[];"
"fillSel('r_mod',ms,'shale_xbox_25m_t158.sil');fillSel('r_bpe',bs,'tokenizer_organic.silbpe');"
"fillSel('t_cor',cs,'organic_valid.txt');fillSel('t_bpe',bs,'tokenizer_organic.silbpe');"
"fillSel('s_tgt',ms,'shale_xbox_25m_t158.sil');fillSel('s_dft',ms,'shale_xbox_2m_t158.sil');fillSel('s_bpe',bs,'tokenizer_organic.silbpe');"
"}catch(e){}}"
"async function runSelCmd(c){const p={cmd:c,model:document.getElementById('r_mod').value,bpe:document.getElementById('r_bpe').value,"
"corpus:document.getElementById('t_cor').value,backend:document.getElementById('r_bk').value};"
"await fetchT('/run',{method:'POST',body:JSON.stringify(p)});pollPerf();pollLogs();}"
"async function runGen(){const p={cmd:'generate',model:document.getElementById('r_mod').value,bpe:document.getElementById('r_bpe').value,"
"backend:document.getElementById('r_bk').value,tokens:+document.getElementById('r_tok').value||64,prompt:document.getElementById('pr').value};"
"await fetchT('/run',{method:'POST',body:JSON.stringify(p)});pollPerf();pollLogs();}"
"async function runTrain(){const p={cmd:'train',size:+document.getElementById('t_sz').value,steps:+document.getElementById('t_st').value,"
"batch:+document.getElementById('t_b').value,grad_accum:+document.getElementById('t_ga').value,opt:document.getElementById('t_opt').value,"
"qat:document.getElementById('t_qat').checked?1:0,resume:document.getElementById('t_res').checked?1:0,profile:document.getElementById('t_prf').checked?1:0,"
"corpus:document.getElementById('t_cor').value,bpe:document.getElementById('t_bpe').value};"
"await fetchT('/run',{method:'POST',body:JSON.stringify(p)});pollPerf();pollLogs();}"
"async function runSpec(){const p={cmd:'spec',model:document.getElementById('s_tgt').value,draft:document.getElementById('s_dft').value,"
"bpe:document.getElementById('s_bpe').value,draft_dev:document.getElementById('s_dev').value,k:+document.getElementById('s_k').value||4,"
"verify:document.getElementById('s_ver').checked?1:0,tokens:64,prompt:document.getElementById('s_pr').value};"
"await fetchT('/run',{method:'POST',body:JSON.stringify(p)});pollPerf();pollLogs();}"
"let lanUrls=[];"
"function renderLan(){const ll=document.getElementById('lanList'),q=(document.getElementById('lanFilt').value||'').toLowerCase();"
"const sub=lanUrls.filter(u=>!q||u.toLowerCase().includes(q)).slice(0,40);"
"ll.classList.toggle('hide',lanUrls.length===0);"
"ll.innerHTML=sub.map(u=>{const nm=u.split('/').pop();return `<div class='lan-it'><span>${nm}</span><button onclick=\"fetchUrl('${u}')\">Fetch</button></div>`;}).join('');}"
"async function browseLan(){try{const u=document.getElementById('lanUrl').value;"
"const d=await(await fetchT('/lan-catalog?url='+encodeURIComponent(u))).json();lanUrls=d.urls||[];renderLan();}catch(e){}}"
"async function fetchUrl(u){await fetchT('/fetch',{method:'POST',body:JSON.stringify({url:u})});setTimeout(loadCatalog,1500);pollPerf();pollLogs();}"
"async function setTv(v){await fetchT('/view',{method:'POST',body:JSON.stringify({view:v})});}"
"async function upFile(){const fs=[...document.getElementById('uf').files];if(!fs.length)return;"
"await Promise.all(fs.map(f=>fetch('/upload?name='+encodeURIComponent(f.name),{method:'POST',body:f})));loadCatalog();pollPerf();pollLogs();}"
"async function pollChat(){if(isDisc||reloading)return;try{const s=await(await fetchT('/status')).json();const cb=document.getElementById('chatBox');"
"if(s.transcript){cb.classList.remove('hide');cb.textContent=s.transcript;cb.scrollTop=cb.scrollHeight;}"
"const ts=document.getElementById('trSt');if(ts&&perf&&perf.train_steps>0)ts.textContent=`Step ${perf.train_step}/${perf.train_steps} loss=${perf.train_loss_cur.toFixed(3)}`;"
"}catch(e){}}"
"async function perfLoop(){for(;;){if(!document.hidden){await pollPerf();if(!isDisc&&!reloading&&perf&&perf.job==='GENERATE')await pollChat();}await new Promise(r=>setTimeout(r,isDisc?1500:900));}}"
"async function logsLoop(){for(;;){if(!document.hidden&&!isDisc&&!reloading)await pollLogs();await new Promise(r=>setTimeout(r,1000));}}"
"document.addEventListener('visibilitychange',()=>{if(!document.hidden&&isDisc)retryNow();});"
"loadCatalog();perfLoop();logsLoop();"
"</script></body></html>"
};

static size_t append_json_float_arr(char* dst, size_t pos, size_t cap, const char* key,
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

static void handle_client(SOCKET cs) {
    {
        int nodelay = 1;
        DWORD rtv = 4000, stv = 8000;
        setsockopt(cs, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, (const char*)&rtv, sizeof(rtv));
        setsockopt(cs, SOL_SOCKET, SO_SNDTIMEO, (const char*)&stv, sizeof(stv));
    }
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
            send_http(cs, 500, "application/json", "{\"error\":\"open failed\"}", 23);
            closesocket(cs);
            return;
        }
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
            EnterCriticalSection(&g_replace_cs);
            if (sil_atomic_replace_file(tmp_path, dst_path) != 0) ok = 0;
            LeaveCriticalSection(&g_replace_cs);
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
            send_http(cs, 200, "application/json", resp, (size_t)rn);
        } else {
            send_http(cs, 400, "application/json", "{\"error\":\"upload incomplete\"}", 29);
        }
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
        send_http_parts(cs, 200, "text/html", g_index_parts, sizeof(g_index_parts) / sizeof(g_index_parts[0]));
    } else if (strcmp(target, "/perf") == 0) {
        XboxRunnerSnapshot* snap = (XboxRunnerSnapshot*)malloc(sizeof(XboxRunnerSnapshot));
        char* resp = (char*)malloc(32768);
        if (!snap || !resp) {
            free(snap); free(resp);
            send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
            free(body); closesocket(cs); return;
        }
        xbox_runner_get_snapshot(snap);
        const XboxPerfHistory* ph = &snap->perf;
        int cnt = ph->hist_count;
        if (cnt > XBOX_PERF_SAMPLES) cnt = XBOX_PERF_SAMPLES;
        int start = (ph->hist_head - cnt + XBOX_PERF_SAMPLES) % XBOX_PERF_SAMPLES;
        char est[512], egpu[128], eion[128] = {0};
        json_escape(snap->status_text, est, sizeof(est));
        json_escape(snap->hw.gpu_name, egpu, sizeof(egpu));
        const char* first_op = "";
        int act_cnt = 0;
        for (int i = 0; i < XBOX_MAX_IO_SLOTS; i++) {
            if (snap->io_active[i].active) {
                if (act_cnt == 0) {
                    json_escape(snap->io_active[i].name, eion, sizeof(eion));
                    first_op = snap->io_active[i].op;
                }
                act_cnt++;
            }
        }
        extern volatile LONG g_xbox_ui_frame;
        long ui_fr = InterlockedCompareExchange(&g_xbox_ui_frame, 0, 0);
        size_t pos = 0, cap = 32768;
        pos += (size_t)snprintf(resp + pos, cap - pos,
            "{\"busy\":%s,\"job\":\"%s\",\"status\":\"%s\",\"gpu_name\":\"%s\","
            "\"cpu_cores_n\":%d,\"threads\":%d,\"ui_frame\":%ld,"
            "\"tok_s_cur\":%.3f,\"prefill_tok_s\":%.3f,"
            "\"mem_limit_mb\":%u,\"gpu_budget_mb\":%u,\"mem_bw_peak\":%.2f,"
            "\"net_peak\":%.2f,\"net_total_mb\":%.2f,"
            "\"train_step\":%d,\"train_steps\":%d,\"train_loss_cur\":%.4f,"
            "\"train_val_loss\":%.4f,\"train_val_ppl\":%.2f,\"train_opt\":%d,"
            "\"train_split_gpu\":%d,\"train_split_cpu\":%d,"
            "\"io_active_count\":%d,\"io_op\":\"%s\",\"io_name\":\"%s\",",
            snap->busy ? "true" : "false", xbox_job_name(snap->active_job), est, egpu,
            snap->hw.cpu_cores, snap->num_threads, ui_fr,
            snap->last_tok_s, snap->last_prefill_tok_s,
            ph->mem_limit_mb, ph->gpu_budget_mb, ph->mem_bw_peak_gbps,
            ph->net_peak_mb_s, ph->net_total_mb,
            snap->train_cur_step, snap->train_steps, snap->train_loss,
            snap->train_val_loss, snap->train_val_ppl, snap->train_opt,
            snap->train_split_gpu, snap->train_split_cpu,
            act_cnt, first_op, eion);
        pos = append_json_float_arr(resp, pos, cap, "cpu_total", ph->cpu_total_pct, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
        pos += (size_t)snprintf(resp + pos, cap - pos, "\"cpu_cores\":[");
        for (int c = 0; c < 6; c++) {
            pos += (size_t)snprintf(resp + pos, cap - pos, "%s[", c ? "," : "");
            for (int i = 0; i < cnt && pos + 32 < cap; i++) {
                int idx = (start + i) % XBOX_PERF_SAMPLES;
                pos += (size_t)snprintf(resp + pos, cap - pos, "%s%.1f", i ? "," : "", ph->cpu_core_pct[c][idx]);
            }
            pos += (size_t)snprintf(resp + pos, cap - pos, "]");
        }
        pos += (size_t)snprintf(resp + pos, cap - pos, "],");
        pos = append_json_float_arr(resp, pos, cap, "gpu_pct", ph->gpu_compute_pct, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
        pos = append_json_float_arr(resp, pos, cap, "mem_mb", ph->mem_used_mb, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
        pos = append_json_float_arr(resp, pos, cap, "mem_bw", ph->mem_bw_gbps, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
        pos = append_json_float_arr(resp, pos, cap, "vram_mb", ph->gpu_vram_mb, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
        pos = append_json_float_arr(resp, pos, cap, "net_mbs", ph->net_mb_s, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
        pos = append_json_float_arr(resp, pos, cap, "tok_s", ph->tok_s_hist, cnt, start, XBOX_PERF_SAMPLES, "%.2f");
        pos += (size_t)snprintf(resp + pos, cap - pos, "\"train_loss\":[");
        for (int i = 0; i < snap->train_loss_count && pos + 32 < cap; i++) {
            pos += (size_t)snprintf(resp + pos, cap - pos, "%s%.4f", i ? "," : "", snap->train_loss_hist[i]);
        }
        pos += (size_t)snprintf(resp + pos, cap - pos, "]}");
        send_http(cs, 200, "application/json", resp, pos);
        free(resp);
        free(snap);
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
        float mbw_gbps = (snap->perf.hist_count > 0) ? snap->perf.mem_bw_gbps[lidx] : 0.0f;
        float net_mbs  = (snap->perf.hist_count > 0) ? snap->perf.net_mb_s[lidx] : 0.0f;
        char eion[256] = {0};
        const char* first_op = "";
        uint64_t first_done = 0, first_tot = 0;
        int act_cnt = 0;
        double agg_mb_s = 0.0;
        for (int i = 0; i < XBOX_MAX_IO_SLOTS; i++) {
            if (snap->io_active[i].active) {
                if (act_cnt == 0) {
                    json_escape(snap->io_active[i].name, eion, sizeof(eion));
                    first_op = snap->io_active[i].op;
                    first_done = snap->io_active[i].bytes_done;
                    first_tot = snap->io_active[i].bytes_total;
                }
                agg_mb_s += snap->io_active[i].mb_s;
                act_cnt++;
            }
        }
        extern volatile LONG g_xbox_ui_frame;
        extern volatile LONG g_xbox_pad_count;
        extern volatile LONG g_xbox_pad_events;
        extern volatile LONG g_xbox_win_active;
        extern volatile LONG g_xbox_win_visible;
        extern volatile LONG g_xbox_last_pres_hr;
        long ui_fr = InterlockedCompareExchange(&g_xbox_ui_frame, 0, 0);
        long pad_cnt = InterlockedCompareExchange(&g_xbox_pad_count, 0, 0);
        long pad_ev = InterlockedCompareExchange(&g_xbox_pad_events, 0, 0);
        long win_act = InterlockedCompareExchange(&g_xbox_win_active, 0, 0);
        long win_vis = InterlockedCompareExchange(&g_xbox_win_visible, 0, 0);
        long pres_hr = InterlockedCompareExchange(&g_xbox_last_pres_hr, 0, 0);
        int rn = snprintf(resp, 4096,
                          "{\"busy\":%s,\"job\":\"%s\",\"status\":\"%s\",\"rc\":%d,\"ui_frame\":%ld,"
                          "\"pad_count\":%ld,\"pad_events\":%ld,\"win_active\":%ld,\"win_visible\":%ld,\"pres_hr\":%ld,"
                          "\"tok_s\":%.3f,\"prefill_tok_s\":%.3f,\"sparsity\":%.4f,\"gen_tokens\":%d,"
                          "\"cpu_pct\":%.1f,\"gpu_pct\":%.1f,\"mem_used_mb\":%.1f,\"mem_limit_mb\":%u,\"gpu_vram_mb\":%.1f,\"mem_bw_gbps\":%.2f,\"net_mb_s\":%.2f,"
                          "\"train_step\":%d,\"train_loss\":%.4f,\"train_val_loss\":%.4f,\"train_val_ppl\":%.2f,\"train_opt\":\"%s\",\"train_split_gpu\":%d,\"train_split_cpu\":%d,"
                          "\"io_active\":%s,\"io_active_count\":%d,\"io_mb_s\":%.1f,\"io_op\":\"%s\",\"io_name\":\"%s\",\"io_bytes\":%llu,\"io_total\":%llu,"
                          "\"d3d12_hw\":%s,\"gpu\":\"%s\",\"cpu_cores\":%d,\"threads\":%d,"
                          "\"models\":%d,\"bpes\":%d,\"corpora\":%d,\"transcript\":\"%s\"}",
                          snap->busy ? "true" : "false", xbox_job_name(snap->active_job), est, snap->last_rc, ui_fr,
                          pad_cnt, pad_ev, win_act, win_vis, pres_hr,
                          snap->last_tok_s, snap->last_prefill_tok_s, snap->last_sparsity, snap->gen_tokens,
                          cpu_pct, gpu_pct, mem_mb, snap->perf.mem_limit_mb, vram_mb, mbw_gbps, net_mbs,
                          snap->train_cur_step, snap->train_loss, snap->train_val_loss, snap->train_val_ppl,
                          snap->train_opt ? "muon" : "adamw", snap->train_split_gpu, snap->train_split_cpu,
                          (act_cnt > 0) ? "true" : "false", act_cnt, agg_mb_s, first_op, eion,
                          (unsigned long long)first_done, (unsigned long long)first_tot,
                          snap->hw.d3d12_hw_ok ? "true" : "false", egpu, snap->hw.cpu_cores, snap->num_threads,
                          snap->n_models, snap->n_bpes, snap->n_corpora, etr);
        send_http(cs, 200, "application/json", resp, (size_t)rn);
        free(resp);
        free(snap);
    } else if (strcmp(target, "/logs") == 0) {
        char* lbuf = (char*)malloc(65536);
        char since_str[32] = {0};
        uint64_t next_seq = 0;
        size_t ln = 0;
        if (query_param(query, "since", since_str, sizeof(since_str)) && since_str[0]) {
            uint64_t since = (uint64_t)_strtoui64(since_str, NULL, 10);
            ln = xbox_log_copy_since(since, lbuf, 65536, &next_seq);
        } else {
            int tot = 0;
            ln = xbox_log_copy_lines(lbuf, 65536, 200, &tot);
            next_seq = xbox_log_get_seq();
        }
        char ehdr[64];
        snprintf(ehdr, sizeof(ehdr), "X-Log-Next: %llu\r\n", (unsigned long long)next_seq);
        send_http_ex(cs, 200, "text/plain", ehdr, lbuf, ln);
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
        pos += (size_t)snprintf(resp + pos, 16384 - pos, "],\"corpora\":[");
        for (int i = 0; i < snap->n_corpora && pos + 256 < 16384; i++) {
            char en[256];
            json_escape(snap->corpora[i].name, en, sizeof(en));
            pos += (size_t)snprintf(resp + pos, 16384 - pos, "%s\"%s\"", i ? "," : "", en);
        }
        pos += (size_t)snprintf(resp + pos, 16384 - pos, "]}");
        send_http(cs, 200, "application/json", resp, pos);
        free(resp);
        free(snap);
    } else if (strcmp(target, "/lan-catalog") == 0) {
        char url[512] = {0};
        query_param(query, "url", url, sizeof(url));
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
        struct addrinfo hints = {0}, *res = NULL;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(hostport, port_str, &hints, &res) != 0 || !res) {
            send_http(cs, 400, "application/json", "{\"error\":\"resolve failed\"}", 26);
            free(body); closesocket(cs); return;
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
            send_http(cs, 502, "application/json", "{\"error\":\"connect failed\"}", 26);
            free(body); closesocket(cs); return;
        }
        freeaddrinfo(res);
        char req_hdr[768];
        int rhl = snprintf(req_hdr, sizeof(req_hdr),
                           "GET %s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n",
                           path, hostport, port_str);
        send_all(ds, req_hdr, (size_t)rhl);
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
            send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
            free(body); closesocket(cs); return;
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
                json_escape(line, eu, sizeof(eu));
                out_pos += (size_t)snprintf(resp + out_pos, 65536 - out_pos, "%s\"%s\"", first ? "" : ",", eu);
                first = 0;
            }
            if (!nl) break;
            line = nl + 1;
            while (*line == '\r' || *line == '\n') line++;
        }
        out_pos += (size_t)snprintf(resp + out_pos, 65536 - out_pos, "]}");
        send_http(cs, 200, "application/json", resp, out_pos);
        free(raw);
        free(resp);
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
} else if (strcmp(target, "/cso") == 0) {
    char raw_name[256] = {0}, safe_name[256] = {0};
    query_param(query, "name", raw_name, sizeof(raw_name));
    sanitize_basename(raw_name, safe_name, sizeof(safe_name));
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
    } else if (cso_dir[0]) {
        char pat[560];
        snprintf(pat, sizeof(pat), "%s\\*.cso", cso_dir);
        WIN32_FIND_DATAA fd;
        HANDLE hf = FindFirstFileA(pat, &fd);
        const size_t resp_cap = 262144;
        char* resp = (char*)malloc(resp_cap);
        if (!resp) {
            if (hf != INVALID_HANDLE_VALUE) FindClose(hf);
            send_http(cs, 500, "application/json", "{\"error\":\"oom\"}", 15);
        } else {
            size_t pos = 0;
            pos += (size_t)snprintf(resp + pos, resp_cap - pos, "{\"files\":[");
            int first = 1;
            if (hf != INVALID_HANDLE_VALUE) {
                do {
                    if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                        char en[256];
                        json_escape(fd.cFileName, en, sizeof(en));
                        if (pos + 260 < resp_cap) {
                            pos += (size_t)snprintf(resp + pos, resp_cap - pos, "%s\"%s\"", first ? "" : ",", en);
                            first = 0;
                        }
                    }
                } while (FindNextFileA(hf, &fd));
                FindClose(hf);
            }
            pos += (size_t)snprintf(resp + pos, resp_cap - pos, "]}");
            send_http(cs, 200, "application/json", resp, pos);
            free(resp);
        }
    } else {
        send_http(cs, 500, "application/json", "{\"error\":\"no local_dir\"}", 24);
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
            send_http(cs, 500, "application/json", "{\"error\":\"open failed\"}", 23);
            free(body); closesocket(cs); return;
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
            EnterCriticalSection(&g_replace_cs);
            if (sil_atomic_replace_file(tmp_path, dst_path) != 0) ok = 0;
            LeaveCriticalSection(&g_replace_cs);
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
            send_http(cs, 200, "application/json", resp, (size_t)rn);
        } else {
            send_http(cs, 502, "application/json", "{\"error\":\"fetch incomplete\"}", 28);
        }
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
            char temp_str[32] = {0};
            json_str_field(body, "temp", temp_str, sizeof(temp_str));
            if (temp_str[0]) {
                xbox_runner_set_chat_temp((float)atof(temp_str));
            }
        }
        if (!cmd[0]) query_param(query, "cmd", cmd, sizeof(cmd));

        if (strcmp(cmd, "stop") == 0) {
            xbox_runner_request_stop();
            send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
        } else if (strcmp(cmd, "spec") == 0) {
            char draft[256] = {0}, draft_dev[32] = {0};
            int k = body ? json_int_field(body, "k", 4) : 4;
            int verify = body ? json_int_field(body, "verify", 1) : 1;
            if (body) {
                json_str_field(body, "draft", draft, sizeof(draft));
                json_str_field(body, "draft_dev", draft_dev, sizeof(draft_dev));
            }
            if (!draft_dev[0] && backend[0]) snprintf(draft_dev, sizeof(draft_dev), "%s", backend);
            if (xbox_runner_start_spec(model, draft, bpe, draft_dev, k, tokens, prompt, verify) == 0) {
                send_http(cs, 200, "application/json", "{\"ok\":true}", 11);
            } else {
                send_http(cs, 409, "application/json", "{\"error\":\"runner busy\"}", 23);
            }
        } else if (strcmp(cmd, "train") == 0) {
            int tsz = body ? json_int_field(body, "size", 2) : 2;
            int tsteps = body ? json_int_field(body, "steps", 200) : 200;
            int tqat = body ? json_int_field(body, "qat", 1) : 1;
            int tga = body ? json_int_field(body, "grad_accum", 1) : 1;
            int tdual = body ? json_int_field(body, "dual", 0) : 0;
            int tcpuga = body ? json_int_field(body, "cpu_ga", 0) : 0;
            int tbatch = body ? json_int_field(body, "batch", 4) : 4;
            int tseq = body ? json_int_field(body, "seq_len", 128) : 128;
            int tresume = body ? json_int_field(body, "resume", 0) : 0;
            int tprof = body ? json_int_field(body, "profile", 0) : 0;
            int tckpt = body ? json_int_field(body, "ckpt_every", 50) : 50;
            int teval = body ? json_int_field(body, "eval_every", 25) : 25;
            char opt_s[32] = {0};
            if (body) json_str_field(body, "opt", opt_s, sizeof(opt_s));
            int topt = (strcmp(opt_s, "muon") == 0) ? 1 : 0;
            xbox_runner_set_train_batch(tbatch);
            xbox_runner_set_train_seq_len(tseq);
            xbox_runner_set_train_adv(topt, tresume, tprof, tckpt, teval);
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
            else if (strcmp(cmd, "eval-useful") == 0) jt = XBOX_JOB_EVAL_USEFUL;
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

static DWORD WINAPI client_thread_proc(LPVOID param) {
    sil_xbox_pin_server_thread();
    SOCKET cs = (SOCKET)(uintptr_t)param;
    handle_client(cs);
    InterlockedDecrement(&g_active_clients);
    return 0;
}

static DWORD WINAPI server_proc(LPVOID param) {
    (void)param;
    sil_xbox_pin_server_thread();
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
        listen(g_listen_sock, 64) == SOCKET_ERROR) {
        xbox_log_printf("[LAN] bind/listen on port %d failed (err=%d).\n", g_srv_port, WSAGetLastError());
        closesocket(g_listen_sock);
        g_listen_sock = INVALID_SOCKET;
        WSACleanup();
        return 1;
    }

    xbox_log_printf("[LAN] HTTP control server listening on http://%s:%d/ (MT max=%d)\n", ip, g_srv_port, XBOX_MAX_HTTP_CLIENTS);
    while (!InterlockedCompareExchange(&g_srv_stop, 0, 0)) {
        SOCKET cs = accept(g_listen_sock, NULL, NULL);
        if (cs == INVALID_SOCKET) break;
        if (InterlockedIncrement(&g_active_clients) > XBOX_MAX_HTTP_CLIENTS) {
            InterlockedDecrement(&g_active_clients);
            send_http(cs, 503, "application/json", "{\"error\":\"server busy\"}", 23);
            closesocket(cs);
            continue;
        }
        HANDLE ch = CreateThread(NULL, 0, client_thread_proc, (LPVOID)(uintptr_t)cs, 0, NULL);
        if (ch) {
            CloseHandle(ch);
        } else {
            InterlockedDecrement(&g_active_clients);
            closesocket(cs);
        }
    }

    if (g_listen_sock != INVALID_SOCKET) {
        closesocket(g_listen_sock);
        g_listen_sock = INVALID_SOCKET;
    }
    for (int i = 0; i < 100 && InterlockedCompareExchange(&g_active_clients, 0, 0) > 0; i++) {
        Sleep(20);
    }
    WSACleanup();
    return 0;
}

void xbox_server_start(int port) {
    if (g_srv_thread) return;
    if (!g_replace_cs_inited) {
        InitializeCriticalSection(&g_replace_cs);
        g_replace_cs_inited = 1;
    }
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
    if (g_replace_cs_inited) {
        DeleteCriticalSection(&g_replace_cs);
        g_replace_cs_inited = 0;
    }
}
