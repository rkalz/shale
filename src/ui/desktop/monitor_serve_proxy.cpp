#include "monitor_internal.hpp"

struct ResidentServerState {
    HANDLE proc = nullptr;
    DWORD pid = 0;
    int port = 8139;
    std::string key;
    std::string exe;
};

static ResidentServerState g_srv;

static std::string proxy_quote_arg(const std::string& a) {
    std::string out;
    out.push_back('"');
    for (size_t i = 0; i < a.size(); i++) {
        size_t bs = 0;
        while (i < a.size() && a[i] == '\\') { bs++; i++; }
        if (i == a.size()) {
            out.append(bs * 2, '\\');
            break;
        } else if (a[i] == '"') {
            out.append(bs * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(bs, '\\');
            out.push_back(a[i]);
        }
    }
    out.push_back('"');
    return out;
}

static bool srv_json_find_val(const std::string& j, const char* key, size_t& out_pos) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = j.find(pat);
    while (p != std::string::npos) {
        size_t c = p + pat.size();
        while (c < j.size() && (j[c] == ' ' || j[c] == '\t' || j[c] == '\r' || j[c] == '\n')) c++;
        if (c < j.size() && j[c] == ':') {
            c++;
            while (c < j.size() && (j[c] == ' ' || j[c] == '\t' || j[c] == '\r' || j[c] == '\n')) c++;
            out_pos = c;
            return true;
        }
        p = j.find(pat, p + 1);
    }
    return false;
}

static bool srv_json_read_str(const std::string& j, size_t& pos, std::string& out) {
    if (pos >= j.size() || j[pos] != '"') return false;
    pos++;
    out.clear();
    while (pos < j.size() && j[pos] != '"') {
        if (j[pos] == '\\' && pos + 1 < j.size()) {
            char n = j[++pos];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else if (n == '"' || n == '\\' || n == '/') out.push_back(n);
            else if (n == 'b') out.push_back('\b');
            else if (n == 'f') out.push_back('\f');
            else if (n == 'u' && pos + 4 < j.size()) {
                unsigned cp = 0;
                if (sscanf(j.c_str() + pos + 1, "%4x", &cp) == 1) {
                    if (cp <= 0x7Fu) out.push_back((char)cp);
                    else if (cp <= 0x7FFu) {
                        out.push_back((char)(0xC0u | (cp >> 6)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back((char)(0xE0u | (cp >> 12)));
                        out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back((char)(0x80u | (cp & 0x3Fu)));
                    }
                }
                pos += 4;
            }
        } else {
            out.push_back(j[pos]);
        }
        pos++;
    }
    if (pos >= j.size() || j[pos] != '"') return false;
    pos++;
    return true;
}

static std::string srv_json_get_str(const std::string& j, const char* key, const std::string& def = "") {
    size_t p = 0;
    std::string out;
    if (!srv_json_find_val(j, key, p) || !srv_json_read_str(j, p, out)) return def;
    return out;
}

static double srv_json_get_num(const std::string& j, const char* key, double def) {
    size_t p = 0;
    if (!srv_json_find_val(j, key, p) || p >= j.size()) return def;
    char* endp = nullptr;
    double v = strtod(j.c_str() + p, &endp);
    return (endp != j.c_str() + p) ? v : def;
}

static bool http_local_request(int port, const char* method, const char* path,
                               const std::string& body, int timeout_ms,
                               int& out_status, std::string& out_body) {
    out_status = 0;
    out_body.clear();
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;

    DWORD tv = (DWORD)timeout_ms;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*)&tv, sizeof(tv));
    int nodelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));

    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

    if (connect(s, (sockaddr*)&addr, sizeof(addr)) != 0) {
        closesocket(s);
        return false;
    }

    char hdr[512];
    if (body.empty()) {
        snprintf(hdr, sizeof(hdr),
                 "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\n\r\n",
                 method, path, port);
    } else {
        snprintf(hdr, sizeof(hdr),
                 "%s %s HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                 method, path, port, body.size());
    }
    std::string req = std::string(hdr) + body;
    size_t sent = 0;
    while (sent < req.size()) {
        int n = send(s, req.data() + sent, (int)(req.size() - sent), 0);
        if (n <= 0) { closesocket(s); return false; }
        sent += (size_t)n;
    }

    std::string raw;
    char buf[4096];
    for (;;) {
        int n = recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        if (raw.size() < 262144) {
            raw.append(buf, std::min<size_t>((size_t)n, 262144 - raw.size()));
        }
    }
    closesocket(s);

    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return false;
    if (sscanf(raw.c_str(), "HTTP/%*d.%*d %d", &out_status) != 1) return false;
    out_body = raw.substr(hdr_end + 4);
    return true;
}

static bool is_server_alive() {
    if (!g_srv.proc) return false;
    return WaitForSingleObject(g_srv.proc, 0) == WAIT_TIMEOUT;
}

static void stop_server_locked() {
    if (g_srv.proc) {
        if (WaitForSingleObject(g_srv.proc, 0) == WAIT_TIMEOUT) {
            TerminateProcess(g_srv.proc, 0);
            WaitForSingleObject(g_srv.proc, 3000);
        }
        CloseHandle(g_srv.proc);
        g_srv.proc = nullptr;
    }
    g_srv.pid = 0;
    g_srv.key.clear();
}

void shutdown_chat_server() {
    EnterCriticalSection(&g_chat_cs);
    stop_server_locked();
    LeaveCriticalSection(&g_chat_cs);
}

static bool ensure_resident_server_locked(const std::string& exe, const std::string& cwd,
                                          const std::string& mpath, const std::string& bpath,
                                          const std::string& backend, const std::string& kv,
                                          bool use_rag, const std::string& rpath, int rag_k,
                                          const std::string& epath) {
    int port = g_cfg.port + 1;
    std::string rag_key = use_rag ? (rpath + "#" + epath + "#" + std::to_string(rag_k)) : "";
    std::string want_key = exe + "|" + mpath + "|" + bpath + "|" + backend + "|" + kv + "|" + rag_key;

    if (is_server_alive() && g_srv.key == want_key && g_srv.port == port) {
        int st = 0;
        std::string hb;
        if (http_local_request(port, "GET", "/health", "", 1500, st, hb) && st == 200) {
            return true;
        }
    }

    stop_server_locked();
    g_srv.port = port;

    char port_buf[32];
    snprintf(port_buf, sizeof(port_buf), " --host 127.0.0.1 --port %d", port);
    std::string cmd = proxy_quote_arg(exe) + " --serve " + proxy_quote_arg(mpath) + " " +
                      proxy_quote_arg(bpath) + port_buf +
                      " --backend " + backend + " --kv " + kv;
    if (use_rag && !rpath.empty()) {
        char rk_buf[32];
        snprintf(rk_buf, sizeof(rk_buf), " --rag-k %d", rag_k);
        cmd += " --rag " + proxy_quote_arg(rpath) + rk_buf;
        if (!epath.empty()) cmd += " --rag-embed " + proxy_quote_arg(epath);
    }

    STARTUPINFOA si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi = {};
    std::vector<char> cmd_mut(cmd.begin(), cmd.end());
    cmd_mut.push_back('\0');
    BOOL ok = CreateProcessA(nullptr, cmd_mut.data(), nullptr, nullptr, FALSE,
                             CREATE_NO_WINDOW, nullptr,
                             cwd.empty() ? nullptr : cwd.c_str(), &si, &pi);
    if (!ok) return false;
    CloseHandle(pi.hThread);
    g_srv.proc = pi.hProcess;
    g_srv.pid = pi.dwProcessId;
    g_srv.key = want_key;
    g_srv.exe = exe;

    ULONGLONG deadline = GetTickCount64() + 15000ULL;
    while (GetTickCount64() < deadline) {
        if (!is_server_alive()) {
            stop_server_locked();
            return false;
        }
        int st = 0;
        std::string hb;
        if (http_local_request(port, "GET", "/health", "", 1000, st, hb) && st == 200) {
            return true;
        }
        Sleep(150);
    }
    stop_server_locked();
    return false;
}

bool try_chat_via_resident_server(
    const std::string& exe, const std::string& cwd,
    const std::string& mpath, const std::string& bpath,
    const std::string& backend, const std::string& kv,
    const std::string& prompt, const std::string& eff_prompt,
    const std::vector<std::pair<std::string, std::string>>& history,
    int tokens, double temp, double top_p, double min_p, int no_rep,
    bool use_rag, const std::string& rpath, int rag_k, bool chat_fmt,
    std::string& out_json, const std::string& epath,
    const std::string& sys_prompt) {
    out_json.clear();
    EnterCriticalSection(&g_chat_cs);
    ULONGLONG t0 = GetTickCount64();

    if (!ensure_resident_server_locked(exe, cwd, mpath, bpath, backend, kv, use_rag, rpath, rag_k, epath)) {
        LeaveCriticalSection(&g_chat_cs);
        return false;
    }

    std::string body;
    const char* endpoint = chat_fmt ? "/v1/chat/completions" : "/v1/completions";
    if (chat_fmt) {
        body = "{\"messages\":[";
        bool first = true;
        if (!sys_prompt.empty()) {
            body += "{\"role\":\"system\",\"content\":\"" + json_esc(sys_prompt) + "\"}";
            first = false;
        }
        for (const auto& turn : history) {
            if (!first) body.push_back(',');
            first = false;
            body += "{\"role\":\"" + turn.first + "\",\"content\":\"" + json_esc(turn.second) + "\"}";
        }
        if (!first) body.push_back(',');
        body += "{\"role\":\"user\",\"content\":\"" + json_esc(prompt) + "\"}]";
    } else {
        body = "{\"prompt\":\"" + json_esc(eff_prompt) + "\"";
    }
    char params[256];
    snprintf(params, sizeof(params),
             ",\"max_tokens\":%d,\"temperature\":%.3f,\"top_p\":%.3f,\"min_p\":%.3f,"
             "\"no_repeat_ngram\":%d,\"use_rag\":%s,\"rag_k\":%d,\"stream\":false}",
             tokens, temp, top_p, min_p, no_rep, use_rag ? "true" : "false", rag_k);
    body += params;

    int status = 0;
    std::string resp;
    bool req_ok = http_local_request(g_srv.port, "POST", endpoint, body, 60000, status, resp);
    ULONGLONG elapsed_ms = GetTickCount64() - t0;
    LeaveCriticalSection(&g_chat_cs);

    if (!req_ok || status != 200) return false;

    std::string reply = chat_fmt ? srv_json_get_str(resp, "content") : srv_json_get_str(resp, "text");
    while (!reply.empty() && (reply.back() == '\r' || reply.back() == '\n' || reply.back() == ' ')) reply.pop_back();
    while (!reply.empty() && (reply.front() == '\r' || reply.front() == '\n')) reply.erase(reply.begin());

    int comp_toks = (int)srv_json_get_num(resp, "completion_tokens", 0.0);
    int pre_toks = (int)srv_json_get_num(resp, "prefill_tokens", 0.0);
    int lcp_toks = (int)srv_json_get_num(resp, "cached_prefix_tokens", 0.0);
    double decode_ms = srv_json_get_num(resp, "decode_ms", 0.0);
    double tok_s = srv_json_get_num(resp, "tok_per_sec", 0.0);
    std::string be_name = srv_json_get_str(resp, "backend", backend);

    char stats[256];
    snprintf(stats, sizeof(stats),
             "[STATS] %d tokens in %.3fs (%.2f tok/s | prefill=%d cached=%d | backend=%s | kv=%s | resident)",
             comp_toks, decode_ms * 0.001, tok_s, pre_toks, lcp_toks, be_name.c_str(), kv.c_str());

    char hdr[128];
    snprintf(hdr, sizeof(hdr), "{\"ok\":true,\"elapsed_ms\":%llu,\"reply\":\"", (unsigned long long)elapsed_ms);
    out_json = hdr;
    out_json += json_esc(reply);
    out_json += "\",\"stats\":\"";
    out_json += json_esc(stats);
    out_json += "\"}";
    return true;
}
