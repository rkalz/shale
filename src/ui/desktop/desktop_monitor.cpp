#include "monitor_internal.hpp"

Config g_cfg;
std::string g_lan_ip = "127.0.0.1";
std::atomic<bool> g_stop{false};
CRITICAL_SECTION g_json_cs;
CRITICAL_SECTION g_chat_cs;
std::string g_json_snapshot = "{}";
ULONGLONG g_start_tick = 0;

static void send_all(SOCKET s, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        int chunk = (int)std::min<size_t>(len - off, 65536);
        int n = send(s, data + off, chunk, 0);
        if (n <= 0) break;
        off += (size_t)n;
    }
}

static void send_http(SOCKET s, int code, const char* status, const char* ctype, const std::string& body) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Cache-Control: no-cache, no-store, must-revalidate\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n",
                        code, status, ctype, body.size());
    if (hlen > 0) send_all(s, hdr, (size_t)hlen);
    if (!body.empty()) send_all(s, body.data(), body.size());
}

static DWORD WINAPI client_thread(LPVOID param) {
    SOCKET cs = (SOCKET)(uintptr_t)param;
    DWORD to = 30000;
    setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, (const char*)&to, sizeof(to));
    std::string req;
    char buf[4096];
    int n = recv(cs, buf, (int)sizeof(buf) - 1, 0);
    if (n > 0) {
        req.assign(buf, (size_t)n);
        size_t hdr_end = req.find("\r\n\r\n");
        if (hdr_end != std::string::npos) {
            size_t cl_pos = req.find("Content-Length:");
            if (cl_pos == std::string::npos) cl_pos = req.find("content-length:");
            size_t cl_val = 0;
            if (cl_pos != std::string::npos && cl_pos < hdr_end) {
                cl_val = (size_t)std::max(0L, std::min(65536L, strtol(req.c_str() + cl_pos + 15, nullptr, 10)));
            }
            size_t body_off = hdr_end + 4;
            while (req.size() - body_off < cl_val && req.size() < 70000) {
                int m = recv(cs, buf, (int)sizeof(buf), 0);
                if (m <= 0) break;
                req.append(buf, (size_t)m);
            }
        }
        char method[16] = {}, path[512] = {};
        if (sscanf(req.c_str(), "%15s %511s", method, path) == 2) {
            char* q = strchr(path, '?');
            if (q) *q = '\0';
            if (strcmp(path, "/api/stats") == 0) {
                std::string body;
                EnterCriticalSection(&g_json_cs);
                body = g_json_snapshot;
                LeaveCriticalSection(&g_json_cs);
                send_http(cs, 200, "OK", "application/json; charset=utf-8", body);
            } else if (strcmp(path, "/api/moe") == 0) {
                std::string mp = g_cfg.moe_json_path.empty()
                    ? (g_cfg.data_dir + "\\evals\\results\\moe_inspect_latest.json")
                    : g_cfg.moe_json_path;
                std::string mjson = read_text_shared(mp);
                if (!mjson.empty() && mjson[0] == '{') {
                    send_http(cs, 200, "OK", "application/json; charset=utf-8", mjson);
                } else {
                    send_http(cs, 200, "OK", "application/json; charset=utf-8", "{\"available\":false}");
                }
            } else if (strcmp(path, "/api/chat") == 0 && strcmp(method, "POST") == 0) {
                size_t hdr_end2 = req.find("\r\n\r\n");
                std::string body = (hdr_end2 != std::string::npos) ? req.substr(hdr_end2 + 4) : "";
                send_http(cs, 200, "OK", "application/json; charset=utf-8", run_chat_generate(body));
            } else if (strcmp(path, "/api/chat") == 0 && strcmp(method, "OPTIONS") == 0) {
                send_http(cs, 204, "No Content", "text/plain", "");
            } else if (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0) {
                std::string ipath = g_cfg.web_dir;
                if (!ipath.empty() && ipath.back() != '/' && ipath.back() != '\\') ipath.push_back('/');
                ipath += "index.html";
                std::string html = read_text_shared(ipath);
                if (!html.empty()) {
                    send_http(cs, 200, "OK", "text/html; charset=utf-8", html);
                } else {
                    send_http(cs, 404, "Not Found", "text/plain", "index.html not found in " + ipath);
                }
            } else if (strcmp(path, "/styles.css") == 0 ||
           (strncmp(path, "/app", 4) == 0 && is_safe_filename(path + 1, ".js"))) {
                std::string apath = g_cfg.web_dir;
                if (!apath.empty() && apath.back() != '/' && apath.back() != '\\') apath.push_back('/');
                apath += (path + 1);
                std::string asset = read_text_shared(apath);
                if (!asset.empty()) {
                    const char* ct = (strcmp(path, "/styles.css") == 0)
                        ? "text/css; charset=utf-8"
                        : "application/javascript; charset=utf-8";
                    send_http(cs, 200, "OK", ct, asset);
                } else {
                    send_http(cs, 404, "Not Found", "text/plain", "Asset not found");
                }
            } else if (strcmp(path, "/favicon.ico") == 0) {
                send_http(cs, 204, "No Content", "image/x-icon", "");
            } else {
                send_http(cs, 404, "Not Found", "text/plain", "Not Found");
            }
        }
    }
    closesocket(cs);
    return 0;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) g_cfg.port = atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) g_cfg.host = argv[++i];
        else if (a == "--web-dir" && i + 1 < argc) g_cfg.web_dir = argv[++i];
        else if (a == "--log" && i + 1 < argc) g_cfg.log_path = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) g_cfg.models_dir = argv[++i];
        else if (a == "--data-dir" && i + 1 < argc) g_cfg.data_dir = argv[++i];
        else if (a == "--shale-exe" && i + 1 < argc) g_cfg.shale_exe = argv[++i];
        else if (a == "--moe-json" && i + 1 < argc) g_cfg.moe_json_path = argv[++i];
        else if (a == "--tok-per-step" && i + 1 < argc) g_cfg.tok_per_step = strtoull(argv[++i], nullptr, 10);
    }

    WSADATA wsa = {};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[MON] WSAStartup failed.\n");
        return 1;
    }

    g_start_tick = GetTickCount64();
    g_lan_ip = detect_lan_ip();
    InitializeCriticalSection(&g_json_cs);
    InitializeCriticalSection(&g_chat_cs);

    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) {
        fprintf(stderr, "[MON] socket() failed.\n");
        return 1;
    }
    int yes = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&yes, sizeof(yes));

    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)g_cfg.port);
    if (g_cfg.host == "0.0.0.0") addr.sin_addr.s_addr = INADDR_ANY;
    else inet_pton(AF_INET, g_cfg.host.c_str(), &addr.sin_addr);

    if (bind(ls, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(ls, 32) != 0) {
        fprintf(stderr, "[MON] bind/listen failed on %s:%d (err=%d)\n", g_cfg.host.c_str(), g_cfg.port, WSAGetLastError());
        closesocket(ls);
        return 1;
    }

    HANDLE ht = CreateThread(nullptr, 0, telemetry_thread, nullptr, 0, nullptr);
    printf("[SHALE-MONITOR] Desktop RDNA 3 Utilization & Training Monitor\n");
    printf("  Local URL  : http://localhost:%d\n", g_cfg.port);
    printf("  LAN URL    : http://%s:%d\n", g_lan_ip.c_str(), g_cfg.port);
    printf("  Log File   : %s\n", g_cfg.log_path.c_str());
    printf("  Models Dir : %s\n", g_cfg.models_dir.c_str());
    printf("  Web Dir    : %s\n", g_cfg.web_dir.c_str());
    fflush(stdout);

    while (!g_stop.load()) {
        SOCKET cs = accept(ls, nullptr, nullptr);
        if (cs == INVALID_SOCKET) break;
        HANDLE hc = CreateThread(nullptr, 0, client_thread, (LPVOID)(uintptr_t)cs, 0, nullptr);
        if (hc) CloseHandle(hc);
        else closesocket(cs);
    }

    g_stop.store(true);
    closesocket(ls);
    shutdown_chat_server();
    if (ht) { WaitForSingleObject(ht, 3000); CloseHandle(ht); }
    DeleteCriticalSection(&g_chat_cs);
    DeleteCriticalSection(&g_json_cs);
    WSACleanup();
    return 0;
}
