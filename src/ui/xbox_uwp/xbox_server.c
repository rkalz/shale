#include "ui/xbox_uwp/xbox_server.h"
#include "ui/xbox_uwp/xbox_server_internal.h"
#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_log.h"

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

void xbox_srv_lock_replace(void) {
    EnterCriticalSection(&g_replace_cs);
}

void xbox_srv_unlock_replace(void) {
    LeaveCriticalSection(&g_replace_cs);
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
        xbox_srv_handle_upload(cs, query, hdr, hdr_end, total, content_len);
        closesocket(cs);
        return;
    }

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
        xbox_srv_send_http_parts(cs, 200, "text/html", g_xbox_index_parts, g_xbox_index_parts_count);
    } else if (strcmp(target, "/perf") == 0) {
        xbox_srv_handle_perf(cs);
    } else if (strcmp(target, "/status") == 0) {
        xbox_srv_handle_status(cs);
    } else if (strcmp(target, "/logs") == 0) {
        xbox_srv_handle_logs(cs, query);
    } else if (strcmp(target, "/models") == 0) {
        xbox_srv_handle_models(cs);
    } else if (strcmp(target, "/lan-catalog") == 0) {
        xbox_srv_handle_lan_catalog(cs, query);
    } else if (strcmp(target, "/download") == 0) {
        xbox_srv_handle_download(cs, query);
    } else if (strcmp(target, "/cso") == 0) {
        xbox_srv_handle_cso(cs, query);
    } else if (strcmp(target, "/fetch") == 0 && strcmp(method, "POST") == 0) {
        xbox_srv_handle_fetch(cs, body);
    } else if (strcmp(target, "/run") == 0 && strcmp(method, "POST") == 0) {
        xbox_srv_handle_run(cs, query, body);
    } else if (strcmp(target, "/view") == 0 && (strcmp(method, "POST") == 0 || strcmp(method, "GET") == 0)) {
        xbox_srv_handle_view(cs, query, body);
    } else {
        xbox_srv_send_http(cs, 404, "application/json", "{\"error\":\"not found\"}", 21);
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
    xbox_srv_detect_lan_ip(ip, sizeof(ip));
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
            xbox_srv_send_http(cs, 503, "application/json", "{\"error\":\"server busy\"}", 23);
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
