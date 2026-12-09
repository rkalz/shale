#include "ui/xbox/xbox_log.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static CRITICAL_SECTION g_log_cs;
static int              g_log_inited = 0;
static char             g_log_lines[XBOX_LOG_MAX_LINES][XBOX_LOG_LINE_LEN];
static int              g_log_head = 0;
static int              g_log_count = 0;
static char             g_cur_line[XBOX_LOG_LINE_LEN];
static int              g_cur_len = 0;

static HANDLE           g_pipe_rd = INVALID_HANDLE_VALUE;
static int              g_pipe_wr_fd = -1;
static HANDLE           g_log_thread = NULL;
static volatile LONG    g_log_stop = 0;

static void push_line_locked(const char* line, int len) {
    if (len >= XBOX_LOG_LINE_LEN) len = XBOX_LOG_LINE_LEN - 1;
    int idx = (g_log_head + g_log_count) % XBOX_LOG_MAX_LINES;
    if (g_log_count == XBOX_LOG_MAX_LINES) {
        g_log_head = (g_log_head + 1) % XBOX_LOG_MAX_LINES;
    } else {
        g_log_count++;
    }
    memcpy(g_log_lines[idx], line, (size_t)len);
    g_log_lines[idx][len] = '\0';
}

void xbox_log_append_text(const char* text, size_t len) {
    if (!g_log_inited || !text || len == 0) return;
    EnterCriticalSection(&g_log_cs);
    for (size_t i = 0; i < len; i++) {
        char c = text[i];
        if (c == '\r') continue;
        if (c == '\n') {
            g_cur_line[g_cur_len] = '\0';
            push_line_locked(g_cur_line, g_cur_len);
            g_cur_len = 0;
        } else {
            if (g_cur_len < XBOX_LOG_LINE_LEN - 1) {
                g_cur_line[g_cur_len++] = c;
            } else {
                g_cur_line[g_cur_len] = '\0';
                push_line_locked(g_cur_line, g_cur_len);
                g_cur_len = 0;
                g_cur_line[g_cur_len++] = c;
            }
        }
    }
    LeaveCriticalSection(&g_log_cs);
}

void xbox_log_printf(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0) {
        if ((size_t)n >= sizeof(buf)) n = (int)(sizeof(buf) - 1);
        xbox_log_append_text(buf, (size_t)n);
        OutputDebugStringA(buf);
    }
}

static DWORD WINAPI log_reader_proc(LPVOID param) {
    (void)param;
    char buf[1024];
    while (!InterlockedCompareExchange(&g_log_stop, 0, 0)) {
        DWORD nr = 0;
        if (!ReadFile(g_pipe_rd, buf, (DWORD)(sizeof(buf) - 1), &nr, NULL) || nr == 0) break;
        buf[nr] = '\0';
        xbox_log_append_text(buf, (size_t)nr);
        OutputDebugStringA(buf);
    }
    return 0;
}

void xbox_log_init(void) {
    if (g_log_inited) return;
    InitializeCriticalSection(&g_log_cs);
    g_log_inited = 1;
    g_log_head = 0;
    g_log_count = 0;
    g_cur_len = 0;
    g_log_stop = 0;

    HANDLE hRd = INVALID_HANDLE_VALUE, hWr = INVALID_HANDLE_VALUE;
    if (CreatePipe(&hRd, &hWr, NULL, 65536)) {
        g_pipe_rd = hRd;
        g_pipe_wr_fd = _open_osfhandle((intptr_t)hWr, _O_BINARY);
        if (g_pipe_wr_fd >= 0) {
            _dup2(g_pipe_wr_fd, _fileno(stdout));
            _dup2(g_pipe_wr_fd, _fileno(stderr));
            setvbuf(stdout, NULL, _IONBF, 0);
            setvbuf(stderr, NULL, _IONBF, 0);
            g_log_thread = CreateThread(NULL, 0, log_reader_proc, NULL, 0, NULL);
        } else {
            CloseHandle(hWr);
            CloseHandle(hRd);
            g_pipe_rd = INVALID_HANDLE_VALUE;
        }
    }
    xbox_log_printf("[XBOX] Shale log subsystem initialized.\n");
}

void xbox_log_shutdown(void) {
    if (!g_log_inited) return;
    InterlockedExchange(&g_log_stop, 1);
    if (g_pipe_wr_fd >= 0) { _close(g_pipe_wr_fd); g_pipe_wr_fd = -1; }
    if (g_log_thread) {
        WaitForSingleObject(g_log_thread, 500);
        CloseHandle(g_log_thread);
        g_log_thread = NULL;
    }
    if (g_pipe_rd != INVALID_HANDLE_VALUE) { CloseHandle(g_pipe_rd); g_pipe_rd = INVALID_HANDLE_VALUE; }
    DeleteCriticalSection(&g_log_cs);
    g_log_inited = 0;
}

size_t xbox_log_copy_lines(char* out_buf, size_t out_buf_size, int max_lines, int* out_total_lines) {
    if (!g_log_inited || !out_buf || out_buf_size == 0) return 0;
    EnterCriticalSection(&g_log_cs);
    int total = g_log_count + (g_cur_len > 0 ? 1 : 0);
    if (out_total_lines) *out_total_lines = total;

    int want = g_log_count;
    if (max_lines > 0 && want > max_lines) want = max_lines;
    int start_off = g_log_count - want;

    size_t pos = 0;
    for (int i = 0; i < want; i++) {
        int idx = (g_log_head + start_off + i) % XBOX_LOG_MAX_LINES;
        size_t ll = strlen(g_log_lines[idx]);
        if (pos + ll + 2 >= out_buf_size) break;
        memcpy(out_buf + pos, g_log_lines[idx], ll);
        pos += ll;
        out_buf[pos++] = '\n';
    }
    if (g_cur_len > 0 && pos + (size_t)g_cur_len + 2 < out_buf_size) {
        memcpy(out_buf + pos, g_cur_line, (size_t)g_cur_len);
        pos += (size_t)g_cur_len;
        out_buf[pos++] = '\n';
    }
    out_buf[pos] = '\0';
    LeaveCriticalSection(&g_log_cs);
    return pos;
}
