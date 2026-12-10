#include "ui/xbox_uwp/xbox_log.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static CRITICAL_SECTION g_log_cs;
static int              g_log_inited = 0;
static char             g_log_lines[XBOX_LOG_MAX_LINES][XBOX_LOG_LINE_LEN];
static int              g_log_head = 0;
static int              g_log_count = 0;
static uint64_t         g_log_seq = 0;
static char             g_cur_line[XBOX_LOG_LINE_LEN];
static int              g_cur_len = 0;

static HANDLE           g_log_thread = NULL;
static volatile LONG    g_log_stop = 0;
static FILE*            g_log_file = NULL;
static char             g_stdout_path[540] = {0};
static char             g_stderr_path[540] = {0};

static void noop_invalid_param(const wchar_t* expr, const wchar_t* func, const wchar_t* file,
                               unsigned int line, uintptr_t reserved) {
    (void)expr; (void)func; (void)file; (void)line; (void)reserved;
}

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
    g_log_seq++;
    if (g_log_file) {
        fwrite(g_log_lines[idx], 1, (size_t)len, g_log_file);
        fputc('\n', g_log_file);
        fflush(g_log_file);
    }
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

static void tail_one_file(const char* path, long long* off) {
    if (!path || !path[0]) return;
    wchar_t wpath[540];
    if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 540) <= 0) return;
    HANDLE h = CreateFile2(wpath, GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           OPEN_EXISTING, NULL);
    if (h == INVALID_HANDLE_VALUE) return;
    LARGE_INTEGER fsz;
    memset(&fsz, 0, sizeof(fsz));
    if (GetFileSizeEx(h, &fsz) && fsz.QuadPart > *off) {
        LARGE_INTEGER pos;
        memset(&pos, 0, sizeof(pos));
        pos.QuadPart = *off;
        if (SetFilePointerEx(h, pos, NULL, FILE_BEGIN)) {
            char buf[1024];
            while (*off < fsz.QuadPart) {
                long long rem = fsz.QuadPart - *off;
                DWORD want = (rem > (long long)(sizeof(buf) - 1)) ? (DWORD)(sizeof(buf) - 1) : (DWORD)rem;
                DWORD nr = 0;
                if (!ReadFile(h, buf, want, &nr, NULL) || nr == 0) break;
                buf[nr] = '\0';
                xbox_log_append_text(buf, (size_t)nr);
                OutputDebugStringA(buf);
                *off += (long long)nr;
            }
        }
    }
    CloseHandle(h);
}

static DWORD WINAPI log_reader_proc(LPVOID param) {
    (void)param;
    long long off_out = 0, off_err = 0;
    while (!InterlockedCompareExchange(&g_log_stop, 0, 0)) {
        tail_one_file(g_stdout_path, &off_out);
        tail_one_file(g_stderr_path, &off_err);
        Sleep(100);
    }
    tail_one_file(g_stdout_path, &off_out);
    tail_one_file(g_stderr_path, &off_err);
    return 0;
}

void xbox_log_init(void) {
    if (g_log_inited) return;
    _set_invalid_parameter_handler(noop_invalid_param);
    InitializeCriticalSection(&g_log_cs);
    g_log_inited = 1;
    g_log_head = 0;
    g_log_count = 0;
    g_log_seq = 0;
    g_cur_len = 0;
    g_log_stop = 0;
    xbox_log_printf("[XBOX] Shale log subsystem initialized.\n");
}

static int redirect_stream_shared(FILE* stream, const char* path) {
    if (!stream || !path || !path[0]) return 0;
    FILE* nul = NULL;
    freopen_s(&nul, "NUL", "w", stream);
    wchar_t wpath[540];
    if (MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath, 540) <= 0) return 0;
    HANDLE h = CreateFile2(wpath, GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           CREATE_ALWAYS, NULL);
    if (h == INVALID_HANDLE_VALUE) return 0;
    int fd = _open_osfhandle((intptr_t)h, _O_WRONLY | _O_TEXT);
    if (fd < 0) {
        CloseHandle(h);
        return 0;
    }
    int sfd = _fileno(stream);
    if (sfd >= 0) {
        _dup2(fd, sfd);
        _close(fd);
        setvbuf(stream, NULL, _IONBF, 0);
        return 1;
    }
    _close(fd);
    return 0;
}

void xbox_log_redirect_stdio(const char* dir_path) {
    if (!g_log_inited || !dir_path || !dir_path[0]) return;
    snprintf(g_stdout_path, sizeof(g_stdout_path), "%s\\shale_stdout.log", dir_path);
    snprintf(g_stderr_path, sizeof(g_stderr_path), "%s\\shale_stderr.log", dir_path);
    int ok_out = redirect_stream_shared(stdout, g_stdout_path);
    int ok_err = redirect_stream_shared(stderr, g_stderr_path);
    if (ok_out) {
        printf("[XBOX] stdio redirected to %s (err=%d)\n", g_stdout_path, ok_err);
        fflush(stdout);
    } else {
        xbox_log_printf("[XBOX] stdio redirect failed for %s\n", g_stdout_path);
    }
    if (!g_log_thread) {
        g_log_thread = CreateThread(NULL, 0, log_reader_proc, NULL, 0, NULL);
    }
}

void xbox_log_set_file(const char* path) {
    if (!g_log_inited || !path || !path[0]) return;
    EnterCriticalSection(&g_log_cs);
    if (g_log_file) {
        fclose(g_log_file);
        g_log_file = NULL;
    }
    g_log_file = _fsopen(path, "w", _SH_DENYNO);
    if (g_log_file) {
        for (int i = 0; i < g_log_count; i++) {
            int idx = (g_log_head + i) % XBOX_LOG_MAX_LINES;
            fprintf(g_log_file, "%s\n", g_log_lines[idx]);
        }
        fflush(g_log_file);
    }
    LeaveCriticalSection(&g_log_cs);
}

void xbox_log_shutdown(void) {
    if (!g_log_inited) return;
    InterlockedExchange(&g_log_stop, 1);
    if (g_log_thread) {
        WaitForSingleObject(g_log_thread, 500);
        CloseHandle(g_log_thread);
        g_log_thread = NULL;
    }
    EnterCriticalSection(&g_log_cs);
    if (g_log_file) { fclose(g_log_file); g_log_file = NULL; }
    LeaveCriticalSection(&g_log_cs);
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

uint64_t xbox_log_get_seq(void) {
    if (!g_log_inited) return 0;
    EnterCriticalSection(&g_log_cs);
    uint64_t s = g_log_seq;
    LeaveCriticalSection(&g_log_cs);
    return s;
}

size_t xbox_log_copy_since(uint64_t since_seq, char* out_buf, size_t out_buf_size, uint64_t* out_next_seq) {
    if (!g_log_inited || !out_buf || out_buf_size == 0) {
        if (out_next_seq) *out_next_seq = 0;
        return 0;
    }
    EnterCriticalSection(&g_log_cs);
    uint64_t cur_seq = g_log_seq;
    uint64_t oldest_seq = (cur_seq > (uint64_t)g_log_count) ? (cur_seq - (uint64_t)g_log_count) : 0;
    size_t pos = 0;
    if (since_seq <= cur_seq) {
        uint64_t start_seq = (since_seq < oldest_seq) ? oldest_seq : since_seq;
        int start_off = (int)(start_seq - oldest_seq);
        for (int i = start_off; i < g_log_count; i++) {
            int idx = (g_log_head + i) % XBOX_LOG_MAX_LINES;
            size_t ll = strlen(g_log_lines[idx]);
            if (pos + ll + 2 >= out_buf_size) break;
            memcpy(out_buf + pos, g_log_lines[idx], ll);
            pos += ll;
            out_buf[pos++] = '\n';
        }
    }
    out_buf[pos] = '\0';
    if (out_next_seq) *out_next_seq = cur_seq;
    LeaveCriticalSection(&g_log_cs);
    return pos;
}
