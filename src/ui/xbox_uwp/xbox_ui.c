#include "ui/xbox_uwp/xbox_ui.h"
#include "ui/xbox_uwp/font8x16.h"
#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_log.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* BGRA32 colors (little-endian 0xAARRGGBB -> B,G,R,A in memory) */
#define COL_BG         0xFF0E1117u
#define COL_PANEL      0xFF161B22u
#define COL_PANEL_ALT  0xFF1C222Bu
#define COL_CHART_BG   0xFF0B0F14u
#define COL_GRID       0xFF1C2533u
#define COL_BORDER     0xFF2D3542u
#define COL_ACCENT     0xFF2EA043u
#define COL_ACCENT_HI  0xFF3FB950u
#define COL_AMBER      0xFFD29922u
#define COL_RED        0xFFF85149u
#define COL_CYAN       0xFF58A6FFu
#define COL_TEXT       0xFFE6EDF3u
#define COL_MUTED      0xFF8B949Eu
#define COL_SEL_BG     0xFF1F3A2Au

/* Windows 11 Task Manager Palette */
#define TM_CPU_LINE    0xFF38BDF8u
#define TM_CPU_FILL    0xFF132D3Eu
#define TM_MEM_LINE    0xFFA855F7u
#define TM_MEM_FILL    0xFF28183Cu
#define TM_GPU_LINE    0xFF22C55Eu
#define TM_GPU_FILL    0xFF112D1Du
#define TM_SHALE_LINE  0xFFF59E0Bu
#define TM_SHALE_FILL  0xFF36250Eu
#define TM_BW_LINE     0xFFF472B6u
#define TM_BW_FILL     0xFF3B182Eu
#define TM_NET_LINE    0xFF2DD4BFu
#define TM_NET_FILL    0xFF103330u

static int g_tab = 0; /* 0=Dashboard, 1=Performance, 2=Models&Chat, 3=Train, 4=Logs, 5=File I/O */
static int g_dash_row = 0;
static int g_perf_sel = 0; /* 0=CPU, 1=Memory, 2=GPU 0, 3=Shale */
static int g_chat_focus = 0;
static int g_train_focus = 0;
static int g_preset_idx = 0;
static int g_osk_open = 0;
static int g_osk_row = 1;
static int g_osk_col = 0;
static int g_osk_shift = 0;
static int g_log_scroll = 0;
static int g_io_scroll = 0;
static XboxRunnerSnapshot g_ui_snap;

typedef struct {
    int  ttl;
    int  level;
    char title[48];
    char detail[128];
} ActiveToast;
static ActiveToast g_active_toasts[2];
static uint32_t    g_last_toast_seq = 0;
#if defined(_WIN32)
static volatile LONG g_req_tab = -1;
static volatile LONG g_req_perf_sel = -1;
#else
static volatile int g_req_tab = -1;
static volatile int g_req_perf_sel = -1;
#endif

static const char* g_presets[4] = {
    "Once upon a time, there was a little ",
    "User: What is 2 + 2?\nAssistant: ",
    "User: Tell me a short story about a robot.\nAssistant: ",
    "The quick brown fox jumps over "
};

static const char* g_osk_lower[4][10] = {
    {"1","2","3","4","5","6","7","8","9","0"},
    {"q","w","e","r","t","y","u","i","o","p"},
    {"a","s","d","f","g","h","j","k","l",":"},
    {"z","x","c","v","b","n","m",",",".","?"}
};

static const char* g_osk_upper[4][10] = {
    {"!","@","#","$","%","^","&","*","(",")"},
    {"Q","W","E","R","T","Y","U","I","O","P"},
    {"A","S","D","F","G","H","J","K","L","-"},
    {"Z","X","C","V","B","N","M","/","_","\""}
};

static void fill_rect(uint32_t* fb, int w, int h, int x, int y, int rw, int rh, uint32_t col) {
    if (x < 0) { rw += x; x = 0; }
    if (y < 0) { rh += y; y = 0; }
    if (x + rw > w) rw = w - x;
    if (y + rh > h) rh = h - y;
    if (rw <= 0 || rh <= 0) return;
    for (int j = 0; j < rh; j++) {
        uint32_t* row = fb + (size_t)(y + j) * w + x;
        for (int i = 0; i < rw; i++) row[i] = col;
    }
}

static void draw_border(uint32_t* fb, int w, int h, int x, int y, int rw, int rh, uint32_t col) {
    fill_rect(fb, w, h, x, y, rw, 1, col);
    fill_rect(fb, w, h, x, y + rh - 1, rw, 1, col);
    fill_rect(fb, w, h, x, y, 1, rh, col);
    fill_rect(fb, w, h, x + rw - 1, y, 1, rh, col);
}

static void draw_line_2px(uint32_t* fb, int w, int h, int x0, int y0, int x1, int y1, uint32_t col) {
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    for (;;) {
        if (x0 >= 0 && x0 < w && y0 >= 0 && y0 < h) fb[(size_t)y0 * w + x0] = col;
        if (x0 >= 0 && x0 < w && y0 + 1 >= 0 && y0 + 1 < h) fb[(size_t)(y0 + 1) * w + x0] = col;
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static void draw_char(uint32_t* fb, int w, int h, int x, int y, char ch, uint32_t fg) {
    unsigned char uc = (unsigned char)ch;
    if (uc < 32 || uc > 126) uc = '?';
    const uint8_t* glyph = g_font8x16[uc - 32];
    for (int r = 0; r < 16; r++) {
        int py = y + r;
        if (py < 0 || py >= h) continue;
        uint8_t bits = glyph[r];
        if (!bits) continue;
        uint32_t* row = fb + (size_t)py * w;
        for (int c = 0; c < 8; c++) {
            int px = x + c;
            if (px >= 0 && px < w && (bits & (0x80u >> c))) row[px] = fg;
        }
    }
}

static void draw_text(uint32_t* fb, int w, int h, int x, int y, const char* s, uint32_t fg) {
    if (!s) return;
    int cx = x;
    for (size_t i = 0; s[i]; i++) {
        if (s[i] == '\n') { cx = x; y += 18; continue; }
        if (cx + 8 > w) break;
        draw_char(fb, w, h, cx, y, s[i], fg);
        cx += 8;
    }
}

static void draw_text_wrapped(uint32_t* fb, int w, int h, int x, int y, int max_cols, int max_rows, const char* s, uint32_t fg) {
    if (!s || max_cols <= 0 || max_rows <= 0) return;
    size_t len = strlen(s);
    int total_lines = 1, col = 0;
    for (size_t i = 0; i < len; i++) {
        if (s[i] == '\r') continue;
        if (s[i] == '\n' || col >= max_cols) { total_lines++; col = (s[i] == '\n') ? 0 : 1; }
        else col++;
    }
    int skip_lines = (total_lines > max_rows) ? (total_lines - max_rows) : 0;
    int cur_line = 0;
    col = 0;
    for (size_t i = 0; i < len; i++) {
        char ch = s[i];
        if (ch == '\r') continue;
        if (ch == '\n') { cur_line++; col = 0; continue; }
        if (col >= max_cols) { cur_line++; col = 0; }
        if (cur_line >= skip_lines && (cur_line - skip_lines) < max_rows) {
            draw_char(fb, w, h, x + col * 8, y + (cur_line - skip_lines) * 18, ch, fg);
        }
        col++;
    }
}

/* Windows 11 Task Manager Graph Renderer */
static void draw_tm_graph(uint32_t* fb, int w, int h, int x, int y, int gw, int gh,
                          const float* samples, int head, int count, float max_val,
                          uint32_t line_col, uint32_t fill_col, const char* title, const char* subtitle) {
    fill_rect(fb, w, h, x, y, gw, gh, COL_CHART_BG);

    /* Subtle scrolling 10x4 gridlines */
    int gx_step = gw / 10;
    int gy_step = gh / 4;
    int shift_px = (gx_step > 0) ? ((head * 3) % gx_step) : 0;
    for (int gx = gw - shift_px; gx > 0; gx -= (gx_step > 0 ? gx_step : 1)) {
        fill_rect(fb, w, h, x + gx, y, 1, gh, COL_GRID);
    }
    for (int r = 1; r < 4; r++) {
        fill_rect(fb, w, h, x, y + r * gy_step, gw, 1, COL_GRID);
    }

    if (samples && count > 1 && max_val > 0.0f) {
        int n = XBOX_PERF_SAMPLES;
        int prev_px = -1, prev_py = -1;
        for (int i = 0; i < n; i++) {
            int s_idx = (head + i) % n;
            float val = (i >= n - count) ? samples[s_idx] : 0.0f;
            if (val < 0.0f) val = 0.0f;
            if (val > max_val) val = max_val;

            int px = x + (i * (gw - 2)) / (n - 1);
            int py = y + gh - 2 - (int)((val / max_val) * (float)(gh - 22));
            if (py < y + 18) py = y + 18;
            if (py > y + gh - 2) py = y + gh - 2;

            if (prev_px >= 0) {
                /* Tinted area fill */
                int seg_w = px - prev_px;
                if (seg_w < 1) seg_w = 1;
                for (int fx = prev_px; fx <= px; fx++) {
                    float t = (px > prev_px) ? (float)(fx - prev_px) / (float)(px - prev_px) : 0.0f;
                    int fy = (int)((float)prev_py + t * (float)(py - prev_py));
                    if (fy < y + gh - 1) fill_rect(fb, w, h, fx, fy, 1, (y + gh - 1) - fy, fill_col);
                }
                draw_line_2px(fb, w, h, prev_px, prev_py, px, py, line_col);
            }
            prev_px = px;
            prev_py = py;
        }
    }

    draw_border(fb, w, h, x, y, gw, gh, line_col);
    if (title && title[0]) draw_text(fb, w, h, x + 8, y + 4, title, COL_TEXT);
    if (subtitle && subtitle[0]) {
        int slen = (int)strlen(subtitle) * 8;
        draw_text(fb, w, h, x + gw - slen - 8, y + 4, subtitle, line_col);
    }
}

static float latest_sample(const float* arr, int head, int count) {
    if (!arr || count <= 0) return 0.0f;
    int idx = (head + XBOX_PERF_SAMPLES - 1) % XBOX_PERF_SAMPLES;
    return arr[idx];
}

static void apply_pending_view(void) {
#if defined(_WIN32)
    LONG rt = InterlockedExchange(&g_req_tab, -1);
    LONG rp = InterlockedExchange(&g_req_perf_sel, -1);
#else
    int rt = g_req_tab; g_req_tab = -1;
    int rp = g_req_perf_sel; g_req_perf_sel = -1;
#endif
    if (rt >= 0 && rt < 6) {
        g_tab = (int)rt;
        g_osk_open = 0;
    }
    if (rp >= 0 && rp < 4) {
        g_perf_sel = (int)rp;
    }
}

void xbox_ui_set_tab(int tab, int perf_sel) {
#if defined(_WIN32)
    if (perf_sel >= 0 && perf_sel < 4) InterlockedExchange(&g_req_perf_sel, (LONG)perf_sel);
    if (tab >= 0 && tab < 6) InterlockedExchange(&g_req_tab, (LONG)tab);
#else
    if (perf_sel >= 0 && perf_sel < 4) g_req_perf_sel = perf_sel;
    if (tab >= 0 && tab < 6) g_req_tab = tab;
#endif
}

static int str_eq_ci(const char* a, const char* b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
        a++; b++;
    }
    return *a == '\0' && *b == '\0';
}

int xbox_ui_set_view(const char* name) {
    if (!name || !name[0]) return -1;
    const char* s = name;
    if (strncmp(s, "--view=", 7) == 0) s += 7;
    else if (strncmp(s, "view=", 5) == 0) s += 5;
    if (strncmp(s, "shale://", 8) == 0) s += 8;
    while (*s == '/') s++;
    char buf[64];
    size_t j = 0;
    while (s[j] && s[j] != '/' && s[j] != '?' && s[j] != ' ' && j + 1 < sizeof(buf)) {
        buf[j] = s[j];
        j++;
    }
    buf[j] = '\0';
    if (!buf[0]) return -1;

    if (str_eq_ci(buf, "dashboard") || str_eq_ci(buf, "dash") || str_eq_ci(buf, "home") || str_eq_ci(buf, "0")) {
        xbox_ui_set_tab(0, -1); return 0;
    }
    if (str_eq_ci(buf, "performance") || str_eq_ci(buf, "perf") || str_eq_ci(buf, "1")) {
        xbox_ui_set_tab(1, 0); return 0;
    }
    if (str_eq_ci(buf, "perf-cpu") || str_eq_ci(buf, "cpu")) {
        xbox_ui_set_tab(1, 0); return 0;
    }
    if (str_eq_ci(buf, "perf-mem") || str_eq_ci(buf, "memory") || str_eq_ci(buf, "mem")) {
        xbox_ui_set_tab(1, 1); return 0;
    }
    if (str_eq_ci(buf, "perf-membw") || str_eq_ci(buf, "membw") || str_eq_ci(buf, "bw")) {
        xbox_ui_set_tab(1, 2); return 0;
    }
    if (str_eq_ci(buf, "perf-gpu") || str_eq_ci(buf, "gpu")) {
        xbox_ui_set_tab(1, 3); return 0;
    }
    if (str_eq_ci(buf, "perf-net") || str_eq_ci(buf, "net") || str_eq_ci(buf, "network")) {
        xbox_ui_set_tab(1, 4); return 0;
    }
    if (str_eq_ci(buf, "perf-shale") || str_eq_ci(buf, "shale")) {
        xbox_ui_set_tab(1, 5); return 0;
    }
    if (str_eq_ci(buf, "chat") || str_eq_ci(buf, "models") || str_eq_ci(buf, "2")) {
        xbox_ui_set_tab(2, -1); return 0;
    }
    if (str_eq_ci(buf, "train") || str_eq_ci(buf, "3")) {
        xbox_ui_set_tab(3, -1); return 0;
    }
    if (str_eq_ci(buf, "logs") || str_eq_ci(buf, "log") || str_eq_ci(buf, "4")) {
        xbox_ui_set_tab(4, -1); return 0;
    }
    if (str_eq_ci(buf, "io") || str_eq_ci(buf, "files") || str_eq_ci(buf, "fileio") || str_eq_ci(buf, "file-io") || str_eq_ci(buf, "5")) {
        xbox_ui_set_tab(5, -1); return 0;
    }
    return -1;
}

void xbox_ui_init(void) {
    g_tab = 0;
    g_dash_row = 0;
    g_perf_sel = 0;
    g_chat_focus = 0;
    g_train_focus = 0;
    g_osk_open = 0;
    apply_pending_view();
}

void xbox_ui_handle_pad(const XboxPadEvents* pad) {
    apply_pending_view();
    if (!pad) return;
    xbox_runner_get_snapshot(&g_ui_snap);

    if (pad->lb) { g_tab = (g_tab + 5) % 6; g_osk_open = 0; }
    if (pad->rb) { g_tab = (g_tab + 1) % 6; g_osk_open = 0; }

    if (g_tab == 2 && pad->x) {
        g_osk_open = !g_osk_open;
        return;
    }

    if (g_osk_open && g_tab == 2) {
        if (pad->up)    g_osk_row = (g_osk_row + 3) % 4;
        if (pad->down)  g_osk_row = (g_osk_row + 1) % 4;
        if (pad->left)  g_osk_col = (g_osk_col + 9) % 10;
        if (pad->right) g_osk_col = (g_osk_col + 1) % 10;
        if (pad->a) {
            const char* key = g_osk_shift ? g_osk_upper[g_osk_row][g_osk_col] : g_osk_lower[g_osk_row][g_osk_col];
            xbox_runner_prompt_append_char(key[0]);
        }
        if (pad->y)     xbox_runner_prompt_append_char(' ');
        if (pad->b)     xbox_runner_prompt_backspace();
        if (pad->view)  g_osk_shift = !g_osk_shift;
        if (pad->start) {
            g_osk_open = 0;
            xbox_runner_start_job(XBOX_JOB_GENERATE, NULL, NULL, NULL, NULL, NULL, 0, 0);
        }
        return;
    }

    if (pad->b && g_ui_snap.busy) {
        xbox_runner_request_stop();
        return;
    }

    if (g_tab == 0) {
        if (pad->up)   g_dash_row = (g_dash_row + 4) % 5;
        if (pad->down) g_dash_row = (g_dash_row + 1) % 5;
        if (pad->a) {
            if (g_dash_row == 0) xbox_runner_start_job(XBOX_JOB_SELF_TEST, NULL, NULL, NULL, NULL, NULL, 0, 0);
            else if (g_dash_row == 1) xbox_runner_start_job(XBOX_JOB_BENCH_SHAPES, NULL, NULL, NULL, NULL, NULL, 0, 0);
            else if (g_dash_row == 2) xbox_runner_start_job(XBOX_JOB_BENCH, NULL, NULL, NULL, NULL, NULL, 0, 0);
            else if (g_dash_row == 3) xbox_runner_start_job(XBOX_JOB_VERIFY, NULL, NULL, NULL, NULL, NULL, 0, 0);
            else if (g_dash_row == 4) xbox_runner_rescan_files();
        }
        if (pad->start) xbox_runner_start_job(XBOX_JOB_SELF_TEST, NULL, NULL, NULL, NULL, NULL, 0, 0);
    } else if (g_tab == 1) {
        if (pad->up)   g_perf_sel = (g_perf_sel + 4) % 5;
        if (pad->down) g_perf_sel = (g_perf_sel + 1) % 5;
    } else if (g_tab == 2) {
        if (pad->up)   g_chat_focus = (g_chat_focus + 7) % 8;
        if (pad->down) g_chat_focus = (g_chat_focus + 1) % 8;
        if (pad->left || pad->right) {
            int d = pad->right ? 1 : -1;
            if (g_chat_focus == 0)      xbox_runner_select_model(g_ui_snap.sel_model + d);
            else if (g_chat_focus == 1) xbox_runner_select_bpe(g_ui_snap.sel_bpe + d);
            else if (g_chat_focus == 2) xbox_runner_cycle_backend(d);
            else if (g_chat_focus == 3) xbox_runner_adjust_threads(d);
            else if (g_chat_focus == 4) xbox_runner_cycle_max_tokens(d);
            else if (g_chat_focus == 5) xbox_runner_cycle_chat_temp(d);
            else if (g_chat_focus == 7) {
                g_preset_idx = (g_preset_idx + d + 4) % 4;
                xbox_runner_set_prompt(g_presets[g_preset_idx]);
            }
        }
        if (pad->a) {
            if (g_chat_focus == 4)      xbox_runner_cycle_max_tokens(1);
            else if (g_chat_focus == 5) xbox_runner_cycle_chat_temp(1);
            else if (g_chat_focus == 6) xbox_runner_start_job(XBOX_JOB_GENERATE, NULL, NULL, NULL, NULL, NULL, 0, 0);
            else if (g_chat_focus == 7) xbox_runner_set_prompt(g_presets[g_preset_idx]);
        }
        if (pad->y)     xbox_runner_clear_transcript();
        if (pad->start) xbox_runner_start_job(XBOX_JOB_GENERATE, NULL, NULL, NULL, NULL, NULL, 0, 0);
    } else if (g_tab == 3) {
        if (pad->up)   g_train_focus = (g_train_focus + 9) % 10;
        if (pad->down) g_train_focus = (g_train_focus + 1) % 10;
        if (pad->left || pad->right) {
            int d = pad->right ? 1 : -1;
            if (g_train_focus == 0)      xbox_runner_select_corpus(g_ui_snap.sel_corpus + d);
            else if (g_train_focus == 1) xbox_runner_select_train_bpe(g_ui_snap.sel_train_bpe + d);
            else if (g_train_focus == 2) xbox_runner_cycle_train_size();
            else if (g_train_focus == 3) xbox_runner_cycle_train_steps(d * 50);
            else if (g_train_focus == 4) xbox_runner_toggle_train_qat();
            else if (g_train_focus == 5) xbox_runner_cycle_train_ga(d);
            else if (g_train_focus == 6) xbox_runner_toggle_train_dual();
        }
        if (pad->a) {
            if (g_train_focus == 2)      xbox_runner_cycle_train_size();
            else if (g_train_focus == 4) xbox_runner_toggle_train_qat();
            else if (g_train_focus == 5) xbox_runner_cycle_train_ga(1);
            else if (g_train_focus == 6) xbox_runner_toggle_train_dual();
            else if (g_train_focus == 7) xbox_runner_start_job(XBOX_JOB_TRAIN_CHECK, NULL, NULL, NULL, NULL, NULL, 0, 0);
            else if (g_train_focus == 8) xbox_runner_start_train_ex(NULL, NULL, g_ui_snap.train_size, g_ui_snap.train_steps, g_ui_snap.train_qat, g_ui_snap.train_grad_accum, g_ui_snap.train_dual, 0);
            else if (g_train_focus == 9) xbox_runner_start_job(XBOX_JOB_EVAL, NULL, NULL, NULL, NULL, NULL, 0, 0);
        }
        if (pad->start) xbox_runner_start_train_ex(NULL, NULL, g_ui_snap.train_size, g_ui_snap.train_steps, g_ui_snap.train_qat, g_ui_snap.train_grad_accum, g_ui_snap.train_dual, 0);
    } else if (g_tab == 4) {
        if (pad->up)   g_log_scroll += 5;
        if (pad->down) { g_log_scroll -= 5; if (g_log_scroll < 0) g_log_scroll = 0; }
        if (pad->a)    g_log_scroll = 0;
    } else if (g_tab == 5) {
        if (pad->up && g_io_scroll > 0) g_io_scroll--;
        if (pad->down && g_io_scroll + 10 < g_ui_snap.n_all_files) g_io_scroll++;
        if (pad->a) xbox_runner_rescan_files();
    }
}

void xbox_ui_handle_char(uint32_t ch) {
    if (g_tab == 2) {
        if (ch == 8) xbox_runner_prompt_backspace();
        else if (ch == 13) xbox_runner_start_job(XBOX_JOB_GENERATE, NULL, NULL, NULL, NULL, NULL, 0, 0);
        else if (ch >= 32 && ch <= 126) xbox_runner_prompt_append_char((char)ch);
    }
}

void xbox_ui_handle_key(int vk_code) {
    if (vk_code >= '1' && vk_code <= '5' && g_tab != 2) g_tab = vk_code - '1';
    else if (vk_code == 0x74 /* VK_F5 */) xbox_runner_rescan_files();
    else if (vk_code == 0x09 /* VK_TAB */) { g_tab = (g_tab + 1) % 5; g_osk_open = 0; }
    else if (vk_code == 0x1B /* VK_ESCAPE */) { g_osk_open = 0; xbox_runner_request_stop(); }
}

static void render_osk_overlay(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap) {
    int ox = 240, oy = 330, ow = 800, oh = 310;
    fill_rect(fb, w, h, ox, oy, ow, oh, 0xFF0B0E14u);
    draw_border(fb, w, h, ox, oy, ow, oh, COL_ACCENT_HI);
    draw_text(fb, w, h, ox + 16, oy + 12,
              "ON-SCREEN KEYBOARD (D-Pad: Move | A: Key | Y: Space | B: Back | View: Shift | Start: Run)", COL_CYAN);

    fill_rect(fb, w, h, ox + 16, oy + 36, ow - 32, 30, COL_PANEL_ALT);
    draw_border(fb, w, h, ox + 16, oy + 36, ow - 32, 30, COL_BORDER);
    char pview[96];
    snprintf(pview, sizeof(pview), "> %.86s_", snap->prompt);
    draw_text(fb, w, h, ox + 24, oy + 43, pview, COL_TEXT);

    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 10; c++) {
            int kx = ox + 30 + c * 74;
            int ky = oy + 82 + r * 52;
            int sel = (r == g_osk_row && c == g_osk_col);
            fill_rect(fb, w, h, kx, ky, 64, 42, sel ? COL_ACCENT : COL_PANEL);
            draw_border(fb, w, h, kx, ky, 64, 42, sel ? COL_TEXT : COL_BORDER);
            const char* label = g_osk_shift ? g_osk_upper[r][c] : g_osk_lower[r][c];
            draw_text(fb, w, h, kx + 28, ky + 13, label, COL_TEXT);
        }
    }
}

static void render_performance_tab(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap) {
    const XboxPerfHistory* ph = &snap->perf;
    float cur_cpu = latest_sample(ph->cpu_total_pct, ph->hist_head, ph->hist_count);
    float cur_mem = latest_sample(ph->mem_used_mb, ph->hist_head, ph->hist_count);
    float cur_bw  = latest_sample(ph->mem_bw_gbps, ph->hist_head, ph->hist_count);
    float cur_gpu = latest_sample(ph->gpu_compute_pct, ph->hist_head, ph->hist_count);
    float cur_vram = latest_sample(ph->gpu_vram_mb, ph->hist_head, ph->hist_count);
    float cur_net = latest_sample(ph->net_mb_s, ph->hist_head, ph->hist_count);
    float cur_tps = latest_sample(ph->tok_s_hist, ph->hist_head, ph->hist_count);
    float mem_lim = (ph->mem_limit_mb > 0) ? (float)ph->mem_limit_mb : 5120.0f;

    /* Left Resource List (Win11 Task Manager style - 5 resources; DDR3 BW coupled with Memory) */
    if (g_perf_sel >= 5) g_perf_sel = 4;
    const char* rnames[5] = { "CPU (Jaguar 6C)", "Memory (DDR3)", "GPU 0 (GCN 1.1)", "Network (LAN)", "Shale Engine" };
    uint32_t rcols[5]  = { TM_CPU_LINE, TM_MEM_LINE, TM_GPU_LINE, TM_NET_LINE, TM_SHALE_LINE };
    uint32_t rfills[5] = { TM_CPU_FILL, TM_MEM_FILL, TM_GPU_FILL, TM_NET_FILL, TM_SHALE_FILL };
    const float* rarrs[5] = { ph->cpu_total_pct, ph->mem_used_mb, ph->gpu_compute_pct, ph->net_mb_s, ph->tok_s_hist };
    float rmaxs[5] = { 100.0f, mem_lim, 100.0f, 10.0f, 100.0f };
    for (int i = 0; i < ph->hist_count; i++) {
        float nv = ph->net_mb_s[i];
        float tv = ph->tok_s_hist[i];
        if (nv > rmaxs[3]) rmaxs[3] = nv * 1.2f;
        if (tv > rmaxs[4]) rmaxs[4] = tv * 1.2f;
    }

    char rsubs[5][64];
    snprintf(rsubs[0], 64, "%.1f%% | 1.75 GHz", cur_cpu);
    snprintf(rsubs[1], 64, "%.0f MB | %.1f GB/s", cur_mem, cur_bw);
    snprintf(rsubs[2], 64, "%.1f%% | %.0f MB", cur_gpu, cur_vram);
    snprintf(rsubs[3], 64, "%.2f MB/s | %d act", cur_net, snap->io_active_count);
    snprintf(rsubs[4], 64, "%.1f tok/s", cur_tps);

    for (int i = 0; i < 5; i++) {
        int cy = 128 + i * 102;
        int sel = (g_perf_sel == i);
        fill_rect(fb, w, h, 64, cy, 300, 96, sel ? COL_PANEL_ALT : COL_PANEL);
        draw_border(fb, w, h, 64, cy, 300, 96, sel ? rcols[i] : COL_BORDER);
        draw_tm_graph(fb, w, h, 70, cy + 16, 86, 64, rarrs[i], ph->hist_head, ph->hist_count,
                      rmaxs[i], rcols[i], rfills[i], "", "");
        draw_text(fb, w, h, 166, cy + 20, rnames[i], sel ? COL_TEXT : COL_MUTED);
        draw_text(fb, w, h, 166, cy + 48, rsubs[i], rcols[i]);
    }

    /* Right Detail Pane */
    int dx = 380, dy = 128, dw = 836, dh = 506;
    fill_rect(fb, w, h, dx, dy, dw, dh, COL_PANEL_ALT);
    draw_border(fb, w, h, dx, dy, dw, dh, COL_BORDER);

    char info[256];
    if (g_perf_sel == 0) {
        draw_text(fb, w, h, dx + 16, dy + 14, "CPU: AMD Jaguar x86-64 (Xbox One S, 2x 4-Core Clusters)", TM_CPU_LINE);
        int cw = 260, ch = 128;
        for (int c = 0; c < 6; c++) {
            int col = c % 3, row = c / 3;
            int gx = dx + 16 + col * (cw + 12);
            int gy = dy + 44 + row * (ch + 16);
            char ct[32], cs[24];
            snprintf(ct, sizeof(ct), "Core %d (L2:%d)", c, (c < 4) ? 0 : 1);
            float cv = latest_sample(ph->cpu_core_pct[c], ph->hist_head, ph->hist_count);
            snprintf(cs, sizeof(cs), "%.0f%%", cv);
            draw_tm_graph(fb, w, h, gx, gy, cw, ch, ph->cpu_core_pct[c], ph->hist_head, ph->hist_count,
                          100.0f, TM_CPU_LINE, TM_CPU_FILL, ct, cs);
        }
        snprintf(info, sizeof(info), "Utilization: %.1f%% | Threads: %d/6 | ISA: AVX1 + F16C + SSSE3 + BMI1 | L1d: 32KB | L2: 2x2MB",
                 cur_cpu, snap->num_threads);
        draw_text(fb, w, h, dx + 16, dy + 350, info, COL_TEXT);
        draw_text(fb, w, h, dx + 16, dy + 378, "Cluster 0 (Cores 0-3): Exclusive UWP Game Cores (Shared 2MB L2)", COL_MUTED);
        draw_text(fb, w, h, dx + 16, dy + 400, "Cluster 1 (Cores 4-5): Shared Game Cores (64B L2-padded barrier active)", COL_MUTED);
    } else if (g_perf_sel == 1) {
        draw_text(fb, w, h, dx + 16, dy + 14, "Memory & Bus: Unified DDR3-2133 (5120 MB Game Mode | 68.3 GB/s Peak)", TM_MEM_LINE);
        char msub[48], bsub[48];
        snprintf(msub, sizeof(msub), "%.0f / %.0f MB", cur_mem, mem_lim);
        snprintf(bsub, sizeof(bsub), "%.2f / 68.3 GB/s", cur_bw);
        draw_tm_graph(fb, w, h, dx + 16, dy + 48, dw - 32, 165, ph->mem_used_mb, ph->hist_head, ph->hist_count,
                      mem_lim, TM_MEM_LINE, TM_MEM_FILL, "AppMemoryUsage (Windows.System.MemoryManager)", msub);
        draw_tm_graph(fb, w, h, dx + 16, dy + 226, dw - 32, 165, ph->mem_bw_gbps, ph->hist_head, ph->hist_count,
                      68.3f, TM_BW_LINE, TM_BW_FILL, "DDR3-2133 Bus Bandwidth (68.3 GB/s Peak)", bsub);
        snprintf(info, sizeof(info), "In Use: %.1f / %u MB (%s) | Bus: %.2f GB/s (%.1f%%)",
                 cur_mem, ph->mem_limit_mb, (ph->mem_limit_mb >= 3000u) ? "Game Mode 5GB" : "App Mode",
                 cur_bw, (cur_bw / 68.3f) * 100.0f);
        draw_text(fb, w, h, dx + 16, dy + 410, info, COL_TEXT);
        snprintf(info, sizeof(info), "Session Peak BW: %.2f GB/s (%.1f%% of 68.3 GB/s DDR3-2133)",
                 ph->mem_bw_peak_gbps, (ph->mem_bw_peak_gbps / 68.3f) * 100.0f);
        draw_text(fb, w, h, dx + 16, dy + 436, info, COL_MUTED);
    } else if (g_perf_sel == 2) {
        draw_text(fb, w, h, dx + 16, dy + 14, "GPU 0: AMD GCN 1.1 Durango (12 CUs / 768 Shaders @ 914 MHz)", TM_GPU_LINE);
        char gsub[32], vsub[32];
        snprintf(gsub, sizeof(gsub), "%.1f%%", cur_gpu);
        snprintf(vsub, sizeof(vsub), "%.0f / %u MB", cur_vram, ph->gpu_budget_mb);
        draw_tm_graph(fb, w, h, dx + 16, dy + 48, dw - 32, 165, ph->gpu_compute_pct, ph->hist_head, ph->hist_count,
                      100.0f, TM_GPU_LINE, TM_GPU_FILL, "D3D12 Compute Queue Utilization", gsub);
        draw_tm_graph(fb, w, h, dx + 16, dy + 226, dw - 32, 165, ph->gpu_vram_mb, ph->hist_head, ph->hist_count,
                      (float)(ph->gpu_budget_mb > 0 ? ph->gpu_budget_mb : 4096u),
                      TM_GPU_LINE, TM_GPU_FILL, "DXGI Video Memory Usage", vsub);
        snprintf(info, sizeof(info), "Adapter: %s | D3D12 HW: %s | Compute: SM 5.1 Wave64",
                 snap->hw.gpu_name, snap->hw.d3d12_hw_ok ? "ACTIVE" : "OFF (App Mode)");
        draw_text(fb, w, h, dx + 16, dy + 410, info, COL_TEXT);
    } else if (g_perf_sel == 3) {
        draw_text(fb, w, h, dx + 16, dy + 14, "Network: LAN HTTP Control & Parallel Transfer Throughput", TM_NET_LINE);
        char nsub[48];
        snprintf(nsub, sizeof(nsub), "%.2f MB/s", cur_net);
        draw_tm_graph(fb, w, h, dx + 16, dy + 48, dw - 32, 300, ph->net_mb_s, ph->hist_head, ph->hist_count,
                      rmaxs[3], TM_NET_LINE, TM_NET_FILL, "LAN Receive Throughput (/upload & /fetch MB/s)", nsub);
        snprintf(info, sizeof(info), "Current: %.2f MB/s | Peak: %.2f MB/s | Active Transfers: %d/4 | Total Rx: %.1f MB",
                 cur_net, ph->net_peak_mb_s, snap->io_active_count, ph->net_total_mb);
        draw_text(fb, w, h, dx + 16, dy + 372, info, COL_TEXT);
        snprintf(info, sizeof(info), "LAN Endpoint: http://%s:%d/ (Multithreaded max=16)",
                 snap->hw.lan_ip[0] ? snap->hw.lan_ip : "0.0.0.0",
                 snap->hw.http_port > 0 ? snap->hw.http_port : 8080);
        draw_text(fb, w, h, dx + 16, dy + 398, info, COL_CYAN);
    } else {
        draw_text(fb, w, h, dx + 16, dy + 14, "Shale Runtime Throughput & Sparsity", TM_SHALE_LINE);
        char ssub[32];
        snprintf(ssub, sizeof(ssub), "%.2f tok/s", cur_tps);
        draw_tm_graph(fb, w, h, dx + 16, dy + 48, dw - 32, 300, ph->tok_s_hist, ph->hist_head, ph->hist_count,
                      rmaxs[4], TM_SHALE_LINE, TM_SHALE_FILL, "Tokens / Second", ssub);
        snprintf(info, sizeof(info), "Job: %s | Last Speed: %.2f tok/s | FFN Sparsity: %.1f%% | Gen Tokens: %d",
                 xbox_job_name(snap->active_job), snap->last_tok_s, snap->last_sparsity * 100.0, snap->gen_tokens);
        draw_text(fb, w, h, dx + 16, dy + 372, info, COL_TEXT);
        if (snap->train_split_cpu > 0) {
            snprintf(info, sizeof(info), "Hybrid Split: %dG+%dC | GPU: %.0f ms | CPU: %.0f ms",
                     snap->train_split_gpu, snap->train_split_cpu, snap->train_gpu_ms, snap->train_cpu_ms);
            draw_text(fb, w, h, dx + 16, dy + 398, info, COL_CYAN);
        }
    }
}

void xbox_ui_render(uint32_t* fb, int w, int h, int frame_idx) {
    apply_pending_view();
    xbox_runner_get_snapshot(&g_ui_snap);
    fill_rect(fb, w, h, 0, 0, w, h, COL_BG);

    /* Top bar */
    fill_rect(fb, w, h, 48, 20, 1184, 44, COL_PANEL);
    draw_border(fb, w, h, 48, 20, 1184, 44, COL_BORDER);
    draw_text(fb, w, h, 64, 34, "SHALE // XBOX ONE S", COL_ACCENT_HI);

    const char* mode_badge = g_ui_snap.hw.d3d12_hw_ok ? "D3D12 HW (GAME)" : "APP MODE (NO D3D12)";
    draw_text(fb, w, h, 244, 34, mode_badge, g_ui_snap.hw.d3d12_hw_ok ? COL_ACCENT_HI : COL_AMBER);

    float cur_cpu = latest_sample(g_ui_snap.perf.cpu_total_pct, g_ui_snap.perf.hist_head, g_ui_snap.perf.hist_count);
    float cur_gpu = latest_sample(g_ui_snap.perf.gpu_compute_pct, g_ui_snap.perf.hist_head, g_ui_snap.perf.hist_count);
    float cur_mem = latest_sample(g_ui_snap.perf.mem_used_mb, g_ui_snap.perf.hist_head, g_ui_snap.perf.hist_count);
    char top_stats[160];
    snprintf(top_stats, sizeof(top_stats), "CPU:%3.0f%% GPU:%3.0f%% RAM:%4.0fMB | http://%s:%d",
             cur_cpu, cur_gpu, cur_mem,
             g_ui_snap.hw.lan_ip[0] ? g_ui_snap.hw.lan_ip : "0.0.0.0",
             g_ui_snap.hw.http_port > 0 ? g_ui_snap.hw.http_port : 8080);
    draw_text(fb, w, h, 640, 34, top_stats, COL_CYAN);

    /* 6 Tabs */
    const char* tabs[6] = { "1: Dashboard", "2: Perf", "3: Chat", "4: Train", "5: Logs", "6: File I/O" };
    for (int i = 0; i < 6; i++) {
        int tx = 48 + i * 198;
        int active = (g_tab == i);
        fill_rect(fb, w, h, tx, 72, 194, 32, active ? COL_SEL_BG : COL_PANEL);
        draw_border(fb, w, h, tx, 72, 194, 32, active ? COL_ACCENT_HI : COL_BORDER);
        draw_text(fb, w, h, tx + 10, 80, tabs[i], active ? COL_TEXT : COL_MUTED);
    }

    /* Main content area */
    fill_rect(fb, w, h, 48, 114, 1184, 536, COL_PANEL);
    draw_border(fb, w, h, 48, 114, 1184, 536, COL_BORDER);

    if (g_tab == 0) {
        draw_text(fb, w, h, 72, 132, "SYSTEM & HARDWARE TELEMETRY", COL_CYAN);
        char line[256];
        snprintf(line, sizeof(line), "GPU Adapter : %s (VRAM %u MB / Shared %u MB)",
                 g_ui_snap.hw.gpu_name[0] ? g_ui_snap.hw.gpu_name : "Unknown", g_ui_snap.hw.gpu_vram_mb, g_ui_snap.hw.gpu_shared_mb);
        draw_text(fb, w, h, 72, 158, line, COL_TEXT);
        draw_text(fb, w, h, 72, 180, "CPU Target  : Xbox One S AMD Jaguar 1.75GHz (2x2MB L2, AVX1/F16C/SSSE3/BMI1)", COL_TEXT);
        snprintf(line, sizeof(line), "LocalFolder : %.100s", g_ui_snap.hw.local_dir);
        draw_text(fb, w, h, 72, 202, line, COL_MUTED);
        snprintf(line, sizeof(line), "Discovered  : %d .sil models | %d .silbpe tokenizers | %d .txt corpora",
                 g_ui_snap.n_models, g_ui_snap.n_bpes, g_ui_snap.n_corpora);
        draw_text(fb, w, h, 72, 224, line, COL_TEXT);
        snprintf(line, sizeof(line), "Last Speed  : %.2f tok/s | FFN Sparsity: %.1f%% | Gen Tokens: %d",
                 g_ui_snap.last_tok_s, g_ui_snap.last_sparsity * 100.0, g_ui_snap.gen_tokens);
        draw_text(fb, w, h, 72, 246, line, COL_ACCENT_HI);

        draw_text(fb, w, h, 72, 286, "QUICK ACTIONS (D-Pad Up/Down + A)", COL_CYAN);
        const char* actions[5] = {
            "Run Self-Test (--self-test)",
            "Run Industry Shape Benchmarks (--bench-shapes)",
            "Benchmark Selected .sil Model (--bench)",
            "Verify Selected .sil Model (--verify)",
            "Rescan LocalFolder for Models & Corpora"
        };
        for (int i = 0; i < 5; i++) {
            int ay = 314 + i * 40;
            int sel = (g_dash_row == i);
            fill_rect(fb, w, h, 72, ay, 600, 32, sel ? COL_SEL_BG : COL_PANEL_ALT);
            draw_border(fb, w, h, 72, ay, 600, 32, sel ? COL_ACCENT_HI : COL_BORDER);
            draw_text(fb, w, h, 88, ay + 8, actions[i], sel ? COL_TEXT : COL_MUTED);
        }

        draw_text(fb, w, h, 700, 286, "MAC LAN DEPLOY & UPLOAD", COL_CYAN);
        draw_text(fb, w, h, 700, 314, "Upload .sil / .silbpe / .txt from your Mac:", COL_TEXT);
        draw_text(fb, w, h, 700, 340, "python3 scripts/xbox_uwp/xbox_deploy.py \\", COL_MUTED);
        snprintf(line, sizeof(line), "  upload --ip %s model.sil", g_ui_snap.hw.lan_ip[0] ? g_ui_snap.hw.lan_ip : "<XBOX_IP>");
        draw_text(fb, w, h, 700, 360, line, COL_AMBER);
        draw_text(fb, w, h, 700, 396, "Or open the LAN Web UI in your Mac browser:", COL_TEXT);
        snprintf(line, sizeof(line), "http://%s:%d/", g_ui_snap.hw.lan_ip[0] ? g_ui_snap.hw.lan_ip : "<XBOX_IP>",
                 g_ui_snap.hw.http_port > 0 ? g_ui_snap.hw.http_port : 8080);
        draw_text(fb, w, h, 700, 418, line, COL_CYAN);
    } else if (g_tab == 1) {
        render_performance_tab(fb, w, h, &g_ui_snap);
    } else if (g_tab == 2) {
        const char* bnames[4] = { "d3d12 (GCN 1.1 GPU)", "jaguar_int8 (SSSE3 6C)", "jaguar (AVX1 FP32 6C)", "scalar (ISO C99)" };
        fill_rect(fb, w, h, 64, 128, 420, 506, COL_PANEL_ALT);
        draw_border(fb, w, h, 64, 128, 420, 506, COL_BORDER);
        draw_text(fb, w, h, 80, 142, "MODEL & ENGINE CONFIG", COL_CYAN);

        char row_txt[128];
        fill_rect(fb, w, h, 76, 174, 396, 54, (g_chat_focus == 0) ? COL_SEL_BG : COL_PANEL);
        draw_border(fb, w, h, 76, 174, 396, 54, (g_chat_focus == 0) ? COL_ACCENT_HI : COL_BORDER);
        if (g_ui_snap.sel_model >= 0 && g_ui_snap.sel_model < g_ui_snap.n_models) {
            const XboxFileEntry* me = &g_ui_snap.models[g_ui_snap.sel_model];
            snprintf(row_txt, sizeof(row_txt), "Model [%d/%d]: %.30s", g_ui_snap.sel_model + 1, g_ui_snap.n_models, me->name);
            draw_text(fb, w, h, 84, 182, row_txt, COL_TEXT);
            snprintf(row_txt, sizeof(row_txt), "d=%d L=%d %s (%.1f MB)",
                     me->d_model, me->n_layers, me->quant_name, (double)me->size_bytes / (1024.0 * 1024.0));
            draw_text(fb, w, h, 84, 204, row_txt, COL_MUTED);
        } else {
            draw_text(fb, w, h, 84, 192, "Model: (none in LocalFolder)", COL_AMBER);
        }

        int bpe_mismatch = (g_ui_snap.sel_model >= 0 && g_ui_snap.sel_model < g_ui_snap.n_models &&
                            g_ui_snap.sel_bpe >= 0 && g_ui_snap.sel_bpe < g_ui_snap.n_bpes &&
                            g_ui_snap.models[g_ui_snap.sel_model].vocab_size > 0 &&
                            g_ui_snap.bpes[g_ui_snap.sel_bpe].vocab_size > 0 &&
                            g_ui_snap.models[g_ui_snap.sel_model].vocab_size != g_ui_snap.bpes[g_ui_snap.sel_bpe].vocab_size);
        fill_rect(fb, w, h, 76, 238, 396, 40, (g_chat_focus == 1) ? COL_SEL_BG : COL_PANEL);
        draw_border(fb, w, h, 76, 238, 396, 40, bpe_mismatch ? COL_RED : ((g_chat_focus == 1) ? COL_ACCENT_HI : COL_BORDER));
        if (g_ui_snap.sel_bpe >= 0 && g_ui_snap.sel_bpe < g_ui_snap.n_bpes) {
            const XboxFileEntry* be = &g_ui_snap.bpes[g_ui_snap.sel_bpe];
            if (bpe_mismatch) {
                snprintf(row_txt, sizeof(row_txt), "BPE(V=%d!=%d): %.20s",
                         be->vocab_size, g_ui_snap.models[g_ui_snap.sel_model].vocab_size, be->name);
                draw_text(fb, w, h, 84, 250, row_txt, COL_RED);
            } else {
                snprintf(row_txt, sizeof(row_txt), "BPE(V=%d): %.28s", be->vocab_size, be->name);
                draw_text(fb, w, h, 84, 250, row_txt, COL_TEXT);
            }
        } else {
            draw_text(fb, w, h, 84, 250, "Tokenizer: (none .silbpe)", COL_AMBER);
        }

        fill_rect(fb, w, h, 76, 282, 396, 34, (g_chat_focus == 2) ? COL_SEL_BG : COL_PANEL);
        draw_border(fb, w, h, 76, 282, 396, 34, (g_chat_focus == 2) ? COL_ACCENT_HI : COL_BORDER);
        snprintf(row_txt, sizeof(row_txt), "Backend: < %s >", bnames[g_ui_snap.backend_idx % 4]);
        draw_text(fb, w, h, 84, 291, row_txt, COL_TEXT);

        fill_rect(fb, w, h, 76, 320, 396, 34, (g_chat_focus == 3) ? COL_SEL_BG : COL_PANEL);
        draw_border(fb, w, h, 76, 320, 396, 34, (g_chat_focus == 3) ? COL_ACCENT_HI : COL_BORDER);
        snprintf(row_txt, sizeof(row_txt), "Jaguar Threads: < %d / 6 >", g_ui_snap.num_threads);
        draw_text(fb, w, h, 84, 329, row_txt, COL_TEXT);

        fill_rect(fb, w, h, 76, 358, 396, 34, (g_chat_focus == 4) ? COL_SEL_BG : COL_PANEL);
        draw_border(fb, w, h, 76, 358, 396, 34, (g_chat_focus == 4) ? COL_ACCENT_HI : COL_BORDER);
        snprintf(row_txt, sizeof(row_txt), "Max Tokens: < %d >", g_ui_snap.max_new_tokens);
        draw_text(fb, w, h, 84, 367, row_txt, COL_TEXT);

        fill_rect(fb, w, h, 76, 396, 396, 34, (g_chat_focus == 5) ? COL_SEL_BG : COL_PANEL);
        draw_border(fb, w, h, 76, 396, 396, 34, (g_chat_focus == 5) ? COL_ACCENT_HI : COL_BORDER);
        snprintf(row_txt, sizeof(row_txt), (g_ui_snap.chat_temp <= 0.01f) ? "Temp: < 0.0 (Greedy) >" : "Temp: < %.1f >", g_ui_snap.chat_temp);
        draw_text(fb, w, h, 84, 405, row_txt, COL_TEXT);

        fill_rect(fb, w, h, 76, 434, 396, 34, (g_chat_focus == 6) ? COL_ACCENT : COL_PANEL);
        draw_border(fb, w, h, 76, 434, 396, 34, (g_chat_focus == 6) ? COL_TEXT : COL_BORDER);
        draw_text(fb, w, h, 84, 443, g_ui_snap.busy ? "Generating... (B to Stop)" : "Run Generation (A / Start)", COL_TEXT);

        fill_rect(fb, w, h, 76, 472, 396, 38, (g_chat_focus == 7) ? COL_SEL_BG : COL_PANEL);
        draw_border(fb, w, h, 76, 472, 396, 38, (g_chat_focus == 7) ? COL_ACCENT_HI : COL_BORDER);
        snprintf(row_txt, sizeof(row_txt), "Preset [%d/4]: %.32s", g_preset_idx + 1, g_presets[g_preset_idx]);
        draw_text(fb, w, h, 84, 483, row_txt, COL_MUTED);

        snprintf(row_txt, sizeof(row_txt), "Prefill: %.1f | Decode: %.1f tok/s",
                 g_ui_snap.last_prefill_tok_s, g_ui_snap.last_tok_s);
        draw_text(fb, w, h, 80, 522, row_txt, COL_ACCENT_HI);
        snprintf(row_txt, sizeof(row_txt), "Sparsity: %.1f%% | Gen: %d tok",
                 g_ui_snap.last_sparsity * 100.0, g_ui_snap.gen_tokens);
        draw_text(fb, w, h, 80, 544, row_txt, COL_TEXT);
        draw_text(fb, w, h, 80, 570, "Press X for Controller Keyboard", COL_CYAN);
        draw_text(fb, w, h, 80, 592, "Or type directly on USB Keyboard", COL_MUTED);

        fill_rect(fb, w, h, 500, 128, 716, 86, COL_PANEL_ALT);
        draw_border(fb, w, h, 500, 128, 716, 86, COL_BORDER);
        draw_text(fb, w, h, 514, 136, "PROMPT:", COL_CYAN);
        draw_text_wrapped(fb, w, h, 514, 156, 86, 3, g_ui_snap.prompt, COL_TEXT);

        fill_rect(fb, w, h, 500, 224, 716, 410, COL_PANEL_ALT);
        draw_border(fb, w, h, 500, 224, 716, 410, COL_BORDER);
        draw_text(fb, w, h, 514, 232, "STREAMING OUTPUT (Y: Clear):", COL_CYAN);
        draw_text_wrapped(fb, w, h, 514, 254, 86, 20,
                          g_ui_snap.transcript[0] ? g_ui_snap.transcript : "(Output will stream here token-by-token...)",
                          g_ui_snap.transcript[0] ? COL_TEXT : COL_MUTED);

        if (g_osk_open) render_osk_overlay(fb, w, h, &g_ui_snap);
    } else if (g_tab == 3) {
        draw_text(fb, w, h, 72, 132, "ON-CONSOLE GCN 1.1 DIRECT3D 12 TRAINING", COL_CYAN);
        char tline[128];

        /* Left config list */
        const char* c_name = (g_ui_snap.sel_corpus >= 0 && g_ui_snap.sel_corpus < g_ui_snap.n_corpora) ? g_ui_snap.corpora[g_ui_snap.sel_corpus].name : "(none .txt)";
        int has_tb = (g_ui_snap.sel_train_bpe >= 0 && g_ui_snap.sel_train_bpe < g_ui_snap.n_bpes);
        const char* b_name = has_tb ? g_ui_snap.bpes[g_ui_snap.sel_train_bpe].name : "(none .silbpe)";
        int32_t tb_vocab = has_tb ? g_ui_snap.bpes[g_ui_snap.sel_train_bpe].vocab_size : 0;
        int tok_ok = (has_tb && tb_vocab > 0 && tb_vocab <= 8192);
        char labels[10][96];
        snprintf(labels[0], 96, "Corpus    : < %.34s >", c_name);
        snprintf(labels[1], 96, "Tokenizer : < %.25s (%d) >", b_name, tb_vocab);
        snprintf(labels[2], 96, "Model Size: < Shale-%dM >", g_ui_snap.train_size);
        snprintf(labels[3], 96, "Steps     : < %d >", g_ui_snap.train_steps);
        snprintf(labels[4], 96, "Quantize  : < %s >", g_ui_snap.train_qat ? "BitNet T158 STE QAT" : "FP32");
        snprintf(labels[5], 96, "Grad Accum: < %d microbatches >", g_ui_snap.train_grad_accum);
        snprintf(labels[6], 96, "Hybrid    : < %s >", g_ui_snap.train_dual ? "GPU + Jaguar 5T (Auto)" : "GPU Only");
        snprintf(labels[7], 96, "Run GCN 1.1 Train-Check (SGEMM GFLOP/s)");
        snprintf(labels[8], 96, "Start On-Console GPU Training");
        snprintf(labels[9], 96, "Eval Selected Model (--eval)");

        for (int i = 0; i < 10; i++) {
            int ty = 158 + i * 38;
            int sel = (g_train_focus == i);
            int tok_warn = (i == 1 && has_tb && !tok_ok);
            uint32_t bcol = tok_warn ? COL_RED : (sel ? COL_ACCENT_HI : COL_BORDER);
            uint32_t tcol = tok_warn ? COL_RED : (sel ? COL_TEXT : COL_MUTED);
            fill_rect(fb, w, h, 72, ty, 460, 32, (i >= 7 && sel) ? COL_ACCENT : (sel ? COL_SEL_BG : COL_PANEL_ALT));
            draw_border(fb, w, h, 72, ty, 460, 32, bcol);
            draw_text(fb, w, h, 84, ty + 8, labels[i], tcol);
        }

        /* Right training loss chart */
        float max_l = 10.0f;
        for (int i = 0; i < g_ui_snap.train_loss_count; i++) {
            if (g_ui_snap.train_loss_hist[i] > max_l) max_l = g_ui_snap.train_loss_hist[i] * 1.1f;
        }
        if (g_ui_snap.train_val_loss > 0.0f) {
            snprintf(tline, sizeof(tline), "step %d/%d | loss %.4f | val %.4f (PPL %.1f) | %.0f tok/s",
                     g_ui_snap.train_cur_step, g_ui_snap.train_steps, g_ui_snap.train_loss,
                     g_ui_snap.train_val_loss, g_ui_snap.train_val_ppl, g_ui_snap.last_tok_s);
        } else {
            snprintf(tline, sizeof(tline), "step %d/%d | loss %.4f | %.0f tok/s",
                     g_ui_snap.train_cur_step, g_ui_snap.train_steps, g_ui_snap.train_loss, g_ui_snap.last_tok_s);
        }
        int lhead = (g_ui_snap.train_loss_count < XBOX_PERF_SAMPLES) ? g_ui_snap.train_loss_count : 0;
        draw_tm_graph(fb, w, h, 560, 166, 640, 310, g_ui_snap.train_loss_hist, lhead, g_ui_snap.train_loss_count,
                      max_l, TM_SHALE_LINE, TM_SHALE_FILL, "Training Cross-Entropy Loss (GCN 1.1 D3D12)", tline);
        if (g_ui_snap.train_split_cpu > 0) {
            snprintf(tline, sizeof(tline), "Hybrid Split: %dG+%dC | GPU: %.0f ms | CPU: %.0f ms",
                     g_ui_snap.train_split_gpu, g_ui_snap.train_split_cpu, g_ui_snap.train_gpu_ms, g_ui_snap.train_cpu_ms);
            draw_text(fb, w, h, 560, 494, tline, COL_CYAN);
        }
        if (has_tb && !tok_ok) {
            snprintf(tline, sizeof(tline), "WARNING: Tokenizer vocab=%d mismatches Shale-%dM (need <=8192, e.g. 4096)!",
                     tb_vocab, g_ui_snap.train_size);
            draw_text(fb, w, h, 560, 518, tline, COL_RED);
        } else {
            snprintf(tline, sizeof(tline), "Tokenizer OK (vocab=%d) -> shale_xbox_%dm_{fp32,q4,t158}.sil",
                     tb_vocab, g_ui_snap.train_size);
            draw_text(fb, w, h, 560, 518, tline, COL_MUTED);
        }
    } else if (g_tab == 4) {
        draw_text(fb, w, h, 64, 128, "LIVE SHALE CONSOLE (stdout / stderr)", COL_CYAN);
        static char log_buf[32768];
        int total_lines = 0;
        size_t llen = xbox_log_copy_lines(log_buf, sizeof(log_buf), 26 + g_log_scroll, &total_lines);
        if (g_log_scroll > 0 && llen > 0) {
            int trimmed = 0;
            size_t end = llen;
            while (end > 0 && trimmed < g_log_scroll) {
                end--;
                if (log_buf[end] == '\n') trimmed++;
            }
            if (end > 0) log_buf[end] = '\0';
            else g_log_scroll = 0;
        }
        draw_text_wrapped(fb, w, h, 64, 154, 142, 26, log_buf, COL_TEXT);
    } else {
        /* Tab 6: File I/O & LocalState Storage */
        int n_act = 0, first_slot = -1;
        double agg_mb_s = 0.0;
        for (int s = 0; s < XBOX_MAX_IO_SLOTS; s++) {
            if (g_ui_snap.io_active[s].active) {
                if (first_slot < 0) first_slot = s;
                agg_mb_s += g_ui_snap.io_active[s].mb_s;
                n_act++;
            }
        }
        char iohdr[128];
        if (n_act > 0) {
            snprintf(iohdr, sizeof(iohdr), "ACTIVE FILE I/O (%d active | %.1f MB/s)", n_act, agg_mb_s);
        } else {
            snprintf(iohdr, sizeof(iohdr), "ACTIVE FILE I/O & TRANSFERS");
        }
        draw_text(fb, w, h, 72, 128, iohdr, COL_CYAN);
        fill_rect(fb, w, h, 72, 152, 1136, 136, COL_PANEL_ALT);
        draw_border(fb, w, h, 72, 152, 1136, 136, (n_act > 0) ? COL_ACCENT_HI : COL_BORDER);
        if (n_act == 1 && first_slot >= 0) {
            const XboxIoEntry* ioe = &g_ui_snap.io_active[first_slot];
            char ioline[256];
            double done_mb = (double)ioe->bytes_done / (1024.0 * 1024.0);
            double tot_mb  = (double)ioe->bytes_total / (1024.0 * 1024.0);
            snprintf(ioline, sizeof(ioline), "[%s] %.48s  |  From: %.32s", ioe->op, ioe->name, ioe->source);
            draw_text(fb, w, h, 90, 170, ioline, COL_TEXT);
            if (ioe->bytes_total > 0) {
                double pct = (double)ioe->bytes_done / (double)ioe->bytes_total;
                if (pct > 1.0) pct = 1.0;
                snprintf(ioline, sizeof(ioline), "%.1f / %.1f MB (%.0f%%)  |  %.1f MB/s",
                         done_mb, tot_mb, pct * 100.0, ioe->mb_s);
                draw_text(fb, w, h, 90, 196, ioline, COL_ACCENT_HI);
                fill_rect(fb, w, h, 90, 230, 1098, 22, COL_CHART_BG);
                draw_border(fb, w, h, 90, 230, 1098, 22, COL_BORDER);
                fill_rect(fb, w, h, 92, 232, (int)(1094.0 * pct), 18, COL_ACCENT_HI);
            } else {
                snprintf(ioline, sizeof(ioline), "%.1f MB transferred  |  %.1f MB/s", done_mb, ioe->mb_s);
                draw_text(fb, w, h, 90, 196, ioline, COL_AMBER);
                fill_rect(fb, w, h, 90, 230, 1098, 22, COL_CHART_BG);
                draw_border(fb, w, h, 90, 230, 1098, 22, COL_BORDER);
                int px = 92 + ((frame_idx * 12) % 900);
                fill_rect(fb, w, h, px, 232, 194, 18, COL_CYAN);
            }
        } else if (n_act > 1) {
            int row = 0;
            for (int s = 0; s < XBOX_MAX_IO_SLOTS && row < 4; s++) {
                const XboxIoEntry* ioe = &g_ui_snap.io_active[s];
                if (!ioe->active) continue;
                int ry = 160 + row * 31;
                double done_mb = (double)ioe->bytes_done / (1024.0 * 1024.0);
                double tot_mb  = (double)ioe->bytes_total / (1024.0 * 1024.0);
                char ioline[160];
                if (ioe->bytes_total > 0) {
                    snprintf(ioline, sizeof(ioline), "[%-6.6s] %-24.24s %6.1f/%-6.1fMB %5.1fMB/s",
                             ioe->op, ioe->name, done_mb, tot_mb, ioe->mb_s);
                } else {
                    snprintf(ioline, sizeof(ioline), "[%-6.6s] %-24.24s %6.1fMB        %5.1fMB/s",
                             ioe->op, ioe->name, done_mb, ioe->mb_s);
                }
                draw_text(fb, w, h, 90, ry + 4, ioline, COL_TEXT);
                fill_rect(fb, w, h, 760, ry + 5, 428, 16, COL_CHART_BG);
                draw_border(fb, w, h, 760, ry + 5, 428, 16, COL_BORDER);
                if (ioe->bytes_total > 0) {
                    double pct = (double)ioe->bytes_done / (double)ioe->bytes_total;
                    if (pct > 1.0) pct = 1.0;
                    fill_rect(fb, w, h, 762, ry + 7, (int)(424.0 * pct), 12, COL_ACCENT_HI);
                } else {
                    int px = 762 + (((frame_idx * 10) + s * 60) % 330);
                    fill_rect(fb, w, h, px, ry + 7, 94, 12, COL_CYAN);
                }
                row++;
            }
        } else {
            draw_text(fb, w, h, 90, 184, "Idle - no active network fetch, upload, or model I/O.", COL_MUTED);
            draw_text(fb, w, h, 90, 214, "Parallel /upload & /fetch transfers (up to 4 concurrent bars), model loads, and saves appear here.", COL_MUTED);
        }

        /* Recent transfers (left) */
        fill_rect(fb, w, h, 72, 300, 558, 332, COL_PANEL_ALT);
        draw_border(fb, w, h, 72, 300, 558, 332, COL_BORDER);
        draw_text(fb, w, h, 88, 314, "RECENT TRANSFERS", COL_CYAN);
        if (g_ui_snap.io_hist_count == 0) {
            draw_text(fb, w, h, 88, 344, "(No completed transfers yet)", COL_MUTED);
        } else {
            for (int i = 0; i < g_ui_snap.io_hist_count && i < 8; i++) {
                const XboxIoEntry* he = &g_ui_snap.io_hist[i];
                char hline[128];
                snprintf(hline, sizeof(hline), "%-6s %-22.22s %6.1fMB %5.1fMB/s %s",
                         he->op, he->name, (double)he->bytes_done / (1024.0 * 1024.0),
                         he->mb_s, (he->status > 0) ? "OK" : "ERR");
                draw_text(fb, w, h, 88, 344 + i * 28, hline, (he->status > 0) ? COL_TEXT : COL_RED);
            }
        }

        /* LocalState storage (right) */
        fill_rect(fb, w, h, 650, 300, 558, 332, COL_PANEL_ALT);
        draw_border(fb, w, h, 650, 300, 558, 332, COL_BORDER);
        uint64_t tot_bytes = 0;
        for (int i = 0; i < g_ui_snap.n_all_files; i++) tot_bytes += g_ui_snap.all_files[i].size_bytes;
        char slhdr[128];
        snprintf(slhdr, sizeof(slhdr), "LOCALSTATE (%d files, %.1f MB) [A:Rescan]",
                 g_ui_snap.n_all_files, (double)tot_bytes / (1024.0 * 1024.0));
        draw_text(fb, w, h, 666, 314, slhdr, COL_CYAN);
        for (int i = 0; i < 10 && (g_io_scroll + i) < g_ui_snap.n_all_files; i++) {
            const XboxFileEntry* fe = &g_ui_snap.all_files[g_io_scroll + i];
            char fline[128];
            snprintf(fline, sizeof(fline), "%-34.34s %8.1f MB", fe->name, (double)fe->size_bytes / (1024.0 * 1024.0));
            draw_text(fb, w, h, 666, 344 + i * 26, fline, (fe->kind == 1) ? COL_TEXT : COL_MUTED);
        }
    }

    /* Cross-tab toast notifications (only shown when target_tab != g_tab) */
    if (g_ui_snap.toast_seq > g_last_toast_seq) {
        uint32_t start = (g_ui_snap.toast_seq > g_last_toast_seq + 4u) ? (g_ui_snap.toast_seq - 4u) : (g_last_toast_seq + 1u);
        for (uint32_t s = start; s <= g_ui_snap.toast_seq; s++) {
            const XboxToast* bt = &g_ui_snap.toasts[(s - 1u) & 3u];
            if (bt->seq == s && bt->target_tab != g_tab && bt->title[0]) {
                g_active_toasts[1] = g_active_toasts[0];
                g_active_toasts[0].ttl = 240;
                g_active_toasts[0].level = bt->level;
                snprintf(g_active_toasts[0].title, sizeof(g_active_toasts[0].title), "%s", bt->title);
                snprintf(g_active_toasts[0].detail, sizeof(g_active_toasts[0].detail), "%s", bt->detail);
            }
        }
        g_last_toast_seq = g_ui_snap.toast_seq;
    }
    int ty_off = 122;
    for (int ti = 0; ti < 2; ti++) {
        if (g_active_toasts[ti].ttl > 0) {
            g_active_toasts[ti].ttl--;
            uint32_t acol = (g_active_toasts[ti].level == 1) ? COL_ACCENT_HI : ((g_active_toasts[ti].level == 2) ? COL_RED : COL_CYAN);
            fill_rect(fb, w, h, 816, ty_off, 408, 52, COL_PANEL);
            draw_border(fb, w, h, 816, ty_off, 408, 52, acol);
            fill_rect(fb, w, h, 816, ty_off, 5, 52, acol);
            draw_text(fb, w, h, 830, ty_off + 8, g_active_toasts[ti].title, acol);
            draw_text(fb, w, h, 830, ty_off + 28, g_active_toasts[ti].detail, COL_TEXT);
            ty_off += 60;
        }
    }

    /* Footer */
    fill_rect(fb, w, h, 48, 658, 1184, 38, COL_PANEL);
    draw_border(fb, w, h, 48, 658, 1184, 38, COL_BORDER);
    const char* spin[4] = { "|", "/", "-", "\\" };
    char st_line[256];
    snprintf(st_line, sizeof(st_line), "[%s] %.78s",
             g_ui_snap.busy ? spin[(frame_idx / 6) & 3] : "*", g_ui_snap.status_text);
    draw_text(fb, w, h, 64, 669, st_line, g_ui_snap.busy ? COL_AMBER : COL_ACCENT_HI);
    draw_text(fb, w, h, 740, 669, "LB/RB:Tabs | D-Pad:Nav | A:Run | X:Keys | B:Stop", COL_MUTED);
}
