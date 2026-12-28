#include "ui/xbox_uwp/xbox_ui_internal.h"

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

static int g_tab = 0; /* 0=Dashboard, 1=Performance, 2=Models&Chat, 3=Train, 4=Logs, 5=File I/O */
static int g_dash_row = 0;
int g_xbox_ui_perf_sel = 0; /* 0=CPU, 1=Memory, 2=GPU 0, 3=Net, 4=Shale */
int g_xbox_ui_chat_focus = 0;
int g_xbox_ui_train_focus = 0;
int g_xbox_ui_preset_idx = 0;
int g_xbox_ui_osk_open = 0;
int g_xbox_ui_osk_row = 1;
int g_xbox_ui_osk_col = 0;
int g_xbox_ui_osk_shift = 0;
int g_xbox_ui_log_scroll = 0;
int g_xbox_ui_io_scroll = 0;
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
        g_xbox_ui_osk_open = 0;
    }
    if (rp >= 0 && rp < 4) {
        g_xbox_ui_perf_sel = (int)rp;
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
    g_xbox_ui_perf_sel = 0;
    g_xbox_ui_chat_focus = 0;
    g_xbox_ui_train_focus = 0;
    g_xbox_ui_osk_open = 0;
    apply_pending_view();
}

void xbox_ui_handle_pad(const XboxPadEvents* pad) {
    apply_pending_view();
    if (!pad) return;
    xbox_runner_get_snapshot(&g_ui_snap);

    if (pad->lb) { g_tab = (g_tab + 5) % 6; g_xbox_ui_osk_open = 0; }
    if (pad->rb) { g_tab = (g_tab + 1) % 6; g_xbox_ui_osk_open = 0; }

    if (g_tab == 2 && pad->x) {
        g_xbox_ui_osk_open = !g_xbox_ui_osk_open;
        return;
    }

    if (g_xbox_ui_osk_open && g_tab == 2) {
        if (pad->up)    g_xbox_ui_osk_row = (g_xbox_ui_osk_row + 3) % 4;
        if (pad->down)  g_xbox_ui_osk_row = (g_xbox_ui_osk_row + 1) % 4;
        if (pad->left)  g_xbox_ui_osk_col = (g_xbox_ui_osk_col + 9) % 10;
        if (pad->right) g_xbox_ui_osk_col = (g_xbox_ui_osk_col + 1) % 10;
        if (pad->a) {
            const char* key = g_xbox_ui_osk_shift
                ? g_xbox_ui_osk_upper[g_xbox_ui_osk_row][g_xbox_ui_osk_col]
                : g_xbox_ui_osk_lower[g_xbox_ui_osk_row][g_xbox_ui_osk_col];
            xbox_runner_prompt_append_char(key[0]);
        }
        if (pad->y)     xbox_runner_prompt_append_char(' ');
        if (pad->b)     xbox_runner_prompt_backspace();
        if (pad->view)  g_xbox_ui_osk_shift = !g_xbox_ui_osk_shift;
        if (pad->start) {
            g_xbox_ui_osk_open = 0;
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
        if (pad->up)   g_xbox_ui_perf_sel = (g_xbox_ui_perf_sel + 4) % 5;
        if (pad->down) g_xbox_ui_perf_sel = (g_xbox_ui_perf_sel + 1) % 5;
    } else if (g_tab == 2) {
        if (pad->up)   g_xbox_ui_chat_focus = (g_xbox_ui_chat_focus + 7) % 8;
        if (pad->down) g_xbox_ui_chat_focus = (g_xbox_ui_chat_focus + 1) % 8;
        if (pad->left || pad->right) {
            int d = pad->right ? 1 : -1;
            if (g_xbox_ui_chat_focus == 0)      xbox_runner_select_model(g_ui_snap.sel_model + d);
            else if (g_xbox_ui_chat_focus == 1) xbox_runner_select_bpe(g_ui_snap.sel_bpe + d);
            else if (g_xbox_ui_chat_focus == 2) xbox_runner_cycle_backend(d);
            else if (g_xbox_ui_chat_focus == 3) xbox_runner_adjust_threads(d);
            else if (g_xbox_ui_chat_focus == 4) xbox_runner_cycle_max_tokens(d);
            else if (g_xbox_ui_chat_focus == 5) xbox_runner_cycle_chat_temp(d);
            else if (g_xbox_ui_chat_focus == 7) {
                g_xbox_ui_preset_idx = (g_xbox_ui_preset_idx + d + 4) % 4;
                xbox_runner_set_prompt(g_xbox_ui_presets[g_xbox_ui_preset_idx]);
            }
        }
        if (pad->a) {
            if (g_xbox_ui_chat_focus == 4)      xbox_runner_cycle_max_tokens(1);
            else if (g_xbox_ui_chat_focus == 5) xbox_runner_cycle_chat_temp(1);
            else if (g_xbox_ui_chat_focus == 6) xbox_runner_start_job(XBOX_JOB_GENERATE, NULL, NULL, NULL, NULL, NULL, 0, 0);
            else if (g_xbox_ui_chat_focus == 7) xbox_runner_set_prompt(g_xbox_ui_presets[g_xbox_ui_preset_idx]);
        }
        if (pad->y)     xbox_runner_clear_transcript();
        if (pad->start) xbox_runner_start_job(XBOX_JOB_GENERATE, NULL, NULL, NULL, NULL, NULL, 0, 0);
    } else if (g_tab == 3) {
        if (pad->up)   g_xbox_ui_train_focus = (g_xbox_ui_train_focus + 9) % 10;
        if (pad->down) g_xbox_ui_train_focus = (g_xbox_ui_train_focus + 1) % 10;
        if (pad->left || pad->right) {
            int d = pad->right ? 1 : -1;
            if (g_xbox_ui_train_focus == 0)      xbox_runner_select_corpus(g_ui_snap.sel_corpus + d);
            else if (g_xbox_ui_train_focus == 1) xbox_runner_select_train_bpe(g_ui_snap.sel_train_bpe + d);
            else if (g_xbox_ui_train_focus == 2) xbox_runner_cycle_train_size();
            else if (g_xbox_ui_train_focus == 3) xbox_runner_cycle_train_steps(d * 50);
            else if (g_xbox_ui_train_focus == 4) xbox_runner_toggle_train_qat();
            else if (g_xbox_ui_train_focus == 5) xbox_runner_cycle_train_ga(d);
            else if (g_xbox_ui_train_focus == 6) xbox_runner_toggle_train_dual();
        }
        if (pad->a) {
            if (g_xbox_ui_train_focus == 2)      xbox_runner_cycle_train_size();
            else if (g_xbox_ui_train_focus == 4) xbox_runner_toggle_train_qat();
            else if (g_xbox_ui_train_focus == 5) xbox_runner_cycle_train_ga(1);
            else if (g_xbox_ui_train_focus == 6) xbox_runner_toggle_train_dual();
            else if (g_xbox_ui_train_focus == 7) xbox_runner_start_job(XBOX_JOB_TRAIN_CHECK, NULL, NULL, NULL, NULL, NULL, 0, 0);
            else if (g_xbox_ui_train_focus == 8) xbox_runner_start_train_ex(NULL, NULL, g_ui_snap.train_size, g_ui_snap.train_steps, g_ui_snap.train_qat, g_ui_snap.train_grad_accum, g_ui_snap.train_dual, 0);
            else if (g_xbox_ui_train_focus == 9) xbox_runner_start_job(XBOX_JOB_EVAL, NULL, NULL, NULL, NULL, NULL, 0, 0);
        }
        if (pad->start) xbox_runner_start_train_ex(NULL, NULL, g_ui_snap.train_size, g_ui_snap.train_steps, g_ui_snap.train_qat, g_ui_snap.train_grad_accum, g_ui_snap.train_dual, 0);
    } else if (g_tab == 4) {
        if (pad->up)   g_xbox_ui_log_scroll += 5;
        if (pad->down) { g_xbox_ui_log_scroll -= 5; if (g_xbox_ui_log_scroll < 0) g_xbox_ui_log_scroll = 0; }
        if (pad->a)    g_xbox_ui_log_scroll = 0;
    } else if (g_tab == 5) {
        if (pad->up && g_xbox_ui_io_scroll > 0) g_xbox_ui_io_scroll--;
        if (pad->down && g_xbox_ui_io_scroll + 10 < g_ui_snap.n_all_files) g_xbox_ui_io_scroll++;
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
    else if (vk_code == 0x09 /* VK_TAB */) { g_tab = (g_tab + 1) % 5; g_xbox_ui_osk_open = 0; }
    else if (vk_code == 0x1B /* VK_ESCAPE */) { g_xbox_ui_osk_open = 0; xbox_runner_request_stop(); }
}

static void render_dashboard_tab(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap) {
    xbox_ui_draw_text(fb, w, h, 72, 132, "SYSTEM & HARDWARE TELEMETRY", COL_CYAN);
    char line[256];
    snprintf(line, sizeof(line), "GPU Adapter : %s (VRAM %u MB / Shared %u MB)",
             snap->hw.gpu_name[0] ? snap->hw.gpu_name : "Unknown", snap->hw.gpu_vram_mb, snap->hw.gpu_shared_mb);
    xbox_ui_draw_text(fb, w, h, 72, 158, line, COL_TEXT);
    xbox_ui_draw_text(fb, w, h, 72, 180, "CPU Target  : Xbox One S AMD Jaguar 1.75GHz (2x2MB L2, AVX1/F16C/SSSE3/BMI1)", COL_TEXT);
    snprintf(line, sizeof(line), "LocalFolder : %.100s", snap->hw.local_dir);
    xbox_ui_draw_text(fb, w, h, 72, 202, line, COL_MUTED);
    snprintf(line, sizeof(line), "Discovered  : %d .sil models | %d .silbpe tokenizers | %d .txt corpora",
             snap->n_models, snap->n_bpes, snap->n_corpora);
    xbox_ui_draw_text(fb, w, h, 72, 224, line, COL_TEXT);
    snprintf(line, sizeof(line), "Last Speed  : %.2f tok/s | FFN Sparsity: %.1f%% | Gen Tokens: %d",
             snap->last_tok_s, snap->last_sparsity * 100.0, snap->gen_tokens);
    xbox_ui_draw_text(fb, w, h, 72, 246, line, COL_ACCENT_HI);

    xbox_ui_draw_text(fb, w, h, 72, 286, "QUICK ACTIONS (D-Pad Up/Down + A)", COL_CYAN);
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
        xbox_ui_fill_rect(fb, w, h, 72, ay, 600, 32, sel ? COL_SEL_BG : COL_PANEL_ALT);
        xbox_ui_draw_border(fb, w, h, 72, ay, 600, 32, sel ? COL_ACCENT_HI : COL_BORDER);
        xbox_ui_draw_text(fb, w, h, 88, ay + 8, actions[i], sel ? COL_TEXT : COL_MUTED);
    }

    xbox_ui_draw_text(fb, w, h, 700, 286, "MAC LAN DEPLOY & UPLOAD", COL_CYAN);
    xbox_ui_draw_text(fb, w, h, 700, 314, "Upload .sil / .silbpe / .txt from your Mac:", COL_TEXT);
    xbox_ui_draw_text(fb, w, h, 700, 340, "python3 scripts/xbox_uwp/xbox_deploy.py \\", COL_MUTED);
    snprintf(line, sizeof(line), "  upload --ip %s model.sil", snap->hw.lan_ip[0] ? snap->hw.lan_ip : "<XBOX_IP>");
    xbox_ui_draw_text(fb, w, h, 700, 360, line, COL_AMBER);
    xbox_ui_draw_text(fb, w, h, 700, 396, "Or open the LAN Web UI in your Mac browser:", COL_TEXT);
    snprintf(line, sizeof(line), "http://%s:%d/", snap->hw.lan_ip[0] ? snap->hw.lan_ip : "<XBOX_IP>",
             snap->hw.http_port > 0 ? snap->hw.http_port : 8080);
    xbox_ui_draw_text(fb, w, h, 700, 418, line, COL_CYAN);
}

void xbox_ui_render(uint32_t* fb, int w, int h, int frame_idx) {
    apply_pending_view();
    xbox_runner_get_snapshot(&g_ui_snap);
    xbox_ui_fill_rect(fb, w, h, 0, 0, w, h, COL_BG);

    xbox_ui_fill_rect(fb, w, h, 48, 20, 1184, 44, COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 48, 20, 1184, 44, COL_BORDER);
    xbox_ui_draw_text(fb, w, h, 64, 34, "SHALE // XBOX ONE S", COL_ACCENT_HI);

    const char* mode_badge = g_ui_snap.hw.d3d12_hw_ok ? "D3D12 HW (GAME)" : "APP MODE (NO D3D12)";
    xbox_ui_draw_text(fb, w, h, 244, 34, mode_badge, g_ui_snap.hw.d3d12_hw_ok ? COL_ACCENT_HI : COL_AMBER);

    float cur_cpu = xbox_ui_latest_sample(g_ui_snap.perf.cpu_total_pct, g_ui_snap.perf.hist_head, g_ui_snap.perf.hist_count);
    float cur_gpu = xbox_ui_latest_sample(g_ui_snap.perf.gpu_compute_pct, g_ui_snap.perf.hist_head, g_ui_snap.perf.hist_count);
    float cur_mem = xbox_ui_latest_sample(g_ui_snap.perf.mem_used_mb, g_ui_snap.perf.hist_head, g_ui_snap.perf.hist_count);
    char top_stats[160];
    snprintf(top_stats, sizeof(top_stats), "CPU:%3.0f%% GPU:%3.0f%% RAM:%4.0fMB | http://%s:%d",
             cur_cpu, cur_gpu, cur_mem,
             g_ui_snap.hw.lan_ip[0] ? g_ui_snap.hw.lan_ip : "0.0.0.0",
             g_ui_snap.hw.http_port > 0 ? g_ui_snap.hw.http_port : 8080);
    xbox_ui_draw_text(fb, w, h, 640, 34, top_stats, COL_CYAN);

    const char* tabs[6] = { "1: Dashboard", "2: Perf", "3: Chat", "4: Train", "5: Logs", "6: File I/O" };
    for (int i = 0; i < 6; i++) {
        int tx = 48 + i * 198;
        int active = (g_tab == i);
        xbox_ui_fill_rect(fb, w, h, tx, 72, 194, 32, active ? COL_SEL_BG : COL_PANEL);
        xbox_ui_draw_border(fb, w, h, tx, 72, 194, 32, active ? COL_ACCENT_HI : COL_BORDER);
        xbox_ui_draw_text(fb, w, h, tx + 10, 80, tabs[i], active ? COL_TEXT : COL_MUTED);
    }

    xbox_ui_fill_rect(fb, w, h, 48, 114, 1184, 536, COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 48, 114, 1184, 536, COL_BORDER);

    if (g_tab == 0) render_dashboard_tab(fb, w, h, &g_ui_snap);
    else if (g_tab == 1) xbox_ui_render_performance_tab(fb, w, h, &g_ui_snap);
    else if (g_tab == 2) xbox_ui_render_chat_tab(fb, w, h, &g_ui_snap);
    else if (g_tab == 3) xbox_ui_render_train_tab(fb, w, h, &g_ui_snap);
    else if (g_tab == 4) xbox_ui_render_logs_tab(fb, w, h);
    else xbox_ui_render_io_tab(fb, w, h, frame_idx, &g_ui_snap);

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
            xbox_ui_fill_rect(fb, w, h, 816, ty_off, 408, 52, COL_PANEL);
            xbox_ui_draw_border(fb, w, h, 816, ty_off, 408, 52, acol);
            xbox_ui_fill_rect(fb, w, h, 816, ty_off, 5, 52, acol);
            xbox_ui_draw_text(fb, w, h, 830, ty_off + 8, g_active_toasts[ti].title, acol);
            xbox_ui_draw_text(fb, w, h, 830, ty_off + 28, g_active_toasts[ti].detail, COL_TEXT);
            ty_off += 60;
        }
    }

    xbox_ui_fill_rect(fb, w, h, 48, 658, 1184, 38, COL_PANEL);
    xbox_ui_draw_border(fb, w, h, 48, 658, 1184, 38, COL_BORDER);
    const char* spin[4] = { "|", "/", "-", "\\" };
    char st_line[256];
    snprintf(st_line, sizeof(st_line), "[%s] %.78s",
             g_ui_snap.busy ? spin[(frame_idx / 6) & 3] : "*", g_ui_snap.status_text);
    xbox_ui_draw_text(fb, w, h, 64, 669, st_line, g_ui_snap.busy ? COL_AMBER : COL_ACCENT_HI);
    xbox_ui_draw_text(fb, w, h, 740, 669, "LB/RB:Tabs | D-Pad:Nav | A:Run | X:Keys | B:Stop", COL_MUTED);
}
