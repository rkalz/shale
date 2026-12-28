#ifndef SHALE_XBOX_UI_INTERNAL_H
#define SHALE_XBOX_UI_INTERNAL_H

#include "ui/xbox_uwp/xbox_ui.h"
#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_log.h"

#include <stdint.h>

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

extern const char* g_xbox_ui_presets[4];
extern const char* g_xbox_ui_osk_lower[4][10];
extern const char* g_xbox_ui_osk_upper[4][10];

extern int g_xbox_ui_perf_sel;
extern int g_xbox_ui_chat_focus;
extern int g_xbox_ui_train_focus;
extern int g_xbox_ui_preset_idx;
extern int g_xbox_ui_osk_open;
extern int g_xbox_ui_osk_row;
extern int g_xbox_ui_osk_col;
extern int g_xbox_ui_osk_shift;
extern int g_xbox_ui_log_scroll;
extern int g_xbox_ui_io_scroll;

void xbox_ui_fill_rect(uint32_t* fb, int w, int h, int x, int y, int rw, int rh, uint32_t col);
void xbox_ui_draw_border(uint32_t* fb, int w, int h, int x, int y, int rw, int rh, uint32_t col);
void xbox_ui_draw_line_2px(uint32_t* fb, int w, int h, int x0, int y0, int x1, int y1, uint32_t col);
void xbox_ui_draw_char(uint32_t* fb, int w, int h, int x, int y, char ch, uint32_t fg);
void xbox_ui_draw_text(uint32_t* fb, int w, int h, int x, int y, const char* s, uint32_t fg);
void xbox_ui_draw_text_wrapped(uint32_t* fb, int w, int h, int x, int y, int max_cols, int max_rows, const char* s, uint32_t fg);
void xbox_ui_draw_tm_graph(uint32_t* fb, int w, int h, int x, int y, int gw, int gh,
                           const float* samples, int head, int count, float max_val,
                           uint32_t line_col, uint32_t fill_col, const char* title, const char* subtitle);
float xbox_ui_latest_sample(const float* arr, int head, int count);
void xbox_ui_render_osk_overlay(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap);

void xbox_ui_render_performance_tab(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap);
void xbox_ui_render_chat_tab(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap);
void xbox_ui_render_train_tab(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap);
void xbox_ui_render_logs_tab(uint32_t* fb, int w, int h);
void xbox_ui_render_io_tab(uint32_t* fb, int w, int h, int frame_idx, const XboxRunnerSnapshot* snap);

#endif
