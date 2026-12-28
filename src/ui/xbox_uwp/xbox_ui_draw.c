#include "ui/xbox_uwp/xbox_ui_internal.h"
#include "ui/xbox_uwp/font8x16.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char* g_xbox_ui_presets[4] = {
    "Once upon a time, there was a little ",
    "User: What is 2 + 2?\nAssistant: ",
    "User: Tell me a short story about a robot.\nAssistant: ",
    "The quick brown fox jumps over "
};

const char* g_xbox_ui_osk_lower[4][10] = {
    {"1","2","3","4","5","6","7","8","9","0"},
    {"q","w","e","r","t","y","u","i","o","p"},
    {"a","s","d","f","g","h","j","k","l",":"},
    {"z","x","c","v","b","n","m",",",".","?"}
};

const char* g_xbox_ui_osk_upper[4][10] = {
    {"!","@","#","$","%","^","&","*","(",")"},
    {"Q","W","E","R","T","Y","U","I","O","P"},
    {"A","S","D","F","G","H","J","K","L","-"},
    {"Z","X","C","V","B","N","M","/","_","\""}
};

void xbox_ui_fill_rect(uint32_t* fb, int w, int h, int x, int y, int rw, int rh, uint32_t col) {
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

void xbox_ui_draw_border(uint32_t* fb, int w, int h, int x, int y, int rw, int rh, uint32_t col) {
    xbox_ui_fill_rect(fb, w, h, x, y, rw, 1, col);
    xbox_ui_fill_rect(fb, w, h, x, y + rh - 1, rw, 1, col);
    xbox_ui_fill_rect(fb, w, h, x, y, 1, rh, col);
    xbox_ui_fill_rect(fb, w, h, x + rw - 1, y, 1, rh, col);
}

void xbox_ui_draw_line_2px(uint32_t* fb, int w, int h, int x0, int y0, int x1, int y1, uint32_t col) {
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

void xbox_ui_draw_char(uint32_t* fb, int w, int h, int x, int y, char ch, uint32_t fg) {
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

void xbox_ui_draw_text(uint32_t* fb, int w, int h, int x, int y, const char* s, uint32_t fg) {
    if (!s) return;
    int cx = x;
    for (size_t i = 0; s[i]; i++) {
        if (s[i] == '\n') { cx = x; y += 18; continue; }
        if (cx + 8 > w) break;
        xbox_ui_draw_char(fb, w, h, cx, y, s[i], fg);
        cx += 8;
    }
}

void xbox_ui_draw_text_wrapped(uint32_t* fb, int w, int h, int x, int y, int max_cols, int max_rows, const char* s, uint32_t fg) {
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
            xbox_ui_draw_char(fb, w, h, x + col * 8, y + (cur_line - skip_lines) * 18, ch, fg);
        }
        col++;
    }
}

/* Windows 11 Task Manager Graph Renderer */
void xbox_ui_draw_tm_graph(uint32_t* fb, int w, int h, int x, int y, int gw, int gh,
                           const float* samples, int head, int count, float max_val,
                           uint32_t line_col, uint32_t fill_col, const char* title, const char* subtitle) {
    xbox_ui_fill_rect(fb, w, h, x, y, gw, gh, COL_CHART_BG);

    /* Subtle scrolling 10x4 gridlines */
    int gx_step = gw / 10;
    int gy_step = gh / 4;
    int shift_px = (gx_step > 0) ? ((head * 3) % gx_step) : 0;
    for (int gx = gw - shift_px; gx > 0; gx -= (gx_step > 0 ? gx_step : 1)) {
        xbox_ui_fill_rect(fb, w, h, x + gx, y, 1, gh, COL_GRID);
    }
    for (int r = 1; r < 4; r++) {
        xbox_ui_fill_rect(fb, w, h, x, y + r * gy_step, gw, 1, COL_GRID);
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
                int seg_w = px - prev_px;
                if (seg_w < 1) seg_w = 1;
                for (int fx = prev_px; fx <= px; fx++) {
                    float t = (px > prev_px) ? (float)(fx - prev_px) / (float)(px - prev_px) : 0.0f;
                    int fy = (int)((float)prev_py + t * (float)(py - prev_py));
                    if (fy < y + gh - 1) xbox_ui_fill_rect(fb, w, h, fx, fy, 1, (y + gh - 1) - fy, fill_col);
                }
                xbox_ui_draw_line_2px(fb, w, h, prev_px, prev_py, px, py, line_col);
            }
            prev_px = px;
            prev_py = py;
        }
    }

    xbox_ui_draw_border(fb, w, h, x, y, gw, gh, line_col);
    if (title && title[0]) xbox_ui_draw_text(fb, w, h, x + 8, y + 4, title, COL_TEXT);
    if (subtitle && subtitle[0]) {
        int slen = (int)strlen(subtitle) * 8;
        xbox_ui_draw_text(fb, w, h, x + gw - slen - 8, y + 4, subtitle, line_col);
    }
}

float xbox_ui_latest_sample(const float* arr, int head, int count) {
    if (!arr || count <= 0) return 0.0f;
    int idx = (head + XBOX_PERF_SAMPLES - 1) % XBOX_PERF_SAMPLES;
    return arr[idx];
}

void xbox_ui_render_osk_overlay(uint32_t* fb, int w, int h, const XboxRunnerSnapshot* snap) {
    int ox = 240, oy = 330, ow = 800, oh = 310;
    xbox_ui_fill_rect(fb, w, h, ox, oy, ow, oh, 0xFF0B0E14u);
    xbox_ui_draw_border(fb, w, h, ox, oy, ow, oh, COL_ACCENT_HI);
    xbox_ui_draw_text(fb, w, h, ox + 16, oy + 12,
                      "ON-SCREEN KEYBOARD (D-Pad: Move | A: Key | Y: Space | B: Back | View: Shift | Start: Run)", COL_CYAN);

    xbox_ui_fill_rect(fb, w, h, ox + 16, oy + 36, ow - 32, 30, COL_PANEL_ALT);
    xbox_ui_draw_border(fb, w, h, ox + 16, oy + 36, ow - 32, 30, COL_BORDER);
    char pview[96];
    snprintf(pview, sizeof(pview), "> %.86s_", snap->prompt);
    xbox_ui_draw_text(fb, w, h, ox + 24, oy + 43, pview, COL_TEXT);

    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 10; c++) {
            int kx = ox + 30 + c * 74;
            int ky = oy + 82 + r * 52;
            int sel = (r == g_xbox_ui_osk_row && c == g_xbox_ui_osk_col);
            xbox_ui_fill_rect(fb, w, h, kx, ky, 64, 42, sel ? COL_ACCENT : COL_PANEL);
            xbox_ui_draw_border(fb, w, h, kx, ky, 64, 42, sel ? COL_TEXT : COL_BORDER);
            const char* label = g_xbox_ui_osk_shift ? g_xbox_ui_osk_upper[r][c] : g_xbox_ui_osk_lower[r][c];
            xbox_ui_draw_text(fb, w, h, kx + 28, ky + 13, label, COL_TEXT);
        }
    }
}
