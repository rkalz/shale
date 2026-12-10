#ifndef SHALE_XBOX_UI_H
#define SHALE_XBOX_UI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XBOX_FB_W 1280
#define XBOX_FB_H 720

typedef struct {
    int up;
    int down;
    int left;
    int right;
    int a;
    int b;
    int x;
    int y;
    int lb;
    int rb;
    int start;
    int view;
} XboxPadEvents;

void xbox_ui_init(void);
void xbox_ui_set_tab(int tab, int perf_sel);
int  xbox_ui_set_view(const char* name);
void xbox_ui_handle_pad(const XboxPadEvents* pad);
void xbox_ui_handle_char(uint32_t ch);
void xbox_ui_handle_key(int vk_code);
void xbox_ui_render(uint32_t* fb_bgra, int width, int height, int frame_idx);

#ifdef __cplusplus
}
#endif

#endif
