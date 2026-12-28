#include "ui/xbox_uwp/xbox_main_internal.hpp"
#include "ui/xbox_uwp/xbox_log.h"

#include <math.h>
#include <string.h>

void GamepadPoller::ResetState() {
    prev_buttons = 0;
    prev_dx = 0;
    prev_dy = 0;
    repeat_ctr = 0;
}

void GamepadPoller::Init() {
    HSTRING cls = nullptr;
    xbox_uwp_make_hstring(L"Windows.Gaming.Input.Gamepad", &cls);
    RoGetActivationFactory(cls, __uuidof(GamingInput::IGamepadStatics), (void**)&statics);
    if (cls) WindowsDeleteString(cls);
    if (statics) {
        EventRegistrationToken tok = {};
        auto* add_cb = XboxMakeTypedHandler<
            Found::IEventHandler<GamingInput::Gamepad*>,
            IInspectable, GamingInput::IGamepad>(
            [this](IInspectable*, GamingInput::IGamepad*) -> HRESULT {
                ResetState();
                xbox_log_printf("[PAD] GamepadAdded\n");
                return S_OK;
            });
        statics->add_GamepadAdded(add_cb, &tok);
        add_cb->Release();
        auto* rem_cb = XboxMakeTypedHandler<
            Found::IEventHandler<GamingInput::Gamepad*>,
            IInspectable, GamingInput::IGamepad>(
            [this](IInspectable*, GamingInput::IGamepad*) -> HRESULT {
                ResetState();
                xbox_log_printf("[PAD] GamepadRemoved\n");
                return S_OK;
            });
        statics->add_GamepadRemoved(rem_cb, &tok);
        rem_cb->Release();
    }
}

void GamepadPoller::Poll(XboxPadEvents* ev) {
    memset(ev, 0, sizeof(*ev));
    if (!statics) return;

    Coll::IVectorView<GamingInput::Gamepad*>* pads = nullptr;
    if (FAILED(statics->get_Gamepads(&pads)) || !pads) return;
    UINT32 count = 0;
    pads->get_Size(&count);
    InterlockedExchange(&g_xbox_pad_count, (LONG)count);
    if (count != last_count) {
        if (last_count != (UINT32)-1) {
            xbox_log_printf("[PAD] Gamepad count changed: %u -> %u\n", (unsigned)last_count, (unsigned)count);
        }
        last_count = count;
    }
    if (count == 0) { pads->Release(); return; }

    uint32_t b = 0;
    double lx = 0.0, ly = 0.0;
    bool got_reading = false;
    for (UINT32 pi = 0; pi < count; pi++) {
        GamingInput::IGamepad* pad = nullptr;
        if (SUCCEEDED(pads->GetAt(pi, &pad)) && pad) {
            GamingInput::GamepadReading r = {};
            if (SUCCEEDED(pad->GetCurrentReading(&r))) {
                got_reading = true;
                b |= (uint32_t)r.Buttons;
                if (fabs(r.LeftThumbstickX) > fabs(lx)) lx = r.LeftThumbstickX;
                if (fabs(r.LeftThumbstickY) > fabs(ly)) ly = r.LeftThumbstickY;
            }
            pad->Release();
        }
    }
    pads->Release();
    if (!got_reading) return;

    uint32_t edge = b & ~prev_buttons;

    int dx = 0, dy = 0;
    if (b & GamingInput::GamepadButtons_DPadUp) dy = -1;
    else if (b & GamingInput::GamepadButtons_DPadDown) dy = 1;
    else if (ly > 0.5) dy = -1;
    else if (ly < -0.5) dy = 1;

    if (b & GamingInput::GamepadButtons_DPadLeft) dx = -1;
    else if (b & GamingInput::GamepadButtons_DPadRight) dx = 1;
    else if (lx < -0.5) dx = -1;
    else if (lx > 0.5) dx = 1;

    bool trig_dir = (dx != prev_dx || dy != prev_dy);
    if (dx != 0 || dy != 0) {
        repeat_ctr++;
        if (repeat_ctr > 18 && (repeat_ctr % 4) == 0) trig_dir = true;
    } else {
        repeat_ctr = 0;
    }
    if (trig_dir) {
        if (dy < 0) ev->up = 1;
        if (dy > 0) ev->down = 1;
        if (dx < 0) ev->left = 1;
        if (dx > 0) ev->right = 1;
    }
    prev_dx = dx;
    prev_dy = dy;

    ev->a     = (edge & GamingInput::GamepadButtons_A) ? 1 : 0;
    ev->b     = (edge & GamingInput::GamepadButtons_B) ? 1 : 0;
    ev->x     = (edge & GamingInput::GamepadButtons_X) ? 1 : 0;
    ev->y     = (edge & GamingInput::GamepadButtons_Y) ? 1 : 0;
    ev->lb    = (edge & GamingInput::GamepadButtons_LeftShoulder) ? 1 : 0;
    ev->rb    = (edge & GamingInput::GamepadButtons_RightShoulder) ? 1 : 0;
    ev->start = (edge & GamingInput::GamepadButtons_Menu) ? 1 : 0;
    ev->view  = (edge & GamingInput::GamepadButtons_View) ? 1 : 0;
    prev_buttons = b;

    if (ev->up || ev->down || ev->left || ev->right ||
        ev->a || ev->b || ev->x || ev->y ||
        ev->lb || ev->rb || ev->start || ev->view) {
        InterlockedIncrement(&g_xbox_pad_events);
        QueryPerformanceCounter(&last_wgi_event_qpc);
    }
}

void GamepadPoller::Shutdown() {
    XboxSafeRelease(statics);
}
