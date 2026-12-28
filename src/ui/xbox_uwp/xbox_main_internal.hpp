#ifndef SHALE_XBOX_MAIN_INTERNAL_HPP
#define SHALE_XBOX_MAIN_INTERNAL_HPP

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <objidl.h>
#include <roapi.h>
#include <winstring.h>
#include <windows.foundation.h>
#include <windows.applicationmodel.h>
#include <windows.applicationmodel.activation.h>
#include <windows.applicationmodel.core.h>
#include <windows.ui.core.h>
#include <windows.storage.h>
#include <windows.system.h>
#include <windows.gaming.input.h>
#include <d3d12.h>
#include <d3d11.h>
#include <dxgi1_4.h>

#include <stdint.h>
#include <stddef.h>

#include "ui/xbox_uwp/xbox_ui.h"

namespace CoreApp = ABI::Windows::ApplicationModel::Core;
namespace AppModel = ABI::Windows::ApplicationModel;
namespace UICore = ABI::Windows::UI::Core;
namespace Storage = ABI::Windows::Storage;
namespace Sys = ABI::Windows::System;
namespace GamingInput = ABI::Windows::Gaming::Input;
namespace Found = ABI::Windows::Foundation;
namespace Coll = ABI::Windows::Foundation::Collections;

extern "C" {
extern volatile LONG g_xbox_ui_frame;
extern volatile LONG g_xbox_pad_count;
extern volatile LONG g_xbox_pad_events;
extern volatile LONG g_xbox_win_active;
extern volatile LONG g_xbox_win_visible;
extern volatile LONG g_xbox_last_pres_hr;

void sil_xbox_pin_ui_thread(void);
void sil_xbox_pin_server_thread(void);
void sil_xbox_pin_compute_thread(void* hthread, int worker_idx);
int  sil_xbox_mem_query(uint64_t* out_used, uint64_t* out_limit);
int  sil_xbox_mem_can_alloc(size_t need_bytes, const char* tag);
}

void sil_xbox_set_mem_stat(Sys::IMemoryManagerStatics* ms);
void xbox_uwp_hstring_to_utf8(HSTRING hs, char* out, size_t out_sz);
HRESULT xbox_uwp_make_hstring(const wchar_t* ws, HSTRING* out);
void xbox_uwp_apply_launch_view_args(const char* args);
void xbox_uwp_query_paths(char* local_dir, size_t local_sz, char* install_dir, size_t install_sz);

template <typename T>
inline void XboxSafeRelease(T*& p) {
    if (p) { p->Release(); p = nullptr; }
}

template <typename HandlerIface, typename Sender, typename Args, typename Fn>
struct XboxTypedHandler final : public HandlerIface {
    LONG ref_ = 1;
    Fn fn_;
    explicit XboxTypedHandler(Fn f) : fn_(f) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IAgileObject) || riid == __uuidof(HandlerIface)) {
            *ppv = static_cast<HandlerIface*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return (ULONG)InterlockedIncrement(&ref_); }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = (ULONG)InterlockedDecrement(&ref_);
        if (r == 0) delete this;
        return r;
    }
    HRESULT STDMETHODCALLTYPE Invoke(Sender* s, Args* a) override { return fn_(s, a); }
};

template <typename HandlerIface, typename Sender, typename Args, typename Fn>
inline HandlerIface* XboxMakeTypedHandler(Fn f) {
    return new XboxTypedHandler<HandlerIface, Sender, Args, Fn>(f);
}

struct XboxPresenter {
    bool use_d3d12 = false;
    bool d3d12_hw_avail = false;
    bool ready = false;
    char gpu_name[128] = {0};
    uint32_t vram_mb = 0;
    uint32_t shared_mb = 0;

    IDXGIFactory4*          factory = nullptr;
    IDXGIAdapter3*          adapter3 = nullptr;
    IDXGISwapChain1*        swapchain1 = nullptr;
    IUnknown*               core_window_ref = nullptr;
    HRESULT                 prev_pres_hr = S_OK;

    ID3D11Device*           d3d11_dev = nullptr;
    ID3D11DeviceContext*    d3d11_ctx = nullptr;
    ID3D11Texture2D*        d3d11_bb = nullptr;

    bool Init(IUnknown* core_window);
    bool ReinitD3D11();
    bool InitD3D11(IDXGIAdapter1* ad, IUnknown* core_window);
    void Present(const uint32_t* fb_bgra);
    void Shutdown();
};

struct GamepadPoller {
    GamingInput::IGamepadStatics* statics = nullptr;
    uint32_t prev_buttons = 0;
    int prev_dx = 0, prev_dy = 0;
    int repeat_ctr = 0;
    UINT32 last_count = (UINT32)-1;
    LARGE_INTEGER last_wgi_event_qpc = {};

    void ResetState();
    void Init();
    void Poll(XboxPadEvents* ev);
    void Shutdown();
};

#endif
