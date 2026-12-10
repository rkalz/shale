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

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "backends/cpu/cpu_jaguar.h"
#include "backends/d3d12/d3d12_engine.h"
#include "ui/xbox_uwp/xbox_log.h"
#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_server.h"
#include "ui/xbox_uwp/xbox_ui.h"

extern "C" volatile LONG g_xbox_ui_frame = 0;
extern "C" volatile LONG g_xbox_pad_count = 0;
extern "C" volatile LONG g_xbox_pad_events = 0;
extern "C" volatile LONG g_xbox_win_active = 1;
extern "C" volatile LONG g_xbox_win_visible = 1;
extern "C" volatile LONG g_xbox_last_pres_hr = 0;

typedef BOOL (WINAPI *PFN_GetSysCpuSets)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
typedef BOOL (WINAPI *PFN_SetThrCpuSets)(HANDLE, const ULONG*, ULONG);
static LONG                g_cpuset_init = 0;
static ULONG               g_cpu_set_ids[64] = {};
static int                 g_n_cpu_sets = 0;
static PFN_SetThrCpuSets   g_fn_set_thr_cpu_sets = nullptr;

static void init_xbox_cpu_sets(void) {
    if (InterlockedCompareExchange(&g_cpuset_init, 1, 0) != 0) {
        while (InterlockedCompareExchange(&g_cpuset_init, 2, 2) != 2) Sleep(1);
        return;
    }
    HMODULE hm = GetModuleHandleA("kernelbase.dll");
    if (!hm) hm = GetModuleHandleA("kernel32.dll");
    PFN_GetSysCpuSets fn_get = hm ? (PFN_GetSysCpuSets)GetProcAddress(hm, "GetSystemCpuSetInformation") : nullptr;
    PFN_SetThrCpuSets fn_set = hm ? (PFN_SetThrCpuSets)GetProcAddress(hm, "SetThreadSelectedCpuSets") : nullptr;
    if (!fn_get || !fn_set) {
        HMODULE hm2 = LoadLibraryA("api-ms-win-core-processthreads-l1-1-3.dll");
        if (hm2) {
            if (!fn_get) fn_get = (PFN_GetSysCpuSets)GetProcAddress(hm2, "GetSystemCpuSetInformation");
            if (!fn_set) fn_set = (PFN_SetThrCpuSets)GetProcAddress(hm2, "SetThreadSelectedCpuSets");
        }
    }
    g_fn_set_thr_cpu_sets = fn_set;
    if (fn_get) {
        ULONG needed = 0;
        fn_get(nullptr, 0, &needed, GetCurrentProcess(), 0);
        if (needed > 0 && needed < 65536) {
            uint8_t* buf = (uint8_t*)malloc(needed);
            if (buf && fn_get((PSYSTEM_CPU_SET_INFORMATION)buf, needed, &needed, GetCurrentProcess(), 0)) {
                ULONG off = 0;
                while (off + sizeof(DWORD) <= needed && g_n_cpu_sets < 64) {
                    PSYSTEM_CPU_SET_INFORMATION info = (PSYSTEM_CPU_SET_INFORMATION)(buf + off);
                    if (info->Size == 0) break;
                    if (info->Type == CpuSetInformation) {
                        g_cpu_set_ids[g_n_cpu_sets++] = info->CpuSet.Id;
                    }
                    off += info->Size;
                }
            }
            free(buf);
        }
    }
    if (g_n_cpu_sets >= 2 && g_fn_set_thr_cpu_sets) {
        xbox_log_printf("[XBOX] CPU Sets discovered: %d (UI -> id=%lu [core 0], compute -> %d cores [1..%d])\n",
                        g_n_cpu_sets, (unsigned long)g_cpu_set_ids[0], g_n_cpu_sets - 1, g_n_cpu_sets - 1);
    } else {
        xbox_log_printf("[XBOX] CPU Sets unavailable (n=%d, set_fn=%p); using thread priority isolation only\n",
                        g_n_cpu_sets, (void*)g_fn_set_thr_cpu_sets);
    }
    InterlockedExchange(&g_cpuset_init, 2);
}

extern "C" void sil_xbox_pin_ui_thread(void) {
    init_xbox_cpu_sets();
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    if (g_n_cpu_sets >= 2 && g_fn_set_thr_cpu_sets) {
        g_fn_set_thr_cpu_sets(GetCurrentThread(), &g_cpu_set_ids[0], 1);
    }
}

extern "C" void sil_xbox_pin_server_thread(void) {
    init_xbox_cpu_sets();
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    if (g_n_cpu_sets >= 2 && g_fn_set_thr_cpu_sets) {
        g_fn_set_thr_cpu_sets(GetCurrentThread(), &g_cpu_set_ids[0], 1);
    }
}

extern "C" void sil_xbox_pin_compute_thread(void* hthread, int worker_idx) {
    (void)worker_idx;
    init_xbox_cpu_sets();
    HANDLE h = hthread ? (HANDLE)hthread : GetCurrentThread();
    SetThreadPriority(h, THREAD_PRIORITY_BELOW_NORMAL);
    if (g_n_cpu_sets >= 2 && g_fn_set_thr_cpu_sets) {
        g_fn_set_thr_cpu_sets(h, &g_cpu_set_ids[1], (ULONG)(g_n_cpu_sets - 1));
    }
}

namespace CoreApp = ABI::Windows::ApplicationModel::Core;
namespace AppModel = ABI::Windows::ApplicationModel;
namespace UICore = ABI::Windows::UI::Core;
namespace Storage = ABI::Windows::Storage;
namespace Sys = ABI::Windows::System;
namespace GamingInput = ABI::Windows::Gaming::Input;
namespace Found = ABI::Windows::Foundation;
namespace Coll = ABI::Windows::Foundation::Collections;

template <typename T>
static void SafeRelease(T*& p) {
    if (p) { p->Release(); p = nullptr; }
}

static void HStringToUtf8(HSTRING hs, char* out, size_t out_sz) {
    if (!out || out_sz == 0) return;
    out[0] = '\0';
    if (!hs) return;
    UINT32 len = 0;
    const wchar_t* ws = WindowsGetStringRawBuffer(hs, &len);
    if (ws && len > 0) {
        WideCharToMultiByte(CP_UTF8, 0, ws, (int)len, out, (int)out_sz - 1, nullptr, nullptr);
        out[out_sz - 1] = '\0';
    }
}

static HRESULT MakeHString(const wchar_t* ws, HSTRING* out) {
    return WindowsCreateString(ws, (UINT32)wcslen(ws), out);
}

static void ApplyLaunchViewArgs(const char* args) {
    if (!args || !args[0]) return;
    char copy[512];
    snprintf(copy, sizeof(copy), "%s", args);
    const char* tok = strtok(copy, " \t\r\n");
    int next_is_view = 0;
    while (tok) {
        if (next_is_view) {
            if (xbox_ui_set_view(tok) == 0) {
                xbox_log_printf("[BOOT] Launch view -> %s\n", tok);
            }
            next_is_view = 0;
        } else if (strcmp(tok, "--view") == 0 || strcmp(tok, "-view") == 0) {
            next_is_view = 1;
        } else if (xbox_ui_set_view(tok) == 0) {
            xbox_log_printf("[BOOT] Launch view -> %s\n", tok);
        }
        tok = strtok(nullptr, " \t\r\n");
    }
}

static void QueryUwpPaths(char* local_dir, size_t local_sz, char* install_dir, size_t install_sz) {
    local_dir[0] = '\0';
    install_dir[0] = '\0';

    /* ApplicationData.Current.LocalFolder.Path */
    {
        HSTRING cls = nullptr;
        MakeHString(L"Windows.Storage.ApplicationData", &cls);
        Storage::IApplicationDataStatics* stat = nullptr;
        if (SUCCEEDED(RoGetActivationFactory(cls, __uuidof(Storage::IApplicationDataStatics), (void**)&stat)) && stat) {
            Storage::IApplicationData* ad = nullptr;
            if (SUCCEEDED(stat->get_Current(&ad)) && ad) {
                Storage::IStorageFolder* fld = nullptr;
                if (SUCCEEDED(ad->get_LocalFolder(&fld)) && fld) {
                    Storage::IStorageItem* item = nullptr;
                    if (SUCCEEDED(fld->QueryInterface(__uuidof(Storage::IStorageItem), (void**)&item)) && item) {
                        HSTRING path = nullptr;
                        if (SUCCEEDED(item->get_Path(&path)) && path) {
                            HStringToUtf8(path, local_dir, local_sz);
                            WindowsDeleteString(path);
                        }
                        item->Release();
                    }
                    fld->Release();
                }
                ad->Release();
            }
            stat->Release();
        }
        if (cls) WindowsDeleteString(cls);
    }

    /* Package.Current.InstalledLocation.Path */
    {
        HSTRING cls = nullptr;
        MakeHString(L"Windows.ApplicationModel.Package", &cls);
        AppModel::IPackageStatics* stat = nullptr;
        if (SUCCEEDED(RoGetActivationFactory(cls, __uuidof(AppModel::IPackageStatics), (void**)&stat)) && stat) {
            AppModel::IPackage* pkg = nullptr;
            if (SUCCEEDED(stat->get_Current(&pkg)) && pkg) {
                Storage::IStorageFolder* fld = nullptr;
                if (SUCCEEDED(pkg->get_InstalledLocation(&fld)) && fld) {
                    Storage::IStorageItem* item = nullptr;
                    if (SUCCEEDED(fld->QueryInterface(__uuidof(Storage::IStorageItem), (void**)&item)) && item) {
                        HSTRING path = nullptr;
                        if (SUCCEEDED(item->get_Path(&path)) && path) {
                            HStringToUtf8(path, install_dir, install_sz);
                            WindowsDeleteString(path);
                        }
                        item->Release();
                    }
                    fld->Release();
                }
                pkg->Release();
            }
            stat->Release();
        }
        if (cls) WindowsDeleteString(cls);
    }
}

/* ---------------- D3D12 + D3D11 Fallback Presenter ---------------- */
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

    /* D3D11 UI presenter (isolated from D3D12 compute/train device) */
    ID3D11Device*           d3d11_dev = nullptr;
    ID3D11DeviceContext*    d3d11_ctx = nullptr;
    ID3D11Texture2D*        d3d11_bb = nullptr;

    bool Init(IUnknown* core_window) {
        if (core_window) {
            core_window->AddRef();
            SafeRelease(core_window_ref);
            core_window_ref = core_window;
        }
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&factory))) return false;

        IDXGIAdapter1* best_ad = nullptr;
        for (UINT i = 0; ; i++) {
            IDXGIAdapter1* ad = nullptr;
            if (factory->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_ADAPTER_DESC1 desc;
            ad->GetDesc1(&desc);
            if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                best_ad = ad;
                WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, gpu_name, sizeof(gpu_name), nullptr, nullptr);
                vram_mb = (uint32_t)(desc.DedicatedVideoMemory / (1024ull * 1024ull));
                shared_mb = (uint32_t)(desc.SharedSystemMemory / (1024ull * 1024ull));
                break;
            }
            ad->Release();
        }

        if (best_ad) {
            best_ad->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&adapter3);
            typedef HRESULT (WINAPI *PFN_D3D12CreateDev)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
            auto fn_create = (PFN_D3D12CreateDev)sil_d3d12_get_create_device_fn();
            if (fn_create) {
                HRESULT hr = fn_create(best_ad, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), nullptr);
                d3d12_hw_avail = SUCCEEDED(hr);
            }
        }

        if (InitD3D11(best_ad, core_window)) {
            use_d3d12 = false;
            ready = true;
            if (best_ad) best_ad->Release();
            return true;
        }
        if (best_ad) best_ad->Release();
        return false;
    }

    bool ReinitD3D11() {
        SafeRelease(d3d11_bb);
        SafeRelease(swapchain1);
        SafeRelease(d3d11_ctx);
        SafeRelease(d3d11_dev);
        SafeRelease(adapter3);
        SafeRelease(factory);
        if (!core_window_ref) return false;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&factory))) return false;
        IDXGIAdapter1* best_ad = nullptr;
        for (UINT i = 0; ; i++) {
            IDXGIAdapter1* ad = nullptr;
            if (factory->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_ADAPTER_DESC1 desc;
            ad->GetDesc1(&desc);
            if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) { best_ad = ad; break; }
            ad->Release();
        }
        if (best_ad) best_ad->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&adapter3);
        bool ok = InitD3D11(best_ad, core_window_ref);
        if (best_ad) best_ad->Release();
        ready = ok;
        return ok;
    }

    bool InitD3D11(IDXGIAdapter1* ad, IUnknown* core_window) {
        D3D_DRIVER_TYPE dt = ad ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE;
        D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_10_0;
        HRESULT hr = D3D11CreateDevice(ad, dt, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &d3d11_dev, &fl, &d3d11_ctx);
        if (FAILED(hr)) {
            xbox_log_printf("[XBOX] D3D11CreateDevice failed hr=0x%08lX\n", (unsigned long)hr);
            return false;
        }
        DXGI_SWAP_CHAIN_DESC1 scd = {};
        scd.Width = XBOX_FB_W;
        scd.Height = XBOX_FB_H;
        scd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        scd.SampleDesc.Count = 1;
        scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        scd.BufferCount = 2;
        scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        hr = factory->CreateSwapChainForCoreWindow(d3d11_dev, core_window, &scd, nullptr, &swapchain1);
        if (FAILED(hr)) {
            xbox_log_printf("[XBOX] D3D11 CreateSwapChainForCoreWindow failed hr=0x%08lX\n", (unsigned long)hr);
            return false;
        }
        hr = swapchain1->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&d3d11_bb);
        if (FAILED(hr)) {
            xbox_log_printf("[XBOX] D3D11 GetBuffer failed hr=0x%08lX\n", (unsigned long)hr);
            return false;
        }
        return true;
    }

    void Present(const uint32_t* fb_bgra) {
        if (!ready || !fb_bgra) return;
        if (d3d11_ctx && d3d11_bb && swapchain1) {
            d3d11_ctx->UpdateSubresource(d3d11_bb, 0, nullptr, fb_bgra, XBOX_FB_W * 4u, 0);
            HRESULT hr = swapchain1->Present(1, 0);
            InterlockedExchange(&g_xbox_last_pres_hr, (LONG)hr);
            if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
                HRESULT rem = d3d11_dev ? d3d11_dev->GetDeviceRemovedReason() : S_OK;
                xbox_log_printf("[PRESENT] D3D11 device lost hr=0x%08lX reason=0x%08lX -> recreating presenter\n",
                                (unsigned long)hr, (unsigned long)rem);
                ReinitD3D11();
                prev_pres_hr = hr;
            } else if (hr != prev_pres_hr) {
                if (FAILED(hr) || hr == DXGI_STATUS_OCCLUDED) {
                    xbox_log_printf("[PRESENT] D3D11 hr=0x%08lX\n", (unsigned long)hr);
                }
                prev_pres_hr = hr;
            }
        }
    }

    void Shutdown() {
        SafeRelease(d3d11_bb);
        SafeRelease(d3d11_ctx);
        SafeRelease(d3d11_dev);
        SafeRelease(swapchain1);
        SafeRelease(adapter3);
        SafeRelease(factory);
        SafeRelease(core_window_ref);
        ready = false;
    }
};

/* ---------------- WinRT Event Handlers ---------------- */
template <typename HandlerIface, typename Sender, typename Args, typename Fn>
struct TypedHandler final : public HandlerIface {
    LONG ref_ = 1;
    Fn fn_;
    explicit TypedHandler(Fn f) : fn_(f) {}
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
static HandlerIface* MakeTypedHandler(Fn f) {
    return new TypedHandler<HandlerIface, Sender, Args, Fn>(f);
}

/* ---------------- Gamepad Poller ---------------- */
struct GamepadPoller {
    GamingInput::IGamepadStatics* statics = nullptr;
    uint32_t prev_buttons = 0;
    int prev_dx = 0, prev_dy = 0;
    int repeat_ctr = 0;
    UINT32 last_count = (UINT32)-1;
    LARGE_INTEGER last_wgi_event_qpc = {};

    void ResetState() {
        prev_buttons = 0;
        prev_dx = 0;
        prev_dy = 0;
        repeat_ctr = 0;
    }

    void Init() {
        HSTRING cls = nullptr;
        MakeHString(L"Windows.Gaming.Input.Gamepad", &cls);
        RoGetActivationFactory(cls, __uuidof(GamingInput::IGamepadStatics), (void**)&statics);
        if (cls) WindowsDeleteString(cls);
        if (statics) {
            EventRegistrationToken tok = {};
            auto* add_cb = MakeTypedHandler<
                Found::IEventHandler<GamingInput::Gamepad*>,
                IInspectable, GamingInput::IGamepad>(
                [this](IInspectable*, GamingInput::IGamepad*) -> HRESULT {
                    ResetState();
                    xbox_log_printf("[PAD] GamepadAdded\n");
                    return S_OK;
                });
            statics->add_GamepadAdded(add_cb, &tok);
            add_cb->Release();
            auto* rem_cb = MakeTypedHandler<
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

    void Poll(XboxPadEvents* ev) {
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

    void Shutdown() { SafeRelease(statics); }
};

/* ---------------- IFrameworkView + IFrameworkViewSource ---------------- */
class ShaleApp final : public CoreApp::IFrameworkViewSource, public CoreApp::IFrameworkView {
    LONG ref_ = 1;
    UICore::ICoreWindow* window_ = nullptr;
    bool closed_ = false;
    bool win_active_ = true;
    bool win_visible_ = true;
    LARGE_INTEGER app_qpc_freq_ = {};
    XboxPresenter presenter_;
    GamepadPoller gamepad_;
    uint32_t* fb_ = nullptr;

public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(IInspectable) || riid == __uuidof(IAgileObject) ||
            riid == __uuidof(CoreApp::IFrameworkViewSource)) {
            *ppv = static_cast<CoreApp::IFrameworkViewSource*>(this);
            AddRef();
            return S_OK;
        }
        if (riid == __uuidof(CoreApp::IFrameworkView)) {
            *ppv = static_cast<CoreApp::IFrameworkView*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return (ULONG)InterlockedIncrement(&ref_); }
    ULONG STDMETHODCALLTYPE Release() override { return (ULONG)InterlockedDecrement(&ref_); }

    HRESULT STDMETHODCALLTYPE GetIids(ULONG* iidCount, IID** iids) override {
        *iidCount = 0; *iids = nullptr; return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetRuntimeClassName(HSTRING* className) override {
        *className = nullptr; return S_OK;
    }
    HRESULT STDMETHODCALLTYPE GetTrustLevel(TrustLevel* trustLevel) override {
        *trustLevel = BaseTrust; return S_OK;
    }

    HRESULT STDMETHODCALLTYPE CreateView(CoreApp::IFrameworkView** viewProvider) override {
        *viewProvider = static_cast<CoreApp::IFrameworkView*>(this);
        AddRef();
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Initialize(CoreApp::ICoreApplicationView* appView) override {
        if (appView) {
            EventRegistrationToken tok = {};
            auto* act_cb = MakeTypedHandler<
                Found::ITypedEventHandler<CoreApp::CoreApplicationView*, AppModel::Activation::IActivatedEventArgs*>,
                CoreApp::ICoreApplicationView, AppModel::Activation::IActivatedEventArgs>(
                [](CoreApp::ICoreApplicationView*, AppModel::Activation::IActivatedEventArgs* args) -> HRESULT {
                    if (!args) return S_OK;
                    AppModel::Activation::ILaunchActivatedEventArgs* largs = nullptr;
                    if (SUCCEEDED(args->QueryInterface(__uuidof(AppModel::Activation::ILaunchActivatedEventArgs), (void**)&largs)) && largs) {
                        HSTRING hs = nullptr;
                        if (SUCCEEDED(largs->get_Arguments(&hs)) && hs) {
                            char abuf[512];
                            HStringToUtf8(hs, abuf, sizeof(abuf));
                            ApplyLaunchViewArgs(abuf);
                            WindowsDeleteString(hs);
                        }
                        largs->Release();
                    }
                    AppModel::Activation::IProtocolActivatedEventArgs* pargs = nullptr;
                    if (SUCCEEDED(args->QueryInterface(__uuidof(AppModel::Activation::IProtocolActivatedEventArgs), (void**)&pargs)) && pargs) {
                        Found::IUriRuntimeClass* uri = nullptr;
                        if (SUCCEEDED(pargs->get_Uri(&uri)) && uri) {
                            HSTRING hs = nullptr;
                            if (SUCCEEDED(uri->get_RawUri(&hs)) && hs) {
                                char ubuf[512];
                                HStringToUtf8(hs, ubuf, sizeof(ubuf));
                                ApplyLaunchViewArgs(ubuf);
                                WindowsDeleteString(hs);
                            }
                            uri->Release();
                        }
                        pargs->Release();
                    }
                    return S_OK;
                });
            appView->add_Activated(act_cb, &tok);
            act_cb->Release();
        }
        xbox_log_init();
        char local_dir[512], install_dir[512];
        QueryUwpPaths(local_dir, sizeof(local_dir), install_dir, sizeof(install_dir));
        if (local_dir[0]) {
            char boot_log[540];
            snprintf(boot_log, sizeof(boot_log), "%s\\boot.log", local_dir);
            xbox_log_set_file(boot_log);
            xbox_log_redirect_stdio(local_dir);
        }
        xbox_log_printf("[BOOT] Initialize local_dir=%s install_dir=%s\n", local_dir, install_dir);
        xbox_runner_init(local_dir, install_dir);
        xbox_log_printf("[BOOT] xbox_runner_init done\n");
        xbox_server_start(8080);
        xbox_log_printf("[BOOT] xbox_server_start(8080) done\n");
        xbox_ui_init();
        gamepad_.Init();
        fb_ = (uint32_t*)calloc((size_t)XBOX_FB_W * XBOX_FB_H, sizeof(uint32_t));
        xbox_log_printf("[BOOT] Initialize complete (fb=%p)\n", (void*)fb_);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE SetWindow(UICore::ICoreWindow* window) override {
        window_ = window;
        if (window_) window_->AddRef();

        EventRegistrationToken tok = {};
        auto* closed_cb = MakeTypedHandler<
            Found::ITypedEventHandler<UICore::CoreWindow*, UICore::CoreWindowEventArgs*>,
            UICore::ICoreWindow, UICore::ICoreWindowEventArgs>(
            [this](UICore::ICoreWindow*, UICore::ICoreWindowEventArgs*) -> HRESULT {
                closed_ = true;
                return S_OK;
            });
        window_->add_Closed(closed_cb, &tok);
        closed_cb->Release();

        auto* key_cb = MakeTypedHandler<
            Found::ITypedEventHandler<UICore::CoreWindow*, UICore::KeyEventArgs*>,
            UICore::ICoreWindow, UICore::IKeyEventArgs>(
            [this](UICore::ICoreWindow*, UICore::IKeyEventArgs* args) -> HRESULT {
                ABI::Windows::System::VirtualKey vk;
                if (args && SUCCEEDED(args->get_VirtualKey(&vk))) {
                    int ivk = (int)vk;
                    if (ivk >= 195 && ivk <= 214) {
                        LARGE_INTEGER now = {};
                        QueryPerformanceCounter(&now);
                        double since_wgi_ms = (app_qpc_freq_.QuadPart > 0 && gamepad_.last_wgi_event_qpc.QuadPart > 0)
                            ? ((double)(now.QuadPart - gamepad_.last_wgi_event_qpc.QuadPart) * 1000.0 / (double)app_qpc_freq_.QuadPart)
                            : 1e9;
                        if (InterlockedCompareExchange(&g_xbox_pad_count, 0, 0) == 0 || since_wgi_ms > 250.0) {
                            XboxPadEvents kev = {};
                            if (ivk == 195) kev.a = 1;
                            else if (ivk == 196) kev.b = 1;
                            else if (ivk == 197) kev.x = 1;
                            else if (ivk == 198) kev.y = 1;
                            else if (ivk == 199) kev.rb = 1;
                            else if (ivk == 200) kev.lb = 1;
                            else if (ivk == 203 || ivk == 211) kev.up = 1;
                            else if (ivk == 204 || ivk == 212) kev.down = 1;
                            else if (ivk == 205 || ivk == 214) kev.left = 1;
                            else if (ivk == 206 || ivk == 213) kev.right = 1;
                            else if (ivk == 207) kev.start = 1;
                            else if (ivk == 208) kev.view = 1;
                            InterlockedIncrement(&g_xbox_pad_events);
                            xbox_ui_handle_pad(&kev);
                        }
                    } else {
                        xbox_ui_handle_key(ivk);
                    }
                }
                return S_OK;
            });
        window_->add_KeyDown(key_cb, &tok);
        key_cb->Release();

        auto* act_win_cb = MakeTypedHandler<
            Found::ITypedEventHandler<UICore::CoreWindow*, UICore::WindowActivatedEventArgs*>,
            UICore::ICoreWindow, UICore::IWindowActivatedEventArgs>(
            [this](UICore::ICoreWindow*, UICore::IWindowActivatedEventArgs* args) -> HRESULT {
                if (args) {
                    UICore::CoreWindowActivationState st = UICore::CoreWindowActivationState_CodeActivated;
                    if (SUCCEEDED(args->get_WindowActivationState(&st))) {
                        win_active_ = (st != UICore::CoreWindowActivationState_Deactivated);
                        InterlockedExchange(&g_xbox_win_active, win_active_ ? 1 : 0);
                        gamepad_.ResetState();
                        xbox_log_printf("[WIN] Activated state=%d\n", (int)st);
                    }
                }
                return S_OK;
            });
        window_->add_Activated(act_win_cb, &tok);
        act_win_cb->Release();

        auto* vis_cb = MakeTypedHandler<
            Found::ITypedEventHandler<UICore::CoreWindow*, UICore::VisibilityChangedEventArgs*>,
            UICore::ICoreWindow, UICore::IVisibilityChangedEventArgs>(
            [this](UICore::ICoreWindow*, UICore::IVisibilityChangedEventArgs* args) -> HRESULT {
                if (args) {
                    boolean vis = TRUE;
                    if (SUCCEEDED(args->get_Visible(&vis))) {
                        win_visible_ = (vis != 0);
                        InterlockedExchange(&g_xbox_win_visible, win_visible_ ? 1 : 0);
                        gamepad_.ResetState();
                        xbox_log_printf("[WIN] Visible=%d\n", win_visible_ ? 1 : 0);
                    }
                }
                return S_OK;
            });
        window_->add_VisibilityChanged(vis_cb, &tok);
        vis_cb->Release();

        auto* char_cb = MakeTypedHandler<
            Found::ITypedEventHandler<UICore::CoreWindow*, UICore::CharacterReceivedEventArgs*>,
            UICore::ICoreWindow, UICore::ICharacterReceivedEventArgs>(
            [](UICore::ICoreWindow*, UICore::ICharacterReceivedEventArgs* args) -> HRESULT {
                UINT32 ch = 0;
                if (args && SUCCEEDED(args->get_KeyCode(&ch))) {
                    xbox_ui_handle_char((uint32_t)ch);
                }
                return S_OK;
            });
        window_->add_CharacterReceived(char_cb, &tok);
        char_cb->Release();

        /* Prevent Xbox B-button / Back from exiting the UWP app to Home */
        {
            HSTRING ncls = nullptr;
            MakeHString(L"Windows.UI.Core.SystemNavigationManager", &ncls);
            UICore::ISystemNavigationManagerStatics* nstat = nullptr;
            if (SUCCEEDED(RoGetActivationFactory(ncls, __uuidof(UICore::ISystemNavigationManagerStatics), (void**)&nstat)) && nstat) {
                UICore::ISystemNavigationManager* nav = nullptr;
                if (SUCCEEDED(nstat->GetForCurrentView(&nav)) && nav) {
                    auto* back_cb = MakeTypedHandler<
                        Found::IEventHandler<UICore::BackRequestedEventArgs*>,
                        IInspectable, UICore::IBackRequestedEventArgs>(
                        [](IInspectable*, UICore::IBackRequestedEventArgs* args) -> HRESULT {
                            if (args) args->put_Handled(TRUE);
                            return S_OK;
                        });
                    nav->add_BackRequested(back_cb, &tok);
                    back_cb->Release();
                    nav->Release();
                }
                nstat->Release();
            }
            if (ncls) WindowsDeleteString(ncls);
        }

        IUnknown* unk = nullptr;
        window_->QueryInterface(__uuidof(IUnknown), (void**)&unk);
        xbox_log_printf("[BOOT] SetWindow calling presenter_.Init\n");
        bool pres_ok = presenter_.Init(unk);
        xbox_log_printf("[BOOT] presenter_.Init -> %d\n", pres_ok ? 1 : 0);
        SafeRelease(unk);

        SYSTEM_INFO si;
        GetNativeSystemInfo(&si);
        int cores = (int)si.dwNumberOfProcessors;
        xbox_runner_set_hw_info(presenter_.gpu_name, presenter_.vram_mb, presenter_.shared_mb,
                                presenter_.d3d12_hw_avail ? 1 : 0, cores);
        xbox_log_printf("[XBOX] Adapter: %s (D3D12=%s [UI=D3D11], CPU=%d logical cores)\n",
                        presenter_.gpu_name, presenter_.d3d12_hw_avail ? "YES" : "NO (App Mode)", cores);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Load(HSTRING entryPoint) override {
        (void)entryPoint;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Run() override {
        if (!window_) return E_FAIL;
        sil_xbox_pin_ui_thread();
        xbox_log_printf("[BOOT] Run -> window_->Activate()\n");
        window_->Activate();

        UICore::ICoreDispatcher* disp = nullptr;
        window_->get_Dispatcher(&disp);

        Sys::IMemoryManagerStatics* mem_stat = nullptr;
        {
            HSTRING mcls = nullptr;
            MakeHString(L"Windows.System.MemoryManager", &mcls);
            RoGetActivationFactory(mcls, __uuidof(Sys::IMemoryManagerStatics), (void**)&mem_stat);
            if (mcls) WindowsDeleteString(mcls);
        }
        extern void sil_xbox_set_mem_stat(Sys::IMemoryManagerStatics* ms);
        sil_xbox_set_mem_stat(mem_stat);

        int64_t prev_qpc[8] = {0}, prev_gpu_qpc = 0;
        LARGE_INTEGER qpc_freq = {}, prev_wall = {}, cur_wall = {};
        QueryPerformanceFrequency(&qpc_freq);
        if (qpc_freq.QuadPart <= 0) qpc_freq.QuadPart = 1;
        app_qpc_freq_ = qpc_freq;
        QueryPerformanceCounter(&prev_wall);
        sil_jaguar_read_core_qpc(prev_qpc, nullptr);
        sil_d3d12_read_gpu_qpc(&prev_gpu_qpc, nullptr);

        typedef BOOL (WINAPI *PFN_GetProcessTimes)(HANDLE, LPFILETIME, LPFILETIME, LPFILETIME, LPFILETIME);
        PFN_GetProcessTimes fn_get_proc_times = nullptr;
        if (HMODULE hp = LoadLibraryExW(L"api-ms-win-core-processthreads-l1-1-0.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
            fn_get_proc_times = (PFN_GetProcessTimes)GetProcAddress(hp, "GetProcessTimes");
        }
        auto read_proc_cpu_100ns = [fn_get_proc_times]() -> uint64_t {
            if (!fn_get_proc_times) return 0;
            FILETIME ft_c = {}, ft_e = {}, ft_k = {}, ft_u = {};
            if (!fn_get_proc_times(GetCurrentProcess(), &ft_c, &ft_e, &ft_k, &ft_u)) return 0;
            ULARGE_INTEGER uk, uu;
            uk.LowPart = ft_k.dwLowDateTime; uk.HighPart = ft_k.dwHighDateTime;
            uu.LowPart = ft_u.dwLowDateTime; uu.HighPart = ft_u.dwHighDateTime;
            return uk.QuadPart + uu.QuadPart;
        };
        uint64_t prev_proc_100ns = read_proc_cpu_100ns();

        int frame = 0;
        while (!closed_) {
            LARGE_INTEGER lp0 = {}, lp1 = {}, lp2 = {};
            QueryPerformanceCounter(&lp0);
            XboxPadEvents ev;
            gamepad_.Poll(&ev);
            xbox_ui_handle_pad(&ev);
            QueryPerformanceCounter(&lp1);
            if (disp) {
                disp->ProcessEvents(UICore::CoreProcessEventsOption_ProcessAllIfPresent);
            }
            QueryPerformanceCounter(&lp2);

            if ((frame % 15) == 0) {
                QueryPerformanceCounter(&cur_wall);
                double wall_dt = (double)(cur_wall.QuadPart - prev_wall.QuadPart);
                if (wall_dt < 1.0) wall_dt = 1.0;
                double wall_sec = wall_dt / (double)qpc_freq.QuadPart;
                if (wall_sec < 1e-6) wall_sec = 1e-6;

                int64_t cur_qpc[8] = {0}, cur_gpu_qpc = 0;
                sil_jaguar_read_core_qpc(cur_qpc, nullptr);
                sil_d3d12_read_gpu_qpc(&cur_gpu_qpc, nullptr);

                float core_pct[6] = {0};
                float cpu_sum = 0.0f;
                for (int ci = 0; ci < 6; ci++) {
                    double pct = 100.0 * (double)(cur_qpc[ci] - prev_qpc[ci]) / wall_dt;
                    if (pct < 0.0) pct = 0.0;
                    if (pct > 100.0) pct = 100.0;
                    core_pct[ci] = (float)pct;
                    cpu_sum += core_pct[ci];
                    prev_qpc[ci] = cur_qpc[ci];
                }
                float cpu_total = cpu_sum / 6.0f;

                uint64_t cur_proc_100ns = read_proc_cpu_100ns();
                if (cur_proc_100ns >= prev_proc_100ns && prev_proc_100ns > 0) {
                    double proc_cpu_sec = (double)(cur_proc_100ns - prev_proc_100ns) * 1e-7;
                    double os_cores_active = proc_cpu_sec / wall_sec;
                    if (os_cores_active < 0.0) os_cores_active = 0.0;
                    if (os_cores_active > 6.0) os_cores_active = 6.0;
                    float os_total_pct = (float)(os_cores_active / 6.0 * 100.0);
                    if (os_total_pct > cpu_total) {
                        cpu_total = os_total_pct;
                        float rem = (float)(os_cores_active * 100.0) - cpu_sum;
                        /* Spread unaccounted OS CPU time evenly across active cores first */
                        for (int pass = 0; pass < 6 && rem > 0.01f; pass++) {
                            int n_elig = 0;
                            for (int ci = 0; ci < 6; ci++) {
                                if (core_pct[ci] > 0.5f && core_pct[ci] < 99.99f) n_elig++;
                            }
                            if (n_elig == 0) break;
                            float share = rem / (float)n_elig;
                            for (int ci = 0; ci < 6 && rem > 0.0f; ci++) {
                                if (core_pct[ci] > 0.5f && core_pct[ci] < 99.99f) {
                                    float room = 100.0f - core_pct[ci];
                                    float add = (share < room) ? share : room;
                                    core_pct[ci] += add;
                                    rem -= add;
                                }
                            }
                        }
                        for (int ci = 0; ci < 6 && rem > 0.0f; ci++) {
                            float room = 100.0f - core_pct[ci];
                            if (room > 0.0f) {
                                float add = (rem < room) ? rem : room;
                                core_pct[ci] += add;
                                rem -= add;
                            }
                        }
                    }
                }
                prev_proc_100ns = cur_proc_100ns;

                double gpct = 100.0 * (double)(cur_gpu_qpc - prev_gpu_qpc) / wall_dt;
                if (gpct < 0.0) gpct = 0.0;
                if (gpct > 100.0) gpct = 100.0;
                prev_gpu_qpc = cur_gpu_qpc;
                prev_wall = cur_wall;

                float mem_used_mb = 0.0f;
                uint32_t mem_limit_mb = presenter_.d3d12_hw_avail ? 5120u : 1024u;
                if (mem_stat) {
                    UINT64 mu = 0, ml = 0;
                    if (SUCCEEDED(mem_stat->get_AppMemoryUsage(&mu))) mem_used_mb = (float)((double)mu / (1024.0 * 1024.0));
                    if (SUCCEEDED(mem_stat->get_AppMemoryUsageLimit(&ml))) mem_limit_mb = (uint32_t)(ml / (1024ull * 1024ull));
                }

                float gpu_vram_mb = 0.0f;
                uint32_t gpu_budget_mb = presenter_.vram_mb;
                if (presenter_.adapter3) {
                    DXGI_QUERY_VIDEO_MEMORY_INFO vmi = {};
                    if (SUCCEEDED(presenter_.adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi))) {
                        gpu_vram_mb = (float)((double)vmi.CurrentUsage / (1024.0 * 1024.0));
                        gpu_budget_mb = (uint32_t)(vmi.Budget / (1024ull * 1024ull));
                    }
                }

                xbox_runner_push_telemetry(cpu_total, core_pct, mem_used_mb, mem_limit_mb,
                                           gpu_vram_mb, gpu_budget_mb, (float)gpct);

                static int oom_tripped = 0;
                if (mem_limit_mb > 0 && mem_used_mb >= (float)mem_limit_mb - 192.0f) {
                    if (!oom_tripped) {
                        oom_tripped = 1;
                        xbox_runner_request_stop();
                        xbox_log_printf("[OOM-WATCHDOG] Critical memory pressure (%.1f / %u MB) - aborting active job!\n",
                                        mem_used_mb, mem_limit_mb);
                        char odtl[128];
                        snprintf(odtl, sizeof(odtl), "%.0f / %u MB used; stopping job", mem_used_mb, mem_limit_mb);
                        xbox_runner_push_toast(1, 2, "OOM Watchdog Active", odtl);
                    }
                } else if (mem_limit_mb > 0 && mem_used_mb < (float)mem_limit_mb - 320.0f) {
                    oom_tripped = 0;
                }
            }

            if (fb_ && win_visible_) {
                LARGE_INTEGER t0 = {}, t1 = {}, t2 = {};
                QueryPerformanceCounter(&t0);
                xbox_ui_render(fb_, XBOX_FB_W, XBOX_FB_H, frame++);
                QueryPerformanceCounter(&t1);
                presenter_.Present(fb_);
                InterlockedIncrement(&g_xbox_ui_frame);
                QueryPerformanceCounter(&t2);
                double pad_ms = (double)(lp1.QuadPart - lp0.QuadPart) * 1000.0 / (double)qpc_freq.QuadPart;
                double ev_ms  = (double)(lp2.QuadPart - lp1.QuadPart) * 1000.0 / (double)qpc_freq.QuadPart;
                double ren_ms = (double)(t1.QuadPart - t0.QuadPart) * 1000.0 / (double)qpc_freq.QuadPart;
                double pres_ms = (double)(t2.QuadPart - t1.QuadPart) * 1000.0 / (double)qpc_freq.QuadPart;
                double dt_ms = pad_ms + ev_ms + ren_ms + pres_ms;
                if (dt_ms > 200.0) {
                    long phr = InterlockedCompareExchange(&g_xbox_last_pres_hr, 0, 0);
                    xbox_log_printf("[UI-STALL] frame=%d pad=%.1fms ev=%.1fms ren=%.1fms pres=%.1fms hr=0x%08lX\n",
                                    frame, pad_ms, ev_ms, ren_ms, pres_ms, (unsigned long)phr);
                }
                if (frame == 1) xbox_log_printf("[BOOT] First frame presented!\n");
                if ((ren_ms + pres_ms) < 4.0) Sleep(8);
            } else {
                Sleep(33);
            }
        }
        sil_xbox_set_mem_stat(nullptr);
        SafeRelease(mem_stat);
        SafeRelease(disp);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Uninitialize() override {
        xbox_server_stop();
        xbox_runner_shutdown();
        gamepad_.Shutdown();
        presenter_.Shutdown();
        free(fb_);
        fb_ = nullptr;
        SafeRelease(window_);
        xbox_log_shutdown();
        return S_OK;
    }
};

static Sys::IMemoryManagerStatics* g_mem_stat_ref = nullptr;

void sil_xbox_set_mem_stat(Sys::IMemoryManagerStatics* ms) {
    g_mem_stat_ref = ms;
}

extern "C" int sil_xbox_mem_query(uint64_t* out_used, uint64_t* out_limit) {
    if (!g_mem_stat_ref) return 0;
    UINT64 mu = 0, ml = 0;
    if (FAILED(g_mem_stat_ref->get_AppMemoryUsage(&mu))) return 0;
    if (FAILED(g_mem_stat_ref->get_AppMemoryUsageLimit(&ml))) return 0;
    if (out_used) *out_used = (uint64_t)mu;
    if (out_limit) *out_limit = (uint64_t)ml;
    return 1;
}

extern "C" int sil_xbox_mem_can_alloc(size_t need_bytes, const char* tag) {
    uint64_t used = 0, limit = 0;
    if (!sil_xbox_mem_query(&used, &limit) || limit == 0) return 1;
    uint64_t reserve = (limit <= 1024ull * 1024ull * 1024ull) ? (128ull * 1024ull * 1024ull) : (384ull * 1024ull * 1024ull);
    if (used + (uint64_t)need_bytes + reserve > limit) {
        xbox_log_printf("[OOM-GUARD] Refused %.1f MB (%s): used=%.1f / limit=%.1f MB (reserve=%.0f MB)\n",
                        (double)need_bytes / (1024.0 * 1024.0), tag ? tag : "alloc",
                        (double)used / (1024.0 * 1024.0), (double)limit / (1024.0 * 1024.0),
                        (double)reserve / (1024.0 * 1024.0));
        char dtl[128];
        snprintf(dtl, sizeof(dtl), "%.1f MB (%s) exceeds %.0f MB",
                 (double)need_bytes / (1024.0 * 1024.0), tag ? tag : "alloc",
                 (double)limit / (1024.0 * 1024.0));
        xbox_runner_push_toast(1, 2, "OOM Guard Blocked Alloc", dtl);
        return 0;
    }
    return 1;
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR cmdLine, int) {
    if (cmdLine && cmdLine[0]) {
        char abuf[512];
        WideCharToMultiByte(CP_UTF8, 0, cmdLine, -1, abuf, sizeof(abuf), nullptr, nullptr);
        ApplyLaunchViewArgs(abuf);
    }
    HRESULT hr = RoInitialize(RO_INIT_MULTITHREADED);
    if (FAILED(hr)) return 1;

    HSTRING cls = nullptr;
    MakeHString(L"Windows.ApplicationModel.Core.CoreApplication", &cls);
    CoreApp::ICoreApplication* core_app = nullptr;
    if (SUCCEEDED(RoGetActivationFactory(cls, __uuidof(CoreApp::ICoreApplication), (void**)&core_app)) && core_app) {
        ShaleApp app;
        core_app->Run(&app);
        core_app->Release();
    }
    if (cls) WindowsDeleteString(cls);
    RoUninitialize();
    return 0;
}
