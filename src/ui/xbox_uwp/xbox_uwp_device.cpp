#include "ui/xbox_uwp/xbox_main_internal.hpp"
#include "backends/d3d12/d3d12_engine.h"
#include "ui/xbox_uwp/xbox_log.h"
#include "ui/xbox_uwp/xbox_runner.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" volatile LONG g_xbox_ui_frame = 0;
extern "C" volatile LONG g_xbox_pad_count = 0;
extern "C" volatile LONG g_xbox_pad_events = 0;
extern "C" volatile LONG g_xbox_win_active = 1;
extern "C" volatile LONG g_xbox_win_visible = 1;
extern "C" volatile LONG g_xbox_last_pres_hr = 0;

typedef BOOL (WINAPI *PFN_GetSysCpuSets)(PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG);
typedef BOOL (WINAPI *PFN_SetThrCpuSets)(HANDLE, const ULONG*, ULONG);
static LONG              g_cpuset_init = 0;
static ULONG             g_cpu_set_ids[64] = {};
static int               g_n_cpu_sets = 0;
static PFN_SetThrCpuSets g_fn_set_thr_cpu_sets = nullptr;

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

void xbox_uwp_hstring_to_utf8(HSTRING hs, char* out, size_t out_sz) {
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

HRESULT xbox_uwp_make_hstring(const wchar_t* ws, HSTRING* out) {
    return WindowsCreateString(ws, (UINT32)wcslen(ws), out);
}

void xbox_uwp_apply_launch_view_args(const char* args) {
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

void xbox_uwp_query_paths(char* local_dir, size_t local_sz, char* install_dir, size_t install_sz) {
    local_dir[0] = '\0';
    install_dir[0] = '\0';

    {
        HSTRING cls = nullptr;
        xbox_uwp_make_hstring(L"Windows.Storage.ApplicationData", &cls);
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
                            xbox_uwp_hstring_to_utf8(path, local_dir, local_sz);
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

    {
        HSTRING cls = nullptr;
        xbox_uwp_make_hstring(L"Windows.ApplicationModel.Package", &cls);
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
                            xbox_uwp_hstring_to_utf8(path, install_dir, install_sz);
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

bool XboxPresenter::Init(IUnknown* core_window) {
    if (core_window) {
        core_window->AddRef();
        XboxSafeRelease(core_window_ref);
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

bool XboxPresenter::ReinitD3D11() {
    XboxSafeRelease(d3d11_bb);
    XboxSafeRelease(swapchain1);
    XboxSafeRelease(d3d11_ctx);
    XboxSafeRelease(d3d11_dev);
    XboxSafeRelease(adapter3);
    XboxSafeRelease(factory);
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

bool XboxPresenter::InitD3D11(IDXGIAdapter1* ad, IUnknown* core_window) {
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

void XboxPresenter::Present(const uint32_t* fb_bgra) {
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

void XboxPresenter::Shutdown() {
    XboxSafeRelease(d3d11_bb);
    XboxSafeRelease(d3d11_ctx);
    XboxSafeRelease(d3d11_dev);
    XboxSafeRelease(swapchain1);
    XboxSafeRelease(adapter3);
    XboxSafeRelease(factory);
    XboxSafeRelease(core_window_ref);
    ready = false;
}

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
