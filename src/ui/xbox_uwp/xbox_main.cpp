#include "ui/xbox_uwp/xbox_main_internal.hpp"
#include "backends/cpu/cpu_jaguar.h"
#include "backends/d3d12/d3d12_engine.h"
#include "ui/xbox_uwp/xbox_log.h"
#include "ui/xbox_uwp/xbox_runner.h"
#include "ui/xbox_uwp/xbox_server.h"

#include <stdio.h>
#include <stdlib.h>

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
            auto* act_cb = XboxMakeTypedHandler<
                Found::ITypedEventHandler<CoreApp::CoreApplicationView*, AppModel::Activation::IActivatedEventArgs*>,
                CoreApp::ICoreApplicationView, AppModel::Activation::IActivatedEventArgs>(
                [](CoreApp::ICoreApplicationView*, AppModel::Activation::IActivatedEventArgs* args) -> HRESULT {
                    if (!args) return S_OK;
                    AppModel::Activation::ILaunchActivatedEventArgs* largs = nullptr;
                    if (SUCCEEDED(args->QueryInterface(__uuidof(AppModel::Activation::ILaunchActivatedEventArgs), (void**)&largs)) && largs) {
                        HSTRING hs = nullptr;
                        if (SUCCEEDED(largs->get_Arguments(&hs)) && hs) {
                            char abuf[512];
                            xbox_uwp_hstring_to_utf8(hs, abuf, sizeof(abuf));
                            xbox_uwp_apply_launch_view_args(abuf);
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
                                xbox_uwp_hstring_to_utf8(hs, ubuf, sizeof(ubuf));
                                xbox_uwp_apply_launch_view_args(ubuf);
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
        xbox_uwp_query_paths(local_dir, sizeof(local_dir), install_dir, sizeof(install_dir));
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
        auto* closed_cb = XboxMakeTypedHandler<
            Found::ITypedEventHandler<UICore::CoreWindow*, UICore::CoreWindowEventArgs*>,
            UICore::ICoreWindow, UICore::ICoreWindowEventArgs>(
            [this](UICore::ICoreWindow*, UICore::ICoreWindowEventArgs*) -> HRESULT {
                closed_ = true;
                return S_OK;
            });
        window_->add_Closed(closed_cb, &tok);
        closed_cb->Release();

        auto* key_cb = XboxMakeTypedHandler<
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

        auto* act_win_cb = XboxMakeTypedHandler<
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

        auto* vis_cb = XboxMakeTypedHandler<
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

        auto* char_cb = XboxMakeTypedHandler<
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

        {
            HSTRING ncls = nullptr;
            xbox_uwp_make_hstring(L"Windows.UI.Core.SystemNavigationManager", &ncls);
            UICore::ISystemNavigationManagerStatics* nstat = nullptr;
            if (SUCCEEDED(RoGetActivationFactory(ncls, __uuidof(UICore::ISystemNavigationManagerStatics), (void**)&nstat)) && nstat) {
                UICore::ISystemNavigationManager* nav = nullptr;
                if (SUCCEEDED(nstat->GetForCurrentView(&nav)) && nav) {
                    auto* back_cb = XboxMakeTypedHandler<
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
        XboxSafeRelease(unk);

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
            xbox_uwp_make_hstring(L"Windows.System.MemoryManager", &mcls);
            RoGetActivationFactory(mcls, __uuidof(Sys::IMemoryManagerStatics), (void**)&mem_stat);
            if (mcls) WindowsDeleteString(mcls);
        }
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
            if (disp) disp->ProcessEvents(UICore::CoreProcessEventsOption_ProcessAllIfPresent);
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
        XboxSafeRelease(mem_stat);
        XboxSafeRelease(disp);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Uninitialize() override {
        xbox_server_stop();
        xbox_runner_shutdown();
        gamepad_.Shutdown();
        presenter_.Shutdown();
        free(fb_);
        fb_ = nullptr;
        XboxSafeRelease(window_);
        xbox_log_shutdown();
        return S_OK;
    }
};

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR cmdLine, int) {
    if (cmdLine && cmdLine[0]) {
        char abuf[512];
        WideCharToMultiByte(CP_UTF8, 0, cmdLine, -1, abuf, sizeof(abuf), nullptr, nullptr);
        xbox_uwp_apply_launch_view_args(abuf);
    }
    HRESULT hr = RoInitialize(RO_INIT_MULTITHREADED);
    if (FAILED(hr)) return 1;

    HSTRING cls = nullptr;
    xbox_uwp_make_hstring(L"Windows.ApplicationModel.Core.CoreApplication", &cls);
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
