#include "monitor_internal.hpp"

Config g_cfg;
std::string g_lan_ip = "127.0.0.1";
std::atomic<bool> g_stop{false};
CRITICAL_SECTION g_json_cs;
CRITICAL_SECTION g_chat_cs;
std::string g_json_snapshot = "{}";
ULONGLONG g_start_tick = 0;
static void* __stdcall adl_alloc(int sz) { return malloc((size_t)(sz > 0 ? sz : 1)); }


static uint32_t find_shale_pid(double& out_ram_mb, uint64_t& out_proc_time, PFN_GetProcessMemoryInfo fn_pmi) {
    out_ram_mb = 0.0;
    out_proc_time = 0;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return 0;
    PROCESSENTRY32W pe = {};
    pe.dwSize = sizeof(pe);
    uint32_t pid = 0;
    if (Process32FirstW(snap, &pe)) {
        do {
            if (_wcsicmp(pe.szExeFile, L"shale.exe") == 0) {
                pid = pe.th32ProcessID;
                break;
            }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    if (pid && fn_pmi) {
        HANDLE hp = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
        if (hp) {
            PROCESS_MEMORY_COUNTERS pmc = {};
            if (fn_pmi(hp, &pmc, sizeof(pmc))) {
                out_ram_mb = (double)pmc.WorkingSetSize / (1024.0 * 1024.0);
            }
            FILETIME ct, et, kt, ut;
            if (GetProcessTimes(hp, &ct, &et, &kt, &ut)) {
                ULARGE_INTEGER k, u;
                k.LowPart = kt.dwLowDateTime; k.HighPart = kt.dwHighDateTime;
                u.LowPart = ut.dwLowDateTime; u.HighPart = ut.dwHighDateTime;
                out_proc_time = k.QuadPart + u.QuadPart;
            }
            CloseHandle(hp);
        }
    }
    return pid;
}

static void parse_luid_from_pdh_name(const wchar_t* s, uint64_t& hi, uint64_t& lo, std::string& eng) {
    hi = 0; lo = 0; eng.clear();
    const wchar_t* p = wcsstr(s, L"luid_0x");
    if (p) {
        unsigned long long h = 0, l = 0;
        if (swscanf(p, L"luid_0x%llx_0x%llx", &h, &l) == 2) {
            hi = (uint64_t)h;
            lo = (uint64_t)l;
        }
    }
    const wchar_t* e = wcsstr(s, L"engtype_");
    if (e) {
        e += 8;
        while (*e && *e != L')' && *e != L' ') {
            eng.push_back((char)(*e));
            e++;
        }
    }
}


static DWORD WINAPI telemetry_thread(LPVOID) {
    std::string cpu_brand = read_cpu_brand();
    std::vector<uint8_t> is_p_core;
    int p_cores = 0, e_cores = 0, n_threads = 1;
    detect_pe_cores(is_p_core, p_cores, e_cores, n_threads);

    /* Dynamic DLL loads (zero hard PE imports) */
    HMODULE h_ntdll = GetModuleHandleW(L"ntdll.dll");
    auto fn_ntqsi = h_ntdll ? (PFN_NtQuerySystemInformation)(void*)GetProcAddress(h_ntdll, "NtQuerySystemInformation") : nullptr;

    HMODULE h_psapi = LoadLibraryW(L"psapi.dll");
    auto fn_pmi = h_psapi ? (PFN_GetProcessMemoryInfo)(void*)GetProcAddress(h_psapi, "GetProcessMemoryInfo") : nullptr;

    HMODULE h_dxgi = LoadLibraryW(L"dxgi.dll");
    auto fn_create_dxgi = h_dxgi ? (PFN_CreateDXGIFactory1)(void*)GetProcAddress(h_dxgi, "CreateDXGIFactory1") : nullptr;

    HMODULE h_pdh = LoadLibraryW(L"pdh.dll");
    auto fn_pdh_open = h_pdh ? (PFN_PdhOpenQueryW)(void*)GetProcAddress(h_pdh, "PdhOpenQueryW") : nullptr;
    auto fn_pdh_close = h_pdh ? (PFN_PdhCloseQuery)(void*)GetProcAddress(h_pdh, "PdhCloseQuery") : nullptr;
    auto fn_pdh_add = h_pdh ? (PFN_PdhAddEnglishCounterW)(void*)GetProcAddress(h_pdh, "PdhAddEnglishCounterW") : nullptr;
    auto fn_pdh_collect = h_pdh ? (PFN_PdhCollectQueryData)(void*)GetProcAddress(h_pdh, "PdhCollectQueryData") : nullptr;
    auto fn_pdh_val = h_pdh ? (PFN_PdhGetFormattedCounterValue)(void*)GetProcAddress(h_pdh, "PdhGetFormattedCounterValue") : nullptr;
    auto fn_pdh_arr = h_pdh ? (PFN_PdhGetFormattedCounterArrayW)(void*)GetProcAddress(h_pdh, "PdhGetFormattedCounterArrayW") : nullptr;

    /* AMD ADL2 */
    HMODULE h_adl = LoadLibraryW(L"atiadlxx.dll");
    ADL_CONTEXT_HANDLE adl_ctx = nullptr;
    PFN_ADL2_Main_Control_Destroy fn_adl_destroy = nullptr;
    PFN_ADL2_New_QueryPMLogData_Get fn_adl_pm = nullptr;
    int adl_gpu_idx = -1;
    if (h_adl) {
        auto fn_create = (PFN_ADL2_Main_Control_Create)(void*)GetProcAddress(h_adl, "ADL2_Main_Control_Create");
        auto fn_num = (PFN_ADL2_Adapter_NumberOfAdapters_Get)(void*)GetProcAddress(h_adl, "ADL2_Adapter_NumberOfAdapters_Get");
        auto fn_info = (PFN_ADL2_Adapter_AdapterInfo_Get)(void*)GetProcAddress(h_adl, "ADL2_Adapter_AdapterInfo_Get");
        fn_adl_destroy = (PFN_ADL2_Main_Control_Destroy)(void*)GetProcAddress(h_adl, "ADL2_Main_Control_Destroy");
        fn_adl_pm = (PFN_ADL2_New_QueryPMLogData_Get)(void*)GetProcAddress(h_adl, "ADL2_New_QueryPMLogData_Get");
        if (fn_create && fn_num && fn_info && fn_adl_pm && fn_create(adl_alloc, 1, &adl_ctx) == 0 && adl_ctx) {
            int n_ad = 0;
            if (fn_num(adl_ctx, &n_ad) == 0 && n_ad > 0) {
                std::vector<AdlAdapterInfo> infos((size_t)n_ad);
                memset(infos.data(), 0, infos.size() * sizeof(AdlAdapterInfo));
                if (fn_info(adl_ctx, infos.data(), (int)(infos.size() * sizeof(AdlAdapterInfo))) == 0) {
                    for (int i = 0; i < n_ad; i++) {
                        std::string an = infos[(size_t)i].strAdapterName;
                        if (an.find("AMD") != std::string::npos || an.find("Radeon") != std::string::npos ||
                            infos[(size_t)i].iVendorID == 0x1002 || infos[(size_t)i].iVendorID == 1002) {
                            AdlPMLogDataOutput pm = {};
                            pm.size = (int)sizeof(pm);
                            if (fn_adl_pm(adl_ctx, infos[(size_t)i].iAdapterIndex, &pm) == 0) {
                                adl_gpu_idx = infos[(size_t)i].iAdapterIndex;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    /* PDH Query */
    PDH_HQUERY pdh_q = nullptr;
    PDH_HCOUNTER c_gpu = nullptr, c_gpu_vram = nullptr, c_gpu_sh = nullptr;
    PDH_HCOUNTER c_cr = nullptr, c_cw = nullptr, c_fr = nullptr, c_fw = nullptr;
    bool pdh_ok = false;
    if (fn_pdh_open && fn_pdh_add && fn_pdh_collect && fn_pdh_val && fn_pdh_arr) {
        if (fn_pdh_open(nullptr, 0, &pdh_q) == ERROR_SUCCESS) {
            fn_pdh_add(pdh_q, L"\\GPU Engine(*)\\Utilization Percentage", 0, &c_gpu);
            fn_pdh_add(pdh_q, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &c_gpu_vram);
            fn_pdh_add(pdh_q, L"\\GPU Adapter Memory(*)\\Shared Usage", 0, &c_gpu_sh);
            fn_pdh_add(pdh_q, L"\\LogicalDisk(C:)\\Disk Read Bytes/sec", 0, &c_cr);
            fn_pdh_add(pdh_q, L"\\LogicalDisk(C:)\\Disk Write Bytes/sec", 0, &c_cw);
            fn_pdh_add(pdh_q, L"\\LogicalDisk(F:)\\Disk Read Bytes/sec", 0, &c_fr);
            fn_pdh_add(pdh_q, L"\\LogicalDisk(F:)\\Disk Write Bytes/sec", 0, &c_fw);
            fn_pdh_collect(pdh_q);
            pdh_ok = true;
        }
    }

    std::vector<SysProcPerfInfo> prev_cpu((size_t)n_threads);
    std::vector<SysProcPerfInfo> curr_cpu((size_t)n_threads);
    bool have_prev_cpu = false;
    uint32_t prev_pid = 0;
    uint64_t prev_proc_time = 0;
    ULONGLONG prev_wall = GetTickCount64();

    if (fn_ntqsi) {
        ULONG ret_len = 0;
        if (fn_ntqsi(8 /*SystemProcessorPerformanceInformation*/, prev_cpu.data(),
                     (ULONG)(prev_cpu.size() * sizeof(SysProcPerfInfo)), &ret_len) == 0) {
            have_prev_cpu = true;
        }
    }

    static const GUID kIidDXGIFactory1 = { 0x770aae78, 0xf26f, 0x4dba, { 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87 } };
    static const GUID kIidDXGIAdapter3 = { 0x645967a4, 0x1392, 0x4310, { 0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd } };

    int tick_count = 0;
    std::vector<ModelFile> cached_models;
    std::vector<std::string> cached_bpes;
    std::vector<std::string> cached_rag_packs;
    bool cached_rag_ok = false;
    TrainerState cached_tr;

    while (!g_stop.load()) {
        Sleep(1000);
        ULONGLONG now_wall = GetTickCount64();
        double dt_sec = (double)(now_wall - prev_wall) / 1000.0;
        if (dt_sec < 0.1) dt_sec = 1.0;
        prev_wall = now_wall;

        /* 1. Per-thread CPU utilization */
        std::vector<double> thr_pct((size_t)n_threads, 0.0);
        double cpu_total = 0.0, cpu_kern = 0.0, p_avg = 0.0, e_avg = 0.0;
        int p_cnt = 0, e_cnt = 0;
        if (fn_ntqsi) {
            ULONG ret_len = 0;
            if (fn_ntqsi(8, curr_cpu.data(), (ULONG)(curr_cpu.size() * sizeof(SysProcPerfInfo)), &ret_len) == 0) {
                if (have_prev_cpu) {
                    double sum_busy = 0.0, sum_kern = 0.0, sum_tot = 0.0;
                    for (int i = 0; i < n_threads; i++) {
                        int64_t d_idle = curr_cpu[(size_t)i].IdleTime.QuadPart - prev_cpu[(size_t)i].IdleTime.QuadPart;
                        int64_t d_kern = curr_cpu[(size_t)i].KernelTime.QuadPart - prev_cpu[(size_t)i].KernelTime.QuadPart;
                        int64_t d_user = curr_cpu[(size_t)i].UserTime.QuadPart - prev_cpu[(size_t)i].UserTime.QuadPart;
                        int64_t d_tot = d_kern + d_user;
                        double busy = (d_tot > 0) ? (100.0 * (double)(d_tot - d_idle) / (double)d_tot) : 0.0;
                        double kern = (d_tot > 0) ? (100.0 * (double)(d_kern - d_idle) / (double)d_tot) : 0.0;
                        busy = std::max(0.0, std::min(100.0, busy));
                        kern = std::max(0.0, std::min(100.0, kern));
                        thr_pct[(size_t)i] = busy;
                        sum_busy += (double)(d_tot - d_idle);
                        sum_kern += (double)(d_kern - d_idle);
                        sum_tot += (double)d_tot;
                        if (is_p_core[(size_t)i]) { p_avg += busy; p_cnt++; }
                        else { e_avg += busy; e_cnt++; }
                    }
                    if (sum_tot > 0.0) {
                        cpu_total = std::max(0.0, std::min(100.0, 100.0 * sum_busy / sum_tot));
                        cpu_kern = std::max(0.0, std::min(100.0, 100.0 * sum_kern / sum_tot));
                    }
                    if (p_cnt > 0) p_avg /= p_cnt;
                    if (e_cnt > 0) e_avg /= e_cnt;
                }
                prev_cpu = curr_cpu;
                have_prev_cpu = true;
            }
        }

        /* 2. System RAM */
        MEMORYSTATUSEX msx = {};
        msx.dwLength = sizeof(msx);
        GlobalMemoryStatusEx(&msx);
        double ram_total_gb = (double)msx.ullTotalPhys / (1024.0 * 1024.0 * 1024.0);
        double ram_avail_gb = (double)msx.ullAvailPhys / (1024.0 * 1024.0 * 1024.0);
        double ram_used_gb = ram_total_gb - ram_avail_gb;

        /* 3. Process info (shale.exe) */
        double shale_ram_mb = 0.0;
        uint64_t proc_time = 0;
        uint32_t shale_pid = find_shale_pid(shale_ram_mb, proc_time, fn_pmi);
        double shale_cpu_pct = 0.0;
        if (shale_pid && shale_pid == prev_pid && proc_time >= prev_proc_time) {
            double d_100ns = (double)(proc_time - prev_proc_time);
            shale_cpu_pct = std::max(0.0, std::min(100.0, (d_100ns / (dt_sec * 1e7 * (double)n_threads)) * 100.0));
        }
        prev_pid = shale_pid;
        prev_proc_time = proc_time;

        /* 4. DXGI GPU enumeration & VRAM */
        std::vector<GpuTelemetry> gpus;
        if (fn_create_dxgi) {
            IDXGIFactory1* fac = nullptr;
            if (SUCCEEDED(fn_create_dxgi(kIidDXGIFactory1, (void**)&fac)) && fac) {
                for (UINT i = 0; i < 8; i++) {
                    IDXGIAdapter1* ad = nullptr;
                    if (fac->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND || !ad) break;
                    DXGI_ADAPTER_DESC1 desc = {};
                    if (SUCCEEDED(ad->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                        GpuTelemetry g;
                        g.name = utf16_to_utf8(desc.Description);
                        g.vendor_id = desc.VendorId;
                        g.luid_high = (uint64_t)(uint32_t)desc.AdapterLuid.HighPart;
                        g.luid_low = (uint64_t)desc.AdapterLuid.LowPart;
                        g.is_amd = (desc.VendorId == 0x1002);
                        g.vram_total_mb = (double)desc.DedicatedVideoMemory / (1024.0 * 1024.0);
                        g.shared_total_mb = (double)desc.SharedSystemMemory / (1024.0 * 1024.0);
                        IDXGIAdapter3* ad3 = nullptr;
                        if (SUCCEEDED(ad->QueryInterface(kIidDXGIAdapter3, (void**)&ad3)) && ad3) {
                            DXGI_QUERY_VIDEO_MEMORY_INFO vmi = {};
                            if (SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi))) {
                                g.vram_used_mb = (double)vmi.CurrentUsage / (1024.0 * 1024.0);
                                g.vram_budget_mb = (double)vmi.Budget / (1024.0 * 1024.0);
                            }
                            if (SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &vmi))) {
                                g.shared_used_mb = (double)vmi.CurrentUsage / (1024.0 * 1024.0);
                            }
                            ad3->Release();
                        }
                        gpus.push_back(std::move(g));
                    }
                    ad->Release();
                }
                fac->Release();
            }
        }
        std::sort(gpus.begin(), gpus.end(), [](const GpuTelemetry& a, const GpuTelemetry& b) {
            return a.vram_total_mb > b.vram_total_mb;
        });

        /* 5. AMD ADL2 live hardware sensors */
        if (adl_ctx && adl_gpu_idx >= 0 && fn_adl_pm) {
            AdlPMLogDataOutput pm = {};
            pm.size = (int)sizeof(pm);
            if (fn_adl_pm(adl_ctx, adl_gpu_idx, &pm) == 0) {
                for (auto& g : gpus) {
                    if (!g.is_amd) continue;
                    g.has_adl = true;
                    auto get_s = [&](int id) -> double {
                        return (id >= 0 && id < 256 && pm.sensors[id].supported) ? (double)pm.sensors[id].value : -1.0;
                    };
                    double v;
                    if ((v = get_s(PMLOG_CLK_GFXCLK)) >= 0) g.clk_gfx_mhz = v;
                    if ((v = get_s(PMLOG_CLK_MEMCLK)) >= 0) g.clk_mem_mhz = v;
                    if ((v = get_s(PMLOG_TEMPERATURE_EDGE)) >= 0) g.temp_edge_c = v;
                    if ((v = get_s(PMLOG_TEMPERATURE_HOTSPOT)) >= 0) g.temp_hotspot_c = v;
                    if ((v = get_s(PMLOG_TEMPERATURE_MEM)) >= 0) g.temp_mem_c = v;
                    if ((v = get_s(PMLOG_FAN_RPM)) >= 0) g.fan_rpm = v;
                    if ((v = get_s(PMLOG_FAN_PERCENTAGE)) >= 0) g.fan_pct = v;
                    if ((v = get_s(PMLOG_INFO_ACTIVITY_GFX)) >= 0) g.util_gfx = v;
                    if ((v = get_s(PMLOG_INFO_ACTIVITY_MEM)) >= 0) g.util_mem = v;
                    if ((v = get_s(PMLOG_GFX_VOLTAGE)) >= 0) g.voltage_mv = v;
                    if ((v = get_s(PMLOG_BOARD_POWER_RDNA3)) > 0) g.power_w = v;
                    else if ((v = get_s(PMLOG_BOARD_POWER)) > 0) g.power_w = v;
                    else if ((v = get_s(PMLOG_ASIC_POWER)) > 0) g.power_w = v;
                    else if ((v = get_s(PMLOG_GFX_POWER)) > 0) g.power_w = v;
                    break;
                }
            }
        }

        /* 6. PDH GPU Engine + Disk I/O */
        DiskTelemetry disks[2];
        disks[0].label = "C:";
        disks[1].label = "F:";
        for (int di = 0; di < 2; di++) {
            ULARGE_INTEGER free_b = {}, tot_b = {}, tot_f = {};
            std::wstring root = (di == 0) ? L"C:\\" : L"F:\\";
            if (GetDiskFreeSpaceExW(root.c_str(), &free_b, &tot_b, &tot_f)) {
                disks[di].total_gb = (double)tot_b.QuadPart / (1024.0 * 1024.0 * 1024.0);
                disks[di].free_gb = (double)tot_f.QuadPart / (1024.0 * 1024.0 * 1024.0);
                disks[di].used_gb = disks[di].total_gb - disks[di].free_gb;
            }
        }

        if (pdh_ok && fn_pdh_collect(pdh_q) == ERROR_SUCCESS) {
            auto read_d = [&](PDH_HCOUNTER hc) -> double {
                PDH_FMT_COUNTERVALUE cv = {};
                if (hc && fn_pdh_val(hc, PDH_FMT_DOUBLE, nullptr, &cv) == ERROR_SUCCESS) return cv.doubleValue;
                return 0.0;
            };
            disks[0].read_mbs = read_d(c_cr) / (1024.0 * 1024.0);
            disks[0].write_mbs = read_d(c_cw) / (1024.0 * 1024.0);
            disks[1].read_mbs = read_d(c_fr) / (1024.0 * 1024.0);
            disks[1].write_mbs = read_d(c_fw) / (1024.0 * 1024.0);

            if (c_gpu) {
                DWORD bsz = 0, icnt = 0;
                PDH_STATUS st = fn_pdh_arr(c_gpu, PDH_FMT_DOUBLE, &bsz, &icnt, nullptr);
                if (st == (PDH_STATUS)PDH_MORE_DATA && bsz > 0) {
                    std::vector<uint8_t> buf(bsz);
                    auto* items = (PPDH_FMT_COUNTERVALUE_ITEM_W)buf.data();
                    if (fn_pdh_arr(c_gpu, PDH_FMT_DOUBLE, &bsz, &icnt, items) == ERROR_SUCCESS) {
                        for (DWORD k = 0; k < icnt; k++) {
                            if (!items[k].szName) continue;
                            uint64_t hi = 0, lo = 0;
                            std::string eng;
                            parse_luid_from_pdh_name(items[k].szName, hi, lo, eng);
                            double val = items[k].FmtValue.doubleValue;
                            if (val <= 0.0) continue;
                            for (auto& g : gpus) {
                                if (g.luid_high == hi && g.luid_low == lo) {
                                    if (eng.find("Compute") != std::string::npos) g.util_compute += val;
                                    else if (eng.find("3D") != std::string::npos) g.util_3d += val;
                                    else if (eng.find("Copy") != std::string::npos) g.util_copy += val;
                                    break;
                                }
                            }
                        }
                    }
                }
                for (auto& g : gpus) {
                    g.util_compute = std::min(100.0, g.util_compute);
                    g.util_3d = std::min(100.0, g.util_3d);
                    g.util_copy = std::min(100.0, g.util_copy);
                    if (!g.has_adl) {
                        g.util_gfx = std::max(g.util_compute, g.util_3d);
                    }
                }
            }
            /* System-wide VRAM & Shared GPU memory via PDH (matches Task Manager) */
            auto read_mem_counter = [&](PDH_HCOUNTER hc, bool is_shared) {
                if (!hc) return;
                DWORD bsz = 0, icnt = 0;
                PDH_STATUS st = fn_pdh_arr(hc, PDH_FMT_DOUBLE, &bsz, &icnt, nullptr);
                if (st == (PDH_STATUS)PDH_MORE_DATA && bsz > 0) {
                    std::vector<uint8_t> buf(bsz);
                    auto* items = (PPDH_FMT_COUNTERVALUE_ITEM_W)buf.data();
                    if (fn_pdh_arr(hc, PDH_FMT_DOUBLE, &bsz, &icnt, items) == ERROR_SUCCESS) {
                        for (DWORD k = 0; k < icnt; k++) {
                            if (!items[k].szName) continue;
                            uint64_t hi = 0, lo = 0; std::string eng;
                            parse_luid_from_pdh_name(items[k].szName, hi, lo, eng);
                            double mb = items[k].FmtValue.doubleValue / (1024.0 * 1024.0);
                            if (mb <= 0.0) continue;
                            for (auto& g : gpus) {
                                if (g.luid_high == hi && g.luid_low == lo) {
                                    if (is_shared) g.shared_used_mb = mb;
                                    else g.vram_used_mb = mb;
                                    break;
                                }
                            }
                        }
                    }
                }
            };
            read_mem_counter(c_gpu_vram, false);
            read_mem_counter(c_gpu_sh, true);
        }

        /* 7. Training log (1 Hz) & models dir (every 5s) */
        cached_tr = parse_training_log(g_cfg.log_path);
        cached_tr.pid = shale_pid;
        cached_tr.running = (shale_pid != 0 && !cached_tr.finished);
        cached_tr.proc_ram_mb = shale_ram_mb;
        cached_tr.proc_cpu_pct = shale_cpu_pct;

        if ((tick_count % 5) == 0) {
            cached_models = scan_models_dir(g_cfg.models_dir);
            cached_bpes.clear();
            std::string bpat = g_cfg.data_dir + "\\*.silbpe";
            WIN32_FIND_DATAA fd = {};
            HANDLE hf = FindFirstFileA(bpat.c_str(), &fd);
            if (hf != INVALID_HANDLE_VALUE) {
                do {
                    if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) cached_bpes.push_back(fd.cFileName);
                } while (FindNextFileA(hf, &fd));
                FindClose(hf);
                std::sort(cached_bpes.begin(), cached_bpes.end());
            }
            cached_rag_packs.clear();
            std::string rpat = g_cfg.data_dir + "\\rag_*.txt";
            WIN32_FIND_DATAA rfd = {};
            HANDLE hr = FindFirstFileA(rpat.c_str(), &rfd);
            if (hr != INVALID_HANDLE_VALUE) {
                do {
                    if (!(rfd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                        cached_rag_packs.push_back(rfd.cFileName);
                    }
                } while (FindNextFileA(hr, &rfd));
                FindClose(hr);
                std::sort(cached_rag_packs.begin(), cached_rag_packs.end(), [](const std::string& a, const std::string& b) {
                    if (a == "rag_wiki_2026.txt") return true;
                    if (b == "rag_wiki_2026.txt") return false;
                    return a < b;
                });
            }
            cached_rag_ok = !cached_rag_packs.empty();
        }
        tick_count++;

        /* 8. Serialize JSON snapshot */
        uint64_t ts_now = GetTickCount64();
        double up_sec = (double)(ts_now - g_start_tick) / 1000.0;
        std::string j = build_telemetry_json(
            cpu_brand, p_cores, e_cores, n_threads,
            cpu_total, cpu_kern, p_avg, e_avg, thr_pct, is_p_core,
            ram_total_gb, ram_used_gb, ram_avail_gb,
            gpus, disks, cached_tr, cached_models, cached_bpes,
            cached_rag_ok, cached_rag_packs, ts_now, up_sec);
        EnterCriticalSection(&g_json_cs);
        g_json_snapshot.swap(j);
        LeaveCriticalSection(&g_json_cs);
    }

    if (pdh_q && fn_pdh_close) fn_pdh_close(pdh_q);
    if (adl_ctx && fn_adl_destroy) fn_adl_destroy(adl_ctx);
    if (h_adl) FreeLibrary(h_adl);
    if (h_pdh) FreeLibrary(h_pdh);
    if (h_dxgi) FreeLibrary(h_dxgi);
    if (h_psapi) FreeLibrary(h_psapi);
    return 0;
}


static void send_all(SOCKET s, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        int chunk = (int)std::min<size_t>(len - off, 65536);
        int n = send(s, data + off, chunk, 0);
        if (n <= 0) break;
        off += (size_t)n;
    }
}

static void send_http(SOCKET s, int code, const char* status, const char* ctype, const std::string& body) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Cache-Control: no-cache, no-store, must-revalidate\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n",
                        code, status, ctype, body.size());
    if (hlen > 0) send_all(s, hdr, (size_t)hlen);
    if (!body.empty()) send_all(s, body.data(), body.size());
}


static DWORD WINAPI client_thread(LPVOID param) {
    SOCKET cs = (SOCKET)(uintptr_t)param;
    DWORD to = 30000;
    setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, (const char*)&to, sizeof(to));
    std::string req;
    char buf[4096];
    int n = recv(cs, buf, (int)sizeof(buf) - 1, 0);
    if (n > 0) {
        req.assign(buf, (size_t)n);
        size_t hdr_end = req.find("\r\n\r\n");
        if (hdr_end != std::string::npos) {
            size_t cl_pos = req.find("Content-Length:");
            if (cl_pos == std::string::npos) cl_pos = req.find("content-length:");
            size_t cl_val = 0;
            if (cl_pos != std::string::npos && cl_pos < hdr_end) {
                cl_val = (size_t)std::max(0L, std::min(65536L, strtol(req.c_str() + cl_pos + 15, nullptr, 10)));
            }
            size_t body_off = hdr_end + 4;
            while (req.size() - body_off < cl_val && req.size() < 70000) {
                int m = recv(cs, buf, (int)sizeof(buf), 0);
                if (m <= 0) break;
                req.append(buf, (size_t)m);
            }
        }
        char method[16] = {}, path[512] = {};
        if (sscanf(req.c_str(), "%15s %511s", method, path) == 2) {
            char* q = strchr(path, '?');
            if (q) *q = '\0';
            if (strcmp(path, "/api/stats") == 0) {
                std::string body;
                EnterCriticalSection(&g_json_cs);
                body = g_json_snapshot;
                LeaveCriticalSection(&g_json_cs);
                send_http(cs, 200, "OK", "application/json; charset=utf-8", body);
            } else if (strcmp(path, "/api/moe") == 0) {
                std::string mp = g_cfg.moe_json_path.empty()
                    ? (g_cfg.data_dir + "\\evals\\results\\moe_inspect_latest.json")
                    : g_cfg.moe_json_path;
                std::string mjson = read_text_shared(mp);
                if (!mjson.empty() && mjson[0] == '{') {
                    send_http(cs, 200, "OK", "application/json; charset=utf-8", mjson);
                } else {
                    send_http(cs, 200, "OK", "application/json; charset=utf-8", "{\"available\":false}");
                }
            } else if (strcmp(path, "/api/chat") == 0 && strcmp(method, "POST") == 0) {
                size_t hdr_end2 = req.find("\r\n\r\n");
                std::string body = (hdr_end2 != std::string::npos) ? req.substr(hdr_end2 + 4) : "";
                send_http(cs, 200, "OK", "application/json; charset=utf-8", run_chat_generate(body));
            } else if (strcmp(path, "/api/chat") == 0 && strcmp(method, "OPTIONS") == 0) {
                send_http(cs, 204, "No Content", "text/plain", "");
            } else if (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0) {
                std::string ipath = g_cfg.web_dir;
                if (!ipath.empty() && ipath.back() != '/' && ipath.back() != '\\') ipath.push_back('/');
                ipath += "index.html";
                std::string html = read_text_shared(ipath);
                if (!html.empty()) {
                    send_http(cs, 200, "OK", "text/html; charset=utf-8", html);
                } else {
                    send_http(cs, 404, "Not Found", "text/plain", "index.html not found in " + ipath);
                }
            } else if (strcmp(path, "/styles.css") == 0 ||
           (strncmp(path, "/app", 4) == 0 && is_safe_filename(path + 1, ".js"))) {
                std::string apath = g_cfg.web_dir;
                if (!apath.empty() && apath.back() != '/' && apath.back() != '\\') apath.push_back('/');
                apath += (path + 1);
                std::string asset = read_text_shared(apath);
                if (!asset.empty()) {
                    const char* ct = (strcmp(path, "/styles.css") == 0)
                        ? "text/css; charset=utf-8"
                        : "application/javascript; charset=utf-8";
                    send_http(cs, 200, "OK", ct, asset);
                } else {
                    send_http(cs, 404, "Not Found", "text/plain", "Asset not found");
                }
            } else if (strcmp(path, "/favicon.ico") == 0) {
                send_http(cs, 204, "No Content", "image/x-icon", "");
            } else {
                send_http(cs, 404, "Not Found", "text/plain", "Not Found");
            }
        }
    }
    closesocket(cs);
    return 0;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) g_cfg.port = atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) g_cfg.host = argv[++i];
        else if (a == "--web-dir" && i + 1 < argc) g_cfg.web_dir = argv[++i];
        else if (a == "--log" && i + 1 < argc) g_cfg.log_path = argv[++i];
        else if (a == "--models-dir" && i + 1 < argc) g_cfg.models_dir = argv[++i];
        else if (a == "--data-dir" && i + 1 < argc) g_cfg.data_dir = argv[++i];
        else if (a == "--shale-exe" && i + 1 < argc) g_cfg.shale_exe = argv[++i];
        else if (a == "--moe-json" && i + 1 < argc) g_cfg.moe_json_path = argv[++i];
        else if (a == "--tok-per-step" && i + 1 < argc) g_cfg.tok_per_step = strtoull(argv[++i], nullptr, 10);
    }

    WSADATA wsa = {};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[MON] WSAStartup failed.\n");
        return 1;
    }

    g_start_tick = GetTickCount64();
    g_lan_ip = detect_lan_ip();
    InitializeCriticalSection(&g_json_cs);
    InitializeCriticalSection(&g_chat_cs);

    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) {
        fprintf(stderr, "[MON] socket() failed.\n");
        return 1;
    }
    int yes = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&yes, sizeof(yes));

    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short)g_cfg.port);
    if (g_cfg.host == "0.0.0.0") addr.sin_addr.s_addr = INADDR_ANY;
    else inet_pton(AF_INET, g_cfg.host.c_str(), &addr.sin_addr);

    if (bind(ls, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(ls, 32) != 0) {
        fprintf(stderr, "[MON] bind/listen failed on %s:%d (err=%d)\n", g_cfg.host.c_str(), g_cfg.port, WSAGetLastError());
        closesocket(ls);
        return 1;
    }

    HANDLE ht = CreateThread(nullptr, 0, telemetry_thread, nullptr, 0, nullptr);
    printf("[SHALE-MONITOR] Desktop RDNA 3 Utilization & Training Monitor\n");
    printf("  Local URL  : http://localhost:%d\n", g_cfg.port);
    printf("  LAN URL    : http://%s:%d\n", g_lan_ip.c_str(), g_cfg.port);
    printf("  Log File   : %s\n", g_cfg.log_path.c_str());
    printf("  Models Dir : %s\n", g_cfg.models_dir.c_str());
    printf("  Web Dir    : %s\n", g_cfg.web_dir.c_str());
    fflush(stdout);

    while (!g_stop.load()) {
        SOCKET cs = accept(ls, nullptr, nullptr);
        if (cs == INVALID_SOCKET) break;
        HANDLE hc = CreateThread(nullptr, 0, client_thread, (LPVOID)(uintptr_t)cs, 0, nullptr);
        if (hc) CloseHandle(hc);
        else closesocket(cs);
    }

    g_stop.store(true);
    closesocket(ls);
    shutdown_chat_server();
    if (ht) { WaitForSingleObject(ht, 3000); CloseHandle(ht); }
    DeleteCriticalSection(&g_chat_cs);
    DeleteCriticalSection(&g_json_cs);
    WSACleanup();
    return 0;
}
