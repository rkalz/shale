#ifndef _WIN32
#error "desktop_monitor.cpp is Windows-only"
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <tlhelp32.h>
#include <psapi.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <dxgi1_4.h>
#include <winternl.h>
#include <cpuid.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* Minimal AMD ADL2 definitions (loaded dynamically from atiadlxx.dll) */
typedef void* ADL_CONTEXT_HANDLE;
typedef void* (__stdcall *ADL_MAIN_MALLOC_CALLBACK)(int);
typedef int (*PFN_ADL2_Main_Control_Create)(ADL_MAIN_MALLOC_CALLBACK, int, ADL_CONTEXT_HANDLE*);
typedef int (*PFN_ADL2_Main_Control_Destroy)(ADL_CONTEXT_HANDLE);
typedef int (*PFN_ADL2_Adapter_NumberOfAdapters_Get)(ADL_CONTEXT_HANDLE, int*);

struct AdlAdapterInfo {
    int iSize;
    int iAdapterIndex;
    char strUDID[256];
    int iBusNumber;
    int iDeviceNumber;
    int iFunctionNumber;
    int iVendorID;
    char strAdapterName[256];
    char strDisplayName[256];
    int iPresent;
    int iExist;
    char strDriverPath[256];
    char strDriverPathExt[256];
    char strPNPString[256];
    int iOSDisplayIndex;
};

struct AdlSingleSensorData {
    int supported;
    int value;
};

struct AdlPMLogDataOutput {
    int size;
    AdlSingleSensorData sensors[256];
};

typedef int (*PFN_ADL2_Adapter_AdapterInfo_Get)(ADL_CONTEXT_HANDLE, AdlAdapterInfo*, int);
typedef int (*PFN_ADL2_New_QueryPMLogData_Get)(ADL_CONTEXT_HANDLE, int, AdlPMLogDataOutput*);

enum AdlPmSensorId {
    PMLOG_CLK_GFXCLK = 1,
    PMLOG_CLK_MEMCLK = 2,
    PMLOG_TEMPERATURE_EDGE = 8,
    PMLOG_TEMPERATURE_MEM = 9,
    PMLOG_FAN_RPM = 14,
    PMLOG_FAN_PERCENTAGE = 15,
    PMLOG_INFO_ACTIVITY_GFX = 19,
    PMLOG_INFO_ACTIVITY_MEM = 20,
    PMLOG_GFX_VOLTAGE = 21,
    PMLOG_ASIC_POWER = 23,
    PMLOG_TEMPERATURE_HOTSPOT = 27,
    PMLOG_GFX_POWER = 30,
    PMLOG_BOARD_POWER = 53,
    PMLOG_BOARD_POWER_RDNA3 = 73
};

static void* __stdcall adl_alloc(int sz) { return malloc((size_t)(sz > 0 ? sz : 1)); }

/* Dynamic library function types */
typedef HRESULT (WINAPI *PFN_CreateDXGIFactory1)(REFIID riid, void** ppFactory);
typedef BOOL (WINAPI *PFN_GetProcessMemoryInfo)(HANDLE, PPROCESS_MEMORY_COUNTERS, DWORD);
typedef NTSTATUS (NTAPI *PFN_NtQuerySystemInformation)(ULONG, PVOID, ULONG, PULONG);
typedef PDH_STATUS (WINAPI *PFN_PdhOpenQueryW)(LPCWSTR, DWORD_PTR, PDH_HQUERY*);
typedef PDH_STATUS (WINAPI *PFN_PdhCloseQuery)(PDH_HQUERY);
typedef PDH_STATUS (WINAPI *PFN_PdhAddEnglishCounterW)(PDH_HQUERY, LPCWSTR, DWORD_PTR, PDH_HCOUNTER*);
typedef PDH_STATUS (WINAPI *PFN_PdhCollectQueryData)(PDH_HQUERY);
typedef PDH_STATUS (WINAPI *PFN_PdhGetFormattedCounterValue)(PDH_HCOUNTER, DWORD, LPDWORD, PPDH_FMT_COUNTERVALUE);
typedef PDH_STATUS (WINAPI *PFN_PdhGetFormattedCounterArrayW)(PDH_HCOUNTER, DWORD, LPDWORD, LPDWORD, PPDH_FMT_COUNTERVALUE_ITEM_W);

struct SysProcPerfInfo {
    LARGE_INTEGER IdleTime;
    LARGE_INTEGER KernelTime;
    LARGE_INTEGER UserTime;
    LARGE_INTEGER DpcTime;
    LARGE_INTEGER InterruptTime;
    ULONG InterruptCount;
    ULONG Reserved;
};

struct Config {
    std::string host = "0.0.0.0";
    int port = 8138;
    std::string web_dir = "src/ui/desktop";
    std::string log_path = "F:\\shale-data\\logs\\phase_c_train.log";
    std::string models_dir = "F:\\shale-data\\models";
    std::string data_dir = "F:\\shale-data";
    std::string shale_exe = "";
    std::string moe_json_path = "";
    uint64_t tok_per_step = 32768;
};

static Config g_cfg;
static std::string g_lan_ip = "127.0.0.1";
static std::atomic<bool> g_stop{false};
static CRITICAL_SECTION g_json_cs;
static CRITICAL_SECTION g_chat_cs;
static std::string g_json_snapshot = "{}";
static ULONGLONG g_start_tick = 0;

static std::string utf16_to_utf8(const std::wstring& ws) {
    if (ws.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), (int)ws.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), (int)ws.size(), &out[0], n, nullptr, nullptr);
    return out;
}

static std::wstring utf8_to_utf16(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), &out[0], n);
    return out;
}

static std::string json_esc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 32 && c < 127) out.push_back((char)c);
        else if (c >= 128) out.push_back((char)c);
    }
    return out;
}

static std::string detect_lan_ip() {
    SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s == INVALID_SOCKET) return "127.0.0.1";
    sockaddr_in dst = {};
    dst.sin_family = AF_INET;
    dst.sin_port = htons(80);
    inet_pton(AF_INET, "192.0.2.1", &dst.sin_addr);
    char buf[64] = "127.0.0.1";
    if (connect(s, (sockaddr*)&dst, sizeof(dst)) == 0) {
        sockaddr_in name = {};
        int nl = sizeof(name);
        if (getsockname(s, (sockaddr*)&name, &nl) == 0) {
            inet_ntop(AF_INET, &name.sin_addr, buf, sizeof(buf));
        }
    }
    closesocket(s);
    return buf;
}

static std::string read_cpu_brand() {
    unsigned int regs[4] = {};
    char brand[64] = {};
    __cpuid(0x80000000, regs[0], regs[1], regs[2], regs[3]);
    if (regs[0] >= 0x80000004) {
        for (int i = 0; i < 3; i++) {
            __cpuid(0x80000002 + i, regs[0], regs[1], regs[2], regs[3]);
            memcpy(brand + i * 16, regs, 16);
        }
    }
    std::string s = brand;
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    while (!s.empty() && s.back() == ' ') s.pop_back();
    return s.empty() ? "x86-64 CPU" : s;
}

static void detect_pe_cores(std::vector<uint8_t>& is_p_core, int& p_cores, int& e_cores, int& n_threads) {
    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    n_threads = (int)si.dwNumberOfProcessors;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 256) n_threads = 256;
    is_p_core.assign((size_t)n_threads, 1);
    p_cores = 0;
    e_cores = 0;

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) { p_cores = n_threads; return; }
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
        p_cores = n_threads;
        return;
    }

    uint8_t max_eff = 0, min_eff = 255;
    size_t off = 0;
    while (off < len) {
        auto* info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (info->Relationship == RelationProcessorCore) {
            uint8_t ec = info->Processor.EfficiencyClass;
            if (ec > max_eff) max_eff = ec;
            if (ec < min_eff) min_eff = ec;
        }
        off += info->Size;
    }
    bool hetero = (max_eff > min_eff);
    off = 0;
    while (off < len) {
        auto* info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (info->Relationship == RelationProcessorCore) {
            bool isp = !hetero || (info->Processor.EfficiencyClass == max_eff);
            if (isp) p_cores++; else e_cores++;
            for (WORD g = 0; g < info->Processor.GroupCount; g++) {
                KAFFINITY mask = info->Processor.GroupMask[g].Mask;
                int base = g * 64;
                for (int b = 0; b < 64; b++) {
                    if ((mask & (KAFFINITY(1) << b)) && (base + b) < n_threads) {
                        is_p_core[(size_t)(base + b)] = isp ? 1 : 0;
                    }
                }
            }
        }
        off += info->Size;
    }
}

struct GpuTelemetry {
    std::string name;
    uint32_t vendor_id = 0;
    uint64_t luid_high = 0;
    uint64_t luid_low = 0;
    bool is_amd = false;
    double vram_total_mb = 0.0;
    double vram_used_mb = 0.0;
    double vram_budget_mb = 0.0;
    double shared_total_mb = 0.0;
    double shared_used_mb = 0.0;
    double util_gfx = 0.0;
    double util_3d = 0.0;
    double util_compute = 0.0;
    double util_copy = 0.0;
    double util_mem = 0.0;
    double clk_gfx_mhz = 0.0;
    double clk_mem_mhz = 0.0;
    double temp_edge_c = 0.0;
    double temp_hotspot_c = 0.0;
    double temp_mem_c = 0.0;
    double power_w = 0.0;
    double voltage_mv = 0.0;
    double fan_rpm = 0.0;
    double fan_pct = 0.0;
    bool has_adl = false;
};

struct DiskTelemetry {
    std::string label;
    double total_gb = 0.0;
    double used_gb = 0.0;
    double free_gb = 0.0;
    double read_mbs = 0.0;
    double write_mbs = 0.0;
};

struct LossPt {
    int step = 0;
    double loss = 0.0;
    double lr = 0.0;
    double tps = 0.0;
    double qat_a = 0.0;
    double mtp_loss = 0.0;
};

struct EvalPt {
    int step = 0;
    double val_loss = 0.0;
    double val_ppl = 0.0;
    int batches = 0;
};

struct ModelFile {
    std::string name;
    double size_mb = 0.0;
    std::string modified;
    uint64_t mtime_unix = 0;
};

struct TrainerState {
    bool log_exists = false;
    bool running = false;
    bool finished = false;
    uint32_t pid = 0;
    double proc_ram_mb = 0.0;
    double proc_cpu_pct = 0.0;
    std::string run_name;
    std::string banner;
    std::string opt_name = "unknown";
    std::string arch_flags;
    std::string moe_info;
    std::string moe_load;
    std::string data_info;
    std::string eval_info;
    std::string last_ckpt;
    std::string last_export;
    int step = 0;
    int total_steps = 0;
    double train_loss = 0.0;
    double best_train_loss = 0.0;
    double mtp_loss = 0.0;
    double val_loss = 0.0;
    double best_val_loss = 0.0;
    double val_ppl = 0.0;
    double lr = 0.0;
    double tok_s = 0.0;
    double qat_a = 0.0;
    double eta_sec = -1.0;
    double elapsed_sec = 0.0;
    uint64_t cached_tokens = 0;
    std::vector<LossPt> loss_hist;
    std::vector<EvalPt> eval_hist;
    std::vector<std::string> log_tail;
};

static std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t nl = text.find('\n', start);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(start, nl - start);
        while (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) lines.push_back(std::move(line));
        start = nl + 1;
    }
    return lines;
}

static std::string read_text_shared(const std::string& path) {
    std::wstring wp = utf8_to_utf16(path);
    HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    LARGE_INTEGER li = {};
    if (!GetFileSizeEx(h, &li) || li.QuadPart <= 0) { CloseHandle(h); return {}; }
    const uint64_t max_read = 8ULL * 1024ULL * 1024ULL;
    uint64_t fsz = (uint64_t)li.QuadPart;
    uint64_t offset = 0;
    if (fsz > max_read) {
        offset = (fsz - max_read) & ~1ULL;
        LARGE_INTEGER so = {}; so.QuadPart = (LONGLONG)offset;
        SetFilePointerEx(h, so, nullptr, FILE_BEGIN);
    }
    size_t to_read = (size_t)(fsz - offset);
    std::vector<uint8_t> raw(to_read);
    DWORD nr = 0;
    if (!ReadFile(h, raw.data(), (DWORD)to_read, &nr, nullptr) || nr == 0) {
        CloseHandle(h);
        return {};
    }
    CloseHandle(h);
    raw.resize(nr);

    /* Transparently handle UTF-16 LE written by Windows PowerShell 5.1 Tee-Object */
    bool is_utf16le = false;
    size_t start_off = 0;
    if (raw.size() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE) {
        is_utf16le = true;
        start_off = 2;
    } else if (raw.size() >= 8) {
        size_t nul_odd = 0;
        size_t check = std::min<size_t>(raw.size(), 128);
        for (size_t i = 1; i < check; i += 2) {
            if (raw[i] == 0) nul_odd++;
        }
        if (nul_odd > check / 4) is_utf16le = true;
    }
    if (is_utf16le) {
        size_t nchars = (raw.size() - start_off) / 2;
        std::wstring ws(nchars, L'\0');
        memcpy(&ws[0], raw.data() + start_off, nchars * 2);
        return utf16_to_utf8(ws);
    }
    return std::string((const char*)raw.data(), raw.size());
}

static TrainerState parse_training_log(const std::string& path) {
    TrainerState st;
    {
        size_t sl = path.find_last_of("\\/");
        std::string base = (sl == std::string::npos) ? path : path.substr(sl + 1);
        size_t dot = base.rfind(".log");
        if (dot != std::string::npos && dot + 4 == base.size()) base.resize(dot);
        st.run_name = base;
    }
    std::string text = read_text_shared(path);
    if (text.empty()) return st;
    st.log_exists = true;

    auto lines = split_lines(text);
    const size_t max_tail = 160;
    if (lines.size() > max_tail) {
        st.log_tail.assign(lines.end() - (ptrdiff_t)max_tail, lines.end());
    } else {
        st.log_tail = lines;
    }

    std::vector<LossPt> all_pts;
    for (const auto& ln : lines) {
        if (ln.find("[VK-TRAIN] ") != std::string::npos && ln.find("opt=") != std::string::npos) {
            st.banner = ln;
            size_t op = ln.find("opt=");
            if (op != std::string::npos) {
                size_t end = ln.find(" |", op);
                st.opt_name = ln.substr(op + 4, (end == std::string::npos) ? std::string::npos : (end - op - 4));
            }
            size_t fp = ln.find("flags=");
            if (fp != std::string::npos) st.arch_flags = ln.substr(fp + 6);
            all_pts.clear();
            st.eval_hist.clear();
            st.finished = false;
            st.best_train_loss = 0.0;
            st.best_val_loss = 0.0;
            st.val_loss = 0.0;
            st.val_ppl = 0.0;
            st.mtp_loss = 0.0;
            st.moe_info.clear();
            st.moe_load.clear();
            continue;
        }
        if (ln.find("[VK-TRAIN] MoE:") != std::string::npos) {
            st.moe_info = ln.substr(ln.find("[VK-TRAIN] ") + 11);
            continue;
        }
        if (ln.find("[DATA] Loaded ") != std::string::npos || ln.find("[DATA] Mapped ") != std::string::npos) {
            st.data_info = ln;
            unsigned long long ntok = 0;
            size_t lp = ln.find("[DATA] Loaded ");
            if (lp != std::string::npos && sscanf(ln.c_str() + lp, "[DATA] Loaded %llu", &ntok) == 1) {
                st.cached_tokens = ntok;
            } else {
                size_t mp = ln.find("[DATA] Mapped ");
                if (mp != std::string::npos && sscanf(ln.c_str() + mp, "[DATA] Mapped %llu", &ntok) == 1) {
                    st.cached_tokens = ntok;
                }
            }
            continue;
        }
        if (ln.find("[EVAL] Loaded ") != std::string::npos) {
            st.eval_info = ln;
            continue;
        }
        size_t pos = ln.find("[VK-TRAIN] step");
        if (pos != std::string::npos) {
            auto trim_seg = [](std::string s) {
                size_t a = s.find_first_not_of(" \t");
                if (a == std::string::npos) return std::string();
                size_t b = s.find_last_not_of(" \t");
                return s.substr(a, b - a + 1);
            };
            std::string body = ln.substr(pos);
            int s = 0, tot = 0;
            double loss = 0.0, mtp = 0.0, lr = 0.0, tps = 0.0, qa = 0.0;
            std::string mload;
            bool got_loss = false, got_tps = false, got_lr = false, got_qa = false, got_mtp = false;

            size_t seg_start = 0;
            size_t seg_idx = 0;
            while (seg_start <= body.size()) {
                size_t bar = body.find('|', seg_start);
                std::string seg = trim_seg(body.substr(seg_start, (bar == std::string::npos) ? std::string::npos : (bar - seg_start)));
                if (seg_idx == 0) {
                    sscanf(seg.c_str(), "[VK-TRAIN] step %d/%d", &s, &tot);
                } else if (seg.compare(0, 5, "loss=") == 0) {
                    if (sscanf(seg.c_str() + 5, "%lf", &loss) == 1) got_loss = true;
                } else if (seg.compare(0, 4, "mtp=") == 0) {
                    if (sscanf(seg.c_str() + 4, "%lf", &mtp) == 1) got_mtp = true;
                } else if (seg.compare(0, 9, "moe_load=") == 0) {
                    mload = seg.substr(9);
                } else if (seg.compare(0, 3, "lr=") == 0) {
                    if (sscanf(seg.c_str() + 3, "%lf", &lr) == 1) got_lr = true;
                } else if (seg.find("tok/s") != std::string::npos) {
                    if (sscanf(seg.c_str(), "%lf tok/s", &tps) == 1) got_tps = true;
                } else if (seg.compare(0, 6, "qat_a=") == 0) {
                    if (sscanf(seg.c_str() + 6, "%lf", &qa) == 1) got_qa = true;
                }
                if (bar == std::string::npos) break;
                seg_start = bar + 1;
                seg_idx++;
            }
            if (s > 0 && tot > 0 && got_loss && got_tps) {
                st.step = s;
                st.total_steps = tot;
                st.train_loss = loss;
                if (st.best_train_loss == 0.0 || loss < st.best_train_loss) st.best_train_loss = loss;
                if (got_mtp) st.mtp_loss = mtp;
                if (!mload.empty()) st.moe_load = mload;
                if (got_lr) st.lr = lr;
                st.tok_s = tps;
                if (got_qa) st.qat_a = qa;
                all_pts.push_back({ s, loss, st.lr, tps, st.qat_a, got_mtp ? mtp : 0.0 });
            }
            continue;
        }
        pos = ln.find("[EVAL]");
        if (pos != std::string::npos && ln.find("val_loss=") != std::string::npos) {
            int s = 0, tot = 0, nb = 0;
            double vl = 0.0, vp = 0.0;
            int got = sscanf(ln.c_str() + pos,
                             "[EVAL]     step %d/%d | val_loss=%lf | val_ppl=%lf (%d batches)",
                             &s, &tot, &vl, &vp, &nb);
            if (got >= 4) {
                st.val_loss = vl;
                st.val_ppl = vp;
                if (st.best_val_loss == 0.0 || vl < st.best_val_loss) st.best_val_loss = vl;
                st.eval_hist.push_back({ s, vl, vp, nb });
            }
            continue;
        }
        if (ln.find("[CKPT]") != std::string::npos) {
            st.last_ckpt = ln;
            continue;
        }
        if (ln.find("[EXPORT]") != std::string::npos) {
            st.last_export = ln;
            st.finished = true;
            continue;
        }
    }

    if (all_pts.size() <= 300) {
        st.loss_hist = std::move(all_pts);
    } else {
        size_t n = all_pts.size();
        for (size_t i = 0; i < 299; i++) {
            st.loss_hist.push_back(all_pts[(i * (n - 1)) / 299]);
        }
        st.loss_hist.push_back(all_pts.back());
    }

    if (st.total_steps > 0 && st.tok_s > 1.0 && g_cfg.tok_per_step > 0) {
        double done_toks = (double)st.step * (double)g_cfg.tok_per_step;
        double rem_toks = (double)(st.total_steps > st.step ? (st.total_steps - st.step) : 0) * (double)g_cfg.tok_per_step;
        st.elapsed_sec = done_toks / st.tok_s;
        st.eta_sec = rem_toks / st.tok_s;
    }
    return st;
}

static std::vector<ModelFile> scan_models_dir(const std::string& dir) {
    std::vector<ModelFile> out;
    if (dir.empty()) return out;
    std::wstring pat = utf8_to_utf16(dir);
    if (!pat.empty() && pat.back() != L'\\' && pat.back() != L'/') pat.push_back(L'\\');
    pat += L"*";
    WIN32_FIND_DATAW fd = {};
    HANDLE h = FindFirstFileW(pat.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        std::string name = utf16_to_utf8(fd.cFileName);
        if (name.find(".sil") == std::string::npos) continue;
        ULARGE_INTEGER sz;
        sz.HighPart = fd.nFileSizeHigh;
        sz.LowPart = fd.nFileSizeLow;
        ULARGE_INTEGER ft;
        ft.LowPart = fd.ftLastWriteTime.dwLowDateTime;
        ft.HighPart = fd.ftLastWriteTime.dwHighDateTime;
        uint64_t mtime_unix = (ft.QuadPart > 116444736000000000ULL)
            ? ((ft.QuadPart - 116444736000000000ULL) / 10000000ULL)
            : 0ULL;
        SYSTEMTIME st = {}, lt = {};
        FileTimeToSystemTime(&fd.ftLastWriteTime, &st);
        SystemTimeToTzSpecificLocalTime(nullptr, &st, &lt);
        char tbuf[32];
        snprintf(tbuf, sizeof(tbuf), "%04d-%02d-%02d %02d:%02d",
                 lt.wYear, lt.wMonth, lt.wDay, lt.wHour, lt.wMinute);
        out.push_back({ name, (double)sz.QuadPart / (1024.0 * 1024.0), tbuf, mtime_unix });
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    std::sort(out.begin(), out.end(), [](const ModelFile& a, const ModelFile& b) {
        if (a.mtime_unix != b.mtime_unix) return a.mtime_unix > b.mtime_unix;
        return a.name < b.name;
    });
    return out;
}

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
        std::string j;
        j.reserve(32768);
        char b[4096];
        double up_sec = (double)(GetTickCount64() - g_start_tick) / 1000.0;
        snprintf(b, sizeof(b),
                 "{\"ts\":%.0f,\"uptime_s\":%.0f,\"lan_url\":\"http://%s:%d\",",
                 (double)GetTickCount64(), up_sec, g_lan_ip.c_str(), g_cfg.port);
        j += b;

        snprintf(b, sizeof(b),
                 "\"cpu\":{\"brand\":\"%s\",\"p_cores\":%d,\"e_cores\":%d,\"threads\":%d,"
                 "\"total\":%.2f,\"kernel\":%.2f,\"p_avg\":%.2f,\"e_avg\":%.2f,\"per_thread\":[",
                 json_esc(cpu_brand).c_str(), p_cores, e_cores, n_threads,
                 cpu_total, cpu_kern, p_avg, e_avg);
        j += b;
        for (int i = 0; i < n_threads; i++) {
            snprintf(b, sizeof(b), "%s%.1f", i ? "," : "", thr_pct[(size_t)i]);
            j += b;
        }
        j += "],\"is_p\":[";
        for (int i = 0; i < n_threads; i++) {
            snprintf(b, sizeof(b), "%s%d", i ? "," : "", (int)is_p_core[(size_t)i]);
            j += b;
        }
        j += "]},";

        snprintf(b, sizeof(b),
                 "\"ram\":{\"total_gb\":%.2f,\"used_gb\":%.2f,\"avail_gb\":%.2f,\"pct\":%.1f},",
                 ram_total_gb, ram_used_gb, ram_avail_gb,
                 ram_total_gb > 0.0 ? (100.0 * ram_used_gb / ram_total_gb) : 0.0);
        j += b;

        j += "\"gpus\":[";
        for (size_t i = 0; i < gpus.size(); i++) {
            const auto& g = gpus[i];
            snprintf(b, sizeof(b),
                     "%s{\"name\":\"%s\",\"vendor_id\":%u,\"is_amd\":%s,\"has_adl\":%s,"
                     "\"vram_total_mb\":%.1f,\"vram_used_mb\":%.1f,\"vram_budget_mb\":%.1f,"
                     "\"shared_total_mb\":%.1f,\"shared_used_mb\":%.1f,"
                     "\"util_gfx\":%.1f,\"util_compute\":%.1f,\"util_3d\":%.1f,\"util_copy\":%.1f,\"util_mem\":%.1f,"
                     "\"clk_gfx_mhz\":%.0f,\"clk_mem_mhz\":%.0f,"
                     "\"temp_edge_c\":%.0f,\"temp_hotspot_c\":%.0f,\"temp_mem_c\":%.0f,"
                     "\"power_w\":%.0f,\"voltage_mv\":%.0f,\"fan_rpm\":%.0f,\"fan_pct\":%.0f}",
                     i ? "," : "", json_esc(g.name).c_str(), g.vendor_id,
                     g.is_amd ? "true" : "false", g.has_adl ? "true" : "false",
                     g.vram_total_mb, g.vram_used_mb, g.vram_budget_mb,
                     g.shared_total_mb, g.shared_used_mb,
                     g.util_gfx, g.util_compute, g.util_3d, g.util_copy, g.util_mem,
                     g.clk_gfx_mhz, g.clk_mem_mhz,
                     g.temp_edge_c, g.temp_hotspot_c, g.temp_mem_c,
                     g.power_w, g.voltage_mv, g.fan_rpm, g.fan_pct);
            j += b;
        }
        j += "],";

        j += "\"disks\":[";
        for (int i = 0; i < 2; i++) {
            const auto& d = disks[i];
            snprintf(b, sizeof(b),
                     "%s{\"label\":\"%s\",\"total_gb\":%.1f,\"used_gb\":%.1f,\"free_gb\":%.1f,"
                     "\"read_mbs\":%.2f,\"write_mbs\":%.2f}",
                     i ? "," : "", d.label.c_str(), d.total_gb, d.used_gb, d.free_gb,
                     d.read_mbs, d.write_mbs);
            j += b;
        }
        j += "],";

        snprintf(b, sizeof(b),
                 "\"trainer\":{\"log_exists\":%s,\"running\":%s,\"finished\":%s,\"pid\":%u,"
                 "\"proc_ram_mb\":%.1f,\"proc_cpu_pct\":%.1f,"
                 "\"run_name\":\"%s\",\"banner\":\"%s\",\"opt\":\"%s\",\"flags\":\"%s\","
                 "\"moe_info\":\"%s\",\"moe_load\":\"%s\","
                 "\"data_info\":\"%s\",\"eval_info\":\"%s\",\"last_ckpt\":\"%s\",\"last_export\":\"%s\","
                 "\"step\":%d,\"total_steps\":%d,\"train_loss\":%.4f,\"best_train_loss\":%.4f,\"mtp_loss\":%.4f,"
                 "\"val_loss\":%.4f,\"best_val_loss\":%.4f,\"val_ppl\":%.2f,"
                 "\"lr\":%.6f,\"tok_s\":%.1f,\"qat_a\":%.3f,"
                 "\"elapsed_s\":%.0f,\"eta_s\":%.0f,\"cached_tokens\":%llu,\"tok_per_step\":%llu,",
                 cached_tr.log_exists ? "true" : "false",
                 cached_tr.running ? "true" : "false",
                 cached_tr.finished ? "true" : "false",
                 cached_tr.pid,
                 cached_tr.proc_ram_mb, cached_tr.proc_cpu_pct,
                 json_esc(cached_tr.run_name).c_str(),
                 json_esc(cached_tr.banner).c_str(),
                 json_esc(cached_tr.opt_name).c_str(),
                 json_esc(cached_tr.arch_flags).c_str(),
                 json_esc(cached_tr.moe_info).c_str(),
                 json_esc(cached_tr.moe_load).c_str(),
                 json_esc(cached_tr.data_info).c_str(),
                 json_esc(cached_tr.eval_info).c_str(),
                 json_esc(cached_tr.last_ckpt).c_str(),
                 json_esc(cached_tr.last_export).c_str(),
                 cached_tr.step, cached_tr.total_steps,
                 cached_tr.train_loss, cached_tr.best_train_loss, cached_tr.mtp_loss,
                 cached_tr.val_loss, cached_tr.best_val_loss, cached_tr.val_ppl,
                 cached_tr.lr, cached_tr.tok_s, cached_tr.qat_a,
                 cached_tr.elapsed_sec, cached_tr.eta_sec,
                 (unsigned long long)cached_tr.cached_tokens,
                 (unsigned long long)g_cfg.tok_per_step);
        j += b;

        j += "\"loss_hist\":[";
        for (size_t i = 0; i < cached_tr.loss_hist.size(); i++) {
            const auto& pt = cached_tr.loss_hist[i];
            snprintf(b, sizeof(b), "%s[%d,%.4f,%.6f,%.1f,%.2f,%.4f]",
                     i ? "," : "", pt.step, pt.loss, pt.lr, pt.tps, pt.qat_a, pt.mtp_loss);
            j += b;
        }
        j += "],\"eval_hist\":[";
        for (size_t i = 0; i < cached_tr.eval_hist.size(); i++) {
            const auto& pt = cached_tr.eval_hist[i];
            snprintf(b, sizeof(b), "%s[%d,%.4f,%.2f]", i ? "," : "", pt.step, pt.val_loss, pt.val_ppl);
            j += b;
        }
        j += "],\"log_tail\":[";
        for (size_t i = 0; i < cached_tr.log_tail.size(); i++) {
            if (i) j += ",";
            j += "\"";
            j += json_esc(cached_tr.log_tail[i]);
            j += "\"";
        }
        j += "]},\"models\":[";
        for (size_t i = 0; i < cached_models.size(); i++) {
            const auto& m = cached_models[i];
            snprintf(b, sizeof(b), "%s{\"name\":\"%s\",\"size_mb\":%.2f,\"modified\":\"%s\",\"mtime\":%llu}",
                     i ? "," : "", json_esc(m.name).c_str(), m.size_mb, m.modified.c_str(),
                     (unsigned long long)m.mtime_unix);
            j += b;
        }
        j += "],\"bpes\":[";
        for (size_t i = 0; i < cached_bpes.size(); i++) {
            snprintf(b, sizeof(b), "%s\"%s\"", i ? "," : "", json_esc(cached_bpes[i]).c_str());
            j += b;
        }
        snprintf(b, sizeof(b), "],\"rag_available\":%s,\"rag_packs\":[", cached_rag_ok ? "true" : "false");
        j += b;
        for (size_t i = 0; i < cached_rag_packs.size(); i++) {
            snprintf(b, sizeof(b), "%s\"%s\"", i ? "," : "", json_esc(cached_rag_packs[i]).c_str());
            j += b;
        }
        j += "]}";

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

static bool is_safe_filename(const std::string& s, const char* suffix) {
    size_t slen = strlen(suffix);
    if (s.size() <= slen || s.size() > 160) return false;
    if (s.compare(s.size() - slen, slen, suffix) != 0) return false;
    if (s.find("..") != std::string::npos) return false;
    for (unsigned char c : s) {
        if (!(isalnum(c) || c == '.' || c == '_' || c == '-')) return false;
    }
    return true;
}

static std::string win_quote_arg(const std::string& a) {
    std::string out;
    out.push_back('"');
    for (size_t i = 0; i < a.size(); i++) {
        size_t bs = 0;
        while (i < a.size() && a[i] == '\\') { bs++; i++; }
        if (i == a.size()) {
            out.append(bs * 2, '\\');
            break;
        } else if (a[i] == '"') {
            out.append(bs * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(bs, '\\');
            out.push_back(a[i]);
        }
    }
    out.push_back('"');
    return out;
}

static bool json_get_raw(const std::string& j, const char* key, size_t& out_pos) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = j.find(pat);
    while (p != std::string::npos) {
        size_t c = p + pat.size();
        while (c < j.size() && (j[c] == ' ' || j[c] == '\t' || j[c] == '\r' || j[c] == '\n')) c++;
        if (c < j.size() && j[c] == ':') {
            c++;
            while (c < j.size() && (j[c] == ' ' || j[c] == '\t' || j[c] == '\r' || j[c] == '\n')) c++;
            out_pos = c;
            return true;
        }
        p = j.find(pat, p + 1);
    }
    return false;
}

static std::string json_get_str(const std::string& j, const char* key, const std::string& def = "") {
    size_t p = 0;
    if (!json_get_raw(j, key, p) || p >= j.size() || j[p] != '"') return def;
    p++;
    std::string out;
    while (p < j.size() && j[p] != '"') {
        if (j[p] == '\\' && p + 1 < j.size()) {
            char n = j[++p];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else if (n == '"' || n == '\\' || n == '/') out.push_back(n);
            else if (n == 'u' && p + 4 < j.size()) {
                unsigned cp = 0;
                if (sscanf(j.c_str() + p + 1, "%4x", &cp) == 1 && cp < 128) out.push_back((char)cp);
                p += 4;
            }
        } else {
            out.push_back(j[p]);
        }
        p++;
    }
    return out;
}

static double json_get_num(const std::string& j, const char* key, double def) {
    size_t p = 0;
    if (!json_get_raw(j, key, p) || p >= j.size()) return def;
    char* endp = nullptr;
    double v = strtod(j.c_str() + p, &endp);
    return (endp != j.c_str() + p) ? v : def;
}

static bool json_get_bool(const std::string& j, const char* key, bool def) {
    size_t p = 0;
    if (!json_get_raw(j, key, p) || p >= j.size()) return def;
    if (j.compare(p, 4, "true") == 0) return true;
    if (j.compare(p, 5, "false") == 0) return false;
    return def;
}

static std::string run_chat_generate(const std::string& req_body) {
    std::string model = json_get_str(req_body, "model");
    std::string bpe = json_get_str(req_body, "bpe");
    std::string backend = json_get_str(req_body, "backend", "rdna3");
    std::string kv = json_get_str(req_body, "kv", "fp32");
    std::string prompt = json_get_str(req_body, "prompt");
    int tokens = (int)std::max(8.0, std::min(1024.0, json_get_num(req_body, "tokens", 160.0)));
    double temp = std::max(0.0, std::min(2.0, json_get_num(req_body, "temp", 0.7)));
    double top_p = std::max(0.1, std::min(1.0, json_get_num(req_body, "top_p", 0.9)));
    double min_p = std::max(0.0, std::min(0.5, json_get_num(req_body, "min_p", 0.08)));
    int no_rep = (int)std::max(0.0, std::min(8.0, json_get_num(req_body, "no_repeat_ngram", 4.0)));
    int rag_k = (int)std::max(1.0, std::min(8.0, json_get_num(req_body, "rag_k", 1.0)));
    std::string rag_pack = json_get_str(req_body, "rag_pack", "");
    bool use_rag = json_get_bool(req_body, "use_rag", false);
    bool chat_fmt = json_get_bool(req_body, "chat_fmt", true);

    if (!is_safe_filename(model, ".sil")) return "{\"ok\":false,\"error\":\"Invalid model filename\"}";
    if (!is_safe_filename(bpe, ".silbpe")) return "{\"ok\":false,\"error\":\"Invalid BPE filename\"}";
    if (prompt.empty()) return "{\"ok\":false,\"error\":\"Empty prompt\"}";
    if (prompt.size() > 4096) prompt.resize(4096);

    const char* allowed_be[] = { "rdna3", "rdna3_burst", "avx2_vnni", "avx2", "xe", "cpu" };
    bool be_ok = false;
    for (const char* ab : allowed_be) if (backend == ab) be_ok = true;
    if (!be_ok) backend = "rdna3";
    if (kv != "fp32" && kv != "fp16" && kv != "int8") kv = "fp32";

    std::string exe = g_cfg.shale_exe;
    if (exe.empty()) {
        char self[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, self, MAX_PATH);
        std::string sp = self;
        size_t sl = sp.find_last_of("\\/");
        exe = (sl != std::string::npos ? sp.substr(0, sl + 1) : "") + "shale.exe";
    }
    std::string mpath = g_cfg.models_dir + "\\" + model;
    std::string bpath = g_cfg.data_dir + "\\" + bpe;
    std::string rpath;
    if (rag_pack == "all_v7") {
        std::vector<std::string> packs;
        bool has_w26 = (GetFileAttributesA((g_cfg.data_dir + "\\rag_wiki_2026.txt").c_str()) != INVALID_FILE_ATTRIBUTES);
        FILETIME newest_txt = {0, 0};
        bool have_txt = false;
        WIN32_FIND_DATAA rfd;
        HANDLE rh = FindFirstFileA((g_cfg.data_dir + "\\rag_*.txt").c_str(), &rfd);
        if (rh != INVALID_HANDLE_VALUE) {
            do {
                if (!(rfd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
                    std::string fn = rfd.cFileName;
                    if (has_w26 && fn == "rag_wiki.txt") continue;
                    if (fn == "rag_shale_codebase.txt") continue;
                    if (is_safe_filename(fn, ".txt") && fn.compare(0, 4, "rag_") == 0) {
                        packs.push_back(fn);
                        if (!have_txt || CompareFileTime(&rfd.ftLastWriteTime, &newest_txt) > 0) {
                            newest_txt = rfd.ftLastWriteTime;
                            have_txt = true;
                        }
                    }
                }
            } while (FindNextFileA(rh, &rfd));
            FindClose(rh);
        }
        std::string silrag = g_cfg.data_dir + "\\rag_all_v7.silrag";
        WIN32_FILE_ATTRIBUTE_DATA sfad;
        if (have_txt && GetFileAttributesExA(silrag.c_str(), GetFileExInfoStandard, &sfad) &&
            CompareFileTime(&sfad.ftLastWriteTime, &newest_txt) >= 0) {
            rpath = silrag;
        } else {
            std::sort(packs.begin(), packs.end(), [](const std::string& a, const std::string& b) {
                if (a == "rag_wiki_2026.txt") return true;
                if (b == "rag_wiki_2026.txt") return false;
                return a < b;
            });
            for (const auto& pn : packs) {
                if (!rpath.empty()) rpath += ",";
                rpath += g_cfg.data_dir + "\\" + pn;
            }
            if (rpath.empty()) rpath = g_cfg.data_dir + "\\rag_wiki.txt";
        }
    } else if (!rag_pack.empty() && is_safe_filename(rag_pack, ".txt") && rag_pack.compare(0, 4, "rag_") == 0) {
        rpath = g_cfg.data_dir + "\\" + rag_pack;
    } else {
        std::string w26 = g_cfg.data_dir + "\\rag_wiki_2026.txt";
        rpath = (GetFileAttributesA(w26.c_str()) != INVALID_FILE_ATTRIBUTES) ? w26 : (g_cfg.data_dir + "\\rag_wiki.txt");
    }
    if (GetFileAttributesA(exe.c_str()) == INVALID_FILE_ATTRIBUTES)
        return "{\"ok\":false,\"error\":\"shale.exe not found\"}";

    std::string cmd = win_quote_arg(exe) + " --generate " + win_quote_arg(mpath) + " " + win_quote_arg(bpath) +
                      " --backend " + backend + " --kv " + kv +
                      (chat_fmt ? " --chat-fmt" : " --no-chat-fmt");
    char num[128];
    snprintf(num, sizeof(num), " --tokens %d --temp %.3f --top-p %.3f --min-p %.3f --no-repeat-ngram %d",
             tokens, temp, top_p, min_p, no_rep);
    cmd += num;
    bool rag_ok = !rpath.empty() && (rpath.find(',') != std::string::npos || GetFileAttributesA(rpath.c_str()) != INVALID_FILE_ATTRIBUTES);
    if (use_rag && rag_ok) {
        snprintf(num, sizeof(num), " --rag-k %d", rag_k);
        cmd += " --rag " + win_quote_arg(rpath) + num;
    }
    cmd += " --prompt " + win_quote_arg(prompt);

    /* Ensure Working Directory is repo root so kernels/ dxil path resolves cleanly */
    std::string cwd;
    {
        size_t sl = exe.find_last_of("\\/");
        if (sl != std::string::npos) {
            std::string bin_dir = exe.substr(0, sl);
            size_t s2 = bin_dir.find_last_of("\\/");
            if (s2 != std::string::npos) {
                std::string build_dir = bin_dir.substr(0, s2);
                size_t s3 = build_dir.find_last_of("\\/");
                if (s3 != std::string::npos) cwd = build_dir.substr(0, s3);
            }
        }
    }

    EnterCriticalSection(&g_chat_cs);
    ULONGLONG t0 = GetTickCount64();

    SECURITY_ATTRIBUTES sa = {};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_rd = nullptr, h_wr = nullptr;
    if (!CreatePipe(&h_rd, &h_wr, &sa, 0)) {
        LeaveCriticalSection(&g_chat_cs);
        return "{\"ok\":false,\"error\":\"CreatePipe failed\"}";
    }
    SetHandleInformation(h_rd, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdOutput = h_wr;
    si.hStdError = h_wr;
    si.hStdInput = nullptr;
    PROCESS_INFORMATION pi = {};
    std::vector<char> cmd_mut(cmd.begin(), cmd.end());
    cmd_mut.push_back('\0');
    BOOL ok = CreateProcessA(nullptr, cmd_mut.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                             nullptr, cwd.empty() ? nullptr : cwd.c_str(), &si, &pi);
    CloseHandle(h_wr);
    if (!ok) {
        CloseHandle(h_rd);
        LeaveCriticalSection(&g_chat_cs);
        return "{\"ok\":false,\"error\":\"CreateProcess failed\"}";
    }

    std::string raw;
    char buf[4096];
    DWORD nr = 0;
    while (ReadFile(h_rd, buf, sizeof(buf), &nr, nullptr) && nr > 0) {
        if (raw.size() < 262144) {
            size_t avail = 262144 - raw.size();
            raw.append(buf, std::min<size_t>(nr, avail));
        }
    }
    WaitForSingleObject(pi.hProcess, 30000);
    CloseHandle(h_rd);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    ULONGLONG elapsed_ms = GetTickCount64() - t0;
    LeaveCriticalSection(&g_chat_cs);

    std::string stats;
    size_t st_pos = raw.rfind("[STATS]");
    if (st_pos != std::string::npos) {
        size_t st_end = raw.find('\n', st_pos);
        stats = raw.substr(st_pos, st_end == std::string::npos ? std::string::npos : (st_end - st_pos));
        while (!stats.empty() && (stats.back() == '\r' || stats.back() == '\n' || stats.back() == ' ')) stats.pop_back();
    }
    std::string reply;
    size_t end_r = (st_pos != std::string::npos) ? st_pos : raw.size();
    size_t as_pos = raw.find("\nAssistant:");
    if (as_pos != std::string::npos && as_pos < end_r) {
        as_pos += 1;
    } else {
        as_pos = raw.find("Assistant:");
        if (as_pos >= end_r) as_pos = std::string::npos;
    }
    if (as_pos != std::string::npos) {
        size_t s0 = as_pos + 10;
        if (s0 < end_r && raw[s0] == ' ') s0++;
        reply = raw.substr(s0, end_r - s0);
    } else {
        reply = raw.substr(0, end_r);
    }
    while (!reply.empty() && (reply.back() == '\r' || reply.back() == '\n' || reply.back() == ' ')) reply.pop_back();
    while (!reply.empty() && (reply.front() == '\r' || reply.front() == '\n')) reply.erase(reply.begin());

    char hdr[128];
    snprintf(hdr, sizeof(hdr), "{\"ok\":true,\"elapsed_ms\":%llu,\"reply\":\"", (unsigned long long)elapsed_ms);
    std::string out = hdr;
    out += json_esc(reply);
    out += "\",\"stats\":\"";
    out += json_esc(stats);
    out += "\"}";
    return out;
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
    if (ht) { WaitForSingleObject(ht, 3000); CloseHandle(ht); }
    DeleteCriticalSection(&g_chat_cs);
    DeleteCriticalSection(&g_json_cs);
    WSACleanup();
    return 0;
}
