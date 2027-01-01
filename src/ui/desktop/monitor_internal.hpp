#ifndef SHALE_MONITOR_INTERNAL_HPP
#define SHALE_MONITOR_INTERNAL_HPP

#ifndef _WIN32
#error "desktop_monitor is Windows-only"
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

/* Global monitor state (defined in desktop_monitor.cpp) */
extern Config g_cfg;
extern std::string g_lan_ip;
extern std::atomic<bool> g_stop;
extern CRITICAL_SECTION g_json_cs;
extern CRITICAL_SECTION g_chat_cs;
extern std::string g_json_snapshot;
extern ULONGLONG g_start_tick;

/* monitor_telemetry.cpp */
DWORD WINAPI telemetry_thread(LPVOID);

/* monitor_log.cpp */
std::string utf16_to_utf8(const std::wstring& ws);
std::wstring utf8_to_utf16(const std::string& s);
std::string json_esc(const std::string& s);
std::vector<std::string> split_lines(const std::string& text);
std::string read_text_shared(const std::string& path);
TrainerState parse_training_log(const std::string& path);

/* monitor_models.cpp */
std::string detect_lan_ip();
std::string read_cpu_brand();
void detect_pe_cores(std::vector<uint8_t>& is_p_core, int& p_cores, int& e_cores, int& n_threads);
std::vector<ModelFile> scan_models_dir(const std::string& dir);
std::string build_telemetry_json(
    const std::string& cpu_brand, int p_cores, int e_cores, int n_threads,
    double cpu_total, double cpu_kern, double p_avg, double e_avg,
    const std::vector<double>& thr_pct, const std::vector<uint8_t>& is_p_core,
    double ram_total_gb, double ram_used_gb, double ram_avail_gb,
    const std::vector<GpuTelemetry>& gpus, const DiskTelemetry disks[2],
    const TrainerState& cached_tr, const std::vector<ModelFile>& cached_models,
    const std::vector<std::string>& cached_bpes, bool cached_rag_ok,
    const std::vector<std::string>& cached_rag_packs, uint64_t ts_ms, double uptime_s);

/* monitor_chat.cpp */
bool is_safe_filename(const std::string& s, const char* suffix);
std::string run_chat_generate(const std::string& req_body);

/* monitor_serve_proxy.cpp */
bool try_chat_via_resident_server(
    const std::string& exe, const std::string& cwd,
    const std::string& mpath, const std::string& bpath,
    const std::string& backend, const std::string& kv,
    const std::string& prompt, const std::string& eff_prompt,
    const std::vector<std::pair<std::string, std::string>>& history,
    int tokens, double temp, double top_p, double min_p, int no_rep,
    bool use_rag, const std::string& rpath, int rag_k, bool chat_fmt,
    std::string& out_json, const std::string& epath = "",
    const std::string& sys_prompt = "");
void shutdown_chat_server();

#endif /* SHALE_MONITOR_INTERNAL_HPP */
