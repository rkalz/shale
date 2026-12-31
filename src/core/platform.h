#ifndef SIL_PLATFORM_H
#define SIL_PLATFORM_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* -------------------------------------------------------------------------
 * Compile-time hardware capability detection (preserving native fast paths
 * while allowing clean portable builds via -DSIL_NO_X86_SIMD -DSIL_NO_OPENCL)
 * Future native ISAs / accelerators follow the exact same SIL_HAVE_<TAG> pattern.
 * ------------------------------------------------------------------------- */
#ifndef SIL_HAVE_X86_AVX1
  #if !defined(SIL_NO_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && defined(__AVX__)
    #define SIL_HAVE_X86_AVX1 1
  #else
    #define SIL_HAVE_X86_AVX1 0
  #endif
#endif

#ifndef SIL_HAVE_X86_AVX2
  #if !defined(SIL_NO_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && defined(__AVX2__)
    #define SIL_HAVE_X86_AVX2 1
  #else
    #define SIL_HAVE_X86_AVX2 0
  #endif
#endif

#ifndef SIL_HAVE_X86_AVXVNNI
  #if SIL_HAVE_X86_AVX2 && defined(__AVXVNNI__)
    #define SIL_HAVE_X86_AVXVNNI 1
  #else
    #define SIL_HAVE_X86_AVXVNNI 0
  #endif
#endif

#ifndef SIL_HAVE_OPENCL
  #if !defined(SIL_NO_OPENCL)
    #define SIL_HAVE_OPENCL 1
  #else
    #define SIL_HAVE_OPENCL 0
  #endif
#endif

#ifndef SIL_HAVE_D3D12
  #define SIL_HAVE_D3D12 0
#endif

#ifndef SIL_HAVE_D3D12_PC
  #define SIL_HAVE_D3D12_PC 0
#endif

#ifndef SIL_HAVE_VULKAN_WMMA
  #define SIL_HAVE_VULKAN_WMMA 0
#endif

#ifndef SIL_HAVE_JAGUAR
  #define SIL_HAVE_JAGUAR 0
#endif

#if SIL_HAVE_JAGUAR && !SIL_HAVE_X86_AVX1
  #error "SIL_HAVE_JAGUAR requires x86-64 AVX1"
#endif

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <malloc.h>
#elif !defined(SIL_SINGLE_THREAD)
  #include <pthread.h>
  #include <dlfcn.h>
  #if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    #include <fcntl.h>
    #include <unistd.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <sched.h>
  #endif
#elif SIL_HAVE_OPENCL
  #include <dlfcn.h>
#endif

/* -------------------------------------------------------------------------
 * Endianness Helpers (PowerPC / Xbox 360 / PS3 / Wii big-endian .sil safety)
 * ------------------------------------------------------------------------- */
static inline int sil_is_big_endian(void) {
    union { uint32_t u; uint8_t b[4]; } e = { 0x01020304u };
    return e.b[0] == 0x01u;
}

static inline uint16_t sil_bswap16(uint16_t x) {
    return (uint16_t)((x >> 8) | (x << 8));
}

static inline uint32_t sil_bswap32(uint32_t x) {
    return ((x >> 24) & 0x000000FFu) |
           ((x >>  8) & 0x0000FF00u) |
           ((x <<  8) & 0x00FF0000u) |
           ((x << 24) & 0xFF000000u);
}

static inline void sil_bswap16_array(uint16_t* p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = sil_bswap16(p[i]);
}

static inline void sil_bswap32_array(uint32_t* p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = sil_bswap32(p[i]);
}

/* -------------------------------------------------------------------------
 * High-Resolution Timer & Seed Entropy
 * ------------------------------------------------------------------------- */
static inline double sil_now_sec(void) {
#if defined(_WIN32)
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#elif defined(CLOCK_MONOTONIC)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static inline uint32_t sil_seed_from_clock(void) {
#if defined(_WIN32)
    return (uint32_t)GetTickCount64() | 1u;
#else
    return ((uint32_t)time(NULL) ^ (uint32_t)clock()) | 1u;
#endif
}

/* -------------------------------------------------------------------------
 * Page-Aligned Memory Allocation, Runtime OOM Guard & Atomic File Replace
 * ------------------------------------------------------------------------- */
#if defined(SIL_XBOX_UWP)
#ifdef __cplusplus
extern "C" {
#endif
int sil_xbox_mem_query(uint64_t* out_used, uint64_t* out_limit);
int sil_xbox_mem_can_alloc(size_t need_bytes, const char* tag);
#ifdef __cplusplus
}
#endif
static inline int sil_os_mem_can_alloc(size_t need_bytes, const char* tag) {
    return sil_xbox_mem_can_alloc(need_bytes, tag);
}
#else
static inline int sil_os_mem_can_alloc(size_t need_bytes, const char* tag) {
    (void)need_bytes;
    (void)tag;
    return 1;
}
#endif

static inline void* sil_os_alloc_aligned(size_t size, size_t align) {
    if (size == 0) size = 64;
    if (align < 64) align = 64;
    size_t sz = (size + 63u) & ~(size_t)63u;
#if defined(SIL_XBOX_UWP)
    if (sz >= (1024u * 1024u) && !sil_xbox_mem_can_alloc(sz, "aligned_alloc")) return NULL;
#endif
#if defined(_WIN32)
    void* p = _aligned_malloc(sz, align);
    if (p) memset(p, 0, sz);
    return p;
#elif defined(_POSIX_VERSION) && (_POSIX_VERSION >= 200112L)
    void* p = NULL;
    if (posix_memalign(&p, align, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
#else
    void* raw = malloc(sz + align + sizeof(void*));
    if (!raw) return NULL;
    uintptr_t addr = ((uintptr_t)raw + sizeof(void*) + (align - 1u)) & ~(uintptr_t)(align - 1u);
    ((void**)addr)[-1] = raw;
    memset((void*)addr, 0, sz);
    return (void*)addr;
#endif
}

static inline void sil_os_free_aligned(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#elif defined(_POSIX_VERSION) && (_POSIX_VERSION >= 200112L)
    free(ptr);
#else
    free(((void**)ptr)[-1]);
#endif
}

static inline int sil_atomic_replace_file(const char* tmp_path, const char* dst_path) {
#if defined(SIL_XBOX_UWP)
    remove(dst_path);
    return rename(tmp_path, dst_path);
#elif defined(_WIN32)
    return MoveFileExA(tmp_path, dst_path, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
#else
    return rename(tmp_path, dst_path);
#endif
}

/* -------------------------------------------------------------------------
 * Dynamic Library Loader (OpenCL / future Vulkan / OpenGL / NPU SDKs)
 * ------------------------------------------------------------------------- */
#if defined(_WIN32)
typedef HMODULE SilDynLib;
#else
typedef void*   SilDynLib;
#endif

static inline SilDynLib sil_dlopen_first(const char* const* names) {
    if (!names) return NULL;
#if defined(SIL_XBOX_UWP)
    (void)names;
    return NULL;
#elif defined(_WIN32)
    for (int i = 0; names[i]; i++) {
        HMODULE m = LoadLibraryA(names[i]);
        if (m) return m;
    }
    return NULL;
#elif !defined(SIL_SINGLE_THREAD) || SIL_HAVE_OPENCL
    for (int i = 0; names[i]; i++) {
        void* m = dlopen(names[i], RTLD_LAZY);
        if (m) return m;
    }
    return NULL;
#else
    (void)names;
    return NULL;
#endif
}

static inline void* sil_dlsym(SilDynLib lib, const char* sym) {
    if (!lib || !sym) return NULL;
#if defined(_WIN32)
    return (void*)GetProcAddress(lib, sym);
#elif !defined(SIL_SINGLE_THREAD) || SIL_HAVE_OPENCL
    return dlsym(lib, sym);
#else
    (void)sym;
    return NULL;
#endif
}

static inline void sil_dlclose(SilDynLib lib) {
    if (!lib) return;
#if defined(_WIN32)
    FreeLibrary(lib);
#elif !defined(SIL_SINGLE_THREAD) || SIL_HAVE_OPENCL
    dlclose(lib);
#endif
}

#include "core/platform_threads.h"

/* -------------------------------------------------------------------------
 * Process CPU-Time & Host Battery/Power Telemetry (Zero External Link Deps)
 * ------------------------------------------------------------------------- */
typedef struct {
    int      ac_online;     /* 1 = AC, 0 = battery, -1 = unknown */
    int      battery_pct;   /* 0..100, or -1 if unavailable */
    int      discharging;   /* 1 if actively discharging on battery */
    uint32_t discharge_mw;  /* live discharge power in mW (0 if AC / unavailable) */
    uint32_t remaining_mwh; /* remaining capacity in mWh (0 if unavailable) */
} SilPowerInfo;

static inline double sil_process_cpu_sec(void) {
#if defined(SIL_XBOX_UWP)
    return sil_now_sec();
#elif defined(_WIN32)
    FILETIME ct, et, kt, ut;
    if (GetProcessTimes(GetCurrentProcess(), &ct, &et, &kt, &ut)) {
        ULARGE_INTEGER k, u;
        k.LowPart = kt.dwLowDateTime; k.HighPart = kt.dwHighDateTime;
        u.LowPart = ut.dwLowDateTime; u.HighPart = ut.dwHighDateTime;
        return (double)(k.QuadPart + u.QuadPart) * 1e-7;
    }
    return 0.0;
#elif defined(CLOCK_PROCESS_CPUTIME_ID)
    struct timespec ts;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) == 0) {
        return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    }
    return (double)clock() / (double)CLOCKS_PER_SEC;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static inline void sil_query_power_info(SilPowerInfo* out) {
    if (!out) return;
    out->ac_online = -1;
    out->battery_pct = -1;
    out->discharging = 0;
    out->discharge_mw = 0;
    out->remaining_mwh = 0;
#if defined(SIL_XBOX_UWP)
    out->ac_online = 1;
    out->battery_pct = -1;
    out->discharging = 0;
#elif defined(_WIN32)
    SYSTEM_POWER_STATUS sps;
    if (GetSystemPowerStatus(&sps)) {
        if (sps.ACLineStatus == 0 || sps.ACLineStatus == 1) out->ac_online = (int)sps.ACLineStatus;
        if (sps.BatteryLifePercent <= 100) out->battery_pct = (int)sps.BatteryLifePercent;
    }
    {
        typedef struct {
            uint8_t  AcOnLine;
            uint8_t  BatteryPresent;
            uint8_t  Charging;
            uint8_t  Discharging;
            uint8_t  Spare1[3];
            uint8_t  Tag;
            uint32_t MaxCapacity;
            uint32_t RemainingCapacity;
            int32_t  Rate;
            uint32_t EstimatedTime;
            uint32_t DefaultAlert1;
            uint32_t DefaultAlert2;
        } SilWinBatteryState;
        typedef int32_t (WINAPI *pfn_CallNtPowerInformation)(int, void*, uint32_t, void*, uint32_t);
        HMODULE pp = LoadLibraryA("powrprof.dll");
        if (pp) {
            pfn_CallNtPowerInformation fn = (pfn_CallNtPowerInformation)(void*)GetProcAddress(pp, "CallNtPowerInformation");
            if (fn) {
                SilWinBatteryState sbs;
                memset(&sbs, 0, sizeof(sbs));
                if (fn(5 /* SystemBatteryState */, NULL, 0, &sbs, (uint32_t)sizeof(sbs)) == 0 && sbs.BatteryPresent) {
                    out->ac_online = sbs.AcOnLine ? 1 : 0;
                    out->discharging = sbs.Discharging ? 1 : 0;
                    out->remaining_mwh = sbs.RemainingCapacity;
                    if (sbs.MaxCapacity > 0 && out->battery_pct < 0) {
                        out->battery_pct = (int)((uint64_t)sbs.RemainingCapacity * 100u / sbs.MaxCapacity);
                    }
                    if (sbs.Discharging && sbs.Rate < 0) {
                        out->discharge_mw = (uint32_t)(-sbs.Rate);
                    }
                }
            }
            FreeLibrary(pp);
        }
    }
#elif defined(__linux__)
    {
        FILE* f = fopen("/sys/class/power_supply/BAT0/status", "r");
        if (f) {
            char buf[32] = {0};
            if (fgets(buf, sizeof(buf), f)) {
                if (strncmp(buf, "Discharging", 11) == 0) { out->ac_online = 0; out->discharging = 1; }
                else if (strncmp(buf, "Charging", 8) == 0 || strncmp(buf, "Full", 4) == 0) { out->ac_online = 1; }
            }
            fclose(f);
        }
        f = fopen("/sys/class/power_supply/BAT0/capacity", "r");
        if (f) { int cap = -1; if (fscanf(f, "%d", &cap) == 1) out->battery_pct = cap; fclose(f); }
        f = fopen("/sys/class/power_supply/BAT0/power_now", "r");
        if (f) { unsigned long uw = 0; if (fscanf(f, "%lu", &uw) == 1) out->discharge_mw = (uint32_t)(uw / 1000ul); fclose(f); }
    }
#endif
}

/* -------------------------------------------------------------------------
 * 64-bit File Seek/Tell & Zero-Copy Read-Only mmap (Wave 11: >2B .siltok)
 * ------------------------------------------------------------------------- */
static inline int sil_fseek64(FILE* f, int64_t off, int origin) {
#if defined(_WIN32)
    return _fseeki64(f, off, origin);
#elif !defined(SIL_SINGLE_THREAD) && (defined(__linux__) || defined(__APPLE__) || defined(__unix__))
    return fseeko(f, (off_t)off, origin);
#else
    return fseek(f, (long)off, origin);
#endif
}

static inline int64_t sil_ftell64(FILE* f) {
#if defined(_WIN32)
    return (int64_t)_ftelli64(f);
#elif !defined(SIL_SINGLE_THREAD) && (defined(__linux__) || defined(__APPLE__) || defined(__unix__))
    return (int64_t)ftello(f);
#else
    return (int64_t)ftell(f);
#endif
}

typedef struct {
    const uint8_t* data;
    uint64_t       size;
#if defined(_WIN32) && !defined(SIL_XBOX_UWP)
    HANDLE         h_file;
    HANDLE         h_map;
#endif
} SilMmapFile;

static inline int sil_mmap_open(const char* path, SilMmapFile* out) {
    if (!path || !out) return -1;
    memset(out, 0, sizeof(*out));
#if defined(_WIN32) && !defined(SIL_XBOX_UWP)
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(hf);
        return -1;
    }
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) {
        CloseHandle(hf);
        return -1;
    }
    void* ptr = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) {
        CloseHandle(hm);
        CloseHandle(hf);
        return -1;
    }
    out->data = (const uint8_t*)ptr;
    out->size = (uint64_t)fsz.QuadPart;
    out->h_file = hf;
    out->h_map = hm;
    return 0;
#elif !defined(SIL_SINGLE_THREAD) && (defined(__linux__) || defined(__APPLE__) || defined(__unix__))
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -1;
    }
    void* ptr = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return -1;
    out->data = (const uint8_t*)ptr;
    out->size = (uint64_t)st.st_size;
    return 0;
#else
    (void)path;
    (void)out;
    return -1;
#endif
}

static inline void sil_mmap_close(SilMmapFile* mf) {
    if (!mf) return;
#if defined(_WIN32) && !defined(SIL_XBOX_UWP)
    if (mf->data) UnmapViewOfFile((LPCVOID)mf->data);
    if (mf->h_map) CloseHandle(mf->h_map);
    if (mf->h_file && mf->h_file != INVALID_HANDLE_VALUE) CloseHandle(mf->h_file);
#elif !defined(SIL_SINGLE_THREAD) && (defined(__linux__) || defined(__APPLE__) || defined(__unix__))
    if (mf->data && mf->size > 0) munmap((void*)mf->data, (size_t)mf->size);
#endif
    memset(mf, 0, sizeof(*mf));
}

#endif
