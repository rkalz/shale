#include "backends/d3d12/d3d12_internal.hpp"
#if SIL_HAVE_JAGUAR
#include "backends/cpu/cpu_jaguar.h"
#endif
#if defined(SIL_XBOX_UWP)
#include "ui/xbox_uwp/xbox_runner.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char g_d3d12_default_kernel_dir[512] = {0};
static char g_d3d12_override_kernel_dir[512] = {0};

void sil_d3d12_set_default_kernel_dir(const char* dir) {
    if (dir && dir[0]) {
        snprintf(g_d3d12_default_kernel_dir, sizeof(g_d3d12_default_kernel_dir), "%s", dir);
    }
}

void sil_d3d12_set_override_kernel_dir(const char* dir) {
    if (dir && dir[0]) {
        snprintf(g_d3d12_override_kernel_dir, sizeof(g_d3d12_override_kernel_dir), "%s", dir);
    }
}

const char* sil_d3d12_resolve_kernel_dir(const char* kernel_dir) {
    if (g_d3d12_default_kernel_dir[0] &&
        (!kernel_dir || !kernel_dir[0] || strcmp(kernel_dir, "kernels") == 0)) {
        return g_d3d12_default_kernel_dir;
    }
    return (kernel_dir && kernel_dir[0]) ? kernel_dir : "kernels";
}

static char* ReadTextFile(const char* path, size_t* out_sz) {
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return nullptr; }
    char* buf = (char*)malloc((size_t)sz + 1u);
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[nr] = '\0';
    if (out_sz) *out_sz = nr;
    return buf;
}

static uint8_t* ReadBinaryFile(const char* path, size_t* out_sz) {
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 32 || sz > 16 * 1024 * 1024) { fclose(f); return nullptr; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(f); return nullptr; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (nr != (size_t)sz || memcmp(buf, "DXBC", 4) != 0) {
        free(buf);
        return nullptr;
    }
    if (out_sz) *out_sz = nr;
    return buf;
}

static void WriteBinaryFile(const char* path, const void* data, size_t sz) {
    if (!path || !data || sz < 32) return;
    FILE* f = fopen(path, "wb");
    if (!f) return;
    fwrite(data, 1, sz, f);
    fclose(f);
}

extern "C" char* sil_d3d12_read_hlsl(const char* kernel_dir, const char* filename, size_t* out_sz) {
    if (!filename || !filename[0]) return nullptr;
    char def_path[560];
    snprintf(def_path, sizeof(def_path), "%s\\%s", sil_d3d12_resolve_kernel_dir(kernel_dir), filename);
    if (g_d3d12_override_kernel_dir[0]) {
        char ovr_path[560];
        snprintf(ovr_path, sizeof(ovr_path), "%s\\%s", g_d3d12_override_kernel_dir, filename);
        WIN32_FILE_ATTRIBUTE_DATA fa_ovr = {}, fa_def = {};
        if (GetFileAttributesExA(ovr_path, GetFileExInfoStandard, &fa_ovr)) {
            if (!GetFileAttributesExA(def_path, GetFileExInfoStandard, &fa_def) ||
                CompareFileTime(&fa_ovr.ftLastWriteTime, &fa_def.ftLastWriteTime) > 0) {
                char* ovr = ReadTextFile(ovr_path, out_sz);
                if (ovr) return ovr;
            }
        }
    }
    return ReadTextFile(def_path, out_sz);
}

static HMODULE LoadSystemOrPackagedDll(const wchar_t* name) {
    HMODULE h = LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) h = LoadLibraryExW(name, nullptr, 0);
    if (!h) h = LoadPackagedLibrary(name, 0);
    if (!h) {
        fprintf(stderr, "[D3D12] LoadLibrary('%ls') failed err=%lu\n", name, (unsigned long)GetLastError());
    }
    return h;
}

extern "C" void* sil_d3d12_get_create_device_fn(void) {
    static HMODULE h = nullptr;
    static PFN_ShaleD3D12CreateDevice fn = nullptr;
    if (!h) h = LoadSystemOrPackagedDll(L"d3d12.dll");
    if (h && !fn) fn = (PFN_ShaleD3D12CreateDevice)GetProcAddress(h, "D3D12CreateDevice");
    return (void*)fn;
}

extern "C" void* sil_d3d12_get_serialize_root_sig_fn(void) {
    static HMODULE h = nullptr;
    static PFN_ShaleD3D12SerializeRootSig fn = nullptr;
    if (!h) h = LoadSystemOrPackagedDll(L"d3d12.dll");
    if (h && !fn) fn = (PFN_ShaleD3D12SerializeRootSig)GetProcAddress(h, "D3D12SerializeRootSignature");
    return (void*)fn;
}

extern "C" void* sil_d3d12_get_compile_fn(void) {
    static HMODULE h = nullptr;
    static PFN_ShaleD3DCompile fn = nullptr;
    if (!h) h = LoadSystemOrPackagedDll(L"d3dcompiler_47.dll");
    if (h && !fn) fn = (PFN_ShaleD3DCompile)GetProcAddress(h, "D3DCompile");
    return (void*)fn;
}

struct CachedDxbcEntry {
    char     key[128];
    uint64_t src_hash;
    uint8_t* data;
    size_t   size;
};
static volatile LONG    g_dxbc_lock = 0;
static CachedDxbcEntry  g_dxbc_cache[96];
static int              g_dxbc_count = 0;

static uint64_t fnv1a_64(const char* p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct BatchCompileTask {
    PFN_ShaleD3DCompile fn_compile;
    const char*         src;
    size_t              src_len;
    const char*         file_tag;
    const char* const*  entries;
    const int*          miss_idx;
    int                 n_miss;
    uint8_t**           miss_data;
    size_t*             miss_size;
    volatile LONG       next_item;
    int                 tid;
};

static void InsertDxbcCacheLocked(const char* key, uint64_t shash, uint8_t* data, size_t size,
                                  const uint8_t** out_ptr, size_t* out_size) {
    int slot = -1;
    for (int c = 0; c < g_dxbc_count; c++) {
        if (strcmp(g_dxbc_cache[c].key, key) == 0) { slot = c; break; }
    }
    if (slot < 0 && g_dxbc_count < 96) slot = g_dxbc_count++;
    if (slot >= 0) {
        free(g_dxbc_cache[slot].data);
        snprintf(g_dxbc_cache[slot].key, sizeof(g_dxbc_cache[slot].key), "%s", key);
        g_dxbc_cache[slot].src_hash = shash;
        g_dxbc_cache[slot].data = data;
        g_dxbc_cache[slot].size = size;
    }
    if (out_ptr) *out_ptr = data;
    if (out_size) *out_size = size;
}

extern "C" int sil_d3d12_compile_batch(const char* src, size_t src_len, const char* file_tag,
                                       const char* const* entries, int n_entries,
                                       const uint8_t** out_ptrs, size_t* out_sizes) {
    if (!src || !entries || n_entries <= 0 || n_entries > 64 || !out_ptrs || !out_sizes) return 0;

    double t_start = sil_now_sec();
    uint64_t shash = fnv1a_64(src, src_len);
    char shash_hex[17];
    snprintf(shash_hex, sizeof(shash_hex), "%016llx", (unsigned long long)shash);

    int ram_miss_idx[64];
    int n_ram_miss = 0;
    int n_ram_hit = 0;

    while (InterlockedCompareExchange(&g_dxbc_lock, 1, 0) != 0) {}
    for (int i = 0; i < n_entries; i++) {
        char k[128];
        snprintf(k, sizeof(k), "%s:%s", file_tag ? file_tag : "hlsl", entries[i]);
        out_ptrs[i] = nullptr;
        out_sizes[i] = 0;
        for (int c = 0; c < g_dxbc_count; c++) {
            if (g_dxbc_cache[c].src_hash == shash && strcmp(g_dxbc_cache[c].key, k) == 0) {
                out_ptrs[i] = g_dxbc_cache[c].data;
                out_sizes[i] = g_dxbc_cache[c].size;
                n_ram_hit++;
                break;
            }
        }
        if (!out_ptrs[i]) ram_miss_idx[n_ram_miss++] = i;
    }
    InterlockedExchange(&g_dxbc_lock, 0);

    if (n_ram_miss == 0) return 1;

    int miss_idx[64];
    int n_miss = 0;
    int n_disk_hit = 0;
    for (int m = 0; m < n_ram_miss; m++) {
        int ei = ram_miss_idx[m];
        uint8_t* disk_data = nullptr;
        size_t disk_sz = 0;
        char cpath[600];
        if (g_d3d12_default_kernel_dir[0]) {
            snprintf(cpath, sizeof(cpath), "%s\\cso\\%s_%s.cso", g_d3d12_default_kernel_dir, entries[ei], shash_hex);
            disk_data = ReadBinaryFile(cpath, &disk_sz);
        }
        if (!disk_data && g_d3d12_override_kernel_dir[0]) {
            snprintf(cpath, sizeof(cpath), "%s\\dxbc_cache\\%s_%s.cso", g_d3d12_override_kernel_dir, entries[ei], shash_hex);
            disk_data = ReadBinaryFile(cpath, &disk_sz);
        }
        if (disk_data) {
            char k[128];
            snprintf(k, sizeof(k), "%s:%s", file_tag ? file_tag : "hlsl", entries[ei]);
            while (InterlockedCompareExchange(&g_dxbc_lock, 1, 0) != 0) {}
            InsertDxbcCacheLocked(k, shash, disk_data, disk_sz, &out_ptrs[ei], &out_sizes[ei]);
            InterlockedExchange(&g_dxbc_lock, 0);
            n_disk_hit++;
        } else {
            miss_idx[n_miss++] = ei;
        }
    }

    if (n_miss == 0) {
        printf("[D3D12] %s shaders: %d ram, %d cso/disk, 0 compiled (%.1f ms)\n",
               file_tag ? file_tag : "hlsl", n_ram_hit, n_disk_hit, (sil_now_sec() - t_start) * 1000.0);
        fflush(stdout);
        return 1;
    }

    auto fn_compile = (PFN_ShaleD3DCompile)sil_d3d12_get_compile_fn();
    if (!fn_compile) {
        printf("[D3D12] sil_d3d12_compile_batch: D3DCompile unavailable (missed %d)\n", n_miss);
        fflush(stdout);
        return 0;
    }

    uint8_t* miss_data[64] = {};
    size_t   miss_size[64] = {};
    BatchCompileTask task = { fn_compile, src, src_len, file_tag ? file_tag : "hlsl",
                              entries, miss_idx, n_miss, miss_data, miss_size, 0, 0 };
    int n_threads = (n_miss < 4) ? n_miss : 4;
    SilThread ths[4];
    struct WorkerWrap { BatchCompileTask* t; int tid; } wraps[4];
    auto worker_fn = [](void* p) -> SilThreadRet {
        WorkerWrap* w = (WorkerWrap*)p;
        BatchCompileTask* bt = w->t;
#if defined(SIL_XBOX_UWP)
        sil_xbox_pin_compute_thread((void*)GetCurrentThread(), w->tid);
#else
        if (w->tid > 0) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_BEGIN();
#endif
        for (;;) {
            LONG idx = InterlockedIncrement(&bt->next_item) - 1;
            if (idx >= bt->n_miss) break;
            int ei = bt->miss_idx[idx];
            ID3DBlob* cs = nullptr;
            ID3DBlob* err = nullptr;
            HRESULT hr = bt->fn_compile(bt->src, bt->src_len, bt->file_tag, nullptr, nullptr,
                                        bt->entries[ei], "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cs, &err);
            if (FAILED(hr) || !cs) {
                if (err) {
                    printf("[D3D12] Shader '%s' compile failed:\n%s\n",
                           bt->entries[ei], (const char*)err->GetBufferPointer());
                    err->Release();
                } else {
                    printf("[D3D12] Shader '%s' compile failed (hr=0x%08X)\n",
                           bt->entries[ei], (unsigned)hr);
                }
                fflush(stdout);
                SafeRel(cs);
            } else {
                if (err) err->Release();
                size_t bsz = cs->GetBufferSize();
                uint8_t* buf = (uint8_t*)malloc(bsz);
                if (buf) {
                    memcpy(buf, cs->GetBufferPointer(), bsz);
                    bt->miss_data[idx] = buf;
                    bt->miss_size[idx] = bsz;
                }
                cs->Release();
            }
        }
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_END(w->tid);
#endif
        return (SilThreadRet)0;
    };
    for (int t = 1; t < n_threads; t++) {
        wraps[t].t = &task;
        wraps[t].tid = t;
        ths[t] = sil_thread_create(+worker_fn, &wraps[t]);
    }
    wraps[0].t = &task;
    wraps[0].tid = 0;
    worker_fn(&wraps[0]);
    for (int t = 1; t < n_threads; t++) sil_thread_join(ths[t]);

    if (g_d3d12_override_kernel_dir[0]) {
        char cdir[560];
        snprintf(cdir, sizeof(cdir), "%s\\dxbc_cache", g_d3d12_override_kernel_dir);
        CreateDirectoryA(cdir, nullptr);
    }

    int all_ok = 1;
    int n_compiled = 0;
    while (InterlockedCompareExchange(&g_dxbc_lock, 1, 0) != 0) {}
    for (int m = 0; m < n_miss; m++) {
        int ei = miss_idx[m];
        if (!miss_data[m] || miss_size[m] == 0) {
            all_ok = 0;
            continue;
        }
        n_compiled++;
        if (g_d3d12_override_kernel_dir[0]) {
            char cpath[600];
            snprintf(cpath, sizeof(cpath), "%s\\dxbc_cache\\%s_%s.cso", g_d3d12_override_kernel_dir, entries[ei], shash_hex);
            WriteBinaryFile(cpath, miss_data[m], miss_size[m]);
        }
        char k[128];
        snprintf(k, sizeof(k), "%s:%s", file_tag ? file_tag : "hlsl", entries[ei]);
        InsertDxbcCacheLocked(k, shash, miss_data[m], miss_size[m], &out_ptrs[ei], &out_sizes[ei]);
    }
    InterlockedExchange(&g_dxbc_lock, 0);
    printf("[D3D12] %s shaders: %d ram, %d cso/disk, %d compiled (%.1f ms)\n",
           file_tag ? file_tag : "hlsl", n_ram_hit, n_disk_hit, n_compiled, (sil_now_sec() - t_start) * 1000.0);
    fflush(stdout);
    return all_ok;
}
