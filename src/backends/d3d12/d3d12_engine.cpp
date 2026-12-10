#include "backends/d3d12/d3d12_engine.h"
#include "core/platform.h"
#if SIL_HAVE_JAGUAR
#include "backends/cpu/cpu_jaguar.h"
#endif
#if SIL_HAVE_X86_AVX1
#include <immintrin.h>
#endif
#if defined(SIL_XBOX_UWP)
#include "ui/xbox_uwp/xbox_runner.h"
#endif

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static volatile LONG   g_gpu_qpc_lock = 0;
static int64_t         g_d3d12_gpu_qpc = 0;
static int64_t         g_d3d12_inflight_start = 0;
static int64_t         g_d3d12_last_read_total = 0;
static char g_d3d12_default_kernel_dir[512] = {0};
static char g_d3d12_override_kernel_dir[512] = {0};

static inline void gpu_qpc_lock(void) {
    while (InterlockedCompareExchange(&g_gpu_qpc_lock, 1, 0) != 0) {}
}
static inline void gpu_qpc_unlock(void) {
    InterlockedExchange(&g_gpu_qpc_lock, 0);
}

void sil_d3d12_gpu_begin(void) {
    LARGE_INTEGER now = {};
    QueryPerformanceCounter(&now);
    gpu_qpc_lock();
    g_d3d12_inflight_start = (int64_t)now.QuadPart;
    gpu_qpc_unlock();
}

void sil_d3d12_gpu_end(void) {
    LARGE_INTEGER now = {};
    QueryPerformanceCounter(&now);
    gpu_qpc_lock();
    if (g_d3d12_inflight_start > 0 && (int64_t)now.QuadPart > g_d3d12_inflight_start) {
        g_d3d12_gpu_qpc += (int64_t)now.QuadPart - g_d3d12_inflight_start;
    }
    g_d3d12_inflight_start = 0;
    gpu_qpc_unlock();
}

void sil_d3d12_read_gpu_qpc(int64_t* out_qpc, int64_t* out_freq) {
    LARGE_INTEGER freq, now = {};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    if (out_freq) *out_freq = (int64_t)freq.QuadPart;
    gpu_qpc_lock();
    int64_t total = g_d3d12_gpu_qpc;
    if (g_d3d12_inflight_start > 0 && (int64_t)now.QuadPart > g_d3d12_inflight_start) {
        total += (int64_t)now.QuadPart - g_d3d12_inflight_start;
    }
    if (total < g_d3d12_last_read_total) total = g_d3d12_last_read_total;
    g_d3d12_last_read_total = total;
    gpu_qpc_unlock();
    if (out_qpc) *out_qpc = total;
}

void sil_d3d12_record_gpu_qpc(int64_t dt_qpc) {
    if (dt_qpc > 0) {
        gpu_qpc_lock();
        g_d3d12_gpu_qpc += dt_qpc;
        gpu_qpc_unlock();
    }
}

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


template <typename T>
static void SafeRel(T*& p) {
    if (p) { p->Release(); p = nullptr; }
}

struct GpuBuf {
    ID3D12Resource* res = nullptr;
    uint64_t        size = 0;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
};

static bool CreateDefaultBuf(ID3D12Device* dev, uint64_t bytes, D3D12_RESOURCE_FLAGS flags, GpuBuf* out) {
    if (bytes < 64) bytes = 64;
    bytes = (bytes + 255ull) & ~255ull;
    if (bytes >= (1024ull * 1024ull) && !sil_os_mem_can_alloc((size_t)bytes, "d3d12_default_buf")) {
        return false;
    }
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON,
                                            nullptr, __uuidof(ID3D12Resource), (void**)&out->res))) {
        return false;
    }
    out->size = bytes;
    out->va = out->res->GetGPUVirtualAddress();
    return true;
}

static bool CreateUploadBuf(ID3D12Device* dev, uint64_t bytes, ID3D12Resource** out_res, void** out_ptr) {
    if (bytes < 64) bytes = 64;
    bytes = (bytes + 255ull) & ~255ull;
    if (bytes >= (1024ull * 1024ull) && !sil_os_mem_can_alloc((size_t)bytes, "d3d12_upload_buf")) {
        return false;
    }
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                            nullptr, __uuidof(ID3D12Resource), (void**)out_res))) {
        return false;
    }
    if (out_ptr && FAILED((*out_res)->Map(0, nullptr, out_ptr))) {
        (*out_res)->Release();
        *out_res = nullptr;
        return false;
    }
    return true;
}

static bool CreateReadbackBuf(ID3D12Device* dev, uint64_t bytes, ID3D12Resource** out_res) {
    if (bytes < 64) bytes = 64;
    bytes = (bytes + 255ull) & ~255ull;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return SUCCEEDED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                  nullptr, __uuidof(ID3D12Resource), (void**)out_res));
}

struct RootConsts {
    uint32_t p0, p1, p2, p3, p4, p5;
    float    f0, f1;
};

struct GpuMatrix {
    int32_t quant_type = 0;
    int32_t rows = 0;
    int32_t padded_cols = 0;
    GpuBuf  qs;     /* FP32 data, Q4_0 qs, or T158 qs */
    GpuBuf  scales; /* FP16 scales */
};

struct GpuLayer {
    GpuBuf    rms_att;
    GpuBuf    rms_ffn;
    GpuMatrix wq, wk, wv, wqkv, wo, w1, w3, w2;
    int       has_wqkv = 0;
};

struct SilD3d12State {
    const SilModel* m = nullptr;
    SilKvType       kv_type = SIL_KV_FP32;
    uint32_t        kv_i8_scale_off = 0;
    char            dev_name[128] = {0};

    ID3D12Device*              dev = nullptr;
    ID3D12CommandQueue*        queue = nullptr;
    ID3D12CommandAllocator*    alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    ID3D12RootSignature*       rs = nullptr;
    ID3D12Fence*               fence = nullptr;
    UINT64                     fence_val = 0;
    HANDLE                     fence_ev = nullptr;

    ID3D12PipelineState* pso_embed = nullptr;
    ID3D12PipelineState* pso_rmsnorm = nullptr;
    ID3D12PipelineState* pso_gemv_fp32 = nullptr;
    ID3D12PipelineState* pso_gemv_q4 = nullptr;
    ID3D12PipelineState* pso_gemv_q4_w64 = nullptr;
    ID3D12PipelineState* pso_gemv_q4_glu = nullptr;
    ID3D12PipelineState* pso_gemv_q4_glu_w64 = nullptr;
    ID3D12PipelineState* pso_gemv_t158 = nullptr;
    ID3D12PipelineState* pso_gemv_t158_2r = nullptr;
    ID3D12PipelineState* pso_gemv_t158_direct = nullptr;
    ID3D12PipelineState* pso_gemv_t158_glu = nullptr;
    ID3D12PipelineState* pso_gemm_fp32 = nullptr;
    ID3D12PipelineState* pso_gemm_q4 = nullptr;
    ID3D12PipelineState* pso_gemm_q4_glu = nullptr;
    ID3D12PipelineState* pso_gemm_t158 = nullptr;
    ID3D12PipelineState* pso_gemm_t158_glu = nullptr;
    ID3D12PipelineState* pso_rope_kv = nullptr;
    ID3D12PipelineState* pso_rope_kv_i8 = nullptr;
    ID3D12PipelineState* pso_gqa_attn = nullptr;
    ID3D12PipelineState* pso_gqa_splitk = nullptr;
    ID3D12PipelineState* pso_gqa_reduce = nullptr;
    ID3D12PipelineState* pso_ffn_act = nullptr;
    ID3D12PipelineState* pso_softcap = nullptr;
    ID3D12PipelineState* pso_argmax = nullptr;

    GpuBuf     token_emb;
    int        token_emb_fp16 = 0;
    int        token_emb_cpu_fallback = 0;
    ID3D12Resource* emb_row_up = nullptr;
    void*           emb_row_up_ptr = nullptr;
    uint64_t        emb_row_up_cap = 0;
    GpuBuf     rms_final;
    GpuBuf     rope_cos;
    GpuBuf     rope_sin;
    GpuMatrix  lm_head;
    GpuLayer*  layers = nullptr;

    /* Scratch & KV */
    GpuBuf     x, xb, xb2, hb, hb2, q, k, v, qkv, logits, out_tok;
    GpuBuf     px, pxb, pxb2, phb, phb2, pq, pk, pv, pqkv, plogits;
    GpuBuf     splitk_out, splitk_ml;
    int        prefill_inited = 0;
    int        spec_inited = 0;
    int        splitk_inited = 0;
    uint32_t   px_stride = 0, pq_stride = 0, pk_stride = 0, pqkv_stride = 0, phb_stride = 0, plogits_stride = 0;
    GpuBuf*    k_caches = nullptr;
    GpuBuf*    v_caches = nullptr;

    ID3D12Resource* rb_tok = nullptr;
    ID3D12Resource* rb_logits = nullptr;
    ID3D12Resource* rb_burst = nullptr;
    ID3D12Resource* rb_xb = nullptr;
    ID3D12Resource* rb_batch_logits = nullptr;
    ID3D12Resource* up_stage = nullptr;
    uint64_t        up_stage_cap = 0;
    void*           up_stage_ptr = nullptr;
};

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

typedef HRESULT (WINAPI *PFN_ShaleD3D12CreateDevice)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
typedef HRESULT (WINAPI *PFN_ShaleD3D12SerializeRootSig)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
typedef HRESULT (WINAPI *PFN_ShaleD3DCompile)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);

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

static SilThreadRet SIL_THREAD_CALL batch_compile_worker(void* arg) {
    BatchCompileTask* t = (BatchCompileTask*)arg;
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_BEGIN();
#endif
    for (;;) {
        LONG idx = InterlockedIncrement(&t->next_item) - 1;
        if (idx >= t->n_miss) break;
        int ei = t->miss_idx[idx];
        ID3DBlob* cs = nullptr;
        ID3DBlob* err = nullptr;
        HRESULT hr = t->fn_compile(t->src, t->src_len, t->file_tag, nullptr, nullptr,
                                   t->entries[ei], "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cs, &err);
        if (FAILED(hr) || !cs) {
            if (err) {
                fprintf(stderr, "[D3D12] Shader '%s' compile failed:\n%s\n",
                        t->entries[ei], (const char*)err->GetBufferPointer());
                err->Release();
            }
            SafeRel(cs);
        } else {
            if (err) err->Release();
            size_t bsz = cs->GetBufferSize();
            uint8_t* buf = (uint8_t*)malloc(bsz);
            if (buf) {
                memcpy(buf, cs->GetBufferPointer(), bsz);
                t->miss_data[idx] = buf;
                t->miss_size[idx] = bsz;
            }
            cs->Release();
        }
    }
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_END(t->tid);
#endif
    return (SilThreadRet)0;
}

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
    (void)batch_compile_worker;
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

static bool CreatePsoFromBytecode(ID3D12Device* dev, ID3D12RootSignature* rs,
                                  const uint8_t* bc, size_t sz, ID3D12PipelineState** out_pso) {
    if (!bc || sz == 0) return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
    desc.pRootSignature = rs;
    desc.CS.pShaderBytecode = bc;
    desc.CS.BytecodeLength = sz;
    return SUCCEEDED(dev->CreateComputePipelineState(&desc, __uuidof(ID3D12PipelineState), (void**)out_pso));
}

static void FreeUploadStage(SilD3d12State* g) {
    if (g && g->up_stage) {
        if (g->up_stage_ptr) g->up_stage->Unmap(0, nullptr);
        g->up_stage->Release();
        g->up_stage = nullptr;
        g->up_stage_ptr = nullptr;
        g->up_stage_cap = 0;
    }
}

static bool EnsureUploadStage(SilD3d12State* g, uint64_t bytes) {
    const uint64_t max_stage = 32ull * 1024ull * 1024ull;
    if (bytes < 64) bytes = 64;
    if (bytes > max_stage) bytes = max_stage;
    bytes = (bytes + 255ull) & ~255ull;
    if (g->up_stage && g->up_stage_cap >= bytes && g->up_stage_ptr) return true;
    FreeUploadStage(g);
    uint64_t alloc_sz = max_stage;
    if (!CreateUploadBuf(g->dev, alloc_sz, &g->up_stage, &g->up_stage_ptr)) {
        uint64_t fallbacks[3] = { bytes, 4ull * 1024ull * 1024ull, 1024ull * 1024ull };
        for (int i = 0; i < 3; i++) {
            uint64_t fb = (fallbacks[i] + 255ull) & ~255ull;
            if (fb >= 256 && CreateUploadBuf(g->dev, fb, &g->up_stage, &g->up_stage_ptr)) {
                g->up_stage_cap = fb;
                return true;
            }
        }
        return false;
    }
    g->up_stage_cap = alloc_sz;
    return true;
}

static bool UploadToBufRegion(SilD3d12State* g, GpuBuf* dst, uint64_t dst_off, const void* data, size_t bytes) {
    if (!data || bytes == 0) return true;
    if (!EnsureUploadStage(g, (uint64_t)bytes)) return false;

    const uint8_t* src = (const uint8_t*)data;
    size_t off = 0;
    while (off < bytes) {
        size_t chunk = bytes - off;
        if ((uint64_t)chunk > g->up_stage_cap) chunk = (size_t)g->up_stage_cap;
        memcpy(g->up_stage_ptr, src + off, chunk);
        g->alloc->Reset();
        g->list->Reset(g->alloc, nullptr);
        g->list->CopyBufferRegion(dst->res, dst_off + (UINT64)off, g->up_stage, 0, (UINT64)chunk);
        g->list->Close();
        ID3D12CommandList* lists[] = { g->list };
        g->queue->ExecuteCommandLists(1, lists);
        g->fence_val++;
        g->queue->Signal(g->fence, g->fence_val);
        if (g->fence->GetCompletedValue() < g->fence_val) {
            g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
            WaitForSingleObject(g->fence_ev, 5000);
        }
        off += chunk;
    }
    return true;
}

static bool UploadToBuf(SilD3d12State* g, const void* data, size_t bytes, GpuBuf* dst, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE) {
    if (!CreateDefaultBuf(g->dev, (uint64_t)bytes, flags, dst)) return false;
    return UploadToBufRegion(g, dst, 0, data, bytes);
}

static bool UploadToBufFp16(SilD3d12State* g, const float* src, size_t n_elems, GpuBuf* dst) {
    size_t bytes = n_elems * sizeof(uint16_t);
    if (!CreateDefaultBuf(g->dev, (uint64_t)bytes, D3D12_RESOURCE_FLAG_NONE, dst)) return false;
    if (!src || n_elems == 0) return true;
    if (!EnsureUploadStage(g, (uint64_t)bytes)) return false;

    size_t max_elems = (size_t)(g->up_stage_cap / sizeof(uint16_t));
    size_t off = 0;
    while (off < n_elems) {
        size_t chunk_elems = n_elems - off;
        if (chunk_elems > max_elems) chunk_elems = max_elems;
        uint16_t* dst16 = (uint16_t*)g->up_stage_ptr;
        for (size_t i = 0; i < chunk_elems; i++) dst16[i] = sil_fp32_to_fp16(src[off + i]);
        g->alloc->Reset();
        g->list->Reset(g->alloc, nullptr);
        g->list->CopyBufferRegion(dst->res, (UINT64)(off * sizeof(uint16_t)), g->up_stage, 0, (UINT64)(chunk_elems * sizeof(uint16_t)));
        g->list->Close();
        ID3D12CommandList* lists[] = { g->list };
        g->queue->ExecuteCommandLists(1, lists);
        g->fence_val++;
        g->queue->Signal(g->fence, g->fence_val);
        if (g->fence->GetCompletedValue() < g->fence_val) {
            g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
            WaitForSingleObject(g->fence_ev, 5000);
        }
        off += chunk_elems;
    }
    return true;
}

static bool UploadMatrix(SilD3d12State* g, const SilMatrix* wm, GpuMatrix* dst) {
    dst->quant_type = wm->quant_type;
    dst->rows = wm->rows;
    dst->padded_cols = wm->padded_cols;
    if (wm->quant_type == SIL_QUANT_FP32) {
        return UploadToBuf(g, wm->f32, (size_t)wm->rows * (size_t)wm->padded_cols * sizeof(float), &dst->qs);
    } else if (wm->quant_type == SIL_QUANT_Q4_0) {
        size_t qbytes = (size_t)wm->rows * (size_t)(wm->padded_cols / 2);
        size_t sbytes = (size_t)wm->rows * (size_t)(wm->padded_cols / 32) * sizeof(uint16_t);
        return UploadToBuf(g, wm->qs, qbytes, &dst->qs) && UploadToBuf(g, wm->scales, sbytes, &dst->scales);
    } else {
        size_t qbytes = (size_t)wm->rows * (size_t)(wm->padded_cols / 5);
        size_t sbytes = (size_t)wm->rows * sizeof(uint16_t);
        return UploadToBuf(g, wm->qs, qbytes, &dst->qs) && UploadToBuf(g, wm->scales, sbytes, &dst->scales);
    }
}

static bool UploadWqkvMatrix(SilD3d12State* g, const SilMatrix* wq, const SilMatrix* wk, const SilMatrix* wv, GpuMatrix* dst) {
    dst->quant_type = wq->quant_type;
    dst->rows = wq->rows + wk->rows + wv->rows;
    dst->padded_cols = wq->padded_cols;
    if (wq->quant_type == SIL_QUANT_FP32) {
        size_t bq = (size_t)wq->rows * (size_t)wq->padded_cols * sizeof(float);
        size_t bk = (size_t)wk->rows * (size_t)wk->padded_cols * sizeof(float);
        size_t bv = (size_t)wv->rows * (size_t)wv->padded_cols * sizeof(float);
        if (!CreateDefaultBuf(g->dev, (uint64_t)(bq + bk + bv), D3D12_RESOURCE_FLAG_NONE, &dst->qs)) return false;
        return UploadToBufRegion(g, &dst->qs, 0, wq->f32, bq)
            && UploadToBufRegion(g, &dst->qs, bq, wk->f32, bk)
            && UploadToBufRegion(g, &dst->qs, bq + bk, wv->f32, bv);
    } else {
        size_t row_qb = (wq->quant_type == SIL_QUANT_Q4_0) ? (size_t)(wq->padded_cols / 2) : (size_t)(wq->padded_cols / 5);
        size_t row_sb = (wq->quant_type == SIL_QUANT_Q4_0) ? (size_t)(wq->padded_cols / 32) * sizeof(uint16_t) : sizeof(uint16_t);
        size_t q_off1 = (size_t)wq->rows * row_qb;
        size_t q_off2 = q_off1 + (size_t)wk->rows * row_qb;
        size_t q_tot  = q_off2 + (size_t)wv->rows * row_qb;
        if (!CreateDefaultBuf(g->dev, (uint64_t)q_tot, D3D12_RESOURCE_FLAG_NONE, &dst->qs)) return false;
        if (!UploadToBufRegion(g, &dst->qs, 0, wq->qs, q_off1)
         || !UploadToBufRegion(g, &dst->qs, q_off1, wk->qs, (size_t)wk->rows * row_qb)
         || !UploadToBufRegion(g, &dst->qs, q_off2, wv->qs, (size_t)wv->rows * row_qb)) return false;

        size_t s_off1 = (size_t)wq->rows * row_sb;
        size_t s_off2 = s_off1 + (size_t)wk->rows * row_sb;
        size_t s_tot  = s_off2 + (size_t)wv->rows * row_sb;
        if (!CreateDefaultBuf(g->dev, (uint64_t)s_tot, D3D12_RESOURCE_FLAG_NONE, &dst->scales)) return false;
        return UploadToBufRegion(g, &dst->scales, 0, wq->scales, s_off1)
            && UploadToBufRegion(g, &dst->scales, s_off1, wk->scales, (size_t)wk->rows * row_sb)
            && UploadToBufRegion(g, &dst->scales, s_off2, wv->scales, (size_t)wv->rows * row_sb);
    }
}

static void UavBarrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cl->ResourceBarrier(1, &b);
}

static void UavBarrierBatch(ID3D12GraphicsCommandList* cl, ID3D12Resource* const* res, UINT count) {
    D3D12_RESOURCE_BARRIER b[4] = {};
    for (UINT i = 0; i < count && i < 4; i++) {
        b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b[i].UAV.pResource = res[i];
    }
    if (count > 0) cl->ResourceBarrier(count > 4 ? 4 : count, b);
}

static void DispatchGemvEx(SilD3d12State* g, const GpuMatrix* w, const GpuBuf* x, GpuBuf* y, int add_res, int do_barrier) {
    RootConsts rc = {};
    rc.p0 = (uint32_t)w->rows;
    rc.p1 = (uint32_t)w->padded_cols;
    rc.p2 = add_res ? 1u : 0u;

    if (w->quant_type == SIL_QUANT_FP32) {
        g->list->SetPipelineState(g->pso_gemv_fp32);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch((UINT)w->rows, 1, 1);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        int is_pow2_k = (w->padded_cols >= 1024 && w->padded_cols <= 2048 && (w->padded_cols & (w->padded_cols - 1)) == 0);
        int use_w64 = (w->rows <= 4096 && is_pow2_k && g->pso_gemv_q4_w64);
        g->list->SetPipelineState(use_w64 ? g->pso_gemv_q4_w64 : g->pso_gemv_q4);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, w->scales.va);
        g->list->SetComputeRootShaderResourceView(3, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch(use_w64 ? (UINT)((w->rows + 3) / 4) : (UINT)((w->rows + 31) / 32), 1, 1);
    } else {
        int use_2r = (w->rows >= 2048 && g->pso_gemv_t158_2r);
        g->list->SetPipelineState(use_2r ? g->pso_gemv_t158_2r : g->pso_gemv_t158);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, w->scales.va);
        g->list->SetComputeRootShaderResourceView(3, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch(use_2r ? (UINT)((w->rows + 127) / 128) : (UINT)((w->rows + 63) / 64), 1, 1);
    }
    if (do_barrier) UavBarrier(g->list, y->res);
}

static void DispatchGemv(SilD3d12State* g, const GpuMatrix* w, const GpuBuf* x, GpuBuf* y, int add_res) {
    DispatchGemvEx(g, w, x, y, add_res, 1);
}

static void DispatchGemmPrefill(SilD3d12State* g, const GpuMatrix* w, const GpuBuf* x, GpuBuf* y,
                                int add_res, uint32_t batch, uint32_t x_stride_f32, uint32_t y_stride_f32, int do_barrier) {
    RootConsts rc = {};
    rc.p0 = (uint32_t)w->rows;
    rc.p1 = (uint32_t)w->padded_cols;
    rc.p2 = add_res ? 1u : 0u;
    rc.p3 = batch;
    rc.p4 = x_stride_f32;
    rc.p5 = y_stride_f32;

    if (w->quant_type == SIL_QUANT_FP32) {
        g->list->SetPipelineState(g->pso_gemm_fp32);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch((UINT)w->rows, 1, 1);
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        g->list->SetPipelineState(g->pso_gemm_q4);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, w->scales.va);
        g->list->SetComputeRootShaderResourceView(3, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch((UINT)((w->rows + 63) / 64), 1, 1);
    } else {
        g->list->SetPipelineState(g->pso_gemm_t158);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, w->qs.va);
        g->list->SetComputeRootShaderResourceView(2, w->scales.va);
        g->list->SetComputeRootShaderResourceView(3, x->va);
        g->list->SetComputeRootUnorderedAccessView(6, y->va);
        g->list->Dispatch((UINT)((w->rows + 63) / 64), 1, 1);
    }
    if (do_barrier) UavBarrier(g->list, y->res);
}

static void DispatchGemmPrefillGlu(SilD3d12State* g, const GpuMatrix* w1, const GpuMatrix* w3, const GpuBuf* x, GpuBuf* y,
                                   int use_silu, uint32_t batch, uint32_t x_stride_f32, uint32_t y_stride_f32) {
    RootConsts rc = {};
    rc.p0 = (uint32_t)w1->rows;
    rc.p1 = (uint32_t)w1->padded_cols;
    rc.p2 = use_silu ? 1u : 0u;
    rc.p3 = batch;
    rc.p4 = x_stride_f32;
    rc.p5 = y_stride_f32;
    g->list->SetPipelineState((w1->quant_type == SIL_QUANT_Q4_0) ? g->pso_gemm_q4_glu : g->pso_gemm_t158_glu);
    g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    g->list->SetComputeRootShaderResourceView(1, w1->qs.va);
    g->list->SetComputeRootShaderResourceView(2, w1->scales.va);
    g->list->SetComputeRootShaderResourceView(3, w3->qs.va);
    g->list->SetComputeRootShaderResourceView(4, w3->scales.va);
    g->list->SetComputeRootShaderResourceView(5, x->va);
    g->list->SetComputeRootUnorderedAccessView(6, y->va);
    g->list->Dispatch((UINT)((w1->rows + 63) / 64), 1, 1);
    UavBarrier(g->list, y->res);
}

static bool EnsurePrefillScratch(SilD3d12State* g) {
    if (g->prefill_inited) return true;
    const SilConfig* c = &g->m->cfg;
    uint32_t q_dim  = (uint32_t)(c->n_heads * c->head_dim);
    uint32_t kv_dim = (uint32_t)(c->n_kv_heads * c->head_dim);
    auto pad_prefill_stride = [](uint32_t dim) -> uint32_t {
        uint32_t p80 = ((dim + 79u) / 80u) * 80u;
        return (p80 + 63u) & ~63u;
    };
    g->px_stride   = pad_prefill_stride((uint32_t)c->d_model);
    g->pq_stride   = pad_prefill_stride(q_dim);
    g->pk_stride   = pad_prefill_stride(kv_dim);
    g->pqkv_stride = pad_prefill_stride(q_dim + 2u * kv_dim);
    g->phb_stride  = pad_prefill_stride((uint32_t)c->d_ff);
    bool ok = CreateDefaultBuf(g->dev, (uint64_t)16u * g->px_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->px)
           && CreateDefaultBuf(g->dev, (uint64_t)16u * g->px_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pxb)
           && CreateDefaultBuf(g->dev, (uint64_t)16u * g->pq_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pxb2)
           && CreateDefaultBuf(g->dev, (uint64_t)16u * g->phb_stride * 4ull,  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->phb)
           && CreateDefaultBuf(g->dev, (uint64_t)16u * g->phb_stride * 4ull,  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->phb2)
           && CreateDefaultBuf(g->dev, (uint64_t)16u * g->pq_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pq)
           && CreateDefaultBuf(g->dev, (uint64_t)16u * g->pk_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pk)
           && CreateDefaultBuf(g->dev, (uint64_t)16u * g->pk_stride * 4ull,   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pv)
           && CreateDefaultBuf(g->dev, (uint64_t)16u * g->pqkv_stride * 4ull, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->pqkv);
    if (ok) g->prefill_inited = 1;
    return ok;
}

static bool EnsureBatchLogitsScratch(SilD3d12State* g) {
    if (!EnsurePrefillScratch(g)) return false;
    if (g->spec_inited) return true;
    uint32_t V = (uint32_t)g->m->cfg.vocab_size;
    g->plogits_stride = (V + 63u) & ~63u;
    bool ok = CreateDefaultBuf(g->dev, (uint64_t)8u * g->plogits_stride * 4ull,
                               D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->plogits)
           && CreateReadbackBuf(g->dev, (uint64_t)8u * g->plogits_stride * 4ull, &g->rb_batch_logits);
    if (ok) g->spec_inited = 1;
    return ok;
}

static bool EnsureSplitKScratch(SilD3d12State* g) {
    if (g->splitk_inited) return true;
    const SilConfig* c = &g->m->cfg;
    uint64_t out_b = 16ull * (uint64_t)c->n_heads * (uint64_t)c->head_dim * 4ull;
    uint64_t ml_b  = 16ull * (uint64_t)c->n_heads * 2ull * 4ull;
    bool ok = CreateDefaultBuf(g->dev, out_b, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->splitk_out)
           && CreateDefaultBuf(g->dev, ml_b,  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->splitk_ml);
    if (ok) g->splitk_inited = 1;
    return ok;
}

static void DispatchGqaAttn(SilD3d12State* g, D3D12_GPU_VIRTUAL_ADDRESS q_va, int32_t l,
                            D3D12_GPU_VIRTUAL_ADDRESS dst_va, ID3D12Resource* dst_res,
                            int32_t pos, int do_barrier) {
    const SilConfig* c = &g->m->cfg;
    uint32_t num_splits = (pos >= 512) ? 8u : ((pos >= 128) ? 4u : ((pos >= 64) ? 2u : 1u));
    RootConsts rc = {};
    rc.p1 = (uint32_t)c->n_heads;
    rc.p2 = (uint32_t)c->n_kv_heads;
    rc.p3 = (uint32_t)c->head_dim;
    rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
    rc.p5 = g->kv_i8_scale_off;
    rc.f0 = 1.0f / sqrtf((float)c->head_dim);

    if (num_splits > 1u && g->pso_gqa_splitk && g->pso_gqa_reduce && EnsureSplitKScratch(g)) {
        rc.p0 = ((uint32_t)pos & 0xFFFFFFu) | (num_splits << 24u);
        g->list->SetPipelineState(g->pso_gqa_splitk);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, q_va);
        g->list->SetComputeRootShaderResourceView(2, g->k_caches[l].va);
        g->list->SetComputeRootShaderResourceView(3, g->v_caches[l].va);
        g->list->SetComputeRootUnorderedAccessView(6, g->splitk_out.va);
        g->list->SetComputeRootUnorderedAccessView(7, g->splitk_ml.va);
        g->list->Dispatch((UINT)c->n_heads, (UINT)num_splits, 1);
        ID3D12Resource* sk_res[2] = { g->splitk_out.res, g->splitk_ml.res };
        UavBarrierBatch(g->list, sk_res, 2);

        RootConsts rrc = {};
        rrc.p0 = num_splits;
        rrc.p1 = (uint32_t)c->n_heads;
        rrc.p2 = (uint32_t)c->head_dim;
        g->list->SetPipelineState(g->pso_gqa_reduce);
        g->list->SetComputeRoot32BitConstants(0, 8, &rrc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->splitk_out.va);
        g->list->SetComputeRootShaderResourceView(2, g->splitk_ml.va);
        g->list->SetComputeRootUnorderedAccessView(6, dst_va);
        g->list->Dispatch((UINT)c->n_heads, 1, 1);
    } else {
        rc.p0 = (uint32_t)pos;
        g->list->SetPipelineState(g->pso_gqa_attn);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, q_va);
        g->list->SetComputeRootShaderResourceView(2, g->k_caches[l].va);
        g->list->SetComputeRootShaderResourceView(3, g->v_caches[l].va);
        g->list->SetComputeRootUnorderedAccessView(6, dst_va);
        g->list->Dispatch((UINT)c->n_heads, 1, 1);
    }
    if (do_barrier) UavBarrier(g->list, dst_res);
}

SilD3d12State* d3d12_state_create_kv(const SilModel* m, SilKvType kv_type, const char* kernel_dir) {
    if (!m) return nullptr;
    if (kv_type == SIL_KV_INT8 && (m->cfg.head_dim & 3) != 0) kv_type = SIL_KV_FP16;

    IDXGIFactory4* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&fac))) return nullptr;

    IDXGIAdapter1* best_ad = nullptr;
    char dev_name[128] = "D3D12 Hardware";
    for (UINT i = 0; ; i++) {
        IDXGIAdapter1* ad = nullptr;
        if (fac->EnumAdapters1(i, &ad) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc;
        ad->GetDesc1(&desc);
        if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            best_ad = ad;
            WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, dev_name, sizeof(dev_name), nullptr, nullptr);
            break;
        }
        ad->Release();
    }
    fac->Release();
    if (!best_ad) return nullptr;

    auto fn_create = (PFN_ShaleD3D12CreateDevice)sil_d3d12_get_create_device_fn();
    ID3D12Device* dev = nullptr;
    HRESULT hr = fn_create ? fn_create(best_ad, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), (void**)&dev) : E_FAIL;
    best_ad->Release();
    if (FAILED(hr) || !dev) return nullptr;

    SilD3d12State* g = (SilD3d12State*)calloc(1, sizeof(SilD3d12State));
    g->m = m;
    g->kv_type = kv_type;
    g->dev = dev;
    snprintf(g->dev_name, sizeof(g->dev_name), "%s", dev_name);

    D3D12_COMMAND_LIST_TYPE qtype = D3D12_COMMAND_LIST_TYPE_DIRECT;
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = qtype;
    if (FAILED(dev->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void**)&g->queue)) ||
        FAILED(dev->CreateCommandAllocator(qtype, __uuidof(ID3D12CommandAllocator), (void**)&g->alloc)) ||
        FAILED(dev->CreateCommandList(0, qtype, g->alloc, nullptr, __uuidof(ID3D12GraphicsCommandList), (void**)&g->list))) {
        SafeRel(g->list); SafeRel(g->alloc); SafeRel(g->queue);
        qtype = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        qd.Type = qtype;
        if (FAILED(dev->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void**)&g->queue)) ||
            FAILED(dev->CreateCommandAllocator(qtype, __uuidof(ID3D12CommandAllocator), (void**)&g->alloc)) ||
            FAILED(dev->CreateCommandList(0, qtype, g->alloc, nullptr, __uuidof(ID3D12GraphicsCommandList), (void**)&g->list))) {
            d3d12_state_free(g);
            return nullptr;
        }
    }
    if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), (void**)&g->fence)) ||
        FAILED(dev->GetDeviceRemovedReason())) {
        d3d12_state_free(g);
        return nullptr;
    }
    g->list->Close();
    g->fence_ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);

    /* Root Signature: [0]=8x 32-bit constants (b0), [1..5]=SRV (t0..t4), [6..8]=UAV (u0..u2) */
    D3D12_ROOT_PARAMETER params[9] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = 8;
    for (int i = 0; i < 5; i++) {
        params[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1 + i].Descriptor.ShaderRegister = (UINT)i;
    }
    for (int i = 0; i < 3; i++) {
        params[6 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[6 + i].Descriptor.ShaderRegister = (UINT)i;
    }
    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 9;
    rsd.pParameters = params;
    ID3DBlob* rs_blob = nullptr;
    ID3DBlob* rs_err = nullptr;
    auto fn_ser = (PFN_ShaleD3D12SerializeRootSig)sil_d3d12_get_serialize_root_sig_fn();
    if (!fn_ser ||
        FAILED(fn_ser(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob, &rs_err)) ||
        FAILED(dev->CreateRootSignature(0, rs_blob->GetBufferPointer(), rs_blob->GetBufferSize(),
                                        __uuidof(ID3D12RootSignature), (void**)&g->rs))) {
        if (rs_err) rs_err->Release();
        SafeRel(rs_blob);
        d3d12_state_free(g);
        return nullptr;
    }
    SafeRel(rs_err);
    SafeRel(rs_blob);

    size_t src_len = 0;
    char* src = sil_d3d12_read_hlsl(kernel_dir, "gcn1_infer.hlsl", &src_len);
    if (!src) {
        fprintf(stderr, "[D3D12] Cannot read gcn1_infer.hlsl\n");
        d3d12_state_free(g);
        return nullptr;
    }

    static const char* const k_infer_entries[24] = {
        "embed_lookup", "rmsnorm_gcn", "gemv_fp32_gcn", "gemv_q4_0_gcn", "gemv_q4_0_w64_gcn",
        "gemv_q4_0_glu_gcn", "gemv_q4_0_glu_w64_gcn", "gemv_t158_gcn", "gemv_t158_2r_gcn", "gemv_t158_direct_gcn", "gemv_t158_glu_gcn",
        "gemm_fp32_gcn", "gemm_q4_0_gcn", "gemm_q4_0_glu_gcn", "gemm_t158_gcn", "gemm_t158_glu_gcn",
        "rope_kv_write_gcn", "rope_kv_write_i8_gcn", "gqa_attn_gcn", "gqa_attn_splitk_gcn", "gqa_attn_reduce_gcn",
        "ffn_act_gcn", "softcap_logits_gcn", "argmax_gcn"
    };
    const uint8_t* bc_ptrs[24] = {};
    size_t         bc_sizes[24] = {};
    bool ok = sil_d3d12_compile_batch(src, src_len, "gcn1_infer.hlsl", k_infer_entries, 24, bc_ptrs, bc_sizes) != 0;
    free(src);
    if (ok) {
        ID3D12PipelineState** psos[24] = {
            &g->pso_embed, &g->pso_rmsnorm, &g->pso_gemv_fp32, &g->pso_gemv_q4, &g->pso_gemv_q4_w64,
            &g->pso_gemv_q4_glu, &g->pso_gemv_q4_glu_w64, &g->pso_gemv_t158, &g->pso_gemv_t158_2r, &g->pso_gemv_t158_direct, &g->pso_gemv_t158_glu,
            &g->pso_gemm_fp32, &g->pso_gemm_q4, &g->pso_gemm_q4_glu, &g->pso_gemm_t158, &g->pso_gemm_t158_glu,
            &g->pso_rope_kv, &g->pso_rope_kv_i8, &g->pso_gqa_attn, &g->pso_gqa_splitk, &g->pso_gqa_reduce,
            &g->pso_ffn_act, &g->pso_softcap, &g->pso_argmax
        };
        for (int i = 0; i < 24; i++) {
            if (!CreatePsoFromBytecode(dev, g->rs, bc_ptrs[i], bc_sizes[i], psos[i])) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        d3d12_state_free(g);
        return nullptr;
    }

    const SilConfig* c = &m->cfg;
    int32_t q_dim  = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;

    /* RoPE cos/sin tables */
    int32_t half_hd = c->head_dim / 2;
    float* rcos = (float*)malloc((size_t)c->max_seq_len * half_hd * sizeof(float));
    float* rsin = (float*)malloc((size_t)c->max_seq_len * half_hd * sizeof(float));
    if (!rcos || !rsin) {
        free(rcos); free(rsin);
        d3d12_state_free(g);
        return nullptr;
    }
    for (int32_t p = 0; p < c->max_seq_len; p++) {
        for (int32_t d = 0; d < half_hd; d++) {
            float freq = 1.0f / powf(c->rope_theta, (float)(2 * d) / (float)c->head_dim);
            float ang = (float)p * freq;
            rcos[p * half_hd + d] = cosf(ang);
            rsin[p * half_hd + d] = sinf(ang);
        }
    }

    bool uok = true;
    uok = uok && UploadToBuf(g, m->rms_final, (size_t)c->d_model * sizeof(float), &g->rms_final);
    uok = uok && UploadToBuf(g, rcos, (size_t)c->max_seq_len * half_hd * sizeof(float), &g->rope_cos);
    uok = uok && UploadToBuf(g, rsin, (size_t)c->max_seq_len * half_hd * sizeof(float), &g->rope_sin);
    free(rcos);
    free(rsin);
    uok = uok && UploadMatrix(g, &m->lm_head, &g->lm_head);

    g->layers = (GpuLayer*)calloc((size_t)c->n_layers, sizeof(GpuLayer));
    if (!g->layers) uok = false;
    for (int32_t l = 0; l < c->n_layers && uok; l++) {
        const SilLayer* L = &m->layers[l];
        GpuLayer* gl = &g->layers[l];
        uok = uok && UploadToBuf(g, L->rms_att, (size_t)c->d_model * sizeof(float), &gl->rms_att);
        uok = uok && UploadToBuf(g, L->rms_ffn, (size_t)c->d_model * sizeof(float), &gl->rms_ffn);
        if (L->wq.quant_type == L->wk.quant_type && L->wq.quant_type == L->wv.quant_type &&
            L->wq.padded_cols == L->wk.padded_cols && L->wq.padded_cols == L->wv.padded_cols &&
            (q_dim % 4) == 0 && (kv_dim % 4) == 0 &&
            L->wq.rows == q_dim && L->wk.rows == kv_dim && L->wv.rows == kv_dim) {
            gl->has_wqkv = 1;
            uok = uok && UploadWqkvMatrix(g, &L->wq, &L->wk, &L->wv, &gl->wqkv);
        } else {
            gl->has_wqkv = 0;
            uok = uok && UploadMatrix(g, &L->wq, &gl->wq);
            uok = uok && UploadMatrix(g, &L->wk, &gl->wk);
            uok = uok && UploadMatrix(g, &L->wv, &gl->wv);
        }
        uok = uok && UploadMatrix(g, &L->wo, &gl->wo);
        uok = uok && UploadMatrix(g, &L->w1, &gl->w1);
        uok = uok && UploadMatrix(g, &L->w3, &gl->w3);
        uok = uok && UploadMatrix(g, &L->w2, &gl->w2);
    }
    if (uok) {
        bool emb_ok = false;
        if (kv_type != SIL_KV_FP32) {
            emb_ok = UploadToBufFp16(g, m->token_emb, (size_t)c->vocab_size * c->d_model, &g->token_emb);
            if (emb_ok) g->token_emb_fp16 = 1;
        } else {
            emb_ok = UploadToBuf(g, m->token_emb, (size_t)c->vocab_size * c->d_model * sizeof(float), &g->token_emb);
            if (emb_ok) g->token_emb_fp16 = 0;
        }
        if (!emb_ok) {
            SafeRel(g->token_emb.res);
            g->token_emb = {};
            g->token_emb_fp16 = 0;
            g->token_emb_cpu_fallback = 1;
            uint64_t row_bytes = ((uint64_t)16u * (uint64_t)c->d_model * sizeof(float) + 255ull) & ~255ull;
            if (CreateUploadBuf(dev, row_bytes, &g->emb_row_up, &g->emb_row_up_ptr)) {
                g->emb_row_up_cap = row_bytes;
            } else {
                uok = false;
            }
        }
    }
    FreeUploadStage(g);

    uok = uok && CreateDefaultBuf(dev, ((uint64_t)c->d_model + 80ull) * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->x);
    uok = uok && CreateDefaultBuf(dev, ((uint64_t)c->d_model + 80ull) * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->xb);
    uok = uok && CreateDefaultBuf(dev, ((uint64_t)q_dim + 80ull) * 4u,     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->xb2);
    uok = uok && CreateDefaultBuf(dev, ((uint64_t)c->d_ff + 80ull) * 4u,    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->hb);
    uok = uok && CreateDefaultBuf(dev, ((uint64_t)c->d_ff + 80ull) * 4u,    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->hb2);
    uok = uok && CreateDefaultBuf(dev, (uint64_t)q_dim * 4u,      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->q);
    uok = uok && CreateDefaultBuf(dev, (uint64_t)kv_dim * 4u,     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->k);
    uok = uok && CreateDefaultBuf(dev, (uint64_t)kv_dim * 4u,     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->v);
    uok = uok && CreateDefaultBuf(dev, (uint64_t)(q_dim + 2 * kv_dim) * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->qkv);
    uok = uok && CreateDefaultBuf(dev, (uint64_t)c->vocab_size * 4u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->logits);
    uok = uok && CreateDefaultBuf(dev, 64u, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->out_tok);

    size_t kv_bytes = 0;
    if (kv_type == SIL_KV_INT8) {
        size_t data_bytes = ((size_t)c->max_seq_len * (size_t)kv_dim + 255u) & ~255u;
        size_t scale_bytes = (size_t)c->max_seq_len * (size_t)c->n_kv_heads * sizeof(float);
        g->kv_i8_scale_off = (uint32_t)data_bytes;
        kv_bytes = data_bytes + scale_bytes;
    } else {
        kv_bytes = (size_t)c->max_seq_len * (size_t)kv_dim * ((kv_type == SIL_KV_FP16) ? sizeof(uint16_t) : sizeof(float));
    }
    g->k_caches = (GpuBuf*)calloc((size_t)c->n_layers, sizeof(GpuBuf));
    g->v_caches = (GpuBuf*)calloc((size_t)c->n_layers, sizeof(GpuBuf));
    if (!g->k_caches || !g->v_caches) uok = false;
    for (int32_t l = 0; l < c->n_layers && uok; l++) {
        uok = uok && CreateDefaultBuf(dev, (uint64_t)kv_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->k_caches[l]);
        uok = uok && CreateDefaultBuf(dev, (uint64_t)kv_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, &g->v_caches[l]);
    }

    uok = uok && CreateReadbackBuf(dev, 64u, &g->rb_tok);
    uok = uok && CreateReadbackBuf(dev, (uint64_t)c->vocab_size * 4u, &g->rb_logits);
    uok = uok && CreateReadbackBuf(dev, 256u * 4u, &g->rb_burst);
    uok = uok && CreateReadbackBuf(dev, (uint64_t)c->d_model * 4u, &g->rb_xb);
    if (!uok) {
        d3d12_state_free(g);
        return nullptr;
    }
    return g;
}

void d3d12_state_free(SilD3d12State* g) {
    if (!g) return;
    FreeUploadStage(g);
    SafeRel(g->rb_tok);
    SafeRel(g->rb_logits);
    SafeRel(g->rb_burst);
    SafeRel(g->rb_xb);
    SafeRel(g->rb_batch_logits);
    if (g->k_caches && g->m) {
        for (int32_t l = 0; l < g->m->cfg.n_layers; l++) {
            SafeRel(g->k_caches[l].res);
            SafeRel(g->v_caches[l].res);
        }
    }
    free(g->k_caches);
    free(g->v_caches);

    SafeRel(g->x.res); SafeRel(g->xb.res); SafeRel(g->xb2.res);
    SafeRel(g->hb.res); SafeRel(g->hb2.res);
    SafeRel(g->q.res); SafeRel(g->k.res); SafeRel(g->v.res); SafeRel(g->qkv.res);
    SafeRel(g->logits.res); SafeRel(g->out_tok.res);
    SafeRel(g->px.res); SafeRel(g->pxb.res); SafeRel(g->pxb2.res);
    SafeRel(g->phb.res); SafeRel(g->phb2.res);
    SafeRel(g->pq.res); SafeRel(g->pk.res); SafeRel(g->pv.res); SafeRel(g->pqkv.res);
    SafeRel(g->plogits.res); SafeRel(g->splitk_out.res); SafeRel(g->splitk_ml.res);

    if (g->layers && g->m) {
        for (int32_t l = 0; l < g->m->cfg.n_layers; l++) {
            GpuLayer* gl = &g->layers[l];
            SafeRel(gl->rms_att.res); SafeRel(gl->rms_ffn.res);
            SafeRel(gl->wq.qs.res); SafeRel(gl->wq.scales.res);
            SafeRel(gl->wk.qs.res); SafeRel(gl->wk.scales.res);
            SafeRel(gl->wv.qs.res); SafeRel(gl->wv.scales.res);
            SafeRel(gl->wqkv.qs.res); SafeRel(gl->wqkv.scales.res);
            SafeRel(gl->wo.qs.res); SafeRel(gl->wo.scales.res);
            SafeRel(gl->w1.qs.res); SafeRel(gl->w1.scales.res);
            SafeRel(gl->w3.qs.res); SafeRel(gl->w3.scales.res);
            SafeRel(gl->w2.qs.res); SafeRel(gl->w2.scales.res);
        }
    }
    free(g->layers);

    if (g->emb_row_up) {
        if (g->emb_row_up_ptr) g->emb_row_up->Unmap(0, nullptr);
        g->emb_row_up->Release();
        g->emb_row_up = nullptr;
        g->emb_row_up_ptr = nullptr;
        g->emb_row_up_cap = 0;
    }
    SafeRel(g->token_emb.res); SafeRel(g->rms_final.res);
    SafeRel(g->rope_cos.res); SafeRel(g->rope_sin.res);
    SafeRel(g->lm_head.qs.res); SafeRel(g->lm_head.scales.res);

    SafeRel(g->pso_embed); SafeRel(g->pso_rmsnorm);
    SafeRel(g->pso_gemv_fp32); SafeRel(g->pso_gemv_q4); SafeRel(g->pso_gemv_q4_w64); SafeRel(g->pso_gemv_q4_glu); SafeRel(g->pso_gemv_q4_glu_w64);
    SafeRel(g->pso_gemv_t158); SafeRel(g->pso_gemv_t158_2r); SafeRel(g->pso_gemv_t158_direct); SafeRel(g->pso_gemv_t158_glu);
    SafeRel(g->pso_gemm_fp32); SafeRel(g->pso_gemm_q4); SafeRel(g->pso_gemm_q4_glu); SafeRel(g->pso_gemm_t158); SafeRel(g->pso_gemm_t158_glu);
    SafeRel(g->pso_rope_kv); SafeRel(g->pso_rope_kv_i8); SafeRel(g->pso_gqa_attn);
    SafeRel(g->pso_gqa_splitk); SafeRel(g->pso_gqa_reduce); SafeRel(g->pso_ffn_act);
    SafeRel(g->pso_softcap); SafeRel(g->pso_argmax);

    if (g->fence_ev) CloseHandle(g->fence_ev);
    SafeRel(g->fence);
    SafeRel(g->rs);
    SafeRel(g->list);
    SafeRel(g->alloc);
    SafeRel(g->queue);
    SafeRel(g->dev);
    free(g);
}

void d3d12_state_reset_kv(SilD3d12State* g) {
    (void)g; /* pos=0 overwrites KV sequentially */
}

struct D3d12DecodeProf {
    ID3D12QueryHeap* heap;
    int              next_slot;
    int              span_cat[512];
    int              span_s0[512];
    int              span_s1[512];
    int              n_spans;
};

static int DecProfBegin(ID3D12GraphicsCommandList* list, D3d12DecodeProf* p, int cat) {
    if (!p || !p->heap || p->next_slot + 2 > 1024 || p->n_spans >= 512) return -1;
    int id = p->n_spans++;
    int s0 = p->next_slot++;
    p->span_cat[id] = cat;
    p->span_s0[id] = s0;
    p->span_s1[id] = -1;
    list->EndQuery(p->heap, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)s0);
    return id;
}

static void DecProfEnd(ID3D12GraphicsCommandList* list, D3d12DecodeProf* p, int id) {
    if (!p || id < 0 || id >= p->n_spans) return;
    int s1 = p->next_slot++;
    p->span_s1[id] = s1;
    list->EndQuery(p->heap, D3D12_QUERY_TYPE_TIMESTAMP, (UINT)s1);
}

static void RecordForwardStep(SilD3d12State* g, int32_t token, int use_indirect_tok, int32_t pos, D3d12DecodeProf* prof = nullptr) {
    const SilConfig* c = &g->m->cfg;
    int32_t q_dim = c->n_heads * c->head_dim;
    int use_silu = (c->arch_flags & SIL_FLAG_SILU) ? 1 : 0;

    /* 1. Embed lookup -> x */
    {
        int pe = DecProfBegin(g->list, prof, 0);
        RootConsts rc = {};
        D3D12_GPU_VIRTUAL_ADDRESS emb_va = g->token_emb.va;
        if (g->token_emb_cpu_fallback && g->emb_row_up_ptr) {
            int32_t tk = (token >= 0 && token < c->vocab_size) ? token : 0;
            memcpy(g->emb_row_up_ptr, g->m->token_emb + (size_t)tk * (size_t)c->d_model, (size_t)c->d_model * sizeof(float));
            emb_va = g->emb_row_up->GetGPUVirtualAddress();
            rc.p0 = 0u;
            rc.p2 = 0u;
            rc.p4 = 0u;
        } else {
            rc.p0 = (uint32_t)token;
            rc.p2 = use_indirect_tok ? 1u : 0u;
            rc.p4 = (uint32_t)g->token_emb_fp16;
        }
        rc.p1 = (uint32_t)c->d_model;
        rc.p3 = (uint32_t)c->vocab_size;
        g->list->SetPipelineState(g->pso_embed);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, emb_va);
        if (use_indirect_tok && !g->token_emb_cpu_fallback) {
            g->list->SetComputeRootShaderResourceView(2, g->out_tok.va);
        }
        g->list->SetComputeRootUnorderedAccessView(6, g->x.va);
        g->list->Dispatch((UINT)((c->d_model + 63) / 64), 1, 1);
        UavBarrier(g->list, g->x.res);
        DecProfEnd(g->list, prof, pe);
    }

    for (int32_t l = 0; l < c->n_layers; l++) {
        GpuLayer* gl = &g->layers[l];
        RootConsts rc = {};

        /* RMSNorm att: x -> xb */
        int pr0 = DecProfBegin(g->list, prof, 1);
        rc.p0 = (uint32_t)c->d_model;
        rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_att.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        UavBarrier(g->list, g->xb.res);
        DecProfEnd(g->list, prof, pr0);

        int32_t kv_dim = c->n_kv_heads * c->head_dim;
        D3D12_GPU_VIRTUAL_ADDRESS q_va = g->q.va;
        D3D12_GPU_VIRTUAL_ADDRESS k_va = g->k.va;
        D3D12_GPU_VIRTUAL_ADDRESS v_va = g->v.va;
        ID3D12Resource* q_res = g->q.res;
        int pq = DecProfBegin(g->list, prof, 2);
        if (gl->has_wqkv) {
            DispatchGemvEx(g, &gl->wqkv, &g->xb, &g->qkv, 0, 1);
            q_va = g->qkv.va;
            k_va = q_va + (UINT64)q_dim * 4ull;
            v_va = k_va + (UINT64)kv_dim * 4ull;
            q_res = g->qkv.res;
        } else {
            DispatchGemvEx(g, &gl->wq, &g->xb, &g->q, 0, 0);
            DispatchGemvEx(g, &gl->wk, &g->xb, &g->k, 0, 0);
            DispatchGemvEx(g, &gl->wv, &g->xb, &g->v, 0, 0);
            ID3D12Resource* qkv_res[3] = { g->q.res, g->k.res, g->v.res };
            UavBarrierBatch(g->list, qkv_res, 3);
        }
        DecProfEnd(g->list, prof, pq);

        /* RoPE + KV write */
        int prp = DecProfBegin(g->list, prof, 3);
        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)pos;
        rc.p1 = (uint32_t)c->n_heads;
        rc.p2 = (uint32_t)c->n_kv_heads;
        rc.p3 = (uint32_t)c->head_dim;
        rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
        rc.p5 = g->kv_i8_scale_off;
        g->list->SetPipelineState((g->kv_type == SIL_KV_INT8) ? g->pso_rope_kv_i8 : g->pso_rope_kv);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->rope_cos.va);
        g->list->SetComputeRootShaderResourceView(2, g->rope_sin.va);
        g->list->SetComputeRootShaderResourceView(3, k_va);
        g->list->SetComputeRootShaderResourceView(4, v_va);
        g->list->SetComputeRootUnorderedAccessView(6, q_va);
        g->list->SetComputeRootUnorderedAccessView(7, g->k_caches[l].va);
        g->list->SetComputeRootUnorderedAccessView(8, g->v_caches[l].va);
        g->list->Dispatch((g->kv_type == SIL_KV_INT8) ? (UINT)c->n_heads : (UINT)((q_dim + 63) / 64), 1, 1);
        {
            ID3D12Resource* rope_res[3] = { q_res, g->k_caches[l].res, g->v_caches[l].res };
            UavBarrierBatch(g->list, rope_res, 3);
        }
        DecProfEnd(g->list, prof, prp);

        /* Causal GQA Attention -> xb2 */
        int pa = DecProfBegin(g->list, prof, 4);
        DispatchGqaAttn(g, q_va, l, g->xb2.va, g->xb2.res, pos, 1);
        DecProfEnd(g->list, prof, pa);

        /* Wo + residual -> x */
        int pwo = DecProfBegin(g->list, prof, 5);
        DispatchGemv(g, &gl->wo, &g->xb2, &g->x, 1);
        DecProfEnd(g->list, prof, pwo);

        /* RMSNorm ffn: x -> xb */
        int pr1 = DecProfBegin(g->list, prof, 1);
        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)c->d_model;
        rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_ffn.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        UavBarrier(g->list, g->xb.res);
        DecProfEnd(g->list, prof, pr1);

        /* Fused W1+W3+Act -> hb (for Q4_0 & T158), else fallback to separate dispatches */
        int pff = DecProfBegin(g->list, prof, 6);
        if (gl->w1.quant_type == gl->w3.quant_type &&
            (gl->w1.quant_type == SIL_QUANT_T158 || gl->w1.quant_type == SIL_QUANT_Q4_0)) {
            int q4_w64 = (gl->w1.quant_type == SIL_QUANT_Q4_0 && g->pso_gemv_q4_glu_w64 &&
                          (gl->w1.padded_cols <= 576 || ((gl->w1.padded_cols >= 1024 && gl->w1.padded_cols <= 2048) &&
                           (gl->w1.padded_cols & (gl->w1.padded_cols - 1)) == 0))) ? 1 : 0;
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)gl->w1.rows;
            rc.p1 = (uint32_t)gl->w1.padded_cols;
            rc.p2 = (uint32_t)use_silu;
            g->list->SetPipelineState((gl->w1.quant_type == SIL_QUANT_Q4_0)
                                      ? (q4_w64 ? g->pso_gemv_q4_glu_w64 : g->pso_gemv_q4_glu)
                                      : g->pso_gemv_t158_glu);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, gl->w1.qs.va);
            g->list->SetComputeRootShaderResourceView(2, gl->w1.scales.va);
            g->list->SetComputeRootShaderResourceView(3, gl->w3.qs.va);
            g->list->SetComputeRootShaderResourceView(4, gl->w3.scales.va);
            g->list->SetComputeRootShaderResourceView(5, g->xb.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->hb.va);
            g->list->Dispatch((gl->w1.quant_type == SIL_QUANT_Q4_0)
                              ? (q4_w64 ? (UINT)((gl->w1.rows + 3) / 4) : (UINT)((gl->w1.rows + 15) / 16))
                              : (UINT)((gl->w1.rows + 63) / 64), 1, 1);
            UavBarrier(g->list, g->hb.res);
        } else {
            DispatchGemvEx(g, &gl->w1, &g->xb, &g->hb, 0, 0);
            DispatchGemvEx(g, &gl->w3, &g->xb, &g->hb2, 0, 0);
            {
                ID3D12Resource* ffn_res[2] = { g->hb.res, g->hb2.res };
                UavBarrierBatch(g->list, ffn_res, 2);
            }

            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)c->d_ff;
            rc.p1 = (uint32_t)use_silu;
            g->list->SetPipelineState(g->pso_ffn_act);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->hb2.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->hb.va);
            g->list->Dispatch((UINT)((c->d_ff + 63) / 64), 1, 1);
            UavBarrier(g->list, g->hb.res);
        }
        DecProfEnd(g->list, prof, pff);

        int pw2 = DecProfBegin(g->list, prof, 7);
        DispatchGemv(g, &gl->w2, &g->hb, &g->x, 1);
        DecProfEnd(g->list, prof, pw2);
    }

    /* Final RMSNorm -> xb */
    {
        int prf = DecProfBegin(g->list, prof, 1);
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->d_model;
        rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, g->rms_final.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        UavBarrier(g->list, g->xb.res);
        DecProfEnd(g->list, prof, prf);
    }

    /* lm_head -> logits */
    {
        int plm = DecProfBegin(g->list, prof, 8);
        DispatchGemv(g, &g->lm_head, &g->xb, &g->logits, 0);
        DecProfEnd(g->list, prof, plm);
    }

    if (c->arch_flags & SIL_FLAG_SOFTCAP) {
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->vocab_size;
        rc.f0 = 30.0f;
        g->list->SetPipelineState(g->pso_softcap);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootUnorderedAccessView(6, g->logits.va);
        g->list->Dispatch((UINT)((c->vocab_size + 63) / 64), 1, 1);
        UavBarrier(g->list, g->logits.res);
    }

    /* Argmax -> out_tok */
    {
        int pam = DecProfBegin(g->list, prof, 9);
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->vocab_size;
        g->list->SetPipelineState(g->pso_argmax);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->logits.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->out_tok.va);
        g->list->Dispatch(1, 1, 1);
        UavBarrier(g->list, g->out_tok.res);
        DecProfEnd(g->list, prof, pam);
    }
}

void d3d12_profile_decode(SilD3d12State* g, int32_t token, int32_t pos) {
    if (!g || !g->m) return;
    const SilConfig* c = &g->m->cfg;
    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    UINT64 freq = 0;
    if (FAILED(g->queue->GetTimestampFrequency(&freq)) || freq == 0) return;

    D3D12_QUERY_HEAP_DESC qhd = {};
    qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhd.Count = 1024;
    ID3D12QueryHeap* heap = nullptr;
    ID3D12Resource* rb = nullptr;
    if (FAILED(g->dev->CreateQueryHeap(&qhd, __uuidof(ID3D12QueryHeap), (void**)&heap)) ||
        !CreateReadbackBuf(g->dev, 1024ull * sizeof(UINT64), &rb)) {
        SafeRel(heap); SafeRel(rb);
        return;
    }

    d3d12_forward_token(g, token, pos, nullptr);

    D3d12DecodeProf prof = {};
    prof.heap = heap;

    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);
    RecordForwardStep(g, token, 0, pos, &prof);
    if (prof.next_slot > 0) {
        g->list->ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, (UINT)prof.next_slot, rb, 0);
    }
    g->list->Close();

    ID3D12CommandList* lists[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 5000);
    }

    void* p = nullptr;
    if (prof.next_slot > 0 && SUCCEEDED(rb->Map(0, nullptr, &p)) && p) {
        const UINT64* ts = (const UINT64*)p;
        double cat_ms[10] = {};
        for (int i = 0; i < prof.n_spans; i++) {
            int s0 = prof.span_s0[i], s1 = prof.span_s1[i];
            if (s0 >= 0 && s1 > s0 && ts[s1] >= ts[s0]) {
                cat_ms[prof.span_cat[i]] += ((double)(ts[s1] - ts[s0]) / (double)freq) * 1000.0;
            }
        }
        D3D12_RANGE empty = { 0, 0 };
        rb->Unmap(0, &empty);
        double tot = 0.0;
        for (int i = 0; i < 10; i++) tot += cat_ms[i];
        printf("[D3D12-DECODE-PROF] pos=%d GPU=%.2fms | Emb=%.2f | RMS=%.2f | Wqkv=%.2f | RoPE=%.2f | Attn=%.2f | Wo=%.2f | FFN=%.2f | W2=%.2f | LMH=%.2f | Arg=%.2f\n",
               pos, tot, cat_ms[0], cat_ms[1], cat_ms[2], cat_ms[3], cat_ms[4],
               cat_ms[5], cat_ms[6], cat_ms[7], cat_ms[8], cat_ms[9]);
        fflush(stdout);
    }
    SafeRel(rb);
    SafeRel(heap);
}

int32_t d3d12_forward_token(SilD3d12State* g, int32_t token, int32_t pos, float* out_logits) {
    if (!g || !g->m) return 0;
    const SilConfig* c = &g->m->cfg;
    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);

    RecordForwardStep(g, token, 0, pos);

    g->list->CopyBufferRegion(g->rb_tok, 0, g->out_tok.res, 0, 4);
    if (out_logits) {
        g->list->CopyBufferRegion(g->rb_logits, 0, g->logits.res, 0, (UINT64)c->vocab_size * 4ull);
    }
    g->list->Close();

    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 5000);
    }
    sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(g->m));
#endif

    int32_t next_tok = 0;
    void* p = nullptr;
    if (SUCCEEDED(g->rb_tok->Map(0, nullptr, &p)) && p) {
        next_tok = *(const int32_t*)p;
        D3D12_RANGE empty = { 0, 0 };
        g->rb_tok->Unmap(0, &empty);
    }
    if (out_logits) {
        void* lp = nullptr;
        if (SUCCEEDED(g->rb_logits->Map(0, nullptr, &lp)) && lp) {
            memcpy(out_logits, lp, (size_t)c->vocab_size * sizeof(float));
            D3D12_RANGE empty = { 0, 0 };
            g->rb_logits->Unmap(0, &empty);
        }
    }
    return next_tok;
}

typedef struct {
    const SilMatrix* lm;
    const float*     xb;
    int32_t          r0;
    int32_t          r1;
    float*           out_logits;
    int              tid;
    int              nthreads;
    int32_t          best_idx;
    float            best_val;
} HybLmTask;

static inline float hyb_fp16_to_f32(uint16_t h) {
#if SIL_HAVE_X86_AVX1
    return _cvtsh_ss(h);
#else
    return sil_fp16_to_fp32(h);
#endif
}

static SilThreadRet SIL_THREAD_CALL hyb_lm_worker(void* arg) {
    HybLmTask* t = (HybLmTask*)arg;
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_BEGIN();
#endif
    const SilMatrix* lm = t->lm;
    const float* xb = t->xb;
    int32_t total = t->r1 - t->r0;
    int32_t s = t->r0 + (int32_t)(((int64_t)total * t->tid) / t->nthreads);
    int32_t e = t->r0 + (int32_t)(((int64_t)total * (t->tid + 1)) / t->nthreads);
    int32_t best_i = s;
    float best_v = -1e30f;

    if (lm->quant_type == SIL_QUANT_FP32) {
        int32_t cols = lm->padded_cols;
        for (int32_t r = s; r < e; r++) {
            const float* w = lm->f32 + (size_t)r * (size_t)cols;
            float acc = 0.0f;
            for (int32_t c = 0; c < lm->cols; c++) acc += w[c] * xb[c];
            if (t->out_logits) t->out_logits[r] = acc;
            if (acc > best_v) { best_v = acc; best_i = r; }
        }
    } else if (lm->quant_type == SIL_QUANT_Q4_0) {
        int32_t nb = lm->padded_cols / 32;
        int32_t rb = lm->padded_cols / 2;
        for (int32_t r = s; r < e; r++) {
            const uint8_t* qs = lm->qs + (size_t)r * (size_t)rb;
            const uint16_t* sc = lm->scales + (size_t)r * (size_t)nb;
            float acc = 0.0f;
            for (int32_t b = 0; b < nb; b++) {
                float dsum = 0.0f;
                const uint8_t* bq = qs + b * 16;
                const float* bx = xb + b * 32;
                for (int32_t j = 0; j < 16; j++) {
                    uint8_t bv = bq[j];
                    dsum += (float)((int)(bv & 0xFu) - 8) * bx[j * 2]
                          + (float)((int)(bv >> 4u) - 8) * bx[j * 2 + 1];
                }
                acc += dsum * hyb_fp16_to_f32(sc[b]);
            }
            if (t->out_logits) t->out_logits[r] = acc;
            if (acc > best_v) { best_v = acc; best_i = r; }
        }
    } else {
        int32_t ng = lm->padded_cols / 5;
        for (int32_t r = s; r < e; r++) {
            const uint8_t* qs = lm->qs + (size_t)r * (size_t)ng;
            float acc = 0.0f;
            for (int32_t g = 0; g < ng; g++) {
                uint32_t b = qs[g];
                int32_t t0 = (int32_t)(b % 3u) - 1; b /= 3u;
                int32_t t1 = (int32_t)(b % 3u) - 1; b /= 3u;
                int32_t t2 = (int32_t)(b % 3u) - 1; b /= 3u;
                int32_t t3 = (int32_t)(b % 3u) - 1; b /= 3u;
                int32_t t4 = (int32_t)(b % 3u) - 1;
                const float* bx = xb + g * 5;
                acc += (float)t0 * bx[0] + (float)t1 * bx[1] + (float)t2 * bx[2] + (float)t3 * bx[3] + (float)t4 * bx[4];
            }
            acc *= hyb_fp16_to_f32(lm->scales[r]);
            if (t->out_logits) t->out_logits[r] = acc;
            if (acc > best_v) { best_v = acc; best_i = r; }
        }
    }
    t->best_idx = best_i;
    t->best_val = best_v;
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_END(t->tid);
#endif
    return (SilThreadRet)0;
}

int32_t d3d12_forward_token_hybrid(SilD3d12State* g, int32_t token, int32_t pos, int cpu_threads, float* out_logits) {
    if (!g || !g->m || !g->rb_xb) return d3d12_forward_token(g, token, pos, out_logits);
    const SilConfig* c = &g->m->cfg;
    int32_t split = ((c->vocab_size * 94) / 100) & ~63;
    if (c->vocab_size < 4096 || (c->arch_flags & SIL_FLAG_SOFTCAP) || split <= 0 || split >= c->vocab_size) {
        return d3d12_forward_token(g, token, pos, out_logits);
    }
    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    /* Phase 1: GPU runs embed + layers + final RMSNorm -> copies xb -> rb_xb */
    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);
    {
        RootConsts rc = {};
        D3D12_GPU_VIRTUAL_ADDRESS emb_va = g->token_emb.va;
        if (g->token_emb_cpu_fallback && g->emb_row_up_ptr) {
            int32_t tk = (token >= 0 && token < c->vocab_size) ? token : 0;
            memcpy(g->emb_row_up_ptr, g->m->token_emb + (size_t)tk * (size_t)c->d_model, (size_t)c->d_model * sizeof(float));
            emb_va = g->emb_row_up->GetGPUVirtualAddress();
            rc.p0 = 0u; rc.p4 = 0u;
        } else {
            rc.p0 = (uint32_t)token; rc.p4 = (uint32_t)g->token_emb_fp16;
        }
        rc.p1 = (uint32_t)c->d_model; rc.p2 = 0u; rc.p3 = (uint32_t)c->vocab_size;
        g->list->SetPipelineState(g->pso_embed);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, emb_va);
        g->list->SetComputeRootUnorderedAccessView(6, g->x.va);
        g->list->Dispatch((UINT)((c->d_model + 63) / 64), 1, 1);
        UavBarrier(g->list, g->x.res);
    }
    int use_silu = (c->arch_flags & SIL_FLAG_SILU) ? 1 : 0;
    int32_t q_dim = c->n_heads * c->head_dim;
    for (int32_t l = 0; l < c->n_layers; l++) {
        GpuLayer* gl = &g->layers[l];
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->d_model; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_att.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        UavBarrier(g->list, g->xb.res);
        int32_t kv_dim = c->n_kv_heads * c->head_dim;
        D3D12_GPU_VIRTUAL_ADDRESS q_va = g->q.va;
        D3D12_GPU_VIRTUAL_ADDRESS k_va = g->k.va;
        D3D12_GPU_VIRTUAL_ADDRESS v_va = g->v.va;
        ID3D12Resource* q_res = g->q.res;
        if (gl->has_wqkv) {
            DispatchGemvEx(g, &gl->wqkv, &g->xb, &g->qkv, 0, 1);
            q_va = g->qkv.va;
            k_va = q_va + (UINT64)q_dim * 4ull;
            v_va = k_va + (UINT64)kv_dim * 4ull;
            q_res = g->qkv.res;
        } else {
            DispatchGemvEx(g, &gl->wq, &g->xb, &g->q, 0, 0);
            DispatchGemvEx(g, &gl->wk, &g->xb, &g->k, 0, 0);
            DispatchGemvEx(g, &gl->wv, &g->xb, &g->v, 0, 0);
            ID3D12Resource* qkv_res[3] = { g->q.res, g->k.res, g->v.res };
            UavBarrierBatch(g->list, qkv_res, 3);
        }
        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)pos; rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
        rc.p3 = (uint32_t)c->head_dim;
        rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
        rc.p5 = g->kv_i8_scale_off;
        g->list->SetPipelineState((g->kv_type == SIL_KV_INT8) ? g->pso_rope_kv_i8 : g->pso_rope_kv);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->rope_cos.va);
        g->list->SetComputeRootShaderResourceView(2, g->rope_sin.va);
        g->list->SetComputeRootShaderResourceView(3, k_va);
        g->list->SetComputeRootShaderResourceView(4, v_va);
        g->list->SetComputeRootUnorderedAccessView(6, q_va);
        g->list->SetComputeRootUnorderedAccessView(7, g->k_caches[l].va);
        g->list->SetComputeRootUnorderedAccessView(8, g->v_caches[l].va);
        g->list->Dispatch((g->kv_type == SIL_KV_INT8) ? (UINT)c->n_heads : (UINT)((q_dim + 63) / 64), 1, 1);
        ID3D12Resource* rope_res[3] = { q_res, g->k_caches[l].res, g->v_caches[l].res };
        UavBarrierBatch(g->list, rope_res, 3);
        DispatchGqaAttn(g, q_va, l, g->xb2.va, g->xb2.res, pos, 1);
        DispatchGemv(g, &gl->wo, &g->xb2, &g->x, 1);
        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)c->d_model; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_ffn.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        UavBarrier(g->list, g->xb.res);
        if (gl->w1.quant_type == gl->w3.quant_type &&
            (gl->w1.quant_type == SIL_QUANT_T158 || gl->w1.quant_type == SIL_QUANT_Q4_0)) {
            int q4_w64 = (gl->w1.quant_type == SIL_QUANT_Q4_0 && g->pso_gemv_q4_glu_w64 &&
                          (gl->w1.padded_cols <= 576 || ((gl->w1.padded_cols >= 1024 && gl->w1.padded_cols <= 2048) &&
                           (gl->w1.padded_cols & (gl->w1.padded_cols - 1)) == 0))) ? 1 : 0;
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)gl->w1.rows; rc.p1 = (uint32_t)gl->w1.padded_cols; rc.p2 = (uint32_t)use_silu;
            g->list->SetPipelineState((gl->w1.quant_type == SIL_QUANT_Q4_0)
                                      ? (q4_w64 ? g->pso_gemv_q4_glu_w64 : g->pso_gemv_q4_glu)
                                      : g->pso_gemv_t158_glu);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, gl->w1.qs.va);
            g->list->SetComputeRootShaderResourceView(2, gl->w1.scales.va);
            g->list->SetComputeRootShaderResourceView(3, gl->w3.qs.va);
            g->list->SetComputeRootShaderResourceView(4, gl->w3.scales.va);
            g->list->SetComputeRootShaderResourceView(5, g->xb.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->hb.va);
            g->list->Dispatch((gl->w1.quant_type == SIL_QUANT_Q4_0)
                              ? (q4_w64 ? (UINT)((gl->w1.rows + 3) / 4) : (UINT)((gl->w1.rows + 15) / 16))
                              : (UINT)((gl->w1.rows + 63) / 64), 1, 1);
            UavBarrier(g->list, g->hb.res);
        } else {
            DispatchGemvEx(g, &gl->w1, &g->xb, &g->hb, 0, 0);
            DispatchGemvEx(g, &gl->w3, &g->xb, &g->hb2, 0, 0);
            ID3D12Resource* ffn_res[2] = { g->hb.res, g->hb2.res };
            UavBarrierBatch(g->list, ffn_res, 2);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)c->d_ff; rc.p1 = (uint32_t)use_silu;
            g->list->SetPipelineState(g->pso_ffn_act);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->hb2.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->hb.va);
            g->list->Dispatch((UINT)((c->d_ff + 63) / 64), 1, 1);
            UavBarrier(g->list, g->hb.res);
        }
        DispatchGemv(g, &gl->w2, &g->hb, &g->x, 1);
    }
    {
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->d_model; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->x.va);
        g->list->SetComputeRootShaderResourceView(2, g->rms_final.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->xb.va);
        g->list->Dispatch(1, 1, 1);
        UavBarrier(g->list, g->xb.res);
    }
    g->list->CopyBufferRegion(g->rb_xb, 0, g->xb.res, 0, (UINT64)c->d_model * 4ull);
    g->list->Close();
    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists1[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists1);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 5000);
    }
    sil_d3d12_gpu_end();

    size_t xb_pad = (size_t)((g->m->lm_head.padded_cols > c->d_model) ? g->m->lm_head.padded_cols : c->d_model);
    float* xb_host = (float*)calloc(xb_pad, sizeof(float));
    void* xbp = nullptr;
    if (xb_host && SUCCEEDED(g->rb_xb->Map(0, nullptr, &xbp)) && xbp) {
        memcpy(xb_host, xbp, (size_t)c->d_model * sizeof(float));
        D3D12_RANGE empty = { 0, 0 };
        g->rb_xb->Unmap(0, &empty);
    } else {
        free(xb_host);
        return d3d12_forward_token(g, token, pos, out_logits);
    }

    /* Phase 2: Launch GPU lm_head[0..split-1] asynchronously while Jaguar computes [split..V-1] */
    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);
    {
        GpuMatrix lm_gpu = g->lm_head;
        lm_gpu.rows = split;
        DispatchGemv(g, &lm_gpu, &g->xb, &g->logits, 0);
        RootConsts rc = {};
        rc.p0 = (uint32_t)split;
        g->list->SetPipelineState(g->pso_argmax);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->logits.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->out_tok.va);
        g->list->Dispatch(1, 1, 1);
        UavBarrier(g->list, g->out_tok.res);
        g->list->CopyBufferRegion(g->rb_tok, 0, g->out_tok.res, 0, 8);
        if (out_logits) g->list->CopyBufferRegion(g->rb_logits, 0, g->logits.res, 0, (UINT64)split * 4ull);
    }
    g->list->Close();
    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists2[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists2);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);

    int nth = (cpu_threads >= 1 && cpu_threads <= 6) ? cpu_threads : 4;
    HybLmTask tasks[6] = {};
    SilThread ths[6] = {};
    for (int t = 0; t < nth; t++) {
        tasks[t].lm = &g->m->lm_head;
        tasks[t].xb = xb_host;
        tasks[t].r0 = split;
        tasks[t].r1 = c->vocab_size;
        tasks[t].out_logits = out_logits;
        tasks[t].tid = t;
        tasks[t].nthreads = nth;
        if (t > 0) ths[t] = sil_thread_create(hyb_lm_worker, &tasks[t]);
    }
    hyb_lm_worker(&tasks[0]);
    for (int t = 1; t < nth; t++) sil_thread_join(ths[t]);
    free(xb_host);

    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 5000);
    }
    sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(g->m));
#endif

    int32_t gpu_tok = 0;
    float gpu_val = -1e30f;
    void* tp = nullptr;
    if (SUCCEEDED(g->rb_tok->Map(0, nullptr, &tp)) && tp) {
        gpu_tok = ((const int32_t*)tp)[0];
        gpu_val = ((const float*)tp)[1];
        D3D12_RANGE empty = { 0, 0 };
        g->rb_tok->Unmap(0, &empty);
    }
    if (out_logits) {
        void* lp = nullptr;
        if (SUCCEEDED(g->rb_logits->Map(0, nullptr, &lp)) && lp) {
            memcpy(out_logits, lp, (size_t)split * sizeof(float));
            D3D12_RANGE empty = { 0, 0 };
            g->rb_logits->Unmap(0, &empty);
        }
    }

    int32_t best_tok = gpu_tok;
    float best_val = gpu_val;
    for (int t = 0; t < nth; t++) {
        if (tasks[t].best_val > best_val) {
            best_val = tasks[t].best_val;
            best_tok = tasks[t].best_idx;
        }
    }
    return best_tok;
}

int d3d12_decode_burst(SilD3d12State* g, int32_t start_tok, int32_t start_pos, int n_steps, int32_t* out_toks) {
    if (!g || !g->m || n_steps <= 0 || !out_toks) return 0;
    const SilConfig* c = &g->m->cfg;
    if (start_tok < 0 || start_tok >= c->vocab_size) start_tok = 0;

    if (g->token_emb_cpu_fallback) {
        int32_t cur = start_tok;
        for (int s = 0; s < n_steps; s++) {
            int32_t pos = (start_pos + s) % (c->max_seq_len > 1 ? (c->max_seq_len - 1) : 1);
            cur = d3d12_forward_token(g, cur, pos, nullptr);
            if (cur < 0) return s;
            out_toks[s] = cur;
        }
        return n_steps;
    }

    uint64_t act_bytes = (uint64_t)sil_model_active_bytes(g->m);
    int max_chunk = (act_bytes <= 120ull * 1024 * 1024) ? 16 :
                    (act_bytes <= 260ull * 1024 * 1024) ? 8 :
                    (act_bytes <= 550ull * 1024 * 1024) ? 4 :
                    (act_bytes <= 950ull * 1024 * 1024) ? 2 : 1;

    int done = 0;
    int32_t cur_tok = start_tok;
    while (done < n_steps) {
        int chunk = n_steps - done;
        if (chunk > max_chunk) chunk = max_chunk;

        g->alloc->Reset();
        g->list->Reset(g->alloc, nullptr);
        g->list->SetComputeRootSignature(g->rs);

        for (int s = 0; s < chunk; s++) {
            int32_t pos = (start_pos + done + s) % (c->max_seq_len > 1 ? (c->max_seq_len - 1) : 1);
            RecordForwardStep(g, (s == 0) ? cur_tok : 0, (s > 0) ? 1 : 0, pos);
            g->list->CopyBufferRegion(g->rb_burst, (UINT64)s * 4ull, g->out_tok.res, 0, 4);
        }
        g->list->Close();

        sil_d3d12_gpu_begin();
        ID3D12CommandList* lists[] = { g->list };
        g->queue->ExecuteCommandLists(1, lists);
        g->fence_val++;
        g->queue->Signal(g->fence, g->fence_val);
        if (g->fence->GetCompletedValue() < g->fence_val) {
            g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
            WaitForSingleObject(g->fence_ev, 10000);
        }
        sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
        xbox_telemetry_add_mem_bytes((uint64_t)chunk * (uint64_t)sil_model_active_bytes(g->m));
#endif

        void* p = nullptr;
        if (SUCCEEDED(g->rb_burst->Map(0, nullptr, &p)) && p) {
            const int32_t* rtoks = (const int32_t*)p;
            for (int s = 0; s < chunk; s++) {
                out_toks[done + s] = rtoks[s];
            }
            D3D12_RANGE empty = { 0, 0 };
            g->rb_burst->Unmap(0, &empty);
        }
        cur_tok = out_toks[done + chunk - 1];
        done += chunk;
    }
    return done;
}

int d3d12_prefill_tokens(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!g || !g->m || !tokens || n_tokens <= 0) return (n_tokens == 0) ? 0 : -1;
    if (!EnsurePrefillScratch(g)) {
        for (int i = 0; i < n_tokens; i++) d3d12_forward_token(g, tokens[i], start_pos + i, nullptr);
        return 0;
    }

    const SilConfig* c = &g->m->cfg;
    int32_t q_dim = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int use_silu = (c->arch_flags & SIL_FLAG_SILU) ? 1 : 0;
    UINT64 xs_b = (UINT64)g->px_stride * 4ull;
    UINT64 qs_b = (UINT64)g->pq_stride * 4ull;
    UINT64 ks_b = (UINT64)g->pk_stride * 4ull;
    UINT64 pqkv_b = (UINT64)g->pqkv_stride * 4ull;

    int done = 0;
    while (done < n_tokens) {
        int max_chunk = (g->m->cfg.quant_type == SIL_QUANT_FP32) ? 8 : 16;
        int chunk = n_tokens - done;
        if (chunk > max_chunk) chunk = max_chunk;

        g->alloc->Reset();
        g->list->Reset(g->alloc, nullptr);
        g->list->SetComputeRootSignature(g->rs);

        /* 1. Embed lookup for chunk tokens */
        g->list->SetPipelineState(g->pso_embed);
        D3D12_GPU_VIRTUAL_ADDRESS emb_va = g->token_emb.va;
        if (g->token_emb_cpu_fallback && g->emb_row_up_ptr) {
            float* ep = (float*)g->emb_row_up_ptr;
            for (int t = 0; t < chunk; t++) {
                int32_t tok = tokens[done + t];
                if (tok < 0 || tok >= c->vocab_size) tok = 0;
                memcpy(ep + (size_t)t * (size_t)c->d_model, g->m->token_emb + (size_t)tok * (size_t)c->d_model, (size_t)c->d_model * sizeof(float));
            }
            emb_va = g->emb_row_up->GetGPUVirtualAddress();
        }
        for (int t = 0; t < chunk; t++) {
            int32_t tok = tokens[done + t];
            if (tok < 0 || tok >= c->vocab_size) tok = 0;
            RootConsts rc = {};
            rc.p0 = g->token_emb_cpu_fallback ? (uint32_t)t : (uint32_t)tok;
            rc.p1 = (uint32_t)c->d_model; rc.p2 = 0u; rc.p3 = (uint32_t)c->vocab_size;
            rc.p4 = g->token_emb_cpu_fallback ? 0u : (uint32_t)g->token_emb_fp16;
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, emb_va);
            g->list->SetComputeRootUnorderedAccessView(6, g->px.va + (UINT64)t * xs_b);
            g->list->Dispatch((UINT)((c->d_model + 63) / 64), 1, 1);
        }
        UavBarrier(g->list, g->px.res);

        /* 2. Transformer layers (batched GEMMs across chunk tokens, skipping lm_head & argmax) */
        for (int32_t l = 0; l < c->n_layers; l++) {
            GpuLayer* gl = &g->layers[l];
            RootConsts rc = {};

            /* RMSNorm att */
            rc.p0 = (uint32_t)c->d_model; rc.p1 = g->px_stride; rc.f0 = c->rms_eps;
            g->list->SetPipelineState(g->pso_rmsnorm);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->px.va);
            g->list->SetComputeRootShaderResourceView(2, gl->rms_att.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->pxb.va);
            g->list->Dispatch((UINT)chunk, 1, 1);
            UavBarrier(g->list, g->pxb.res);

            if (gl->has_wqkv) {
                DispatchGemmPrefill(g, &gl->wqkv, &g->pxb, &g->pqkv, 0, (uint32_t)chunk, g->px_stride, g->pqkv_stride, 1);
            } else {
                DispatchGemmPrefill(g, &gl->wq, &g->pxb, &g->pq, 0, (uint32_t)chunk, g->px_stride, g->pq_stride, 0);
                DispatchGemmPrefill(g, &gl->wk, &g->pxb, &g->pk, 0, (uint32_t)chunk, g->px_stride, g->pk_stride, 0);
                DispatchGemmPrefill(g, &gl->wv, &g->pxb, &g->pv, 0, (uint32_t)chunk, g->px_stride, g->pk_stride, 0);
                ID3D12Resource* qkv_res[3] = { g->pq.res, g->pk.res, g->pv.res };
                UavBarrierBatch(g->list, qkv_res, 3);
            }

            /* RoPE + KV cache write */
            g->list->SetPipelineState((g->kv_type == SIL_KV_INT8) ? g->pso_rope_kv_i8 : g->pso_rope_kv);
            if (start_pos + done >= 0 && start_pos + done + chunk <= c->max_seq_len) {
                uint32_t q_str = gl->has_wqkv ? g->pqkv_stride : g->pq_stride;
                uint32_t kv_str = gl->has_wqkv ? g->pqkv_stride : g->pk_stride;
                D3D12_GPU_VIRTUAL_ADDRESS q_base_va = gl->has_wqkv ? g->pqkv.va : g->pq.va;
                D3D12_GPU_VIRTUAL_ADDRESS k_base_va = gl->has_wqkv ? (g->pqkv.va + (UINT64)q_dim * 4ull) : g->pk.va;
                D3D12_GPU_VIRTUAL_ADDRESS v_base_va = gl->has_wqkv ? (k_base_va + (UINT64)kv_dim * 4ull) : g->pv.va;
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)(start_pos + done); rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
                rc.p3 = (uint32_t)c->head_dim;
                rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
                rc.p5 = g->kv_i8_scale_off;
                memcpy(&rc.f0, &q_str, 4);
                memcpy(&rc.f1, &kv_str, 4);
                g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                g->list->SetComputeRootShaderResourceView(1, g->rope_cos.va);
                g->list->SetComputeRootShaderResourceView(2, g->rope_sin.va);
                g->list->SetComputeRootShaderResourceView(3, k_base_va);
                g->list->SetComputeRootShaderResourceView(4, v_base_va);
                g->list->SetComputeRootUnorderedAccessView(6, q_base_va);
                g->list->SetComputeRootUnorderedAccessView(7, g->k_caches[l].va);
                g->list->SetComputeRootUnorderedAccessView(8, g->v_caches[l].va);
                g->list->Dispatch((g->kv_type == SIL_KV_INT8) ? (UINT)c->n_heads : (UINT)((q_dim + 63) / 64), (UINT)chunk, 1);
            } else {
                for (int t = 0; t < chunk; t++) {
                    int32_t pos = start_pos + done + t;
                    if (pos < 0) pos = 0;
                    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;
                    UINT64 q_va = gl->has_wqkv ? (g->pqkv.va + (UINT64)t * pqkv_b) : (g->pq.va + (UINT64)t * qs_b);
                    UINT64 k_va = gl->has_wqkv ? (q_va + (UINT64)q_dim * 4ull) : (g->pk.va + (UINT64)t * ks_b);
                    UINT64 v_va = gl->has_wqkv ? (k_va + (UINT64)kv_dim * 4ull) : (g->pv.va + (UINT64)t * ks_b);
                    memset(&rc, 0, sizeof(rc));
                    rc.p0 = (uint32_t)pos; rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
                    rc.p3 = (uint32_t)c->head_dim;
                    rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
                    rc.p5 = g->kv_i8_scale_off;
                    g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                    g->list->SetComputeRootShaderResourceView(1, g->rope_cos.va);
                    g->list->SetComputeRootShaderResourceView(2, g->rope_sin.va);
                    g->list->SetComputeRootShaderResourceView(3, k_va);
                    g->list->SetComputeRootShaderResourceView(4, v_va);
                    g->list->SetComputeRootUnorderedAccessView(6, q_va);
                    g->list->SetComputeRootUnorderedAccessView(7, g->k_caches[l].va);
                    g->list->SetComputeRootUnorderedAccessView(8, g->v_caches[l].va);
                    g->list->Dispatch((g->kv_type == SIL_KV_INT8) ? (UINT)c->n_heads : (UINT)((q_dim + 63) / 64), 1, 1);
                }
            }
            {
                ID3D12Resource* rope_res[3] = { gl->has_wqkv ? g->pqkv.res : g->pq.res, g->k_caches[l].res, g->v_caches[l].res };
                UavBarrierBatch(g->list, rope_res, 3);
            }

            /* Causal GQA Attention */
            if (start_pos + done >= 0 && start_pos + done + chunk <= 512 && start_pos + done + chunk <= c->max_seq_len) {
                uint32_t q_str = gl->has_wqkv ? g->pqkv_stride : g->pq_stride;
                uint32_t packed = (g->pq_stride << 16u) | (q_str & 0xFFFFu);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)(start_pos + done); rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
                rc.p3 = (uint32_t)c->head_dim;
                rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
                rc.p5 = g->kv_i8_scale_off;
                rc.f0 = 1.0f / sqrtf((float)c->head_dim);
                memcpy(&rc.f1, &packed, 4);
                g->list->SetPipelineState(g->pso_gqa_attn);
                g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                g->list->SetComputeRootShaderResourceView(1, gl->has_wqkv ? g->pqkv.va : g->pq.va);
                g->list->SetComputeRootShaderResourceView(2, g->k_caches[l].va);
                g->list->SetComputeRootShaderResourceView(3, g->v_caches[l].va);
                g->list->SetComputeRootUnorderedAccessView(6, g->pxb2.va);
                g->list->Dispatch((UINT)c->n_heads, (UINT)chunk, 1);
            } else {
                for (int t = 0; t < chunk; t++) {
                    int32_t pos = start_pos + done + t;
                    if (pos < 0) pos = 0;
                    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;
                    UINT64 q_va = gl->has_wqkv ? (g->pqkv.va + (UINT64)t * pqkv_b) : (g->pq.va + (UINT64)t * qs_b);
                    DispatchGqaAttn(g, q_va, l, g->pxb2.va + (UINT64)t * qs_b, g->pxb2.res, pos, 0);
                }
            }
            UavBarrier(g->list, g->pxb2.res);

            DispatchGemmPrefill(g, &gl->wo, &g->pxb2, &g->px, 1, (uint32_t)chunk, g->pq_stride, g->px_stride, 1);

            /* RMSNorm ffn */
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)c->d_model; rc.p1 = g->px_stride; rc.f0 = c->rms_eps;
            g->list->SetPipelineState(g->pso_rmsnorm);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->px.va);
            g->list->SetComputeRootShaderResourceView(2, gl->rms_ffn.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->pxb.va);
            g->list->Dispatch((UINT)chunk, 1, 1);
            UavBarrier(g->list, g->pxb.res);

            if (gl->w1.quant_type == gl->w3.quant_type &&
                ((gl->w1.quant_type == SIL_QUANT_Q4_0 && g->pso_gemm_q4_glu) ||
                 (gl->w1.quant_type == SIL_QUANT_T158 && g->pso_gemm_t158_glu))) {
                DispatchGemmPrefillGlu(g, &gl->w1, &gl->w3, &g->pxb, &g->phb, use_silu, (uint32_t)chunk, g->px_stride, g->phb_stride);
            } else {
                DispatchGemmPrefill(g, &gl->w1, &g->pxb, &g->phb,  0, (uint32_t)chunk, g->px_stride, g->phb_stride, 0);
                DispatchGemmPrefill(g, &gl->w3, &g->pxb, &g->phb2, 0, (uint32_t)chunk, g->px_stride, g->phb_stride, 0);
                {
                    ID3D12Resource* ffn_res[2] = { g->phb.res, g->phb2.res };
                    UavBarrierBatch(g->list, ffn_res, 2);
                }

                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)c->d_ff; rc.p1 = (uint32_t)use_silu; rc.p2 = g->phb_stride;
                g->list->SetPipelineState(g->pso_ffn_act);
                g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                g->list->SetComputeRootShaderResourceView(1, g->phb2.va);
                g->list->SetComputeRootUnorderedAccessView(6, g->phb.va);
                g->list->Dispatch((UINT)((c->d_ff + 63) / 64), (UINT)chunk, 1);
                UavBarrier(g->list, g->phb.res);
            }

            DispatchGemmPrefill(g, &gl->w2, &g->phb, &g->px, 1, (uint32_t)chunk, g->phb_stride, g->px_stride, 1);
        }

        g->list->Close();
        sil_d3d12_gpu_begin();
        ID3D12CommandList* lists[] = { g->list };
        g->queue->ExecuteCommandLists(1, lists);
        g->fence_val++;
        g->queue->Signal(g->fence, g->fence_val);
        if (g->fence->GetCompletedValue() < g->fence_val) {
            g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
            WaitForSingleObject(g->fence_ev, 10000);
        }
        sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
        xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(g->m));
#endif
        done += chunk;
    }
    return 0;
}

static int RecordBatchForward(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!g || !g->m || !tokens || n_tokens <= 0 || n_tokens > 8) return -1;
    if (g->lm_head.quant_type == SIL_QUANT_FP32 && g->lm_head.rows > 65535) return -1;
    if (!EnsureBatchLogitsScratch(g)) return -1;

    const SilConfig* c = &g->m->cfg;
    int32_t q_dim = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int use_silu = (c->arch_flags & SIL_FLAG_SILU) ? 1 : 0;
    UINT64 xs_b = (UINT64)g->px_stride * 4ull;
    UINT64 qs_b = (UINT64)g->pq_stride * 4ull;
    UINT64 ks_b = (UINT64)g->pk_stride * 4ull;
    UINT64 pqkv_b = (UINT64)g->pqkv_stride * 4ull;
    UINT64 ls_b = (UINT64)g->plogits_stride * 4ull;

    g->alloc->Reset();
    g->list->Reset(g->alloc, nullptr);
    g->list->SetComputeRootSignature(g->rs);

    g->list->SetPipelineState(g->pso_embed);
    {
        D3D12_GPU_VIRTUAL_ADDRESS emb_va = g->token_emb.va;
        if (g->token_emb_cpu_fallback && g->emb_row_up_ptr) {
            float* ep = (float*)g->emb_row_up_ptr;
            for (int t = 0; t < n_tokens; t++) {
                int32_t tok = tokens[t];
                if (tok < 0 || tok >= c->vocab_size) tok = 0;
                memcpy(ep + (size_t)t * (size_t)c->d_model, g->m->token_emb + (size_t)tok * (size_t)c->d_model, (size_t)c->d_model * sizeof(float));
            }
            emb_va = g->emb_row_up->GetGPUVirtualAddress();
        }
        for (int t = 0; t < n_tokens; t++) {
            int32_t tok = tokens[t];
            if (tok < 0 || tok >= c->vocab_size) tok = 0;
            RootConsts rc = {};
            rc.p0 = g->token_emb_cpu_fallback ? (uint32_t)t : (uint32_t)tok;
            rc.p1 = (uint32_t)c->d_model; rc.p2 = 0u; rc.p3 = (uint32_t)c->vocab_size;
            rc.p4 = g->token_emb_cpu_fallback ? 0u : (uint32_t)g->token_emb_fp16;
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, emb_va);
            g->list->SetComputeRootUnorderedAccessView(6, g->px.va + (UINT64)t * xs_b);
            g->list->Dispatch((UINT)((c->d_model + 63) / 64), 1, 1);
        }
    }
    UavBarrier(g->list, g->px.res);

    for (int32_t l = 0; l < c->n_layers; l++) {
        GpuLayer* gl = &g->layers[l];
        RootConsts rc = {};

        rc.p0 = (uint32_t)c->d_model; rc.p1 = g->px_stride; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->px.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_att.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->pxb.va);
        g->list->Dispatch((UINT)n_tokens, 1, 1);
        UavBarrier(g->list, g->pxb.res);

        if (gl->has_wqkv) {
            DispatchGemmPrefill(g, &gl->wqkv, &g->pxb, &g->pqkv, 0, (uint32_t)n_tokens, g->px_stride, g->pqkv_stride, 1);
        } else {
            DispatchGemmPrefill(g, &gl->wq, &g->pxb, &g->pq, 0, (uint32_t)n_tokens, g->px_stride, g->pq_stride, 0);
            DispatchGemmPrefill(g, &gl->wk, &g->pxb, &g->pk, 0, (uint32_t)n_tokens, g->px_stride, g->pk_stride, 0);
            DispatchGemmPrefill(g, &gl->wv, &g->pxb, &g->pv, 0, (uint32_t)n_tokens, g->px_stride, g->pk_stride, 0);
            ID3D12Resource* qkv_res[3] = { g->pq.res, g->pk.res, g->pv.res };
            UavBarrierBatch(g->list, qkv_res, 3);
        }

        g->list->SetPipelineState((g->kv_type == SIL_KV_INT8) ? g->pso_rope_kv_i8 : g->pso_rope_kv);
        if (start_pos >= 0 && start_pos + n_tokens <= c->max_seq_len) {
            uint32_t q_str = gl->has_wqkv ? g->pqkv_stride : g->pq_stride;
            uint32_t kv_str = gl->has_wqkv ? g->pqkv_stride : g->pk_stride;
            D3D12_GPU_VIRTUAL_ADDRESS q_base_va = gl->has_wqkv ? g->pqkv.va : g->pq.va;
            D3D12_GPU_VIRTUAL_ADDRESS k_base_va = gl->has_wqkv ? (g->pqkv.va + (UINT64)q_dim * 4ull) : g->pk.va;
            D3D12_GPU_VIRTUAL_ADDRESS v_base_va = gl->has_wqkv ? (k_base_va + (UINT64)kv_dim * 4ull) : g->pv.va;
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)start_pos; rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
            rc.p3 = (uint32_t)c->head_dim;
            rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
            rc.p5 = g->kv_i8_scale_off;
            memcpy(&rc.f0, &q_str, 4);
            memcpy(&rc.f1, &kv_str, 4);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->rope_cos.va);
            g->list->SetComputeRootShaderResourceView(2, g->rope_sin.va);
            g->list->SetComputeRootShaderResourceView(3, k_base_va);
            g->list->SetComputeRootShaderResourceView(4, v_base_va);
            g->list->SetComputeRootUnorderedAccessView(6, q_base_va);
            g->list->SetComputeRootUnorderedAccessView(7, g->k_caches[l].va);
            g->list->SetComputeRootUnorderedAccessView(8, g->v_caches[l].va);
            g->list->Dispatch((g->kv_type == SIL_KV_INT8) ? (UINT)c->n_heads : (UINT)((q_dim + 63) / 64), (UINT)n_tokens, 1);
        } else {
            for (int t = 0; t < n_tokens; t++) {
                int32_t pos = start_pos + t;
                if (pos < 0) pos = 0;
                if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;
                UINT64 q_va = gl->has_wqkv ? (g->pqkv.va + (UINT64)t * pqkv_b) : (g->pq.va + (UINT64)t * qs_b);
                UINT64 k_va = gl->has_wqkv ? (q_va + (UINT64)q_dim * 4ull) : (g->pk.va + (UINT64)t * ks_b);
                UINT64 v_va = gl->has_wqkv ? (k_va + (UINT64)kv_dim * 4ull) : (g->pv.va + (UINT64)t * ks_b);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)pos; rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
                rc.p3 = (uint32_t)c->head_dim;
                rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
                rc.p5 = g->kv_i8_scale_off;
                g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                g->list->SetComputeRootShaderResourceView(1, g->rope_cos.va);
                g->list->SetComputeRootShaderResourceView(2, g->rope_sin.va);
                g->list->SetComputeRootShaderResourceView(3, k_va);
                g->list->SetComputeRootShaderResourceView(4, v_va);
                g->list->SetComputeRootUnorderedAccessView(6, q_va);
                g->list->SetComputeRootUnorderedAccessView(7, g->k_caches[l].va);
                g->list->SetComputeRootUnorderedAccessView(8, g->v_caches[l].va);
                g->list->Dispatch((g->kv_type == SIL_KV_INT8) ? (UINT)c->n_heads : (UINT)((q_dim + 63) / 64), 1, 1);
            }
        }
        {
            ID3D12Resource* rope_res[3] = { gl->has_wqkv ? g->pqkv.res : g->pq.res, g->k_caches[l].res, g->v_caches[l].res };
            UavBarrierBatch(g->list, rope_res, 3);
        }

        if (start_pos >= 0 && start_pos + n_tokens <= 512 && start_pos + n_tokens <= c->max_seq_len) {
            uint32_t q_str = gl->has_wqkv ? g->pqkv_stride : g->pq_stride;
            uint32_t packed = (g->pq_stride << 16u) | (q_str & 0xFFFFu);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)start_pos; rc.p1 = (uint32_t)c->n_heads; rc.p2 = (uint32_t)c->n_kv_heads;
            rc.p3 = (uint32_t)c->head_dim;
            rc.p4 = (g->kv_type == SIL_KV_INT8) ? 2u : ((g->kv_type == SIL_KV_FP16) ? 1u : 0u);
            rc.p5 = g->kv_i8_scale_off;
            rc.f0 = 1.0f / sqrtf((float)c->head_dim);
            memcpy(&rc.f1, &packed, 4);
            g->list->SetPipelineState(g->pso_gqa_attn);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, gl->has_wqkv ? g->pqkv.va : g->pq.va);
            g->list->SetComputeRootShaderResourceView(2, g->k_caches[l].va);
            g->list->SetComputeRootShaderResourceView(3, g->v_caches[l].va);
            g->list->SetComputeRootUnorderedAccessView(6, g->pxb2.va);
            g->list->Dispatch((UINT)c->n_heads, (UINT)n_tokens, 1);
        } else {
            for (int t = 0; t < n_tokens; t++) {
                int32_t pos = start_pos + t;
                if (pos < 0) pos = 0;
                if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;
                UINT64 q_va = gl->has_wqkv ? (g->pqkv.va + (UINT64)t * pqkv_b) : (g->pq.va + (UINT64)t * qs_b);
                DispatchGqaAttn(g, q_va, l, g->pxb2.va + (UINT64)t * qs_b, g->pxb2.res, pos, 0);
            }
        }
        UavBarrier(g->list, g->pxb2.res);

        DispatchGemmPrefill(g, &gl->wo, &g->pxb2, &g->px, 1, (uint32_t)n_tokens, g->pq_stride, g->px_stride, 1);

        memset(&rc, 0, sizeof(rc));
        rc.p0 = (uint32_t)c->d_model; rc.p1 = g->px_stride; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->px.va);
        g->list->SetComputeRootShaderResourceView(2, gl->rms_ffn.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->pxb.va);
        g->list->Dispatch((UINT)n_tokens, 1, 1);
        UavBarrier(g->list, g->pxb.res);

        if (gl->w1.quant_type == gl->w3.quant_type &&
            ((gl->w1.quant_type == SIL_QUANT_Q4_0 && g->pso_gemm_q4_glu) ||
             (gl->w1.quant_type == SIL_QUANT_T158 && g->pso_gemm_t158_glu))) {
            DispatchGemmPrefillGlu(g, &gl->w1, &gl->w3, &g->pxb, &g->phb, use_silu, (uint32_t)n_tokens, g->px_stride, g->phb_stride);
        } else {
            DispatchGemmPrefill(g, &gl->w1, &g->pxb, &g->phb,  0, (uint32_t)n_tokens, g->px_stride, g->phb_stride, 0);
            DispatchGemmPrefill(g, &gl->w3, &g->pxb, &g->phb2, 0, (uint32_t)n_tokens, g->px_stride, g->phb_stride, 0);
            {
                ID3D12Resource* ffn_res[2] = { g->phb.res, g->phb2.res };
                UavBarrierBatch(g->list, ffn_res, 2);
            }

            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)c->d_ff; rc.p1 = (uint32_t)use_silu; rc.p2 = g->phb_stride;
            g->list->SetPipelineState(g->pso_ffn_act);
            g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            g->list->SetComputeRootShaderResourceView(1, g->phb2.va);
            g->list->SetComputeRootUnorderedAccessView(6, g->phb.va);
            g->list->Dispatch((UINT)((c->d_ff + 63) / 64), (UINT)n_tokens, 1);
            UavBarrier(g->list, g->phb.res);
        }

        DispatchGemmPrefill(g, &gl->w2, &g->phb, &g->px, 1, (uint32_t)n_tokens, g->phb_stride, g->px_stride, 1);
    }

    /* Final RMSNorm across n_tokens */
    {
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->d_model; rc.p1 = g->px_stride; rc.f0 = c->rms_eps;
        g->list->SetPipelineState(g->pso_rmsnorm);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        g->list->SetComputeRootShaderResourceView(1, g->px.va);
        g->list->SetComputeRootShaderResourceView(2, g->rms_final.va);
        g->list->SetComputeRootUnorderedAccessView(6, g->pxb.va);
        g->list->Dispatch((UINT)n_tokens, 1, 1);
        UavBarrier(g->list, g->pxb.res);
    }

    /* Batched lm_head -> plogits */
    DispatchGemmPrefill(g, &g->lm_head, &g->pxb, &g->plogits, 0, (uint32_t)n_tokens, g->px_stride, g->plogits_stride, 1);

    if (c->arch_flags & SIL_FLAG_SOFTCAP) {
        RootConsts rc = {};
        rc.p0 = (uint32_t)c->vocab_size;
        rc.f0 = 30.0f;
        g->list->SetPipelineState(g->pso_softcap);
        g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        for (int t = 0; t < n_tokens; t++) {
            g->list->SetComputeRootUnorderedAccessView(6, g->plogits.va + (UINT64)t * ls_b);
            g->list->Dispatch((UINT)((c->vocab_size + 63) / 64), 1, 1);
        }
        UavBarrier(g->list, g->plogits.res);
    }
    return 0;
}

int d3d12_forward_batch_tokens_submit(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (RecordBatchForward(g, tokens, n_tokens, start_pos) != 0) return -1;
    UINT64 ls_b = (UINT64)g->plogits_stride * 4ull;
    g->list->CopyBufferRegion(g->rb_batch_logits, 0, g->plogits.res, 0, (UINT64)n_tokens * ls_b);
    g->list->Close();

    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    return 0;
}

int d3d12_forward_batch_tokens_argmax_submit(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (RecordBatchForward(g, tokens, n_tokens, start_pos) != 0) return -1;
    RootConsts rc = {};
    rc.p0 = (uint32_t)g->m->cfg.vocab_size;
    rc.p1 = g->plogits_stride;
    g->list->SetPipelineState(g->pso_argmax);
    g->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    g->list->SetComputeRootShaderResourceView(1, g->plogits.va);
    g->list->SetComputeRootUnorderedAccessView(6, g->out_tok.va);
    g->list->Dispatch((UINT)n_tokens, 1, 1);
    UavBarrier(g->list, g->out_tok.res);
    g->list->CopyBufferRegion(g->rb_burst, 0, g->out_tok.res, 0, (UINT64)n_tokens * 4ull);
    g->list->Close();

    sil_d3d12_gpu_begin();
    ID3D12CommandList* lists[] = { g->list };
    g->queue->ExecuteCommandLists(1, lists);
    g->fence_val++;
    g->queue->Signal(g->fence, g->fence_val);
    return 0;
}

int d3d12_forward_batch_tokens_argmax_wait(SilD3d12State* g, int n_tokens, int32_t* out_toks) {
    if (!g || !g->m || n_tokens <= 0 || n_tokens > 8) return -1;
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 10000);
    }
    sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(g->m));
#endif
    if (out_toks && g->rb_burst) {
        void* p = nullptr;
        if (SUCCEEDED(g->rb_burst->Map(0, nullptr, &p)) && p) {
            memcpy(out_toks, p, (size_t)n_tokens * sizeof(int32_t));
            D3D12_RANGE empty = { 0, 0 };
            g->rb_burst->Unmap(0, &empty);
        }
    }
    return 0;
}

int d3d12_forward_batch_tokens_argmax(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos, int32_t* out_toks) {
    if (!g || !g->m || !tokens || n_tokens <= 0) return (n_tokens == 0) ? 0 : -1;
    int done = 0;
    while (done < n_tokens) {
        int max_chunk = 8;
        int chunk = n_tokens - done;
        if (chunk > max_chunk) chunk = max_chunk;
        if (d3d12_forward_batch_tokens_argmax_submit(g, tokens + done, chunk, start_pos + done) != 0) {
            for (int t = 0; t < chunk; t++) {
                int32_t tok = d3d12_forward_token(g, tokens[done + t], start_pos + done + t, nullptr);
                if (out_toks) out_toks[done + t] = tok;
            }
        } else {
            d3d12_forward_batch_tokens_argmax_wait(g, chunk, out_toks ? (out_toks + done) : nullptr);
        }
        done += chunk;
    }
    return 0;
}

int d3d12_forward_batch_tokens_wait(SilD3d12State* g, int n_tokens, float* out_logits) {
    if (!g || !g->m || n_tokens <= 0 || n_tokens > 8) return -1;
    if (g->fence->GetCompletedValue() < g->fence_val) {
        g->fence->SetEventOnCompletion(g->fence_val, g->fence_ev);
        WaitForSingleObject(g->fence_ev, 10000);
    }
    sil_d3d12_gpu_end();
#if defined(SIL_XBOX_UWP)
    xbox_telemetry_add_mem_bytes((uint64_t)sil_model_active_bytes(g->m));
#endif
    if (out_logits && g->rb_batch_logits) {
        void* lp = nullptr;
        if (SUCCEEDED(g->rb_batch_logits->Map(0, nullptr, &lp)) && lp) {
            const float* src = (const float*)lp;
            int32_t V = g->m->cfg.vocab_size;
            for (int t = 0; t < n_tokens; t++) {
                memcpy(out_logits + (size_t)t * (size_t)V,
                       src + (size_t)t * (size_t)g->plogits_stride,
                       (size_t)V * sizeof(float));
            }
            D3D12_RANGE empty = { 0, 0 };
            g->rb_batch_logits->Unmap(0, &empty);
        }
    }
    return 0;
}

int d3d12_forward_batch_tokens(SilD3d12State* g, const int32_t* tokens, int n_tokens, int32_t start_pos, float* out_logits) {
    if (!g || !g->m || !tokens || n_tokens <= 0) return (n_tokens == 0) ? 0 : -1;
    int32_t V = g->m->cfg.vocab_size;
    int done = 0;
    while (done < n_tokens) {
        int max_chunk = 8;
        int chunk = n_tokens - done;
        if (chunk > max_chunk) chunk = max_chunk;
        if (d3d12_forward_batch_tokens_submit(g, tokens + done, chunk, start_pos + done) != 0) {
            for (int t = 0; t < chunk; t++) {
                d3d12_forward_token(g, tokens[done + t], start_pos + done + t,
                                    out_logits ? (out_logits + (size_t)(done + t) * (size_t)V) : nullptr);
            }
        } else {
            d3d12_forward_batch_tokens_wait(g, chunk, out_logits ? (out_logits + (size_t)done * (size_t)V) : nullptr);
        }
        done += chunk;
    }
    return 0;
}

const char* d3d12_device_name(const SilD3d12State* g) {
    return g ? g->dev_name : "D3D12";
}
