#include "backends/d3d12/d3d12_engine.h"
#include "core/platform.h"
#if defined(SIL_XBOX_UWP)
#include "ui/xbox_uwp/xbox_runner.h"
#endif
#if SIL_HAVE_JAGUAR
#include "backends/cpu/cpu_jaguar.h"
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

#if SIL_HAVE_X86_AVX1
#include <immintrin.h>
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Defined in d3d12_engine.cpp via InterlockedAdd64; we can also record training QPC via a small helper or reuse */
extern "C" void sil_d3d12_read_gpu_qpc(int64_t* out_qpc, int64_t* out_freq);

template <typename T>
static void SafeRelT(T*& p) {
    if (p) { p->Release(); p = nullptr; }
}

struct TrainBuf {
    ID3D12Resource* res = nullptr;
    uint64_t        bytes = 0;
    D3D12_GPU_VIRTUAL_ADDRESS va = 0;
    void*           cpu_ptr = nullptr;
};

struct TrainRC {
    uint32_t p0, p1, p2, p3, p4, p5;
    float    f0, f1;
};

struct D3d12TrainCtx {
    ID3D12Device*              dev = nullptr;
    ID3D12CommandQueue*        queue = nullptr;
    ID3D12CommandAllocator*    alloc = nullptr;
    ID3D12GraphicsCommandList* list = nullptr;
    ID3D12RootSignature*       rs = nullptr;
    ID3D12Fence*               fence = nullptr;
    UINT64                     fence_val = 0;
    HANDLE                     fence_ev = nullptr;
    bool                       uma = false;
    bool                       cache_coherent_uma = false;
    char                       dev_name[128] = {0};

    ID3D12PipelineState* pso_sgemm_nn = nullptr;
    ID3D12PipelineState* pso_sgemm_nt = nullptr;
    ID3D12PipelineState* pso_sgemm_tn = nullptr;
    ID3D12PipelineState* pso_sgemm_nn_128 = nullptr;
    ID3D12PipelineState* pso_sgemm_nt_128 = nullptr;
    ID3D12PipelineState* pso_sgemm_tn_128 = nullptr;
    ID3D12PipelineState* pso_sgemm_nn_128x64 = nullptr;
    ID3D12PipelineState* pso_sgemm_nt_128x64 = nullptr;
    ID3D12PipelineState* pso_sgemm_tn_128x64 = nullptr;
    ID3D12PipelineState* pso_ste_t158 = nullptr;
    ID3D12PipelineState* pso_emb_fwd = nullptr;
    ID3D12PipelineState* pso_emb_bwd = nullptr;
    ID3D12PipelineState* pso_rms_fwd = nullptr;
    ID3D12PipelineState* pso_rms_dx = nullptr;
    ID3D12PipelineState* pso_rms_dw = nullptr;
    ID3D12PipelineState* pso_rope = nullptr;
    ID3D12PipelineState* pso_attn_fwd = nullptr;
    ID3D12PipelineState* pso_attn_dq = nullptr;
    ID3D12PipelineState* pso_attn_dkv = nullptr;
    ID3D12PipelineState* pso_attn_fwd_64 = nullptr;
    ID3D12PipelineState* pso_attn_dq_64 = nullptr;
    ID3D12PipelineState* pso_attn_dkv_64 = nullptr;
    ID3D12PipelineState* pso_attn_fwd_tile64 = nullptr;
    ID3D12PipelineState* pso_attn_dq_tile64 = nullptr;
    ID3D12PipelineState* pso_attn_dkv_tile64 = nullptr;
    ID3D12PipelineState* pso_attn_fwd_tile32 = nullptr;
    ID3D12PipelineState* pso_attn_dq_tile32 = nullptr;
    ID3D12PipelineState* pso_attn_dkv_tile32 = nullptr;
    ID3D12PipelineState* pso_glu_fwd = nullptr;
    ID3D12PipelineState* pso_glu_bwd = nullptr;
    ID3D12PipelineState* pso_vec_add = nullptr;
    ID3D12PipelineState* pso_zero = nullptr;
    ID3D12PipelineState* pso_ce = nullptr;
    ID3D12PipelineState* pso_adamw = nullptr;
    ID3D12PipelineState* pso_muon_prep = nullptr;
    ID3D12PipelineState* pso_muon_frob_part = nullptr;
    ID3D12PipelineState* pso_muon_frob_inv = nullptr;
    ID3D12PipelineState* pso_muon_scale = nullptr;
    ID3D12PipelineState* pso_muon_axpby = nullptr;
    ID3D12PipelineState* pso_muon_apply = nullptr;
    ID3D12QueryHeap*     ts_heap = nullptr;
    ID3D12Resource*      ts_rb = nullptr;
    UINT64               ts_freq = 0;
    struct ProfSpan { uint16_t s, e, cat; };
    ProfSpan             prof_spans[512] = {};
    int                  prof_n_spans = 0;
    uint32_t             prof_slot = 0;
    bool                 prof_active = false;
    double               prof_ms[7] = {};
    bool                 device_removed = false;
};

static char* ReadTrainHlsl(const char* kernel_dir, size_t* out_len) {
    return sil_d3d12_read_hlsl(kernel_dir, "gcn1_train.hlsl", out_len);
}

typedef HRESULT (WINAPI *PFN_ShaleD3D12CreateDeviceT)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
typedef HRESULT (WINAPI *PFN_ShaleD3D12SerializeRootSigT)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
typedef HRESULT (WINAPI *PFN_ShaleD3DCompileT)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);

static bool CreateTrainPSOFromBC(ID3D12Device* dev, ID3D12RootSignature* rs,
                                 const uint8_t* bc, size_t sz, ID3D12PipelineState** out) {
    if (!bc || sz == 0) return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rs;
    d.CS.pShaderBytecode = bc;
    d.CS.BytecodeLength = sz;
    return SUCCEEDED(dev->CreateComputePipelineState(&d, __uuidof(ID3D12PipelineState), (void**)out));
}

static bool AllocTrainBuf(D3d12TrainCtx* c, uint64_t bytes, TrainBuf* out) {
    if (bytes < 64) bytes = 64;
    bytes = (bytes + 255ull) & ~255ull;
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
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(c->dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON,
                                               nullptr, __uuidof(ID3D12Resource), (void**)&out->res))) {
        return false;
    }
    out->bytes = bytes;
    out->va = out->res->GetGPUVirtualAddress();
    return true;
}

static void FreeTrainBuf(TrainBuf* b) {
    if (b->res && b->cpu_ptr) {
        b->res->Unmap(0, nullptr);
        b->cpu_ptr = nullptr;
    }
    SafeRelT(b->res);
    b->bytes = 0;
    b->va = 0;
}

static bool AllocSharedTrainBuf(D3d12TrainCtx* c, uint64_t bytes, TrainBuf* out) {
    if (bytes < 64) bytes = 64;
    bytes = (bytes + 255ull) & ~255ull;
    if (c->uma) {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_CUSTOM;
        hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        hp.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes;
        rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (SUCCEEDED(c->dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON,
                                                      nullptr, __uuidof(ID3D12Resource), (void**)&out->res))) {
            void* mp = nullptr;
            if (SUCCEEDED(out->res->Map(0, nullptr, &mp)) && mp) {
                out->bytes = bytes;
                out->va = out->res->GetGPUVirtualAddress();
                out->cpu_ptr = mp;
                return true;
            }
            SafeRelT(out->res);
        }
    }
    out->cpu_ptr = nullptr;
    return AllocTrainBuf(c, bytes, out);
}

static void SyncSubmit(D3d12TrainCtx* c) {
    if (c->device_removed) return;
    if (c->fence->GetCompletedValue() == UINT64_MAX) {
        c->device_removed = true;
        printf("[D3D12-TRAIN] GPU device already removed (reason=0x%08X)\n",
               (unsigned)c->dev->GetDeviceRemovedReason());
        fflush(stdout);
        return;
    }
    if (c->prof_active && c->prof_n_spans > 0 && c->ts_heap && c->ts_rb && c->prof_slot > 0) {
        c->list->ResolveQueryData(c->ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, c->prof_slot, c->ts_rb, 0);
    }
    c->list->Close();
    ID3D12CommandList* lists[] = { c->list };
    sil_d3d12_gpu_begin();
    c->queue->ExecuteCommandLists(1, lists);
    c->fence_val++;
    c->queue->Signal(c->fence, c->fence_val);
    UINT64 done = c->fence->GetCompletedValue();
    if (done == UINT64_MAX) {
        c->device_removed = true;
        printf("[D3D12-TRAIN] GPU device lost during submit (reason=0x%08X)\n",
               (unsigned)c->dev->GetDeviceRemovedReason());
        fflush(stdout);
        sil_d3d12_gpu_end();
        return;
    }
    if (done < c->fence_val) {
        c->fence->SetEventOnCompletion(c->fence_val, c->fence_ev);
        DWORD wr = WaitForSingleObject(c->fence_ev, 10000);
        if (wr == WAIT_TIMEOUT || c->fence->GetCompletedValue() == UINT64_MAX) {
            c->device_removed = true;
            printf("[D3D12-TRAIN] GPU wait failed/removed (wr=%lu, reason=0x%08X)\n",
                   (unsigned long)wr, (unsigned)c->dev->GetDeviceRemovedReason());
            fflush(stdout);
        }
    }
    sil_d3d12_gpu_end();
    if (!c->device_removed && c->prof_active && c->prof_n_spans > 0 && c->ts_rb && c->ts_freq > 0) {
        void* p = nullptr;
        D3D12_RANGE rng = { 0, (SIZE_T)c->prof_slot * sizeof(UINT64) };
        if (SUCCEEDED(c->ts_rb->Map(0, &rng, &p)) && p) {
            const UINT64* ts = (const UINT64*)p;
            for (int i = 0; i < c->prof_n_spans; i++) {
                UINT64 t0 = ts[c->prof_spans[i].s];
                UINT64 t1 = ts[c->prof_spans[i].e];
                if (t1 >= t0) c->prof_ms[c->prof_spans[i].cat] += (double)(t1 - t0) * 1000.0 / (double)c->ts_freq;
            }
            D3D12_RANGE empty = { 0, 0 };
            c->ts_rb->Unmap(0, &empty);
        }
        c->prof_n_spans = 0;
        c->prof_slot = 0;
    }
}

static bool UploadTrainBytes(D3d12TrainCtx* c, const void* src, uint64_t bytes, TrainBuf* dst) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* up = nullptr;
    if (FAILED(c->dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                               nullptr, __uuidof(ID3D12Resource), (void**)&up))) return false;
    void* p = nullptr;
    up->Map(0, nullptr, &p);
    memcpy(p, src, (size_t)bytes);
    up->Unmap(0, nullptr);

    c->alloc->Reset();
    c->list->Reset(c->alloc, nullptr);
    c->list->CopyBufferRegion(dst->res, 0, up, 0, bytes);
    SyncSubmit(c);
    up->Release();
    return true;
}

static bool ReadbackTrainBytes(D3d12TrainCtx* c, const TrainBuf* src, uint64_t bytes, void* dst) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* rb = nullptr;
    if (FAILED(c->dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST,
                                               nullptr, __uuidof(ID3D12Resource), (void**)&rb))) return false;

    c->alloc->Reset();
    c->list->Reset(c->alloc, nullptr);
    c->list->CopyBufferRegion(rb, 0, src->res, 0, bytes);
    SyncSubmit(c);

    void* p = nullptr;
    rb->Map(0, nullptr, &p);
    memcpy(dst, p, (size_t)bytes);
    D3D12_RANGE empty = { 0, 0 };
    rb->Unmap(0, &empty);
    rb->Release();
    return true;
}

static ID3D12Resource* AllocStageBuf(D3d12TrainCtx* c, uint64_t bytes, D3D12_HEAP_TYPE htype, D3D12_RESOURCE_STATES st) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = htype;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* res = nullptr;
    if (FAILED(c->dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st,
                                               nullptr, __uuidof(ID3D12Resource), (void**)&res))) return nullptr;
    return res;
}

static void UploadStageSync(D3d12TrainCtx* c, ID3D12Resource* stage, const void* src, uint64_t bytes, const TrainBuf* dst) {
    if (dst->cpu_ptr) {
        memcpy(dst->cpu_ptr, src, (size_t)bytes);
        return;
    }
    void* p = nullptr;
    if (SUCCEEDED(stage->Map(0, nullptr, &p)) && p) {
        memcpy(p, src, (size_t)bytes);
        stage->Unmap(0, nullptr);
    }
    c->alloc->Reset();
    c->list->Reset(c->alloc, nullptr);
    c->list->CopyBufferRegion(dst->res, 0, stage, 0, bytes);
    SyncSubmit(c);
}

static void ReadbackStageSync(D3d12TrainCtx* c, ID3D12Resource* stage, const TrainBuf* src, uint64_t bytes, void* dst) {
    if (src->cpu_ptr) {
        memcpy(dst, src->cpu_ptr, (size_t)bytes);
        return;
    }
    c->alloc->Reset();
    c->list->Reset(c->alloc, nullptr);
    c->list->CopyBufferRegion(stage, 0, src->res, 0, bytes);
    SyncSubmit(c);
    void* p = nullptr;
    if (SUCCEEDED(stage->Map(0, nullptr, &p)) && p) {
        memcpy(dst, p, (size_t)bytes);
        D3D12_RANGE empty = { 0, 0 };
        stage->Unmap(0, &empty);
    }
}

static void TUavBarrier(D3d12TrainCtx* c, ID3D12Resource* r) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = r;
    c->list->ResourceBarrier(1, &b);
}

static void TUavBarrierBatch(D3d12TrainCtx* c, ID3D12Resource* const* res, UINT count) {
    D3D12_RESOURCE_BARRIER b[8] = {};
    UINT n = (count > 8u) ? 8u : count;
    for (UINT i = 0; i < n; i++) {
        b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b[i].UAV.pResource = res[i];
    }
    if (n > 0) c->list->ResourceBarrier(n, b);
}

static volatile LONG   g_hyb_ga_gpu = 0;
static volatile LONG   g_hyb_ga_cpu = 0;
static volatile LONG   g_hyb_gpu_ms_x10 = 0;
static volatile LONG   g_hyb_cpu_ms_x10 = 0;
static volatile LONG   g_val_loss_bits = 0;
static volatile LONG   g_val_ppl_bits = 0;
static volatile LONG   g_val_best_bits = 0;

static void SetValStats(float vloss, float vppl, float vbest) {
    LONG b0 = 0, b1 = 0, b2 = 0;
    memcpy(&b0, &vloss, 4); memcpy(&b1, &vppl, 4); memcpy(&b2, &vbest, 4);
    InterlockedExchange(&g_val_loss_bits, b0);
    InterlockedExchange(&g_val_ppl_bits, b1);
    InterlockedExchange(&g_val_best_bits, b2);
}

extern "C" void sil_d3d12_read_val_stats(float* out_val_loss, float* out_val_ppl, float* out_best_val) {
    LONG b0 = InterlockedCompareExchange(&g_val_loss_bits, 0, 0);
    LONG b1 = InterlockedCompareExchange(&g_val_ppl_bits, 0, 0);
    LONG b2 = InterlockedCompareExchange(&g_val_best_bits, 0, 0);
    if (out_val_loss) memcpy(out_val_loss, &b0, 4);
    if (out_val_ppl)  memcpy(out_val_ppl, &b1, 4);
    if (out_best_val) memcpy(out_best_val, &b2, 4);
}

static int ProfBegin(D3d12TrainCtx* c, int cat) {
    if (!c->prof_active || !c->ts_heap || c->prof_n_spans >= 512 || c->prof_slot + 2u > 2048u) return -1;
    int idx = c->prof_n_spans++;
    uint16_t s = (uint16_t)c->prof_slot++;
    c->prof_spans[idx].s = s;
    c->prof_spans[idx].e = s;
    c->prof_spans[idx].cat = (uint16_t)cat;
    c->list->EndQuery(c->ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, s);
    return idx;
}

static void ProfEnd(D3d12TrainCtx* c, int idx) {
    if (idx < 0 || !c->prof_active || !c->ts_heap || c->prof_slot >= 2048u) return;
    uint16_t e = (uint16_t)c->prof_slot++;
    c->prof_spans[idx].e = e;
    c->list->EndQuery(c->ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, e);
}

extern "C" void sil_d3d12_read_hybrid_stats(int* out_ga_gpu, int* out_ga_cpu, double* out_gpu_ms, double* out_cpu_ms) {
    if (out_ga_gpu) *out_ga_gpu = (int)InterlockedCompareExchange(&g_hyb_ga_gpu, 0, 0);
    if (out_ga_cpu) *out_ga_cpu = (int)InterlockedCompareExchange(&g_hyb_ga_cpu, 0, 0);
    if (out_gpu_ms) *out_gpu_ms = (double)InterlockedCompareExchange(&g_hyb_gpu_ms_x10, 0, 0) * 0.1;
    if (out_cpu_ms) *out_cpu_ms = (double)InterlockedCompareExchange(&g_hyb_cpu_ms_x10, 0, 0) * 0.1;
}

static void FreeTrainCtx(D3d12TrainCtx* c);

static D3d12TrainCtx* CreateTrainCtx(const char* kernel_dir) {
    IDXGIFactory4* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&fac))) {
        printf("[D3D12-TRAIN] CreateDXGIFactory1 failed\n"); fflush(stdout);
        return nullptr;
    }
    IDXGIAdapter1* best_ad = nullptr;
    char dev_name[128] = "D3D12";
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
    if (!best_ad) {
        printf("[D3D12-TRAIN] No hardware DXGI adapter found\n"); fflush(stdout);
        return nullptr;
    }

    double t_dev0 = sil_now_sec();
    auto fn_create = (PFN_ShaleD3D12CreateDeviceT)sil_d3d12_get_create_device_fn();
    ID3D12Device* dev = nullptr;
    HRESULT hr = fn_create ? fn_create(best_ad, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), (void**)&dev) : E_FAIL;
    double create_ms = (sil_now_sec() - t_dev0) * 1000.0;
    best_ad->Release();
    if (FAILED(hr) || !dev) {
        printf("[D3D12-TRAIN] D3D12CreateDevice failed (hr=0x%08X, %.0fms)\n", (unsigned)hr, create_ms); fflush(stdout);
        return nullptr;
    }

    D3d12TrainCtx* c = (D3d12TrainCtx*)calloc(1, sizeof(D3d12TrainCtx));
    c->dev = dev;
    snprintf(c->dev_name, sizeof(c->dev_name), "%s", dev_name);
    {
        D3D12_FEATURE_DATA_ARCHITECTURE arch = {};
        if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof(arch)))) {
            c->uma = arch.UMA ? true : false;
            c->cache_coherent_uma = arch.CacheCoherentUMA ? true : false;
        }
    }

    double t_q0 = sil_now_sec();
    D3D12_COMMAND_LIST_TYPE qtype = D3D12_COMMAND_LIST_TYPE_DIRECT;
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = qtype;
    if (FAILED(dev->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void**)&c->queue)) ||
        FAILED(dev->CreateCommandAllocator(qtype, __uuidof(ID3D12CommandAllocator), (void**)&c->alloc)) ||
        FAILED(dev->CreateCommandList(0, qtype, c->alloc, nullptr, __uuidof(ID3D12GraphicsCommandList), (void**)&c->list))) {
        SafeRelT(c->list); SafeRelT(c->alloc); SafeRelT(c->queue);
        qtype = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        qd.Type = qtype;
        if (FAILED(dev->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void**)&c->queue)) ||
            FAILED(dev->CreateCommandAllocator(qtype, __uuidof(ID3D12CommandAllocator), (void**)&c->alloc)) ||
            FAILED(dev->CreateCommandList(0, qtype, c->alloc, nullptr, __uuidof(ID3D12GraphicsCommandList), (void**)&c->list))) {
            printf("[D3D12-TRAIN] CreateCommandQueue/Alloc/List failed\n"); fflush(stdout);
            FreeTrainCtx(c);
            return nullptr;
        }
    }
    double queue_ms = (sil_now_sec() - t_q0) * 1000.0;
    HRESULT hr_fence = dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), (void**)&c->fence);
    if (FAILED(hr_fence)) {
        HRESULT rem = dev->GetDeviceRemovedReason();
        printf("[D3D12-TRAIN] CreateFence failed hr=0x%08X removed=0x%08X (create=%.0fms, queue=%.0fms)\n",
               (unsigned)hr_fence, (unsigned)rem, create_ms, queue_ms);
        fflush(stdout);
        FreeTrainCtx(c);
        return nullptr;
    }
    HRESULT rem_init = dev->GetDeviceRemovedReason();
    if (FAILED(rem_init)) {
        printf("[D3D12-TRAIN] Device removed during init (reason=0x%08X, create=%.0fms, queue=%.0fms)\n",
               (unsigned)rem_init, create_ms, queue_ms);
        fflush(stdout);
        FreeTrainCtx(c);
        return nullptr;
    }
    printf("[D3D12-TRAIN] D3D12 %s queue ready (create=%.0fms, queue=%.0fms)\n",
           (qtype == D3D12_COMMAND_LIST_TYPE_DIRECT) ? "DIRECT" : "COMPUTE", create_ms, queue_ms);
    fflush(stdout);
    c->list->Close();
    c->fence_ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);

    /* Root Signature: [0]=8 constants, [1..4]=SRV(t0..t3), [5..8]=UAV(u0..u3) */
    D3D12_ROOT_PARAMETER params[9] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = 8;
    for (int i = 0; i < 4; i++) {
        params[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1 + i].Descriptor.ShaderRegister = (UINT)i;
    }
    for (int i = 0; i < 4; i++) {
        params[5 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[5 + i].Descriptor.ShaderRegister = (UINT)i;
    }
    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 9;
    rsd.pParameters = params;
    ID3DBlob* rsb = nullptr;
    ID3DBlob* rse = nullptr;
    auto fn_ser = (PFN_ShaleD3D12SerializeRootSigT)sil_d3d12_get_serialize_root_sig_fn();
    if (!fn_ser ||
        FAILED(fn_ser(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &rse)) ||
        FAILED(dev->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(),
                                        __uuidof(ID3D12RootSignature), (void**)&c->rs))) {
        printf("[D3D12-TRAIN] CreateRootSignature failed (fn_ser=%p)\n", (void*)fn_ser); fflush(stdout);
        if (rse) rse->Release();
        SafeRelT(rsb);
        FreeTrainCtx(c);
        return nullptr;
    }
    SafeRelT(rse);
    SafeRelT(rsb);

    size_t slen = 0;
    char* src = ReadTrainHlsl(kernel_dir, &slen);
    if (!src) {
        printf("[D3D12-TRAIN] Cannot read gcn1_train.hlsl (kernel_dir=%s)\n", kernel_dir ? kernel_dir : "(null)");
        fflush(stdout);
        FreeTrainCtx(c);
        return nullptr;
    }
    printf("[D3D12-TRAIN] Read gcn1_train.hlsl (%zu bytes), compiling 40 shaders...\n", slen);
    fflush(stdout);
    static const char* const k_train_entries[40] = {
        "sgemm_nn_gcn", "sgemm_nt_gcn", "sgemm_tn_gcn",
        "sgemm_nn_128_gcn", "sgemm_nt_128_gcn", "sgemm_tn_128_gcn",
        "sgemm_nn_128x64_gcn", "sgemm_nt_128x64_gcn", "sgemm_tn_128x64_gcn",
        "quantize_ste_t158_gcn",
        "embed_fwd_gcn", "embed_bwd_gcn", "rmsnorm_fwd_gcn", "rmsnorm_bwd_dx_gcn",
        "rmsnorm_bwd_dw_gcn", "rope_fwd_bwd_gcn", "attn_fwd_gcn", "attn_bwd_dq_gcn",
        "attn_bwd_dkv_gcn", "attn_fwd_64_gcn", "attn_bwd_dq_64_gcn", "attn_bwd_dkv_64_gcn",
        "attn_fwd_tile64_gcn", "attn_bwd_dq_tile64_gcn", "attn_bwd_dkv_tile64_gcn",
        "attn_fwd_tile32_gcn", "attn_bwd_dq_tile32_gcn", "attn_bwd_dkv_tile32_gcn",
        "relu2_glu_fwd_gcn", "relu2_glu_bwd_gcn", "vec_add_gcn",
        "zero_buf_gcn", "cross_entropy_fwd_bwd_gcn", "adamw_step_gcn",
        "muon_nesterov_prep_gcn", "muon_frob_partial_gcn", "muon_frob_inv_gcn",
        "muon_scale_buf_gcn", "muon_axpby_gcn", "muon_apply_gcn"
    };
    const uint8_t* bc_ptrs[40] = {};
    size_t         bc_sizes[40] = {};
    bool ok = sil_d3d12_compile_batch(src, slen, "gcn1_train.hlsl", k_train_entries, 40, bc_ptrs, bc_sizes) != 0;
    free(src);
    if (!ok) {
        printf("[D3D12-TRAIN] sil_d3d12_compile_batch failed\n"); fflush(stdout);
    }
    if (ok) {
        ID3D12PipelineState** psos[40] = {
            &c->pso_sgemm_nn, &c->pso_sgemm_nt, &c->pso_sgemm_tn,
            &c->pso_sgemm_nn_128, &c->pso_sgemm_nt_128, &c->pso_sgemm_tn_128,
            &c->pso_sgemm_nn_128x64, &c->pso_sgemm_nt_128x64, &c->pso_sgemm_tn_128x64,
            &c->pso_ste_t158,
            &c->pso_emb_fwd, &c->pso_emb_bwd, &c->pso_rms_fwd, &c->pso_rms_dx,
            &c->pso_rms_dw, &c->pso_rope, &c->pso_attn_fwd, &c->pso_attn_dq,
            &c->pso_attn_dkv, &c->pso_attn_fwd_64, &c->pso_attn_dq_64, &c->pso_attn_dkv_64,
            &c->pso_attn_fwd_tile64, &c->pso_attn_dq_tile64, &c->pso_attn_dkv_tile64,
            &c->pso_attn_fwd_tile32, &c->pso_attn_dq_tile32, &c->pso_attn_dkv_tile32,
            &c->pso_glu_fwd, &c->pso_glu_bwd, &c->pso_vec_add,
            &c->pso_zero, &c->pso_ce, &c->pso_adamw,
            &c->pso_muon_prep, &c->pso_muon_frob_part, &c->pso_muon_frob_inv,
            &c->pso_muon_scale, &c->pso_muon_axpby, &c->pso_muon_apply
        };
        for (int i = 0; i < 40; i++) {
            if (!CreateTrainPSOFromBC(dev, c->rs, bc_ptrs[i], bc_sizes[i], psos[i])) {
                printf("[D3D12-TRAIN] CreateComputePipelineState failed for %s\n", k_train_entries[i]); fflush(stdout);
                ok = false;
                break;
            }
        }
    }
    if (!ok) {
        FreeTrainCtx(c);
        return nullptr;
    }
    {
        D3D12_QUERY_HEAP_DESC qhd = {};
        qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qhd.Count = 2048;
        if (SUCCEEDED(dev->CreateQueryHeap(&qhd, __uuidof(ID3D12QueryHeap), (void**)&c->ts_heap)) &&
            SUCCEEDED(c->queue->GetTimestampFrequency(&c->ts_freq)) && c->ts_freq > 0) {
            c->ts_rb = AllocStageBuf(c, 2048ull * sizeof(UINT64), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        }
        if (!c->ts_rb) { SafeRelT(c->ts_heap); c->ts_freq = 0; }
    }
    return c;
}

static void FreeTrainCtx(D3d12TrainCtx* c) {
    if (!c) return;
    SafeRelT(c->pso_sgemm_nn); SafeRelT(c->pso_sgemm_nt); SafeRelT(c->pso_sgemm_tn);
    SafeRelT(c->pso_sgemm_nn_128); SafeRelT(c->pso_sgemm_nt_128); SafeRelT(c->pso_sgemm_tn_128);
    SafeRelT(c->pso_sgemm_nn_128x64); SafeRelT(c->pso_sgemm_nt_128x64); SafeRelT(c->pso_sgemm_tn_128x64);
    SafeRelT(c->pso_ste_t158); SafeRelT(c->pso_emb_fwd); SafeRelT(c->pso_emb_bwd);
    SafeRelT(c->pso_rms_fwd); SafeRelT(c->pso_rms_dx); SafeRelT(c->pso_rms_dw);
    SafeRelT(c->pso_rope); SafeRelT(c->pso_attn_fwd); SafeRelT(c->pso_attn_dq); SafeRelT(c->pso_attn_dkv);
    SafeRelT(c->pso_attn_fwd_64); SafeRelT(c->pso_attn_dq_64); SafeRelT(c->pso_attn_dkv_64);
    SafeRelT(c->pso_attn_fwd_tile64); SafeRelT(c->pso_attn_dq_tile64); SafeRelT(c->pso_attn_dkv_tile64);
    SafeRelT(c->pso_attn_fwd_tile32); SafeRelT(c->pso_attn_dq_tile32); SafeRelT(c->pso_attn_dkv_tile32);
    SafeRelT(c->pso_glu_fwd); SafeRelT(c->pso_glu_bwd); SafeRelT(c->pso_vec_add);
    SafeRelT(c->pso_zero); SafeRelT(c->pso_ce); SafeRelT(c->pso_adamw);
    SafeRelT(c->pso_muon_prep); SafeRelT(c->pso_muon_frob_part); SafeRelT(c->pso_muon_frob_inv);
    SafeRelT(c->pso_muon_scale); SafeRelT(c->pso_muon_axpby); SafeRelT(c->pso_muon_apply);
    SafeRelT(c->ts_rb); SafeRelT(c->ts_heap);
    if (c->fence_ev) CloseHandle(c->fence_ev);
    SafeRelT(c->fence); SafeRelT(c->rs); SafeRelT(c->list); SafeRelT(c->alloc);
    SafeRelT(c->queue); SafeRelT(c->dev);
    free(c);
}

static void DispatchSgemmEx(D3d12TrainCtx* c, int trans_a, int trans_b,
                            uint32_t M, uint32_t N, uint32_t K,
                            const TrainBuf* A, const TrainBuf* B, TrainBuf* C, float alpha, float beta, bool barrier,
                            const TrainBuf* D_res = nullptr) {
    TrainRC rc = {};
    rc.p0 = M; rc.p1 = N; rc.p2 = K;
    rc.p4 = D_res ? 1u : 0u;
    rc.f0 = alpha; rc.f1 = beta;
    uint32_t tiles128 = ((M + 127u) / 128u) * ((N + 127u) / 128u);
    uint32_t tiles128x64 = ((M + 127u) / 128u) * ((N + 63u) / 64u);
    bool can128 = (K >= 64u && (M & 3u) == 0u && (N & 3u) == 0u && (K & 7u) == 0u &&
                   c->pso_sgemm_nn_128 && c->pso_sgemm_nt_128 && c->pso_sgemm_tn_128);
    bool can128x64 = ((M & 3u) == 0u && (N & 3u) == 0u && K >= 16u && (K & 15u) == 0u &&
                      c->pso_sgemm_nn_128x64 && c->pso_sgemm_nt_128x64 && c->pso_sgemm_tn_128x64);
    int use128x64 = 0, use128 = 0;
    if (!trans_a && trans_b) {
        /* NT: 128x64 wins N<=512, K>=512 (e.g. 512x448x1152); 64x64 BK=16 wins wide/large NT (494-512 GF) */
        if (can128x64 && N <= 512u && K >= 512u && tiles128x64 >= 12u) use128x64 = 1;
    } else if (trans_a && !trans_b) {
        /* TN: 128x128 wins large exact-128 shapes (532 GF); 64x64 BK=16 wins N/M-tail shapes (498 GF) */
        if (can128 && tiles128 >= 32u && (M & 127u) == 0u && (N & 127u) == 0u) use128 = 1;
    } else {
        /* NN: 64x64 float4 LDS wins N-tail (470 GF vs 350 GF); 128x128 wins exact-128 >=24 tiles (523 GF) */
        if (can128 && tiles128 >= 24u && (M & 127u) == 0u && (N & 127u) == 0u) use128 = 1;
    }
    ID3D12PipelineState* pso = use128x64 ? c->pso_sgemm_nn_128x64 : (use128 ? c->pso_sgemm_nn_128 : c->pso_sgemm_nn);
    if (trans_a && !trans_b) pso = use128x64 ? c->pso_sgemm_tn_128x64 : (use128 ? c->pso_sgemm_tn_128 : c->pso_sgemm_tn);
    else if (!trans_a && trans_b) pso = use128x64 ? c->pso_sgemm_nt_128x64 : (use128 ? c->pso_sgemm_nt_128 : c->pso_sgemm_nt);
    c->list->SetPipelineState(pso);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootShaderResourceView(1, A->va);
    c->list->SetComputeRootShaderResourceView(2, B->va);
    if (D_res) c->list->SetComputeRootShaderResourceView(3, D_res->va);
    c->list->SetComputeRootUnorderedAccessView(5, C->va);
    if (use128x64)   c->list->Dispatch((N + 63u) / 64u, (M + 127u) / 128u, 1u);
    else if (use128) c->list->Dispatch((N + 127u) / 128u, (M + 127u) / 128u, 1u);
    else             c->list->Dispatch((N + 63u) / 64u, (M + 63u) / 64u, 1u);
    if (barrier) TUavBarrier(c, C->res);
}

static void DispatchSgemm(D3d12TrainCtx* c, int trans_a, int trans_b,
                          uint32_t M, uint32_t N, uint32_t K,
                          const TrainBuf* A, const TrainBuf* B, TrainBuf* C, float alpha, float beta) {
    DispatchSgemmEx(c, trans_a, trans_b, M, N, K, A, B, C, alpha, beta, true);
}

int d3d12_train_sanity_check(const char* kernel_dir) {
    D3d12TrainCtx* c = CreateTrainCtx(kernel_dir);
    if (!c) {
        printf("[TRAIN-CHECK] D3D12 hardware device not available (App Mode?).\n");
        return 1;
    }
    printf("[TRAIN-CHECK] D3D12 Device: %s\n", c->dev_name);

    const uint32_t M = 512, N = 512, K = 512;
    size_t bytes = (size_t)M * N * sizeof(float);
    float* hA = (float*)malloc(bytes);
    float* hB = (float*)malloc(bytes);
    float* hC = (float*)malloc(bytes);
    for (uint32_t i = 0; i < M * K; i++) hA[i] = ((float)((i * 37) % 19) - 9.0f) * 0.05f;
    for (uint32_t i = 0; i < K * N; i++) hB[i] = ((float)((i * 53) % 17) - 8.0f) * 0.05f;

    TrainBuf dA, dB, dC;
    AllocTrainBuf(c, bytes, &dA);
    AllocTrainBuf(c, bytes, &dB);
    AllocTrainBuf(c, bytes, &dC);
    UploadTrainBytes(c, hA, bytes, &dA);
    UploadTrainBytes(c, hB, bytes, &dB);

    /* Warmup */
    c->alloc->Reset();
    c->list->Reset(c->alloc, nullptr);
    c->list->SetComputeRootSignature(c->rs);
    DispatchSgemm(c, 0, 0, M, N, K, &dA, &dB, &dC, 1.0f, 0.0f);
    SyncSubmit(c);

    /* Benchmark 10x 512x512 SGEMM */
    double t0 = sil_now_sec();
    for (int it = 0; it < 10; it++) {
        c->alloc->Reset();
        c->list->Reset(c->alloc, nullptr);
        c->list->SetComputeRootSignature(c->rs);
        DispatchSgemm(c, 0, 0, M, N, K, &dA, &dB, &dC, 1.0f, 0.0f);
        SyncSubmit(c);
    }
    double dt = (sil_now_sec() - t0) / 10.0;
    double gflops = (2.0 * (double)M * (double)N * (double)K) / (dt * 1e9);

    ReadbackTrainBytes(c, &dC, bytes, hC);
    float max_err = 0.0f;
    for (uint32_t r = 0; r < 16; r++) {
        for (uint32_t col = 0; col < 16; col++) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; k++) ref += hA[r * K + k] * hB[k * N + col];
            float err = fabsf(hC[r * N + col] - ref);
            if (err > max_err) max_err = err;
        }
    }
    printf("  [%s] GCN 1.1 SGEMM 512x512 | %.2f GFLOP/s (%.2f ms) | max_err=%.6f\n",
           (!c->device_removed && max_err < 1e-3f) ? "PASS" : "FAIL", gflops, dt * 1000.0, max_err);

    /* Verify NT and TN 128x128 SGEMM paths (M=1024, N=512 -> 32 tiles >= 24) */
    const uint32_t MV = 1024, NV = 512, KV = 512;
    size_t bytes_a = (size_t)MV * KV * sizeof(float), bytes_b = (size_t)KV * NV * sizeof(float), bytes_c = (size_t)MV * NV * sizeof(float);
    float* hAV = (float*)malloc(bytes_a); float* hBV = (float*)malloc(bytes_b); float* hCV = (float*)malloc(bytes_c);
    for (uint32_t i = 0; i < MV * KV; i++) hAV[i] = ((float)((i * 37) % 19) - 9.0f) * 0.05f;
    for (uint32_t i = 0; i < KV * NV; i++) hBV[i] = ((float)((i * 53) % 17) - 8.0f) * 0.05f;
    TrainBuf dAV, dBV, dCV;
    AllocTrainBuf(c, bytes_a, &dAV); AllocTrainBuf(c, bytes_b, &dBV); AllocTrainBuf(c, bytes_c, &dCV);
    UploadTrainBytes(c, hAV, bytes_a, &dAV); UploadTrainBytes(c, hBV, bytes_b, &dBV);
    float max_err_nt = 0.0f, max_err_tn = 0.0f;
    c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
    DispatchSgemm(c, 0, 1, MV, NV, KV, &dAV, &dBV, &dCV, 1.0f, 0.0f); SyncSubmit(c);
    ReadbackTrainBytes(c, &dCV, bytes_c, hCV);
    for (uint32_t r = 0; r < 16; r++) for (uint32_t col = 0; col < 16; col++) {
        float ref = 0.0f; for (uint32_t k = 0; k < KV; k++) ref += hAV[r * KV + k] * hBV[col * KV + k];
        float err = fabsf(hCV[r * NV + col] - ref); if (err > max_err_nt) max_err_nt = err;
    }
    c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
    DispatchSgemm(c, 1, 0, MV, NV, KV, &dAV, &dBV, &dCV, 1.0f, 0.0f); SyncSubmit(c);
    ReadbackTrainBytes(c, &dCV, bytes_c, hCV);
    for (uint32_t r = 0; r < 16; r++) for (uint32_t col = 0; col < 16; col++) {
        float ref = 0.0f; for (uint32_t k = 0; k < KV; k++) ref += hAV[k * MV + r] * hBV[k * NV + col];
        float err = fabsf(hCV[r * NV + col] - ref); if (err > max_err_tn) max_err_tn = err;
    }
    printf("  [%s] GCN 1.1 SGEMM NT/TN 1024x512 | max_err_nt=%.6f max_err_tn=%.6f\n",
           (!c->device_removed && max_err_nt < 1e-3f && max_err_tn < 1e-3f) ? "PASS" : "FAIL", max_err_nt, max_err_tn);
    FreeTrainBuf(&dAV); FreeTrainBuf(&dBV); FreeTrainBuf(&dCV);
    free(hAV); free(hBV); free(hCV);

    /* Verify NT 512x448x448 with fused D_res (beta=1.0f, p4=1) */
    float max_err_dres = 0.0f;
    {
        const uint32_t MD = 512, ND = 448, KD = 448;
        size_t bA = (size_t)MD * KD * 4u, bB = (size_t)ND * KD * 4u, bCD = (size_t)MD * ND * 4u;
        float* hAD = (float*)malloc(bA); float* hBD = (float*)malloc(bB);
        float* hDD = (float*)malloc(bCD); float* hCD = (float*)malloc(bCD);
        for (uint32_t i = 0; i < MD * KD; i++) hAD[i] = ((float)((i * 31) % 17) - 8.0f) * 0.05f;
        for (uint32_t i = 0; i < ND * KD; i++) hBD[i] = ((float)((i * 47) % 19) - 9.0f) * 0.05f;
        for (uint32_t i = 0; i < MD * ND; i++) hDD[i] = ((float)((i * 13) % 23) - 11.0f) * 0.1f;
        TrainBuf dAD, dBD, dDD, dCD;
        AllocTrainBuf(c, bA, &dAD); AllocTrainBuf(c, bB, &dBD); AllocTrainBuf(c, bCD, &dDD); AllocTrainBuf(c, bCD, &dCD);
        UploadTrainBytes(c, hAD, bA, &dAD); UploadTrainBytes(c, hBD, bB, &dBD); UploadTrainBytes(c, hDD, bCD, &dDD);
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        DispatchSgemmEx(c, 0, 1, MD, ND, KD, &dAD, &dBD, &dCD, 1.0f, 1.0f, true, &dDD);
        SyncSubmit(c);
        ReadbackTrainBytes(c, &dCD, bCD, hCD);
        for (uint32_t r = 0; r < 16; r++) for (uint32_t col = 0; col < 16; col++) {
            float ref = hDD[r * ND + col];
            for (uint32_t k = 0; k < KD; k++) ref += hAD[r * KD + k] * hBD[col * KD + k];
            float err = fabsf(hCD[r * ND + col] - ref);
            if (err > max_err_dres) max_err_dres = err;
        }
        FreeTrainBuf(&dAD); FreeTrainBuf(&dBD); FreeTrainBuf(&dDD); FreeTrainBuf(&dCD);
        free(hAD); free(hBD); free(hDD); free(hCD);
    }
    printf("  [%s] GCN 1.1 SGEMM NT+D_res 512x448| max_err=%.6f\n",
           (!c->device_removed && max_err_dres < 1e-3f) ? "PASS" : "FAIL", max_err_dres);

    /* Verify TN 4096x160x512 with beta=1.0f + non-128-multiple N=160 */
    float max_err_tn_b1 = 0.0f;
    {
        const uint32_t MT = 4096, NT = 160, KT = 512;
        float* hAT = (float*)malloc((size_t)KT * MT * sizeof(float));
        float* hBT = (float*)malloc((size_t)KT * NT * sizeof(float));
        float* hCT = (float*)malloc((size_t)MT * NT * sizeof(float));
        for (size_t i = 0; i < (size_t)KT * MT; i++) hAT[i] = ((float)((i * 29) % 13) - 6.0f) * 0.03f;
        for (size_t i = 0; i < (size_t)KT * NT; i++) hBT[i] = ((float)((i * 41) % 11) - 5.0f) * 0.03f;
        for (size_t i = 0; i < (size_t)MT * NT; i++) hCT[i] = 0.25f;
        TrainBuf dAT, dBT, dCT;
        AllocTrainBuf(c, (size_t)KT * MT * 4u, &dAT);
        AllocTrainBuf(c, (size_t)KT * NT * 4u, &dBT);
        AllocTrainBuf(c, (size_t)MT * NT * 4u, &dCT);
        UploadTrainBytes(c, hAT, (size_t)KT * MT * 4u, &dAT);
        UploadTrainBytes(c, hBT, (size_t)KT * NT * 4u, &dBT);
        UploadTrainBytes(c, hCT, (size_t)MT * NT * 4u, &dCT);
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        DispatchSgemm(c, 1, 0, MT, NT, KT, &dAT, &dBT, &dCT, 1.0f, 1.0f); SyncSubmit(c);
        ReadbackTrainBytes(c, &dCT, (size_t)MT * NT * 4u, hCT);
        uint32_t chk_cols[4] = { 0, 127, 128, 159 };
        for (uint32_t r = 0; r < 4; r++) for (int ci = 0; ci < 4; ci++) {
            uint32_t col = chk_cols[ci];
            float ref = 0.25f;
            for (uint32_t k = 0; k < KT; k++) ref += hAT[(size_t)k * MT + r] * hBT[(size_t)k * NT + col];
            float err = fabsf(hCT[(size_t)r * NT + col] - ref);
            if (err > max_err_tn_b1) max_err_tn_b1 = err;
        }
        FreeTrainBuf(&dAT); FreeTrainBuf(&dBT); FreeTrainBuf(&dCT);
        free(hAT); free(hBT); free(hCT);
    }
    printf("  [%s] GCN 1.1 SGEMM TN 4096x160 b1| max_err=%.6f\n",
           (!c->device_removed && max_err_tn_b1 < 1e-3f) ? "PASS" : "FAIL", max_err_tn_b1);

    /* Verify 64-lane wavefront attn_fwd_64_gcn (B=1, S=16, H=2, KV=1, hd=64) */
    float max_err_att64 = 0.0f;
    {
        const uint32_t BS = 16, HH = 2, HKV = 1, HD = 64;
        size_t qsz = (size_t)BS * HH * HD, kvsz = (size_t)BS * HKV * HD, psz = (size_t)BS * HH * BS;
        float* hQ = (float*)malloc(qsz * 4u); float* hK = (float*)malloc(kvsz * 4u);
        float* hV = (float*)malloc(kvsz * 4u); float* hO = (float*)malloc(qsz * 4u);
        for (size_t i = 0; i < qsz; i++)  hQ[i] = ((float)((i * 19) % 15) - 7.0f) * 0.1f;
        for (size_t i = 0; i < kvsz; i++) { hK[i] = ((float)((i * 23) % 17) - 8.0f) * 0.1f; hV[i] = ((float)((i * 31) % 13) - 6.0f) * 0.1f; }
        TrainBuf dQ, dK, dV, dO, dP;
        AllocTrainBuf(c, qsz * 4u, &dQ); AllocTrainBuf(c, kvsz * 4u, &dK); AllocTrainBuf(c, kvsz * 4u, &dV);
        AllocTrainBuf(c, qsz * 4u, &dO); AllocTrainBuf(c, psz * 4u, &dP);
        UploadTrainBytes(c, hQ, qsz * 4u, &dQ); UploadTrainBytes(c, hK, kvsz * 4u, &dK); UploadTrainBytes(c, hV, kvsz * 4u, &dV);
        TrainRC arc = {};
        arc.p0 = 1; arc.p1 = BS; arc.p2 = HH; arc.p3 = HKV; arc.p4 = HD; arc.f0 = 1.0f / sqrtf((float)HD);
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_attn_fwd_64);
        c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
        c->list->SetComputeRootShaderResourceView(1, dQ.va);
        c->list->SetComputeRootShaderResourceView(2, dK.va);
        c->list->SetComputeRootShaderResourceView(3, dV.va);
        c->list->SetComputeRootUnorderedAccessView(5, dO.va);
        c->list->SetComputeRootUnorderedAccessView(6, dP.va);
        c->list->Dispatch(BS * HH, 1, 1);
        SyncSubmit(c);
        ReadbackTrainBytes(c, &dO, qsz * 4u, hO);
        for (uint32_t s = 0; s < BS; s++) for (uint32_t h = 0; h < HH; h++) {
            float scores[16], mx = -1e30f;
            for (uint32_t j = 0; j <= s; j++) {
                float dt = 0.0f;
                for (uint32_t d = 0; d < HD; d++) dt += hQ[(s * HH + h) * HD + d] * hK[j * HD + d];
                scores[j] = dt * arc.f0;
                if (scores[j] > mx) mx = scores[j];
            }
            float lsum = 0.0f;
            for (uint32_t j = 0; j <= s; j++) { scores[j] = expf(scores[j] - mx); lsum += scores[j]; }
            for (uint32_t d = 0; d < HD; d++) {
                float ref = 0.0f;
                for (uint32_t j = 0; j <= s; j++) ref += (scores[j] / lsum) * hV[j * HD + d];
                float err = fabsf(hO[(s * HH + h) * HD + d] - ref);
                if (err > max_err_att64) max_err_att64 = err;
            }
        }
        FreeTrainBuf(&dQ); FreeTrainBuf(&dK); FreeTrainBuf(&dV); FreeTrainBuf(&dO); FreeTrainBuf(&dP);
        free(hQ); free(hK); free(hV); free(hO);
    }
    printf("  [%s] GCN 1.1 AttnFwd hd=64 64L| max_err=%.6f\n",
           (!c->device_removed && max_err_att64 < 1e-4f) ? "PASS" : "FAIL", max_err_att64);

    /* Verify Tiled FlashAttention-2 LDS (Fwd, Bwd dQ, Bwd dK/dV) at S=128, H=8, KV=4, hd=64 */
    float max_err_fa_fwd = 0.0f, max_err_fa_dq = 0.0f, max_err_fa_dkv = 0.0f;
    if (c->pso_attn_fwd_tile64 && c->pso_attn_dq_tile64 && c->pso_attn_dkv_tile64) {
        const uint32_t BS = 128, HH = 8, HKV = 4, HD = 64;
        size_t qsz = (size_t)BS * HH * HD, kvsz = (size_t)BS * HKV * HD, lsz = (size_t)BS * HH;
        float* hQ = (float*)malloc(qsz * 4u); float* hK = (float*)malloc(kvsz * 4u);
        float* hV = (float*)malloc(kvsz * 4u); float* hDO = (float*)malloc(qsz * 4u);
        float* hO = (float*)malloc(qsz * 4u); float* hDQ = (float*)malloc(qsz * 4u);
        float* hDK = (float*)malloc(kvsz * 4u); float* hDV = (float*)malloc(kvsz * 4u);
        for (size_t i = 0; i < qsz; i++) { hQ[i] = ((float)((i * 19) % 15) - 7.0f) * 0.1f; hDO[i] = ((float)((i * 29) % 13) - 6.0f) * 0.1f; }
        for (size_t i = 0; i < kvsz; i++) { hK[i] = ((float)((i * 23) % 17) - 8.0f) * 0.1f; hV[i] = ((float)((i * 31) % 13) - 6.0f) * 0.1f; }
        TrainBuf dQ, dK, dV, dO, dDO, dLse, dD, dDQ, dDK, dDV;
        AllocTrainBuf(c, qsz * 4u, &dQ); AllocTrainBuf(c, kvsz * 4u, &dK); AllocTrainBuf(c, kvsz * 4u, &dV);
        AllocTrainBuf(c, qsz * 4u, &dO); AllocTrainBuf(c, qsz * 4u, &dDO); AllocTrainBuf(c, lsz * 4u, &dLse);
        AllocTrainBuf(c, lsz * 4u, &dD); AllocTrainBuf(c, qsz * 4u, &dDQ); AllocTrainBuf(c, kvsz * 4u, &dDK); AllocTrainBuf(c, kvsz * 4u, &dDV);
        UploadTrainBytes(c, hQ, qsz * 4u, &dQ); UploadTrainBytes(c, hK, kvsz * 4u, &dK);
        UploadTrainBytes(c, hV, kvsz * 4u, &dV); UploadTrainBytes(c, hDO, qsz * 4u, &dDO);
        TrainRC arc = {};
        arc.p0 = 1; arc.p1 = BS; arc.p2 = HH; arc.p3 = HKV; arc.p4 = HD; arc.f0 = 1.0f / sqrtf((float)HD);
        uint32_t n_blk = (BS + 7u) / 8u;
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_attn_fwd_tile64);
        c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
        c->list->SetComputeRootShaderResourceView(1, dQ.va);
        c->list->SetComputeRootShaderResourceView(2, dK.va);
        c->list->SetComputeRootShaderResourceView(3, dV.va);
        c->list->SetComputeRootUnorderedAccessView(5, dO.va);
        c->list->SetComputeRootUnorderedAccessView(6, dLse.va);
        c->list->Dispatch(HH * n_blk, 1, 1);
        TUavBarrier(c, dO.res); TUavBarrier(c, dLse.res);
        c->list->SetPipelineState(c->pso_attn_dq_tile64);
        c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
        c->list->SetComputeRootShaderResourceView(1, dDO.va);
        c->list->SetComputeRootShaderResourceView(2, dQ.va);
        c->list->SetComputeRootShaderResourceView(3, dK.va);
        c->list->SetComputeRootShaderResourceView(4, dV.va);
        c->list->SetComputeRootUnorderedAccessView(5, dLse.va);
        c->list->SetComputeRootUnorderedAccessView(6, dDQ.va);
        c->list->SetComputeRootUnorderedAccessView(7, dD.va);
        c->list->SetComputeRootUnorderedAccessView(8, dO.va);
        c->list->Dispatch(HH * n_blk, 1, 1);
        TUavBarrier(c, dD.res);
        c->list->SetPipelineState(c->pso_attn_dkv_tile64);
        c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
        c->list->SetComputeRootShaderResourceView(1, dDO.va);
        c->list->SetComputeRootShaderResourceView(2, dQ.va);
        c->list->SetComputeRootShaderResourceView(3, dD.va);
        c->list->SetComputeRootShaderResourceView(4, dV.va);
        c->list->SetComputeRootUnorderedAccessView(5, dLse.va);
        c->list->SetComputeRootUnorderedAccessView(6, dDK.va);
        c->list->SetComputeRootUnorderedAccessView(7, dDV.va);
        c->list->SetComputeRootUnorderedAccessView(8, dK.va);
        c->list->Dispatch(HKV * n_blk, 1, 1);
        SyncSubmit(c);
        ReadbackTrainBytes(c, &dO, qsz * 4u, hO);
        ReadbackTrainBytes(c, &dDQ, qsz * 4u, hDQ);
        ReadbackTrainBytes(c, &dDK, kvsz * 4u, hDK);
        ReadbackTrainBytes(c, &dDV, kvsz * 4u, hDV);
        float* refDK = (float*)calloc(kvsz, 4u);
        float* refDV = (float*)calloc(kvsz, 4u);
        uint32_t kv_mul = HH / HKV;
        for (uint32_t s = 0; s < BS; s++) for (uint32_t h = 0; h < HH; h++) {
            uint32_t kvh = h / kv_mul;
            float scores[128], probs[128], mx = -1e30f;
            for (uint32_t j = 0; j <= s; j++) {
                float dt = 0.0f;
                for (uint32_t d = 0; d < HD; d++) dt += hQ[(s * HH + h) * HD + d] * hK[(j * HKV + kvh) * HD + d];
                scores[j] = dt * arc.f0;
                if (scores[j] > mx) mx = scores[j];
            }
            float lsum = 0.0f;
            for (uint32_t j = 0; j <= s; j++) { probs[j] = expf(scores[j] - mx); lsum += probs[j]; }
            for (uint32_t j = 0; j <= s; j++) probs[j] /= lsum;
            float D_i = 0.0f;
            for (uint32_t d = 0; d < HD; d++) {
                float refO = 0.0f;
                for (uint32_t j = 0; j <= s; j++) refO += probs[j] * hV[(j * HKV + kvh) * HD + d];
                float errO = fabsf(hO[(s * HH + h) * HD + d] - refO);
                if (errO > max_err_fa_fwd) max_err_fa_fwd = errO;
                D_i += hDO[(s * HH + h) * HD + d] * refO;
            }
            float dp[128];
            for (uint32_t j = 0; j <= s; j++) {
                float dpv = 0.0f;
                for (uint32_t d = 0; d < HD; d++) dpv += hDO[(s * HH + h) * HD + d] * hV[(j * HKV + kvh) * HD + d];
                dp[j] = dpv;
            }
            for (uint32_t d = 0; d < HD; d++) {
                float rdq = 0.0f;
                for (uint32_t j = 0; j <= s; j++) {
                    float ds = probs[j] * (dp[j] - D_i) * arc.f0;
                    rdq += ds * hK[(j * HKV + kvh) * HD + d];
                    refDK[(j * HKV + kvh) * HD + d] += ds * hQ[(s * HH + h) * HD + d];
                    refDV[(j * HKV + kvh) * HD + d] += probs[j] * hDO[(s * HH + h) * HD + d];
                }
                float errDQ = fabsf(hDQ[(s * HH + h) * HD + d] - rdq);
                if (errDQ > max_err_fa_dq) max_err_fa_dq = errDQ;
            }
        }
        for (size_t i = 0; i < kvsz; i++) {
            float ek = fabsf(hDK[i] - refDK[i]); if (ek > max_err_fa_dkv) max_err_fa_dkv = ek;
            float ev = fabsf(hDV[i] - refDV[i]); if (ev > max_err_fa_dkv) max_err_fa_dkv = ev;
        }
        free(refDK); free(refDV);
        FreeTrainBuf(&dQ); FreeTrainBuf(&dK); FreeTrainBuf(&dV); FreeTrainBuf(&dO); FreeTrainBuf(&dDO);
        FreeTrainBuf(&dLse); FreeTrainBuf(&dD); FreeTrainBuf(&dDQ); FreeTrainBuf(&dDK); FreeTrainBuf(&dDV);
        free(hQ); free(hK); free(hV); free(hDO); free(hO); free(hDQ); free(hDK); free(hDV);
    }
    printf("  [%s] GCN 1.1 FlashAttn LDS S=128| fwd=%.6f dq=%.6f dkv=%.6f\n",
           (!c->device_removed && max_err_fa_fwd < 1e-4f && max_err_fa_dq < 1e-4f && max_err_fa_dkv < 1e-4f) ? "PASS" : "FAIL",
           max_err_fa_fwd, max_err_fa_dq, max_err_fa_dkv);

    /* Verify & Benchmark FlashAttention-2 LDS vs Standard 64-lane at B=4, S=256, H=8, KV=4, hd=64 */
    if (c->pso_attn_fwd_tile64 && c->pso_attn_dq_tile64 && c->pso_attn_dkv_tile64 &&
        c->pso_attn_fwd_64 && c->pso_attn_dq_64 && c->pso_attn_dkv_64) {
        const uint32_t BB = 4, BS = 256, HH = 8, HKV = 4, HD = 64;
        size_t qsz = (size_t)BB * BS * HH * HD, kvsz = (size_t)BB * BS * HKV * HD;
        size_t lsz = (size_t)BB * BS * HH, psz = (size_t)BB * BS * HH * BS;
        float* hQ = (float*)malloc(qsz * 4u); float* hK = (float*)malloc(kvsz * 4u);
        float* hV = (float*)malloc(kvsz * 4u); float* hDO = (float*)malloc(qsz * 4u);
        float* hO_fa = (float*)malloc(qsz * 4u); float* hDQ_fa = (float*)malloc(qsz * 4u);
        float* hDK_fa = (float*)malloc(kvsz * 4u); float* hDV_fa = (float*)malloc(kvsz * 4u);
        float* hO_64 = (float*)malloc(qsz * 4u); float* hDQ_64 = (float*)malloc(qsz * 4u);
        float* hDK_64 = (float*)malloc(kvsz * 4u); float* hDV_64 = (float*)malloc(kvsz * 4u);
        for (size_t i = 0; i < qsz; i++) { hQ[i] = ((float)((i * 19) % 15) - 7.0f) * 0.08f; hDO[i] = ((float)((i * 29) % 13) - 6.0f) * 0.08f; }
        for (size_t i = 0; i < kvsz; i++) { hK[i] = ((float)((i * 23) % 17) - 8.0f) * 0.08f; hV[i] = ((float)((i * 31) % 13) - 6.0f) * 0.08f; }
        TrainBuf dQ, dK, dV, dO, dDO, dLse, dD, dDQ, dDK, dDV, dP;
        AllocTrainBuf(c, qsz * 4u, &dQ); AllocTrainBuf(c, kvsz * 4u, &dK); AllocTrainBuf(c, kvsz * 4u, &dV);
        AllocTrainBuf(c, qsz * 4u, &dO); AllocTrainBuf(c, qsz * 4u, &dDO); AllocTrainBuf(c, lsz * 4u, &dLse);
        AllocTrainBuf(c, lsz * 4u, &dD); AllocTrainBuf(c, qsz * 4u, &dDQ); AllocTrainBuf(c, kvsz * 4u, &dDK); AllocTrainBuf(c, kvsz * 4u, &dDV);
        AllocTrainBuf(c, psz * 4u, &dP);
        UploadTrainBytes(c, hQ, qsz * 4u, &dQ); UploadTrainBytes(c, hK, kvsz * 4u, &dK);
        UploadTrainBytes(c, hV, kvsz * 4u, &dV); UploadTrainBytes(c, hDO, qsz * 4u, &dDO);
        TrainRC arc = {};
        arc.p0 = BB; arc.p1 = BS; arc.p2 = HH; arc.p3 = HKV; arc.p4 = HD; arc.f0 = 1.0f / sqrtf((float)HD);
        uint32_t n_blk = (BS + 7u) / 8u;
        auto run_fa = [&]() {
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            c->list->SetPipelineState(c->pso_attn_fwd_tile64);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dQ.va); c->list->SetComputeRootShaderResourceView(2, dK.va);
            c->list->SetComputeRootShaderResourceView(3, dV.va); c->list->SetComputeRootUnorderedAccessView(5, dO.va);
            c->list->SetComputeRootUnorderedAccessView(6, dLse.va);
            c->list->Dispatch(BB * HH * n_blk, 1, 1);
            TUavBarrier(c, dO.res); TUavBarrier(c, dLse.res);
            c->list->SetPipelineState(c->pso_attn_dq_tile64);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dK.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dLse.va); c->list->SetComputeRootUnorderedAccessView(6, dDQ.va);
            c->list->SetComputeRootUnorderedAccessView(7, dD.va); c->list->SetComputeRootUnorderedAccessView(8, dO.va);
            c->list->Dispatch(BB * HH * n_blk, 1, 1);
            TUavBarrier(c, dD.res);
            c->list->SetPipelineState(c->pso_attn_dkv_tile64);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dD.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dLse.va); c->list->SetComputeRootUnorderedAccessView(6, dDK.va);
            c->list->SetComputeRootUnorderedAccessView(7, dDV.va); c->list->SetComputeRootUnorderedAccessView(8, dK.va);
            c->list->Dispatch(BB * HKV * n_blk, 1, 1);
            SyncSubmit(c);
        };
        auto run_64 = [&]() {
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            c->list->SetPipelineState(c->pso_attn_fwd_64);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dQ.va); c->list->SetComputeRootShaderResourceView(2, dK.va);
            c->list->SetComputeRootShaderResourceView(3, dV.va); c->list->SetComputeRootUnorderedAccessView(5, dO.va);
            c->list->SetComputeRootUnorderedAccessView(6, dP.va);
            c->list->Dispatch(BB * BS * HH, 1, 1);
            TUavBarrier(c, dP.res);
            c->list->SetPipelineState(c->pso_attn_dq_64);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dK.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dP.va); c->list->SetComputeRootUnorderedAccessView(6, dDQ.va);
            c->list->SetComputeRootUnorderedAccessView(7, dD.va);
            c->list->Dispatch(BB * BS * HH, 1, 1);
            TUavBarrier(c, dD.res);
            c->list->SetPipelineState(c->pso_attn_dkv_64);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dD.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dP.va); c->list->SetComputeRootUnorderedAccessView(6, dDK.va);
            c->list->SetComputeRootUnorderedAccessView(7, dDV.va);
            c->list->Dispatch(BB * BS * HKV, 1, 1);
            SyncSubmit(c);
        };
        run_fa();
        ReadbackTrainBytes(c, &dO, qsz * 4u, hO_fa); ReadbackTrainBytes(c, &dDQ, qsz * 4u, hDQ_fa);
        ReadbackTrainBytes(c, &dDK, kvsz * 4u, hDK_fa); ReadbackTrainBytes(c, &dDV, kvsz * 4u, hDV_fa);
        double tfa0 = sil_now_sec();
        for (int it = 0; it < 5; it++) run_fa();
        double dt_fa = (sil_now_sec() - tfa0) / 5.0;

        run_64();
        ReadbackTrainBytes(c, &dO, qsz * 4u, hO_64); ReadbackTrainBytes(c, &dDQ, qsz * 4u, hDQ_64);
        ReadbackTrainBytes(c, &dDK, kvsz * 4u, hDK_64); ReadbackTrainBytes(c, &dDV, kvsz * 4u, hDV_64);
        double t640 = sil_now_sec();
        for (int it = 0; it < 5; it++) run_64();
        double dt_64 = (sil_now_sec() - t640) / 5.0;

        float eo = 0.0f, edq = 0.0f, edkv = 0.0f;
        for (size_t i = 0; i < qsz; i++) {
            float a = fabsf(hO_fa[i] - hO_64[i]); if (a > eo) eo = a;
            float b = fabsf(hDQ_fa[i] - hDQ_64[i]); if (b > edq) edq = b;
        }
        for (size_t i = 0; i < kvsz; i++) {
            float a = fabsf(hDK_fa[i] - hDK_64[i]); if (a > edkv) edkv = a;
            float b = fabsf(hDV_fa[i] - hDV_64[i]); if (b > edkv) edkv = b;
        }
        printf("  [%s] GCN 1.1 FlashAttn LDS S=256| %.2f ms vs %.2f ms (%.2fx) | probs %.2f->%.2f MB | err=(%.6f,%.6f,%.6f)\n",
               (!c->device_removed && eo < 1e-4f && edq < 1e-4f && edkv < 1e-4f) ? "PASS" : "FAIL",
               dt_fa * 1000.0, dt_64 * 1000.0, (dt_fa > 0.0) ? (dt_64 / dt_fa) : 0.0,
               (double)psz * 4.0 / (1024.0 * 1024.0), (double)lsz * 4.0 / (1024.0 * 1024.0), eo, edq, edkv);
        FreeTrainBuf(&dQ); FreeTrainBuf(&dK); FreeTrainBuf(&dV); FreeTrainBuf(&dO); FreeTrainBuf(&dDO);
        FreeTrainBuf(&dLse); FreeTrainBuf(&dD); FreeTrainBuf(&dDQ); FreeTrainBuf(&dDK); FreeTrainBuf(&dDV); FreeTrainBuf(&dP);
        free(hQ); free(hK); free(hV); free(hDO);
        free(hO_fa); free(hDQ_fa); free(hDK_fa); free(hDV_fa);
        free(hO_64); free(hDQ_64); free(hDK_64); free(hDV_64);
    }

    /* Verify & Benchmark FlashAttention-2 LDS hd=32 vs Standard at B=2, S=256, H=14, KV=2, hd=32 (Shale-25M) */
    if (c->pso_attn_fwd_tile32 && c->pso_attn_dq_tile32 && c->pso_attn_dkv_tile32 &&
        c->pso_attn_fwd && c->pso_attn_dq && c->pso_attn_dkv) {
        const uint32_t BB = 2, BS = 256, HH = 14, HKV = 2, HD = 32;
        size_t qsz = (size_t)BB * BS * HH * HD, kvsz = (size_t)BB * BS * HKV * HD;
        size_t lsz = (size_t)BB * BS * HH, psz = (size_t)BB * BS * HH * BS;
        float* hQ = (float*)malloc(qsz * 4u); float* hK = (float*)malloc(kvsz * 4u);
        float* hV = (float*)malloc(kvsz * 4u); float* hDO = (float*)malloc(qsz * 4u);
        float* hO_fa = (float*)malloc(qsz * 4u); float* hDQ_fa = (float*)malloc(qsz * 4u);
        float* hDK_fa = (float*)malloc(kvsz * 4u); float* hDV_fa = (float*)malloc(kvsz * 4u);
        float* hO_32 = (float*)malloc(qsz * 4u); float* hDQ_32 = (float*)malloc(qsz * 4u);
        float* hDK_32 = (float*)malloc(kvsz * 4u); float* hDV_32 = (float*)malloc(kvsz * 4u);
        for (size_t i = 0; i < qsz; i++) { hQ[i] = ((float)((i * 19) % 15) - 7.0f) * 0.08f; hDO[i] = ((float)((i * 29) % 13) - 6.0f) * 0.08f; }
        for (size_t i = 0; i < kvsz; i++) { hK[i] = ((float)((i * 23) % 17) - 8.0f) * 0.08f; hV[i] = ((float)((i * 31) % 13) - 6.0f) * 0.08f; }
        TrainBuf dQ, dK, dV, dO, dDO, dLse, dD, dDQ, dDK, dDV, dP;
        AllocTrainBuf(c, qsz * 4u, &dQ); AllocTrainBuf(c, kvsz * 4u, &dK); AllocTrainBuf(c, kvsz * 4u, &dV);
        AllocTrainBuf(c, qsz * 4u, &dO); AllocTrainBuf(c, qsz * 4u, &dDO); AllocTrainBuf(c, lsz * 4u, &dLse);
        AllocTrainBuf(c, lsz * 4u, &dD); AllocTrainBuf(c, qsz * 4u, &dDQ); AllocTrainBuf(c, kvsz * 4u, &dDK); AllocTrainBuf(c, kvsz * 4u, &dDV);
        AllocTrainBuf(c, psz * 4u, &dP);
        UploadTrainBytes(c, hQ, qsz * 4u, &dQ); UploadTrainBytes(c, hK, kvsz * 4u, &dK);
        UploadTrainBytes(c, hV, kvsz * 4u, &dV); UploadTrainBytes(c, hDO, qsz * 4u, &dDO);
        TrainRC arc = {};
        arc.p0 = BB; arc.p1 = BS; arc.p2 = HH; arc.p3 = HKV; arc.p4 = HD; arc.f0 = 1.0f / sqrtf((float)HD);
        uint32_t n_blk = (BS + 7u) / 8u;
        auto run_fa32 = [&]() {
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            c->list->SetPipelineState(c->pso_attn_fwd_tile32);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dQ.va); c->list->SetComputeRootShaderResourceView(2, dK.va);
            c->list->SetComputeRootShaderResourceView(3, dV.va); c->list->SetComputeRootUnorderedAccessView(5, dO.va);
            c->list->SetComputeRootUnorderedAccessView(6, dLse.va);
            c->list->Dispatch(BB * HH * n_blk, 1, 1);
            TUavBarrier(c, dO.res); TUavBarrier(c, dLse.res);
            c->list->SetPipelineState(c->pso_attn_dq_tile32);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dK.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dLse.va); c->list->SetComputeRootUnorderedAccessView(6, dDQ.va);
            c->list->SetComputeRootUnorderedAccessView(7, dD.va); c->list->SetComputeRootUnorderedAccessView(8, dO.va);
            c->list->Dispatch(BB * HH * n_blk, 1, 1);
            TUavBarrier(c, dD.res);
            c->list->SetPipelineState(c->pso_attn_dkv_tile32);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dD.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dLse.va); c->list->SetComputeRootUnorderedAccessView(6, dDK.va);
            c->list->SetComputeRootUnorderedAccessView(7, dDV.va); c->list->SetComputeRootUnorderedAccessView(8, dK.va);
            c->list->Dispatch(BB * HKV * n_blk, 1, 1);
            SyncSubmit(c);
        };
        auto run_std32 = [&]() {
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            c->list->SetPipelineState(c->pso_attn_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dQ.va); c->list->SetComputeRootShaderResourceView(2, dK.va);
            c->list->SetComputeRootShaderResourceView(3, dV.va); c->list->SetComputeRootUnorderedAccessView(5, dO.va);
            c->list->SetComputeRootUnorderedAccessView(6, dP.va);
            c->list->Dispatch((BB * BS * HH + 63u) / 64u, 1, 1);
            TUavBarrier(c, dP.res);
            c->list->SetPipelineState(c->pso_attn_dq);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dK.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dP.va); c->list->SetComputeRootUnorderedAccessView(6, dDQ.va);
            c->list->SetComputeRootUnorderedAccessView(7, dD.va);
            c->list->Dispatch((BB * BS * HH + 63u) / 64u, 1, 1);
            TUavBarrier(c, dD.res);
            c->list->SetPipelineState(c->pso_attn_dkv);
            c->list->SetComputeRoot32BitConstants(0, 8, &arc, 0);
            c->list->SetComputeRootShaderResourceView(1, dDO.va); c->list->SetComputeRootShaderResourceView(2, dQ.va);
            c->list->SetComputeRootShaderResourceView(3, dD.va); c->list->SetComputeRootShaderResourceView(4, dV.va);
            c->list->SetComputeRootUnorderedAccessView(5, dP.va); c->list->SetComputeRootUnorderedAccessView(6, dDK.va);
            c->list->SetComputeRootUnorderedAccessView(7, dDV.va);
            c->list->Dispatch((BB * BS * HKV + 63u) / 64u, 1, 1);
            SyncSubmit(c);
        };
        run_fa32();
        ReadbackTrainBytes(c, &dO, qsz * 4u, hO_fa); ReadbackTrainBytes(c, &dDQ, qsz * 4u, hDQ_fa);
        ReadbackTrainBytes(c, &dDK, kvsz * 4u, hDK_fa); ReadbackTrainBytes(c, &dDV, kvsz * 4u, hDV_fa);
        double tfa0 = sil_now_sec();
        for (int it = 0; it < 5; it++) run_fa32();
        double dt_fa = (sil_now_sec() - tfa0) / 5.0;

        run_std32();
        ReadbackTrainBytes(c, &dO, qsz * 4u, hO_32); ReadbackTrainBytes(c, &dDQ, qsz * 4u, hDQ_32);
        ReadbackTrainBytes(c, &dDK, kvsz * 4u, hDK_32); ReadbackTrainBytes(c, &dDV, kvsz * 4u, hDV_32);
        double t320 = sil_now_sec();
        for (int it = 0; it < 5; it++) run_std32();
        double dt_32 = (sil_now_sec() - t320) / 5.0;

        float eo = 0.0f, edq = 0.0f, edkv = 0.0f;
        for (size_t i = 0; i < qsz; i++) {
            float a = fabsf(hO_fa[i] - hO_32[i]); if (a > eo) eo = a;
            float b = fabsf(hDQ_fa[i] - hDQ_32[i]); if (b > edq) edq = b;
        }
        for (size_t i = 0; i < kvsz; i++) {
            float a = fabsf(hDK_fa[i] - hDK_32[i]); if (a > edkv) edkv = a;
            float b = fabsf(hDV_fa[i] - hDV_32[i]); if (b > edkv) edkv = b;
        }
        printf("  [%s] GCN 1.1 FlashAttn LDS hd32 S=256| %.2f ms vs %.2f ms (%.2fx) | probs %.2f->%.2f MB | err=(%.6f,%.6f,%.6f)\n",
               (!c->device_removed && eo < 1e-4f && edq < 1e-4f && edkv < 1e-4f) ? "PASS" : "FAIL",
               dt_fa * 1000.0, dt_32 * 1000.0, (dt_fa > 0.0) ? (dt_32 / dt_fa) : 0.0,
               (double)psz * 4.0 / (1024.0 * 1024.0), (double)lsz * 4.0 / (1024.0 * 1024.0), eo, edq, edkv);
        FreeTrainBuf(&dQ); FreeTrainBuf(&dK); FreeTrainBuf(&dV); FreeTrainBuf(&dO); FreeTrainBuf(&dDO);
        FreeTrainBuf(&dLse); FreeTrainBuf(&dD); FreeTrainBuf(&dDQ); FreeTrainBuf(&dDK); FreeTrainBuf(&dDV); FreeTrainBuf(&dP);
        free(hQ); free(hK); free(hV); free(hDO);
        free(hO_fa); free(hDQ_fa); free(hDK_fa); free(hDV_fa);
        free(hO_32); free(hDQ_32); free(hDK_32); free(hDV_32);
    }

    /* Benchmark 1024x1024 SGEMM */
    const uint32_t M2 = 1024;
    size_t bytes2 = (size_t)M2 * M2 * sizeof(float);
    TrainBuf dA2, dB2, dC2;
    AllocTrainBuf(c, bytes2, &dA2); AllocTrainBuf(c, bytes2, &dB2); AllocTrainBuf(c, bytes2, &dC2);
    c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
    DispatchSgemm(c, 0, 0, M2, M2, M2, &dA2, &dB2, &dC2, 1.0f, 0.0f); SyncSubmit(c);
    double t2 = sil_now_sec();
    for (int it = 0; it < 5; it++) {
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        DispatchSgemm(c, 0, 0, M2, M2, M2, &dA2, &dB2, &dC2, 1.0f, 0.0f); SyncSubmit(c);
    }
    double dt2 = (sil_now_sec() - t2) / 5.0;
    double gflops2 = (2.0 * (double)M2 * (double)M2 * (double)M2) / (dt2 * 1e9);
    printf("  [%s] GCN 1.1 SGEMM 1024x1024| %.2f GFLOP/s (%.2f ms)\n",
           !c->device_removed ? "PASS" : "FAIL", gflops2, dt2 * 1000.0);
    for (int mode = 0; mode < 2; mode++) {
        int ta = (mode == 1), tb = (mode == 0);
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        DispatchSgemm(c, ta, tb, M2, M2, M2, &dA2, &dB2, &dC2, 1.0f, 0.0f); SyncSubmit(c);
        double tm = sil_now_sec();
        for (int it = 0; it < 5; it++) {
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            DispatchSgemm(c, ta, tb, M2, M2, M2, &dA2, &dB2, &dC2, 1.0f, 0.0f); SyncSubmit(c);
        }
        double dtm = (sil_now_sec() - tm) / 5.0;
        double gf = (2.0 * (double)M2 * (double)M2 * (double)M2) / (dtm * 1e9);
        printf("  [%s] GCN 1.1 SGEMM %s 1024x1024| %.2f GFLOP/s (%.2f ms)\n",
               !c->device_removed ? "PASS" : "FAIL", (mode == 0) ? "NT" : "TN", gf, dtm * 1000.0);
    }
    FreeTrainBuf(&dA2); FreeTrainBuf(&dB2); FreeTrainBuf(&dC2);
    printf("  [INFO] Hybrid CPU+GPU UMA L0 Trainer | Ready (Jaguar 5T + GCN 1.1 Split)\n");

    /* Verify Muon NS5 against FP64 reference (64x64 and 128x64) & Timestamp Profiler */
    float max_orth_err = 0.0f;
    {
        const uint32_t ms[2] = { 64u, 128u }, ns[2] = { 64u, 64u };
        TrainBuf dW, dG, dM, dX, dX2, dA, dA2, dB, dPar, dInv;
        AllocTrainBuf(c, 128u * 64u * 4u, &dW); AllocTrainBuf(c, 128u * 64u * 4u, &dG);
        AllocTrainBuf(c, 128u * 64u * 4u, &dM); AllocTrainBuf(c, 128u * 64u * 4u, &dX);
        AllocTrainBuf(c, 128u * 64u * 4u, &dX2); AllocTrainBuf(c, 64u * 64u * 4u, &dA);
        AllocTrainBuf(c, 64u * 64u * 4u, &dA2); AllocTrainBuf(c, 64u * 64u * 4u, &dB);
        AllocTrainBuf(c, 64u, &dPar); AllocTrainBuf(c, 64u, &dInv);
        uint32_t mrng = 0x12345678u;
        for (int si = 0; si < 2; si++) {
            uint32_t mm = ms[si], nn = ns[si], elems = mm * nn, gdim = (mm <= nn) ? mm : nn;
            float* hG = (float*)malloc(elems * 4u);
            float* hX = (float*)malloc(elems * 4u);
            double* rX = (double*)malloc(elems * sizeof(double));
            double* rX2 = (double*)malloc(elems * sizeof(double));
            double* rA = (double*)malloc((size_t)gdim * gdim * sizeof(double));
            double* rA2 = (double*)malloc((size_t)gdim * gdim * sizeof(double));
            double* rB = (double*)malloc((size_t)gdim * gdim * sizeof(double));
            double ss = 0.0;
            for (uint32_t i = 0; i < elems; i++) {
                mrng ^= mrng << 13; mrng ^= mrng >> 17; mrng ^= mrng << 5;
                hG[i] = ((float)(mrng & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
                rX[i] = (double)hG[i];
                ss += rX[i] * rX[i];
            }
            double inv_r = 1.0 / (sqrt(ss) + 1e-7);
            for (uint32_t i = 0; i < elems; i++) rX[i] *= inv_r;
            UploadTrainBytes(c, hG, elems * 4u, &dG);
            float* hZ = (float*)calloc(elems, 4u);
            UploadTrainBytes(c, hZ, elems * 4u, &dM);
            free(hZ);
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            {
                TrainRC rc = {}; rc.p0 = elems; rc.f0 = 0.0f;
                c->list->SetPipelineState(c->pso_muon_prep);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, dG.va);
                c->list->SetComputeRootUnorderedAccessView(5, dM.va);
                c->list->SetComputeRootUnorderedAccessView(6, dX.va);
                c->list->Dispatch((elems + 63u) / 64u, 1, 1);
                TUavBarrier(c, dX.res);
            }
            {
                uint32_t ng = (elems >= 65536u) ? 8u : ((elems >= 16384u) ? 4u : 1u);
                TrainRC rc = {}; rc.p0 = elems; rc.p1 = ng;
                c->list->SetPipelineState(c->pso_muon_frob_part);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, dX.va);
                c->list->SetComputeRootUnorderedAccessView(5, dPar.va);
                c->list->Dispatch(ng, 1, 1);
                TUavBarrier(c, dPar.res);
                rc.p0 = ng;
                c->list->SetPipelineState(c->pso_muon_frob_inv);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, dPar.va);
                c->list->SetComputeRootUnorderedAccessView(5, dInv.va);
                c->list->Dispatch(1, 1, 1);
                TUavBarrier(c, dInv.res);
                rc.p0 = elems;
                c->list->SetPipelineState(c->pso_muon_scale);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, dInv.va);
                c->list->SetComputeRootUnorderedAccessView(5, dX.va);
                c->list->Dispatch((elems + 63u) / 64u, 1, 1);
                TUavBarrier(c, dX.res);
            }
            const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
            for (int it = 0; it < 5; it++) {
                if (mm <= nn) {
                    DispatchSgemm(c, 0, 1, mm, mm, nn, &dX, &dX, &dA, 1.0f, 0.0f);
                    DispatchSgemm(c, 0, 0, mm, mm, mm, &dA, &dA, &dA2, 1.0f, 0.0f);
                } else {
                    DispatchSgemm(c, 1, 0, nn, nn, mm, &dX, &dX, &dA, 1.0f, 0.0f);
                    DispatchSgemm(c, 0, 0, nn, nn, nn, &dA, &dA, &dA2, 1.0f, 0.0f);
                }
                {
                    TrainRC rc = {}; rc.p0 = gdim * gdim; rc.p1 = 0u; rc.f0 = ns_b; rc.f1 = ns_c;
                    c->list->SetPipelineState(c->pso_muon_axpby);
                    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                    c->list->SetComputeRootShaderResourceView(1, dA.va);
                    c->list->SetComputeRootShaderResourceView(2, dA2.va);
                    c->list->SetComputeRootUnorderedAccessView(5, dB.va);
                    c->list->Dispatch((rc.p0 + 63u) / 64u, 1, 1);
                    TUavBarrier(c, dB.res);
                }
                if (mm <= nn) DispatchSgemm(c, 0, 0, mm, nn, mm, &dB, &dX, &dX2, 1.0f, 0.0f);
                else          DispatchSgemm(c, 0, 0, mm, nn, nn, &dX, &dB, &dX2, 1.0f, 0.0f);
                {
                    TrainRC rc = {}; rc.p0 = elems; rc.p1 = 1u; rc.f0 = ns_a; rc.f1 = 1.0f;
                    c->list->SetPipelineState(c->pso_muon_axpby);
                    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                    c->list->SetComputeRootShaderResourceView(2, dX2.va);
                    c->list->SetComputeRootUnorderedAccessView(5, dX.va);
                    c->list->Dispatch((elems + 63u) / 64u, 1, 1);
                    TUavBarrier(c, dX.res);
                }

                /* CPU FP64 reference */
                for (uint32_t i = 0; i < gdim; i++) for (uint32_t j = 0; j < gdim; j++) {
                    double s = 0.0;
                    if (mm <= nn) for (uint32_t k = 0; k < nn; k++) s += rX[i * nn + k] * rX[j * nn + k];
                    else          for (uint32_t k = 0; k < mm; k++) s += rX[k * nn + i] * rX[k * nn + j];
                    rA[i * gdim + j] = s;
                }
                for (uint32_t i = 0; i < gdim; i++) for (uint32_t j = 0; j < gdim; j++) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < gdim; k++) s += rA[i * gdim + k] * rA[k * gdim + j];
                    rA2[i * gdim + j] = s;
                    rB[i * gdim + j] = (double)ns_b * rA[i * gdim + j] + (double)ns_c * s;
                }
                if (mm <= nn) {
                    for (uint32_t i = 0; i < mm; i++) for (uint32_t j = 0; j < nn; j++) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < mm; k++) s += rB[i * mm + k] * rX[k * nn + j];
                        rX2[i * nn + j] = s;
                    }
                } else {
                    for (uint32_t i = 0; i < mm; i++) for (uint32_t j = 0; j < nn; j++) {
                        double s = 0.0;
                        for (uint32_t k = 0; k < nn; k++) s += rX[i * nn + k] * rB[k * nn + j];
                        rX2[i * nn + j] = s;
                    }
                }
                for (uint32_t i = 0; i < elems; i++) rX[i] = (double)ns_a * rX[i] + rX2[i];
            }
            SyncSubmit(c);
            ReadbackTrainBytes(c, &dX, elems * 4u, hX);
            for (uint32_t i = 0; i < elems; i++) {
                float e = fabsf(hX[i] - (float)rX[i]);
                if (e > max_orth_err) max_orth_err = e;
            }
            free(hG); free(hX); free(rX); free(rX2); free(rA); free(rA2); free(rB);
        }
        FreeTrainBuf(&dW); FreeTrainBuf(&dG); FreeTrainBuf(&dM); FreeTrainBuf(&dX); FreeTrainBuf(&dX2);
        FreeTrainBuf(&dA); FreeTrainBuf(&dA2); FreeTrainBuf(&dB); FreeTrainBuf(&dPar); FreeTrainBuf(&dInv);
    }
    printf("  [%s] GCN 1.1 Muon NS5 vs FP64| max_err=%.6f (<1e-3) | ts_freq=%llu Hz\n",
           (!c->device_removed && max_orth_err < 1e-3f && c->ts_freq > 0) ? "PASS" : "FAIL",
           max_orth_err, (unsigned long long)c->ts_freq);

    /* Verify 128x64 NN, NT+D_res, TN accuracy on 512x448x448 and run A/B tile benchmarks */
    float max_err_128x64 = 0.0f;
    if (c->pso_sgemm_nn_128x64 && c->pso_sgemm_nt_128x64 && c->pso_sgemm_tn_128x64) {
        const uint32_t M64 = 512, N64 = 448, K64 = 448;
        size_t bA = (size_t)M64 * K64 * 4u, bB = (size_t)K64 * N64 * 4u, bCD = (size_t)M64 * N64 * 4u;
        float* hA64 = (float*)malloc(bA); float* hB64 = (float*)malloc(bB);
        float* hD64 = (float*)malloc(bCD); float* hC64 = (float*)malloc(bCD);
        for (uint32_t i = 0; i < M64 * K64; i++) hA64[i] = ((float)((i * 31) % 17) - 8.0f) * 0.04f;
        for (uint32_t i = 0; i < K64 * N64; i++) hB64[i] = ((float)((i * 43) % 19) - 9.0f) * 0.04f;
        for (uint32_t i = 0; i < M64 * N64; i++) hD64[i] = ((float)((i * 17) % 23) - 11.0f) * 0.08f;
        TrainBuf dA64, dB64, dD64, dC64;
        AllocTrainBuf(c, bA, &dA64); AllocTrainBuf(c, bB, &dB64);
        AllocTrainBuf(c, bCD, &dD64); AllocTrainBuf(c, bCD, &dC64);
        UploadTrainBytes(c, hA64, bA, &dA64); UploadTrainBytes(c, hB64, bB, &dB64); UploadTrainBytes(c, hD64, bCD, &dD64);

        const uint32_t chk_r[4] = { 0u, 1u, 447u, 511u };
        const uint32_t chk_c[4] = { 0u, 1u, 127u, 447u };
        TrainRC rc = {}; rc.p0 = M64; rc.p1 = N64; rc.p2 = K64; rc.f0 = 1.0f;

        /* NN */
        rc.p4 = 0u; rc.f1 = 0.0f;
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_sgemm_nn_128x64);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, dA64.va);
        c->list->SetComputeRootShaderResourceView(2, dB64.va);
        c->list->SetComputeRootUnorderedAccessView(5, dC64.va);
        c->list->Dispatch((N64 + 63u) / 64u, (M64 + 127u) / 128u, 1u);
        SyncSubmit(c);
        ReadbackTrainBytes(c, &dC64, bCD, hC64);
        for (int ri = 0; ri < 4; ri++) for (int ci = 0; ci < 4; ci++) {
            uint32_t r = chk_r[ri], col = chk_c[ci];
            float ref = 0.0f;
            for (uint32_t k = 0; k < K64; k++) ref += hA64[r * K64 + k] * hB64[k * N64 + col];
            float e = fabsf(hC64[r * N64 + col] - ref);
            if (e > max_err_128x64) max_err_128x64 = e;
        }

        /* NT + D_res */
        rc.p4 = 1u; rc.f1 = 1.0f;
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_sgemm_nt_128x64);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, dA64.va);
        c->list->SetComputeRootShaderResourceView(2, dB64.va);
        c->list->SetComputeRootShaderResourceView(3, dD64.va);
        c->list->SetComputeRootUnorderedAccessView(5, dC64.va);
        c->list->Dispatch((N64 + 63u) / 64u, (M64 + 127u) / 128u, 1u);
        SyncSubmit(c);
        ReadbackTrainBytes(c, &dC64, bCD, hC64);
        for (int ri = 0; ri < 4; ri++) for (int ci = 0; ci < 4; ci++) {
            uint32_t r = chk_r[ri], col = chk_c[ci];
            float ref = hD64[r * N64 + col];
            for (uint32_t k = 0; k < K64; k++) ref += hA64[r * K64 + k] * hB64[col * K64 + k];
            float e = fabsf(hC64[r * N64 + col] - ref);
            if (e > max_err_128x64) max_err_128x64 = e;
        }

        /* TN */
        rc.p4 = 0u; rc.f1 = 0.0f;
        c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        c->list->SetPipelineState(c->pso_sgemm_tn_128x64);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, dA64.va);
        c->list->SetComputeRootShaderResourceView(2, dB64.va);
        c->list->SetComputeRootUnorderedAccessView(5, dC64.va);
        c->list->Dispatch((N64 + 63u) / 64u, (M64 + 127u) / 128u, 1u);
        SyncSubmit(c);
        ReadbackTrainBytes(c, &dC64, bCD, hC64);
        for (int ri = 0; ri < 4; ri++) for (int ci = 0; ci < 4; ci++) {
            uint32_t r = chk_r[ri], col = chk_c[ci];
            float ref = 0.0f;
            for (uint32_t k = 0; k < K64; k++) ref += hA64[k * M64 + r] * hB64[k * N64 + col];
            float e = fabsf(hC64[r * N64 + col] - ref);
            if (e > max_err_128x64) max_err_128x64 = e;
        }
        printf("  [%s] GCN 1.1 SGEMM 128x64 NN/NT+Dres/TN| max_err=%.6f\n",
               (!c->device_removed && max_err_128x64 < 1e-3f) ? "PASS" : "FAIL", max_err_128x64);
        FreeTrainBuf(&dA64); FreeTrainBuf(&dB64); FreeTrainBuf(&dD64); FreeTrainBuf(&dC64);
        free(hA64); free(hB64); free(hD64); free(hC64);

        /* Direct A/B tile comparison (128x128 vs 128x64 vs 64x64) on Shale-25M shapes */
        struct AbShape { const char* tag; int ta, tb; uint32_t m, n, k; };
        const AbShape ab_shapes[6] = {
            { "NT 512x448x1152",   0, 1,  512u,  448u, 1152u },
            { "NT 512x1152x448",   0, 1,  512u, 1152u,  448u },
            { "NN 512x448x1152",   0, 0,  512u,  448u, 1152u },
            { "TN 1152x448x512",   1, 0, 1152u,  448u,  512u },
            { "NT 1024x1024x1024", 0, 1, 1024u, 1024u, 1024u },
            { "TN 448x448x512",    1, 0,  448u,  448u,  512u },
        };
        TrainBuf abA, abB, abC;
        AllocTrainBuf(c, 1024u * 1024u * 4u, &abA);
        AllocTrainBuf(c, 1024u * 1024u * 4u, &abB);
        AllocTrainBuf(c, 1024u * 1024u * 4u, &abC);
        for (int si = 0; si < 6; si++) {
            const AbShape& s = ab_shapes[si];
            double gf[3] = {}, ms[3] = {};
            ID3D12PipelineState* psos3[3] = {
                s.ta ? c->pso_sgemm_tn_128    : (s.tb ? c->pso_sgemm_nt_128    : c->pso_sgemm_nn_128),
                s.ta ? c->pso_sgemm_tn_128x64 : (s.tb ? c->pso_sgemm_nt_128x64 : c->pso_sgemm_nn_128x64),
                s.ta ? c->pso_sgemm_tn        : (s.tb ? c->pso_sgemm_nt        : c->pso_sgemm_nn),
            };
            const uint32_t gx[3] = { (s.n + 127u) / 128u, (s.n + 63u) / 64u, (s.n + 63u) / 64u };
            const uint32_t gy[3] = { (s.m + 127u) / 128u, (s.m + 127u) / 128u, (s.m + 63u) / 64u };
            TrainRC abrc = {}; abrc.p0 = s.m; abrc.p1 = s.n; abrc.p2 = s.k; abrc.f0 = 1.0f; abrc.f1 = 0.0f;
            for (int k = 0; k < 3; k++) {
                c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
                c->list->SetPipelineState(psos3[k]);
                c->list->SetComputeRoot32BitConstants(0, 8, &abrc, 0);
                c->list->SetComputeRootShaderResourceView(1, abA.va);
                c->list->SetComputeRootShaderResourceView(2, abB.va);
                c->list->SetComputeRootUnorderedAccessView(5, abC.va);
                c->list->Dispatch(gx[k], gy[k], 1u);
                SyncSubmit(c);
                double ta0 = sil_now_sec();
                for (int it = 0; it < 5; it++) {
                    c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
                    c->list->SetPipelineState(psos3[k]);
                    c->list->SetComputeRoot32BitConstants(0, 8, &abrc, 0);
                    c->list->SetComputeRootShaderResourceView(1, abA.va);
                    c->list->SetComputeRootShaderResourceView(2, abB.va);
                    c->list->SetComputeRootUnorderedAccessView(5, abC.va);
                    c->list->Dispatch(gx[k], gy[k], 1u);
                    SyncSubmit(c);
                }
                double dt_ab = (sil_now_sec() - ta0) / 5.0;
                ms[k] = dt_ab * 1000.0;
                gf[k] = (2.0 * (double)s.m * (double)s.n * (double)s.k) / (dt_ab * 1e9);
            }
            printf("  [INFO] SGEMM A/B %-17s | 128x128: %6.2f GF (%.2fms) | 128x64: %6.2f GF (%.2fms) | 64x64: %6.2f GF (%.2fms)\n",
                   s.tag, gf[0], ms[0], gf[1], ms[1], gf[2], ms[2]);
        }
        FreeTrainBuf(&abA); FreeTrainBuf(&abB); FreeTrainBuf(&abC);
    }

    bool dev_ok = !c->device_removed;
    FreeTrainBuf(&dA); FreeTrainBuf(&dB); FreeTrainBuf(&dC);
    free(hA); free(hB); free(hC);
    FreeTrainCtx(c);
    return (dev_ok && max_err < 1e-3f && max_err_nt < 1e-3f && max_err_tn < 1e-3f && max_err_tn_b1 < 1e-3f && max_err_128x64 < 1e-3f && max_err_att64 < 1e-4f && max_orth_err < 1e-3f) ? 0 : 1;
}

typedef struct {
    TrainBuf w, dw, m, v, wq;
    size_t   elems;
} GpuParam;

static void AllocParam(D3d12TrainCtx* c, GpuParam* p, size_t elems, const float* init_data, int alloc_q) {
    p->elems = elems;
    size_t bytes = elems * sizeof(float);
    AllocTrainBuf(c, bytes, &p->w);
    AllocTrainBuf(c, bytes, &p->dw);
    AllocTrainBuf(c, bytes, &p->m);
    AllocTrainBuf(c, bytes, &p->v);
    if (alloc_q) AllocTrainBuf(c, bytes, &p->wq);
    if (init_data) UploadTrainBytes(c, init_data, bytes, &p->w);
}

static void FreeParam(GpuParam* p) {
    FreeTrainBuf(&p->w); FreeTrainBuf(&p->dw); FreeTrainBuf(&p->m); FreeTrainBuf(&p->v);
    if (p->wq.res) FreeTrainBuf(&p->wq);
}

static void DispatchZeroEx(D3d12TrainCtx* c, TrainBuf* b, size_t elems, bool barrier) {
    TrainRC rc = {};
    rc.p0 = (uint32_t)elems;
    c->list->SetPipelineState(c->pso_zero);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootUnorderedAccessView(5, b->va);
    c->list->Dispatch((uint32_t)((elems + 255) / 256), 1, 1);
    if (barrier) TUavBarrier(c, b->res);
}

static void DispatchZero(D3d12TrainCtx* c, TrainBuf* b, size_t elems) {
    DispatchZeroEx(c, b, elems, true);
}

static void DispatchAdamW(D3d12TrainCtx* c, GpuParam* p, const TrainBuf* adam_params) {
    TrainRC rc = {};
    rc.p0 = (uint32_t)p->elems;
    c->list->SetPipelineState(c->pso_adamw);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootShaderResourceView(1, adam_params->va);
    c->list->SetComputeRootUnorderedAccessView(5, p->w.va);
    c->list->SetComputeRootUnorderedAccessView(6, p->dw.va);
    c->list->SetComputeRootUnorderedAccessView(7, p->m.va);
    c->list->SetComputeRootUnorderedAccessView(8, p->v.va);
    c->list->Dispatch((uint32_t)((p->elems + 1023) / 1024), 1, 1);
}

static void DispatchMuonNS5(D3d12TrainCtx* c, GpuParam* p, uint32_t M, uint32_t N, float lr, float wd,
                            TrainBuf* mu_X, TrainBuf* mu_X2, TrainBuf* mu_A, TrainBuf* mu_A2, TrainBuf* mu_B,
                            TrainBuf* mu_partial, TrainBuf* mu_inv) {
    uint32_t elems = M * N;
    uint32_t gdim = (M <= N) ? M : N;
    {
        TrainRC rc = {}; rc.p0 = elems; rc.f0 = 0.95f;
        c->list->SetPipelineState(c->pso_muon_prep);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, p->dw.va);
        c->list->SetComputeRootUnorderedAccessView(5, p->m.va);
        c->list->SetComputeRootUnorderedAccessView(6, mu_X->va);
        c->list->Dispatch((elems + 63u) / 64u, 1, 1);
        ID3D12Resource* pr[2] = { p->m.res, mu_X->res };
        TUavBarrierBatch(c, pr, 2);
    }
    {
        uint32_t ng = (elems >= 65536u) ? 8u : ((elems >= 16384u) ? 4u : 1u);
        TrainRC rc = {}; rc.p0 = elems; rc.p1 = ng;
        c->list->SetPipelineState(c->pso_muon_frob_part);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, mu_X->va);
        c->list->SetComputeRootUnorderedAccessView(5, mu_partial->va);
        c->list->Dispatch(ng, 1, 1);
        TUavBarrier(c, mu_partial->res);

        rc.p0 = ng;
        c->list->SetPipelineState(c->pso_muon_frob_inv);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, mu_partial->va);
        c->list->SetComputeRootUnorderedAccessView(5, mu_inv->va);
        c->list->Dispatch(1, 1, 1);
        TUavBarrier(c, mu_inv->res);

        rc.p0 = elems;
        c->list->SetPipelineState(c->pso_muon_scale);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, mu_inv->va);
        c->list->SetComputeRootUnorderedAccessView(5, mu_X->va);
        c->list->Dispatch((elems + 63u) / 64u, 1, 1);
        TUavBarrier(c, mu_X->res);
    }
    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    for (int it = 0; it < 5; it++) {
        if (M <= N) {
            DispatchSgemm(c, 0, 1, M, M, N, mu_X, mu_X, mu_A, 1.0f, 0.0f);
            DispatchSgemm(c, 0, 0, M, M, M, mu_A, mu_A, mu_A2, 1.0f, 0.0f);
        } else {
            DispatchSgemm(c, 1, 0, N, N, M, mu_X, mu_X, mu_A, 1.0f, 0.0f);
            DispatchSgemm(c, 0, 0, N, N, N, mu_A, mu_A, mu_A2, 1.0f, 0.0f);
        }
        {
            TrainRC rc = {}; rc.p0 = gdim * gdim; rc.p1 = 0u; rc.f0 = ns_b; rc.f1 = ns_c;
            c->list->SetPipelineState(c->pso_muon_axpby);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, mu_A->va);
            c->list->SetComputeRootShaderResourceView(2, mu_A2->va);
            c->list->SetComputeRootUnorderedAccessView(5, mu_B->va);
            c->list->Dispatch((rc.p0 + 63u) / 64u, 1, 1);
            TUavBarrier(c, mu_B->res);
        }
        if (M <= N) DispatchSgemm(c, 0, 0, M, N, M, mu_B, mu_X, mu_X2, 1.0f, 0.0f);
        else        DispatchSgemm(c, 0, 0, M, N, N, mu_X, mu_B, mu_X2, 1.0f, 0.0f);
        {
            TrainRC rc = {}; rc.p0 = elems; rc.p1 = 1u; rc.f0 = ns_a; rc.f1 = 1.0f;
            c->list->SetPipelineState(c->pso_muon_axpby);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(2, mu_X2->va);
            c->list->SetComputeRootUnorderedAccessView(5, mu_X->va);
            c->list->Dispatch((elems + 63u) / 64u, 1, 1);
            TUavBarrier(c, mu_X->res);
        }
    }
    uint32_t max_dim = (M > N) ? M : N;
    float rms_scale = 0.2f * sqrtf((float)max_dim);
    TrainRC rc = {}; rc.p0 = elems; rc.f0 = lr * rms_scale; rc.f1 = 1.0f - lr * wd;
    c->list->SetPipelineState(c->pso_muon_apply);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootShaderResourceView(1, mu_X->va);
    c->list->SetComputeRootUnorderedAccessView(5, p->w.va);
    c->list->Dispatch((elems + 63u) / 64u, 1, 1);
    TUavBarrier(c, p->w.res);
}

#define D3D12_CKPT_MAGIC   0x4B434C53u /* "SLCK" */
#define D3D12_CKPT_VERSION 1u
typedef struct {
    uint32_t  magic;
    uint32_t  version;
    SilConfig cfg;
    int32_t   step;
    int32_t   total_steps;
    int32_t   qat_t158;
    int32_t   lr_sched;
    uint32_t  rng_state;
    double    best_val_loss;
    double    total_elapsed_sec;
} D3d12CkptHeader;

static int WriteCkptParam(FILE* f, D3d12TrainCtx* c, const GpuParam* p, float* tmp) {
    uint64_t bytes = (uint64_t)p->elems * sizeof(float);
    const TrainBuf* bufs[3] = { &p->w, &p->m, &p->v };
    for (int i = 0; i < 3; i++) {
        if (!ReadbackTrainBytes(c, bufs[i], bytes, tmp)) return -1;
        if (fwrite(tmp, sizeof(float), p->elems, f) != p->elems) return -1;
    }
    return 0;
}

static int ReadCkptParam(FILE* f, D3d12TrainCtx* c, GpuParam* p, float* tmp) {
    uint64_t bytes = (uint64_t)p->elems * sizeof(float);
    TrainBuf* bufs[3] = { &p->w, &p->m, &p->v };
    for (int i = 0; i < 3; i++) {
        if (fread(tmp, sizeof(float), p->elems, f) != p->elems) return -1;
        if (!UploadTrainBytes(c, tmp, bytes, bufs[i])) return -1;
    }
    return 0;
}

/* =========================================================================
 * Multi-Core Jaguar AVX1 CPU Microbatch Trainer (Hybrid GPU+CPU Data Parallel)
 * ========================================================================= */
#define CPU_TRAIN_MAX_THREADS 5

typedef void (*CpuTrainFn)(void* ctx, int tid, int nthreads);

struct LayerParamOffs { size_t ra, rf, wq, wk, wv, wo, w1, w3, w2; };
struct ParamOffs {
    size_t emb, rms_f, total_bytes;
    LayerParamOffs L[64];
};

static void ComputeParamOffs(const SilConfig* cfg, ParamOffs* po) {
    int d = cfg->d_model, ff = cfg->d_ff, qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    size_t off = 0;
    auto add_off = [&](size_t elems) -> size_t {
        size_t cur = off;
        off += (elems * sizeof(float) + 255u) & ~255u;
        return cur;
    };
    po->emb = add_off((size_t)cfg->vocab_size * d);
    po->rms_f = add_off((size_t)d);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        po->L[l].ra = add_off((size_t)d);
        po->L[l].rf = add_off((size_t)d);
        po->L[l].wq = add_off((size_t)qd * d);
        po->L[l].wk = add_off((size_t)kvd * d);
        po->L[l].wv = add_off((size_t)kvd * d);
        po->L[l].wo = add_off((size_t)d * qd);
        po->L[l].w1 = add_off((size_t)ff * d);
        po->L[l].w3 = add_off((size_t)ff * d);
        po->L[l].w2 = add_off((size_t)d * ff);
    }
    po->total_bytes = off;
}

struct CpuTrainLayer {
    float *rms_att_w, *rms_att_dw;
    float *rms_ffn_w, *rms_ffn_dw;
    float *wq_w, *wq_q, *wq_dw;
    float *wk_w, *wk_q, *wk_dw;
    float *wv_w, *wv_q, *wv_dw;
    float *wo_w, *wo_q, *wo_dw;
    float *w1_w, *w1_q, *w1_dw;
    float *w3_w, *w3_q, *w3_dw;
    float *w2_w, *w2_q, *w2_dw;
    float *x_in, *x_att, *inv_att, *q, *k, *v, *probs, *att_out, *x_mid, *x_ffn, *inv_ffn, *h1, *h3, *glu;
};

struct CpuTrainCtx {
    const SilConfig* cfg;
    int B, S, N_tok, qat, grad_accum;
    int n_threads;
    SilThread    coord_th;
    SilThread    workers[CPU_TRAIN_MAX_THREADS];
    HANDLE       coord_start_ev;
    HANDLE       coord_done_ev;
    HANDLE       worker_wake_ev;
    SilAtomic32  job_seq;
    SilAtomic32  shutdown;
    CpuTrainFn   cur_fn;
    void*        cur_ctx;
    uint8_t      _pad0[64];
    SilAtomic32  done_count;
    uint8_t      _pad1[64];

    ParamOffs    po;
    uint8_t*     w_base;
    uint8_t*     dw_base;
    int          dw_is_external;

    float *rcos, *rsin;
    float *emb_w, *emb_dw;
    float *rms_f_w, *rms_f_dw;
    float *dw_scratch; /* CPU_TRAIN_MAX_THREADS * d for lock-free rmsnorm_bwd */
    CpuTrainLayer* L;
    float *x_final, *x_norm, *inv_final, *logits, *losses;
    float *dx, *d_tmp, *dq, *dk, *dv, *d_attn_dot, *d_h1, *d_h3, *d_glu;

    /* Per-step microbatch slice & sub-timers */
    const int32_t* h_in_all;
    const int32_t* h_tgt_all;
    int    ga_start;
    int    ga_count;
    int    step_qat;
    double loss_sum;
    double elapsed_ms;
    double t_sgemm_ms;
    double t_ce_ms;
    double t_attn_ms;
    double t_other_ms;
};

static SilThreadRet SIL_THREAD_CALL cpu_train_worker_proc(void* param) {
    struct WArg { CpuTrainCtx* owner; int tid; }* wa = (struct WArg*)param;
    CpuTrainCtx* ct = wa->owner;
    int tid = wa->tid;
    int32_t last_seq = 0;
    for (;;) {
        int spin = 0;
        while (sil_atomic_load(&ct->job_seq) == last_seq) {
            if (sil_atomic_load(&ct->shutdown)) return (SilThreadRet)0;
            if (spin < 2048) {
                sil_cpu_pause();
                spin++;
            } else {
                WaitForSingleObject(ct->worker_wake_ev, 1);
            }
        }
        if (sil_atomic_load(&ct->shutdown)) return (SilThreadRet)0;
        last_seq = sil_atomic_load(&ct->job_seq);
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_BEGIN();
#endif
        ct->cur_fn(ct->cur_ctx, tid, ct->n_threads);
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_END(tid);
#endif
        sil_atomic_inc(&ct->done_count);
    }
}

static void cpu_train_par(CpuTrainCtx* ct, CpuTrainFn fn, void* ctx) {
    if (ct->n_threads <= 1) {
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_BEGIN();
#endif
        fn(ctx, 0, 1);
#if SIL_HAVE_JAGUAR
        SIL_JAGUAR_TIME_END(0);
#endif
        return;
    }
    ct->cur_fn = fn;
    ct->cur_ctx = ctx;
    sil_atomic_store(&ct->done_count, 0);
    sil_mem_barrier();
    sil_atomic_inc(&ct->job_seq);
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_BEGIN();
#endif
    fn(ctx, 0, ct->n_threads);
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_END(0);
#endif
    int32_t target = (int32_t)(ct->n_threads - 1);
    int spin = 0;
    while (sil_atomic_load(&ct->done_count) < target) {
        sil_cpu_pause();
        if ((++spin & 4095) == 0) Sleep(0);
    }
}

#if SIL_HAVE_X86_AVX1
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

static inline __m256 fast_exp256_avx1(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-88.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    __m256 z = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(z, _mm256_set1_ps(0.693145751953125f)));
    r = _mm256_sub_ps(r, _mm256_mul_ps(z, _mm256_set1_ps(1.4286068203094172e-6f)));
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(5.0000001201e-1f));
    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 poly = _mm256_add_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(r, _mm256_mul_ps(p, r2)));
    __m256i ki = _mm256_cvttps_epi32(z);
    __m128i k_lo = _mm256_castsi256_si128(ki);
    __m128i k_hi = _mm256_extractf128_si256(ki, 1);
    __m128i bias = _mm_set1_epi32(127);
    k_lo = _mm_slli_epi32(_mm_add_epi32(k_lo, bias), 23);
    k_hi = _mm_slli_epi32(_mm_add_epi32(k_hi, bias), 23);
    __m256i pow2 = _mm256_insertf128_si256(_mm256_castsi128_si256(k_lo), k_hi, 1);
    return _mm256_mul_ps(poly, _mm256_castsi256_ps(pow2));
}
#endif

struct CpuSgemmTask {
    int ta, tb;
    int M, N, K;
    const float *A, *B;
    float *C;
    float alpha, beta;
};

static inline void store_acc8(float* dst, __m256 acc, float alpha, float beta) {
#if SIL_HAVE_X86_AVX1
    __m256 v = _mm256_mul_ps(acc, _mm256_set1_ps(alpha));
    if (beta == 1.0f) {
        v = _mm256_add_ps(_mm256_loadu_ps(dst), v);
    } else if (beta != 0.0f) {
        v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(dst), _mm256_set1_ps(beta)), v);
    }
    _mm256_storeu_ps(dst, v);
#else
    (void)dst; (void)acc; (void)alpha; (void)beta;
#endif
}

static void cpu_sgemm_worker(void* vctx, int tid, int nthreads) {
    CpuSgemmTask* p = (CpuSgemmTask*)vctx;
    int M = p->M, N = p->N, K = p->K;
    float alpha = p->alpha, beta = p->beta;
    int m0 = (M * tid) / nthreads;
    int m1 = (M * (tid + 1)) / nthreads;

    if (!p->ta && p->tb) {
        /* NT: L2-blocked (NB=48) + 3x3 register-blocked AVX1 (9 accs + 3 B + 1 A = 13 YMM, zero spill) */
        const int NB = 48;
        for (int nb = 0; nb < N; nb += NB) {
            int n_end = (nb + NB < N) ? (nb + NB) : N;
            int m = m0;
#if SIL_HAVE_X86_AVX1
            for (; m + 3 <= m1; m += 3) {
                const float* a0 = p->A + (size_t)m * K;
                const float* a1 = a0 + K;
                const float* a2 = a1 + K;
                float* c0 = p->C + (size_t)m * N;
                float* c1 = c0 + N;
                float* c2 = c1 + N;
                int n = nb;
                for (; n + 3 <= n_end; n += 3) {
                    const float* b0 = p->B + (size_t)n * K;
                    const float* b1 = b0 + K;
                    const float* b2 = b1 + K;
                    __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps(), s02 = _mm256_setzero_ps();
                    __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(), s12 = _mm256_setzero_ps();
                    __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps(), s22 = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 8 <= K; k += 8) {
                        __m256 vb0 = _mm256_loadu_ps(b0 + k);
                        __m256 vb1 = _mm256_loadu_ps(b1 + k);
                        __m256 vb2 = _mm256_loadu_ps(b2 + k);
                        __m256 va0 = _mm256_loadu_ps(a0 + k);
                        s00 = _mm256_add_ps(s00, _mm256_mul_ps(va0, vb0));
                        s01 = _mm256_add_ps(s01, _mm256_mul_ps(va0, vb1));
                        s02 = _mm256_add_ps(s02, _mm256_mul_ps(va0, vb2));
                        __m256 va1 = _mm256_loadu_ps(a1 + k);
                        s10 = _mm256_add_ps(s10, _mm256_mul_ps(va1, vb0));
                        s11 = _mm256_add_ps(s11, _mm256_mul_ps(va1, vb1));
                        s12 = _mm256_add_ps(s12, _mm256_mul_ps(va1, vb2));
                        __m256 va2 = _mm256_loadu_ps(a2 + k);
                        s20 = _mm256_add_ps(s20, _mm256_mul_ps(va2, vb0));
                        s21 = _mm256_add_ps(s21, _mm256_mul_ps(va2, vb1));
                        s22 = _mm256_add_ps(s22, _mm256_mul_ps(va2, vb2));
                    }
                    float r00 = hsum256_ps(s00), r01 = hsum256_ps(s01), r02 = hsum256_ps(s02);
                    float r10 = hsum256_ps(s10), r11 = hsum256_ps(s11), r12 = hsum256_ps(s12);
                    float r20 = hsum256_ps(s20), r21 = hsum256_ps(s21), r22 = hsum256_ps(s22);
                    for (; k < K; k++) {
                        float bv0 = b0[k], bv1 = b1[k], bv2 = b2[k];
                        r00 += a0[k] * bv0; r01 += a0[k] * bv1; r02 += a0[k] * bv2;
                        r10 += a1[k] * bv0; r11 += a1[k] * bv1; r12 += a1[k] * bv2;
                        r20 += a2[k] * bv0; r21 += a2[k] * bv1; r22 += a2[k] * bv2;
                    }
                    if (beta != 0.0f) {
                        c0[n] = beta * c0[n] + alpha * r00; c0[n+1] = beta * c0[n+1] + alpha * r01; c0[n+2] = beta * c0[n+2] + alpha * r02;
                        c1[n] = beta * c1[n] + alpha * r10; c1[n+1] = beta * c1[n+1] + alpha * r11; c1[n+2] = beta * c1[n+2] + alpha * r12;
                        c2[n] = beta * c2[n] + alpha * r20; c2[n+1] = beta * c2[n+1] + alpha * r21; c2[n+2] = beta * c2[n+2] + alpha * r22;
                    } else {
                        c0[n] = alpha * r00; c0[n+1] = alpha * r01; c0[n+2] = alpha * r02;
                        c1[n] = alpha * r10; c1[n+1] = alpha * r11; c1[n+2] = alpha * r12;
                        c2[n] = alpha * r20; c2[n+1] = alpha * r21; c2[n+2] = alpha * r22;
                    }
                }
                for (; n < n_end; n++) {
                    const float* b0 = p->B + (size_t)n * K;
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 8 <= K; k += 8) {
                        __m256 vb = _mm256_loadu_ps(b0 + k);
                        s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(a0 + k), vb));
                        s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(a1 + k), vb));
                        s2 = _mm256_add_ps(s2, _mm256_mul_ps(_mm256_loadu_ps(a2 + k), vb));
                    }
                    float r0 = hsum256_ps(s0), r1 = hsum256_ps(s1), r2 = hsum256_ps(s2);
                    for (; k < K; k++) {
                        float bv = b0[k];
                        r0 += a0[k] * bv; r1 += a1[k] * bv; r2 += a2[k] * bv;
                    }
                    if (beta != 0.0f) {
                        c0[n] = beta * c0[n] + alpha * r0; c1[n] = beta * c1[n] + alpha * r1; c2[n] = beta * c2[n] + alpha * r2;
                    } else {
                        c0[n] = alpha * r0; c1[n] = alpha * r1; c2[n] = alpha * r2;
                    }
                }
            }
#endif
            for (; m < m1; m++) {
                const float* arow = p->A + (size_t)m * K;
                float* crow = p->C + (size_t)m * N;
                for (int n = nb; n < n_end; n++) {
                    const float* brow = p->B + (size_t)n * K;
                    float sum = 0.0f;
                    int k = 0;
#if SIL_HAVE_X86_AVX1
                    __m256 vsum = _mm256_setzero_ps();
                    for (; k + 8 <= K; k += 8) {
                        vsum = _mm256_add_ps(vsum, _mm256_mul_ps(_mm256_loadu_ps(arow + k), _mm256_loadu_ps(brow + k)));
                    }
                    sum = hsum256_ps(vsum);
#endif
                    for (; k < K; k++) sum += arow[k] * brow[k];
                    crow[n] = (beta != 0.0f) ? (beta * crow[n] + alpha * sum) : (alpha * sum);
                }
            }
        }
    } else if (!p->ta && !p->tb) {
        /* NN: n-outer (16-col) + K-blocked (KB=256) keeps B[kb..kb+255, n..n+15] (16KB) L1D-resident across all M */
        const int KB = 256;
        for (int kb = 0; kb < K; kb += KB) {
            int kend = (kb + KB < K) ? (kb + KB) : K;
            float beta_eff = (kb == 0) ? beta : 1.0f;
            int n = 0;
#if SIL_HAVE_X86_AVX1
            for (; n + 16 <= N; n += 16) {
                int m = m0;
                for (; m + 4 <= m1; m += 4) {
                    const float* a0 = p->A + (size_t)m * K;
                    const float* a1 = a0 + K;
                    const float* a2 = a1 + K;
                    const float* a3 = a2 + K;
                    float* c0 = p->C + (size_t)m * N + n;
                    float* c1 = c0 + N;
                    float* c2 = c1 + N;
                    float* c3 = c2 + N;
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                    for (int k = kb; k < kend; k++) {
                        const float* brow = p->B + (size_t)k * N + n;
                        __m256 vb0 = _mm256_loadu_ps(brow);
                        __m256 vb1 = _mm256_loadu_ps(brow + 8);
                        __m256 va0 = _mm256_set1_ps(a0[k]);
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(va0, vb0));
                        c01 = _mm256_add_ps(c01, _mm256_mul_ps(va0, vb1));
                        __m256 va1 = _mm256_set1_ps(a1[k]);
                        c10 = _mm256_add_ps(c10, _mm256_mul_ps(va1, vb0));
                        c11 = _mm256_add_ps(c11, _mm256_mul_ps(va1, vb1));
                        __m256 va2 = _mm256_set1_ps(a2[k]);
                        c20 = _mm256_add_ps(c20, _mm256_mul_ps(va2, vb0));
                        c21 = _mm256_add_ps(c21, _mm256_mul_ps(va2, vb1));
                        __m256 va3 = _mm256_set1_ps(a3[k]);
                        c30 = _mm256_add_ps(c30, _mm256_mul_ps(va3, vb0));
                        c31 = _mm256_add_ps(c31, _mm256_mul_ps(va3, vb1));
                    }
                    store_acc8(c0, c00, alpha, beta_eff); store_acc8(c0 + 8, c01, alpha, beta_eff);
                    store_acc8(c1, c10, alpha, beta_eff); store_acc8(c1 + 8, c11, alpha, beta_eff);
                    store_acc8(c2, c20, alpha, beta_eff); store_acc8(c2 + 8, c21, alpha, beta_eff);
                    store_acc8(c3, c30, alpha, beta_eff); store_acc8(c3 + 8, c31, alpha, beta_eff);
                }
                for (; m < m1; m++) {
                    const float* arow = p->A + (size_t)m * K;
                    float* crow = p->C + (size_t)m * N + n;
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    for (int k = kb; k < kend; k++) {
                        __m256 va = _mm256_set1_ps(arow[k]);
                        const float* brow = p->B + (size_t)k * N + n;
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(va, _mm256_loadu_ps(brow)));
                        c01 = _mm256_add_ps(c01, _mm256_mul_ps(va, _mm256_loadu_ps(brow + 8)));
                    }
                    store_acc8(crow, c00, alpha, beta_eff);
                    store_acc8(crow + 8, c01, alpha, beta_eff);
                }
            }
            for (; n + 8 <= N; n += 8) {
                for (int m = m0; m < m1; m++) {
                    const float* arow = p->A + (size_t)m * K;
                    float* crow = p->C + (size_t)m * N + n;
                    __m256 c00 = _mm256_setzero_ps();
                    for (int k = kb; k < kend; k++) {
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(_mm256_set1_ps(arow[k]), _mm256_loadu_ps(p->B + (size_t)k * N + n)));
                    }
                    store_acc8(crow, c00, alpha, beta_eff);
                }
            }
#endif
            for (; n < N; n++) {
                for (int m = m0; m < m1; m++) {
                    const float* arow = p->A + (size_t)m * K;
                    float* crow = p->C + (size_t)m * N + n;
                    float s = 0.0f;
                    for (int k = kb; k < kend; k++) s += arow[k] * p->B[(size_t)k * N + n];
                    *crow = (beta_eff != 0.0f) ? (beta_eff * (*crow) + alpha * s) : (alpha * s);
                }
            }
        }
    } else {
        /* TN: K-blocked (KB=256) A-panel pack (eliminates 16KB L1D stride misses) + 4x16 register-blocked AVX1 */
        const int KB = 256;
        int m = m0;
#if SIL_HAVE_X86_AVX1
        for (; m + 4 <= m1; m += 4) {
            float* c0 = p->C + (size_t)m * N;
            float* c1 = c0 + N;
            float* c2 = c1 + N;
            float* c3 = c2 + N;
            for (int kb = 0; kb < K; kb += KB) {
                int klen = (kb + KB <= K) ? KB : (K - kb);
                float apack[256 * 4];
                for (int kk = 0; kk < klen; kk++) {
                    const float* ar = p->A + (size_t)(kb + kk) * M + m;
                    apack[kk * 4 + 0] = ar[0];
                    apack[kk * 4 + 1] = ar[1];
                    apack[kk * 4 + 2] = ar[2];
                    apack[kk * 4 + 3] = ar[3];
                }
                float beta_eff = (kb == 0) ? beta : 1.0f;
                int n = 0;
                for (; n + 16 <= N; n += 16) {
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                    for (int kk = 0; kk < klen; kk++) {
                        const float* brow = p->B + (size_t)(kb + kk) * N + n;
                        __m256 vb0 = _mm256_loadu_ps(brow);
                        __m256 vb1 = _mm256_loadu_ps(brow + 8);
                        const float* ap = apack + kk * 4;
                        __m256 va0 = _mm256_set1_ps(ap[0]);
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(va0, vb0));
                        c01 = _mm256_add_ps(c01, _mm256_mul_ps(va0, vb1));
                        __m256 va1 = _mm256_set1_ps(ap[1]);
                        c10 = _mm256_add_ps(c10, _mm256_mul_ps(va1, vb0));
                        c11 = _mm256_add_ps(c11, _mm256_mul_ps(va1, vb1));
                        __m256 va2 = _mm256_set1_ps(ap[2]);
                        c20 = _mm256_add_ps(c20, _mm256_mul_ps(va2, vb0));
                        c21 = _mm256_add_ps(c21, _mm256_mul_ps(va2, vb1));
                        __m256 va3 = _mm256_set1_ps(ap[3]);
                        c30 = _mm256_add_ps(c30, _mm256_mul_ps(va3, vb0));
                        c31 = _mm256_add_ps(c31, _mm256_mul_ps(va3, vb1));
                    }
                    store_acc8(c0 + n, c00, alpha, beta_eff); store_acc8(c0 + n + 8, c01, alpha, beta_eff);
                    store_acc8(c1 + n, c10, alpha, beta_eff); store_acc8(c1 + n + 8, c11, alpha, beta_eff);
                    store_acc8(c2 + n, c20, alpha, beta_eff); store_acc8(c2 + n + 8, c21, alpha, beta_eff);
                    store_acc8(c3 + n, c30, alpha, beta_eff); store_acc8(c3 + n + 8, c31, alpha, beta_eff);
                }
                for (; n + 8 <= N; n += 8) {
                    __m256 c00 = _mm256_setzero_ps(), c10 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c30 = _mm256_setzero_ps();
                    for (int kk = 0; kk < klen; kk++) {
                        __m256 vb0 = _mm256_loadu_ps(p->B + (size_t)(kb + kk) * N + n);
                        const float* ap = apack + kk * 4;
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(_mm256_set1_ps(ap[0]), vb0));
                        c10 = _mm256_add_ps(c10, _mm256_mul_ps(_mm256_set1_ps(ap[1]), vb0));
                        c20 = _mm256_add_ps(c20, _mm256_mul_ps(_mm256_set1_ps(ap[2]), vb0));
                        c30 = _mm256_add_ps(c30, _mm256_mul_ps(_mm256_set1_ps(ap[3]), vb0));
                    }
                    store_acc8(c0 + n, c00, alpha, beta_eff); store_acc8(c1 + n, c10, alpha, beta_eff);
                    store_acc8(c2 + n, c20, alpha, beta_eff); store_acc8(c3 + n, c30, alpha, beta_eff);
                }
                for (; n < N; n++) {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (int kk = 0; kk < klen; kk++) {
                        float bv = p->B[(size_t)(kb + kk) * N + n];
                        const float* ap = apack + kk * 4;
                        s0 += ap[0] * bv; s1 += ap[1] * bv; s2 += ap[2] * bv; s3 += ap[3] * bv;
                    }
                    c0[n] = (beta_eff != 0.0f) ? (beta_eff * c0[n] + alpha * s0) : (alpha * s0);
                    c1[n] = (beta_eff != 0.0f) ? (beta_eff * c1[n] + alpha * s1) : (alpha * s1);
                    c2[n] = (beta_eff != 0.0f) ? (beta_eff * c2[n] + alpha * s2) : (alpha * s2);
                    c3[n] = (beta_eff != 0.0f) ? (beta_eff * c3[n] + alpha * s3) : (alpha * s3);
                }
            }
        }
#endif
        for (; m < m1; m++) {
            float* crow = p->C + (size_t)m * N;
            for (int kb = 0; kb < K; kb += KB) {
                int klen = (kb + KB <= K) ? KB : (K - kb);
                float apack[256];
                for (int kk = 0; kk < klen; kk++) apack[kk] = p->A[(size_t)(kb + kk) * M + m];
                float beta_eff = (kb == 0) ? beta : 1.0f;
                int n = 0;
#if SIL_HAVE_X86_AVX1
                for (; n + 16 <= N; n += 16) {
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    for (int kk = 0; kk < klen; kk++) {
                        __m256 va = _mm256_set1_ps(apack[kk]);
                        const float* brow = p->B + (size_t)(kb + kk) * N + n;
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(va, _mm256_loadu_ps(brow)));
                        c01 = _mm256_add_ps(c01, _mm256_mul_ps(va, _mm256_loadu_ps(brow + 8)));
                    }
                    store_acc8(crow + n, c00, alpha, beta_eff);
                    store_acc8(crow + n + 8, c01, alpha, beta_eff);
                }
                for (; n + 8 <= N; n += 8) {
                    __m256 c00 = _mm256_setzero_ps();
                    for (int kk = 0; kk < klen; kk++) {
                        c00 = _mm256_add_ps(c00, _mm256_mul_ps(_mm256_set1_ps(apack[kk]), _mm256_loadu_ps(p->B + (size_t)(kb + kk) * N + n)));
                    }
                    store_acc8(crow + n, c00, alpha, beta_eff);
                }
#endif
                for (; n < N; n++) {
                    float s = 0.0f;
                    for (int kk = 0; kk < klen; kk++) s += apack[kk] * p->B[(size_t)(kb + kk) * N + n];
                    crow[n] = (beta_eff != 0.0f) ? (beta_eff * crow[n] + alpha * s) : (alpha * s);
                }
            }
        }
    }
}

static void cpu_sgemm(CpuTrainCtx* ct, int ta, int tb, int M, int N, int K,
                      const float* A, const float* B, float* C, float alpha, float beta) {
    double t0 = sil_now_sec();
    CpuSgemmTask t = { ta, tb, M, N, K, A, B, C, alpha, beta };
    cpu_train_par(ct, cpu_sgemm_worker, &t);
    ct->t_sgemm_ms += (sil_now_sec() - t0) * 1000.0;
}

struct CpuSteTask { const float* w; float* wq; int rows, cols; };
static void cpu_ste_worker(void* vctx, int tid, int nthreads) {
    CpuSteTask* p = (CpuSteTask*)vctx;
    for (int r = tid; r < p->rows; r += nthreads) {
        const float* src = p->w + (size_t)r * p->cols;
        float* dst = p->wq + (size_t)r * p->cols;
        float sa = 0.0f;
        for (int c = 0; c < p->cols; c++) sa += fabsf(src[c]);
        float ma = sa / (float)p->cols;
        float inv = (ma > 1e-8f) ? (1.0f / ma) : 0.0f;
        for (int c = 0; c < p->cols; c++) {
            float v = roundf(src[c] * inv);
            if (v < -1.0f) v = -1.0f;
            if (v > 1.0f) v = 1.0f;
            dst[c] = v * ma;
        }
    }
}
static void cpu_quant_ste(CpuTrainCtx* ct, const float* w, float* wq, int rows, int cols) {
    CpuSteTask t = { w, wq, rows, cols };
    cpu_train_par(ct, cpu_ste_worker, &t);
}

struct CpuZeroTask { uint8_t* ptr; size_t bytes; };
static void cpu_zero_worker(void* vctx, int tid, int nthreads) {
    CpuZeroTask* p = (CpuZeroTask*)vctx;
    size_t b0 = (p->bytes * (size_t)tid) / (size_t)nthreads;
    size_t b1 = (p->bytes * (size_t)(tid + 1)) / (size_t)nthreads;
    if (b1 > b0) memset(p->ptr + b0, 0, b1 - b0);
}

struct CpuCopyTask { uint8_t* dst; const uint8_t* src; size_t bytes; };
static void cpu_copy_worker(void* vctx, int tid, int nthreads) {
    CpuCopyTask* p = (CpuCopyTask*)vctx;
    size_t b0 = (p->bytes * (size_t)tid) / (size_t)nthreads;
    size_t b1 = (p->bytes * (size_t)(tid + 1)) / (size_t)nthreads;
    if (b1 > b0) memcpy(p->dst + b0, p->src + b0, b1 - b0);
}

struct CpuEmbedFwdTask { const int32_t* toks; const float* emb_w; float* dst; int N, d, V; };
static void cpu_embed_fwd_worker(void* vctx, int tid, int nthreads) {
    CpuEmbedFwdTask* p = (CpuEmbedFwdTask*)vctx;
    for (int t = tid; t < p->N; t += nthreads) {
        int tok = p->toks[t];
        float* drow = p->dst + (size_t)t * p->d;
        if (tok >= 0 && tok < p->V) memcpy(drow, p->emb_w + (size_t)tok * p->d, (size_t)p->d * sizeof(float));
        else memset(drow, 0, (size_t)p->d * sizeof(float));
    }
}

struct CpuRmsFwdTask { const float* x; const float* w; float* y; float* inv_out; int N, d; float eps; };
static void cpu_rmsnorm_fwd_worker(void* vctx, int tid, int nthreads) {
    CpuRmsFwdTask* p = (CpuRmsFwdTask*)vctx;
    int d = p->d;
    for (int t = tid; t < p->N; t += nthreads) {
        const float* xr = p->x + (size_t)t * d;
        float* yr = p->y + (size_t)t * d;
        float ss = 0.0f;
        int i = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vss = _mm256_setzero_ps();
        for (; i + 8 <= d; i += 8) {
            __m256 vx = _mm256_loadu_ps(xr + i);
            vss = _mm256_add_ps(vss, _mm256_mul_ps(vx, vx));
        }
        ss = hsum256_ps(vss);
#endif
        for (; i < d; i++) ss += xr[i] * xr[i];
        float inv = 1.0f / sqrtf(ss / (float)d + p->eps);
        p->inv_out[t] = inv;
        i = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vinv = _mm256_set1_ps(inv);
        for (; i + 8 <= d; i += 8) {
            __m256 vx = _mm256_loadu_ps(xr + i);
            __m256 vw = _mm256_loadu_ps(p->w + i);
            _mm256_storeu_ps(yr + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
#endif
        for (; i < d; i++) yr[i] = xr[i] * inv * p->w[i];
    }
}
static void cpu_rmsnorm_fwd(CpuTrainCtx* ct, const float* x, const float* w, float* y, float* inv_out, int N, int d, float eps) {
    CpuRmsFwdTask t = { x, w, y, inv_out, N, d, eps };
    cpu_train_par(ct, cpu_rmsnorm_fwd_worker, &t);
}

struct CpuRmsBwdTask { const float* dy; const float* x; const float* w; const float* inv_r; float* dx; float* dw_scratch; int N, d; };
static void cpu_rmsnorm_bwd_worker(void* vctx, int tid, int nthreads) {
    CpuRmsBwdTask* p = (CpuRmsBwdTask*)vctx;
    int d = p->d;
    float* dw_loc = p->dw_scratch + (size_t)tid * d;
    memset(dw_loc, 0, (size_t)d * sizeof(float));
    int t0 = (p->N * tid) / nthreads;
    int t1 = (p->N * (tid + 1)) / nthreads;
    for (int t = t0; t < t1; t++) {
        const float* dyr = p->dy + (size_t)t * d;
        const float* xr = p->x + (size_t)t * d;
        float* dxr = p->dx + (size_t)t * d;
        float inv = p->inv_r[t];
        float dot = 0.0f;
        int i = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vdot = _mm256_setzero_ps();
        for (; i + 8 <= d; i += 8) {
            __m256 vdy = _mm256_loadu_ps(dyr + i);
            __m256 vw = _mm256_loadu_ps(p->w + i);
            __m256 vx = _mm256_loadu_ps(xr + i);
            vdot = _mm256_add_ps(vdot, _mm256_mul_ps(_mm256_mul_ps(vdy, vw), vx));
        }
        dot = hsum256_ps(vdot);
#endif
        for (; i < d; i++) dot += dyr[i] * p->w[i] * xr[i];
        float coeff = (dot * inv * inv) / (float)d;
        i = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vinv = _mm256_set1_ps(inv);
        __m256 vcoeff = _mm256_set1_ps(coeff);
        for (; i + 8 <= d; i += 8) {
            __m256 vdy = _mm256_loadu_ps(dyr + i);
            __m256 vw = _mm256_loadu_ps(p->w + i);
            __m256 vx = _mm256_loadu_ps(xr + i);
            __m256 vdx = _mm256_loadu_ps(dxr + i);
            __m256 term = _mm256_sub_ps(_mm256_mul_ps(vdy, vw), _mm256_mul_ps(vx, vcoeff));
            _mm256_storeu_ps(dxr + i, _mm256_add_ps(vdx, _mm256_mul_ps(vinv, term)));
            __m256 vdw = _mm256_loadu_ps(dw_loc + i);
            _mm256_storeu_ps(dw_loc + i, _mm256_add_ps(vdw, _mm256_mul_ps(_mm256_mul_ps(vdy, vx), vinv)));
        }
#endif
        for (; i < d; i++) {
            dxr[i] += inv * (dyr[i] * p->w[i] - xr[i] * coeff);
            dw_loc[i] += dyr[i] * xr[i] * inv;
        }
    }
}
static void cpu_rmsnorm_bwd(CpuTrainCtx* ct, const float* dy, const float* x, const float* w, const float* inv_r,
                            float* dx, float* dw, int N, int d) {
    CpuRmsBwdTask t = { dy, x, w, inv_r, dx, ct->dw_scratch, N, d };
    cpu_train_par(ct, cpu_rmsnorm_bwd_worker, &t);
    for (int tid = 0; tid < ct->n_threads; tid++) {
        const float* src = ct->dw_scratch + (size_t)tid * d;
        for (int i = 0; i < d; i++) dw[i] += src[i];
    }
}

struct CpuRopeTask { float* vec; const float* rcos; const float* rsin; int N, n_heads, hd, S, is_bwd; };
static void cpu_rope_worker(void* vctx, int tid, int nthreads) {
    CpuRopeTask* p = (CpuRopeTask*)vctx;
    int half = p->hd / 2;
    for (int t = tid; t < p->N; t += nthreads) {
        int s = t % p->S;
        const float* c = p->rcos + (size_t)s * half;
        const float* sn = p->rsin + (size_t)s * half;
        for (int h = 0; h < p->n_heads; h++) {
            float* v = p->vec + ((size_t)t * p->n_heads + h) * p->hd;
            for (int j = 0; j < half; j++) {
                float x0 = v[j], x1 = v[j + half];
                float cv = c[j], sv = p->is_bwd ? -sn[j] : sn[j];
                v[j]        = x0 * cv - x1 * sv;
                v[j + half] = x0 * sv + x1 * cv;
            }
        }
    }
}
static void cpu_rope_fwd_bwd(CpuTrainCtx* ct, float* vec, const float* rcos, const float* rsin,
                             int N, int n_heads, int hd, int S, int is_bwd) {
    CpuRopeTask t = { vec, rcos, rsin, N, n_heads, hd, S, is_bwd };
    cpu_train_par(ct, cpu_rope_worker, &t);
}

struct CpuGluFwdTask { const float* h1; const float* h3; float* glu; int total; };
static void cpu_glu_fwd_worker(void* vctx, int tid, int nthreads) {
    CpuGluFwdTask* p = (CpuGluFwdTask*)vctx;
    int i0 = (p->total * tid) / nthreads;
    int i1 = (p->total * (tid + 1)) / nthreads;
    int i = i0;
#if SIL_HAVE_X86_AVX1
    __m256 vzero = _mm256_setzero_ps();
    for (; i + 8 <= i1; i += 8) {
        __m256 vh1 = _mm256_max_ps(vzero, _mm256_loadu_ps(p->h1 + i));
        __m256 vh3 = _mm256_loadu_ps(p->h3 + i);
        _mm256_storeu_ps(p->glu + i, _mm256_mul_ps(_mm256_mul_ps(vh1, vh1), vh3));
    }
#endif
    for (; i < i1; i++) {
        float h1v = p->h1[i];
        float a = (h1v > 0.0f) ? (h1v * h1v) : 0.0f;
        p->glu[i] = a * p->h3[i];
    }
}

struct CpuGluBwdTask { const float* h1; const float* h3; const float* d_glu; float* d_h1; float* d_h3; int total; };
static void cpu_glu_bwd_worker(void* vctx, int tid, int nthreads) {
    CpuGluBwdTask* p = (CpuGluBwdTask*)vctx;
    int i0 = (p->total * tid) / nthreads;
    int i1 = (p->total * (tid + 1)) / nthreads;
    int i = i0;
#if SIL_HAVE_X86_AVX1
    __m256 vzero = _mm256_setzero_ps();
    __m256 vtwo = _mm256_set1_ps(2.0f);
    for (; i + 8 <= i1; i += 8) {
        __m256 vh1 = _mm256_max_ps(vzero, _mm256_loadu_ps(p->h1 + i));
        __m256 vh3 = _mm256_loadu_ps(p->h3 + i);
        __m256 vdg = _mm256_loadu_ps(p->d_glu + i);
        __m256 va = _mm256_mul_ps(vh1, vh1);
        __m256 vda = _mm256_mul_ps(vtwo, vh1);
        _mm256_storeu_ps(p->d_h1 + i, _mm256_mul_ps(_mm256_mul_ps(vdg, vh3), vda));
        _mm256_storeu_ps(p->d_h3 + i, _mm256_mul_ps(vdg, va));
    }
#endif
    for (; i < i1; i++) {
        float h1v = p->h1[i], h3v = p->h3[i], dg = p->d_glu[i];
        float a = (h1v > 0.0f) ? (h1v * h1v) : 0.0f;
        float da = (h1v > 0.0f) ? (2.0f * h1v) : 0.0f;
        p->d_h1[i] = dg * h3v * da;
        p->d_h3[i] = dg * a;
    }
}

struct CpuCeTask { float* logits; const int32_t* tgts; float* losses; int N, V; float inv_N; };
static void cpu_ce_worker(void* vctx, int tid, int nthreads) {
    CpuCeTask* p = (CpuCeTask*)vctx;
    int V = p->V;
    float inv_N = p->inv_N;
    for (int t = tid; t < p->N; t += nthreads) {
        int tgt = p->tgts[t];
        float* row = p->logits + (size_t)t * V;
        if (tgt < 0 || tgt >= V) {
            memset(row, 0, (size_t)V * sizeof(float));
            p->losses[t] = 0.0f;
            continue;
        }
        float orig_tgt = row[tgt];
        float mx = -1e30f;
        int v = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vmx = _mm256_set1_ps(-1e30f);
        for (; v + 8 <= V; v += 8) vmx = _mm256_max_ps(vmx, _mm256_loadu_ps(row + v));
        float m8[8];
        _mm256_storeu_ps(m8, vmx);
        for (int j = 0; j < 8; j++) if (m8[j] > mx) mx = m8[j];
#endif
        for (; v < V; v++) if (row[v] > mx) mx = row[v];

        float sum = 0.0f;
        v = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vsum = _mm256_setzero_ps();
        __m256 vmx_b = _mm256_set1_ps(mx);
        for (; v + 8 <= V; v += 8) {
            __m256 ve = fast_exp256_avx1(_mm256_sub_ps(_mm256_loadu_ps(row + v), vmx_b));
            _mm256_storeu_ps(row + v, ve);
            vsum = _mm256_add_ps(vsum, ve);
        }
        sum = hsum256_ps(vsum);
#endif
        for (; v < V; v++) {
            float e = expf(row[v] - mx);
            row[v] = e;
            sum += e;
        }
        float lsum = (sum > 1e-12f) ? sum : 1e-12f;
        float scale = inv_N / lsum;
        p->losses[t] = -(orig_tgt - mx - logf(lsum));
        v = 0;
#if SIL_HAVE_X86_AVX1
        __m256 vsc = _mm256_set1_ps(scale);
        for (; v + 8 <= V; v += 8) {
            _mm256_storeu_ps(row + v, _mm256_mul_ps(_mm256_loadu_ps(row + v), vsc));
        }
#endif
        for (; v < V; v++) row[v] *= scale;
        row[tgt] -= inv_N;
    }
}

struct CpuAttnTask {
    CpuTrainCtx* ct;
    CpuTrainLayer* ly;
    int B, S, n_heads, n_kv, hd;
    float scale;
};

static inline float dot_avx1(const float* a, const float* b, int n) {
    float sum = 0.0f;
    int i = 0;
#if SIL_HAVE_X86_AVX1
    __m256 v = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    sum = hsum256_ps(v);
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static inline void axpy_avx1(float* dst, const float* src, float alpha, int n) {
    int i = 0;
#if SIL_HAVE_X86_AVX1
    __m256 va = _mm256_set1_ps(alpha);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_mul_ps(va, _mm256_loadu_ps(src + i))));
    }
#endif
    for (; i < n; i++) dst[i] += alpha * src[i];
}

static void cpu_attn_fwd_worker(void* vctx, int tid, int nthreads) {
    CpuAttnTask* p = (CpuAttnTask*)vctx;
    CpuTrainLayer* ly = p->ly;
    int B = p->B, S = p->S, nh = p->n_heads, nkv = p->n_kv, hd = p->hd;
    int qd = nh * hd, kvd = nkv * hd, kv_mul = nh / nkv;
    int total = B * S * nh;
    for (int idx = tid; idx < total; idx += nthreads) {
        int h = idx % nh;
        int t = idx / nh;
        int b = t / S;
        int s = t % S;
        int kvh = h / kv_mul;
        const float* q = ly->q + (size_t)t * qd + h * hd;
        float* pr = ly->probs + ((size_t)t * nh + h) * S;
        float mx = -1e30f;
        for (int s2 = 0; s2 <= s; s2++) {
            const float* k = ly->k + (size_t)(b * S + s2) * kvd + kvh * hd;
            float sc = dot_avx1(q, k, hd) * p->scale;
            pr[s2] = sc;
            if (sc > mx) mx = sc;
        }
        float sum = 0.0f;
        for (int s2 = 0; s2 <= s; s2++) {
            float e = expf(pr[s2] - mx);
            pr[s2] = e;
            sum += e;
        }
        float inv = 1.0f / (sum > 1e-12f ? sum : 1e-12f);
        for (int s2 = 0; s2 <= s; s2++) pr[s2] *= inv;
        for (int s2 = s + 1; s2 < S; s2++) pr[s2] = 0.0f;

        float* out = ly->att_out + (size_t)t * qd + h * hd;
        memset(out, 0, (size_t)hd * sizeof(float));
        for (int s2 = 0; s2 <= s; s2++) {
            axpy_avx1(out, ly->v + (size_t)(b * S + s2) * kvd + kvh * hd, pr[s2], hd);
        }
    }
}

static void cpu_attn_dq_worker(void* vctx, int tid, int nthreads) {
    CpuAttnTask* p = (CpuAttnTask*)vctx;
    CpuTrainCtx* ct = p->ct;
    CpuTrainLayer* ly = p->ly;
    int B = p->B, S = p->S, nh = p->n_heads, nkv = p->n_kv, hd = p->hd;
    int qd = nh * hd, kvd = nkv * hd, kv_mul = nh / nkv;
    int total = B * S * nh;
    float dp_stack[512];
    float* dp_buf = (S <= 512) ? dp_stack : (float*)malloc((size_t)S * sizeof(float));
    for (int idx = tid; idx < total; idx += nthreads) {
        int h = idx % nh;
        int t = idx / nh;
        int b = t / S;
        int s = t % S;
        int kvh = h / kv_mul;
        const float* da = ct->d_h1 + (size_t)t * qd + h * hd;
        float* pr = ly->probs + ((size_t)t * nh + h) * S;
        float ddot = 0.0f;
        for (int s2 = 0; s2 <= s; s2++) {
            const float* v = ly->v + (size_t)(b * S + s2) * kvd + kvh * hd;
            float dp = dot_avx1(da, v, hd);
            dp_buf[s2] = dp;
            ddot += pr[s2] * dp;
        }
        ct->d_attn_dot[(size_t)t * nh + h] = ddot;
        float* dq = ct->dq + (size_t)t * qd + h * hd;
        memset(dq, 0, (size_t)hd * sizeof(float));
        for (int s2 = 0; s2 <= s; s2++) {
            const float* k = ly->k + (size_t)(b * S + s2) * kvd + kvh * hd;
            float ds = pr[s2] * (dp_buf[s2] - ddot) * p->scale;
            axpy_avx1(dq, k, ds, hd);
        }
    }
    if (dp_buf != dp_stack) free(dp_buf);
}

static void cpu_attn_dkv_worker(void* vctx, int tid, int nthreads) {
    CpuAttnTask* p = (CpuAttnTask*)vctx;
    CpuTrainCtx* ct = p->ct;
    CpuTrainLayer* ly = p->ly;
    int B = p->B, S = p->S, nh = p->n_heads, nkv = p->n_kv, hd = p->hd;
    int qd = nh * hd, kvd = nkv * hd, kv_mul = nh / nkv;
    int total = B * S * nkv;
    for (int idx = tid; idx < total; idx += nthreads) {
        int kvh = idx % nkv;
        int t = idx / nkv;
        int b = t / S;
        int s2 = t % S;
        float* dk = ct->dk + (size_t)t * kvd + kvh * hd;
        float* dv = ct->dv + (size_t)t * kvd + kvh * hd;
        memset(dk, 0, (size_t)hd * sizeof(float));
        memset(dv, 0, (size_t)hd * sizeof(float));
        const float* v = ly->v + (size_t)t * kvd + kvh * hd;
        for (int s = s2; s < S; s++) {
            int tq = b * S + s;
            for (int m = 0; m < kv_mul; m++) {
                int h = kvh * kv_mul + m;
                float pr = ly->probs[((size_t)tq * nh + h) * S + s2];
                const float* da = ct->d_h1 + (size_t)tq * qd + h * hd;
                const float* q = ly->q + (size_t)tq * qd + h * hd;
                float dp = dot_avx1(da, v, hd);
                float ds = pr * (dp - ct->d_attn_dot[(size_t)tq * nh + h]) * p->scale;
                axpy_avx1(dv, da, pr, hd);
                axpy_avx1(dk, q, ds, hd);
            }
        }
    }
}

static SilThreadRet SIL_THREAD_CALL cpu_microbatch_coord_loop(void* arg);

static CpuTrainCtx* AllocCpuTrainCtx(const SilConfig* cfg, int B, int S, int qat, int grad_accum,
                                     const float* rcos, const float* rsin,
                                     const ParamOffs* po, uint8_t* external_dw_base) {
    CpuTrainCtx* ct = (CpuTrainCtx*)calloc(1, sizeof(CpuTrainCtx));
    ct->cfg = cfg;
    ct->B = B; ct->S = S; ct->N_tok = B * S; ct->qat = qat; ct->grad_accum = grad_accum;
    ct->n_threads = CPU_TRAIN_MAX_THREADS;
    ct->po = *po;
    int d = cfg->d_model, ff = cfg->d_ff, qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    int N = ct->N_tok, V = cfg->vocab_size;

    ct->rcos = (float*)malloc((size_t)S * (cfg->head_dim / 2) * sizeof(float));
    ct->rsin = (float*)malloc((size_t)S * (cfg->head_dim / 2) * sizeof(float));
    memcpy(ct->rcos, rcos, (size_t)S * (cfg->head_dim / 2) * sizeof(float));
    memcpy(ct->rsin, rsin, (size_t)S * (cfg->head_dim / 2) * sizeof(float));

    ct->w_base = (uint8_t*)sil_os_alloc_aligned(po->total_bytes, 64);
    if (external_dw_base) {
        ct->dw_base = external_dw_base;
        ct->dw_is_external = 1;
    } else {
        ct->dw_base = (uint8_t*)sil_os_alloc_aligned(po->total_bytes, 64);
        ct->dw_is_external = 0;
    }

    ct->emb_w = (float*)(ct->w_base + po->emb);
    ct->emb_dw = (float*)(ct->dw_base + po->emb);
    ct->rms_f_w = (float*)(ct->w_base + po->rms_f);
    ct->rms_f_dw = (float*)(ct->dw_base + po->rms_f);
    ct->dw_scratch = (float*)calloc((size_t)CPU_TRAIN_MAX_THREADS * d, sizeof(float));

    ct->L = (CpuTrainLayer*)calloc((size_t)cfg->n_layers, sizeof(CpuTrainLayer));
    for (int l = 0; l < cfg->n_layers; l++) {
        CpuTrainLayer* ly = &ct->L[l];
        const LayerParamOffs* lo = &po->L[l];
        ly->rms_att_w  = (float*)(ct->w_base + lo->ra);
        ly->rms_att_dw = (float*)(ct->dw_base + lo->ra);
        ly->rms_ffn_w  = (float*)(ct->w_base + lo->rf);
        ly->rms_ffn_dw = (float*)(ct->dw_base + lo->rf);
        ly->wq_w  = (float*)(ct->w_base + lo->wq); ly->wq_dw = (float*)(ct->dw_base + lo->wq);
        ly->wk_w  = (float*)(ct->w_base + lo->wk); ly->wk_dw = (float*)(ct->dw_base + lo->wk);
        ly->wv_w  = (float*)(ct->w_base + lo->wv); ly->wv_dw = (float*)(ct->dw_base + lo->wv);
        ly->wo_w  = (float*)(ct->w_base + lo->wo); ly->wo_dw = (float*)(ct->dw_base + lo->wo);
        ly->w1_w  = (float*)(ct->w_base + lo->w1); ly->w1_dw = (float*)(ct->dw_base + lo->w1);
        ly->w3_w  = (float*)(ct->w_base + lo->w3); ly->w3_dw = (float*)(ct->dw_base + lo->w3);
        ly->w2_w  = (float*)(ct->w_base + lo->w2); ly->w2_dw = (float*)(ct->dw_base + lo->w2);
        if (qat) {
            ly->wq_q = (float*)malloc((size_t)qd * d * sizeof(float));
            ly->wk_q = (float*)malloc((size_t)kvd * d * sizeof(float));
            ly->wv_q = (float*)malloc((size_t)kvd * d * sizeof(float));
            ly->wo_q = (float*)malloc((size_t)d * qd * sizeof(float));
            ly->w1_q = (float*)malloc((size_t)ff * d * sizeof(float));
            ly->w3_q = (float*)malloc((size_t)ff * d * sizeof(float));
            ly->w2_q = (float*)malloc((size_t)d * ff * sizeof(float));
        }

        ly->x_in = (float*)malloc((size_t)N * d * 4u);
        ly->x_att = (float*)malloc((size_t)N * d * 4u);
        ly->inv_att = (float*)malloc((size_t)N * 4u);
        ly->q = (float*)malloc((size_t)N * qd * 4u);
        ly->k = (float*)malloc((size_t)N * kvd * 4u);
        ly->v = (float*)malloc((size_t)N * kvd * 4u);
        ly->probs = (float*)malloc((size_t)N * cfg->n_heads * S * 4u);
        ly->att_out = (float*)malloc((size_t)N * qd * 4u);
        ly->x_mid = (float*)malloc((size_t)N * d * 4u);
        ly->x_ffn = (float*)malloc((size_t)N * d * 4u);
        ly->inv_ffn = (float*)malloc((size_t)N * 4u);
        ly->h1 = (float*)malloc((size_t)N * ff * 4u);
        ly->h3 = (float*)malloc((size_t)N * ff * 4u);
        ly->glu = (float*)malloc((size_t)N * ff * 4u);
    }
    ct->x_final = (float*)malloc((size_t)N * d * 4u);
    ct->x_norm = (float*)malloc((size_t)N * d * 4u);
    ct->inv_final = (float*)malloc((size_t)N * 4u);
    ct->logits = (float*)malloc((size_t)N * V * 4u);
    ct->losses = (float*)malloc((size_t)N * 4u);
    ct->dx = (float*)malloc((size_t)N * d * 4u);
    ct->d_tmp = (float*)malloc((size_t)N * d * 4u);
    ct->dq = (float*)malloc((size_t)N * qd * 4u);
    ct->dk = (float*)malloc((size_t)N * kvd * 4u);
    ct->dv = (float*)malloc((size_t)N * kvd * 4u);
    ct->d_attn_dot = (float*)malloc((size_t)N * cfg->n_heads * 4u);
    ct->d_h1 = (float*)malloc((size_t)N * ff * 4u);
    ct->d_h3 = (float*)malloc((size_t)N * ff * 4u);
    ct->d_glu = (float*)malloc((size_t)N * ff * 4u);

    ct->coord_start_ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    ct->coord_done_ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    ct->worker_wake_ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);

    static struct { CpuTrainCtx* owner; int tid; } wargs[CPU_TRAIN_MAX_THREADS];
    for (int t = 1; t < ct->n_threads; t++) {
        wargs[t].owner = ct;
        wargs[t].tid = t;
        ct->workers[t] = sil_thread_create(cpu_train_worker_proc, &wargs[t]);
        sil_thread_pin_and_boost(ct->workers[t], t);
    }
    ct->coord_th = sil_thread_create(cpu_microbatch_coord_loop, ct);
    sil_thread_pin_and_boost(ct->coord_th, 0);
    return ct;
}

static void FreeCpuTrainCtx(CpuTrainCtx* ct) {
    if (!ct) return;
    sil_atomic_store(&ct->shutdown, 1);
    sil_mem_barrier();
    sil_atomic_inc(&ct->job_seq);
    if (ct->worker_wake_ev) SetEvent(ct->worker_wake_ev);
    if (ct->coord_start_ev) SetEvent(ct->coord_start_ev);
    if (ct->coord_th) sil_thread_join(ct->coord_th);
    for (int t = 1; t < ct->n_threads; t++) {
        sil_thread_join(ct->workers[t]);
    }
    if (ct->coord_start_ev) CloseHandle(ct->coord_start_ev);
    if (ct->coord_done_ev) CloseHandle(ct->coord_done_ev);
    if (ct->worker_wake_ev) CloseHandle(ct->worker_wake_ev);

    free(ct->rcos); free(ct->rsin);
    free(ct->dw_scratch);
    sil_os_free_aligned(ct->w_base);
    if (!ct->dw_is_external) sil_os_free_aligned(ct->dw_base);
    for (int l = 0; l < ct->cfg->n_layers; l++) {
        CpuTrainLayer* ly = &ct->L[l];
        free(ly->wq_q); free(ly->wk_q); free(ly->wv_q); free(ly->wo_q);
        free(ly->w1_q); free(ly->w3_q); free(ly->w2_q);
        free(ly->x_in); free(ly->x_att); free(ly->inv_att);
        free(ly->q); free(ly->k); free(ly->v);
        free(ly->probs); free(ly->att_out); free(ly->x_mid);
        free(ly->x_ffn); free(ly->inv_ffn); free(ly->h1);
        free(ly->h3); free(ly->glu);
    }
    free(ct->L);
    free(ct->x_final); free(ct->x_norm); free(ct->inv_final); free(ct->logits); free(ct->losses);
    free(ct->dx); free(ct->d_tmp); free(ct->dq); free(ct->dk); free(ct->dv);
    free(ct->d_attn_dot); free(ct->d_h1); free(ct->d_h3); free(ct->d_glu);
    free(ct);
}

static void cpu_microbatch_run(CpuTrainCtx* ct) {
    double t0 = sil_now_sec();
    ct->t_sgemm_ms = 0.0;
    ct->t_ce_ms = 0.0;
    ct->t_attn_ms = 0.0;
    ct->t_other_ms = 0.0;

    const SilConfig* cfg = ct->cfg;
    int B = ct->B, S = ct->S, N = ct->N_tok;
    int d = cfg->d_model, ff = cfg->d_ff, qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    int V = cfg->vocab_size;

    /* Parallel zero of contiguous CPU dw buffer */
    {
        CpuZeroTask zt = { ct->dw_base, ct->po.total_bytes };
        cpu_train_par(ct, cpu_zero_worker, &zt);
    }
    if (ct->step_qat) {
        for (int l = 0; l < cfg->n_layers; l++) {
            CpuTrainLayer* ly = &ct->L[l];
            cpu_quant_ste(ct, ly->wq_w, ly->wq_q, qd, d);
            cpu_quant_ste(ct, ly->wk_w, ly->wk_q, kvd, d);
            cpu_quant_ste(ct, ly->wv_w, ly->wv_q, kvd, d);
            cpu_quant_ste(ct, ly->wo_w, ly->wo_q, d, qd);
            cpu_quant_ste(ct, ly->w1_w, ly->w1_q, ff, d);
            cpu_quant_ste(ct, ly->w3_w, ly->w3_q, ff, d);
            cpu_quant_ste(ct, ly->w2_w, ly->w2_q, d, ff);
        }
    }

    ct->loss_sum = 0.0;
    float inv_N = 1.0f / (float)(N * ct->grad_accum);
    float attn_sc = 1.0f / sqrtf((float)cfg->head_dim);

    for (int gi = 0; gi < ct->ga_count; gi++) {
        int ga = ct->ga_start + gi;
        const int32_t* toks = ct->h_in_all + (size_t)ga * N;
        const int32_t* tgts = ct->h_tgt_all + (size_t)ga * N;

        /* Embed fwd (parallel) */
        {
            CpuEmbedFwdTask et = { toks, ct->emb_w, ct->L[0].x_in, N, d, V };
            cpu_train_par(ct, cpu_embed_fwd_worker, &et);
        }

        /* Forward layers */
        for (int l = 0; l < cfg->n_layers; l++) {
            CpuTrainLayer* ly = &ct->L[l];
            float* x_nxt = (l + 1 < cfg->n_layers) ? ct->L[l + 1].x_in : ct->x_final;
            const float* wq = ct->step_qat ? ly->wq_q : ly->wq_w;
            const float* wk = ct->step_qat ? ly->wk_q : ly->wk_w;
            const float* wv = ct->step_qat ? ly->wv_q : ly->wv_w;
            const float* wo = ct->step_qat ? ly->wo_q : ly->wo_w;
            const float* w1 = ct->step_qat ? ly->w1_q : ly->w1_w;
            const float* w3 = ct->step_qat ? ly->w3_q : ly->w3_w;
            const float* w2 = ct->step_qat ? ly->w2_q : ly->w2_w;

            cpu_rmsnorm_fwd(ct, ly->x_in, ly->rms_att_w, ly->x_att, ly->inv_att, N, d, cfg->rms_eps);
            cpu_sgemm(ct, 0, 1, N, qd, d, ly->x_att, wq, ly->q, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 1, N, kvd, d, ly->x_att, wk, ly->k, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 1, N, kvd, d, ly->x_att, wv, ly->v, 1.0f, 0.0f);
            cpu_rope_fwd_bwd(ct, ly->q, ct->rcos, ct->rsin, N, cfg->n_heads, cfg->head_dim, S, 0);
            cpu_rope_fwd_bwd(ct, ly->k, ct->rcos, ct->rsin, N, cfg->n_kv_heads, cfg->head_dim, S, 0);

            {
                double ta0 = sil_now_sec();
                CpuAttnTask at = { ct, ly, B, S, cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, attn_sc };
                cpu_train_par(ct, cpu_attn_fwd_worker, &at);
                ct->t_attn_ms += (sil_now_sec() - ta0) * 1000.0;
            }

            {
                CpuCopyTask cp = { (uint8_t*)ly->x_mid, (const uint8_t*)ly->x_in, (size_t)N * d * sizeof(float) };
                cpu_train_par(ct, cpu_copy_worker, &cp);
            }
            cpu_sgemm(ct, 0, 1, N, d, qd, ly->att_out, wo, ly->x_mid, 1.0f, 1.0f);
            cpu_rmsnorm_fwd(ct, ly->x_mid, ly->rms_ffn_w, ly->x_ffn, ly->inv_ffn, N, d, cfg->rms_eps);
            cpu_sgemm(ct, 0, 1, N, ff, d, ly->x_ffn, w1, ly->h1, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 1, N, ff, d, ly->x_ffn, w3, ly->h3, 1.0f, 0.0f);
            {
                CpuGluFwdTask gt = { ly->h1, ly->h3, ly->glu, N * ff };
                cpu_train_par(ct, cpu_glu_fwd_worker, &gt);
            }
            {
                CpuCopyTask cp = { (uint8_t*)x_nxt, (const uint8_t*)ly->x_mid, (size_t)N * d * sizeof(float) };
                cpu_train_par(ct, cpu_copy_worker, &cp);
            }
            cpu_sgemm(ct, 0, 1, N, d, ff, ly->glu, w2, x_nxt, 1.0f, 1.0f);
        }

        /* Final RMSNorm + tied lm_head + Parallel AVX1 CrossEntropy */
        cpu_rmsnorm_fwd(ct, ct->x_final, ct->rms_f_w, ct->x_norm, ct->inv_final, N, d, cfg->rms_eps);
        cpu_sgemm(ct, 0, 1, N, V, d, ct->x_norm, ct->emb_w, ct->logits, 1.0f, 0.0f);

        {
            double tc0 = sil_now_sec();
            CpuCeTask cet = { ct->logits, tgts, ct->losses, N, V, inv_N };
            cpu_train_par(ct, cpu_ce_worker, &cet);
            double mloss = 0.0;
            for (int t = 0; t < N; t++) mloss += (double)ct->losses[t];
            ct->loss_sum += mloss / (double)N;
            ct->t_ce_ms += (sil_now_sec() - tc0) * 1000.0;
        }

        /* Backward: lm_head + final RMSNorm */
        cpu_sgemm(ct, 0, 0, N, d, V, ct->logits, ct->emb_w, ct->d_tmp, 1.0f, 0.0f);
        cpu_sgemm(ct, 1, 0, V, d, N, ct->logits, ct->x_norm, ct->emb_dw, 1.0f, 1.0f);
        memset(ct->dx, 0, (size_t)N * d * sizeof(float));
        cpu_rmsnorm_bwd(ct, ct->d_tmp, ct->x_final, ct->rms_f_w, ct->inv_final, ct->dx, ct->rms_f_dw, N, d);

        /* Backward layers */
        for (int l = cfg->n_layers - 1; l >= 0; l--) {
            CpuTrainLayer* ly = &ct->L[l];
            const float* wq = ct->step_qat ? ly->wq_q : ly->wq_w;
            const float* wk = ct->step_qat ? ly->wk_q : ly->wk_w;
            const float* wv = ct->step_qat ? ly->wv_q : ly->wv_w;
            const float* wo = ct->step_qat ? ly->wo_q : ly->wo_w;
            const float* w1 = ct->step_qat ? ly->w1_q : ly->w1_w;
            const float* w3 = ct->step_qat ? ly->w3_q : ly->w3_w;
            const float* w2 = ct->step_qat ? ly->w2_q : ly->w2_w;

            cpu_sgemm(ct, 0, 0, N, ff, d, ct->dx, w2, ct->d_glu, 1.0f, 0.0f);
            cpu_sgemm(ct, 1, 0, d, ff, N, ct->dx, ly->glu, ly->w2_dw, 1.0f, 1.0f);
            {
                CpuGluBwdTask gb = { ly->h1, ly->h3, ct->d_glu, ct->d_h1, ct->d_h3, N * ff };
                cpu_train_par(ct, cpu_glu_bwd_worker, &gb);
            }
            cpu_sgemm(ct, 0, 0, N, d, ff, ct->d_h1, w1, ct->d_tmp, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 0, N, d, ff, ct->d_h3, w3, ct->d_tmp, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, ff, d, N, ct->d_h1, ly->x_ffn, ly->w1_dw, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, ff, d, N, ct->d_h3, ly->x_ffn, ly->w3_dw, 1.0f, 1.0f);
            cpu_rmsnorm_bwd(ct, ct->d_tmp, ly->x_mid, ly->rms_ffn_w, ly->inv_ffn, ct->dx, ly->rms_ffn_dw, N, d);

            cpu_sgemm(ct, 0, 0, N, qd, d, ct->dx, wo, ct->d_h1, 1.0f, 0.0f);
            cpu_sgemm(ct, 1, 0, d, qd, N, ct->dx, ly->att_out, ly->wo_dw, 1.0f, 1.0f);

            {
                double ta0 = sil_now_sec();
                CpuAttnTask at = { ct, ly, B, S, cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, attn_sc };
                cpu_train_par(ct, cpu_attn_dq_worker, &at);
                cpu_train_par(ct, cpu_attn_dkv_worker, &at);
                ct->t_attn_ms += (sil_now_sec() - ta0) * 1000.0;
            }
            cpu_rope_fwd_bwd(ct, ct->dq, ct->rcos, ct->rsin, N, cfg->n_heads, cfg->head_dim, S, 1);
            cpu_rope_fwd_bwd(ct, ct->dk, ct->rcos, ct->rsin, N, cfg->n_kv_heads, cfg->head_dim, S, 1);

            cpu_sgemm(ct, 0, 0, N, d, qd, ct->dq, wq, ct->d_tmp, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 0, N, d, kvd, ct->dk, wk, ct->d_tmp, 1.0f, 1.0f);
            cpu_sgemm(ct, 0, 0, N, d, kvd, ct->dv, wv, ct->d_tmp, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, qd, d, N, ct->dq, ly->x_att, ly->wq_dw, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, kvd, d, N, ct->dk, ly->x_att, ly->wk_dw, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, kvd, d, N, ct->dv, ly->x_att, ly->wv_dw, 1.0f, 1.0f);
            cpu_rmsnorm_bwd(ct, ct->d_tmp, ly->x_in, ly->rms_att_w, ly->inv_att, ct->dx, ly->rms_att_dw, N, d);
        }

        /* Embed bwd */
        for (int t = 0; t < N; t++) {
            int tok = toks[t];
            if (tok >= 0 && tok < V) {
                axpy_avx1(ct->emb_dw + (size_t)tok * d, ct->dx + (size_t)t * d, 1.0f, d);
            }
        }
    }
    ct->elapsed_ms = (sil_now_sec() - t0) * 1000.0;
    ct->t_other_ms = ct->elapsed_ms - ct->t_sgemm_ms - ct->t_ce_ms - ct->t_attn_ms;
    if (ct->t_other_ms < 0.0) ct->t_other_ms = 0.0;
}

static SilThreadRet SIL_THREAD_CALL cpu_microbatch_coord_loop(void* arg) {
    CpuTrainCtx* ct = (CpuTrainCtx*)arg;
    for (;;) {
        WaitForSingleObject(ct->coord_start_ev, INFINITE);
        if (sil_atomic_load(&ct->shutdown)) break;
        if (ct->worker_wake_ev) SetEvent(ct->worker_wake_ev);
        cpu_microbatch_run(ct);
        if (ct->worker_wake_ev) ResetEvent(ct->worker_wake_ev);
        if (ct->coord_done_ev) SetEvent(ct->coord_done_ev);
    }
    return (SilThreadRet)0;
}

SilModel* d3d12_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                            const SilTrainOpts* opts, const char* kernel_dir,
                            volatile int* cancel_flag,
                            SilD3d12TrainProgressFn progress_cb, void* progress_user) {
    if (!cfg || !tokens || n_tokens < 256 || !opts) return nullptr;
    D3d12TrainCtx* c = CreateTrainCtx(kernel_dir);
    if (!c) return nullptr;

    SilConfig use_cfg = *cfg;
    use_cfg.quant_type = SIL_QUANT_FP32;
    SilModel* model = sil_model_create(&use_cfg);
    if (!model) { FreeTrainCtx(c); return nullptr; }

    /* Xavier/normal init */
    uint32_t rng = opts->seed ? opts->seed : 2026u;
    auto randf = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        return ((float)(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.02f;
    };
    int32_t d = cfg->d_model, ff = cfg->d_ff, q_dim = cfg->n_heads * cfg->head_dim, kv_dim = cfg->n_kv_heads * cfg->head_dim;
    for (int32_t i = 0; i < cfg->vocab_size * d; i++) model->token_emb[i] = randf();
    for (int32_t i = 0; i < d; i++) model->rms_final[i] = 1.0f;
    for (int32_t i = 0; i < cfg->vocab_size * d; i++) model->lm_head.f32[i] = model->token_emb[i];

    for (int32_t l = 0; l < cfg->n_layers; l++) {
        SilLayer* L = &model->layers[l];
        for (int32_t i = 0; i < d; i++) { L->rms_att[i] = 1.0f; L->rms_ffn[i] = 1.0f; }
        for (int32_t i = 0; i < q_dim * d; i++)  L->wq.f32[i] = randf();
        for (int32_t i = 0; i < kv_dim * d; i++) L->wk.f32[i] = randf();
        for (int32_t i = 0; i < kv_dim * d; i++) L->wv.f32[i] = randf();
        for (int32_t i = 0; i < d * q_dim; i++)  L->wo.f32[i] = randf();
        for (int32_t i = 0; i < ff * d; i++)     L->w1.f32[i] = randf();
        for (int32_t i = 0; i < ff * d; i++)     L->w3.f32[i] = randf();
        for (int32_t i = 0; i < d * ff; i++)     L->w2.f32[i] = randf();
    }

    int B = opts->batch_size > 0 ? opts->batch_size : 4;
    int S = opts->seq_len > 0 ? opts->seq_len : 128;
    int N_tok = B * S;
    int qat = opts->qat_t158;

    GpuParam p_emb, p_rms_f;
    AllocParam(c, &p_emb, (size_t)cfg->vocab_size * d, model->token_emb, 0);
    AllocParam(c, &p_rms_f, (size_t)d, model->rms_final, 0);

    struct LParams { GpuParam rms_att, rms_ffn, wq, wk, wv, wo, w1, w3, w2; };
    LParams* lp = (LParams*)calloc((size_t)cfg->n_layers, sizeof(LParams));
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        SilLayer* L = &model->layers[l];
        AllocParam(c, &lp[l].rms_att, (size_t)d, L->rms_att, 0);
        AllocParam(c, &lp[l].rms_ffn, (size_t)d, L->rms_ffn, 0);
        AllocParam(c, &lp[l].wq, (size_t)q_dim * d,  L->wq.f32, qat);
        AllocParam(c, &lp[l].wk, (size_t)kv_dim * d, L->wk.f32, qat);
        AllocParam(c, &lp[l].wv, (size_t)kv_dim * d, L->wv.f32, qat);
        AllocParam(c, &lp[l].wo, (size_t)d * q_dim,  L->wo.f32, qat);
        AllocParam(c, &lp[l].w1, (size_t)ff * d,     L->w1.f32, qat);
        AllocParam(c, &lp[l].w3, (size_t)ff * d,     L->w3.f32, qat);
        AllocParam(c, &lp[l].w2, (size_t)d * ff,     L->w2.f32, qat);
    }

    /* Activation & gradient buffers (UMA L0 zero-copy for CPU<->GPU shared buffers) */
    TrainBuf d_toks, d_tgts, d_rcos, d_rsin, d_adam;
    AllocSharedTrainBuf(c, (size_t)N_tok * sizeof(int32_t), &d_toks);
    AllocSharedTrainBuf(c, (size_t)N_tok * sizeof(int32_t), &d_tgts);
    AllocSharedTrainBuf(c, 64, &d_adam);

    int32_t half_hd = cfg->head_dim / 2;
    float* rcos = (float*)malloc((size_t)S * half_hd * sizeof(float));
    float* rsin = (float*)malloc((size_t)S * half_hd * sizeof(float));
    for (int p = 0; p < S; p++) {
        for (int j = 0; j < half_hd; j++) {
            float fr = 1.0f / powf(cfg->rope_theta, (float)(2 * j) / (float)cfg->head_dim);
            rcos[p * half_hd + j] = cosf((float)p * fr);
            rsin[p * half_hd + j] = sinf((float)p * fr);
        }
    }
    AllocTrainBuf(c, (size_t)S * half_hd * sizeof(float), &d_rcos);
    AllocTrainBuf(c, (size_t)S * half_hd * sizeof(float), &d_rsin);
    UploadTrainBytes(c, rcos, (size_t)S * half_hd * sizeof(float), &d_rcos);
    UploadTrainBytes(c, rsin, (size_t)S * half_hd * sizeof(float), &d_rsin);
    free(rcos); free(rsin);

    struct LActs { TrainBuf x_in, x_att, inv_att, q, k, v, probs, att_out, x_mid, x_ffn, inv_ffn, h1, h3, glu; };
    int use_fa64 = (cfg->head_dim == 64 && S > 128 && c->pso_attn_fwd_tile64 && c->pso_attn_dq_tile64 && c->pso_attn_dkv_tile64);
    int use_fa32 = (cfg->head_dim == 32 && S >= 128 && c->pso_attn_fwd_tile32 && c->pso_attn_dq_tile32 && c->pso_attn_dkv_tile32);
    int use_fa_all = use_fa64 || use_fa32;
    size_t probs_bytes = use_fa_all ? ((size_t)N_tok * cfg->n_heads * 4u)
                                    : ((size_t)N_tok * cfg->n_heads * S * 4u);
    LActs* la = (LActs*)calloc((size_t)cfg->n_layers, sizeof(LActs));
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        AllocTrainBuf(c, (size_t)N_tok * d * 4u, &la[l].x_in);
        AllocTrainBuf(c, (size_t)N_tok * d * 4u, &la[l].x_att);
        AllocTrainBuf(c, (size_t)N_tok * 4u,     &la[l].inv_att);
        AllocTrainBuf(c, (size_t)N_tok * q_dim * 4u, &la[l].q);
        AllocTrainBuf(c, (size_t)N_tok * kv_dim * 4u, &la[l].k);
        AllocTrainBuf(c, (size_t)N_tok * kv_dim * 4u, &la[l].v);
        AllocTrainBuf(c, probs_bytes,                &la[l].probs);
        AllocTrainBuf(c, (size_t)N_tok * q_dim * 4u, &la[l].att_out);
        AllocTrainBuf(c, (size_t)N_tok * d * 4u, &la[l].x_mid);
        AllocTrainBuf(c, (size_t)N_tok * d * 4u, &la[l].x_ffn);
        AllocTrainBuf(c, (size_t)N_tok * 4u,     &la[l].inv_ffn);
        AllocTrainBuf(c, (size_t)N_tok * ff * 4u, &la[l].h1);
        AllocTrainBuf(c, (size_t)N_tok * ff * 4u, &la[l].h3);
        AllocTrainBuf(c, (size_t)N_tok * ff * 4u, &la[l].glu);
    }

    TrainBuf x_final, x_norm, inv_final, logits, losses;
    TrainBuf dx, d_tmp, dq, dk, dv, d_attn_dot, d_h1, d_h3, d_glu;
    AllocTrainBuf(c, (size_t)N_tok * d * 4u, &x_final);
    AllocTrainBuf(c, (size_t)N_tok * d * 4u, &x_norm);
    AllocTrainBuf(c, (size_t)N_tok * 4u,     &inv_final);
    AllocTrainBuf(c, (size_t)N_tok * cfg->vocab_size * 4u, &logits);
    AllocSharedTrainBuf(c, (size_t)N_tok * 4u,     &losses);
    AllocTrainBuf(c, (size_t)N_tok * d * 4u, &dx);
    AllocTrainBuf(c, (size_t)N_tok * d * 4u, &d_tmp);
    AllocTrainBuf(c, (size_t)N_tok * q_dim * 4u, &dq);
    AllocTrainBuf(c, (size_t)N_tok * kv_dim * 4u, &dk);
    AllocTrainBuf(c, (size_t)N_tok * kv_dim * 4u, &dv);
    AllocTrainBuf(c, (size_t)N_tok * cfg->n_heads * 4u, &d_attn_dot);
    AllocTrainBuf(c, (size_t)N_tok * ff * 4u, &d_h1);
    AllocTrainBuf(c, (size_t)N_tok * ff * 4u, &d_h3);
    AllocTrainBuf(c, (size_t)N_tok * ff * 4u, &d_glu);

    int32_t* h_in_all  = (int32_t*)malloc((size_t)(opts->grad_accum > 1 ? opts->grad_accum : 1) * N_tok * sizeof(int32_t));
    int32_t* h_tgt_all = (int32_t*)malloc((size_t)(opts->grad_accum > 1 ? opts->grad_accum : 1) * N_tok * sizeof(int32_t));
    float*   h_loss    = (float*)malloc((size_t)N_tok * sizeof(float));

    int grad_accum = (opts->grad_accum > 1) ? opts->grad_accum : 1;
    int dual_active = (opts->dual_gpu && grad_accum >= 2) ? 1 : 0;
    int dual_auto_bal = 0, ga_cpu = 0, ga_gpu = grad_accum;
    if (dual_active) {
        if (opts->hd4000_ga > 0 && opts->hd4000_ga < grad_accum) {
            ga_cpu = opts->hd4000_ga;
            dual_auto_bal = 0;
        } else {
            ga_cpu = 1;
            dual_auto_bal = (grad_accum >= 3) ? 1 : 0;
        }
        ga_gpu = grad_accum - ga_cpu;
    }

    /* Compute total dw byte footprint (256B-aligned per tensor) for single-submit CPU<->GPU sync */
    ParamOffs po = {};
    ComputeParamOffs(cfg, &po);
    size_t max_single_bytes = (size_t)cfg->vocab_size * d * sizeof(float);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        size_t szs[9] = {
            (size_t)d * 4u, (size_t)d * 4u,
            (size_t)q_dim * d * 4u, (size_t)kv_dim * d * 4u, (size_t)kv_dim * d * 4u, (size_t)d * q_dim * 4u,
            (size_t)ff * d * 4u, (size_t)ff * d * 4u, (size_t)d * ff * 4u
        };
        for (int k = 0; k < 9; k++) {
            if (szs[k] > max_single_bytes) max_single_bytes = szs[k];
        }
    }
    size_t total_dw_aligned = po.total_bytes;
    size_t stage_up_bytes = dual_active ? total_dw_aligned : max_single_bytes;
    if ((size_t)N_tok * sizeof(int32_t) > stage_up_bytes) stage_up_bytes = (size_t)N_tok * sizeof(int32_t);
    if (stage_up_bytes < 256u) stage_up_bytes = 256u;
    size_t stage_rb_bytes = dual_active ? total_dw_aligned : max_single_bytes;
    if ((size_t)N_tok * 4u > stage_rb_bytes) stage_rb_bytes = (size_t)N_tok * 4u;

    ID3D12Resource* stage_up = AllocStageBuf(c, stage_up_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    ID3D12Resource* stage_rb = AllocStageBuf(c, stage_rb_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    uint8_t* rb_ptr = nullptr;
    TrainBuf d_cpu_dw_all;
    CpuTrainCtx* ct = nullptr;
    uint8_t* h_dw_pack = nullptr;
    int prev_prio = GetThreadPriority(GetCurrentThread());
    if (dual_active) {
        AllocSharedTrainBuf(c, total_dw_aligned, &d_cpu_dw_all);
        if (!d_cpu_dw_all.cpu_ptr) {
            h_dw_pack = (uint8_t*)sil_os_alloc_aligned(total_dw_aligned, 64);
        }
        if (c->uma && losses.cpu_ptr) {
            void* p_rb = nullptr;
            if (SUCCEEDED(stage_rb->Map(0, nullptr, &p_rb)) && p_rb) rb_ptr = (uint8_t*)p_rb;
        }
        int32_t half_hd2 = cfg->head_dim / 2;
        float* rcos2 = (float*)malloc((size_t)S * half_hd2 * sizeof(float));
        float* rsin2 = (float*)malloc((size_t)S * half_hd2 * sizeof(float));
        for (int p = 0; p < S; p++) {
            for (int j = 0; j < half_hd2; j++) {
                float fr = 1.0f / powf(cfg->rope_theta, (float)(2 * j) / (float)cfg->head_dim);
                rcos2[p * half_hd2 + j] = cosf((float)p * fr);
                rsin2[p * half_hd2 + j] = sinf((float)p * fr);
            }
        }
        ct = AllocCpuTrainCtx(cfg, B, S, qat, grad_accum, rcos2, rsin2, &po, (uint8_t*)d_cpu_dw_all.cpu_ptr);
        free(rcos2); free(rsin2);
        memcpy(ct->emb_w, model->token_emb, (size_t)cfg->vocab_size * d * sizeof(float));
        memcpy(ct->rms_f_w, model->rms_final, (size_t)d * sizeof(float));
        for (int32_t l = 0; l < cfg->n_layers; l++) {
            const SilLayer* SL = &model->layers[l];
            CpuTrainLayer* CL = &ct->L[l];
            memcpy(CL->rms_att_w, SL->rms_att, (size_t)d * sizeof(float));
            memcpy(CL->rms_ffn_w, SL->rms_ffn, (size_t)d * sizeof(float));
            memcpy(CL->wq_w, SL->wq.f32, (size_t)q_dim * d * sizeof(float));
            memcpy(CL->wk_w, SL->wk.f32, (size_t)kv_dim * d * sizeof(float));
            memcpy(CL->wv_w, SL->wv.f32, (size_t)kv_dim * d * sizeof(float));
            memcpy(CL->wo_w, SL->wo.f32, (size_t)d * q_dim * sizeof(float));
            memcpy(CL->w1_w, SL->w1.f32, (size_t)ff * d * sizeof(float));
            memcpy(CL->w3_w, SL->w3.f32, (size_t)ff * d * sizeof(float));
            memcpy(CL->w2_w, SL->w2.f32, (size_t)d * ff * sizeof(float));
        }
        if (prev_prio < THREAD_PRIORITY_NORMAL) {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
        }
    }

    double ema_gpu_mb = 0.0, ema_cpu_mb = 0.0;
    size_t n_val_toks = (n_tokens >= 20480u) ? (n_tokens / 10u) : 0u;
    if (n_val_toks > 65536u) n_val_toks = 65536u;
    if (n_val_toks < (size_t)S + 2u) n_val_toks = 0u;
    size_t n_train_toks = n_tokens - n_val_toks;
    const int32_t* val_toks = tokens + n_train_toks;

    int start_step = 0;
    double best_val_loss = 1e30;
    double prior_elapsed = 0.0;
    SetValStats(0.0f, 0.0f, 0.0f);

    /* Muon NS5 scratch buffers */
    int use_muon = (opts->use_muon && c->pso_muon_prep) ? 1 : 0;
    TrainBuf mu_X, mu_X2, mu_A, mu_A2, mu_B, mu_partial, mu_inv;
    if (use_muon) {
        uint32_t max_mn = (uint32_t)(ff * d);
        if ((uint32_t)(q_dim * d) > max_mn) max_mn = (uint32_t)(q_dim * d);
        uint32_t max_g = (uint32_t)d;
        if ((uint32_t)ff < max_g) max_g = (uint32_t)ff;
        AllocTrainBuf(c, (uint64_t)max_mn * 4ull, &mu_X);
        AllocTrainBuf(c, (uint64_t)max_mn * 4ull, &mu_X2);
        AllocTrainBuf(c, (uint64_t)max_g * max_g * 4ull, &mu_A);
        AllocTrainBuf(c, (uint64_t)max_g * max_g * 4ull, &mu_A2);
        AllocTrainBuf(c, (uint64_t)max_g * max_g * 4ull, &mu_B);
        AllocTrainBuf(c, 64ull, &mu_partial);
        AllocTrainBuf(c, 64ull, &mu_inv);
    }

    float* ckpt_tmp = (opts->out_prefix || opts->resume_path) ? (float*)malloc(max_single_bytes) : nullptr;
    auto save_ckpt = [&](int cur_step, int tot_steps) {
        if (!opts->out_prefix || !ckpt_tmp) return;
        char tmp_p[512], dst_p[512];
        snprintf(tmp_p, sizeof(tmp_p), "%s.silckpt.tmp", opts->out_prefix);
        snprintf(dst_p, sizeof(dst_p), "%s.silckpt", opts->out_prefix);
        FILE* f = fopen(tmp_p, "wb");
        if (!f) return;
        D3d12CkptHeader hdr = {};
        hdr.magic = D3D12_CKPT_MAGIC;
        hdr.version = D3D12_CKPT_VERSION;
        hdr.cfg = use_cfg;
        hdr.step = cur_step;
        hdr.total_steps = tot_steps;
        hdr.qat_t158 = qat;
        hdr.lr_sched = opts->lr_sched;
        hdr.rng_state = rng;
        hdr.best_val_loss = best_val_loss;
        hdr.total_elapsed_sec = prior_elapsed;
        int err = (fwrite(&hdr, sizeof(hdr), 1, f) != 1);
        if (!err) err |= WriteCkptParam(f, c, &p_emb, ckpt_tmp);
        if (!err) err |= WriteCkptParam(f, c, &p_rms_f, ckpt_tmp);
        for (int32_t l = 0; l < cfg->n_layers && !err; l++) {
            err |= WriteCkptParam(f, c, &lp[l].rms_att, ckpt_tmp);
            err |= WriteCkptParam(f, c, &lp[l].rms_ffn, ckpt_tmp);
            err |= WriteCkptParam(f, c, &lp[l].wq, ckpt_tmp);
            err |= WriteCkptParam(f, c, &lp[l].wk, ckpt_tmp);
            err |= WriteCkptParam(f, c, &lp[l].wv, ckpt_tmp);
            err |= WriteCkptParam(f, c, &lp[l].wo, ckpt_tmp);
            err |= WriteCkptParam(f, c, &lp[l].w1, ckpt_tmp);
            err |= WriteCkptParam(f, c, &lp[l].w3, ckpt_tmp);
            err |= WriteCkptParam(f, c, &lp[l].w2, ckpt_tmp);
        }
        fflush(f); fclose(f);
        if (!err && sil_atomic_replace_file(tmp_p, dst_p) == 0) {
            printf("[CKPT] Saved step %d/%d -> %s\n", cur_step, tot_steps, dst_p);
            fflush(stdout);
        } else {
            remove(tmp_p);
        }
    };

    if (opts->resume_path && opts->resume_path[0] && ckpt_tmp) {
        FILE* f = fopen(opts->resume_path, "rb");
        if (f) {
            D3d12CkptHeader hdr = {};
            if (fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.magic == D3D12_CKPT_MAGIC && hdr.version == D3D12_CKPT_VERSION &&
                hdr.cfg.vocab_size == cfg->vocab_size && hdr.cfg.d_model == cfg->d_model &&
                hdr.cfg.n_layers == cfg->n_layers && hdr.cfg.d_ff == cfg->d_ff) {
                int err = 0;
                err |= ReadCkptParam(f, c, &p_emb, ckpt_tmp);
                err |= ReadCkptParam(f, c, &p_rms_f, ckpt_tmp);
                for (int32_t l = 0; l < cfg->n_layers && !err; l++) {
                    err |= ReadCkptParam(f, c, &lp[l].rms_att, ckpt_tmp);
                    err |= ReadCkptParam(f, c, &lp[l].rms_ffn, ckpt_tmp);
                    err |= ReadCkptParam(f, c, &lp[l].wq, ckpt_tmp);
                    err |= ReadCkptParam(f, c, &lp[l].wk, ckpt_tmp);
                    err |= ReadCkptParam(f, c, &lp[l].wv, ckpt_tmp);
                    err |= ReadCkptParam(f, c, &lp[l].wo, ckpt_tmp);
                    err |= ReadCkptParam(f, c, &lp[l].w1, ckpt_tmp);
                    err |= ReadCkptParam(f, c, &lp[l].w3, ckpt_tmp);
                    err |= ReadCkptParam(f, c, &lp[l].w2, ckpt_tmp);
                }
                if (!err) {
                    start_step = hdr.step;
                    rng = hdr.rng_state ? hdr.rng_state : rng;
                    best_val_loss = hdr.best_val_loss;
                    prior_elapsed = hdr.total_elapsed_sec;
                    printf("[CKPT] Resumed from %s at step %d (best_val=%.4f)\n",
                           opts->resume_path, start_step, best_val_loss);
                    fflush(stdout);
                }
            }
            fclose(f);
        }
    }

    int end_step = (opts->steps > start_step) ? opts->steps : (start_step + opts->steps);
    auto eval_val = [&](int cur_step) {
        if (n_val_toks < (size_t)S + 2u) return;
        const int n_win = 8;
        double vsum = 0.0;
        for (int w = 0; w < n_win; w++) {
            int32_t* hi = h_in_all;
            int32_t* ht = h_tgt_all;
            for (int b = 0; b < B; b++) {
                size_t span = n_val_toks - (size_t)S - 1u;
                size_t off = ((size_t)(w * B + b) * span) / (size_t)(n_win * B);
                for (int s = 0; s < S; s++) {
                    hi[b * S + s] = val_toks[off + (size_t)s];
                    ht[b * S + s] = val_toks[off + (size_t)s + 1u];
                }
            }
            UploadStageSync(c, stage_up, hi, (size_t)N_tok * sizeof(int32_t), &d_toks);
            UploadStageSync(c, stage_up, ht, (size_t)N_tok * sizeof(int32_t), &d_tgts);
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
            {
                TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
                c->list->SetPipelineState(c->pso_emb_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, p_emb.w.va);
                c->list->SetComputeRootShaderResourceView(2, d_toks.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[0].x_in.va);
                c->list->Dispatch((uint32_t)((N_tok * d + 63) / 64), 1, 1);
                TUavBarrier(c, la[0].x_in.res);
            }
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                TrainBuf* x_cur = &la[l].x_in;
                TrainBuf* x_nxt = (l + 1 < cfg->n_layers) ? &la[l + 1].x_in : &x_final;
                TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
                c->list->SetPipelineState(c->pso_rms_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, x_cur->va);
                c->list->SetComputeRootShaderResourceView(2, lp[l].rms_att.w.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].x_att.va);
                c->list->SetComputeRootUnorderedAccessView(6, la[l].inv_att.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, la[l].x_att.res);
                TrainBuf* wq = qat ? &lp[l].wq.wq : &lp[l].wq.w;
                TrainBuf* wk = qat ? &lp[l].wk.wq : &lp[l].wk.w;
                TrainBuf* wv = qat ? &lp[l].wv.wq : &lp[l].wv.w;
                TrainBuf* wo = qat ? &lp[l].wo.wq : &lp[l].wo.w;
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)q_dim, (uint32_t)d, &la[l].x_att, wq, &la[l].q, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wk, &la[l].k, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wv, &la[l].v, 1.0f, 0.0f, false);
                ID3D12Resource* qkv_r[3] = { la[l].q.res, la[l].k.res, la[l].v.res };
                TUavBarrierBatch(c, qkv_r, 3);
                memset(&rc, 0, sizeof(rc));
                int rope_v4 = ((half_hd & 3) == 0) ? 1 : 0;
                uint32_t rope_div = rope_v4 ? (uint32_t)(half_hd / 4) : (uint32_t)half_hd;
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->n_heads; rc.p2 = (uint32_t)cfg->head_dim; rc.p3 = (uint32_t)S; rc.p4 = 0u; rc.p5 = (uint32_t)rope_v4;
                c->list->SetPipelineState(c->pso_rope);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_rcos.va);
                c->list->SetComputeRootShaderResourceView(2, d_rsin.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].q.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads * rope_div + 63u) / 64u), 1, 1);
                rc.p1 = (uint32_t)cfg->n_kv_heads;
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].k.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads * rope_div + 63u) / 64u), 1, 1);
                ID3D12Resource* qk_r[2] = { la[l].q.res, la[l].k.res };
                TUavBarrierBatch(c, qk_r, 2);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)B; rc.p1 = (uint32_t)S; rc.p2 = (uint32_t)cfg->n_heads; rc.p3 = (uint32_t)cfg->n_kv_heads; rc.p4 = (uint32_t)cfg->head_dim;
                rc.f0 = 1.0f / sqrtf((float)cfg->head_dim);
                int use_fa = use_fa_all;
                int use_att64 = ((cfg->head_dim == 64 || cfg->head_dim == 128) && c->pso_attn_fwd_64);
                c->list->SetPipelineState(use_fa ? (use_fa32 ? c->pso_attn_fwd_tile32 : c->pso_attn_fwd_tile64)
                                                 : (use_att64 ? c->pso_attn_fwd_64 : c->pso_attn_fwd));
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].q.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].k.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].v.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].att_out.va);
                c->list->SetComputeRootUnorderedAccessView(6, la[l].probs.va);
                c->list->Dispatch(use_fa ? (uint32_t)(B * cfg->n_heads * ((S + 7) / 8))
                                         : (use_att64 ? (uint32_t)(N_tok * cfg->n_heads) : (uint32_t)((N_tok * cfg->n_heads + 63) / 64)), 1, 1);
                TUavBarrier(c, la[l].att_out.res);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)q_dim, &la[l].att_out, wo, &la[l].x_mid, 1.0f, 1.0f, true, x_cur);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
                c->list->SetPipelineState(c->pso_rms_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].x_mid.va);
                c->list->SetComputeRootShaderResourceView(2, lp[l].rms_ffn.w.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].x_ffn.va);
                c->list->SetComputeRootUnorderedAccessView(6, la[l].inv_ffn.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, la[l].x_ffn.res);
                TrainBuf* w1 = qat ? &lp[l].w1.wq : &lp[l].w1.w;
                TrainBuf* w3 = qat ? &lp[l].w3.wq : &lp[l].w3.w;
                TrainBuf* w2 = qat ? &lp[l].w2.wq : &lp[l].w2.w;
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &la[l].x_ffn, w1, &la[l].h1, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &la[l].x_ffn, w3, &la[l].h3, 1.0f, 0.0f, false);
                ID3D12Resource* h13_r[2] = { la[l].h1.res, la[l].h3.res };
                TUavBarrierBatch(c, h13_r, 2);
                memset(&rc, 0, sizeof(rc)); rc.p0 = (uint32_t)(N_tok * ff);
                c->list->SetPipelineState(c->pso_glu_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].h1.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].h3.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].glu.va);
                c->list->Dispatch((uint32_t)((N_tok * ff + 255) / 256), 1, 1);
                TUavBarrier(c, la[l].glu.res);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &la[l].glu, w2, x_nxt, 1.0f, 1.0f, true, &la[l].x_mid);
            }
            {
                TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
                c->list->SetPipelineState(c->pso_rms_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, x_final.va);
                c->list->SetComputeRootShaderResourceView(2, p_rms_f.w.va);
                c->list->SetComputeRootUnorderedAccessView(5, x_norm.va);
                c->list->SetComputeRootUnorderedAccessView(6, inv_final.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, x_norm.res);
                DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)cfg->vocab_size, (uint32_t)d, &x_norm, &p_emb.w, &logits, 1.0f, 0.0f);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->vocab_size; rc.f0 = 0.0f;
                c->list->SetPipelineState(c->pso_ce);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tgts.va);
                c->list->SetComputeRootUnorderedAccessView(5, logits.va);
                c->list->SetComputeRootUnorderedAccessView(6, losses.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, losses.res);
            }
            SyncSubmit(c);
            ReadbackStageSync(c, stage_rb, &losses, (size_t)N_tok * sizeof(float), h_loss);
            double lsum = 0.0;
            for (int i = 0; i < N_tok; i++) lsum += h_loss[i];
            vsum += lsum / (double)N_tok;
        }
        float vloss = (float)(vsum / (double)n_win);
        float vppl = expf(vloss > 20.0f ? 20.0f : vloss);
        if ((double)vloss < best_val_loss) best_val_loss = (double)vloss;
        SetValStats(vloss, vppl, (float)best_val_loss);
        printf("[D3D12-VAL] step %4d | val_loss=%.4f | val_ppl=%.2f | best=%.4f\n",
               cur_step, vloss, vppl, best_val_loss);
        fflush(stdout);
    };

    printf("[D3D12-TRAIN] Starting %d->%d steps (B=%d, S=%d, ga=%d, opt=%s%s, d=%d, L=%d, qat=%d, val=%zu, UMA=%d%s) on %s\n",
           start_step + 1, end_step, B, S, grad_accum, use_muon ? "muon" : "adamw",
           dual_active ? " [HYBRID GPU+CPU]" : "", d, cfg->n_layers, qat, n_val_toks,
           c->uma ? 1 : 0, c->cache_coherent_uma ? ":CC" : "", c->dev_name);
    if (dual_active) {
        printf("[HYBRID-GPU+CPU] Initial split: GCN 1.1=%d microbatches, Jaguar %dT=%d microbatches (%s, zero_copy_dw=%d)\n",
               ga_gpu, ct->n_threads, ga_cpu, dual_auto_bal ? "auto-rebalance" : "fixed", d_cpu_dw_all.cpu_ptr ? 1 : 0);
    }

    int last_done_step = start_step;
    for (int step = start_step + 1; step <= end_step; step++) {
        if (cancel_flag && *cancel_flag) break;
        double ts0 = sil_now_sec();
        int prof_step = (opts->profile_gpu && (step == start_step + 2 || (end_step == start_step + 1 && step == end_step))) ? 1 : 0;
        if (prof_step) {
            c->prof_active = true;
            c->prof_n_spans = 0;
            c->prof_slot = 0;
            memset(c->prof_ms, 0, sizeof(c->prof_ms));
        } else {
            c->prof_active = false;
        }

        for (int ga = 0; ga < grad_accum; ga++) {
            int32_t* hi = h_in_all + (size_t)ga * N_tok;
            int32_t* ht = h_tgt_all + (size_t)ga * N_tok;
            for (int b = 0; b < B; b++) {
                size_t off = (size_t)((rng ^ (uint32_t)((step * grad_accum + ga) * 997 + b * 131)) % (n_train_toks - (size_t)S - 1u));
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                for (int s = 0; s < S; s++) {
                    hi[b * S + s] = tokens[off + (size_t)s];
                    ht[b * S + s] = tokens[off + (size_t)s + 1u];
                }
            }
        }

        float t_frac = (float)step / (float)(end_step > 0 ? end_step : 1);
        float lr = opts->min_lr + 0.5f * (opts->lr - opts->min_lr) * (1.0f + cosf(3.14159265f * t_frac));
        float b1 = 0.9f, b2 = 0.95f;
        float inv_bc1 = 1.0f / (1.0f - powf(b1, (float)step));
        float inv_bc2 = 1.0f / (1.0f - powf(b2, (float)step));
        float ap[8] = { lr, opts->weight_decay, b1, b2, 1e-8f, inv_bc1, inv_bc2, 1.0f };
        UploadStageSync(c, stage_up, ap, sizeof(ap), &d_adam);

        /* Wake persistent CPU microbatch coordinator in parallel on [ga_gpu .. grad_accum - 1] */
        if (dual_active && ga_cpu > 0) {
            ct->h_in_all = h_in_all;
            ct->h_tgt_all = h_tgt_all;
            ct->ga_start = ga_gpu;
            ct->ga_count = ga_cpu;
            ct->step_qat = qat;
            ResetEvent(ct->coord_done_ev);
            SetEvent(ct->coord_start_ev);
        }

        /* Pre-upload ga=0 tokens so Zero + STE + ga=0 Forward coalesce into 1 GPU submit */
        double tg0 = sil_now_sec();
        if (ga_gpu > 0) {
            UploadStageSync(c, stage_up, h_in_all, (size_t)N_tok * sizeof(int32_t), &d_toks);
            UploadStageSync(c, stage_up, h_tgt_all, (size_t)N_tok * sizeof(int32_t), &d_tgts);
        }

        /* Zero non-linear GPU gradients & quantize STE active weights once per step (linear .dw uses dw_beta=0 on ga==0) */
        c->alloc->Reset();
        c->list->Reset(c->alloc, nullptr);
        c->list->SetComputeRootSignature(c->rs);
        DispatchZeroEx(c, &p_emb.dw, p_emb.elems, false);
        DispatchZeroEx(c, &p_rms_f.dw, p_rms_f.elems, false);
        for (int32_t l = 0; l < cfg->n_layers; l++) {
            DispatchZeroEx(c, &lp[l].rms_att.dw, lp[l].rms_att.elems, false);
            DispatchZeroEx(c, &lp[l].rms_ffn.dw, lp[l].rms_ffn.elems, false);
            if (ga_gpu == 0) {
                DispatchZeroEx(c, &lp[l].wq.dw, lp[l].wq.elems, false);
                DispatchZeroEx(c, &lp[l].wk.dw, lp[l].wk.elems, false);
                DispatchZeroEx(c, &lp[l].wv.dw, lp[l].wv.elems, false);
                DispatchZeroEx(c, &lp[l].wo.dw, lp[l].wo.elems, false);
                DispatchZeroEx(c, &lp[l].w1.dw, lp[l].w1.elems, false);
                DispatchZeroEx(c, &lp[l].w3.dw, lp[l].w3.elems, false);
                DispatchZeroEx(c, &lp[l].w2.dw, lp[l].w2.elems, false);
            }
        }
        TUavBarrier(c, nullptr);
        auto quant_w = [&](GpuParam& p, int rows, int cols) {
            if (!qat) return;
            TrainRC rc = {}; rc.p0 = (uint32_t)rows; rc.p1 = (uint32_t)cols;
            c->list->SetPipelineState(c->pso_ste_t158);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, p.w.va);
            c->list->SetComputeRootUnorderedAccessView(5, p.wq.va);
            c->list->Dispatch((uint32_t)rows, 1, 1);
        };
        if (qat) {
            int ps = ProfBegin(c, 2);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                quant_w(lp[l].wq, q_dim, d);
                quant_w(lp[l].wk, kv_dim, d);
                quant_w(lp[l].wv, kv_dim, d);
                quant_w(lp[l].wo, d, q_dim);
                quant_w(lp[l].w1, ff, d);
                quant_w(lp[l].w3, ff, d);
                quant_w(lp[l].w2, d, ff);
            }
            ProfEnd(c, ps);
        }
        if (ga_gpu > 0) {
            TUavBarrier(c, nullptr);
        } else {
            SyncSubmit(c);
        }

        double gpu_loss_sum = 0.0;
        bool coalesced_bwd_opt = (!dual_active && !use_muon && ga_gpu > 0);
        for (int ga = 0; ga < ga_gpu; ga++) {
            const float dw_beta = (ga == 0) ? 0.0f : 1.0f;
            if (ga > 0) {
                UploadStageSync(c, stage_up, h_in_all + (size_t)ga * N_tok, (size_t)N_tok * sizeof(int32_t), &d_toks);
                UploadStageSync(c, stage_up, h_tgt_all + (size_t)ga * N_tok, (size_t)N_tok * sizeof(int32_t), &d_tgts);

                c->alloc->Reset();
                c->list->Reset(c->alloc, nullptr);
                c->list->SetComputeRootSignature(c->rs);
            }

            /* Embed forward -> la[0].x_in */
            {
                int pe = ProfBegin(c, 5);
                TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
                c->list->SetPipelineState(c->pso_emb_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, p_emb.w.va);
                c->list->SetComputeRootShaderResourceView(2, d_toks.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[0].x_in.va);
                c->list->Dispatch((uint32_t)((N_tok * d + 63) / 64), 1, 1);
                TUavBarrier(c, la[0].x_in.res);
                ProfEnd(c, pe);
            }

            /* Forward layers */
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                TrainBuf* x_cur = &la[l].x_in;
                TrainBuf* x_nxt = (l + 1 < cfg->n_layers) ? &la[l + 1].x_in : &x_final;

                int pr0 = ProfBegin(c, 4);
                TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
                c->list->SetPipelineState(c->pso_rms_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, x_cur->va);
                c->list->SetComputeRootShaderResourceView(2, lp[l].rms_att.w.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].x_att.va);
                c->list->SetComputeRootUnorderedAccessView(6, la[l].inv_att.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, la[l].x_att.res);
                ProfEnd(c, pr0);

                TrainBuf* wq = qat ? &lp[l].wq.wq : &lp[l].wq.w;
                TrainBuf* wk = qat ? &lp[l].wk.wq : &lp[l].wk.w;
                TrainBuf* wv = qat ? &lp[l].wv.wq : &lp[l].wv.w;
                TrainBuf* wo = qat ? &lp[l].wo.wq : &lp[l].wo.w;

                int pg0 = ProfBegin(c, 0);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)q_dim,  (uint32_t)d, &la[l].x_att, wq, &la[l].q, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wk, &la[l].k, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wv, &la[l].v, 1.0f, 0.0f, false);
                {
                    ID3D12Resource* qkv_r[3] = { la[l].q.res, la[l].k.res, la[l].v.res };
                    TUavBarrierBatch(c, qkv_r, 3);
                }
                ProfEnd(c, pg0);

                int pro0 = ProfBegin(c, 5);
                memset(&rc, 0, sizeof(rc));
                int rope_v4 = ((half_hd & 3) == 0) ? 1 : 0;
                uint32_t rope_div = rope_v4 ? (uint32_t)(half_hd / 4) : (uint32_t)half_hd;
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->n_heads; rc.p2 = (uint32_t)cfg->head_dim; rc.p3 = (uint32_t)S; rc.p4 = 0u; rc.p5 = (uint32_t)rope_v4;
                c->list->SetPipelineState(c->pso_rope);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_rcos.va);
                c->list->SetComputeRootShaderResourceView(2, d_rsin.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].q.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads * rope_div + 63u) / 64u), 1, 1);
                rc.p1 = (uint32_t)cfg->n_kv_heads;
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].k.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads * rope_div + 63u) / 64u), 1, 1);
                {
                    ID3D12Resource* qk_r[2] = { la[l].q.res, la[l].k.res };
                    TUavBarrierBatch(c, qk_r, 2);
                }
                ProfEnd(c, pro0);

                int pa0 = ProfBegin(c, 1);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)B; rc.p1 = (uint32_t)S; rc.p2 = (uint32_t)cfg->n_heads; rc.p3 = (uint32_t)cfg->n_kv_heads; rc.p4 = (uint32_t)cfg->head_dim;
                rc.f0 = 1.0f / sqrtf((float)cfg->head_dim);
                int use_fa = use_fa_all;
                int use_att64 = ((cfg->head_dim == 64 || cfg->head_dim == 128) && c->pso_attn_fwd_64);
                c->list->SetPipelineState(use_fa ? (use_fa32 ? c->pso_attn_fwd_tile32 : c->pso_attn_fwd_tile64)
                                                 : (use_att64 ? c->pso_attn_fwd_64 : c->pso_attn_fwd));
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].q.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].k.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].v.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].att_out.va);
                c->list->SetComputeRootUnorderedAccessView(6, la[l].probs.va);
                c->list->Dispatch(use_fa ? (uint32_t)(B * cfg->n_heads * ((S + 7) / 8))
                                         : (use_att64 ? (uint32_t)(N_tok * cfg->n_heads) : (uint32_t)((N_tok * cfg->n_heads + 63) / 64)), 1, 1);
                TUavBarrier(c, la[l].att_out.res);
                ProfEnd(c, pa0);

                int pg1 = ProfBegin(c, 0);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)q_dim, &la[l].att_out, wo, &la[l].x_mid, 1.0f, 1.0f, true, x_cur);
                ProfEnd(c, pg1);

                int pr1 = ProfBegin(c, 4);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
                c->list->SetPipelineState(c->pso_rms_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].x_mid.va);
                c->list->SetComputeRootShaderResourceView(2, lp[l].rms_ffn.w.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].x_ffn.va);
                c->list->SetComputeRootUnorderedAccessView(6, la[l].inv_ffn.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, la[l].x_ffn.res);
                ProfEnd(c, pr1);

                TrainBuf* w1 = qat ? &lp[l].w1.wq : &lp[l].w1.w;
                TrainBuf* w3 = qat ? &lp[l].w3.wq : &lp[l].w3.w;
                TrainBuf* w2 = qat ? &lp[l].w2.wq : &lp[l].w2.w;
                int pg2 = ProfBegin(c, 0);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &la[l].x_ffn, w1, &la[l].h1, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &la[l].x_ffn, w3, &la[l].h3, 1.0f, 0.0f, false);
                {
                    ID3D12Resource* h13_r[2] = { la[l].h1.res, la[l].h3.res };
                    TUavBarrierBatch(c, h13_r, 2);
                }
                ProfEnd(c, pg2);

                int pgl0 = ProfBegin(c, 5);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)(N_tok * ff);
                c->list->SetPipelineState(c->pso_glu_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].h1.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].h3.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].glu.va);
                c->list->Dispatch((uint32_t)((N_tok * ff + 255) / 256), 1, 1);
                TUavBarrier(c, la[l].glu.res);
                ProfEnd(c, pgl0);

                int pg3 = ProfBegin(c, 0);
                DispatchSgemmEx(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &la[l].glu, w2, x_nxt, 1.0f, 1.0f, true, &la[l].x_mid);
                ProfEnd(c, pg3);
            }

            /* Final RMSNorm + tied lm_head + CrossEntropy */
            {
                int prf = ProfBegin(c, 4);
                TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
                c->list->SetPipelineState(c->pso_rms_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, x_final.va);
                c->list->SetComputeRootShaderResourceView(2, p_rms_f.w.va);
                c->list->SetComputeRootUnorderedAccessView(5, x_norm.va);
                c->list->SetComputeRootUnorderedAccessView(6, inv_final.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, x_norm.res);
                ProfEnd(c, prf);

                int pgl = ProfBegin(c, 0);
                DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)cfg->vocab_size, (uint32_t)d, &x_norm, &p_emb.w, &logits, 1.0f, 0.0f);
                ProfEnd(c, pgl);

                int pce = ProfBegin(c, 3);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->vocab_size; rc.f0 = 1.0f / (float)(N_tok * grad_accum);
                c->list->SetPipelineState(c->pso_ce);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tgts.va);
                c->list->SetComputeRootUnorderedAccessView(5, logits.va);
                c->list->SetComputeRootUnorderedAccessView(6, losses.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, logits.res);
                ProfEnd(c, pce);
            }

            /* Split-submit boundary after Forward for 8+ layer models (keeps SraKmd submits <120ms -> 60 FPS UI) */
            if (cfg->n_layers >= 8) {
                SyncSubmit(c);
                c->alloc->Reset();
                c->list->Reset(c->alloc, nullptr);
                c->list->SetComputeRootSignature(c->rs);
            }

            /* Backward: d_x_norm = d_logits * emb; d_emb += d_logits^T * x_norm */
            {
                int pg_b0 = ProfBegin(c, 0);
                DispatchSgemmEx(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)cfg->vocab_size, &logits, &p_emb.w, &d_tmp, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 1, 0, (uint32_t)cfg->vocab_size, (uint32_t)d, (uint32_t)N_tok, &logits, &x_norm, &p_emb.dw, 1.0f, 1.0f, false);
                {
                    ID3D12Resource* lm_r[2] = { d_tmp.res, p_emb.dw.res };
                    TUavBarrierBatch(c, lm_r, 2);
                }
                ProfEnd(c, pg_b0);
            }
            DispatchZero(c, &dx, (size_t)N_tok * d);
            {
                int prfb = ProfBegin(c, 4);
                TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
                c->list->SetPipelineState(c->pso_rms_dx);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tmp.va);
                c->list->SetComputeRootShaderResourceView(2, x_final.va);
                c->list->SetComputeRootShaderResourceView(3, p_rms_f.w.va);
                c->list->SetComputeRootShaderResourceView(4, inv_final.va);
                c->list->SetComputeRootUnorderedAccessView(5, dx.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, dx.res);

                c->list->SetPipelineState(c->pso_rms_dw);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tmp.va);
                c->list->SetComputeRootShaderResourceView(2, x_final.va);
                c->list->SetComputeRootShaderResourceView(3, inv_final.va);
                c->list->SetComputeRootUnorderedAccessView(5, p_rms_f.dw.va);
                c->list->Dispatch((uint32_t)((d + 15) / 16), 1, 1);
                TUavBarrier(c, p_rms_f.dw.res);
                ProfEnd(c, prfb);
            }

            /* Backward layers */
            for (int32_t l = cfg->n_layers - 1; l >= 0; l--) {
                TrainBuf* wq = qat ? &lp[l].wq.wq : &lp[l].wq.w;
                TrainBuf* wk = qat ? &lp[l].wk.wq : &lp[l].wk.w;
                TrainBuf* wv = qat ? &lp[l].wv.wq : &lp[l].wv.w;
                TrainBuf* wo = qat ? &lp[l].wo.wq : &lp[l].wo.w;
                TrainBuf* w1 = qat ? &lp[l].w1.wq : &lp[l].w1.w;
                TrainBuf* w3 = qat ? &lp[l].w3.wq : &lp[l].w3.w;
                TrainBuf* w2 = qat ? &lp[l].w2.wq : &lp[l].w2.w;

                int pb0 = ProfBegin(c, 0);
                DispatchSgemmEx(c, 0, 0, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &dx, w2, &d_glu, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 1, 0, (uint32_t)d, (uint32_t)ff, (uint32_t)N_tok, &dx, &la[l].glu, &lp[l].w2.dw, 1.0f, dw_beta, false);
                {
                    ID3D12Resource* w2_r[2] = { d_glu.res, lp[l].w2.dw.res };
                    TUavBarrierBatch(c, w2_r, 2);
                }
                ProfEnd(c, pb0);

                int pgb = ProfBegin(c, 5);
                TrainRC rc = {}; rc.p0 = (uint32_t)(N_tok * ff);
                c->list->SetPipelineState(c->pso_glu_bwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].h1.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].h3.va);
                c->list->SetComputeRootShaderResourceView(3, d_glu.va);
                c->list->SetComputeRootUnorderedAccessView(5, d_h1.va);
                c->list->SetComputeRootUnorderedAccessView(6, d_h3.va);
                c->list->Dispatch((uint32_t)((N_tok * ff + 255) / 256), 1, 1);
                {
                    ID3D12Resource* h_r[2] = { d_h1.res, d_h3.res };
                    TUavBarrierBatch(c, h_r, 2);
                }
                ProfEnd(c, pgb);

                int pb1 = ProfBegin(c, 0);
                DispatchSgemmEx(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &d_h1, w1, &d_tmp, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 1, 0, (uint32_t)ff, (uint32_t)d, (uint32_t)N_tok, &d_h1, &la[l].x_ffn, &lp[l].w1.dw, 1.0f, dw_beta, false);
                TUavBarrier(c, d_tmp.res);
                DispatchSgemmEx(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &d_h3, w3, &d_tmp, 1.0f, 1.0f, false);
                DispatchSgemmEx(c, 1, 0, (uint32_t)ff, (uint32_t)d, (uint32_t)N_tok, &d_h3, &la[l].x_ffn, &lp[l].w3.dw, 1.0f, dw_beta, false);
                {
                    ID3D12Resource* ffn_r[3] = { d_tmp.res, lp[l].w1.dw.res, lp[l].w3.dw.res };
                    TUavBarrierBatch(c, ffn_r, 3);
                }
                ProfEnd(c, pb1);

                int prb0 = ProfBegin(c, 4);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
                c->list->SetPipelineState(c->pso_rms_dx);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tmp.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].x_mid.va);
                c->list->SetComputeRootShaderResourceView(3, lp[l].rms_ffn.w.va);
                c->list->SetComputeRootShaderResourceView(4, la[l].inv_ffn.va);
                c->list->SetComputeRootUnorderedAccessView(5, dx.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);

                c->list->SetPipelineState(c->pso_rms_dw);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tmp.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].x_mid.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].inv_ffn.va);
                c->list->SetComputeRootUnorderedAccessView(5, lp[l].rms_ffn.dw.va);
                c->list->Dispatch((uint32_t)((d + 15) / 16), 1, 1);
                {
                    ID3D12Resource* rms_r[2] = { dx.res, lp[l].rms_ffn.dw.res };
                    TUavBarrierBatch(c, rms_r, 2);
                }
                ProfEnd(c, prb0);

                int pb2 = ProfBegin(c, 0);
                DispatchSgemmEx(c, 0, 0, (uint32_t)N_tok, (uint32_t)q_dim, (uint32_t)d, &dx, wo, &d_h1, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 1, 0, (uint32_t)d, (uint32_t)q_dim, (uint32_t)N_tok, &dx, &la[l].att_out, &lp[l].wo.dw, 1.0f, dw_beta, false);
                {
                    ID3D12Resource* wo_r[2] = { d_h1.res, lp[l].wo.dw.res };
                    TUavBarrierBatch(c, wo_r, 2);
                }
                ProfEnd(c, pb2);

                int pab = ProfBegin(c, 1);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)B; rc.p1 = (uint32_t)S; rc.p2 = (uint32_t)cfg->n_heads; rc.p3 = (uint32_t)cfg->n_kv_heads; rc.p4 = (uint32_t)cfg->head_dim;
                rc.f0 = 1.0f / sqrtf((float)cfg->head_dim);
                int use_fa_bwd = use_fa_all;
                int use_att64 = ((cfg->head_dim == 64 || cfg->head_dim == 128) && c->pso_attn_dq_64 && c->pso_attn_dkv_64);
                if (use_fa_bwd) {
                    uint32_t n_blk = (uint32_t)((S + 7) / 8);
                    c->list->SetPipelineState(use_fa32 ? c->pso_attn_dq_tile32 : c->pso_attn_dq_tile64);
                    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                    c->list->SetComputeRootShaderResourceView(1, d_h1.va);
                    c->list->SetComputeRootShaderResourceView(2, la[l].q.va);
                    c->list->SetComputeRootShaderResourceView(3, la[l].k.va);
                    c->list->SetComputeRootShaderResourceView(4, la[l].v.va);
                    c->list->SetComputeRootUnorderedAccessView(5, la[l].probs.va);
                    c->list->SetComputeRootUnorderedAccessView(6, dq.va);
                    c->list->SetComputeRootUnorderedAccessView(7, d_attn_dot.va);
                    c->list->SetComputeRootUnorderedAccessView(8, la[l].att_out.va);
                    c->list->Dispatch((uint32_t)(B * cfg->n_heads * n_blk), 1, 1);
                    TUavBarrier(c, d_attn_dot.res);

                    c->list->SetPipelineState(use_fa32 ? c->pso_attn_dkv_tile32 : c->pso_attn_dkv_tile64);
                    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                    c->list->SetComputeRootShaderResourceView(1, d_h1.va);
                    c->list->SetComputeRootShaderResourceView(2, la[l].q.va);
                    c->list->SetComputeRootShaderResourceView(3, d_attn_dot.va);
                    c->list->SetComputeRootShaderResourceView(4, la[l].v.va);
                    c->list->SetComputeRootUnorderedAccessView(5, la[l].probs.va);
                    c->list->SetComputeRootUnorderedAccessView(6, dk.va);
                    c->list->SetComputeRootUnorderedAccessView(7, dv.va);
                    c->list->SetComputeRootUnorderedAccessView(8, la[l].k.va);
                    c->list->Dispatch((uint32_t)(B * cfg->n_kv_heads * n_blk), 1, 1);
                } else {
                    c->list->SetPipelineState(use_att64 ? c->pso_attn_dq_64 : c->pso_attn_dq);
                    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                    c->list->SetComputeRootShaderResourceView(1, d_h1.va);
                    c->list->SetComputeRootShaderResourceView(2, la[l].q.va);
                    c->list->SetComputeRootShaderResourceView(3, la[l].k.va);
                    c->list->SetComputeRootShaderResourceView(4, la[l].v.va);
                    c->list->SetComputeRootUnorderedAccessView(5, la[l].probs.va);
                    c->list->SetComputeRootUnorderedAccessView(6, dq.va);
                    c->list->SetComputeRootUnorderedAccessView(7, d_attn_dot.va);
                    c->list->Dispatch(use_att64 ? (uint32_t)(N_tok * cfg->n_heads) : (uint32_t)((N_tok * cfg->n_heads + 63) / 64), 1, 1);
                    TUavBarrier(c, d_attn_dot.res);

                    c->list->SetPipelineState(use_att64 ? c->pso_attn_dkv_64 : c->pso_attn_dkv);
                    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                    c->list->SetComputeRootShaderResourceView(3, d_attn_dot.va);
                    c->list->SetComputeRootUnorderedAccessView(6, dk.va);
                    c->list->SetComputeRootUnorderedAccessView(7, dv.va);
                    c->list->Dispatch(use_att64 ? (uint32_t)(N_tok * cfg->n_kv_heads) : (uint32_t)((N_tok * cfg->n_kv_heads + 63) / 64), 1, 1);
                }
                {
                    ID3D12Resource* qkv_a[3] = { dq.res, dk.res, dv.res };
                    TUavBarrierBatch(c, qkv_a, 3);
                }
                ProfEnd(c, pab);

                int prpb = ProfBegin(c, 5);
                memset(&rc, 0, sizeof(rc));
                int rope_v4b = ((half_hd & 3) == 0) ? 1 : 0;
                uint32_t rope_divb = rope_v4b ? (uint32_t)(half_hd / 4) : (uint32_t)half_hd;
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->n_heads; rc.p2 = (uint32_t)cfg->head_dim; rc.p3 = (uint32_t)S; rc.p4 = 1u; rc.p5 = (uint32_t)rope_v4b;
                c->list->SetPipelineState(c->pso_rope);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_rcos.va);
                c->list->SetComputeRootShaderResourceView(2, d_rsin.va);
                c->list->SetComputeRootUnorderedAccessView(5, dq.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads * rope_divb + 63u) / 64u), 1, 1);
                rc.p1 = (uint32_t)cfg->n_kv_heads;
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootUnorderedAccessView(5, dk.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads * rope_divb + 63u) / 64u), 1, 1);
                {
                    ID3D12Resource* qk_b[2] = { dq.res, dk.res };
                    TUavBarrierBatch(c, qk_b, 2);
                }
                ProfEnd(c, prpb);

                int pb3 = ProfBegin(c, 0);
                DispatchSgemmEx(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)q_dim,  &dq, wq, &d_tmp, 1.0f, 0.0f, false);
                DispatchSgemmEx(c, 1, 0, (uint32_t)q_dim,  (uint32_t)d, (uint32_t)N_tok, &dq, &la[l].x_att, &lp[l].wq.dw, 1.0f, dw_beta, false);
                TUavBarrier(c, d_tmp.res);
                DispatchSgemmEx(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)kv_dim, &dk, wk, &d_tmp, 1.0f, 1.0f, false);
                DispatchSgemmEx(c, 1, 0, (uint32_t)kv_dim, (uint32_t)d, (uint32_t)N_tok, &dk, &la[l].x_att, &lp[l].wk.dw, 1.0f, dw_beta, false);
                TUavBarrier(c, d_tmp.res);
                DispatchSgemmEx(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)kv_dim, &dv, wv, &d_tmp, 1.0f, 1.0f, false);
                DispatchSgemmEx(c, 1, 0, (uint32_t)kv_dim, (uint32_t)d, (uint32_t)N_tok, &dv, &la[l].x_att, &lp[l].wv.dw, 1.0f, dw_beta, false);
                {
                    ID3D12Resource* qkv_b[4] = { d_tmp.res, lp[l].wq.dw.res, lp[l].wk.dw.res, lp[l].wv.dw.res };
                    TUavBarrierBatch(c, qkv_b, 4);
                }
                ProfEnd(c, pb3);

                int prb1 = ProfBegin(c, 4);
                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
                c->list->SetPipelineState(c->pso_rms_dx);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tmp.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].x_in.va);
                c->list->SetComputeRootShaderResourceView(3, lp[l].rms_att.w.va);
                c->list->SetComputeRootShaderResourceView(4, la[l].inv_att.va);
                c->list->SetComputeRootUnorderedAccessView(5, dx.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);

                c->list->SetPipelineState(c->pso_rms_dw);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tmp.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].x_in.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].inv_att.va);
                c->list->SetComputeRootUnorderedAccessView(5, lp[l].rms_att.dw.va);
                c->list->Dispatch((uint32_t)((d + 15) / 16), 1, 1);
                {
                    ID3D12Resource* rms_a[2] = { dx.res, lp[l].rms_att.dw.res };
                    TUavBarrierBatch(c, rms_a, 2);
                }
                ProfEnd(c, prb1);

                /* Mid-backward split for large models (e.g. Shale-25M) to keep D3D11 UI at 60 FPS */
                if (cfg->d_model >= 400 && cfg->n_layers >= 10 && l == cfg->n_layers / 2) {
                    SyncSubmit(c);
                    c->alloc->Reset();
                    c->list->Reset(c->alloc, nullptr);
                    c->list->SetComputeRootSignature(c->rs);
                }
            }

            /* Embed bwd */
            {
                int peb = ProfBegin(c, 5);
                TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
                c->list->SetPipelineState(c->pso_emb_bwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_toks.va);
                c->list->SetComputeRootShaderResourceView(2, dx.va);
                c->list->SetComputeRootUnorderedAccessView(5, p_emb.dw.va);
                c->list->Dispatch((uint32_t)((N_tok * d + 63) / 64), 1, 1);
                TUavBarrier(c, p_emb.dw.res);
                ProfEnd(c, peb);
            }
            if (!coalesced_bwd_opt || ga < ga_gpu - 1) {
                SyncSubmit(c);

                ReadbackStageSync(c, stage_rb, &losses, (size_t)N_tok * sizeof(float), h_loss);
                double lsum = 0.0;
                for (int i = 0; i < N_tok; i++) lsum += h_loss[i];
                gpu_loss_sum += lsum / (double)N_tok;
            }
        }
        double gpu_ms = (sil_now_sec() - tg0) * 1000.0;

        double merge_ms = 0.0, rb_ms = 0.0;
        if (dual_active && ga_cpu > 0) {
            WaitForSingleObject(ct->coord_done_ev, INFINITE);
            double tm0 = sil_now_sec();
            if (!d_cpu_dw_all.cpu_ptr) {
                UploadStageSync(c, stage_up, ct->dw_base, po.total_bytes, &d_cpu_dw_all);
            }

            c->alloc->Reset();
            c->list->Reset(c->alloc, nullptr);
            c->list->SetComputeRootSignature(c->rs);
            auto merge_dw = [&](GpuParam& p, size_t byte_off) {
                TrainRC rc = {}; rc.p0 = (uint32_t)p.elems;
                c->list->SetPipelineState(c->pso_vec_add);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_cpu_dw_all.va + (UINT64)byte_off);
                c->list->SetComputeRootUnorderedAccessView(5, p.dw.va);
                c->list->Dispatch((uint32_t)((p.elems + 63u) / 64u), 1, 1);
                TUavBarrier(c, p.dw.res);
            };
            merge_dw(p_emb, po.emb);
            merge_dw(p_rms_f, po.rms_f);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                merge_dw(lp[l].rms_att, po.L[l].ra);
                merge_dw(lp[l].rms_ffn, po.L[l].rf);
                merge_dw(lp[l].wq, po.L[l].wq);
                merge_dw(lp[l].wk, po.L[l].wk);
                merge_dw(lp[l].wv, po.L[l].wv);
                merge_dw(lp[l].wo, po.L[l].wo);
                merge_dw(lp[l].w1, po.L[l].w1);
                merge_dw(lp[l].w3, po.L[l].w3);
                merge_dw(lp[l].w2, po.L[l].w2);
            }
            merge_ms = (sil_now_sec() - tm0) * 1000.0;
        } else if (!coalesced_bwd_opt) {
            c->alloc->Reset();
            c->list->Reset(c->alloc, nullptr);
            c->list->SetComputeRootSignature(c->rs);
        }

        /* Optimizer update (AdamW or Hybrid Muon NS5 + AdamW) */
        double tm1 = sil_now_sec();
        {
            int po_s = ProfBegin(c, 6);
            DispatchAdamW(c, &p_emb, &d_adam);
            DispatchAdamW(c, &p_rms_f, &d_adam);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                DispatchAdamW(c, &lp[l].rms_att, &d_adam);
                DispatchAdamW(c, &lp[l].rms_ffn, &d_adam);
                if (!use_muon) {
                    DispatchAdamW(c, &lp[l].wq, &d_adam);
                    DispatchAdamW(c, &lp[l].wk, &d_adam);
                    DispatchAdamW(c, &lp[l].wv, &d_adam);
                    DispatchAdamW(c, &lp[l].wo, &d_adam);
                    DispatchAdamW(c, &lp[l].w1, &d_adam);
                    DispatchAdamW(c, &lp[l].w3, &d_adam);
                    DispatchAdamW(c, &lp[l].w2, &d_adam);
                }
            }
            ProfEnd(c, po_s);
        }

        if (use_muon) {
            SyncSubmit(c);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
                int pm = ProfBegin(c, 6);
                DispatchMuonNS5(c, &lp[l].wq, (uint32_t)q_dim,  (uint32_t)d, lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                DispatchMuonNS5(c, &lp[l].wk, (uint32_t)kv_dim, (uint32_t)d, lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                DispatchMuonNS5(c, &lp[l].wv, (uint32_t)kv_dim, (uint32_t)d, lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                DispatchMuonNS5(c, &lp[l].wo, (uint32_t)d, (uint32_t)q_dim,  lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                DispatchMuonNS5(c, &lp[l].w1, (uint32_t)ff, (uint32_t)d,     lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                DispatchMuonNS5(c, &lp[l].w3, (uint32_t)ff, (uint32_t)d,     lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                DispatchMuonNS5(c, &lp[l].w2, (uint32_t)d, (uint32_t)ff,     lr, opts->weight_decay, &mu_X, &mu_X2, &mu_A, &mu_A2, &mu_B, &mu_partial, &mu_inv);
                ProfEnd(c, pm);
                SyncSubmit(c);
            }
            c->alloc->Reset(); c->list->Reset(c->alloc, nullptr); c->list->SetComputeRootSignature(c->rs);
        }

        int need_rb = (dual_active && ga_cpu > 0 && step < end_step && !(cancel_flag && *cancel_flag)) ? 1 : 0;
        if (need_rb) {
            /* Ensure all AdamW UAV writes complete before batched CopyBufferRegion readback */
            TUavBarrier(c, nullptr);
            auto q_rb = [&](const TrainBuf* src, size_t elems, size_t byte_off) {
                c->list->CopyBufferRegion(stage_rb, (UINT64)byte_off, src->res, 0, elems * sizeof(float));
            };
            q_rb(&p_emb.w, (size_t)cfg->vocab_size * d, po.emb);
            q_rb(&p_rms_f.w, (size_t)d, po.rms_f);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                q_rb(&lp[l].rms_att.w, (size_t)d, po.L[l].ra);
                q_rb(&lp[l].rms_ffn.w, (size_t)d, po.L[l].rf);
                q_rb(&lp[l].wq.w, (size_t)q_dim * d, po.L[l].wq);
                q_rb(&lp[l].wk.w, (size_t)kv_dim * d, po.L[l].wk);
                q_rb(&lp[l].wv.w, (size_t)kv_dim * d, po.L[l].wv);
                q_rb(&lp[l].wo.w, (size_t)d * q_dim, po.L[l].wo);
                q_rb(&lp[l].w1.w, (size_t)ff * d, po.L[l].w1);
                q_rb(&lp[l].w3.w, (size_t)ff * d, po.L[l].w3);
                q_rb(&lp[l].w2.w, (size_t)d * ff, po.L[l].w2);
            }
        }
        SyncSubmit(c);
        merge_ms += (sil_now_sec() - tm1) * 1000.0;
        if (coalesced_bwd_opt) {
            ReadbackStageSync(c, stage_rb, &losses, (size_t)N_tok * sizeof(float), h_loss);
            double lsum = 0.0;
            for (int i = 0; i < N_tok; i++) lsum += h_loss[i];
            gpu_loss_sum += lsum / (double)N_tok;
        }

        if (need_rb) {
            double tr0 = sil_now_sec();
            uint8_t* mp = rb_ptr;
            int mapped_temp = 0;
            if (!mp && SUCCEEDED(stage_rb->Map(0, nullptr, (void**)&mp)) && mp) mapped_temp = 1;
            if (mp) {
                if (ct->worker_wake_ev) SetEvent(ct->worker_wake_ev);
                CpuCopyTask cp = { ct->w_base, mp, po.total_bytes };
                cpu_train_par(ct, cpu_copy_worker, &cp);
                if (ct->worker_wake_ev) ResetEvent(ct->worker_wake_ev);
                if (mapped_temp) {
                    D3D12_RANGE empty = { 0, 0 };
                    stage_rb->Unmap(0, &empty);
                }
            }
            rb_ms = (sil_now_sec() - tr0) * 1000.0;
        }

        float avg_loss = (float)((gpu_loss_sum + ((dual_active && ga_cpu > 0) ? ct->loss_sum : 0.0)) / (double)grad_accum);
        double dt = sil_now_sec() - ts0;
        double tps = (double)(N_tok * grad_accum) / (dt > 1e-6 ? dt : 1e-6);

        InterlockedExchange(&g_hyb_ga_gpu, dual_active ? ga_gpu : grad_accum);
        InterlockedExchange(&g_hyb_ga_cpu, dual_active ? ga_cpu : 0);
        InterlockedExchange(&g_hyb_gpu_ms_x10, (LONG)(gpu_ms * 10.0));
        InterlockedExchange(&g_hyb_cpu_ms_x10, (dual_active && ga_cpu > 0) ? (LONG)(ct->elapsed_ms * 10.0) : 0);
#if defined(SIL_XBOX_UWP)
        xbox_telemetry_add_mem_bytes((uint64_t)po.total_bytes * 3ull * (uint64_t)grad_accum);
#endif
        if (progress_cb) progress_cb(step, end_step, avg_loss, tps, progress_user);
        if (step == start_step + 1 || step == end_step || (step % 5) == 0) {
            if (dual_active) {
                printf("[HYBRID-GPU+CPU] step %4d/%d | loss=%.4f | lr=%.5f | %.1f tok/s | split=%dG+%dC (gpu=%.0fms cpu=%.0fms merge=%.0fms rb=%.0fms | sgemm=%.0f ce=%.0f attn=%.0f)\n",
                       step, end_step, avg_loss, lr, tps, ga_gpu, ga_cpu,
                       gpu_ms, (ga_cpu > 0) ? ct->elapsed_ms : 0.0, merge_ms, rb_ms,
                       (ga_cpu > 0) ? ct->t_sgemm_ms : 0.0, (ga_cpu > 0) ? ct->t_ce_ms : 0.0, (ga_cpu > 0) ? ct->t_attn_ms : 0.0);
            } else {
                printf("[D3D12-TRAIN] step %4d/%d | loss=%.4f | lr=%.5f | %.1f tok/s\n",
                       step, end_step, avg_loss, lr, tps);
            }
        }
        if (prof_step) {
            double ptot = 0.0;
            for (int pi = 0; pi < 7; pi++) ptot += c->prof_ms[pi];
            if (ptot > 0.0) {
                printf("[D3D12-PROF] step %d GPU=%.1fms | SGEMM=%.1fms (%.0f%%) | Attn=%.1fms (%.0f%%) | STE=%.1fms | CE=%.1fms | RMS=%.1fms | RoPE/GLU/Emb=%.1fms | Opt=%.1fms\n",
                       step, ptot, c->prof_ms[0], c->prof_ms[0] * 100.0 / ptot,
                       c->prof_ms[1], c->prof_ms[1] * 100.0 / ptot,
                       c->prof_ms[2], c->prof_ms[3], c->prof_ms[4], c->prof_ms[5], c->prof_ms[6]);
                fflush(stdout);
            }
            c->prof_active = false;
        }
        prior_elapsed += dt;
        last_done_step = step;
        if (opts->eval_every > 0 && ((step % opts->eval_every) == 0 || step == end_step)) {
            eval_val(step);
        }
        if (opts->ckpt_every > 0 && (step % opts->ckpt_every) == 0 && step < end_step) {
            save_ckpt(step, end_step);
        }

        if (dual_active && dual_auto_bal && ga_gpu > 0 && ga_cpu > 0) {
            double g_mb = gpu_ms / (double)ga_gpu;
            double c_mb = ct->elapsed_ms / (double)ga_cpu;
            ema_gpu_mb = (ema_gpu_mb <= 0.0) ? g_mb : (0.7 * ema_gpu_mb + 0.3 * g_mb);
            ema_cpu_mb = (ema_cpu_mb <= 0.0) ? c_mb : (0.7 * ema_cpu_mb + 0.3 * c_mb);
            if (step == 1 && c_mb > g_mb * (double)grad_accum) {
                ga_cpu = 0;
                ga_gpu = grad_accum;
            } else if (step == 2 || (step % 3) == 0) {
                int best_c = ga_cpu;
                double best_t = 1e18;
                for (int ci = 0; ci < grad_accum; ci++) {
                    double tg = (double)(grad_accum - ci) * ema_gpu_mb;
                    double tc = (double)ci * ema_cpu_mb;
                    double mx = (tg > tc) ? tg : tc;
                    if (mx < best_t) { best_t = mx; best_c = ci; }
                }
                if (best_c != ga_cpu) {
                    ga_cpu = best_c;
                    ga_gpu = grad_accum - ga_cpu;
                }
            }
        }
        Sleep(4);
    }

    if (last_done_step > start_step) save_ckpt(last_done_step, end_step);
    free(ckpt_tmp);
    if (use_muon) {
        FreeTrainBuf(&mu_X); FreeTrainBuf(&mu_X2); FreeTrainBuf(&mu_A); FreeTrainBuf(&mu_A2);
        FreeTrainBuf(&mu_B); FreeTrainBuf(&mu_partial); FreeTrainBuf(&mu_inv);
    }

    /* Copy trained FP32 weights back to SilModel */
    ReadbackTrainBytes(c, &p_emb.w, (size_t)cfg->vocab_size * d * sizeof(float), model->token_emb);
    ReadbackTrainBytes(c, &p_rms_f.w, (size_t)d * sizeof(float), model->rms_final);
    memcpy(model->lm_head.f32, model->token_emb, (size_t)cfg->vocab_size * d * sizeof(float));
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        SilLayer* L = &model->layers[l];
        ReadbackTrainBytes(c, &lp[l].rms_att.w, (size_t)d * sizeof(float), L->rms_att);
        ReadbackTrainBytes(c, &lp[l].rms_ffn.w, (size_t)d * sizeof(float), L->rms_ffn);
        ReadbackTrainBytes(c, &lp[l].wq.w, (size_t)q_dim * d * sizeof(float), L->wq.f32);
        ReadbackTrainBytes(c, &lp[l].wk.w, (size_t)kv_dim * d * sizeof(float), L->wk.f32);
        ReadbackTrainBytes(c, &lp[l].wv.w, (size_t)kv_dim * d * sizeof(float), L->wv.f32);
        ReadbackTrainBytes(c, &lp[l].wo.w, (size_t)d * q_dim * sizeof(float), L->wo.f32);
        ReadbackTrainBytes(c, &lp[l].w1.w, (size_t)ff * d * sizeof(float), L->w1.f32);
        ReadbackTrainBytes(c, &lp[l].w3.w, (size_t)ff * d * sizeof(float), L->w3.f32);
        ReadbackTrainBytes(c, &lp[l].w2.w, (size_t)d * ff * sizeof(float), L->w2.f32);
    }

    if (dual_active) {
        InterlockedExchange(&g_hyb_ga_gpu, 0);
        InterlockedExchange(&g_hyb_ga_cpu, 0);
        InterlockedExchange(&g_hyb_gpu_ms_x10, 0);
        InterlockedExchange(&g_hyb_cpu_ms_x10, 0);
        SetThreadPriority(GetCurrentThread(), prev_prio);
        if (rb_ptr) {
            D3D12_RANGE empty = { 0, 0 };
            stage_rb->Unmap(0, &empty);
            rb_ptr = nullptr;
        }
        FreeCpuTrainCtx(ct);
        FreeTrainBuf(&d_cpu_dw_all);
        if (h_dw_pack) sil_os_free_aligned(h_dw_pack);
    }
    SafeRelT(stage_up);
    SafeRelT(stage_rb);
    free(h_in_all); free(h_tgt_all); free(h_loss);
    FreeTrainBuf(&d_toks); FreeTrainBuf(&d_tgts); FreeTrainBuf(&d_rcos); FreeTrainBuf(&d_rsin); FreeTrainBuf(&d_adam);
    FreeTrainBuf(&x_final); FreeTrainBuf(&x_norm); FreeTrainBuf(&inv_final); FreeTrainBuf(&logits); FreeTrainBuf(&losses);
    FreeTrainBuf(&dx); FreeTrainBuf(&d_tmp); FreeTrainBuf(&dq); FreeTrainBuf(&dk); FreeTrainBuf(&dv); FreeTrainBuf(&d_attn_dot);
    FreeTrainBuf(&d_h1); FreeTrainBuf(&d_h3); FreeTrainBuf(&d_glu);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        FreeTrainBuf(&la[l].x_in); FreeTrainBuf(&la[l].x_att); FreeTrainBuf(&la[l].inv_att);
        FreeTrainBuf(&la[l].q); FreeTrainBuf(&la[l].k); FreeTrainBuf(&la[l].v);
        FreeTrainBuf(&la[l].probs); FreeTrainBuf(&la[l].att_out); FreeTrainBuf(&la[l].x_mid);
        FreeTrainBuf(&la[l].x_ffn); FreeTrainBuf(&la[l].inv_ffn); FreeTrainBuf(&la[l].h1);
        FreeTrainBuf(&la[l].h3); FreeTrainBuf(&la[l].glu);
        FreeParam(&lp[l].rms_att); FreeParam(&lp[l].rms_ffn);
        FreeParam(&lp[l].wq); FreeParam(&lp[l].wk); FreeParam(&lp[l].wv); FreeParam(&lp[l].wo);
        FreeParam(&lp[l].w1); FreeParam(&lp[l].w3); FreeParam(&lp[l].w2);
    }
    free(la); free(lp);
    FreeParam(&p_emb); FreeParam(&p_rms_f);
    FreeTrainCtx(c);
    return model;
}

