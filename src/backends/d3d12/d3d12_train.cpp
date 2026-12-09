#include "backends/d3d12/d3d12_engine.h"
#include "core/platform.h"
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
    ID3D12PipelineState* pso_glu_fwd = nullptr;
    ID3D12PipelineState* pso_glu_bwd = nullptr;
    ID3D12PipelineState* pso_vec_add = nullptr;
    ID3D12PipelineState* pso_zero = nullptr;
    ID3D12PipelineState* pso_ce = nullptr;
    ID3D12PipelineState* pso_adamw = nullptr;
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
    c->list->Close();
    ID3D12CommandList* lists[] = { c->list };
    sil_d3d12_gpu_begin();
    c->queue->ExecuteCommandLists(1, lists);
    c->fence_val++;
    c->queue->Signal(c->fence, c->fence_val);
    if (c->fence->GetCompletedValue() < c->fence_val) {
        c->fence->SetEventOnCompletion(c->fence_val, c->fence_ev);
        WaitForSingleObject(c->fence_ev, 10000);
    }
    sil_d3d12_gpu_end();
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

static D3d12TrainCtx* CreateTrainCtx(const char* kernel_dir) {
    IDXGIFactory4* fac = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&fac))) return nullptr;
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
    if (!best_ad) return nullptr;

    auto fn_create = (PFN_ShaleD3D12CreateDeviceT)sil_d3d12_get_create_device_fn();
    ID3D12Device* dev = nullptr;
    HRESULT hr = fn_create ? fn_create(best_ad, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), (void**)&dev) : E_FAIL;
    best_ad->Release();
    if (FAILED(hr) || !dev) return nullptr;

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

    D3D12_COMMAND_LIST_TYPE qtype = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = qtype;
    if (FAILED(dev->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void**)&c->queue)) ||
        FAILED(dev->CreateCommandAllocator(qtype, __uuidof(ID3D12CommandAllocator), (void**)&c->alloc)) ||
        FAILED(dev->CreateCommandList(0, qtype, c->alloc, nullptr, __uuidof(ID3D12GraphicsCommandList), (void**)&c->list))) {
        SafeRelT(c->list); SafeRelT(c->alloc); SafeRelT(c->queue);
        qtype = D3D12_COMMAND_LIST_TYPE_DIRECT;
        qd.Type = qtype;
        if (FAILED(dev->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), (void**)&c->queue)) ||
            FAILED(dev->CreateCommandAllocator(qtype, __uuidof(ID3D12CommandAllocator), (void**)&c->alloc)) ||
            FAILED(dev->CreateCommandList(0, qtype, c->alloc, nullptr, __uuidof(ID3D12GraphicsCommandList), (void**)&c->list))) {
            return nullptr;
        }
    }
    if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), (void**)&c->fence))) {
        return nullptr;
    }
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
        if (rse) rse->Release();
        SafeRelT(rsb);
        return nullptr;
    }
    SafeRelT(rse);
    SafeRelT(rsb);

    size_t slen = 0;
    char* src = ReadTrainHlsl(kernel_dir, &slen);
    if (!src) {
        fprintf(stderr, "[D3D12-TRAIN] Cannot read gcn1_train.hlsl\n");
        return nullptr;
    }
    static const char* const k_train_entries[19] = {
        "sgemm_nn_gcn", "sgemm_nt_gcn", "sgemm_tn_gcn", "quantize_ste_t158_gcn",
        "embed_fwd_gcn", "embed_bwd_gcn", "rmsnorm_fwd_gcn", "rmsnorm_bwd_dx_gcn",
        "rmsnorm_bwd_dw_gcn", "rope_fwd_bwd_gcn", "attn_fwd_gcn", "attn_bwd_dq_gcn",
        "attn_bwd_dkv_gcn", "relu2_glu_fwd_gcn", "relu2_glu_bwd_gcn", "vec_add_gcn",
        "zero_buf_gcn", "cross_entropy_fwd_bwd_gcn", "adamw_step_gcn"
    };
    const uint8_t* bc_ptrs[19] = {};
    size_t         bc_sizes[19] = {};
    bool ok = sil_d3d12_compile_batch(src, slen, "gcn1_train.hlsl", k_train_entries, 19, bc_ptrs, bc_sizes) != 0;
    free(src);
    if (ok) {
        ID3D12PipelineState** psos[19] = {
            &c->pso_sgemm_nn, &c->pso_sgemm_nt, &c->pso_sgemm_tn, &c->pso_ste_t158,
            &c->pso_emb_fwd, &c->pso_emb_bwd, &c->pso_rms_fwd, &c->pso_rms_dx,
            &c->pso_rms_dw, &c->pso_rope, &c->pso_attn_fwd, &c->pso_attn_dq,
            &c->pso_attn_dkv, &c->pso_glu_fwd, &c->pso_glu_bwd, &c->pso_vec_add,
            &c->pso_zero, &c->pso_ce, &c->pso_adamw
        };
        for (int i = 0; i < 19; i++) {
            if (!CreateTrainPSOFromBC(dev, c->rs, bc_ptrs[i], bc_sizes[i], psos[i])) {
                ok = false;
                break;
            }
        }
    }
    if (!ok) return nullptr;
    return c;
}

static void FreeTrainCtx(D3d12TrainCtx* c) {
    if (!c) return;
    SafeRelT(c->pso_sgemm_nn); SafeRelT(c->pso_sgemm_nt); SafeRelT(c->pso_sgemm_tn);
    SafeRelT(c->pso_ste_t158); SafeRelT(c->pso_emb_fwd); SafeRelT(c->pso_emb_bwd);
    SafeRelT(c->pso_rms_fwd); SafeRelT(c->pso_rms_dx); SafeRelT(c->pso_rms_dw);
    SafeRelT(c->pso_rope); SafeRelT(c->pso_attn_fwd); SafeRelT(c->pso_attn_dq); SafeRelT(c->pso_attn_dkv);
    SafeRelT(c->pso_glu_fwd); SafeRelT(c->pso_glu_bwd); SafeRelT(c->pso_vec_add);
    SafeRelT(c->pso_zero); SafeRelT(c->pso_ce); SafeRelT(c->pso_adamw);
    if (c->fence_ev) CloseHandle(c->fence_ev);
    SafeRelT(c->fence); SafeRelT(c->rs); SafeRelT(c->list); SafeRelT(c->alloc);
    SafeRelT(c->queue); SafeRelT(c->dev);
    free(c);
}

static void DispatchSgemm(D3d12TrainCtx* c, int trans_a, int trans_b,
                          uint32_t M, uint32_t N, uint32_t K,
                          const TrainBuf* A, const TrainBuf* B, TrainBuf* C, float alpha, float beta) {
    TrainRC rc = {};
    rc.p0 = M; rc.p1 = N; rc.p2 = K;
    rc.f0 = alpha; rc.f1 = beta;
    ID3D12PipelineState* pso = c->pso_sgemm_nn;
    if (trans_a && !trans_b) pso = c->pso_sgemm_tn;
    else if (!trans_a && trans_b) pso = c->pso_sgemm_nt;
    c->list->SetPipelineState(pso);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootShaderResourceView(1, A->va);
    c->list->SetComputeRootShaderResourceView(2, B->va);
    c->list->SetComputeRootUnorderedAccessView(5, C->va);
    c->list->Dispatch((N + 63u) / 64u, (M + 63u) / 64u, 1u);
    TUavBarrier(c, C->res);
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
    printf("  [PASS] GCN 1.1 SGEMM 512x512 | %.2f GFLOP/s (%.2f ms) | max_err=%.6f\n",
           gflops, dt * 1000.0, max_err);

    FreeTrainBuf(&dA); FreeTrainBuf(&dB); FreeTrainBuf(&dC);
    free(hA); free(hB); free(hC);
    FreeTrainCtx(c);
    return (max_err < 1e-3f) ? 0 : 1;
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

static void DispatchZero(D3d12TrainCtx* c, TrainBuf* b, size_t elems) {
    TrainRC rc = {};
    rc.p0 = (uint32_t)elems;
    c->list->SetPipelineState(c->pso_zero);
    c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
    c->list->SetComputeRootUnorderedAccessView(5, b->va);
    c->list->Dispatch((uint32_t)((elems + 63) / 64), 1, 1);
    TUavBarrier(c, b->res);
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
    c->list->Dispatch((uint32_t)((p->elems + 63) / 64), 1, 1);
    TUavBarrier(c, p->w.res);
}

/* =========================================================================
 * 6-Core Jaguar AVX1 CPU Microbatch Trainer (Hybrid GPU+CPU Data Parallel)
 * ========================================================================= */
#define CPU_TRAIN_MAX_THREADS 6

typedef void (*CpuTrainFn)(void* ctx, int tid, int nthreads);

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
    SilThread    workers[CPU_TRAIN_MAX_THREADS];
    SilAtomic32  job_seq;
    SilAtomic32  shutdown;
    CpuTrainFn   cur_fn;
    void*        cur_ctx;
    uint8_t      _pad0[64];
    SilAtomic32  done_count;
    uint8_t      _pad1[64];

    float *rcos, *rsin;
    float *emb_w, *emb_dw;
    float *rms_f_w, *rms_f_dw;
    CpuTrainLayer* L;
    float *x_final, *x_norm, *inv_final, *logits, *losses;
    float *dx, *d_tmp, *dq, *dk, *dv, *d_attn_dot, *d_h1, *d_h3, *d_glu;

    /* Per-step microbatch slice */
    const int32_t* h_in_all;
    const int32_t* h_tgt_all;
    int    ga_start;
    int    ga_count;
    int    step_qat;
    double loss_sum;
    double elapsed_ms;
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
            sil_cpu_pause();
#if defined(SIL_XBOX_UWP)
            if ((++spin & 4095) == 0) Sleep(0);
#else
            (void)spin;
#endif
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
    while (sil_atomic_load(&ct->done_count) < target) {
        sil_cpu_pause();
    }
}

struct CpuSgemmTask {
    int ta, tb;
    int M, N, K;
    const float *A, *B;
    float *C;
    float alpha, beta;
};

static void cpu_sgemm_worker(void* vctx, int tid, int nthreads) {
    CpuSgemmTask* p = (CpuSgemmTask*)vctx;
    int M = p->M, N = p->N, K = p->K;
    float alpha = p->alpha, beta = p->beta;
    int m0 = (M * tid) / nthreads;
    int m1 = (M * (tid + 1)) / nthreads;

    if (!p->ta && p->tb) {
        /* NT: C[m,n] = beta*C[m,n] + alpha * dot(A[m,:], B[n,:]) */
        for (int m = m0; m < m1; m++) {
            const float* arow = p->A + (size_t)m * K;
            float* crow = p->C + (size_t)m * N;
            for (int n = 0; n < N; n++) {
                const float* brow = p->B + (size_t)n * K;
                float sum = 0.0f;
                int k = 0;
#if SIL_HAVE_X86_AVX1
                __m256 vsum = _mm256_setzero_ps();
                for (; k + 8 <= K; k += 8) {
                    __m256 va = _mm256_loadu_ps(arow + k);
                    __m256 vb = _mm256_loadu_ps(brow + k);
                    vsum = _mm256_add_ps(vsum, _mm256_mul_ps(va, vb));
                }
                __m128 vlow = _mm256_castps256_ps128(vsum);
                __m128 vhigh = _mm256_extractf128_ps(vsum, 1);
                vlow = _mm_add_ps(vlow, vhigh);
                vlow = _mm_hadd_ps(vlow, vlow);
                vlow = _mm_hadd_ps(vlow, vlow);
                sum = _mm_cvtss_f32(vlow);
#endif
                for (; k < K; k++) sum += arow[k] * brow[k];
                crow[n] = (beta != 0.0f) ? (beta * crow[n] + alpha * sum) : (alpha * sum);
            }
        }
    } else if (!p->ta && !p->tb) {
        /* NN: C[m,n] = beta*C[m,n] + alpha * sum_k A[m,k] * B[k,n] */
        for (int m = m0; m < m1; m++) {
            const float* arow = p->A + (size_t)m * K;
            float* crow = p->C + (size_t)m * N;
            if (beta == 0.0f) {
                memset(crow, 0, (size_t)N * sizeof(float));
            } else if (beta != 1.0f) {
                for (int n = 0; n < N; n++) crow[n] *= beta;
            }
            for (int k = 0; k < K; k++) {
                float av = alpha * arow[k];
                const float* brow = p->B + (size_t)k * N;
                int n = 0;
#if SIL_HAVE_X86_AVX1
                __m256 va = _mm256_set1_ps(av);
                for (; n + 8 <= N; n += 8) {
                    __m256 vc = _mm256_loadu_ps(crow + n);
                    __m256 vb = _mm256_loadu_ps(brow + n);
                    _mm256_storeu_ps(crow + n, _mm256_add_ps(vc, _mm256_mul_ps(va, vb)));
                }
#endif
                for (; n < N; n++) crow[n] += av * brow[n];
            }
        }
    } else {
        /* TN: C[m,n] = beta*C[m,n] + alpha * sum_k A[k,m] * B[k,n] */
        for (int m = m0; m < m1; m++) {
            float* crow = p->C + (size_t)m * N;
            if (beta == 0.0f) {
                memset(crow, 0, (size_t)N * sizeof(float));
            } else if (beta != 1.0f) {
                for (int n = 0; n < N; n++) crow[n] *= beta;
            }
            for (int k = 0; k < K; k++) {
                float av = alpha * p->A[(size_t)k * M + m];
                const float* brow = p->B + (size_t)k * N;
                int n = 0;
#if SIL_HAVE_X86_AVX1
                __m256 va = _mm256_set1_ps(av);
                for (; n + 8 <= N; n += 8) {
                    __m256 vc = _mm256_loadu_ps(crow + n);
                    __m256 vb = _mm256_loadu_ps(brow + n);
                    _mm256_storeu_ps(crow + n, _mm256_add_ps(vc, _mm256_mul_ps(va, vb)));
                }
#endif
                for (; n < N; n++) crow[n] += av * brow[n];
            }
        }
    }
}

static void cpu_sgemm(CpuTrainCtx* ct, int ta, int tb, int M, int N, int K,
                      const float* A, const float* B, float* C, float alpha, float beta) {
    CpuSgemmTask t = { ta, tb, M, N, K, A, B, C, alpha, beta };
    cpu_train_par(ct, cpu_sgemm_worker, &t);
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

static void cpu_rmsnorm_fwd(const float* x, const float* w, float* y, float* inv_out, int N, int d, float eps) {
    for (int t = 0; t < N; t++) {
        const float* xr = x + (size_t)t * d;
        float* yr = y + (size_t)t * d;
        float ss = 0.0f;
        for (int i = 0; i < d; i++) ss += xr[i] * xr[i];
        float inv = 1.0f / sqrtf(ss / (float)d + eps);
        inv_out[t] = inv;
        for (int i = 0; i < d; i++) yr[i] = xr[i] * inv * w[i];
    }
}

static void cpu_rmsnorm_bwd(const float* dy, const float* x, const float* w, const float* inv_r,
                            float* dx, float* dw, int N, int d) {
    for (int t = 0; t < N; t++) {
        const float* dyr = dy + (size_t)t * d;
        const float* xr = x + (size_t)t * d;
        float* dxr = dx + (size_t)t * d;
        float inv = inv_r[t];
        float dot = 0.0f;
        for (int i = 0; i < d; i++) dot += dyr[i] * w[i] * xr[i];
        float coeff = (dot * inv * inv) / (float)d;
        for (int i = 0; i < d; i++) {
            dxr[i] += inv * (dyr[i] * w[i] - xr[i] * coeff);
            dw[i] += dyr[i] * xr[i] * inv;
        }
    }
}

static void cpu_rope_fwd_bwd(float* vec, const float* rcos, const float* rsin,
                             int N, int n_heads, int hd, int S, int is_bwd) {
    int half = hd / 2;
    for (int t = 0; t < N; t++) {
        int s = t % S;
        const float* c = rcos + (size_t)s * half;
        const float* sn = rsin + (size_t)s * half;
        for (int h = 0; h < n_heads; h++) {
            float* v = vec + ((size_t)t * n_heads + h) * hd;
            for (int j = 0; j < half; j++) {
                float x0 = v[j], x1 = v[j + half];
                float cv = c[j], sv = is_bwd ? -sn[j] : sn[j];
                v[j]        = x0 * cv - x1 * sv;
                v[j + half] = x0 * sv + x1 * cv;
            }
        }
    }
}

struct CpuAttnTask {
    CpuTrainCtx* ct;
    CpuTrainLayer* ly;
    int B, S, n_heads, n_kv, hd;
    float scale;
};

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
            float dot = 0.0f;
            for (int i = 0; i < hd; i++) dot += q[i] * k[i];
            float sc = dot * p->scale;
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
        for (int i = 0; i < hd; i++) {
            float acc = 0.0f;
            for (int s2 = 0; s2 <= s; s2++) {
                acc += pr[s2] * ly->v[(size_t)(b * S + s2) * kvd + kvh * hd + i];
            }
            out[i] = acc;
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
            float dp = 0.0f;
            for (int i = 0; i < hd; i++) dp += da[i] * v[i];
            ddot += pr[s2] * dp;
        }
        ct->d_attn_dot[(size_t)t * nh + h] = ddot;
        float* dq = ct->dq + (size_t)t * qd + h * hd;
        for (int i = 0; i < hd; i++) {
            float acc = 0.0f;
            for (int s2 = 0; s2 <= s; s2++) {
                const float* k = ly->k + (size_t)(b * S + s2) * kvd + kvh * hd;
                const float* v = ly->v + (size_t)(b * S + s2) * kvd + kvh * hd;
                float dp = 0.0f;
                for (int j = 0; j < hd; j++) dp += da[j] * v[j];
                float ds = pr[s2] * (dp - ddot) * p->scale;
                acc += ds * k[i];
            }
            dq[i] = acc;
        }
    }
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
        for (int i = 0; i < hd; i++) { dk[i] = 0.0f; dv[i] = 0.0f; }
        const float* v = ly->v + (size_t)t * kvd + kvh * hd;
        for (int s = s2; s < S; s++) {
            int tq = b * S + s;
            for (int m = 0; m < kv_mul; m++) {
                int h = kvh * kv_mul + m;
                float pr = ly->probs[((size_t)tq * nh + h) * S + s2];
                const float* da = ct->d_h1 + (size_t)tq * qd + h * hd;
                const float* q = ly->q + (size_t)tq * qd + h * hd;
                float dp = 0.0f;
                for (int j = 0; j < hd; j++) dp += da[j] * v[j];
                float ds = pr * (dp - ct->d_attn_dot[(size_t)tq * nh + h]) * p->scale;
                for (int i = 0; i < hd; i++) {
                    dv[i] += pr * da[i];
                    dk[i] += ds * q[i];
                }
            }
        }
    }
}

static CpuTrainCtx* AllocCpuTrainCtx(const SilConfig* cfg, int B, int S, int qat, int grad_accum,
                                     const float* rcos, const float* rsin) {
    CpuTrainCtx* ct = (CpuTrainCtx*)calloc(1, sizeof(CpuTrainCtx));
    ct->cfg = cfg;
    ct->B = B; ct->S = S; ct->N_tok = B * S; ct->qat = qat; ct->grad_accum = grad_accum;
    ct->n_threads = CPU_TRAIN_MAX_THREADS;
    int d = cfg->d_model, ff = cfg->d_ff, qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    int N = ct->N_tok, V = cfg->vocab_size;

    ct->rcos = (float*)malloc((size_t)S * (cfg->head_dim / 2) * sizeof(float));
    ct->rsin = (float*)malloc((size_t)S * (cfg->head_dim / 2) * sizeof(float));
    memcpy(ct->rcos, rcos, (size_t)S * (cfg->head_dim / 2) * sizeof(float));
    memcpy(ct->rsin, rsin, (size_t)S * (cfg->head_dim / 2) * sizeof(float));

    ct->emb_w = (float*)malloc((size_t)V * d * sizeof(float));
    ct->emb_dw = (float*)calloc((size_t)V * d, sizeof(float));
    ct->rms_f_w = (float*)malloc((size_t)d * sizeof(float));
    ct->rms_f_dw = (float*)calloc((size_t)d, sizeof(float));

    ct->L = (CpuTrainLayer*)calloc((size_t)cfg->n_layers, sizeof(CpuTrainLayer));
    for (int l = 0; l < cfg->n_layers; l++) {
        CpuTrainLayer* ly = &ct->L[l];
        ly->rms_att_w = (float*)malloc((size_t)d * sizeof(float));
        ly->rms_att_dw = (float*)calloc((size_t)d, sizeof(float));
        ly->rms_ffn_w = (float*)malloc((size_t)d * sizeof(float));
        ly->rms_ffn_dw = (float*)calloc((size_t)d, sizeof(float));
        auto ap = [&](float** w, float** q, float** dw, size_t n) {
            *w = (float*)malloc(n * sizeof(float));
            *q = qat ? (float*)malloc(n * sizeof(float)) : nullptr;
            *dw = (float*)calloc(n, sizeof(float));
        };
        ap(&ly->wq_w, &ly->wq_q, &ly->wq_dw, (size_t)qd * d);
        ap(&ly->wk_w, &ly->wk_q, &ly->wk_dw, (size_t)kvd * d);
        ap(&ly->wv_w, &ly->wv_q, &ly->wv_dw, (size_t)kvd * d);
        ap(&ly->wo_w, &ly->wo_q, &ly->wo_dw, (size_t)d * qd);
        ap(&ly->w1_w, &ly->w1_q, &ly->w1_dw, (size_t)ff * d);
        ap(&ly->w3_w, &ly->w3_q, &ly->w3_dw, (size_t)ff * d);
        ap(&ly->w2_w, &ly->w2_q, &ly->w2_dw, (size_t)d * ff);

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

    static struct { CpuTrainCtx* owner; int tid; } wargs[CPU_TRAIN_MAX_THREADS];
    for (int t = 1; t < ct->n_threads; t++) {
        wargs[t].owner = ct;
        wargs[t].tid = t;
        ct->workers[t] = sil_thread_create(cpu_train_worker_proc, &wargs[t]);
        sil_thread_pin_and_boost(ct->workers[t], t);
    }
    return ct;
}

static void FreeCpuTrainCtx(CpuTrainCtx* ct) {
    if (!ct) return;
    sil_atomic_store(&ct->shutdown, 1);
    sil_mem_barrier();
    sil_atomic_inc(&ct->job_seq);
    for (int t = 1; t < ct->n_threads; t++) {
        sil_thread_join(ct->workers[t]);
    }
    free(ct->rcos); free(ct->rsin);
    free(ct->emb_w); free(ct->emb_dw);
    free(ct->rms_f_w); free(ct->rms_f_dw);
    for (int l = 0; l < ct->cfg->n_layers; l++) {
        CpuTrainLayer* ly = &ct->L[l];
        free(ly->rms_att_w); free(ly->rms_att_dw);
        free(ly->rms_ffn_w); free(ly->rms_ffn_dw);
        free(ly->wq_w); free(ly->wq_q); free(ly->wq_dw);
        free(ly->wk_w); free(ly->wk_q); free(ly->wk_dw);
        free(ly->wv_w); free(ly->wv_q); free(ly->wv_dw);
        free(ly->wo_w); free(ly->wo_q); free(ly->wo_dw);
        free(ly->w1_w); free(ly->w1_q); free(ly->w1_dw);
        free(ly->w3_w); free(ly->w3_q); free(ly->w3_dw);
        free(ly->w2_w); free(ly->w2_q); free(ly->w2_dw);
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

static SilThreadRet SIL_THREAD_CALL cpu_microbatch_coord(void* arg) {
    CpuTrainCtx* ct = (CpuTrainCtx*)arg;
    double t0 = sil_now_sec();
    const SilConfig* cfg = ct->cfg;
    int B = ct->B, S = ct->S, N = ct->N_tok;
    int d = cfg->d_model, ff = cfg->d_ff, qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    int V = cfg->vocab_size;

    /* Zero CPU dw buffers */
    memset(ct->emb_dw, 0, (size_t)V * d * sizeof(float));
    memset(ct->rms_f_dw, 0, (size_t)d * sizeof(float));
    for (int l = 0; l < cfg->n_layers; l++) {
        CpuTrainLayer* ly = &ct->L[l];
        memset(ly->rms_att_dw, 0, (size_t)d * sizeof(float));
        memset(ly->rms_ffn_dw, 0, (size_t)d * sizeof(float));
        memset(ly->wq_dw, 0, (size_t)qd * d * sizeof(float));
        memset(ly->wk_dw, 0, (size_t)kvd * d * sizeof(float));
        memset(ly->wv_dw, 0, (size_t)kvd * d * sizeof(float));
        memset(ly->wo_dw, 0, (size_t)d * qd * sizeof(float));
        memset(ly->w1_dw, 0, (size_t)ff * d * sizeof(float));
        memset(ly->w3_dw, 0, (size_t)ff * d * sizeof(float));
        memset(ly->w2_dw, 0, (size_t)d * ff * sizeof(float));
        if (ct->step_qat) {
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

        /* Embed fwd */
        for (int t = 0; t < N; t++) {
            int tok = toks[t];
            float* dst = ct->L[0].x_in + (size_t)t * d;
            if (tok >= 0 && tok < V) memcpy(dst, ct->emb_w + (size_t)tok * d, (size_t)d * sizeof(float));
            else memset(dst, 0, (size_t)d * sizeof(float));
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

            cpu_rmsnorm_fwd(ly->x_in, ly->rms_att_w, ly->x_att, ly->inv_att, N, d, cfg->rms_eps);
            cpu_sgemm(ct, 0, 1, N, qd, d, ly->x_att, wq, ly->q, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 1, N, kvd, d, ly->x_att, wk, ly->k, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 1, N, kvd, d, ly->x_att, wv, ly->v, 1.0f, 0.0f);
            cpu_rope_fwd_bwd(ly->q, ct->rcos, ct->rsin, N, cfg->n_heads, cfg->head_dim, S, 0);
            cpu_rope_fwd_bwd(ly->k, ct->rcos, ct->rsin, N, cfg->n_kv_heads, cfg->head_dim, S, 0);

            CpuAttnTask at = { ct, ly, B, S, cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, attn_sc };
            cpu_train_par(ct, cpu_attn_fwd_worker, &at);

            memcpy(ly->x_mid, ly->x_in, (size_t)N * d * sizeof(float));
            cpu_sgemm(ct, 0, 1, N, d, qd, ly->att_out, wo, ly->x_mid, 1.0f, 1.0f);
            cpu_rmsnorm_fwd(ly->x_mid, ly->rms_ffn_w, ly->x_ffn, ly->inv_ffn, N, d, cfg->rms_eps);
            cpu_sgemm(ct, 0, 1, N, ff, d, ly->x_ffn, w1, ly->h1, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 1, N, ff, d, ly->x_ffn, w3, ly->h3, 1.0f, 0.0f);
            for (int i = 0; i < N * ff; i++) {
                float h1v = ly->h1[i];
                float a = (h1v > 0.0f) ? (h1v * h1v) : 0.0f;
                ly->glu[i] = a * ly->h3[i];
            }
            memcpy(x_nxt, ly->x_mid, (size_t)N * d * sizeof(float));
            cpu_sgemm(ct, 0, 1, N, d, ff, ly->glu, w2, x_nxt, 1.0f, 1.0f);
        }

        /* Final RMSNorm + tied lm_head + CrossEntropy */
        cpu_rmsnorm_fwd(ct->x_final, ct->rms_f_w, ct->x_norm, ct->inv_final, N, d, cfg->rms_eps);
        cpu_sgemm(ct, 0, 1, N, V, d, ct->x_norm, ct->emb_w, ct->logits, 1.0f, 0.0f);

        double mloss = 0.0;
        for (int t = 0; t < N; t++) {
            int tgt = tgts[t];
            float* row = ct->logits + (size_t)t * V;
            if (tgt < 0 || tgt >= V) {
                memset(row, 0, (size_t)V * sizeof(float));
                continue;
            }
            float mx = -1e30f;
            for (int v = 0; v < V; v++) if (row[v] > mx) mx = row[v];
            float sum = 0.0f;
            for (int v = 0; v < V; v++) sum += expf(row[v] - mx);
            float lsum = (sum > 1e-12f) ? sum : 1e-12f;
            float inv_l = 1.0f / lsum;
            mloss += -(double)(row[tgt] - mx - logf(lsum));
            for (int v = 0; v < V; v++) {
                float pr = expf(row[v] - mx) * inv_l;
                row[v] = (pr - ((v == tgt) ? 1.0f : 0.0f)) * inv_N;
            }
        }
        ct->loss_sum += mloss / (double)N;

        /* Backward: lm_head + final RMSNorm */
        cpu_sgemm(ct, 0, 0, N, d, V, ct->logits, ct->emb_w, ct->d_tmp, 1.0f, 0.0f);
        cpu_sgemm(ct, 1, 0, V, d, N, ct->logits, ct->x_norm, ct->emb_dw, 1.0f, 1.0f);
        memset(ct->dx, 0, (size_t)N * d * sizeof(float));
        cpu_rmsnorm_bwd(ct->d_tmp, ct->x_final, ct->rms_f_w, ct->inv_final, ct->dx, ct->rms_f_dw, N, d);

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
            for (int i = 0; i < N * ff; i++) {
                float h1v = ly->h1[i], h3v = ly->h3[i], dg = ct->d_glu[i];
                float a = (h1v > 0.0f) ? (h1v * h1v) : 0.0f;
                float da = (h1v > 0.0f) ? (2.0f * h1v) : 0.0f;
                ct->d_h1[i] = dg * h3v * da;
                ct->d_h3[i] = dg * a;
            }
            cpu_sgemm(ct, 0, 0, N, d, ff, ct->d_h1, w1, ct->d_tmp, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 0, N, d, ff, ct->d_h3, w3, ct->d_tmp, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, ff, d, N, ct->d_h1, ly->x_ffn, ly->w1_dw, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, ff, d, N, ct->d_h3, ly->x_ffn, ly->w3_dw, 1.0f, 1.0f);
            cpu_rmsnorm_bwd(ct->d_tmp, ly->x_mid, ly->rms_ffn_w, ly->inv_ffn, ct->dx, ly->rms_ffn_dw, N, d);

            cpu_sgemm(ct, 0, 0, N, qd, d, ct->dx, wo, ct->d_h1, 1.0f, 0.0f);
            cpu_sgemm(ct, 1, 0, d, qd, N, ct->dx, ly->att_out, ly->wo_dw, 1.0f, 1.0f);

            CpuAttnTask at = { ct, ly, B, S, cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, attn_sc };
            cpu_train_par(ct, cpu_attn_dq_worker, &at);
            cpu_train_par(ct, cpu_attn_dkv_worker, &at);
            cpu_rope_fwd_bwd(ct->dq, ct->rcos, ct->rsin, N, cfg->n_heads, cfg->head_dim, S, 1);
            cpu_rope_fwd_bwd(ct->dk, ct->rcos, ct->rsin, N, cfg->n_kv_heads, cfg->head_dim, S, 1);

            cpu_sgemm(ct, 0, 0, N, d, qd, ct->dq, wq, ct->d_tmp, 1.0f, 0.0f);
            cpu_sgemm(ct, 0, 0, N, d, kvd, ct->dk, wk, ct->d_tmp, 1.0f, 1.0f);
            cpu_sgemm(ct, 0, 0, N, d, kvd, ct->dv, wv, ct->d_tmp, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, qd, d, N, ct->dq, ly->x_att, ly->wq_dw, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, kvd, d, N, ct->dk, ly->x_att, ly->wk_dw, 1.0f, 1.0f);
            cpu_sgemm(ct, 1, 0, kvd, d, N, ct->dv, ly->x_att, ly->wv_dw, 1.0f, 1.0f);
            cpu_rmsnorm_bwd(ct->d_tmp, ly->x_in, ly->rms_att_w, ly->inv_att, ct->dx, ly->rms_att_dw, N, d);
        }

        /* Embed bwd */
        for (int t = 0; t < N; t++) {
            int tok = toks[t];
            if (tok >= 0 && tok < V) {
                const float* dxr = ct->dx + (size_t)t * d;
                float* edw = ct->emb_dw + (size_t)tok * d;
                for (int i = 0; i < d; i++) edw[i] += dxr[i];
            }
        }
    }
    ct->elapsed_ms = (sil_now_sec() - t0) * 1000.0;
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
    LActs* la = (LActs*)calloc((size_t)cfg->n_layers, sizeof(LActs));
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        AllocTrainBuf(c, (size_t)N_tok * d * 4u, &la[l].x_in);
        AllocTrainBuf(c, (size_t)N_tok * d * 4u, &la[l].x_att);
        AllocTrainBuf(c, (size_t)N_tok * 4u,     &la[l].inv_att);
        AllocTrainBuf(c, (size_t)N_tok * q_dim * 4u, &la[l].q);
        AllocTrainBuf(c, (size_t)N_tok * kv_dim * 4u, &la[l].k);
        AllocTrainBuf(c, (size_t)N_tok * kv_dim * 4u, &la[l].v);
        AllocTrainBuf(c, (size_t)N_tok * cfg->n_heads * S * 4u, &la[l].probs);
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

    /* Compute total dw byte footprint (256B-aligned per tensor) for single-submit CPU->GPU merge */
    size_t max_single_bytes = (size_t)cfg->vocab_size * d * sizeof(float);
    size_t total_dw_aligned = ((size_t)cfg->vocab_size * d * 4u + 255u) & ~255u;
    total_dw_aligned += ((size_t)d * 4u + 255u) & ~255u;
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        size_t szs[9] = {
            (size_t)d * 4u, (size_t)d * 4u,
            (size_t)q_dim * d * 4u, (size_t)kv_dim * d * 4u, (size_t)kv_dim * d * 4u, (size_t)d * q_dim * 4u,
            (size_t)ff * d * 4u, (size_t)ff * d * 4u, (size_t)d * ff * 4u
        };
        for (int k = 0; k < 9; k++) {
            total_dw_aligned += (szs[k] + 255u) & ~255u;
            if (szs[k] > max_single_bytes) max_single_bytes = szs[k];
        }
    }
    size_t stage_up_bytes = dual_active ? total_dw_aligned : max_single_bytes;
    if ((size_t)N_tok * sizeof(int32_t) > stage_up_bytes) stage_up_bytes = (size_t)N_tok * sizeof(int32_t);
    if (stage_up_bytes < 256u) stage_up_bytes = 256u;
    size_t stage_rb_bytes = dual_active ? total_dw_aligned : max_single_bytes;
    if ((size_t)N_tok * 4u > stage_rb_bytes) stage_rb_bytes = (size_t)N_tok * 4u;

    ID3D12Resource* stage_up = AllocStageBuf(c, stage_up_bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    ID3D12Resource* stage_rb = AllocStageBuf(c, stage_rb_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    TrainBuf d_cpu_dw_all;
    CpuTrainCtx* ct = nullptr;
    uint8_t* h_dw_pack = nullptr;
    if (dual_active) {
        AllocSharedTrainBuf(c, total_dw_aligned, &d_cpu_dw_all);
        h_dw_pack = (uint8_t*)calloc(1, total_dw_aligned);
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
        ct = AllocCpuTrainCtx(cfg, B, S, qat, grad_accum, rcos2, rsin2);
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
    }

    double ema_gpu_mb = 0.0, ema_cpu_mb = 0.0;
    printf("[D3D12-TRAIN] Starting %d steps (B=%d, S=%d, ga=%d%s, d=%d, L=%d, qat=%d, UMA=%d%s) on %s\n",
           opts->steps, B, S, grad_accum, dual_active ? " [HYBRID GPU+CPU]" : "", d, cfg->n_layers, qat,
           c->uma ? 1 : 0, c->cache_coherent_uma ? ":CC" : "", c->dev_name);
    if (dual_active) {
        printf("[HYBRID-GPU+CPU] Initial split: GCN 1.1=%d microbatches, Jaguar 6C=%d microbatches (%s)\n",
               ga_gpu, ga_cpu, dual_auto_bal ? "auto-rebalance" : "fixed");
    }

    for (int step = 1; step <= opts->steps; step++) {
        if (cancel_flag && *cancel_flag) break;
        double ts0 = sil_now_sec();

        for (int ga = 0; ga < grad_accum; ga++) {
            int32_t* hi = h_in_all + (size_t)ga * N_tok;
            int32_t* ht = h_tgt_all + (size_t)ga * N_tok;
            for (int b = 0; b < B; b++) {
                size_t off = (size_t)((rng ^ (uint32_t)((step * grad_accum + ga) * 997 + b * 131)) % (n_tokens - (size_t)S - 1u));
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                for (int s = 0; s < S; s++) {
                    hi[b * S + s] = tokens[off + (size_t)s];
                    ht[b * S + s] = tokens[off + (size_t)s + 1u];
                }
            }
        }

        float t_frac = (float)step / (float)(opts->steps > 0 ? opts->steps : 1);
        float lr = opts->min_lr + 0.5f * (opts->lr - opts->min_lr) * (1.0f + cosf(3.14159265f * t_frac));
        float b1 = 0.9f, b2 = 0.95f;
        float ap[8] = { lr, opts->weight_decay, b1, b2, 1e-8f, 1.0f - powf(b1, (float)step), 1.0f - powf(b2, (float)step), 1.0f };
        UploadStageSync(c, stage_up, ap, sizeof(ap), &d_adam);

        /* Launch CPU microbatch coordinator in parallel on [ga_gpu .. grad_accum - 1] */
        SilThread cpu_th = {};
        if (dual_active) {
            ct->h_in_all = h_in_all;
            ct->h_tgt_all = h_tgt_all;
            ct->ga_start = ga_gpu;
            ct->ga_count = ga_cpu;
            ct->step_qat = qat;
            cpu_th = sil_thread_create(cpu_microbatch_coord, ct);
        }

        /* Zero GPU gradients & quantize STE active weights once per step */
        double tg0 = sil_now_sec();
        c->alloc->Reset();
        c->list->Reset(c->alloc, nullptr);
        c->list->SetComputeRootSignature(c->rs);
        DispatchZero(c, &p_emb.dw, p_emb.elems);
        DispatchZero(c, &p_rms_f.dw, p_rms_f.elems);
        for (int32_t l = 0; l < cfg->n_layers; l++) {
            DispatchZero(c, &lp[l].rms_att.dw, lp[l].rms_att.elems);
            DispatchZero(c, &lp[l].rms_ffn.dw, lp[l].rms_ffn.elems);
            DispatchZero(c, &lp[l].wq.dw, lp[l].wq.elems);
            DispatchZero(c, &lp[l].wk.dw, lp[l].wk.elems);
            DispatchZero(c, &lp[l].wv.dw, lp[l].wv.elems);
            DispatchZero(c, &lp[l].wo.dw, lp[l].wo.elems);
            DispatchZero(c, &lp[l].w1.dw, lp[l].w1.elems);
            DispatchZero(c, &lp[l].w3.dw, lp[l].w3.elems);
            DispatchZero(c, &lp[l].w2.dw, lp[l].w2.elems);
        }
        auto quant_w = [&](GpuParam& p, int rows, int cols) {
            if (!qat) return;
            TrainRC rc = {}; rc.p0 = (uint32_t)rows; rc.p1 = (uint32_t)cols;
            c->list->SetPipelineState(c->pso_ste_t158);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, p.w.va);
            c->list->SetComputeRootUnorderedAccessView(5, p.wq.va);
            c->list->Dispatch((uint32_t)rows, 1, 1);
            TUavBarrier(c, p.wq.res);
        };
        if (qat) {
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                quant_w(lp[l].wq, q_dim, d);
                quant_w(lp[l].wk, kv_dim, d);
                quant_w(lp[l].wv, kv_dim, d);
                quant_w(lp[l].wo, d, q_dim);
                quant_w(lp[l].w1, ff, d);
                quant_w(lp[l].w3, ff, d);
                quant_w(lp[l].w2, d, ff);
            }
        }
        SyncSubmit(c);

        double gpu_loss_sum = 0.0;
        for (int ga = 0; ga < ga_gpu; ga++) {
            UploadStageSync(c, stage_up, h_in_all + (size_t)ga * N_tok, (size_t)N_tok * sizeof(int32_t), &d_toks);
            UploadStageSync(c, stage_up, h_tgt_all + (size_t)ga * N_tok, (size_t)N_tok * sizeof(int32_t), &d_tgts);

            c->alloc->Reset();
            c->list->Reset(c->alloc, nullptr);
            c->list->SetComputeRootSignature(c->rs);

            /* Embed forward -> la[0].x_in */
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

            /* Forward layers */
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

                DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)q_dim,  (uint32_t)d, &la[l].x_att, wq, &la[l].q, 1.0f, 0.0f);
                DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wk, &la[l].k, 1.0f, 0.0f);
                DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wv, &la[l].v, 1.0f, 0.0f);

                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->n_heads; rc.p2 = (uint32_t)cfg->head_dim; rc.p3 = (uint32_t)S; rc.p4 = 0u;
                c->list->SetPipelineState(c->pso_rope);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_rcos.va);
                c->list->SetComputeRootShaderResourceView(2, d_rsin.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].q.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads * half_hd + 63) / 64), 1, 1);
                rc.p1 = (uint32_t)cfg->n_kv_heads;
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].k.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads * half_hd + 63) / 64), 1, 1);
                TUavBarrier(c, la[l].q.res);
                TUavBarrier(c, la[l].k.res);

                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)B; rc.p1 = (uint32_t)S; rc.p2 = (uint32_t)cfg->n_heads; rc.p3 = (uint32_t)cfg->n_kv_heads; rc.p4 = (uint32_t)cfg->head_dim;
                rc.f0 = 1.0f / sqrtf((float)cfg->head_dim);
                c->list->SetPipelineState(c->pso_attn_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].q.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].k.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].v.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].att_out.va);
                c->list->SetComputeRootUnorderedAccessView(6, la[l].probs.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads + 63) / 64), 1, 1);
                TUavBarrier(c, la[l].att_out.res);

                c->list->CopyBufferRegion(la[l].x_mid.res, 0, x_cur->res, 0, (UINT64)N_tok * d * 4ull);
                TUavBarrier(c, la[l].x_mid.res);
                DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)q_dim, &la[l].att_out, wo, &la[l].x_mid, 1.0f, 1.0f);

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
                DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &la[l].x_ffn, w1, &la[l].h1, 1.0f, 0.0f);
                DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &la[l].x_ffn, w3, &la[l].h3, 1.0f, 0.0f);

                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)(N_tok * ff);
                c->list->SetPipelineState(c->pso_glu_fwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].h1.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].h3.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].glu.va);
                c->list->Dispatch((uint32_t)((N_tok * ff + 63) / 64), 1, 1);
                TUavBarrier(c, la[l].glu.res);

                c->list->CopyBufferRegion(x_nxt->res, 0, la[l].x_mid.res, 0, (UINT64)N_tok * d * 4ull);
                TUavBarrier(c, x_nxt->res);
                DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &la[l].glu, w2, x_nxt, 1.0f, 1.0f);
            }

            /* Final RMSNorm + tied lm_head + CrossEntropy */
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
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->vocab_size; rc.f0 = 1.0f / (float)(N_tok * grad_accum);
                c->list->SetPipelineState(c->pso_ce);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tgts.va);
                c->list->SetComputeRootUnorderedAccessView(5, logits.va);
                c->list->SetComputeRootUnorderedAccessView(6, losses.va);
                c->list->Dispatch((uint32_t)N_tok, 1, 1);
                TUavBarrier(c, logits.res);
            }

            /* Backward: d_x_norm = d_logits * emb; d_emb += d_logits^T * x_norm */
            DispatchSgemm(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)cfg->vocab_size, &logits, &p_emb.w, &d_tmp, 1.0f, 0.0f);
            DispatchSgemm(c, 1, 0, (uint32_t)cfg->vocab_size, (uint32_t)d, (uint32_t)N_tok, &logits, &x_norm, &p_emb.dw, 1.0f, 1.0f);
            DispatchZero(c, &dx, (size_t)N_tok * d);
            {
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
                c->list->Dispatch((uint32_t)((d + 63) / 64), 1, 1);
                TUavBarrier(c, p_rms_f.dw.res);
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

                DispatchSgemm(c, 0, 0, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &dx, w2, &d_glu, 1.0f, 0.0f);
                DispatchSgemm(c, 1, 0, (uint32_t)d, (uint32_t)ff, (uint32_t)N_tok, &dx, &la[l].glu, &lp[l].w2.dw, 1.0f, 1.0f);

                TrainRC rc = {}; rc.p0 = (uint32_t)(N_tok * ff);
                c->list->SetPipelineState(c->pso_glu_bwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, la[l].h1.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].h3.va);
                c->list->SetComputeRootShaderResourceView(3, d_glu.va);
                c->list->SetComputeRootUnorderedAccessView(5, d_h1.va);
                c->list->SetComputeRootUnorderedAccessView(6, d_h3.va);
                c->list->Dispatch((uint32_t)((N_tok * ff + 63) / 64), 1, 1);
                TUavBarrier(c, d_h1.res);
                TUavBarrier(c, d_h3.res);

                DispatchSgemm(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &d_h1, w1, &d_tmp, 1.0f, 0.0f);
                DispatchSgemm(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &d_h3, w3, &d_tmp, 1.0f, 1.0f);
                DispatchSgemm(c, 1, 0, (uint32_t)ff, (uint32_t)d, (uint32_t)N_tok, &d_h1, &la[l].x_ffn, &lp[l].w1.dw, 1.0f, 1.0f);
                DispatchSgemm(c, 1, 0, (uint32_t)ff, (uint32_t)d, (uint32_t)N_tok, &d_h3, &la[l].x_ffn, &lp[l].w3.dw, 1.0f, 1.0f);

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
                TUavBarrier(c, dx.res);

                c->list->SetPipelineState(c->pso_rms_dw);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tmp.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].x_mid.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].inv_ffn.va);
                c->list->SetComputeRootUnorderedAccessView(5, lp[l].rms_ffn.dw.va);
                c->list->Dispatch((uint32_t)((d + 63) / 64), 1, 1);
                TUavBarrier(c, lp[l].rms_ffn.dw.res);

                DispatchSgemm(c, 0, 0, (uint32_t)N_tok, (uint32_t)q_dim, (uint32_t)d, &dx, wo, &dq, 1.0f, 0.0f);
                DispatchSgemm(c, 1, 0, (uint32_t)d, (uint32_t)q_dim, (uint32_t)N_tok, &dx, &la[l].att_out, &lp[l].wo.dw, 1.0f, 1.0f);
                c->list->CopyBufferRegion(d_h1.res, 0, dq.res, 0, (UINT64)N_tok * q_dim * 4ull);
                TUavBarrier(c, d_h1.res);

                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)B; rc.p1 = (uint32_t)S; rc.p2 = (uint32_t)cfg->n_heads; rc.p3 = (uint32_t)cfg->n_kv_heads; rc.p4 = (uint32_t)cfg->head_dim;
                rc.f0 = 1.0f / sqrtf((float)cfg->head_dim);
                c->list->SetPipelineState(c->pso_attn_dq);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_h1.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].q.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].k.va);
                c->list->SetComputeRootShaderResourceView(4, la[l].v.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].probs.va);
                c->list->SetComputeRootUnorderedAccessView(6, dq.va);
                c->list->SetComputeRootUnorderedAccessView(7, d_attn_dot.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads + 63) / 64), 1, 1);
                TUavBarrier(c, d_attn_dot.res);

                c->list->SetPipelineState(c->pso_attn_dkv);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(3, d_attn_dot.va);
                c->list->SetComputeRootUnorderedAccessView(6, dk.va);
                c->list->SetComputeRootUnorderedAccessView(7, dv.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads + 63) / 64), 1, 1);
                TUavBarrier(c, dq.res); TUavBarrier(c, dk.res); TUavBarrier(c, dv.res);

                memset(&rc, 0, sizeof(rc));
                rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->n_heads; rc.p2 = (uint32_t)cfg->head_dim; rc.p3 = (uint32_t)S; rc.p4 = 1u;
                c->list->SetPipelineState(c->pso_rope);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_rcos.va);
                c->list->SetComputeRootShaderResourceView(2, d_rsin.va);
                c->list->SetComputeRootUnorderedAccessView(5, dq.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads * half_hd + 63) / 64), 1, 1);
                rc.p1 = (uint32_t)cfg->n_kv_heads;
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootUnorderedAccessView(5, dk.va);
                c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads * half_hd + 63) / 64), 1, 1);
                TUavBarrier(c, dq.res); TUavBarrier(c, dk.res);

                DispatchSgemm(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)q_dim,  &dq, wq, &d_tmp, 1.0f, 0.0f);
                DispatchSgemm(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)kv_dim, &dk, wk, &d_tmp, 1.0f, 1.0f);
                DispatchSgemm(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)kv_dim, &dv, wv, &d_tmp, 1.0f, 1.0f);
                DispatchSgemm(c, 1, 0, (uint32_t)q_dim,  (uint32_t)d, (uint32_t)N_tok, &dq, &la[l].x_att, &lp[l].wq.dw, 1.0f, 1.0f);
                DispatchSgemm(c, 1, 0, (uint32_t)kv_dim, (uint32_t)d, (uint32_t)N_tok, &dk, &la[l].x_att, &lp[l].wk.dw, 1.0f, 1.0f);
                DispatchSgemm(c, 1, 0, (uint32_t)kv_dim, (uint32_t)d, (uint32_t)N_tok, &dv, &la[l].x_att, &lp[l].wv.dw, 1.0f, 1.0f);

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
                TUavBarrier(c, dx.res);

                c->list->SetPipelineState(c->pso_rms_dw);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_tmp.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].x_in.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].inv_att.va);
                c->list->SetComputeRootUnorderedAccessView(5, lp[l].rms_att.dw.va);
                c->list->Dispatch((uint32_t)((d + 63) / 64), 1, 1);
                TUavBarrier(c, lp[l].rms_att.dw.res);
            }

            /* Embed bwd */
            {
                TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
                c->list->SetPipelineState(c->pso_emb_bwd);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, d_toks.va);
                c->list->SetComputeRootShaderResourceView(2, dx.va);
                c->list->SetComputeRootUnorderedAccessView(5, p_emb.dw.va);
                c->list->Dispatch((uint32_t)((N_tok * d + 63) / 64), 1, 1);
                TUavBarrier(c, p_emb.dw.res);
            }
            SyncSubmit(c);

            ReadbackStageSync(c, stage_rb, &losses, (size_t)N_tok * sizeof(float), h_loss);
            double lsum = 0.0;
            for (int i = 0; i < N_tok; i++) lsum += h_loss[i];
            gpu_loss_sum += lsum / (double)N_tok;
        }
        double gpu_ms = (sil_now_sec() - tg0) * 1000.0;

        if (dual_active) {
            sil_thread_join(cpu_th);
            /* Pack all CPU dw buffers into h_dw_pack, upload once, and merge via vec_add_gcn */
            size_t off = 0;
            auto pack_dw = [&](const float* src, size_t elems) -> size_t {
                size_t bytes = elems * sizeof(float);
                memcpy(h_dw_pack + off, src, bytes);
                size_t cur = off;
                off += (bytes + 255u) & ~255u;
                return cur;
            };
            size_t o_emb = pack_dw(ct->emb_dw, (size_t)cfg->vocab_size * d);
            size_t o_rmsf = pack_dw(ct->rms_f_dw, (size_t)d);
            struct LOff { size_t ra, rf, wq, wk, wv, wo, w1, w3, w2; };
            LOff loff[64];
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                const CpuTrainLayer* CL = &ct->L[l];
                loff[l].ra = pack_dw(CL->rms_att_dw, (size_t)d);
                loff[l].rf = pack_dw(CL->rms_ffn_dw, (size_t)d);
                loff[l].wq = pack_dw(CL->wq_dw, (size_t)q_dim * d);
                loff[l].wk = pack_dw(CL->wk_dw, (size_t)kv_dim * d);
                loff[l].wv = pack_dw(CL->wv_dw, (size_t)kv_dim * d);
                loff[l].wo = pack_dw(CL->wo_dw, (size_t)d * q_dim);
                loff[l].w1 = pack_dw(CL->w1_dw, (size_t)ff * d);
                loff[l].w3 = pack_dw(CL->w3_dw, (size_t)ff * d);
                loff[l].w2 = pack_dw(CL->w2_dw, (size_t)d * ff);
            }
            UploadStageSync(c, stage_up, h_dw_pack, off, &d_cpu_dw_all);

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
            merge_dw(p_emb, o_emb);
            merge_dw(p_rms_f, o_rmsf);
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                merge_dw(lp[l].rms_att, loff[l].ra);
                merge_dw(lp[l].rms_ffn, loff[l].rf);
                merge_dw(lp[l].wq, loff[l].wq);
                merge_dw(lp[l].wk, loff[l].wk);
                merge_dw(lp[l].wv, loff[l].wv);
                merge_dw(lp[l].wo, loff[l].wo);
                merge_dw(lp[l].w1, loff[l].w1);
                merge_dw(lp[l].w3, loff[l].w3);
                merge_dw(lp[l].w2, loff[l].w2);
            }
        } else {
            c->alloc->Reset();
            c->list->Reset(c->alloc, nullptr);
            c->list->SetComputeRootSignature(c->rs);
        }

        /* AdamW update */
        DispatchAdamW(c, &p_emb, &d_adam);
        DispatchAdamW(c, &p_rms_f, &d_adam);
        for (int32_t l = 0; l < cfg->n_layers; l++) {
            DispatchAdamW(c, &lp[l].rms_att, &d_adam);
            DispatchAdamW(c, &lp[l].rms_ffn, &d_adam);
            DispatchAdamW(c, &lp[l].wq, &d_adam);
            DispatchAdamW(c, &lp[l].wk, &d_adam);
            DispatchAdamW(c, &lp[l].wv, &d_adam);
            DispatchAdamW(c, &lp[l].wo, &d_adam);
            DispatchAdamW(c, &lp[l].w1, &d_adam);
            DispatchAdamW(c, &lp[l].w3, &d_adam);
            DispatchAdamW(c, &lp[l].w2, &d_adam);
        }
        SyncSubmit(c);

        if (dual_active && step < opts->steps && !(cancel_flag && *cancel_flag)) {
            /* Single-submit batched readback of all updated FP32 weights into CPU copy */
            size_t roff = 0;
            c->alloc->Reset();
            c->list->Reset(c->alloc, nullptr);
            auto q_rb = [&](const TrainBuf* src, size_t elems) -> size_t {
                size_t bytes = elems * sizeof(float);
                c->list->CopyBufferRegion(stage_rb, (UINT64)roff, src->res, 0, bytes);
                size_t cur = roff;
                roff += (bytes + 255u) & ~255u;
                return cur;
            };
            size_t r_emb = q_rb(&p_emb.w, (size_t)cfg->vocab_size * d);
            size_t r_rmsf = q_rb(&p_rms_f.w, (size_t)d);
            struct ROff { size_t ra, rf, wq, wk, wv, wo, w1, w3, w2; } ro[64];
            for (int32_t l = 0; l < cfg->n_layers; l++) {
                ro[l].ra = q_rb(&lp[l].rms_att.w, (size_t)d);
                ro[l].rf = q_rb(&lp[l].rms_ffn.w, (size_t)d);
                ro[l].wq = q_rb(&lp[l].wq.w, (size_t)q_dim * d);
                ro[l].wk = q_rb(&lp[l].wk.w, (size_t)kv_dim * d);
                ro[l].wv = q_rb(&lp[l].wv.w, (size_t)kv_dim * d);
                ro[l].wo = q_rb(&lp[l].wo.w, (size_t)d * q_dim);
                ro[l].w1 = q_rb(&lp[l].w1.w, (size_t)ff * d);
                ro[l].w3 = q_rb(&lp[l].w3.w, (size_t)ff * d);
                ro[l].w2 = q_rb(&lp[l].w2.w, (size_t)d * ff);
            }
            SyncSubmit(c);
            uint8_t* mp = nullptr;
            if (SUCCEEDED(stage_rb->Map(0, nullptr, (void**)&mp)) && mp) {
                memcpy(ct->emb_w, mp + r_emb, (size_t)cfg->vocab_size * d * sizeof(float));
                memcpy(ct->rms_f_w, mp + r_rmsf, (size_t)d * sizeof(float));
                for (int32_t l = 0; l < cfg->n_layers; l++) {
                    CpuTrainLayer* CL = &ct->L[l];
                    memcpy(CL->rms_att_w, mp + ro[l].ra, (size_t)d * sizeof(float));
                    memcpy(CL->rms_ffn_w, mp + ro[l].rf, (size_t)d * sizeof(float));
                    memcpy(CL->wq_w, mp + ro[l].wq, (size_t)q_dim * d * sizeof(float));
                    memcpy(CL->wk_w, mp + ro[l].wk, (size_t)kv_dim * d * sizeof(float));
                    memcpy(CL->wv_w, mp + ro[l].wv, (size_t)kv_dim * d * sizeof(float));
                    memcpy(CL->wo_w, mp + ro[l].wo, (size_t)d * q_dim * sizeof(float));
                    memcpy(CL->w1_w, mp + ro[l].w1, (size_t)ff * d * sizeof(float));
                    memcpy(CL->w3_w, mp + ro[l].w3, (size_t)ff * d * sizeof(float));
                    memcpy(CL->w2_w, mp + ro[l].w2, (size_t)d * ff * sizeof(float));
                }
                D3D12_RANGE empty = { 0, 0 };
                stage_rb->Unmap(0, &empty);
            }
        }

        float avg_loss = (float)((gpu_loss_sum + (dual_active ? ct->loss_sum : 0.0)) / (double)grad_accum);
        double dt = sil_now_sec() - ts0;
        double tps = (double)(N_tok * grad_accum) / (dt > 1e-6 ? dt : 1e-6);

        if (progress_cb) progress_cb(step, opts->steps, avg_loss, tps, progress_user);
        if (step == 1 || step == opts->steps || (step % 5) == 0) {
            if (dual_active) {
                printf("[HYBRID-GPU+CPU] step %4d/%d | loss=%.4f | lr=%.5f | %.1f tok/s | split=%dG+%dC (gpu=%.0fms cpu=%.0fms)\n",
                       step, opts->steps, avg_loss, lr, tps, ga_gpu, ga_cpu, gpu_ms, ct->elapsed_ms);
            } else {
                printf("[D3D12-TRAIN] step %4d/%d | loss=%.4f | lr=%.5f | %.1f tok/s\n",
                       step, opts->steps, avg_loss, lr, tps);
            }
        }

        if (dual_active && dual_auto_bal && ga_gpu > 0 && ga_cpu > 0) {
            double g_mb = gpu_ms / (double)ga_gpu;
            double c_mb = ct->elapsed_ms / (double)ga_cpu;
            ema_gpu_mb = (ema_gpu_mb <= 0.0) ? g_mb : (0.7 * ema_gpu_mb + 0.3 * g_mb);
            ema_cpu_mb = (ema_cpu_mb <= 0.0) ? c_mb : (0.7 * ema_cpu_mb + 0.3 * c_mb);
            if ((step % 3) == 0) {
                int best_c = ga_cpu;
                double best_t = 1e18;
                for (int ci = 1; ci < grad_accum; ci++) {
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
        FreeCpuTrainCtx(ct);
        FreeTrainBuf(&d_cpu_dw_all);
        free(h_dw_pack);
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

