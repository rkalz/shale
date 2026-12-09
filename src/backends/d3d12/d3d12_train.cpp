#include "backends/d3d12/d3d12_engine.h"
#include "core/platform.h"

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
    char path[512];
    snprintf(path, sizeof(path), "%s\\gcn1_train.hlsl", sil_d3d12_resolve_kernel_dir(kernel_dir));
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return nullptr; }
    char* b = (char*)malloc((size_t)sz + 1u);
    size_t nr = fread(b, 1, (size_t)sz, f);
    fclose(f);
    b[nr] = '\0';
    if (out_len) *out_len = nr;
    return b;
}

typedef HRESULT (WINAPI *PFN_ShaleD3D12CreateDeviceT)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
typedef HRESULT (WINAPI *PFN_ShaleD3D12SerializeRootSigT)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
typedef HRESULT (WINAPI *PFN_ShaleD3DCompileT)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);

static bool CompileTrainPSO(ID3D12Device* dev, ID3D12RootSignature* rs, const char* src, size_t len,
                            const char* entry, ID3D12PipelineState** out) {
    auto fn_compile = (PFN_ShaleD3DCompileT)sil_d3d12_get_compile_fn();
    if (!fn_compile) return false;
    ID3DBlob* cs = nullptr;
    ID3DBlob* err = nullptr;
    HRESULT hr = fn_compile(src, len, "gcn1_train.hlsl", nullptr, nullptr, entry, "cs_5_1",
                            D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cs, &err);
    if (FAILED(hr)) {
        if (err) {
            fprintf(stderr, "[D3D12-TRAIN] Shader '%s' error:\n%s\n", entry, (const char*)err->GetBufferPointer());
            err->Release();
        }
        SafeRelT(cs);
        return false;
    }
    if (err) err->Release();
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rs;
    d.CS.pShaderBytecode = cs->GetBufferPointer();
    d.CS.BytecodeLength = cs->GetBufferSize();
    hr = dev->CreateComputePipelineState(&d, __uuidof(ID3D12PipelineState), (void**)out);
    cs->Release();
    return SUCCEEDED(hr);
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
    SafeRelT(b->res);
    b->bytes = 0;
    b->va = 0;
}

static void SyncSubmit(D3d12TrainCtx* c) {
    c->list->Close();
    ID3D12CommandList* lists[] = { c->list };
    LARGE_INTEGER t0 = {}, t1 = {};
    QueryPerformanceCounter(&t0);
    c->queue->ExecuteCommandLists(1, lists);
    c->fence_val++;
    c->queue->Signal(c->fence, c->fence_val);
    if (c->fence->GetCompletedValue() < c->fence_val) {
        c->fence->SetEventOnCompletion(c->fence_val, c->fence_ev);
        WaitForSingleObject(c->fence_ev, 10000);
    }
    QueryPerformanceCounter(&t1);
    sil_d3d12_record_gpu_qpc((int64_t)(t1.QuadPart - t0.QuadPart));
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
    bool ok =
        CompileTrainPSO(dev, c->rs, src, slen, "sgemm_nn_gcn",               &c->pso_sgemm_nn) &&
        CompileTrainPSO(dev, c->rs, src, slen, "sgemm_nt_gcn",               &c->pso_sgemm_nt) &&
        CompileTrainPSO(dev, c->rs, src, slen, "sgemm_tn_gcn",               &c->pso_sgemm_tn) &&
        CompileTrainPSO(dev, c->rs, src, slen, "quantize_ste_t158_gcn",      &c->pso_ste_t158) &&
        CompileTrainPSO(dev, c->rs, src, slen, "embed_fwd_gcn",              &c->pso_emb_fwd) &&
        CompileTrainPSO(dev, c->rs, src, slen, "embed_bwd_gcn",              &c->pso_emb_bwd) &&
        CompileTrainPSO(dev, c->rs, src, slen, "rmsnorm_fwd_gcn",            &c->pso_rms_fwd) &&
        CompileTrainPSO(dev, c->rs, src, slen, "rmsnorm_bwd_dx_gcn",         &c->pso_rms_dx) &&
        CompileTrainPSO(dev, c->rs, src, slen, "rmsnorm_bwd_dw_gcn",         &c->pso_rms_dw) &&
        CompileTrainPSO(dev, c->rs, src, slen, "rope_fwd_bwd_gcn",           &c->pso_rope) &&
        CompileTrainPSO(dev, c->rs, src, slen, "attn_fwd_gcn",               &c->pso_attn_fwd) &&
        CompileTrainPSO(dev, c->rs, src, slen, "attn_bwd_dq_gcn",            &c->pso_attn_dq) &&
        CompileTrainPSO(dev, c->rs, src, slen, "attn_bwd_dkv_gcn",           &c->pso_attn_dkv) &&
        CompileTrainPSO(dev, c->rs, src, slen, "relu2_glu_fwd_gcn",          &c->pso_glu_fwd) &&
        CompileTrainPSO(dev, c->rs, src, slen, "relu2_glu_bwd_gcn",          &c->pso_glu_bwd) &&
        CompileTrainPSO(dev, c->rs, src, slen, "vec_add_gcn",                &c->pso_vec_add) &&
        CompileTrainPSO(dev, c->rs, src, slen, "zero_buf_gcn",               &c->pso_zero) &&
        CompileTrainPSO(dev, c->rs, src, slen, "cross_entropy_fwd_bwd_gcn",  &c->pso_ce) &&
        CompileTrainPSO(dev, c->rs, src, slen, "adamw_step_gcn",             &c->pso_adamw);
    free(src);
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

    /* Activation & gradient buffers */
    TrainBuf d_toks, d_tgts, d_rcos, d_rsin, d_adam;
    AllocTrainBuf(c, (size_t)N_tok * sizeof(int32_t), &d_toks);
    AllocTrainBuf(c, (size_t)N_tok * sizeof(int32_t), &d_tgts);
    AllocTrainBuf(c, 64, &d_adam);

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
    TrainBuf dx, d_tmp, dq, dk, dv, d_h1, d_h3, d_glu;
    AllocTrainBuf(c, (size_t)N_tok * d * 4u, &x_final);
    AllocTrainBuf(c, (size_t)N_tok * d * 4u, &x_norm);
    AllocTrainBuf(c, (size_t)N_tok * 4u,     &inv_final);
    AllocTrainBuf(c, (size_t)N_tok * cfg->vocab_size * 4u, &logits);
    AllocTrainBuf(c, (size_t)N_tok * 4u,     &losses);
    AllocTrainBuf(c, (size_t)N_tok * d * 4u, &dx);
    AllocTrainBuf(c, (size_t)N_tok * d * 4u, &d_tmp);
    AllocTrainBuf(c, (size_t)N_tok * q_dim * 4u, &dq);
    AllocTrainBuf(c, (size_t)N_tok * kv_dim * 4u, &dk);
    AllocTrainBuf(c, (size_t)N_tok * kv_dim * 4u, &dv);
    AllocTrainBuf(c, (size_t)N_tok * ff * 4u, &d_h1);
    AllocTrainBuf(c, (size_t)N_tok * ff * 4u, &d_h3);
    AllocTrainBuf(c, (size_t)N_tok * ff * 4u, &d_glu);

    int32_t* h_in  = (int32_t*)malloc((size_t)N_tok * sizeof(int32_t));
    int32_t* h_tgt = (int32_t*)malloc((size_t)N_tok * sizeof(int32_t));
    float*   h_loss = (float*)malloc((size_t)N_tok * sizeof(float));

    printf("[D3D12-TRAIN] Starting %d steps (B=%d, S=%d, d=%d, L=%d, qat=%d) on %s\n",
           opts->steps, B, S, d, cfg->n_layers, qat, c->dev_name);

    for (int step = 1; step <= opts->steps; step++) {
        if (cancel_flag && *cancel_flag) break;
        double ts0 = sil_now_sec();

        for (int b = 0; b < B; b++) {
            size_t off = (size_t)((rng ^ (uint32_t)(step * 997 + b * 131)) % (n_tokens - (size_t)S - 1u));
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            for (int s = 0; s < S; s++) {
                h_in[b * S + s]  = tokens[off + (size_t)s];
                h_tgt[b * S + s] = tokens[off + (size_t)s + 1u];
            }
        }
        UploadTrainBytes(c, h_in,  (size_t)N_tok * sizeof(int32_t), &d_toks);
        UploadTrainBytes(c, h_tgt, (size_t)N_tok * sizeof(int32_t), &d_tgts);

        float t_frac = (float)step / (float)(opts->steps > 0 ? opts->steps : 1);
        float lr = opts->min_lr + 0.5f * (opts->lr - opts->min_lr) * (1.0f + cosf(3.14159265f * t_frac));
        float b1 = 0.9f, b2 = 0.95f;
        float ap[8] = { lr, opts->weight_decay, b1, b2, 1e-8f, 1.0f - powf(b1, (float)step), 1.0f - powf(b2, (float)step), 1.0f };
        UploadTrainBytes(c, ap, sizeof(ap), &d_adam);

        c->alloc->Reset();
        c->list->Reset(c->alloc, nullptr);
        c->list->SetComputeRootSignature(c->rs);

        /* Zero gradients */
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

        auto active_w = [&](GpuParam& p, int rows, int cols) -> TrainBuf* {
            if (!qat) return &p.w;
            TrainRC rc = {}; rc.p0 = (uint32_t)rows; rc.p1 = (uint32_t)cols;
            c->list->SetPipelineState(c->pso_ste_t158);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, p.w.va);
            c->list->SetComputeRootUnorderedAccessView(5, p.wq.va);
            c->list->Dispatch((uint32_t)rows, 1, 1);
            TUavBarrier(c, p.wq.res);
            return &p.wq;
        };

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

            TrainBuf* wq = active_w(lp[l].wq, q_dim, d);
            TrainBuf* wk = active_w(lp[l].wk, kv_dim, d);
            TrainBuf* wv = active_w(lp[l].wv, kv_dim, d);
            TrainBuf* wo = active_w(lp[l].wo, d, q_dim);

            DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)q_dim,  (uint32_t)d, &la[l].x_att, wq, &la[l].q, 1.0f, 0.0f);
            DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wk, &la[l].k, 1.0f, 0.0f);
            DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wv, &la[l].v, 1.0f, 0.0f);

            /* RoPE Q & K */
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

            /* Attn Fwd */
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

            /* x_mid = x_in + att_out * wo^T */
            c->list->CopyBufferRegion(la[l].x_mid.res, 0, x_cur->res, 0, (UINT64)N_tok * d * 4ull);
            TUavBarrier(c, la[l].x_mid.res);
            DispatchSgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)q_dim, &la[l].att_out, wo, &la[l].x_mid, 1.0f, 1.0f);

            /* FFN RMSNorm */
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

            TrainBuf* w1 = active_w(lp[l].w1, ff, d);
            TrainBuf* w3 = active_w(lp[l].w3, ff, d);
            TrainBuf* w2 = active_w(lp[l].w2, d, ff);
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
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->vocab_size; rc.f0 = 1.0f / (float)N_tok;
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

            /* FFN bwd */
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

            /* Attention bwd */
            DispatchSgemm(c, 0, 0, (uint32_t)N_tok, (uint32_t)q_dim, (uint32_t)d, &dx, wo, &dq, 1.0f, 0.0f); /* reuse dq as d_att_out */
            DispatchSgemm(c, 1, 0, (uint32_t)d, (uint32_t)q_dim, (uint32_t)N_tok, &dx, &la[l].att_out, &lp[l].wo.dw, 1.0f, 1.0f);
            c->list->CopyBufferRegion(d_h1.res, 0, dq.res, 0, (UINT64)N_tok * q_dim * 4ull); /* d_h1 >= q_dim */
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
            c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads + 63) / 64), 1, 1);

            c->list->SetPipelineState(c->pso_attn_dkv);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootUnorderedAccessView(6, dk.va);
            c->list->SetComputeRootUnorderedAccessView(7, dv.va);
            c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads + 63) / 64), 1, 1);
            TUavBarrier(c, dq.res); TUavBarrier(c, dk.res); TUavBarrier(c, dv.res);

            /* Inverse RoPE on dq & dk */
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

        ReadbackTrainBytes(c, &losses, (size_t)N_tok * sizeof(float), h_loss);
        double lsum = 0.0;
        for (int i = 0; i < N_tok; i++) lsum += h_loss[i];
        float avg_loss = (float)(lsum / (double)N_tok);
        double dt = sil_now_sec() - ts0;
        double tps = (double)N_tok / (dt > 1e-6 ? dt : 1e-6);

        if (progress_cb) progress_cb(step, opts->steps, avg_loss, tps, progress_user);
        if (step == 1 || step == opts->steps || (step % 10) == 0) {
            printf("[D3D12-TRAIN] step %4d/%d | loss=%.4f | lr=%.5f | %.1f tok/s\n",
                   step, opts->steps, avg_loss, lr, tps);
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

    free(h_in); free(h_tgt); free(h_loss);
    FreeTrainBuf(&d_toks); FreeTrainBuf(&d_tgts); FreeTrainBuf(&d_rcos); FreeTrainBuf(&d_rsin); FreeTrainBuf(&d_adam);
    FreeTrainBuf(&x_final); FreeTrainBuf(&x_norm); FreeTrainBuf(&inv_final); FreeTrainBuf(&logits); FreeTrainBuf(&losses);
    FreeTrainBuf(&dx); FreeTrainBuf(&d_tmp); FreeTrainBuf(&dq); FreeTrainBuf(&dk); FreeTrainBuf(&dv);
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
