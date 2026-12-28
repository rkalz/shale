#include "backends/d3d12/d3d12_train_internal.hpp"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char* ReadTrainHlsl(const char* kernel_dir, size_t* out_len) {
    return sil_d3d12_read_hlsl(kernel_dir, "gcn1_train.hlsl", out_len);
}

static bool CreateTrainPSOFromBC(ID3D12Device* dev, ID3D12RootSignature* rs,
                                 const uint8_t* bc, size_t sz, ID3D12PipelineState** out) {
    if (!bc || sz == 0) return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rs;
    d.CS.pShaderBytecode = bc;
    d.CS.BytecodeLength = sz;
    return SUCCEEDED(dev->CreateComputePipelineState(&d, __uuidof(ID3D12PipelineState), (void**)out));
}

bool d3d12_train_alloc_buf(D3d12TrainCtx* c, uint64_t bytes, TrainBuf* out) {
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

void d3d12_train_free_buf(TrainBuf* b) {
    if (b->res && b->cpu_ptr) {
        b->res->Unmap(0, nullptr);
        b->cpu_ptr = nullptr;
    }
    SafeRelT(b->res);
    b->bytes = 0;
    b->va = 0;
}

bool d3d12_train_alloc_shared_buf(D3d12TrainCtx* c, uint64_t bytes, TrainBuf* out) {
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
    return d3d12_train_alloc_buf(c, bytes, out);
}

void d3d12_train_sync_submit(D3d12TrainCtx* c) {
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

bool d3d12_train_upload_bytes(D3d12TrainCtx* c, const void* src, uint64_t bytes, TrainBuf* dst) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1;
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
    d3d12_train_sync_submit(c);
    up->Release();
    return true;
}

bool d3d12_train_readback_bytes(D3d12TrainCtx* c, const TrainBuf* src, uint64_t bytes, void* dst) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255ull) & ~255ull;
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* rb = nullptr;
    if (FAILED(c->dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST,
                                               nullptr, __uuidof(ID3D12Resource), (void**)&rb))) return false;

    c->alloc->Reset();
    c->list->Reset(c->alloc, nullptr);
    c->list->CopyBufferRegion(rb, 0, src->res, 0, bytes);
    d3d12_train_sync_submit(c);

    void* p = nullptr;
    rb->Map(0, nullptr, &p);
    memcpy(dst, p, (size_t)bytes);
    D3D12_RANGE empty = { 0, 0 };
    rb->Unmap(0, &empty);
    rb->Release();
    return true;
}

ID3D12Resource* d3d12_train_alloc_stage_buf(D3d12TrainCtx* c, uint64_t bytes, D3D12_HEAP_TYPE htype, D3D12_RESOURCE_STATES st) {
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

void d3d12_train_upload_stage_sync(D3d12TrainCtx* c, ID3D12Resource* stage, const void* src, uint64_t bytes, const TrainBuf* dst) {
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
    d3d12_train_sync_submit(c);
}

void d3d12_train_readback_stage_sync(D3d12TrainCtx* c, ID3D12Resource* stage, const TrainBuf* src, uint64_t bytes, void* dst) {
    if (src->cpu_ptr) {
        memcpy(dst, src->cpu_ptr, (size_t)bytes);
        return;
    }
    c->alloc->Reset();
    c->list->Reset(c->alloc, nullptr);
    c->list->CopyBufferRegion(stage, 0, src->res, 0, bytes);
    d3d12_train_sync_submit(c);
    void* p = nullptr;
    if (SUCCEEDED(stage->Map(0, nullptr, &p)) && p) {
        memcpy(dst, p, (size_t)bytes);
        D3D12_RANGE empty = { 0, 0 };
        stage->Unmap(0, &empty);
    }
}

void d3d12_train_uav_barrier(D3d12TrainCtx* c, ID3D12Resource* r) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = r;
    c->list->ResourceBarrier(1, &b);
}

void d3d12_train_uav_barrier_batch(D3d12TrainCtx* c, ID3D12Resource* const* res, UINT count) {
    D3D12_RESOURCE_BARRIER b[8] = {};
    UINT n = (count > 8u) ? 8u : count;
    for (UINT i = 0; i < n; i++) {
        b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b[i].UAV.pResource = res[i];
    }
    if (n > 0) c->list->ResourceBarrier(n, b);
}

static volatile LONG g_hyb_ga_gpu = 0;
static volatile LONG g_hyb_ga_cpu = 0;
static volatile LONG g_hyb_gpu_ms_x10 = 0;
static volatile LONG g_hyb_cpu_ms_x10 = 0;
static volatile LONG g_val_loss_bits = 0;
static volatile LONG g_val_ppl_bits = 0;
static volatile LONG g_val_best_bits = 0;

void d3d12_train_set_val_stats(float vloss, float vppl, float vbest) {
    LONG b0 = 0, b1 = 0, b2 = 0;
    memcpy(&b0, &vloss, 4); memcpy(&b1, &vppl, 4); memcpy(&b2, &vbest, 4);
    InterlockedExchange(&g_val_loss_bits, b0);
    InterlockedExchange(&g_val_ppl_bits, b1);
    InterlockedExchange(&g_val_best_bits, b2);
}

void d3d12_train_set_hybrid_stats(int ga_gpu, int ga_cpu, double gpu_ms, double cpu_ms) {
    InterlockedExchange(&g_hyb_ga_gpu, ga_gpu);
    InterlockedExchange(&g_hyb_ga_cpu, ga_cpu);
    InterlockedExchange(&g_hyb_gpu_ms_x10, (LONG)(gpu_ms * 10.0));
    InterlockedExchange(&g_hyb_cpu_ms_x10, (LONG)(cpu_ms * 10.0));
}

extern "C" void sil_d3d12_read_val_stats(float* out_val_loss, float* out_val_ppl, float* out_best_val) {
    LONG b0 = InterlockedCompareExchange(&g_val_loss_bits, 0, 0);
    LONG b1 = InterlockedCompareExchange(&g_val_ppl_bits, 0, 0);
    LONG b2 = InterlockedCompareExchange(&g_val_best_bits, 0, 0);
    if (out_val_loss) memcpy(out_val_loss, &b0, 4);
    if (out_val_ppl)  memcpy(out_val_ppl, &b1, 4);
    if (out_best_val) memcpy(out_best_val, &b2, 4);
}

extern "C" void sil_d3d12_read_hybrid_stats(int* out_ga_gpu, int* out_ga_cpu, double* out_gpu_ms, double* out_cpu_ms) {
    if (out_ga_gpu) *out_ga_gpu = (int)InterlockedCompareExchange(&g_hyb_ga_gpu, 0, 0);
    if (out_ga_cpu) *out_ga_cpu = (int)InterlockedCompareExchange(&g_hyb_ga_cpu, 0, 0);
    if (out_gpu_ms) *out_gpu_ms = (double)InterlockedCompareExchange(&g_hyb_gpu_ms_x10, 0, 0) * 0.1;
    if (out_cpu_ms) *out_cpu_ms = (double)InterlockedCompareExchange(&g_hyb_cpu_ms_x10, 0, 0) * 0.1;
}

int d3d12_train_prof_begin(D3d12TrainCtx* c, int cat) {
    if (!c->prof_active || !c->ts_heap || c->prof_n_spans >= 512 || c->prof_slot + 2u > 2048u) return -1;
    int idx = c->prof_n_spans++;
    uint16_t s = (uint16_t)c->prof_slot++;
    c->prof_spans[idx].s = s;
    c->prof_spans[idx].e = s;
    c->prof_spans[idx].cat = (uint16_t)cat;
    c->list->EndQuery(c->ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, s);
    return idx;
}

void d3d12_train_prof_end(D3d12TrainCtx* c, int idx) {
    if (idx < 0 || !c->prof_active || !c->ts_heap || c->prof_slot >= 2048u) return;
    uint16_t e = (uint16_t)c->prof_slot++;
    c->prof_spans[idx].e = e;
    c->list->EndQuery(c->ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, e);
}

D3d12TrainCtx* d3d12_train_create_ctx(const char* kernel_dir) {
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
            d3d12_train_free_ctx(c);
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
        d3d12_train_free_ctx(c);
        return nullptr;
    }
    HRESULT rem_init = dev->GetDeviceRemovedReason();
    if (FAILED(rem_init)) {
        printf("[D3D12-TRAIN] Device removed during init (reason=0x%08X, create=%.0fms, queue=%.0fms)\n",
               (unsigned)rem_init, create_ms, queue_ms);
        fflush(stdout);
        d3d12_train_free_ctx(c);
        return nullptr;
    }
    printf("[D3D12-TRAIN] D3D12 %s queue ready (create=%.0fms, queue=%.0fms)\n",
           (qtype == D3D12_COMMAND_LIST_TYPE_DIRECT) ? "DIRECT" : "COMPUTE", create_ms, queue_ms);
    fflush(stdout);
    c->list->Close();
    c->fence_ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);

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
        d3d12_train_free_ctx(c);
        return nullptr;
    }
    SafeRelT(rse);
    SafeRelT(rsb);

    size_t slen = 0;
    char* src = ReadTrainHlsl(kernel_dir, &slen);
    if (!src) {
        printf("[D3D12-TRAIN] Cannot read gcn1_train.hlsl (kernel_dir=%s)\n", kernel_dir ? kernel_dir : "(null)");
        fflush(stdout);
        d3d12_train_free_ctx(c);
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
        d3d12_train_free_ctx(c);
        return nullptr;
    }
    {
        D3D12_QUERY_HEAP_DESC qhd = {};
        qhd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qhd.Count = 2048;
        if (SUCCEEDED(dev->CreateQueryHeap(&qhd, __uuidof(ID3D12QueryHeap), (void**)&c->ts_heap)) &&
            SUCCEEDED(c->queue->GetTimestampFrequency(&c->ts_freq)) && c->ts_freq > 0) {
            c->ts_rb = d3d12_train_alloc_stage_buf(c, 2048ull * sizeof(UINT64), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        }
        if (!c->ts_rb) { SafeRelT(c->ts_heap); c->ts_freq = 0; }
    }
    return c;
}

void d3d12_train_free_ctx(D3d12TrainCtx* c) {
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
