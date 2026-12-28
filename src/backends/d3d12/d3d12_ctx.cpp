#include "backends/d3d12/d3d12_internal.hpp"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static volatile LONG   g_gpu_qpc_lock = 0;
static int64_t         g_d3d12_gpu_qpc = 0;
static int64_t         g_d3d12_inflight_start = 0;
static int64_t         g_d3d12_last_read_total = 0;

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

bool d3d12_create_default_buf(ID3D12Device* dev, uint64_t bytes, D3D12_RESOURCE_FLAGS flags, GpuBuf* out) {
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

bool d3d12_create_upload_buf(ID3D12Device* dev, uint64_t bytes, ID3D12Resource** out_res, void** out_ptr) {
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

bool d3d12_create_readback_buf(ID3D12Device* dev, uint64_t bytes, ID3D12Resource** out_res) {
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

bool d3d12_create_pso_from_bytecode(ID3D12Device* dev, ID3D12RootSignature* rs,
                                    const uint8_t* bc, size_t sz, ID3D12PipelineState** out_pso) {
    if (!bc || sz == 0) return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
    desc.pRootSignature = rs;
    desc.CS.pShaderBytecode = bc;
    desc.CS.BytecodeLength = sz;
    return SUCCEEDED(dev->CreateComputePipelineState(&desc, __uuidof(ID3D12PipelineState), (void**)out_pso));
}

void d3d12_free_upload_stage(SilD3d12State* g) {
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
    d3d12_free_upload_stage(g);
    uint64_t alloc_sz = max_stage;
    if (!d3d12_create_upload_buf(g->dev, alloc_sz, &g->up_stage, &g->up_stage_ptr)) {
        uint64_t fallbacks[3] = { bytes, 4ull * 1024ull * 1024ull, 1024ull * 1024ull };
        for (int i = 0; i < 3; i++) {
            uint64_t fb = (fallbacks[i] + 255ull) & ~255ull;
            if (fb >= 256 && d3d12_create_upload_buf(g->dev, fb, &g->up_stage, &g->up_stage_ptr)) {
                g->up_stage_cap = fb;
                return true;
            }
        }
        return false;
    }
    g->up_stage_cap = alloc_sz;
    return true;
}

bool d3d12_upload_to_buf_region(SilD3d12State* g, GpuBuf* dst, uint64_t dst_off, const void* data, size_t bytes) {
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

bool d3d12_upload_to_buf(SilD3d12State* g, const void* data, size_t bytes, GpuBuf* dst, D3D12_RESOURCE_FLAGS flags) {
    if (!d3d12_create_default_buf(g->dev, (uint64_t)bytes, flags, dst)) return false;
    return d3d12_upload_to_buf_region(g, dst, 0, data, bytes);
}

bool d3d12_upload_to_buf_fp16(SilD3d12State* g, const float* src, size_t n_elems, GpuBuf* dst) {
    size_t bytes = n_elems * sizeof(uint16_t);
    if (!d3d12_create_default_buf(g->dev, (uint64_t)bytes, D3D12_RESOURCE_FLAG_NONE, dst)) return false;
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
