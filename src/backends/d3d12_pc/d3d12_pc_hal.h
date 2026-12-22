#ifndef SIL_D3D12_PC_HAL_H
#define SIL_D3D12_PC_HAL_H

/* Thin cross-platform OS shim for Direct3D 12 + DXCore across native Windows and WSL2.
 * Both environments load D3D12 + DXCore dynamically and enumerate adapters explicitly
 * via DXCoreCreateAdapterFactory (never passing nullptr to D3D12CreateDevice, which
 * fails with DXGI_ERROR_UNSUPPORTED = 0x887a0004 on WSL2). */

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
  #include <directx/d3d12.h>
  #include <directx/dxcore.h>
  #include <directx/dxcore_interface.h>
  #define SIL_D3D12_IS_WSL 0
#elif defined(__linux__)
  #include <wsl/winadapter.h>
  #include <directx/d3d12.h>
  #include <directx/dxcore.h>
  #include <directx/dxcore_interface.h>
  #include <dlfcn.h>
  #include <time.h>
  #define SIL_D3D12_IS_WSL 1
#else
  #error "d3d12_pc_hal.h supports Windows and WSL2 Linux only"
#endif

static inline uint64_t sil_d3d12_fnv1a64(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t sil_d3d12_file_hash(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return 0; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(f); return 0; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    uint64_t h = (nr == (size_t)sz) ? sil_d3d12_fnv1a64(buf, nr) : 0;
    free(buf);
    return h;
}

static inline uint8_t* sil_d3d12_read_dxil(const char* path, size_t* out_sz) {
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

/* Function pointer types matching D3D12 / DXCore ABI */
typedef HRESULT (WINAPI *SilPfnD3D12CreateDevice)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
typedef HRESULT (WINAPI *SilPfnD3D12SerializeRootSignature)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
typedef HRESULT (WINAPI *SilPfnDXCoreCreateAdapterFactory)(REFIID, void**);

struct SilD3d12Api {
#if SIL_D3D12_IS_WSL
    void* lib_d3d12 = nullptr;
    void* lib_dxcore = nullptr;
#else
    HMODULE lib_d3d12 = nullptr;
    HMODULE lib_dxcore = nullptr;
#endif
    SilPfnD3D12CreateDevice           create_device = nullptr;
    SilPfnD3D12SerializeRootSignature serialize_root_sig = nullptr;
    SilPfnDXCoreCreateAdapterFactory  create_adapter_factory = nullptr;
    bool loaded = false;

    bool load() {
        if (loaded) return create_device && serialize_root_sig && create_adapter_factory;
        loaded = true;
#if SIL_D3D12_IS_WSL
        lib_d3d12  = dlopen("/usr/lib/wsl/lib/libd3d12.so", RTLD_NOW | RTLD_LOCAL);
        lib_dxcore = dlopen("/usr/lib/wsl/lib/libdxcore.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_d3d12 || !lib_dxcore) return false;
        create_device = (SilPfnD3D12CreateDevice)dlsym(lib_d3d12, "D3D12CreateDevice");
        serialize_root_sig = (SilPfnD3D12SerializeRootSignature)dlsym(lib_d3d12, "D3D12SerializeRootSignature");
        create_adapter_factory = (SilPfnDXCoreCreateAdapterFactory)dlsym(lib_dxcore, "DXCoreCreateAdapterFactory");
#else
        lib_d3d12  = LoadLibraryW(L"d3d12.dll");
        lib_dxcore = LoadLibraryW(L"dxcore.dll");
        if (!lib_d3d12 || !lib_dxcore) return false;
        create_device = (SilPfnD3D12CreateDevice)(void*)GetProcAddress(lib_d3d12, "D3D12CreateDevice");
        serialize_root_sig = (SilPfnD3D12SerializeRootSignature)(void*)GetProcAddress(lib_d3d12, "D3D12SerializeRootSignature");
        create_adapter_factory = (SilPfnDXCoreCreateAdapterFactory)(void*)GetProcAddress(lib_dxcore, "DXCoreCreateAdapterFactory");
#endif
        return create_device && serialize_root_sig && create_adapter_factory;
    }
};

struct SilD3d12PcAdapterInfo {
    ID3D12Device* dev = nullptr;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint64_t dedicated_vram = 0;
    uint32_t wave_min = 0;
    uint32_t wave_max = 0;
    uint32_t total_lanes = 0;
    uint32_t shader_model = 0;
    int      is_wave32 = 0;
    char     desc[160];
};

/* Explicit GUID/PPV helper avoiding __wsl_stub_uuidof() & MSVC __uuidof divergences
 * between GCC (WSL2) and Clang (llvm-mingw Windows). */
#define SIL_PPV(T, pp) IID_##T, reinterpret_cast<void**>(pp)

/* Cross-platform GUID definitions (matching Microsoft DirectX-Headers v1.621.0) */
#ifndef SIL_D3D12_PC_GUIDS_DEFINED
#define SIL_D3D12_PC_GUIDS_DEFINED
#if SIL_D3D12_IS_WSL
  /* On WSL2, DirectX-Headers defines DXCORE_ADAPTER_ATTRIBUTE_D3D12_GRAPHICS and IID_* via INITGUID in dxguids.cpp */
#endif
#endif

static inline bool sil_d3d12_pc_open_adapter(SilD3d12Api& api, uint32_t want_vendor,
                                             SilD3d12PcAdapterInfo* out) {
    *out = SilD3d12PcAdapterInfo{};
    if (!api.load()) return false;

    IDXCoreAdapterFactory* fac = nullptr;
    HRESULT hr = api.create_adapter_factory(SIL_PPV(IDXCoreAdapterFactory, &fac));
    if (FAILED(hr) || !fac) return false;

    const GUID attrs[1] = { DXCORE_ADAPTER_ATTRIBUTE_D3D12_GRAPHICS };
    IDXCoreAdapterList* list = nullptr;
    hr = fac->CreateAdapterList(1, attrs, SIL_PPV(IDXCoreAdapterList, &list));
    if (FAILED(hr) || !list) { fac->Release(); return false; }

    uint32_t count = list->GetAdapterCount();
    IDXCoreAdapter* chosen = nullptr;
    uint32_t chosen_ven = 0, chosen_dev = 0;
    uint64_t chosen_vram = 0;
    char chosen_desc[160] = {0};

    for (uint32_t i = 0; i < count; i++) {
        IDXCoreAdapter* adp = nullptr;
        if (FAILED(list->GetAdapter(i, SIL_PPV(IDXCoreAdapter, &adp))) || !adp) continue;
        DXCoreHardwareID hw = {};
        if (FAILED(adp->GetProperty(DXCoreAdapterProperty::HardwareID, sizeof(hw), &hw))) {
            adp->Release();
            continue;
        }
        uint64_t vram = 0;
        adp->GetProperty(DXCoreAdapterProperty::DedicatedAdapterMemory, sizeof(vram), &vram);
        char desc[160] = {0};
        adp->GetProperty(DXCoreAdapterProperty::DriverDescription, sizeof(desc) - 1, desc);

        bool match = false;
        if (want_vendor != 0) {
            match = (hw.vendorID == want_vendor);
        } else {
            /* Auto: prefer discrete AMD (0x1002), then largest dedicated VRAM, then Intel (0x8086) */
            if (!chosen) match = true;
            else if (hw.vendorID == 0x1002 && chosen_ven != 0x1002) match = true;
            else if (vram > chosen_vram && chosen_ven != 0x1002) match = true;
        }
        if (match) {
            if (chosen) chosen->Release();
            chosen = adp;
            chosen_ven = hw.vendorID;
            chosen_dev = hw.deviceID;
            chosen_vram = vram;
            memcpy(chosen_desc, desc, sizeof(chosen_desc));
        } else {
            adp->Release();
        }
    }
    list->Release();
    fac->Release();
    if (!chosen) return false;

    ID3D12Device* dev = nullptr;
    hr = api.create_device(chosen, D3D_FEATURE_LEVEL_12_0, SIL_PPV(ID3D12Device, &dev));
    chosen->Release();
    if (FAILED(hr) || !dev) return false;

    D3D12_FEATURE_DATA_SHADER_MODEL sm = { D3D_SHADER_MODEL_6_7 };
    if (FAILED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) {
        sm.HighestShaderModel = D3D_SHADER_MODEL_6_6;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1 = {};
    dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1));

    out->dev = dev;
    out->vendor_id = chosen_ven;
    out->device_id = chosen_dev;
    out->dedicated_vram = chosen_vram;
    out->wave_min = opt1.WaveLaneCountMin;
    out->wave_max = opt1.WaveLaneCountMax;
    out->total_lanes = opt1.TotalLaneCount;
    out->shader_model = (uint32_t)sm.HighestShaderModel;
    out->is_wave32 = (chosen_ven == 0x1002 && opt1.WaveLaneCountMin <= 32 && opt1.WaveLaneCountMax >= 32) ? 1 : 0;

    if (chosen_desc[0] && chosen_desc[0] != ',') {
        snprintf(out->desc, sizeof(out->desc), "%s", chosen_desc);
    } else if (chosen_ven == 0x1002 && chosen_dev == 0x744c) {
        snprintf(out->desc, sizeof(out->desc), "AMD Radeon RX 7900 XTX");
    } else if (chosen_ven == 0x8086 && chosen_dev == 0xa780) {
        snprintf(out->desc, sizeof(out->desc), "Intel(R) UHD Graphics 770");
    } else {
        snprintf(out->desc, sizeof(out->desc), "D3D12 Adapter %04x:%04x", chosen_ven, chosen_dev);
    }
    return true;
}

/* Cross-platform fence event handle + synchronous wait */
struct SilD3d12Fence {
    ID3D12Fence* fence = nullptr;
    uint64_t next_val = 1;
#if !SIL_D3D12_IS_WSL
    HANDLE evt = nullptr;
#endif
    bool init(ID3D12Device* dev) {
        if (FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, SIL_PPV(ID3D12Fence, &fence)))) return false;
#if !SIL_D3D12_IS_WSL
        evt = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!evt) return false;
#endif
        return true;
    }
    void wait(ID3D12CommandQueue* q) {
        uint64_t v = next_val++;
        q->Signal(fence, v);
        if (fence->GetCompletedValue() < v) {
#if SIL_D3D12_IS_WSL
            fence->SetEventOnCompletion(v, nullptr);
#else
            fence->SetEventOnCompletion(v, evt);
            WaitForSingleObject(evt, INFINITE);
#endif
        }
    }
    void release() {
#if !SIL_D3D12_IS_WSL
        if (evt) { CloseHandle(evt); evt = nullptr; }
#endif
        if (fence) { fence->Release(); fence = nullptr; }
    }
};

/* Shared root signature: 16 root constants (b0), 8 root SRVs (t0..t7), 4 root UAVs (u0..u3).
 * Zero descriptor heap overhead — raw GPU virtual addresses bound directly! */
static inline ID3D12RootSignature* sil_d3d12_pc_create_root_sig(SilD3d12Api& api, ID3D12Device* dev) {
    D3D12_ROOT_PARAMETER params[13] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.RegisterSpace = 0;
    params[0].Constants.Num32BitValues = 16;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    for (UINT i = 0; i < 8; i++) {
        params[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1 + i].Descriptor.ShaderRegister = i;
        params[1 + i].Descriptor.RegisterSpace = 0;
        params[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    for (UINT i = 0; i < 4; i++) {
        params[9 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[9 + i].Descriptor.ShaderRegister = i;
        params[9 + i].Descriptor.RegisterSpace = 0;
        params[9 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }

    D3D12_ROOT_SIGNATURE_DESC desc = {};
    desc.NumParameters = 13;
    desc.pParameters = params;
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    ID3DBlob* blob = nullptr;
    ID3DBlob* err = nullptr;
    HRESULT hr = api.serialize_root_sig(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &err);
    if (err) err->Release();
    if (FAILED(hr) || !blob) return nullptr;

    ID3D12RootSignature* rs = nullptr;
    hr = dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), SIL_PPV(ID3D12RootSignature, &rs));
    blob->Release();
    return SUCCEEDED(hr) ? rs : nullptr;
}

static inline void sil_d3d12_pc_uav_barrier(ID3D12GraphicsCommandList* cl, ID3D12Resource* res = nullptr) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cl->ResourceBarrier(1, &b);
}

static inline ID3D12Resource* sil_d3d12_pc_create_buf(ID3D12Device* dev, uint64_t bytes,
                                                      D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
                                                      D3D12_RESOURCE_STATES init_state) {
    if (bytes < 256) bytes = 256;
    bytes = (bytes + 255ULL) & ~255ULL;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = heap;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ID3D12Resource* res = nullptr;
    if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, init_state, nullptr, SIL_PPV(ID3D12Resource, &res)))) {
        return nullptr;
    }
    return res;
}

static inline ID3D12PipelineState* sil_d3d12_pc_load_pso(ID3D12Device* dev, ID3D12RootSignature* rs,
                                                         const char* dxil_dir, const char* entry,
                                                         const char* variant, uint64_t src_hash) {
    char path[640];
    if (src_hash != 0) {
        snprintf(path, sizeof(path), "%s/%s_%s_%016llx.dxil",
                 dxil_dir, entry, variant, (unsigned long long)src_hash);
    } else {
        snprintf(path, sizeof(path), "%s/%s_%s.dxil", dxil_dir, entry, variant);
    }
    size_t sz = 0;
    uint8_t* bin = sil_d3d12_read_dxil(path, &sz);
    if (!bin) {
        /* Try without hash suffix */
        snprintf(path, sizeof(path), "%s/%s_%s.dxil", dxil_dir, entry, variant);
        bin = sil_d3d12_read_dxil(path, &sz);
    }
    if (!bin) {
        fprintf(stderr, "[D3D12-PC] Missing DXIL shader: %s\n", path);
        return nullptr;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
    desc.pRootSignature = rs;
    desc.CS.pShaderBytecode = bin;
    desc.CS.BytecodeLength = sz;
    ID3D12PipelineState* pso = nullptr;
    HRESULT hr = dev->CreateComputePipelineState(&desc, SIL_PPV(ID3D12PipelineState, &pso));
    free(bin);
    if (FAILED(hr) || !pso) {
        fprintf(stderr, "[D3D12-PC] CreateComputePipelineState failed for %s (%s) hr=0x%08x\n",
                entry, variant, (unsigned)hr);
        return nullptr;
    }
    return pso;
}

static inline void sil_d3d12_pc_resolve_dxil_dir(const char* kernel_dir, char* out, size_t out_sz) {
    if (kernel_dir && kernel_dir[0]) {
        /* Check kernel_dir/dxil first, then kernel_dir/../build/dxil */
        snprintf(out, out_sz, "%s/dxil", kernel_dir);
        char probe[640];
        snprintf(probe, sizeof(probe), "%s/embed_lookup_rdna3_w32.dxil", out);
        FILE* f = fopen(probe, "rb");
        if (f) { fclose(f); return; }
        snprintf(probe, sizeof(probe), "%s/embed_lookup_rdna3_wave.dxil", out);
        f = fopen(probe, "rb");
        if (f) { fclose(f); return; }
    }
    snprintf(out, out_sz, "build/dxil");
}

#endif
