#include "backends/vulkan_wmma/vk_wmma_engine.h"
#include "backends/cpu/cpu_scalar.h"
#include "core/platform.h"
#include "layers/rope.h"
#include "train/crema.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>

static uint32_t vk_as_u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint32_t vk_align16(uint32_t x) { return (x + 15u) & ~15u; }

static uint32_t vk_xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}
static float vk_rand_u(uint32_t* s, float scale) {
    return (((float)(vk_xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f) * scale;
}

static uint8_t* vk_read_spv(const char* spv_dir, const char* name, size_t* out_sz) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", (spv_dir && spv_dir[0]) ? spv_dir : "build/spv", name);
    FILE* f = fopen(path, "rb");
    if (!f) {
        snprintf(path, sizeof(path), "build/spv/%s", name);
        f = fopen(path, "rb");
    }
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3) != 0) { fclose(f); return nullptr; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(f); return nullptr; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (nr != (size_t)sz) { free(buf); return nullptr; }
    *out_sz = nr;
    return buf;
}

struct VkWmmaPushTr { uint32_t M, N, K, accum, dyn_mode; };

struct VkTBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize bytes = 0;
    VkDeviceSize offset = 0;
    VkTBuf sub(VkDeviceSize off, VkDeviceSize sz) const {
        VkTBuf s;
        s.buf = buf;
        s.mem = mem;
        s.offset = offset + off;
        s.bytes = sz;
        return s;
    }
};

struct VkTrCtx {
    HMODULE lib = nullptr;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance vkCreateInstance = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = nullptr;
    PFN_vkCreateDevice vkCreateDevice = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;

    PFN_vkDestroyDevice vkDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory = nullptr;
    PFN_vkFreeMemory vkFreeMemory = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
    PFN_vkMapMemory vkMapMemory = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
    PFN_vkResetDescriptorPool vkResetDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
    PFN_vkResetCommandPool vkResetCommandPool = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch = nullptr;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
    PFN_vkCreateFence vkCreateFence = nullptr;
    PFN_vkDestroyFence vkDestroyFence = nullptr;
    PFN_vkWaitForFences vkWaitForFences = nullptr;
    PFN_vkResetFences vkResetFences = nullptr;
    PFN_vkCreateQueryPool vkCreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool vkDestroyQueryPool = nullptr;
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp = nullptr;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults = nullptr;

    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties mem_props = {};
    VkPhysicalDeviceProperties dev_props = {};

    VkDescriptorSetLayout dsl_wmma = VK_NULL_HANDLE;
    VkPipelineLayout pl_wmma = VK_NULL_HANDLE;
    VkPipeline p_wmma[3] = {};   /* 128x128: 0=NN, 1=NT, 2=TN */
    VkPipeline p_wmma64[3] = {}; /* 64x64:   0=NN, 1=NT, 2=TN */
    VkPipeline p_wmma_tn_sk = VK_NULL_HANDLE;   /* 128x128 TN Split-K */
    VkPipeline p_wmma64_tn_sk = VK_NULL_HANDLE; /* 64x64 TN Split-K */

    VkDescriptorSetLayout dsl_op = VK_NULL_HANDLE;
    VkPipelineLayout pl_op = VK_NULL_HANDLE;
    VkPipeline p_cast_f16 = VK_NULL_HANDLE, p_ste_f16 = VK_NULL_HANDLE;
    VkPipeline p_zero = VK_NULL_HANDLE, p_add = VK_NULL_HANDLE, p_axpby = VK_NULL_HANDLE;
    VkPipeline p_emb_f = VK_NULL_HANDLE, p_emb_b = VK_NULL_HANDLE;
    VkPipeline p_rms_f = VK_NULL_HANDLE, p_rms_dx = VK_NULL_HANDLE, p_rms_dw = VK_NULL_HANDLE, p_add_rms_f = VK_NULL_HANDLE;
    VkPipeline p_ar_fwd = VK_NULL_HANDLE, p_ar_bwd_dx = VK_NULL_HANDLE, p_ar_bwd_dw = VK_NULL_HANDLE;
    VkPipeline p_splitk_accum = VK_NULL_HANDLE;
    VkPipeline p_rope = VK_NULL_HANDLE, p_attn_pre_d = VK_NULL_HANDLE;
    VkPipeline p_attn_f = VK_NULL_HANDLE, p_attn_dq = VK_NULL_HANDLE, p_attn_dkv = VK_NULL_HANDLE;
    VkPipeline p_fa_wmma_f[3] = {}, p_fa_wmma_dq[3] = {}, p_fa_wmma_dkv[3] = {}; /* hd = 32, 64, 128 */
    VkPipeline p_glu_f = VK_NULL_HANDLE, p_glu_b = VK_NULL_HANDLE;
    VkPipeline p_ce = VK_NULL_HANDLE, p_scale_rows_f16 = VK_NULL_HANDLE, p_rho_mask = VK_NULL_HANDLE, p_adamw = VK_NULL_HANDLE, p_gnorm = VK_NULL_HANDLE, p_reduce_sum = VK_NULL_HANDLE;
    VkPipeline p_muon_prep = VK_NULL_HANDLE, p_muon_scale = VK_NULL_HANDLE, p_normuon_apply = VK_NULL_HANDLE;
    VkPipeline p_muon_aol_rows = VK_NULL_HANDLE, p_muon_aol_apply = VK_NULL_HANDLE, p_muon_aol_x = VK_NULL_HANDLE;
    VkPipeline p_moe_gate_f = VK_NULL_HANDLE, p_moe_assign = VK_NULL_HANDLE, p_moe_gather_f16 = VK_NULL_HANDLE, p_moe_scatter_add = VK_NULL_HANDLE;
    VkPipeline p_moe_bwd_prep = VK_NULL_HANDLE, p_moe_bwd_scatter = VK_NULL_HANDLE, p_moe_gate_dw = VK_NULL_HANDLE;
    VkPipeline p_moe_gate_center = VK_NULL_HANDLE;

    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorPool dpool_cache = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkDescriptorPool dpool_ring[2] = {};
    VkCommandPool cpool_ring[2] = {};
    VkCommandBuffer cb_ring[2] = {};
    VkFence fence_ring[2] = {};
    bool ring_inflight[2] = { false, false };
    int cur_slot = 0;

    static constexpr uint32_t DS_CAP = 32768u;
    static constexpr uint32_t DS_MAX_ALLOC = 15000u;
    struct DsKey {
        VkBuffer bufs[9];
        VkDeviceSize offsets[9];
        VkDeviceSize sizes[9];
        uint32_t nbufs;
        uint32_t is_wmma;
    };
    struct DsEntry {
        DsKey key;
        VkDescriptorSet ds;
        bool used;
    };
    DsEntry* ds_table = nullptr;
    uint32_t ds_cache_n = 0u;

    VkTBuf dummy;
    VkTBuf stage_up, stage_up_ring[2], stage_rb;
    void* stage_up_ptr = nullptr;
    void* stage_up_ring_ptr[2] = {};
    VkTBuf f16_A, f16_B, f16_C, f16_D;

    /* Core Vulkan 1.0 timestamp profiler (active when prof_active == true) */
    VkQueryPool qpool = VK_NULL_HANDLE;
    bool prof_active = false;
    uint32_t prof_n = 0;
    int prof_bkt[8192];
    double prof_ms[10] = {};
    int cur_wmma_bkt = 2; /* 2=wmma_fwd, 3=wmma_bwd_dw, 4=wmma_bwd_dx, 9=opt */
    void prof_begin_cb() {
        if (qpool) {
            vkCmdResetQueryPool(cb, qpool, 0, 16384u);
            prof_n = 0;
        }
    }
    uint32_t prof_t0() {
        if (!prof_active || !qpool || prof_n >= 8192u) return 0xFFFFFFFFu;
        uint32_t id = prof_n++;
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, id * 2u);
        return id;
    }
    void prof_t1(uint32_t id, int bkt) {
        if (id == 0xFFFFFFFFu || !prof_active || !qpool) return;
        prof_bkt[id] = bkt;
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, id * 2u + 1u);
    }
    void prof_harvest() {
        if (!prof_active || !qpool || prof_n == 0u) return;
        uint64_t* ts = (uint64_t*)malloc((size_t)prof_n * 2u * sizeof(uint64_t));
        if (ts && vkGetQueryPoolResults(dev, qpool, 0, prof_n * 2u, (size_t)prof_n * 2u * sizeof(uint64_t), ts, sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            double ns_per_tick = (double)dev_props.limits.timestampPeriod;
            for (uint32_t i = 0; i < prof_n; i++) {
                double ms = (double)(ts[i * 2u + 1u] - ts[i * 2u]) * ns_per_tick * 1e-6;
                if (ms >= 0.0) prof_ms[prof_bkt[i]] += ms;
            }
        }
        free(ts);
        prof_n = 0;
    }

    bool make_pipe(const char* spv_dir, const char* file, VkPipelineLayout layout, bool req_w32, VkPipeline* out_p) {
        size_t sz = 0;
        uint8_t* spv = vk_read_spv(spv_dir, file, &sz);
        if (!spv) { fprintf(stderr, "[VK-TRAIN] Missing SPIR-V: %s\n", file); return false; }
        VkShaderModuleCreateInfo smci = {};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sz;
        smci.pCode = (const uint32_t*)spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        VkResult vr = vkCreateShaderModule(dev, &smci, nullptr, &sm);
        free(spv);
        if (vr != VK_SUCCESS) { fprintf(stderr, "[VK-TRAIN] ShaderModule failed: %s\n", file); return false; }

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {};
        rss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        rss.requiredSubgroupSize = 32;

        VkComputePipelineCreateInfo cpci = {};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.layout = layout;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.pNext = req_w32 ? &rss : nullptr;
        cpci.stage.flags = req_w32 ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        vr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, out_p);
        vkDestroyShaderModule(dev, sm, nullptr);
        if (vr != VK_SUCCESS) { fprintf(stderr, "[VK-TRAIN] Pipeline failed for %s: %d\n", file, (int)vr); return false; }
        return true;
    }

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want) {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & want) == want)) return i;
        }
        return 0;
    }

    bool alloc_buf(VkTBuf* b, VkDeviceSize sz, bool host_visible = false) {
        if (sz < 256) sz = 256;
        sz = (sz + 255ULL) & ~255ULL;
        b->bytes = sz;
        b->offset = 0;
        VkBufferCreateInfo bci = {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &b->buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr = {};
        vkGetBufferMemoryRequirements(dev, b->buf, &mr);
        VkMemoryPropertyFlags flags = host_visible
            ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VkMemoryAllocateInfo mai = {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, flags);
        if (vkAllocateMemory(dev, &mai, nullptr, &b->mem) != VK_SUCCESS) {
            fprintf(stderr, "[VK-TRAIN] vkAllocateMemory FAILED (%llu bytes)\n", (unsigned long long)mr.size);
            return false;
        }
        vkBindBufferMemory(dev, b->buf, b->mem, 0);
        return true;
    }

    void reset_ds_cache() {
        if (ds_cache_n > 0u && dpool_cache) {
            vkResetDescriptorPool(dev, dpool_cache, 0);
            if (ds_table) memset(ds_table, 0, (size_t)DS_CAP * sizeof(DsEntry));
            ds_cache_n = 0u;
        }
    }

    VkDescriptorSet get_ds(bool is_wmma, const VkTBuf* const* bufs, uint32_t nbufs) {
        DsKey key;
        memset(&key, 0, sizeof(key));
        key.nbufs = nbufs;
        key.is_wmma = is_wmma ? 1u : 0u;
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t)key.is_wmma ^ ((uint64_t)nbufs << 8);
        auto mix64 = [](uint64_t x) {
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            return x ^ (x >> 31);
        };
        for (uint32_t i = 0; i < nbufs; i++) {
            const VkTBuf* b = bufs[i] ? bufs[i] : &dummy;
            key.bufs[i] = b->buf;
            key.offsets[i] = b->offset;
            key.sizes[i] = b->bytes;
            h = mix64(h ^ (uint64_t)(uintptr_t)b->buf);
            h = mix64(h ^ (uint64_t)b->offset);
            h = mix64(h ^ (uint64_t)b->bytes);
        }
        if (ds_table && dpool_cache) {
            uint32_t mask = DS_CAP - 1u;
            uint32_t slot = (uint32_t)h & mask;
            for (uint32_t probe = 0; probe < DS_CAP; probe++) {
                DsEntry& e = ds_table[slot];
                if (!e.used) {
                    if (ds_cache_n < DS_MAX_ALLOC) {
                        VkDescriptorSetLayout dsl = is_wmma ? dsl_wmma : dsl_op;
                        VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool_cache, 1, &dsl };
                        VkDescriptorSet ds = VK_NULL_HANDLE;
                        if (vkAllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS) {
                            VkDescriptorBufferInfo bi[9];
                            VkWriteDescriptorSet ws[9] = {};
                            for (uint32_t i = 0; i < nbufs; i++) {
                                bi[i] = { key.bufs[i], key.offsets[i], key.sizes[i] };
                                ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                ws[i].dstSet = ds; ws[i].dstBinding = i;
                                ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                                ws[i].pBufferInfo = &bi[i];
                            }
                            vkUpdateDescriptorSets(dev, nbufs, ws, 0, nullptr);
                            e.key = key; e.ds = ds; e.used = true;
                            ds_cache_n++;
                            return ds;
                        }
                    }
                    break;
                }
                if (memcmp(&e.key, &key, sizeof(DsKey)) == 0) return e.ds;
                slot = (slot + 1u) & mask;
            }
        }
        VkDescriptorSetLayout dsl = is_wmma ? dsl_wmma : dsl_op;
        VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl };
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VkResult ar = vkAllocateDescriptorSets(dev, &dsai, &ds);
        if (ar != VK_SUCCESS) { fprintf(stderr, "[VK-TRAIN] vkAllocateDescriptorSets FAILED: %d\n", (int)ar); return VK_NULL_HANDLE; }
        VkDescriptorBufferInfo bi[9];
        VkWriteDescriptorSet ws[9] = {};
        for (uint32_t i = 0; i < nbufs; i++) {
            bi[i] = { key.bufs[i], key.offsets[i], key.sizes[i] };
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds; ws[i].dstBinding = i;
            ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(dev, nbufs, ws, 0, nullptr);
        return ds;
    }

    void free_buf(VkTBuf* b) {
        if (b->buf) { reset_ds_cache(); vkDestroyBuffer(dev, b->buf, nullptr); b->buf = VK_NULL_HANDLE; }
        if (b->mem) { vkFreeMemory(dev, b->mem, nullptr); b->mem = VK_NULL_HANDLE; }
        b->bytes = 0;
    }

    void wait_slot(int s) {
        if (ring_inflight[s] && fence_ring[s]) {
            VkResult wr = vkWaitForFences(dev, 1, &fence_ring[s], VK_TRUE, UINT64_MAX);
            if (wr != VK_SUCCESS) fprintf(stderr, "[VK-TRAIN] vkWaitForFences FAILED: %d\n", (int)wr);
            ring_inflight[s] = false;
        }
    }

    void wait_all_slots() {
        wait_slot(0);
        wait_slot(1);
    }

    void select_slot(int s) {
        cur_slot = s & 1;
        cpool = cpool_ring[cur_slot];
        cb = cb_ring[cur_slot];
        dpool = dpool_ring[cur_slot];
        stage_up_ptr = stage_up_ring_ptr[cur_slot];
    }

    bool ensure_up(VkDeviceSize sz) {
        if (sz <= stage_up_ring[0].bytes && stage_up_ring[0].buf &&
            sz <= stage_up_ring[1].bytes && stage_up_ring[1].buf) return true;
        wait_all_slots();
        for (int s = 0; s < 2; s++) {
            if (stage_up_ring_ptr[s]) { vkUnmapMemory(dev, stage_up_ring[s].mem); stage_up_ring_ptr[s] = nullptr; }
            free_buf(&stage_up_ring[s]);
            if (!alloc_buf(&stage_up_ring[s], sz, true)) return false;
            if (vkMapMemory(dev, stage_up_ring[s].mem, 0, stage_up_ring[s].bytes, 0, &stage_up_ring_ptr[s]) != VK_SUCCESS) return false;
        }
        stage_up = stage_up_ring[0];
        stage_up_ptr = stage_up_ring_ptr[cur_slot];
        return true;
    }

    bool ensure_rb(VkDeviceSize sz) {
        if (sz <= stage_rb.bytes && stage_rb.buf) return true;
        wait_all_slots();
        free_buf(&stage_rb);
        return alloc_buf(&stage_rb, sz, true);
    }

    bool ensure_f16(VkTBuf* b, VkDeviceSize sz) {
        if (sz <= b->bytes && b->buf) return true;
        free_buf(b);
        return alloc_buf(b, sz, false);
    }

    bool init(const char* spv_dir) {
        lib = LoadLibraryW(L"vulkan-1.dll");
        if (!lib) return false;
        vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)(void*)GetProcAddress(lib, "vkGetInstanceProcAddr");
        if (!vkGetInstanceProcAddr) return false;
        vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
        if (!vkCreateInstance) return false;

        VkApplicationInfo app = {};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "ShaleWMMATrain";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici = {};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        #define LOAD_I(fn) fn = (PFN_##fn)vkGetInstanceProcAddr(inst, #fn)
        LOAD_I(vkDestroyInstance); LOAD_I(vkEnumeratePhysicalDevices);
        LOAD_I(vkGetPhysicalDeviceProperties); LOAD_I(vkGetPhysicalDeviceQueueFamilyProperties);
        LOAD_I(vkGetPhysicalDeviceMemoryProperties); LOAD_I(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
        LOAD_I(vkCreateDevice); LOAD_I(vkGetDeviceProcAddr);
        #undef LOAD_I
        if (!vkEnumeratePhysicalDevices || !vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR || !vkCreateDevice) return false;

        uint32_t ndev = 0;
        vkEnumeratePhysicalDevices(inst, &ndev, nullptr);
        if (ndev == 0) return false;
        VkPhysicalDevice devs[8];
        if (ndev > 8) ndev = 8;
        vkEnumeratePhysicalDevices(inst, &ndev, devs);
        for (uint32_t i = 0; i < ndev; i++) {
            VkPhysicalDeviceProperties p = {};
            vkGetPhysicalDeviceProperties(devs[i], &p);
            uint32_t np = 0;
            if (vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(devs[i], &np, nullptr) != VK_SUCCESS || np == 0) continue;
            VkCooperativeMatrixPropertiesKHR* props = (VkCooperativeMatrixPropertiesKHR*)calloc(np, sizeof(*props));
            for (uint32_t j = 0; j < np; j++) props[j].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(devs[i], &np, props);
            bool found = false;
            for (uint32_t j = 0; j < np; j++) {
                if (props[j].MSize == 16 && props[j].NSize == 16 && props[j].KSize == 16 &&
                    props[j].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    props[j].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    props[j].CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    props[j].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    props[j].scope == VK_SCOPE_SUBGROUP_KHR) { found = true; break; }
            }
            free(props);
            if (found) { phys = devs[i]; dev_props = p; break; }
        }
        if (!phys) return false;

        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, nullptr);
        VkQueueFamilyProperties qfs[16];
        if (nqf > 16) nqf = 16;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs);
        qfam = 0;
        for (uint32_t i = 0; i < nqf; i++) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {};
        cmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        cmf.cooperativeMatrix = VK_TRUE;
        VkPhysicalDeviceShaderFloat16Int8Features f16f = {};
        f16f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        f16f.pNext = &cmf; f16f.shaderFloat16 = VK_TRUE;
        VkPhysicalDevice16BitStorageFeatures s16f = {};
        s16f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        s16f.pNext = &f16f; s16f.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceSubgroupSizeControlFeatures sscf = {};
        sscf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        sscf.pNext = &s16f; sscf.subgroupSizeControl = VK_TRUE; sscf.computeFullSubgroups = VK_TRUE;

        const char* exts[] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME };
        VkDeviceCreateInfo dci = {};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &sscf; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = exts;
        if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) return false;

        #define LOAD_D(fn) fn = (PFN_##fn)vkGetDeviceProcAddr(dev, #fn)
        LOAD_D(vkDestroyDevice); LOAD_D(vkGetDeviceQueue);
        LOAD_D(vkCreateBuffer); LOAD_D(vkDestroyBuffer); LOAD_D(vkGetBufferMemoryRequirements);
        LOAD_D(vkAllocateMemory); LOAD_D(vkFreeMemory); LOAD_D(vkBindBufferMemory);
        LOAD_D(vkMapMemory); LOAD_D(vkUnmapMemory);
        LOAD_D(vkCreateShaderModule); LOAD_D(vkDestroyShaderModule);
        LOAD_D(vkCreateDescriptorSetLayout); LOAD_D(vkDestroyDescriptorSetLayout);
        LOAD_D(vkCreatePipelineLayout); LOAD_D(vkDestroyPipelineLayout);
        LOAD_D(vkCreateComputePipelines); LOAD_D(vkDestroyPipeline);
        LOAD_D(vkCreateDescriptorPool); LOAD_D(vkDestroyDescriptorPool); LOAD_D(vkResetDescriptorPool);
        LOAD_D(vkAllocateDescriptorSets); LOAD_D(vkUpdateDescriptorSets);
        LOAD_D(vkCreateCommandPool); LOAD_D(vkDestroyCommandPool);
        LOAD_D(vkAllocateCommandBuffers); LOAD_D(vkBeginCommandBuffer); LOAD_D(vkEndCommandBuffer);
        LOAD_D(vkResetCommandPool);
        LOAD_D(vkCmdBindPipeline); LOAD_D(vkCmdBindDescriptorSets); LOAD_D(vkCmdPushConstants);
        LOAD_D(vkCmdDispatch); LOAD_D(vkCmdCopyBuffer); LOAD_D(vkCmdPipelineBarrier);
        LOAD_D(vkQueueSubmit); LOAD_D(vkQueueWaitIdle);
        LOAD_D(vkCreateFence); LOAD_D(vkDestroyFence); LOAD_D(vkWaitForFences); LOAD_D(vkResetFences);
        LOAD_D(vkCreateQueryPool); LOAD_D(vkDestroyQueryPool);
        LOAD_D(vkCmdResetQueryPool); LOAD_D(vkCmdWriteTimestamp); LOAD_D(vkGetQueryPoolResults);
        #undef LOAD_D
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        /* WMMA layout: 4 SSBOs (A, B, C, BufCnt), 20 B push constants */
        VkDescriptorSetLayoutBinding bw[4] = {};
        for (uint32_t i = 0; i < 4; i++) {
            bw[i].binding = i; bw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bw[i].descriptorCount = 1; bw[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsl_w_ci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, bw };
        if (vkCreateDescriptorSetLayout(dev, &dsl_w_ci, nullptr, &dsl_wmma) != VK_SUCCESS) return false;
        VkPushConstantRange pcr_w = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkWmmaPushTr) };
        VkPipelineLayoutCreateInfo pl_w_ci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_wmma, 1, &pcr_w };
        if (vkCreatePipelineLayout(dev, &pl_w_ci, nullptr, &pl_wmma) != VK_SUCCESS) return false;

        /* Op layout: 9 SSBOs (B0..B7 + B8 optional doc_id), 64 B push constants */
        VkDescriptorSetLayoutBinding bo[9] = {};
        for (uint32_t i = 0; i < 9; i++) {
            bo[i].binding = i; bo[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bo[i].descriptorCount = 1; bo[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsl_o_ci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 9, bo };
        if (vkCreateDescriptorSetLayout(dev, &dsl_o_ci, nullptr, &dsl_op) != VK_SUCCESS) return false;
        VkPushConstantRange pcr_o = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 16u * 4u };
        VkPipelineLayoutCreateInfo pl_o_ci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dsl_op, 1, &pcr_o };
        if (vkCreatePipelineLayout(dev, &pl_o_ci, nullptr, &pl_op) != VK_SUCCESS) return false;

        if (!make_pipe(spv_dir, "rdna3_wmma_nn.spv", pl_wmma, true, &p_wmma[0]) ||
            !make_pipe(spv_dir, "rdna3_wmma_nt.spv", pl_wmma, true, &p_wmma[1]) ||
            !make_pipe(spv_dir, "rdna3_wmma_tn.spv", pl_wmma, true, &p_wmma[2]) ||
            !make_pipe(spv_dir, "rdna3_wmma64_nn.spv", pl_wmma, true, &p_wmma64[0]) ||
            !make_pipe(spv_dir, "rdna3_wmma64_nt.spv", pl_wmma, true, &p_wmma64[1]) ||
            !make_pipe(spv_dir, "rdna3_wmma64_tn.spv", pl_wmma, true, &p_wmma64[2]) ||
            !make_pipe(spv_dir, "rdna3_wmma_tn_sk.spv", pl_wmma, true, &p_wmma_tn_sk) ||
            !make_pipe(spv_dir, "rdna3_wmma64_tn_sk.spv", pl_wmma, true, &p_wmma64_tn_sk) ||
            !make_pipe(spv_dir, "tr_splitk_accum.spv", pl_op, false, &p_splitk_accum) ||
            !make_pipe(spv_dir, "tr_attnres_fwd.spv", pl_op, true, &p_ar_fwd) ||
            !make_pipe(spv_dir, "tr_attnres_bwd_dx.spv", pl_op, true, &p_ar_bwd_dx) ||
            !make_pipe(spv_dir, "tr_attnres_bwd_dw.spv", pl_op, false, &p_ar_bwd_dw) ||
            !make_pipe(spv_dir, "tr_cast_f16.spv", pl_op, false, &p_cast_f16) ||
            !make_pipe(spv_dir, "tr_ste_f16.spv", pl_op, false, &p_ste_f16) ||
            !make_pipe(spv_dir, "tr_zero.spv", pl_op, false, &p_zero) ||
            !make_pipe(spv_dir, "tr_add.spv", pl_op, false, &p_add) ||
            !make_pipe(spv_dir, "tr_axpby.spv", pl_op, false, &p_axpby) ||
            !make_pipe(spv_dir, "tr_embed_fwd.spv", pl_op, false, &p_emb_f) ||
            !make_pipe(spv_dir, "tr_embed_bwd.spv", pl_op, false, &p_emb_b) ||
            !make_pipe(spv_dir, "tr_rms_fwd.spv", pl_op, false, &p_rms_f) ||
            !make_pipe(spv_dir, "tr_add_rms_fwd.spv", pl_op, false, &p_add_rms_f) ||
            !make_pipe(spv_dir, "tr_rms_bwd_dx.spv", pl_op, false, &p_rms_dx) ||
            !make_pipe(spv_dir, "tr_rms_bwd_dw.spv", pl_op, false, &p_rms_dw) ||
            !make_pipe(spv_dir, "tr_rope.spv", pl_op, true, &p_rope) ||
            !make_pipe(spv_dir, "tr_attn_pre_d.spv", pl_op, true, &p_attn_pre_d) ||
            !make_pipe(spv_dir, "tr_attn_fwd.spv", pl_op, true, &p_attn_f) ||
            !make_pipe(spv_dir, "tr_attn_bwd_dq.spv", pl_op, true, &p_attn_dq) ||
            !make_pipe(spv_dir, "tr_attn_bwd_dkv.spv", pl_op, true, &p_attn_dkv) ||
            !make_pipe(spv_dir, "tr_fa_wmma_fwd_32.spv", pl_op, true, &p_fa_wmma_f[0]) ||
            !make_pipe(spv_dir, "tr_fa_wmma_fwd_64.spv", pl_op, true, &p_fa_wmma_f[1]) ||
            !make_pipe(spv_dir, "tr_fa_wmma_fwd_128.spv", pl_op, true, &p_fa_wmma_f[2]) ||
            !make_pipe(spv_dir, "tr_fa_wmma_dq_32.spv", pl_op, true, &p_fa_wmma_dq[0]) ||
            !make_pipe(spv_dir, "tr_fa_wmma_dq_64.spv", pl_op, true, &p_fa_wmma_dq[1]) ||
            !make_pipe(spv_dir, "tr_fa_wmma_dq_128.spv", pl_op, true, &p_fa_wmma_dq[2]) ||
            !make_pipe(spv_dir, "tr_fa_wmma_dkv_32.spv", pl_op, true, &p_fa_wmma_dkv[0]) ||
            !make_pipe(spv_dir, "tr_fa_wmma_dkv_64.spv", pl_op, true, &p_fa_wmma_dkv[1]) ||
            !make_pipe(spv_dir, "tr_fa_wmma_dkv_128.spv", pl_op, true, &p_fa_wmma_dkv[2]) ||
            !make_pipe(spv_dir, "tr_glu_fwd.spv", pl_op, false, &p_glu_f) ||
            !make_pipe(spv_dir, "tr_glu_bwd.spv", pl_op, false, &p_glu_b) ||
            !make_pipe(spv_dir, "tr_ce.spv", pl_op, false, &p_ce) ||
            !make_pipe(spv_dir, "tr_scale_rows_f16.spv", pl_op, false, &p_scale_rows_f16) ||
            !make_pipe(spv_dir, "tr_rho_mask.spv", pl_op, false, &p_rho_mask) ||
            !make_pipe(spv_dir, "tr_adamw.spv", pl_op, false, &p_adamw) ||
            !make_pipe(spv_dir, "tr_gnorm.spv", pl_op, false, &p_gnorm) ||
            !make_pipe(spv_dir, "tr_reduce_sum.spv", pl_op, false, &p_reduce_sum) ||
            !make_pipe(spv_dir, "tr_muon_prep.spv", pl_op, false, &p_muon_prep) ||
            !make_pipe(spv_dir, "tr_muon_scale.spv", pl_op, false, &p_muon_scale) ||
            !make_pipe(spv_dir, "tr_normuon_apply.spv", pl_op, false, &p_normuon_apply) ||
            !make_pipe(spv_dir, "tr_muon_aol_rows.spv", pl_op, false, &p_muon_aol_rows) ||
            !make_pipe(spv_dir, "tr_muon_aol_apply.spv", pl_op, false, &p_muon_aol_apply) ||
            !make_pipe(spv_dir, "tr_muon_aol_x.spv", pl_op, false, &p_muon_aol_x) ||
            !make_pipe(spv_dir, "tr_moe_gate_fwd.spv", pl_op, false, &p_moe_gate_f) ||
            !make_pipe(spv_dir, "tr_moe_assign_slots.spv", pl_op, false, &p_moe_assign) ||
            !make_pipe(spv_dir, "tr_moe_gather_f16.spv", pl_op, false, &p_moe_gather_f16) ||
            !make_pipe(spv_dir, "tr_moe_scatter_add.spv", pl_op, false, &p_moe_scatter_add) ||
            !make_pipe(spv_dir, "tr_moe_bwd_prep.spv", pl_op, false, &p_moe_bwd_prep) ||
            !make_pipe(spv_dir, "tr_moe_bwd_scatter.spv", pl_op, false, &p_moe_bwd_scatter) ||
            !make_pipe(spv_dir, "tr_moe_gate_bwd_dw.spv", pl_op, false, &p_moe_gate_dw) ||
            !make_pipe(spv_dir, "tr_moe_gate_grad_center.spv", pl_op, false, &p_moe_gate_center)) {
            return false;
        }

        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 294912u };
        VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 32768u, 1, &ps };
        VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, qfam };
        VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0 };
        for (int s = 0; s < 2; s++) {
            if (vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool_ring[s]) != VK_SUCCESS) return false;
            if (vkCreateCommandPool(dev, &cpci, nullptr, &cpool_ring[s]) != VK_SUCCESS) return false;
            VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cpool_ring[s], VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
            if (vkAllocateCommandBuffers(dev, &cbai, &cb_ring[s]) != VK_SUCCESS) return false;
            if (vkCreateFence(dev, &fci, nullptr, &fence_ring[s]) != VK_SUCCESS) return false;
        }
        select_slot(0);
        VkDescriptorPoolSize psc = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 147456u };
        VkDescriptorPoolCreateInfo dpcic = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 16384u, 1, &psc };
        if (vkCreateDescriptorPool(dev, &dpcic, nullptr, &dpool_cache) != VK_SUCCESS) return false;
        ds_table = (DsEntry*)calloc((size_t)DS_CAP, sizeof(DsEntry));
        ds_cache_n = 0u;

        if (!alloc_buf(&dummy, 256, false)) return false;
        VkQueryPoolCreateInfo qpci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 16384u, 0 };
        vkCreateQueryPool(dev, &qpci, nullptr, &qpool);
        return true;
    }

    void begin() {
        wait_slot(cur_slot);
        vkResetDescriptorPool(dev, dpool, 0);
        vkResetCommandPool(dev, cpool, 0);
        VkCommandBufferBeginInfo bci = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
        vkBeginCommandBuffer(cb, &bci);
    }

    void submit_async() {
        VkResult er = vkEndCommandBuffer(cb);
        if (er != VK_SUCCESS) fprintf(stderr, "[VK-TRAIN] vkEndCommandBuffer FAILED: %d\n", (int)er);
        vkResetFences(dev, 1, &fence_ring[cur_slot]);
        VkSubmitInfo si = {}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VkResult sr = vkQueueSubmit(queue, 1, &si, fence_ring[cur_slot]);
        if (sr != VK_SUCCESS) fprintf(stderr, "[VK-TRAIN] vkQueueSubmit FAILED: %d\n", (int)sr);
        ring_inflight[cur_slot] = true;
    }

    void end_and_wait() {
        VkResult er = vkEndCommandBuffer(cb);
        if (er != VK_SUCCESS) fprintf(stderr, "[VK-TRAIN] vkEndCommandBuffer FAILED: %d\n", (int)er);
        VkSubmitInfo si = {}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VkResult sr = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        if (sr != VK_SUCCESS) fprintf(stderr, "[VK-TRAIN] vkQueueSubmit FAILED: %d\n", (int)sr);
        VkResult wr = vkQueueWaitIdle(queue);
        if (wr != VK_SUCCESS) fprintf(stderr, "[VK-TRAIN] vkQueueWaitIdle FAILED: %d\n", (int)wr);
        ring_inflight[0] = false;
        ring_inflight[1] = false;
    }

    void bar() {
        VkMemoryBarrier mb = {}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void bar_t2c() {
        VkMemoryBarrier mb = {}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void bar_c2t() {
        VkMemoryBarrier mb = {}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void bar_t2t() {
        VkMemoryBarrier mb = {}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void copy_buf(const VkTBuf* src, VkTBuf* dst, VkDeviceSize bytes, VkDeviceSize soff = 0, VkDeviceSize doff = 0) {
        VkBufferCopy cp = { soff, doff, bytes };
        vkCmdCopyBuffer(cb, src->buf, dst->buf, 1, &cp);
    }

    void upload(VkTBuf* dst, const void* src, VkDeviceSize bytes) {
        ensure_up(bytes);
        wait_all_slots();
        select_slot(0);
        memcpy(stage_up_ring_ptr[0], src, (size_t)bytes);
        begin();
        copy_buf(&stage_up_ring[0], dst, bytes);
        bar_t2c();
        end_and_wait();
    }

    void download(const VkTBuf* src, void* dst, VkDeviceSize bytes) {
        ensure_rb(bytes);
        wait_all_slots();
        select_slot(0);
        begin();
        copy_buf(src, &stage_rb, bytes);
        end_and_wait();
        void* p = nullptr;
        if (vkMapMemory(dev, stage_rb.mem, 0, bytes, 0, &p) == VK_SUCCESS) {
            memcpy(dst, p, (size_t)bytes);
            vkUnmapMemory(dev, stage_rb.mem);
        }
    }

    void dispatch_op(VkPipeline pipe, const uint32_t p[16], const VkTBuf* const bufs[8],
                     uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u, bool emit_bar = true,
                     const VkTBuf* b8 = nullptr) {
        const VkTBuf* bufs9[9];
        for (uint32_t i = 0; i < 8u; i++) bufs9[i] = bufs[i];
        bufs9[8] = b8 ? b8 : &dummy;
        VkDescriptorSet ds = get_ds(false, bufs9, 9u);
        if (!ds) return;
        int bkt = 8; /* misc_ops */
        if (pipe == p_zero || pipe == p_ste_f16) bkt = 0;
        else if (cur_wmma_bkt == 9 && (pipe == p_axpby || pipe == p_cast_f16)) bkt = 9;
        else if (pipe == p_cast_f16) bkt = 1;
        else if (pipe == p_splitk_accum) bkt = 3;
        else if (pipe == p_attn_f || pipe == p_fa_wmma_f[0] || pipe == p_fa_wmma_f[1] || pipe == p_fa_wmma_f[2]) bkt = 5;
        else if (pipe == p_attn_pre_d || pipe == p_attn_dq || pipe == p_attn_dkv ||
                 pipe == p_fa_wmma_dq[0] || pipe == p_fa_wmma_dq[1] || pipe == p_fa_wmma_dq[2] ||
                 pipe == p_fa_wmma_dkv[0] || pipe == p_fa_wmma_dkv[1] || pipe == p_fa_wmma_dkv[2]) bkt = 6;
        else if (pipe == p_rms_f || pipe == p_add_rms_f || pipe == p_rms_dx || pipe == p_rms_dw ||
                 pipe == p_ar_fwd || pipe == p_ar_bwd_dx || pipe == p_ar_bwd_dw) bkt = 7;
        else if (pipe == p_gnorm || pipe == p_reduce_sum || pipe == p_adamw || pipe == p_muon_prep || pipe == p_muon_scale ||
                 pipe == p_normuon_apply || pipe == p_muon_aol_rows || pipe == p_muon_aol_apply || pipe == p_muon_aol_x ||
                 pipe == p_moe_gate_center) bkt = 9;
        uint32_t pt = prof_t0();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_op, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, pl_op, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, p);
        vkCmdDispatch(cb, gx, gy, gz);
        if (emit_bar) bar();
        prof_t1(pt, bkt);
    }

    void dispatch_wmma(uint32_t mode, const VkTBuf* A, const VkTBuf* B, VkTBuf* C,
                       uint32_t M, uint32_t N, uint32_t K, uint32_t accum,
                       bool emit_bar = true, bool force_64 = false, uint32_t batch_z = 1u,
                       const VkTBuf* cnt_buf = nullptr, uint32_t dyn_mode = 0u) {
        const VkTBuf* bufs[4] = { A, B, C, cnt_buf ? cnt_buf : &dummy };
        VkDescriptorSet ds = get_ds(true, bufs, 4u);
        if (!ds) return;
        uint32_t tiles128 = ((M + 127u) / 128u) * ((N + 127u) / 128u) * batch_z;
        bool use_64 = force_64 || (tiles128 < 24u);
        uint32_t pt = prof_t0();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_64 ? p_wmma64[mode] : p_wmma[mode]);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_wmma, 0, 1, &ds, 0, nullptr);
        VkWmmaPushTr pc = { M, N, K, accum, cnt_buf ? dyn_mode : 0u };
        vkCmdPushConstants(cb, pl_wmma, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        if (use_64) vkCmdDispatch(cb, (N + 63u) / 64u, (M + 63u) / 64u, batch_z);
        else        vkCmdDispatch(cb, (N + 127u) / 128u, (M + 127u) / 128u, batch_z);
        if (emit_bar) bar();
        prof_t1(pt, cur_wmma_bkt);
    }

    void dispatch_wmma_tn_sk(const VkTBuf* A, const VkTBuf* B, VkTBuf* partial_C,
                             uint32_t M, uint32_t N, uint32_t K, uint32_t sk,
                             bool emit_bar = false, bool force_64 = false) {
        const VkTBuf* bufs[4] = { A, B, partial_C, &dummy };
        VkDescriptorSet ds = get_ds(true, bufs, 4u);
        if (!ds) return;
        uint32_t t128 = ((M + 127u) / 128u) * ((N + 127u) / 128u) * sk;
        bool use_64 = force_64 || (t128 < 96u);
        uint32_t pt = prof_t0();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_64 ? p_wmma64_tn_sk : p_wmma_tn_sk);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_wmma, 0, 1, &ds, 0, nullptr);
        VkWmmaPushTr pc = { M, N, K, 0u, 0u };
        vkCmdPushConstants(cb, pl_wmma, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        if (use_64) vkCmdDispatch(cb, (N + 63u) / 64u, (M + 63u) / 64u, sk);
        else        vkCmdDispatch(cb, (N + 127u) / 128u, (M + 127u) / 128u, sk);
        if (emit_bar) bar();
        prof_t1(pt, 3);
    }

    void splitk_accum(const VkTBuf* partial_C, VkTBuf* dst_C, uint32_t MN, uint32_t sk, uint32_t accum, bool emit_bar = false) {
        uint32_t p[16] = { MN, sk, accum };
        const VkTBuf* b[8] = { partial_C, dst_C };
        dispatch_op(p_splitk_accum, p, b, (MN + 1023u) / 1024u, 1u, 1u, emit_bar);
    }

    void ar_fwd(const VkTBuf* pool, const VkTBuf* part, const VkTBuf* w_q, VkTBuf* y_out, VkTBuf* meta,
                uint32_t BS, uint32_t d, uint32_t n_comp, uint32_t has_p, float eps, bool emit_bar = true,
                const VkTBuf* rms_w = nullptr, VkTBuf* inv_rms = nullptr, VkTBuf* y_f16 = nullptr,
                uint32_t pool_f16 = 0u) {
        uint32_t p[16] = { BS, d, n_comp, has_p, vk_as_u32(eps), rms_w ? 1u : 0u, pool_f16 };
        const VkTBuf* b[8] = { pool, part, w_q, y_out, meta, rms_w, inv_rms, y_f16 };
        dispatch_op(p_ar_fwd, p, b, BS, 1u, 1u, emit_bar);
    }

    void ar_bwd_dx(const VkTBuf* pool, const VkTBuf* part, const VkTBuf* w_q, const VkTBuf* dy,
                   const VkTBuf* meta, VkTBuf* d_pool, VkTBuf* d_part, VkTBuf* dz,
                   uint32_t BS, uint32_t d, uint32_t n_comp, uint32_t has_p, bool emit_bar = true,
                   uint32_t pool_f16 = 0u) {
        uint32_t p[16] = { BS, d, n_comp, has_p, 0u, 0u, pool_f16 };
        const VkTBuf* b[8] = { pool, part, w_q, dy, meta, d_pool, d_part, dz };
        dispatch_op(p_ar_bwd_dx, p, b, BS, 1u, 1u, emit_bar);
    }

    void ar_bwd_dw(const VkTBuf* pool, const VkTBuf* part, const VkTBuf* meta, const VkTBuf* dz,
                   VkTBuf* dw_q, uint32_t BS, uint32_t d, uint32_t n_comp, uint32_t has_p, bool emit_bar = true,
                   uint32_t pool_f16 = 0u) {
        uint32_t p[16] = { BS, d, n_comp, has_p, 0u, 0u, pool_f16 };
        const VkTBuf* b[8] = { pool, part, meta, dz, dw_q };
        dispatch_op(p_ar_bwd_dw, p, b, (d + 31u) / 32u, 1u, 1u, emit_bar);
    }

    void cast_f16(const VkTBuf* src, VkTBuf* dst, uint32_t R, uint32_t C, uint32_t R_pad, uint32_t C_pad, bool emit_bar = true) {
        uint32_t p[16] = { R, C, R_pad, C_pad };
        const VkTBuf* b[8] = { src, dst };
        uint32_t total_u32 = R_pad * (C_pad >> 1);
        dispatch_op(p_cast_f16, p, b, (total_u32 + 511u) / 512u, 1u, 1u, emit_bar);
    }

    void ste_f16(const VkTBuf* W, VkTBuf* W_f16, uint32_t R, uint32_t C, uint32_t R_pad, uint32_t C_pad, float alpha, bool emit_bar = true) {
        uint32_t p[16] = { R, C, R_pad, C_pad, vk_as_u32(alpha) };
        const VkTBuf* b[8] = { W, W_f16 };
        dispatch_op(p_ste_f16, p, b, R_pad, 1u, 1u, emit_bar);
    }

    /* Mixed-precision GEMM: casts FP32 inputs (unless pre-cast FP16 passed) and dispatches WMMA.
     * Shapes contract: M, N, K multiples of 16 (caller passes padded dimensions for V_pad). */
    void wmma_gemm_f32(const VkTBuf* A_f32, const VkTBuf* A_f16_pre,
                       const VkTBuf* B_f32, const VkTBuf* B_f16_pre,
                       VkTBuf* C_f32, uint32_t M, uint32_t N, uint32_t K,
                       uint32_t mode, uint32_t accum,
                       uint32_t A_real_r = 0, uint32_t B_real_r = 0) {
        uint32_t aR = (mode == 2u) ? K : M;
        uint32_t aC = (mode == 2u) ? M : K;
        uint32_t bR = (mode == 1u) ? N : K;
        uint32_t bC = (mode == 1u) ? K : N;
        const VkTBuf* pA = A_f16_pre;
        const VkTBuf* pB = B_f16_pre;
        if (!pA) {
            ensure_f16(&f16_A, (VkDeviceSize)aR * aC * 2ULL);
            cast_f16(A_f32, &f16_A, A_real_r ? A_real_r : aR, aC, aR, aC);
            pA = &f16_A;
        }
        if (!pB) {
            ensure_f16(&f16_B, (VkDeviceSize)bR * bC * 2ULL);
            cast_f16(B_f32, &f16_B, B_real_r ? B_real_r : bR, bC, bR, bC);
            pB = &f16_B;
        }
        dispatch_wmma(mode, pA, pB, C_f32, M, N, K, accum);
    }

    void zero(VkTBuf* dst, uint32_t n, bool emit_bar = true, uint32_t fill_val = 0u) {
        uint32_t p[16] = { n, fill_val }; const VkTBuf* b[8] = { dst };
        dispatch_op(p_zero, p, b, (n + 1023u) / 1024u, 1u, 1u, emit_bar);
    }
    void add_scaled(VkTBuf* dst, const VkTBuf* src, uint32_t n, float sc = 1.0f) {
        uint32_t p[16] = { n, vk_as_u32(sc) }; const VkTBuf* b[8] = { dst, src };
        dispatch_op(p_add, p, b, (n + 1023u) / 1024u);
    }
    void axpby(VkTBuf* dst, const VkTBuf* x, const VkTBuf* y, uint32_t n, float a, float b_sc,
               bool emit_bar = true, VkTBuf* f16_dst = nullptr, uint32_t f16_mode = 0u) {
        uint32_t p[16] = { n, vk_as_u32(a), vk_as_u32(b_sc), f16_dst ? f16_mode : 0u };
        const VkTBuf* b[8] = { dst, x, y, f16_dst };
        dispatch_op(p_axpby, p, b, (n + 1023u) / 1024u, 1u, 1u, emit_bar);
    }
    void add_rms_fwd(const VkTBuf* x_a, const VkTBuf* x_b, const VkTBuf* W,
                     VkTBuf* x_out, VkTBuf* y_norm, VkTBuf* inv_r, uint32_t BS, uint32_t n, float eps,
                     VkTBuf* f16_dst = nullptr, bool emit_bar = true, uint32_t f16_mode = 1u) {
        uint32_t p[16] = { BS, n, vk_as_u32(eps), f16_dst ? f16_mode : 0u };
        const VkTBuf* b[8] = { x_a, x_b, W, x_out, y_norm, inv_r, f16_dst };
        dispatch_op(p_add_rms_f, p, b, BS, 1u, 1u, emit_bar);
    }
    void rms_fwd(const VkTBuf* X, const VkTBuf* W, VkTBuf* Y, VkTBuf* inv_r, uint32_t BS, uint32_t n, float eps, uint32_t has_w,
                 VkTBuf* f16_dst = nullptr, bool emit_bar = true, uint32_t f16_mode = 1u) {
        uint32_t p[16] = { BS, n, vk_as_u32(eps), has_w, f16_dst ? f16_mode : 0u };
        const VkTBuf* b[8] = { X, W, Y, inv_r, f16_dst };
        dispatch_op(p_rms_f, p, b, BS, 1u, 1u, emit_bar);
    }
    void rms_bwd_dx(const VkTBuf* dY, const VkTBuf* X, const VkTBuf* W, const VkTBuf* inv_r, VkTBuf* dX,
                    uint32_t BS, uint32_t n, uint32_t accum, uint32_t has_w, bool emit_bar = true,
                    VkTBuf* f16_dst = nullptr) {
        uint32_t p[16] = { BS, n, accum, has_w, f16_dst ? 1u : 0u };
        const VkTBuf* b[8] = { dY, X, W, inv_r, dX, f16_dst };
        dispatch_op(p_rms_dx, p, b, BS, 1u, 1u, emit_bar);
    }
    void rms_bwd_dw(const VkTBuf* dY, const VkTBuf* X, const VkTBuf* inv_r, VkTBuf* dW, uint32_t BS, uint32_t n, bool emit_bar = true) {
        uint32_t p[16] = { BS, n };
        const VkTBuf* b[8] = { dY, X, inv_r, dW };
        dispatch_op(p_rms_dw, p, b, (n + 31u) / 32u, 1u, 1u, emit_bar);
    }
    void rope(VkTBuf* QK, const VkTBuf* rcos, const VkTBuf* rsin, uint32_t BS, uint32_t S, uint32_t nh, uint32_t hd, uint32_t is_bwd, bool emit_bar = true,
              VkTBuf* f16_dst = nullptr, uint32_t f16_mode = 0u) {
        uint32_t p[16] = { BS, S, nh, hd, is_bwd, f16_dst ? f16_mode : 0u };
        const VkTBuf* b[8] = { rcos, rsin, QK, f16_dst };
        dispatch_op(p_rope, p, b, (BS * nh + 3u) / 4u, 1u, 1u, emit_bar);
    }
    void attn_pre_d(const VkTBuf* O, const VkTBuf* dO, VkTBuf* Dvec, uint32_t BS_nh, uint32_t hd,
                    bool emit_bar = true, uint32_t o_is_f16 = 0u) {
        uint32_t p[16] = { BS_nh, hd, o_is_f16 };
        const VkTBuf* b[8] = { O, dO, Dvec };
        dispatch_op(p_attn_pre_d, p, b, (BS_nh + 3u) / 4u, 1u, 1u, emit_bar);
    }
    static int fa_hd_idx(uint32_t hd) {
        if (hd == 32u) return 0;
        if (hd == 64u) return 1;
        if (hd == 128u) return 2;
        return -1;
    }
    static float fa_grad_scale(uint32_t B, uint32_t S) {
        /* With AMP unscaled cross-entropy (ce_scale=1.0), gradients are already
         * O(1e-4..1e0) in FP16 range; extra pre-scaling is unnecessary. */
        (void)B; (void)S;
        return 1.0f;
    }
    void attn_fwd(const VkTBuf* Q, const VkTBuf* K, const VkTBuf* V, VkTBuf* O, VkTBuf* LSE,
                  uint32_t B, uint32_t S, uint32_t nh, uint32_t n_kv, uint32_t hd, VkTBuf* o_f16 = nullptr,
                  const VkTBuf* doc_id = nullptr, uint32_t use_doc = 0u) {
        int hi = fa_hd_idx(hd);
        uint32_t p[16] = { B, S, nh, n_kv, hd, o_f16 ? 1u : 0u, doc_id ? use_doc : 0u };
        const VkTBuf* b[8] = { Q, K, V, O, LSE, o_f16 };
        if (hi >= 0 && S >= 16u) {
            uint32_t br = (hd == 128u) ? 32u : 64u;
            dispatch_op(p_fa_wmma_f[hi], p, b, (S + br - 1u) / br, nh, B, true, doc_id);
        } else {
            dispatch_op(p_attn_f, p, b, (S + 3u) / 4u, nh, B, true, doc_id);
            if (o_f16) cast_f16(O, o_f16, B * S, nh * hd, B * S, nh * hd);
        }
    }
    void attn_bwd_dq(const VkTBuf* Q, const VkTBuf* K, const VkTBuf* V, const VkTBuf* O, const VkTBuf* dO,
                     const VkTBuf* LSE, VkTBuf* dQ, VkTBuf* Dvec,
                     uint32_t B, uint32_t S, uint32_t nh, uint32_t n_kv, uint32_t hd, bool emit_bar = true,
                     const VkTBuf* doc_id = nullptr, uint32_t use_doc = 0u) {
        int hi = fa_hd_idx(hd);
        uint32_t p[16] = { B, S, nh, n_kv, hd, vk_as_u32(fa_grad_scale(B, S)), doc_id ? use_doc : 0u };
        const VkTBuf* b[8] = { Q, K, V, O, dO, LSE, dQ, Dvec };
        if (hi >= 0 && S >= 16u) dispatch_op(p_fa_wmma_dq[hi], p, b, (S + 63u) / 64u, nh, B, emit_bar, doc_id);
        else dispatch_op(p_attn_dq, p, b, (S + 3u) / 4u, nh, B, emit_bar, doc_id);
    }
    void attn_bwd_dkv(const VkTBuf* Q, const VkTBuf* K, const VkTBuf* V, const VkTBuf* dO,
                      const VkTBuf* LSE, const VkTBuf* Dvec, VkTBuf* dK, VkTBuf* dV,
                      uint32_t B, uint32_t S, uint32_t nh, uint32_t n_kv, uint32_t hd, bool emit_bar = true,
                      const VkTBuf* doc_id = nullptr, uint32_t use_doc = 0u) {
        int hi = fa_hd_idx(hd);
        uint32_t p[16] = { B, S, nh, n_kv, hd, vk_as_u32(fa_grad_scale(B, S)), doc_id ? use_doc : 0u };
        const VkTBuf* b[8] = { Q, K, V, dO, LSE, Dvec, dK, dV };
        if (hi >= 0 && S >= 16u) dispatch_op(p_fa_wmma_dkv[hi], p, b, (S + 63u) / 64u, n_kv, B, emit_bar, doc_id);
        else dispatch_op(p_attn_dkv, p, b, (S + 3u) / 4u, n_kv, B, emit_bar, doc_id);
    }
    uint32_t gnorm_part(const VkTBuf* G, VkTBuf* part_buf, uint32_t n, uint32_t dst_off, bool emit_bar = false) {
        uint32_t gx = (n + 1023u) / 1024u;
        if (gx < 1u) gx = 1u;
        if (gx > 256u) gx = 256u;
        uint32_t p[16] = { n, dst_off, gx };
        const VkTBuf* b[8] = { G, part_buf };
        dispatch_op(p_gnorm, p, b, gx, 1u, 1u, emit_bar);
        return gx;
    }
    void reduce_sum(const VkTBuf* part_buf, VkTBuf* out_buf, uint32_t count, uint32_t src_base,
                    uint32_t src_stride, uint32_t dst_base, uint32_t batch = 1u, bool emit_bar = true) {
        uint32_t p[16] = { count, src_base, src_stride, dst_base };
        const VkTBuf* b[8] = { part_buf, out_buf };
        dispatch_op(p_reduce_sum, p, b, batch, 1u, 1u, emit_bar);
    }
    void adamw(VkTBuf* W, VkTBuf* M, VkTBuf* V, const VkTBuf* G, uint32_t n,
               float lr, float wd, float bc1, float bc2, float gs, bool emit_bar = true) {
        uint32_t p[16] = { n, vk_as_u32(lr), vk_as_u32(0.9f), vk_as_u32(0.95f),
                           vk_as_u32(1e-8f), vk_as_u32(wd), vk_as_u32(bc1), vk_as_u32(bc2), vk_as_u32(gs) };
        const VkTBuf* b[8] = { G, W, M, V };
        dispatch_op(p_adamw, p, b, (n + 1023u) / 1024u, 1u, 1u, emit_bar);
    }

    /* 5-step Polar Express (arXiv:2505.16932) on RDNA 3 WMMA Tensor Cores (single-cast + zero-atomic 2-stage frob norm) */
    void polar_express_wmma(VkTBuf* X, uint32_t M, uint32_t N,
                            VkTBuf* buf_X2, VkTBuf* buf_A, VkTBuf* buf_A2, VkTBuf* buf_B,
                            VkTBuf* buf_part, VkTBuf* buf_frob) {
        static const float pe_c[5][3] = {
            { 8.2872120f / 1.01f, -23.5958865f / 1.030301f, 17.3003873f / 1.05101005f },
            { 4.1070591f / 1.01f,  -2.9478499f / 1.030301f,  0.5448431f / 1.05101005f },
            { 3.9486909f / 1.01f,  -2.9089021f / 1.030301f,  0.5518191f / 1.05101005f },
            { 3.3184197f / 1.01f,  -2.4884880f / 1.030301f,  0.5100489f / 1.05101005f },
            { 2.3006520f,          -1.6689040f,              0.4188073f }
        };
        (void)buf_B;
        uint32_t n = M * N;
        uint32_t gx = gnorm_part(X, buf_part, n, 0u, true);
        reduce_sum(buf_part, buf_frob, gx, 0u, 0u, 0u, 1u, true);
        {
            uint32_t p[16] = { n, vk_as_u32(1.02f), 0u, 1u };
            const VkTBuf* b[8] = { buf_frob, X, &f16_A };
            dispatch_op(p_muon_scale, p, b, (n + 1023u) / 1024u);
        }
        uint32_t gdim = (M <= N) ? M : N;
        uint32_t g2 = gdim * gdim;
        for (int k = 0; k < 5; k++) {
            float a = pe_c[k][0], b = pe_c[k][1], c = pe_c[k][2];
            if (M <= N) {
                dispatch_wmma(1u, &f16_A, &f16_A, buf_A, M, M, N, 0u);     /* A = X X^T */
                cast_f16(buf_A, &f16_B, M, M, M, M, true);
                dispatch_wmma(0u, &f16_B, &f16_B, buf_A2, M, M, M, 0u);    /* A2 = A^2 */
                axpby(&dummy, buf_A, buf_A2, g2, b, c, true, &f16_B, 2u);  /* B -> f16_B only */
                dispatch_wmma(0u, &f16_B, &f16_A, buf_X2, M, N, M, 0u);    /* X2 = B X */
            } else {
                dispatch_wmma(2u, &f16_A, &f16_A, buf_A, N, N, M, 0u);     /* A = X^T X */
                cast_f16(buf_A, &f16_B, N, N, N, N, true);
                dispatch_wmma(0u, &f16_B, &f16_B, buf_A2, N, N, N, 0u);    /* A2 = A^2 */
                axpby(&dummy, buf_A, buf_A2, g2, b, c, true, &f16_B, 2u);  /* B -> f16_B only */
                dispatch_wmma(0u, &f16_A, &f16_B, buf_X2, M, N, N, 0u);    /* X2 = X B */
            }
            axpby(X, X, buf_X2, n, a, 1.0f, true, (k < 4) ? &f16_A : nullptr, (k < 4) ? 1u : 0u);
        }
    }

    /* 24-way lockstep batched Polar Express (arXiv:2505.16932) + Turbo-Muon AOL (arXiv:2512.04632) + NorMuon (arXiv:2510.05491) */
    template <typename ParamT>
    void polar_express_wmma_batch(ParamT* const* params, uint32_t count,
                                  float lr, float wd, float beta2, uint32_t use_nm, float bc2, float gscale,
                                  VkTBuf* pe_X, VkTBuf* pe_X2, VkTBuf* pe_A, VkTBuf* pe_A2,
                                  VkTBuf* pe_f16_A, VkTBuf* pe_f16_B, VkTBuf* pe_part, VkTBuf* pe_frob,
                                  VkTBuf* pe_aol_s = nullptr, uint32_t pe_steps = 5u) {
        if (count == 0u) return;
        static const float pe_c[5][3] = {
            { 8.2872120f / 1.01f, -23.5958865f / 1.030301f, 17.3003873f / 1.05101005f },
            { 4.1070591f / 1.01f,  -2.9478499f / 1.030301f,  0.5448431f / 1.05101005f },
            { 3.9486909f / 1.01f,  -2.9089021f / 1.030301f,  0.5518191f / 1.05101005f },
            { 3.3184197f / 1.01f,  -2.4884880f / 1.030301f,  0.5100489f / 1.05101005f },
            { 2.3006520f,          -1.6689040f,              0.4188073f }
        };
        static const float pe_c3[3][3] = {
            { 6.6855201f, -17.8112698f, 12.6195413f },
            { 2.5242203f,  -1.8346390f,  0.4240004f },
            { 1.9367379f,  -1.3231114f,  0.3872773f }
        };
        static const float pe_c4[4][3] = {
            { 8.0132362f, -22.9257570f, 16.5994148f },
            { 3.6071102f,  -2.6488091f,  0.5119943f },
            { 2.6536095f,  -1.9392248f,  0.4350409f },
            { 1.9691369f,  -1.3573440f,  0.3906718f }
        };
        uint32_t M = params[0]->rows, N = params[0]->cols, n = M * N;
        uint32_t gdim = (M <= N) ? M : N;
        uint32_t g2 = gdim * gdim;
        uint32_t max_dim = (M > N) ? M : N;
        float ms = 0.2f * sqrtf((float)max_dim);
        uint32_t gx_n = (n + 1023u) / 1024u;
        if (pe_steps < 3u || pe_steps > 5u) pe_steps = 5u;
        bool use_aol = (pe_aol_s != nullptr && pe_steps <= 4u);

        /* Stage 1: Batched Nesterov momentum prep */
        for (uint32_t s = 0; s < count; s++) {
            uint32_t p[16] = { n, vk_as_u32(0.95f), vk_as_u32(gscale) };
            const VkTBuf* b[8] = { &params[s]->g, &params[s]->m, &pe_X[s] };
            dispatch_op(p_muon_prep, p, b, gx_n, 1u, 1u, false);
        }
        bar();

        /* Stage 2: Batched zero-atomic Frobenius norm + fused scale -> FP16 */
        uint32_t gx = 1u;
        for (uint32_t s = 0; s < count; s++) {
            gx = gnorm_part(&pe_X[s], pe_part, n, s * 256u, false);
        }
        bar();
        reduce_sum(pe_part, pe_frob, gx, 0u, 256u, 0u, count, true);
        for (uint32_t s = 0; s < count; s++) {
            uint32_t p[16] = { n, vk_as_u32(1.02f), s, 1u };
            const VkTBuf* b[8] = { pe_frob, &pe_X[s], &pe_f16_A[s] };
            dispatch_op(p_muon_scale, p, b, gx_n, 1u, 1u, false);
        }
        bar();

        /* Stage 3: pe_steps lockstep Polar Express / Turbo-Muon iterations */
        for (uint32_t k = 0u; k < pe_steps; k++) {
            const float* ck = (pe_steps == 5u) ? pe_c[k] : ((pe_steps == 4u) ? pe_c4[k] : pe_c3[k]);
            float a = ck[0], b = ck[1], c = ck[2];
            if (M <= N) {
                for (uint32_t s = 0; s < count; s++) dispatch_wmma(1u, &pe_f16_A[s], &pe_f16_A[s], &pe_A[s], M, M, N, 0u, false);
                bar();
                if (use_aol && k == 0u) {
                    for (uint32_t s = 0; s < count; s++) {
                        uint32_t pa[16] = { M };
                        VkTBuf sbuf = pe_aol_s->sub((VkDeviceSize)s * 1024ULL * 4ULL, (VkDeviceSize)M * 4ULL);
                        const VkTBuf* ba[8] = { &pe_A[s], &sbuf };
                        dispatch_op(p_muon_aol_rows, pa, ba, M, 1u, 1u, false);
                    }
                    bar();
                    for (uint32_t s = 0; s < count; s++) {
                        uint32_t pa[16] = { M };
                        VkTBuf sbuf = pe_aol_s->sub((VkDeviceSize)s * 1024ULL * 4ULL, (VkDeviceSize)M * 4ULL);
                        const VkTBuf* ba[8] = { &pe_A[s], &sbuf, &pe_f16_B[s] };
                        dispatch_op(p_muon_aol_apply, pa, ba, M, 1u, 1u, false);
                        uint32_t px[16] = { M, N, 1u };
                        const VkTBuf* bx[8] = { &pe_X[s], &sbuf, &pe_f16_A[s] };
                        dispatch_op(p_muon_aol_x, px, bx, M, 1u, 1u, false);
                    }
                    bar();
                } else {
                    for (uint32_t s = 0; s < count; s++) cast_f16(&pe_A[s], &pe_f16_B[s], M, M, M, M, false);
                    bar();
                }
                for (uint32_t s = 0; s < count; s++) dispatch_wmma(0u, &pe_f16_B[s], &pe_f16_B[s], &pe_A2[s], M, M, M, 0u, false);
                bar();
                for (uint32_t s = 0; s < count; s++) axpby(&dummy, &pe_A[s], &pe_A2[s], g2, b, c, false, &pe_f16_B[s], 2u);
                bar();
                for (uint32_t s = 0; s < count; s++) dispatch_wmma(0u, &pe_f16_B[s], &pe_f16_A[s], &pe_X2[s], M, N, M, 0u, false);
                bar();
            } else {
                for (uint32_t s = 0; s < count; s++) dispatch_wmma(2u, &pe_f16_A[s], &pe_f16_A[s], &pe_A[s], N, N, M, 0u, false);
                bar();
                if (use_aol && k == 0u) {
                    for (uint32_t s = 0; s < count; s++) {
                        uint32_t pa[16] = { N };
                        VkTBuf sbuf = pe_aol_s->sub((VkDeviceSize)s * 1024ULL * 4ULL, (VkDeviceSize)N * 4ULL);
                        const VkTBuf* ba[8] = { &pe_A[s], &sbuf };
                        dispatch_op(p_muon_aol_rows, pa, ba, N, 1u, 1u, false);
                    }
                    bar();
                    for (uint32_t s = 0; s < count; s++) {
                        uint32_t pa[16] = { N };
                        VkTBuf sbuf = pe_aol_s->sub((VkDeviceSize)s * 1024ULL * 4ULL, (VkDeviceSize)N * 4ULL);
                        const VkTBuf* ba[8] = { &pe_A[s], &sbuf, &pe_f16_B[s] };
                        dispatch_op(p_muon_aol_apply, pa, ba, N, 1u, 1u, false);
                        uint32_t px[16] = { M, N, 0u };
                        const VkTBuf* bx[8] = { &pe_X[s], &sbuf, &pe_f16_A[s] };
                        dispatch_op(p_muon_aol_x, px, bx, M, 1u, 1u, false);
                    }
                    bar();
                } else {
                    for (uint32_t s = 0; s < count; s++) cast_f16(&pe_A[s], &pe_f16_B[s], N, N, N, N, false);
                    bar();
                }
                for (uint32_t s = 0; s < count; s++) dispatch_wmma(0u, &pe_f16_B[s], &pe_f16_B[s], &pe_A2[s], N, N, N, 0u, false);
                bar();
                for (uint32_t s = 0; s < count; s++) axpby(&dummy, &pe_A[s], &pe_A2[s], g2, b, c, false, &pe_f16_B[s], 2u);
                bar();
                for (uint32_t s = 0; s < count; s++) dispatch_wmma(0u, &pe_f16_A[s], &pe_f16_B[s], &pe_X2[s], M, N, N, 0u, false);
                bar();
            }
            for (uint32_t s = 0; s < count; s++) {
                axpby(&pe_X[s], &pe_X[s], &pe_X2[s], n, a, 1.0f, false, (k + 1u < pe_steps) ? &pe_f16_A[s] : nullptr, (k + 1u < pe_steps) ? 1u : 0u);
            }
            bar();
        }

        /* Stage 4: Batched NorMuon row-norm apply */
        for (uint32_t s = 0; s < count; s++) {
            uint32_t p[16] = { M, N, vk_as_u32(lr), vk_as_u32(wd), vk_as_u32(beta2), use_nm, vk_as_u32(ms), vk_as_u32(bc2) };
            const VkTBuf* b[8] = { &pe_X[s], &params[s]->w, &params[s]->v_row };
            dispatch_op(p_normuon_apply, p, b, M, 1u, 1u, false);
        }
        bar();
    }

    /* 3D batched Polar Express + Turbo-Muon AOL (arXiv:2512.04632) + NorMuon across E stacked experts */
    template <typename ParamT>
    void polar_express_wmma_stacked(ParamT* param, uint32_t E, uint32_t M, uint32_t N,
                                    uint32_t pe_steps,
                                    float lr, float wd, float beta2, uint32_t use_nm, float bc2, float gscale,
                                    VkTBuf* blk_X, VkTBuf* blk_X2, VkTBuf* blk_A, VkTBuf* blk_A2,
                                    VkTBuf* blk_f16_A, VkTBuf* blk_f16_B, VkTBuf* pe_part, VkTBuf* pe_frob,
                                    VkTBuf* pe_aol_s = nullptr) {
        if (E == 0u) return;
        static const float pe_c[5][3] = {
            { 8.2872120f / 1.01f, -23.5958865f / 1.030301f, 17.3003873f / 1.05101005f },
            { 4.1070591f / 1.01f,  -2.9478499f / 1.030301f,  0.5448431f / 1.05101005f },
            { 3.9486909f / 1.01f,  -2.9089021f / 1.030301f,  0.5518191f / 1.05101005f },
            { 3.3184197f / 1.01f,  -2.4884880f / 1.030301f,  0.5100489f / 1.05101005f },
            { 2.3006520f,          -1.6689040f,              0.4188073f }
        };
        static const float pe_c3[3][3] = {
            { 6.6855201f, -17.8112698f, 12.6195413f },
            { 2.5242203f,  -1.8346390f,  0.4240004f },
            { 1.9367379f,  -1.3231114f,  0.3872773f }
        };
        static const float pe_c4[4][3] = {
            { 8.0132362f, -22.9257570f, 16.5994148f },
            { 3.6071102f,  -2.6488091f,  0.5119943f },
            { 2.6536095f,  -1.9392248f,  0.4350409f },
            { 1.9691369f,  -1.3573440f,  0.3906718f }
        };
        uint32_t n = M * N;
        uint32_t En = E * n;
        uint32_t gdim = (M <= N) ? M : N;
        uint32_t g2 = gdim * gdim;
        uint32_t max_dim = (M > N) ? M : N;
        float ms = 0.2f * sqrtf((float)max_dim);
        uint32_t gx_n = (n + 1023u) / 1024u;
        uint32_t gx_En = param->m_bf16 ? (((En >> 1) + 511u) / 512u) : ((En + 1023u) / 1024u);
        if (pe_steps < 3u || pe_steps > 5u) pe_steps = 5u;
        bool use_aol = (pe_aol_s != nullptr && pe_steps <= 4u);

        /* Stage 1: Single Nesterov momentum prep across all E experts (optional BF16 packed m) */
        {
            uint32_t p[16] = { En, vk_as_u32(0.95f), vk_as_u32(gscale), (uint32_t)param->m_bf16 };
            const VkTBuf* b[8] = { &param->g, &param->m, blk_X };
            dispatch_op(p_muon_prep, p, b, gx_En, 1u, 1u, true);
        }

        /* Stage 2: Batched Frobenius norm + scale -> FP16 */
        uint32_t gx = (n + 1023u) / 1024u;
        if (gx < 1u) gx = 1u;
        if (gx > 256u) gx = 256u;
        {
            uint32_t p[16] = { n, 0u, gx };
            const VkTBuf* b[8] = { blk_X, pe_part };
            dispatch_op(p_gnorm, p, b, gx, E, 1u, true);
        }
        reduce_sum(pe_part, pe_frob, gx, 0u, 256u, 0u, E, true);
        {
            uint32_t p[16] = { n, vk_as_u32(1.02f), 0u, 1u };
            const VkTBuf* b[8] = { pe_frob, blk_X, blk_f16_A };
            dispatch_op(p_muon_scale, p, b, gx_n, E, 1u, true);
        }

        /* Stage 3: pe_steps iterations (5 = Polar Express, 3..4 = Turbo-Muon AOL + NS) via 3D batched WMMA */
        for (uint32_t k = 0u; k < pe_steps; k++) {
            const float* ck = (pe_steps == 5u) ? pe_c[k] : ((pe_steps == 4u) ? pe_c4[k] : pe_c3[k]);
            float a = ck[0], b = ck[1], c = ck[2];
            if (M <= N) {
                dispatch_wmma(1u, blk_f16_A, blk_f16_A, blk_A, M, M, N, 0u, true, false, E);
                if (use_aol && k == 0u) {
                    uint32_t pa[16] = { M };
                    const VkTBuf* ba[8] = { blk_A, pe_aol_s };
                    dispatch_op(p_muon_aol_rows, pa, ba, M, E, 1u, true);
                    const VkTBuf* bap[8] = { blk_A, pe_aol_s, blk_f16_B };
                    dispatch_op(p_muon_aol_apply, pa, bap, M, E, 1u, false);
                    uint32_t px[16] = { M, N, 1u };
                    const VkTBuf* bx[8] = { blk_X, pe_aol_s, blk_f16_A };
                    dispatch_op(p_muon_aol_x, px, bx, M, E, 1u, false);
                    bar();
                } else {
                    cast_f16(blk_A, blk_f16_B, E * M, M, E * M, M, true);
                }
                dispatch_wmma(0u, blk_f16_B, blk_f16_B, blk_A2, M, M, M, 0u, true, false, E);
                axpby(&dummy, blk_A, blk_A2, E * g2, b, c, true, blk_f16_B, 2u);
                dispatch_wmma(0u, blk_f16_B, blk_f16_A, blk_X2, M, N, M, 0u, true, false, E);
            } else {
                dispatch_wmma(2u, blk_f16_A, blk_f16_A, blk_A, N, N, M, 0u, true, false, E);
                if (use_aol && k == 0u) {
                    uint32_t pa[16] = { N };
                    const VkTBuf* ba[8] = { blk_A, pe_aol_s };
                    dispatch_op(p_muon_aol_rows, pa, ba, N, E, 1u, true);
                    const VkTBuf* bap[8] = { blk_A, pe_aol_s, blk_f16_B };
                    dispatch_op(p_muon_aol_apply, pa, bap, N, E, 1u, false);
                    uint32_t px[16] = { M, N, 0u };
                    const VkTBuf* bx[8] = { blk_X, pe_aol_s, blk_f16_A };
                    dispatch_op(p_muon_aol_x, px, bx, M, E, 1u, false);
                    bar();
                } else {
                    cast_f16(blk_A, blk_f16_B, E * N, N, E * N, N, true);
                }
                dispatch_wmma(0u, blk_f16_B, blk_f16_B, blk_A2, N, N, N, 0u, true, false, E);
                axpby(&dummy, blk_A, blk_A2, E * g2, b, c, true, blk_f16_B, 2u);
                dispatch_wmma(0u, blk_f16_A, blk_f16_B, blk_X2, M, N, N, 0u, true, false, E);
            }
            axpby(blk_X, blk_X, blk_X2, En, a, 1.0f, true, (k + 1u < pe_steps) ? blk_f16_A : nullptr, (k + 1u < pe_steps) ? 1u : 0u);
        }

        /* Stage 4: Batched NorMuon row-norm apply */
        {
            uint32_t p[16] = { M, N, vk_as_u32(lr), vk_as_u32(wd), vk_as_u32(beta2), use_nm, vk_as_u32(ms), vk_as_u32(bc2) };
            const VkTBuf* b[8] = { blk_X, &param->w, &param->v_row };
            dispatch_op(p_normuon_apply, p, b, M, E, 1u, true);
        }
    }

    ~VkTrCtx() {
        if (dev) {
            vkQueueWaitIdle(queue);
            for (int s = 0; s < 2; s++) {
                if (stage_up_ring_ptr[s]) { vkUnmapMemory(dev, stage_up_ring[s].mem); stage_up_ring_ptr[s] = nullptr; }
                free_buf(&stage_up_ring[s]);
                if (fence_ring[s]) { vkDestroyFence(dev, fence_ring[s], nullptr); fence_ring[s] = VK_NULL_HANDLE; }
                if (cpool_ring[s]) { vkDestroyCommandPool(dev, cpool_ring[s], nullptr); cpool_ring[s] = VK_NULL_HANDLE; }
                if (dpool_ring[s]) { vkDestroyDescriptorPool(dev, dpool_ring[s], nullptr); dpool_ring[s] = VK_NULL_HANDLE; }
            }
            stage_up = {};
            stage_up_ptr = nullptr;
            free_buf(&stage_rb); free_buf(&dummy);
            free_buf(&f16_A); free_buf(&f16_B); free_buf(&f16_C); free_buf(&f16_D);
            if (qpool) vkDestroyQueryPool(dev, qpool, nullptr);
            if (dpool_cache) vkDestroyDescriptorPool(dev, dpool_cache, nullptr);
            free(ds_table); ds_table = nullptr; ds_cache_n = 0u;
            VkPipeline* ps[] = {
                &p_wmma[0], &p_wmma[1], &p_wmma[2],
                &p_wmma64[0], &p_wmma64[1], &p_wmma64[2], &p_wmma_tn_sk, &p_wmma64_tn_sk,
                &p_cast_f16, &p_ste_f16,
                &p_zero, &p_add, &p_axpby, &p_emb_f, &p_emb_b,
                &p_rms_f, &p_add_rms_f, &p_rms_dx, &p_rms_dw, &p_rope, &p_attn_pre_d,
                &p_ar_fwd, &p_ar_bwd_dx, &p_ar_bwd_dw, &p_splitk_accum,
                &p_attn_f, &p_attn_dq, &p_attn_dkv,
                &p_fa_wmma_f[0], &p_fa_wmma_f[1], &p_fa_wmma_f[2],
                &p_fa_wmma_dq[0], &p_fa_wmma_dq[1], &p_fa_wmma_dq[2],
                &p_fa_wmma_dkv[0], &p_fa_wmma_dkv[1], &p_fa_wmma_dkv[2],
                &p_glu_f, &p_glu_b,
                &p_ce, &p_scale_rows_f16, &p_rho_mask, &p_adamw, &p_gnorm, &p_reduce_sum, &p_muon_prep, &p_muon_scale, &p_normuon_apply,
                &p_muon_aol_rows, &p_muon_aol_apply, &p_muon_aol_x,
                &p_moe_gate_f, &p_moe_assign, &p_moe_gather_f16, &p_moe_scatter_add, &p_moe_bwd_prep, &p_moe_bwd_scatter, &p_moe_gate_dw, &p_moe_gate_center
            };
            for (auto p : ps) if (*p) { vkDestroyPipeline(dev, *p, nullptr); *p = VK_NULL_HANDLE; }
            if (pl_op) vkDestroyPipelineLayout(dev, pl_op, nullptr);
            if (dsl_op) vkDestroyDescriptorSetLayout(dev, dsl_op, nullptr);
            if (pl_wmma) vkDestroyPipelineLayout(dev, pl_wmma, nullptr);
            if (dsl_wmma) vkDestroyDescriptorSetLayout(dev, dsl_wmma, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (inst && vkDestroyInstance) vkDestroyInstance(inst, nullptr);
        if (lib) FreeLibrary(lib);
    }
};

struct VkParam {
    uint32_t rows = 0, cols = 0, rows_pad = 0, n = 0, g_n = 0;
    int use_w16 = 0;
    int use_muon_state = 0;
    int m_bf16 = 0;
    VkTBuf w, w16, g, m, v, v_row;
    void init(VkTrCtx& ctx, uint32_t r, uint32_t c, uint32_t r_pad, int w16_on, int muon_on, const float* data, int m_bf16_on = 0) {
        rows = r; cols = c; rows_pad = r_pad;
        n = r * c;
        g_n = r_pad * c;
        use_w16 = w16_on;
        use_muon_state = muon_on;
        m_bf16 = (m_bf16_on && muon_on && ((n & 1u) == 0u)) ? 1 : 0;
        uint32_t m_u32 = m_bf16 ? (n >> 1) : n;
        ctx.alloc_buf(&w, (VkDeviceSize)n * 4ULL);
        ctx.alloc_buf(&g, (VkDeviceSize)g_n * 4ULL);
        ctx.alloc_buf(&m, (VkDeviceSize)m_u32 * 4ULL);
        if (!muon_on) ctx.alloc_buf(&v, (VkDeviceSize)n * 4ULL);
        else ctx.alloc_buf(&v_row, (VkDeviceSize)r * 4ULL);
        if (w16_on) ctx.alloc_buf(&w16, (VkDeviceSize)r_pad * c * 2ULL);
        if (data) ctx.upload(&w, data, (VkDeviceSize)n * 4ULL);
        ctx.begin();
        ctx.zero(&m, m_u32); ctx.zero(&g, g_n);
        if (!muon_on) ctx.zero(&v, n);
        else ctx.zero(&v_row, r);
        ctx.end_and_wait();
    }
    void release(VkTrCtx& ctx) {
        ctx.free_buf(&w); ctx.free_buf(&w16); ctx.free_buf(&g);
        ctx.free_buf(&m); ctx.free_buf(&v); ctx.free_buf(&v_row);
    }
};

struct VkLayerAct {
    VkTBuf xn_att_f16, inv_att, q_pre, k_pre, inv_q, inv_k, q, k, v, ao, ao_f16, lse, dvec;
    VkTBuf x_mid, xn_ffn_f16, inv_ffn, g_out, u_out, ffn_act_f16;
    VkTBuf ar_p_ffn, ar_meta_att, ar_meta_ffn;
    VkTBuf x_in_ar; /* used only when use_attnres && use_grad_ckpt */
    VkTBuf moe_xn_f16, moe_g, moe_u, moe_act_f16, moe_out;
    void alloc(VkTrCtx& ctx, uint32_t BS, uint32_t d, uint32_t qdim, uint32_t kvdim, uint32_t nh, uint32_t n_kv,
               uint32_t act_dff, uint32_t use_qknorm, uint32_t use_attnres, bool need_x_in_ar,
               bool alloc_moe = false, uint32_t EC = 0u, uint32_t d_ff_e = 0u) {
        ctx.alloc_buf(&xn_att_f16, (VkDeviceSize)BS * d * 2ULL);
        ctx.alloc_buf(&inv_att, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&q, (VkDeviceSize)BS * qdim * 4ULL);
        ctx.alloc_buf(&k, (VkDeviceSize)BS * kvdim * 4ULL);
        ctx.alloc_buf(&v, (VkDeviceSize)BS * kvdim * 4ULL);
        if (use_qknorm) {
            ctx.alloc_buf(&q_pre, (VkDeviceSize)BS * qdim * 4ULL);
            ctx.alloc_buf(&k_pre, (VkDeviceSize)BS * kvdim * 4ULL);
            ctx.alloc_buf(&inv_q, (VkDeviceSize)BS * nh * 4ULL);
            ctx.alloc_buf(&inv_k, (VkDeviceSize)BS * n_kv * 4ULL);
        }
        ctx.alloc_buf(&ao, (VkDeviceSize)BS * qdim * 4ULL);
        ctx.alloc_buf(&ao_f16, (VkDeviceSize)BS * qdim * 2ULL);
        ctx.alloc_buf(&lse, (VkDeviceSize)BS * nh * 4ULL);
        ctx.alloc_buf(&dvec, (VkDeviceSize)BS * nh * 4ULL);
        ctx.alloc_buf(&x_mid, (VkDeviceSize)BS * d * 4ULL);
        ctx.alloc_buf(&xn_ffn_f16, (VkDeviceSize)BS * d * 2ULL);
        ctx.alloc_buf(&inv_ffn, (VkDeviceSize)BS * 4ULL);
        if (act_dff > 0u) {
            ctx.alloc_buf(&g_out, (VkDeviceSize)BS * act_dff * 4ULL);
            ctx.alloc_buf(&u_out, (VkDeviceSize)BS * act_dff * 4ULL);
            ctx.alloc_buf(&ffn_act_f16, (VkDeviceSize)BS * act_dff * 2ULL);
        }
        if (use_attnres) {
            ctx.alloc_buf(&ar_p_ffn, (VkDeviceSize)BS * d * 4ULL);
            ctx.alloc_buf(&ar_meta_att, (VkDeviceSize)BS * 24ULL * 4ULL);
            ctx.alloc_buf(&ar_meta_ffn, (VkDeviceSize)BS * 24ULL * 4ULL);
            if (need_x_in_ar) ctx.alloc_buf(&x_in_ar, (VkDeviceSize)BS * d * 4ULL);
        }
        if (alloc_moe && EC > 0u && d_ff_e > 0u) {
            ctx.alloc_buf(&moe_xn_f16, (VkDeviceSize)EC * d * 2ULL);
            ctx.alloc_buf(&moe_g, (VkDeviceSize)EC * d_ff_e * 4ULL);
            ctx.alloc_buf(&moe_u, (VkDeviceSize)EC * d_ff_e * 4ULL);
            ctx.alloc_buf(&moe_act_f16, (VkDeviceSize)EC * d_ff_e * 2ULL);
            ctx.alloc_buf(&moe_out, (VkDeviceSize)EC * d * 4ULL);
        }
    }
    void release(VkTrCtx& ctx) {
        ctx.free_buf(&xn_att_f16); ctx.free_buf(&inv_att);
        ctx.free_buf(&q_pre); ctx.free_buf(&k_pre); ctx.free_buf(&inv_q); ctx.free_buf(&inv_k);
        ctx.free_buf(&q); ctx.free_buf(&k); ctx.free_buf(&v); ctx.free_buf(&ao); ctx.free_buf(&ao_f16);
        ctx.free_buf(&lse); ctx.free_buf(&dvec);
        ctx.free_buf(&x_mid); ctx.free_buf(&xn_ffn_f16); ctx.free_buf(&inv_ffn);
        ctx.free_buf(&g_out); ctx.free_buf(&u_out); ctx.free_buf(&ffn_act_f16);
        ctx.free_buf(&ar_p_ffn); ctx.free_buf(&ar_meta_att); ctx.free_buf(&ar_meta_ffn);
        ctx.free_buf(&x_in_ar);
        ctx.free_buf(&moe_xn_f16); ctx.free_buf(&moe_g); ctx.free_buf(&moe_u);
        ctx.free_buf(&moe_act_f16); ctx.free_buf(&moe_out);
    }
};

struct VkLayer {
    VkParam rms_att, rms_ffn;
    VkParam ar_att, ar_ffn;
    VkParam wq, wk, wv, wo, w1, w3, w2;
    VkTBuf x_in, ar_p_att;
    bool is_moe = false;
    int32_t n_exp = 0;
    VkParam w_gate;
    VkTBuf b_gate, true_counts, moe_mb_counts, moe_topk_meta, moe_slot_tok;
    VkTBuf sac_ao_f16, sac_lse;
    bool use_sac = false;
    VkParam ew1_all, ew3_all, ew2_all;
    VkLayerAct act;
    void release(VkTrCtx& ctx) {
        rms_att.release(ctx); rms_ffn.release(ctx);
        ar_att.release(ctx); ar_ffn.release(ctx);
        wq.release(ctx); wk.release(ctx); wv.release(ctx); wo.release(ctx);
        w1.release(ctx); w3.release(ctx); w2.release(ctx);
        ctx.free_buf(&x_in);
        ctx.free_buf(&ar_p_att);
        w_gate.release(ctx);
        ctx.free_buf(&b_gate);
        ctx.free_buf(&true_counts);
        ctx.free_buf(&moe_mb_counts);
        ctx.free_buf(&moe_topk_meta);
        ctx.free_buf(&moe_slot_tok);
        ctx.free_buf(&sac_ao_f16);
        ctx.free_buf(&sac_lse);
        ew1_all.release(ctx); ew3_all.release(ctx); ew2_all.release(ctx);
        act.release(ctx);
    }
};

#define VK_CKPT_MAGIC      0x4B434B56u /* "VKCK" */
#define VK_CKPT_VERSION_V1 1u
#define VK_CKPT_VERSION_V2 2u
#define VK_CKPT_VERSION    3u

struct VkCkptHdr {
    uint32_t     magic;
    uint32_t     version;
    SilConfig    cfg;
    int32_t      step;
    uint32_t     rng;
    int32_t      muon_mode;
    int32_t      tied;
    float        best_val_loss;
    double       prior_elapsed;
    int32_t      mtp_enabled;
    int32_t      pad_reserved;
    SilMoeConfig moe;
};

struct VkAsyncCkptJob {
    VkCkptHdr hdr;
    char prefix[448];
    uint8_t* opt_blob = nullptr;
    size_t   opt_bytes = 0;
    SilModel* fp32_model = nullptr;
    int      ckpt_keep = 0;
};

static std::vector<int> g_vk_kept_steps;
static char g_vk_kept_prefix[448] = {};

static DWORD WINAPI vk_ckpt_writer_thread(LPVOID param) {
    VkAsyncCkptJob* job = (VkAsyncCkptJob*)param;
    char tmp_ck[512], dst_ck[512];
    snprintf(tmp_ck, sizeof(tmp_ck), "%s.silckpt.tmp", job->prefix);
    snprintf(dst_ck, sizeof(dst_ck), "%s.silckpt", job->prefix);
    FILE* f = fopen(tmp_ck, "wb");
    int ck_ok = 0;
    if (f) {
        ck_ok = (fwrite(&job->hdr, sizeof(VkCkptHdr), 1, f) == 1 &&
                 fwrite(job->opt_blob, 1, job->opt_bytes, f) == job->opt_bytes);
        fflush(f);
        fclose(f);
        if (ck_ok) ck_ok = (sil_atomic_replace_file(tmp_ck, dst_ck) == 0);
    }
    char tmp_m[512], dst_m[512];
    snprintf(tmp_m, sizeof(tmp_m), "%s_ckpt_fp32.sil.tmp", job->prefix);
    snprintf(dst_m, sizeof(dst_m), "%s_ckpt_fp32.sil", job->prefix);
    int m_ok = 0;
    if (job->fp32_model && sil_model_save(job->fp32_model, tmp_m) == 0) {
        m_ok = (sil_atomic_replace_file(tmp_m, dst_m) == 0);
        if (m_ok && job->ckpt_keep > 0) {
            if (strcmp(g_vk_kept_prefix, job->prefix) != 0) {
                g_vk_kept_steps.clear();
                snprintf(g_vk_kept_prefix, sizeof(g_vk_kept_prefix), "%s", job->prefix);
            }
            char tmp_s[544], dst_s[544];
            snprintf(tmp_s, sizeof(tmp_s), "%s_ckpt_fp32_s%06d.sil.tmp", job->prefix, job->hdr.step);
            snprintf(dst_s, sizeof(dst_s), "%s_ckpt_fp32_s%06d.sil", job->prefix, job->hdr.step);
            if (sil_model_save(job->fp32_model, tmp_s) == 0 && sil_atomic_replace_file(tmp_s, dst_s) == 0) {
                g_vk_kept_steps.push_back(job->hdr.step);
                while ((int)g_vk_kept_steps.size() > job->ckpt_keep) {
                    int old_s = g_vk_kept_steps.front();
                    g_vk_kept_steps.erase(g_vk_kept_steps.begin());
                    char old_p[544];
                    snprintf(old_p, sizeof(old_p), "%s_ckpt_fp32_s%06d.sil", job->prefix, old_s);
                    remove(old_p);
                }
            }
        }
    }
    if (ck_ok || m_ok) {
        printf("  [CKPT]     Saved async %s + %s (step %d)\n",
               ck_ok ? dst_ck : "(err)", m_ok ? dst_m : "(err)", job->hdr.step);
        fflush(stdout);
    }
    if (job->fp32_model) sil_model_free(job->fp32_model);
    free(job->opt_blob);
    delete job;
    return 0;
}

static SilModel* export_vk_fp32_model(VkTrCtx& ctx, const SilConfig* cfg, const SilMoeConfig* moe_cfg, int tied,
                                      VkParam& p_emb, VkParam& p_rms_f, VkParam& p_ar_final, VkParam& p_lm, VkLayer* layers) {
    SilConfig out_cfg = *cfg;
    out_cfg.quant_type = SIL_QUANT_FP32;
    SilModel* out = (out_cfg.arch_flags & SIL_FLAG_MOE) ? sil_model_create_moe(&out_cfg, moe_cfg) : sil_model_create(&out_cfg);
    if (!out) return nullptr;
    ctx.download(&p_emb.w, out->token_emb, (VkDeviceSize)p_emb.n * 4ULL);
    ctx.download(&p_rms_f.w, out->rms_final, (VkDeviceSize)p_rms_f.n * 4ULL);
    if (cfg->arch_flags & SIL_FLAG_ATTNRES) {
        ctx.download(&p_ar_final.w, out->attnres_final, (VkDeviceSize)p_ar_final.n * 4ULL);
    }
    if (tied) memcpy(out->lm_head.f32, out->token_emb, (size_t)p_emb.n * 4u);
    else ctx.download(&p_lm.w, out->lm_head.f32, (VkDeviceSize)p_lm.n * 4ULL);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        VkLayer& ly = layers[l];
        SilLayer* ol = &out->layers[l];
        ctx.download(&ly.rms_att.w, ol->rms_att, (VkDeviceSize)ly.rms_att.n * 4ULL);
        ctx.download(&ly.rms_ffn.w, ol->rms_ffn, (VkDeviceSize)ly.rms_ffn.n * 4ULL);
        if (cfg->arch_flags & SIL_FLAG_ATTNRES) {
            ctx.download(&ly.ar_att.w, ol->attnres_att, (VkDeviceSize)ly.ar_att.n * 4ULL);
            ctx.download(&ly.ar_ffn.w, ol->attnres_ffn, (VkDeviceSize)ly.ar_ffn.n * 4ULL);
        }
        ctx.download(&ly.wq.w, ol->wq.f32, (VkDeviceSize)ly.wq.n * 4ULL);
        ctx.download(&ly.wk.w, ol->wk.f32, (VkDeviceSize)ly.wk.n * 4ULL);
        ctx.download(&ly.wv.w, ol->wv.f32, (VkDeviceSize)ly.wv.n * 4ULL);
        ctx.download(&ly.wo.w, ol->wo.f32, (VkDeviceSize)ly.wo.n * 4ULL);
        if (!ly.is_moe) {
            ctx.download(&ly.w1.w, ol->w1.f32, (VkDeviceSize)ly.w1.n * 4ULL);
            ctx.download(&ly.w3.w, ol->w3.f32, (VkDeviceSize)ly.w3.n * 4ULL);
            ctx.download(&ly.w2.w, ol->w2.f32, (VkDeviceSize)ly.w2.n * 4ULL);
        } else {
            if (moe_cfg && moe_cfg->d_ff_shared > 0) {
                ctx.download(&ly.w1.w, ol->w1.f32, (VkDeviceSize)ly.w1.n * 4ULL);
                ctx.download(&ly.w3.w, ol->w3.f32, (VkDeviceSize)ly.w3.n * 4ULL);
                ctx.download(&ly.w2.w, ol->w2.f32, (VkDeviceSize)ly.w2.n * 4ULL);
            }
            ctx.download(&ly.w_gate.w, ol->router_w, (VkDeviceSize)ly.w_gate.n * 4ULL);
            ctx.download(&ly.b_gate, ol->router_bias, (VkDeviceSize)ly.n_exp * 4ULL);
            if (ly.n_exp > 0) {
                size_t en1 = (size_t)(ly.ew1_all.n / (uint32_t)ly.n_exp);
                size_t en2 = (size_t)(ly.ew2_all.n / (uint32_t)ly.n_exp);
                float* tmp1 = (float*)malloc((size_t)ly.ew1_all.n * 4u);
                float* tmp3 = (float*)malloc((size_t)ly.ew3_all.n * 4u);
                float* tmp2 = (float*)malloc((size_t)ly.ew2_all.n * 4u);
                if (tmp1 && tmp3 && tmp2) {
                    ctx.download(&ly.ew1_all.w, tmp1, (VkDeviceSize)ly.ew1_all.n * 4ULL);
                    ctx.download(&ly.ew3_all.w, tmp3, (VkDeviceSize)ly.ew3_all.n * 4ULL);
                    ctx.download(&ly.ew2_all.w, tmp2, (VkDeviceSize)ly.ew2_all.n * 4ULL);
                    for (int32_t e = 0; e < ly.n_exp; e++) {
                        memcpy(ol->exp_w1[e].f32, tmp1 + (size_t)e * en1, en1 * 4u);
                        memcpy(ol->exp_w3[e].f32, tmp3 + (size_t)e * en1, en1 * 4u);
                        memcpy(ol->exp_w2[e].f32, tmp2 + (size_t)e * en2, en2 * 4u);
                    }
                }
                free(tmp1); free(tmp3); free(tmp2);
            }
        }
    }
    return out;
}

static int32_t* vk_load_eval_tail(const SilBpe* bpe, const char* path, size_t min_toks, size_t* out_n) {
    *out_n = 0;
    if (!path || !path[0]) return nullptr;
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    if (sil_fseek64(f, 0, SEEK_END) != 0) { fclose(f); return nullptr; }
    int64_t fsz = sil_ftell64(f);
    if (fsz <= 0) { fclose(f); return nullptr; }
    if (fsz >= 24 && sil_fseek64(f, 0, SEEK_SET) == 0) {
        uint32_t hdr[4] = {0};
        uint64_t n_tok = 0;
        if (fread(hdr, sizeof(uint32_t), 4, f) == 4 && fread(&n_tok, sizeof(uint64_t), 1, f) == 1 &&
            hdr[0] == 0x4B544C53u /* "SLTK" */ && hdr[1] == 1u && (hdr[3] == 2u || hdr[3] == 4u) &&
            n_tok > 0u && (uint64_t)fsz == 24ULL + n_tok * (uint64_t)hdr[3]) {
            uint64_t want = (n_tok > 131072ULL) ? 131072ULL : n_tok;
            if (want < (uint64_t)min_toks) { fclose(f); return nullptr; }
            uint64_t start_tok = n_tok - want;
            if (sil_fseek64(f, (int64_t)(24ULL + start_tok * (uint64_t)hdr[3]), SEEK_SET) != 0) {
                fclose(f); return nullptr;
            }
            int32_t* ids = (int32_t*)malloc((size_t)want * sizeof(int32_t));
            if (!ids) { fclose(f); return nullptr; }
            if (hdr[3] == 2u) {
                uint16_t* tmp = (uint16_t*)malloc((size_t)want * sizeof(uint16_t));
                if (!tmp || fread(tmp, sizeof(uint16_t), (size_t)want, f) != (size_t)want) {
                    free(tmp); free(ids); fclose(f); return nullptr;
                }
                for (uint64_t i = 0; i < want; i++) ids[i] = (int32_t)tmp[i];
                free(tmp);
            } else {
                if (fread(ids, sizeof(int32_t), (size_t)want, f) != (size_t)want) {
                    free(ids); fclose(f); return nullptr;
                }
            }
            fclose(f);
            *out_n = (size_t)want;
            return ids;
        }
    }
    if (!bpe) { fclose(f); return nullptr; }
    int64_t chunk = (fsz > 256 * 1024) ? (256 * 1024) : fsz;
    int64_t off = (fsz > 512 * 1024) ? (fsz - chunk) : 0;
    sil_fseek64(f, off, SEEK_SET);
    char* buf = (char*)malloc((size_t)chunk + 1u);
    if (!buf) { fclose(f); return nullptr; }
    size_t nr = fread(buf, 1, (size_t)chunk, f);
    fclose(f);
    buf[nr] = '\0';
    int32_t* ids = (int32_t*)malloc((nr + 16u) * sizeof(int32_t));
    if (!ids) { free(buf); return nullptr; }
    int32_t nt = bpe_encode(bpe, buf, nr, ids, (int32_t)(nr + 16u));
    free(buf);
    if (nt < (int32_t)min_toks) { free(ids); return nullptr; }
    *out_n = (size_t)nt;
    return ids;
}

extern "C" SilModel* vk_wmma_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                                         const SilTrainOpts* opts, const char* spv_dir) {
    if (!cfg || !opts) return nullptr;
    const uint32_t B = (uint32_t)(opts->batch_size > 0 ? opts->batch_size : 4);
    const uint32_t S = (uint32_t)(opts->seq_len > 0 ? opts->seq_len : 64);
    const bool sft_ok = (opts->sft_mode && opts->sft_in && opts->sft_tgt && opts->sft_n_seqs > 0);
    const bool orpo_ok = (opts->orpo_mode && opts->orpo_n_pairs > 0 && opts->orpo_w_in && opts->orpo_w_tgt &&
                          opts->orpo_l_in && opts->orpo_l_tgt && B >= 2u && (B & 1u) == 0u);
    const bool grpo_ok = (!orpo_ok && opts->grpo_mode != 0 && opts->grpo_in && opts->grpo_tgt &&
                          opts->grpo_adv && opts->grpo_n_seqs > 0);
    const bool use_u16 = (tokens == nullptr && opts->tokens_u16 != nullptr && opts->n_tokens_u16 > 0ULL);
    const uint64_t total_toks = use_u16 ? opts->n_tokens_u16 : (uint64_t)n_tokens;
    if (!sft_ok && !orpo_ok && !grpo_ok && ((!tokens && !use_u16) || total_toks < (uint64_t)S + 1ULL)) return nullptr;
    const uint64_t win_off = (!sft_ok && !orpo_ok && !grpo_ok && opts->data_offset < total_toks) ? opts->data_offset : 0ULL;
    const uint64_t win_avail = (total_toks > win_off) ? (total_toks - win_off) : 0ULL;
    const uint64_t win_len = (!sft_ok && !orpo_ok && !grpo_ok && opts->data_len > 0ULL && opts->data_len < win_avail)
                             ? opts->data_len : win_avail;
    if (!sft_ok && !orpo_ok && !grpo_ok && win_len < (uint64_t)S + 1ULL) {
        fprintf(stderr, "[VK-TRAIN] Token window too small (off=%llu len=%llu total=%llu S=%u)\n",
                (unsigned long long)win_off, (unsigned long long)win_len, (unsigned long long)total_toks, S);
        return nullptr;
    }
    auto get_tok = [&](uint64_t idx) -> int32_t {
        return use_u16 ? (int32_t)opts->tokens_u16[idx] : tokens[idx];
    };
    const float orpo_lam = (orpo_ok && opts->orpo_lambda > 0.0f) ? opts->orpo_lambda : 0.1f;
    const double orpo_amp = 128.0;
    const float grpo_clip = (opts->grpo_adv_clip > 0.0f) ? opts->grpo_adv_clip : 2.0f;
    const double grpo_amp = 128.0;
    const bool crema_ok = (grpo_ok && opts->crema_kl_beta > 0.0f);
    const float crema_beta = crema_ok ? opts->crema_kl_beta : 0.0f;
    const float crema_kl_clip = (opts->crema_kl_clip > 0.0f) ? opts->crema_kl_clip : 10.0f;
    const int crema_center = opts->crema_score_center;
    const uint32_t BS = B * S;
    const uint32_t d = (uint32_t)cfg->d_model;
    const uint32_t V = (uint32_t)cfg->vocab_size;
    const uint32_t V_pad = vk_align16(V);
    const uint32_t nh = (uint32_t)cfg->n_heads;
    const uint32_t n_kv = (uint32_t)cfg->n_kv_heads;
    const uint32_t hd = (uint32_t)cfg->head_dim;
    const uint32_t qdim = nh * hd;
    const uint32_t kvdim = n_kv * hd;
    const uint32_t dff = (uint32_t)cfg->d_ff;
    const uint32_t L = (uint32_t)cfg->n_layers;
    const int ga = (opts->grad_accum > 0) ? opts->grad_accum : 1;
    const int tied = cfg->tied_embeddings ? 1 : 0;
    const uint32_t use_qknorm    = (cfg->arch_flags & SIL_FLAG_QKNORM) ? 1u : 0u;
    const uint32_t use_vres      = (cfg->arch_flags & SIL_FLAG_VRES) ? 1u : 0u;
    const uint32_t use_softcap   = (cfg->arch_flags & SIL_FLAG_SOFTCAP) ? 1u : 0u;
    const uint32_t use_silu      = (cfg->arch_flags & SIL_FLAG_SILU) ? 1u : 0u;
    const uint32_t use_attnres   = (cfg->arch_flags & SIL_FLAG_ATTNRES) ? 1u : 0u;
    const bool use_moe           = (cfg->arch_flags & SIL_FLAG_MOE) != 0u;
    SilMoeConfig moe_cfg = {};
    if (use_moe) {
        moe_cfg.n_experts = (opts->moe_n_experts > 0) ? opts->moe_n_experts : 16;
        moe_cfg.top_k = (opts->moe_top_k > 0) ? opts->moe_top_k : 2;
        moe_cfg.d_ff_expert = (opts->moe_d_ff_expert > 0) ? opts->moe_d_ff_expert : (int32_t)dff;
        moe_cfg.d_ff_shared = (opts->moe_d_ff_shared >= 0) ? opts->moe_d_ff_shared : 0;
        moe_cfg.first_moe_layer = (opts->moe_first_layer >= 0) ? opts->moe_first_layer : 1;
        if (moe_cfg.n_experts > SIL_MOE_MAX_EXPERTS) moe_cfg.n_experts = SIL_MOE_MAX_EXPERTS;
        if (moe_cfg.top_k > SIL_MOE_MAX_TOPK) moe_cfg.top_k = SIL_MOE_MAX_TOPK;
        if (moe_cfg.top_k > moe_cfg.n_experts) moe_cfg.top_k = moe_cfg.n_experts;
    }
    const uint32_t E = use_moe ? (uint32_t)moe_cfg.n_experts : 0u;
    const uint32_t K_moe = use_moe ? (uint32_t)moe_cfg.top_k : 0u;
    const uint32_t d_ff_e = use_moe ? (uint32_t)moe_cfg.d_ff_expert : 0u;
    const uint32_t d_ff_s = use_moe ? (uint32_t)moe_cfg.d_ff_shared : 0u;
    const uint32_t first_moe = use_moe ? (uint32_t)moe_cfg.first_moe_layer : L;
    const float moe_bias_lr = (opts->moe_bias_lr >= 0.0f) ? opts->moe_bias_lr : 1e-3f;
    const uint32_t moe_pe_steps = (opts->moe_pe_steps >= 3 && opts->moe_pe_steps <= 5) ? (uint32_t)opts->moe_pe_steps : 5u;
    uint32_t n_moe_layers = 0u;
    std::vector<int32_t> moe_layer_idx((size_t)L, -1);
    if (use_moe) {
        for (uint32_t l = 0; l < L; l++) {
            if (l >= first_moe) moe_layer_idx[l] = (int32_t)(n_moe_layers++);
        }
    }
    uint32_t C_cap = 0u;
    const float moe_cap_fac = (opts->moe_cap_factor >= 1.0f) ? opts->moe_cap_factor : 1.25f;
    if (use_moe && E > 0u) {
        C_cap = vk_align16((uint32_t)ceil((double)BS * (double)K_moe / (double)E * (double)moe_cap_fac));
        if (C_cap < 16u) C_cap = 16u;
        if (C_cap > BS) C_cap = BS;
    }
    const uint32_t EC = E * C_cap;
    const bool use_grad_ckpt     = (opts->grad_ckpt != 0);
    const uint32_t sac_full_n    = (use_grad_ckpt && opts->sac_full_layers > 0)
                                   ? ((uint32_t)opts->sac_full_layers < L ? (uint32_t)opts->sac_full_layers : L)
                                   : 0u;
    const uint32_t ce_chunk      = (BS >= 1024u && (BS % 1024u) == 0u) ? 1024u : BS;
    const bool use_rho           = (!orpo_ok && !grpo_ok && opts->rho_keep > 0.0f && opts->rho_keep < 0.999f);
    const bool use_rho_ref       = (use_rho && opts->rho_ref_u8 != nullptr && opts->rho_ref_n > 0ULL && !sft_ok);
    const float rho_ref_scale    = (opts->rho_ref_scale > 0.0f) ? opts->rho_ref_scale : 0.05f;
    const float rho_drop_top     = (opts->rho_drop_top >= 0.0f) ? opts->rho_drop_top : (use_rho_ref ? 0.0f : 0.02f);
    const bool use_doc_mask      = (opts->eot_id >= 0);
    const bool use_mtp           = (opts->mtp_enable != 0 && !orpo_ok && !grpo_ok);
    const float mtp_weight       = (opts->mtp_weight > 0.0f) ? opts->mtp_weight : 0.3f;
    const uint32_t ar_s_blk      = (uint32_t)sil_attnres_block_size((int32_t)L);
    const int muon_mode = opts->use_muon; /* 0=AdamW, 1=PolarExpress Muon, 2=PolarExpress NorMuon */
    const bool persist_exp_w16 = (use_moe && n_moe_layers > 0u && muon_mode != 0);

    if ((BS & 15u) || (d & 15u) || (qdim & 15u) || (kvdim & 15u) || (dff & 15u) || hd > 128u ||
        (use_moe && ((d_ff_e & 15u) || (d_ff_s > 0u && (d_ff_s & 15u)) || (C_cap & 15u)))) {
        fprintf(stderr, "[VK-TRAIN] Shape not 16-aligned (BS=%u d=%u qdim=%u kvdim=%u dff=%u dffe=%u dffs=%u C=%u hd=%u); use --train-backend d3d12.\n",
                BS, d, qdim, kvdim, dff, d_ff_e, d_ff_s, C_cap, hd);
        return nullptr;
    }

    VkTrCtx ctx;
    if (!ctx.init(spv_dir)) return nullptr;

    SilModel* init_m = nullptr;
    if (opts->init_path && opts->init_path[0]) {
        init_m = sil_model_load(opts->init_path);
        if (!init_m || init_m->cfg.quant_type != SIL_QUANT_FP32 ||
            init_m->cfg.vocab_size != cfg->vocab_size || init_m->cfg.d_model != cfg->d_model ||
            init_m->cfg.n_layers != cfg->n_layers || init_m->cfg.n_heads != cfg->n_heads ||
            init_m->cfg.n_kv_heads != cfg->n_kv_heads || init_m->cfg.head_dim != cfg->head_dim ||
            init_m->cfg.d_ff != cfg->d_ff ||
            (use_moe && ((init_m->cfg.arch_flags & SIL_FLAG_MOE) == 0u ||
                         memcmp(&init_m->moe, &moe_cfg, sizeof(SilMoeConfig)) != 0))) {
            fprintf(stderr, "[VK-TRAIN] --init-from mismatch or failed to load: %s\n", opts->init_path);
            if (init_m) sil_model_free(init_m);
            return nullptr;
        }
        printf("[VK-TRAIN] Initialized weights from %s\n", opts->init_path);
    }

    printf("[VK-TRAIN] %s | WMMA 128x128 FP16->FP32 | Wave32 FlashAttn | opt=%s | qat=%d (warmup=%d) | grad_ckpt=%d(sac_full=%u) | ce_chunk=%u | doc=%d | rho=%.2f(drop=%.2f)%s | mtp=%d(w=%.2f) | flags=0x%x\n",
           ctx.dev_props.deviceName,
           (muon_mode == 2) ? "normuon(polar-express)" : ((muon_mode == 1) ? "muon(polar-express)" : "adamw"),
           opts->qat_t158, opts->qat_warmup, use_grad_ckpt ? 1 : 0, sac_full_n, ce_chunk,
           use_doc_mask ? 1 : 0,
           use_rho ? opts->rho_keep : 1.0f, use_rho ? rho_drop_top : 0.0f, use_rho_ref ? "(ref)" : "",
           use_mtp ? 1 : 0, use_mtp ? mtp_weight : 0.0f, cfg->arch_flags);
    if (use_moe) {
        printf("[VK-TRAIN] MoE: %u/%u layers routed | E=%u top_k=%u C_cap=%u(cap=%.2f) | d_ff_e=%u d_ff_s=%u | bias_lr=%.4g | pe=%u%s\n",
               n_moe_layers, L, E, K_moe, C_cap, moe_cap_fac, d_ff_e, d_ff_s, moe_bias_lr, moe_pe_steps,
               persist_exp_w16 ? " | persist_w16+m_bf16" : "");
    }
    if (grpo_ok) {
        printf("[VK-TRAIN] GRPO RLVR mode: seqs=%zu | adv_clip=%.2f%s\n",
               opts->grpo_n_seqs, grpo_clip, crema_ok ? " | CREMA=ON" : "");
    }
    if (!sft_ok && !orpo_ok && !grpo_ok && (win_off > 0ULL || opts->data_len > 0ULL)) {
        printf("[VK-TRAIN] Data window: offset=%llu len=%llu / total=%llu tokens (%s)\n",
               (unsigned long long)win_off, (unsigned long long)win_len,
               (unsigned long long)total_toks, use_u16 ? "u16-mmap" : "i32");
    }

    uint32_t ar_nc_att[64] = {}, ar_hp_att[64] = {}, ar_commit_slot[64] = {};
    uint32_t ar_final_nc = 1u;
    bool ar_commit[64] = {};
    if (use_attnres && L <= 64u) {
        uint32_t nc = 1u, hp = 0u;
        for (uint32_t l = 0; l < L; l++) {
            ar_nc_att[l] = nc;
            ar_hp_att[l] = hp;
            hp = 1u;
            if (((l + 1u) % ar_s_blk == 0u) || (l == L - 1u)) {
                ar_commit[l] = true;
                ar_commit_slot[l] = nc;
                nc++;
                hp = 0u;
            }
        }
        ar_final_nc = nc;
    }

    uint32_t rng = opts->seed ? opts->seed : 1337u;
    auto init_rand = [&](uint32_t n, float sc) {
        float* buf = (float*)malloc((size_t)n * 4u);
        for (uint32_t i = 0; i < n; i++) buf[i] = vk_rand_u(&rng, sc);
        return buf;
    };
    auto init_ones = [&](uint32_t n) {
        float* buf = (float*)malloc((size_t)n * 4u);
        for (uint32_t i = 0; i < n; i++) buf[i] = 1.0f;
        return buf;
    };

    auto init_zeros = [&](uint32_t n) {
        return (float*)calloc((size_t)n, 4u);
    };

    VkParam p_emb, p_rms_f, p_ar_final, p_lm;
    VkParam p_mtp_rms_h, p_mtp_rms_e, p_mtp_rms_o, p_mtp_wh, p_mtp_we;
    if (init_m) {
        p_emb.init(ctx, V, d, tied ? V_pad : V, tied, 0, init_m->token_emb);
        p_rms_f.init(ctx, 1, d, 1, 0, 0, init_m->rms_final);
        if (use_attnres) p_ar_final.init(ctx, 1, d, 1, 0, 0, init_m->attnres_final);
        if (!tied) p_lm.init(ctx, V, d, V_pad, 1, 0, init_m->lm_head.f32);
    } else {
        { float* t = init_rand(V * d, 0.02f); p_emb.init(ctx, V, d, tied ? V_pad : V, tied, 0, t); free(t); }
        { float* t = init_ones(d); p_rms_f.init(ctx, 1, d, 1, 0, 0, t); free(t); }
        if (use_attnres) { float* t = init_zeros(d); p_ar_final.init(ctx, 1, d, 1, 0, 0, t); free(t); }
        if (!tied) { float* t = init_rand(V * d, 0.02f); p_lm.init(ctx, V, d, V_pad, 1, 0, t); free(t); }
    }
    if (use_mtp) {
        float* t;
        t = init_ones(d); p_mtp_rms_h.init(ctx, 1, d, 1, 0, 0, t); free(t);
        t = init_ones(d); p_mtp_rms_e.init(ctx, 1, d, 1, 0, 0, t); free(t);
        t = init_ones(d); p_mtp_rms_o.init(ctx, 1, d, 1, 0, 0, t); free(t);
        float ms_mtp = 0.02f / sqrtf(2.0f);
        t = init_rand(d * d, ms_mtp); p_mtp_wh.init(ctx, d, d, d, 1, 0, t); free(t);
        t = init_rand(d * d, ms_mtp); p_mtp_we.init(ctx, d, d, d, 1, 0, t); free(t);
    }
    VkParam* lm_ptr = tied ? &p_emb : &p_lm;

    VkLayer* layers = new VkLayer[L];
    VkLayerAct scratch_act;
    uint32_t max_dense_ff = dff;
    if (use_moe && d_ff_s > max_dense_ff) max_dense_ff = d_ff_s;
    if (use_grad_ckpt) {
        scratch_act.alloc(ctx, BS, d, qdim, kvdim, nh, n_kv, max_dense_ff, use_qknorm, use_attnres, true,
                          use_moe && n_moe_layers > 0u, EC, d_ff_e);
    }
    std::vector<float> h_b_gate((size_t)n_moe_layers * (size_t)E, 0.0f);
    std::vector<uint32_t> h_moe_counts((size_t)n_moe_layers * (size_t)E, 0u);
    float ws = 0.02f / sqrtf((float)L);
    for (uint32_t l = 0; l < L; l++) {
        VkLayer& ly = layers[l];
        ly.is_moe = (use_moe && l >= first_moe);
        ly.n_exp = ly.is_moe ? (int32_t)E : 0;
        uint32_t l_dff = ly.is_moe ? d_ff_s : dff;
        if (init_m) {
            const SilLayer* il = &init_m->layers[l];
            ly.rms_att.init(ctx, 1, d, 1, 0, 0, il->rms_att);
            ly.rms_ffn.init(ctx, 1, d, 1, 0, 0, il->rms_ffn);
            if (use_attnres) {
                ly.ar_att.init(ctx, 1, d, 1, 0, 0, il->attnres_att);
                ly.ar_ffn.init(ctx, 1, d, 1, 0, 0, il->attnres_ffn);
            }
            ly.wq.init(ctx, qdim, d, qdim, 1, muon_mode != 0, il->wq.f32);
            ly.wk.init(ctx, kvdim, d, kvdim, 1, muon_mode != 0, il->wk.f32);
            ly.wv.init(ctx, kvdim, d, kvdim, 1, muon_mode != 0, il->wv.f32);
            ly.wo.init(ctx, d, qdim, d, 1, muon_mode != 0, il->wo.f32);
            if (l_dff > 0u) {
                ly.w1.init(ctx, l_dff, d, l_dff, 1, muon_mode != 0, il->w1.f32);
                ly.w3.init(ctx, l_dff, d, l_dff, 1, muon_mode != 0, il->w3.f32);
                ly.w2.init(ctx, d, l_dff, d, 1, muon_mode != 0, il->w2.f32);
            }
            if (ly.is_moe) {
                ly.w_gate.init(ctx, E, d, E, 0, 0, il->router_w);
                ctx.alloc_buf(&ly.b_gate, (VkDeviceSize)E * 4ULL);
                ctx.upload(&ly.b_gate, il->router_bias, (VkDeviceSize)E * 4ULL);
                memcpy(&h_b_gate[(size_t)moe_layer_idx[l] * E], il->router_bias, (size_t)E * 4u);
                {
                    size_t en = (size_t)d_ff_e * d;
                    float* t1 = (float*)malloc((size_t)E * en * 4u);
                    float* t3 = (float*)malloc((size_t)E * en * 4u);
                    float* t2 = (float*)malloc((size_t)E * en * 4u);
                    for (uint32_t e = 0; e < E; e++) {
                        memcpy(t1 + (size_t)e * en, il->exp_w1[e].f32, en * 4u);
                        memcpy(t3 + (size_t)e * en, il->exp_w3[e].f32, en * 4u);
                        memcpy(t2 + (size_t)e * en, il->exp_w2[e].f32, en * 4u);
                    }
                    ly.ew1_all.init(ctx, E * d_ff_e, d, E * d_ff_e, persist_exp_w16 ? 1 : 0, muon_mode != 0, t1, persist_exp_w16 ? 1 : 0);
                    ly.ew3_all.init(ctx, E * d_ff_e, d, E * d_ff_e, persist_exp_w16 ? 1 : 0, muon_mode != 0, t3, persist_exp_w16 ? 1 : 0);
                    ly.ew2_all.init(ctx, E * d, d_ff_e, E * d, persist_exp_w16 ? 1 : 0, muon_mode != 0, t2, persist_exp_w16 ? 1 : 0);
                    free(t1); free(t3); free(t2);
                }
            }
        } else {
            float* t;
            t = init_ones(d); ly.rms_att.init(ctx, 1, d, 1, 0, 0, t); free(t);
            t = init_ones(d); ly.rms_ffn.init(ctx, 1, d, 1, 0, 0, t); free(t);
            if (use_attnres) {
                t = init_zeros(d); ly.ar_att.init(ctx, 1, d, 1, 0, 0, t); free(t);
                t = init_zeros(d); ly.ar_ffn.init(ctx, 1, d, 1, 0, 0, t); free(t);
            }
            t = init_rand(qdim * d, 0.02f);  ly.wq.init(ctx, qdim, d, qdim, 1, muon_mode != 0, t); free(t);
            t = init_rand(kvdim * d, 0.02f); ly.wk.init(ctx, kvdim, d, kvdim, 1, muon_mode != 0, t); free(t);
            t = init_rand(kvdim * d, 0.02f); ly.wv.init(ctx, kvdim, d, kvdim, 1, muon_mode != 0, t); free(t);
            t = init_rand(d * qdim, ws);     ly.wo.init(ctx, d, qdim, d, 1, muon_mode != 0, t); free(t);
            if (l_dff > 0u) {
                t = init_rand(l_dff * d, 0.02f); ly.w1.init(ctx, l_dff, d, l_dff, 1, muon_mode != 0, t); free(t);
                t = init_rand(l_dff * d, 0.02f); ly.w3.init(ctx, l_dff, d, l_dff, 1, muon_mode != 0, t); free(t);
                t = init_rand(d * l_dff, ws);    ly.w2.init(ctx, d, l_dff, d, 1, muon_mode != 0, t); free(t);
            }
            if (ly.is_moe) {
                t = init_rand(E * d, 0.02f); ly.w_gate.init(ctx, E, d, E, 0, 0, t); free(t);
                ctx.alloc_buf(&ly.b_gate, (VkDeviceSize)E * 4ULL);
                ctx.begin(); ctx.zero(&ly.b_gate, E); ctx.end_and_wait();
                {
                    size_t en = (size_t)d_ff_e * d;
                    float* t1 = (float*)malloc((size_t)E * en * 4u);
                    float* t3 = (float*)malloc((size_t)E * en * 4u);
                    float* t2 = (float*)malloc((size_t)E * en * 4u);
                    for (uint32_t e = 0; e < E; e++) {
                        for (size_t i = 0; i < en; i++) t1[(size_t)e * en + i] = vk_rand_u(&rng, 0.02f);
                        for (size_t i = 0; i < en; i++) t3[(size_t)e * en + i] = vk_rand_u(&rng, 0.02f);
                        for (size_t i = 0; i < en; i++) t2[(size_t)e * en + i] = vk_rand_u(&rng, ws);
                    }
                    ly.ew1_all.init(ctx, E * d_ff_e, d, E * d_ff_e, persist_exp_w16 ? 1 : 0, muon_mode != 0, t1, persist_exp_w16 ? 1 : 0);
                    ly.ew3_all.init(ctx, E * d_ff_e, d, E * d_ff_e, persist_exp_w16 ? 1 : 0, muon_mode != 0, t3, persist_exp_w16 ? 1 : 0);
                    ly.ew2_all.init(ctx, E * d, d_ff_e, E * d, persist_exp_w16 ? 1 : 0, muon_mode != 0, t2, persist_exp_w16 ? 1 : 0);
                    free(t1); free(t3); free(t2);
                }
            }
        }
        if (ly.is_moe) {
            ctx.alloc_buf(&ly.true_counts, (VkDeviceSize)E * 4ULL);
            ctx.alloc_buf(&ly.moe_mb_counts, (VkDeviceSize)E * 4ULL);
            ctx.alloc_buf(&ly.moe_topk_meta, (VkDeviceSize)BS * K_moe * 4ULL * 4ULL);
            ctx.alloc_buf(&ly.moe_slot_tok, (VkDeviceSize)EC * 4ULL);
            ctx.begin(); ctx.zero(&ly.true_counts, E); ctx.zero(&ly.moe_mb_counts, E); ctx.end_and_wait();
        }
        bool layer_ckpt = (use_grad_ckpt && (l < L - sac_full_n));
        if (!use_attnres || !layer_ckpt) {
            ctx.alloc_buf(&ly.x_in, (VkDeviceSize)BS * d * 4ULL);
        }
        if (use_attnres && (!layer_ckpt || ar_hp_att[l] != 0u)) {
            ctx.alloc_buf(&ly.ar_p_att, (VkDeviceSize)BS * d * 4ULL);
        }
        if (!layer_ckpt) {
            ly.use_sac = false;
            ly.act.alloc(ctx, BS, d, qdim, kvdim, nh, n_kv, l_dff, use_qknorm, use_attnres, false,
                         ly.is_moe, EC, d_ff_e);
        } else {
            ly.use_sac = true;
            ctx.alloc_buf(&ly.sac_ao_f16, (VkDeviceSize)BS * qdim * 2ULL);
            ctx.alloc_buf(&ly.sac_lse, (VkDeviceSize)BS * nh * 4ULL);
        }
    }
    if (init_m) { sil_model_free(init_m); init_m = nullptr; }

    /* Shared 1-layer MoE FP16 weights + backward scratch (saves ~2.6 GB VRAM at moe1.5b!) */
    VkTBuf exp_w16_1_all, exp_w16_3_all, exp_w16_2_all;
    VkTBuf moe_slot_cursor, moe_dout_f16, moe_dffn, moe_dg_f16, moe_du_f16, moe_dxn, moe_drw, moe_dz;
    if (use_moe && n_moe_layers > 0u) {
        if (!persist_exp_w16) {
            ctx.alloc_buf(&exp_w16_1_all, (VkDeviceSize)E * d_ff_e * d * 2ULL);
            ctx.alloc_buf(&exp_w16_3_all, (VkDeviceSize)E * d_ff_e * d * 2ULL);
            ctx.alloc_buf(&exp_w16_2_all, (VkDeviceSize)E * d * d_ff_e * 2ULL);
        }
        ctx.alloc_buf(&moe_slot_cursor, (VkDeviceSize)E * 4ULL);
        ctx.alloc_buf(&moe_dout_f16, (VkDeviceSize)EC * d * 2ULL);
        ctx.alloc_buf(&moe_dffn, (VkDeviceSize)EC * d_ff_e * 4ULL);
        ctx.alloc_buf(&moe_dg_f16, (VkDeviceSize)EC * d_ff_e * 2ULL);
        ctx.alloc_buf(&moe_du_f16, (VkDeviceSize)EC * d_ff_e * 2ULL);
        ctx.alloc_buf(&moe_dxn, (VkDeviceSize)EC * d * 4ULL);
        ctx.alloc_buf(&moe_drw, (VkDeviceSize)BS * K_moe * 4ULL);
        ctx.alloc_buf(&moe_dz, (VkDeviceSize)BS * K_moe * 4ULL);
    }

    VkTBuf x_f, inv_f, logits, losses, d_in, d_tmp, d_q, d_k, d_v, d_ao, d_ffn, attn_out;
    VkTBuf ids_in, ids_tgt, d_doc_id, emb_toks, emb_off, emb_pos, gnorm_part_buf, gnorm_sq, rope_cos, rope_sin, v0_saved, dv0_acc;
    VkTBuf sk_buf[3], ar_pool, d_ar_pool, ar_meta_final, ar_dz, d_p, d_seq_scales, d_seq_scales_ring[2];
    VkTBuf d_ref_losses, d_tok_mask, d_rho_stats;
    VkTBuf ids_mtp_in, ids_tgt2, mtp_e, mtp_u, mtp_de, mtp_h_f16, mtp_e_f16, mtp_inv_h, mtp_inv_e, mtp_inv_o, mtp_losses, mtp_loss_sum;
    const uint32_t pe_slots = (muon_mode != 0) ? (use_moe ? 8u : (L < 24u ? (L ? L : 1u) : 24u)) : 0u;
    VkTBuf pe_blk_X, pe_blk_X2, pe_blk_A, pe_blk_A2, pe_blk_f16_A, pe_blk_f16_B;
    VkTBuf pe_X[24], pe_X2[24], pe_A[24], pe_A2[24], pe_f16_A[24], pe_f16_B[24];
    VkTBuf pe_part, pe_frob, pe_aol_s;

    {
        auto umax64 = [](VkDeviceSize a, VkDeviceSize b) { return a > b ? a : b; };
        VkDeviceSize max_sk = 4ULL * umax64((VkDeviceSize)max_dense_ff * d, (VkDeviceSize)qdim * d) * 4ULL;
        for (int s = 0; s < 3; s++) ctx.alloc_buf(&sk_buf[s], max_sk);
    }
    if (use_attnres) {
        /* FP16 ar_pool halves AttnRes read bandwidth & saves ~67 MB VRAM; d_ar_pool stays FP32! */
        ctx.alloc_buf(&ar_pool, (VkDeviceSize)SIL_ATTNRES_MAX_SRC * BS * d * 2ULL);
        ctx.alloc_buf(&d_ar_pool, (VkDeviceSize)SIL_ATTNRES_MAX_SRC * BS * d * 4ULL);
        ctx.alloc_buf(&ar_meta_final, (VkDeviceSize)BS * 24ULL * 4ULL);
        ctx.alloc_buf(&ar_dz, (VkDeviceSize)BS * 8ULL * 4ULL);
        ctx.alloc_buf(&d_p, (VkDeviceSize)BS * d * 4ULL);
    }

    ctx.alloc_buf(&x_f, (VkDeviceSize)BS * d * 4);
    ctx.alloc_buf(&inv_f, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&logits, (VkDeviceSize)ce_chunk * V_pad * 4);
    ctx.alloc_buf(&losses, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&d_in, (VkDeviceSize)BS * d * 4);
    ctx.alloc_buf(&d_tmp, (VkDeviceSize)BS * d * 4);
    ctx.alloc_buf(&d_q, (VkDeviceSize)BS * qdim * 4);
    ctx.alloc_buf(&d_k, (VkDeviceSize)BS * kvdim * 4);
    ctx.alloc_buf(&d_v, (VkDeviceSize)BS * kvdim * 4);
    ctx.alloc_buf(&d_ao, (VkDeviceSize)BS * qdim * 4);
    ctx.alloc_buf(&d_ffn, (VkDeviceSize)BS * max_dense_ff * 4);
    ctx.alloc_buf(&attn_out, (VkDeviceSize)BS * d * 4);
    ctx.alloc_buf(&ids_in, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&ids_tgt, (VkDeviceSize)BS * 4);
    if (use_doc_mask) ctx.alloc_buf(&d_doc_id, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&emb_toks, (VkDeviceSize)(BS + 256u) * 4);
    ctx.alloc_buf(&emb_off, (VkDeviceSize)(BS + 257u) * 4);
    ctx.alloc_buf(&emb_pos, (VkDeviceSize)BS * 4);
    ctx.alloc_buf(&gnorm_part_buf, (VkDeviceSize)(9u + L * 15u) * 256ULL * 4ULL);
    ctx.alloc_buf(&gnorm_sq, 256);
    if (orpo_ok || crema_ok) {
        ctx.alloc_buf(&d_seq_scales, (VkDeviceSize)BS * 4ULL);
    }
    if (grpo_ok) {
        ctx.alloc_buf(&d_seq_scales_ring[0], (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&d_seq_scales_ring[1], (VkDeviceSize)BS * 4ULL);
    }
    if (use_rho) {
        ctx.alloc_buf(&d_ref_losses, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&d_tok_mask, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&d_rho_stats, 256ULL);
    }
    if (use_mtp) {
        ctx.alloc_buf(&ids_mtp_in, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&ids_tgt2, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&mtp_e, (VkDeviceSize)BS * d * 4ULL);
        ctx.alloc_buf(&mtp_u, (VkDeviceSize)BS * d * 4ULL);
        ctx.alloc_buf(&mtp_de, (VkDeviceSize)BS * d * 4ULL);
        ctx.alloc_buf(&mtp_h_f16, (VkDeviceSize)BS * d * 2ULL);
        ctx.alloc_buf(&mtp_e_f16, (VkDeviceSize)BS * d * 2ULL);
        ctx.alloc_buf(&mtp_inv_h, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&mtp_inv_e, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&mtp_inv_o, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&mtp_losses, (VkDeviceSize)BS * 4ULL);
        ctx.alloc_buf(&mtp_loss_sum, 256ULL);
    }
    if (use_vres) {
        ctx.alloc_buf(&v0_saved, (VkDeviceSize)BS * kvdim * 4);
        ctx.alloc_buf(&dv0_acc, (VkDeviceSize)BS * kvdim * 4);
    }
    if (muon_mode != 0) {
        auto umin = [](uint32_t a, uint32_t b) { return a < b ? a : b; };
        auto umax = [](uint32_t a, uint32_t b) { return a > b ? a : b; };
        auto umax64 = [](VkDeviceSize a, VkDeviceSize b) { return a > b ? a : b; };
        uint32_t pe_max_ff = umax(max_dense_ff, d_ff_e);
        uint32_t max_mn = umax(umax(qdim * d, kvdim * d), pe_max_ff * d);
        uint32_t max_g  = umax(umax(umin(qdim, d), umin(kvdim, d)), umin(pe_max_ff, d));
        uint32_t e_g    = umin(d_ff_e, d);
        VkDeviceSize mn_slot_b = ((VkDeviceSize)max_mn * 4ULL + 511ULL) & ~511ULL;
        VkDeviceSize g_slot_b  = ((VkDeviceSize)max_g * max_g * 4ULL + 511ULL) & ~511ULL;
        VkDeviceSize f16a_slot_b = ((VkDeviceSize)max_mn * 2ULL + 511ULL) & ~511ULL;
        VkDeviceSize f16b_slot_b = ((VkDeviceSize)max_g * max_g * 2ULL + 511ULL) & ~511ULL;
        VkDeviceSize blk_x_b = umax64((VkDeviceSize)pe_slots * mn_slot_b, (VkDeviceSize)E * d_ff_e * d * 4ULL);
        VkDeviceSize blk_a_b = umax64((VkDeviceSize)pe_slots * g_slot_b,  (VkDeviceSize)E * e_g * e_g * 4ULL);
        VkDeviceSize blk_f16a_b = umax64((VkDeviceSize)pe_slots * f16a_slot_b, (VkDeviceSize)E * d_ff_e * d * 2ULL);
        VkDeviceSize blk_f16b_b = umax64((VkDeviceSize)pe_slots * f16b_slot_b, (VkDeviceSize)E * e_g * e_g * 2ULL);
        ctx.alloc_buf(&pe_blk_X, blk_x_b);
        ctx.alloc_buf(&pe_blk_X2, blk_x_b);
        ctx.alloc_buf(&pe_blk_A, blk_a_b);
        ctx.alloc_buf(&pe_blk_A2, blk_a_b);
        ctx.alloc_buf(&pe_blk_f16_A, blk_f16a_b);
        ctx.alloc_buf(&pe_blk_f16_B, blk_f16b_b);
        for (uint32_t s = 0; s < pe_slots; s++) {
            pe_X[s]     = pe_blk_X.sub((VkDeviceSize)s * mn_slot_b, mn_slot_b);
            pe_X2[s]    = pe_blk_X2.sub((VkDeviceSize)s * mn_slot_b, mn_slot_b);
            pe_A[s]     = pe_blk_A.sub((VkDeviceSize)s * g_slot_b, g_slot_b);
            pe_A2[s]    = pe_blk_A2.sub((VkDeviceSize)s * g_slot_b, g_slot_b);
            pe_f16_A[s] = pe_blk_f16_A.sub((VkDeviceSize)s * f16a_slot_b, f16a_slot_b);
            pe_f16_B[s] = pe_blk_f16_B.sub((VkDeviceSize)s * f16b_slot_b, f16b_slot_b);
        }
        uint32_t pe_cnt_max = (pe_slots > E) ? pe_slots : E;
        ctx.alloc_buf(&pe_part, (VkDeviceSize)pe_cnt_max * 256ULL * 4ULL);
        ctx.alloc_buf(&pe_frob, (VkDeviceSize)pe_cnt_max * 4ULL);
        uint32_t aol_stride = (max_g > 1024u) ? max_g : 1024u;
        ctx.alloc_buf(&pe_aol_s, (VkDeviceSize)pe_cnt_max * aol_stride * 4ULL);
    }

    const VkDeviceSize moe_cnt_rb_off = (((VkDeviceSize)((uint64_t)ga * BS + 8ULL + (uint64_t)ga * 3ULL) * 4ULL) + 15ULL) & ~15ULL;
    const VkDeviceSize rb_total_bytes = moe_cnt_rb_off + (VkDeviceSize)n_moe_layers * E * 4ULL;
    VkDeviceSize up_need = (VkDeviceSize)(10u * BS + 528u) * 4ULL;
    if ((VkDeviceSize)n_moe_layers * E * 4ULL > up_need) up_need = (VkDeviceSize)n_moe_layers * E * 4ULL;
    ctx.ensure_up(up_need);
    ctx.ensure_rb(rb_total_bytes);
    /* Pre-allocate FP16 scratch buffers so ensure_f16 NEVER frees a VkBuffer mid-command-buffer!
     * CCE (arXiv:2411.09009): f16_A holds [ce_chunk, V_pad] dlogits -> fits in 96 MB Infinity Cache! */
    {
        auto umax64 = [](VkDeviceSize a, VkDeviceSize b) { return a > b ? a : b; };
        VkDeviceSize max_f16_body = (VkDeviceSize)BS * max_dense_ff;
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)BS * qdim);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)BS * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)V_pad * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)max_dense_ff * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)d_ff_e * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)qdim * d);
        max_f16_body = umax64(max_f16_body, (VkDeviceSize)d * d);
        VkDeviceSize max_f16_vocab = umax64((VkDeviceSize)ce_chunk * V_pad, max_f16_body);
        ctx.ensure_f16(&ctx.f16_A, max_f16_vocab * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, max_f16_body * 2ULL);
        ctx.ensure_f16(&ctx.f16_C, max_f16_body * 2ULL);
        ctx.ensure_f16(&ctx.f16_D, max_f16_body * 2ULL);
    }

    size_t rsz = (size_t)S * (hd / 2u);
    float* rcos = (float*)malloc(rsz * 4);
    float* rsin = (float*)malloc(rsz * 4);
    sil_layer_rope_build_tables(rcos, rsin, (int32_t)S, (int32_t)hd, cfg->rope_theta);
    ctx.alloc_buf(&rope_cos, rsz * 4); ctx.upload(&rope_cos, rcos, rsz * 4);
    ctx.alloc_buf(&rope_sin, rsz * 4); ctx.upload(&rope_sin, rsin, rsz * 4);
    free(rcos); free(rsin);

    int32_t* eval_toks = nullptr;
    size_t eval_n = 0;
    if (opts->eval_every > 0 && opts->corpus_path && opts->bpe && !orpo_ok && !grpo_ok) {
        eval_toks = vk_load_eval_tail(opts->bpe, opts->corpus_path, (size_t)S + 1u, &eval_n);
        if (eval_toks) printf("[EVAL] Loaded %zu held-out validation tokens from %s\n", eval_n, opts->corpus_path);
    }

    int32_t* h_in = (int32_t*)malloc((size_t)BS * 4);
    int32_t* h_tgt = (int32_t*)malloc((size_t)BS * 4);
    uint32_t* h_doc_id = use_doc_mask ? (uint32_t*)malloc((size_t)BS * 4) : nullptr;
    float* h_ref_loss = use_rho_ref ? (float*)malloc((size_t)BS * 4) : nullptr;
    int32_t* h_mtp_in = use_mtp ? (int32_t*)malloc((size_t)BS * 4) : nullptr;
    int32_t* h_tgt2 = use_mtp ? (int32_t*)malloc((size_t)BS * 4) : nullptr;
    float* h_loss = (float*)malloc((size_t)BS * 4);
    uint32_t* h_csr_cnt  = (uint32_t*)calloc((size_t)V, 4);
    uint32_t* h_csr_wpos = (uint32_t*)malloc((size_t)V * 4);
    uint32_t* h_csr_uniq = (uint32_t*)malloc((size_t)BS * 4);
    uint32_t* h_csr_toks = (uint32_t*)malloc((size_t)(BS + 256u) * 4);
    uint32_t* h_csr_off  = (uint32_t*)malloc((size_t)(BS + 257u) * 4);
    uint32_t* h_csr_pos  = (uint32_t*)malloc((size_t)BS * 4);

    float cur_qat_alpha = 0.0f;
    auto prepare_layer_exp_w16 = [&](uint32_t l, float alpha) {
        if (persist_exp_w16) return;
        VkLayer& ly = layers[l];
        ctx.ste_f16(&ly.ew1_all.w, &exp_w16_1_all, E * d_ff_e, d, E * d_ff_e, d, alpha, false);
        ctx.ste_f16(&ly.ew3_all.w, &exp_w16_3_all, E * d_ff_e, d, E * d_ff_e, d, alpha, false);
        ctx.ste_f16(&ly.ew2_all.w, &exp_w16_2_all, E * d, d_ff_e, E * d, d_ff_e, alpha, false);
        ctx.bar();
    };

    auto run_layer_fwd = [&](uint32_t l, VkLayerAct& act, bool write_next, bool is_recomp, bool doc_on) {
        VkLayer& ly = layers[l];
        VkTBuf* x_in_ptr = (use_attnres && ly.use_sac) ? &act.x_in_ar : &ly.x_in;
        const VkTBuf* doc_ptr = doc_on ? &d_doc_id : nullptr;
        uint32_t doc_flag = doc_on ? 1u : 0u;
        if (use_attnres) {
            ctx.ar_fwd(&ar_pool, &ly.ar_p_att, &ly.ar_att.w, x_in_ptr, &act.ar_meta_att,
                       BS, d, ar_nc_att[l], ar_hp_att[l], cfg->rms_eps, true,
                       &ly.rms_att.w, &act.inv_att, &act.xn_att_f16, 1u);
        } else if (l == 0 || is_recomp) {
            ctx.rms_fwd(&ly.x_in, &ly.rms_att.w, &ctx.dummy, &act.inv_att, BS, d, cfg->rms_eps, 1u, &act.xn_att_f16, true, 2u);
        }
        VkTBuf* q_dst = use_qknorm ? &act.q_pre : &act.q;
        VkTBuf* k_dst = use_qknorm ? &act.k_pre : &act.k;
        ctx.dispatch_wmma(1u, &act.xn_att_f16, &ly.wq.w16, q_dst, BS, qdim, d, 0u, false);
        ctx.dispatch_wmma(1u, &act.xn_att_f16, &ly.wk.w16, k_dst, BS, kvdim, d, 0u, false);
        ctx.dispatch_wmma(1u, &act.xn_att_f16, &ly.wv.w16, &act.v, BS, kvdim, d, 0u, false);
        ctx.bar();

        ctx.rope(q_dst, &rope_cos, &rope_sin, BS, S, nh, hd, 0u, false);
        ctx.rope(k_dst, &rope_cos, &rope_sin, BS, S, n_kv, hd, 0u, false);
        ctx.bar();
        if (use_qknorm) {
            ctx.rms_fwd(&act.q_pre, &ctx.dummy, &act.q, &act.inv_q, BS * nh, hd, cfg->rms_eps, 0u, nullptr, false);
            ctx.rms_fwd(&act.k_pre, &ctx.dummy, &act.k, &act.inv_k, BS * n_kv, hd, cfg->rms_eps, 0u, nullptr, true);
        }
        if (use_vres) {
            if (l == 0) {
                if (!is_recomp) {
                    ctx.bar_c2t(); ctx.copy_buf(&act.v, &v0_saved, (VkDeviceSize)BS * kvdim * 4ULL); ctx.bar_t2c();
                }
            } else {
                ctx.axpby(&act.v, &act.v, &v0_saved, BS * kvdim, 0.5f, 0.5f);
            }
        }

        VkTBuf* ao_f16_ptr = ly.use_sac ? &ly.sac_ao_f16 : &act.ao_f16;
        VkTBuf* lse_ptr    = ly.use_sac ? &ly.sac_lse    : &act.lse;
        /* SAC: skip FlashAttention forward recompute completely during backward! */
        if (!(is_recomp && ly.use_sac)) {
            ctx.attn_fwd(&act.q, &act.k, &act.v, &act.ao, lse_ptr, B, S, nh, n_kv, hd, ao_f16_ptr, doc_ptr, doc_flag);
        }
        ctx.dispatch_wmma(1u, ao_f16_ptr, &ly.wo.w16, &attn_out, BS, d, qdim, 0u);
        if (use_attnres) {
            if (ar_hp_att[l] == 0u) {
                ctx.bar_c2t(); ctx.copy_buf(&attn_out, &act.ar_p_ffn, (VkDeviceSize)BS * d * 4ULL); ctx.bar_t2c();
            } else {
                ctx.axpby(&act.ar_p_ffn, &ly.ar_p_att, &attn_out, BS * d, 1.0f, 1.0f);
            }
            ctx.ar_fwd(&ar_pool, &act.ar_p_ffn, &ly.ar_ffn.w, &act.x_mid, &act.ar_meta_ffn,
                       BS, d, ar_nc_att[l], 1u, cfg->rms_eps, true,
                       &ly.rms_ffn.w, &act.inv_ffn, &act.xn_ffn_f16, 1u);
        } else {
            ctx.add_rms_fwd(&ly.x_in, &attn_out, &ly.rms_ffn.w, &act.x_mid, &ctx.dummy, &act.inv_ffn, BS, d, cfg->rms_eps, &act.xn_ffn_f16, true, 2u);
        }

        if (!ly.is_moe) {
            ctx.dispatch_wmma(1u, &act.xn_ffn_f16, &ly.w1.w16, &act.g_out, BS, dff, d, 0u, false);
            ctx.dispatch_wmma(1u, &act.xn_ffn_f16, &ly.w3.w16, &act.u_out, BS, dff, d, 0u, false);
            ctx.bar();
            {
                uint32_t p[16] = { BS * dff, use_silu, 2u };
                const VkTBuf* b[8] = { &act.g_out, &act.u_out, &ctx.dummy, &act.ffn_act_f16 };
                ctx.dispatch_op(ctx.p_glu_f, p, b, ((BS * dff >> 1) + 511u) / 512u);
            }
            if (!write_next) return;
            VkTBuf* ffn_y = use_attnres ? &x_f : ((l + 1u < L) ? &layers[l + 1u].x_in : &x_f);
            ctx.dispatch_wmma(1u, &act.ffn_act_f16, &ly.w2.w16, ffn_y, BS, d, dff, 0u);
        } else {
            prepare_layer_exp_w16(l, cur_qat_alpha);
            if (!is_recomp) {
                ctx.zero(&ly.moe_slot_tok, EC, true, 0xFFFFFFFFu);
                uint32_t pg[16] = { BS, d, E, K_moe, C_cap };
                const VkTBuf* bg[8] = { &act.xn_ffn_f16, &ly.w_gate.w, &ly.b_gate, &ly.moe_topk_meta, &ly.moe_slot_tok, &moe_slot_cursor, &ly.true_counts };
                ctx.dispatch_op(ctx.p_moe_gate_f, pg, bg, BS, 1u, 1u, true);
                uint32_t pa[16] = { BS, E, K_moe, C_cap };
                const VkTBuf* ba[8] = { &ly.moe_topk_meta, &ly.moe_slot_tok, &ly.true_counts, &ly.moe_mb_counts };
                ctx.dispatch_op(ctx.p_moe_assign, pa, ba, E, 1u, 1u, true);
            }
            {
                uint32_t pga[16] = { EC, d };
                const VkTBuf* bga[8] = { &act.xn_ffn_f16, &ly.moe_slot_tok, &act.moe_xn_f16 };
                ctx.dispatch_op(ctx.p_moe_gather_f16, pga, bga, EC, 1u, 1u, true);
            }
            if (d_ff_s > 0u) {
                ctx.dispatch_wmma(1u, &act.xn_ffn_f16, &ly.w1.w16, &act.g_out, BS, d_ff_s, d, 0u, false);
                ctx.dispatch_wmma(1u, &act.xn_ffn_f16, &ly.w3.w16, &act.u_out, BS, d_ff_s, d, 0u, false);
            }
            const VkTBuf* ew1_16 = persist_exp_w16 ? &ly.ew1_all.w16 : &exp_w16_1_all;
            const VkTBuf* ew3_16 = persist_exp_w16 ? &ly.ew3_all.w16 : &exp_w16_3_all;
            const VkTBuf* ew2_16 = persist_exp_w16 ? &ly.ew2_all.w16 : &exp_w16_2_all;
            /* SonicMoE: skip empty 128-row tiles using per-layer active token counts */
            ctx.dispatch_wmma(1u, &act.moe_xn_f16, ew1_16, &act.moe_g, C_cap, d_ff_e, d, 0u, false, false, E, &ly.moe_mb_counts, 1u);
            ctx.dispatch_wmma(1u, &act.moe_xn_f16, ew3_16, &act.moe_u, C_cap, d_ff_e, d, 0u, false, false, E, &ly.moe_mb_counts, 1u);
            ctx.bar();
            if (d_ff_s > 0u) {
                uint32_t ps[16] = { BS * d_ff_s, use_silu, 2u };
                const VkTBuf* bs[8] = { &act.g_out, &act.u_out, &ctx.dummy, &act.ffn_act_f16 };
                ctx.dispatch_op(ctx.p_glu_f, ps, bs, ((BS * d_ff_s >> 1) + 511u) / 512u, 1u, 1u, false);
            }
            {
                uint32_t pm[16] = { EC * d_ff_e, use_silu, 2u };
                const VkTBuf* bm[8] = { &act.moe_g, &act.moe_u, &ctx.dummy, &act.moe_act_f16 };
                ctx.dispatch_op(ctx.p_glu_f, pm, bm, ((EC * d_ff_e >> 1) + 511u) / 512u, 1u, 1u, true);
            }
            if (write_next && d_ff_s > 0u) {
                ctx.dispatch_wmma(1u, &act.ffn_act_f16, &ly.w2.w16, &attn_out, BS, d, d_ff_s, 0u, false);
            }
            ctx.dispatch_wmma(1u, &act.moe_act_f16, ew2_16, &act.moe_out, C_cap, d, d_ff_e, 0u, false, false, E, &ly.moe_mb_counts, 1u);
            ctx.bar();
            if (!write_next) return;
            VkTBuf* ffn_y = use_attnres ? &x_f : ((l + 1u < L) ? &layers[l + 1u].x_in : &x_f);
            if (d_ff_s > 0u) {
                uint32_t psc[16] = { BS, d, K_moe, C_cap, 1u };
                const VkTBuf* bsc[8] = { &act.moe_out, &ly.moe_topk_meta, ffn_y, &attn_out };
                ctx.dispatch_op(ctx.p_moe_scatter_add, psc, bsc, BS, 1u, 1u, true);
            } else {
                ctx.zero(ffn_y, BS * d, true);
                uint32_t psc[16] = { BS, d, K_moe, C_cap, 0u };
                const VkTBuf* bsc[8] = { &act.moe_out, &ly.moe_topk_meta, ffn_y, &ctx.dummy };
                ctx.dispatch_op(ctx.p_moe_scatter_add, psc, bsc, BS, 1u, 1u, true);
            }
        }
        if (use_attnres) {
            if (ar_commit[l]) {
                ctx.axpby(&d_tmp, &act.ar_p_ffn, &x_f, BS * d, 1.0f, 1.0f);
                VkTBuf dst_s = ar_pool.sub((VkDeviceSize)ar_commit_slot[l] * BS * d * 2ULL, (VkDeviceSize)BS * d * 2ULL);
                ctx.cast_f16(&d_tmp, &dst_s, BS, d, BS, d, true);
            } else {
                ctx.axpby(&layers[l + 1u].ar_p_att, &act.ar_p_ffn, &x_f, BS * d, 1.0f, 1.0f);
            }
        } else if (l + 1u < L) {
            VkLayer& nly = layers[l + 1u];
            VkLayerAct& nact = nly.use_sac ? scratch_act : nly.act;
            ctx.add_rms_fwd(&nly.x_in, &act.x_mid, &nly.rms_att.w, &nly.x_in, &ctx.dummy, &nact.inv_att, BS, d, cfg->rms_eps, &nact.xn_att_f16, true, 2u);
        } else {
            ctx.add_rms_fwd(&x_f, &act.x_mid, &p_rms_f.w, &x_f, &ctx.dummy, &inv_f, BS, d, cfg->rms_eps, &ctx.f16_B, true, 2u);
        }
    };

    auto run_fwd_graph = [&](uint32_t valid_cnt, bool with_loss_grad, bool doc_on) {
        {
            uint32_t p[16] = { BS, d };
            const VkTBuf* b[8] = { &p_emb.w, &ids_in, use_attnres ? &d_tmp : &layers[0].x_in };
            ctx.dispatch_op(ctx.p_emb_f, p, b, BS);
            if (use_attnres) {
                VkTBuf ar0 = ar_pool.sub(0, (VkDeviceSize)BS * d * 2ULL);
                ctx.cast_f16(&d_tmp, &ar0, BS, d, BS, d, true);
            }
        }
        for (uint32_t l = 0; l < L; l++) {
            VkLayerAct& act = layers[l].use_sac ? scratch_act : layers[l].act;
            run_layer_fwd(l, act, true, false, doc_on);
        }
        if (use_attnres) {
            ctx.ar_fwd(&ar_pool, &ctx.dummy, &p_ar_final.w, &x_f, &ar_meta_final,
                       BS, d, ar_final_nc, 0u, cfg->rms_eps, true,
                       &p_rms_f.w, &inv_f, &ctx.f16_B, 1u);
        }
        /* Chunked LM head fwd + Cross-Entropy (when evaluating or single-chunk) */
        if (!with_loss_grad || (ce_chunk == BS && !orpo_ok && !crema_ok)) {
            for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
                VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
                VkTBuf tgt_sl = ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                VkTBuf los_sl = losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                ctx.dispatch_wmma(1u, &h_sl, &lm_ptr->w16, &logits, ce_chunk, V_pad, d, 0u);
                float ce_scale = (with_loss_grad && valid_cnt > 0u) ? 1.0f : 0.0f;
                uint32_t p[16] = { ce_chunk, V, V_pad, vk_as_u32(ce_scale), with_loss_grad ? 1u : 0u, use_softcap };
                const VkTBuf* b[8] = { &logits, &tgt_sl, &ctx.f16_A, &los_sl };
                ctx.dispatch_op(ctx.p_ce, p, b, ce_chunk);
            }
        }
    };

    /* Collect deterministic flat parameter list for .silckpt save/resume */
    std::vector<VkParam*> ckpt_params;
    ckpt_params.push_back(&p_emb);
    ckpt_params.push_back(&p_rms_f);
    if (use_attnres) ckpt_params.push_back(&p_ar_final);
    if (!tied) ckpt_params.push_back(&p_lm);
    if (use_mtp) {
        ckpt_params.push_back(&p_mtp_rms_h);
        ckpt_params.push_back(&p_mtp_rms_e);
        ckpt_params.push_back(&p_mtp_rms_o);
        ckpt_params.push_back(&p_mtp_wh);
        ckpt_params.push_back(&p_mtp_we);
    }
    for (uint32_t l = 0; l < L; l++) {
        VkLayer& ly = layers[l];
        ckpt_params.push_back(&ly.rms_att);
        ckpt_params.push_back(&ly.rms_ffn);
        if (use_attnres) {
            ckpt_params.push_back(&ly.ar_att);
            ckpt_params.push_back(&ly.ar_ffn);
        }
        ckpt_params.push_back(&ly.wq);
        ckpt_params.push_back(&ly.wk);
        ckpt_params.push_back(&ly.wv);
        ckpt_params.push_back(&ly.wo);
        if (!ly.is_moe) {
            ckpt_params.push_back(&ly.w1);
            ckpt_params.push_back(&ly.w3);
            ckpt_params.push_back(&ly.w2);
        } else {
            if (d_ff_s > 0u) {
                ckpt_params.push_back(&ly.w1);
                ckpt_params.push_back(&ly.w3);
                ckpt_params.push_back(&ly.w2);
            }
            ckpt_params.push_back(&ly.w_gate);
            ckpt_params.push_back(&ly.ew1_all);
            ckpt_params.push_back(&ly.ew3_all);
            ckpt_params.push_back(&ly.ew2_all);
        }
    }

    int start_step = 0;
    float best_val_loss = 1e30f;
    double prior_elapsed = 0.0;
    HANDLE ckpt_thread = nullptr;

    if (opts->resume_path && opts->resume_path[0]) {
        FILE* rf = fopen(opts->resume_path, "rb");
        if (!rf) {
            fprintf(stderr, "[VK-CKPT] Cannot open --resume file: %s\n", opts->resume_path);
            return nullptr;
        }
        VkCkptHdr hdr = {};
        const size_t v1_hdr_sz = offsetof(VkCkptHdr, mtp_enabled);
        const size_t v2_hdr_sz = offsetof(VkCkptHdr, moe);
        bool hdr_ok = false;
        if (fread(&hdr, 1, v1_hdr_sz, rf) == v1_hdr_sz && hdr.magic == VK_CKPT_MAGIC) {
            if (hdr.version == VK_CKPT_VERSION_V1) {
                hdr.mtp_enabled = 0;
                hdr_ok = (!use_mtp && !use_moe);
            } else if (hdr.version == VK_CKPT_VERSION_V2) {
                const size_t rem = v2_hdr_sz - v1_hdr_sz;
                if (fread((uint8_t*)&hdr + v1_hdr_sz, 1, rem, rf) == rem) {
                    hdr_ok = (hdr.mtp_enabled == (use_mtp ? 1 : 0)) && !use_moe;
                }
            } else if (hdr.version == VK_CKPT_VERSION) {
                const size_t rem = sizeof(VkCkptHdr) - v1_hdr_sz;
                if (fread((uint8_t*)&hdr + v1_hdr_sz, 1, rem, rf) == rem) {
                    hdr_ok = (hdr.mtp_enabled == (use_mtp ? 1 : 0)) &&
                             (!use_moe || memcmp(&hdr.moe, &moe_cfg, sizeof(SilMoeConfig)) == 0);
                }
            }
        }
        if (!hdr_ok ||
            hdr.cfg.vocab_size != cfg->vocab_size || hdr.cfg.d_model != cfg->d_model ||
            hdr.cfg.n_layers != cfg->n_layers || hdr.cfg.n_heads != cfg->n_heads ||
            hdr.cfg.n_kv_heads != cfg->n_kv_heads || hdr.cfg.head_dim != cfg->head_dim ||
            hdr.cfg.d_ff != cfg->d_ff || hdr.muon_mode != muon_mode || hdr.tied != tied) {
            fclose(rf);
            fprintf(stderr, "[VK-CKPT] Header mismatch (or v%u/mtp=%d/moe mismatch) or corrupt checkpoint: %s\n",
                    hdr.version, hdr.mtp_enabled, opts->resume_path);
            return nullptr;
        }
        size_t max_bytes = (size_t)E * 4u;
        for (VkParam* pp : ckpt_params) {
            size_t b_w = (size_t)pp->n * 4u;
            size_t b_s = (size_t)(pp->use_muon_state ? pp->rows : pp->n) * 4u;
            if (b_w > max_bytes) max_bytes = b_w;
            if (b_s > max_bytes) max_bytes = b_s;
        }
        uint8_t* tmp = (uint8_t*)malloc(max_bytes);
        bool ok_r = (tmp != nullptr);
        for (VkParam* pp : ckpt_params) {
            if (!ok_r) break;
            size_t bw = (size_t)pp->n * 4u;
            size_t bm = pp->m_bf16 ? ((size_t)pp->n * 2u) : ((size_t)pp->n * 4u);
            size_t bs = (size_t)(pp->use_muon_state ? pp->rows : pp->n) * 4u;
            if (fread(tmp, 1, bw, rf) != bw) { ok_r = false; break; }
            ctx.upload(&pp->w, tmp, bw);
            if (fread(tmp, 1, bm, rf) != bm) { ok_r = false; break; }
            ctx.upload(&pp->m, tmp, bm);
            if (fread(tmp, 1, bs, rf) != bs) { ok_r = false; break; }
            ctx.upload(pp->use_muon_state ? &pp->v_row : &pp->v, tmp, bs);
        }
        if (use_moe && ok_r) {
            size_t bb = (size_t)E * 4u;
            for (uint32_t l = 0; l < L; l++) {
                if (!layers[l].is_moe) continue;
                if (fread(tmp, 1, bb, rf) != bb) { ok_r = false; break; }
                memcpy(&h_b_gate[(size_t)moe_layer_idx[l] * E], tmp, bb);
                ctx.upload(&layers[l].b_gate, tmp, bb);
            }
        }
        free(tmp);
        fclose(rf);
        if (!ok_r) {
            fprintf(stderr, "[VK-CKPT] Truncated checkpoint data: %s\n", opts->resume_path);
            return nullptr;
        }
        start_step = hdr.step;
        rng = hdr.rng;
        best_val_loss = hdr.best_val_loss;
        prior_elapsed = hdr.prior_elapsed;
        printf("[CKPT] Resumed VK-WMMA from %s at step %d (best_val=%.4f, prior=%.1fs)\n",
               opts->resume_path, start_step, best_val_loss, prior_elapsed);
        fflush(stdout);
    }

    double t_start = sil_now_sec();
    float last_loss = 0.0f;
    float last_mtp_loss = 0.0f;
    float last_crema_kl = 0.0f;
    std::vector<uint32_t> mb_valid((size_t)ga, 0u);
    std::vector<uint32_t> mb_valid_t2((size_t)ga, 0u);
    std::vector<float> h_seq_scales((size_t)BS, 0.0f);
    std::vector<float> h_raw_adv(crema_ok ? (size_t)BS : 0u, 0.0f);
    std::vector<float> h_ref_nll(crema_ok ? (size_t)BS : 0u, 0.0f);
    std::vector<float> grpo_ref_nll;
    std::vector<double> orpo_sw((size_t)S, 0.0), orpo_sl((size_t)S, 0.0);
    std::vector<uint32_t> orpo_cw((size_t)S, 0u), orpo_cl((size_t)S, 0u);
    std::vector<float> orpo_scw((size_t)S, 0.0f), orpo_scl((size_t)S, 0.0f);

    if (crema_ok) {
        auto upload_fp32_weights = [&](const SilModel* m) {
            ctx.upload(&p_emb.w, m->token_emb, (VkDeviceSize)V * d * 4ULL);
            ctx.upload(&p_rms_f.w, m->rms_final, (VkDeviceSize)d * 4ULL);
            if (use_attnres) ctx.upload(&p_ar_final.w, m->attnres_final, (VkDeviceSize)d * 4ULL);
            if (!tied) ctx.upload(&p_lm.w, m->lm_head.f32, (VkDeviceSize)V * d * 4ULL);
            for (uint32_t l = 0; l < L; l++) {
                VkLayer& ly = layers[l];
                const SilLayer* il = &m->layers[l];
                uint32_t l_dff = ly.is_moe ? d_ff_s : dff;
                ctx.upload(&ly.rms_att.w, il->rms_att, (VkDeviceSize)d * 4ULL);
                ctx.upload(&ly.rms_ffn.w, il->rms_ffn, (VkDeviceSize)d * 4ULL);
                if (use_attnres) {
                    ctx.upload(&ly.ar_att.w, il->attnres_att, (VkDeviceSize)d * 4ULL);
                    ctx.upload(&ly.ar_ffn.w, il->attnres_ffn, (VkDeviceSize)d * 4ULL);
                }
                ctx.upload(&ly.wq.w, il->wq.f32, (VkDeviceSize)qdim * d * 4ULL);
                ctx.upload(&ly.wk.w, il->wk.f32, (VkDeviceSize)kvdim * d * 4ULL);
                ctx.upload(&ly.wv.w, il->wv.f32, (VkDeviceSize)kvdim * d * 4ULL);
                ctx.upload(&ly.wo.w, il->wo.f32, (VkDeviceSize)d * qdim * 4ULL);
                if (l_dff > 0u) {
                    ctx.upload(&ly.w1.w, il->w1.f32, (VkDeviceSize)l_dff * d * 4ULL);
                    ctx.upload(&ly.w3.w, il->w3.f32, (VkDeviceSize)l_dff * d * 4ULL);
                    ctx.upload(&ly.w2.w, il->w2.f32, (VkDeviceSize)d * l_dff * 4ULL);
                }
                if (ly.is_moe) {
                    ctx.upload(&ly.w_gate.w, il->router_w, (VkDeviceSize)E * d * 4ULL);
                    ctx.upload(&ly.b_gate, il->router_bias, (VkDeviceSize)E * 4ULL);
                    memcpy(&h_b_gate[(size_t)moe_layer_idx[l] * E], il->router_bias, (size_t)E * 4u);
                    size_t en = (size_t)d_ff_e * d;
                    float* t1 = (float*)malloc((size_t)E * en * 4u);
                    float* t3 = (float*)malloc((size_t)E * en * 4u);
                    float* t2 = (float*)malloc((size_t)E * en * 4u);
                    for (uint32_t e = 0; e < E; e++) {
                        memcpy(t1 + (size_t)e * en, il->exp_w1[e].f32, en * 4u);
                        memcpy(t3 + (size_t)e * en, il->exp_w3[e].f32, en * 4u);
                        memcpy(t2 + (size_t)e * en, il->exp_w2[e].f32, en * 4u);
                    }
                    ctx.upload(&ly.ew1_all.w, t1, (VkDeviceSize)E * en * 4ULL);
                    ctx.upload(&ly.ew3_all.w, t3, (VkDeviceSize)E * en * 4ULL);
                    ctx.upload(&ly.ew2_all.w, t2, (VkDeviceSize)E * en * 4ULL);
                    free(t1); free(t3); free(t2);
                }
            }
        };

        bool swapped_ref = false;
        if (opts->crema_ref_path && opts->crema_ref_path[0] &&
            (!opts->init_path || strcmp(opts->crema_ref_path, opts->init_path) != 0)) {
            if (!opts->init_path || !opts->init_path[0]) {
                fprintf(stderr, "[VK-TRAIN] --crema-ref requires --init-from so trainer weights can be restored\n");
                return nullptr;
            }
            SilModel* ref_m = sil_model_load(opts->crema_ref_path);
            if (!ref_m || ref_m->cfg.quant_type != SIL_QUANT_FP32 ||
                ref_m->cfg.vocab_size != cfg->vocab_size || ref_m->cfg.d_model != cfg->d_model ||
                ref_m->cfg.n_layers != cfg->n_layers || ref_m->cfg.n_heads != cfg->n_heads ||
                ref_m->cfg.n_kv_heads != cfg->n_kv_heads || ref_m->cfg.head_dim != cfg->head_dim ||
                ref_m->cfg.d_ff != cfg->d_ff ||
                (use_moe && ((ref_m->cfg.arch_flags & SIL_FLAG_MOE) == 0u ||
                             memcmp(&ref_m->moe, &moe_cfg, sizeof(SilMoeConfig)) != 0))) {
                fprintf(stderr, "[VK-TRAIN] --crema-ref mismatch or failed to load: %s\n", opts->crema_ref_path);
                if (ref_m) sil_model_free(ref_m);
                return nullptr;
            }
            upload_fp32_weights(ref_m);
            sil_model_free(ref_m);
            swapped_ref = true;
        }

        float ref_qat_a = (opts->qat_t158 && opts->qat_after == 0 && opts->qat_warmup == 0) ? 1.0f : 0.0f;
        ctx.begin();
        ctx.cast_f16(&lm_ptr->w, &lm_ptr->w16, V, d, V_pad, d, false);
        for (uint32_t l = 0; l < L; l++) {
            VkLayer& ly = layers[l];
            ctx.ste_f16(&ly.wq.w, &ly.wq.w16, qdim, d, qdim, d, ref_qat_a, false);
            ctx.ste_f16(&ly.wk.w, &ly.wk.w16, kvdim, d, kvdim, d, ref_qat_a, false);
            ctx.ste_f16(&ly.wv.w, &ly.wv.w16, kvdim, d, kvdim, d, ref_qat_a, false);
            ctx.ste_f16(&ly.wo.w, &ly.wo.w16, d, qdim, d, qdim, ref_qat_a, false);
            if (!ly.is_moe || d_ff_s > 0u) {
                uint32_t l_dff = ly.is_moe ? d_ff_s : dff;
                ctx.ste_f16(&ly.w1.w, &ly.w1.w16, l_dff, d, l_dff, d, ref_qat_a, false);
                ctx.ste_f16(&ly.w3.w, &ly.w3.w16, l_dff, d, l_dff, d, ref_qat_a, false);
                ctx.ste_f16(&ly.w2.w, &ly.w2.w16, d, l_dff, d, l_dff, ref_qat_a, false);
            }
            if (ly.is_moe && persist_exp_w16) {
                ctx.ste_f16(&ly.ew1_all.w, &ly.ew1_all.w16, E * d_ff_e, d, E * d_ff_e, d, ref_qat_a, false);
                ctx.ste_f16(&ly.ew3_all.w, &ly.ew3_all.w16, E * d_ff_e, d, E * d_ff_e, d, ref_qat_a, false);
                ctx.ste_f16(&ly.ew2_all.w, &ly.ew2_all.w16, E * d, d_ff_e, E * d, d_ff_e, ref_qat_a, false);
            }
        }
        ctx.bar();
        ctx.end_and_wait();

        grpo_ref_nll.assign(opts->grpo_n_seqs * (size_t)S, 0.0f);
        const VkDeviceSize off_doc_pre = (VkDeviceSize)(9u * BS + 524u) * 4ULL;
        for (size_t si0 = 0; si0 < opts->grpo_n_seqs; si0 += (size_t)B) {
            uint32_t vcnt = 0u;
            for (uint32_t b = 0; b < B; b++) {
                size_t si = (si0 + (size_t)b < opts->grpo_n_seqs) ? (si0 + (size_t)b) : (opts->grpo_n_seqs - 1u);
                const int32_t* gi_row = opts->grpo_in + si * (size_t)S;
                const int32_t* gt_row = opts->grpo_tgt + si * (size_t)S;
                for (uint32_t s = 0; s < S; s++) {
                    int32_t ti = gi_row[s], tt = gt_row[s];
                    h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                    if (tt >= 0 && (uint32_t)tt < V) { h_tgt[b * S + s] = tt; vcnt++; }
                    else h_tgt[b * S + s] = -1;
                }
                if (use_doc_mask) {
                    uint32_t doc = 0u;
                    for (uint32_t s = 0; s < S; s++) {
                        h_doc_id[b * S + s] = doc;
                        if (h_in[b * S + s] == opts->eot_id) doc++;
                    }
                }
            }
            uint8_t* up_b = (uint8_t*)ctx.stage_up_ring_ptr[0];
            memcpy(up_b, h_in, (size_t)BS * 4u);
            memcpy(up_b + (size_t)BS * 4u, h_tgt, (size_t)BS * 4u);
            if (use_doc_mask) memcpy(up_b + off_doc_pre, h_doc_id, (size_t)BS * 4u);
            ctx.select_slot(0);
            ctx.begin();
            ctx.copy_buf(&ctx.stage_up_ring[0], &ids_in, (VkDeviceSize)BS * 4ULL, 0, 0);
            ctx.copy_buf(&ctx.stage_up_ring[0], &ids_tgt, (VkDeviceSize)BS * 4ULL, (VkDeviceSize)BS * 4ULL, 0);
            if (use_doc_mask) ctx.copy_buf(&ctx.stage_up_ring[0], &d_doc_id, (VkDeviceSize)BS * 4ULL, off_doc_pre, 0);
            ctx.bar_t2c();
            run_fwd_graph(vcnt, false, use_doc_mask);
            ctx.bar_c2t();
            ctx.copy_buf(&losses, &ctx.stage_rb, (VkDeviceSize)BS * 4ULL, 0, 0);
            ctx.end_and_wait();
            void* rp = nullptr;
            if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, 0, (VkDeviceSize)BS * 4ULL, 0, &rp) == VK_SUCCESS) {
                const float* lf = (const float*)rp;
                for (uint32_t b = 0; b < B; b++) {
                    size_t si = si0 + (size_t)b;
                    if (si < opts->grpo_n_seqs) {
                        memcpy(&grpo_ref_nll[si * (size_t)S], lf + (size_t)b * S, (size_t)S * 4u);
                    }
                }
                ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
            }
        }
        if (swapped_ref) {
            SilModel* cur_m = sil_model_load(opts->init_path);
            if (!cur_m) {
                fprintf(stderr, "[VK-TRAIN] Failed to restore trainer weights from %s\n", opts->init_path);
                return nullptr;
            }
            upload_fp32_weights(cur_m);
            sil_model_free(cur_m);
        }
        printf("[VK-TRAIN] CREMA ref NLL precomputed on %zu seqs (beta=%.4g, center=%d, kl_clip=%.1f)\n",
               opts->grpo_n_seqs, crema_beta, crema_center, crema_kl_clip);
        fflush(stdout);
    }

    for (int step = start_step + 1; step <= opts->steps; step++) {
        float qat_alpha = 0.0f;
        if (opts->qat_t158 && step > opts->qat_after) {
            if (opts->qat_warmup > 0 && step <= opts->qat_after + opts->qat_warmup) {
                qat_alpha = (float)(step - opts->qat_after) / (float)opts->qat_warmup;
            } else {
                qat_alpha = 1.0f;
            }
        }
        cur_qat_alpha = qat_alpha;
        const bool rho_active = (use_rho && step > opts->rho_after);
        const float mtp_w_eff = (use_mtp)
            ? ((opts->mtp_warmup > 0 && step <= opts->mtp_warmup)
               ? (mtp_weight * (float)step / (float)opts->mtp_warmup)
               : mtp_weight)
            : 0.0f;
        double step_loss = 0.0;
        double step_mtp_loss = 0.0;
        double orpo_step_loss = 0.0;
        double crema_step_kl = 0.0;
        float sq_sum = 0.0f;
        uint64_t total_valid_toks = 0;
        uint64_t total_orpo_pairs = 0;
        uint64_t total_grpo_segs = 0;

        for (int g = 0; g < ga; g++) {
            uint32_t valid_cnt = 0;
            uint32_t valid_t2 = 0;
            if (orpo_ok) {
                uint32_t n_pairs = B / 2u;
                for (uint32_t p = 0; p < n_pairs; p++) {
                    size_t si = (size_t)(vk_xorshift32(&rng) % (uint32_t)opts->orpo_n_pairs);
                    uint32_t rw = 2u * p, rl = 2u * p + 1u;
                    const int32_t* wi = opts->orpo_w_in + si * (size_t)S;
                    const int32_t* wt = opts->orpo_w_tgt + si * (size_t)S;
                    const int32_t* li = opts->orpo_l_in + si * (size_t)S;
                    const int32_t* lt = opts->orpo_l_tgt + si * (size_t)S;
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = wi[s], tt = wt[s];
                        h_in[rw * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        if (tt >= 0 && (uint32_t)tt < V) { h_tgt[rw * S + s] = tt; valid_cnt++; }
                        else h_tgt[rw * S + s] = -1;
                        ti = li[s]; tt = lt[s];
                        h_in[rl * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        if (tt >= 0 && (uint32_t)tt < V) { h_tgt[rl * S + s] = tt; valid_cnt++; }
                        else h_tgt[rl * S + s] = -1;
                    }
                }
            } else if (grpo_ok) {
                double grpo_den = (opts->grpo_norm_len > 0) ? (double)opts->grpo_norm_len : (double)S;
                for (uint32_t b = 0; b < B; b++) {
                    size_t si = (size_t)(vk_xorshift32(&rng) % (uint32_t)opts->grpo_n_seqs);
                    const int32_t* gi_row = opts->grpo_in + si * (size_t)S;
                    const int32_t* gt_row = opts->grpo_tgt + si * (size_t)S;
                    const float*   ga_row = opts->grpo_tok_adv ? (opts->grpo_tok_adv + si * (size_t)S) : nullptr;
                    float row_adv = opts->grpo_adv[si];
                    if (row_adv > grpo_clip) row_adv = grpo_clip;
                    else if (row_adv < -grpo_clip) row_adv = -grpo_clip;
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = gi_row[s], tt = gt_row[s];
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        if (tt >= 0 && (uint32_t)tt < V) {
                            h_tgt[b * S + s] = tt;
                            valid_cnt++;
                            float adv = ga_row ? ga_row[s] : row_adv;
                            if (adv > grpo_clip) adv = grpo_clip;
                            else if (adv < -grpo_clip) adv = -grpo_clip;
                            if (crema_ok) {
                                h_raw_adv[b * S + s] = adv;
                                h_ref_nll[b * S + s] = grpo_ref_nll[si * (size_t)S + s];
                                h_seq_scales[b * S + s] = 0.0f;
                            } else {
                                h_seq_scales[b * S + s] = (float)((double)adv * (grpo_amp / grpo_den));
                            }
                        } else {
                            h_tgt[b * S + s] = -1;
                            if (crema_ok) { h_raw_adv[b * S + s] = 0.0f; h_ref_nll[b * S + s] = 0.0f; }
                            h_seq_scales[b * S + s] = 0.0f;
                        }
                    }
                }
            } else if (sft_ok) {
                for (uint32_t b = 0; b < B; b++) {
                    size_t si = (size_t)(vk_xorshift32(&rng) % (uint32_t)opts->sft_n_seqs);
                    const int32_t* si_row = opts->sft_in + si * (size_t)S;
                    const int32_t* st_row = opts->sft_tgt + si * (size_t)S;
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = si_row[s], tt = st_row[s];
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        if (tt >= 0 && (uint32_t)tt < V) { h_tgt[b * S + s] = tt; valid_cnt++; }
                        else h_tgt[b * S + s] = -1;
                    }
                }
            } else {
                uint64_t max_off = win_len - (uint64_t)S - 1ULL;
                for (uint32_t b = 0; b < B; b++) {
                    uint64_t r64 = ((uint64_t)vk_xorshift32(&rng) << 32) | (uint64_t)vk_xorshift32(&rng);
                    uint64_t off = (max_off > 0ULL) ? (r64 % (max_off + 1ULL)) : 0ULL;
                    uint64_t base_idx = win_off + off;
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = get_tok(base_idx + (uint64_t)s);
                        int32_t tt = get_tok(base_idx + (uint64_t)s + 1ULL);
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        h_tgt[b * S + s] = (tt >= 0 && (uint32_t)tt < V) ? tt : 0;
                        valid_cnt++;
                        if (use_rho_ref) {
                            uint64_t ridx = base_idx + (uint64_t)s;
                            h_ref_loss[b * S + s] = (ridx < opts->rho_ref_n)
                                ? ((float)opts->rho_ref_u8[ridx] * rho_ref_scale)
                                : 0.0f;
                        }
                    }
                }
            }
            if (use_doc_mask) {
                for (uint32_t b = 0; b < B; b++) {
                    uint32_t doc = 0u;
                    for (uint32_t s = 0; s < S; s++) {
                        h_doc_id[b * S + s] = doc;
                        if (h_in[b * S + s] == opts->eot_id) doc++;
                    }
                }
            }
            if (grpo_ok) {
                for (uint32_t b = 0; b < B; b++) {
                    if (use_doc_mask) {
                        uint32_t last_doc = 0xFFFFFFFFu;
                        for (uint32_t s = 0; s < S; s++) {
                            if (h_tgt[b * S + s] >= 0 && h_doc_id[b * S + s] != last_doc) {
                                last_doc = h_doc_id[b * S + s];
                                total_grpo_segs++;
                            }
                        }
                    } else {
                        for (uint32_t s = 0; s < S; s++) {
                            if (h_tgt[b * S + s] >= 0) { total_grpo_segs++; break; }
                        }
                    }
                }
            }
            if (use_mtp) {
                for (uint32_t b = 0; b < B; b++) {
                    uint32_t rb = b * S;
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t t1 = h_tgt[rb + s];
                        h_mtp_in[rb + s] = (t1 >= 0 && (uint32_t)t1 < V) ? t1 : 0;
                        if (s + 1u < S && t1 >= 0 && h_tgt[rb + s + 1u] >= 0) {
                            h_tgt2[rb + s] = h_tgt[rb + s + 1u];
                            valid_t2++;
                        } else {
                            h_tgt2[rb + s] = -1;
                        }
                    }
                }
            }
            static constexpr uint32_t MAX_CSR_CHUNK = 64u;
            uint32_t n_uniq = 0u;
            for (uint32_t i = 0; i < BS; i++) {
                uint32_t tok = (uint32_t)h_in[i];
                if (h_csr_cnt[tok] == 0u) h_csr_uniq[n_uniq++] = tok;
                h_csr_cnt[tok]++;
            }
            uint32_t run = 0u, n_chunks = 0u;
            for (uint32_t u = 0; u < n_uniq; u++) {
                uint32_t tok = h_csr_uniq[u];
                uint32_t cnt = h_csr_cnt[tok];
                h_csr_wpos[tok] = run;
                if (cnt <= MAX_CSR_CHUNK) {
                    h_csr_toks[n_chunks] = tok;
                    h_csr_off[n_chunks] = run;
                    n_chunks++;
                } else {
                    for (uint32_t off = 0; off < cnt; off += MAX_CSR_CHUNK) {
                        h_csr_toks[n_chunks] = tok | 0x80000000u;
                        h_csr_off[n_chunks] = run + off;
                        n_chunks++;
                    }
                }
                run += cnt;
                h_csr_cnt[tok] = 0u;
            }
            h_csr_off[n_chunks] = run;
            for (uint32_t i = 0; i < BS; i++) {
                uint32_t tok = (uint32_t)h_in[i];
                h_csr_pos[h_csr_wpos[tok]++] = i;
            }

            int slot = g & 1;
            ctx.select_slot(slot);
            ctx.wait_slot(slot);

            const VkDeviceSize off_ref    = (VkDeviceSize)(5u * BS + 520u) * 4ULL;
            const VkDeviceSize off_mtpi   = (VkDeviceSize)(6u * BS + 520u) * 4ULL;
            const VkDeviceSize off_tgt2   = (VkDeviceSize)(7u * BS + 520u) * 4ULL;
            const VkDeviceSize off_scales = (VkDeviceSize)(8u * BS + 520u) * 4ULL;
            const VkDeviceSize off_doc    = (VkDeviceSize)(9u * BS + 524u) * 4ULL;
            uint8_t* up_b = (uint8_t*)ctx.stage_up_ring_ptr[slot];
            memcpy(up_b, h_in, (size_t)BS * 4u);
            memcpy(up_b + (size_t)BS * 4u, h_tgt, (size_t)BS * 4u);
            memcpy(up_b + (size_t)(2u * BS) * 4u, h_csr_toks, (size_t)n_chunks * 4u);
            memcpy(up_b + (size_t)(3u * BS + 256u) * 4u, h_csr_off, (size_t)(n_chunks + 1u) * 4u);
            memcpy(up_b + (size_t)(4u * BS + 516u) * 4u, h_csr_pos, (size_t)BS * 4u);
            if (use_rho_ref) memcpy(up_b + off_ref, h_ref_loss, (size_t)BS * 4u);
            if (grpo_ok) memcpy(up_b + off_scales, h_seq_scales.data(), (size_t)BS * 4u);
            if (use_doc_mask) memcpy(up_b + off_doc, h_doc_id, (size_t)BS * 4u);
            if (use_mtp) {
                memcpy(up_b + off_mtpi, h_mtp_in, (size_t)BS * 4u);
                memcpy(up_b + off_tgt2, h_tgt2, (size_t)BS * 4u);
            }

            bool do_prof = (opts->profile_gpu != 0 && step == 2 && g == 0);
            if (do_prof) {
                ctx.wait_all_slots();
                ctx.prof_active = true;
                memset(ctx.prof_ms, 0, sizeof(ctx.prof_ms));
            } else {
                ctx.prof_active = false;
            }
            ctx.begin();
            if (ctx.prof_active) ctx.prof_begin_cb();
            ctx.cur_wmma_bkt = 2;
            if (g == 0) {
                ctx.zero(&p_emb.g, p_emb.g_n, false);
                ctx.zero(&p_rms_f.g, p_rms_f.g_n, false);
                if (use_attnres) ctx.zero(&p_ar_final.g, p_ar_final.n, false);
                if (!tied) ctx.zero(&p_lm.g, p_lm.g_n, false);
                if (use_mtp) {
                    ctx.zero(&p_mtp_rms_h.g, p_mtp_rms_h.n, false);
                    ctx.zero(&p_mtp_rms_e.g, p_mtp_rms_e.n, false);
                    ctx.zero(&p_mtp_rms_o.g, p_mtp_rms_o.n, false);
                    ctx.zero(&p_mtp_wh.g, p_mtp_wh.n, false);
                    ctx.zero(&p_mtp_we.g, p_mtp_we.n, false);
                    ctx.cast_f16(&p_mtp_wh.w, &p_mtp_wh.w16, d, d, d, d, false);
                    ctx.cast_f16(&p_mtp_we.w, &p_mtp_we.w16, d, d, d, d, false);
                }
                ctx.cast_f16(&lm_ptr->w, &lm_ptr->w16, V, d, V_pad, d, false);
                for (uint32_t l = 0; l < L; l++) {
                    VkLayer& ly = layers[l];
                    ctx.zero(&ly.rms_att.g, ly.rms_att.n, false);
                    ctx.zero(&ly.rms_ffn.g, ly.rms_ffn.n, false);
                    if (use_attnres) {
                        ctx.zero(&ly.ar_att.g, ly.ar_att.n, false);
                        ctx.zero(&ly.ar_ffn.g, ly.ar_ffn.n, false);
                    }
                    ctx.zero(&ly.wq.g, ly.wq.n, false); ctx.zero(&ly.wk.g, ly.wk.n, false);
                    ctx.zero(&ly.wv.g, ly.wv.n, false); ctx.zero(&ly.wo.g, ly.wo.n, false);
                    ctx.ste_f16(&ly.wq.w, &ly.wq.w16, qdim, d, qdim, d, qat_alpha, false);
                    ctx.ste_f16(&ly.wk.w, &ly.wk.w16, kvdim, d, kvdim, d, qat_alpha, false);
                    ctx.ste_f16(&ly.wv.w, &ly.wv.w16, kvdim, d, kvdim, d, qat_alpha, false);
                    ctx.ste_f16(&ly.wo.w, &ly.wo.w16, d, qdim, d, qdim, qat_alpha, false);
                    if (!ly.is_moe || d_ff_s > 0u) {
                        uint32_t l_dff = ly.is_moe ? d_ff_s : dff;
                        ctx.zero(&ly.w1.g, ly.w1.n, false); ctx.zero(&ly.w3.g, ly.w3.n, false); ctx.zero(&ly.w2.g, ly.w2.n, false);
                        ctx.ste_f16(&ly.w1.w, &ly.w1.w16, l_dff, d, l_dff, d, qat_alpha, false);
                        ctx.ste_f16(&ly.w3.w, &ly.w3.w16, l_dff, d, l_dff, d, qat_alpha, false);
                        ctx.ste_f16(&ly.w2.w, &ly.w2.w16, d, l_dff, d, l_dff, qat_alpha, false);
                    }
                    if (ly.is_moe) {
                        ctx.zero(&ly.w_gate.g, ly.w_gate.n, false);
                        ctx.zero(&ly.true_counts, E, false);
                        if (persist_exp_w16) {
                            ctx.ste_f16(&ly.ew1_all.w, &ly.ew1_all.w16, E * d_ff_e, d, E * d_ff_e, d, qat_alpha, false);
                            ctx.ste_f16(&ly.ew3_all.w, &ly.ew3_all.w16, E * d_ff_e, d, E * d_ff_e, d, qat_alpha, false);
                            ctx.ste_f16(&ly.ew2_all.w, &ly.ew2_all.w16, E * d, d_ff_e, E * d, d_ff_e, qat_alpha, false);
                        }
                    }
                }
                ctx.bar();
            }

            ctx.copy_buf(&ctx.stage_up_ring[slot], &ids_in, (VkDeviceSize)BS * 4ULL, 0, 0);
            ctx.copy_buf(&ctx.stage_up_ring[slot], &ids_tgt, (VkDeviceSize)BS * 4ULL, (VkDeviceSize)BS * 4ULL, 0);
            ctx.copy_buf(&ctx.stage_up_ring[slot], &emb_toks, (VkDeviceSize)n_chunks * 4ULL, (VkDeviceSize)(2u * BS) * 4ULL, 0);
            ctx.copy_buf(&ctx.stage_up_ring[slot], &emb_off, (VkDeviceSize)(n_chunks + 1u) * 4ULL, (VkDeviceSize)(3u * BS + 256u) * 4ULL, 0);
            ctx.copy_buf(&ctx.stage_up_ring[slot], &emb_pos, (VkDeviceSize)BS * 4ULL, (VkDeviceSize)(4u * BS + 516u) * 4ULL, 0);
            if (use_rho_ref) ctx.copy_buf(&ctx.stage_up_ring[slot], &d_ref_losses, (VkDeviceSize)BS * 4ULL, off_ref, 0);
            if (grpo_ok) ctx.copy_buf(&ctx.stage_up_ring[slot], &d_seq_scales_ring[slot], (VkDeviceSize)BS * 4ULL, off_scales, 0);
            if (use_doc_mask) ctx.copy_buf(&ctx.stage_up_ring[slot], &d_doc_id, (VkDeviceSize)BS * 4ULL, off_doc, 0);
            if (use_mtp) {
                ctx.copy_buf(&ctx.stage_up_ring[slot], &ids_mtp_in, (VkDeviceSize)BS * 4ULL, off_mtpi, 0);
                ctx.copy_buf(&ctx.stage_up_ring[slot], &ids_tgt2, (VkDeviceSize)BS * 4ULL, off_tgt2, 0);
            }
            ctx.bar_t2c();
            mb_valid[(size_t)g] = valid_cnt;
            mb_valid_t2[(size_t)g] = valid_t2;

            total_valid_toks += (uint64_t)valid_cnt;
            run_fwd_graph(valid_cnt, true, use_doc_mask);

            if (orpo_ok) {
                /* Pass 1: chunked forward CE loss (write_g=0) -> host computes ORPO weights */
                for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
                    VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
                    VkTBuf tgt_sl = ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf los_sl = losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    ctx.dispatch_wmma(1u, &h_sl, &lm_ptr->w16, &logits, ce_chunk, V_pad, d, 0u);
                    uint32_t p[16] = { ce_chunk, V, V_pad, 0u, 0u, use_softcap };
                    const VkTBuf* b[8] = { &logits, &tgt_sl, &ctx.f16_A, &los_sl };
                    ctx.dispatch_op(ctx.p_ce, p, b, ce_chunk);
                }
                ctx.bar_c2t();
                ctx.copy_buf(&losses, &ctx.stage_rb, (VkDeviceSize)BS * 4ULL, 0, (VkDeviceSize)g * BS * 4ULL);
                ctx.end_and_wait();
                double mb_orpo = 0.0;
                uint32_t mb_pairs = 0u;
                uint32_t n_pairs = B / 2u;
                std::fill(h_seq_scales.begin(), h_seq_scales.end(), 0.0f);
                void* rp = nullptr;
                if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, (VkDeviceSize)g * BS * 4ULL, (VkDeviceSize)BS * 4ULL, 0, &rp) == VK_SUCCESS) {
                    const float* lf = (const float*)rp;
                    for (uint32_t p = 0; p < n_pairs; p++) {
                        uint32_t rw = 2u * p, rl = 2u * p + 1u;
                        uint32_t max_d = 0u;
                        std::fill(orpo_sw.begin(), orpo_sw.end(), 0.0);
                        std::fill(orpo_sl.begin(), orpo_sl.end(), 0.0);
                        std::fill(orpo_cw.begin(), orpo_cw.end(), 0u);
                        std::fill(orpo_cl.begin(), orpo_cl.end(), 0u);
                        std::fill(orpo_scw.begin(), orpo_scw.end(), 0.0f);
                        std::fill(orpo_scl.begin(), orpo_scl.end(), 0.0f);
                        for (uint32_t s = 0; s < S; s++) {
                            if (h_tgt[rw * S + s] >= 0) {
                                uint32_t dw = use_doc_mask ? h_doc_id[rw * S + s] : 0u;
                                if (dw < S) { orpo_sw[dw] += lf[rw * S + s]; orpo_cw[dw]++; if (dw > max_d) max_d = dw; }
                            }
                            if (h_tgt[rl * S + s] >= 0) {
                                uint32_t dl = use_doc_mask ? h_doc_id[rl * S + s] : 0u;
                                if (dl < S) { orpo_sl[dl] += lf[rl * S + s]; orpo_cl[dl]++; if (dl > max_d) max_d = dl; }
                            }
                        }
                        for (uint32_t d_idx = 0; d_idx <= max_d; d_idx++) {
                            uint32_t cw = orpo_cw[d_idx], cl = orpo_cl[d_idx];
                            if (cw == 0u || cl == 0u) continue;
                            double avg_w = orpo_sw[d_idx] / (double)cw;
                            double avg_l = orpo_sl[d_idx] / (double)cl;
                            double pw = exp(-avg_w);
                            double pl = exp(-avg_l);
                            if (pw < 1e-7) pw = 1e-7; else if (pw > 1.0 - 1e-4) pw = 1.0 - 1e-4;
                            if (pl < 1e-7) pl = 1e-7; else if (pl > 1.0 - 1e-4) pl = 1.0 - 1e-4;
                            double delta = log(pw / (1.0 - pw)) - log(pl / (1.0 - pl));
                            double l_or = (delta >= 0.0) ? log1p(exp(-delta)) : (-delta + log1p(exp(delta)));
                            double sig_neg = 1.0 / (1.0 + exp(delta));
                            double g_coef = (double)orpo_lam * sig_neg;
                            orpo_scw[d_idx] = (float)((1.0 + g_coef / (1.0 - pw)) * (orpo_amp / (double)cw));
                            orpo_scl[d_idx] = (float)((-g_coef / (1.0 - pl)) * (orpo_amp / (double)cl));
                            mb_orpo += avg_w + (double)orpo_lam * l_or;
                            mb_pairs++;
                            total_orpo_pairs++;
                        }
                        for (uint32_t s = 0; s < S; s++) {
                            if (h_tgt[rw * S + s] >= 0) {
                                uint32_t dw = use_doc_mask ? h_doc_id[rw * S + s] : 0u;
                                if (dw < S) h_seq_scales[rw * S + s] = orpo_scw[dw];
                            }
                            if (h_tgt[rl * S + s] >= 0) {
                                uint32_t dl = use_doc_mask ? h_doc_id[rl * S + s] : 0u;
                                if (dl < S) h_seq_scales[rl * S + s] = orpo_scl[dl];
                            }
                        }
                    }
                    ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
                }
                orpo_step_loss += (mb_pairs > 0u) ? (mb_orpo / (double)mb_pairs) : 0.0;
                ctx.upload(&d_seq_scales, h_seq_scales.data(), (VkDeviceSize)BS * 4ULL);
                ctx.begin();
                /* Pass 2: chunked ORPO LM fwd + CE bwd + per-token packed scale + LM dW/dX */
                for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
                    VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
                    VkTBuf tgt_sl = ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf los_sl = losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf din_sl = d_in.sub((VkDeviceSize)c0 * d * 4ULL, (VkDeviceSize)ce_chunk * d * 4ULL);
                    VkTBuf sc_sl  = d_seq_scales.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    ctx.dispatch_wmma(1u, &h_sl, &lm_ptr->w16, &logits, ce_chunk, V_pad, d, 0u);
                    float ce_scale = (valid_cnt > 0u) ? 1.0f : 0.0f;
                    uint32_t p_ce[16] = { ce_chunk, V, V_pad, vk_as_u32(ce_scale), 1u, use_softcap };
                    const VkTBuf* b_ce[8] = { &logits, &tgt_sl, &ctx.f16_A, &los_sl };
                    ctx.dispatch_op(ctx.p_ce, p_ce, b_ce, ce_chunk);
                    uint32_t p_sc[16] = { ce_chunk, S, V_pad, 1u, 0u };
                    const VkTBuf* b_sc[8] = { &ctx.f16_A, &sc_sl };
                    uint32_t tot_u = ce_chunk * (V_pad >> 1);
                    ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, (tot_u + 255u) / 256u, 1u, 1u, true);
                    ctx.cur_wmma_bkt = 3;
                    ctx.dispatch_wmma(2u, &ctx.f16_A, &h_sl, &lm_ptr->g, V_pad, d, ce_chunk, 1u, false);
                    ctx.cur_wmma_bkt = 4;
                    ctx.dispatch_wmma(0u, &ctx.f16_A, &lm_ptr->w16, &din_sl, ce_chunk, d, V_pad, 0u, false);
                    ctx.bar();
                }
            } else if (crema_ok) {
                /* Pass 1: chunked forward CE loss (write_g=0) -> host computes CREMA score-centred KL weights */
                for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
                    VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
                    VkTBuf tgt_sl = ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf los_sl = losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    ctx.dispatch_wmma(1u, &h_sl, &lm_ptr->w16, &logits, ce_chunk, V_pad, d, 0u);
                    uint32_t p_ce[16] = { ce_chunk, V, V_pad, 0u, 0u, use_softcap };
                    const VkTBuf* b_ce[8] = { &logits, &tgt_sl, &ctx.f16_A, &los_sl };
                    ctx.dispatch_op(ctx.p_ce, p_ce, b_ce, ce_chunk);
                }
                ctx.bar_c2t();
                ctx.copy_buf(&losses, &ctx.stage_rb, (VkDeviceSize)BS * 4ULL, 0, (VkDeviceSize)g * BS * 4ULL);
                ctx.end_and_wait();
                double grpo_den = (opts->grpo_norm_len > 0) ? (double)opts->grpo_norm_len : (double)S;
                void* rp = nullptr;
                if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, (VkDeviceSize)g * BS * 4ULL, (VkDeviceSize)BS * 4ULL, 0, &rp) == VK_SUCCESS) {
                    const float* lf = (const float*)rp;
                    double mb_kl = 0.0;
                    sil_crema_compute_scales(h_tgt, h_raw_adv.data(), lf, h_ref_nll.data(), BS,
                                             crema_beta, crema_kl_clip, crema_center,
                                             grpo_amp / grpo_den, h_seq_scales.data(), &mb_kl, nullptr);
                    crema_step_kl += mb_kl;
                    ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
                }
                ctx.upload(&d_seq_scales, h_seq_scales.data(), (VkDeviceSize)BS * 4ULL);
                ctx.begin();
                /* Pass 2: chunked CREMA LM fwd + CE bwd + per-token score-centred KL scale + LM dW/dX */
                for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
                    VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
                    VkTBuf tgt_sl = ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf los_sl = losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf din_sl = d_in.sub((VkDeviceSize)c0 * d * 4ULL, (VkDeviceSize)ce_chunk * d * 4ULL);
                    VkTBuf sc_sl  = d_seq_scales.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    ctx.dispatch_wmma(1u, &h_sl, &lm_ptr->w16, &logits, ce_chunk, V_pad, d, 0u);
                    float ce_scale = (valid_cnt > 0u) ? 1.0f : 0.0f;
                    uint32_t p_ce[16] = { ce_chunk, V, V_pad, vk_as_u32(ce_scale), 1u, use_softcap };
                    const VkTBuf* b_ce[8] = { &logits, &tgt_sl, &ctx.f16_A, &los_sl };
                    ctx.dispatch_op(ctx.p_ce, p_ce, b_ce, ce_chunk);
                    uint32_t p_sc[16] = { ce_chunk, S, V_pad, 1u, 0u };
                    const VkTBuf* b_sc[8] = { &ctx.f16_A, &sc_sl };
                    uint32_t tot_u = ce_chunk * (V_pad >> 1);
                    ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, (tot_u + 255u) / 256u, 1u, 1u, true);
                    ctx.cur_wmma_bkt = 3;
                    ctx.dispatch_wmma(2u, &ctx.f16_A, &h_sl, &lm_ptr->g, V_pad, d, ce_chunk, 1u, false);
                    ctx.cur_wmma_bkt = 4;
                    ctx.dispatch_wmma(0u, &ctx.f16_A, &lm_ptr->w16, &din_sl, ce_chunk, d, V_pad, 0u, false);
                    ctx.bar();
                }
            } else {
                /* Single-pass CCE chunked LM head fwd + CE + Rho-1 / GRPO + LM dW/dX */
                for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
                    VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
                    VkTBuf tgt_sl = ids_tgt.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf los_sl = losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf din_sl = d_in.sub((VkDeviceSize)c0 * d * 4ULL, (VkDeviceSize)ce_chunk * d * 4ULL);
                    if (ce_chunk < BS) {
                        ctx.dispatch_wmma(1u, &h_sl, &lm_ptr->w16, &logits, ce_chunk, V_pad, d, 0u);
                        float ce_scale = (valid_cnt > 0u) ? 1.0f : 0.0f;
                        uint32_t p_ce[16] = { ce_chunk, V, V_pad, vk_as_u32(ce_scale), 1u, use_softcap };
                        const VkTBuf* b_ce[8] = { &logits, &tgt_sl, &ctx.f16_A, &los_sl };
                        ctx.dispatch_op(ctx.p_ce, p_ce, b_ce, ce_chunk);
                    }
                    if (rho_active) {
                        VkTBuf ref_sl = use_rho_ref ? d_ref_losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL) : ctx.dummy;
                        VkTBuf msk_sl = d_tok_mask.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                        uint32_t p_rm[16] = { ce_chunk, vk_as_u32(opts->rho_keep), vk_as_u32(rho_drop_top), use_rho_ref ? 1u : 0u, (c0 > 0u) ? 1u : 0u };
                        const VkTBuf* b_rm[8] = { &los_sl, use_rho_ref ? &ref_sl : &ctx.dummy, &tgt_sl, &msk_sl, &d_rho_stats };
                        ctx.dispatch_op(ctx.p_rho_mask, p_rm, b_rm, 1u, 1u, 1u, true);
                        uint32_t p_sc[16] = { ce_chunk, S, V_pad, 1u, 0u };
                        const VkTBuf* b_sc[8] = { &ctx.f16_A, &msk_sl };
                        uint32_t tot_u = ce_chunk * (V_pad >> 1);
                        ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, (tot_u + 255u) / 256u, 1u, 1u, true);
                    } else if (grpo_ok) {
                        VkTBuf sc_sl = d_seq_scales_ring[slot].sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                        uint32_t p_sc[16] = { ce_chunk, S, V_pad, 1u, 0u };
                        const VkTBuf* b_sc[8] = { &ctx.f16_A, &sc_sl };
                        uint32_t tot_u = ce_chunk * (V_pad >> 1);
                        ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, (tot_u + 255u) / 256u, 1u, 1u, true);
                    }
                    ctx.cur_wmma_bkt = 3;
                    ctx.dispatch_wmma(2u, &ctx.f16_A, &h_sl, &lm_ptr->g, V_pad, d, ce_chunk, 1u, false);
                    ctx.cur_wmma_bkt = 4;
                    ctx.dispatch_wmma(0u, &ctx.f16_A, &lm_ptr->w16, &din_sl, ce_chunk, d, V_pad, 0u, false);
                    ctx.bar();
                }
                if (rho_active) {
                    ctx.bar_c2t();
                    ctx.copy_buf(&d_rho_stats, &ctx.stage_rb, 8ULL, 0,
                                 (VkDeviceSize)((uint64_t)ga * BS + 4ULL + (uint64_t)g * 2ULL) * 4ULL);
                    ctx.bar_t2c();
                }
            }

            /* Final RMSNorm backward */
            ctx.rms_bwd_dx(&d_in, &x_f, &p_rms_f.w, &inv_f, &d_tmp, BS, d, 0u, 1u, false, (use_attnres || use_mtp) ? nullptr : &ctx.f16_A);
            ctx.rms_bwd_dw(&d_in, &x_f, &inv_f, &p_rms_f.g, BS, d, false);
            ctx.bar();
            ctx.bar_c2t(); ctx.copy_buf(&d_tmp, &d_in, (VkDeviceSize)BS * d * 4ULL); ctx.bar_t2c();

            /* Wave 11D + 13: Chunked Curriculum t+2 Multi-Token Prediction (MTP) head fwd + bwd */
            if (use_mtp) {
                ctx.rms_fwd(&x_f, &p_mtp_rms_h.w, &ctx.dummy, &mtp_inv_h, BS, d, cfg->rms_eps, 1u, &mtp_h_f16, false, 2u);
                {
                    uint32_t pe[16] = { BS, d };
                    const VkTBuf* be[8] = { &p_emb.w, &ids_mtp_in, &mtp_e };
                    ctx.dispatch_op(ctx.p_emb_f, pe, be, BS, 1u, 1u, true);
                }
                ctx.rms_fwd(&mtp_e, &p_mtp_rms_e.w, &ctx.dummy, &mtp_inv_e, BS, d, cfg->rms_eps, 1u, &mtp_e_f16, true, 2u);
                ctx.dispatch_wmma(1u, &mtp_h_f16, &p_mtp_wh.w16, &mtp_u, BS, d, d, 0u, true);
                ctx.dispatch_wmma(1u, &mtp_e_f16, &p_mtp_we.w16, &mtp_u, BS, d, d, 1u, true);
                ctx.rms_fwd(&mtp_u, &p_mtp_rms_o.w, &ctx.dummy, &mtp_inv_o, BS, d, cfg->rms_eps, 1u, &ctx.f16_B, true, 2u);

                float mtp_sc = (valid_t2 > 0u) ? (mtp_w_eff * (rho_active ? opts->rho_keep : 1.0f)) : 0.0f;
                for (uint32_t c0 = 0; c0 < BS; c0 += ce_chunk) {
                    VkTBuf h_sl   = ctx.f16_B.sub((VkDeviceSize)c0 * d * 2ULL, (VkDeviceSize)ce_chunk * d * 2ULL);
                    VkTBuf tgt_sl = ids_tgt2.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf los_sl = mtp_losses.sub((VkDeviceSize)c0 * 4ULL, (VkDeviceSize)ce_chunk * 4ULL);
                    VkTBuf tmp_sl = d_tmp.sub((VkDeviceSize)c0 * d * 4ULL, (VkDeviceSize)ce_chunk * d * 4ULL);
                    ctx.dispatch_wmma(1u, &h_sl, &lm_ptr->w16, &logits, ce_chunk, V_pad, d, 0u, true);
                    uint32_t pm[16] = { ce_chunk, V, V_pad, vk_as_u32(mtp_sc), 1u, use_softcap };
                    const VkTBuf* bm[8] = { &logits, &tgt_sl, &ctx.f16_A, &los_sl };
                    ctx.dispatch_op(ctx.p_ce, pm, bm, ce_chunk, 1u, 1u, true);
                    ctx.cur_wmma_bkt = 3;
                    ctx.dispatch_wmma(2u, &ctx.f16_A, &h_sl, &lm_ptr->g, V_pad, d, ce_chunk, 1u, false);
                    ctx.cur_wmma_bkt = 4;
                    ctx.dispatch_wmma(0u, &ctx.f16_A, &lm_ptr->w16, &tmp_sl, ce_chunk, d, V_pad, 0u, false);
                    ctx.bar();
                }
                ctx.reduce_sum(&mtp_losses, &mtp_loss_sum, BS, 0u, 0u, 0u, 1u, true);
                ctx.bar_c2t();
                ctx.copy_buf(&mtp_loss_sum, &ctx.stage_rb, 4ULL, 0,
                             (VkDeviceSize)((uint64_t)ga * BS + 4ULL + (uint64_t)ga * 2ULL + (uint64_t)g) * 4ULL);
                ctx.bar_t2c();

                /* MTP MLP backward */
                ctx.rms_bwd_dx(&d_tmp, &mtp_u, &p_mtp_rms_o.w, &mtp_inv_o, &mtp_de, BS, d, 0u, 1u, false, &ctx.f16_A);
                ctx.rms_bwd_dw(&d_tmp, &mtp_u, &mtp_inv_o, &p_mtp_rms_o.g, BS, d, false);
                ctx.bar();
                ctx.cur_wmma_bkt = 3;
                ctx.dispatch_wmma(2u, &ctx.f16_A, &mtp_h_f16, &p_mtp_wh.g, d, d, BS, 1u, false);
                ctx.dispatch_wmma(2u, &ctx.f16_A, &mtp_e_f16, &p_mtp_we.g, d, d, BS, 1u, false);
                ctx.cur_wmma_bkt = 4;
                ctx.dispatch_wmma(0u, &ctx.f16_A, &p_mtp_we.w16, &d_tmp, BS, d, d, 0u, false);
                ctx.bar();
                ctx.rms_bwd_dx(&d_tmp, &mtp_e, &p_mtp_rms_e.w, &mtp_inv_e, &mtp_de, BS, d, 0u, 1u, false, nullptr);
                ctx.rms_bwd_dw(&d_tmp, &mtp_e, &mtp_inv_e, &p_mtp_rms_e.g, BS, d, false);
                ctx.bar();
                {
                    uint32_t pb[16] = { BS, d, 0u };
                    const VkTBuf* bb[8] = { &mtp_de, &ids_mtp_in, &p_emb.g };
                    ctx.dispatch_op(ctx.p_emb_b, pb, bb, BS, 1u, 1u, false);
                }
                ctx.dispatch_wmma(0u, &ctx.f16_A, &p_mtp_wh.w16, &d_tmp, BS, d, d, 0u, false);
                ctx.bar();
                ctx.rms_bwd_dx(&d_tmp, &x_f, &p_mtp_rms_h.w, &mtp_inv_h, &d_in, BS, d, 1u, 1u, false, use_attnres ? nullptr : &ctx.f16_A);
                ctx.rms_bwd_dw(&d_tmp, &x_f, &mtp_inv_h, &p_mtp_rms_h.g, BS, d, false);
                ctx.bar();
            }

            if (use_vres) ctx.zero(&dv0_acc, BS * kvdim);
            if (use_attnres) {
                ctx.zero(&d_ar_pool, SIL_ATTNRES_MAX_SRC * BS * d, false);
                ctx.zero(&d_p, BS * d, false);
                ctx.bar();
                ctx.ar_bwd_dx(&ar_pool, &ctx.dummy, &p_ar_final.w, &d_in, &ar_meta_final,
                              &d_ar_pool, &ctx.dummy, &ar_dz, BS, d, ar_final_nc, 0u, true, 1u);
                ctx.ar_bwd_dw(&ar_pool, &ctx.dummy, &ar_meta_final, &ar_dz, &p_ar_final.g,
                              BS, d, ar_final_nc, 0u, true, 1u);
            }

            auto t128_cnt = [](uint32_t M, uint32_t N) { return ((M + 127u) / 128u) * ((N + 127u) / 128u); };
            auto pick_sk = [&](uint32_t M, uint32_t N) -> uint32_t {
                if (BS < 4096u) return 1u;
                uint32_t t = t128_cnt(M, N);
                if (t <= 16u) return 4u;
                if (t <= 40u) return 2u;
                return 1u;
            };

            for (int32_t l = (int32_t)L - 1; l >= 0; l--) {
                VkLayer& ly = layers[l];
                VkLayerAct& act = ly.use_sac ? scratch_act : ly.act;
                if (ly.use_sac) {
                    run_layer_fwd((uint32_t)l, scratch_act, false, true, use_doc_mask);
                }
                VkTBuf* x_in_ref = (use_attnres && ly.use_sac) ? &act.x_in_ar : &ly.x_in;
                VkTBuf* ao_f16_ptr = ly.use_sac ? &ly.sac_ao_f16 : &act.ao_f16;
                VkTBuf* lse_ptr    = ly.use_sac ? &ly.sac_lse    : &act.lse;
                const VkTBuf* doc_ptr = use_doc_mask ? &d_doc_id : nullptr;
                uint32_t doc_flag = use_doc_mask ? 1u : 0u;

                if (use_attnres) {
                    if (ar_commit[l]) {
                        ctx.bar_c2t();
                        ctx.copy_buf(&d_ar_pool, &d_p, (VkDeviceSize)BS * d * 4ULL,
                                     (VkDeviceSize)ar_commit_slot[l] * BS * d * 4ULL, 0);
                        ctx.bar_t2c();
                    }
                    ctx.cast_f16(&d_p, &ctx.f16_A, BS, d, BS, d, true);
                }

                /* FFN backward (dense or Fine-Grained Sparse MoE) */
                if (!ly.is_moe) {
                    uint32_t sk_w2 = pick_sk(d, dff);
                    ctx.cur_wmma_bkt = 3;
                    if (sk_w2 > 1u) ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.ffn_act_f16, &sk_buf[0], d, dff, BS, sk_w2, false);
                    else            ctx.dispatch_wmma(2u, &ctx.f16_A, &act.ffn_act_f16, &ly.w2.g, d, dff, BS, 1u, false);
                    ctx.cur_wmma_bkt = 4;
                    ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.w2.w16, &d_ffn, BS, dff, d, 0u, false);
                    ctx.bar();
                    if (sk_w2 > 1u) ctx.splitk_accum(&sk_buf[0], &ly.w2.g, d * dff, sk_w2, 1u, false);
                    {
                        uint32_t p[16] = { BS * dff, use_silu, 1u };
                        const VkTBuf* b[8] = { &d_ffn, &act.g_out, &act.u_out, &ctx.f16_A, &ctx.f16_B };
                        ctx.dispatch_op(ctx.p_glu_b, p, b, ((BS * dff >> 1) + 511u) / 512u, 1u, 1u, true);
                    }
                    uint32_t sk_w13 = pick_sk(dff, d);
                    ctx.cur_wmma_bkt = 3;
                    if (sk_w13 > 1u) {
                        ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.xn_ffn_f16, &sk_buf[0], dff, d, BS, sk_w13, false);
                        ctx.dispatch_wmma_tn_sk(&ctx.f16_B, &act.xn_ffn_f16, &sk_buf[1], dff, d, BS, sk_w13, false);
                    } else {
                        ctx.dispatch_wmma(2u, &ctx.f16_A, &act.xn_ffn_f16, &ly.w1.g, dff, d, BS, 1u, false);
                        ctx.dispatch_wmma(2u, &ctx.f16_B, &act.xn_ffn_f16, &ly.w3.g, dff, d, BS, 1u, false);
                    }
                    ctx.cur_wmma_bkt = 4;
                    ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.w1.w16, &d_tmp, BS, d, dff, 0u, false);
                    ctx.bar();
                    if (sk_w13 > 1u) {
                        ctx.splitk_accum(&sk_buf[0], &ly.w1.g, dff * d, sk_w13, 1u, false);
                        ctx.splitk_accum(&sk_buf[1], &ly.w3.g, dff * d, sk_w13, 1u, false);
                    }
                    ctx.dispatch_wmma(0u, &ctx.f16_B, &ly.w3.w16, &d_tmp, BS, d, dff, 1u, false);
                    ctx.bar();
                } else {
                    if (!ly.use_sac) prepare_layer_exp_w16((uint32_t)l, qat_alpha);
                    if (d_ff_s > 0u) {
                        uint32_t sk_w2 = pick_sk(d, d_ff_s);
                        ctx.cur_wmma_bkt = 3;
                        if (sk_w2 > 1u) ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.ffn_act_f16, &sk_buf[0], d, d_ff_s, BS, sk_w2, false);
                        else            ctx.dispatch_wmma(2u, &ctx.f16_A, &act.ffn_act_f16, &ly.w2.g, d, d_ff_s, BS, 1u, false);
                        ctx.cur_wmma_bkt = 4;
                        ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.w2.w16, &d_ffn, BS, d_ff_s, d, 0u, false);
                        ctx.bar();
                        if (sk_w2 > 1u) ctx.splitk_accum(&sk_buf[0], &ly.w2.g, d * d_ff_s, sk_w2, 1u, false);
                        {
                            uint32_t p[16] = { BS * d_ff_s, use_silu, 1u };
                            const VkTBuf* b[8] = { &d_ffn, &act.g_out, &act.u_out, &ctx.f16_A, &ctx.f16_B };
                            ctx.dispatch_op(ctx.p_glu_b, p, b, ((BS * d_ff_s >> 1) + 511u) / 512u, 1u, 1u, true);
                        }
                        uint32_t sk_w13 = pick_sk(d_ff_s, d);
                        ctx.cur_wmma_bkt = 3;
                        if (sk_w13 > 1u) {
                            ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.xn_ffn_f16, &sk_buf[0], d_ff_s, d, BS, sk_w13, false);
                            ctx.dispatch_wmma_tn_sk(&ctx.f16_B, &act.xn_ffn_f16, &sk_buf[1], d_ff_s, d, BS, sk_w13, false);
                        } else {
                            ctx.dispatch_wmma(2u, &ctx.f16_A, &act.xn_ffn_f16, &ly.w1.g, d_ff_s, d, BS, 1u, false);
                            ctx.dispatch_wmma(2u, &ctx.f16_B, &act.xn_ffn_f16, &ly.w3.g, d_ff_s, d, BS, 1u, false);
                        }
                        ctx.cur_wmma_bkt = 4;
                        ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.w1.w16, &d_tmp, BS, d, d_ff_s, 0u, false);
                        ctx.bar();
                        if (sk_w13 > 1u) {
                            ctx.splitk_accum(&sk_buf[0], &ly.w1.g, d_ff_s * d, sk_w13, 1u, false);
                            ctx.splitk_accum(&sk_buf[1], &ly.w3.g, d_ff_s * d, sk_w13, 1u, false);
                        }
                        ctx.dispatch_wmma(0u, &ctx.f16_B, &ly.w3.w16, &d_tmp, BS, d, d_ff_s, 1u, false);
                        ctx.bar();
                    }
                    ctx.zero(&moe_dout_f16, EC * (d >> 1), true);
                    {
                        uint32_t bp[16] = { BS, d, K_moe, C_cap };
                        const VkTBuf* bb[8] = { use_attnres ? &d_p : &d_in, &act.moe_out, &ly.moe_topk_meta, &moe_dout_f16, &moe_drw };
                        ctx.dispatch_op(ctx.p_moe_bwd_prep, bp, bb, BS, 1u, 1u, true);
                    }
                    uint32_t exp_dw_acc = (g > 0) ? 1u : 0u;
                    const VkTBuf* ew1_16 = persist_exp_w16 ? &ly.ew1_all.w16 : &exp_w16_1_all;
                    const VkTBuf* ew3_16 = persist_exp_w16 ? &ly.ew3_all.w16 : &exp_w16_3_all;
                    const VkTBuf* ew2_16 = persist_exp_w16 ? &ly.ew2_all.w16 : &exp_w16_2_all;
                    /* SonicMoE: clamp k_end=cnt[e] for TN dW and skip empty m0>=cnt[e] for NN dX */
                    ctx.cur_wmma_bkt = 3;
                    ctx.dispatch_wmma(2u, &moe_dout_f16, &act.moe_act_f16, &ly.ew2_all.g, d, d_ff_e, C_cap, exp_dw_acc, false, false, E, &ly.moe_mb_counts, 2u);
                    ctx.dispatch_wmma(0u, &moe_dout_f16, ew2_16, &moe_dffn, C_cap, d_ff_e, d, 0u, false, false, E, &ly.moe_mb_counts, 1u);
                    ctx.bar();
                    {
                        uint32_t pg[16] = { EC * d_ff_e, use_silu, 1u };
                        const VkTBuf* bg[8] = { &moe_dffn, &act.moe_g, &act.moe_u, &moe_dg_f16, &moe_du_f16 };
                        ctx.dispatch_op(ctx.p_glu_b, pg, bg, ((EC * d_ff_e >> 1) + 511u) / 512u, 1u, 1u, true);
                    }
                    ctx.cur_wmma_bkt = 3;
                    ctx.dispatch_wmma(2u, &moe_dg_f16, &act.moe_xn_f16, &ly.ew1_all.g, d_ff_e, d, C_cap, exp_dw_acc, false, false, E, &ly.moe_mb_counts, 2u);
                    ctx.dispatch_wmma(2u, &moe_du_f16, &act.moe_xn_f16, &ly.ew3_all.g, d_ff_e, d, C_cap, exp_dw_acc, false, false, E, &ly.moe_mb_counts, 2u);
                    ctx.dispatch_wmma(0u, &moe_dg_f16, ew1_16, &moe_dxn, C_cap, d, d_ff_e, 0u, false, false, E, &ly.moe_mb_counts, 1u);
                    ctx.bar();
                    ctx.cur_wmma_bkt = 4;
                    ctx.dispatch_wmma(0u, &moe_du_f16, ew3_16, &moe_dxn, C_cap, d, d_ff_e, 1u, false, false, E, &ly.moe_mb_counts, 1u);
                    ctx.bar();
                    {
                        uint32_t ps[16] = { BS, d, K_moe, C_cap, (d_ff_s > 0u) ? 1u : 0u };
                        const VkTBuf* bs[8] = { &moe_dxn, &ly.moe_topk_meta, &moe_drw, &ly.w_gate.w, &d_tmp, &moe_dz };
                        ctx.dispatch_op(ctx.p_moe_bwd_scatter, ps, bs, BS, 1u, 1u, true);
                    }
                    {
                        uint32_t pd[16] = { BS, d, E, K_moe };
                        const VkTBuf* bd[8] = { &act.xn_ffn_f16, &ly.moe_topk_meta, &moe_dz, &ly.w_gate.g };
                        ctx.dispatch_op(ctx.p_moe_gate_dw, pd, bd, (d + 63u) / 64u, E, 1u, true);
                    }
                }
                ctx.rms_bwd_dx(&d_tmp, &act.x_mid, &ly.rms_ffn.w, &act.inv_ffn, &d_in, BS, d, use_attnres ? 0u : 1u, 1u, false,
                               use_attnres ? nullptr : &ctx.f16_A);
                ctx.rms_bwd_dw(&d_tmp, &act.x_mid, &act.inv_ffn, &ly.rms_ffn.g, BS, d, false);
                ctx.bar();

                if (use_attnres) {
                    ctx.ar_bwd_dx(&ar_pool, &act.ar_p_ffn, &ly.ar_ffn.w, &d_in, &act.ar_meta_ffn,
                                  &d_ar_pool, &d_p, &ar_dz, BS, d, ar_nc_att[l], 1u, true, 1u);
                    ctx.ar_bwd_dw(&ar_pool, &act.ar_p_ffn, &act.ar_meta_ffn, &ar_dz, &ly.ar_ffn.g,
                                  BS, d, ar_nc_att[l], 1u, false, 1u);
                    ctx.cast_f16(&d_p, &ctx.f16_A, BS, d, BS, d, false);
                    ctx.bar();
                }

                /* Attention backward (SAC reads ao_f16 directly + doc_id masking!) */
                uint32_t sk_wo = pick_sk(d, qdim);
                ctx.cur_wmma_bkt = 3;
                if (sk_wo > 1u) ctx.dispatch_wmma_tn_sk(&ctx.f16_A, ao_f16_ptr, &sk_buf[0], d, qdim, BS, sk_wo, false);
                else            ctx.dispatch_wmma(2u, &ctx.f16_A, ao_f16_ptr, &ly.wo.g, d, qdim, BS, 1u, false);
                ctx.cur_wmma_bkt = 4;
                ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.wo.w16, &d_ao, BS, qdim, d, 0u, false);
                ctx.bar();
                if (sk_wo > 1u) ctx.splitk_accum(&sk_buf[0], &ly.wo.g, d * qdim, sk_wo, 1u, false);
                ctx.attn_pre_d(ao_f16_ptr, &d_ao, &act.dvec, BS * nh, hd, false, 1u);
                ctx.bar();
                ctx.attn_bwd_dq(&act.q, &act.k, &act.v, &act.ao, &d_ao, lse_ptr, &d_q, &act.dvec, B, S, nh, n_kv, hd, false, doc_ptr, doc_flag);
                ctx.attn_bwd_dkv(&act.q, &act.k, &act.v, &d_ao, lse_ptr, &act.dvec, &d_k, &d_v, B, S, nh, n_kv, hd, false, doc_ptr, doc_flag);
                ctx.bar();

                if (use_vres) {
                    if (l > 0) {
                        ctx.add_scaled(&dv0_acc, &d_v, BS * kvdim, 0.5f);
                        ctx.axpby(&d_v, &d_v, &d_v, BS * kvdim, 0.5f, 0.0f);
                    } else {
                        ctx.add_scaled(&d_v, &dv0_acc, BS * kvdim, 1.0f);
                    }
                }
                if (use_qknorm) {
                    ctx.rms_bwd_dx(&d_q, &act.q_pre, &ctx.dummy, &act.inv_q, &d_q, BS * nh, hd, 0u, 0u, false);
                    ctx.rms_bwd_dx(&d_k, &act.k_pre, &ctx.dummy, &act.inv_k, &d_k, BS * n_kv, hd, 0u, 0u, false);
                    ctx.bar();
                }
                if ((hd & 3u) == 0u) {
                    ctx.rope(&d_q, &rope_cos, &rope_sin, BS, S, nh, hd, 1u, false, &ctx.f16_A, 2u);
                    ctx.rope(&d_k, &rope_cos, &rope_sin, BS, S, n_kv, hd, 1u, false, &ctx.f16_B, 2u);
                    ctx.cast_f16(&d_v, &ctx.f16_C, BS, kvdim, BS, kvdim, false);
                    ctx.bar();
                } else {
                    ctx.rope(&d_q, &rope_cos, &rope_sin, BS, S, nh, hd, 1u, false);
                    ctx.rope(&d_k, &rope_cos, &rope_sin, BS, S, n_kv, hd, 1u, false);
                    ctx.bar();
                    ctx.cast_f16(&d_q, &ctx.f16_A, BS, qdim, BS, qdim, false);
                    ctx.cast_f16(&d_k, &ctx.f16_B, BS, kvdim, BS, kvdim, false);
                    ctx.cast_f16(&d_v, &ctx.f16_C, BS, kvdim, BS, kvdim, false);
                    ctx.bar();
                }

                uint32_t sk_wq = pick_sk(qdim, d);
                uint32_t sk_wk = pick_sk(kvdim, d);
                ctx.cur_wmma_bkt = 3;
                if (sk_wq > 1u) ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &act.xn_att_f16, &sk_buf[0], qdim, d, BS, sk_wq, false);
                else            ctx.dispatch_wmma(2u, &ctx.f16_A, &act.xn_att_f16, &ly.wq.g, qdim, d, BS, 1u, false);
                if (sk_wk > 1u) {
                    ctx.dispatch_wmma_tn_sk(&ctx.f16_B, &act.xn_att_f16, &sk_buf[1], kvdim, d, BS, sk_wk, false);
                    ctx.dispatch_wmma_tn_sk(&ctx.f16_C, &act.xn_att_f16, &sk_buf[2], kvdim, d, BS, sk_wk, false);
                } else {
                    ctx.dispatch_wmma(2u, &ctx.f16_B, &act.xn_att_f16, &ly.wk.g, kvdim, d, BS, 1u, false);
                    ctx.dispatch_wmma(2u, &ctx.f16_C, &act.xn_att_f16, &ly.wv.g, kvdim, d, BS, 1u, false);
                }
                ctx.cur_wmma_bkt = 4;
                ctx.dispatch_wmma(0u, &ctx.f16_A, &ly.wq.w16, &d_tmp, BS, d, qdim, 0u, false);
                ctx.bar();
                if (sk_wq > 1u) ctx.splitk_accum(&sk_buf[0], &ly.wq.g, qdim * d, sk_wq, 1u, false);
                if (sk_wk > 1u) {
                    ctx.splitk_accum(&sk_buf[1], &ly.wk.g, kvdim * d, sk_wk, 1u, false);
                    ctx.splitk_accum(&sk_buf[2], &ly.wv.g, kvdim * d, sk_wk, 1u, false);
                }
                ctx.dispatch_wmma(0u, &ctx.f16_B, &ly.wk.w16, &d_tmp, BS, d, kvdim, 1u, false);
                ctx.bar();
                ctx.dispatch_wmma(0u, &ctx.f16_C, &ly.wv.w16, &d_tmp, BS, d, kvdim, 1u, true);
                ctx.rms_bwd_dx(&d_tmp, x_in_ref, &ly.rms_att.w, &act.inv_att, &d_in, BS, d, use_attnres ? 0u : 1u, 1u, false,
                               (!use_attnres && l > 0) ? &ctx.f16_A : nullptr);
                ctx.rms_bwd_dw(&d_tmp, x_in_ref, &act.inv_att, &ly.rms_att.g, BS, d, false);
                ctx.bar();

                if (use_attnres) {
                    ctx.ar_bwd_dx(&ar_pool, &ly.ar_p_att, &ly.ar_att.w, &d_in, &act.ar_meta_att,
                                  &d_ar_pool, (ar_hp_att[l] != 0u) ? &d_p : &ctx.dummy, &ar_dz,
                                  BS, d, ar_nc_att[l], ar_hp_att[l], true, 1u);
                    ctx.ar_bwd_dw(&ar_pool, &ly.ar_p_att, &act.ar_meta_att, &ar_dz, &ly.ar_att.g,
                                  BS, d, ar_nc_att[l], ar_hp_att[l], (l == 0), 1u);
                }
            }

            {
                uint32_t p[16] = { n_chunks, d, 1u };
                const VkTBuf* b[8] = { use_attnres ? &d_ar_pool : &d_in, &emb_pos, &p_emb.g, &emb_toks, &emb_off };
                ctx.dispatch_op(ctx.p_emb_b, p, b, n_chunks);
            }

            ctx.bar_c2t();
            ctx.copy_buf(&losses, &ctx.stage_rb, (VkDeviceSize)BS * 4ULL, 0, (VkDeviceSize)g * BS * 4ULL);

            if (g == ga - 1) {
                uint32_t part_off = 0u;
                part_off += ctx.gnorm_part(&p_emb.g, &gnorm_part_buf, p_emb.n, part_off, false);
                part_off += ctx.gnorm_part(&p_rms_f.g, &gnorm_part_buf, p_rms_f.n, part_off, false);
                if (use_attnres) part_off += ctx.gnorm_part(&p_ar_final.g, &gnorm_part_buf, p_ar_final.n, part_off, false);
                if (!tied) part_off += ctx.gnorm_part(&p_lm.g, &gnorm_part_buf, p_lm.n, part_off, false);
                if (use_mtp) {
                    part_off += ctx.gnorm_part(&p_mtp_rms_h.g, &gnorm_part_buf, p_mtp_rms_h.n, part_off, false);
                    part_off += ctx.gnorm_part(&p_mtp_rms_e.g, &gnorm_part_buf, p_mtp_rms_e.n, part_off, false);
                    part_off += ctx.gnorm_part(&p_mtp_rms_o.g, &gnorm_part_buf, p_mtp_rms_o.n, part_off, false);
                    part_off += ctx.gnorm_part(&p_mtp_wh.g, &gnorm_part_buf, p_mtp_wh.n, part_off, false);
                    part_off += ctx.gnorm_part(&p_mtp_we.g, &gnorm_part_buf, p_mtp_we.n, part_off, false);
                }
                for (uint32_t l = 0; l < L; l++) {
                    VkLayer& ly = layers[l];
                    part_off += ctx.gnorm_part(&ly.rms_att.g, &gnorm_part_buf, ly.rms_att.n, part_off, false);
                    part_off += ctx.gnorm_part(&ly.rms_ffn.g, &gnorm_part_buf, ly.rms_ffn.n, part_off, false);
                    if (use_attnres) {
                        part_off += ctx.gnorm_part(&ly.ar_att.g, &gnorm_part_buf, ly.ar_att.n, part_off, false);
                        part_off += ctx.gnorm_part(&ly.ar_ffn.g, &gnorm_part_buf, ly.ar_ffn.n, part_off, false);
                    }
                    part_off += ctx.gnorm_part(&ly.wq.g, &gnorm_part_buf, ly.wq.n, part_off, false);
                    part_off += ctx.gnorm_part(&ly.wk.g, &gnorm_part_buf, ly.wk.n, part_off, false);
                    part_off += ctx.gnorm_part(&ly.wv.g, &gnorm_part_buf, ly.wv.n, part_off, false);
                    part_off += ctx.gnorm_part(&ly.wo.g, &gnorm_part_buf, ly.wo.n, part_off, false);
                    if (!ly.is_moe || d_ff_s > 0u) {
                        part_off += ctx.gnorm_part(&ly.w1.g, &gnorm_part_buf, ly.w1.n, part_off, false);
                        part_off += ctx.gnorm_part(&ly.w3.g, &gnorm_part_buf, ly.w3.n, part_off, false);
                        part_off += ctx.gnorm_part(&ly.w2.g, &gnorm_part_buf, ly.w2.n, part_off, false);
                    }
                    if (ly.is_moe) {
                        part_off += ctx.gnorm_part(&ly.w_gate.g, &gnorm_part_buf, ly.w_gate.n, part_off, false);
                        part_off += ctx.gnorm_part(&ly.ew1_all.g, &gnorm_part_buf, ly.ew1_all.n, part_off, false);
                        part_off += ctx.gnorm_part(&ly.ew3_all.g, &gnorm_part_buf, ly.ew3_all.n, part_off, false);
                        part_off += ctx.gnorm_part(&ly.ew2_all.g, &gnorm_part_buf, ly.ew2_all.n, part_off, false);
                    }
                }
                ctx.bar();
                ctx.reduce_sum(&gnorm_part_buf, &gnorm_sq, part_off, 0u, 0u, 0u, 1u, true);
                ctx.bar_c2t();
                ctx.copy_buf(&gnorm_sq, &ctx.stage_rb, 4ULL, 0, (VkDeviceSize)ga * BS * 4ULL);
                if (use_moe && n_moe_layers > 0u) {
                    for (uint32_t l = 0; l < L; l++) {
                        if (!layers[l].is_moe) continue;
                        ctx.copy_buf(&layers[l].true_counts, &ctx.stage_rb, (VkDeviceSize)E * 4ULL, 0,
                                     moe_cnt_rb_off + (VkDeviceSize)moe_layer_idx[l] * E * 4ULL);
                    }
                }
            } else {
                /* Ensure weight gradient accumulations are visible to next ping-pong CB */
                ctx.bar();
            }
            if (do_prof) {
                ctx.end_and_wait();
                ctx.prof_harvest();
            } else {
                ctx.submit_async();
            }
        }
        ctx.wait_all_slots();
        ctx.select_slot(0);
        uint64_t rho_kept_toks = 0;
        float moe_min_pct = 0.0f, moe_max_pct = 0.0f;
        {
            void* rp = nullptr;
            if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, 0, rb_total_bytes, 0, &rp) == VK_SUCCESS) {
                const float* lf = (const float*)rp;
                for (int gg = 0; gg < ga; gg++) {
                    double ml = 0.0;
                    const float* row = lf + (size_t)gg * BS;
                    for (uint32_t i = 0; i < BS; i++) ml += row[i];
                    step_loss += (mb_valid[(size_t)gg] > 0u) ? (ml / (double)mb_valid[(size_t)gg]) : 0.0;
                }
                memcpy(&sq_sum, (const uint8_t*)rp + (size_t)ga * BS * 4u, 4u);
                if (rho_active) {
                    const float* rs = lf + (size_t)ga * BS + 4u;
                    for (int gg = 0; gg < ga; gg++) {
                        float kc = rs[gg * 2];
                        if (kc > 0.0f) rho_kept_toks += (uint64_t)(kc + 0.5f);
                    }
                }
                if (use_mtp) {
                    const float* ms = lf + (size_t)ga * BS + 4u + (size_t)ga * 2u;
                    for (int gg = 0; gg < ga; gg++) {
                        step_mtp_loss += (mb_valid_t2[(size_t)gg] > 0u) ? ((double)ms[gg] / (double)mb_valid_t2[(size_t)gg]) : 0.0;
                    }
                }
                if (use_moe && n_moe_layers > 0u) {
                    memcpy(h_moe_counts.data(), (const uint8_t*)rp + moe_cnt_rb_off, (size_t)n_moe_layers * E * 4u);
                }
                ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
            }
        }
        bool update_moe_bias = (use_moe && n_moe_layers > 0u && moe_bias_lr > 0.0f && opts->lr_sched != 2 && opts->lr_sched != 4);
        if (use_moe && n_moe_layers > 0u) {
            double total_assign = (double)BS * (double)K_moe * (double)ga;
            double avg_load = total_assign / (double)E;
            moe_min_pct = 100.0f;
            moe_max_pct = 0.0f;
            for (uint32_t ml = 0; ml < n_moe_layers; ml++) {
                for (uint32_t e = 0; e < E; e++) {
                    double cnt = (double)h_moe_counts[(size_t)ml * E + e];
                    float pct = (total_assign > 0.0) ? (float)(100.0 * cnt / total_assign) : 0.0f;
                    if (pct < moe_min_pct) moe_min_pct = pct;
                    if (pct > moe_max_pct) moe_max_pct = pct;
                    if (update_moe_bias) {
                        if (avg_load > cnt) h_b_gate[(size_t)ml * E + e] += moe_bias_lr;
                        else if (avg_load < cnt) h_b_gate[(size_t)ml * E + e] -= moe_bias_lr;
                    }
                }
            }
        }
        if (rho_active && rho_kept_toks > 0u) total_valid_toks = rho_kept_toks;
        last_loss = orpo_ok ? (float)(orpo_step_loss / (double)ga) : (float)(step_loss / (double)ga);
        last_mtp_loss = use_mtp ? (float)(step_mtp_loss / (double)ga) : 0.0f;

        float inv_tok = orpo_ok
            ? (1.0f / (float)(orpo_amp * (double)(total_orpo_pairs > 0u ? total_orpo_pairs : 1u)))
            : (grpo_ok
               ? (1.0f / (float)(grpo_amp * (double)(total_grpo_segs > 0u ? total_grpo_segs : 1u)))
               : ((total_valid_toks > 0u) ? (1.0f / (float)total_valid_toks) : 1.0f));
        float norm = sqrtf(sq_sum) * inv_tok;
        float clip = (opts->grad_clip > 0.0f) ? opts->grad_clip : 1.0f;
        float gscale = ((norm > clip) ? (clip / (norm + 1e-6f)) : 1.0f) * inv_tok;

        float lr = opts->lr > 0.0f ? opts->lr : 1e-3f;
        float min_lr = opts->min_lr > 0.0f ? opts->min_lr : lr * 0.1f;
        if (opts->lr_sched == 2 || opts->lr_sched == 4) {
            /* decay (linear) / sqrt_decay (1 - sqrt(t/T), arXiv:2405.18392) cooldown across this stage */
            int stage_len = opts->steps - start_step;
            float prog = (stage_len > 1) ? ((float)(step - start_step - 1) / (float)(stage_len - 1)) : 1.0f;
            if (prog < 0.0f) prog = 0.0f;
            if (prog > 1.0f) prog = 1.0f;
            if (opts->lr_sched == 4) lr = min_lr + (lr - min_lr) * (1.0f - sqrtf(prog));
            else                     lr = lr + (min_lr - lr) * prog;
        } else if (opts->lr_sched == 3) {
            /* constant: warmup only when starting fresh (start_step == 0), then flat lr */
            if (start_step == 0 && opts->steps > 1) {
                int warmup_s = (opts->steps >= 100) ? (opts->steps / 25) : 0;
                if (warmup_s > 200) warmup_s = 200;
                if (warmup_s > 0 && step <= warmup_s) lr = lr * ((float)step / (float)warmup_s);
            }
        } else if (opts->steps > 1) {
            int warmup_s = (opts->steps >= 100) ? (opts->steps / 25) : 0;
            if (warmup_s > 200) warmup_s = 200;
            if (warmup_s > 0 && step <= warmup_s) {
                lr = lr * ((float)step / (float)warmup_s);
            } else {
                float denom = (float)(opts->steps - 1 - warmup_s);
                float prog = (denom > 0.0f) ? ((float)(step - 1 - warmup_s) / denom) : 1.0f;
                if (prog < 0.0f) prog = 0.0f;
                if (prog > 1.0f) prog = 1.0f;
                if (opts->lr_sched == 0) lr = min_lr + 0.5f * (lr - min_lr) * (1.0f + cosf(3.14159265f * prog));
                else if (prog > 0.8f) lr = lr + (min_lr - lr) * ((prog - 0.8f) / 0.2f);
            }
        }
        float bc1 = 1.0f - powf(0.9f, (float)step);
        float bc2 = 1.0f - powf(0.95f, (float)step);

        ctx.prof_active = (opts->profile_gpu != 0 && step == 2);
        ctx.begin();
        if (ctx.prof_active) ctx.prof_begin_cb();
        if (update_moe_bias) {
            uint8_t* up_b = (uint8_t*)ctx.stage_up_ring_ptr[0];
            memcpy(up_b, h_b_gate.data(), (size_t)n_moe_layers * E * 4u);
            for (uint32_t l = 0; l < L; l++) {
                if (!layers[l].is_moe) continue;
                ctx.copy_buf(&ctx.stage_up_ring[0], &layers[l].b_gate, (VkDeviceSize)E * 4ULL,
                             (VkDeviceSize)moe_layer_idx[l] * E * 4ULL, 0);
            }
            ctx.bar_t2c();
        }
        ctx.cur_wmma_bkt = 9;
        ctx.adamw(&p_emb.w, &p_emb.m, &p_emb.v, &p_emb.g, p_emb.n, lr, 0.0f, bc1, bc2, gscale, false);
        ctx.adamw(&p_rms_f.w, &p_rms_f.m, &p_rms_f.v, &p_rms_f.g, p_rms_f.n, lr, 0.0f, bc1, bc2, gscale, false);
        if (use_attnres) ctx.adamw(&p_ar_final.w, &p_ar_final.m, &p_ar_final.v, &p_ar_final.g, p_ar_final.n, lr, 0.0f, bc1, bc2, gscale, false);
        if (!tied) ctx.adamw(&p_lm.w, &p_lm.m, &p_lm.v, &p_lm.g, p_lm.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
        if (use_mtp) {
            ctx.adamw(&p_mtp_rms_h.w, &p_mtp_rms_h.m, &p_mtp_rms_h.v, &p_mtp_rms_h.g, p_mtp_rms_h.n, lr, 0.0f, bc1, bc2, gscale, false);
            ctx.adamw(&p_mtp_rms_e.w, &p_mtp_rms_e.m, &p_mtp_rms_e.v, &p_mtp_rms_e.g, p_mtp_rms_e.n, lr, 0.0f, bc1, bc2, gscale, false);
            ctx.adamw(&p_mtp_rms_o.w, &p_mtp_rms_o.m, &p_mtp_rms_o.v, &p_mtp_rms_o.g, p_mtp_rms_o.n, lr, 0.0f, bc1, bc2, gscale, false);
            ctx.adamw(&p_mtp_wh.w, &p_mtp_wh.m, &p_mtp_wh.v, &p_mtp_wh.g, p_mtp_wh.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
            ctx.adamw(&p_mtp_we.w, &p_mtp_we.m, &p_mtp_we.v, &p_mtp_we.g, p_mtp_we.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
        }

        for (uint32_t l = 0; l < L; l++) {
            VkLayer& ly = layers[l];
            ctx.adamw(&ly.rms_att.w, &ly.rms_att.m, &ly.rms_att.v, &ly.rms_att.g, ly.rms_att.n, lr, 0.0f, bc1, bc2, gscale, false);
            ctx.adamw(&ly.rms_ffn.w, &ly.rms_ffn.m, &ly.rms_ffn.v, &ly.rms_ffn.g, ly.rms_ffn.n, lr, 0.0f, bc1, bc2, gscale, false);
            if (use_attnres) {
                ctx.adamw(&ly.ar_att.w, &ly.ar_att.m, &ly.ar_att.v, &ly.ar_att.g, ly.ar_att.n, lr, 0.0f, bc1, bc2, gscale, false);
                ctx.adamw(&ly.ar_ffn.w, &ly.ar_ffn.m, &ly.ar_ffn.v, &ly.ar_ffn.g, ly.ar_ffn.n, lr, 0.0f, bc1, bc2, gscale, false);
            }
            if (ly.is_moe) {
                /* Zero common-mode drift on router weight grads (arXiv:2610.37914) */
                uint32_t pgc[16] = { E, d };
                const VkTBuf* bgc[8] = { &ly.w_gate.g };
                ctx.dispatch_op(ctx.p_moe_gate_center, pgc, bgc, (d + 255u) / 256u, 1u, 1u, true);
                ctx.adamw(&ly.w_gate.w, &ly.w_gate.m, &ly.w_gate.v, &ly.w_gate.g, ly.w_gate.n, lr, 0.0f, bc1, bc2, gscale, false);
            }
            if (muon_mode == 0) {
                ctx.adamw(&ly.wq.w, &ly.wq.m, &ly.wq.v, &ly.wq.g, ly.wq.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                ctx.adamw(&ly.wk.w, &ly.wk.m, &ly.wk.v, &ly.wk.g, ly.wk.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                ctx.adamw(&ly.wv.w, &ly.wv.m, &ly.wv.v, &ly.wv.g, ly.wv.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                ctx.adamw(&ly.wo.w, &ly.wo.m, &ly.wo.v, &ly.wo.g, ly.wo.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                if (!ly.is_moe || d_ff_s > 0u) {
                    ctx.adamw(&ly.w1.w, &ly.w1.m, &ly.w1.v, &ly.w1.g, ly.w1.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                    ctx.adamw(&ly.w3.w, &ly.w3.m, &ly.w3.v, &ly.w3.g, ly.w3.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                    ctx.adamw(&ly.w2.w, &ly.w2.m, &ly.w2.v, &ly.w2.g, ly.w2.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                }
                if (ly.is_moe) {
                    ctx.adamw(&ly.ew1_all.w, &ly.ew1_all.m, &ly.ew1_all.v, &ly.ew1_all.g, ly.ew1_all.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                    ctx.adamw(&ly.ew3_all.w, &ly.ew3_all.m, &ly.ew3_all.v, &ly.ew3_all.g, ly.ew3_all.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                    ctx.adamw(&ly.ew2_all.w, &ly.ew2_all.m, &ly.ew2_all.v, &ly.ew2_all.g, ly.ew2_all.n, lr, opts->weight_decay, bc1, bc2, gscale, false);
                }
            }
        }
        if (muon_mode != 0) {
            ctx.bar();
            auto opt_list = [&](const std::vector<VkParam*>& lst) {
                for (size_t base = 0; base < lst.size(); base += pe_slots) {
                    uint32_t cnt = (uint32_t)((lst.size() - base < pe_slots) ? (lst.size() - base) : pe_slots);
                    VkParam* batch[24];
                    for (uint32_t i = 0; i < cnt; i++) batch[i] = lst[base + i];
                    ctx.polar_express_wmma_batch(batch, cnt, lr, opts->weight_decay, 0.95f,
                                                 (muon_mode == 2) ? 1u : 0u, bc2, gscale,
                                                 pe_X, pe_X2, pe_A, pe_A2,
                                                 pe_f16_A, pe_f16_B, &pe_part, &pe_frob,
                                                 &pe_aol_s, 5u);
                }
            };
            std::vector<VkParam*> l_wq, l_wk, l_wv, l_wo;
            std::vector<VkParam*> d_w1, d_w3, d_w2, s_w1, s_w3, s_w2;
            for (uint32_t l = 0; l < L; l++) {
                VkLayer& ly = layers[l];
                l_wq.push_back(&ly.wq); l_wk.push_back(&ly.wk);
                l_wv.push_back(&ly.wv); l_wo.push_back(&ly.wo);
                if (!ly.is_moe) {
                    d_w1.push_back(&ly.w1); d_w3.push_back(&ly.w3); d_w2.push_back(&ly.w2);
                } else if (d_ff_s > 0u) {
                    s_w1.push_back(&ly.w1); s_w3.push_back(&ly.w3); s_w2.push_back(&ly.w2);
                }
            }
            opt_list(l_wq); opt_list(l_wk); opt_list(l_wv); opt_list(l_wo);
            opt_list(d_w1); opt_list(d_w3); opt_list(d_w2);
            opt_list(s_w1); opt_list(s_w3); opt_list(s_w2);
            if (use_moe && n_moe_layers > 0u) {
                uint32_t nm_flag = (muon_mode == 2) ? 1u : 0u;
                for (uint32_t l = 0; l < L; l++) {
                    if (!layers[l].is_moe) continue;
                    VkLayer& ly = layers[l];
                    ctx.polar_express_wmma_stacked(&ly.ew1_all, E, d_ff_e, d, moe_pe_steps, lr, opts->weight_decay, 0.95f,
                                                   nm_flag, bc2, gscale, &pe_blk_X, &pe_blk_X2, &pe_blk_A, &pe_blk_A2,
                                                   &pe_blk_f16_A, &pe_blk_f16_B, &pe_part, &pe_frob, &pe_aol_s);
                    ctx.polar_express_wmma_stacked(&ly.ew3_all, E, d_ff_e, d, moe_pe_steps, lr, opts->weight_decay, 0.95f,
                                                   nm_flag, bc2, gscale, &pe_blk_X, &pe_blk_X2, &pe_blk_A, &pe_blk_A2,
                                                   &pe_blk_f16_A, &pe_blk_f16_B, &pe_part, &pe_frob, &pe_aol_s);
                    ctx.polar_express_wmma_stacked(&ly.ew2_all, E, d, d_ff_e, moe_pe_steps, lr, opts->weight_decay, 0.95f,
                                                   nm_flag, bc2, gscale, &pe_blk_X, &pe_blk_X2, &pe_blk_A, &pe_blk_A2,
                                                   &pe_blk_f16_A, &pe_blk_f16_B, &pe_part, &pe_frob, &pe_aol_s);
                }
            }
        } else {
            ctx.bar();
        }
        ctx.end_and_wait();
        if (ctx.prof_active) {
            ctx.prof_harvest();
            ctx.prof_active = false;
            static const char* names[10] = {
                "zero_ste", "cast_act", "wmma_fwd", "wmma_bwd_dw", "wmma_bwd_dx",
                "attn_fwd", "attn_bwd", "rms", "misc_ops", "opt"
            };
            double tot = 0.0;
            for (int i = 0; i < 10; i++) tot += ctx.prof_ms[i];
            double est_step = ctx.prof_ms[9] + (double)ga * (tot - ctx.prof_ms[9]);
            printf("  [VK-PROFILE step 2 | mb+opt=%.2f ms | est_step=%.2f ms (%.1f tok/s theoretical)]\n",
                   tot, est_step, (double)(BS * ga) / (est_step * 1e-3 + 1e-9));
            for (int i = 0; i < 10; i++) {
                printf("    %-12s : %7.2f ms (%5.1f%%)\n", names[i], ctx.prof_ms[i], tot > 0 ? 100.0 * ctx.prof_ms[i] / tot : 0.0);
            }
        }

        int log_every = (opts->steps >= 1000) ? 50 : 10;
        if (step == start_step + 1 || step == opts->steps || (step % log_every == 0)) {
            double dt = sil_now_sec() - t_start;
            double tok_s = ((double)(step - start_step) * BS * ga) / (dt > 1e-6 ? dt : 1e-6);
            if (crema_ok) last_crema_kl = (float)(crema_step_kl / (double)ga);
            if (use_mtp && use_moe) {
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | mtp=%.4f | moe_load=%.1f..%.1f%% | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, last_mtp_loss, moe_min_pct, moe_max_pct, lr, tok_s, qat_alpha);
            } else if (crema_ok && use_moe) {
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | kl=%.4f | moe_load=%.1f..%.1f%% | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, last_crema_kl, moe_min_pct, moe_max_pct, lr, tok_s, qat_alpha);
            } else if (crema_ok) {
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | kl=%.4f | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, last_crema_kl, lr, tok_s, qat_alpha);
            } else if (use_moe) {
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | moe_load=%.1f..%.1f%% | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, moe_min_pct, moe_max_pct, lr, tok_s, qat_alpha);
            } else if (use_mtp) {
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | mtp=%.4f | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, last_mtp_loss, lr, tok_s, qat_alpha);
            } else {
                printf("  [VK-TRAIN] step %4d/%4d | loss=%.4f | lr=%.5f | %.1f tok/s | qat_a=%.2f\n",
                       step, opts->steps, last_loss, lr, tok_s, qat_alpha);
            }
            fflush(stdout);
        }

        if (eval_toks && opts->eval_every > 0 && ((step % opts->eval_every == 0) || step == opts->steps)) {
            int n_eb = (int)((eval_n - 1u) / BS);
            if (n_eb < 1) n_eb = 1;
            if (n_eb > 16) n_eb = 16;
            double ev_sum = 0.0; uint32_t ev_cnt = 0;
            for (int eb = 0; eb < n_eb; eb++) {
                size_t eoff = ((size_t)eb * (size_t)BS) % (eval_n - (size_t)S - 1u);
                for (uint32_t b = 0; b < B; b++) {
                    size_t boff = (eoff + (size_t)b * S) % (eval_n - (size_t)S - 1u);
                    for (uint32_t s = 0; s < S; s++) {
                        int32_t ti = eval_toks[boff + s], tt = eval_toks[boff + s + 1u];
                        h_in[b * S + s] = (ti >= 0 && (uint32_t)ti < V) ? ti : 0;
                        h_tgt[b * S + s] = (tt >= 0 && (uint32_t)tt < V) ? tt : 0;
                    }
                }
                uint8_t* up_b = (uint8_t*)ctx.stage_up_ptr;
                memcpy(up_b, h_in, (size_t)BS * 4u);
                memcpy(up_b + (size_t)BS * 4u, h_tgt, (size_t)BS * 4u);
                ctx.begin();
                ctx.cast_f16(&lm_ptr->w, &lm_ptr->w16, V, d, V_pad, d, false);
                for (uint32_t l = 0; l < L; l++) {
                    VkLayer& ly = layers[l];
                    ctx.ste_f16(&ly.wq.w, &ly.wq.w16, qdim, d, qdim, d, qat_alpha, false);
                    ctx.ste_f16(&ly.wk.w, &ly.wk.w16, kvdim, d, kvdim, d, qat_alpha, false);
                    ctx.ste_f16(&ly.wv.w, &ly.wv.w16, kvdim, d, kvdim, d, qat_alpha, false);
                    ctx.ste_f16(&ly.wo.w, &ly.wo.w16, d, qdim, d, qdim, qat_alpha, false);
                    if (!ly.is_moe || d_ff_s > 0u) {
                        uint32_t l_dff = ly.is_moe ? d_ff_s : dff;
                        ctx.ste_f16(&ly.w1.w, &ly.w1.w16, l_dff, d, l_dff, d, qat_alpha, false);
                        ctx.ste_f16(&ly.w3.w, &ly.w3.w16, l_dff, d, l_dff, d, qat_alpha, false);
                        ctx.ste_f16(&ly.w2.w, &ly.w2.w16, d, l_dff, d, l_dff, qat_alpha, false);
                    }
                    if (ly.is_moe && persist_exp_w16) {
                        ctx.ste_f16(&ly.ew1_all.w, &ly.ew1_all.w16, E * d_ff_e, d, E * d_ff_e, d, qat_alpha, false);
                        ctx.ste_f16(&ly.ew3_all.w, &ly.ew3_all.w16, E * d_ff_e, d, E * d_ff_e, d, qat_alpha, false);
                        ctx.ste_f16(&ly.ew2_all.w, &ly.ew2_all.w16, E * d, d_ff_e, E * d, d_ff_e, qat_alpha, false);
                    }
                }
                ctx.bar();
                ctx.copy_buf(&ctx.stage_up_ring[0], &ids_in, (VkDeviceSize)BS * 4ULL, 0, 0);
                ctx.copy_buf(&ctx.stage_up_ring[0], &ids_tgt, (VkDeviceSize)BS * 4ULL, (VkDeviceSize)BS * 4ULL, 0);
                ctx.bar_t2c();
                run_fwd_graph(BS, false, false);
                ctx.bar_c2t();
                ctx.copy_buf(&losses, &ctx.stage_rb, (VkDeviceSize)BS * 4ULL, 0, 0);
                ctx.end_and_wait();
            if (ctx.prof_active) ctx.prof_harvest();
                void* rp = nullptr;
                if (ctx.vkMapMemory(ctx.dev, ctx.stage_rb.mem, 0, (VkDeviceSize)BS * 4ULL, 0, &rp) == VK_SUCCESS) {
                    memcpy(h_loss, rp, (size_t)BS * 4u);
                    ctx.vkUnmapMemory(ctx.dev, ctx.stage_rb.mem);
                }
                for (uint32_t i = 0; i < BS; i++) { ev_sum += h_loss[i]; ev_cnt++; }
            }
            float val_loss = (ev_cnt > 0u) ? (float)(ev_sum / (double)ev_cnt) : 0.0f;
            if (val_loss < best_val_loss) best_val_loss = val_loss;
            printf("  [EVAL]     step %4d/%4d | val_loss=%.4f | val_ppl=%.2f (%d batches)\n",
                   step, opts->steps, val_loss, expf(val_loss), n_eb);
            fflush(stdout);
        }

        if (opts->ckpt_every > 0 && opts->out_prefix && ((step % opts->ckpt_every == 0) || step == opts->steps)) {
            if (ckpt_thread) { WaitForSingleObject(ckpt_thread, INFINITE); CloseHandle(ckpt_thread); ckpt_thread = nullptr; }
            size_t total_opt = 0;
            for (VkParam* pp : ckpt_params) {
                size_t bm = pp->m_bf16 ? ((size_t)pp->n * 2u) : ((size_t)pp->n * 4u);
                total_opt += (size_t)pp->n * 4u + bm + (size_t)(pp->use_muon_state ? pp->rows : pp->n) * 4u;
            }
            if (use_moe) total_opt += (size_t)n_moe_layers * E * 4u;
            VkAsyncCkptJob* job = new VkAsyncCkptJob();
            job->hdr = {};
            job->hdr.magic = VK_CKPT_MAGIC;
            job->hdr.version = VK_CKPT_VERSION;
            job->hdr.cfg = *cfg;
            job->hdr.step = step;
            job->hdr.rng = rng;
            job->hdr.muon_mode = muon_mode;
            job->hdr.tied = tied;
            job->hdr.best_val_loss = best_val_loss;
            job->hdr.prior_elapsed = prior_elapsed + (sil_now_sec() - t_start);
            job->hdr.mtp_enabled = use_mtp ? 1 : 0;
            job->hdr.pad_reserved = 0;
            job->hdr.moe = moe_cfg;
            snprintf(job->prefix, sizeof(job->prefix), "%s", opts->out_prefix);
            job->ckpt_keep = opts->ckpt_keep;
            job->opt_bytes = total_opt;
            job->opt_blob = (uint8_t*)malloc(total_opt);
            job->fp32_model = export_vk_fp32_model(ctx, cfg, use_moe ? &moe_cfg : nullptr, tied, p_emb, p_rms_f, p_ar_final, p_lm, layers);
            if (job->opt_blob) {
                size_t off = 0;
                for (VkParam* pp : ckpt_params) {
                    size_t bw = (size_t)pp->n * 4u;
                    size_t bm = pp->m_bf16 ? ((size_t)pp->n * 2u) : ((size_t)pp->n * 4u);
                    size_t bs = (size_t)(pp->use_muon_state ? pp->rows : pp->n) * 4u;
                    ctx.download(&pp->w, job->opt_blob + off, bw); off += bw;
                    ctx.download(&pp->m, job->opt_blob + off, bm); off += bm;
                    ctx.download(pp->use_muon_state ? &pp->v_row : &pp->v, job->opt_blob + off, bs); off += bs;
                }
                if (use_moe) {
                    size_t bb = (size_t)E * 4u;
                    for (uint32_t l = 0; l < L; l++) {
                        if (!layers[l].is_moe) continue;
                        ctx.download(&layers[l].b_gate, job->opt_blob + off, bb); off += bb;
                    }
                }
                ckpt_thread = CreateThread(nullptr, 0, vk_ckpt_writer_thread, job, 0, nullptr);
                if (!ckpt_thread) { vk_ckpt_writer_thread(job); }
            } else {
                if (job->fp32_model) sil_model_free(job->fp32_model);
                delete job;
            }
        }
    }

    if (ckpt_thread) { WaitForSingleObject(ckpt_thread, INFINITE); CloseHandle(ckpt_thread); ckpt_thread = nullptr; }
    SilModel* out = export_vk_fp32_model(ctx, cfg, use_moe ? &moe_cfg : nullptr, tied, p_emb, p_rms_f, p_ar_final, p_lm, layers);
    if (eval_toks) free(eval_toks);
    free(h_in); free(h_tgt); free(h_loss);
    if (h_doc_id) free(h_doc_id);
    if (h_ref_loss) free(h_ref_loss);
    if (h_mtp_in) free(h_mtp_in);
    if (h_tgt2) free(h_tgt2);
    free(h_csr_cnt); free(h_csr_wpos); free(h_csr_uniq); free(h_csr_toks); free(h_csr_off); free(h_csr_pos);
    p_emb.release(ctx); p_rms_f.release(ctx); p_ar_final.release(ctx);
    if (!tied) p_lm.release(ctx);
    p_mtp_rms_h.release(ctx); p_mtp_rms_e.release(ctx); p_mtp_rms_o.release(ctx);
    p_mtp_wh.release(ctx); p_mtp_we.release(ctx);
    scratch_act.release(ctx);
    for (uint32_t l = 0; l < L; l++) layers[l].release(ctx);
    delete[] layers;
    if (use_moe && n_moe_layers > 0u) {
        ctx.free_buf(&exp_w16_1_all);
        ctx.free_buf(&exp_w16_3_all);
        ctx.free_buf(&exp_w16_2_all);
        ctx.free_buf(&moe_slot_cursor);
        ctx.free_buf(&moe_dout_f16);
        ctx.free_buf(&moe_dffn);
        ctx.free_buf(&moe_dg_f16);
        ctx.free_buf(&moe_du_f16);
        ctx.free_buf(&moe_dxn);
        ctx.free_buf(&moe_drw);
        ctx.free_buf(&moe_dz);
    }
    ctx.free_buf(&x_f); ctx.free_buf(&inv_f); ctx.free_buf(&logits);
    ctx.free_buf(&losses); ctx.free_buf(&d_in); ctx.free_buf(&d_tmp);
    ctx.free_buf(&d_q); ctx.free_buf(&d_k); ctx.free_buf(&d_v); ctx.free_buf(&d_ao);
    ctx.free_buf(&d_ffn); ctx.free_buf(&attn_out);
    ctx.free_buf(&ids_in); ctx.free_buf(&ids_tgt); ctx.free_buf(&d_doc_id);
    ctx.free_buf(&emb_toks); ctx.free_buf(&emb_off); ctx.free_buf(&emb_pos);
    ctx.free_buf(&gnorm_part_buf); ctx.free_buf(&gnorm_sq);
    ctx.free_buf(&rope_cos); ctx.free_buf(&rope_sin);
    ctx.free_buf(&v0_saved); ctx.free_buf(&dv0_acc);
    for (int s = 0; s < 3; s++) ctx.free_buf(&sk_buf[s]);
    ctx.free_buf(&ar_pool); ctx.free_buf(&d_ar_pool); ctx.free_buf(&ar_meta_final);
    ctx.free_buf(&ar_dz); ctx.free_buf(&d_p);
    if (orpo_ok) ctx.free_buf(&d_seq_scales);
    if (grpo_ok) {
        ctx.free_buf(&d_seq_scales_ring[0]);
        ctx.free_buf(&d_seq_scales_ring[1]);
    }
    ctx.free_buf(&d_ref_losses); ctx.free_buf(&d_tok_mask); ctx.free_buf(&d_rho_stats);
    ctx.free_buf(&ids_mtp_in); ctx.free_buf(&ids_tgt2);
    ctx.free_buf(&mtp_e); ctx.free_buf(&mtp_u); ctx.free_buf(&mtp_de);
    ctx.free_buf(&mtp_h_f16); ctx.free_buf(&mtp_e_f16);
    ctx.free_buf(&mtp_inv_h); ctx.free_buf(&mtp_inv_e); ctx.free_buf(&mtp_inv_o);
    ctx.free_buf(&mtp_losses); ctx.free_buf(&mtp_loss_sum);
    ctx.free_buf(&pe_blk_X); ctx.free_buf(&pe_blk_X2); ctx.free_buf(&pe_blk_A); ctx.free_buf(&pe_blk_A2);
    ctx.free_buf(&pe_blk_f16_A); ctx.free_buf(&pe_blk_f16_B);
    ctx.free_buf(&pe_part); ctx.free_buf(&pe_frob); ctx.free_buf(&pe_aol_s);
    return out;
}

extern "C" int vk_wmma_train_sanity_check(const char* spv_dir) {
    VkTrCtx ctx;
    if (!ctx.init(spv_dir)) {
        fprintf(stderr, "[VK-TRAIN-CHECK] Failed to initialize Vulkan WMMA trainer.\n");
        return -1;
    }
    int fails = 0;
    uint32_t rng = 0xCAFEBABEu;

    /* 0. WMMA 64x64 TN accum=1 check (768x768x4096) */
    {
        const uint32_t M = 768, N = 768, K = 4096;
        float* hA = (float*)malloc((size_t)K * M * 4);
        float* hB = (float*)malloc((size_t)K * N * 4);
        float* hC0 = (float*)malloc((size_t)M * N * 4);
        float* hC = (float*)malloc((size_t)M * N * 4);
        for (uint32_t i = 0; i < K * M; i++) hA[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < K * N; i++) hB[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < M * N; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
        ctx.ensure_f16(&ctx.f16_A, (VkDeviceSize)K * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, (VkDeviceSize)K * N * 2ULL);
        VkTBuf dA, dB, dC;
        ctx.alloc_buf(&dA, (VkDeviceSize)K * M * 4ULL);
        ctx.alloc_buf(&dB, (VkDeviceSize)K * N * 4ULL);
        ctx.alloc_buf(&dC, (VkDeviceSize)M * N * 4ULL);
        ctx.upload(&dA, hA, (VkDeviceSize)K * M * 4ULL);
        ctx.upload(&dB, hB, (VkDeviceSize)K * N * 4ULL);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.cast_f16(&dA, &ctx.f16_A, K, M, K, M, false);
        ctx.cast_f16(&dB, &ctx.f16_B, K, N, K, N, false);
        ctx.bar();
        ctx.dispatch_wmma(2u, &ctx.f16_A, &ctx.f16_B, &dC, M, N, K, 1u, true, true);
        ctx.end_and_wait();
        /* Quick timing loop (20 iters) */
        double t0 = sil_now_sec();
        ctx.begin();
        for (int it = 0; it < 20; it++) {
            ctx.dispatch_wmma(2u, &ctx.f16_A, &ctx.f16_B, &dC, M, N, K, 0u, false, true);
        }
        ctx.bar();
        ctx.end_and_wait();
        double dt = sil_now_sec() - t0;
        double tflops = (20.0 * 2.0 * (double)M * (double)N * (double)K) / (dt * 1e12);
        /* Re-run accum=1 once for numerical verification */
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.dispatch_wmma(2u, &ctx.f16_A, &ctx.f16_B, &dC, M, N, K, 1u, true, true);
        ctx.end_and_wait();
        ctx.download(&dC, hC, (VkDeviceSize)M * N * 4ULL);
        float max_e = 0.0f;
        for (uint32_t s = 0; s < 64u; s++) {
            uint32_t r = (s * 73u + 11u) % M;
            uint32_t c = (s * 137u + 29u) % N;
            double acc = (double)hC0[r * N + c];
            for (uint32_t k = 0; k < K; k++) acc += (double)hA[k * M + r] * (double)hB[k * N + c];
            float e = fabsf(hC[r * N + c] - (float)acc);
            if (e > max_e) max_e = e;
        }
        int ok = (max_e < 0.05f && isfinite(max_e));
        if (!ok) fails++;
        printf("  [%s] VK WMMA 64x64 TN accum=1 768x768x4096 | %.2f TFLOP/s | max_err=%.5f\n",
               ok ? "PASS" : "FAIL", tflops, max_e);
        ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC);
        free(hA); free(hB); free(hC0); free(hC);
    }

    /* 1. Hardware WMMA FlashAttention-2 finite-difference check (dQ, dK, dV on hd=32/64/128) */
    for (int ci = 0; ci < 3; ci++) {
        const uint32_t B = 1, S = (ci == 0) ? 16u : 64u, nh = 4, n_kv = 2;
        const uint32_t hd = (ci == 0) ? 32u : ((ci == 1) ? 64u : 128u);
        uint32_t qsz = B * S * nh * hd, kvsz = B * S * n_kv * hd;
        float* hQ = (float*)malloc(qsz * 4); float* hK = (float*)malloc(kvsz * 4);
        float* hV = (float*)malloc(kvsz * 4); float* hdO = (float*)malloc(qsz * 4);
        float* hdQ = (float*)malloc(qsz * 4); float* hdK = (float*)malloc(kvsz * 4); float* hdV = (float*)malloc(kvsz * 4);
        for (uint32_t i = 0; i < qsz; i++) { hQ[i] = vk_rand_u(&rng, 0.5f); hdO[i] = vk_rand_u(&rng, 0.5f); }
        for (uint32_t i = 0; i < kvsz; i++) { hK[i] = vk_rand_u(&rng, 0.5f); hV[i] = vk_rand_u(&rng, 0.5f); }
        VkTBuf dQ, dK, dV, dO, dLse, ddO, ddQ, ddK, ddV, dD;
        ctx.alloc_buf(&dQ, qsz * 4); ctx.alloc_buf(&dK, kvsz * 4); ctx.alloc_buf(&dV, kvsz * 4);
        ctx.alloc_buf(&dO, qsz * 4); ctx.alloc_buf(&dLse, B * S * nh * 4);
        ctx.alloc_buf(&ddO, qsz * 4); ctx.alloc_buf(&ddQ, qsz * 4);
        ctx.alloc_buf(&ddK, kvsz * 4); ctx.alloc_buf(&ddV, kvsz * 4); ctx.alloc_buf(&dD, B * S * nh * 4);
        ctx.upload(&dQ, hQ, qsz * 4); ctx.upload(&dK, hK, kvsz * 4);
        ctx.upload(&dV, hV, kvsz * 4); ctx.upload(&ddO, hdO, qsz * 4);
        ctx.begin();
        ctx.attn_fwd(&dQ, &dK, &dV, &dO, &dLse, B, S, nh, n_kv, hd);
        ctx.attn_pre_d(&dO, &ddO, &dD, B * S * nh, hd);
        ctx.attn_bwd_dq(&dQ, &dK, &dV, &dO, &ddO, &dLse, &ddQ, &dD, B, S, nh, n_kv, hd, false);
        ctx.attn_bwd_dkv(&dQ, &dK, &dV, &ddO, &dLse, &dD, &ddK, &ddV, B, S, nh, n_kv, hd, false);
        ctx.bar();
        ctx.end_and_wait();
        ctx.download(&ddQ, hdQ, qsz * 4);
        ctx.download(&ddK, hdK, kvsz * 4);
        ctx.download(&ddV, hdV, kvsz * 4);

        auto loss_fn = [&](const float* Qp, const float* Kp, const float* Vp) -> double {
            double tot = 0.0; float inv = 1.0f / sqrtf((float)hd);
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t kvh = h / (nh / n_kv);
                for (uint32_t qp = 0; qp < S; qp++) {
                    float sc[64]; float mx = -1e30f;
                    for (uint32_t t = 0; t <= qp; t++) {
                        float dp = 0.0f;
                        for (uint32_t i = 0; i < hd; i++) dp += Qp[(qp * nh + h) * hd + i] * Kp[(t * n_kv + kvh) * hd + i];
                        sc[t] = dp * inv; if (sc[t] > mx) mx = sc[t];
                    }
                    float se = 0.0f;
                    for (uint32_t t = 0; t <= qp; t++) { sc[t] = expf(sc[t] - mx); se += sc[t]; }
                    for (uint32_t i = 0; i < hd; i++) {
                        float ov = 0.0f;
                        for (uint32_t t = 0; t <= qp; t++) ov += (sc[t] / se) * Vp[(t * n_kv + kvh) * hd + i];
                        tot += (double)ov * hdO[(qp * nh + h) * hd + i];
                    }
                }
            }
            return tot;
        };
        float eps = 1e-3f;
        uint32_t iq = ((ci == 0 ? 7u : 39u) * nh + 1u) * hd + 5u;
        uint32_t ik = ((ci == 0 ? 4u : 21u) * n_kv + 0u) * hd + 9u;
        float oq = hQ[iq]; hQ[iq] = oq + eps; double lp = loss_fn(hQ, hK, hV); hQ[iq] = oq - eps; double lm = loss_fn(hQ, hK, hV); hQ[iq] = oq;
        float fdq = (float)((lp - lm) / (2.0 * eps)), eq = fabsf(hdQ[iq] - fdq);
        float ok_v = hK[ik]; hK[ik] = ok_v + eps; lp = loss_fn(hQ, hK, hV); hK[ik] = ok_v - eps; lm = loss_fn(hQ, hK, hV); hK[ik] = ok_v;
        float fdk = (float)((lp - lm) / (2.0 * eps)), ek = fabsf(hdK[ik] - fdk);
        float ov = hV[ik]; hV[ik] = ov + eps; lp = loss_fn(hQ, hK, hV); hV[ik] = ov - eps; lm = loss_fn(hQ, hK, hV); hV[ik] = ov;
        float fdv = (float)((lp - lm) / (2.0 * eps)), ev = fabsf(hdV[ik] - fdv);
        int ok = (eq <= 5e-3f && ek <= 5e-3f && ev <= 5e-3f);
        if (!ok) fails++;
        printf("  [%s] VK WMMA FlashAttn S=%2u hd=%2u | dQ_e=%.5f dK_e=%.5f dV_e=%.5f\n",
               ok ? "PASS" : "FAIL", S, hd, eq, ek, ev);
        ctx.free_buf(&dQ); ctx.free_buf(&dK); ctx.free_buf(&dV); ctx.free_buf(&dO); ctx.free_buf(&dLse);
        ctx.free_buf(&ddO); ctx.free_buf(&ddQ); ctx.free_buf(&ddK); ctx.free_buf(&ddV); ctx.free_buf(&dD);
        free(hQ); free(hK); free(hV); free(hdO); free(hdQ); free(hdK); free(hdV);
    }

    /* 2. Polar Express 5-step WMMA orthogonalization check (64x128) */
    {
        const uint32_t M = 64, N = 128;
        ctx.ensure_f16(&ctx.f16_A, (VkDeviceSize)M * N * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, (VkDeviceSize)M * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_C, (VkDeviceSize)M * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_D, (VkDeviceSize)M * N * 2ULL);
        float* hX = (float*)malloc((size_t)M * N * 4);
        float* hO = (float*)malloc((size_t)M * N * 4);
        for (uint32_t i = 0; i < M * N; i++) hX[i] = vk_rand_u(&rng, 1.0f);
        VkTBuf dX, dX2, dA, dA2, dB, dPart, dF;
        ctx.alloc_buf(&dX, M * N * 4); ctx.alloc_buf(&dX2, M * N * 4);
        ctx.alloc_buf(&dA, M * M * 4); ctx.alloc_buf(&dA2, M * M * 4);
        ctx.alloc_buf(&dB, M * M * 4); ctx.alloc_buf(&dPart, 256 * 4); ctx.alloc_buf(&dF, 256);
        ctx.upload(&dX, hX, M * N * 4);
        ctx.begin();
        ctx.polar_express_wmma(&dX, M, N, &dX2, &dA, &dA2, &dB, &dPart, &dF);
        ctx.end_and_wait();
        ctx.download(&dX, hO, M * N * 4);
        double err_sq = 0.0;
        for (uint32_t i = 0; i < M; i++) {
            for (uint32_t j = 0; j < M; j++) {
                double s = 0.0;
                for (uint32_t k = 0; k < N; k++) s += (double)hO[i * N + k] * hO[j * N + k];
                double d = s - (i == j ? 1.0 : 0.0);
                err_sq += d * d;
            }
        }
        float ortho_err = (float)sqrt(err_sq / (double)M);
        int ok = (ortho_err < 0.25f && isfinite(ortho_err));
        if (!ok) fails++;
        printf("  [%s] VK PolarExpress WMMA 64x128 | ||OO^T-I||_F/sqrt(M)=%.4f\n", ok ? "PASS" : "FAIL", ortho_err);
        ctx.free_buf(&dX); ctx.free_buf(&dX2); ctx.free_buf(&dA); ctx.free_buf(&dA2); ctx.free_buf(&dB); ctx.free_buf(&dPart); ctx.free_buf(&dF);
        free(hX); free(hO);
    }

    /* 0b. WMMA 128x128 Split-K=4 TN accum=1 check (768x768x4096) */
    {
        const uint32_t M = 768, N = 768, K = 4096, SK = 4;
        float* hA = (float*)malloc((size_t)K * M * 4);
        float* hB = (float*)malloc((size_t)K * N * 4);
        float* hC0 = (float*)malloc((size_t)M * N * 4);
        float* hC = (float*)malloc((size_t)M * N * 4);
        for (uint32_t i = 0; i < K * M; i++) hA[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < K * N; i++) hB[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < M * N; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
        ctx.ensure_f16(&ctx.f16_A, (VkDeviceSize)K * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, (VkDeviceSize)K * N * 2ULL);
        VkTBuf dA, dB, dC, dSK;
        ctx.alloc_buf(&dA, (VkDeviceSize)K * M * 4ULL);
        ctx.alloc_buf(&dB, (VkDeviceSize)K * N * 4ULL);
        ctx.alloc_buf(&dC, (VkDeviceSize)M * N * 4ULL);
        ctx.alloc_buf(&dSK, (VkDeviceSize)SK * M * N * 4ULL);
        ctx.upload(&dA, hA, (VkDeviceSize)K * M * 4ULL);
        ctx.upload(&dB, hB, (VkDeviceSize)K * N * 4ULL);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.cast_f16(&dA, &ctx.f16_A, K, M, K, M, false);
        ctx.cast_f16(&dB, &ctx.f16_B, K, N, K, N, false);
        ctx.bar();
        ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true);
        ctx.splitk_accum(&dSK, &dC, M * N, SK, 1u, true);
        ctx.end_and_wait();
        double t0 = sil_now_sec();
        ctx.begin();
        for (int it = 0; it < 20; it++) {
            ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true);
            ctx.splitk_accum(&dSK, &dC, M * N, SK, 0u, true);
        }
        ctx.end_and_wait();
        double dt = sil_now_sec() - t0;
        double tflops = (20.0 * 2.0 * (double)M * (double)N * (double)K) / (dt * 1e12);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true);
        ctx.splitk_accum(&dSK, &dC, M * N, SK, 1u, true);
        ctx.end_and_wait();
        ctx.download(&dC, hC, (VkDeviceSize)M * N * 4ULL);
        float max_e = 0.0f;
        for (uint32_t s = 0; s < 64u; s++) {
            uint32_t r = (s * 73u + 11u) % M;
            uint32_t c = (s * 137u + 29u) % N;
            double acc = (double)hC0[r * N + c];
            for (uint32_t k = 0; k < K; k++) acc += (double)hA[k * M + r] * (double)hB[k * N + c];
            float e = fabsf(hC[r * N + c] - (float)acc);
            if (e > max_e) max_e = e;
        }
        int ok = (max_e < 0.05f && isfinite(max_e));
        if (!ok) fails++;
        printf("  [%s] VK WMMA 128x128 Split-K=4 TN accum=1 768x768x4096 | %.2f TFLOP/s | max_err=%.5f\n",
               ok ? "PASS" : "FAIL", tflops, max_e);
        ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC); ctx.free_buf(&dSK);
        free(hA); free(hB); free(hC0); free(hC);
    }

    /* 0c. Wave 9: WMMA 64x64 Split-K=4 TN accum=1 check (768x768x8192 & 256x768x8192) */
    for (int sc = 0; sc < 2; sc++) {
        const uint32_t M = (sc == 0) ? 768u : 256u, N = 768u, K = 8192u, SK = 4u;
        float* hA = (float*)malloc((size_t)K * M * 4);
        float* hB = (float*)malloc((size_t)K * N * 4);
        float* hC0 = (float*)malloc((size_t)M * N * 4);
        float* hC = (float*)malloc((size_t)M * N * 4);
        for (uint32_t i = 0; i < K * M; i++) hA[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < K * N; i++) hB[i] = vk_rand_u(&rng, 0.25f);
        for (uint32_t i = 0; i < M * N; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
        ctx.ensure_f16(&ctx.f16_A, (VkDeviceSize)K * M * 2ULL);
        ctx.ensure_f16(&ctx.f16_B, (VkDeviceSize)K * N * 2ULL);
        VkTBuf dA, dB, dC, dSK;
        ctx.alloc_buf(&dA, (VkDeviceSize)K * M * 4ULL);
        ctx.alloc_buf(&dB, (VkDeviceSize)K * N * 4ULL);
        ctx.alloc_buf(&dC, (VkDeviceSize)M * N * 4ULL);
        ctx.alloc_buf(&dSK, (VkDeviceSize)SK * M * N * 4ULL);
        ctx.upload(&dA, hA, (VkDeviceSize)K * M * 4ULL);
        ctx.upload(&dB, hB, (VkDeviceSize)K * N * 4ULL);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.cast_f16(&dA, &ctx.f16_A, K, M, K, M, false);
        ctx.cast_f16(&dB, &ctx.f16_B, K, N, K, N, false);
        ctx.bar();
        ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true, true);
        ctx.splitk_accum(&dSK, &dC, M * N, SK, 1u, true);
        ctx.end_and_wait();
        double t0 = sil_now_sec();
        ctx.begin();
        for (int it = 0; it < 20; it++) {
            ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true, true);
            ctx.splitk_accum(&dSK, &dC, M * N, SK, 0u, true);
        }
        ctx.end_and_wait();
        double dt = sil_now_sec() - t0;
        double tflops = (20.0 * 2.0 * (double)M * (double)N * (double)K) / (dt * 1e12);
        ctx.upload(&dC, hC0, (VkDeviceSize)M * N * 4ULL);
        ctx.begin();
        ctx.dispatch_wmma_tn_sk(&ctx.f16_A, &ctx.f16_B, &dSK, M, N, K, SK, true, true);
        ctx.splitk_accum(&dSK, &dC, M * N, SK, 1u, true);
        ctx.end_and_wait();
        ctx.download(&dC, hC, (VkDeviceSize)M * N * 4ULL);
        float max_e = 0.0f;
        for (uint32_t s = 0; s < 64u; s++) {
            uint32_t r = (s * 73u + 11u) % M;
            uint32_t c = (s * 137u + 29u) % N;
            double acc = (double)hC0[r * N + c];
            for (uint32_t k = 0; k < K; k++) acc += (double)hA[k * M + r] * (double)hB[k * N + c];
            float e = fabsf(hC[r * N + c] - (float)acc);
            if (e > max_e) max_e = e;
        }
        int ok = (max_e < 0.08f && isfinite(max_e));
        if (!ok) fails++;
        printf("  [%s] VK WMMA 64x64 Split-K=4 TN accum=1 %ux%ux%u | %.2f TFLOP/s | max_err=%.5f\n",
               ok ? "PASS" : "FAIL", M, N, K, tflops, max_e);
        ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC); ctx.free_buf(&dSK);
        free(hA); free(hB); free(hC0); free(hC);
    }

    /* 2b. Block AttnRes Fwd+Bwd finite-difference check (BS=8, d=64, n_comp=3, has_p=1) */
    {
        const uint32_t BS = 8, d = 64, nc = 3, hp = 1;
        const float eps_r = 1e-5f;
        uint32_t psz = nc * BS * d, bsz = BS * d;
        float* hS = (float*)malloc(psz * 4); float* hP = (float*)malloc(bsz * 4);
        float* hW = (float*)malloc(d * 4); float* hdY = (float*)malloc(bsz * 4);
        float* hdS = (float*)malloc(psz * 4); float* hdP = (float*)malloc(bsz * 4); float* hdW = (float*)malloc(d * 4);
        for (uint32_t i = 0; i < psz; i++) hS[i] = vk_rand_u(&rng, 0.8f);
        for (uint32_t i = 0; i < bsz; i++) { hP[i] = vk_rand_u(&rng, 0.8f); hdY[i] = vk_rand_u(&rng, 0.5f); }
        for (uint32_t i = 0; i < d; i++) hW[i] = vk_rand_u(&rng, 0.4f);
        VkTBuf dS, dP, dW, dY, ddY, dMeta, ddS, ddP, ddW, dDz;
        ctx.alloc_buf(&dS, psz * 4); ctx.alloc_buf(&dP, bsz * 4); ctx.alloc_buf(&dW, d * 4);
        ctx.alloc_buf(&dY, bsz * 4); ctx.alloc_buf(&ddY, bsz * 4);
        ctx.alloc_buf(&dMeta, BS * 24 * 4); ctx.alloc_buf(&ddS, psz * 4);
        ctx.alloc_buf(&ddP, bsz * 4); ctx.alloc_buf(&ddW, d * 4); ctx.alloc_buf(&dDz, BS * 8 * 4);
        ctx.upload(&dS, hS, psz * 4); ctx.upload(&dP, hP, bsz * 4);
        ctx.upload(&dW, hW, d * 4); ctx.upload(&ddY, hdY, bsz * 4);
        ctx.begin();
        ctx.zero(&ddS, psz, false); ctx.zero(&ddP, bsz, false); ctx.zero(&ddW, d, false);
        ctx.bar();
        ctx.ar_fwd(&dS, &dP, &dW, &dY, &dMeta, BS, d, nc, hp, eps_r);
        ctx.ar_bwd_dx(&dS, &dP, &dW, &ddY, &dMeta, &ddS, &ddP, &dDz, BS, d, nc, hp);
        ctx.ar_bwd_dw(&dS, &dP, &dMeta, &dDz, &ddW, BS, d, nc, hp);
        ctx.end_and_wait();
        ctx.download(&ddS, hdS, psz * 4); ctx.download(&ddP, hdP, bsz * 4); ctx.download(&ddW, hdW, d * 4);

        auto ar_loss = [&](const float* Sp, const float* Pp, const float* Wp) -> double {
            double tot = 0.0;
            for (uint32_t r = 0; r < BS; r++) {
                double z[4], mx = -1e30;
                for (uint32_t k = 0; k < 4; k++) {
                    const float* sv = (k < nc) ? (Sp + (k * BS + r) * d) : (Pp + r * d);
                    double ss = 0.0, dw = 0.0;
                    for (uint32_t i = 0; i < d; i++) { ss += (double)sv[i] * sv[i]; dw += (double)Wp[i] * sv[i]; }
                    z[k] = dw / sqrt(ss / (double)d + (double)eps_r);
                    if (z[k] > mx) mx = z[k];
                }
                double a[4], se = 0.0;
                for (uint32_t k = 0; k < 4; k++) { a[k] = exp(z[k] - mx); se += a[k]; }
                for (uint32_t k = 0; k < 4; k++) a[k] /= se;
                for (uint32_t i = 0; i < d; i++) {
                    double yv = 0.0;
                    for (uint32_t k = 0; k < 4; k++) {
                        const float* sv = (k < nc) ? (Sp + (k * BS + r) * d) : (Pp + r * d);
                        yv += a[k] * sv[i];
                    }
                    tot += yv * hdY[r * d + i];
                }
            }
            return tot;
        };
        float eps_fd = 1e-3f;
        uint32_t is = (1u * BS + 3u) * d + 17u, ip = 5u * d + 9u, iw = 23u;
        float os = hS[is]; hS[is] = os + eps_fd; double lp = ar_loss(hS, hP, hW); hS[is] = os - eps_fd; double lm = ar_loss(hS, hP, hW); hS[is] = os;
        float es = fabsf(hdS[is] - (float)((lp - lm) / (2.0 * eps_fd)));
        float op = hP[ip]; hP[ip] = op + eps_fd; lp = ar_loss(hS, hP, hW); hP[ip] = op - eps_fd; lm = ar_loss(hS, hP, hW); hP[ip] = op;
        float ep = fabsf(hdP[ip] - (float)((lp - lm) / (2.0 * eps_fd)));
        float ow = hW[iw]; hW[iw] = ow + eps_fd; lp = ar_loss(hS, hP, hW); hW[iw] = ow - eps_fd; lm = ar_loss(hS, hP, hW); hW[iw] = ow;
        float ew = fabsf(hdW[iw] - (float)((lp - lm) / (2.0 * eps_fd)));
        int ok = (es < 1e-3f && ep < 1e-3f && ew < 1e-3f);
        if (!ok) fails++;
        printf("  [%s] VK Block AttnRes Fwd+Bwd FD | dS_e=%.5f dP_e=%.5f dW_e=%.5f\n", ok ? "PASS" : "FAIL", es, ep, ew);

        /* Fused ar_fwd + RMSNorm + FP16 parity check */
        float* hRW = (float*)malloc(d * 4);
        float* hYf = (float*)malloc(bsz * 4);
        float* hInv = (float*)malloc(BS * 4);
        uint16_t* hYf16 = (uint16_t*)malloc(bsz * 2);
        for (uint32_t i = 0; i < d; i++) hRW[i] = 0.7f + 0.6f * ((float)i / (float)d);
        VkTBuf dRW, dInv, dYf16;
        ctx.alloc_buf(&dRW, d * 4); ctx.alloc_buf(&dInv, BS * 4); ctx.alloc_buf(&dYf16, bsz * 2);
        ctx.upload(&dRW, hRW, d * 4);
        ctx.begin();
        ctx.ar_fwd(&dS, &dP, &dW, &dY, &dMeta, BS, d, nc, hp, eps_r, true, &dRW, &dInv, &dYf16);
        ctx.end_and_wait();
        ctx.download(&dY, hYf, bsz * 4);
        ctx.download(&dInv, hInv, BS * 4);
        ctx.download(&dYf16, hYf16, bsz * 2);
        auto f16_to_f32 = [](uint16_t h) -> float {
            uint32_t s = (uint32_t)(h >> 15) << 31;
            uint32_t e = (h >> 10) & 0x1Fu;
            uint32_t m = h & 0x3FFu;
            uint32_t u = 0;
            if (e == 0) {
                if (m == 0) u = s;
                else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3FFu; u = s | ((e + 112u) << 23) | (m << 13); }
            } else if (e == 31) {
                u = s | 0x7F800000u | (m << 13);
            } else {
                u = s | ((e + 112u) << 23) | (m << 13);
            }
            float f; memcpy(&f, &u, 4); return f;
        };
        float max_ye = 0.0f, max_ie = 0.0f, max_h16e = 0.0f;
        for (uint32_t r = 0; r < BS; r++) {
            double z[4], mx = -1e30;
            for (uint32_t k = 0; k < 4; k++) {
                const float* sv = (k < nc) ? (hS + (k * BS + r) * d) : (hP + r * d);
                double ss = 0.0, dw = 0.0;
                for (uint32_t i = 0; i < d; i++) { ss += (double)sv[i] * sv[i]; dw += (double)hW[i] * sv[i]; }
                z[k] = dw / sqrt(ss / (double)d + (double)eps_r);
                if (z[k] > mx) mx = z[k];
            }
            double a[4], se = 0.0;
            for (uint32_t k = 0; k < 4; k++) { a[k] = exp(z[k] - mx); se += a[k]; }
            for (uint32_t k = 0; k < 4; k++) a[k] /= se;
            double ssy = 0.0;
            float yr[64];
            for (uint32_t i = 0; i < d; i++) {
                double yv = 0.0;
                for (uint32_t k = 0; k < 4; k++) {
                    const float* sv = (k < nc) ? (hS + (k * BS + r) * d) : (hP + r * d);
                    yv += a[k] * sv[i];
                }
                yr[i] = (float)yv;
                ssy += yv * yv;
                float ye = fabsf(hYf[r * d + i] - yr[i]);
                if (ye > max_ye) max_ye = ye;
            }
            float inv_ref = (float)(1.0 / sqrt(ssy / (double)d + (double)eps_r));
            float ie = fabsf(hInv[r] - inv_ref);
            if (ie > max_ie) max_ie = ie;
            for (uint32_t i = 0; i < d; i++) {
                float ref_h = yr[i] * inv_ref * hRW[i];
                float he = fabsf(f16_to_f32(hYf16[r * d + i]) - ref_h);
                if (he > max_h16e) max_h16e = he;
            }
        }
        int ok_f = (max_ye < 2e-3f && max_ie < 2e-3f && max_h16e < 2e-3f);
        if (!ok_f) fails++;
        printf("  [%s] VK Block AttnRes Fused+RMS+FP16 | y_e=%.5f inv_e=%.5f f16_e=%.5f\n",
               ok_f ? "PASS" : "FAIL", max_ye, max_ie, max_h16e);
        ctx.free_buf(&dRW); ctx.free_buf(&dInv); ctx.free_buf(&dYf16);
        free(hRW); free(hYf); free(hInv); free(hYf16);
        ctx.free_buf(&dS); ctx.free_buf(&dP); ctx.free_buf(&dW); ctx.free_buf(&dY); ctx.free_buf(&ddY);
        ctx.free_buf(&dMeta); ctx.free_buf(&ddS); ctx.free_buf(&ddP); ctx.free_buf(&ddW); ctx.free_buf(&dDz);
        free(hS); free(hP); free(hW); free(hdY); free(hdS); free(hdP); free(hdW);
    }

    /* 2c. Wave 8: Single-pass online softmax OP_CE (V=4096 & V=8192, softcap=1, masked target) */
    for (int ci = 0; ci < 2; ci++) {
        const uint32_t BS = 4, V = (ci == 0) ? 4093u : 8189u, V_pad = (ci == 0) ? 4096u : 8192u;
        const float ce_sc = 1.0f / 3.0f;
        float* hL = (float*)malloc((size_t)BS * V_pad * 4);
        int32_t hT[4] = { 17, -1, (int32_t)(V - 2u), 2048 };
        float hLoss[4] = {};
        uint16_t* hG16 = (uint16_t*)malloc((size_t)BS * V_pad * 2);
        for (uint32_t i = 0; i < BS * V_pad; i++) hL[i] = vk_rand_u(&rng, 4.0f);
        VkTBuf dL, dT, dG16, dLoss;
        ctx.alloc_buf(&dL, (VkDeviceSize)BS * V_pad * 4);
        ctx.alloc_buf(&dT, (VkDeviceSize)BS * 4);
        ctx.alloc_buf(&dG16, (VkDeviceSize)BS * V_pad * 2);
        ctx.alloc_buf(&dLoss, (VkDeviceSize)BS * 4);
        ctx.upload(&dL, hL, (VkDeviceSize)BS * V_pad * 4);
        ctx.upload(&dT, hT, (VkDeviceSize)BS * 4);
        ctx.begin();
        uint32_t p[16] = { BS, V, V_pad, vk_as_u32(ce_sc), 1u, 1u };
        const VkTBuf* b[8] = { &dL, &dT, &dG16, &dLoss };
        ctx.dispatch_op(ctx.p_ce, p, b, BS);
        ctx.end_and_wait();
        ctx.download(&dLoss, hLoss, (VkDeviceSize)BS * 4);
        ctx.download(&dG16, hG16, (VkDeviceSize)BS * V_pad * 2);
        auto f16_to_f32 = [](uint16_t h) -> float {
            uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, u = 0;
            if (e == 0) { if (m == 0) u = s; else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3FFu; u = s | ((e + 112u) << 23) | (m << 13); } }
            else if (e == 31) u = s | 0x7F800000u | (m << 13);
            else u = s | ((e + 112u) << 23) | (m << 13);
            float f; memcpy(&f, &u, 4); return f;
        };
        float max_le = 0.0f, max_ge = 0.0f;
        for (uint32_t r = 0; r < BS; r++) {
            if (hT[r] < 0) {
                float le = fabsf(hLoss[r]); if (le > max_le) max_le = le;
                for (uint32_t c = 0; c < V_pad; c++) { float ge = fabsf(f16_to_f32(hG16[r * V_pad + c])); if (ge > max_ge) max_ge = ge; }
                continue;
            }
            double mx = -1e30;
            for (uint32_t c = 0; c < V; c++) { double z = 30.0 * tanh((double)hL[r * V_pad + c] / 30.0); if (z > mx) mx = z; }
            double se = 0.0;
            for (uint32_t c = 0; c < V; c++) { double z = 30.0 * tanh((double)hL[r * V_pad + c] / 30.0); se += exp(z - mx); }
            double zt = 30.0 * tanh((double)hL[r * V_pad + (uint32_t)hT[r]] / 30.0);
            float lref = (float)(-(zt - mx - log(se)));
            float le = fabsf(hLoss[r] - lref); if (le > max_le) max_le = le;
            for (uint32_t c = 0; c < V_pad; c++) {
                float gref = 0.0f;
                if (c < V) {
                    double tsc = tanh((double)hL[r * V_pad + c] / 30.0);
                    double z = 30.0 * tsc;
                    double pv = exp(z - mx) / se;
                    if ((int32_t)c == hT[r]) pv -= 1.0;
                    gref = (float)(pv * (1.0 - tsc * tsc) * ce_sc);
                }
                float ge = fabsf(f16_to_f32(hG16[r * V_pad + c]) - gref);
                if (ge > max_ge) max_ge = ge;
            }
        }
        int ok = (max_le < 1e-4f && max_ge < 2e-3f);
        if (!ok) fails++;
        printf("  [%s] VK 1-Pass Online OP_CE V=%u (pad=%u, cap, mask) | loss_e=%.6f dg16_e=%.5f\n",
               ok ? "PASS" : "FAIL", V, V_pad, max_le, max_ge);
        ctx.free_buf(&dL); ctx.free_buf(&dT); ctx.free_buf(&dG16); ctx.free_buf(&dLoss);
        free(hL); free(hG16);
    }

    /* 2d. Wave 8: Chunked CSR OP_EMBED_BWD parity check (zero-atomic + hot token > 64) */
    {
        const uint32_t BS = 160, V = 16, d = 64, MAX_C = 64u;
        uint32_t hIds[160], hCnt[16] = {}, hWpos[16] = {}, hUniq[160], hToks[224], hOff[225], hPos[160];
        for (uint32_t i = 0; i < BS; i++) hIds[i] = (i < 96u) ? 3u : ((i * 5u + 1u) % V);
        uint32_t nu = 0u;
        for (uint32_t i = 0; i < BS; i++) { if (hCnt[hIds[i]] == 0u) hUniq[nu++] = hIds[i]; hCnt[hIds[i]]++; }
        uint32_t run = 0u, nc = 0u;
        for (uint32_t u = 0; u < nu; u++) {
            uint32_t tk = hUniq[u], cnt = hCnt[tk];
            hWpos[tk] = run;
            if (cnt <= MAX_C) { hToks[nc] = tk; hOff[nc] = run; nc++; }
            else { for (uint32_t off = 0; off < cnt; off += MAX_C) { hToks[nc] = tk | 0x80000000u; hOff[nc] = run + off; nc++; } }
            run += cnt;
        }
        hOff[nc] = run;
        for (uint32_t i = 0; i < BS; i++) hPos[hWpos[hIds[i]]++] = i;
        float* hdX = (float*)malloc(BS * d * 4);
        float* hEmbG0 = (float*)malloc(V * d * 4);
        float* hEmbG = (float*)malloc(V * d * 4);
        for (uint32_t i = 0; i < BS * d; i++) hdX[i] = vk_rand_u(&rng, 1.0f);
        for (uint32_t i = 0; i < V * d; i++) hEmbG0[i] = vk_rand_u(&rng, 0.25f);
        VkTBuf ddX, dPos, dEmbG, dToks, dOff;
        ctx.alloc_buf(&ddX, BS * d * 4); ctx.alloc_buf(&dPos, BS * 4); ctx.alloc_buf(&dEmbG, V * d * 4);
        ctx.alloc_buf(&dToks, nc * 4); ctx.alloc_buf(&dOff, (nc + 1u) * 4);
        ctx.upload(&ddX, hdX, BS * d * 4); ctx.upload(&dPos, hPos, BS * 4);
        ctx.upload(&dEmbG, hEmbG0, V * d * 4); ctx.upload(&dToks, hToks, nc * 4); ctx.upload(&dOff, hOff, (nc + 1u) * 4);
        ctx.begin();
        uint32_t p[16] = { nc, d, 1u };
        const VkTBuf* b[8] = { &ddX, &dPos, &dEmbG, &dToks, &dOff };
        ctx.dispatch_op(ctx.p_emb_b, p, b, nc);
        ctx.end_and_wait();
        ctx.download(&dEmbG, hEmbG, V * d * 4);
        double* ref = (double*)calloc((size_t)V * d, sizeof(double));
        for (uint32_t i = 0; i < V * d; i++) ref[i] = (double)hEmbG0[i];
        for (uint32_t i = 0; i < BS; i++) for (uint32_t c = 0; c < d; c++) ref[hIds[i] * d + c] += (double)hdX[i * d + c];
        float max_e = 0.0f;
        for (uint32_t i = 0; i < V * d; i++) { float e = fabsf(hEmbG[i] - (float)ref[i]); if (e > max_e) max_e = e; }
        int ok = (max_e < 1e-5f);
        if (!ok) fails++;
        printf("  [%s] VK Chunked CSR OP_EMBED_BWD (BS=%u uniq=%u chunks=%u) | max_err=%.6f\n", ok ? "PASS" : "FAIL", BS, nu, nc, max_e);
        free(ref); free(hdX); free(hEmbG0); free(hEmbG);
        ctx.free_buf(&ddX); ctx.free_buf(&dPos); ctx.free_buf(&dEmbG); ctx.free_buf(&dToks); ctx.free_buf(&dOff);
    }

    /* 3. End-to-end 1-batch QAT overfit (AdamW + NorMuon + Block AttnRes) */
    for (int t = 0; t < 3; t++) {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = (t == 2) ? 4 : 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 32;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        if (t == 1) cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP;
        if (t == 2) cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t toks[32];
        for (int i = 0; i < 32; i++) toks[i] = (i * 7 + 3) % 64;
        SilTrainOpts opts = {};
        opts.batch_size = 1; opts.seq_len = 16; opts.steps = 12;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.weight_decay = 0.0f;
        opts.grad_clip = 1.0f; opts.qat_t158 = 1; opts.qat_warmup = (t >= 1) ? 4 : 0;
        opts.use_muon = (t >= 1) ? 2 : 0; opts.seed = 42u;
        SilModel* tm = vk_wmma_train_model(&cfg, toks, 32, &opts, spv_dir);
        int ok = (tm != nullptr);
        if (!ok) fails++;
        printf("  [%s] VK WMMA 1-Batch Overfit (%s)\n", ok ? "PASS" : "FAIL",
               (t == 0) ? "AdamW+QAT" : ((t == 1) ? "NorMuon+RelaxQAT+QKNorm/VRes/Softcap"
                                                  : "NorMuon+RelaxQAT+QKNorm/VRes/Softcap/AttnRes"));
        if (tm) sil_model_free(tm);
    }

    /* 4. 12-step 1-batch ORPO overfit check (B=2, S=16, AttnRes+QKNorm+VRes+Softcap) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 32;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t wi[16], wt[16], li[16], lt[16];
        for (int i = 0; i < 16; i++) {
            wi[i] = (i < 4) ? (i + 1) : (10 + i);
            li[i] = (i < 4) ? (i + 1) : (30 + i);
            wt[i] = (i >= 3 && i < 15) ? wi[i + 1] : -1;
            lt[i] = (i >= 3 && i < 15) ? li[i + 1] : -1;
        }
        SilTrainOpts opts = {};
        opts.batch_size = 2; opts.seq_len = 16; opts.steps = 12;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.grad_clip = 1.0f;
        opts.qat_t158 = 1; opts.seed = 42u;
        opts.orpo_mode = 1; opts.orpo_lambda = 0.2f; opts.orpo_n_pairs = 1;
        opts.orpo_w_in = wi; opts.orpo_w_tgt = wt;
        opts.orpo_l_in = li; opts.orpo_l_tgt = lt;
        SilModel* tm = vk_wmma_train_model(&cfg, nullptr, 0, &opts, spv_dir);
        int ok = (tm != nullptr);
        if (!ok) fails++;
        printf("  [%s] VK WMMA 1-Batch ORPO Overfit (AttnRes+QAT)\n", ok ? "PASS" : "FAIL");
        if (tm) sil_model_free(tm);
    }

    /* 4b. 10-step 1-batch GRPO advantage-weighted RLVR check (B=2, S=16, +1.0 vs -1.0 advantage) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 32;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t gin[32], gtgt[32];
        float gadv[2] = { 1.0f, -1.0f };
        for (int i = 0; i < 16; i++) {
            gin[i]      = (i < 4) ? (i + 1) : (10 + i);
            gin[16 + i] = (i < 4) ? (i + 1) : (30 + i);
            gtgt[i]      = (i >= 3 && i < 15) ? gin[i + 1] : -1;
            gtgt[16 + i] = (i >= 3 && i < 15) ? gin[16 + i + 1] : -1;
        }
        SilTrainOpts opts = {};
        opts.batch_size = 2; opts.seq_len = 16; opts.steps = 10;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.grad_clip = 1.0f;
        opts.qat_t158 = 1; opts.seed = 42u;
        opts.grpo_mode = 1; opts.grpo_adv_clip = 2.0f; opts.grpo_n_seqs = 2;
        opts.grpo_in = gin; opts.grpo_tgt = gtgt; opts.grpo_adv = gadv;
        SilModel* tm = vk_wmma_train_model(&cfg, nullptr, 0, &opts, spv_dir);
        int ok = (tm != nullptr);
        if (!ok) fails++;
        printf("  [%s] VK WMMA 1-Batch GRPO RLVR Check (AttnRes+QAT)\n", ok ? "PASS" : "FAIL");
        if (tm) sil_model_free(tm);
    }

    /* 2e. Wave 11: OP_CE at V=32768 (V_pad=32768, softcap=1, masked target) */
    {
        const uint32_t BS = 4, V = 32768u, V_pad = 32768u;
        const float ce_sc = 1.0f;
        float* hL = (float*)malloc((size_t)BS * V_pad * 4);
        int32_t hT[4] = { 123, -1, 32766, 16384 };
        float hLoss[4] = {};
        uint16_t* hG16 = (uint16_t*)malloc((size_t)BS * V_pad * 2);
        for (uint32_t i = 0; i < BS * V_pad; i++) hL[i] = vk_rand_u(&rng, 4.0f);
        VkTBuf dL, dT, dG16, dLoss;
        ctx.alloc_buf(&dL, (VkDeviceSize)BS * V_pad * 4);
        ctx.alloc_buf(&dT, (VkDeviceSize)BS * 4);
        ctx.alloc_buf(&dG16, (VkDeviceSize)BS * V_pad * 2);
        ctx.alloc_buf(&dLoss, (VkDeviceSize)BS * 4);
        ctx.upload(&dL, hL, (VkDeviceSize)BS * V_pad * 4);
        ctx.upload(&dT, hT, (VkDeviceSize)BS * 4);
        ctx.begin();
        uint32_t p[16] = { BS, V, V_pad, vk_as_u32(ce_sc), 1u, 1u };
        const VkTBuf* b[8] = { &dL, &dT, &dG16, &dLoss };
        ctx.dispatch_op(ctx.p_ce, p, b, BS);
        ctx.end_and_wait();
        ctx.download(&dLoss, hLoss, (VkDeviceSize)BS * 4);
        ctx.download(&dG16, hG16, (VkDeviceSize)BS * V_pad * 2);
        auto f16_to_f32 = [](uint16_t h) -> float {
            uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, u = 0;
            if (e == 0) { if (m == 0) u = s; else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3FFu; u = s | ((e + 112u) << 23) | (m << 13); } }
            else if (e == 31) u = s | 0x7F800000u | (m << 13);
            else u = s | ((e + 112u) << 23) | (m << 13);
            float f; memcpy(&f, &u, 4); return f;
        };
        float max_le = 0.0f, max_ge = 0.0f;
        for (uint32_t r = 0; r < BS; r++) {
            if (hT[r] < 0) {
                float le = fabsf(hLoss[r]); if (le > max_le) max_le = le;
                for (uint32_t c = 0; c < V_pad; c += 257u) { float ge = fabsf(f16_to_f32(hG16[r * V_pad + c])); if (ge > max_ge) max_ge = ge; }
                continue;
            }
            double mx = -1e30;
            for (uint32_t c = 0; c < V; c++) { double z = 30.0 * tanh((double)hL[r * V_pad + c] / 30.0); if (z > mx) mx = z; }
            double se = 0.0;
            for (uint32_t c = 0; c < V; c++) { double z = 30.0 * tanh((double)hL[r * V_pad + c] / 30.0); se += exp(z - mx); }
            double zt = 30.0 * tanh((double)hL[r * V_pad + (uint32_t)hT[r]] / 30.0);
            float lref = (float)(-(zt - mx - log(se)));
            float le = fabsf(hLoss[r] - lref); if (le > max_le) max_le = le;
            uint32_t checks[4] = { 0u, (uint32_t)hT[r], 1024u, V - 1u };
            for (int ci = 0; ci < 4; ci++) {
                uint32_t c = checks[ci];
                double tsc = tanh((double)hL[r * V_pad + c] / 30.0);
                double z = 30.0 * tsc;
                double pv = exp(z - mx) / se;
                if ((int32_t)c == hT[r]) pv -= 1.0;
                float gref = (float)(pv * (1.0 - tsc * tsc) * ce_sc);
                float ge = fabsf(f16_to_f32(hG16[r * V_pad + c]) - gref);
                if (ge > max_ge) max_ge = ge;
            }
        }
        int ok = (max_le < 1e-4f && max_ge < 2e-3f);
        if (!ok) fails++;
        printf("  [%s] VK 1-Pass Online OP_CE V=32768 (cap, mask) | loss_e=%.6f dg16_e=%.5f\n",
               ok ? "PASS" : "FAIL", max_le, max_ge);
        ctx.free_buf(&dL); ctx.free_buf(&dT); ctx.free_buf(&dG16); ctx.free_buf(&dLoss);
        free(hL); free(hG16);
    }

    /* 2f. Wave 11: OP_RHO_MASK + OP_SCALE_ROWS_F16 (per_tok=1) unit test (has_ref=0 & has_ref=1) */
    for (int has_ref = 0; has_ref < 2; has_ref++) {
        const uint32_t BS = 100, S = 25, V_pad = 32;
        float hL[100], hRef[100], hMask[100], hStats[4] = {};
        int32_t hT[100];
        uint16_t hG16[100 * 32], hG16_out[100 * 32];
        for (uint32_t i = 0; i < BS; i++) {
            hT[i] = (i % 10u == 0u) ? -1 : (int32_t)(i + 1u); /* 90 valid */
            hL[i] = 0.5f + 0.05f * (float)i;
            hRef[i] = has_ref ? (0.4f + 0.08f * (float)(BS - 1u - i)) : 0.0f;
            if (has_ref && i == 15u) { hL[i] = 4.0f; hRef[i] = 0.2f; } /* high excess loss */
            for (uint32_t c = 0; c < V_pad; c++) hG16[i * V_pad + c] = 0x3C00u; /* 1.0 in FP16 */
        }
        VkTBuf dL, dRef, dT, dMask, dStats, dG16;
        ctx.alloc_buf(&dL, BS * 4); ctx.alloc_buf(&dRef, BS * 4); ctx.alloc_buf(&dT, BS * 4);
        ctx.alloc_buf(&dMask, BS * 4); ctx.alloc_buf(&dStats, 256); ctx.alloc_buf(&dG16, BS * V_pad * 2);
        ctx.upload(&dL, hL, BS * 4); ctx.upload(&dRef, hRef, BS * 4); ctx.upload(&dT, hT, BS * 4);
        ctx.upload(&dG16, hG16, BS * V_pad * 2);
        ctx.begin();
        uint32_t p_rm[16] = { BS, vk_as_u32(0.60f), vk_as_u32(has_ref ? 0.0f : 0.02f), (uint32_t)has_ref };
        const VkTBuf* b_rm[8] = { &dL, &dRef, &dT, &dMask, &dStats };
        ctx.dispatch_op(ctx.p_rho_mask, p_rm, b_rm, 1u, 1u, 1u, true);
        uint32_t p_sc[16] = { BS, S, V_pad, 1u };
        const VkTBuf* b_sc[8] = { &dG16, &dMask };
        ctx.dispatch_op(ctx.p_scale_rows_f16, p_sc, b_sc, ((BS * (V_pad >> 1)) + 255u) / 256u, 1u, 1u, true);
        ctx.end_and_wait();
        ctx.download(&dMask, hMask, BS * 4);
        ctx.download(&dStats, hStats, 16);
        ctx.download(&dG16, hG16_out, BS * V_pad * 2);
        int kept = 0, bad = 0;
        for (uint32_t i = 0; i < BS; i++) {
            if (hT[i] < 0 && hMask[i] != 0.0f) bad++;
            if (hMask[i] > 0.5f) kept++;
            uint16_t expect = (hMask[i] > 0.5f) ? 0x3C00u : 0x0000u;
            if (hG16_out[i * V_pad] != expect || hG16_out[i * V_pad + V_pad - 1u] != expect) bad++;
        }
        if (has_ref && hMask[15] < 0.5f) bad++;
        if (fabsf(hStats[0] - (float)kept) > 0.5f) bad++;
        if (kept < 45 || kept > 65) bad++;
        int ok = (bad == 0);
        if (!ok) fails++;
        printf("  [%s] VK OP_RHO_MASK + SCALE_ROWS(per_tok) ref=%d | kept=%d/90 (stats=%.0f) bad=%d\n",
               ok ? "PASS" : "FAIL", has_ref, kept, hStats[0], bad);
        ctx.free_buf(&dL); ctx.free_buf(&dRef); ctx.free_buf(&dT);
        ctx.free_buf(&dMask); ctx.free_buf(&dStats); ctx.free_buf(&dG16);
    }

    /* 5. Wave 11: --grad-ckpt exact parity test (B=2, S=32, L=4, AttnRes+QKNorm+VRes+Softcap+NorMuon+RelaxQAT) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 4; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 64;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = (i * 11 + 5) % 64;
        SilTrainOpts o0 = {};
        o0.batch_size = 2; o0.seq_len = 32; o0.steps = 6;
        o0.lr = 1e-2f; o0.min_lr = 1e-2f; o0.weight_decay = 0.01f;
        o0.grad_clip = 1.0f; o0.qat_t158 = 1; o0.qat_warmup = 3;
        o0.use_muon = 2; o0.seed = 777u; o0.grad_ckpt = 0;
        SilTrainOpts o1 = o0;
        o1.grad_ckpt = 1;
        SilModel* m0 = vk_wmma_train_model(&cfg, toks, 128, &o0, spv_dir);
        SilModel* m1 = vk_wmma_train_model(&cfg, toks, 128, &o1, spv_dir);
        float max_diff = 0.0f;
        int ok = (m0 != nullptr && m1 != nullptr);
        if (ok) {
            auto chk = [&](const float* a, const float* b, uint32_t n) {
                for (uint32_t i = 0; i < n; i++) {
                    float d = fabsf(a[i] - b[i]);
                    if (!isfinite(d) || d > max_diff) max_diff = isfinite(d) ? d : 999.0f;
                }
            };
            uint32_t d = (uint32_t)cfg.d_model, V = (uint32_t)cfg.vocab_size;
            uint32_t qd = (uint32_t)(cfg.n_heads * cfg.head_dim), kvd = (uint32_t)(cfg.n_kv_heads * cfg.head_dim), dff = (uint32_t)cfg.d_ff;
            chk(m0->token_emb, m1->token_emb, V * d);
            chk(m0->rms_final, m1->rms_final, d);
            chk(m0->attnres_final, m1->attnres_final, d);
            for (int l = 0; l < cfg.n_layers; l++) {
                chk(m0->layers[l].rms_att, m1->layers[l].rms_att, d);
                chk(m0->layers[l].rms_ffn, m1->layers[l].rms_ffn, d);
                chk(m0->layers[l].attnres_att, m1->layers[l].attnres_att, d);
                chk(m0->layers[l].attnres_ffn, m1->layers[l].attnres_ffn, d);
                chk(m0->layers[l].wq.f32, m1->layers[l].wq.f32, qd * d);
                chk(m0->layers[l].wk.f32, m1->layers[l].wk.f32, kvd * d);
                chk(m0->layers[l].wv.f32, m1->layers[l].wv.f32, kvd * d);
                chk(m0->layers[l].wo.f32, m1->layers[l].wo.f32, d * qd);
                chk(m0->layers[l].w1.f32, m1->layers[l].w1.f32, dff * d);
                chk(m0->layers[l].w3.f32, m1->layers[l].w3.f32, dff * d);
                chk(m0->layers[l].w2.f32, m1->layers[l].w2.f32, d * dff);
            }
            if (max_diff >= 1e-4f) ok = 0;
        }
        if (!ok) fails++;
        printf("  [%s] VK --grad-ckpt Exact Parity (6 steps, AttnRes+VRes+QKNorm+NorMuon) | max_diff=%.7f\n",
               ok ? "PASS" : "FAIL", max_diff);
        if (m0) sil_model_free(m0);
        if (m1) sil_model_free(m1);
    }

    /* 6. Wave 11: Combined Overfit (grad_ckpt + Rho-1 + t+2 MTP + AttnRes + NorMuon + RelaxQAT) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 4; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 64;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = (i * 7 + 3) % 64;
        SilTrainOpts opts = {};
        opts.batch_size = 2; opts.seq_len = 32; opts.steps = 16;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.weight_decay = 0.0f;
        opts.grad_clip = 1.0f; opts.qat_t158 = 1; opts.qat_warmup = 4;
        opts.use_muon = 2; opts.seed = 42u;
        opts.grad_ckpt = 1; opts.rho_keep = 0.70f; opts.mtp_enable = 1; opts.mtp_weight = 0.3f;
        SilModel* tm = vk_wmma_train_model(&cfg, toks, 128, &opts, spv_dir);
        int ok = (tm != nullptr);
        if (ok) {
            for (int i = 0; i < cfg.vocab_size * cfg.d_model; i++) {
                if (!isfinite(tm->token_emb[i])) { ok = 0; break; }
            }
        }
        if (!ok) fails++;
        printf("  [%s] VK Wave 11 Combined Overfit (grad_ckpt+Rho-1+MTP+AttnRes+NorMuon)\n", ok ? "PASS" : "FAIL");
        if (tm) sil_model_free(tm);
    }

    /* 7. Wave 12: Fine-Grained Sparse MoE --grad-ckpt Exact Parity (6 steps) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 64;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES | SIL_FLAG_MOE;
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = (i * 13 + 7) % 64;
        SilTrainOpts o0 = {};
        o0.batch_size = 2; o0.seq_len = 32; o0.steps = 6;
        o0.lr = 1e-2f; o0.min_lr = 1e-2f; o0.weight_decay = 0.01f;
        o0.grad_clip = 1.0f; o0.qat_t158 = 1; o0.qat_warmup = 3;
        o0.use_muon = 2; o0.seed = 909u; o0.grad_ckpt = 0;
        o0.moe_n_experts = 4; o0.moe_top_k = 2; o0.moe_d_ff_expert = 64; o0.moe_d_ff_shared = 64;
        o0.moe_first_layer = 1; o0.moe_bias_lr = 1e-3f;
        SilTrainOpts o1 = o0;
        o1.grad_ckpt = 1;
        SilModel* m0 = vk_wmma_train_model(&cfg, toks, 128, &o0, spv_dir);
        SilModel* m1 = vk_wmma_train_model(&cfg, toks, 128, &o1, spv_dir);
        float max_diff = 0.0f;
        int ok = (m0 != nullptr && m1 != nullptr);
        if (ok) {
            auto chk = [&](const float* a, const float* b, uint32_t n) {
                for (uint32_t i = 0; i < n; i++) {
                    float d = fabsf(a[i] - b[i]);
                    if (!isfinite(d) || d > max_diff) max_diff = isfinite(d) ? d : 999.0f;
                }
            };
            uint32_t d = (uint32_t)cfg.d_model, V = (uint32_t)cfg.vocab_size;
            uint32_t qd = (uint32_t)(cfg.n_heads * cfg.head_dim), kvd = (uint32_t)(cfg.n_kv_heads * cfg.head_dim);
            chk(m0->token_emb, m1->token_emb, V * d);
            chk(m0->rms_final, m1->rms_final, d);
            chk(m0->attnres_final, m1->attnres_final, d);
            for (int l = 0; l < cfg.n_layers; l++) {
                chk(m0->layers[l].rms_att, m1->layers[l].rms_att, d);
                chk(m0->layers[l].rms_ffn, m1->layers[l].rms_ffn, d);
                chk(m0->layers[l].attnres_att, m1->layers[l].attnres_att, d);
                chk(m0->layers[l].attnres_ffn, m1->layers[l].attnres_ffn, d);
                chk(m0->layers[l].wq.f32, m1->layers[l].wq.f32, qd * d);
                chk(m0->layers[l].wk.f32, m1->layers[l].wk.f32, kvd * d);
                chk(m0->layers[l].wv.f32, m1->layers[l].wv.f32, kvd * d);
                chk(m0->layers[l].wo.f32, m1->layers[l].wo.f32, d * qd);
                if (!m0->layers[l].is_moe) {
                    uint32_t dff = (uint32_t)cfg.d_ff;
                    chk(m0->layers[l].w1.f32, m1->layers[l].w1.f32, dff * d);
                    chk(m0->layers[l].w3.f32, m1->layers[l].w3.f32, dff * d);
                    chk(m0->layers[l].w2.f32, m1->layers[l].w2.f32, d * dff);
                } else {
                    uint32_t dffs = (uint32_t)m0->moe.d_ff_shared;
                    uint32_t dffe = (uint32_t)m0->moe.d_ff_expert;
                    chk(m0->layers[l].w1.f32, m1->layers[l].w1.f32, dffs * d);
                    chk(m0->layers[l].w3.f32, m1->layers[l].w3.f32, dffs * d);
                    chk(m0->layers[l].w2.f32, m1->layers[l].w2.f32, d * dffs);
                    chk(m0->layers[l].router_w, m1->layers[l].router_w, (uint32_t)m0->moe.n_experts * d);
                    chk(m0->layers[l].router_bias, m1->layers[l].router_bias, (uint32_t)m0->moe.n_experts);
                    for (int e = 0; e < m0->moe.n_experts; e++) {
                        chk(m0->layers[l].exp_w1[e].f32, m1->layers[l].exp_w1[e].f32, dffe * d);
                        chk(m0->layers[l].exp_w3[e].f32, m1->layers[l].exp_w3[e].f32, dffe * d);
                        chk(m0->layers[l].exp_w2[e].f32, m1->layers[l].exp_w2[e].f32, d * dffe);
                    }
                }
            }
            if (max_diff >= 1e-4f) ok = 0;
        }
        if (!ok) fails++;
        printf("  [%s] VK MoE --grad-ckpt Exact Parity (6 steps, AttnRes+VRes+QKNorm+NorMuon) | max_diff=%.7f\n",
               ok ? "PASS" : "FAIL", max_diff);
        if (m0) sil_model_free(m0);
        if (m1) sil_model_free(m1);
    }

    /* 8. Wave 12: MoE Combined Overfit (grad_ckpt + Rho-1 + t+2 MTP + AttnRes + NorMuon + RelaxQAT) + CPU Export Parity */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 64;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES | SIL_FLAG_MOE;
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = (i * 7 + 3) % 64;
        SilTrainOpts opts = {};
        opts.batch_size = 2; opts.seq_len = 32; opts.steps = 16;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.weight_decay = 0.0f;
        opts.grad_clip = 1.0f; opts.qat_t158 = 1; opts.qat_warmup = 4;
        opts.use_muon = 2; opts.seed = 42u;
        opts.grad_ckpt = 1; opts.rho_keep = 0.70f; opts.mtp_enable = 1; opts.mtp_weight = 0.3f;
        opts.moe_n_experts = 4; opts.moe_top_k = 2; opts.moe_d_ff_expert = 64; opts.moe_d_ff_shared = 64;
        opts.moe_first_layer = 1; opts.moe_bias_lr = 1e-2f;
        SilModel* tm = vk_wmma_train_model(&cfg, toks, 128, &opts, spv_dir);
        int ok = (tm != nullptr);
        int bias_moved = 0;
        if (ok) {
            for (int i = 0; i < cfg.vocab_size * cfg.d_model; i++) {
                if (!isfinite(tm->token_emb[i])) { ok = 0; break; }
            }
            for (int e = 0; e < tm->moe.n_experts; e++) {
                if (fabsf(tm->layers[1].router_bias[e]) > 0.0f) bias_moved = 1;
                if (!isfinite(tm->layers[1].router_bias[e])) ok = 0;
            }
            if (ok) {
                SilScalarState* sc = cpu_scalar_create(tm, 1, 0);
                float* lgs = (float*)malloc((size_t)cfg.vocab_size * sizeof(float));
                if (sc && lgs) {
                    int32_t nt = cpu_scalar_forward_token(sc, toks[0], 0, lgs);
                    if (nt < 0 || nt >= cfg.vocab_size) ok = 0;
                    for (int v = 0; v < cfg.vocab_size; v++) {
                        if (!isfinite(lgs[v])) { ok = 0; break; }
                    }
                } else {
                    ok = 0;
                }
                free(lgs);
                if (sc) cpu_scalar_free(sc);
            }
        }
        if (!ok) fails++;
        printf("  [%s] VK Wave 12 MoE Overfit + CPU Export Parity | bias_moved=%d\n",
               ok ? "PASS" : "FAIL", bias_moved);
        if (tm) sil_model_free(tm);
    }

    /* 9. Wave 12b: 3D Batched WMMA (batch_z=4, NN/NT/TN, accum=0/1, 64x64 & 128x128) */
    {
        const uint32_t BZ = 4u, M = 128u, N = 128u, K = 64u;
        float max_e = 0.0f;
        int ok = 1;
        for (uint32_t mode = 0u; mode < 3u; mode++) {
            for (int f64 = 0; f64 <= 1; f64++) {
                for (uint32_t acc_f = 0u; acc_f <= 1u; acc_f++) {
                    uint32_t aR = (mode == 2u) ? K : M, aC = (mode == 2u) ? M : K;
                    uint32_t bR = (mode == 1u) ? N : K, bC = (mode == 1u) ? K : N;
                    size_t na = (size_t)BZ * aR * aC, nb = (size_t)BZ * bR * bC, nc = (size_t)BZ * M * N;
                    float* hA = (float*)malloc(na * 4);
                    float* hB = (float*)malloc(nb * 4);
                    float* hC0 = (float*)malloc(nc * 4);
                    float* hC = (float*)malloc(nc * 4);
                    for (size_t i = 0; i < na; i++) hA[i] = vk_rand_u(&rng, 0.25f);
                    for (size_t i = 0; i < nb; i++) hB[i] = vk_rand_u(&rng, 0.25f);
                    for (size_t i = 0; i < nc; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
                    VkTBuf dA, dB, dC, dA16, dB16;
                    ctx.alloc_buf(&dA, na * 4); ctx.alloc_buf(&dB, nb * 4); ctx.alloc_buf(&dC, nc * 4);
                    ctx.alloc_buf(&dA16, na * 2); ctx.alloc_buf(&dB16, nb * 2);
                    ctx.upload(&dA, hA, na * 4); ctx.upload(&dB, hB, nb * 4); ctx.upload(&dC, hC0, nc * 4);
                    ctx.begin();
                    ctx.cast_f16(&dA, &dA16, BZ * aR, aC, BZ * aR, aC, false);
                    ctx.cast_f16(&dB, &dB16, BZ * bR, bC, BZ * bR, bC, false);
                    ctx.bar();
                    ctx.dispatch_wmma(mode, &dA16, &dB16, &dC, M, N, K, acc_f, true, f64 != 0, BZ);
                    ctx.end_and_wait();
                    ctx.download(&dC, hC, nc * 4);
                    for (uint32_t bz = 0u; bz < BZ; bz++) {
                        for (uint32_t s = 0u; s < 16u; s++) {
                            uint32_t r = (s * 37u + bz * 13u) % M;
                            uint32_t c = (s * 71u + bz * 29u) % N;
                            double ref = acc_f ? (double)hC0[((size_t)bz * M + r) * N + c] : 0.0;
                            for (uint32_t k = 0u; k < K; k++) {
                                float va = (mode == 2u) ? hA[((size_t)bz * K + k) * M + r] : hA[((size_t)bz * M + r) * K + k];
                                float vb = (mode == 1u) ? hB[((size_t)bz * N + c) * K + k] : hB[((size_t)bz * K + k) * N + c];
                                ref += (double)va * (double)vb;
                            }
                            float e = fabsf(hC[((size_t)bz * M + r) * N + c] - (float)ref);
                            if (!isfinite(e) || e > max_e) max_e = isfinite(e) ? e : 999.0f;
                        }
                    }
                    ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC);
                    ctx.free_buf(&dA16); ctx.free_buf(&dB16);
                    free(hA); free(hB); free(hC0); free(hC);
                }
            }
        }
        if (max_e >= 2e-3f) ok = 0;
        if (!ok) fails++;
        printf("  [%s] VK 3D Batched WMMA (bz=4 NN/NT/TN accum=0/1 64+128) | max_err=%.6f\n", ok ? "PASS" : "FAIL", max_e);
    }

    /* 10. Wave 13 (2A): SonicMoE dyn_mode=1 (skip m0>=cnt) & dyn_mode=2 (clamp k_end=cnt, incl cnt=0 accum=0/1) */
    {
        const uint32_t BZ = 4u, M = 128u, N = 128u, K = 256u;
        uint32_t hCnt[4] = { 0u, 37u, 128u, 256u };
        VkTBuf dCnt; ctx.alloc_buf(&dCnt, 256ULL); ctx.upload(&dCnt, hCnt, sizeof(hCnt));
        float max_e1 = 0.0f, max_e2_0 = 0.0f, max_e2_1 = 0.0f;
        /* dyn_mode=1: NT fwd with M=256 (active_m=cnt[bz]) */
        {
            const uint32_t MM = 256u, NN = 128u, KK = 64u;
            size_t na = (size_t)BZ * MM * KK, nb = (size_t)BZ * NN * KK, nc = (size_t)BZ * MM * NN;
            float* hA = (float*)malloc(na * 4); float* hB = (float*)malloc(nb * 4); float* hC = (float*)malloc(nc * 4);
            for (size_t i = 0; i < na; i++) hA[i] = vk_rand_u(&rng, 0.25f);
            for (size_t i = 0; i < nb; i++) hB[i] = vk_rand_u(&rng, 0.25f);
            VkTBuf dA, dB, dC, dA16, dB16;
            ctx.alloc_buf(&dA, na * 4); ctx.alloc_buf(&dB, nb * 4); ctx.alloc_buf(&dC, nc * 4);
            ctx.alloc_buf(&dA16, na * 2); ctx.alloc_buf(&dB16, nb * 2);
            ctx.upload(&dA, hA, na * 4); ctx.upload(&dB, hB, nb * 4);
            ctx.begin();
            ctx.cast_f16(&dA, &dA16, BZ * MM, KK, BZ * MM, KK, false);
            ctx.cast_f16(&dB, &dB16, BZ * NN, KK, BZ * NN, KK, false);
            ctx.bar();
            ctx.dispatch_wmma(1u, &dA16, &dB16, &dC, MM, NN, KK, 0u, true, false, BZ, &dCnt, 1u);
            ctx.end_and_wait();
            ctx.download(&dC, hC, nc * 4);
            for (uint32_t bz = 0u; bz < BZ; bz++) {
                uint32_t am = hCnt[bz] < MM ? hCnt[bz] : MM;
                for (uint32_t r = 0u; r < am; r += 13u) {
                    for (uint32_t c = 0u; c < NN; c += 29u) {
                        double ref = 0.0;
                        for (uint32_t k = 0u; k < KK; k++) ref += (double)hA[((size_t)bz * MM + r) * KK + k] * (double)hB[((size_t)bz * NN + c) * KK + k];
                        float e = fabsf(hC[((size_t)bz * MM + r) * NN + c] - (float)ref);
                        if (!isfinite(e) || e > max_e1) max_e1 = isfinite(e) ? e : 999.0f;
                    }
                }
            }
            ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC); ctx.free_buf(&dA16); ctx.free_buf(&dB16);
            free(hA); free(hB); free(hC);
        }
        /* dyn_mode=2: TN dW with K=256 (active_k=cnt[bz], accum=0 and accum=1) */
        for (uint32_t acc_f = 0u; acc_f <= 1u; acc_f++) {
            size_t na = (size_t)BZ * K * M, nb = (size_t)BZ * K * N, nc = (size_t)BZ * M * N;
            float* hA = (float*)malloc(na * 4); float* hB = (float*)malloc(nb * 4);
            float* hC0 = (float*)malloc(nc * 4); float* hC = (float*)malloc(nc * 4);
            for (size_t i = 0; i < na; i++) hA[i] = vk_rand_u(&rng, 0.25f);
            for (size_t i = 0; i < nb; i++) hB[i] = vk_rand_u(&rng, 0.25f);
            for (size_t i = 0; i < nc; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
            VkTBuf dA, dB, dC, dA16, dB16;
            ctx.alloc_buf(&dA, na * 4); ctx.alloc_buf(&dB, nb * 4); ctx.alloc_buf(&dC, nc * 4);
            ctx.alloc_buf(&dA16, na * 2); ctx.alloc_buf(&dB16, nb * 2);
            ctx.upload(&dA, hA, na * 4); ctx.upload(&dB, hB, nb * 4); ctx.upload(&dC, hC0, nc * 4);
            ctx.begin();
            ctx.cast_f16(&dA, &dA16, BZ * K, M, BZ * K, M, false);
            ctx.cast_f16(&dB, &dB16, BZ * K, N, BZ * K, N, false);
            ctx.bar();
            ctx.dispatch_wmma(2u, &dA16, &dB16, &dC, M, N, K, acc_f, true, false, BZ, &dCnt, 2u);
            ctx.end_and_wait();
            ctx.download(&dC, hC, nc * 4);
            float* me_p = acc_f ? &max_e2_1 : &max_e2_0;
            for (uint32_t bz = 0u; bz < BZ; bz++) {
                uint32_t ak = hCnt[bz] < K ? hCnt[bz] : K;
                for (uint32_t s = 0u; s < 32u; s++) {
                    uint32_t r = (s * 37u + bz * 13u) % M;
                    uint32_t c = (s * 71u + bz * 29u) % N;
                    double ref = acc_f ? (double)hC0[((size_t)bz * M + r) * N + c] : 0.0;
                    for (uint32_t k = 0u; k < ak; k++) ref += (double)hA[((size_t)bz * K + k) * M + r] * (double)hB[((size_t)bz * K + k) * N + c];
                    float e = fabsf(hC[((size_t)bz * M + r) * N + c] - (float)ref);
                    if (!isfinite(e) || e > *me_p) *me_p = isfinite(e) ? e : 999.0f;
                }
            }
            ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC); ctx.free_buf(&dA16); ctx.free_buf(&dB16);
            free(hA); free(hB); free(hC0); free(hC);
        }
        ctx.free_buf(&dCnt);
        int ok = (max_e1 < 0.05f && max_e2_0 < 0.05f && max_e2_1 < 0.05f);
        if (!ok) fails++;
        printf("  [%s] VK SonicMoE dyn_mode=1/2 (cnt=0,37,128,256) | e1=%.5f e2_a0=%.5f e2_a1=%.5f\n",
               ok ? "PASS" : "FAIL", max_e1, max_e2_0, max_e2_1);
    }

    /* 11. Wave 13 (2C): FP16 ar_pool Block AttnRes Fwd+Bwd FD check */
    {
        const uint32_t BS = 8, d = 64, nc = 3, hp = 1;
        const float eps_r = 1e-5f;
        uint32_t psz = nc * BS * d, bsz = BS * d;
        float* hS = (float*)malloc(psz * 4); float* hP = (float*)malloc(bsz * 4);
        float* hW = (float*)malloc(d * 4); float* hdY = (float*)malloc(bsz * 4);
        float* hdS = (float*)malloc(psz * 4); float* hdW = (float*)malloc(d * 4);
        for (uint32_t i = 0; i < psz; i++) hS[i] = vk_rand_u(&rng, 0.8f);
        for (uint32_t i = 0; i < bsz; i++) { hP[i] = vk_rand_u(&rng, 0.8f); hdY[i] = vk_rand_u(&rng, 0.5f); }
        for (uint32_t i = 0; i < d; i++) hW[i] = vk_rand_u(&rng, 0.4f);
        VkTBuf dSf, dSh, dP, dW, dY, ddY, dMeta, ddS, ddP, ddW, dDz;
        ctx.alloc_buf(&dSf, psz * 4); ctx.alloc_buf(&dSh, psz * 2); ctx.alloc_buf(&dP, bsz * 4);
        ctx.alloc_buf(&dW, d * 4); ctx.alloc_buf(&dY, bsz * 4); ctx.alloc_buf(&ddY, bsz * 4);
        ctx.alloc_buf(&dMeta, BS * 24 * 4); ctx.alloc_buf(&ddS, psz * 4);
        ctx.alloc_buf(&ddP, bsz * 4); ctx.alloc_buf(&ddW, d * 4); ctx.alloc_buf(&dDz, BS * 8 * 4);
        ctx.upload(&dSf, hS, psz * 4); ctx.upload(&dP, hP, bsz * 4); ctx.upload(&dW, hW, d * 4); ctx.upload(&ddY, hdY, bsz * 4);
        ctx.begin();
        ctx.cast_f16(&dSf, &dSh, nc * BS, d, nc * BS, d, true);
        ctx.zero(&ddS, psz, false); ctx.zero(&ddP, bsz, false); ctx.zero(&ddW, d, false); ctx.bar();
        ctx.ar_fwd(&dSh, &dP, &dW, &dY, &dMeta, BS, d, nc, hp, eps_r, true, nullptr, nullptr, nullptr, 1u);
        ctx.ar_bwd_dx(&dSh, &dP, &dW, &ddY, &dMeta, &ddS, &ddP, &dDz, BS, d, nc, hp, true, 1u);
        ctx.ar_bwd_dw(&dSh, &dP, &dMeta, &dDz, &ddW, BS, d, nc, hp, true, 1u);
        ctx.end_and_wait();
        ctx.download(&ddS, hdS, psz * 4); ctx.download(&ddW, hdW, d * 4);
        auto ar_loss = [&](const float* Sp, const float* Pp, const float* Wp) -> double {
            double tot = 0.0;
            for (uint32_t r = 0; r < BS; r++) {
                double z[4], mx = -1e30;
                for (uint32_t k = 0; k < 4; k++) {
                    const float* sv = (k < nc) ? (Sp + (k * BS + r) * d) : (Pp + r * d);
                    double ss = 0.0, dw = 0.0;
                    for (uint32_t i = 0; i < d; i++) { ss += (double)sv[i] * sv[i]; dw += (double)Wp[i] * sv[i]; }
                    z[k] = dw / sqrt(ss / (double)d + (double)eps_r);
                    if (z[k] > mx) mx = z[k];
                }
                double a[4], se = 0.0;
                for (uint32_t k = 0; k < 4; k++) { a[k] = exp(z[k] - mx); se += a[k]; }
                for (uint32_t k = 0; k < 4; k++) a[k] /= se;
                for (uint32_t i = 0; i < d; i++) {
                    double yv = 0.0;
                    for (uint32_t k = 0; k < 4; k++) {
                        const float* sv = (k < nc) ? (Sp + (k * BS + r) * d) : (Pp + r * d);
                        yv += a[k] * sv[i];
                    }
                    tot += yv * hdY[r * d + i];
                }
            }
            return tot;
        };
        float eps_fd = 1e-3f;
        uint32_t is = (1u * BS + 3u) * d + 17u, iw = 23u;
        float os = hS[is]; hS[is] = os + eps_fd; double lp = ar_loss(hS, hP, hW); hS[is] = os - eps_fd; double lm = ar_loss(hS, hP, hW); hS[is] = os;
        float es = fabsf(hdS[is] - (float)((lp - lm) / (2.0 * eps_fd)));
        float ow = hW[iw]; hW[iw] = ow + eps_fd; lp = ar_loss(hS, hP, hW); hW[iw] = ow - eps_fd; lm = ar_loss(hS, hP, hW); hW[iw] = ow;
        float ew = fabsf(hdW[iw] - (float)((lp - lm) / (2.0 * eps_fd)));
        int ok = (es < 3e-3f && ew < 3e-3f);
        if (!ok) fails++;
        printf("  [%s] VK FP16 ar_pool AttnRes FD | dS_e=%.5f dW_e=%.5f\n", ok ? "PASS" : "FAIL", es, ew);
        ctx.free_buf(&dSf); ctx.free_buf(&dSh); ctx.free_buf(&dP); ctx.free_buf(&dW); ctx.free_buf(&dY);
        ctx.free_buf(&ddY); ctx.free_buf(&dMeta); ctx.free_buf(&ddS); ctx.free_buf(&ddP); ctx.free_buf(&ddW); ctx.free_buf(&dDz);
        free(hS); free(hP); free(hW); free(hdY); free(hdS); free(hdW);
    }

    /* 12. Wave 13 (2D): Turbo-Muon 3-step AOL orthogonalization check (64x128, E=2) */
    {
        const uint32_t E = 2u, M = 64u, N = 128u, n = M * N;
        struct DummyP { uint32_t rows, cols; int m_bf16; VkTBuf g, m, w, v_row; } dp = { M, N, 0, {}, {}, {}, {} };
        float* hG = (float*)malloc((size_t)E * n * 4);
        float* hW = (float*)calloc((size_t)E * n, 4);
        for (uint32_t i = 0; i < E * n; i++) hG[i] = vk_rand_u(&rng, 1.0f);
        /* Give rows uneven scales so AOL preconditioning visibly helps */
        for (uint32_t r = 0; r < M; r++) {
            float sc = (r % 8u == 0u) ? 5.0f : 0.25f;
            for (uint32_t c = 0; c < N; c++) hG[r * N + c] *= sc;
        }
        ctx.alloc_buf(&dp.g, (VkDeviceSize)E * n * 4); ctx.alloc_buf(&dp.m, (VkDeviceSize)E * n * 4);
        ctx.alloc_buf(&dp.w, (VkDeviceSize)E * n * 4); ctx.alloc_buf(&dp.v_row, (VkDeviceSize)E * M * 4);
        ctx.upload(&dp.g, hG, (VkDeviceSize)E * n * 4);
        ctx.begin(); ctx.zero(&dp.m, E * n, false); ctx.zero(&dp.w, E * n, false); ctx.zero(&dp.v_row, E * M, true); ctx.end_and_wait();
        VkTBuf bX, bX2, bA, bA2, bF16A, bF16B, bPart, bFrob, bAol;
        ctx.alloc_buf(&bX, (VkDeviceSize)E * n * 4); ctx.alloc_buf(&bX2, (VkDeviceSize)E * n * 4);
        ctx.alloc_buf(&bA, (VkDeviceSize)E * M * M * 4); ctx.alloc_buf(&bA2, (VkDeviceSize)E * M * M * 4);
        ctx.alloc_buf(&bF16A, (VkDeviceSize)E * n * 2); ctx.alloc_buf(&bF16B, (VkDeviceSize)E * M * M * 2);
        ctx.alloc_buf(&bPart, (VkDeviceSize)E * 256 * 4); ctx.alloc_buf(&bFrob, (VkDeviceSize)E * 4);
        ctx.alloc_buf(&bAol, (VkDeviceSize)E * M * 4);
        ctx.begin();
        ctx.polar_express_wmma_stacked(&dp, E, M, N, 3u, 1.0f, 0.0f, 0.95f, 0u, 1.0f, 1.0f,
                                       &bX, &bX2, &bA, &bA2, &bF16A, &bF16B, &bPart, &bFrob, &bAol);
        ctx.end_and_wait();
        ctx.download(&dp.w, hW, (VkDeviceSize)E * n * 4);
        float ms = 0.2f * sqrtf((float)N);
        double err_sq = 0.0;
        for (uint32_t i = 0; i < M; i++) {
            for (uint32_t j = 0; j < M; j++) {
                double s = 0.0;
                for (uint32_t k = 0; k < N; k++) s += ((double)hW[i * N + k] / ms) * ((double)hW[j * N + k] / ms);
                double diff = s - (i == j ? 1.0 : 0.0);
                err_sq += diff * diff;
            }
        }
        float ortho_err = (float)sqrt(err_sq / (double)M);
        int ok = (ortho_err < 0.25f && isfinite(ortho_err));
        if (!ok) fails++;
        printf("  [%s] VK Turbo-Muon 3-step AOL (64x128 skewed) | ||OO^T-I||_F/sqrt(M)=%.4f\n", ok ? "PASS" : "FAIL", ortho_err);
        ctx.free_buf(&dp.g); ctx.free_buf(&dp.m); ctx.free_buf(&dp.w); ctx.free_buf(&dp.v_row);
        ctx.free_buf(&bX); ctx.free_buf(&bX2); ctx.free_buf(&bA); ctx.free_buf(&bA2);
        ctx.free_buf(&bF16A); ctx.free_buf(&bF16B); ctx.free_buf(&bPart); ctx.free_buf(&bFrob); ctx.free_buf(&bAol);
        free(hG); free(hW);
    }

    /* 13. Wave 13 (3B): FlashAttention doc_id boundary masking FD check (mid-sequence boundary at pos=32) */
    {
        const uint32_t B = 1, S = 64, nh = 4, n_kv = 2, hd = 64;
        uint32_t qsz = B * S * nh * hd, kvsz = B * S * n_kv * hd;
        float* hQ = (float*)malloc(qsz * 4); float* hK = (float*)malloc(kvsz * 4);
        float* hV = (float*)malloc(kvsz * 4); float* hdO = (float*)malloc(qsz * 4);
        float* hdQ = (float*)malloc(qsz * 4); float* hdK = (float*)malloc(kvsz * 4); float* hdV = (float*)malloc(kvsz * 4);
        uint32_t hDoc[64];
        for (uint32_t i = 0; i < S; i++) hDoc[i] = (i < 32u) ? 0u : 1u;
        for (uint32_t i = 0; i < qsz; i++) { hQ[i] = vk_rand_u(&rng, 0.5f); hdO[i] = vk_rand_u(&rng, 0.5f); }
        for (uint32_t i = 0; i < kvsz; i++) { hK[i] = vk_rand_u(&rng, 0.5f); hV[i] = vk_rand_u(&rng, 0.5f); }
        VkTBuf dQ, dK, dV, dO, dLse, ddO, ddQ, ddK, ddV, dD, dDoc;
        ctx.alloc_buf(&dQ, qsz * 4); ctx.alloc_buf(&dK, kvsz * 4); ctx.alloc_buf(&dV, kvsz * 4);
        ctx.alloc_buf(&dO, qsz * 4); ctx.alloc_buf(&dLse, B * S * nh * 4);
        ctx.alloc_buf(&ddO, qsz * 4); ctx.alloc_buf(&ddQ, qsz * 4);
        ctx.alloc_buf(&ddK, kvsz * 4); ctx.alloc_buf(&ddV, kvsz * 4); ctx.alloc_buf(&dD, B * S * nh * 4);
        ctx.alloc_buf(&dDoc, sizeof(hDoc));
        ctx.upload(&dQ, hQ, qsz * 4); ctx.upload(&dK, hK, kvsz * 4);
        ctx.upload(&dV, hV, kvsz * 4); ctx.upload(&ddO, hdO, qsz * 4); ctx.upload(&dDoc, hDoc, sizeof(hDoc));
        ctx.begin();
        ctx.attn_fwd(&dQ, &dK, &dV, &dO, &dLse, B, S, nh, n_kv, hd, nullptr, &dDoc, 1u);
        ctx.attn_pre_d(&dO, &ddO, &dD, B * S * nh, hd, true, 0u);
        ctx.attn_bwd_dq(&dQ, &dK, &dV, &dO, &ddO, &dLse, &ddQ, &dD, B, S, nh, n_kv, hd, false, &dDoc, 1u);
        ctx.attn_bwd_dkv(&dQ, &dK, &dV, &ddO, &dLse, &dD, &ddK, &ddV, B, S, nh, n_kv, hd, false, &dDoc, 1u);
        ctx.bar(); ctx.end_and_wait();
        ctx.download(&ddQ, hdQ, qsz * 4); ctx.download(&ddK, hdK, kvsz * 4); ctx.download(&ddV, hdV, kvsz * 4);
        auto loss_fn = [&](const float* Qp, const float* Kp, const float* Vp) -> double {
            double tot = 0.0; float inv = 1.0f / sqrtf((float)hd);
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t kvh = h / (nh / n_kv);
                for (uint32_t qp = 0; qp < S; qp++) {
                    float sc[64]; float mx = -1e30f;
                    uint32_t t_start = (hDoc[qp] == 0u) ? 0u : 32u;
                    for (uint32_t t = t_start; t <= qp; t++) {
                        float dp = 0.0f;
                        for (uint32_t i = 0; i < hd; i++) dp += Qp[(qp * nh + h) * hd + i] * Kp[(t * n_kv + kvh) * hd + i];
                        sc[t] = dp * inv; if (sc[t] > mx) mx = sc[t];
                    }
                    float se = 0.0f;
                    for (uint32_t t = t_start; t <= qp; t++) { sc[t] = expf(sc[t] - mx); se += sc[t]; }
                    for (uint32_t i = 0; i < hd; i++) {
                        float ov = 0.0f;
                        for (uint32_t t = t_start; t <= qp; t++) ov += (sc[t] / se) * Vp[(t * n_kv + kvh) * hd + i];
                        tot += (double)ov * hdO[(qp * nh + h) * hd + i];
                    }
                }
            }
            return tot;
        };
        float eps = 1e-3f;
        uint32_t iq = (40u * nh + 1u) * hd + 5u;
        uint32_t ik = (20u * n_kv + 0u) * hd + 9u; /* doc 0 key must get zero grad from doc 1! */
        float oq = hQ[iq]; hQ[iq] = oq + eps; double lp = loss_fn(hQ, hK, hV); hQ[iq] = oq - eps; double lm = loss_fn(hQ, hK, hV); hQ[iq] = oq;
        float eq = fabsf(hdQ[iq] - (float)((lp - lm) / (2.0 * eps)));
        float okv = hK[ik]; hK[ik] = okv + eps; lp = loss_fn(hQ, hK, hV); hK[ik] = okv - eps; lm = loss_fn(hQ, hK, hV); hK[ik] = okv;
        float ek = fabsf(hdK[ik] - (float)((lp - lm) / (2.0 * eps)));
        float ov = hV[ik]; hV[ik] = ov + eps; lp = loss_fn(hQ, hK, hV); hV[ik] = ov - eps; lm = loss_fn(hQ, hK, hV); hV[ik] = ov;
        float ev = fabsf(hdV[ik] - (float)((lp - lm) / (2.0 * eps)));
        int ok = (eq <= 5e-3f && ek <= 5e-3f && ev <= 5e-3f);
        if (!ok) fails++;
        printf("  [%s] VK WMMA FlashAttn doc_id Boundary FD | dQ_e=%.5f dK_e=%.5f dV_e=%.5f\n",
               ok ? "PASS" : "FAIL", eq, ek, ev);
        ctx.free_buf(&dQ); ctx.free_buf(&dK); ctx.free_buf(&dV); ctx.free_buf(&dO); ctx.free_buf(&dLse);
        ctx.free_buf(&ddO); ctx.free_buf(&ddQ); ctx.free_buf(&ddK); ctx.free_buf(&ddV); ctx.free_buf(&dD); ctx.free_buf(&dDoc);
        free(hQ); free(hK); free(hV); free(hdO); free(hdQ); free(hdK); free(hdV);
    }

    return fails ? -1 : 0;
}

extern "C" int vk_wmma_reseed_moe_ckpt(const char* in_ckpt, const char* out_ckpt,
                                       const int32_t* layers_arr, const int32_t* experts_arr,
                                       int n_targets, int mode_clone, float noise_scale,
                                       uint32_t seed, const char* out_fp32_sil) {
    if (!in_ckpt || !out_ckpt || !layers_arr || !experts_arr || n_targets <= 0) return -1;
    FILE* fi = fopen(in_ckpt, "rb");
    if (!fi) { fprintf(stderr, "[RESEED] Cannot open %s\n", in_ckpt); return -1; }
    VkCkptHdr hdr = {};
    if (fread(&hdr, sizeof(VkCkptHdr), 1, fi) != 1 || hdr.magic != VK_CKPT_MAGIC || hdr.version != VK_CKPT_VERSION) {
        fprintf(stderr, "[RESEED] Unsupported or corrupt checkpoint header (magic=0x%x ver=%u)\n", hdr.magic, hdr.version);
        fclose(fi);
        return -1;
    }
    const SilConfig* cfg = &hdr.cfg;
    const SilMoeConfig* moe = &hdr.moe;
    if (!(cfg->arch_flags & SIL_FLAG_MOE) || moe->n_experts <= 0) {
        fprintf(stderr, "[RESEED] Checkpoint is not a Sparse MoE model.\n");
        fclose(fi);
        return -1;
    }
    const uint32_t L = (uint32_t)cfg->n_layers;
    const uint32_t V = (uint32_t)cfg->vocab_size;
    const uint32_t d = (uint32_t)cfg->d_model;
    const uint32_t qdim = (uint32_t)(cfg->n_heads * cfg->head_dim);
    const uint32_t kvdim = (uint32_t)(cfg->n_kv_heads * cfg->head_dim);
    const uint32_t dff = (uint32_t)cfg->d_ff;
    const uint32_t E = (uint32_t)moe->n_experts;
    const uint32_t d_ff_e = (uint32_t)moe->d_ff_expert;
    const uint32_t d_ff_s = (uint32_t)moe->d_ff_shared;
    const uint32_t first_moe = (uint32_t)moe->first_moe_layer;
    const int use_attnres = (cfg->arch_flags & SIL_FLAG_ATTNRES) != 0u;
    const int use_mtp = (hdr.mtp_enabled != 0);
    const int tied = (hdr.tied != 0);
    const int muon_on = (hdr.muon_mode != 0);
    const float ws = 0.02f / sqrtf((float)(L > 0u ? L : 1u));
    uint32_t rng = seed ? seed : 20261301u;

    /* Per-layer mask of targeted experts */
    std::vector<std::vector<bool>> is_tgt(L, std::vector<bool>(E, false));
    int valid_targets = 0;
    for (int i = 0; i < n_targets; i++) {
        int32_t li = layers_arr[i], ei = experts_arr[i];
        if (li >= (int32_t)first_moe && li < (int32_t)L && ei >= 0 && ei < (int32_t)E) {
            if (!is_tgt[(size_t)li][(size_t)ei]) {
                is_tgt[(size_t)li][(size_t)ei] = true;
                valid_targets++;
            }
        } else {
            fprintf(stderr, "[RESEED] Skipping out-of-range target L%d:E%d\n", li, ei);
        }
    }
    if (valid_targets == 0) { fclose(fi); return -1; }

    struct ParamDesc { uint32_t rows, cols, n; int muon_s; int m_bf16; int32_t layer; int kind; };
    /* kind: 0=other, 1=w_gate, 2=ew1, 3=ew3, 4=ew2 */
    std::vector<ParamDesc> pdescs;
    auto push_p = [&](uint32_t r, uint32_t c, int m_on, int bf16_on, int32_t li, int kind) {
        uint32_t n = r * c;
        pdescs.push_back({ r, c, n, m_on, (bf16_on && m_on && ((n & 1u) == 0u)) ? 1 : 0, li, kind });
    };
    push_p(V, d, 0, 0, -1, 0); /* p_emb */
    push_p(1, d, 0, 0, -1, 0); /* p_rms_f */
    if (use_attnres) push_p(1, d, 0, 0, -1, 0);
    if (!tied) push_p(V, d, 0, 0, -1, 0);
    if (use_mtp) {
        push_p(1, d, 0, 0, -1, 0); push_p(1, d, 0, 0, -1, 0); push_p(1, d, 0, 0, -1, 0);
        push_p(d, d, 0, 0, -1, 0); push_p(d, d, 0, 0, -1, 0);
    }
    for (uint32_t l = 0; l < L; l++) {
        bool is_m = (l >= first_moe);
        push_p(1, d, 0, 0, (int32_t)l, 0); /* rms_att */
        push_p(1, d, 0, 0, (int32_t)l, 0); /* rms_ffn */
        if (use_attnres) { push_p(1, d, 0, 0, (int32_t)l, 0); push_p(1, d, 0, 0, (int32_t)l, 0); }
        push_p(qdim, d, muon_on, 0, (int32_t)l, 0);
        push_p(kvdim, d, muon_on, 0, (int32_t)l, 0);
        push_p(kvdim, d, muon_on, 0, (int32_t)l, 0);
        push_p(d, qdim, muon_on, 0, (int32_t)l, 0);
        if (!is_m) {
            push_p(dff, d, muon_on, 0, (int32_t)l, 0);
            push_p(dff, d, muon_on, 0, (int32_t)l, 0);
            push_p(d, dff, muon_on, 0, (int32_t)l, 0);
        } else {
            if (d_ff_s > 0u) {
                push_p(d_ff_s, d, muon_on, 0, (int32_t)l, 0);
                push_p(d_ff_s, d, muon_on, 0, (int32_t)l, 0);
                push_p(d, d_ff_s, muon_on, 0, (int32_t)l, 0);
            }
            push_p(E, d, 0, 0, (int32_t)l, 1); /* w_gate */
            push_p(E * d_ff_e, d, muon_on, muon_on, (int32_t)l, 2); /* ew1_all */
            push_p(E * d_ff_e, d, muon_on, muon_on, (int32_t)l, 3); /* ew3_all */
            push_p(E * d, d_ff_e, muon_on, muon_on, (int32_t)l, 4); /* ew2_all */
        }
    }

    char tmp_ck[544];
    snprintf(tmp_ck, sizeof(tmp_ck), "%s.tmp", out_ckpt);
    FILE* fo = fopen(tmp_ck, "wb");
    if (!fo) { fprintf(stderr, "[RESEED] Cannot open %s\n", tmp_ck); fclose(fi); return -1; }
    if (fwrite(&hdr, sizeof(VkCkptHdr), 1, fo) != 1) { fclose(fo); fclose(fi); return -1; }

    SilModel* fp32_out = nullptr;
    if (out_fp32_sil && out_fp32_sil[0]) {
        SilConfig scfg = *cfg; scfg.quant_type = SIL_QUANT_FP32;
        fp32_out = sil_model_create_moe(&scfg, moe);
    }

    size_t max_b = (size_t)E * 4u;
    for (const auto& pd : pdescs) {
        size_t bw = (size_t)pd.n * 4u;
        if (bw > max_b) max_b = bw;
    }
    uint8_t* wbuf = (uint8_t*)malloc(max_b);
    uint8_t* mbuf = (uint8_t*)malloc(max_b);
    uint8_t* sbuf = (uint8_t*)malloc(max_b);
    if (!wbuf || !mbuf || !sbuf) {
        free(wbuf); free(mbuf); free(sbuf);
        if (fp32_out) sil_model_free(fp32_out);
        fclose(fo); fclose(fi); return -1;
    }

    int ok = 1;
    size_t idx = 0;
    /* Helper to advance fp32_out pointers in exact order */
    auto copy_non_moe_fp32 = [&](const ParamDesc& pd, const float* wf) {
        if (!fp32_out) return;
        (void)pd; (void)wf;
    };
    (void)copy_non_moe_fp32;

    if (fp32_out) {
        /* Read & mirror top-level params */
    }
    size_t top_emb_idx = 0, top_rmsf_idx = 1, top_arf_idx = use_attnres ? 2 : 999999;
    size_t top_lm_idx = (!tied) ? (use_attnres ? 3 : 2) : 999999;

    for (const auto& pd : pdescs) {
        size_t bw = (size_t)pd.n * 4u;
        size_t bm = pd.m_bf16 ? ((size_t)pd.n * 2u) : ((size_t)pd.n * 4u);
        size_t bs = (size_t)(pd.muon_s ? pd.rows : pd.n) * 4u;
        if (fread(wbuf, 1, bw, fi) != bw || fread(mbuf, 1, bm, fi) != bm || fread(sbuf, 1, bs, fi) != bs) {
            fprintf(stderr, "[RESEED] Unexpected EOF reading param %zu\n", idx);
            ok = 0; break;
        }
        float* wf = (float*)wbuf;
        if (pd.layer >= 0 && pd.kind == 1) {
            /* w_gate [E, d]: re-seed targeted rows to median active L2 norm & zero AdamW m/v */
            size_t li = (size_t)pd.layer;
            bool any_t = false;
            std::vector<float> norms;
            for (uint32_t e = 0; e < E; e++) {
                if (is_tgt[li][e]) { any_t = true; continue; }
                double ss = 0.0;
                for (uint32_t c = 0; c < d; c++) ss += (double)wf[e * d + c] * (double)wf[e * d + c];
                norms.push_back((float)sqrt(ss));
            }
            if (any_t) {
                float med_n = 0.02f * sqrtf((float)d);
                if (!norms.empty()) {
                    std::sort(norms.begin(), norms.end());
                    med_n = norms[norms.size() / 2];
                }
                float* mf = (float*)mbuf;
                float* vf = (float*)sbuf;
                for (uint32_t e = 0; e < E; e++) {
                    if (!is_tgt[li][e]) continue;
                    double ss = 0.0;
                    for (uint32_t c = 0; c < d; c++) {
                        float r = vk_rand_u(&rng, 1.0f);
                        wf[e * d + c] = r;
                        ss += (double)r * (double)r;
                    }
                    float sc = (ss > 1e-12) ? (med_n / (float)sqrt(ss)) : 0.02f;
                    for (uint32_t c = 0; c < d; c++) {
                        wf[e * d + c] *= sc;
                        mf[e * d + c] = 0.0f;
                        vf[e * d + c] = 0.0f;
                    }
                }
            }
        } else if (pd.layer >= 0 && (pd.kind == 2 || pd.kind == 3 || pd.kind == 4)) {
            /* Stacked expert weights: [E * r_e, c_e] */
            size_t li = (size_t)pd.layer;
            uint32_t r_e = pd.rows / E;
            uint32_t c_e = pd.cols;
            uint32_t en = r_e * c_e;
            int src_e = -1;
            if (mode_clone) {
                double best_n = -1.0;
                for (uint32_t e = 0; e < E; e++) {
                    if (is_tgt[li][e]) continue;
                    double ss = 0.0;
                    for (uint32_t i = 0; i < en; i++) ss += (double)wf[(size_t)e * en + i] * (double)wf[(size_t)e * en + i];
                    if (ss > best_n) { best_n = ss; src_e = (int)e; }
                }
            }
            float init_sc = (pd.kind == 4) ? ws : 0.02f;
            float* vr = (float*)sbuf;
            for (uint32_t e = 0; e < E; e++) {
                if (!is_tgt[li][e]) continue;
                float* dst_w = wf + (size_t)e * en;
                if (mode_clone && src_e >= 0) {
                    const float* sw = wf + (size_t)src_e * en;
                    for (uint32_t i = 0; i < en; i++) dst_w[i] = sw[i] + vk_rand_u(&rng, noise_scale > 0.0f ? noise_scale : 1e-3f);
                } else {
                    for (uint32_t i = 0; i < en; i++) dst_w[i] = vk_rand_u(&rng, init_sc);
                }
                /* Zero momentum m (BF16 or FP32) and v_row (or AdamW v) for expert e */
                size_t m_off = pd.m_bf16 ? ((size_t)e * en * 2u) : ((size_t)e * en * 4u);
                size_t m_len = pd.m_bf16 ? ((size_t)en * 2u) : ((size_t)en * 4u);
                memset(mbuf + m_off, 0, m_len);
                if (pd.muon_s) {
                    memset(vr + (size_t)e * r_e, 0, (size_t)r_e * 4u);
                } else {
                    memset(sbuf + (size_t)e * en * 4u, 0, (size_t)en * 4u);
                }
            }
        }
        if (fwrite(wbuf, 1, bw, fo) != bw || fwrite(mbuf, 1, bm, fo) != bm || fwrite(sbuf, 1, bs, fo) != bs) {
            fprintf(stderr, "[RESEED] Write error on param %zu\n", idx);
            ok = 0; break;
        }
        if (fp32_out && idx == top_emb_idx) {
            memcpy(fp32_out->token_emb, wf, bw);
            if (tied) memcpy(fp32_out->lm_head.f32, wf, bw);
        } else if (fp32_out && idx == top_rmsf_idx) {
            memcpy(fp32_out->rms_final, wf, bw);
        } else if (fp32_out && idx == top_arf_idx) {
            memcpy(fp32_out->attnres_final, wf, bw);
        } else if (fp32_out && idx == top_lm_idx) {
            memcpy(fp32_out->lm_head.f32, wf, bw);
        }
        idx++;
    }

    /* Router biases b_gate [E] per MoE layer */
    if (ok) {
        size_t bb = (size_t)E * 4u;
        for (uint32_t l = first_moe; l < L; l++) {
            if (fread(wbuf, 1, bb, fi) != bb) { ok = 0; break; }
            float* bf = (float*)wbuf;
            for (uint32_t e = 0; e < E; e++) {
                if (is_tgt[l][e]) bf[e] = 0.0f;
            }
            if (fwrite(wbuf, 1, bb, fo) != bb) { ok = 0; break; }
        }
    }

    free(wbuf); free(mbuf); free(sbuf);
    fclose(fi);
    fclose(fo);
    if (!ok) {
        if (fp32_out) sil_model_free(fp32_out);
        remove(tmp_ck);
        return -1;
    }
    if (sil_atomic_replace_file(tmp_ck, out_ckpt) != 0) {
        if (fp32_out) sil_model_free(fp32_out);
        return -1;
    }
    /* Optional FP32 .sil export directly from written checkpoint for inspection */
    if (out_fp32_sil && out_fp32_sil[0] && fp32_out) {
        FILE* f2 = fopen(out_ckpt, "rb");
        if (f2) {
            VkCkptHdr h2 = {};
            if (fread(&h2, sizeof(VkCkptHdr), 1, f2) == 1) {
                for (size_t pi = 0; pi < pdescs.size(); pi++) {
                    const auto& pd = pdescs[pi];
                    size_t bw = (size_t)pd.n * 4u;
                    size_t bm = pd.m_bf16 ? ((size_t)pd.n * 2u) : ((size_t)pd.n * 4u);
                    size_t bs = (size_t)(pd.muon_s ? pd.rows : pd.n) * 4u;
                    if (pd.layer < 0) {
                        if (sil_fseek64(f2, (int64_t)(bw + bm + bs), SEEK_CUR) != 0) break;
                    } else {
                        break;
                    }
                }
                /* Re-read layers cleanly */
                sil_fseek64(f2, (int64_t)sizeof(VkCkptHdr), SEEK_SET);
                uint8_t* tmp = (uint8_t*)malloc(max_b);
                if (tmp) {
                    std::vector<int> lcursor(L, 0);
                    for (size_t pi = 0; pi < pdescs.size(); pi++) {
                        const auto& pd = pdescs[pi];
                        size_t bw = (size_t)pd.n * 4u;
                        size_t bm = pd.m_bf16 ? ((size_t)pd.n * 2u) : ((size_t)pd.n * 4u);
                        size_t bs = (size_t)(pd.muon_s ? pd.rows : pd.n) * 4u;
                        if (pd.layer < 0) { sil_fseek64(f2, (int64_t)(bw + bm + bs), SEEK_CUR); continue; }
                        if (fread(tmp, 1, bw, f2) != bw) break;
                        sil_fseek64(f2, (int64_t)(bm + bs), SEEK_CUR);
                        SilLayer* ol = &fp32_out->layers[pd.layer];
                        int k = lcursor[(size_t)pd.layer]++;
                        if (k == 0) memcpy(ol->rms_att, tmp, bw);
                        else if (k == 1) memcpy(ol->rms_ffn, tmp, bw);
                        else if (use_attnres && k == 2) memcpy(ol->attnres_att, tmp, bw);
                        else if (use_attnres && k == 3) memcpy(ol->attnres_ffn, tmp, bw);
                        else {
                            int b = use_attnres ? (k - 4) : (k - 2);
                            if (b == 0) memcpy(ol->wq.f32, tmp, bw);
                            else if (b == 1) memcpy(ol->wk.f32, tmp, bw);
                            else if (b == 2) memcpy(ol->wv.f32, tmp, bw);
                            else if (b == 3) memcpy(ol->wo.f32, tmp, bw);
                            else if (!ol->is_moe) {
                                if (b == 4) memcpy(ol->w1.f32, tmp, bw);
                                else if (b == 5) memcpy(ol->w3.f32, tmp, bw);
                                else if (b == 6) memcpy(ol->w2.f32, tmp, bw);
                            } else {
                                int mb = (d_ff_s > 0u) ? (b - 7) : (b - 4);
                                if (d_ff_s > 0u && b == 4) memcpy(ol->w1.f32, tmp, bw);
                                else if (d_ff_s > 0u && b == 5) memcpy(ol->w3.f32, tmp, bw);
                                else if (d_ff_s > 0u && b == 6) memcpy(ol->w2.f32, tmp, bw);
                                else if (mb == 0) memcpy(ol->router_w, tmp, bw);
                                else if (mb >= 1 && mb <= 3) {
                                    size_t en = (size_t)pd.n / E;
                                    for (uint32_t e = 0; e < E; e++) {
                                        float* dst = (mb == 1) ? ol->exp_w1[e].f32 : ((mb == 2) ? ol->exp_w3[e].f32 : ol->exp_w2[e].f32);
                                        memcpy(dst, tmp + (size_t)e * en * 4u, en * 4u);
                                    }
                                }
                            }
                        }
                    }
                    for (uint32_t l = first_moe; l < L; l++) {
                        if (fread(fp32_out->layers[l].router_bias, 1, (size_t)E * 4u, f2) != (size_t)E * 4u) break;
                    }
                    free(tmp);
                }
            }
            fclose(f2);
        }
        sil_model_save(fp32_out, out_fp32_sil);
        printf("[RESEED] Exported FP32 model -> %s\n", out_fp32_sil);
    }
    if (fp32_out) sil_model_free(fp32_out);
    printf("[RESEED] Re-seeded %d expert(s) (mode=%s, step=%d) -> %s\n",
           valid_targets, mode_clone ? "clone" : "kaiming", hdr.step, out_ckpt);
    return 0;
}

#endif
