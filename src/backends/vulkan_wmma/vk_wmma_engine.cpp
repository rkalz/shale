#include "backends/vulkan_wmma/vk_wmma_engine.h"
#include "core/platform.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct VkWmmaPush {
    uint32_t M, N, K, accum, dyn_mode;
};

static uint8_t* read_spv_file(const char* spv_dir, const char* filename, size_t* out_sz) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", (spv_dir && spv_dir[0]) ? spv_dir : "build/spv", filename);
    FILE* f = fopen(path, "rb");
    if (!f) {
        snprintf(path, sizeof(path), "build/spv/%s", filename);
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

struct VkWmmaCtx {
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
    PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch = nullptr;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle = nullptr;
    PFN_vkResetCommandPool vkResetCommandPool = nullptr;

    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceMemoryProperties mem_props = {};
    VkPhysicalDeviceProperties dev_props = {};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipes[3] = {}; /* 0 = NN, 1 = NT, 2 = TN */
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkCommandPool cpool = VK_NULL_HANDLE;
    int has_wmma_16x16x16_f16_f32 = 0;

    bool create_pipe(const char* spv_dir, const char* filename, VkPipeline* out_p) {
        size_t spv_sz = 0;
        uint8_t* spv = read_spv_file(spv_dir, filename, &spv_sz);
        if (!spv) {
            fprintf(stderr, "[VK-WMMA] Missing %s\n", filename);
            return false;
        }
        VkShaderModuleCreateInfo smci = {};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv_sz;
        smci.pCode = (const uint32_t*)spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        VkResult vr = vkCreateShaderModule(dev, &smci, nullptr, &sm);
        free(spv);
        if (vr != VK_SUCCESS) return false;

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {};
        rss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        rss.requiredSubgroupSize = 32;

        VkComputePipelineCreateInfo cpci = {};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.layout = pl;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.pNext = &rss;
        cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        vr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, out_p);
        vkDestroyShaderModule(dev, sm, nullptr);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "[VK-WMMA] vkCreateComputePipelines failed for %s: %d\n", filename, (int)vr);
            return false;
        }
        return true;
    }

    bool init(const char* spv_dir, bool load_pipeline) {
        lib = LoadLibraryW(L"vulkan-1.dll");
        if (!lib) return false;
        vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)(void*)GetProcAddress(lib, "vkGetInstanceProcAddr");
        if (!vkGetInstanceProcAddr) return false;
        vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
        if (!vkCreateInstance) return false;

        VkApplicationInfo app = {};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "ShaleWMMA";
        app.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo ici = {};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        #define LOAD_I(fn) fn = (PFN_##fn)vkGetInstanceProcAddr(inst, #fn)
        LOAD_I(vkDestroyInstance);
        LOAD_I(vkEnumeratePhysicalDevices);
        LOAD_I(vkGetPhysicalDeviceProperties);
        LOAD_I(vkGetPhysicalDeviceQueueFamilyProperties);
        LOAD_I(vkGetPhysicalDeviceMemoryProperties);
        LOAD_I(vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR);
        LOAD_I(vkCreateDevice);
        LOAD_I(vkGetDeviceProcAddr);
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
                    props[j].scope == VK_SCOPE_SUBGROUP_KHR) {
                    found = true;
                    break;
                }
            }
            free(props);
            if (found) {
                phys = devs[i];
                dev_props = p;
                has_wmma_16x16x16_f16_f32 = 1;
                break;
            }
        }
        if (!phys) return false;
        if (!load_pipeline) return true;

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
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {};
        cmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        cmf.cooperativeMatrix = VK_TRUE;

        VkPhysicalDeviceShaderFloat16Int8Features f16f = {};
        f16f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        f16f.pNext = &cmf;
        f16f.shaderFloat16 = VK_TRUE;

        VkPhysicalDevice16BitStorageFeatures s16f = {};
        s16f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        s16f.pNext = &f16f;
        s16f.storageBuffer16BitAccess = VK_TRUE;

        VkPhysicalDeviceSubgroupSizeControlFeatures sscf = {};
        sscf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        sscf.pNext = &s16f;
        sscf.subgroupSizeControl = VK_TRUE;
        sscf.computeFullSubgroups = VK_TRUE;

        const char* exts[] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME };
        VkDeviceCreateInfo dci = {};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &sscf;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = exts;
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
        LOAD_D(vkCmdBindPipeline); LOAD_D(vkCmdBindDescriptorSets); LOAD_D(vkCmdPushConstants);
        LOAD_D(vkCmdDispatch); LOAD_D(vkCmdCopyBuffer); LOAD_D(vkQueueSubmit); LOAD_D(vkQueueWaitIdle); LOAD_D(vkResetCommandPool);
        #undef LOAD_D
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkDescriptorSetLayoutBinding bindings[4] = {};
        for (uint32_t i = 0; i < 4; i++) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci = {};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 4;
        dslci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkWmmaPush) };
        VkPipelineLayoutCreateInfo plci = {};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &pl) != VK_SUCCESS) return false;

        if (!create_pipe(spv_dir, "rdna3_wmma_nn.spv", &pipes[0]) ||
            !create_pipe(spv_dir, "rdna3_wmma_nt.spv", &pipes[1]) ||
            !create_pipe(spv_dir, "rdna3_wmma_tn.spv", &pipes[2])) {
            return false;
        }

        VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 };
        VkDescriptorPoolCreateInfo dpci = {};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);

        VkCommandPoolCreateInfo cp_ci = {};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cp_ci.queueFamilyIndex = qfam;
        vkCreateCommandPool(dev, &cp_ci, nullptr, &cpool);
        return true;
    }

    uint32_t find_mem(uint32_t type_bits, VkMemoryPropertyFlags want) {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
            if ((type_bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & want) == want)) return i;
        }
        return 0;
    }

    bool make_buf(VkDeviceSize sz, VkBuffer* out_b, VkDeviceMemory* out_m, bool host_visible) {
        VkBufferCreateInfo bci = {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, out_b) != VK_SUCCESS) return false;
        VkMemoryRequirements mr = {};
        vkGetBufferMemoryRequirements(dev, *out_b, &mr);
        VkMemoryPropertyFlags flags = host_visible
            ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VkMemoryAllocateInfo mai = {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, flags);
        if (vkAllocateMemory(dev, &mai, nullptr, out_m) != VK_SUCCESS) return false;
        vkBindBufferMemory(dev, *out_b, *out_m, 0);
        return true;
    }

    ~VkWmmaCtx() {
        if (dev) {
            if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
            if (dpool) vkDestroyDescriptorPool(dev, dpool, nullptr);
            for (int i = 0; i < 3; i++) if (pipes[i]) vkDestroyPipeline(dev, pipes[i], nullptr);
            if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
            if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (inst && vkDestroyInstance) vkDestroyInstance(inst, nullptr);
        if (lib) FreeLibrary(lib);
    }
};

extern "C" int vk_wmma_is_available(void) {
    VkWmmaCtx ctx;
    return ctx.init(nullptr, false) ? 1 : 0;
}

extern "C" int vk_wmma_gemm_fp16(const uint16_t* a_f16, const uint16_t* b_f16, float* c_f32,
                                 uint32_t M, uint32_t N, uint32_t K, int mode_nt, const char* spv_dir) {
    VkWmmaCtx ctx;
    if (!ctx.init(spv_dir, true)) return -1;
    uint32_t mode = (mode_nt == 2) ? 2u : (mode_nt ? 1u : 0u);
    VkDeviceSize sa = (VkDeviceSize)M * K * 2u;
    VkDeviceSize sb = (VkDeviceSize)K * N * 2u;
    VkDeviceSize sc = (VkDeviceSize)M * N * 4u;
    VkBuffer bA = 0, bB = 0, bC = 0;
    VkDeviceMemory mA = 0, mB = 0, mC = 0;
    if (!ctx.make_buf(sa, &bA, &mA, true) ||
        !ctx.make_buf(sb, &bB, &mB, true) ||
        !ctx.make_buf(sc, &bC, &mC, true)) return -1;

    void* ptr = nullptr;
    ctx.vkMapMemory(ctx.dev, mA, 0, sa, 0, &ptr); memcpy(ptr, a_f16, (size_t)sa); ctx.vkUnmapMemory(ctx.dev, mA);
    ctx.vkMapMemory(ctx.dev, mB, 0, sb, 0, &ptr); memcpy(ptr, b_f16, (size_t)sb); ctx.vkUnmapMemory(ctx.dev, mB);

    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, ctx.dpool, 1, &ctx.dsl };
    VkDescriptorSet ds = 0;
    ctx.vkAllocateDescriptorSets(ctx.dev, &dsai, &ds);
    VkDescriptorBufferInfo bi[4] = { { bA, 0, sa }, { bB, 0, sb }, { bC, 0, sc }, { bC, 0, sc } };
    VkWriteDescriptorSet ws[4] = {};
    for (uint32_t i = 0; i < 4; i++) {
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstSet = ds; ws[i].dstBinding = i;
        ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ws[i].pBufferInfo = &bi[i];
    }
    ctx.vkUpdateDescriptorSets(ctx.dev, 4, ws, 0, nullptr);

    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, ctx.cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer cb = 0;
    ctx.vkAllocateCommandBuffers(ctx.dev, &cbai, &cb);
    VkCommandBufferBeginInfo bi_cmd = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
    ctx.vkBeginCommandBuffer(cb, &bi_cmd);
    ctx.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipes[mode]);
    ctx.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pl, 0, 1, &ds, 0, nullptr);
    VkWmmaPush pc = { M, N, K, 0u, 0u };
    ctx.vkCmdPushConstants(cb, ctx.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    ctx.vkCmdDispatch(cb, (N + 127u) / 128u, (M + 127u) / 128u, 1);
    ctx.vkEndCommandBuffer(cb);

    VkSubmitInfo si = {}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    ctx.vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    ctx.vkQueueWaitIdle(ctx.queue);

    ctx.vkMapMemory(ctx.dev, mC, 0, sc, 0, &ptr); memcpy(c_f32, ptr, (size_t)sc); ctx.vkUnmapMemory(ctx.dev, mC);
    ctx.vkDestroyBuffer(ctx.dev, bA, nullptr); ctx.vkFreeMemory(ctx.dev, mA, nullptr);
    ctx.vkDestroyBuffer(ctx.dev, bB, nullptr); ctx.vkFreeMemory(ctx.dev, mB, nullptr);
    ctx.vkDestroyBuffer(ctx.dev, bC, nullptr); ctx.vkFreeMemory(ctx.dev, mC, nullptr);
    return 0;
}

extern "C" int vk_wmma_sanity_check(const char* spv_dir) {
    VkWmmaCtx ctx;
    if (!ctx.init(spv_dir, true)) {
        fprintf(stderr, "[VK-WMMA] Unavailable or missing SPIR-V.\n");
        return -1;
    }
    printf("[VK-WMMA] Device: %s (VK_KHR_cooperative_matrix 16x16x16 FP16->FP32 uvec4-LDS Wave32 128x128)\n",
           ctx.dev_props.deviceName);

    int fails = 0;
    uint32_t dims[2]  = { 2048u, 4096u };
    int      iters[2] = { 50, 20 };
    for (int di = 0; di < 2; di++) {
        const uint32_t M = dims[di], N = dims[di], K = dims[di];
        size_t sz = (size_t)M * K;
        uint16_t* hA = (uint16_t*)malloc(sz * 2u);
        uint16_t* hB = (uint16_t*)malloc(sz * 2u);
        float* hC0 = (float*)malloc((size_t)M * N * 4u);
        float* hC = (float*)malloc((size_t)M * N * 4u);
        uint32_t rng = 0x51A1E123u + (uint32_t)di * 97u;
        for (size_t i = 0; i < sz; i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            float a = ((float)(rng & 0xFFFu) / 2047.5f - 1.0f) * 0.25f;
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            float b = ((float)(rng & 0xFFFu) / 2047.5f - 1.0f) * 0.25f;
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            float c0 = ((float)(rng & 0xFFFu) / 2047.5f - 1.0f) * 0.5f;
            hA[i] = sil_fp32_to_fp16(a);
            hB[i] = sil_fp32_to_fp16(b);
            hC0[i] = c0;
        }

        VkDeviceSize sa = (VkDeviceSize)sz * 2u, sb = sa, sc = (VkDeviceSize)M * N * 4u;
        VkBuffer sA = 0, sB = 0, sC = 0, bA = 0, bB = 0, bC = 0;
        VkDeviceMemory smA = 0, smB = 0, smC = 0, mA = 0, mB = 0, mC = 0;
        if (!ctx.make_buf(sa, &sA, &smA, true) || !ctx.make_buf(sb, &sB, &smB, true) || !ctx.make_buf(sc, &sC, &smC, true) ||
            !ctx.make_buf(sa, &bA, &mA, false) || !ctx.make_buf(sb, &bB, &mB, false) || !ctx.make_buf(sc, &bC, &mC, false)) {
            free(hA); free(hB); free(hC0); free(hC);
            return -1;
        }
        void* ptr = nullptr;
        ctx.vkMapMemory(ctx.dev, smA, 0, sa, 0, &ptr); memcpy(ptr, hA, (size_t)sa); ctx.vkUnmapMemory(ctx.dev, smA);
        ctx.vkMapMemory(ctx.dev, smB, 0, sb, 0, &ptr); memcpy(ptr, hB, (size_t)sb); ctx.vkUnmapMemory(ctx.dev, smB);

        VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, ctx.cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
        VkCommandBuffer cb = 0;
        ctx.vkAllocateCommandBuffers(ctx.dev, &cbai, &cb);

        /* Upload staging -> DEVICE_LOCAL GDDR6/Infinity Cache */
        {
            ctx.vkResetCommandPool(ctx.dev, ctx.cpool, 0);
            VkCommandBufferBeginInfo bci = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
            ctx.vkBeginCommandBuffer(cb, &bci);
            VkBufferCopy cpA = { 0, 0, sa }, cpB = { 0, 0, sb };
            ctx.vkCmdCopyBuffer(cb, sA, bA, 1, &cpA);
            ctx.vkCmdCopyBuffer(cb, sB, bB, 1, &cpB);
            ctx.vkEndCommandBuffer(cb);
            VkSubmitInfo si = {}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            ctx.vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            ctx.vkQueueWaitIdle(ctx.queue);
        }

        ctx.vkResetDescriptorPool(ctx.dev, ctx.dpool, 0);
        VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, ctx.dpool, 1, &ctx.dsl };
        VkDescriptorSet ds = 0;
        ctx.vkAllocateDescriptorSets(ctx.dev, &dsai, &ds);
        VkDescriptorBufferInfo bi[4] = { { bA, 0, sa }, { bB, 0, sb }, { bC, 0, sc }, { bC, 0, sc } };
        VkWriteDescriptorSet ws[4] = {};
        for (uint32_t i = 0; i < 4; i++) {
            ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[i].dstSet = ds; ws[i].dstBinding = i;
            ws[i].descriptorCount = 1; ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            ws[i].pBufferInfo = &bi[i];
        }
        ctx.vkUpdateDescriptorSets(ctx.dev, 4, ws, 0, nullptr);

        const char* modes[3] = { "NN", "NT", "TN" };
        for (uint32_t mode = 0; mode < 3; mode++) {
            auto run_n = [&](int it_n, uint32_t accum) {
                ctx.vkResetCommandPool(ctx.dev, ctx.cpool, 0);
                VkCommandBufferBeginInfo bci = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
                ctx.vkBeginCommandBuffer(cb, &bci);
                ctx.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipes[mode]);
                ctx.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pl, 0, 1, &ds, 0, nullptr);
                VkWmmaPush pc = { M, N, K, accum, 0u };
                ctx.vkCmdPushConstants(cb, ctx.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                for (int i = 0; i < it_n; i++) ctx.vkCmdDispatch(cb, (N + 127u) / 128u, (M + 127u) / 128u, 1);
                ctx.vkEndCommandBuffer(cb);
                VkSubmitInfo si = {}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1; si.pCommandBuffers = &cb;
                ctx.vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
                ctx.vkQueueWaitIdle(ctx.queue);
            };
            run_n(2, 0u);
            const int ITERS = iters[di];
            double t0 = sil_now_sec();
            run_n(ITERS, 0u);
            double dt = sil_now_sec() - t0;
            double tflops = (2.0 * (double)M * N * K * ITERS) / (dt * 1e12);

            ctx.vkResetCommandPool(ctx.dev, ctx.cpool, 0);
            VkCommandBufferBeginInfo bci = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
            ctx.vkBeginCommandBuffer(cb, &bci);
            VkBufferCopy cpC = { 0, 0, sc };
            ctx.vkCmdCopyBuffer(cb, bC, sC, 1, &cpC);
            ctx.vkEndCommandBuffer(cb);
            VkSubmitInfo si = {}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            ctx.vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            ctx.vkQueueWaitIdle(ctx.queue);

            ctx.vkMapMemory(ctx.dev, smC, 0, sc, 0, &ptr); memcpy(hC, ptr, (size_t)sc); ctx.vkUnmapMemory(ctx.dev, smC);
            float max_err = 0.0f;
            for (uint32_t s = 0; s < 64; s++) {
                uint32_t r = (s * 37u) % M;
                uint32_t c = (s * 53u) % N;
                double ref = 0.0;
                for (uint32_t k = 0; k < K; k++) {
                    float av = (mode == 2u)
                        ? sil_fp16_to_fp32(hA[(size_t)k * M + r])
                        : sil_fp16_to_fp32(hA[(size_t)r * K + k]);
                    float bv = (mode == 1u)
                        ? sil_fp16_to_fp32(hB[(size_t)c * K + k])
                        : sil_fp16_to_fp32(hB[(size_t)k * N + c]);
                    ref += (double)av * (double)bv;
                }
                float err = fabsf(hC[(size_t)r * N + c] - (float)ref);
                if (err > max_err) max_err = err;
            }
            int ok = (max_err <= 2e-2f);
            if (!ok) fails++;
            printf("  [%s] WMMA %4ux%4u %-2s (VRAM) | max_err=%.6f | %.2f TFLOP/s (%.3f ms/iter)\n",
                   ok ? "PASS" : "FAIL", M, N, modes[mode], max_err, tflops, (dt * 1000.0) / ITERS);
        }

        /* Verify accum=1 on 2048x2048 TN */
        if (di == 0) {
            ctx.vkMapMemory(ctx.dev, smC, 0, sc, 0, &ptr); memcpy(ptr, hC0, (size_t)sc); ctx.vkUnmapMemory(ctx.dev, smC);
            ctx.vkResetCommandPool(ctx.dev, ctx.cpool, 0);
            VkCommandBufferBeginInfo bci = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
            ctx.vkBeginCommandBuffer(cb, &bci);
            VkBufferCopy cpC0 = { 0, 0, sc };
            ctx.vkCmdCopyBuffer(cb, sC, bC, 1, &cpC0);
            ctx.vkEndCommandBuffer(cb);
            VkSubmitInfo si = {}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1; si.pCommandBuffers = &cb;
            ctx.vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            ctx.vkQueueWaitIdle(ctx.queue);

            ctx.vkResetCommandPool(ctx.dev, ctx.cpool, 0);
            ctx.vkBeginCommandBuffer(cb, &bci);
            ctx.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pipes[2]);
            ctx.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx.pl, 0, 1, &ds, 0, nullptr);
            VkWmmaPush pc = { M, N, K, 1u, 0u };
            ctx.vkCmdPushConstants(cb, ctx.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            ctx.vkCmdDispatch(cb, (N + 127u) / 128u, (M + 127u) / 128u, 1);
            ctx.vkEndCommandBuffer(cb);
            ctx.vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            ctx.vkQueueWaitIdle(ctx.queue);

            ctx.vkResetCommandPool(ctx.dev, ctx.cpool, 0);
            ctx.vkBeginCommandBuffer(cb, &bci);
            ctx.vkCmdCopyBuffer(cb, bC, sC, 1, &cpC0);
            ctx.vkEndCommandBuffer(cb);
            ctx.vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
            ctx.vkQueueWaitIdle(ctx.queue);

            ctx.vkMapMemory(ctx.dev, smC, 0, sc, 0, &ptr); memcpy(hC, ptr, (size_t)sc); ctx.vkUnmapMemory(ctx.dev, smC);
            float max_err = 0.0f;
            for (uint32_t s = 0; s < 64; s++) {
                uint32_t r = (s * 41u) % M;
                uint32_t c = (s * 59u) % N;
                double ref = (double)hC0[(size_t)r * N + c];
                for (uint32_t k = 0; k < K; k++) {
                    ref += (double)sil_fp16_to_fp32(hA[(size_t)k * M + r]) *
                           (double)sil_fp16_to_fp32(hB[(size_t)k * N + c]);
                }
                float err = fabsf(hC[(size_t)r * N + c] - (float)ref);
                if (err > max_err) max_err = err;
            }
            int ok = (max_err <= 2e-2f);
            if (!ok) fails++;
            printf("  [%s] WMMA %4ux%4u TN accum=1    | max_err=%.6f\n", ok ? "PASS" : "FAIL", M, N, max_err);
        }

        ctx.vkDestroyBuffer(ctx.dev, sA, nullptr); ctx.vkFreeMemory(ctx.dev, smA, nullptr);
        ctx.vkDestroyBuffer(ctx.dev, sB, nullptr); ctx.vkFreeMemory(ctx.dev, smB, nullptr);
        ctx.vkDestroyBuffer(ctx.dev, sC, nullptr); ctx.vkFreeMemory(ctx.dev, smC, nullptr);
        ctx.vkDestroyBuffer(ctx.dev, bA, nullptr); ctx.vkFreeMemory(ctx.dev, mA, nullptr);
        ctx.vkDestroyBuffer(ctx.dev, bB, nullptr); ctx.vkFreeMemory(ctx.dev, mB, nullptr);
        ctx.vkDestroyBuffer(ctx.dev, bC, nullptr); ctx.vkFreeMemory(ctx.dev, mC, nullptr);
        free(hA); free(hB); free(hC0); free(hC);
    }
    return fails ? -1 : 0;
}

#else

extern "C" int vk_wmma_is_available(void) { return 0; }
extern "C" int vk_wmma_sanity_check(const char* spv_dir) { (void)spv_dir; return -1; }
extern "C" int vk_wmma_gemm_fp16(const uint16_t* a_f16, const uint16_t* b_f16, float* c_f32,
                                 uint32_t M, uint32_t N, uint32_t K, int mode_nt, const char* spv_dir) {
    (void)a_f16; (void)b_f16; (void)c_f32; (void)M; (void)N; (void)K; (void)mode_nt; (void)spv_dir;
    return -1;
}
extern "C" int vk_wmma_train_sanity_check(const char* spv_dir) { (void)spv_dir; return -1; }
extern "C" SilModel* vk_wmma_train_model(const SilConfig* cfg, const int32_t* tokens, size_t n_tokens,
                                         const SilTrainOpts* opts, const char* spv_dir) {
    (void)cfg; (void)tokens; (void)n_tokens; (void)opts; (void)spv_dir;
    return nullptr;
}
extern "C" int vk_wmma_reseed_moe_ckpt(const char* in_ckpt, const char* out_ckpt,
                                       const int32_t* layers_arr, const int32_t* experts_arr,
                                       int n_targets, int mode_clone, float noise_scale,
                                       uint32_t seed, const char* out_fp32_sil) {
    (void)in_ckpt; (void)out_ckpt; (void)layers_arr; (void)experts_arr;
    (void)n_targets; (void)mode_clone; (void)noise_scale; (void)seed; (void)out_fp32_sil;
    return -1;
}

#endif
