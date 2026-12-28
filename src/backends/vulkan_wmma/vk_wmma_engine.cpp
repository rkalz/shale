#include "backends/vulkan_wmma/vk_wmma_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

uint8_t* vk_wmma_read_spv_file(const char* spv_dir, const char* filename, size_t* out_sz) {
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

bool VkWmmaCtx::create_pipe(const char* spv_dir, const char* filename, VkPipeline* out_p) {
    size_t spv_sz = 0;
    uint8_t* spv = vk_wmma_read_spv_file(spv_dir, filename, &spv_sz);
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

bool VkWmmaCtx::init(const char* spv_dir, bool load_pipeline) {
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

uint32_t VkWmmaCtx::find_mem(uint32_t type_bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & want) == want)) return i;
    }
    return 0;
}

bool VkWmmaCtx::make_buf(VkDeviceSize sz, VkBuffer* out_b, VkDeviceMemory* out_m, bool host_visible) {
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

VkWmmaCtx::~VkWmmaCtx() {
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
