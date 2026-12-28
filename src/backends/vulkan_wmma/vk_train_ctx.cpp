#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

uint8_t* vk_read_spv(const char* spv_dir, const char* name, size_t* out_sz) {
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


bool VkTrCtx::make_pipe(const char* spv_dir, const char* file, VkPipelineLayout layout, bool req_w32, VkPipeline* out_p) {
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


bool VkTrCtx::init(const char* spv_dir) {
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


VkTrCtx::~VkTrCtx() {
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

#endif
