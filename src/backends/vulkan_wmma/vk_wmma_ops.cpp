#include "backends/vulkan_wmma/vk_wmma_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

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

#endif
