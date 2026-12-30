#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

void VkTrCtx::prof_begin_cb() {
    if (qpool) {
        vkCmdResetQueryPool(cb, qpool, 0, 16384u);
        prof_n = 0;
    }
}
uint32_t VkTrCtx::prof_t0() {
    if (!prof_active || !qpool || prof_n >= 8192u) return 0xFFFFFFFFu;
    uint32_t id = prof_n++;
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, id * 2u);
    return id;
}
void VkTrCtx::prof_t1(uint32_t id, int bkt) {
    if (id == 0xFFFFFFFFu || !prof_active || !qpool) return;
    prof_bkt[id] = bkt;
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qpool, id * 2u + 1u);
}
void VkTrCtx::prof_harvest() {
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


uint32_t VkTrCtx::find_mem(uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & want) == want)) return i;
    }
    return 0;
}

bool VkTrCtx::alloc_buf(VkTBuf* b, VkDeviceSize sz, bool host_visible) {
    if (sz < 256) sz = 256;
    sz = (sz + 255ULL) & ~255ULL;
    b->bytes = sz;
    b->offset = 0;
    VkBufferCreateInfo bci = {};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = sz;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bci, nullptr, &b->buf) != VK_SUCCESS) { alloc_failed = true; return false; }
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
        alloc_failed = true;
        fprintf(stderr, "[VK-TRAIN] vkAllocateMemory FAILED (%llu bytes, total allocated=%.1f MB)\n",
                (unsigned long long)mr.size, (double)alloc_bytes / (1024.0 * 1024.0));
        return false;
    }
    vkBindBufferMemory(dev, b->buf, b->mem, 0);
    alloc_bytes += mr.size;
    return true;
}

void VkTrCtx::reset_ds_cache() {
    if (ds_cache_n > 0u && dpool_cache) {
        vkResetDescriptorPool(dev, dpool_cache, 0);
        if (ds_table) memset(ds_table, 0, (size_t)DS_CAP * sizeof(DsEntry));
        ds_cache_n = 0u;
    }
}

VkDescriptorSet VkTrCtx::get_ds(bool is_wmma, const VkTBuf* const* bufs, uint32_t nbufs) {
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

void VkTrCtx::free_buf(VkTBuf* b) {
    if (b->buf) { reset_ds_cache(); vkDestroyBuffer(dev, b->buf, nullptr); b->buf = VK_NULL_HANDLE; }
    if (b->mem) { vkFreeMemory(dev, b->mem, nullptr); b->mem = VK_NULL_HANDLE; if (alloc_bytes >= b->bytes) alloc_bytes -= b->bytes; }
    b->bytes = 0;
}

void VkTrCtx::wait_slot(int s) {
    if (ring_inflight[s] && fence_ring[s]) {
        VkResult wr = vkWaitForFences(dev, 1, &fence_ring[s], VK_TRUE, UINT64_MAX);
        if (wr != VK_SUCCESS) fprintf(stderr, "[VK-TRAIN] vkWaitForFences FAILED: %d\n", (int)wr);
        ring_inflight[s] = false;
    }
}

void VkTrCtx::wait_all_slots() {
    wait_slot(0);
    wait_slot(1);
}

void VkTrCtx::select_slot(int s) {
    cur_slot = s & 1;
    cpool = cpool_ring[cur_slot];
    cb = cb_ring[cur_slot];
    dpool = dpool_ring[cur_slot];
    stage_up_ptr = stage_up_ring_ptr[cur_slot];
}

bool VkTrCtx::ensure_up(VkDeviceSize sz) {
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

bool VkTrCtx::ensure_rb(VkDeviceSize sz) {
    if (sz <= stage_rb.bytes && stage_rb.buf) return true;
    wait_all_slots();
    free_buf(&stage_rb);
    return alloc_buf(&stage_rb, sz, true);
}

bool VkTrCtx::ensure_f16(VkTBuf* b, VkDeviceSize sz) {
    if (sz <= b->bytes && b->buf) return true;
    free_buf(b);
    return alloc_buf(b, sz, false);
}


void VkTrCtx::begin() {
    wait_slot(cur_slot);
    vkResetDescriptorPool(dev, dpool, 0);
    vkResetCommandPool(dev, cpool, 0);
    VkCommandBufferBeginInfo bci = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
    vkBeginCommandBuffer(cb, &bci);
}

void VkTrCtx::submit_async() {
    VkResult er = vkEndCommandBuffer(cb);
    if (er != VK_SUCCESS) fprintf(stderr, "[VK-TRAIN] vkEndCommandBuffer FAILED: %d\n", (int)er);
    vkResetFences(dev, 1, &fence_ring[cur_slot]);
    VkSubmitInfo si = {}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VkResult sr = vkQueueSubmit(queue, 1, &si, fence_ring[cur_slot]);
    if (sr != VK_SUCCESS) fprintf(stderr, "[VK-TRAIN] vkQueueSubmit FAILED: %d\n", (int)sr);
    ring_inflight[cur_slot] = true;
}

void VkTrCtx::end_and_wait() {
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

void VkTrCtx::bar() {
    VkMemoryBarrier mb = {}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkTrCtx::bar_t2c() {
    VkMemoryBarrier mb = {}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkTrCtx::bar_c2t() {
    VkMemoryBarrier mb = {}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkTrCtx::bar_t2t() {
    VkMemoryBarrier mb = {}; mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkTrCtx::copy_buf(const VkTBuf* src, VkTBuf* dst, VkDeviceSize bytes, VkDeviceSize soff, VkDeviceSize doff) {
    VkBufferCopy cp = { soff, doff, bytes };
    vkCmdCopyBuffer(cb, src->buf, dst->buf, 1, &cp);
}

void VkTrCtx::upload(VkTBuf* dst, const void* src, VkDeviceSize bytes) {
    ensure_up(bytes);
    wait_all_slots();
    select_slot(0);
    memcpy(stage_up_ring_ptr[0], src, (size_t)bytes);
    begin();
    copy_buf(&stage_up_ring[0], dst, bytes);
    bar_t2c();
    end_and_wait();
}

void VkTrCtx::download(const VkTBuf* src, void* dst, VkDeviceSize bytes) {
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


#endif
