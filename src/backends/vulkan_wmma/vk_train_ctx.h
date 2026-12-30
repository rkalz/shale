#ifndef SIL_VK_TRAIN_CTX_H
#define SIL_VK_TRAIN_CTX_H

/* Low-level Vulkan WMMA training context, buffers & layer activation structs.
 * Included by backends/vulkan_wmma/vk_train_internal.h inside SIL_HAVE_VULKAN_WMMA && _WIN32. */

static inline uint32_t vk_as_u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline uint32_t vk_align16(uint32_t x) { return (x + 15u) & ~15u; }

static inline uint32_t vk_xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static inline float vk_rand_u(uint32_t* s, float scale) {
    return (((float)(vk_xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f) * scale;
}

static inline float vk_f16_to_f32(uint16_t h) {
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
}

uint8_t* vk_read_spv(const char* spv_dir, const char* name, size_t* out_sz);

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

struct VkParam;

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
    bool alloc_failed = false;
    uint64_t alloc_bytes = 0;

    VkDescriptorSetLayout dsl_wmma = VK_NULL_HANDLE;
    VkPipelineLayout pl_wmma = VK_NULL_HANDLE;
    VkPipeline p_wmma[3] = {};
    VkPipeline p_wmma64[3] = {};
    VkPipeline p_wmma_tn_sk = VK_NULL_HANDLE;
    VkPipeline p_wmma64_tn_sk = VK_NULL_HANDLE;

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
    VkPipeline p_fa_wmma_f[3] = {}, p_fa_wmma_dq[3] = {}, p_fa_wmma_dkv[3] = {};
    VkPipeline p_glu_f = VK_NULL_HANDLE, p_glu_b = VK_NULL_HANDLE;
    VkPipeline p_ce = VK_NULL_HANDLE, p_scale_rows_f16 = VK_NULL_HANDLE, p_rho_mask = VK_NULL_HANDLE;
    VkPipeline p_adamw = VK_NULL_HANDLE, p_gnorm = VK_NULL_HANDLE, p_reduce_sum = VK_NULL_HANDLE;
    VkPipeline p_muon_prep = VK_NULL_HANDLE, p_muon_scale = VK_NULL_HANDLE, p_normuon_apply = VK_NULL_HANDLE;
    VkPipeline p_muon_aol_rows = VK_NULL_HANDLE, p_muon_aol_apply = VK_NULL_HANDLE, p_muon_aol_x = VK_NULL_HANDLE;
    VkPipeline p_moe_gate_f = VK_NULL_HANDLE, p_moe_assign = VK_NULL_HANDLE, p_moe_gather_f16 = VK_NULL_HANDLE;
    VkPipeline p_moe_scatter_add = VK_NULL_HANDLE, p_moe_bwd_prep = VK_NULL_HANDLE, p_moe_bwd_scatter = VK_NULL_HANDLE;
    VkPipeline p_moe_gate_dw = VK_NULL_HANDLE, p_moe_gate_center = VK_NULL_HANDLE;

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

    VkQueryPool qpool = VK_NULL_HANDLE;
    bool prof_active = false;
    uint32_t prof_n = 0;
    int prof_bkt[8192];
    double prof_ms[10] = {};
    int cur_wmma_bkt = 2;

    void prof_begin_cb();
    uint32_t prof_t0();
    void prof_t1(uint32_t id, int bkt);
    void prof_harvest();

    bool make_pipe(const char* spv_dir, const char* file, VkPipelineLayout layout, bool req_w32, VkPipeline* out_p);
    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want);
    bool alloc_buf(VkTBuf* b, VkDeviceSize sz, bool host_visible = false);
    void reset_ds_cache();
    VkDescriptorSet get_ds(bool is_wmma, const VkTBuf* const* bufs, uint32_t nbufs);
    void free_buf(VkTBuf* b);
    void wait_slot(int s);
    void wait_all_slots();
    void select_slot(int s);
    bool ensure_up(VkDeviceSize sz);
    bool ensure_rb(VkDeviceSize sz);
    bool ensure_f16(VkTBuf* b, VkDeviceSize sz);
    bool init(const char* spv_dir);
    ~VkTrCtx();

    void begin();
    void submit_async();
    void end_and_wait();
    void bar();
    void bar_t2c();
    void bar_c2t();
    void bar_t2t();
    void copy_buf(const VkTBuf* src, VkTBuf* dst, VkDeviceSize bytes, VkDeviceSize soff = 0, VkDeviceSize doff = 0);
    void upload(VkTBuf* dst, const void* src, VkDeviceSize bytes);
    void download(const VkTBuf* src, void* dst, VkDeviceSize bytes);

    void dispatch_op(VkPipeline pipe, const uint32_t p[16], const VkTBuf* const bufs[8],
                     uint32_t gx, uint32_t gy = 1u, uint32_t gz = 1u, bool emit_bar = true,
                     const VkTBuf* b8 = nullptr);
    void dispatch_wmma(uint32_t mode, const VkTBuf* A, const VkTBuf* B, VkTBuf* C,
                       uint32_t M, uint32_t N, uint32_t K, uint32_t accum,
                       bool emit_bar = true, bool force_64 = false, uint32_t batch_z = 1u,
                       const VkTBuf* cnt_buf = nullptr, uint32_t dyn_mode = 0u);
    void dispatch_wmma_tn_sk(const VkTBuf* A, const VkTBuf* B, VkTBuf* partial_C,
                             uint32_t M, uint32_t N, uint32_t K, uint32_t sk,
                             bool emit_bar = false, bool force_64 = false);
    void splitk_accum(const VkTBuf* partial_C, VkTBuf* dst_C, uint32_t MN, uint32_t sk, uint32_t accum, bool emit_bar = false);
    void ar_fwd(const VkTBuf* pool, const VkTBuf* part, const VkTBuf* w_q, VkTBuf* y_out, VkTBuf* meta,
                uint32_t BS, uint32_t d, uint32_t n_comp, uint32_t has_p, float eps, bool emit_bar = true,
                const VkTBuf* rms_w = nullptr, VkTBuf* inv_rms = nullptr, VkTBuf* y_f16 = nullptr,
                uint32_t pool_f16 = 0u);
    void ar_bwd_dx(const VkTBuf* pool, const VkTBuf* part, const VkTBuf* w_q, const VkTBuf* dy,
                   const VkTBuf* meta, VkTBuf* d_pool, VkTBuf* d_part, VkTBuf* dz,
                   uint32_t BS, uint32_t d, uint32_t n_comp, uint32_t has_p, bool emit_bar = true,
                   uint32_t pool_f16 = 0u);
    void ar_bwd_dw(const VkTBuf* pool, const VkTBuf* part, const VkTBuf* meta, const VkTBuf* dz,
                   VkTBuf* dw_q, uint32_t BS, uint32_t d, uint32_t n_comp, uint32_t has_p, bool emit_bar = true,
                   uint32_t pool_f16 = 0u);
    void cast_f16(const VkTBuf* src, VkTBuf* dst, uint32_t R, uint32_t C, uint32_t R_pad, uint32_t C_pad, bool emit_bar = true);
    void ste_f16(const VkTBuf* W, VkTBuf* W_f16, uint32_t R, uint32_t C, uint32_t R_pad, uint32_t C_pad, float alpha, bool emit_bar = true);
    void wmma_gemm_f32(const VkTBuf* A_f32, const VkTBuf* A_f16_pre,
                       const VkTBuf* B_f32, const VkTBuf* B_f16_pre,
                       VkTBuf* C_f32, uint32_t M, uint32_t N, uint32_t K,
                       uint32_t mode, uint32_t accum,
                       uint32_t A_real_r = 0, uint32_t B_real_r = 0);
    void zero(VkTBuf* dst, uint32_t n, bool emit_bar = true, uint32_t fill_val = 0u);
    void add_scaled(VkTBuf* dst, const VkTBuf* src, uint32_t n, float sc = 1.0f);
    void axpby(VkTBuf* dst, const VkTBuf* x, const VkTBuf* y, uint32_t n, float a, float b_sc,
               bool emit_bar = true, VkTBuf* f16_dst = nullptr, uint32_t f16_mode = 0u);
    void add_rms_fwd(const VkTBuf* x_a, const VkTBuf* x_b, const VkTBuf* W,
                     VkTBuf* x_out, VkTBuf* y_norm, VkTBuf* inv_r, uint32_t BS, uint32_t n, float eps,
                     VkTBuf* f16_dst = nullptr, bool emit_bar = true, uint32_t f16_mode = 1u);
    void rms_fwd(const VkTBuf* X, const VkTBuf* W, VkTBuf* Y, VkTBuf* inv_r, uint32_t BS, uint32_t n, float eps, uint32_t has_w,
                 VkTBuf* f16_dst = nullptr, bool emit_bar = true, uint32_t f16_mode = 1u);
    void rms_bwd_dx(const VkTBuf* dY, const VkTBuf* X, const VkTBuf* W, const VkTBuf* inv_r, VkTBuf* dX,
                    uint32_t BS, uint32_t n, uint32_t accum, uint32_t has_w, bool emit_bar = true,
                    VkTBuf* f16_dst = nullptr);
    void rms_bwd_dw(const VkTBuf* dY, const VkTBuf* X, const VkTBuf* inv_r, VkTBuf* dW, uint32_t BS, uint32_t n, bool emit_bar = true);
    void rope(VkTBuf* QK, const VkTBuf* rcos, const VkTBuf* rsin, uint32_t BS, uint32_t S, uint32_t nh, uint32_t hd, uint32_t is_bwd, bool emit_bar = true,
              VkTBuf* f16_dst = nullptr, uint32_t f16_mode = 0u);
    void attn_pre_d(const VkTBuf* O, const VkTBuf* dO, VkTBuf* Dvec, uint32_t BS_nh, uint32_t hd,
                    bool emit_bar = true, uint32_t o_is_f16 = 0u);
    static int fa_hd_idx(uint32_t hd) { return hd == 32u ? 0 : (hd == 64u ? 1 : (hd == 128u ? 2 : -1)); }
    static float fa_grad_scale(uint32_t B, uint32_t S) { (void)B; (void)S; return 1.0f; }
    void attn_fwd(const VkTBuf* Q, const VkTBuf* K, const VkTBuf* V, VkTBuf* O, VkTBuf* LSE,
                  uint32_t B, uint32_t S, uint32_t nh, uint32_t n_kv, uint32_t hd, VkTBuf* o_f16 = nullptr,
                  const VkTBuf* doc_id = nullptr, uint32_t use_doc = 0u);
    void attn_bwd_dq(const VkTBuf* Q, const VkTBuf* K, const VkTBuf* V, const VkTBuf* O, const VkTBuf* dO,
                     const VkTBuf* LSE, VkTBuf* dQ, VkTBuf* Dvec,
                     uint32_t B, uint32_t S, uint32_t nh, uint32_t n_kv, uint32_t hd, bool emit_bar = true,
                     const VkTBuf* doc_id = nullptr, uint32_t use_doc = 0u);
    void attn_bwd_dkv(const VkTBuf* Q, const VkTBuf* K, const VkTBuf* V, const VkTBuf* dO,
                      const VkTBuf* LSE, const VkTBuf* Dvec, VkTBuf* dK, VkTBuf* dV,
                      uint32_t B, uint32_t S, uint32_t nh, uint32_t n_kv, uint32_t hd, bool emit_bar = true,
                      const VkTBuf* doc_id = nullptr, uint32_t use_doc = 0u);
    uint32_t gnorm_part(const VkTBuf* G, VkTBuf* part_buf, uint32_t n, uint32_t dst_off, bool emit_bar = false);
    void reduce_sum(const VkTBuf* part_buf, VkTBuf* out_buf, uint32_t count, uint32_t src_base,
                    uint32_t src_stride, uint32_t dst_base, uint32_t batch = 1u, bool emit_bar = true);
    void adamw(VkTBuf* W, VkTBuf* M, VkTBuf* V, const VkTBuf* G, uint32_t n,
               float lr, float wd, float bc1, float bc2, float gs, bool emit_bar = true);
    void polar_express_wmma(VkTBuf* X, uint32_t M, uint32_t N,
                            VkTBuf* buf_X2, VkTBuf* buf_A, VkTBuf* buf_A2, VkTBuf* buf_B,
                            VkTBuf* buf_part, VkTBuf* buf_frob);
    void polar_express_wmma_batch(VkParam* const* params, uint32_t count,
                                  float lr, float wd, float beta2, uint32_t use_nm, float bc2, float gscale,
                                  VkTBuf* pe_X, VkTBuf* pe_X2, VkTBuf* pe_A, VkTBuf* pe_A2,
                                  VkTBuf* pe_f16_A, VkTBuf* pe_f16_B, VkTBuf* pe_part, VkTBuf* pe_frob,
                                  VkTBuf* pe_aol_s = nullptr, uint32_t pe_steps = 5u,
                                  float asm_scale = 0.0f, uint32_t frob_stride = 0u);
    void polar_express_wmma_stacked(VkParam* param, uint32_t E, uint32_t M, uint32_t N,
                                    uint32_t pe_steps,
                                    float lr, float wd, float beta2, uint32_t use_nm, float bc2, float gscale,
                                    VkTBuf* blk_X, VkTBuf* blk_X2, VkTBuf* blk_A, VkTBuf* blk_A2,
                                    VkTBuf* blk_f16_A, VkTBuf* blk_f16_B, VkTBuf* pe_part, VkTBuf* pe_frob,
                                    VkTBuf* pe_aol_s = nullptr,
                                    float asm_scale = 0.0f, uint32_t frob_stride = 0u);
};

#endif /* SIL_VK_TRAIN_CTX_H */
