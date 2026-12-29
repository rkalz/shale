#ifndef SIL_VK_TRAIN_INTERNAL_H
#define SIL_VK_TRAIN_INTERNAL_H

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

struct VkParam {
    uint32_t rows = 0, cols = 0, rows_pad = 0, n = 0, g_n = 0;
    int use_w16 = 0;
    int use_muon_state = 0;
    int m_bf16 = 0;
    VkTBuf w, w16, g, m, v, v_row;
    void init(VkTrCtx& ctx, uint32_t r, uint32_t c, uint32_t r_pad, int w16_on, int muon_on, const float* data, int m_bf16_on = 0);
    void release(VkTrCtx& ctx);
};

struct VkLayerAct {
    VkTBuf xn_att_f16, inv_att, q_pre, k_pre, inv_q, inv_k, q, k, v, ao, ao_f16, lse, dvec;
    VkTBuf x_mid, xn_ffn_f16, inv_ffn, g_out, u_out, ffn_act_f16;
    VkTBuf ar_p_ffn, ar_meta_att, ar_meta_ffn, x_in_ar;
    VkTBuf moe_xn_f16, moe_g, moe_u, moe_act_f16, moe_out;
    void alloc(VkTrCtx& ctx, uint32_t BS, uint32_t d, uint32_t qdim, uint32_t kvdim, uint32_t nh, uint32_t n_kv,
               uint32_t act_dff, uint32_t use_qknorm, uint32_t use_attnres, bool need_x_in_ar,
               bool alloc_moe = false, uint32_t EC = 0u, uint32_t d_ff_e = 0u);
    void release(VkTrCtx& ctx);
};

struct VkLayer {
    VkParam rms_att, rms_ffn, ar_att, ar_ffn;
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
    void release(VkTrCtx& ctx);
};

#define VK_CKPT_MAGIC      0x4B434B56u
#define VK_CKPT_VERSION_V1 1u
#define VK_CKPT_VERSION_V2 2u
#define VK_CKPT_VERSION    3u

struct VkCkptHdr {
    uint32_t     magic, version;
    SilConfig    cfg;
    int32_t      step;
    uint32_t     rng;
    int32_t      muon_mode, tied;
    float        best_val_loss;
    double       prior_elapsed;
    int32_t      mtp_enabled, pad_reserved;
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

struct VkTrainState {
    const SilConfig* cfg = nullptr;
    const int32_t* tokens = nullptr;
    size_t n_tokens = 0;
    const SilTrainOpts* opts = nullptr;
    VkTrCtx ctx;

    uint32_t B = 0, S = 0, BS = 0, d = 0, V = 0, V_pad = 0;
    uint32_t nh = 0, n_kv = 0, hd = 0, qdim = 0, kvdim = 0, dff = 0, L = 0;
    int ga = 1, tied = 1;
    bool sft_ok = false, orpo_ok = false, grpo_ok = false, use_u16 = false;
    uint64_t total_toks = 0, win_off = 0, win_len = 0;
    float orpo_lam = 0.1f, grpo_clip = 2.0f, crema_beta = 0.0f, crema_kl_clip = 10.0f;
    double orpo_amp = 128.0, grpo_amp = 128.0;
    bool crema_ok = false;
    int crema_center = 0;
    uint32_t use_qknorm = 0, use_vres = 0, use_softcap = 0, use_silu = 0, use_attnres = 0;
    bool use_moe = false;
    SilMoeConfig moe_cfg = {};
    uint32_t E = 0, K_moe = 0, d_ff_e = 0, d_ff_s = 0, first_moe = 0;
    float moe_bias_lr = 1e-3f, moe_cap_fac = 1.25f;
    bool freeze_router = false;
    uint32_t moe_pe_steps = 5u, n_moe_layers = 0, C_cap = 0, EC = 0;
    std::vector<int32_t> moe_layer_idx;
    bool use_grad_ckpt = false;
    uint32_t sac_full_n = 0, ce_chunk = 0;
    bool use_rho = false, use_rho_ref = false;
    float rho_ref_scale = 0.05f, rho_drop_top = 0.0f;
    bool use_doc_mask = false, use_mtp = false;
    float mtp_weight = 0.3f;
    uint32_t ar_s_blk = 0;
    int muon_mode = 0;
    float muon_asm_scale = 0.0f;
    uint32_t pe_frob_stride = 0u;
    bool persist_exp_w16 = false;

    uint32_t ar_nc_att[64] = {}, ar_hp_att[64] = {}, ar_commit_slot[64] = {};
    uint32_t ar_final_nc = 1u;
    bool ar_commit[64] = {};
    uint32_t max_dense_ff = 0, pe_slots = 0;
    VkDeviceSize moe_cnt_rb_off = 0, rb_total_bytes = 0;

    int32_t get_tok(uint64_t idx) const {
        return use_u16 ? (int32_t)opts->tokens_u16[idx] : tokens[idx];
    }

    VkParam p_emb, p_rms_f, p_ar_final, p_lm;
    VkParam p_mtp_rms_h, p_mtp_rms_e, p_mtp_rms_o, p_mtp_wh, p_mtp_we;
    VkParam* lm_ptr = nullptr;
    VkLayer* layers = nullptr;
    VkLayerAct scratch_act;

    VkTBuf exp_w16_1_all, exp_w16_3_all, exp_w16_2_all;
    VkTBuf moe_slot_cursor, moe_dout_f16, moe_dffn, moe_dg_f16, moe_du_f16, moe_dxn, moe_drw, moe_dz;
    VkTBuf x_f, inv_f, logits, losses, d_in, d_tmp, d_q, d_k, d_v, d_ao, d_ffn, attn_out;
    VkTBuf ids_in, ids_tgt, d_doc_id, emb_toks, emb_off, emb_pos, gnorm_part_buf, gnorm_sq;
    VkTBuf rope_cos, rope_sin, v0_saved, dv0_acc;
    VkTBuf sk_buf[3], ar_pool, d_ar_pool, ar_meta_final, ar_dz, d_p, d_seq_scales, d_seq_scales_ring[2];
    VkTBuf d_ref_losses, d_tok_mask, d_rho_stats;
    VkTBuf ids_mtp_in, ids_tgt2, mtp_e, mtp_u, mtp_de, mtp_h_f16, mtp_e_f16;
    VkTBuf mtp_inv_h, mtp_inv_e, mtp_inv_o, mtp_losses, mtp_loss_sum;
    VkTBuf pe_blk_X, pe_blk_X2, pe_blk_A, pe_blk_A2, pe_blk_f16_A, pe_blk_f16_B;
    VkTBuf pe_X[24], pe_X2[24], pe_A[24], pe_A2[24], pe_f16_A[24], pe_f16_B[24];
    VkTBuf pe_part, pe_frob, pe_aol_s;

    int32_t* eval_toks = nullptr;
    size_t eval_n = 0;
    int32_t *h_in = nullptr, *h_tgt = nullptr, *h_mtp_in = nullptr, *h_tgt2 = nullptr;
    uint32_t *h_doc_id = nullptr;
    float *h_ref_loss = nullptr, *h_loss = nullptr;
    uint32_t *h_csr_cnt = nullptr, *h_csr_wpos = nullptr, *h_csr_uniq = nullptr;
    uint32_t *h_csr_toks = nullptr, *h_csr_off = nullptr, *h_csr_pos = nullptr;
    std::vector<float> h_b_gate;
    std::vector<uint32_t> h_moe_counts, mb_valid, mb_valid_t2, orpo_cw, orpo_cl;
    std::vector<float> h_seq_scales, h_raw_adv, h_ref_nll, grpo_ref_nll, orpo_scw, orpo_scl;
    std::vector<double> orpo_sw, orpo_sl;
    std::vector<VkParam*> ckpt_params;

    uint32_t rng = 1337u;
    float cur_qat_alpha = 0.0f;
    int start_step = 0;
    float best_val_loss = 1e30f;
    double prior_elapsed = 0.0;
    HANDLE ckpt_thread = nullptr;
};

DWORD WINAPI vk_ckpt_writer_thread(LPVOID param);
SilModel* export_vk_fp32_model(VkTrCtx& ctx, const SilConfig* cfg, const SilMoeConfig* moe_cfg, int tied,
                               VkParam& p_emb, VkParam& p_rms_f, VkParam& p_ar_final, VkParam& p_lm, VkLayer* layers);
int32_t* vk_load_eval_tail(const SilBpe* bpe, const char* path, size_t min_toks, size_t* out_n);
void vk_train_upload_fp32_weights(VkTrainState& s, const SilModel* m);
bool vk_train_resume_ckpt(VkTrainState& s);
void vk_train_save_ckpt_async(VkTrainState& s, int step, double t_start);

bool vk_train_parse_and_init_weights(VkTrainState& s, const char* spv_dir);
void vk_train_alloc_buffers(VkTrainState& s);
void vk_train_build_ckpt_list(VkTrainState& s);
void vk_train_state_release(VkTrainState& s);

void vk_train_prepare_layer_exp_w16(VkTrainState& s, uint32_t l, float alpha);
void vk_train_run_layer_fwd(VkTrainState& s, uint32_t l, VkLayerAct& act, bool write_next, bool is_recomp, bool doc_on);
void vk_train_run_fwd_graph(VkTrainState& s, uint32_t valid_cnt, bool with_loss_grad, bool doc_on);
void vk_train_run_layers_bwd(VkTrainState& s, int g, float qat_alpha, uint32_t n_chunks);

bool vk_train_crema_precompute(VkTrainState& s);
void vk_train_loss_and_head_bwd(VkTrainState& s, int g, uint32_t valid_cnt, uint32_t valid_t2,
                               bool rho_active, float mtp_w_eff,
                               double& orpo_step_loss, double& crema_step_kl,
                               uint64_t& total_orpo_pairs);

void vk_train_optimizer_step(VkTrainState& s, int step, float lr, float bc1, float bc2,
                             float gscale, bool update_moe_bias);
float vk_train_compute_lr(const VkTrainState& s, int step);
void vk_train_run_eval(VkTrainState& s, int step, float qat_alpha);

void vk_test_ce_rho_overfit(VkTrCtx& ctx, const char* spv_dir, uint32_t& rng, int& fails);
void vk_test_moe_and_w13(VkTrCtx& ctx, const char* spv_dir, uint32_t& rng, int& fails);

#endif
#endif
