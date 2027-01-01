#ifndef SIL_VK_EMB_CTX_H
#define SIL_VK_EMB_CTX_H

#include "backends/vulkan_wmma/vk_emb_train.h"
#include "backends/vulkan_wmma/vk_wmma_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

struct VkEmbBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize sz = 0;
    void* mapped = nullptr;
};

struct VkEmbCtx {
    VkWmmaCtx vk;
    int alloc_failed = 0;
    VkDeviceSize alloc_bytes = 0;

    int L = 0, d = 0, ff = 0, nh = 0, hd = 0, V = 0, S = 0, B = 0, max_seq_cnt = 0;
    int d_pad = 0, ff_pad = 0, bs_pad = 0;
    float eps = 1e-5f, rope_theta = 10000.0f;

    VkDescriptorSetLayout dsl_ops = VK_NULL_HANDLE;
    VkPipelineLayout pl_ops = VK_NULL_HANDLE;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    /* Reused WMMA + train_ops pipelines */
    VkPipeline p_wmma_nn = VK_NULL_HANDLE, p_wmma_nt = VK_NULL_HANDLE, p_wmma_tn = VK_NULL_HANDLE;
    VkPipeline p_cast_f16 = VK_NULL_HANDLE, p_zero = VK_NULL_HANDLE, p_add = VK_NULL_HANDLE;
    VkPipeline p_emb_fwd = VK_NULL_HANDLE, p_emb_bwd = VK_NULL_HANDLE;
    VkPipeline p_rms_fwd = VK_NULL_HANDLE, p_rms_bwd_dx = VK_NULL_HANDLE, p_rms_bwd_dw = VK_NULL_HANDLE;
    VkPipeline p_adamw = VK_NULL_HANDLE, p_gnorm = VK_NULL_HANDLE, p_reduce_sum = VK_NULL_HANDLE;

    /* Bidirectional embedder pipelines (rdna3_vk_embed.comp) */
    VkPipeline p_rope = VK_NULL_HANDLE, p_qknorm_fwd = VK_NULL_HANDLE, p_qknorm_bwd = VK_NULL_HANDLE;
    VkPipeline p_attn_fwd = VK_NULL_HANDLE, p_attn_bwd_dq = VK_NULL_HANDLE, p_attn_bwd_dkv = VK_NULL_HANDLE;
    VkPipeline p_swiglu_fwd = VK_NULL_HANDLE, p_swiglu_bwd = VK_NULL_HANDLE;
    VkPipeline p_pool_fwd = VK_NULL_HANDLE, p_pool_bwd = VK_NULL_HANDLE;

    /* Weights, grads, AdamW moments (FP32) */
    VkEmbBuf w_tok, g_tok, m_tok, v_tok, w_lnf, g_lnf, m_lnf, v_lnf;
    VkEmbBuf *w_ln1 = nullptr, *w_wq = nullptr, *w_wk = nullptr, *w_wv = nullptr, *w_wo = nullptr;
    VkEmbBuf *w_ln2 = nullptr, *w_w1 = nullptr, *w_w3 = nullptr, *w_w2 = nullptr;
    VkEmbBuf *g_ln1 = nullptr, *g_wq = nullptr, *g_wk = nullptr, *g_wv = nullptr, *g_wo = nullptr;
    VkEmbBuf *g_ln2 = nullptr, *g_w1 = nullptr, *g_w3 = nullptr, *g_w2 = nullptr;
    VkEmbBuf *m_ln1 = nullptr, *m_wq = nullptr, *m_wk = nullptr, *m_wv = nullptr, *m_wo = nullptr;
    VkEmbBuf *m_ln2 = nullptr, *m_w1 = nullptr, *m_w3 = nullptr, *m_w2 = nullptr;
    VkEmbBuf *v_ln1 = nullptr, *v_wq = nullptr, *v_wk = nullptr, *v_wv = nullptr, *v_wo = nullptr;
    VkEmbBuf *v_ln2 = nullptr, *v_w1 = nullptr, *v_w3 = nullptr, *v_w2 = nullptr;

    /* Per-layer forward activation caches */
    VkEmbBuf *a_xin = nullptr, *a_nx1 = nullptr, *a_inv1 = nullptr, *a_qr = nullptr, *a_kr = nullptr;
    VkEmbBuf *a_qinv = nullptr, *a_kinv = nullptr, *a_q = nullptr, *a_k = nullptr, *a_v = nullptr;
    VkEmbBuf *a_p = nullptr, *a_ao = nullptr, *a_xmid = nullptr, *a_nx2 = nullptr, *a_inv2 = nullptr;
    VkEmbBuf *a_g1 = nullptr, *a_g3 = nullptr, *a_glu = nullptr;
    VkEmbBuf a_xout, a_xfin, a_finv, a_vec, a_nrm, a_dvec, a_tok_ids, a_seq_lens;

    /* Scratch & WMMA FP16 staging */
    VkEmbBuf t_dx, t_dxp, t_dq, t_dk, t_dv, t_dqr, t_dkr, t_dnx, t_dao, t_dglu, t_dg1, t_dg3, t_drow;
    VkEmbBuf h_a, h_b, s_partials, s_gsum, s_dummy;

    bool init_device(const char* spv_dir);
    bool alloc_buf(VkEmbBuf& b, VkDeviceSize sz, bool host_visible = false);
    void free_buf(VkEmbBuf& b);
    bool alloc_model(const SilEmbHeader& h, int max_seq_cnt, bool infer_only = false);
    void free_model();

    bool upload_f32(VkEmbBuf& dst, const float* src, size_t n);
    bool download_f32(const VkEmbBuf& src, float* dst, size_t n);
    bool upload_u32(VkEmbBuf& dst, const uint32_t* src, size_t n);
    bool sync_model_to_gpu(const SilEmbModel* m, bool infer_only = false);
    bool sync_model_from_gpu(SilEmbModel* m);

    void begin_cmd();
    void barrier();
    void end_submit_wait();
    void d_op(VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz,
              const VkBuffer* bufs, uint32_t nbuf, const uint32_t* push, uint32_t npush);
    void d_wmma(int mode, uint32_t M, uint32_t N, uint32_t K, uint32_t accum,
                VkBuffer A, VkBuffer B, VkBuffer C);
    void d_cast_f16(VkBuffer src_f32, VkBuffer dst_f16, uint32_t R, uint32_t C, uint32_t Rp, uint32_t Cp);
    void d_zero(VkBuffer buf, uint32_t n_u32);
    void d_add(VkBuffer dst, VkBuffer src, uint32_t n, float sc);

    void fwd_packed(int N_seq);
    void bwd_packed(int N_seq);
    float grad_norm_sq();
    void adamw_step(int iter_idx, float lr, float wd, float max_norm);

    ~VkEmbCtx();
};

#endif /* SIL_HAVE_VULKAN_WMMA && defined(_WIN32) */
#endif
