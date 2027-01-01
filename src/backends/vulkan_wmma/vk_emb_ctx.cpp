#include "backends/vulkan_wmma/vk_emb_ctx.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

static inline uint32_t emb_pad16(int x) { return (uint32_t)((x + 15) & ~15); }
static inline uint32_t emb_f2u(float f) { uint32_t u = 0u; memcpy(&u, &f, 4); return u; }

static PFN_vkCmdPipelineBarrier g_emb_barrier_fn = nullptr;

static bool emb_make_pipe(VkWmmaCtx& vk, VkPipelineLayout pl, const char* dir,
                          const char* fn, VkPipeline* out) {
    size_t sz = 0;
    uint8_t* code = vk_wmma_read_spv_file(dir, fn, &sz);
    if (!code || sz == 0 || (sz & 3u) != 0u) { free(code); return false; }
    VkShaderModuleCreateInfo smi = {};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = sz;
    smi.pCode = (const uint32_t*)code;
    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult r = vk.vkCreateShaderModule(vk.dev, &smi, nullptr, &mod);
    free(code);
    if (r != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo cpi = {};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.layout = pl;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    r = vk.vkCreateComputePipelines(vk.dev, VK_NULL_HANDLE, 1, &cpi, nullptr, out);
    vk.vkDestroyShaderModule(vk.dev, mod, nullptr);
    return r == VK_SUCCESS;
}

bool VkEmbCtx::init_device(const char* spv_dir) {
    if (!vk.init(spv_dir, true)) return false;
    g_emb_barrier_fn = (PFN_vkCmdPipelineBarrier)vk.vkGetDeviceProcAddr(vk.dev, "vkCmdPipelineBarrier");
    if (!g_emb_barrier_fn) return false;
    p_wmma_nn = vk.pipes[0]; p_wmma_nt = vk.pipes[1]; p_wmma_tn = vk.pipes[2];

    VkDescriptorSetLayoutBinding bs[9] = {};
    for (uint32_t i = 0; i < 9; i++) {
        bs[i].binding = i;
        bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bs[i].descriptorCount = 1;
        bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsli = {};
    dsli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsli.bindingCount = 9; dsli.pBindings = bs;
    if (vk.vkCreateDescriptorSetLayout(vk.dev, &dsli, nullptr, &dsl_ops) != VK_SUCCESS) return false;

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 64 };
    VkPipelineLayoutCreateInfo pli = {};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl_ops;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    if (vk.vkCreatePipelineLayout(vk.dev, &pli, nullptr, &pl_ops) != VK_SUCCESS) return false;

    VkDescriptorPoolSize psz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096 * 9 };
    VkDescriptorPoolCreateInfo dpi = {};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 4096; dpi.poolSizeCount = 1; dpi.pPoolSizes = &psz;
    if (vk.vkCreateDescriptorPool(vk.dev, &dpi, nullptr, &dpool) != VK_SUCCESS) return false;

    VkCommandBufferAllocateInfo cbai = {};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = vk.cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vk.vkAllocateCommandBuffers(vk.dev, &cbai, &cmd) != VK_SUCCESS) return false;

    bool ok = true;
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_cast_f16.spv", &p_cast_f16);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_zero.spv", &p_zero);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_add.spv", &p_add);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_embed_fwd.spv", &p_emb_fwd);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_embed_bwd.spv", &p_emb_bwd);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_rms_fwd.spv", &p_rms_fwd);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_rms_bwd_dx.spv", &p_rms_bwd_dx);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_rms_bwd_dw.spv", &p_rms_bwd_dw);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_adamw.spv", &p_adamw);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_gnorm.spv", &p_gnorm);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "tr_reduce_sum.spv", &p_reduce_sum);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_rope_bidir.spv", &p_rope);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_qknorm_fwd.spv", &p_qknorm_fwd);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_qknorm_bwd.spv", &p_qknorm_bwd);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_attn_fwd.spv", &p_attn_fwd);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_attn_bwd_dq.spv", &p_attn_bwd_dq);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_attn_bwd_dkv.spv", &p_attn_bwd_dkv);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_swiglu_fwd.spv", &p_swiglu_fwd);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_swiglu_bwd.spv", &p_swiglu_bwd);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_pool_fwd.spv", &p_pool_fwd);
    ok &= emb_make_pipe(vk, pl_ops, spv_dir, "emb_pool_bwd.spv", &p_pool_bwd);
    return ok;
}

bool VkEmbCtx::alloc_buf(VkEmbBuf& b, VkDeviceSize sz, bool host_visible) {
    if (sz == 0) sz = 16;
    if (!vk.make_buf(sz, &b.buf, &b.mem, host_visible)) {
        fprintf(stderr, "[VK-EMB] vkAllocateMemory FAILED (%llu bytes)\n", (unsigned long long)sz);
        alloc_failed = 1;
        return false;
    }
    b.sz = sz;
    alloc_bytes += sz;
    if (host_visible) vk.vkMapMemory(vk.dev, b.mem, 0, sz, 0, &b.mapped);
    return true;
}

void VkEmbCtx::free_buf(VkEmbBuf& b) {
    if (b.mapped && b.mem) { vk.vkUnmapMemory(vk.dev, b.mem); b.mapped = nullptr; }
    if (b.buf) { vk.vkDestroyBuffer(vk.dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem) { vk.vkFreeMemory(vk.dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
    b.sz = 0;
}

static VkEmbBuf* emb_new_arr(int L) { return new VkEmbBuf[L]; }
static void emb_del_arr(VkEmbCtx* c, VkEmbBuf*& p, int L) {
    if (!p) return;
    for (int i = 0; i < L; i++) c->free_buf(p[i]);
    delete[] p; p = nullptr;
}

bool VkEmbCtx::alloc_model(const SilEmbHeader& h, int max_sc, bool infer_only) {
    L = h.n_layers; d = h.d_model; ff = h.d_ff; nh = h.n_heads; hd = h.head_dim;
    V = h.vocab_size; S = h.max_seq; max_seq_cnt = max_sc;
    eps = h.rms_eps; rope_theta = (h.rope_theta > 0.0f) ? h.rope_theta : 10000.0f;
    if ((d & 15) != 0 || (ff & 15) != 0) {
        fprintf(stderr, "[VK-EMB] d_model (%d) and d_ff (%d) must be multiples of 16\n", d, ff);
        return false;
    }
    d_pad = (int)emb_pad16(d); ff_pad = (int)emb_pad16(ff);
    bs_pad = (int)emb_pad16(max_sc * S);
    VkDeviceSize sz_tok = (VkDeviceSize)V * d * 4;
    VkDeviceSize sz_d = (VkDeviceSize)d * 4;
    VkDeviceSize sz_dd = (VkDeviceSize)d * d * 4;
    VkDeviceSize sz_fd = (VkDeviceSize)ff * d * 4;
    VkDeviceSize sz_bsd = (VkDeviceSize)bs_pad * d * 4;
    VkDeviceSize sz_bsff = (VkDeviceSize)bs_pad * ff * 4;
    VkDeviceSize sz_bs = (VkDeviceSize)bs_pad * 4;
    VkDeviceSize sz_bsh = (VkDeviceSize)bs_pad * nh * 4;
    VkDeviceSize sz_p = (VkDeviceSize)max_sc * nh * S * S * 4;
    VkDeviceSize max_h = (sz_bsff > sz_bsd ? sz_bsff : sz_bsd);
    if (sz_fd > max_h) max_h = sz_fd;
    if (sz_dd > max_h) max_h = sz_dd;

    alloc_buf(w_tok, sz_tok, true);
    alloc_buf(w_lnf, sz_d, true);
    if (!infer_only) {
        alloc_buf(g_tok, sz_tok); alloc_buf(m_tok, sz_tok); alloc_buf(v_tok, sz_tok);
        alloc_buf(g_lnf, sz_d); alloc_buf(m_lnf, sz_d); alloc_buf(v_lnf, sz_d);
    }
    w_ln1 = emb_new_arr(L); w_wq = emb_new_arr(L); w_wk = emb_new_arr(L); w_wv = emb_new_arr(L); w_wo = emb_new_arr(L);
    w_ln2 = emb_new_arr(L); w_w1 = emb_new_arr(L); w_w3 = emb_new_arr(L); w_w2 = emb_new_arr(L);
    if (!infer_only) {
        g_ln1 = emb_new_arr(L); g_wq = emb_new_arr(L); g_wk = emb_new_arr(L); g_wv = emb_new_arr(L); g_wo = emb_new_arr(L);
        g_ln2 = emb_new_arr(L); g_w1 = emb_new_arr(L); g_w3 = emb_new_arr(L); g_w2 = emb_new_arr(L);
        m_ln1 = emb_new_arr(L); m_wq = emb_new_arr(L); m_wk = emb_new_arr(L); m_wv = emb_new_arr(L); m_wo = emb_new_arr(L);
        m_ln2 = emb_new_arr(L); m_w1 = emb_new_arr(L); m_w3 = emb_new_arr(L); m_w2 = emb_new_arr(L);
        v_ln1 = emb_new_arr(L); v_wq = emb_new_arr(L); v_wk = emb_new_arr(L); v_wv = emb_new_arr(L); v_wo = emb_new_arr(L);
        v_ln2 = emb_new_arr(L); v_w1 = emb_new_arr(L); v_w3 = emb_new_arr(L); v_w2 = emb_new_arr(L);
    }
    a_xin = emb_new_arr(L); a_nx1 = emb_new_arr(L); a_inv1 = emb_new_arr(L);
    a_qr = emb_new_arr(L); a_kr = emb_new_arr(L); a_qinv = emb_new_arr(L); a_kinv = emb_new_arr(L);
    a_q = emb_new_arr(L); a_k = emb_new_arr(L); a_v = emb_new_arr(L);
    a_p = emb_new_arr(L); a_ao = emb_new_arr(L); a_xmid = emb_new_arr(L);
    a_nx2 = emb_new_arr(L); a_inv2 = emb_new_arr(L); a_g1 = emb_new_arr(L); a_g3 = emb_new_arr(L); a_glu = emb_new_arr(L);
    for (int l = 0; l < L && !alloc_failed; l++) {
        alloc_buf(w_ln1[l], sz_d, true); alloc_buf(w_wq[l], sz_dd, true);
        alloc_buf(w_wk[l], sz_dd, true); alloc_buf(w_wv[l], sz_dd, true); alloc_buf(w_wo[l], sz_dd, true);
        alloc_buf(w_ln2[l], sz_d, true); alloc_buf(w_w1[l], sz_fd, true);
        alloc_buf(w_w3[l], sz_fd, true); alloc_buf(w_w2[l], sz_fd, true);
        if (!infer_only) {
            alloc_buf(g_ln1[l], sz_d); alloc_buf(m_ln1[l], sz_d); alloc_buf(v_ln1[l], sz_d);
            alloc_buf(g_wq[l], sz_dd); alloc_buf(m_wq[l], sz_dd); alloc_buf(v_wq[l], sz_dd);
            alloc_buf(g_wk[l], sz_dd); alloc_buf(m_wk[l], sz_dd); alloc_buf(v_wk[l], sz_dd);
            alloc_buf(g_wv[l], sz_dd); alloc_buf(m_wv[l], sz_dd); alloc_buf(v_wv[l], sz_dd);
            alloc_buf(g_wo[l], sz_dd); alloc_buf(m_wo[l], sz_dd); alloc_buf(v_wo[l], sz_dd);
            alloc_buf(g_ln2[l], sz_d); alloc_buf(m_ln2[l], sz_d); alloc_buf(v_ln2[l], sz_d);
            alloc_buf(g_w1[l], sz_fd); alloc_buf(m_w1[l], sz_fd); alloc_buf(v_w1[l], sz_fd);
            alloc_buf(g_w3[l], sz_fd); alloc_buf(m_w3[l], sz_fd); alloc_buf(v_w3[l], sz_fd);
            alloc_buf(g_w2[l], sz_fd); alloc_buf(m_w2[l], sz_fd); alloc_buf(v_w2[l], sz_fd);
        }
        alloc_buf(a_xin[l], sz_bsd); alloc_buf(a_nx1[l], sz_bsd); alloc_buf(a_inv1[l], sz_bs);
        alloc_buf(a_qr[l], sz_bsd); alloc_buf(a_kr[l], sz_bsd); alloc_buf(a_qinv[l], sz_bsh); alloc_buf(a_kinv[l], sz_bsh);
        alloc_buf(a_q[l], sz_bsd); alloc_buf(a_k[l], sz_bsd); alloc_buf(a_v[l], sz_bsd);
        alloc_buf(a_p[l], sz_p); alloc_buf(a_ao[l], sz_bsd); alloc_buf(a_xmid[l], sz_bsd);
        alloc_buf(a_nx2[l], sz_bsd); alloc_buf(a_inv2[l], sz_bs);
        alloc_buf(a_g1[l], sz_bsff); alloc_buf(a_g3[l], sz_bsff); alloc_buf(a_glu[l], sz_bsff);
    }
    alloc_buf(a_xout, sz_bsd); alloc_buf(a_xfin, sz_bsd); alloc_buf(a_finv, sz_bs);
    alloc_buf(a_vec, (VkDeviceSize)max_sc * d * 4, true);
    alloc_buf(a_nrm, (VkDeviceSize)max_sc * 4);
    alloc_buf(a_tok_ids, (VkDeviceSize)bs_pad * 4, true);
    alloc_buf(a_seq_lens, (VkDeviceSize)max_sc * 4, true);
    if (!infer_only) {
        alloc_buf(a_dvec, (VkDeviceSize)max_sc * d * 4, true);
        alloc_buf(t_dx, sz_bsd); alloc_buf(t_dxp, sz_bsd); alloc_buf(t_drow, sz_bsh);
        alloc_buf(t_dq, sz_bsd); alloc_buf(t_dk, sz_bsd); alloc_buf(t_dv, sz_bsd);
        alloc_buf(t_dqr, sz_bsd); alloc_buf(t_dkr, sz_bsd);
        alloc_buf(t_dnx, sz_bsd); alloc_buf(t_dao, sz_bsd);
        alloc_buf(t_dglu, sz_bsff); alloc_buf(t_dg1, sz_bsff); alloc_buf(t_dg3, sz_bsff);
        alloc_buf(s_partials, 256u * 256u * 4u);
        alloc_buf(s_gsum, 256u * 4u, true);
    }
    alloc_buf(h_a, max_h); alloc_buf(h_b, max_h);
    alloc_buf(s_dummy, 256u);
    return !alloc_failed;
}

void VkEmbCtx::free_model() {
    free_buf(w_tok); free_buf(g_tok); free_buf(m_tok); free_buf(v_tok);
    free_buf(w_lnf); free_buf(g_lnf); free_buf(m_lnf); free_buf(v_lnf);
    emb_del_arr(this, w_ln1, L); emb_del_arr(this, w_wq, L); emb_del_arr(this, w_wk, L); emb_del_arr(this, w_wv, L); emb_del_arr(this, w_wo, L);
    emb_del_arr(this, w_ln2, L); emb_del_arr(this, w_w1, L); emb_del_arr(this, w_w3, L); emb_del_arr(this, w_w2, L);
    emb_del_arr(this, g_ln1, L); emb_del_arr(this, g_wq, L); emb_del_arr(this, g_wk, L); emb_del_arr(this, g_wv, L); emb_del_arr(this, g_wo, L);
    emb_del_arr(this, g_ln2, L); emb_del_arr(this, g_w1, L); emb_del_arr(this, g_w3, L); emb_del_arr(this, g_w2, L);
    emb_del_arr(this, m_ln1, L); emb_del_arr(this, m_wq, L); emb_del_arr(this, m_wk, L); emb_del_arr(this, m_wv, L); emb_del_arr(this, m_wo, L);
    emb_del_arr(this, m_ln2, L); emb_del_arr(this, m_w1, L); emb_del_arr(this, m_w3, L); emb_del_arr(this, m_w2, L);
    emb_del_arr(this, v_ln1, L); emb_del_arr(this, v_wq, L); emb_del_arr(this, v_wk, L); emb_del_arr(this, v_wv, L); emb_del_arr(this, v_wo, L);
    emb_del_arr(this, v_ln2, L); emb_del_arr(this, v_w1, L); emb_del_arr(this, v_w3, L); emb_del_arr(this, v_w2, L);
    emb_del_arr(this, a_xin, L); emb_del_arr(this, a_nx1, L); emb_del_arr(this, a_inv1, L);
    emb_del_arr(this, a_qr, L); emb_del_arr(this, a_kr, L); emb_del_arr(this, a_qinv, L); emb_del_arr(this, a_kinv, L);
    emb_del_arr(this, a_q, L); emb_del_arr(this, a_k, L); emb_del_arr(this, a_v, L);
    emb_del_arr(this, a_p, L); emb_del_arr(this, a_ao, L); emb_del_arr(this, a_xmid, L);
    emb_del_arr(this, a_nx2, L); emb_del_arr(this, a_inv2, L); emb_del_arr(this, a_g1, L); emb_del_arr(this, a_g3, L); emb_del_arr(this, a_glu, L);
    free_buf(a_xout); free_buf(a_xfin); free_buf(a_finv); free_buf(a_vec); free_buf(a_nrm); free_buf(a_dvec);
    free_buf(a_tok_ids); free_buf(a_seq_lens);
    free_buf(t_dx); free_buf(t_dxp); free_buf(t_drow); free_buf(t_dq); free_buf(t_dk); free_buf(t_dv);
    free_buf(t_dqr); free_buf(t_dkr); free_buf(t_dnx); free_buf(t_dao);
    free_buf(t_dglu); free_buf(t_dg1); free_buf(t_dg3);
    free_buf(h_a); free_buf(h_b); free_buf(s_partials); free_buf(s_gsum); free_buf(s_dummy);
}

bool VkEmbCtx::upload_f32(VkEmbBuf& dst, const float* src, size_t n) {
    if (!dst.mapped || !src) return false;
    memcpy(dst.mapped, src, n * 4u); return true;
}

bool VkEmbCtx::download_f32(const VkEmbBuf& src, float* dst, size_t n) {
    if (!src.mapped || !dst) return false;
    memcpy(dst, src.mapped, n * 4u); return true;
}

bool VkEmbCtx::upload_u32(VkEmbBuf& dst, const uint32_t* src, size_t n) {
    if (!dst.mapped || !src) return false;
    memcpy(dst.mapped, src, n * 4u); return true;
}

bool VkEmbCtx::sync_model_to_gpu(const SilEmbModel* m, bool infer_only) {
    size_t dd = (size_t)d * d, fd = (size_t)ff * d;
    bool ok = upload_f32(w_tok, m->tok_emb, (size_t)V * d) && upload_f32(w_lnf, m->ln_f, (size_t)d);
    for (int l = 0; l < L && ok; l++) {
        ok &= upload_f32(w_ln1[l], m->ln1 + (size_t)l * d, (size_t)d);
        ok &= upload_f32(w_wq[l], m->wq + (size_t)l * dd, dd);
        ok &= upload_f32(w_wk[l], m->wk + (size_t)l * dd, dd);
        ok &= upload_f32(w_wv[l], m->wv + (size_t)l * dd, dd);
        ok &= upload_f32(w_wo[l], m->wo + (size_t)l * dd, dd);
        ok &= upload_f32(w_ln2[l], m->ln2 + (size_t)l * d, (size_t)d);
        ok &= upload_f32(w_w1[l], m->w1 + (size_t)l * fd, fd);
        ok &= upload_f32(w_w3[l], m->w3 + (size_t)l * fd, fd);
        ok &= upload_f32(w_w2[l], m->w2 + (size_t)l * fd, fd);
    }
    if (!ok) return false;
    if (infer_only) return true;
    uint32_t du = (uint32_t)d, fu = (uint32_t)ff, ddu = du * du, fdu = fu * du;
    begin_cmd();
    d_zero(m_tok.buf, (uint32_t)V * du); d_zero(v_tok.buf, (uint32_t)V * du);
    d_zero(m_lnf.buf, du); d_zero(v_lnf.buf, du);
    for (int l = 0; l < L; l++) {
        d_zero(m_ln1[l].buf, du); d_zero(v_ln1[l].buf, du);
        d_zero(m_ln2[l].buf, du); d_zero(v_ln2[l].buf, du);
        d_zero(m_wq[l].buf, ddu); d_zero(v_wq[l].buf, ddu);
        d_zero(m_wk[l].buf, ddu); d_zero(v_wk[l].buf, ddu);
        d_zero(m_wv[l].buf, ddu); d_zero(v_wv[l].buf, ddu);
        d_zero(m_wo[l].buf, ddu); d_zero(v_wo[l].buf, ddu);
        d_zero(m_w1[l].buf, fdu); d_zero(v_w1[l].buf, fdu);
        d_zero(m_w3[l].buf, fdu); d_zero(v_w3[l].buf, fdu);
        d_zero(m_w2[l].buf, fdu); d_zero(v_w2[l].buf, fdu);
    }
    end_submit_wait();
    return true;
}

bool VkEmbCtx::sync_model_from_gpu(SilEmbModel* m) {
    size_t dd = (size_t)d * d, fd = (size_t)ff * d;
    bool ok = download_f32(w_tok, m->tok_emb, (size_t)V * d) && download_f32(w_lnf, m->ln_f, (size_t)d);
    for (int l = 0; l < L && ok; l++) {
        ok &= download_f32(w_ln1[l], m->ln1 + (size_t)l * d, (size_t)d);
        ok &= download_f32(w_wq[l], m->wq + (size_t)l * dd, dd);
        ok &= download_f32(w_wk[l], m->wk + (size_t)l * dd, dd);
        ok &= download_f32(w_wv[l], m->wv + (size_t)l * dd, dd);
        ok &= download_f32(w_wo[l], m->wo + (size_t)l * dd, dd);
        ok &= download_f32(w_ln2[l], m->ln2 + (size_t)l * d, (size_t)d);
        ok &= download_f32(w_w1[l], m->w1 + (size_t)l * fd, fd);
        ok &= download_f32(w_w3[l], m->w3 + (size_t)l * fd, fd);
        ok &= download_f32(w_w2[l], m->w2 + (size_t)l * fd, fd);
    }
    return ok;
}

void VkEmbCtx::begin_cmd() {
    vk.vkResetCommandPool(vk.dev, vk.cpool, 0);
    vk.vkResetDescriptorPool(vk.dev, dpool, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr };
    vk.vkBeginCommandBuffer(cmd, &bi);
}

void VkEmbCtx::barrier() {
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
    g_emb_barrier_fn(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkEmbCtx::end_submit_wait() {
    vk.vkEndCommandBuffer(cmd);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cmd, 0, nullptr };
    VkResult sr = vk.vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE);
    VkResult wr = (sr == VK_SUCCESS) ? vk.vkQueueWaitIdle(vk.queue) : sr;
    if (sr != VK_SUCCESS || wr != VK_SUCCESS) {
        fprintf(stderr, "[VK-EMB] FATAL: Vulkan submit/wait failed (sr=%d wr=%d)\n", (int)sr, (int)wr);
        alloc_failed = 1;
    }
}

void VkEmbCtx::d_op(VkPipeline p, uint32_t gx, uint32_t gy, uint32_t gz,
                    const VkBuffer* bufs, uint32_t nbuf, const uint32_t* push, uint32_t npush) {
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &dsl_ops };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    vk.vkAllocateDescriptorSets(vk.dev, &ai, &ds);
    VkDescriptorBufferInfo dbis[9] = {};
    VkWriteDescriptorSet ws[9] = {};
    for (uint32_t i = 0; i < 9; i++) {
        dbis[i].buffer = (i < nbuf && bufs[i]) ? bufs[i] : s_dummy.buf;
        dbis[i].offset = 0; dbis[i].range = VK_WHOLE_SIZE;
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstSet = ds; ws[i].dstBinding = i; ws[i].descriptorCount = 1;
        ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ws[i].pBufferInfo = &dbis[i];
    }
    vk.vkUpdateDescriptorSets(vk.dev, 9, ws, 0, nullptr);
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_ops, 0, 1, &ds, 0, nullptr);
    uint32_t pbuf[16] = {};
    for (uint32_t i = 0; i < npush && i < 16; i++) pbuf[i] = push[i];
    vk.vkCmdPushConstants(cmd, pl_ops, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, pbuf);
    vk.vkCmdDispatch(cmd, gx, gy, gz);
}

void VkEmbCtx::d_wmma(int mode, uint32_t M, uint32_t N, uint32_t K, uint32_t accum,
                      VkBuffer A, VkBuffer B, VkBuffer C) {
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, dpool, 1, &vk.dsl };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    vk.vkAllocateDescriptorSets(vk.dev, &ai, &ds);
    VkBuffer bufs[4] = { A, B, C, s_dummy.buf };
    VkDescriptorBufferInfo dbis[4] = {};
    VkWriteDescriptorSet ws[4] = {};
    for (uint32_t i = 0; i < 4; i++) {
        dbis[i].buffer = bufs[i]; dbis[i].offset = 0; dbis[i].range = VK_WHOLE_SIZE;
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[i].dstSet = ds; ws[i].dstBinding = i; ws[i].descriptorCount = 1;
        ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ws[i].pBufferInfo = &dbis[i];
    }
    vk.vkUpdateDescriptorSets(vk.dev, 4, ws, 0, nullptr);
    VkPipeline pipe = (mode == 0) ? p_wmma_nn : ((mode == 1) ? p_wmma_nt : p_wmma_tn);
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pl, 0, 1, &ds, 0, nullptr);
    VkWmmaPush pc = { M, N, K, accum, 0u };
    vk.vkCmdPushConstants(cmd, vk.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk.vkCmdDispatch(cmd, (N + 127u) / 128u, (M + 127u) / 128u, 1u);
}

void VkEmbCtx::d_cast_f16(VkBuffer src, VkBuffer dst, uint32_t R, uint32_t C, uint32_t Rp, uint32_t Cp) {
    VkBuffer bs[2] = { src, dst };
    uint32_t pc[4] = { R, C, Rp, Cp };
    uint32_t tot = Rp * (Cp >> 1);
    d_op(p_cast_f16, (tot + 511u) / 512u, 1u, 1u, bs, 2u, pc, 4u);
}

void VkEmbCtx::d_zero(VkBuffer buf, uint32_t n) {
    VkBuffer bs[1] = { buf }; uint32_t pc[2] = { n, 0u };
    d_op(p_zero, (n + 1023u) / 1024u, 1u, 1u, bs, 1u, pc, 2u);
}

void VkEmbCtx::d_add(VkBuffer dst, VkBuffer src, uint32_t n, float sc) {
    VkBuffer bs[2] = { dst, src }; uint32_t pc[2] = { n, emb_f2u(sc) };
    d_op(p_add, (n + 1023u) / 1024u, 1u, 1u, bs, 2u, pc, 2u);
}

VkEmbCtx::~VkEmbCtx() {
    free_model();
    VkPipeline ps[] = { p_cast_f16, p_zero, p_add, p_emb_fwd, p_emb_bwd, p_rms_fwd, p_rms_bwd_dx, p_rms_bwd_dw,
                        p_adamw, p_gnorm, p_reduce_sum, p_rope, p_qknorm_fwd, p_qknorm_bwd, p_attn_fwd,
                        p_attn_bwd_dq, p_attn_bwd_dkv, p_swiglu_fwd, p_swiglu_bwd, p_pool_fwd, p_pool_bwd };
    if (vk.dev) {
        for (VkPipeline p : ps) if (p) vk.vkDestroyPipeline(vk.dev, p, nullptr);
        if (dpool) vk.vkDestroyDescriptorPool(vk.dev, dpool, nullptr);
        if (pl_ops) vk.vkDestroyPipelineLayout(vk.dev, pl_ops, nullptr);
        if (dsl_ops) vk.vkDestroyDescriptorSetLayout(vk.dev, dsl_ops, nullptr);
    }
}

#endif /* SIL_HAVE_VULKAN_WMMA && defined(_WIN32) */
