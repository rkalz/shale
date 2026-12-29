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

#include "backends/vulkan_wmma/vk_train_ctx.h"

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
