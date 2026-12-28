#include "backends/d3d12/d3d12_train_internal.hpp"

#include <math.h>
#include <string.h>

double d3d12_train_run_microbatches(D3d12TrainRunState* rs, int grad_accum, int ga_gpu,
                                    bool coalesced_bwd_opt, int dual_active) {
    (void)dual_active;
    D3d12TrainCtx* c = rs->c;
    const SilConfig* cfg = rs->cfg;
    int B = rs->B, S = rs->S, N_tok = rs->N_tok;
    int d = rs->d, ff = rs->ff, q_dim = rs->q_dim, kv_dim = rs->kv_dim, half_hd = rs->half_hd, qat = rs->qat;
    GpuParam* p_emb = rs->p_emb;
    GpuParam* p_rms_f = rs->p_rms_f;
    LParams* lp = rs->lp;
    LActs* la = rs->la;

    if (ga_gpu > 0) {
        d3d12_train_upload_stage_sync(c, rs->stage_up, rs->h_in_all, (size_t)N_tok * sizeof(int32_t), &rs->d_toks);
        d3d12_train_upload_stage_sync(c, rs->stage_up, rs->h_tgt_all, (size_t)N_tok * sizeof(int32_t), &rs->d_tgts);
    }

    c->alloc->Reset();
    c->list->Reset(c->alloc, nullptr);
    c->list->SetComputeRootSignature(c->rs);
    d3d12_train_dispatch_zero_ex(c, &p_emb->dw, p_emb->elems, false);
    d3d12_train_dispatch_zero_ex(c, &p_rms_f->dw, p_rms_f->elems, false);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        d3d12_train_dispatch_zero_ex(c, &lp[l].rms_att.dw, lp[l].rms_att.elems, false);
        d3d12_train_dispatch_zero_ex(c, &lp[l].rms_ffn.dw, lp[l].rms_ffn.elems, false);
        if (ga_gpu == 0) {
            d3d12_train_dispatch_zero_ex(c, &lp[l].wq.dw, lp[l].wq.elems, false);
            d3d12_train_dispatch_zero_ex(c, &lp[l].wk.dw, lp[l].wk.elems, false);
            d3d12_train_dispatch_zero_ex(c, &lp[l].wv.dw, lp[l].wv.elems, false);
            d3d12_train_dispatch_zero_ex(c, &lp[l].wo.dw, lp[l].wo.elems, false);
            d3d12_train_dispatch_zero_ex(c, &lp[l].w1.dw, lp[l].w1.elems, false);
            d3d12_train_dispatch_zero_ex(c, &lp[l].w3.dw, lp[l].w3.elems, false);
            d3d12_train_dispatch_zero_ex(c, &lp[l].w2.dw, lp[l].w2.elems, false);
        }
    }
    d3d12_train_uav_barrier(c, nullptr);
    auto quant_w = [&](GpuParam& p, int rows, int cols) {
        if (!qat) return;
        TrainRC rc = {}; rc.p0 = (uint32_t)rows; rc.p1 = (uint32_t)cols;
        c->list->SetPipelineState(c->pso_ste_t158);
        c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
        c->list->SetComputeRootShaderResourceView(1, p.w.va);
        c->list->SetComputeRootUnorderedAccessView(5, p.wq.va);
        c->list->Dispatch((uint32_t)rows, 1, 1);
    };
    if (qat) {
        int ps = d3d12_train_prof_begin(c, 2);
        for (int32_t l = 0; l < cfg->n_layers; l++) {
            quant_w(lp[l].wq, q_dim, d);
            quant_w(lp[l].wk, kv_dim, d);
            quant_w(lp[l].wv, kv_dim, d);
            quant_w(lp[l].wo, d, q_dim);
            quant_w(lp[l].w1, ff, d);
            quant_w(lp[l].w3, ff, d);
            quant_w(lp[l].w2, d, ff);
        }
        d3d12_train_prof_end(c, ps);
    }
    if (ga_gpu > 0) {
        d3d12_train_uav_barrier(c, nullptr);
    } else {
        d3d12_train_sync_submit(c);
    }

    double gpu_loss_sum = 0.0;
    for (int ga = 0; ga < ga_gpu; ga++) {
        const float dw_beta = (ga == 0) ? 0.0f : 1.0f;
        if (ga > 0) {
            d3d12_train_upload_stage_sync(c, rs->stage_up, rs->h_in_all + (size_t)ga * N_tok, (size_t)N_tok * sizeof(int32_t), &rs->d_toks);
            d3d12_train_upload_stage_sync(c, rs->stage_up, rs->h_tgt_all + (size_t)ga * N_tok, (size_t)N_tok * sizeof(int32_t), &rs->d_tgts);
            c->alloc->Reset();
            c->list->Reset(c->alloc, nullptr);
            c->list->SetComputeRootSignature(c->rs);
        }

        /* Embed forward -> la[0].x_in */
        {
            int pe = d3d12_train_prof_begin(c, 5);
            TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
            c->list->SetPipelineState(c->pso_emb_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, p_emb->w.va);
            c->list->SetComputeRootShaderResourceView(2, rs->d_toks.va);
            c->list->SetComputeRootUnorderedAccessView(5, la[0].x_in.va);
            c->list->Dispatch((uint32_t)((N_tok * d + 63) / 64), 1, 1);
            d3d12_train_uav_barrier(c, la[0].x_in.res);
            d3d12_train_prof_end(c, pe);
        }

        /* Forward layers */
        for (int32_t l = 0; l < cfg->n_layers; l++) {
            TrainBuf* x_cur = &la[l].x_in;
            TrainBuf* x_nxt = (l + 1 < cfg->n_layers) ? &la[l + 1].x_in : &rs->x_final;

            int pr0 = d3d12_train_prof_begin(c, 4);
            TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
            c->list->SetPipelineState(c->pso_rms_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, x_cur->va);
            c->list->SetComputeRootShaderResourceView(2, lp[l].rms_att.w.va);
            c->list->SetComputeRootUnorderedAccessView(5, la[l].x_att.va);
            c->list->SetComputeRootUnorderedAccessView(6, la[l].inv_att.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);
            d3d12_train_uav_barrier(c, la[l].x_att.res);
            d3d12_train_prof_end(c, pr0);

            TrainBuf* wq = qat ? &lp[l].wq.wq : &lp[l].wq.w;
            TrainBuf* wk = qat ? &lp[l].wk.wq : &lp[l].wk.w;
            TrainBuf* wv = qat ? &lp[l].wv.wq : &lp[l].wv.w;
            TrainBuf* wo = qat ? &lp[l].wo.wq : &lp[l].wo.w;

            int pg0 = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)q_dim,  (uint32_t)d, &la[l].x_att, wq, &la[l].q, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wk, &la[l].k, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &la[l].x_att, wv, &la[l].v, 1.0f, 0.0f, false);
            ID3D12Resource* qkv_r[3] = { la[l].q.res, la[l].k.res, la[l].v.res };
            d3d12_train_uav_barrier_batch(c, qkv_r, 3);
            d3d12_train_prof_end(c, pg0);

            int pro0 = d3d12_train_prof_begin(c, 5);
            memset(&rc, 0, sizeof(rc));
            int rope_v4 = ((half_hd & 3) == 0) ? 1 : 0;
            uint32_t rope_div = rope_v4 ? (uint32_t)(half_hd / 4) : (uint32_t)half_hd;
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->n_heads; rc.p2 = (uint32_t)cfg->head_dim; rc.p3 = (uint32_t)S; rc.p4 = 0u; rc.p5 = (uint32_t)rope_v4;
            c->list->SetPipelineState(c->pso_rope);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_rcos.va);
            c->list->SetComputeRootShaderResourceView(2, rs->d_rsin.va);
            c->list->SetComputeRootUnorderedAccessView(5, la[l].q.va);
            c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads * rope_div + 63u) / 64u), 1, 1);
            rc.p1 = (uint32_t)cfg->n_kv_heads;
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootUnorderedAccessView(5, la[l].k.va);
            c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads * rope_div + 63u) / 64u), 1, 1);
            ID3D12Resource* qk_r[2] = { la[l].q.res, la[l].k.res };
            d3d12_train_uav_barrier_batch(c, qk_r, 2);
            d3d12_train_prof_end(c, pro0);

            int pa0 = d3d12_train_prof_begin(c, 1);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)B; rc.p1 = (uint32_t)S; rc.p2 = (uint32_t)cfg->n_heads; rc.p3 = (uint32_t)cfg->n_kv_heads; rc.p4 = (uint32_t)cfg->head_dim;
            rc.f0 = 1.0f / sqrtf((float)cfg->head_dim);
            int use_fa = rs->use_fa_all;
            int use_att64 = ((cfg->head_dim == 64 || cfg->head_dim == 128) && c->pso_attn_fwd_64);
            c->list->SetPipelineState(use_fa ? (rs->use_fa32 ? c->pso_attn_fwd_tile32 : c->pso_attn_fwd_tile64)
                                             : (use_att64 ? c->pso_attn_fwd_64 : c->pso_attn_fwd));
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, la[l].q.va);
            c->list->SetComputeRootShaderResourceView(2, la[l].k.va);
            c->list->SetComputeRootShaderResourceView(3, la[l].v.va);
            c->list->SetComputeRootUnorderedAccessView(5, la[l].att_out.va);
            c->list->SetComputeRootUnorderedAccessView(6, la[l].probs.va);
            c->list->Dispatch(use_fa ? (uint32_t)(B * cfg->n_heads * ((S + 7) / 8))
                                     : (use_att64 ? (uint32_t)(N_tok * cfg->n_heads) : (uint32_t)((N_tok * cfg->n_heads + 63) / 64)), 1, 1);
            d3d12_train_uav_barrier(c, la[l].att_out.res);
            d3d12_train_prof_end(c, pa0);

            int pg1 = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)q_dim, &la[l].att_out, wo, &la[l].x_mid, 1.0f, 1.0f, true, x_cur);
            d3d12_train_prof_end(c, pg1);

            int pr1 = d3d12_train_prof_begin(c, 4);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
            c->list->SetPipelineState(c->pso_rms_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, la[l].x_mid.va);
            c->list->SetComputeRootShaderResourceView(2, lp[l].rms_ffn.w.va);
            c->list->SetComputeRootUnorderedAccessView(5, la[l].x_ffn.va);
            c->list->SetComputeRootUnorderedAccessView(6, la[l].inv_ffn.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);
            d3d12_train_uav_barrier(c, la[l].x_ffn.res);
            d3d12_train_prof_end(c, pr1);

            TrainBuf* w1 = qat ? &lp[l].w1.wq : &lp[l].w1.w;
            TrainBuf* w3 = qat ? &lp[l].w3.wq : &lp[l].w3.w;
            TrainBuf* w2 = qat ? &lp[l].w2.wq : &lp[l].w2.w;
            int pg2 = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &la[l].x_ffn, w1, &la[l].h1, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &la[l].x_ffn, w3, &la[l].h3, 1.0f, 0.0f, false);
            ID3D12Resource* h13_r[2] = { la[l].h1.res, la[l].h3.res };
            d3d12_train_uav_barrier_batch(c, h13_r, 2);
            d3d12_train_prof_end(c, pg2);

            int pgl0 = d3d12_train_prof_begin(c, 5);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)(N_tok * ff);
            c->list->SetPipelineState(c->pso_glu_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, la[l].h1.va);
            c->list->SetComputeRootShaderResourceView(2, la[l].h3.va);
            c->list->SetComputeRootUnorderedAccessView(5, la[l].glu.va);
            c->list->Dispatch((uint32_t)((N_tok * ff + 255) / 256), 1, 1);
            d3d12_train_uav_barrier(c, la[l].glu.res);
            d3d12_train_prof_end(c, pgl0);

            int pg3 = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &la[l].glu, w2, x_nxt, 1.0f, 1.0f, true, &la[l].x_mid);
            d3d12_train_prof_end(c, pg3);
        }

        /* Final RMSNorm + tied lm_head + CrossEntropy */
        {
            int prf = d3d12_train_prof_begin(c, 4);
            TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
            c->list->SetPipelineState(c->pso_rms_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->x_final.va);
            c->list->SetComputeRootShaderResourceView(2, p_rms_f->w.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->x_norm.va);
            c->list->SetComputeRootUnorderedAccessView(6, rs->inv_final.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);
            d3d12_train_uav_barrier(c, rs->x_norm.res);
            d3d12_train_prof_end(c, prf);

            int pgl = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)cfg->vocab_size, (uint32_t)d, &rs->x_norm, &p_emb->w, &rs->logits, 1.0f, 0.0f);
            d3d12_train_prof_end(c, pgl);

            int pce = d3d12_train_prof_begin(c, 3);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->vocab_size; rc.f0 = 1.0f / (float)(N_tok * grad_accum);
            c->list->SetPipelineState(c->pso_ce);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_tgts.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->logits.va);
            c->list->SetComputeRootUnorderedAccessView(6, rs->losses.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);
            d3d12_train_uav_barrier(c, rs->logits.res);
            d3d12_train_prof_end(c, pce);
        }

        if (cfg->n_layers >= 8) {
            d3d12_train_sync_submit(c);
            c->alloc->Reset();
            c->list->Reset(c->alloc, nullptr);
            c->list->SetComputeRootSignature(c->rs);
        }

        /* Backward: lm_head + final RMSNorm */
        {
            int pg_b0 = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm_ex(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)cfg->vocab_size, &rs->logits, &p_emb->w, &rs->d_tmp, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 1, 0, (uint32_t)cfg->vocab_size, (uint32_t)d, (uint32_t)N_tok, &rs->logits, &rs->x_norm, &p_emb->dw, 1.0f, 1.0f, false);
            ID3D12Resource* lm_r[2] = { rs->d_tmp.res, p_emb->dw.res };
            d3d12_train_uav_barrier_batch(c, lm_r, 2);
            d3d12_train_prof_end(c, pg_b0);
        }
        d3d12_train_dispatch_zero(c, &rs->dx, (size_t)N_tok * d);
        {
            int prfb = d3d12_train_prof_begin(c, 4);
            TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
            c->list->SetPipelineState(c->pso_rms_dx);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_tmp.va);
            c->list->SetComputeRootShaderResourceView(2, rs->x_final.va);
            c->list->SetComputeRootShaderResourceView(3, p_rms_f->w.va);
            c->list->SetComputeRootShaderResourceView(4, rs->inv_final.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->dx.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);
            d3d12_train_uav_barrier(c, rs->dx.res);

            c->list->SetPipelineState(c->pso_rms_dw);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_tmp.va);
            c->list->SetComputeRootShaderResourceView(2, rs->x_final.va);
            c->list->SetComputeRootShaderResourceView(3, rs->inv_final.va);
            c->list->SetComputeRootUnorderedAccessView(5, p_rms_f->dw.va);
            c->list->Dispatch((uint32_t)((d + 15) / 16), 1, 1);
            d3d12_train_uav_barrier(c, p_rms_f->dw.res);
            d3d12_train_prof_end(c, prfb);
        }

        /* Backward layers */
        for (int32_t l = cfg->n_layers - 1; l >= 0; l--) {
            TrainBuf* wq = qat ? &lp[l].wq.wq : &lp[l].wq.w;
            TrainBuf* wk = qat ? &lp[l].wk.wq : &lp[l].wk.w;
            TrainBuf* wv = qat ? &lp[l].wv.wq : &lp[l].wv.w;
            TrainBuf* wo = qat ? &lp[l].wo.wq : &lp[l].wo.w;
            TrainBuf* w1 = qat ? &lp[l].w1.wq : &lp[l].w1.w;
            TrainBuf* w3 = qat ? &lp[l].w3.wq : &lp[l].w3.w;
            TrainBuf* w2 = qat ? &lp[l].w2.wq : &lp[l].w2.w;

            int pb0 = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm_ex(c, 0, 0, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &rs->dx, w2, &rs->d_glu, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 1, 0, (uint32_t)d, (uint32_t)ff, (uint32_t)N_tok, &rs->dx, &la[l].glu, &lp[l].w2.dw, 1.0f, dw_beta, false);
            ID3D12Resource* w2_r[2] = { rs->d_glu.res, lp[l].w2.dw.res };
            d3d12_train_uav_barrier_batch(c, w2_r, 2);
            d3d12_train_prof_end(c, pb0);

            int pgb = d3d12_train_prof_begin(c, 5);
            TrainRC rc = {}; rc.p0 = (uint32_t)(N_tok * ff);
            c->list->SetPipelineState(c->pso_glu_bwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, la[l].h1.va);
            c->list->SetComputeRootShaderResourceView(2, la[l].h3.va);
            c->list->SetComputeRootShaderResourceView(3, rs->d_glu.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->d_h1.va);
            c->list->SetComputeRootUnorderedAccessView(6, rs->d_h3.va);
            c->list->Dispatch((uint32_t)((N_tok * ff + 255) / 256), 1, 1);
            ID3D12Resource* h_r[2] = { rs->d_h1.res, rs->d_h3.res };
            d3d12_train_uav_barrier_batch(c, h_r, 2);
            d3d12_train_prof_end(c, pgb);

            int pb1 = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm_ex(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &rs->d_h1, w1, &rs->d_tmp, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 1, 0, (uint32_t)ff, (uint32_t)d, (uint32_t)N_tok, &rs->d_h1, &la[l].x_ffn, &lp[l].w1.dw, 1.0f, dw_beta, false);
            d3d12_train_uav_barrier(c, rs->d_tmp.res);
            d3d12_train_dispatch_sgemm_ex(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &rs->d_h3, w3, &rs->d_tmp, 1.0f, 1.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 1, 0, (uint32_t)ff, (uint32_t)d, (uint32_t)N_tok, &rs->d_h3, &la[l].x_ffn, &lp[l].w3.dw, 1.0f, dw_beta, false);
            ID3D12Resource* ffn_r[3] = { rs->d_tmp.res, lp[l].w1.dw.res, lp[l].w3.dw.res };
            d3d12_train_uav_barrier_batch(c, ffn_r, 3);
            d3d12_train_prof_end(c, pb1);

            int prb0 = d3d12_train_prof_begin(c, 4);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
            c->list->SetPipelineState(c->pso_rms_dx);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_tmp.va);
            c->list->SetComputeRootShaderResourceView(2, la[l].x_mid.va);
            c->list->SetComputeRootShaderResourceView(3, lp[l].rms_ffn.w.va);
            c->list->SetComputeRootShaderResourceView(4, la[l].inv_ffn.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->dx.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);

            c->list->SetPipelineState(c->pso_rms_dw);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_tmp.va);
            c->list->SetComputeRootShaderResourceView(2, la[l].x_mid.va);
            c->list->SetComputeRootShaderResourceView(3, la[l].inv_ffn.va);
            c->list->SetComputeRootUnorderedAccessView(5, lp[l].rms_ffn.dw.va);
            c->list->Dispatch((uint32_t)((d + 15) / 16), 1, 1);
            ID3D12Resource* rms_r[2] = { rs->dx.res, lp[l].rms_ffn.dw.res };
            d3d12_train_uav_barrier_batch(c, rms_r, 2);
            d3d12_train_prof_end(c, prb0);

            int pb2 = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm_ex(c, 0, 0, (uint32_t)N_tok, (uint32_t)q_dim, (uint32_t)d, &rs->dx, wo, &rs->d_h1, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 1, 0, (uint32_t)d, (uint32_t)q_dim, (uint32_t)N_tok, &rs->dx, &la[l].att_out, &lp[l].wo.dw, 1.0f, dw_beta, false);
            ID3D12Resource* wo_r[2] = { rs->d_h1.res, lp[l].wo.dw.res };
            d3d12_train_uav_barrier_batch(c, wo_r, 2);
            d3d12_train_prof_end(c, pb2);

            int pab = d3d12_train_prof_begin(c, 1);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)B; rc.p1 = (uint32_t)S; rc.p2 = (uint32_t)cfg->n_heads; rc.p3 = (uint32_t)cfg->n_kv_heads; rc.p4 = (uint32_t)cfg->head_dim;
            rc.f0 = 1.0f / sqrtf((float)cfg->head_dim);
            int use_fa_bwd = rs->use_fa_all;
            int use_att64 = ((cfg->head_dim == 64 || cfg->head_dim == 128) && c->pso_attn_dq_64 && c->pso_attn_dkv_64);
            if (use_fa_bwd) {
                uint32_t n_blk = (uint32_t)((S + 7) / 8);
                c->list->SetPipelineState(rs->use_fa32 ? c->pso_attn_dq_tile32 : c->pso_attn_dq_tile64);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, rs->d_h1.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].q.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].k.va);
                c->list->SetComputeRootShaderResourceView(4, la[l].v.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].probs.va);
                c->list->SetComputeRootUnorderedAccessView(6, rs->dq.va);
                c->list->SetComputeRootUnorderedAccessView(7, rs->d_attn_dot.va);
                c->list->SetComputeRootUnorderedAccessView(8, la[l].att_out.va);
                c->list->Dispatch((uint32_t)(B * cfg->n_heads * n_blk), 1, 1);
                d3d12_train_uav_barrier(c, rs->d_attn_dot.res);

                c->list->SetPipelineState(rs->use_fa32 ? c->pso_attn_dkv_tile32 : c->pso_attn_dkv_tile64);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, rs->d_h1.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].q.va);
                c->list->SetComputeRootShaderResourceView(3, rs->d_attn_dot.va);
                c->list->SetComputeRootShaderResourceView(4, la[l].v.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].probs.va);
                c->list->SetComputeRootUnorderedAccessView(6, rs->dk.va);
                c->list->SetComputeRootUnorderedAccessView(7, rs->dv.va);
                c->list->SetComputeRootUnorderedAccessView(8, la[l].k.va);
                c->list->Dispatch((uint32_t)(B * cfg->n_kv_heads * n_blk), 1, 1);
            } else {
                c->list->SetPipelineState(use_att64 ? c->pso_attn_dq_64 : c->pso_attn_dq);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(1, rs->d_h1.va);
                c->list->SetComputeRootShaderResourceView(2, la[l].q.va);
                c->list->SetComputeRootShaderResourceView(3, la[l].k.va);
                c->list->SetComputeRootShaderResourceView(4, la[l].v.va);
                c->list->SetComputeRootUnorderedAccessView(5, la[l].probs.va);
                c->list->SetComputeRootUnorderedAccessView(6, rs->dq.va);
                c->list->SetComputeRootUnorderedAccessView(7, rs->d_attn_dot.va);
                c->list->Dispatch(use_att64 ? (uint32_t)(N_tok * cfg->n_heads) : (uint32_t)((N_tok * cfg->n_heads + 63) / 64), 1, 1);
                d3d12_train_uav_barrier(c, rs->d_attn_dot.res);

                c->list->SetPipelineState(use_att64 ? c->pso_attn_dkv_64 : c->pso_attn_dkv);
                c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
                c->list->SetComputeRootShaderResourceView(3, rs->d_attn_dot.va);
                c->list->SetComputeRootUnorderedAccessView(6, rs->dk.va);
                c->list->SetComputeRootUnorderedAccessView(7, rs->dv.va);
                c->list->Dispatch(use_att64 ? (uint32_t)(N_tok * cfg->n_kv_heads) : (uint32_t)((N_tok * cfg->n_kv_heads + 63) / 64), 1, 1);
            }
            ID3D12Resource* qkv_a[3] = { rs->dq.res, rs->dk.res, rs->dv.res };
            d3d12_train_uav_barrier_batch(c, qkv_a, 3);
            d3d12_train_prof_end(c, pab);

            int prpb = d3d12_train_prof_begin(c, 5);
            memset(&rc, 0, sizeof(rc));
            int rope_v4b = ((half_hd & 3) == 0) ? 1 : 0;
            uint32_t rope_divb = rope_v4b ? (uint32_t)(half_hd / 4) : (uint32_t)half_hd;
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->n_heads; rc.p2 = (uint32_t)cfg->head_dim; rc.p3 = (uint32_t)S; rc.p4 = 1u; rc.p5 = (uint32_t)rope_v4b;
            c->list->SetPipelineState(c->pso_rope);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_rcos.va);
            c->list->SetComputeRootShaderResourceView(2, rs->d_rsin.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->dq.va);
            c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads * rope_divb + 63u) / 64u), 1, 1);
            rc.p1 = (uint32_t)cfg->n_kv_heads;
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootUnorderedAccessView(5, rs->dk.va);
            c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads * rope_divb + 63u) / 64u), 1, 1);
            ID3D12Resource* qk_b[2] = { rs->dq.res, rs->dk.res };
            d3d12_train_uav_barrier_batch(c, qk_b, 2);
            d3d12_train_prof_end(c, prpb);

            int pb3 = d3d12_train_prof_begin(c, 0);
            d3d12_train_dispatch_sgemm_ex(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)q_dim,  &rs->dq, wq, &rs->d_tmp, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 1, 0, (uint32_t)q_dim,  (uint32_t)d, (uint32_t)N_tok, &rs->dq, &la[l].x_att, &lp[l].wq.dw, 1.0f, dw_beta, false);
            d3d12_train_uav_barrier(c, rs->d_tmp.res);
            d3d12_train_dispatch_sgemm_ex(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)kv_dim, &rs->dk, wk, &rs->d_tmp, 1.0f, 1.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 1, 0, (uint32_t)kv_dim, (uint32_t)d, (uint32_t)N_tok, &rs->dk, &la[l].x_att, &lp[l].wk.dw, 1.0f, dw_beta, false);
            d3d12_train_uav_barrier(c, rs->d_tmp.res);
            d3d12_train_dispatch_sgemm_ex(c, 0, 0, (uint32_t)N_tok, (uint32_t)d, (uint32_t)kv_dim, &rs->dv, wv, &rs->d_tmp, 1.0f, 1.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 1, 0, (uint32_t)kv_dim, (uint32_t)d, (uint32_t)N_tok, &rs->dv, &la[l].x_att, &lp[l].wv.dw, 1.0f, dw_beta, false);
            ID3D12Resource* qkv_b[4] = { rs->d_tmp.res, lp[l].wq.dw.res, lp[l].wk.dw.res, lp[l].wv.dw.res };
            d3d12_train_uav_barrier_batch(c, qkv_b, 4);
            d3d12_train_prof_end(c, pb3);

            int prb1 = d3d12_train_prof_begin(c, 4);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
            c->list->SetPipelineState(c->pso_rms_dx);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_tmp.va);
            c->list->SetComputeRootShaderResourceView(2, la[l].x_in.va);
            c->list->SetComputeRootShaderResourceView(3, lp[l].rms_att.w.va);
            c->list->SetComputeRootShaderResourceView(4, la[l].inv_att.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->dx.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);

            c->list->SetPipelineState(c->pso_rms_dw);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_tmp.va);
            c->list->SetComputeRootShaderResourceView(2, la[l].x_in.va);
            c->list->SetComputeRootShaderResourceView(3, la[l].inv_att.va);
            c->list->SetComputeRootUnorderedAccessView(5, lp[l].rms_att.dw.va);
            c->list->Dispatch((uint32_t)((d + 15) / 16), 1, 1);
            ID3D12Resource* rms_a[2] = { rs->dx.res, lp[l].rms_att.dw.res };
            d3d12_train_uav_barrier_batch(c, rms_a, 2);
            d3d12_train_prof_end(c, prb1);

            if (cfg->d_model >= 400 && cfg->n_layers >= 10 && l == cfg->n_layers / 2) {
                d3d12_train_sync_submit(c);
                c->alloc->Reset();
                c->list->Reset(c->alloc, nullptr);
                c->list->SetComputeRootSignature(c->rs);
            }
        }

        /* Embed bwd */
        {
            int peb = d3d12_train_prof_begin(c, 5);
            TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
            c->list->SetPipelineState(c->pso_emb_bwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_toks.va);
            c->list->SetComputeRootShaderResourceView(2, rs->dx.va);
            c->list->SetComputeRootUnorderedAccessView(5, p_emb->dw.va);
            c->list->Dispatch((uint32_t)((N_tok * d + 63) / 64), 1, 1);
            d3d12_train_uav_barrier(c, p_emb->dw.res);
            d3d12_train_prof_end(c, peb);
        }
        if (!coalesced_bwd_opt || ga < ga_gpu - 1) {
            d3d12_train_sync_submit(c);
            d3d12_train_readback_stage_sync(c, rs->stage_rb, &rs->losses, (size_t)N_tok * sizeof(float), rs->h_loss);
            double lsum = 0.0;
            for (int i = 0; i < N_tok; i++) lsum += rs->h_loss[i];
            gpu_loss_sum += lsum / (double)N_tok;
        }
    }
    return gpu_loss_sum;
}
