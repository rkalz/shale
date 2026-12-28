#include "backends/d3d12/d3d12_train_internal.hpp"

#include <math.h>
#include <stdio.h>
#include <string.h>

void d3d12_train_save_ckpt(D3d12TrainRunState* rs, const char* out_prefix, float* ckpt_tmp,
                           int cur_step, int tot_steps, int lr_sched, uint32_t rng,
                           double best_val_loss, double prior_elapsed) {
    if (!out_prefix || !ckpt_tmp) return;
    char tmp_p[512], dst_p[512];
    snprintf(tmp_p, sizeof(tmp_p), "%s.silckpt.tmp", out_prefix);
    snprintf(dst_p, sizeof(dst_p), "%s.silckpt", out_prefix);
    FILE* f = fopen(tmp_p, "wb");
    if (!f) return;
    D3d12CkptHeader hdr = {};
    hdr.magic = D3D12_CKPT_MAGIC;
    hdr.version = D3D12_CKPT_VERSION;
    hdr.cfg = rs->use_cfg;
    hdr.step = cur_step;
    hdr.total_steps = tot_steps;
    hdr.qat_t158 = rs->qat;
    hdr.lr_sched = lr_sched;
    hdr.rng_state = rng;
    hdr.best_val_loss = best_val_loss;
    hdr.total_elapsed_sec = prior_elapsed;
    int err = (fwrite(&hdr, sizeof(hdr), 1, f) != 1);
    if (!err) err |= d3d12_train_write_ckpt_param(f, rs->c, rs->p_emb, ckpt_tmp);
    if (!err) err |= d3d12_train_write_ckpt_param(f, rs->c, rs->p_rms_f, ckpt_tmp);
    for (int32_t l = 0; l < rs->cfg->n_layers && !err; l++) {
        err |= d3d12_train_write_ckpt_param(f, rs->c, &rs->lp[l].rms_att, ckpt_tmp);
        err |= d3d12_train_write_ckpt_param(f, rs->c, &rs->lp[l].rms_ffn, ckpt_tmp);
        err |= d3d12_train_write_ckpt_param(f, rs->c, &rs->lp[l].wq, ckpt_tmp);
        err |= d3d12_train_write_ckpt_param(f, rs->c, &rs->lp[l].wk, ckpt_tmp);
        err |= d3d12_train_write_ckpt_param(f, rs->c, &rs->lp[l].wv, ckpt_tmp);
        err |= d3d12_train_write_ckpt_param(f, rs->c, &rs->lp[l].wo, ckpt_tmp);
        err |= d3d12_train_write_ckpt_param(f, rs->c, &rs->lp[l].w1, ckpt_tmp);
        err |= d3d12_train_write_ckpt_param(f, rs->c, &rs->lp[l].w3, ckpt_tmp);
        err |= d3d12_train_write_ckpt_param(f, rs->c, &rs->lp[l].w2, ckpt_tmp);
    }
    fflush(f);
    fclose(f);
    if (!err && sil_atomic_replace_file(tmp_p, dst_p) == 0) {
        printf("[CKPT] Saved step %d/%d -> %s\n", cur_step, tot_steps, dst_p);
        fflush(stdout);
    } else {
        remove(tmp_p);
    }
}

int d3d12_train_resume_ckpt(D3d12TrainRunState* rs, const char* resume_path, float* ckpt_tmp,
                            int* out_step, uint32_t* io_rng, double* out_best_val, double* out_elapsed) {
    if (!resume_path || !resume_path[0] || !ckpt_tmp) return 0;
    FILE* f = fopen(resume_path, "rb");
    if (!f) return 0;
    D3d12CkptHeader hdr = {};
    int resumed = 0;
    if (fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.magic == D3D12_CKPT_MAGIC && hdr.version == D3D12_CKPT_VERSION &&
        hdr.cfg.vocab_size == rs->cfg->vocab_size && hdr.cfg.d_model == rs->cfg->d_model &&
        hdr.cfg.n_layers == rs->cfg->n_layers && hdr.cfg.d_ff == rs->cfg->d_ff) {
        int err = 0;
        err |= d3d12_train_read_ckpt_param(f, rs->c, rs->p_emb, ckpt_tmp);
        err |= d3d12_train_read_ckpt_param(f, rs->c, rs->p_rms_f, ckpt_tmp);
        for (int32_t l = 0; l < rs->cfg->n_layers && !err; l++) {
            err |= d3d12_train_read_ckpt_param(f, rs->c, &rs->lp[l].rms_att, ckpt_tmp);
            err |= d3d12_train_read_ckpt_param(f, rs->c, &rs->lp[l].rms_ffn, ckpt_tmp);
            err |= d3d12_train_read_ckpt_param(f, rs->c, &rs->lp[l].wq, ckpt_tmp);
            err |= d3d12_train_read_ckpt_param(f, rs->c, &rs->lp[l].wk, ckpt_tmp);
            err |= d3d12_train_read_ckpt_param(f, rs->c, &rs->lp[l].wv, ckpt_tmp);
            err |= d3d12_train_read_ckpt_param(f, rs->c, &rs->lp[l].wo, ckpt_tmp);
            err |= d3d12_train_read_ckpt_param(f, rs->c, &rs->lp[l].w1, ckpt_tmp);
            err |= d3d12_train_read_ckpt_param(f, rs->c, &rs->lp[l].w3, ckpt_tmp);
            err |= d3d12_train_read_ckpt_param(f, rs->c, &rs->lp[l].w2, ckpt_tmp);
        }
        if (!err) {
            *out_step = hdr.step;
            *io_rng = hdr.rng_state ? hdr.rng_state : *io_rng;
            *out_best_val = hdr.best_val_loss;
            *out_elapsed = hdr.total_elapsed_sec;
            resumed = 1;
            printf("[CKPT] Resumed from %s at step %d (best_val=%.4f)\n",
                   resume_path, hdr.step, hdr.best_val_loss);
            fflush(stdout);
        }
    }
    fclose(f);
    return resumed;
}

void d3d12_train_eval_val(D3d12TrainRunState* rs, int cur_step, double* io_best_val_loss) {
    if (rs->n_val_toks < (size_t)rs->S + 2u) return;
    D3d12TrainCtx* c = rs->c;
    const SilConfig* cfg = rs->cfg;
    int B = rs->B, S = rs->S, N_tok = rs->N_tok;
    int d = rs->d, ff = rs->ff, q_dim = rs->q_dim, kv_dim = rs->kv_dim, half_hd = rs->half_hd, qat = rs->qat;
    const int n_win = 8;
    double vsum = 0.0;
    for (int w = 0; w < n_win; w++) {
        int32_t* hi = rs->h_in_all;
        int32_t* ht = rs->h_tgt_all;
        for (int b = 0; b < B; b++) {
            size_t span = rs->n_val_toks - (size_t)S - 1u;
            size_t off = ((size_t)(w * B + b) * span) / (size_t)(n_win * B);
            for (int s = 0; s < S; s++) {
                hi[b * S + s] = rs->val_toks[off + (size_t)s];
                ht[b * S + s] = rs->val_toks[off + (size_t)s + 1u];
            }
        }
        d3d12_train_upload_stage_sync(c, rs->stage_up, hi, (size_t)N_tok * sizeof(int32_t), &rs->d_toks);
        d3d12_train_upload_stage_sync(c, rs->stage_up, ht, (size_t)N_tok * sizeof(int32_t), &rs->d_tgts);
        c->alloc->Reset();
        c->list->Reset(c->alloc, nullptr);
        c->list->SetComputeRootSignature(c->rs);
        {
            TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d;
            c->list->SetPipelineState(c->pso_emb_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->p_emb->w.va);
            c->list->SetComputeRootShaderResourceView(2, rs->d_toks.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->la[0].x_in.va);
            c->list->Dispatch((uint32_t)((N_tok * d + 63) / 64), 1, 1);
            d3d12_train_uav_barrier(c, rs->la[0].x_in.res);
        }
        for (int32_t l = 0; l < cfg->n_layers; l++) {
            TrainBuf* x_cur = &rs->la[l].x_in;
            TrainBuf* x_nxt = (l + 1 < cfg->n_layers) ? &rs->la[l + 1].x_in : &rs->x_final;
            TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
            c->list->SetPipelineState(c->pso_rms_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, x_cur->va);
            c->list->SetComputeRootShaderResourceView(2, rs->lp[l].rms_att.w.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->la[l].x_att.va);
            c->list->SetComputeRootUnorderedAccessView(6, rs->la[l].inv_att.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);
            d3d12_train_uav_barrier(c, rs->la[l].x_att.res);
            TrainBuf* wq = qat ? &rs->lp[l].wq.wq : &rs->lp[l].wq.w;
            TrainBuf* wk = qat ? &rs->lp[l].wk.wq : &rs->lp[l].wk.w;
            TrainBuf* wv = qat ? &rs->lp[l].wv.wq : &rs->lp[l].wv.w;
            TrainBuf* wo = qat ? &rs->lp[l].wo.wq : &rs->lp[l].wo.w;
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)q_dim, (uint32_t)d, &rs->la[l].x_att, wq, &rs->la[l].q, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &rs->la[l].x_att, wk, &rs->la[l].k, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)kv_dim, (uint32_t)d, &rs->la[l].x_att, wv, &rs->la[l].v, 1.0f, 0.0f, false);
            ID3D12Resource* qkv_r[3] = { rs->la[l].q.res, rs->la[l].k.res, rs->la[l].v.res };
            d3d12_train_uav_barrier_batch(c, qkv_r, 3);
            memset(&rc, 0, sizeof(rc));
            int rope_v4 = ((half_hd & 3) == 0) ? 1 : 0;
            uint32_t rope_div = rope_v4 ? (uint32_t)(half_hd / 4) : (uint32_t)half_hd;
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->n_heads; rc.p2 = (uint32_t)cfg->head_dim; rc.p3 = (uint32_t)S; rc.p4 = 0u; rc.p5 = (uint32_t)rope_v4;
            c->list->SetPipelineState(c->pso_rope);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_rcos.va);
            c->list->SetComputeRootShaderResourceView(2, rs->d_rsin.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->la[l].q.va);
            c->list->Dispatch((uint32_t)((N_tok * cfg->n_heads * rope_div + 63u) / 64u), 1, 1);
            rc.p1 = (uint32_t)cfg->n_kv_heads;
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootUnorderedAccessView(5, rs->la[l].k.va);
            c->list->Dispatch((uint32_t)((N_tok * cfg->n_kv_heads * rope_div + 63u) / 64u), 1, 1);
            ID3D12Resource* qk_r[2] = { rs->la[l].q.res, rs->la[l].k.res };
            d3d12_train_uav_barrier_batch(c, qk_r, 2);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)B; rc.p1 = (uint32_t)S; rc.p2 = (uint32_t)cfg->n_heads; rc.p3 = (uint32_t)cfg->n_kv_heads; rc.p4 = (uint32_t)cfg->head_dim;
            rc.f0 = 1.0f / sqrtf((float)cfg->head_dim);
            int use_fa = rs->use_fa_all;
            int use_att64 = ((cfg->head_dim == 64 || cfg->head_dim == 128) && c->pso_attn_fwd_64);
            c->list->SetPipelineState(use_fa ? (rs->use_fa32 ? c->pso_attn_fwd_tile32 : c->pso_attn_fwd_tile64)
                                             : (use_att64 ? c->pso_attn_fwd_64 : c->pso_attn_fwd));
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->la[l].q.va);
            c->list->SetComputeRootShaderResourceView(2, rs->la[l].k.va);
            c->list->SetComputeRootShaderResourceView(3, rs->la[l].v.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->la[l].att_out.va);
            c->list->SetComputeRootUnorderedAccessView(6, rs->la[l].probs.va);
            c->list->Dispatch(use_fa ? (uint32_t)(B * cfg->n_heads * ((S + 7) / 8))
                                     : (use_att64 ? (uint32_t)(N_tok * cfg->n_heads) : (uint32_t)((N_tok * cfg->n_heads + 63) / 64)), 1, 1);
            d3d12_train_uav_barrier(c, rs->la[l].att_out.res);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)q_dim, &rs->la[l].att_out, wo, &rs->la[l].x_mid, 1.0f, 1.0f, true, x_cur);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
            c->list->SetPipelineState(c->pso_rms_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->la[l].x_mid.va);
            c->list->SetComputeRootShaderResourceView(2, rs->lp[l].rms_ffn.w.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->la[l].x_ffn.va);
            c->list->SetComputeRootUnorderedAccessView(6, rs->la[l].inv_ffn.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);
            d3d12_train_uav_barrier(c, rs->la[l].x_ffn.res);
            TrainBuf* w1 = qat ? &rs->lp[l].w1.wq : &rs->lp[l].w1.w;
            TrainBuf* w3 = qat ? &rs->lp[l].w3.wq : &rs->lp[l].w3.w;
            TrainBuf* w2 = qat ? &rs->lp[l].w2.wq : &rs->lp[l].w2.w;
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &rs->la[l].x_ffn, w1, &rs->la[l].h1, 1.0f, 0.0f, false);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)ff, (uint32_t)d, &rs->la[l].x_ffn, w3, &rs->la[l].h3, 1.0f, 0.0f, false);
            ID3D12Resource* h13_r[2] = { rs->la[l].h1.res, rs->la[l].h3.res };
            d3d12_train_uav_barrier_batch(c, h13_r, 2);
            memset(&rc, 0, sizeof(rc)); rc.p0 = (uint32_t)(N_tok * ff);
            c->list->SetPipelineState(c->pso_glu_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->la[l].h1.va);
            c->list->SetComputeRootShaderResourceView(2, rs->la[l].h3.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->la[l].glu.va);
            c->list->Dispatch((uint32_t)((N_tok * ff + 255) / 256), 1, 1);
            d3d12_train_uav_barrier(c, rs->la[l].glu.res);
            d3d12_train_dispatch_sgemm_ex(c, 0, 1, (uint32_t)N_tok, (uint32_t)d, (uint32_t)ff, &rs->la[l].glu, w2, x_nxt, 1.0f, 1.0f, true, &rs->la[l].x_mid);
        }
        {
            TrainRC rc = {}; rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)d; rc.f0 = cfg->rms_eps;
            c->list->SetPipelineState(c->pso_rms_fwd);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->x_final.va);
            c->list->SetComputeRootShaderResourceView(2, rs->p_rms_f->w.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->x_norm.va);
            c->list->SetComputeRootUnorderedAccessView(6, rs->inv_final.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);
            d3d12_train_uav_barrier(c, rs->x_norm.res);
            d3d12_train_dispatch_sgemm(c, 0, 1, (uint32_t)N_tok, (uint32_t)cfg->vocab_size, (uint32_t)d, &rs->x_norm, &rs->p_emb->w, &rs->logits, 1.0f, 0.0f);
            memset(&rc, 0, sizeof(rc));
            rc.p0 = (uint32_t)N_tok; rc.p1 = (uint32_t)cfg->vocab_size; rc.f0 = 0.0f;
            c->list->SetPipelineState(c->pso_ce);
            c->list->SetComputeRoot32BitConstants(0, 8, &rc, 0);
            c->list->SetComputeRootShaderResourceView(1, rs->d_tgts.va);
            c->list->SetComputeRootUnorderedAccessView(5, rs->logits.va);
            c->list->SetComputeRootUnorderedAccessView(6, rs->losses.va);
            c->list->Dispatch((uint32_t)N_tok, 1, 1);
            d3d12_train_uav_barrier(c, rs->losses.res);
        }
        d3d12_train_sync_submit(c);
        d3d12_train_readback_stage_sync(c, rs->stage_rb, &rs->losses, (size_t)N_tok * sizeof(float), rs->h_loss);
        double lsum = 0.0;
        for (int i = 0; i < N_tok; i++) lsum += rs->h_loss[i];
        vsum += lsum / (double)N_tok;
    }
    float vloss = (float)(vsum / (double)n_win);
    float vppl = expf(vloss > 20.0f ? 20.0f : vloss);
    if ((double)vloss < *io_best_val_loss) *io_best_val_loss = (double)vloss;
    d3d12_train_set_val_stats(vloss, vppl, (float)*io_best_val_loss);
    printf("[D3D12-VAL] step %4d | val_loss=%.4f | val_ppl=%.2f | best=%.4f\n",
           cur_step, vloss, vppl, *io_best_val_loss);
    fflush(stdout);
}
