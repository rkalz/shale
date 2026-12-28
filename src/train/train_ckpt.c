#include "train/train_internal.h"

#if SIL_HAVE_OPENCL

void train_read_weights_to_model(TrainOcl* ocl, TrainParam* p_emb, TrainParam* p_rms_final,
                                  TrainLayer* tlayers, SilModel* m) {
    int L = m->cfg.n_layers;
    g_ocl.clEnqueueReadBuffer(ocl->queue, p_emb->w, CL_TRUE, 0, p_emb->elems * sizeof(float), m->token_emb, 0, NULL, NULL);
    memcpy(m->lm_head.f32, m->token_emb, p_emb->elems * sizeof(float));
    g_ocl.clEnqueueReadBuffer(ocl->queue, p_rms_final->w, CL_TRUE, 0, p_rms_final->elems * sizeof(float), m->rms_final, 0, NULL, NULL);
    for (int l = 0; l < L; l++) {
        TrainLayer* TL = &tlayers[l];
        SilLayer* SL = &m->layers[l];
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->rms_att.w, CL_TRUE, 0, TL->rms_att.elems * sizeof(float), SL->rms_att, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->rms_ffn.w, CL_TRUE, 0, TL->rms_ffn.elems * sizeof(float), SL->rms_ffn, 0, NULL, NULL);
        if (m->cfg.use_subln) {
            g_ocl.clEnqueueReadBuffer(ocl->queue, TL->rms_sub_att.w, CL_TRUE, 0, TL->rms_sub_att.elems * sizeof(float), SL->rms_sub_att, 0, NULL, NULL);
            g_ocl.clEnqueueReadBuffer(ocl->queue, TL->rms_sub_ffn.w, CL_TRUE, 0, TL->rms_sub_ffn.elems * sizeof(float), SL->rms_sub_ffn, 0, NULL, NULL);
        }
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->wq.w, CL_TRUE, 0, TL->wq.elems * sizeof(float), SL->wq.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->wk.w, CL_TRUE, 0, TL->wk.elems * sizeof(float), SL->wk.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->wv.w, CL_TRUE, 0, TL->wv.elems * sizeof(float), SL->wv.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->wo.w, CL_TRUE, 0, TL->wo.elems * sizeof(float), SL->wo.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->w1.w, CL_TRUE, 0, TL->w1.elems * sizeof(float), SL->w1.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->w3.w, CL_TRUE, 0, TL->w3.elems * sizeof(float), SL->w3.f32, 0, NULL, NULL);
        g_ocl.clEnqueueReadBuffer(ocl->queue, TL->w2.w, CL_TRUE, 0, TL->w2.elems * sizeof(float), SL->w2.f32, 0, NULL, NULL);
    }
}

static int ckpt_write_param(FILE* f, TrainOcl* ocl, const TrainParam* p, float* tmp_buf) {
    size_t bytes = p->elems * sizeof(float);
    cl_mem bufs[3] = { p->w, p->m, p->v };
    for (int i = 0; i < 3; i++) {
        g_ocl.clEnqueueReadBuffer(ocl->queue, bufs[i], CL_TRUE, 0, bytes, tmp_buf, 0, NULL, NULL);
        if (fwrite(tmp_buf, sizeof(float), p->elems, f) != p->elems) return -1;
    }
    return 0;
}

static int ckpt_read_param(FILE* f, TrainOcl* ocl, TrainParam* p, float* tmp_buf) {
    size_t bytes = p->elems * sizeof(float);
    cl_mem bufs[3] = { p->w, p->m, p->v };
    for (int i = 0; i < 3; i++) {
        if (fread(tmp_buf, sizeof(float), p->elems, f) != p->elems) return -1;
        g_ocl.clEnqueueWriteBuffer(ocl->queue, bufs[i], CL_TRUE, 0, bytes, tmp_buf, 0, NULL, NULL);
    }
    return 0;
}

int train_save_checkpoint(const char* prefix, TrainOcl* ocl, const SilConfig* cfg,
                           int step, int total_steps, int qat, int lr_sched, uint32_t rng,
                           double best_val_loss, double elapsed_sec,
                           TrainParam* p_emb, TrainParam* p_rms_final, TrainLayer* tlayers,
                           float* stage, int quiet) {
    if (!prefix) return 0;
    char tmp_path[512], dst_path[512];
    snprintf(tmp_path, sizeof(tmp_path), "%s.silckpt.tmp", prefix);
    snprintf(dst_path, sizeof(dst_path), "%s.silckpt", prefix);

    g_ocl.clFinish(ocl->queue);
    FILE* f = fopen(tmp_path, "wb");
    if (!f) { fprintf(stderr, "[CKPT] Cannot open %s for writing\n", tmp_path); return -1; }

    SilCkptHeader hdr = {0};
    hdr.magic = SIL_CKPT_MAGIC;
    hdr.version = SIL_CKPT_VERSION;
    hdr.cfg = *cfg;
    hdr.step = step;
    hdr.total_steps = total_steps;
    hdr.qat_t158 = qat;
    hdr.lr_sched = lr_sched;
    hdr.rng_state = rng;
    hdr.best_val_loss = best_val_loss;
    hdr.total_elapsed_sec = elapsed_sec;

    int err = (fwrite(&hdr, sizeof(hdr), 1, f) != 1);
    if (!err) err |= ckpt_write_param(f, ocl, p_emb, stage);
    if (!err) err |= ckpt_write_param(f, ocl, p_rms_final, stage);
    for (int l = 0; l < cfg->n_layers && !err; l++) {
        err |= ckpt_write_param(f, ocl, &tlayers[l].rms_att, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].rms_ffn, stage);
        if (cfg->use_subln) {
            err |= ckpt_write_param(f, ocl, &tlayers[l].rms_sub_att, stage);
            err |= ckpt_write_param(f, ocl, &tlayers[l].rms_sub_ffn, stage);
        }
        err |= ckpt_write_param(f, ocl, &tlayers[l].wq, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].wk, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].wv, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].wo, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].w1, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].w3, stage);
        err |= ckpt_write_param(f, ocl, &tlayers[l].w2, stage);
    }
    fflush(f);
    fclose(f);
    if (err || sil_atomic_replace_file(tmp_path, dst_path) != 0) {
        fprintf(stderr, "[CKPT] Failed to commit checkpoint %s\n", dst_path);
        return -1;
    }
    if (!quiet) {
        printf("[CKPT] Saved step %d/%d -> %s (%.1fs elapsed)\n", step, total_steps, dst_path, elapsed_sec);
        fflush(stdout);
    }
    return 0;
}

int train_load_checkpoint(const char* path, TrainOcl* ocl, const SilConfig* cfg,
                           int* out_step, uint32_t* out_rng, double* out_best_val, double* out_elapsed,
                           TrainParam* p_emb, TrainParam* p_rms_final, TrainLayer* tlayers, float* stage) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[CKPT] Cannot open checkpoint %s\n", path); return -1; }
    SilCkptHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != SIL_CKPT_MAGIC || hdr.version != SIL_CKPT_VERSION) {
        fprintf(stderr, "[CKPT] Invalid checkpoint header in %s\n", path);
        fclose(f);
        return -1;
    }
    if (hdr.cfg.vocab_size != cfg->vocab_size || hdr.cfg.d_model != cfg->d_model ||
        hdr.cfg.n_layers != cfg->n_layers || hdr.cfg.n_heads != cfg->n_heads ||
        hdr.cfg.n_kv_heads != cfg->n_kv_heads || hdr.cfg.head_dim != cfg->head_dim ||
        hdr.cfg.d_ff != cfg->d_ff || hdr.cfg.use_subln != cfg->use_subln ||
        hdr.cfg.arch_flags != cfg->arch_flags) {
        fprintf(stderr, "[CKPT] Config mismatch in %s!\n", path);
        fclose(f);
        return -1;
    }
    int err = 0;
    err |= ckpt_read_param(f, ocl, p_emb, stage);
    err |= ckpt_read_param(f, ocl, p_rms_final, stage);
    for (int l = 0; l < cfg->n_layers && !err; l++) {
        err |= ckpt_read_param(f, ocl, &tlayers[l].rms_att, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].rms_ffn, stage);
        if (cfg->use_subln) {
            err |= ckpt_read_param(f, ocl, &tlayers[l].rms_sub_att, stage);
            err |= ckpt_read_param(f, ocl, &tlayers[l].rms_sub_ffn, stage);
        }
        err |= ckpt_read_param(f, ocl, &tlayers[l].wq, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].wk, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].wv, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].wo, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].w1, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].w3, stage);
        err |= ckpt_read_param(f, ocl, &tlayers[l].w2, stage);
    }
    fclose(f);
    if (err) {
        fprintf(stderr, "[CKPT] Truncated checkpoint data in %s\n", path);
        return -1;
    }
    g_ocl.clFinish(ocl->queue);
    *out_step = hdr.step;
    *out_rng = hdr.rng_state;
    *out_best_val = hdr.best_val_loss;
    *out_elapsed = hdr.total_elapsed_sec;
    printf("[CKPT] Resumed from %s at step %d (best_val=%.4f, prior=%.1fs)\n",
           path, hdr.step, hdr.best_val_loss, hdr.total_elapsed_sec);
    fflush(stdout);
    return 0;
}

void train_append_eval_csv(const char* prefix, int step, float train_loss, const SilEvalResult* er, float lr, double elapsed) {
    if (!prefix) return;
    char csv_path[512];
    snprintf(csv_path, sizeof(csv_path), "%s_metrics.csv", prefix);
    int need_header = 0;
    FILE* test = fopen(csv_path, "rb");
    if (!test) need_header = 1;
    else fclose(test);

    FILE* f = fopen(csv_path, "ab");
    if (!f) return;
    if (need_header) {
        fprintf(f, "step,train_loss,val_loss,ppl,top1_pct,top5_pct,blimp_ok,cloze_ok,lr,elapsed_sec\n");
    }
    fprintf(f, "%d,%.6f,%.6f,%.4f,%.2f,%.2f,%d,%d,%.6e,%.2f\n",
            step, train_loss, er->val_loss, er->ppl, er->top1_pct, er->top5_pct,
            er->blimp_ok, er->cloze_ok, lr, elapsed);
    fclose(f);
}


void train_sample_microbatches(const SilTrainOpts* opts, const int32_t* tokens, size_t n_tokens,
                               size_t max_start, int B, int S, int grad_accum, size_t N_tok,
                               uint32_t* rng_io, int32_t* h_in_all, int32_t* h_tgt_all,
                               int32_t* h_doc_all, int* active_tgts_all) {
    uint32_t rng = *rng_io;
    for (int ga = 0; ga < grad_accum; ga++) {
        int32_t* h_in  = h_in_all  + (size_t)ga * N_tok;
        int32_t* h_tgt = h_tgt_all + (size_t)ga * N_tok;
        int32_t* h_doc = h_doc_all + (size_t)ga * N_tok;
        int active_tgts = 0;
        if (opts->orpo_mode && opts->orpo_w_in && opts->orpo_l_in && opts->orpo_n_pairs > 0) {
            for (int b = 0; b < B; b += 2) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                size_t ex = rng % opts->orpo_n_pairs;
                const int32_t* wi = opts->orpo_w_in  + ex * (size_t)S;
                const int32_t* wt = opts->orpo_w_tgt + ex * (size_t)S;
                const int32_t* li = opts->orpo_l_in  + ex * (size_t)S;
                const int32_t* lt = opts->orpo_l_tgt + ex * (size_t)S;
                for (int s = 0; s < S; s++) {
                    h_in[b * S + s]        = wi[s];
                    h_tgt[b * S + s]       = wt[s];
                    h_doc[b * S + s]       = 0;
                    h_in[(b + 1) * S + s]  = li[s];
                    h_tgt[(b + 1) * S + s] = lt[s];
                    h_doc[(b + 1) * S + s] = 0;
                    if (wt[s] >= 0) active_tgts++;
                    if (lt[s] >= 0) active_tgts++;
                }
            }
        } else if (opts->sft_mode && opts->sft_in && opts->sft_tgt && opts->sft_n_seqs > 0) {
            for (int b = 0; b < B; b++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                size_t ex = rng % opts->sft_n_seqs;
                const int32_t* si = opts->sft_in  + ex * (size_t)S;
                const int32_t* st = opts->sft_tgt + ex * (size_t)S;
                for (int s = 0; s < S; s++) {
                    int32_t t = st[s];
                    h_in[b * S + s]  = si[s];
                    h_tgt[b * S + s] = t;
                    h_doc[b * S + s] = 0;
                    if (t >= 0) active_tgts++;
                }
            }
        } else {
            for (int b = 0; b < B; b++) {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                size_t st_idx = (max_start > 1) ? (rng % max_start) : 0;
                int32_t did = 0;
                for (int s = 0; s < S; s++) {
                    size_t p = (st_idx + (size_t)s) % (n_tokens - 1);
                    int32_t tok = tokens[p];
                    int32_t tgt = tokens[p + 1];
                    h_in[b * S + s]  = tok;
                    h_doc[b * S + s] = did;
                    if (opts->eot_id >= 0 && tok == opts->eot_id) {
                        h_tgt[b * S + s] = -1;
                        did++;
                    } else {
                        h_tgt[b * S + s] = tgt;
                        active_tgts++;
                    }
                }
            }
        }
        if (active_tgts < 1) active_tgts = 1;
        active_tgts_all[ga] = active_tgts;
    }

    *rng_io = rng;
}

void train_run_eval_and_ckpt(TrainOcl* ocl, TrainDevCtx* nv, const SilConfig* fcfg,
                             const SilTrainOpts* opts, SilModel* m, int step, int qat,
                             int eval_due, int ckpt_due, float last_loss, float lr,
                             uint32_t rng, double* best_val_loss, int* no_improve,
                             double prior_elapsed, double t_start, double* overhead_sec,
                             float* ckpt_stage) {
    if (eval_due) {
        double ov0 = t_now();
        g_ocl.clFinish(ocl->queue);
        train_read_weights_to_model(ocl, &nv->p_emb, &nv->p_rms_final, nv->tlayers, m);
        SilModel* eval_m = qat ? sil_model_quantize(m, SIL_QUANT_T158) : m;
        SilEvalResult er;
        if (eval_model_cpu(eval_m, opts->bpe, opts->corpus_path, &er) == 0) {
            int improved = (er.val_loss < (*best_val_loss));
            if (improved) {
                (*best_val_loss) = er.val_loss;
                (*no_improve) = 0;
            } else {
                (*no_improve)++;
            }
            double train_elapsed = prior_elapsed + ((t_now() - t_start) - (*overhead_sec));
            printf("[EVAL-MID] step %4d/%d | ValLoss=%.4f | PPL=%6.2f | BPB=%5.3f | Top1=%5.1f%% | Top5=%5.1f%% | BLiMP=%2d/24 | Cloze=%2d/24 | Gen64=%2d/64 | best=%.4f\n",
                   step, opts->steps, er.val_loss, er.ppl, er.bpb, er.top1_pct, er.top5_pct,
                   er.blimp_ok, er.cloze_ok, er.gen64_ok, (*best_val_loss));
            fflush(stdout);
            train_append_eval_csv(opts->out_prefix, step, last_loss, &er, lr, train_elapsed);

            if (improved && opts->out_prefix) {
                char p_fp32[512], p_t158[512];
                snprintf(p_fp32, sizeof(p_fp32), "%s_best_fp32.sil", opts->out_prefix);
                snprintf(p_t158, sizeof(p_t158), "%s_best_t158.sil", opts->out_prefix);
                sil_model_save(m, p_fp32);
                SilModel* best_t = qat ? eval_m : sil_model_quantize(m, SIL_QUANT_T158);
                sil_model_save(best_t, p_t158);
                if (!qat) sil_model_free(best_t);
                printf("[CKPT] New best model saved -> %s (ValLoss=%.4f)\n", p_t158, (*best_val_loss));
                fflush(stdout);
            } else if ((*no_improve) >= 3) {
                printf("[EVAL-ADVISORY] ValLoss has not improved for %d consecutive evals (diminishing returns / overfitting signal).\n", (*no_improve));
                fflush(stdout);
            }
        }
        if (eval_m != m) sil_model_free(eval_m);
        (*overhead_sec) += (t_now() - ov0);
    }

    if (ckpt_due) {
        double ov0 = t_now();
        double total_elapsed = prior_elapsed + ((t_now() - t_start) - (*overhead_sec));
        train_save_checkpoint(opts->out_prefix, ocl, fcfg, step, opts->steps, qat, opts->lr_sched, rng,
                        (*best_val_loss), total_elapsed, &nv->p_emb, &nv->p_rms_final, nv->tlayers, ckpt_stage, 0);
        (*overhead_sec) += (t_now() - ov0);
    }
}

#endif /* SIL_HAVE_OPENCL */
