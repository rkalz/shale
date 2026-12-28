#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

static std::vector<int> g_vk_kept_steps;
static char g_vk_kept_prefix[448] = {};

DWORD WINAPI vk_ckpt_writer_thread(LPVOID param) {
    VkAsyncCkptJob* job = (VkAsyncCkptJob*)param;
    char tmp_ck[512], dst_ck[512];
    snprintf(tmp_ck, sizeof(tmp_ck), "%s.silckpt.tmp", job->prefix);
    snprintf(dst_ck, sizeof(dst_ck), "%s.silckpt", job->prefix);
    FILE* f = fopen(tmp_ck, "wb");
    int ck_ok = 0;
    if (f) {
        ck_ok = (fwrite(&job->hdr, sizeof(VkCkptHdr), 1, f) == 1 &&
                 fwrite(job->opt_blob, 1, job->opt_bytes, f) == job->opt_bytes);
        fflush(f);
        fclose(f);
        if (ck_ok) ck_ok = (sil_atomic_replace_file(tmp_ck, dst_ck) == 0);
    }
    char tmp_m[512], dst_m[512];
    snprintf(tmp_m, sizeof(tmp_m), "%s_ckpt_fp32.sil.tmp", job->prefix);
    snprintf(dst_m, sizeof(dst_m), "%s_ckpt_fp32.sil", job->prefix);
    int m_ok = 0;
    if (job->fp32_model && sil_model_save(job->fp32_model, tmp_m) == 0) {
        m_ok = (sil_atomic_replace_file(tmp_m, dst_m) == 0);
        if (m_ok && job->ckpt_keep > 0) {
            if (strcmp(g_vk_kept_prefix, job->prefix) != 0) {
                g_vk_kept_steps.clear();
                snprintf(g_vk_kept_prefix, sizeof(g_vk_kept_prefix), "%s", job->prefix);
            }
            char tmp_s[544], dst_s[544];
            snprintf(tmp_s, sizeof(tmp_s), "%s_ckpt_fp32_s%06d.sil.tmp", job->prefix, job->hdr.step);
            snprintf(dst_s, sizeof(dst_s), "%s_ckpt_fp32_s%06d.sil", job->prefix, job->hdr.step);
            if (sil_model_save(job->fp32_model, tmp_s) == 0 && sil_atomic_replace_file(tmp_s, dst_s) == 0) {
                g_vk_kept_steps.push_back(job->hdr.step);
                while ((int)g_vk_kept_steps.size() > job->ckpt_keep) {
                    int old_s = g_vk_kept_steps.front();
                    g_vk_kept_steps.erase(g_vk_kept_steps.begin());
                    char old_p[544];
                    snprintf(old_p, sizeof(old_p), "%s_ckpt_fp32_s%06d.sil", job->prefix, old_s);
                    remove(old_p);
                }
            }
        }
    }
    if (ck_ok || m_ok) {
        printf("  [CKPT]     Saved async %s + %s (step %d)\n",
               ck_ok ? dst_ck : "(err)", m_ok ? dst_m : "(err)", job->hdr.step);
        fflush(stdout);
    }
    if (job->fp32_model) sil_model_free(job->fp32_model);
    free(job->opt_blob);
    delete job;
    return 0;
}

SilModel* export_vk_fp32_model(VkTrCtx& ctx, const SilConfig* cfg, const SilMoeConfig* moe_cfg, int tied,
                               VkParam& p_emb, VkParam& p_rms_f, VkParam& p_ar_final, VkParam& p_lm, VkLayer* layers) {
    SilConfig out_cfg = *cfg;
    out_cfg.quant_type = SIL_QUANT_FP32;
    SilModel* out = (out_cfg.arch_flags & SIL_FLAG_MOE) ? sil_model_create_moe(&out_cfg, moe_cfg) : sil_model_create(&out_cfg);
    if (!out) return nullptr;
    ctx.download(&p_emb.w, out->token_emb, (VkDeviceSize)p_emb.n * 4ULL);
    ctx.download(&p_rms_f.w, out->rms_final, (VkDeviceSize)p_rms_f.n * 4ULL);
    if (cfg->arch_flags & SIL_FLAG_ATTNRES) {
        ctx.download(&p_ar_final.w, out->attnres_final, (VkDeviceSize)p_ar_final.n * 4ULL);
    }
    if (tied) memcpy(out->lm_head.f32, out->token_emb, (size_t)p_emb.n * 4u);
    else ctx.download(&p_lm.w, out->lm_head.f32, (VkDeviceSize)p_lm.n * 4ULL);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        VkLayer& ly = layers[l];
        SilLayer* ol = &out->layers[l];
        ctx.download(&ly.rms_att.w, ol->rms_att, (VkDeviceSize)ly.rms_att.n * 4ULL);
        ctx.download(&ly.rms_ffn.w, ol->rms_ffn, (VkDeviceSize)ly.rms_ffn.n * 4ULL);
        if (cfg->arch_flags & SIL_FLAG_ATTNRES) {
            ctx.download(&ly.ar_att.w, ol->attnres_att, (VkDeviceSize)ly.ar_att.n * 4ULL);
            ctx.download(&ly.ar_ffn.w, ol->attnres_ffn, (VkDeviceSize)ly.ar_ffn.n * 4ULL);
        }
        ctx.download(&ly.wq.w, ol->wq.f32, (VkDeviceSize)ly.wq.n * 4ULL);
        ctx.download(&ly.wk.w, ol->wk.f32, (VkDeviceSize)ly.wk.n * 4ULL);
        ctx.download(&ly.wv.w, ol->wv.f32, (VkDeviceSize)ly.wv.n * 4ULL);
        ctx.download(&ly.wo.w, ol->wo.f32, (VkDeviceSize)ly.wo.n * 4ULL);
        if (!ly.is_moe) {
            ctx.download(&ly.w1.w, ol->w1.f32, (VkDeviceSize)ly.w1.n * 4ULL);
            ctx.download(&ly.w3.w, ol->w3.f32, (VkDeviceSize)ly.w3.n * 4ULL);
            ctx.download(&ly.w2.w, ol->w2.f32, (VkDeviceSize)ly.w2.n * 4ULL);
        } else {
            if (moe_cfg && moe_cfg->d_ff_shared > 0) {
                ctx.download(&ly.w1.w, ol->w1.f32, (VkDeviceSize)ly.w1.n * 4ULL);
                ctx.download(&ly.w3.w, ol->w3.f32, (VkDeviceSize)ly.w3.n * 4ULL);
                ctx.download(&ly.w2.w, ol->w2.f32, (VkDeviceSize)ly.w2.n * 4ULL);
            }
            ctx.download(&ly.w_gate.w, ol->router_w, (VkDeviceSize)ly.w_gate.n * 4ULL);
            ctx.download(&ly.b_gate, ol->router_bias, (VkDeviceSize)ly.n_exp * 4ULL);
            if (ly.n_exp > 0) {
                size_t en1 = (size_t)(ly.ew1_all.n / (uint32_t)ly.n_exp);
                size_t en2 = (size_t)(ly.ew2_all.n / (uint32_t)ly.n_exp);
                float* tmp1 = (float*)malloc((size_t)ly.ew1_all.n * 4u);
                float* tmp3 = (float*)malloc((size_t)ly.ew3_all.n * 4u);
                float* tmp2 = (float*)malloc((size_t)ly.ew2_all.n * 4u);
                if (tmp1 && tmp3 && tmp2) {
                    ctx.download(&ly.ew1_all.w, tmp1, (VkDeviceSize)ly.ew1_all.n * 4ULL);
                    ctx.download(&ly.ew3_all.w, tmp3, (VkDeviceSize)ly.ew3_all.n * 4ULL);
                    ctx.download(&ly.ew2_all.w, tmp2, (VkDeviceSize)ly.ew2_all.n * 4ULL);
                    for (int32_t e = 0; e < ly.n_exp; e++) {
                        memcpy(ol->exp_w1[e].f32, tmp1 + (size_t)e * en1, en1 * 4u);
                        memcpy(ol->exp_w3[e].f32, tmp3 + (size_t)e * en1, en1 * 4u);
                        memcpy(ol->exp_w2[e].f32, tmp2 + (size_t)e * en2, en2 * 4u);
                    }
                }
                free(tmp1); free(tmp3); free(tmp2);
            }
        }
    }
    return out;
}

int32_t* vk_load_eval_tail(const SilBpe* bpe, const char* path, size_t min_toks, size_t* out_n) {
    *out_n = 0;
    if (!path || !path[0]) return nullptr;
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    if (sil_fseek64(f, 0, SEEK_END) != 0) { fclose(f); return nullptr; }
    int64_t fsz = sil_ftell64(f);
    if (fsz <= 0) { fclose(f); return nullptr; }
    if (fsz >= 24 && sil_fseek64(f, 0, SEEK_SET) == 0) {
        uint32_t hdr[4] = {0};
        uint64_t n_tok = 0;
        if (fread(hdr, sizeof(uint32_t), 4, f) == 4 && fread(&n_tok, sizeof(uint64_t), 1, f) == 1 &&
            hdr[0] == 0x4B544C53u && hdr[1] == 1u && (hdr[3] == 2u || hdr[3] == 4u) &&
            n_tok > 0u && (uint64_t)fsz == 24ULL + n_tok * (uint64_t)hdr[3]) {
            uint64_t want = (n_tok > 131072ULL) ? 131072ULL : n_tok;
            if (want < (uint64_t)min_toks) { fclose(f); return nullptr; }
            uint64_t start_tok = n_tok - want;
            if (sil_fseek64(f, (int64_t)(24ULL + start_tok * (uint64_t)hdr[3]), SEEK_SET) != 0) { fclose(f); return nullptr; }
            int32_t* ids = (int32_t*)malloc((size_t)want * sizeof(int32_t));
            if (!ids) { fclose(f); return nullptr; }
            if (hdr[3] == 2u) {
                uint16_t* tmp = (uint16_t*)malloc((size_t)want * sizeof(uint16_t));
                if (!tmp || fread(tmp, sizeof(uint16_t), (size_t)want, f) != (size_t)want) {
                    free(tmp); free(ids); fclose(f); return nullptr;
                }
                for (uint64_t i = 0; i < want; i++) ids[i] = (int32_t)tmp[i];
                free(tmp);
            } else if (fread(ids, sizeof(int32_t), (size_t)want, f) != (size_t)want) {
                free(ids); fclose(f); return nullptr;
            }
            fclose(f);
            *out_n = (size_t)want;
            return ids;
        }
    }
    if (!bpe) { fclose(f); return nullptr; }
    int64_t chunk = (fsz > 256 * 1024) ? (256 * 1024) : fsz;
    int64_t off = (fsz > 512 * 1024) ? (fsz - chunk) : 0;
    sil_fseek64(f, off, SEEK_SET);
    char* buf = (char*)malloc((size_t)chunk + 1u);
    if (!buf) { fclose(f); return nullptr; }
    size_t nr = fread(buf, 1, (size_t)chunk, f);
    fclose(f);
    buf[nr] = '\0';
    int32_t* ids = (int32_t*)malloc((nr + 16u) * sizeof(int32_t));
    if (!ids) { free(buf); return nullptr; }
    int32_t nt = bpe_encode(bpe, buf, nr, ids, (int32_t)(nr + 16u));
    free(buf);
    if (nt < (int32_t)min_toks) { free(ids); return nullptr; }
    *out_n = (size_t)nt;
    return ids;
}

void vk_train_upload_fp32_weights(VkTrainState& s, const SilModel* m) {
    VkTrCtx& ctx = s.ctx;
    ctx.upload(&s.p_emb.w, m->token_emb, (VkDeviceSize)s.V * s.d * 4ULL);
    ctx.upload(&s.p_rms_f.w, m->rms_final, (VkDeviceSize)s.d * 4ULL);
    if (s.use_attnres) ctx.upload(&s.p_ar_final.w, m->attnres_final, (VkDeviceSize)s.d * 4ULL);
    if (!s.tied) ctx.upload(&s.p_lm.w, m->lm_head.f32, (VkDeviceSize)s.V * s.d * 4ULL);
    for (uint32_t l = 0; l < s.L; l++) {
        VkLayer& ly = s.layers[l];
        const SilLayer* il = &m->layers[l];
        uint32_t l_dff = ly.is_moe ? s.d_ff_s : s.dff;
        ctx.upload(&ly.rms_att.w, il->rms_att, (VkDeviceSize)s.d * 4ULL);
        ctx.upload(&ly.rms_ffn.w, il->rms_ffn, (VkDeviceSize)s.d * 4ULL);
        if (s.use_attnres) {
            ctx.upload(&ly.ar_att.w, il->attnres_att, (VkDeviceSize)s.d * 4ULL);
            ctx.upload(&ly.ar_ffn.w, il->attnres_ffn, (VkDeviceSize)s.d * 4ULL);
        }
        ctx.upload(&ly.wq.w, il->wq.f32, (VkDeviceSize)s.qdim * s.d * 4ULL);
        ctx.upload(&ly.wk.w, il->wk.f32, (VkDeviceSize)s.kvdim * s.d * 4ULL);
        ctx.upload(&ly.wv.w, il->wv.f32, (VkDeviceSize)s.kvdim * s.d * 4ULL);
        ctx.upload(&ly.wo.w, il->wo.f32, (VkDeviceSize)s.d * s.qdim * 4ULL);
        if (l_dff > 0u) {
            ctx.upload(&ly.w1.w, il->w1.f32, (VkDeviceSize)l_dff * s.d * 4ULL);
            ctx.upload(&ly.w3.w, il->w3.f32, (VkDeviceSize)l_dff * s.d * 4ULL);
            ctx.upload(&ly.w2.w, il->w2.f32, (VkDeviceSize)s.d * l_dff * 4ULL);
        }
        if (ly.is_moe) {
            ctx.upload(&ly.w_gate.w, il->router_w, (VkDeviceSize)s.E * s.d * 4ULL);
            ctx.upload(&ly.b_gate, il->router_bias, (VkDeviceSize)s.E * 4ULL);
            memcpy(&s.h_b_gate[(size_t)s.moe_layer_idx[l] * s.E], il->router_bias, (size_t)s.E * 4u);
            size_t en = (size_t)s.d_ff_e * s.d;
            float* t1 = (float*)malloc((size_t)s.E * en * 4u);
            float* t3 = (float*)malloc((size_t)s.E * en * 4u);
            float* t2 = (float*)malloc((size_t)s.E * en * 4u);
            for (uint32_t e = 0; e < s.E; e++) {
                memcpy(t1 + (size_t)e * en, il->exp_w1[e].f32, en * 4u);
                memcpy(t3 + (size_t)e * en, il->exp_w3[e].f32, en * 4u);
                memcpy(t2 + (size_t)e * en, il->exp_w2[e].f32, en * 4u);
            }
            ctx.upload(&ly.ew1_all.w, t1, (VkDeviceSize)s.E * en * 4ULL);
            ctx.upload(&ly.ew3_all.w, t3, (VkDeviceSize)s.E * en * 4ULL);
            ctx.upload(&ly.ew2_all.w, t2, (VkDeviceSize)s.E * en * 4ULL);
            free(t1); free(t3); free(t2);
        }
    }
}

bool vk_train_resume_ckpt(VkTrainState& s) {
    const SilConfig* cfg = s.cfg;
    const SilTrainOpts* opts = s.opts;
    if (!opts->resume_path || !opts->resume_path[0]) return true;
    FILE* rf = fopen(opts->resume_path, "rb");
    if (!rf) { fprintf(stderr, "[VK-CKPT] Cannot open --resume file: %s\n", opts->resume_path); return false; }
    VkCkptHdr hdr = {};
    const size_t v1_hdr_sz = offsetof(VkCkptHdr, mtp_enabled);
    const size_t v2_hdr_sz = offsetof(VkCkptHdr, moe);
    bool hdr_ok = false;
    if (fread(&hdr, 1, v1_hdr_sz, rf) == v1_hdr_sz && hdr.magic == VK_CKPT_MAGIC) {
        if (hdr.version == VK_CKPT_VERSION_V1) {
            hdr.mtp_enabled = 0;
            hdr_ok = (!s.use_mtp && !s.use_moe);
        } else if (hdr.version == VK_CKPT_VERSION_V2) {
            const size_t rem = v2_hdr_sz - v1_hdr_sz;
            if (fread((uint8_t*)&hdr + v1_hdr_sz, 1, rem, rf) == rem)
                hdr_ok = (hdr.mtp_enabled == (s.use_mtp ? 1 : 0)) && !s.use_moe;
        } else if (hdr.version == VK_CKPT_VERSION) {
            const size_t rem = sizeof(VkCkptHdr) - v1_hdr_sz;
            if (fread((uint8_t*)&hdr + v1_hdr_sz, 1, rem, rf) == rem)
                hdr_ok = (hdr.mtp_enabled == (s.use_mtp ? 1 : 0)) &&
                         (!s.use_moe || memcmp(&hdr.moe, &s.moe_cfg, sizeof(SilMoeConfig)) == 0);
        }
    }
    if (!hdr_ok ||
        hdr.cfg.vocab_size != cfg->vocab_size || hdr.cfg.d_model != cfg->d_model ||
        hdr.cfg.n_layers != cfg->n_layers || hdr.cfg.n_heads != cfg->n_heads ||
        hdr.cfg.n_kv_heads != cfg->n_kv_heads || hdr.cfg.head_dim != cfg->head_dim ||
        hdr.cfg.d_ff != cfg->d_ff || hdr.muon_mode != s.muon_mode || hdr.tied != s.tied) {
        fclose(rf);
        fprintf(stderr, "[VK-CKPT] Header mismatch (or v%u/mtp=%d/moe mismatch) or corrupt checkpoint: %s\n",
                hdr.version, hdr.mtp_enabled, opts->resume_path);
        return false;
    }
    size_t max_bytes = (size_t)s.E * 4u;
    for (VkParam* pp : s.ckpt_params) {
        size_t b_w = (size_t)pp->n * 4u;
        size_t b_s = (size_t)(pp->use_muon_state ? pp->rows : pp->n) * 4u;
        if (b_w > max_bytes) max_bytes = b_w;
        if (b_s > max_bytes) max_bytes = b_s;
    }
    uint8_t* tmp = (uint8_t*)malloc(max_bytes);
    bool ok_r = (tmp != nullptr);
    for (VkParam* pp : s.ckpt_params) {
        if (!ok_r) break;
        size_t bw = (size_t)pp->n * 4u;
        size_t bm = pp->m_bf16 ? ((size_t)pp->n * 2u) : ((size_t)pp->n * 4u);
        size_t bs = (size_t)(pp->use_muon_state ? pp->rows : pp->n) * 4u;
        if (fread(tmp, 1, bw, rf) != bw) { ok_r = false; break; }
        s.ctx.upload(&pp->w, tmp, bw);
        if (fread(tmp, 1, bm, rf) != bm) { ok_r = false; break; }
        s.ctx.upload(&pp->m, tmp, bm);
        if (fread(tmp, 1, bs, rf) != bs) { ok_r = false; break; }
        s.ctx.upload(pp->use_muon_state ? &pp->v_row : &pp->v, tmp, bs);
    }
    if (s.use_moe && ok_r) {
        size_t bb = (size_t)s.E * 4u;
        for (uint32_t l = 0; l < s.L; l++) {
            if (!s.layers[l].is_moe) continue;
            if (fread(tmp, 1, bb, rf) != bb) { ok_r = false; break; }
            memcpy(&s.h_b_gate[(size_t)s.moe_layer_idx[l] * s.E], tmp, bb);
            s.ctx.upload(&s.layers[l].b_gate, tmp, bb);
        }
    }
    free(tmp);
    fclose(rf);
    if (!ok_r) { fprintf(stderr, "[VK-CKPT] Truncated checkpoint data: %s\n", opts->resume_path); return false; }
    s.start_step = hdr.step;
    s.rng = hdr.rng;
    s.best_val_loss = hdr.best_val_loss;
    s.prior_elapsed = hdr.prior_elapsed;
    printf("[CKPT] Resumed VK-WMMA from %s at step %d (best_val=%.4f, prior=%.1fs)\n",
           opts->resume_path, s.start_step, s.best_val_loss, s.prior_elapsed);
    fflush(stdout);
    return true;
}

void vk_train_save_ckpt_async(VkTrainState& s, int step, double t_start) {
    if (s.ckpt_thread) { WaitForSingleObject(s.ckpt_thread, INFINITE); CloseHandle(s.ckpt_thread); s.ckpt_thread = nullptr; }
    size_t total_opt = 0;
    for (VkParam* pp : s.ckpt_params) {
        size_t bm = pp->m_bf16 ? ((size_t)pp->n * 2u) : ((size_t)pp->n * 4u);
        total_opt += (size_t)pp->n * 4u + bm + (size_t)(pp->use_muon_state ? pp->rows : pp->n) * 4u;
    }
    if (s.use_moe) total_opt += (size_t)s.n_moe_layers * s.E * 4u;
    VkAsyncCkptJob* job = new VkAsyncCkptJob();
    job->hdr = {};
    job->hdr.magic = VK_CKPT_MAGIC;
    job->hdr.version = VK_CKPT_VERSION;
    job->hdr.cfg = *s.cfg;
    job->hdr.step = step;
    job->hdr.rng = s.rng;
    job->hdr.muon_mode = s.muon_mode;
    job->hdr.tied = s.tied;
    job->hdr.best_val_loss = s.best_val_loss;
    job->hdr.prior_elapsed = s.prior_elapsed + (sil_now_sec() - t_start);
    job->hdr.mtp_enabled = s.use_mtp ? 1 : 0;
    job->hdr.pad_reserved = 0;
    job->hdr.moe = s.moe_cfg;
    snprintf(job->prefix, sizeof(job->prefix), "%s", s.opts->out_prefix);
    job->ckpt_keep = s.opts->ckpt_keep;
    job->opt_bytes = total_opt;
    job->opt_blob = (uint8_t*)malloc(total_opt);
    job->fp32_model = export_vk_fp32_model(s.ctx, s.cfg, s.use_moe ? &s.moe_cfg : nullptr, s.tied,
                                           s.p_emb, s.p_rms_f, s.p_ar_final, s.p_lm, s.layers);
    if (job->opt_blob) {
        size_t off = 0;
        for (VkParam* pp : s.ckpt_params) {
            size_t bw = (size_t)pp->n * 4u;
            size_t bm = pp->m_bf16 ? ((size_t)pp->n * 2u) : ((size_t)pp->n * 4u);
            size_t bs = (size_t)(pp->use_muon_state ? pp->rows : pp->n) * 4u;
            s.ctx.download(&pp->w, job->opt_blob + off, bw); off += bw;
            s.ctx.download(&pp->m, job->opt_blob + off, bm); off += bm;
            s.ctx.download(pp->use_muon_state ? &pp->v_row : &pp->v, job->opt_blob + off, bs); off += bs;
        }
        if (s.use_moe) {
            size_t bb = (size_t)s.E * 4u;
            for (uint32_t l = 0; l < s.L; l++) {
                if (!s.layers[l].is_moe) continue;
                s.ctx.download(&s.layers[l].b_gate, job->opt_blob + off, bb); off += bb;
            }
        }
        s.ckpt_thread = CreateThread(nullptr, 0, vk_ckpt_writer_thread, job, 0, nullptr);
        if (!s.ckpt_thread) vk_ckpt_writer_thread(job);
    } else {
        if (job->fp32_model) sil_model_free(job->fp32_model);
        delete job;
    }
}

#endif
