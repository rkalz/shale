#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

extern "C" int vk_wmma_reseed_moe_ckpt(const char* in_ckpt, const char* out_ckpt,
                                       const int32_t* layers_arr, const int32_t* experts_arr,
                                       int n_targets, int mode_clone, float noise_scale,
                                       uint32_t seed, const char* out_fp32_sil) {
    if (!in_ckpt || !out_ckpt || !layers_arr || !experts_arr || n_targets <= 0) return -1;
    FILE* fi = fopen(in_ckpt, "rb");
    if (!fi) { fprintf(stderr, "[RESEED] Cannot open %s\n", in_ckpt); return -1; }
    VkCkptHdr hdr = {};
    if (fread(&hdr, sizeof(VkCkptHdr), 1, fi) != 1 || hdr.magic != VK_CKPT_MAGIC || hdr.version != VK_CKPT_VERSION) {
        fprintf(stderr, "[RESEED] Unsupported or corrupt checkpoint header (magic=0x%x ver=%u)\n", hdr.magic, hdr.version);
        fclose(fi);
        return -1;
    }
    const SilConfig* cfg = &hdr.cfg;
    const SilMoeConfig* moe = &hdr.moe;
    if (!(cfg->arch_flags & SIL_FLAG_MOE) || moe->n_experts <= 0) {
        fprintf(stderr, "[RESEED] Checkpoint is not a Sparse MoE model.\n");
        fclose(fi);
        return -1;
    }
    const uint32_t L = (uint32_t)cfg->n_layers;
    const uint32_t V = (uint32_t)cfg->vocab_size;
    const uint32_t d = (uint32_t)cfg->d_model;
    const uint32_t qdim = (uint32_t)(cfg->n_heads * cfg->head_dim);
    const uint32_t kvdim = (uint32_t)(cfg->n_kv_heads * cfg->head_dim);
    const uint32_t dff = (uint32_t)cfg->d_ff;
    const uint32_t E = (uint32_t)moe->n_experts;
    const uint32_t d_ff_e = (uint32_t)moe->d_ff_expert;
    const uint32_t d_ff_s = (uint32_t)moe->d_ff_shared;
    const uint32_t first_moe = (uint32_t)moe->first_moe_layer;
    const int use_attnres = (cfg->arch_flags & SIL_FLAG_ATTNRES) != 0u;
    const int use_mtp = (hdr.mtp_enabled != 0);
    const int tied = (hdr.tied != 0);
    const int muon_on = (hdr.muon_mode != 0);
    const float ws = 0.02f / sqrtf((float)(L > 0u ? L : 1u));
    uint32_t rng = seed ? seed : 20261301u;

    /* Per-layer mask of targeted experts */
    std::vector<std::vector<bool>> is_tgt(L, std::vector<bool>(E, false));
    int valid_targets = 0;
    for (int i = 0; i < n_targets; i++) {
        int32_t li = layers_arr[i], ei = experts_arr[i];
        if (li >= (int32_t)first_moe && li < (int32_t)L && ei >= 0 && ei < (int32_t)E) {
            if (!is_tgt[(size_t)li][(size_t)ei]) {
                is_tgt[(size_t)li][(size_t)ei] = true;
                valid_targets++;
            }
        } else {
            fprintf(stderr, "[RESEED] Skipping out-of-range target L%d:E%d\n", li, ei);
        }
    }
    if (valid_targets == 0) { fclose(fi); return -1; }

    struct ParamDesc { uint32_t rows, cols, n; int muon_s; int m_bf16; int32_t layer; int kind; };
    /* kind: 0=other, 1=w_gate, 2=ew1, 3=ew3, 4=ew2 */
    std::vector<ParamDesc> pdescs;
    auto push_p = [&](uint32_t r, uint32_t c, int m_on, int bf16_on, int32_t li, int kind) {
        uint32_t n = r * c;
        pdescs.push_back({ r, c, n, m_on, (bf16_on && m_on && ((n & 1u) == 0u)) ? 1 : 0, li, kind });
    };
    push_p(V, d, 0, 0, -1, 0); /* p_emb */
    push_p(1, d, 0, 0, -1, 0); /* p_rms_f */
    if (use_attnres) push_p(1, d, 0, 0, -1, 0);
    if (!tied) push_p(V, d, 0, 0, -1, 0);
    if (use_mtp) {
        push_p(1, d, 0, 0, -1, 0); push_p(1, d, 0, 0, -1, 0); push_p(1, d, 0, 0, -1, 0);
        push_p(d, d, 0, 0, -1, 0); push_p(d, d, 0, 0, -1, 0);
    }
    for (uint32_t l = 0; l < L; l++) {
        bool is_m = (l >= first_moe);
        push_p(1, d, 0, 0, (int32_t)l, 0); /* rms_att */
        push_p(1, d, 0, 0, (int32_t)l, 0); /* rms_ffn */
        if (use_attnres) { push_p(1, d, 0, 0, (int32_t)l, 0); push_p(1, d, 0, 0, (int32_t)l, 0); }
        push_p(qdim, d, muon_on, 0, (int32_t)l, 0);
        push_p(kvdim, d, muon_on, 0, (int32_t)l, 0);
        push_p(kvdim, d, muon_on, 0, (int32_t)l, 0);
        push_p(d, qdim, muon_on, 0, (int32_t)l, 0);
        if (!is_m) {
            push_p(dff, d, muon_on, 0, (int32_t)l, 0);
            push_p(dff, d, muon_on, 0, (int32_t)l, 0);
            push_p(d, dff, muon_on, 0, (int32_t)l, 0);
        } else {
            if (d_ff_s > 0u) {
                push_p(d_ff_s, d, muon_on, 0, (int32_t)l, 0);
                push_p(d_ff_s, d, muon_on, 0, (int32_t)l, 0);
                push_p(d, d_ff_s, muon_on, 0, (int32_t)l, 0);
            }
            push_p(E, d, 0, 0, (int32_t)l, 1); /* w_gate */
            push_p(E * d_ff_e, d, muon_on, muon_on, (int32_t)l, 2); /* ew1_all */
            push_p(E * d_ff_e, d, muon_on, muon_on, (int32_t)l, 3); /* ew3_all */
            push_p(E * d, d_ff_e, muon_on, muon_on, (int32_t)l, 4); /* ew2_all */
        }
    }

    char tmp_ck[544];
    snprintf(tmp_ck, sizeof(tmp_ck), "%s.tmp", out_ckpt);
    FILE* fo = fopen(tmp_ck, "wb");
    if (!fo) { fprintf(stderr, "[RESEED] Cannot open %s\n", tmp_ck); fclose(fi); return -1; }
    if (fwrite(&hdr, sizeof(VkCkptHdr), 1, fo) != 1) { fclose(fo); fclose(fi); return -1; }

    SilModel* fp32_out = nullptr;
    if (out_fp32_sil && out_fp32_sil[0]) {
        SilConfig scfg = *cfg; scfg.quant_type = SIL_QUANT_FP32;
        fp32_out = sil_model_create_moe(&scfg, moe);
    }

    size_t max_b = (size_t)E * 4u;
    for (const auto& pd : pdescs) {
        size_t bw = (size_t)pd.n * 4u;
        if (bw > max_b) max_b = bw;
    }
    uint8_t* wbuf = (uint8_t*)malloc(max_b);
    uint8_t* mbuf = (uint8_t*)malloc(max_b);
    uint8_t* sbuf = (uint8_t*)malloc(max_b);
    if (!wbuf || !mbuf || !sbuf) {
        free(wbuf); free(mbuf); free(sbuf);
        if (fp32_out) sil_model_free(fp32_out);
        fclose(fo); fclose(fi); return -1;
    }

    int ok = 1;
    size_t idx = 0;
    /* Helper to advance fp32_out pointers in exact order */
    auto copy_non_moe_fp32 = [&](const ParamDesc& pd, const float* wf) {
        if (!fp32_out) return;
        (void)pd; (void)wf;
    };
    (void)copy_non_moe_fp32;

    if (fp32_out) {
        /* Read & mirror top-level params */
    }
    size_t top_emb_idx = 0, top_rmsf_idx = 1, top_arf_idx = use_attnres ? 2 : 999999;
    size_t top_lm_idx = (!tied) ? (use_attnres ? 3 : 2) : 999999;

    for (const auto& pd : pdescs) {
        size_t bw = (size_t)pd.n * 4u;
        size_t bm = pd.m_bf16 ? ((size_t)pd.n * 2u) : ((size_t)pd.n * 4u);
        size_t bs = (size_t)(pd.muon_s ? pd.rows : pd.n) * 4u;
        if (fread(wbuf, 1, bw, fi) != bw || fread(mbuf, 1, bm, fi) != bm || fread(sbuf, 1, bs, fi) != bs) {
            fprintf(stderr, "[RESEED] Unexpected EOF reading param %zu\n", idx);
            ok = 0; break;
        }
        float* wf = (float*)wbuf;
        if (pd.layer >= 0 && pd.kind == 1) {
            /* w_gate [E, d]: re-seed targeted rows to median active L2 norm & zero AdamW m/v */
            size_t li = (size_t)pd.layer;
            bool any_t = false;
            std::vector<float> norms;
            for (uint32_t e = 0; e < E; e++) {
                if (is_tgt[li][e]) { any_t = true; continue; }
                double ss = 0.0;
                for (uint32_t c = 0; c < d; c++) ss += (double)wf[e * d + c] * (double)wf[e * d + c];
                norms.push_back((float)sqrt(ss));
            }
            if (any_t) {
                float med_n = 0.02f * sqrtf((float)d);
                if (!norms.empty()) {
                    std::sort(norms.begin(), norms.end());
                    med_n = norms[norms.size() / 2];
                }
                float* mf = (float*)mbuf;
                float* vf = (float*)sbuf;
                for (uint32_t e = 0; e < E; e++) {
                    if (!is_tgt[li][e]) continue;
                    double ss = 0.0;
                    for (uint32_t c = 0; c < d; c++) {
                        float r = vk_rand_u(&rng, 1.0f);
                        wf[e * d + c] = r;
                        ss += (double)r * (double)r;
                    }
                    float sc = (ss > 1e-12) ? (med_n / (float)sqrt(ss)) : 0.02f;
                    for (uint32_t c = 0; c < d; c++) {
                        wf[e * d + c] *= sc;
                        mf[e * d + c] = 0.0f;
                        vf[e * d + c] = 0.0f;
                    }
                }
            }
        } else if (pd.layer >= 0 && (pd.kind == 2 || pd.kind == 3 || pd.kind == 4)) {
            /* Stacked expert weights: [E * r_e, c_e] */
            size_t li = (size_t)pd.layer;
            uint32_t r_e = pd.rows / E;
            uint32_t c_e = pd.cols;
            uint32_t en = r_e * c_e;
            int src_e = -1;
            if (mode_clone) {
                double best_n = -1.0;
                for (uint32_t e = 0; e < E; e++) {
                    if (is_tgt[li][e]) continue;
                    double ss = 0.0;
                    for (uint32_t i = 0; i < en; i++) ss += (double)wf[(size_t)e * en + i] * (double)wf[(size_t)e * en + i];
                    if (ss > best_n) { best_n = ss; src_e = (int)e; }
                }
            }
            float init_sc = (pd.kind == 4) ? ws : 0.02f;
            float* vr = (float*)sbuf;
            for (uint32_t e = 0; e < E; e++) {
                if (!is_tgt[li][e]) continue;
                float* dst_w = wf + (size_t)e * en;
                if (mode_clone && src_e >= 0) {
                    const float* sw = wf + (size_t)src_e * en;
                    for (uint32_t i = 0; i < en; i++) dst_w[i] = sw[i] + vk_rand_u(&rng, noise_scale > 0.0f ? noise_scale : 1e-3f);
                } else {
                    for (uint32_t i = 0; i < en; i++) dst_w[i] = vk_rand_u(&rng, init_sc);
                }
                /* Zero momentum m (BF16 or FP32) and v_row (or AdamW v) for expert e */
                size_t m_off = pd.m_bf16 ? ((size_t)e * en * 2u) : ((size_t)e * en * 4u);
                size_t m_len = pd.m_bf16 ? ((size_t)en * 2u) : ((size_t)en * 4u);
                memset(mbuf + m_off, 0, m_len);
                if (pd.muon_s) {
                    memset(vr + (size_t)e * r_e, 0, (size_t)r_e * 4u);
                } else {
                    memset(sbuf + (size_t)e * en * 4u, 0, (size_t)en * 4u);
                }
            }
        }
        if (fwrite(wbuf, 1, bw, fo) != bw || fwrite(mbuf, 1, bm, fo) != bm || fwrite(sbuf, 1, bs, fo) != bs) {
            fprintf(stderr, "[RESEED] Write error on param %zu\n", idx);
            ok = 0; break;
        }
        if (fp32_out && idx == top_emb_idx) {
            memcpy(fp32_out->token_emb, wf, bw);
            if (tied) memcpy(fp32_out->lm_head.f32, wf, bw);
        } else if (fp32_out && idx == top_rmsf_idx) {
            memcpy(fp32_out->rms_final, wf, bw);
        } else if (fp32_out && idx == top_arf_idx) {
            memcpy(fp32_out->attnres_final, wf, bw);
        } else if (fp32_out && idx == top_lm_idx) {
            memcpy(fp32_out->lm_head.f32, wf, bw);
        }
        idx++;
    }

    /* Router biases b_gate [E] per MoE layer */
    if (ok) {
        size_t bb = (size_t)E * 4u;
        for (uint32_t l = first_moe; l < L; l++) {
            if (fread(wbuf, 1, bb, fi) != bb) { ok = 0; break; }
            float* bf = (float*)wbuf;
            for (uint32_t e = 0; e < E; e++) {
                if (is_tgt[l][e]) bf[e] = 0.0f;
            }
            if (fwrite(wbuf, 1, bb, fo) != bb) { ok = 0; break; }
        }
    }

    free(wbuf); free(mbuf); free(sbuf);
    fclose(fi);
    fclose(fo);
    if (!ok) {
        if (fp32_out) sil_model_free(fp32_out);
        remove(tmp_ck);
        return -1;
    }
    if (sil_atomic_replace_file(tmp_ck, out_ckpt) != 0) {
        if (fp32_out) sil_model_free(fp32_out);
        return -1;
    }
    /* Optional FP32 .sil export directly from written checkpoint for inspection */
    if (out_fp32_sil && out_fp32_sil[0] && fp32_out) {
        FILE* f2 = fopen(out_ckpt, "rb");
        if (f2) {
            VkCkptHdr h2 = {};
            if (fread(&h2, sizeof(VkCkptHdr), 1, f2) == 1) {
                for (size_t pi = 0; pi < pdescs.size(); pi++) {
                    const auto& pd = pdescs[pi];
                    size_t bw = (size_t)pd.n * 4u;
                    size_t bm = pd.m_bf16 ? ((size_t)pd.n * 2u) : ((size_t)pd.n * 4u);
                    size_t bs = (size_t)(pd.muon_s ? pd.rows : pd.n) * 4u;
                    if (pd.layer < 0) {
                        if (sil_fseek64(f2, (int64_t)(bw + bm + bs), SEEK_CUR) != 0) break;
                    } else {
                        break;
                    }
                }
                /* Re-read layers cleanly */
                sil_fseek64(f2, (int64_t)sizeof(VkCkptHdr), SEEK_SET);
                uint8_t* tmp = (uint8_t*)malloc(max_b);
                if (tmp) {
                    std::vector<int> lcursor(L, 0);
                    for (size_t pi = 0; pi < pdescs.size(); pi++) {
                        const auto& pd = pdescs[pi];
                        size_t bw = (size_t)pd.n * 4u;
                        size_t bm = pd.m_bf16 ? ((size_t)pd.n * 2u) : ((size_t)pd.n * 4u);
                        size_t bs = (size_t)(pd.muon_s ? pd.rows : pd.n) * 4u;
                        if (pd.layer < 0) { sil_fseek64(f2, (int64_t)(bw + bm + bs), SEEK_CUR); continue; }
                        if (fread(tmp, 1, bw, f2) != bw) break;
                        sil_fseek64(f2, (int64_t)(bm + bs), SEEK_CUR);
                        SilLayer* ol = &fp32_out->layers[pd.layer];
                        int k = lcursor[(size_t)pd.layer]++;
                        if (k == 0) memcpy(ol->rms_att, tmp, bw);
                        else if (k == 1) memcpy(ol->rms_ffn, tmp, bw);
                        else if (use_attnres && k == 2) memcpy(ol->attnres_att, tmp, bw);
                        else if (use_attnres && k == 3) memcpy(ol->attnres_ffn, tmp, bw);
                        else {
                            int b = use_attnres ? (k - 4) : (k - 2);
                            if (b == 0) memcpy(ol->wq.f32, tmp, bw);
                            else if (b == 1) memcpy(ol->wk.f32, tmp, bw);
                            else if (b == 2) memcpy(ol->wv.f32, tmp, bw);
                            else if (b == 3) memcpy(ol->wo.f32, tmp, bw);
                            else if (!ol->is_moe) {
                                if (b == 4) memcpy(ol->w1.f32, tmp, bw);
                                else if (b == 5) memcpy(ol->w3.f32, tmp, bw);
                                else if (b == 6) memcpy(ol->w2.f32, tmp, bw);
                            } else {
                                int mb = (d_ff_s > 0u) ? (b - 7) : (b - 4);
                                if (d_ff_s > 0u && b == 4) memcpy(ol->w1.f32, tmp, bw);
                                else if (d_ff_s > 0u && b == 5) memcpy(ol->w3.f32, tmp, bw);
                                else if (d_ff_s > 0u && b == 6) memcpy(ol->w2.f32, tmp, bw);
                                else if (mb == 0) memcpy(ol->router_w, tmp, bw);
                                else if (mb >= 1 && mb <= 3) {
                                    size_t en = (size_t)pd.n / E;
                                    for (uint32_t e = 0; e < E; e++) {
                                        float* dst = (mb == 1) ? ol->exp_w1[e].f32 : ((mb == 2) ? ol->exp_w3[e].f32 : ol->exp_w2[e].f32);
                                        memcpy(dst, tmp + (size_t)e * en * 4u, en * 4u);
                                    }
                                }
                            }
                        }
                    }
                    for (uint32_t l = first_moe; l < L; l++) {
                        if (fread(fp32_out->layers[l].router_bias, 1, (size_t)E * 4u, f2) != (size_t)E * 4u) break;
                    }
                    free(tmp);
                }
            }
            fclose(f2);
        }
        sil_model_save(fp32_out, out_fp32_sil);
        printf("[RESEED] Exported FP32 model -> %s\n", out_fp32_sil);
    }
    if (fp32_out) sil_model_free(fp32_out);
    printf("[RESEED] Re-seeded %d expert(s) (mode=%s, step=%d) -> %s\n",
           valid_targets, mode_clone ? "clone" : "kaiming", hdr.step, out_ckpt);
    return 0;
}


#endif
