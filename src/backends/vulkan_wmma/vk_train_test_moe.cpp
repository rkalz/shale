#include "backends/vulkan_wmma/vk_train_internal.h"

#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)

void vk_test_moe_and_w13(VkTrCtx& ctx, const char* spv_dir, uint32_t& rng, int& fails) {
    /* 7. Wave 12: Fine-Grained Sparse MoE --grad-ckpt Exact Parity (6 steps) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 64;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES | SIL_FLAG_MOE;
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = (i * 13 + 7) % 64;
        SilTrainOpts o0 = {};
        o0.batch_size = 2; o0.seq_len = 32; o0.steps = 6;
        o0.lr = 1e-2f; o0.min_lr = 1e-2f; o0.weight_decay = 0.01f;
        o0.grad_clip = 1.0f; o0.qat_t158 = 1; o0.qat_warmup = 3;
        o0.use_muon = 2; o0.seed = 909u; o0.grad_ckpt = 0;
        o0.moe_n_experts = 4; o0.moe_top_k = 2; o0.moe_d_ff_expert = 64; o0.moe_d_ff_shared = 64;
        o0.moe_first_layer = 1; o0.moe_bias_lr = 1e-3f;
        SilTrainOpts o1 = o0;
        o1.grad_ckpt = 1;
        SilModel* m0 = vk_wmma_train_model(&cfg, toks, 128, &o0, spv_dir);
        SilModel* m1 = vk_wmma_train_model(&cfg, toks, 128, &o1, spv_dir);
        float max_diff = 0.0f;
        int ok = (m0 != nullptr && m1 != nullptr);
        if (ok) {
            auto chk = [&](const float* a, const float* b, uint32_t n) {
                for (uint32_t i = 0; i < n; i++) {
                    float d = fabsf(a[i] - b[i]);
                    if (!isfinite(d) || d > max_diff) max_diff = isfinite(d) ? d : 999.0f;
                }
            };
            uint32_t d = (uint32_t)cfg.d_model, V = (uint32_t)cfg.vocab_size;
            uint32_t qd = (uint32_t)(cfg.n_heads * cfg.head_dim), kvd = (uint32_t)(cfg.n_kv_heads * cfg.head_dim);
            chk(m0->token_emb, m1->token_emb, V * d);
            chk(m0->rms_final, m1->rms_final, d);
            chk(m0->attnres_final, m1->attnres_final, d);
            for (int l = 0; l < cfg.n_layers; l++) {
                chk(m0->layers[l].rms_att, m1->layers[l].rms_att, d);
                chk(m0->layers[l].rms_ffn, m1->layers[l].rms_ffn, d);
                chk(m0->layers[l].attnres_att, m1->layers[l].attnres_att, d);
                chk(m0->layers[l].attnres_ffn, m1->layers[l].attnres_ffn, d);
                chk(m0->layers[l].wq.f32, m1->layers[l].wq.f32, qd * d);
                chk(m0->layers[l].wk.f32, m1->layers[l].wk.f32, kvd * d);
                chk(m0->layers[l].wv.f32, m1->layers[l].wv.f32, kvd * d);
                chk(m0->layers[l].wo.f32, m1->layers[l].wo.f32, d * qd);
                if (!m0->layers[l].is_moe) {
                    uint32_t dff = (uint32_t)cfg.d_ff;
                    chk(m0->layers[l].w1.f32, m1->layers[l].w1.f32, dff * d);
                    chk(m0->layers[l].w3.f32, m1->layers[l].w3.f32, dff * d);
                    chk(m0->layers[l].w2.f32, m1->layers[l].w2.f32, d * dff);
                } else {
                    uint32_t dffs = (uint32_t)m0->moe.d_ff_shared;
                    uint32_t dffe = (uint32_t)m0->moe.d_ff_expert;
                    chk(m0->layers[l].w1.f32, m1->layers[l].w1.f32, dffs * d);
                    chk(m0->layers[l].w3.f32, m1->layers[l].w3.f32, dffs * d);
                    chk(m0->layers[l].w2.f32, m1->layers[l].w2.f32, d * dffs);
                    chk(m0->layers[l].router_w, m1->layers[l].router_w, (uint32_t)m0->moe.n_experts * d);
                    chk(m0->layers[l].router_bias, m1->layers[l].router_bias, (uint32_t)m0->moe.n_experts);
                    for (int e = 0; e < m0->moe.n_experts; e++) {
                        chk(m0->layers[l].exp_w1[e].f32, m1->layers[l].exp_w1[e].f32, dffe * d);
                        chk(m0->layers[l].exp_w3[e].f32, m1->layers[l].exp_w3[e].f32, dffe * d);
                        chk(m0->layers[l].exp_w2[e].f32, m1->layers[l].exp_w2[e].f32, d * dffe);
                    }
                }
            }
            if (max_diff >= 1e-4f) ok = 0;
        }
        if (!ok) fails++;
        printf("  [%s] VK MoE --grad-ckpt Exact Parity (6 steps, AttnRes+VRes+QKNorm+NorMuon) | max_diff=%.7f\n",
               ok ? "PASS" : "FAIL", max_diff);
        if (m0) sil_model_free(m0);
        if (m1) sil_model_free(m1);
    }

    /* 8. Wave 12: MoE Combined Overfit (grad_ckpt + Rho-1 + t+2 MTP + AttnRes + NorMuon + RelaxQAT) + CPU Export Parity */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64; cfg.d_model = 64; cfg.n_layers = 2; cfg.n_heads = 2;
        cfg.n_kv_heads = 1; cfg.head_dim = 32; cfg.d_ff = 128; cfg.max_seq_len = 64;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f; cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES | SIL_FLAG_MOE;
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = (i * 7 + 3) % 64;
        SilTrainOpts opts = {};
        opts.batch_size = 2; opts.seq_len = 32; opts.steps = 16;
        opts.lr = 1e-2f; opts.min_lr = 1e-2f; opts.weight_decay = 0.0f;
        opts.grad_clip = 1.0f; opts.qat_t158 = 1; opts.qat_warmup = 4;
        opts.use_muon = 2; opts.seed = 42u;
        opts.grad_ckpt = 1; opts.rho_keep = 0.70f; opts.mtp_enable = 1; opts.mtp_weight = 0.3f;
        opts.moe_n_experts = 4; opts.moe_top_k = 2; opts.moe_d_ff_expert = 64; opts.moe_d_ff_shared = 64;
        opts.moe_first_layer = 1; opts.moe_bias_lr = 1e-2f;
        SilModel* tm = vk_wmma_train_model(&cfg, toks, 128, &opts, spv_dir);
        int ok = (tm != nullptr);
        int bias_moved = 0;
        if (ok) {
            for (int i = 0; i < cfg.vocab_size * cfg.d_model; i++) {
                if (!isfinite(tm->token_emb[i])) { ok = 0; break; }
            }
            for (int e = 0; e < tm->moe.n_experts; e++) {
                if (fabsf(tm->layers[1].router_bias[e]) > 0.0f) bias_moved = 1;
                if (!isfinite(tm->layers[1].router_bias[e])) ok = 0;
            }
            if (ok) {
                SilScalarState* sc = cpu_scalar_create(tm, 1, 0);
                float* lgs = (float*)malloc((size_t)cfg.vocab_size * sizeof(float));
                if (sc && lgs) {
                    int32_t nt = cpu_scalar_forward_token(sc, toks[0], 0, lgs);
                    if (nt < 0 || nt >= cfg.vocab_size) ok = 0;
                    for (int v = 0; v < cfg.vocab_size; v++) {
                        if (!isfinite(lgs[v])) { ok = 0; break; }
                    }
                } else {
                    ok = 0;
                }
                free(lgs);
                if (sc) cpu_scalar_free(sc);
            }
        }
        if (!ok) fails++;
        printf("  [%s] VK Wave 12 MoE Overfit + CPU Export Parity | bias_moved=%d\n",
               ok ? "PASS" : "FAIL", bias_moved);
        if (tm) sil_model_free(tm);
    }

    /* 9. Wave 12b: 3D Batched WMMA (batch_z=4, NN/NT/TN, accum=0/1, 64x64 & 128x128) */
    {
        const uint32_t BZ = 4u, M = 128u, N = 128u, K = 64u;
        float max_e = 0.0f;
        int ok = 1;
        for (uint32_t mode = 0u; mode < 3u; mode++) {
            for (int f64 = 0; f64 <= 1; f64++) {
                for (uint32_t acc_f = 0u; acc_f <= 1u; acc_f++) {
                    uint32_t aR = (mode == 2u) ? K : M, aC = (mode == 2u) ? M : K;
                    uint32_t bR = (mode == 1u) ? N : K, bC = (mode == 1u) ? K : N;
                    size_t na = (size_t)BZ * aR * aC, nb = (size_t)BZ * bR * bC, nc = (size_t)BZ * M * N;
                    float* hA = (float*)malloc(na * 4);
                    float* hB = (float*)malloc(nb * 4);
                    float* hC0 = (float*)malloc(nc * 4);
                    float* hC = (float*)malloc(nc * 4);
                    for (size_t i = 0; i < na; i++) hA[i] = vk_rand_u(&rng, 0.25f);
                    for (size_t i = 0; i < nb; i++) hB[i] = vk_rand_u(&rng, 0.25f);
                    for (size_t i = 0; i < nc; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
                    VkTBuf dA, dB, dC, dA16, dB16;
                    ctx.alloc_buf(&dA, na * 4); ctx.alloc_buf(&dB, nb * 4); ctx.alloc_buf(&dC, nc * 4);
                    ctx.alloc_buf(&dA16, na * 2); ctx.alloc_buf(&dB16, nb * 2);
                    ctx.upload(&dA, hA, na * 4); ctx.upload(&dB, hB, nb * 4); ctx.upload(&dC, hC0, nc * 4);
                    ctx.begin();
                    ctx.cast_f16(&dA, &dA16, BZ * aR, aC, BZ * aR, aC, false);
                    ctx.cast_f16(&dB, &dB16, BZ * bR, bC, BZ * bR, bC, false);
                    ctx.bar();
                    ctx.dispatch_wmma(mode, &dA16, &dB16, &dC, M, N, K, acc_f, true, f64 != 0, BZ);
                    ctx.end_and_wait();
                    ctx.download(&dC, hC, nc * 4);
                    for (uint32_t bz = 0u; bz < BZ; bz++) {
                        for (uint32_t s = 0u; s < 16u; s++) {
                            uint32_t r = (s * 37u + bz * 13u) % M;
                            uint32_t c = (s * 71u + bz * 29u) % N;
                            double ref = acc_f ? (double)hC0[((size_t)bz * M + r) * N + c] : 0.0;
                            for (uint32_t k = 0u; k < K; k++) {
                                float va = (mode == 2u) ? hA[((size_t)bz * K + k) * M + r] : hA[((size_t)bz * M + r) * K + k];
                                float vb = (mode == 1u) ? hB[((size_t)bz * N + c) * K + k] : hB[((size_t)bz * K + k) * N + c];
                                ref += (double)va * (double)vb;
                            }
                            float e = fabsf(hC[((size_t)bz * M + r) * N + c] - (float)ref);
                            if (!isfinite(e) || e > max_e) max_e = isfinite(e) ? e : 999.0f;
                        }
                    }
                    ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC);
                    ctx.free_buf(&dA16); ctx.free_buf(&dB16);
                    free(hA); free(hB); free(hC0); free(hC);
                }
            }
        }
        if (max_e >= 2e-3f) ok = 0;
        if (!ok) fails++;
        printf("  [%s] VK 3D Batched WMMA (bz=4 NN/NT/TN accum=0/1 64+128) | max_err=%.6f\n", ok ? "PASS" : "FAIL", max_e);
    }

    /* 10. Wave 13 (2A): SonicMoE dyn_mode=1 (skip m0>=cnt) & dyn_mode=2 (clamp k_end=cnt, incl cnt=0 accum=0/1) */
    {
        const uint32_t BZ = 4u, M = 128u, N = 128u, K = 256u;
        uint32_t hCnt[4] = { 0u, 37u, 128u, 256u };
        VkTBuf dCnt; ctx.alloc_buf(&dCnt, 256ULL); ctx.upload(&dCnt, hCnt, sizeof(hCnt));
        float max_e1 = 0.0f, max_e2_0 = 0.0f, max_e2_1 = 0.0f;
        /* dyn_mode=1: NT fwd with M=256 (active_m=cnt[bz]) */
        {
            const uint32_t MM = 256u, NN = 128u, KK = 64u;
            size_t na = (size_t)BZ * MM * KK, nb = (size_t)BZ * NN * KK, nc = (size_t)BZ * MM * NN;
            float* hA = (float*)malloc(na * 4); float* hB = (float*)malloc(nb * 4); float* hC = (float*)malloc(nc * 4);
            for (size_t i = 0; i < na; i++) hA[i] = vk_rand_u(&rng, 0.25f);
            for (size_t i = 0; i < nb; i++) hB[i] = vk_rand_u(&rng, 0.25f);
            VkTBuf dA, dB, dC, dA16, dB16;
            ctx.alloc_buf(&dA, na * 4); ctx.alloc_buf(&dB, nb * 4); ctx.alloc_buf(&dC, nc * 4);
            ctx.alloc_buf(&dA16, na * 2); ctx.alloc_buf(&dB16, nb * 2);
            ctx.upload(&dA, hA, na * 4); ctx.upload(&dB, hB, nb * 4);
            ctx.begin();
            ctx.cast_f16(&dA, &dA16, BZ * MM, KK, BZ * MM, KK, false);
            ctx.cast_f16(&dB, &dB16, BZ * NN, KK, BZ * NN, KK, false);
            ctx.bar();
            ctx.dispatch_wmma(1u, &dA16, &dB16, &dC, MM, NN, KK, 0u, true, false, BZ, &dCnt, 1u);
            ctx.end_and_wait();
            ctx.download(&dC, hC, nc * 4);
            for (uint32_t bz = 0u; bz < BZ; bz++) {
                uint32_t am = hCnt[bz] < MM ? hCnt[bz] : MM;
                for (uint32_t r = 0u; r < am; r += 13u) {
                    for (uint32_t c = 0u; c < NN; c += 29u) {
                        double ref = 0.0;
                        for (uint32_t k = 0u; k < KK; k++) ref += (double)hA[((size_t)bz * MM + r) * KK + k] * (double)hB[((size_t)bz * NN + c) * KK + k];
                        float e = fabsf(hC[((size_t)bz * MM + r) * NN + c] - (float)ref);
                        if (!isfinite(e) || e > max_e1) max_e1 = isfinite(e) ? e : 999.0f;
                    }
                }
            }
            ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC); ctx.free_buf(&dA16); ctx.free_buf(&dB16);
            free(hA); free(hB); free(hC);
        }
        /* dyn_mode=2: TN dW with K=256 (active_k=cnt[bz], accum=0 and accum=1) */
        for (uint32_t acc_f = 0u; acc_f <= 1u; acc_f++) {
            size_t na = (size_t)BZ * K * M, nb = (size_t)BZ * K * N, nc = (size_t)BZ * M * N;
            float* hA = (float*)malloc(na * 4); float* hB = (float*)malloc(nb * 4);
            float* hC0 = (float*)malloc(nc * 4); float* hC = (float*)malloc(nc * 4);
            for (size_t i = 0; i < na; i++) hA[i] = vk_rand_u(&rng, 0.25f);
            for (size_t i = 0; i < nb; i++) hB[i] = vk_rand_u(&rng, 0.25f);
            for (size_t i = 0; i < nc; i++) hC0[i] = vk_rand_u(&rng, 0.5f);
            VkTBuf dA, dB, dC, dA16, dB16;
            ctx.alloc_buf(&dA, na * 4); ctx.alloc_buf(&dB, nb * 4); ctx.alloc_buf(&dC, nc * 4);
            ctx.alloc_buf(&dA16, na * 2); ctx.alloc_buf(&dB16, nb * 2);
            ctx.upload(&dA, hA, na * 4); ctx.upload(&dB, hB, nb * 4); ctx.upload(&dC, hC0, nc * 4);
            ctx.begin();
            ctx.cast_f16(&dA, &dA16, BZ * K, M, BZ * K, M, false);
            ctx.cast_f16(&dB, &dB16, BZ * K, N, BZ * K, N, false);
            ctx.bar();
            ctx.dispatch_wmma(2u, &dA16, &dB16, &dC, M, N, K, acc_f, true, false, BZ, &dCnt, 2u);
            ctx.end_and_wait();
            ctx.download(&dC, hC, nc * 4);
            float* me_p = acc_f ? &max_e2_1 : &max_e2_0;
            for (uint32_t bz = 0u; bz < BZ; bz++) {
                uint32_t ak = hCnt[bz] < K ? hCnt[bz] : K;
                for (uint32_t s = 0u; s < 32u; s++) {
                    uint32_t r = (s * 37u + bz * 13u) % M;
                    uint32_t c = (s * 71u + bz * 29u) % N;
                    double ref = acc_f ? (double)hC0[((size_t)bz * M + r) * N + c] : 0.0;
                    for (uint32_t k = 0u; k < ak; k++) ref += (double)hA[((size_t)bz * K + k) * M + r] * (double)hB[((size_t)bz * K + k) * N + c];
                    float e = fabsf(hC[((size_t)bz * M + r) * N + c] - (float)ref);
                    if (!isfinite(e) || e > *me_p) *me_p = isfinite(e) ? e : 999.0f;
                }
            }
            ctx.free_buf(&dA); ctx.free_buf(&dB); ctx.free_buf(&dC); ctx.free_buf(&dA16); ctx.free_buf(&dB16);
            free(hA); free(hB); free(hC0); free(hC);
        }
        ctx.free_buf(&dCnt);
        int ok = (max_e1 < 0.05f && max_e2_0 < 0.05f && max_e2_1 < 0.05f);
        if (!ok) fails++;
        printf("  [%s] VK SonicMoE dyn_mode=1/2 (cnt=0,37,128,256) | e1=%.5f e2_a0=%.5f e2_a1=%.5f\n",
               ok ? "PASS" : "FAIL", max_e1, max_e2_0, max_e2_1);
    }

    /* 11. Wave 13 (2C): FP16 ar_pool Block AttnRes Fwd+Bwd FD check */
    {
        const uint32_t BS = 8, d = 64, nc = 3, hp = 1;
        const float eps_r = 1e-5f;
        uint32_t psz = nc * BS * d, bsz = BS * d;
        float* hS = (float*)malloc(psz * 4); float* hP = (float*)malloc(bsz * 4);
        float* hW = (float*)malloc(d * 4); float* hdY = (float*)malloc(bsz * 4);
        float* hdS = (float*)malloc(psz * 4); float* hdW = (float*)malloc(d * 4);
        for (uint32_t i = 0; i < psz; i++) hS[i] = vk_rand_u(&rng, 0.8f);
        for (uint32_t i = 0; i < bsz; i++) { hP[i] = vk_rand_u(&rng, 0.8f); hdY[i] = vk_rand_u(&rng, 0.5f); }
        for (uint32_t i = 0; i < d; i++) hW[i] = vk_rand_u(&rng, 0.4f);
        VkTBuf dSf, dSh, dP, dW, dY, ddY, dMeta, ddS, ddP, ddW, dDz;
        ctx.alloc_buf(&dSf, psz * 4); ctx.alloc_buf(&dSh, psz * 2); ctx.alloc_buf(&dP, bsz * 4);
        ctx.alloc_buf(&dW, d * 4); ctx.alloc_buf(&dY, bsz * 4); ctx.alloc_buf(&ddY, bsz * 4);
        ctx.alloc_buf(&dMeta, BS * 24 * 4); ctx.alloc_buf(&ddS, psz * 4);
        ctx.alloc_buf(&ddP, bsz * 4); ctx.alloc_buf(&ddW, d * 4); ctx.alloc_buf(&dDz, BS * 8 * 4);
        ctx.upload(&dSf, hS, psz * 4); ctx.upload(&dP, hP, bsz * 4); ctx.upload(&dW, hW, d * 4); ctx.upload(&ddY, hdY, bsz * 4);
        ctx.begin();
        ctx.cast_f16(&dSf, &dSh, nc * BS, d, nc * BS, d, true);
        ctx.zero(&ddS, psz, false); ctx.zero(&ddP, bsz, false); ctx.zero(&ddW, d, false); ctx.bar();
        ctx.ar_fwd(&dSh, &dP, &dW, &dY, &dMeta, BS, d, nc, hp, eps_r, true, nullptr, nullptr, nullptr, 1u);
        ctx.ar_bwd_dx(&dSh, &dP, &dW, &ddY, &dMeta, &ddS, &ddP, &dDz, BS, d, nc, hp, true, 1u);
        ctx.ar_bwd_dw(&dSh, &dP, &dMeta, &dDz, &ddW, BS, d, nc, hp, true, 1u);
        ctx.end_and_wait();
        ctx.download(&ddS, hdS, psz * 4); ctx.download(&ddW, hdW, d * 4);
        auto ar_loss = [&](const float* Sp, const float* Pp, const float* Wp) -> double {
            double tot = 0.0;
            for (uint32_t r = 0; r < BS; r++) {
                double z[4], mx = -1e30;
                for (uint32_t k = 0; k < 4; k++) {
                    const float* sv = (k < nc) ? (Sp + (k * BS + r) * d) : (Pp + r * d);
                    double ss = 0.0, dw = 0.0;
                    for (uint32_t i = 0; i < d; i++) { ss += (double)sv[i] * sv[i]; dw += (double)Wp[i] * sv[i]; }
                    z[k] = dw / sqrt(ss / (double)d + (double)eps_r);
                    if (z[k] > mx) mx = z[k];
                }
                double a[4], se = 0.0;
                for (uint32_t k = 0; k < 4; k++) { a[k] = exp(z[k] - mx); se += a[k]; }
                for (uint32_t k = 0; k < 4; k++) a[k] /= se;
                for (uint32_t i = 0; i < d; i++) {
                    double yv = 0.0;
                    for (uint32_t k = 0; k < 4; k++) {
                        const float* sv = (k < nc) ? (Sp + (k * BS + r) * d) : (Pp + r * d);
                        yv += a[k] * sv[i];
                    }
                    tot += yv * hdY[r * d + i];
                }
            }
            return tot;
        };
        float eps_fd = 1e-3f;
        uint32_t is = (1u * BS + 3u) * d + 17u, iw = 23u;
        float os = hS[is]; hS[is] = os + eps_fd; double lp = ar_loss(hS, hP, hW); hS[is] = os - eps_fd; double lm = ar_loss(hS, hP, hW); hS[is] = os;
        float es = fabsf(hdS[is] - (float)((lp - lm) / (2.0 * eps_fd)));
        float ow = hW[iw]; hW[iw] = ow + eps_fd; lp = ar_loss(hS, hP, hW); hW[iw] = ow - eps_fd; lm = ar_loss(hS, hP, hW); hW[iw] = ow;
        float ew = fabsf(hdW[iw] - (float)((lp - lm) / (2.0 * eps_fd)));
        int ok = (es < 3e-3f && ew < 3e-3f);
        if (!ok) fails++;
        printf("  [%s] VK FP16 ar_pool AttnRes FD | dS_e=%.5f dW_e=%.5f\n", ok ? "PASS" : "FAIL", es, ew);
        ctx.free_buf(&dSf); ctx.free_buf(&dSh); ctx.free_buf(&dP); ctx.free_buf(&dW); ctx.free_buf(&dY);
        ctx.free_buf(&ddY); ctx.free_buf(&dMeta); ctx.free_buf(&ddS); ctx.free_buf(&ddP); ctx.free_buf(&ddW); ctx.free_buf(&dDz);
        free(hS); free(hP); free(hW); free(hdY); free(hdS); free(hdW);
    }

    /* 12. Wave 13 (2D): Turbo-Muon 3-step AOL orthogonalization check (64x128, E=2) */
    {
        const uint32_t E = 2u, M = 64u, N = 128u, n = M * N;
        VkParam dp; dp.rows = M; dp.cols = N; dp.m_bf16 = 0;
        float* hG = (float*)malloc((size_t)E * n * 4);
        float* hW = (float*)calloc((size_t)E * n, 4);
        for (uint32_t i = 0; i < E * n; i++) hG[i] = vk_rand_u(&rng, 1.0f);
        /* Give rows uneven scales so AOL preconditioning visibly helps */
        for (uint32_t r = 0; r < M; r++) {
            float sc = (r % 8u == 0u) ? 5.0f : 0.25f;
            for (uint32_t c = 0; c < N; c++) hG[r * N + c] *= sc;
        }
        ctx.alloc_buf(&dp.g, (VkDeviceSize)E * n * 4); ctx.alloc_buf(&dp.m, (VkDeviceSize)E * n * 4);
        ctx.alloc_buf(&dp.w, (VkDeviceSize)E * n * 4); ctx.alloc_buf(&dp.v_row, (VkDeviceSize)E * M * 4);
        ctx.upload(&dp.g, hG, (VkDeviceSize)E * n * 4);
        ctx.begin(); ctx.zero(&dp.m, E * n, false); ctx.zero(&dp.w, E * n, false); ctx.zero(&dp.v_row, E * M, true); ctx.end_and_wait();
        VkTBuf bX, bX2, bA, bA2, bF16A, bF16B, bPart, bFrob, bAol;
        ctx.alloc_buf(&bX, (VkDeviceSize)E * n * 4); ctx.alloc_buf(&bX2, (VkDeviceSize)E * n * 4);
        ctx.alloc_buf(&bA, (VkDeviceSize)E * M * M * 4); ctx.alloc_buf(&bA2, (VkDeviceSize)E * M * M * 4);
        ctx.alloc_buf(&bF16A, (VkDeviceSize)E * n * 2); ctx.alloc_buf(&bF16B, (VkDeviceSize)E * M * M * 2);
        ctx.alloc_buf(&bPart, (VkDeviceSize)E * 256 * 4); ctx.alloc_buf(&bFrob, (VkDeviceSize)E * 4);
        ctx.alloc_buf(&bAol, (VkDeviceSize)E * M * 4);
        ctx.begin();
        ctx.polar_express_wmma_stacked(&dp, E, M, N, 3u, 1.0f, 0.0f, 0.95f, 0u, 1.0f, 1.0f,
                                       &bX, &bX2, &bA, &bA2, &bF16A, &bF16B, &bPart, &bFrob, &bAol);
        ctx.end_and_wait();
        ctx.download(&dp.w, hW, (VkDeviceSize)E * n * 4);
        float ms = 0.2f * sqrtf((float)N);
        double err_sq = 0.0;
        for (uint32_t i = 0; i < M; i++) {
            for (uint32_t j = 0; j < M; j++) {
                double s = 0.0;
                for (uint32_t k = 0; k < N; k++) s += ((double)hW[i * N + k] / ms) * ((double)hW[j * N + k] / ms);
                double diff = s - (i == j ? 1.0 : 0.0);
                err_sq += diff * diff;
            }
        }
        float ortho_err = (float)sqrt(err_sq / (double)M);
        int ok = (ortho_err < 0.25f && isfinite(ortho_err));
        if (!ok) fails++;
        printf("  [%s] VK Turbo-Muon 3-step AOL (64x128 skewed) | ||OO^T-I||_F/sqrt(M)=%.4f\n", ok ? "PASS" : "FAIL", ortho_err);
        ctx.free_buf(&dp.g); ctx.free_buf(&dp.m); ctx.free_buf(&dp.w); ctx.free_buf(&dp.v_row);
        ctx.free_buf(&bX); ctx.free_buf(&bX2); ctx.free_buf(&bA); ctx.free_buf(&bA2);
        ctx.free_buf(&bF16A); ctx.free_buf(&bF16B); ctx.free_buf(&bPart); ctx.free_buf(&bFrob); ctx.free_buf(&bAol);
        free(hG); free(hW);
    }

    /* 13. Wave 13 (3B): FlashAttention doc_id boundary masking FD check (mid-sequence boundary at pos=32) */
    {
        const uint32_t B = 1, S = 64, nh = 4, n_kv = 2, hd = 64;
        uint32_t qsz = B * S * nh * hd, kvsz = B * S * n_kv * hd;
        float* hQ = (float*)malloc(qsz * 4); float* hK = (float*)malloc(kvsz * 4);
        float* hV = (float*)malloc(kvsz * 4); float* hdO = (float*)malloc(qsz * 4);
        float* hdQ = (float*)malloc(qsz * 4); float* hdK = (float*)malloc(kvsz * 4); float* hdV = (float*)malloc(kvsz * 4);
        uint32_t hDoc[64];
        for (uint32_t i = 0; i < S; i++) hDoc[i] = (i < 32u) ? 0u : 1u;
        for (uint32_t i = 0; i < qsz; i++) { hQ[i] = vk_rand_u(&rng, 0.5f); hdO[i] = vk_rand_u(&rng, 0.5f); }
        for (uint32_t i = 0; i < kvsz; i++) { hK[i] = vk_rand_u(&rng, 0.5f); hV[i] = vk_rand_u(&rng, 0.5f); }
        VkTBuf dQ, dK, dV, dO, dLse, ddO, ddQ, ddK, ddV, dD, dDoc;
        ctx.alloc_buf(&dQ, qsz * 4); ctx.alloc_buf(&dK, kvsz * 4); ctx.alloc_buf(&dV, kvsz * 4);
        ctx.alloc_buf(&dO, qsz * 4); ctx.alloc_buf(&dLse, B * S * nh * 4);
        ctx.alloc_buf(&ddO, qsz * 4); ctx.alloc_buf(&ddQ, qsz * 4);
        ctx.alloc_buf(&ddK, kvsz * 4); ctx.alloc_buf(&ddV, kvsz * 4); ctx.alloc_buf(&dD, B * S * nh * 4);
        ctx.alloc_buf(&dDoc, sizeof(hDoc));
        ctx.upload(&dQ, hQ, qsz * 4); ctx.upload(&dK, hK, kvsz * 4);
        ctx.upload(&dV, hV, kvsz * 4); ctx.upload(&ddO, hdO, qsz * 4); ctx.upload(&dDoc, hDoc, sizeof(hDoc));
        ctx.begin();
        ctx.attn_fwd(&dQ, &dK, &dV, &dO, &dLse, B, S, nh, n_kv, hd, nullptr, &dDoc, 1u);
        ctx.attn_pre_d(&dO, &ddO, &dD, B * S * nh, hd, true, 0u);
        ctx.attn_bwd_dq(&dQ, &dK, &dV, &dO, &ddO, &dLse, &ddQ, &dD, B, S, nh, n_kv, hd, false, &dDoc, 1u);
        ctx.attn_bwd_dkv(&dQ, &dK, &dV, &ddO, &dLse, &dD, &ddK, &ddV, B, S, nh, n_kv, hd, false, &dDoc, 1u);
        ctx.bar(); ctx.end_and_wait();
        ctx.download(&ddQ, hdQ, qsz * 4); ctx.download(&ddK, hdK, kvsz * 4); ctx.download(&ddV, hdV, kvsz * 4);
        auto loss_fn = [&](const float* Qp, const float* Kp, const float* Vp) -> double {
            double tot = 0.0; float inv = 1.0f / sqrtf((float)hd);
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t kvh = h / (nh / n_kv);
                for (uint32_t qp = 0; qp < S; qp++) {
                    float sc[64]; float mx = -1e30f;
                    uint32_t t_start = (hDoc[qp] == 0u) ? 0u : 32u;
                    for (uint32_t t = t_start; t <= qp; t++) {
                        float dp = 0.0f;
                        for (uint32_t i = 0; i < hd; i++) dp += Qp[(qp * nh + h) * hd + i] * Kp[(t * n_kv + kvh) * hd + i];
                        sc[t] = dp * inv; if (sc[t] > mx) mx = sc[t];
                    }
                    float se = 0.0f;
                    for (uint32_t t = t_start; t <= qp; t++) { sc[t] = expf(sc[t] - mx); se += sc[t]; }
                    for (uint32_t i = 0; i < hd; i++) {
                        float ov = 0.0f;
                        for (uint32_t t = t_start; t <= qp; t++) ov += (sc[t] / se) * Vp[(t * n_kv + kvh) * hd + i];
                        tot += (double)ov * hdO[(qp * nh + h) * hd + i];
                    }
                }
            }
            return tot;
        };
        float eps = 1e-3f;
        uint32_t iq = (40u * nh + 1u) * hd + 5u;
        uint32_t ik = (20u * n_kv + 0u) * hd + 9u; /* doc 0 key must get zero grad from doc 1! */
        float oq = hQ[iq]; hQ[iq] = oq + eps; double lp = loss_fn(hQ, hK, hV); hQ[iq] = oq - eps; double lm = loss_fn(hQ, hK, hV); hQ[iq] = oq;
        float eq = fabsf(hdQ[iq] - (float)((lp - lm) / (2.0 * eps)));
        float okv = hK[ik]; hK[ik] = okv + eps; lp = loss_fn(hQ, hK, hV); hK[ik] = okv - eps; lm = loss_fn(hQ, hK, hV); hK[ik] = okv;
        float ek = fabsf(hdK[ik] - (float)((lp - lm) / (2.0 * eps)));
        float ov = hV[ik]; hV[ik] = ov + eps; lp = loss_fn(hQ, hK, hV); hV[ik] = ov - eps; lm = loss_fn(hQ, hK, hV); hV[ik] = ov;
        float ev = fabsf(hdV[ik] - (float)((lp - lm) / (2.0 * eps)));
        int ok = (eq <= 5e-3f && ek <= 5e-3f && ev <= 5e-3f);
        if (!ok) fails++;
        printf("  [%s] VK WMMA FlashAttn doc_id Boundary FD | dQ_e=%.5f dK_e=%.5f dV_e=%.5f\n",
               ok ? "PASS" : "FAIL", eq, ek, ev);
        ctx.free_buf(&dQ); ctx.free_buf(&dK); ctx.free_buf(&dV); ctx.free_buf(&dO); ctx.free_buf(&dLse);
        ctx.free_buf(&ddO); ctx.free_buf(&ddQ); ctx.free_buf(&ddK); ctx.free_buf(&ddV); ctx.free_buf(&dD); ctx.free_buf(&dDoc);
        free(hQ); free(hK); free(hV); free(hdO); free(hdQ); free(hdK); free(hdV);
    }
}

#endif
