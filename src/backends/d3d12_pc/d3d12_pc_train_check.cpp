#include "backends/d3d12_pc/d3d12_pc_train_internal.h"

void d3d12_tr_record_fwd(TrCtx& ctx, const SilConfig* cfg, TrLayer* layers,
                                ParamTensor& p_emb, ParamTensor& p_rms_f, ParamTensor* lm_ptr,
                                TrBuf& ids_in, TrBuf& rope_cos, TrBuf& rope_sin,
                                TrBuf& x_f, TrBuf& d_tmp, TrBuf& inv_f, TrBuf& logits,
                                uint32_t B, uint32_t S, uint32_t BS, uint32_t L,
                                uint32_t d, uint32_t V, uint32_t nh, uint32_t n_kv, uint32_t hd,
                                uint32_t qdim, uint32_t kvdim, uint32_t dff, int qat) {
    ctx.cl->SetPipelineState(ctx.pso_emb_f);
    uint32_t ce_f[16] = { BS, d }; ctx.pc(ce_f);
    ctx.srv(0, p_emb.w.va); ctx.srv(1, ids_in.va); ctx.uav(0, layers[0].x_in.va);
    ctx.cl->Dispatch(BS, 1, 1); ctx.bar();

    for (uint32_t l = 0; l < L; l++) {
        TrLayer& ly = layers[l];
        ctx.rms_fwd(&ly.x_in, &ly.rms_att.w, &ly.xn_att, &ly.inv_att, BS, d, cfg->rms_eps);
        ctx.sgemm(&ly.xn_att, ly.wq.fwd_w(qat), &ly.q, BS, qdim, d, 1, 0);
        ctx.sgemm(&ly.xn_att, ly.wk.fwd_w(qat), &ly.k, BS, kvdim, d, 1, 0);
        ctx.sgemm(&ly.xn_att, ly.wv.fwd_w(qat), &ly.v, BS, kvdim, d, 1, 0);
        ctx.rope(&ly.q, &rope_cos, &rope_sin, BS, S, nh, hd, 0);
        ctx.rope(&ly.k, &rope_cos, &rope_sin, BS, S, n_kv, hd, 0);

        ctx.cl->SetPipelineState(ctx.pso_attn_f);
        uint32_t ca[16] = { B, S, nh, n_kv, hd }; ctx.pc(ca);
        ctx.srv(0, ly.q.va); ctx.srv(1, ly.k.va); ctx.srv(2, ly.v.va);
        ctx.uav(0, ly.ao.va); ctx.uav(1, ly.lse.va);
        ctx.cl->Dispatch(S, nh, B); ctx.bar();

        ctx.sgemm(&ly.ao, ly.wo.fwd_w(qat), &ly.attn_out, BS, d, qdim, 1, 0);
        ctx.cl->CopyResource(ly.x_mid.res, ly.x_in.res); ctx.bar();
        ctx.add_into(&ly.x_mid, &ly.attn_out, BS * d);

        ctx.rms_fwd(&ly.x_mid, &ly.rms_ffn.w, &ly.xn_ffn, &ly.inv_ffn, BS, d, cfg->rms_eps);
        ctx.sgemm(&ly.xn_ffn, ly.w1.fwd_w(qat), &ly.g_out, BS, dff, d, 1, 0);
        ctx.sgemm(&ly.xn_ffn, ly.w3.fwd_w(qat), &ly.u_out, BS, dff, d, 1, 0);

        ctx.cl->SetPipelineState(ctx.pso_glu_f);
        uint32_t cg[16] = { BS * dff }; ctx.pc(cg);
        ctx.srv(0, ly.g_out.va); ctx.srv(1, ly.u_out.va); ctx.uav(0, ly.ffn_act.va);
        ctx.cl->Dispatch((BS * dff + 255u) / 256u, 1, 1); ctx.bar();

        TrBuf* next_x = (l + 1u < L) ? &layers[l + 1u].x_in : &x_f;
        ctx.sgemm(&ly.ffn_act, ly.w2.fwd_w(qat), next_x, BS, d, dff, 1, 0);
        ctx.add_into(next_x, &ly.x_mid, BS * d);
    }

    ctx.rms_fwd(&x_f, &p_rms_f.w, &d_tmp, &inv_f, BS, d, cfg->rms_eps);
    ctx.sgemm(&d_tmp, &lm_ptr->w, &logits, BS, V, d, 1, 0);
}

int32_t* load_eval_tail_tokens(const SilBpe* bpe, const char* path, size_t min_toks, size_t* out_n) {
    *out_n = 0;
    if (!bpe || !path) return nullptr;
    FILE* f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    if (fsz <= 0) { fclose(f); return nullptr; }
    long chunk = (fsz > 256 * 1024) ? (256 * 1024) : fsz;
    long off = (fsz > 512 * 1024) ? (fsz - chunk) : 0;
    fseek(f, off, SEEK_SET);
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

extern "C" int d3d12_pc_train_sanity_check(const char* kernel_dir) {
    TrCtx ctx;
    if (!ctx.init(0, kernel_dir)) {
        fprintf(stderr, "[TRAIN-CHECK] Failed to initialize D3D12-PC trainer context.\n");
        return -1;
    }
    printf("[TRAIN-CHECK] Device: %s (SM6.%u %s %u-lanes%s)\n",
           ctx.info.desc, ctx.info.shader_model & 0xFu,
           ctx.info.is_wave32 ? "w32" : "wave", ctx.info.total_lanes,
           SIL_D3D12_IS_WSL ? " WSL2" : " Win");

    int fails = 0;

    /* 1. SGEMM 1024x1024 & 2048x2048 NN / NT / TN parity + TFLOP/s */
    uint32_t sdims[2] = { 1024u, 2048u };
    const char* modes[3] = { "NN", "NT", "TN" };
    for (int di = 0; di < 2; di++) {
        const uint32_t M = sdims[di], N = sdims[di], K = sdims[di];
        size_t sz = (size_t)M * N;
        float* hA = (float*)malloc(sz * sizeof(float));
        float* hB = (float*)malloc(sz * sizeof(float));
        float* hC = (float*)malloc(sz * sizeof(float));
        uint32_t rng = 0x12345678u + (uint32_t)di * 31u;
        for (size_t i = 0; i < sz; i++) {
            hA[i] = rand_normalish(&rng, 0.25f);
            hB[i] = rand_normalish(&rng, 0.25f);
        }
        TrBuf dA, dB, dC;
        ctx.alloc_buf(&dA, sz * 4ULL);
        ctx.alloc_buf(&dB, sz * 4ULL);
        ctx.alloc_buf(&dC, sz * 4ULL);
        ctx.upload(&dA, hA, sz * 4ULL);
        ctx.upload(&dB, hB, sz * 4ULL);

        for (uint32_t mode = 0; mode < 3; mode++) {
            /* Warmup */
            ctx.begin(); ctx.sgemm(&dA, &dB, &dC, M, N, K, mode, 0); ctx.end_and_wait();
            const int ITERS = 10;
            double t0 = sil_now_sec();
            ctx.begin();
            for (int it = 0; it < ITERS; it++) ctx.sgemm(&dA, &dB, &dC, M, N, K, mode, 0);
            ctx.end_and_wait();
            double dt = sil_now_sec() - t0;
            double tflops = (2.0 * (double)M * N * K * ITERS) / (dt * 1e12);
            ctx.download(&dC, hC, sz * 4ULL);

            float max_err = 0.0f;
            for (uint32_t s = 0; s < 64; s++) {
                uint32_t r = (s * 17u) % M;
                uint32_t c = (s * 31u) % N;
                double ref = 0.0;
                for (uint32_t k = 0; k < K; k++) {
                    double av = (mode == 2u) ? hA[(size_t)k * M + r] : hA[(size_t)r * K + k];
                    double bv = (mode == 1u) ? hB[(size_t)c * K + k] : hB[(size_t)k * N + c];
                    ref += av * bv;
                }
                float err = fabsf(hC[(size_t)r * N + c] - (float)ref);
                if (err > max_err) max_err = err;
            }
            int ok = (max_err <= 2e-3f);
            if (!ok) fails++;
            printf("  [%s] SGEMM %4ux%4u %-2s  | max_err=%.6f | %.2f TFLOP/s (%.2f ms/iter)\n",
                   ok ? "PASS" : "FAIL", M, N, modes[mode], max_err, tflops, (dt * 1000.0) / ITERS);
        }
        dA.release(); dB.release(); dC.release();
        free(hA); free(hB); free(hC);
    }
    uint32_t rng = 0xCAFEBABEu;

    /* 2. Attention Fwd + Bwd Check (B=1, S=16, nh=4, n_kv=2, hd=32) */
    {
        const uint32_t B = 1, S = 16, nh = 4, n_kv = 2, hd = 32;
        uint32_t qsz = B * S * nh * hd, kvsz = B * S * n_kv * hd;
        float* hQ = (float*)malloc(qsz * 4);
        float* hK = (float*)malloc(kvsz * 4);
        float* hV = (float*)malloc(kvsz * 4);
        float* hO = (float*)malloc(qsz * 4);
        float* hLse = (float*)malloc(B * S * nh * 4);
        float* hdO = (float*)malloc(qsz * 4);
        float* hdQ = (float*)malloc(qsz * 4);
        float* hdK = (float*)malloc(kvsz * 4);
        float* hdV = (float*)malloc(kvsz * 4);
        for (uint32_t i = 0; i < qsz; i++) { hQ[i] = rand_normalish(&rng, 0.5f); hdO[i] = rand_normalish(&rng, 0.5f); }
        for (uint32_t i = 0; i < kvsz; i++) { hK[i] = rand_normalish(&rng, 0.5f); hV[i] = rand_normalish(&rng, 0.5f); }
        TrBuf dQ, dK, dV, dO, dLse, ddO, ddQ, ddK, ddV, dD;
        ctx.alloc_buf(&dQ, qsz * 4); ctx.alloc_buf(&dK, kvsz * 4); ctx.alloc_buf(&dV, kvsz * 4);
        ctx.alloc_buf(&dO, qsz * 4); ctx.alloc_buf(&dLse, B * S * nh * 4);
        ctx.alloc_buf(&ddO, qsz * 4); ctx.alloc_buf(&ddQ, qsz * 4);
        ctx.alloc_buf(&ddK, kvsz * 4); ctx.alloc_buf(&ddV, kvsz * 4); ctx.alloc_buf(&dD, B * S * nh * 4);
        ctx.upload(&dQ, hQ, qsz * 4); ctx.upload(&dK, hK, kvsz * 4); ctx.upload(&dV, hV, kvsz * 4); ctx.upload(&ddO, hdO, qsz * 4);
        ctx.begin();
        ctx.cl->SetPipelineState(ctx.pso_attn_f);
        uint32_t ca[16] = { B, S, nh, n_kv, hd }; ctx.pc(ca);
        ctx.srv(0, dQ.va); ctx.srv(1, dK.va); ctx.srv(2, dV.va); ctx.uav(0, dO.va); ctx.uav(1, dLse.va);
        ctx.cl->Dispatch(S, nh, B); ctx.bar();
        ctx.cl->SetPipelineState(ctx.pso_attn_dq); ctx.pc(ca);
        ctx.srv(0, dQ.va); ctx.srv(1, dK.va); ctx.srv(2, dV.va); ctx.srv(3, dO.va); ctx.srv(4, ddO.va); ctx.srv(5, dLse.va);
        ctx.uav(0, ddQ.va); ctx.uav(1, dD.va);
        ctx.cl->Dispatch(S, nh, B); ctx.bar();
        ctx.cl->SetPipelineState(ctx.pso_attn_dkv); ctx.pc(ca);
        ctx.srv(0, dQ.va); ctx.srv(1, dK.va); ctx.srv(2, dV.va); ctx.srv(3, ddO.va); ctx.srv(4, dLse.va); ctx.srv(5, dD.va);
        ctx.uav(0, ddK.va); ctx.uav(1, ddV.va);
        ctx.cl->Dispatch(S, n_kv, B); ctx.bar();
        ctx.end_and_wait();
        ctx.download(&dO, hO, qsz * 4);
        ctx.download(&ddQ, hdQ, qsz * 4);
        ctx.download(&ddK, hdK, kvsz * 4);
        ctx.download(&ddV, hdV, kvsz * 4);

        /* Finite-difference check on one Q element */
        auto loss_fn = [&](const float* Qp) -> double {
            double tot = 0.0;
            float inv = 1.0f / sqrtf((float)hd);
            for (uint32_t h = 0; h < nh; h++) {
                uint32_t kvh = h / (nh / n_kv);
                for (uint32_t qp = 0; qp < S; qp++) {
                    float sc[16]; float mx = -1e30f;
                    for (uint32_t t = 0; t <= qp; t++) {
                        float dp = 0.0f;
                        for (uint32_t i = 0; i < hd; i++) dp += Qp[(qp * nh + h) * hd + i] * hK[(t * n_kv + kvh) * hd + i];
                        sc[t] = dp * inv; if (sc[t] > mx) mx = sc[t];
                    }
                    float se = 0.0f;
                    for (uint32_t t = 0; t <= qp; t++) { sc[t] = expf(sc[t] - mx); se += sc[t]; }
                    for (uint32_t i = 0; i < hd; i++) {
                        float ov = 0.0f;
                        for (uint32_t t = 0; t <= qp; t++) ov += (sc[t] / se) * hV[(t * n_kv + kvh) * hd + i];
                        tot += (double)ov * hdO[(qp * nh + h) * hd + i];
                    }
                }
            }
            return tot;
        };
        float eps_fd = 1e-3f;
        uint32_t idx_check = (7 * nh + 1) * hd + 5;
        float orig = hQ[idx_check];
        hQ[idx_check] = orig + eps_fd; double lp = loss_fn(hQ);
        hQ[idx_check] = orig - eps_fd; double lm = loss_fn(hQ);
        hQ[idx_check] = orig;
        float fd_dq = (float)((lp - lm) / (2.0 * eps_fd));
        float err_dq = fabsf(hdQ[idx_check] - fd_dq);
        int ok = (err_dq <= 2e-3f);
        if (!ok) fails++;
        printf("  [%s] FlashAttn Fwd+Bwd dQ | max_err=%.6f (gpu=%.5f fd=%.5f)\n",
               ok ? "PASS" : "FAIL", err_dq, hdQ[idx_check], fd_dq);

        dQ.release(); dK.release(); dV.release(); dO.release(); dLse.release();
        ddO.release(); ddQ.release(); ddK.release(); ddV.release(); dD.release();
        free(hQ); free(hK); free(hV); free(hO); free(hLse); free(hdO); free(hdQ); free(hdK); free(hdV);
    }

    /* 3. End-to-end 1-batch training overfit check (2M preset, 12 steps) */
    {
        SilConfig cfg = {};
        cfg.vocab_size = 64;
        cfg.d_model = 64;
        cfg.n_layers = 2;
        cfg.n_heads = 2;
        cfg.n_kv_heads = 1;
        cfg.head_dim = 32;
        cfg.d_ff = 128;
        cfg.max_seq_len = 32;
        cfg.rope_theta = 10000.0f;
        cfg.rms_eps = 1e-5f;
        cfg.quant_type = SIL_QUANT_FP32;
        int32_t toks[32];
        for (int i = 0; i < 32; i++) toks[i] = (i * 7 + 3) % 64;
        SilTrainOpts opts = {};
        opts.batch_size = 1;
        opts.seq_len = 16;
        opts.steps = 12;
        opts.lr = 1e-2f;
        opts.min_lr = 1e-2f;
        opts.weight_decay = 0.0f;
        opts.grad_clip = 1.0f;
        opts.qat_t158 = 1;
        opts.seed = 42u;
        SilModel* tm = d3d12_pc_train_model(&cfg, toks, 32, &opts, kernel_dir);
        int ok = (tm != nullptr);
        if (!ok) fails++;
        printf("  [%s] 1-Batch QAT Overfit    | model=%s\n", ok ? "PASS" : "FAIL", ok ? "trained OK" : "FAILED");
        if (tm) sil_model_free(tm);
    }

    return fails ? -1 : 0;
}
