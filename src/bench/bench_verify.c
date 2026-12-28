#include "bench/bench_internal.h"

int cmd_verify(const char* model_path, const char* draft_path) {
    SilModel* m = sil_model_load(model_path);
    if (!m) { fprintf(stderr, "[VERIFY] Failed to load %s\n", model_path); return 1; }
    printf("[VERIFY] Model: %s (%s, d=%d, L=%d, quant=%s)\n",
           model_path, sil_quant_name(m->cfg.quant_type), m->cfg.d_model, m->cfg.n_layers, sil_quant_name(m->cfg.quant_type));

    const int N_TEST = 12;
    int32_t prompt[4] = { 1, 32, 65, 97 };
    for (int i = 0; i < 4; i++) prompt[i] %= m->cfg.vocab_size;

    float* ref_logits = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
    float* test_logits = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
    int32_t ref_toks[16], test_toks[16];
    (void)test_toks;

    /* 1. CPU AVX1 / Jaguar reference */
#if SIL_HAVE_JAGUAR
    SilJaguarState* cpu = jaguar_state_create(m, 6);
    int32_t cur = prompt[0];
    for (int i = 0; i < N_TEST; i++) {
        int32_t next = jaguar_forward_token(cpu, cur, i, (i == N_TEST - 1) ? ref_logits : NULL);
        ref_toks[i] = next;
        cur = (i + 1 < 4) ? prompt[i + 1] : next;
    }
    jaguar_state_free(cpu);
    printf("  [%s] %-28s tokens[0..3]: %d %d %d %d\n",
           "PASS", "Jaguar AVX1 (6T 2-Cluster)",
           ref_toks[0], ref_toks[1], ref_toks[2], ref_toks[3]);
#else
    SilCpuState* cpu = cpu_state_create(m, 4);
    int32_t cur = prompt[0];
    for (int i = 0; i < N_TEST; i++) {
        int32_t next = cpu_forward_token(cpu, cur, i, (i == N_TEST - 1) ? ref_logits : NULL);
        ref_toks[i] = next;
        cur = (i + 1 < 4) ? prompt[i + 1] : next;
    }
    cpu_state_free(cpu);
    printf("  [%s] %-28s tokens[0..3]: %d %d %d %d\n",
           "PASS", SIL_HAVE_X86_AVX1 ? "CPU AVX1 (2T Physical-Pinned)" : "Portable C99 Scalar",
           ref_toks[0], ref_toks[1], ref_toks[2], ref_toks[3]);
#endif

    int failures = 0;
#if SIL_HAVE_X86_AVX1
    {
        SilScalarState* sc = cpu_scalar_create(m, 1, 0);
        cur = prompt[0];
        for (int i = 0; i < N_TEST; i++) {
            int32_t next = cpu_scalar_forward_token(sc, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
            test_toks[i] = next;
            cur = (i + 1 < 4) ? prompt[i + 1] : next;
        }
        cpu_scalar_free(sc);
        float max_diff_sc = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > max_diff_sc) max_diff_sc = d;
        }
        int smatch = 1;
        for (int i = 0; i < N_TEST; i++) if (test_toks[i] != ref_toks[i]) smatch = 0;
        printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
               (smatch && max_diff_sc < 5e-3f) ? "PASS" : "WARN",
               "Portable C99 Scalar", max_diff_sc, smatch ? "100% EXACT" : "MISMATCH");
        if (!smatch || max_diff_sc > 1e-2f) failures++;
    }

    if (m->cfg.quant_type == SIL_QUANT_T158) {
#if SIL_HAVE_JAGUAR
        SilJaguarState* cpu8 = jaguar_state_create_ex(m, 6, 1);
        cur = prompt[0];
        for (int i = 0; i < N_TEST; i++) {
            int32_t next = jaguar_forward_token(cpu8, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
            test_toks[i] = next;
            cur = (i + 1 < 4) ? prompt[i + 1] : next;
        }
        jaguar_state_free(cpu8);
#else
        SilCpuState* cpu8 = cpu_state_create_ex(m, 2, 1);
        cur = prompt[0];
        for (int i = 0; i < N_TEST; i++) {
            int32_t next = cpu_forward_token(cpu8, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
            test_toks[i] = next;
            cur = (i + 1 < 4) ? prompt[i + 1] : next;
        }
        cpu_state_free(cpu8);
#endif
        float max_diff8 = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > max_diff8) max_diff8 = d;
        }
        int matched = 0;
        for (int i = 0; i < N_TEST; i++) if (test_toks[i] == ref_toks[i]) matched++;
        printf("  [%s] CPU SSSE3 pshufb INT8     | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
               (max_diff8 <= 0.5f) ? "PASS" : "WARN",
               max_diff8, matched, N_TEST,
               (matched == N_TEST) ? "100% EXACT" : "--fast-int8");
        if (max_diff8 > 0.5f) failures++;
    }

    {
        SilKvType kv_tests[2] = { SIL_KV_FP16, SIL_KV_INT8 };
        const char* kv_labels[2] = { "CPU AVX1 KV-FP16 (F16C)", "CPU AVX1 KV-INT8" };
        float kv_tol[2] = { 0.05f, 0.60f };
        for (int kti = 0; kti < 2; kti++) {
#if SIL_HAVE_JAGUAR
            SilJaguarState* ck = jaguar_state_create_opts(m, 6, 0, kv_tests[kti]);
            cur = prompt[0];
            for (int i = 0; i < N_TEST; i++) {
                int32_t next = jaguar_forward_token(ck, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            jaguar_state_free(ck);
#else
            SilCpuState* ck = cpu_state_create_opts(m, 2, 0, kv_tests[kti]);
            cur = prompt[0];
            for (int i = 0; i < N_TEST; i++) {
                int32_t next = cpu_forward_token(ck, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            cpu_state_free(ck);
#endif
            float md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > md) md = d;
            }
            int kmatch = 0;
            for (int i = 0; i < N_TEST; i++) if (test_toks[i] == ref_toks[i]) kmatch++;
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
                   (md <= kv_tol[kti]) ? "PASS" : "WARN",
                   kv_labels[kti], md, kmatch, N_TEST,
                   (kmatch == N_TEST) ? "100% EXACT" : sil_kv_name(kv_tests[kti]));
            if (md > kv_tol[kti]) failures++;
        }
    }
#else
    {
        SilScalarState* sk = cpu_scalar_create_kv(m, 1, 0, SIL_KV_FP16);
        cur = prompt[0];
        for (int i = 0; i < N_TEST; i++) {
            int32_t next = cpu_scalar_forward_token(sk, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
            test_toks[i] = next;
            cur = (i + 1 < 4) ? prompt[i + 1] : next;
        }
        cpu_scalar_free(sk);
        float md = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > md) md = d;
        }
        int kmatch = 0;
        for (int i = 0; i < N_TEST; i++) if (test_toks[i] == ref_toks[i]) kmatch++;
        printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
               (md <= 0.05f) ? "PASS" : "WARN",
               "Portable Scalar KV-FP16", md, kmatch, N_TEST,
               (kmatch == N_TEST) ? "100% EXACT" : "fp16");
        if (md > 0.05f) failures++;
    }
#endif

#if SIL_HAVE_X86_AVX2
    {
        SilAvx2State* a2 = avx2_state_create_opts(m, 8, 0, SIL_KV_FP32);
        if (a2) {
            cur = prompt[0];
            for (int i = 0; i < N_TEST; i++) {
                int32_t next = avx2_forward_token(a2, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            avx2_state_free(a2);
            float md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > md) md = d;
            }
            int match = 1;
            for (int i = 0; i < N_TEST; i++) if (test_toks[i] != ref_toks[i]) match = 0;
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
                   (match && md <= 5e-3f) ? "PASS" : "WARN", "CPU AVX2 FMA3/F16C (8T)",
                   md, match ? "100% EXACT" : "MISMATCH");
            if (!match || md > 1e-2f) failures++;
        }
        SilAvx2State* av = avx2_state_create_opts(m, 8, 1, SIL_KV_FP32);
        if (av) {
            cur = prompt[0];
            for (int i = 0; i < N_TEST; i++) {
                int32_t next = avx2_forward_token(av, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            avx2_state_free(av);
            float md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > md) md = d;
            }
            int matched = 0;
            for (int i = 0; i < N_TEST; i++) if (test_toks[i] == ref_toks[i]) matched++;
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
                   (md <= 0.5f) ? "PASS" : "WARN", "CPU AVX2/VNNI INT8 (8T)",
                   md, matched, N_TEST, (matched == N_TEST) ? "100% EXACT" : "avx2_vnni");
            if (md > 0.5f) failures++;
        }
    }
#endif

#if SIL_HAVE_D3D12_PC
    {
        SilD3d12PcTarget targets[2] = { SIL_D3D12_PC_RDNA3, SIL_D3D12_PC_XE };
        const char* tlabels[2] = { "RDNA3 D3D12 (RX 7900 XTX)", "Intel Xe D3D12 (UHD 770)" };
        for (int ti = 0; ti < 2; ti++) {
            SilD3d12PcState* dg = d3d12_pc_state_create_kv(m, targets[ti], SIL_KV_FP32, 0, "kernels");
            if (!dg) {
                printf("  [SKIP] %s (adapter unavailable)\n", tlabels[ti]);
                continue;
            }
            cur = prompt[0];
            for (int i = 0; i < N_TEST; i++) {
                int32_t next = d3d12_pc_forward_token(dg, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            float max_diff = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > max_diff) max_diff = d;
            }
            int tok_match = 1;
            for (int i = 0; i < N_TEST; i++) if (test_toks[i] != ref_toks[i]) tok_match = 0;
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s (%s)\n",
                   (tok_match && max_diff <= 5e-3f) ? "PASS" : "WARN",
                   tlabels[ti], max_diff, tok_match ? "100% EXACT" : "MISMATCH", d3d12_pc_device_name(dg));
            if (!tok_match || max_diff > 1e-2f) failures++;
            d3d12_pc_state_free(dg);
        }
    }
#endif

    failures += bench_verify_legacy_gpu(m, draft_path, N_TEST, prompt, ref_toks, ref_logits, test_logits, test_toks);

    free(ref_logits);
    free(test_logits);
    sil_model_free(m);
    return failures ? 1 : 0;
}
