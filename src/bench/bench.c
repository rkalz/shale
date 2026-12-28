#include "bench/bench.h"
#include "core/silicon_format.h"
#include "core/platform.h"
#include "core/bpe.h"
#include "backends/backend.h"
#include "backends/cpu/cpu_scalar.h"
#include "backends/cpu/cpu_avx1.h"
#include "backends/cpu/cpu_avx2.h"
#include "backends/cpu/cpu_jaguar.h"
#include "backends/opencl/gpu_engine.h"
#include "backends/d3d12/d3d12_engine.h"
#include "backends/d3d12_pc/d3d12_pc_engine.h"
#include "backends/vulkan_wmma/vk_wmma_engine.h"
#include "runtime/speculative.h"
#include "runtime/rag.h"
#include "runtime/grammar.h"
#include "eval/eval.h"
#include "train/crema.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double wall_sec(void) {
    return sil_now_sec();
}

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

#if SIL_HAVE_D3D12
    {
        SilKvType dkv[3] = { SIL_KV_FP32, SIL_KV_FP16, SIL_KV_INT8 };
        const char* dnames[3] = { "GCN 1.1 D3D12 (KV-FP32)", "GCN 1.1 D3D12 (KV-FP16)", "GCN 1.1 D3D12 (KV-INT8)" };
        float dtols[3] = { 5e-3f, 0.05f, 0.60f };
        for (int di = 0; di < 3; di++) {
            SilD3d12State* dg = d3d12_state_create_kv(m, dkv[di], "kernels");
            if (!dg) {
                printf("  [SKIP] %s (D3D12 hardware unavailable)\n", dnames[di]);
                continue;
            }
            cur = prompt[0];
            for (int i = 0; i < N_TEST; i++) {
                int32_t next = d3d12_forward_token(dg, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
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
                   (tok_match && max_diff <= dtols[di]) ? "PASS" : "WARN",
                   dnames[di], max_diff, tok_match ? "100% EXACT" : "MISMATCH", d3d12_device_name(dg));
            if (!tok_match || max_diff > dtols[di] * 2.0f) failures++;
            if (di == 1 && m->cfg.vocab_size >= 4096) {
                cur = prompt[0];
                for (int i = 0; i < N_TEST; i++) {
                    int32_t next = d3d12_forward_token_hybrid(dg, cur, i, 4, (i == N_TEST - 1) ? test_logits : NULL);
                    test_toks[i] = next;
                    cur = (i + 1 < 4) ? prompt[i + 1] : next;
                }
                float hdiff = 0.0f;
                for (int v = 0; v < m->cfg.vocab_size; v++) {
                    float d = fabsf(test_logits[v] - ref_logits[v]);
                    if (d > hdiff) hdiff = d;
                }
                int hmatch = 1;
                for (int i = 0; i < N_TEST; i++) if (test_toks[i] != ref_toks[i]) hmatch = 0;
                printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
                       (hmatch && hdiff <= dtols[di]) ? "PASS" : "WARN",
                       "Hybrid CPU+GPU (LM-Head Split)", hdiff, hmatch ? "100% EXACT" : "MISMATCH");
                if (!hmatch || hdiff > dtols[di] * 2.0f) failures++;
            }
            if (di == 1) {
                int32_t pre_seq[16];
                for (int i = 0; i < 4; i++) pre_seq[i] = prompt[i];
                for (int i = 4; i < N_TEST; i++) pre_seq[i] = ref_toks[i - 1];
                float* b_logits = (float*)malloc((size_t)4 * (size_t)m->cfg.vocab_size * sizeof(float));
                if (b_logits) {
                    d3d12_state_reset_kv(dg);
                    d3d12_prefill_tokens(dg, pre_seq, N_TEST - 4, 0);
                    d3d12_forward_batch_tokens(dg, pre_seq + (N_TEST - 4), 4, N_TEST - 4, b_logits);
                    int b_arg_ok = 0;
                    for (int k = 0; k < 4; k++) {
                        const float* row = b_logits + (size_t)k * (size_t)m->cfg.vocab_size;
                        int32_t best = 0;
                        float bv = row[0];
                        for (int v = 1; v < m->cfg.vocab_size; v++) {
                            if (row[v] > bv) { bv = row[v]; best = v; }
                        }
                        if (best == ref_toks[(N_TEST - 4) + k]) b_arg_ok++;
                    }
                    const float* last_row = b_logits + (size_t)3 * (size_t)m->cfg.vocab_size;
                    float bdiff = 0.0f;
                    for (int v = 0; v < m->cfg.vocab_size; v++) {
                        float d = fabsf(last_row[v] - ref_logits[v]);
                        if (d > bdiff) bdiff = d;
                    }
                    int bok = (b_arg_ok == 4 && bdiff <= dtols[di]);
                    printf("  [%s] %-26s | max_logit_err=%.6f | argmax=%d/4 (%s)\n",
                           bok ? "PASS" : "FAIL",
                           "GCN 1.1 D3D12 Batch Verify (4-tok)", bdiff, b_arg_ok,
                           (b_arg_ok == 4) ? "100% EXACT" : "MISMATCH");
                    if (!bok) failures++;
                    free(b_logits);
                }
            }
            if (di >= 1 && m->cfg.max_seq_len >= 132) {
                int32_t sk_toks[129];
                for (int i = 0; i < 129; i++) sk_toks[i] = (i % 64) + 1;
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
                SilJaguarState* sk_cpu = jaguar_state_create_opts(m, 4, 0, dkv[di]);
#else
                SilScalarState* sk_cpu = cpu_scalar_create_kv(m, 1, 0, dkv[di]);
#endif
                float* sk_ref = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
                float* sk_gpu = (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float));
                if (sk_cpu && sk_ref && sk_gpu) {
                    int32_t r_tok = 0, g_tok = 0;
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
                    for (int i = 0; i < 128; i++) jaguar_forward_token(sk_cpu, sk_toks[i], i, NULL);
                    r_tok = jaguar_forward_token(sk_cpu, sk_toks[128], 128, sk_ref);
#else
                    for (int i = 0; i < 128; i++) cpu_scalar_forward_token(sk_cpu, sk_toks[i], i, NULL);
                    r_tok = cpu_scalar_forward_token(sk_cpu, sk_toks[128], 128, sk_ref);
#endif
                    d3d12_state_reset_kv(dg);
                    d3d12_prefill_tokens(dg, sk_toks, 128, 0);
                    g_tok = d3d12_forward_token(dg, sk_toks[128], 128, sk_gpu);
                    float sk_diff = 0.0f;
                    for (int v = 0; v < m->cfg.vocab_size; v++) {
                        float d = fabsf(sk_gpu[v] - sk_ref[v]);
                        if (d > sk_diff) sk_diff = d;
                    }
                    int sk_ok = (r_tok == g_tok && sk_diff <= dtols[di]);
                    printf("  [%s] %-26s | max_logit_err=%.6f | greedy=%s (%d vs %d)\n",
                           sk_ok ? "PASS" : "FAIL",
                           (di == 1) ? "GCN 1.1 Split-K FP16 (pos=128)" : "GCN 1.1 Split-K INT8 (pos=128)",
                           sk_diff, (r_tok == g_tok) ? "100% EXACT" : "MISMATCH", g_tok, r_tok);
                    if (!sk_ok) failures++;
                }
                free(sk_ref); free(sk_gpu);
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
                if (sk_cpu) jaguar_state_free(sk_cpu);
#else
                if (sk_cpu) cpu_scalar_free(sk_cpu);
#endif
            }
            if (m->cfg.max_seq_len >= 540) {
        int32_t st = 1;
        d3d12_forward_token(dg, 1, 512, NULL);
        double st0 = wall_sec();
        for (int i = 0; i < 16; i++) st = d3d12_forward_token(dg, st, 512 + i, NULL);
        double stps_f16 = 16.0 / (wall_sec() - st0);
        double stps_i8 = 0.0;
        SilD3d12State* dg8 = d3d12_state_create_kv(m, SIL_KV_INT8, "kernels");
        if (dg8) {
            d3d12_forward_token(dg8, 1, 512, NULL);
            double si0 = wall_sec();
            for (int i = 0; i < 16; i++) st = d3d12_forward_token(dg8, st, 512 + i, NULL);
            stps_i8 = 16.0 / (wall_sec() - si0);
            d3d12_state_free(dg8);
        }
        printf("  %-32s | FP16=%6.2f tok/s | INT8=%6.2f tok/s\n",
               "GCN 1.1 Split-K ctx=512", stps_f16, stps_i8);
    }
    d3d12_state_free(dg);
        }
    }
#endif

#if SIL_HAVE_OPENCL
    const char* bnames[4] = { "GT 740M Fused", "GT 740M 2-SMX Megakernel", "Intel HD 4000 SLM", "Intel HD 4000 1-WG Mega" };
    SilGpuBackend btypes[4] = { SIL_BACKEND_GT740M, SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000, SIL_BACKEND_HD4000_MEGA };

    for (int b = 0; b < 4; b++) {
        SilGpuState* gpu = gpu_state_create(m, btypes[b], "kernels");
        if (!gpu) {
            printf("  [FAIL] %s init failed!\n", bnames[b]);
            failures++;
            continue;
        }
        cur = prompt[0];
        for (int i = 0; i < N_TEST; i++) {
            int32_t next = gpu_forward_token(gpu, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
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
               (tok_match && max_diff < 5e-3f) ? "PASS" : "WARN",
               bnames[b], max_diff, tok_match ? "100% EXACT" : "MISMATCH", gpu_device_name(gpu));
        if (!tok_match || max_diff > 1e-2f) failures++;
        if (btypes[b] == SIL_BACKEND_GT740M_MEGA || btypes[b] == SIL_BACKEND_HD4000_MEGA) {
            int32_t burst_toks[16] = {0};
            gpu_state_reset_kv(gpu);
            for (int i = 0; i < 3; i++) gpu_forward_token(gpu, prompt[i], i, NULL);
            gpu_forward_tokens_mega(gpu, prompt[3], 3, N_TEST - 3, burst_toks);
            int bmatch = 1;
            for (int i = 0; i < N_TEST - 3; i++) {
                if (burst_toks[i] != ref_toks[3 + i]) bmatch = 0;
            }
            const char* blabel = (btypes[b] == SIL_BACKEND_HD4000_MEGA) ? "Intel HD 4000 Mega Burst" : "GT 740M Megakernel Burst";
            printf("  [%s] %-26s | steps=%d | greedy_match=%s\n",
                   bmatch ? "PASS" : "FAIL", blabel, N_TEST - 3, bmatch ? "100% EXACT" : "MISMATCH");
            if (!bmatch) failures++;
        }
        gpu_state_free(gpu);
    }

    /* GPU Packed FP16 & HD 4000 INT8 KV Cache parity */
    {
        SilGpuBackend kv_btypes[3] = { SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000_MEGA, SIL_BACKEND_HD4000_MEGA };
        SilKvType     kv_qtypes[3] = { SIL_KV_FP16,             SIL_KV_FP16,             SIL_KV_INT8 };
        const char*   kv_names[3]  = { "GT 740M 2-SMX KV-FP16", "Intel HD 4000 1-WG KV-FP16", "Intel HD 4000 1-WG KV-INT8" };
        float         kv_tols[3]   = { 0.05f,                   0.05f,                   0.60f };
        for (int kb = 0; kb < 3; kb++) {
            SilGpuState* gk = gpu_state_create_kv(m, kv_btypes[kb], kv_qtypes[kb], "kernels");
            if (!gk) {
                printf("  [FAIL] %s init failed!\n", kv_names[kb]);
                failures++;
                continue;
            }
            cur = prompt[0];
            for (int i = 0; i < N_TEST; i++) {
                int32_t next = gpu_forward_token(gk, cur, i, (i == N_TEST - 1) ? test_logits : NULL);
                test_toks[i] = next;
                cur = (i + 1 < 4) ? prompt[i + 1] : next;
            }
            float md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > md) md = d;
            }
            int matched = 0;
            for (int i = 0; i < N_TEST; i++) if (test_toks[i] == ref_toks[i]) matched++;
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%d/%d (%s)\n",
                   (matched == N_TEST && md <= kv_tols[kb]) ? "PASS" : "WARN",
                   kv_names[kb], md, matched, N_TEST,
                   (matched == N_TEST) ? "100% EXACT" : "MISMATCH");
            if (matched != N_TEST || md > kv_tols[kb]) failures++;
            gpu_state_free(gk);
        }
    }

    /* Batched & Megakernel Prompt Prefill Parity (11-tok prefill + 1-tok decode == step-by-step ref) */
    {
        int32_t pre_seq[16];
        for (int i = 0; i < 4; i++) pre_seq[i] = prompt[i];
        for (int i = 4; i < N_TEST; i++) pre_seq[i] = ref_toks[i - 1];

        SilCpuState* cp = cpu_state_create(m, 2);
        cpu_prefill_tokens(cp, pre_seq, N_TEST - 1, 0);
        int32_t c_last = cpu_forward_token(cp, pre_seq[N_TEST - 1], N_TEST - 1, test_logits);
        cpu_state_free(cp);
        float c_md = 0.0f;
        for (int v = 0; v < m->cfg.vocab_size; v++) {
            float d = fabsf(test_logits[v] - ref_logits[v]);
            if (d > c_md) c_md = d;
        }
        int c_ok = (c_last == ref_toks[N_TEST - 1] && c_md <= 1e-4f);
        printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
               c_ok ? "PASS" : "FAIL", "CPU AVX1 Prefill (11+1)", c_md, c_ok ? "100% EXACT" : "MISMATCH");
        if (!c_ok) failures++;

        if (m->cfg.quant_type == SIL_QUANT_T158) {
            SilCpuState* cp8 = cpu_state_create_opts(m, 2, 1, SIL_KV_FP32);
            cpu_prefill_tokens(cp8, pre_seq, N_TEST - 1, 0);
            int32_t c8_last = cpu_forward_token(cp8, pre_seq[N_TEST - 1], N_TEST - 1, test_logits);
            cpu_state_free(cp8);
            float c8_md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > c8_md) c8_md = d;
            }
            int c8_ok = (c8_last == ref_toks[N_TEST - 1] && c8_md <= 0.5f);
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
                   c8_ok ? "PASS" : "FAIL", "CPU INT8 Prefill (11+1)", c8_md,
                   (c8_last == ref_toks[N_TEST - 1]) ? "100% EXACT" : "MISMATCH");
            if (!c8_ok) failures++;
        }

        SilGpuBackend pf_btypes[3] = { SIL_BACKEND_GT740M, SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000_MEGA };
        const char* pf_names[3]   = { "GT 740M Vec-LUT Prefill", "GT 740M Mega Prefill", "HD 4000 1-WG Prefill" };
        for (int pb = 0; pb < 3; pb++) {
            SilGpuState* gp = gpu_state_create_kv(m, pf_btypes[pb], SIL_KV_FP32, "kernels");
            if (!gp) {
                printf("  [FAIL] %s init failed!\n", pf_names[pb]);
                failures++;
                continue;
            }
            gpu_prefill_tokens(gp, pre_seq, N_TEST - 1, 0);
            int32_t g_last = gpu_forward_token(gp, pre_seq[N_TEST - 1], N_TEST - 1, test_logits);
            gpu_state_free(gp);
            float g_md = 0.0f;
            for (int v = 0; v < m->cfg.vocab_size; v++) {
                float d = fabsf(test_logits[v] - ref_logits[v]);
                if (d > g_md) g_md = d;
            }
            int g_ok = (g_last == ref_toks[N_TEST - 1] && g_md <= 5e-3f);
            printf("  [%s] %-26s | max_logit_err=%.6f | greedy_match=%s\n",
                   g_ok ? "PASS" : "FAIL", pf_names[pb], g_md, g_ok ? "100% EXACT" : "MISMATCH");
            if (!g_ok) failures++;
        }
    }

    if (draft_path) {
        SilModel* dm = sil_model_load(draft_path);
        if (dm) {
            SpecEngine* se = spec_engine_create(m, dm, SPEC_DRAFT_CPU_AVX1, 4, "kernels");
            if (se) {
                int32_t spec_out[16];
                int n_gen = spec_generate(se, prompt, 4, N_TEST - 3, spec_out);
                int match = (n_gen == N_TEST - 3);
                for (int i = 0; i < n_gen && i < N_TEST - 3; i++) {
                    if (spec_out[i] != ref_toks[3 + i]) match = 0;
                }
                printf("  [%s] Speculative CPU+GT740M    | gen=%d | accepted=%d/%d | ssd=%d/%d | greedy_match=%s\n",
                       match ? "PASS" : "FAIL", n_gen, se->total_accepted, se->total_drafted,
                       se->ssd_hits, se->ssd_attempts, match ? "100% EXACT" : "MISMATCH");
                if (!match) failures++;
                spec_engine_free(se);
            }
            SpecEngine* se3 = spec_engine_create(m, dm, SPEC_DRAFT_3WAY, 4, "kernels");
            if (se3) {
                int32_t spec_out[16];
                int n_gen = spec_generate(se3, prompt, 4, N_TEST - 3, spec_out);
                int match = (n_gen == N_TEST - 3);
                for (int i = 0; i < n_gen && i < N_TEST - 3; i++) {
                    if (spec_out[i] != ref_toks[3 + i]) match = 0;
                }
                printf("  [%s] Speculative 3-Way Whole   | gen=%d | accepted=%d/%d | ssd=%d/%d alt=%d | greedy_match=%s\n",
                       match ? "PASS" : "FAIL", n_gen, se3->total_accepted, se3->total_drafted,
                       se3->ssd_hits, se3->ssd_attempts, se3->ssd_alt_hits, match ? "100% EXACT" : "MISMATCH");
                if (!match) failures++;
                spec_engine_free(se3);
            }
            sil_model_free(dm);
        }
    }
#else
    (void)draft_path;
#endif

    free(ref_logits);
    free(test_logits);
    sil_model_free(m);
    return failures ? 1 : 0;
}

#if SIL_HAVE_D3D12
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
typedef struct {
    SilJaguarState* cpu;
    volatile LONG   stop_flag;
    int32_t         max_pos;
    int             done;
    double          elapsed;
} HybCpuStreamTask;

static SilThreadRet SIL_THREAD_CALL hyb_cpu_stream_worker(void* arg) {
    HybCpuStreamTask* t = (HybCpuStreamTask*)arg;
    double c0 = wall_sec();
    int32_t tok = 1;
    int step = 0;
    while (!InterlockedCompareExchange(&t->stop_flag, 0, 0)) {
        tok = jaguar_forward_token(t->cpu, tok, step % t->max_pos, NULL);
        step++;
    }
    t->done = step;
    t->elapsed = wall_sec() - c0;
    return (SilThreadRet)0;
}
#endif

static void bench_d3d12_and_hybrid(const SilModel* m, int n_toks, double active_gb) {
    SilD3d12State* dg = d3d12_state_create_kv(m, SIL_KV_FP16, "kernels");
    if (!dg) {
        printf("  %-32s | SKIP (OOM guard or D3D12 unavailable)\n", "GCN 1.1 D3D12 Compute (12 CU)");
        return;
    }
    for (int w = 0; w < 2; w++) d3d12_forward_token(dg, w + 1, w, NULL);
    double t0 = wall_sec();
    int32_t tok = 1;
    for (int i = 0; i < n_toks; i++) tok = d3d12_forward_token(dg, tok, i % (m->cfg.max_seq_len - 1), NULL);
    double dt = wall_sec() - t0;
    double tps = (double)n_toks / dt;
    double gbps = tps * active_gb;
    printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% DDR3 BW)\n",
           "GCN 1.1 D3D12 Compute (12 CU)", tps, 1000.0 / tps, gbps, (gbps / 68.3) * 100.0);
    {
        int32_t* btoks = (int32_t*)calloc((size_t)(n_toks > 0 ? n_toks : 1), sizeof(int32_t));
        if (btoks) {
            double bt0 = wall_sec();
            int got = d3d12_decode_burst(dg, 1, 0, n_toks, btoks);
            double bdt = wall_sec() - bt0;
            double btps = (bdt > 1e-9 && got > 0) ? ((double)got / bdt) : 0.0;
            double bgbps = btps * active_gb;
            printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% DDR3 BW)\n",
                   "GCN 1.1 D3D12 Burst (16-tok)", btps, (btps > 0.0) ? (1000.0 / btps) : 0.0, bgbps, (bgbps / 68.3) * 100.0);
            free(btoks);
        }
    }
    d3d12_profile_decode(dg, 1, 32);
    if (m->cfg.max_seq_len > 256) d3d12_profile_decode(dg, 1, 256);
#if SIL_HAVE_JAGUAR && !defined(SIL_SINGLE_THREAD)
    if (m->cfg.vocab_size >= 16384 && !(m->cfg.arch_flags & SIL_FLAG_SOFTCAP)) {
        double ht0 = wall_sec();
        int32_t htok = 1;
        for (int i = 0; i < n_toks; i++) htok = d3d12_forward_token_hybrid(dg, htok, i % (m->cfg.max_seq_len - 1), 4, NULL);
        double hdt = wall_sec() - ht0;
        double htps = (double)n_toks / hdt;
        double hgbps = htps * active_gb;
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% DDR3 BW)\n",
               "Hybrid CPU+GPU (LM-Head Split)", htps, 1000.0 / htps, hgbps, (hgbps / 68.3) * 100.0);
    }
    {
        int use_i8 = (m->cfg.quant_type == SIL_QUANT_T158) ? 1 : 0;
        SilJaguarState* jcpu = jaguar_state_create_opts(m, 4, use_i8, SIL_KV_FP16);
        if (!jcpu && use_i8) jcpu = jaguar_state_create_opts(m, 4, 0, SIL_KV_FP16);
        if (jcpu) {
            int gpu_steps = (n_toks >= 8) ? n_toks : 8;
            int32_t* btoks = (int32_t*)calloc((size_t)gpu_steps, sizeof(int32_t));
            if (btoks) {
                for (int w = 0; w < 2; w++) jaguar_forward_token(jcpu, w + 1, w, NULL);
                HybCpuStreamTask ctask = { jcpu, 0, (m->cfg.max_seq_len > 1) ? (m->cfg.max_seq_len - 1) : 1, 0, 0.0 };
                double st0 = wall_sec();
                SilThread cth = sil_thread_create(hyb_cpu_stream_worker, &ctask);
                int gdone = 0;
                while (gdone < gpu_steps || (wall_sec() - st0) < 0.25) {
                    int batch = gpu_steps;
                    int r = d3d12_decode_burst(dg, 1, 0, batch, btoks);
                    gdone += (r > 0) ? r : batch;
                    if (gdone >= 256) break;
                }
                InterlockedExchange(&ctask.stop_flag, 1);
                sil_thread_join(cth);
                double sdt = wall_sec() - st0;
                double aggr_tps = (sdt > 1e-9) ? ((double)(gdone + ctask.done) / sdt) : 0.0;
                double aggr_gbps = aggr_tps * active_gb;
                printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% DDR3 BW) [GPU=%d CPU=%d]\n",
                       "Hybrid CPU+GPU (2-Stream Aggr)", aggr_tps, (aggr_tps > 0.0) ? (1000.0 / aggr_tps) : 0.0,
                       aggr_gbps, (aggr_gbps / 68.3) * 100.0, gdone, ctask.done);
                free(btoks);
            }
            jaguar_state_free(jcpu);
        }
    }
#endif
    if (m->cfg.max_seq_len >= 540) {
        int32_t st = 1;
        d3d12_forward_token(dg, 1, 512, NULL);
        double st0 = wall_sec();
        for (int i = 0; i < 16; i++) st = d3d12_forward_token(dg, st, 512 + i, NULL);
        double stps_f16 = 16.0 / (wall_sec() - st0);
        double stps_i8 = 0.0;
        SilD3d12State* dg8 = d3d12_state_create_kv(m, SIL_KV_INT8, "kernels");
        if (dg8) {
            d3d12_forward_token(dg8, 1, 512, NULL);
            double si0 = wall_sec();
            for (int i = 0; i < 16; i++) st = d3d12_forward_token(dg8, st, 512 + i, NULL);
            stps_i8 = 16.0 / (wall_sec() - si0);
            d3d12_state_free(dg8);
        }
        printf("  %-32s | FP16=%6.2f tok/s | INT8=%6.2f tok/s\n",
               "GCN 1.1 Split-K ctx=512", stps_f16, stps_i8);
    }
    d3d12_state_free(dg);
}
#endif

static void bench_one_model(const SilModel* m, const char* label, int n_tokens) {
    double active_mb = (double)sil_model_active_bytes(m) / (1024.0 * 1024.0);
    double active_gb = (double)sil_model_active_bytes(m) / 1e9;
    printf("\n--- %s [%s] (active=%.2f MB/tok) ---\n", label, sil_quant_name(m->cfg.quant_type), active_mb);

    /* CPU 1T / Cluster / Full */
#if SIL_HAVE_JAGUAR
    int tmodes[3] = { 1, 4, 6 };
    const char* tlabels[3] = { "Jaguar AVX1 (1T)", "Jaguar AVX1 (4T 1-Cluster L2)", "Jaguar AVX1 (6T 2-Cluster)" };
    for (int ti = 0; ti < 3; ti++) {
        SilJaguarState* cpu = jaguar_state_create(m, tmodes[ti]);
        if (!cpu) { printf("  %-32s | SKIP (OOM guard)\n", tlabels[ti]); continue; }
        for (int w = 0; w < 3; w++) jaguar_forward_token(cpu, w + 1, w, NULL);
        double t0 = wall_sec();
        int32_t tok = 1;
        for (int i = 0; i < n_tokens; i++) tok = jaguar_forward_token(cpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
        double dt = wall_sec() - t0;
        double tps = (double)n_tokens / dt;
        double gbps = tps * active_gb;
        double sp = jaguar_get_ffn_sparsity(cpu);
        if (ti == 0) {
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
                   tlabels[ti], tps, 1000.0 / tps, gbps, sp);
        } else {
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n", tlabels[ti], tps, 1000.0 / tps, gbps);
        }
        jaguar_state_free(cpu);
    }
    if (m->cfg.quant_type == SIL_QUANT_T158) {
        const char* ilabels[3] = { "Jaguar SSSE3 INT8 (1T)", "Jaguar SSSE3 INT8 (4T 1-Cluster)", "Jaguar SSSE3 INT8 (6T 2-Cluster)" };
        for (int ti = 0; ti < 3; ti++) {
            SilJaguarState* cpu8 = jaguar_state_create_ex(m, tmodes[ti], 1);
            if (!cpu8) { printf("  %-32s | SKIP (OOM guard)\n", ilabels[ti]); continue; }
            for (int w = 0; w < 3; w++) jaguar_forward_token(cpu8, w + 1, w, NULL);
            double t0 = wall_sec();
            int32_t tok = 1;
            for (int i = 0; i < n_tokens; i++) tok = jaguar_forward_token(cpu8, tok, i % (m->cfg.max_seq_len - 1), NULL);
            double dt = wall_sec() - t0;
            double tps = (double)n_tokens / dt;
            double gbps = tps * active_gb;
            double sp = jaguar_get_ffn_sparsity(cpu8);
            if (ti == 0) {
                printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
                       ilabels[ti], tps, 1000.0 / tps, gbps, sp);
            } else {
                printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n", ilabels[ti], tps, 1000.0 / tps, gbps);
            }
            jaguar_state_free(cpu8);
        }
    }
#else
    int tmodes[3] = { 1, 2, 4 };
    const char* tlabels[3] = { "CPU AVX1 (1T)", "CPU AVX1 (2T Physical-Pinned)", "CPU AVX1 (4T HT)" };
    for (int ti = 0; ti < 3; ti++) {
        SilCpuState* cpu = cpu_state_create(m, tmodes[ti]);
        for (int w = 0; w < 3; w++) cpu_forward_token(cpu, w + 1, w, NULL);
        double t0 = wall_sec();
        int32_t tok = 1;
        for (int i = 0; i < n_tokens; i++) tok = cpu_forward_token(cpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
        double dt = wall_sec() - t0;
        double tps = (double)n_tokens / dt;
        double gbps = tps * active_gb;
        double sp = cpu_get_ffn_sparsity(cpu);
        if (ti == 0) {
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
                   tlabels[ti], tps, 1000.0 / tps, gbps, sp);
        } else {
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n", tlabels[ti], tps, 1000.0 / tps, gbps);
        }
        cpu_state_free(cpu);
    }

#if SIL_HAVE_X86_AVX1
    if (m->cfg.quant_type == SIL_QUANT_T158) {
        const char* ilabels[3] = { "CPU SSSE3 INT8 (1T)", "CPU SSSE3 INT8 (2T Physical-Pin)", "CPU SSSE3 INT8 (4T HT)" };
        for (int ti = 0; ti < 3; ti++) {
            SilCpuState* cpu8 = cpu_state_create_ex(m, tmodes[ti], 1);
            for (int w = 0; w < 3; w++) cpu_forward_token(cpu8, w + 1, w, NULL);
            double t0 = wall_sec();
            int32_t tok = 1;
            for (int i = 0; i < n_tokens; i++) tok = cpu_forward_token(cpu8, tok, i % (m->cfg.max_seq_len - 1), NULL);
            double dt = wall_sec() - t0;
            double tps = (double)n_tokens / dt;
            double gbps = tps * active_gb;
            double sp = cpu_get_ffn_sparsity(cpu8);
            if (ti == 0) {
                printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
                       ilabels[ti], tps, 1000.0 / tps, gbps, sp);
            } else {
                printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n", ilabels[ti], tps, 1000.0 / tps, gbps);
            }
            cpu_state_free(cpu8);
        }
    }
#endif
#endif

#if SIL_HAVE_D3D12_PC
    {
#if SIL_HAVE_X86_AVX2
        int nt_list[2] = { 8, 16 };
        const char* nt_tags[2] = { " 8P", "16T" };
        for (int ni = 0; ni < 2; ni++) {
            SilAvx2State* a2 = avx2_state_create_opts(m, nt_list[ni], 0, SIL_KV_FP32);
            if (a2) {
                for (int w = 0; w < 3; w++) avx2_forward_token(a2, w + 1, w, NULL);
                double t0 = wall_sec();
                int32_t tk = 1;
                for (int i = 0; i < n_tokens; i++) tk = avx2_forward_token(a2, tk, i % (m->cfg.max_seq_len - 1), NULL);
                double dt = wall_sec() - t0;
                double tps = (double)n_tokens / (dt > 1e-9 ? dt : 1e-9);
                printf("  AVX2 FMA3/F16C (%s)             | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                       nt_tags[ni], tps, 1000.0 / tps, tps * active_gb);
                avx2_state_free(a2);
            }
        }
        int vt_list[3] = { 4, 8, 16 };
        const char* vt_tags[3] = { " 4P", " 8P", "16T" };
        for (int ni = 0; ni < 3; ni++) {
            SilAvx2State* av = avx2_state_create_opts(m, vt_list[ni], 1, SIL_KV_FP32);
            if (av) {
                for (int w = 0; w < 3; w++) avx2_forward_token(av, w + 1, w, NULL);
                double t0 = wall_sec();
                int32_t tk = 1;
                for (int i = 0; i < n_tokens; i++) tk = avx2_forward_token(av, tk, i % (m->cfg.max_seq_len - 1), NULL);
                double dt = wall_sec() - t0;
                double tps = (double)n_tokens / (dt > 1e-9 ? dt : 1e-9);
                printf("  AVX-VNNI / vpshufb INT8 (%s)    | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                       vt_tags[ni], tps, 1000.0 / tps, tps * active_gb);
                avx2_state_free(av);
            }
        }
#endif
        SilD3d12PcState* xe = d3d12_pc_state_create_kv(m, SIL_D3D12_PC_XE, SIL_KV_FP16, 0, "kernels");
        if (xe) {
            for (int w = 0; w < 3; w++) d3d12_pc_forward_token(xe, w + 1, w, NULL);
            double t0 = wall_sec();
            int32_t tk = 1;
            for (int i = 0; i < n_tokens; i++) tk = d3d12_pc_forward_token(xe, tk, i % (m->cfg.max_seq_len - 1), NULL);
            double dt = wall_sec() - t0;
            double tps = (double)n_tokens / (dt > 1e-9 ? dt : 1e-9);
            printf("  Intel UHD 770 (D3D12 Wave16)     | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                   tps, 1000.0 / tps, tps * active_gb);
            d3d12_pc_state_free(xe);
        }
        SilD3d12PcState* rx = d3d12_pc_state_create_kv(m, SIL_D3D12_PC_RDNA3, SIL_KV_FP16, 0, "kernels");
        if (rx) {
            for (int w = 0; w < 3; w++) d3d12_pc_forward_token(rx, w + 1, w, NULL);
            double t0 = wall_sec();
            int32_t tk = 1;
            for (int i = 0; i < n_tokens; i++) tk = d3d12_pc_forward_token(rx, tk, i % (m->cfg.max_seq_len - 1), NULL);
            double dt = wall_sec() - t0;
            double tps = (double)n_tokens / (dt > 1e-9 ? dt : 1e-9);
            double gbps = tps * active_gb;
            printf("  RX 7900 XTX (D3D12 Wave32)       | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% BW)\n",
                   tps, 1000.0 / tps, gbps, (gbps / 960.0) * 100.0);
            int bsteps = (n_tokens <= 64 && n_tokens < m->cfg.max_seq_len) ? n_tokens : 64;
            if (bsteps < m->cfg.max_seq_len) {
                int32_t btoks[64];
                d3d12_pc_forward_burst(rx, 1, 0, bsteps, btoks);
                double tb0 = wall_sec();
                d3d12_pc_forward_burst(rx, 1, 0, bsteps, btoks);
                double dtb = wall_sec() - tb0;
                double tps_b = (double)bsteps / (dtb > 1e-9 ? dtb : 1e-9);
                double gbps_b = tps_b * active_gb;
                printf("  RX 7900 XTX (D3D12 Burst)        | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% BW)\n",
                       tps_b, 1000.0 / tps_b, gbps_b, (gbps_b / 960.0) * 100.0);
            }
            d3d12_pc_state_free(rx);
        }
    }
#endif

#if SIL_HAVE_D3D12
    bench_d3d12_and_hybrid(m, n_tokens, active_gb);
#endif

#if SIL_HAVE_OPENCL
    /* GPU Backends */
    SilGpuBackend btypes[4] = { SIL_BACKEND_HD4000, SIL_BACKEND_HD4000_MEGA, SIL_BACKEND_GT740M, SIL_BACKEND_GT740M_MEGA };
    const char* blabels[4]  = { "Intel HD 4000 (SLM Zero-Copy)", "Intel HD 4000 (1-WG Megakernel)", "GT 740M (Fused sm_35 PTX)", "GT 740M (2-SMX Megakernel)" };
    for (int b = 0; b < 4; b++) {
        SilGpuState* gpu = gpu_state_create(m, btypes[b], "kernels");
        if (!gpu) { printf("  %-32s | FAILED\n", blabels[b]); continue; }
        gpu_warmup(gpu);
        int is_hd = (btypes[b] == SIL_BACKEND_HD4000 || btypes[b] == SIL_BACKEND_HD4000_MEGA);
        double bw_cap = is_hd ? 12.59 : 12.83;
        double t0 = wall_sec();
        int32_t tok = 1;
        for (int i = 0; i < n_tokens; i++) tok = gpu_forward_token(gpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
        double dt = wall_sec() - t0;
        double tps = (double)n_tokens / dt;
        double gbps = tps * active_gb;
        double pct = gbps / bw_cap * 100.0;
        printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% HW BW)\n",
               blabels[b], tps, 1000.0 / tps, gbps, pct);
        if ((btypes[b] == SIL_BACKEND_GT740M_MEGA || btypes[b] == SIL_BACKEND_HD4000_MEGA) &&
            n_tokens <= 256 && n_tokens < m->cfg.max_seq_len) {
            int32_t burst_toks[256];
            gpu_state_reset_kv(gpu);
            double tb0 = wall_sec();
            gpu_forward_tokens_mega(gpu, 1, 0, n_tokens, burst_toks);
            double dtb = wall_sec() - tb0;
            double tps_b = (double)n_tokens / dtb;
            double gbps_b = tps_b * active_gb;
            double pct_b = gbps_b / bw_cap * 100.0;
            const char* mblabel = is_hd ? "Intel HD 4000 (1-WG Mega Burst)" : "GT 740M (2-SMX Mega Burst)";
            printf("  %-32s | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% HW BW)\n",
                   mblabel, tps_b, 1000.0 / tps_b, gbps_b, pct_b);
        }
        gpu_state_free(gpu);
    }

    if (m->cfg.n_layers == 10 && m->cfg.d_model == 320 && m->cfg.quant_type == SIL_QUANT_T158) {
        SilModel m512 = *m;
        m512.cfg.max_seq_len = 512;
        int32_t pre128[128];
        for (int i = 0; i < 128; i++) pre128[i] = (i * 17 + 3) % m512.cfg.vocab_size;

        printf("\n  [Prefill 128-tok Prompt & Long-Context ctx=512/1024 Summary (13M T158)]\n");
#if SIL_HAVE_X86_AVX1
        {
            int p_threads[2] = { 2, 4 };
            const char* p_labels[2] = { "CPU SSSE3 INT8 Prefill (2T)", "CPU SSSE3 INT8 Prefill (4T)" };
            for (int ti = 0; ti < 2; ti++) {
                SilCpuState* cp = cpu_state_create_opts(&m512, p_threads[ti], 1, SIL_KV_FP32);
                if (cp) {
                    cpu_prefill_tokens(cp, pre128, 32, 0);
                    double tp0 = wall_sec();
                    for (int r = 0; r < 3; r++) {
                        cpu_state_reset_kv(cp);
                        cpu_prefill_tokens(cp, pre128, 128, 0);
                    }
                    double dtp = (wall_sec() - tp0) / 3.0;
                    printf("  %-32s | %7.2f tok/s | %6.2f ms (128-tok prefill)\n",
                           p_labels[ti], 128.0 / dtp, dtp * 1000.0);
                    cpu_state_free(cp);
                }
            }
        }
#endif
        {
            SilGpuBackend pb[3] = { SIL_BACKEND_GT740M, SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000_MEGA };
            const char* pl[3] = { "GT 740M Vec-LUT Prefill (K=8)", "GT 740M 2-SMX Mega Prefill", "Intel HD 4000 1-WG Prefill" };
            for (int pi = 0; pi < 3; pi++) {
                SilGpuState* gp = gpu_state_create_kv(&m512, pb[pi], SIL_KV_FP32, "kernels");
                if (!gp) continue;
                gpu_prefill_tokens(gp, pre128, 32, 0);
                double tp0 = wall_sec();
                for (int r = 0; r < 3; r++) {
                    gpu_prefill_tokens(gp, pre128, 128, 0);
                }
                double dtp = (wall_sec() - tp0) / 3.0;
                printf("  %-32s | %7.2f tok/s | %6.2f ms (128-tok prefill)\n",
                       pl[pi], 128.0 / dtp, dtp * 1000.0);
                gpu_state_free(gp);
            }
        }
        {
            int32_t* pre384 = (int32_t*)malloc(384u * sizeof(int32_t));
            int32_t btoks[64];
            for (int i = 0; i < 384; i++) pre384[i] = (i * 19 + 5) % m512.cfg.vocab_size;
            {
                double tps_740[2] = { 0.0, 0.0 };
                SilKvType kvt740[2] = { SIL_KV_FP32, SIL_KV_FP16 };
                for (int kv = 0; kv < 2; kv++) {
                    SilGpuState* gk = gpu_state_create_kv(&m512, SIL_BACKEND_GT740M_MEGA, kvt740[kv], "kernels");
                    if (!gk) continue;
                    gpu_prefill_tokens(gk, pre384, 384, 0);
                    gpu_forward_tokens_mega(gk, 1, 384, 64, btoks);
                    double tk0 = wall_sec();
                    for (int r = 0; r < 2; r++) gpu_forward_tokens_mega(gk, 1, 384, 64, btoks);
                    tps_740[kv] = 64.0 / ((wall_sec() - tk0) / 2.0);
                    gpu_state_free(gk);
                }
                printf("  %-32s | FP32=%7.2f (%.2f MB) | FP16=%7.2f tok/s (%.2f MB)\n",
                       "GT 740M Burst ctx=512", tps_740[0],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_FP32) / (1024.0 * 1024.0),
                       tps_740[1],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_FP16) / (1024.0 * 1024.0));
            }
            {
                double tps_hd[3] = { 0.0, 0.0, 0.0 };
                SilKvType kvthd[3] = { SIL_KV_FP32, SIL_KV_FP16, SIL_KV_INT8 };
                for (int kv = 0; kv < 3; kv++) {
                    SilGpuState* gk = gpu_state_create_kv(&m512, SIL_BACKEND_HD4000_MEGA, kvthd[kv], "kernels");
                    if (!gk) continue;
                    gpu_prefill_tokens(gk, pre384, 384, 0);
                    gpu_forward_tokens_mega(gk, 1, 384, 16, btoks);
                    double tk0 = wall_sec();
                    for (int r = 0; r < 2; r++) gpu_forward_tokens_mega(gk, 1, 384, 16, btoks);
                    tps_hd[kv] = 16.0 / ((wall_sec() - tk0) / 2.0);
                    gpu_state_free(gk);
                }
                printf("  %-32s | FP32=%7.2f (%.2f MB) | FP16=%7.2f (%.2f MB) | INT8=%7.2f tok/s (%.2f MB)\n",
                       "Intel HD 4000 Burst ctx=512", tps_hd[0],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_FP32) / (1024.0 * 1024.0),
                       tps_hd[1],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_FP16) / (1024.0 * 1024.0),
                       tps_hd[2],
                       (double)sil_kv_cache_bytes(&m512.cfg, SIL_KV_INT8) / (1024.0 * 1024.0));
            }
            free(pre384);

            SilModel m1024 = *m;
            m1024.cfg.max_seq_len = 1024;
            int32_t* pre896 = (int32_t*)malloc(896u * sizeof(int32_t));
            for (int i = 0; i < 896; i++) pre896[i] = (i * 23 + 7) % m1024.cfg.vocab_size;
            {
                double tps_740[2] = { 0.0, 0.0 };
                SilKvType kvt740[2] = { SIL_KV_FP32, SIL_KV_FP16 };
                for (int kv = 0; kv < 2; kv++) {
                    SilGpuState* gk = gpu_state_create_kv(&m1024, SIL_BACKEND_GT740M_MEGA, kvt740[kv], "kernels");
                    if (!gk) continue;
                    gpu_prefill_tokens(gk, pre896, 896, 0);
                    gpu_forward_tokens_mega(gk, 1, 896, 64, btoks);
                    double tk0 = wall_sec();
                    for (int r = 0; r < 2; r++) gpu_forward_tokens_mega(gk, 1, 896, 64, btoks);
                    tps_740[kv] = 64.0 / ((wall_sec() - tk0) / 2.0);
                    gpu_state_free(gk);
                }
                printf("  %-32s | FP32=%7.2f (%.2f MB) | FP16=%7.2f tok/s (%.2f MB)\n",
                       "GT 740M Burst ctx=1024", tps_740[0],
                       (double)sil_kv_cache_bytes(&m1024.cfg, SIL_KV_FP32) / (1024.0 * 1024.0),
                       tps_740[1],
                       (double)sil_kv_cache_bytes(&m1024.cfg, SIL_KV_FP16) / (1024.0 * 1024.0));
            }
            {
                double tps_hd[2] = { 0.0, 0.0 };
                SilKvType kvthd[2] = { SIL_KV_FP32, SIL_KV_INT8 };
                for (int kv = 0; kv < 2; kv++) {
                    SilGpuState* gk = gpu_state_create_kv(&m1024, SIL_BACKEND_HD4000_MEGA, kvthd[kv], "kernels");
                    if (!gk) continue;
                    gpu_prefill_tokens(gk, pre896, 896, 0);
                    gpu_forward_tokens_mega(gk, 1, 896, 16, btoks);
                    double tk0 = wall_sec();
                    for (int r = 0; r < 2; r++) gpu_forward_tokens_mega(gk, 1, 896, 16, btoks);
                    tps_hd[kv] = 16.0 / ((wall_sec() - tk0) / 2.0);
                    gpu_state_free(gk);
                }
                printf("  %-32s | FP32=%7.2f (%.2f MB) | INT8=%7.2f tok/s (%.2f MB)\n",
                       "Intel HD 4000 Burst ctx=1024", tps_hd[0],
                       (double)sil_kv_cache_bytes(&m1024.cfg, SIL_KV_FP32) / (1024.0 * 1024.0),
                       tps_hd[1],
                       (double)sil_kv_cache_bytes(&m1024.cfg, SIL_KV_INT8) / (1024.0 * 1024.0));
            }
            free(pre896);
            fflush(stdout);
        }
    }
    fflush(stdout);
#endif
}

int cmd_bench(const char* model_path, const char* draft_path) {
    SilModel* base = sil_model_load(model_path);
    if (!base) { fprintf(stderr, "[BENCH] Cannot load %s\n", model_path); return 1; }

    printf("===========================================================================\n");
#if defined(SIL_XBOX_UWP)
    printf(" Shale Hardware Benchmark Suite (Xbox One S | Jaguar 6C | GCN 1.1 68.3 GB/s)\n");
#else
    printf(" Shale Hardware Benchmark Suite (GT 740M=12.83 GB/s, HD4000=12.59 GB/s)\n");
#endif
    printf("===========================================================================\n");

    if (base->cfg.quant_type == SIL_QUANT_FP32) {
        SilModel* q4   = sil_model_quantize(base, SIL_QUANT_Q4_0);
        SilModel* t158 = sil_model_quantize(base, SIL_QUANT_T158);
        bench_one_model(base, "Target Model", 40);
        bench_one_model(q4,   "Target Model", 60);
        bench_one_model(t158, "Target Model", 60);

        if (draft_path) {
            SilModel* draft = sil_model_load(draft_path);
            if (draft) {
                const char* sname[3] = {
                    "Speculative (CPU AVX1 Draft + GT740M)",
                    "Speculative (HD 4000 Draft + GT740M)",
                    "Speculative (3-Way CPU+HD4000+740M)"
                };
                SpecDraftDevice sdev[3] = { SPEC_DRAFT_CPU_AVX1, SPEC_DRAFT_HD4000, SPEC_DRAFT_3WAY };
                int32_t prompt[4] = { 1, 10, 20, 30 };
                int32_t out_toks[128];
                printf("\n--- Heterogeneous Speculative Decoding (Target=%s, Draft=%s) ---\n",
                       sil_quant_name(t158->cfg.quant_type), sil_quant_name(draft->cfg.quant_type));
                for (int i = 0; i < 3; i++) {
                    SpecEngine* se = spec_engine_create(t158, draft, sdev[i], 4, "kernels");
                    if (!se) continue;
                    gpu_warmup(se->target_gpu);
                    if (se->draft_gpu) gpu_warmup(se->draft_gpu);
                    spec_generate(se, prompt, 4, 80, out_toks);
                    double tps = (double)se->total_generated / se->elapsed_sec;
                    double acc = se->total_drafted > 0 ? (100.0 * se->total_accepted / se->total_drafted) : 0.0;
                    if (se->ssd_attempts > 0) {
                        printf("  %-38s | %7.2f tok/s | accept=%4.1f%% (%d/%d) | ssd=%d/%d alt=%d\n",
                               sname[i], tps, acc, se->total_accepted, se->total_drafted,
                               se->ssd_hits, se->ssd_attempts, se->ssd_alt_hits);
                    } else {
                        printf("  %-38s | %7.2f tok/s | accept=%4.1f%% (%d/%d)\n",
                               sname[i], tps, acc, se->total_accepted, se->total_drafted);
                    }
                    spec_engine_free(se);
                }
                sil_model_free(draft);
            }
        }
        sil_model_free(q4);
        sil_model_free(t158);
    } else {
        bench_one_model(base, "Target Model", 60);
        if (draft_path) {
            SilModel* draft = sil_model_load(draft_path);
            if (draft) {
                const char* sname[3] = {
                    "Speculative (CPU AVX1 Draft + GT740M)",
                    "Speculative (HD 4000 Draft + GT740M)",
                    "Speculative (3-Way CPU+HD4000+740M)"
                };
                SpecDraftDevice sdev[3] = { SPEC_DRAFT_CPU_AVX1, SPEC_DRAFT_HD4000, SPEC_DRAFT_3WAY };
                int32_t prompt[4] = { 1, 10, 20, 30 };
                int32_t out_toks[128];
                printf("\n--- Heterogeneous Speculative Decoding ---\n");
                for (int i = 0; i < 3; i++) {
                    SpecEngine* se = spec_engine_create(base, draft, sdev[i], 4, "kernels");
                    if (!se) continue;
                    gpu_warmup(se->target_gpu);
                    if (se->draft_gpu) gpu_warmup(se->draft_gpu);
                    spec_generate(se, prompt, 4, 80, out_toks);
                    double tps = (double)se->total_generated / se->elapsed_sec;
                    double acc = se->total_drafted > 0 ? (100.0 * se->total_accepted / se->total_drafted) : 0.0;
                    if (se->ssd_attempts > 0) {
                        printf("  %-38s | %7.2f tok/s | accept=%4.1f%% (%d/%d) | ssd=%d/%d alt=%d\n",
                               sname[i], tps, acc, se->total_accepted, se->total_drafted,
                               se->ssd_hits, se->ssd_attempts, se->ssd_alt_hits);
                    } else {
                        printf("  %-38s | %7.2f tok/s | accept=%4.1f%% (%d/%d)\n",
                               sname[i], tps, acc, se->total_accepted, se->total_drafted);
                    }
                    spec_engine_free(se);
                }
                sil_model_free(draft);
            }
        }
    }
    sil_model_free(base);

    /* 110M Parameter Stress Benchmark (Synthetic) */
    SilConfig cfg110 = {0};
    cfg110.vocab_size = 4096;
    cfg110.d_model = 720;
    cfg110.n_layers = 12;
    cfg110.n_heads = 15;
    cfg110.n_kv_heads = 3;
    cfg110.head_dim = 48;
    cfg110.d_ff = 2000;
    cfg110.max_seq_len = 128;
    cfg110.rope_theta = 10000.0f;
    cfg110.rms_eps = 1e-5f;
    cfg110.tied_embeddings = 1;

    cfg110.quant_type = SIL_QUANT_T158;
    SilModel* m110_t = sil_model_create_synthetic(&cfg110, 777);
    bench_one_model(m110_t, "Stress-110M (109.9M params)", 20);
    sil_model_free(m110_t);

    cfg110.quant_type = SIL_QUANT_Q4_0;
    SilModel* m110_q = sil_model_create_synthetic(&cfg110, 777);
    bench_one_model(m110_q, "Stress-110M (109.9M params)", 20);
    sil_model_free(m110_q);

    return 0;
}

int cmd_bench_power(const char* model_path, double dur_sec) {
    SilModel* m = sil_model_load(model_path);
    if (!m) { fprintf(stderr, "[POWER] Cannot load %s\n", model_path); return 1; }
    if (dur_sec < 0.5) dur_sec = 0.5;
    if (dur_sec > 30.0) dur_sec = 30.0;

    SilPowerInfo p0;
    sil_query_power_info(&p0);
    printf("==================================================================================\n");
    printf(" Shale Efficiency, Power & KV-Cache Benchmark (duration=%.1fs/backend)\n", dur_sec);
    printf("==================================================================================\n");
    printf("Host Power State : %s",
           (p0.ac_online == 1) ? "AC Online" : ((p0.ac_online == 0) ? "Battery" : "Unknown"));
    if (p0.battery_pct >= 0) printf(" (%d%% charge", p0.battery_pct);
    if (p0.remaining_mwh > 0) printf(", %u mWh remaining", p0.remaining_mwh);
    if (p0.battery_pct >= 0) printf(")");
    if (p0.discharging && p0.discharge_mw > 0) printf(" | Live Draw: %.2f W", (double)p0.discharge_mw / 1000.0);
    printf("\n");

    SilConfig c_kv = m->cfg;
    printf("KV Cache Footprint (%s, L=%d, kv_heads=%d, head_dim=%d):\n",
           sil_quant_name(m->cfg.quant_type), c_kv.n_layers, c_kv.n_kv_heads, c_kv.head_dim);
    int ctxs[3] = { 256, 512, 1024 };
    for (int ci = 0; ci < 3; ci++) {
        c_kv.max_seq_len = ctxs[ci];
        double mb_f32 = (double)sil_kv_cache_bytes(&c_kv, SIL_KV_FP32) / (1024.0 * 1024.0);
        double mb_f16 = (double)sil_kv_cache_bytes(&c_kv, SIL_KV_FP16) / (1024.0 * 1024.0);
        double mb_i8  = (double)sil_kv_cache_bytes(&c_kv, SIL_KV_INT8) / (1024.0 * 1024.0);
        printf("  ctx=%-4d | FP32=%5.2f MB | FP16=%5.2f MB (%.1fx) | INT8=%5.2f MB (%.1fx)\n",
               ctxs[ci], mb_f32, mb_f16, mb_f32 / mb_f16, mb_i8, mb_f32 / mb_i8);
    }

    printf("\n  %-30s | %9s | %7s | %8s | %9s | %s\n",
           "Backend", "tok/s", "ms/tok", "CPU_util", "tok/CPU-s", "dGPU / Live Power");
    printf("  -------------------------------+-----------+---------+----------+-----------+------------------\n");

    /* CPU matrix runs (sequential) */
    const char* clabels[8] = {
        "CPU AVX1 (1T)", "CPU AVX1 (2T)", "CPU AVX1 (4T)",
        "CPU SSSE3 INT8 (1T)", "CPU SSSE3 INT8 (2T)", "CPU SSSE3 INT8 (4T)",
        "CPU INT8 (2T, KV-FP16 ctx512)", "CPU INT8 (2T, KV-INT8 ctx512)"
    };
    int cthreads[8]    = { 1, 2, 4, 1, 2, 4, 2, 2 };
    int cfint8[8]      = { 0, 0, 0, 1, 1, 1, 1, 1 };
    SilKvType ckv[8]   = { SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP32, SIL_KV_FP16, SIL_KV_INT8 };
    int32_t orig_seq   = m->cfg.max_seq_len;

    for (int ci = 0; ci < 8; ci++) {
        if (cfint8[ci] && m->cfg.quant_type != SIL_QUANT_T158) continue;
        ((SilModel*)m)->cfg.max_seq_len = (ci >= 6) ? 512 : orig_seq;
        SilCpuState* cpu = cpu_state_create_opts(m, cthreads[ci], cfint8[ci], ckv[ci]);
        if (!cpu) continue;
        for (int w = 0; w < 4; w++) cpu_forward_token(cpu, w + 1, w, NULL);
        SilPowerInfo ps, pe;
        sil_query_power_info(&ps);
        double cpu0 = sil_process_cpu_sec();
        double w0 = wall_sec();
        double w_end = w0 + dur_sec;
        int n = 0;
        int32_t tok = 1;
        while (wall_sec() < w_end || n < 20) {
            tok = cpu_forward_token(cpu, tok, n % (m->cfg.max_seq_len - 1), NULL);
            n++;
        }
        double w1 = wall_sec();
        double cpu1 = sil_process_cpu_sec();
        sil_query_power_info(&pe);
        double dw = w1 - w0;
        double dcpu = cpu1 - cpu0;
        double tps = (double)n / dw;
        double util = (dw > 1e-6) ? (100.0 * dcpu / dw) : 0.0;
        double t_per_cpusec = (dcpu > 1e-6) ? ((double)n / dcpu) : tps;
        if (pe.discharging && pe.discharge_mw > 0) {
            double watts = (double)pe.discharge_mw / 1000.0;
            printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | NO  | %.2fW (%.1f tok/W)\n",
                   clabels[ci], tps, 1000.0 / tps, util, t_per_cpusec, watts, tps / watts);
        } else {
            printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | NO  | AC (low-power CPU)\n",
                   clabels[ci], tps, 1000.0 / tps, util, t_per_cpusec);
        }
        cpu_state_free(cpu);
    }
    ((SilModel*)m)->cfg.max_seq_len = orig_seq;

#if SIL_HAVE_OPENCL
    SilGpuBackend gtypes[2] = { SIL_BACKEND_HD4000_MEGA, SIL_BACKEND_GT740M_MEGA };
    const char* glabels[2]  = { "Intel HD 4000 (1-WG Mega)", "GT 740M (2-SMX Mega)" };
    const char* gblabels[2] = { "Intel HD 4000 (1-WG Burst)", "GT 740M (2-SMX Burst)" };
    int g_dgpus[2] = { 0, 1 };
    for (int gi = 0; gi < 2; gi++) {
        SilGpuState* gpu = gpu_state_create(m, gtypes[gi], "kernels");
        if (!gpu) continue;
        gpu_warmup(gpu);
        SilPowerInfo ps, pe;
        sil_query_power_info(&ps);
        double cpu0 = sil_process_cpu_sec();
        double w0 = wall_sec();
        double w_end = w0 + dur_sec;
        int n = 0;
        int32_t tok = 1;
        while (wall_sec() < w_end || n < 20) {
            tok = gpu_forward_token(gpu, tok, n % (m->cfg.max_seq_len - 1), NULL);
            n++;
        }
        double w1 = wall_sec();
        double cpu1 = sil_process_cpu_sec();
        sil_query_power_info(&pe);
        double dw = w1 - w0, dcpu = cpu1 - cpu0;
        double tps = (double)n / dw, util = 100.0 * dcpu / dw;
        double t_per_cpusec = (dcpu > 1e-6) ? ((double)n / dcpu) : tps;
        if (pe.discharging && pe.discharge_mw > 0) {
            double watts = (double)pe.discharge_mw / 1000.0;
            printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | %-3s | %.2fW (%.1f tok/W)\n",
                   glabels[gi], tps, 1000.0 / tps, util, t_per_cpusec, g_dgpus[gi] ? "YES" : "NO", watts, tps / watts);
        } else {
            printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | %-3s | AC (%s)\n",
                   glabels[gi], tps, 1000.0 / tps, util, t_per_cpusec,
                   g_dgpus[gi] ? "YES" : "NO", g_dgpus[gi] ? "dGPU active" : "iGPU only");
        }

        int burst_step = (m->cfg.max_seq_len > 64) ? 64 : (m->cfg.max_seq_len - 1);
        if (burst_step >= 16) {
            int32_t btoks[256];
            gpu_state_reset_kv(gpu);
            cpu0 = sil_process_cpu_sec();
            w0 = wall_sec();
            w_end = w0 + dur_sec;
            n = 0;
            while (wall_sec() < w_end || n < burst_step) {
                gpu_state_reset_kv(gpu);
                gpu_forward_tokens_mega(gpu, 1, 0, burst_step, btoks);
                n += burst_step;
            }
            w1 = wall_sec();
            cpu1 = sil_process_cpu_sec();
            sil_query_power_info(&pe);
            dw = w1 - w0; dcpu = cpu1 - cpu0;
            tps = (double)n / dw; util = 100.0 * dcpu / dw;
            t_per_cpusec = (dcpu > 1e-6) ? ((double)n / dcpu) : tps;
            if (pe.discharging && pe.discharge_mw > 0) {
                double watts = (double)pe.discharge_mw / 1000.0;
                printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | %-3s | %.2fW (%.1f tok/W)\n",
                       gblabels[gi], tps, 1000.0 / tps, util, t_per_cpusec, g_dgpus[gi] ? "YES" : "NO", watts, tps / watts);
            } else {
                printf("  %-30s | %9.2f | %7.2f | %7.1f%% | %9.1f | %-3s | AC (%s)\n",
                       gblabels[gi], tps, 1000.0 / tps, util, t_per_cpusec,
                       g_dgpus[gi] ? "YES" : "NO", g_dgpus[gi] ? "dGPU active" : "iGPU only");
            }
        }
        gpu_state_free(gpu);
    }
#endif

    sil_model_free(m);
    return 0;
}

typedef struct {
    const char* name;
    int32_t     d_model;
    int32_t     n_layers;
    int32_t     n_heads;
    int32_t     n_kv_heads;
    int32_t     head_dim;
    int32_t     d_ff;
    int32_t     vocab_size;
    int         n_toks;
    int         gpu_burst;
    int         hd4k_burst;
} BenchShapeSpec;

static double shape_total_params_m(const SilConfig* c) {
    double d = (double)c->d_model;
    double q = (double)(c->n_heads * c->head_dim);
    double kv = (double)(c->n_kv_heads * c->head_dim);
    double ff = (double)c->d_ff;
    double per_layer = 2.0 * d + 2.0 * d * q + 2.0 * d * kv + 3.0 * d * ff;
    return ((double)c->vocab_size * d + (double)c->n_layers * per_layer + d) / 1e6;
}

static double shape_total_mem_mb(const SilModel* m) {
    size_t emb_bytes = (size_t)m->cfg.vocab_size * (size_t)m->cfg.d_model * sizeof(float);
    size_t act_bytes = sil_model_active_bytes(m);
    size_t kv_bytes  = sil_kv_cache_bytes(&m->cfg, SIL_KV_FP32);
    return (double)(emb_bytes + act_bytes + kv_bytes) / (1024.0 * 1024.0);
}

static void shape_bench_cpu(const SilModel* m, int fast_int8, int threads, int n_toks, const char* label) {
    double active_gb = (double)sil_model_active_bytes(m) / 1e9;
#if SIL_HAVE_JAGUAR
    SilJaguarState* cpu = jaguar_state_create_ex(m, threads, fast_int8);
    if (!cpu) { printf("  %-32s | OOM\n", label); fflush(stdout); return; }
    for (int w = 0; w < 2; w++) jaguar_forward_token(cpu, w + 1, w, NULL);
    double t0 = wall_sec();
    int32_t tok = 1;
    for (int i = 0; i < n_toks; i++) tok = jaguar_forward_token(cpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
    double dt = wall_sec() - t0;
    double tps = (double)n_toks / dt;
    if (threads == 1) {
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
               label, tps, 1000.0 / tps, tps * active_gb, jaguar_get_ffn_sparsity(cpu));
    } else {
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s\n",
               label, tps, 1000.0 / tps, tps * active_gb);
    }
    fflush(stdout);
    jaguar_state_free(cpu);
#else
    SilCpuState* cpu = cpu_state_create_ex(m, threads, fast_int8);
    if (!cpu) { printf("  %-32s | OOM\n", label); fflush(stdout); return; }
    for (int w = 0; w < 2; w++) cpu_forward_token(cpu, w + 1, w, NULL);
    double t0 = wall_sec();
    int32_t tok = 1;
    for (int i = 0; i < n_toks; i++) tok = cpu_forward_token(cpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
    double dt = wall_sec() - t0;
    double tps = (double)n_toks / dt;
    if (threads == 1) {
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s | FFN_sparsity=%.1f%%\n",
               label, tps, 1000.0 / tps, tps * active_gb, cpu_get_ffn_sparsity(cpu));
    } else {
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s\n",
               label, tps, 1000.0 / tps, tps * active_gb);
    }
    fflush(stdout);
    cpu_state_free(cpu);
#endif
}

#if SIL_HAVE_OPENCL
static void shape_bench_gpu(const SilModel* m, SilGpuBackend backend, const char* label,
                            int n_toks, int burst_steps, const char* burst_label) {
    double active_gb = (double)sil_model_active_bytes(m) / 1e9;
    SilGpuState* gpu = gpu_state_create(m, backend, "kernels");
    if (!gpu) { printf("  %-32s | SKIP (VRAM / driver limit)\n", label); fflush(stdout); return; }
    for (int w = 0; w < 2; w++) gpu_forward_token(gpu, w + 1, w, NULL);
    gpu_state_reset_kv(gpu);

    int is_hd = (backend == SIL_BACKEND_HD4000 || backend == SIL_BACKEND_HD4000_MEGA);
    double bw_cap = is_hd ? 12.59 : 12.83;
    double t0 = wall_sec();
    int32_t tok = 1;
    for (int i = 0; i < n_toks; i++) tok = gpu_forward_token(gpu, tok, i % (m->cfg.max_seq_len - 1), NULL);
    double dt = wall_sec() - t0;
    double tps = (double)n_toks / dt;
    double gbps = tps * active_gb;
    printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% HW BW)\n",
           label, tps, 1000.0 / tps, gbps, gbps / bw_cap * 100.0);
    fflush(stdout);

    if ((backend == SIL_BACKEND_GT740M_MEGA || backend == SIL_BACKEND_HD4000_MEGA) &&
        burst_steps > 0 && burst_steps < m->cfg.max_seq_len && burst_steps <= 256 && burst_label) {
        int32_t btoks[256];
        gpu_state_reset_kv(gpu);
        double tb0 = wall_sec();
        gpu_forward_tokens_mega(gpu, 1, 0, burst_steps, btoks);
        double dtb = wall_sec() - tb0;
        double tps_b = (double)burst_steps / dtb;
        double gbps_b = tps_b * active_gb;
        printf("  %-32s | %7.2f tok/s | %7.2f ms/tok | %5.2f GB/s (%4.1f%% HW BW)\n",
               burst_label, tps_b, 1000.0 / tps_b, gbps_b, gbps_b / bw_cap * 100.0);
        fflush(stdout);
    }
    gpu_state_free(gpu);
}
#endif

int cmd_bench_shapes(void) {
#if defined(SIL_XBOX_UWP)
    static const BenchShapeSpec shapes[7] = {
        { "SmolLM2-135M",  576,  30,  9, 3, 64, 1536,   49152, 20, 16, 6 },
        { "SmolLM2-360M",  960,  32, 15, 5, 64, 2560,   49152, 12, 10, 0 },
        { "Qwen2.5-0.5B",  896,  24, 14, 2, 64, 4864,  151936, 10,  8, 0 },
        { "TinyLlama-1.1B",2048, 22, 32, 4, 64, 5632,   32000,  6,  4, 0 },
        { "Qwen2.5-1.5B",  1536, 28, 12, 2, 128, 8960, 151936,  6,  4, 0 },
        { "Llama-3.2-3B",  3072, 28, 24, 8, 128, 8192, 128256,  4,  4, 0 },
        { "Mistral-7B",    4096, 32, 32, 8, 128, 14336, 32000,  3,  4, 0 }
    };
    const int n_shapes = 7;
#else
    static const BenchShapeSpec shapes[4] = {
        { "SmolLM2-135M",  576,  30,  9, 3, 64, 1536,  49152, 20, 16, 6 },
        { "SmolLM2-360M",  960,  32, 15, 5, 64, 2560,  49152, 12, 10, 0 },
        { "Qwen2.5-0.5B",  896,  24, 14, 2, 64, 4864, 151936, 10,  8, 0 },
        { "TinyLlama-1.1B",2048, 22, 32, 4, 64, 5632,  32000,  6,  4, 0 }
    };
    const int n_shapes = 4;
#endif

    printf("==================================================================================\n");
    printf(" Shale Industry Small-LLM Shape Benchmark Suite (Synthetic T158 & Q4_0 Weights)\n");
#if SIL_HAVE_D3D12_PC
    printf(" Hardware: Intel i7-13700K (AVX2/AVX-VNNI) | RX 7900 XTX (960 GB/s) | UHD 770 (Xe-LP)\n");
#elif defined(SIL_XBOX_UWP)
    printf(" Hardware: Xbox One S | AMD Jaguar 6C @ 1.75GHz | GCN 1.1 12 CU (68.3 GB/s DDR3)\n");
#else
    printf(" Hardware: Core i5-3337U | GT 740M 2GB (12.83 GB/s) | Intel HD 4000 (12.59 GB/s)\n");
#endif
    printf(" Note: Synthetic weights measure memory/compute speed & parity (not quality).\n");
    printf("==================================================================================\n");

    int failures = 0;
    for (int si = 0; si < n_shapes; si++) {
        const BenchShapeSpec* sp = &shapes[si];
        int quants[2] = { SIL_QUANT_T158, SIL_QUANT_Q4_0 };
        for (int qi = 0; qi < 2; qi++) {
            SilConfig cfg = {0};
            cfg.vocab_size      = sp->vocab_size;
            cfg.d_model         = sp->d_model;
            cfg.n_layers        = sp->n_layers;
            cfg.n_heads         = sp->n_heads;
            cfg.n_kv_heads      = sp->n_kv_heads;
            cfg.head_dim        = sp->head_dim;
            cfg.d_ff            = sp->d_ff;
            cfg.max_seq_len     = 128;
            cfg.rope_theta      = 10000.0f;
            cfg.rms_eps         = 1e-5f;
            cfg.quant_type      = quants[qi];
            cfg.tied_embeddings = 1;

            SilModel* m = sil_model_create_synthetic_direct(&cfg, 2027u + (uint32_t)si);
            if (!m) {
                printf("\n--- %s [%s]: SKIP (OOM guard) ---\n", sp->name, sil_quant_name(cfg.quant_type));
                continue;
            }
            double active_mb = (double)sil_model_active_bytes(m) / (1024.0 * 1024.0);
            double mem_mb    = shape_total_mem_mb(m);
            double params_m  = shape_total_params_m(&cfg);
            int32_t q_dim    = cfg.n_heads * cfg.head_dim;
            int32_t kv_dim   = cfg.n_kv_heads * cfg.head_dim;
            int     hd4k_ok  = (cfg.d_model <= 1024 && q_dim <= 1024 && cfg.d_ff <= 2048 && kv_dim <= 256);
            (void)hd4k_ok;

            printf("\n--- %s (%.1fM params | d=%d L=%d H=%d/%d hd=%d ff=%d V=%d) [%s] ---\n",
                   sp->name, params_m, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads,
                   cfg.head_dim, cfg.d_ff, cfg.vocab_size, sil_quant_name(cfg.quant_type));
            printf("  Footprint: active=%.2f MB/tok | total_mem=%.2f MB (emb=%.2f MB + weights + KV ctx=128)\n",
                   active_mb, mem_mb, (double)cfg.vocab_size * cfg.d_model * sizeof(float) / (1024.0 * 1024.0));
            fflush(stdout);

            /* Parity verification on SmolLM2-135M T158 across CPU & both GPUs */
            if (si == 0 && cfg.quant_type == SIL_QUANT_T158) {
                float* ref_l  = (float*)malloc((size_t)cfg.vocab_size * sizeof(float));
                float* test_l = (float*)malloc((size_t)cfg.vocab_size * sizeof(float));
                int32_t ref_t = 0;
                SilCpuState* cref = cpu_state_create_ex(m, 2, 0);
                for (int p = 0; p < 4; p++) ref_t = cpu_forward_token(cref, 10 + p, p, (p == 3) ? ref_l : NULL);
                cpu_state_free(cref);
                (void)ref_t;

#if SIL_HAVE_X86_AVX1
                SilCpuState* c8 = cpu_state_create_ex(m, 2, 1);
                int32_t t8 = 0;
                for (int p = 0; p < 4; p++) t8 = cpu_forward_token(c8, 10 + p, p, (p == 3) ? test_l : NULL);
                cpu_state_free(c8);
                float md8 = 0.0f;
                for (int32_t v = 0; v < cfg.vocab_size; v++) {
                    float d = fabsf(test_l[v] - ref_l[v]);
                    if (d > md8) md8 = d;
                }
                int ok8 = (md8 <= 0.50f && t8 == ref_t);
                printf("  [VERIFY %s] CPU SSSE3 INT8       | max_logit_err=%.6f | greedy=%s\n",
                       ok8 ? "PASS" : "FAIL", md8, (t8 == ref_t) ? "EXACT" : "DIFF");
                if (!ok8) failures++;
#endif
#if SIL_HAVE_OPENCL
                SilGpuBackend vb[2] = { SIL_BACKEND_GT740M_MEGA, SIL_BACKEND_HD4000_MEGA };
                const char* vn[2]   = { "GT 740M 2-SMX Mega", "Intel HD 4000 1-WG Mega" };
                for (int vi = 0; vi < 2; vi++) {
                    SilGpuState* gv = gpu_state_create(m, vb[vi], "kernels");
                    if (!gv) continue;
                    int32_t gt = 0;
                    for (int p = 0; p < 4; p++) gt = gpu_forward_token(gv, 10 + p, p, (p == 3) ? test_l : NULL);
                    gpu_state_free(gv);
                    float mdg = 0.0f;
                    for (int32_t v = 0; v < cfg.vocab_size; v++) {
                        float d = fabsf(test_l[v] - ref_l[v]);
                        if (d > mdg) mdg = d;
                    }
                    int okg = (mdg <= 1e-3f && gt == ref_t);
                    printf("  [VERIFY %s] %-18s | max_logit_err=%.6f | greedy=%s\n",
                           okg ? "PASS" : "FAIL", vn[vi], mdg, (gt == ref_t) ? "EXACT" : "MISMATCH");
                    if (!okg) failures++;
                }
#endif
                free(ref_l);
                free(test_l);
                fflush(stdout);
            }

#if SIL_HAVE_JAGUAR
            shape_bench_cpu(m, 0, 4, sp->n_toks, "Jaguar AVX1 (4T 1-Cluster L2)");
            shape_bench_cpu(m, 0, 6, sp->n_toks, "Jaguar AVX1 (6T 2-Cluster)");
            if (cfg.quant_type == SIL_QUANT_T158) {
                shape_bench_cpu(m, 1, 1, sp->n_toks, "Jaguar SSSE3 INT8 (1T)");
                shape_bench_cpu(m, 1, 4, sp->n_toks, "Jaguar SSSE3 INT8 (4T 1-Cluster)");
                shape_bench_cpu(m, 1, 6, sp->n_toks, "Jaguar SSSE3 INT8 (6T 2-Cluster)");
            }
#else
            shape_bench_cpu(m, 0, 2, sp->n_toks, "CPU AVX1 (2T Physical-Pinned)");
            shape_bench_cpu(m, 0, 4, sp->n_toks, "CPU AVX1 (4T HT)");
#if SIL_HAVE_X86_AVX1
            if (cfg.quant_type == SIL_QUANT_T158) {
                shape_bench_cpu(m, 1, 1, sp->n_toks, "CPU SSSE3 INT8 (1T)");
                shape_bench_cpu(m, 1, 2, sp->n_toks, "CPU SSSE3 INT8 (2T Physical-Pin)");
                shape_bench_cpu(m, 1, 4, sp->n_toks, "CPU SSSE3 INT8 (4T HT)");
            }
#endif
#endif
#if SIL_HAVE_D3D12_PC
            {
                double active_gb = (double)sil_model_active_bytes(m) / 1e9;
                /* CPU AVX2 & AVX-VNNI */
  #if SIL_HAVE_X86_AVX2
                {
                    int nt_list[2] = { 8, 16 };
                    const char* nt_tags[2] = { " 8P", "16T" };
                    for (int ni = 0; ni < 2; ni++) {
                        SilAvx2State* a2 = avx2_state_create_opts(m, nt_list[ni], 0, SIL_KV_FP32);
                        if (a2) {
                            for (int w = 0; w < 2; w++) avx2_forward_token(a2, w + 1, w, NULL);
                            double t0 = wall_sec();
                            int32_t tk = 1;
                            for (int j = 0; j < sp->n_toks; j++) tk = avx2_forward_token(a2, tk, j % (m->cfg.max_seq_len - 1), NULL);
                            double dt = wall_sec() - t0;
                            double tps = (double)sp->n_toks / (dt > 1e-9 ? dt : 1e-9);
                            printf("  AVX2 FMA3/F16C (%s)             | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                                   nt_tags[ni], tps, 1000.0 / tps, tps * active_gb);
                            avx2_state_free(a2);
                        }
                    }
                    int vt_list[2] = { 8, 16 };
                    const char* vt_tags[2] = { " 8P", "16T" };
                    for (int ni = 0; ni < 2; ni++) {
                        SilAvx2State* av = avx2_state_create_opts(m, vt_list[ni], 1, SIL_KV_FP32);
                        if (av) {
                            for (int w = 0; w < 2; w++) avx2_forward_token(av, w + 1, w, NULL);
                            double t0 = wall_sec();
                            int32_t tk = 1;
                            for (int j = 0; j < sp->n_toks; j++) tk = avx2_forward_token(av, tk, j % (m->cfg.max_seq_len - 1), NULL);
                            double dt = wall_sec() - t0;
                            double tps = (double)sp->n_toks / (dt > 1e-9 ? dt : 1e-9);
                            printf("  AVX-VNNI / vpshufb INT8 (%s)    | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                                   vt_tags[ni], tps, 1000.0 / tps, tps * active_gb);
                            avx2_state_free(av);
                        }
                    }
                }
  #endif
                /* Intel UHD 770 (Xe-LP D3D12) */
                {
                    SilD3d12PcState* xe = d3d12_pc_state_create_kv(m, SIL_D3D12_PC_XE, SIL_KV_FP16, 0, "kernels");
                    if (xe) {
                        for (int w = 0; w < 2; w++) d3d12_pc_forward_token(xe, w + 1, w, NULL);
                        double t0 = wall_sec();
                        int32_t tk = 1;
                        for (int j = 0; j < sp->n_toks; j++) tk = d3d12_pc_forward_token(xe, tk, j % (m->cfg.max_seq_len - 1), NULL);
                        double dt = wall_sec() - t0;
                        double tps = (double)sp->n_toks / (dt > 1e-9 ? dt : 1e-9);
                        printf("  Intel UHD 770 (D3D12 Wave16)     | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s\n",
                               tps, 1000.0 / tps, tps * active_gb);
                        d3d12_pc_state_free(xe);
                    }
                }
                /* AMD RX 7900 XTX (RDNA 3 D3D12 Wave32 + Burst) */
                {
                    SilD3d12PcState* rx = d3d12_pc_state_create_kv(m, SIL_D3D12_PC_RDNA3, SIL_KV_FP16, 0, "kernels");
                    if (rx) {
                        for (int w = 0; w < 2; w++) d3d12_pc_forward_token(rx, w + 1, w, NULL);
                        double t0 = wall_sec();
                        int32_t tk = 1;
                        for (int j = 0; j < sp->n_toks; j++) tk = d3d12_pc_forward_token(rx, tk, j % (m->cfg.max_seq_len - 1), NULL);
                        double dt = wall_sec() - t0;
                        double tps = (double)sp->n_toks / (dt > 1e-9 ? dt : 1e-9);
                        double gbps = tps * active_gb;
                        printf("  RX 7900 XTX (D3D12 Wave32)       | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% BW)\n",
                               tps, 1000.0 / tps, gbps, (gbps / 960.0) * 100.0);

                        int bsteps = sp->n_toks;
                        if (bsteps > 64) bsteps = 64;
                        int32_t btoks[64];
                        d3d12_pc_forward_burst(rx, 1, 0, bsteps, btoks);
                        double tb0 = wall_sec();
                        d3d12_pc_forward_burst(rx, 1, 0, bsteps, btoks);
                        double dtb = wall_sec() - tb0;
                        double tps_b = (double)bsteps / (dtb > 1e-9 ? dtb : 1e-9);
                        double gbps_b = tps_b * active_gb;
                        printf("  RX 7900 XTX (D3D12 Burst)        | %7.2f tok/s | %6.2f ms/tok | %5.2f GB/s (%4.1f%% BW)\n",
                               tps_b, 1000.0 / tps_b, gbps_b, (gbps_b / 960.0) * 100.0);
                        d3d12_pc_state_free(rx);
                    }
                }
            }
#endif
#if SIL_HAVE_D3D12
            {
                double active_gb = (double)sil_model_active_bytes(m) / 1e9;
                bench_d3d12_and_hybrid(m, sp->n_toks, active_gb);
            }
#endif
#if SIL_HAVE_OPENCL
            if (cfg.quant_type == SIL_QUANT_T158) {
                shape_bench_gpu(m, SIL_BACKEND_HD4000, "Intel HD 4000 (SLM Zero-Copy)", sp->n_toks, 0, NULL);
                if (hd4k_ok) {
                    shape_bench_gpu(m, SIL_BACKEND_HD4000_MEGA, "Intel HD 4000 (1-WG Megakernel)",
                                    sp->n_toks, sp->hd4k_burst, "Intel HD 4000 (1-WG Mega Burst)");
                }
                shape_bench_gpu(m, SIL_BACKEND_GT740M, "GT 740M (Fused sm_35 PTX)", sp->n_toks, 0, NULL);
                shape_bench_gpu(m, SIL_BACKEND_GT740M_MEGA, "GT 740M (2-SMX Megakernel)",
                                sp->n_toks, sp->gpu_burst, "GT 740M (2-SMX Mega Burst)");
            } else {
                if (hd4k_ok) {
                    shape_bench_gpu(m, SIL_BACKEND_HD4000, "Intel HD 4000 (SLM Zero-Copy)", sp->n_toks, 0, NULL);
                    shape_bench_gpu(m, SIL_BACKEND_HD4000_MEGA, "Intel HD 4000 (1-WG Megakernel)",
                                    sp->n_toks, sp->hd4k_burst, "Intel HD 4000 (1-WG Mega Burst)");
                }
                shape_bench_gpu(m, SIL_BACKEND_GT740M, "GT 740M (Fused sm_35 PTX)", sp->n_toks, 0, NULL);
                if (cfg.d_ff <= 2048) {
                    shape_bench_gpu(m, SIL_BACKEND_GT740M_MEGA, "GT 740M (2-SMX Megakernel)",
                                    sp->n_toks, sp->gpu_burst, "GT 740M (2-SMX Mega Burst)");
                }
            }
#endif
            sil_model_free(m);
        }
    }

#if SIL_HAVE_D3D12
    /* Long-Context KV-INT8 Benchmark (ctx=1024 & ctx=2048 on SmolLM2-135M Q4_0) */
    {
        const int ctxs[2] = { 1024, 2048 };
        for (int ci = 0; ci < 2; ci++) {
            SilConfig lc = {0};
            lc.vocab_size = 49152; lc.d_model = 576; lc.n_layers = 30;
            lc.n_heads = 9; lc.n_kv_heads = 3; lc.head_dim = 64; lc.d_ff = 1536;
            lc.max_seq_len = ctxs[ci]; lc.rope_theta = 10000.0f; lc.rms_eps = 1e-5f;
            lc.quant_type = SIL_QUANT_Q4_0; lc.tied_embeddings = 1;
            SilModel* lm = sil_model_create_synthetic_direct(&lc, 2027u);
            if (!lm) continue;
            double kv32 = (double)sil_kv_cache_bytes(&lc, SIL_KV_FP32) / (1024.0 * 1024.0);
            double kv16 = (double)sil_kv_cache_bytes(&lc, SIL_KV_FP16) / (1024.0 * 1024.0);
            double kv8  = (double)sil_kv_cache_bytes(&lc, SIL_KV_INT8) / (1024.0 * 1024.0);
            printf("\n--- Long-Context KV-INT8: SmolLM2-135M [Q4_0, ctx=%d] (KV: FP32=%.1fMB FP16=%.1fMB INT8=%.1fMB) ---\n",
                   ctxs[ci], kv32, kv16, kv8);
            SilKvType kvt[2] = { SIL_KV_FP16, SIL_KV_INT8 };
            const char* kvn[2] = { "GCN 1.1 D3D12 (KV-FP16 @512)", "GCN 1.1 D3D12 (KV-INT8 @512)" };
            for (int ki = 0; ki < 2; ki++) {
                SilD3d12State* dg = d3d12_state_create_kv(lm, kvt[ki], "kernels");
                if (!dg) continue;
                int32_t ptoks[512];
                for (int p = 0; p < 512; p++) ptoks[p] = (p % 1000) + 1;
                d3d12_prefill_tokens(dg, ptoks, 512, 0);
                double t0 = wall_sec();
                int32_t tok = 1;
                for (int d = 0; d < 20; d++) tok = d3d12_forward_token(dg, tok, 512 + d, NULL);
                double dt = wall_sec() - t0;
                double tps = 20.0 / dt;
                printf("  %-32s | %7.2f tok/s | %7.2f ms/tok\n", kvn[ki], tps, 1000.0 / tps);
                d3d12_state_free(dg);
            }
            sil_model_free(lm);
        }
    }
#endif
    return failures ? 1 : 0;
}

static void st_run_scalar(const SilModel* m, SilKvType kv, const int32_t* toks, int n_toks,
                          float* out_logits, int32_t* out_next) {
    SilScalarState* sc = cpu_scalar_create_kv(m, 1, 0, kv);
    int32_t cur = toks[0];
    for (int i = 0; i < n_toks; i++) {
        int32_t next = cpu_scalar_forward_token(sc, cur, i, (i == n_toks - 1) ? out_logits : NULL);
        out_next[i] = next;
        cur = (i + 1 < n_toks) ? toks[i + 1] : next;
    }
    cpu_scalar_free(sc);
}

#if SIL_HAVE_X86_AVX1
static void st_run_avx(const SilModel* m, int fast_int8, SilKvType kv, const int32_t* toks, int n_toks,
                       float* out_logits, int32_t* out_next) {
    SilCpuState* cpu = cpu_state_create_opts(m, 2, fast_int8, kv);
    int32_t cur = toks[0];
    for (int i = 0; i < n_toks; i++) {
        int32_t next = cpu_forward_token(cpu, cur, i, (i == n_toks - 1) ? out_logits : NULL);
        out_next[i] = next;
        cur = (i + 1 < n_toks) ? toks[i + 1] : next;
    }
    cpu_state_free(cpu);
}
#endif

static void st_check_logits(const char* label, const float* ref, const float* test, int V,
                            const int32_t* ref_next, const int32_t* test_next, int n_toks,
                            float tol, int require_exact, int* failures) {
    float md = 0.0f;
    int non_finite = 0;
    for (int v = 0; v < V; v++) {
        if (!isfinite(test[v]) || !isfinite(ref[v])) { non_finite = 1; break; }
        float d = fabsf(test[v] - ref[v]);
        if (d > md) md = d;
    }
    int matched = 0;
    for (int i = 0; i < n_toks; i++) {
        if (test_next[i] == ref_next[i]) matched++;
    }
    int ok = !non_finite && (md <= tol) && (!require_exact || matched == n_toks);
    printf("  [%s] %-34s | max_err=%.6f | match=%d/%d\n",
           ok ? "PASS" : "FAIL", label, md, matched, n_toks);
    if (!ok) (*failures)++;
}

int cmd_self_test(void) {
    printf("[SELF-TEST] Running self-contained Shale verification suite...\n");
    int failures = 0;

    SilConfig cfg = {0};
    cfg.vocab_size = 256;
    cfg.d_model = 160;
    cfg.n_layers = 2;
    cfg.n_heads = 5;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 32;
    cfg.d_ff = 320;
    cfg.max_seq_len = 64;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5f;
    cfg.quant_type = SIL_QUANT_FP32;
    cfg.tied_embeddings = 1;

    SilModel* fp32 = sil_model_create_synthetic(&cfg, 12345u);
    SilModel* q4   = fp32 ? sil_model_quantize(fp32, SIL_QUANT_Q4_0) : NULL;
    SilModel* t158 = fp32 ? sil_model_quantize(fp32, SIL_QUANT_T158) : NULL;

    SilConfig cfg_flags = cfg;
    cfg_flags.use_subln = 1;
    cfg_flags.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP;
    SilModel* fp32_flags = sil_model_create_synthetic(&cfg_flags, 54321u);
    SilModel* t158_flags = fp32_flags ? sil_model_quantize(fp32_flags, SIL_QUANT_T158) : NULL;

    if (!fp32 || !q4 || !t158 || !fp32_flags || !t158_flags) {
        fprintf(stderr, "  [FAIL] Synthetic model allocation failed\n");
    sil_model_free(t158_flags);
        sil_model_free(fp32_flags);
        sil_model_free(t158);
        sil_model_free(q4);
        sil_model_free(fp32);
        return 1;
    }

    const int32_t seq8[8] = { 1, 17, 42, 99, 130, 200, 12, 77 };
    const int V = cfg.vocab_size;
    float* ref_logits  = (float*)malloc((size_t)V * sizeof(float));
    float* test_logits = (float*)malloc((size_t)V * sizeof(float));
    int32_t ref_next[24], test_next[24];

    /* 1. .sil save/load round-trip check */
    const char* tmp_sil = "shale_selftest_tmp.sil";
    if (sil_model_save(t158, tmp_sil) != 0) {
        printf("  [FAIL] .sil save failed\n");
        failures++;
    } else {
        SilModel* reloaded = sil_model_load(tmp_sil);
        remove(tmp_sil);
        if (!reloaded) {
            printf("  [FAIL] .sil load failed\n");
            failures++;
        } else {
            st_run_scalar(t158, SIL_KV_FP32, seq8, 6, ref_logits, ref_next);
            st_run_scalar(reloaded, SIL_KV_FP32, seq8, 6, test_logits, test_next);
            st_check_logits("SIL save/load round-trip", ref_logits, test_logits, V,
                            ref_next, test_next, 6, 1e-6f, 1, &failures);
            sil_model_free(reloaded);
        }
    }

    /* 2. Portable C99 Scalar KV quantization parity + byte sizing */
    size_t kv32 = sil_kv_cache_bytes(&cfg, SIL_KV_FP32);
    size_t kv16 = sil_kv_cache_bytes(&cfg, SIL_KV_FP16);
    size_t kv8  = sil_kv_cache_bytes(&cfg, SIL_KV_INT8);
    int kv_sz_ok = (kv16 * 2u == kv32) && (kv8 < kv16);
    printf("  [%s] %-34s | fp32=%zu fp16=%zu int8=%zu bytes\n",
           kv_sz_ok ? "PASS" : "FAIL", "KV Cache size calculation", kv32, kv16, kv8);
    if (!kv_sz_ok) failures++;

    st_run_scalar(t158, SIL_KV_FP32, seq8, 8, ref_logits, ref_next);
    st_run_scalar(t158, SIL_KV_FP16, seq8, 8, test_logits, test_next);
    st_check_logits("Scalar T158 KV-FP16", ref_logits, test_logits, V, ref_next, test_next, 8, 0.05f, 1, &failures);
    st_run_scalar(t158, SIL_KV_INT8, seq8, 8, test_logits, test_next);
    st_check_logits("Scalar T158 KV-INT8", ref_logits, test_logits, V, ref_next, test_next, 8, 0.15f, 1, &failures);
    {
        SilScalarState* spf = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_FP32);
        cpu_scalar_prefill_tokens(spf, seq8, 7, 0);
        int32_t s_last = cpu_scalar_forward_token(spf, seq8[7], 7, test_logits);
        cpu_scalar_free(spf);
        st_check_logits("Scalar T158 Prefill (7+1)", ref_logits, test_logits, V, &ref_next[7], &s_last, 1, 1e-5f, 1, &failures);
    }

#if SIL_HAVE_X86_AVX1
    /* 3. Native x86 AVX1/F16C/SSSE3 parity across FP32, Q4_0, T158, Arch Flags & KV */
    st_run_scalar(fp32, SIL_KV_FP32, seq8, 8, ref_logits, ref_next);
    st_run_avx(fp32, 0, SIL_KV_FP32, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 FP32 vs Scalar", ref_logits, test_logits, V, ref_next, test_next, 8, 1e-4f, 1, &failures);

    st_run_scalar(q4, SIL_KV_FP32, seq8, 8, ref_logits, ref_next);
    st_run_avx(q4, 0, SIL_KV_FP32, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 Q4_0 vs Scalar", ref_logits, test_logits, V, ref_next, test_next, 8, 1e-4f, 1, &failures);

    st_run_scalar(t158, SIL_KV_FP32, seq8, 8, ref_logits, ref_next);
    st_run_avx(t158, 0, SIL_KV_FP32, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 T158 vs Scalar", ref_logits, test_logits, V, ref_next, test_next, 8, 1e-4f, 1, &failures);

    {
        SilCpuState* cpf = cpu_state_create_opts(t158, 2, 0, SIL_KV_FP32);
        cpu_prefill_tokens(cpf, seq8, 7, 0);
        int32_t a_last = cpu_forward_token(cpf, seq8[7], 7, test_logits);
        cpu_state_free(cpf);
        st_check_logits("CPU AVX1 Prefill (7+1)", ref_logits, test_logits, V, &ref_next[7], &a_last, 1, 1e-4f, 1, &failures);
    }

    st_run_avx(t158, 0, SIL_KV_FP16, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 KV-FP16 (F16C)", ref_logits, test_logits, V, ref_next, test_next, 8, 0.05f, 1, &failures);

    st_run_avx(t158, 0, SIL_KV_INT8, seq8, 8, test_logits, test_next);
    st_check_logits("CPU AVX1 KV-INT8 (SSE4.1)", ref_logits, test_logits, V, ref_next, test_next, 8, 0.15f, 1, &failures);

    st_run_avx(t158, 1, SIL_KV_FP32, seq8, 8, test_logits, test_next);
    st_check_logits("CPU SSSE3 INT8 (--fast-int8)", ref_logits, test_logits, V, ref_next, test_next, 8, 0.50f, 0, &failures);

    {
        SilCpuState* cp8 = cpu_state_create_opts(t158, 2, 1, SIL_KV_FP32);
        cpu_prefill_tokens(cp8, seq8, 7, 0);
        int32_t i8_last = cpu_forward_token(cp8, seq8[7], 7, test_logits);
        cpu_state_free(cp8);
        st_check_logits("CPU SSSE3 INT8 Prefill (7+1)", ref_logits, test_logits, V, &ref_next[7], &i8_last, 1, 0.50f, 0, &failures);
    }

    st_run_scalar(t158_flags, SIL_KV_FP32, seq8, 6, ref_logits, ref_next);
    st_run_avx(t158_flags, 0, SIL_KV_FP32, seq8, 6, test_logits, test_next);
    st_check_logits("CPU AVX1 T158 SubLN+QKNorm+VRes+Cap", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);

    /* 3a-2. Block AttnRes (arXiv:2603.15031) save/load + cross-backend parity */
    {
        SilConfig cfg_ar = cfg;
        cfg_ar.n_layers = 4;
        cfg_ar.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES;
        SilModel* fp32_ar = sil_model_create_synthetic(&cfg_ar, 42424u);
        if (fp32_ar) {
            uint32_t ar_rng = 0x1234ABCDu;
            for (int32_t i = 0; i < cfg_ar.d_model; i++) {
                ar_rng ^= ar_rng << 13; ar_rng ^= ar_rng >> 17; ar_rng ^= ar_rng << 5;
                fp32_ar->attnres_final[i] = (((float)(ar_rng & 0xFFFFu) / 32767.5f) - 1.0f) * 0.1f;
            }
            for (int32_t l = 0; l < cfg_ar.n_layers; l++) {
                for (int32_t i = 0; i < cfg_ar.d_model; i++) {
                    ar_rng ^= ar_rng << 13; ar_rng ^= ar_rng >> 17; ar_rng ^= ar_rng << 5;
                    fp32_ar->layers[l].attnres_att[i] = (((float)(ar_rng & 0xFFFFu) / 32767.5f) - 1.0f) * 0.1f;
                    ar_rng ^= ar_rng << 13; ar_rng ^= ar_rng >> 17; ar_rng ^= ar_rng << 5;
                    fp32_ar->layers[l].attnres_ffn[i] = (((float)(ar_rng & 0xFFFFu) / 32767.5f) - 1.0f) * 0.1f;
                }
            }
            SilModel* t158_ar = sil_model_quantize(fp32_ar, SIL_QUANT_T158);
            const char* ar_tmp = "shale_selftest_attnres.sil";
            SilModel* t158_ar_ld = NULL;
            if (t158_ar && sil_model_save(t158_ar, ar_tmp) == 0) {
                t158_ar_ld = sil_model_load(ar_tmp);
                remove(ar_tmp);
            }
            if (t158_ar_ld) {
                st_run_scalar(t158_ar_ld, SIL_KV_FP32, seq8, 6, ref_logits, ref_next);
                st_run_avx(t158_ar_ld, 0, SIL_KV_FP32, seq8, 6, test_logits, test_next);
                st_check_logits("CPU AVX1 T158 Block AttnRes", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
#if SIL_HAVE_X86_AVX2
                {
                    SilAvx2State* ax = avx2_state_create_opts(t158_ar_ld, 4, 0, SIL_KV_FP32);
                    if (ax) {
                        for (int p = 0; p < 6; p++) test_next[p] = avx2_forward_token(ax, seq8[p], p, (p == 5) ? test_logits : NULL);
                        avx2_state_free(ax);
                        st_check_logits("CPU AVX2 T158 Block AttnRes", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
                    }
                }
#endif
#if SIL_HAVE_D3D12_PC
                {
                    SilD3d12PcTarget tgts[2] = { SIL_D3D12_PC_RDNA3, SIL_D3D12_PC_XE };
                    const char* tns[2] = { "RDNA3 T158 Block AttnRes", "Intel Xe T158 Block AttnRes" };
                    for (int ti = 0; ti < 2; ti++) {
                        SilD3d12PcState* dg = d3d12_pc_state_create_kv(t158_ar_ld, tgts[ti], SIL_KV_FP32, 0, "kernels");
                        if (dg) {
                            for (int p = 0; p < 6; p++) test_next[p] = d3d12_pc_forward_token(dg, seq8[p], p, (p == 5) ? test_logits : NULL);
                            d3d12_pc_state_free(dg);
                            st_check_logits(tns[ti], ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
                        }
                    }
                }
#endif
            } else {
                printf("  [FAIL] Block AttnRes save/load round-trip\n");
                failures++;
            }
            sil_model_free(t158_ar_ld);
            sil_model_free(t158_ar);

            /* 3a-3. SIL_FLAG_FP32_HEAD (tied FP32 lm_head omitted on disk) round-trip + parity */
            {
                SilModel* t158_fh = sil_model_quantize_opts(fp32_ar, SIL_QUANT_T158, 1);
                const char* fh_tmp = "shale_selftest_fp32head.sil";
                SilModel* t158_fh_ld = NULL;
                if (t158_fh && sil_model_save(t158_fh, fh_tmp) == 0) {
                    t158_fh_ld = sil_model_load(fh_tmp);
                    remove(fh_tmp);
                }
                if (t158_fh_ld && t158_fh_ld->lm_head.quant_type == SIL_QUANT_FP32 &&
                    (t158_fh_ld->cfg.arch_flags & SIL_FLAG_FP32_HEAD) != 0 &&
                    t158_fh_ld->cfg.tied_embeddings &&
                    memcmp(t158_fh_ld->lm_head.f32, t158_fh_ld->token_emb,
                           (size_t)cfg_ar.vocab_size * (size_t)cfg_ar.d_model * sizeof(float)) == 0) {
                    st_run_scalar(t158_fh_ld, SIL_KV_FP32, seq8, 6, ref_logits, ref_next);
                    st_run_avx(t158_fh_ld, 0, SIL_KV_FP32, seq8, 6, test_logits, test_next);
                    st_check_logits("CPU AVX1 T158 FP32-Head", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
                    st_run_avx(t158_fh_ld, 1, SIL_KV_FP32, seq8, 6, test_logits, test_next);
                    st_check_logits("CPU AVX1 INT8 T158 FP32-Head", ref_logits, test_logits, V, ref_next, test_next, 6, 0.50f, 0, &failures);
#if SIL_HAVE_X86_AVX2
                    {
                        SilAvx2State* ax = avx2_state_create_opts(t158_fh_ld, 4, 0, SIL_KV_FP32);
                        if (ax) {
                            for (int p = 0; p < 6; p++) test_next[p] = avx2_forward_token(ax, seq8[p], p, (p == 5) ? test_logits : NULL);
                            avx2_state_free(ax);
                            st_check_logits("CPU AVX2 T158 FP32-Head", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
                        }
                        SilAvx2State* axv = avx2_state_create_opts(t158_fh_ld, 4, 1, SIL_KV_FP32);
                        if (axv) {
                            for (int p = 0; p < 6; p++) test_next[p] = avx2_forward_token(axv, seq8[p], p, (p == 5) ? test_logits : NULL);
                            avx2_state_free(axv);
                            st_check_logits("CPU AVX2 VNNI T158 FP32-Head", ref_logits, test_logits, V, ref_next, test_next, 6, 0.50f, 0, &failures);
                        }
                    }
#endif
#if SIL_HAVE_D3D12_PC
                    {
                        SilD3d12PcTarget tgts[2] = { SIL_D3D12_PC_RDNA3, SIL_D3D12_PC_XE };
                        const char* tns[2] = { "RDNA3 T158 FP32-Head", "Intel Xe T158 FP32-Head" };
                        for (int ti = 0; ti < 2; ti++) {
                            SilD3d12PcState* dg = d3d12_pc_state_create_kv(t158_fh_ld, tgts[ti], SIL_KV_FP32, 0, "kernels");
                            if (dg) {
                                for (int p = 0; p < 6; p++) test_next[p] = d3d12_pc_forward_token(dg, seq8[p], p, (p == 5) ? test_logits : NULL);
                                d3d12_pc_state_free(dg);
                                st_check_logits(tns[ti], ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
                            }
                        }
                    }
#endif
                } else {
                    printf("  [FAIL] SIL_FLAG_FP32_HEAD save/load round-trip\n");
                    failures++;
                }
                sil_model_free(t158_fh_ld);
                sil_model_free(t158_fh);
            }

            /* 3a-4. SIL_FLAG_FP16_HEAD (tied FP16 lm_head on disk) + Batched AttnRes/VRes Prefill (16+1) */
            {
                SilModel* t158_h16 = sil_model_quantize_opts(fp32_ar, SIL_QUANT_T158, 2);
                const char* h16_tmp = "shale_selftest_fp16head.sil";
                SilModel* t158_h16_ld = NULL;
                if (t158_h16 && sil_model_save(t158_h16, h16_tmp) == 0) {
                    t158_h16_ld = sil_model_load(h16_tmp);
                    remove(h16_tmp);
                }
                int up_ok = 1;
                if (t158_h16_ld && t158_h16_ld->lm_head.quant_type == SIL_QUANT_FP16 &&
                    (t158_h16_ld->cfg.arch_flags & SIL_FLAG_FP16_HEAD) != 0 &&
                    t158_h16_ld->cfg.tied_embeddings) {
                    size_t en = (size_t)cfg_ar.vocab_size * (size_t)cfg_ar.d_model;
                    for (size_t k = 0; k < en; k++) {
                        if (t158_h16_ld->token_emb[k] != sil_fp16_to_fp32(t158_h16_ld->lm_head.f16[k])) {
                            up_ok = 0;
                            break;
                        }
                    }
                } else {
                    up_ok = 0;
                }
                if (up_ok) {
                    st_run_scalar(t158_h16_ld, SIL_KV_FP32, seq8, 6, ref_logits, ref_next);
                    st_run_avx(t158_h16_ld, 0, SIL_KV_FP32, seq8, 6, test_logits, test_next);
                    st_check_logits("CPU AVX1 T158 FP16-Head", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
                    st_run_avx(t158_h16_ld, 1, SIL_KV_FP32, seq8, 6, test_logits, test_next);
                    st_check_logits("CPU AVX1 INT8 T158 FP16-Head", ref_logits, test_logits, V, ref_next, test_next, 6, 0.50f, 0, &failures);
#if SIL_HAVE_X86_AVX2
                    {
                        SilAvx2State* ax = avx2_state_create_opts(t158_h16_ld, 4, 0, SIL_KV_FP32);
                        if (ax) {
                            for (int p = 0; p < 6; p++) test_next[p] = avx2_forward_token(ax, seq8[p], p, (p == 5) ? test_logits : NULL);
                            avx2_state_free(ax);
                            st_check_logits("CPU AVX2 T158 FP16-Head", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
                        }
                        SilAvx2State* axv = avx2_state_create_opts(t158_h16_ld, 4, 1, SIL_KV_FP32);
                        if (axv) {
                            for (int p = 0; p < 6; p++) test_next[p] = avx2_forward_token(axv, seq8[p], p, (p == 5) ? test_logits : NULL);
                            avx2_state_free(axv);
                            st_check_logits("CPU AVX2 VNNI T158 FP16-Head", ref_logits, test_logits, V, ref_next, test_next, 6, 0.50f, 0, &failures);
                        }
                    }
#endif
#if SIL_HAVE_D3D12_PC
                    {
                        SilD3d12PcTarget tgts[2] = { SIL_D3D12_PC_RDNA3, SIL_D3D12_PC_XE };
                        const char* tns[2] = { "RDNA3 T158 FP16-Head", "Intel Xe T158 FP16-Head" };
                        for (int ti = 0; ti < 2; ti++) {
                            SilD3d12PcState* dg = d3d12_pc_state_create_kv(t158_h16_ld, tgts[ti], SIL_KV_FP32, 0, "kernels");
                            if (dg) {
                                for (int p = 0; p < 6; p++) test_next[p] = d3d12_pc_forward_token(dg, seq8[p], p, (p == 5) ? test_logits : NULL);
                                d3d12_pc_state_free(dg);
                                st_check_logits(tns[ti], ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
                            }
                        }
                    }
#endif
                    /* Batched prefill (16+1) with AttnRes + VRes + QKNorm + FP16-Head */
                    int32_t pseq[17];
                    for (int k = 0; k < 17; k++) pseq[k] = (k * 7 + 3) % V;
                    st_run_scalar(t158_h16_ld, SIL_KV_FP32, pseq, 17, ref_logits, ref_next);
#if SIL_HAVE_X86_AVX2
                    {
                        SilAvx2State* ax = avx2_state_create_opts(t158_h16_ld, 4, 0, SIL_KV_FP32);
                        if (ax) {
                            avx2_prefill_tokens(ax, pseq, 16, 0);
                            int32_t last_t = avx2_forward_token(ax, pseq[16], 16, test_logits);
                            avx2_state_free(ax);
                            st_check_logits("AVX2 Prefill(16+1) AttnRes+VRes", ref_logits, test_logits, V, &ref_next[16], &last_t, 1, 1e-4f, 1, &failures);
                        }
                    }
#endif
#if SIL_HAVE_D3D12_PC
                    {
                        SilD3d12PcTarget tgts[2] = { SIL_D3D12_PC_RDNA3, SIL_D3D12_PC_XE };
                        const char* tns[2] = { "RDNA3 Prefill(16+1) AttnRes", "Intel Xe Prefill(16+1) AttnRes" };
                        for (int ti = 0; ti < 2; ti++) {
                            SilD3d12PcState* dg = d3d12_pc_state_create_kv(t158_h16_ld, tgts[ti], SIL_KV_FP32, 0, "kernels");
                            if (dg) {
                                d3d12_pc_prefill_tokens(dg, pseq, 16, 0);
                                int32_t last_t = d3d12_pc_forward_token(dg, pseq[16], 16, test_logits);
                                d3d12_pc_state_free(dg);
                                st_check_logits(tns[ti], ref_logits, test_logits, V, &ref_next[16], &last_t, 1, 1e-4f, 1, &failures);
                            }
                        }
                    }
#endif
                } else {
                    printf("  [FAIL] SIL_FLAG_FP16_HEAD save/load round-trip\n");
                    failures++;
                }
                sil_model_free(t158_h16_ld);
                sil_model_free(t158_h16);
            }
            sil_model_free(fp32_ar);
        } else {
            failures++;
        }
    }

    /* 3b. SiLU (SwiGLU) compat parity across Scalar & AVX1 (Q4_0 & T158) */
    {
        SilConfig cfg_silu = cfg;
        cfg_silu.arch_flags = SIL_FLAG_SILU;
        SilModel* fp32_silu = sil_model_create_synthetic(&cfg_silu, 77777u);
        SilModel* q4_silu   = fp32_silu ? sil_model_quantize(fp32_silu, SIL_QUANT_Q4_0) : NULL;
        SilModel* t158_silu = fp32_silu ? sil_model_quantize(fp32_silu, SIL_QUANT_T158) : NULL;
        if (q4_silu && t158_silu) {
            st_run_scalar(q4_silu, SIL_KV_FP32, seq8, 6, ref_logits, ref_next);
            st_run_avx(q4_silu, 0, SIL_KV_FP32, seq8, 6, test_logits, test_next);
            st_check_logits("CPU AVX1 Q4_0 SiLU vs Scalar", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);

            st_run_scalar(t158_silu, SIL_KV_FP32, seq8, 6, ref_logits, ref_next);
            st_run_avx(t158_silu, 0, SIL_KV_FP32, seq8, 6, test_logits, test_next);
            st_check_logits("CPU AVX1 T158 SiLU vs Scalar", ref_logits, test_logits, V, ref_next, test_next, 6, 1e-4f, 1, &failures);
        } else {
            failures++;
        }
        sil_model_free(t158_silu);
        sil_model_free(q4_silu);
        sil_model_free(fp32_silu);
    }
#endif

    /* 4. BPE train + save/load + encode/decode round-trip */
    const char* tmp_corp = "shale_selftest_corpus.txt";
    const char* tmp_bpe  = "shale_selftest_tmp.silbpe";
    FILE* cf = fopen(tmp_corp, "wb");
    if (!cf) {
        printf("  [FAIL] Cannot create temp BPE corpus\n");
        failures++;
    } else {
        const char* sample_lines =
            "Once upon a time, a little brown dog ran across the green meadow.\n"
            "The quick brown fox jumps over the lazy dog near the quiet river.\n"
            "Shale runs fast on constrained silicon with zero external dependencies.\n";
        for (int r = 0; r < 24; r++) fwrite(sample_lines, 1, strlen(sample_lines), cf);
        fclose(cf);

        SilBpe* bpe = bpe_train(tmp_corp, 300, 8192);
        remove(tmp_corp);
        if (!bpe || bpe_save(bpe, tmp_bpe) != 0) {
            printf("  [FAIL] BPE train/save failed\n");
            failures++;
            bpe_free(bpe);
        } else {
            bpe_free(bpe);
            SilBpe* loaded_bpe = bpe_load(tmp_bpe);
            remove(tmp_bpe);
            const char* phrase = "The quick brown fox jumps over the lazy dog. Shale runs fast on 2013 silicon!";
            int32_t ids[256];
            char decoded[512];
            size_t dpos = 0;
            int bpe_ok = 0;
            if (loaded_bpe) {
                int32_t nids = bpe_encode(loaded_bpe, phrase, strlen(phrase), ids, 256);
                for (int32_t i = 0; i < nids; i++) {
                    int32_t tlen = 0;
                    const char* s = bpe_decode_token(loaded_bpe, ids[i], &tlen);
                    if (s && tlen > 0 && dpos + (size_t)tlen < sizeof(decoded)) {
                        memcpy(decoded + dpos, s, (size_t)tlen);
                        dpos += (size_t)tlen;
                    }
                }
                decoded[dpos] = '\0';
                bpe_ok = (nids > 0 && strcmp(phrase, decoded) == 0);
                printf("  [%s] %-34s | tokens=%d/%zu bytes\n",
                       bpe_ok ? "PASS" : "FAIL", "BPE train/save/load/round-trip",
                       (int)nids, strlen(phrase));
                bpe_free(loaded_bpe);
            } else {
                printf("  [FAIL] BPE reload failed\n");
            }
            if (!bpe_ok) failures++;
        }
    }

    free(ref_logits);
    free(test_logits);

    /* 5. BPE2 GPT-2 & SentencePiece save/load/encode/decode round-trip */
    {
        char* gtoks[7] = { "<|endoftext|>", "<|im_end|>", "\xC4\xA0", "h", "i", "\xC4\xA0h", "\xC4\xA0hi" };
        uint8_t gtypes[7] = { 3, 3, 1, 1, 1, 1, 1 };
        uint32_t gml[2] = { 2, 5 };
        uint32_t gmr[2] = { 3, 4 };
        SilBpe* gb = bpe_create_v2(BPE_MODE_GPT2, 7, 2, -1, 1, 0, 0, BPE_CHAT_CHATML, gtoks, gtypes, NULL, gml, gmr);
        int gok = 0;
        const char* tmp_bpe2 = "shale_selftest_tmp2.silbpe";
        if (gb && bpe_save(gb, tmp_bpe2) == 0) {
            bpe_free(gb);
            gb = bpe_load(tmp_bpe2);
            remove(tmp_bpe2);
            if (gb) {
                int32_t ids[16];
                const char* gp = "<|endoftext|> hi<|im_end|>";
                int32_t nids = bpe_encode(gb, gp, strlen(gp), ids, 16);
                char dec[64] = {0};
                size_t dp = 0;
                for (int32_t i = 0; i < nids; i++) {
                    int32_t tl = 0;
                    const char* ts = bpe_decode_token(gb, ids[i], &tl);
                    if (tl > 0 && dp + (size_t)tl < sizeof(dec)) { memcpy(dec + dp, ts, (size_t)tl); dp += (size_t)tl; }
                }
                dec[dp] = '\0';
                gok = (nids == 3 && ids[0] == 0 && ids[1] == 6 && ids[2] == 1 && strcmp(dec, gp) == 0 && bpe_is_stop(gb, 1) && bpe_is_stop(gb, 0));
            }
        }
        bpe_free(gb);
        printf("  [%s] %-34s\n", gok ? "PASS" : "FAIL", "BPE2 GPT-2 save/load/round-trip");
        if (!gok) failures++;

        char* stoks[6] = { "<unk>", "<s>", "</s>", "\xE2\x96\x81", "h", "\xE2\x96\x81h" };
        uint8_t stypes[6] = { 2, 3, 3, 1, 1, 1 };
        float sscores[6] = { 0.0f, 0.0f, 0.0f, -5.0f, -4.0f, -1.0f };
        SilBpe* sb = bpe_create_v2(BPE_MODE_SPM, 6, 0, 1, 2, -1, 1, BPE_CHAT_ZEPHYR, stoks, stypes, sscores, NULL, NULL);
        int sok = 0;
        if (sb) {
            int32_t ids[16];
            int32_t nids = bpe_encode(sb, "h", 1, ids, 16);
            int32_t tl = 0;
            const char* ts = (nids == 1) ? bpe_decode_token(sb, ids[0], &tl) : "";
            sok = (nids == 1 && ids[0] == 5 && tl == 2 && memcmp(ts, " h", 2) == 0 && bpe_is_stop(sb, 2));
            bpe_free(sb);
        }
        printf("  [%s] %-34s\n", sok ? "PASS" : "FAIL", "BPE2 SentencePiece encode/decode");
        if (!sok) failures++;
    }

    /* 6. Zero-dependency BM25 RAG retrieval + .silrag mmap round-trip check */
    {
        const char* rag_docs =
            "Jupiter is the largest planet in our solar system and has a Great Red Spot.\n\n"
            "Photosynthesis is the biological process by which green plants convert sunlight into glucose.\n\n"
            "An electric current in metallic wires is measured in units called amperes.\n\n";
        const char* q = "how do green plants make food with sunlight photosynthesis";
        SilRagIndex* idx = sil_rag_load_buffer(rag_docs, strlen(rag_docs));
        char hit[256] = {0};
        char hit_mmap[256] = {0};
        char hit_stream[256] = {0};
        int n_hits = idx ? sil_rag_query(idx, q, 1, hit, sizeof(hit)) : 0;
        const char* tmp_rag = "shale_selftest_rag.silrag";
        int save_ok = idx ? (sil_rag_save(idx, tmp_rag) == 0) : 0;
        SilRagIndex* idx2 = save_ok ? sil_rag_load(tmp_rag) : NULL;
        SilRagIndex* idx3 = save_ok ? sil_rag_open_stream(tmp_rag) : NULL;
        int n_hits2 = idx2 ? sil_rag_query(idx2, q, 1, hit_mmap, sizeof(hit_mmap)) : 0;
        int n_hits3 = idx3 ? sil_rag_query(idx3, q, 1, hit_stream, sizeof(hit_stream)) : 0;
        int rag_ok = (idx && idx2 && idx3 &&
                      sil_rag_doc_count(idx) == 3 &&
                      sil_rag_doc_count(idx2) == 3 &&
                      sil_rag_doc_count(idx3) == 3 &&
                      n_hits == 1 && n_hits2 == 1 && n_hits3 == 1 &&
                      strstr(hit, "Photosynthesis") != NULL &&
                      strcmp(hit, hit_mmap) == 0 &&
                      strcmp(hit, hit_stream) == 0);
        printf("  [%s] %-34s | docs=%d hits=%d mmap_parity=%d stream_parity=%d\n",
               rag_ok ? "PASS" : "FAIL", "BM25 RAG & .silrag mmap/stream",
               idx ? sil_rag_doc_count(idx) : 0, n_hits,
               (n_hits == n_hits2 && strcmp(hit, hit_mmap) == 0) ? 1 : 0,
               (n_hits == n_hits3 && strcmp(hit, hit_stream) == 0) ? 1 : 0);
        if (!rag_ok) failures++;
        sil_rag_free(idx3);
        sil_rag_free(idx2);
        sil_rag_free(idx);
        remove(tmp_rag);
    }

    /* 6b. RAG title-boost, digit-version preference, X-vs-Y split, and unanswerable cutoff (70 docs) */
    {
        size_t cap = 32768u, len = 0u;
        char* buf = (char*)malloc(cap);
        int ok6b = 0;
        if (buf) {
            buf[0] = '\0';
            static const char* const KEY_DOCS[] = {
                "[Wiki | Mercury (element)] Mercury is a chemical element with atomic number 80 and symbol Hg that is liquid at standard room temperature.\n\n",
                "[Notes | Mercury is a chemical element with atomic number 80 and symbol Hg in glass] Mercury is a chemical element with atomic number 80 and symbol Hg in glass thermometer tubes.\n\n",
                "[Wiki | Thermometer] Early liquid thermometers used mercury element chemical atomic number mercury liquid temperature inside narrow glass capillary tubes.\n\n",
                "[Wiki | Apollo 11] Apollo 11 was the American spaceflight mission that first landed humans on the Moon in July 1969.\n\n",
                "[Wiki | Apollo 12] Apollo 12 was the sixth crewed mission in the Apollo program and the second to land on the Moon in November 1969.\n\n",
                "[Wiki | RISC] RISC is a reduced instruction set computer processor architecture favoring simple fixed-length instructions.\n\n",
                "[Wiki | CISC] CISC is a complex instruction set computer processor architecture supporting rich multi-cycle instructions.\n\n"
            };
            for (size_t i = 0; i < sizeof(KEY_DOCS) / sizeof(KEY_DOCS[0]); i++) {
                size_t dl = strlen(KEY_DOCS[i]);
                if (len + dl + 1u < cap) { memcpy(buf + len, KEY_DOCS[i], dl); len += dl; buf[len] = '\0'; }
            }
            for (int i = 0; i < 64; i++) {
                char filler[160];
                int fl = snprintf(filler, sizeof(filler),
                    "[Almanac | Topic %d] General filler record number %d covering mundane archival cataloging entry %d.\n\n",
                    i, i, 1000 + i);
                if (fl > 0 && len + (size_t)fl + 1u < cap) {
                    memcpy(buf + len, filler, (size_t)fl);
                    len += (size_t)fl;
                    buf[len] = '\0';
                }
            }
            SilRagIndex* idx = sil_rag_load_buffer(buf, len);
            const char* tmp_rag2 = "shale_selftest_rag2.silrag";
            int save_ok = idx ? (sil_rag_save(idx, tmp_rag2) == 0) : 0;
            SilRagIndex* immap = save_ok ? sil_rag_load(tmp_rag2) : NULL;
            SilRagIndex* istream = save_ok ? sil_rag_open_stream(tmp_rag2) : NULL;

            char m1[512]={0}, s1[512]={0}, m2[512]={0}, s2[512]={0}, m3[1024]={0}, s3[1024]={0}, m4[512]={0}, s4[512]={0};
            char r1[512]={0}, r2[512]={0}, r3[1024]={0}, r4[512]={0};
            const char* q1 = "What is the chemical element mercury?";
            const char* q2 = "When did Apollo 11 land on the Moon?";
            const char* q3 = "What are the differences between RISC and CISC architectures?";
            const char* q4 = "What is the capital of Flurbistan?";

            int hr1 = idx ? sil_rag_query(idx, q1, 1, r1, sizeof(r1)) : 0;
            int hm1 = immap ? sil_rag_query(immap, q1, 1, m1, sizeof(m1)) : 0;
            int hs1 = istream ? sil_rag_query(istream, q1, 1, s1, sizeof(s1)) : 0;

            int hr2 = idx ? sil_rag_query(idx, q2, 1, r2, sizeof(r2)) : 0;
            int hm2 = immap ? sil_rag_query(immap, q2, 1, m2, sizeof(m2)) : 0;
            int hs2 = istream ? sil_rag_query(istream, q2, 1, s2, sizeof(s2)) : 0;

            int hr3 = idx ? sil_rag_query(idx, q3, 2, r3, sizeof(r3)) : 0;
            int hm3 = immap ? sil_rag_query(immap, q3, 2, m3, sizeof(m3)) : 0;
            int hs3 = istream ? sil_rag_query(istream, q3, 2, s3, sizeof(s3)) : 0;

            int hr4 = idx ? sil_rag_query(idx, q4, 3, r4, sizeof(r4)) : 0;
            int hm4 = immap ? sil_rag_query(immap, q4, 3, m4, sizeof(m4)) : 0;
            int hs4 = istream ? sil_rag_query(istream, q4, 3, s4, sizeof(s4)) : 0;

            int q1_ok = (hr1 == 1 && hm1 == 1 && hs1 == 1 && strstr(m1, "[Wiki | Mercury (element)]") != NULL &&
                         strcmp(r1, m1) == 0 && strcmp(m1, s1) == 0);
            int q2_ok = (hr2 == 1 && hm2 == 1 && hs2 == 1 && strstr(m2, "[Wiki | Apollo 11]") != NULL &&
                         strcmp(r2, m2) == 0 && strcmp(m2, s2) == 0);
            int q3_ok = (hr3 == 2 && hm3 == 2 && hs3 == 2 &&
                         strstr(m3, "[Wiki | RISC]") != NULL && strstr(m3, "[Wiki | CISC]") != NULL &&
                         strcmp(r3, m3) == 0 && strcmp(m3, s3) == 0);
            int q4_ok = (hr4 == 0 && hm4 == 0 && hs4 == 0 && strcmp(r4, m4) == 0 && strcmp(m4, s4) == 0);

            ok6b = (idx && immap && istream && sil_rag_doc_count(idx) == 71 && q1_ok && q2_ok && q3_ok && q4_ok);
            printf("  [%s] %-34s | docs=%d title=%d num=%d xvy=%d cutoff0=%d\n",
                   ok6b ? "PASS" : "FAIL", "RAG title/XvsY/cutoff parity",
                   idx ? sil_rag_doc_count(idx) : 0, q1_ok, q2_ok, q3_ok, q4_ok);
            if (!ok6b) {
                printf("      diag: q1=%d:%s | q2=%d:%s | q3=%d:%s | q4=%d:%s\n",
                       hm1, m1, hm2, m2, hm3, m3, hm4, m4);
                failures++;
            }
            sil_rag_free(istream);
            sil_rag_free(immap);
            sil_rag_free(idx);
            remove(tmp_rag2);
            free(buf);
        } else {
            printf("  [FAIL] RAG title/XvsY/cutoff alloc failed\n");
            failures++;
        }
    }

#if SIL_HAVE_D3D12
    {
        SilConfig c128 = {0};
        c128.vocab_size = 256; c128.d_model = 256; c128.n_layers = 2;
        c128.n_heads = 2; c128.n_kv_heads = 2; c128.head_dim = 128;
        c128.d_ff = 512; c128.max_seq_len = 140;
        c128.rope_theta = 10000.0f; c128.rms_eps = 1e-5f;
        c128.quant_type = SIL_QUANT_Q4_0; c128.tied_embeddings = 1;
        SilModel* m128 = sil_model_create_synthetic_direct(&c128, 4242u);
        if (m128) {
            SilKvType kts[2] = { SIL_KV_FP16, SIL_KV_INT8 };
            float tols[2] = { 0.05f, 0.25f };
            int32_t toks128[129];
            for (int i = 0; i < 129; i++) toks128[i] = (i % 64) + 1;
            float* l_ref = (float*)malloc((size_t)c128.vocab_size * sizeof(float));
            float* l_gpu = (float*)malloc((size_t)c128.vocab_size * sizeof(float));
            for (int ki = 0; ki < 2 && l_ref && l_gpu; ki++) {
                SilD3d12State* dg = d3d12_state_create_kv(m128, kts[ki], "kernels");
                if (!dg) continue;
                SilScalarState* sc = cpu_scalar_create_kv(m128, 1, 0, kts[ki]);
                if (!sc) { d3d12_state_free(dg); continue; }
                int32_t r7 = 0, g7 = 0, r128 = 0, g128 = 0;
                for (int p = 0; p < 8; p++) {
                    r7 = cpu_scalar_forward_token(sc, toks128[p], p, (p == 7) ? l_ref : NULL);
                    g7 = d3d12_forward_token(dg, toks128[p], p, (p == 7) ? l_gpu : NULL);
                }
                float err7 = 0.0f;
                for (int v = 0; v < c128.vocab_size; v++) {
                    float d = fabsf(l_gpu[v] - l_ref[v]);
                    if (d > err7) err7 = d;
                }
                for (int p = 8; p < 129; p++) {
                    r128 = cpu_scalar_forward_token(sc, toks128[p], p, (p == 128) ? l_ref : NULL);
                }
                d3d12_state_reset_kv(dg);
                d3d12_prefill_tokens(dg, toks128, 128, 0);
                g128 = d3d12_forward_token(dg, toks128[128], 128, l_gpu);
                float err128 = 0.0f;
                for (int v = 0; v < c128.vocab_size; v++) {
                    float d = fabsf(l_gpu[v] - l_ref[v]);
                    if (d > err128) err128 = d;
                }
                int ok = (r7 == g7 && r128 == g128 && err7 <= tols[ki] && err128 <= tols[ki]);
                printf("  [%s] D3D12 hd=128 %-7s | err7=%.6f err128=%.6f | %s\n",
                       ok ? "PASS" : "FAIL", (ki == 0) ? "KV-FP16" : "KV-INT8",
                       err7, err128, (r7 == g7 && r128 == g128) ? "100% EXACT" : "MISMATCH");
                if (!ok) failures++;
                cpu_scalar_free(sc);
                d3d12_state_free(dg);
            }
            free(l_ref); free(l_gpu);
            sil_model_free(m128);
        }
    }
#endif

#if SIL_HAVE_X86_AVX2
    {
        /* Verify AVX2 exact, AVX-VNNI INT8, KV-FP16, KV-INT8, SwiGLU, flags */
        const char* names[2] = { "AVX2 FMA3/F16C T158", "AVX2 FMA3/F16C Q4_0" };
        const SilModel* mods[2] = { t158, q4 };
        for (int mi = 0; mi < 2; mi++) {
            SilScalarState* sc = cpu_scalar_create_kv(mods[mi], 1, 0, SIL_KV_FP32);
            SilAvx2State* a2 = avx2_state_create_opts(mods[mi], 8, 0, SIL_KV_FP32);
            float* lr = (float*)malloc((size_t)mods[mi]->cfg.vocab_size * sizeof(float));
            float* lt = (float*)malloc((size_t)mods[mi]->cfg.vocab_size * sizeof(float));
            int32_t tr = 0, ta = 0, ok_seq = 1;
            for (int p = 0; p < 8; p++) {
                tr = cpu_scalar_forward_token(sc, 1 + p, p, (p == 7) ? lr : NULL);
                ta = avx2_forward_token(a2, 1 + p, p, (p == 7) ? lt : NULL);
                if (tr != ta) ok_seq = 0;
            }
            float me = 0.0f;
            for (int v = 0; v < mods[mi]->cfg.vocab_size; v++) {
                float d = fabsf(lt[v] - lr[v]);
                if (d > me) me = d;
            }
            int ok = ok_seq && (me <= 1e-4f);
            printf("  [%s] %-34s | max_err=%.6f | %s\n", ok ? "PASS" : "FAIL", names[mi], me, ok_seq ? "EXACT 8/8" : "DIFF");
            if (!ok) failures++;
            free(lr); free(lt);
            cpu_scalar_free(sc);
            avx2_state_free(a2);
        }
        /* AVX-VNNI / vpshufb INT8 fast path check */
        for (int mi = 0; mi < 2; mi++) {
            const SilModel* mod = (mi == 0) ? t158 : q4;
            const char* lbl = (mi == 0) ? "AVX2 vpshufb INT8 T158" : "AVX-VNNI vpdpbusd Q4_0";
            SilScalarState* sc = cpu_scalar_create_kv(mod, 1, 0, SIL_KV_FP32);
            SilAvx2State* av = avx2_state_create_opts(mod, 8, 1, SIL_KV_FP32);
            float* lr = (float*)malloc((size_t)mod->cfg.vocab_size * sizeof(float));
            float* lt = (float*)malloc((size_t)mod->cfg.vocab_size * sizeof(float));
            int match = 0;
            for (int p = 0; p < 8; p++) {
                int32_t tr = cpu_scalar_forward_token(sc, 1 + p, p, (p == 7) ? lr : NULL);
                int32_t ta = avx2_forward_token(av, 1 + p, p, (p == 7) ? lt : NULL);
                if (tr == ta) match++;
            }
            float me = 0.0f;
            for (int v = 0; v < mod->cfg.vocab_size; v++) {
                float d = fabsf(lt[v] - lr[v]);
                if (d > me) me = d;
            }
            int ok = (me <= 0.25f && match >= 7);
            printf("  [%s] %-34s | max_err=%.6f | match=%d/8\n", ok ? "PASS" : "FAIL", lbl, me, match);
            if (!ok) failures++;
            free(lr); free(lt);
            cpu_scalar_free(sc);
            avx2_state_free(av);
        }
    }
#endif

#if SIL_HAVE_D3D12_PC
    {
        SilD3d12PcTarget targets[2] = { SIL_D3D12_PC_RDNA3, SIL_D3D12_PC_XE };
        const char* tnames[2] = { "RDNA3 RX7900XTX", "Intel UHD 770" };
        const SilModel* mods[3] = { fp32, q4, t158 };
        const char* mnames[3] = { "FP32", "Q4_0", "T158" };
        for (int ti = 0; ti < 2; ti++) {
            for (int mi = 0; mi < 3; mi++) {
                SilD3d12PcState* dg = d3d12_pc_state_create_kv(mods[mi], targets[ti], SIL_KV_FP32, 0, "kernels");
                if (!dg) {
                    printf("  [SKIP] %-16s %-4s (adapter unavailable)\n", tnames[ti], mnames[mi]);
                    continue;
                }
                SilScalarState* sc = cpu_scalar_create_kv(mods[mi], 1, 0, SIL_KV_FP32);
                float* lr = (float*)malloc((size_t)mods[mi]->cfg.vocab_size * sizeof(float));
                float* lt = (float*)malloc((size_t)mods[mi]->cfg.vocab_size * sizeof(float));
                int32_t tr = 0, tg = 0, match = 0;
                for (int p = 0; p < 8; p++) {
                    tr = cpu_scalar_forward_token(sc, 1 + p, p, (p == 7) ? lr : NULL);
                    tg = d3d12_pc_forward_token(dg, 1 + p, p, (p == 7) ? lt : NULL);
                    if (tr == tg) match++;
                }
                float me = 0.0f;
                for (int v = 0; v < mods[mi]->cfg.vocab_size; v++) {
                    float d = fabsf(lt[v] - lr[v]);
                    if (d > me) me = d;
                }
                int ok = (match == 8 && me <= 1e-4f);
                printf("  [%s] %-16s %-17s | max_err=%.6f | match=%d/8\n",
                       ok ? "PASS" : "FAIL", tnames[ti], mnames[mi], me, match);
                if (!ok) failures++;
                free(lr); free(lt);
                cpu_scalar_free(sc);
                d3d12_pc_state_free(dg);
            }
            /* Also test KV-FP16 & KV-INT8 & Burst & Prefill on T158 */
            SilD3d12PcState* d16 = d3d12_pc_state_create_kv(t158, targets[ti], SIL_KV_FP16, 0, "kernels");
            if (d16) {
                SilScalarState* sc = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_FP16);
                float* lr = (float*)malloc((size_t)t158->cfg.vocab_size * sizeof(float));
                float* lt = (float*)malloc((size_t)t158->cfg.vocab_size * sizeof(float));
                int32_t toks[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
                int32_t tr = 0, tg = 0;
                for (int p = 0; p < 8; p++) {
                    tr = cpu_scalar_forward_token(sc, toks[p], p, (p == 7) ? lr : NULL);
                    tg = d3d12_pc_forward_token(d16, toks[p], p, (p == 7) ? lt : NULL);
                }
                float me = 0.0f;
                for (int v = 0; v < t158->cfg.vocab_size; v++) {
                    float d = fabsf(lt[v] - lr[v]);
                    if (d > me) me = d;
                }
                int ok = (tr == tg && me <= 5e-4f);
                printf("  [%s] %-16s %-17s | max_err=%.6f | %s\n",
                       ok ? "PASS" : "FAIL", tnames[ti], "T158 KV-FP16", me, (tr == tg) ? "EXACT" : "DIFF");
                if (!ok) failures++;
                free(lr); free(lt);
                cpu_scalar_free(sc);
                d3d12_pc_state_free(d16);
            }
            SilD3d12PcState* d8 = d3d12_pc_state_create_kv(t158, targets[ti], SIL_KV_INT8, 0, "kernels");
            if (d8) {
                SilScalarState* sc = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_INT8);
                float* lr = (float*)malloc((size_t)t158->cfg.vocab_size * sizeof(float));
                float* lt = (float*)malloc((size_t)t158->cfg.vocab_size * sizeof(float));
                int32_t toks[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
                int32_t tr = 0, tg = 0;
                for (int p = 0; p < 8; p++) {
                    tr = cpu_scalar_forward_token(sc, toks[p], p, (p == 7) ? lr : NULL);
                    tg = d3d12_pc_forward_token(d8, toks[p], p, (p == 7) ? lt : NULL);
                }
                float me = 0.0f;
                for (int v = 0; v < t158->cfg.vocab_size; v++) {
                    float d = fabsf(lt[v] - lr[v]);
                    if (d > me) me = d;
                }
                int ok = (tr == tg && me <= 5e-3f);
                printf("  [%s] %-16s %-17s | max_err=%.6f | %s\n",
                       ok ? "PASS" : "FAIL", tnames[ti], "T158 KV-INT8", me, (tr == tg) ? "EXACT" : "DIFF");
                if (!ok) failures++;
                free(lr); free(lt);
                cpu_scalar_free(sc);
                d3d12_pc_state_free(d8);
            }
        }
        /* Burst + Prefill parity on RDNA3 T158 */
        SilD3d12PcState* db = d3d12_pc_state_create_kv(t158, SIL_D3D12_PC_RDNA3, SIL_KV_FP32, 1, "kernels");
        if (db) {
            int32_t btoks[8] = {0}, rtoks[8] = {0};
            SilScalarState* sc = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_FP32);
            int32_t cur = 1;
            for (int p = 0; p < 8; p++) {
                rtoks[p] = cpu_scalar_forward_token(sc, cur, p, NULL);
                cur = rtoks[p];
            }
            d3d12_pc_forward_burst(db, 1, 0, 8, btoks);
            int match = 0;
            for (int p = 0; p < 8; p++) if (btoks[p] == rtoks[p]) match++;
            int ok = (match == 8);
            printf("  [%s] %-34s | match=%d/8\n", ok ? "PASS" : "FAIL", "RDNA3 Burst Decode (8 steps)", match);
            if (!ok) failures++;
            cpu_scalar_free(sc);

            /* Batched B=4 decode parity (3-tok prefill + 4 distinct first tokens x 8 greedy steps = 32/32) */
            {
                const int B = 4, NSTEPS = 8;
                int32_t pfx[3] = { 1, 2, 3 };
                int32_t ftoks[4] = { 4, 5, 6, 7 };
                int32_t ref32[NSTEPS * B];
                int32_t got32[NSTEPS * B];
                for (int b = 0; b < B; b++) {
                    SilScalarState* scb = cpu_scalar_create_kv(t158, 1, 0, SIL_KV_FP32);
                    for (int p = 0; p < 3; p++) cpu_scalar_forward_token(scb, pfx[p], p, NULL);
                    int32_t cur = ftoks[b];
                    for (int s = 0; s < NSTEPS; s++) {
                        cur = cpu_scalar_forward_token(scb, cur, 3 + s, NULL);
                        ref32[s * B + b] = cur;
                    }
                    cpu_scalar_free(scb);
                }
                d3d12_pc_prefill_tokens(db, pfx, 3, 0);
                int brc = d3d12_pc_forward_burst_batch(db, ftoks, 3, B, NSTEPS, 1, 0.0f, 0.0f, 0u, got32);
                int bm = 0;
                if (brc == 0) {
                    for (int i = 0; i < NSTEPS * B; i++) if (got32[i] == ref32[i]) bm++;
                }
                int bok = (brc == 0 && bm == NSTEPS * B);
                printf("  [%s] %-34s | match=%d/32\n", bok ? "PASS" : "FAIL", "RDNA3 Dense T158 Batch B=4", bm);
                if (!bok) failures++;
                int32_t smok[NSTEPS * B];
                int src = d3d12_pc_forward_burst_batch(db, ftoks, 3, B, NSTEPS, 1, 0.8f, 0.05f, 42u, smok);
                int sok = (src == 0);
                for (int i = 0; i < NSTEPS * B && sok; i++) {
                    if (smok[i] < 0 || smok[i] >= t158->cfg.vocab_size) sok = 0;
                }
                printf("  [%s] %-34s | rc=%d\n", sok ? "PASS" : "FAIL", "RDNA3 Dense Batch B=4 Sample Smoke", src);
                if (!sok) failures++;
            }
            d3d12_pc_state_free(db);
        }
    }
#endif

    /* Fine-Grained Sparse MoE save/load round-trip & cross-backend parity */
    {
        SilConfig cm = {0};
        cm.vocab_size = 256;
        cm.d_model = 64;
        cm.n_layers = 2;
        cm.n_heads = 2;
        cm.n_kv_heads = 1;
        cm.head_dim = 32;
        cm.d_ff = 128;
        cm.max_seq_len = 64;
        cm.rope_theta = 10000.0f;
        cm.rms_eps = 1e-5f;
        cm.quant_type = SIL_QUANT_FP32;
        cm.tied_embeddings = 1;
        cm.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES | SIL_FLAG_MOE;
        SilMoeConfig mm = {0};
        mm.n_experts = 4;
        mm.top_k = 2;
        mm.d_ff_expert = 64;
        mm.d_ff_shared = 64;
        mm.first_moe_layer = 1;

        SilModel* m_fp32 = sil_model_create_synthetic_moe(&cm, &mm, 98765u);
        SilModel* m_t158 = m_fp32 ? sil_model_quantize_opts(m_fp32, SIL_QUANT_T158, 2) : NULL;
        const char* moe_tmp = "shale_selftest_moe.sil";
        SilModel* m_ld = NULL;
        if (m_t158 && sil_model_save(m_t158, moe_tmp) == 0) {
            m_ld = sil_model_load(moe_tmp);
            remove(moe_tmp);
        }
        if (m_ld && (m_ld->cfg.arch_flags & SIL_FLAG_MOE) && m_ld->layers[1].is_moe &&
            !m_ld->layers[0].is_moe && m_ld->moe.n_experts == 4 && m_ld->moe.top_k == 2) {
            float* moe_ref_logits  = (float*)malloc((size_t)cm.vocab_size * sizeof(float));
            float* moe_test_logits = (float*)malloc((size_t)cm.vocab_size * sizeof(float));
            if (!moe_ref_logits || !moe_test_logits) {
                printf("  [FAIL] SIL MoE logits buffer allocation failed\n");
                failures++;
                free(moe_ref_logits);
                free(moe_test_logits);
            } else {
            const int32_t mseq[8] = { 1, 9, 25, 61, 102, 144, 211, 33 };
            /* SIL_FLAG_FP16_HEAD rounds tied token_emb on save/load; use reloaded model as ref for backend parity */
            st_run_scalar(m_ld, SIL_KV_FP32, mseq, 8, moe_ref_logits, ref_next);
            {
                SilModel* m_ld2 = NULL;
                if (sil_model_save(m_ld, moe_tmp) == 0) {
                    m_ld2 = sil_model_load(moe_tmp);
                    remove(moe_tmp);
                }
                if (m_ld2) {
                    st_run_scalar(m_ld2, SIL_KV_FP32, mseq, 8, moe_test_logits, test_next);
                    st_check_logits("SIL MoE save/load round-trip", moe_ref_logits, moe_test_logits, cm.vocab_size,
                                    ref_next, test_next, 8, 1e-6f, 1, &failures);
                    sil_model_free(m_ld2);
                } else {
                    printf("  [FAIL] SIL MoE second save/load round-trip\n");
                    failures++;
                }
            }
#if SIL_HAVE_X86_AVX1
            st_run_avx(m_ld, 0, SIL_KV_FP32, mseq, 8, moe_test_logits, test_next);
            st_check_logits("CPU AVX1 MoE T158+FP16H+AttnRes", moe_ref_logits, moe_test_logits, cm.vocab_size,
                            ref_next, test_next, 8, 1e-4f, 1, &failures);
#endif
#if SIL_HAVE_X86_AVX2
            {
                SilAvx2State* ax = avx2_state_create_opts(m_ld, 4, 0, SIL_KV_FP32);
                if (ax) {
                    for (int p = 0; p < 8; p++) test_next[p] = avx2_forward_token(ax, mseq[p], p, (p == 7) ? moe_test_logits : NULL);
                    avx2_state_free(ax);
                    st_check_logits("CPU AVX2 MoE T158+FP16H+AttnRes", moe_ref_logits, moe_test_logits, cm.vocab_size,
                                    ref_next, test_next, 8, 1e-4f, 1, &failures);
                }
                SilAvx2State* av = avx2_state_create_opts(m_ld, 4, 1, SIL_KV_FP32);
                if (av) {
                    for (int p = 0; p < 8; p++) test_next[p] = avx2_forward_token(av, mseq[p], p, (p == 7) ? moe_test_logits : NULL);
                    avx2_state_free(av);
                    st_check_logits("CPU AVX2 VNNI MoE T158+FP16H", moe_ref_logits, moe_test_logits, cm.vocab_size,
                                    ref_next, test_next, 8, 0.50f, 0, &failures);
                }
            }
#endif
#if SIL_HAVE_D3D12_PC
            {
                SilD3d12PcTarget targets[2] = { SIL_D3D12_PC_RDNA3, SIL_D3D12_PC_XE };
                const char* tnames[2] = { "RDNA3 RX7900XTX MoE T158", "Intel UHD 770 MoE T158" };
                for (int ti = 0; ti < 2; ti++) {
                    SilD3d12PcState* dg = d3d12_pc_state_create_kv(m_ld, targets[ti], SIL_KV_FP32, 0, "kernels");
                    if (!dg) {
                        printf("  [SKIP] %s (adapter unavailable)\n", tnames[ti]);
                        continue;
                    }
                    for (int p = 0; p < 8; p++) test_next[p] = d3d12_pc_forward_token(dg, mseq[p], p, (p == 7) ? moe_test_logits : NULL);
                    st_check_logits(tnames[ti], moe_ref_logits, moe_test_logits, cm.vocab_size,
                                    ref_next, test_next, 8, 1e-4f, 1, &failures);
                    if (ti == 0) {
                        int32_t btoks[8] = {0}, rtoks[8] = {0};
                        SilScalarState* sc = cpu_scalar_create_kv(m_ld, 1, 0, SIL_KV_FP32);
                        int32_t cur = 1;
                        for (int p = 0; p < 8; p++) {
                            rtoks[p] = cpu_scalar_forward_token(sc, cur, p, NULL);
                            cur = rtoks[p];
                        }
                        cpu_scalar_free(sc);
                        d3d12_pc_forward_burst(dg, 1, 0, 8, btoks);
                        int bmatch = 0;
                        for (int p = 0; p < 8; p++) if (btoks[p] == rtoks[p]) bmatch++;
                        printf("  [%s] %-34s | match=%d/8\n",
                               (bmatch == 8) ? "PASS" : "FAIL", "RDNA3 MoE Burst Decode (8 steps)", bmatch);
                        if (bmatch != 8) failures++;

                        /* Batched MoE B=4 parity (3-tok prefill + 4 distinct first tokens x 8 greedy steps = 32/32) */
                        {
                            const int B = 4, NSTEPS = 8;
                            int32_t pfx[3] = { 1, 9, 25 };
                            int32_t ftoks[4] = { 61, 102, 144, 211 };
                            int32_t ref32[NSTEPS * B];
                            int32_t got32[NSTEPS * B];
                            for (int b = 0; b < B; b++) {
                                SilScalarState* scb = cpu_scalar_create_kv(m_ld, 1, 0, SIL_KV_FP32);
                                for (int p = 0; p < 3; p++) cpu_scalar_forward_token(scb, pfx[p], p, NULL);
                                int32_t cur = ftoks[b];
                                for (int s = 0; s < NSTEPS; s++) {
                                    cur = cpu_scalar_forward_token(scb, cur, 3 + s, NULL);
                                    ref32[s * B + b] = cur;
                                }
                                cpu_scalar_free(scb);
                            }
                            d3d12_pc_prefill_tokens(dg, pfx, 3, 0);
                            int brc = d3d12_pc_forward_burst_batch(dg, ftoks, 3, B, NSTEPS, 1, 0.0f, 0.0f, 0u, got32);
                            int bm = 0;
                            if (brc == 0) {
                                for (int i = 0; i < NSTEPS * B; i++) if (got32[i] == ref32[i]) bm++;
                            }
                            int bok = (brc == 0 && bm == NSTEPS * B);
                            printf("  [%s] %-34s | match=%d/32\n", bok ? "PASS" : "FAIL", "RDNA3 MoE T158 Batch B=4", bm);
                            if (!bok) failures++;
                            int32_t smok[NSTEPS * B];
                            int src = d3d12_pc_forward_burst_batch(dg, ftoks, 3, B, NSTEPS, 1, 0.8f, 0.05f, 99u, smok);
                            int sok = (src == 0);
                            for (int i = 0; i < NSTEPS * B && sok; i++) {
                                if (smok[i] < 0 || smok[i] >= m_ld->cfg.vocab_size) sok = 0;
                            }
                            printf("  [%s] %-34s | rc=%d\n", sok ? "PASS" : "FAIL", "RDNA3 MoE Batch B=4 Sample Smoke", src);
                            if (!sok) failures++;
                        }
                    }
                    d3d12_pc_state_free(dg);
                }
            }
#endif
            free(moe_ref_logits);
            free(moe_test_logits);
            }
        } else {
            printf("  [FAIL] SIL MoE synthetic/save/load round-trip\n");
            failures++;
        }
        sil_model_free(m_ld);
        sil_model_free(m_t158);
        sil_model_free(m_fp32);
    }

    /* Wave 13 CPU-only checks: multi-source BM25 RAG (incl. legacy single-\n), --inspect-moe, --clone-split-moe */
    {
        const char* rag_a = "shale_selftest_rag_a.txt";
        const char* rag_b = "shale_selftest_rag_b.txt";
        FILE* fa = fopen(rag_a, "wb");
        FILE* fb = fopen(rag_b, "wb");
        if (fa && fb) {
            fputs("[Wiki 2026: Mars] Mars is the fourth planet from the Sun and has two small moons named Phobos and Deimos.\n\n"
                  "[Wiki 2026: Ocean] Earth oceans cover roughly seventy percent of the planetary surface with saltwater.\n", fa);
            fputs("Quantum mechanics describes physical nature at the scale of atoms and subatomic particles.\n"
                  "A compiler translates human-readable source code written in C or Rust into optimized machine instructions.\n"
                  "photosynthesis converts sunlight carbon dioxide and water into glucose sugar and oxygen gas.\n", fb);
            fclose(fa);
            fclose(fb);
            char comb[128];
            snprintf(comb, sizeof(comb), "%s,%s", rag_a, rag_b);
            SilRagIndex* ridx = sil_rag_load(comb);
            char rbuf[512];
            int n_docs = ridx ? sil_rag_doc_count(ridx) : 0;
            int hits = ridx ? sil_rag_query(ridx, "Phobos Deimos moons planet Mars", 3, rbuf, sizeof(rbuf)) : 0;
            int ok_r = (ridx && n_docs >= 5 && hits >= 1 && strstr(rbuf, "Phobos") != NULL);
            printf("  [%s] %-34s | docs=%d hits=%d\n", ok_r ? "PASS" : "FAIL", "Multi-source RAG + legacy single-NL", n_docs, hits);
            if (!ok_r) failures++;
            if (ridx) sil_rag_free(ridx);
        } else {
            if (fa) fclose(fa);
            if (fb) fclose(fb);
            printf("  [FAIL] Could not create temp RAG test files\n");
            failures++;
        }
        remove(rag_a);
        remove(rag_b);
    }
    {
        SilConfig cm = {0};
        cm.vocab_size = 257; /* 256 byte tokens + EOS=0 */
        cm.d_model = 64; cm.n_layers = 2; cm.n_heads = 2; cm.n_kv_heads = 1; cm.head_dim = 32;
        cm.d_ff = 128; cm.max_seq_len = 64; cm.rope_theta = 10000.0f; cm.rms_eps = 1e-5f;
        cm.quant_type = SIL_QUANT_FP32; cm.tied_embeddings = 1;
        cm.arch_flags = SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP | SIL_FLAG_ATTNRES | SIL_FLAG_MOE;
        SilMoeConfig mm = {0};
        mm.n_experts = 4; mm.top_k = 2; mm.d_ff_expert = 64; mm.d_ff_shared = 64; mm.first_moe_layer = 1;
        const char* p_mod = "shale_selftest_ins_moe.sil";
        const char* p_spl = "shale_selftest_ins_moe_split.sil";
        const char* p_bpe = "shale_selftest_ins.silbpe";
        const char* p_tsv = "shale_selftest_ins_probes.tsv";
        const char* p_js  = "shale_selftest_ins_out.json";

        SilModel* fm = sil_model_create_synthetic_moe(&cm, &mm, 42424u);
        char* raw_toks[257];
        char byte_bufs[257][2];
        raw_toks[0] = (char*)"<|endoftext|>";
        for (int i = 0; i < 256; i++) {
            byte_bufs[i + 1][0] = (char)(i == 0 ? ' ' : i);
            byte_bufs[i + 1][1] = '\0';
            raw_toks[i + 1] = byte_bufs[i + 1];
        }
        SilBpe* tbpe = bpe_create_v2(BPE_MODE_SHALE, 257, 0, -1, 0, 0, 0, BPE_CHAT_SHALE, raw_toks, NULL, NULL, NULL, NULL);
        FILE* ft = fopen(p_tsv, "wb");
        if (ft) {
            fputs("code_py\tdef hello_world(x): return x * x + 1\n", ft);
            fputs("prose_en\tThe sun rose slowly over the quiet mountain valley this morning.\n", ft);
            fclose(ft);
        }
        int ok_ins = 0, ok_spl = 0;
        if (fm && tbpe && sil_model_save(fm, p_mod) == 0 && bpe_save(tbpe, p_bpe) == 0) {
            if (eval_inspect_moe(p_mod, p_bpe, p_tsv, p_js, "scalar", 1, 32, 1, 16) == 0) {
                FILE* fj = fopen(p_js, "rb");
                if (fj) {
                    char jb[16384];
                    size_t nr = fread(jb, 1, sizeof(jb) - 1, fj);
                    jb[nr] = '\0';
                    fclose(fj);
                    if (strstr(jb, "\"available\":true") && strstr(jb, "\"ramp\"") && strstr(jb, "\"ko_dloss\"")) {
                        ok_ins = 1;
                    }
                }
            }
            if (eval_clone_split_moe(p_mod, p_spl, 1, 0, 2, 1e-3f, 7u) == 0) {
                SilModel* sm = sil_model_load(p_spl);
                if (sm && sm->layers[1].is_moe && sm->layers[1].exp_w1[2].f32 != NULL) {
                    float dsum = 0.0f;
                    for (int i = 0; i < 64; i++) dsum += fabsf(sm->layers[1].exp_w1[2].f32[i] - sm->layers[1].exp_w1[0].f32[i]);
                    if (dsum > 0.0f) ok_spl = 1;
                }
                if (sm) sil_model_free(sm);
            }
        }
        printf("  [%s] %-34s\n", ok_ins ? "PASS" : "FAIL", "eval_inspect_moe (RAMP+knockout)");
        printf("  [%s] %-34s\n", ok_spl ? "PASS" : "FAIL", "eval_clone_split_moe (FP32 split)");
        if (!ok_ins) failures++;
        if (!ok_spl) failures++;
        remove(p_mod); remove(p_spl); remove(p_bpe); remove(p_tsv); remove(p_js);
        if (tbpe) bpe_free(tbpe);
        if (fm) sil_model_free(fm);
    }

    sil_model_free(t158_flags);
    sil_model_free(fp32_flags);
    sil_model_free(t158);
    sil_model_free(q4);
    sil_model_free(fp32);

    if (failures == 0) {
        int cfail = sil_crema_run_ablation_test(0);
        printf("  [%s] %-34s\n", cfail == 0 ? "PASS" : "FAIL", "CREMA Score-Centred KL-to-EMA");
        if (cfail != 0) failures++;
    }

    if (failures == 0) {
        int gok = 1;
        SilGrammarState gs;
        const char* js_ok = "{\"a\":1,\"b\":[true,null,\"hi\\n\"]}";
        sil_grammar_init(&gs, SIL_GRAMMAR_JSON);
        if (!sil_grammar_step_bytes(&gs, js_ok, strlen(js_ok)) || !sil_grammar_can_stop(&gs)) gok = 0;
        sil_grammar_init(&gs, SIL_GRAMMAR_JSON);
        if (sil_grammar_step_bytes(&gs, "{a:1}", 5u)) gok = 0;
        sil_grammar_init(&gs, SIL_GRAMMAR_JSON);
        if (sil_grammar_step_bytes(&gs, "{\"a\":1,}", 8u)) gok = 0;

        const char* sr_ok1 = "<think>plan</think>\nFile: src/a.c\n<<<<<<< SEARCH\nx = 1;\n=======\nx = 2;\n>>>>>>> REPLACE\n";
        const char* sr_ok2 = "File: a.py\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n";
        const char* sr_pre = "File: a.py\n<<<<<<< SEARCH\na\n=======\nb\n";
        sil_grammar_init(&gs, SIL_GRAMMAR_SEARCH_REPLACE);
        if (!sil_grammar_step_bytes(&gs, sr_ok1, strlen(sr_ok1)) || !sil_grammar_can_stop(&gs)) gok = 0;
        sil_grammar_init(&gs, SIL_GRAMMAR_SEARCH_REPLACE);
        if (!sil_grammar_step_bytes(&gs, sr_ok2, strlen(sr_ok2)) || !sil_grammar_can_stop(&gs)) gok = 0;
        sil_grammar_init(&gs, SIL_GRAMMAR_SEARCH_REPLACE);
        if (sil_grammar_step_bytes(&gs, "Here is the fix:", 16u)) gok = 0;
        sil_grammar_init(&gs, SIL_GRAMMAR_SEARCH_REPLACE);
        if (!sil_grammar_step_bytes(&gs, sr_pre, strlen(sr_pre)) || sil_grammar_can_stop(&gs)) gok = 0;
        printf("  [%s] %-34s\n", gok ? "PASS" : "FAIL", "Constrained grammar (JSON + SEARCH/REPLACE)");
        if (!gok) failures++;
    }

    if (failures == 0) {
        int kv_fail = cmd_self_test_kv();
        if (kv_fail != 0) failures += kv_fail;
    }

    if (failures == 0) {
        printf("[SELF-TEST] ALL CHECKS PASSED\n");
        return 0;
    }
    printf("[SELF-TEST] FAILED (%d check(s))\n", failures);
    return 1;
}

static int kv_snap_check_pair(const SilModel* m, const char* save_be, const char* load_be,
                              SilKvType kv_type, const char* label) {
    const int32_t pre_toks[12] = { 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45 };
    const int32_t cont_toks[4] = { 7, 11, 15, 19 };
    const char* snap_path = "shale_selftest_kv.silkv";
    int32_t V = m->cfg.vocab_size;
    float* ref_l = (float*)malloc((size_t)V * sizeof(float));
    float* got_l = (float*)malloc((size_t)V * sizeof(float));
    if (!ref_l || !got_l) { free(ref_l); free(got_l); return 1; }

    SilEngine* es = sil_engine_create_ex(m, save_be, 2, 0, kv_type, "kernels");
    SilEngine* el = (strcmp(save_be, load_be) == 0) ? es : sil_engine_create_ex(m, load_be, 2, 0, kv_type, "kernels");
    if (!es || !el || !sil_engine_can_kv_snapshot(es) || !sil_engine_can_kv_snapshot(el)) {
        printf("  [FAIL] %-36s | create/snapshot unsupported\n", label);
        if (el && el != es) sil_engine_free(el);
        if (es) sil_engine_free(es);
        free(ref_l); free(got_l);
        return 1;
    }

    uint64_t ph = sil_hash_tokens_fnv1a(pre_toks, 12);
    sil_engine_reset_kv(es);
    sil_engine_prefill(es, pre_toks, 12, 0);
    int wrc = sil_engine_save_kv(es, snap_path, 12, ph);

    int32_t ref_tok[4] = {0}, got_tok[4] = {0};
    for (int i = 0; i < 4; i++) {
        ref_tok[i] = sil_engine_forward_token(es, cont_toks[i], 12 + i, (i == 3) ? ref_l : NULL);
    }

    int32_t loaded_n = 0;
    uint64_t loaded_ph = 0;
    int rrc = sil_engine_load_kv(el, snap_path, &loaded_n, &loaded_ph);
    float max_err = 0.0f;
    int match = 0;
    if (wrc == 0 && rrc == 0 && loaded_n == 12 && loaded_ph == ph) {
        for (int i = 0; i < 4; i++) {
            got_tok[i] = sil_engine_forward_token(el, cont_toks[i], 12 + i, (i == 3) ? got_l : NULL);
            if (got_tok[i] == ref_tok[i]) match++;
        }
        for (int v = 0; v < V; v++) {
            float e = fabsf(ref_l[v] - got_l[v]);
            if (e > max_err) max_err = e;
        }
    }
    remove(snap_path);

    int ok = (wrc == 0 && rrc == 0 && loaded_n == 12 && loaded_ph == ph && match == 4 && max_err < 1e-5f);
    printf("  [%s] %-36s | max_err=%.6f | match=%d/4\n", ok ? "PASS" : "FAIL", label, max_err, match);
    if (el != es) sil_engine_free(el);
    sil_engine_free(es);
    free(ref_l); free(got_l);
    return ok ? 0 : 1;
}

int cmd_self_test_kv(void) {
    SilConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.magic = SIL_MAGIC;
    cfg.version = SIL_VERSION;
    cfg.vocab_size = 64;
    cfg.d_model = 64;
    cfg.d_ff = 128;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 16;
    cfg.max_seq_len = 64;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5f;
    cfg.tied_embeddings = 1;
    cfg.use_subln = 1;
    cfg.quant_type = SIL_QUANT_FP32;

    SilModel* fp32 = sil_model_create_synthetic(&cfg, 202614u);
    SilModel* t158 = fp32 ? sil_model_quantize(fp32, SIL_QUANT_T158) : NULL;
    if (!fp32 || !t158) {
        if (t158) sil_model_free(t158);
        if (fp32) sil_model_free(fp32);
        return 1;
    }

    int failures = 0;
    printf("[SELF-TEST-KV] Testing .silkv v1 prompt-prefix snapshots (CPU-only)...\n");
    failures += kv_snap_check_pair(t158, "scalar", "scalar", SIL_KV_FP32, "silkv scalar FP32");
    failures += kv_snap_check_pair(t158, "scalar", "scalar", SIL_KV_FP16, "silkv scalar FP16");
    failures += kv_snap_check_pair(t158, "scalar", "scalar", SIL_KV_INT8, "silkv scalar INT8");
#if SIL_HAVE_X86_AVX2
    failures += kv_snap_check_pair(t158, "scalar", "avx2", SIL_KV_FP32, "silkv scalar->avx2 FP32");
#endif
    sil_model_free(t158);
    sil_model_free(fp32);
    if (failures == 0) printf("[SELF-TEST-KV] ALL CHECKS PASSED\n");
    return failures;
}
