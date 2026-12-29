#include "bench/bench_internal.h"
#include "runtime/sieve_attn.h"
#include "runtime/kvbits_cache.h"
#include "train/fs_opsd.h"

void st_run_scalar(const SilModel* m, SilKvType kv, const int32_t* toks, int n_toks,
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
void st_run_avx(const SilModel* m, int fast_int8, SilKvType kv, const int32_t* toks, int n_toks,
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

void st_check_logits(const char* label, const float* ref, const float* test, int V,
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

    free(ref_logits);
    free(test_logits);

    st_test_bpe_rag(&failures);
    st_test_gpu_backends(fp32, q4, t158, &failures);
    st_test_moe_and_features(&failures);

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
        int afail = sil_muon_asm_run_ablation_test(0);
        printf("  [%s] %-34s\n", afail == 0 ? "PASS" : "FAIL", "Angle-Scheduled Muon (ASM)");
        if (afail != 0) failures++;
    }

    if (failures == 0) {
        int sfail = sil_sieve_run_ablation_test(0);
        printf("  [%s] %-34s\n", sfail == 0 ? "PASS" : "FAIL", "SIEVE Query-Induced Sparse Attn");
        if (sfail != 0) failures++;
    }

    if (failures == 0) {
        int kfail = sil_kvbits_run_ablation_test(0);
        printf("  [%s] %-34s\n", kfail == 0 ? "PASS" : "FAIL", "KVBits INT4 Code-Space Attn");
        if (kfail != 0) failures++;
    }
    if (failures == 0) {
        int ffail = sil_fs_opsd_run_ablation_test(0);
        printf("  [%s] %-34s\n", ffail == 0 ? "PASS" : "FAIL", "FS-OPSD Fork/Lock Self-Distill");
        if (ffail != 0) failures++;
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
    if (failures == 0) { int kv_fail = cmd_self_test_kv(); if (kv_fail != 0) failures += kv_fail; }
    if (failures == 0) { printf("[SELF-TEST] ALL CHECKS PASSED\n"); return 0; }
    printf("[SELF-TEST] FAILED (%d check(s))\n", failures);
    return 1;
}
