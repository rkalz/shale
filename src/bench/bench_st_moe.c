#include "bench/bench_internal.h"
#include "train/muon_toner.h"
#include "runtime/crosslink.h"

void st_test_moe_and_features(int* failures_out) {
    int failures = *failures_out;
    int32_t ref_next[24], test_next[24];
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
    {
        int cl_ok = (sil_crosslink_run_ablation_test(0) == 0);
        printf("  [%s] %-34s\n", cl_ok ? "PASS" : "FAIL", "CrossLink frozen-backbone bridge");
        if (!cl_ok) failures++;
        int tn_ok = (sil_muon_toner_run_ablation_test(0) == 0);
        printf("  [%s] %-34s\n", tn_ok ? "PASS" : "FAIL", "Toner / MuonT (arXiv:2612.47176)");
        if (!tn_ok) failures++;
    }
    *failures_out = failures;
}
