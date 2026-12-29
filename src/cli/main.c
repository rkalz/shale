#include "cli/cli_internal.h"
#include "runtime/sieve_attn.h"
#include "runtime/kvbits_cache.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Shale CLI (2013 Ivy Bridge + Kepler GK208 + HD 4000 LLM Engine):\n"
               "  --backends\n"
               "  --self-test\n"
               "  --self-test-kv                         (CPU-only .silkv prompt-prefix snapshot parity check)\n"
               "  --self-test-crema                      (CPU-only CREMA 4-way off-policy ablation + EMA check)\n"
               "  --self-test-asm                        (CPU-only Angle-Scheduled Muon invariance + ablation check)\n"
               "  --self-test-sieve                      (CPU-only SIEVE query-induced sparse attention ablation)\n"
               "  --self-test-kvbits                     (CPU-only KVBits cross-layer INT4 code-space attn check)\n"
               "  --train-bpe <corpus> <out_bpe> [vocab=4096] [max_mb=4]\n"
               "  --build-rag-index <in.txt[,...]> <out.silrag>\n"
               "  --rag-query-tsv <index.silrag> <in.tsv> <out.tsv> [--rag-k K]\n"
               "  --train-check\n"
               "  --train-check-dual\n"
               "  --train <corpus> <bpe> <out_prefix> [--size 2m|13m|25m|50m|85m|125m|300m|moe1.3b|moe1.5b] [--steps N] [--batch N] [--seq-len N] [--max-seq N]\n"
               "          [--grad-accum K] [--dual-gpu] [--hd4000-ga M] [--dual-fp16] [--grad-ckpt] [--qat] [--qat-after N] [--sft] [--orpo] [--orpo-lambda F] [--grpo] [--grpo-clip F] [--crema-beta F] [--crema-ref fp32.sil] [--crema-kl-clip F] [--crema-no-center]\n"
               "          [--subln] [--opt adamw|muon|normuon] [--muon-asm] [--muon-asm-scale F] [--qknorm] [--vres] [--softcap] [--attnres] [--seed U] [--lr-sched wsd|cosine|decay|constant] [--lr F] [--min-lr F]\n"
               "          [--data-offset U64] [--data-len U64] [--rho-keep F] [--rho-after N] [--rho-ref-loss file.silloss] [--mtp] [--mtp-weight F] [--mtp-warmup N]\n"
               "          [--moe-experts N] [--moe-top-k N] [--moe-dff N] [--moe-shared-dff N] [--moe-first-layer N] [--moe-bias-lr F] [--freeze-router]\n"
               "          [--ckpt-every N] [--eval-every N] [--eval-corpus path] [--resume file.silckpt]\n"
               "          [--init-from file_fp32.sil] [--tok-cache file.siltok] [--max-train-mb N] [--profile]\n"
               "  --quantize <in_fp32.sil> <out.sil> <q4|t158> [--fp16-head|--fp32-head|--quant-head]\n"
               "  --import-gguf <in.gguf> <out.sil> <out.silbpe> [--quant q4|t158|fp32] [--max-seq N]\n"
               "  --verify <model.sil> [draft.sil]\n"
               "  --eval <model.sil> <bpe> <corpus> [--fast-int8]\n"
               "  --eval-useful <model.sil> <bpe> <in_valid> <ood_valid> [--chat-fmt] [--rag file.txt]\n"
               "  --score-mc <model.sil> <bpe> <in.tsv> <out.tsv> [--backend B] [--threads N] [--kv fp32|fp16|int8] [--max-items N] [--ctx N]\n"
               "  --gen-batch <model.sil> <bpe> <in.tsv> <out.tsv> [--backend B] [--threads N] [--tokens N] [--n-samples G] [--temp T] [--top-p P] [--min-p F] [--rep-pen R] [--seed U] [--chat-fmt] [--ctx N]\n"
               "  --gen-batch-server <model.sil> <bpe> [same optional flags as --gen-batch; reads in.tsv\\tout.tsv[\\tseed] or QUIT on stdin]\n"
               "  --serve <model.sil> <bpe> [--host 127.0.0.1] [--port 8080] [--backend B] [--threads N] [--kv fp16|int8|fp32] [--ctx N] [--rag path] [--rag-k K] [--fast-int8] [--model-id ID]\n"
               "  --inspect-moe <model.sil> <bpe> <probes.tsv> <out.json> [--backend B] [--threads N] [--max-toks N] [--knockout] [--ko-toks N]\n"
               "  --clone-split-moe <in_fp32.sil> <out_fp32.sil> --layer L --src E0 --dst E1 [--noise F] [--seed U]\n"
               "  --bench <target.sil> [draft.sil]\n"
               "  --bench-power <model.sil> [seconds=2]\n"
               "  --bench-shapes\n"
               "  --generate <model.sil> <bpe> [--backend scalar|cpu|cpu_int8|gt740m|mega|hd4000|hd4000_mega|spec_cpu|spec_hd4000|spec_3way]\n"
               "             [--fast-int8] [--kv fp32|fp16|int8] [--ctx N] [--chat-fmt] [--draft d.sil] [--rag file.txt] [--rag-k K] [--rag-query \"...\"] [--prompt \"...\"]\n"
               "             [--tokens N] [--temp T] [--top-p P] [--min-p F] [--rep-pen R] [--no-repeat-ngram N] [--seed U]\n"
               "  --chat <model.sil> <bpe> [--backend ...] [--fast-int8] [--kv ...] [--ctx N] [--chat-fmt|--no-chat-fmt] [--draft d.sil] [--rag file.txt] [--rag-k K] [--temp T] [--top-p P] [--min-p F] [--rep-pen R] [--no-repeat-ngram N] [--seed U]\n");
        return 0;
    }

    if (strcmp(argv[1], "--backends") == 0) {
        sil_backend_list_print();
        return 0;
    }

    if (strcmp(argv[1], "--self-test") == 0) {
        return cmd_self_test();
    }

    if (strcmp(argv[1], "--self-test-kv") == 0) {
        return cmd_self_test_kv();
    }

    if (strcmp(argv[1], "--self-test-crema") == 0) {
        printf("[SELF-TEST-CREMA] Running CREMA (arXiv:2612.40955) off-policy ablation & EMA blend check...\n");
        int fail = sil_crema_run_ablation_test(1);
        /* Verify CPU --avg-sil EMA weight blend on two tiny synthetic FP32 models */
        SilConfig cc = {0};
        cc.vocab_size = 64; cc.d_model = 32; cc.n_layers = 1; cc.n_heads = 2; cc.n_kv_heads = 1;
        cc.head_dim = 16; cc.d_ff = 64; cc.max_seq_len = 32; cc.rope_theta = 10000.0f;
        cc.rms_eps = 1e-5f; cc.quant_type = SIL_QUANT_FP32; cc.tied_embeddings = 1;
        SilModel* ma = sil_model_create_synthetic(&cc, 101u);
        SilModel* mb = sil_model_create_synthetic(&cc, 202u);
        const char* pa = "shale_crema_ema_a.sil";
        const char* pb = "shale_crema_ema_b.sil";
        const char* po = "shale_crema_ema_out.sil";
        int ema_ok = 0;
        if (ma && mb && sil_model_save(ma, pa) == 0 && sil_model_save(mb, pb) == 0) {
            const char* ins[2] = { pa, pb };
            double wts[2] = { 0.85, 0.15 };
            if (eval_avg_sil(po, ins, wts, 2) == 0) {
                SilModel* mo = sil_model_load(po);
                if (mo) {
                    float max_e = 0.0f;
                    for (int i = 0; i < cc.vocab_size * cc.d_model; i++) {
                        float exp_v = 0.85f * ma->token_emb[i] + 0.15f * mb->token_emb[i];
                        float d = fabsf(mo->token_emb[i] - exp_v);
                        if (d > max_e) max_e = d;
                    }
                    ema_ok = (max_e < 1e-6f);
                    printf("  [%s] CREMA --avg-sil EMA blend (0.85/0.15) | max_err=%.8f\n",
                           ema_ok ? "PASS" : "FAIL", max_e);
                    sil_model_free(mo);
                }
            }
        }
        remove(pa); remove(pb); remove(po);
        if (ma) sil_model_free(ma);
        if (mb) sil_model_free(mb);
        if (!ema_ok) fail = 1;
        printf("[SELF-TEST-CREMA] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
        return fail;
    }

    if (strcmp(argv[1], "--self-test-asm") == 0) {
        printf("[SELF-TEST-ASM] Running Angle-Scheduled Muon (arXiv:2612.34357) CPU ablation checks...\n");
        int fail = sil_muon_asm_run_ablation_test(1);
        printf("[SELF-TEST-ASM] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
        return fail;
    }

    if (strcmp(argv[1], "--self-test-sieve") == 0) {
        printf("[SELF-TEST-SIEVE] Running SIEVE (arXiv:2612.40324) query-induced sparse attention ablation...\n");
        int fail = sil_sieve_run_ablation_test(1);
        printf("[SELF-TEST-SIEVE] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
        return fail;
    }

    if (strcmp(argv[1], "--self-test-kvbits") == 0) {
        printf("[SELF-TEST-KVBITS] Running KVBits (arXiv:2612.40502) cross-layer INT4 code-space attention check...\n");
        int fail = sil_kvbits_run_ablation_test(1);
        printf("[SELF-TEST-KVBITS] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
        return fail;
    }

    if (strcmp(argv[1], "--train-bpe") == 0 && argc >= 4) {
        int vocab = (argc >= 5) ? atoi(argv[4]) : 4096;
        size_t max_b = (size_t)((argc >= 6) ? atoi(argv[5]) : 4) * 1024u * 1024u;
        SilBpe* bpe = bpe_train(argv[2], vocab, max_b);
        if (!bpe) return 1;
        bpe_save(bpe, argv[3]);
        bpe_free(bpe);
        return 0;
    }

    if (strcmp(argv[1], "--build-rag-index") == 0 && argc >= 4) {
        double t0 = wall_sec();
        SilRagIndex* idx = sil_rag_load(argv[2]);
        if (!idx) {
            fprintf(stderr, "[RAG] Failed to load source pack(s): %s\n", argv[2]);
            return 1;
        }
        double t1 = wall_sec();
        if (sil_rag_save(idx, argv[3]) != 0) {
            fprintf(stderr, "[RAG] Failed to write index: %s\n", argv[3]);
            sil_rag_free(idx);
            return 1;
        }
        double t2 = wall_sec();
        long fsz = -1;
        FILE* ff = fopen(argv[3], "rb");
        if (ff) { fseek(ff, 0, SEEK_END); fsz = ftell(ff); fclose(ff); }
        printf("[RAG] Built %s | docs=%d | bytes=%ld (%.2f MB) | build=%.3fs save=%.3fs\n",
               argv[3], sil_rag_doc_count(idx), fsz, (fsz > 0) ? (double)fsz / (1024.0 * 1024.0) : 0.0,
               t1 - t0, t2 - t1);
        sil_rag_free(idx);
        return 0;
    }

    if (strcmp(argv[1], "--rag-query-tsv") == 0 && argc >= 5) {
        int rag_k = 3;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--rag-k") == 0 && i + 1 < argc) {
                rag_k = atoi(argv[++i]);
                if (rag_k < 1) rag_k = 1;
            }
        }
        return sil_rag_query_tsv(argv[2], argv[3], argv[4], rag_k) == 0 ? 0 : 1;
    }

    if (strcmp(argv[1], "--train-check") == 0) {
#if SIL_HAVE_D3D12_PC
        int rc = d3d12_pc_train_sanity_check("kernels");
  #if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
        int wrc = vk_wmma_sanity_check("build/spv");
        if (wrc != 0) rc = wrc;
        int wtrc = vk_wmma_train_sanity_check("build/spv");
        if (wtrc != 0) rc = wtrc;
  #endif
        return rc == 0 ? 0 : 1;
#else
        return train_sanity_check("kernels") == 0 ? 0 : 1;
#endif
    }

    if (strcmp(argv[1], "--wmma-check") == 0) {
#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
        int wrc = vk_wmma_sanity_check("build/spv");
        int wtrc = vk_wmma_train_sanity_check("build/spv");
        return (wrc == 0 && wtrc == 0) ? 0 : 1;
#else
        printf("[VK-WMMA] Windows-only Vulkan VK_KHR_cooperative_matrix backend not compiled in this build.\n");
        return 1;
#endif
    }

    if (strcmp(argv[1], "--train-check-dual") == 0) {
        return train_sanity_check_hd4000("kernels") == 0 ? 0 : 1;
    }


    if (strcmp(argv[1], "--train") == 0 && argc >= 5) {
        return cli_cmd_train(argc, argv);
    }

    if (strcmp(argv[1], "--quantize") == 0 && argc >= 5) {
        SilModel* m = sil_model_load(argv[2]);
        if (!m) return 1;
        int q = (strcmp(argv[4], "t158") == 0) ? SIL_QUANT_T158 : SIL_QUANT_Q4_0;
        int head_mode = 0;
        if (m->cfg.arch_flags & SIL_FLAG_FP16_HEAD) head_mode = 2;
        else if (m->cfg.arch_flags & SIL_FLAG_FP32_HEAD) head_mode = 1;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--fp16-head") == 0) head_mode = 2;
            else if (strcmp(argv[i], "--fp32-head") == 0) head_mode = 1;
            else if (strcmp(argv[i], "--quant-head") == 0) head_mode = 0;
        }
        SilModel* qm = sil_model_quantize_opts(m, q, head_mode);
        if (!qm) { sil_model_free(m); return 1; }
        int rc = sil_model_save(qm, argv[3]);
        sil_model_free(qm);
        sil_model_free(m);
        return rc != 0 ? 1 : 0;
    }

    if (strcmp(argv[1], "--import-gguf") == 0 && argc >= 5) {
        int32_t q = SIL_QUANT_Q4_0;
        int32_t max_seq = 0;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--quant") == 0 && i + 1 < argc) {
                const char* qs = argv[++i];
                if (strcmp(qs, "t158") == 0) q = SIL_QUANT_T158;
                else if (strcmp(qs, "fp32") == 0) q = SIL_QUANT_FP32;
                else q = SIL_QUANT_Q4_0;
            } else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
                max_seq = atoi(argv[++i]);
            }
        }
        return sil_import_gguf(argv[2], argv[3], argv[4], q, max_seq);
    }

    if (strcmp(argv[1], "--verify") == 0 && argc >= 3) {
        return cmd_verify(argv[2], argc >= 4 ? argv[3] : NULL);
    }

    if (strcmp(argv[1], "--eval") == 0 && argc >= 5) {
        int fast_int8 = 0;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--fast-int8") == 0) fast_int8 = 1;
        }
        if (fast_int8) return eval_run_suite_cpu(argv[2], argv[3], argv[4], 1);
        return eval_run_suite(argv[2], argv[3], argv[4]);
    }

    if (strcmp(argv[1], "--eval-useful") == 0 && argc >= 6) {
        int chat_fmt = 0;
        const char* rag_path = NULL;
        for (int i = 6; i < argc; i++) {
            if (strcmp(argv[i], "--chat-fmt") == 0) chat_fmt = 1;
            else if (strcmp(argv[i], "--rag") == 0 && i + 1 < argc) rag_path = argv[++i];
        }
        return eval_run_useful_ex(argv[2], argv[3], argv[4], argv[5], chat_fmt, rag_path);
    }

    if (strcmp(argv[1], "--score-mc") == 0 && argc >= 6) {
        const char* backend = "avx2_vnni";
        int threads = 8;
        int max_items = 0;
        int ctx_override = 0;
        SilKvType kv_type = SIL_KV_FP32;
        for (int i = 6; i < argc; i++) {
            if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--kv") == 0 && i + 1 < argc) kv_type = parse_kv_type(argv[++i]);
            else if (strcmp(argv[i], "--max-items") == 0 && i + 1 < argc) max_items = atoi(argv[++i]);
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_override = atoi(argv[++i]);
        }
        return eval_score_mc_tsv_ex(argv[2], argv[3], argv[4], argv[5], backend, threads, max_items, ctx_override, kv_type);
    }

    if ((strcmp(argv[1], "--gen-batch") == 0 && argc >= 6) ||
        (strcmp(argv[1], "--gen-batch-server") == 0 && argc >= 4)) {
        int is_server = (strcmp(argv[1], "--gen-batch-server") == 0);
        int opt_start = is_server ? 4 : 6;
        const char* backend = "avx2_vnni";
        int threads = 8;
        int tokens = 192;
        int n_samples = 1;
        float temp = 0.0f;
        float top_p = 0.9f;
        float min_p = 0.05f;
        float rep_pen = 1.0f;
        uint32_t custom_seed = 0;
        int chat_fmt = 0;
        int ctx_override = 0;
        const char* stops[8] = {0};
        char stop_bufs[8][128];
        int n_stops = 0;
        for (int i = opt_start; i < argc; i++) {
            if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--n-samples") == 0 && i + 1 < argc) n_samples = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) min_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--rep-pen") == 0 && i + 1 < argc) rep_pen = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) custom_seed = (uint32_t)strtoul(argv[++i], NULL, 10);
            else if (strcmp(argv[i], "--chat-fmt") == 0) chat_fmt = 1;
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_override = atoi(argv[++i]);
            else if (strcmp(argv[i], "--stop") == 0 && i + 1 < argc && n_stops < 8) {
                const char* src = argv[++i];
                size_t j = 0;
                for (size_t k = 0; src[k] && j + 1 < sizeof(stop_bufs[0]); k++) {
                    if (src[k] == '\\' && src[k + 1] == 'n') { stop_bufs[n_stops][j++] = '\n'; k++; }
                    else if (src[k] == '\\' && src[k + 1] == 't') { stop_bufs[n_stops][j++] = '\t'; k++; }
                    else if (src[k] == '\\' && src[k + 1] == 'r') { stop_bufs[n_stops][j++] = '\r'; k++; }
                    else stop_bufs[n_stops][j++] = src[k];
                }
                stop_bufs[n_stops][j] = '\0';
                stops[n_stops] = stop_bufs[n_stops];
                n_stops++;
            }
        }
        if (is_server) {
            return eval_gen_batch_server(argv[2], argv[3], backend, threads,
                                         tokens, n_samples, temp, top_p, min_p, rep_pen,
                                         custom_seed, chat_fmt, ctx_override, stops, n_stops);
        }
        return eval_gen_batch_tsv(argv[2], argv[3], argv[4], argv[5], backend, threads,
                                  tokens, n_samples, temp, top_p, min_p, rep_pen,
                                  custom_seed, chat_fmt, ctx_override, stops, n_stops);
    }

    if (strcmp(argv[1], "--serve") == 0 && argc >= 4) {
#ifdef SIL_HAVE_SERVER
        SilServeConfig scfg;
        memset(&scfg, 0, sizeof(scfg));
        scfg.model_path = argv[2];
        scfg.bpe_path   = argv[3];
        scfg.host       = "127.0.0.1";
        scfg.port       = 8080;
        scfg.backend    = "avx2_vnni";
        scfg.threads    = 8;
        scfg.kv_type    = SIL_KV_FP16;
        scfg.rag_k      = 1;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) scfg.host = argv[++i];
            else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) scfg.port = atoi(argv[++i]);
            else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) scfg.backend = argv[++i];
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) scfg.threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--kv") == 0 && i + 1 < argc) scfg.kv_type = parse_kv_type(argv[++i]);
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) scfg.ctx_override = atoi(argv[++i]);
            else if (strcmp(argv[i], "--rag") == 0 && i + 1 < argc) scfg.rag_path = argv[++i];
            else if (strcmp(argv[i], "--rag-k") == 0 && i + 1 < argc) { scfg.rag_k = atoi(argv[++i]); if (scfg.rag_k < 1) scfg.rag_k = 1; }
            else if (strcmp(argv[i], "--fast-int8") == 0) scfg.fast_int8 = 1;
            else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) scfg.model_id = argv[++i];
        }
        return sil_serve_run(&scfg);
#else
        fprintf(stderr, "[SERVE] This build does not include HTTP server support (compile with -DSIL_HAVE_SERVER=1).\n");
        return 1;
#endif
    }

    if (strcmp(argv[1], "--inspect-moe") == 0 && argc >= 6) {
        const char* backend = "avx2_vnni";
        int threads = 4;
        int max_toks = 1024;
        int do_knockout = 0;
        int ko_toks = 64;
        for (int i = 6; i < argc; i++) {
            if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--max-toks") == 0 && i + 1 < argc) max_toks = atoi(argv[++i]);
            else if (strcmp(argv[i], "--knockout") == 0) do_knockout = 1;
            else if (strcmp(argv[i], "--ko-toks") == 0 && i + 1 < argc) { ko_toks = atoi(argv[++i]); do_knockout = 1; }
        }
        return eval_inspect_moe(argv[2], argv[3], argv[4], argv[5], backend, threads,
                                max_toks, do_knockout, ko_toks);
    }

    if (strcmp(argv[1], "--clone-split-moe") == 0 && argc >= 4) {
        int32_t layer = -1, src_e = -1, dst_e = -1;
        float noise = 1e-3f;
        uint32_t seed = 202613u;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--layer") == 0 && i + 1 < argc) layer = atoi(argv[++i]);
            else if (strcmp(argv[i], "--src") == 0 && i + 1 < argc) src_e = atoi(argv[++i]);
            else if (strcmp(argv[i], "--dst") == 0 && i + 1 < argc) dst_e = atoi(argv[++i]);
            else if (strcmp(argv[i], "--noise") == 0 && i + 1 < argc) noise = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        }
        return eval_clone_split_moe(argv[2], argv[3], layer, src_e, dst_e, noise, seed);
    }

    if (strcmp(argv[1], "--avg-sil") == 0 && argc >= 4) {
        const char* out_p = argv[2];
        const char* in_ps[64];
        double wts[64];
        int n_in = 0, has_w = 0;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
                has_w = 1;
                const char* ws = argv[++i];
                int wi = 0;
                while (*ws && wi < 64) {
                    wts[wi++] = atof(ws);
                    const char* cm = strchr(ws, ',');
                    if (!cm) break;
                    ws = cm + 1;
                }
            } else if (n_in < 64) {
                in_ps[n_in++] = argv[i];
            }
        }
        return eval_avg_sil(out_p, in_ps, has_w ? wts : NULL, n_in);
    }

    if (strcmp(argv[1], "--ties-merge") == 0 && argc >= 5) {
        const char* out_p = argv[2];
        const char* anc_p = argv[3];
        const char* br_ps[8];
        double wts[8] = {0};
        int n_br = 0, has_w = 0;
        float density = 0.2f, scale = 1.0f;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
                has_w = 1;
                const char* ws = argv[++i];
                for (int wi = 0; *ws && wi < 8; wi++) {
                    wts[wi] = atof(ws);
                    const char* cm = strchr(ws, ',');
                    if (!cm) break;
                    ws = cm + 1;
                }
            } else if (strcmp(argv[i], "--density") == 0 && i + 1 < argc) { density = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--scale") == 0 && i + 1 < argc) { scale = (float)atof(argv[++i]); }
            else if (n_br < 8) { br_ps[n_br++] = argv[i]; }
        }
        return eval_ties_merge_sil(out_p, anc_p, br_ps, has_w ? wts : NULL, n_br, density, scale);
    }

    if (strcmp(argv[1], "--reseed-moe") == 0 && argc >= 4) {
#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
        const char* out_fp32 = NULL;
        int32_t l_arr[128], e_arr[128];
        int n_tgt = 0, mode_clone = 0;
        float noise = 1e-3f;
        uint32_t seed = 20261301u;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
                const char* s = argv[++i];
                while (*s && n_tgt < 128) {
                    int li = -1, ei = -1;
                    if (sscanf(s, "%d:%d", &li, &ei) == 2) { l_arr[n_tgt] = li; e_arr[n_tgt] = ei; n_tgt++; }
                    const char* cm = strchr(s, ',');
                    if (!cm) break;
                    s = cm + 1;
                }
            } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
                mode_clone = (strcmp(argv[++i], "clone") == 0) ? 1 : 0;
            } else if (strcmp(argv[i], "--noise") == 0 && i + 1 < argc) {
                noise = (float)atof(argv[++i]);
            } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
                seed = (uint32_t)strtoul(argv[++i], NULL, 10);
            } else if (strcmp(argv[i], "--out-fp32") == 0 && i + 1 < argc) {
                out_fp32 = argv[++i];
            }
        }
        return vk_wmma_reseed_moe_ckpt(argv[2], argv[3], l_arr, e_arr, n_tgt, mode_clone, noise, seed, out_fp32);
#else
        fprintf(stderr, "[RESEED] --reseed-moe requires a Windows Vulkan WMMA build.\n");
        return 1;
#endif
    }

    if (strcmp(argv[1], "--bench") == 0 && argc >= 3) {
        return cmd_bench(argv[2], argc >= 4 ? argv[3] : NULL);
    }

    if (strcmp(argv[1], "--bench-power") == 0 && argc >= 3) {
        double sec = (argc >= 4) ? atof(argv[3]) : 2.0;
        return cmd_bench_power(argv[2], sec);
    }

    if (strcmp(argv[1], "--bench-shapes") == 0) {
        return cmd_bench_shapes();
    }

    if ((strcmp(argv[1], "--generate") == 0 || strcmp(argv[1], "--chat") == 0) && argc >= 4) {
        int is_chat = (strcmp(argv[1], "--chat") == 0);
        SilModel* m = sil_model_load(argv[2]);
        SilBpe* bpe = bpe_load(argv[3]);
        if (!m || !bpe) return 1;
        const char* backend = "mega";
        const char* draft = NULL;
        const char* rag_path = NULL;
        int rag_k = 1;
        const char* rag_query = NULL;
        const char* prompt = "Once upon a time, there was a little ";
        int tokens = 100;
        float temp = is_chat ? 0.7f : 0.0f;
        float top_p = 0.9f;
        float min_p = is_chat ? 0.08f : 0.0f;
        float rep_pen = -1.0f;
        int no_rep_n = is_chat ? 4 : 0;
        int fast_int8 = 0;
        SilKvType kv_type = SIL_KV_FP32;
        int ctx_override = 0;
        uint32_t custom_seed = 0;
        int chat_fmt = is_chat;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
            else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft = argv[++i];
            else if (strcmp(argv[i], "--rag") == 0 && i + 1 < argc) rag_path = argv[++i];
            else if (strcmp(argv[i], "--rag-k") == 0 && i + 1 < argc) { rag_k = atoi(argv[++i]); if (rag_k < 1) rag_k = 1; }
            else if (strcmp(argv[i], "--rag-query") == 0 && i + 1 < argc) rag_query = argv[++i];
            else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
            else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) min_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--rep-pen") == 0 && i + 1 < argc) rep_pen = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--no-repeat-ngram") == 0 && i + 1 < argc) no_rep_n = atoi(argv[++i]);
            else if (strcmp(argv[i], "--fast-int8") == 0) fast_int8 = 1;
            else if (strcmp(argv[i], "--kv") == 0 && i + 1 < argc) kv_type = parse_kv_type(argv[++i]);
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_override = atoi(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) custom_seed = (uint32_t)strtoul(argv[++i], NULL, 10);
            else if (strcmp(argv[i], "--chat-fmt") == 0) chat_fmt = 1;
            else if (strcmp(argv[i], "--no-chat-fmt") == 0) chat_fmt = 0;
        }
        if (ctx_override >= 32 && ctx_override <= 8192) m->cfg.max_seq_len = ctx_override;
        else if (is_chat && m->cfg.max_seq_len < 512) m->cfg.max_seq_len = 512;
        if (rep_pen < 0.0f) rep_pen = (temp > 1e-5f) ? 1.15f : 1.0f;
        SilRagIndex* rag = rag_path ? sil_rag_load(rag_path) : NULL;
        if (rag_path && !rag) {
            fprintf(stderr, "[RAG] Cannot load knowledge pack: %s\n", rag_path);
            bpe_free(bpe);
            sil_model_free(m);
            return 1;
        }
        if (rag) printf("[RAG] Loaded %d organic passages from %s (top-k=%d)\n", sil_rag_doc_count(rag), rag_path, rag_k);
        if (!is_chat) {
            run_generate(m, bpe, backend, draft, rag, rag_k, rag_query, prompt, tokens, temp, top_p, min_p, rep_pen, no_rep_n, fast_int8, kv_type, custom_seed, chat_fmt);
        } else {
            run_chat_session(m, bpe, backend, draft, rag, rag_k, tokens, temp, top_p, min_p, rep_pen, no_rep_n, fast_int8, kv_type, custom_seed, chat_fmt);
        }
        if (rag) sil_rag_free(rag);
        bpe_free(bpe);
        sil_model_free(m);
        return 0;
    }

    fprintf(stderr, "Unknown or incomplete command.\n");
    return 1;
}
