#include "cli/cli_internal.h"
#include "runtime/sieve_attn.h"
#include "runtime/kvbits_cache.h"
#include "train/fs_opsd.h"

void cli_print_usage(void) {
    printf("Shale CLI (2013 Ivy Bridge + Kepler GK208 + HD 4000 LLM Engine):\n"
           "  --backends\n"
           "  --self-test\n"
           "  --self-test-kv                         (CPU-only .silkv prompt-prefix snapshot parity check)\n"
           "  --self-test-crema                      (CPU-only CREMA 4-way off-policy ablation + EMA check)\n"
           "  --self-test-asm                        (CPU-only Angle-Scheduled Muon invariance + ablation check)\n"
           "  --self-test-sieve                      (CPU-only SIEVE query-induced sparse attention ablation)\n"
           "  --self-test-kvbits                     (CPU-only KVBits cross-layer INT4 code-space attn check)\n"
           "  --self-test-fs-opsd                    (CPU-only FS-OPSD fork/lock self-distillation ablation)\n"
           "  --bench-sieve <model.sil> <bpe> <corpus> [--backend avx2_vnni|avx2|scalar] [--threads 8]\n"
           "                [--tokens 512] [--clusters 32] [--budget 64] [--recent 16] [--imp-temp 1.0] [--layers 0,6,12,18,23]\n"
           "  --bench-kvbits <model.sil> <bpe> <corpus> [--backend avx2_vnni|avx2|scalar] [--threads 8]\n"
           "                 [--tokens 896] [--fit-tokens 512] [--ctx-tokens 256] [--code-dim 768] [--sectors 8] [--span 3] [--ridge 1e-2] [--pre-rope]\n"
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
}

int cli_cmd_self_test_crema(void) {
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

int cli_cmd_self_test_asm(void) {
    printf("[SELF-TEST-ASM] Running Angle-Scheduled Muon (arXiv:2612.34357) CPU ablation checks...\n");
    int fail = sil_muon_asm_run_ablation_test(1);
    printf("[SELF-TEST-ASM] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

int cli_cmd_self_test_sieve(void) {
    printf("[SELF-TEST-SIEVE] Running SIEVE (arXiv:2612.40324) query-induced sparse attention ablation...\n");
    int fail = sil_sieve_run_ablation_test(1);
    printf("[SELF-TEST-SIEVE] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

int cli_cmd_self_test_kvbits(void) {
    printf("[SELF-TEST-KVBITS] Running KVBits (arXiv:2612.40502) cross-layer INT4 code-space attention check...\n");
    int fail = sil_kvbits_run_ablation_test(1);
    printf("[SELF-TEST-KVBITS] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

int cli_cmd_self_test_fs_opsd(void) {
    printf("[SELF-TEST-FS-OPSD] Running FS-OPSD (arXiv:2612.42611) entropy-gated fork/lock ablation...\n");
    int fail = sil_fs_opsd_run_ablation_test(1);
    printf("[SELF-TEST-FS-OPSD] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

int cli_cmd_build_rag_index(const char* src_spec, const char* out_path) {
    double t0 = wall_sec();
    SilRagIndex* idx = sil_rag_load(src_spec);
    if (!idx) {
        fprintf(stderr, "[RAG] Failed to load source pack(s): %s\n", src_spec);
        return 1;
    }
    double t1 = wall_sec();
    if (sil_rag_save(idx, out_path) != 0) {
        fprintf(stderr, "[RAG] Failed to write index: %s\n", out_path);
        sil_rag_free(idx);
        return 1;
    }
    double t2 = wall_sec();
    long fsz = -1;
    FILE* ff = fopen(out_path, "rb");
    if (ff) { fseek(ff, 0, SEEK_END); fsz = ftell(ff); fclose(ff); }
    printf("[RAG] Built %s | docs=%d | bytes=%ld (%.2f MB) | build=%.3fs save=%.3fs\n",
           out_path, sil_rag_doc_count(idx), fsz, (fsz > 0) ? (double)fsz / (1024.0 * 1024.0) : 0.0,
           t1 - t0, t2 - t1);
    sil_rag_free(idx);
    return 0;
}

int cli_cmd_bench_sieve(int argc, char** argv) {
    const char* backend = "avx2_vnni";
    int threads = 8;
    int tokens = 512;
    int n_clusters = 32;
    int budget = 64;
    int recent = 16;
    float imp_temp = 1.0f;
    float reg = 1e-2f;
    int layers[64];
    int n_layers = 0;
    for (int i = 5; i < argc; i++) {
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--clusters") == 0 && i + 1 < argc) n_clusters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--budget") == 0 && i + 1 < argc) budget = atoi(argv[++i]);
        else if (strcmp(argv[i], "--recent") == 0 && i + 1 < argc) recent = atoi(argv[++i]);
        else if (strcmp(argv[i], "--imp-temp") == 0 && i + 1 < argc) imp_temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--reg") == 0 && i + 1 < argc) reg = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            const char* s = argv[++i];
            while (*s && n_layers < 64) {
                layers[n_layers++] = atoi(s);
                const char* cm = strchr(s, ',');
                if (!cm) break;
                s = cm + 1;
            }
        }
    }
    return eval_bench_sieve(argv[2], argv[3], argv[4], backend, threads,
                            tokens, n_clusters, budget, recent, imp_temp, reg,
                            layers, n_layers);
}

int cli_cmd_bench_kvbits(int argc, char** argv) {
    const char* backend = "avx2_vnni";
    int threads = 8;
    int tokens = 896;
    int fit_tokens = 512;
    int ctx_tokens = 256;
    int code_dim = 768;
    int n_sectors = 8;
    int span = 3;
    int pre_rope = 0;
    float ridge = 1e-2f;
    for (int i = 5; i < argc; i++) {
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fit-tokens") == 0 && i + 1 < argc) fit_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx-tokens") == 0 && i + 1 < argc) ctx_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--code-dim") == 0 && i + 1 < argc) code_dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sectors") == 0 && i + 1 < argc) n_sectors = atoi(argv[++i]);
        else if (strcmp(argv[i], "--span") == 0 && i + 1 < argc) span = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ridge") == 0 && i + 1 < argc) ridge = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--pre-rope") == 0) pre_rope = 1;
    }
    return eval_bench_kvbits(argv[2], argv[3], argv[4], backend, threads,
                             tokens, fit_tokens, ctx_tokens,
                             code_dim, n_sectors, span, ridge, pre_rope);
}
