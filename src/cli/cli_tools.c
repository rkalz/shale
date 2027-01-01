#include "cli/cli_internal.h"
#include "runtime/sieve_attn.h"
#include "runtime/sieve_gpu_plan.h"
#include "runtime/rag_embed.h"
#include "runtime/rag_embed_q8.h"
#include "runtime/rag_embed_data.h"
#include "runtime/rag_embed_mine.h"
#include "train/train_embedder.h"
#include "backends/vulkan_wmma/vk_emb_train.h"
#include "runtime/kvbits_cache.h"
#include "runtime/crosslink.h"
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
           "  --self-test-crosslink                  (CPU-only Skydive Duo CrossLink frozen-backbone test)\n"
           "  --self-test-rag-hybrid                 (CPU-only SILRAG v2 Hybrid BM25F + Binary/Int8 RRF check)\n"
           "  --self-test-rag-embed                  (CPU-only bidirectional .silemb encoder + v2 RAG check)\n"
           "  --bench-sieve <model.sil> <bpe> <corpus> [--backend avx2_vnni|avx2|scalar] [--threads 8]\n"
           "                [--tokens 512] [--clusters 32] [--budget 64] [--recent 16] [--imp-temp 1.0] [--layers 0,6,12,18,23]\n"
           "  --eval-sieve-ppl <model.sil> <bpe> <corpus> [--backend B] [--threads 8] [--ctx 1024] [--prefill 512] [--eval-tokens 128] [--windows 1]\n"
           "                   [--budget 128] [--recent 32] [--clusters 32] [--imp-temp 0.5] [--dense-layers 1]\n"
           "  --bench-kvbits <model.sil> <bpe> <corpus> [--backend avx2_vnni|avx2|scalar] [--threads 8]\n"
           "                 [--tokens 896] [--fit-tokens 512] [--ctx-tokens 256] [--code-dim 768] [--sectors 8] [--span 3] [--ridge 1e-2] [--pre-rope]\n"
           "  --train-bpe <corpus> <out_bpe> [vocab=4096] [max_mb=4]\n"
           "  --build-rag-index <in.txt[,...]> <out.silrag>\n"
           "  --build-rag-v2 <in.txt[,...]> <embed.silemb> <bpe.silbpe> <out.silrag> [--threads N] [--dim D] [--binary-only] [--ivf] [--gpu]\n"
           "  --tokenize-pairs <in.jsonl> <bpe.silbpe> <train.bin> <val.bin> [--max-seq 128] [--val-count 1000]\n"
           "  --train-embedder <train.bin> <val.bin> <out.silemb> [--layers 4] [--d-model 256] [--heads 4] [--iters 2000] [--gpu]\n"
           "  --quantize-embedder <in.silemb> <out_q8.silemb>\n"
           "  --rag-query-tsv <index.silrag> <in.tsv> <out.tsv> [--rag-k K] [--rag-embed m.silemb --bpe b.silbpe]\n"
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
           "  --score-fs-opsd <model.sil> <bpe> <in.tsv> <out.tsv> [--backend B] [--threads N] [--kv fp32|fp16|int8] [--ctx N] [--tau F] [--sharp F] [--clip F] [--blend F]\n"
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
    SilConfig cc = {0};
    cc.vocab_size = 64; cc.d_model = 32; cc.n_layers = 2; cc.n_heads = 2; cc.n_kv_heads = 1;
    cc.head_dim = 16; cc.d_ff = 64; cc.max_seq_len = 64; cc.rope_theta = 10000.0f;
    cc.rms_eps = 1e-5f; cc.quant_type = SIL_QUANT_FP32; cc.tied_embeddings = 1;
    SilModel* sm = sil_model_create_synthetic(&cc, 313u);
    SilEngine* eng = sm ? sil_engine_create_ex(sm, "scalar", 1, 0, SIL_KV_FP32, "kernels") : NULL;
    float ld[64] = {0}, ls[64] = {0};
    int parity_ok = 0;
    if (eng) {
        for (int t = 0; t < 32; t++) sil_engine_forward_token(eng, (t * 7 + 3) % 64, t, (t == 31) ? ld : NULL);
        sil_engine_set_sieve_kv(eng, 64, 8, 8, 0.50f, 1, 0);
        sil_engine_reset_kv(eng);
        for (int t = 0; t < 32; t++) sil_engine_forward_token(eng, (t * 7 + 3) % 64, t, (t == 31) ? ls : NULL);
        float max_e = 0.0f;
        for (int i = 0; i < 64; i++) {
            float d = fabsf(ld[i] - ls[i]);
            if (d > max_e) max_e = d;
        }
        parity_ok = (max_e < 1e-5f);
        printf("  [%s] SIEVE runtime full-budget parity vs dense | max_err=%.2e\n",
               parity_ok ? "PASS" : "FAIL", max_e);
        sil_engine_free(eng);
    }
    if (sm) sil_model_free(sm);
    if (!parity_ok) fail = 1;
    if (sil_sieve_gpu_plan_self_test() != 0) fail = 1;
    printf("[SELF-TEST-SIEVE] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

int cli_cmd_eval_sieve_ppl(int argc, char** argv) {
    const char* backend = "avx2_vnni";
    int threads = 8, ctx = 1024, prefill = 512, eval_toks = 128;
    int budget = 128, recent = 32, clusters = 32, dense_layers = 1, windows = 1;
    float imp_temp = 0.50f;
    for (int i = 5; i < argc; i++) {
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill") == 0 && i + 1 < argc) prefill = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-tokens") == 0 && i + 1 < argc) eval_toks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--budget") == 0 && i + 1 < argc) budget = atoi(argv[++i]);
        else if (strcmp(argv[i], "--recent") == 0 && i + 1 < argc) recent = atoi(argv[++i]);
        else if (strcmp(argv[i], "--clusters") == 0 && i + 1 < argc) clusters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--imp-temp") == 0 && i + 1 < argc) imp_temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--dense-layers") == 0 && i + 1 < argc) dense_layers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--windows") == 0 && i + 1 < argc) windows = atoi(argv[++i]);
    }
    return eval_sieve_ppl(argv[2], argv[3], argv[4], backend, threads, ctx,
                          prefill, eval_toks, budget, recent, clusters, imp_temp, dense_layers, windows);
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
    const char* p_corp = "shale_fs_opsd_tmp.txt";
    const char* p_bpe  = "shale_fs_opsd_tmp.silbpe";
    const char* p_mod  = "shale_fs_opsd_tmp.sil";
    const char* p_in   = "shale_fs_opsd_in.tsv";
    const char* p_out  = "shale_fs_opsd_out.tsv";
    int e2e_ok = 0;
    FILE* fc = fopen(p_corp, "wb");
    if (fc) {
        const char* txt = "User: solve x\nAssistant: alpha beta gamma delta\n";
        for (int r = 0; r < 16; r++) fwrite(txt, 1, strlen(txt), fc);
        fclose(fc);
    }
    SilBpe* bpe = bpe_train(p_corp, 280, 4096);
    SilConfig cc = {0};
    cc.vocab_size = bpe ? bpe->vocab_size : 280; cc.d_model = 32; cc.n_layers = 1;
    cc.n_heads = 2; cc.n_kv_heads = 1; cc.head_dim = 16; cc.d_ff = 64;
    cc.max_seq_len = 128; cc.rope_theta = 10000.0f; cc.rms_eps = 1e-5f;
    cc.quant_type = SIL_QUANT_FP32; cc.tied_embeddings = 1;
    SilModel* mm = bpe ? sil_model_create_synthetic(&cc, 707u) : NULL;
    if (bpe && mm && bpe_save(bpe, p_bpe) == 0 && sil_model_save(mm, p_mod) == 0) {
        FILE* fi = fopen(p_in, "wb");
        if (fi) {
            fprintf(fi, "1.0\tUser: solve x\\nAssistant: \tUser: solve x [hint: alpha]\\nAssistant: \talpha beta gamma\n");
            fclose(fi);
        }
        if (eval_score_fs_opsd_tsv(p_mod, p_bpe, p_in, p_out, "scalar", 1, 128, SIL_KV_FP32,
                                   0.55f, 0.12f, 2.0f, 0.25f, 1.0f) == 0 &&
            eval_score_fs_opsd_tsv(p_mod, p_bpe, p_in, p_out, "scalar", 1, 128, SIL_KV_FP32,
                                   0.0f, 0.0f, 2.0f, 0.25f, 1.0f) == 0) {
            int32_t *gi = NULL, *gt = NULL; float *ga = NULL, *gta = NULL; size_t gn = 0;
            if (load_grpo_dataset(bpe, p_out, 64, &gi, &gt, &ga, &gta, &gn) == 0 && gn >= 1u) {
                int nonzero = 0;
                for (int32_t k = 0; k < 64; k++) {
                    if (gt[k] >= 0 && isfinite(gta[k]) && fabsf(gta[k]) > 1e-6f) nonzero++;
                }
                e2e_ok = (nonzero >= 2);
            }
            free(gi); free(gt); free(ga); free(gta);
        }
    }
    remove(p_corp); remove(p_bpe); remove(p_mod); remove(p_in); remove(p_out);
    if (mm) sil_model_free(mm);
    if (bpe) bpe_free(bpe);
    printf("  [%s] end-to-end --score-fs-opsd + 4-col GRPO loader\n", e2e_ok ? "PASS" : "FAIL");
    if (!e2e_ok) fail = 1;
    printf("[SELF-TEST-FS-OPSD] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

int cli_cmd_self_test_crosslink(void) {
    printf("[SELF-TEST-CROSSLINK] Running Skydive Duo CrossLink (arXiv:2612.27098) bridge checks...\n");
    int fail = sil_crosslink_run_ablation_test(1);
    printf("[SELF-TEST-CROSSLINK] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

int cli_cmd_self_test_rag_hybrid(void) {
    printf("[SELF-TEST-RAG-HYBRID] Running SILRAG v2 Binary/Int8 + RRF checks...\n");
    const char* corpus =
        "[Wiki | Paraphrase Entry] Apollo seventeen landed Eugene Cernan in December nineteen seventy two.\n\n"
        "[Wiki | Distractor Alpha] Quantum chromodynamics describes gluon confinement inside hadrons.\n\n"
        "[Wiki | Distractor Beta] Bicycles use chainrings, derailleurs, and rim or disc brake calipers.\n\n"
        "[Wiki | Distractor Gamma] Citrus trees produce ascorbic acid and flourish in subtropical climates.\n";
    const int dim = 256;
    const char* p_v1 = "shale_rag_test_v1.silrag";
    const char* p_v2 = "shale_rag_test_v2.silrag";
    SilRagIndex* mem = sil_rag_load_buffer(corpus, strlen(corpus));
    if (!mem || sil_rag_doc_count(mem) != 4) {
        printf("  [FAIL] load_buffer doc_count\n");
        sil_rag_free(mem);
        return 1;
    }
    float doc_vecs[4 * 256];
    float q_vec[256];
    for (int d = 0; d < 4; d++) {
        for (int i = 0; i < dim; i++) {
            float s = sinf((float)(d * 31 + i * 7 + 1) * 0.13f);
            doc_vecs[d * dim + i] = s;
        }
    }
    /* Query shares ZERO lexical tokens with doc 0, but closely aligns with doc 0's embedding */
    for (int i = 0; i < dim; i++) {
        q_vec[i] = doc_vecs[i] + 0.05f * cosf((float)(i * 11) * 0.21f);
    }
    int fail = 0;
    if (sil_rag_save(mem, p_v1) != 0) fail = 1;
    if (sil_rag_save_v2(mem, p_v2, doc_vecs, dim, 1, 60u) != 0) fail = 1;
    sil_rag_free(mem);

    const char* q = "lunar astronaut final visit";
    char buf_bm[1024], buf_hy[1024], buf_v1[1024];
    SilRagIndex* r1 = sil_rag_load(p_v1);
    SilRagIndex* r2 = sil_rag_load(p_v2);
    if (!r1 || !r2) {
        printf("  [FAIL] reload v1/v2\n");
        fail = 1;
    } else {
        int n_bm = sil_rag_query(r2, q, 2, buf_bm, sizeof(buf_bm));
        int n_hy = sil_rag_query_hybrid(r2, q, q_vec, dim, 2, buf_hy, sizeof(buf_hy));
        int n_fb = sil_rag_query_hybrid(r1, q, q_vec, dim, 2, buf_v1, sizeof(buf_v1));
        int ok_bm = (n_bm == 0);
        int ok_hy = (n_hy >= 1 && strstr(buf_hy, "Paraphrase Entry") != NULL);
        int ok_fb = (n_fb == 0);
        printf("  [%s] BM25-only misses zero-overlap paraphrase (hits=%d)\n", ok_bm ? "PASS" : "FAIL", n_bm);
        printf("  [%s] SILRAG v2 hybrid retrieves paraphrase at rank #1 (hits=%d)\n", ok_hy ? "PASS" : "FAIL", n_hy);
        printf("  [%s] SILRAG v1 fallback stays backward-compatible (hits=%d)\n", ok_fb ? "PASS" : "FAIL", n_fb);
        if (!ok_bm || !ok_hy || !ok_fb) fail = 1;
    }
    sil_rag_free(r1);
    sil_rag_free(r2);
    remove(p_v1);
    remove(p_v2);
    printf("[SELF-TEST-RAG-HYBRID] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
    return fail;
}

int cli_cmd_score_fs_opsd(int argc, char** argv) {
    const char* backend = "avx2_vnni";
    int threads = 8, ctx_override = 0;
    SilKvType kv_type = SIL_KV_FP32;
    float tau = 0.0f, sharp = 0.0f, clip = 2.0f, blend = 0.25f, unpriv_scale = 1.0f;
    for (int i = 6; i < argc; i++) {
        if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--kv") == 0 && i + 1 < argc) kv_type = parse_kv_type(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_override = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tau") == 0 && i + 1 < argc) tau = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--sharp") == 0 && i + 1 < argc) sharp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--clip") == 0 && i + 1 < argc) clip = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--blend") == 0 && i + 1 < argc) blend = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--unpriv-scale") == 0 && i + 1 < argc) unpriv_scale = (float)atof(argv[++i]);
    }
    return eval_score_fs_opsd_tsv(argv[2], argv[3], argv[4], argv[5], backend, threads,
                                  ctx_override, kv_type, tau, sharp, clip, blend, unpriv_scale);
}

int cli_cmd_self_test_rag_embed(void) {
    int rc = sil_emb_run_self_test();
    return (sil_emb_train_self_test() != 0) ? 1 : rc;
}

int cli_cmd_build_rag_v2(int argc, char** argv) {
    int threads = 8, out_dim = 0, store_int8 = 1, build_ivf = 0, use_gpu = 0;
    for (int i = 6; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) out_dim = atoi(argv[++i]);
        else if (strcmp(argv[i], "--binary-only") == 0) store_int8 = 0;
        else if (strcmp(argv[i], "--ivf") == 0) build_ivf = 1;
        else if (strcmp(argv[i], "--gpu") == 0) use_gpu = 1;
    }
    return use_gpu
        ? vk_emb_build_rag_v2(argv[2], argv[3], argv[4], argv[5], threads, out_dim, store_int8, build_ivf, "build/spv")
        : sil_rag_build_v2_mt_ex(argv[2], argv[3], argv[4], argv[5], threads, out_dim, store_int8, build_ivf);
}

int cli_cmd_quantize_embedder(const char* in_path, const char* out_path) {
    SilEmbModel* m = sil_emb_load(in_path);
    if (!m) { fprintf(stderr, "[EMB-Q8] Failed to load %s\n", in_path); return 1; }
    int rc = sil_emb_quantize_save_q8(m, out_path);
    sil_emb_free(m);
    if (rc != 0) { fprintf(stderr, "[EMB-Q8] Failed to write %s\n", out_path); return 1; }
    printf("[EMB-Q8] Quantized %s -> %s (per-row int8 + streaming tok_emb)\n", in_path, out_path);
    return 0;
}

int cli_cmd_rag_query_tsv(int argc, char** argv) {
    int rag_k = 3;
    const char *emb = NULL, *bpe = NULL;
    for (int i = 5; i < argc; i++) {
        if (strcmp(argv[i], "--rag-k") == 0 && i + 1 < argc) { rag_k = atoi(argv[++i]); if (rag_k < 1) rag_k = 1; }
        else if (strcmp(argv[i], "--rag-embed") == 0 && i + 1 < argc) emb = argv[++i];
        else if (strcmp(argv[i], "--bpe") == 0 && i + 1 < argc) bpe = argv[++i];
    }
    return sil_rag_query_tsv_hybrid(argv[2], argv[3], argv[4], rag_k, emb, bpe) == 0 ? 0 : 1;
}

int cli_cmd_tokenize_pairs(int argc, char** argv) {
    uint32_t max_seq = 128u, val_count = 1000u;
    int lowercase = 0, threads = 8;
    const char* mine_rag = NULL;
    for (int i = 6; i < argc; i++) {
        if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--val-count") == 0 && i + 1 < argc) val_count = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--lowercase") == 0) lowercase = 1;
        else if (strcmp(argv[i], "--rag") == 0 && i + 1 < argc) mine_rag = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
    }
    return sil_emb_tokenize_pairs_jsonl(argv[2], argv[3], argv[4], argv[5], max_seq, val_count,
                                        lowercase, mine_rag, threads);
}

int cli_cmd_train_embedder(int argc, char** argv) {
    SilEmbTrainCfg cfg = { 4, 256, 4, 768, 64, 32, 2000, 200, 8, 3e-4f, 0.01f, 0.05f, 0.5f, 0.1f, 2026u, NULL, 0 };
    int use_gpu = 0;
    for (int i = 5; i < argc; i++) {
        if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) cfg.n_layers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--d-model") == 0 && i + 1 < argc) cfg.d_model = atoi(argv[++i]);
        else if (strcmp(argv[i], "--heads") == 0 && i + 1 < argc) cfg.n_heads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--d-ff") == 0 && i + 1 < argc) cfg.d_ff = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) cfg.max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) cfg.batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) cfg.n_iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) cfg.lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--wd") == 0 && i + 1 < argc) cfg.wd = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) cfg.temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--mat-w") == 0 && i + 1 < argc) cfg.mat_w = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--bin-w") == 0 && i + 1 < argc) cfg.bin_w = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--eval-every") == 0 && i + 1 < argc) cfg.eval_every = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) cfg.n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg.seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) cfg.resume_path = argv[++i];
        else if (strcmp(argv[i], "--lowercase") == 0) cfg.lowercase = 1;
        else if (strcmp(argv[i], "--gpu") == 0) use_gpu = 1;
    }
    if (use_gpu) {
#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
        return vk_emb_train_run(argv[2], argv[3], argv[4], &cfg, "build/spv");
#else
        fprintf(stderr, "[VK-EMB] --gpu requires a Windows Vulkan WMMA build.\n");
        return 1;
#endif
    }
    return sil_emb_train_run(argv[2], argv[3], argv[4], &cfg);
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
    long long fsz = -1;
    FILE* ff = fopen(out_path, "rb");
    if (ff) {
#if defined(_WIN32)
        _fseeki64(ff, 0LL, SEEK_END); fsz = (long long)_ftelli64(ff);
#else
        fseeko(ff, 0, SEEK_END); fsz = (long long)ftello(ff);
#endif
        fclose(ff);
    }
    printf("[RAG] Built %s | docs=%d | bytes=%lld (%.2f MB) | build=%.3fs save=%.3fs\n",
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
