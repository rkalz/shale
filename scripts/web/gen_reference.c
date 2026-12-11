/* Generates synthetic .sil fixtures plus reference logits from the portable scalar
 * backend, used to verify the WebAssembly / WebGPU / hybrid engines.
 *
 *   gen_reference <out_dir>
 *
 * For each case writes <name>.sil and <name>.ref.json:
 *   { "tokens": [...], "argmax": [...], "logits": [[...], ...] }
 * where logits[i] are the logits after feeding tokens[0..i] (greedy next-token
 * prediction at every position, KV cache carried across positions).
 */
#include "backends/cpu/cpu_scalar.h"
#include "core/silicon_format.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    const char* name;
    int32_t quant;
    uint32_t flags;
    int32_t subln;
    int32_t layers;
    int32_t d_model, heads, kv_heads, head_dim, d_ff;
} Case;

static const Case kCases[] = {
    { "fp32",        SIL_QUANT_FP32, 0, 0, 3, 64, 4, 2, 16, 128 },
    { "q4",          SIL_QUANT_Q4_0, 0, 0, 3, 64, 4, 2, 16, 128 },
    { "t158",        SIL_QUANT_T158, 0, 0, 3, 64, 4, 2, 16, 128 },
    { "t158_subln",  SIL_QUANT_T158, SIL_FLAG_QKNORM | SIL_FLAG_VRES | SIL_FLAG_SOFTCAP, 1, 4, 64, 4, 2, 16, 128 },
    { "q4_silu",     SIL_QUANT_Q4_0, SIL_FLAG_SILU, 0, 2, 96, 6, 2, 16, 192 },
    { "t158_odd",    SIL_QUANT_T158, 0, 0, 2, 96, 3, 1, 32, 160 },
};

/* gen_reference --model <model.sil> <out.ref.json> [n_tokens=16]
 * Reference logits from the scalar backend for a real model (used by the web bench's verify step). */
static int ref_for_model(const char* model_path, const char* out_path, int n) {
    SilModel* m = sil_model_load(model_path);
    if (!m) { fprintf(stderr, "cannot load %s\n", model_path); return 1; }
    const SilConfig* c = &m->cfg;
    if (n > c->max_seq_len) n = c->max_seq_len;
    SilScalarState* st = cpu_scalar_create_kv(m, 1, 0, SIL_KV_FP32);
    float* logits = (float*)sil_alloc_aligned((size_t)c->vocab_size * sizeof(float));
    FILE* f = fopen(out_path, "w");
    if (!f || !st || !logits) { fprintf(stderr, "setup failed\n"); return 1; }
    int32_t* toks = (int32_t*)sil_alloc_aligned((size_t)n * sizeof(int32_t));
    int32_t* am = (int32_t*)sil_alloc_aligned((size_t)n * sizeof(int32_t));
    float* all = (float*)sil_alloc_aligned((size_t)n * c->vocab_size * sizeof(float));
    for (int i = 0; i < n; i++) {
        toks[i] = 1 + (int32_t)(((uint32_t)i * 977u + 13u) % (uint32_t)(c->vocab_size - 1));
        am[i] = cpu_scalar_forward_token(st, toks[i], i, logits);
        memcpy(all + (size_t)i * c->vocab_size, logits, (size_t)c->vocab_size * sizeof(float));
    }
    fprintf(f, "{\"tokens\":[");
    for (int i = 0; i < n; i++) fprintf(f, "%s%d", i ? "," : "", toks[i]);
    fprintf(f, "],\"argmax\":[");
    for (int i = 0; i < n; i++) fprintf(f, "%s%d", i ? "," : "", am[i]);
    fprintf(f, "],\"logits\":[");
    for (int i = 0; i < n; i++) {
        fprintf(f, "%s[", i ? "," : "");
        for (int j = 0; j < c->vocab_size; j++) fprintf(f, "%s%.9g", j ? "," : "", all[(size_t)i * c->vocab_size + j]);
        fprintf(f, "]");
    }
    fprintf(f, "]}\n");
    fclose(f);
    printf("wrote %s (%d tokens, vocab %d)\n", out_path, n, c->vocab_size);
    sil_free_aligned(all);
    sil_free_aligned(am);
    sil_free_aligned(toks);
    sil_free_aligned(logits);
    cpu_scalar_free(st);
    sil_model_free(m);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 4 && strcmp(argv[1], "--model") == 0) return ref_for_model(argv[2], argv[3], argc >= 5 ? atoi(argv[4]) : 16);
    if (argc < 2) { fprintf(stderr, "usage: %s <out_dir> | --model <m.sil> <out.json> [n]\n", argv[0]); return 2; }
    const int32_t tokens[] = { 3, 17, 42, 7, 200, 5, 99, 1, 64, 128, 250, 9 };
    const int n_tok = (int)(sizeof(tokens) / sizeof(tokens[0]));
    for (size_t ci = 0; ci < sizeof(kCases) / sizeof(kCases[0]); ci++) {
        const Case* k = &kCases[ci];
        SilConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.magic = SIL_MAGIC; cfg.version = SIL_VERSION;
        cfg.vocab_size = 256; cfg.d_model = k->d_model; cfg.n_layers = k->layers;
        cfg.n_heads = k->heads; cfg.n_kv_heads = k->kv_heads; cfg.head_dim = k->head_dim;
        cfg.d_ff = k->d_ff; cfg.max_seq_len = 32;
        cfg.rope_theta = 10000.0f; cfg.rms_eps = 1e-5f;
        cfg.quant_type = k->quant; cfg.use_subln = k->subln; cfg.arch_flags = k->flags;
        SilModel* m = sil_model_create_synthetic(&cfg, 1234u + (uint32_t)ci);
        if (!m) { fprintf(stderr, "model create failed: %s\n", k->name); return 1; }
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s.sil", argv[1], k->name);
        if (sil_model_save(m, path) != 0) { fprintf(stderr, "save failed: %s\n", path); return 1; }

        SilScalarState* st = cpu_scalar_create_kv(m, 1, 0, SIL_KV_FP32);
        float* logits = (float*)sil_alloc_aligned((size_t)cfg.vocab_size * sizeof(float));
        snprintf(path, sizeof(path), "%s/%s.ref.json", argv[1], k->name);
        FILE* f = fopen(path, "w");
        if (!f) { fprintf(stderr, "open failed: %s\n", path); return 1; }
        fprintf(f, "{\"tokens\":[");
        for (int i = 0; i < n_tok; i++) fprintf(f, "%s%d", i ? "," : "", tokens[i]);
        fprintf(f, "],\"argmax\":[");
        static float all[12][256];
        int32_t am[12];
        for (int i = 0; i < n_tok; i++) {
            am[i] = cpu_scalar_forward_token(st, tokens[i], i, logits);
            memcpy(all[i], logits, (size_t)cfg.vocab_size * sizeof(float));
            fprintf(f, "%s%d", i ? "," : "", am[i]);
        }
        fprintf(f, "],\"logits\":[");
        for (int i = 0; i < n_tok; i++) {
            fprintf(f, "%s[", i ? "," : "");
            for (int j = 0; j < cfg.vocab_size; j++) fprintf(f, "%s%.9g", j ? "," : "", all[i][j]);
            fprintf(f, "]");
        }
        fprintf(f, "]}\n");
        fclose(f);
        printf("wrote %s (%s)\n", k->name, sil_quant_name(k->quant));
        sil_free_aligned(logits);
        cpu_scalar_free(st);
        sil_model_free(m);
    }
    return 0;
}
