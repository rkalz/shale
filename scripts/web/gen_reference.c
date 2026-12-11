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

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <out_dir>\n", argv[0]); return 2; }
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
