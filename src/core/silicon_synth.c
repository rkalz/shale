#include "core/silicon_format_internal.h"

SilModel* sil_model_quantize_opts(const SilModel* src, int32_t target_quant, int head_mode) {
    if (src->cfg.quant_type != SIL_QUANT_FP32) {
        fprintf(stderr, "[SIL] Source model must be FP32 to quantize!\n");
        return NULL;
    }
    SilConfig cfg = src->cfg;
    cfg.quant_type = target_quant;
    cfg.arch_flags &= ~(SIL_FLAG_FP32_HEAD | SIL_FLAG_FP16_HEAD);
    if (head_mode == 1) cfg.arch_flags |= SIL_FLAG_FP32_HEAD;
    else if (head_mode == 2) cfg.arch_flags |= SIL_FLAG_FP16_HEAD;
    SilModel* dst = (SilModel*)calloc(1, sizeof(SilModel));
    if (!dst) return NULL;
    dst->cfg = cfg;
    dst->moe = src->moe;
    size_t emb_elems = (size_t)cfg.vocab_size * cfg.d_model;
    dst->token_emb = (float*)sil_alloc_aligned(emb_elems * sizeof(float));
    dst->rms_final = (float*)sil_alloc_aligned((size_t)cfg.d_model * sizeof(float));
    if (!dst->token_emb || !dst->rms_final) { sil_model_free(dst); return NULL; }
    memcpy(dst->token_emb, src->token_emb, emb_elems * sizeof(float));
    memcpy(dst->rms_final, src->rms_final, (size_t)cfg.d_model * sizeof(float));
    if (cfg.arch_flags & SIL_FLAG_ATTNRES) {
        dst->attnres_final = (float*)sil_alloc_aligned((size_t)cfg.d_model * sizeof(float));
        if (!dst->attnres_final) { sil_model_free(dst); return NULL; }
        memcpy(dst->attnres_final, src->attnres_final, (size_t)cfg.d_model * sizeof(float));
    }
    sil_quantize_matrix(src->lm_head.f32, src->lm_head.rows, src->lm_head.cols,
                        sil_lm_head_quant(&cfg), &dst->lm_head);
    if (!sil_matrix_is_valid(&dst->lm_head)) { sil_model_free(dst); return NULL; }
    dst->layers = (SilLayer*)calloc((size_t)cfg.n_layers, sizeof(SilLayer));
    if (!dst->layers) { sil_model_free(dst); return NULL; }
    for (int32_t l = 0; l < cfg.n_layers; l++) {
        const SilLayer* sL = &src->layers[l];
        SilLayer* dL = &dst->layers[l];
        dL->is_moe = sL->is_moe;
        dL->rms_att = (float*)sil_alloc_aligned((size_t)cfg.d_model * sizeof(float));
        dL->rms_ffn = (float*)sil_alloc_aligned((size_t)cfg.d_model * sizeof(float));
        if (!dL->rms_att || !dL->rms_ffn) { sil_model_free(dst); return NULL; }
        memcpy(dL->rms_att, sL->rms_att, (size_t)cfg.d_model * sizeof(float));
        memcpy(dL->rms_ffn, sL->rms_ffn, (size_t)cfg.d_model * sizeof(float));
        if (cfg.use_subln) {
            int32_t qdim = cfg.n_heads * cfg.head_dim;
            dL->rms_sub_att = (float*)sil_alloc_aligned((size_t)qdim * sizeof(float));
            if (!dL->rms_sub_att) { sil_model_free(dst); return NULL; }
            memcpy(dL->rms_sub_att, sL->rms_sub_att, (size_t)qdim * sizeof(float));
            if (sL->rms_sub_ffn && sL->w1.rows > 0) {
                dL->rms_sub_ffn = (float*)sil_alloc_aligned((size_t)sL->w1.rows * sizeof(float));
                if (!dL->rms_sub_ffn) { sil_model_free(dst); return NULL; }
                memcpy(dL->rms_sub_ffn, sL->rms_sub_ffn, (size_t)sL->w1.rows * sizeof(float));
            }
        }
        if (cfg.arch_flags & SIL_FLAG_ATTNRES) {
            dL->attnres_att = (float*)sil_alloc_aligned((size_t)cfg.d_model * sizeof(float));
            dL->attnres_ffn = (float*)sil_alloc_aligned((size_t)cfg.d_model * sizeof(float));
            if (!dL->attnres_att || !dL->attnres_ffn) { sil_model_free(dst); return NULL; }
            memcpy(dL->attnres_att, sL->attnres_att, (size_t)cfg.d_model * sizeof(float));
            memcpy(dL->attnres_ffn, sL->attnres_ffn, (size_t)cfg.d_model * sizeof(float));
        }
        sil_quantize_matrix(sL->wq.f32, sL->wq.rows, sL->wq.cols, target_quant, &dL->wq);
        sil_quantize_matrix(sL->wk.f32, sL->wk.rows, sL->wk.cols, target_quant, &dL->wk);
        sil_quantize_matrix(sL->wv.f32, sL->wv.rows, sL->wv.cols, target_quant, &dL->wv);
        sil_quantize_matrix(sL->wo.f32, sL->wo.rows, sL->wo.cols, target_quant, &dL->wo);
        if (!sil_matrix_is_valid(&dL->wq) || !sil_matrix_is_valid(&dL->wk) ||
            !sil_matrix_is_valid(&dL->wv) || !sil_matrix_is_valid(&dL->wo)) {
            sil_model_free(dst); return NULL;
        }
        if (sL->w1.rows > 0) {
            sil_quantize_matrix(sL->w1.f32, sL->w1.rows, sL->w1.cols, target_quant, &dL->w1);
            sil_quantize_matrix(sL->w3.f32, sL->w3.rows, sL->w3.cols, target_quant, &dL->w3);
            sil_quantize_matrix(sL->w2.f32, sL->w2.rows, sL->w2.cols, target_quant, &dL->w2);
            if (!sil_matrix_is_valid(&dL->w1) || !sil_matrix_is_valid(&dL->w3) || !sil_matrix_is_valid(&dL->w2)) {
                sil_model_free(dst); return NULL;
            }
        }
        if (sL->is_moe) {
            int32_t E = src->moe.n_experts;
            dL->router_w = (float*)sil_alloc_aligned((size_t)E * (size_t)cfg.d_model * sizeof(float));
            dL->router_bias = (float*)sil_alloc_aligned((size_t)E * sizeof(float));
            dL->exp_w1 = (SilMatrix*)calloc((size_t)E, sizeof(SilMatrix));
            dL->exp_w3 = (SilMatrix*)calloc((size_t)E, sizeof(SilMatrix));
            dL->exp_w2 = (SilMatrix*)calloc((size_t)E, sizeof(SilMatrix));
            if (!dL->router_w || !dL->router_bias || !dL->exp_w1 || !dL->exp_w3 || !dL->exp_w2) {
                sil_model_free(dst); return NULL;
            }
            memcpy(dL->router_w, sL->router_w, (size_t)E * (size_t)cfg.d_model * sizeof(float));
            memcpy(dL->router_bias, sL->router_bias, (size_t)E * sizeof(float));
            for (int32_t e = 0; e < E; e++) {
                sil_quantize_matrix(sL->exp_w1[e].f32, sL->exp_w1[e].rows, sL->exp_w1[e].cols, target_quant, &dL->exp_w1[e]);
                sil_quantize_matrix(sL->exp_w3[e].f32, sL->exp_w3[e].rows, sL->exp_w3[e].cols, target_quant, &dL->exp_w3[e]);
                sil_quantize_matrix(sL->exp_w2[e].f32, sL->exp_w2[e].rows, sL->exp_w2[e].cols, target_quant, &dL->exp_w2[e]);
                if (!sil_matrix_is_valid(&dL->exp_w1[e]) || !sil_matrix_is_valid(&dL->exp_w3[e]) ||
                    !sil_matrix_is_valid(&dL->exp_w2[e])) {
                    sil_model_free(dst); return NULL;
                }
            }
        }
    }
    return dst;
}

SilModel* sil_model_quantize(const SilModel* src, int32_t target_quant) {
    if (!src) return NULL;
    int head_mode = 0;
    if (src->cfg.arch_flags & SIL_FLAG_FP16_HEAD) head_mode = 2;
    else if (src->cfg.arch_flags & SIL_FLAG_FP32_HEAD) head_mode = 1;
    return sil_model_quantize_opts(src, target_quant, head_mode);
}

static float xorshift_f(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return ((float)(x & 0xFFFFFFu) / (float)0x800000u) - 1.0f;
}

static void fill_rand_f32(float* dst, size_t n, float scale, uint32_t* seed) {
    for (size_t i = 0; i < n; i++) dst[i] = xorshift_f(seed) * scale;
}

SilModel* sil_model_create_synthetic_moe(const SilConfig* cfg, const SilMoeConfig* moe, uint32_t seed) {
    SilConfig fcfg = *cfg;
    fcfg.quant_type = SIL_QUANT_FP32;
    if (moe) fcfg.arch_flags |= SIL_FLAG_MOE;
    SilModel* fp32 = sil_model_create_moe(&fcfg, moe);
    if (!fp32) return NULL;
    uint32_t s = seed ? seed : 1337u;
    fill_rand_f32(fp32->token_emb, (size_t)cfg->vocab_size * cfg->d_model, 0.04f, &s);
    memcpy(fp32->lm_head.f32, fp32->token_emb, (size_t)cfg->vocab_size * cfg->d_model * sizeof(float));
    for (int32_t i = 0; i < cfg->d_model; i++) fp32->rms_final[i] = 1.0f;
    float sc = 1.0f / sqrtf((float)cfg->d_model);
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        SilLayer* L = &fp32->layers[l];
        for (int32_t i = 0; i < cfg->d_model; i++) { L->rms_att[i] = 1.0f; L->rms_ffn[i] = 1.0f; }
        fill_rand_f32(L->wq.f32, (size_t)L->wq.rows * L->wq.cols, sc, &s);
        fill_rand_f32(L->wk.f32, (size_t)L->wk.rows * L->wk.cols, sc, &s);
        fill_rand_f32(L->wv.f32, (size_t)L->wv.rows * L->wv.cols, sc, &s);
        fill_rand_f32(L->wo.f32, (size_t)L->wo.rows * L->wo.cols, sc * 0.5f, &s);
        if (L->w1.rows > 0) {
            fill_rand_f32(L->w1.f32, (size_t)L->w1.rows * L->w1.cols, sc, &s);
            fill_rand_f32(L->w3.f32, (size_t)L->w3.rows * L->w3.cols, sc, &s);
            fill_rand_f32(L->w2.f32, (size_t)L->w2.rows * L->w2.cols, 1.0f / sqrtf((float)L->w1.rows) * 0.5f, &s);
        }
        if (L->is_moe && moe) {
            fill_rand_f32(L->router_w, (size_t)moe->n_experts * (size_t)cfg->d_model, sc, &s);
            fill_rand_f32(L->router_bias, (size_t)moe->n_experts, 0.1f, &s);
            float sce = 1.0f / sqrtf((float)moe->d_ff_expert) * 0.5f;
            for (int32_t e = 0; e < moe->n_experts; e++) {
                fill_rand_f32(L->exp_w1[e].f32, (size_t)L->exp_w1[e].rows * L->exp_w1[e].cols, sc, &s);
                fill_rand_f32(L->exp_w3[e].f32, (size_t)L->exp_w3[e].rows * L->exp_w3[e].cols, sc, &s);
                fill_rand_f32(L->exp_w2[e].f32, (size_t)L->exp_w2[e].rows * L->exp_w2[e].cols, sce, &s);
            }
        }
    }
    if (cfg->quant_type == SIL_QUANT_FP32) return fp32;
    int head_mode = 0;
    if (cfg->arch_flags & SIL_FLAG_FP16_HEAD) head_mode = 2;
    else if (cfg->arch_flags & SIL_FLAG_FP32_HEAD) head_mode = 1;
    SilModel* qm = sil_model_quantize_opts(fp32, cfg->quant_type, head_mode);
    sil_model_free(fp32);
    return qm;
}

SilModel* sil_model_create_synthetic(const SilConfig* cfg, uint32_t seed) {
    return sil_model_create_synthetic_moe(cfg, NULL, seed);
}

static uint32_t xs32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static void fill_direct_quant_mat(SilMatrix* mat, float scale_f32, uint32_t* rng) {
    if (!mat || mat->quant_type == SIL_QUANT_FP32) return;
    if (mat->quant_type == SIL_QUANT_T158) {
        for (size_t i = 0; i < mat->q_bytes; i++) {
            mat->qs[i] = (uint8_t)(xs32(rng) % 243u);
        }
        uint16_t hs = sil_fp32_to_fp16(scale_f32);
        for (size_t i = 0; i < mat->s_count; i++) mat->scales[i] = hs;
    } else if (mat->quant_type == SIL_QUANT_Q4_0) {
        size_t i = 0;
        for (; i + 3u < mat->q_bytes; i += 4u) {
            uint32_t v = xs32(rng);
            memcpy(mat->qs + i, &v, sizeof(uint32_t));
        }
        for (; i < mat->q_bytes; i++) mat->qs[i] = (uint8_t)(xs32(rng) & 0xFFu);
        uint16_t hs = sil_fp32_to_fp16(scale_f32 / 7.0f);
        for (size_t k = 0; k < mat->s_count; k++) mat->scales[k] = hs;
    }
}

static void fill_synth_layer(SilModel* m, int32_t l, uint32_t base_seed, float sc, float w2_sc) {
    SilLayer* L = &m->layers[l];
    uint32_t ls = base_seed ^ (0x9E3779B9u * (uint32_t)(l + 1));
    if (!ls) ls = 1u;
    for (int32_t i = 0; i < m->cfg.d_model; i++) { L->rms_att[i] = 1.0f; L->rms_ffn[i] = 1.0f; }
    fill_direct_quant_mat(&L->wq, sc, &ls);
    fill_direct_quant_mat(&L->wk, sc, &ls);
    fill_direct_quant_mat(&L->wv, sc, &ls);
    fill_direct_quant_mat(&L->wo, sc * 0.5f, &ls);
    fill_direct_quant_mat(&L->w1, sc, &ls);
    fill_direct_quant_mat(&L->w3, sc, &ls);
    fill_direct_quant_mat(&L->w2, w2_sc, &ls);
}

#if !defined(SIL_SINGLE_THREAD)
typedef struct {
    SilModel* m;
    uint32_t  base_seed;
    float     sc;
    float     w2_sc;
    int       tid;
    int       nthreads;
} SynthLayerTask;

static SilThreadRet SIL_THREAD_CALL synth_layer_worker(void* arg) {
    SynthLayerTask* task = (SynthLayerTask*)arg;
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_BEGIN();
#endif
    for (int32_t l = task->tid; l < task->m->cfg.n_layers; l += task->nthreads) {
        fill_synth_layer(task->m, l, task->base_seed, task->sc, task->w2_sc);
    }
#if SIL_HAVE_JAGUAR
    SIL_JAGUAR_TIME_END(task->tid);
#endif
    return (SilThreadRet)0;
}
#endif

SilModel* sil_model_create_synthetic_direct(const SilConfig* cfg, uint32_t seed) {
    if (!cfg || cfg->quant_type == SIL_QUANT_FP32) return sil_model_create_synthetic(cfg, seed);
    SilModel* m = sil_model_create(cfg);
    if (!m) return NULL;
    uint32_t s = seed ? seed : 1337u;
    fill_rand_f32(m->token_emb, (size_t)cfg->vocab_size * cfg->d_model, 0.04f, &s);
    for (int32_t i = 0; i < cfg->d_model; i++) m->rms_final[i] = 1.0f;
    fill_direct_quant_mat(&m->lm_head, 0.04f, &s);
    float sc = 1.0f / sqrtf((float)cfg->d_model);
    float w2_sc = 0.5f / sqrtf((float)cfg->d_ff);
#if !defined(SIL_SINGLE_THREAD)
    if (cfg->n_layers >= 4) {
        int nthreads = SIL_HAVE_JAGUAR ? 6 : 4;
        if (nthreads > cfg->n_layers) nthreads = cfg->n_layers;
        SynthLayerTask tasks[6];
        SilThread threads[6];
        for (int t = 0; t < nthreads; t++) {
            tasks[t].m = m;
            tasks[t].base_seed = s;
            tasks[t].sc = sc;
            tasks[t].w2_sc = w2_sc;
            tasks[t].tid = t;
            tasks[t].nthreads = nthreads;
            if (t > 0) threads[t] = sil_thread_create(synth_layer_worker, &tasks[t]);
        }
        synth_layer_worker(&tasks[0]);
        for (int t = 1; t < nthreads; t++) sil_thread_join(threads[t]);
        return m;
    }
#endif
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        fill_synth_layer(m, l, s, sc, w2_sc);
    }
    return m;
}

