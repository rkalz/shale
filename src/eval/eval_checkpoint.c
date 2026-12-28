#include "eval/eval_internal.h"


static uint32_t moe_split_xorshift(uint32_t* st) {
    uint32_t x = *st;
    if (x == 0u) x = 2463534242u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *st = x;
    return x;
}

static void moe_clone_perturb_f32(SilMatrix* dst, const SilMatrix* src, SilMatrix* src_mut, float noise_scale, uint32_t* rng) {
    size_t n = (size_t)src->rows * (size_t)src->cols;
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)src->f32[i] * (double)src->f32[i];
    float rms = (n > 0) ? (float)sqrt(ss / (double)n) : 1.0f;
    float amp = noise_scale * ((rms > 1e-6f) ? rms : 1.0f);
    for (size_t i = 0; i < n; i++) {
        float u = ((float)(moe_split_xorshift(rng) & 0xFFFFFFu) / (float)0x800000u) - 1.0f;
        float v = src->f32[i];
        float delta = amp * u;
        src_mut->f32[i] = v + delta;
        dst->f32[i] = v - delta;
    }
}

int eval_clone_split_moe(const char* in_model_path, const char* out_model_path,
                         int32_t layer, int32_t src_expert, int32_t dst_expert,
                         float noise_scale, uint32_t seed) {
    SilModel* m = sil_model_load(in_model_path);
    if (!m) {
        fprintf(stderr, "[CLONE-SPLIT] Failed to load %s\n", in_model_path);
        return 1;
    }
    if (!(m->cfg.arch_flags & SIL_FLAG_MOE) || m->cfg.quant_type != SIL_QUANT_FP32) {
        fprintf(stderr, "[CLONE-SPLIT] Requires an FP32 Sparse MoE .sil model.\n");
        sil_model_free(m);
        return 1;
    }
    if (layer < 0 || layer >= m->cfg.n_layers || !m->layers[layer].is_moe) {
        fprintf(stderr, "[CLONE-SPLIT] Layer %d is not a valid MoE layer.\n", layer);
        sil_model_free(m);
        return 1;
    }
    int32_t E = m->moe.n_experts;
    if (src_expert < 0 || src_expert >= E || dst_expert < 0 || dst_expert >= E || src_expert == dst_expert) {
        fprintf(stderr, "[CLONE-SPLIT] Invalid expert indices src=%d dst=%d (E=%d).\n", src_expert, dst_expert, E);
        sil_model_free(m);
        return 1;
    }
    if (noise_scale <= 0.0f) noise_scale = 1e-3f;
    uint32_t rng = seed ? seed : 202613u;
    SilLayer* L = &m->layers[layer];
    moe_clone_perturb_f32(&L->exp_w1[dst_expert], &L->exp_w1[src_expert], &L->exp_w1[src_expert], noise_scale, &rng);
    moe_clone_perturb_f32(&L->exp_w3[dst_expert], &L->exp_w3[src_expert], &L->exp_w3[src_expert], noise_scale, &rng);
    moe_clone_perturb_f32(&L->exp_w2[dst_expert], &L->exp_w2[src_expert], &L->exp_w2[src_expert], noise_scale, &rng);
    int32_t d = m->cfg.d_model;
    memcpy(L->router_w + (size_t)dst_expert * d, L->router_w + (size_t)src_expert * d, (size_t)d * sizeof(float));
    if (L->router_bias) L->router_bias[dst_expert] = L->router_bias[src_expert];

    int rc = sil_model_save(m, out_model_path);
    sil_model_free(m);
    if (rc != 0) {
        fprintf(stderr, "[CLONE-SPLIT] Failed to save %s\n", out_model_path);
        return 1;
    }
    printf("[CLONE-SPLIT] layer=%d src=%d -> dst=%d (noise=%.2e) saved %s\n",
           layer, src_expert, dst_expert, noise_scale, out_model_path);
    return 0;
}

static void avg_accum_f32(double* acc, const float* src, size_t n, double w) {
    for (size_t i = 0; i < n; i++) acc[i] += w * (double)src[i];
}
static void avg_store_f32(float* dst, const double* acc, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = (float)acc[i];
}

int eval_avg_sil(const char* out_model_path, const char* const* in_paths,
                 const double* weights, int n_models) {
    if (!out_model_path || !in_paths || n_models < 1) {
        fprintf(stderr, "[AVG-SIL] Need output path and at least 1 input FP32 .sil model.\n");
        return 1;
    }
    double wsum = 0.0;
    for (int i = 0; i < n_models; i++) wsum += weights ? weights[i] : 1.0;
    if (wsum <= 0.0) {
        fprintf(stderr, "[AVG-SIL] Weights must sum to > 0.\n");
        return 1;
    }
    SilModel* base = sil_model_load(in_paths[0]);
    if (!base || base->cfg.quant_type != SIL_QUANT_FP32) {
        fprintf(stderr, "[AVG-SIL] Failed to load FP32 base model %s\n", in_paths[0]);
        if (base) sil_model_free(base);
        return 1;
    }
    const SilConfig* cfg = &base->cfg;
    int V = cfg->vocab_size, d = cfg->d_model, L = cfg->n_layers;
    int qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    int dff = cfg->d_ff, tied = cfg->tied_embeddings ? 1 : 0;
    int use_ar = (cfg->arch_flags & SIL_FLAG_ATTNRES) != 0u;
    int use_moe = (cfg->arch_flags & SIL_FLAG_MOE) != 0u;
    int E = use_moe ? base->moe.n_experts : 0;
    int dffe = use_moe ? base->moe.d_ff_expert : 0;
    int dffs = use_moe ? base->moe.d_ff_shared : 0;

    /* Allocate FP64 accumulators */
    size_t max_n = (size_t)V * (size_t)d;
    if ((size_t)dff * d > max_n) max_n = (size_t)dff * d;
    if (use_moe && (size_t)dffe * d > max_n) max_n = (size_t)dffe * d;
    if (use_moe && (size_t)dffs * d > max_n) max_n = (size_t)dffs * d;
    double* tmp_acc = (double*)calloc(max_n, sizeof(double));
    if (!tmp_acc) { sil_model_free(base); return 1; }

    /* Accumulate across all models tensor-by-tensor (RAM-light: loads 1 extra model at a time) */
    SilModel* out = use_moe ? sil_model_create_moe(cfg, &base->moe) : sil_model_create(cfg);
    if (!out) { free(tmp_acc); sil_model_free(base); return 1; }
    double w0 = (weights ? weights[0] : 1.0) / wsum;
    #define AVG_TENSOR(dst_ptr, src0_ptr, count) do { \
        for (size_t _i = 0; _i < (count); _i++) (dst_ptr)[_i] = (float)(w0 * (double)(src0_ptr)[_i]); \
    } while (0)
    AVG_TENSOR(out->token_emb, base->token_emb, (size_t)V * d);
    AVG_TENSOR(out->rms_final, base->rms_final, (size_t)d);
    if (use_ar) AVG_TENSOR(out->attnres_final, base->attnres_final, (size_t)d);
    if (!tied) AVG_TENSOR(out->lm_head.f32, base->lm_head.f32, (size_t)V * d);
    for (int l = 0; l < L; l++) {
        const SilLayer* bl = &base->layers[l];
        SilLayer* ol = &out->layers[l];
        AVG_TENSOR(ol->rms_att, bl->rms_att, (size_t)d);
        AVG_TENSOR(ol->rms_ffn, bl->rms_ffn, (size_t)d);
        if (use_ar) { AVG_TENSOR(ol->attnres_att, bl->attnres_att, (size_t)d); AVG_TENSOR(ol->attnres_ffn, bl->attnres_ffn, (size_t)d); }
        AVG_TENSOR(ol->wq.f32, bl->wq.f32, (size_t)qd * d);
        AVG_TENSOR(ol->wk.f32, bl->wk.f32, (size_t)kvd * d);
        AVG_TENSOR(ol->wv.f32, bl->wv.f32, (size_t)kvd * d);
        AVG_TENSOR(ol->wo.f32, bl->wo.f32, (size_t)d * qd);
        if (!ol->is_moe) {
            AVG_TENSOR(ol->w1.f32, bl->w1.f32, (size_t)dff * d);
            AVG_TENSOR(ol->w3.f32, bl->w3.f32, (size_t)dff * d);
            AVG_TENSOR(ol->w2.f32, bl->w2.f32, (size_t)d * dff);
        } else {
            if (dffs > 0) {
                AVG_TENSOR(ol->w1.f32, bl->w1.f32, (size_t)dffs * d);
                AVG_TENSOR(ol->w3.f32, bl->w3.f32, (size_t)dffs * d);
                AVG_TENSOR(ol->w2.f32, bl->w2.f32, (size_t)d * dffs);
            }
            AVG_TENSOR(ol->router_w, bl->router_w, (size_t)E * d);
            AVG_TENSOR(ol->router_bias, bl->router_bias, (size_t)E);
            for (int e = 0; e < E; e++) {
                AVG_TENSOR(ol->exp_w1[e].f32, bl->exp_w1[e].f32, (size_t)dffe * d);
                AVG_TENSOR(ol->exp_w3[e].f32, bl->exp_w3[e].f32, (size_t)dffe * d);
                AVG_TENSOR(ol->exp_w2[e].f32, bl->exp_w2[e].f32, (size_t)d * dffe);
            }
        }
    }
    #undef AVG_TENSOR
    (void)avg_accum_f32; (void)avg_store_f32;
    sil_model_free(base);

    for (int mi = 1; mi < n_models; mi++) {
        SilModel* m = sil_model_load(in_paths[mi]);
        if (!m || m->cfg.quant_type != SIL_QUANT_FP32 ||
            m->cfg.vocab_size != V || m->cfg.d_model != d || m->cfg.n_layers != L ||
            m->cfg.n_heads != out->cfg.n_heads || m->cfg.n_kv_heads != out->cfg.n_kv_heads ||
            m->cfg.head_dim != out->cfg.head_dim || m->cfg.d_ff != dff ||
            (use_moe && memcmp(&m->moe, &out->moe, sizeof(SilMoeConfig)) != 0)) {
            fprintf(stderr, "[AVG-SIL] Shape/quant mismatch loading %s\n", in_paths[mi]);
            if (m) sil_model_free(m);
            free(tmp_acc); sil_model_free(out);
            return 1;
        }
        double wi = (weights ? weights[mi] : 1.0) / wsum;
        #define ADD_TENSOR(dst_ptr, src_ptr, count) do { \
            for (size_t _i = 0; _i < (count); _i++) (dst_ptr)[_i] += (float)(wi * (double)(src_ptr)[_i]); \
        } while (0)
        ADD_TENSOR(out->token_emb, m->token_emb, (size_t)V * d);
        ADD_TENSOR(out->rms_final, m->rms_final, (size_t)d);
        if (use_ar) ADD_TENSOR(out->attnres_final, m->attnres_final, (size_t)d);
        if (!tied) ADD_TENSOR(out->lm_head.f32, m->lm_head.f32, (size_t)V * d);
        for (int l = 0; l < L; l++) {
            const SilLayer* ml = &m->layers[l];
            SilLayer* ol = &out->layers[l];
            ADD_TENSOR(ol->rms_att, ml->rms_att, (size_t)d);
            ADD_TENSOR(ol->rms_ffn, ml->rms_ffn, (size_t)d);
            if (use_ar) { ADD_TENSOR(ol->attnres_att, ml->attnres_att, (size_t)d); ADD_TENSOR(ol->attnres_ffn, ml->attnres_ffn, (size_t)d); }
            ADD_TENSOR(ol->wq.f32, ml->wq.f32, (size_t)qd * d);
            ADD_TENSOR(ol->wk.f32, ml->wk.f32, (size_t)kvd * d);
            ADD_TENSOR(ol->wv.f32, ml->wv.f32, (size_t)kvd * d);
            ADD_TENSOR(ol->wo.f32, ml->wo.f32, (size_t)d * qd);
            if (!ol->is_moe) {
                ADD_TENSOR(ol->w1.f32, ml->w1.f32, (size_t)dff * d);
                ADD_TENSOR(ol->w3.f32, ml->w3.f32, (size_t)dff * d);
                ADD_TENSOR(ol->w2.f32, ml->w2.f32, (size_t)d * dff);
            } else {
                if (dffs > 0) {
                    ADD_TENSOR(ol->w1.f32, ml->w1.f32, (size_t)dffs * d);
                    ADD_TENSOR(ol->w3.f32, ml->w3.f32, (size_t)dffs * d);
                    ADD_TENSOR(ol->w2.f32, ml->w2.f32, (size_t)d * dffs);
                }
                ADD_TENSOR(ol->router_w, ml->router_w, (size_t)E * d);
                ADD_TENSOR(ol->router_bias, ml->router_bias, (size_t)E);
                for (int e = 0; e < E; e++) {
                    ADD_TENSOR(ol->exp_w1[e].f32, ml->exp_w1[e].f32, (size_t)dffe * d);
                    ADD_TENSOR(ol->exp_w3[e].f32, ml->exp_w3[e].f32, (size_t)dffe * d);
                    ADD_TENSOR(ol->exp_w2[e].f32, ml->exp_w2[e].f32, (size_t)d * dffe);
                }
            }
        }
        #undef ADD_TENSOR
        sil_model_free(m);
    }
    if (tied) memcpy(out->lm_head.f32, out->token_emb, (size_t)V * d * sizeof(float));
    free(tmp_acc);
    int rc = sil_model_save(out, out_model_path);
    sil_model_free(out);
    if (rc != 0) {
        fprintf(stderr, "[AVG-SIL] Failed to save %s\n", out_model_path);
        return 1;
    }
    printf("[AVG-SIL] Averaged %d FP32 checkpoints -> %s\n", n_models, out_model_path);
    return 0;
}

static int ties_cmp_f32_asc(const void* a, const void* b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

static void ties_merge_f32(float* dst, const float* anchor, const float* const* br,
                           const double* weights, int nb, size_t n,
                           float density, float scale) {
    float thresh[8] = {0};
    if (density < 0.999f) {
        enum { MAX_SAMP = 4096 };
        float samp[MAX_SAMP];
        size_t stride = (n > MAX_SAMP) ? (n / MAX_SAMP) : 1u;
        for (int k = 0; k < nb; k++) {
            size_t ns = 0u;
            for (size_t i = 0u; i < n && ns < MAX_SAMP; i += stride) {
                samp[ns++] = fabsf(br[k][i] - anchor[i]);
            }
            if (ns > 1u) qsort(samp, ns, sizeof(float), ties_cmp_f32_asc);
            if (ns > 0u) {
                double q = (double)(1.0f - density) * (double)(ns - 1u);
                if (q < 0.0) q = 0.0;
                size_t qi = (size_t)q;
                if (qi >= ns) qi = ns - 1u;
                thresh[k] = samp[qi];
            }
        }
    }
    for (size_t i = 0u; i < n; i++) {
        float a = anchor[i];
        double sign_sum = 0.0;
        float deltas[8];
        int kept[8];
        for (int k = 0; k < nb; k++) {
            float d = br[k][i] - a;
            deltas[k] = d;
            if (fabsf(d) >= thresh[k] && fabsf(d) > 0.0f) {
                kept[k] = 1;
                sign_sum += weights[k] * (double)d;
            } else {
                kept[k] = 0;
            }
        }
        if (sign_sum == 0.0) {
            dst[i] = a;
            continue;
        }
        float sgn = (sign_sum > 0.0) ? 1.0f : -1.0f;
        double m_num = 0.0;
        double m_den = 0.0;
        for (int k = 0; k < nb; k++) {
            if (!kept[k]) continue;
            if ((deltas[k] > 0.0f && sgn > 0.0f) || (deltas[k] < 0.0f && sgn < 0.0f)) {
                m_num += weights[k] * (double)deltas[k];
                m_den += weights[k];
            }
        }
        dst[i] = (m_den > 0.0) ? (a + (float)((double)scale * (m_num / m_den))) : a;
    }
}

int eval_ties_merge_sil(const char* out_model_path, const char* anchor_path,
                        const char* const* branch_paths, const double* weights,
                        int n_branches, float density, float scale) {
    if (!out_model_path || !anchor_path || !branch_paths || n_branches < 1 || n_branches > 8) {
        fprintf(stderr, "[TIES] Need output, anchor, and 1..8 FP32 branch .sil models.\n");
        return 1;
    }
    if (density <= 0.0f) density = 0.2f;
    if (density > 1.0f) density = 1.0f;
    double w_local[8];
    for (int k = 0; k < n_branches; k++) {
        w_local[k] = (weights && weights[k] > 0.0) ? weights[k] : 1.0;
    }
    SilModel* anchor = sil_model_load(anchor_path);
    if (!anchor || anchor->cfg.quant_type != SIL_QUANT_FP32) {
        fprintf(stderr, "[TIES] Failed to load FP32 anchor %s\n", anchor_path);
        if (anchor) sil_model_free(anchor);
        return 1;
    }
    const SilConfig* cfg = &anchor->cfg;
    int V = cfg->vocab_size, d = cfg->d_model, L = cfg->n_layers;
    int qd = cfg->n_heads * cfg->head_dim, kvd = cfg->n_kv_heads * cfg->head_dim;
    int dff = cfg->d_ff, tied = cfg->tied_embeddings ? 1 : 0;
    int use_ar = (cfg->arch_flags & SIL_FLAG_ATTNRES) != 0u;
    int use_moe = (cfg->arch_flags & SIL_FLAG_MOE) != 0u;
    int E = use_moe ? anchor->moe.n_experts : 0;
    int dffe = use_moe ? anchor->moe.d_ff_expert : 0;
    int dffs = use_moe ? anchor->moe.d_ff_shared : 0;

    SilModel* branches[8] = {0};
    for (int k = 0; k < n_branches; k++) {
        SilModel* m = sil_model_load(branch_paths[k]);
        if (!m || m->cfg.quant_type != SIL_QUANT_FP32 ||
            m->cfg.vocab_size != V || m->cfg.d_model != d || m->cfg.n_layers != L ||
            m->cfg.n_heads != cfg->n_heads || m->cfg.n_kv_heads != cfg->n_kv_heads ||
            m->cfg.head_dim != cfg->head_dim || m->cfg.d_ff != dff ||
            (use_moe && memcmp(&m->moe, &anchor->moe, sizeof(SilMoeConfig)) != 0)) {
            fprintf(stderr, "[TIES] Shape/quant mismatch loading branch %s\n", branch_paths[k]);
            if (m) sil_model_free(m);
            for (int j = 0; j < k; j++) sil_model_free(branches[j]);
            sil_model_free(anchor);
            return 1;
        }
        branches[k] = m;
    }

    SilModel* out = use_moe ? sil_model_create_moe(cfg, &anchor->moe) : sil_model_create(cfg);
    if (!out) {
        for (int k = 0; k < n_branches; k++) sil_model_free(branches[k]);
        sil_model_free(anchor);
        return 1;
    }

    const float* ptrs[8];
    #define TIES_TENSOR(dst_f, anc_f, br_expr, count) do { \
        for (int _k = 0; _k < n_branches; _k++) ptrs[_k] = (br_expr); \
        ties_merge_f32((dst_f), (anc_f), ptrs, w_local, n_branches, (count), density, scale); \
    } while (0)

    TIES_TENSOR(out->token_emb, anchor->token_emb, branches[_k]->token_emb, (size_t)V * d);
    TIES_TENSOR(out->rms_final, anchor->rms_final, branches[_k]->rms_final, (size_t)d);
    if (use_ar) TIES_TENSOR(out->attnres_final, anchor->attnres_final, branches[_k]->attnres_final, (size_t)d);
    if (!tied) TIES_TENSOR(out->lm_head.f32, anchor->lm_head.f32, branches[_k]->lm_head.f32, (size_t)V * d);
    for (int l = 0; l < L; l++) {
        const SilLayer* al = &anchor->layers[l];
        SilLayer* ol = &out->layers[l];
        TIES_TENSOR(ol->rms_att, al->rms_att, branches[_k]->layers[l].rms_att, (size_t)d);
        TIES_TENSOR(ol->rms_ffn, al->rms_ffn, branches[_k]->layers[l].rms_ffn, (size_t)d);
        if (use_ar) {
            TIES_TENSOR(ol->attnres_att, al->attnres_att, branches[_k]->layers[l].attnres_att, (size_t)d);
            TIES_TENSOR(ol->attnres_ffn, al->attnres_ffn, branches[_k]->layers[l].attnres_ffn, (size_t)d);
        }
        TIES_TENSOR(ol->wq.f32, al->wq.f32, branches[_k]->layers[l].wq.f32, (size_t)qd * d);
        TIES_TENSOR(ol->wk.f32, al->wk.f32, branches[_k]->layers[l].wk.f32, (size_t)kvd * d);
        TIES_TENSOR(ol->wv.f32, al->wv.f32, branches[_k]->layers[l].wv.f32, (size_t)kvd * d);
        TIES_TENSOR(ol->wo.f32, al->wo.f32, branches[_k]->layers[l].wo.f32, (size_t)d * qd);
        if (!ol->is_moe) {
            TIES_TENSOR(ol->w1.f32, al->w1.f32, branches[_k]->layers[l].w1.f32, (size_t)dff * d);
            TIES_TENSOR(ol->w3.f32, al->w3.f32, branches[_k]->layers[l].w3.f32, (size_t)dff * d);
            TIES_TENSOR(ol->w2.f32, al->w2.f32, branches[_k]->layers[l].w2.f32, (size_t)d * dff);
        } else {
            if (dffs > 0) {
                TIES_TENSOR(ol->w1.f32, al->w1.f32, branches[_k]->layers[l].w1.f32, (size_t)dffs * d);
                TIES_TENSOR(ol->w3.f32, al->w3.f32, branches[_k]->layers[l].w3.f32, (size_t)dffs * d);
                TIES_TENSOR(ol->w2.f32, al->w2.f32, branches[_k]->layers[l].w2.f32, (size_t)d * dffs);
            }
            TIES_TENSOR(ol->router_w, al->router_w, branches[_k]->layers[l].router_w, (size_t)E * d);
            TIES_TENSOR(ol->router_bias, al->router_bias, branches[_k]->layers[l].router_bias, (size_t)E);
            for (int e = 0; e < E; e++) {
                TIES_TENSOR(ol->exp_w1[e].f32, al->exp_w1[e].f32, branches[_k]->layers[l].exp_w1[e].f32, (size_t)dffe * d);
                TIES_TENSOR(ol->exp_w3[e].f32, al->exp_w3[e].f32, branches[_k]->layers[l].exp_w3[e].f32, (size_t)dffe * d);
                TIES_TENSOR(ol->exp_w2[e].f32, al->exp_w2[e].f32, branches[_k]->layers[l].exp_w2[e].f32, (size_t)d * dffe);
            }
        }
    }
    #undef TIES_TENSOR
    if (tied) memcpy(out->lm_head.f32, out->token_emb, (size_t)V * d * sizeof(float));

    for (int k = 0; k < n_branches; k++) sil_model_free(branches[k]);
    sil_model_free(anchor);
    int rc = sil_model_save(out, out_model_path);
    sil_model_free(out);
    if (rc != 0) {
        fprintf(stderr, "[TIES] Failed to save %s\n", out_model_path);
        return 1;
    }
    printf("[TIES] Merged %d FP32 branches (density=%.2f scale=%.2f) -> %s\n",
           n_branches, density, scale, out_model_path);
    return 0;
}
