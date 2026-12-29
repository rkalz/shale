#include "backends/cpu/cpu_scalar.h"
#include "layers/norm.h"
#include "layers/rope.h"
#include "layers/kv_cache.h"
#include "layers/attention.h"
#include "layers/activation.h"
#include "layers/attnres.h"
#include "layers/moe.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct SilScalarState {
    const SilModel* m;
    float* rope_cos;
    float* rope_sin;
    float* x;
    float* xb;
    float* xb2;
    float* hb;
    float* hb2;
    float* q;
    float* k;
    float* v;
    float* att;
    float* logits;
    float* t158_lut;
    SilKvType kv_type;
    float*    k_cache;
    float*    v_cache;
    uint16_t* k_cache_f16;
    uint16_t* v_cache_f16;
    int8_t*   k_cache_i8;
    int8_t*   v_cache_i8;
    float*    k_scales;
    float*    v_scales;
    float*    v0_cur;
    float*    ar_pool;
    float*    ar_p;
    float*    moe_tmp;
    float*    moe_obs_prev;
    const SilMoeObserver*  moe_obs;
    const SilAttnObserver* attn_obs;
    uint64_t ffn_zero_count;
    uint64_t ffn_total_count;
};

void cpu_scalar_build_t158_lut(const float* x, int32_t cols, float* lut_out) {
    int32_t ng = (cols + 4) / 5;
    for (int32_t g = 0; g < ng; g++) {
        int32_t c = g * 5;
        float x0 = (c + 0 < cols) ? x[c + 0] : 0.0f;
        float x1 = (c + 1 < cols) ? x[c + 1] : 0.0f;
        float x2 = (c + 2 < cols) ? x[c + 2] : 0.0f;
        float x3 = (c + 3 < cols) ? x[c + 3] : 0.0f;
        float x4 = (c + 4 < cols) ? x[c + 4] : 0.0f;
        float* l = lut_out + (size_t)g * 256u;
        int idx = 0;
        for (int t4 = -1; t4 <= 1; t4++) {
            float s4 = t4 * x4;
            for (int t3 = -1; t3 <= 1; t3++) {
                float s3 = s4 + t3 * x3;
                for (int t2 = -1; t2 <= 1; t2++) {
                    float s2 = s3 + t2 * x2;
                    for (int t1 = -1; t1 <= 1; t1++) {
                        float s1 = s2 + t1 * x1;
                        l[idx++] = s1 - x0;
                        l[idx++] = s1;
                        l[idx++] = s1 + x0;
                    }
                }
            }
        }
        while (idx < 256) l[idx++] = 0.0f;
    }
}

static void scalar_gemv_row(const SilMatrix* w, const float* x, const float* lut, int32_t r, float* out_val) {
    if (w->quant_type == SIL_QUANT_FP32) {
        const float* row = w->f32 + (size_t)r * w->cols;
        float s = 0.0f;
        for (int32_t c = 0; c < w->cols; c++) s += row[c] * x[c];
        *out_val = s;
    } else if (w->quant_type == SIL_QUANT_FP16) {
        const uint16_t* row = w->f16 + (size_t)r * w->cols;
        float s = 0.0f;
        for (int32_t c = 0; c < w->cols; c++) s += sil_fp16_to_fp32(row[c]) * x[c];
        *out_val = s;
    } else if (w->quant_type == SIL_QUANT_Q4_0) {
        int32_t nb = w->padded_cols / 32;
        int32_t row_qb = w->padded_cols / 2;
        const uint8_t* qrow = w->qs + (size_t)r * row_qb;
        const uint16_t* srow = w->scales + (size_t)r * nb;
        float tot = 0.0f;
        for (int32_t b = 0; b < nb; b++) {
            float sc = sil_fp16_to_fp32(srow[b]);
            const uint8_t* qb = qrow + (size_t)b * 16u;
            const float* xb = x + (size_t)b * 32u;
            float bs = 0.0f;
            for (int32_t i = 0; i < 16; i++) {
                uint8_t byte = qb[i];
                int32_t q0 = (int32_t)(byte & 0x0Fu) - 8;
                int32_t q1 = (int32_t)(byte >> 4) - 8;
                bs += (float)q0 * xb[2 * i] + (float)q1 * xb[2 * i + 1];
            }
            tot += bs * sc;
        }
        *out_val = tot;
    } else {
        int32_t ng = w->padded_cols / 5;
        const uint8_t* qrow = w->qs + (size_t)r * ng;
        float sum = 0.0f;
        for (int32_t g = 0; g < ng; g++) {
            sum += lut[(size_t)g * 256u + qrow[g]];
        }
        *out_val = sum * sil_fp16_to_fp32(w->scales[r]);
    }
}

void cpu_scalar_gemv(SilScalarState* st, const SilMatrix* w, const float* x, float* y) {
    if (w->quant_type == SIL_QUANT_T158) {
        cpu_scalar_build_t158_lut(x, w->cols, st->t158_lut);
    }
    for (int32_t r = 0; r < w->rows; r++) {
        scalar_gemv_row(w, x, st->t158_lut, r, &y[r]);
    }
}

SilScalarState* cpu_scalar_create_kv(const SilModel* m, int num_threads, int fast_int8, SilKvType kv_type) {
    (void)num_threads; (void)fast_int8;
    SilScalarState* st = (SilScalarState*)sil_alloc_aligned(sizeof(SilScalarState));
    if (!st) return NULL;
    st->m = m;
    st->kv_type = kv_type;
    const SilConfig* c = &m->cfg;
    int32_t q_dim  = c->n_heads * c->head_dim;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;

    int32_t max_ff = c->d_ff;
    if (c->arch_flags & SIL_FLAG_MOE) {
        if (m->moe.d_ff_shared > max_ff) max_ff = m->moe.d_ff_shared;
        if (m->moe.d_ff_expert > max_ff) max_ff = m->moe.d_ff_expert;
    }
    st->x      = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
    st->xb     = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
    st->xb2    = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
    st->hb     = (float*)sil_alloc_aligned((size_t)max_ff * sizeof(float));
    st->hb2    = (float*)sil_alloc_aligned((size_t)max_ff * sizeof(float));
    if (c->arch_flags & SIL_FLAG_MOE) {
        st->moe_tmp = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
        st->moe_obs_prev = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
    }
    st->q      = (float*)sil_alloc_aligned((size_t)q_dim * sizeof(float));
    st->k      = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
    st->v      = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
    st->v0_cur = (float*)sil_alloc_aligned((size_t)kv_dim * sizeof(float));
    if (c->arch_flags & SIL_FLAG_ATTNRES) {
        st->ar_pool = (float*)sil_alloc_aligned((size_t)SIL_ATTNRES_MAX_SRC * (size_t)c->d_model * sizeof(float));
        st->ar_p    = (float*)sil_alloc_aligned((size_t)c->d_model * sizeof(float));
    }
    st->att    = (float*)sil_alloc_aligned((size_t)c->n_heads * c->max_seq_len * sizeof(float));
    st->logits = (float*)sil_alloc_aligned((size_t)c->vocab_size * sizeof(float));

    int32_t max_in = c->d_model;
    if (q_dim > max_in) max_in = q_dim;
    if (max_ff > max_in) max_in = max_ff;
    int32_t max_pcols = ((max_in + 79) / 80) * 80;
    st->t158_lut = (float*)sil_alloc_aligned((size_t)(max_pcols / 5) * 256u * sizeof(float));

    size_t kv_elems = (size_t)c->n_layers * c->max_seq_len * kv_dim;
    if (kv_type == SIL_KV_FP16) {
        st->k_cache_f16 = (uint16_t*)sil_alloc_aligned(kv_elems * sizeof(uint16_t));
        st->v_cache_f16 = (uint16_t*)sil_alloc_aligned(kv_elems * sizeof(uint16_t));
    } else if (kv_type == SIL_KV_INT8) {
        size_t s_elems = (size_t)c->n_layers * c->max_seq_len * c->n_kv_heads;
        st->k_cache_i8 = (int8_t*)sil_alloc_aligned(kv_elems * sizeof(int8_t));
        st->v_cache_i8 = (int8_t*)sil_alloc_aligned(kv_elems * sizeof(int8_t));
        st->k_scales   = (float*)sil_alloc_aligned(s_elems * sizeof(float));
        st->v_scales   = (float*)sil_alloc_aligned(s_elems * sizeof(float));
    } else {
        st->k_cache = (float*)sil_alloc_aligned(kv_elems * sizeof(float));
        st->v_cache = (float*)sil_alloc_aligned(kv_elems * sizeof(float));
    }

    int32_t half_hd = c->head_dim / 2;
    st->rope_cos = (float*)sil_alloc_aligned((size_t)c->max_seq_len * half_hd * sizeof(float));
    st->rope_sin = (float*)sil_alloc_aligned((size_t)c->max_seq_len * half_hd * sizeof(float));
    sil_layer_rope_build_tables(st->rope_cos, st->rope_sin, c->max_seq_len, c->head_dim, c->rope_theta);
    return st;
}

SilScalarState* cpu_scalar_create(const SilModel* m, int num_threads, int fast_int8) {
    return cpu_scalar_create_kv(m, num_threads, fast_int8, SIL_KV_FP32);
}

void cpu_scalar_free(SilScalarState* st) {
    if (!st) return;
    sil_free_aligned(st->rope_cos);
    sil_free_aligned(st->rope_sin);
    sil_free_aligned(st->x);
    sil_free_aligned(st->xb);
    sil_free_aligned(st->xb2);
    sil_free_aligned(st->hb);
    sil_free_aligned(st->hb2);
    sil_free_aligned(st->q);
    sil_free_aligned(st->k);
    sil_free_aligned(st->v);
    sil_free_aligned(st->v0_cur);
    sil_free_aligned(st->ar_pool);
    sil_free_aligned(st->ar_p);
    sil_free_aligned(st->moe_tmp);
    sil_free_aligned(st->moe_obs_prev);
    sil_free_aligned(st->att);
    sil_free_aligned(st->logits);
    sil_free_aligned(st->t158_lut);
    sil_free_aligned(st->k_cache);
    sil_free_aligned(st->v_cache);
    sil_free_aligned(st->k_cache_f16);
    sil_free_aligned(st->v_cache_f16);
    sil_free_aligned(st->k_cache_i8);
    sil_free_aligned(st->v_cache_i8);
    sil_free_aligned(st->k_scales);
    sil_free_aligned(st->v_scales);
    sil_free_aligned(st);
}

void cpu_scalar_reset_kv(SilScalarState* st) {
    if (!st) return;
    const SilConfig* c = &st->m->cfg;
    size_t kv_elems = (size_t)c->n_layers * c->max_seq_len * (c->n_kv_heads * c->head_dim);
    if (st->k_cache) { memset(st->k_cache, 0, kv_elems * sizeof(float)); memset(st->v_cache, 0, kv_elems * sizeof(float)); }
    if (st->k_cache_f16) { memset(st->k_cache_f16, 0, kv_elems * sizeof(uint16_t)); memset(st->v_cache_f16, 0, kv_elems * sizeof(uint16_t)); }
    if (st->k_cache_i8) {
        size_t s_elems = (size_t)c->n_layers * c->max_seq_len * c->n_kv_heads;
        memset(st->k_cache_i8, 0, kv_elems); memset(st->v_cache_i8, 0, kv_elems);
        memset(st->k_scales, 0, s_elems * sizeof(float)); memset(st->v_scales, 0, s_elems * sizeof(float));
    }
    st->ffn_zero_count = 0;
    st->ffn_total_count = 0;
}

int cpu_scalar_save_kv(const SilScalarState* st, const char* path, int32_t n_tokens, uint64_t prefix_hash) {
    if (!st) return -1;
    const void* kb = (st->kv_type == SIL_KV_FP16) ? (const void*)st->k_cache_f16
                   : (st->kv_type == SIL_KV_INT8) ? (const void*)st->k_cache_i8 : (const void*)st->k_cache;
    const void* vb = (st->kv_type == SIL_KV_FP16) ? (const void*)st->v_cache_f16
                   : (st->kv_type == SIL_KV_INT8) ? (const void*)st->v_cache_i8 : (const void*)st->v_cache;
    return sil_kv_snapshot_write(path, &st->m->cfg, st->kv_type, n_tokens, prefix_hash,
                                 kb, vb, st->k_scales, st->v_scales);
}

int cpu_scalar_load_kv(SilScalarState* st, const char* path, int32_t* out_n_tokens, uint64_t* out_prefix_hash) {
    if (!st) return -1;
    cpu_scalar_reset_kv(st);
    void* kb = (st->kv_type == SIL_KV_FP16) ? (void*)st->k_cache_f16
             : (st->kv_type == SIL_KV_INT8) ? (void*)st->k_cache_i8 : (void*)st->k_cache;
    void* vb = (st->kv_type == SIL_KV_FP16) ? (void*)st->v_cache_f16
             : (st->kv_type == SIL_KV_INT8) ? (void*)st->v_cache_i8 : (void*)st->v_cache;
    return sil_kv_snapshot_read(path, &st->m->cfg, st->kv_type, out_n_tokens, out_prefix_hash,
                                kb, vb, st->k_scales, st->v_scales);
}

void cpu_scalar_set_moe_observer(SilScalarState* st, const SilMoeObserver* obs) {
    if (st) st->moe_obs = obs;
}

void cpu_scalar_set_attn_observer(SilScalarState* st, const SilAttnObserver* obs) {
    if (st) st->attn_obs = obs;
}

double cpu_scalar_get_ffn_sparsity(const SilScalarState* st) {
    if (!st || st->ffn_total_count == 0) return 0.0;
    return 100.0 * (double)st->ffn_zero_count / (double)st->ffn_total_count;
}

static void scalar_ffn_mat_step(SilScalarState* st, const SilMatrix* w1, const SilMatrix* w3, const SilMatrix* w2,
                                const float* rms_sub_ffn, const float* x_norm, float* out_buf,
                                uint64_t* out_zeros, int accum_stats) {
    const SilConfig* c = &st->m->cfg;
    int32_t d = c->d_model;
    int32_t ff = w1->rows;
    uint64_t zeros = 0;
    if (c->arch_flags & SIL_FLAG_SILU) {
        cpu_scalar_gemv(st, w1, x_norm, st->hb);
        cpu_scalar_gemv(st, w3, x_norm, st->hb2);
        sil_layer_silu_mul_inplace(st->hb, st->hb2, ff);
    } else {
        cpu_scalar_gemv(st, w1, x_norm, st->hb);
        if (w3->quant_type == SIL_QUANT_T158) cpu_scalar_build_t158_lut(x_norm, d, st->t158_lut);
        for (int32_t r = 0; r < ff; r++) {
            float g = st->hb[r];
            if (g <= 0.0f) {
                st->hb[r] = 0.0f;
                zeros++;
            } else {
                float u = 0.0f;
                scalar_gemv_row(w3, x_norm, st->t158_lut, r, &u);
                st->hb[r] = (g * g) * u;
            }
        }
        if (accum_stats) {
            st->ffn_zero_count += zeros;
            st->ffn_total_count += (uint64_t)ff;
        }
    }
    if (out_zeros) *out_zeros = zeros;
    if (c->use_subln && rms_sub_ffn) sil_layer_rmsnorm_scalar(st->hb, st->hb, rms_sub_ffn, ff, c->rms_eps);
    cpu_scalar_gemv(st, w2, st->hb, out_buf);
}

/* Shale-bespoke FFN: sparse ReLU^2 gate-driven W3 zero-skipping + SubLN + W2 residual */
static void scalar_ffn_shale_sparse_relu2(SilScalarState* st, const SilLayer* L, float* res_dst,
                                          int32_t layer_idx, int32_t token_id, int32_t pos) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    sil_layer_rmsnorm_scalar(st->xb, st->x, L->rms_ffn, d, c->rms_eps);
    if (L->w1.rows > 0) {
        scalar_ffn_mat_step(st, &L->w1, &L->w3, &L->w2, L->rms_sub_ffn, st->xb, st->moe_tmp ? st->moe_tmp : st->xb, NULL, 1);
        sil_layer_residual_add(res_dst, st->moe_tmp ? st->moe_tmp : st->xb, d);
    }
    if (L->is_moe) {
        const SilMoeObserver* obs = st->moe_obs;
        int32_t top_idx[SIL_MOE_MAX_TOPK];
        float top_w[SIL_MOE_MAX_TOPK];
        sil_layer_moe_route(st->xb, L->router_w, L->router_bias, d, m->moe.n_experts, m->moe.top_k, top_idx, top_w);
        SilMoeRouteInfo info;
        if (obs && obs->on_route) {
            memset(&info, 0, sizeof(info));
            info.layer = layer_idx;
            info.n_experts = m->moe.n_experts;
            info.top_k = m->moe.top_k;
            info.token_id = token_id;
            info.pos = pos;
            info.router_entropy = sil_layer_moe_router_entropy(st->xb, L->router_w, d, m->moe.n_experts);
        }
        for (int32_t j = 0; j < m->moe.top_k; j++) {
            int32_t e = top_idx[j];
            float w = top_w[j];
            if (obs && obs->on_route) {
                info.top_idx[j] = e;
                info.top_w[j] = w;
            }
            if (obs && obs->ko_layer == layer_idx && obs->ko_expert == e) {
                continue;
            }
            uint64_t zeros = 0;
            scalar_ffn_mat_step(st, &L->exp_w1[e], &L->exp_w3[e], &L->exp_w2[e], NULL, st->xb, st->moe_tmp, &zeros, 1);
            for (int32_t i = 0; i < d; i++) res_dst[i] += w * st->moe_tmp[i];
            if (obs && obs->on_route) {
                double nsq = 0.0;
                for (int32_t i = 0; i < d; i++) nsq += (double)st->moe_tmp[i] * (double)st->moe_tmp[i];
                float l2 = (float)sqrt(nsq);
                info.out_l2[j] = l2;
                int32_t ff = L->exp_w1[e].rows;
                info.active_frac[j] = (c->arch_flags & SIL_FLAG_SILU)
                    ? 1.0f
                    : ((float)(ff > (int32_t)zeros ? (ff - (int32_t)zeros) : 0) / (float)(ff > 0 ? ff : 1));
                if (st->moe_obs_prev) {
                    if (j == 0) {
                        memcpy(st->moe_obs_prev, st->moe_tmp, (size_t)d * sizeof(float));
                    } else if (j == 1) {
                        double dot = 0.0;
                        for (int32_t i = 0; i < d; i++) dot += (double)st->moe_obs_prev[i] * (double)st->moe_tmp[i];
                        info.top2_cos = (float)(dot / ((double)info.out_l2[0] * (double)l2 + 1e-12));
                    }
                }
            }
        }
        if (obs && obs->on_route) obs->on_route(&info, obs->user);
    }
}

/* External-model compatibility FFN: standard dense SiLU SwiGLU + W2 residual */
static void scalar_ffn_compat_silu(SilScalarState* st, const SilLayer* L, float* res_dst,
                                   int32_t layer_idx, int32_t token_id, int32_t pos) {
    scalar_ffn_shale_sparse_relu2(st, L, res_dst, layer_idx, token_id, pos);
}

static int32_t cpu_scalar_forward_token_internal(SilScalarState* st, int32_t token, int32_t pos, float* out_logits, int skip_lm_head) {
    const SilModel* m = st->m;
    const SilConfig* c = &m->cfg;
    int32_t d = c->d_model;
    int32_t kv_dim = c->n_kv_heads * c->head_dim;
    int32_t kv_mul = c->n_heads / c->n_kv_heads;
    int32_t half_hd = c->head_dim / 2;
    float inv_sqrt_hd = 1.0f / sqrtf((float)c->head_dim);

    if (token < 0 || token >= c->vocab_size) token = 0;
    if (pos < 0) pos = 0;
    if (pos >= c->max_seq_len) pos = c->max_seq_len - 1;

    memcpy(st->x, m->token_emb + (size_t)token * d, (size_t)d * sizeof(float));
    const float* rcos = st->rope_cos + (size_t)pos * half_hd;
    const float* rsin = st->rope_sin + (size_t)pos * half_hd;
    int use_ar = (c->arch_flags & SIL_FLAG_ATTNRES) != 0;
    int32_t ar_n_comp = 0, ar_has_p = 0, ar_s_blk = sil_attnres_block_size(c->n_layers);
    if (use_ar) {
        memcpy(st->ar_pool, st->x, (size_t)d * sizeof(float));
        ar_n_comp = 1;
        ar_has_p = 0;
    }

    for (int32_t l = 0; l < c->n_layers; l++) {
        const SilLayer* L = &m->layers[l];
        if (use_ar) {
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            if (ar_has_p) srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_att, d, c->rms_eps);
        }
        sil_layer_rmsnorm_scalar(st->xb, st->x, L->rms_att, d, c->rms_eps);

        if (L->wq.quant_type == SIL_QUANT_T158) {
            cpu_scalar_build_t158_lut(st->xb, d, st->t158_lut);
            for (int32_t r = 0; r < L->wq.rows; r++) scalar_gemv_row(&L->wq, st->xb, st->t158_lut, r, &st->q[r]);
            for (int32_t r = 0; r < L->wk.rows; r++) scalar_gemv_row(&L->wk, st->xb, st->t158_lut, r, &st->k[r]);
            for (int32_t r = 0; r < L->wv.rows; r++) scalar_gemv_row(&L->wv, st->xb, st->t158_lut, r, &st->v[r]);
        } else {
            cpu_scalar_gemv(st, &L->wq, st->xb, st->q);
            cpu_scalar_gemv(st, &L->wk, st->xb, st->k);
            cpu_scalar_gemv(st, &L->wv, st->xb, st->v);
        }

        sil_layer_rope_apply(st->q, c->n_heads, c->head_dim, rcos, rsin);
        sil_layer_rope_apply(st->k, c->n_kv_heads, c->head_dim, rcos, rsin);
        if (c->arch_flags & SIL_FLAG_QKNORM) {
            sil_layer_qknorm_apply(st->q, c->n_heads, c->head_dim, c->rms_eps);
            sil_layer_qknorm_apply(st->k, c->n_kv_heads, c->head_dim, c->rms_eps);
        }
        if (c->arch_flags & SIL_FLAG_VRES) {
            sil_layer_vres_apply(st->v, st->v0_cur, kv_dim, l);
        }
        if (st->attn_obs && st->attn_obs->on_qkv) {
            st->attn_obs->on_qkv(l, pos, st->q, st->k, st->v,
                                 c->n_heads, c->n_kv_heads, c->head_dim,
                                 st->attn_obs->user);
        }

        size_t layer_off = (size_t)l * c->max_seq_len * kv_dim;
        size_t slot_off  = layer_off + (size_t)pos * kv_dim;
        if (st->kv_type == SIL_KV_FP16) {
            uint16_t* kd = st->k_cache_f16 + slot_off;
            uint16_t* vd = st->v_cache_f16 + slot_off;
            for (int32_t i = 0; i < kv_dim; i++) {
                kd[i] = sil_fp32_to_fp16(st->k[i]);
                vd[i] = sil_fp32_to_fp16(st->v[i]);
            }
        } else if (st->kv_type == SIL_KV_INT8) {
            size_t s_off = ((size_t)l * c->max_seq_len + pos) * c->n_kv_heads;
            sil_layer_kv_quant_i8(st->k, c->n_kv_heads, c->head_dim, st->k_cache_i8 + slot_off, st->k_scales + s_off);
            sil_layer_kv_quant_i8(st->v, c->n_kv_heads, c->head_dim, st->v_cache_i8 + slot_off, st->v_scales + s_off);
        } else {
            memcpy(st->k_cache + slot_off, st->k, (size_t)kv_dim * sizeof(float));
            memcpy(st->v_cache + slot_off, st->v, (size_t)kv_dim * sizeof(float));
        }

        int32_t hd = c->head_dim;
        for (int32_t h = 0; h < c->n_heads; h++) {
            const float* qh = st->q + h * hd;
            int32_t kvh = h / kv_mul;
            float* ah = st->att + h * c->max_seq_len;
            float max_s = -1e30f;
            for (int32_t t = 0; t <= pos; t++) {
                float dot = 0.0f;
                size_t toff = layer_off + (size_t)t * kv_dim + (size_t)kvh * hd;
                if (st->kv_type == SIL_KV_FP16) {
                    const uint16_t* kh = st->k_cache_f16 + toff;
                    for (int32_t i = 0; i < hd; i++) dot += qh[i] * sil_fp16_to_fp32(kh[i]);
                    dot *= inv_sqrt_hd;
                } else if (st->kv_type == SIL_KV_INT8) {
                    const int8_t* kh = st->k_cache_i8 + toff;
                    float ks = st->k_scales[((size_t)l * c->max_seq_len + t) * c->n_kv_heads + kvh];
                    for (int32_t i = 0; i < hd; i++) dot += qh[i] * (float)kh[i];
                    dot *= ks * inv_sqrt_hd;
                } else {
                    const float* kh = st->k_cache + toff;
                    for (int32_t i = 0; i < hd; i++) dot += qh[i] * kh[i];
                    dot *= inv_sqrt_hd;
                }
                ah[t] = dot;
                if (dot > max_s) max_s = dot;
            }
            sil_layer_softmax_inplace(ah, pos + 1, max_s);

            float* oh = st->xb2 + h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (int32_t t = 0; t <= pos; t++) {
                float a = ah[t];
                size_t toff = layer_off + (size_t)t * kv_dim + (size_t)kvh * hd;
                if (st->kv_type == SIL_KV_FP16) {
                    const uint16_t* vh = st->v_cache_f16 + toff;
                    for (int32_t i = 0; i < hd; i++) oh[i] += a * sil_fp16_to_fp32(vh[i]);
                } else if (st->kv_type == SIL_KV_INT8) {
                    const int8_t* vh = st->v_cache_i8 + toff;
                    float av = a * st->v_scales[((size_t)l * c->max_seq_len + t) * c->n_kv_heads + kvh];
                    for (int32_t i = 0; i < hd; i++) oh[i] += av * (float)vh[i];
                } else {
                    const float* vh = st->v_cache + toff;
                    for (int32_t i = 0; i < hd; i++) oh[i] += a * vh[i];
                }
            }
        }

        if (c->use_subln) sil_layer_rmsnorm_scalar(st->xb2, st->xb2, L->rms_sub_att, c->n_heads * hd, c->rms_eps);
        cpu_scalar_gemv(st, &L->wo, st->xb2, st->xb);
        if (use_ar) {
            if (!ar_has_p) { memcpy(st->ar_p, st->xb, (size_t)d * sizeof(float)); ar_has_p = 1; }
            else { sil_layer_residual_add(st->ar_p, st->xb, d); }
            float* srcs[SIL_ATTNRES_MAX_SRC];
            int32_t ns = 0;
            for (int32_t k = 0; k < ar_n_comp; k++) srcs[ns++] = st->ar_pool + (size_t)k * d;
            srcs[ns++] = st->ar_p;
            sil_layer_attnres_forward(st->x, srcs, ns, L->attnres_ffn, d, c->rms_eps);
        } else {
            sil_layer_residual_add(st->x, st->xb, d);
        }

        if (c->arch_flags & SIL_FLAG_SILU) {
            scalar_ffn_compat_silu(st, L, use_ar ? st->ar_p : st->x, l, token, pos);
        } else {
            scalar_ffn_shale_sparse_relu2(st, L, use_ar ? st->ar_p : st->x, l, token, pos);
        }
        if (use_ar && (((l + 1) % ar_s_blk == 0) || (l == c->n_layers - 1))) {
            memcpy(st->ar_pool + (size_t)ar_n_comp * d, st->ar_p, (size_t)d * sizeof(float));
            ar_n_comp++;
            ar_has_p = 0;
        }
    }
    if (skip_lm_head) return 0;

    if (use_ar) {
        float* srcs[SIL_ATTNRES_MAX_SRC];
        for (int32_t k = 0; k < ar_n_comp; k++) srcs[k] = st->ar_pool + (size_t)k * d;
        sil_layer_attnres_forward(st->x, srcs, ar_n_comp, m->attnres_final, d, c->rms_eps);
    }
    sil_layer_rmsnorm_scalar(st->xb, st->x, m->rms_final, d, c->rms_eps);
    cpu_scalar_gemv(st, &m->lm_head, st->xb, st->logits);
    return sil_layer_softcap_and_argmax(st->logits, c->vocab_size, c->arch_flags, out_logits);
}

int32_t cpu_scalar_forward_token(SilScalarState* st, int32_t token, int32_t pos, float* out_logits) {
    return cpu_scalar_forward_token_internal(st, token, pos, out_logits, 0);
}

int cpu_scalar_prefill_tokens(SilScalarState* st, const int32_t* tokens, int n_tokens, int32_t start_pos) {
    if (!st || !tokens || n_tokens <= 0) return 0;
    const SilConfig* c = &st->m->cfg;
    if (start_pos < 0 || start_pos + n_tokens > c->max_seq_len) return -1;
    for (int i = 0; i < n_tokens; i++) {
        cpu_scalar_forward_token_internal(st, tokens[i], start_pos + i, NULL, 1);
    }
    return 0;
}
