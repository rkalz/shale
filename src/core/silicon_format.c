#include "core/silicon_format.h"
#include "core/platform.h"
#if SIL_HAVE_JAGUAR
#include "backends/cpu/cpu_jaguar.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

void* sil_alloc_aligned(size_t bytes) {
    return sil_os_alloc_aligned(bytes, 4096u);
}

void sil_free_aligned(void* ptr) {
    sil_os_free_aligned(ptr);
}

uint16_t sil_fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp == 0xFF - 127 + 15) {
        if (mant == 0) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7C00u | (mant >> 13) | 1u);
    } else if (exp > 30) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

float sil_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t res;
    if (exp == 0) {
        if (mant == 0) {
            res = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            res = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        res = sign | 0x7F800000u | (mant << 13);
    } else {
        res = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &res, sizeof(out));
    return out;
}

void sil_matrix_alloc(SilMatrix* m, int32_t rows, int32_t cols, int32_t quant_type) {
    memset(m, 0, sizeof(*m));
    m->rows = rows;
    m->cols = cols;
    m->quant_type = quant_type;
    if (quant_type == SIL_QUANT_FP32) {
        m->padded_cols = cols;
        m->q_bytes = align_up((size_t)rows * (size_t)cols * sizeof(float), 128);
        m->f32 = (float*)sil_alloc_aligned(m->q_bytes);
    } else if (quant_type == SIL_QUANT_FP16) {
        m->padded_cols = cols;
        m->q_bytes = align_up((size_t)rows * (size_t)cols * sizeof(uint16_t), 128);
        m->f16 = (uint16_t*)sil_alloc_aligned(m->q_bytes);
    } else if (quant_type == SIL_QUANT_Q4_0) {
        m->padded_cols = (int32_t)align_up((size_t)cols, 32);
        size_t raw_q = (size_t)rows * (size_t)(m->padded_cols / 2);
        size_t raw_s = (size_t)rows * (size_t)(m->padded_cols / 32);
        m->q_bytes = align_up(raw_q, 128);
        m->s_count = align_up(raw_s, 64);
        m->qs = (uint8_t*)sil_alloc_aligned(m->q_bytes);
        m->scales = (uint16_t*)sil_alloc_aligned(m->s_count * sizeof(uint16_t));
    } else if (quant_type == SIL_QUANT_T158) {
        m->padded_cols = (int32_t)(((size_t)cols + 79) / 80) * 80;
        size_t raw_q = (size_t)rows * (size_t)(m->padded_cols / 5);
        size_t raw_s = (size_t)rows;
        m->q_bytes = align_up(raw_q, 128);
        m->s_count = align_up(raw_s, 64);
        m->qs = (uint8_t*)sil_alloc_aligned(m->q_bytes);
        m->scales = (uint16_t*)sil_alloc_aligned(m->s_count * sizeof(uint16_t));
    }
}

void sil_matrix_free(SilMatrix* m) {
    if (!m) return;
    sil_free_aligned(m->f32);
    sil_free_aligned(m->f16);
    sil_free_aligned(m->qs);
    sil_free_aligned(m->scales);
    memset(m, 0, sizeof(*m));
}

static int sil_matrix_is_valid(const SilMatrix* m) {
    if (!m) return 0;
    if (m->quant_type == SIL_QUANT_FP32) return m->f32 != NULL;
    if (m->quant_type == SIL_QUANT_FP16) return m->f16 != NULL;
    return m->qs != NULL && m->scales != NULL;
}

void sil_quantize_matrix(const float* src_f32, int32_t rows, int32_t cols, int32_t quant_type, SilMatrix* dst) {
    sil_matrix_alloc(dst, rows, cols, quant_type);
    if (quant_type == SIL_QUANT_FP32) {
        memcpy(dst->f32, src_f32, (size_t)rows * (size_t)cols * sizeof(float));
        return;
    }
    if (quant_type == SIL_QUANT_FP16) {
        size_t n = (size_t)rows * (size_t)cols;
        for (size_t i = 0; i < n; i++) dst->f16[i] = sil_fp32_to_fp16(src_f32[i]);
        return;
    }
    if (quant_type == SIL_QUANT_Q4_0) {
        int32_t pcols = dst->padded_cols;
        int32_t nb = pcols / 32;
        int32_t row_qbytes = pcols / 2;
        for (int32_t r = 0; r < rows; r++) {
            const float* row = src_f32 + (size_t)r * cols;
            uint8_t* qrow = dst->qs + (size_t)r * row_qbytes;
            uint16_t* srow = dst->scales + (size_t)r * nb;
            for (int32_t b = 0; b < nb; b++) {
                float amax = 0.0f;
                int32_t base = b * 32;
                for (int32_t i = 0; i < 32; i++) {
                    float v = (base + i < cols) ? fabsf(row[base + i]) : 0.0f;
                    if (v > amax) amax = v;
                }
                float d = amax / 7.0f;
                uint16_t dh = sil_fp32_to_fp16(d);
                float d_quant = sil_fp16_to_fp32(dh);
                float id = (d_quant > 0.0f) ? (1.0f / d_quant) : 0.0f;
                srow[b] = dh;
                for (int32_t i = 0; i < 32; i += 2) {
                    float v0 = (base + i < cols) ? row[base + i] : 0.0f;
                    float v1 = (base + i + 1 < cols) ? row[base + i + 1] : 0.0f;
                    int q0 = (int)roundf(v0 * id);
                    int q1 = (int)roundf(v1 * id);
                    if (q0 < -8) q0 = -8;
                    if (q0 > 7) q0 = 7;
                    if (q1 < -8) q1 = -8;
                    if (q1 > 7) q1 = 7;
                    uint8_t u0 = (uint8_t)(q0 + 8);
                    uint8_t u1 = (uint8_t)(q1 + 8);
                    qrow[b * 16 + (i >> 1)] = (uint8_t)((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
                }
            }
        }
        return;
    }
    if (quant_type == SIL_QUANT_T158) {
        int32_t pcols = dst->padded_cols;
        int32_t row_qbytes = pcols / 5;
        for (int32_t r = 0; r < rows; r++) {
            const float* row = src_f32 + (size_t)r * cols;
            uint8_t* qrow = dst->qs + (size_t)r * row_qbytes;
            double sum_abs = 0.0;
            for (int32_t c = 0; c < cols; c++) sum_abs += fabsf(row[c]);
            float gamma = (float)(sum_abs / (double)cols);
            if (gamma < 1e-7f) gamma = 1e-7f;
            uint16_t gh = sil_fp32_to_fp16(gamma);
            float g_quant = sil_fp16_to_fp32(gh);
            if (g_quant < 1e-7f) g_quant = 1e-7f;
            float inv_g = 1.0f / g_quant;
            dst->scales[r] = gh;
            for (int32_t c = 0; c < pcols; c += 5) {
                uint32_t code = 0;
                uint32_t mul = 1;
                for (int32_t k = 0; k < 5; k++) {
                    int trit = 1; /* 0 -> code 1 */
                    if (c + k < cols) {
                        float v = row[c + k] * inv_g;
                        if (v > 0.5f) trit = 2;       /* +1 -> code 2 */
                        else if (v < -0.5f) trit = 0; /* -1 -> code 0 */
                    }
                    code += (uint32_t)trit * mul;
                    mul *= 3u;
                }
                qrow[c / 5] = (uint8_t)code;
            }
        }
    }
}

static size_t sil_matrix_est_bytes(int32_t rows, int32_t cols, int32_t quant_type) {
    if (rows <= 0 || cols <= 0) return 0;
    if (quant_type == SIL_QUANT_FP32) {
        return align_up((size_t)rows * (size_t)cols * sizeof(float), 128);
    } else if (quant_type == SIL_QUANT_FP16) {
        return align_up((size_t)rows * (size_t)cols * sizeof(uint16_t), 128);
    } else if (quant_type == SIL_QUANT_Q4_0) {
        int32_t pcols = (int32_t)align_up((size_t)cols, 32);
        return align_up((size_t)rows * (size_t)(pcols / 2), 128) +
               align_up((size_t)rows * (size_t)(pcols / 32), 64) * sizeof(uint16_t);
    } else if (quant_type == SIL_QUANT_T158) {
        int32_t pcols = (int32_t)(((size_t)cols + 79) / 80) * 80;
        return align_up((size_t)rows * (size_t)(pcols / 5), 128) +
               align_up((size_t)rows, 64) * sizeof(uint16_t);
    }
    return 0;
}

static inline int32_t sil_lm_head_quant(const SilConfig* cfg) {
    if (cfg->arch_flags & SIL_FLAG_FP16_HEAD) return SIL_QUANT_FP16;
    if (cfg->arch_flags & SIL_FLAG_FP32_HEAD) return SIL_QUANT_FP32;
    return cfg->quant_type;
}

static size_t sil_model_est_bytes_moe(const SilConfig* cfg, const SilMoeConfig* moe) {
    if (!cfg) return 0;
    int32_t qdim  = cfg->n_heads * cfg->head_dim;
    int32_t kvdim = cfg->n_kv_heads * cfg->head_dim;
    int use_moe = (moe != NULL && (cfg->arch_flags & SIL_FLAG_MOE) != 0 && moe->n_experts > 0);
    size_t total = (size_t)cfg->vocab_size * (size_t)cfg->d_model * sizeof(float)
                 + (size_t)cfg->d_model * sizeof(float)
                 + sil_matrix_est_bytes(cfg->vocab_size, cfg->d_model, sil_lm_head_quant(cfg));
    if (cfg->arch_flags & SIL_FLAG_ATTNRES) {
        total += (size_t)cfg->d_model * sizeof(float);
    }
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        size_t per_layer = (size_t)cfg->d_model * sizeof(float) * 2
                         + sil_matrix_est_bytes(qdim, cfg->d_model, cfg->quant_type)
                         + sil_matrix_est_bytes(kvdim, cfg->d_model, cfg->quant_type) * 2
                         + sil_matrix_est_bytes(cfg->d_model, qdim, cfg->quant_type);
        if (use_moe && l >= moe->first_moe_layer) {
            if (moe->d_ff_shared > 0) {
                per_layer += sil_matrix_est_bytes(moe->d_ff_shared, cfg->d_model, cfg->quant_type) * 2
                           + sil_matrix_est_bytes(cfg->d_model, moe->d_ff_shared, cfg->quant_type);
            }
            per_layer += ((size_t)moe->n_experts * (size_t)cfg->d_model + (size_t)moe->n_experts) * sizeof(float);
            per_layer += (size_t)moe->n_experts * (
                sil_matrix_est_bytes(moe->d_ff_expert, cfg->d_model, cfg->quant_type) * 2
              + sil_matrix_est_bytes(cfg->d_model, moe->d_ff_expert, cfg->quant_type));
        } else {
            per_layer += sil_matrix_est_bytes(cfg->d_ff, cfg->d_model, cfg->quant_type) * 2
                       + sil_matrix_est_bytes(cfg->d_model, cfg->d_ff, cfg->quant_type);
        }
        if (cfg->use_subln) {
            int32_t sf = (use_moe && l >= moe->first_moe_layer) ? moe->d_ff_shared : cfg->d_ff;
            per_layer += ((size_t)qdim + (size_t)(sf > 0 ? sf : 0)) * sizeof(float);
        }
        if (cfg->arch_flags & SIL_FLAG_ATTNRES) {
            per_layer += (size_t)cfg->d_model * sizeof(float) * 2u;
        }
        total += per_layer;
    }
    return total;
}

SilModel* sil_model_create_moe(const SilConfig* cfg, const SilMoeConfig* moe) {
    if (!cfg) return NULL;
    int use_moe = (moe != NULL && (cfg->arch_flags & SIL_FLAG_MOE) != 0 &&
                   moe->n_experts > 0 && moe->n_experts <= SIL_MOE_MAX_EXPERTS &&
                   moe->top_k > 0 && moe->top_k <= SIL_MOE_MAX_TOPK && moe->top_k <= moe->n_experts &&
                   moe->d_ff_expert > 0);
    if (!sil_os_mem_can_alloc(sil_model_est_bytes_moe(cfg, use_moe ? moe : NULL), "sil_model_create_moe")) return NULL;
    SilModel* m = (SilModel*)calloc(1, sizeof(SilModel));
    if (!m) return NULL;
    m->cfg = *cfg;
    m->cfg.magic = SIL_MAGIC;
    m->cfg.version = SIL_VERSION;
    if (use_moe) m->moe = *moe;
    m->token_emb = (float*)sil_alloc_aligned((size_t)cfg->vocab_size * cfg->d_model * sizeof(float));
    m->rms_final = (float*)sil_alloc_aligned((size_t)cfg->d_model * sizeof(float));
    if (!m->token_emb || !m->rms_final) { sil_model_free(m); return NULL; }
    if (cfg->arch_flags & SIL_FLAG_ATTNRES) {
        m->attnres_final = (float*)sil_alloc_aligned((size_t)cfg->d_model * sizeof(float));
        if (!m->attnres_final) { sil_model_free(m); return NULL; }
        memset(m->attnres_final, 0, (size_t)cfg->d_model * sizeof(float));
    }
    sil_matrix_alloc(&m->lm_head, cfg->vocab_size, cfg->d_model, sil_lm_head_quant(cfg));
    if (!sil_matrix_is_valid(&m->lm_head)) { sil_model_free(m); return NULL; }
    m->layers = (SilLayer*)calloc((size_t)cfg->n_layers, sizeof(SilLayer));
    if (!m->layers) { sil_model_free(m); return NULL; }
    int32_t qdim  = cfg->n_heads * cfg->head_dim;
    int32_t kvdim = cfg->n_kv_heads * cfg->head_dim;
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        SilLayer* L = &m->layers[l];
        L->rms_att = (float*)sil_alloc_aligned((size_t)cfg->d_model * sizeof(float));
        L->rms_ffn = (float*)sil_alloc_aligned((size_t)cfg->d_model * sizeof(float));
        if (!L->rms_att || !L->rms_ffn) { sil_model_free(m); return NULL; }
        int32_t l_moe = (use_moe && l >= moe->first_moe_layer) ? 1 : 0;
        L->is_moe = l_moe;
        int32_t ffn_w = l_moe ? moe->d_ff_shared : cfg->d_ff;
        if (cfg->use_subln) {
            L->rms_sub_att = (float*)sil_alloc_aligned((size_t)qdim * sizeof(float));
            if (ffn_w > 0) L->rms_sub_ffn = (float*)sil_alloc_aligned((size_t)ffn_w * sizeof(float));
            if (!L->rms_sub_att || (ffn_w > 0 && !L->rms_sub_ffn)) { sil_model_free(m); return NULL; }
            for (int32_t i = 0; i < qdim; i++) L->rms_sub_att[i] = 1.0f;
            for (int32_t i = 0; i < ffn_w; i++) L->rms_sub_ffn[i] = 1.0f;
        }
        if (cfg->arch_flags & SIL_FLAG_ATTNRES) {
            L->attnres_att = (float*)sil_alloc_aligned((size_t)cfg->d_model * sizeof(float));
            L->attnres_ffn = (float*)sil_alloc_aligned((size_t)cfg->d_model * sizeof(float));
            if (!L->attnres_att || !L->attnres_ffn) { sil_model_free(m); return NULL; }
            memset(L->attnres_att, 0, (size_t)cfg->d_model * sizeof(float));
            memset(L->attnres_ffn, 0, (size_t)cfg->d_model * sizeof(float));
        }
        sil_matrix_alloc(&L->wq, qdim, cfg->d_model, cfg->quant_type);
        sil_matrix_alloc(&L->wk, kvdim, cfg->d_model, cfg->quant_type);
        sil_matrix_alloc(&L->wv, kvdim, cfg->d_model, cfg->quant_type);
        sil_matrix_alloc(&L->wo, cfg->d_model, qdim, cfg->quant_type);
        if (!sil_matrix_is_valid(&L->wq) || !sil_matrix_is_valid(&L->wk) ||
            !sil_matrix_is_valid(&L->wv) || !sil_matrix_is_valid(&L->wo)) {
            sil_model_free(m);
            return NULL;
        }
        if (ffn_w > 0) {
            sil_matrix_alloc(&L->w1, ffn_w, cfg->d_model, cfg->quant_type);
            sil_matrix_alloc(&L->w3, ffn_w, cfg->d_model, cfg->quant_type);
            sil_matrix_alloc(&L->w2, cfg->d_model, ffn_w, cfg->quant_type);
            if (!sil_matrix_is_valid(&L->w1) || !sil_matrix_is_valid(&L->w3) || !sil_matrix_is_valid(&L->w2)) {
                sil_model_free(m);
                return NULL;
            }
        }
        if (l_moe) {
            int32_t E = moe->n_experts;
            int32_t dfe = moe->d_ff_expert;
            L->router_w = (float*)sil_alloc_aligned((size_t)E * (size_t)cfg->d_model * sizeof(float));
            L->router_bias = (float*)sil_alloc_aligned((size_t)E * sizeof(float));
            L->exp_w1 = (SilMatrix*)calloc((size_t)E, sizeof(SilMatrix));
            L->exp_w3 = (SilMatrix*)calloc((size_t)E, sizeof(SilMatrix));
            L->exp_w2 = (SilMatrix*)calloc((size_t)E, sizeof(SilMatrix));
            if (!L->router_w || !L->router_bias || !L->exp_w1 || !L->exp_w3 || !L->exp_w2) {
                sil_model_free(m); return NULL;
            }
            memset(L->router_w, 0, (size_t)E * (size_t)cfg->d_model * sizeof(float));
            memset(L->router_bias, 0, (size_t)E * sizeof(float));
            for (int32_t e = 0; e < E; e++) {
                sil_matrix_alloc(&L->exp_w1[e], dfe, cfg->d_model, cfg->quant_type);
                sil_matrix_alloc(&L->exp_w3[e], dfe, cfg->d_model, cfg->quant_type);
                sil_matrix_alloc(&L->exp_w2[e], cfg->d_model, dfe, cfg->quant_type);
                if (!sil_matrix_is_valid(&L->exp_w1[e]) || !sil_matrix_is_valid(&L->exp_w3[e]) ||
                    !sil_matrix_is_valid(&L->exp_w2[e])) {
                    sil_model_free(m); return NULL;
                }
            }
        }
    }
    return m;
}

SilModel* sil_model_create(const SilConfig* cfg) {
    return sil_model_create_moe(cfg, NULL);
}

void sil_model_free(SilModel* m) {
    if (!m) return;
    sil_free_aligned(m->token_emb);
    sil_free_aligned(m->rms_final);
    sil_free_aligned(m->attnres_final);
    sil_matrix_free(&m->lm_head);
    if (m->layers) {
        for (int32_t l = 0; l < m->cfg.n_layers; l++) {
            SilLayer* L = &m->layers[l];
            sil_free_aligned(L->rms_att);
            sil_free_aligned(L->rms_ffn);
            sil_free_aligned(L->rms_sub_att);
            sil_free_aligned(L->rms_sub_ffn);
            sil_free_aligned(L->attnres_att);
            sil_free_aligned(L->attnres_ffn);
            sil_matrix_free(&L->wq);
            sil_matrix_free(&L->wk);
            sil_matrix_free(&L->wv);
            sil_matrix_free(&L->wo);
            sil_matrix_free(&L->w1);
            sil_matrix_free(&L->w3);
            sil_matrix_free(&L->w2);
            if (L->is_moe) {
                int32_t E = m->moe.n_experts;
                sil_free_aligned(L->router_w);
                sil_free_aligned(L->router_bias);
                if (L->exp_w1) { for (int32_t e = 0; e < E; e++) sil_matrix_free(&L->exp_w1[e]); free(L->exp_w1); }
                if (L->exp_w3) { for (int32_t e = 0; e < E; e++) sil_matrix_free(&L->exp_w3[e]); free(L->exp_w3); }
                if (L->exp_w2) { for (int32_t e = 0; e < E; e++) sil_matrix_free(&L->exp_w2[e]); free(L->exp_w2); }
            }
        }
        free(m->layers);
    }
    free(m);
}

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

static void bswap_cfg(SilConfig* c) {
    sil_bswap32_array((uint32_t*)c, sizeof(SilConfig) / 4u);
}

static int write_floats_le(FILE* f, const float* p, size_t n) {
    if (!sil_is_big_endian()) {
        return (fwrite(p, sizeof(float), n, f) == n) ? 0 : -1;
    }
    uint32_t tmp[256];
    for (size_t off = 0; off < n; off += 256u) {
        size_t chunk = (n - off > 256u) ? 256u : (n - off);
        memcpy(tmp, p + off, chunk * sizeof(uint32_t));
        sil_bswap32_array(tmp, chunk);
        if (fwrite(tmp, sizeof(uint32_t), chunk, f) != chunk) return -1;
    }
    return 0;
}

static int write_u16_le(FILE* f, const uint16_t* p, size_t n) {
    if (!sil_is_big_endian()) {
        return (fwrite(p, sizeof(uint16_t), n, f) == n) ? 0 : -1;
    }
    uint16_t tmp[512];
    for (size_t off = 0; off < n; off += 512u) {
        size_t chunk = (n - off > 512u) ? 512u : (n - off);
        memcpy(tmp, p + off, chunk * sizeof(uint16_t));
        sil_bswap16_array(tmp, chunk);
        if (fwrite(tmp, sizeof(uint16_t), chunk, f) != chunk) return -1;
    }
    return 0;
}

static int read_floats_le(FILE* f, float* p, size_t n) {
    if (fread(p, sizeof(float), n, f) != n) return -1;
    if (sil_is_big_endian()) sil_bswap32_array((uint32_t*)p, n);
    return 0;
}

static int read_u16_le(FILE* f, uint16_t* p, size_t n) {
    if (fread(p, sizeof(uint16_t), n, f) != n) return -1;
    if (sil_is_big_endian()) sil_bswap16_array(p, n);
    return 0;
}

static int write_matrix(FILE* f, const SilMatrix* m) {
    if (m->quant_type == SIL_QUANT_FP32) {
        return write_floats_le(f, m->f32, (size_t)m->rows * m->cols);
    } else if (m->quant_type == SIL_QUANT_FP16) {
        return write_u16_le(f, m->f16, (size_t)m->rows * m->cols);
    } else {
        if (fwrite(m->qs, 1, m->q_bytes, f) != m->q_bytes) return -1;
        if (write_u16_le(f, m->scales, m->s_count) != 0) return -1;
    }
    return 0;
}

static int read_matrix(FILE* f, SilMatrix* m) {
    if (m->quant_type == SIL_QUANT_FP32) {
        return read_floats_le(f, m->f32, (size_t)m->rows * m->cols);
    } else if (m->quant_type == SIL_QUANT_FP16) {
        return read_u16_le(f, m->f16, (size_t)m->rows * m->cols);
    } else {
        if (fread(m->qs, 1, m->q_bytes, f) != m->q_bytes) return -1;
        if (read_u16_le(f, m->scales, m->s_count) != 0) return -1;
    }
    return 0;
}

int sil_model_save(const SilModel* m, const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    SilConfig disk_cfg = m->cfg;
    if (sil_is_big_endian()) bswap_cfg(&disk_cfg);
    if (fwrite(&disk_cfg, sizeof(SilConfig), 1, f) != 1) { fclose(f); return -1; }
    if (m->cfg.arch_flags & SIL_FLAG_MOE) {
        SilMoeConfig disk_moe = m->moe;
        if (sil_is_big_endian()) sil_bswap32_array((uint32_t*)&disk_moe, sizeof(SilMoeConfig) / 4u);
        if (fwrite(&disk_moe, sizeof(SilMoeConfig), 1, f) != 1) { fclose(f); return -1; }
    }
    size_t emb_n = (size_t)m->cfg.vocab_size * m->cfg.d_model;
    int tied_fp16_head = ((m->cfg.arch_flags & SIL_FLAG_FP16_HEAD) != 0) && m->cfg.tied_embeddings;
    int tied_fp32_head = ((m->cfg.arch_flags & SIL_FLAG_FP32_HEAD) != 0) && m->cfg.tied_embeddings && !tied_fp16_head;
    if (tied_fp16_head) {
        if (write_u16_le(f, m->lm_head.f16, emb_n) != 0) { fclose(f); return -1; }
    } else {
        if (write_floats_le(f, m->token_emb, emb_n) != 0) { fclose(f); return -1; }
    }
    if (write_floats_le(f, m->rms_final, (size_t)m->cfg.d_model) != 0) { fclose(f); return -1; }
    if (m->cfg.arch_flags & SIL_FLAG_ATTNRES) {
        if (write_floats_le(f, m->attnres_final, (size_t)m->cfg.d_model) != 0) { fclose(f); return -1; }
    }
    if (!tied_fp16_head && !tied_fp32_head) {
        if (write_matrix(f, &m->lm_head) != 0) { fclose(f); return -1; }
    }
    for (int32_t l = 0; l < m->cfg.n_layers; l++) {
        const SilLayer* L = &m->layers[l];
        if (write_floats_le(f, L->rms_att, (size_t)m->cfg.d_model) != 0) { fclose(f); return -1; }
        if (write_floats_le(f, L->rms_ffn, (size_t)m->cfg.d_model) != 0) { fclose(f); return -1; }
        if (m->cfg.use_subln) {
            size_t qdim = (size_t)m->cfg.n_heads * m->cfg.head_dim;
            if (write_floats_le(f, L->rms_sub_att, qdim) != 0) { fclose(f); return -1; }
            if (L->rms_sub_ffn && L->w1.rows > 0) {
                if (write_floats_le(f, L->rms_sub_ffn, (size_t)L->w1.rows) != 0) { fclose(f); return -1; }
            }
        }
        if (m->cfg.arch_flags & SIL_FLAG_ATTNRES) {
            if (write_floats_le(f, L->attnres_att, (size_t)m->cfg.d_model) != 0) { fclose(f); return -1; }
            if (write_floats_le(f, L->attnres_ffn, (size_t)m->cfg.d_model) != 0) { fclose(f); return -1; }
        }
        if (write_matrix(f, &L->wq) != 0) { fclose(f); return -1; }
        if (write_matrix(f, &L->wk) != 0) { fclose(f); return -1; }
        if (write_matrix(f, &L->wv) != 0) { fclose(f); return -1; }
        if (write_matrix(f, &L->wo) != 0) { fclose(f); return -1; }
        if (L->w1.rows > 0) {
            if (write_matrix(f, &L->w1) != 0) { fclose(f); return -1; }
            if (write_matrix(f, &L->w3) != 0) { fclose(f); return -1; }
            if (write_matrix(f, &L->w2) != 0) { fclose(f); return -1; }
        }
        if (L->is_moe) {
            int32_t E = m->moe.n_experts;
            if (write_floats_le(f, L->router_w, (size_t)E * (size_t)m->cfg.d_model) != 0) { fclose(f); return -1; }
            if (write_floats_le(f, L->router_bias, (size_t)E) != 0) { fclose(f); return -1; }
            for (int32_t e = 0; e < E; e++) {
                if (write_matrix(f, &L->exp_w1[e]) != 0) { fclose(f); return -1; }
                if (write_matrix(f, &L->exp_w3[e]) != 0) { fclose(f); return -1; }
                if (write_matrix(f, &L->exp_w2[e]) != 0) { fclose(f); return -1; }
            }
        }
    }
    fclose(f);
    return 0;
}

SilModel* sil_model_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    SilConfig cfg;
    if (fread(&cfg, sizeof(SilConfig), 1, f) != 1) {
        fclose(f);
        return NULL;
    }
    if (sil_is_big_endian()) bswap_cfg(&cfg);
    if (cfg.magic != SIL_MAGIC || cfg.version != SIL_VERSION) {
        fclose(f);
        return NULL;
    }
    SilMoeConfig moe = {0};
    if (cfg.arch_flags & SIL_FLAG_MOE) {
        if (fread(&moe, sizeof(SilMoeConfig), 1, f) != 1) { fclose(f); return NULL; }
        if (sil_is_big_endian()) sil_bswap32_array((uint32_t*)&moe, sizeof(SilMoeConfig) / 4u);
    }
    SilModel* m = sil_model_create_moe(&cfg, (cfg.arch_flags & SIL_FLAG_MOE) ? &moe : NULL);
    if (!m) { fclose(f); return NULL; }
    size_t emb_n = (size_t)cfg.vocab_size * cfg.d_model;
    int tied_fp16_head = ((cfg.arch_flags & SIL_FLAG_FP16_HEAD) != 0) && cfg.tied_embeddings;
    int tied_fp32_head = ((cfg.arch_flags & SIL_FLAG_FP32_HEAD) != 0) && cfg.tied_embeddings && !tied_fp16_head;
    if (tied_fp16_head) {
        if (read_u16_le(f, m->lm_head.f16, emb_n) != 0) goto err;
        for (size_t i = 0; i < emb_n; i++) m->token_emb[i] = sil_fp16_to_fp32(m->lm_head.f16[i]);
    } else {
        if (read_floats_le(f, m->token_emb, emb_n) != 0) goto err;
    }
    if (read_floats_le(f, m->rms_final, (size_t)cfg.d_model) != 0) goto err;
    if (cfg.arch_flags & SIL_FLAG_ATTNRES) {
        if (read_floats_le(f, m->attnres_final, (size_t)cfg.d_model) != 0) goto err;
    }
    if (tied_fp16_head) {
        /* Already loaded into m->lm_head.f16 and upcast into m->token_emb */
    } else if (tied_fp32_head) {
        memcpy(m->lm_head.f32, m->token_emb, emb_n * sizeof(float));
    } else {
        if (read_matrix(f, &m->lm_head) != 0) goto err;
    }
    for (int32_t l = 0; l < cfg.n_layers; l++) {
        SilLayer* L = &m->layers[l];
        if (read_floats_le(f, L->rms_att, (size_t)cfg.d_model) != 0) goto err;
        if (read_floats_le(f, L->rms_ffn, (size_t)cfg.d_model) != 0) goto err;
        if (cfg.use_subln) {
            size_t qdim = (size_t)cfg.n_heads * cfg.head_dim;
            if (read_floats_le(f, L->rms_sub_att, qdim) != 0) goto err;
            if (L->rms_sub_ffn && L->w1.rows > 0) {
                if (read_floats_le(f, L->rms_sub_ffn, (size_t)L->w1.rows) != 0) goto err;
            }
        }
        if (cfg.arch_flags & SIL_FLAG_ATTNRES) {
            if (read_floats_le(f, L->attnres_att, (size_t)cfg.d_model) != 0) goto err;
            if (read_floats_le(f, L->attnres_ffn, (size_t)cfg.d_model) != 0) goto err;
        }
        if (read_matrix(f, &L->wq) != 0) goto err;
        if (read_matrix(f, &L->wk) != 0) goto err;
        if (read_matrix(f, &L->wv) != 0) goto err;
        if (read_matrix(f, &L->wo) != 0) goto err;
        if (L->w1.rows > 0) {
            if (read_matrix(f, &L->w1) != 0) goto err;
            if (read_matrix(f, &L->w3) != 0) goto err;
            if (read_matrix(f, &L->w2) != 0) goto err;
        }
        if (L->is_moe) {
            int32_t E = m->moe.n_experts;
            if (read_floats_le(f, L->router_w, (size_t)E * (size_t)cfg.d_model) != 0) goto err;
            if (read_floats_le(f, L->router_bias, (size_t)E) != 0) goto err;
            for (int32_t e = 0; e < E; e++) {
                if (read_matrix(f, &L->exp_w1[e]) != 0) goto err;
                if (read_matrix(f, &L->exp_w3[e]) != 0) goto err;
                if (read_matrix(f, &L->exp_w2[e]) != 0) goto err;
            }
        }
    }
    fclose(f);
    return m;
err:
    fclose(f);
    sil_model_free(m);
    return NULL;
}

static size_t mat_bytes(const SilMatrix* m) {
    if (m->rows <= 0 || m->cols <= 0) return 0;
    if (m->quant_type == SIL_QUANT_FP32) return (size_t)m->rows * m->cols * sizeof(float);
    if (m->quant_type == SIL_QUANT_FP16) return (size_t)m->rows * m->cols * sizeof(uint16_t);
    return (size_t)m->rows * (m->quant_type == SIL_QUANT_Q4_0 ? (size_t)(m->padded_cols / 2) : (size_t)(m->padded_cols / 5))
         + m->s_count * sizeof(uint16_t);
}

size_t sil_model_active_bytes(const SilModel* m) {
    size_t b = (size_t)m->cfg.d_model * sizeof(float) * 2; /* embed row + rms_final */
    if (m->cfg.arch_flags & SIL_FLAG_ATTNRES) b += (size_t)m->cfg.d_model * sizeof(float);
    b += mat_bytes(&m->lm_head);
    for (int32_t l = 0; l < m->cfg.n_layers; l++) {
        const SilLayer* L = &m->layers[l];
        b += (size_t)m->cfg.d_model * sizeof(float) * 2;
        if (m->cfg.use_subln) {
            b += (size_t)(m->cfg.n_heads * m->cfg.head_dim + (L->w1.rows > 0 ? L->w1.rows : 0)) * sizeof(float);
        }
        if (m->cfg.arch_flags & SIL_FLAG_ATTNRES) {
            b += (size_t)m->cfg.d_model * sizeof(float) * 2u;
        }
        b += mat_bytes(&L->wq) + mat_bytes(&L->wk) + mat_bytes(&L->wv) + mat_bytes(&L->wo);
        if (L->w1.rows > 0) b += mat_bytes(&L->w1) + mat_bytes(&L->w3) + mat_bytes(&L->w2);
        if (L->is_moe) {
            b += ((size_t)m->moe.n_experts * (size_t)m->cfg.d_model + (size_t)m->moe.n_experts) * sizeof(float);
            b += (size_t)m->moe.top_k * (mat_bytes(&L->exp_w1[0]) + mat_bytes(&L->exp_w3[0]) + mat_bytes(&L->exp_w2[0]));
        }
    }
    return b;
}

size_t sil_kv_cache_bytes(const SilConfig* c, SilKvType kv_type) {
    if (!c) return 0;
    size_t kv_dim = (size_t)c->n_kv_heads * (size_t)c->head_dim;
    size_t slots = (size_t)c->n_layers * (size_t)c->max_seq_len;
    if (kv_type == SIL_KV_FP16) {
        return 2u * slots * kv_dim * sizeof(uint16_t);
    } else if (kv_type == SIL_KV_INT8) {
        return 2u * slots * (kv_dim * sizeof(int8_t) + (size_t)c->n_kv_heads * sizeof(float));
    }
    return 2u * slots * kv_dim * sizeof(float);
}

const char* sil_quant_name(int32_t q) {
    switch (q) {
        case SIL_QUANT_FP32: return "FP32";
        case SIL_QUANT_FP16: return "FP16";
        case SIL_QUANT_Q4_0: return "Q4_0";
        case SIL_QUANT_T158: return "T158-TMAC";
        default: return "UNKNOWN";
    }
}

const char* sil_kv_name(SilKvType kv_type) {
    switch (kv_type) {
        case SIL_KV_FP32: return "fp32";
        case SIL_KV_FP16: return "fp16";
        case SIL_KV_INT8: return "int8";
        default: return "unknown";
    }
}

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t kv_type;
    uint32_t n_tokens;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t flags;
    uint64_t prefix_hash;
    uint8_t  reserved[16];
} SilKvSnapshotHdr;

uint64_t sil_hash_tokens_fnv1a(const int32_t* tokens, int32_t n_tokens) {
    uint64_t h = 14695981039346656037ULL;
    if (!tokens || n_tokens <= 0) return h;
    for (int32_t i = 0; i < n_tokens; i++) {
        uint32_t t = (uint32_t)tokens[i];
        for (int b = 0; b < 4; b++) {
            h ^= (uint64_t)((t >> (b * 8)) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

static size_t kv_elem_bytes(SilKvType kv_type) {
    if (kv_type == SIL_KV_FP16) return sizeof(uint16_t);
    if (kv_type == SIL_KV_INT8) return sizeof(int8_t);
    return sizeof(float);
}

int sil_kv_snapshot_write(const char* path, const SilConfig* cfg, SilKvType kv_type,
                          int32_t n_tokens, uint64_t prefix_hash,
                          const void* k_buf, const void* v_buf,
                          const float* k_scales, const float* v_scales) {
    if (!path || !cfg || !k_buf || !v_buf) return -1;
    if (n_tokens < 0 || n_tokens > cfg->max_seq_len) return -1;
    if (kv_type == SIL_KV_INT8 && (!k_scales || !v_scales)) return -1;

    FILE* f = fopen(path, "wb");
    if (!f) return -1;

    SilKvSnapshotHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = SIL_KV_MAGIC;
    hdr.version = SIL_KV_VERSION;
    hdr.n_layers = (uint32_t)cfg->n_layers;
    hdr.n_kv_heads = (uint32_t)cfg->n_kv_heads;
    hdr.head_dim = (uint32_t)cfg->head_dim;
    hdr.kv_type = (uint32_t)kv_type;
    hdr.n_tokens = (uint32_t)n_tokens;
    hdr.vocab_size = (uint32_t)cfg->vocab_size;
    hdr.d_model = (uint32_t)cfg->d_model;
    hdr.flags = (uint32_t)cfg->arch_flags;
    hdr.prefix_hash = prefix_hash;
    if (fwrite(&hdr, sizeof(hdr), 1, f) != 1) { fclose(f); return -1; }

    size_t elem_sz = kv_elem_bytes(kv_type);
    size_t kv_dim = (size_t)cfg->n_kv_heads * (size_t)cfg->head_dim;
    size_t layer_kv_bytes = (size_t)cfg->max_seq_len * kv_dim * elem_sz;
    size_t slice_kv_bytes = (size_t)n_tokens * kv_dim * elem_sz;
    size_t layer_sc_n = (size_t)cfg->max_seq_len * (size_t)cfg->n_kv_heads;
    size_t slice_sc_n = (size_t)n_tokens * (size_t)cfg->n_kv_heads;

    const uint8_t* kp = (const uint8_t*)k_buf;
    const uint8_t* vp = (const uint8_t*)v_buf;
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        if (slice_kv_bytes > 0) {
            if (fwrite(kp + (size_t)l * layer_kv_bytes, 1, slice_kv_bytes, f) != slice_kv_bytes) { fclose(f); return -1; }
            if (fwrite(vp + (size_t)l * layer_kv_bytes, 1, slice_kv_bytes, f) != slice_kv_bytes) { fclose(f); return -1; }
            if (kv_type == SIL_KV_INT8) {
                if (fwrite(k_scales + (size_t)l * layer_sc_n, sizeof(float), slice_sc_n, f) != slice_sc_n) { fclose(f); return -1; }
                if (fwrite(v_scales + (size_t)l * layer_sc_n, sizeof(float), slice_sc_n, f) != slice_sc_n) { fclose(f); return -1; }
            }
        }
    }
    if (fclose(f) != 0) return -1;
    return 0;
}

int sil_kv_snapshot_read(const char* path, const SilConfig* cfg, SilKvType kv_type,
                         int32_t* out_n_tokens, uint64_t* out_prefix_hash,
                         void* k_buf, void* v_buf,
                         float* k_scales, float* v_scales) {
    if (!path || !cfg || !k_buf || !v_buf) return -1;
    if (kv_type == SIL_KV_INT8 && (!k_scales || !v_scales)) return -1;

    FILE* f = fopen(path, "rb");
    if (!f) return -1;

    SilKvSnapshotHdr hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1) { fclose(f); return -1; }
    if (hdr.magic != SIL_KV_MAGIC || hdr.version != SIL_KV_VERSION) { fclose(f); return -1; }
    if (hdr.n_layers != (uint32_t)cfg->n_layers ||
        hdr.n_kv_heads != (uint32_t)cfg->n_kv_heads ||
        hdr.head_dim != (uint32_t)cfg->head_dim ||
        hdr.kv_type != (uint32_t)kv_type ||
        hdr.vocab_size != (uint32_t)cfg->vocab_size ||
        hdr.d_model != (uint32_t)cfg->d_model ||
        hdr.flags != (uint32_t)cfg->arch_flags ||
        hdr.n_tokens > (uint32_t)cfg->max_seq_len) {
        fclose(f);
        return -1;
    }

    int32_t n_tokens = (int32_t)hdr.n_tokens;
    size_t elem_sz = kv_elem_bytes(kv_type);
    size_t kv_dim = (size_t)cfg->n_kv_heads * (size_t)cfg->head_dim;
    size_t layer_kv_bytes = (size_t)cfg->max_seq_len * kv_dim * elem_sz;
    size_t slice_kv_bytes = (size_t)n_tokens * kv_dim * elem_sz;
    size_t layer_sc_n = (size_t)cfg->max_seq_len * (size_t)cfg->n_kv_heads;
    size_t slice_sc_n = (size_t)n_tokens * (size_t)cfg->n_kv_heads;

    uint8_t* kp = (uint8_t*)k_buf;
    uint8_t* vp = (uint8_t*)v_buf;
    for (int32_t l = 0; l < cfg->n_layers; l++) {
        if (slice_kv_bytes > 0) {
            if (fread(kp + (size_t)l * layer_kv_bytes, 1, slice_kv_bytes, f) != slice_kv_bytes) { fclose(f); return -1; }
            if (fread(vp + (size_t)l * layer_kv_bytes, 1, slice_kv_bytes, f) != slice_kv_bytes) { fclose(f); return -1; }
            if (kv_type == SIL_KV_INT8) {
                if (fread(k_scales + (size_t)l * layer_sc_n, sizeof(float), slice_sc_n, f) != slice_sc_n) { fclose(f); return -1; }
                if (fread(v_scales + (size_t)l * layer_sc_n, sizeof(float), slice_sc_n, f) != slice_sc_n) { fclose(f); return -1; }
            }
        }
    }
    fclose(f);
    if (out_n_tokens) *out_n_tokens = n_tokens;
    if (out_prefix_hash) *out_prefix_hash = hdr.prefix_hash;
    return 0;
}
