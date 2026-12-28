#include "core/silicon_format_internal.h"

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
        m->q_bytes = sil_align_up((size_t)rows * (size_t)cols * sizeof(float), 128);
        m->f32 = (float*)sil_alloc_aligned(m->q_bytes);
    } else if (quant_type == SIL_QUANT_FP16) {
        m->padded_cols = cols;
        m->q_bytes = sil_align_up((size_t)rows * (size_t)cols * sizeof(uint16_t), 128);
        m->f16 = (uint16_t*)sil_alloc_aligned(m->q_bytes);
    } else if (quant_type == SIL_QUANT_Q4_0) {
        m->padded_cols = (int32_t)sil_align_up((size_t)cols, 32);
        size_t raw_q = (size_t)rows * (size_t)(m->padded_cols / 2);
        size_t raw_s = (size_t)rows * (size_t)(m->padded_cols / 32);
        m->q_bytes = sil_align_up(raw_q, 128);
        m->s_count = sil_align_up(raw_s, 64);
        m->qs = (uint8_t*)sil_alloc_aligned(m->q_bytes);
        m->scales = (uint16_t*)sil_alloc_aligned(m->s_count * sizeof(uint16_t));
    } else if (quant_type == SIL_QUANT_T158) {
        m->padded_cols = (int32_t)(((size_t)cols + 79) / 80) * 80;
        size_t raw_q = (size_t)rows * (size_t)(m->padded_cols / 5);
        size_t raw_s = (size_t)rows;
        m->q_bytes = sil_align_up(raw_q, 128);
        m->s_count = sil_align_up(raw_s, 64);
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

int sil_matrix_is_valid(const SilMatrix* m) {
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

size_t sil_matrix_est_bytes(int32_t rows, int32_t cols, int32_t quant_type) {
    if (rows <= 0 || cols <= 0) return 0;
    if (quant_type == SIL_QUANT_FP32) {
        return sil_align_up((size_t)rows * (size_t)cols * sizeof(float), 128);
    } else if (quant_type == SIL_QUANT_FP16) {
        return sil_align_up((size_t)rows * (size_t)cols * sizeof(uint16_t), 128);
    } else if (quant_type == SIL_QUANT_Q4_0) {
        int32_t pcols = (int32_t)sil_align_up((size_t)cols, 32);
        return sil_align_up((size_t)rows * (size_t)(pcols / 2), 128) +
               sil_align_up((size_t)rows * (size_t)(pcols / 32), 64) * sizeof(uint16_t);
    } else if (quant_type == SIL_QUANT_T158) {
        int32_t pcols = (int32_t)(((size_t)cols + 79) / 80) * 80;
        return sil_align_up((size_t)rows * (size_t)(pcols / 5), 128) +
               sil_align_up((size_t)rows, 64) * sizeof(uint16_t);
    }
    return 0;
}

size_t sil_model_est_bytes_moe(const SilConfig* cfg, const SilMoeConfig* moe) {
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

