#include "compat/gguf_internal.h"

int gguf_read_exact(FILE* f, void* dst, size_t n) {
    return (n == 0 || fread(dst, 1, n, f) == n) ? 0 : -1;
}

int gguf_read_u32(FILE* f, uint32_t* v) { return gguf_read_exact(f, v, 4); }
int gguf_read_u64(FILE* f, uint64_t* v) { return gguf_read_exact(f, v, 8); }

char* gguf_read_str(FILE* f, uint64_t* out_len) {
    uint64_t len = 0;
    if (gguf_read_u64(f, &len) != 0 || len > 16777216ULL) return NULL;
    char* s = (char*)malloc((size_t)len + 1u);
    if (!s) return NULL;
    if (len > 0 && gguf_read_exact(f, s, (size_t)len) != 0) { free(s); return NULL; }
    s[len] = '\0';
    if (out_len) *out_len = len;
    return s;
}

int gguf_skip_val(FILE* f, uint32_t vtype) {
    switch (vtype) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            return sil_fseek64(f, 1, SEEK_CUR);
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            return sil_fseek64(f, 2, SEEK_CUR);
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            return sil_fseek64(f, 4, SEEK_CUR);
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            return sil_fseek64(f, 8, SEEK_CUR);
        case GGUF_TYPE_STRING: {
            uint64_t len = 0;
            if (gguf_read_u64(f, &len) != 0) return -1;
            return sil_fseek64(f, (int64_t)len, SEEK_CUR);
        }
        case GGUF_TYPE_ARRAY: {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (gguf_read_u32(f, &et) != 0 || gguf_read_u64(f, &cnt) != 0) return -1;
            if (et == GGUF_TYPE_UINT8 || et == GGUF_TYPE_INT8 || et == GGUF_TYPE_BOOL) return sil_fseek64(f, (int64_t)cnt, SEEK_CUR);
            if (et == GGUF_TYPE_UINT16 || et == GGUF_TYPE_INT16) return sil_fseek64(f, (int64_t)cnt * 2, SEEK_CUR);
            if (et == GGUF_TYPE_UINT32 || et == GGUF_TYPE_INT32 || et == GGUF_TYPE_FLOAT32) return sil_fseek64(f, (int64_t)cnt * 4, SEEK_CUR);
            if (et == GGUF_TYPE_UINT64 || et == GGUF_TYPE_INT64 || et == GGUF_TYPE_FLOAT64) return sil_fseek64(f, (int64_t)cnt * 8, SEEK_CUR);
            for (uint64_t i = 0; i < cnt; i++) {
                if (gguf_skip_val(f, et) != 0) return -1;
            }
            return 0;
        }
        default:
            return -1;
    }
}

int gguf_read_scalar_int64(FILE* f, uint32_t vt, int64_t* out) {
    uint8_t u8; int8_t i8; uint16_t u16; int16_t i16;
    uint32_t u32; int32_t i32; uint64_t u64; int64_t i64;
    switch (vt) {
        case GGUF_TYPE_UINT8:  if (gguf_read_exact(f, &u8, 1)) return -1; *out = u8; return 0;
        case GGUF_TYPE_INT8:   if (gguf_read_exact(f, &i8, 1)) return -1; *out = i8; return 0;
        case GGUF_TYPE_BOOL:   if (gguf_read_exact(f, &u8, 1)) return -1; *out = u8 ? 1 : 0; return 0;
        case GGUF_TYPE_UINT16: if (gguf_read_exact(f, &u16, 2)) return -1; *out = u16; return 0;
        case GGUF_TYPE_INT16:  if (gguf_read_exact(f, &i16, 2)) return -1; *out = i16; return 0;
        case GGUF_TYPE_UINT32: if (gguf_read_exact(f, &u32, 4)) return -1; *out = (int64_t)u32; return 0;
        case GGUF_TYPE_INT32:  if (gguf_read_exact(f, &i32, 4)) return -1; *out = i32; return 0;
        case GGUF_TYPE_UINT64: if (gguf_read_exact(f, &u64, 8)) return -1; *out = (int64_t)u64; return 0;
        case GGUF_TYPE_INT64:  if (gguf_read_exact(f, &i64, 8)) return -1; *out = i64; return 0;
        default: return -1;
    }
}

int gguf_read_scalar_f32(FILE* f, uint32_t vt, float* out) {
    if (vt == GGUF_TYPE_FLOAT32) return gguf_read_exact(f, out, 4);
    if (vt == GGUF_TYPE_FLOAT64) {
        double d = 0.0;
        if (gguf_read_exact(f, &d, 8) != 0) return -1;
        *out = (float)d;
        return 0;
    }
    return -1;
}


int gguf_ggml_type_sizes(uint32_t t, int32_t* block_size, size_t* type_size) {
    switch (t) {
        case GGML_T_F32:  *block_size = 1;   *type_size = 4;   return 0;
        case GGML_T_F16:  *block_size = 1;   *type_size = 2;   return 0;
        case GGML_T_BF16: *block_size = 1;   *type_size = 2;   return 0;
        case GGML_T_Q4_0: *block_size = 32;  *type_size = 18;  return 0;
        case GGML_T_Q4_1: *block_size = 32;  *type_size = 20;  return 0;
        case GGML_T_Q5_0: *block_size = 32;  *type_size = 22;  return 0;
        case GGML_T_Q5_1: *block_size = 32;  *type_size = 24;  return 0;
        case GGML_T_Q8_0: *block_size = 32;  *type_size = 34;  return 0;
        case GGML_T_Q4_K: *block_size = 256; *type_size = 144; return 0;
        case GGML_T_Q5_K: *block_size = 256; *type_size = 176; return 0;
        case GGML_T_Q6_K: *block_size = 256; *type_size = 210; return 0;
        default: return -1;
    }
}

static uint16_t rd_u16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static uint32_t rd_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

int gguf_dequant_row(uint32_t t, const uint8_t* src, int32_t cols, float* dst) {
    switch (t) {
        case GGML_T_F32:
            memcpy(dst, src, (size_t)cols * sizeof(float));
            return 0;
        case GGML_T_F16:
            for (int32_t i = 0; i < cols; i++) dst[i] = sil_fp16_to_fp32(rd_u16(src + (size_t)i * 2u));
            return 0;
        case GGML_T_BF16:
            for (int32_t i = 0; i < cols; i++) {
                uint32_t v = ((uint32_t)rd_u16(src + (size_t)i * 2u)) << 16;
                memcpy(&dst[i], &v, 4);
            }
            return 0;
        case GGML_T_Q4_0: {
            int32_t nb = cols / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t* bp = src + (size_t)b * 18u;
                float d = sil_fp16_to_fp32(rd_u16(bp));
                const uint8_t* qs = bp + 2;
                float* out = dst + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    int x0 = (int)(qs[j] & 0x0Fu) - 8;
                    int x1 = (int)(qs[j] >> 4) - 8;
                    out[j]      = (float)x0 * d;
                    out[j + 16] = (float)x1 * d;
                }
            }
            return 0;
        }
        case GGML_T_Q4_1: {
            int32_t nb = cols / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t* bp = src + (size_t)b * 20u;
                float d = sil_fp16_to_fp32(rd_u16(bp));
                float m = sil_fp16_to_fp32(rd_u16(bp + 2));
                const uint8_t* qs = bp + 4;
                float* out = dst + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    out[j]      = (float)(qs[j] & 0x0Fu) * d + m;
                    out[j + 16] = (float)(qs[j] >> 4) * d + m;
                }
            }
            return 0;
        }
        case GGML_T_Q5_0: {
            int32_t nb = cols / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t* bp = src + (size_t)b * 22u;
                float d = sil_fp16_to_fp32(rd_u16(bp));
                uint32_t qh = rd_u32(bp + 2);
                const uint8_t* qs = bp + 6;
                float* out = dst + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    uint8_t xh_0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                    uint8_t xh_1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                    int32_t x0 = (int32_t)((qs[j] & 0x0Fu) | xh_0) - 16;
                    int32_t x1 = (int32_t)((qs[j] >> 4) | xh_1) - 16;
                    out[j]      = (float)x0 * d;
                    out[j + 16] = (float)x1 * d;
                }
            }
            return 0;
        }
        case GGML_T_Q5_1: {
            int32_t nb = cols / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t* bp = src + (size_t)b * 24u;
                float d = sil_fp16_to_fp32(rd_u16(bp));
                float m = sil_fp16_to_fp32(rd_u16(bp + 2));
                uint32_t qh = rd_u32(bp + 4);
                const uint8_t* qs = bp + 8;
                float* out = dst + (size_t)b * 32u;
                for (int j = 0; j < 16; j++) {
                    uint8_t xh_0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
                    uint8_t xh_1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
                    int32_t x0 = (int32_t)((qs[j] & 0x0Fu) | xh_0);
                    int32_t x1 = (int32_t)((qs[j] >> 4) | xh_1);
                    out[j]      = (float)x0 * d + m;
                    out[j + 16] = (float)x1 * d + m;
                }
            }
            return 0;
        }
        case GGML_T_Q8_0: {
            int32_t nb = cols / 32;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t* bp = src + (size_t)b * 34u;
                float d = sil_fp16_to_fp32(rd_u16(bp));
                const int8_t* qs = (const int8_t*)(bp + 2);
                float* out = dst + (size_t)b * 32u;
                for (int j = 0; j < 32; j++) out[j] = (float)qs[j] * d;
            }
            return 0;
        }
        case GGML_T_Q4_K: {
            int32_t nb = cols / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t* bp = src + (size_t)b * 144u;
                float d    = sil_fp16_to_fp32(rd_u16(bp + 0));
                float dmin = sil_fp16_to_fp32(rd_u16(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* q = bp + 16;
                float* y = dst + (size_t)b * 256u;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, &sc, &m);
                    float d1 = d * (float)sc, m1 = dmin * (float)m;
                    get_scale_min_k4(is + 1, scales, &sc, &m);
                    float d2 = d * (float)sc, m2 = dmin * (float)m;
                    for (int l = 0; l < 32; l++) y[l]      = d1 * (float)(q[l] & 0x0Fu) - m1;
                    for (int l = 0; l < 32; l++) y[l + 32] = d2 * (float)(q[l] >> 4)     - m2;
                    y += 64;
                    q += 32;
                    is += 2;
                }
            }
            return 0;
        }
        case GGML_T_Q5_K: {
            int32_t nb = cols / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t* bp = src + (size_t)b * 176u;
                float d    = sil_fp16_to_fp32(rd_u16(bp + 0));
                float dmin = sil_fp16_to_fp32(rd_u16(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* qh = bp + 16;
                const uint8_t* ql = bp + 48;
                float* y = dst + (size_t)b * 256u;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, scales, &sc, &m);
                    float d1 = d * (float)sc, m1 = dmin * (float)m;
                    get_scale_min_k4(is + 1, scales, &sc, &m);
                    float d2 = d * (float)sc, m2 = dmin * (float)m;
                    for (int l = 0; l < 32; l++) {
                        int32_t qv = (int32_t)(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                        y[l] = d1 * (float)qv - m1;
                    }
                    for (int l = 0; l < 32; l++) {
                        int32_t qv = (int32_t)(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                        y[l + 32] = d2 * (float)qv - m2;
                    }
                    y += 64;
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return 0;
        }
        case GGML_T_Q6_K: {
            int32_t nb = cols / 256;
            for (int32_t b = 0; b < nb; b++) {
                const uint8_t* bp = src + (size_t)b * 210u;
                const uint8_t* ql = bp + 0;
                const uint8_t* qh = bp + 128;
                const int8_t*  sc = (const int8_t*)(bp + 192);
                float d = sil_fp16_to_fp32(rd_u16(bp + 208));
                float* y = dst + (size_t)b * 256u;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int32_t q1 = (int32_t)((ql[l + 0]  & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        int32_t q2 = (int32_t)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        int32_t q3 = (int32_t)((ql[l + 0]  >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        int32_t q4 = (int32_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                        y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                        y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                        y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                    y  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return 0;
        }
        default:
            return -1;
    }
}

void gguf_quantize_f32_row_to_sil(const float* row, int32_t cols, int32_t dst_r, SilMatrix* dst) {
    if (dst->quant_type == SIL_QUANT_FP32) {
        memcpy(dst->f32 + (size_t)dst_r * cols, row, (size_t)cols * sizeof(float));
        return;
    }
    if (dst->quant_type == SIL_QUANT_Q4_0) {
        int32_t pcols = dst->padded_cols;
        int32_t nb = pcols / 32;
        int32_t row_qbytes = pcols / 2;
        uint8_t*  qrow = dst->qs + (size_t)dst_r * row_qbytes;
        uint16_t* srow = dst->scales + (size_t)dst_r * nb;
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
        return;
    }
    if (dst->quant_type == SIL_QUANT_T158) {
        int32_t pcols = dst->padded_cols;
        int32_t row_qbytes = pcols / 5;
        uint8_t* qrow = dst->qs + (size_t)dst_r * row_qbytes;
        double sum_abs = 0.0;
        for (int32_t c = 0; c < cols; c++) sum_abs += fabsf(row[c]);
        float gamma = (float)(sum_abs / (double)cols);
        if (gamma < 1e-7f) gamma = 1e-7f;
        uint16_t gh = sil_fp32_to_fp16(gamma);
        float g_quant = sil_fp16_to_fp32(gh);
        if (g_quant < 1e-7f) g_quant = 1e-7f;
        float inv_g = 1.0f / g_quant;
        dst->scales[dst_r] = gh;
        for (int32_t c = 0; c < pcols; c += 5) {
            uint32_t code = 0;
            uint32_t mul = 1;
            for (int32_t k = 0; k < 5; k++) {
                int trit = 1;
                if (c + k < cols) {
                    float v = row[c + k] * inv_g;
                    if (v > 0.5f) trit = 2;
                    else if (v < -0.5f) trit = 0;
                }
                code += (uint32_t)trit * mul;
                mul *= 3u;
            }
            qrow[c / 5] = (uint8_t)code;
        }
    }
}

void gguf_repack_q4_0_row(const uint8_t* src, int32_t cols, int32_t dst_r, SilMatrix* dst) {
    int32_t pcols = dst->padded_cols;
    int32_t nb_src = cols / 32;
    int32_t nb_dst = pcols / 32;
    int32_t row_qbytes = pcols / 2;
    uint8_t*  qrow = dst->qs + (size_t)dst_r * row_qbytes;
    uint16_t* srow = dst->scales + (size_t)dst_r * nb_dst;
    for (int32_t b = 0; b < nb_src; b++) {
        const uint8_t* bp = src + (size_t)b * 18u;
        srow[b] = rd_u16(bp);
        const uint8_t* qs = bp + 2;
        uint8_t nibs[32];
        for (int j = 0; j < 16; j++) {
            nibs[j]      = (uint8_t)(qs[j] & 0x0Fu);
            nibs[j + 16] = (uint8_t)(qs[j] >> 4);
        }
        uint8_t* dq = qrow + (size_t)b * 16u;
        for (int k = 0; k < 16; k++) {
            dq[k] = (uint8_t)((nibs[2 * k] & 0x0Fu) | ((nibs[2 * k + 1] & 0x0Fu) << 4));
        }
    }
    for (int32_t b = nb_src; b < nb_dst; b++) {
        srow[b] = 0;
        memset(qrow + (size_t)b * 16u, 0x88, 16u);
    }
}

