#include "core/silicon_format_internal.h"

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
