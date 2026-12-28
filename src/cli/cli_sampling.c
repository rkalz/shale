#include "cli/cli_internal.h"

double wall_sec(void) {
    return sil_now_sec();
}

typedef struct {
    int32_t id;
    float   p;
} SampleCand;

static int cmp_cand_desc(const void* a, const void* b) {
    float pa = ((const SampleCand*)a)->p;
    float pb = ((const SampleCand*)b)->p;
    return (pb > pa) - (pb < pa);
}

int32_t sample_logits(float* logits, int32_t V, float temp, float top_p, float min_p, float rep_pen,
                             const int32_t* history, int hist_len, int no_rep_n, uint32_t* rng) {
    if (no_rep_n >= 2 && history && hist_len >= no_rep_n) {
        int ctx_n = no_rep_n - 1;
        int32_t* banned = (int32_t*)malloc((size_t)hist_len * sizeof(int32_t));
        int nb = 0;
        for (int i = 0; i + no_rep_n <= hist_len; i++) {
            int match = 1;
            for (int k = 0; k < ctx_n; k++) {
                if (history[i + k] != history[hist_len - ctx_n + k]) { match = 0; break; }
            }
            if (match) {
                int32_t cand = history[i + ctx_n];
                int dup = 0;
                for (int b = 0; b < nb; b++) if (banned[b] == cand) { dup = 1; break; }
                if (!dup && cand >= 0 && cand < V) banned[nb++] = cand;
            }
        }
        if (banned && nb > 0 && nb < V) {
            for (int b = 0; b < nb; b++) logits[banned[b]] = -1e30f;
        }
        free(banned);
    }
    if (rep_pen > 1.0001f && history && hist_len > 0) {
        int start = (hist_len > 64) ? (hist_len - 64) : 0;
        for (int i = start; i < hist_len; i++) {
            int32_t t = history[i];
            if (t < 0 || t >= V) continue;
            int dup = 0;
            for (int j = start; j < i; j++) {
                if (history[j] == t) { dup = 1; break; }
            }
            if (!dup) {
                logits[t] = (logits[t] > 0.0f) ? (logits[t] / rep_pen) : (logits[t] * rep_pen);
            }
        }
    }
    if (temp <= 1e-5f) {
        int32_t bi = 0; float bv = logits[0];
        for (int32_t i = 1; i < V; i++) if (logits[i] > bv) { bv = logits[i]; bi = i; }
        return bi;
    }
    float mx = logits[0];
    for (int32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0.0;
    float* probs = (float*)malloc((size_t)V * sizeof(float));
    float max_p = 0.0f;
    for (int32_t i = 0; i < V; i++) {
        float p = expf((logits[i] - mx) / temp);
        probs[i] = p;
        sum += p;
        if (p > max_p) max_p = p;
    }
    float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
    float eff_min_p = (min_p > 0.0f) ? ((min_p > 0.99f) ? 0.99f : min_p) : 1e-4f;
    float p_thresh = (max_p * inv_sum) * eff_min_p;
    SampleCand* cands = (SampleCand*)malloc((size_t)V * sizeof(SampleCand));
    int nc = 0;
    for (int32_t i = 0; i < V; i++) {
        float pn = probs[i] * inv_sum;
        if (pn >= p_thresh) {
            cands[nc].id = i;
            cands[nc].p  = pn;
            nc++;
        }
    }
    if (nc == 0) {
        int32_t bi = 0; float bv = logits[0];
        for (int32_t i = 1; i < V; i++) if (logits[i] > bv) { bv = logits[i]; bi = i; }
        free(cands);
        free(probs);
        return bi;
    }
    qsort(cands, (size_t)nc, sizeof(SampleCand), cmp_cand_desc);

    float limit = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    double kept_sum = 0.0;
    int kept = 0;
    for (int i = 0; i < nc; i++) {
        kept_sum += cands[i].p;
        kept++;
        if (kept >= 1 && (float)kept_sum >= limit) break;
    }

    *rng ^= *rng << 13; *rng ^= *rng >> 17; *rng ^= *rng << 5;
    double r = ((double)(*rng & 0xFFFFFFu) / (double)0x1000000u) * kept_sum;
    double cdf = 0.0;
    int32_t sel = cands[kept - 1].id;
    for (int i = 0; i < kept; i++) {
        cdf += cands[i].p;
        if (cdf >= r) { sel = cands[i].id; break; }
    }
    free(cands);
    free(probs);
    return sel;
}


void sil_tok_map_close(SilTokMap* tm) {
    if (!tm) return;
    if (tm->is_mmap) sil_mmap_close(&tm->mf);
    if (tm->owned) free(tm->owned);
    memset(tm, 0, sizeof(*tm));
}

int load_tok_cache_mmap(const char* path, int32_t expect_vocab, SilTokMap* out) {
    memset(out, 0, sizeof(*out));
    if (sil_mmap_open(path, &out->mf) == 0 && out->mf.size >= 24ULL) {
        uint32_t hdr[4] = {0};
        uint64_t n_tok = 0;
        memcpy(hdr, out->mf.data, 16);
        memcpy(&n_tok, out->mf.data + 16, 8);
        if (hdr[0] == SIL_TOK_MAGIC && hdr[1] == SIL_TOK_VERSION && (int32_t)hdr[2] == expect_vocab &&
            (hdr[3] == 2u || hdr[3] == 4u) && n_tok > 0ULL &&
            out->mf.size == 24ULL + n_tok * (uint64_t)hdr[3]) {
            out->n_tok = n_tok;
            out->is_mmap = 1;
            if (hdr[3] == 2u) out->u16 = (const uint16_t*)(out->mf.data + 24);
            else              out->i32 = (const int32_t*)(out->mf.data + 24);
            return 0;
        }
        sil_mmap_close(&out->mf);
        return -1;
    }
    /* Portable fallback (non-mmap platforms) */
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[4] = {0};
    uint64_t n_tok = 0;
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || fread(&n_tok, sizeof(uint64_t), 1, f) != 1 ||
        hdr[0] != SIL_TOK_MAGIC || hdr[1] != SIL_TOK_VERSION || (int32_t)hdr[2] == 0 ||
        (int32_t)hdr[2] != expect_vocab || (hdr[3] != 2u && hdr[3] != 4u) ||
        n_tok == 0u || n_tok > 2000000000ULL) {
        fclose(f);
        return -1;
    }
    int32_t* ids = (int32_t*)malloc((size_t)n_tok * sizeof(int32_t));
    if (!ids) { fclose(f); return -1; }
    if (hdr[3] == 2u) {
        size_t chunk = 65536u;
        uint16_t* tmp = (uint16_t*)malloc(chunk * sizeof(uint16_t));
        size_t pos = 0;
        while (pos < (size_t)n_tok) {
            size_t want = ((size_t)n_tok - pos < chunk) ? ((size_t)n_tok - pos) : chunk;
            if (!tmp || fread(tmp, sizeof(uint16_t), want, f) != want) {
                free(tmp); free(ids); fclose(f); return -1;
            }
            for (size_t i = 0; i < want; i++) ids[pos + i] = (int32_t)tmp[i];
            pos += want;
        }
        free(tmp);
    } else {
        if (fread(ids, sizeof(int32_t), (size_t)n_tok, f) != (size_t)n_tok) {
            free(ids); fclose(f); return -1;
        }
    }
    fclose(f);
    out->owned = ids;
    out->i32 = ids;
    out->n_tok = n_tok;
    return 0;
}

int load_loss_cache_mmap(const char* path, int32_t expect_vocab, SilMmapFile* out_mf,
                                const uint8_t** out_u8, uint64_t* out_n, float* out_scale) {
    *out_u8 = NULL; *out_n = 0; *out_scale = 0.05f;
    if (sil_mmap_open(path, out_mf) != 0 || out_mf->size < 24ULL) return -1;
    uint32_t hdr[4] = {0};
    uint64_t n_tok = 0;
    memcpy(hdr, out_mf->data, 16);
    memcpy(&n_tok, out_mf->data + 16, 8);
    if (hdr[0] != SIL_LOSS_MAGIC || hdr[1] != SIL_LOSS_VERSION || (int32_t)hdr[2] != expect_vocab ||
        n_tok == 0ULL || out_mf->size != 24ULL + n_tok) {
        sil_mmap_close(out_mf);
        return -1;
    }
    float sc = 0.05f;
    memcpy(&sc, &hdr[3], 4);
    *out_u8 = out_mf->data + 24;
    *out_n = n_tok;
    *out_scale = (sc > 0.0f) ? sc : 0.05f;
    return 0;
}

int save_tok_cache(const char* path, int32_t vocab_size, const int32_t* ids, size_t n_tok) {
    char tmp_path[512];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    FILE* f = fopen(tmp_path, "wb");
    if (!f) return -1;
    uint32_t elem_b = (vocab_size <= 65535) ? 2u : 4u;
    uint32_t hdr[4] = { SIL_TOK_MAGIC, SIL_TOK_VERSION, (uint32_t)vocab_size, elem_b };
    uint64_t cnt = (uint64_t)n_tok;
    int err = (fwrite(hdr, sizeof(uint32_t), 4, f) != 4 || fwrite(&cnt, sizeof(uint64_t), 1, f) != 1);
    if (!err) {
        if (elem_b == 2u) {
            size_t chunk = 65536u;
            uint16_t* tmp = (uint16_t*)malloc(chunk * sizeof(uint16_t));
            size_t pos = 0;
            while (pos < n_tok && !err) {
                size_t want = (n_tok - pos < chunk) ? (n_tok - pos) : chunk;
                for (size_t i = 0; i < want; i++) tmp[i] = (uint16_t)ids[pos + i];
                if (!tmp || fwrite(tmp, sizeof(uint16_t), want, f) != want) err = 1;
                pos += want;
            }
            free(tmp);
        } else {
            if (fwrite(ids, sizeof(int32_t), n_tok, f) != n_tok) err = 1;
        }
    }
    fflush(f);
    fclose(f);
    if (err || sil_atomic_replace_file(tmp_path, path) != 0) return -1;
    return 0;
}

SilKvType parse_kv_type(const char* s) {
    if (s && strcmp(s, "fp16") == 0) return SIL_KV_FP16;
    if (s && strcmp(s, "int8") == 0) return SIL_KV_INT8;
    return SIL_KV_FP32;
}

void sanitize_content_toks(int32_t* toks, int32_t n) {
    for (int32_t i = 0; i < n; i++) {
        if (toks[i] == BPE_EOS_ID) toks[i] = 1;
    }
}

/* ---- Pure ISO C99 JSONL helpers for structured SFT/ORPO loaders ---- */

