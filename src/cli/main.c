#include "core/silicon_format.h"
#include "core/platform.h"
#include "core/bpe.h"
#include "compat/gguf.h"
#include "bench/bench.h"
#include "backends/backend.h"
#include "runtime/speculative.h"
#include "runtime/rag.h"
#ifdef SIL_HAVE_SERVER
#include "runtime/server.h"
#endif
#include "train/train.h"
#include "train/crema.h"
#include "eval/eval.h"
#include "backends/d3d12_pc/d3d12_pc_engine.h"
#include "backends/vulkan_wmma/vk_wmma_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double wall_sec(void) {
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

static int32_t sample_logits(float* logits, int32_t V, float temp, float top_p, float min_p, float rep_pen,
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

#define SIL_TOK_MAGIC   0x4B544C53u /* "SLTK" */
#define SIL_TOK_VERSION 1u
#define SIL_LOSS_MAGIC  0x534C4C53u /* "SLLS" */
#define SIL_LOSS_VERSION 1u

typedef struct {
    SilMmapFile     mf;
    const uint16_t* u16;
    const int32_t*  i32;
    int32_t*        owned;
    uint64_t        n_tok;
    int             is_mmap;
} SilTokMap;

static void sil_tok_map_close(SilTokMap* tm) {
    if (!tm) return;
    if (tm->is_mmap) sil_mmap_close(&tm->mf);
    if (tm->owned) free(tm->owned);
    memset(tm, 0, sizeof(*tm));
}

static int load_tok_cache_mmap(const char* path, int32_t expect_vocab, SilTokMap* out) {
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

static int load_loss_cache_mmap(const char* path, int32_t expect_vocab, SilMmapFile* out_mf,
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

static int save_tok_cache(const char* path, int32_t vocab_size, const int32_t* ids, size_t n_tok) {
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

static SilKvType parse_kv_type(const char* s) {
    if (s && strcmp(s, "fp16") == 0) return SIL_KV_FP16;
    if (s && strcmp(s, "int8") == 0) return SIL_KV_INT8;
    return SIL_KV_FP32;
}

static void sanitize_content_toks(int32_t* toks, int32_t n) {
    for (int32_t i = 0; i < n; i++) {
        if (toks[i] == BPE_EOS_ID) toks[i] = 1;
    }
}

/* ---- Pure ISO C99 JSONL helpers for structured SFT/ORPO loaders ---- */

static int sft_is_jsonl(const char* path, const char* content) {
    if (path) {
        size_t n = strlen(path);
        if (n >= 6u) {
            const char* ext = path + n - 6u;
            if ((ext[0] == '.') &&
                (ext[1] == 'j' || ext[1] == 'J') &&
                (ext[2] == 's' || ext[2] == 'S') &&
                (ext[3] == 'o' || ext[3] == 'O') &&
                (ext[4] == 'n' || ext[4] == 'N') &&
                (ext[5] == 'l' || ext[5] == 'L')) {
                return 1;
            }
        }
    }
    if (content) {
        const char* p = content;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == '{') return 1;
    }
    return 0;
}

static const char* sft_jws(const char* p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static int sft_jhex4(const char* p, uint32_t* out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = (unsigned char)p[i];
        uint32_t d;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = 10u + (uint32_t)(c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10u + (uint32_t)(c - 'A');
        else return -1;
        v = (v << 4) | d;
    }
    *out = v;
    return 0;
}

static int sft_jbuf_push(char** buf, size_t* len, size_t* cap, const char* s, size_t n) {
    if (*len + n + 1u > *cap) {
        size_t nc = (*cap > 0u) ? *cap : 128u;
        while (nc < *len + n + 1u) nc *= 2u;
        char* nb = (char*)realloc(*buf, nc);
        if (!nb) return -1;
        *buf = nb;
        *cap = nc;
    }
    if (n > 0u) memcpy(*buf + *len, s, n);
    *len += n;
    (*buf)[*len] = '\0';
    return 0;
}

static const char* sft_jparse_str(const char* p, char** out_str, size_t* out_len) {
    p = sft_jws(p);
    if (*p != '"') return NULL;
    p++;
    char* buf = NULL;
    size_t len = 0, cap = 0;
    if (out_str) {
        buf = (char*)malloc(128u);
        if (!buf) return NULL;
        buf[0] = '\0';
        cap = 128u;
    }
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            if (!*p) { free(buf); return NULL; }
            char ch = *p++;
            if (ch == 'u') {
                uint32_t cp = 0;
                if (sft_jhex4(p, &cp) != 0) { free(buf); return NULL; }
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p[0] == '\\' && p[1] == 'u') {
                    uint32_t lo = 0;
                    if (sft_jhex4(p + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                if (out_str) {
                    char u8[4];
                    size_t un = 0;
                    if (cp <= 0x7Fu) { u8[0] = (char)cp; un = 1u; }
                    else if (cp <= 0x7FFu) {
                        u8[0] = (char)(0xC0u | (cp >> 6));
                        u8[1] = (char)(0x80u | (cp & 0x3Fu));
                        un = 2u;
                    } else if (cp <= 0xFFFFu) {
                        u8[0] = (char)(0xE0u | (cp >> 12));
                        u8[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        u8[2] = (char)(0x80u | (cp & 0x3Fu));
                        un = 3u;
                    } else {
                        u8[0] = (char)(0xF0u | (cp >> 18));
                        u8[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
                        u8[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        u8[3] = (char)(0x80u | (cp & 0x3Fu));
                        un = 4u;
                    }
                    if (sft_jbuf_push(&buf, &len, &cap, u8, un) != 0) { free(buf); return NULL; }
                }
            } else {
                char u;
                switch (ch) {
                    case '"':  u = '"';  break;
                    case '\\': u = '\\'; break;
                    case '/':  u = '/';  break;
                    case 'b':  u = '\b'; break;
                    case 'f':  u = '\f'; break;
                    case 'n':  u = '\n'; break;
                    case 'r':  u = '\r'; break;
                    case 't':  u = '\t'; break;
                    default:   u = ch;   break;
                }
                if (out_str && sft_jbuf_push(&buf, &len, &cap, &u, 1u) != 0) { free(buf); return NULL; }
            }
        } else {
            if (out_str && sft_jbuf_push(&buf, &len, &cap, p, 1u) != 0) { free(buf); return NULL; }
            p++;
        }
    }
    if (*p != '"') { free(buf); return NULL; }
    if (out_str) {
        *out_str = buf;
        if (out_len) *out_len = len;
    }
    return p + 1;
}

static const char* sft_jskip(const char* p) {
    p = sft_jws(p);
    if (*p == '"') return sft_jparse_str(p, NULL, NULL);
    if (*p == '{' || *p == '[') {
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') {
                p = sft_jparse_str(p, NULL, NULL);
                if (!p) return NULL;
                continue;
            }
            if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    if (strncmp(p, "true", 4) == 0) return p + 4;
    if (strncmp(p, "false", 5) == 0) return p + 5;
    if (strncmp(p, "null", 4) == 0) return p + 4;
    char* end = NULL;
    (void)strtod(p, &end);
    return (end && end > p) ? end : NULL;
}

static const char* sft_jparse_messages(const char* p, char** out_p, size_t* out_pl,
                                       char** out_r, size_t* out_rl) {
    *out_p = NULL; *out_pl = 0;
    *out_r = NULL; *out_rl = 0;
    p = sft_jws(p);
    if (*p != '[') return NULL;
    p++;
    char* roles[64];
    char* texts[64];
    size_t tlens[64];
    int nm = 0;
    while (*p) {
        p = sft_jws(p);
        if (*p == ']') { p++; break; }
        if (*p != '{') { p = NULL; break; }
        p++;
        char* role = NULL;
        char* text = NULL;
        size_t tlen = 0;
        while (*p) {
            p = sft_jws(p);
            if (*p == '}') { p++; break; }
            char* k = NULL;
            p = sft_jparse_str(p, &k, NULL);
            if (!p) break;
            p = sft_jws(p);
            if (*p != ':') { free(k); p = NULL; break; }
            p++;
            p = sft_jws(p);
            if (strcmp(k, "role") == 0 && *p == '"') {
                free(role);
                p = sft_jparse_str(p, &role, NULL);
            } else if (strcmp(k, "content") == 0 && *p == '"') {
                free(text);
                p = sft_jparse_str(p, &text, &tlen);
            } else {
                p = sft_jskip(p);
            }
            free(k);
            if (!p) break;
            p = sft_jws(p);
            if (*p == ',') p++;
        }
        if (!p) { free(role); free(text); break; }
        if (role && text && nm < 64) {
            roles[nm] = role;
            texts[nm] = text;
            tlens[nm] = tlen;
            nm++;
        } else {
            free(role);
            free(text);
        }
        p = sft_jws(p);
        if (*p == ',') p++;
    }
    if (p && nm >= 2) {
        int last_a = -1;
        for (int i = nm - 1; i >= 0; i--) {
            if (strcmp(roles[i], "assistant") == 0) { last_a = i; break; }
        }
        if (last_a > 0 && tlens[last_a] > 0u) {
            char* pbuf = NULL;
            size_t plen = 0, pcap = 0;
            char* sbuf = NULL;
            size_t slen = 0, scap = 0;
            for (int i = 0; i < last_a; i++) {
                if (strcmp(roles[i], "system") == 0) {
                    if (slen > 0u) sft_jbuf_push(&sbuf, &slen, &scap, "\n", 1u);
                    sft_jbuf_push(&sbuf, &slen, &scap, texts[i], tlens[i]);
                }
            }
            int sys_used = 0;
            for (int i = 0; i < last_a; i++) {
                if (strcmp(roles[i], "system") == 0) continue;
                if (strcmp(roles[i], "assistant") == 0) {
                    sft_jbuf_push(&pbuf, &plen, &pcap, "Assistant: ", 11u);
                    sft_jbuf_push(&pbuf, &plen, &pcap, texts[i], tlens[i]);
                    sft_jbuf_push(&pbuf, &plen, &pcap, "\n", 1u);
                } else {
                    sft_jbuf_push(&pbuf, &plen, &pcap, "User: ", 6u);
                    if (!sys_used && slen > 0u) {
                        sft_jbuf_push(&pbuf, &plen, &pcap, sbuf, slen);
                        sft_jbuf_push(&pbuf, &plen, &pcap, "\n", 1u);
                        sys_used = 1;
                    }
                    sft_jbuf_push(&pbuf, &plen, &pcap, texts[i], tlens[i]);
                    sft_jbuf_push(&pbuf, &plen, &pcap, "\n", 1u);
                }
            }
            if (!sys_used && slen > 0u) {
                sft_jbuf_push(&pbuf, &plen, &pcap, "User: ", 6u);
                sft_jbuf_push(&pbuf, &plen, &pcap, sbuf, slen);
                sft_jbuf_push(&pbuf, &plen, &pcap, "\n", 1u);
            }
            free(sbuf);
            sft_jbuf_push(&pbuf, &plen, &pcap, "Assistant: ", 11u);
            *out_p = pbuf;
            *out_pl = plen;
            *out_r = texts[last_a];
            *out_rl = tlens[last_a];
            texts[last_a] = NULL;
        }
    }
    for (int i = 0; i < nm; i++) {
        free(roles[i]);
        free(texts[i]);
    }
    return p;
}

static int sft_jparse_line_pair(const char* line, char** out_p, size_t* out_pl,
                                char** out_r, size_t* out_rl) {
    *out_p = NULL; *out_pl = 0;
    *out_r = NULL; *out_rl = 0;
    const char* p = sft_jws(line);
    if (*p != '{') return -1;
    p++;
    char *pr = NULL, *rs = NULL, *mp = NULL, *mr = NULL;
    size_t prl = 0, rsl = 0, mpl = 0, mrl = 0;
    while (*p) {
        p = sft_jws(p);
        if (*p == '}') { p++; break; }
        char* k = NULL;
        p = sft_jparse_str(p, &k, NULL);
        if (!p) break;
        p = sft_jws(p);
        if (*p != ':') { free(k); p = NULL; break; }
        p++;
        p = sft_jws(p);
        if (strcmp(k, "messages") == 0 && *p == '[') {
            free(mp); free(mr);
            p = sft_jparse_messages(p, &mp, &mpl, &mr, &mrl);
        } else if (strcmp(k, "prompt") == 0 && *p == '"') {
            free(pr);
            p = sft_jparse_str(p, &pr, &prl);
        } else if ((strcmp(k, "response") == 0 || strcmp(k, "completion") == 0 ||
                    strcmp(k, "output") == 0) && *p == '"') {
            free(rs);
            p = sft_jparse_str(p, &rs, &rsl);
        } else {
            p = sft_jskip(p);
        }
        free(k);
        if (!p) break;
        p = sft_jws(p);
        if (*p == ',') p++;
    }
    if (p && mp && mr && mpl > 0u && mrl > 0u) {
        free(pr); free(rs);
        *out_p = mp; *out_pl = mpl;
        *out_r = mr; *out_rl = mrl;
        return 0;
    }
    free(mp); free(mr);
    if (p && pr && rs && prl > 0u && rsl > 0u) {
        *out_p = pr; *out_pl = prl;
        *out_r = rs; *out_rl = rsl;
        return 0;
    }
    free(pr); free(rs);
    return -1;
}

static int sft_jparse_line_orpo(const char* line, char** out_p, size_t* out_pl,
                                char** out_w, size_t* out_wl,
                                char** out_l, size_t* out_ll) {
    *out_p = NULL; *out_pl = 0;
    *out_w = NULL; *out_wl = 0;
    *out_l = NULL; *out_ll = 0;
    const char* p = sft_jws(line);
    if (*p != '{') return -1;
    p++;
    char *pr = NULL, *ch = NULL, *rj = NULL;
    size_t prl = 0, chl = 0, rjl = 0;
    while (*p) {
        p = sft_jws(p);
        if (*p == '}') { p++; break; }
        char* k = NULL;
        p = sft_jparse_str(p, &k, NULL);
        if (!p) break;
        p = sft_jws(p);
        if (*p != ':') { free(k); p = NULL; break; }
        p++;
        p = sft_jws(p);
        if (strcmp(k, "prompt") == 0 && *p == '"') {
            free(pr);
            p = sft_jparse_str(p, &pr, &prl);
        } else if (strcmp(k, "chosen") == 0 && *p == '"') {
            free(ch);
            p = sft_jparse_str(p, &ch, &chl);
        } else if (strcmp(k, "rejected") == 0 && *p == '"') {
            free(rj);
            p = sft_jparse_str(p, &rj, &rjl);
        } else {
            p = sft_jskip(p);
        }
        free(k);
        if (!p) break;
        p = sft_jws(p);
        if (*p == ',') p++;
    }
    if (p && pr && ch && rj && prl > 0u && chl > 0u && rjl > 0u) {
        *out_p = pr; *out_pl = prl;
        *out_w = ch; *out_wl = chl;
        *out_l = rj; *out_ll = rjl;
        return 0;
    }
    free(pr); free(ch); free(rj);
    return -1;
}

static int load_sft_dataset(const SilBpe* bpe, const char* path, int32_t S,
                            int32_t** out_in, int32_t** out_tgt, size_t* out_n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[SFT] Cannot open %s\n", path); return -1; }
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    int64_t fsz = (int64_t)_ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#elif !defined(__STRICT_ANSI__) || defined(_POSIX_C_SOURCE) || defined(_GNU_SOURCE)
    fseeko(f, 0, SEEK_END);
    int64_t fsz = (int64_t)ftello(f);
    fseeko(f, 0, SEEK_SET);
#else
    fseek(f, 0, SEEK_END);
    int64_t fsz = (int64_t)ftell(f);
    fseek(f, 0, SEEK_SET);
#endif
    if (fsz <= 0) { fclose(f); return -1; }
    char* raw = (char*)malloc((size_t)fsz + 2u);
    if (!raw) { fclose(f); fprintf(stderr, "[SFT] OOM reading %s\n", path); return -1; }
    size_t nr_read = fread(raw, 1, (size_t)fsz, f);
    fclose(f);

    /* Strip \r into clean \n text */
    char* clean = (char*)malloc(nr_read + 2u);
    if (!clean) { free(raw); fprintf(stderr, "[SFT] OOM cleaning %s\n", path); return -1; }
    size_t clen = 0;
    for (size_t i = 0; i < nr_read; i++) {
        if (raw[i] != '\r') clean[clen++] = raw[i];
    }
    clean[clen] = '\0';
    free(raw);

    typedef struct {
        const char* start;
        size_t      plen_b;
        const char* split;
        size_t      rlen_b;
        int         owned;
    } SftSpan;

    size_t span_cap = 1024, n_spans = 0;
    SftSpan* spans = (SftSpan*)malloc(span_cap * sizeof(SftSpan));
    if (!spans) { free(clean); fprintf(stderr, "[SFT] OOM allocating spans\n"); return -1; }

    int is_jsonl = sft_is_jsonl(path, clean);
    char* cur = clean;
    if (is_jsonl) {
        while (*cur) {
            char* nl = strchr(cur, '\n');
            if (nl) *nl = '\0';
            char *jp = NULL, *jr = NULL;
            size_t jpl = 0, jrl = 0;
            if (sft_jparse_line_pair(cur, &jp, &jpl, &jr, &jrl) == 0) {
                if (n_spans >= span_cap) {
                    span_cap *= 2u;
                    SftSpan* ns = (SftSpan*)realloc(spans, span_cap * sizeof(SftSpan));
                    if (!ns) { free(jp); free(jr); break; }
                    spans = ns;
                }
                spans[n_spans].start  = jp;
                spans[n_spans].plen_b = jpl;
                spans[n_spans].split  = jr;
                spans[n_spans].rlen_b = jrl;
                spans[n_spans].owned  = 1;
                n_spans++;
            }
            cur = nl ? (nl + 1) : (cur + strlen(cur));
        }
    } else {
        while (*cur) {
            while (*cur == '\n' || *cur == ' ' || *cur == '\t') cur++;
            if (!*cur) break;
            char* end = strstr(cur, "\n\n");
            if (end) { *end = '\0'; }
            else { end = cur + strlen(cur); }

            const char* asst_nl = strstr(cur, "\nAssistant:");
            const char* asst = asst_nl ? (asst_nl + 1) : strstr(cur, "Assistant:");
            if (asst) {
                const char* split = asst + 10; /* include "Assistant:" */
                if (*split == ' ') split++;    /* and trailing space */
                size_t plen_b = (size_t)(split - cur);
                size_t rlen_b = strlen(split);
                if (plen_b > 0 && rlen_b > 0) {
                    if (n_spans >= span_cap) {
                        span_cap *= 2u;
                        SftSpan* ns = (SftSpan*)realloc(spans, span_cap * sizeof(SftSpan));
                        if (!ns) { free(spans); free(clean); fprintf(stderr, "[SFT] OOM growing spans\n"); return -1; }
                        spans = ns;
                    }
                    spans[n_spans].start  = cur;
                    spans[n_spans].plen_b = plen_b;
                    spans[n_spans].split  = split;
                    spans[n_spans].rlen_b = rlen_b;
                    spans[n_spans].owned  = 0;
                    n_spans++;
                }
            }
            cur = (*end == '\0' && (size_t)(end - clean) < clen) ? (end + 2) : end;
        }
    }

    /* Deterministic Fisher-Yates shuffle so packed rows mix domains evenly */
    uint32_t rng = 20260401u;
    for (size_t i = n_spans; i > 1; i--) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        size_t j = (size_t)(rng % (uint32_t)i);
        SftSpan tmp = spans[i - 1];
        spans[i - 1] = spans[j];
        spans[j] = tmp;
    }

    size_t cap = 64, count = 0, packed_pairs = 0;
    uint64_t total_real_toks = 0;
    int32_t* in_arr  = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* tgt_arr = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* ptoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int32_t* rtoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int have_row = 0;
    int32_t cur_pos = 0;

    for (size_t si = 0; si < n_spans; si++) {
        int32_t np = bpe_encode(bpe, spans[si].start, spans[si].plen_b, ptoks, S - 2);
        int32_t nr = bpe_encode(bpe, spans[si].split, spans[si].rlen_b, rtoks, S);
        if (np < 1 || nr < 1) continue;
        if (np + nr > S - 1) nr = (S - 1) - np;
        if (nr < 1) continue;
        sanitize_content_toks(ptoks, np);
        sanitize_content_toks(rtoks, nr);
        int32_t need = np + nr + 1; /* +1 trailing BPE_EOS_ID separator for doc_id mask */

        if (have_row && cur_pos + need > S) {
            count++;
            have_row = 0;
            cur_pos = 0;
        }
        if (!have_row) {
            if (count >= cap) {
                cap *= 2u;
                in_arr  = (int32_t*)realloc(in_arr,  cap * (size_t)S * sizeof(int32_t));
                tgt_arr = (int32_t*)realloc(tgt_arr, cap * (size_t)S * sizeof(int32_t));
            }
            int32_t* r_i = in_arr  + count * (size_t)S;
            int32_t* r_t = tgt_arr + count * (size_t)S;
            for (int32_t k = 0; k < S; k++) { r_i[k] = BPE_EOS_ID; r_t[k] = -1; }
            have_row = 1;
            cur_pos = 0;
        }

        int32_t* dst_i = in_arr  + count * (size_t)S;
        int32_t* dst_t = tgt_arr + count * (size_t)S;
        int32_t off = cur_pos;
        for (int32_t k = 0; k < np - 1; k++) { dst_i[off + k] = ptoks[k]; dst_t[off + k] = -1; }
        dst_i[off + np - 1] = ptoks[np - 1];
        dst_t[off + np - 1] = rtoks[0];
        for (int32_t j = 0; j < nr - 1; j++) {
            dst_i[off + np + j] = rtoks[j];
            dst_t[off + np + j] = rtoks[j + 1];
        }
        dst_i[off + np + nr - 1] = rtoks[nr - 1];
        dst_t[off + np + nr - 1] = BPE_EOS_ID;
        dst_i[off + np + nr]     = BPE_EOS_ID;
        dst_t[off + np + nr]     = -1;

        cur_pos += need;
        total_real_toks += (uint64_t)need;
        packed_pairs++;
    }
    if (have_row && cur_pos > 0) count++;

    printf("[SFT] Packed %zu pairs (format=%s) -> %zu sequences (S=%d, fill=%.1f%%, eot_sep=%d)\n",
           packed_pairs, is_jsonl ? "jsonl" : "txt", count, S,
           count ? (100.0 * (double)total_real_toks / ((double)count * (double)S)) : 0.0,
           BPE_EOS_ID);

    for (size_t si = 0; si < n_spans; si++) {
        if (spans[si].owned) {
            free((char*)spans[si].start);
            free((char*)spans[si].split);
        }
    }
    free(spans); free(ptoks); free(rtoks); free(clean);
    *out_in  = in_arr;
    *out_tgt = tgt_arr;
    *out_n   = count;
    return (count > 0) ? 0 : -1;
}

static int load_orpo_dataset(const SilBpe* bpe, const char* path, int32_t S,
                             int32_t** out_w_in, int32_t** out_w_tgt,
                             int32_t** out_l_in, int32_t** out_l_tgt, size_t* out_n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[ORPO] Cannot open %s\n", path); return -1; }
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    int64_t fsz = (int64_t)_ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#elif !defined(__STRICT_ANSI__) || defined(_POSIX_C_SOURCE) || defined(_GNU_SOURCE)
    fseeko(f, 0, SEEK_END);
    int64_t fsz = (int64_t)ftello(f);
    fseeko(f, 0, SEEK_SET);
#else
    fseek(f, 0, SEEK_END);
    int64_t fsz = (int64_t)ftell(f);
    fseek(f, 0, SEEK_SET);
#endif
    if (fsz <= 0) { fclose(f); return -1; }
    char* raw = (char*)malloc((size_t)fsz + 2u);
    if (!raw) { fclose(f); fprintf(stderr, "[ORPO] OOM reading %s\n", path); return -1; }
    size_t nr_read = fread(raw, 1, (size_t)fsz, f);
    fclose(f);

    char* clean = (char*)malloc(nr_read + 2u);
    if (!clean) { free(raw); fprintf(stderr, "[ORPO] OOM cleaning %s\n", path); return -1; }
    size_t clen = 0;
    for (size_t i = 0; i < nr_read; i++) {
        if (raw[i] != '\r') clean[clen++] = raw[i];
    }
    clean[clen] = '\0';
    free(raw);

    typedef struct {
        const char* p_start;
        size_t      p_len;
        const char* w_start;
        size_t      w_len;
        const char* l_start;
        size_t      l_len;
        int         owned;
    } OrpoSpan;

    size_t span_cap = 1024u, n_spans = 0u;
    OrpoSpan* spans = (OrpoSpan*)malloc(span_cap * sizeof(OrpoSpan));
    if (!spans) { free(clean); fprintf(stderr, "[ORPO] OOM allocating spans\n"); return -1; }
    int is_jsonl = sft_is_jsonl(path, clean);
    char* cur = clean;
    if (is_jsonl) {
        while (*cur) {
            char* nl = strchr(cur, '\n');
            if (nl) *nl = '\0';
            char *jp = NULL, *jw = NULL, *jl = NULL;
            size_t jpl = 0, jwl = 0, jll = 0;
            if (sft_jparse_line_orpo(cur, &jp, &jpl, &jw, &jwl, &jl, &jll) == 0) {
                if (n_spans >= span_cap) {
                    span_cap *= 2u;
                    OrpoSpan* ns = (OrpoSpan*)realloc(spans, span_cap * sizeof(OrpoSpan));
                    if (!ns) { free(jp); free(jw); free(jl); break; }
                    spans = ns;
                }
                spans[n_spans].p_start = jp;
                spans[n_spans].p_len   = jpl;
                spans[n_spans].w_start = jw;
                spans[n_spans].w_len   = jwl;
                spans[n_spans].l_start = jl;
                spans[n_spans].l_len   = jll;
                spans[n_spans].owned   = 1;
                n_spans++;
            }
            cur = nl ? (nl + 1) : (cur + strlen(cur));
        }
    } else {
        while (*cur) {
            while (*cur == '\n' || *cur == ' ' || *cur == '\t') cur++;
            if (!*cur) break;
            char* end = strstr(cur, "\n\n");
            if (end) *end = '\0';
            else end = cur + strlen(cur);

            char* ch = strstr(cur, "\nChosen:");
            char* rj = ch ? strstr(ch + 8, "\nRejected:") : NULL;
            if (ch && rj) {
                size_t raw_plen = (size_t)(ch - cur);
                const char* wptr = ch + 8;
                if (*wptr == ' ') wptr++;
                size_t wlen = (size_t)(rj - wptr);
                const char* lptr = rj + 10;
                if (*lptr == ' ') lptr++;
                size_t llen = strlen(lptr);
                if (raw_plen > 0 && wlen > 0 && llen > 0) {
                    if (n_spans >= span_cap) {
                        span_cap *= 2u;
                        spans = (OrpoSpan*)realloc(spans, span_cap * sizeof(OrpoSpan));
                    }
                    spans[n_spans].p_start = cur;
                    spans[n_spans].p_len   = raw_plen;
                    spans[n_spans].w_start = wptr;
                    spans[n_spans].w_len   = wlen;
                    spans[n_spans].l_start = lptr;
                    spans[n_spans].l_len   = llen;
                    spans[n_spans].owned   = 0;
                    n_spans++;
                }
            }
            cur = (*end == '\0' && (size_t)(end - clean) < clen) ? (end + 2) : end;
        }
    }

    /* Deterministic Fisher-Yates shuffle so packed rows mix domains evenly */
    uint32_t rng = 20260402u;
    for (size_t i = n_spans; i > 1; i--) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        size_t j = (size_t)(rng % (uint32_t)i);
        OrpoSpan tmp = spans[i - 1];
        spans[i - 1] = spans[j];
        spans[j] = tmp;
    }

    size_t cap = 64u, count = 0u, packed_pairs = 0u;
    uint64_t real_w = 0ULL, real_l = 0ULL;
    int32_t* w_in  = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* w_tgt = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* l_in  = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* l_tgt = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* ptoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int32_t* wtoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int32_t* ltoks = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    size_t pb_cap = 4096u;
    char* pbuf = (char*)malloc(pb_cap);
    int have_row = 0;
    int32_t cur_w = 0, cur_l = 0;

    for (size_t si = 0; si < n_spans; si++) {
        size_t need_pb = spans[si].p_len + 24u;
        if (need_pb > pb_cap) {
            pb_cap = need_pb * 2u;
            pbuf = (char*)realloc(pbuf, pb_cap);
        }
        memcpy(pbuf, spans[si].p_start, spans[si].p_len);
        size_t full_plen = spans[si].p_len;
        int has_asst_suf = ((full_plen >= 11u && memcmp(pbuf + full_plen - 11u, "Assistant: ", 11u) == 0) ||
                            (full_plen >= 10u && memcmp(pbuf + full_plen - 10u, "Assistant:", 10u) == 0));
        if (!has_asst_suf) {
            memcpy(pbuf + full_plen, "\nAssistant: ", 13u);
            full_plen += 12u;
        } else {
            pbuf[full_plen] = '\0';
        }

        int32_t np = bpe_encode(bpe, pbuf, full_plen, ptoks, S - 3);
        int32_t nw = bpe_encode(bpe, spans[si].w_start, spans[si].w_len, wtoks, S);
        int32_t nl = bpe_encode(bpe, spans[si].l_start, spans[si].l_len, ltoks, S);
        if (np < 1 || nw < 1 || nl < 1) continue;
        if (np + nw > S - 1) nw = (S - 1) - np;
        if (np + nl > S - 1) nl = (S - 1) - np;
        if (nw < 1 || nl < 1) continue;
        sanitize_content_toks(ptoks, np);
        sanitize_content_toks(wtoks, nw);
        sanitize_content_toks(ltoks, nl);

        int32_t need_w = np + nw + 1;
        int32_t need_l = np + nl + 1;
        if (have_row && (cur_w + need_w > S || cur_l + need_l > S)) {
            count++;
            have_row = 0;
            cur_w = 0;
            cur_l = 0;
        }
        if (!have_row) {
            if (count >= cap) {
                cap *= 2u;
                w_in  = (int32_t*)realloc(w_in,  cap * (size_t)S * sizeof(int32_t));
                w_tgt = (int32_t*)realloc(w_tgt, cap * (size_t)S * sizeof(int32_t));
                l_in  = (int32_t*)realloc(l_in,  cap * (size_t)S * sizeof(int32_t));
                l_tgt = (int32_t*)realloc(l_tgt, cap * (size_t)S * sizeof(int32_t));
            }
            int32_t* rw_i = w_in  + count * (size_t)S;
            int32_t* rw_t = w_tgt + count * (size_t)S;
            int32_t* rl_i = l_in  + count * (size_t)S;
            int32_t* rl_t = l_tgt + count * (size_t)S;
            for (int32_t k = 0; k < S; k++) {
                rw_i[k] = BPE_EOS_ID; rw_t[k] = -1;
                rl_i[k] = BPE_EOS_ID; rl_t[k] = -1;
            }
            have_row = 1;
            cur_w = 0;
            cur_l = 0;
        }

        int32_t* dw_i = w_in  + count * (size_t)S + cur_w;
        int32_t* dw_t = w_tgt + count * (size_t)S + cur_w;
        for (int32_t k = 0; k < np - 1; k++) { dw_i[k] = ptoks[k]; dw_t[k] = -1; }
        dw_i[np - 1] = ptoks[np - 1]; dw_t[np - 1] = wtoks[0];
        for (int32_t j = 0; j < nw - 1; j++) { dw_i[np + j] = wtoks[j]; dw_t[np + j] = wtoks[j + 1]; }
        dw_i[np + nw - 1] = wtoks[nw - 1]; dw_t[np + nw - 1] = BPE_EOS_ID;
        dw_i[np + nw]     = BPE_EOS_ID;    dw_t[np + nw]     = -1;

        int32_t* dl_i = l_in  + count * (size_t)S + cur_l;
        int32_t* dl_t = l_tgt + count * (size_t)S + cur_l;
        for (int32_t k = 0; k < np - 1; k++) { dl_i[k] = ptoks[k]; dl_t[k] = -1; }
        dl_i[np - 1] = ptoks[np - 1]; dl_t[np - 1] = ltoks[0];
        for (int32_t j = 0; j < nl - 1; j++) { dl_i[np + j] = ltoks[j]; dl_t[np + j] = ltoks[j + 1]; }
        dl_i[np + nl - 1] = ltoks[nl - 1]; dl_t[np + nl - 1] = BPE_EOS_ID;
        dl_i[np + nl]     = BPE_EOS_ID;    dl_t[np + nl]     = -1;

        cur_w += need_w;
        cur_l += need_l;
        real_w += (uint64_t)need_w;
        real_l += (uint64_t)need_l;
        packed_pairs++;
    }
    if (have_row && (cur_w > 0 || cur_l > 0)) count++;

    printf("[ORPO] Packed %zu pairs (format=%s) -> %zu rows (S=%d, fill_w=%.1f%%, fill_l=%.1f%%, eot_sep=%d)\n",
           packed_pairs, is_jsonl ? "jsonl" : "txt", count, S,
           count ? (100.0 * (double)real_w / ((double)count * (double)S)) : 0.0,
           count ? (100.0 * (double)real_l / ((double)count * (double)S)) : 0.0,
           BPE_EOS_ID);

    for (size_t si = 0; si < n_spans; si++) {
        if (spans[si].owned) {
            free((char*)spans[si].p_start);
            free((char*)spans[si].w_start);
            free((char*)spans[si].l_start);
        }
    }
    free(pbuf); free(spans); free(ptoks); free(wtoks); free(ltoks); free(clean);
    *out_w_in = w_in; *out_w_tgt = w_tgt;
    *out_l_in = l_in; *out_l_tgt = l_tgt;
    *out_n    = count;
    return (count > 0) ? 0 : -1;
}

static size_t unescape_tsv_field(const char* src, size_t slen, char* dst, size_t dst_cap) {
    size_t j = 0;
    for (size_t i = 0; i < slen && j + 1u < dst_cap; i++) {
        if (src[i] == '\\' && i + 1u < slen) {
            char nxt = src[i + 1u];
            if (nxt == 'n')      { dst[j++] = '\n'; i++; }
            else if (nxt == 't') { dst[j++] = '\t'; i++; }
            else if (nxt == 'r') { dst[j++] = '\r'; i++; }
            else if (nxt == '\\'){ dst[j++] = '\\'; i++; }
            else                 { dst[j++] = src[i]; }
        } else {
            dst[j++] = src[i];
        }
    }
    if (dst_cap > 0) dst[j] = '\0';
    return j;
}

/* Format per line: <advantage_float>\t<prompt_esc>\t<response_esc> */
static int load_grpo_dataset(const SilBpe* bpe, const char* path, int32_t S,
                             int32_t** out_in, int32_t** out_tgt,
                             float** out_adv, float** out_tok_adv, size_t* out_n) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[GRPO] Cannot open %s\n", path); return -1; }

    typedef struct {
        float  adv;
        char*  prompt;
        size_t plen;
        char*  resp;
        size_t rlen;
    } GrpoRec;

    size_t rcap = 128u, n_recs = 0u;
    GrpoRec* recs = (GrpoRec*)malloc(rcap * sizeof(GrpoRec));
    size_t lcap = 16384u, tcap = 16384u;
    char* line = (char*)malloc(lcap);
    char* pbuf = (char*)malloc(tcap);
    char* rbuf = (char*)malloc(tcap);
    if (!recs || !line || !pbuf || !rbuf) {
        free(recs); free(line); free(pbuf); free(rbuf);
        fclose(f);
        return -1;
    }

    for (;;) {
        size_t len = 0;
        int ch = 0;
        while ((ch = fgetc(f)) != EOF) {
            if (ch == '\n') break;
            if (ch == '\r') continue;
            if (len + 2u >= lcap) {
                size_t nlcap = lcap * 2u;
                char* nl = (char*)realloc(line, nlcap);
                if (!nl) break;
                line = nl;
                lcap = nlcap;
            }
            line[len++] = (char)ch;
        }
        if (ch == EOF && len == 0) break;
        line[len] = '\0';
        if (len == 0) continue;

        char* t1 = strchr(line, '\t');
        char* t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
        if (!t1 || !t2) continue;
        *t1 = '\0';
        *t2 = '\0';
        char* endp = NULL;
        float adv = (float)strtod(line, &endp);
        if (endp == line || !isfinite(adv)) continue;

        const char* pes = t1 + 1;
        const char* res = t2 + 1;
        size_t pe_len = strlen(pes);
        size_t re_len = strlen(res);
        if (pe_len + 2u > tcap || re_len + 2u > tcap) {
            size_t nt = (pe_len > re_len ? pe_len : re_len) + 64u;
            char* npb = (char*)realloc(pbuf, nt);
            char* nrb = (char*)realloc(rbuf, nt);
            if (!npb || !nrb) break;
            pbuf = npb; rbuf = nrb; tcap = nt;
        }
        size_t plen = unescape_tsv_field(pes, pe_len, pbuf, tcap);
        size_t rlen = unescape_tsv_field(res, re_len, rbuf, tcap);
        if (plen == 0 || rlen == 0) continue;

        if (n_recs >= rcap) {
            rcap *= 2u;
            recs = (GrpoRec*)realloc(recs, rcap * sizeof(GrpoRec));
        }
        char* pc = (char*)malloc(plen + 1u);
        char* rc = (char*)malloc(rlen + 1u);
        memcpy(pc, pbuf, plen + 1u);
        memcpy(rc, rbuf, rlen + 1u);
        recs[n_recs].adv    = adv;
        recs[n_recs].prompt = pc;
        recs[n_recs].plen   = plen;
        recs[n_recs].resp   = rc;
        recs[n_recs].rlen   = rlen;
        n_recs++;
    }
    fclose(f);
    free(rbuf); free(pbuf); free(line);

    /* Deterministic Fisher-Yates shuffle so packed rows mix prompts & advantages */
    uint32_t rng = 20260403u;
    for (size_t i = n_recs; i > 1; i--) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        size_t j = (size_t)(rng % (uint32_t)i);
        GrpoRec tmp = recs[i - 1];
        recs[i - 1] = recs[j];
        recs[j] = tmp;
    }

    size_t cap = 64u, count = 0u, packed_rollouts = 0u;
    uint64_t total_real_toks = 0ULL;
    int32_t* in_arr      = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    int32_t* tgt_arr     = (int32_t*)malloc(cap * (size_t)S * sizeof(int32_t));
    float*   adv_arr     = (float*)malloc(cap * sizeof(float));
    float*   tok_adv_arr = (float*)malloc(cap * (size_t)S * sizeof(float));
    int32_t* ptoks       = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int32_t* rtoks       = (int32_t*)malloc((size_t)(S + 64) * sizeof(int32_t));
    int have_row = 0;
    int32_t cur_pos = 0;

    for (size_t ri = 0; ri < n_recs; ri++) {
        int32_t np = bpe_encode(bpe, recs[ri].prompt, recs[ri].plen, ptoks, S - 3);
        int32_t nr = bpe_encode(bpe, recs[ri].resp,   recs[ri].rlen, rtoks, S);
        if (np < 1 || nr < 1) continue;
        if (np + nr > S - 1) nr = (S - 1) - np;
        if (nr < 1) continue;
        sanitize_content_toks(ptoks, np);
        sanitize_content_toks(rtoks, nr);
        int32_t need = np + nr + 1;

        if (have_row && cur_pos + need > S) {
            count++;
            have_row = 0;
            cur_pos = 0;
        }
        if (!have_row) {
            if (count >= cap) {
                cap *= 2u;
                in_arr      = (int32_t*)realloc(in_arr,      cap * (size_t)S * sizeof(int32_t));
                tgt_arr     = (int32_t*)realloc(tgt_arr,     cap * (size_t)S * sizeof(int32_t));
                adv_arr     = (float*)realloc(adv_arr,       cap * sizeof(float));
                tok_adv_arr = (float*)realloc(tok_adv_arr,   cap * (size_t)S * sizeof(float));
            }
            int32_t* r_i = in_arr      + count * (size_t)S;
            int32_t* r_t = tgt_arr     + count * (size_t)S;
            float*   r_a = tok_adv_arr + count * (size_t)S;
            for (int32_t k = 0; k < S; k++) { r_i[k] = BPE_EOS_ID; r_t[k] = -1; r_a[k] = 0.0f; }
            adv_arr[count] = 1.0f;
            have_row = 1;
            cur_pos = 0;
        }

        int32_t* di = in_arr      + count * (size_t)S + cur_pos;
        int32_t* dt = tgt_arr     + count * (size_t)S + cur_pos;
        float*   da = tok_adv_arr + count * (size_t)S + cur_pos;
        float adv = recs[ri].adv;
        for (int32_t k = 0; k < np - 1; k++) { di[k] = ptoks[k]; dt[k] = -1; da[k] = 0.0f; }
        di[np - 1] = ptoks[np - 1]; dt[np - 1] = rtoks[0]; da[np - 1] = adv;
        for (int32_t j = 0; j < nr - 1; j++) {
            di[np + j] = rtoks[j];
            dt[np + j] = rtoks[j + 1];
            da[np + j] = adv;
        }
        di[np + nr - 1] = rtoks[nr - 1]; dt[np + nr - 1] = BPE_EOS_ID; da[np + nr - 1] = adv;
        di[np + nr]     = BPE_EOS_ID;    dt[np + nr]     = -1;         da[np + nr]     = 0.0f;

        cur_pos += need;
        total_real_toks += (uint64_t)need;
        packed_rollouts++;
    }
    if (have_row && cur_pos > 0) count++;

    printf("[GRPO] Packed %zu rollouts -> %zu rows (S=%d, fill=%.1f%%, eot_sep=%d)\n",
           packed_rollouts, count, S,
           count ? (100.0 * (double)total_real_toks / ((double)count * (double)S)) : 0.0,
           BPE_EOS_ID);

    for (size_t ri = 0; ri < n_recs; ri++) { free(recs[ri].prompt); free(recs[ri].resp); }
    free(recs);
    free(rtoks); free(ptoks);
    *out_in      = in_arr;
    *out_tgt     = tgt_arr;
    *out_adv     = adv_arr;
    *out_tok_adv = tok_adv_arr;
    *out_n       = count;
    return (count > 0) ? 0 : -1;
}

static char* format_chat_prompt_alloc(const SilBpe* bpe, const char* prompt, int is_first) {
    size_t fl = strlen(prompt) + 160u;
    char* buf = (char*)malloc(fl);
    int32_t cs = bpe ? bpe->chat_style : BPE_CHAT_SHALE;
    if (cs == BPE_CHAT_CHATML) {
        if (is_first) {
            snprintf(buf, fl,
                     "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n"
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
        } else {
            snprintf(buf, fl, "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
        }
    } else if (cs == BPE_CHAT_ZEPHYR) {
        if (is_first) {
            snprintf(buf, fl,
                     "<|system|>\nYou are a helpful assistant.</s>\n"
                     "<|user|>\n%s</s>\n<|assistant|>\n", prompt);
        } else {
            snprintf(buf, fl, "\n<|user|>\n%s</s>\n<|assistant|>\n", prompt);
        }
    } else {
        snprintf(buf, fl, is_first ? "User: %s\nAssistant: " : "\nUser: %s\nAssistant: ", prompt);
    }
    return buf;
}

static int32_t encode_turn_prompt(const SilBpe* bpe, const char* text, int prepend_bos, int32_t* out_ids, int32_t cap) {
    int use_bos = (prepend_bos && bpe && bpe->add_bos && bpe->bos_id >= 0 && cap > 1);
    int32_t off = use_bos ? 1 : 0;
    int32_t n = bpe_encode(bpe, text, strlen(text), out_ids + off, cap - off);
    if (n <= 0) {
        if (use_bos) { out_ids[0] = bpe->bos_id; return 1; }
        out_ids[0] = (bpe && bpe->eos_id >= 0) ? bpe->eos_id : 0;
        return 1;
    }
    if (use_bos) {
        if (out_ids[1] == bpe->bos_id) {
            memmove(out_ids, out_ids + 1, (size_t)n * sizeof(int32_t));
            return n;
        }
        out_ids[0] = bpe->bos_id;
        return n + 1;
    }
    return n;
}

static int stream_chat_chunk(const SilBpe* bpe, char* hold, int* hold_len, int hold_cap,
                             const char* piece, int32_t plen, int chat_fmt) {
    if (!piece || plen <= 0) return 0;
    if (!chat_fmt) {
        fwrite(piece, 1, (size_t)plen, stdout);
        fflush(stdout);
        return 0;
    }
    int avail = hold_cap - 1 - *hold_len;
    if (plen > avail) {
        int drop = (*hold_len > 16) ? (*hold_len - 16) : *hold_len;
        if (drop > 0) {
            fwrite(hold, 1, (size_t)drop, stdout);
            memmove(hold, hold + drop, (size_t)(*hold_len - drop));
            *hold_len -= drop;
        }
        avail = hold_cap - 1 - *hold_len;
        if (plen > avail) {
            if (*hold_len > 0) {
                fwrite(hold, 1, (size_t)(*hold_len), stdout);
                *hold_len = 0;
            }
            fwrite(piece, 1, (size_t)plen, stdout);
            fflush(stdout);
            return 0;
        }
    }
    memcpy(hold + *hold_len, piece, (size_t)plen);
    *hold_len += plen;
    hold[*hold_len] = '\0';

    const char* stops[4] = {
        (bpe->chat_style == BPE_CHAT_ZEPHYR) ? "\n<|user|>" : "\nUser:",
        "<|endoftext|>",
        "\n<|im_start|>",
        "\n<|user|>"
    };
    const char* hit = NULL;
    for (int s = 0; s < 4; s++) {
        const char* p = strstr(hold, stops[s]);
        if (p && (!hit || p < hit)) hit = p;
    }
    if (hit) {
        size_t safe = (size_t)(hit - hold);
        if (safe > 0) fwrite(hold, 1, safe, stdout);
        fflush(stdout);
        *hold_len = 0;
        return 1;
    }
    if (*hold_len > 15) {
        int safe = *hold_len - 15;
        fwrite(hold, 1, (size_t)safe, stdout);
        fflush(stdout);
        memmove(hold, hold + safe, 15u);
        *hold_len = 15;
        hold[15] = '\0';
    }
    return 0;
}

static void run_generate(const SilModel* m, const SilBpe* bpe, const char* backend_str,
                         const char* draft_path, const SilRagIndex* rag, int rag_k, const char* prompt, int max_new,
                         float temp, float top_p, float min_p, float rep_pen, int no_rep_n, int fast_int8,
                         SilKvType kv_type, uint32_t seed, int chat_fmt) {
    int32_t cap = m->cfg.max_seq_len > 512 ? m->cfg.max_seq_len : 512;
    int32_t* ptoks = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    char* rag_comb = NULL;
    const char* eff_prompt = prompt;
    if (rag) {
        size_t rcap = (rag_k <= 1) ? 560u : ((size_t)rag_k * 480u);
        size_t rmax = (size_t)cap * 2u;
        if (rmax > 3200u) rmax = 3200u;
        if (rcap > rmax) rcap = rmax;
        if (rcap < 440u) rcap = 440u;
        char* rdoc = (char*)malloc(rcap);
        if (rdoc) {
            if (sil_rag_query(rag, prompt, rag_k, rdoc, rcap) > 0) {
                size_t rl = strlen(rdoc) + strlen(prompt) + 32u;
                rag_comb = (char*)malloc(rl);
                if (rag_comb) {
                    snprintf(rag_comb, rl, "Context: %s\nQuestion: %s", rdoc, prompt);
                    eff_prompt = rag_comb;
                }
            }
            free(rdoc);
        }
    }
    char* fmt_buf = NULL;
    const char* use_prompt = eff_prompt;
    if (chat_fmt) {
        fmt_buf = format_chat_prompt_alloc(bpe, eff_prompt, 1);
        use_prompt = fmt_buf;
    }
    int32_t plen = encode_turn_prompt(bpe, use_prompt, 1, ptoks, cap);

    printf("%s", chat_fmt ? use_prompt : eff_prompt);
    fflush(stdout);
    free(fmt_buf);
    free(rag_comb);

    if (strcmp(backend_str, "spec_cpu") == 0 || strcmp(backend_str, "spec_hd4000") == 0 || strcmp(backend_str, "spec_3way") == 0) {
        if (!draft_path) { fprintf(stderr, "\n[GEN] --draft required for speculative backend!\n"); free(ptoks); return; }
        SilModel* dm = sil_model_load(draft_path);
        if (dm && m->cfg.max_seq_len > dm->cfg.max_seq_len) dm->cfg.max_seq_len = m->cfg.max_seq_len;
        SpecDraftDevice sdev = SPEC_DRAFT_CPU_AVX1;
        if (strcmp(backend_str, "spec_hd4000") == 0) sdev = SPEC_DRAFT_HD4000;
        else if (strcmp(backend_str, "spec_3way") == 0) sdev = SPEC_DRAFT_3WAY;
        SpecEngine* se = spec_engine_create(m, dm, sdev, 4, "kernels");
        if (!se) { fprintf(stderr, "\n[GEN] Speculative backend requires OpenCL.\n"); if (dm) sil_model_free(dm); free(ptoks); return; }
        int32_t* out = (int32_t*)malloc((size_t)max_new * sizeof(int32_t));
        int gen = spec_generate(se, ptoks, plen, max_new, out);
        for (int i = 0; i < gen; i++) {
            if (bpe_is_stop(bpe, out[i])) break;
            int32_t len = 0;
            const char* s = bpe_decode_token(bpe, out[i], &len);
            fwrite(s, 1, (size_t)len, stdout);
        }
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s, draft accept %.1f%% | ctx=%d)\n",
               gen, se->elapsed_sec, gen / se->elapsed_sec,
               se->total_drafted > 0 ? 100.0 * se->total_accepted / se->total_drafted : 0.0,
               m->cfg.max_seq_len);
        free(out);
        spec_engine_free(se);
        sil_model_free(dm);
        free(ptoks);
        return;
    }

    SilEngine* eng = sil_engine_create_ex(m, backend_str, 4, fast_int8, kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "\n[GEN] Failed to initialize backend '%s'.\n", backend_str);
        free(ptoks);
        return;
    }

    int need_logits = (temp > 1e-5f || rep_pen > 1.0001f || no_rep_n >= 2);
    float* logits = need_logits ? (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float)) : NULL;
    int32_t* history = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int hist_len = 0;
    for (int i = 0; i < plen && hist_len < cap; i++) history[hist_len++] = ptoks[i];
    uint32_t rng = seed ? seed : sil_seed_from_clock();
    int32_t pos = 0, tok = ptoks[0];
    int n_pre = plen - 1;
    if (n_pre > m->cfg.max_seq_len - 1) n_pre = m->cfg.max_seq_len - 1;
    if (n_pre < 0) n_pre = 0;
    double dt_pre = 0.0;
    if (n_pre > 0) {
        double tp0 = wall_sec();
        sil_engine_prefill(eng, ptoks, n_pre, 0);
        dt_pre = wall_sec() - tp0;
        pos = n_pre;
    }
    tok = ptoks[n_pre];
    double t0 = wall_sec();
    int gen = 0;
    char hold[48] = {0};
    int hold_len = 0;
    for (int i = 0; i < max_new && pos < m->cfg.max_seq_len - 1; i++) {
        int32_t next = sil_engine_forward_token(eng, tok, pos, logits);
        if (logits) next = sample_logits(logits, m->cfg.vocab_size, temp, top_p, min_p, rep_pen, history, hist_len, no_rep_n, &rng);
        if (hist_len < cap) history[hist_len++] = next;
        pos++;
        gen++;
        if (bpe_is_stop(bpe, next)) break;
        int32_t len = 0;
        const char* s = bpe_decode_token(bpe, next, &len);
        if (stream_chat_chunk(bpe, hold, &hold_len, (int)sizeof(hold), s, len, chat_fmt)) break;
        tok = next;
    }
    if (hold_len > 0) { fwrite(hold, 1, (size_t)hold_len, stdout); fflush(stdout); }
    double dt = wall_sec() - t0;
    if (n_pre > 0 && dt_pre > 1e-9) {
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s | prefill=%d tok %.2f tok/s | backend=%s | kv=%s | ctx=%d)\n",
               gen, dt, gen / (dt > 1e-6 ? dt : 1e-6), n_pre, (double)n_pre / dt_pre,
               sil_engine_name(eng), sil_kv_name(kv_type), m->cfg.max_seq_len);
    } else {
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s | backend=%s | kv=%s | ctx=%d)\n",
               gen, dt, gen / (dt > 1e-6 ? dt : 1e-6), sil_engine_name(eng), sil_kv_name(kv_type), m->cfg.max_seq_len);
    }
    free(history);
    free(ptoks);
    free(logits);
    sil_engine_free(eng);
}

static void run_chat_session(const SilModel* m, const SilBpe* bpe, const char* backend_str,
                             const char* draft_path, const SilRagIndex* rag, int rag_k, int max_new,
                             float temp, float top_p, float min_p, float rep_pen, int no_rep_n,
                             int fast_int8, SilKvType kv_type, uint32_t seed, int chat_fmt) {
    char line[512];
    if (strcmp(backend_str, "spec_cpu") == 0 || strcmp(backend_str, "spec_hd4000") == 0 || strcmp(backend_str, "spec_3way") == 0) {
        printf("[CHAT] Note: speculative backend resets KV per turn (temp=%.2f, ctx=%d | /quit or empty line to quit):\n",
               temp, m->cfg.max_seq_len);
        for (;;) {
            printf("\nPrompt> ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            size_t l = strlen(line);
            while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
            if (l == 0 || strcmp(line, "/quit") == 0) break;
            run_generate(m, bpe, backend_str, draft_path, rag, rag_k, line, max_new, temp, top_p, min_p, rep_pen, no_rep_n, fast_int8, kv_type, seed, chat_fmt);
        }
        return;
    }

    SilEngine* eng = sil_engine_create_ex(m, backend_str, 4, fast_int8, kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "[CHAT] Failed to initialize backend '%s'.\n", backend_str);
        return;
    }

    int32_t cap = m->cfg.max_seq_len > 512 ? m->cfg.max_seq_len : 512;
    int32_t* ptoks = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int32_t* history = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int need_logits = (temp > 1e-5f || rep_pen > 1.0001f || no_rep_n >= 2);
    float* logits = need_logits ? (float*)malloc((size_t)m->cfg.vocab_size * sizeof(float)) : NULL;
    uint32_t rng = seed ? seed : sil_seed_from_clock();
    int32_t pos = 0;
    int hist_len = 0;
    int turn = 0;
    double kv_mb = (double)sil_kv_cache_bytes(&m->cfg, kv_type) / (1024.0 * 1024.0);

    printf("Shale Persistent Multi-Turn Chat (backend=%s, kv=%s %.2f MB, ctx=%d, temp=%.2f, top-p=%.2f, min-p=%.2f, rep-pen=%.2f | /reset /stats /quit):\n",
           sil_engine_name(eng), sil_kv_name(kv_type), kv_mb, m->cfg.max_seq_len, temp, top_p, min_p, rep_pen);

    for (;;) {
        printf("\nPrompt> ");
        fflush(stdout);
        if (!fgets(line, sizeof(line), stdin)) break;
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (l == 0 || strcmp(line, "/quit") == 0) break;

        if (strcmp(line, "/reset") == 0) {
            sil_engine_reset_kv(eng);
            pos = 0;
            hist_len = 0;
            turn = 0;
            printf("[CHAT] KV cache reset (pos=0/%d).\n", m->cfg.max_seq_len);
            continue;
        }
        if (strcmp(line, "/stats") == 0) {
            printf("[CHAT] turns=%d | pos=%d/%d | backend=%s | kv=%s (%.2f MB)\n",
                   turn, pos, m->cfg.max_seq_len, sil_engine_name(eng), sil_kv_name(kv_type), kv_mb);
            continue;
        }

        char* rag_comb = NULL;
        const char* eff_line = line;
        if (rag) {
            size_t rcap = (rag_k <= 1) ? 560u : ((size_t)rag_k * 480u);
            size_t rmax = (size_t)cap * 2u;
            if (rmax > 3200u) rmax = 3200u;
            if (rcap > rmax) rcap = rmax;
            if (rcap < 440u) rcap = 440u;
            char* rdoc = (char*)malloc(rcap);
            if (rdoc) {
                if (sil_rag_query(rag, line, rag_k, rdoc, rcap) > 0) {
                    size_t rl = strlen(rdoc) + l + 32u;
                    rag_comb = (char*)malloc(rl);
                    if (rag_comb) {
                        snprintf(rag_comb, rl, "Context: %s\nQuestion: %s", rdoc, line);
                        eff_line = rag_comb;
                    }
                }
                free(rdoc);
            }
        }
        char* fmt_buf = NULL;
        if (chat_fmt) {
            fmt_buf = format_chat_prompt_alloc(bpe, eff_line, (pos == 0));
        } else {
            size_t fl = strlen(eff_line) + 8u;
            fmt_buf = (char*)malloc(fl);
            snprintf(fmt_buf, fl, (pos == 0) ? "%s" : "\n%s", eff_line);
        }
        int32_t plen = encode_turn_prompt(bpe, fmt_buf, (pos == 0), ptoks, cap);

        if (pos + plen + 16 >= m->cfg.max_seq_len) {
            printf("[CHAT] Context window nearly full (%d/%d) -- auto-resetting KV cache.\n", pos, m->cfg.max_seq_len);
            sil_engine_reset_kv(eng);
            pos = 0;
            hist_len = 0;
            turn = 0;
            free(fmt_buf);
            if (chat_fmt) {
                fmt_buf = format_chat_prompt_alloc(bpe, eff_line, 1);
            } else {
                size_t fl = strlen(eff_line) + 8u;
                fmt_buf = (char*)malloc(fl);
                snprintf(fmt_buf, fl, "%s", eff_line);
            }
            plen = encode_turn_prompt(bpe, fmt_buf, 1, ptoks, cap);
        }
        free(fmt_buf);
        free(rag_comb);

        for (int i = 0; i < plen && hist_len < cap; i++) history[hist_len++] = ptoks[i];
        int n_pre = plen - 1;
        if (n_pre > m->cfg.max_seq_len - 1 - pos) n_pre = m->cfg.max_seq_len - 1 - pos;
        if (n_pre < 0) n_pre = 0;
        double tp0 = wall_sec();
        if (n_pre > 0) {
            sil_engine_prefill(eng, ptoks, n_pre, pos);
            pos += n_pre;
        }
        double dt_pre = wall_sec() - tp0;

        int32_t tok = ptoks[n_pre];
        double t0 = wall_sec();
        int gen = 0;
        char hold[48] = {0};
        int hold_len = 0;
        for (int i = 0; i < max_new && pos < m->cfg.max_seq_len - 1; i++) {
            int32_t next = sil_engine_forward_token(eng, tok, pos, logits);
            if (logits) next = sample_logits(logits, m->cfg.vocab_size, temp, top_p, min_p, rep_pen, history, hist_len, no_rep_n, &rng);
            if (hist_len < cap) history[hist_len++] = next;
            pos++;
            gen++;
            if (bpe_is_stop(bpe, next)) break;
            int32_t len = 0;
            const char* s = bpe_decode_token(bpe, next, &len);
            if (stream_chat_chunk(bpe, hold, &hold_len, (int)sizeof(hold), s, len, chat_fmt)) break;
            tok = next;
        }
        if (hold_len > 0) { fwrite(hold, 1, (size_t)hold_len, stdout); fflush(stdout); }
        double dt = wall_sec() - t0;
        turn++;
        printf("\n[STATS] %d tokens in %.3fs (%.2f tok/s | prefill=%d tok %.2f tok/s | pos=%d/%d | backend=%s | kv=%s)\n",
               gen, dt, gen / (dt > 1e-6 ? dt : 1e-6), n_pre, n_pre / (dt_pre > 1e-6 ? dt_pre : 1e-6),
               pos, m->cfg.max_seq_len, sil_engine_name(eng), sil_kv_name(kv_type));
    }

    free(logits);
    free(history);
    free(ptoks);
    sil_engine_free(eng);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Shale CLI (2013 Ivy Bridge + Kepler GK208 + HD 4000 LLM Engine):\n"
               "  --backends\n"
               "  --self-test\n"
               "  --self-test-kv                         (CPU-only .silkv prompt-prefix snapshot parity check)\n"
               "  --self-test-crema                      (CPU-only CREMA 4-way off-policy ablation + EMA check)\n"
               "  --train-bpe <corpus> <out_bpe> [vocab=4096] [max_mb=4]\n"
               "  --build-rag-index <in.txt[,...]> <out.silrag>\n"
               "  --train-check\n"
               "  --train-check-dual\n"
               "  --train <corpus> <bpe> <out_prefix> [--size 2m|13m|25m|50m|85m|125m|300m|moe1.3b|moe1.5b] [--steps N] [--batch N] [--seq-len N] [--max-seq N]\n"
               "          [--grad-accum K] [--dual-gpu] [--hd4000-ga M] [--dual-fp16] [--grad-ckpt] [--qat] [--qat-after N] [--sft] [--orpo] [--orpo-lambda F] [--grpo] [--grpo-clip F] [--crema-beta F] [--crema-ref fp32.sil] [--crema-kl-clip F] [--crema-no-center]\n"
               "          [--subln] [--opt adamw|muon|normuon] [--qknorm] [--vres] [--softcap] [--attnres] [--seed U] [--lr-sched wsd|cosine|decay|constant] [--lr F] [--min-lr F]\n"
               "          [--data-offset U64] [--data-len U64] [--rho-keep F] [--rho-after N] [--rho-ref-loss file.silloss] [--mtp] [--mtp-weight F] [--mtp-warmup N]\n"
               "          [--moe-experts N] [--moe-top-k N] [--moe-dff N] [--moe-shared-dff N] [--moe-first-layer N] [--moe-bias-lr F]\n"
               "          [--ckpt-every N] [--eval-every N] [--eval-corpus path] [--resume file.silckpt]\n"
               "          [--init-from file_fp32.sil] [--tok-cache file.siltok] [--max-train-mb N] [--profile]\n"
               "  --quantize <in_fp32.sil> <out.sil> <q4|t158> [--fp16-head|--fp32-head|--quant-head]\n"
               "  --import-gguf <in.gguf> <out.sil> <out.silbpe> [--quant q4|t158|fp32] [--max-seq N]\n"
               "  --verify <model.sil> [draft.sil]\n"
               "  --eval <model.sil> <bpe> <corpus> [--fast-int8]\n"
               "  --eval-useful <model.sil> <bpe> <in_valid> <ood_valid> [--chat-fmt] [--rag file.txt]\n"
               "  --score-mc <model.sil> <bpe> <in.tsv> <out.tsv> [--backend B] [--threads N] [--max-items N] [--ctx N]\n"
               "  --gen-batch <model.sil> <bpe> <in.tsv> <out.tsv> [--backend B] [--threads N] [--tokens N] [--n-samples G] [--temp T] [--top-p P] [--min-p F] [--rep-pen R] [--seed U] [--chat-fmt] [--ctx N]\n"
               "  --gen-batch-server <model.sil> <bpe> [same optional flags as --gen-batch; reads in.tsv\\tout.tsv[\\tseed] or QUIT on stdin]\n"
               "  --serve <model.sil> <bpe> [--host 127.0.0.1] [--port 8080] [--backend B] [--threads N] [--kv fp16|int8|fp32] [--ctx N] [--rag path] [--rag-k K] [--fast-int8] [--model-id ID]\n"
               "  --inspect-moe <model.sil> <bpe> <probes.tsv> <out.json> [--backend B] [--threads N] [--max-toks N] [--knockout] [--ko-toks N]\n"
               "  --clone-split-moe <in_fp32.sil> <out_fp32.sil> --layer L --src E0 --dst E1 [--noise F] [--seed U]\n"
               "  --bench <target.sil> [draft.sil]\n"
               "  --bench-power <model.sil> [seconds=2]\n"
               "  --bench-shapes\n"
               "  --generate <model.sil> <bpe> [--backend scalar|cpu|cpu_int8|gt740m|mega|hd4000|hd4000_mega|spec_cpu|spec_hd4000|spec_3way]\n"
               "             [--fast-int8] [--kv fp32|fp16|int8] [--ctx N] [--chat-fmt] [--draft d.sil] [--rag file.txt] [--rag-k K] [--prompt \"...\"]\n"
               "             [--tokens N] [--temp T] [--top-p P] [--min-p F] [--rep-pen R] [--no-repeat-ngram N] [--seed U]\n"
               "  --chat <model.sil> <bpe> [--backend ...] [--fast-int8] [--kv ...] [--ctx N] [--chat-fmt|--no-chat-fmt] [--draft d.sil] [--rag file.txt] [--rag-k K] [--temp T] [--top-p P] [--min-p F] [--rep-pen R] [--no-repeat-ngram N] [--seed U]\n");
        return 0;
    }

    if (strcmp(argv[1], "--backends") == 0) {
        sil_backend_list_print();
        return 0;
    }

    if (strcmp(argv[1], "--self-test") == 0) {
        return cmd_self_test();
    }

    if (strcmp(argv[1], "--self-test-kv") == 0) {
        return cmd_self_test_kv();
    }

    if (strcmp(argv[1], "--self-test-crema") == 0) {
        printf("[SELF-TEST-CREMA] Running CREMA (arXiv:2612.40955) off-policy ablation & EMA blend check...\n");
        int fail = sil_crema_run_ablation_test(1);
        /* Verify CPU --avg-sil EMA weight blend on two tiny synthetic FP32 models */
        SilConfig cc = {0};
        cc.vocab_size = 64; cc.d_model = 32; cc.n_layers = 1; cc.n_heads = 2; cc.n_kv_heads = 1;
        cc.head_dim = 16; cc.d_ff = 64; cc.max_seq_len = 32; cc.rope_theta = 10000.0f;
        cc.rms_eps = 1e-5f; cc.quant_type = SIL_QUANT_FP32; cc.tied_embeddings = 1;
        SilModel* ma = sil_model_create_synthetic(&cc, 101u);
        SilModel* mb = sil_model_create_synthetic(&cc, 202u);
        const char* pa = "shale_crema_ema_a.sil";
        const char* pb = "shale_crema_ema_b.sil";
        const char* po = "shale_crema_ema_out.sil";
        int ema_ok = 0;
        if (ma && mb && sil_model_save(ma, pa) == 0 && sil_model_save(mb, pb) == 0) {
            const char* ins[2] = { pa, pb };
            double wts[2] = { 0.85, 0.15 };
            if (eval_avg_sil(po, ins, wts, 2) == 0) {
                SilModel* mo = sil_model_load(po);
                if (mo) {
                    float max_e = 0.0f;
                    for (int i = 0; i < cc.vocab_size * cc.d_model; i++) {
                        float exp_v = 0.85f * ma->token_emb[i] + 0.15f * mb->token_emb[i];
                        float d = fabsf(mo->token_emb[i] - exp_v);
                        if (d > max_e) max_e = d;
                    }
                    ema_ok = (max_e < 1e-6f);
                    printf("  [%s] CREMA --avg-sil EMA blend (0.85/0.15) | max_err=%.8f\n",
                           ema_ok ? "PASS" : "FAIL", max_e);
                    sil_model_free(mo);
                }
            }
        }
        remove(pa); remove(pb); remove(po);
        if (ma) sil_model_free(ma);
        if (mb) sil_model_free(mb);
        if (!ema_ok) fail = 1;
        printf("[SELF-TEST-CREMA] %s\n", fail == 0 ? "ALL CHECKS PASSED" : "FAILED");
        return fail;
    }

    if (strcmp(argv[1], "--train-bpe") == 0 && argc >= 4) {
        int vocab = (argc >= 5) ? atoi(argv[4]) : 4096;
        size_t max_b = (size_t)((argc >= 6) ? atoi(argv[5]) : 4) * 1024u * 1024u;
        SilBpe* bpe = bpe_train(argv[2], vocab, max_b);
        if (!bpe) return 1;
        bpe_save(bpe, argv[3]);
        bpe_free(bpe);
        return 0;
    }

    if (strcmp(argv[1], "--build-rag-index") == 0 && argc >= 4) {
        double t0 = wall_sec();
        SilRagIndex* idx = sil_rag_load(argv[2]);
        if (!idx) {
            fprintf(stderr, "[RAG] Failed to load source pack(s): %s\n", argv[2]);
            return 1;
        }
        double t1 = wall_sec();
        if (sil_rag_save(idx, argv[3]) != 0) {
            fprintf(stderr, "[RAG] Failed to write index: %s\n", argv[3]);
            sil_rag_free(idx);
            return 1;
        }
        double t2 = wall_sec();
        long fsz = -1;
        FILE* ff = fopen(argv[3], "rb");
        if (ff) { fseek(ff, 0, SEEK_END); fsz = ftell(ff); fclose(ff); }
        printf("[RAG] Built %s | docs=%d | bytes=%ld (%.2f MB) | build=%.3fs save=%.3fs\n",
               argv[3], sil_rag_doc_count(idx), fsz, (fsz > 0) ? (double)fsz / (1024.0 * 1024.0) : 0.0,
               t1 - t0, t2 - t1);
        sil_rag_free(idx);
        return 0;
    }

    if (strcmp(argv[1], "--train-check") == 0) {
#if SIL_HAVE_D3D12_PC
        int rc = d3d12_pc_train_sanity_check("kernels");
  #if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
        int wrc = vk_wmma_sanity_check("build/spv");
        if (wrc != 0) rc = wrc;
        int wtrc = vk_wmma_train_sanity_check("build/spv");
        if (wtrc != 0) rc = wtrc;
  #endif
        return rc == 0 ? 0 : 1;
#else
        return train_sanity_check("kernels") == 0 ? 0 : 1;
#endif
    }

    if (strcmp(argv[1], "--wmma-check") == 0) {
#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
        int wrc = vk_wmma_sanity_check("build/spv");
        int wtrc = vk_wmma_train_sanity_check("build/spv");
        return (wrc == 0 && wtrc == 0) ? 0 : 1;
#else
        printf("[VK-WMMA] Windows-only Vulkan VK_KHR_cooperative_matrix backend not compiled in this build.\n");
        return 1;
#endif
    }

    if (strcmp(argv[1], "--train-check-dual") == 0) {
        return train_sanity_check_hd4000("kernels") == 0 ? 0 : 1;
    }

    if (strcmp(argv[1], "--train") == 0 && argc >= 5) {
        const char* corpus = argv[2];
        const char* bpe_path = argv[3];
        const char* prefix = argv[4];
        int model_size = 13;
        int steps = 350;
        int batch_size = 8;
        int seq_len = 128;
        int grad_accum = 1;
        int dual_gpu = 0;
        int hd4000_ga = 0;
        int dual_fp16 = 0;
        int grad_ckpt = 0;
        int qat = 0;
        int qat_after = 0;
        int qat_warmup = 0;
        const char* train_backend = "auto";
        int sft_mode = 0;
        int orpo_mode = 0;
        float orpo_lambda = 0.1f;
        int grpo_mode = 0;
        float grpo_clip = 2.0f;
        int grpo_norm_len = 0;
        float crema_kl_beta = 0.0f;
        float crema_kl_clip = 10.0f;
        int crema_no_center = 0;
        const char* crema_ref_path = NULL;
        int use_muon = 0;
        int use_subln = 0;
        uint32_t arch_flags = 0;
        uint32_t custom_seed = 0;
        int lr_sched = 1; /* default WSD */
        int ckpt_every = 100;
        int ckpt_keep = 0;
        int eval_every = 100;
        int max_train_mb = 12;
        int max_seq = 256;
        int sac_full_layers = 0;
        float custom_rope_theta = 10000.0f;
        int profile_gpu = 0;
        const char* resume_path = NULL;
        const char* init_path = NULL;
        const char* eval_corpus = corpus;
        const char* tok_cache = NULL;
        const char* rho_ref_path = NULL;
        uint64_t data_offset = 0ULL;
        uint64_t data_len = 0ULL;
        float rho_keep = 0.0f;
        float rho_drop_top = -1.0f;
        int rho_after = 0;
        int mtp_enable = 0;
        float mtp_weight = 0.3f;
        int mtp_warmup = 0;
        int32_t moe_experts = 0;
        int32_t moe_top_k = 2;
        int32_t moe_dff = 0;
        int32_t moe_shared_dff = -1;
        int32_t moe_first_layer = 1;
        float moe_bias_lr = 1e-3f;
        float moe_cap_factor = 0.0f;
        int32_t moe_pe_steps = 0;
        float custom_lr = -1.0f;
        float custom_min_lr = -1.0f;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
                const char* sz = argv[++i];
                if (strcmp(sz, "moe1.5b") == 0) model_size = 1500;
                else if (strcmp(sz, "moe1.3b") == 0) model_size = 1300;
                else if (strcmp(sz, "300m") == 0) model_size = 300;
                else if (strcmp(sz, "125m") == 0) model_size = 125;
                else if (strcmp(sz, "85m") == 0) model_size = 85;
                else if (strcmp(sz, "50m") == 0) model_size = 50;
                else if (strcmp(sz, "25m") == 0) model_size = 25;
                else if (strcmp(sz, "2m") == 0) model_size = 2;
                else model_size = 13;
            }
            else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) { steps = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
                batch_size = atoi(argv[++i]);
                if (batch_size < 1) batch_size = 1;
            }
            else if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) {
                seq_len = atoi(argv[++i]);
                if (seq_len < 16) seq_len = 16;
                if (seq_len > 4096) seq_len = 4096;
            }
            else if (strcmp(argv[i], "--grad-accum") == 0 && i + 1 < argc) {
                grad_accum = atoi(argv[++i]);
                if (grad_accum < 1) grad_accum = 1;
            }
            else if (strcmp(argv[i], "--dual-gpu") == 0) { dual_gpu = 1; }
            else if (strcmp(argv[i], "--hd4000-ga") == 0 && i + 1 < argc) {
                hd4000_ga = atoi(argv[++i]);
                dual_gpu = 1;
            }
            else if (strcmp(argv[i], "--dual-fp16") == 0) { dual_fp16 = 1; dual_gpu = 1; }
            else if (strcmp(argv[i], "--grad-ckpt") == 0) { grad_ckpt = 1; }
            else if (strcmp(argv[i], "--qat") == 0) { qat = 1; }
            else if (strcmp(argv[i], "--qat-after") == 0 && i + 1 < argc) { qat_after = atoi(argv[++i]); qat = 1; }
            else if (strcmp(argv[i], "--qat-warmup") == 0 && i + 1 < argc) { qat_warmup = atoi(argv[++i]); qat = 1; }
            else if (strcmp(argv[i], "--train-backend") == 0 && i + 1 < argc) { train_backend = argv[++i]; }
            else if (strcmp(argv[i], "--sft") == 0) { sft_mode = 1; }
            else if (strcmp(argv[i], "--orpo") == 0) { orpo_mode = 1; }
            else if (strcmp(argv[i], "--orpo-lambda") == 0 && i + 1 < argc) { orpo_mode = 1; orpo_lambda = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--grpo") == 0) { grpo_mode = 1; }
            else if (strcmp(argv[i], "--grpo-clip") == 0 && i + 1 < argc) { grpo_mode = 1; grpo_clip = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--grpo-norm-len") == 0 && i + 1 < argc) { grpo_mode = 1; grpo_norm_len = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--crema-beta") == 0 && i + 1 < argc) { grpo_mode = 1; crema_kl_beta = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--crema-ref") == 0 && i + 1 < argc) { crema_ref_path = argv[++i]; }
            else if (strcmp(argv[i], "--crema-kl-clip") == 0 && i + 1 < argc) { crema_kl_clip = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--crema-no-center") == 0) { crema_no_center = 1; }
            else if (strcmp(argv[i], "--sac-full") == 0 && i + 1 < argc) { sac_full_layers = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--rope-theta") == 0 && i + 1 < argc) { custom_rope_theta = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--subln") == 0) { use_subln = 1; }
            else if (strcmp(argv[i], "--qknorm") == 0) { arch_flags |= SIL_FLAG_QKNORM; }
            else if (strcmp(argv[i], "--vres") == 0) { arch_flags |= SIL_FLAG_VRES; }
            else if (strcmp(argv[i], "--softcap") == 0) { arch_flags |= SIL_FLAG_SOFTCAP; }
            else if (strcmp(argv[i], "--attnres") == 0) { arch_flags |= SIL_FLAG_ATTNRES; }
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) { custom_seed = (uint32_t)strtoul(argv[++i], NULL, 10); }
            else if (strcmp(argv[i], "--opt") == 0 && i + 1 < argc) {
                const char* opt_s = argv[++i];
                if (strcmp(opt_s, "normuon") == 0) use_muon = 2;
                else if (strcmp(opt_s, "muon") == 0) use_muon = 1;
                else use_muon = 0;
            }
            else if (strcmp(argv[i], "--ckpt-every") == 0 && i + 1 < argc) { ckpt_every = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--ckpt-keep") == 0 && i + 1 < argc) { ckpt_keep = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--eval-every") == 0 && i + 1 < argc) { eval_every = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--eval-corpus") == 0 && i + 1 < argc) { eval_corpus = argv[++i]; }
            else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) { custom_lr = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--min-lr") == 0 && i + 1 < argc) { custom_min_lr = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--max-train-mb") == 0 && i + 1 < argc) { max_train_mb = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
                max_seq = atoi(argv[++i]);
                if (max_seq < 128) max_seq = 128;
                if (max_seq > 4096) max_seq = 4096;
            }
            else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) { resume_path = argv[++i]; }
            else if (strcmp(argv[i], "--init-from") == 0 && i + 1 < argc) { init_path = argv[++i]; }
            else if (strcmp(argv[i], "--tok-cache") == 0 && i + 1 < argc) { tok_cache = argv[++i]; }
            else if (strcmp(argv[i], "--data-offset") == 0 && i + 1 < argc) { data_offset = (uint64_t)strtoull(argv[++i], NULL, 10); }
            else if (strcmp(argv[i], "--data-len") == 0 && i + 1 < argc) { data_len = (uint64_t)strtoull(argv[++i], NULL, 10); }
            else if (strcmp(argv[i], "--rho-keep") == 0 && i + 1 < argc) { rho_keep = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--rho-drop-top") == 0 && i + 1 < argc) { rho_drop_top = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--rho-after") == 0 && i + 1 < argc) { rho_after = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--rho-ref-loss") == 0 && i + 1 < argc) { rho_ref_path = argv[++i]; }
            else if (strcmp(argv[i], "--mtp") == 0) { mtp_enable = 1; }
            else if (strcmp(argv[i], "--mtp-weight") == 0 && i + 1 < argc) { mtp_enable = 1; mtp_weight = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--mtp-warmup") == 0 && i + 1 < argc) { mtp_enable = 1; mtp_warmup = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-experts") == 0 && i + 1 < argc) { moe_experts = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-top-k") == 0 && i + 1 < argc) { moe_top_k = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-dff") == 0 && i + 1 < argc) { moe_dff = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-shared-dff") == 0 && i + 1 < argc) { moe_shared_dff = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-first-layer") == 0 && i + 1 < argc) { moe_first_layer = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--moe-bias-lr") == 0 && i + 1 < argc) { moe_bias_lr = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--moe-cap-factor") == 0 && i + 1 < argc) { moe_cap_factor = (float)atof(argv[++i]); }
            else if (strcmp(argv[i], "--moe-pe-steps") == 0 && i + 1 < argc) { moe_pe_steps = atoi(argv[++i]); }
            else if (strcmp(argv[i], "--profile") == 0) { profile_gpu = 1; }
            else if (strcmp(argv[i], "--lr-sched") == 0 && i + 1 < argc) {
                const char* ls = argv[++i];
                if (strcmp(ls, "cosine") == 0) lr_sched = 0;
                else if (strcmp(ls, "decay") == 0) lr_sched = 2;
                else if (strcmp(ls, "constant") == 0) lr_sched = 3;
                else if (strcmp(ls, "sqrt_decay") == 0) lr_sched = 4;
                else lr_sched = 1;
            }
        }
        if (max_seq < seq_len) max_seq = seq_len;
        if (!tok_cache && max_train_mb > 15 && strcmp(eval_corpus, corpus) == 0) {
            printf("[WARN] --max-train-mb=%d overlaps held-out eval offset at 15 MB!\n", max_train_mb);
        }
        SilBpe* bpe = bpe_load(bpe_path);
        if (!bpe) { fprintf(stderr, "Cannot load BPE %s\n", bpe_path); return 1; }
        size_t n_toks = 0, sft_n = 0, orpo_n = 0, grpo_n = 0;
        int32_t* toks = NULL;
        SilTokMap tok_map;
        memset(&tok_map, 0, sizeof(tok_map));
        SilMmapFile rho_mf;
        memset(&rho_mf, 0, sizeof(rho_mf));
        const uint8_t* rho_ref_u8 = NULL;
        uint64_t rho_ref_n = 0ULL;
        float rho_ref_scale = 0.05f;
        int32_t* sft_in = NULL;
        int32_t* sft_tgt = NULL;
        int32_t* orpo_w_in = NULL;
        int32_t* orpo_w_tgt = NULL;
        int32_t* orpo_l_in = NULL;
        int32_t* orpo_l_tgt = NULL;
        int32_t* grpo_in = NULL;
        int32_t* grpo_tgt = NULL;
        float*   grpo_adv = NULL;
        float*   grpo_tok_adv = NULL;
        if (grpo_mode) {
            if (load_grpo_dataset(bpe, corpus, seq_len, &grpo_in, &grpo_tgt, &grpo_adv, &grpo_tok_adv, &grpo_n) != 0) {
                fprintf(stderr, "[GRPO] No valid adv\\tprompt\\tresponse rows in %s\n", corpus);
                bpe_free(bpe);
                return 1;
            }
            printf("[GRPO] Loaded %zu packed GRPO rows from %s (S=%d, clip=%.2f)\n", grpo_n, corpus, seq_len, grpo_clip);
        } else if (orpo_mode) {
            if (load_orpo_dataset(bpe, corpus, seq_len, &orpo_w_in, &orpo_w_tgt, &orpo_l_in, &orpo_l_tgt, &orpo_n) != 0) {
                fprintf(stderr, "[ORPO] No valid User/Chosen/Rejected pairs in %s\n", corpus);
                bpe_free(bpe);
                return 1;
            }
            printf("[ORPO] Loaded %zu preference pairs from %s (S=%d, lambda=%.3f)\n", orpo_n, corpus, seq_len, orpo_lambda);
        } else if (sft_mode) {
            if (load_sft_dataset(bpe, corpus, seq_len, &sft_in, &sft_tgt, &sft_n) != 0) {
                fprintf(stderr, "[SFT] No valid User/Assistant blocks in %s\n", corpus);
                bpe_free(bpe);
                return 1;
            }
            printf("[SFT] Loaded %zu masked instruction pairs from %s (S=%d)\n", sft_n, corpus, seq_len);
        } else {
            double td0 = wall_sec();
            if (tok_cache) {
                if (load_tok_cache_mmap(tok_cache, bpe->vocab_size, &tok_map) == 0) {
                    if (tok_map.u16) {
                        printf("[DATA] Mapped %llu tokens (u16 zero-copy) from %s in %.4fs\n",
                               (unsigned long long)tok_map.n_tok, tok_cache, wall_sec() - td0);
                    } else {
                        toks = tok_map.owned ? tok_map.owned : (int32_t*)tok_map.i32;
                        n_toks = (size_t)tok_map.n_tok;
                        printf("[DATA] Loaded %llu cached tokens (%s) from %s in %.4fs\n",
                               (unsigned long long)tok_map.n_tok, tok_map.is_mmap ? "i32 mmap" : "i32 ram",
                               tok_cache, wall_sec() - td0);
                    }
                }
            }
            if (!toks && !tok_map.u16) {
                size_t cap_b = (max_train_mb > 0) ? ((size_t)max_train_mb * 1024u * 1024u) : 0u;
                toks = bpe_encode_file(bpe, corpus, cap_b, &n_toks);
                printf("[DATA] Encoded %zu tokens from %s (%d MB cap) in %.2fs\n", n_toks, corpus, max_train_mb, wall_sec() - td0);
                if (tok_cache && toks && n_toks > 0) {
                    if (save_tok_cache(tok_cache, bpe->vocab_size, toks, n_toks) == 0) {
                        printf("[DATA] Wrote binary token cache -> %s\n", tok_cache);
                    }
                }
            }
            if (rho_ref_path) {
                if (load_loss_cache_mmap(rho_ref_path, bpe->vocab_size, &rho_mf, &rho_ref_u8, &rho_ref_n, &rho_ref_scale) == 0) {
                    printf("[RHO] Mapped %llu reference loss bytes from %s (scale=%.4f)\n",
                           (unsigned long long)rho_ref_n, rho_ref_path, rho_ref_scale);
                } else {
                    fprintf(stderr, "[RHO] Warning: failed to mmap reference loss file %s (falling back to online excess-loss)\n",
                            rho_ref_path);
                }
            }
        }

        SilConfig cfg = {0};
        if (model_size == 1300 || model_size == 1500) {
            if (moe_experts <= 0) moe_experts = 16;
            if (moe_dff <= 0) moe_dff = (model_size == 1500) ? 1152 : 1024;
            if (moe_shared_dff < 0) moe_shared_dff = 1024;
        }
        if (moe_experts > 0) arch_flags |= SIL_FLAG_MOE;
        int base_sz = (model_size == 1300 || model_size == 1500) ? 300 : model_size;
        cfg.vocab_size = bpe->vocab_size;
        cfg.d_model    = (base_sz == 300) ? 1024 : ((base_sz == 125) ? 768  : ((base_sz == 85) ? 704  : ((base_sz == 50) ? 576  : ((base_sz == 25) ? 448  : ((base_sz == 13) ? 320 : 160)))));
        cfg.n_layers   = (base_sz == 300) ? 24   : ((base_sz == 125) ? 18   : ((base_sz == 85) ? 16   : ((base_sz == 50) ? 14   : ((base_sz == 25) ? 12   : ((base_sz == 13) ? 10  : 4)))));
        cfg.n_heads    = (base_sz == 300) ? 16   : ((base_sz == 125) ? 12   : ((base_sz == 85) ? 22   : ((base_sz == 50) ? 18   : ((base_sz == 25) ? 14   : ((base_sz == 13) ? 10  : 5)))));
        cfg.n_kv_heads = (base_sz == 300) ? 4    : ((base_sz == 125) ? 4    : ((base_sz == 2)  ? 1    : 2));
        cfg.head_dim   = (base_sz == 300) ? 64   : ((base_sz == 125) ? 64   : 32);
        cfg.d_ff       = (base_sz == 300) ? 3072 : ((base_sz == 125) ? 2048 : ((base_sz == 85) ? 1920 : ((base_sz == 50) ? 1664 : ((base_sz == 25) ? 1280 : ((base_sz == 13) ? 960 : 480)))));
        cfg.max_seq_len = max_seq;
        cfg.rope_theta = (custom_rope_theta > 0.0f) ? custom_rope_theta : 10000.0f;
        cfg.rms_eps    = 1e-5f;
        cfg.quant_type = SIL_QUANT_FP32;
        cfg.tied_embeddings = 1;
        cfg.use_subln = use_subln;
        cfg.arch_flags = arch_flags;

        float def_lr = (base_sz == 300) ? 2.5e-4f : ((base_sz == 125) ? 3e-4f : ((base_sz == 85) ? 3e-4f : ((base_sz == 50) ? 4e-4f : ((base_sz == 25) ? 5e-4f : ((base_sz == 13) ? 8e-4f : 1.5e-3f)))));
        uint32_t def_seed = (model_size == 1500) ? 150026u : ((model_size == 1300) ? 130026u : ((base_sz == 300) ? 30026u : ((base_sz == 125) ? 12526u : ((base_sz == 85) ? 8526u : ((base_sz == 50) ? 5026u : ((base_sz == 25) ? 3026u : ((base_sz == 13) ? 2026u : 1337u)))))));
        SilTrainOpts opts = {0};
        opts.batch_size   = batch_size;
        opts.seq_len      = seq_len;
        opts.steps        = steps;
        opts.lr           = (custom_lr > 0.0f) ? custom_lr : def_lr;
        opts.min_lr       = (custom_min_lr > 0.0f) ? custom_min_lr : (opts.lr * 0.1f);
        opts.weight_decay = 0.01f;
        opts.grad_clip    = 1.0f;
        opts.qat_t158     = qat;
        opts.qat_after    = qat_after;
        opts.qat_warmup   = qat_warmup;
        opts.grad_accum   = grad_accum;
        opts.dual_gpu     = dual_gpu;
        opts.hd4000_ga    = hd4000_ga;
        opts.dual_fp16    = dual_fp16;
        opts.grad_ckpt    = grad_ckpt;
        opts.use_muon     = use_muon;
        opts.lr_sched     = lr_sched;
        opts.ckpt_every   = ckpt_every;
        opts.eval_every   = eval_every;
        opts.profile_gpu  = profile_gpu;
        opts.eot_id       = (sft_mode || orpo_mode || grpo_mode) ? BPE_EOS_ID : ((bpe->mode == BPE_MODE_SHALE) ? BPE_EOS_ID : ((bpe->eot_id >= 0) ? bpe->eot_id : bpe->eos_id));
        opts.seed         = custom_seed ? custom_seed : def_seed;
        opts.out_prefix   = prefix;
        opts.resume_path  = resume_path;
        opts.init_path    = init_path;
        opts.corpus_path  = eval_corpus;
        opts.bpe          = bpe;
        opts.sft_mode     = sft_mode;
        opts.sft_in       = sft_in;
        opts.sft_tgt      = sft_tgt;
        opts.sft_n_seqs   = sft_n;
        opts.orpo_mode    = orpo_mode;
        opts.orpo_lambda  = orpo_lambda;
        opts.orpo_w_in    = orpo_w_in;
        opts.orpo_w_tgt   = orpo_w_tgt;
        opts.orpo_l_in    = orpo_l_in;
        opts.orpo_l_tgt    = orpo_l_tgt;
        opts.orpo_n_pairs  = orpo_n;
        opts.grpo_mode     = grpo_mode;
        opts.grpo_adv_clip = grpo_clip;
        opts.grpo_norm_len = grpo_norm_len;
        opts.grpo_in       = grpo_in;
        opts.grpo_tgt      = grpo_tgt;
        opts.grpo_adv      = grpo_adv;
        opts.grpo_tok_adv  = grpo_tok_adv;
        opts.grpo_n_seqs   = grpo_n;
        opts.crema_kl_beta      = crema_kl_beta;
        opts.crema_score_center = crema_no_center ? 0 : 1;
        opts.crema_kl_clip      = (crema_kl_clip > 0.0f) ? crema_kl_clip : 10.0f;
        opts.crema_ref_path     = crema_ref_path;
        opts.ckpt_keep     = ckpt_keep;
        opts.sac_full_layers = sac_full_layers;
        opts.tokens_u16    = tok_map.u16;
        opts.n_tokens_u16  = tok_map.u16 ? tok_map.n_tok : 0ULL;
        opts.data_offset   = data_offset;
        opts.data_len      = data_len;
        opts.rho_keep      = rho_keep;
        opts.rho_drop_top  = rho_drop_top;
        opts.rho_after     = rho_after;
        opts.rho_ref_u8    = rho_ref_u8;
        opts.rho_ref_n     = rho_ref_n;
        opts.rho_ref_scale = rho_ref_scale;
        opts.mtp_enable    = mtp_enable;
        opts.mtp_weight    = mtp_weight;
        opts.mtp_warmup    = mtp_warmup;
        opts.moe_n_experts   = moe_experts;
        opts.moe_top_k       = moe_top_k;
        opts.moe_d_ff_expert = (moe_dff > 0) ? moe_dff : cfg.d_ff;
        opts.moe_d_ff_shared = (moe_shared_dff >= 0) ? moe_shared_dff : 0;
        opts.moe_first_layer = moe_first_layer;
        opts.moe_bias_lr     = moe_bias_lr;
        opts.moe_cap_factor  = moe_cap_factor;
        opts.moe_pe_steps    = moe_pe_steps;

#if SIL_HAVE_D3D12_PC
        SilModel* fp32 = NULL;
        int used_vk_wmma = 0;
  #if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
        if (strcmp(train_backend, "d3d12") != 0 && vk_wmma_is_available()) {
            fp32 = vk_wmma_train_model(&cfg, toks, n_toks, &opts, "build/spv");
            if (fp32) used_vk_wmma = 1;
            else if (strcmp(train_backend, "auto") == 0) {
                printf("[TRAIN] Falling back to D3D12-PC trainer.\n");
            }
        }
  #else
        (void)train_backend;
  #endif
        if (!fp32 && strcmp(train_backend, "vk_wmma") != 0) {
            if (tok_map.u16 && !toks) {
                fprintf(stderr, "[TRAIN] Zero-copy u16 mmap >2B tokens requires --train-backend vk_wmma.\n");
            } else {
                fp32 = d3d12_pc_train_model(&cfg, toks, n_toks, &opts, "kernels");
            }
        }
#else
        (void)train_backend;
        int used_vk_wmma = 0;
        SilModel* fp32 = NULL;
        if (tok_map.u16 && !toks) {
            fprintf(stderr, "[TRAIN] Zero-copy u16 mmap tokens require the Vulkan WMMA trainer.\n");
        } else {
            fp32 = train_model_gt740m(&cfg, toks, n_toks, &opts, "kernels");
        }
#endif
        if (tok_map.is_mmap || tok_map.owned) sil_tok_map_close(&tok_map);
        else free(toks);
        if (rho_ref_u8) sil_mmap_close(&rho_mf);
        free(sft_in);
        free(sft_tgt);
        free(orpo_w_in);
        free(orpo_w_tgt);
        free(orpo_l_in);
        free(orpo_l_tgt);
        free(grpo_in);
        free(grpo_tgt);
        free(grpo_adv);
        free(grpo_tok_adv);
        bpe_free(bpe);
        if (!fp32) return 1;

        char path[512];
        int head_mode = 0;
        if (used_vk_wmma && qat) head_mode = 2; /* tied FP16 lm_head matches vk_wmma training */
        else if (fp32->cfg.arch_flags & SIL_FLAG_FP16_HEAD) head_mode = 2;
        else if (fp32->cfg.arch_flags & SIL_FLAG_FP32_HEAD) head_mode = 1;
        snprintf(path, sizeof(path), "%s_fp32.sil", prefix); sil_model_save(fp32, path);
        SilModel* q4   = sil_model_quantize_opts(fp32, SIL_QUANT_Q4_0, head_mode);
        snprintf(path, sizeof(path), "%s_q4.sil", prefix);   sil_model_save(q4, path);
        SilModel* t158 = sil_model_quantize_opts(fp32, SIL_QUANT_T158, head_mode);
        snprintf(path, sizeof(path), "%s_t158.sil", prefix); sil_model_save(t158, path);
        printf("[EXPORT] Saved %s_{fp32,q4,t158}.sil%s\n", prefix,
               (head_mode == 2) ? " (fp16 lm_head)" : ((head_mode == 1) ? " (fp32 lm_head)" : ""));

        sil_model_free(t158);
        sil_model_free(q4);
        sil_model_free(fp32);
        return 0;
    }

    if (strcmp(argv[1], "--quantize") == 0 && argc >= 5) {
        SilModel* m = sil_model_load(argv[2]);
        if (!m) return 1;
        int q = (strcmp(argv[4], "t158") == 0) ? SIL_QUANT_T158 : SIL_QUANT_Q4_0;
        int head_mode = 0;
        if (m->cfg.arch_flags & SIL_FLAG_FP16_HEAD) head_mode = 2;
        else if (m->cfg.arch_flags & SIL_FLAG_FP32_HEAD) head_mode = 1;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--fp16-head") == 0) head_mode = 2;
            else if (strcmp(argv[i], "--fp32-head") == 0) head_mode = 1;
            else if (strcmp(argv[i], "--quant-head") == 0) head_mode = 0;
        }
        SilModel* qm = sil_model_quantize_opts(m, q, head_mode);
        if (!qm) { sil_model_free(m); return 1; }
        int rc = sil_model_save(qm, argv[3]);
        sil_model_free(qm);
        sil_model_free(m);
        return rc != 0 ? 1 : 0;
    }

    if (strcmp(argv[1], "--import-gguf") == 0 && argc >= 5) {
        int32_t q = SIL_QUANT_Q4_0;
        int32_t max_seq = 0;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--quant") == 0 && i + 1 < argc) {
                const char* qs = argv[++i];
                if (strcmp(qs, "t158") == 0) q = SIL_QUANT_T158;
                else if (strcmp(qs, "fp32") == 0) q = SIL_QUANT_FP32;
                else q = SIL_QUANT_Q4_0;
            } else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
                max_seq = atoi(argv[++i]);
            }
        }
        return sil_import_gguf(argv[2], argv[3], argv[4], q, max_seq);
    }

    if (strcmp(argv[1], "--verify") == 0 && argc >= 3) {
        return cmd_verify(argv[2], argc >= 4 ? argv[3] : NULL);
    }

    if (strcmp(argv[1], "--eval") == 0 && argc >= 5) {
        int fast_int8 = 0;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--fast-int8") == 0) fast_int8 = 1;
        }
        if (fast_int8) return eval_run_suite_cpu(argv[2], argv[3], argv[4], 1);
        return eval_run_suite(argv[2], argv[3], argv[4]);
    }

    if (strcmp(argv[1], "--eval-useful") == 0 && argc >= 6) {
        int chat_fmt = 0;
        const char* rag_path = NULL;
        for (int i = 6; i < argc; i++) {
            if (strcmp(argv[i], "--chat-fmt") == 0) chat_fmt = 1;
            else if (strcmp(argv[i], "--rag") == 0 && i + 1 < argc) rag_path = argv[++i];
        }
        return eval_run_useful_ex(argv[2], argv[3], argv[4], argv[5], chat_fmt, rag_path);
    }

    if (strcmp(argv[1], "--score-mc") == 0 && argc >= 6) {
        const char* backend = "avx2_vnni";
        int threads = 8;
        int max_items = 0;
        int ctx_override = 0;
        for (int i = 6; i < argc; i++) {
            if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--max-items") == 0 && i + 1 < argc) max_items = atoi(argv[++i]);
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_override = atoi(argv[++i]);
        }
        return eval_score_mc_tsv(argv[2], argv[3], argv[4], argv[5], backend, threads, max_items, ctx_override);
    }

    if ((strcmp(argv[1], "--gen-batch") == 0 && argc >= 6) ||
        (strcmp(argv[1], "--gen-batch-server") == 0 && argc >= 4)) {
        int is_server = (strcmp(argv[1], "--gen-batch-server") == 0);
        int opt_start = is_server ? 4 : 6;
        const char* backend = "avx2_vnni";
        int threads = 8;
        int tokens = 192;
        int n_samples = 1;
        float temp = 0.0f;
        float top_p = 0.9f;
        float min_p = 0.05f;
        float rep_pen = 1.0f;
        uint32_t custom_seed = 0;
        int chat_fmt = 0;
        int ctx_override = 0;
        const char* stops[8] = {0};
        char stop_bufs[8][128];
        int n_stops = 0;
        for (int i = opt_start; i < argc; i++) {
            if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--n-samples") == 0 && i + 1 < argc) n_samples = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) min_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--rep-pen") == 0 && i + 1 < argc) rep_pen = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) custom_seed = (uint32_t)strtoul(argv[++i], NULL, 10);
            else if (strcmp(argv[i], "--chat-fmt") == 0) chat_fmt = 1;
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_override = atoi(argv[++i]);
            else if (strcmp(argv[i], "--stop") == 0 && i + 1 < argc && n_stops < 8) {
                const char* src = argv[++i];
                size_t j = 0;
                for (size_t k = 0; src[k] && j + 1 < sizeof(stop_bufs[0]); k++) {
                    if (src[k] == '\\' && src[k + 1] == 'n') { stop_bufs[n_stops][j++] = '\n'; k++; }
                    else if (src[k] == '\\' && src[k + 1] == 't') { stop_bufs[n_stops][j++] = '\t'; k++; }
                    else if (src[k] == '\\' && src[k + 1] == 'r') { stop_bufs[n_stops][j++] = '\r'; k++; }
                    else stop_bufs[n_stops][j++] = src[k];
                }
                stop_bufs[n_stops][j] = '\0';
                stops[n_stops] = stop_bufs[n_stops];
                n_stops++;
            }
        }
        if (is_server) {
            return eval_gen_batch_server(argv[2], argv[3], backend, threads,
                                         tokens, n_samples, temp, top_p, min_p, rep_pen,
                                         custom_seed, chat_fmt, ctx_override, stops, n_stops);
        }
        return eval_gen_batch_tsv(argv[2], argv[3], argv[4], argv[5], backend, threads,
                                  tokens, n_samples, temp, top_p, min_p, rep_pen,
                                  custom_seed, chat_fmt, ctx_override, stops, n_stops);
    }

    if (strcmp(argv[1], "--serve") == 0 && argc >= 4) {
#ifdef SIL_HAVE_SERVER
        SilServeConfig scfg;
        memset(&scfg, 0, sizeof(scfg));
        scfg.model_path = argv[2];
        scfg.bpe_path   = argv[3];
        scfg.host       = "127.0.0.1";
        scfg.port       = 8080;
        scfg.backend    = "avx2_vnni";
        scfg.threads    = 8;
        scfg.kv_type    = SIL_KV_FP16;
        scfg.rag_k      = 1;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) scfg.host = argv[++i];
            else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) scfg.port = atoi(argv[++i]);
            else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) scfg.backend = argv[++i];
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) scfg.threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--kv") == 0 && i + 1 < argc) scfg.kv_type = parse_kv_type(argv[++i]);
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) scfg.ctx_override = atoi(argv[++i]);
            else if (strcmp(argv[i], "--rag") == 0 && i + 1 < argc) scfg.rag_path = argv[++i];
            else if (strcmp(argv[i], "--rag-k") == 0 && i + 1 < argc) { scfg.rag_k = atoi(argv[++i]); if (scfg.rag_k < 1) scfg.rag_k = 1; }
            else if (strcmp(argv[i], "--fast-int8") == 0) scfg.fast_int8 = 1;
            else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) scfg.model_id = argv[++i];
        }
        return sil_serve_run(&scfg);
#else
        fprintf(stderr, "[SERVE] This build does not include HTTP server support (compile with -DSIL_HAVE_SERVER=1).\n");
        return 1;
#endif
    }

    if (strcmp(argv[1], "--inspect-moe") == 0 && argc >= 6) {
        const char* backend = "avx2_vnni";
        int threads = 4;
        int max_toks = 1024;
        int do_knockout = 0;
        int ko_toks = 64;
        for (int i = 6; i < argc; i++) {
            if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
            else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
            else if (strcmp(argv[i], "--max-toks") == 0 && i + 1 < argc) max_toks = atoi(argv[++i]);
            else if (strcmp(argv[i], "--knockout") == 0) do_knockout = 1;
            else if (strcmp(argv[i], "--ko-toks") == 0 && i + 1 < argc) { ko_toks = atoi(argv[++i]); do_knockout = 1; }
        }
        return eval_inspect_moe(argv[2], argv[3], argv[4], argv[5], backend, threads,
                                max_toks, do_knockout, ko_toks);
    }

    if (strcmp(argv[1], "--clone-split-moe") == 0 && argc >= 4) {
        int32_t layer = -1, src_e = -1, dst_e = -1;
        float noise = 1e-3f;
        uint32_t seed = 202613u;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--layer") == 0 && i + 1 < argc) layer = atoi(argv[++i]);
            else if (strcmp(argv[i], "--src") == 0 && i + 1 < argc) src_e = atoi(argv[++i]);
            else if (strcmp(argv[i], "--dst") == 0 && i + 1 < argc) dst_e = atoi(argv[++i]);
            else if (strcmp(argv[i], "--noise") == 0 && i + 1 < argc) noise = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        }
        return eval_clone_split_moe(argv[2], argv[3], layer, src_e, dst_e, noise, seed);
    }

    if (strcmp(argv[1], "--avg-sil") == 0 && argc >= 4) {
        const char* out_p = argv[2];
        const char* in_ps[64];
        double wts[64];
        int n_in = 0, has_w = 0;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
                has_w = 1;
                const char* ws = argv[++i];
                int wi = 0;
                while (*ws && wi < 64) {
                    wts[wi++] = atof(ws);
                    const char* cm = strchr(ws, ',');
                    if (!cm) break;
                    ws = cm + 1;
                }
            } else if (n_in < 64) {
                in_ps[n_in++] = argv[i];
            }
        }
        return eval_avg_sil(out_p, in_ps, has_w ? wts : NULL, n_in);
    }

    if (strcmp(argv[1], "--reseed-moe") == 0 && argc >= 4) {
#if SIL_HAVE_VULKAN_WMMA && defined(_WIN32)
        const char* out_fp32 = NULL;
        int32_t l_arr[128], e_arr[128];
        int n_tgt = 0, mode_clone = 0;
        float noise = 1e-3f;
        uint32_t seed = 20261301u;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
                const char* s = argv[++i];
                while (*s && n_tgt < 128) {
                    int li = -1, ei = -1;
                    if (sscanf(s, "%d:%d", &li, &ei) == 2) { l_arr[n_tgt] = li; e_arr[n_tgt] = ei; n_tgt++; }
                    const char* cm = strchr(s, ',');
                    if (!cm) break;
                    s = cm + 1;
                }
            } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
                mode_clone = (strcmp(argv[++i], "clone") == 0) ? 1 : 0;
            } else if (strcmp(argv[i], "--noise") == 0 && i + 1 < argc) {
                noise = (float)atof(argv[++i]);
            } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
                seed = (uint32_t)strtoul(argv[++i], NULL, 10);
            } else if (strcmp(argv[i], "--out-fp32") == 0 && i + 1 < argc) {
                out_fp32 = argv[++i];
            }
        }
        return vk_wmma_reseed_moe_ckpt(argv[2], argv[3], l_arr, e_arr, n_tgt, mode_clone, noise, seed, out_fp32);
#else
        fprintf(stderr, "[RESEED] --reseed-moe requires a Windows Vulkan WMMA build.\n");
        return 1;
#endif
    }

    if (strcmp(argv[1], "--bench") == 0 && argc >= 3) {
        return cmd_bench(argv[2], argc >= 4 ? argv[3] : NULL);
    }

    if (strcmp(argv[1], "--bench-power") == 0 && argc >= 3) {
        double sec = (argc >= 4) ? atof(argv[3]) : 2.0;
        return cmd_bench_power(argv[2], sec);
    }

    if (strcmp(argv[1], "--bench-shapes") == 0) {
        return cmd_bench_shapes();
    }

    if ((strcmp(argv[1], "--generate") == 0 || strcmp(argv[1], "--chat") == 0) && argc >= 4) {
        int is_chat = (strcmp(argv[1], "--chat") == 0);
        SilModel* m = sil_model_load(argv[2]);
        SilBpe* bpe = bpe_load(argv[3]);
        if (!m || !bpe) return 1;
        const char* backend = "mega";
        const char* draft = NULL;
        const char* rag_path = NULL;
        int rag_k = 1;
        const char* prompt = "Once upon a time, there was a little ";
        int tokens = 100;
        float temp = is_chat ? 0.7f : 0.0f;
        float top_p = 0.9f;
        float min_p = is_chat ? 0.08f : 0.0f;
        float rep_pen = -1.0f;
        int no_rep_n = is_chat ? 4 : 0;
        int fast_int8 = 0;
        SilKvType kv_type = SIL_KV_FP32;
        int ctx_override = 0;
        uint32_t custom_seed = 0;
        int chat_fmt = is_chat;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) backend = argv[++i];
            else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) draft = argv[++i];
            else if (strcmp(argv[i], "--rag") == 0 && i + 1 < argc) rag_path = argv[++i];
            else if (strcmp(argv[i], "--rag-k") == 0 && i + 1 < argc) { rag_k = atoi(argv[++i]); if (rag_k < 1) rag_k = 1; }
            else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
            else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens = atoi(argv[++i]);
            else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) min_p = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--rep-pen") == 0 && i + 1 < argc) rep_pen = (float)atof(argv[++i]);
            else if (strcmp(argv[i], "--no-repeat-ngram") == 0 && i + 1 < argc) no_rep_n = atoi(argv[++i]);
            else if (strcmp(argv[i], "--fast-int8") == 0) fast_int8 = 1;
            else if (strcmp(argv[i], "--kv") == 0 && i + 1 < argc) kv_type = parse_kv_type(argv[++i]);
            else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_override = atoi(argv[++i]);
            else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) custom_seed = (uint32_t)strtoul(argv[++i], NULL, 10);
            else if (strcmp(argv[i], "--chat-fmt") == 0) chat_fmt = 1;
            else if (strcmp(argv[i], "--no-chat-fmt") == 0) chat_fmt = 0;
        }
        if (ctx_override >= 32 && ctx_override <= 8192) m->cfg.max_seq_len = ctx_override;
        else if (is_chat && m->cfg.max_seq_len < 512) m->cfg.max_seq_len = 512;
        if (rep_pen < 0.0f) rep_pen = (temp > 1e-5f) ? 1.15f : 1.0f;
        SilRagIndex* rag = rag_path ? sil_rag_load(rag_path) : NULL;
        if (rag_path && !rag) {
            fprintf(stderr, "[RAG] Cannot load knowledge pack: %s\n", rag_path);
            bpe_free(bpe);
            sil_model_free(m);
            return 1;
        }
        if (rag) printf("[RAG] Loaded %d organic passages from %s (top-k=%d)\n", sil_rag_doc_count(rag), rag_path, rag_k);
        if (!is_chat) {
            run_generate(m, bpe, backend, draft, rag, rag_k, prompt, tokens, temp, top_p, min_p, rep_pen, no_rep_n, fast_int8, kv_type, custom_seed, chat_fmt);
        } else {
            run_chat_session(m, bpe, backend, draft, rag, rag_k, tokens, temp, top_p, min_p, rep_pen, no_rep_n, fast_int8, kv_type, custom_seed, chat_fmt);
        }
        if (rag) sil_rag_free(rag);
        bpe_free(bpe);
        sil_model_free(m);
        return 0;
    }

    fprintf(stderr, "Unknown or incomplete command.\n");
    return 1;
}
