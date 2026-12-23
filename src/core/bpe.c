#include "core/bpe.h"
#include "core/platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

static uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static uint64_t hash_bytes(const uint8_t* p, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void init_gpt2_tables(uint32_t b2cp[256], uint8_t cp2b[512], uint8_t cp_valid[512]) {
    memset(cp_valid, 0, 512);
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            b2cp[b] = (uint32_t)b;
        } else {
            b2cp[b] = (uint32_t)(256 + n);
            n++;
        }
        cp2b[b2cp[b]] = (uint8_t)b;
        cp_valid[b2cp[b]] = 1;
    }
}

static int encode_utf8_cp(uint32_t cp, uint8_t out[4]) {
    if (cp < 0x80u) {
        out[0] = (uint8_t)cp;
        return 1;
    } else if (cp < 0x800u) {
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp < 0x10000u) {
        out[0] = (uint8_t)(0xE0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    } else {
        out[0] = (uint8_t)(0xF0u | (cp >> 18));
        out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 4;
    }
}

static int decode_utf8_cp(const uint8_t* s, int32_t rem, uint32_t* out_cp) {
    uint8_t b0 = s[0];
    if (b0 < 0x80u) { *out_cp = b0; return 1; }
    if ((b0 & 0xE0u) == 0xC0u && rem >= 2 && (s[1] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        return 2;
    }
    if ((b0 & 0xF0u) == 0xE0u && rem >= 3 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[1] & 0x3Fu) << 6) | (uint32_t)(s[2] & 0x3Fu);
        return 3;
    }
    if ((b0 & 0xF8u) == 0xF0u && rem >= 4 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        *out_cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(s[1] & 0x3Fu) << 12) | ((uint32_t)(s[2] & 0x3Fu) << 6) | (uint32_t)(s[3] & 0x3Fu);
        return 4;
    }
    *out_cp = b0;
    return 1;
}

static int hex_nibble(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void bpe_build_tables(SilBpe* bpe) {
    bpe->mode = BPE_MODE_SHALE;
    bpe->bos_id = -1;
    bpe->eos_id = BPE_EOS_ID;
    bpe->eot_id = -1;
    bpe->add_bos = 0;
    bpe->chat_style = BPE_CHAT_SHALE;
    bpe->tok_bytes = (uint8_t**)calloc((size_t)bpe->vocab_size, sizeof(uint8_t*));
    bpe->tok_lens  = (int32_t*)calloc((size_t)bpe->vocab_size, sizeof(int32_t));

    /* Token 0 = <EOS> */
    bpe->tok_bytes[0] = (uint8_t*)malloc(1);
    bpe->tok_bytes[0][0] = '\n';
    bpe->tok_lens[0] = 1;

    /* Tokens 1..256 = raw bytes */
    for (int i = 0; i < 256; i++) {
        bpe->tok_bytes[1 + i] = (uint8_t*)malloc(2);
        bpe->tok_bytes[1 + i][0] = (uint8_t)i;
        bpe->tok_bytes[1 + i][1] = '\0';
        bpe->tok_lens[1 + i] = 1;
    }

    /* Merged tokens 257..vocab_size-1 */
    for (int m = 0; m < bpe->num_merges; m++) {
        int id = 257 + m;
        int l = bpe->merge_left[m];
        int r = bpe->merge_right[m];
        int ll = bpe->tok_lens[l];
        int rl = bpe->tok_lens[r];
        bpe->tok_lens[id] = ll + rl;
        bpe->tok_bytes[id] = (uint8_t*)malloc((size_t)(ll + rl + 1));
        memcpy(bpe->tok_bytes[id], bpe->tok_bytes[l], (size_t)ll);
        memcpy(bpe->tok_bytes[id] + ll, bpe->tok_bytes[r], (size_t)rl);
        bpe->tok_bytes[id][ll + rl] = '\0';
    }

    uint32_t cap = 16384u;
    while (cap < (uint32_t)bpe->num_merges * 4u) cap *= 2u;
    bpe->ht_cap = cap;
    bpe->ht_keys = (uint32_t*)malloc(sizeof(uint32_t) * cap);
    bpe->ht_vals = (int32_t*)malloc(sizeof(int32_t) * cap);
    memset(bpe->ht_keys, 0xFF, sizeof(uint32_t) * cap);
    for (int m = 0; m < bpe->num_merges; m++) {
        uint32_t key = ((uint32_t)bpe->merge_left[m] << 16) | (uint32_t)bpe->merge_right[m];
        uint32_t idx = hash_u32(key) & (cap - 1u);
        while (bpe->ht_keys[idx] != 0xFFFFFFFFu) idx = (idx + 1u) & (cap - 1u);
        bpe->ht_keys[idx] = key;
        bpe->ht_vals[idx] = 257 + m;
    }
}

static int32_t bpe_lookup_str(const SilBpe* bpe, const uint8_t* s, int32_t len) {
    if (!bpe->str_ht_vals || bpe->str_ht_cap == 0) return -1;
    uint64_t h = hash_bytes(s, len);
    uint32_t mask = bpe->str_ht_cap - 1u;
    uint32_t idx = (uint32_t)h & mask;
    while (bpe->str_ht_vals[idx] >= 0) {
        int32_t id = bpe->str_ht_vals[idx];
        if (bpe->raw_tok_lens[id] == len && (len == 0 || memcmp(bpe->raw_tok_bytes[id], s, (size_t)len) == 0)) {
            return id;
        }
        idx = (idx + 1u) & mask;
    }
    return -1;
}

static int32_t bpe_lookup_pair32(const SilBpe* bpe, uint32_t l, uint32_t r) {
    if (!bpe->pair_ht_keys || bpe->pair_ht_cap == 0) return -1;
    uint64_t key = ((uint64_t)l << 32) | (uint64_t)r;
    uint32_t mask = bpe->pair_ht_cap - 1u;
    uint32_t idx = (uint32_t)hash_u64(key) & mask;
    while (bpe->pair_ht_keys[idx] != 0xFFFFFFFFFFFFFFFFULL) {
        if (bpe->pair_ht_keys[idx] == key) return bpe->pair_ht_ranks[idx];
        idx = (idx + 1u) & mask;
    }
    return -1;
}

static const SilBpe* g_sort_bpe = NULL;
static int cmp_special_len_desc(const void* a, const void* b) {
    int32_t ia = *(const int32_t*)a;
    int32_t ib = *(const int32_t*)b;
    int32_t la = g_sort_bpe->raw_tok_lens[ia];
    int32_t lb = g_sort_bpe->raw_tok_lens[ib];
    if (lb > la) return 1;
    if (lb < la) return -1;
    return (ia > ib) - (ia < ib);
}

static void bpe_build_tables_v2(SilBpe* bpe) {
    uint32_t b2cp[256];
    uint8_t cp2b[512];
    uint8_t cp_valid[512];
    init_gpt2_tables(b2cp, cp2b, cp_valid);

    bpe->tok_bytes = (uint8_t**)calloc((size_t)bpe->vocab_size, sizeof(uint8_t*));
    bpe->tok_lens  = (int32_t*)calloc((size_t)bpe->vocab_size, sizeof(int32_t));
    for (int i = 0; i < 256; i++) bpe->byte_to_id[i] = -1;

    uint32_t scap = 16384u;
    while (scap < (uint32_t)bpe->vocab_size * 4u) scap *= 2u;
    bpe->str_ht_cap  = scap;
    bpe->str_ht_vals = (int32_t*)malloc(sizeof(int32_t) * scap);
    for (uint32_t i = 0; i < scap; i++) bpe->str_ht_vals[i] = -1;

    for (int32_t id = 0; id < bpe->vocab_size; id++) {
        const uint8_t* rs = bpe->raw_tok_bytes[id];
        int32_t rlen = bpe->raw_tok_lens[id];
        uint64_t h = hash_bytes(rs, rlen);
        uint32_t idx = (uint32_t)h & (scap - 1u);
        int dup = 0;
        while (bpe->str_ht_vals[idx] >= 0) {
            int32_t eid = bpe->str_ht_vals[idx];
            if (bpe->raw_tok_lens[eid] == rlen && (rlen == 0 || memcmp(bpe->raw_tok_bytes[eid], rs, (size_t)rlen) == 0)) {
                dup = 1;
                break;
            }
            idx = (idx + 1u) & (scap - 1u);
        }
        if (!dup) bpe->str_ht_vals[idx] = id;

        uint8_t ttype = bpe->tok_types ? bpe->tok_types[id] : 1;
        if (bpe->mode == BPE_MODE_SPM) {
            if (ttype == 6 && rlen == 6 && rs[0] == '<' && rs[1] == '0' && (rs[2] == 'x' || rs[2] == 'X') && rs[5] == '>') {
                int h0 = hex_nibble(rs[3]);
                int h1 = hex_nibble(rs[4]);
                if (h0 >= 0 && h1 >= 0) {
                    uint8_t bval = (uint8_t)((h0 << 4) | h1);
                    bpe->byte_to_id[bval] = id;
                    bpe->tok_lens[id] = 1;
                    bpe->tok_bytes[id] = (uint8_t*)malloc(2);
                    bpe->tok_bytes[id][0] = bval;
                    bpe->tok_bytes[id][1] = '\0';
                    continue;
                }
            }
            if (ttype == 3) {
                bpe->tok_lens[id] = rlen;
                bpe->tok_bytes[id] = (uint8_t*)malloc((size_t)rlen + 1u);
                if (rlen > 0) memcpy(bpe->tok_bytes[id], rs, (size_t)rlen);
                bpe->tok_bytes[id][rlen] = '\0';
            } else {
                uint8_t* dec = (uint8_t*)malloc((size_t)rlen + 1u);
                int32_t dl = 0;
                for (int32_t i = 0; i < rlen; ) {
                    if (i + 2 < rlen && rs[i] == 0xE2u && rs[i + 1] == 0x96u && rs[i + 2] == 0x81u) {
                        dec[dl++] = ' ';
                        i += 3;
                    } else {
                        dec[dl++] = rs[i++];
                    }
                }
                dec[dl] = '\0';
                bpe->tok_bytes[id] = dec;
                bpe->tok_lens[id] = dl;
            }
        } else {
            if (ttype == 3) {
                bpe->tok_lens[id] = rlen;
                bpe->tok_bytes[id] = (uint8_t*)malloc((size_t)rlen + 1u);
                if (rlen > 0) memcpy(bpe->tok_bytes[id], rs, (size_t)rlen);
                bpe->tok_bytes[id][rlen] = '\0';
            } else {
                uint8_t* dec = (uint8_t*)malloc((size_t)rlen + 4u);
                int32_t dl = 0;
                for (int32_t i = 0; i < rlen; ) {
                    uint32_t cp = 0;
                    int step = decode_utf8_cp(rs + i, rlen - i, &cp);
                    if (cp < 512u && cp_valid[cp]) {
                        dec[dl++] = cp2b[cp];
                    } else {
                        for (int s = 0; s < step; s++) dec[dl++] = rs[i + s];
                    }
                    i += step;
                }
                dec[dl] = '\0';
                bpe->tok_bytes[id] = dec;
                bpe->tok_lens[id] = dl;
            }
        }
    }

    if (bpe->mode == BPE_MODE_GPT2) {
        for (int b = 0; b < 256; b++) {
            uint8_t u8[4];
            int u8len = encode_utf8_cp(b2cp[b], u8);
            bpe->byte_to_id[b] = bpe_lookup_str(bpe, u8, u8len);
        }
    }

    if (bpe->num_merges > 0 && bpe->merge_left32 && bpe->merge_right32) {
        uint32_t pcap = 16384u;
        while (pcap < (uint32_t)bpe->num_merges * 4u) pcap *= 2u;
        bpe->pair_ht_cap   = pcap;
        bpe->pair_ht_keys  = (uint64_t*)malloc(sizeof(uint64_t) * pcap);
        bpe->pair_ht_ranks = (int32_t*)malloc(sizeof(int32_t) * pcap);
        for (uint32_t i = 0; i < pcap; i++) bpe->pair_ht_keys[i] = 0xFFFFFFFFFFFFFFFFULL;
        for (int32_t m = 0; m < bpe->num_merges; m++) {
            uint64_t key = ((uint64_t)bpe->merge_left32[m] << 32) | (uint64_t)bpe->merge_right32[m];
            uint32_t idx = (uint32_t)hash_u64(key) & (pcap - 1u);
            while (bpe->pair_ht_keys[idx] != 0xFFFFFFFFFFFFFFFFULL && bpe->pair_ht_keys[idx] != key) {
                idx = (idx + 1u) & (pcap - 1u);
            }
            if (bpe->pair_ht_keys[idx] == 0xFFFFFFFFFFFFFFFFULL) {
                bpe->pair_ht_keys[idx]  = key;
                bpe->pair_ht_ranks[idx] = m;
            }
        }
    }

    /* Special/control tokens list sorted longest-first for greedy literal matching */
    int32_t nspec = 0;
    for (int32_t id = 0; id < bpe->vocab_size; id++) {
        if (bpe->tok_types && bpe->tok_types[id] == 3 && bpe->raw_tok_lens[id] > 0) {
            nspec++;
        }
    }
    if (nspec > 0) {
        bpe->special_ids = (int32_t*)malloc((size_t)nspec * sizeof(int32_t));
        int32_t k = 0;
        for (int32_t id = 0; id < bpe->vocab_size; id++) {
            if (bpe->tok_types && bpe->tok_types[id] == 3 && bpe->raw_tok_lens[id] > 0) {
                bpe->special_ids[k++] = id;
            }
        }
        bpe->num_specials = nspec;
        g_sort_bpe = bpe;
        qsort(bpe->special_ids, (size_t)nspec, sizeof(int32_t), cmp_special_len_desc);
        g_sort_bpe = NULL;
    }
}

static int32_t bpe_lookup_merge(const SilBpe* bpe, uint16_t l, uint16_t r) {
    uint32_t key = ((uint32_t)l << 16) | (uint32_t)r;
    uint32_t mask = bpe->ht_cap - 1u;
    uint32_t idx = hash_u32(key) & mask;
    while (bpe->ht_keys[idx] != 0xFFFFFFFFu) {
        if (bpe->ht_keys[idx] == key) return bpe->ht_vals[idx];
        idx = (idx + 1u) & mask;
    }
    return -1;
}

static int is_word_byte(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '\'';
}

/* Splits text into pre-tokens: optional leading space + word, or single char/run */
static size_t next_segment(const uint8_t* text, size_t len, size_t pos, int* is_eos) {
    *is_eos = 0;
    const char* eos_tag = "<|endoftext|>";
    size_t eos_len = 13;
    if (pos + eos_len <= len && memcmp(text + pos, eos_tag, eos_len) == 0) {
        *is_eos = 1;
        return eos_len;
    }
    size_t start = pos;
    if (text[pos] == ' ' && pos + 1 < len && is_word_byte(text[pos + 1])) {
        pos++;
        while (pos < len && is_word_byte(text[pos]) && (pos - start) < 48) pos++;
        return pos - start;
    }
    if (is_word_byte(text[pos])) {
        while (pos < len && is_word_byte(text[pos]) && (pos - start) < 48) pos++;
        return pos - start;
    }
    if (text[pos] == ' ') {
        while (pos < len && text[pos] == ' ' && (pos - start) < 8) pos++;
        return pos - start;
    }
    return 1;
}

typedef struct {
    uint16_t* ids;
    int32_t   len;
    uint32_t  freq;
    uint64_t  hash;
} WordEntry;

typedef struct {
    uint32_t key;
    uint64_t count;
} PairCount;

SilBpe* bpe_train(const char* corpus_path, int32_t target_vocab_size, size_t max_bytes) {
    if (target_vocab_size < 258 || target_vocab_size > 65535) return NULL;
    FILE* f = fopen(corpus_path, "rb");
    if (!f) { fprintf(stderr, "[BPE] Cannot open %s\n", corpus_path); return NULL; }
    uint8_t* text = NULL;
    size_t read_sz = 0;
    if (max_bytes > 0) {
        text = (uint8_t*)malloc(max_bytes);
        if (!text) { fclose(f); return NULL; }
        read_sz = fread(text, 1, max_bytes, f);
    } else {
        size_t cap = 4u * 1024u * 1024u;
        text = (uint8_t*)malloc(cap);
        if (!text) { fclose(f); return NULL; }
        for (;;) {
            if (read_sz == cap) {
                size_t ncap = cap * 2u;
                uint8_t* nb = (uint8_t*)realloc(text, ncap);
                if (!nb) break;
                text = nb;
                cap = ncap;
            }
            size_t nr = fread(text + read_sz, 1, cap - read_sz, f);
            read_sz += nr;
            if (nr == 0) break;
        }
    }
    fclose(f);

    /* Deduplicate segments into WordEntry hash table */
    uint32_t wcap = 131072u;
    int32_t* wht = (int32_t*)malloc(sizeof(int32_t) * wcap);
    memset(wht, -1, sizeof(int32_t) * wcap);
    size_t words_cap = 32768, n_words = 0;
    WordEntry* words = (WordEntry*)calloc(words_cap, sizeof(WordEntry));

    size_t pos = 0;
    while (pos < read_sz) {
        int is_eos = 0;
        size_t slen = next_segment(text, read_sz, pos, &is_eos);
        if (is_eos) { pos += slen; continue; }
        if (slen >= 2) {
            uint64_t h = hash_bytes(text + pos, (int)slen);
            uint32_t idx = (uint32_t)(h & (wcap - 1u));
            int found = -1;
            while (wht[idx] >= 0) {
                int wi = wht[idx];
                if (words[wi].hash == h && words[wi].len == (int32_t)slen) {
                    int eq = 1;
                    for (size_t k = 0; k < slen; k++) {
                        if (words[wi].ids[k] != (uint16_t)(1 + text[pos + k])) { eq = 0; break; }
                    }
                    if (eq) { found = wi; break; }
                }
                idx = (idx + 1u) & (wcap - 1u);
            }
            if (found >= 0) {
                words[found].freq++;
            } else {
                if (n_words == words_cap) {
                    words_cap *= 2;
                    words = (WordEntry*)realloc(words, words_cap * sizeof(WordEntry));
                }
                WordEntry* w = &words[n_words];
                w->len = (int32_t)slen;
                w->freq = 1;
                w->hash = h;
                w->ids = (uint16_t*)malloc(slen * sizeof(uint16_t));
                for (size_t k = 0; k < slen; k++) w->ids[k] = (uint16_t)(1 + text[pos + k]);
                wht[idx] = (int32_t)n_words;
                n_words++;
                if (n_words * 2 >= wcap) {
                    wcap *= 2;
                    free(wht);
                    wht = (int32_t*)malloc(sizeof(int32_t) * wcap);
                    memset(wht, -1, sizeof(int32_t) * wcap);
                    for (size_t i = 0; i < n_words; i++) {
                        uint32_t ni = (uint32_t)(words[i].hash & (wcap - 1u));
                        while (wht[ni] >= 0) ni = (ni + 1u) & (wcap - 1u);
                        wht[ni] = (int32_t)i;
                    }
                }
            }
        }
        pos += slen;
    }
    free(wht);
    free(text);
    printf("[BPE] Training vocab=%d on %zu unique segments (from %.2f MB)\n",
           target_vocab_size, n_words, (double)read_sz / (1024.0 * 1024.0));

    int32_t num_merges = target_vocab_size - 257;
    SilBpe* bpe = (SilBpe*)calloc(1, sizeof(SilBpe));
    bpe->vocab_size = target_vocab_size;
    bpe->num_merges = num_merges;
    bpe->merge_left  = (uint16_t*)calloc((size_t)num_merges, sizeof(uint16_t));
    bpe->merge_right = (uint16_t*)calloc((size_t)num_merges, sizeof(uint16_t));

    uint32_t pcap = 262144u;
    PairCount* pht = (PairCount*)malloc(sizeof(PairCount) * pcap);

    int32_t actual_merges = 0;
    for (int32_t m = 0; m < num_merges; m++) {
        memset(pht, 0xFF, sizeof(PairCount) * pcap);
        size_t pht_used = 0;
        uint32_t best_key = 0;
        uint64_t best_cnt = 0;
        for (size_t wi = 0; wi < n_words; wi++) {
            WordEntry* w = &words[wi];
            if (w->len < 2) continue;
            for (int32_t k = 0; k < w->len - 1; k++) {
                uint32_t key = ((uint32_t)w->ids[k] << 16) | (uint32_t)w->ids[k + 1];
                uint32_t idx = hash_u32(key) & (pcap - 1u);
                while (pht[idx].key != 0xFFFFFFFFu && pht[idx].key != key) {
                    idx = (idx + 1u) & (pcap - 1u);
                }
                if (pht[idx].key == 0xFFFFFFFFu) {
                    if ((pht_used + 1u) * 2u >= pcap) {
                        uint32_t new_pcap = pcap * 2u;
                        PairCount* npht = (PairCount*)malloc(sizeof(PairCount) * new_pcap);
                        memset(npht, 0xFF, sizeof(PairCount) * new_pcap);
                        for (uint32_t j = 0; j < pcap; j++) {
                            if (pht[j].key != 0xFFFFFFFFu) {
                                uint32_t nidx = hash_u32(pht[j].key) & (new_pcap - 1u);
                                while (npht[nidx].key != 0xFFFFFFFFu) nidx = (nidx + 1u) & (new_pcap - 1u);
                                npht[nidx] = pht[j];
                            }
                        }
                        free(pht);
                        pht = npht;
                        pcap = new_pcap;
                        idx = hash_u32(key) & (pcap - 1u);
                        while (pht[idx].key != 0xFFFFFFFFu) idx = (idx + 1u) & (pcap - 1u);
                    }
                    pht[idx].key = key;
                    pht[idx].count = w->freq;
                    pht_used++;
                } else {
                    pht[idx].count += w->freq;
                }
                if (pht[idx].count > best_cnt) {
                    best_cnt = pht[idx].count;
                    best_key = key;
                }
            }
        }
        if (best_cnt < 2) break;
        uint16_t bl = (uint16_t)(best_key >> 16);
        uint16_t br = (uint16_t)(best_key & 0xFFFFu);
        uint16_t new_id = (uint16_t)(257 + m);
        bpe->merge_left[m] = bl;
        bpe->merge_right[m] = br;
        actual_merges++;

        for (size_t wi = 0; wi < n_words; wi++) {
            WordEntry* w = &words[wi];
            if (w->len < 2) continue;
            int32_t out = 0;
            for (int32_t k = 0; k < w->len; k++) {
                if (k + 1 < w->len && w->ids[k] == bl && w->ids[k + 1] == br) {
                    w->ids[out++] = new_id;
                    k++;
                } else {
                    w->ids[out++] = w->ids[k];
                }
            }
            w->len = out;
        }
    }
    bpe->num_merges = actual_merges;
    bpe->vocab_size = 257 + actual_merges;
    free(pht);
    for (size_t i = 0; i < n_words; i++) free(words[i].ids);
    free(words);

    bpe_build_tables(bpe);
    printf("[BPE] Trained %d merges -> vocab_size=%d\n", bpe->num_merges, bpe->vocab_size);
    return bpe;
}

SilBpe* bpe_create_v2(int32_t mode, int32_t vocab_size, int32_t num_merges,
                      int32_t bos_id, int32_t eos_id, int32_t eot_id,
                      int32_t add_bos, int32_t chat_style,
                      char** raw_tokens, const uint8_t* tok_types, const float* scores,
                      const uint32_t* merge_left32, const uint32_t* merge_right32) {
    if (vocab_size <= 0 || !raw_tokens) return NULL;
    SilBpe* bpe = (SilBpe*)calloc(1, sizeof(SilBpe));
    if (!bpe) return NULL;
    bpe->mode       = mode;
    bpe->vocab_size = vocab_size;
    bpe->num_merges = num_merges;
    bpe->bos_id     = bos_id;
    bpe->eos_id     = eos_id;
    bpe->eot_id     = eot_id;
    bpe->add_bos    = add_bos;
    bpe->chat_style = chat_style;

    bpe->raw_tok_bytes = (uint8_t**)calloc((size_t)vocab_size, sizeof(uint8_t*));
    bpe->raw_tok_lens  = (int32_t*)calloc((size_t)vocab_size, sizeof(int32_t));
    bpe->tok_types     = (uint8_t*)malloc((size_t)vocab_size);
    bpe->scores        = (float*)calloc((size_t)vocab_size, sizeof(float));
    for (int32_t i = 0; i < vocab_size; i++) {
        const char* s = raw_tokens[i] ? raw_tokens[i] : "";
        int32_t sl = (int32_t)strlen(s);
        bpe->raw_tok_lens[i] = sl;
        bpe->raw_tok_bytes[i] = (uint8_t*)malloc((size_t)sl + 1u);
        if (sl > 0) memcpy(bpe->raw_tok_bytes[i], s, (size_t)sl);
        bpe->raw_tok_bytes[i][sl] = '\0';
        bpe->tok_types[i] = tok_types ? tok_types[i] : 1;
        bpe->scores[i] = scores ? scores[i] : 0.0f;
    }
    if (num_merges > 0 && merge_left32 && merge_right32) {
        bpe->merge_left32  = (uint32_t*)malloc((size_t)num_merges * sizeof(uint32_t));
        bpe->merge_right32 = (uint32_t*)malloc((size_t)num_merges * sizeof(uint32_t));
        memcpy(bpe->merge_left32,  merge_left32,  (size_t)num_merges * sizeof(uint32_t));
        memcpy(bpe->merge_right32, merge_right32, (size_t)num_merges * sizeof(uint32_t));
    }
    bpe_build_tables_v2(bpe);
    return bpe;
}

int bpe_save(const SilBpe* bpe, const char* path) {
    if (!bpe) return -1;
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    if (bpe->mode == BPE_MODE_SHALE) {
        uint32_t magic = BPE_MAGIC;
        fwrite(&magic, sizeof(uint32_t), 1, f);
        fwrite(&bpe->vocab_size, sizeof(int32_t), 1, f);
        fwrite(&bpe->num_merges, sizeof(int32_t), 1, f);
        fwrite(bpe->merge_left, sizeof(uint16_t), (size_t)bpe->num_merges, f);
        fwrite(bpe->merge_right, sizeof(uint16_t), (size_t)bpe->num_merges, f);
        fclose(f);
        return 0;
    }

    int32_t hdr[9] = {
        (int32_t)BPE2_MAGIC,
        bpe->mode, bpe->vocab_size, bpe->num_merges,
        bpe->bos_id, bpe->eos_id, bpe->eot_id,
        bpe->add_bos, bpe->chat_style
    };
    fwrite(hdr, sizeof(int32_t), 9, f);
    fwrite(bpe->tok_types, 1, (size_t)bpe->vocab_size, f);
    fwrite(bpe->scores, sizeof(float), (size_t)bpe->vocab_size, f);
    fwrite(bpe->raw_tok_lens, sizeof(int32_t), (size_t)bpe->vocab_size, f);
    for (int32_t i = 0; i < bpe->vocab_size; i++) {
        if (bpe->raw_tok_lens[i] > 0) {
            fwrite(bpe->raw_tok_bytes[i], 1, (size_t)bpe->raw_tok_lens[i], f);
        }
    }
    if (bpe->num_merges > 0) {
        fwrite(bpe->merge_left32,  sizeof(uint32_t), (size_t)bpe->num_merges, f);
        fwrite(bpe->merge_right32, sizeof(uint32_t), (size_t)bpe->num_merges, f);
    }
    fclose(f);
    return 0;
}

SilBpe* bpe_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    uint32_t magic = 0;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1) { fclose(f); return NULL; }
    if (magic == BPE_MAGIC) {
        int32_t vocab_size = 0, num_merges = 0;
        if (fread(&vocab_size, sizeof(int32_t), 1, f) != 1 ||
            fread(&num_merges, sizeof(int32_t), 1, f) != 1 ||
            vocab_size < 256 || num_merges < 0) {
            fclose(f);
            return NULL;
        }
        SilBpe* bpe = (SilBpe*)calloc(1, sizeof(SilBpe));
        if (!bpe) { fclose(f); return NULL; }
        bpe->vocab_size = vocab_size;
        bpe->num_merges = num_merges;
        if (num_merges > 0) {
            bpe->merge_left  = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)num_merges);
            bpe->merge_right = (uint16_t*)malloc(sizeof(uint16_t) * (size_t)num_merges);
            if (!bpe->merge_left || !bpe->merge_right ||
                fread(bpe->merge_left, sizeof(uint16_t), (size_t)num_merges, f) != (size_t)num_merges ||
                fread(bpe->merge_right, sizeof(uint16_t), (size_t)num_merges, f) != (size_t)num_merges) {
                fclose(f);
                bpe_free(bpe);
                return NULL;
            }
        }
        fclose(f);
        bpe_build_tables(bpe);
        return bpe;
    }

    if (magic != BPE2_MAGIC) { fclose(f); return NULL; }
    int32_t hdr[8] = {0};
    if (fread(hdr, sizeof(int32_t), 8, f) != 8) { fclose(f); return NULL; }
    int32_t vocab_size = hdr[1], num_merges = hdr[2];
    if (vocab_size <= 0 || num_merges < 0) { fclose(f); return NULL; }

    SilBpe* bpe = (SilBpe*)calloc(1, sizeof(SilBpe));
    if (!bpe) { fclose(f); return NULL; }
    bpe->mode       = hdr[0];
    bpe->vocab_size = vocab_size;
    bpe->num_merges = num_merges;
    bpe->bos_id     = hdr[3];
    bpe->eos_id     = hdr[4];
    bpe->eot_id     = hdr[5];
    bpe->add_bos    = hdr[6];
    bpe->chat_style = hdr[7];

    bpe->tok_types     = (uint8_t*)malloc((size_t)vocab_size);
    bpe->scores        = (float*)malloc((size_t)vocab_size * sizeof(float));
    bpe->raw_tok_lens  = (int32_t*)malloc((size_t)vocab_size * sizeof(int32_t));
    bpe->raw_tok_bytes = (uint8_t**)calloc((size_t)vocab_size, sizeof(uint8_t*));
    if (!bpe->tok_types || !bpe->scores || !bpe->raw_tok_lens || !bpe->raw_tok_bytes ||
        fread(bpe->tok_types, 1, (size_t)vocab_size, f) != (size_t)vocab_size ||
        fread(bpe->scores, sizeof(float), (size_t)vocab_size, f) != (size_t)vocab_size ||
        fread(bpe->raw_tok_lens, sizeof(int32_t), (size_t)vocab_size, f) != (size_t)vocab_size) {
        fclose(f);
        bpe_free(bpe);
        return NULL;
    }
    for (int32_t i = 0; i < vocab_size; i++) {
        int32_t tl = bpe->raw_tok_lens[i];
        if (tl < 0 || tl > 65536) { fclose(f); bpe_free(bpe); return NULL; }
        bpe->raw_tok_bytes[i] = (uint8_t*)malloc((size_t)tl + 1u);
        if (tl > 0 && fread(bpe->raw_tok_bytes[i], 1, (size_t)tl, f) != (size_t)tl) {
            fclose(f);
            bpe_free(bpe);
            return NULL;
        }
        bpe->raw_tok_bytes[i][tl] = '\0';
    }
    if (num_merges > 0) {
        bpe->merge_left32  = (uint32_t*)malloc((size_t)num_merges * sizeof(uint32_t));
        bpe->merge_right32 = (uint32_t*)malloc((size_t)num_merges * sizeof(uint32_t));
        if (!bpe->merge_left32 || !bpe->merge_right32 ||
            fread(bpe->merge_left32, sizeof(uint32_t), (size_t)num_merges, f) != (size_t)num_merges ||
            fread(bpe->merge_right32, sizeof(uint32_t), (size_t)num_merges, f) != (size_t)num_merges) {
            fclose(f);
            bpe_free(bpe);
            return NULL;
        }
    }
    fclose(f);
    bpe_build_tables_v2(bpe);
    return bpe;
}

void bpe_free(SilBpe* bpe) {
    if (!bpe) return;
    free(bpe->merge_left);
    free(bpe->merge_right);
    if (bpe->tok_bytes) {
        for (int i = 0; i < bpe->vocab_size; i++) free(bpe->tok_bytes[i]);
        free(bpe->tok_bytes);
    }
    free(bpe->tok_lens);
    free(bpe->ht_keys);
    free(bpe->ht_vals);
    if (bpe->raw_tok_bytes) {
        for (int i = 0; i < bpe->vocab_size; i++) free(bpe->raw_tok_bytes[i]);
        free(bpe->raw_tok_bytes);
    }
    free(bpe->raw_tok_lens);
    free(bpe->tok_types);
    free(bpe->scores);
    free(bpe->merge_left32);
    free(bpe->merge_right32);
    free(bpe->str_ht_vals);
    free(bpe->pair_ht_keys);
    free(bpe->pair_ht_ranks);
    free(bpe->special_ids);
    free(bpe);
}

int bpe_is_stop(const SilBpe* bpe, int32_t id) {
    if (!bpe || bpe->mode == BPE_MODE_SHALE) return (id == BPE_EOS_ID);
    return (id == bpe->eos_id) || (bpe->eot_id >= 0 && id == bpe->eot_id);
}

static int32_t match_special_token(const SilBpe* bpe, const uint8_t* text, size_t rem, size_t* out_len) {
    for (int32_t i = 0; i < bpe->num_specials; i++) {
        int32_t id = bpe->special_ids[i];
        int32_t sl = bpe->raw_tok_lens[id];
        if ((size_t)sl <= rem && memcmp(text, bpe->raw_tok_bytes[id], (size_t)sl) == 0) {
            *out_len = (size_t)sl;
            return id;
        }
    }
    return -1;
}

static int is_ascii_alpha(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
static int is_ascii_digit(uint8_t c) {
    return (c >= '0' && c <= '9');
}
static int is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}
static int is_letter_at(const uint8_t* s, size_t rem, int* step) {
    if (is_ascii_alpha(s[0])) { *step = 1; return 1; }
    if (s[0] >= 0xC0u) {
        uint32_t cp = 0;
        *step = decode_utf8_cp(s, (int32_t)(rem > 4 ? 4 : rem), &cp);
        return 1;
    }
    *step = 1;
    return 0;
}

static size_t gpt2_next_pretoken(const uint8_t* text, size_t len, size_t pos) {
    size_t rem = len - pos;
    /* Contractions: 's 't 're 've 'm 'll 'd */
    if (text[pos] == '\'' && rem >= 2) {
        uint8_t c1 = (uint8_t)tolower(text[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (rem >= 3) {
            uint8_t c2 = (uint8_t)tolower(text[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }
    /* Optional single space + letters */
    int step = 1;
    if (text[pos] == ' ' && pos + 1 < len && is_letter_at(text + pos + 1, len - pos - 1, &step)) {
        size_t p = pos + 1 + (size_t)step;
        while (p < len && (p - pos) < 256 && is_letter_at(text + p, len - p, &step)) p += (size_t)step;
        return p - pos;
    }
    if (is_letter_at(text + pos, rem, &step)) {
        size_t p = pos + (size_t)step;
        while (p < len && (p - pos) < 256 && is_letter_at(text + p, len - p, &step)) p += (size_t)step;
        return p - pos;
    }
    /* Digits (optional space + 1..3 digits to suit both GPT-2 & Llama3 splits) */
    if (text[pos] == ' ' && pos + 1 < len && is_ascii_digit(text[pos + 1])) {
        size_t p = pos + 1;
        int cnt = 0;
        while (p < len && is_ascii_digit(text[p]) && cnt < 3) { p++; cnt++; }
        return p - pos;
    }
    if (is_ascii_digit(text[pos])) {
        size_t p = pos;
        int cnt = 0;
        while (p < len && is_ascii_digit(text[p]) && cnt < 3) { p++; cnt++; }
        return p - pos;
    }
    /* Optional space + punctuation */
    if (text[pos] == ' ' && pos + 1 < len && !is_ws(text[pos + 1]) && !is_letter_at(text + pos + 1, len - pos - 1, &step) && !is_ascii_digit(text[pos + 1])) {
        size_t p = pos + 2;
        while (p < len && (p - pos) < 128 && !is_ws(text[p]) && !is_letter_at(text + p, len - p, &step) && !is_ascii_digit(text[p])) p++;
        return p - pos;
    }
    if (!is_ws(text[pos])) {
        size_t p = pos + 1;
        while (p < len && (p - pos) < 128 && !is_ws(text[p]) && !is_letter_at(text + p, len - p, &step) && !is_ascii_digit(text[p])) p++;
        return p - pos;
    }
    /* Newlines or trailing whitespace run */
    if (text[pos] == '\r' || text[pos] == '\n') {
        size_t p = pos;
        while (p < len && (text[p] == '\r' || text[p] == '\n') && (p - pos) < 64) p++;
        return p - pos;
    }
    size_t p = pos;
    while (p < len && (text[p] == ' ' || text[p] == '\t') && (p - pos) < 64) p++;
    if (p > pos + 1 && p < len && text[p] != '\n' && text[p] != '\r' && !is_ws(text[p])) p--;
    return p - pos;
}

static int32_t encode_gpt2(const SilBpe* bpe, const uint8_t* utext, size_t text_len, int32_t* out_ids, int32_t max_ids) {
    int32_t total = 0;
    size_t pos = 0;
    uint32_t ids[512];
    uint8_t merged_buf[2048];
    while (pos < text_len && total < max_ids) {
        size_t sl = 0;
        int32_t sid = match_special_token(bpe, utext + pos, text_len - pos, &sl);
        if (sid >= 0) {
            out_ids[total++] = sid;
            pos += sl;
            continue;
        }
        size_t plen = gpt2_next_pretoken(utext, text_len, pos);
        int32_t len = (plen > 512) ? 512 : (int32_t)plen;
        int32_t k = 0;
        for (int32_t i = 0; i < len; i++) {
            int32_t bid = bpe->byte_to_id[utext[pos + i]];
            if (bid >= 0) ids[k++] = (uint32_t)bid;
        }
        len = k;
        while (len >= 2) {
            int32_t best_rank = 0x7FFFFFFF;
            int32_t best_pos = -1;
            for (int32_t i = 0; i < len - 1; i++) {
                int32_t rk = bpe_lookup_pair32(bpe, ids[i], ids[i + 1]);
                if (rk >= 0 && rk < best_rank) {
                    best_rank = rk;
                    best_pos = i;
                }
            }
            if (best_pos < 0) break;
            uint32_t lid = ids[best_pos];
            uint32_t rid = ids[best_pos + 1];
            int32_t ll = bpe->raw_tok_lens[lid];
            int32_t rl = bpe->raw_tok_lens[rid];
            if ((size_t)(ll + rl) > sizeof(merged_buf)) break;
            memcpy(merged_buf, bpe->raw_tok_bytes[lid], (size_t)ll);
            memcpy(merged_buf + ll, bpe->raw_tok_bytes[rid], (size_t)rl);
            int32_t mid = bpe_lookup_str(bpe, merged_buf, ll + rl);
            if (mid < 0) break;
            ids[best_pos] = (uint32_t)mid;
            for (int32_t i = best_pos + 1; i < len - 1; i++) ids[i] = ids[i + 1];
            len--;
        }
        for (int32_t i = 0; i < len && total < max_ids; i++) out_ids[total++] = (int32_t)ids[i];
        pos += (size_t)plen;
    }
    return total;
}

typedef struct {
    float   score;
    int32_t pos;
    int32_t lid;
    int32_t rid;
    int32_t mid;
} SpmHeapItem;

static int spm_heap_higher(const SpmHeapItem* a, const SpmHeapItem* b) {
    return (a->score > b->score) || (a->score == b->score && a->pos < b->pos);
}

static void spm_heap_push(SpmHeapItem** heap, size_t* size, size_t* cap, SpmHeapItem item) {
    if (*size == *cap) {
        size_t new_cap = (*cap == 0) ? 256u : (*cap * 2u);
        SpmHeapItem* nh = (SpmHeapItem*)realloc(*heap, new_cap * sizeof(SpmHeapItem));
        if (!nh) return;
        *heap = nh;
        *cap = new_cap;
    }
    size_t i = (*size)++;
    SpmHeapItem* h = *heap;
    while (i > 0) {
        size_t p = (i - 1u) >> 1;
        if (!spm_heap_higher(&item, &h[p])) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = item;
}

static SpmHeapItem spm_heap_pop(SpmHeapItem* h, size_t* size) {
    SpmHeapItem top = h[0];
    size_t n = --(*size);
    if (n > 0) {
        SpmHeapItem last = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = i * 2u + 1u;
            if (l >= n) break;
            size_t r = l + 1u;
            size_t best = (r < n && spm_heap_higher(&h[r], &h[l])) ? r : l;
            if (!spm_heap_higher(&h[best], &last)) break;
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

static void spm_try_push_pair(const SilBpe* bpe, const int32_t* ids, int32_t left, int32_t right,
                              uint8_t* mbuf, size_t mbuf_sz,
                              SpmHeapItem** heap, size_t* hsz, size_t* hcap) {
    if (left < 0 || right < 0) return;
    int32_t lid = ids[left], rid = ids[right];
    int32_t ll = bpe->raw_tok_lens[lid];
    int32_t rl = bpe->raw_tok_lens[rid];
    if (ll <= 0 || rl <= 0 || (size_t)(ll + rl) > mbuf_sz) return;
    memcpy(mbuf, bpe->raw_tok_bytes[lid], (size_t)ll);
    memcpy(mbuf + ll, bpe->raw_tok_bytes[rid], (size_t)rl);
    int32_t mid = bpe_lookup_str(bpe, mbuf, ll + rl);
    if (mid >= 0) {
        SpmHeapItem it;
        it.score = bpe->scores[mid];
        it.pos = left;
        it.lid = lid;
        it.rid = rid;
        it.mid = mid;
        spm_heap_push(heap, hsz, hcap, it);
    }
}

static int32_t spm_encode_span(const SilBpe* bpe, const uint8_t* span, size_t slen, int prepend_space,
                               int32_t* out_ids, int32_t max_ids) {
    if (slen == 0 || max_ids <= 0) return 0;
    size_t norm_cap = slen * 3u + 8u;
    uint8_t* norm = (uint8_t*)malloc(norm_cap);
    size_t nlen = 0;
    if (prepend_space) {
        norm[nlen++] = 0xE2u; norm[nlen++] = 0x96u; norm[nlen++] = 0x81u;
    }
    for (size_t i = 0; i < slen; i++) {
        if (span[i] == ' ') {
            norm[nlen++] = 0xE2u; norm[nlen++] = 0x96u; norm[nlen++] = 0x81u;
        } else {
            norm[nlen++] = span[i];
        }
    }

    int32_t* ids = (int32_t*)malloc((nlen + 4u) * sizeof(int32_t));
    int32_t len = 0;
    for (size_t i = 0; i < nlen; ) {
        uint32_t cp = 0;
        int step = decode_utf8_cp(norm + i, (int32_t)(nlen - i), &cp);
        int32_t id = bpe_lookup_str(bpe, norm + i, (int32_t)step);
        if (id >= 0) {
            ids[len++] = id;
        } else {
            for (int s = 0; s < step; s++) {
                int32_t bid = bpe->byte_to_id[norm[i + (size_t)s]];
                if (bid >= 0) ids[len++] = bid;
            }
        }
        i += (size_t)step;
    }
    free(norm);
    if (len <= 0) { free(ids); return 0; }

    int32_t* prev = (int32_t*)malloc((size_t)len * sizeof(int32_t));
    int32_t* next = (int32_t*)malloc((size_t)len * sizeof(int32_t));
    uint8_t* alive = (uint8_t*)malloc((size_t)len);
    for (int32_t i = 0; i < len; i++) {
        prev[i] = i - 1;
        next[i] = (i + 1 < len) ? (i + 1) : -1;
        alive[i] = 1;
    }

    if (len >= 2) {
        uint8_t mbuf[2048];
        SpmHeapItem* heap = NULL;
        size_t hsz = 0, hcap = 0;
        for (int32_t i = 0; i < len - 1; i++) {
            spm_try_push_pair(bpe, ids, i, i + 1, mbuf, sizeof(mbuf), &heap, &hsz, &hcap);
        }
        while (hsz > 0) {
            SpmHeapItem e = spm_heap_pop(heap, &hsz);
            int32_t pos = e.pos;
            if (!alive[pos]) continue;
            int32_t r = next[pos];
            if (r < 0 || !alive[r]) continue;
            if (ids[pos] != e.lid || ids[r] != e.rid) continue;

            ids[pos] = e.mid;
            alive[r] = 0;
            int32_t nr = next[r];
            next[pos] = nr;
            if (nr >= 0) prev[nr] = pos;

            spm_try_push_pair(bpe, ids, prev[pos], pos, mbuf, sizeof(mbuf), &heap, &hsz, &hcap);
            spm_try_push_pair(bpe, ids, pos, next[pos], mbuf, sizeof(mbuf), &heap, &hsz, &hcap);
        }
        free(heap);
    }

    int32_t written = 0;
    for (int32_t i = 0; i >= 0 && written < max_ids; i = next[i]) {
        out_ids[written++] = ids[i];
    }
    free(alive);
    free(next);
    free(prev);
    free(ids);
    return written;
}

static int32_t encode_spm(const SilBpe* bpe, const uint8_t* utext, size_t text_len, int32_t* out_ids, int32_t max_ids) {
    int32_t total = 0;
    size_t pos = 0;
    size_t span_start = 0;
    int prepend_space = 1;
    while (pos < text_len && total < max_ids) {
        size_t sl = 0;
        int32_t sid = match_special_token(bpe, utext + pos, text_len - pos, &sl);
        if (sid >= 0) {
            if (pos > span_start) {
                total += spm_encode_span(bpe, utext + span_start, pos - span_start, prepend_space,
                                         out_ids + total, max_ids - total);
            }
            if (total < max_ids) out_ids[total++] = sid;
            pos += sl;
            span_start = pos;
            prepend_space = 0;
            continue;
        }
        pos++;
    }
    if (pos > span_start && total < max_ids) {
        total += spm_encode_span(bpe, utext + span_start, pos - span_start, prepend_space,
                                 out_ids + total, max_ids - total);
    }
    return total;
}

int32_t bpe_encode(const SilBpe* bpe, const char* text, size_t text_len, int32_t* out_ids, int32_t max_ids) {
    if (!bpe || !text || max_ids <= 0) return 0;
    const uint8_t* utext = (const uint8_t*)text;
    if (bpe->mode == BPE_MODE_GPT2) return encode_gpt2(bpe, utext, text_len, out_ids, max_ids);
    if (bpe->mode == BPE_MODE_SPM)  return encode_spm(bpe, utext, text_len, out_ids, max_ids);

    int32_t total = 0;
    size_t pos = 0;
    uint16_t buf[64];
    while (pos < text_len && total < max_ids) {
        int is_eos = 0;
        size_t slen = next_segment(utext, text_len, pos, &is_eos);
        if (is_eos) {
            out_ids[total++] = BPE_EOS_ID;
            pos += slen;
            continue;
        }
        int32_t len = (int32_t)slen;
        if (len > 64) len = 64;
        for (int32_t i = 0; i < len; i++) buf[i] = (uint16_t)(1 + utext[pos + i]);
        while (len >= 2) {
            int32_t best_id = 0x7FFFFFFF;
            int32_t best_pos = -1;
            for (int32_t i = 0; i < len - 1; i++) {
                int32_t mid = bpe_lookup_merge(bpe, buf[i], buf[i + 1]);
                if (mid >= 0 && mid < best_id) {
                    best_id = mid;
                    best_pos = i;
                }
            }
            if (best_pos < 0) break;
            buf[best_pos] = (uint16_t)best_id;
            for (int32_t i = best_pos + 1; i < len - 1; i++) buf[i] = buf[i + 1];
            len--;
        }
        for (int32_t i = 0; i < len && total < max_ids; i++) out_ids[total++] = buf[i];
        pos += slen;
    }
    return total;
}

int32_t* bpe_encode_file(const SilBpe* bpe, const char* path, size_t max_bytes, size_t* out_count) {
    if (out_count) *out_count = 0;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;

    const size_t CHUNK = 64u * 1024u * 1024u;
    char* buf = (char*)malloc(CHUNK + 1u);
    int32_t* tmp_ids = (int32_t*)malloc((CHUNK + 64u) * sizeof(int32_t));
    if (!buf || !tmp_ids) {
        free(buf); free(tmp_ids); fclose(f); return NULL;
    }

    size_t ids_cap = (max_bytes > 0 && max_bytes < CHUNK) ? (max_bytes + 64u) : (32u * 1024u * 1024u);
    size_t ids_cnt = 0;
    int32_t* ids = (int32_t*)malloc(ids_cap * sizeof(int32_t));
    if (!ids) {
        free(buf); free(tmp_ids); fclose(f); return NULL;
    }

    size_t bytes_left = max_bytes; /* 0 = unlimited */
    size_t carry = 0;
    for (;;) {
        size_t want = CHUNK - carry;
        if (max_bytes > 0 && want > bytes_left) want = bytes_left;
        size_t nr = (want > 0) ? fread(buf + carry, 1, want, f) : 0;
        if (max_bytes > 0) bytes_left -= nr;
        size_t avail = carry + nr;
        if (avail == 0) break;

        int eof = (nr == 0) || (max_bytes > 0 && bytes_left == 0);
        size_t proc = avail;
        if (!eof) {
            /* Split cleanly on newline so tokens/EOT markers are never torn across chunks */
            size_t nl = avail;
            while (nl > 0 && buf[nl - 1] != '\n') nl--;
            if (nl > 0) proc = nl;
        }
        int32_t nt = bpe_encode(bpe, buf, proc, tmp_ids, (int32_t)(CHUNK + 64u));
        if (nt > 0) {
            size_t need = ids_cnt + (size_t)nt;
            if (need > ids_cap) {
                size_t ncap = ids_cap;
                while (ncap < need) {
                    size_t add = (ncap < (256u * 1024u * 1024u)) ? ncap : (128u * 1024u * 1024u);
                    ncap += add;
                }
                int32_t* ni = (int32_t*)realloc(ids, ncap * sizeof(int32_t));
                if (!ni) {
                    fprintf(stderr, "[BPE] OOM growing token buffer to %zu tokens\n", ncap);
                    free(ids); free(tmp_ids); free(buf); fclose(f);
                    return NULL;
                }
                ids = ni;
                ids_cap = ncap;
            }
            memcpy(ids + ids_cnt, tmp_ids, (size_t)nt * sizeof(int32_t));
            ids_cnt += (size_t)nt;
        }
        carry = avail - proc;
        if (carry > 0) memmove(buf, buf + proc, carry);
        if (eof) break;
    }

    fclose(f);
    free(tmp_ids);
    free(buf);
    if (out_count) *out_count = ids_cnt;
    return ids;
}

const char* bpe_decode_token(const SilBpe* bpe, int32_t id, int32_t* out_len) {
    if (!bpe || id < 0 || id >= bpe->vocab_size) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = bpe->tok_lens[id];
    return (const char*)bpe->tok_bytes[id];
}
