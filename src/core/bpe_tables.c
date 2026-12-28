#include "core/bpe_internal.h"

uint32_t bpe_hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

uint64_t bpe_hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

uint64_t bpe_hash_bytes(const uint8_t* p, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void bpe_init_gpt2_tables(uint32_t b2cp[256], uint8_t cp2b[512], uint8_t cp_valid[512]) {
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

int bpe_encode_utf8_cp(uint32_t cp, uint8_t out[4]) {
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

int bpe_decode_utf8_cp(const uint8_t* s, int32_t rem, uint32_t* out_cp) {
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

int bpe_hex_nibble(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

void bpe_build_tables(SilBpe* bpe) {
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
        uint32_t idx = bpe_hash_u32(key) & (cap - 1u);
        while (bpe->ht_keys[idx] != 0xFFFFFFFFu) idx = (idx + 1u) & (cap - 1u);
        bpe->ht_keys[idx] = key;
        bpe->ht_vals[idx] = 257 + m;
    }
}

int32_t bpe_lookup_str(const SilBpe* bpe, const uint8_t* s, int32_t len) {
    if (!bpe->str_ht_vals || bpe->str_ht_cap == 0) return -1;
    uint64_t h = bpe_hash_bytes(s, len);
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

int32_t bpe_lookup_pair32(const SilBpe* bpe, uint32_t l, uint32_t r) {
    if (!bpe->pair_ht_keys || bpe->pair_ht_cap == 0) return -1;
    uint64_t key = ((uint64_t)l << 32) | (uint64_t)r;
    uint32_t mask = bpe->pair_ht_cap - 1u;
    uint32_t idx = (uint32_t)bpe_hash_u64(key) & mask;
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

void bpe_build_tables_v2(SilBpe* bpe) {
    uint32_t b2cp[256];
    uint8_t cp2b[512];
    uint8_t cp_valid[512];
    bpe_init_gpt2_tables(b2cp, cp2b, cp_valid);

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
        uint64_t h = bpe_hash_bytes(rs, rlen);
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
                int h0 = bpe_hex_nibble(rs[3]);
                int h1 = bpe_hex_nibble(rs[4]);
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
                    int step = bpe_decode_utf8_cp(rs + i, rlen - i, &cp);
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
            int u8len = bpe_encode_utf8_cp(b2cp[b], u8);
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
            uint32_t idx = (uint32_t)bpe_hash_u64(key) & (pcap - 1u);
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

int32_t bpe_lookup_merge(const SilBpe* bpe, uint16_t l, uint16_t r) {
    uint32_t key = ((uint32_t)l << 16) | (uint32_t)r;
    uint32_t mask = bpe->ht_cap - 1u;
    uint32_t idx = bpe_hash_u32(key) & mask;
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
size_t bpe_next_segment(const uint8_t* text, size_t len, size_t pos, int* is_eos) {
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

