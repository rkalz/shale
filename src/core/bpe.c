#include "core/bpe.h"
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

static uint64_t hash_bytes(const uint8_t* p, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void bpe_build_tables(SilBpe* bpe) {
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
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t read_sz = (size_t)fsz;
    if (max_bytes > 0 && read_sz > max_bytes) read_sz = max_bytes;
    uint8_t* text = (uint8_t*)malloc(read_sz);
    read_sz = fread(text, 1, read_sz, f);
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

    uint32_t pcap = 65536u;
    PairCount* pht = (PairCount*)malloc(sizeof(PairCount) * pcap);

    int32_t actual_merges = 0;
    for (int32_t m = 0; m < num_merges; m++) {
        memset(pht, 0xFF, sizeof(PairCount) * pcap);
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
                    pht[idx].key = key;
                    pht[idx].count = w->freq;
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

int bpe_save(const SilBpe* bpe, const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t magic = BPE_MAGIC;
    fwrite(&magic, sizeof(uint32_t), 1, f);
    fwrite(&bpe->vocab_size, sizeof(int32_t), 1, f);
    fwrite(&bpe->num_merges, sizeof(int32_t), 1, f);
    fwrite(bpe->merge_left, sizeof(uint16_t), (size_t)bpe->num_merges, f);
    fwrite(bpe->merge_right, sizeof(uint16_t), (size_t)bpe->num_merges, f);
    fclose(f);
    return 0;
}

SilBpe* bpe_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    uint32_t magic = 0;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 || magic != BPE_MAGIC) { fclose(f); return NULL; }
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
    free(bpe);
}

int32_t bpe_encode(const SilBpe* bpe, const char* text, size_t text_len, int32_t* out_ids, int32_t max_ids) {
    int32_t total = 0;
    size_t pos = 0;
    uint16_t buf[64];
    const uint8_t* utext = (const uint8_t*)text;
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
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t rsz = (size_t)fsz;
    if (max_bytes > 0 && rsz > max_bytes) rsz = max_bytes;
    char* text = (char*)malloc(rsz + 1);
    rsz = fread(text, 1, rsz, f);
    text[rsz] = '\0';
    fclose(f);

    int32_t max_ids = (int32_t)rsz + 16;
    int32_t* ids = (int32_t*)malloc((size_t)max_ids * sizeof(int32_t));
    int32_t cnt = bpe_encode(bpe, text, rsz, ids, max_ids);
    free(text);
    *out_count = (size_t)cnt;
    return ids;
}

const char* bpe_decode_token(const SilBpe* bpe, int32_t id, int32_t* out_len) {
    if (id < 0 || id >= bpe->vocab_size) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = bpe->tok_lens[id];
    return (const char*)bpe->tok_bytes[id];
}
