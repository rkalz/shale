#include "core/bpe_internal.h"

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
        size_t slen = bpe_next_segment(text, read_sz, pos, &is_eos);
        if (is_eos) { pos += slen; continue; }
        if (slen >= 2) {
            uint64_t h = bpe_hash_bytes(text + pos, (int)slen);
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
                uint32_t idx = bpe_hash_u32(key) & (pcap - 1u);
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
                                uint32_t nidx = bpe_hash_u32(pht[j].key) & (new_pcap - 1u);
                                while (npht[nidx].key != 0xFFFFFFFFu) nidx = (nidx + 1u) & (new_pcap - 1u);
                                npht[nidx] = pht[j];
                            }
                        }
                        free(pht);
                        pht = npht;
                        pcap = new_pcap;
                        idx = bpe_hash_u32(key) & (pcap - 1u);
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

