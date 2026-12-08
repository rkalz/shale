#ifndef BPE_H
#define BPE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BPE_MAGIC   0x31455042u /* "BPE1" */
#define BPE_EOS_ID  0

typedef struct {
    int32_t  vocab_size;
    int32_t  num_merges;
    uint16_t* merge_left;
    uint16_t* merge_right;
    /* Decoded byte strings for each token */
    uint8_t** tok_bytes;
    int32_t*  tok_lens;
    /* Open-addressing hash table: (left, right) -> merged_token_id */
    uint32_t  ht_cap;
    uint32_t* ht_keys;   /* ((uint32_t)left << 16) | right, 0xFFFFFFFF = empty */
    int32_t*  ht_vals;
} SilBpe;

SilBpe* bpe_train(const char* corpus_path, int32_t target_vocab_size, size_t max_bytes);
int     bpe_save(const SilBpe* bpe, const char* path);
SilBpe* bpe_load(const char* path);
void    bpe_free(SilBpe* bpe);

/* Encodes UTF-8/ASCII text into token IDs. Returns number of tokens written. */
int32_t bpe_encode(const SilBpe* bpe, const char* text, size_t text_len, int32_t* out_ids, int32_t max_ids);

/* Encodes entire corpus file into a flat token array (with EOS=0 between stories). */
int32_t* bpe_encode_file(const SilBpe* bpe, const char* path, size_t max_bytes, size_t* out_count);

/* Returns pointer to static/vocab bytes for token id and sets *out_len */
const char* bpe_decode_token(const SilBpe* bpe, int32_t id, int32_t* out_len);

#ifdef __cplusplus
}
#endif

#endif
