#ifndef BPE_H
#define BPE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BPE_MAGIC   0x31455042u /* "BPE1" */
#define BPE2_MAGIC  0x32455042u /* "BPE2" */
#define BPE_EOS_ID  0

typedef enum {
    BPE_MODE_SHALE = 0,
    BPE_MODE_GPT2  = 1,
    BPE_MODE_SPM   = 2
} SilBpeMode;

typedef enum {
    BPE_CHAT_SHALE  = 0,
    BPE_CHAT_CHATML = 1,
    BPE_CHAT_ZEPHYR = 2
} SilChatStyle;

typedef struct {
    int32_t   vocab_size;
    int32_t   num_merges;
    uint16_t* merge_left;
    uint16_t* merge_right;
    /* Decoded byte strings for each token */
    uint8_t** tok_bytes;
    int32_t*  tok_lens;
    /* Open-addressing hash table: (left, right) -> merged_token_id (BPE1) */
    uint32_t  ht_cap;
    uint32_t* ht_keys;   /* ((uint32_t)left << 16) | right, 0xFFFFFFFF = empty */
    int32_t*  ht_vals;

    /* BPE2 universal tokenizer extensions (GPT-2 ByteLevel & SentencePiece BPE) */
    int32_t   mode;
    int32_t   bos_id;
    int32_t   eos_id;
    int32_t   eot_id;
    int32_t   add_bos;
    int32_t   chat_style;
    uint8_t** raw_tok_bytes;
    int32_t*  raw_tok_lens;
    uint8_t*  tok_types;
    float*    scores;
    uint32_t* merge_left32;
    uint32_t* merge_right32;
    int32_t   byte_to_id[256];
    uint32_t  str_ht_cap;
    int32_t*  str_ht_vals;
    uint32_t  pair_ht_cap;
    uint64_t* pair_ht_keys;
    int32_t*  pair_ht_ranks;
    int32_t*  special_ids;
    int32_t   num_specials;
} SilBpe;

SilBpe* bpe_train(const char* corpus_path, int32_t target_vocab_size, size_t max_bytes);
SilBpe* bpe_create_v2(int32_t mode, int32_t vocab_size, int32_t num_merges,
                      int32_t bos_id, int32_t eos_id, int32_t eot_id,
                      int32_t add_bos, int32_t chat_style,
                      char** raw_tokens, const uint8_t* tok_types, const float* scores,
                      const uint32_t* merge_left32, const uint32_t* merge_right32);
int     bpe_save(const SilBpe* bpe, const char* path);
SilBpe* bpe_load(const char* path);
void    bpe_free(SilBpe* bpe);

int     bpe_is_stop(const SilBpe* bpe, int32_t id);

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
