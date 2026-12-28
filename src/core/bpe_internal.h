#ifndef SIL_BPE_INTERNAL_H
#define SIL_BPE_INTERNAL_H

#include "core/bpe.h"
#include "core/platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

uint32_t bpe_hash_u32(uint32_t x);
uint64_t bpe_hash_u64(uint64_t x);
uint64_t bpe_hash_bytes(const uint8_t* p, int len);
void bpe_init_gpt2_tables(uint32_t b2cp[256], uint8_t cp2b[512], uint8_t cp_valid[512]);
int bpe_encode_utf8_cp(uint32_t cp, uint8_t out[4]);
int bpe_decode_utf8_cp(const uint8_t* s, int32_t rem, uint32_t* out_cp);
int bpe_hex_nibble(uint8_t c);
void bpe_build_tables(SilBpe* bpe);
int32_t bpe_lookup_str(const SilBpe* bpe, const uint8_t* s, int32_t len);
int32_t bpe_lookup_pair32(const SilBpe* bpe, uint32_t l, uint32_t r);
void bpe_build_tables_v2(SilBpe* bpe);
int32_t bpe_lookup_merge(const SilBpe* bpe, uint16_t l, uint16_t r);
size_t bpe_next_segment(const uint8_t* text, size_t len, size_t pos, int* is_eos);

#endif
