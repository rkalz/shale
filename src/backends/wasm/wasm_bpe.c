/* Shale tokenizer for WebAssembly: the unmodified src/core/bpe.c (BPE1, GPT-2 ByteLevel, SentencePiece)
 * compiled freestanding with the shim in libc/, so the web UI encodes/decodes byte-for-byte like the
 * native CLI.  Built as build/web/shale_bpe.wasm by scripts/web/build_wasm.sh. */
#include <stdint.h>
#include <stddef.h>
#include "core/bpe.h"

#define EXPORT __attribute__((visibility("default"), used))

extern void* malloc(size_t);
extern void free(void*);
extern void wasm_libc_set_file(const unsigned char* p, size_t len);

static SilBpe* g_bpe;
static int32_t g_last_len;

EXPORT void* tok_alloc(uint32_t n) { return malloc(n); }
EXPORT void tok_free(void* p) { free(p); }

/* Load a .silbpe blob (BPE1 or BPE2) that the host copied into memory. Returns 0 on success. */
EXPORT int32_t tok_load(const unsigned char* blob, uint32_t len) {
    wasm_libc_set_file(blob, len);
    if (g_bpe) bpe_free(g_bpe);
    g_bpe = bpe_load("memory");
    return g_bpe ? 0 : -1;
}

/* info: 0 vocab, 1 mode, 2 bos, 3 eos, 4 eot, 5 add_bos, 6 chat_style */
EXPORT int32_t tok_info(int32_t which) {
    if (!g_bpe) return -1;
    switch (which) {
    case 0: return g_bpe->vocab_size;
    case 1: return g_bpe->mode;
    case 2: return g_bpe->bos_id;
    case 3: return g_bpe->eos_id;
    case 4: return g_bpe->eot_id;
    case 5: return g_bpe->add_bos;
    case 6: return g_bpe->chat_style;
    default: return -1;
    }
}

EXPORT int32_t tok_encode(const char* text, uint32_t len, int32_t* out, int32_t max_ids) {
    return g_bpe ? bpe_encode(g_bpe, text, len, out, max_ids) : -1;
}

/* Returns pointer to the token's bytes; length via tok_last_len(). */
EXPORT const char* tok_decode(int32_t id) {
    return g_bpe ? bpe_decode_token(g_bpe, id, &g_last_len) : 0;
}
EXPORT int32_t tok_last_len(void) { return g_last_len; }
EXPORT int32_t tok_is_stop(int32_t id) { return g_bpe ? bpe_is_stop(g_bpe, id) : 0; }
