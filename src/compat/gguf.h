#ifndef SIL_GGUF_H
#define SIL_GGUF_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Converts a GGUF (v2/v3) model file into Shale .sil + .silbpe files. Returns 0 on success. */
int sil_import_gguf(const char* gguf_path, const char* out_sil_path, const char* out_bpe_path,
                    int32_t target_quant, int32_t max_seq_override);

#ifdef __cplusplus
}
#endif

#endif
