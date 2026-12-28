#ifndef SIL_GGUF_INTERNAL_H
#define SIL_GGUF_INTERNAL_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "compat/gguf.h"
#include "core/silicon_format.h"
#include "core/bpe.h"
#include "core/platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define GGUF_MAGIC 0x46554747u /* "GGUF" */

enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12
};

enum {
    GGML_T_F32  = 0,
    GGML_T_F16  = 1,
    GGML_T_Q4_0 = 2,
    GGML_T_Q4_1 = 3,
    GGML_T_Q5_0 = 6,
    GGML_T_Q5_1 = 7,
    GGML_T_Q8_0 = 8,
    GGML_T_Q4_K = 12,
    GGML_T_Q5_K = 13,
    GGML_T_Q6_K = 14,
    GGML_T_BF16 = 30
};

typedef struct {
    char*    name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint64_t offset;
} GgufTensorInfo;

int gguf_read_exact(FILE* f, void* dst, size_t n);
int gguf_read_u32(FILE* f, uint32_t* v);
int gguf_read_u64(FILE* f, uint64_t* v);
char* gguf_read_str(FILE* f, uint64_t* out_len);
int gguf_skip_val(FILE* f, uint32_t vtype);
int gguf_read_scalar_int64(FILE* f, uint32_t vt, int64_t* out);
int gguf_read_scalar_f32(FILE* f, uint32_t vt, float* out);
int gguf_ggml_type_sizes(uint32_t t, int32_t* block_size, size_t* type_size);
int gguf_dequant_row(uint32_t t, const uint8_t* src, int32_t cols, float* dst);
void gguf_quantize_f32_row_to_sil(const float* row, int32_t cols, int32_t dst_r, SilMatrix* dst);
void gguf_repack_q4_0_row(const uint8_t* src, int32_t cols, int32_t dst_r, SilMatrix* dst);

#endif
