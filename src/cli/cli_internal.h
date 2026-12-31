#ifndef SIL_CLI_INTERNAL_H
#define SIL_CLI_INTERNAL_H

#include "core/silicon_format.h"
#include "core/platform.h"
#include "core/bpe.h"
#include "compat/gguf.h"
#include "bench/bench.h"
#include "backends/backend.h"
#include "runtime/speculative.h"
#include "runtime/rag.h"
#ifdef SIL_HAVE_SERVER
#include "runtime/server.h"
#endif
#include "train/train.h"
#include "train/crema.h"
#include "train/muon_asm.h"
#include "eval/eval.h"
#include "backends/d3d12_pc/d3d12_pc_engine.h"
#include "backends/vulkan_wmma/vk_wmma_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIL_TOK_MAGIC    0x4B544C53u /* "SLTK" */
#define SIL_TOK_VERSION  1u
#define SIL_LOSS_MAGIC   0x534C4C53u /* "SLLS" */
#define SIL_LOSS_VERSION 1u

typedef struct {
    SilMmapFile     mf;
    const uint16_t* u16;
    const int32_t*  i32;
    int32_t*        owned;
    uint64_t        n_tok;
    int             is_mmap;
} SilTokMap;

/* cli_sampling.c */
double    wall_sec(void);
int32_t   sample_logits(float* logits, int32_t V, float temp, float top_p, float min_p,
                        float rep_pen, const int32_t* history, int hist_len, int no_rep_n,
                        uint32_t* rng);
void      sil_tok_map_close(SilTokMap* tm);
int       load_tok_cache_mmap(const char* path, int32_t expect_vocab, SilTokMap* out);
int       load_loss_cache_mmap(const char* path, int32_t expect_vocab, SilMmapFile* out_mf,
                               const uint8_t** out_u8, uint64_t* out_n, float* out_scale);
int       save_tok_cache(const char* path, int32_t vocab_size, const int32_t* ids, size_t n_tok);
SilKvType parse_kv_type(const char* s);
void      sanitize_content_toks(int32_t* toks, int32_t n);

/* cli_sft.c */
int         sft_is_jsonl(const char* path, const char* content);
const char* sft_jws(const char* p);
const char* sft_jparse_str(const char* p, char** out_str, size_t* out_len);
const char* sft_jskip(const char* p);
int         sft_jbuf_push(char** buf, size_t* len, size_t* cap, const char* s, size_t n);
int         load_sft_dataset(const SilBpe* bpe, const char* path, int32_t S,
                             int32_t** out_in, int32_t** out_tgt, size_t* out_n);

/* cli_orpo_grpo.c */
int load_orpo_dataset(const SilBpe* bpe, const char* path, int32_t S,
                      int32_t** out_w_in, int32_t** out_w_tgt,
                      int32_t** out_l_in, int32_t** out_l_tgt, size_t* out_n);
int load_grpo_dataset(const SilBpe* bpe, const char* path, int32_t S,
                      int32_t** out_in, int32_t** out_tgt,
                      float** out_adv, float** out_tok_adv, size_t* out_n);

/* cli_generate.c */
void cli_set_generate_sieve_kv(int budget, int recent_win, int n_clusters, float imp_temp);
void cli_set_generate_rag_embed(const void* emb_ptr);
void run_generate(const SilModel* m, const SilBpe* bpe, const char* backend_str,
                  const char* draft_path, const SilRagIndex* rag, int rag_k,
                  const char* rag_query, const char* prompt,
                  int max_new, float temp, float top_p, float min_p, float rep_pen, int no_rep_n,
                  int fast_int8, SilKvType kv_type, uint32_t seed, int chat_fmt);
void run_chat_session(const SilModel* m, const SilBpe* bpe, const char* backend_str,
                      const char* draft_path, const SilRagIndex* rag, int rag_k, int max_new,
                      float temp, float top_p, float min_p, float rep_pen, int no_rep_n,
                      int fast_int8, SilKvType kv_type, uint32_t seed, int chat_fmt);

/* cli_train.c */
int cli_cmd_train(int argc, char** argv);

/* cli_tools.c */
void cli_print_usage(void);
int  cli_cmd_self_test_crema(void);
int  cli_cmd_self_test_asm(void);
int  cli_cmd_self_test_sieve(void);
int  cli_cmd_self_test_kvbits(void);
int  cli_cmd_self_test_fs_opsd(void);
int  cli_cmd_self_test_crosslink(void);
int  cli_cmd_self_test_rag_hybrid(void);
int  cli_cmd_self_test_rag_embed(void);
int  cli_cmd_build_rag_index(const char* src_spec, const char* out_path);
int  cli_cmd_build_rag_v2(int argc, char** argv);
int  cli_cmd_rag_query_tsv(int argc, char** argv);
int  cli_cmd_tokenize_pairs(int argc, char** argv);
int  cli_cmd_train_embedder(int argc, char** argv);
int  cli_cmd_quantize_embedder(const char* in_path, const char* out_path);
int  cli_cmd_bench_sieve(int argc, char** argv);
int  cli_cmd_eval_sieve_ppl(int argc, char** argv);
int  cli_cmd_bench_kvbits(int argc, char** argv);
int  cli_cmd_score_fs_opsd(int argc, char** argv);

#endif /* SIL_CLI_INTERNAL_H */
