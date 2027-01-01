#ifndef SIL_SERVER_INTERNAL_H
#define SIL_SERVER_INTERNAL_H

#include "runtime/server.h"

#ifdef SIL_HAVE_SERVER

#include "backends/backend.h"
#include "core/bpe.h"
#include "core/platform.h"
#include "runtime/rag.h"
#include "runtime/rag_embed.h"
#include "runtime/rag_gate.h"
#include "runtime/grammar.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
typedef SOCKET SrvSock;
#define SRV_INVALID_SOCK INVALID_SOCKET
#define srv_close(s) closesocket(s)
#else
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
typedef int SrvSock;
#define SRV_INVALID_SOCK (-1)
#define srv_close(s) close(s)
#endif

#include <ctype.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SRV_MAX_BODY      (4u * 1024u * 1024u)
#define SRV_MAX_HDR       (64u * 1024u)
#define SRV_MAX_STOPS     8
#define SRV_MAX_STOP_LEN  128
#define SRV_MAX_CHOICES   8
#define SRV_MAX_MESSAGES  128

typedef struct {
    char*  data;
    size_t len;
    size_t cap;
} SrvBuf;

typedef struct {
    char* role;
    char* content;
} SrvMsg;

typedef struct {
    SrvBuf         prompt;
    SrvMsg         msgs[SRV_MAX_MESSAGES];
    int            n_msgs;
    int            max_tokens;
    float          temp;
    float          top_p;
    float          min_p;
    float          rep_pen;
    int            no_rep_n;
    int            n;
    char           stops[SRV_MAX_STOPS][SRV_MAX_STOP_LEN];
    int            n_stops;
    uint32_t       seed;
    int            has_seed;
    int            stream;
    int            use_rag;
    int            rag_k;
    SilGrammarMode grammar;
} SrvReq;

typedef struct {
    int32_t id;
    float   p;
} SrvCand;

typedef struct {
    SilModel*          m;
    SilBpe*            bpe;
    SilEngine*         eng;
    SilRagIndex*       rag;
    SilEmbModel*       rag_emb;
    SilRagGate*        rag_gate;
    char               model_id[256];
    const char*        kv_name;
    int32_t            V;
    int32_t            max_seq;
    int32_t*           kv_toks;
    int32_t            kv_len;
    int32_t*           ptoks;
    int32_t*           history;
    float*             logits;
    float*             first_logits;
    float*             work_logits;
    float*             probs;
    SrvCand*           cands;
    unsigned long long requests;
    unsigned long long kv_hits;
    unsigned long long kv_misses;
} SrvState;

/* server_json.c */
void sbuf_init(SrvBuf* b);
void sbuf_free(SrvBuf* b);
void sbuf_clear(SrvBuf* b);
int  sbuf_reserve(SrvBuf* b, size_t need);
int  sbuf_append(SrvBuf* b, const char* s, size_t n);
int  sbuf_puts(SrvBuf* b, const char* s);
int  sbuf_putc(SrvBuf* b, char c);
int  sbuf_append_json_esc(SrvBuf* b, const char* s, size_t n);
int  sbuf_append_json_str(SrvBuf* b, const char* s, size_t n);
void srv_req_init(SrvReq* r, int is_chat, int default_rag_k);
void srv_req_free(SrvReq* r);
void srv_add_stop(SrvReq* r, const char* s, size_t n);
int  json_parse_request(const char* body, SrvReq* r);

/* server_kv_cache.c */
int     srv_format_chat_prompt(const SilBpe* bpe, SilRagIndex* rag, const SilEmbModel* rag_emb, const SilRagGate* rag_gate, SrvReq* req, SrvBuf* out, SrvBuf* rag_ctx_out);
int32_t srv_common_prefix(const int32_t* a, int32_t na, const int32_t* b, int32_t nb);
int32_t srv_kv_prefill_with_cache(SrvState* st, int32_t n_pre, double* out_prefill_ms);

/* server_generate.c */
void srv_handle_completion(SrvState* st, SrvSock cs, int is_chat, const SrvReq* req_in);

/* server.c */
int  srv_send_all(SrvSock s, const char* data, size_t len);
void srv_send_http(SrvSock s, int code, const char* ctype, const char* body, size_t body_len);
void srv_send_error(SrvSock s, int code, const char* msg);
int  srv_send_sse_headers(SrvSock s);
int  srv_send_sse_data(SrvSock s, const char* json, size_t len);

#endif /* SIL_HAVE_SERVER */
#endif /* SIL_SERVER_INTERNAL_H */
