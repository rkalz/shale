#include "runtime/server_internal.h"

#ifdef SIL_HAVE_SERVER

static volatile sig_atomic_t g_srv_stop = 0;

static void srv_on_signal(int sig) {
    (void)sig;
    g_srv_stop = 1;
}

int srv_send_all(SrvSock s, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > 65536u) chunk = 65536u;
#ifdef _WIN32
        int n = send(s, data + off, (int)chunk, 0);
#else
        ssize_t n = send(s, data + off, chunk, 0);
#endif
        if (n <= 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

static const char* srv_status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default:  return "Error";
    }
}

void srv_send_http(SrvSock s, int code, const char* ctype, const char* body, size_t body_len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %zu\r\n"
                        "Access-Control-Allow-Origin: *\r\n"
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                        "Connection: close\r\n\r\n",
                        code, srv_status_text(code), ctype, body_len);
    if (hlen > 0) (void)srv_send_all(s, hdr, (size_t)hlen);
    if (body && body_len > 0) (void)srv_send_all(s, body, body_len);
}

void srv_send_error(SrvSock s, int code, const char* msg) {
    SrvBuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"error\":{\"message\":");
    sbuf_append_json_str(&b, msg, strlen(msg));
    sbuf_puts(&b, ",\"type\":\"invalid_request_error\"}}");
    srv_send_http(s, code, "application/json", b.data ? b.data : "{}", b.len);
    sbuf_free(&b);
}

int srv_send_sse_headers(SrvSock s) {
    static const char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    return srv_send_all(s, hdr, sizeof(hdr) - 1u);
}

int srv_send_sse_data(SrvSock s, const char* json, size_t len) {
    if (srv_send_all(s, "data: ", 6u) != 0) return -1;
    if (srv_send_all(s, json, len) != 0) return -1;
    return srv_send_all(s, "\n\n", 2u);
}

static int srv_ascii_ncasecmp(const char* a, const char* b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int ca = tolower((unsigned char)a[i]);
        int cb = tolower((unsigned char)b[i]);
        if (ca != cb) return ca - cb;
    }
    return 0;
}

/* Reads one HTTP/1.1 request (headers + Content-Length body up to SRV_MAX_BODY). */
static int srv_read_request(SrvSock s, char* method, size_t method_cap,
                            char* path, size_t path_cap,
                            SrvBuf* body, int* out_too_large) {
    *out_too_large = 0;
    sbuf_clear(body);
    SrvBuf raw;
    sbuf_init(&raw);

    char tmp[8192];
    size_t hdr_end = 0;
    int found_hdr = 0;
    while (!found_hdr) {
        if (raw.len >= SRV_MAX_HDR) {
            sbuf_free(&raw);
            *out_too_large = 1;
            return -1;
        }
#ifdef _WIN32
        int nr = recv(s, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t nr = recv(s, tmp, sizeof(tmp), 0);
#endif
        if (nr <= 0) {
            sbuf_free(&raw);
            return -1;
        }
        if (sbuf_append(&raw, tmp, (size_t)nr) != 0) {
            sbuf_free(&raw);
            return -1;
        }
        const char* p = strstr(raw.data, "\r\n\r\n");
        if (p) {
            hdr_end = (size_t)(p - raw.data) + 4u;
            found_hdr = 1;
        }
    }

    const char* line_end = strstr(raw.data, "\r\n");
    if (!line_end) {
        sbuf_free(&raw);
        return -1;
    }
    const char* sp1 = (const char*)memchr(raw.data, ' ', (size_t)(line_end - raw.data));
    if (!sp1) { sbuf_free(&raw); return -1; }
    size_t mlen = (size_t)(sp1 - raw.data);
    if (mlen >= method_cap) mlen = method_cap - 1u;
    memcpy(method, raw.data, mlen);
    method[mlen] = '\0';

    const char* p0 = sp1 + 1;
    const char* sp2 = (const char*)memchr(p0, ' ', (size_t)(line_end - p0));
    if (!sp2) { sbuf_free(&raw); return -1; }
    size_t plen = (size_t)(sp2 - p0);
    const char* qmark = (const char*)memchr(p0, '?', plen);
    if (qmark) plen = (size_t)(qmark - p0);
    if (plen >= path_cap) plen = path_cap - 1u;
    memcpy(path, p0, plen);
    path[plen] = '\0';

    size_t content_len = 0;
    const char* h = line_end + 2;
    while (h < raw.data + hdr_end - 2) {
        const char* hend = strstr(h, "\r\n");
        if (!hend) break;
        size_t hlen = (size_t)(hend - h);
        if (hlen >= 15u && srv_ascii_ncasecmp(h, "content-length:", 15u) == 0) {
            const char* v = h + 15;
            while (v < hend && (*v == ' ' || *v == '\t')) v++;
            unsigned long long cl = strtoull(v, NULL, 10);
            if (cl > SRV_MAX_BODY) {
                sbuf_free(&raw);
                *out_too_large = 1;
                return -1;
            }
            content_len = (size_t)cl;
        }
        h = hend + 2;
    }

    size_t have_body = raw.len - hdr_end;
    if (have_body > 0) {
        size_t take = (content_len > 0 && have_body > content_len) ? content_len : have_body;
        if (sbuf_append(body, raw.data + hdr_end, take) != 0) {
            sbuf_free(&raw);
            return -1;
        }
    }
    sbuf_free(&raw);

    while (body->len < content_len) {
        size_t rem = content_len - body->len;
        if (rem > sizeof(tmp)) rem = sizeof(tmp);
#ifdef _WIN32
        int nr = recv(s, tmp, (int)rem, 0);
#else
        ssize_t nr = recv(s, tmp, rem, 0);
#endif
        if (nr <= 0) return -1;
        if (sbuf_append(body, tmp, (size_t)nr) != 0) return -1;
    }
    return 0;
}

/* ---------------- Strict minimal JSON parser ---------------- */

static void srv_handle_health(SrvState* st, SrvSock cs) {
    char buf[512];
    int n = snprintf(buf, sizeof(buf),
                     "{\"status\":\"ok\",\"model\":\"%s\",\"backend\":\"%s\",\"kv\":\"%s\","
                     "\"ctx\":%d,\"kv_cache_tokens\":%d,\"kv_cache_hits\":%llu,"
                     "\"kv_cache_misses\":%llu,\"requests\":%llu,\"rag_loaded\":%s}",
                     st->model_id, sil_engine_name(st->eng), st->kv_name,
                     st->max_seq, st->kv_len, st->kv_hits, st->kv_misses,
                     st->requests, st->rag ? "true" : "false");
    srv_send_http(cs, 200, "application/json", buf, (size_t)(n > 0 ? n : 0));
}

static void srv_handle_models(SrvState* st, SrvSock cs) {
    SrvBuf b;
    sbuf_init(&b);
    sbuf_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    sbuf_append_json_str(&b, st->model_id, strlen(st->model_id));
    sbuf_puts(&b, ",\"object\":\"model\",\"owned_by\":\"shale\"}]}");
    srv_send_http(cs, 200, "application/json", b.data ? b.data : "{}", b.len);
    sbuf_free(&b);
}

static const char* srv_kv_name(SilKvType kv) {
    if (kv == SIL_KV_FP16) return "fp16";
    if (kv == SIL_KV_INT8) return "int8";
    return "fp32";
}

static const char* srv_basename(const char* p) {
    const char* s1 = strrchr(p, '/');
    const char* s2 = strrchr(p, '\\');
    const char* b = (s1 && s2) ? ((s1 > s2) ? s1 + 1 : s2 + 1) : (s1 ? s1 + 1 : (s2 ? s2 + 1 : p));
    return (b && b[0]) ? b : p;
}

int sil_serve_run(const SilServeConfig* cfg) {
    if (!cfg || !cfg->model_path || !cfg->bpe_path) return 1;

    SilModel* m = sil_model_load(cfg->model_path);
    SilBpe* bpe = bpe_load(cfg->bpe_path);
    if (!m || !bpe) {
        fprintf(stderr, "[SERVE] Failed to load model or BPE.\n");
        if (bpe) bpe_free(bpe);
        if (m) sil_model_free(m);
        return 1;
    }
    if (cfg->ctx_override >= 64 && cfg->ctx_override <= 8192) {
        m->cfg.max_seq_len = cfg->ctx_override;
    }
    const char* be = (cfg->backend && cfg->backend[0]) ? cfg->backend : "avx2_vnni";
    int nt = (cfg->threads > 0) ? cfg->threads : 8;
    SilEngine* eng = sil_engine_create_ex(m, be, nt, cfg->fast_int8, cfg->kv_type, "kernels");
    if (!eng) {
        fprintf(stderr, "[SERVE] Failed to create backend '%s'.\n", be);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

    SilRagIndex* rag = NULL;
    if (cfg->rag_path && cfg->rag_path[0]) {
        rag = sil_rag_load(cfg->rag_path);
        if (!rag) {
            fprintf(stderr, "[SERVE] Failed to load RAG pack '%s'.\n", cfg->rag_path);
            sil_engine_free(eng);
            bpe_free(bpe);
            sil_model_free(m);
            return 1;
        }
    }
    SilEmbModel* rag_emb = NULL;
    if (cfg->rag_embed_path && cfg->rag_embed_path[0]) {
        rag_emb = sil_emb_load(cfg->rag_embed_path);
        if (!rag_emb) {
            fprintf(stderr, "[SERVE] Failed to load RAG embedder '%s'.\n", cfg->rag_embed_path);
            if (rag) sil_rag_free(rag);
            sil_engine_free(eng);
            bpe_free(bpe);
            sil_model_free(m);
            return 1;
        }
    }

    SilRagGate* rag_gate = rag_emb ? sil_rag_gate_load_for_embedder(cfg->rag_gate_path, cfg->rag_embed_path) : NULL;

    SrvState st;
    memset(&st, 0, sizeof(st));
    st.m        = m;
    st.bpe      = bpe;
    st.eng      = eng;
    st.rag      = rag;
    st.rag_emb  = rag_emb;
    st.rag_gate = rag_gate;
    st.kv_name = srv_kv_name(cfg->kv_type);
    st.V       = m->cfg.vocab_size;
    st.max_seq = m->cfg.max_seq_len;
    const char* mid = (cfg->model_id && cfg->model_id[0]) ? cfg->model_id : srv_basename(cfg->model_path);
    snprintf(st.model_id, sizeof(st.model_id), "%s", mid);

    st.kv_toks      = (int32_t*)calloc((size_t)(st.max_seq + 64), sizeof(int32_t));
    st.ptoks        = (int32_t*)malloc((size_t)(st.max_seq + 512) * sizeof(int32_t));
    st.history      = (int32_t*)malloc((size_t)(st.max_seq + 512) * sizeof(int32_t));
    st.logits       = (float*)malloc((size_t)st.V * sizeof(float));
    st.first_logits = (float*)malloc((size_t)st.V * sizeof(float));
    st.work_logits  = (float*)malloc((size_t)st.V * sizeof(float));
    st.probs        = (float*)malloc((size_t)st.V * sizeof(float));
    st.cands        = (SrvCand*)malloc((size_t)st.V * sizeof(SrvCand));
    if (!st.kv_toks || !st.ptoks || !st.history || !st.logits ||
        !st.first_logits || !st.work_logits || !st.probs || !st.cands) {
        fprintf(stderr, "[SERVE] Out of memory allocating server buffers.\n");
        free(st.kv_toks); free(st.ptoks); free(st.history);
        free(st.logits); free(st.first_logits); free(st.work_logits);
        free(st.probs); free(st.cands);
        if (rag_gate) sil_rag_gate_free(rag_gate);
        if (rag_emb) sil_emb_free(rag_emb);
        if (rag) sil_rag_free(rag);
        sil_engine_free(eng);
        bpe_free(bpe);
        sil_model_free(m);
        return 1;
    }

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[SERVE] WSAStartup failed.\n");
        return 1;
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    g_srv_stop = 0;
    signal(SIGINT, srv_on_signal);
#ifdef SIGTERM
    signal(SIGTERM, srv_on_signal);
#endif

    SrvSock ls = socket(AF_INET, SOCK_STREAM, 0);
    if (ls == SRV_INVALID_SOCK) {
        fprintf(stderr, "[SERVE] socket() failed.\n");
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof(one));

    const char* host = (cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1";
    int port = (cfg->port > 0) ? cfg->port : 8080;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (bind(ls, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        fprintf(stderr, "[SERVE] bind(%s:%d) failed.\n", host, port);
        srv_close(ls);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }
    if (listen(ls, 16) != 0) {
        fprintf(stderr, "[SERVE] listen() failed.\n");
        srv_close(ls);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    printf("[SHALE-SERVE] Listening on http://%s:%d | model=%s | backend=%s | kv=%s | ctx=%d | rag=%d | emb=%d | gate=%s\n",
           host, port, st.model_id, sil_engine_name(eng), st.kv_name, st.max_seq,
           rag ? sil_rag_doc_count(rag) : 0, rag_emb ? rag_emb->hdr.d_model : 0,
           rag_gate ? "on" : "off");
    fflush(stdout);

    SrvBuf body;
    sbuf_init(&body);
    while (!g_srv_stop) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(ls, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 250000;
        int sr = select((int)ls + 1, &rfds, NULL, NULL, &tv);
        if (sr <= 0) continue;

        struct sockaddr_in caddr;
        socklen_t clen = (socklen_t)sizeof(caddr);
        SrvSock cs = accept(ls, (struct sockaddr*)&caddr, &clen);
        if (cs == SRV_INVALID_SOCK) continue;

        char method[16], path[256];
        int too_large = 0;
        if (srv_read_request(cs, method, sizeof(method), path, sizeof(path), &body, &too_large) != 0) {
            if (too_large) srv_send_error(cs, 413, "Request body exceeds 4 MB limit");
            srv_close(cs);
            continue;
        }
        if (strcmp(method, "OPTIONS") == 0) {
            srv_send_http(cs, 204, "text/plain", "", 0u);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
            srv_handle_health(&st, cs);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
            srv_handle_models(&st, cs);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/completions") == 0) {
            SrvReq req;
            srv_req_init(&req, 0, cfg->rag_k);
            if (!body.data || json_parse_request(body.data, &req) != 0) {
                srv_send_error(cs, 400, "Invalid JSON body");
            } else {
                srv_handle_completion(&st, cs, 0, &req);
            }
            srv_req_free(&req);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
            SrvReq req;
            srv_req_init(&req, 1, cfg->rag_k);
            if (!body.data || json_parse_request(body.data, &req) != 0) {
                srv_send_error(cs, 400, "Invalid JSON body");
            } else {
                srv_handle_completion(&st, cs, 1, &req);
            }
            srv_req_free(&req);
        } else {
            srv_send_error(cs, 404, "Not found");
        }
        srv_close(cs);
    }

    sbuf_free(&body);
    srv_close(ls);
#ifdef _WIN32
    WSACleanup();
#endif
    free(st.kv_toks); free(st.ptoks); free(st.history);
    free(st.logits); free(st.first_logits); free(st.work_logits);
    free(st.probs); free(st.cands);
    if (rag_gate) sil_rag_gate_free(rag_gate);
    if (rag_emb) sil_emb_free(rag_emb);
    if (rag) sil_rag_free(rag);
    sil_engine_free(eng);
    bpe_free(bpe);
    sil_model_free(m);
    printf("[SHALE-SERVE] Stopped cleanly.\n");
    return 0;
}


#else
#include <stdio.h>
int sil_serve_run(const SilServeConfig* cfg) {
    (void)cfg;
    fprintf(stderr, "[SERVE] Built without SIL_HAVE_SERVER.\n");
    return 1;
}
#endif