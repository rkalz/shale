#include "compat/gguf_internal.h"

static const GgufTensorInfo* find_tensor(const GgufTensorInfo* ts, uint64_t n, const char* name) {
    for (uint64_t i = 0; i < n; i++) {
        if (strcmp(ts[i].name, name) == 0) return &ts[i];
    }
    return NULL;
}

static int load_vec_f32(FILE* f, int64_t data_start, const GgufTensorInfo* ti, int32_t expected_len, float* dst) {
    if (!ti) return -1;
    int32_t bs = 1; size_t ts = 4;
    if (gguf_ggml_type_sizes(ti->ggml_type, &bs, &ts) != 0) {
        fprintf(stderr, "[GGUF] Unsupported type %u on vector %s\n", ti->ggml_type, ti->name);
        return -1;
    }
    if ((int32_t)ti->dims[0] != expected_len) {
        fprintf(stderr, "[GGUF] Shape mismatch on %s: got %llu, expected %d\n",
                ti->name, (unsigned long long)ti->dims[0], expected_len);
        return -1;
    }
    size_t row_bytes = (size_t)(expected_len / bs) * ts;
    uint8_t* raw = (uint8_t*)malloc(row_bytes);
    if (!raw) return -1;
    if (sil_fseek64(f, data_start + (int64_t)ti->offset, SEEK_SET) != 0 || gguf_read_exact(f, raw, row_bytes) != 0) {
        free(raw);
        return -1;
    }
    int rc = gguf_dequant_row(ti->ggml_type, raw, expected_len, dst);
    free(raw);
    return rc;
}

static int load_mat_sil(FILE* f, int64_t data_start, const GgufTensorInfo* ti,
                        SilMatrix* dst, int unperm_rope, int32_t head_dim) {
    if (!ti) return -1;
    if (ti->n_dims != 2 || (int32_t)ti->dims[0] != dst->cols || (int32_t)ti->dims[1] != dst->rows) {
        fprintf(stderr, "[GGUF] Matrix shape mismatch on %s: got [%llu x %llu], expected [%d x %d]\n",
                ti->name, (unsigned long long)ti->dims[1], (unsigned long long)ti->dims[0], dst->rows, dst->cols);
        return -1;
    }
    int32_t bs = 1; size_t ts = 4;
    if (gguf_ggml_type_sizes(ti->ggml_type, &bs, &ts) != 0) {
        fprintf(stderr, "[GGUF] Unsupported ggml_type %u on matrix %s\n", ti->ggml_type, ti->name);
        return -1;
    }
    if (dst->cols % bs != 0) {
        fprintf(stderr, "[GGUF] Matrix cols=%d not divisible by ggml block_size=%d on %s\n",
                dst->cols, bs, ti->name);
        return -1;
    }
    size_t row_bytes = (size_t)(dst->cols / bs) * ts;
    uint8_t* raw = (uint8_t*)malloc(row_bytes);
    float*   f32 = (float*)malloc((size_t)dst->cols * sizeof(float));
    if (!raw || !f32) { free(raw); free(f32); return -1; }

    if (sil_fseek64(f, data_start + (int64_t)ti->offset, SEEK_SET) != 0) {
        free(raw); free(f32); return -1;
    }
    int32_t half_hd = head_dim / 2;
    for (int32_t r = 0; r < dst->rows; r++) {
        if (gguf_read_exact(f, raw, row_bytes) != 0) {
            free(raw); free(f32); return -1;
        }
        int32_t dst_r = r;
        if (unperm_rope && head_dim > 0) {
            int32_t h = r / head_dim;
            int32_t local = r % head_dim;
            dst_r = h * head_dim + ((local & 1) ? (half_hd + (local >> 1)) : (local >> 1));
        }
        if (ti->ggml_type == GGML_T_Q4_0 && dst->quant_type == SIL_QUANT_Q4_0) {
            gguf_repack_q4_0_row(raw, dst->cols, dst_r, dst);
        } else {
            if (gguf_dequant_row(ti->ggml_type, raw, dst->cols, f32) != 0) {
                free(raw); free(f32); return -1;
            }
            gguf_quantize_f32_row_to_sil(f32, dst->cols, dst_r, dst);
        }
    }
    free(raw);
    free(f32);
    return 0;
}

static uint64_t fnv_str(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

static int suffix_eq(const char* key, const char* arch, const char* suffix) {
    size_t al = strlen(arch);
    return strncmp(key, arch, al) == 0 && key[al] == '.' && strcmp(key + al + 1, suffix) == 0;
}

int sil_import_gguf(const char* gguf_path, const char* out_sil_path, const char* out_bpe_path,
                    int32_t target_quant, int32_t max_seq_override) {
    FILE* f = fopen(gguf_path, "rb");
    if (!f) {
        fprintf(stderr, "[GGUF] Cannot open %s\n", gguf_path);
        return 1;
    }

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (gguf_read_u32(f, &magic) != 0 || gguf_read_u32(f, &version) != 0 ||
        gguf_read_u64(f, &n_tensors) != 0 || gguf_read_u64(f, &n_kv) != 0) {
        fprintf(stderr, "[GGUF] Truncated header in %s\n", gguf_path);
        fclose(f);
        return 1;
    }
    if (magic != GGUF_MAGIC || (version != 2 && version != 3)) {
        fprintf(stderr, "[GGUF] Unsupported GGUF magic/version (0x%08X v%u)\n", magic, version);
        fclose(f);
        return 1;
    }

    char arch[64] = "llama";
    char tok_model[64] = "gpt2";
    char* chat_template = NULL;
    uint32_t alignment = 32;
    int32_t d_model = 0, n_layers = 0, d_ff = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, ctx_len = 512;
    float rope_theta = 10000.0f, rms_eps = 1e-5f;

    int32_t vocab_size = 0, num_merges = 0;
    int32_t bos_id = -1, eos_id = -1, eot_id = -1, add_bos = -1;
    char**    tok_strs = NULL;
    uint8_t*  tok_types = NULL;
    float*    tok_scores = NULL;
    char**    merge_strs = NULL;

    for (uint64_t i = 0; i < n_kv; i++) {
        char* key = gguf_read_str(f, NULL);
        uint32_t vt = 0;
        if (!key || gguf_read_u32(f, &vt) != 0) {
            fprintf(stderr, "[GGUF] Corrupt KV entry %llu\n", (unsigned long long)i);
            free(key);
            fclose(f);
            return 1;
        }
        int handled = 0;
        if (strcmp(key, "general.architecture") == 0 && vt == GGUF_TYPE_STRING) {
            char* s = gguf_read_str(f, NULL);
            if (s) { snprintf(arch, sizeof(arch), "%s", s); free(s); }
            handled = 1;
        } else if (strcmp(key, "general.alignment") == 0) {
            int64_t v = 32;
            if (gguf_read_scalar_int64(f, vt, &v) == 0 && v > 0) alignment = (uint32_t)v;
            handled = 1;
        } else if (suffix_eq(key, arch, "embedding_length")) {
            int64_t v = 0; if (gguf_read_scalar_int64(f, vt, &v) == 0) d_model = (int32_t)v; handled = 1;
        } else if (suffix_eq(key, arch, "block_count")) {
            int64_t v = 0; if (gguf_read_scalar_int64(f, vt, &v) == 0) n_layers = (int32_t)v; handled = 1;
        } else if (suffix_eq(key, arch, "feed_forward_length")) {
            int64_t v = 0; if (gguf_read_scalar_int64(f, vt, &v) == 0) d_ff = (int32_t)v; handled = 1;
        } else if (suffix_eq(key, arch, "attention.head_count")) {
            int64_t v = 0; if (gguf_read_scalar_int64(f, vt, &v) == 0) n_heads = (int32_t)v; handled = 1;
        } else if (suffix_eq(key, arch, "attention.head_count_kv")) {
            int64_t v = 0; if (gguf_read_scalar_int64(f, vt, &v) == 0) n_kv_heads = (int32_t)v; handled = 1;
        } else if (suffix_eq(key, arch, "attention.key_length")) {
            int64_t v = 0; if (gguf_read_scalar_int64(f, vt, &v) == 0) head_dim = (int32_t)v; handled = 1;
        } else if (suffix_eq(key, arch, "context_length")) {
            int64_t v = 0; if (gguf_read_scalar_int64(f, vt, &v) == 0) ctx_len = (int32_t)v; handled = 1;
        } else if (suffix_eq(key, arch, "rope.freq_base")) {
            gguf_read_scalar_f32(f, vt, &rope_theta); handled = 1;
        } else if (suffix_eq(key, arch, "attention.layer_norm_rms_epsilon")) {
            gguf_read_scalar_f32(f, vt, &rms_eps); handled = 1;
        } else if (strcmp(key, "tokenizer.ggml.model") == 0 && vt == GGUF_TYPE_STRING) {
            char* s = gguf_read_str(f, NULL);
            if (s) { snprintf(tok_model, sizeof(tok_model), "%s", s); free(s); }
            handled = 1;
        } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
            int64_t v = -1; if (gguf_read_scalar_int64(f, vt, &v) == 0) bos_id = (int32_t)v; handled = 1;
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
            int64_t v = -1; if (gguf_read_scalar_int64(f, vt, &v) == 0) eos_id = (int32_t)v; handled = 1;
        } else if (strcmp(key, "tokenizer.ggml.eot_token_id") == 0) {
            int64_t v = -1; if (gguf_read_scalar_int64(f, vt, &v) == 0) eot_id = (int32_t)v; handled = 1;
        } else if (strcmp(key, "tokenizer.ggml.add_bos_token") == 0) {
            int64_t v = 0; if (gguf_read_scalar_int64(f, vt, &v) == 0) add_bos = (int32_t)v; handled = 1;
        } else if (strcmp(key, "tokenizer.chat_template") == 0 && vt == GGUF_TYPE_STRING) {
            chat_template = gguf_read_str(f, NULL);
            handled = 1;
        } else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vt == GGUF_TYPE_ARRAY) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (gguf_read_u32(f, &et) == 0 && gguf_read_u64(f, &cnt) == 0 && et == GGUF_TYPE_STRING) {
                vocab_size = (int32_t)cnt;
                tok_strs = (char**)calloc((size_t)vocab_size, sizeof(char*));
                for (int32_t k = 0; k < vocab_size; k++) tok_strs[k] = gguf_read_str(f, NULL);
                handled = 1;
            }
        } else if (strcmp(key, "tokenizer.ggml.scores") == 0 && vt == GGUF_TYPE_ARRAY) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (gguf_read_u32(f, &et) == 0 && gguf_read_u64(f, &cnt) == 0 && et == GGUF_TYPE_FLOAT32) {
                tok_scores = (float*)calloc((size_t)cnt, sizeof(float));
                gguf_read_exact(f, tok_scores, (size_t)cnt * sizeof(float));
                handled = 1;
            }
        } else if (strcmp(key, "tokenizer.ggml.token_type") == 0 && vt == GGUF_TYPE_ARRAY) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (gguf_read_u32(f, &et) == 0 && gguf_read_u64(f, &cnt) == 0) {
                tok_types = (uint8_t*)calloc((size_t)cnt, 1);
                for (uint64_t k = 0; k < cnt; k++) {
                    int64_t tv = 1;
                    gguf_read_scalar_int64(f, et, &tv);
                    tok_types[k] = (uint8_t)tv;
                }
                handled = 1;
            }
        } else if (strcmp(key, "tokenizer.ggml.merges") == 0 && vt == GGUF_TYPE_ARRAY) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (gguf_read_u32(f, &et) == 0 && gguf_read_u64(f, &cnt) == 0 && et == GGUF_TYPE_STRING) {
                num_merges = (int32_t)cnt;
                merge_strs = (char**)calloc((size_t)num_merges, sizeof(char*));
                for (int32_t k = 0; k < num_merges; k++) merge_strs[k] = gguf_read_str(f, NULL);
                handled = 1;
            }
        }
        if (!handled) gguf_skip_val(f, vt);
        free(key);
    }

    /* Read tensor descriptors */
    GgufTensorInfo* tensors = (GgufTensorInfo*)calloc((size_t)n_tensors, sizeof(GgufTensorInfo));
    for (uint64_t i = 0; i < n_tensors; i++) {
        tensors[i].name = gguf_read_str(f, NULL);
        gguf_read_u32(f, &tensors[i].n_dims);
        for (uint32_t d = 0; d < tensors[i].n_dims && d < 4; d++) gguf_read_u64(f, &tensors[i].dims[d]);
        for (uint32_t d = 4; d < tensors[i].n_dims; d++) { uint64_t dummy; gguf_read_u64(f, &dummy); }
        gguf_read_u32(f, &tensors[i].ggml_type);
        gguf_read_u64(f, &tensors[i].offset);
    }
    int64_t cur_pos = sil_ftell64(f);
    int64_t a64 = (int64_t)alignment;
    int64_t data_start = (cur_pos + a64 - 1) & ~(a64 - 1);

    if (head_dim == 0 && n_heads > 0) head_dim = d_model / n_heads;
    if (n_kv_heads == 0) n_kv_heads = n_heads;

    if (!tok_strs || vocab_size <= 0 || d_model <= 0 || n_layers <= 0) {
        fprintf(stderr, "[GGUF] Missing required metadata in %s (d=%d L=%d V=%d)\n",
                gguf_path, d_model, n_layers, vocab_size);
        fclose(f);
        return 1;
    }

    /* Resolve tokenizer mode, stop tokens, chat style & merges */
    int32_t bpe_mode = (strcmp(tok_model, "llama") == 0) ? BPE_MODE_SPM : BPE_MODE_GPT2;
    if (add_bos < 0) add_bos = (bpe_mode == BPE_MODE_SPM && bos_id >= 0) ? 1 : 0;

    int32_t chat_style = BPE_CHAT_SHALE;
    if (chat_template) {
        if (strstr(chat_template, "<|im_start|>") != NULL) chat_style = BPE_CHAT_CHATML;
        else if (strstr(chat_template, "<|assistant|>") != NULL) chat_style = BPE_CHAT_ZEPHYR;
    }

    /* Build temporary raw token hash table for merge resolution & special token detection */
    uint32_t rcap = 16384u;
    while (rcap < (uint32_t)vocab_size * 4u) rcap *= 2u;
    int32_t* rht = (int32_t*)malloc(sizeof(int32_t) * rcap);
    for (uint32_t i = 0; i < rcap; i++) rht[i] = -1;
    for (int32_t i = 0; i < vocab_size; i++) {
        const char* s = tok_strs[i] ? tok_strs[i] : "";
        uint32_t idx = (uint32_t)fnv_str(s) & (rcap - 1u);
        int dup = 0;
        while (rht[idx] >= 0) {
            if (strcmp(tok_strs[rht[idx]], s) == 0) { dup = 1; break; }
            idx = (idx + 1u) & (rcap - 1u);
        }
        if (!dup) rht[idx] = i;
    }

    /* Check special stop tokens in vocab if not explicitly set */
    int has_im_start = 0, im_end_id = -1, eot_text_id = -1;
    for (int32_t i = 0; i < vocab_size; i++) {
        if (!tok_strs[i]) continue;
        if (strcmp(tok_strs[i], "<|im_start|>") == 0) has_im_start = 1;
        if (strcmp(tok_strs[i], "<|im_end|>") == 0) im_end_id = i;
        if (strcmp(tok_strs[i], "<|endoftext|>") == 0) eot_text_id = i;
    }
    if (chat_style == BPE_CHAT_SHALE && has_im_start && im_end_id >= 0) chat_style = BPE_CHAT_CHATML;
    if (eot_id < 0 && eot_text_id >= 0 && eot_text_id != eos_id) eot_id = eot_text_id;
    if (eos_id < 0 && im_end_id >= 0) eos_id = im_end_id;
    if (tok_types) {
        if (bos_id >= 0 && bos_id < vocab_size) tok_types[bos_id] = 3;
        if (eos_id >= 0 && eos_id < vocab_size) tok_types[eos_id] = 3;
        if (eot_id >= 0 && eot_id < vocab_size) tok_types[eot_id] = 3;
        if (im_end_id >= 0 && im_end_id < vocab_size) tok_types[im_end_id] = 3;
        for (int32_t i = 0; i < vocab_size; i++) {
            if (tok_strs[i] && strcmp(tok_strs[i], "<|im_start|>") == 0) tok_types[i] = 3;
        }
    }

    uint32_t* ml32 = NULL;
    uint32_t* mr32 = NULL;
    int32_t valid_merges = 0;
    if (num_merges > 0 && merge_strs) {
        ml32 = (uint32_t*)malloc((size_t)num_merges * sizeof(uint32_t));
        mr32 = (uint32_t*)malloc((size_t)num_merges * sizeof(uint32_t));
        for (int32_t m = 0; m < num_merges; m++) {
            const char* ms = merge_strs[m];
            const char* sp = ms ? strchr(ms, ' ') : NULL;
            if (!sp) continue;
            size_t ll = (size_t)(sp - ms);
            char lbuf[1024];
            if (ll >= sizeof(lbuf)) continue;
            memcpy(lbuf, ms, ll);
            lbuf[ll] = '\0';
            const char* rs = sp + 1;

            int32_t lid = -1, rid = -1;
            uint32_t li = (uint32_t)fnv_str(lbuf) & (rcap - 1u);
            while (rht[li] >= 0) {
                if (strcmp(tok_strs[rht[li]], lbuf) == 0) { lid = rht[li]; break; }
                li = (li + 1u) & (rcap - 1u);
            }
            uint32_t ri = (uint32_t)fnv_str(rs) & (rcap - 1u);
            while (rht[ri] >= 0) {
                if (strcmp(tok_strs[rht[ri]], rs) == 0) { rid = rht[ri]; break; }
                ri = (ri + 1u) & (rcap - 1u);
            }
            if (lid >= 0 && rid >= 0) {
                ml32[valid_merges] = (uint32_t)lid;
                mr32[valid_merges] = (uint32_t)rid;
                valid_merges++;
            }
        }
    }
    free(rht);

    SilBpe* bpe = bpe_create_v2(bpe_mode, vocab_size, valid_merges, bos_id, eos_id, eot_id,
                                add_bos, chat_style, tok_strs, tok_types, tok_scores, ml32, mr32);
    free(ml32);
    free(mr32);
    free(chat_template);
    free(tok_types);
    free(tok_scores);
    for (int32_t i = 0; i < vocab_size; i++) free(tok_strs[i]);
    free(tok_strs);
    if (merge_strs) {
        for (int32_t m = 0; m < num_merges; m++) free(merge_strs[m]);
        free(merge_strs);
    }
    if (!bpe || bpe_save(bpe, out_bpe_path) != 0) {
        fprintf(stderr, "[GGUF] Failed saving tokenizer to %s\n", out_bpe_path);
        bpe_free(bpe);
        fclose(f);
        return 1;
    }
    bpe_free(bpe);

    const GgufTensorInfo* t_emb  = find_tensor(tensors, n_tensors, "token_embd.weight");
    const GgufTensorInfo* t_norm = find_tensor(tensors, n_tensors, "output_norm.weight");
    const GgufTensorInfo* t_out  = find_tensor(tensors, n_tensors, "output.weight");
    if (!t_emb || !t_norm) {
        fprintf(stderr, "[GGUF] Missing token_embd.weight or output_norm.weight\n");
        fclose(f);
        return 1;
    }

    SilConfig cfg = {0};
    cfg.vocab_size      = vocab_size;
    cfg.d_model         = d_model;
    cfg.n_layers        = n_layers;
    cfg.n_heads         = n_heads;
    cfg.n_kv_heads      = n_kv_heads;
    cfg.head_dim        = head_dim;
    cfg.d_ff            = d_ff;
    cfg.max_seq_len     = (max_seq_override > 0) ? max_seq_override : (ctx_len > 512 ? 512 : ctx_len);
    cfg.rope_theta      = rope_theta;
    cfg.rms_eps         = rms_eps;
    cfg.quant_type      = target_quant;
    cfg.tied_embeddings = (t_out == NULL) ? 1 : 0;
    cfg.use_subln       = 0;
    cfg.arch_flags      = SIL_FLAG_SILU;

    SilModel* m = sil_model_create(&cfg);
    if (!m) {
        fprintf(stderr, "[GGUF] OOM creating SilModel\n");
        fclose(f);
        return 1;
    }

    /* Warn if QKV biases exist (unsupported by current bias-free attention kernels) */
    for (uint64_t i = 0; i < n_tensors; i++) {
        if (strstr(tensors[i].name, "attn_q.bias") != NULL) {
            fprintf(stderr, "[GGUF] WARNING: Model contains attention QKV biases (%s); Shale attention omits QKV biases.\n",
                    tensors[i].name);
            break;
        }
    }

    /* Load token_embd.weight row by row into FP32 m->token_emb */
    {
        int32_t bs = 1; size_t ts = 4;
        if (gguf_ggml_type_sizes(t_emb->ggml_type, &bs, &ts) != 0) {
            fprintf(stderr, "[GGUF] Unsupported embedding ggml_type %u\n", t_emb->ggml_type);
            sil_model_free(m); fclose(f); return 1;
        }
        size_t rbytes = (size_t)(d_model / bs) * ts;
        uint8_t* raw = (uint8_t*)malloc(rbytes);
        if (sil_fseek64(f, data_start + (int64_t)t_emb->offset, SEEK_SET) != 0) {
            free(raw); sil_model_free(m); fclose(f); return 1;
        }
        for (int32_t r = 0; r < vocab_size; r++) {
            if (gguf_read_exact(f, raw, rbytes) != 0 ||
                gguf_dequant_row(t_emb->ggml_type, raw, d_model, m->token_emb + (size_t)r * d_model) != 0) {
                free(raw); sil_model_free(m); fclose(f); return 1;
            }
        }
        free(raw);
    }

    if (load_vec_f32(f, data_start, t_norm, d_model, m->rms_final) != 0) {
        sil_model_free(m); fclose(f); return 1;
    }

    if (t_out) {
        if (load_mat_sil(f, data_start, t_out, &m->lm_head, 0, head_dim) != 0) {
            sil_model_free(m); fclose(f); return 1;
        }
    } else {
        for (int32_t r = 0; r < vocab_size; r++) {
            gguf_quantize_f32_row_to_sil(m->token_emb + (size_t)r * d_model, d_model, r, &m->lm_head);
        }
    }

    int unperm_llama_rope = (strcmp(arch, "llama") == 0) ? 1 : 0;
    for (int32_t l = 0; l < n_layers; l++) {
        SilLayer* L = &m->layers[l];
        char nm[128];
        const GgufTensorInfo* ti;

        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", l);
        if (load_vec_f32(f, data_start, find_tensor(tensors, n_tensors, nm), d_model, L->rms_att) != 0) goto fail;
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", l);
        if (load_vec_f32(f, data_start, find_tensor(tensors, n_tensors, nm), d_model, L->rms_ffn) != 0) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);
        ti = find_tensor(tensors, n_tensors, nm);
        if (load_mat_sil(f, data_start, ti, &L->wq, unperm_llama_rope, head_dim) != 0) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);
        ti = find_tensor(tensors, n_tensors, nm);
        if (load_mat_sil(f, data_start, ti, &L->wk, unperm_llama_rope, head_dim) != 0) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);
        if (load_mat_sil(f, data_start, find_tensor(tensors, n_tensors, nm), &L->wv, 0, head_dim) != 0) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);
        if (load_mat_sil(f, data_start, find_tensor(tensors, n_tensors, nm), &L->wo, 0, head_dim) != 0) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", l);
        if (load_mat_sil(f, data_start, find_tensor(tensors, n_tensors, nm), &L->w1, 0, head_dim) != 0) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", l);
        if (load_mat_sil(f, data_start, find_tensor(tensors, n_tensors, nm), &L->w3, 0, head_dim) != 0) goto fail;

        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", l);
        if (load_mat_sil(f, data_start, find_tensor(tensors, n_tensors, nm), &L->w2, 0, head_dim) != 0) goto fail;
    }

    if (sil_model_save(m, out_sil_path) != 0) {
        fprintf(stderr, "[GGUF] Failed saving %s\n", out_sil_path);
        goto fail;
    }

    printf("[GGUF] Imported %s -> %s + %s\n", gguf_path, out_sil_path, out_bpe_path);
    printf("       arch=%s d=%d L=%d H=%d/%d hd=%d ff=%d V=%d ctx=%d rope=%.1f tied=%d quant=%s active=%.2f MB bpe_mode=%s chat=%s\n",
           arch, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_ff,
           cfg.vocab_size, cfg.max_seq_len, cfg.rope_theta, cfg.tied_embeddings,
           sil_quant_name(cfg.quant_type), (double)sil_model_active_bytes(m) / (1024.0 * 1024.0),
           bpe_mode == BPE_MODE_SPM ? "SPM" : "GPT2",
           chat_style == BPE_CHAT_CHATML ? "ChatML" : (chat_style == BPE_CHAT_ZEPHYR ? "Zephyr" : "Shale"));

    for (uint64_t i = 0; i < n_tensors; i++) free(tensors[i].name);
    free(tensors);
    sil_model_free(m);
    fclose(f);
    return 0;

fail:
    for (uint64_t i = 0; i < n_tensors; i++) free(tensors[i].name);
    free(tensors);
    sil_model_free(m);
    fclose(f);
    return 1;
}
