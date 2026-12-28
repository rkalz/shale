#include "eval/eval_internal.h"

float eval_compute_logprob_and_ranks(const float* logits, int32_t V, int32_t tgt, int* out_top1, int* out_top5) {
    float mx = logits[0];
    for (int32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    double sum_e = 0.0;
    for (int32_t i = 0; i < V; i++) sum_e += exp((double)(logits[i] - mx));
    float lse = mx + (float)log(sum_e);
    float tv = logits[tgt];
    int greater = 0;
    for (int32_t i = 0; i < V; i++) {
        if (logits[i] > tv) greater++;
    }
    if (out_top1) *out_top1 = (greater == 0) ? 1 : 0;
    if (out_top5) *out_top5 = (greater < 5)  ? 1 : 0;
    return tv - lse;
}

float eval_compute_logprob_and_conf(const float* logits, int32_t V, int32_t tgt, int* out_top1, float* out_pmax) {
    float mx = logits[0];
    for (int32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    double sum_e = 0.0;
    for (int32_t i = 0; i < V; i++) sum_e += exp((double)(logits[i] - mx));
    float lse = mx + (float)log(sum_e);
    if (out_pmax) *out_pmax = expf(mx - lse);
    if (out_top1) {
        float tv = logits[tgt];
        int top1 = 1;
        for (int32_t i = 0; i < V; i++) {
            if (logits[i] > tv) { top1 = 0; break; }
        }
        *out_top1 = top1;
    }
    return logits[tgt] - lse;
}

int32_t eval_bos_id(const SilBpe* bpe) {
    if (!bpe || bpe->mode == BPE_MODE_SHALE) return BPE_EOS_ID;
    return (bpe->bos_id >= 0) ? bpe->bos_id : ((bpe->eos_id >= 0) ? bpe->eos_id : 0);
}

double eval_score_seq_gpu(SilGpuState* gpu, const SilBpe* bpe, const char* text, float* logits, int32_t V) {
    int32_t toks[256];
    toks[0] = eval_bos_id(bpe);
    int32_t n = bpe_encode(bpe, text, strlen(text), toks + 1, 250);
    int32_t total = 1 + n;
    if (total < 2) return 0.0;

    gpu_state_reset_kv(gpu);
    double lp = 0.0;
    for (int32_t t = 0; t < total - 1; t++) {
        gpu_forward_token(gpu, toks[t], t, logits);
        lp += eval_compute_logprob_and_ranks(logits, V, toks[t + 1], NULL, NULL);
    }
    return lp;
}

double eval_score_seq_cpu(SilCpuState* cpu, const SilBpe* bpe, const char* text, float* logits, int32_t V) {
    int32_t toks[256];
    toks[0] = eval_bos_id(bpe);
    int32_t n = bpe_encode(bpe, text, strlen(text), toks + 1, 250);
    int32_t total = 1 + n;
    if (total < 2) return 0.0;

    cpu_state_reset_kv(cpu);
    double lp = 0.0;
    for (int32_t t = 0; t < total - 1; t++) {
        cpu_forward_token(cpu, toks[t], t, logits);
        lp += eval_compute_logprob_and_ranks(logits, V, toks[t + 1], NULL, NULL);
    }
    return lp;
}



#if SIL_HAVE_D3D12
double eval_score_seq_d3d12(SilD3d12State* dg, const SilBpe* bpe, const char* text, float* logits, int32_t V) {
    int32_t toks[256];
    toks[0] = eval_bos_id(bpe);
    int32_t n = bpe_encode(bpe, text, strlen(text), toks + 1, 250);
    int32_t total = 1 + n;
    if (total < 2) return 0.0;

    d3d12_state_reset_kv(dg);
    double lp = 0.0;
    int32_t off = 0;
    while (off < total - 1) {
        int32_t k = (total - 1) - off;
        if (k > 8) k = 8;
        d3d12_forward_batch_tokens(dg, toks + off, k, off, logits);
        for (int32_t j = 0; j < k; j++) {
            lp += eval_compute_logprob_and_ranks(logits + (size_t)j * (size_t)V, V, toks[off + j + 1], NULL, NULL);
        }
        off += k;
    }
    return lp;
}

#endif

int eval_read_line_dyn(FILE* f, char** buf, size_t* cap, size_t* out_len) {
    if (!*buf || *cap == 0) {
        *cap = 4096u;
        *buf = (char*)malloc(*cap);
        if (!*buf) return -1;
    }
    size_t len = 0;
    int ch = 0;
    while ((ch = fgetc(f)) != EOF) {
        if (ch == '\n') break;
        if (ch == '\r') continue;
        if (len + 2u >= *cap) {
            size_t ncap = (*cap) * 2u;
            char* nb = (char*)realloc(*buf, ncap);
            if (!nb) return -1;
            *buf = nb;
            *cap = ncap;
        }
        (*buf)[len++] = (char)ch;
    }
    if (ch == EOF && len == 0) return 0;
    (*buf)[len] = '\0';
    if (out_len) *out_len = len;
    return 1;
}

size_t eval_unescape_tsv(const char* src, size_t slen, char* dst, size_t dst_cap) {
    size_t j = 0;
    for (size_t i = 0; i < slen && j + 1u < dst_cap; i++) {
        if (src[i] == '\\' && i + 1u < slen) {
            char nxt = src[i + 1u];
            if (nxt == 'n')      { dst[j++] = '\n'; i++; }
            else if (nxt == 't') { dst[j++] = '\t'; i++; }
            else if (nxt == 'r') { dst[j++] = '\r'; i++; }
            else if (nxt == '\\'){ dst[j++] = '\\'; i++; }
            else                 { dst[j++] = src[i]; }
        } else {
            dst[j++] = src[i];
        }
    }
    if (dst_cap > 0) dst[j] = '\0';
    return j;
}

void eval_write_escaped_tsv(FILE* f, const char* s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\\')      fputs("\\\\", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else                fputc((int)c, f);
    }
}

typedef struct {
    int32_t id;
    float   p;
} EvalSampleCand;

static int eval_cmp_cand_desc(const void* a, const void* b) {
    float pa = ((const EvalSampleCand*)a)->p;
    float pb = ((const EvalSampleCand*)b)->p;
    return (pb > pa) - (pb < pa);
}

int32_t eval_sample_logits(float* logits, int32_t V, float temp, float top_p, float min_p,
                                  float rep_pen, const int32_t* history, int hist_len, uint32_t* rng) {
    if (rep_pen > 1.0001f && history && hist_len > 0) {
        int start = (hist_len > 64) ? (hist_len - 64) : 0;
        for (int i = start; i < hist_len; i++) {
            int32_t t = history[i];
            if (t < 0 || t >= V) continue;
            int dup = 0;
            for (int j = start; j < i; j++) {
                if (history[j] == t) { dup = 1; break; }
            }
            if (!dup) {
                logits[t] = (logits[t] > 0.0f) ? (logits[t] / rep_pen) : (logits[t] * rep_pen);
            }
        }
    }
    if (temp <= 1e-5f) {
        int32_t bi = 0;
        float bv = logits[0];
        for (int32_t i = 1; i < V; i++) {
            if (logits[i] > bv) { bv = logits[i]; bi = i; }
        }
        return bi;
    }
    float mx = logits[0];
    for (int32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
    float* probs = (float*)malloc((size_t)V * sizeof(float));
    EvalSampleCand* cands = (EvalSampleCand*)malloc((size_t)V * sizeof(EvalSampleCand));
    if (!probs || !cands) {
        free(probs);
        free(cands);
        int32_t bi = 0;
        float bv = logits[0];
        for (int32_t i = 1; i < V; i++) if (logits[i] > bv) { bv = logits[i]; bi = i; }
        return bi;
    }
    double sum = 0.0;
    float max_p = 0.0f;
    for (int32_t i = 0; i < V; i++) {
        float p = expf((logits[i] - mx) / temp);
        probs[i] = p;
        sum += (double)p;
        if (p > max_p) max_p = p;
    }
    float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
    float eff_min_p = (min_p > 0.0f) ? ((min_p > 0.99f) ? 0.99f : min_p) : 1e-4f;
    float p_thresh = (max_p * inv_sum) * eff_min_p;
    int nc = 0;
    for (int32_t i = 0; i < V; i++) {
        float pn = probs[i] * inv_sum;
        if (pn >= p_thresh || i == 0) {
            cands[nc].id = i;
            cands[nc].p = pn;
            nc++;
        }
    }
    qsort(cands, (size_t)nc, sizeof(EvalSampleCand), eval_cmp_cand_desc);
    float limit = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;
    double kept_sum = 0.0;
    int kept = 0;
    for (int i = 0; i < nc; i++) {
        kept_sum += (double)cands[i].p;
        kept++;
        if (kept >= 1 && (float)kept_sum >= limit) break;
    }
    *rng ^= *rng << 13;
    *rng ^= *rng >> 17;
    *rng ^= *rng << 5;
    double r = ((double)(*rng & 0xFFFFFFu) / (double)0x1000000u) * kept_sum;
    double cdf = 0.0;
    int32_t sel = cands[kept - 1].id;
    for (int i = 0; i < kept; i++) {
        cdf += (double)cands[i].p;
        if (cdf >= r) { sel = cands[i].id; break; }
    }
    free(cands);
    free(probs);
    return sel;
}

char* eval_format_chat_prompt(const SilBpe* bpe, const char* prompt) {
    size_t fl = strlen(prompt) + 160u;
    char* buf = (char*)malloc(fl);
    if (!buf) return NULL;
    int32_t cs = bpe ? bpe->chat_style : BPE_CHAT_SHALE;
    if (cs == BPE_CHAT_CHATML) {
        snprintf(buf, fl,
                 "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n"
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt);
    } else if (cs == BPE_CHAT_ZEPHYR) {
        snprintf(buf, fl,
                 "<|system|>\nYou are a helpful assistant.</s>\n"
                 "<|user|>\n%s</s>\n<|assistant|>\n", prompt);
    } else {
        snprintf(buf, fl, "User: %s\nAssistant: ", prompt);
    }
    return buf;
}

