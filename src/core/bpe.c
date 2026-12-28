#include "core/bpe_internal.h"

static int32_t match_special_token(const SilBpe* bpe, const uint8_t* text, size_t rem, size_t* out_len) {
    for (int32_t i = 0; i < bpe->num_specials; i++) {
        int32_t id = bpe->special_ids[i];
        int32_t sl = bpe->raw_tok_lens[id];
        if ((size_t)sl <= rem && memcmp(text, bpe->raw_tok_bytes[id], (size_t)sl) == 0) {
            *out_len = (size_t)sl;
            return id;
        }
    }
    return -1;
}

static int is_ascii_alpha(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
static int is_ascii_digit(uint8_t c) {
    return (c >= '0' && c <= '9');
}
static int is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}
static int is_letter_at(const uint8_t* s, size_t rem, int* step) {
    if (is_ascii_alpha(s[0])) { *step = 1; return 1; }
    if (s[0] >= 0xC0u) {
        uint32_t cp = 0;
        *step = bpe_decode_utf8_cp(s, (int32_t)(rem > 4 ? 4 : rem), &cp);
        return 1;
    }
    *step = 1;
    return 0;
}

static size_t gpt2_next_pretoken(const uint8_t* text, size_t len, size_t pos) {
    size_t rem = len - pos;
    /* Contractions: 's 't 're 've 'm 'll 'd */
    if (text[pos] == '\'' && rem >= 2) {
        uint8_t c1 = (uint8_t)tolower(text[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (rem >= 3) {
            uint8_t c2 = (uint8_t)tolower(text[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }
    /* Optional single space + letters */
    int step = 1;
    if (text[pos] == ' ' && pos + 1 < len && is_letter_at(text + pos + 1, len - pos - 1, &step)) {
        size_t p = pos + 1 + (size_t)step;
        while (p < len && (p - pos) < 256 && is_letter_at(text + p, len - p, &step)) p += (size_t)step;
        return p - pos;
    }
    if (is_letter_at(text + pos, rem, &step)) {
        size_t p = pos + (size_t)step;
        while (p < len && (p - pos) < 256 && is_letter_at(text + p, len - p, &step)) p += (size_t)step;
        return p - pos;
    }
    /* Digits (optional space + 1..3 digits to suit both GPT-2 & Llama3 splits) */
    if (text[pos] == ' ' && pos + 1 < len && is_ascii_digit(text[pos + 1])) {
        size_t p = pos + 1;
        int cnt = 0;
        while (p < len && is_ascii_digit(text[p]) && cnt < 3) { p++; cnt++; }
        return p - pos;
    }
    if (is_ascii_digit(text[pos])) {
        size_t p = pos;
        int cnt = 0;
        while (p < len && is_ascii_digit(text[p]) && cnt < 3) { p++; cnt++; }
        return p - pos;
    }
    /* Optional space + punctuation */
    if (text[pos] == ' ' && pos + 1 < len && !is_ws(text[pos + 1]) && !is_letter_at(text + pos + 1, len - pos - 1, &step) && !is_ascii_digit(text[pos + 1])) {
        size_t p = pos + 2;
        while (p < len && (p - pos) < 128 && !is_ws(text[p]) && !is_letter_at(text + p, len - p, &step) && !is_ascii_digit(text[p])) p++;
        return p - pos;
    }
    if (!is_ws(text[pos])) {
        size_t p = pos + 1;
        while (p < len && (p - pos) < 128 && !is_ws(text[p]) && !is_letter_at(text + p, len - p, &step) && !is_ascii_digit(text[p])) p++;
        return p - pos;
    }
    /* Newlines or trailing whitespace run */
    if (text[pos] == '\r' || text[pos] == '\n') {
        size_t p = pos;
        while (p < len && (text[p] == '\r' || text[p] == '\n') && (p - pos) < 64) p++;
        return p - pos;
    }
    size_t p = pos;
    while (p < len && (text[p] == ' ' || text[p] == '\t') && (p - pos) < 64) p++;
    if (p > pos + 1 && p < len && text[p] != '\n' && text[p] != '\r' && !is_ws(text[p])) p--;
    return p - pos;
}

static int32_t encode_gpt2(const SilBpe* bpe, const uint8_t* utext, size_t text_len, int32_t* out_ids, int32_t max_ids) {
    int32_t total = 0;
    size_t pos = 0;
    uint32_t ids[512];
    uint8_t merged_buf[2048];
    while (pos < text_len && total < max_ids) {
        size_t sl = 0;
        int32_t sid = match_special_token(bpe, utext + pos, text_len - pos, &sl);
        if (sid >= 0) {
            out_ids[total++] = sid;
            pos += sl;
            continue;
        }
        size_t plen = gpt2_next_pretoken(utext, text_len, pos);
        int32_t len = (plen > 512) ? 512 : (int32_t)plen;
        int32_t k = 0;
        for (int32_t i = 0; i < len; i++) {
            int32_t bid = bpe->byte_to_id[utext[pos + i]];
            if (bid >= 0) ids[k++] = (uint32_t)bid;
        }
        len = k;
        while (len >= 2) {
            int32_t best_rank = 0x7FFFFFFF;
            int32_t best_pos = -1;
            for (int32_t i = 0; i < len - 1; i++) {
                int32_t rk = bpe_lookup_pair32(bpe, ids[i], ids[i + 1]);
                if (rk >= 0 && rk < best_rank) {
                    best_rank = rk;
                    best_pos = i;
                }
            }
            if (best_pos < 0) break;
            uint32_t lid = ids[best_pos];
            uint32_t rid = ids[best_pos + 1];
            int32_t ll = bpe->raw_tok_lens[lid];
            int32_t rl = bpe->raw_tok_lens[rid];
            if ((size_t)(ll + rl) > sizeof(merged_buf)) break;
            memcpy(merged_buf, bpe->raw_tok_bytes[lid], (size_t)ll);
            memcpy(merged_buf + ll, bpe->raw_tok_bytes[rid], (size_t)rl);
            int32_t mid = bpe_lookup_str(bpe, merged_buf, ll + rl);
            if (mid < 0) break;
            ids[best_pos] = (uint32_t)mid;
            for (int32_t i = best_pos + 1; i < len - 1; i++) ids[i] = ids[i + 1];
            len--;
        }
        for (int32_t i = 0; i < len && total < max_ids; i++) out_ids[total++] = (int32_t)ids[i];
        pos += (size_t)plen;
    }
    return total;
}

typedef struct {
    float   score;
    int32_t pos;
    int32_t lid;
    int32_t rid;
    int32_t mid;
} SpmHeapItem;

static int spm_heap_higher(const SpmHeapItem* a, const SpmHeapItem* b) {
    return (a->score > b->score) || (a->score == b->score && a->pos < b->pos);
}

static void spm_heap_push(SpmHeapItem** heap, size_t* size, size_t* cap, SpmHeapItem item) {
    if (*size == *cap) {
        size_t new_cap = (*cap == 0) ? 256u : (*cap * 2u);
        SpmHeapItem* nh = (SpmHeapItem*)realloc(*heap, new_cap * sizeof(SpmHeapItem));
        if (!nh) return;
        *heap = nh;
        *cap = new_cap;
    }
    size_t i = (*size)++;
    SpmHeapItem* h = *heap;
    while (i > 0) {
        size_t p = (i - 1u) >> 1;
        if (!spm_heap_higher(&item, &h[p])) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = item;
}

static SpmHeapItem spm_heap_pop(SpmHeapItem* h, size_t* size) {
    SpmHeapItem top = h[0];
    size_t n = --(*size);
    if (n > 0) {
        SpmHeapItem last = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = i * 2u + 1u;
            if (l >= n) break;
            size_t r = l + 1u;
            size_t best = (r < n && spm_heap_higher(&h[r], &h[l])) ? r : l;
            if (!spm_heap_higher(&h[best], &last)) break;
            h[i] = h[best];
            i = best;
        }
        h[i] = last;
    }
    return top;
}

static void spm_try_push_pair(const SilBpe* bpe, const int32_t* ids, int32_t left, int32_t right,
                              uint8_t* mbuf, size_t mbuf_sz,
                              SpmHeapItem** heap, size_t* hsz, size_t* hcap) {
    if (left < 0 || right < 0) return;
    int32_t lid = ids[left], rid = ids[right];
    int32_t ll = bpe->raw_tok_lens[lid];
    int32_t rl = bpe->raw_tok_lens[rid];
    if (ll <= 0 || rl <= 0 || (size_t)(ll + rl) > mbuf_sz) return;
    memcpy(mbuf, bpe->raw_tok_bytes[lid], (size_t)ll);
    memcpy(mbuf + ll, bpe->raw_tok_bytes[rid], (size_t)rl);
    int32_t mid = bpe_lookup_str(bpe, mbuf, ll + rl);
    if (mid >= 0) {
        SpmHeapItem it;
        it.score = bpe->scores[mid];
        it.pos = left;
        it.lid = lid;
        it.rid = rid;
        it.mid = mid;
        spm_heap_push(heap, hsz, hcap, it);
    }
}

static int32_t spm_encode_span(const SilBpe* bpe, const uint8_t* span, size_t slen, int prepend_space,
                               int32_t* out_ids, int32_t max_ids) {
    if (slen == 0 || max_ids <= 0) return 0;
    size_t norm_cap = slen * 3u + 8u;
    uint8_t* norm = (uint8_t*)malloc(norm_cap);
    size_t nlen = 0;
    if (prepend_space) {
        norm[nlen++] = 0xE2u; norm[nlen++] = 0x96u; norm[nlen++] = 0x81u;
    }
    for (size_t i = 0; i < slen; i++) {
        if (span[i] == ' ') {
            norm[nlen++] = 0xE2u; norm[nlen++] = 0x96u; norm[nlen++] = 0x81u;
        } else {
            norm[nlen++] = span[i];
        }
    }

    int32_t* ids = (int32_t*)malloc((nlen + 4u) * sizeof(int32_t));
    int32_t len = 0;
    for (size_t i = 0; i < nlen; ) {
        uint32_t cp = 0;
        int step = bpe_decode_utf8_cp(norm + i, (int32_t)(nlen - i), &cp);
        int32_t id = bpe_lookup_str(bpe, norm + i, (int32_t)step);
        if (id >= 0) {
            ids[len++] = id;
        } else {
            for (int s = 0; s < step; s++) {
                int32_t bid = bpe->byte_to_id[norm[i + (size_t)s]];
                if (bid >= 0) ids[len++] = bid;
            }
        }
        i += (size_t)step;
    }
    free(norm);
    if (len <= 0) { free(ids); return 0; }

    int32_t* prev = (int32_t*)malloc((size_t)len * sizeof(int32_t));
    int32_t* next = (int32_t*)malloc((size_t)len * sizeof(int32_t));
    uint8_t* alive = (uint8_t*)malloc((size_t)len);
    for (int32_t i = 0; i < len; i++) {
        prev[i] = i - 1;
        next[i] = (i + 1 < len) ? (i + 1) : -1;
        alive[i] = 1;
    }

    if (len >= 2) {
        uint8_t mbuf[2048];
        SpmHeapItem* heap = NULL;
        size_t hsz = 0, hcap = 0;
        for (int32_t i = 0; i < len - 1; i++) {
            spm_try_push_pair(bpe, ids, i, i + 1, mbuf, sizeof(mbuf), &heap, &hsz, &hcap);
        }
        while (hsz > 0) {
            SpmHeapItem e = spm_heap_pop(heap, &hsz);
            int32_t pos = e.pos;
            if (!alive[pos]) continue;
            int32_t r = next[pos];
            if (r < 0 || !alive[r]) continue;
            if (ids[pos] != e.lid || ids[r] != e.rid) continue;

            ids[pos] = e.mid;
            alive[r] = 0;
            int32_t nr = next[r];
            next[pos] = nr;
            if (nr >= 0) prev[nr] = pos;

            spm_try_push_pair(bpe, ids, prev[pos], pos, mbuf, sizeof(mbuf), &heap, &hsz, &hcap);
            spm_try_push_pair(bpe, ids, pos, next[pos], mbuf, sizeof(mbuf), &heap, &hsz, &hcap);
        }
        free(heap);
    }

    int32_t written = 0;
    for (int32_t i = 0; i >= 0 && written < max_ids; i = next[i]) {
        out_ids[written++] = ids[i];
    }
    free(alive);
    free(next);
    free(prev);
    free(ids);
    return written;
}

static int32_t encode_spm(const SilBpe* bpe, const uint8_t* utext, size_t text_len, int32_t* out_ids, int32_t max_ids) {
    int32_t total = 0;
    size_t pos = 0;
    size_t span_start = 0;
    int prepend_space = 1;
    while (pos < text_len && total < max_ids) {
        size_t sl = 0;
        int32_t sid = match_special_token(bpe, utext + pos, text_len - pos, &sl);
        if (sid >= 0) {
            if (pos > span_start) {
                total += spm_encode_span(bpe, utext + span_start, pos - span_start, prepend_space,
                                         out_ids + total, max_ids - total);
            }
            if (total < max_ids) out_ids[total++] = sid;
            pos += sl;
            span_start = pos;
            prepend_space = 0;
            continue;
        }
        pos++;
    }
    if (pos > span_start && total < max_ids) {
        total += spm_encode_span(bpe, utext + span_start, pos - span_start, prepend_space,
                                 out_ids + total, max_ids - total);
    }
    return total;
}

int32_t bpe_encode(const SilBpe* bpe, const char* text, size_t text_len, int32_t* out_ids, int32_t max_ids) {
    if (!bpe || !text || max_ids <= 0) return 0;
    const uint8_t* utext = (const uint8_t*)text;
    if (bpe->mode == BPE_MODE_GPT2) return encode_gpt2(bpe, utext, text_len, out_ids, max_ids);
    if (bpe->mode == BPE_MODE_SPM)  return encode_spm(bpe, utext, text_len, out_ids, max_ids);

    int32_t total = 0;
    size_t pos = 0;
    uint16_t buf[64];
    while (pos < text_len && total < max_ids) {
        int is_eos = 0;
        size_t slen = bpe_next_segment(utext, text_len, pos, &is_eos);
        if (is_eos) {
            out_ids[total++] = BPE_EOS_ID;
            pos += slen;
            continue;
        }
        int32_t len = (int32_t)slen;
        if (len > 64) len = 64;
        for (int32_t i = 0; i < len; i++) buf[i] = (uint16_t)(1 + utext[pos + i]);
        while (len >= 2) {
            int32_t best_id = 0x7FFFFFFF;
            int32_t best_pos = -1;
            for (int32_t i = 0; i < len - 1; i++) {
                int32_t mid = bpe_lookup_merge(bpe, buf[i], buf[i + 1]);
                if (mid >= 0 && mid < best_id) {
                    best_id = mid;
                    best_pos = i;
                }
            }
            if (best_pos < 0) break;
            buf[best_pos] = (uint16_t)best_id;
            for (int32_t i = best_pos + 1; i < len - 1; i++) buf[i] = buf[i + 1];
            len--;
        }
        for (int32_t i = 0; i < len && total < max_ids; i++) out_ids[total++] = buf[i];
        pos += slen;
    }
    return total;
}

int32_t* bpe_encode_file(const SilBpe* bpe, const char* path, size_t max_bytes, size_t* out_count) {
    if (out_count) *out_count = 0;
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;

    const size_t CHUNK = 64u * 1024u * 1024u;
    char* buf = (char*)malloc(CHUNK + 1u);
    int32_t* tmp_ids = (int32_t*)malloc((CHUNK + 64u) * sizeof(int32_t));
    if (!buf || !tmp_ids) {
        free(buf); free(tmp_ids); fclose(f); return NULL;
    }

    size_t ids_cap = (max_bytes > 0 && max_bytes < CHUNK) ? (max_bytes + 64u) : (32u * 1024u * 1024u);
    size_t ids_cnt = 0;
    int32_t* ids = (int32_t*)malloc(ids_cap * sizeof(int32_t));
    if (!ids) {
        free(buf); free(tmp_ids); fclose(f); return NULL;
    }

    size_t bytes_left = max_bytes; /* 0 = unlimited */
    size_t carry = 0;
    for (;;) {
        size_t want = CHUNK - carry;
        if (max_bytes > 0 && want > bytes_left) want = bytes_left;
        size_t nr = (want > 0) ? fread(buf + carry, 1, want, f) : 0;
        if (max_bytes > 0) bytes_left -= nr;
        size_t avail = carry + nr;
        if (avail == 0) break;

        int eof = (nr == 0) || (max_bytes > 0 && bytes_left == 0);
        size_t proc = avail;
        if (!eof) {
            /* Split cleanly on newline so tokens/EOT markers are never torn across chunks */
            size_t nl = avail;
            while (nl > 0 && buf[nl - 1] != '\n') nl--;
            if (nl > 0) proc = nl;
        }
        int32_t nt = bpe_encode(bpe, buf, proc, tmp_ids, (int32_t)(CHUNK + 64u));
        if (nt > 0) {
            size_t need = ids_cnt + (size_t)nt;
            if (need > ids_cap) {
                size_t ncap = ids_cap;
                while (ncap < need) {
                    size_t add = (ncap < (256u * 1024u * 1024u)) ? ncap : (128u * 1024u * 1024u);
                    ncap += add;
                }
                int32_t* ni = (int32_t*)realloc(ids, ncap * sizeof(int32_t));
                if (!ni) {
                    fprintf(stderr, "[BPE] OOM growing token buffer to %zu tokens\n", ncap);
                    free(ids); free(tmp_ids); free(buf); fclose(f);
                    return NULL;
                }
                ids = ni;
                ids_cap = ncap;
            }
            memcpy(ids + ids_cnt, tmp_ids, (size_t)nt * sizeof(int32_t));
            ids_cnt += (size_t)nt;
        }
        carry = avail - proc;
        if (carry > 0) memmove(buf, buf + proc, carry);
        if (eof) break;
    }

    fclose(f);
    free(tmp_ids);
    free(buf);
    if (out_count) *out_count = ids_cnt;
    return ids;
}

const char* bpe_decode_token(const SilBpe* bpe, int32_t id, int32_t* out_len) {
    if (!bpe || id < 0 || id >= bpe->vocab_size) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = bpe->tok_lens[id];
    return (const char*)bpe->tok_bytes[id];
}
