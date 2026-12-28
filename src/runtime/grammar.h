#ifndef SIL_GRAMMAR_H
#define SIL_GRAMMAR_H

#include "core/bpe.h"

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SIL_GRAMMAR_NONE           = 0,
    SIL_GRAMMAR_JSON           = 1,
    SIL_GRAMMAR_SEARCH_REPLACE = 2
} SilGrammarMode;

#define SIL_GRAMMAR_MAX_DEPTH 32

typedef enum {
    SIL_JS_EXPECT_OBJ = 0,
    SIL_JS_EXPECT_VAL,
    SIL_JS_OBJ_KEY_OR_END,
    SIL_JS_OBJ_KEY_ONLY,
    SIL_JS_OBJ_COLON,
    SIL_JS_OBJ_COMMA_OR_END,
    SIL_JS_ARR_VAL_OR_END,
    SIL_JS_ARR_COMMA_OR_END,
    SIL_JS_STR,
    SIL_JS_STR_ESC,
    SIL_JS_STR_UHEX,
    SIL_JS_NUM_SIGN,
    SIL_JS_NUM_ZERO,
    SIL_JS_NUM_INT,
    SIL_JS_NUM_DOT,
    SIL_JS_NUM_FRAC,
    SIL_JS_NUM_EXP_SIGN,
    SIL_JS_NUM_EXP_REQ,
    SIL_JS_NUM_EXP,
    SIL_JS_LIT_TRUE,
    SIL_JS_LIT_FALSE,
    SIL_JS_LIT_NULL,
    SIL_JS_DONE
} SilJsonState;

typedef enum {
    SIL_SR_START = 0,
    SIL_SR_THINK_OPEN,
    SIL_SR_THINK_BODY,
    SIL_SR_THINK_NL,
    SIL_SR_FILE_HDR,
    SIL_SR_PATH,
    SIL_SR_SEARCH_HDR,
    SIL_SR_SEARCH_BODY,
    SIL_SR_REPLACE_BODY,
    SIL_SR_AFTER_BLOCK,
    SIL_SR_AFTER_NL
} SilSrState;

typedef struct {
    SilGrammarMode mode;
    uint8_t        state;
    uint8_t        sp;
    uint8_t        str_is_key;
    uint8_t        idx;
    uint8_t        at_bol;
    uint8_t        stack[SIL_GRAMMAR_MAX_DEPTH];
    uint16_t       blocks_done;
    uint32_t       body_len;
} SilGrammarState;

static inline SilGrammarMode sil_grammar_parse_mode(const char* name) {
    if (!name || !name[0]) return SIL_GRAMMAR_NONE;
    if (strcmp(name, "json") == 0 || strcmp(name, "json_object") == 0) return SIL_GRAMMAR_JSON;
    if (strcmp(name, "search_replace") == 0 || strcmp(name, "patch") == 0) return SIL_GRAMMAR_SEARCH_REPLACE;
    return SIL_GRAMMAR_NONE;
}

static inline void sil_grammar_init(SilGrammarState* g, SilGrammarMode mode) {
    memset(g, 0, sizeof(*g));
    g->mode = mode;
    if (mode == SIL_GRAMMAR_JSON) {
        g->state = (uint8_t)SIL_JS_EXPECT_OBJ;
    } else if (mode == SIL_GRAMMAR_SEARCH_REPLACE) {
        g->state = (uint8_t)SIL_SR_START;
        g->at_bol = 1u;
    }
}

static inline int sil_grammar_is_ws(unsigned char c) {
    return (c == ' ' || c == '\t' || c == '\r' || c == '\n');
}

static inline int sil_grammar_is_hex(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static inline int sil_grammar_is_path_ch(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '.' || c == '/' || c == '-';
}

static inline int sil_grammar_json_after_value(SilGrammarState* g) {
    if (g->sp == 0u) {
        g->state = (uint8_t)SIL_JS_DONE;
    } else if (g->stack[g->sp - 1u] == 0u) {
        g->state = (uint8_t)SIL_JS_OBJ_COMMA_OR_END;
    } else {
        g->state = (uint8_t)SIL_JS_ARR_COMMA_OR_END;
    }
    return 1;
}

static inline int sil_grammar_json_start_val(SilGrammarState* g, unsigned char c) {
    if (sil_grammar_is_ws(c)) return 1;
    if (c == '{') {
        if (g->sp >= SIL_GRAMMAR_MAX_DEPTH) return 0;
        g->stack[g->sp++] = 0u;
        g->state = (uint8_t)SIL_JS_OBJ_KEY_OR_END;
        return 1;
    }
    if (c == '[') {
        if (g->sp >= SIL_GRAMMAR_MAX_DEPTH) return 0;
        g->stack[g->sp++] = 1u;
        g->state = (uint8_t)SIL_JS_ARR_VAL_OR_END;
        return 1;
    }
    if (c == '"') {
        g->str_is_key = 0u;
        g->state = (uint8_t)SIL_JS_STR;
        return 1;
    }
    if (c == '-') { g->state = (uint8_t)SIL_JS_NUM_SIGN; return 1; }
    if (c == '0') { g->state = (uint8_t)SIL_JS_NUM_ZERO; return 1; }
    if (c >= '1' && c <= '9') { g->state = (uint8_t)SIL_JS_NUM_INT; return 1; }
    if (c == 't') { g->state = (uint8_t)SIL_JS_LIT_TRUE;  g->idx = 1u; return 1; }
    if (c == 'f') { g->state = (uint8_t)SIL_JS_LIT_FALSE; g->idx = 1u; return 1; }
    if (c == 'n') { g->state = (uint8_t)SIL_JS_LIT_NULL;  g->idx = 1u; return 1; }
    return 0;
}

static inline int sil_grammar_step_json(SilGrammarState* g, unsigned char c) {
    int tries;
    for (tries = 0; tries < 2; tries++) {
        switch ((SilJsonState)g->state) {
            case SIL_JS_EXPECT_OBJ:
                if (sil_grammar_is_ws(c)) return 1;
                if (c == '{') {
                    g->stack[g->sp++] = 0u;
                    g->state = (uint8_t)SIL_JS_OBJ_KEY_OR_END;
                    return 1;
                }
                return 0;
            case SIL_JS_EXPECT_VAL:
                return sil_grammar_json_start_val(g, c);
            case SIL_JS_OBJ_KEY_OR_END:
                if (sil_grammar_is_ws(c)) return 1;
                if (c == '}') {
                    if (g->sp == 0u || g->stack[g->sp - 1u] != 0u) return 0;
                    g->sp--;
                    return sil_grammar_json_after_value(g);
                }
                if (c == '"') { g->str_is_key = 1u; g->state = (uint8_t)SIL_JS_STR; return 1; }
                return 0;
            case SIL_JS_OBJ_KEY_ONLY:
                if (sil_grammar_is_ws(c)) return 1;
                if (c == '"') { g->str_is_key = 1u; g->state = (uint8_t)SIL_JS_STR; return 1; }
                return 0;
            case SIL_JS_OBJ_COLON:
                if (sil_grammar_is_ws(c)) return 1;
                if (c == ':') { g->state = (uint8_t)SIL_JS_EXPECT_VAL; return 1; }
                return 0;
            case SIL_JS_OBJ_COMMA_OR_END:
                if (sil_grammar_is_ws(c)) return 1;
                if (c == '}') {
                    if (g->sp == 0u || g->stack[g->sp - 1u] != 0u) return 0;
                    g->sp--;
                    return sil_grammar_json_after_value(g);
                }
                if (c == ',') { g->state = (uint8_t)SIL_JS_OBJ_KEY_ONLY; return 1; }
                return 0;
            case SIL_JS_ARR_VAL_OR_END:
                if (sil_grammar_is_ws(c)) return 1;
                if (c == ']') {
                    if (g->sp == 0u || g->stack[g->sp - 1u] != 1u) return 0;
                    g->sp--;
                    return sil_grammar_json_after_value(g);
                }
                return sil_grammar_json_start_val(g, c);
            case SIL_JS_ARR_COMMA_OR_END:
                if (sil_grammar_is_ws(c)) return 1;
                if (c == ']') {
                    if (g->sp == 0u || g->stack[g->sp - 1u] != 1u) return 0;
                    g->sp--;
                    return sil_grammar_json_after_value(g);
                }
                if (c == ',') { g->state = (uint8_t)SIL_JS_EXPECT_VAL; return 1; }
                return 0;
            case SIL_JS_STR:
                if (c == '"') {
                    if (g->str_is_key) { g->str_is_key = 0u; g->state = (uint8_t)SIL_JS_OBJ_COLON; }
                    else { (void)sil_grammar_json_after_value(g); }
                    return 1;
                }
                if (c == '\\') { g->state = (uint8_t)SIL_JS_STR_ESC; return 1; }
                if (c < 0x20u) return 0;
                return 1;
            case SIL_JS_STR_ESC:
                if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' ||
                    c == 'n' || c == 'r' || c == 't') {
                    g->state = (uint8_t)SIL_JS_STR;
                    return 1;
                }
                if (c == 'u') { g->state = (uint8_t)SIL_JS_STR_UHEX; g->idx = 0u; return 1; }
                return 0;
            case SIL_JS_STR_UHEX:
                if (!sil_grammar_is_hex(c)) return 0;
                g->idx++;
                if (g->idx >= 4u) { g->idx = 0u; g->state = (uint8_t)SIL_JS_STR; }
                return 1;
            case SIL_JS_NUM_SIGN:
                if (c == '0') { g->state = (uint8_t)SIL_JS_NUM_ZERO; return 1; }
                if (c >= '1' && c <= '9') { g->state = (uint8_t)SIL_JS_NUM_INT; return 1; }
                return 0;
            case SIL_JS_NUM_ZERO:
                if (c == '.') { g->state = (uint8_t)SIL_JS_NUM_DOT; return 1; }
                if (c == 'e' || c == 'E') { g->state = (uint8_t)SIL_JS_NUM_EXP_SIGN; return 1; }
                (void)sil_grammar_json_after_value(g);
                continue;
            case SIL_JS_NUM_INT:
                if (c >= '0' && c <= '9') return 1;
                if (c == '.') { g->state = (uint8_t)SIL_JS_NUM_DOT; return 1; }
                if (c == 'e' || c == 'E') { g->state = (uint8_t)SIL_JS_NUM_EXP_SIGN; return 1; }
                (void)sil_grammar_json_after_value(g);
                continue;
            case SIL_JS_NUM_DOT:
                if (c >= '0' && c <= '9') { g->state = (uint8_t)SIL_JS_NUM_FRAC; return 1; }
                return 0;
            case SIL_JS_NUM_FRAC:
                if (c >= '0' && c <= '9') return 1;
                if (c == 'e' || c == 'E') { g->state = (uint8_t)SIL_JS_NUM_EXP_SIGN; return 1; }
                (void)sil_grammar_json_after_value(g);
                continue;
            case SIL_JS_NUM_EXP_SIGN:
                if (c == '+' || c == '-') { g->state = (uint8_t)SIL_JS_NUM_EXP_REQ; return 1; }
                if (c >= '0' && c <= '9') { g->state = (uint8_t)SIL_JS_NUM_EXP; return 1; }
                return 0;
            case SIL_JS_NUM_EXP_REQ:
                if (c >= '0' && c <= '9') { g->state = (uint8_t)SIL_JS_NUM_EXP; return 1; }
                return 0;
            case SIL_JS_NUM_EXP:
                if (c >= '0' && c <= '9') return 1;
                (void)sil_grammar_json_after_value(g);
                continue;
            case SIL_JS_LIT_TRUE: {
                static const char lit[] = "true";
                if (c != (unsigned char)lit[g->idx]) return 0;
                g->idx++;
                if (lit[g->idx] == '\0') { g->idx = 0u; (void)sil_grammar_json_after_value(g); }
                return 1;
            }
            case SIL_JS_LIT_FALSE: {
                static const char lit[] = "false";
                if (c != (unsigned char)lit[g->idx]) return 0;
                g->idx++;
                if (lit[g->idx] == '\0') { g->idx = 0u; (void)sil_grammar_json_after_value(g); }
                return 1;
            }
            case SIL_JS_LIT_NULL: {
                static const char lit[] = "null";
                if (c != (unsigned char)lit[g->idx]) return 0;
                g->idx++;
                if (lit[g->idx] == '\0') { g->idx = 0u; (void)sil_grammar_json_after_value(g); }
                return 1;
            }
            case SIL_JS_DONE:
                return sil_grammar_is_ws(c);
            default:
                return 0;
        }
    }
    return 0;
}

static inline int sil_grammar_is_text_byte(unsigned char c) {
    return (c >= 0x20u && c != 0x7Fu) || c == '\n' || c == '\t';
}

static inline int sil_grammar_step_sr(SilGrammarState* g, unsigned char c) {
    static const char K_THINK_OPEN[]  = "<think>";
    static const char K_THINK_CLOSE[] = "</think>";
    static const char K_FILE_HDR[]    = "File: ";
    static const char K_SEARCH_HDR[]  = "<<<<<<< SEARCH\n";
    static const char K_EQ_LINE[]     = "=======\n";
    static const char K_REP_END[]     = ">>>>>>> REPLACE";

    switch ((SilSrState)g->state) {
        case SIL_SR_START:
            if (c == '<') { g->state = (uint8_t)SIL_SR_THINK_OPEN; g->idx = 1u; return 1; }
            if (c == 'F') { g->state = (uint8_t)SIL_SR_FILE_HDR;   g->idx = 1u; return 1; }
            return 0;
        case SIL_SR_THINK_OPEN:
            if (c != (unsigned char)K_THINK_OPEN[g->idx]) return 0;
            g->idx++;
            if (K_THINK_OPEN[g->idx] == '\0') { g->idx = 0u; g->state = (uint8_t)SIL_SR_THINK_BODY; }
            return 1;
        case SIL_SR_THINK_BODY:
            if (!sil_grammar_is_text_byte(c)) return 0;
            if (c == (unsigned char)K_THINK_CLOSE[g->idx]) {
                g->idx++;
                if (K_THINK_CLOSE[g->idx] == '\0') { g->idx = 0u; g->state = (uint8_t)SIL_SR_THINK_NL; }
            } else {
                g->idx = (c == '<') ? 1u : 0u;
            }
            return 1;
        case SIL_SR_THINK_NL:
            if (c != '\n') return 0;
            g->state = (uint8_t)SIL_SR_FILE_HDR;
            g->idx = 0u;
            return 1;
        case SIL_SR_FILE_HDR:
            if (c != (unsigned char)K_FILE_HDR[g->idx]) return 0;
            g->idx++;
            if (K_FILE_HDR[g->idx] == '\0') { g->idx = 0u; g->state = (uint8_t)SIL_SR_PATH; }
            return 1;
        case SIL_SR_PATH:
            if (c == '\n') {
                if (g->idx == 0u) return 0;
                g->idx = 0u;
                g->state = (uint8_t)SIL_SR_SEARCH_HDR;
                return 1;
            }
            if (!sil_grammar_is_path_ch(c) || g->idx >= 128u) return 0;
            g->idx++;
            return 1;
        case SIL_SR_SEARCH_HDR:
            if (c != (unsigned char)K_SEARCH_HDR[g->idx]) return 0;
            g->idx++;
            if (K_SEARCH_HDR[g->idx] == '\0') {
                g->idx = 0u;
                g->at_bol = 1u;
                g->body_len = 0u;
                g->state = (uint8_t)SIL_SR_SEARCH_BODY;
            }
            return 1;
        case SIL_SR_SEARCH_BODY:
            if (!sil_grammar_is_text_byte(c)) return 0;
            if (g->idx > 0u) {
                if (c == (unsigned char)K_EQ_LINE[g->idx]) {
                    g->idx++;
                    if (K_EQ_LINE[g->idx] == '\0') {
                        g->idx = 0u;
                        g->at_bol = 1u;
                        g->body_len = 0u;
                        g->state = (uint8_t)SIL_SR_REPLACE_BODY;
                    }
                    return 1;
                }
                g->body_len += (uint32_t)g->idx + 1u;
                g->idx = 0u;
                g->at_bol = (c == '\n') ? 1u : 0u;
                return 1;
            }
            if (g->at_bol && g->body_len > 0u && c == '=') {
                g->idx = 1u;
                g->at_bol = 0u;
                return 1;
            }
            g->body_len++;
            g->at_bol = (c == '\n') ? 1u : 0u;
            return 1;
        case SIL_SR_REPLACE_BODY:
            if (!sil_grammar_is_text_byte(c)) return 0;
            if (g->idx > 0u) {
                if (c == (unsigned char)K_REP_END[g->idx]) {
                    g->idx++;
                    if (K_REP_END[g->idx] == '\0') {
                        g->idx = 0u;
                        g->blocks_done++;
                        g->state = (uint8_t)SIL_SR_AFTER_BLOCK;
                    }
                    return 1;
                }
                g->body_len += (uint32_t)g->idx + 1u;
                g->idx = 0u;
                g->at_bol = (c == '\n') ? 1u : 0u;
                return 1;
            }
            if (g->at_bol && g->body_len > 0u && c == '>') {
                g->idx = 1u;
                g->at_bol = 0u;
                return 1;
            }
            g->body_len++;
            g->at_bol = (c == '\n') ? 1u : 0u;
            return 1;
        case SIL_SR_AFTER_BLOCK:
            if (c == '\n') { g->state = (uint8_t)SIL_SR_AFTER_NL; return 1; }
            return 0;
        case SIL_SR_AFTER_NL:
            if (c == '\n') return 1;
            if (c == 'F') { g->state = (uint8_t)SIL_SR_FILE_HDR; g->idx = 1u; return 1; }
            return 0;
        default:
            return 0;
    }
}

static inline int sil_grammar_step_byte(SilGrammarState* g, unsigned char c) {
    if (g->mode == SIL_GRAMMAR_NONE) return 1;
    if (g->mode == SIL_GRAMMAR_JSON) return sil_grammar_step_json(g, c);
    if (g->mode == SIL_GRAMMAR_SEARCH_REPLACE) return sil_grammar_step_sr(g, c);
    return 1;
}

static inline int sil_grammar_step_bytes(SilGrammarState* g, const char* s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!sil_grammar_step_byte(g, (unsigned char)s[i])) return 0;
    }
    return 1;
}

static inline int sil_grammar_can_stop(const SilGrammarState* g) {
    if (g->mode == SIL_GRAMMAR_NONE) return 1;
    if (g->mode == SIL_GRAMMAR_JSON) return (g->state == (uint8_t)SIL_JS_DONE);
    if (g->mode == SIL_GRAMMAR_SEARCH_REPLACE) {
        return (g->blocks_done >= 1u &&
                (g->state == (uint8_t)SIL_SR_AFTER_BLOCK || g->state == (uint8_t)SIL_SR_AFTER_NL));
    }
    return 1;
}

static inline int sil_grammar_accept_token(SilGrammarState* g, const SilBpe* bpe, int32_t tok_id) {
    if (!g || g->mode == SIL_GRAMMAR_NONE || !bpe) return 1;
    if (bpe_is_stop(bpe, tok_id)) return sil_grammar_can_stop(g);
    int32_t plen = 0;
    const char* p = bpe_decode_token(bpe, tok_id, &plen);
    if (!p || plen <= 0) return 0;
    return sil_grammar_step_bytes(g, p, (size_t)plen);
}

/* Zero-allocation logit mask: sets invalid token logits to -1e30f while ensuring
 * at least one token remains unmasked (fallback restores best original logit). */
static inline int sil_grammar_mask_logits(const SilGrammarState* g, const SilBpe* bpe,
                                          float* logits, int32_t V) {
    if (!g || g->mode == SIL_GRAMMAR_NONE || !bpe || !logits || V <= 0) return V;

    uint64_t allow_first[4] = { 0, 0, 0, 0 };
    for (int b = 0; b < 256; b++) {
        SilGrammarState tmp = *g;
        if (sil_grammar_step_byte(&tmp, (unsigned char)b)) {
            allow_first[b >> 6] |= (1ULL << (b & 63));
        }
    }
    int allow_stop = sil_grammar_can_stop(g);
    int valid_cnt = 0;
    int32_t best_id = 0;
    float best_val = logits[0];

    for (int32_t i = 0; i < V; i++) {
        if (logits[i] > best_val) { best_val = logits[i]; best_id = i; }
        int ok = 0;
        if (bpe_is_stop(bpe, i)) {
            ok = allow_stop;
        } else {
            int32_t plen = 0;
            const char* p = bpe_decode_token(bpe, i, &plen);
            if (p && plen > 0) {
                unsigned char b0 = (unsigned char)p[0];
                if ((allow_first[b0 >> 6] >> (b0 & 63)) & 1ULL) {
                    if (plen == 1) {
                        ok = 1;
                    } else {
                        SilGrammarState tmp = *g;
                        ok = sil_grammar_step_bytes(&tmp, p, (size_t)plen);
                    }
                }
            }
        }
        if (ok) {
            valid_cnt++;
        } else {
            logits[i] = -1e30f;
        }
    }
    if (valid_cnt == 0) {
        logits[best_id] = best_val;
        return 1;
    }
    return valid_cnt;
}

#ifdef __cplusplus
}
#endif

#endif
