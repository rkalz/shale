#include "runtime/rag_internal.h"

static int rag_eq_ci_literal(const char* s, size_t len, const char* lit) {
    size_t l = strlen(lit);
    if (len != l) return 0;
    for (size_t i = 0; i < l; i++) {
        unsigned char a = (unsigned char)s[i];
        unsigned char b = (unsigned char)lit[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a + ('a' - 'A'));
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b + ('a' - 'A'));
        if (a != b) return 0;
    }
    return 1;
}

int rag_extract_title_span(const char* doc, size_t dlen, const char** out_ptr, size_t* out_len) {
    *out_ptr = NULL;
    *out_len = 0u;
    if (!doc || dlen <= 4u || doc[0] != '[') return 0;
    size_t lim = (dlen < 180u) ? dlen : 180u;
    size_t close_pos = 0u;
    for (size_t i = 1u; i < lim; i++) {
        if (doc[i] == '\n') return 0;
        if (doc[i] == ']') { close_pos = i; break; }
    }
    if (close_pos <= 2u) return 0;
    const char* inner = doc + 1u;
    size_t ilen = close_pos - 1u;

    size_t sep = ilen;
    for (size_t i = 0u; i < ilen; i++) {
        if (inner[i] == '|') { sep = i; break; }
    }
    if (sep == ilen) {
        for (size_t i = 0u; i < ilen; i++) {
            if (inner[i] == ':') { sep = i; break; }
        }
    }
    if (sep == ilen) return 0;

    /* Skip generic pack prefix check is implicit because we only return text AFTER '|' or ':' */
    const char* tp = inner + sep + 1u;
    size_t tl = ilen - sep - 1u;
    while (tl > 0u && (*tp == ' ' || *tp == '\t')) { tp++; tl--; }
    while (tl > 0u && (tp[tl - 1u] == ' ' || tp[tl - 1u] == '\t')) tl--;
    if (tl < 2u || tl > 150u) return 0;
    /* Reject prose headers that merely repeat the opening sentence of the passage body */
    if (tl >= 40u) {
        const char* bp = doc + close_pos + 1u;
        size_t blen = dlen - (close_pos + 1u);
        while (blen > 0u && (*bp == ' ' || *bp == '\t' || *bp == '\n' || *bp == '\r')) {
            bp++;
            blen--;
        }
        if (blen >= 32u && memcmp(tp, bp, 32u) == 0) {
            return 0;
        }
    }
    /* Guard against empty/generic title suffixes */
    if (rag_eq_ci_literal(tp, tl, "Wiki") ||
        rag_eq_ci_literal(tp, tl, "Wiki2026") ||
        rag_eq_ci_literal(tp, tl, "Retro-SDK") ||
        rag_eq_ci_literal(tp, tl, "Python Stdlib")) {
        return 0;
    }
    *out_ptr = tp;
    *out_len = tl;
    return 1;
}

void rag_split_title_section(const char* tptr, size_t tlen,
                             const char** prim_ptr, size_t* prim_len,
                             const char** sec_ptr, size_t* sec_len) {
    *prim_ptr = tptr;
    *prim_len = tlen;
    *sec_ptr = NULL;
    *sec_len = 0u;
    if (!tptr || tlen == 0u) return;

    size_t sep_pos = tlen;
    size_t sep_w = 0u;
    for (size_t i = 0u; i < tlen; i++) {
        if (i + 3u <= tlen &&
            (unsigned char)tptr[i] == 0xE2u &&
            (unsigned char)tptr[i + 1u] == 0x80u &&
            (unsigned char)tptr[i + 2u] == 0x94u) {
            sep_pos = i;
            sep_w = 3u;
            break;
        }
        if (i + 4u <= tlen && memcmp(tptr + i, " -- ", 4u) == 0) {
            sep_pos = i;
            sep_w = 4u;
            break;
        }
    }
    if (sep_w == 0u) return;

    size_t pl = sep_pos;
    while (pl > 0u && (tptr[pl - 1u] == ' ' || tptr[pl - 1u] == '\t')) pl--;
    if (pl == 0u) return;

    const char* sp = tptr + sep_pos + sep_w;
    size_t sl = tlen - (sep_pos + sep_w);
    while (sl > 0u && (*sp == ' ' || *sp == '\t')) { sp++; sl--; }
    while (sl > 0u && (sp[sl - 1u] == ' ' || sp[sl - 1u] == '\t')) sl--;

    *prim_ptr = tptr;
    *prim_len = pl;
    if (sl > 0u) {
        *sec_ptr = sp;
        *sec_len = sl;
    }
}


static void rag_trim_span(char* s) {
    size_t len = strlen(s);
    while (len > 0u && (s[len - 1u] == ' ' || s[len - 1u] == '\t' || s[len - 1u] == '\r' ||
                        s[len - 1u] == '\n' || s[len - 1u] == '?' || s[len - 1u] == '.' ||
                        s[len - 1u] == '!' || s[len - 1u] == ',' || s[len - 1u] == ':' ||
                        s[len - 1u] == ';')) {
        s[--len] = '\0';
    }
    size_t start = 0u;
    while (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n') start++;
    if (start > 0u) memmove(s, s + start, len - start + 1u);
}

static int rag_eq_ci_prefix(const char* s, size_t slen, const char* lit, size_t llen) {
    if (slen <= llen) return 0;
    for (size_t i = 0u; i < llen; i++) {
        unsigned char a = (unsigned char)s[i];
        unsigned char b = (unsigned char)lit[i];
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a + ('a' - 'A'));
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b + ('a' - 'A'));
        if (a != b) return 0;
    }
    return 1;
}

static int rag_eq_ci_str(const char* a, const char* b) {
    size_t i = 0u;
    while (a[i] && b[i]) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
        if (ca != cb) return 0;
        i++;
    }
    return (a[i] == '\0' && b[i] == '\0') ? 1 : 0;
}

static void rag_strip_prefix(char* s, const char* const* prefs, size_t n_prefs) {
    int changed = 1;
    while (changed) {
        changed = 0;
        rag_trim_span(s);
        size_t sl = strlen(s);
        for (size_t i = 0u; i < n_prefs; i++) {
            size_t pl = strlen(prefs[i]);
            if (rag_eq_ci_prefix(s, sl, prefs[i], pl)) {
                memmove(s, s + pl, sl - pl + 1u);
                changed = 1;
                break;
            }
        }
    }
    rag_trim_span(s);
}

static int rag_count_words(const char* s) {
    int cnt = 0;
    int in_w = 0;
    for (size_t i = 0u; s[i]; i++) {
        int is_sp = (s[i] == ' ' || s[i] == '\t');
        if (!is_sp && !in_w) { cnt++; in_w = 1; }
        else if (is_sp) in_w = 0;
    }
    return cnt;
}

static const char* rag_word_ptr(const char* s, int word_idx) {
    int cnt = 0;
    int in_w = 0;
    for (size_t i = 0u; s[i]; i++) {
        int is_sp = (s[i] == ' ' || s[i] == '\t');
        if (!is_sp && !in_w) {
            if (cnt == word_idx) return s + i;
            cnt++;
            in_w = 1;
        } else if (is_sp) {
            in_w = 0;
        }
    }
    return NULL;
}

int rag_split_comparison(const char* query, char* qa, size_t qa_cap, char* qb, size_t qb_cap) {
    char orig[512];
    char low[512];
    size_t qlen = strlen(query);
    if (qlen >= sizeof(low)) qlen = sizeof(low) - 1u;
    for (size_t i = 0u; i < qlen; i++) {
        unsigned char c = (unsigned char)query[i];
        orig[i] = (char)c;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
        low[i] = (char)c;
    }
    orig[qlen] = '\0';
    low[qlen] = '\0';
    rag_trim_span(orig);
    rag_trim_span(low);

    char left[256] = {0};
    char right[256] = {0};
    int matched = 0;

    static const char* const VS_SEPS[] = { " versus ", " vs. ", " vs " };
    for (size_t i = 0u; i < sizeof(VS_SEPS) / sizeof(VS_SEPS[0]); i++) {
        const char* p = strstr(low, VS_SEPS[i]);
        if (p) {
            size_t ll = (size_t)(p - low);
            if (ll >= sizeof(left)) ll = sizeof(left) - 1u;
            memcpy(left, orig, ll);
            left[ll] = '\0';
            size_t roff = (size_t)(p - low) + strlen(VS_SEPS[i]);
            snprintf(right, sizeof(right), "%s", orig + roff);
            matched = 1;
            break;
        }
    }
    if (!matched) {
        const char* bp = strstr(low, " between ");
        if (bp) {
            const char* a0 = bp + strlen(" between ");
            const char* ap = strstr(a0, " and ");
            if (ap && ap > a0) {
                size_t aoff = (size_t)(a0 - low);
                size_t ll = (size_t)(ap - a0);
                if (ll >= sizeof(left)) ll = sizeof(left) - 1u;
                memcpy(left, orig + aoff, ll);
                left[ll] = '\0';
                size_t roff = (size_t)(ap - low) + strlen(" and ");
                snprintf(right, sizeof(right), "%s", orig + roff);
                matched = 1;
            }
        }
    }
    if (!matched) {
        const char* cp = strstr(low, "compare ");
        if (cp) {
            const char* a0 = cp + strlen("compare ");
            const char* ap = strstr(a0, " and ");
            size_t slen = 5u;
            if (!ap) { ap = strstr(a0, " with "); slen = 6u; }
            if (!ap) { ap = strstr(a0, " to "); slen = 4u; }
            if (ap && ap > a0) {
                size_t aoff = (size_t)(a0 - low);
                size_t ll = (size_t)(ap - a0);
                if (ll >= sizeof(left)) ll = sizeof(left) - 1u;
                memcpy(left, orig + aoff, ll);
                left[ll] = '\0';
                size_t roff = (size_t)(ap - low) + slen;
                snprintf(right, sizeof(right), "%s", orig + roff);
                matched = 1;
            }
        }
    }
    if (!matched) return 0;

    static const char* const PREAMBLES[] = {
        "what are the main differences between ",
        "what are the differences between ",
        "what is the difference between ",
        "differences between ",
        "difference between ",
        "what is the ",
        "what are ",
        "what is ",
        "explain the ",
        "explain ",
        "describe the ",
        "describe ",
        "compare ",
        "versus ",
        "the ",
        "a ",
        "an "
    };
    static const char* const ARTICLES[] = { "the ", "a ", "an " };
    rag_strip_prefix(left, PREAMBLES, sizeof(PREAMBLES) / sizeof(PREAMBLES[0]));
    rag_strip_prefix(right, ARTICLES, sizeof(ARTICLES) / sizeof(ARTICLES[0]));
    if (!left[0] || !right[0] || rag_eq_ci_str(left, right)) return 0;

    /* Shared trailing context propagation (e.g., "x86" + "ARM microarchitectures",
     * "type 1" + "type 2 diabetes") */
    int nw_l = rag_count_words(left);
    int nw_r = rag_count_words(right);
    if (nw_l >= 1 && nw_l <= 3 && nw_r > nw_l && nw_r <= nw_l + 3) {
        const char* tail = rag_word_ptr(right, nw_l);
        if (tail && tail[0]) {
            snprintf(qa, qa_cap, "%s %s", left, tail);
        } else {
            snprintf(qa, qa_cap, "%s", left);
        }
    } else {
        snprintf(qa, qa_cap, "%s", left);
    }
    snprintf(qb, qb_cap, "%s", right);
    rag_trim_span(qa);
    rag_trim_span(qb);
    return (qa[0] && qb[0] && !rag_eq_ci_str(qa, qb)) ? 1 : 0;
}

static int rag_has_noninitial_cap(const char* q) {
    int word_idx = 0;
    int in_word = 0;
    for (size_t i = 0u; q[i]; i++) {
        unsigned char c = (unsigned char)q[i];
        int is_alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (is_alnum) {
            if (!in_word) {
                if (word_idx > 0 && c >= 'A' && c <= 'Z') return 1;
                in_word = 1;
            }
        } else {
            if (in_word) { word_idx++; in_word = 0; }
            if (c == '.' || c == '?' || c == '!' || c == '\n') word_idx = 0;
        }
    }
    return 0;
}

int sil_rag_should_skip_query(const char* q) {
    if (!q) return 1;
    while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') q++;
    if (!*q) return 1;
    char low[256];
    size_t len = 0u;
    while (q[len] && len + 1u < sizeof(low)) {
        unsigned char c = (unsigned char)q[len];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
        low[len++] = (char)c;
    }
    while (len > 0u && (low[len - 1u] == ' ' || low[len - 1u] == '\t' ||
                        low[len - 1u] == '\r' || low[len - 1u] == '\n' ||
                        low[len - 1u] == '?' || low[len - 1u] == '!' || low[len - 1u] == '.')) {
        len--;
    }
    low[len] = '\0';

    static const char* const GREETINGS[] = {
        "hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "bye",
        "good morning", "good night"
    };
    for (size_t i = 0u; i < sizeof(GREETINGS) / sizeof(GREETINGS[0]); i++) {
        if (strcmp(low, GREETINGS[i]) == 0) return 1;
    }
    if (strcmp(low, "who are you") == 0 || strcmp(low, "what are you") == 0 ||
        strstr(low, "our chat") || strstr(low, "this chat") ||
        strstr(low, "our conversation") || strstr(low, "this conversation")) {
        return 1;
    }
    static const char* const CREATIVE_VERBS[] = {
        "write ", "compose ", "draft ", "make up ", "tell me a "
    };
    static const char* const CREATIVE_FORMS[] = {
        "poem", "haiku", "sonnet", "limerick", "story", "song", "lyrics", "joke", "riddle"
    };
    int has_verb = 0;
    for (size_t i = 0u; i < sizeof(CREATIVE_VERBS) / sizeof(CREATIVE_VERBS[0]); i++) {
        if (strncmp(low, CREATIVE_VERBS[i], strlen(CREATIVE_VERBS[i])) == 0) { has_verb = 1; break; }
    }
    if (has_verb && !rag_has_noninitial_cap(q)) {
        for (size_t i = 0u; i < sizeof(CREATIVE_FORMS) / sizeof(CREATIVE_FORMS[0]); i++) {
            if (strstr(low, CREATIVE_FORMS[i]) != NULL) return 1;
        }
    }
    return 0;
}

