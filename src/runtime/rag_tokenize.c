#include "runtime/rag_internal.h"

uint64_t rag_fnv1a(const char* s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int rag_is_stopword(const char* s, size_t len) {
    static const char* const SW[] = {
        "of", "in", "to", "on", "at", "by", "is", "as", "an", "or", "if", "it",
        "be", "do", "so", "no", "am", "me", "my", "we", "he", "up",
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "which", "who", "when", "where",
        "why", "how", "can", "into", "more", "also", "been", "they", "their", "about",
        "its", "you", "your", "does", "did", "will", "would", "could", "should", "than",
        "explain", "describe", "simple", "terms", "works", "work", "give", "tips",
        "write", "short", "paragraph", "difference", "between", "important", "tell",
        "define", "list", "example", "examples", "make", "makes", "help", "helps",
        "good", "best", "way", "ways", "using", "used", "people", "things", "called",
        "sentence", "sentences", "plain", "language", "words", "three", "two", "one",
        "briefly", "summary", "summarize", "meaning", "mean", "means"
    };
    if (len < 2) return !(len == 1u && s[0] >= '0' && s[0] <= '9');
    if (len > 10) return 0;
    for (size_t i = 0; i < sizeof(SW) / sizeof(SW[0]); i++) {
        if (strlen(SW[i]) == len && memcmp(s, SW[i], len) == 0) return 1;
    }
    return 0;
}

static int rag_is_query_stopword(const char* s, size_t len) {
    static const char* const QSW[] = {
        "differences", "versus", "vs", "compare", "comparing", "comparison",
        "come", "came", "out", "some", "many", "much", "most", "very",
        "really", "please", "actually", "exactly", "exact", "main", "major",
        "basic", "general", "around", "during", "became", "become", "there",
        "these", "those", "them", "then", "into", "onto", "upon", "such",
        "like", "just", "know", "need", "want", "question", "answer",
        "context", "based", "according", "regarding", "following", "provide",
        "brief", "quickly",
        "nice", "cool", "recommend", "recommended", "favorite",
        "phrase", "phrases", "idiom", "idioms", "proverb", "proverbs",
        "saying", "sayings", "expression", "expressions", "slang",
        "definition", "definitions", "term", "word"
    };
    if (rag_is_stopword(s, len)) return 1;
    if (len > 12) return 0;
    for (size_t i = 0; i < sizeof(QSW) / sizeof(QSW[0]); i++) {
        if (strlen(QSW[i]) == len && memcmp(s, QSW[i], len) == 0) return 1;
    }
    return 0;
}

int rag_cmp_key(const char* a, size_t alen, const char* b, size_t blen) {
    size_t ml = (alen < blen) ? alen : blen;
    if (ml > 0) {
        int c = memcmp(a, b, ml);
        if (c != 0) return c;
    }
    if (alen < blen) return -1;
    if (alen > blen) return 1;
    return 0;
}

static int rag_has_vowel(const char* s, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        char c = s[i];
        if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y') return 1;
    }
    return 0;
}

static size_t rag_collapse_double_cons(char* tok, size_t len) {
    if (len >= 4u && tok[len - 1u] == tok[len - 2u]) {
        char c = tok[len - 1u];
        int is_vowel = (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y');
        if (!is_vowel && c != 'l' && c != 's' && c != 'z') {
            len--;
        }
    }
    tok[len] = '\0';
    return len;
}

static size_t rag_stem_token(char* tok, size_t len) {
    if (len < 4u) return len;
    for (size_t i = 0u; i < len; i++) {
        if (tok[i] >= '0' && tok[i] <= '9') return len;
    }
    /* Plural pass */
    if (len >= 5u && tok[len - 3u] == 'i' && tok[len - 2u] == 'e' && tok[len - 1u] == 's') {
        tok[len - 3u] = 'y';
        len -= 2u;
    } else if (len >= 5u && tok[len - 2u] == 'e' && tok[len - 1u] == 's' &&
               (tok[len - 3u] == 's' || tok[len - 3u] == 'x' || tok[len - 3u] == 'z' ||
                (len >= 6u && tok[len - 3u] == 'h' && (tok[len - 4u] == 'c' || tok[len - 4u] == 's')))) {
        len -= 2u;
    } else if (tok[len - 1u] == 's' &&
               tok[len - 2u] != 's' && tok[len - 2u] != 'u' && tok[len - 2u] != 'i' &&
               tok[len - 2u] != 'o' && tok[len - 2u] != 'a') {
        len -= 1u;
    }
    /* Participle / past-tense pass */
    if (len >= 7u && memcmp(tok + len - 3u, "ing", 3u) == 0 && rag_has_vowel(tok, len - 3u)) {
        len -= 3u;
        len = rag_collapse_double_cons(tok, len);
    } else if (len >= 6u && memcmp(tok + len - 3u, "ied", 3u) == 0) {
        tok[len - 3u] = 'y';
        len -= 2u;
    } else if (len >= 6u && memcmp(tok + len - 2u, "ed", 2u) == 0 &&
               !(len >= 3u && memcmp(tok + len - 3u, "eed", 3u) == 0) &&
               rag_has_vowel(tok, len - 2u)) {
        len -= 2u;
        len = rag_collapse_double_cons(tok, len);
    }
    /* Silent trailing -e normalization */
    if (len >= 5u && tok[len - 1u] == 'e' && tok[len - 2u] != 'e') {
        len -= 1u;
    }
    tok[len] = '\0';
    return len;
}

static int rag_is_all_alpha(const char* s, size_t len) {
    if (len < 2u) return 0;
    for (size_t i = 0u; i < len; i++) {
        if (!(s[i] >= 'a' && s[i] <= 'z')) return 0;
    }
    return 1;
}

static int rag_is_short_digits(const char* s, size_t len) {
    if (len < 1u || len > 2u) return 0;
    for (size_t i = 0u; i < len; i++) {
        if (!(s[i] >= '0' && s[i] <= '9')) return 0;
    }
    return 1;
}

void rag_tokenize(const char* text, size_t len, RagTokCb cb, void* user) {
    char tok[48];
    char prev_tok[48];
    size_t tlen = 0, prev_len = 0;
    for (size_t i = 0; i <= len; i++) {
        unsigned char c = (i < len) ? (unsigned char)text[i] : 0u;
        int is_alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (is_alnum) {
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
            if (tlen + 1u < sizeof(tok)) tok[tlen++] = (char)c;
        } else if (tlen > 0) {
            tok[tlen] = '\0';
            if (!rag_is_stopword(tok, tlen)) {
                tlen = rag_stem_token(tok, tlen);
                if (!rag_is_stopword(tok, tlen)) {
                    cb(tok, tlen, user);
                    if (prev_len > 0u && rag_is_short_digits(tok, tlen) && prev_len + tlen < sizeof(tok)) {
                        char bg[48];
                        memcpy(bg, prev_tok, prev_len);
                        memcpy(bg + prev_len, tok, tlen + 1u);
                        cb(bg, prev_len + tlen, user);
                    }
                    if (rag_is_all_alpha(tok, tlen)) {
                        memcpy(prev_tok, tok, tlen + 1u);
                        prev_len = tlen;
                    } else {
                        prev_len = 0;
                    }
                }
            }
            tlen = 0;
        }
    }
}

static void rag_tokenize_query_raw(const char* text, size_t len, RagTokCb cb, void* user) {
    char tok[48];
    char prev_tok[48];
    size_t tlen = 0, prev_len = 0;
    for (size_t i = 0; i <= len; i++) {
        unsigned char c = (i < len) ? (unsigned char)text[i] : 0u;
        int is_alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (is_alnum) {
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
            if (tlen + 1u < sizeof(tok)) tok[tlen++] = (char)c;
        } else if (tlen > 0) {
            tok[tlen] = '\0';
            if (!rag_is_query_stopword(tok, tlen)) {
                tlen = rag_stem_token(tok, tlen);
                if (!rag_is_query_stopword(tok, tlen)) {
                    cb(tok, tlen, user);
                    if (prev_len > 0u && rag_is_short_digits(tok, tlen) && prev_len + tlen < sizeof(tok)) {
                        char bg[48];
                        memcpy(bg, prev_tok, prev_len);
                        memcpy(bg + prev_len, tok, tlen + 1u);
                        cb(bg, prev_len + tlen, user);
                    }
                    if (rag_is_all_alpha(tok, tlen)) {
                        memcpy(prev_tok, tok, tlen + 1u);
                        prev_len = tlen;
                    } else {
                        prev_len = 0;
                    }
                }
            }
            tlen = 0;
        }
    }
}

typedef struct {
    RagTokCb cb;
    void*    user;
    int      count;
} RagCountTokCtx;

static void rag_count_tok_cb(const char* tok, size_t len, void* user) {
    RagCountTokCtx* cc = (RagCountTokCtx*)user;
    cc->count++;
    cc->cb(tok, len, cc->user);
}

void rag_tokenize_query(const char* text, size_t len, RagTokCb cb, void* user) {
    RagCountTokCtx cc = { cb, user, 0 };
    rag_tokenize_query_raw(text, len, rag_count_tok_cb, &cc);
    if (cc.count == 0) {
        rag_tokenize(text, len, cb, user);
    }
}

void rag_extract_query_entities(const char* query, size_t len, RagTokList* out) {
    if (!query || !out) return;
    char raw[48];
    char low[48];
    size_t tlen = 0u;
    int word_idx = 0;
    for (size_t i = 0u; i <= len; i++) {
        unsigned char c = (i < len) ? (unsigned char)query[i] : 0u;
        int is_alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (is_alnum) {
            if (tlen + 1u < sizeof(raw)) {
                raw[tlen] = (char)c;
                low[tlen] = (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : (char)c;
                tlen++;
            }
        } else {
            if (tlen > 0u) {
                raw[tlen] = '\0';
                low[tlen] = '\0';
                int starts_upper = (raw[0] >= 'A' && raw[0] <= 'Z');
                int has_alpha = 0;
                int has_digit = 0;
                int all_upper = (tlen >= 2u);
                int internal_cap_or_num = 0;
                for (size_t k = 0u; k < tlen; k++) {
                    unsigned char rc = (unsigned char)raw[k];
                    if ((rc >= 'a' && rc <= 'z') || (rc >= 'A' && rc <= 'Z')) has_alpha = 1;
                    if (rc >= '0' && rc <= '9') has_digit = 1;
                    if (!(rc >= 'A' && rc <= 'Z')) all_upper = 0;
                    if (k > 0u && ((rc >= 'A' && rc <= 'Z') || (rc >= '0' && rc <= '9'))) {
                        internal_cap_or_num = 1;
                    }
                }
                int is_ent = (has_alpha && has_digit && tlen >= 2u) ||
                             (all_upper && tlen >= 2u) ||
                             (starts_upper && (word_idx > 0 || internal_cap_or_num) && tlen >= 3u);
                if (is_ent && !rag_is_query_stopword(low, tlen)) {
                    size_t slen = rag_stem_token(low, tlen);
                    if (slen >= 2u && !rag_is_query_stopword(low, slen)) {
                        rag_toklist_cb(low, slen, out);
                    }
                }
                word_idx++;
                tlen = 0u;
            }
            if (c == '.' || c == '?' || c == '!' || c == '\n') word_idx = 0;
        }
    }
}

/* Digit-preserving tokenizer for title/version re-ranking (keeps single digits '0'-'9',
 * drops single letters and stopwords). */
void rag_tokenize_with_digits(const char* text, size_t len, int use_query_sw, RagTokCb cb, void* user) {
    char tok[48];
    size_t tlen = 0;
    for (size_t i = 0; i <= len; i++) {
        unsigned char c = (i < len) ? (unsigned char)text[i] : 0u;
        int is_alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
        if (is_alnum) {
            if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + ('a' - 'A'));
            if (tlen + 1u < sizeof(tok)) tok[tlen++] = (char)c;
        } else if (tlen > 0) {
            tok[tlen] = '\0';
            int is_single_digit = (tlen == 1u && tok[0] >= '0' && tok[0] <= '9');
            int skip = is_single_digit ? 0 : (use_query_sw ? rag_is_query_stopword(tok, tlen) : rag_is_stopword(tok, tlen));
            if (!skip) {
                if (!is_single_digit) tlen = rag_stem_token(tok, tlen);
                skip = is_single_digit ? 0 : (use_query_sw ? rag_is_query_stopword(tok, tlen) : rag_is_stopword(tok, tlen));
                if (!skip) cb(tok, tlen, user);
            }
            tlen = 0;
        }
    }
}

void rag_toklist_cb(const char* tok, size_t len, void* user) {
    RagTokList* sc = (RagTokList*)user;
    if (sc->n_toks >= 64 || len >= 48) return;
    for (int i = 0; i < sc->n_toks; i++) {
        if (sc->lens[i] == len && memcmp(sc->toks[i], tok, len) == 0) return;
    }
    memcpy(sc->toks[sc->n_toks], tok, len + 1u);
    sc->lens[sc->n_toks] = len;
    sc->n_toks++;
}

int rag_toklist_contains(const RagTokList* tl, const char* tok, size_t len) {
    for (int i = 0; i < tl->n_toks; i++) {
        if (tl->lens[i] == len && memcmp(tl->toks[i], tok, len) == 0) return i;
    }
    return -1;
}


