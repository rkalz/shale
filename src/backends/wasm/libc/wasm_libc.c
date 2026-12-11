/* Tiny freestanding libc for the WebAssembly tokenizer build (see wasm_bpe.c).
 * Just enough for the unmodified src/core/bpe.c: a free-list malloc over wasm linear memory,
 * memory and string helpers, qsort, ctype, and a single read-only in-memory "file" so bpe_load() works
 * on a buffer the host placed in memory (fopen ignores the path). */
#include <stddef.h>
#include <stdint.h>
#include "stdio.h"
#include "stdlib.h"
#include "string.h"
#include "ctype.h"
#include "time.h"

/* ---- in-memory file ---- */
struct SilWasmFile { const unsigned char* p; size_t len; size_t pos; };
static struct SilWasmFile g_file;
static const unsigned char* g_mem; static size_t g_mem_len;
FILE* stderr = 0; FILE* stdout = 0;

void wasm_libc_set_file(const unsigned char* p, size_t len) { g_mem = p; g_mem_len = len; }
FILE* fopen(const char* path, const char* mode) {
    (void)path;
    if (!g_mem || mode[0] != 'r') return 0;
    g_file.p = g_mem; g_file.len = g_mem_len; g_file.pos = 0;
    return &g_file;
}
int fclose(FILE* f) { (void)f; return 0; }
size_t fread(void* dst, size_t sz, size_t n, FILE* f) {
    size_t want = sz * n, have = f->len - f->pos;
    if (want > have) want = have - (sz ? have % sz : 0);
    memcpy(dst, f->p + f->pos, want); f->pos += want;
    return sz ? want / sz : 0;
}
size_t fwrite(const void* p, size_t sz, size_t n, FILE* f) { (void)p; (void)sz; (void)n; (void)f; return 0; }
int fseek(FILE* f, long off, int whence) {
    long base = whence == SEEK_SET ? 0 : whence == SEEK_CUR ? (long)f->pos : (long)f->len;
    long np = base + off;
    if (np < 0 || (size_t)np > f->len) return -1;
    f->pos = (size_t)np; return 0;
}
long ftell(FILE* f) { return (long)f->pos; }
int printf(const char* fmt, ...) { (void)fmt; return 0; }
int fprintf(FILE* f, const char* fmt, ...) { (void)f; (void)fmt; return 0; }
int snprintf(char* b, size_t n, const char* fmt, ...) { (void)fmt; if (n) b[0] = 0; return 0; }
int fflush(FILE* f) { (void)f; return 0; }
int rename(const char* a, const char* b) { (void)a; (void)b; return -1; }
void exit(int c) { (void)c; __builtin_trap(); }
clock_t clock(void) { return 0; }
time_t time(time_t* t) { if (t) *t = 0; return 0; }

/* ---- memory ---- */
void* memcpy(void* d, const void* s, size_t n) { unsigned char* a = d; const unsigned char* b = s; while (n--) *a++ = *b++; return d; }
void* memmove(void* d, const void* s, size_t n) {
    unsigned char* a = d; const unsigned char* b = s;
    if (a < b) while (n--) *a++ = *b++; else { a += n; b += n; while (n--) *--a = *--b; }
    return d;
}
void* memset(void* d, int c, size_t n) { unsigned char* a = d; while (n--) *a++ = (unsigned char)c; return d; }
int memcmp(const void* x, const void* y, size_t n) {
    const unsigned char *a = x, *b = y;
    for (; n; n--, a++, b++) if (*a != *b) return *a - *b;
    return 0;
}
void* memchr(const void* s, int c, size_t n) { const unsigned char* p = s; for (; n; n--, p++) if (*p == (unsigned char)c) return (void*)p; return 0; }
size_t strlen(const char* s) { size_t n = 0; while (s[n]) n++; return n; }
int strcmp(const char* a, const char* b) { while (*a && *a == *b) { a++; b++; } return (unsigned char)*a - (unsigned char)*b; }
int strncmp(const char* a, const char* b, size_t n) { for (; n; n--, a++, b++) { if (*a != *b) return (unsigned char)*a - (unsigned char)*b; if (!*a) return 0; } return 0; }
char* strcpy(char* d, const char* s) { char* r = d; while ((*d++ = *s++)) {} return r; }
char* strchr(const char* s, int c) { for (;; s++) { if (*s == (char)c) return (char*)s; if (!*s) return 0; } }
char* strstr(const char* h, const char* n) {
    size_t nl = strlen(n); if (!nl) return (char*)h;
    for (; *h; h++) if (!strncmp(h, n, nl)) return (char*)h;
    return 0;
}
int isspace(int c) { return c == ' ' || (c >= 9 && c <= 13); }
int isdigit(int c) { return c >= '0' && c <= '9'; }
int isupper(int c) { return c >= 'A' && c <= 'Z'; }
int islower(int c) { return c >= 'a' && c <= 'z'; }
int isalpha(int c) { return isupper(c) || islower(c); }
int isalnum(int c) { return isalpha(c) || isdigit(c); }
int ispunct(int c) { return c > 32 && c < 127 && !isalnum(c); }
int tolower(int c) { return isupper(c) ? c + 32 : c; }
int toupper(int c) { return islower(c) ? c - 32 : c; }
int abs(int x) { return x < 0 ? -x : x; }
int atoi(const char* s) { int v = 0, neg = 0; while (isspace(*s)) s++; if (*s == '-') { neg = 1; s++; } while (isdigit(*s)) v = v * 10 + (*s++ - '0'); return neg ? -v : v; }

extern unsigned char __heap_base;
typedef struct Blk { size_t size; struct Blk* next; } Blk; /* header is 16 bytes (keeps 16-byte alignment) */
static uintptr_t g_top; static Blk* g_free;
#define HDR 16u
void* malloc(size_t n) {
    n = (n + 15u) & ~(size_t)15u; if (!n) n = 16;
    Blk** pp = &g_free;
    for (Blk* b = g_free; b; pp = &b->next, b = b->next) if (b->size >= n) { *pp = b->next; return (unsigned char*)b + HDR; }
    if (!g_top) g_top = ((uintptr_t)&__heap_base + 15u) & ~(uintptr_t)15u;
    uintptr_t p = g_top, end = p + HDR + n;
    size_t have = (size_t)__builtin_wasm_memory_size(0) * 65536u;
    if (end > have && __builtin_wasm_memory_grow(0, (end - have + 65535u) / 65536u) == (size_t)-1) return 0;
    g_top = end;
    ((Blk*)p)->size = n;
    return (unsigned char*)p + HDR;
}
void free(void* ptr) { if (!ptr) return; Blk* b = (Blk*)((unsigned char*)ptr - HDR); b->next = g_free; g_free = b; }
void* calloc(size_t a, size_t b) { void* p = malloc(a * b); if (p) memset(p, 0, a * b); return p; }
void* realloc(void* p, size_t n) {
    if (!p) return malloc(n);
    Blk* b = (Blk*)((unsigned char*)p - HDR);
    if (b->size >= n) return p;
    void* q = malloc(n); if (!q) return 0;
    memcpy(q, p, b->size); free(p); return q;
}

/* heapsort-based qsort (no recursion, O(n log n)) */
static void swp(unsigned char* a, unsigned char* b, size_t w) { while (w--) { unsigned char t = *a; *a++ = *b; *b++ = t; } }
void qsort(void* base, size_t n, size_t w, int (*cmp)(const void*, const void*)) {
    unsigned char* a = base;
    if (n < 2) return;
    for (size_t i = n / 2; i-- > 0;) {
        size_t r = i;
        for (;;) { size_t c = 2 * r + 1; if (c >= n) break; if (c + 1 < n && cmp(a + c * w, a + (c + 1) * w) < 0) c++; if (cmp(a + r * w, a + c * w) >= 0) break; swp(a + r * w, a + c * w, w); r = c; }
    }
    for (size_t e = n - 1; e > 0; e--) {
        swp(a, a + e * w, w);
        size_t r = 0;
        for (;;) { size_t c = 2 * r + 1; if (c >= e) break; if (c + 1 < e && cmp(a + c * w, a + (c + 1) * w) < 0) c++; if (cmp(a + r * w, a + c * w) >= 0) break; swp(a + r * w, a + c * w, w); r = c; }
    }
}
