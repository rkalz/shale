/* Reference token ids from the native tokenizer (src/core/bpe.c) for the web tokenizer parity test.
 *   gen_tokenizer_ref <tok.silbpe> <out.json>
 */
#include "core/bpe.h"
#include <stdio.h>
#include <string.h>

static const char* kTexts[] = {
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    " leading and  double  spaces\tand\ttabs",
    "naive cafe \xC3\xA9 \xE2\x80\x94 \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \xF0\x9F\x9A\x80",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
    "<|user|>\nhi</s>\n<|assistant|>\n",
    "def f(x):\n    return x*2\n",
    "User: What is 2+2?\nAssistant: ",
    "1234567890 3.14159 e=mc^2",
};

static void json_str(FILE* f, const char* s) {
    fputc('"', f);
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') fprintf(f, "\\%c", c);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s tok.silbpe out.json\n", argv[0]); return 2; }
    SilBpe* b = bpe_load(argv[1]);
    if (!b) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    FILE* f = fopen(argv[2], "w");
    if (!f) return 1;
    fprintf(f, "{\"vocab\":%d,\"mode\":%d,\"bos\":%d,\"add_bos\":%d,\"chat\":%d,\"cases\":[", b->vocab_size, b->mode, b->bos_id, b->add_bos, b->chat_style);
    for (size_t i = 0; i < sizeof(kTexts) / sizeof(kTexts[0]); i++) {
        int32_t ids[1024];
        int32_t n = bpe_encode(b, kTexts[i], strlen(kTexts[i]), ids, 1024);
        fprintf(f, "%s{\"text\":", i ? "," : "");
        json_str(f, kTexts[i]);
        fprintf(f, ",\"ids\":[");
        for (int32_t j = 0; j < n; j++) fprintf(f, "%s%d", j ? "," : "", ids[j]);
        fprintf(f, "]}");
    }
    fprintf(f, "]}\n");
    fclose(f);
    bpe_free(b);
    return 0;
}
