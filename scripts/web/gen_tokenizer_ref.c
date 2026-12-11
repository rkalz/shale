/* Reference token ids from the native tokenizer (src/core/bpe.c) for the web tokenizer parity test.
 *   gen_tokenizer_ref <tok.silbpe> <out.json>
 *   gen_tokenizer_ref --synth <out_tok_dir> <out_ref_dir>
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

static int write_ref_for_bpe(const SilBpe* b, const char* out_json) {
    FILE* f = fopen(out_json, "w");
    if (!f) return 1;
    fprintf(f, "{\"vocab\":%d,\"mode\":%d,\"bos\":%d,\"add_bos\":%d,\"chat\":%d,\"cases\":[",
            b->vocab_size, b->mode, b->bos_id, b->add_bos, b->chat_style);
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
    return 0;
}

static int gen_synth_fixtures(const char* tok_dir, const char* ref_dir) {
    char p_tok[512], p_ref[512], p_corp[512];

    /* 1. BPE1 byte-level merged tokenizer */
    snprintf(p_corp, sizeof(p_corp), "%s/_synth_corpus.txt", tok_dir);
    FILE* cf = fopen(p_corp, "wb");
    if (!cf) return 1;
    const char* sample =
        "Hello, world! The quick brown fox jumps over the lazy dog.\n"
        "User: What is 2+2?\nAssistant: Shale runs fast on WebAssembly and WebGPU!\n";
    for (int r = 0; r < 24; r++) fwrite(sample, 1, strlen(sample), cf);
    fclose(cf);
    SilBpe* b1 = bpe_train(p_corp, 300, 8192);
    remove(p_corp);
    if (!b1) return 1;
    snprintf(p_tok, sizeof(p_tok), "%s/synth_bpe1.silbpe", tok_dir);
    snprintf(p_ref, sizeof(p_ref), "%s/synth_bpe1.json", ref_dir);
    if (bpe_save(b1, p_tok) != 0 || write_ref_for_bpe(b1, p_ref) != 0) { bpe_free(b1); return 1; }
    bpe_free(b1);

    /* 2. BPE2 GPT-2 ByteLevel + ChatML */
    {
        /* Include full 256 GPT-2 base byte symbols + special & merged tokens so arbitrary UTF-8 encodes */
        static const uint16_t kGpt2Cps[256] = {
            256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,
            272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,
            288,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,
            48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,
            64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,
            80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,
            96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,
            112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,289,
            290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,
            306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,
            322,161,162,163,164,165,166,167,168,169,170,171,172,323,174,175,
            176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,
            192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,
            208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,
            224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,
            240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255
        };
        char base_utf8[256][4];
        char* gtoks[262];
        uint8_t gtypes[262];
        for (int b = 0; b < 256; b++) {
            uint16_t cp = kGpt2Cps[b];
            if (cp < 0x80) { base_utf8[b][0] = (char)cp; base_utf8[b][1] = 0; }
            else { base_utf8[b][0] = (char)(0xC0 | (cp >> 6)); base_utf8[b][1] = (char)(0x80 | (cp & 0x3F)); base_utf8[b][2] = 0; }
            gtoks[b] = base_utf8[b];
            gtypes[b] = 1;
        }
        gtoks[256] = "<|endoftext|>"; gtypes[256] = 3;
        gtoks[257] = "<|im_start|>";  gtypes[257] = 3;
        gtoks[258] = "<|im_end|>";    gtypes[258] = 3;
        gtoks[259] = "He";            gtypes[259] = 1;
        gtoks[260] = "ll";            gtypes[260] = 1;
        gtoks[261] = "Hello";         gtypes[261] = 1;
        uint32_t gml[3] = { 'H', 'l', 259 };
        uint32_t gmr[3] = { 'e', 'l', 260 };
        /* add 'o' merge? 259="He", 260="ll" -> merge 259+260 = "Hell"; adjust 261 to "Hell" */
        gtoks[261] = "Hell";
        SilBpe* gb = bpe_create_v2(BPE_MODE_GPT2, 262, 3, -1, 258, 0, 0, BPE_CHAT_CHATML, gtoks, gtypes, NULL, gml, gmr);
        if (!gb) return 1;
        snprintf(p_tok, sizeof(p_tok), "%s/synth_gpt2.silbpe", tok_dir);
        snprintf(p_ref, sizeof(p_ref), "%s/synth_gpt2.json", ref_dir);
        if (bpe_save(gb, p_tok) != 0 || write_ref_for_bpe(gb, p_ref) != 0) { bpe_free(gb); return 1; }
        bpe_free(gb);
    }

    /* 3. BPE2 SentencePiece + Zephyr */
    {
        char byte_toks[256][8];
        char* stoks[263];
        uint8_t stypes[263];
        float sscores[263];
        stoks[0] = "<unk>"; stypes[0] = 2; sscores[0] = 0.0f;
        stoks[1] = "<s>";   stypes[1] = 3; sscores[1] = 0.0f;
        stoks[2] = "</s>";  stypes[2] = 3; sscores[2] = 0.0f;
        for (int b = 0; b < 256; b++) {
            snprintf(byte_toks[b], sizeof(byte_toks[b]), "<0x%02X>", b);
            stoks[3 + b] = byte_toks[b];
            stypes[3 + b] = 6;
            sscores[3 + b] = -100.0f;
        }
        stoks[259] = "\xE2\x96\x81";       stypes[259] = 1; sscores[259] = -5.0f;
        stoks[260] = "H";                  stypes[260] = 1; sscores[260] = -4.0f;
        stoks[261] = "e";                  stypes[261] = 1; sscores[261] = -4.0f;
        stoks[262] = "\xE2\x96\x81He";     stypes[262] = 1; sscores[262] = -1.0f;
        SilBpe* sb = bpe_create_v2(BPE_MODE_SPM, 263, 0, 1, 2, -1, 1, BPE_CHAT_ZEPHYR, stoks, stypes, sscores, NULL, NULL);
        if (!sb) return 1;
        snprintf(p_tok, sizeof(p_tok), "%s/synth_spm.silbpe", tok_dir);
        snprintf(p_ref, sizeof(p_ref), "%s/synth_spm.json", ref_dir);
        if (bpe_save(sb, p_tok) != 0 || write_ref_for_bpe(sb, p_ref) != 0) { bpe_free(sb); return 1; }
        bpe_free(sb);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 4 && strcmp(argv[1], "--synth") == 0) {
        return gen_synth_fixtures(argv[2], argv[3]);
    }
    if (argc < 3) { fprintf(stderr, "usage: %s <tok.silbpe> <out.json> | --synth <tok_dir> <ref_dir>\n", argv[0]); return 2; }
    SilBpe* b = bpe_load(argv[1]);
    if (!b) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    int rc = write_ref_for_bpe(b, argv[2]);
    bpe_free(b);
    return rc;
}
