#!/usr/bin/env python3
"""Train a 32,768-vocab code+math+prose ByteLevel BPE2 tokenizer and export .silbpe."""
import json
import os
import random
import struct
import sys
import time

V7_DIR = "/mnt/f/shale-data/v7"
DOM_DIR = os.path.join(V7_DIR, "domains")
OUT_SILBPE = os.path.join(V7_DIR, "shale_32k_v7.silbpe")
OUT_JSON = os.path.join(V7_DIR, "shale_32k_v7.tokenizer.json")
SAMPLE_TXT = os.path.join(V7_DIR, ".tmp_bpe_sample.txt")

VOCAB_SIZE = 32768
BPE2_MAGIC = 0x32455042
BPE_MODE_GPT2 = 1

# Slight code/math boost so programming & numeric tokens get rich vocab coverage
SAMPLE_TOTAL_BYTES = 400 * 1024 * 1024
SAMPLE_WEIGHTS = [
    ("01_web_edu.txt",        0.20),
    ("02_code.txt",           0.22),
    ("03_stackexchange.txt",  0.12),
    ("04_math_stem.txt",      0.10),
    ("05_textbooks_oer.txt",  0.07),
    ("06_wikipedia_2026.txt", 0.07),
    ("07_papers.txt",         0.06),
    ("08_books.txt",          0.06),
    ("09_everyday_howto.txt", 0.10),
]

def init_gpt2_byte_to_unicode():
    """Exact mirror of init_gpt2_tables() in src/core/bpe.c."""
    b2cp = {}
    n = 0
    for b in range(256):
        if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
            b2cp[b] = chr(b)
        else:
            b2cp[b] = chr(256 + n)
            n += 1
    return b2cp

def build_balanced_sample():
    rng = random.Random(202607)
    written = 0
    with open(SAMPLE_TXT, "wb") as out_f:
        for fn, w in SAMPLE_WEIGHTS:
            path = os.path.join(DOM_DIR, fn)
            if not os.path.exists(path):
                print(f"[WARN] Missing domain shard {path}", flush=True)
                continue
            fsz = os.path.getsize(path)
            want = int(SAMPLE_TOTAL_BYTES * w)
            # Sample 16 evenly spaced random chunks for full-shard diversity
            n_chunks = 16
            chunk_sz = max(64 * 1024, want // n_chunks)
            got = 0
            with open(path, "rb") as in_f:
                for ci in range(n_chunks):
                    if fsz <= chunk_sz:
                        off = 0
                        take = fsz
                    else:
                        band_lo = (fsz * ci) // n_chunks
                        band_hi = max(band_lo + 1, (fsz * (ci + 1)) // n_chunks - chunk_sz)
                        off = rng.randint(band_lo, band_hi)
                        take = chunk_sz
                    in_f.seek(off)
                    if off > 0:
                        in_f.readline()  # align to newline
                    blk = in_f.read(take)
                    if not blk:
                        continue
                    nl = blk.rfind(b"\n")
                    if nl > 0:
                        blk = blk[:nl + 1]
                    out_f.write(blk)
                    got += len(blk)
                    if fsz <= chunk_sz:
                        break
            written += got
            print(f"[SAMP] {fn:18s}: {got/1e6:6.1f} MB (target {want/1e6:5.1f} MB)", flush=True)
    print(f"[SAMP] Total BPE sample: {written/1e6:.1f} MB -> {SAMPLE_TXT}", flush=True)

def export_silbpe_v2(tokenizer_json_path: str, out_path: str):
    """Export HF ByteLevel BPE JSON to exact Shale BPE2_MAGIC binary format with <|endoftext|>=0."""
    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    hf_vocab = data["model"]["vocab"]
    hf_merges = data["model"]["merges"]

    # Normalize merges (HF tokenizers may emit list[str,str] or "a b")
    parsed_merges = []
    for m in hf_merges:
        if isinstance(m, list) and len(m) == 2:
            parsed_merges.append((m[0], m[1]))
        elif isinstance(m, str):
            a, b = m.split(" ", 1)
            parsed_merges.append((a, b))

    # Build deterministic token order:
    #   ID 0: "<|endoftext|>" (special, type=3)
    #   ID 1..256: exact 256 single-byte ByteLevel symbols (type=1)
    #   ID 257..: remaining tokens ordered by merge creation order (or HF id)
    b2u = init_gpt2_byte_to_unicode()
    tokens = ["<|endoftext|>"]
    tok_to_id = {"<|endoftext|>": 0}
    for b in range(256):
        sym = b2u[b]
        tok_to_id[sym] = len(tokens)
        tokens.append(sym)

    # Emit valid merges in exact rank order (creating merged token IDs monotonically!)
    merge_left = []
    merge_right = []
    for l_str, r_str in parsed_merges:
        if len(tokens) >= VOCAB_SIZE:
            break
        if l_str not in tok_to_id or r_str not in tok_to_id:
            continue
        merged_str = l_str + r_str
        if merged_str in tok_to_id:
            continue
        lid = tok_to_id[l_str]
        rid = tok_to_id[r_str]
        tok_to_id[merged_str] = len(tokens)
        tokens.append(merged_str)
        merge_left.append(lid)
        merge_right.append(rid)

    # Verify vocab size
    if len(tokens) < VOCAB_SIZE:
        # Fill any leftover tokens from hf_vocab
        for tok, _ in sorted(hf_vocab.items(), key=lambda kv: kv[1]):
            if len(tokens) >= VOCAB_SIZE:
                break
            if tok not in tok_to_id:
                tok_to_id[tok] = len(tokens)
                tokens.append(tok)

    vocab_size = len(tokens)
    num_merges = len(merge_left)
    assert vocab_size == VOCAB_SIZE, f"Expected vocab={VOCAB_SIZE}, got {vocab_size}"

    tok_bytes = [t.encode("utf-8") for t in tokens]
    tok_types = bytes([3] + [1] * (vocab_size - 1))
    scores = struct.pack(f"<{vocab_size}f", *([0.0] * vocab_size))
    lens = struct.pack(f"<{vocab_size}i", *(len(tb) for tb in tok_bytes))

    # Match bpe_load() in src/core/bpe.c:
    #   magic (u32), mode (i32), vocab_size (i32), num_merges (i32),
    #   bos_id, eos_id, eot_id, add_bos, chat_style
    hdr = struct.pack(
        "<Iiiiiiiii",
        BPE2_MAGIC, BPE_MODE_GPT2, vocab_size, num_merges,
        -1, 0, 0, 0, 0
    )

    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(tok_types)
        f.write(scores)
        f.write(lens)
        for tb in tok_bytes:
            if tb:
                f.write(tb)
        if num_merges > 0:
            f.write(struct.pack(f"<{num_merges}I", *merge_left))
            f.write(struct.pack(f"<{num_merges}I", *merge_right))
    os.replace(tmp, out_path)
    print(f"[EXPORT] Wrote {out_path}: vocab={vocab_size}, merges={num_merges}, size={os.path.getsize(out_path)/1e3:.1f} KB", flush=True)

def main():
    t0 = time.time()
    os.makedirs(V7_DIR, exist_ok=True)
    build_balanced_sample()

    from tokenizers import Tokenizer, Regex, decoders, models, pre_tokenizers, trainers

    # Match gpt2_next_pretoken() in src/core/bpe.c:
    # contractions, optional space + letters, optional space + 1..3 digits,
    # optional space + punctuation run, newline runs, whitespace runs
    pat = r"'(?:[sSmMdD]|[rR][eE]|[vV][eE]|[lL][lL])| ?\p{L}+| ?[0-9]{1,3}| ?[^\s\p{L}0-9]+|[\r\n]+|[ \t]+(?!\S)|[ \t]+"

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=Regex(pat), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    print(f"[TRAIN] Training ByteLevel BPE vocab={VOCAB_SIZE} ...", flush=True)
    tok.train([SAMPLE_TXT], trainer=trainer)
    tok.save(OUT_JSON)
    print(f"[TRAIN] Saved {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)

    export_silbpe_v2(OUT_JSON, OUT_SILBPE)

    try:
        os.remove(SAMPLE_TXT)
    except OSError:
        pass
    print(f"[DONE]  shale_32k_v7.silbpe ready in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
