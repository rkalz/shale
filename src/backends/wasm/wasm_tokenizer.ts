// Tokenizer host: the native src/core/bpe.c compiled to WebAssembly (build/web/shale_bpe.wasm), so
// BPE1 (Shale), GPT-2 ByteLevel and SentencePiece vocabularies tokenize exactly like the CLI.
import type { Telemetry } from '../../runtime/web_telemetry.js';

interface TokExports {
  memory: WebAssembly.Memory;
  tok_alloc(n: number): number;
  tok_free(p: number): void;
  tok_load(ptr: number, len: number): number;
  tok_info(which: number): number;
  tok_encode(text: number, len: number, out: number, max: number): number;
  tok_decode(id: number): number;
  tok_last_len(): number;
  tok_is_stop(id: number): number;
}

export const ChatStyle = { SHALE: 0, CHATML: 1, ZEPHYR: 2 } as const;

export class WebTokenizer {
  private x!: TokExports;
  vocab = 0; mode = 0; bosId = -1; eosId = -1; eotId = -1; addBos = false; chatStyle = 0;
  private static enc = new TextEncoder();

  static async create(wasm: BufferSource | WebAssembly.Module, silbpe: ArrayBuffer, tel?: Telemetry): Promise<WebTokenizer> {
    const self = new WebTokenizer();
    const mod = wasm instanceof WebAssembly.Module ? wasm : await WebAssembly.compile(wasm);
    self.x = (await WebAssembly.instantiate(mod, {})).exports as unknown as TokExports;
    const p = self.x.tok_alloc(silbpe.byteLength);
    new Uint8Array(self.x.memory.buffer, p, silbpe.byteLength).set(new Uint8Array(silbpe));
    if (self.x.tok_load(p, silbpe.byteLength) !== 0) throw new Error('tokenizer: not a valid .silbpe');
    // the loader copies what it needs; keep the buffer alive anyway (cheap, <1 MiB)
    const i = (n: number): number => self.x.tok_info(n);
    self.vocab = i(0); self.mode = i(1); self.bosId = i(2); self.eosId = i(3); self.eotId = i(4);
    self.addBos = i(5) !== 0; self.chatStyle = i(6);
    tel?.info(`tokenizer: vocab ${self.vocab}, mode ${['shale-bpe1', 'gpt2', 'spm'][self.mode] ?? self.mode}, chat style ${['plain', 'chatml', 'zephyr'][self.chatStyle] ?? self.chatStyle}`);
    return self;
  }

  /** Encode text to token ids. `bos` prepends the BOS token when the vocabulary asks for it. */
  encode(text: string, bos = true): number[] {
    const bytes = WebTokenizer.enc.encode(text);
    const cap = bytes.length + 8;
    const tp = this.x.tok_alloc(Math.max(1, bytes.length)), op = this.x.tok_alloc(cap * 4);
    new Uint8Array(this.x.memory.buffer, tp, bytes.length).set(bytes);
    const n = this.x.tok_encode(tp, bytes.length, op, cap);
    const ids = n > 0 ? Array.from(new Int32Array(this.x.memory.buffer, op, n)) : [];
    this.x.tok_free(tp); this.x.tok_free(op);
    if (bos && this.addBos && this.bosId >= 0 && ids[0] !== this.bosId) ids.unshift(this.bosId);
    return ids;
  }

  /** Raw bytes of one token (byte-level pieces may be partial UTF-8; use a TokenStream for display). */
  tokenBytes(id: number): Uint8Array {
    const p = this.x.tok_decode(id), n = this.x.tok_last_len();
    return p && n > 0 ? new Uint8Array(this.x.memory.buffer, p, n).slice() : new Uint8Array(0);
  }
  isStop(id: number): boolean { return this.x.tok_is_stop(id) !== 0 || id === this.eosId || id === this.eotId; }

  /** Wrap a user message in the model's chat template (same strings as the native CLI's --chat-fmt). */
  formatChat(prompt: string, first = true): string {
    switch (this.chatStyle) {
      case ChatStyle.CHATML:
        return (first ? '<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n' : '\n') +
          `<|im_start|>user\n${prompt}<|im_end|>\n<|im_start|>assistant\n`;
      case ChatStyle.ZEPHYR:
        return (first ? '<|system|>\nYou are a helpful assistant.</s>\n' : '\n') + `<|user|>\n${prompt}</s>\n<|assistant|>\n`;
      default:
        return `${first ? '' : '\n'}User: ${prompt}\nAssistant: `;
    }
  }

  /** Incremental UTF-8-safe detokenizer: push ids, get displayable text. */
  stream(): TokenStream { return new TokenStream(this); }
}

export class TokenStream {
  private dec = new TextDecoder('utf-8', { fatal: false });
  constructor(private tok: WebTokenizer) {}
  push(id: number): string { return this.dec.decode(this.tok.tokenBytes(id), { stream: true }); }
  flush(): string { return this.dec.decode(); }
}
