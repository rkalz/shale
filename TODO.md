# Shale TODO

## Wave 15 Post-Training (SFT / ORPO / Chat UX)

- [ ] **Open-ended / abstractive RAG SFT + ORPO pairs** — Add `"What can you tell me about X?"`, `"Tell me about X"`, and `"Summarize X"` paired with `Context: [Wiki | X] ...` (**chosen:** 2–4 sentence grounded summary; **rejected:** false refusal or bare `[Wiki]` tag) to fix Wave 14 SQuAD short-span / refusal bias.
- [ ] **Multi-turn conversation-recall & follow-up SFT** — Add examples for `"What have we talked about so far?"`, `"Tell me more"`, and `"Summarize our chat"`.
- [ ] **Clean Shale identity SFT (50–100 pairs)** — Eliminate web-writer persona leakage on `"Who are you?"`.
- [ ] **Scope `Confidence: XX%` calibration formatting** — Restrict confidence suffixes strictly to uncertainty/QA prompts so they do not bleed into general chat.

## Runtime / Monitor Follow-Ups

- [ ] **Rebuild `build\win\shale.exe` after Wave 15 training finishes** — Fold the RAG/n-gram/multi-turn fixes (and BM25 rare-entity title boost) into the main binary and drop temporary `build\win\shale_chat.exe`.
- [ ] **Optional: Proxy Desktop Monitor `/api/chat` to resident `shale --serve`** — Reuse KV prefix cache across multi-turn chats instead of re-prefilling via `shale.exe --generate`.
- [ ] **Optional: Conversational / meta-query RAG gating** — Avoid firing RAG on pure meta-chat like `"can you not fetch the content from somewhere"`.
