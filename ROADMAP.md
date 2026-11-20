Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the training half of a finished pair; `@orkestrel/learn`'s
`ROADMAP.md` carries the runtime half and the order between them. Decision heads, their calibration,
the threaded fit, and training rows from Agent's judgments are in place. Every item holds `@orkestrel/learn`'s
`.orkestrel/learn/tenets.md`.

- **1.** Follow `@orkestrel/learn` through its items 1 to 5: re-pin at each of its closes, adopt the
  fleet wave's versions with it, and keep every gate green against each pin.
- **2.** Fine-tune with LoRA adapters, opening after `@orkestrel/learn`'s item 5:
  - a backward pass through the transformer in `src/core`, a TypeScript reference first, then the
    WebAssembly kernels, over the thread seam on server workers;
  - adapters for decisions and for generation, on the Llama family and Qwen3.5;
  - checkpoints a run resumes from;
  - GGUF LoRA adapters that `@orkestrel/learn` and llama.cpp load, plus Hugging Face's PEFT
    safetensors layout in both directions, and full weights written as safetensors;
  - training rows from recorded conversations, beside the rows from Agent's judgments.

  Close when a fine-tuned adapter measurably improves a task on a sealed test, loads in Ollama, and
  round-trips through Hugging Face's layout.

- **3.** Fine-tune adapters in the browser on WebGPU, over `@orkestrel/learn`'s item 5 kernels. Close
  when a browser run matches item 2's server run on the same rows within the item's stated tolerance.

Items 4 onward open on their trigger, not in sequence.

- **4.** When a dataset arrives as CSV, read training rows from CSV files through `@orkestrel/csv` in
  train's server and browser faces, beside NDJSON.
- **5.** At the next unit that edits `computeGradient` in `src/core/helpers.ts`, interchange its loops so
  each step reads the column-major matrix once, byte-equal on every committed head.
