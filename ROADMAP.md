Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the training half of a finished pair; `@orkestrel/learn`'s
`ROADMAP.md` carries the runtime half and the order between them. Decision heads, their calibration,
the threaded fit, and training rows from Agent's judgments are in place. Every item holds `@orkestrel/learn`'s
`.orkestrel/learn/tenets.md`.

On 2026-11-28 the user ordered the rest as five steps (`@orkestrel/learn`'s
`.orkestrel/learn/plan.md` § Sequence), with every piece before publication. Item 1 closed on
2026-11-30 alongside `@orkestrel/learn`'s item 5 (`learn-step2-closed`, `bb24b76`; independent
audit closed at `a153502`, `VERDICT: PASS`). Per `orkestrel-publish`
(`../scaffold/.agents/skills/orkestrel-publish/references/release.md:24-26`), committed
`package-lock.json` (`f57ba70`) lags `package.json` (`^0.0.149` and `^0.0.1`) while `@orkestrel/learn`
answers `404` on npm; lockfile regeneration and `npm ci` proof land right after `@orkestrel/infer`
publishes in step 5. Step 3 (the preparation half of item 2 and `@orkestrel/learn`'s item 16) closed
on 2026-12-01 (`../learn/.orkestrel/learn/step3-audit-verdict.md`, `VERDICT: PASS`; `@orkestrel/train`
`7f0bea4`, `@orkestrel/learn` `f85c7438`, `@orkestrel/template@0.0.18` `3bb22d7`). Step 4 (Waves
4A–4D, `../learn/.orkestrel/learn/designs/step4-scope-audit.md` and `finetune-and-perf.md`) runs
items 2 and 3 across Node and Chromium alongside pulled items 4, 5, 8, 11a (`diffWeights`), 12, and
14, paired with `@orkestrel/learn`'s item 6.

- **2.** Fine-tune with LoRA adapters.
  - **The preparation step (closed in Step 3 on 2026-12-01, `VERDICT: PASS`):**
    - the sealed sets of generated records (with optional row `group` for group-preserving
      stratified folds), with the untrained models read on them as the headroom reading;
    - training rows from recorded conversations built from generated records, beside the rows
      from Agent's judgments, with no row a hosted model wrote or labelled in a fit (learn's
      `tenets.md`, "Provenance");
    - resumable GGUF v3 checkpoints (`FileCheckpointStore` and `IndexedDBCheckpointStore` over
      `@orkestrel/indexeddb`);
    - GGUF LoRA adapters that `@orkestrel/learn` and bundled `llama.cpp` (`llama-server --lora`)
      load across both families before any training (because Ollama `0.40.19` removed runtime LoRA
      `ADAPTER` support), plus Hugging Face's PEFT safetensors layout in both directions, and
      streaming merged weights written as both safetensors (`mergeSafetensors`) and GGUF
      (`mergeGGUF`, loaded and served by `ollama.exe` `0.40.19` through `/api/create`);
    - chat templates rendered through `@orkestrel/template` (learn's item 16, including all 10
      Qwen3.5 Jinja features verified against C++ `minja`);
    - the first two model-fixing pieces (the user, 2026-11-29, from learn's
      `.orkestrel/learn/research/editing.md`): negative-flip counting on sealed reads (`right`
      before a change and `wrong` after it) and decision-head error tracing to input tokens over
      the head's own readout.
  - **The training step (Step 4 Waves 4A–4D):**
    - `BackwardInterface` (`KernelBackward`, `ThreadBackward`, `GraphicsBackward`) owned by
      `@orkestrel/learn` across `llama` and Qwen3.5 Gated DeltaNet with 64-token segment activation
      checkpointing (`<= 4 GiB` WASM32, `<= 2 GiB` WebGPU `maxBufferSize`), multi-row WASM SIMD
      and 2D `var<workgroup>` WGSL backward kernels, driven by `Finetuner` in `@orkestrel/train`;
    - LoRA adapters (`mode: 'adapter'`) for decisions and generation on SmolLM2-135M and
      Qwen3.5-0.8B;
    - the third model-fixing piece (the user, 2026-11-29): refitting a decision head on error rows
      (`refitTracedHead`), and reporting negative flips beside every sealed before-and-after read;
    - **two pieces from learn's `.orkestrel/learn/research/retraining.md`** (the user, 2026-11-29):
      the strength a fitted adapter is applied at chosen on a held fold (`calibrateAdapter` using
      `O(1)` `Adapter.scaled`), and sealed reads counting the answers that change between full and
      compressed files (`countChanges`);
    - **section retraining (`mode: 'section'`, the user, 2026-11-29):** full-rank retraining of
      chosen blocks or matrices (including surgical unfreezing and LISA rotating layers selected
      through `traceSections` / `traceHead`) on SmolLM2-135M and Qwen3.5-0.8B under a half-gigabyte
      working set, exporting merged GGUFs (`mergeGGUF` `Q8_0` / `F32`) or standalone `Section`
      patches (`buildSectionGGUF` / `readSectionGGUF`) while leaving base files untouched.

  Close when fine-tuned LoRA and section-retrained models beat `studies/records/headroom.json` on
  sealed records (`permit` `countFlips <= 0.01875`), load in `@orkestrel/learn` and bundled `llama.cpp`,
  load in Ollama `0.40.19` through `mergeGGUF`, and round-trip through Hugging Face PEFT (the user,
  2026-11-28 and 2026-11-30).

- **3.** Fine-tune adapters in the browser on WebGPU, over `@orkestrel/learn`'s `GraphicsBackward`
  kernels, in item 2's Step 4 waves (`W4.2b` and `W4.3a`) and through `Finetuner`. Close when a
  browser run matches item 2's server run on the same rows within the stated parity tolerance.
  - Step 4's browser training harness targets Chromium WebGPU within the measured 4 GiB WASM32 and
    2 GiB WebGPU `maxBufferSize` ceilings (recomputing Qwen3.5 DeltaNet activations from 64-token
    checkpoints rather than materializing full-sequence states) and adds `createTrainQueue` over
    `@orkestrel/worker@^0.0.26` (`createWorker` / `createNodeWorker`) for isolated background
    training, calibration, and `mergeGGUF` queues.

Items 4 onward list Step 4 pulled items (Waves 4A and 4C) and post-publish triggered items.

- **4.** **Pulled into Step 4 Wave 4A (`s4-train-quickwins`):** add `readTrainerCSV` over
  `@orkestrel/csv@^0.0.18` beside `readTrainerRows` in `src/core` so both server and browser read
  training rows from CSV files alongside NDJSON.
- **5.** **Pulled into Step 4 Wave 4A (`s4-train-quickwins`):** interchange `computeGradient` and
  `FIT_PROGRAM` loops (`column` outer, `output` inner) so each Adam step reads `matrix.transpose`
  in one pass, bit-equal on every committed head.
- **6.** After items 1 to 3 close, on the user's word, take an outside dataset in as training rows, FinQA
  first (`@orkestrel/learn`'s `.orkestrel/learn/research/subjective.md`): the provenance line beside each
  row, exact and near-duplicate checks, the overlap check against a sealed set, and folds that keep a
  row's `group` together. No row a hosted model wrote or labelled enters a fit (`tenets.md`,
  "Provenance"). Close when a fit on the cleaned rows is read against a fit on the raw rows on one
  sealed set, with a paired interval and a shuffled control.
- **7.** After item 6, on the user's word, train the subjective: a head over a person's blind choices
  between two texts that pass every objective rule, then a preference loss in an adapter file of its
  own. Close when the sealed objective reading is unchanged and the choices it makes agree with
  held-out ones past a shuffled control.
- **8.** **Pulled into Step 4 Wave 4A (`s4-train-quickwins`):** route `fitCalibration` exponentials
  and logarithms through `@orkestrel/learn`'s `exponentiate` when `strict` is set, keeping
  head files bit-equal between Node 22 and Playwright Chromium and enabling `TINY_HYBRID_HEADS`'s
  `file` digest assertion in `tests/src/browser/integration.test.ts`.
- **9.** When a sealed read isolates a class of error that an adapter fit does not fix, or shows a
  repeating output loop, edit the weights directly and ship the edit as an adapter file, read before
  and after on a sealed set with its negative flips (`@orkestrel/learn`'s
  `.orkestrel/learn/research/editing.md`). Direct edits damage neighbouring answers at scale, so the
  edit stays an adapter the consumer can drop.
- **11.** **Split between Step 4 and post-publication:** **Step 4 Wave 4C (`11a`, in
  `s4-train-harness`)** implements streaming `diffWeights` (per-tensor Frobenius, relative, and max
  absolute deltas plus frozen-tensor bit-identity verification for surgical/LISA section retraining).
  The error-prediction correlation study (`11b`, learn's `.orkestrel/learn/research/retraining.md`)
  remains post-publication when a fit, merge, or edit writes weights its sealed read rejects.
- **12.** **Pulled into Step 4 Wave 4C (`s4-train-harness`):** implement `combineAdapters` in
  `src/core` (rank concatenation and weighted linear merge across domains), verified on sealed sets
  with `countFlips`.
- **13.** After learn and train are published, with learn's item 21, fine-tune mixture-of-experts
  models: adapters over the router and the experts paired with cold-expert paging and large-base
  `4B–9B+` LISA inactive block overlay spilling to disk or Chromium OPFS
  (`../learn/.orkestrel/learn/research/ssd-paging.md`), read on a sealed set (learn's
  `.orkestrel/learn/research/clustering-moe.md`; 3 to 5 hours).
- **14.** **Pure-TypeScript re-quantization in `mergeGGUF` (pulled into Step 4 Wave 4A
  `s4-train-quickwins`):** implement `Q8_0` and `Q4_K` re-quantization in `mergeGGUF` (matching
  `@orkestrel/learn`'s block math), so Chromium- and server-merged LoRA and section-retrained GGUF
  files stay compact (`~812 MiB` on `0.8B`) instead of widening adapted tensors to `BF16` or `F32`.
- **15.** **Tiny custom micro-models (<10M parameters) trained from scratch** (after step 5
  publication): initialize and train bespoke small task-specific micro-models (<10M parameters)
  from random weights in pure TypeScript over step 4's backward pass, exporting standard GGUF files
  that `@orkestrel/learn` runs on Node and Chromium WebGPU — keeping general 135M–1B+ LLM
  pretraining from scratch out of scope.
