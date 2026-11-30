Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the training half of a finished pair; `@orkestrel/learn`'s
`ROADMAP.md` carries the runtime half and the order between them. Decision heads, their calibration,
the threaded fit, and training rows from Agent's judgments are in place. Every item holds `@orkestrel/learn`'s
`.orkestrel/learn/tenets.md`.

On 2026-11-28 the user ordered the rest as five steps (`@orkestrel/learn`'s
`.orkestrel/learn/plan.md` § Sequence), with every piece before publication. Item 1 closes with
learn's item 5. Items 2 and 3 run as one preparation step after `@orkestrel/learn`'s item 5 build
and closing gate (`learn-step2-closed`, `bb24b76`), beside learn's item 5 audit, then as one
training step that runs the same fit on the server, in the browser, or both, through one harness,
with learn's item 6.

- **1.** Follow `@orkestrel/learn` through its items 1 to 7: re-pin at each of its closes, adopt the
  fleet wave's versions with it, and keep every gate green against each pin. Close with learn's
  item 5.
  - **Read on 2026-11-30.** `6a4aa5c` and `2e80cbe` (`@orkestrel/scaffold` `^0.0.148`) are green
    across all 13 gates and post-pin `distribution` on `learn` `bb24b76` with only Step 2's
    independent audit remaining.
- **2.** Fine-tune with LoRA adapters.
  - **The preparation step,** after `@orkestrel/learn`'s item 5 build (`bb24b76`):
    - the sealed sets of generated records (with optional row `group` for group-preserving
      stratified folds), with the untrained models read on them as the headroom reading;
    - training rows from recorded conversations built from generated records, beside the rows
      from Agent's judgments, with no row a hosted model wrote or labelled in a fit (learn's
      `tenets.md`, "Provenance");
    - checkpoints a run resumes from;
    - GGUF LoRA adapters that `@orkestrel/learn`, Ollama, and llama.cpp load (with Ollama loading a
      hand-made adapter before any training), plus Hugging Face's PEFT safetensors layout in both
      directions, and merged weights written as safetensors;
    - chat templates rendered through `@orkestrel/template` (learn's item 16).
    - the first two model-fixing pieces (the user, 2026-11-29, from learn's
      `.orkestrel/learn/research/editing.md`): negative-flip counting on sealed reads (`right`
      before a change and `wrong` after it) and decision-head error tracing to input tokens over
      the head's own readout.
  - **The training step,** after learn's item 5:
    - a backward pass through the transformer in `src/core`, Qwen3.5's recurrent layers included, a
      TypeScript reference first, then the WebAssembly kernels, over the thread seam on server
      workers;
    - adapters for decisions and for generation, on the Llama family and Qwen3.5;
    - the third model-fixing piece (the user, 2026-11-29): refitting a decision head on error rows,
      and reporting negative flips beside every sealed before-and-after read.
  - **Two pieces from learn's `.orkestrel/learn/research/retraining.md`** (the user, 2026-11-29): the
    strength a fitted adapter is applied at is chosen on a held fold, and the sealed reads count the
    answers that change between a model's full and compressed files.
  - **Section retraining** (the user, 2026-11-29): beside an adapter on top, train retrains the
    full-rank weights of chosen sections, whole blocks or chosen matrices in them, with the rest
    frozen. It runs on SmolLM2-135M first, then Qwen3.5-0.8B a block at a time. The tracing pieces
    choose the sections. Both methods read side by side on one sealed set with their negative flips.
    The result is a new model file, or a patch of the retrained sections alone, never a change to the
    base file (learn's `.orkestrel/learn/research/retraining.md`).

  Close when a fine-tuned adapter beats the untrained model on a sealed test of generated records,
  loads in learn and Ollama, and round-trips through Hugging Face's layout (the user, 2026-11-28).

- **3.** Fine-tune adapters in the browser on WebGPU, over `@orkestrel/learn`'s item 5 kernels, in
  item 2's training step and through its harness. Close when a browser run matches item 2's server
  run on the same rows within the item's stated tolerance.

Items 4 onward open on their trigger, not in sequence.

- **4.** When a dataset arrives as CSV, read training rows from CSV files through `@orkestrel/csv` in
  train's server and browser faces, beside NDJSON.
- **5.** At the next unit that edits `computeGradient` in `src/core/helpers.ts`, interchange its loops so
  each step reads the column-major matrix once, byte-equal on every committed head.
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
- **8.** At the next unit that edits `fitCalibration` in `src/core/helpers.ts`, run its exponentials and
  logarithms through learn's strict arithmetic when the backbone is strict, so a head file is bit-equal
  in Node and Chromium; `tests/src/browser/integration.test.ts` then asserts `TINY_HYBRID_HEADS`'s
  `file` digest too. Read on 2026-11-25: the depth-1 hybrid head's last calibration bias differs in its
  last bits between Node 22.23.5 and Playwright Chromium.
- **9.** When a sealed read isolates a class of error that an adapter fit does not fix, or shows a
  repeating output loop, edit the weights directly and ship the edit as an adapter file, read before
  and after on a sealed set with its negative flips (`@orkestrel/learn`'s
  `.orkestrel/learn/research/editing.md`). Direct edits damage neighbouring answers at scale, so the
  edit stays an adapter the consumer can drop.
- **11.** When a fit, a merge, or an edit writes weights its sealed read rejects, report what changed
  between the two weight files, and test whether any weight measure predicts the errors
  (learn's `.orkestrel/learn/research/retraining.md`).
- **12.** When one adapter file must serve separate domains, merge adapters, read on a sealed set with
  its negative flips.
- **13.** After learn and train are published, with learn's item 21, fine-tune mixture-of-experts
  models: adapters over the router and the experts, read on a sealed set (learn's
  `.orkestrel/learn/research/clustering-moe.md`; 3 to 5 hours).
