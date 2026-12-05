Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the training half of a finished pair; `@orkestrel/infer`'s
`ROADMAP.md` carries the runtime half and the order between them. Decision heads, their calibration,
the threaded fit, and training rows from Agent's judgments are in place. Every item holds `@orkestrel/infer`'s
`.orkestrel/infer/tenets.md`.

Step 2 (item 1, `learn-step2-closed`), Step 3 (`7f0bea4`, `VERDICT: PASS`), Step 4 (`5a2d038`, `VERDICT: PASS`; closing items 2, 3, 4, 5, 8, 11a, 12, and 14 alongside `@orkestrel/infer` items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23), Step 5 (`50da0e7`, `@orkestrel/train@0.0.1` and `@orkestrel/infer@0.0.1`), Step 6a (`13afbe1`, tag `v0.0.2`), Step 6b Phase 1 (`7ff4db7`, tag `v0.0.3`, alongside `@orkestrel/infer@0.0.3` `c2e77cc`), Release `0.0.4` (`12597d1`, adopting `@orkestrel/infer@^0.0.4` and `@orkestrel/interpret@^0.0.31`, closing items 18, 19, 20, 21, and core `executeCheckedCorrection` plus data hygiene helpers for item 16 and item 6), and Release `0.0.5` (`bac857b`, adopting `@orkestrel/infer@^0.0.5` and closing item 13 `3d82c12` for three-dimensional mixture-of-experts adapters) are closed. Closed items leave this file without reusing their numbers. `@orkestrel/scaffold@^0.0.156`, `@orkestrel/contract@^0.0.29`, fleet L0–L7 dependencies (keeping `@orkestrel/infer@^0.0.5` at its published range while `@orkestrel/infer` Performance Waves `1`–`3` run locally), and refreshed guide mirrors align locally on `main`; per the user-approved Performance-first realignment (`2026-12-04`), remaining `Wave 2A` (live `FinQA` item `6` and `executeCheckedCorrection` item `16`) and `Wave 3B` (item `7`) execute right after `@orkestrel/wgsl@0.0.5` and `@orkestrel/infer` Performance Waves `1`–`3` land.

- **6.** After `@orkestrel/interpret@0.0.31`, `@orkestrel/infer@0.0.5`, and `@orkestrel/train@0.0.5` are in place (Wave 2A / Step 7b-3, using shipped `admitProvenanceRows`, `deduplicateFinetuneRows`, and `scanSealedOverlap`), take an outside dataset in as training rows, `FinQA`
  first (`@orkestrel/infer`'s `.orkestrel/infer/research/subjective.md`): the provenance line beside each
  row, exact and MinHash near-duplicate checks, 13-word overlap refusal against a sealed set, and paired
  bootstrap intervals (`TrainerRow.group` and grouped folds shipped in Steps 3–4; add `e-means` clustering per
  `.orkestrel/infer/research/clustering-moe.md` if a planned task groups `>= 100,000` vectors). No row a
  hosted model wrote or labelled enters a fit (`tenets.md`, "Provenance"). Close when a fit on the cleaned
  rows is read against a fit on the raw rows on one sealed set, with a paired interval and a shuffled control.
- **7.** After item 6 and `@orkestrel/interpret` deterministic read-back (`polarity`, swapped values, and
  lost labels verified in `0.0.31`), on the user's word, train the subjective (Wave 3B / Step 10b): a head over a
  person's blind choices between two texts that pass every objective rule (calibrated with `fitCalibration`;
  Venn–Abers width was pruned in `0.0.4`), then a preference loss in an adapter file of its own
  (early-rejected through shipped betting
  `e`-processes `advanceFlipWager` and merged through item 11 `TSV-Merge` if stacked rank causes flips). Close when the sealed
  objective reading is unchanged and the choices it makes agree with held-out ones past a shuffled control.
- **9.** When a sealed read isolates a class of error that an adapter fit does not fix, or shows a
  repeating output loop, edit the weights directly and ship the edit as an adapter file (compressed with
  item 11 Gavish–Donoho `SVHT` where full-rank section deltas convert to low-rank adapters), read before
  and after on a sealed set with its negative flips (`@orkestrel/infer`'s
  `.orkestrel/infer/research/editing.md`). Direct edits damage neighbouring answers at scale, so the
  edit stays an adapter the consumer can drop.
- **11.** **Error-prediction correlation & spectral subspace study** (item `11a` `diffWeights` shipped in Step 4
  `s4-train-harness`): add Gavish–Donoho `SVHT` effective rank and Shuttleworth orthogonal intruder angle to
  `diffWeights` (`options.spectrum`) and test whether spectral/intruder measures predict errors after a
  fit, merge, or edit writes weights its sealed read rejects (`@orkestrel/infer`'s `.orkestrel/infer/research/retraining.md`);
  gate Track B `Thin QR-SVD` `TSV-Merge` (`combineAdapters({ orthogonalize: true })`) on any measured
  multi-adapter interference loss.
- **15.** **Tiny custom micro-models (<10M parameters) trained from scratch** (Step 9, consumer-triggered
  after `0.0.1`): initialize and train bespoke small task-specific micro-models (<10M parameters)
  from random weights with `AdamW` in pure TypeScript over step 4's backward pass (`Muon` permanently
  excluded on anisotropic inputs per `math-physics-frontiers.md` `P7`), offering both standard `SwiGLU`
  GGUF export and a 6-scalar layerwise `Safe [3/2]` Padé rational activation (`>= 3`-seed equality bar on
  sharp numerical inequality strata) runnable on Node and Chromium WebGPU — keeping general 135M–1B+ LLM
  pretraining from scratch out of scope.
- **16.** **Checked self-correction loop** (`executeCheckedCorrection` landed in core in `0.0.4` `12597d1`; remaining Wave 2A scope runs live consumption after item 6 lands): generate candidate answers from the model, check them through `@orkestrel/reason`, refit from the pinned base with `countFlips` plus `advanceFlipWager` betting `e`-processes (`alpha = 0.05` early reject) and sealed keep-sets in `Finetuner`, and accept or discard each round against a fresh sealed set (`@orkestrel/infer`'s `.orkestrel/infer/research/editing.md`; `2 to 3 hours` per round).
- **17.** **Large-base `4B–9B+` LISA disk/OPFS overlay spill & triggered full-FT/recipe-selector work** (post-v1):
  spill inactive layer weights to disk or Chromium OPFS during `4B–9B+` LISA fine-tuning (`@orkestrel/infer`'s
  `.orkestrel/infer/research/ssd-paging.md`, paired with closed item `13` / `@orkestrel/infer` item `21`; keep exact
  `F32` / `BF16` `SR` overlays and exclude Kahan 2-`BF16` as a redundant third path), and keep automatic
  recipe-choosing / full-model fine-tuning beyond Step 4's LoRA and surgical/LISA `Finetuner` deferred until
  concrete downstream consumer or `<10M` scratch needs trigger them.
