Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the training half of a finished pair; `@orkestrel/infer`'s
`ROADMAP.md` carries the runtime half and the order between them. Decision heads, their calibration,
the threaded fit, and training rows from Agent's judgments are in place. Every item holds `@orkestrel/infer`'s
`.orkestrel/infer/tenets.md`.

Step 2 (item 1, `learn-step2-closed`), Step 3 (`7f0bea4`, `VERDICT: PASS`), Step 4 (`5a2d038`, `VERDICT: PASS`; closing items 2, 3, 4, 5, 8, 11a, 12, and 14 alongside `@orkestrel/infer` items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23), Step 5 (`50da0e7`, `@orkestrel/train@0.0.1` and `@orkestrel/infer@0.0.1` live on npm), Step 6a (`13afbe1`, tag `v0.0.2`), and Step 6b Phase 1 (`7ff4db7`, tag `v0.0.3`, alongside `@orkestrel/infer@0.0.3` `c2e77cc`) are closed (`train` `0.0.4` will also align `@orkestrel/worker` `^0.0.29` alongside `@orkestrel/infer@^0.0.4` at Step 6c close). Closed items leave this file without reusing their numbers. Steps **6c–10** cover `0.0.2+`.

- **6.** After items 1 to 3 close, on the user's word and preceded by items 18–21, take an outside dataset in as training rows, FinQA
  first (`@orkestrel/infer`'s `.orkestrel/infer/research/subjective.md`): the provenance line beside each
  row, exact and MinHash near-duplicate checks, 13-word overlap refusal against a sealed set, and paired
  bootstrap intervals (`TrainerRow.group` and grouped folds shipped in Steps 3–4; add `e-means` clustering per
  `.orkestrel/infer/research/clustering-moe.md` if a planned task groups `>= 100,000` vectors). No row a
  hosted model wrote or labelled enters a fit (`tenets.md`, "Provenance"). Close when a fit on the cleaned
  rows is read against a fit on the raw rows on one sealed set, with a paired interval and a shuffled control.
- **7.** After item 6 and `@orkestrel/interpret` deterministic read-back (`polarity`, swapped values, and
  lost labels checked before preference work), on the user's word, train the subjective: a head over a
  person's blind choices between two texts that pass every objective rule (calibrated with `fitCalibration`;
  Venn–Abers width in item 20 was pruned under D108), then a preference loss in an adapter file of its own
  (early-rejected through item 20 betting
  `e`-processes and merged through item 11 `TSV-Merge` if stacked rank causes flips). Close when the sealed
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
- **13.** After infer and train are published, with `@orkestrel/infer`'s item 21, fine-tune mixture-of-experts
  models: adapters over the router and the experts paired with cold-expert paging and shared positioned-slice
  storage (`@orkestrel/infer`'s `.orkestrel/infer/research/ssd-paging.md`), read on a sealed set (`@orkestrel/infer`'s
  `.orkestrel/infer/research/clustering-moe.md`; `3 to 4 hours` after `@orkestrel/infer`'s Step 8 runtime MoE and
  pager foundation lands).
- **15.** **Tiny custom micro-models (<10M parameters) trained from scratch** (Step 9, consumer-triggered
  after `0.0.1`): initialize and train bespoke small task-specific micro-models (<10M parameters)
  from random weights with `AdamW` in pure TypeScript over step 4's backward pass (`Muon` permanently
  excluded on anisotropic inputs per `math-physics-frontiers.md` `P7`), offering both standard `SwiGLU`
  GGUF export and a 6-scalar layerwise `Safe [3/2]` Padé rational activation (`>= 3`-seed equality bar on
  sharp numerical inequality strata) runnable on Node and Chromium WebGPU — keeping general 135M–1B+ LLM
  pretraining from scratch out of scope.
- **16.** **Checked self-correction loop** (after infer and train publish and item 6 lands): generate candidate
  answers from the model, check them through `@orkestrel/reason`, refit from the pinned base with `countFlips`
  plus item 20 betting `e`-processes (`alpha = 0.05` early reject) and sealed keep-sets in `Finetuner`, and
  accept or discard each round against a fresh sealed set (`@orkestrel/infer`'s `.orkestrel/infer/research/editing.md`;
  `2 to 3 hours` per round).
- **17.** **Large-base `4B–9B+` LISA disk/OPFS overlay spill & triggered full-FT/recipe-selector work** (post-v1):
  spill inactive layer weights to disk or Chromium OPFS during `4B–9B+` LISA fine-tuning (`@orkestrel/infer`'s
  `.orkestrel/infer/research/ssd-paging.md`, paired with item `13` / `@orkestrel/infer` item `21`; keep exact
  `F32` / `BF16` `SR` overlays and exclude Kahan 2-`BF16` as a redundant third path), and keep automatic
  recipe-choosing / full-model fine-tuning beyond Step 4's LoRA and surgical/LISA `Finetuner` deferred until
  concrete downstream consumer or `<10M` scratch needs trigger them.
- **18.** **Opt-in seeded stochastic rounding in `Q8_0` `mergeGGUF` & real-model `BF16` LISA re-read**
  (Step 7a, `1 to 1.5 hours`, after `@orkestrel/infer` item `33`): expose `stochastic: true` in `encodeQ80Values` /
  `mergeGGUF` (exact zero-delta preservation; removed if nearest already recovers `>= 95%` of `F32` merge gain)
  and re-run Step 4's `SmolLM2-135M` `BF16` LISA fit under `#33` (`>= 0.650` reword, `>= 15/16` prompts);
  keep Track B importance-sampled LISA triggered only if `BF16` `SR` leaves a gap against LoRA.
  **Ruling (D108, 2026-12-03):** `FinetunerSectionOptions` forwards `#33`'s opt-in `stochastic?: boolean` and
  `seed?: number` (default `stochastic: false`) with single-read validation into `TrainPlan.section`. The
  **`Q8_0` `mergeGGUF` SR half is PRUNED** on empirical evidence from `studies/generators/rehearseQ80.ts`: on real
  `SmolLM2-135M` full-scale merge (`overallCount = 28`, `heldOutCount = 8` on `shipment` + `permit`), deterministic
  nearest already achieves lower NLL than `F32` on both splits (`overall` `nearestRecovery = 1.5964`, `1.8713` vs
  `2.6106` over base `3.8504`, `17/28` exact; `heldOut` `nearestRecovery = 1.6557`, `2.5589` vs `3.5716` over base
  `5.1160`, `4/8` exact; both `>= 0.95`, `verdict: PRUNE`), while synthetic `0.3%` updates (`zeroDeltaChangedBytes = 0`,
  single-seed `0.9840` vs nearest `0.0580`) and attenuated `0.05x` merges (`overall` SR `0.9194` vs nearest `0.0216`;
  `heldOut` SR `0.8897` vs nearest `-0.0330`) confirm the mechanism for sub-LSB regimes; `encodeQ80Values` and
  `mergeGGUF` remain unchanged. On the live `SmolLM2-135M` `BF16` LISA re-read in `studies/generators/rehearseLisa.ts`
  (24 steps / 2 rotations, `seed: seal.seed`), the baseline read `sliceReword: 0.285226`, `shipReword: 0.269477`,
  `promptsExact: 13/16`, deterministic `rne` read `sliceReword: 0.590492`, `shipReword: 0.602991`,
  `promptsExact: 13/16`, `permitNeg: 0`, and MixHash `stochastic: true` measured `sliceReword: 0.540575`,
  `shipReword: 0.589255`, `promptsExact: 13/16`, `permitNeg: 0` (`verdict: TRIGGER_TRACK_B`, missing `>= 0.650`
  reword and `>= 15/16` prompts), confirming few-rotation LISA suffers dither variance rather than underflow and
  leaving a gap against LoRA — **Track B importance-sampled LISA is marked triggered** (held in Track B until
  scheduled).
- **19.** **Uncancelled Empirical-Fisher `traceSections`** (Step 7a, `1.5 to 2 hours`): accumulate per-example
  squared gradient norms `F = sum_i ||g_i||_2^2` alongside `M = ||sum_i g_i||_2^2` and coherence `M / (N * F)`
  in `[0, 1]` inside `traceSections`, eliminating opposite-polarity cancellation with zero stored gradients.
- **20.** **Anytime betting `e`-process early rejection & Venn–Abers ambiguity width** (Step 7a, `2.5 to 3.5 hours`):
  add a sequential betting `e`-process companion to `countFlips` (`calibrateAdapter` `earlyStop: true`, rejecting
  `0.15`-rate bad scales within `<= 40` mean rows while keeping all `160` rows for safety acceptance), and pair
  Venn–Abers `[p_0, p_1]` ambiguity width with `fitCalibration` / `Head` (`width` abstention must beat Platt-margin
  and shuffled controls on top 20% widest intervals or be removed).
  **Ruling (D108, 2026-12-03):** the betting half ships as `wager?: FlipWagerOptions` on `calibrateAdapter`
  (one-word grouped option replacing `earlyStop`), `advanceFlipWager`, `isFlipWager`, `isFlipWagerOptions`, and
  `FLIP_WAGER_RATE` / `FLIP_WAGER_ALPHA` / `FLIP_WAGER_BATCH` / `FLIP_WAGER_INITIAL`, gated by
  `studies/generators/rehearseWager.ts` (`GO`: null Ville reject rate `0.0252 <= 0.05`, `0.15`-rate power `0.9999`,
  mean `24.47` rows to reject). The Venn–Abers width half is **PRUNED** on empirical evidence:
  `studies/generators/rehearseVenn.ts` returns `PRUNE` on all three regimes (SmolLM2 cross-domain
  `bootLower95: 0`, `z: -0.013`; SmolLM2 held split `bootLower95: -0.0625`, `z: 1.37 < 2`; synthetic OOD
  `bootLower95: -0.0625`, `z: -0.35`), so width abstention never beat the Platt-margin and shuffled controls.
  `HeadRecord`, `fitCalibration`, and `Head` stay unchanged, and no Venn–Abers width enters `src/`.
- **21.** **Training bottleneck telemetry names & quality collection** (Step 6a runtime hook alongside `@orkestrel/infer` item `30`, then Step 7a quality metrics; `1 to 1.5 hours` total): add `metric` (`[name: TrainMetricName, value: number]`) to the existing `FinetunerEventMap`, emitted only when `emitter.count('metric') > 0` (`< 1 ns` off-path), and keep `trace` exclusively for causal attribution in `traceHead` and `traceSections`. Forward rotation/step timings, `ECE`, `Brier`, Venn–Abers prune verdict, `e`-values, Empirical-Fisher norms, and `diffWeights` spectral metrics through `metric` into `studies/collectBottlenecks.ts`. `tests/services/ollama/finetune.test.ts` runs under `service:ollama`, and no separate `test:studies:live` script is added.
