Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the training half of a finished pair; `@orkestrel/infer`'s
`ROADMAP.md` carries the runtime half and the order between them. Decision heads, their calibration,
the threaded fit, and training rows from Agent's judgments are in place. Every item holds `@orkestrel/infer`'s
`.orkestrel/infer/tenets.md`.

Step 2 (item 1, `learn-step2-closed`), Step 3 (`7f0bea4`, `VERDICT: PASS`), Step 4 (`5a2d038`, `VERDICT: PASS`; closing items 2, 3, 4, 5, 8, 11a, 12, and 14 alongside `@orkestrel/infer` items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23), Step 5 (`50da0e7`, `@orkestrel/train@0.0.1` and `@orkestrel/infer@0.0.1`), Step 6a (`13afbe1`, tag `v0.0.2`), Step 6b Phase 1 (`7ff4db7`, tag `v0.0.3`, alongside `@orkestrel/infer@0.0.3` `c2e77cc`), Release `0.0.4` (`12597d1`, adopting `@orkestrel/infer@^0.0.4` and `@orkestrel/interpret@^0.0.31`, closing items 18, 19, 20, 21, and core `executeCheckedCorrection` plus data hygiene helpers for item 16 and item 6), Release `0.0.5` (`bac857b`, adopting `@orkestrel/infer@^0.0.5` and closing item 13 `3d82c12` for three-dimensional mixture-of-experts adapters), Release `0.0.6` (`e8f2eeb`: `Wave 2A` / `Step 7b-3` closing item 6 `FinQA` outside-data study and item 16 live `executeCheckedCorrection` study alongside `@orkestrel/infer` item 25), and `@orkestrel/train@0.0.7` (`1805776`, tag `v0.0.7`: Phase 6 `2bd9395`, `Wave 3A` local rewrite rules and `Wave 3B` / item 7 local subjective preference judge + `ORPO`/`SimPO` training) are closed and live on npm alongside `@orkestrel/infer@0.0.7` (`793f0f6`). Track B Waves `B0`–`B2` (`69bd3a5`, `a96c611`, `b8bf13b`) added the fresh sealed holdout set (`studies/holdout/`), strict `resolveOptions` test cleanup (`TB-23f`), `#11` 2-adapter settlement (`TB-18b`), `executeCheckedCorrection` balanced real-anchor replay and ordered fallback `recipes`, and frozen-weight `calibrateHead`; adopting `@orkestrel/interpret@^0.0.37` retired the `0.0.33` directional comparator and cross-field label workarounds in `studies/rewrite/helpers.ts` (retaining only membership `any`/`none` polarity checking) and re-sealed `test:studies` (`30/30`). Closed items leave this file without reusing their numbers. `@orkestrel/scaffold@^0.0.159`, `@orkestrel/contract@^0.0.29`, `@orkestrel/infer@^0.0.9`, fleet L0–L7 dependencies, and refreshed guide mirrors align on `main`.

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
  multi-adapter interference loss. Phase 6 (`task-30359`, `studies/preference/results.json`) found that
  `F*` and `P*` are already `96.5%`–`99.8%` orthogonal in weight space, so weight-space thin-QR
  projection did not remove functional `pvNeg = 1` drift, and `exact-stack` (`F* + simpo@1`) kept
  `0/240` negative flips against `F*` while dropping held-out `pairAgreement` from `31/40` (`0.775`
  standalone `simpo`) to `0/40`; Track B `combineAdapters({ orthogonalize: true })` was not shipped
  (`preference-15/16/18/20` were `owed 11` in `tests/fixtures/matrices/preference.md`); Track B baseline
  lock (`2026-12-07`) permanently killed weight-space QR (`TB-18a`), and Wave `B2` completed the bounded
  `TB-18b` joint `F* + P*` composition scratch probe (weighted stack `W(0.25, 4)` caused `21` permit
  negative flips against `F*`, joint SFT `J1`/`J2` caused `21`–`25` permit negative flips against `F*`
  and dropped `shipmentReword` from `1.0` to `0.4`–`0.5`, and shuffled-SFT control `J3` also scored
  `40/40` pairs), settling `#11` on **2 separate adapters** (`f-star.gguf` + `p-star.gguf`) and retiring
  `preference-15/16/18/20` to `out` in `tests/fixtures/matrices/preference.md`.
- **15.** **Tiny custom micro-models (<10M parameters) trained from scratch** (Step 9, consumer-triggered
  after `0.0.1`): initialize and train bespoke small task-specific micro-models (<10M parameters)
  from random weights with `AdamW` in pure TypeScript over step 4's backward pass (`Muon` permanently
  excluded on anisotropic inputs per `math-physics-frontiers.md` `P7`), offering both standard `SwiGLU`
  GGUF export and a 6-scalar layerwise `Safe [3/2]` Padé rational activation (`>= 3`-seed equality bar on
  sharp numerical inequality strata) runnable on Node and Chromium WebGPU — keeping general 135M–1B+ LLM
  pretraining from scratch out of scope.
- **17.** **Large-base `4B–9B+` LISA disk/OPFS overlay spill & triggered full-FT/recipe-selector work** (post-v1):
  spill inactive layer weights to disk or Chromium OPFS during `4B–9B+` LISA fine-tuning (`@orkestrel/infer`'s
  `.orkestrel/infer/research/ssd-paging.md`, paired with closed item `13` / `@orkestrel/infer` item `21`; keep exact
  `F32` / `BF16` `SR` overlays and exclude Kahan 2-`BF16` as a redundant third path), and keep automatic
  recipe-choosing / full-model fine-tuning beyond Step 4's LoRA, surgical/LISA `Finetuner`, and Wave `B2`'s
  ordered fallback `recipes`, `balance`/`ratio` replay, and frozen-weight `calibrateHead` (`b8bf13b`) deferred
  until concrete downstream consumer or `<10M` scratch needs trigger them.
