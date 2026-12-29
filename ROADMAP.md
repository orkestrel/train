Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the training half of a finished pair; `@orkestrel/infer`'s
`ROADMAP.md` carries the runtime half and the order between them. Decision heads, their calibration,
the threaded fit, and training rows from Agent's judgments are in place. Every item holds `@orkestrel/infer`'s
`.orkestrel/infer/tenets.md`.

Step 2 (item 1, `learn-step2-closed`), Step 3 (`7f0bea4`, `VERDICT: PASS`), Step 4 (`5a2d038`, `VERDICT: PASS`; closing items 2, 3, 4, 5, 8, 11a, 12, and 14 alongside `@orkestrel/infer` items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23), Step 5 (`50da0e7`, `@orkestrel/train@0.0.1` and `@orkestrel/infer@0.0.1`), Step 6a (`13afbe1`, tag `v0.0.2`), Step 6b Phase 1 (`7ff4db7`, tag `v0.0.3`, alongside `@orkestrel/infer@0.0.3` `c2e77cc`), Release `0.0.4` (`12597d1`, adopting `@orkestrel/infer@^0.0.4` and `@orkestrel/interpret@^0.0.31`, closing items 18, 19, 20, 21, and core `executeCheckedCorrection` plus data hygiene helpers for item 16 and item 6), Release `0.0.5` (`bac857b`, adopting `@orkestrel/infer@^0.0.5` and closing item 13 `3d82c12` for three-dimensional mixture-of-experts adapters), Release `0.0.6` (`e8f2eeb`: `Wave 2A` / `Step 7b-3` closing item 6 `FinQA` outside-data study and item 16 live `executeCheckedCorrection` study alongside `@orkestrel/infer` item 25), and `@orkestrel/train@0.0.7` (`1805776`, tag `v0.0.7`: Phase 6 `2bd9395`, `Wave 3A` local rewrite rules and `Wave 3B` / item 7 local subjective preference judge + `ORPO`/`SimPO` training) are closed and live on npm alongside `@orkestrel/infer@0.0.7` (`793f0f6`). Track B Waves `B0`–`B2` (`69bd3a5`, `a96c611`, `b8bf13b`, released live in `@orkestrel/train@0.0.8` `e5ac6c3`) added the fresh sealed holdout set (`studies/holdout/`), strict `resolveOptions` test cleanup (`TB-23f`), `#11` 2-adapter settlement (`TB-18b`), `executeCheckedCorrection` balanced real-anchor replay and ordered fallback `recipes`, and frozen-weight `calibrateHead`; `66d552d` adopted `@orkestrel/interpret@^0.0.37`, retired the `0.0.33` directional comparator and cross-field label workarounds in `studies/rewrite/helpers.ts` (retaining only membership `any`/`none` polarity checking), and re-sealed `test:studies` (`30/30`). Closed items leave this file without reusing their numbers. `@orkestrel/scaffold@^0.0.159`, `@orkestrel/contract@^0.0.29`, `@orkestrel/infer@^0.0.9`, fleet L0–L7 dependencies, and refreshed guide mirrors align on `main`. Studies `studies/extraction/` (`v2`, 504 rows) and `studies/symmetry/` (`v3`, 534 rows across symmetric `matched`/`dual`/`revised`/`clean` regimes with number-blind BoW chance audit `0.5833` seen / `0.5833` unseen, `directAdapter` `1.0000`/`0.9762`, `thinkAdapter` `0.9921`/`1.0000`, `STANDS`, `0` caveats) are sealed and verified in `tests/studies/`.

- **9.** When a sealed read isolates a class of error that an adapter fit does not fix, or shows a
  repeating output loop, edit the weights directly and ship the edit as an adapter file (compressed with
  item 11 Gavish–Donoho `SVHT` where full-rank section deltas convert to low-rank adapters), read before
  and after on a sealed set with its negative flips (`@orkestrel/infer`'s
  `.orkestrel/infer/research/models.md`). First step: verify whether `Q8_0` / `Q4_K_M` quantization preserves
  a small edit. Direct edits damage neighbouring answers at scale, so the edit stays an adapter the consumer can drop.
- **11.** **Error-prediction correlation & spectral subspace study** (item `11a` `diffWeights` shipped in Step 4
  `s4-train-harness`): add Gavish–Donoho `SVHT` effective rank and Shuttleworth orthogonal intruder angle to
  `diffWeights` (`options.spectrum`) and test whether spectral/intruder measures predict errors after a
  fit, merge, or edit writes weights its sealed read rejects (`@orkestrel/infer`'s `.orkestrel/infer/research/models.md`).
  Weight-space QR orthogonalization (`TB-18a`, `combineAdapters({ orthogonalize: true })`) was permanently
  killed after Phase 6 (`task-30359`) found `F*` and `P*` already `96.5%`–`99.8%` orthogonal in weight space
  without removing functional drift. Wave `B2` (`b8bf13b`, `TB-18b`) settled composition on **2 separate
  adapters** (`f-star.gguf` + `p-star.gguf`) and retired `preference-15/16/18/20` to `out` in
  `tests/fixtures/matrices/preference.md`.
- **17.** **Automatic recipe selection and full-model fine-tuning (`<= 1B` trigger-gated):**
  `4B–9B+` LISA disk/OPFS overlay spill is permanently closed under `@orkestrel/infer`'s `4B` ceiling
  and `W-MOE-1` kill (`.orkestrel/infer/kills.md`). Keep automatic recipe choosing and full-model fine-tuning
  beyond LoRA, surgical/LISA `Finetuner`, ordered fallback `recipes`, `balance`/`ratio` replay, and
  frozen-weight `calibrateHead` (`b8bf13b`) deferred until a downstream `<= 1B` fit fails ordered `recipes`
  plus `calibrateHead`. (`#15` closed and superseded `2026-12-28` by `16M-Final` `STRONG_PASS` and the
  `1.06B` `flagship` / `~500M` distilled track; `#15` is never reused.)
