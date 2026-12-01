# Checkpoint

How do the GGUF v3 checkpoint codec and host checkpoint stores admit, persist, transition, or refuse training checkpoints?

## Reading

- Each row is one rule: all non-blank condition cells must match for the row to fire.
- Blank condition cells impose no restriction on that column.
- `holds` rows describe implemented behavior verified against `'ruled'` and `'today'`.
- `owed <unit>` rows record target behavior not yet delivered; `out` rows are retired.

## Axes

| column  | part      | from                                                                                                                                                                       |
| ------- | --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| surface | condition | `codec` or `store`                                                                                                                                                         |
| mode    | condition | `Checkpoint.mode` (`adapter` or `section`)                                                                                                                                 |
| fold    | condition | `orkestrel.checkpoint.fold` presence (`present` or `omitted`)                                                                                                              |
| format  | condition | GGUF v3 structure checked by `readCheckpointGGUF` (`valid`, `badHeader`, `badType`, `badVersion`, `missingMoment`, `badDtype`, `shapeMismatch`, `badCounter`, `nonFinite`) |
| binding | condition | expected resume digest check (`matched`, `wrongBase`, `wrongDataset`)                                                                                                      |
| backend | condition | host store implementation (`file` for `FileCheckpointStore` or `indexeddb` for `IndexedDBCheckpointStore`)                                                                 |
| from    | condition | prior entry presence in store (`absent` or `stored`)                                                                                                                       |
| event   | condition | `CheckpointStoreInterface` operation (`save`, `load`, `has`, `list`, `remove`, `clear`)                                                                                    |
| idState | condition | checkpoint id shape checked by `isCheckpointId` (`valid`, `empty`, `traversal`, `slash`, `unsafe`)                                                                         |
| signal  | condition | `AbortSignal` state (`active` or `aborted`)                                                                                                                                |
| to      | outcome   | post-operation entry presence in store (`absent` or `stored`)                                                                                                              |
| outcome | outcome   | operation outcome (`admitted`, `FORMAT`, `BINDING`, `saved`, `loaded`, `missing`, `present`, `absent`, `listed`, `removed`, `cleared`, `ARGUMENT`, `ABORT`)                |

## Codec admission

| id           | surface | mode               | fold               | format                                     | binding                              | outcome  | why                                                                                                                       | state | today |
| ------------ | ------- | ------------------ | ------------------ | ------------------------------------------ | ------------------------------------ | -------- | ------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| checkpoint-1 | codec   | adapter \| section | present \| omitted | valid                                      | matched                              | admitted | Admits an adapter or section GGUF checkpoint with fold present or omitted when format is valid and resume bindings match. | holds |       |
| checkpoint-2 | codec   | adapter \| section | present \| omitted | badHeader \| badType \| badVersion         | matched \| wrongBase \| wrongDataset | FORMAT   | Refuses a malformed GGUF header, wrong general type, or unsupported checkpoint version with FORMAT before binding checks. | holds |       |
| checkpoint-3 | codec   | adapter \| section | present \| omitted | missingMoment \| badDtype \| shapeMismatch | matched \| wrongBase \| wrongDataset | FORMAT   | Refuses a missing Adam moment tensor, non-F32 tensor dtype, or mismatched triple shape with FORMAT.                       | holds |       |
| checkpoint-4 | codec   | adapter \| section | present \| omitted | badCounter \| nonFinite                    | matched \| wrongBase \| wrongDataset | FORMAT   | Refuses negative or fractional counters or non-finite tensor or seed values with FORMAT.                                  | holds |       |
| checkpoint-5 | codec   | adapter \| section | present \| omitted | valid                                      | wrongBase \| wrongDataset            | BINDING  | Refuses a valid GGUF checkpoint whose base or dataset digest mismatches expected resume bindings with BINDING.            | holds |       |

## Store lifecycle

| id            | surface | backend           | from             | event                                          | idState                               | signal  | to     | outcome  | why                                                                                                          | state | today |
| ------------- | ------- | ----------------- | ---------------- | ---------------------------------------------- | ------------------------------------- | ------- | ------ | -------- | ------------------------------------------------------------------------------------------------------------ | ----- | ----- |
| checkpoint-6  | store   | file \| indexeddb | absent           | save \| load \| has \| list \| remove \| clear |                                       | aborted | absent | ABORT    | Aborts any store operation on an absent entry when the abort signal is already aborted and leaves it absent. | holds |       |
| checkpoint-7  | store   | file \| indexeddb | stored           | save \| load \| has \| list \| remove \| clear |                                       | aborted | stored | ABORT    | Aborts any store operation on a stored entry when the abort signal is already aborted and leaves it stored.  | holds |       |
| checkpoint-8  | store   | file \| indexeddb | absent           | save \| load \| has \| remove                  | empty \| traversal \| slash \| unsafe | active  | absent | ARGUMENT | Refuses empty, traversal, slash, or unsafe checkpoint identifiers on an absent entry with ARGUMENT.          | holds |       |
| checkpoint-9  | store   | file \| indexeddb | stored           | save \| load \| has \| remove                  | empty \| traversal \| slash \| unsafe | active  | stored | ARGUMENT | Refuses empty, traversal, slash, or unsafe checkpoint identifiers on a stored entry with ARGUMENT.           | holds |       |
| checkpoint-10 | store   | file \| indexeddb | absent \| stored | save                                           | valid                                 | active  | stored | saved    | Saves a checkpoint under a valid identifier atomically so the entry transitions to stored.                   | holds |       |
| checkpoint-11 | store   | file \| indexeddb | absent           | load                                           | valid                                 | active  | absent | missing  | Returns missing when loading an absent checkpoint under a valid identifier.                                  | holds |       |
| checkpoint-12 | store   | file \| indexeddb | stored           | load                                           | valid                                 | active  | stored | loaded   | Loads the persisted checkpoint bytes when the entry is stored under a valid identifier.                      | holds |       |
| checkpoint-13 | store   | file \| indexeddb | absent           | has                                            | valid                                 | active  | absent | absent   | Reports absent when checking presence for an absent checkpoint under a valid identifier.                     | holds |       |
| checkpoint-14 | store   | file \| indexeddb | stored           | has                                            | valid                                 | active  | stored | present  | Reports present when checking presence for a stored checkpoint under a valid identifier.                     | holds |       |
| checkpoint-15 | store   | file \| indexeddb | absent \| stored | remove                                         | valid                                 | active  | absent | removed  | Removes a checkpoint under a valid identifier cleanly, transitioning stored or absent entries to absent.     | holds |       |
| checkpoint-16 | store   | file \| indexeddb | absent           | list                                           |                                       | active  | absent | listed   | Lists stored checkpoint identifiers while keeping an absent entry absent.                                    | holds |       |
| checkpoint-17 | store   | file \| indexeddb | stored           | list                                           |                                       | active  | stored | listed   | Lists stored checkpoint identifiers including the stored entry.                                              | holds |       |
| checkpoint-18 | store   | file \| indexeddb | absent \| stored | clear                                          |                                       | active  | absent | cleared  | Clears every stored checkpoint entry, transitioning any stored or absent entry to absent.                    | holds |       |
