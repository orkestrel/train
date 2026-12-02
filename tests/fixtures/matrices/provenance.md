# Provenance

How do row provenance validation and group-preserving fold admission accept or refuse candidate training inputs?

## Reading

Read each rule row by the following invariants:

- Each row is one rule: all non-blank condition cells must match for the row to fire.
- Blank condition cells impose no restriction on that column.
- `holds` rows describe implemented behavior verified against `'ruled'` and `'today'`.
- `owed <unit>` rows record target behavior not yet delivered; `out` rows are retired.

## Axes

The following table declares every condition and outcome column used in this matrix:

| column   | part      | from                                                                                                                                                |
| -------- | --------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| surface  | condition | `provenance` or `fold`                                                                                                                              |
| fields   | condition | provenance required-field presence (`complete`, `missing`, `blank`)                                                                                 |
| marker   | condition | hosted-model marker checked by `checkRowProvenance` (`local`, `anthropic`, `openai`, `google`, `xai`, `claude`, `gpt`, `gemini`, `grok`, `chatgpt`) |
| snapshot | condition | conversation snapshot validity checked by `collectConversationRows` (`valid`, `invalid`)                                                            |
| group    | condition | `TrainerRow.group` shape checked by `isTrainerRow` (`absent`, `valid`, `empty`, `nonstring`)                                                        |
| groups   | condition | distinct group count against requested folds in `assignFolds` (`sufficient`, `insufficient`)                                                        |
| leak     | condition | whether any group spans multiple folds in `checkFolds` (`intact`, `leaked`)                                                                         |
| labels   | condition | whether every head label appears in every fold in `checkFolds` (`covered`, `gap`)                                                                   |
| outcome  | outcome   | admission result (`admitted` or `ARGUMENT`)                                                                                                         |

## Provenance admission

The following table rules conversation snapshot provenance validation:

| id           | surface    | fields                       | marker                                     | snapshot         | outcome  | why                                                                                                               | state | today |
| ------------ | ---------- | ---------------------------- | ------------------------------------------ | ---------------- | -------- | ----------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| provenance-1 | provenance | complete                     | local                                      | valid            | admitted | Admits a valid conversation snapshot with complete local provenance fields and no hosted marker.                  | holds |       |
| provenance-2 | provenance | missing \| blank             | local                                      | valid \| invalid | ARGUMENT | Refuses missing or blank provenance fields with ARGUMENT before reading local snapshots.                          | holds |       |
| provenance-3 | provenance | complete \| missing \| blank | anthropic \| openai \| google \| xai       | valid \| invalid | ARGUMENT | Refuses hosted provider markers anthropic, openai, google, and xai with ARGUMENT before emitting snapshot rows.   | holds |       |
| provenance-4 | provenance | complete \| missing \| blank | claude \| gpt \| gemini \| grok \| chatgpt | valid \| invalid | ARGUMENT | Refuses hosted family markers claude, gpt, gemini, grok, and chatgpt with ARGUMENT before emitting snapshot rows. | holds |       |
| provenance-5 | provenance | complete                     | local                                      | invalid          | ARGUMENT | Refuses an invalid conversation snapshot with ARGUMENT even when provenance fields are complete and local.        | holds |       |

## Group-fold admission

The following table rules group-preserving fold assignment and leakage validation:

| id            | surface | group              | groups       | leak   | labels  | outcome  | why                                                                                                                     | state | today |
| ------------- | ------- | ------------------ | ------------ | ------ | ------- | -------- | ----------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| provenance-6  | fold    | absent \| valid    | sufficient   | intact | covered | admitted | Admits ungrouped or validly grouped rows when distinct groups are sufficient with intact groups and covered labels.     | holds |       |
| provenance-7  | fold    | empty \| nonstring |              |        |         | ARGUMENT | Refuses empty or non-string row group identifiers with ARGUMENT at row admission.                                       | holds |       |
| provenance-8  | fold    | absent \| valid    | insufficient |        |         | ARGUMENT | Refuses group fold assignment with ARGUMENT when distinct groups are insufficient for the requested folds.              | holds |       |
| provenance-9  | fold    | absent \| valid    | sufficient   | leaked |         | ARGUMENT | Refuses a fold assignment with ARGUMENT when distinct groups are sufficient yet a group spans multiple folds as a leak. | holds |       |
| provenance-10 | fold    | absent \| valid    | sufficient   | intact | gap     | ARGUMENT | Refuses a fold assignment with ARGUMENT when distinct groups are sufficient and intact yet a head label has a fold gap. | holds |       |
