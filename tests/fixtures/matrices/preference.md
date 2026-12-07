# Preference

How does a preference adapter candidate advance from admitted pairs to a kept file, and what rejects it?

## Reading

Read each rule row by the following invariants:

- Each row is one rule: all non-blank condition cells must match for the row to fire.
- Blank condition cells impose no restriction on that column.
- `holds` rows describe implemented behavior verified against `'ruled'` and `'today'`.
- `owed <unit>` rows record target behavior not yet delivered; `out` rows are retired.

## Axes

The following table declares every condition and outcome column used in this matrix:

| column     | part      | from                                                                     |
| ---------- | --------- | ------------------------------------------------------------------------ |
| phase      | condition | `PreferenceState` before the step                                        |
| rules      | condition | both texts under `scanRewriteRules` (`pass`, `fail`)                     |
| provenance | condition | `checkRowProvenance` on the pair (`local`, `hosted`)                     |
| overlap    | condition | `scanSealedOverlap` on both texts (`clean`, `flagged`)                   |
| repeat     | condition | swapped-order repeat consistency (`steady`, `unsteady`)                  |
| head       | condition | judge bias and control bars (`met`, `unmet`)                             |
| wager      | condition | `calibrateAdapter` flip wager outcome (`safe`, `unsafe`)                 |
| alone      | condition | negative flips, adapter alone against base (`zero`, `some`)              |
| stack      | condition | negative flips, exact stack against `F*` (`zero`, `some`)                |
| orthogonal | condition | negative flips, orthogonalized stack (`absent`, `zero`, `some`)          |
| control    | condition | held-out agreement against base and shuffled arms (`beaten`, `unbeaten`) |
| next       | outcome   | `PreferenceState` after the step                                         |

## Transitions

The following table rules each transition of a preference adapter candidate from `paired` to `kept` or `rejected`:

| id            | phase    | rules | provenance | overlap | repeat   | head  | wager  | alone | stack | orthogonal | control  | next     | why                                                                                  | state   | today |
| ------------- | -------- | ----- | ---------- | ------- | -------- | ----- | ------ | ----- | ----- | ---------- | -------- | -------- | ------------------------------------------------------------------------------------ | ------- | ----- |
| preference-1  | paired   | pass  | local      | clean   |          |       |        |       |       |            |          | chosen   | Admits a pair passing every rule with clean origin and no sealed overlap.            | holds   |       |
| preference-2  | paired   | fail  |            |         |          |       |        |       |       |            |          | rejected | Refuses a pair when either candidate fails a rewrite rule.                           | holds   |       |
| preference-3  | paired   |       | hosted     |         |          |       |        |       |       |            |          | rejected | Refuses a pair carrying a hosted-model attribution marker.                           | holds   |       |
| preference-4  | paired   |       |            | flagged |          |       |        |       |       |            |          | rejected | Refuses a pair overlapping sealed evaluation or keep text.                           | holds   |       |
| preference-5  | chosen   |       |            |         | steady   | met   |        |       |       |            |          | judged   | Accepts the judge once swapped repeat consistency and bias and control bars are met. | holds   |       |
| preference-6  | chosen   |       |            |         | unsteady |       |        |       |       |            |          | rejected | Stops when swapped repeat consistency falls below threshold.                         | holds   |       |
| preference-7  | chosen   |       |            |         | steady   | unmet |        |       |       |            |          | rejected | Stops when swapped repeat consistency holds but a bias or control bar fails.         | holds   |       |
| preference-8  | judged   |       |            |         |          |       |        |       |       |            |          | fitted   | Fits and exports the preference adapter GGUF file.                                   | holds   |       |
| preference-9  | fitted   |       |            |         |          |       | safe   |       |       |            |          | scaled   | Keeps the largest scale cleared by the keep-set wager.                               | holds   |       |
| preference-10 | fitted   |       |            |         |          |       | unsafe |       |       |            |          | rejected | Rejects when zero scales stay safe under the keep-set wager.                         | holds   |       |
| preference-11 | scaled   |       |            |         |          |       |        | zero  |       |            |          | sealed   | Clears the standalone adapter at zero sealed regressions.                            | holds   |       |
| preference-12 | scaled   |       |            |         |          |       |        | some  |       |            |          | rejected | Rejects when the standalone adapter causes sealed regressions.                       | holds   |       |
| preference-13 | sealed   |       |            |         |          |       |        |       | zero  |            |          | stacked  | Clears the exact additive stack at zero sealed regressions.                          | holds   |       |
| preference-14 | sealed   |       |            |         |          |       |        |       | some  | absent     |          | rejected | Rejects when the exact stack flips and orthogonalized merge is absent.               | holds   |       |
| preference-15 | sealed   |       |            |         |          |       |        |       | some  | zero       |          | merged   | Uses orthogonalized merge when only the exact stack flips.                           | owed 11 |       |
| preference-16 | sealed   |       |            |         |          |       |        |       | some  | some       |          | rejected | Rejects when both the exact stack and orthogonalized merge flip.                     | owed 11 |       |
| preference-17 | stacked  |       |            |         |          |       |        |       |       |            | beaten   | kept     | Keeps the stacked candidate when agreement beats the shuffled control arm.           | holds   |       |
| preference-18 | merged   |       |            |         |          |       |        |       |       |            | beaten   | kept     | Keeps the merged candidate when agreement beats the shuffled control arm.            | owed 11 |       |
| preference-19 | stacked  |       |            |         |          |       |        |       |       |            | unbeaten | rejected | Rejects the stacked candidate when agreement fails to beat the shuffled control arm. | holds   |       |
| preference-20 | merged   |       |            |         |          |       |        |       |       |            | unbeaten | rejected | Rejects the merged candidate when agreement fails to beat the shuffled control arm.  | owed 11 |       |
| preference-21 | kept     |       |            |         |          |       |        |       |       |            |          | kept     | Keeps a kept candidate in its terminal kept state.                                   | holds   |       |
| preference-22 | rejected |       |            |         |          |       |        |       |       |            |          | rejected | Keeps a rejected candidate in its terminal rejected state.                           | holds   |       |
