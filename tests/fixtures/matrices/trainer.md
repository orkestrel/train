# Trainer

How do the `Finetuner` execution lifecycle and held-fold adapter calibration admit, resume, abort, or refuse training runs across modes, rotations, hosts, provenance states, and signals?

## Reading

Read each rule row by the following invariants:

- Each row is one rule: all non-blank condition cells must match for the row to fire.
- Blank condition cells impose no restriction on that column.
- `holds` rows describe implemented behavior verified against `'ruled'` and `'today'`.
- `owed <unit>` rows record target behavior not yet delivered; `out` rows are retired.

## Axes

The following table declares every condition and outcome column used in this matrix:

| column      | part      | from                                                                                                        |
| ----------- | --------- | ----------------------------------------------------------------------------------------------------------- |
| surface     | condition | `finetune` for `Finetuner` or `calibrate` for `calibrateAdapter`                                            |
| mode        | condition | fine-tuning target mode (`adapter` or `section`)                                                            |
| rotation    | condition | parameter selection regime (`static` or `lisa`)                                                             |
| host        | condition | backward execution backend (`cpu` or `webgpu`)                                                              |
| resume      | condition | checkpoint resume state (`fresh`, `matching`, `base` mismatch, `dataset` mismatch)                          |
| provenance  | condition | row provenance classification (`clean` or `hosted`)                                                         |
| calibration | condition | held-fold calibration sweep landscape (`safe` when zero-flip exists, `unsafe` when all scales flip)         |
| signal      | condition | lifecycle cancellation or disposal state (`active`, `aborted`, `destroyed`)                                 |
| outcome     | outcome   | operation outcome (`ARGUMENT`, `BINDING`, `ABORT`, `DESTROYED`, `converged`, `resumed`, `safe`, `fallback`) |

## Finetuner admission and execution

The following table rules `Finetuner` configuration admission, checkpoint resume, cancellation, and convergence:

| id         | surface  | mode    | rotation       | host          | resume                               | provenance      | signal                         | outcome   | why                                                                                                                                            | state | today |
| ---------- | -------- | ------- | -------------- | ------------- | ------------------------------------ | --------------- | ------------------------------ | --------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| trainer-1  | finetune | adapter | lisa           | cpu \| webgpu | fresh \| matching \| base \| dataset | clean \| hosted | active \| aborted \| destroyed | ARGUMENT  | Refuses adapter mode paired with LISA section rotation settings with ARGUMENT at configuration time.                                           | holds |       |
| trainer-2  | finetune | adapter | static         | cpu \| webgpu | fresh \| matching \| base \| dataset | hosted          | active \| aborted \| destroyed | ARGUMENT  | Refuses hosted-model provenance rows in adapter mode before step one with ARGUMENT.                                                            | holds |       |
| trainer-3  | finetune | section | static \| lisa | cpu \| webgpu | fresh \| matching \| base \| dataset | hosted          | active \| aborted \| destroyed | ARGUMENT  | Refuses hosted-model provenance rows in section mode before step one with ARGUMENT.                                                            | holds |       |
| trainer-4  | finetune | adapter | static         | cpu \| webgpu | base \| dataset                      | clean           | active \| aborted \| destroyed | BINDING   | Refuses a checkpoint whose base or dataset digest mismatches the adapter run with BINDING before resuming.                                     | holds |       |
| trainer-5  | finetune | section | static \| lisa | cpu \| webgpu | base \| dataset                      | clean           | active \| aborted \| destroyed | BINDING   | Refuses a checkpoint whose base or dataset digest mismatches the section run with BINDING before resuming.                                     | holds |       |
| trainer-6  | finetune | adapter | static         | cpu \| webgpu | fresh \| matching                    | clean           | aborted                        | ABORT     | Aborts an adapter run when the abort signal fires mid-segment with ABORT and leaves no partial checkpoint files.                               | holds |       |
| trainer-7  | finetune | section | static \| lisa | cpu \| webgpu | fresh \| matching                    | clean           | aborted                        | ABORT     | Aborts a section run when the abort signal fires mid-segment with ABORT and leaves no partial checkpoint files.                                | holds |       |
| trainer-8  | finetune | adapter | static         | cpu \| webgpu | fresh \| matching                    | clean           | destroyed                      | DESTROYED | Refuses an adapter run on a destroyed backward backend with DESTROYED.                                                                         | holds |       |
| trainer-9  | finetune | section | static \| lisa | cpu \| webgpu | fresh \| matching                    | clean           | destroyed                      | DESTROYED | Refuses a section run on a destroyed backward backend with DESTROYED.                                                                          | holds |       |
| trainer-10 | finetune | adapter | static         | cpu \| webgpu | fresh                                | clean           | active                         | converged | Runs a fresh adapter fine-tune on clean provenance rows to convergence when the signal is active.                                              | holds |       |
| trainer-11 | finetune | section | static \| lisa | cpu \| webgpu | fresh                                | clean           | active                         | converged | Runs a fresh static or LISA section fine-tune on clean provenance rows to convergence when the signal is active.                               | holds |       |
| trainer-12 | finetune | adapter | static         | cpu \| webgpu | matching                             | clean           | active                         | resumed   | Resumes a matching adapter checkpoint on clean provenance rows bit-for-bit with an uninterrupted run when the signal is active.                | holds |       |
| trainer-13 | finetune | section | static \| lisa | cpu \| webgpu | matching                             | clean           | active                         | resumed   | Resumes a matching static or LISA section checkpoint on clean provenance rows bit-for-bit with an uninterrupted run when the signal is active. | holds |       |

## Adapter calibration

The following table rules held-fold adapter scale selection, cancellation, and disposal:

| id         | surface   | calibration    | signal    | outcome   | why                                                                                                      | state | today |
| ---------- | --------- | -------------- | --------- | --------- | -------------------------------------------------------------------------------------------------------- | ----- | ----- |
| trainer-14 | calibrate | safe           | active    | safe      | Selects a zero-flip safe adapter scale during held-fold calibration when the signal is active.           | holds |       |
| trainer-15 | calibrate | unsafe         | active    | fallback  | Marks calibration unsafe and returns the best fallback scale when every candidate flips a baseline item. | holds |       |
| trainer-16 | calibrate | safe \| unsafe | aborted   | ABORT     | Aborts held-fold adapter calibration with ABORT when the abort signal fires mid-segment.                 | holds |       |
| trainer-17 | calibrate | safe \| unsafe | destroyed | DESTROYED | Refuses held-fold adapter calibration with DESTROYED when the backbone is already destroyed.             | holds |       |
