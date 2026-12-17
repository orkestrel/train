# Study checkpoint

How do `/scratch-checkpoint` HTTP persistence routes and deterministic study resume resolution handle normal requests, interruptions, corrupt artifacts, and refusal states?

## Reading

Read each rule row by the following invariants:

- Each row is one rule: all non-blank condition cells must match for the row to fire.
- Blank condition cells impose no restriction on that column.
- `holds` rows describe implemented behavior verified against `'ruled'` and `'today'`.
- `owed <unit>` rows record target behavior not yet delivered; `out` rows are retired.

## Axes

The following table declares every condition and outcome column used in this matrix:

| column       | part      | from                                                                                                                        |
| ------------ | --------- | --------------------------------------------------------------------------------------------------------------------------- |
| surface      | condition | `http` or `resume`                                                                                                          |
| mount        | condition | HTTP checkpoint store mount state (`mounted` or `unmounted`)                                                                |
| from         | condition | prior entry presence in checkpoint store (`absent` or `stored`)                                                             |
| event        | condition | HTTP operation (`list`, `clear`, `get`, `head`, `putValid`, `putOversized`, `putMalformed`, `delete`, `badId`, `badMethod`) |
| resume       | condition | explicit resume flag passed to `resolveStudyResumePlan` (`true` or `false`)                                                 |
| checkpoint   | condition | persisted GGUF training checkpoint state on disk (`absent`, `partial`, `final`)                                             |
| adapter      | condition | exported adapter artifact state on disk (`absent`, `valid`, `corrupt`, `mismatched`)                                        |
| metadata     | condition | training binding metadata state on disk (`absent`, `valid`, `corrupt`, `mismatched`)                                        |
| progress     | condition | NDJSON evaluation progress log state on disk (`absent`, `partial`, `complete`, `truncatedTail`, `corruptInterior`)          |
| to           | outcome   | post-request entry presence in checkpoint store (`absent` or `stored`)                                                      |
| status       | outcome   | HTTP response status code (`200`, `204`, `400`, `404`, `405`, `413`, `503`)                                                 |
| stage        | outcome   | next execution stage (`trainFresh`, `trainResume`, `exportOnly`, `evalResume`, `evalDone`, `refuse`)                        |
| progressMode | outcome   | progress initialization mode (`clear`, `loadPartial`, `loadComplete`, `refuse`)                                             |
| action       | outcome   | operational resume action (`execute`, `heal`, `refuse`)                                                                     |

## HTTP checkpoint routing

The following table rules `/scratch-checkpoint` HTTP store transitions and error responses across mounted and unmounted handlers:

| id                 | surface | mount                | from             | event                                                                                           | to     | status | why                                                                                                                | state | today |
| ------------------ | ------- | -------------------- | ---------------- | ----------------------------------------------------------------------------------------------- | ------ | ------ | ------------------------------------------------------------------------------------------------------------------ | ----- | ----- |
| studyCheckpoint-1  | http    | mounted \| unmounted | absent           | badId                                                                                           | absent | 400    | Refuses an invalid or traversal checkpoint identifier on an absent entry with 400 before checking mount state.     | holds |       |
| studyCheckpoint-2  | http    | mounted \| unmounted | stored           | badId                                                                                           | stored | 400    | Refuses an invalid or traversal checkpoint identifier on a stored entry with 400 before checking mount state.      | holds |       |
| studyCheckpoint-3  | http    | unmounted            | absent           | list \| clear \| get \| head \| putValid \| putOversized \| putMalformed \| delete \| badMethod | absent | 503    | Returns 503 when an HTTP request targets an absent entry while the store route is unmounted.                       | holds |       |
| studyCheckpoint-4  | http    | unmounted            | stored           | list \| clear \| get \| head \| putValid \| putOversized \| putMalformed \| delete \| badMethod | stored | 503    | Returns 503 when an HTTP request targets a stored entry while the store route is unmounted.                        | holds |       |
| studyCheckpoint-5  | http    | mounted              | absent           | list                                                                                            | absent | 200    | Lists checkpoint identifiers with 200 when mounted while keeping an absent entry absent.                           | holds |       |
| studyCheckpoint-6  | http    | mounted              | stored           | list                                                                                            | stored | 200    | Lists checkpoint identifiers with 200 when mounted while keeping a stored entry stored.                            | holds |       |
| studyCheckpoint-7  | http    | mounted              | absent \| stored | clear                                                                                           | absent | 204    | Clears stored checkpoints with 204 when mounted and transitions absent or stored entries to absent.                | holds |       |
| studyCheckpoint-8  | http    | mounted              | absent           | get \| head                                                                                     | absent | 404    | Returns 404 on GET or HEAD when mounted and the requested checkpoint entry is absent.                              | holds |       |
| studyCheckpoint-9  | http    | mounted              | stored           | get \| head                                                                                     | stored | 200    | Returns 200 on GET or HEAD when mounted and the requested checkpoint entry is stored.                              | holds |       |
| studyCheckpoint-10 | http    | mounted              | absent \| stored | putValid                                                                                        | stored | 204    | Persists a bounded valid PUT payload with 204 when mounted so absent or stored entries become stored.              | holds |       |
| studyCheckpoint-11 | http    | mounted              | absent           | putOversized                                                                                    | absent | 413    | Refuses an oversized PUT payload on an absent entry with 413 when mounted and leaves it absent.                    | holds |       |
| studyCheckpoint-12 | http    | mounted              | stored           | putOversized                                                                                    | stored | 413    | Refuses an oversized PUT payload on a stored entry with 413 when mounted and preserves the prior checkpoint bytes. | holds |       |
| studyCheckpoint-13 | http    | mounted              | absent           | putMalformed                                                                                    | absent | 400    | Refuses malformed or truncated PUT framing on an absent entry with 400 when mounted and leaves it absent.          | holds |       |
| studyCheckpoint-14 | http    | mounted              | stored           | putMalformed                                                                                    | stored | 400    | Refuses malformed or truncated PUT framing on a stored entry with 400 when mounted and preserves prior bytes.      | holds |       |
| studyCheckpoint-15 | http    | mounted              | absent \| stored | delete                                                                                          | absent | 204    | Deletes a valid checkpoint entry with 204 when mounted so absent or stored entries end absent.                     | holds |       |
| studyCheckpoint-16 | http    | mounted              | absent           | badMethod                                                                                       | absent | 405    | Refuses an unsupported HTTP method on an absent entry with 405 when mounted.                                       | holds |       |
| studyCheckpoint-17 | http    | mounted              | stored           | badMethod                                                                                       | stored | 405    | Refuses an unsupported HTTP method on a stored entry with 405 when mounted.                                        | holds |       |

## Resume resolution

The following table rules `resolveStudyResumePlan` stage, progress-loading mode, and action decisions:

| id                 | surface | resume | checkpoint | adapter               | metadata              | progress        | stage       | progressMode | action  | why                                                                                                             | state | today |
| ------------------ | ------- | ------ | ---------- | --------------------- | --------------------- | --------------- | ----------- | ------------ | ------- | --------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| studyCheckpoint-18 | resume  | false  |            |                       |                       |                 | trainFresh  | clear        | execute | Restarts fresh training and clears progress when resume is disabled even if artifacts remain on disk.           | holds |       |
| studyCheckpoint-19 | resume  | true   |            | corrupt \| mismatched |                       |                 | refuse      | refuse       | refuse  | Refuses resume with refuse across stage, progress, and action when the exported adapter is corrupt or stale.    | holds |       |
| studyCheckpoint-20 | resume  | true   |            | absent \| valid       | corrupt \| mismatched |                 | refuse      | refuse       | refuse  | Refuses resume when training metadata is corrupt or mismatched while adapter is absent or valid.                | holds |       |
| studyCheckpoint-21 | resume  | true   |            | valid                 | absent                |                 | refuse      | refuse       | refuse  | Refuses resume when a valid exported adapter appears without matching verification metadata.                    | holds |       |
| studyCheckpoint-22 | resume  | true   |            | absent                | valid                 |                 | refuse      | refuse       | refuse  | Refuses resume when verified training metadata appears without its exported adapter artifact.                   | holds |       |
| studyCheckpoint-23 | resume  | true   | final      | absent                | absent                |                 | exportOnly  | clear        | execute | Completes adapter export when resume is enabled and a final training checkpoint exists without adapter files.   | holds |       |
| studyCheckpoint-24 | resume  | true   | partial    | absent                | absent                |                 | trainResume | clear        | execute | Resumes training from an intermediate GGUF step checkpoint when resume is enabled and no adapter is exported.   | holds |       |
| studyCheckpoint-25 | resume  | true   | absent     | absent                | absent                |                 | trainFresh  | clear        | execute | Starts fresh training when resume is enabled and checkpoint, adapter, and metadata are all absent.              | holds |       |
| studyCheckpoint-26 | resume  | true   |            | valid                 | valid                 | corruptInterior | refuse      | refuse       | refuse  | Refuses resume when verified adapter and metadata exist alongside a corrupt interior progress log line.         | holds |       |
| studyCheckpoint-27 | resume  | true   |            | valid                 | valid                 | complete        | evalDone    | loadComplete | execute | Skips re-generation and loads complete progress when verified adapter, metadata, and complete log align.        | holds |       |
| studyCheckpoint-28 | resume  | true   |            | valid                 | valid                 | truncatedTail   | evalResume  | loadPartial  | heal    | Heals a single truncated trailing NDJSON line and resumes evaluation when verified adapter and metadata align.  | holds |       |
| studyCheckpoint-29 | resume  | true   |            | valid                 | valid                 | partial         | evalResume  | loadPartial  | execute | Loads cached partial NDJSON progress and resumes remaining evaluation when verified adapter and metadata align. | holds |       |
| studyCheckpoint-30 | resume  | true   |            | valid                 | valid                 | absent          | evalResume  | clear        | execute | Starts evaluation from row zero when verified adapter and metadata exist without prior progress rows.           | holds |       |
