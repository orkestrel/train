# Adapter format

How do PEFT-to-GGUF LoRA bijection and streaming weight merges admit, permute, stream, or refuse adapters across decoder families, formats, bindings, and abort signals?

## Reading

Read each rule row by the following invariants:

- Each row is one rule: all non-blank condition cells must match for the row to fire.
- Blank condition cells impose no restriction on that column.
- `holds` rows describe implemented behavior verified against `'ruled'` and `'today'`.
- `owed <unit>` rows record target behavior not yet delivered; `out` rows are retired.

## Axes

The following table declares every condition and outcome column used in this matrix:

| column  | part      | from                                                                                                             |
| ------- | --------- | ---------------------------------------------------------------------------------------------------------------- |
| surface | condition | `bijection` or `merge`                                                                                           |
| family  | condition | decoder family and head layout (`llama`, `equal` for equal-head Qwen3.5, `grouped` for grouped 4B Qwen3.5 heads) |
| prefix  | condition | PEFT tensor prefix (`canonical` for the family's standard prefix, `alias` for the alternate prefix)              |
| option  | condition | `adapter_config.json` option mode (`standard`, `rslora`, `dora`, `bias`, `other`)                                |
| format  | condition | streaming merge target container (`safetensors` or `gguf`)                                                       |
| scale   | condition | effective merge scale (`zero` or `active`)                                                                       |
| binding | condition | base compatibility check (`matched` or `mismatched`)                                                             |
| signal  | condition | `AbortSignal` state (`active` or `aborted`)                                                                      |
| outcome | outcome   | operation outcome (`exact`, `permuted`, `UNSUPPORTED`, `BINDING`, `identical`, `merged`, `ABORT`)                |

## Bijection

The following table rules PEFT-to-GGUF conversion across decoder families, tensor prefixes, and PEFT options:

| id              | surface   | family                    | prefix             | option                          | outcome     | why                                                                                                                                     | state | today |
| --------------- | --------- | ------------------------- | ------------------ | ------------------------------- | ----------- | --------------------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| adapterFormat-1 | bijection | llama \| equal \| grouped | canonical \| alias | rslora \| dora \| bias \| other | UNSUPPORTED | Refuses rslora, dora, non-none bias, or non-LoRA PEFT options with UNSUPPORTED across every family and prefix.                          | holds |       |
| adapterFormat-2 | bijection | llama                     | alias              | standard                        | BINDING     | Refuses the alias Qwen3.5 prefix on llama with BINDING under standard PEFT options.                                                     | holds |       |
| adapterFormat-3 | bijection | llama                     | canonical          | standard                        | exact       | Preserves llama LoRA weights bit-for-bit under the canonical prefix and standard PEFT options.                                          | holds |       |
| adapterFormat-4 | bijection | equal                     | canonical \| alias | standard                        | exact       | Preserves equal-head Qwen3.5 LoRA weights bit-for-bit under canonical or alias prefix and standard PEFT options.                        | holds |       |
| adapterFormat-5 | bijection | grouped                   | canonical \| alias | standard                        | permuted    | Permutes grouped Qwen3.5 value heads invertibly under canonical or alias prefix and standard PEFT options, preserving round-trip bytes. | holds |       |

## Streaming merge

The following table rules streaming adapter merges into safetensors and GGUF base containers:

| id              | surface | format              | scale          | binding               | signal  | outcome   | why                                                                                                                          | state | today |
| --------------- | ------- | ------------------- | -------------- | --------------------- | ------- | --------- | ---------------------------------------------------------------------------------------------------------------------------- | ----- | ----- |
| adapterFormat-6 | merge   | safetensors \| gguf | zero \| active | matched \| mismatched | aborted | ABORT     | Aborts streaming safetensors or GGUF merge when the abort signal is aborted.                                                 | holds |       |
| adapterFormat-7 | merge   | safetensors \| gguf | zero \| active | mismatched            | active  | BINDING   | Refuses streaming safetensors or GGUF merge with BINDING when binding is mismatched and signal is active.                    | holds |       |
| adapterFormat-8 | merge   | safetensors \| gguf | zero           | matched               | active  | identical | Streams safetensors or GGUF base weights unchanged when scale is zero, binding is matched, and signal is active.             | holds |       |
| adapterFormat-9 | merge   | safetensors \| gguf | active         | matched               | active  | merged    | Merges LoRA deltas into targeted safetensors or GGUF weights when scale is active, binding is matched, and signal is active. | holds |       |
