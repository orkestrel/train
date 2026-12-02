# @orkestrel/train

> A host-agnostic TypeScript trainer that fits and calibrates frozen-feature decision heads over
> the features of an `@orkestrel/infer` backbone, offline and in batch, and writes the GGUF head
> files its judge loads.

The package trains and exports both frozen-feature linear decision heads (`Trainer`) and full LoRA /
surgical LISA section adaptations (`Finetuner`, using `@orkestrel/infer`'s `BackwardInterface`) over
Llama and Qwen3.5 backbones in pure TypeScript without Python. For decision heads, it imports NDJSON
or CSV (`readTrainerCSV`) training rows, preserves `group` identifiers across cross-validation folds,
calibrates on held folds, and writes `orkestrel.*` GGUF head files. For model adaptation, it trains
GGUF LoRA adapters (`mode: 'adapter'`) and full-rank `Section` patches (`mode: 'section'` with LISA
block rotation), converts adapters to and from Hugging Face PEFT safetensors (`ggufToPEFT` /
`peftToGGUF`), streams merged checkpoints (`mergeGGUF` `Q8_0`/`Q4_K`/`BF16`/`F32` and
`mergeSafetensors`), provides resumable GGUF v3 checkpoints (`FileCheckpointStore` and
`IndexedDBCheckpointStore`), traces head errors, rankable sections, and negative flips (`traceHead` /
`traceSections` / `countFlips`), refits heads (`refitTracedHead`), calibrates adapter scales (`calibrateAdapter`),
combines adapters (`combineAdapters`), and diffs weights (`diffWeights`). `@orkestrel/train` runs on
any host, `@orkestrel/train/server` adds Node worker fitting and file checkpointing/merges, and
`@orkestrel/train/browser` adds Chromium WebGPU `GraphicsBackward` training, IndexedDB checkpoints,
and `Blob`/`File` streaming; `createTrainQueue` schedules background jobs over `@orkestrel/worker`.

## Install

```sh
npm install @orkestrel/train
```

## Guide

See [the `@orkestrel/train` guide](guides/train.md) for the training law, the faces, the method,
the measured costs, and every export.

## Development

```sh
npm install
npm test
```
