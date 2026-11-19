# @orkestrel/train

> A host-agnostic TypeScript trainer that fits and calibrates frozen-feature decision heads over
> the features of an `@orkestrel/learn` backbone, offline and in batch, and writes the GGUF head
> files its judge loads.

The package fits a binary head for one category of rows, or a head over every candidate key of a
question, on features an `@orkestrel/learn` backbone embeds. It chooses the L2 strength by
cross-validation, calibrates on a held fold the fit never read, and reports each label's AUC and
an operating table, leaving the cutoff to you. `@orkestrel/train` runs on any host;
`@orkestrel/train/server` adds NDJSON row files and head-file writes, and
`@orkestrel/train/browser` reads rows from a `Blob` or a stream and hands the head back as a
`File`.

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
