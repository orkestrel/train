import {
	arrayShape,
	integerShape,
	literalShape,
	numberShape,
	objectShape,
	optionalShape,
	stringShape,
} from '@orkestrel/contract'
import {
	FOUNDRY_DATE_PATTERN,
	FOUNDRY_DIGEST_PATTERN,
	FOUNDRY_OPERATIONS,
	FOUNDRY_ORIGINS,
	FOUNDRY_TIERS,
} from './constants.ts'

/** Validates a 64-character lowercase hexadecimal Foundry digest string. */
export const foundryDigestShape = stringShape({ pattern: FOUNDRY_DIGEST_PATTERN })

/** Validates a `YYYY-MM-DD` calendar date string. */
export const foundryIsoDateShape = stringShape({ pattern: FOUNDRY_DATE_PATTERN })

/** Validates a non-empty text field. */
export const foundryNonEmptyTextShape = stringShape({ min: 1 })

/** Validates an explicit SPDX licence descriptor on a Foundry source. */
export const foundryLicenceShape = objectShape({
	identifier: foundryNonEmptyTextShape,
	evidence: foundryNonEmptyTextShape,
	attribution: optionalShape(stringShape()),
})

/** Validates a Foundry dataset provenance source descriptor. */
export const foundrySourceShape = objectShape({
	name: foundryNonEmptyTextShape,
	locator: foundryNonEmptyTextShape,
	digest: foundryDigestShape,
	date: foundryIsoDateShape,
	licence: foundryLicenceShape,
})

/** Validates a Foundry dataset curation transform descriptor. */
export const foundryTransformShape = objectShape({
	operation: literalShape(FOUNDRY_OPERATIONS),
	generator: foundryNonEmptyTextShape,
	version: foundryNonEmptyTextShape,
	date: foundryIsoDateShape,
})

/** Validates a deterministic hygiene defect finding span. */
export const foundryFindingShape = objectShape({
	code: foundryNonEmptyTextShape,
	span: arrayShape(integerShape({ min: 0 }), { min: 2, max: 2 }),
})

/** Validates a Foundry quality admission bar descriptor. */
export const foundryBarShape = objectShape({
	scorer: foundryNonEmptyTextShape,
	version: foundryNonEmptyTextShape,
	config: foundryDigestShape,
	metric: foundryNonEmptyTextShape,
	floor: optionalShape(numberShape()),
	ceiling: optionalShape(numberShape()),
})

/** Validates a single Foundry admission grade rule. */
export const foundryGradeShape = objectShape({
	tier: literalShape(FOUNDRY_TIERS),
	origins: arrayShape(literalShape(FOUNDRY_ORIGINS), { min: 1 }),
	bars: arrayShape(foundryBarShape),
	share: arrayShape(numberShape({ min: 0, max: 1 }), { min: 2, max: 2 }),
})

/** Validates a Foundry evaluation summary entry inside a receipt. */
export const foundryEvaluationShape = objectShape({
	suite: foundryDigestShape,
	rows: integerShape({ min: 0 }),
	score: numberShape(),
	unsafe: numberShape({ min: 0, max: 1 }),
})

/** Validates a per-chunk causal trace entry inside a receipt. */
export const foundryTraceShape = objectShape({
	chunk: foundryDigestShape,
	delta: numberShape(),
	alignment: numberShape(),
})
