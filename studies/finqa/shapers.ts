import type { SchemaDocument } from '@orkestrel/infer'
import type { FinQASchemaMode } from './types.ts'
import {
	arrayShape,
	booleanShape,
	nullShape,
	numberShape,
	objectShape,
	optionalShape,
	recordShape,
	stringShape,
	unionShape,
} from '@orkestrel/contract'
import { FINQA_PROGRAM_OPS } from './constants.ts'

/** Publishes the `@orkestrel/contract` shape validating raw FinQA records in Stage 2 (`Distill`). */
export const finqaRawRecordShape = objectShape(
	{
		id: stringShape({ min: 1 }),
		filename: stringShape({ min: 1 }),
		pre_text: arrayShape(stringShape()),
		post_text: arrayShape(stringShape()),
		table: arrayShape(arrayShape(stringShape())),
		qa: objectShape(
			{
				question: stringShape({ min: 1 }),
				answer: stringShape(),
				exe_ans: unionShape(numberShape(), stringShape()),
				steps: optionalShape(
					arrayShape(
						objectShape(
							{
								op: stringShape({ min: 1 }),
								arg1: stringShape(),
								arg2: stringShape(),
								res: stringShape(),
							},
							{ additionalProperties: true },
						),
					),
				),
				program: stringShape(),
				gold_inds: optionalShape(recordShape(stringShape())),
			},
			{ additionalProperties: true },
		),
	},
	{ additionalProperties: true },
)

/** Publishes the `@orkestrel/contract` shape validating program-first L2 FinQA JSON predictions. */
export const finqaProgramRecordShape = objectShape(
	{
		abstain: booleanShape(),
		op: optionalShape(unionShape(stringShape({ min: 1 }), nullShape())),
		operands: optionalShape(unionShape(arrayShape(numberShape()), nullShape())),
		answer: optionalShape(unionShape(numberShape(), nullShape())),
		reason: optionalShape(unionShape(stringShape(), nullShape())),
	},
	{ additionalProperties: true },
)

/** Builds the constrained-decoding `SchemaDocument` for L2 FinQA (`program-first` includes the missing-source branch). */
export function buildFinQAProgramSchemaDocument(
	mode: FinQASchemaMode = 'program-first',
): SchemaDocument {
	const opEnum = [...FINQA_PROGRAM_OPS]
	if (mode === 'program-first') {
		return {
			oneOf: [
				{
					type: 'object',
					properties: {
						op: { enum: opEnum },
						operands: {
							type: 'array',
							items: { type: 'number' },
							minItems: 1,
							maxItems: 16,
						},
						answer: { type: 'number' },
						abstain: { const: false },
					},
					required: ['op', 'operands', 'answer', 'abstain'],
					additionalProperties: false,
				},
				{
					type: 'object',
					properties: {
						op: { enum: opEnum },
						operands: {
							type: 'array',
							items: { type: 'number' },
							minItems: 1,
							maxItems: 16,
						},
						answer: { type: 'number' },
						abstain: { const: true },
						reason: { const: 'conflict' },
					},
					required: ['op', 'operands', 'answer', 'abstain', 'reason'],
					additionalProperties: false,
				},
				{
					type: 'object',
					properties: {
						abstain: { const: true },
						reason: { const: 'missing' },
					},
					required: ['abstain', 'reason'],
					additionalProperties: false,
				},
			],
		}
	}
	return {
		oneOf: [
			{
				type: 'object',
				properties: {
					abstain: { const: true },
					reason: { type: 'string' },
				},
				required: ['abstain', 'reason'],
				additionalProperties: false,
			},
			{
				type: 'object',
				properties: {
					abstain: { const: false },
					op: { enum: opEnum },
					operands: {
						type: 'array',
						items: { type: 'number' },
						minItems: 1,
						maxItems: 4,
					},
					answer: { type: 'number' },
				},
				required: ['abstain', 'op', 'operands'],
				additionalProperties: false,
			},
		],
	}
}
