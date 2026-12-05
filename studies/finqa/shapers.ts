import {
	arrayShape,
	numberShape,
	objectShape,
	optionalShape,
	recordShape,
	stringShape,
	unionShape,
} from '@orkestrel/contract'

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
