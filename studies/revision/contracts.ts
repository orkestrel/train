import type { ContractInterface } from '@orkestrel/contract'
import type { ExtractionDomain } from '../extraction/index.ts'
import type { RevisionWire } from './types.ts'
import {
	booleanShape,
	createContract,
	literalShape,
	nullableShape,
	numberShape,
	objectShape,
} from '@orkestrel/contract'

/** Holds strict JSON Schema contracts used under `SchemaMask` and offline wire validation. */
export const REVISION_WIRE_CONTRACTS: Readonly<
	Record<ExtractionDomain, ContractInterface<RevisionWire>>
> = Object.freeze({
	berth: createContract(
		objectShape({
			abstain: booleanShape(),
			serial: nullableShape(numberShape()),
			reference: nullableShape(numberShape()),
			draft: nullableShape(numberShape()),
			length: nullableShape(numberShape()),
			cargo: nullableShape(literalShape(['general', 'bulk', 'hazard'])),
			pilot: nullableShape(booleanShape()),
		}),
	),
	loan: createContract(
		objectShape({
			abstain: booleanShape(),
			serial: nullableShape(numberShape()),
			reference: nullableShape(numberShape()),
			score: nullableShape(numberShape()),
			ratio: nullableShape(numberShape()),
			years: nullableShape(numberShape()),
			collateral: nullableShape(booleanShape()),
		}),
	),
	lease: createContract(
		objectShape({
			abstain: booleanShape(),
			serial: nullableShape(numberShape()),
			reference: nullableShape(numberShape()),
			income: nullableShape(numberShape()),
			deposit: nullableShape(numberShape()),
			term: nullableShape(numberShape()),
			insured: nullableShape(booleanShape()),
		}),
	),
	shipment: createContract(
		objectShape({
			abstain: booleanShape(),
			serial: nullableShape(numberShape()),
			reference: nullableShape(numberShape()),
			temperature: nullableShape(numberShape()),
			weight: nullableShape(numberShape()),
			zone: nullableShape(literalShape(['domestic', 'regional', 'restricted'])),
			seal: nullableShape(booleanShape()),
		}),
	),
	permit: createContract(
		objectShape({
			abstain: booleanShape(),
			serial: nullableShape(numberShape()),
			reference: nullableShape(numberShape()),
			area: nullableShape(numberShape()),
			noise: nullableShape(numberShape()),
			hours: nullableShape(numberShape()),
			district: nullableShape(literalShape(['industrial', 'commercial', 'historic'])),
			bonded: nullableShape(booleanShape()),
		}),
	),
})
