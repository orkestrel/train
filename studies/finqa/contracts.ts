import { createContract } from '@orkestrel/contract'
import { finqaRawRecordShape } from './shapers.ts'

/** Publishes the `@orkestrel/contract` admission validator for raw FinQA records. */
export const finqaRawRecordContract = createContract(finqaRawRecordShape)
