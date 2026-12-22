import { createContract } from '@orkestrel/contract'
import { devReadShape, transparencyCardShape } from './shapers.ts'

/** Publishes the structural contract of a transparency card. */
export const TRANSPARENCY_CARD_CONTRACT = createContract(transparencyCardShape)

/** Publishes the contract of one dev-read ledger line. */
export const DEV_READ_CONTRACT = createContract(devReadShape)
