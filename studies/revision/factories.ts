import type { AgentCheckHandler } from '@orkestrel/agent'
import type { SamplerInterface } from '@orkestrel/infer'
import type { ExtractionDomain, ExtractionNumberScanner } from '../extraction/types.ts'
import type {
	RevisionSamplerInterface,
	RevisionStoreInterface,
	RevisionStoreOptions,
	RevisionWire,
} from './types.ts'
import { checkRevisionWireGrounding } from './helpers.ts'
import { RevisionSampler } from './samplers/RevisionSampler.ts'
import { RevisionStore } from './stores/RevisionStore.ts'

/** Creates the pure-TypeScript reference `RevisionStoreInterface` (`{ overwrite: false }` default). */
export function createRevisionStore(options?: RevisionStoreOptions): RevisionStoreInterface {
	return new RevisionStore(options)
}

/** Creates a telemetry-recording `RevisionSamplerInterface` wrapping `inner`. */
export function createRevisionSampler(inner?: SamplerInterface): RevisionSamplerInterface {
	return new RevisionSampler(inner)
}

/**
 * Creates the unlabeled source-evidence `AgentCheckHandler` backed by `checkRevisionWireGrounding`
 * (`parseRevisionRecord` and live constrained generation share identical partial-document rules).
 */
export function createRevisionGroundingCheck(
	domain: ExtractionDomain,
	documentText: string,
	scan: ExtractionNumberScanner,
): AgentCheckHandler<RevisionWire> {
	return (value) => {
		const checked = checkRevisionWireGrounding(domain, value, documentText, scan)
		return checked.valid ? true : [...checked.messages]
	}
}
