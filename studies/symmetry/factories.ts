import {
	createExtractionBoundedThinkProvider,
	createExtractionGroundingCheck,
	createExtractionReasonBundle,
	createExtractionScriptedProvider,
} from '../extraction/factories.ts'

/** Creates the `@orkestrel/reason` bundle reused by the `v3` symmetric-template study. */
export const createSymmetryReasonBundle = createExtractionReasonBundle

/** Creates the unlabeled source-evidence `AgentCheckHandler` reused by `v3`. */
export const createSymmetryGroundingCheck = createExtractionGroundingCheck

/** Creates the greedy `SpanMask` think-bounded provider reused by `v3`. */
export const createSymmetryBoundedThinkProvider = createExtractionBoundedThinkProvider

/** Creates the scripted single-reply `ProviderInterface` reused by `v3` offline controls. */
export const createSymmetryScriptedProvider = createExtractionScriptedProvider
