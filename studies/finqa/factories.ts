import type {
	AgentCheckHandler,
	FunnelGateInput,
	FunnelGateInterface,
	FunnelVerdict,
} from '@orkestrel/agent'
import type {
	FinQAProgramRecord,
	FinQASourceOnlyGateOptions,
	FinQASourceOnlyOptions,
} from './types.ts'
import { isRecord, pickDefined } from '@orkestrel/contract'
import {
	extractFinQAJsonObject,
	extractFinQAPromptText,
	verifyFinQASourceOnlyRecord,
} from './helpers.ts'

/**
 * Creates a `@orkestrel/agent` `AgentCheckHandler` enforcing L2 FinQA `SourceOnly`
 * source-body grounding and `@orkestrel/reason` execution consistency.
 */
export function createFinQASourceOnlyCheck(
	prompt: string,
	options?: FinQASourceOnlyOptions,
): AgentCheckHandler<FinQAProgramRecord> {
	return (value) => {
		if (!isRecord(value)) return ['invalid_json']
		const verified = verifyFinQASourceOnlyRecord(prompt, value, options)
		return verified.valid ? true : verified.faults
	}
}

/**
 * Creates a `@orkestrel/agent` `FunnelGateInterface` enforcing L2 FinQA `SourceOnly`
 * verification across multi-stage escalation (`conflict` on terminal or confirmed abstention,
 * `refuse` on uncorroborated upstream abstention or invalid records, `accept` on grounded match).
 * Under `ignoreStatedAnswer`, an accepted record carries `content` whose `answer` is the
 * `@orkestrel/reason` executed value, so a consumer never receives the model's drifted stated answer.
 */
export function createFinQASourceOnlyGate(
	options?: FinQASourceOnlyGateOptions,
): FunnelGateInterface {
	return {
		async check(input: FunnelGateInput, signal: AbortSignal): Promise<FunnelVerdict> {
			void signal
			const parsed = extractFinQAJsonObject(input.result.content)
			if (parsed === undefined) {
				return { verdict: 'refuse', findings: ['invalid_json'] }
			}
			const promptText = extractFinQAPromptText(input.request.messages)
			const rawSource = options?.explicitSourceText
			const resolvedSource =
				typeof rawSource === 'function' ? rawSource(input.request.messages) : rawSource
			const verifyOptions: FinQASourceOnlyOptions = pickDefined({
				explicitSourceText: resolvedSource,
				scanTextNumbers: options?.scanTextNumbers,
				ignoreStatedAnswer: options?.ignoreStatedAnswer,
				terminalAbstainStage: options?.terminalAbstainStage,
				confirmConflict: options?.confirmConflict,
			})
			const verified = verifyFinQASourceOnlyRecord(promptText, parsed, verifyOptions)
			if (verified.abstained) {
				const terminalStage = options?.terminalAbstainStage ?? 0
				const sourceForConfirm = resolvedSource ?? promptText
				const confirmed =
					input.stage >= terminalStage ||
					(options?.confirmConflict !== undefined &&
						options.confirmConflict(sourceForConfirm, parsed))
				if (confirmed) {
					return { verdict: 'conflict', content: input.result.content }
				}
				return { verdict: 'refuse', findings: ['uncorroborated_abstain'] }
			}
			if (verified.valid) {
				if (options?.ignoreStatedAnswer === true && verified.executed !== undefined) {
					return {
						verdict: 'accept',
						content: JSON.stringify({ ...parsed, answer: verified.executed }),
					}
				}
				return { verdict: 'accept' }
			}
			return { verdict: 'refuse', findings: verified.faults }
		},
	}
}
