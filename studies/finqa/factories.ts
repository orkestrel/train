import type {
	AgentCheckHandler,
	FunnelGateInput,
	FunnelGateInterface,
	FunnelVerdict,
	Message,
} from '@orkestrel/agent'
import type { FinQAProgramRecord, FinQASourceOnlyOptions } from './types.ts'
import { isRecord } from '@orkestrel/contract'
import { extractFinQAJsonObject, verifyFinQASourceOnlyRecord } from './helpers.ts'

function resolveFinQAPromptText(messages: readonly Message[]): string {
	for (let i = 0; i < messages.length; i += 1) {
		const message = messages[i]
		if (message !== undefined && message.role === 'user') {
			return message.content
		}
	}
	const head = messages[0]
	return head !== undefined ? head.content : ''
}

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
 */
export function createFinQASourceOnlyGate(options?: FinQASourceOnlyOptions): FunnelGateInterface {
	return {
		async check(input: FunnelGateInput, signal: AbortSignal): Promise<FunnelVerdict> {
			void signal
			const parsed = extractFinQAJsonObject(input.result.content)
			if (parsed === undefined) {
				return { verdict: 'refuse', findings: ['invalid_json'] }
			}
			const promptText = resolveFinQAPromptText(input.request.messages)
			const verified = verifyFinQASourceOnlyRecord(promptText, parsed, options)
			if (verified.abstained) {
				const terminalStage = options?.terminalAbstainStage ?? 0
				const sourceForConfirm = options?.explicitSourceText ?? promptText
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
				return { verdict: 'accept' }
			}
			return { verdict: 'refuse', findings: verified.faults }
		},
	}
}
