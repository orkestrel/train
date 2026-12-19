// Traces: src/core/fitters/SerialFitter.ts:91-94
// Traces: src/core/fitters/SerialFitter.ts:126-145
export interface SerialFitterLifecycleState {
	phase: 'idle' | 'preYield' | 'postYield' | 'stepping' | 'done'
	destroyed: boolean
	steppedAfterDestroy: boolean
}

const state: SerialFitterLifecycleState = {
	phase: 'idle',
	destroyed: false,
	steppedAfterDestroy: false,
}

export function beginStep(): void {
	if (state.phase !== 'idle') return
	if (state.destroyed) return
	state.phase = 'preYield'
}

export function yieldStep(): void {
	if (state.phase !== 'preYield') return
	state.phase = 'postYield'
}

export function destroyFitter(): void {
	if (state.destroyed) return
	if (state.phase === 'stepping') return
	state.destroyed = true
}

export function checkAfterYield(): void {
	if (state.phase !== 'postYield') return
	if (state.destroyed) {
		state.phase = 'done'
		return
	}
	state.phase = 'stepping'
}

export function applyStep(): void {
	if (state.phase !== 'stepping') return
	if (state.destroyed) {
		state.steppedAfterDestroy = true
	}
	state.phase = 'done'
}

export function noStepAfterDestroy(): boolean {
	return !state.steppedAfterDestroy
}
