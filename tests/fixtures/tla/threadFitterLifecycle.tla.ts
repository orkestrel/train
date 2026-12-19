// Traces: src/core/fitters/ThreadFitter.ts:67-88
// Traces: src/core/fitters/ThreadFitter.ts:97-144
// Traces: src/core/fitters/ThreadFitter.ts:147-157
// Traces: src/core/fitters/ThreadFitter.ts:197-214
export interface ThreadFitterLifecycleState {
	a: 'idle' | 'running' | 'reading' | 'done'
	b: 'idle' | 'running' | 'reading' | 'done'
	destroyed: boolean
	halted: boolean
	workAfterDestroy: boolean
}

const state: ThreadFitterLifecycleState = {
	a: 'idle',
	b: 'idle',
	destroyed: false,
	halted: false,
	workAfterDestroy: false,
}

export function startFit(actor: 'a' | 'b'): void {
	if (state.destroyed || state.halted) return
	if (actor === 'a') {
		if (state.a !== 'idle') return
		if (state.b === 'running' || state.b === 'reading') return
		state.a = 'running'
		return
	}
	if (state.b !== 'idle') return
	if (state.a === 'running' || state.a === 'reading') return
	state.b = 'running'
}

export function destroyFitter(): void {
	if (state.destroyed) return
	if (state.a === 'reading' || state.b === 'reading') return
	state.destroyed = true
	state.halted = true
}

export function checkAfterYield(actor: 'a' | 'b'): void {
	if (actor === 'a' && state.a !== 'running') return
	if (actor === 'b' && state.b !== 'running') return
	if (state.destroyed) {
		if (actor === 'a') state.a = 'done'
		else state.b = 'done'
		return
	}
	if (actor === 'a') {
		state.a = 'reading'
		return
	}
	state.b = 'reading'
}

export function finishRead(actor: 'a' | 'b'): void {
	if (actor === 'a' && state.a !== 'reading') return
	if (actor === 'b' && state.b !== 'reading') return
	if (state.destroyed) {
		state.workAfterDestroy = true
	}
	if (actor === 'a') {
		state.a = 'done'
		return
	}
	state.b = 'done'
}

export function atMostOneFit(): boolean {
	const aBusy = state.a === 'running' || state.a === 'reading'
	const bBusy = state.b === 'running' || state.b === 'reading'
	return !(aBusy && bBusy)
}

export function noWorkAfterDestroy(): boolean {
	return !state.workAfterDestroy
}
