import { isTrainerRow } from '@src/core'
import { describe, expect, it } from 'vitest'

describe('isTrainerRow', () => {
	it('accepts a record of string state, string label, and optional non-empty string group', () => {
		expect(isTrainerRow({ state: 'user: hi', label: 'chatter' })).toBe(true)
		expect(isTrainerRow({ state: 'user: hi', label: 'chatter', group: 'conv-1' })).toBe(true)
		expect(isTrainerRow({ label: '', state: '' })).toBe(true)
		expect(isTrainerRow(Object.assign(Object.create(null), { state: 's', label: 'l' }))).toBe(true)
		expect(
			isTrainerRow(Object.assign(Object.create(null), { state: 's', label: 'l', group: 'g-1' })),
		).toBe(true)
	})

	it.each([
		['a missing label', { state: 'user: hi' }],
		['a missing state', { label: 'chatter' }],
		['an extra member', { state: 'user: hi', label: 'chatter', id: 7 }],
		['an extra member beside group', { state: 'user: hi', label: 'chatter', group: 'g1', id: 7 }],
		['an empty group', { state: 'user: hi', label: 'chatter', group: '' }],
		['a numeric group', { state: 'user: hi', label: 'chatter', group: 7 }],
		['an undefined group', { state: 'user: hi', label: 'chatter', group: undefined }],
		['a null group', { state: 'user: hi', label: 'chatter', group: null }],
		['a numeric label', { state: 'user: hi', label: 3 }],
		['a null state', { state: null, label: 'chatter' }],
		['an array', ['user: hi', 'chatter']],
		['a string', 'user: hi'],
		['null', null],
		['undefined', undefined],
		['a class instance', new Map([['state', 's']])],
	])('refuses %s', (_, value) => {
		expect(isTrainerRow(value)).toBe(false)
	})

	it('refuses a record whose accessor throws, without throwing', () => {
		const value = Object.defineProperty({ label: 'chatter' }, 'state', {
			enumerable: true,
			get(): string {
				throw new Error('read')
			},
		})
		const grouped = Object.defineProperty({ state: 's', label: 'chatter' }, 'group', {
			enumerable: true,
			get(): string {
				throw new Error('read')
			},
		})
		expect(isTrainerRow(value)).toBe(false)
		expect(isTrainerRow(grouped)).toBe(false)
	})
})
