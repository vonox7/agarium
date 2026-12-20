import { expect, test } from 'bun:test';
import { botAfter, pairedScore } from '../src/labStats';

test('swapping equally strong sides gives no gain even with uneven games', () => {
  // Averaging per-game ratios would give 1.25 in both directions.
  const result = pairedScore([{ current: 1, reference: 2 }, { current: 2, reference: 1 }]);
  expect(result.ratio).toBe(1);
  expect(result.se).toBeCloseTo(2 / 3);
  expect(result.z).toBe(0);
});

test('common game variation cancels for proportional scores', () => {
  const result = pairedScore([{ current: 2, reference: 1 }, { current: 8, reference: 4 }]);
  expect(result.ratio).toBe(2);
  expect(result.se).toBe(0);
  expect(Number.isFinite(result.z)).toBe(true);
});

test('a zero in one game is safe, a missing reference is not', () => {
  const games = [{ current: 1, reference: 0 }, { current: 2, reference: 2 }];
  expect(pairedScore(games).ratio).toBe(1.5);
  expect(() => pairedScore([games[0], games[0]])).toThrow();
});

test('generation views include the update and the corresponding active units', () => {
  const state = {
    start: [0], current: [2], active: [1, 1],
    history: [{ champ: [0], active: [1, 0] }, { champ: [1], active: [1, 0] }],
  };
  expect(botAfter(state, 0).genes).toEqual([0]);
  expect(botAfter(state, 1)).toEqual({ genes: [1], active: [1, 0] });
  expect(botAfter(state, 2)).toEqual({ genes: [2], active: [1, 1] });
});
