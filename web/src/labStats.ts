import type { TrainGen, TrainState } from './types';

type GeneHistory = Pick<TrainState, 'current' | 'active' | 'start'> & {
  history: Pick<TrainGen, 'champ' | 'active'>[];
};

/** History stores each bot before its update. The next entry (or the live
 * bot for the newest generation) contains the result, including unit edits. */
export function botAfter(state: GeneHistory, generation: number) {
  const next = state.history[generation];
  return { genes: generation === 0 ? state.start : next?.champ ?? state.current, active: next?.active ?? state.active };
}

/** Compare the two groups' average scores. Averaging individual ratios
 * overweights games with a weak reference and can make both groups look
 * better than each other. Keep both scores from each game together when
 * estimating uncertainty (delta method for a ratio of paired means). */
export function pairedScore(games: readonly { current: number; reference: number }[]) {
  const n = games.length;
  const total = games.reduce((sum, g) => sum + g.reference, 0);
  if (n < 2 || !(total > 0)) throw new Error('Need at least two games and a positive reference score.');
  const ratio = games.reduce((sum, g) => sum + g.current, 0) / total;
  const residuals = games.reduce((sum, g) => sum + (g.current - ratio * g.reference) ** 2, 0);
  const se = Math.sqrt(residuals * n / (n - 1)) / total;
  // A zero spread gives no usable estimate of uncertainty for a proposal.
  return { ratio, se, z: se > 0 ? (ratio - 1) / se : 0 };
}
