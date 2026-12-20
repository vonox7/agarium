/** Successive halving. "train" is additional generations, not a restart. */
export interface Round { count: number; train: number; games: number }
export const plans: Record<string, Round[]> = {
  Quick: [{ count: 8, train: 3, games: 6 }, { count: 2, train: 4, games: 24 }],
  Balanced: [{ count: 32, train: 3, games: 6 }, { count: 8, train: 4, games: 12 }, { count: 2, train: 3, games: 24 }],
  Broad: [{ count: 100, train: 3, games: 6 }, { count: 20, train: 4, games: 12 }, { count: 4, train: 3, games: 24 }],
};

export function invalidPlan(plan: Round[]): string {
  const within = (n: number, min: number, max: number) => Number.isInteger(n) && n >= min && n <= max;
  if (!within(plan.length, 1, 4)) return 'Choose one to four rounds.';
  for (const [i, r] of plan.entries()) {
    if (!within(r.count, 2, 128)) return 'Use 2–128 starts in each round.';
    if (i && r.count >= plan[i - 1].count) return 'Each round must keep fewer starts than the previous one.';
    if (!within(r.train, 1, 20)) return 'Train for 1–20 more generations per round.';
    if (!within(r.games, 2, 96)) return 'Use 2–96 test games per start.';
  }
  return '';
}

export interface Result { id: number; ratio: number; se: number }
interface Entrant { id: number; save: string }
export interface Search {
  plan: Round[];
  batch: number;
  seed: number;
  // Only keep checkpoints for contenders still capable of advancing.
  pending: Entrant[];
  advancing: Entrant[];
  rankings: Result[][];
  trained: number;
  elapsed: number;
}
export interface Winner { id: number; plan: Round[]; rankings: Result[][]; elapsed: number; batch: number }

export function newSearch(plan: Round[], batch: number, seed: number, initialize: (seed: number) => string): Search {
  const issue = invalidPlan(plan);
  if (issue) throw new Error(issue);
  const pending = Array.from({ length: plan[0].count }, (_, i) => ({ id: i + 1, save: initialize(seed + i) }));
  return { plan, batch, seed, pending, advancing: [], rankings: [[]], trained: 0, elapsed: 0 };
}

export function nextStep(s: Search) {
  const index = s.rankings.length - 1;
  const round = s.plan[index];
  const gen = s.plan.slice(0, index).reduce((n, r) => n + r.train, 0) + s.trained;
  const testing = s.trained === round.train;
  // Above the training seed range. All contenders in a round share the same
  // test maps. Normal lab tests use a separate range for winner validation.
  const seed = 2_000_000_000_000_000 + s.seed * 1000 + index * 100;
  return { entrant: s.pending[0], index, gen, testing, games: testing ? round.games : s.batch, seed };
}

/** The last test of a round promotes the top k with full Adam state/history.
 * The final round leaves one pending checkpoint and returns its identity. */
export function rank(s: Search, score: Pick<Result, 'ratio' | 'se'>): Winner | null {
  const i = s.rankings.length - 1;
  const entrant = s.pending.shift()!;
  const board = s.rankings[i];
  board.push({ id: entrant.id, ratio: score.ratio, se: score.se });
  board.sort((a, b) => b.ratio - a.ratio || a.id - b.id);
  const keep = s.plan[i + 1]?.count ?? 1;
  const available = new Map([...s.advancing, entrant].map(e => [e.id, e]));
  s.advancing = board.slice(0, keep).map(r => available.get(r.id)!);
  s.trained = 0;
  if (s.pending.length) return null;
  s.pending = s.advancing;
  s.advancing = [];
  if (i + 1 < s.plan.length) {
    s.rankings.push([]);
    return null;
  }
  return { id: s.pending[0].id, plan: s.plan, rankings: s.rankings, elapsed: s.elapsed, batch: s.batch };
}

export interface Pace { train: number; test: number }
/** Times are measured in seconds per wave of parallel games. Each batch
 * must wait for its slowest worker, including a partially filled last wave. */
export function budget(plan: Round[], batch: number, workers: number, pace: Pace, search?: Search) {
  const trainSeconds = Math.ceil(batch / workers) * pace.train;
  let total = 0, done = 0, seconds = 0, generations = 0;
  const rows = plan.map((r, i) => {
    const n = search?.rankings[i]?.length ?? 0;
    const partial = i === (search?.rankings.length ?? 0) - 1 ? search!.trained : 0;
    const cost = batch * r.train + r.games;
    const duration = r.train * trainSeconds + Math.ceil(r.games / workers) * pace.test;
    total += cost * r.count;
    done += n * cost + partial * batch;
    seconds += (r.count - n) * duration - partial * trainSeconds;
    generations += r.train;
    return { generations, games: r.count * cost, seconds: duration * r.count };
  });
  return { rows, total, done, seconds: Math.max(0, seconds), generations };
}
