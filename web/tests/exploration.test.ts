import { expect, test } from 'bun:test';
import { budget, invalidPlan, newSearch, nextStep, plans, rank, type Search } from '../src/exploration';

test('100 starts train before selection and carry their checkpoints through generations 3, 7 and 10', () => {
  let s = newSearch(plans.Broad, 12, 700, seed => String(seed));
  const seeds = new Set<number>();
  const pace = { train: 1, test: 1 };
  expect(new Set(s.pending.map(e => e.save)).size).toBe(100);
  let games = 0;
  for (;;) {
    // Simulate reloading at every boundary, including the last generation before each cut.
    s = JSON.parse(JSON.stringify(s)) as Search;
    const step = nextStep(s);
    const spent = budget(s.plan, s.batch, 12, pace, s);
    expect(spent.done).toBe(games);
    games += step.games;
    expect(step.entrant.save).toBe(String(699 + step.entrant.id) + '+'.repeat(step.gen));
    if (!step.testing) {
      step.entrant.save += '+';
      s.trained++;
      continue;
    }
    expect(step.gen).toBe([3, 7, 10][step.index]);
    seeds.add(step.seed);
    // Reverse the ordering in round two. A previous lead must not count twice.
    const ratio = step.index === 1 ? 101 - step.entrant.id : step.entrant.id;
    const winner = rank(s, { ratio, se: 0.02 });
    if (!winner) continue;
    expect(winner.rankings.map(board => board.length)).toEqual([100, 20, 4]);
    expect(winner.id).toBe(84);
    expect(s.pending).toEqual([{ id: 84, save: '783++++++++++' }]);
    expect(seeds.size).toBe(3);
    expect(games).toBe(5640);
    expect(budget(s.plan, s.batch, 12, pace, s).seconds).toBe(0);
    break;
  }
});

test('one round, ties and a partly filled final wave', () => {
  const plan = [{ count: 2, train: 2, games: 5 }];
  const s = newSearch(plan, 4, 9, String);
  const estimate = () => budget(plan, 4, 3, { train: 2, test: 1 }, s);
  expect(estimate()).toMatchObject({ total: 26, done: 0, seconds: 20 });
  s.trained = 1;
  expect(estimate()).toMatchObject({ done: 4, seconds: 16 });
  s.trained = 2;
  const tie = { ratio: 1, se: 0.1 };
  expect(rank(s, tie)).toBeNull();
  expect(estimate().seconds).toBe(10);
  s.trained = 2;
  expect(rank(s, tie)?.id).toBe(1);
});

test('plans require real training, enough test games, and a shrinking field', () => {
  for (const plan of Object.values(plans)) expect(invalidPlan(plan)).toBe('');
  const round = plans.Quick[0];
  for (const invalid of [[], [round, round], [{ ...round, train: 0 }], [{ ...round, games: 1 }], [{ ...round, count: 2.5 }]]) {
    expect(invalidPlan(invalid)).not.toBe('');
  }
});
