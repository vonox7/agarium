// Compare tab: several strategies in the same games, scored the same way as
// training (time alive, leaderboard place, size; relative to all players).
import { strategies } from './library';
import type { Pool } from './pool';
import { hideTip } from './tips';

export interface CompareHooks {
  pool: Pool;
  openReplay(bytes: Uint8Array): Promise<void>;
  /** Score weights [alive, place, size] (shared with the Train tab). */
  weights(): [number, number, number];
  /** Strategy colour as CSS. */
  color(name: string, kind: string): string;
}

const $ = <T extends HTMLElement = HTMLElement>(s: string): T => document.querySelector<T>(s)!;
const BUILTIN: [string, string][] = [['hunter', 'field'], ['farmer', 'field'], ['coward', 'field'], ['tracker', 'tracker'], ['neural', 'neural'], ['radar', 'radar'], ['radar-base', 'radar'], ['random', 'random']];
const esc = (s: string): string => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');

let H: CompareHooks;
const picked = new Set<string>(JSON.parse(localStorage.getItem('compare') ?? '["hunter","farmer","coward","neural","radar","radar-base"]') as string[]);
let games = 8;
let minutes = 2;
let perStrat = 20;
let running = false;
/** Per strategy: per-game [rel alive, rel place, rel size, raw alive, raw place, raw size]. */
let results = new Map<string, number[][]>();
let order: string[] = [];
let jobs: string[] = [];
let done = 0;
let runId = 0;
let error = '';

export function initCompare(h: CompareHooks): void {
  H = h;
  $('#cmpPick').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-s]');
    if (!b || running) return;
    const s = b.dataset.s!;
    if (picked.has(s)) picked.delete(s); else picked.add(s);
    localStorage.setItem('compare', JSON.stringify([...picked]));
    renderCompare();
  };
  $('#cmpGames').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-g]');
    if (b && !running) { games = +b.dataset.g!; renderCompare(); }
  };
  $('#cmpLen').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-m]');
    if (b && !running) { minutes = +b.dataset.m!; renderCompare(); }
  };
  $('#cmpRun').onclick = () => void run();
  $('#cmpResults').addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-game]');
    if (b) void watch(+b.dataset.game!, b);
  });
}

/** Preselect a strategy (from My strategies) and show the tab. */
export function compareWith(name: string): void {
  picked.add(name);
  localStorage.setItem('compare', JSON.stringify([...picked]));
  renderCompare();
}

function all(): [string, string][] {
  return [...BUILTIN, ...strategies().map((s) => [s.name, s.kind] as [string, string])];
}

export function renderCompare(): void {
  const known = new Set(all().map((s) => s[0]));
  for (const p of [...picked]) if (!known.has(p)) picked.delete(p);
  $('#cmpPick').innerHTML = all()
    .map(([n, k]) => `<button data-s="${esc(n)}" class="${picked.has(n) ? 'on' : ''}" data-tip="**${esc(n)}** · ${k}\n**Click** to ${picked.has(n) ? 'leave it out' : 'add it'}"><span class="dot" style="background:${H.color(n, k)}"></span>${esc(n)}</button>`)
    .join('');
  for (const b of document.querySelectorAll<HTMLElement>('#cmpGames [data-g]')) b.classList.toggle('on', +b.dataset.g! === games);
  for (const b of document.querySelectorAll<HTMLElement>('#cmpLen [data-m]')) b.classList.toggle('on', +b.dataset.m! === minutes);
  const btn = $<HTMLButtonElement>('#cmpRun');
  btn.disabled = running || picked.size < 2;
  btn.textContent = running ? `Playing… ${done} of ${jobs.length} games` : 'Run comparison';
  $('#cmpHint').innerHTML = error ? `<span class="err">Error: ${esc(error)}</span>`
    : picked.size < 2 ? 'Pick at least two strategies.'
    : `${picked.size} strategies × ${perStrat} bots in each game · ${games} games of ${minutes} min, ${Math.min(games, H.pool.size)} at a time`;
  renderResults();
}

async function run(): Promise<void> {
  if (running || picked.size < 2) return;
  const id = ++runId;
  running = true;
  error = '';
  order = all().map((s) => s[0]).filter((n) => picked.has(n));
  const roster = order.map((n) => `${n}:${perStrat}`).join(', ');
  const base = Math.floor(Math.random() * 1e9);
  jobs = Array.from({ length: games }, (_, k) => `seed=${base + k}\nticks=${minutes * 60 * 25}\nroster=${roster}\n`);
  results = new Map();
  done = 0;
  renderCompare();
  await Promise.all(jobs.map(async (job) => {
    try {
      const r = await H.pool.run({ type: 'compare', job });
      if (id !== runId) return;
      for (const line of r.text!.trim().split('\n')) {
        const [label, , nums] = line.split('\t');
        const v = nums.split(' ').map(Number);
        const list = results.get(label) ?? [];
        list.push(v);
        results.set(label, list);
      }
      done++;
      renderCompare();
    } catch (e) {
      if (id === runId) error = e instanceof Error ? e.message : String(e);
    }
  }));
  if (id !== runId) return;
  running = false;
  renderCompare();
}

function renderResults(): void {
  const el = $('#cmpResults');
  if (!results.size) {
    el.innerHTML = '<p class="hint">Every picked strategy plays as the same number of bots in the same games. Scores work like in training: 1.0 = the average player in these games.</p>';
    return;
  }
  const w = H.weights();
  const ws = w[0] + w[1] + w[2] || 1;
  const rows = order.filter((n) => results.has(n)).map((n) => {
    const g = results.get(n)!;
    const totals = g.map((v) => (v[0] * w[0] + v[1] * w[1] + v[2] * w[2]) / ws);
    const mean = totals.reduce((a, b) => a + b, 0) / totals.length;
    const sd = Math.sqrt(totals.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, totals.length - 1));
    const se = totals.length > 1 ? sd / Math.sqrt(totals.length) : 0;
    const raw = [3, 4, 5].map((k) => g.reduce((a, v) => a + v[k], 0) / g.length);
    const kind = all().find((s) => s[0] === n)?.[1] ?? '';
    return { n, kind, mean, se, raw };
  }).sort((a, b) => b.mean - a.mean);
  const hi = Math.max(1.5, ...rows.map((r) => r.mean + r.se)) * 1.05;
  const pct = (v: number) => `${((v / hi) * 100).toFixed(1)}%`;
  el.innerHTML = `
    <table class="cmp">
      <tr><th></th><th>Strategy</th><th class="barh">Score <span class="hint">(bar ± typical error)</span></th><th data-tip="**Time alive**">Alive</th><th data-tip="**Leaderboard place**\n100 = always 1st, 50 = always 2nd">Place</th><th data-tip="**Size**\nShare of the leader’s mass">Size</th></tr>
      ${rows.map((r, i) => `<tr>
        <td class="rk">${i + 1}</td>
        <td><span class="dot" style="background:${H.color(r.n, r.kind)}"></span>${esc(r.n)} <span class="hint">${r.kind}</span></td>
        <td class="barc"><div class="bar1"><i style="width:${pct(r.mean)};background:${H.color(r.n, r.kind)}"></i><s style="left:${pct(Math.max(0, r.mean - r.se))};width:${pct(2 * r.se)}"></s><u style="left:${pct(1)}"></u></div><b>${r.mean.toFixed(2)}</b><span class="hint"> ±${r.se.toFixed(2)}</span></td>
        <td>${(r.raw[0] * 100).toFixed(0)}%</td><td>${(r.raw[1] * 100).toFixed(1)}</td><td>${(r.raw[2] * 100).toFixed(1)}%</td>
      </tr>`).join('')}
    </table>
    <p class="hint">${done} of ${jobs.length} games. The white tick is 1.0, the average player. When two bars’ ± ranges overlap, more games are needed to tell them apart.</p>
    ${!running && jobs.length ? `<div class="labgames"><span class="hint">Watch a game:</span> ${jobs.map((_, k) => `<button data-game="${k}">Game ${k + 1}</button>`).join('')}</div>` : ''}`;
}

async function watch(k: number, b: HTMLButtonElement): Promise<void> {
  const label = b.textContent;
  b.disabled = true;
  b.textContent = 'Recording…';
  try {
    const r = await H.pool.run({ type: 'compareRecord', job: jobs[k] });
    hideTip();
    $('#lab').classList.add('hidden');
    await H.openReplay(r.bytes!);
  } catch (e) {
    error = e instanceof Error ? e.message : String(e);
    renderCompare();
  } finally {
    b.disabled = false;
    b.textContent = label;
  }
}
