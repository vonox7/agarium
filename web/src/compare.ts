// Compare tab: several strategies in the same games, scored the same way as
// training (life, leaderboard place, size; relative to all players).
import { builtins, strategies } from './library';
import type { Pool } from './pool';
import { setRoute } from './nav';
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
const esc = (s: string): string => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');

/** Auto: stop once the last WINDOW games moved no strategy's average by more than STABLE standard errors. */
const WINDOW = 5;
const STABLE = 1 / 3;
const AUTO_MIN = 10;
const AUTO_MAX = 200;
/** ...for this many finished games in a row (one lucky check is not enough). */
const STREAK = 3;

/** What a chart axis can show, per strategy and game. */
const METRICS: { id: string; label: string; tip: string; fmt: (v: number) => string }[] = [
  { id: 'score', label: 'Score', tip: 'Weighted score (Train tab weights), 1.0 = the average player', fmt: (v) => v.toFixed(2) },
  { id: 'alive', label: 'Life', tip: 'Life (log mass over the game, 0 once eaten), relative to the average player', fmt: (v) => v.toFixed(2) },
  { id: 'place', label: 'Place', tip: 'Leaderboard place (top-heavy), relative to the average player', fmt: (v) => v.toFixed(2) },
  { id: 'size', label: 'Size', tip: 'Share of the leader’s mass, relative to the average player', fmt: (v) => v.toFixed(2) },
  { id: 'pops', label: 'Virus pops', tip: 'Viruses popped per bot (first life)', fmt: (v) => v.toFixed(2) },
];

let H: CompareHooks;
/** Picked strategies (default, set in initCompare: every built-in but tracker and random). */
let picked = new Set<string>();
const savedPicks = localStorage.getItem('compare');
if (savedPicks) picked = new Set(JSON.parse(savedPicks) as string[]);
/** Number of games; 0 = auto (until the averages stop moving). */
let games = 0;
let minutes = 2;
let perStrat = 20;
let running = false;
let stopping = false;
/** Per strategy [rel alive, place, size, raw alive, place, size, pops]. */
type Per = Map<string, number[]>;
/** Finished games in the order they finished: game index, per strategy at the end, and the same as if the game had ended after `t` seconds. */
let finished: { k: number; per: Per; curve: { t: number; per: Per }[] }[] = [];
let order: string[] = [];
let jobs: string[] = [];
let runId = 0;
let error = '';
let verdict = '';
let streak = 0;
let axX = localStorage.getItem('cmpX') ?? 'pops';
let axY = localStorage.getItem('cmpY') ?? 'score';
let axL = localStorage.getItem('cmpL') ?? 'score';
let lenRank = localStorage.getItem('cmpLR') === '1';
/** Length sweep: scored as if each game had ended after CURVE_FROM, +CURVE_EVERY, ... seconds. */
const CURVE_FROM = 30;
const CURVE_EVERY = 10;
const TICK_RATE = 25;

export function initCompare(h: CompareHooks): void {
  H = h;
  if (!savedPicks) picked = new Set(builtins().map((b) => b[0]).filter((n) => n !== 'tracker' && n !== 'random'));
  $('#cmpPick').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-s]');
    if (!b || running) return;
    const s = b.dataset.s!;
    if (picked.has(s)) picked.delete(s); else picked.add(s);
    localStorage.setItem('compare', JSON.stringify([...picked]));
    setRoute(compareRoute(), true);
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
  $('#cmpRun').onclick = () => {
    if (running) { stopping = true; verdict = 'Stopped by you.'; renderCompare(); } else void run();
  };
  $('#cmpResults').addEventListener('click', (e) => {
    const t = e.target as Element;
    const ax = t.closest<HTMLElement>('[data-ax]');
    if (ax) {
      if (ax.dataset.ax === 'x') { axX = ax.dataset.m!; localStorage.setItem('cmpX', axX); }
      else if (ax.dataset.ax === 'l') { axL = ax.dataset.m!; localStorage.setItem('cmpL', axL); }
      else if (ax.dataset.ax === 'r') { lenRank = ax.dataset.m === '1'; localStorage.setItem('cmpLR', lenRank ? '1' : '0'); }
      else { axY = ax.dataset.m!; localStorage.setItem('cmpY', axY); }
      renderResults();
      return;
    }
    const g = t.closest<HTMLElement>('[data-game]');
    if (g && !running) void watch(+g.dataset.game!, g);
  });
}

/** Preselect a strategy (from My strategies) and show the tab. */
export function compareWith(name: string): void {
  picked.add(name);
  localStorage.setItem('compare', JSON.stringify([...picked]));
  renderCompare();
}

/** Pick exactly these strategies (from a `#compare=a,b` link). */
export function comparePick(names: string[]): void {
  if (running) return;
  picked.clear();
  for (const n of names) picked.add(n);
  localStorage.setItem('compare', JSON.stringify([...picked]));
  renderCompare();
}

/** URL route of the Compare tab with the current picks (see nav.ts). */
export function compareRoute(): string {
  const known = new Set(all().map((s) => s[0]));
  return `compare=${[...picked].filter((n) => known.has(n)).join(',')}`;
}

function all(): [string, string][] {
  return [...builtins(), ...strategies().map((s) => [s.name, s.kind] as [string, string])];
}

const kindOf = (n: string): string => all().find((s) => s[0] === n)?.[1] ?? '';
const colorOf = (n: string): string => H.color(n, kindOf(n));

export function renderCompare(): void {
  const known = new Set(all().map((s) => s[0]));
  for (const p of [...picked]) if (!known.has(p)) picked.delete(p);
  $('#cmpPick').innerHTML = all()
    .map(([n, k]) => `<button data-s="${esc(n)}" class="${picked.has(n) ? 'on' : ''}" data-tip="**${esc(n)}** · ${k}\n**Click** to ${picked.has(n) ? 'leave it out' : 'add it'}"><span class="dot" style="background:${H.color(n, k)}"></span>${esc(n)}</button>`)
    .join('');
  for (const b of document.querySelectorAll<HTMLElement>('#cmpGames [data-g]')) b.classList.toggle('on', +b.dataset.g! === games);
  for (const b of document.querySelectorAll<HTMLElement>('#cmpLen [data-m]')) b.classList.toggle('on', +b.dataset.m! === minutes);
  for (const b of document.querySelectorAll<HTMLButtonElement>('#cmpPick button, #cmpGames button, #cmpLen button')) b.disabled = running;
  const btn = $<HTMLButtonElement>('#cmpRun');
  btn.disabled = (!running && picked.size < 2) || stopping;
  btn.classList.toggle('primary', !running);
  btn.textContent = !running ? 'Run comparison' : stopping ? `Finishing ${jobs.length - finished.length} games…` : `Stop · ${finished.length} of ${games || `≤${AUTO_MAX}`} games`;
  $('#cmpHint').innerHTML = error ? `<span class="err">Error: ${esc(error)}</span>`
    : picked.size < 2 ? 'Pick at least two strategies.'
    : `${picked.size} strategies × ${perStrat} bots in each game · ${games ? `${games} games` : 'auto: until the last 5 games stop moving the averages'} of ${minutes} min, ${H.pool.size} at a time`;
  renderResults();
}

/** Per finished game, a strategy's value of `metric`. */
function metric(v: number[], m: string, w: [number, number, number]): number {
  switch (m) {
    case 'alive': return v[0];
    case 'place': return v[1];
    case 'size': return v[2];
    case 'pops': return v[6] ?? 0;
    default: return (v[0] * w[0] + v[1] * w[1] + v[2] * w[2]) / (w[0] + w[1] + w[2] || 1);
  }
}

function meanSe(xs: number[]): [number, number] {
  const n = xs.length;
  if (!n) return [0, 0];
  const m = xs.reduce((a, b) => a + b, 0) / n;
  if (n < 2) return [m, 0];
  const sd = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
  return [m, sd / Math.sqrt(n)];
}

/** Scores of strategy `n` over the first `upto` finished games. */
const scores = (n: string, upto = finished.length): number[] => {
  const w = H.weights();
  return finished.slice(0, upto).map((f) => f.per.get(n)).filter((v): v is number[] => !!v).map((v) => metric(v, 'score', w));
};

/** Auto mode: the last WINDOW games moved every average by less than STABLE standard errors. */
function settled(): string {
  const n = finished.length;
  if (n < AUTO_MIN) return '';
  let worst = 0;
  for (const s of order) {
    const now = meanSe(scores(s));
    const before = meanSe(scores(s, n - WINDOW))[0];
    if (now[1] <= 0) continue;
    worst = Math.max(worst, Math.abs(now[0] - before) / now[1]);
  }
  streak = worst < STABLE ? streak + 1 : 0;
  return streak >= STREAK ? `Settled after ${n} games: ${STREAK} times in a row, the last ${WINDOW} games moved no average by more than ${STABLE.toFixed(2)} typical errors (games already playing were finished and count too).` : '';
}

async function run(): Promise<void> {
  if (running || picked.size < 2) return;
  const id = ++runId;
  running = true;
  stopping = false;
  error = '';
  verdict = '';
  streak = 0;
  order = all().map((s) => s[0]).filter((n) => picked.has(n));
  const roster = order.map((n) => `${n}:${perStrat}`).join(', ');
  const base = Math.floor(Math.random() * 1e9);
  const limit = games || AUTO_MAX;
  jobs = [];
  finished = [];
  renderCompare();
  const worker = async (): Promise<void> => {
    while (id === runId && !stopping && !error && jobs.length < limit) {
      const k = jobs.length;
      const job = `seed=${base + k}\nticks=${minutes * 60 * TICK_RATE}\nroster=${roster}\n`;
      jobs.push(job);
      try {
        const r = await H.pool.run({ type: 'compare', job: `${job}curve=${CURVE_FROM * TICK_RATE},${CURVE_EVERY * TICK_RATE}\n` });
        if (id !== runId) return;
        const curve: { t: number; per: Per }[] = [];
        for (const line of r.text!.trim().split('\n')) {
          if (line.startsWith('@')) { curve.push({ t: +line.slice(1) / TICK_RATE, per: new Map() }); continue; }
          const [label, , nums, pops] = line.split('\t');
          curve[curve.length - 1].per.set(label, [...nums.split(' ').map(Number), Number(pops ?? 0)]);
        }
        finished.push({ k, per: curve[curve.length - 1].per, curve });
        if (!games && !stopping) {
          const s = settled();
          if (s) { verdict = s; stopping = true; }
        }
        renderCompare();
      } catch (e) {
        if (id === runId) error = e instanceof Error ? e.message : String(e);
      }
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, Math.min(limit, H.pool.size)) }, worker));
  if (id !== runId) return;
  if (!games && !verdict && !error) verdict = `Stopped at the limit of ${AUTO_MAX} games without settling.`;
  running = false;
  stopping = false;
  renderCompare();
}

function renderResults(): void {
  const el = $('#cmpResults');
  if (!finished.length) {
    el.innerHTML = '<p class="hint">Every picked strategy plays as the same number of bots in the same games. Scores work like in training: 1.0 = the average player in these games.</p>';
    return;
  }
  const w = H.weights();
  const rows = order.filter((n) => finished.some((f) => f.per.has(n))).map((n) => {
    const g = finished.map((f) => f.per.get(n)).filter((v): v is number[] => !!v);
    const [mean, se] = meanSe(g.map((v) => metric(v, 'score', w)));
    const raw = [3, 4, 5, 6].map((k) => g.reduce((a, v) => a + (v[k] ?? 0), 0) / g.length);
    return { n, kind: kindOf(n), mean, se, raw };
  }).sort((a, b) => b.mean - a.mean);
  // Paired against the leader, game by game (the same games cancel most of the luck).
  const lead = rows[0].n;
  const paired = (n: string): [number, number] => meanSe(finished.filter((f) => f.per.has(n) && f.per.has(lead)).map((f) => metric(f.per.get(n)!, 'score', w) / metric(f.per.get(lead)!, 'score', w)));
  const hi = Math.max(1.5, ...rows.map((r) => r.mean + r.se)) * 1.05;
  const pct = (v: number) => `${((v / hi) * 100).toFixed(1)}%`;
  el.innerHTML = `
    <div class="scrollx"><table class="cmp">
      <tr><th></th><th>Strategy</th><th class="barh">Score <span class="hint">(bar ± typical error)</span></th><th data-tip="**Against the leader**\nScore ÷ the leader’s score, game by game, ± typical error.\n**z** = how many typical errors away from 1.0: above 2 is more than luck.">vs #1</th><th data-tip="**Life**\nLog mass over the game, 0 once eaten">Life</th><th data-tip="**Leaderboard place**\n100 = always 1st, 50 = always 2nd">Place</th><th data-tip="**Size**\nShare of the leader’s mass">Size</th><th data-tip="**Virus pops**\nViruses popped per bot, in its first life">Pops</th></tr>
      ${rows.map((r, i) => {
        const [pm, ps] = i ? paired(r.n) : [1, 0];
        const z = ps > 0 ? Math.abs(1 - pm) / ps : 0;
        return `<tr>
        <td class="rk">${i + 1}</td>
        <td><span class="dot" style="background:${H.color(r.n, r.kind)}"></span>${esc(r.n)}${r.kind !== r.n ? ` <span class="hint">${esc(r.kind)}</span>` : ''}</td>
        <td class="barc"><div class="bar1"><i style="width:${pct(r.mean)};background:${H.color(r.n, r.kind)}"></i><s style="left:${pct(Math.max(0, r.mean - r.se))};width:${pct(2 * r.se)}"></s><u style="left:${pct(1)}"></u></div><b>${r.mean.toFixed(2)}</b><span class="hint"> ±${r.se.toFixed(2)}</span></td>
        <td>${i ? `${pm.toFixed(2)}× <span class="hint">±${ps.toFixed(2)} · z ${z.toFixed(1)}</span>` : '<span class="hint">leader</span>'}</td>
        <td>${(r.raw[0] * 100).toFixed(0)}%</td><td>${(r.raw[1] * 100).toFixed(1)}</td><td>${(r.raw[2] * 100).toFixed(1)}%</td><td>${r.raw[3].toFixed(2)}</td>
      </tr>`;
      }).join('')}
    </table></div>
    <p class="hint">${finished.length} games${running ? ' so far' : ''}. ${verdict ? `<b>${esc(verdict)}</b> ` : ''}The white tick is 1.0, the average player. When two bars’ ± ranges overlap, more games are needed to tell them apart.</p>
    <div class="cmplegend">${rows.map((r) => `<span><span class="dot" style="background:${H.color(r.n, r.kind)}"></span>${esc(r.n)}</span>`).join('')}</div>
    <div class="cmpcharts">
      <figure>
        <figcaption><b>Every game</b> <span class="hint">small dots = one game · big dot = average, lines ±2 typical errors · click a dot to watch that game</span></figcaption>
        <div class="cmpaxes">${axisPick('y', axY)}<span class="hint">against</span>${axisPick('x', axX)}</div>
        ${scatter(rows.map((r) => r.n), w)}
      </figure>
      <figure>
        <figcaption><b>Average score as games come in</b> <span class="hint">band = ±2 typical errors${games ? '' : ` · auto stops when the last ${WINDOW} games barely move it`}</span></figcaption>
        ${convergence(rows.map((r) => r.n))}
      </figure>
    </div>
    ${lengthChart(rows.map((r) => r.n), w)}
    ${!running && jobs.length ? `<div class="labgames"><span class="hint">Watch a game:</span> ${finished.map((f) => f.k).sort((a, b) => a - b).map((k) => `<button data-game="${k}">Game ${k + 1}</button>`).join('')}</div>` : ''}`;
}

function axisPick(ax: 'x' | 'y' | 'l', cur: string): string {
  return `<span class="seg sm">${METRICS.map((m) => `<button data-ax="${ax}" data-m="${m.id}" class="${m.id === cur ? 'on' : ''}" data-tip="**${m.label}**\n${m.tip}">${m.label}</button>`).join('')}</span>${ax === 'l' ? '' : `<span class="hint">${ax === 'y' ? '(up)' : '(right)'}</span>`}`;
}

const clock = (s: number): string => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;

/** Each strategy's average (± typical error) of a metric, as if every game had ended after t seconds. */
function lengthChart(names: string[], w: [number, number, number]): string {
  const ts = [...new Set(finished.flatMap((f) => f.curve.map((c) => c.t)))].sort((a, b) => a - b);
  if (ts.length < 2) return '';
  const m = METRICS.find((x) => x.id === axL) ?? METRICS[0];
  const series = names.map((n) => ({
    n,
    pts: ts.map((t) => {
      const xs = finished.map((f) => f.curve.find((c) => c.t === t)?.per.get(n)).filter((v): v is number[] => !!v).map((v) => metric(v, m.id, w));
      const [mean, se] = meanSe(xs);
      return { t, mean, se, k: xs.length };
    }),
  }));
  // Rank at each length (1 = best average); ties share the better rank.
  const rankAt = (i: number, mean: number): number => 1 + series.filter((s) => s.pts[i].mean > mean + 1e-12).length;
  const caption = lenRank
    ? `<b>Rank over game length</b> <span class="hint">1 = best average ${esc(m.label.toLowerCase())} if every game had ended then · games are scored every ${CURVE_EVERY} s from ${clock(CURVE_FROM)}, so each game gives every length</span>`
    : `<b>Over game length</b> <span class="hint">average ${esc(m.label.toLowerCase())} if every game had ended then, band = ±2 typical errors · games are scored every ${CURVE_EVERY} s from ${clock(CURVE_FROM)}, so each game gives every length</span>`;
  const picks = `<div class="cmpaxes">${axisPick('l', axL)}<span class="seg sm"><button data-ax="r" data-m="0" class="${lenRank ? '' : 'on'}">Value</button><button data-ax="r" data-m="1" class="${lenRank ? 'on' : ''}" data-tip="**Rank**\nWho leads at which game length">Rank</button></span></div>`;
  const W = CW * 1.6, R = 110;
  const t0 = ts[0], t1 = ts[ts.length - 1];
  let lo: number, hi: number;
  if (lenRank) { lo = 0.5; hi = names.length + 0.5; }
  else {
    const vals = series.flatMap((s) => s.pts.filter((p) => p.k).flatMap((p) => [p.mean - 2 * p.se, p.mean + 2 * p.se]));
    lo = Math.max(0, Math.min(...vals)); hi = Math.max(...vals);
    const d = (hi - lo || 0.2) * 0.06; lo = Math.max(0, lo - d); hi += d;
  }
  const px = (t: number) => PL + ((t - t0) / (t1 - t0 || 1)) * (W - PL - R);
  const py = lenRank ? (v: number) => PT + ((v - lo) / (hi - lo)) * (CH - PT - PB) : (v: number) => PT + (1 - (v - lo) / (hi - lo || 1)) * (CH - PT - PB);
  let s = '';
  const yt = lenRank ? names.map((_, i) => i + 1) : ticks(lo, hi);
  for (const t of yt) s += `<line class="gr" x1="${PL}" x2="${W - R}" y1="${py(t)}" y2="${py(t)}"/><text class="tk" x="${PL - 6}" y="${py(t) + 4}" text-anchor="end">${lenRank ? `#${t}` : m.fmt(t)}</text>`;
  const step = ts.length > 20 ? 60 : 30;
  for (const t of ts.filter((t) => t % step === 0 || t === t0)) s += `<line class="gr" y1="${PT}" y2="${CH - PB}" x1="${px(t)}" x2="${px(t)}"/><text class="tk" y="${CH - PB + 19}" x="${px(t)}" text-anchor="middle">${clock(t)}</text>`;
  s += `<text class="al" x="${W - R}" y="${CH - 4}" text-anchor="end">game length →</text><text class="al" x="${PL}" y="${PT - 8}">↑ ${lenRank ? 'rank' : esc(m.label)}</text>`;
  if (!lenRank && m.id !== 'pops' && lo < 1 && hi > 1) s += `<line class="one" y1="${py(1)}" y2="${py(1)}" x1="${PL}" x2="${W - R}"/>`;
  const ends: { n: string; y: number }[] = [];
  for (const { n, pts } of series) {
    const c = colorOf(n);
    const ok = pts.map((p, i) => ({ ...p, i })).filter((p) => p.k);
    const y = (p: { i: number; mean: number }) => (lenRank ? py(rankAt(p.i, p.mean)) : py(p.mean));
    if (!lenRank && ok.length > 1 && finished.length >= 3) {
      const top = ok.map((p) => `${px(p.t).toFixed(1)},${py(p.mean + 2 * p.se).toFixed(1)}`);
      const bot = ok.map((p) => `${px(p.t).toFixed(1)},${py(Math.max(lo, p.mean - 2 * p.se)).toFixed(1)}`).reverse();
      s += `<polygon class="band" points="${[...top, ...bot].join(' ')}" fill="${c}"/>`;
    }
    s += `<polyline class="ln" points="${ok.map((p) => `${px(p.t).toFixed(1)},${y(p).toFixed(1)}`).join(' ')}" stroke="${c}"/>`;
    for (const p of ok) s += `<circle class="lp" cx="${px(p.t).toFixed(1)}" cy="${y(p).toFixed(1)}" r="3" fill="${c}" data-tip="**${esc(n)}** · games of ${clock(p.t)}\n${m.label}: ${m.fmt(p.mean)} ± ${m.fmt(p.se)}\nRank #${rankAt(p.i, p.mean)} of ${names.length} · ${p.k} games"/>`;
    const last = ok[ok.length - 1];
    if (last) ends.push({ n, y: y(last) });
  }
  // End labels, nudged apart so they do not overlap.
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15);
  for (const e of ends) s += `<text class="lab" x="${W - R + 8}" y="${(e.y + 5).toFixed(1)}" fill="${colorOf(e.n)}">${esc(e.n)}</text>`;
  return `<figure class="cmpwide"><figcaption>${caption}</figcaption>${picks}<svg class="cmpchart" viewBox="0 0 ${W} ${CH + Math.max(0, (ends[ends.length - 1]?.y ?? 0) - CH + PB)}" role="img" aria-label="${esc(m.label)} per strategy over game length">${s}</svg></figure>`;
}

const CW = 640, CH = 340, PL = 50, PR = 14, PT = 22, PB = 38;

/** Nice ticks between lo and hi. */
function ticks(lo: number, hi: number, n = 5): number[] {
  const span = hi - lo || 1;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((s) => s * mag).find((s) => s >= step0) ?? step0;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function frame(xlo: number, xhi: number, ylo: number, yhi: number, xl: string, yl: string, fx: (v: number) => string, fy: (v: number) => string): { px: (v: number) => number; py: (v: number) => number; svg: string } {
  const px = (v: number) => PL + ((v - xlo) / (xhi - xlo || 1)) * (CW - PL - PR);
  const py = (v: number) => PT + (1 - (v - ylo) / (yhi - ylo || 1)) * (CH - PT - PB);
  let s = '';
  for (const t of ticks(ylo, yhi)) s += `<line class="gr" x1="${PL}" x2="${CW - PR}" y1="${py(t)}" y2="${py(t)}"/><text class="tk" x="${PL - 6}" y="${py(t) + 4}" text-anchor="end">${fy(t)}</text>`;
  for (const t of ticks(xlo, xhi, 6)) s += `<line class="gr" y1="${PT}" y2="${CH - PB}" x1="${px(t)}" x2="${px(t)}"/><text class="tk" y="${CH - PB + 19}" x="${px(t)}" text-anchor="middle">${fx(t)}</text>`;
  s += `<text class="al" x="${CW - PR}" y="${CH - 4}" text-anchor="end">${esc(xl)} →</text><text class="al" x="${PL}" y="${PT - 8}">↑ ${esc(yl)}</text>`;
  return { px, py, svg: s };
}

function scatter(names: string[], w: [number, number, number]): string {
  const mx = METRICS.find((m) => m.id === axX) ?? METRICS[0];
  const my = METRICS.find((m) => m.id === axY) ?? METRICS[0];
  const pts: { n: string; k: number; x: number; y: number }[] = [];
  for (const f of finished) for (const n of names) {
    const v = f.per.get(n);
    if (v) pts.push({ n, k: f.k, x: metric(v, mx.id, w), y: metric(v, my.id, w) });
  }
  const means = names.map((n) => {
    const mine = pts.filter((p) => p.n === n);
    return { n, x: meanSe(mine.map((p) => p.x)), y: meanSe(mine.map((p) => p.y)) };
  });
  const xs = pts.map((p) => p.x).concat(means.flatMap((m) => [m.x[0] - 2 * m.x[1], m.x[0] + 2 * m.x[1]]));
  const ys = pts.map((p) => p.y).concat(means.flatMap((m) => [m.y[0] - 2 * m.y[1], m.y[0] + 2 * m.y[1]]));
  const pad = (lo: number, hi: number): [number, number] => { const d = (hi - lo || 1) * 0.06; return [Math.max(0, lo - d), hi + d]; };
  const [xlo, xhi] = pad(Math.min(...xs), Math.max(...xs));
  const [ylo, yhi] = pad(Math.min(...ys), Math.max(...ys));
  const fr = frame(xlo, xhi, ylo, yhi, mx.label, my.label, mx.fmt, my.fmt);
  let s = fr.svg;
  // The average player (1.0) on relative axes.
  if (mx.id !== 'pops' && xlo < 1 && xhi > 1) s += `<line class="one" x1="${fr.px(1)}" x2="${fr.px(1)}" y1="${PT}" y2="${CH - PB}"/>`;
  if (my.id !== 'pops' && ylo < 1 && yhi > 1) s += `<line class="one" y1="${fr.py(1)}" y2="${fr.py(1)}" x1="${PL}" x2="${CW - PR}"/>`;
  for (const p of pts) {
    s += `<circle class="pt" data-game="${p.k}" cx="${fr.px(p.x).toFixed(1)}" cy="${fr.py(p.y).toFixed(1)}" r="4" fill="${colorOf(p.n)}" data-tip="**${esc(p.n)}** · game ${p.k + 1}\n${mx.label}: ${mx.fmt(p.x)}\n${my.label}: ${my.fmt(p.y)}\n**Click** to watch this game"/>`;
  }
  for (const m of means) {
    const [cx, cy] = [fr.px(m.x[0]), fr.py(m.y[0])];
    const c = colorOf(m.n);
    s += `<g class="mean" data-tip="**${esc(m.n)}** · average of ${pts.filter((p) => p.n === m.n).length} games\n${mx.label}: ${mx.fmt(m.x[0])} ± ${mx.fmt(m.x[1])}\n${my.label}: ${my.fmt(m.y[0])} ± ${my.fmt(m.y[1])}">`
      + `<line x1="${fr.px(m.x[0] - 2 * m.x[1])}" x2="${fr.px(m.x[0] + 2 * m.x[1])}" y1="${cy}" y2="${cy}" stroke="${c}"/>`
      + `<line y1="${fr.py(m.y[0] - 2 * m.y[1])}" y2="${fr.py(m.y[0] + 2 * m.y[1])}" x1="${cx}" x2="${cx}" stroke="${c}"/>`
      + `<circle cx="${cx}" cy="${cy}" r="8" fill="${c}"/><text x="${cx + 12}" y="${cy - 10}">${esc(m.n)}</text></g>`;
  }
  return `<svg class="cmpchart" viewBox="0 0 ${CW} ${CH}" role="img" aria-label="${esc(my.label)} against ${esc(mx.label)}, per game">${s}</svg>`;
}

function convergence(names: string[]): string {
  const n = finished.length;
  const series = names.map((name) => {
    const xs = scores(name);
    const line: { i: number; m: number; se: number }[] = [];
    let sum = 0, sum2 = 0;
    xs.forEach((v, i) => {
      sum += v; sum2 += v * v;
      const k = i + 1, m = sum / k;
      const sd = k > 1 ? Math.sqrt(Math.max(0, (sum2 - k * m * m) / (k - 1))) : 0;
      line.push({ i: k, m, se: sd / Math.sqrt(k) });
    });
    return { name, line };
  });
  // Bands from game 3 on: before that the error is meaningless and blows up the scale.
  const vals = series.flatMap((s) => s.line.filter((p) => p.i >= Math.min(3, n)).flatMap((p) => [p.m - 2 * p.se, p.m + 2 * p.se]));
  const lo = Math.max(0, Math.min(...vals)), hi = Math.max(...vals);
  const d = (hi - lo || 0.2) * 0.08;
  const fr = frame(1, Math.max(2, n), lo - d, hi + d, 'games', 'average score', (v) => String(Math.round(v)), (v) => v.toFixed(2));
  let s = fr.svg;
  const clampY = (v: number) => Math.min(CH - PB, Math.max(PT, fr.py(v)));
  for (const { name, line } of series) {
    const c = colorOf(name);
    const band = line.filter((p) => p.i >= Math.min(3, n));
    if (band.length > 1) {
      const top = band.map((p) => `${fr.px(p.i).toFixed(1)},${clampY(p.m + 2 * p.se).toFixed(1)}`);
      const bot = band.map((p) => `${fr.px(p.i).toFixed(1)},${clampY(p.m - 2 * p.se).toFixed(1)}`).reverse();
      s += `<polygon class="band" points="${[...top, ...bot].join(' ')}" fill="${c}"/>`;
    }
    s += `<polyline class="ln" points="${line.map((p) => `${fr.px(p.i).toFixed(1)},${clampY(p.m).toFixed(1)}`).join(' ')}" stroke="${c}"/>`;
    const last = line[line.length - 1];
    if (last) s += `<circle cx="${fr.px(last.i)}" cy="${clampY(last.m)}" r="4" fill="${c}" data-tip="**${esc(name)}** after ${last.i} games\n${last.m.toFixed(3)} ± ${last.se.toFixed(3)}"/>`;
  }
  if (!games && n >= AUTO_MIN) s += `<rect class="win" x="${fr.px(n - WINDOW)}" y="${PT}" width="${fr.px(n) - fr.px(n - WINDOW)}" height="${CH - PT - PB}" data-tip="**Last ${WINDOW} games**\nAuto stops when these move no average by more than ${STABLE.toFixed(2)} typical errors."/>`;
  return `<svg class="cmpchart" viewBox="0 0 ${CW} ${CH}" role="img" aria-label="Running average score per strategy">${s}</svg>`;
}

async function watch(k: number, b: HTMLElement): Promise<void> {
  const isBtn = b instanceof HTMLButtonElement;
  const label = b.textContent;
  if (isBtn) { b.disabled = true; b.textContent = 'Recording…'; }
  try {
    const r = await H.pool.run({ type: 'compareRecord', job: jobs[k] });
    hideTip();
    $('#lab').classList.add('hidden');
    await H.openReplay(r.bytes!);
  } catch (e) {
    error = e instanceof Error ? e.message : String(e);
    renderCompare();
  } finally {
    if (isBtn) { b.disabled = false; b.textContent = label; }
  }
}
