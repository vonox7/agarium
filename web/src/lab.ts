// Training lab: runs the genetic search (Rust `Trainer` in the page's wasm)
// with the games spread over a pool of workers, and draws what happens.
import { compareWith, initCompare, renderCompare } from './compare';
import { addStrategy, decodeShare, freeName, nameProblem, onStrategiesChange, parse, removeStrategy, shareUrl, strategies, strategyCss } from './library';
import { Pool } from './pool';
import { hideTip, showTip } from './tips';
import type { AgariumExports, MyStrategy, Score6, TrainGen, TrainState } from './types';

export interface LabHooks {
  W: AgariumExports;
  pool: Pool;
  /** Open a recorded game in the replay viewer. */
  openReplay(bytes: Uint8Array): Promise<void>;
  /** Training status changed (for the start screen's card). */
  status(text: string): void;
  /** Start a game (with the human) against this roster. */
  play(roster: string): void;
}

type Size = 'quick' | 'normal' | 'long';
const SIZES: Record<Size, { pop: number; minutes: number; gens: number; copies: number; maxGames: number; label: string }> = {
  quick: { pop: 12, minutes: 1, gens: 10, copies: 4, maxGames: 6, label: '12 candidates · 1-minute games · 10 generations' },
  normal: { pop: 24, minutes: 2, gens: 30, copies: 4, maxGames: 10, label: '24 candidates · 2-minute games · 30 generations' },
  long: { pop: 32, minutes: 3, gens: 100, copies: 3, maxGames: 12, label: '32 candidates · 3-minute games · 100 generations' },
};
const STRATS = ['hunter', 'farmer', 'coward', 'neural', 'radar'];
const PARTS = ['Time alive', 'Leaderboard place', 'Size'];
const C = { best: '#6ee7ff', mean: '#8f9cff', start: '#8592b8', champ: '#ffd24f', dots: 'rgba(143,156,255,.35)', grid: 'rgba(120,150,220,.14)' };

const $ = <T extends HTMLElement = HTMLElement>(s: string): T => document.querySelector<T>(s)!;
const dec = new TextDecoder();
const enc = new TextEncoder();
const fmtDur = (s: number): string => (s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${(s / 3600).toFixed(1)} h`);
const small = (): boolean => matchMedia('(max-width: 700px), (pointer: coarse)').matches;

let H: LabHooks;
let state: TrainState | null = null;
let running = false;
let pausing = false;
/** Bumped by Reset: results of an older run are dropped. */
let runId = 0;
let selected = -1;
/** Last error, shown under the buttons until the next start. */
let error = '';
let hoverGen = -1;
let t0 = 0;
let elapsed = 0;
/** Recent ms per game, for the speed and time estimates. */
const gameMs: number[] = [];
const prefs = {
  from: 'hunter',
  w: [1, 1, 1] as [number, number, number],
  size: (small() ? 'quick' : 'normal') as Size,
  workers: small() ? 2 : Math.max(1, Pool.cores() - 1),
  ...JSON.parse(localStorage.getItem('lab') ?? '{}'),
};
const savePrefs = () => localStorage.setItem('lab', JSON.stringify(prefs));

function out(n: number): string {
  return dec.decode(new Uint8Array(H.W.memory.buffer, H.W.out_ptr(), n));
}
function input(text: string): void {
  const b = enc.encode(text);
  const ptr = H.W.in_buf(b.length); // may grow memory: read the buffer after
  new Uint8Array(H.W.memory.buffer, ptr, b.length).set(b);
}

export function initLab(hooks: LabHooks): void {
  H = hooks;
  H.pool.resize(prefs.workers);
  const chips = $('#labFrom');
  chips.onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-from]');
    if (b && !state) { prefs.from = b.dataset.from!; savePrefs(); syncForm(); }
  };
  const sliders = $('#labWeights');
  sliders.innerHTML = PARTS.map((p, k) => `<label data-tip="${esc(PART_TIPS[k])}"><span>${p}</span><input type="range" min="0" max="3" step="0.5" data-w="${k}"><b></b></label>`).join('');
  sliders.oninput = (e) => {
    const i = e.target as HTMLInputElement;
    if (i.dataset.w) { prefs.w[+i.dataset.w] = +i.value; savePrefs(); syncForm(); }
  };
  $('#labSize').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-size]');
    if (b && !state) { prefs.size = b.dataset.size as Size; savePrefs(); syncForm(); }
  };
  const workers = $<HTMLInputElement>('#labWorkers');
  workers.max = String(Pool.cores());
  workers.oninput = () => { prefs.workers = +workers.value; H.pool.resize(prefs.workers); savePrefs(); syncForm(); };
  $('#labStart').onclick = () => (running ? pause() : start());
  $('#labReset').onclick = reset;
  $('#labDownload').onclick = download;
  $('#labSaveBtn').onclick = saveChampion;
  $('#labName').onkeydown = (e) => { if (e.key === 'Enter') saveChampion(); };
  $('#labTabs').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-tab]');
    if (b) showTab(b.dataset.tab!);
  };
  $('#labMine').addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-act]');
    if (b) mineAction(b.dataset.act!, b.dataset.name!, b);
  });
  const imp = $<HTMLInputElement>('#labImport');
  imp.onchange = async () => {
    const f = imp.files?.[0];
    imp.value = '';
    if (f) importText(await f.text(), f.name.replace(/\.(genome|txt)$/, ''));
  };
  initCompare({ pool: H.pool, openReplay: H.openReplay, weights: () => prefs.w, color: (n) => strategyCss(n) });
  onStrategiesChange(() => { renderFrom(); renderMine(); renderCompare(); });
  renderFrom();
  renderMine();
  restoreRun();
  const chart = $<HTMLCanvasElement>('#labChart');
  chart.onmousemove = (e) => {
    hoverGen = genAt(chart, e.offsetX);
    draw();
    const g = state?.history[hoverGen];
    if (g) showTip(genTip(hoverGen, g), e.clientX, e.clientY); else hideTip();
  };
  chart.onmouseleave = () => { hoverGen = -1; hideTip(); draw(); };
  chart.onclick = (e) => { const g = genAt(chart, e.offsetX); if (g >= 0) { selected = g; draw(); renderGen(); } };
  const genes = $<HTMLCanvasElement>('#labGenes');
  genes.onmousemove = (e) => { const t = geneTip(genes, e.offsetX, e.offsetY); if (t) showTip(t, e.clientX, e.clientY); else hideTip(); };
  genes.onmouseleave = hideTip;
  addEventListener('resize', () => { if (!$('#lab').classList.contains('hidden')) draw(); });
  syncForm();
}

export function openLab(tab?: string): void {
  $('#lab').classList.remove('hidden');
  showTab(tab ?? currentTab);
}

let currentTab = 'train';
function showTab(tab: string): void {
  currentTab = tab;
  for (const b of document.querySelectorAll<HTMLElement>('#labTabs [data-tab]')) b.classList.toggle('on', b.dataset.tab === tab);
  for (const p of document.querySelectorAll<HTMLElement>('#lab [data-pane]')) p.classList.toggle('hidden', p.dataset.pane !== tab);
  hideTip();
  if (tab === 'train') { syncForm(); draw(); renderGen(); }
  if (tab === 'compare') renderCompare();
  if (tab === 'mine') renderMine();
}

/** "What to train": built-in strategies, then the user's own. */
function renderFrom(): void {
  const mine = strategies();
  if (prefs.from && !STRATS.includes(prefs.from) && !mine.some((s) => s.name === prefs.from)) prefs.from = 'hunter';
  $('#labFrom').innerHTML = [...STRATS, ...mine.map((s) => s.name)]
    .map((s) => `<button data-from="${esc(s)}"><span class="dot" style="background:${strategyCss(s)}"></span>${esc(s)}</button>`)
    .join('');
  syncForm();
}

const PART_TIPS = [
  '**Time alive**\nShare of the game the bot is alive.\nDead time (waiting to respawn) counts as 0.',
  '**Leaderboard place**\nTop-heavy: 1st place counts 1, 2nd ½, 3rd ⅓, 10th 1/10…\nBeing on top is worth far more than being 20th.',
  '**Size**\nMass as a share of the current leader’s mass.',
];

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
}

function settingsText(): string {
  const z = SIZES[prefs.size as Size];
  const games = Math.max(2, Math.min(z.maxGames, prefs.workers));
  return [
    `from = ${prefs.from}`,
    `pop = ${z.pop}`,
    `gens = ${z.gens}`,
    `games = ${games}`,
    `copies = ${z.copies}`,
    `minutes = ${z.minutes}`,
    `seed = ${Math.floor(Math.random() * 1e9)}`,
    `w_alive = ${prefs.w[0]}`,
    `w_place = ${prefs.w[1]}`,
    `w_size = ${prefs.w[2]}`,
  ].join('\n');
}

function start(): void {
  if (!state) {
    input(settingsText());
    const r = H.W.train_new();
    if (r < 0) { error = out(-r); syncForm(); return; }
    refresh();
    selected = -1;
    elapsed = 0;
  }
  running = true;
  pausing = false;
  error = '';
  t0 = performance.now();
  syncForm();
  void runGeneration(runId);
}

function pause(): void {
  pausing = true;
  syncForm();
}

function reset(): void {
  runId++;
  H.pool.clearQueue();
  running = pausing = false;
  state = null;
  H.W.train_clear();
  localStorage.removeItem(RUN_KEY);
  $('#labSaveMsg').textContent = '';
  $<HTMLInputElement>('#labName').value = '';
  selected = hoverGen = -1;
  syncForm();
  draw();
  renderGen();
}

function refresh(): void {
  state = JSON.parse(out(H.W.train_state())) as TrainState | null;
}

async function runGeneration(id: number): Promise<void> {
  if (!state) return;
  const g = state.gen;
  const jobs: string[] = [];
  for (let k = 0; k < state.games; k++) jobs.push(out(H.W.train_job(g, k)));
  let failed = '';
  await Promise.all(jobs.map(async (job, k) => {
    try {
      const r = await H.pool.run({ type: 'run', job });
      if (id !== runId) return;
      gameMs.push(r.ms);
      if (gameMs.length > 40) gameMs.shift();
      input(r.text!);
      const s = H.W.train_submit(k);
      if (s < 0) failed = out(-s);
      syncForm();
    } catch (e) {
      if (id === runId) failed = e instanceof Error ? e.message : String(e);
    }
  }));
  if (id !== runId) return;
  elapsed += (performance.now() - t0) / 1000;
  t0 = performance.now();
  refresh();
  persistRun();
  if (selected === state!.history.length - 2 || selected < 0) selected = state!.history.length - 1;
  draw();
  renderGen();
  const done = state!.gens > 0 && state!.gen >= state!.gens;
  if (failed || done || pausing) {
    running = pausing = false;
    if (failed) error = failed;
    syncForm();
    return;
  }
  syncForm();
  void runGeneration(id);
}

/** Buttons, sliders and the status line. */
function syncForm(): void {
  const locked = !!state;
  for (const b of document.querySelectorAll<HTMLButtonElement>('#labFrom [data-from]')) {
    b.classList.toggle('on', b.dataset.from === (state?.label ?? prefs.from));
    b.disabled = locked;
  }
  for (const i of document.querySelectorAll<HTMLInputElement>('#labWeights input')) {
    const k = +i.dataset.w!;
    i.value = String(state ? state.weights[k] : prefs.w[k]);
    i.disabled = locked;
    i.nextElementSibling!.textContent = `×${(+i.value).toFixed(1)}`;
  }
  for (const b of document.querySelectorAll<HTMLButtonElement>('#labSize [data-size]')) {
    b.classList.toggle('on', b.dataset.size === prefs.size);
    b.disabled = locked;
  }
  $('#labSizeHint').textContent = SIZES[prefs.size as Size].label;
  const workers = $<HTMLInputElement>('#labWorkers');
  workers.value = String(prefs.workers);
  $('#labWorkersN').textContent = `${prefs.workers} of ${Pool.cores()}`;
  const startBtn = $<HTMLButtonElement>('#labStart');
  const done = !!state && state.gens > 0 && state.gen >= state.gens;
  startBtn.textContent = running ? (pausing ? 'Pausing…' : 'Pause') : state ? (done ? 'Finished' : 'Continue') : 'Start training';
  startBtn.disabled = done || pausing;
  $<HTMLButtonElement>('#labReset').disabled = !state || running;
  const has = !!state?.history.length;
  $<HTMLButtonElement>('#labDownload').disabled = !has;
  $<HTMLButtonElement>('#labSaveBtn').disabled = !has;
  const name = $<HTMLInputElement>('#labName');
  name.disabled = !has;
  if (has && !name.value) name.value = freeName(`${state!.label.replace(/-t\d+$/, '')}-t`);
  $('#labMineN').textContent = strategies().length ? String(strategies().length) : '';
  $('#labStatus').innerHTML = error ? `<span class="err">Error: ${esc(error)}</span>` : statusHtml();
  const card = !state ? '' : running ? `Training ${state.label}: generation ${state.gen + 1}${state.gens ? ` of ${state.gens}` : ''}…` : `${state.label}: ${state.gen} generations trained`;
  H.status(card);
}

function statusHtml(): string {
  const ms = gameMs.length ? gameMs.reduce((a, b) => a + b) / gameMs.length : 0;
  const z = SIZES[prefs.size as Size];
  const games = state?.games ?? Math.max(2, Math.min(z.maxGames, prefs.workers));
  const ticks = state?.ticks ?? z.minutes * 1500;
  const speed = ms ? `${Math.round(ticks / 25 / (ms / 1000))}× real time per worker` : '';
  // A generation = ceil(games / workers) rounds of one game each.
  const genSecs = ms ? (Math.ceil(games / prefs.workers) * ms) / 1000 : 0;
  if (!state) {
    return ms ? `About ${fmtDur(genSecs * z.gens)} for the whole run · ${speed}` : `${games} games per generation, run ${Math.min(games, prefs.workers)} at a time`;
  }
  const now = elapsed + (running ? (performance.now() - t0) / 1000 : 0);
  const left = state.gens ? Math.max(0, state.gens - state.gen) : 0;
  const parts = [`Generation <b>${Math.min(state.gen + (running ? 1 : 0), state.gens || Infinity)}</b>${state.gens ? ` of ${state.gens}` : ''}`, `${fmtDur(now)} so far`];
  if (running && left && genSecs) parts.push(`about ${fmtDur(left * genSecs)} left`);
  if (speed) parts.push(speed);
  return parts.join(' · ');
}

// ---- charts ---------------------------------------------------------------

function sizeCanvas(c: HTMLCanvasElement, h: number): CanvasRenderingContext2D {
  const dpr = devicePixelRatio || 1;
  const w = c.clientWidth;
  c.style.height = `${h}px`;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  const x = c.getContext('2d')!;
  x.setTransform(dpr, 0, 0, dpr, 0, 0);
  x.clearRect(0, 0, w, h);
  return x;
}

const PAD = { l: 44, r: 12, t: 12, b: 26 };

function genAt(c: HTMLCanvasElement, x: number): number {
  const n = state?.history.length ?? 0;
  if (!n) return -1;
  const w = c.clientWidth - PAD.l - PAD.r;
  const i = Math.round(((x - PAD.l) / w) * Math.max(1, n - 1));
  return Math.max(0, Math.min(n - 1, i));
}

function draw(): void {
  drawScore();
  drawGenes();
}

function drawScore(): void {
  const c = $<HTMLCanvasElement>('#labChart');
  const h = 260;
  const x = sizeCanvas(c, h);
  const w = c.clientWidth;
  const hist = state?.history ?? [];
  x.font = '12px ui-sans-serif, system-ui, sans-serif';
  if (!hist.length) {
    x.fillStyle = '#8592b8';
    x.textAlign = 'center';
    x.fillText(state ? 'Generation 1 is playing…' : 'Each generation adds a point here. Press Start training.', w / 2, h / 2);
    return;
  }
  const n = hist.length;
  let hi = 1.2;
  for (const g of hist) for (const v of [...g.totals, g.t[3], g.t[4]]) if (Number.isFinite(v)) hi = Math.max(hi, v);
  hi *= 1.08;
  const px = (i: number) => PAD.l + (n === 1 ? (w - PAD.l - PAD.r) / 2 : (i / (n - 1)) * (w - PAD.l - PAD.r));
  const py = (v: number) => PAD.t + (1 - v / hi) * (h - PAD.t - PAD.b);
  // Grid + axis.
  x.strokeStyle = C.grid;
  x.fillStyle = '#8592b8';
  x.textAlign = 'right';
  x.lineWidth = 1;
  const step = hi > 6 ? 2 : hi > 3 ? 1 : 0.5;
  for (let v = 0; v <= hi; v += step) {
    x.beginPath(); x.moveTo(PAD.l, py(v)); x.lineTo(w - PAD.r, py(v)); x.stroke();
    x.fillText(v.toFixed(1), PAD.l - 6, py(v) + 4);
  }
  x.textAlign = 'center';
  const every = Math.max(1, Math.ceil(n / 10));
  for (let i = 0; i < n; i += every) x.fillText(String(i + 1), px(i), h - 8);
  // "Average opponent" line at 1.0.
  x.setLineDash([2, 4]);
  x.strokeStyle = 'rgba(255,255,255,.35)';
  x.beginPath(); x.moveTo(PAD.l, py(1)); x.lineTo(w - PAD.r, py(1)); x.stroke();
  x.setLineDash([]);
  // Selected / hovered generation.
  for (const [g, a] of [[selected, 0.12], [hoverGen, 0.08]] as const) {
    if (g < 0 || g >= n) continue;
    x.fillStyle = `rgba(110,231,255,${a})`;
    x.fillRect(px(g) - 6, PAD.t, 12, h - PAD.t - PAD.b);
  }
  // Every candidate's score: shows how noisy one game is.
  x.fillStyle = C.dots;
  hist.forEach((g, i) => { for (const v of g.totals) { x.beginPath(); x.arc(px(i), py(v), 1.8, 0, Math.PI * 2); x.fill(); } });
  const line = (f: (g: TrainGen) => number, color: string, width: number, dash: number[] = []) => {
    x.strokeStyle = color; x.lineWidth = width; x.setLineDash(dash);
    x.beginPath();
    hist.forEach((g, i) => { const v = f(g); if (Number.isFinite(v)) { if (i === 0) x.moveTo(px(i), py(v)); else x.lineTo(px(i), py(v)); } });
    x.stroke();
    if (n === 1) { x.fillStyle = color; x.beginPath(); x.arc(px(0), py(f(hist[0])), 3, 0, Math.PI * 2); x.fill(); }
    x.setLineDash([]);
  };
  line((g) => g.t[3], C.start, 1.5, [5, 4]);
  line((g) => g.t[1], C.mean, 1.5);
  line((g) => g.t[0], C.best, 1.2);
  line((g) => g.t[4], C.champ, 2.5);
}

function genTip(i: number, g: TrainGen): string {
  const f = (v: number) => v.toFixed(2);
  return [
    `**Generation ${i + 1}**`,
    `**Champion ${f(g.t[4])}** (average over ${g.evals} generation${g.evals === 1 ? '' : 's'})`,
    `Best this generation ${f(g.t[0])} · average ${f(g.t[1])}`,
    `Starting bot ${f(g.t[3])}`,
    '1.0 = as good as an average opponent.',
    '**Click** for the details and its games.',
  ].join('\n');
}

/** Gene drift: one row per gene, one column per generation; color = the champion's value. */
function drawGenes(): void {
  const c = $<HTMLCanvasElement>('#labGenes');
  const genes = state?.genes ?? [];
  const many = genes.length > 40;
  const rowH = many ? Math.max(1, Math.min(3, Math.floor(330 / Math.max(1, genes.length)))) : 16;
  const h = Math.max(40, genes.length * rowH + 4);
  const x = sizeCanvas(c, h);
  const w = c.clientWidth;
  const hist = state?.history ?? [];
  const left = 112;
  x.font = '11px ui-sans-serif, system-ui, sans-serif';
  $('#labGenesHint').textContent = !state ? '' : many
    ? `Each row is one of the ${genes.length} weights of the net. Black = same as the starting bot · cyan = raised · orange = lowered.`
    : 'Each row is one setting. Dark = low end of its range · cyan = middle · yellow = high end. First column = the starting bot.';
  if (!state) {
    x.fillStyle = '#8592b8';
    x.textAlign = 'center';
    x.fillText('How every setting of the bot changes, generation by generation.', w / 2, h / 2 + 4);
    return;
  }
  const n = Math.max(1, hist.length);
  const cw = (w - left - 4) / (n + 1);
  if (many) {
    // Label the net's weight blocks.
    x.fillStyle = '#8592b8';
    x.textAlign = 'right';
    let y = 2;
    for (const [label, n] of netBlocks(state.kind, genes.length)) {
      x.fillRect(left - 4, y, 1, n * rowH);
      x.fillText(label, left - 10, y + Math.min(n * rowH, 24) / 2 + 4);
      y += n * rowH;
    }
  }
  genes.forEach(([name, lo, hi], r) => {
    const y = 2 + r * rowH;
    if (!many) {
      x.fillStyle = '#8592b8';
      x.textAlign = 'right';
      x.fillText(name, left - 8, y + rowH - 4);
    }
    const s0 = state!.start[r];
    const col = many ? (v: number) => diverge(((v - s0) / Math.max(1e-9, hi - lo)) * 8) : (v: number) => heat((v - lo) / Math.max(1e-9, hi - lo));
    // Column 0: the starting genome.
    x.fillStyle = col(state!.start[r]);
    x.fillRect(left, y, cw - 1, rowH - (many ? 0 : 2));
    hist.forEach((g, i) => {
      x.fillStyle = col(g.champ[r]);
      x.fillRect(left + (i + 1) * cw, y, Math.ceil(cw), rowH - (many ? 0 : 2));
    });
  });
  if (selected >= 0 && selected < hist.length) {
    x.strokeStyle = '#fff';
    x.lineWidth = 1;
    x.strokeRect(left + (selected + 1) * cw + 0.5, 1.5, Math.ceil(cw) - 1, genes.length * rowH);
  }
}

/** The net's weight blocks, top to bottom: [label, rows]. */
function netBlocks(kind: string, total: number): [string, number][] {
  const [ni, nh, no] = kind === 'radar' ? [36, 8, 4] : kind === 'neural' ? [13, 6, 4] : [0, 0, 0];
  if (nh * ni + nh + no * nh + no !== total) return [['weights', total]];
  return [['input → hidden', nh * ni], ['hidden bias', nh], ['hidden → output', no * nh], ['output bias', no]];
}

/** Change: orange (lower) → black (same) → cyan (higher); t in -1..1. */
function diverge(t: number): string {
  t = Math.max(-1, Math.min(1, t));
  const [r, g, b] = t < 0 ? [240, 138, 52] : [110, 231, 255];
  const a = Math.abs(t) ** 0.7;
  return `rgb(${Math.round(12 + (r - 12) * a)},${Math.round(16 + (g - 16) * a)},${Math.round(30 + (b - 30) * a)})`;
}

/** Dark blue → cyan → yellow. */
function heat(t: number): string {
  t = Math.max(0, Math.min(1, t));
  const stops = [[20, 30, 70], [43, 182, 217], [255, 210, 79]];
  const s = t < 0.5 ? 0 : 1;
  const u = t < 0.5 ? t * 2 : t * 2 - 1;
  const [a, b] = [stops[s], stops[s + 1]];
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * u)).join(',')})`;
}

function geneTip(c: HTMLCanvasElement, ox: number, oy: number): string | undefined {
  if (!state) return;
  const genes = state.genes;
  const many = genes.length > 40;
  const rowH = many ? Math.max(1, Math.min(3, Math.floor(330 / Math.max(1, genes.length)))) : 16;
  const r = Math.floor((oy - 2) / rowH);
  if (r < 0 || r >= genes.length) return;
  const left = 112;
  const n = Math.max(1, state.history.length);
  const cw = (c.clientWidth - left - 4) / (n + 1);
  const col = Math.floor((ox - left) / cw) - 1;
  const [name, lo, hi] = genes[r];
  const g = state.history[Math.max(0, Math.min(state.history.length - 1, col))];
  const f = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2));
  const lines = [`**${name}** · range ${f(lo)} … ${f(hi)}`, `Starting bot: ${f(state.start[r])}`];
  if (g && col >= 0) lines.push(`Champion after generation ${col + 1}: **${f(g.champ[r])}**`, `Population average: ${f(g.popMean[r])}`);
  lines.push(many ? 'Black = unchanged · cyan = raised · orange = lowered' : 'Dark = low · cyan = middle · yellow = high');
  return lines.join('\n');
}

// ---- selected generation ------------------------------------------------------

function renderGen(): void {
  const el = $('#labGen');
  const g = state?.history[selected];
  if (!state || !g) {
    el.innerHTML = '<p class="hint">Click a generation in the chart to see its scores and watch its games.</p>';
    return;
  }
  const row = (k: number, s: Score6) => {
    const raw = s[3 + k];
    const shown = k === 0 ? `${(raw * 100).toFixed(0)}%` : k === 1 ? (raw * 100).toFixed(1) : `${(raw * 100).toFixed(1)}%`;
    return `<td>${shown} <span class="hint">×${s[k].toFixed(2)}</span></td>`;
  };
  const rows = PARTS.map((p, k) => `<tr><td data-tip="${esc(PART_TIPS[k])}"><span class="tt">${p}</span> <span class="hint">×${state!.weights[k]}</span></td>${row(k, g.best)}${row(k, g.mean)}${row(k, g.start)}</tr>`).join('');
  const games = Array.from({ length: state.games }, (_, k) => `<button data-game="${k}" data-tip="**Watch game ${k + 1}** of generation ${selected + 1}\nReplays it with every bot: candidates are named g${selected + 1}·#1, #2…, the starting bot is “start”.">Game ${k + 1}</button>`).join('');
  el.innerHTML = `
    <h3>Generation ${selected + 1}</h3>
    <table class="labparts"><tr><th></th><th>Best candidate</th><th>Average candidate</th><th>Starting bot</th></tr>${rows}
    <tr class="tot"><td>Score</td><td>${g.t[0].toFixed(2)}</td><td>${g.t[1].toFixed(2)}</td><td>${g.t[3].toFixed(2)}</td></tr></table>
    <p class="hint">Raw value, then <b>×</b> = compared with the average opponent. Place: 100 = always 1st, 50 = always 2nd.</p>
    <div class="labgames"><span class="hint">Watch its games:</span> ${games}</div>`;
  el.querySelector('.labgames')!.addEventListener('click', (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-game]');
    if (b) void watch(selected, +b.dataset.game!, b);
  });
}

async function watch(gen: number, game: number, b: HTMLButtonElement): Promise<void> {
  const n = H.W.train_job(gen, game);
  if (!n) return;
  const job = out(n);
  const label = b.textContent;
  b.disabled = true;
  b.textContent = 'Recording…';
  try {
    const r = await H.pool.run({ type: 'record', job });
    hideTip();
    $('#lab').classList.add('hidden');
    await H.openReplay(r.bytes!);
  } catch (e) {
    error = e instanceof Error ? e.message : String(e);
    syncForm();
  } finally {
    b.disabled = false;
    b.textContent = label;
  }
}

function download(): void {
  const n = H.W.train_champion();
  if (!n) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([out(n)], { type: 'text/plain' }));
  a.download = `${state?.label ?? 'bot'}-trained.genome`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---- saving, resuming, my strategies ----------------------------------------

const RUN_KEY = 'lab-run';

/** Store the run after every generation, so a reload can continue it. */
function persistRun(): void {
  for (const keep of [5, 0]) {
    const n = H.W.train_save(keep);
    if (!n) return;
    try {
      localStorage.setItem(RUN_KEY, JSON.stringify({ text: out(n), elapsed, size: prefs.size }));
      return;
    } catch {
      // Over the storage quota: try again without the old populations.
    }
  }
}

function restoreRun(): void {
  const raw = localStorage.getItem(RUN_KEY);
  if (!raw) return;
  try {
    const saved = JSON.parse(raw) as { text: string; elapsed: number; size: Size };
    input(saved.text);
    const r = H.W.train_load();
    if (r < 0) throw new Error(out(-r));
    refresh();
    elapsed = saved.elapsed;
    if (saved.size) prefs.size = saved.size;
    selected = (state?.history.length ?? 0) - 1;
    syncForm();
  } catch (e) {
    console.warn('could not restore the training run:', e);
    localStorage.removeItem(RUN_KEY);
    H.W.train_clear();
    state = null;
  }
}

function saveChampion(): void {
  if (!state?.history.length) return;
  const name = $<HTMLInputElement>('#labName').value.trim();
  const msg = $('#labSaveMsg');
  const problem = nameProblem(name);
  if (problem) { msg.innerHTML = `<span class="err">${esc(problem)}</span>`; return; }
  const p = parse(out(H.W.train_champion()));
  if (!p) return;
  const last = state.history[state.history.length - 1];
  addStrategy(name, p.kind, p.genome, { from: state.label, score: last.t[4] });
  msg.innerHTML = `Saved as <b>${esc(name)}</b>. Find it under My strategies.`;
  $<HTMLInputElement>('#labName').value = freeName(`${state.label.replace(/-t\d+$/, '')}-t`);
}

function importText(text: string, fallback: string): boolean {
  const p = parse(text);
  if (!p) { showShared(`<span class="err">That file is not a genome.</span>`); return false; }
  const name = nameProblem(p.label) ? freeName(`${(p.label || fallback).replace(/-?\d+$/, '')}-`) : p.label;
  addStrategy(name, p.kind, p.genome);
  showShared(`Added <b>${esc(name)}</b> (${esc(p.kind)}).`);
  return true;
}

function showShared(html: string): void {
  $('#labShared').innerHTML = html ? `<div class="shared">${html}</div>` : '';
}

/** A share link was opened: offer to add the strategy. Returns false if the hash is not one. */
export function openShared(hash: string): boolean {
  const s = decodeShare(hash);
  if (!s) return false;
  openLab('mine');
  const exists = strategies().find((m) => m.name === s.name);
  const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => Math.fround(v) === Math.fround(b[i]));
  if (exists && same(parse(exists.text)?.genome ?? [], s.genome)) {
    showShared(`<b>${esc(s.name)}</b> is already one of your strategies.`);
    return true;
  }
  showShared(`Someone shared the strategy <b>${esc(s.name)}</b> (${esc(s.kind)}) with you. <button id="labAddShared" class="primary">Add to my strategies</button>`);
  $('#labAddShared').onclick = () => {
    const name = nameProblem(s.name) ? freeName(`${s.name}-`) : s.name;
    addStrategy(name, s.kind, s.genome, { from: 'shared link' });
    showShared(`Added <b>${esc(name)}</b>.`);
  };
  return true;
}

function renderMine(): void {
  const list = strategies();
  $('#labMineN').textContent = list.length ? String(list.length) : '';
  const el = $('#labMine');
  if (!list.length) {
    el.innerHTML = '<p class="hint">None yet. Train a bot and press <b>Save</b>, import a .genome file, or open a share link.</p>';
    return;
  }
  const date = (t: number) => new Date(t).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  el.innerHTML = `<table class="mine"><tr><th>Name</th><th>Algorithm</th><th>Origin</th><th data-tip="**Champion score** when it was saved\n1.0 = as good as an average opponent in training.">Score</th><th>Saved</th><th></th></tr>
    ${list.map((s: MyStrategy) => `<tr>
      <td><span class="dot" style="background:${strategyCss(s.name)}"></span><b>${esc(s.name)}</b></td>
      <td>${esc(s.kind)}</td>
      <td class="hint">${s.from ? (s.from === 'shared link' ? 'shared link' : `trained from ${esc(s.from)}`) : 'imported'}</td>
      <td>${s.score != null ? s.score.toFixed(2) : '–'}</td>
      <td class="hint">${date(s.saved)}</td>
      <td class="acts">
        <button data-act="play" data-name="${esc(s.name)}" data-tip="**Play against it**\nA game with 40 of these among the usual bots.">Play against</button>
        <button data-act="compare" data-name="${esc(s.name)}" data-tip="**Compare**\nAgainst the built-in strategies, in the Compare tab.">Compare</button>
        <button data-act="train" data-name="${esc(s.name)}" data-tip="**Train more**\nA new training run starting from this strategy.">Train more</button>
        <button data-act="share" data-name="${esc(s.name)}" data-tip="**Copy a share link**\nAnyone opening it can add this strategy.">Share link</button>
        <button data-act="download" data-name="${esc(s.name)}" data-tip="**Download** as a .genome file">⇩</button>
        <button data-act="delete" data-name="${esc(s.name)}" class="danger" data-tip="**Delete** from this browser">✕</button>
      </td></tr>`).join('')}</table>`;
}

function mineAction(act: string, name: string, b: HTMLElement): void {
  const s = strategies().find((m) => m.name === name);
  if (!s) return;
  hideTip();
  if (act === 'play') {
    $('#lab').classList.add('hidden');
    H.play(`${name}:40, hunter:35, farmer:35, coward:25, neural:20, radar:20, random:5`);
  } else if (act === 'compare') {
    compareWith(name);
    showTab('compare');
  } else if (act === 'train') {
    if (running) { showShared('<span class="err">Pause and reset the current training run first.</span>'); return; }
    if (state) reset();
    prefs.from = name;
    savePrefs();
    renderFrom();
    showTab('train');
  } else if (act === 'share') {
    const url = shareUrl(s);
    void navigator.clipboard?.writeText(url).then(
      () => { b.textContent = 'Link copied ✓'; setTimeout(() => { b.textContent = 'Share link'; }, 1800); },
      () => showShared(`Share link: <code>${esc(url)}</code>`),
    );
  } else if (act === 'download') {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([s.text], { type: 'text/plain' }));
    a.download = `${s.name}.genome`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } else if (act === 'delete') {
    if (b.dataset.sure) removeStrategy(name);
    else { b.dataset.sure = '1'; b.textContent = 'Delete?'; setTimeout(() => { if (b.isConnected) { delete b.dataset.sure; b.textContent = '✕'; } }, 2500); }
  }
}
