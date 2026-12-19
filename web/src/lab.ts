// Training lab: runs the evolution strategy (Rust `Trainer` in the page's
// wasm) with the games spread over a pool of workers, and draws what happens.
// Training is open-ended: start, pause, continue, as long as you like.
import { compareWith, initCompare, renderCompare } from './compare';
import { addStrategy, decodeShare, freeName, nameProblem, onStrategiesChange, parse, removeStrategy, shareUrl, strategies, strategyCss } from './library';
import { Pool } from './pool';
import { hideTip, showTip } from './tips';
import type { AgariumExports, MyStrategy, TrainGen, TrainState } from './types';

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

/** The project's repository: where "propose" opens a pull request. */
const REPO = 'vonox7/agarium';
const BUILTIN = ['hunter', 'farmer', 'coward', 'neural', 'radar'];
const PARTS = ['Time alive', 'Leaderboard place', 'Size'];
const PART_TIPS = [
  '**Time alive**\nShare of the game the bot is alive.\nDead time (waiting to respawn) counts as 0.',
  '**Leaderboard place**\nTop-heavy: 1st place counts 1, 2nd ½, 3rd ⅓, 10th 1/10…\nBeing on top is worth far more than being 20th.',
  '**Size**\nMass as a share of the current leader’s mass.',
];
const C = { now: '#ffd24f', trend: '#ffd24f', dots: 'rgba(143,156,255,.4)', grid: 'rgba(120,150,220,.14)' };
/** A run's fixed shape: center + 12 pairs of trial changes (24 for nets), 2-minute games, 3 copies each. */
const PAIRS = 12;
const COPIES = 3;
const MINUTES = 2;
/** Test the current bot against the built-in every this many generations. */
const TEST_EVERY = 10;
const TEST_GAMES = 24;

const $ = <T extends HTMLElement = HTMLElement>(s: string): T => document.querySelector<T>(s)!;
const dec = new TextDecoder();
const enc = new TextEncoder();
const fmtDur = (s: number): string => (s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${(s / 3600).toFixed(1)} h`);
const small = (): boolean => matchMedia('(max-width: 700px), (pointer: coarse)').matches;
const pct = (r: number): string => `${r >= 1 ? '+' : '−'}${Math.abs((r - 1) * 100).toFixed(0)}%`;

let H: LabHooks;
let state: TrainState | null = null;
let running = false;
let pausing = false;
/** Bumped by Reset: results of an older run are dropped. */
let runId = 0;
let selected = -1;
let hoverGen = -1;
/** Last error, shown under the buttons until the next start. */
let error = '';
let t0 = 0;
let elapsed = 0;
/** Recent ms per game, for the speed estimate. */
const gameMs: number[] = [];
/** Net weights view: change since the start, or the weights themselves. */
let netMode: 'change' | 'weights' = 'change';

/** Result of the last test against the built-in strategy. */
interface Test { gen: number; ratio: number; se: number; z: number; games: number; base: string; text: string }
let test: Test | null = null;
let testing = false;

const prefs = {
  from: 'hunter',
  w: [1, 1, 1] as [number, number, number],
  workers: small() ? 2 : Math.max(1, Pool.cores() - 1),
  ...JSON.parse(localStorage.getItem('lab') ?? '{}'),
};
const savePrefs = () => localStorage.setItem('lab', JSON.stringify({ from: prefs.from, w: prefs.w, workers: prefs.workers }));

function out(n: number): string {
  return dec.decode(new Uint8Array(H.W.memory.buffer, H.W.out_ptr(), n));
}
function input(text: string): void {
  const b = enc.encode(text);
  const ptr = H.W.in_buf(b.length); // may grow memory: read the buffer after
  new Uint8Array(H.W.memory.buffer, ptr, b.length).set(b);
}
function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;');
}

export function initLab(hooks: LabHooks): void {
  H = hooks;
  H.pool.resize(prefs.workers);
  $('#labFrom').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-from]');
    if (b && !state) { prefs.from = b.dataset.from!; savePrefs(); syncForm(); }
  };
  const sliders = $('#labWeights');
  sliders.innerHTML = PARTS.map((p, k) => `<label data-tip="${esc(PART_TIPS[k])}"><span>${p}</span><input type="range" min="0" max="3" step="0.5" data-w="${k}"><b></b></label>`).join('');
  sliders.oninput = (e) => {
    const i = e.target as HTMLInputElement;
    if (i.dataset.w && !state) { prefs.w[+i.dataset.w] = +i.value; savePrefs(); syncForm(); }
  };
  const workers = $<HTMLInputElement>('#labWorkers');
  workers.max = String(Pool.cores());
  workers.oninput = () => { prefs.workers = +workers.value; H.pool.resize(prefs.workers); savePrefs(); syncForm(); };
  $('#labStart').onclick = () => (running ? pause() : start());
  $('#labReset').onclick = reset;
  $('#labDownload').onclick = download;
  $('#labSaveBtn').onclick = saveChampion;
  $('#labName').onkeydown = (e) => { if (e.key === 'Enter') saveChampion(); };
  $('#labTest').onclick = () => void runTest();
  $('#labPR').onclick = openPR;
  $('#labNetMode').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-nm]');
    if (b) { netMode = b.dataset.nm as typeof netMode; draw(); }
  };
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
  const chart = $<HTMLCanvasElement>('#labChart');
  chart.onmousemove = (e) => {
    hoverGen = genAt(chart, e.offsetX);
    drawScore();
    const g = state?.history[hoverGen];
    if (g) showTip(genTip(hoverGen), e.clientX, e.clientY); else hideTip();
  };
  chart.onmouseleave = () => { hoverGen = -1; hideTip(); drawScore(); };
  chart.onclick = (e) => { const g = genAt(chart, e.offsetX); if (g >= 0) { selected = g; draw(); renderGen(); } };
  const genes = $<HTMLCanvasElement>('#labGenes');
  genes.onmousemove = (e) => { const t = geneTip(genes, e.offsetX, e.offsetY); if (t) showTip(t, e.clientX, e.clientY); else hideTip(); };
  genes.onmouseleave = hideTip;
  addEventListener('resize', () => { if (!$('#lab').classList.contains('hidden')) draw(); });
  initCompare({ pool: H.pool, openReplay: H.openReplay, weights: () => prefs.w, color: (n) => strategyCss(n) });
  onStrategiesChange(() => { renderFrom(); renderMine(); renderCompare(); });
  renderFrom();
  renderMine();
  restoreRun();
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
  if (!BUILTIN.includes(prefs.from) && !mine.some((s) => s.name === prefs.from)) prefs.from = 'hunter';
  $('#labFrom').innerHTML = [...BUILTIN, ...mine.map((s) => s.name)]
    .map((s) => `<button data-from="${esc(s)}"><span class="dot" style="background:${strategyCss(s)}"></span>${esc(s)}</button>`)
    .join('');
  syncForm();
}

function kindOf(name: string): string {
  return BUILTIN.includes(name) ? (name === 'neural' || name === 'radar' ? name : 'field') : (strategies().find((m) => m.name === name)?.kind ?? 'field');
}

function settingsText(): string {
  return [
    `from = ${prefs.from}`,
    // Nets have ~100+ weights: more pairs for a usable direction estimate.
    `pairs = ${kindOf(prefs.from) === 'field' ? PAIRS : PAIRS * 2}`,
    `games = ${Math.max(4, Math.min(12, prefs.workers))}`,
    `copies = ${COPIES}`,
    `minutes = ${MINUTES}`,
    `gens = 0`,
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
    test = null;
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
  running = pausing = testing = false;
  state = null;
  test = null;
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
  // Every few generations (and when pausing): is it really better than the built-in?
  if (!failed && canPropose() === null && (state!.gen % TEST_EVERY === 0 || pausing)) await runTest();
  if (id !== runId) return;
  if (failed || pausing) {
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
  $('#labLocked').classList.toggle('hidden', !locked);
  const workers = $<HTMLInputElement>('#labWorkers');
  workers.value = String(prefs.workers);
  $('#labWorkersN').textContent = `${prefs.workers} of ${Pool.cores()}`;
  const startBtn = $<HTMLButtonElement>('#labStart');
  startBtn.textContent = running ? (pausing ? 'Pausing…' : 'Pause') : state ? 'Continue training' : 'Start training';
  startBtn.disabled = pausing;
  $<HTMLButtonElement>('#labReset').disabled = !state || running;
  const has = !!state?.history.length;
  $<HTMLButtonElement>('#labDownload').disabled = !has;
  $<HTMLButtonElement>('#labSaveBtn').disabled = !has;
  const name = $<HTMLInputElement>('#labName');
  name.disabled = !has;
  if (has && !name.value) name.value = freeName(`${state!.label.replace(/-t\d+$/, '')}-t`);
  $('#labMineN').textContent = strategies().length ? String(strategies().length) : '';
  $('#labStatus').innerHTML = error ? `<span class="err">Error: ${esc(error)}</span>` : statusHtml();
  renderPropose();
  const card = !state ? '' : running ? `Training ${state.label}: generation ${state.gen + 1}…` : `${state.label}: ${state.gen} generations trained (paused)`;
  H.status(card);
}

function statusHtml(): string {
  const ms = gameMs.length ? gameMs.reduce((a, b) => a + b) / gameMs.length : 0;
  const games = state?.games ?? Math.max(4, Math.min(12, prefs.workers));
  const ticks = state?.ticks ?? MINUTES * 1500;
  const speed = ms ? `${Math.round(ticks / 25 / (ms / 1000))}× real time per worker` : '';
  const genSecs = ms ? (Math.ceil(games / prefs.workers) * ms) / 1000 : 0;
  if (!state) return `${games} games per generation, ${Math.min(games, prefs.workers)} at a time. Runs until you pause it.`;
  const now = elapsed + (running ? (performance.now() - t0) / 1000 : 0);
  const parts = [`Generation <b>${state.gen + (running ? 1 : 0)}</b>`, `${fmtDur(now)} so far`];
  if (genSecs) parts.push(`~${genSecs.toFixed(1)} s per generation`);
  if (speed) parts.push(speed);
  return parts.join(' · ');
}

// ---- scores relative to the starting bot ---------------------------------------

/** The starting bot's average over all generations so far: the 1.0 reference.
 *  (One generation's measurement of it is noisy; the long-run average is not.) */
function reference(): { total: number; part: number[]; raw: number[] } {
  const h = state?.history ?? [];
  const n = Math.max(1, h.length);
  const total = h.reduce((a, g) => a + g.t[4], 0) / n || 1;
  const part = [0, 1, 2].map((k) => h.reduce((a, g) => a + g.start[k], 0) / n || 1);
  const raw = [0, 1, 2].map((k) => h.reduce((a, g) => a + g.start[3 + k], 0) / n);
  return { total, part, raw };
}

/** The current bot's score per generation (relative to the start), and its trend. */
function series(): { now: number[]; trend: number[] } {
  const h = state?.history ?? [];
  const ref = reference().total;
  const now = h.map((g) => g.t[0] / ref);
  // Trend: average of the last 5 generations.
  const trend = now.map((_, i) => {
    const w = now.slice(Math.max(0, i - 4), i + 1);
    return w.reduce((a, b) => a + b, 0) / w.length;
  });
  return { now, trend };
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
  const ref = reference().total;
  const { now, trend } = series();
  let lo = 0.6, hi = 1.4;
  for (const v of now) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  for (const g of hist) for (const v of g.totals.slice(1)) { lo = Math.min(lo, v / ref); hi = Math.max(hi, v / ref); }
  lo = Math.max(0, lo - 0.05);
  hi += 0.05;
  const px = (i: number) => PAD.l + (n === 1 ? (w - PAD.l - PAD.r) / 2 : (i / (n - 1)) * (w - PAD.l - PAD.r));
  const py = (v: number) => PAD.t + (1 - (v - lo) / (hi - lo)) * (h - PAD.t - PAD.b);
  // Grid + axis.
  x.strokeStyle = C.grid;
  x.fillStyle = '#8592b8';
  x.textAlign = 'right';
  x.lineWidth = 1;
  const step = hi - lo > 2 ? 0.5 : hi - lo > 1 ? 0.25 : 0.1;
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    x.beginPath(); x.moveTo(PAD.l, py(v)); x.lineTo(w - PAD.r, py(v)); x.stroke();
    x.fillText(`${v.toFixed(step < 0.25 ? 1 : 2)}×`, PAD.l - 6, py(v) + 4);
  }
  x.textAlign = 'center';
  const every = Math.max(1, Math.ceil(n / 10));
  for (let i = 0; i < n; i += every) x.fillText(String(i + 1), px(i), h - 8);
  // The starting bot: 1.0 by definition.
  x.setLineDash([5, 4]);
  x.strokeStyle = 'rgba(255,255,255,.55)';
  x.beginPath(); x.moveTo(PAD.l, py(1)); x.lineTo(w - PAD.r, py(1)); x.stroke();
  x.setLineDash([]);
  x.textAlign = 'right';
  x.fillStyle = 'rgba(255,255,255,.6)';
  x.fillText('starting bot', w - PAD.r - 4, py(1) + 14);
  // Selected / hovered generation.
  for (const [g, a] of [[selected, 0.12], [hoverGen, 0.08]] as const) {
    if (g < 0 || g >= n) continue;
    x.fillStyle = `rgba(110,231,255,${a})`;
    x.fillRect(px(g) - 6, PAD.t, 12, h - PAD.t - PAD.b);
  }
  // Every trial change's score: shows how noisy one generation is.
  x.fillStyle = C.dots;
  hist.forEach((g, i) => { for (const v of g.totals.slice(1)) { x.beginPath(); x.arc(px(i), py(v / ref), 1.6, 0, Math.PI * 2); x.fill(); } });
  const line = (v: number[], color: string, width: number, alpha = 1) => {
    x.globalAlpha = alpha;
    x.strokeStyle = color; x.lineWidth = width;
    x.beginPath();
    v.forEach((y, i) => { if (i === 0) x.moveTo(px(i), py(y)); else x.lineTo(px(i), py(y)); });
    x.stroke();
    x.fillStyle = color;
    if (n === 1) { x.beginPath(); x.arc(px(0), py(v[0]), 3, 0, Math.PI * 2); x.fill(); }
    x.globalAlpha = 1;
  };
  line(now, C.now, 1.2, 0.5);
  line(trend, C.trend, 3);
  // Where the built-in tests happened.
  if (test && test.gen <= n) {
    const i = test.gen - 1;
    x.fillStyle = test.z >= 2.5 && test.ratio >= 1.03 ? '#5ee08a' : '#8592b8';
    x.beginPath(); x.arc(px(i), py(trend[i]), 5, 0, Math.PI * 2); x.fill();
  }
}

function genTip(i: number): string {
  const { now, trend } = series();
  const g = state!.history[i];
  return [
    `**Generation ${i + 1}**`,
    `Current bot: **${now[i].toFixed(2)}×** the starting bot this generation`,
    `Trend (last 5 generations): **${trend[i].toFixed(2)}×**`,
    `It moved ${(g.step * 100).toFixed(2)}% of the gene ranges after this generation.`,
    '**Click** for the details and its games.',
  ].join('\n');
}

// ---- genes --------------------------------------------------------------------

/** A weight matrix inside a net's genome: rows x cols weights (row-major), then optionally one bias per row. */
interface Grid { title: string; rows: string[]; cols: string[]; groups?: [string, number][]; at: number; bias?: number; rotate?: boolean }

const NEURAL_IN = ['food x', 'food y', 'danger x', 'danger y', 'prey x', 'prey y', 'virus x', 'virus y', 'wall x', 'wall y', 'size', 'split shot', 'merge ready'];
const OUTS = ['move x', 'move y', 'split', 'eject'];
const hidden = (n: number) => Array.from({ length: n }, (_, k) => `hidden ${k + 1}`);
const RADAR_F = ['food', 'threat', 'prey', 'obstacle'].flatMap((c) => ['ahead', 'beside', 'behind'].map((p) => `${c} ${p}`)).concat(['size', 'split shot', 'cells', 'merge ready']);
const RADAR_H = ['size', 'split shot', 'cells', 'merge ready', 'most prey', 'most threat'];

const NET_SHAPE: Record<string, Grid[]> = {
  neural: [
    { title: 'Inputs → hidden neurons', rows: hidden(6), cols: NEURAL_IN, at: 0, bias: 6 * 13, rotate: true },
    { title: 'Hidden neurons → outputs', rows: OUTS, cols: ['1', '2', '3', '4', '5', '6'], at: 6 * 13 + 6, bias: 6 * 13 + 6 + 4 * 6 },
  ],
  radar: [
    { title: 'What a direction looks like → hidden neurons (shared by all 8 directions)', rows: hidden(6), cols: RADAR_F, groups: [['food', 3], ['threat', 3], ['prey', 3], ['obstacle', 3], ['globals', 4]], at: 0, bias: 96, rotate: true },
    { title: 'Hidden neurons → direction score', rows: ['score'], cols: ['1', '2', '3', '4', '5', '6'], at: 102 },
    // Each unit: 6 weights then its bias.
    { title: 'Split and eject', rows: ['split', 'eject'], cols: [...RADAR_H, 'bias'], at: 108, rotate: true },
  ],
};

const isNet = (): boolean => !!state && !!NET_SHAPE[state.kind];

/** Where each weight sits in the matrix view. */
interface Cell { x: number; y: number; s: number; gene: number; label: string }
let cells: Cell[] = [];

function drawGenes(): void {
  const c = $<HTMLCanvasElement>('#labGenes');
  $('#labNetMode').classList.toggle('hidden', !isNet());
  for (const b of document.querySelectorAll<HTMLElement>('#labNetMode [data-nm]')) b.classList.toggle('on', b.dataset.nm === netMode);
  if (isNet()) return drawNet(c);
  const genes = state?.genes ?? [];
  const rowH = 16;
  const h = Math.max(40, genes.length * rowH + 4);
  const x = sizeCanvas(c, h);
  const w = c.clientWidth;
  const hist = state?.history ?? [];
  const left = 112;
  x.font = '11px ui-sans-serif, system-ui, sans-serif';
  $('#labGenesHint').textContent = state ? 'Each row is one setting, one column per generation. Dark = low end of its range · cyan = middle · yellow = high end. First column = the starting bot.' : '';
  if (!state) {
    x.fillStyle = '#8592b8';
    x.textAlign = 'center';
    x.fillText('How every setting of the bot changes, generation by generation.', w / 2, h / 2 + 4);
    return;
  }
  const n = Math.max(1, hist.length);
  const cw = (w - left - 4) / (n + 1);
  genes.forEach(([name, lo, hi], r) => {
    const y = 2 + r * rowH;
    x.fillStyle = '#8592b8';
    x.textAlign = 'right';
    x.fillText(name, left - 8, y + rowH - 4);
    const col = (v: number) => heat((v - lo) / Math.max(1e-9, hi - lo));
    x.fillStyle = col(state!.start[r]);
    x.fillRect(left, y, cw - 1, rowH - 2);
    hist.forEach((g, i) => {
      x.fillStyle = col(g.champ[r]);
      x.fillRect(left + (i + 1) * cw, y, Math.ceil(cw), rowH - 2);
    });
  });
  if (selected >= 0 && selected < hist.length) {
    x.strokeStyle = '#fff';
    x.lineWidth = 1;
    x.strokeRect(left + (selected + 1) * cw + 0.5, 1.5, Math.ceil(cw) - 1, genes.length * rowH);
  }
}

/** The net as its weight matrices, at the selected generation. */
function drawNet(c: HTMLCanvasElement): void {
  const grids = NET_SHAPE[state!.kind];
  const g = state!.history[selected]?.champ ?? state!.current;
  const start = state!.start;
  const w = c.clientWidth;
  const left = 96;
  const maxCols = Math.max(...grids.map((q) => q.cols.length + (q.bias != null ? 1 : 0)));
  const s = Math.max(8, Math.min(26, Math.floor((w - left - 16) / maxCols)));
  // Layout pass: heights.
  const heads = grids.map((q) => (q.groups ? 34 : q.rotate ? 78 : 30));
  let h = 4;
  const tops = grids.map((q, k) => { const t = h + heads[k]; h = t + q.rows.length * s + 18; return t; });
  const x = sizeCanvas(c, h);
  cells = [];
  x.font = '11px ui-sans-serif, system-ui, sans-serif';
  const gen = state!.history[selected] ? `after generation ${selected + 1}` : 'now';
  $('#labGenesHint').textContent = netMode === 'change'
    ? `All ${start.length} weights ${gen}. Black = same as the starting bot · cyan = raised · orange = lowered.`
    : `All ${start.length} weights ${gen}. Cyan = positive (excites) · orange = negative (inhibits) · black = 0 (no connection).`;
  const color = (i: number) => (netMode === 'change' ? diverge((g[i] - start[i]) / 1.5) : diverge(g[i] / 4));
  grids.forEach((q, k) => {
    const top = tops[k];
    x.fillStyle = '#dfe7ff';
    x.textAlign = 'left';
    x.fillText(q.title, left, top - heads[k] + 12);
    x.fillStyle = '#8592b8';
    if (q.groups) {
      let col = 0;
      for (const [name, n] of q.groups) {
        x.textAlign = 'center';
        x.fillText(name, left + (col + n / 2) * s, top - 6);
        x.fillRect(left + col * s, top - 3, n * s - 2, 1);
        col += n;
      }
    } else if (q.rotate) {
      q.cols.forEach((name, i) => {
        x.save();
        x.translate(left + i * s + s / 2 + 3, top - 4);
        x.rotate(-Math.PI / 3);
        x.textAlign = 'left';
        x.fillText(name, 0, 0);
        x.restore();
      });
    } else {
      q.cols.forEach((name, i) => { x.textAlign = 'center'; x.fillText(name, left + i * s + s / 2, top - 6); });
    }
    if (q.bias != null) { x.textAlign = 'center'; x.fillText('bias', left + q.cols.length * s + 6 + s / 2, top - 6); }
    const nc = q.cols.length;
    q.rows.forEach((row, r) => {
      x.fillStyle = '#8592b8';
      x.textAlign = 'right';
      x.fillText(row, left - 8, top + r * s + s / 2 + 4);
      for (let i = 0; i <= nc; i++) {
        if (i === nc && q.bias == null) break;
        const gi = i < nc ? q.at + r * nc + i : q.bias! + r;
        const cx = left + i * s + (i === nc ? 6 : 0);
        x.fillStyle = color(gi);
        x.fillRect(cx, top + r * s, s - 1, s - 1);
        cells.push({ x: cx, y: top + r * s, s, gene: gi, label: i < nc ? `${q.cols[i]} → ${row}` : `bias of ${row}` });
      }
    });
  });
}

/** Change: orange (lower) → black (same) → cyan (higher); t in -1..1. */
function diverge(t: number): string {
  t = Math.max(-1, Math.min(1, t));
  const [r, g, b] = t < 0 ? [240, 138, 52] : [110, 231, 255];
  const a = Math.abs(t) ** 0.6;
  return `rgb(${Math.round(16 + (r - 16) * a)},${Math.round(20 + (g - 20) * a)},${Math.round(36 + (b - 36) * a)})`;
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
  const f = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2));
  if (isNet()) {
    const cell = cells.find((q) => ox >= q.x && ox < q.x + q.s && oy >= q.y && oy < q.y + q.s);
    if (!cell) return;
    const g = state.history[selected]?.champ ?? state.current;
    return [`**${cell.label}**`, `Starting bot: ${f(state.start[cell.gene])}`, `Now: **${f(g[cell.gene])}** (${g[cell.gene] >= state.start[cell.gene] ? '+' : ''}${f(g[cell.gene] - state.start[cell.gene])})`, 'Range −4 … +4'].join('\n');
  }
  const genes = state.genes;
  const rowH = 16;
  const r = Math.floor((oy - 2) / rowH);
  if (r < 0 || r >= genes.length) return;
  const left = 112;
  const n = Math.max(1, state.history.length);
  const cw = (c.clientWidth - left - 4) / (n + 1);
  const col = Math.floor((ox - left) / cw) - 1;
  const [name, lo, hi] = genes[r];
  const g = state.history[Math.max(0, Math.min(state.history.length - 1, col))];
  const lines = [`**${name}** · range ${f(lo)} … ${f(hi)}`, `Starting bot: ${f(state.start[r])}`];
  if (g && col >= 0) lines.push(`Generation ${col + 1}: **${f(g.champ[r])}**`);
  lines.push('Dark = low · cyan = middle · yellow = high');
  return lines.join('\n');
}

// ---- selected generation ------------------------------------------------------

function renderGen(): void {
  const el = $('#labGen');
  const g: TrainGen | undefined = state?.history[selected];
  if (!state || !g) {
    el.innerHTML = '<p class="hint">Click a generation in the chart to see its scores and watch its games.</p>';
    return;
  }
  const ref = reference();
  const raw = (k: number, v: number) => (k === 0 ? `${(v * 100).toFixed(0)}%` : k === 1 ? (v * 100).toFixed(1) : `${(v * 100).toFixed(1)}%`);
  const rows = PARTS.map((p, k) => {
    const r = g.center[k] / ref.part[k];
    return `<tr><td data-tip="${esc(PART_TIPS[k])}"><span class="tt">${p}</span> <span class="hint">weight ${state!.weights[k]}</span></td>
      <td>${raw(k, ref.raw[k])}</td><td>${raw(k, g.center[3 + k])}</td><td class="${r >= 1 ? 'up' : 'down'}">${pct(r)}</td></tr>`;
  }).join('');
  const total = g.t[0] / ref.total;
  const games = Array.from({ length: state.games }, (_, k) => `<button data-game="${k}" data-tip="**Watch game ${k + 1}** of generation ${selected + 1}\nThe current bot is “g${selected + 1}·#1”, its trial changes #2, #3…, the starting bot is “start”.">Game ${k + 1}</button>`).join('');
  el.innerHTML = `
    <h3>Generation ${selected + 1}</h3>
    <table class="labparts"><tr><th></th><th>Starting bot</th><th>Current bot</th><th>Change</th></tr>${rows}
    <tr class="tot"><td>Score</td><td>1.00×</td><td>${total.toFixed(2)}×</td><td class="${total >= 1 ? 'up' : 'down'}">${pct(total)}</td></tr></table>
    <p class="hint">Starting bot = its average over all ${state.history.length} generations, so it is 1.00× by definition. Current bot = this one generation’s games, so expect about ±10% of luck; the trend line in the chart smooths that out. Place: 100 = always 1st, 50 = always 2nd.</p>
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

// ---- test against the built-in, and the pull request --------------------------

/** Why a pull request is not possible for this run (null = it is). */
function canPropose(): string | null {
  if (!state?.history.length) return 'Train first.';
  if (!BUILTIN.includes(state.label)) return `Only runs that start from a built-in strategy can replace it; this one started from your “${state.label}”.`;
  if (state.weights.some((v) => v !== 1)) return 'Only runs with the default score weights (×1.0 each), so every built-in is judged the same way.';
  return null;
}

/** Plays the current bot against the built-in in fresh games, paired game by game. */
async function runTest(): Promise<void> {
  if (!state || testing || canPropose() !== null) return;
  testing = true;
  renderPropose();
  const id = runId;
  const base = state.label;
  const gen = state.gen;
  const champ = out(H.W.train_champion()).replace(/^label = .*$/m, 'label = lab-current');
  const others = BUILTIN.filter((b) => b !== base).map((b) => `${b}:${b === 'neural' || b === 'radar' ? 15 : 20}`);
  const roster = [`lab-current:20`, `${base}:20`, ...others].join(', ');
  const strategiesText = [H.pool.strategies, champ].filter(Boolean).join('\n%%\n');
  const seed0 = 900_000_000 + Math.floor(Math.random() * 1e6);
  try {
    const ratios = await Promise.all(Array.from({ length: TEST_GAMES }, async (_, k) => {
      const r = await H.pool.run({ type: 'compare', job: `seed=${seed0 + k}\nticks=${MINUTES * 1500}\nroster=${roster}\n`, strategies: strategiesText });
      const tot = (l: string) => {
        const line = r.text!.trim().split('\n').find((x) => x.startsWith(`${l}\t`))!;
        const v = line.split('\t')[2].split(' ').map(Number);
        return (v[0] + v[1] + v[2]) / 3;
      };
      return tot('lab-current') / tot(base);
    }));
    if (id !== runId) return;
    const n = ratios.length;
    const mean = ratios.reduce((a, b) => a + b, 0) / n;
    const sd = Math.sqrt(ratios.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
    const se = sd / Math.sqrt(n);
    test = { gen, ratio: mean, se, z: (mean - 1) / se, games: n, base, text: champ.replace(/^label = .*$/m, `label = ${base}`) };
  } catch (e) {
    if (id === runId) error = e instanceof Error ? e.message : String(e);
  } finally {
    if (id === runId) testing = false;
    renderPropose();
    drawScore();
  }
}

function renderPropose(): void {
  const why = canPropose();
  const testBtn = $<HTMLButtonElement>('#labTest');
  const pr = $<HTMLButtonElement>('#labPR');
  const msg = $('#labTestMsg');
  testBtn.disabled = testing || why !== null;
  testBtn.textContent = testing ? 'Testing…' : 'Test now';
  const good = !!test && test.z >= 2.5 && test.ratio >= 1.03;
  pr.disabled = !good || why !== null;
  pr.textContent = state && BUILTIN.includes(state.label) ? `Propose as the new built-in ${state.label}` : 'Propose as a new built-in';
  let reason: string;
  if (why) reason = why;
  else if (testing) reason = `Playing ${TEST_GAMES} fresh games against the built-in ${state!.label}…`;
  else if (!test) reason = `Not tested yet. Every ${TEST_EVERY} generations (and when you pause), the current bot plays ${TEST_GAMES} fresh games against the built-in ${state!.label}.`;
  else if (good) reason = `Clearly better: ${test.ratio.toFixed(2)}× ± ${test.se.toFixed(2)} the built-in ${test.base} over ${test.games} fresh games (generation ${test.gen}).\nOpens GitHub with the new genome file ready; you then propose the change as a pull request.`;
  else reason = `Not clearly better yet: ${test.ratio.toFixed(2)}× ± ${test.se.toFixed(2)} the built-in ${test.base} over ${test.games} fresh games (generation ${test.gen}).\nNeeded: at least +3% and more than 2.5 × the ± range above 1.0, so it is not luck.`;
  $('#labPRWrap').dataset.tip = `**${pr.textContent}**\n${reason}`;
  msg.innerHTML = why ? esc(why)
    : testing ? 'Testing against the built-in…'
    : test ? `<b class="${good ? 'up' : ''}">${test.ratio.toFixed(2)}× ± ${test.se.toFixed(2)}</b> vs the built-in ${esc(test.base)} (generation ${test.gen}, ${test.games} fresh games)${good ? ' · clearly better' : ' · could still be luck'}`
    : `Tested every ${TEST_EVERY} generations.`;
}

function openPR(): void {
  if (!test || !state) return;
  const stamp = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '').replace(/^(\d{8})(\d{4})$/, '$1-$2');
  const file = `crates/bots/presets/${test.base}/${stamp}-x${test.ratio.toFixed(2)}.genome`;
  const header = [
    `# Tuned ${test.base}, trained in the Agarium training lab (evolution strategy).`,
    `# Started from the built-in ${test.base}; ${test.gen} generations of ${state.games} games each.`,
    `# Test: ${test.ratio.toFixed(3)}x +- ${test.se.toFixed(3)} the previous built-in ${test.base} over ${test.games} fresh 2-minute games (z = ${test.z.toFixed(1)}).`,
    '# Score: time alive + leaderboard place (1st 1, 2nd 1/2...) + size, each relative to the average player.',
    '# The newest file in this folder replaces the built-in genome; see crates/bots/presets/README.md.',
  ].join('\n');
  const body = `${header}\n${test.text.replace(/^# Agarium genome\n/, '')}`;
  const url = `https://github.com/${REPO}/new/main?filename=${encodeURIComponent(file)}&value=${encodeURIComponent(body)}`;
  window.open(url, '_blank', 'noopener');
}

// ---- saving, resuming, my strategies ----------------------------------------

const RUN_KEY = 'lab-run';

/** Store the run after every generation, so a reload can continue it. */
function persistRun(): void {
  const n = H.W.train_save();
  if (!n) return;
  try {
    localStorage.setItem(RUN_KEY, JSON.stringify({ text: out(n), elapsed, test }));
  } catch {
    // Over the storage quota: the run just won't survive a reload.
  }
}

function restoreRun(): void {
  const raw = localStorage.getItem(RUN_KEY);
  if (!raw) return;
  try {
    const saved = JSON.parse(raw) as { text: string; elapsed: number; test?: Test | null };
    input(saved.text);
    const r = H.W.train_load();
    if (r < 0) throw new Error(out(-r));
    refresh();
    elapsed = saved.elapsed;
    test = saved.test ?? null;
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
  addStrategy(name, p.kind, p.genome, { from: state.label, score: series().trend.at(-1) });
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
  el.innerHTML = `<table class="mine"><tr><th>Name</th><th>Algorithm</th><th>Origin</th><th data-tip="**Score when saved**\nTrend of the current bot, relative to the strategy it was trained from (1.0 = no better).">Score</th><th>Saved</th><th></th></tr>
    ${list.map((s: MyStrategy) => `<tr>
      <td><span class="dot" style="background:${strategyCss(s.name)}"></span><b>${esc(s.name)}</b></td>
      <td>${esc(s.kind)}</td>
      <td class="hint">${s.from ? (s.from === 'shared link' ? 'shared link' : `trained from ${esc(s.from)}`) : 'imported'}</td>
      <td>${s.score != null ? `${s.score.toFixed(2)}×` : '–'}</td>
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
