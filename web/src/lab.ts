// Training lab: runs the evolution strategy (Rust `Trainer` in the page's
// wasm) with the games spread over a pool of workers, and draws what happens.
// Training is open-ended: start, pause, continue, as long as you like.
import { compareRoute, compareWith, initCompare, renderCompare } from './compare';
import { setRoute } from './nav';
import { addStrategy, builtins, decodeShare, freeName, nameProblem, onStrategiesChange, parse, removeStrategy, shareUrl, strategies, strategyCss } from './library';
import { botAfter, pairedScore } from './labStats';
import { invalidPlan, newSearch, nextStep, plans, rank, type Pace, type Round, type Search, type Winner } from './exploration';
import { drawPlan, initPlan, showWinner } from './exploreView';
import { Pool } from './pool';
import { drawNetGraph, netInfoHtml, netNodeAt, type NetKind, type NetLayout } from './netgraph';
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
const BUILTIN = ['hunter', 'farmer', 'coward', 'tracker', 'pursuit', 'neural', 'radar'];
const PARTS = ['Life', 'Leaderboard place', 'Size'];
const PART_TIPS = [
  '**Life**\nHow big the bot was over the whole game, on a log scale (ln(1 + mass/10), sampled every second), and 0 from the moment it is first eaten: dying early costs every second left, and survivors still differ by how big they got.\nBots under test never respawn: dying is final, and every part counts 0 from then on.\n(It replaced time alive, which was the same for most bots: they live the whole game.)',
  '**Leaderboard place**\nSampled every second, top-heavy: 1st place counts 1, 2nd ½, 3rd ⅓, 10th 1/10…\nBeing on top is worth far more than being 20th.\nShown as the typical place that average stands for (lower = better).',
  '**Size**\nMass as a share of the current leader’s mass, sampled every second: 100% = it is the leader.',
];
const C = { test: '#ffd24f', good: '#5ee08a', grid: 'rgba(120,150,220,.14)' };
/** Roll back when the current bot's tests are this many combined standard errors below the best bot's (see maybeRevert). */
const REVERT_Z = 2.5;
/** A run's fixed shape: center + 12 pairs of trial changes (24 for nets), 2-minute games.
 *  Copies per candidate and the opponents are set by the trainer: bots under test are
 *  ~25% of each game, the rest is the normal bot mix. */
const PAIRS = 12;
const MINUTES = 2;
/** Test the current bot against the starting bot in fresh games every this many generations. */
const TEST_EVERY = 5;
const TEST_GAMES = 24;

const $ = <T extends HTMLElement = HTMLElement>(s: string): T => document.querySelector<T>(s)!;
const dec = new TextDecoder();
const enc = new TextEncoder();
const fmtDur = (s: number): string => (s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${(s / 3600).toFixed(1)} h`);
const small = (): boolean => matchMedia('(max-width: 700px), (pointer: coarse)').matches;
const pct = (r: number): string => `${r >= 1 ? '+' : '−'}${Math.abs((r - 1) * 100).toFixed(0)}%`;

let H: LabHooks;
let state: TrainState | null = null;
let search: Search | null = null;
let winner: Winner | null = null;
let measuring = false;
let saveWarning = '';
const plan: Round[] = JSON.parse(localStorage.getItem('lab-plan') ?? 'null') ?? structuredClone(plans.Broad);
const pace: Partial<Pace> = {};
const batchSize = () => Math.max(4, Math.min(12, prefs.workers));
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

/** One test of the current bot against the starting bot in fresh games (gen 0 = the baseline, before any training). */
interface Test {
  gen: number; ratio: number; se: number; z: number; games: number; base: string; text: string;
  /** Older saves averaged game ratios. Keep those points for display only. */
  paired?: boolean;
  /** Raw score parts (life, place, size), averaged over the games: current bot, starting bot. */
  cur?: number[]; start?: number[];
  /** Per part: current / starting bot (relative to the average player, averaged over the games). */
  part?: number[];
  /** With the test before, clearly worse than the best bot so far, so training went back to that generation's bot. */
  revertedTo?: number;
  /** Already compared with the best test (for going back). */
  checked?: boolean;
  /** Every game's ratio (current / starting bot), for the spread. */
  each?: number[];
}
/** All tests of this run, by generation: the real progress measure. */
let tests: Test[] = [];
const latest = (): Test | null => tests.at(-1) ?? null;
/** What a test says the bot is worth: its ratio; the baseline is exactly 1.0
 *  (the starting bot against itself), except from random weights: then every
 *  test, the baseline too, is against the built-in, and the baseline is how
 *  far below it the random start is. */
const level = (t: Test): number => (t.gen === 0 && !state?.random ? 1 : t.ratio);
/** How far a genome's settings are from the built-in's (random-weight runs):
 *  root mean square difference, in shares of each setting's range. */
const refDist = (g: number[]): number | null => {
  if (!state?.ref) return null;
  const ref = state.ref;
  const s = state.genes.reduce((a, [, lo, hi], i) => a + ((g[i] - ref[i]) / Math.max(1e-9, hi - lo)) ** 2, 0);
  return Math.sqrt(s / state.genes.length);
};
const distPct = (v: number): string => `${(v * 100).toFixed(1)}%`;
/** The test that describes the current bot (after a rollback: the one it went back to). */
const currentTest = (): Test | null => {
  const t = latest();
  return t?.revertedTo != null ? (tests.find((o) => o.gen === t.revertedTo) ?? t) : t;
};
const isGood = (t: Test): boolean => !!t.paired && t.gen > 0 && t.z >= 2.5 && t.ratio >= 1.03;

let testing = false;
/** The test running alongside training (tests no longer pause it), if any. */
let pendingTest: Promise<string> | null = null;
/** Hidden-unit changes asked for while a generation plays: applied before the next one. */
let unitOps: ({ op: 'add' } | { op: 'prune'; j: number })[] = [];
/** A probe (measuring the hidden units in play) is running; another one is wanted after it. */
let probing = false;
let probeAgain = false;
/** Why the last probe failed, if it did (shown instead of the effects). */
let probeError = '';

const prefs = {
  from: 'hunter',
  w: [1, 1, 1] as [number, number, number],
  workers: small() ? 2 : Math.max(1, Pool.cores() - 1),
  random: false,
  explore: false,
  ...JSON.parse(localStorage.getItem('lab') ?? '{}'),
};
const savePrefs = () => localStorage.setItem('lab', JSON.stringify({ from: prefs.from, w: prefs.w, workers: prefs.workers, random: prefs.random, explore: prefs.explore }));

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
  initPlan(plan, () => {
    if (!invalidPlan(plan)) localStorage.setItem('lab-plan', JSON.stringify(plan));
    syncForm();
  });
  $('#labMode').onclick = e => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-search]');
    if (!b || state || measuring) return;
    prefs.explore = b.dataset.search === '1';
    savePrefs();
    syncForm();
    if (!prefs.explore) draw();
  };
  $('#labExploreTipBtn').onclick = () => {
    if (state || measuring) return;
    prefs.explore = true;
    savePrefs();
    syncForm();
  };
  $('#exploreCalibrate').onclick = () => void measureSpeed();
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
  $<HTMLInputElement>('#labRandom').onchange = (e) => {
    if (!state) { prefs.random = (e.target as HTMLInputElement).checked; savePrefs(); syncForm(); }
  };
  const workers = $<HTMLInputElement>('#labWorkers');
  workers.max = String(Pool.cores());
  workers.oninput = () => { delete pace.train; delete pace.test; prefs.workers = +workers.value; H.pool.resize(prefs.workers); savePrefs(); syncForm(); };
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
    if (hoverGen >= 0) showTip(genTip(hoverGen), e.clientX, e.clientY); else hideTip();
  };
  chart.onmouseleave = () => { hoverGen = -1; hideTip(); drawScore(); };
  chart.onclick = (e) => { const g = genAt(chart, e.offsetX); if (g >= 1 && state?.history[g - 1]) { selected = g - 1; draw(); renderGen(); } };
  const genes = $<HTMLCanvasElement>('#labGenes');
  genes.onmousemove = (e) => {
    if (isNet() && netLayout) {
      const id = netNodeAt(netLayout, e.offsetX, e.offsetY);
      genes.style.cursor = 'pointer';
      if (id !== netHover) { netHover = id; drawGenes(); }
      return;
    }
    genes.style.cursor = '';
    const t = geneTip(genes, e.offsetX, e.offsetY); if (t) showTip(t, e.clientX, e.clientY); else hideTip();
  };
  genes.onmouseleave = () => { hideTip(); if (netHover != null) { netHover = null; if (isNet()) drawGenes(); } };
  genes.onclick = (e) => { if (!isNet() || !netLayout) return; const id = netNodeAt(netLayout, e.offsetX, e.offsetY); netPin = id === netPin ? null : id; drawGenes(); };
  addEventListener('resize', () => { if (!$('#lab').classList.contains('hidden')) draw(); });
  // The chart's box changes height with the table below it.
  let boxH = 0;
  new ResizeObserver(() => {
    const hh = $('#labChartBox').clientHeight;
    if (hh !== boxH) { boxH = hh; if (hh > 0) drawScore(); }
  }).observe($('#labChartBox'));
  // ← / → : previous / next generation (Shift: ±5, a test apart), Home / End.
  addEventListener('keydown', (e) => {
    if ($('#lab').classList.contains('hidden') || currentTab !== 'train' || !state?.history.length) return;
    const t = e.target as HTMLElement;
    if (t instanceof HTMLInputElement || t instanceof HTMLSelectElement || e.metaKey || e.ctrlKey || e.altKey) return;
    const n = state.history.length;
    let g = selected < 0 ? n - 1 : selected;
    const d = e.shiftKey ? TEST_EVERY : 1;
    if (e.key === 'ArrowLeft') g -= d;
    else if (e.key === 'ArrowRight') g += d;
    else if (e.key === 'Home') g = 0;
    else if (e.key === 'End') g = n - 1;
    else return;
    e.preventDefault();
    selected = Math.max(0, Math.min(n - 1, g));
    hideTip();
    draw();
    renderGen();
  });
  initCompare({ pool: H.pool, openReplay: H.openReplay, weights: () => prefs.w, color: (n) => strategyCss(n) });
  onStrategiesChange(() => { renderFrom(); renderMine(); renderCompare(); });
  renderFrom();
  renderMine();
  restoreRun();
}

/** A training run is playing games right now. */
export const trainingRunning = (): boolean => running;

export function openLab(tab?: string): void {
  $('#lab').classList.remove('hidden');
  showTab(tab ?? currentTab);
}

let currentTab = 'train';
function showTab(tab: string): void {
  if (currentTab !== tab) $('.card.lab').scrollTop = 0;
  currentTab = tab;
  setRoute(tab === 'compare' ? compareRoute() : tab);
  for (const b of document.querySelectorAll<HTMLElement>('#labTabs [data-tab]')) {
    b.classList.toggle('on', b.dataset.tab === tab);
    b.setAttribute('aria-pressed', String(b.dataset.tab === tab));
  }
  for (const p of document.querySelectorAll<HTMLElement>('#lab [data-pane]')) p.classList.toggle('hidden', p.dataset.pane !== tab);
  hideTip();
  if (tab === 'train') { syncForm(); draw(); renderGen(); }
  if (tab === 'compare') renderCompare();
  if (tab === 'mine') renderMine();
}

/** "What to train": built-in strategies, then the user's own. */
function renderFrom(): void {
  const mine = strategies();
  const choices = builtins().filter(([, kind]) => kind !== 'random').map(([name]) => name);
  if (!choices.includes(prefs.from) && !mine.some((s) => s.name === prefs.from)) prefs.from = 'hunter';
  $('#labFrom').innerHTML = [...choices, ...mine.map((s) => s.name)]
    .map((s) => `<button data-from="${esc(s)}"><span class="dot" style="background:${strategyCss(s)}"></span>${esc(s)}</button>`)
    .join('');
  syncForm();
}

function kindOf(name: string): string {
  return builtins().find(([label]) => label === name)?.[1] ?? strategies().find((m) => m.name === name)?.kind ?? 'field';
}

function settingsText(seed = Math.floor(Math.random() * 1e9), random = prefs.random): string {
  return [
    `from = ${prefs.from}`,
    // Nets have ~100+ weights: more pairs for a usable direction estimate.
    `pairs = ${['neural', 'radar'].includes(kindOf(prefs.from)) ? PAIRS * 2 : PAIRS}`,
    `games = ${batchSize()}`,
    `minutes = ${MINUTES}`,
    `gens = 0`,
    `seed = ${seed}`,
    `w_life = ${prefs.w[0]}`,
    `w_place = ${prefs.w[1]}`,
    `w_size = ${prefs.w[2]}`,
    `random = ${random ? 1 : 0}`,
  ].join('\n');
}

function initializeStart(seed: number): string {
  input(settingsText(seed, true));
  const result = H.W.train_new();
  if (result < 0) throw new Error(out(-result));
  return out(H.W.train_save());
}

function loadStart(text: string): void {
  input(text);
  const result = H.W.train_load();
  if (result < 0) throw new Error(out(-result));
}

// The page has a single trainer. Switch complete checkpoints only between
// batches, never while a worker can still submit a result to the old one.
async function trainBatch(gen: number, games: number): Promise<string> {
  const jobs = Array.from({ length: games }, (_, k) => out(H.W.train_job(gen, k)));
  const scores = await Promise.all(jobs.map(job => H.pool.run({ type: 'run', job })));
  for (const [k, r] of scores.entries()) {
    input(r.text!);
    const result = H.W.train_submit(k);
    if (result < 0) throw new Error(out(-result));
    if ((result === 1) !== (k === games - 1)) throw new Error('Unexpected generation boundary');
  }
  return out(H.W.train_save());
}

function testBatch(seed: number, games: number) {
  const current = out(H.W.train_champion()).replace(/^label = .*$/m, 'label = lab-current');
  const reference = out(H.W.train_reference()).replace(/^label = .*$/m, 'label = lab-start');
  return compareGames(current, reference, state?.weights ?? prefs.w, seed, games);
}

async function measureSpeed() {
  if (state || measuring) return;
  measuring = true;
  error = '';
  syncForm();
  try {
    initializeStart(123);
    const start = performance.now();
    await trainBatch(0, batchSize());
    const middle = performance.now();
    await testBatch(800_000_000, batchSize());
    const waveMs = 1000 * Math.ceil(batchSize() / prefs.workers);
    pace.train = (middle - start) / waveMs;
    pace.test = (performance.now() - middle) / waveMs;
  } catch (e) {
    error = String(e);
  } finally {
    H.W.train_clear();
    measuring = false;
    syncForm();
  }
}

async function runSearch(s: Search) {
  const id = runId;
  try {
    while (search === s) {
      const step = nextStep(s);
      loadStart(step.entrant.save);
      const workers = prefs.workers;
      const start = performance.now();
      if (step.testing) {
        const result = pairedScore(await testBatch(step.seed, step.games));
        s.elapsed += (performance.now() - t0) / 1000;
        winner = rank(s, result);
      } else {
        step.entrant.save = await trainBatch(step.gen, step.games);
        s.trained++;
        s.elapsed += (performance.now() - t0) / 1000;
      }
      t0 = performance.now();
      if (workers === prefs.workers) {
        const key = step.testing ? 'test' : 'train';
        const sample = (t0 - start) / (1000 * Math.ceil(step.games / workers));
        pace[key] = (pace[key] ?? sample) * 0.8 + sample * 0.2;
      }
      if (winner) {
        loadStart(s.pending[0].save);
        refresh();
        selected = state!.gen - 1;
        elapsed = s.elapsed;
        search = null;
        showWinner(winner);
      }
      persistRun();
      syncForm();
      if (winner) {
        draw();
        renderGen();
        // Selection is optimistically biased. Only independent tests belong
        // on the progress chart or may qualify a bot for a proposal.
        const failed = await runTest(true) || await runTest();
        if (failed || pausing) return stopRunning(failed);
        void probe();
        return void runGeneration(id);
      }
      if (pausing) return stopRunning();
    }
  } catch (e) {
    if (id === runId) stopRunning(String(e));
  }
}

function start(): void {
  if (measuring) return;
  if (!state && prefs.explore) {
    try {
      search = newSearch(structuredClone(plan), batchSize(), Math.floor(Math.random() * 1e9), initializeStart);
      refresh();
      persistRun();
    } catch (e) {
      error = String(e);
      H.W.train_clear();
      syncForm();
      return;
    }
  }
  if (!state) {
    input(settingsText());
    const r = H.W.train_new();
    if (r < 0) { error = out(-r); syncForm(); return; }
    refresh();
    selected = -1;
    elapsed = 0;
    tests = [];
  }
  running = true;
  pausing = false;
  error = '';
  t0 = performance.now();
  syncForm();
  if (search) void runSearch(search);
  else void runGeneration(runId);
}

function pause(): void {
  pausing = true;
  syncForm();
}

function reset(): void {
  runId++;
  H.pool.clearQueue();
  running = pausing = testing = false;
  pendingTest = null;
  unitOps = [];
  probing = probeAgain = false;
  state = null;
  search = winner = null;
  saveWarning = error = '';
  showWinner(null);
  tests = [];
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

function stopRunning(failed = ''): void {
  running = pausing = false;
  if (failed) error = failed;
  syncForm();
}

/** Start a test that runs alongside training: its games are low priority in
 *  the pool, so they fill workers the generation leaves idle. A test still
 *  running is awaited first (tests never overlap each other). */
async function startTest(id: number): Promise<string> {
  const prev = pendingTest;
  if (prev) {
    const failed = await prev;
    if (id !== runId || failed) return failed;
  }
  void probe();
  const p = runTest();
  pendingTest = p;
  void p.finally(() => { if (pendingTest === p) pendingTest = null; });
  return '';
}

/** Between generations: a finished test that went badly sends training back. */
function checkTests(): void {
  const t = latest();
  if (!t || t.checked || testing) return;
  t.checked = true;
  maybeRevert();
}

async function runGeneration(id: number): Promise<void> {
  if (!state) return;
  // Baseline: before any training, the unchanged starting bot plays the same
  // fresh games as the test, against itself. It is 1.00x by definition, and its
  // ± range shows how much of a test result can be luck. It plays alongside
  // generation 1.
  if (state.gen === 0 && !tests.length && !testing) {
    const failed = await startTest(id);
    if (id !== runId) return;
    if (failed) return stopRunning(failed);
  }
  if (unitOps.length) {
    const failed = applyUnitOps();
    if (failed) return stopRunning(failed);
  }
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
  // Every few generations (and when pausing): how good is it really, in fresh
  // games? The test plays alongside the next generations; when pausing, wait for it.
  if (!failed) checkTests();
  if (!failed && pausing) {
    if (pendingTest) failed = await pendingTest;
    if (id !== runId) return;
    if (!failed) checkTests();
    if (!failed && latest()?.gen !== state!.gen) failed = await runTest();
    if (id !== runId) return;
    if (!failed) checkTests();
  } else if (!failed && state!.gen % TEST_EVERY === 0 && latest()?.gen !== state!.gen) {
    failed = await startTest(id);
  }
  if (id !== runId) return;
  if (failed || pausing) return stopRunning(failed);
  syncForm();
  void runGeneration(id);
}

/** Buttons, sliders and the status line. */
function syncForm(): void {
  const locked = !!state || measuring;
  const exploring = !!search || (!state && prefs.explore);
  for (const b of document.querySelectorAll<HTMLButtonElement>('#labMode button')) {
    b.disabled = locked;
    b.classList.toggle('on', (b.dataset.search === '1') === exploring);
  }
  $('#labExplore').classList.toggle('hidden', !exploring);
  $('.labtrain').classList.toggle('hidden', exploring);
  for (const id of ['#labRandomRow', '#labSave', '#labEvaluation']) $(id).classList.toggle('hidden', exploring);
  if (exploring) drawPlan(search?.plan ?? plan, search, search?.batch ?? batchSize(), prefs.workers, pace, measuring, saveWarning);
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
  const rnd = $<HTMLInputElement>('#labRandom');
  rnd.checked = state ? state.random : prefs.random;
  rnd.disabled = locked;
  // A single random net is a lottery for these kinds; exploring many pays off.
  const lottery = !state && !exploring && prefs.random && ['neural', 'radar'].includes(kindOf(prefs.from));
  $('#labExploreTip').classList.toggle('hidden', !lottery);
  $('#labLocked').classList.toggle('hidden', !locked);
  const workers = $<HTMLInputElement>('#labWorkers');
  workers.disabled = measuring;
  workers.value = String(prefs.workers);
  $('#labWorkersN').textContent = `${prefs.workers} of ${Pool.cores()}`;
  const startBtn = $<HTMLButtonElement>('#labStart');
  startBtn.textContent = running ? (pausing ? 'Pausing…' : 'Pause') : exploring ? (search ? 'Continue exploring' : 'Start exploration') : state ? 'Continue training' : 'Start training';
  const noScore = (state?.weights ?? prefs.w).every((w: number) => w === 0);
  startBtn.disabled = measuring || pausing || noScore || (exploring && !search && !!invalidPlan(plan));
  $<HTMLButtonElement>('#labReset').disabled = !state || running;
  const has = !!state?.history.length;
  $<HTMLButtonElement>('#labDownload').disabled = !has;
  $<HTMLButtonElement>('#labSaveBtn').disabled = !has;
  const name = $<HTMLInputElement>('#labName');
  name.disabled = !has;
  if (has && !name.value) name.value = freeName(`${state!.label.replace(/-t\d+$/, '')}-t`);
  $('#labMineN').textContent = strategies().length ? String(strategies().length) : '';
  $('#labStatus').innerHTML = error ? `<span class="err">Error: ${esc(error)}</span>` : noScore ? 'Choose at least one nonzero score weight.' : exploring ? search ? (running ? (pausing ? 'Pausing after this batch…' : 'Exploring random starts…') : 'Exploration paused.') : 'Set the rounds and test budget before starting.' : statusHtml();
  renderPropose();
  const card = search ? `Exploring ${state!.label} · round ${search.rankings.length} of ${search.plan.length}${running ? '' : ' (paused)'}` : !state ? '' : running ? `Training ${state.label}: generation ${state.gen + 1}…` : `${state.label}: ${state.gen} generations trained (paused)`;
  H.status(card);
}

const SIGNAL_TIP = '**Signal**\nEvery game of a generation gives its own direction for the next step; the step follows their average. Signal = an estimate of how much of that direction is repeatable, based on how much the games disagree, averaged over the last 5 generations.\n**Each step is scaled by it**: when a generation is mostly luck, the bot barely moves instead of wandering off.';

/** Recent generations' signal share (older runs: how much their game halves agreed), or null. */
function signal(): { a: number; label: string; cls: string } | null {
  const recent = (state?.history ?? []).slice(-5);
  const share = recent.map((h) => h.signal).filter((v): v is number => v != null);
  if (share.length && state) {
    const a = share.reduce((p, v) => p + v, 0) / share.length;
    return a >= 0.4 ? { a, label: 'clear', cls: 'up' } : a >= 0.15 ? { a, label: 'weak', cls: '' } : { a, label: 'mostly luck', cls: 'down' };
  }
  const xs = recent.map((h) => h.agree).filter((v): v is number => v != null);
  if (!xs.length || !state) return null;
  const a = xs.reduce((p, v) => p + v, 0) / xs.length;
  return a >= state.agreeHigh ? { a, label: 'clear', cls: 'up' } : a >= state.agreeLow ? { a, label: 'weak', cls: '' } : { a, label: 'mostly luck', cls: 'down' };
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
  const sg = signal();
  if (sg) parts.push(`<span data-tip="${esc(SIGNAL_TIP)}">signal <b class="${sg.cls}">${sg.a.toFixed(2)} ${sg.label}</b></span>`);
  return parts.join(' · ');
}

// ---- scores -------------------------------------------------------------------
//
// Progress is measured by tests: the current bot against the unchanged
// starting bot, 20 each with one life, in fresh games (new seeds) among 120 default-mix bots.
// (Scores inside the training games are not shown: most bots there are
// near-copies of the current bot, so the start bot is judged in a crowd that
// drifts with training; that number is noisy and runs low, e.g. 0.8x while
// the test shows 1.3x.)

const testAt = (gen: number): Test | undefined => tests.find((t) => t.gen === gen);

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
// Generations are drawn this far inside the axes, so the spread-out dots of a
// test at generation 0 (or the last one) don't run into the axis labels.
const INSET = 12;

/** The chart's x axis: generations 0 (baseline) .. last. */
const lastGen = (): number => Math.max(1, state?.history.length ?? 0, latest()?.gen ?? 0);

/** Generation under x (0 = baseline), or -1. */
function genAt(c: HTMLCanvasElement, x: number): number {
  if (!state || (!state.history.length && !tests.length)) return -1;
  const n = lastGen();
  const w = c.clientWidth - PAD.l - PAD.r - 2 * INSET;
  return Math.max(0, Math.min(n, Math.round(((x - PAD.l - INSET) / w) * n)));
}

function draw(): void {
  if (search || (!state && prefs.explore)) return;
  drawScore();
  drawGenes();
}

function drawScore(): void {
  const c = $<HTMLCanvasElement>('#labChart');
  // Fills its box (the layout gives the chart whatever height is left).
  const h = Math.max(180, Math.round($('#labChartBox').clientHeight || 260));
  const x = sizeCanvas(c, h);
  const w = c.clientWidth;
  const hist = state?.history ?? [];
  x.font = '12px ui-sans-serif, system-ui, sans-serif';
  if (!hist.length && !tests.length) {
    x.fillStyle = '#8592b8';
    x.textAlign = 'center';
    x.fillText(!state ? 'Press Start training. First, the starting bot is measured in fresh games (the baseline).' : testing ? `Baseline: the starting bot plays ${TEST_GAMES} fresh games…` : 'Generation 1 is playing…', w / 2, h / 2);
    return;
  }
  const n = lastGen();
  let lo = 0.8, hi = 1.2;
  for (const t of tests) { lo = Math.min(lo, t.ratio - 2 * t.se); hi = Math.max(hi, t.ratio + 2 * t.se); }
  // Single games spread far wider than the averages: show the middle 90% of
  // them, and pin the rest to the edge, so the averages stay readable.
  const all = tests.flatMap((t) => t.each ?? []).sort((a, b) => a - b);
  if (all.length) {
    lo = Math.min(lo, all[Math.floor(all.length * 0.05)]);
    hi = Math.max(hi, all[Math.min(all.length - 1, Math.floor(all.length * 0.95))]);
  }
  lo = Math.max(0, lo - 0.03);
  hi += 0.03;
  const px = (g: number) => PAD.l + INSET + (g / n) * (w - PAD.l - PAD.r - 2 * INSET);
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
  for (let g = 0; g <= n; g += every) x.fillText(String(g), px(g), h - 8);
  // The starting bot: 1.0 by definition.
  x.setLineDash([5, 4]);
  x.strokeStyle = 'rgba(255,255,255,.55)';
  x.beginPath(); x.moveTo(PAD.l, py(1)); x.lineTo(w - PAD.r, py(1)); x.stroke();
  x.setLineDash([]);
  x.textAlign = 'right';
  x.fillStyle = 'rgba(255,255,255,.6)';
  x.fillText(state?.random ? `built-in ${state.label}` : 'starting bot', w - PAD.r - 4, py(1) + 14);
  // From random weights: does training find the built-in's settings again?
  const d0 = state ? refDist(state.start) : null;
  if (d0 != null) {
    x.textAlign = 'left';
    x.fillStyle = '#8592b8';
    x.fillText(`Settings away from the built-in's: ${distPct(d0)} at the start → ${distPct(refDist(state!.current)!)} now`, PAD.l + 8, PAD.t + 12);
  }
  // Selected / hovered generation.
  for (const [g, a] of [[selected + 1, 0.12], [hoverGen, 0.08]] as const) {
    if (g < 0 || g > n || (g === 0 && a === 0.12)) continue;
    x.fillStyle = `rgba(110,231,255,${a})`;
    x.fillRect(px(g) - 6, PAD.t, 12, h - PAD.t - PAD.b);
  }
  // Every single test game (current / starting bot in that game).
  const jw = Math.min(7, ((w - PAD.l - PAD.r) / n) * TEST_EVERY * 0.3);
  for (const t of tests) {
    (t.each ?? []).forEach((v, i) => {
      const out = v < lo || v > hi;
      const y = py(Math.max(lo, Math.min(hi, v)));
      const dx = (((i * 7919) % 97) / 96 - 0.5) * 2 * jw;
      x.fillStyle = out ? 'rgba(143,156,255,.25)' : 'rgba(143,156,255,.45)';
      x.beginPath(); x.arc(px(t.gen) + dx, y, 1.8, 0, Math.PI * 2); x.fill();
    });
  }
  // Tests: each with ±2 standard errors, joined thinly (test to test is mostly
  // luck). After a rollback the line drops back (dashed) to the bot training
  // went back to.
  x.lineWidth = 1.2;
  tests.forEach((t, i) => {
    const prev = tests[i - 1];
    if (!prev) return;
    const to = prev.revertedTo != null ? testAt(prev.revertedTo) : undefined;
    const from = to ? level(to) : prev.ratio;
    x.strokeStyle = 'rgba(255,210,79,.55)';
    x.beginPath(); x.moveTo(px(prev.gen), py(from)); x.lineTo(px(t.gen), py(t.ratio)); x.stroke();
  });
  for (const t of tests) {
    const back = t.revertedTo != null ? testAt(t.revertedTo) : undefined;
    if (!back) continue;
    x.setLineDash([3, 3]);
    x.strokeStyle = 'rgba(255,255,255,.7)';
    x.lineWidth = 1.5;
    x.beginPath(); x.moveTo(px(t.gen), py(t.ratio)); x.lineTo(px(t.gen), py(level(back))); x.stroke();
    x.setLineDash([]);
    x.beginPath(); x.arc(px(t.gen), py(level(back)), 4.5, 0, Math.PI * 2); x.stroke();
  }
  for (const t of tests) {
    const col = t.revertedTo != null ? '#ff8a8a' : isGood(t) ? C.good : C.test;
    x.strokeStyle = col;
    x.lineWidth = 1.5;
    x.beginPath(); x.moveTo(px(t.gen), py(t.ratio - 2 * t.se)); x.lineTo(px(t.gen), py(t.ratio + 2 * t.se)); x.stroke();
    for (const e of [-2, 2]) { x.beginPath(); x.moveTo(px(t.gen) - 4, py(t.ratio + e * t.se)); x.lineTo(px(t.gen) + 4, py(t.ratio + e * t.se)); x.stroke(); }
    x.fillStyle = col;
    x.beginPath(); x.arc(px(t.gen), py(t.ratio), 4.5, 0, Math.PI * 2); x.fill();
  }
  if (testing) {
    x.textAlign = 'right';
    x.fillStyle = C.test;
    x.fillText(`testing in ${TEST_GAMES} fresh games…`, w - PAD.r - 4, PAD.t + 12);
  }
}

function genTip(g: number): string {
  const t = testAt(g);
  const lines = [g === 0 ? '**Baseline** (before training)' : `**Generation ${g}**`];
  if (t) {
    const vs = state!.random ? `the built-in ${state!.label}` : 'the starting bot';
    lines.push(g === 0
      ? (state!.random
        ? `The random starting bot against ${vs}: **${t.ratio.toFixed(2)}× ± ${t.se.toFixed(2)}** over ${t.games} fresh games.`
        : `The starting bot against itself: **${t.ratio.toFixed(2)}× ± ${t.se.toFixed(2)}** over ${t.games} fresh games.\nThat ± range is pure luck: later tests need to clear it.`)
      : `Test: **${t.ratio.toFixed(2)}× ± ${t.se.toFixed(2)}** ${vs} over ${t.games} fresh games${isGood(t) ? ' · clearly better' : ''}`);
    if (!t.paired) lines.push('Older scoring method (average of game ratios). Run a new test to compare average scores.');
    if (t.each?.length) {
      const e = [...t.each].sort((a, b) => a - b);
      lines.push(`Better in ${e.filter((v) => v > 1).length} of ${e.length} games · single games from ${e[0].toFixed(2)}× to ${e[e.length - 1].toFixed(2)}× (the dots)`);
    }
    if (t.revertedTo != null) lines.push(`Clearly worse than the best bot so far, so training **went back** to ${t.revertedTo ? `the bot of generation ${t.revertedTo}` : 'the starting bot'}.`);
  } else if (g > 0) lines.push(`Not tested (every ${TEST_EVERY} generations).`);
  const d = refDist(botAfter(state!, g).genes);
  if (d != null) lines.push(`Its settings are **${distPct(d)}** of their range away from the built-in's (the random start: ${distPct(refDist(state!.start)!)}).`);
  const h = state!.history[g - 1];
  if (h) {
    lines.push(`It moved ${(h.step * 100).toFixed(2)}% of the gene ranges after this generation.`);
    if (h.signal != null) lines.push(`Signal: **${(h.signal * 100).toFixed(0)}%** estimated from agreement across games. The step was scaled by that amount.`);
    if (h.agree != null) lines.push(`Its two game halves agreed on the direction: ${h.agree.toFixed(2)} (1 = same, 0 = luck) · trial size ${h.sigma.toFixed(3)}`);
    lines.push('**Click** for the details and its games.');
  }
  return lines.join('\n');
}

// ---- genes --------------------------------------------------------------------

const isNet = (): boolean => state?.kind === 'neural' || state?.kind === 'radar';

/** Net graph: layout of the last draw (for hover), the hovered and the pinned node. */
let netLayout: NetLayout | null = null;
let netHover: number | null = null;
let netPin: number | null = null;
let netKind = '';

function drawGenes(): void {
  const c = $<HTMLCanvasElement>('#labGenes');
  $('#labNetMode').classList.toggle('hidden', !isNet());
  for (const b of document.querySelectorAll<HTMLElement>('#labNetMode [data-nm]')) b.classList.toggle('on', b.dataset.nm === netMode);
  if (isNet()) return drawNet(c);
  $('#labNetInfo').classList.add('hidden');
  $('#labUnits').classList.add('hidden');
  netLayout = null;
  const genes = state?.genes ?? [];
  const rowH = 16;
  const h = Math.max(40, genes.length * rowH + 4);
  const x = sizeCanvas(c, h);
  const w = c.clientWidth;
  const hist = state?.history ?? [];
  const left = 112;
  x.font = '11px ui-sans-serif, system-ui, sans-serif';
  const ref = state?.ref ?? null;
  $('#labGenesHint').textContent = state ? `Each row is one setting, one column per generation. Dark = low end of its range · cyan = middle · yellow = high end. First column = the starting bot${ref ? `; the column at the right edge = the built-in ${state.label}, for comparison (now ${distPct(refDist(state.current)!)} of the ranges away from it)` : ''}.` : '';
  if (!state) {
    x.fillStyle = '#8592b8';
    x.textAlign = 'center';
    x.fillText('How every setting of the bot changes, generation by generation.', w / 2, h / 2 + 4);
    return;
  }
  const n = Math.max(1, hist.length);
  const columns = hist.map((_, i) => botAfter(state!, i + 1).genes);
  const refW = ref ? 22 : 0;
  const cw = (w - left - 4 - refW) / (n + 1);
  genes.forEach(([name, lo, hi], r) => {
    const y = 2 + r * rowH;
    x.fillStyle = '#8592b8';
    x.textAlign = 'right';
    x.fillText(name, left - 8, y + rowH - 4);
    const col = (v: number) => heat((v - lo) / Math.max(1e-9, hi - lo));
    x.fillStyle = col(state!.start[r]);
    x.fillRect(left, y, cw - 1, rowH - 2);
    columns.forEach((values, i) => {
      x.fillStyle = col(values[r]);
      x.fillRect(left + (i + 1) * cw, y, Math.ceil(cw), rowH - 2);
    });
    if (ref) {
      x.fillStyle = col(ref[r]);
      x.fillRect(w - 4 - refW + 6, y, refW - 6, rowH - 2);
    }
  });
  if (selected >= 0 && selected < hist.length) {
    x.strokeStyle = '#fff';
    x.lineWidth = 1;
    x.strokeRect(left + (selected + 1) * cw + 0.5, 1.5, Math.ceil(cw) - 1, genes.length * rowH);
  }
}

/** The net as a graph, at the selected generation. */
function drawNet(c: HTMLCanvasElement): void {
  const { genes: g, active } = botAfter(state!, selected < 0 ? state!.gen : selected + 1);
  if (netKind !== state!.kind) { netKind = state!.kind; netPin = netHover = null; }
  const h = state!.kind === 'radar' ? 520 : 540;
  const x = sizeCanvas(c, h);
  const gen = state!.history[selected] ? `after generation ${selected + 1}` : 'now';
  $('#labGenesHint').textContent = netMode === 'change'
    ? `All ${g.length} weights ${gen}, as ${state!.ref ? `difference to the built-in ${state!.label}'s weights (${distPct(refDist(g)!)} of the ranges away; the random start was ${distPct(refDist(state!.start)!)})` : 'change since the starting bot'}. Hover a node to see what goes in and out; click to pin it.`
    : `All ${g.length} weights ${gen}. Hover a node to see what goes in and out; click to pin it.`;
  $('#labNetMode [data-nm="change"]').textContent = state!.ref ? 'Difference to the built-in' : 'Change since start';
  netLayout = drawNetGraph(x, c.clientWidth, h, { kind: state!.kind as NetKind, g, start: state!.ref ?? state!.start, startName: state!.ref ? `the built-in ${state!.label}` : undefined, mode: netMode, active }, netPin ?? netHover);
  const info = $('#labNetInfo');
  info.classList.remove('hidden');
  info.innerHTML = netInfoHtml(netLayout, netPin ?? netHover);
  renderUnits();
}

// ---- hidden units ---------------------------------------------------------------
//
// Only the active hidden units are trained: every extra weight in the search
// weakens each game's signal per weight. A run starts with the hand-wired
// units; more are added by hand (small random weights in, zero out: the bot
// plays as before), and units that barely matter in play are pruned (their
// average output folded into what they feed). Changes asked for while a
// generation plays apply before the next one.

/** Weights per hidden unit (in, bias, out). */
const unitGenes = (): number => (state?.kind === 'radar' ? 15 + 1 + 1 : 17 + 1 + 8);

function renderUnits(): void {
  const el = $('#labUnits');
  if (!state || !isNet() || !state.active.length) { el.classList.add('hidden'); return; }
  el.classList.remove('hidden');
  const act = state.active;
  const on = act.filter(Boolean).length;
  const eff = state.effects;
  const max = Math.max(1e-6, ...act.map((a, j) => (a && eff ? eff.effect[j] : 0)));
  const queuedPrune = (j: number) => unitOps.some((o) => o.op === 'prune' && o.j === j);
  const queuedAdds = unitOps.filter((o) => o.op === 'add').length;
  const rows = act.map((a, j) => {
    if (!a) return `<div class="u off"><span class="n">h${j + 1}</span><span class="hint">not in use</span><span></span><span></span></div>`;
    const e = eff?.effect[j];
    const bar = e == null ? '' : `<i style="width:${Math.max(2, (e / max) * 100).toFixed(1)}%"></i>`;
    const val = e == null ? '…' : e < 0.005 ? '0' : e.toFixed(2);
    const btn = queuedPrune(j)
      ? '<span class="hint">pruned after this generation</span>'
      : `<button data-prune="${j}" ${on - unitOps.filter((o) => o.op === 'prune').length <= 1 ? 'disabled' : ''} data-tip="**Prune h${j + 1}**\nIts average output (${eff ? eff.mean[j].toFixed(2) : 'not measured yet: 0'}) is folded into what it feeds, then its weights are set to 0 and training stops trying changes to them.">Prune</button>`;
    return `<div class="u"><span class="n">h${j + 1}</span><span class="b" data-tip="**Effect of h${j + 1}**\nHow much it moves what it feeds, measured in play: how much its output varies${state!.kind === 'radar' ? ' between the 8 directions' : ''}, times its outgoing weight${state!.kind === 'radar' ? '' : 's'}.\nNear 0 = it acts like a constant: safe to prune.">${bar}</span><span class="v">${val}</span>${btn}</div>`;
  }).join('');
  const free = act.length - on - queuedAdds;
  const measured = probeError ? `could not be measured (${esc(probeError)})` : probing ? 'measuring…' : eff ? `measured in play after generation ${eff.gen}` : 'not measured yet';
  el.innerHTML = `
    <div class="k">Hidden units · training ${on} of ${act.length} (${state.genes.length - (act.length - on) * unitGenes()} of ${state.genes.length} weights)</div>
    <div class="ul">${rows}</div>
    <div class="ua"><button data-add ${free <= 0 ? 'disabled' : ''} data-tip="**Add a hidden unit**\nIt starts with small random weights in and zero weight out, so the bot plays exactly as before; training then decides what it is good for.\nEach unit adds ${unitGenes()} weights to the search: fewer weights give each game a clearer signal.">+ Add a unit</button>
    <span class="hint">${queuedAdds ? `${queuedAdds} added after this generation · ` : ''}Effect ${measured}.</span></div>`;
  el.onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLButtonElement>('button');
    if (!b || b.disabled) return;
    hideTip();
    unitAction(b.dataset.prune != null ? { op: 'prune', j: +b.dataset.prune } : { op: 'add' });
  };
}

function unitAction(op: (typeof unitOps)[number]): void {
  unitOps.push(op);
  if (running) { renderUnits(); return; }
  const failed = applyUnitOps();
  if (failed) { error = failed; syncForm(); }
}

/** Apply the queued unit changes (between generations); returns an error, or ''. */
function applyUnitOps(): string {
  const ops = unitOps;
  unitOps = [];
  let failed = '';
  for (const o of ops) {
    const r = o.op === 'add' ? H.W.train_add_unit() : H.W.train_prune_unit(o.j);
    if (r < 0) { failed = out(-r); break; }
  }
  refresh();
  persistRun();
  drawGenes();
  void probe();
  return failed;
}

/** Measure how much each hidden unit of the current bot matters, in a game of
 *  its own (low priority: it fills workers training leaves idle). */
async function probe(): Promise<void> {
  if (!state || search || !isNet()) return;
  if (probing) { probeAgain = true; return; }
  const n = H.W.train_probe();
  if (!n) return;
  const job = out(n);
  const id = runId;
  probing = true;
  renderUnits();
  try {
    const r = await H.pool.run({ type: 'probe', job }, true);
    if (id !== runId) return;
    input(r.text!);
    const s = H.W.train_set_effects();
    if (s < 0) throw new Error(out(-s));
    probeError = '';
    refresh();
    persistRun();
  } catch (e) {
    if (id === runId) probeError = e instanceof Error ? e.message : String(e);
  } finally {
    if (id === runId) {
      probing = false;
      if (probeAgain) { probeAgain = false; void probe(); }
      if (isNet()) drawGenes();
    }
  }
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
  if (isNet()) return;
  const genes = state.genes;
  const rowH = 16;
  const r = Math.floor((oy - 2) / rowH);
  if (r < 0 || r >= genes.length) return;
  const left = 112;
  const n = Math.max(1, state.history.length);
  const cw = (c.clientWidth - left - 4 - (state.ref ? 22 : 0)) / (n + 1);
  const col = Math.min(n - 1, Math.floor((ox - left) / cw) - 1);
  const [name, lo, hi] = genes[r];
  const lines = [`**${name}** · range ${f(lo)} … ${f(hi)}`, `Starting bot: ${f(state.start[r])}`];
  if (col >= 0 && col < state.history.length) lines.push(`Generation ${col + 1}: **${f(botAfter(state, col + 1).genes[r])}**`);
  if (state.ref) lines.push(`Built-in ${state.label}: ${f(state.ref[r])}`);
  lines.push('Dark = low · cyan = middle · yellow = high');
  return lines.join('\n');
}

// ---- selected generation ------------------------------------------------------

/** Typical place for a top-heavy place score (the average of 1/place). */
const placeOf = (v: number): string => {
  if (v <= 0) return '–';
  const p = Math.max(1, Math.round(1 / v));
  return `≈ ${p}${p % 10 === 1 && p !== 11 ? 'st' : p % 10 === 2 && p !== 12 ? 'nd' : p % 10 === 3 && p !== 13 ? 'rd' : 'th'}`;
};

function renderGen(): void {
  const el = $('#labGen');
  const g: TrainGen | undefined = state?.history[selected];
  if (!state || !g) {
    el.innerHTML = '<p class="hint">Click a generation in the chart to see its test and watch its games.</p>';
    return;
  }
  const gen = selected + 1;
  // The test of this generation, or the last one before it.
  const t = [...tests].reverse().find((o) => o.gen <= gen && o.gen > 0);
  let table = `<p class="hint">Not tested yet: tests run every ${TEST_EVERY} generations.</p>`;
  if (t?.cur && t.start && t.part) {
    // Life: shown as the typical mass it stands for (10 · (e^life − 1), 0 once eaten).
    const raw = (k: number, v: number) => (k === 0 ? `mass ${Math.round(10 * (Math.exp(v) - 1))}` : k === 1 ? placeOf(v) : `${(v * 100).toFixed(0)}%`);
    const label = ['Life (log mass over the game)', 'Leaderboard place (typical)', 'Size (share of the leader)'];
    const rows = PARTS.map((_, k) => `<tr><td data-tip="${esc(PART_TIPS[k])}"><span class="tt">${label[k]}</span> <span class="hint">weight ${state!.weights[k]}</span></td>
      <td>${raw(k, t.start![k])}</td><td>${raw(k, t.cur![k])}</td><td class="${t.part![k] >= 1 ? 'up' : 'down'}">${pct(t.part![k])}</td></tr>`).join('');
    table = `<table class="labparts"><tr><th></th><th>${state.random ? `Built-in ${esc(state.label)}` : 'Starting bot'}</th><th>Current bot</th><th>Change</th></tr>${rows}
      <tr class="tot"><td>Score</td><td>1.00×</td><td>${t.ratio.toFixed(2)}× ± ${t.se.toFixed(2)}</td><td class="${t.ratio >= 1 ? 'up' : 'down'}">${pct(t.ratio)}</td></tr></table>
      <p class="hint">Test after generation ${t.gen}${t.gen !== gen ? ` (the last one up to ${gen})` : ''}: ${t.games} fresh games, 20 of each bot (one life each) among 120 bots of the default mix.${t.revertedTo != null ? ` This test and the one before were clearly worse than the best bot so far, so training went back to ${t.revertedTo ? `the bot of generation ${t.revertedTo}` : 'the starting bot'}.` : ''}</p>`;
  } else if (t) {
    table = `<p class="hint">Test after generation ${t.gen}: <b>${t.ratio.toFixed(2)}× ± ${t.se.toFixed(2)}</b> the starting bot over ${t.games} fresh games.</p>`;
  }
  const games = Array.from({ length: state.games }, (_, k) => `<button data-game="${k}" data-tip="**Watch training game ${k + 1}** of generation ${gen}\nThe current bot is “g${gen}·#1”, its trial changes #2, #3…, ${state!.random ? `the built-in ${esc(state!.label)}` : 'the starting bot'} is “start”.">Game ${k + 1}</button>`).join('');
  el.innerHTML = `
    <h3>Generation ${gen}</h3>
    ${table}
    <div class="labgames"><span class="hint">Watch its training games:</span> ${games}</div>`;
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
  const last = currentTest();
  if (last && !last.paired) return 'This result used the old scoring method. Run a fresh test first.';
  if (builtins().some(([name]) => name === state!.label) && state.label.endsWith('-base')) return 'This run compares against the hand-wired original. To propose a replacement, train against the current built-in.';
  if (!BUILTIN.includes(state.label)) return `Only runs that start from a built-in strategy can replace it; this one started from your “${state.label}”.`;
  if (state.weights.some((v) => v !== 1)) return 'Only runs with the default score weights (×1.0 each), so every built-in is judged the same way.';
  return null;
}

function compareGames(champ: string, start: string, w: number[], seed0: number, games: number) {
  // 40 bots under test (25%) among 120 in the normal mix; they have one life each.
  const roster = 'lab-current:20, lab-start:20, 120';
  // Only these two custom labels occur in the test roster. A saved
  // strategy named lab-start or lab-current must not shadow either one.
  const strategiesText = [champ, start].join('\n%%\n');
  return Promise.all(Array.from({ length: games }, async (_, k) => {
      const r = await H.pool.run({ type: 'compare', job: `seed=${seed0 + k}\nticks=${MINUTES * 1500}\nroster=${roster}\nonce=lab-current,lab-start\n`, strategies: strategiesText }, true);
      // Per strategy: rel life, place, size (vs the average player), then raw.
      const get = (l: string) => r.text!.trim().split('\n').find((x) => x.startsWith(`${l}\t`))!.split('\t')[2].split(' ').map(Number);
      const tot = (v: number[]) => (v[0] * w[0] + v[1] * w[1] + v[2] * w[2]) / Math.max(1e-9, w[0] + w[1] + w[2]);
      const [c, s0] = [get('lab-current'), get('lab-start')];
      return { current: tot(c), reference: tot(s0), c, s: s0 };
    }));
}

/** Plays the current bot against the starting bot in fresh games, paired game by
 *  game, and adds the result to `tests`. Returns an error message, or ''. */
async function runTest(baseline = false): Promise<string> {
  if (!state || testing) return '';
  testing = true;
  renderPropose();
  drawScore();
  const id = runId;
  const base = state.label;
  const gen = baseline ? 0 : state.gen;
  const w = state.weights;
  // The run's exact starting genome (a built-in may have changed since the run began).
  const startText = out(H.W.train_start());
  // From random weights the yardstick is the strategy itself, not the random start.
  const start = (state.random ? out(H.W.train_reference()) : startText).replace(/^label = .*$/m, 'label = lab-start');
  // Baseline: exactly the starting bot on both sides (the champion would differ by rounding).
  const champ = (gen === 0 ? startText : out(H.W.train_champion())).replace(/^label = .*$/m, 'label = lab-current');
  const seed0 = 900_000_000 + Math.floor(Math.random() * 1e6);
  let failed = '';
  try {
    const results = await compareGames(champ, start, w, seed0, TEST_GAMES);
    if (id !== runId) return '';
    const summary = pairedScore(results);
    const avg = (f: (r: (typeof results)[number]) => number) => results.reduce((a, r) => a + f(r), 0) / results.length;
    const t: Test = {
      gen, paired: true, ...summary, games: results.length, base, text: champ.replace(/^label = .*$/m, `label = ${base}`),
      cur: [0, 1, 2].map((k) => avg((r) => r.c[3 + k])),
      start: [0, 1, 2].map((k) => avg((r) => r.s[3 + k])),
      part: [0, 1, 2].map((k) => avg((r) => r.c[k]) / Math.max(1e-9, avg((r) => r.s[k]))),
      each: results.filter((r) => r.reference > 0).map((r) => Math.round(r.current / r.reference * 1000) / 1000),
    };
    tests = [...tests.filter((o) => o.gen !== gen), t].sort((a, b) => a.gen - b.gen);
    persistRun();
  } catch (e) {
    if (id === runId) failed = error = e instanceof Error ? e.message : String(e);
  } finally {
    if (id === runId) testing = false;
    syncForm();
    drawScore();
    if (selected >= 0) renderGen();
  }
  return failed;
}

/** Training never undoes a step by itself, and a run of unlucky steps can make
 *  the bot worse. Then go back to the best bot so far, but only when that is
 *  clear: the best of many noisy tests is mostly a lucky one, so each test is
 *  judged with its neighbors (average of the tests before and after it), the
 *  current bot by its last two tests, and the gap must exceed REVERT_Z
 *  combined standard errors. */
function maybeRevert(): void {
  const t = latest();
  if (!state || !t?.paired || t.gen === 0 || t.revertedTo != null) return;
  // Old saves only have the individual ratios. Their paired means cannot
  // be reconstructed, so do not compare a new result to an old estimate.
  const comparable = tests.filter((o) => o.paired || (o.gen === 0 && !state!.random));
  // The current bot: the tests since the last rollback, at most the last two.
  let lastBack = -1;
  comparable.forEach((o, i) => { if (o.revertedTo != null) lastBack = i; });
  const mine = comparable.slice(lastBack + 1).filter((o) => o.gen > 0).slice(-2);
  if (mine.length < 2) return;
  const pool = (xs: Test[]) => ({ v: xs.reduce((a, o) => a + o.ratio, 0) / xs.length, se: Math.hypot(...xs.map((o) => o.se)) / xs.length });
  const now = pool(mine);
  // Earlier bots, each with its neighbors. The baseline is exactly 1.0 (the
  // starting bot), so a bad first stretch still goes back to the start.
  let best: { gen: number; v: number; se: number } | null = null;
  comparable.forEach((o, i) => {
    if (o.gen >= mine[0].gen) return;
    const e = o.gen === 0 ? (state!.random ? { v: o.ratio, se: o.se } : { v: 1, se: 0 }) : pool([comparable[i - 1], o, comparable[i + 1]].filter((x) => x && x.gen > 0 && x.gen < mine[0].gen));
    if (!best || e.v > best.v) best = { gen: o.gen, ...e };
  });
  const b = best as { gen: number; v: number; se: number } | null;
  if (!b || b.v - now.v <= REVERT_Z * Math.hypot(b.se, now.se)) return;
  if (H.W.train_revert(b.gen) < 0) return;
  t.revertedTo = b.gen;
  unitOps = []; // asked for on the bot that was just dropped
  refresh();
  persistRun();
  draw();
  renderPropose();
  void probe();
}

function renderPropose(): void {
  const why = canPropose();
  const test = currentTest();
  const testBtn = $<HTMLButtonElement>('#labTest');
  const pr = $<HTMLButtonElement>('#labPR');
  const msg = $('#labTestMsg');
  testBtn.disabled = testing || !state || !!search;
  testBtn.textContent = testing ? 'Testing…' : 'Test now';
  const good = !!test && isGood(test);
  const baseline = state?.random ? testAt(0) : undefined;
  const progress = baseline?.paired && test?.paired && test.gen > 0
    ? `<br>Random start ${baseline.ratio.toFixed(2)}× → generation ${test.gen} ${test.ratio.toFixed(2)}×`
    : '';
  pr.disabled = !good || why !== null;
  pr.textContent = state && BUILTIN.includes(state.label) ? `Propose as the new built-in ${state.label}` : 'Propose as a new built-in';
  const vs = state ? (builtins().some(([name]) => name === state!.label) ? `the built-in ${state.label}` : `your ${state.label}`) : '';
  let reason: string;
  if (why) reason = why;
  else if (testing) reason = `Playing ${TEST_GAMES} fresh games against ${vs}…`;
  else if (!test || test.gen === 0) reason = `Not tested yet. Every ${TEST_EVERY} generations (and when you pause), the current bot plays ${TEST_GAMES} fresh games against ${vs}.`;
  else if (good) reason = `Clearly better: ${test.ratio.toFixed(2)}× ± ${test.se.toFixed(2)} ${vs} over ${test.games} fresh games (generation ${test.gen}).\nOpens GitHub with the new genome file ready; you then propose the change as a pull request.`;
  else reason = `Not clearly better yet: ${test.ratio.toFixed(2)}× ± ${test.se.toFixed(2)} ${vs} over ${test.games} fresh games (generation ${test.gen}).\nNeeded: at least +3% and at least 2.5 standard errors above 1.0. Repeated tests can still give false positives.`;
  $('#labPRWrap').dataset.tip = `**${pr.textContent}**\n${reason}`;
  if (state?.random && test?.gen === 0 && !testing && latest()?.revertedTo == null) {
    msg.innerHTML = `Baseline: the random starting bot is <b>${test.ratio.toFixed(2)}× ± ${test.se.toFixed(2)}</b> the built-in ${esc(state.label)}. Next test after generation ${TEST_EVERY}.`;
    return;
  }
  msg.innerHTML = !state ? `Before training, and every ${TEST_EVERY} generations, the bot plays ${TEST_GAMES} fresh games against the selected strategy.`
    : testing ? `Testing against ${esc(vs)}…`
    : !test ? `Tested every ${TEST_EVERY} generations.`
    : test.gen === 0 ? (latest()?.revertedTo === 0
      ? `The test after generation ${latest()!.gen} was clearly worse than the starting bot (${latest()!.ratio.toFixed(2)}×), so training went back to the start and tries again from there.`
      : `Baseline: ${test.ratio.toFixed(2)}× ± ${test.se.toFixed(2)}, the starting bot against itself (pure luck). Next test after generation ${TEST_EVERY}.`)
    : `<b class="${good ? 'up' : ''}">${test.ratio.toFixed(2)}× ± ${test.se.toFixed(2)}</b> vs ${esc(vs)} (generation ${test.gen}, ${test.games} fresh games)${good ? ' · clearly better' : test.z <= -2.5 ? ' · below reference' : ' · inconclusive'}${progress}${latest()?.revertedTo != null ? `<br>The test after generation ${latest()!.gen} was clearly worse (${latest()!.ratio.toFixed(2)}×), so training went back to this bot.` : ''}${why && state.history.length ? `<br>${esc(why)}` : ''}`;
}

function openPR(): void {
  const test = currentTest();
  if (!test || !state || !isGood(test) || canPropose() !== null) return;
  const stamp = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '').replace(/^(\d{8})(\d{4})$/, '$1-$2');
  const file = `crates/bots/presets/${test.base}/${stamp}-x${test.ratio.toFixed(2)}.genome`;
  const header = [
    `# Tuned ${test.base}, trained in the Agarium training lab (evolution strategy).`,
    `# Started from ${state.random ? 'random weights' : `the built-in ${test.base}`}; ${test.gen} generations of ${state.games} games each.`,
    `# Test: ${test.ratio.toFixed(3)}x +- ${test.se.toFixed(3)} the previous built-in ${test.base} over ${test.games} fresh 2-minute games (z = ${test.z.toFixed(1)}).`,
    '# Score: life (log mass over the game, 0 once eaten) + leaderboard place (1st 1, 2nd 1/2...) + size, each relative to the average player.',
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
  if (search) {
    try {
      localStorage.setItem(RUN_KEY, JSON.stringify({ search, pace }));
      saveWarning = '';
    } catch {
      saveWarning = 'Storage full. Keep this page open to retain the latest exploration progress.';
    }
    return;
  }
  const n = H.W.train_save();
  if (!n) return;
  try {
    localStorage.setItem(RUN_KEY, JSON.stringify({ text: out(n), elapsed, tests, winner }));
  } catch {
    // Over the storage quota: the run just won't survive a reload.
  }
}

function restoreRun(): void {
  const raw = localStorage.getItem(RUN_KEY);
  if (!raw) return;
  try {
    const saved = JSON.parse(raw) as { text: string; elapsed: number; tests?: Test[]; test?: Test | null; search?: Search; pace?: Pace; winner?: Winner };
    if (saved.search) {
      loadStart(saved.search.pending[0].save);
      refresh();
      search = saved.search;
      Object.assign(pace, saved.pace);
      syncForm();
      return;
    }
    input(saved.text);
    const r = H.W.train_load();
    if (r < 0) throw new Error(out(-r));
    refresh();
    winner = saved.winner ?? null;
    showWinner(winner);
    elapsed = saved.elapsed;
    tests = saved.tests ?? (saved.test ? [saved.test] : []);
    selected = (state?.history.length ?? 0) - 1;
    syncForm();
    void probe();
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
  const genome = out(H.W.train_champion());
  const p = parse(genome);
  if (!p) return;
  // Tests finish asynchronously. Only attach a result for this exact bot.
  const test = currentTest();
  const score = test?.paired && test.gen && test.text === genome.replace(/^label = .*$/m, `label = ${state.label}`) ? test.ratio : undefined;
  addStrategy(name, p.kind, p.genome, { from: state.label, score });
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
  el.innerHTML = `<table class="mine"><tr><th>Name</th><th>Algorithm</th><th>Origin</th><th data-tip="**Score when saved**\nThe last fresh-game test against the strategy it was trained from (1.0 = no better).">Score</th><th>Saved</th><th></th></tr>
    ${list.map((s: MyStrategy) => `<tr>
      <td><span class="dot" style="background:${strategyCss(s.name)}"></span><b>${esc(s.name)}</b></td>
      <td>${esc(s.kind)}</td>
      <td class="hint">${s.from ? (s.from === 'shared link' ? 'shared link' : `trained from ${esc(s.from)}`) : 'imported'}</td>
      <td>${s.score != null ? `${s.score.toFixed(2)}×` : '–'}</td>
      <td class="hint">${date(s.saved)}</td>
      <td class="acts">
        <button data-act="play" data-name="${esc(s.name)}" data-tip="**Play against it**\nPlay against this strategy alongside the built-in bots.">Play against</button>
        <button data-act="compare" data-name="${esc(s.name)}" data-tip="**Compare**\nAgainst the built-in strategies, in the Compare tab.">Compare</button>
        <button data-act="train" data-name="${esc(s.name)}" data-tip="**Train more**\nA new training run starting from this strategy.">Train more</button>
        <button data-act="share" data-name="${esc(s.name)}" data-tip="**Copy a share link**\nAnyone opening it can add this strategy.">Share link</button>
        <button data-act="download" data-name="${esc(s.name)}" data-tip="**Download** as a .genome file">Download</button>
        <button data-act="delete" data-name="${esc(s.name)}" class="danger" data-tip="**Delete** from this browser">Delete</button>
      </td></tr>`).join('')}</table>`;
}

function mineAction(act: string, name: string, b: HTMLElement): void {
  const s = strategies().find((m) => m.name === name);
  if (!s) return;
  hideTip();
  if (act === 'play') {
    $('#lab').classList.add('hidden');
    // 200 bots: yours as many as each built-in of the default mix.
    const per = Math.round(200 / (builtins().length + 1));
    H.play(`${name}:${per}, ${200 - per}`);
  } else if (act === 'compare') {
    compareWith(name);
    showTab('compare');
  } else if (act === 'train') {
    if (running) { showShared('<span class="err">Pause and reset the current training run first.</span>'); return; }
    if (state) reset();
    prefs.explore = false;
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
    else { b.dataset.sure = '1'; b.textContent = 'Delete?'; setTimeout(() => { if (b.isConnected) { delete b.dataset.sure; b.textContent = 'Delete'; } }, 2500); }
  }
}
