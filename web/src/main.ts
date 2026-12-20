import { Renderer } from './gl';
import { comparePick } from './compare';
import { onRouteChange, route, setRoute, withoutHistory } from './nav';
import { initLab, openLab, openShared, trainingRunning } from './lab';
import { builtins, initLibrary, onStrategiesChange, strategies, strategyCss } from './library';
import { Pool } from './pool';
import { renderReport } from './report';
import { cellArrow, drawBrain, drawBrainOnCell, worldTips } from './brain';
import { algorithmTip, botType, hideTip, initTips, showTip, strategyTip, tipAt } from './tips';
import type { Brain, AgariumExports, Hud, PlayerMeta, Report } from './types';

type Mode = 'idle' | 'demo' | 'play' | 'replay';

const $ = <T extends HTMLElement = HTMLElement>(s: string): T => {
  const el = document.querySelector<T>(s);
  if (!el) throw new Error(`missing element ${s}`);
  return el;
};
/** Bot think interval in ticks: the default of live games, the same as training (replay::THINK_INTERVAL). */
const BOT_THINK = 4;
const dec = new TextDecoder();
let W: AgariumExports;
const str = (len: number): string => dec.decode(new Uint8Array(W.memory.buffer, W.out_ptr(), len));
const json = <T>(len: number): T => JSON.parse(str(len)) as T;
const css = (c: number): string => `rgb(${c & 255},${(c >> 8) & 255},${(c >> 16) & 255})`;
const fmtTime = (s: number): string => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const fmtMass = (m: number): string => (m >= 10000 ? (m / 1000).toFixed(1) + 'k' : Math.round(m).toString());
const ESC: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const esc = (s: unknown): string => String(s).replace(/[&<>"]/g, (c) => ESC[c] ?? c);
const dot = (c: number): string => `<span class="dot" style="background:${css(c)}"></span>`;
const nextFrame = () => new Promise<void>((r) => setTimeout(r, 0));

const glCanvas = $<HTMLCanvasElement>('#gl');
const txt = $<HTMLCanvasElement>('#txt');
const ctx = txt.getContext('2d')!;
const mini = $<HTMLCanvasElement>('#minimap');
const mctx = mini.getContext('2d')!;
let renderer: Renderer;
let mode: Mode = 'idle';
let players: PlayerMeta[] = [];
let hud: Hud | null = null;
let dpr = 1, vw = 0, vh = 0;
let paused = false;
/** Simulation workers: training games and on-demand recordings. */
const pool = new Pool(Math.max(1, Pool.cores() - 1));

async function boot(): Promise<void> {
  initTips();
  let mem: WebAssembly.Memory | undefined;
  const { instance } = await WebAssembly.instantiateStreaming(fetch(`agarium.wasm?v=${BUILD_ID}`), {
    env: { js_log: (p: number, n: number) => console.log(dec.decode(new Uint8Array(mem!.buffer, p, n))) },
  });
  W = instance.exports as unknown as AgariumExports;
  mem = W.memory;
  try {
    renderer = new Renderer(glCanvas);
  } catch (e) {
    $('#menuErr').textContent = e instanceof Error ? e.message : String(e);
    return;
  }
  $<HTMLInputElement>('#seed').value = String(Math.floor(Math.random() * 1e6));
  const saved = localStorage.getItem('opponents');
  if (saved) $<HTMLInputElement>('#opponents').value = saved;
  initLibrary(W, pool);
  bindUi();
  onStrategiesChange(renderBotPick);
  renderBotPick();
  initLab({ W, pool, openReplay, play: (roster) => startGame(false, roster), status: (t) => { $('#labCard').textContent = t || 'Improve a bot over many games.'; if (W) applyPause(); } });
  startDemo();
  const first = route();
  withoutHistory(() => { showMenu(); goTo(first); });
  onRouteChange(goTo);
  requestAnimationFrame(loop);
}

/** Open the view a URL route names (see nav.ts). Views that cannot be opened
 *  from a link (a replay, or a report with no game) fall back to the menu. */
function goTo(r: string): void {
  if (r === 'play' || r === 'watch') {
    const watch = r === 'watch';
    if ((mode === 'play' && botsOnly() === watch) || (rewound && watch)) closeModals();
    else if (mode === 'demo' || mode === 'idle') startGame(watch);
    else showMenu(); // A previous match in browser history cannot be restored.
  } else if (r === 'replay') {
    if (mode === 'replay') closeModals(); else showMenu();
  } else if (r === 'report') {
    $('#lab').classList.add('hidden');
    if (mode === 'play' || mode === 'replay') openReport(); else showMenu();
  } else if (r === 'train' || r === 'mine' || r === 'compare' || r.startsWith('compare=')) {
    if (r.startsWith('compare=')) comparePick(r.slice(8).split(',').map((s) => s.trim()).filter(Boolean));
    $('#menu').classList.add('hidden');
    $('#report').classList.add('hidden');
    openLab(r.startsWith('compare') ? 'compare' : r);
    applyPause();
  } else if (r.startsWith('s=')) {
    // A shared strategy: offer to add it (My strategies).
    $('#report').classList.add('hidden');
    if (openShared(`#${r}`)) { $('#menu').classList.add('hidden'); applyPause(); } else showMenu();
  } else {
    // The menu: alone at the start, or over the running game.
    showMenu();
  }
  // The route may have been normalized (e.g. a replay link with no replay): keep the URL in step.
  syncRoute();
}

/** The route of what is on screen now. */
function syncRoute(): void {
  if (!$('#lab').classList.contains('hidden')) return; // the lab sets its own (tab, compare picks)
  if (!$('#menu').classList.contains('hidden')) return setRoute('');
  if (!$('#report').classList.contains('hidden')) return setRoute('report');
  setRoute(rewound ? 'watch' : mode === 'replay' ? 'replay' : mode === 'play' ? (botsOnly() ? 'watch' : 'play') : '');
}

// ---- modes -------------------------------------------------------------

/** Camera: stay on the biggest player, on one chosen player, show the whole map, or free (dragged). */
type CamMode = 'leader' | 'player' | 'map' | 'free';
let camMode: CamMode = 'player';
/** Last player picked to follow (the camera control's middle button). */
let lastFollow = -1;
/** Play mode: the human gave up after dying and watches the bots. */
let spectating = false;
/** Replay: continue live when it reaches its end. */
let extendPending = false;
/** Lives match: the winner banner was closed. */
let winnerShown = false;
/** Watching bots, rewound: a replay of the live game, which waits at the replay's end. */
let rewound = false;
/** Playback speed of the live game before the rewind (restored on going live). */
let liveSpeed = 1;
/** Slow motion right after a rewind. */
const REWIND_SPEED = 0.25;

let replayOrigin = '';
let reportFromMenu = false;

function setMode(m: Mode, rewind = false): void {
  mode = m;
  replayOrigin = '';
  $('#btnResults').classList.add('hidden');
  $('#labResume').classList.toggle('hidden', m !== 'play' && m !== 'replay');
  $('#labResume').textContent = m === 'replay' ? 'Resume replay' : 'Resume game';
  players = m === 'idle' ? [] : json<PlayerMeta[]>(W.names());
  // A live game with no human in it is only watched.
  spectating = botsOnly();
  extendPending = false;
  winnerShown = false;
  rewound = rewind;
  cellBrain = shownBrain = null;
  $<HTMLSelectElement>('#speed').value = String(json<Hud>(W.hud()).speed ?? 1);
  $('#btnExtend').textContent = 'Keep it going ∞';
  $('#btnExtend').classList.add('hidden');
  $('#winner').classList.add('hidden');
  syncBodyClass();
  $('#hud').classList.toggle('hidden', m === 'idle' || m === 'demo');
  paused = false;
  applyPause();
  renderStrategyLegend();
}

function syncBodyClass(): void {
  document.body.className = `mode-${mode}${spectating ? ' spectating' : ''}${botsOnly() ? ' botsonly' : ''}${rewound ? ' rewound' : ''}`;
}

const botsOnly = (): boolean => mode === 'play' && !players.some((p) => p.human);

/** Bot replay reached its end (or is about to): keep the match going live. */
function extendLive(): void {
  if (!hud) return;
  if (hud.tick < hud.end) {
    extendPending = true;
    setPaused(false);
    $('#btnExtend').innerHTML = `Goes live at ${fmtTime(hud.end / hud.rate)} ✓`;
    return;
  }
  const r = W.extend_live();
  if (r < 0) return showMenu(str(-r));
  const keep = camMode;
  setMode('play');
  if (keep === 'leader' || keep === 'map') setCam(keep); else if (lastFollow >= 0) followPlayer(lastFollow);
}

let rewinding = false;

/** Freeze the match and use the normal replay controls on its recording. */
async function rewind(secs: number): Promise<void> {
  if (rewinding || !botsOnly()) return;
  const live = json<Hud>(W.hud());
  if (!live.tick) return;
  liveSpeed = live.speed;
  const r = W.rewind_live();
  if (r < 0) return showMenu(str(-r));
  setMode('replay', true);
  rewinding = true;
  try { await preprocessAll(); } finally { rewinding = false; }
  if (!rewound) return;
  hud = json<Hud>(W.hud());
  if (hud.error) {
    const error = hud.error;
    goLive();
    return showMenu(error);
  }
  W.seek(Math.max(0, hud.end - secs * hud.rate));
  setSpeed(REWIND_SPEED);
  setCam(camMode);
  hud = json<Hud>(W.hud());
  setPaused(live.paused);
}

function goLive(): void {
  if (!rewound || rewinding) return;
  const r = W.resume_live();
  if (r < 0) return showMenu(str(-r));
  setMode('play');
  setSpeed(liveSpeed);
  setCam(camMode);
  hud = json<Hud>(W.hud());
}

function setSpeed(s: number): void {
  const sel = $<HTMLSelectElement>('#speed');
  sel.value = String(s);
  W.set_speed(+sel.value || 1);
}

/** Can the user steer the camera and pick players? (Not while playing alive.) */
const canWatch = (): boolean => mode === 'replay' || mode === 'demo' || (mode === 'play' && spectating);

/** Color key for "color by strategy". */
const isCandidate = (s: string): boolean => /^g\d+·#\d+$/.test(s);

function renderStrategyLegend(): void {
  const el = $('#slegend');
  if (mode === 'idle' || mode === 'demo') { el.classList.add('hidden'); return; }
  // Grouped by algorithm; each algorithm lists the strategies (weight sets) it runs.
  const algos = new Map<string, Map<string, [number, number]>>();
  for (const p of players) {
    if (p.human) continue;
    const g = algos.get(p.kind) ?? new Map<string, [number, number]>();
    algos.set(p.kind, g);
    // Training games: all candidates share one entry.
    const key = isCandidate(p.strategy) ? 'candidates' : p.strategy;
    const e = g.get(key);
    if (e) e[1]++; else g.set(key, [p.scolor, 1]);
  }
  el.innerHTML = [...algos].map(([algo, strats]) => {
    const items = [...strats].map(([s, [c, n]]) => {
      const label = s === algo ? (strats.size > 1 ? 'default' : '') : s;
      const tip = s === 'candidates' ? '**Training candidates**\nThis generation’s variants, a few copies each.\nNamed g<generation>·#<number>.'
        : s === 'start' ? '**Starting bot**\nThe unchanged strategy training started from: the yardstick.'
        : strategyTip(s, algo);
      return `<span data-tip="${esc(`${tip}\n\n**${n}** in this game`)}">${dot(c)}${esc(label)}${label ? ' ' : ''}<i>${n}</i></span>`;
    }).join('');
    return `<div class="lg-algo"><b data-tip="${esc(algorithmTip(algo))}">${esc(algo)}</b><span>${items}</span></div>`;
  }).join('');
  el.classList.remove('hidden');
}

function writeIn(text: string): void {
  const bytes = new TextEncoder().encode(text);
  const ptr = W.in_buf(bytes.length); // may grow memory: take the buffer view afterwards
  new Uint8Array(W.memory.buffer, ptr, bytes.length).set(bytes);
}

/** A bots-only game running behind the start screen. */
function startDemo(): void {
  writeIn('120');
  if (W.start_play((Math.random() * 1e9) >>> 0, BOT_THINK, 0) < 0) return;
  setMode('demo');
  setCam('leader');
}

// ---- custom game: which bots, how many --------------------------------

/** Strategies the user unchecked (so new ones start checked). */
const botsOff = new Set<string>(((): string[] => { try { return JSON.parse(localStorage.getItem('botsOff') ?? '[]') as string[]; } catch { return []; } })());

const GROUPS: [string, string, (kind: string) => boolean][] = [
  ['field', 'field', (k) => k === 'field'],
  ['pursuit', 'pursuit', (k) => k === 'pursuit'],
  ['motion', 'tracker', (k) => k === 'tracker'],
  ['nets', 'neural', (k) => k === 'neural' || k === 'radar'],
  ['baseline', 'baseline', (k) => k === 'random'],
];

/** Custom game: a toggle per strategy (built-ins, then the user's), one row per algorithm. */
function renderBotPick(): void {
  const pill = (n: string, tip: string): string =>
    `<button class="pick" data-s="${esc(n)}" style="--c:${strategyCss(n)}" data-tip="${esc(`${tip}\n\n**Click** to turn on or off`)}"><span class="dot"></span>${esc(n)}</button>`;
  const group = (label: string, algo: string, pills: string[]): string =>
    pills.length ? `<b data-algo="${algo}">${label}</b><div>${pills.join('')}</div>` : '';
  const html = GROUPS.map(([label, algo, has]) => group(label, algo, builtins().filter(([, k]) => has(k)).map(([n]) => pill(n, strategyTip(n)))));
  html.push(group('mine', 'mine', strategies().map((s) => pill(s.name, `**${s.name}** · ${s.kind}\n${s.from ? `Trained from ${s.from}` : 'Imported'}`))));
  $('#botPick').innerHTML = html.join('');
  for (const b of document.querySelectorAll<HTMLElement>('#botPick [data-algo]')) {
    const a = b.dataset.algo!;
    const what = a === 'field' || a === 'tracker' || a === 'pursuit' ? algorithmTip(a)
      : a === 'neural' ? '**Algorithms:** {neural} and {radar}\nTwo small neural nets.'
      : a === 'mine' ? '**My strategies**\nBots you trained or imported in the Strategy lab.'
      : '**Baseline**\n{random}: moves at random. Any real strategy must beat it.';
    b.dataset.tip = `${what}\n\n**Click** to turn the whole row on or off`;
  }
  syncBotPick();
}

const pills = (): HTMLElement[] => [...document.querySelectorAll<HTMLElement>('#botPick button.pick')];

function setBot(b: HTMLElement, on: boolean): void {
  if (on) botsOff.delete(b.dataset.s!); else botsOff.add(b.dataset.s!);
}

/** On/off state of the pills, and the summary line (bots per strategy). */
function syncBotPick(): void {
  try { localStorage.setItem('botsOff', JSON.stringify([...botsOff])); } catch { /* private mode */ }
  for (const b of pills()) b.classList.toggle('on', !botsOff.has(b.dataset.s!));
  const on = pickedBots().length;
  const all = pills().length;
  const c = evenSplit().map((x) => x[1]);
  $('#pickSum').textContent = !on ? 'Nothing on: the default mix plays'
    : `${on === all ? 'all' : `${on} of`} ${all} strategies · ${Math.min(...c) === Math.max(...c) ? c[0] : `${Math.min(...c)}–${Math.max(...c)}`} bots each`;
}

/** Strategies that are on, in display order. */
function pickedBots(): string[] {
  return pills().filter((b) => !botsOff.has(b.dataset.s!)).map((b) => b.dataset.s!);
}

/** [name, bots] for every strategy that is on: the opponents spread evenly. */
function evenSplit(): [string, number][] {
  const total = Math.max(1, Math.floor(+$<HTMLInputElement>('#opponents').value) || 200);
  const names = pickedBots();
  return names.map((n, i) => [n, Math.floor(total / names.length) + (i < total % names.length ? 1 : 0)]);
}

/** The roster for the custom game. */
function customRoster(): string {
  const split = evenSplit().filter(([, c]) => c > 0);
  return split.length ? split.map(([n, c]) => `${n}:${c}`).join(', ') : String(Math.max(1, Math.floor(+$<HTMLInputElement>('#opponents').value) || 200));
}

/** A live game against the custom-game roster: with you in it (Play), or
 *  bots only (Watch: the same live game, just watched). */
function startGame(watch = false, roster = customRoster()): void {
  writeIn(roster);
  const r = W.start_play(+$<HTMLInputElement>('#seed').value >>> 0, Math.max(1, +$<HTMLInputElement>('#think').value || BOT_THINK), watch ? 0 : 1);
  if (r < 0) return showMenu(str(-r));
  localStorage.setItem('opponents', $<HTMLInputElement>('#opponents').value);
  $<HTMLInputElement>('#seed').value = String(Math.floor(Math.random() * 1e6));
  setMode('play');
  closeModals();
  if (watch) {
    setCam('leader');
  } else {
    lastFollow = 0;
    camMode = 'player';
  }
}

async function openReplay(bytes: Uint8Array): Promise<void> {
  const ptr = W.in_buf(bytes.length);
  new Uint8Array(W.memory.buffer, ptr, bytes.length).set(bytes);
  const r = W.load_replay();
  if (r < 0) return showMenu(str(-r));
  const from = route();
  await analyze();
  if (from === 'train' || from.startsWith('compare')) {
    replayOrigin = from;
    $('#btnResults').textContent = from === 'train' ? '← Training' : '← Results';
    $('#btnResults').classList.remove('hidden');
  }
}

/** Re-simulates the whole replay in chunks (keyframes + statistics) with a progress bar. */
async function analyze(): Promise<void> {
  setMode('replay');
  closeModals();
  await preprocessAll();
  hud = json<Hud>(W.hud());
  if (hud.error) return showMenu(hud.error);
  // Your own game: follow you. A bot match: follow its winner (the leader at
  // the end) from the start, and play at once.
  const human = players.findIndex((p) => p.human);
  if (human >= 0) followPlayer(human);
  else {
    W.seek(hud.end);
    const winner = json<Hud>(W.hud()).lb?.[0]?.[0];
    W.seek(0);
    hud = json<Hud>(W.hud());
    if (winner != null) followPlayer(winner); else setCam('leader');
  }
  setPaused(false);
}

async function preprocessAll(): Promise<void> {
  $('#loading').classList.remove('hidden');
  const t0 = performance.now();
  for (;;) {
    const p = W.preprocess(1500);
    $('#loadBar').style.width = (p * 100).toFixed(1) + '%';
    $('#loadText').textContent = `Re-simulating every tick to build keyframes and statistics… ${(p * 100).toFixed(0)}%`;
    if (p >= 1) break;
    await nextFrame();
  }
  console.log(`replay analyzed in ${(performance.now() - t0).toFixed(0)} ms`);
  $('#loading').classList.add('hidden');
}

function showMenu(err = ''): void {
  $('#lab').classList.add('hidden');
  $('#report').classList.add('hidden');
  $('#menuErr').textContent = err;
  $('#menu .card').scrollTop = 0;
  const inGame = mode === 'play' || mode === 'replay';
  $('#mGame').classList.toggle('hidden', !inGame);
  $('#mStart').classList.toggle('hidden', inGame);
  $('#playLabel').textContent = inGame ? 'Play new game' : 'Play';
  $('#btnStart kbd').classList.toggle('hidden', inGame);
  $('#btnStart').classList.toggle('primary', !inGame);
  $('#btnResume').innerHTML = (mode === 'replay' ? 'Resume replay' : 'Resume game') + ' <kbd>Esc</kbd>';
  $('#btnSample b').textContent = inGame ? 'Watch new match' : 'Watch';
  $('#menu').classList.toggle('dim-bg', inGame);
  $('#menu').classList.remove('hidden');
  hideTip();
  applyPause();
  setRoute('');
}

function closeModals(): void {
  for (const m of document.querySelectorAll('.modal')) m.classList.add('hidden');
  if (mode === 'idle' || mode === 'demo') $('#menu').classList.remove('hidden');
  applyPause();
  syncRoute();
}

function anyModalOpen(): boolean {
  return [...document.querySelectorAll('.modal')].some((m) => !m.classList.contains('hidden'));
}

// Keep the exact match or replay position while browsing another view.
function applyPause(): void {
  const inMatch = mode === 'play' || mode === 'replay';
  const covered = inMatch ? anyModalOpen() : !$('#lab').classList.contains('hidden') || trainingRunning();
  W.set_paused(paused || covered ? 1 : 0);
  for (const id of ['#btnPlay', '#btnPause']) {
    const button = $(id);
    const label = paused ? 'Resume' : 'Pause';
    button.setAttribute('aria-label', label);
    button.dataset.tip = `**${label}**\nKey \`${id === '#btnPause' ? 'P' : 'Space'}\``;
    button.querySelector('path')!.setAttribute('d', paused ? 'M5 3v14l11-7z' : 'M4 3h4v14H4zm8 0h4v14h-4z');
  }
  $('#paused').classList.toggle('hidden', !(paused && mode === 'play'));
}

function togglePlayback(): void {
  if (paused && mode === 'replay' && !rewound) {
    const current = json<Hud>(W.hud());
    if (current.tick >= current.end) W.seek(0);
  }
  setPaused(!paused);
}

function setPaused(p: boolean): void {
  paused = p;
  applyPause();
}

function dismissOverlay(): void {
  if (!$('#lab').classList.contains('hidden') || (reportFromMenu && !$('#report').classList.contains('hidden'))) goTo('');
  else closeModals();
}

// Several sections can share the last scroll position in a short report.
let reportJump: { button: HTMLButtonElement; top: number } | null = null;
function updateReportNav(): void {
  const body = $('#reportBody');
  const top = body.getBoundingClientRect().top + 32;
  const buttons = [...document.querySelectorAll<HTMLButtonElement>('#reportNav [data-jump]')];
  let active = buttons[0];
  for (const b of buttons) {
    if ($('#report-' + b.dataset.jump).getBoundingClientRect().top <= top) active = b;
  }
  if (body.scrollTop > 0 && body.scrollTop + body.clientHeight >= body.scrollHeight - 1) active = buttons[buttons.length - 1];
  if (reportJump?.top === body.scrollTop) active = reportJump.button;
  else reportJump = null;
  for (const b of buttons) {
    if (b === active) b.setAttribute('aria-current', 'location');
    else b.removeAttribute('aria-current');
  }
}

function openReport(): void {
  if (mode !== 'play' && mode !== 'replay') return;
  reportFromMenu = !$('#menu').classList.contains('hidden');
  const data = json<Report>(W.report());
  if (!data.agents) return;
  $('#menu').classList.add('hidden');
  $('#report').classList.remove('hidden');
  reportJump = null;
  $('#reportBody').scrollTop = 0;
  hideTip();
  $('#btnCloseReport').textContent = reportFromMenu ? '← Menu' : mode === 'replay' ? '← Replay' : '← Game';
  applyPause();
  setRoute('report');
  renderReport($('#reportBody'), data, players, {
    follow: canWatch() ? (id) => { closeModals(); followPlayer(id); } : null,
    seek: mode === 'replay' ? (tick, id) => { W.seek(tick); followPlayer(id); setPaused(true); closeModals(); } : null,
  });
  updateReportNav();
}

function download(bytes: Uint8Array, name: string): void {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([bytes as BlobPart]));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---- camera & death ------------------------------------------------------

function followPlayer(id: number): void {
  lastFollow = id;
  camMode = 'player';
  W.follow(id);
  renderCamCtl();
}

function setCam(m: CamMode): void {
  camMode = m;
  if (m === 'map') W.overview(vw || innerWidth, vh || innerHeight);
  else if (m === 'leader') followLeader(true);
  else if (m === 'player' && lastFollow >= 0) W.follow(lastFollow);
  else if (m === 'free') W.follow(-1);
  renderCamCtl();
}

/** Leader mode: a new #1 has to stay ahead for a moment before the camera
 * moves: 1 s when the two are close, less the clearer the lead (none from
 * 30% bigger on), and at once if the followed player is gone. */
let challenger = -1, challengerSince = 0;
function followLeader(force = false): void {
  const h = force ? json<Hud>(W.hud()) : hud;
  if (!h?.lb?.length) return;
  const [top, topMass] = h.lb[0];
  if (top === h.follow) { challenger = -1; return; }
  const cur = h.lb.find(([i]) => i === h.follow);
  const now = performance.now();
  if (top !== challenger) { challenger = top; challengerSince = now; }
  const lead = cur ? topMass / Math.max(1, cur[1]) : Infinity;
  const wait = 1000 * Math.min(1, Math.max(0, (1.3 - lead) / 0.3));
  if (force || !cur || now - challengerSince >= wait) {
    challenger = -1;
    lastFollow = top;
    W.follow(top);
  }
}

function renderCamCtl(): void {
  for (const b of document.querySelectorAll<HTMLElement>('#camCtl [data-cam]')) b.classList.toggle('on', b.dataset.cam === camMode);
  const id = hud && hud.follow >= 0 ? hud.follow : lastFollow;
  const p = players[id];
  const btn = $('#camPlayer');
  btn.classList.toggle('hidden', !p);
  if (p) btn.innerHTML = `${dot(p.scolor)}${esc(p.name)}`;
}

function retry(): void {
  if (mode !== 'play') return;
  W.respawn();
  spectating = false;
  syncBodyClass();
  followPlayer(0);
  setPaused(false);
}

function giveUp(): void {
  if (mode !== 'play' || !hud?.human || hud.human.alive) return;
  spectating = true;
  syncBodyClass();
  const k = hud.human.killer_id;
  if (k >= 0 && hud.lb.some(([i]) => i === k)) followPlayer(k); else setCam('leader');
}

// ---- input -------------------------------------------------------------

function bindUi(): void {
  $('#btnStart').onclick = () => startGame();
  $('#btnOpen').onclick = () => $('#file').click();
  $('#opponents').onkeydown = (e) => { if (e.key === 'Enter') startGame(); };
  $('#opponents').oninput = syncBotPick;
  $('#botPick').onclick = (e) => {
    const t = e.target as HTMLElement;
    const pill = t.closest<HTMLElement>('button.pick');
    const row = t.closest<HTMLElement>('b[data-algo]')?.nextElementSibling;
    if (pill) setBot(pill, botsOff.has(pill.dataset.s!));
    else if (row) {
      const bs = [...row.querySelectorAll<HTMLElement>('button.pick')];
      const on = bs.some((b) => botsOff.has(b.dataset.s!));
      for (const b of bs) setBot(b, on);
    } else return;
    syncBotPick();
  };
  $('.pickall').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-all]');
    if (!b) return;
    for (const p of pills()) setBot(p, b.dataset.all === '1');
    syncBotPick();
  };
  $('#btnHelp').onclick = () => $('#legend').classList.toggle('hidden');
  $('#btnCloseLegend').onclick = () => $('#legend').classList.add('hidden');
  $('#btnSample').onclick = () => startGame(true);
  for (const b of document.querySelectorAll<HTMLButtonElement>('[data-lab]')) b.onclick = () => goTo(b.dataset.lab!);
  $('#btnResults').onclick = () => goTo(replayOrigin);
  $('#btnCloseLab').onclick = () => goTo('');
  $('#labResume').onclick = closeModals;
  $('#btnResume').onclick = closeModals;
  $('#btnMenu').onclick = () => showMenu();
  $('#btnReport').onclick = openReport;
  $('#btnMReport').onclick = openReport;
  $('#btnCloseReport').onclick = dismissOverlay;
  $('#reportBody').onscroll = updateReportNav;
  for (const b of document.querySelectorAll<HTMLButtonElement>('[data-jump]')) {
    b.onclick = () => {
      if (b.dataset.jump === 'summary') $('#reportBody').scrollTop = 0;
      else $('#report-' + b.dataset.jump).scrollIntoView({ block: 'start' });
      reportJump = { button: b, top: $('#reportBody').scrollTop };
      updateReportNav();
    };
  }
  $('#report').onclick = (e) => { if ((e.target as HTMLElement).id === 'report') dismissOverlay(); };
  $('#btnPause').onclick = () => setPaused(!paused);
  $('#btnRetry').onclick = retry;
  $('#btnRejoin').onclick = retry;
  $('#btnGiveUp').onclick = giveUp;
  $('#btnExtend').onclick = extendLive;
  $('#btnRewind').onclick = () => void rewind(10);
  $('#btnLive').onclick = goLive;
  $('#btnWinReport').onclick = () => { $('#winner').classList.add('hidden'); openReport(); };
  $('#btnWinClose').onclick = () => $('#winner').classList.add('hidden');
  $('#camCtl').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-cam]');
    if (b) setCam(b.dataset.cam as CamMode);
  };
  const file = $<HTMLInputElement>('#file');
  file.onchange = async () => {
    const f = file.files?.[0];
    if (f) await openReplay(new Uint8Array(await f.arrayBuffer()));
    file.value = '';
  };
  $('#btnSave').onclick = () => {
    const n = W.save_replay();
    const bytes = new Uint8Array(W.memory.buffer, W.out_ptr(), n).slice();
    download(bytes, `agarium-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.agarium`);
  };
  $('#btnWatch').onclick = async () => {
    const r = W.watch_own_replay();
    if (r < 0) return showMenu(str(-r));
    await analyze();
  };
  const intentBox = $<HTMLInputElement>('#showIntents');
  intentBox.checked = showIntents;
  intentBox.onchange = () => {
    showIntents = intentBox.checked;
    localStorage.setItem('intents', showIntents ? '1' : '0');
  };
  $('#btnPlay').onclick = togglePlayback;
  const speed = $<HTMLSelectElement>('#speed');
  speed.onchange = () => { W.set_speed(+speed.value); speed.blur(); };
  const seek = $<HTMLInputElement>('#seek');
  seek.oninput = () => W.seek(+seek.value);
  // pointerdown, not click: the list is re-rendered several times a second,
  // so the row under a press is often replaced before the click would fire.
  $('#lbList').addEventListener('pointerdown', (e) => {
    const li = (e.target as HTMLElement).closest<HTMLElement>('[data-id]');
    if (li && canWatch()) {
      followPlayer(+li.dataset.id!);
      e.preventDefault();
    }
  });

  addEventListener('dragover', (e) => e.preventDefault());
  addEventListener('drop', async (e) => {
    e.preventDefault();
    const f = e.dataTransfer?.files[0];
    if (f) await openReplay(new Uint8Array(await f.arrayBuffer()));
  });

  addEventListener('keydown', (e) => {
    const t = e.target as HTMLElement;
    const menuOpen = !$('#menu').classList.contains('hidden');
    if (rewinding) return;
    if (e.key === 'Escape') {
      if (!$('#legend').classList.contains('hidden') && !anyModalOpen()) {
        $('#legend').classList.add('hidden');
        return;
      }
      if (anyModalOpen()) { if (mode === 'play' || mode === 'replay' || !$('#lab').classList.contains('hidden')) dismissOverlay(); }
      else showMenu();
      return;
    }
    if ((t instanceof HTMLInputElement && t.type !== 'range' && t.type !== 'checkbox') || t instanceof HTMLSelectElement) return;
    if (menuOpen) {
      if (e.key === 'Enter' && t.tagName !== 'BUTTON' && t.tagName !== 'SUMMARY') {
        if (mode === 'play' || mode === 'replay') closeModals(); else startGame();
        e.preventDefault();
      }
      return;
    }
    if (anyModalOpen() || e.metaKey || e.ctrlKey || e.altKey) return;
    const dead = mode === 'play' && hud?.human && !hud.human.alive;
    if (mode === 'play' && botsOnly()) {
      if (e.code === 'Space' || e.code === 'KeyP') { setPaused(!paused); e.preventDefault(); }
      if (e.code === 'ArrowLeft' || e.code === 'Backspace') { void rewind(e.code === 'ArrowLeft' ? 5 : 10); e.preventDefault(); }
    } else if (mode === 'play') {
      if (e.code === 'KeyP') setPaused(!paused);
      if (dead && e.key === 'Enter') { retry(); e.preventDefault(); }
      if (dead && !spectating && e.code === 'KeyF') { giveUp(); return; }
      if (!dead && !paused) {
        if (e.code === 'Space') { W.press_split(); e.preventDefault(); }
        if (e.code === 'KeyW') W.press_eject();
      }
    } else if (mode === 'replay' && hud) {
      const step = hud.rate * 5;
      if (e.code === 'Space') { togglePlayback(); e.preventDefault(); }
      if (e.code === 'ArrowRight' || e.code === 'ArrowLeft' || (rewound && e.code === 'Backspace')) {
        const delta = e.code === 'ArrowRight' ? step : e.code === 'Backspace' ? -2 * step : -step;
        W.seek(Math.max(0, hud.tick + delta));
        e.preventDefault();
      }
      if (rewound && (e.code === 'Enter' || e.code === 'End')) { goLive(); e.preventDefault(); }
    }
    // ↑ / ↓: follow the next bigger / smaller player on the leaderboard.
    if ((canWatch() || (mode === 'play' && botsOnly())) && hud && (e.code === 'ArrowUp' || e.code === 'ArrowDown')) {
      const cur = hud.lb.find(([i]) => i === hud!.follow)?.[2] ?? 0;
      const rank = cur ? Math.max(1, Math.min(hud.alive, cur + (e.code === 'ArrowDown' ? 1 : -1))) : 1;
      const id = W.player_at_rank(rank);
      if (id >= 0) followPlayer(id);
      e.preventDefault();
    }
    if (canWatch()) {
      if (e.code === 'KeyL') setCam('leader');
      if (e.code === 'KeyM') setCam('map');
      if (e.code === 'KeyF' && lastFollow >= 0) setCam('player');
    }
    if (e.code === 'KeyR') openReport();
    if (e.code === 'KeyI') intentBox.click();
    if (e.code === 'KeyH') $('#legend').classList.toggle('hidden');
    if (e.code === 'KeyD') $('#perf').classList.toggle('hidden');
  });

  let drag: { x: number; y: number; moved: boolean } | null = null;
  glCanvas.addEventListener('mousemove', (e) => {
    if (mode === 'play') W.set_mouse(e.clientX * dpr - vw / 2, e.clientY * dpr - vh / 2);
    // Hover help for words drawn on the followed cell.
    const wt = tipAt(worldTips, e.clientX * dpr, e.clientY * dpr);
    if (wt) showTip(wt, e.clientX, e.clientY);
    else hideTip();
    if (canWatch()) {
      // Hand cursor over anything that can be followed; grab hand for panning.
      glCanvas.style.cursor = drag?.moved ? 'grabbing' : W.pick(e.clientX * dpr, e.clientY * dpr, vw, vh) >= 0 ? 'pointer' : 'grab';
    } else if (glCanvas.style.cursor) {
      glCanvas.style.cursor = '';
    }
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) > 4) { drag.moved = true; setCam('free'); }
      if (drag.moved) W.pan(dx * dpr, dy * dpr);
      drag.x = e.clientX;
      drag.y = e.clientY;
    }
  });
  glCanvas.addEventListener('mousedown', (e) => {
    if (canWatch()) drag = { x: e.clientX, y: e.clientY, moved: false };
  });
  addEventListener('mouseup', (e) => {
    if (drag && !drag.moved && canWatch()) {
      const id = W.pick(e.clientX * dpr, e.clientY * dpr, vw, vh);
      if (id >= 0) followPlayer(id);
    }
    drag = null;
  });
  glCanvas.addEventListener('wheel', (e) => {
    if (!canWatch()) return;
    e.preventDefault();
    if (camMode !== 'free') setCam('free');
    W.zoom(Math.exp(-e.deltaY * 0.0015), e.clientX * dpr - vw / 2, e.clientY * dpr - vh / 2);
  }, { passive: false });
  mini.addEventListener('click', (e) => {
    if (!canWatch()) return;
    const r = mini.getBoundingClientRect();
    const ws = W.world_size();
    setCam('free');
    const s = W.cam_scale();
    W.pan(-(((e.clientX - r.left) / r.width) * ws - W.cam_x()) * s, -(((e.clientY - r.top) / r.height) * ws - W.cam_y()) * s);
  });
}

// ---- frame loop ---------------------------------------------------------

let last = performance.now();
let hudAt = 0, fpsAt = 0, frames = 0, fps = 0, simMs = 0, frameMs = 0;

function resize(): void {
  dpr = Math.min(devicePixelRatio || 1, 2);
  const w = Math.round(innerWidth * dpr), h = Math.round(innerHeight * dpr);
  if (w !== vw || h !== vh) {
    vw = glCanvas.width = txt.width = w;
    vh = glCanvas.height = txt.height = h;
  }
}

function loop(now: number): void {
  const dt = Math.min(now - last, 250);
  last = now;
  resize();
  if (mode !== 'idle') {
    const t0 = performance.now();
    W.advance(dt, 0);
    const t1 = performance.now();
    const n = W.frame(vw, vh, dt);
    renderer.draw(W.memory, W.inst_ptr(), n, [W.cam_x(), W.cam_y(), W.cam_scale()], vw, vh, W.world_size());
    easeBrain(dt);
    drawLabels();
    simMs = simMs * 0.9 + (t1 - t0) * 0.1;
    frameMs = frameMs * 0.9 + (performance.now() - t0) * 0.1;
    if (now - hudAt > 120) {
      hudAt = now;
      hud = json<Hud>(W.hud());
      updateHud(n);
      drawMinimap();
      const len = mode !== 'demo' ? W.brain() : 0;
      cellBrain = len ? json<Brain>(len) : null;
    }
    // Every frame, from the eased snapshot, so the panel glides like the overlay.
    if (mode !== 'demo') drawBrain($('#brain'), () => shownBrain);
  } else {
    renderer.draw(W.memory, 0, 0, [6000, 6000, vh / 12000], vw, vh, 12000);
  }
  frames++;
  if (now - fpsAt > 500) {
    fps = (frames * 1000) / (now - fpsAt);
    frames = 0;
    fpsAt = now;
  }
  requestAnimationFrame(loop);
}

/**
 * Text and decision overlay on top of the cells. Label buffer: 7 floats per
 * visible cell (x, y, radius px, player, mass, mouse target x, y — screen px).
 */
const LS = 7;
let cellBrain: Brain | null = null;
/** What the overlay draws: eased toward cellBrain every frame, so arrows glide
 * between the ~8 brain snapshots per second instead of jumping. */
let shownBrain: Brain | null = null;
let shownFor = -1;
function easeBrain(dt: number): void {
  const t = cellBrain, follow = hud?.follow ?? -1;
  if (!t) { shownBrain = null; return; }
  if (!shownBrain || shownBrain.type !== t.type || shownFor !== follow) {
    shownBrain = structuredClone(t);
    shownFor = follow;
    return;
  }
  const k = 1 - Math.exp(-dt / 160);
  const mix = (a: number[], b: number[]) => { for (let i = 0; i < b.length; i++) a[i] += (b[i] - a[i]) * k; };
  const s = shownBrain;
  if (s.type === 'field' && t.type === 'field') {
    t.terms.forEach((tt, i) => { const st = s.terms[i]; for (let j = 1; j < 4; j++) st[j] = (st[j] as number) + ((tt[j] as number) - (st[j] as number)) * k; });
    mix(s.dir, t.dir);
    s.split = t.split; s.threatened = t.threatened; s.walls = t.walls;
  } else if (s.type === 'pursuit' && t.type === 'pursuit') {
    // Turn along the shorter arc, keeping the arrow full length even on a reversal.
    const a = Math.atan2(s.dir[1], s.dir[0]);
    const delta = Math.atan2(t.dir[1], t.dir[0]) - a;
    const angle = a + k * Math.atan2(Math.sin(delta), Math.cos(delta));
    s.dir = [Math.cos(angle), Math.sin(angle)];
    mix(s.food, t.food);
    s.lead = t.lead;
    s.target = t.target;
    s.split = t.split;
  } else if (s.type === 'net' && t.type === 'net') {
    mix(s.x, t.x); mix(s.h, t.h); mix(s.y, t.y); mix(s.arrows, t.arrows); mix(s.dir, t.dir);
  } else if (s.type === 'radar' && t.type === 'radar') {
    mix(s.x, t.x); mix(s.h, t.h); mix(s.y, t.y); mix(s.dir, t.dir); mix(s.p, t.p); mix(s.score, t.score);
  }
}
let showIntents = localStorage.getItem('intents') !== '0';
function drawLabels(): void {
  ctx.clearRect(0, 0, vw, vh);
  worldTips.length = 0;
  const n = W.label_count();
  if (!n) return;
  const L = new Float32Array(W.memory.buffer, W.label_ptr(), n * LS);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.lineJoin = 'round';
  const follow = hud?.follow ?? -1;
  // The followed bot shows its senses instead of its name (the HUD has that).
  const brainOn = follow >= 0 && shownBrain !== null;
  // Biggest cells first; skip any label that would overlap one already drawn.
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => L[b * LS + 2] - L[a * LS + 2]);

  if (showIntents) {
    // One arrow per player, from its biggest visible piece toward its mouse.
    const done = new Set<number>();
    ctx.lineCap = 'round';
    for (const i of order) {
      const id = L[i * LS + 3];
      if (done.has(id)) continue;
      done.add(id);
      const p = players[id];
      if (!p || (p.human && mode === 'play') || (brainOn && id === follow)) continue;
      const x = L[i * LS], y = L[i * LS + 1], r = L[i * LS + 2];
      const dx = L[i * LS + 5] - x, dy = L[i * LS + 6] - y, d = Math.hypot(dx, dy);
      if (d < r + 2) continue;
      const ux = dx / d, uy = dy / d, len = Math.min(d - r, 14 * dpr + r * 0.45);
      cellArrow(ctx, x + ux * (r + 2 * dpr), y + uy * (r + 2 * dpr), ux, uy, len, 'rgba(255,255,255,0.5)', 1.6 * dpr, 5 * dpr);
    }
  }

  // Followed bot: its senses are drawn on its biggest piece. Reserve that
  // space (caption under the cell, and the radar ring) so no name lands on it.
  let bi = -1;
  if (brainOn) for (let i = 0; i < n; i++) if (L[i * LS + 3] === follow && (bi < 0 || L[i * LS + 2] > L[bi * LS + 2])) bi = i;
  const boxes: number[] = [];
  if (bi >= 0) {
    const bx = L[bi * LS], by = L[bi * LS + 1], r0 = L[bi * LS + 2] + 6 * dpr;
    const ring = shownBrain!.type === 'radar' ? 32 * dpr : 0;
    boxes.push(bx, by + r0 + ring + 14 * dpr, 100 * dpr, 9 * dpr);
    if (ring) boxes.push(bx, by, (r0 + ring) * 0.85, (r0 + ring) * 0.85);
  }
  const named = new Set<number>();
  for (const i of order) {
    const x = L[i * LS], y = L[i * LS + 1], r = L[i * LS + 2], id = L[i * LS + 3], m = L[i * LS + 4];
    const p = players[id];
    if (!p || (brainOn && id === follow)) continue;
    // Split players: name only their biggest piece unless a piece is big on screen.
    if (named.has(id) && r < 60 * dpr) continue;
    named.add(id);
    const fs = Math.min(Math.max(r * 0.3, 10 * dpr), 72 * dpr);
    const hw = p.name.length * fs * 0.3, hh = fs * (r > 34 * dpr ? 1.1 : 0.6);
    let hit = false;
    for (let k = 0; k < boxes.length && !hit; k += 4) {
      hit = Math.abs(boxes[k] - x) < boxes[k + 2] + hw && Math.abs(boxes[k + 1] - y) < boxes[k + 3] + hh;
    }
    if (hit) continue;
    boxes.push(x, y, hw, hh);
    ctx.font = `600 ${fs}px ui-sans-serif, system-ui, sans-serif`;
    ctx.lineWidth = Math.max(2.5, fs * 0.18);
    ctx.strokeStyle = 'rgba(0,0,0,0.7)';
    ctx.fillStyle = '#fff';
    const showMass = r > 26 * dpr;
    const ny = showMass ? y - fs * 0.32 : y;
    ctx.strokeText(p.name, x, ny);
    ctx.fillText(p.name, x, ny);
    if (showMass) {
      // Mass: bold, near the name size, with a heavy outline so it reads on any colour.
      const ms = Math.max(fs * 0.8, 10 * dpr);
      ctx.font = `700 ${ms}px ui-sans-serif, system-ui, sans-serif`;
      ctx.lineWidth = Math.max(2.5, ms * 0.22);
      ctx.strokeText(fmtMass(m), x, ny + fs * 0.95);
      ctx.fillText(fmtMass(m), x, ny + fs * 0.95);
    }
  }

  if (brainOn) {
    // Anchor on the followed player's biggest visible piece.
    if (bi >= 0) drawBrainOnCell(ctx, L[bi * LS], L[bi * LS + 1], L[bi * LS + 2] + 6 * dpr, shownBrain!, dpr);
  }
}

function lbTip(i: number): string {
  const p = players[i];
  if (!p) return '';
  return `${strategyTip(p.strategy, p.kind)}${canWatch() ? '\n\n**Click** to follow' : ''}`;
}

function updateHud(n: number): void {
  if (!hud || hud.mode === 'idle') return;
  if (camMode === 'leader') followLeader();
  renderCamCtl();
  if (mode === 'demo') return;
  const me = hud.me;
  const pc = (i: number) => players[i].scolor;
  const f = hud.follow >= 0 ? players[hud.follow] : null;
  let s = '';
  if (me && f) {
    s += `<div class="who">${dot(pc(hud.follow))}${esc(f.name)} <span class="tag" data-tip="${esc(strategyTip(f.strategy, f.kind))}">${esc(botType(f.strategy, f.kind))}</span></div>`;
    if (me.alive) {
      s += `<div class="big" data-tip="**Mass**&#10;Total of all pieces.&#10;Pellet = 0.5 · eaten cell = its whole mass">${fmtMass(me.mass)}</div>`;
      s += `<div class="dim"><span data-tip="**Rank**&#10;Place on the leaderboard, by mass, among players alive.">#${me.rank} of ${hud.alive}</span>`
        + ` · <span data-tip="**Cells**&#10;Pieces after splitting (max 16).&#10;They merge again after a timer.">${me.cells} cell${me.cells === 1 ? '' : 's'}</span>`
        + ` · <span data-tip="**Kills**&#10;Players eaten completely.">${me.kills} kill${me.kills === 1 ? '' : 's'}</span></div>`;
    } else {
      s += `<div class="big gone">eaten</div><div class="dim">by ${esc(me.killer ?? 'someone')}</div>`;
    }
  } else {
    s += `<div class="who">${camMode === 'map' ? 'Whole map' : 'Free camera'}</div><div class="dim">click a cell to follow it</div>`;
  }
  if (mode === 'play' && !botsOnly()) s += `<div class="clock" data-tip="**Game time**">${fmtTime(hud.tick / hud.rate)}</div>`;
  $('#stats').innerHTML = s;

  // Leaderboard: top 10, then (after a gap) you and the followed player.
  const human = hud.human;
  let prev = 0, rows = '';
  for (const [i, m, rank] of hud.lb) {
    if (rank > prev + 1) rows += '<div class="gap">⋯</div>';
    prev = rank;
    const cls = [players[i]?.human ? 'you' : '', i === hud.follow ? 'fol' : ''].join(' ');
    rows += `<div class="row ${cls}" data-id="${i}" data-tip="${esc(lbTip(i))}"><span class="rk">${rank}</span>${dot(pc(i))}<span class="nm">${esc(players[i]?.name ?? '?')}</span><span class="m">${fmtMass(m)}</span></div>`;
  }
  if (human && !human.alive) {
    rows += `<div class="gap">⋯</div><div class="row you dead"><span class="rk">–</span>${dot(pc(human.id))}<span class="nm">You</span><span class="m">eaten</span></div>`;
  }
  $('#lbList').innerHTML = rows;

  const death = $('#death');
  const showDeath = mode === 'play' && human && !human.alive && !spectating;
  death.classList.toggle('hidden', !showDeath);
  if (showDeath) {
    death.querySelector('.dtitle')!.innerHTML = `Eaten by <b>${esc(human.killer ?? 'someone')}</b>`;
    death.querySelector('.dsub')!.textContent = `You lasted ${fmtTime(human.life)} · ${human.kills} kill${human.kills === 1 ? '' : 's'} this game`;
  }

  if (mode === 'replay' && hud.can_extend) {
    // Offer the live continuation for the last quarter (the last minute of a 4-minute match).
    const from = Math.max(hud.end * 0.75, hud.end - 60 * hud.rate);
    $('#btnExtend').classList.toggle('hidden', hud.tick < from);
    if (extendPending && hud.tick >= hud.end) extendLive();
  }
  if (hud.lives > 0) {
    $('#lbHead').textContent = `${hud.left} of ${hud.players} left`;
    if (hud.left <= 1 && !winnerShown && hud.lb.length) {
      winnerShown = true;
      const w = hud.lb[0][0];
      $('#winner .dtitle').innerHTML = `${dot(pc(w))}<b>${esc(players[w]?.name ?? '?')}</b> wins`;
      $('#winner .dsub').textContent = `Last one left after ${fmtTime(hud.tick / hud.rate)} · ${players[w] ? botType(players[w].strategy, players[w].kind) : ''}`;
      $('#winner').classList.remove('hidden');
    }
  } else $('#lbHead').textContent = '';
  if (botsOnly()) $('#time').textContent = `live ${fmtTime(hud.tick / hud.rate)}`;
  if (mode === 'replay') {
    const seek = $<HTMLInputElement>('#seek');
    seek.max = String(hud.end);
    if (!seek.matches(':active')) seek.value = String(hud.tick);
    $('#time').textContent = rewound ? `${fmtTime(Math.ceil((hud.end - hud.tick) / hud.rate))} to live` : `${fmtTime(hud.tick / hud.rate)} / ${fmtTime(hud.end / hud.rate)}`;
    // Rewound: caught up with the frozen live game, so it carries on.
    if (rewound && !paused && hud.tick >= hud.end) goLive();
    else if (hud.tick >= hud.end && !paused) setPaused(true);
  }
  if (!$('#perf').classList.contains('hidden')) {
    $('#perf').innerHTML =
      `${fps.toFixed(0)} fps · sim+ai ${simMs.toFixed(2)} ms · draw ${Math.max(0, frameMs - simMs).toFixed(2)} ms<br>${n} circles · ${hud.bodies} bodies · ${hud.pellets} pellets`;
  }
}

/** Alive players as dots (4 floats each: x, y, mass, id) plus the camera rectangle. */
function drawMinimap(): void {
  const n = W.minimap();
  const size = mini.width;
  mctx.clearRect(0, 0, size, size);
  mctx.fillStyle = 'rgba(14,20,38,0.75)';
  mctx.fillRect(0, 0, size, size);
  const ws = W.world_size();
  const k = size / ws;
  mctx.strokeStyle = 'rgba(120,150,220,0.12)';
  mctx.lineWidth = 1;
  for (let i = 1; i < 6; i++) {
    const g = (i * size) / 6;
    mctx.beginPath(); mctx.moveTo(g, 0); mctx.lineTo(g, size); mctx.moveTo(0, g); mctx.lineTo(size, g); mctx.stroke();
  }
  const M = new Float32Array(W.memory.buffer, W.out_ptr(), n * 4);
  const follow = hud?.follow ?? -1;
  for (let i = 0; i < n; i++) {
    const x = M[i * 4] * k, y = M[i * 4 + 1] * k, m = M[i * 4 + 2], id = M[i * 4 + 3];
    const p = players[id];
    if (!p) continue;
    mctx.fillStyle = css(p.scolor);
    mctx.globalAlpha = id === follow ? 1 : 0.75;
    mctx.beginPath(); mctx.arc(x, y, Math.max(1.5, Math.sqrt(m) * 10 * k), 0, Math.PI * 2); mctx.fill();
    if (id === follow) { mctx.strokeStyle = '#fff'; mctx.lineWidth = 1.5; mctx.stroke(); }
  }
  mctx.globalAlpha = 1;
  const s = W.cam_scale();
  const hw = vw / 2 / s, hh = vh / 2 / s;
  mctx.strokeStyle = 'rgba(255,255,255,0.6)';
  mctx.lineWidth = 1;
  mctx.strokeRect((W.cam_x() - hw) * k, (W.cam_y() - hh) * k, hw * 2 * k, hh * 2 * k);
}

void boot();
