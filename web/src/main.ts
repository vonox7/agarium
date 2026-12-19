import { Renderer } from './gl';
import { renderReport } from './report';
import { cellArrow, drawBrain, drawBrainOnCell, worldTips } from './brain';
import { algorithmTip, botType, hideTip, initTips, showTip, strategyTip, tipAt } from './tips';
import type { Brain, AgariumExports, Hud, PlayerMeta, Report } from './types';

type Mode = 'idle' | 'play' | 'replay';

const $ = <T extends HTMLElement = HTMLElement>(s: string): T => {
  const el = document.querySelector<T>(s);
  if (!el) throw new Error(`missing element ${s}`);
  return el;
};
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

async function boot(): Promise<void> {
  initTips();
  let mem: WebAssembly.Memory | undefined;
  const { instance } = await WebAssembly.instantiateStreaming(fetch('agarium.wasm'), {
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
  const saved = localStorage.getItem('roster');
  if (saved) $<HTMLInputElement>('#roster').value = saved;
  bindUi();
  requestAnimationFrame(loop);
}

// ---- modes -------------------------------------------------------------

function setMode(m: Mode): void {
  mode = m;
  document.body.className = 'mode-' + m;
  $('#hud').classList.toggle('hidden', m === 'idle');
  players = m === 'idle' ? [] : json<PlayerMeta[]>(W.names());
  setPaused(false);
  renderStrategyLegend();
}

/** Color key for "color by strategy". */
function renderStrategyLegend(): void {
  const el = $('#slegend');
  if (mode === 'idle') { el.classList.add('hidden'); return; }
  // Grouped by algorithm; each algorithm lists the strategies (weight sets) it runs.
  const algos = new Map<string, Map<string, [number, number]>>();
  for (const p of players) {
    if (p.human) continue;
    const g = algos.get(p.kind) ?? new Map<string, [number, number]>();
    algos.set(p.kind, g);
    const e = g.get(p.strategy);
    if (e) e[1]++; else g.set(p.strategy, [p.scolor, 1]);
  }
  el.innerHTML = [...algos].map(([algo, strats]) => {
    const items = [...strats].map(([s, [c, n]]) => {
      const label = s === algo ? (strats.size > 1 ? 'default' : '') : s;
      return `<span data-tip="${esc(`${strategyTip(s, algo)}\n\n**${n}** in this game`)}">${dot(c)}${esc(label)}${label ? ' ' : ''}<i>${n}</i></span>`;
    }).join('');
    return `<div class="lg-algo"><b data-tip="${esc(algorithmTip(algo))}">${esc(algo)}</b><span>${items}</span></div>`;
  }).join('');
  el.classList.remove('hidden');
}

function startGame(): void {
  const roster = $<HTMLInputElement>('#roster').value.trim() || '200';
  const bytes = new TextEncoder().encode(roster);
  const ptr = W.in_buf(bytes.length); // may grow memory: take the buffer view afterwards
  new Uint8Array(W.memory.buffer, ptr, bytes.length).set(bytes);
  const r = W.start_play(+$<HTMLInputElement>('#seed').value >>> 0, Math.max(1, +$<HTMLInputElement>('#think').value || 3));
  if (r < 0) return showMenu(str(-r));
  localStorage.setItem('roster', roster);
  setMode('play');
  closeModals();
  if (!localStorage.getItem('seenLegend')) { $('#legend').classList.remove('hidden'); localStorage.setItem('seenLegend', '1'); }
}

async function openReplay(bytes: Uint8Array): Promise<void> {
  const ptr = W.in_buf(bytes.length);
  new Uint8Array(W.memory.buffer, ptr, bytes.length).set(bytes);
  const r = W.load_replay();
  if (r < 0) return showMenu(str(-r));
  await analyze();
}

async function openSample(): Promise<void> {
  const res = await fetch('sample.agarium');
  if (!res.ok) return showMenu('No sample replay is bundled with this build.');
  await openReplay(new Uint8Array(await res.arrayBuffer()));
}

/** Re-simulates the whole replay in chunks (keyframes + statistics) with a progress bar. */
async function analyze(): Promise<void> {
  closeModals();
  $('#loading').classList.remove('hidden');
  setMode('replay');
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
  hud = json<Hud>(W.hud());
  if (hud.error) showMenu(hud.error);
}

function showMenu(err = ''): void {
  $('#menuErr').textContent = err;
  $('#btnResume').classList.toggle('hidden', mode === 'idle');
  $('#menu').classList.remove('hidden');
  if (mode === 'play') W.set_paused(1);
}

function closeModals(): void {
  for (const m of document.querySelectorAll('.modal')) m.classList.add('hidden');
  if (mode === 'play') W.set_paused(0);
}

function anyModalOpen(): boolean {
  return [...document.querySelectorAll('.modal')].some((m) => !m.classList.contains('hidden'));
}

function setPaused(p: boolean): void {
  paused = p;
  W.set_paused(p ? 1 : 0);
  $('#btnPlay').textContent = p ? '▶' : '⏸';
}

function openReport(): void {
  const data = json<Report>(W.report());
  if (!data.agents) return;
  if (mode === 'play') W.set_paused(1);
  $('#report').classList.remove('hidden');
  renderReport($('#reportBody'), data, players, {
    follow: (id) => { W.follow(id); closeModals(); },
    seek: mode === 'replay' ? (tick, id) => { W.seek(tick); W.follow(id); setPaused(true); closeModals(); } : null,
  });
}

function download(bytes: Uint8Array, name: string): void {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([bytes as BlobPart]));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---- input -------------------------------------------------------------

function bindUi(): void {
  $('#btnStart').onclick = startGame;
  $('#roster').onkeydown = (e) => { if (e.key === 'Enter') startGame(); };
  for (const b of document.querySelectorAll<HTMLElement>('#presets [data-algo]')) {
    const a = b.dataset.algo!;
    b.dataset.tip = a === 'field' ? `${algorithmTip('field')}\nEach button adds 20 bots with that strategy.`
      : a === 'neural' ? '**Algorithms:** {neural} and {radar}\nTwo small neural nets, with default weights.\nEvolve better weights with `agarium evolve`.'
      : '**Baselines**\nVery simple bots to compare against: {wanderer} and {random}.';
  }
  for (const b of document.querySelectorAll<HTMLElement>('#presets [data-p]')) {
    const p = b.dataset.p!;
    b.dataset.tip = p === 'default'
      ? '**Default mix**\n200 bots of every algorithm and strategy.\n**Click** to reset the list'
      : `${strategyTip(p)}\n\n**Click** to add 20`;
  }
  $('#presets').onclick = (e) => {
    const b = (e.target as HTMLElement).closest<HTMLElement>('[data-p]');
    if (!b) return;
    const inp = $<HTMLInputElement>('#roster');
    inp.value = b.dataset.p === 'default' ? '200' : (/^\d+$/.test(inp.value.trim()) ? '' : inp.value.trim() + (inp.value.trim() ? ', ' : '')) + `${b.dataset.p}:20`;
  };
  $('#btnHelp').onclick = () => $('#legend').classList.toggle('hidden');
  $('#btnCloseLegend').onclick = () => $('#legend').classList.add('hidden');
  $('#btnSample').onclick = () => void openSample();
  $('#btnResume').onclick = closeModals;
  $('#btnMenu').onclick = () => showMenu();
  $('#btnReport').onclick = openReport;
  $('#btnCloseReport').onclick = closeModals;
  $('#report').onclick = (e) => { if ((e.target as HTMLElement).id === 'report') closeModals(); };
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
  $('#btnPlay').onclick = () => setPaused(!paused);
  const speed = $<HTMLSelectElement>('#speed');
  speed.onchange = () => W.set_speed(+speed.value);
  const seek = $<HTMLInputElement>('#seek');
  seek.oninput = () => W.seek(+seek.value);
  $('#btnFree').onclick = () => W.follow(-1);
  // pointerdown, not click: the list is re-rendered several times a second,
  // so the row under a press is often replaced before the click would fire.
  $('#lb ol').addEventListener('pointerdown', (e) => {
    const li = (e.target as HTMLElement).closest<HTMLElement>('li');
    if (li && mode === 'replay') {
      W.follow(+li.dataset.id!);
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
    if (t instanceof HTMLInputElement && t.type !== 'range' && t.type !== 'checkbox') return;
    if (e.key === 'Escape') {
      if (anyModalOpen() && mode !== 'idle') closeModals();
      else showMenu();
      return;
    }
    if (anyModalOpen()) return;
    if (mode === 'play') {
      if (e.code === 'Space') { W.press_split(); e.preventDefault(); }
      if (e.code === 'KeyW') W.press_eject();
    } else if (mode === 'replay' && hud) {
      const step = hud.rate * 5;
      if (e.code === 'Space') { setPaused(!paused); e.preventDefault(); }
      if (e.code === 'ArrowRight') W.seek(hud.tick + step);
      if (e.code === 'ArrowLeft') W.seek(Math.max(0, hud.tick - step));
    }
    if (e.code === 'KeyR' && mode !== 'idle') openReport();
    if (e.code === 'KeyI' && mode !== 'idle') intentBox.click();
    if (e.code === 'KeyH' && mode !== 'idle') $('#legend').classList.toggle('hidden');
  });

  let drag: { x: number; y: number; moved: boolean } | null = null;
  glCanvas.addEventListener('mousemove', (e) => {
    if (mode === 'play') W.set_mouse(e.clientX * dpr - vw / 2, e.clientY * dpr - vh / 2);
    // Hover help for words drawn on the followed cell.
    const wt = tipAt(worldTips, e.clientX * dpr, e.clientY * dpr);
    if (wt) showTip(wt, e.clientX, e.clientY);
    else hideTip();
    if (mode === 'replay') {
      // Hand cursor over anything that can be followed; grab hand for panning.
      glCanvas.style.cursor = drag?.moved ? 'grabbing' : W.pick(e.clientX * dpr, e.clientY * dpr, vw, vh) >= 0 ? 'pointer' : 'grab';
    } else if (glCanvas.style.cursor) {
      glCanvas.style.cursor = '';
    }
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) > 4) { drag.moved = true; W.follow(-1); }
      if (drag.moved) W.pan(dx * dpr, dy * dpr);
      drag.x = e.clientX;
      drag.y = e.clientY;
    }
  });
  glCanvas.addEventListener('mousedown', (e) => {
    if (mode === 'replay') drag = { x: e.clientX, y: e.clientY, moved: false };
  });
  addEventListener('mouseup', (e) => {
    if (drag && !drag.moved && mode === 'replay') {
      const id = W.pick(e.clientX * dpr, e.clientY * dpr, vw, vh);
      if (id >= 0) W.follow(id);
    }
    drag = null;
  });
  glCanvas.addEventListener('wheel', (e) => {
    if (mode !== 'replay') return;
    e.preventDefault();
    W.follow(-1);
    W.zoom(Math.exp(-e.deltaY * 0.0015), e.clientX * dpr - vw / 2, e.clientY * dpr - vh / 2);
  }, { passive: false });
  mini.addEventListener('click', (e) => {
    if (mode !== 'replay') return;
    const r = mini.getBoundingClientRect();
    const ws = W.world_size();
    W.follow(-1);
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
      cellBrain = null;
      drawBrain($('#brain'), () => {
        const len = W.brain();
        cellBrain = len ? json<Brain>(len) : null;
        return cellBrain;
      });
    }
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
    s.split = t.split; s.threatened = t.threatened; s.walls = t.walls; s.remembered = t.remembered;
  } else if ((s.type === 'net' && t.type === 'net') || (s.type === 'radar' && t.type === 'radar')) {
    mix(s.x, t.x); mix(s.h, t.h); mix(s.y, t.y);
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

  const boxes: number[] = [];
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
    let bi = -1;
    for (let i = 0; i < n; i++) if (L[i * LS + 3] === follow && (bi < 0 || L[i * LS + 2] > L[bi * LS + 2])) bi = i;
    if (bi >= 0) drawBrainOnCell(ctx, L[bi * LS], L[bi * LS + 1], L[bi * LS + 2] + 6 * dpr, shownBrain!, dpr);
  }
}

function lbTip(i: number): string {
  const p = players[i];
  if (!p) return '';
  return `${strategyTip(p.strategy, p.kind)}${mode === 'replay' ? '\n\n**Click** to follow' : ''}`;
}

function updateHud(n: number): void {
  if (!hud || hud.mode === 'idle') return;
  const me = hud.me;
  const pc = (i: number) => players[i].scolor;
  const f = hud.follow >= 0 ? players[hud.follow] : null;
  let s = '';
  if (me && f) {
    s += `<div class="who">${dot(pc(hud.follow))}${esc(f.name)} <span class="tag" data-tip="${esc(strategyTip(f.strategy, f.kind))}">${esc(botType(f.strategy, f.kind))}</span></div>`;
    s += `<div class="big">${me.alive ? fmtMass(me.mass) : '—'}</div>`;
    s += `<div class="dim"><span data-tip="**Mass**&#10;Total of all pieces.&#10;Pellet = 0.5 · eaten cell = its whole mass">mass</span> · <span data-tip="**Rank**&#10;Place on the leaderboard, by mass.">rank #${me.rank}</span> · <span data-tip="**Cells**&#10;Pieces after splitting (max 16).&#10;They merge again after a timer.">${me.cells} cell${me.cells === 1 ? '' : 's'}</span> · <span data-tip="**Kills**&#10;Players eaten completely in this life.">${me.kills} kills</span></div>`;
  } else {
    s += `<div class="who">Free camera</div><div class="dim">click a cell to follow it</div>`;
  }
  $('#stats').innerHTML = s;

  $('#lb ol').innerHTML = hud.lb
    .map(([i, m]) => `<li data-id="${i}" data-tip="${esc(lbTip(i))}" class="${i === hud!.follow ? 'me' : ''}">${dot(pc(i))}${esc(players[i]?.name ?? '?')}<span class="m">${fmtMass(m)}</span></li>`)
    .join('');

  const death = $('#death');
  if (mode === 'play' && me && !me.alive) {
    death.classList.remove('hidden');
    death.innerHTML = `Eaten by <b>${esc(me.killer ?? 'someone')}</b><div class="dim">respawning in ${me.respawn_in.toFixed(1)} s</div>`;
  } else death.classList.add('hidden');

  if (mode === 'replay') {
    const seek = $<HTMLInputElement>('#seek');
    seek.max = String(hud.end);
    if (document.activeElement !== seek) seek.value = String(hud.tick);
    $('#time').textContent = `${fmtTime(hud.tick / hud.rate)} / ${fmtTime(hud.end / hud.rate)}`;
    $('#following').innerHTML = f ? `${dot(pc(hud.follow))}${esc(f.name)}` : '';
    if (hud.tick >= hud.end && !paused) setPaused(true);
  }
  $('#perf').innerHTML =
    `${fps.toFixed(0)} fps · sim+ai ${simMs.toFixed(2)} ms · draw ${Math.max(0, frameMs - simMs).toFixed(2)} ms<br>${n} circles · ${hud.bodies} bodies · ${hud.pellets} pellets` +
    (mode === 'play' ? `<br>game time ${fmtTime(hud.tick / hud.rate)}` : '');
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
