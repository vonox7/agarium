import type { Brain, BrainField, BrainNet, BrainRadar } from './types';
import { drawNetGraph, netInfoHtml, netNodeAt, type NetLayout } from './netgraph';
import { addTip, explain, showTip, tipAt, type TipBox } from './tips';

/** Hover boxes for the brain panel (CSS px) and for the in-world overlay (device px). */
const panelTips: TipBox[] = [];
export const worldTips: TipBox[] = [];

// Live view of the followed bot's decision making.
//  - field bots: each steering term as a weighted arrow, plus the resulting direction
//  - neural and radar bots: the whole net as a graph (netgraph.ts), lit by the signal flowing now;
//    neural also gets a compass on the left: its five arrows, each scaled by the gain the net
//    gives it right now, and the direction they add up to

type RGB = [number, number, number];
const TERM_COLORS: Record<string, string> = { food: '#96c8ff', prey: '#ffd24f', danger: '#ff5e7a', memory: '#ff9fb0', virus: '#55e37a', wall: '#8f7bff', hide: '#4fd1ff', sidestep: '#ffa94d' };

function esc(t: string): string { return t.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;'); }
function rgba(c: RGB, a: number): string { return `rgba(${c[0]},${c[1]},${c[2]},${a})`; }

let canvas: HTMLCanvasElement | null = null;
let ctx: CanvasRenderingContext2D;
let last = '';
/** Net graph in the panel: layout of the last frame, hovered / pinned node, the info box above the panel. */
let liveLayout: NetLayout | null = null;
/** The graph's left edge in the panel (neural: right of its compass). */
let liveX = 0;
let liveHover: number | null = null;
let livePin: number | null = null;
let info: HTMLDivElement;
let liveInfoHtml = '';

export function drawBrain(panel: HTMLElement, getData: () => Brain | null): void {
  const d = getData();
  if (!d) { panel.classList.add('hidden'); last = ''; liveLayout = null; return; }
  panel.classList.remove('hidden');
  if (!canvas) {
    canvas = panel.querySelector('canvas')!;
    ctx = canvas.getContext('2d')!;
    const cv = canvas;
    cv.addEventListener('mousemove', (e) => {
      const r = cv.getBoundingClientRect();
      if (liveLayout) {
        liveHover = netNodeAt(liveLayout, e.clientX - r.left - liveX, e.clientY - r.top);
        showTip(undefined, 0, 0);
        cv.style.cursor = 'pointer';
        return;
      }
      const t = tipAt(panelTips, e.clientX - r.left, e.clientY - r.top);
      showTip(t, e.clientX, e.clientY);
      cv.style.cursor = t ? 'help' : '';
    });
    cv.addEventListener('mouseleave', () => { showTip(undefined, 0, 0); liveHover = null; });
    cv.addEventListener('click', (e) => {
      if (!liveLayout) return;
      const r = cv.getBoundingClientRect();
      const id = netNodeAt(liveLayout, e.clientX - r.left - liveX, e.clientY - r.top);
      livePin = id === livePin ? null : id;
    });
    info = document.createElement('div');
    info.className = 'netinfo hidden';
    panel.appendChild(info);
  }
  panelTips.length = 0;
  const dpr = Math.min(devicePixelRatio || 1, 2);
  panel.classList.toggle('pursuit', d.type === 'pursuit');
  panel.classList.toggle('netview', d.type === 'radar' || d.type === 'net');
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const title = panel.querySelector<HTMLElement>('.btitle')!;
  const isNet = d.type === 'radar' || d.type === 'net';
  if (d.type !== last) { liveHover = livePin = null; }
  if (isNet) {
    if (last !== d.type) {
      const name = d.type === 'radar' ? 'Radar net' : 'Neural net';
      const how = d.type === 'radar'
        ? '\n\n**Left:** what the direction it picked looks like\n**Middle:** the 6 shared neurons; the ring around each = its activation in all 8 directions\n**Right:** direction shares, split'
        : '\n\n**Compass:** each arrow ({food}, {danger}, {prey}, {virus}, {wall}, {hide}, {sidestep}) scaled by how much it counts right now; white = where it goes\n**Left:** what it senses (none of it depends on direction)\n**Middle:** 6 hidden neurons\n**Right:** the gain of each arrow, and split';
      title.innerHTML = `<span class="tt" data-tip="${esc(explain(d.type === 'radar' ? 'radar' : 'neural')! + how + '\n\nLines: {+} cyan · {-} orange, thickness = signal flowing now (weight × input)\nHover a node to see what goes in and out; click to pin it.')}">${name}</span>`;
    }
    const focus = livePin ?? liveHover;
    liveX = d.type === 'net' ? drawCompass(d, h) : 0;
    ctx.save();
    ctx.translate(liveX, 0);
    liveLayout = drawNetGraph(ctx, w - liveX, h, { kind: d.type === 'radar' ? 'radar' : 'neural', g: d.g, x: d.x, mode: 'signal' }, focus, true);
    ctx.restore();
    const html = focus == null ? '' : netInfoHtml(liveLayout, focus);
    if (html !== liveInfoHtml) { liveInfoHtml = html; info.innerHTML = html; info.classList.toggle('hidden', !html); }
  } else {
    liveLayout = null;
    if (liveInfoHtml) { liveInfoHtml = ''; info.innerHTML = ''; info.classList.add('hidden'); }
    if (d.type === 'pursuit') {
      if (last !== d.type) title.innerHTML = `<span class="tt" data-tip="${esc(explain('pursuit')! + '\n\nLonger cyan bars mean more food per second. The white arrow shows the chosen route. Lead is the smallest time advantage over predators along that route.')}">Pursuit</span>`;
      drawPursuit(d, w, h);
      last = d.type;
      return;
    }
    if (last !== 'field') title.innerHTML = `<span class="tt" data-tip="${esc(explain('field')! + '\n\n**Bars:** strength of each pull right now\n**White arrow:** the resulting direction\nHover any label for details.')}">Steering field</span>`;
    drawField(d, w, h);
  }
  last = d.type;
}


/** Neural: each arrow times its current gain, and the direction they add up to. Returns its width. */
function drawCompass(d: BrainNet, h: number): number {
  const R = Math.max(24, Math.min(54, h / 2 - 16)), cx = R + 8, cy = h / 2;
  ctx.strokeStyle = 'rgba(120,150,220,0.25)';
  ctx.lineWidth = 1;
  for (const r of [R, R / 2]) { ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke(); }
  const terms = d.arrowNames.map((n, k) => ({ n, x: d.arrows[2 * k] * d.y[k], y: d.arrows[2 * k + 1] * d.y[k] }));
  const maxM = Math.max(0.3, ...terms.map((t) => Math.hypot(t.x, t.y)));
  const arrow = (dx: number, dy: number, color: string, width: number) => {
    const ex = cx + dx, ey = cy + dy, a = Math.atan2(dy, dx);
    ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = width;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - 6 * Math.cos(a - 0.45), ey - 6 * Math.sin(a - 0.45));
    ctx.lineTo(ex - 6 * Math.cos(a + 0.45), ey - 6 * Math.sin(a + 0.45));
    ctx.fill();
  };
  for (const t of terms) if (Math.hypot(t.x, t.y) > 1e-3) arrow((t.x / maxM) * R, (t.y / maxM) * R, TERM_COLORS[t.n] || '#fff', 2.5);
  arrow(d.dir[0] * R * 1.1, d.dir[1] * R * 1.1, '#ffffff', 1.5);
  ctx.font = '10px ui-sans-serif, system-ui, sans-serif'; ctx.fillStyle = '#56608a'; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
  ctx.fillText('ARROWS × GAINS', cx, cy + R + 13);
  return 2 * R + 16;
}

function drawField(d: BrainField, w: number, h: number): void {
  const cx = 95, cy = h / 2, R = Math.min(80, h / 2 - 14);
  ctx.strokeStyle = 'rgba(120,150,220,0.25)';
  ctx.lineWidth = 1;
  for (const r of [R, R / 2]) { ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke(); }
  ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();
  const terms = d.terms.map(([n, x, y, wt]) => ({ n, x: x * wt, y: y * wt, m: Math.hypot(x, y) * wt }));
  const maxM = Math.max(1, ...terms.map((t) => t.m));
  const arrow = (dx: number, dy: number, color: string, width: number) => {
    const ex = cx + dx, ey = cy + dy, a = Math.atan2(dy, dx);
    ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = width;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(ex, ey);
    ctx.lineTo(ex - 8 * Math.cos(a - 0.4), ey - 8 * Math.sin(a - 0.4));
    ctx.lineTo(ex - 8 * Math.cos(a + 0.4), ey - 8 * Math.sin(a + 0.4));
    ctx.fill();
  };
  for (const t of terms) if (t.m > 1e-3) arrow((t.x / maxM) * R, (t.y / maxM) * R, TERM_COLORS[t.n] || '#fff', 2.5);
  arrow(d.dir[0] * R * 1.08, d.dir[1] * R * 1.08, '#ffffff', 1.5);
  // Bars to the right of the dial; the label column is as wide as the longest
  // label, so labels never run into the dial or each other.
  ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  const labelW = Math.max(...terms.map((t) => ctx.measureText(t.n).width));
  const bx = Math.max(200, cx + R + 14 + labelW + 6), bw = Math.max(40, w - bx - 40);
  terms.forEach((t, i) => {
    const y = 20 + i * 22;
    ctx.fillStyle = '#aab6dc'; ctx.textAlign = 'right';
    ctx.fillText(t.n, bx - 6, y);
    addTip(panelTips, ctx, t.n, bx - 6, y);
    ctx.fillStyle = 'rgba(255,255,255,0.06)'; ctx.fillRect(bx, y - 6, bw, 12);
    ctx.fillStyle = TERM_COLORS[t.n] || '#fff';
    ctx.fillRect(bx, y - 6, (bw * t.m) / maxM, 12);
    ctx.fillStyle = '#dfe7ff'; ctx.textAlign = 'left';
    ctx.fillText(t.m.toFixed(2), bx + bw + 6, y);
  });
  // Status line under the bars, starting at the bars' left edge; the second
  // item follows the first (measured) and wraps to a new line if it won't fit.
  let y = 20 + terms.length * 22 + 6;
  ctx.textAlign = 'left';
  ctx.fillStyle = d.threatened ? '#ff5e7a' : '#8592b8';
  const th = d.threatened ? '● threatened' : '○ safe';
  ctx.fillText(th, bx, y);
  addTip(panelTips, ctx, th, bx, y);
  ctx.fillStyle = d.split ? '#ffd24f' : '#8592b8';
  const st = d.split ? '● split attack!' : `walls in view ${d.walls}/4`;
  let sx = bx + ctx.measureText(th).width + 14;
  if (sx + ctx.measureText(st).width > w - 4) { sx = bx; y += 16; }
  ctx.fillText(st, sx, y);
  addTip(panelTips, ctx, st, sx, y, d.split ? explain('split attack!') : '**walls in view**: map edges on this bot\'s screen right now (of 4)');
}

// food = pale blue (pellets are pastel), threat = red, prey = yellow, obstacle = virus green
const CHANNEL_RGB: RGB[] = [[150, 200, 255], [255, 84, 104], [255, 210, 79], [85, 227, 122]];

/**
 * The radar drawn in the world around the followed cell: 4 thin bands
 * (food, threat, prey, obstacle — inner to outer) of 8 wedges each, lit by
 * how strongly the bot senses that thing in that direction, plus a tick
 * showing where the net decided to go.
 */
export function drawRadarRing(c: CanvasRenderingContext2D, cx: number, cy: number, r0: number, band: number, d: BrainRadar): void {
  const S = d.sectors, C = d.channels.length;
  const da = (Math.PI * 2) / S;
  const gap = Math.min(0.03, 2 / r0);
  c.save();
  // Dark translucent backdrop so the ring reads on any background.
  const rOut = r0 + C * band;
  c.fillStyle = 'rgba(8,12,26,0.62)';
  c.beginPath();
  c.arc(cx, cy, rOut + 3, 0, Math.PI * 2);
  c.arc(cx, cy, r0 - 3, 0, Math.PI * 2, true);
  c.fill();
  c.strokeStyle = 'rgba(120,150,220,0.35)'; c.lineWidth = 1;
  c.beginPath(); c.arc(cx, cy, rOut + 3, 0, Math.PI * 2); c.stroke();
  for (let ch = 0; ch < C; ch++) {
    const ri = r0 + ch * band, ro = ri + band - 1.5;
    for (let s = 0; s < S; s++) {
      const v = Math.min(1, Math.max(0, d.x[ch * S + s]));
      const a0 = s * da - da / 2 + gap, a1 = a0 + da - 2 * gap;
      c.beginPath();
      c.arc(cx, cy, ro, a0, a1);
      c.arc(cx, cy, ri, a1, a0, true);
      c.closePath();
      // Food is relative to the richest direction, so it is shown linearly to
      // keep the differences; the rest get sqrt so faint signals still show.
      c.fillStyle = rgba(CHANNEL_RGB[ch], 0.06 + 0.9 * (ch === 0 ? v : Math.sqrt(v)));
      c.fill();
    }
  }
  const [mx, my] = d.dir ?? [0, 0], ml = Math.hypot(mx, my);
  if (ml > 1e-3) {
    const ux = mx / ml, uy = my / ml, re = r0 + C * band;
    c.strokeStyle = 'rgba(255,255,255,0.9)';
    c.lineWidth = Math.max(2, band * 0.3);
    c.lineCap = 'round';
    c.beginPath();
    c.moveTo(cx + ux * (r0 - band * 0.4), cy + uy * (r0 - band * 0.4));
    c.lineTo(cx + ux * (re + band * 1.2), cy + uy * (re + band * 1.2));
    c.stroke();
  }
  c.restore();
}

/** Arrow starting at (x, y) along unit vector (ux, uy). */
export function cellArrow(c: CanvasRenderingContext2D, x: number, y: number, ux: number, uy: number, len: number, color: string, width: number, head: number): void {
  const ex = x + ux * len, ey = y + uy * len;
  c.strokeStyle = c.fillStyle = color;
  c.lineWidth = width;
  c.beginPath(); c.moveTo(x, y); c.lineTo(ex - ux * head * 0.6, ey - uy * head * 0.6); c.stroke();
  c.beginPath(); c.moveTo(ex, ey);
  c.lineTo(ex - head * ux + head * 0.55 * uy, ey - head * uy - head * 0.55 * ux);
  c.lineTo(ex - head * ux - head * 0.55 * uy, ey - head * uy + head * 0.55 * ux);
  c.closePath(); c.fill();
}

/** Small outlined caption under the overlay. */
function caption(c: CanvasRenderingContext2D, text: string, x: number, y: number, color: string, dpr: number): void {
  c.font = `600 ${11 * dpr}px ui-sans-serif, system-ui, sans-serif`;
  c.textAlign = 'center'; c.textBaseline = 'middle';
  c.lineWidth = 3 * dpr; c.strokeStyle = 'rgba(0,0,0,0.75)'; c.strokeText(text, x, y);
  c.fillStyle = color; c.fillText(text, x, y);
  addTip(worldTips, c, text, x, y);
}

type Pursuit = Extract<Brain, { type: 'pursuit' }>;

function raceLabel(d: Pursuit): string {
  if (d.split) return 'Safe landing';
  if (d.lead >= 99) return 'No threat on route';
  return `${Math.abs(d.lead).toFixed(2)} s ${d.lead < 0 ? 'behind' : 'ahead'}`;
}

function drawPursuit(d: Pursuit, w: number, h: number): void {
  const r = Math.min(48, h / 2 - 4, w / 5);
  if (r <= 0) return;
  ctx.save();
  ctx.translate(r + 5, h / 2);
  const peak = Math.max(...d.food, 0.001);
  ctx.lineWidth = 5;
  ctx.lineCap = 'round';
  for (const [i, score] of d.food.entries()) {
    ctx.save();
    ctx.rotate(i * 2 * Math.PI / d.food.length);
    for (const track of [true, false]) {
      if (!track && !score) continue;
      ctx.strokeStyle = track ? '#283654' : '#56cadd';
      ctx.beginPath();
      ctx.moveTo(r * 0.43, 0);
      ctx.lineTo(r * (0.43 + 0.5 * (track ? 1 : score / peak)), 0);
      ctx.stroke();
    }
    ctx.restore();
  }
  ctx.shadowColor = '#070a14';
  ctx.shadowBlur = 4;
  cellArrow(ctx, 0, 0, ...d.dir, r, '#fff', 3, 10);
  ctx.shadowBlur = 0;
  ctx.textAlign = 'left';
  ctx.fillStyle = '#dfe7ff';
  ctx.font = '600 15px system-ui';
  const actions = { food: peak > 0.001 ? 'Foraging' : 'Exploring', prey: 'Chasing prey', virus: 'Targeting a virus', split: 'Split attack' };
  const x = r + 22;
  ctx.fillText(actions[d.target], x, -17);
  ctx.font = '13px system-ui';
  ctx.fillStyle = d.lead < 0 ? '#ff8095' : '#b5c3e3';
  ctx.fillText(raceLabel(d), x, 5);
  ctx.fillStyle = '#56cadd';
  ctx.font = '12px system-ui';
  ctx.fillText(d.split ? 'Aiming at prey' : 'Food by direction', x, 32);
  ctx.restore();
}

/**
 * The followed bot's mind, drawn on its cell in the world (r0 = just outside
 * all its pieces): field bots show each weighted pull as an arrow, the tiny
 * net shows its sensed directions plus where it decided to go, the radar net
 * shows its 8-direction senses as a ring. White arrow = final decision.
 */
export function drawBrainOnCell(c: CanvasRenderingContext2D, cx: number, cy: number, r0: number, d: Brain, dpr: number): void {
  c.save();
  c.lineCap = 'round';
  const L = Math.min(30 * dpr + r0 * 0.5, 160 * dpr);
  const pulls = (list: { n: string; x: number; y: number }[], dir: [number, number]) => {
    const maxM = Math.max(1e-6, ...list.map((t) => Math.hypot(t.x, t.y)));
    c.font = `600 ${10 * dpr}px ui-sans-serif, system-ui, sans-serif`;
    for (const t of list) {
      const m = Math.hypot(t.x, t.y);
      if (m / maxM < 0.04) continue;
      const ux = t.x / m, uy = t.y / m, len = L * (m / maxM);
      const col = TERM_COLORS[t.n] || '#fff';
      cellArrow(c, cx + ux * r0, cy + uy * r0, ux, uy, len, col, 3 * dpr, 7 * dpr);
      if (len > 18 * dpr) caption(c, t.n, cx + ux * (r0 + len + 12 * dpr), cy + uy * (r0 + len + 12 * dpr), col, dpr);
    }
    const dl = Math.hypot(dir[0], dir[1]);
    if (dl > 1e-4) {
      const ux = dir[0] / dl, uy = dir[1] / dl;
      cellArrow(c, cx + ux * (r0 * 0.3), cy + uy * (r0 * 0.3), ux, uy, r0 * 0.7 + L * 1.15, 'rgba(255,255,255,0.95)', 2 * dpr, 9 * dpr);
    }
  };
  if (d.type === 'radar') {
    drawRadarRing(c, cx, cy, r0, 8 * dpr, d);
    const re = r0 + 4 * 8 * dpr;
    worldTips.push({ x: cx - re, y: cy - re, w: 2 * re, h: r0 * 0.4, text: `${explain('radar view')}\n${explain('decision')}` });
    const g = d.x.slice(d.sectors * d.channels.length);
    caption(c, `merge ${(g[2] ?? 1).toFixed(2)} · split ${d.y[0] > 0 ? 'yes' : 'no'}`, cx, cy + r0 + 4 * 8 * dpr + 14 * dpr, '#dfe7ff', dpr);
  } else if (d.type === 'pursuit') {
    pulls([], d.dir);
    caption(c, d.split ? 'Split attack' : raceLabel(d), cx, cy + r0 + 14 * dpr, d.lead < 0 ? '#ff8095' : '#56cadd', dpr);
  } else if (d.type === 'field') {
    pulls(d.terms.map(([n, x, y, w]) => ({ n, x: x * w, y: y * w })), d.dir);
    const state = d.split ? 'split attack!' : d.threatened ? 'threatened' : 'safe';
    caption(c, state, cx, cy + r0 + 14 * dpr, d.split ? '#ffd24f' : d.threatened ? '#ff6b81' : '#9fb0d8', dpr);
  } else {
    // Neural: each of its five arrows times the gain the net gives it now
    // (as in the panel's compass), and the direction they add up to.
    pulls(d.arrowNames.map((n, k) => ({ n, x: d.arrows[2 * k] * d.y[k], y: d.arrows[2 * k + 1] * d.y[k] })), d.dir);
    const mi = d.inputs.indexOf('merge ready');
    const si = d.outputs.indexOf('split');
    caption(c, `merge ${mi >= 0 ? d.x[mi].toFixed(2) : '–'} · split ${si >= 0 && d.y[si] > 0 ? 'wants' : 'no'}`, cx, cy + r0 + 14 * dpr, '#dfe7ff', dpr);
  }
  c.restore();
}
