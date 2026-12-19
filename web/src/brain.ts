import type { Brain, BrainField, BrainNet, BrainRadar } from './types';
import { addTip, explain, showTip, tipAt, type TipBox } from './tips';

/** Hover boxes for the brain panel (CSS px) and for the in-world overlay (device px). */
const panelTips: TipBox[] = [];
export const worldTips: TipBox[] = [];

// Live view of the followed bot's decision making.
//  - field bots: each steering term as a weighted arrow, plus the resulting direction
//  - neural bots: the whole 10-6-3 network, edges colored by weight and lit by signal flow

type RGB = [number, number, number];
const POS: RGB = [110, 231, 255]; // cyan  = positive
const NEG: RGB = [255, 122, 89]; // orange = negative
const TERM_COLORS: Record<string, string> = { food: '#96c8ff', prey: '#ffd24f', danger: '#ff5e7a', memory: '#ff9fb0', virus: '#55e37a', wall: '#8f7bff', hide: '#4fd1ff' };

function esc(t: string): string { return t.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;'); }
function rgba(c: RGB, a: number): string { return `rgba(${c[0]},${c[1]},${c[2]},${a})`; }
function signed(v: number, a = 1): string { return rgba(v >= 0 ? POS : NEG, a); }

let canvas: HTMLCanvasElement | null = null;
let ctx: CanvasRenderingContext2D;
let last = '';

export function drawBrain(panel: HTMLElement, getData: () => Brain | null): void {
  const d = getData();
  if (!d) { panel.classList.add('hidden'); last = ''; return; }
  panel.classList.remove('hidden');
  if (!canvas) {
    canvas = panel.querySelector('canvas')!;
    ctx = canvas.getContext('2d')!;
    const cv = canvas;
    cv.addEventListener('mousemove', (e) => {
      const r = cv.getBoundingClientRect();
      const t = tipAt(panelTips, e.clientX - r.left, e.clientY - r.top);
      showTip(t, e.clientX, e.clientY);
      cv.style.cursor = t ? 'help' : '';
    });
    cv.addEventListener('mouseleave', () => showTip(undefined, 0, 0));
  }
  panelTips.length = 0;
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const title = panel.querySelector<HTMLElement>('.btitle')!;
  if (d.type === 'radar') {
    if (last !== 'radar') title.innerHTML = `<span class="tt" data-tip="${esc(explain('radar')! + '\n\n**Left:** what it senses now\n**Middle:** its 8 hidden neurons\n**Right:** its outputs\nHover any label for details.')}">Radar net</span>`;
    drawRadar(d, w, h);
  } else if (d.type === 'net') {
    if (last !== 'net') title.innerHTML = `<span class="tt" data-tip="${esc(explain('neural')! + '\n\nLines = weights: {+} cyan · {-} orange\nBrightness = signal flowing now\nHover any label for details.')}">Neural net</span>`;
    drawNet(d, w, h);
  } else {
    if (last !== 'field') title.innerHTML = `<span class="tt" data-tip="${esc(explain('field')! + '\n\n**Bars:** strength of each pull right now\n**White arrow:** the resulting direction\nHover any label for details.')}">Steering field</span>`;
    drawField(d, w, h);
  }
  last = d.type;
}

const DIRS = ['right', 'down-right', 'down', 'down-left', 'left', 'up-left', 'up', 'up-right'];

const sign = (w: number) => (w >= 0 ? '{+}' : '{-}');

/** Hover text for one hidden neuron: what it listens to most (pre-formatted
 * lines, strongest first), and which outputs it drives. */
function neuronTip(j: number, act: number, bias: number, listens: string[], outs: { label: string; w: number }[]): string {
  if (!listens.length || !outs.some((o) => Math.abs(o.w) > 0.01)) {
    return `**Unused neuron ${j + 1}**\nIts weights are all 0, so it does nothing yet.\nThe hand-made starting weights only use a few neurons; training (the **Training lab**) can recruit the rest.`;
  }
  const drives = outs.filter((o) => Math.abs(o.w) > 0.05).map((o) => `${sign(o.w)} ${o.label} ${Math.abs(o.w).toFixed(1)}`).join(' · ');
  return [
    `**Hidden neuron ${j + 1}** · active ${act.toFixed(2)}`,
    '',
    '**Gets more active with:**',
    ...listens.slice(0, 6),
    ...(Math.abs(bias) > 0.05 ? [`(bias ${bias.toFixed(1)})`] : []),
    '',
    `**Drives:** ${drives || '—'}`,
    '{+} = raises it · {-} = lowers it',
  ].join('\n');
}

/** Strongest single weights as tooltip lines. */
function topWeights(ins: { label: string; w: number }[]): string[] {
  return ins.filter((i) => Math.abs(i.w) > 0.05).sort((a, b) => Math.abs(b.w) - Math.abs(a.w)).map((i) => `${sign(i.w)} ${i.label} ${Math.abs(i.w).toFixed(1)}`);
}

function drawNet(d: BrainNet, w: number, h: number): void {
  const { ni, nh, no, g, x, h: hid, y } = d;
  const colX = [128, w / 2 + 40, w - 74];
  const ys = (n: number, top = 14, bot = h - 14): number[] => Array.from({ length: n }, (_, i) => top + ((bot - top) * (i + 0.5)) / n);
  const yi = ys(ni), yh = ys(nh, 30, h - 30), yo = ys(no, 50, h - 50);
  const b1 = nh * ni, w2 = b1 + nh, b2 = w2 + no * nh;
  const edge = (x0: number, y0: number, x1: number, y1: number, weight: number, signal: number) => {
    const s = Math.min(1, Math.abs(signal));
    ctx.strokeStyle = signed(weight, 0.12 + 0.75 * s);
    ctx.lineWidth = 0.4 + Math.min(3.2, Math.abs(weight) * 0.9);
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  };
  for (let j = 0; j < nh; j++) for (let i = 0; i < ni; i++) {
    const wt = g[j * ni + i];
    if (Math.abs(wt) > 0.02) edge(colX[0], yi[i], colX[1], yh[j], wt, wt * x[i]);
  }
  for (let k = 0; k < no; k++) for (let j = 0; j < nh; j++) {
    const wt = g[w2 + k * nh + j];
    if (Math.abs(wt) > 0.02) edge(colX[1], yh[j], colX[2], yo[k], wt, wt * hid[j]);
  }
  const node = (cx: number, cy: number, v: number, bias?: number) => {
    ctx.beginPath(); ctx.arc(cx, cy, 7, 0, Math.PI * 2);
    ctx.fillStyle = signed(v, 0.15 + 0.85 * Math.min(1, Math.abs(v)));
    ctx.fill();
    ctx.lineWidth = bias === undefined ? 1 : 1 + Math.min(3, Math.abs(bias));
    ctx.strokeStyle = bias === undefined ? 'rgba(255,255,255,0.35)' : signed(bias, 0.8);
    ctx.stroke();
  };
  ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  const isPair = (names: string[], i: number) => names[i]?.endsWith(' x') && names[i + 1]?.endsWith(' y');
  for (let i = 0; i < ni; i++) {
    node(colX[0], yi[i], x[i]);
    if (isPair(d.inputs, i)) {
      // x/y inputs: one label and one direction arrow for the pair.
      node(colX[0], yi[i + 1], x[i + 1]);
      const name = d.inputs[i].slice(0, -2), my = (yi[i] + yi[i + 1]) / 2;
      ctx.textAlign = 'left'; ctx.fillStyle = '#aab6dc';
      ctx.fillText(name, 2, my);
      addTip(panelTips, ctx, name, 2, my, `${explain(name)}\n\nArrow = direction · length = strength`);
      compass(colX[0] - 30, my, Math.min(12, (yi[i + 1] - yi[i]) * 0.95), x[i], x[i + 1], TERM_COLORS[name] ?? '#dfe7ff', name);
      // bracket joining the two nodes
      ctx.strokeStyle = 'rgba(170,182,220,0.35)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(colX[0] - 11, yi[i]); ctx.lineTo(colX[0] - 14, yi[i]); ctx.lineTo(colX[0] - 14, yi[i + 1]); ctx.lineTo(colX[0] - 11, yi[i + 1]); ctx.stroke();
      i++;
      continue;
    }
    ctx.textAlign = 'left'; ctx.fillStyle = '#aab6dc';
    ctx.fillText(d.inputs[i], 2, yi[i]);
    addTip(panelTips, ctx, d.inputs[i], 2, yi[i]);
    ctx.textAlign = 'right'; ctx.fillStyle = Math.abs(x[i]) < 0.005 ? '#56608a' : signed(x[i], 0.95);
    ctx.fillText(x[i].toFixed(2), colX[0] - 12, yi[i]);
  }
  for (let j = 0; j < nh; j++) {
    const ins = d.inputs.map((n, i) => {
      const m = n.match(/^(.*) ([xy])$/);
      const label = m ? `{${m[1]}} ${m[2] === 'x' ? '→ right' : '↓ down'}` : `**${n}**`;
      return { label, w: g[j * ni + i] };
    });
    const outs = d.outputs.map((n, k) => ({ label: `**${n}**`, w: g[w2 + k * nh + j] }));
    const tip = neuronTip(j, hid[j], g[b1 + j], topWeights(ins), outs);
    if (tip.startsWith('**Unused')) {
      ctx.setLineDash([2, 3]); ctx.strokeStyle = 'rgba(170,182,220,0.3)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(colX[1], yh[j], 5, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    } else {
      node(colX[1], yh[j], hid[j], g[b1 + j]);
    }
    panelTips.push({ x: colX[1] - 9, y: yh[j] - 9, w: 18, h: 18, text: tip });
  }
  for (let k = 0; k < no; k++) {
    node(colX[2], yo[k], y[k], g[b2 + k]);
    if (isPair(d.outputs, k)) {
      node(colX[2], yo[k + 1], y[k + 1], g[b2 + k + 1]);
      const my = (yo[k] + yo[k + 1]) / 2;
      ctx.textAlign = 'left'; ctx.fillStyle = '#dfe7ff';
      ctx.fillText('move', colX[2] + 12, my - 22);
      addTip(panelTips, ctx, 'move', colX[2] + 12, my - 22, '**move** · output\nWhere the net wants to go.\nArrow = direction (x and y outputs together).');
      compass(colX[2] + 36, my + 4, 18, y[k], y[k + 1], '#ffffff', 'move');
      k++;
      continue;
    }
    ctx.textAlign = 'left'; ctx.fillStyle = '#dfe7ff';
    ctx.fillText(d.outputs[k], colX[2] + 12, yo[k] - 6);
    addTip(panelTips, ctx, d.outputs[k], colX[2] + 12, yo[k] - 6);
    ctx.fillStyle = signed(y[k], 0.95);
    ctx.fillText(y[k].toFixed(2), colX[2] + 12, yo[k] + 7);
  }
}

/** Small dial: faint ring + arrow for an (x, y) vector of length up to ~1. */
function compass(cx: number, cy: number, R: number, vx: number, vy: number, color: string, name: string): void {
  ctx.strokeStyle = 'rgba(170,182,220,0.25)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();
  const m = Math.hypot(vx, vy);
  if (m < 0.02) {
    ctx.fillStyle = 'rgba(170,182,220,0.4)';
    ctx.beginPath(); ctx.arc(cx, cy, 1.5, 0, Math.PI * 2); ctx.fill();
  } else {
    const len = Math.min(1, m) * R;
    cellArrow(ctx, cx, cy, vx / m, vy / m, Math.max(len, 4), color, 2, Math.min(6, Math.max(3, len * 0.45)));
  }
  panelTips.push({ x: cx - R, y: cy - R, w: 2 * R, h: 2 * R, text: `${explain(name) ?? `**${name}**`}\n\nArrow = direction · length = strength\nx ${vx.toFixed(2)} · y ${vy.toFixed(2)}` });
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
  ctx.fillStyle = d.split || d.shot != null ? '#ffd24f' : '#8592b8';
  const st = d.split ? '● split attack!' : d.shot != null ? `● virus shot · ${d.shot} to go` : `walls ${d.walls}/4 · memory ${d.remembered}`;
  let sx = bx + ctx.measureText(th).width + 14;
  if (sx + ctx.measureText(st).width > w - 4) { sx = bx; y += 16; }
  ctx.fillText(st, sx, y);
  addTip(panelTips, ctx, st, sx, y, d.split ? explain('split attack!') : d.shot != null ? explain('virus shot') : '**walls**: map edges this bot has seen (of 4)\n**memory**: cells it remembers that are now off screen');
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
      c.fillStyle = rgba(CHANNEL_RGB[ch], 0.08 + 0.85 * Math.sqrt(v));
      c.fill();
    }
  }
  const mx = d.y[0], my = d.y[1], ml = Math.hypot(mx, my);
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

/** One polar glyph: rings = channels (inner to outer), wedges = directions. */
function radarGlyph(cx: number, cy: number, R: number, sectors: number, value: (sector: number, channel: number) => number, color: (v: number, channel: number) => string): void {
  const rings = CHANNEL_RGB.length;
  const r0 = R * 0.22;
  const step = (R - r0) / rings;
  const da = (Math.PI * 2) / sectors;
  for (let c = 0; c < rings; c++) {
    for (let s = 0; s < sectors; s++) {
      const a0 = s * da - da / 2, a1 = a0 + da;
      ctx.beginPath();
      ctx.arc(cx, cy, r0 + step * (c + 1) - 0.6, a0 + 0.02, a1 - 0.02);
      ctx.arc(cx, cy, r0 + step * c + 0.6, a1 - 0.02, a0 + 0.02, true);
      ctx.closePath();
      ctx.fillStyle = color(value(s, c), c);
      ctx.fill();
    }
  }
}

function drawRadar(d: BrainRadar, w: number, h: number): void {
  const { sectors: S, ni, nh, no, g, x, h: hid, y } = d;
  const C = d.channels.length;
  // Left: what the bot senses right now.
  const R = Math.min(68, h / 2 - 42), cx = R + 6, cy = R + 6;
  ctx.strokeStyle = 'rgba(120,150,220,0.25)';
  ctx.beginPath(); ctx.arc(cx, cy, R + 1, 0, Math.PI * 2); ctx.stroke();
  radarGlyph(cx, cy, R, S, (s, c) => x[c * S + s], (v, c) => rgba(CHANNEL_RGB[c], 0.07 + 0.93 * Math.min(1, Math.max(0, v))));
  ctx.fillStyle = '#fff';
  ctx.beginPath(); ctx.arc(cx, cy, 3, 0, Math.PI * 2); ctx.fill();
  panelTips.push({ x: cx - R, y: cy - R, w: 2 * R, h: 2 * R, text: `${explain('radar view')}\n${explain('decision')}` });
  // Movement output as an arrow on the radar.
  const mx = y[0], my = y[1], ml = Math.hypot(mx, my) || 1;
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + (mx / ml) * R * 1.05, cy + (my / ml) * R * 1.05); ctx.stroke();
  // Channel key + globals.
  ctx.font = '10px ui-sans-serif, system-ui, sans-serif';
  ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
  let ky = 2 * R + 22;
  let kx = 6;
  d.channels.forEach((name, c) => {
    ctx.fillStyle = rgba(CHANNEL_RGB[c], 1);
    ctx.fillRect(kx, ky - 4, 8, 8);
    ctx.fillStyle = '#aab6dc';
    ctx.fillText(name, kx + 11, ky);
    addTip(panelTips, ctx, name, kx + 11, ky, explain(name));
    kx += 11 + ctx.measureText(name).width + 9;
  });
  ky += 15;
  d.globals.forEach((name, k) => {
    const v = x[C * S + k];
    const gx = 6 + (k % 2) * 80, gy = ky + Math.floor(k / 2) * 26;
    ctx.fillStyle = '#aab6dc'; ctx.fillText(name, gx, gy);
    addTip(panelTips, ctx, name, gx, gy);
    ctx.fillStyle = signed(v, 0.95); ctx.fillText(v.toFixed(2), gx, gy + 12);
  });

  // Middle: each hidden unit drawn as its receptive field (input weights per
  // direction/channel; cyan = excites, orange = inhibits), outlined by its activation.
  const hx0 = 2 * R + 40, cols = 2, rows = Math.ceil(nh / cols);
  const gr = Math.min(22, (h - 10) / rows / 2 - 3);
  const hxStep = gr * 2 + 10;
  const pos: [number, number][] = [];
  for (let j = 0; j < nh; j++) {
    const px = hx0 + gr + (j % cols) * hxStep, py = 6 + gr + Math.floor(j / cols) * ((h - 12) / rows);
    pos.push([px, py]);
  }
  const w2 = nh * ni + nh;
  const outNames = d.outputs ?? ['move x', 'move y', 'split', 'eject'].slice(0, no);
  const ox = w - 64, oys = outNames.map((_, k) => (h * (k + 1)) / (outNames.length + 1));
  for (let k = 0; k < no; k++) for (let j = 0; j < nh; j++) {
    const wt = g[w2 + k * nh + j];
    if (Math.abs(wt) < 0.05) continue;
    const s = Math.min(1, Math.abs(wt * hid[j]));
    ctx.strokeStyle = signed(wt, 0.1 + 0.8 * s);
    ctx.lineWidth = 0.5 + Math.min(3, Math.abs(wt));
    ctx.beginPath(); ctx.moveTo(pos[j][0] + gr, pos[j][1]); ctx.lineTo(ox, oys[k]); ctx.stroke();
  }
  for (let j = 0; j < nh; j++) {
    const [px, py] = pos[j];
    // Summarise each sense by direction: the weights' vector sum says where
    // that thing has to be to excite the neuron; their mean, "anywhere".
    const rows: { w: number; line: string }[] = [];
    for (let c = 0; c < C; c++) {
      let vx = 0, vy = 0, mean = 0;
      for (let s2 = 0; s2 < S; s2++) {
        const wt = g[j * ni + c * S + s2], a = (s2 * Math.PI * 2) / S;
        vx += wt * Math.cos(a); vy += wt * Math.sin(a); mean += wt / S;
      }
      const vm = Math.hypot(vx, vy) / (S / 2);
      if (vm > 0.1) {
        const k = ((Math.round(Math.atan2(vy, vx) / (Math.PI / 4)) % 8) + 8) % 8;
        rows.push({ w: vm, line: `{+} {${d.channels[c]}} to the **${DIRS[k]}** · {-} to the ${DIRS[(k + 4) % 8]}  ${vm.toFixed(1)}` });
      }
      if (Math.abs(mean) > 0.1) rows.push({ w: Math.abs(mean), line: `${sign(mean)} {${d.channels[c]}} anywhere ${Math.abs(mean).toFixed(1)}` });
    }
    d.globals.forEach((n, k) => {
      const wt = g[j * ni + C * S + k];
      if (Math.abs(wt) > 0.05) rows.push({ w: Math.abs(wt), line: `${sign(wt)} **${n}** ${Math.abs(wt).toFixed(1)}` });
    });
    rows.sort((a, b) => b.w - a.w);
    const outs = (d.outputs ?? ['move x', 'move y', 'split', 'eject'].slice(0, no)).map((n, k) => ({ label: `**${n}**`, w: g[w2 + k * nh + j] }));
    const tip = neuronTip(j, hid[j], g[nh * ni + j], rows.map((r) => r.line), outs);
    if (tip.startsWith('**Unused')) {
      ctx.setLineDash([3, 4]); ctx.strokeStyle = 'rgba(170,182,220,0.22)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(px, py, gr * 0.55, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(170,182,220,0.35)'; ctx.font = '9px ui-sans-serif, system-ui, sans-serif'; ctx.textAlign = 'center';
      ctx.fillText('unused', px, py);
    } else {
      radarGlyph(px, py, gr, S, (s, c) => g[j * ni + c * S + s], (v) => signed(v, Math.min(1, Math.abs(v) / 2.5)));
      ctx.strokeStyle = signed(hid[j], 0.25 + 0.75 * Math.min(1, Math.abs(hid[j])));
      ctx.lineWidth = 1 + 2 * Math.min(1, Math.abs(hid[j]));
      ctx.beginPath(); ctx.arc(px, py, gr + 2, 0, Math.PI * 2); ctx.stroke();
    }
    const legend = tip.startsWith('**Unused') ? '' : `\n\n${explain('hidden')!.split('\n').slice(1).join('\n')}`;
    panelTips.push({ x: px - gr, y: py - gr, w: 2 * gr, h: 2 * gr, text: tip + legend });
  }
  ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
  outNames.forEach((name, k) => {
    ctx.beginPath(); ctx.arc(ox, oys[k], 7, 0, Math.PI * 2);
    ctx.fillStyle = signed(y[k], 0.15 + 0.85 * Math.min(1, Math.abs(y[k]))); ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.35)'; ctx.lineWidth = 1; ctx.stroke();
    ctx.textAlign = 'left'; ctx.fillStyle = '#dfe7ff';
    ctx.fillText(name, ox + 11, oys[k] - 6);
    addTip(panelTips, ctx, name, ox + 11, oys[k] - 6);
    ctx.fillStyle = signed(y[k], 0.95);
    ctx.fillText(y[k].toFixed(2), ox + 11, oys[k] + 7);
  });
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
    caption(c, `merge ${(g[3] ?? 1).toFixed(2)} · split shot ${g[1] ? 'yes' : 'no'}`, cx, cy + r0 + 4 * 8 * dpr + 14 * dpr, '#dfe7ff', dpr);
  } else if (d.type === 'field') {
    pulls(d.terms.map(([n, x, y, w]) => ({ n, x: x * w, y: y * w })), d.dir);
    const state = d.split ? 'split attack!' : d.shot != null ? `virus shot · ${d.shot} to go` : d.threatened ? 'threatened' : 'safe';
    caption(c, state, cx, cy + r0 + 14 * dpr, d.split || d.shot != null ? '#ffd24f' : d.threatened ? '#ff6b81' : '#9fb0d8', dpr);
  } else {
    // Tiny net: inputs come as x/y pairs ("food x", "food y", ...).
    const list: { n: string; x: number; y: number }[] = [];
    for (let i = 0; i + 1 < d.inputs.length; i++) {
      const a = d.inputs[i], b = d.inputs[i + 1];
      if (a.endsWith(' x') && b.endsWith(' y')) list.push({ n: a.slice(0, -2), x: d.x[i], y: d.x[i + 1] });
    }
    pulls(list, [d.y[0], d.y[1]]);
    const mi = d.inputs.indexOf('merge ready');
    caption(c, `merge ${mi >= 0 ? d.x[mi].toFixed(2) : '–'} · split ${d.y[2] > 0 ? 'wants' : 'no'}${(d.y[3] ?? 0) > 0 ? ' · ejecting' : ''}`, cx, cy + r0 + 14 * dpr, '#dfe7ff', dpr);
  }
  c.restore();
}
