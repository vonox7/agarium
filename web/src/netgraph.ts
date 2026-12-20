// The nets (tiny neural, radar) drawn as one node-link graph, shared by the
// Training lab (weights / change since start) and the live brain panel
// (signal flowing now). Every connection is always drawn: thickness and
// brightness = strength, cyan = positive, orange = negative. Hovering a node
// keeps only what goes in and out of it (plus a fainter second hop); the info
// box lists those connections and, for outputs, what moves the output.
//
// Hover zones tile the whole canvas (nearest column, then nearest node), so
// moving from one node to the next never falls back to the full view.

export type NetKind = 'neural' | 'radar';
export type NetMode = 'weights' | 'change' | 'signal';

export interface NetView {
  kind: NetKind;
  g: number[];
  /** Genome to compare with in 'change' mode. */
  start?: number[];
  /** What `start` is, for the 'change' wording (default: the start). */
  startName?: string;
  mode: NetMode;
  /** Hidden units in use (1 = on); others are drawn as unused. Default: units with weights in and out. */
  active?: number[];
  /** Signal mode: the sensed inputs (neural: 16; radar: 8 x 4 channel-major + 3 globals). */
  x?: number[];
}

type RGB = [number, number, number];
const POS: RGB = [110, 231, 255];
const NEG: RGB = [255, 122, 89];
const GRP: Record<string, RGB> = {
  food: [150, 200, 255], threat: [255, 94, 122], danger: [255, 94, 122], prey: [255, 210, 79], obstacle: [85, 227, 122], virus: [85, 227, 122],
  wall: [143, 123, 255], globals: [170, 182, 220], other: [170, 182, 220], hidden: [223, 231, 255], out: [255, 255, 255],
};
const rgba = (c: RGB, a: number) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const signed = (v: number, a: number) => rgba(v >= 0 ? POS : NEG, a);
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const fmt = (v: number) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2);
const esc = (t: string) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;');

// ---- shapes (must match crates/bots/src/{neural,radar}.rs) -------------------

const CH = ['food', 'threat', 'prey', 'obstacle'];
const PL = ['ahead', 'beside', 'behind'];
const RADAR_F = CH.flatMap((c) => PL.map((p) => `${c} ${p}`)).concat(['size', 'cells', 'merge ready']);
// Neural: 17 facts that do not depend on which way the scene is turned -> 6 hidden ->
// 7 arrow gains (linear) + split. The bot steers along the sum of the arrows times their gains.
export const ARROWS = ['food', 'danger', 'prey', 'virus', 'wall', 'hide', 'sidestep'];
const NEURAL_IN = ['food strength', 'danger strength', 'prey strength', 'virus strength', 'wall strength',
  'danger·prey', 'danger·food', 'danger·wall', 'size', 'merge ready',
  'threat reach', 'threat size', 'danger raw', 'prey reach', 'prey size', 'cells', 'split shot'];
const NEURAL_GRP = ['food', 'danger', 'prey', 'virus', 'wall', 'danger', 'danger', 'danger', 'other', 'other',
  'danger', 'danger', 'danger', 'prey', 'prey', 'other', 'prey'];
const NEURAL_BLOCK = ['strength', 'strength', 'strength', 'strength', 'strength', 'align', 'align', 'align', 'self', 'self',
  'threat', 'threat', 'threat', 'prey', 'prey', 'cells', 'shot'];
const NEURAL_NOTE: Record<string, string> = {
  'food strength': 'How strong the pull to food is (the food arrow’s length).',
  'danger strength': 'How strong the push away from threats is.',
  'prey strength': 'How strong the pull to edible cells is.',
  'virus strength': 'How strong the push away from viruses is.',
  'wall strength': 'How strong the push away from map edges is.',
  'danger·prey': 'Do danger and prey arrows point the same way? +1 = same way (prey lies away from the threat), −1 = opposite.',
  'danger·food': 'Do danger and food arrows point the same way?',
  'danger·wall': 'Do danger and wall arrows point the same way? +1 = fleeing runs into the wall.',
  'threat reach': 'How close the nearest threat is to reaching one of my cells (its split jump, or its size): 1 = within reach.',
  'threat size': 'That threat’s mass compared with my biggest cell: 0 = same, 1 = 8× and more.',
  'danger raw': 'All dangers summed, before being squashed into an arrow.',
  'prey reach': 'How close the best prey is to my split jump: 1 = a split would reach it.',
  'prey size': 'That prey as a share of what a split half can eat.',
  cells: 'My cell count, as a share of the most allowed.',
  'split shot': '1 = a split now would land on the best prey (the hunter’s split check). A split always goes for that prey.',
};
/** Neural genome layout (crates/bots/src/neural.rs): W1 (6 x NI), b1, W2 (NO x 6), b2. */
const NI = NEURAL_IN.length, NO = ARROWS.length + 1, NB1 = 6 * NI, NW2 = NB1 + 6, NB2 = NW2 + NO * 6;
const OUTS = [...ARROWS.map((a) => `${a} gain`), 'split'];
/** Radar genome layout (crates/bots/src/radar.rs): W1 (6 x 15), b1, W2 (6), then the split unit: R_NA weights + bias. */
const R_HEAD = 6 * 15 + 6 + 6, R_NA = 6;
export const DIR_ARROWS = ['→', '↘', '↓', '↙', '←', '↖', '↑', '↗'];

interface Node { id: number; col: 0 | 1 | 2; label: string; group: string; block?: string; bias?: number; j?: number; note?: string }
interface Edge { a: number; b: number; gene: number }
interface Model { nodes: Node[]; edges: Edge[]; ins: number[]; hidden: number[]; outs: number[] }

function buildModel(kind: NetKind): Model {
  const nodes: Node[] = [], edges: Edge[] = [];
  const add = (o: Omit<Node, 'id'>) => { const n = { ...o, id: nodes.length } as Node; nodes.push(n); return n.id; };
  if (kind === 'radar') {
    const f = RADAR_F.map((n, i) => add({ col: 0, label: n, group: i < 12 ? CH[(i / 3) | 0] : 'globals', block: i < 12 ? CH[(i / 3) | 0] : 'globals' }));
    const mp = add({ col: 0, label: 'most prey', group: 'prey', block: 'heads', note: 'The strongest prey in any direction (split only).' });
    const mt = add({ col: 0, label: 'most threat', group: 'threat', block: 'heads', note: 'The strongest threat in any direction (split only).' });
    const ss = add({ col: 0, label: 'split shot', group: 'prey', block: 'heads', note: '1 = a split now would land on the best prey (split only). A split always goes for that prey.' });
    const h = [0, 1, 2, 3, 4, 5].map((j) => add({ col: 1, label: `h${j + 1}`, group: 'hidden', bias: 90 + j, j }));
    const sc = add({ col: 2, label: 'direction score', group: 'out', note: 'Computed for each of the 8 directions with the same weights; the bot steers along the softmax blend of the scores.' });
    const sp = add({ col: 2, label: 'split', group: 'out', bias: R_HEAD + R_NA, note: 'Above 0 = splits, at the best prey.' });
    for (let j = 0; j < 6; j++) for (let i = 0; i < 15; i++) edges.push({ a: f[i], b: h[j], gene: j * 15 + i });
    for (let j = 0; j < 6; j++) edges.push({ a: h[j], b: sc, gene: 96 + j });
    const hin = [f[12], f[13], f[14], mp, mt, ss];
    hin.forEach((a, i) => edges.push({ a, b: sp, gene: R_HEAD + i }));
    return { nodes, edges, ins: [...f, mp, mt, ss], hidden: h, outs: [sc, sp] };
  }
  const x = NEURAL_IN.map((n, i) => add({ col: 0, label: n, group: NEURAL_GRP[i], block: NEURAL_BLOCK[i], note: NEURAL_NOTE[n] }));
  const h = [0, 1, 2, 3, 4, 5].map((j) => add({ col: 1, label: `h${j + 1}`, group: 'hidden', bias: NB1 + j, j }));
  const y = OUTS.map((n, o) => add({ col: 2, label: n, group: 'out', bias: NB2 + o, note: o < ARROWS.length ? `How much the ${ARROWS[o]} arrow counts right now (its ring: the base gain). The bot steers along the sum of the arrows times their gains.` : 'Above 0 = splits, at the best prey.' }));
  for (let j = 0; j < 6; j++) for (let i = 0; i < NI; i++) edges.push({ a: x[i], b: h[j], gene: j * NI + i });
  for (let o = 0; o < NO; o++) for (let j = 0; j < 6; j++) edges.push({ a: h[j], b: y[o], gene: NW2 + o * 6 + j });
  return { nodes, edges, ins: x, hidden: h, outs: y };
}
const MODELS: Record<NetKind, Model> = { radar: buildModel('radar'), neural: buildModel('neural') };

// ---- forward passes -------------------------------------------------------------

function radarFeatures(x: number[], s: number): number[] {
  const f = new Array<number>(15);
  for (let c = 0; c < 4; c++) {
    f[c * 3] = x[c * 8 + s];
    f[c * 3 + 1] = x[c * 8 + ((s + 1) % 8)] + x[c * 8 + ((s + 7) % 8)];
    f[c * 3 + 2] = x[c * 8 + ((s + 4) % 8)];
  }
  f[12] = x[32]; f[13] = x[33]; f[14] = x[34];
  return f;
}
const radarHidden = (g: number[], f: number[] | null) => [0, 1, 2, 3, 4, 5].map((j) => {
  let a = g[90 + j];
  if (f) for (let i = 0; i < 15; i++) a += g[j * 15 + i] * f[i];
  return Math.tanh(a);
});
const headY = (g: number[], k: number, a: number[] | null) => {
  let v = g[R_HEAD + k * (R_NA + 1) + R_NA];
  if (a) for (let i = 0; i < R_NA; i++) v += g[R_HEAD + k * (R_NA + 1) + i] * a[i];
  return Math.tanh(v);
};
interface RadarRun { F: number[][]; H: number[][]; score: number[]; p: number[]; a: number[]; y: number[]; best: number }
function radarRun(g: number[], x: number[]): RadarRun {
  const F: number[][] = [], H: number[][] = [], score: number[] = [];
  for (let s = 0; s < 8; s++) {
    const f = radarFeatures(x, s), h = radarHidden(g, f);
    F.push(f); H.push(h); score.push(h.reduce((t, v, j) => t + g[96 + j] * v, 0));
  }
  const mx = Math.max(...score), e = score.map((v) => Math.exp(v - mx)), sum = e.reduce((a, b) => a + b, 0), p = e.map((v) => v / sum);
  const most = (c: number) => Math.max(0, ...[0, 1, 2, 3, 4, 5, 6, 7].map((s) => x[c * 8 + s]));
  // x[35]: "split shot", sent after the sensed values.
  const a = [x[32], x[33], x[34], most(2), most(1), x[35] ?? 0];
  return { F, H, score, p, a, y: [headY(g, 0, a)], best: p.indexOf(Math.max(...p)) };
}
const neuralHidden = (g: number[], x: number[] | null) => [0, 1, 2, 3, 4, 5].map((j) => {
  let a = g[NB1 + j];
  if (x) for (let i = 0; i < NI; i++) a += g[j * NI + i] * x[i];
  return Math.tanh(a);
});
/** Gains are linear; split is tanh. */
const neuralOut = (g: number[], h: number[]) => OUTS.map((_, o) => {
  let a = g[NB2 + o];
  for (let j = 0; j < 6; j++) a += g[NW2 + o * 6 + j] * h[j];
  return o < ARROWS.length ? a : Math.tanh(a);
});

/** Slope of every output with respect to every input it reads, at the given
 * inputs (null = at rest, all inputs 0). */
function slopes(kind: NetKind, g: number[], x: number[] | null, dir: number): number[][] {
  if (kind === 'radar') {
    const f = x ? radarFeatures(x, dir) : null;
    const h = radarHidden(g, f);
    const sc = RADAR_F.map((_, i) => h.reduce((s, hj, j) => s + g[96 + j] * (1 - hj * hj) * g[j * 15 + i], 0));
    const a = x ? radarRun(g, x).a : null;
    const y = headY(g, 0, a);
    return [sc, Array.from({ length: R_NA }, (_, i) => (1 - y * y) * g[R_HEAD + i])];
  }
  const h = neuralHidden(g, x), y = neuralOut(g, h);
  return OUTS.map((_, o) => NEURAL_IN.map((_, i) => (o < ARROWS.length ? 1 : 1 - y[o] * y[o]) * h.reduce((s, hj, j) => s + g[NW2 + o * 6 + j] * (1 - hj * hj) * g[j * NI + i], 0)));
}

// ---- evaluation -----------------------------------------------------------------

interface Eval {
  view: NetView; M: Model;
  /** Per edge: weight, change, or weight x input. */
  ev: number[];
  /** Per node: bias (weights/change) or activation (signal). */
  nv: (number | null)[];
  scale: number;
  radar?: RadarRun;
  /** Radar: the direction whose features are shown (the net's pick). */
  dir: number;
}

function evaluate(view: NetView): Eval {
  const M = MODELS[view.kind], g = view.g, st = view.start ?? g;
  const act: (number | null)[] = new Array(M.nodes.length).fill(null);
  let radar: RadarRun | undefined, dir = 0;
  if (view.mode === 'signal' && view.x) {
    if (view.kind === 'radar') {
      radar = radarRun(g, view.x);
      dir = radar.best;
      M.ins.forEach((id, i) => act[id] = i < 15 ? radar!.F[dir][i] : radar!.a[i - 12]);
      M.hidden.forEach((id, j) => act[id] = radar!.H[dir][j]);
      act[M.outs[0]] = radar.score[dir]; act[M.outs[1]] = radar.y[0];
    } else {
      const h = neuralHidden(g, view.x), y = neuralOut(g, h);
      M.ins.forEach((id, i) => act[id] = view.x![i]);
      M.hidden.forEach((id, j) => act[id] = h[j]);
      M.outs.forEach((id, o) => act[id] = y[o]);
    }
  }
  const signal = view.mode === 'signal';
  const ev = M.edges.map((e) => view.mode === 'weights' ? g[e.gene] : view.mode === 'change' ? g[e.gene] - st[e.gene] : g[e.gene] * (act[e.a] ?? 0));
  const nv = M.nodes.map((n) => signal ? act[n.id] : n.bias == null ? null : view.mode === 'weights' ? g[n.bias] : g[n.bias] - st[n.bias]);
  const maxAbs = Math.max(0, ...ev.map(Math.abs));
  const scale = view.mode === 'weights' ? 4 : view.mode === 'change' ? Math.max(0.5, maxAbs) : Math.max(1.5, maxAbs);
  return { view, M, ev, nv, scale, radar, dir };
}

// ---- drawing --------------------------------------------------------------------

export interface NetLayout { pos: { x: number; y: number }[]; cols: number[]; byCol: number[][]; ev: Eval }

const bez = (p0: { x: number; y: number }, p1: { x: number; y: number }) => {
  const dx = (p1.x - p0.x) * 0.5;
  return [p0.x, p0.y, p0.x + dx, p0.y, p1.x - dx, p1.y, p1.x, p1.y];
};

/**
 * Draws the graph into (0, 0, w, h) of the context (CSS px) and returns the
 * layout for hit testing. `focus` = node id to bring to the front, or null.
 */
export function drawNetGraph(x: CanvasRenderingContext2D, w: number, h: number, view: NetView, focus: number | null, compact = false): NetLayout {
  const E = evaluate(view), { M } = E;
  const signal = view.mode === 'signal';
  const rings = signal && view.kind === 'radar' && !!E.radar;
  const font = compact ? 10 : 12, mono = compact ? 9.5 : 10.5;
  const sans = `${font}px ui-sans-serif, system-ui, sans-serif`, monoF = `${mono}px ui-monospace, "SF Mono", Menlo, monospace`;
  x.font = sans;
  // Columns: input labels left of column 0, output labels right of column 2.
  const labelW = Math.max(...M.ins.map((id) => x.measureText(M.nodes[id].label).width)) + (signal ? (compact ? 32 : 40) : 0);
  const xl = Math.min(w * 0.42, labelW + 18), xr = w - (compact ? 74 : 112), xm = (xl + xr) / 2;
  const top = compact ? 16 : 26, bot = compact ? 6 : 12;
  const pos: { x: number; y: number }[] = [];
  const c0 = M.ins.map((id) => M.nodes[id]);
  let u = 0; const us: number[] = [];
  c0.forEach((n, i) => { if (i > 0 && n.block !== c0[i - 1].block) u += 0.6; us.push(u); u += 1; });
  const slot = (h - top - bot) / u;
  c0.forEach((n, i) => pos[n.id] = { x: xl, y: top + (us[i] + 0.5) * slot });
  const [h0, h1] = view.kind === 'radar' ? [top + 10, top + (h - top - bot) * 0.68] : [top + 14, h - bot - 14];
  M.hidden.forEach((id, k) => pos[id] = { x: xm, y: h0 + ((h1 - h0) * (k + 0.5)) / M.hidden.length });
  if (view.kind === 'radar') {
    pos[M.outs[0]] = { x: xr, y: M.hidden.reduce((a, id) => a + pos[id].y, 0) / 6 };
    pos[M.outs[1]] = { x: xr, y: (pos[c0[12].id].y + pos[c0[14].id].y) / 2 + slot * 0.5 };
    pos[M.outs[2]] = { x: xr, y: pos[c0[16].id].y };
  } else {
    const span = h - top - bot - (compact ? 30 : 60);
    // The five gains together, split a little apart.
    M.outs.forEach((id, o) => pos[id] = { x: xr, y: top + (compact ? 6 : 20) + (span * (o + (o >= ARROWS.length ? 0.7 : 0) + 0.5)) / (NO + 0.7) });
  }

  const touches = (e: Edge, id: number) => e.a === id || e.b === id;
  const rel = (e: Edge): number => {
    if (focus == null || touches(e, focus)) return 1;
    const col = M.nodes[focus].col;
    if (col === 0 && M.edges.some((q) => q.a === focus && q.b === e.a)) return 0.5;
    if (col === 2 && M.edges.some((q) => q.b === focus && q.a === e.b)) return 0.5;
    return 0;
  };
  const relE = M.edges.map(rel);
  const relN = M.nodes.map((n) => focus == null || n.id === focus || M.edges.some((e, k) => relE[k] > 0 && touches(e, n.id)));

  // Edges, weakest first.
  const order = M.edges.map((_, k) => k).filter((k) => Math.abs(E.ev[k]) > 1e-3).sort((a, b) => Math.abs(E.ev[a]) - Math.abs(E.ev[b]));
  x.lineCap = 'round';
  for (const k of order) {
    const e = M.edges[k], v = E.ev[k], t = clamp(Math.abs(v) / E.scale, 0, 1), r = relE[k];
    let a = 0.07 + 0.78 * t ** 0.8;
    if (r === 0) a = Math.min(a, 0.035);
    else if (focus != null) a = r === 1 ? Math.max(a, 0.3) : Math.max(a * 0.6, 0.12);
    x.strokeStyle = signed(v, a);
    x.lineWidth = (compact ? 0.4 : 0.5) + (compact ? 3.4 : 4.5) * t;
    const b = bez(pos[e.a], pos[e.b]);
    x.beginPath(); x.moveTo(b[0], b[1]); x.bezierCurveTo(b[2], b[3], b[4], b[5], b[6], b[7]); x.stroke();
  }

  // Nodes and labels.
  const R = compact ? 5 : 6, RH = compact ? 6 : 8;
  x.textBaseline = 'middle';
  for (const n of M.nodes) {
    const p = pos[n.id], nv = E.nv[n.id], col = GRP[n.group], r = n.col === 1 ? RH : R;
    const unused = n.col === 1 && view.active ? !view.active[n.j!] : n.col === 1 && !M.edges.some((e) => e.b === n.id && Math.abs(view.g[e.gene]) > 0.02) || n.col === 1 && !M.edges.some((e) => e.a === n.id && Math.abs(view.g[e.gene]) > 0.02);
    x.globalAlpha = relN[n.id] ? 1 : 0.35;
    if (rings && n.col === 1 && !unused) {
      const da = Math.PI / 4;
      for (let s = 0; s < 8; s++) {
        const hv = E.radar!.H[s][n.j!];
        x.beginPath();
        x.arc(p.x, p.y, r + (compact ? 7 : 9), s * da - da / 2 + 0.06, s * da + da / 2 - 0.06);
        x.arc(p.x, p.y, r + 2.5, s * da + da / 2 - 0.06, s * da - da / 2 + 0.06, true);
        x.closePath();
        x.fillStyle = signed(hv, 0.12 + 0.88 * Math.min(1, Math.abs(hv)));
        x.fill();
        if (s === E.dir) { x.strokeStyle = '#fff'; x.lineWidth = 1; x.stroke(); }
      }
    }
    if (rings && n.id === M.outs[0]) {
      // Direction score: the 8 softmax shares as a ring, and the steering line.
      const da = Math.PI / 4, pm = Math.max(...E.radar!.p, 1e-6), rr = compact ? 13 : 16;
      for (let s = 0; s < 8; s++) {
        x.beginPath();
        x.arc(p.x, p.y, rr, s * da - da / 2 + 0.05, s * da + da / 2 - 0.05);
        x.arc(p.x, p.y, rr * 0.4, s * da + da / 2 - 0.05, s * da - da / 2 + 0.05, true);
        x.closePath();
        x.fillStyle = `rgba(255,255,255,${(0.08 + 0.92 * (E.radar!.p[s] / pm)).toFixed(3)})`;
        x.fill();
      }
    } else if (unused) {
      x.setLineDash([2, 3]); x.strokeStyle = 'rgba(170,182,220,.35)'; x.lineWidth = 1;
      x.beginPath(); x.arc(p.x, p.y, r * 0.7, 0, Math.PI * 2); x.stroke(); x.setLineDash([]);
    } else {
      x.beginPath(); x.arc(p.x, p.y, r, 0, Math.PI * 2);
      x.fillStyle = signal && nv != null ? signed(nv, 0.18 + 0.82 * Math.min(1, Math.abs(nv))) : n.col === 0 ? rgba(col, 0.5) : '#141c36';
      x.fill();
      if (!signal && n.bias != null && nv != null) {
        x.lineWidth = 1 + Math.min(3, Math.abs(nv) * (view.mode === 'weights' ? 0.8 : 2));
        x.strokeStyle = Math.abs(nv) < 0.02 ? 'rgba(255,255,255,.35)' : signed(nv, 0.9);
      } else { x.lineWidth = 1; x.strokeStyle = n.col === 0 ? rgba(col, 0.9) : 'rgba(255,255,255,.4)'; }
      x.stroke();
    }
    if (focus === n.id) {
      const rr = n.col === 1 && rings ? r + (compact ? 10 : 12) : rings && n.id === M.outs[0] ? (compact ? 16 : 19) : r + 4;
      x.strokeStyle = '#fff'; x.lineWidth = 1.5; x.beginPath(); x.arc(p.x, p.y, rr, 0, Math.PI * 2); x.stroke();
    }
    const sv = signal && nv != null ? (Math.abs(nv) < 0.005 ? '0' : nv.toFixed(2)) : null;
    if (n.col === 0) {
      x.textAlign = 'right';
      let lx = p.x - (compact ? 9 : 12);
      if (sv) {
        x.font = monoF; x.fillStyle = sv === '0' ? '#56608a' : signed(nv!, 0.95);
        x.fillText(sv, lx, p.y); lx -= x.measureText(sv).width + 6; x.font = sans;
      }
      x.fillStyle = rgba(col, 1);
      x.fillText(n.label, lx, p.y);
    } else if (n.col === 1) {
      const off = rings ? r + (compact ? 10 : 13) : r + 5;
      x.textAlign = 'right'; x.fillStyle = unused ? '#56608a' : '#dfe7ff';
      x.fillText(n.label, p.x - off, p.y);
      if (sv && !compact) { x.textAlign = 'left'; x.font = monoF; x.fillStyle = signed(nv!, 0.95); x.fillText(sv, p.x + off, p.y); x.font = sans; }
    } else {
      const lx = p.x + (rings && n.id === M.outs[0] ? (compact ? 17 : 21) : r + 6);
      x.textAlign = 'left'; x.fillStyle = '#ffffff';
      const two = sv || (n.id === M.outs[0] && view.kind === 'radar');
      x.fillText(n.label === 'direction score' && compact ? 'direction' : n.label, lx, p.y - (two ? font * 0.6 : 0));
      if (sv) {
        x.font = monoF; x.fillStyle = signed(nv!, 0.95);
        const txt = view.kind === 'radar' && n.id === M.outs[0] ? `${DIR_ARROWS[E.dir]} ${(E.radar!.p[E.dir] * 100).toFixed(0)}%` : sv;
        x.fillText(txt, lx, p.y + font * 0.65); x.font = sans;
      } else if (two) {
        x.font = monoF; x.fillStyle = '#8592b8'; x.fillText('× 8 directions', lx, p.y + font * 0.65); x.font = sans;
      }
    }
    x.globalAlpha = 1;
  }
  if (!compact) {
    x.font = '10.5px ui-sans-serif, system-ui, sans-serif'; x.fillStyle = '#56608a'; x.textBaseline = 'alphabetic';
    x.textAlign = 'left'; x.fillText(view.kind === 'radar' ? 'ONE DIRECTION' : 'SENSES', 2, 12);
    x.textAlign = 'center'; x.fillText(view.kind === 'radar' ? 'SHARED NEURONS' : 'HIDDEN', xm, 12);
    x.textAlign = 'left'; x.fillText('OUTPUTS', xr - 6, 12);
  }
  const byCol: number[][] = [M.ins, M.hidden, M.outs].map((ids) => [...ids].sort((a, b) => pos[a].y - pos[b].y));
  return { pos, cols: [xl, xm, xr], byCol, ev: E };
}

/** The node whose zone holds (mx, my): nearest column, then nearest node in it.
 * The zones tile the whole area, so there are no gaps between nodes. */
export function netNodeAt(L: NetLayout, mx: number, _my: number): number {
  const c = L.cols.reduce((best, cx, i) => (Math.abs(mx - cx) < Math.abs(mx - L.cols[best]) ? i : best), 0);
  return L.byCol[c].reduce((best, id) => (Math.abs(_my - L.pos[id].y) < Math.abs(_my - L.pos[best].y) ? id : best), L.byCol[c][0]);
}

// ---- info box -------------------------------------------------------------------

function rows(list: { label: string; v: number; c?: RGB }[], scale: number): string {
  return list.map(({ label, v, c }) => {
    const t = clamp(Math.abs(v) / scale, 0, 1) * 50;
    const bar = v >= 0 ? `left:50%;width:${t}%` : `left:${50 - t}%;width:${t}%`;
    return `<span class="n" style="color:${c ? rgba(c, 1) : '#dfe7ff'}">${esc(label)}</span><span class="b"><i style="${bar};background:${signed(v, 0.9)}"></i></span><span class="v" style="color:${signed(v, 1)}">${fmt(v)}</span>`;
  }).join('');
}

function list(title: string, items: { label: string; v: number; c?: RGB }[], scale: number, cap = 8): string {
  const sorted = items.filter((q) => Math.abs(q.v) >= 0.005).sort((a, b) => Math.abs(b.v) - Math.abs(a.v));
  if (!sorted.length) return `<div class="k">${title}</div><div class="more">nothing</div>`;
  return `<div class="k">${title}</div><div class="wl">${rows(sorted.slice(0, cap), scale)}</div>${sorted.length > cap ? `<div class="more">+${sorted.length - cap} smaller</div>` : ''}`;
}

const MODE_WORD: Record<NetMode, string> = { weights: 'weights', change: 'change since start', signal: 'signal now (weight × input)' };
const modeWord = (v: NetView): string => (v.mode === 'change' && v.startName ? `difference to ${v.startName}` : MODE_WORD[v.mode]);

/** HTML for the info box: a legend when nothing is focused, else the focused
 * node's connections; outputs also get what moves them (input → output slope). */
export function netInfoHtml(L: NetLayout, focus: number | null): string {
  const E = L.ev, { M, view } = E;
  if (focus == null) {
    const what = view.mode === 'change' ? '<span class="pos">cyan raised</span> · <span class="neg">orange lowered</span>' : '<span class="pos">cyan +</span> · <span class="neg">orange −</span>';
    const extra = view.mode === 'signal'
      ? (view.kind === 'radar' ? 'Node fill = activation now, for the direction it picked. Ring around each neuron = its activation in all 8 directions (outlined = the pick).' : 'Node fill = activation now.')
      : 'Ring on neurons and outputs = bias.';
    return `<h4>Hover a node</h4><div class="dim">Lines: ${what} · thickness = ${modeWord(view)}.<br>${extra}</div>`;
  }
  const n = M.nodes[focus];
  const lab = (id: number) => ({ label: M.nodes[id].label, c: M.nodes[id].col === 0 ? GRP[M.nodes[id].group] : undefined });
  const inc = M.edges.map((e, k) => ({ e, v: E.ev[k] })).filter((q) => q.e.b === focus).map((q) => ({ ...lab(q.e.a), v: q.v }));
  const out = M.edges.map((e, k) => ({ e, v: E.ev[k] })).filter((q) => q.e.a === focus).map((q) => ({ ...lab(q.e.b), v: q.v }));
  const g = view.g, st = view.start ?? g;
  let html = `<h4 style="color:${rgba(GRP[n.group], 1)}">${esc(n.label)}</h4>`;
  if (n.note) html += `<div class="dim">${esc(n.note)}</div>`;
  const nv = E.nv[focus];
  if (view.mode === 'signal' && nv != null) html += `<div>Now <b style="color:${signed(nv, 1)}">${fmt(nv)}</b>${view.kind === 'radar' && n.col > 0 ? ` <span class="dim">toward ${DIR_ARROWS[E.dir]}</span>` : ''}</div>`;
  if (n.bias != null) html += `<div>Bias <b>${fmt(g[n.bias])}</b>${view.mode === 'change' ? ` <span class="dim">(${fmt(g[n.bias] - st[n.bias])})</span>` : ''}</div>`;
  if (inc.length) html += list(`In · ${modeWord(view)}`, inc, E.scale, n.col === 2 ? 6 : 8);
  if (out.length) html += list(`Out · ${modeWord(view)}`, out, E.scale);
  if (n.col === 2) {
    // What moves this output: slope through all hidden neurons, per input.
    const o = M.outs.indexOf(focus);
    const sig = view.mode === 'signal' && view.x ? view.x : null;
    let s = slopes(view.kind, g, sig, E.dir)[o];
    if (view.mode === 'change') { const s0 = slopes(view.kind, st, null, 0)[o]; s = s.map((v, i) => v - s0[i]); }
    const names = view.kind === 'radar' ? (o === 0 ? M.ins.slice(0, 15) : [M.ins[12], M.ins[13], M.ins[14], M.ins[15], M.ins[16], M.ins[17]]) : M.ins;
    const items = s.map((v, i) => ({ ...lab(names[i]), v }));
    const m = Math.max(0.1, ...s.map(Math.abs));
    const how = view.mode === 'change' ? (view.startName ? `difference in push to ${view.startName}` : 'change in push since the start') : view.mode === 'signal' ? 'push of each input right now' : 'push of each input, at rest';
    html += list(`What moves it · ${how}`, items, m);
  }
  return html;
}
