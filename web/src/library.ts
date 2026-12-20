// "My strategies": bots the user trained or imported, kept in localStorage
// as genome texts and registered with the wasm (page + workers) so rosters,
// training and comparisons can use them by name.
import type { Pool } from './pool';
import type { AgariumExports, MyStrategy } from './types';

const KEY = 'strategies';
const dec = new TextDecoder();
const enc = new TextEncoder();
let W: AgariumExports;
let pool: Pool;
let list: MyStrategy[] = [];
const listeners: (() => void)[] = [];

export const strategies = (): readonly MyStrategy[] => list;
let builtinList: [string, string][] = [];
/** Built-in strategies as [name, kind], from the wasm: every tuned one (presets/
 *  folder) comes with its hand-made original, `<name>-base`. */
export const builtins = (): readonly [string, string][] => builtinList;
export const onStrategiesChange = (f: () => void): void => { listeners.push(f); };

function put(text: string): void {
  const b = enc.encode(text);
  const ptr = W.in_buf(b.length); // may grow memory: read the buffer after
  new Uint8Array(W.memory.buffer, ptr, b.length).set(b);
}
const out = (n: number): string => dec.decode(new Uint8Array(W.memory.buffer, W.out_ptr(), n));

export function initLibrary(w: AgariumExports, p: Pool): void {
  W = w;
  pool = p;
  builtinList = JSON.parse(out(W.builtins())) as [string, string][];
  try {
    list = JSON.parse(localStorage.getItem(KEY) ?? '[]') as MyStrategy[];
  } catch {
    list = [];
  }
  // Drop anything this build cannot read.
  list = list.filter((s) => parse(s.text) !== null);
  sync();
}

function sync(): void {
  const text = list.map((s) => s.text).join('\n%%\n');
  put(text);
  const r = W.set_strategies();
  if (r < 0) console.warn('strategies:', out(-r));
  pool.strategies = text;
  localStorage.setItem(KEY, JSON.stringify(list));
  for (const f of listeners) f();
}

export interface Parsed { kind: string; label: string; valid: boolean; genome: number[] }

/** Checks a genome text; null if it is not one. */
export function parse(text: string): Parsed | null {
  put(text);
  const n = W.parse_genome();
  return n < 0 ? null : (JSON.parse(out(n)) as Parsed);
}

export function genomeText(name: string, kind: string, genome: number[]): string {
  return `# Agarium genome\nkind = ${kind}\nlabel = ${name}\ngenes = ${genome.join(' ')}\n`;
}

/** Built-in strategy names (cannot be reused). */
const RESERVED = new Set(['hunter', 'farmer', 'coward', 'tracker', 'pursuit', 'neural', 'radar', 'random', 'field', 'glutton', 'start', 'human']);

export function nameProblem(name: string): string | null {
  if (!/^[a-z0-9_-]{1,24}$/.test(name)) return 'Use 1–24 lowercase letters, digits, - or _.';
  if (RESERVED.has(name) || builtinList.some(([label]) => label === name)) return `“${name}” is a built-in strategy.`;
  if (list.some((s) => s.name === name)) return `You already have “${name}”.`;
  return null;
}

/** A free name based on `base` ("hunter-t1", "hunter-t2", …). */
export function freeName(base: string): string {
  base = base.toLowerCase().replace(/[^a-z0-9_-]/g, '-').slice(0, 20) || 'bot';
  for (let i = 1; ; i++) {
    const n = `${base}${i}`;
    if (!nameProblem(n)) return n;
  }
}

export function addStrategy(name: string, kind: string, genome: number[], extra: Partial<MyStrategy> = {}): MyStrategy {
  // Canonical text: the numbers as the wasm prints them (shortest f32 form),
  // so the same genome always gives the same text, however it arrived.
  const canonical = parse(genomeText(name, kind, genome))?.genome ?? genome;
  const s: MyStrategy = { name, kind, text: genomeText(name, kind, canonical), saved: Date.now(), ...extra };
  list = [...list, s];
  sync();
  return s;
}

export function removeStrategy(name: string): void {
  list = list.filter((s) => s.name !== name);
  sync();
}

// ---- share links: #s=<name>~<kind>~<genes as float32, base64url> -------------

export function shareUrl(s: MyStrategy): string {
  const p = parse(s.text)!;
  const bytes = new Uint8Array(new Float32Array(p.genome).buffer);
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  const b64 = btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  return `${location.origin}${location.pathname}#s=${s.name}~${s.kind}~${b64}`;
}

/** Decodes a share link's hash; null if it is not one. */
export function decodeShare(hash: string): { name: string; kind: string; genome: number[] } | null {
  const m = /^#s=([a-z0-9_-]{1,24})~([a-z]+)~([A-Za-z0-9_-]+)$/.exec(hash);
  if (!m) return null;
  try {
    const bin = atob(m[3].replace(/-/g, '+').replace(/_/g, '/'));
    const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
    if (bytes.length % 4) return null;
    const genome = [...new Float32Array(bytes.buffer)];
    return parse(genomeText(m[1], m[2], genome)) ? { name: m[1], kind: m[2], genome } : null;
  } catch {
    return null;
  }
}

// ---- colours (same as crates/web strategy_color) -----------------------------

const FIXED: Record<string, string> = {
  human: '#ffc83d', hunter: '#f0525c', farmer: '#f08a34', glutton: '#f08a34', coward: '#3e9cf0', neural: '#a66cf5',
  pursuit: '#56cadd', tracker: '#c9925a', radar: '#e8559e', field: '#2fbfae', random: '#737d92', start: '#e6ecf8',
};

export function strategyCss(name: string): string {
  if (FIXED[name]) return FIXED[name];
  // A tuned built-in's hand-made original: the same hue, darker.
  if (name.endsWith('-base') && FIXED[name.slice(0, -5)]) {
    const c = parseInt(FIXED[name.slice(0, -5)].slice(1), 16);
    const ch = (k: number) => Math.floor((((c >> k) & 0xff) * 3) / 5);
    return `rgb(${ch(16)},${ch(8)},${ch(0)})`;
  }
  if (/^g\d+·#\d+$/.test(name)) return '#b4f03c';
  let h = 7;
  for (const b of enc.encode(name)) h = (Math.imul(h, 31) + b) >>> 0;
  const hue = (h % 1000) / 1000;
  const [s, v] = [0.6, 0.85];
  const k = Math.floor(hue * 6), f = hue * 6 - k;
  const [p, q, t] = [v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))];
  const [r, g, b] = [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][k % 6];
  return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
}
