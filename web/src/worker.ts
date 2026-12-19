// A simulation worker: its own copy of agarium.wasm, running whole games
// headless (training arenas, recordings) so the page stays smooth and
// several games run at once on different cores.
import type { AgariumExports } from './types';

export type WorkerJob = { id: number; strategies?: string } & (
  | { type: 'run' | 'record' | 'compare' | 'compareRecord'; job: string }
  | { type: 'match'; seed: number; minutes: number; bots: number }
);
export type WorkerResult = { id: number; ok: true; text?: string; bytes?: Uint8Array; ms: number } | { id: number; ok: false; error: string };

const dec = new TextDecoder();
const enc = new TextEncoder();
let ready: Promise<AgariumExports> | null = null;
/** The user's strategies as last sent to this instance. */
let strategies = '';

function load(): Promise<AgariumExports> {
  ready ??= (async () => {
    let mem: WebAssembly.Memory | undefined;
    const { instance } = await WebAssembly.instantiateStreaming(fetch('agarium.wasm'), {
      env: { js_log: (p: number, n: number) => console.log(dec.decode(new Uint8Array(mem!.buffer, p, n))) },
    });
    const W = instance.exports as unknown as AgariumExports;
    mem = W.memory;
    return W;
  })();
  return ready;
}

const scope = self as unknown as { onmessage: ((e: MessageEvent<WorkerJob>) => void) | null; postMessage(m: WorkerResult, t?: Transferable[]): void };

scope.onmessage = async (e) => {
  const m = e.data;
  try {
    const W = await load();
    const t0 = performance.now();
    const out = (n: number) => new Uint8Array(W.memory.buffer, W.out_ptr(), n).slice();
    const put = (text: string) => {
      const b = enc.encode(text);
      const ptr = W.in_buf(b.length); // may grow memory: read the buffer after
      new Uint8Array(W.memory.buffer, ptr, b.length).set(b);
    };
    if (m.strategies !== undefined && m.strategies !== strategies) {
      put(m.strategies);
      const s = W.set_strategies();
      if (s < 0) throw new Error(dec.decode(out(-s)));
      strategies = m.strategies;
    }
    let r: number;
    if (m.type === 'match') {
      r = W.record_match(m.seed, m.minutes, m.bots);
    } else {
      put(m.job);
      r = m.type === 'run' ? W.arena_run() : m.type === 'record' ? W.arena_record() : m.type === 'compare' ? W.compare_run() : W.compare_record();
    }
    if (r < 0) throw new Error(dec.decode(out(-r)));
    const ms = performance.now() - t0;
    if (m.type === 'run' || m.type === 'compare') scope.postMessage({ id: m.id, ok: true, text: dec.decode(out(r)), ms });
    else { const bytes = out(r); scope.postMessage({ id: m.id, ok: true, bytes, ms }, [bytes.buffer]); }
  } catch (err) {
    scope.postMessage({ id: m.id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
