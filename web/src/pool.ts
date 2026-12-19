// A pool of simulation workers (see worker.ts). Jobs queue up and go to the
// next free worker; resizing takes effect as workers finish.
import type { WorkerJob, WorkerResult } from './worker';

type Pending = { msg: WorkerJob; resolve: (r: WorkerResult & { ok: true }) => void; reject: (e: Error) => void };
type Slot = { w: Worker; busy: Pending | null };

/** Distributive Omit, so each job variant keeps its own fields. */
type JobIn = WorkerJob extends infer J ? (J extends WorkerJob ? Omit<J, 'id' | 'strategies'> : never) : never;

export class Pool {
  private slots: Slot[] = [];
  private queue: Pending[] = [];
  private nextId = 1;
  size: number;
  /** The user's strategies (genome texts), sent along with every job. */
  strategies = '';

  static cores(): number {
    return Math.max(1, navigator.hardwareConcurrency || 4);
  }

  constructor(size: number) {
    this.size = Math.max(1, size);
  }

  /** Workers doing something right now. */
  get busy(): number {
    return this.slots.filter((s) => s.busy).length;
  }

  resize(n: number): void {
    this.size = Math.max(1, n);
    // Idle extras go now; busy ones when they finish.
    this.slots = this.slots.filter((s) => {
      if (this.slots.length > this.size && !s.busy) { s.w.terminate(); return false; }
      return true;
    });
    this.pump();
  }

  run(job: JobIn): Promise<WorkerResult & { ok: true }> {
    return new Promise((resolve, reject) => {
      this.queue.push({ msg: { ...job, id: this.nextId++, strategies: this.strategies } as WorkerJob, resolve, reject });
      this.pump();
    });
  }

  /** Drop queued (not yet started) jobs. */
  clearQueue(): void {
    for (const p of this.queue) p.reject(new Error('cancelled'));
    this.queue = [];
  }

  private pump(): void {
    while (this.queue.length) {
      let slot = this.slots.find((s) => !s.busy);
      if (!slot && this.slots.length < this.size) {
        slot = { w: new Worker('worker.js', { type: 'module' }), busy: null };
        const s = slot;
        s.w.onmessage = (e: MessageEvent<WorkerResult>) => this.done(s, e.data);
        s.w.onerror = (e) => this.done(s, { id: 0, ok: false, error: e.message || 'worker failed' });
        this.slots.push(s);
      }
      if (!slot) return;
      const p = this.queue.shift()!;
      slot.busy = p;
      slot.w.postMessage(p.msg);
    }
  }

  private done(s: Slot, r: WorkerResult): void {
    const p = s.busy;
    s.busy = null;
    if (this.slots.length > this.size) {
      s.w.terminate();
      this.slots = this.slots.filter((x) => x !== s);
    }
    if (p) { if (r.ok) p.resolve(r); else p.reject(new Error(r.error)); }
    this.pump();
  }
}
