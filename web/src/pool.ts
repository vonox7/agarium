// A pool of simulation workers (see worker.ts). Jobs queue up and go to the
// next free worker; resizing takes effect as workers finish. Low-priority
// jobs (the lab's tests) wait behind every normal job, so they fill workers
// that would otherwise sit idle without delaying training. They only start
// one task later than normal jobs would (a zero timeout), so the normal jobs
// queued in the same turn, such as the next generation right after a test
// was started or right after the last game of a generation came back, get the
// free workers first.
import type { WorkerJob, WorkerResult } from './worker';

type Pending = { msg: WorkerJob; low: boolean; resolve: (r: WorkerResult & { ok: true }) => void; reject: (e: Error) => void };
type Slot = { w: Worker; busy: Pending | null };

/** Distributive Omit, so each job variant keeps its own fields. */
type JobIn = WorkerJob extends infer J ? (J extends WorkerJob ? Omit<J, 'id'> : never) : never;

export class Pool {
  private slots: Slot[] = [];
  private queue: Pending[] = [];
  private nextId = 1;
  private lowTimer = 0;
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
    this.pumpLow();
  }

  run(job: JobIn, low = false): Promise<WorkerResult & { ok: true }> {
    return new Promise((resolve, reject) => {
      const p: Pending = { msg: { strategies: this.strategies, ...job, id: this.nextId++ } as WorkerJob, low, resolve, reject };
      // Normal jobs go ahead of the queued low-priority ones.
      const at = low ? -1 : this.queue.findIndex((q) => q.low);
      if (at < 0) this.queue.push(p); else this.queue.splice(at, 0, p);
      if (low) this.pumpLow(); else this.pump();
    });
  }

  /** Drop queued (not yet started) jobs. */
  clearQueue(): void {
    for (const p of this.queue) p.reject(new Error('cancelled'));
    this.queue = [];
  }

  /** Start low-priority jobs on free workers, after the current task. */
  private pumpLow(): void {
    if (this.lowTimer) return;
    this.lowTimer = setTimeout(() => { this.lowTimer = 0; this.pump(true); }, 0);
  }

  /** Start queued jobs on free workers; low-priority ones only when `low`. */
  private pump(low = false): void {
    while (this.queue.length && (low || !this.queue[0].low)) {
      let slot = this.slots.find((s) => !s.busy);
      if (!slot && this.slots.length < this.size) {
        slot = { w: new Worker(`worker.js?v=${BUILD_ID}`, { type: 'module' }), busy: null };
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
    if (this.queue.length) this.pumpLow();
  }
}
