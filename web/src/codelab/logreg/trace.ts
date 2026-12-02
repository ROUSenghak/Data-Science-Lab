import { foldTrace, type TraceFrame } from "../fold";
import type { LogRegState, Snapshot } from "../types";

export type LFrame = TraceFrame<LogRegState>;

export const foldLogReg = (snapshots: Snapshot<LogRegState>[]): LFrame[] => foldTrace(snapshots);

const LOOP = new Set(["zero_grad", "forward", "loss", "gradient", "backward", "update"]);

/** Epoch t (0-based, as in the Python loop) for snapshots inside the training loop; null outside. */
export const epochOf = (f: LFrame): number | null => (LOOP.has(f.snap.step) && f.state.epoch != null ? f.state.epoch : null);

/** The traced model at this snapshot (w and b change only at the update step, so this is θ_t, or θ_{t+1} right after an update). */
export const modelAt = (f: LFrame): { w: number[]; b: number } | null => (f.state.w && f.state.b != null && f.state.w.every(Number.isFinite) ? { w: f.state.w, b: f.state.b } : null);

/** Objective per epoch: L(θ_t) at each loss step, and L(θ_T) at the final evaluation (epoch T). */
export function lossHistory(frames: LFrame[], upTo: number): [number, number][] {
  const out: [number, number][] = [];
  for (let k = 0; k <= upTo && k < frames.length; k++) {
    const f = frames[k];
    if (f.snap.step === "loss" && f.state.epoch != null && f.state.loss != null) out.push([f.state.epoch, f.state.loss]);
    if (f.snap.step === "evaluate" && f.state.epoch != null && f.state.loss != null) out.push([f.state.epoch + 1, f.state.loss]);
  }
  return out;
}
