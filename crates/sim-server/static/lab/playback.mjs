// Keep a small lead of accepted solver states to absorb uneven GPU step times.
// A stalled stream drains to its last field and never extrapolates past it.
import { canInterpolate } from './protocol.mjs';
import { clamp } from './math.mjs';

export function createSurfacePlayback() {
  const queue = [];
  let cadence = 0;
  let lastArrival;
  function reset() { queue.length = 0; cadence = 0; lastArrival = undefined; }
  return {
    get latest() { return queue.at(-1); },
    reset,
    push(frame) {
      const elapsed = lastArrival === undefined ? frame.stepSeconds * 1000 : frame.receivedAt - lastArrival;
      lastArrival = frame.receivedAt;
      const sample = clamp(elapsed || 100, 16, 1500);
      cadence = cadence ? cadence * 0.75 + sample * 0.25 : sample;
      if (queue.length === 4) queue.shift();
      queue.push(frame);
    },
    take(current, now, deadline) {
      if (!queue.length || now < deadline) return null;
      const frame = queue.shift();
      const adjacent = canInterpolate(current, frame) && frame.time - current.time <= 2.01 * frame.dt;
      // With no queued successor, build a reserve. Speed up when three or
      // more states are waiting so a burst cannot accumulate persistent lag.
      const duration = adjacent ? cadence * [1.45, 1.0, 0.85, 0.7][queue.length] : 0;
      return { frame, duration, start: Math.max(now - 16, Math.min(now, deadline)) };
    },
  };
}
