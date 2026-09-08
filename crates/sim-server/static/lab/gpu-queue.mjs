import { updateQuality } from '../viewer-shared.mjs';

// One submitted render at a time. A zero timeout only observes completion;
// it never waits for the graphics device on the browser's main thread.
export function createGpuQueue(gl, { now = () => performance.now(), onComplete = () => {} } = {}) {
  let fence = null, submittedAt = 0, measure = true;
  return {
    get busy() { return fence !== null; },
    submit(startedAt = now()) {
      if (fence !== null) throw new Error('A GPU render is already outstanding');
      fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (!fence) throw new Error('Unable to create a GPU completion fence');
      submittedAt = startedAt; measure = true; gl.flush();
    },
    poll() {
      if (fence === null) return true;
      const result = gl.clientWaitSync(fence, 0, 0);
      if (result === gl.TIMEOUT_EXPIRED) return false;
      if (result !== gl.ALREADY_SIGNALED && result !== gl.CONDITION_SATISFIED) throw new Error('GPU completion check failed');
      gl.deleteSync(fence); fence = null;
      if (measure) onComplete(Math.max(0, now() - submittedAt));
      return true;
    },
    suspendTiming() { measure = false; },
    reset(contextLost = false) { if (fence !== null && !contextLost) gl.deleteSync(fence); fence = null; },
  };
}

export function recordGpuWork(quality, milliseconds) {
  if (!Number.isFinite(milliseconds) || milliseconds <= 0 || quality.renderScaleLocked) return;
  // Idle and hidden gaps never enter this measurement. Recover immediately
  // from a seconds-long render; repeated >100 ms renders reach the same
  // bounded half-resolution floor without changing physical sample counts.
  if (milliseconds > 100) {
    quality.renderScale = Math.max(0.5, milliseconds > 1000 ? 0.5 : quality.renderScale * 0.7);
    quality.qualityCooldown = 90;
    quality.frameCostEmaMs = Math.min(milliseconds, 100);
  } else updateQuality(quality, milliseconds);
}
