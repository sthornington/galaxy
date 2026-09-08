import test from 'node:test';
import assert from 'node:assert/strict';
import { createFrameStream, updateQuality, isNewFrame, META_BYTES } from '../crates/sim-server/static/viewer-shared.mjs';

test('quality recovers at 60 Hz and respects a sustained frame deadline miss', () => {
  const state = { renderScale: 0.5, qualityCooldown: 0, frameCostEmaMs: 0 };
  for (let i = 0; i < 1800; i++) updateQuality(state, 1000 / 60);
  assert.equal(state.renderScale, 1);
  for (let i = 0; i < 600; i++) updateQuality(state, 1000 / 30);
  assert.equal(state.renderScale, 0.5);
  state.renderScaleLocked = true;
  for (let i = 0; i < 1800; i++) updateQuality(state, 8.3);
  assert.equal(state.renderScale, 0.5);
});

test('frame sequence accepts paused changes and rejects reordered frames', () => {
  const before = { frame_sequence: 10, sampling_generation: 1, sim_time_myr: 42 };
  assert(isNewFrame(before, { ...before, frame_sequence: 11, sampling_generation: 2 }));
  assert(!isNewFrame(before, { ...before, frame_sequence: 9, sim_time_myr: 43 }));
  assert(!isNewFrame(before, before));
});

test('quality uses the observed 120 Hz deadline and ignores idle gaps', () => {
  const state = { renderScale: 0.7, qualityCooldown: 0, frameCostEmaMs: 0 };
  for (let i = 0; i < 1200; i++) updateQuality(state, 1000 / 120);
  assert.equal(state.renderScale, 1);
  assert(Math.abs(state.displayIntervalMs - 1000 / 120) < 0.1);
  for (let i = 0; i < 600; i++) updateQuality(state, 1000 / 70);
  assert.equal(state.renderScale, 0.5, '70 fps misses a measured 120 Hz deadline');
  const before = JSON.stringify(state);
  for (let i = 0; i < 500; i++) updateQuality(state, 1000);
  assert.equal(JSON.stringify(state), before, 'idle gaps must not adjust quality or cadence');
});

test('stream reconnects after first frame and suspends connections while hidden', () => {
  const workers = [], timers = new Map(), listeners = new Map(), frames = [], statuses = [];
  let timerId = 0;
  class Worker {
    constructor(url) { this.url = url; workers.push(this); }
    postMessage(data) { this.lastMessage = data; }
    terminate() { this.terminated = true; }
  }
  const doc = { hidden: false, addEventListener: (name, fn) => listeners.set(name, fn), removeEventListener: name => listeners.delete(name) };
  const stream = createFrameStream({ sessionId: 'fixture', WorkerImpl: Worker, WebSocketImpl: class {},
    documentImpl: doc, windowImpl: { location: { protocol: 'http:', host: 'fixture.test' } },
    setTimeoutImpl(fn) { const id = ++timerId; timers.set(id, fn); return id; },
    clearTimeoutImpl(id) { timers.delete(id); }, onFrame: (...frame) => frames.push(frame), onStatus: status => statuses.push(status),
  });
  const packet = new ArrayBuffer(META_BYTES + 16);
  const view = new DataView(packet);
  view.setUint32(8, 1, true); view.setBigUint64(16, 1n, true);
  workers[0].onmessage({ data: packet });
  assert.equal(frames.length, 1);
  workers[0].onmessage({ data: { kind: 'closed' } });
  assert(workers[0].terminated);
  assert.equal(timers.size, 1);
  const [id, retry] = [...timers][0]; timers.delete(id); retry();
  assert.equal(workers.length, 2);
  doc.hidden = true; listeners.get('visibilitychange')();
  assert(workers[1].terminated);
  assert.equal(timers.size, 0);
  doc.hidden = false; listeners.get('visibilitychange')();
  assert.equal(workers.length, 3);
  stream.dispose();
  assert(workers[2].terminated);
  assert.equal(listeners.size, 0);
  assert(statuses.includes('reconnecting'));
});
