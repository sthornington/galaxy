import test from 'node:test';
import assert from 'node:assert/strict';
import { createGpuQueue, recordGpuWork } from '../crates/sim-server/static/lab/gpu-queue.mjs';
import { createRenderer } from '../crates/sim-server/static/lab/renderer.mjs';

function fakeGl() {
  let next = 100;
  const gl = { ready: false, busy: false, lost: false, waitFailure: false, waits: [], uploads: [], draws: [], deleted: [], released: [], radiusWrites: [], buffers: new Map(),
    SYNC_GPU_COMMANDS_COMPLETE: 1, TIMEOUT_EXPIRED: 2, ALREADY_SIGNALED: 3, CONDITION_SATISFIED: 4, WAIT_FAILED: 5,
    fenceSync() { assert.equal(this.busy, false); this.busy = true; return { id: next++ }; },
    flush() {},
    clientWaitSync(...args) { this.waits.push(args); return this.waitFailure ? this.WAIT_FAILED : this.ready ? this.CONDITION_SATISFIED : this.TIMEOUT_EXPIRED; },
    deleteSync(fence) { this.deleted.push(fence); this.busy = false; this.ready = false; },
    isContextLost() { return this.lost; }, getExtension() { return null; },
    deleteBuffer(value) { this.released.push(value); }, deleteProgram(value) { this.released.push(value); }, deleteVertexArray(value) { this.released.push(value); },
    getShaderParameter() { return true; }, getProgramParameter() { return true; },
    getUniformLocation(_program, name) { return { name }; },
    uniform1f(location, value) { if (location.name === 'u_radius') this.radiusWrites.push(value); },
    checkFramebufferStatus() { return this.FRAMEBUFFER_COMPLETE; },
    bindBuffer(_kind, buffer) { assert.equal(this.busy, false, 'No GPU uploads/commands may be queued behind an outstanding render'); this.boundBuffer = buffer; },
    bufferData(_kind, values) { assert.equal(this.busy, false); this.uploads.push(values); this.buffers.set(this.boundBuffer, values); },
    vertexAttribPointer(location) { if (location === 0) this.positions = this.boundBuffer; },
    drawArrays() { assert.equal(this.busy, false); },
    drawArraysInstanced(_mode, _first, _vertices, count) { assert.equal(this.busy, false); this.draws.push({ sequence: this.buffers.get(this.positions)?.[0], count }); },
  };
  return new Proxy(gl, { get(target, key) {
    if (key in target) return target[key];
    if (/^[A-Z_0-9]+$/.test(key)) return target[key] = next++;
    if (key.startsWith('create') || key === 'getUniformLocation') return () => ({ id: next++ });
    return () => {};
  } });
}

test('GPU queue polls with a zero timeout, permits only one submission and measures no hidden/idle gaps', () => {
  const gl = fakeGl(), completed = []; let now = 100;
  const queue = createGpuQueue(gl, { now: () => now, onComplete: value => completed.push(value) });
  queue.submit(); assert.throws(() => queue.submit(), /already outstanding/);
  now = 150; assert.equal(queue.poll(), false);
  assert.deepEqual(gl.waits[0].slice(1), [0, 0]);
  now = 300; gl.ready = true; assert.equal(queue.poll(), true); assert.deepEqual(completed, [200]);
  now = 90000; queue.poll(); assert.deepEqual(completed, [200], 'Idle time is never a work sample');
  queue.submit(); queue.suspendTiming(); now += 60000; gl.ready = true; queue.poll();
  assert.deepEqual(completed, [200], 'Hidden-tab scheduling delay must not reduce quality');
  queue.submit(); gl.waitFailure = true; assert.throws(() => queue.poll(), /completion check failed/);
  queue.reset(); assert.equal(queue.busy, false);
});

test('slow completed work bypasses the >100 ms quality dead zone but stays above the half-resolution floor', () => {
  const quality = { renderScale: 1, qualityCooldown: 0 };
  recordGpuWork(quality, 150); assert.equal(quality.renderScale, .7);
  recordGpuWork(quality, 150); assert.equal(quality.renderScale, .5);
  recordGpuWork(quality, 18000); assert.equal(quality.renderScale, .5);
  const cold = { renderScale: 1, qualityCooldown: 0 };
  recordGpuWork(cold, 1500); assert.equal(cold.renderScale, .5, 'A cold seconds-long render must not block recovery');
  for (let i = 0; i < 5000; i++) recordGpuWork(quality, 1000 / 60);
  assert(quality.renderScale > .5 && quality.renderScale <= 1, 'Sustained fast completed renders recover quality');
  const locked = { renderScale: 1, renderScaleLocked: true };
  recordGpuWork(locked, 1000); assert.equal(locked.renderScale, 1);
});

function rendererFixture(surface = false) {
  const originals = new Map(), gl = fakeGl(), frames = new Map(), listeners = new Map(), documentListeners = new Map(), blobs = [], errors = [], presented = [];
  let clock = 0, nextFrame = 0;
  if (surface) gl.getExtension = () => ({});
  const canvas = { width: 0, height: 0, clientWidth: 1000, clientHeight: 600,
    getContext(_kind, options) { this.contextOptions = options; return gl; },
    addEventListener(name, callback) { listeners.set(name, callback); }, removeEventListener(name) { listeners.delete(name); },
    toBlob(callback) { assert.equal(gl.busy, false, 'PNG cannot read back an unfinished GPU frame'); blobs.push({ callback, sequence: gl.draws.at(-1)?.sequence }); },
  };
  const document = { hidden: false, addEventListener(name, callback) { documentListeners.set(name, callback); }, removeEventListener(name) { documentListeners.delete(name); } };
  const globals = { window: { devicePixelRatio: 1 }, document, performance: { now: () => clock },
    requestAnimationFrame(callback) { frames.set(++nextFrame, callback); return nextFrame; }, cancelAnimationFrame(id) { frames.delete(id); },
    ResizeObserver: class { observe() {} disconnect() {} },
  };
  for (const [key, value] of Object.entries(globals)) { originals.set(key, Object.getOwnPropertyDescriptor(globalThis, key)); Object.defineProperty(globalThis, key, { value, configurable: true, writable: true }); }
  const renderer = createRenderer(canvas, { onError: error => errors.push(error), onFramePresented: frame => presented.push(frame) });
  const scene = { mode: 'liquid', domain: [1, 1, 1], particleRadius: .01, geometry: [] };
  renderer.setScene(scene);
  return { renderer, gl, canvas, frames, blobs, errors, presented, scene,
    tick(time) { clock = time; const item = frames.entries().next().value; if (item) { frames.delete(item[0]); item[1](time); } },
    signal() { gl.ready = true; },
    visibility(hidden) { document.hidden = hidden; documentListeners.get('visibilitychange')(); },
    lose() { gl.lost = true; gl.busy = false; listeners.get('webglcontextlost')({ preventDefault() {} }); },
    restoreContext() { gl.lost = false; listeners.get('webglcontextrestored')(); },
    cleanup() { renderer.dispose(); for (const [key, descriptor] of originals) { if (descriptor) Object.defineProperty(globalThis, key, descriptor); else delete globalThis[key]; } },
  };
}
const frame = (sequence, generation = 0, count = 2) => ({ sequence: BigInt(sequence), time: sequence * .001, generation, count,
  records: new Float32Array(Array.from({ length: count }, () => [sequence, .5, .5, 0, 0, 0, 1000, 0]).flat()), ranges: { speed: [0, 1] } });

test('scene presentation is reported only after GPU completion and cannot leak across scene/context replacement', () => {
  const f = rendererFixture();
  try {
    f.renderer.pushFrame(frame(1));
    assert.equal(f.presented.length, 0, 'CPU acceptance is not presentation');
    f.tick(16); f.tick(32);
    assert.equal(f.presented.length, 0, 'Submitted or busy GPU work is not presentation');
    const replacement = { ...f.scene, geometry: [] };
    f.renderer.setScene(replacement); f.renderer.pushFrame(frame(1));
    f.signal(); f.tick(48);
    assert.equal(f.presented.length, 0, 'The old scene fence cannot reveal its replacement');
    f.signal(); f.tick(64);
    assert.deepEqual(f.presented, [{ scene: replacement, sequence: 1n }]);
    f.tick(80); assert.equal(f.presented.length, 1, 'Idle polling must not repeat a completed notification');
    f.renderer.pushFrame(frame(2)); f.tick(96); f.lose(); f.restoreContext();
    f.tick(112); assert.equal(f.presented.length, 1, 'Context loss invalidates a previously submitted notification');
    f.signal(); f.tick(128);
    assert.deepEqual(f.presented.at(-1), { scene: replacement, sequence: 2n });
  } finally { f.cleanup(); }
});

test('actual renderer keeps only the newest pending frame and defers all uploads while its GPU fence is busy', () => {
  const f = rendererFixture();
  try {
    const initialUploads = f.gl.uploads.length;
    f.renderer.pushFrame(frame(1)); assert.equal(f.gl.uploads.length, initialUploads, 'Socket callback must remain CPU-only');
    f.tick(16); assert.equal(f.gl.draws.at(-1).sequence, 1);
    const uploads = f.gl.uploads.length, draws = f.gl.draws.length;
    for (let i = 2; i <= 200; i++) f.renderer.pushFrame(frame(i));
    assert.equal(f.renderer.pushFrame(frame(199)), false);
    f.tick(32); f.tick(2000);
    assert.equal(f.gl.uploads.length, uploads); assert.equal(f.gl.draws.length, draws);
    assert.equal(f.frames.size, 1, 'Fence polls must use a single RAF chain');
    f.signal(); f.tick(2016);
    assert.equal(f.gl.draws.at(-1).sequence, 200); assert.equal(f.gl.uploads.length, uploads + 1, 'Continuous replacement needs one new upload, not every received field');
    assert.equal(f.gl.draws.at(-1).count, 2); assert.equal(f.canvas.width, 500);
    assert(f.gl.waits.every(wait => wait[1] === 0 && wait[2] === 0));
  } finally { f.cleanup(); }
});

test('capture waits for the latest accepted full frame and GPU completion before PNG encoding', async () => {
  const f = rendererFixture();
  try {
    assert.equal(f.canvas.contextOptions.preserveDrawingBuffer, true);
    f.renderer.pushFrame(frame(1)); f.tick(16);
    f.renderer.pushFrame(frame(2)); const capture = f.renderer.capture(); f.tick(32);
    assert.equal(f.blobs.length, 0);
    f.signal(); f.tick(48); assert.equal(f.gl.draws.at(-1).sequence, 2); assert.equal(f.blobs.length, 0);
    f.signal(); f.tick(64); assert.equal(f.blobs.length, 1); assert.equal(f.blobs[0].sequence, 2);
    const width = f.canvas.width;
    f.tick(90000); assert.equal(f.canvas.width, width, 'PNG/idle time cannot reduce resolution');
    const image = { type: 'image/png' }; f.blobs[0].callback(image); assert.equal(await capture, image);
    assert.equal(f.frames.size, 0, 'A completed paused capture must stop scheduling work');
  } finally { f.cleanup(); }
});

test('hidden tabs suspend fence timing and captures; restoration keeps latest state without replaying a backlog', async () => {
  const f = rendererFixture();
  try {
    f.renderer.pushFrame(frame(1)); f.tick(16); const capture = f.renderer.capture();
    f.visibility(true); assert.equal(await capture, null); assert.equal(f.frames.size, 0);
    f.renderer.pushFrame(frame(2)); f.tick(90000); assert.equal(f.gl.draws.length, 1);
    f.visibility(false); f.signal(); f.tick(90016);
    assert.equal(f.gl.draws.at(-1).sequence, 2); assert.equal(f.canvas.width, 1000);
  } finally { f.cleanup(); }
});

test('continuous incoming frames cannot starve a capture whose pinned sequence has finished rendering', async () => {
  const f = rendererFixture();
  try {
    f.renderer.pushFrame(frame(1)); f.tick(16);
    f.renderer.pushFrame(frame(2)); const capture = f.renderer.capture();
    f.signal(); f.tick(32); assert.equal(f.gl.draws.at(-1).sequence, 2);
    const uploads = f.gl.uploads.length;
    for (let i = 3; i < 100; i++) f.renderer.pushFrame(frame(i));
    f.signal(); f.tick(48);
    assert.equal(f.blobs.length, 1); assert.equal(f.blobs[0].sequence, 2, 'Complete the pinned capture before uploading a newer waiting field');
    assert.equal(f.gl.uploads.length, uploads);
    f.blobs[0].callback({ captured: true }); assert.deepEqual(await capture, { captured: true });
    f.tick(64); assert.equal(f.gl.draws.at(-1).sequence, 99, 'The latest waiting frame is rendered after capture');
    const changedView = f.renderer.capture(); f.renderer.setCamera('top'); assert.equal(await changedView, null);
  } finally { f.cleanup(); }
});

test('scene changes, context loss and disposal cancel captures and never resurrect stale fields or PNG callbacks', async () => {
  const f = rendererFixture();
  try {
    f.renderer.pushFrame(frame(1)); f.tick(16); const stale = f.renderer.capture();
    const uploads = f.gl.uploads.length; f.renderer.setScene(f.scene); f.renderer.pushFrame(frame(1, 2));
    assert.equal(await stale, null); assert.equal(f.gl.uploads.length, uploads, 'Scene replacement cannot upload behind a busy fence');
    const lost = f.renderer.capture(); f.lose(); assert.equal(await lost, null);
    f.renderer.pushFrame(frame(2, 2)); f.restoreContext(); f.tick(32);
    assert.equal(f.gl.draws.at(-1).sequence, 2);
    const capture = f.renderer.capture(); f.signal(); f.tick(48); assert.equal(f.blobs.length, 1);
    f.renderer.dispose(); assert.equal(await capture, null); f.blobs[0].callback({ stale: true });
    assert.equal(f.frames.size, 0); assert.equal(f.renderer.pushFrame(frame(3)), false);
  } finally { f.cleanup(); }
});

test('a failed completion fence stops rendering and fails pending captures rather than enqueueing more GPU work', async () => {
  const f = rendererFixture();
  try {
    f.renderer.pushFrame(frame(1)); f.tick(16); const capture = f.renderer.capture();
    f.gl.waitFailure = true; f.tick(32);
    assert.equal(await capture, null); assert.equal(f.errors.length, 1); assert.equal(f.frames.size, 0);
    assert.equal(f.gl.draws.length, 1);
    f.renderer.dispose(); assert(f.gl.released.length >= 9, 'A fence failure in a still-valid context must release programs, buffers and VAOs');
    const releases = f.gl.released.length; f.renderer.dispose(); assert.equal(f.gl.released.length, releases);
  } finally { f.cleanup(); }
});

test('surface and particle display radii follow preview thinning without adding samples, and reset with the scene', () => {
  const f = rendererFixture(true);
  try {
    f.renderer.setScene({ ...f.scene, particleCount: 4 });
    f.renderer.pushFrame(frame(1, 0, 4)); f.tick(16);
    const assertRadii = expected => { assert(f.gl.radiusWrites.length >= 3); assert(f.gl.radiusWrites.every(radius => Math.abs(radius - expected) < 1e-12)); };
    assertRadii(.01 * 1.65);
    f.gl.radiusWrites.length = 0;
    f.renderer.pushFrame({ ...frame(2, 1, 2), time: .001 }); f.signal(); f.tick(32);
    assertRadii(.01 * 1.65 * Math.cbrt(2));
    assert.equal(f.gl.draws.at(-1).count, 2, 'Coverage never adds simulated samples');
    f.gl.radiusWrites.length = 0; f.renderer.configure({ surface: false }); f.signal(); f.tick(48);
    assert.deepEqual(f.gl.radiusWrites, [.01 * Math.cbrt(2)], 'Display balls follow sampled spacing without surface-kernel enlargement');
    assert.equal(f.gl.draws.at(-1).count, 2, 'Display ball sizing never adds simulated samples');
    f.gl.radiusWrites.length = 0;
    f.renderer.setScene({ ...f.scene, particleCount: 2 }); f.renderer.configure({ surface: true });
    f.renderer.pushFrame(frame(1, 0, 2)); f.signal(); f.tick(64); assertRadii(.01 * 1.65);
  } finally { f.cleanup(); }
});
