import test from 'node:test';
import assert from 'node:assert/strict';
import { boot, shutdown } from '../crates/sim-server/static/webgl-viewer.mjs';
import { META_BYTES } from '../crates/sim-server/static/viewer-shared.mjs';

class DetailEvent extends Event {
  constructor(type, options = {}) { super(type, options); this.detail = options.detail; }
}

function fakeGl() {
  let next = 100;
  const target = {
    ready: false, busy: false, lost: false, waitFailure: false, waits: [], uploads: [], draws: [], targets: [], deleted: [], buffers: new Map(), uniforms: new Map(),
    NO_ERROR: 0, SYNC_GPU_COMMANDS_COMPLETE: 1, TIMEOUT_EXPIRED: 2, ALREADY_SIGNALED: 3, CONDITION_SATISFIED: 4, WAIT_FAILED: 5,
    fenceSync() { assert.equal(this.busy, false); this.busy = true; return { id: next++ }; }, flush() {},
    clientWaitSync(...args) { this.waits.push(args); return this.waitFailure ? this.WAIT_FAILED : this.ready ? this.CONDITION_SATISFIED : this.TIMEOUT_EXPIRED; },
    deleteSync(fence) { this.deleted.push(fence); this.busy = false; this.ready = false; },
    isContextLost() { return this.lost; }, getError() { return 0; },
    getExtension(name) { return name === 'EXT_color_buffer_float' ? {} : name === 'WEBGL_lose_context' ? { loseContext: () => { this.lost = true; this.busy = false; } } : null; },
    getShaderParameter() { return true; }, getProgramParameter() { return true; }, getUniformLocation(_program, name) { return name; },
    checkFramebufferStatus() { return this.FRAMEBUFFER_COMPLETE; },
    bindBuffer(_kind, buffer) { assert.equal(this.busy, false, 'No command/upload may queue behind an unfinished render'); this.boundBuffer = buffer; },
    bufferData(_kind, size) { assert.equal(this.busy, false); this.buffers.set(this.boundBuffer, size); },
    bufferSubData(_kind, _offset, data) {
      assert.equal(this.busy, false); this.buffers.set(this.boundBuffer, data.slice());
      if (data instanceof Uint8Array) this.uploads.push(data.slice());
    },
    vertexAttribPointer(location) { assert.equal(this.busy, false); if (location === 2) this.currentParticleBuffer = this.boundBuffer; },
    texStorage2D(_target, _levels, _format, width, height) { assert.equal(this.busy, false); this.targets.push({ width, height }); },
    uniform1f(name, value) { assert.equal(this.busy, false); this.uniforms.set(name, value); },
    drawArrays(mode, _first, count) {
      assert.equal(this.busy, false);
      if (mode === this.POINTS) {
        const data = this.buffers.get(this.currentParticleBuffer);
        this.draws.push({ count, sequence: data[0] | data[1] << 8, span: this.uniforms.get('u_spanMyr'), alpha: this.uniforms.get('u_alpha') });
      }
    },
  };
  return new Proxy(target, { get(object, key) {
    if (key in object) return object[key];
    if (/^[A-Z_0-9]+$/.test(key)) return object[key] = next++;
    if (key.startsWith('create')) return () => { assert.equal(object.busy, false); return { id: next++ }; };
    return () => { assert.equal(object.busy, false, `${key} queued while GPU fence was busy`); };
  } });
}

function fixture() {
  const original = new Map(), gl = fakeGl(), frames = new Map(), workers = [], errors = [], stats = [], blobs = [];
  let clock = 0, frameId = 0;
  const canvas = new EventTarget();
  Object.assign(canvas, { id: '', width: 800, height: 600, style: {},
    getContext(_kind, options) { this.contextOptions = options; return gl; },
    getBoundingClientRect() { return { width: 800, height: 600, left: 0, top: 0 }; },
    setAttribute() {}, remove() { this.removed = true; },
    toBlob(callback) { assert.equal(gl.busy, false, 'PNG readback waits for its completed render'); blobs.push({ callback, sequence: gl.draws.at(-1)?.sequence }); },
  });
  const base = { width: 800, height: 600, style: { display: '' }, insertAdjacentElement() {} };
  const doc = new EventTarget();
  Object.assign(doc, { hidden: false, getElementById: id => id === 'preview-canvas' ? base : null, querySelectorAll: () => [], createElement: () => canvas });
  const win = new EventTarget();
  Object.assign(win, { location: { search: '', protocol: 'http:', host: 'fixture.test' }, localStorage: { getItem: () => null }, devicePixelRatio: 1,
    requestAnimationFrame(callback) { frames.set(++frameId, callback); return frameId; }, cancelAnimationFrame(id) { frames.delete(id); },
  });
  win.addEventListener('galaxy-viewer-error', () => errors.push('renderer error'));
  win.addEventListener('galaxy-render-stats', event => stats.push(event.detail));
  class Worker {
    constructor() { workers.push(this); }
    postMessage(data, transfer) {
      if (data instanceof ArrayBuffer) {
        assert.equal(transfer[0], data);
        structuredClone(data, { transfer: [data] }); // detach immediately, like the browser worker pool
      }
    }
    terminate() { this.terminated = true; }
  }
  const globals = { window: win, document: doc, CustomEvent: DetailEvent, performance: { now: () => clock }, Worker, WebSocket: class {},
    ResizeObserver: class { observe() {} disconnect() {} },
  };
  for (const [key, value] of Object.entries(globals)) { original.set(key, Object.getOwnPropertyDescriptor(globalThis, key)); Object.defineProperty(globalThis, key, { value, writable: true, configurable: true }); }
  boot('preview-canvas', 'fixture');
  return { gl, canvas, frames, workers, errors, stats, blobs,
    frame(sequence, { count = 2, generation = 0, time = sequence } = {}) {
      const buffer = new ArrayBuffer(META_BYTES + count * 16), view = new DataView(buffer);
      view.setFloat64(0, time, true); view.setUint32(8, count, true); view.setBigUint64(16, BigInt(sequence), true); view.setUint32(24, generation, true);
      for (let i = 0; i < 3; i++) view.setFloat32(32 + 12 + i * 4, 1, true);
      for (let i = 0; i < count; i++) { view.setUint16(META_BYTES + i * 16, sequence, true); view.setUint8(META_BYTES + i * 16 + 14, 1); }
      workers.at(-1).onmessage({ data: buffer }); assert.equal(buffer.byteLength, 0, 'Worker buffer is immediately recycled/detached');
    },
    tick(time) { clock = time; const entry = frames.entries().next().value; if (entry) { frames.delete(entry[0]); entry[1](time); } },
    signal() { gl.ready = true; },
    visibility(hidden) { doc.hidden = hidden; doc.dispatchEvent(new Event('visibilitychange')); },
    capture() { return new Promise(resolve => win.dispatchEvent(new DetailEvent('galaxy-capture', { detail: { done: resolve } }))); },
    camera() { win.dispatchEvent(new DetailEvent('galaxy-camera', { detail: { view: 'top' } })); },
    lose() { gl.lost = true; gl.busy = false; canvas.dispatchEvent(new Event('webglcontextlost', { cancelable: true })); },
    cleanup() { shutdown(); for (const [key, descriptor] of original) { if (descriptor) Object.defineProperty(globalThis, key, descriptor); else delete globalThis[key]; } },
  };
}

test('Galaxy bounds outstanding GPU work and copies only its latest waiting frame before worker recycling', () => {
  const f = fixture();
  try {
    f.frame(1); assert.equal(f.gl.uploads.length, 0, 'Frame ingestion is CPU-only'); f.tick(16);
    assert.equal(f.gl.draws.at(-1).sequence, 1); assert.deepEqual(f.errors, []);
    for (let i = 2; i <= 200; i++) f.frame(i);
    f.frame(199); f.tick(32); f.tick(2000);
    assert.equal(f.gl.uploads.length, 1); assert.equal(f.gl.draws.length, 1); assert.equal(f.frames.size, 1);
    f.signal(); f.tick(2016);
    assert.equal(f.gl.uploads.length, 2); assert.equal(f.gl.draws.at(-1).sequence, 200);
    assert.equal(f.stats.at(-1).simTime, 200);
    assert(f.gl.targets.some(target => target.width === 400), 'A seconds-long completed render promptly reduces only render resolution');
    assert(f.gl.waits.every(wait => wait[1] === 0 && wait[2] === 0)); assert.deepEqual(f.errors, []);
  } finally { f.cleanup(); }
});

test('pending generation/budget changes reset interpolation without uploading or resizing busy GPU buffers', () => {
  const f = fixture();
  try {
    f.frame(1, { time: 42 }); f.tick(16);
    f.frame(2, { generation: 1, count: 7, time: 42 }); f.frame(3, { generation: 2, count: 1, time: 42 });
    f.tick(32); assert.equal(f.gl.uploads.length, 1);
    f.signal(); f.tick(48); assert.deepEqual(f.gl.draws.at(-1), { count: 1, sequence: 3, span: 0, alpha: 1 });
    f.signal(); f.tick(2000); f.signal(); f.tick(2016);
    assert.equal(f.frames.size, 0, 'Paused, settled views stop requesting frames after the last fence');
    const count = f.gl.draws.length; f.camera(); f.tick(2032); assert.equal(f.gl.draws.length, count + 1);
    assert.deepEqual(f.errors, []);
  } finally { f.cleanup(); }
});

test('empty frame uploads also respect GPU completion before a later nonempty replacement', () => {
  const f = fixture();
  try {
    f.frame(1, { count: 0 }); f.tick(16); assert.equal(f.gl.busy, true); assert.equal(f.gl.draws.length, 0);
    f.frame(2); f.tick(32); assert.equal(f.gl.uploads.length, 1);
    f.signal(); f.tick(48); assert.equal(f.gl.draws.at(-1).sequence, 2); assert.deepEqual(f.errors, []);
  } finally { f.cleanup(); }
});

test('Galaxy PNG capture pins the requested field, waits for GPU completion and cannot be starved by a stream', async () => {
  const f = fixture();
  try {
    assert.equal(f.canvas.contextOptions.preserveDrawingBuffer, true);
    f.frame(1); f.tick(16); f.frame(2); const captured = f.capture(); f.tick(32); assert.equal(f.blobs.length, 0);
    f.signal(); f.tick(48); assert.deepEqual(f.gl.draws.at(-1), { count: 2, sequence: 2, span: 0, alpha: 1 }); assert.equal(f.blobs.length, 0);
    for (let i = 3; i <= 200; i++) f.frame(i);
    const uploads = f.gl.uploads.length; f.signal(); f.tick(64);
    assert.equal(f.blobs.length, 1); assert.equal(f.blobs[0].sequence, 2); assert.equal(f.gl.uploads.length, uploads);
    f.tick(80); assert.equal(f.gl.uploads.length, uploads, 'PNG encoding retains its completed framebuffer');
    f.blobs[0].callback({ png: true }); assert.deepEqual(await captured, { png: true });
    f.tick(96); assert.equal(f.gl.uploads.length, uploads + 1); assert.equal(f.stats.at(-1).simTime, 200);
    const staleView = f.capture(); f.camera(); assert.equal(await staleView, null);
    assert.deepEqual(f.errors, []);
  } finally { f.cleanup(); }
});

test('hidden time does not enter GPU quality feedback and stale capture callbacks cannot survive disposal', async () => {
  const f = fixture();
  try {
    f.frame(1); f.tick(16); const capture = f.capture(); f.visibility(true); assert.equal(await capture, null);
    assert.equal(f.frames.size, 0); f.tick(90000);
    f.visibility(false); f.frame(2); f.signal(); f.tick(90016);
    assert.equal(f.gl.draws.at(-1).sequence, 2); assert(!f.gl.targets.some(target => target.width === 400), 'Hidden scheduling gaps do not reduce quality');
    const pending = f.capture(); f.signal(); f.tick(90032); f.signal(); f.tick(90048);
    assert.equal(f.blobs.length, 1); shutdown(); assert.equal(await pending, null);
    f.blobs[0].callback({ stale: true }); assert.equal(f.frames.size, 0); assert(f.workers.at(-1).terminated);
    assert.deepEqual(f.errors, []);
  } finally { f.cleanup(); }
});

test('Galaxy fence failure or context loss stops future work, cancels captures and signals fallback once', async () => {
  for (const contextLoss of [false, true]) {
    const f = fixture();
    try {
      f.frame(1); f.tick(16); const capture = f.capture();
      if (contextLoss) f.lose(); else { f.gl.waitFailure = true; f.tick(32); }
      assert.equal(await capture, null); assert.equal(f.frames.size, 0); assert.equal(f.gl.draws.length, 1);
      assert.equal(f.errors.length, 1); assert(f.workers.at(-1).terminated);
      shutdown(); shutdown(); assert.equal(f.errors.length, 1);
    } finally { f.cleanup(); }
  }
});
