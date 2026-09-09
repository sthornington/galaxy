import test from 'node:test';
import assert from 'node:assert/strict';
import { createRenderer } from '../crates/sim-server/static/singularity/paper-renderer.mjs';
import { scales } from '../crates/sim-server/static/singularity/paper-model.mjs';

function fixture() {
  let id = 100, nextRaf = 0;
  const callbacks = new Map(), canvasListeners = new Map(), documentListeners = new Map(), originals = new Map();
  const errors = [], presented = [];
  const gl = new Proxy({ busy: false, ready: false, fail: false, uploads: [], heads: [], state: {}, deleted: [],
    getShaderParameter() { return true; }, getProgramParameter() { return true; },
    getUniformLocation(_program, name) { return { name }; },
    uniform1f(at, value) { this.state[at.name] = value; }, uniform1i(at, value) { this.state[at.name] = value; },
    bindBuffer(_kind, buffer) { assert(!this.busy); this.bound = buffer; },
    bufferData(_kind, data) { assert(!this.busy); this.uploads.push(data); },
    drawArraysInstanced() { assert(!this.busy); if (this.state.uHeads === 1 && this.state.uGuide === 0) this.heads.push(this.state.uAlpha); },
    fenceSync() { assert(!this.busy); this.busy = true; return { id: id++ }; },
    clientWaitSync(_fence, flags, timeout) { assert.equal(flags, 0); assert.equal(timeout, 0); return this.fail ? this.WAIT_FAILED : this.ready ? this.CONDITION_SATISFIED : this.TIMEOUT_EXPIRED; },
    deleteSync(fence) { this.deleted.push(fence); this.busy = false; this.ready = false; },
  }, { get(target, key) { if (key in target) return target[key]; if (/^[A-Z_0-9]+$/.test(key)) return target[key] = id++; if (key.startsWith('create')) return () => ({ id: id++ }); return () => {}; } });
  const canvas = { width: 0, height: 0, clientHeight: 600,
    getContext() { return gl; }, getBoundingClientRect() { return { width: 1000, height: 600 }; },
    addEventListener(name, fn) { canvasListeners.set(name, fn); }, removeEventListener(name) { canvasListeners.delete(name); } };
  const document = { hidden: false, addEventListener(name, fn) { documentListeners.set(name, fn); }, removeEventListener(name) { documentListeners.delete(name); } };
  const globals = { document, devicePixelRatio: 1,
    requestAnimationFrame(fn) { callbacks.set(++nextRaf, fn); return nextRaf; }, cancelAnimationFrame(id) { callbacks.delete(id); },
    ResizeObserver: class { observe() {} disconnect() {} } };
  for (const [key, value] of Object.entries(globals)) { originals.set(key, Object.getOwnPropertyDescriptor(globalThis, key)); Object.defineProperty(globalThis, key, { value, writable: true, configurable: true }); }
  const renderer = createRenderer(canvas, { onError: error => errors.push(error), onPresented: frame => presented.push(frame) });
  return { renderer, gl, errors, presented, callbacks,
    tick(now, completed = false) { gl.ready = completed; const item = callbacks.entries().next().value; if (item) { callbacks.delete(item[0]); item[1](now); } },
    hidden(value) { document.hidden = value; documentListeners.get('visibilitychange')(); },
    lose() { gl.busy = false; canvasListeners.get('webglcontextlost')({ preventDefault() {} }); },
    restore() { canvasListeners.get('webglcontextrestored')(); },
    cleanup() { renderer.dispose(); for (const [key, value] of originals) if (value) Object.defineProperty(globalThis, key, value); else delete globalThis[key]; } };
}

function frame(s, extra = {}) {
  const physical = scales(s, 1e-8, 1e18), records = new Float32Array(16 * 8);
  for (let j = 0; j < 16; j++) records.set([1 + s + j / 16, 0, s, -1, .5, 13, j / 32, 1], j * 8);
  return { s, h: 1e-8, Lambda: 1e18, radial_scale: physical.radial, axial_scale: physical.axial, requested_count: 256,
    paths: 1, ids: [0], vertices_per_line: 16, records, animate: true, presentationEpoch: 1, presentationMs: 100, ...extra };
}

test('slow GPU must present intermediate and endpoint before replacing with latest pending frame', () => {
  const f = fixture();
  try {
    f.renderer.pushFrame(frame(0)); f.tick(0); f.tick(200, true);
    f.renderer.pushFrame(frame(1)); f.tick(210); assert.equal(f.gl.heads.at(-1), 0);
    const uploads = f.gl.uploads.length;
    for (let i = 2; i <= 20; i++) f.renderer.pushFrame(frame(i));
    f.tick(300); assert.equal(f.gl.uploads.length, uploads);
    f.tick(710, true); assert.equal(f.gl.heads.at(-1), .5); assert.equal(f.gl.uploads.length, uploads);
    f.tick(1210, true); assert.equal(f.gl.heads.at(-1), 1); assert.equal(f.gl.uploads.length, uploads);
    assert(!f.presented.some(p => p.s === 1 && p.interpolation_alpha === 1), 'Submission alone is not completion');
    f.tick(1710, true);
    assert(f.presented.some(p => p.s === 1 && p.interpolation_alpha === 1));
    assert.equal(f.gl.uploads.length, uploads + 2, 'Upload only the newest queued geometry after completion');
    assert.equal(f.gl.heads.at(-1), 0); assert.equal(f.callbacks.size, 1); assert.deepEqual(f.errors, []);
  } finally { f.cleanup(); }
});

test('pause and scrub epochs interrupt a blend without waiting through obsolete intermediate targets', () => {
  const f = fixture();
  try {
    f.renderer.pushFrame(frame(0)); f.tick(0); f.tick(20, true);
    f.renderer.pushFrame(frame(1)); f.tick(30);
    f.renderer.configure({ animate: false }); f.renderer.pushFrame(frame(.2, { animate: false, presentationEpoch: 2 }));
    f.tick(500, true); assert.equal(f.gl.heads.at(-1), 1);
    f.tick(1000, true); assert.equal(f.presented.at(-1).s, .2); assert.equal(f.presented.at(-1).presentationEpoch, 2);
    assert.equal(f.callbacks.size, 0);
  } finally { f.cleanup(); }
});

test('hidden gaps do not advance interpolation and context loss invalidates old completion', () => {
  const f = fixture();
  try {
    f.renderer.pushFrame(frame(0)); f.tick(0); f.tick(20, true); f.renderer.pushFrame(frame(1)); f.tick(30);
    f.hidden(true); assert.equal(f.callbacks.size, 0); f.hidden(false); f.tick(10000, true);
    assert.equal(f.gl.heads.at(-1), 0, 'Hidden elapsed time is not interpolation progress');
    const count = f.presented.length; f.lose(); f.restore(); f.tick(10020); assert.equal(f.gl.heads.at(-1), 1);
    assert.equal(f.presented.length, count); f.tick(10040, true); assert.equal(f.presented.at(-1).s, 1);
  } finally { f.cleanup(); }
});
