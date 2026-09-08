import test from 'node:test';
import assert from 'node:assert/strict';
import { createSurfacePass } from '../crates/sim-server/static/lab/surface.mjs';

function mockGl({ float = true, complete = true } = {}) {
  let next = 0;
  const allocations = [], deleted = [], bindings = [];
  const gl = { FRAMEBUFFER_COMPLETE: 36053, RGBA32F: 34836,
    getExtension: () => float ? {} : null,
    getUniformLocation: (_program, name) => name,
    createVertexArray: () => ++next, createFramebuffer: () => ++next,
    createTexture: () => ++next, createRenderbuffer: () => ++next, createSampler: () => ++next,
    checkFramebufferStatus: () => complete ? 36053 : 0,
    texImage2D: (...args) => allocations.push({ format: args[2], width: args[3], height: args[4] }),
    bindFramebuffer: (_target, value) => bindings.push(value),
  };
  for (const name of ['deleteTexture', 'deleteFramebuffer', 'deleteRenderbuffer', 'deleteVertexArray', 'deleteProgram', 'deleteSampler']) gl[name] = value => deleted.push({ name, value });
  for (const name of ['bindRenderbuffer', 'renderbufferStorage', 'bindTexture', 'texParameteri', 'framebufferTexture2D', 'framebufferRenderbuffer', 'viewport', 'clearColor', 'clear', 'enable', 'disable', 'depthMask', 'bindVertexArray', 'useProgram', 'activeTexture', 'uniform1i', 'uniform1f', 'uniform2f', 'uniformMatrix4fv', 'drawArrays', 'samplerParameteri', 'bindSampler']) gl[name] = () => {};
  return { gl, allocations, deleted, bindings };
}

test('surface capability absence allocates nothing and leaves particle rendering available', () => {
  const state = mockGl({ float: false }); let compiled = false;
  assert.equal(createSurfacePass(state.gl, () => { compiled = true; }), null);
  assert.equal(compiled, false); assert.deepEqual(state.allocations, []);
});

test('surface targets are bounded, reused, resized and disposed exactly once', () => {
  const state = mockGl(); let program = 100, depthDraws = 0;
  const surface = createSurfacePass(state.gl, () => ++program);
  const options = { canvasWidth: 8000, canvasHeight: 4000, projection: new Float32Array(16), radius: 0.001, material: 'milk', drawDepth: () => depthDraws++ };
  surface.render(options); surface.render(options);
  assert.equal(state.allocations.length, 3); assert.equal(depthDraws, 2);
  assert(state.allocations.every(item => item.width <= 1024 && item.height <= 1024 && item.format === state.gl.RGBA32F));
  assert.equal(state.bindings.at(-1), null);
  surface.render({ ...options, canvasWidth: 500, canvasHeight: 500 });
  assert.equal(state.allocations.length, 6); assert.equal(state.deleted.filter(item => item.name === 'deleteTexture').length, 3);
  surface.dispose(); const count = state.deleted.length; surface.dispose(); assert.equal(state.deleted.length, count);
  assert.equal(state.deleted.filter(item => item.name === 'deleteTexture').length, 6);
  assert.equal(state.deleted.filter(item => item.name === 'deleteFramebuffer').length, 6);
});

test('surface incomplete framebuffer failures free partial targets and restore the default framebuffer', () => {
  const state = mockGl({ complete: false }), surface = createSurfacePass(state.gl, () => 1);
  assert.throws(() => surface.render({ canvasWidth: 400, canvasHeight: 300 }), /framebuffer/);
  assert.equal(state.deleted.filter(item => item.name === 'deleteTexture').length, 1);
  assert.equal(state.deleted.filter(item => item.name === 'deleteRenderbuffer').length, 1);
  assert.equal(state.bindings.at(-1), null); surface.dispose();
});
