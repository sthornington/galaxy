import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { H, MAX_S, modelScales, analyticModelEnergy, advanceTimeline, viewScale, decodeFrame, packSegments, createLatestFrames, packPresentation, canInterpolate, colorMaximum } from '../crates/sim-server/static/singularity/model.mjs';

function fixture(overrides = {}, mutate) {
  const scales = modelScales(2), lines = 8, vertices = 16;
  const metadata = { version: 1, model: 'gaussian_core_illustration', backend: 'cuda', s: scales.s, tau: scales.tau, lr: scales.lr, lz: scales.lz,
    velocity_scale: scales.velocityScale, omega_scale: scales.velocityScale / scales.lr, kinetic_energy: analyticModelEnergy(2),
    max_speed: scales.velocityScale * .5, max_vorticity: scales.velocityScale / scales.lr * .25,
    lines, vertices_per_line: vertices, truncated_lines: 0, compute_ms: 1, ...overrides };
  const bytes = new TextEncoder().encode(JSON.stringify(metadata)), size = Math.ceil(bytes.length / 4) * 4;
  const buffer = new ArrayBuffer(8 + size + lines * vertices * 32), header = new DataView(buffer);
  header.setUint32(0, 0x31584753, true); header.setUint32(4, size, true);
  new Uint8Array(buffer, 8, size).fill(32); new Uint8Array(buffer, 8, bytes.length).set(bytes);
  const records = new Float32Array(buffer, 8 + size);
  for (let i = 0; i < lines * vertices; i++) records.set([i % vertices / vertices, Math.floor(i / vertices) / lines, 0, 1, 0, 0, .5, .25], i * 8);
  mutate?.(records, header); return buffer;
}

function pathFixture(overrides = {}, mutate) {
  return fixture({ geometry: 'material_pathlines', tangent_space: 'world', quantity_epoch: 'historical_sample_time',
    integration: 'rk4_physical_pathline_log_clock', integration_step_s: .0078125, cohort_interval: .25, cohort_lifetime: 3, trail_window: .6,
    requested_count: 96, seeds_per_cohort: 8, rescaled_bounds: [-32, -32, -32, 32, 32, 32],
    ids: Array.from({ length: 8 }, (_, i) => i), birth_s: Array(8).fill(1), trail_start_s: Array(8).fill(1.4), ...overrides },
  (records, header) => { header.setUint32(0, 0x31504753, true); mutate?.(records, header); });
}

test('SGP1 validates material identities, historical epochs, integration and its distinct coordinate bound', () => {
  const frame = decodeFrame(pathFixture({}, records => { records[0] = 8; }));
  assert.equal(frame.geometry, 'material_pathlines'); assert.equal(frame.records[0], 8); assert.equal(frame.lines, 8); assert.equal(frame.requested_count, 96);
  for (const overrides of [{ ids: Array(8).fill(1) }, { ids: [1] }, { requested_count: 97 }, { seeds_per_cohort: 9 }, { birth_s: Array(8).fill(2.1) },
    { trail_start_s: Array(8).fill(1) }, { tangent_space: 'core' }, { quantity_epoch: 'current' }, { integration_step_s: .1 }, { cohort_lifetime: 4 },
    { rescaled_bounds: [-64, -64, -64, 64, 64, 64] }]) assert.throws(() => decodeFrame(pathFixture(overrides)));
  assert.throws(() => decodeFrame(pathFixture({}, records => { records[0] = 32.01; })));
  const packet = pathFixture(); assert.throws(() => decodeFrame(packet.slice(0, -4)));
});

function presentationFrame(s, ids) {
  const scales = modelScales(s), records = new Float32Array(ids.length * 16 * 8);
  ids.forEach((id, line) => { for (let j = 0; j < 16; j++) { const at = (line * 16 + j) * 8;
    records[at] = (id + j / 16) / scales.lr; records[at + 1] = .2 / scales.lr; records[at + 2] = .3 / scales.lz;
    records[at + 6] = 2 / scales.velocityScale; records[at + 7] = 3 / (scales.velocityScale / scales.lr);
  } });
  return { ...scales, geometry: 'material_pathlines', velocity_scale: scales.velocityScale, omega_scale: scales.velocityScale / scales.lr,
    ids, lines: ids.length, vertices_per_line: 16, records, requested_count: 96, presentationEpoch: 1, animate: true };
}

test('dye interpolation matches stable IDs, never bridges births/retirements, and uses final history samples for heads', () => {
  const old = presentationFrame(1, [1, 2]), next = presentationFrame(1.1, [2, 3]);
  const packed = packPresentation(old, next); assert.equal(packed.interpolate, true); assert.equal(packed.matched, 1);
  assert.equal(packed.heads.length, 42); assert.equal(packed.segments.length, 2 * 15 * 21);
  assert.equal(packed.heads[20], 1); assert.equal(packed.heads[41], 0, 'New ID stays hidden until its snapshot, not connected to retired ID 1');
  assert(Math.abs(packed.heads[0] - (2 + 15 / 16)) < 1e-6); assert(Math.abs(packed.heads[10] - packed.heads[0]) < 1e-6);
  assert(Math.abs(packed.segments[0] - 2) < 1e-6); assert(Math.abs(packed.segments[10] - 2) < 1e-6);
});

test('world-coordinate interpolation does not shrink historical positions a second time', () => {
  const old = presentationFrame(0, [1]), next = presentationFrame(2, [1]);
  const { heads } = packPresentation(old, next);
  for (let i = 0; i < 10; i++) assert(Math.abs(heads[i] - heads[i + 10]) < 1e-6);
});

test('scrub, count, mode, epoch and pause boundaries never interpolate incompatible trajectories', () => {
  const old = presentationFrame(1, [1]), next = presentationFrame(2, [1]);
  assert(canInterpolate(old, next));
  for (const change of [{ s: .5 }, { s: 1 }, { animate: false }, { presentationEpoch: 2 }, { requested_count: 384 }, { vertices_per_line: 32 }, { geometry: 'instantaneous_streamlines' }]) assert.equal(canInterpolate(old, { ...next, ...change }), false);
});

test('fixed absolute logarithmic color windows do not silently renormalize growing field strength', () => {
  for (const field of ['speed', 'vorticity']) assert.equal(colorMaximum({ sampledSpeed: 1, sampledVorticity: 2 }, field, 'absolute'), colorMaximum({ sampledSpeed: 50, sampledVorticity: 90 }, field, 'absolute'));
  assert.equal(colorMaximum({ sampledSpeed: 50 }, 'speed', 'relative'), 50);
});

test('model scales remain finite and playback stops without wrapping at the declared cutoff', () => {
  assert.equal(H, .005); assert.equal(modelScales(0).tau, 1);
  const final = modelScales(MAX_S); assert(final.tau > 0 && final.time < 1); assert(final.lr < .003); assert(final.lz > final.lr);
  assert.equal(advanceTimeline(11.95, .1, 1), MAX_S); assert.equal(advanceTimeline(MAX_S, 10, 2), MAX_S);
  for (const value of [NaN, Infinity, -1, 12.001]) assert.throws(() => modelScales(value));
  assert.throws(() => advanceTimeline(0, -1, 1)); assert.throws(() => advanceTimeline(0, 1, 0));
});

test('whole-profile analytic model energy includes both terms and decreases independently of peak scaling', () => {
  assert.equal(analyticModelEnergy(0), Math.PI ** 1.5 * (5 / 8 + 3 / 32));
  for (let s = 1; s <= MAX_S; s++) { assert(analyticModelEnergy(s) < analyticModelEnergy(s - 1)); assert(modelScales(s).velocityScale > modelScales(s - 1).velocityScale); }
});

test('core-following view uses isotropic magnification and preserves axial elongation', () => {
  const frame = modelScales(12), world = viewScale(frame, 'world'), followed = viewScale(frame, 'core');
  for (let i = 0; i < 3; i++) assert(Math.abs(followed[i] / world[i] - 1 / frame.lr) < 1e-10);
  assert(followed[2] > 1); assert.throws(() => viewScale(frame, 'anisotropic'));
});

test('SGX1 decoding validates actual records and never connects independent streamlines', () => {
  const frame = decodeFrame(fixture()); assert.equal(frame.records.length, 8 * 16 * 8);
  assert.equal(frame.sampledSpeed, frame.max_speed); assert.equal(frame.sampledVorticity, frame.max_vorticity);
  const segments = packSegments(frame); assert.equal(segments.length, 8 * 15 * 10);
  assert.equal(segments[15 * 10], 0); assert.equal(segments[15 * 10 + 1], 1 / 8);
  assert.equal(segments[14 * 10 + 3], 15 / 16);
});

test('SGX1 rejects malformed, inconsistent or unsafe metadata without silently relabeling fields', () => {
  for (const overrides of [{ version: 2 }, { backend: 'fake' }, { s: NaN }, { s: 13 }, { lines: 0 }, { lines: 1025 }, { vertices_per_line: 257 },
    { lr: .9 }, { omega_scale: 1 }, { kinetic_energy: 0 }, { max_speed: 123 }, { max_vorticity: 123 }, { compute_ms: -1 },
    { truncated_lines: 9 }, { truncated_lines: -1 }, { truncated_lines: .5 }, { truncated_lines: undefined }]) assert.throws(() => decodeFrame(fixture(overrides)), JSON.stringify(overrides));
  const good = fixture(); assert.throws(() => decodeFrame(good.slice(0, good.byteLength - 1))); assert.throws(() => decodeFrame(new ArrayBuffer(3)));
  assert.throws(() => decodeFrame(fixture({}, (_, header) => header.setUint32(4, 7, true))));
  assert.throws(() => decodeFrame(fixture({}, (_, header) => header.setUint32(0, 0, true))));
  const oversized = new Uint8Array(good.byteLength + 4); oversized.set(new Uint8Array(good)); assert.throws(() => decodeFrame(oversized.buffer));
});

test('SGX1 rejects nonfinite/out-of-domain positions, nonunit tangents and negative magnitudes', () => {
  for (const [index, value] of [[0, NaN], [2, 3.6], [3, 0], [4, 2], [6, -.1], [7, Infinity]]) assert.throws(() => decodeFrame(fixture({}, records => { records[index] = value; })));
});

function requestHarness() {
  const pending = new Map(), calls = [], shown = [], errors = []; let next = 0;
  const timers = { setTimeout: fn => { pending.set(++next, fn); return next; }, clearTimeout: id => pending.delete(id) };
  const manager = createLatestFrames({ timers, request: (value, signal) => new Promise((resolve, reject) => calls.push({ value, signal, resolve, reject })), onFrame: frame => shown.push(frame), onError: error => errors.push(error) });
  return { manager, calls, shown, errors, run() { const [id, fn] = pending.entries().next().value ?? []; if (fn) { pending.delete(id); fn(); } }, scheduled: () => pending.size };
}
const settled = async () => { await Promise.resolve(); await Promise.resolve(); };

test('slow continuous playback commits completed fields while coalescing all newer requests to one', async () => {
  const h = requestHarness(); h.manager.submit(0); h.run();
  for (let round = 0; round < 5; round++) {
    const call = h.calls.at(-1); h.manager.submit(round * 10 + 1); h.manager.submit(round * 10 + 2); h.manager.submit(round * 10 + 3);
    assert.equal(h.scheduled(), 0, 'No concurrent request launches'); call.resolve(call.value); await settled();
    assert.equal(h.shown.length, round + 1, 'Continuous playback must not starve presentation');
    assert.equal(h.scheduled(), 1); h.run(); assert.equal(h.calls.at(-1).value, round * 10 + 3);
  }
  h.manager.dispose(); assert(h.calls.at(-1).signal.aborted);
});

test('scrub/reset epochs discard obsolete responses and disposal cancels callbacks', async () => {
  const h = requestHarness(); h.manager.submit(1); h.run(); const old = h.calls[0];
  h.manager.submit(9, { interrupt: true }); assert(old.signal.aborted); old.resolve('obsolete'); await settled(); assert.deepEqual(h.shown, []);
  h.run(); h.calls[1].resolve('current'); await settled(); assert.deepEqual(h.shown, ['current']);
  h.manager.submit(12); h.run(); h.manager.cancel(); h.calls[2].reject(Error('cancelled')); await settled(); assert.deepEqual(h.errors, []);
  h.manager.submit(2); h.run(); h.manager.dispose(); h.calls[3].resolve('after-disposal'); await settled(); assert.deepEqual(h.shown, ['current']);
});

test('current errors are reported once and the next request can recover', async () => {
  const h = requestHarness(); h.manager.submit(0); h.run(); h.calls[0].reject(Error('offline')); await settled(); assert.equal(h.errors.length, 1);
  h.manager.submit(1); h.run(); h.calls[1].resolve('recovered'); await settled(); assert.deepEqual(h.shown, ['recovered']); h.manager.dispose();
});

test('current computed-profile landing retains scientific limits, finite cutoff, navigation and visible controls', async () => {
  const html = await readFile(new URL('../crates/sim-server/static/singularity/index.html', import.meta.url), 'utf8');
  assert.match(html, /corrections incomplete/); assert.match(html, /no artificial rotation/); assert.match(html, /smooth forcing are not implemented/);
  assert.match(html, /id="singularity-canvas"/); assert.match(html, /data-studio-module="singularity" href="\/singularity\/"/);
  assert.match(html, /id="model-time"[^>]*max="80"/); assert.match(html, /Computed probe history/); assert.match(html, /logarithmic vertical scale/);
  assert(html.indexOf('id="color-field"') < html.indexOf('id="singularity-canvas"')); assert.match(html, /option[^>]*value="pressure"/);
  assert.match(html, /paper-app\.mjs/); assert.match(html, /2\.36945/);
});

test('streamline core preserves field colors with occlusion rather than additive whitening or warmup degradation', async () => {
  const source = await readFile(new URL('../crates/sim-server/static/singularity/renderer.mjs', import.meta.url), 'utf8');
  assert.match(source, /blendFunc\(gl.ONE, gl.ONE_MINUS_SRC_ALPHA\); gl.enable\(gl.DEPTH_TEST\)/);
  assert.match(source, /if\(alpha<\.001\)discard/);
  assert.match(source, /Math.min\(devicePixelRatio \|\| 1, 1.5\)/);
  assert.doesNotMatch(source, /quality \*=|quality = Math.max|submittedAt/);
  assert.match(source, /clientWaitSync\(fence, 0, 0\)/);
});
