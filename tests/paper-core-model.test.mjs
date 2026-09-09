import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { scales, advanceTimeline, decodeFrame, packPresentation, canInterpolate, colorRange, createLatestFrames, STRIDE } from '../crates/sim-server/static/singularity/paper-model.mjs';

function fixture({ s = .1, overrides = {}, mutate } = {}) {
  const h = 1e-8, Lambda = 1e18, j0 = .05, physical = scales(s, h, Lambda), count = 256, v = 16;
  const cohort = Math.floor(s / .25), first = Math.max(0, cohort - 7), n = (cohort - first + 1) * 32;
  const ids = Array.from({ length: n }, (_, i) => (first + Math.floor(i / 32)) * 1024 + i % 32);
  const birth = ids.map(id => Math.floor(id / 1024) * .25), start = birth.map(b => Math.max(b, s - .5));
  const metadata = { version: 1, model: 'paper_inner_core', backend: 'cuda', full_corrected_ns: false,
    s, h, Lambda, j0, tau: physical.tau, radial_scale: physical.radial, axial_scale: physical.axial, compute_ms: 1,
    axis_eulerian_uz: j0 * Math.exp((.5 + h) * s), axis_eulerian_log10_abs_uz: Math.log10(j0) + (.5 + h) * s / Math.LN10,
    axis_axial_growth_ratio: Math.exp((.5 + h) * s),
    paths: n, lines: n, vertices_per_line: v, requested_count: count, valid_vertices: n * v, exited_paths: 0,
    ids, birth_s: birth, trail_start_s: start, line_flags: Array(n).fill(0),
    cohort_interval: .25, cohort_lifetime: 2, trail_window: .5, integration_step_s: 1 / 256,
    integration: 'rk4_material_paper_similarity_log_clock', quantity_epoch: 'historical_sample_time', ...overrides };
  const raw = new TextEncoder().encode(JSON.stringify(metadata)), length = Math.ceil(raw.length / 4) * 4;
  const buffer = new ArrayBuffer(8 + length + n * v * 32), header = new DataView(buffer);
  header.setUint32(0, 0x31464350, true); header.setUint32(4, length, true);
  new Uint8Array(buffer, 8, length).fill(32); new Uint8Array(buffer, 8, raw.length).set(raw);
  const records = new Float32Array(buffer, 8 + length);
  for (let line = 0; line < n; line++) for (let j = 0; j < v; j++) records.set([line / n, 0, j / v, -1, j / v - .5, 13,
    start[line] + (s - start[line]) * j / (v - 1) - birth[line], 1], (line * v + j) * 8);
  mutate?.(records, header); return buffer;
}

test('PCF1 current model/physical scales/cohorts validate through finite S80', () => {
  for (const s of [0, .1, 1.99, 2, 80]) { const f = decodeFrame(fixture({ s })); assert.equal(f.s, s); assert.equal(f.heads, f.paths); assert(f.tau > 0); }
  assert.equal(advanceTimeline(79.99, 1, 4), 80); assert.equal(advanceTimeline(80, 1, .25), 80);
  for (const s of [-1, 81, NaN]) assert.throws(() => scales(s, 1e-8, 1e18));
});

test('PCF1 rejects malformed, misqualified, nonfinite and stale historical metadata', () => {
  for (const overrides of [{ model: 'gaussian_core_illustration' }, { full_corrected_ns: true }, { tau: 1 }, { radial_scale: 1 },
    { axis_eulerian_uz: 2 }, { axis_eulerian_log10_abs_uz: 2 }, { requested_count: 257 }, { valid_vertices: 3 }, { exited_paths: 1 },
    { ids: Array(32).fill(0) }, { line_flags: Array(32).fill(2) }, { trail_start_s: Array(32).fill(.2) },
    { integration: 'illustration' }, { quantity_epoch: 'current' }]) assert.throws(() => decodeFrame(fixture({ overrides })));
  for (const [at, value] of [[0, NaN], [2, 65], [3, Infinity], [6, 4], [7, .5], [7, 0]]) assert.throws(() => decodeFrame(fixture({ mutate: r => { r[at] = value; } })));
  assert.throws(() => decodeFrame(fixture().slice(0, -4)));
  assert.throws(() => decodeFrame(fixture({ mutate: (_, h) => h.setUint32(4, 7, true) })));
});

function presentation(s, ids = [0, 1]) {
  const f = decodeFrame(fixture({ s: .1 })), physical = scales(s, f.h, f.Lambda);
  const records = new Float32Array(ids.length * 16 * 8);
  for (let i = 0; i < ids.length; i++) for (let j = 0; j < 16; j++) {
    const a = (i * 16 + j) * 8;
    records.set([(1 + ids[i] + j / 32) / (physical.radial * Math.sqrt(f.Lambda)), .1 / (physical.radial * Math.sqrt(f.Lambda)), .3 / physical.axial, -1, .2, 13, 0, 1], a);
  }
  return { ...f, s, ids, paths: ids.length, radial_scale: physical.radial, axial_scale: physical.axial, records, animate: true, presentationEpoch: 1 };
}

test('packing restores world coordinates before interpolation and preserves current heads', () => {
  const old = presentation(0), next = presentation(1);
  const p = packPresentation(old, next); assert(p.interpolate); assert.equal(p.matchedHeads, 2);
  for (let i = 0; i < 6; i++) assert(Math.abs(p.heads[i] - p.heads[i + 6]) < 2e-7);
  assert(Math.abs(p.heads[0] - (1 + 15 / 32)) < 2e-7);
  assert.equal(p.segments.length, 2 * 15 * STRIDE);
});

test('births, retired paths and invalid vertices cannot connect across material identities', () => {
  const old = presentation(0, [1, 2]), next = presentation(1, [2, 3]);
  const packed = packPresentation(old, next); assert.equal(packed.matchedHeads, 1);
  assert.equal(packed.heads[24], 1); assert.equal(packed.heads[STRIDE + 24], 0);
  next.records[15 * 8 + 7] = 0;
  const retired = packPresentation(old, next); assert.equal(retired.heads.length, STRIDE); assert.equal(retired.segments.length, 29 * STRIDE);
  for (const change of [{ s: 0 }, { animate: false }, { presentationEpoch: 2 }, { requested_count: 1024 }, { table: { binary_sha256: 'changed' } }]) assert.equal(canInterpolate(old, { ...next, ...change }), false);
});

test('colors distinguish signed historical axial field and fixed logarithmic magnitudes', () => {
  const f = presentation(0); assert(colorRange(f, 'axial').min < 0);
  for (const field of ['speed', 'pressure']) assert.deepEqual(colorRange(f, field), colorRange(presentation(1), field));
  assert.match(colorRange(f, 'pressure').caption, /negative/);
});

test('continuous submits do not starve an in-flight completed frame; seek/dispose invalidate', async () => {
  const scheduled = [], calls = [], frames = [];
  const manager = createLatestFrames({ timers: { setTimeout: f => { scheduled.push(f); return f; }, clearTimeout: f => { const i = scheduled.indexOf(f); if (i >= 0) scheduled.splice(i, 1); } },
    request: (value, signal) => new Promise(resolve => calls.push({ value, signal, resolve })), onFrame: f => frames.push(f), onError: error => { throw error; } });
  manager.submit(0); scheduled.shift()(); manager.submit(1); manager.submit(2); calls[0].resolve(0); await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(frames, [0]); scheduled.shift()(); assert.equal(calls[1].value, 2);
  manager.submit(3, { interrupt: true }); assert(calls[1].signal.aborted); calls[1].resolve(2); await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(frames, [0]); scheduled.shift()(); manager.dispose(); calls[2].resolve(3); await new Promise(resolve => setImmediate(resolve)); assert.deepEqual(frames, [0]);
});

test('landing shell selects the computed field without changing legacy assets', async () => {
  const html = await readFile(new URL('../crates/sim-server/static/singularity/index.html', import.meta.url), 'utf8');
  assert.match(html, /paper-app\.mjs/); assert.match(html, /corrections incomplete/); assert.match(html, /2\.36945/); assert.match(html, /max="80"/);
  assert.doesNotMatch(html, /src="\/singularity\/app\.mjs"/);
  for (const id of ['play', 'reset', 'view-mode', 'color-field', 'singularity-canvas']) assert(html.includes(`id="${id}"`));
});
