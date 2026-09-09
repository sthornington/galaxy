export const H = 0.005;
export const MAX_S = 12;
export const DISCLAIMER = 'Prescribed divergence-free core illustration. Not the complete paper solution or an independently evolved Navier–Stokes simulation; oscillatory corrections omitted. This field starts with nonzero flow and would require singular forcing near T.';

export function analyticModelEnergy(s) {
  const { tau } = modelScales(s);
  return Math.PI ** 1.5 * ((5 / 8) * tau ** (0.5 - 3 * H) + (3 / 32) * tau ** (0.5 - H));
}

export function modelScales(s) {
  if (!Number.isFinite(s) || s < 0 || s > MAX_S) throw new Error('Model time s must be finite and between 0 and 12.');
  const tau = Math.exp(-s);
  return { s, tau, time: -Math.expm1(-s), lr: Math.sqrt(tau), lz: Math.exp(-s * (0.5 - H)), velocityScale: Math.exp(s * (0.5 + H)) };
}

export function advanceTimeline(s, elapsedSeconds, speed) {
  modelScales(s);
  if (!Number.isFinite(elapsedSeconds) || elapsedSeconds < 0 || !Number.isFinite(speed) || speed <= 0) throw new Error('Invalid playback interval.');
  return Math.min(MAX_S, s + elapsedSeconds * speed);
}

export function viewScale(frame, mode) {
  if (!['world', 'core'].includes(mode)) throw new Error('Unknown camera scale.');
  return mode === 'core' ? [1, 1, frame.lz / frame.lr] : [frame.lr, frame.lr, frame.lz];
}

export function decodeFrame(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 12) throw new Error('Truncated geometry frame.');
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true), paths = magic === 0x31504753;
  if (!paths && magic !== 0x31584753) throw new Error('Unknown geometry packet.');
  const length = view.getUint32(4, true);
  if (length < 4 || length > (paths ? 131072 : 65536) || length % 4 || 8 + length > buffer.byteLength) throw new Error('Invalid streamline metadata length.');
  let metadata;
  try { metadata = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(buffer, 8, length))); }
  catch { throw new Error('Invalid streamline metadata.'); }
  if (metadata.version !== 1 || metadata.model !== 'gaussian_core_illustration' || metadata.backend !== 'cuda') throw new Error('Unsupported streamline model/backend.');
  modelScales(metadata.s);
  for (const key of ['tau', 'lr', 'lz', 'velocity_scale', 'omega_scale']) if (!Number.isFinite(metadata[key]) || metadata[key] <= 0) throw new Error('Invalid model scale: ' + key);
  for (const key of ['kinetic_energy', 'max_speed', 'max_vorticity', 'compute_ms']) if (!Number.isFinite(metadata[key]) || metadata[key] < 0) throw new Error('Invalid model diagnostic: ' + key);
  const { lines, vertices_per_line: vertices } = metadata;
  if (!Number.isSafeInteger(lines) || lines < (paths ? 1 : 8) || lines > (paths ? 1536 : 1024) || !Number.isSafeInteger(vertices) || vertices < 16 || vertices > (paths ? 64 : 256) || lines * vertices > (paths ? 98304 : 131072)) throw new Error('Invalid geometry count.');
  if (paths) {
    if (metadata.geometry !== 'material_pathlines' || metadata.tangent_space !== 'world' || metadata.quantity_epoch !== 'historical_sample_time') throw new Error('Unsupported pathline semantics.');
    if (metadata.integration !== 'rk4_physical_pathline_log_clock' || metadata.integration_step_s !== .0078125 || metadata.cohort_interval !== .25 || metadata.cohort_lifetime !== 3 || metadata.trail_window !== .6) throw new Error('Unsupported material-path integration contract.');
    if (!Number.isSafeInteger(metadata.requested_count) || metadata.requested_count < 12 || metadata.requested_count > 1536 || metadata.requested_count % 12 || lines > metadata.requested_count) throw new Error('Invalid requested dye count.');
    if (metadata.seeds_per_cohort !== metadata.requested_count / 12 || !Array.isArray(metadata.rescaled_bounds) || metadata.rescaled_bounds.join(',') !== '-32,-32,-32,32,32,32') throw new Error('Invalid dye seeding or coordinate bounds.');
    if (!Array.isArray(metadata.ids) || metadata.ids.length !== lines || !metadata.ids.every(id => Number.isSafeInteger(id) && id >= 0) || new Set(metadata.ids).size !== lines) throw new Error('Invalid or repeated tracer identity.');
    for (const key of ['birth_s', 'trail_start_s']) if (!Array.isArray(metadata[key]) || metadata[key].length !== lines || !metadata[key].every(s => Number.isFinite(s) && s >= 0 && s <= metadata.s + 1e-9)) throw new Error('Invalid pathline time: ' + key);
    for (let i = 0; i < lines; i++) if (metadata.trail_start_s[i] + 1e-9 < metadata.birth_s[i] || metadata.s - metadata.birth_s[i] > 3.000001 || metadata.s - metadata.trail_start_s[i] > .600001) throw new Error('Invalid pathline history window.');
  }
  if (buffer.byteLength !== 8 + length + lines * vertices * 32) throw new Error('Truncated or oversized streamline records.');
  const scales = modelScales(metadata.s);
  for (const [key, expected] of [['tau', scales.tau], ['lr', scales.lr], ['lz', scales.lz], ['velocity_scale', scales.velocityScale]]) {
    if (Math.abs(metadata[key] / expected - 1) > 1e-5) throw new Error('Inconsistent model scale: ' + key);
  }
  if (Math.abs(metadata.omega_scale / (scales.velocityScale / scales.lr) - 1) > 1e-5) throw new Error('Inconsistent model vorticity scale.');
  if (Math.abs(metadata.kinetic_energy / analyticModelEnergy(metadata.s) - 1) > 1e-5) throw new Error('Inconsistent analytic model energy.');
  if (!paths && (!Number.isSafeInteger(metadata.truncated_lines) || metadata.truncated_lines < 0 || metadata.truncated_lines > lines)) throw new Error('Invalid truncated-line count.');
  const records = new Float32Array(buffer, 8 + length);
  let sampledSpeed = 0, sampledVorticity = 0;
  for (let i = 0; i < records.length; i += 8) {
    for (let j = 0; j < 8; j++) if (!Number.isFinite(records[i + j])) throw new Error('Nonfinite streamline sample.');
    for (let j = 0; j < 3; j++) if (Math.abs(records[i + j]) > (paths ? 32.00001 : 3.50001)) throw new Error('Geometry coordinate outside the declared bound.');
    if (records[i + 6] < 0 || records[i + 7] < 0) throw new Error('Negative streamline magnitude.');
    const tangentNorm = Math.hypot(records[i + 3], records[i + 4], records[i + 5]);
    if (Math.abs(tangentNorm - 1) > 1e-5 && !(tangentNorm === 0 && records[i + 6] === 0)) throw new Error('Invalid unit streamline tangent.');
    sampledSpeed = Math.max(sampledSpeed, records[i + 6] * metadata.velocity_scale);
    sampledVorticity = Math.max(sampledVorticity, records[i + 7] * metadata.omega_scale);
  }
  for (const [key, sampled] of [['max_speed', sampledSpeed], ['max_vorticity', sampledVorticity]]) {
    if (Math.abs(metadata[key] - sampled) > 1e-5 * Math.max(sampled, 1e-30)) throw new Error('Inconsistent sampled maximum: ' + key);
  }
  return { ...metadata, geometry: paths ? 'material_pathlines' : 'instantaneous_streamlines', records, sampledSpeed, sampledVorticity };
}

export function canInterpolate(previous, next) {
  return !!previous && previous.geometry === 'material_pathlines' && next.geometry === 'material_pathlines'
    && previous.presentationEpoch === next.presentationEpoch && previous.requested_count === next.requested_count
    && previous.vertices_per_line === next.vertices_per_line && next.s > previous.s && next.animate === true;
}

// The interpolation operands are WORLD coordinates, not snapshots' differently
// rescaled coordinates. Trail slots morph sampled history; no browser ODE solve.
export function packPresentation(previous, next) {
  const interpolate = canInterpolate(previous, next), vertices = next.vertices_per_line;
  const oldIds = new Map(interpolate ? previous.ids.map((id, i) => [id, i]) : []);
  const segments = new Float32Array(next.lines * (vertices - 1) * 21);
  const heads = new Float32Array(next.geometry === 'material_pathlines' ? next.lines * 21 : 0);
  let matched = 0;
  const write = (target, offset, frame, a, b) => {
    const r = frame.records;
    target[offset] = r[a] * frame.lr; target[offset + 1] = r[a + 1] * frame.lr; target[offset + 2] = r[a + 2] * frame.lz;
    target[offset + 3] = r[b] * frame.lr; target[offset + 4] = r[b + 1] * frame.lr; target[offset + 5] = r[b + 2] * frame.lz;
    target[offset + 6] = r[a + 6] * frame.velocity_scale; target[offset + 7] = r[a + 7] * frame.omega_scale;
    target[offset + 8] = r[b + 6] * frame.velocity_scale; target[offset + 9] = r[b + 7] * frame.omega_scale;
  };
  for (let line = 0; line < next.lines; line++) {
    const oldLine = oldIds.get(next.ids?.[line]), match = oldLine !== undefined;
    if (match) matched++;
    for (let point = 0; point < vertices - 1; point++) {
      const at = (line * (vertices - 1) + point) * 21, a = (line * vertices + point) * 8;
      if (match) { const b = (oldLine * vertices + point) * 8; write(segments, at, previous, b, b + 8); }
      else write(segments, at, next, a, a + 8);
      write(segments, at + 10, next, a, a + 8); segments[at + 20] = match || !interpolate ? 1 : 0;
    }
    if (heads.length) {
      const at = line * 21, a = (line * vertices + vertices - 1) * 8;
      if (match) { const b = (oldLine * vertices + vertices - 1) * 8; write(heads, at, previous, b, b); }
      else write(heads, at, next, a, a);
      write(heads, at + 10, next, a, a); heads[at + 20] = match || !interpolate ? 1 : 0;
    }
  }
  return { segments, heads, interpolate, matched };
}

export function colorMaximum(frame, field, scale) {
  return scale === 'absolute' ? field === 'speed' ? 1000 : 1000000 : field === 'speed' ? frame.sampledSpeed : frame.sampledVorticity;
}

export function packSegments(frame) {
  const vertices = frame.vertices_per_line, source = frame.records;
  const packed = new Float32Array(frame.lines * (vertices - 1) * 10);
  let next = 0;
  for (let line = 0; line < frame.lines; line++) for (let j = 0; j < vertices - 1; j++) {
    const a = (line * vertices + j) * 8, b = a + 8;
    packed[next] = source[a]; packed[next + 1] = source[a + 1]; packed[next + 2] = source[a + 2];
    packed[next + 3] = source[b]; packed[next + 4] = source[b + 1]; packed[next + 5] = source[b + 2];
    packed[next + 6] = source[a + 6]; packed[next + 7] = source[a + 7]; packed[next + 8] = source[b + 6]; packed[next + 9] = source[b + 7];
    next += 10;
  }
  return packed;
}

// One request + one newest pending value. Continuous playback may present its
// in-flight snapshot; only scrub/reset/cancel epochs invalidate that snapshot.
export function createLatestFrames({ request, onFrame, onError, delay = 70, timers = globalThis }) {
  let pending = null, active = null, timer = null, revision = 0, disposed = false;
  const schedule = () => { if (!disposed && !active && pending && timer === null) timer = timers.setTimeout(run, delay); };
  const run = async () => {
    timer = null;
    if (disposed || active || !pending) return;
    const task = pending; pending = null;
    const controller = new AbortController(); active = controller;
    try {
      const frame = await request(task.value, controller.signal);
      if (!disposed && task.revision === revision && !controller.signal.aborted) onFrame(frame);
    } catch (error) { if (!disposed && task.revision === revision && !controller.signal.aborted) onError(error); }
    finally { if (active === controller) active = null; schedule(); }
  };
  return {
    submit(value, { interrupt = false } = {}) { if (disposed) return; if (interrupt) { revision++; active?.abort(); } pending = { value, revision }; schedule(); },
    cancel() { revision++; pending = null; active?.abort(); if (timer !== null) timers.clearTimeout(timer); timer = null; },
    dispose() { disposed = true; pending = null; active?.abort(); if (timer !== null) timers.clearTimeout(timer); timer = null; },
  };
}
