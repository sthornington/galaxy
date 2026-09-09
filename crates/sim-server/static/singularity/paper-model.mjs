export const MAX_S = 80;
export const STRIDE = 27;
const finite = value => typeof value === 'number' && Number.isFinite(value);
const near = (a, b) => finite(a) && Math.abs(a - b) <= 2e-6 * Math.max(Math.abs(b), 1e-30);

export function scales(s, h, Lambda) {
  if (!finite(s) || s < 0 || s > MAX_S || !finite(h) || h <= 0 || h >= .5 || !finite(Lambda) || Lambda < 1) throw new Error('Invalid computed-profile scale.');
  return { tau: Math.exp(-s), radial: Math.exp(-s / 2) / Math.sqrt(Lambda), axial: Math.exp(-s * (.5 - h)) };
}

export function advanceTimeline(s, seconds, speed) {
  if (!finite(s) || s < 0 || s > MAX_S || !finite(seconds) || seconds < 0 || !finite(speed) || speed < .25 || speed > 4) throw new Error('Invalid playback interval.');
  return Math.min(MAX_S, s + seconds * speed);
}

export function decodeFrame(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 12) throw new Error('Truncated computed-profile packet.');
  const view = new DataView(buffer), length = view.getUint32(4, true);
  if (view.getUint32(0, true) !== 0x31464350 || length < 4 || length > 1048576 || length % 4 || 8 + length > buffer.byteLength) throw new Error('Invalid PCF1 packet header.');
  let frame;
  try { frame = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(buffer, 8, length))); }
  catch { throw new Error('Malformed computed-profile metadata.'); }
  if (frame.version !== 1 || frame.model !== 'paper_inner_core' || frame.backend !== 'cuda' || frame.full_corrected_ns !== false) throw new Error('Unsupported or misqualified paper field.');
  const physical = scales(frame.s, frame.h, frame.Lambda);
  for (const [key, expected] of [['tau', physical.tau], ['radial_scale', physical.radial], ['axial_scale', physical.axial]]) if (!near(frame[key], expected)) throw new Error('Inconsistent physical scale: ' + key);
  if (!finite(frame.j0) || frame.j0 <= 0 || !finite(frame.compute_ms) || frame.compute_ms < 0) throw new Error('Invalid profile metadata.');
  const probe = frame.j0 * Math.exp((.5 + frame.h) * frame.s);
  if (!near(frame.axis_eulerian_uz, probe) || !finite(frame.axis_eulerian_log10_abs_uz) || Math.abs(frame.axis_eulerian_log10_abs_uz - Math.log10(probe)) > 1e-6) throw new Error('Inconsistent fixed-origin axial probe.');
  if (!near(frame.axis_axial_growth_ratio, probe / frame.j0)) throw new Error('Inconsistent axial amplification.');
  const n = frame.paths, v = frame.vertices_per_line, count = frame.requested_count;
  if (!Number.isSafeInteger(count) || count < 256 || count > 8192 || count % 8 || !Number.isSafeInteger(n) || n < 1 || n > count || frame.lines !== n || !Number.isSafeInteger(v) || v < 16 || v > 48 || n * v > 393216) throw new Error('Invalid material path count.');
  if (buffer.byteLength !== 8 + length + n * v * 32) throw new Error('Truncated or oversized material records.');
  if (frame.cohort_interval !== .25 || frame.cohort_lifetime !== 2 || frame.trail_window !== .5 || frame.integration_step_s !== 1 / 256) throw new Error('Unsupported material integration contract.');
  if (frame.integration !== 'rk4_material_paper_similarity_log_clock' || frame.quantity_epoch !== 'historical_sample_time') throw new Error('Unsupported historical-field semantics.');
  const cohort = Math.floor(frame.s / .25), first = Math.max(0, cohort - 7), seeds = count / 8;
  if (n !== (cohort - first + 1) * seeds) throw new Error('Incorrect active cohort inventory.');
  if (!Array.isArray(frame.ids) || frame.ids.length !== n || !frame.ids.every(id => Number.isSafeInteger(id) && id >= 0) || new Set(frame.ids).size !== n) throw new Error('Invalid material identities.');
  for (const key of ['birth_s', 'trail_start_s', 'line_flags']) if (!Array.isArray(frame[key]) || frame[key].length !== n) throw new Error('Invalid material history: ' + key);
  const records = new Float32Array(buffer, 8 + length);
  let validVertices = 0, heads = 0, exited = 0;
  for (let line = 0; line < n; line++) {
    const birth = frame.birth_s[line], start = frame.trail_start_s[line], flag = frame.line_flags[line];
    if (!finite(birth) || !finite(start) || birth < 0 || start < birth - 1e-8 || start > frame.s + 1e-8 || frame.s - birth > 2.00001 || frame.s - start > .50001 || !Number.isInteger(flag) || flag < 0 || flag > 1) throw new Error('Invalid/excessive or numerically failed material history.');
    if (flag & 1) exited++;
    const expectedCohort = first + Math.floor(line / seeds);
    if (frame.ids[line] !== expectedCohort * 1024 + line % seeds || birth !== expectedCohort * .25 || Math.abs(start - Math.max(birth, frame.s - .5)) > 1e-8) throw new Error('Invalid stable cohort identity.');
    let ended = false;
    for (let j = 0; j < v; j++) {
      const at = (line * v + j) * 8;
      for (let k = 0; k < 8; k++) if (!Number.isFinite(records[at + k])) throw new Error('Nonfinite material sample.');
      const valid = records[at + 7];
      if (valid !== 0 && valid !== 1) throw new Error('Invalid material support bit.');
      if (valid) {
        if (ended) throw new Error('A retired material path cannot restart.');
        if ([0, 1, 2].some(k => Math.abs(records[at + k]) > 64)) throw new Error('Material coordinate exceeds bounded inner window.');
        const expectedAge = start + (frame.s - start) * j / (v - 1) - birth;
        if (Math.abs(records[at + 6] - expectedAge) > 2e-5) throw new Error('Inconsistent historical sample epoch.');
        validVertices++; if (j === v - 1) heads++;
      } else ended = true;
    }
    if (ended && !(flag & 1)) throw new Error('Missing material exit flag.');
  }
  if (frame.valid_vertices !== validVertices || frame.exited_paths !== exited) throw new Error('Inconsistent material support counters.');
  return { ...frame, records, heads };
}

export function canInterpolate(previous, next) {
  return !!previous && next.animate === true && next.s > previous.s && previous.presentationEpoch === next.presentationEpoch
    && previous.requested_count === next.requested_count && previous.vertices_per_line === next.vertices_per_line
    && previous.h === next.h && previous.Lambda === next.Lambda && previous.table?.binary_sha256 === next.table?.binary_sha256;
}

// Packed positions are actual world positions with the declared constant
// radial ×sqrt(Lambda) display magnification. Each snapshot's own time scales
// are undone BEFORE interpolating; no advection is invented by the browser.
export function packPresentation(previous, next) {
  const interpolate = canInterpolate(previous, next), v = next.vertices_per_line;
  const oldIds = new Map(interpolate ? previous.ids.map((id, i) => [id, i]) : []);
  const segments = new Float32Array(next.paths * (v - 1) * STRIDE), heads = new Float32Array(next.paths * STRIDE);
  let ns = 0, nh = 0, matchedHeads = 0;
  const valid = (f, i) => f.records[i + 7] === 1;
  const position = (target, at, frame, source) => {
    const r = frame.records, radial = frame.radial_scale * Math.sqrt(frame.Lambda);
    target[at] = r[source] * radial; target[at + 1] = r[source + 1] * radial; target[at + 2] = r[source + 2] * frame.axial_scale;
  };
  const values = (target, at, frame, source) => {
    const r = frame.records; target[at] = r[source + 4]; target[at + 1] = r[source + 3]; target[at + 2] = r[source + 5];
  };
  const write = (target, at, a, b, oldA, oldB, fractionA, fractionB) => {
    const match = oldA !== null && valid(previous, oldA) && valid(previous, oldB);
    const old = match ? previous : next, oa = match ? oldA : a, ob = match ? oldB : b;
    position(target, at, old, oa); position(target, at + 3, old, ob);
    position(target, at + 6, next, a); position(target, at + 9, next, b);
    values(target, at + 12, old, oa); values(target, at + 15, old, ob);
    values(target, at + 18, next, a); values(target, at + 21, next, b);
    target[at + 24] = match || !interpolate ? 1 : 0; target[at + 25] = fractionA; target[at + 26] = fractionB;
    return match;
  };
  for (let line = 0; line < next.paths; line++) {
    const oldLine = oldIds.get(next.ids[line]);
    for (let j = 0; j < v - 1; j++) {
      const a = (line * v + j) * 8, b = a + 8;
      if (!valid(next, a) || !valid(next, b)) continue;
      const oldA = oldLine === undefined ? null : (oldLine * v + j) * 8;
      write(segments, ns++ * STRIDE, a, b, oldA, oldA === null ? null : oldA + 8, j / (v - 1), (j + 1) / (v - 1));
    }
    const a = (line * v + v - 1) * 8;
    if (valid(next, a)) {
      const oldA = oldLine === undefined ? null : (oldLine * v + v - 1) * 8;
      if (write(heads, nh++ * STRIDE, a, a, oldA, oldA, 1, 1)) matchedHeads++;
    }
  }
  return { segments: segments.subarray(0, ns * STRIDE), heads: heads.subarray(0, nh * STRIDE), interpolate, matchedHeads };
}

export function colorRange(frame, field) {
  if (field === 'speed') return { min: -3, max: 19, label: 'Historical speed · log₁₀ |u|', caption: 'Fixed range 10⁻³…10¹⁹ · normalized physical units' };
  if (field === 'pressure') return { min: 10, max: 50, label: 'Historical pressure · log₁₀(−p)', caption: 'Pressure is negative; magnitude 10¹⁰…10⁵⁰, fixed range' };
  let max = .1;
  for (let i = 0; i < frame.records.length; i += 8) if (frame.records[i + 7]) max = Math.max(max, Math.abs(frame.records[i + 4]));
  return { min: -max, max, label: 'Signed axial velocity · u_z τ_sampleᴬ', caption: 'Historical, similarity-normalized · cyan −Z / amber +Z' };
}

// Generic bounded queue, intentionally independent of the retired illustration.
export function createLatestFrames({ request, onFrame, onError, delay = 20, timers = globalThis }) {
  let pending = null, active = null, timer = null, epoch = 0, disposed = false;
  const schedule = () => { if (!disposed && !active && pending && timer === null) timer = timers.setTimeout(run, delay); };
  const run = async () => {
    timer = null; if (disposed || active || !pending) return;
    const task = pending; pending = null; const controller = new AbortController(); active = controller;
    try { const value = await request(task.value, controller.signal); if (!disposed && task.epoch === epoch && !controller.signal.aborted) onFrame(value); }
    catch (error) { if (!disposed && task.epoch === epoch && !controller.signal.aborted) onError(error); }
    finally { if (active === controller) active = null; schedule(); }
  };
  return {
    submit(value, { interrupt = false } = {}) { if (disposed) return; if (interrupt) { epoch++; active?.abort(); } pending = { value, epoch }; schedule(); },
    cancel() { epoch++; pending = null; active?.abort(); if (timer !== null) timers.clearTimeout(timer); timer = null; },
    dispose() { disposed = true; pending = null; active?.abort(); if (timer !== null) timers.clearTimeout(timer); timer = null; },
  };
}
