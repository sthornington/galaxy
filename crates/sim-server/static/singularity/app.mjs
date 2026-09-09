import { MAX_S, modelScales, analyticModelEnergy, advanceTimeline, decodeFrame, createLatestFrames, colorMaximum } from './model.mjs';
import { createRenderer } from './renderer.mjs';

const node = id => document.getElementById(id);
const format = value => Number.isFinite(value) ? value !== 0 && (Math.abs(value) < .001 || Math.abs(value) >= 1e5) ? value.toExponential(3) : value.toLocaleString(undefined, { maximumSignificantDigits: 5 }) : '—';
let renderer = null, displayed = null, requested = 0, playing = false, raf = null, lastTick = null, lastRequest = -Infinity, disposed = false;
let presentationEpoch = 0, lastReceived = null;
const status = value => { node('status').textContent = value; };
const error = value => { pause(); status(value.message ?? String(value)); node('connection').textContent = 'Request failed · use Play or the timeline to retry'; };

function refreshViewCaption() {
  if (!displayed) return;
  const scale = modelScales(displayed.presentation_s ?? displayed.s);
  node('view-caption').textContent = node('view-mode').value === 'core'
    ? `Core-following view · isotropic zoom ×${format(1 / scale.lr)}`
    : 'Fixed world scale · shrinking core shown without magnification';
  const speed = node('color-field').value === 'speed';
  const paths = displayed.geometry === 'material_pathlines';
  node('legend-title').textContent = `${paths ? 'Along-path ' : ''}${speed ? 'speed' : 'vorticity'} · normalized units`;
  node('legend-max').textContent = format(colorMaximum(displayed, node('color-field').value, node('color-scale').value));
  node('legend-caption').textContent = node('color-scale').value === 'absolute' ? 'Fixed log(1 + magnitude) scale; values above the shown limit saturate.' : 'Linear colors rescaled to this snapshot’s sampled maximum.';
  node('world-core').setAttribute('rx', String(29 * scale.lr)); node('world-core').setAttribute('ry', String(29 * scale.lz));
  node('aspect-gain').textContent = `Axial / radial aspect ×${(scale.lz / scale.lr).toFixed(3)} · +${((scale.lz / scale.lr - 1) * 100).toFixed(2)}%`;
}
function presented(frame) {
  if (disposed) return;
  displayed = frame; node('empty-state').hidden = true;
  const paths = frame.geometry === 'material_pathlines';
  const canvas = node('singularity-canvas'); canvas.dataset.geometry = frame.geometry; canvas.dataset.presentationS = String(frame.presentation_s ?? frame.s); canvas.dataset.interpolationAlpha = String(frame.interpolation_alpha ?? 1);
  node('presentation-time').textContent = paths ? `Display s = ${(frame.presentation_s ?? frame.s).toFixed(3)} · ${frame.interpolation_alpha < 1 ? 'interpolated between CUDA samples' : 'CUDA sample'}` : 'Instantaneous directions · not material trajectories';
  node('peak-speed-label').textContent = paths ? 'Along-path peak speed' : 'Peak sampled speed';
  node('peak-vorticity-label').textContent = paths ? 'Along-path peak vorticity' : 'Peak sampled vorticity';
  node('displayed-s').textContent = frame.s.toFixed(3); node('time-remaining').textContent = format(frame.tau);
  node('radial-scale').textContent = format(frame.lr); node('axial-scale').textContent = format(frame.lz);
  node('peak-speed').textContent = format(frame.sampledSpeed); node('peak-vorticity').textContent = format(frame.sampledVorticity);
  node('model-energy').textContent = format(frame.kinetic_energy);
  node('energy-marker').setAttribute('cx', String(3 + frame.s / MAX_S * 194));
  node('energy-marker').setAttribute('cy', String(4 + (1 - analyticModelEnergy(frame.s) / analyticModelEnergy(0)) * 50));
  node('speed-marker').setAttribute('cx', String(3 + frame.s / MAX_S * 194));
  node('speed-marker').setAttribute('cy', String(32 - frame.s / MAX_S * 28));
  refreshViewCaption();
  node('connection').textContent = `Spark CUDA · ${format(frame.compute_ms)} ms geometry`;
  status(requested >= MAX_S && frame.s >= MAX_S ? 'Finite cutoff reached at s = 12. Playback stopped; no singular endpoint was computed.'
    : Math.abs(requested - frame.s) > .03 ? `Requested s = ${requested.toFixed(2)}; displaying CUDA snapshot s = ${frame.s.toFixed(2)}.`
    : `${playing ? 'Playing prescribed model time' : 'Paused illustration'} · ${paths ? `${frame.lines} massless dye heads; historical trails, interpolated display.` : 'instantaneous streamlines, not particle trajectories.'}`);
}

async function fetchJson(url, options) {
  const response = await fetch(url, { credentials: 'same-origin', ...options });
  if (response.status === 401) { node('access-dialog').showModal(); throw new Error('Enter the Spark access token to load this illustration.'); }
  if (!response.ok) throw new Error((await response.text()).slice(0, 300) || `HTTP ${response.status}`);
  return response;
}
const frames = createLatestFrames({
  request: async ({ s, lines, mode, epoch }, signal) => {
    const paths = mode === 'paths', vertices = paths ? 32 : 128;
    const response = await fetchJson(paths ? '/api/singularity/pathlines' : '/api/singularity/frame', { method: 'POST', headers: { 'content-type': 'application/json' }, signal,
      body: JSON.stringify(paths ? { s, count: lines, vertices_per_line: vertices } : { s, lines, vertices_per_line: vertices }) });
    const frame = decodeFrame(await response.arrayBuffer());
    if (Math.abs(frame.s - s) > 1e-9 || (paths ? frame.requested_count : frame.lines) !== lines || frame.vertices_per_line !== vertices || (frame.geometry === 'material_pathlines') !== paths) throw new Error('Server frame does not match the requested geometry/time/detail.');
    frame.presentationEpoch = epoch;
    return frame;
  },
  onFrame: frame => { const now = performance.now(); frame.animate = playing; frame.presentationMs = lastReceived === null ? 140 : now - lastReceived; lastReceived = now; renderer?.pushFrame(frame); }, onError: error,
});
function requestFrame(interrupt = false) {
  if (disposed || document.hidden) return;
  if (interrupt) { presentationEpoch++; lastReceived = null; }
  frames.submit({ s: requested, lines: Number(node('detail').value), mode: node('geometry-mode').value, epoch: presentationEpoch }, { interrupt });
  if (!playing) status(`Requesting ${node('geometry-mode').value === 'paths' ? 'material dye paths' : 'instantaneous field'} at s = ${requested.toFixed(2)}…`);
}
function setRequested(s) { requested = modelScales(s).s; node('model-time').value = String(requested); node('requested-s').textContent = requested.toFixed(2); }
function pause() { playing = false; renderer?.configure({ animate: false }); node('play').textContent = 'Play ▶'; node('play').setAttribute('aria-pressed', 'false'); if (raf !== null) cancelAnimationFrame(raf); raf = null; lastTick = null; }
function tick(now) {
  raf = null; if (!playing || disposed || document.hidden) return;
  if (lastTick !== null) setRequested(advanceTimeline(requested, Math.min((now - lastTick) / 1000, .1), Number(node('playback-speed').value)));
  lastTick = now;
  if (now - lastRequest >= 100 || requested >= MAX_S) { requestFrame(); lastRequest = now; }
  if (requested >= MAX_S) { pause(); status('Requested finite cutoff s = 12; waiting for the final CUDA snapshot.'); return; }
  raf = requestAnimationFrame(tick);
}
node('play').addEventListener('click', () => {
  if (playing) { pause(); requestFrame(true); return; }
  if (requested >= MAX_S) { status('Finite cutoff reached. Use Reset or move the timeline back to continue.'); return; }
  playing = true; node('play').textContent = 'Pause Ⅱ'; node('play').setAttribute('aria-pressed', 'true'); lastTick = null; requestFrame(); raf = requestAnimationFrame(tick);
});
node('reset').addEventListener('click', () => { pause(); setRequested(0); requestFrame(true); });
node('model-time').addEventListener('input', () => { pause(); setRequested(Number(node('model-time').value)); requestFrame(true); });
node('detail').addEventListener('change', () => requestFrame(true));
node('geometry-mode').addEventListener('change', () => { pause(); requestFrame(true); });
for (const id of ['view-mode', 'color-field', 'color-scale']) node(id).addEventListener('change', () => { renderer?.configure({ view: node('view-mode').value, field: node('color-field').value, colorScale: node('color-scale').value }); refreshViewCaption(); });
node('camera-reset').addEventListener('click', () => renderer?.resetCamera());
node('access-form').addEventListener('submit', async event => {
  event.preventDefault(); const token = node('access-token').value; node('access-token').value = '';
  try { await fetchJson('/api/auth', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ token }) }); node('access-dialog').close(); node('access-error').textContent = ''; await boot(); }
  catch (failure) { node('access-error').textContent = failure.message; }
});
document.addEventListener('visibilitychange', () => { if (document.hidden) { pause(); frames.cancel(); } else requestFrame(true); });
window.addEventListener('pagehide', () => { disposed = true; pause(); frames.dispose(); renderer?.dispose(); });
window.addEventListener('pageshow', event => { if (event.persisted) location.reload(); });
async function boot() {
  try {
    const info = await (await fetchJson('/api/singularity/info')).json();
    const source = info.sources?.paper ?? info.source_url ?? info.paper_url;
    if (source) { const url = new URL(source); if (url.protocol === 'https:') { node('source-link').href = url.href; node('source-link').hidden = false; } }
    requestFrame(true);
  } catch (failure) { error(failure); }
}
try { renderer = createRenderer(node('singularity-canvas'), { onStatus: value => { node('render-status').textContent = value; }, onError: error, onPresented: presented }); }
catch (failure) { node('empty-state').textContent = failure.message; node('play').disabled = true; error(failure); }
node('energy-curve').setAttribute('d', Array.from({ length: 101 }, (_, i) => `${i ? 'L' : 'M'}${3 + i * 1.94},${4 + (1 - analyticModelEnergy(i / 100 * MAX_S) / analyticModelEnergy(0)) * 50}`).join(' '));
if (renderer) boot();
