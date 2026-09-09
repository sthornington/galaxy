import { MAX_S, scales, advanceTimeline, decodeFrame, createLatestFrames, colorRange } from './paper-model.mjs';
import { createRenderer } from './paper-renderer.mjs';

const node = id => document.getElementById(id);
const format = value => Number.isFinite(value) ? value !== 0 && (Math.abs(value) < .001 || Math.abs(value) >= 1e5) ? value.toExponential(3) : value.toLocaleString(undefined, { maximumSignificantDigits: 5 }) : '—';
let renderer, displayed = null, requested = 0, playing = false, raf = null, lastTick = null, lastRequest = -Infinity;
let disposed = false, epoch = 0, lastReceived = null, autoStart = !matchMedia('(prefers-reduced-motion: reduce)').matches;
let history = [];
const status = value => { node('status').textContent = value; };
const fail = error => { pause(); node('connection').textContent = 'Request unavailable · no fallback field'; status(error.message ?? String(error)); if (!displayed) node('empty-state').textContent = error.message ?? String(error); };

function captions() {
  if (!displayed) return;
  const time = displayed.presentation_s ?? displayed.s;
  node('view-caption').textContent = node('view-mode').value === 'core' ? 'Following the shrinking physical core' : 'Fixed initial-time scale · actual physical contraction';
  node('scale-caption').textContent = `Radial display ×√Λ = ${format(Math.sqrt(displayed.Lambda))}${node('view-mode').value === 'core' ? ` · then r/√τ and z/τᴰ at S ${time.toFixed(2)}` : ' · no time-dependent magnification'}`;
  const range = colorRange(displayed, node('color-field').value);
  node('legend-title').textContent = range.label; node('legend-min').textContent = format(range.min); node('legend-max').textContent = format(range.max); node('legend-caption').textContent = range.caption;
}

function updatePlot(frame) {
  if (history.length && frame.s < history.at(-1).s) history = [];
  if (!history.length || frame.s !== history.at(-1).s) history.push({ s: frame.s, value: frame.axis_eulerian_log10_abs_uz });
  if (history.length > 400) history = history.filter((_, i) => i % 2 === 0 || i === history.length - 1);
  const start = Math.max(0, frame.s - 8), end = Math.max(2, frame.s), visible = history.filter(p => p.s >= start);
  const values = visible.map(p => p.value), low = Math.floor(Math.min(...values)), high = Math.max(low + 1, Math.ceil(Math.max(...values)));
  const xy = p => [5 + (p.s - start) / (end - start) * 230, 73 - (p.value - low) / (high - low) * 65];
  node('speed-curve').setAttribute('d', visible.map((p, i) => `${i ? 'L' : 'M'}${xy(p).join(',')}`).join(' '));
  const last = xy(visible.at(-1)); node('speed-marker').setAttribute('cx', last[0]); node('speed-marker').setAttribute('cy', last[1]);
  node('plot-range').textContent = `S ${start.toFixed(1)}…${end.toFixed(1)} · speed 10^${low}…10^${high} · computed axis probe`;
}

function presented(frame) {
  if (disposed || frame.presentationEpoch !== epoch) return;
  displayed = frame; node('empty-state').hidden = true;
  const canvas = node('singularity-canvas'), time = frame.presentation_s ?? frame.s;
  canvas.dataset.geometry = 'paper_inner_core'; canvas.dataset.presentationS = String(time);
  canvas.dataset.snapshotS = String(frame.s); canvas.dataset.interpolationAlpha = String(frame.interpolation_alpha ?? 1);
  canvas.dataset.epoch = String(epoch); canvas.dataset.heads = String(frame.heads);
  node('presentation-time').textContent = `Display S ${time.toFixed(3)} · ${frame.interpolation_alpha < 1 ? 'matching-ID interpolation' : 'CUDA material snapshot'}`;
  node('displayed-s').textContent = frame.s.toFixed(3); node('time-remaining').textContent = format(frame.tau);
  node('radial-scale').textContent = format(frame.radial_scale); node('axial-scale').textContent = format(frame.axial_scale);
  node('head-count').textContent = frame.heads.toLocaleString(); node('probe-speed').textContent = format(frame.axis_eulerian_uz);
  node('amplification').textContent = `Amplification ×${format(frame.axis_axial_growth_ratio)}`;
  node('connection').textContent = `Spark CUDA · ${format(frame.compute_ms)} ms geometry`;
  updatePlot(frame); captions();
  status(frame.s >= MAX_S ? 'Finite S = 80 cutoff reached. No singular endpoint or complete corrected solution is computed.'
    : `${playing ? 'Playing' : 'Paused'} computed leading field · ${frame.exited_paths} paths have left the resolved window.${Math.abs(requested - frame.s) > .08 ? ` Requested S ${requested.toFixed(2)}; latest CUDA snapshot S ${frame.s.toFixed(2)}.` : ''}`);
  if (autoStart) { autoStart = false; play(); }
}

async function api(url, options = {}) {
  const response = await fetch(url, { credentials: 'same-origin', ...options });
  if (response.status === 401) { if (!node('access-dialog').open) node('access-dialog').showModal(); throw new Error('Enter the Spark access token to load the computed profile.'); }
  if (!response.ok) throw new Error((await response.text()).slice(0, 350) || `HTTP ${response.status}`);
  return response;
}

const queue = createLatestFrames({
  request: async ({ s, count, epoch: requestEpoch }, signal) => {
    const response = await api('/api/singularity/paper/frame', { method: 'POST', headers: { 'content-type': 'application/json' }, signal,
      body: JSON.stringify({ s, count, vertices_per_line: 24 }) });
    const frame = decodeFrame(await response.arrayBuffer());
    if (Math.abs(frame.s - s) > 1e-9 || frame.requested_count !== count || frame.vertices_per_line !== 24) throw new Error('CUDA frame does not match the requested time/detail.');
    frame.presentationEpoch = requestEpoch; return frame;
  },
  onFrame: frame => {
    const now = performance.now(); frame.animate = playing; frame.presentationMs = lastReceived === null ? 140 : now - lastReceived;
    lastReceived = now; renderer?.pushFrame(frame);
  }, onError: fail,
});

function requestFrame(interrupt = false) {
  if (disposed || document.hidden) return;
  if (interrupt) { epoch++; lastReceived = null; }
  queue.submit({ s: requested, count: Number(node('detail').value), epoch }, { interrupt });
  if (!playing) status(`Requesting computed material paths at S ${requested.toFixed(2)}…`);
}
function setTime(s) { if (!Number.isFinite(s) || s < 0 || s > MAX_S) throw new Error('Outside the finite model-time window.'); requested = s; node('model-time').value = String(s); node('requested-s').textContent = s.toFixed(2); }
function pause() { playing = false; renderer?.configure({ animate: false }); node('play').textContent = 'Play ▶'; node('play').setAttribute('aria-pressed', 'false'); if (raf !== null) cancelAnimationFrame(raf); raf = null; lastTick = null; }
function play() {
  if (disposed || playing) return;
  if (requested >= MAX_S) { status('Finite cutoff reached. Reset or scrub backward to continue.'); return; }
  playing = true; node('play').textContent = 'Pause Ⅱ'; node('play').setAttribute('aria-pressed', 'true'); lastTick = null; requestFrame(); raf = requestAnimationFrame(tick);
}
function tick(now) {
  raf = null; if (!playing || disposed || document.hidden) return;
  if (lastTick !== null) setTime(advanceTimeline(requested, Math.min((now - lastTick) / 1000, .1), Number(node('playback-speed').value)));
  lastTick = now;
  if (now - lastRequest >= 100 || requested >= MAX_S) { requestFrame(); lastRequest = now; }
  if (requested >= MAX_S) { pause(); return; }
  raf = requestAnimationFrame(tick);
}

node('play').addEventListener('click', () => { autoStart = false; if (playing) { pause(); requestFrame(true); } else play(); });
node('reset').addEventListener('click', () => { autoStart = false; pause(); setTime(0); history = []; requestFrame(true); });
node('model-time').addEventListener('input', () => { autoStart = false; pause(); setTime(Number(node('model-time').value)); requestFrame(true); });
node('detail').addEventListener('change', () => requestFrame(true));
for (const id of ['view-mode', 'color-field']) node(id).addEventListener('change', () => { renderer?.configure({ view: node('view-mode').value, field: node('color-field').value }); captions(); });
node('camera-reset').addEventListener('click', () => renderer?.resetCamera());
node('access-form').addEventListener('submit', async event => {
  event.preventDefault(); const token = node('access-token').value; node('access-token').value = '';
  try { await api('/api/auth', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ token }) }); node('access-dialog').close(); node('access-error').textContent = ''; await boot(); }
  catch (error) { node('access-error').textContent = error.message; }
});
document.addEventListener('visibilitychange', () => { if (document.hidden) { autoStart = false; pause(); queue.cancel(); } else requestFrame(true); });
window.addEventListener('pagehide', () => { disposed = true; pause(); queue.dispose(); renderer?.dispose(); });
window.addEventListener('pageshow', event => { if (event.persisted) location.reload(); });
async function boot() {
  try {
    const info = await (await api('/api/singularity/paper')).json();
    if (info.model !== 'paper_inner_core' || info.full_corrected_ns !== false || info.backend !== 'cuda') throw new Error('Computed-profile metadata is unavailable or inconsistent.');
    scales(0, info.h, info.Lambda);
    node('provenance').textContent = `Verified source table ${info.table?.binary_sha256?.slice(0, 16) ?? '(see server manifest)'}. h = ${format(info.h)}, Λ = ${format(info.Lambda)}. Profile reconstruction does not qualify the missing corrections.`;
    if (info.sources?.paper) { const source = new URL(info.sources.paper); if (source.protocol === 'https:') { node('source-link').href = source.href; node('source-link').hidden = false; } }
    requestFrame(true);
  } catch (error) { fail(error); }
}
try { renderer = createRenderer(node('singularity-canvas'), { onStatus: value => { node('render-status').textContent = value; }, onError: fail, onPresented: presented }); }
catch (error) { node('play').disabled = true; fail(error); }
if (renderer) boot();
