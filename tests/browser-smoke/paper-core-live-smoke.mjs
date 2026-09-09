// Actual computed-profile API + software WebGL presentation. No lab/Galaxy
// lifecycle commands. Run only when root grants the shared CUDA test window.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { decodeFrame } from '../../crates/sim-server/static/singularity/paper-model.mjs';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const base = process.env.SMOKE_BASE_URL ?? 'http://127.0.0.1:18082';
assert(new URL(base).port !== '8080' || process.env.SMOKE_ALLOW_LIVE === '1', 'Use an isolated server unless explicitly authorized.');
const output = process.env.SMOKE_OUTPUT_DIR ?? await mkdtemp(join(tmpdir(), 'paper-core-browser-'));
await mkdir(output, { recursive: true });
const result = { accepted: false, base, scope: 'computed leading inner field presentation only', fullCorrectedNs: false, macFpsBenchmark: false, requests: [], errors: [], captures: [] };
const browser = await chromium.launch({ args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const frames = [], observers = [];
let page, diagnosticTimer = null, earlyEvidence = null;
async function renderEvidence() {
  return page.evaluate(() => {
    const p = window.__paper;
    if (!p) return null;
    const { gl, ...counts } = p;
    return { ...counts, hidden: document.hidden, contextLost: gl?.isContextLost(),
      status: document.getElementById('status')?.textContent,
      renderStatus: document.getElementById('render-status')?.textContent,
      canvas: { ...document.getElementById('singularity-canvas')?.dataset } };
  });
}
try {
  page = await browser.newPage({ viewport: { width: 1512, height: 982 }, deviceScaleFactor: 1 });
  page.setDefaultTimeout(30000);
  page.on('pageerror', error => result.errors.push(String(error)));
  page.on('request', request => { if (request.method() !== 'GET') result.requests.push({ path: new URL(request.url()).pathname, body: request.postData() }); });
  page.on('response', response => {
    if (!response.url().endsWith('/api/singularity/paper/frame') || response.status() !== 200) return;
    const work = response.body().then(bytes => {
      const frame = decodeFrame(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
      frames.push(frame); if (frames.length > 80) frames.shift();
    }).catch(error => { if (!String(error).includes('Target closed')) result.errors.push('Frame observer: ' + error); });
    observers.push(work);
  });
  await page.addInitScript(() => {
    window.__paper = { gl: null, draws: 0, headDraws: 0, intermediateHeadDraws: 0, uploadsWhileBusy: 0, maximumFences: 0, activeFences: 0, presentations: [],
      uploads: 0, movingUploads: 0, maximumUploadMs: 0, fenceDurationsMs: [], headAlpha: { zero: 0, intermediate: 0, one: 0 },
      movingHeadDraws: 0, lastHead: null, uploadSamples: [] };
    const get = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function(type, options) {
      const gl = get.call(this, type, options); if (type !== 'webgl2' || !gl || window.__paper.gl === gl) return gl;
      window.__paper.gl = gl;
      const fences = new Set(), fenceStarts = new Map(), names = new Map(), motion = new Map(), state = {}; let bound = null;
      const location = gl.getUniformLocation.bind(gl), scalar = gl.uniform1f.bind(gl), integer = gl.uniform1i.bind(gl);
      const bind = gl.bindBuffer.bind(gl), upload = gl.bufferData.bind(gl), draw = gl.drawArraysInstanced.bind(gl), create = gl.fenceSync.bind(gl), remove = gl.deleteSync.bind(gl);
      gl.getUniformLocation = (...args) => { const at = location(...args); names.set(at, args[1]); return at; };
      gl.uniform1f = (at, value) => { state[names.get(at)] = value; return scalar(at, value); };
      gl.uniform1i = (at, value) => { state[names.get(at)] = value; return integer(at, value); };
      gl.bindBuffer = (target, value) => { if (target === gl.ARRAY_BUFFER) bound = value; return bind(target, value); };
      gl.bufferData = (target, value, ...rest) => {
        const began = performance.now();
        if (fences.size) window.__paper.uploadsWhileBusy++;
        if (target === gl.ARRAY_BUFFER && value instanceof Float32Array) {
          let changed = false, matched = 0, largestRelativeMotion = 0;
          for (let i = 0; i + 26 < Math.min(value.length, 27 * 512); i += 27) {
            if (value[i + 24] <= .5) continue;
            matched++;
            const distance = Math.hypot(value[i] - value[i + 6], value[i + 1] - value[i + 7], value[i + 2] - value[i + 8]);
            const scale = Math.max(Math.hypot(value[i], value[i + 1], value[i + 2]), Math.hypot(value[i + 6], value[i + 7], value[i + 8]), 1e-35);
            largestRelativeMotion = Math.max(largestRelativeMotion, distance / scale);
            changed ||= distance / scale > 1e-6;
          }
          motion.set(bound, changed);
          window.__paper.uploads++; if (changed) window.__paper.movingUploads++;
          if (window.__paper.uploadSamples.length < 80) window.__paper.uploadSamples.push({ time: began, records: value.length / 27, matched, largestRelativeMotion });
        }
        const returned = upload(target, value, ...rest);
        window.__paper.maximumUploadMs = Math.max(window.__paper.maximumUploadMs, performance.now() - began);
        return returned;
      };
      gl.drawArraysInstanced = (...args) => {
        window.__paper.draws++;
        if (state.uHeads === 1 && state.uGuide === 0) {
          window.__paper.headDraws++;
          const intermediate = state.uAlpha > .001 && state.uAlpha < .999;
          window.__paper.headAlpha[intermediate ? 'intermediate' : state.uAlpha <= .001 ? 'zero' : 'one']++;
          if (motion.get(bound)) window.__paper.movingHeadDraws++;
          if (intermediate && motion.get(bound)) window.__paper.intermediateHeadDraws++;
          window.__paper.lastHead = { alpha: state.uAlpha, moving: !!motion.get(bound), instances: args[3], time: performance.now() };
        }
        return draw(...args);
      };
      gl.fenceSync = (...args) => { const f = create(...args); if (f) { fences.add(f); fenceStarts.set(f, performance.now()); } window.__paper.activeFences = fences.size; window.__paper.maximumFences = Math.max(window.__paper.maximumFences, fences.size); return f; };
      gl.deleteSync = f => { if (fenceStarts.has(f) && window.__paper.fenceDurationsMs.length < 300) window.__paper.fenceDurationsMs.push(performance.now() - fenceStarts.get(f)); fenceStarts.delete(f); fences.delete(f); window.__paper.activeFences = fences.size; return remove(f); };
      return gl;
    };
    addEventListener('DOMContentLoaded', () => {
      const canvas = document.getElementById('singularity-canvas');
      new MutationObserver(() => { if (window.__paper.presentations.length < 3000) window.__paper.presentations.push({ s: Number(canvas.dataset.presentationS), snapshot: Number(canvas.dataset.snapshotS), alpha: Number(canvas.dataset.interpolationAlpha), epoch: canvas.dataset.epoch }); }).observe(canvas, { attributes: true, attributeFilter: ['data-presentation-s'] });
    });
  });
  const seek = async s => {
    await page.locator('#model-time').evaluate((input, value) => { input.value = String(value); input.dispatchEvent(new Event('input', { bubbles: true })); }, s);
    await page.waitForFunction(value => Math.abs(Number(document.getElementById('displayed-s').textContent) - value) < 1e-8
      && Number(document.getElementById('singularity-canvas').dataset.interpolationAlpha) === 1 && window.__paper.activeFences === 0, s);
    await Promise.all(observers); return [...frames].reverse().find(frame => Math.abs(frame.s - s) < 1e-8);
  };
  const capture = async name => {
    await page.waitForFunction(() => window.__paper.activeFences === 0);
    const path = join(output, name + '.png'), canvas = join(output, name + '-canvas.png');
    await page.screenshot({ path, fullPage: true });
    const bytes = await page.locator('#singularity-canvas').screenshot({ path: canvas });
    const item = { path, canvas, sha256: createHash('sha256').update(bytes).digest('hex') }; result.captures.push(item); return item;
  };
  await page.goto(base + '/singularity/');
  diagnosticTimer = setTimeout(() => { earlyEvidence = renderEvidence().then(evidence => writeFile(join(output, 'early-render-evidence.json'), JSON.stringify(evidence, null, 2) + '\n')).catch(error => { result.earlyEvidenceFailure = String(error); }); }, 5000);
  await page.waitForFunction(() => Number(document.getElementById('displayed-s').textContent) > .15 && document.getElementById('play').getAttribute('aria-pressed') === 'true');
  await page.waitForFunction(() => window.__paper.intermediateHeadDraws > 0, undefined, { timeout: 45000 });
  result.autoplay = true;
  await page.locator('#play').click();
  const first = await seek(.1), next = await seek(.4);
  assert(first && next, 'Observed actual PCF1 responses for both trajectory epochs.');
  const oldIds = new Map(first.ids.map((id, i) => [id, i])); let moving = 0, compared = 0, largestRelativeMotion = 0;
  const head = (f, line) => { const a = (line * f.vertices_per_line + f.vertices_per_line - 1) * 8; return f.records[a + 7] ? [f.records[a] * f.radial_scale, f.records[a + 1] * f.radial_scale, f.records[a + 2] * f.axial_scale] : null; };
  for (let line = 0; line < next.paths; line++) {
    const old = oldIds.get(next.ids[line]); if (old === undefined) continue;
    const a = head(first, old), b = head(next, line); if (!a || !b) continue;
    const relative = Math.hypot(...a.map((value, i) => value - b[i])) / Math.max(Math.hypot(...a), 1e-30);
    compared++; if (relative > 1e-5) moving++; largestRelativeMotion = Math.max(largestRelativeMotion, relative);
  }
  assert(compared > 0 && moving > 0, 'Physical material heads must move, not merely shrink in display coordinates.');
  result.materialMotion = { compared, moving, largestRelativeMotion, fromS: first.s, toS: next.s };
  assert.match(await page.locator('#model-disclaimer').textContent(), /corrections incomplete/);
  const core = await capture('desktop-core-axial'), requestCount = result.requests.length;
  await page.locator('#color-field').selectOption('pressure');
  await page.waitForFunction(() => document.getElementById('legend-title').textContent.includes('pressure') && window.__paper.activeFences === 0);
  const pressure = await capture('desktop-core-pressure'); assert.notEqual(pressure.sha256, core.sha256);
  await page.locator('#color-field').selectOption('speed');
  await page.locator('#view-mode').selectOption('world');
  await page.waitForFunction(() => document.getElementById('view-caption').textContent.includes('Fixed initial') && window.__paper.activeFences === 0);
  const world = await capture('desktop-fixed-scale-speed'); assert.notEqual(world.sha256, core.sha256);
  assert.equal(result.requests.length, requestCount, 'Color/camera controls must not request more CUDA work.');
  await page.locator('#view-mode').selectOption('core');
  await page.locator('#model-time').evaluate(input => { input.value = '7'; input.dispatchEvent(new Event('input', { bubbles: true })); });
  await seek(2); assert.equal(await page.locator('#displayed-s').textContent(), '2.000');
  await seek(80); assert.match(await page.locator('#status').textContent(), /cutoff/); assert(Number(await page.locator('#probe-speed').textContent()) > 1e15);
  await page.locator('#play').click(); assert.equal(await page.locator('#play').getAttribute('aria-pressed'), 'false');
  await capture('desktop-finite-cutoff');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#detail').selectOption('256'); await seek(.8); await page.locator('#color-field').selectOption('axial');
  await capture('phone-core-axial');
  result.browser = await page.evaluate(() => ({ draws: window.__paper.draws, headDraws: window.__paper.headDraws,
    intermediateHeadDraws: window.__paper.intermediateHeadDraws, maximumFences: window.__paper.maximumFences,
    uploadsWhileBusy: window.__paper.uploadsWhileBusy, glError: window.__paper.gl.getError(),
    overflow: document.documentElement.scrollWidth > innerWidth, presentations: window.__paper.presentations }));
  assert(result.browser.headDraws > 0 && result.browser.intermediateHeadDraws > 0);
  assert.equal(result.browser.maximumFences, 1); assert.equal(result.browser.uploadsWhileBusy, 0);
  assert.equal(result.browser.glError, 0); assert.equal(result.browser.overflow, false);
  assert(result.requests.every(request => request.path === '/api/singularity/paper/frame'), 'No legacy model or other solver mutations.');
  assert.deepEqual(result.errors, []); result.accepted = true;
} catch (error) {
  result.failure = String(error);
  if (page) { result.browserEvidence = await renderEvidence().catch(error => ({ collectionFailure: String(error) })); result.ui = await page.evaluate(() => ({ status: document.getElementById('status')?.textContent, connection: document.getElementById('connection')?.textContent, s: document.getElementById('displayed-s')?.textContent })).catch(() => null); }
} finally {
  if (diagnosticTimer !== null) clearTimeout(diagnosticTimer);
  if (earlyEvidence) await earlyEvidence;
  await page?.close().catch(() => {}); await browser.close(); await Promise.allSettled(observers);
  await writeFile(join(output, 'result.json'), JSON.stringify(result, null, 2) + '\n');
}
console.log(JSON.stringify(result, null, 2));
if (!result.accepted) process.exitCode = 1;
