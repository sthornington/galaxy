// Run against an isolated server. This test owns and cleans up its fixture.
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const base = process.env.SMOKE_BASE_URL ?? 'http://127.0.0.1:18081';
const output = process.env.SMOKE_OUTPUT_DIR ?? await mkdtemp(join(tmpdir(), 'galaxy-browser-'));
let sessionId, browser, page, stage = 'start';
const errors = [], browserLogs = [], failedRequests = [];
async function api(path, body) {
  const response = await fetch(base + path, {
    method: body === undefined ? 'GET' : 'POST', headers: { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(10000),
  });
  const value = await response.json();
  assert(response.ok, path + ': ' + JSON.stringify(value));
  return value;
}
async function bounded(promise, milliseconds) {
  let timer;
  try { return await Promise.race([promise, new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Evidence collection timed out')), milliseconds); })]); }
  finally { clearTimeout(timer); }
}
async function eventually(check, timeout = 30000) {
  const until = Date.now() + timeout;
  while (Date.now() < until) { if (await check()) return; await new Promise(resolve => setTimeout(resolve, 100)); }
  throw new Error('Timed out waiting for fixture');
}
async function capturePng(page, filename) {
  const result = await page.evaluate(async () => {
    const blob = await new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error('Galaxy PNG capture timed out')), 15000);
      window.dispatchEvent(new CustomEvent('galaxy-capture', { detail: { done(value) {
        clearTimeout(timeout);
        if (value) resolve(value); else reject(new Error('Galaxy PNG capture was cancelled'));
      } } }));
    });
    const encoded = new Uint8Array(await blob.arrayBuffer());
    const header = new DataView(encoded.buffer);
    const bitmap = await createImageBitmap(blob);
    const canvas = document.createElement('canvas'); canvas.width = bitmap.width; canvas.height = bitmap.height;
    const context = canvas.getContext('2d', { willReadFrequently: true }); context.drawImage(bitmap, 0, 0); bitmap.close();
    // Two explicit captured-image evidence barriers replace synchronous
    // readPixels/getError calls on every normal GPU draw.
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
    let lit = 0;
    for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 30 || pixels[i + 1] > 40 || pixels[i + 2] > 50) lit++;
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = () => reject(reader.error); reader.readAsDataURL(blob);
    });
    return { bytes: blob.size, type: blob.type, signature: Array.from(encoded.slice(0, 8)), width: canvas.width, height: canvas.height,
      headerWidth: header.getUint32(16), headerHeight: header.getUint32(20), lit, dataUrl,
      encodedFrame: window.__smoke.captures.at(-1), queue: window.__smoke.evidence() };
  });
  assert.equal(result.type, 'image/png');
  assert.deepEqual(result.signature, [137, 80, 78, 71, 13, 10, 26, 10]);
  assert(result.bytes > 1000 && result.lit > 25, 'PNG must contain the actual rendered particles');
  assert.equal(result.width, result.headerWidth); assert.equal(result.height, result.headerHeight);
  assert.equal(result.width, result.encodedFrame.width); assert.equal(result.height, result.encodedFrame.height);
  assert.equal(result.encodedFrame.outstanding, 0, 'PNG readback must follow GPU completion');
  assert.equal(result.encodedFrame.alpha, 1); assert.equal(result.encodedFrame.span, 0, 'PNG pins a complete published field');
  assert.deepEqual(result.queue.errors, []); assert.deepEqual(result.queue.violations, []);
  const { dataUrl, ...evidence } = result;
  await writeFile(join(output, filename), Buffer.from(dataUrl.split(',')[1], 'base64'));
  return evidence;
}
try {
  await mkdir(output, { recursive: true });
  stage = 'create-isolated-fixture';
  assert.equal((await api('/api/sessions')).length, 0, 'Use an isolated server with no existing sessions');
  const presets = await api('/api/presets');
  const config = structuredClone(presets.find(p => p.id === 'minor-merger').config);
  config.name = 'isolated-browser-smoke';
  config.gravity.mesh_resolution = [32, 32, 32];
  config.preview.particle_budget = 512;
  config.preview.target_fps = 30;
  for (const galaxy of config.galaxies) {
    galaxy.halo_particle_count = 1024;
    galaxy.disk_particle_count = 512;
    galaxy.bulge_particle_count = 256;
    galaxy.gas_particle_count = 256;
    galaxy.equilibrium_snapshot = null;
  }
  const created = await api('/api/session', { config, seed: 42, preview_particle_budget: 512 });
  sessionId = created.id;
  stage = 'launch-browser';
  browser = await chromium.launch({
    args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
  });
  page = await browser.newPage({ viewport: { width: 1512, height: 982 } });
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', message => { if (browserLogs.length < 100) browserLogs.push({ type: message.type(), text: message.text().slice(0, 2000) }); });
  page.on('requestfailed', request => { if (failedRequests.length < 100) failedRequests.push({ url: request.url(), error: request.failure()?.errorText }); });
  await page.addInitScript(() => {
    const smoke = window.__smoke = { frames: 0, count: 0, simTime: 0, workers: [], errors: [], violations: [], captures: [],
      maxOutstanding: 0, fences: 0, completedRenders: 0, completedFrame: 0, polls: 0, uploads: 0, uploadsWhileBusy: 0, drawsWhileBusy: 0, capturesWhileBusy: 0, badPolls: 0, viewerErrors: 0 };
    const contexts = new Map(), canvasContexts = new WeakMap();
    const contextState = gl => {
      if (!contexts.has(gl)) {
        const state = { pending: new Set(), signaled: new Set(), frameAtFence: new Map(), names: new Map(), uniforms: new Map(), lastDraw: null };
        contexts.set(gl, state); canvasContexts.set(gl.canvas, state);
        gl.canvas.addEventListener('webglcontextlost', () => { state.pending.clear(); state.signaled.clear(); state.frameAtFence.clear(); });
      }
      return contexts.get(gl);
    };
    const violation = text => { if (smoke.violations.length < 32) smoke.violations.push(text); };
    const OriginalWorker = window.Worker;
    window.Worker = class extends OriginalWorker {
      constructor(...args) { super(...args); window.__smoke.workers.push(this); }
    };
    window.addEventListener('galaxy-render-stats', event => { window.__smoke.simTime = event.detail.simTime; });
    window.addEventListener('galaxy-viewer-error', () => smoke.viewerErrors++);
    const proto = WebGL2RenderingContext.prototype;
    const fenceSync = proto.fenceSync;
    proto.fenceSync = function(...args) {
      const state = contextState(this), fence = fenceSync.apply(this, args);
      if (fence) { state.pending.add(fence); state.frameAtFence.set(fence, smoke.frames); smoke.fences++; smoke.maxOutstanding = Math.max(smoke.maxOutstanding, state.pending.size); }
      if (!fence || state.pending.size > 1) violation('Missing fence or more than one outstanding GPU render');
      return fence;
    };
    const clientWaitSync = proto.clientWaitSync;
    proto.clientWaitSync = function(...args) {
      smoke.polls++;
      if (args[1] !== 0 || args[2] !== 0) { smoke.badPolls++; violation('GPU fence check must be a zero-timeout observation'); }
      const result = clientWaitSync.apply(this, args);
      if (result === this.ALREADY_SIGNALED || result === this.CONDITION_SATISFIED) contextState(this).signaled.add(args[0]);
      return result;
    };
    const deleteSync = proto.deleteSync;
    proto.deleteSync = function(fence) {
      const state = contextState(this), frame = state.frameAtFence.get(fence);
      if (state.signaled.has(fence) && frame > smoke.completedFrame) { smoke.completedFrame = frame; smoke.completedRenders++; }
      deleteSync.call(this, fence); state.pending.delete(fence); state.signaled.delete(fence); state.frameAtFence.delete(fence);
    };
    for (const method of ['bufferData', 'bufferSubData', 'texImage2D', 'texSubImage2D', 'texStorage2D']) {
      const original = proto[method];
      proto[method] = function(...args) {
        smoke.uploads++;
        if (contextState(this).pending.size) { smoke.uploadsWhileBusy++; violation(`${method} queued behind unfinished GPU work`); }
        return original.apply(this, args);
      };
    }
    const getUniformLocation = proto.getUniformLocation;
    proto.getUniformLocation = function(program, name) {
      const location = getUniformLocation.call(this, program, name); if (location !== null) contextState(this).names.set(location, name); return location;
    };
    const uniform1f = proto.uniform1f;
    proto.uniform1f = function(location, value) {
      const state = contextState(this); state.uniforms.set(state.names.get(location), value); return uniform1f.call(this, location, value);
    };
    const drawArrays = proto.drawArrays;
    proto.drawArrays = function(mode, first, count) {
      const state = contextState(this);
      if (state.pending.size) { smoke.drawsWhileBusy++; violation('Draw queued behind unfinished GPU work'); }
      drawArrays.call(this, mode, first, count);
      if (mode === this.POINTS) {
        smoke.count = count; smoke.gl = this;
        state.lastDraw = { count, simTime: state.uniforms.get('u_simTimeMyr') ?? smoke.simTime, alpha: state.uniforms.get('u_alpha'), span: state.uniforms.get('u_spanMyr') };
      }
      if (mode === this.LINES) smoke.frames++;
    };
    const toBlob = HTMLCanvasElement.prototype.toBlob;
    HTMLCanvasElement.prototype.toBlob = function(...args) {
      const state = canvasContexts.get(this);
      if (state) {
        if (state.pending.size) { smoke.capturesWhileBusy++; violation('PNG encoder called before the render fence completed'); }
        smoke.captures.push({ ...state.lastDraw, width: this.width, height: this.height, outstanding: state.pending.size });
      }
      return toBlob.apply(this, args);
    };
    smoke.snapshot = () => {
      const { frames, count, simTime, errors, violations, maxOutstanding, fences, completedRenders, completedFrame, polls, uploads, uploadsWhileBusy, drawsWhileBusy, capturesWhileBusy, badPolls, viewerErrors } = smoke;
      return { frames, count, simTime, errors, violations, maxOutstanding, fences, completedRenders, completedFrame, polls, uploads, uploadsWhileBusy, drawsWhileBusy, capturesWhileBusy, badPolls, viewerErrors,
        outstanding: [...contexts.values()].reduce((sum, state) => sum + state.pending.size, 0) };
    };
    smoke.evidence = () => {
      // Only explicit capture/final checkpoints query sticky GL errors. The
      // normal draw instrumentation is counters/Set membership, not a GPU wait.
      for (const gl of contexts.keys()) for (let i = 0; i < 16; i++) {
        const error = gl.getError(); if (error === gl.NO_ERROR) break; smoke.errors.push(error);
      }
      return smoke.snapshot();
    };
  });
  stage = 'first-valid-draw';
  await page.goto(base + '/?renderer=webgl');
  await page.waitForFunction(() => (window.__smoke.frames > 0 && window.__smoke.count > 0) || window.__smoke.viewerErrors > 0, null, { timeout: 45000 });
  assert.equal(await page.evaluate(() => window.__smoke.viewerErrors), 0, 'Renderer failed before its first valid frame');
  stage = 'exercise-completed-paused-renders';
  // Do not impose a minimum frame rate during the 1.5 s idle grace period.
  // Explicit camera invalidations request 10 actual completed GPU renders,
  // even on software graphics where the idle loop may draw only a few times.
  for (let i = 0; i < 10; i++) {
    const targetFrame = await page.evaluate(view => {
      const target = window.__smoke.frames + 1;
      window.dispatchEvent(new CustomEvent('galaxy-camera', { detail: { view } }));
      return target;
    }, i % 2 ? 'reset' : 'top');
    await page.waitForFunction(target => window.__smoke.completedFrame >= target || window.__smoke.viewerErrors > 0, targetFrame, { timeout: 15000 });
    assert.equal(await page.evaluate(() => window.__smoke.viewerErrors), 0, 'Renderer failed during explicit paused redraws');
  }
  assert((await page.evaluate(() => window.__smoke.completedRenders)) >= 10, 'Ten renders must complete, not merely be submitted');
  stage = 'initial-preview-publication';
  await eventually(async () => (await api('/api/session/' + sessionId)).diagnostics.preview_count > 512);
  const ready = await api('/api/session/' + sessionId);
  await page.waitForFunction(count => window.__smoke.count === count, ready.diagnostics.preview_count);
  stage = 'paused-png-capture';
  const pausedCapture = await capturePng(page, 'observatory-paused-capture.png');
  assert.equal(pausedCapture.encodedFrame.simTime, 0);
  const initial = { ...pausedCapture.queue, lit: pausedCapture.lit };
  assert(initial.lit > 25);
  assert.deepEqual(initial.errors, []);
  const canvasBox = await page.locator('#webgl-preview-canvas').boundingBox();
  assert(canvasBox.y < 200, 'Preview belongs above the fold');
  await page.screenshot({ path: join(output, 'observatory-desktop.png'), fullPage: true });
  stage = 'paused-budget-and-idle';
  await page.evaluate(id => new Promise(resolve => {
    const socket = new WebSocket('ws://' + location.host + '/ws/control/' + id);
    socket.onopen = () => { socket.send(JSON.stringify({ kind: 'set_preview_budget', particle_budget: 128 })); socket.close(); resolve(); };
  }), sessionId);
  await page.waitForFunction(() => window.__smoke.count === 128);
  assert.equal((await api('/api/session/' + sessionId)).sim_time_myr, 0, 'Budget changes must not advance physics time');
  // Wait for the last submitted frame to finish, not for an assumed GPU
  // duration. A renderer that never becomes idle still fails this deadline.
  await page.waitForFunction(() => window.__smoke.snapshot().outstanding === 0, null, { timeout: 15000 });
  const pausedFrames = await page.evaluate(() => window.__smoke.frames);
  await page.waitForTimeout(400);
  assert.equal(await page.evaluate(() => window.__smoke.frames), pausedFrames, 'Paused stationary views must stop redrawing');
  await page.locator('[data-camera="top"]').click();
  await page.waitForFunction(before => window.__smoke.frames > before, pausedFrames);
  const workerCount = await page.evaluate(() => window.__smoke.workers.length);
  stage = 'stream-reconnect';
  await page.evaluate(() => window.__smoke.workers.at(-1).onmessage({ data: { kind: 'closed' } }));
  await page.waitForFunction(count => window.__smoke.workers.length > count, workerCount);
  await api('/api/session/' + sessionId + '/resume', {});
  stage = 'streaming-png-capture';
  await page.waitForFunction(() => window.__smoke.simTime > 0, null, { timeout: 20000 });
  const streamingCapture = await capturePng(page, 'observatory-streaming-capture.png');
  assert(streamingCapture.encodedFrame.simTime > 0, 'Streaming PNG must contain an advanced published state');
  assert.equal(streamingCapture.encodedFrame.count, 128, 'Capture preserves the actual preview budget');
  await api('/api/session/' + sessionId + '/pause', {});
  const queue = await page.evaluate(() => window.__smoke.evidence());
  assert.equal(queue.maxOutstanding, 1); assert(queue.completedRenders >= 10 && queue.polls > 0 && queue.uploads > 0, 'Actual completed GPU queue instrumentation must be exercised');
  for (const key of ['uploadsWhileBusy', 'drawsWhileBusy', 'capturesWhileBusy', 'badPolls']) assert.equal(queue[key], 0, key);
  assert.deepEqual(queue.errors, []); assert.deepEqual(queue.violations, []);
  stage = 'context-loss-and-mobile-fallback';
  await page.evaluate(() => window.__smoke.gl.getExtension('WEBGL_lose_context').loseContext());
  await page.waitForFunction(() => !document.getElementById('webgl-preview-canvas') && document.getElementById('viewer-status').textContent.includes('JSON'));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: join(output, 'observatory-mobile.png'), fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'Mobile UI must not overflow horizontally');
  stage = 'wasm-resize';
  await page.goto(base + '/?renderer=wasm');
  await page.waitForFunction(() => document.getElementById('viewer-status').textContent.includes('WASM'));
  await page.setViewportSize({ width: 1200, height: 800 });
  await page.waitForFunction(() => {
    const canvas = document.getElementById('preview-canvas');
    const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    let lit = 0;
    for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 12 || pixels[i + 1] > 16 || pixels[i + 2] > 26) lit++;
    return lit > 25;
  });
  assert.deepEqual(errors, []);
  const report = { ok: true, initial, pausedBudget: 128, reconnect: true, contextLossFallback: true, wasmResize: true, pausedCapture, streamingCapture, queue, output };
  await writeFile(join(output, 'webgl-smoke-report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report));
} catch (error) {
  const report = { ok: false, stage, error: String(error.stack ?? error), sessionId, pageErrors: errors, console: browserLogs, failedRequests, output };
  if (page) try {
    report.browser = await bounded(page.evaluate(() => ({ url: location.href, viewerStatus: document.getElementById('viewer-status')?.textContent,
      stats: window.__smoke?.snapshot?.(), workerCount: window.__smoke?.workers.length,
      captures: window.__smoke?.captures, webglCanvas: !!document.getElementById('webgl-preview-canvas') })), 3000);
  } catch (failure) { report.browserEvidenceError = String(failure); }
  if (sessionId) try { report.session = await bounded(api('/api/session/' + sessionId), 5000); }
  catch (failure) { report.sessionEvidenceError = String(failure); }
  await writeFile(join(output, 'webgl-smoke-failure.json'), JSON.stringify(report, null, 2)).catch(failure => console.error('Unable to save browser failure evidence:', failure));
  console.error(JSON.stringify(report));
  throw error;
} finally {
  try { await browser?.close(); }
  finally { if (sessionId) await api('/api/session/' + sessionId + '/stop', {}); }
}
