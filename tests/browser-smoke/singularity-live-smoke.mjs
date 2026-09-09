// Real CUDA field + real software WebGL2. No simulation sessions are modified.
// Run under the science validation lock against an isolated server.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const base = process.env.SMOKE_BASE_URL ?? 'http://127.0.0.1:18082';
assert(new URL(base).port !== '8080' || process.env.SMOKE_ALLOW_LIVE === '1', 'Default to an isolated server; explicitly opt in to live presentation checks.');
const output = process.env.SMOKE_OUTPUT_DIR ?? await mkdtemp(join(tmpdir(), 'singularity-smoke-'));
await mkdir(output, { recursive: true });
const result = { ok: false, base, illustrationOnly: true, independentPdeSimulation: false, macFpsBenchmark: false, errors: [], captures: [], requests: [] };
const browser = await chromium.launch({ args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
let page;
try {
  page = await browser.newPage({ viewport: { width: 1512, height: 982 }, deviceScaleFactor: 1 });
  page.setDefaultTimeout(30000);
  page.on('pageerror', error => result.errors.push(String(error)));
  page.on('request', request => {
    const path = new URL(request.url()).pathname;
    if (request.method() !== 'GET') result.requests.push({ method: request.method(), path });
  });
  await page.addInitScript(() => {
    window.__sgx = { draws: 0, headDraws: 0, movingIntermediateDraws: 0, maximumFences: 0,
      activeFences: 0, uploadsWhileBusy: 0, gl: null, presentations: [] };
    const getContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function(type, options) {
      const gl = getContext.call(this, type, options);
      if (type === 'webgl2' && gl && window.__sgx.gl !== gl) {
        window.__sgx.gl = gl;
        const fences = new Set(), draw = gl.drawArraysInstanced.bind(gl), create = gl.fenceSync.bind(gl), remove = gl.deleteSync.bind(gl);
        const locations = new Map(), moving = new Map(), state = {};
        let bound = null;
        const location = gl.getUniformLocation.bind(gl), scalar = gl.uniform1f.bind(gl), integer = gl.uniform1i.bind(gl);
        const bind = gl.bindBuffer.bind(gl), upload = gl.bufferData.bind(gl);
        gl.getUniformLocation = (...args) => { const value = location(...args); locations.set(value, args[1]); return value; };
        gl.uniform1f = (at, value) => { state[locations.get(at)] = value; return scalar(at, value); };
        gl.uniform1i = (at, value) => { state[locations.get(at)] = value; return integer(at, value); };
        gl.bindBuffer = (target, value) => { if (target === gl.ARRAY_BUFFER) bound = value; return bind(target, value); };
        gl.bufferData = (target, value, ...rest) => {
          if (fences.size) window.__sgx.uploadsWhileBusy++;
          if (target === gl.ARRAY_BUFFER && value instanceof Float32Array) {
            let changed = false;
            for (let i = 0; i + 20 < Math.min(value.length, 21 * 32); i += 21)
              changed ||= value[i + 20] > .5 && Math.hypot(value[i] - value[i + 10], value[i + 1] - value[i + 11], value[i + 2] - value[i + 12]) > 1e-12;
            moving.set(bound, changed);
          }
          return upload(target, value, ...rest);
        };
        gl.drawArraysInstanced = (...args) => {
          window.__sgx.draws++;
          if (state.uHeads === 1 && state.uGuide === 0) {
            window.__sgx.headDraws++;
            if (state.uAlpha > .001 && state.uAlpha < .999 && moving.get(bound)) window.__sgx.movingIntermediateDraws++;
          }
          return draw(...args);
        };
        gl.fenceSync = (...args) => { const fence = create(...args); if (fence) fences.add(fence); window.__sgx.activeFences = fences.size; window.__sgx.maximumFences = Math.max(window.__sgx.maximumFences, fences.size); return fence; };
        gl.deleteSync = fence => { fences.delete(fence); window.__sgx.activeFences = fences.size; return remove(fence); };
      }
      return gl;
    };
    addEventListener('DOMContentLoaded', () => {
      const canvas = document.getElementById('singularity-canvas');
      new MutationObserver(() => {
        if (canvas.dataset.geometry && window.__sgx.presentations.length < 3000) window.__sgx.presentations.push({
          geometry: canvas.dataset.geometry, s: Number(canvas.dataset.presentationS), alpha: Number(canvas.dataset.interpolationAlpha),
          snapshot: Number(document.getElementById('displayed-s').textContent), activeFences: window.__sgx.activeFences });
      }).observe(canvas, { attributes: true, attributeFilter: ['data-presentation-s', 'data-interpolation-alpha', 'data-geometry'] });
    });
  });
  const seek = async s => {
    await page.locator('#model-time').evaluate((input, value) => { input.value = String(value); input.dispatchEvent(new Event('input', { bubbles: true })); }, s);
    await page.waitForFunction(value => Math.abs(Number(document.getElementById('displayed-s').textContent) - value) < 0.001
      && Number(document.getElementById('singularity-canvas').dataset.interpolationAlpha) === 1 && window.__sgx.activeFences === 0, s);
  };
  const capture = async name => {
    const path = join(output, name + '.png');
    await page.waitForFunction(() => window.__sgx.activeFences === 0);
    await page.screenshot({ path, fullPage: true });
    const canvas = join(output, name + '-canvas.png');
    const bytes = await page.locator('#singularity-canvas').screenshot({ path: canvas });
    const item = { path, canvas, canvasSha256: createHash('sha256').update(bytes).digest('hex') };
    result.captures.push(item); return item;
  };
  await page.goto(base + '/singularity/');
  await page.waitForFunction(() => document.getElementById('displayed-s').textContent === '0.000');
  assert.equal(await page.locator('#geometry-mode').inputValue(), 'paths');
  assert.equal(await page.locator('#detail').inputValue(), '384');
  assert.equal(await page.locator('#view-mode').inputValue(), 'core');
  assert.match(await page.locator('#model-disclaimer').textContent(), /not the paper|not.*solution/i);
  assert.match(await page.locator('body').textContent(), /singular forcing/i);
  assert.match(await page.locator('#render-status').textContent(), /WebGL2/);
  assert(await page.locator('a[data-studio-module="singularity"][aria-current="page"]').isVisible());
  assert.match(await page.locator('#render-status').textContent(), /dye heads.*trails/);
  await capture('desktop-newborn-dye');
  await seek(.4);
  await capture('desktop-dye-inflow');
  await page.locator('#play').click();
  await page.waitForFunction(() => window.__sgx.movingIntermediateDraws >= 1
    && window.__sgx.presentations.some(p => p.alpha > .001 && p.alpha < .999 && p.s < p.snapshot),
  undefined, { timeout: 45000 });
  await page.locator('#play').click();
  await page.waitForFunction(() => document.getElementById('play').textContent.includes('Play'));
  result.interpolation = await page.evaluate(() => ({ movingDraws: window.__sgx.movingIntermediateDraws,
    // Dataset writes occur in onPresented, after its fence completes. A new
    // draw may already be queued when MutationObserver runs; that is valid.
    completed: window.__sgx.presentations.filter(p => p.alpha > .001 && p.alpha < .999 && p.s < p.snapshot) }));
  // Explicit seek establishes a new epoch: the final target must stay authoritative.
  const oldRequest = page.waitForRequest(r => r.url().endsWith('/api/singularity/pathlines') && JSON.parse(r.postData() ?? '{}').s === 6);
  await page.locator('#model-time').evaluate(input => { input.value = '6'; input.dispatchEvent(new Event('input', { bubbles: true })); });
  await oldRequest;
  await seek(2);
  const core = await capture('desktop-paths-core');
  const beforeColorRequests = result.requests.length;
  await page.locator('#view-mode').selectOption('world');
  await page.waitForFunction(() => document.getElementById('view-caption').textContent.includes('Fixed world'));
  const world = await capture('desktop-paths-world');
  assert.notEqual(core.canvasSha256, world.canvasSha256);
  await page.locator('#view-mode').selectOption('core');
  await page.locator('#color-field').selectOption('vorticity');
  await page.locator('#color-scale').selectOption('relative');
  await page.waitForFunction(() => document.getElementById('view-caption').textContent.includes('×'));
  const colored = await capture('desktop-core-vorticity');
  assert.notEqual(core.canvasSha256, colored.canvasSha256);
  assert.equal(result.requests.length, beforeColorRequests, 'Color and zoom must not request more CUDA work.');
  assert.equal(await page.locator('#displayed-s').textContent(), '2.000', 'Obsolete seek must not replace final epoch.');
  await page.locator('#geometry-mode').selectOption('streamlines');
  await page.waitForFunction(() => document.getElementById('singularity-canvas').dataset.geometry === 'instantaneous_streamlines');
  assert.match(await page.locator('#presentation-time').textContent(), /not material trajectories/);
  await capture('desktop-optional-streamlines');
  await page.locator('#geometry-mode').selectOption('paths');
  await page.waitForFunction(() => document.getElementById('singularity-canvas').dataset.geometry === 'material_pathlines');
  await seek(12);
  assert.match(await page.locator('#status').textContent(), /cutoff/i);
  await page.locator('#play').click();
  assert.equal(await page.locator('#model-time').inputValue(), '12', 'Playback cannot wrap or cross the finite cutoff.');
  await capture('desktop-finite-cutoff');
  result.desktop = await page.evaluate(() => ({ draws: window.__sgx.draws, headDraws: window.__sgx.headDraws,
    maximumFences: window.__sgx.maximumFences, uploadsWhileBusy: window.__sgx.uploadsWhileBusy,
    glError: window.__sgx.gl.getError(), overflow: document.documentElement.scrollWidth > innerWidth }));
  assert(result.desktop.draws > 0 && result.desktop.headDraws > 0); assert(result.desktop.maximumFences <= 1);
  assert.equal(result.desktop.uploadsWhileBusy, 0); assert.equal(result.desktop.glError, 0); assert.equal(result.desktop.overflow, false);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#detail').selectOption('96');
  await page.waitForFunction(() => document.getElementById('render-status').textContent.includes('96 dye heads'));
  await seek(2);
  await capture('phone-core-vorticity');
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, 'Phone layout must not overflow.');
  await page.locator('#reset').click();
  await page.waitForFunction(() => document.getElementById('displayed-s').textContent === '0.000'
    && document.getElementById('render-status').textContent.includes('8 dye heads') && window.__sgx.activeFences === 0);
  assert.equal(await page.evaluate(() => window.__sgx.gl.getError()), 0);
  assert.deepEqual(result.errors, []);
  assert(result.requests.every(request => request.method === 'POST' && ['/api/singularity/frame', '/api/singularity/pathlines'].includes(request.path)), 'Viewer must not create or mutate physics sessions.');
  result.ok = true;
} catch (error) {
  result.failure = String(error.stack ?? error);
  if (page) { try { await page.screenshot({ path: join(output, 'failure.png'), fullPage: true }); } catch {} }
  throw error;
} finally {
  if (page) {
    try { result.observation = await page.evaluate(() => { const { gl, ...data } = window.__sgx; return data; }); } catch {}
    try { result.finalStatus = await page.locator('body').innerText(); } catch {}
  }
  await browser.close();
  await writeFile(join(output, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify({ ok: result.ok, output, failure: result.failure }));
}
