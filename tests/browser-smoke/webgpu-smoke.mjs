// Software WebGPU pipeline test. All HTTP and WebSocket data are local fixtures;
// no simulation server or CUDA device is used.
import assert from 'node:assert/strict';
import { readFile, mkdtemp } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const renderer = process.env.SMOKE_RENDERER ?? 'webgpu';
const count = 1024;
const packet = Buffer.alloc(152 + count * 16);
packet.write('GPKT'); packet.writeUInt32LE(3, 4); packet.writeUInt32LE(count, 16);
packet.writeBigUInt64LE(1n, 80);
const ranges = [-20, -20, -2, 40, 40, 4, -200, -200, -200, 400, 400, 400, 16, 8];
ranges.forEach((value, i) => packet.writeFloatLE(value, 96 + i * 4));
for (let i = 0; i < count; i++) {
  const angle = i * 2.39996, radius = 16 * Math.sqrt(i / count);
  const x = Math.cos(angle) * radius, y = Math.sin(angle) * radius, z = Math.sin(i) * 0.3;
  const offset = 152 + i * 16;
  [x, y, z].forEach((value, axis) => packet.writeUInt16LE(Math.round((value - ranges[axis]) / ranges[3 + axis] * 65535), offset + axis * 2));
  for (let field = 3; field < 7; field++) packet.writeUInt16LE(32768, offset + field * 2);
  packet[offset + 14] = i % 8 === 0 ? 4 : 1; packet[offset + 15] = 255;
}
const session = { id: 'webgpu-fixture', state: 'paused', name: 'WebGPU fixture', sim_time_myr: 0,
  particle_count: count, preview_particle_budget: 524288, diagnostics: { preview_count: count } };
const browser = await chromium.launch({ args: [
  '--no-sandbox', '--enable-unsafe-webgpu', '--use-vulkan=swiftshader', '--enable-features=Vulkan',
  '--disable-vulkan-surface', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
] });
const errors = [], logs = [];
try {
  const page = await browser.newPage({ viewport: { width: 1512, height: 982 } });
  page.on('pageerror', error => errors.push(String(error)));
  await page.route('**/*', async route => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    if (path.startsWith('/api/')) {
      if (path === '/api/client-log') logs.push(route.request().postDataJSON());
      const json = path === '/api/sessions' ? [session] : path === '/api/presets' || path === '/api/checkpoints' ? [] : path.startsWith('/api/session/') ? session : {};
      await route.fulfill({ json }); return;
    }
    const filename = path === '/' ? 'index.html' : path.slice(1);
    if (!/^[a-z0-9/_.-]+$/i.test(filename)) { await route.abort(); return; }
    const body = await readFile(new URL('../../crates/sim-server/static/' + filename, import.meta.url));
    const contentType = filename.endsWith('.html') ? 'text/html' : filename.endsWith('.css') ? 'text/css' : filename.endsWith('.wasm') ? 'application/wasm' : 'text/javascript';
    await route.fulfill({ body, contentType });
  });
  await page.routeWebSocket(/\/ws\//, socket => {
    if (socket.url().includes('/ws/frames/')) socket.send(packet);
  });
  await page.addInitScript(() => {
    // Playwright's routeWebSocket fixture intercepts the page socket. The
    // real-server WebGL smoke separately exercises the worker transport.
    window.Worker = undefined;
    window.__gpuSmoke = { submissions: 0, vertices: 0 };
    if (typeof GPUQueue !== 'undefined') {
      const submit = GPUQueue.prototype.submit;
      GPUQueue.prototype.submit = function(...args) { window.__gpuSmoke.submissions++; return submit.apply(this, args); };
      const draw = GPURenderPassEncoder.prototype.draw;
      GPURenderPassEncoder.prototype.draw = function(vertices, ...args) { window.__gpuSmoke.vertices = Math.max(window.__gpuSmoke.vertices, vertices); return draw.call(this, vertices, ...args); };
    }
    const drawArrays = WebGL2RenderingContext.prototype.drawArrays;
    WebGL2RenderingContext.prototype.drawArrays = function(mode, first, vertices) {
      drawArrays.call(this, mode, first, vertices);
      if (mode === this.LINES) window.__gpuSmoke.submissions++;
      if (mode === this.POINTS) window.__gpuSmoke.vertices = Math.max(window.__gpuSmoke.vertices, vertices);
    };
  });
  await page.goto('http://localhost:18082/?renderer=' + renderer);
  await page.waitForFunction(() => window.__gpuSmoke.submissions > 3, null, { timeout: 30000 });
  const result = await page.evaluate(renderer => ({ ...window.__gpuSmoke,
    status: document.getElementById('viewer-status').textContent, canvas: !!document.getElementById(renderer + '-preview-canvas') }), renderer);
  assert(result.canvas, 'Requested GPU renderer must remain active, without falling back');
  assert.equal(result.vertices, count * (renderer === 'webgpu' ? 6 : 1));
  assert.deepEqual(errors, []);
  assert(!logs.some(log => ['init-failed', 'uncaptured-error', 'first-frame-failed'].includes(log.event)), JSON.stringify(logs));
  const capturePixels = () => page.evaluate(() => new Promise(resolve => {
    window.dispatchEvent(new CustomEvent('galaxy-capture', { detail: { done: async blob => {
      const bitmap = await createImageBitmap(blob);
      const canvas = document.createElement('canvas'); canvas.width = bitmap.width; canvas.height = bitmap.height;
      const context = canvas.getContext('2d'); context.drawImage(bitmap, 0, 0); bitmap.close();
      const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
      let lit = 0;
      for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 25 || pixels[i + 1] > 35 || pixels[i + 2] > 45) lit++;
      resolve({ bytes: blob.size, lit });
    } } }));
  }));
  const capture = await capturePixels();
  assert(capture.bytes > 1000 && capture.lit > 25, 'GPU capture must contain visible rendered particles');
  await page.locator('[data-component="stars"]').uncheck();
  await page.locator('[data-component="gas"]').uncheck();
  const hidden = await capturePixels();
  assert(hidden.lit < capture.lit * 0.3, 'Component toggles must hide actual rendered particles');
  await page.locator('[data-component="stars"]').check();
  await page.locator('[data-component="gas"]').check();
  await page.locator('#field-select').selectOption('velocity');
  assert.match(await page.locator('#field-legend').textContent(), /350 km\/s/);
  assert((await capturePixels()).lit > 25);
  await page.locator('#field-select').selectOption('natural');
  const imageDownload = page.waitForEvent('download');
  await page.locator('#screenshot-btn').click();
  assert.match((await imageDownload).suggestedFilename(), /\.png$/);
  let video = 'unavailable';
  if (await page.evaluate(() => !!window.MediaRecorder && !!HTMLCanvasElement.prototype.captureStream)) {
    await page.locator('#record-btn').click();
    await page.locator('[data-camera="top"]').click();
    await page.waitForTimeout(1200);
    const download = page.waitForEvent('download');
    await page.locator('#record-btn').click();
    video = (await download).suggestedFilename();
    assert.match(video, /\.(webm|mp4)$/);
  }
  const output = process.env.SMOKE_OUTPUT_DIR ?? await mkdtemp(join(tmpdir(), 'galaxy-webgpu-'));
  await page.screenshot({ path: join(output, 'observatory-' + renderer + '.png'), fullPage: true });
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ ok: true, renderer, software: true, ...result, capture, componentLayers: true, velocityField: true, video, output }));
} catch (error) {
  throw new Error(error.message + '\nWebGPU client reports: ' + JSON.stringify(logs));
} finally { await browser.close(); }
