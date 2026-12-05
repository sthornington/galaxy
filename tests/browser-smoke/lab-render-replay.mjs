// Presentation-only A/B replay of captured NLM1 bytes. No API, socket or CUDA.
// Run the same FRAME_FILE/SUMMARY_FILE with old/new RENDER_STATIC_DIR values.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, mkdir, mkdtemp, writeFile, access } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const framePath = process.env.FRAME_FILE && resolve(process.env.FRAME_FILE);
const summaryPath = process.env.SUMMARY_FILE && resolve(process.env.SUMMARY_FILE);
assert(framePath && summaryPath, 'FRAME_FILE and SUMMARY_FILE are required captured local fixtures');
const requestedStatic = resolve(process.env.RENDER_STATIC_DIR ?? fileURLToPath(new URL('../../crates/sim-server/static', import.meta.url)));
let labDirectory = join(requestedStatic, 'lab');
try { await access(join(labDirectory, 'renderer.mjs')); } catch { labDirectory = requestedStatic; }
const output = process.env.SMOKE_OUTPUT_DIR ? resolve(process.env.SMOKE_OUTPUT_DIR) : await mkdtemp(join(tmpdir(), 'lab-render-replay-'));
await mkdir(output, { recursive: true });
const [frameBytes, summaryBytes] = await Promise.all([readFile(framePath), readFile(summaryPath)]);
const summary = JSON.parse(summaryBytes.toString('utf8'));
assert(summary.config && summary.module === 'liquid' && summary.bounds_m?.length === 6, 'SUMMARY_FILE must contain the captured liquid LabSummary object');
const sources = new Map();
for (const name of ['renderer', 'model', 'math', 'surface', 'gpu-queue', 'protocol', 'interface', 'playback']) {
  if (['interface', 'playback'].includes(name)) { try { await access(join(labDirectory, `${name}.mjs`)); } catch { continue; } }
  sources.set(`/lab/${name}.mjs`, { path: join(labDirectory, `${name}.mjs`), bytes: await readFile(join(labDirectory, `${name}.mjs`)) });
}
sources.set('/viewer-shared.mjs', { path: join(dirname(labDirectory), 'viewer-shared.mjs'), bytes: await readFile(join(dirname(labDirectory), 'viewer-shared.mjs')) });
const modes = [
  { name: 'surface-milk', settings: { surface: true, material: 'milk', field: 'pressure' } },
  { name: 'surface-pressure', settings: { surface: true, material: 'field', field: 'pressure' } },
  { name: 'particles-pressure', settings: { surface: false, material: 'field', field: 'pressure' } },
];
const report = {
  ok: false, presentationOnly: true, liveSimulation: false, fpsBenchmark: false,
  renderStaticDirectory: requestedStatic, resolvedLabDirectory: labDirectory,
  frameFile: framePath, frameSha256: hash(frameBytes), frameBytes: frameBytes.length,
  summaryFile: summaryPath, summarySha256: hash(summaryBytes), config: summary.config,
  summaryTime: summary.time_s, canvasCssSize: [1120, 720], camera: 'oblique',
  sourceFiles: [...sources].map(([url, file]) => ({ url, path: file.path, sha256: hash(file.bytes) })),
  captures: [], errors: [], console: [], requests: [], graphics: [],
};
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const graphics = process.env.LAB_HARDWARE_WEBGL === '1'
  ? ['--ignore-gpu-blocklist', '--disable-software-rasterizer', '--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface']
  : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const browser = await chromium.launch({ args: ['--no-sandbox', '--use-gl=angle', ...graphics] });
let page;
try {
  page = await browser.newPage({ viewport: { width: 1120, height: 720 }, deviceScaleFactor: 1 });
  page.setDefaultTimeout(60_000);
  page.on('pageerror', error => report.errors.push(String(error)));
  page.on('console', message => { if (['error', 'warning'].includes(message.type())) report.console.push({ type: message.type(), text: message.text() }); });
  await page.route('**/*', async route => {
    const request = route.request(), url = new URL(request.url());
    report.requests.push({ method: request.method(), url: url.href });
    if (url.origin !== 'http://replay.test' || request.method() !== 'GET') { report.errors.push(`Unexpected request: ${url}`); return route.abort(); }
    if (sources.has(url.pathname)) return route.fulfill({ contentType: 'text/javascript', body: sources.get(url.pathname).bytes });
    if (url.pathname === '/fixture/frame.nlm') return route.fulfill({ contentType: 'application/octet-stream', body: frameBytes });
    if (url.pathname === '/fixture/summary.json') return route.fulfill({ contentType: 'application/json', body: summaryBytes });
    if (url.pathname === '/') return route.fulfill({ contentType: 'text/html', body: '<!doctype html><html><head><link rel="icon" href="data:,"><style>html,body{margin:0;width:1120px;height:720px;overflow:hidden;background:#0b121a}canvas{display:block;width:1120px;height:720px;outline:none}</style></head><body><canvas width="1120" height="720" tabindex="0"></canvas></body></html>' });
    report.errors.push(`Unexpected local request: ${url.pathname}`); return route.abort();
  });
  await page.addInitScript(() => {
    window.WebSocket = class { constructor() { throw new Error('Live sockets are forbidden in renderer replay'); } };
  });
  await page.goto('http://replay.test/');
  await page.evaluate(async () => {
    const [{ createRenderer }, { sceneFromSummary, addDerivedRanges }, { decodeFrame }, summary, bytes] = await Promise.all([
      import('/lab/renderer.mjs'), import('/lab/model.mjs'), import('/lab/protocol.mjs'),
      fetch('/fixture/summary.json').then(response => response.json()), fetch('/fixture/frame.nlm').then(response => response.arrayBuffer()),
    ]);
    const scene = sceneFromSummary(summary), frame = addDerivedRanges(decodeFrame(bytes), scene);
    window.replay = { createRenderer, scene, frame, modes: [], activeRenderer: null, activeCanvas: null };
    // Let the fixed CSS layout settle before capture requests can be cancelled
    // by the renderer's initial ResizeObserver notification.
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
  for (const mode of modes) {
    const result = await page.evaluate(async ({ name, settings }) => {
      const state = window.replay;
      state.activeRenderer?.dispose(); state.activeCanvas?.remove();
      const old = document.querySelector('canvas'); if (old) old.remove();
      const canvas = document.createElement('canvas'); canvas.width = 1120; canvas.height = 720; canvas.tabIndex = 0; document.body.append(canvas);
      const metrics = { name, settings, statuses: [], rendererErrors: [], capabilities: [], glErrors: [], draws: 0, fenceSubmissions: 0, maximumOutstandingFences: 0, outstandingAtCapture: null, cancelledCaptureRetries: 0 };
      state.modes.push(metrics); state.activeCanvas = canvas;
      const getContext = canvas.getContext.bind(canvas), fences = new Set(); let gl = null;
      canvas.getContext = (type, options) => {
        const context = getContext(type, options);
        if (type === 'webgl2' && context && !gl) {
          gl = context;
          const fenceSync = gl.fenceSync.bind(gl), deleteSync = gl.deleteSync.bind(gl);
          gl.fenceSync = (...args) => { const fence = fenceSync(...args); if (fence) fences.add(fence); metrics.fenceSubmissions++; metrics.maximumOutstandingFences = Math.max(metrics.maximumOutstandingFences, fences.size); return fence; };
          gl.deleteSync = fence => { fences.delete(fence); return deleteSync(fence); };
        }
        return context;
      };
      const renderer = state.createRenderer(canvas, {
        onStatus: status => metrics.statuses.push(status), onError: error => metrics.rendererErrors.push(String(error)),
        onCapabilities: capability => metrics.capabilities.push(capability),
        onStats: stats => { metrics.draws += stats.draws ?? 0; metrics.lastStats = { count: stats.count, time: stats.time, surface: stats.surface, scale: stats.scale }; },
      });
      state.activeRenderer = renderer;
      renderer.setScene(state.scene); renderer.setCamera('oblique');
      renderer.configure({ domain: true, obstacle: true, radius: 1, ...settings });
      if (!renderer.pushFrame(state.frame)) throw new Error('Captured frame was rejected');
      let blob = null;
      for (let retry = 0; retry < 3 && !blob; retry++) {
        let timer;
        try {
          blob = await Promise.race([renderer.capture(), new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Renderer capture fence timed out')), 60_000); })]);
        } finally { clearTimeout(timer); }
        if (!blob) metrics.cancelledCaptureRetries++;
      }
      if (!blob || blob.type !== 'image/png') throw new Error('Renderer did not return an actual PNG capture');
      // Bounded evidence barrier only AFTER the real capture completion fence.
      // No per-draw getError, finish, synchronous readPixels, or FPS assertions.
      metrics.outstandingAtCapture = fences.size;
      for (let i = 0; i < 16; i++) { const error = gl.getError(); if (error === gl.NO_ERROR) break; metrics.glErrors.push(error); }
      metrics.canvasPixels = [canvas.width, canvas.height]; metrics.contextLost = gl.isContextLost();
      metrics.graphicsRenderer = gl.getParameter(gl.RENDERER); metrics.graphicsVersion = gl.getParameter(gl.VERSION);
      metrics.frame = { time: state.frame.time, sequence: String(state.frame.sequence), count: state.frame.count, generation: state.frame.generation, ranges: state.frame.ranges };
      const dataUrl = await new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = () => reject(reader.error); reader.readAsDataURL(blob); });
      renderer.dispose(); state.activeRenderer = null;
      return { metrics, png: dataUrl.split(',')[1] };
    }, mode);
    const png = Buffer.from(result.png, 'base64');
    assert(png.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])), 'Capture has invalid PNG signature');
    const imagePath = join(output, `${mode.name}.png`);
    await writeFile(imagePath, png);
    report.captures.push({ ...result.metrics, imagePath, pngSha256: hash(png), pngBytes: png.length });
    assert.deepEqual(result.metrics.rendererErrors, []); assert.deepEqual(result.metrics.glErrors, []);
    assert.equal(result.metrics.contextLost, false); assert.equal(result.metrics.outstandingAtCapture, 0);
    assert(result.metrics.maximumOutstandingFences <= 1 && result.metrics.fenceSubmissions > 0, 'Capture did not use the bounded GPU fence path');
    if (mode.settings.surface) assert(result.metrics.capabilities.some(value => value.surface) && result.metrics.lastStats?.surface, 'Requested surface silently fell back to particles');
  }
  assert.deepEqual(report.errors, []);
  report.ok = true;
} catch (error) {
  report.failure = String(error?.stack ?? error);
  if (page) { try { report.graphics = await page.evaluate(() => window.replay?.modes ?? []); } catch {} }
  throw error;
} finally {
  await writeFile(join(output, 'result.json'), JSON.stringify(report, null, 2) + '\n');
  await browser.close();
  console.log(JSON.stringify({ ok: report.ok, output, frameSha256: report.frameSha256, captures: report.captures.length, failure: report.failure }));
}
