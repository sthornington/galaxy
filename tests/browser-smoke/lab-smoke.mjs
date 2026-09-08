// Deterministic HTTP/WebSocket fixtures; actual WebGL2 shaders, no CUDA/server.
import assert from 'node:assert/strict';
import { readFile, mkdtemp } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const output = process.env.SMOKE_OUTPUT_DIR ?? await mkdtemp(join(tmpdir(), 'field-browser-'));
const sparse = process.env.SMOKE_SPARSE === '1';
const liquidSpacing = sparse ? 0.008 : 0.004;
const aeroConfig = { module: 'aero', nx: 32, ny: 16, nz: 16, dx_m: 0.0625, dt_s: 0.001,
  density_kg_m3: 1.2, kinematic_viscosity_m2_s: 0.001, reference_velocity_m_s: 1 };
const liquidConfig = { module: 'liquid', spacing_m: liquidSpacing, base_dt_s: 0.001, domain_size_m: [0.18, 0.24, 0.18], rest_density_kg_m3: 1000 };
const presets = [
  { id: 'sphere-channel', module: 'aero', title: 'Flow around a sphere', description: 'A voxelized sphere in a recirculating viscous duct.',
    config: aeroConfig, bounds_m: [0, 0, 0, 2, 1, 1], geometry: [{ kind: 'sphere', center: [0.7, 0.5, 0.5], radius: 0.16 }],
    limitations: ['Periodic duct, not an open wind tunnel. Low-Mach model; no turbulence closure.'] },
  { id: 'foil-channel', module: 'aero', title: 'A finite-span foil', description: 'A NACA0012 section in a periodic channel.',
    config: aeroConfig, bounds_m: [0, 0, 0, 2, 1, 1], geometry: [{ kind: 'foil', center: [0.7, 0.5, 0.5], chord: 0.8, span: 0.6, angle_deg: 12 }], limitations: ['Voxelized boundary.'] },
  { id: 'drop-impact', module: 'liquid', title: 'Milk-drop impact', description: 'A drop meets a pool under gravity.',
    config: liquidConfig, bounds_m: [0, 0, 0, 0.18, 0.24, 0.18], geometry: [{ kind: 'box', center: [0.09, 0, 0.09], size: [0.18, 0.006, 0.18] }],
    limitations: ['Liquid-only model. Air cushioning, bubbles and noncoalescing rebound are not resolved.'] },
  { id: 'gravity-maze', module: 'liquid', title: 'Gravity maze', description: 'Water descends a three-dimensional arrangement of baffles.',
    config: liquidConfig, bounds_m: [0, 0, 0, 0.18, 0.24, 0.18], geometry: [0.07, 0.14, 0.21].map((y, i) => ({ kind: 'box', center: [0.09, y, 0.09], size: i % 2 ? [0.008, 0.08, 0.14] : [0.14, 0.008, 0.14] })), limitations: ['Liquid-only SPH.'] },
];
presets.push({ ...structuredClone(presets.find(preset => preset.id === 'gravity-maze')), id: 'gravity-maze-flip',
  title: 'Incompressible gravity maze', solver_backend: 'cuda_mac_apic', solver_label: 'Incompressible MAC APIC', projection_method: 'mac_mgpcg',
  description: 'Experimental closed-container pressure projection. No capillarity.',
  capabilities: ['incompressible_projection'],
  config: { ...liquidConfig, module: 'liquid_flip', abi_version: 2, surface_tension_n_m: 0, spacing_m: liquidSpacing * 3, markers_per_axis: 3, flip_ratio: 0, pressure_tolerance: 1e-5, volume_warning_fraction: .03 },
  limitations: ['Closed-container projection fixture; not a physical validation.'] });
for (const [id, title] of [['drop-impact-flip', 'Incompressible milk impact'], ['capillary-drop-flip', 'Incompressible capillary drop']]) {
  presets.push({ ...structuredClone(presets.find(preset => preset.id === 'drop-impact')), id, title,
    solver_backend: 'cuda_mac_apic', solver_label: 'Incompressible MAC APIC', projection_method: 'mac_mgpcg',
    capabilities: ['incompressible_projection', 'experimental_capillarity'],
    description: 'Mock presentation of experimental physical surface tension in a pressure-projection solver.',
    config: { ...liquidConfig, module: 'liquid_flip', abi_version: 2, spacing_m: liquidSpacing * 3, markers_per_axis: 3, flip_ratio: 0,
      surface_tension_n_m: .05, pressure_tolerance: 1e-5, volume_warning_fraction: .03 },
    limitations: ['Mock interface diagnostics and fixed display samples; no native capillary or impact validation.'] });
}
for (const preset of presets) preset.validation_status = preset.module === 'aero' ? 'reference-tested' : 'experimental';
for (const preset of presets) preset.resolutions = [
  { id: 'balanced', label: 'Balanced · fixture', config: preset.config },
  { id: 'high', label: 'High · fixture', config: { ...preset.config, ...(preset.module === 'aero' ? { nx: 64, dx_m: 0.03125 } : { spacing_m: 0.004 }) } },
];
const sessions = new Map(), sockets = new Map(), mutations = [], errors = [];
let nextId = 1;
function frame(summary) {
  const records = [], aero = summary.module === 'aero';
  const stride = aero ? (summary.preview_budget < 8192 ? 2 : 1) : 0;
  if (aero) {
    for (let z = 0; z < 16; z += stride) for (let y = 0; y < 16; y += stride) for (let x = 0; x < 32; x += stride) {
      const p = [(x + 0.5) / 16, (y + 0.5) / 16, (z + 0.5) / 16];
      const mask = Math.hypot(p[0] - 0.7, p[1] - 0.5, p[2] - 0.5) < 0.16 ? 2 : 0;
      records.push(...p, 0.8 + 0.5 * Math.sin(p[1] * 6 + summary.time_s), 0.15 * Math.sin(p[0] * 7), 0.08 * Math.cos(p[2] * 5), 10 * Math.sin(p[0] * 3) * Math.cos(p[1] * 4), mask);
    }
  } else {
    const extent = Math.round(0.176 / liquidSpacing), poolLayers = Math.round(0.04 / liquidSpacing);
    for (let z = 1; z < extent; z++) for (let y = 1; y < Math.round(0.2 / liquidSpacing); y++) for (let x = 1; x < extent; x++) {
      const p = [x * liquidSpacing, y * liquidSpacing, z * liquidSpacing];
      if (y <= poolLayers || Math.hypot(p[0] - 0.085, p[1] - 0.155, p[2] - 0.085) < 0.03) records.push(...p, 0.02 * Math.sin(x), y > poolLayers ? -0.3 : 0, 0, summary.config.module === 'liquid_flip' ? 1000 : 1000 + y, 200 * Math.max(0, poolLayers - y));
    }
  }
  const count = records.length / 8; summary.sample_count = count;
  if (!aero) summary.diagnostics.fluid_particles = count;
  const packet = Buffer.alloc(128 + count * 32);
  packet.write('NLM1'); packet.writeUInt32LE(1, 4); packet.writeUInt32LE(aero ? 1 : 2, 8); packet.writeUInt32LE(count, 12);
  packet.writeBigUInt64LE(BigInt(summary.frame_sequence), 16); packet.writeDoubleLE(summary.time_s, 24); packet.writeDoubleLE(0.001, 32);
  summary.bounds_m.forEach((value, i) => packet.writeFloatLE(value, 40 + i * 4)); packet.writeUInt32LE(32, 64);
  if (aero) { [32, 16, 16].forEach((value, i) => packet.writeUInt32LE(value, 72 + i * 4)); packet.writeUInt32LE(stride, 84); }
  const fields = [records.filter((_, i) => i % 8 === 6), records.filter((_, i) => i % 8 === 7)];
  for (let i = 0; i < 2; i++) { packet.writeFloatLE(Math.min(...fields[i]), 88 + i * 8); packet.writeFloatLE(Math.max(...fields[i]), 92 + i * 8); }
  packet.writeDoubleLE(0.012, 104); packet.writeBigUInt64LE(BigInt(summary.completed_steps), 112); packet.writeUInt32LE(summary.sampling_generation, 120);
  records.forEach((value, i) => packet.writeFloatLE(value, 128 + i * 4));
  return packet;
}
const browser = await chromium.launch({ args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
try {
  const page = await browser.newPage({ viewport: { width: 1512, height: 982 } });
  page.on('pageerror', failure => errors.push(String(failure)));
  await page.addInitScript(() => {
    window.__lab = { draws: 0, instances: 0, errors: [] };
    const draw = WebGL2RenderingContext.prototype.drawArraysInstanced;
    WebGL2RenderingContext.prototype.drawArraysInstanced = function(mode, first, count, instances) {
      draw.call(this, mode, first, count, instances); window.__lab.draws++; window.__lab.instances = instances; window.__lab.gl = this;
      const error = this.getError(); if (error && !(error === this.CONTEXT_LOST_WEBGL && window.__lab.expectContextLoss)) window.__lab.errors.push(error);
    };
  });
  await page.route('**/*', async route => {
    const request = route.request(), path = new URL(request.url()).pathname;
    if (path.startsWith('/api/')) {
      let result;
      if (path === '/api/lab/catalog') result = { version: 1, presets, limits: {}, solver_version: 'software-fixture', galaxy_url: 'http://old-sidecar.invalid:8080/', galaxy_port: 8080 };
      else if (['/api/presets', '/api/sessions', '/api/checkpoints'].includes(path)) result = [];
      else if (path === '/api/lab/sessions' && request.method() === 'GET') result = [...sessions.values()].filter(summary => summary.state !== 'stopped');
      else if (path === '/api/lab/sessions') {
        const body = request.postDataJSON(); mutations.push({ path, body });
        const preset = presets.find(item => item.id === body.preset_id);
        result = { ...structuredClone(preset), id: 'fixture-' + nextId++, preset_id: preset.id, config: body.config, state: 'paused', time_s: 0,
          completed_steps: 0, frame_sequence: 1, sampling_generation: 0, preview_budget: body.preview_budget, sample_count: 0,
          diagnostics: { fluid_particles: 2380, max_speed_m_s: 1.3, max_mach: 0.03, mass_relative_error: 0, last_substeps: 2, last_dt_s: 0.0005, max_relative_density_error: 0.02 }, performance: { simulation_seconds_per_wall_second: .25 } };
        if (body.config.module === 'liquid_flip') Object.assign(result.diagnostics, { density_is_prescribed: true, mach_applicable: false,
          pressure_relative_residual: 1e-6, pressure_iterations: 32, max_divergence_s_inv: .02, rms_divergence_s_inv: .001,
          relative_volume_error: .004, active_cells: 10000, grid_cells: 120000 });
        if (body.config.module === 'liquid_flip' && body.config.surface_tension_n_m > 0) Object.assign(result.diagnostics, {
          native_diagnostics_abi_version: 4, capillary_dt_s: .0002, surface_energy_j: .002,
          interface_reconstruction: 'particle_corrected_advected_level_set', curvature_method: 'root_projected_hessian', interface_rebuilt_from_markers: false,
          interface_particle_correction: 'two_sign_escaped_particle_level_set', interface_correction_changes_zero_set: true,
          interface_distance_maintenance: 'pinned_zero_set_eikonal_tail',
          interface_cells: 70, curvature_estimator_disagreement_cells: 4,
          curvature_estimator_disagreement_cosine: .5, curvature_estimator_disagreement_is_rejection: false,
          pls_negative_escaped: 2, pls_positive_escaped: 3, pls_corrected_grid_nodes: 7, pls_positive_tracers: 20,
          pls_reseeded_positive_tracers: 2, pls_negative_undercovered_cells: 0,
          pls_correction_volume_change_m3: -1e-9, pls_correction_area_change_m2: -2e-6, pls_correction_surface_energy_change_j: -1e-7,
          interface_volume_m3: .000201, initial_interface_volume_m3: .0002, relative_interface_volume_error: .005 });
        frame(result); // Populate the actual fixture sample count before the creation reply.
        sessions.set(result.id, result);
      } else {
        assert(path.startsWith('/api/lab/sessions/'), 'Lab must never mutate Galaxy');
        const [, , , , id, action] = path.split('/'), summary = sessions.get(id); assert(summary, path);
        if (action) {
          const body = request.postDataJSON(); mutations.push({ path, body });
          if (action === 'stop') summary.state = 'stopped';
          if (action === 'play') summary.state = 'running';
          if (action === 'pause') summary.state = 'paused';
          if (action === 'step' || action === 'play') { summary.time_s += 0.001; summary.completed_steps++; summary.frame_sequence++; }
          if (action === 'preview') { summary.preview_budget = body.budget; summary.sampling_generation++; summary.frame_sequence++; }
          if (action !== 'stop') for (const socket of sockets.get(id) ?? []) socket.send(frame(summary));
        }
        result = summary;
      }
      await route.fulfill({ json: result }); return;
    }
    const filename = path === '/' ? 'index.html' : path === '/lab/' ? 'lab/index.html' : path.slice(1);
    assert(/^[a-z0-9/_.-]+$/i.test(filename));
    const body = await readFile(new URL('../../crates/sim-server/static/' + filename, import.meta.url));
    await route.fulfill({ body, contentType: filename.endsWith('.html') ? 'text/html' : filename.endsWith('.css') ? 'text/css' : 'text/javascript' });
  });
  await page.routeWebSocket(/\/ws\/lab\//, socket => {
    const id = new URL(socket.url()).pathname.split('/').at(-1);
    const set = sockets.get(id) ?? new Set(); set.add(socket); sockets.set(id, set);
    socket.onClose(() => set.delete(socket)); socket.send(frame(sessions.get(id)));
  });
  async function capturePixels(filename) {
    const pending = page.waitForEvent('download'); await page.locator('#capture').click();
    const download = await pending; assert.match(download.suggestedFilename(), /\.png$/);
    const path = join(output, filename); await download.saveAs(path);
    const bytes = await readFile(path);
    const pixels = await page.evaluate(async base64 => {
      const response = await fetch('data:image/png;base64,' + base64), bitmap = await createImageBitmap(await response.blob());
      const canvas = document.createElement('canvas'); canvas.width = bitmap.width; canvas.height = bitmap.height;
      const context = canvas.getContext('2d'); context.drawImage(bitmap, 0, 0); bitmap.close();
      const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
      let lit = 0, colorful = 0;
      for (let i = 0; i < rgba.length; i += 4) {
        if (Math.max(rgba[i], rgba[i + 1], rgba[i + 2]) > 80) lit++;
        if (Math.max(rgba[i], rgba[i + 1], rgba[i + 2]) - Math.min(rgba[i], rgba[i + 1], rgba[i + 2]) > 35) colorful++;
      }
      return { lit, colorful };
    }, bytes.toString('base64'));
    return { ...pixels, bytes: bytes.length };
  }
  await page.goto('http://localhost:18082/');
  for (const width of [390, 768, 1512]) {
    await page.setViewportSize({ width, height: 982 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'Unified Galaxy header must not overflow');
    assert.equal(await page.locator('[data-studio-module="galaxy"]').getAttribute('aria-current'), 'page');
    await page.screenshot({ path: join(output, 'studio-galaxy-' + width + '.png'), fullPage: true });
  }
  await page.locator('[data-studio-module="aero"]').click();
  await page.waitForURL('**/lab/?module=aero');
  assert.equal(await page.locator('#galaxy-link').getAttribute('href'), '/', 'Legacy catalog sidecar fields cannot change same-origin navigation');
  await page.locator('[data-preset="sphere-channel"]').click();
  await page.waitForFunction(() => window.__lab.draws > 0);
  assert.equal(await page.locator('#scene-title').textContent(), 'Flow around a sphere');
  assert.match(await page.locator('#validation-badge').textContent(), /not aerodynamic certification/);
  await page.waitForTimeout(400);
  const idle = await page.evaluate(() => window.__lab.draws); await page.waitForTimeout(200);
  assert.equal(await page.evaluate(() => window.__lab.draws), idle, 'Stationary paused view must not draw continuously');
  await page.locator('[data-camera="top"]').click();
  await page.waitForFunction(before => window.__lab.draws > before, idle);
  await page.locator('[data-camera="perspective"]').click();
  await page.locator('#color-field').selectOption('pressure');
  assert.match(await page.locator('#legend-label').textContent(), /pressure.*Pa/i);
  await page.locator('#color-field').selectOption('density');
  assert.match(await page.locator('#legend-label').textContent(), /LBM-derived.*kg/);
  await page.locator('#color-field').selectOption('speed');
  const aeroCapture = await capturePixels('lab-aero-capture.png');
  assert(aeroCapture.lit > 1000 && aeroCapture.colorful > 1000, 'Aero field shader must produce visible physical-field colors');
  for (const id of ['show-domain', 'show-obstacle', 'show-plane', 'show-flow']) await page.locator('#' + id).uncheck();
  const hiddenCapture = await capturePixels('lab-hidden-capture.png');
  assert.equal(hiddenCapture.lit, 0, 'Disabling all field/domain layers must change the actual pixels');
  for (const id of ['show-domain', 'show-obstacle', 'show-plane', 'show-flow']) await page.locator('#' + id).check();
  await page.screenshot({ path: join(output, 'lab-aerodynamics.png'), fullPage: true });
  await page.locator('#step').click(); await page.waitForFunction(() => document.getElementById('time').textContent !== '0 s');
  const time = sessions.get('fixture-1').time_s;
  await page.locator('#display-quality').selectOption('32768');
  await page.waitForFunction(() => document.getElementById('status').textContent !== '');
  assert.equal(sessions.get('fixture-1').time_s, time, 'Preview changes do not advance physical time');
  await page.evaluate(() => { window.__lab.expectContextLoss = true; window.__lab.loss = window.__lab.gl.getExtension('WEBGL_lose_context'); window.__lab.loss.loseContext(); });
  await page.waitForFunction(() => document.getElementById('render-status').textContent.includes('context lost'));
  await page.evaluate(() => window.__lab.loss.restoreContext());
  await page.waitForFunction(() => document.getElementById('render-status').textContent.includes('restored'));
  await capturePixels('lab-aero-restored.png');
  await page.evaluate(() => { window.__lab.expectContextLoss = false; });
  page.on('dialog', dialog => dialog.accept());
  const beforeNavigation = mutations.length;
  const activeId = await page.locator('#session-id').textContent();
  await page.locator('[data-studio-module="liquid"]').click();
  await page.waitForURL('**/lab/?module=liquid');
  assert.equal(await page.locator('#scene-title').textContent(), 'Flow around a sphere');
  assert.match(await page.locator('#module-notice').textContent(), /canvas and playback controls still belong to Flow around a sphere/);
  assert.equal(await page.locator('#reset').isDisabled(), true, 'Browsing another module cannot apply its resolution to the active scene reset');
  await page.goBack(); await page.waitForURL('**/lab/?module=aero');
  assert.equal(await page.locator('#module-notice').isVisible(), false);
  await page.goForward(); await page.waitForURL('**/lab/?module=liquid');
  assert.equal(await page.locator('#session-id').textContent(), activeId);
  assert.equal(mutations.length, beforeNavigation, 'Tab/history navigation must not issue lifecycle or preview mutations');
  await page.reload();
  await page.waitForFunction(() => document.getElementById('scene-title').textContent === 'Flow around a sphere');
  assert.equal(await page.locator('[data-studio-module="liquid"]').getAttribute('aria-current'), 'page');
  assert.equal(await page.locator('[data-preset="gravity-maze-flip"]').isVisible(), true, 'Direct liquid URL defaults to projection while preserving the Aero session');
  const beforeSolverBrowse = mutations.length;
  await page.locator('#liquid-solver').selectOption('cuda_wcsph');
  assert.equal(await page.locator('[data-preset="drop-impact"]').isVisible(), true);
  assert.equal(mutations.length, beforeSolverBrowse, 'Changing the solver library cannot create or advance a session');
  await page.locator('[data-preset="drop-impact"]').click();
  await page.waitForFunction(() => document.getElementById('scene-title').textContent === 'Milk-drop impact' && document.getElementById('render-stats').textContent.includes('samples'));
  await page.waitForTimeout(200);
  assert.equal(await page.locator('#aero-tools').isVisible(), false);
  assert.equal(await page.locator('#validation-badge').isVisible(), true);
  assert.match(await page.locator('#validation-badge').textContent(), /Experimental liquid model/);
  assert.equal(await page.locator('#liquid-material').inputValue(), 'milk');
  await page.locator('#color-field').selectOption('density');
  assert.match(await page.locator('#legend-label').textContent(), /Density.*kg/);
  await page.locator('#color-field').selectOption('pressure');
  assert.match(await page.locator('#legend-label').textContent(), /pressure.*Pa/i);
  await page.locator('#color-field').selectOption('speed');
  const liquidCapture = await capturePixels('lab-liquid-capture.png');
  assert(liquidCapture.lit > 1000 && liquidCapture.colorful > 1000, 'Liquid sphere shader must produce visible shaded samples');
  assert.equal(await page.locator('#liquid-style').inputValue(), 'surface', 'Software WebGL2 must exercise the float surface pipeline');
  assert.match(await page.locator('#render-stats').textContent(), /surface/);
  await page.locator('#liquid-material').selectOption('milk');
  const milkCapture = await capturePixels('lab-milk-capture.png');
  assert(milkCapture.lit > 1000); assert.equal(await page.locator('#field-legend').isVisible(), false, 'Material-only shading must not advertise a numerical color scale');
  await page.screenshot({ path: join(output, 'lab-milk-surface.png'), fullPage: true });
  await page.locator('#liquid-material').selectOption('water');
  const waterCapture = await capturePixels('lab-water-capture.png');
  assert.notEqual(waterCapture.bytes, milkCapture.bytes, 'Presentation material must change actual rendered pixels');
  await page.locator('#liquid-style').selectOption('particles');
  await capturePixels('lab-particles-capture.png');
  assert(!/surface/.test(await page.locator('#render-stats').textContent()));
  await page.locator('#liquid-style').selectOption('surface');
  await page.evaluate(() => { window.__lab.expectContextLoss = true; window.__lab.loss = window.__lab.gl.getExtension('WEBGL_lose_context'); window.__lab.loss.loseContext(); });
  await page.waitForFunction(() => document.getElementById('render-status').textContent.includes('context lost'));
  await page.evaluate(() => window.__lab.loss.restoreContext());
  await page.waitForFunction(() => document.getElementById('render-status').textContent.includes('restored'));
  await capturePixels('lab-surface-restored.png');
  await page.evaluate(() => { window.__lab.expectContextLoss = false; });
  await page.screenshot({ path: join(output, 'lab-liquid.png'), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'Mobile laboratory must not overflow');
  await page.screenshot({ path: join(output, 'lab-mobile.png'), fullPage: true });
  const referenceId = await page.locator('#session-id').textContent(), beforeProjectionBrowse = mutations.length;
  await page.locator('#liquid-solver').selectOption('cuda_mac_apic');
  assert.equal(await page.locator('#session-id').textContent(), referenceId);
  assert.match(await page.locator('#solver-badge').textContent(), /SPH/);
  assert.equal(await page.locator('#reset').isDisabled(), true);
  assert.equal(mutations.length, beforeProjectionBrowse);
  await page.locator('[data-preset="gravity-maze-flip"]').click();
  await page.waitForFunction(() => document.getElementById('scene-title').textContent === 'Incompressible gravity maze' && document.getElementById('field-canvas').style.visibility === 'visible');
  assert.match(await page.locator('#solver-badge').textContent(), /MAC APIC/);
  assert.match(await page.locator('#model-description').textContent(), /pure affine particle-in-cell/);
  assert.match(await page.locator('#model-description').textContent(), /Multigrid-preconditioned/);
  assert.equal(await page.locator('#color-field option[value="density"]').evaluate(option => option.disabled), true, JSON.stringify(await page.evaluate(() => ({
    option: document.querySelector('#color-field option[value="density"]').outerHTML,
    model: document.getElementById('model-description').textContent,
    solver: document.getElementById('solver-badge').textContent,
    residual: document.getElementById('stability-label').textContent,
  }))));
  assert.equal(await page.locator('#stability-label').textContent(), 'Pressure residual');
  assert.equal(await page.locator('#extra-label').textContent(), 'Marker-CIC volume deviation');
  assert.match(await page.locator('#model-description').textContent(), /Density is prescribed.*Mach is not applicable/);
  assert.equal(await page.locator('#time').textContent(), '0 s');
  assert.equal(await page.locator('#compute-speed').textContent(), '0.25');
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'Projection telemetry must fit mobile');
  await page.screenshot({ path: join(output, 'lab-projection-mobile.png'), fullPage: true });
  await page.setViewportSize({ width: 1512, height: 982 });
  await page.screenshot({ path: join(output, 'lab-projection.png'), fullPage: true });
  assert((await capturePixels('lab-projection-capture.png')).lit > 1000);
  const projectionId = await page.locator('#session-id').textContent();
  await page.reload();
  await page.waitForFunction(() => document.getElementById('scene-title').textContent === 'Incompressible gravity maze');
  assert.equal(await page.locator('#liquid-solver').inputValue(), 'cuda_mac_apic');
  assert.equal(await page.locator('#session-id').textContent(), projectionId);
  assert.match(await page.locator('#solver-scope').textContent(), /drops with physical surface tension/);
  for (const [id, title] of [['drop-impact-flip', 'Incompressible milk impact'], ['capillary-drop-flip', 'Incompressible capillary drop']]) {
    await page.locator(`[data-preset="${id}"]`).click();
    await page.waitForFunction(title => document.getElementById('scene-title').textContent === title && document.getElementById('field-canvas').style.visibility === 'visible', title);
    assert.match(await page.locator('#solver-badge').textContent(), /MAC APIC/);
    assert.match(await page.locator('#validation-badge').textContent(), /Experimental pressure projection \+ surface tension/);
    assert.match(await page.locator('#model-description').textContent(), /Experimental physical surface tension is enabled/);
    assert.equal(await page.locator('#liquid-material').inputValue(), 'milk');
    assert.equal(await page.locator('#capillary-telemetry').isVisible(), true);
    assert.equal(await page.locator('#surface-tension').textContent(), '0.05 N/m');
    assert.equal(await page.locator('#surface-energy').textContent(), '0.002 J');
    assert.match(await page.locator('#capillary-dt').textContent(), /2\.00e-4 s/);
    assert.equal(await page.locator('#interface-volume-drift').textContent(), '0.5 %');
    assert.equal(await page.locator('#extra').textContent(), '0.4 %', 'Marker-CIC and interface drift must remain separate');
    assert.equal(await page.locator('#interface-volume-telemetry .hint').evaluate(element => getComputedStyle(element).display), 'block', 'Interface caption must not run into its numerical value');
    assert.match(await page.locator('#interface-methods').textContent(), /particle_corrected_advected_level_set.*root_projected_hessian/);
    assert.match(await page.locator('#interface-methods').getAttribute('title'), /4 \/ 70 interface cells.*not a rejection criterion/);
    assert.equal(await page.locator('#interface-correction-telemetry').isVisible(), true);
    assert.equal(await page.locator('#interface-correction-counts').textContent(), '2− / 3+ · 7 nodes');
    assert.match(await page.locator('#interface-correction-volume').textContent(), /-1\.00e-9 m³/);
    assert.match(await page.locator('#interface-correction-description').textContent(), /Particle-corrected level set.*not by rebuilding the whole field/);
    assert((await capturePixels('lab-' + id + '-capture.png')).lit > 1000, 'Each capillary scene must finish a real draw before evidence is captured');
  }
  await page.setViewportSize({ width: 390, height: 844 });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'Interface diagnostics must fit mobile');
  await capturePixels('lab-capillary-projection-mobile-capture.png');
  await page.screenshot({ path: join(output, 'lab-capillary-projection-mobile.png'), fullPage: true });
  await page.setViewportSize({ width: 1512, height: 982 });
  assert.deepEqual(await page.evaluate(() => window.__lab.errors), []); assert.deepEqual(errors, []);
  await page.addInitScript(() => {
    const extension = WebGL2RenderingContext.prototype.getExtension;
    WebGL2RenderingContext.prototype.getExtension = function(name) { return name === 'EXT_color_buffer_float' ? null : extension.call(this, name); };
  });
  await page.goto('http://localhost:18082/lab/?module=liquid');
  await page.waitForFunction(() => window.__lab.draws > 0);
  assert.equal(await page.locator('#liquid-style').inputValue(), 'particles');
  assert.equal(await page.locator('#liquid-style option[value="surface"]').evaluate(option => option.disabled), true);
  assert((await capturePixels('lab-no-float-fallback.png')).lit > 1000);
  assert.deepEqual(await page.evaluate(() => window.__lab.errors), []); assert.deepEqual(errors, []);
  assert(mutations.every(item => item.path.startsWith('/api/lab/')));
  console.log(JSON.stringify({ ok: true, software: true, sparse, renderer: 'webgl2', aero: true, liquids: true, projection: true, capillaryProjectionUi: true, solverBrowsePreservesSession: true, physicalFields: true, idle: true, camera: true, contextRestore: true, capture: true, aeroCapture, liquidCapture, milkCapture, waterCapture, surface: true, surfaceContextRestore: true, noFloatFallback: true, particleInspection: true, mobile: true, galaxyUntouched: true, output }));
} finally { await browser.close(); }
