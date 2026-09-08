// Opt-in real CUDA laboratory integration. Never run concurrently with solver
// benchmarks. Only test-owned laboratory sessions are created or stopped.
import assert from 'node:assert/strict';
import { mkdir, mkdtemp } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { diagnosticFailures, capillaryMethodFailures, presetFailures } from './lab-liquid-horizon-checks.mjs';
import { scientificNumber } from '../../crates/sim-server/static/lab/model.mjs';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const base = process.env.SMOKE_BASE_URL ?? 'http://127.0.0.1:18082';
const output = process.env.SMOKE_OUTPUT_DIR ?? await mkdtemp(join(tmpdir(), 'field-live-'));
const moduleFilter = process.env.SMOKE_MODULE;
const presetFilter = process.env.SMOKE_PRESET;
assert(!moduleFilter || ['aero', 'liquid'].includes(moduleFilter), 'SMOKE_MODULE must be aero or liquid');
assert(!presetFilter || ['aero-sphere', 'drop-impact', 'gravity-maze-flip', 'drop-impact-flip', 'capillary-drop-flip'].includes(presetFilter), 'Unsupported SMOKE_PRESET');
await mkdir(output, { recursive: true });
const owned = new Set(), errors = [], results = [];
let browser;
async function api(path, body) {
  assert(path.startsWith('/api/lab/'), 'This test must never control Galaxy');
  const response = await fetch(base + path, { method: body === undefined ? 'GET' : 'POST',
    headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(45000) });
  const value = await response.json(); assert(response.ok, path + ': ' + JSON.stringify(value)); return value;
}
async function ready(id) {
  for (let i = 0; i < 120; i++) {
    const summary = await api('/api/lab/sessions/' + id);
    if (summary.state === 'paused') return summary;
    assert(summary.state !== 'failed', summary.last_error);
    await new Promise(resolve => setTimeout(resolve, 250));
  }
  throw new Error('Laboratory initialization timed out');
}
try {
  assert.equal((await api('/api/lab/sessions')).filter(item => !['stopped', 'failed'].includes(item.state)).length, 0, 'Use an isolated lab server with no existing lab sessions');
  const catalog = await api('/api/lab/catalog');
  const cases = (presetFilter ? [presetFilter] : ['aero-sphere', 'drop-impact']).map(id => {
    const preset = catalog.presets.find(preset => preset.id === id); assert(preset, `Missing preset ${id}`);
    const config = structuredClone(preset.config);
    if (id === 'aero-sphere') {
      Object.assign(config, { nx: 32, ny: 18, nz: 16, obstacle_radius_m: 3 * config.dx_m });
      config.acceleration_m_s2 = [8 * config.kinematic_viscosity_m2_s * config.reference_velocity_m_s / (((config.ny - 2) * config.dx_m) ** 2), 0, 0];
    }
    // Keep the complete catalog problem. The SPH R/dx=8 check does not apply
    // to MAC grid spacing / APIC marker spacing or claim capillary acceptance.
    if (id === 'drop-impact') assert(config.droplet_radius_m / config.spacing_m >= 8, 'SPH integration needs a resolved R/dx >= 8 drop');
    return { preset, config };
  });
  browser = await chromium.launch({ args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1512, height: 982 } });
  page.on('pageerror', error => errors.push(String(error)));
  await page.addInitScript(() => {
    window.__labLive = { draws: 0, count: 0, errors: [], sockets: [] };
    const OriginalSocket = WebSocket;
    window.WebSocket = class extends OriginalSocket { constructor(...args) { super(...args); window.__labLive.sockets.push(this); } };
    const draw = WebGL2RenderingContext.prototype.drawArraysInstanced;
    WebGL2RenderingContext.prototype.drawArraysInstanced = function(mode, first, vertices, count) {
      draw.call(this, mode, first, vertices, count); window.__labLive.draws++; window.__labLive.count = count;
      const error = this.getError(); if (error) window.__labLive.errors.push(error);
    };
  });
  for (const { preset, config } of cases) {
    const preset_id = preset.id;
    const projection = config.module === 'liquid_flip', physicalModule = projection ? 'liquid' : config.module;
    if ((moduleFilter && physicalModule !== moduleFilter) || (presetFilter && preset_id !== presetFilter)) continue;
    const initialBudget = physicalModule === 'liquid' ? 131072 : 8192;
    const created = await api('/api/lab/sessions', { preset_id, config, preview_budget: initialBudget }); owned.add(created.id);
    const summary = await ready(created.id);
    assert.deepEqual(presetFailures(summary, { ...preset, config }), []);
    await page.goto(base + '/lab/?module=' + physicalModule);
    await page.waitForFunction(count => window.__labLive.count === count && window.__labLive.draws > 0, summary.sample_count, { timeout: 30000 });
    assert.match(await page.locator('#render-status').textContent(), /WebGL2/);
    assert.equal(await page.locator('#validation-badge').isVisible(), true);
    assert.match(await page.locator('#validation-badge').textContent(), config.module === 'aero' ? /not aerodynamic certification/ : projection ? /Experimental pressure projection/ : /Experimental liquid model/);
    if (projection) {
      assert.equal(summary.solver_backend, 'cuda_mac_apic');
      assert.equal(summary.projection_method, 'mac_mgpcg');
      assert.equal(summary.config.markers_per_axis, 3); assert.equal(summary.config.flip_ratio, 0);
      assert.equal(await page.locator('#liquid-solver').inputValue(), 'cuda_mac_apic');
      assert.equal(await page.locator('#projection-telemetry').isVisible(), true);
      assert.equal(await page.locator('#color-field option[value="density"]').evaluate(option => option.disabled), true);
      assert.deepEqual(diagnosticFailures(summary), []);
      if (config.surface_tension_n_m > 0) {
        assert.equal(await page.locator('#liquid-material').inputValue(), 'milk');
        assert.equal(await page.locator('#capillary-telemetry').isVisible(), true);
        assert.equal(await page.locator('#capillary-status').textContent(), 'Experimental');
        assert.equal(await page.locator('#surface-tension').textContent(), scientificNumber(config.surface_tension_n_m, 'N/m'));
        assert.equal(await page.locator('#capillary-dt').textContent(), scientificNumber(summary.diagnostics.capillary_dt_s, 's'));
        assert.equal(await page.locator('#surface-energy').textContent(), scientificNumber(summary.diagnostics.surface_energy_j, 'J'));
        assert.equal(await page.locator('#interface-volume-telemetry').isVisible(), true);
        assert.equal(await page.locator('#interface-volume-drift').textContent(), scientificNumber(summary.diagnostics.relative_interface_volume_error * 100, '%'));
        assert.deepEqual(capillaryMethodFailures(summary, await page.locator('#interface-methods').textContent()), []);
        assert.equal(await page.locator('#interface-correction-telemetry').isVisible(), true);
        assert.match(await page.locator('#interface-correction-description').textContent(), /Particle-corrected level set.*not by rebuilding the whole field/);
        assert.equal(await page.locator('#interface-correction-volume').textContent(), scientificNumber(summary.diagnostics.pls_correction_volume_change_m3, 'm³'));
        assert.equal(await page.locator('#interface-correction-counts').textContent(), `${scientificNumber(summary.diagnostics.pls_negative_escaped)}− / ${scientificNumber(summary.diagnostics.pls_positive_escaped)}+ · ${scientificNumber(summary.diagnostics.pls_corrected_grid_nodes)} nodes`);
        assert.match(await page.locator('#model-description').textContent(), /physical surface tension is enabled/);
      }
    }
    const captureName = ['drop-impact-flip', 'capillary-drop-flip'].includes(preset_id) ? preset_id : config.module;
    await page.screenshot({ path: join(output, 'lab-live-' + captureName + '.png'), fullPage: true });
    const before = await api('/api/lab/sessions/' + created.id);
    const replacement = await api('/api/lab/sessions/' + created.id + '/preview', { budget: 128 });
    await page.waitForFunction(count => window.__labLive.count === count, replacement.sample_count);
    assert.equal(replacement.time_s, before.time_s, 'Same-time display changes cannot step physics');
    assert.equal(replacement.completed_steps, before.completed_steps);
    assert.equal(replacement.diagnostics.mass_kg, before.diagnostics.mass_kg, 'Preview sampling cannot change physical mass');
    assert(replacement.frame_sequence > before.frame_sequence);
    assert(replacement.sampling_generation > before.sampling_generation);
    const oldConnections = await page.evaluate(() => window.__labLive.sockets.length);
    await page.evaluate(() => window.__labLive.sockets.at(-1).close());
    await page.waitForFunction(count => window.__labLive.sockets.length > count, oldConnections);
    // Restore the complete display before the final step/capture. A 128-point
    // replacement tests the protocol but cannot represent a thin liquid skin.
    const restored = await api('/api/lab/sessions/' + created.id + '/preview', { budget: initialBudget });
    await page.waitForFunction(count => window.__labLive.count === count, restored.sample_count);
    assert.equal(restored.time_s, before.time_s); assert.equal(restored.completed_steps, before.completed_steps);
    assert.equal(restored.diagnostics.mass_kg, before.diagnostics.mass_kg);
    assert.equal(restored.sample_count, summary.sample_count);
    await page.locator('#step').click();
    await page.waitForFunction(() => document.getElementById('time').textContent !== '0 s', null, { timeout: 30000 });
    const stepped = await api('/api/lab/sessions/' + created.id);
    assert(stepped.time_s > before.time_s); assert.equal(stepped.completed_steps, before.completed_steps + 1);
    assert.equal(stepped.state, 'paused');
    if (projection) {
      assert.deepEqual(diagnosticFailures(stepped), []);
      assert.deepEqual(presetFailures(stepped, { ...preset, config }), []);
    }
    assert(Math.abs(stepped.time_s - before.time_s - (config.base_dt_s ?? config.dt_s)) < 1e-9, 'One requested step must advance one configured base interval');
    assert.deepEqual(await page.evaluate(() => window.__labLive.errors), []);
    const download = page.waitForEvent('download'); await page.locator('#capture').click();
    await (await download).saveAs(join(output, 'lab-live-' + captureName + '-capture.png'));
    results.push({ preset: preset_id, module: config.module, solver_backend: stepped.solver_backend,
      surface_tension_n_m: config.surface_tension_n_m, material: projection && config.surface_tension_n_m > 0 ? 'milk' : undefined,
      samples: summary.sample_count, pausedSamples: replacement.sample_count,
      restoredSamples: restored.sample_count, timeAfterStep: stepped.time_s, reconnect: true, noGlErrors: true,
      radiusOverSpacing: config.module === 'liquid' ? config.droplet_radius_m / config.spacing_m : undefined,
      diagnostics: stepped.diagnostics });
    await api('/api/lab/sessions/' + created.id + '/stop', {}); owned.delete(created.id);
  }
  assert(results.length > 0, 'Module and preset filters selected no cases');
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ ok: true, realCuda: true, softwareWebGL2: true, results, output }));
} finally {
  await browser?.close();
  for (const id of owned) await api('/api/lab/sessions/' + id + '/stop', {}).catch(error => console.error('Cleanup required for lab session ' + id + ': ' + error.message));
}
