// Real CUDA + real browser acceptance. Obtain an exclusive GPU window first.
// Only this script's lab sessions are mutated. No Play/retry-after-warning.
import assert from 'node:assert/strict';
import { appendFile, mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { HORIZONS, HORIZON_BUDGET, samplingContract, samplingFailures, diagnosticFailures, capillaryMethodFailures, expectsNumericalWarningUi, presetFailures, liquidScenario, nextBatch, lastBaffleHeight, motionFailures } from './lab-liquid-horizon-checks.mjs';
import { observeBrowser, collectEvidenceWithin, recordBrowserEvidence } from './lab-liquid-observer.mjs';
import { scientificNumber } from '../../crates/sim-server/static/lab/model.mjs';

const base = process.env.SMOKE_BASE_URL ?? 'http://127.0.0.1:18082';
const output = process.env.SMOKE_OUTPUT_DIR ?? await mkdtemp(join(tmpdir(), 'liquid-horizon-'));
const selection = process.env.SMOKE_PRESET ?? 'both', resolution = process.env.SMOKE_RESOLUTION ?? 'balanced';
const maxWallSeconds = Number(process.env.SMOKE_MAX_WALL_SECONDS ?? 600);
assert(['both', ...Object.keys(HORIZONS)].includes(selection));
assert(['balanced', 'high', 'fast'].includes(resolution));
assert(Number.isFinite(maxWallSeconds) && maxWallSeconds >= 10 && maxWallSeconds <= 3600);
await mkdir(output, { recursive: true });
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
let browser;
let serverHealth;
const results = [];
async function api(path, body) {
  assert(path.startsWith('/api/lab/') || (['/api/sessions', '/api/health'].includes(path) && body === undefined));
  const response = await fetch(base + path, { method: body === undefined ? 'GET' : 'POST',
    headers: { 'content-type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body), signal: AbortSignal.timeout(12000) });
  const result = await response.json();
  if (!response.ok) throw new Error(`${path}: ${response.status} ${JSON.stringify(result)}`);
  return result;
}
const active = sessions => sessions.filter(item => !['failed', 'stopped'].includes(item.state));

async function runCase(preset, catalog) {
  const directory = join(output, preset.id + '-' + resolution); await mkdir(directory, { recursive: true });
  const selected = preset.resolutions.find(item => item.id === resolution);
  assert(selected, `Missing ${resolution} resolution for ${preset.id}`);
  const config = structuredClone(selected.config), horizon = HORIZONS[preset.id], scenario = liquidScenario(preset.id);
  const caseFailures = summary => [...diagnosticFailures(summary), ...presetFailures(summary, { ...preset, config })];
  const report = { accepted: false, preset: preset.id, resolution, horizon_s: horizon, solver_version: catalog.solver_version,
    scenario, solver_backend: preset.solver_backend, projection_method: preset.projection_method,
    server_build_revision: serverHealth?.build_revision ?? null,
    config, failures: [], batches: 0, last: null, frame: null, warningUiVerified: false,
    scope: scenario === 'static-capillary' ? 'Operational static-drop full-horizon stability only; no artificial motion requirement or claim of Laplace, oscillation-frequency, refinement or optical accuracy.'
      : 'Operational motion and full-horizon integration, not quantitative capillary, transit-time or optical validation.' };
  let id, page, summary, nextCapture = horizon / 4;
  const started = Date.now(), pageErrors = [];
  const persist = async row => {
    if (row) await appendFile(join(directory, 'diagnostics.jsonl'), JSON.stringify(row) + '\n');
    report.wall_seconds = (Date.now() - started) / 1000;
    await writeFile(join(directory, 'result.json'), JSON.stringify(report, null, 2));
  };
  async function collectBrowserEvidence(label) {
    report.pageErrors = [...pageErrors];
    let evidence;
    try {
      evidence = await collectEvidenceWithin(page);
      recordBrowserEvidence(report, label, evidence);
    } catch (error) { recordBrowserEvidence(report, label, null, error); }
    report.failures.push(...pageErrors);
    if (report.failures.length) report.accepted = false;
    await persist();
    return evidence;
  }
  async function capture(label) {
    if (!page) return;
    const before = await collectBrowserEvidence('before-' + label);
    assert(before?.observer && !before.observer.errors.length && !before.observer.glErrors.length, 'Graphics evidence failed before capture');
    await page.screenshot({ path: join(directory, label + '-ui.png'), fullPage: true });
    if (!await page.locator('#field-canvas').isVisible()) return;
    const representation = await page.locator('#liquid-style').inputValue();
    const [download] = await Promise.all([page.waitForEvent('download', { timeout: 10000 }), page.locator('#capture').click()]);
    await download.saveAs(join(directory, label + '-' + representation + '.png'));
    const after = await collectBrowserEvidence('after-' + label);
    assert(after?.observer && !after.observer.errors.length && !after.observer.glErrors.length, 'Graphics evidence failed after capture');
  }
  try {
    await persist();
    const created = await api('/api/lab/sessions', { preset_id: preset.id, config, preview_budget: HORIZON_BUDGET }); id = created.id; report.id = id;
    const readyDeadline = Date.now() + 30000;
    do {
      summary = await api('/api/lab/sessions/' + id);
      if (summary.state !== 'initializing') break;
      await new Promise(resolve => setTimeout(resolve, 200));
    } while (Date.now() < readyDeadline);
    report.last = summary;
    assert.equal(summary.state, 'paused', 'Initialization did not produce a paused experiment');
    assert(Number.isInteger(summary.diagnostics.fluid_particles) && summary.diagnostics.fluid_particles > 0, 'Missing fluid population');
    report.sampling = samplingContract(preset.id, summary);
    if (report.sampling.mode === 'sampled-operational') report.scope = 'Deterministic sampled-marker operational impact/rendering check at a fixed budget and generation. Native acceptance separately checks the full canonical population; this is not full-population contact, quantitative splash or optical validation.';
    assert.equal(summary.time_s, 0, 'Horizon fixtures must begin at the initial state');
    assert.equal(summary.completed_steps, 0, 'Horizon fixtures must begin before any completed steps');
    page = await browser.newPage({ viewport: { width: 1512, height: 982 } });
    page.on('pageerror', error => pageErrors.push(String(error)));
    const belowY = scenario === 'maze' ? lastBaffleHeight(summary.geometry) : null;
    const bounds = summary.bounds_m;
    assert(Array.isArray(bounds) && bounds.length === 6 && bounds.every(Number.isFinite)
      && [0, 1, 2].every(axis => bounds[axis] < bounds[axis + 3]), 'Missing valid resolved tank bounds');
    report.last_baffle_lower_face_m = belowY;
    report.resolved_bounds_m = bounds;
    // Full or explicitly sampled identities remain fixed for the whole run.
    // Install before the app opens its socket and retain the initial frame.
    await page.addInitScript(observeBrowser, { config, belowY, bounds });
    await page.goto(base + '/lab/?module=liquid');
    await page.waitForFunction(() => window.__liquidHorizon.frame && window.__liquidHorizon.draws > 0, null, { timeout: 30000 });
    assert.deepEqual(samplingFailures(summary, report.sampling, await page.evaluate(() => window.__liquidHorizon.frame)), []);
    if (config.module === 'liquid_flip') {
      assert.equal(await page.locator('#liquid-solver').inputValue(), 'cuda_mac_apic');
      assert.match(await page.locator('#solver-badge').textContent(), /MAC APIC/);
      assert.equal(summary.solver_backend, 'cuda_mac_apic');
      assert.equal(summary.projection_method, 'mac_mgpcg');
      assert.equal(summary.config.markers_per_axis, 3); assert.equal(summary.config.flip_ratio, 0);
      assert.equal(await page.locator('#projection-telemetry').isVisible(), true);
      assert.equal(await page.locator('#color-field option[value="density"]').evaluate(option => option.disabled), true);
      assert.equal(await page.locator('#stability-label').textContent(), 'Pressure residual');
      if (scenario !== 'maze') {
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
        report.material = 'milk';
      }
    }
    await capture('initial');
    report.failures.push(...caseFailures(summary));
    await persist({ kind: 'initial', summary, frame: await page.evaluate(() => window.__liquidHorizon.frame) });
    while (summary.time_s + 1e-10 < horizon && report.failures.length === 0) {
      if ((Date.now() - started) / 1000 >= maxWallSeconds) { report.failures.push('Wall-time budget exhausted before physical horizon'); break; }
      const remaining = Math.ceil((horizon - summary.time_s - 1e-10) / config.base_dt_s);
      const steps = nextBatch(summary.performance.seconds_per_step, remaining, report.batches);
      const before = summary;
      let commandError = null;
      try { summary = await api('/api/lab/sessions/' + id + '/step', { steps }); }
      catch (error) { commandError = error.message; summary = await api('/api/lab/sessions/' + id); }
      report.batches++; report.last = summary;
      report.failures.push(...caseFailures(summary), ...samplingFailures(summary, report.sampling));
      if (commandError) report.failures.push(commandError);
      if (summary.time_s <= before.time_s) report.failures.push('Physical clock did not advance');
      if (!commandError && report.failures.length === 0 && summary.completed_steps !== before.completed_steps + steps) report.failures.push('Requested base-step count was not completed');
      if (!commandError && report.failures.length === 0 && Math.abs(summary.time_s - before.time_s - steps * config.base_dt_s) > 1e-9) report.failures.push('Physical clock advanced by the wrong base interval');
      // Persist accepted-prefix telemetry before any browser assertion can fail.
      await persist({ kind: 'batch', requested_steps: steps, summary, command_error: commandError });
      if (report.failures.length === 0) {
        await page.waitForFunction(sequence => window.__liquidHorizon.frame && BigInt(window.__liquidHorizon.frame.sequence) >= BigInt(sequence), String(summary.frame_sequence), { timeout: 10000 });
        report.frame = await page.evaluate(() => window.__liquidHorizon.frame);
        if (Math.abs(report.frame.time_s - summary.time_s) > 1e-9) report.failures.push('Displayed frame clock does not match accepted diagnostics');
        report.failures.push(...samplingFailures(summary, report.sampling, report.frame));
        if (summary.time_s >= nextCapture) { await capture('t-' + summary.time_s.toFixed(4)); nextCapture += horizon / 4; }
      }
      await persist();
    }
    if (summary.time_s + 1e-10 < horizon) report.failures.push(`Did not reach ${horizon} s horizon`);
    const observed = await page.evaluate(() => ({ frame: window.__liquidHorizon.frame, errors: window.__liquidHorizon.errors, glErrors: window.__liquidHorizon.glErrors }));
    report.frame = observed.frame;
    report.failures.push(...observed.errors, ...observed.glErrors.map(code => `WebGL error ${code}`), ...pageErrors);
    if (report.failures.length === 0) report.failures.push(...motionFailures(preset.id, config, observed.frame));
    report.accepted = report.failures.length === 0;
  } catch (error) { report.failures.push(error.message); }
  finally {
    if (page) {
      // Preserve stream/UI state even when waitForFunction throws before the
      // normal post-loop observation. Capture again afterwards to distinguish
      // a late-delivered frame from one still missing at page shutdown.
      await collectBrowserEvidence('before-final-captures');
      try {
        if (expectsNumericalWarningUi(summary)) {
          await page.waitForFunction(() => !document.getElementById('stability-warning').hidden && document.getElementById('play').disabled && document.getElementById('step').disabled, null, { timeout: 5000 });
          report.warningUiVerified = true;
        }
        await capture(report.accepted ? 'final' : 'failure');
        await page.locator('#liquid-style').selectOption('particles');
        await capture(report.accepted ? 'final-particles' : 'failure-particles');
      } catch (error) { report.failures.push('Evidence/UI check: ' + error.message); report.accepted = false; }
      await collectBrowserEvidence('after-final-captures');
      await page.close();
    }
    if (id) {
      try { const stopped = await api('/api/lab/sessions/' + id + '/stop', {}); assert.equal(stopped.state, 'stopped'); report.cleanup = stopped.state; }
      catch (error) { report.cleanup = 'FAILED: ' + error.message; report.failures.push(report.cleanup); report.accepted = false; }
    }
    report.failures = [...new Set(report.failures)]; await persist();
  }
  return report;
}

try {
  serverHealth = await api('/api/health');
  assert.equal(active(await api('/api/sessions')).length, 0, 'Use an isolated server without an active Galaxy');
  assert.equal(active(await api('/api/lab/sessions')).length, 0, 'Use an isolated server without an active laboratory');
  const catalog = await api('/api/lab/catalog');
  const graphics = process.env.LAB_HARDWARE_WEBGL === '1'
    ? ['--ignore-gpu-blocklist', '--disable-software-rasterizer', '--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface']
    : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
  browser = await chromium.launch({ args: ['--no-sandbox', '--use-gl=angle', ...graphics] });
  // Preserve the existing reference-pair command; each projection scene is
  // explicitly selected by preset ID, never silently substituted for SPH.
  for (const id of selection === 'both' ? ['drop-impact', 'gravity-maze'] : [selection]) {
    const preset = catalog.presets.find(item => item.id === id); assert(preset, `Missing preset ${id}`);
    const result = await runCase(preset, catalog); results.push(result);
    console.log(JSON.stringify({ preset: id, accepted: result.accepted, time_s: result.last?.time_s, horizon_s: result.horizon_s, failures: result.failures, directory: output }));
    if (result.cleanup?.startsWith('FAILED')) break;
  }
} catch (error) { results.push({ accepted: false, failures: [error.message] }); }
finally {
  await browser?.close();
  const report = { accepted: results.length > 0 && results.every(result => result.accepted), base, server_health: serverHealth, results, output };
  await writeFile(join(output, 'result.json'), JSON.stringify(report, null, 2));
  if (!report.accepted) process.exitCode = 1;
}
