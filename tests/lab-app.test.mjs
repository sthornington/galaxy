import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import { diagnosticsView, scientificNumber, solverInfo, liquidInterfaceInfo, sceneFromSummary, presetForSession, matchesLibrary, libraryPresets } from '../crates/sim-server/static/lab/model.mjs';

const source = await readFile(new URL('../crates/sim-server/static/lab/app.mjs', import.meta.url), 'utf8');

function section(start, end) {
  const first = source.indexOf(start), last = source.indexOf(end, first);
  assert(first >= 0 && last > first, `App harness markers must remain valid: ${start}`);
  return source.slice(first, last);
}

function harness() {
  const nodes = new Map(), listeners = new Map(), requests = [], errors = [];
  const node = id => {
    if (!nodes.has(id)) nodes.set(id, { dataset: {}, style: { visibility: 'visible' }, disabled: false, hidden: false, textContent: '', options: [],
      replaceChildren() { this.options = []; }, append(option) { this.options.push(option); } });
    return nodes.get(id);
  };
  const summary = {
    id: 'fixture', title: 'Inertial maze', preset_id: 'gravity-maze', module: 'liquid',
    state: 'paused', time_s: 0, completed_steps: 0, bounds_m: [0, 0, 0, 1, 1, 1],
    config: { module: 'liquid', surface_tension_n_m: 0, spacing_m: 0.001, base_dt_s: 0.001 },
    diagnostics: { warnings: ['Curvature acceptance failed.'] },
  };
  const context = {
    node, diagnosticsView, solverInfo, liquidInterfaceInfo, sceneFromSummary, presetForSession, matchesLibrary, libraryPresets, number: scientificNumber,
    disposed: false, busy: false, streamedSession: summary.id, libraryMode: 'liquid', librarySolver: 'cuda_wcsph', catalog: { presets: [] }, updateLibraryNotice: () => {},
    renderScene: null, renderer: null, lastFrame: null, selectedPreset: summary,
    status: message => { node('status').textContent = message; },
    error: error => errors.push(error), disconnect: () => {},
    document: { body: { dataset: {} }, addEventListener: (type, listener) => listeners.set(type, listener),
      createElement: () => ({ dataset: {}, append() {}, addEventListener() {} }) },
    coordinator: { active: summary, control: async action => { requests.push(action); return summary; } },
  };
  vm.createContext(context);
  // Exercise the actual app functions and keyboard listener without booting
  // graphics, opening sockets, or duplicating their implementation in tests.
  for (const code of [
    section('const warningStatus = ', '\ntry {'),
    section('function revealPresentedFrame(', '\nfunction updateMode('),
    section('function updateMode(', '\nfunction updateSummary('),
    section('function updateSummary(', '\nfunction updateLegend('),
    section('function updateLegend(', '\nfunction selectResolution('),
    section('function selectResolution(', '\nfunction updateLibraryNotice('),
    section('async function control(', '\nconst navigation = '),
    section("document.addEventListener('keydown'", "\nnode('access-form').addEventListener"),
  ]) vm.runInContext(code, context, { filename: 'lab-app-under-test.mjs' });
  node('color-field').options = [{ value: 'density' }];
  return { context, summary, node, listeners, requests, errors };
}

test('scientific warnings disable Play and Step, retain Reset and replace normal paused guidance', () => {
  const { context, summary, node } = harness();
  context.updateSummary(summary);
  assert.equal(node('play').disabled, true);
  assert.equal(node('step').disabled, true);
  assert.equal(node('reset').disabled, false);
  assert.equal(node('stability-warning').hidden, false);
  assert.match(node('stability-warning').textContent, /Curvature acceptance failed/);
  assert.match(node('status').textContent, /Scientific warnings prevent Play and Step/);
  assert.match(node('status').textContent, /revised physics configuration.*Reset/);
  summary.diagnostics.warnings = [];
  context.updateSummary(summary);
  assert.equal(node('play').disabled, false);
  assert.equal(node('step').disabled, false);
  assert.equal(node('stability-warning').hidden, true);
});

test('primary display controls precede the canvas and are not buried inside the library scroller', async () => {
  const html = await readFile(new URL('../crates/sim-server/static/lab/index.html', import.meta.url), 'utf8');
  const bar = html.slice(html.indexOf('<section id="display-controls"'), html.indexOf('<section class="viewport"'));
  const inspector = html.slice(html.indexOf('<aside class="inspector"'), html.indexOf('</aside>'));
  assert.match(bar, /aria-label="Canvas display controls"/);
  for (const id of ['liquid-appearance', 'liquid-style', 'liquid-material', 'color-field', 'display-quality']) {
    assert.equal(html.split(`id="${id}"`).length - 1, 1, `${id} must remain unique`);
    assert(bar.includes(`id="${id}"`), `${id} must be available above the canvas`);
    assert(!inspector.includes(`id="${id}"`), `${id} cannot require library scrolling`);
  }
  assert.match(bar, /value="particles">Particle balls/);
  assert.match(bar, /value="pressure">Pressure · Pa/);
  assert.match(inspector, /id="particle-size-label"[^>]*>Display ball size/);
  assert.match(inspector, /Display radii compensate for preview thinning; positions and numerical fields are unchanged/);
  const css = await readFile(new URL('../crates/sim-server/static/lab/studio.css', import.meta.url), 'utf8');
  assert.match(css, /\.display-controls\{[^}]*flex-wrap:wrap/);
  assert.match(css, /@media\(max-width:700px\)\{[\s\S]*?\.display-controls label\{[^}]*flex-basis:calc\(50% - 5px\)/);
});

test('pressure selection immediately colors both surfaces and particle balls without any physics request', () => {
  const { context, node, requests } = harness();
  const configurations = [];
  context.renderer = { configure: value => configurations.push(value) };
  context.renderScene = { mode: 'liquid' };
  context.lastFrame = { module: 'liquid', ranges: { pressure: [-12, 24] } };
  node('color-field').value = 'pressure';
  node('particle-size').value = '1';
  for (const style of ['surface', 'particles']) {
    node('liquid-style').value = style;
    node('liquid-material').value = 'milk';
    context.colorFieldChanged();
    const applied = configurations.at(-1);
    assert.equal(applied.field, 'pressure');
    assert.equal(applied.material, 'field');
    assert.equal(applied.surface, style === 'surface');
    assert.equal(node('field-legend').hidden, false);
    assert.equal(node('legend-label').textContent, 'Gauge pressure · Pa');
    assert.match(node('display-mode').textContent, /Pressure · Pa · physics unchanged/);
    assert.equal(node('material-label').hidden, style === 'particles');
  }
  assert.equal(context.materialTouched, true);
  assert.equal(requests.length, 0);
  node('liquid-style').value = 'surface'; node('liquid-material').value = 'milk';
  context.configure();
  assert.equal(node('field-legend').hidden, true);
  assert.match(node('display-mode').textContent, /Milk-like surface shading · choose Color by/);
  assert.match(source, /node\('color-field'\)\.addEventListener\('input', colorFieldChanged\)/);
});

test('density is unavailable only when prescribed or lacking the airflow conversion; pressure remains available', () => {
  const { context, node } = harness();
  const density = { value: 'density' }, pressure = { value: 'pressure', disabled: false };
  node('color-field').options = [density, pressure];
  node('color-field').value = 'density';
  context.updateMode('liquid', { densityPrescribed: true });
  assert.equal(density.disabled, true); assert.equal(pressure.disabled, false);
  assert.equal(node('color-field').value, 'pressure');
  context.updateMode('liquid', { densityPrescribed: false });
  assert.equal(density.disabled, false); assert.equal(pressure.disabled, false);
  context.renderScene = { densityConversion: 1 };
  context.updateMode('aero', { densityPrescribed: false });
  assert.equal(density.disabled, false); assert.equal(pressure.disabled, false);
  assert.equal(node('liquid-appearance').hidden, true);
});

test('new-scene canvas reveal waits for completed rendering and ignores obsolete scene/session callbacks', () => {
  const { context, summary, node } = harness();
  let streamOptions;
  summary.diagnostics.warnings = [];
  Object.assign(context, { streamedSession: null, materialTouched: false,
    renderer: { setPlaying() {}, setScene() {}, pushFrame: () => true }, configure() {}, addDerivedRanges() {}, updateLegend() {},
    fieldRate: { accept() {}, rate: () => 1 }, createFrameStream: options => { streamOptions = options; return { dispose() {} }; } });
  context.updateSummary(summary);
  assert.equal(node('field-canvas').style.visibility, 'hidden');
  streamOptions.onFrame({ module: 'liquid', sequence: 1n });
  assert.equal(node('field-canvas').style.visibility, 'hidden', 'Accepted pending CPU fields cannot reveal old pixels');
  context.revealPresentedFrame({ scene: {} });
  assert.equal(node('field-canvas').style.visibility, 'hidden');
  context.revealPresentedFrame({ scene: context.renderScene });
  assert.equal(node('field-canvas').style.visibility, 'visible');
  node('field-canvas').style.visibility = 'hidden'; context.streamedSession = null;
  context.revealPresentedFrame({ scene: context.renderScene });
  assert.equal(node('field-canvas').style.visibility, 'hidden', 'Detached sessions cannot be revealed');
  context.streamedSession = summary.id; context.coordinator.active = { id: 'replacement' };
  context.revealPresentedFrame({ scene: context.renderScene });
  assert.equal(node('field-canvas').style.visibility, 'hidden', 'A stale session callback cannot reveal the next one');
});

test('Space shortcut and direct playback actions cannot bypass scientific warning controls', async () => {
  const { context, summary, listeners, requests, errors } = harness();
  context.updateSummary(summary);
  await context.control('play');
  await context.control('step', { steps: 1 });
  let prevented = false;
  listeners.get('keydown')({ code: 'Space', target: { tagName: 'CANVAS' }, preventDefault() { prevented = true; } });
  await Promise.resolve();
  assert.equal(prevented, true);
  assert.deepEqual(requests, []);
  assert.deepEqual(errors, []);
});

test('liquid model wording claims capillarity only when the actual configuration enables it', () => {
  const { context, summary, node } = harness();
  context.updateSummary(summary);
  assert.match(node('model-description').textContent, /Surface tension is disabled/);
  assert.doesNotMatch(node('model-description').textContent, /capillarity/);
  summary.config.surface_tension_n_m = 0.05;
  context.updateSummary(summary);
  assert.match(node('model-description').textContent, /capillarity/);
  assert.doesNotMatch(node('model-description').textContent, /Surface tension is disabled/);
  delete summary.config.surface_tension_n_m;
  context.updateSummary(summary);
  assert.doesNotMatch(node('model-description').textContent, /capillarity/);
});

test('restored high and custom numerical configurations are not silently reset to balanced', () => {
  const { context, node } = harness();
  const preset = { resolutions: [{ id: 'balanced', label: 'Balanced', config: { module: 'liquid', spacing_m: 0.001 } },
    { id: 'high', label: 'High', config: { module: 'liquid', spacing_m: 0.0005 } }] };
  context.selectResolution(preset, { spacing_m: 0.0005, module: 'liquid' });
  assert.equal(node('physics-quality').value, 'high');
  context.selectResolution(preset, { module: 'liquid', spacing_m: 0.00075 });
  assert.equal(node('physics-quality').value, 'current');
  assert.equal(node('physics-quality').options.at(-1).textContent, 'Current custom configuration');
});

test('another library cannot reset the active solver and new initialization hides obsolete pixels', () => {
  const { context, summary, node } = harness();
  context.libraryMode = 'aero'; context.updateSummary(summary);
  assert.equal(node('reset').disabled, true);
  context.libraryMode = 'liquid';
  context.updateSummary({ ...summary, id: 'replacement', state: 'initializing' });
  assert.equal(node('field-canvas').style.visibility, 'hidden');
  assert.match(node('status').textContent, /Initializing numerical state/);
});

test('projection telemetry never labels prescribed density or Mach as numerical validation', () => {
  const { context, summary, node } = harness();
  summary.config = { module: 'liquid_flip', spacing_m: .0015, markers_per_axis: 3, flip_ratio: 0, pressure_tolerance: 1e-5, volume_warning_fraction: .03 };
  summary.solver_backend = 'cuda_mac_apic'; summary.solver_label = 'Incompressible MAC APIC';
  summary.projection_method = 'mac_mgpcg';
  summary.diagnostics = { warnings: [], density_is_prescribed: true, mach_applicable: false, max_mach: 0, max_relative_density_error: 0,
    pressure_relative_residual: 1e-6, pressure_iterations: 30, max_divergence_s_inv: .2, rms_divergence_s_inv: .01, relative_volume_error: .004 };
  summary.time_s = .123; summary.performance = { simulation_seconds_per_wall_second: .25 };
  context.librarySolver = 'cuda_mac_apic'; context.updateSummary(summary);
  assert.equal(node('stability-label').textContent, 'Pressure residual');
  assert.equal(node('extra-label').textContent, 'Marker-CIC volume deviation');
  assert.equal(node('color-field').options[0].disabled, true);
  assert.match(node('model-description').textContent, /Density is prescribed.*Mach is not applicable/);
  assert.match(node('model-description').textContent, /pure affine particle-in-cell \(APIC\)/);
  assert.match(node('model-description').textContent, /Multigrid-preconditioned conjugate gradients/);
  assert.match(node('provenance').textContent, /mac_mgpcg/);
  assert.doesNotMatch(node('model-description').textContent, /maze only|drops remain on/);
  assert.match(node('validation-badge').textContent, /Experimental pressure projection/);
  assert.equal(node('projection-telemetry').hidden, false);
  assert.equal(node('time').textContent, scientificNumber(.123, 's'));
  assert.equal(node('compute-speed').textContent, scientificNumber(.25));
  assert.match(node('compute-caption').textContent, /not current playback speed/);
  assert.equal(node('reset').disabled, false);
  summary.projection_method = 'mac_pcg'; context.updateSummary(summary);
  assert.doesNotMatch(node('model-description').textContent, /Multigrid/);
  context.librarySolver = 'cuda_wcsph'; context.updateSummary(summary);
  assert.equal(node('reset').disabled, true, 'Browsing the reference must not apply its resolution to the active projection solver');
  assert.equal(context.coordinator.active.id, summary.id);
  summary.diagnostics.pressure_relative_residual = .01; context.updateSummary(summary);
  assert.equal(node('play').disabled, true); assert.equal(node('step').disabled, true);
});

test('early navigation retains projection default and solver browsing never mutates or relabels an attached reference run', () => {
  const { context, summary, node, requests } = harness();
  vm.runInContext(section('function updateLibraryNotice(', '\nasync function openPreset('), context);
  context.coordinator.active = null; context.catalog = null; context.librarySolver = 'cuda_mac_apic';
  context.showLibrary('liquid');
  assert.equal(context.librarySolver, 'cuda_mac_apic', 'Navigation is applied before catalog arrival');
  const reference = { id: 'gravity-maze', module: 'liquid', title: 'Reference maze', config: summary.config };
  const projection = { id: 'gravity-maze-flip', module: 'liquid', solver_backend: 'cuda_mac_apic', title: 'Projection maze', config: { module: 'liquid_flip' } };
  context.catalog = { presets: [reference, projection] }; context.showLibrary('liquid');
  assert.equal(node('scene-list').options[0].dataset.preset, projection.id);
  context.coordinator.active = summary; context.selectedPreset = reference;
  context.showLibrary('liquid');
  assert.equal(context.coordinator.active.id, summary.id);
  assert.equal(node('scene-title').textContent, summary.title);
  assert.match(node('solver-badge').textContent, /SPH/);
  assert.equal(node('reset').disabled, true);
  assert.match(node('module-notice').textContent, /Browsing APIC pressure-projection liquids/);
  assert.deepEqual(requests, []);
  context.librarySolver = 'cuda_wcsph'; context.showLibrary('liquid');
  assert.equal(node('reset').disabled, false);
  assert.equal(node('module-notice').hidden, true);
});

test('attached legacy solver remains playable but cannot reset through a newly promoted APIC preset', () => {
  const { context, summary, node, requests } = harness();
  Object.assign(summary, { preset_id: 'gravity-maze-flip', solver_backend: 'cuda_mac_flip', solver_label: 'Incompressible MAC PIC/FLIP', time_s: .123,
    config: { module: 'liquid_flip', spacing_m: .0015, markers_per_axis: 2, flip_ratio: .95 }, diagnostics: { warnings: [] } });
  const promoted = { id: summary.preset_id, module: 'liquid', solver_backend: 'cuda_mac_apic', description: 'New pure APIC scene', config: { module: 'liquid_flip', markers_per_axis: 3, flip_ratio: 0 } };
  context.catalog = { presets: [promoted] }; context.selectedPreset = promoted; context.librarySolver = 'cuda_mac_apic';
  context.updateSummary(summary);
  assert.equal(node('solver-badge').textContent, 'Incompressible MAC PIC/FLIP');
  assert.match(node('model-description').textContent, /legacy PIC\/FLIP/);
  assert.doesNotMatch(node('model-description').textContent, /pure affine/);
  assert.doesNotMatch(node('model-description').textContent, /Multigrid/);
  assert.equal(node('scene-description').textContent, '');
  assert.equal(node('reset').disabled, true); assert.match(node('reset').title, /No compatible scene/);
  assert.equal(node('play').disabled, false); assert.equal(node('step').disabled, false);
  assert.equal(context.coordinator.active.time_s, .123); assert.deepEqual(requests, []);
});

test('incompressible drop scenes show real capillarity metadata, default to milk, and keep warning controls enforced', () => {
  for (const presetId of ['drop-impact-flip', 'capillary-drop-flip']) {
    const { context, summary, node } = harness();
    Object.assign(summary, { preset_id: presetId, title: 'Incompressible drop', solver_backend: 'cuda_mac_apic', projection_method: 'mac_mgpcg',
      capabilities: ['experimental_capillarity'], config: { module: 'liquid_flip', surface_tension_n_m: .05, spacing_m: .0015, markers_per_axis: 3 },
      diagnostics: { warnings: [], capillary_dt_s: .0002, surface_energy_j: .002, native_diagnostics_abi_version: 4,
        interface_reconstruction: 'particle_corrected_advected_level_set', curvature_method: 'root_projected_hessian', interface_rebuilt_from_markers: false,
        interface_particle_correction: 'two_sign_escaped_particle_level_set', interface_correction_changes_zero_set: true,
        interface_cells: 70, curvature_estimator_disagreement_cells: 4,
        curvature_estimator_disagreement_cosine: .5, curvature_estimator_disagreement_is_rejection: false,
        pls_negative_escaped: 2, pls_positive_escaped: 3, pls_corrected_grid_nodes: 7, pls_positive_tracers: 20,
        pls_reseeded_positive_tracers: 2, pls_negative_undercovered_cells: 0,
        pls_correction_volume_change_m3: -1e-9, pls_correction_area_change_m2: -2e-6, pls_correction_surface_energy_change_j: -1e-7,
        interface_volume_m3: .000201, initial_interface_volume_m3: .0002, relative_interface_volume_error: .005, relative_volume_error: .004 } });
    Object.assign(context, { streamedSession: null, materialTouched: false, renderer: { setPlaying() {}, setScene() {} }, configure() {}, createFrameStream: () => ({ dispose() {} }) });
    context.updateSummary(summary);
    assert.equal(node('liquid-material').value, 'milk');
    assert.match(node('model-description').textContent, /Experimental physical surface tension is enabled/);
    assert.doesNotMatch(node('model-description').textContent, /maze only|remain on the reference/);
    assert.match(node('validation-badge').textContent, /Experimental pressure projection \+ surface tension/);
    assert.equal(node('capillary-telemetry').hidden, false);
    assert.equal(node('surface-tension').textContent, '0.05 N/m');
    assert.equal(node('capillary-dt').textContent, scientificNumber(.0002, 's'));
    assert.equal(node('surface-energy').textContent, '0.002 J');
    assert.match(node('interface-methods').textContent, /particle_corrected_advected_level_set.*root_projected_hessian/);
    assert.match(node('interface-methods').title, /4 \/ 70 interface cells.*not a rejection criterion.*thin-gap inaccuracies remain/);
    assert.equal(node('stability-warning').hidden, true, 'Estimator disagreement alone cannot invent a numerical warning');
    assert.equal(node('interface-correction-telemetry').hidden, false);
    assert.equal(node('interface-correction-description').hidden, false);
    assert.equal(node('interface-correction-counts').textContent, '2− / 3+ · 7 nodes');
    assert.equal(node('interface-correction-volume').textContent, scientificNumber(-1e-9, 'm³'));
    assert.match(node('interface-correction-volume').title, /excludes advection and distance maintenance/);
    assert.equal(node('interface-volume-telemetry').hidden, false); assert.equal(node('interface-volume-drift').textContent, '0.5 %');
    assert.equal(node('extra').textContent, '0.4 %');
    summary.diagnostics.relative_interface_volume_error = -.031; context.updateSummary(summary);
    assert.equal(node('play').disabled, true); assert.equal(node('step').disabled, true);
    assert.match(node('stability-warning').textContent, /separate from the marker-CIC proxy/);
    summary.diagnostics.relative_interface_volume_error = .005;
    summary.diagnostics.warnings = ['Interface curvature warning']; context.updateSummary(summary);
    assert.equal(node('play').disabled, true); assert.equal(node('step').disabled, true);
    summary.config.surface_tension_n_m = 0; context.updateSummary(summary);
    assert.match(node('model-description').textContent, /Surface tension is disabled/);
    assert.equal(node('capillary-status').textContent, 'Disabled'); assert.equal(node('capillary-dt').textContent, 'Not applicable');
    assert.equal(node('interface-volume-telemetry').hidden, true);
    assert.equal(node('interface-correction-telemetry').hidden, true);
    assert.equal(node('interface-correction-description').hidden, true);
    assert.equal(node('interface-correction-counts').textContent, '—', 'A later sigma-zero scene cannot retain old correction counts');
  }
});

test('projection library advertises only catalog-reported surface tension without relabeling an active SPH session', () => {
  const { context, summary, node, requests } = harness();
  vm.runInContext(section('function updateLibraryNotice(', '\nasync function openPreset('), context);
  const capillary = { id: 'drop-impact-flip', module: 'liquid', solver_backend: 'cuda_mac_apic', title: 'Incompressible milk impact',
    capabilities: ['experimental_capillarity'], config: { module: 'liquid_flip', surface_tension_n_m: .05 } };
  context.catalog = { presets: [capillary] }; context.librarySolver = 'cuda_mac_apic'; context.showLibrary('liquid');
  assert.match(node('solver-scope').textContent, /drops with physical surface tension/);
  assert.equal(node('scene-list').options[0].dataset.preset, 'drop-impact-flip');
  assert.match(node('solver-badge').textContent, /SPH/); assert.equal(context.coordinator.active, summary); assert.deepEqual(requests, []);
  capillary.capabilities = []; context.showLibrary('liquid');
  assert.doesNotMatch(node('solver-scope').textContent, /drops with physical surface tension/);
});
