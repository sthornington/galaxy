import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { HORIZONS, HORIZON_BUDGET, samplingContract, samplingFailures, diagnosticFailures, capillaryMethodFailures, expectsNumericalWarningUi, presetFailures, liquidScenario, nextBatch, lastBaffleHeight, motionFailures } from './lab-liquid-horizon-checks.mjs';
import { observeBrowser, readBrowserEvidence, collectEvidenceWithin, recordBrowserEvidence } from './lab-liquid-observer.mjs';

test('liquid horizon acceptance rejects warnings, transient flags and missing diagnostics', () => {
  const summary = { state: 'paused', time_s: 0.15, completed_steps: 600, diagnostics: {
    warnings: [], status_flags: 0, timestep_cap_hits: 0, wall_violations: 0,
    mass_relative_error: 0, max_relative_density_error: 0.001, max_mach: 0.01,
  } };
  assert.deepEqual(diagnosticFailures(summary), []);
  for (const patch of [{ warnings: ['transient warning'] }, { status_flags: 128 }, { timestep_cap_hits: 1 },
    { wall_violations: 1 }, { mass_relative_error: 1e-5 }, { max_relative_density_error: 0.03 }, { max_mach: 0.2 }]) {
    assert(diagnosticFailures({ ...summary, diagnostics: { ...summary.diagnostics, ...patch } }).length > 0);
  }
  assert(diagnosticFailures({ ...summary, diagnostics: {} }).length > 0);
  assert.deepEqual(HORIZONS, { 'drop-impact': 0.15, 'gravity-maze': 0.5, 'gravity-maze-flip': 0.5,
    'drop-impact-flip': 0.30, 'capillary-drop-flip': 0.15 });
});

function capillarySummary(presetId = 'drop-impact-flip') {
  return { state: 'paused', preset_id: presetId, time_s: .15, completed_steps: 150, solver_backend: 'cuda_mac_apic', projection_method: 'mac_mgpcg',
    capabilities: ['experimental_capillarity'], config: { module: 'liquid_flip', abi_version: 2, markers_per_axis: 3, flip_ratio: 0,
      surface_tension_n_m: .05, pressure_tolerance: 1e-5, volume_warning_fraction: .03 }, diagnostics: {
      warnings: [], status_flags: 0, timestep_cap_hits: 0, wall_violations: 0, mass_relative_error: 0,
      density_is_prescribed: true, mach_applicable: false, pressure_relative_residual: 1e-6, relative_volume_error: .02,
      max_divergence_s_inv: .002, rms_divergence_s_inv: .0001, max_dimensionless_divergence: .00001, pressure_iterations: 23,
      active_cells: 100, grid_cells: 200, deposited_volume_m3: .001, reconstructed_volume_m3: .001,
      surface_tension_n_m: .05, capillary_dt_s: .0002, surface_area_m2: .04, surface_energy_j: .002,
      initial_surface_energy_j: .003, max_abs_curvature_m_inv: 200, interface_cells: 70, curvature_fallback_cells: 10,
      native_diagnostics_abi_version: 4, interface_volume_m3: .000201, initial_interface_volume_m3: .0002, relative_interface_volume_error: .005,
      interface_reconstruction: 'particle_corrected_advected_level_set', curvature_method: 'root_projected_hessian', interface_rebuilt_from_markers: false,
      interface_particle_correction: 'two_sign_escaped_particle_level_set', interface_correction_changes_zero_set: true,
      interface_distance_maintenance: 'pinned_zero_set_eikonal_tail',
      curvature_estimator_disagreement_cells: 4, curvature_estimator_disagreement_cosine: .5, curvature_estimator_disagreement_is_rejection: false,
      pls_negative_escaped: 2, pls_positive_escaped: 3, pls_corrected_grid_nodes: 7, pls_positive_tracers: 20,
      pls_reseeded_positive_tracers: 2, pls_negative_undercovered_cells: 0,
      pls_correction_volume_change_m3: -1e-9, pls_correction_area_change_m2: -2e-6, pls_correction_surface_energy_change_j: -1e-7,
    } };
}

test('capillary browser methods require actual PH metadata and matching UI, not the historical normal-divergence label', () => {
  const summary = capillarySummary();
  const text = 'Interface: particle_corrected_advected_level_set · Curvature: root_projected_hessian';
  assert.deepEqual(capillaryMethodFailures(summary, text), []);
  for (const curvature_method of ['closest_point_level_set_normal_divergence', 'height_function', undefined]) {
    const changed = { ...summary, diagnostics: { ...summary.diagnostics, curvature_method } };
    assert(capillaryMethodFailures(changed, text).length > 0);
    assert(diagnosticFailures(changed).length > 0, 'Unknown/historical metadata still fails acceptance');
  }
  for (const wrongText of ['', text.replace('root_projected_hessian', 'closest_point_level_set_normal_divergence'), text + ' unverified']) {
    assert(capillaryMethodFailures(summary, wrongText).length > 0);
  }
});

test('warning-banner evidence distinguishes numerical warnings from clean setup or metadata assertion failures', () => {
  const summary = capillarySummary();
  assert.equal(expectsNumericalWarningUi(summary), false);
  assert.equal(expectsNumericalWarningUi(null), false);
  const metadataFailure = { ...summary, diagnostics: { ...summary.diagnostics, curvature_method: 'wrong_method' } };
  assert(diagnosticFailures(metadataFailure).length > 0);
  assert.equal(expectsNumericalWarningUi(metadataFailure), false, 'A contract failure cannot invent a solver warning');
  for (const patch of [{ warnings: ['Unresolved capillary reconstruction'] }, { status_flags: 65536 }, { status_flags: 32768 },
    { timestep_cap_hits: 1 }, { wall_violations: 1 }, { pressure_relative_residual: .01 }, { relative_interface_volume_error: .04 }]) {
    const warned = { ...summary, diagnostics: { ...summary.diagnostics, ...patch } };
    assert(diagnosticFailures(warned).length > 0);
    assert.equal(expectsNumericalWarningUi(warned), true, JSON.stringify(patch));
  }
  assert.equal(expectsNumericalWarningUi({ ...summary, state: 'failed', last_error: 'Native trial rolled back' }), true);
});

test('new APIC drop cases preserve exact backend, catalog coefficient and capability identity', () => {
  for (const id of ['drop-impact-flip', 'capillary-drop-flip']) {
    const summary = capillarySummary(id), preset = { id, config: { ...summary.config }, capabilities: [...summary.capabilities] };
    assert.deepEqual(presetFailures(summary, preset), []);
    for (const patch of [{ preset_id: 'gravity-maze-flip' }, { solver_backend: 'cuda_wcsph' }, { projection_method: 'mac_pcg' },
      ...[{ surface_tension_n_m: 0 }, { surface_tension_n_m: .051 }, { markers_per_axis: 2 }, { flip_ratio: .95 }, { module: 'liquid' }]
        .map(config => ({ config: { ...summary.config, ...config } }))]) {
      assert(presetFailures({ ...summary, ...patch }, preset).length > 0);
    }
    assert(presetFailures(summary, { ...preset, capabilities: [] }).length > 0);
    assert(presetFailures(summary, { ...preset, config: { ...preset.config, surface_tension_n_m: 0 } }).length > 0);
  }
  assert.deepEqual(presetFailures({ config: {} }, { id: 'drop-impact' }), [], 'Legacy SPH contract remains separate');
  assert.equal(liquidScenario('drop-impact-flip'), 'impact');
  assert.equal(liquidScenario('capillary-drop-flip'), 'static-capillary');
  assert.equal(liquidScenario('gravity-maze-flip'), 'maze');
  assert.throws(() => liquidScenario('unknown-flip'), /Unsupported/);
});

test('capillary projection gates finite native diagnostics and energy identity without relaxing pressure/volume/flag guards', () => {
  const summary = capillarySummary();
  assert.deepEqual(diagnosticFailures(summary), []);
  for (const patch of [{ surface_tension_n_m: .051 }, { capillary_dt_s: 0 }, { capillary_dt_s: null }, { surface_area_m2: NaN },
    { surface_energy_j: -.001 }, { surface_energy_j: .003 }, { initial_surface_energy_j: -1 }, { max_abs_curvature_m_inv: Infinity },
    { interface_cells: 201 }, { interface_cells: 1.5 }, { curvature_fallback_cells: 71 }, { curvature_fallback_cells: -1 },
    { status_flags: 32768 }, { warnings: ['energy guard'] }, { relative_volume_error: .031 }, { pressure_relative_residual: .000011 }]) {
    assert(diagnosticFailures({ ...summary, diagnostics: { ...summary.diagnostics, ...patch } }).length > 0, JSON.stringify(patch));
  }
  for (const key of ['capillary_dt_s', 'surface_energy_j', 'initial_surface_energy_j', 'surface_area_m2', 'interface_cells', 'curvature_fallback_cells']) {
    const diagnostics = { ...summary.diagnostics }; delete diagnostics[key];
    assert(diagnosticFailures({ ...summary, diagnostics }).length > 0, key);
  }
  assert(diagnosticFailures({ ...summary, capabilities: [] }).length > 0);
  assert(diagnosticFailures({ ...summary, capabilities: 'experimental_capillarity' }).length > 0);
  const sigmaZero = { ...summary, config: { ...summary.config, surface_tension_n_m: 0 }, capabilities: [] };
  delete sigmaZero.diagnostics.capillary_dt_s;
  assert.deepEqual(diagnosticFailures(sigmaZero), [], 'Existing noncapillary maze does not need a finite capillary limit');
});

test('projection horizon acceptance uses residual and volume gates, never constant-density or Mach placeholders', () => {
  const summary = { state: 'paused', time_s: .5, completed_steps: 500, solver_backend: 'cuda_mac_apic',
    config: { module: 'liquid_flip', pressure_tolerance: 1e-5, volume_warning_fraction: .03 }, diagnostics: {
      warnings: [], status_flags: 0, timestep_cap_hits: 0, wall_violations: 0, mass_relative_error: 0,
      density_is_prescribed: true, mach_applicable: false, pressure_relative_residual: 1e-6, relative_volume_error: .02,
      max_divergence_s_inv: .002, rms_divergence_s_inv: .0001, max_dimensionless_divergence: .00001, pressure_iterations: 23,
      active_cells: 100, grid_cells: 200, deposited_volume_m3: .001, reconstructed_volume_m3: .001,
    } };
  assert.deepEqual(diagnosticFailures(summary), []);
  for (const patch of [{ pressure_relative_residual: .01 }, { relative_volume_error: -.04 }, { rms_divergence_s_inv: NaN },
    { pressure_relative_residual: -1e-6 }, { max_divergence_s_inv: -1 }, { max_dimensionless_divergence: .00011 },
    { density_is_prescribed: false }, { mach_applicable: true }, { warnings: ['projection failed'] }]) {
    assert(diagnosticFailures({ ...summary, diagnostics: { ...summary.diagnostics, ...patch } }).length > 0);
  }
  assert(diagnosticFailures({ ...summary, diagnostics: {} }).length > 0);
});

test('particle-corrected capillary diagnostics require ABI4 and an independent consistent interface-volume gate', () => {
  const summary = capillarySummary();
  assert.equal(summary.config.abi_version, 2, 'Config ABI is distinct from diagnostics ABI');
  assert.deepEqual(diagnosticFailures(summary), []);
  for (const patch of [{ native_diagnostics_abi_version: 2 }, { native_diagnostics_abi_version: 3 }, { native_diagnostics_abi_version: undefined },
    { interface_volume_m3: 0 }, { initial_interface_volume_m3: 0 }, { initial_interface_volume_m3: null },
    { interface_volume_m3: Infinity }, { relative_interface_volume_error: .031 }, { relative_interface_volume_error: -.031 },
    { relative_interface_volume_error: undefined }, { relative_interface_volume_error: .006 },
    { interface_reconstruction: 'marker_concentration_isosurface' }, { curvature_method: 'height_function' },
    { interface_reconstruction: 'advected_level_set' }, { interface_particle_correction: undefined },
    { interface_particle_correction: 'global_marker_rebuild' }, { interface_correction_changes_zero_set: false },
    { interface_distance_maintenance: undefined },
    { interface_rebuilt_from_markers: true }, { interface_rebuilt_from_markers: undefined }]) {
    assert(diagnosticFailures({ ...summary, diagnostics: { ...summary.diagnostics, ...patch } }).length > 0, JSON.stringify(patch));
  }
  const independent = { ...summary, diagnostics: { ...summary.diagnostics, relative_volume_error: 0, interface_volume_m3: .000208, relative_interface_volume_error: .04 } };
  assert(diagnosticFailures(independent).some(message => message.includes('interface volume drift')), 'Perfect marker-CIC volume cannot waive interface drift');
  const zeroSigma = { ...independent, config: { ...summary.config, surface_tension_n_m: 0 } };
  assert.deepEqual(diagnosticFailures(zeroSigma), [], 'Legacy sigma-zero maze has no persistent capillary requirements');
});

test('accepted particle-correction diagnostics retain signed deltas and sigma-area energy identity without invented thresholds', () => {
  const summary = capillarySummary();
  for (const key of ['pls_negative_escaped', 'pls_positive_escaped', 'pls_corrected_grid_nodes', 'pls_positive_tracers',
    'pls_reseeded_positive_tracers', 'pls_negative_undercovered_cells']) {
    for (const value of [undefined, -1, .5, Infinity]) {
      assert(diagnosticFailures({ ...summary, diagnostics: { ...summary.diagnostics, [key]: value } }).length > 0, `${key}:${value}`);
    }
  }
  for (const key of ['pls_correction_volume_change_m3', 'pls_correction_area_change_m2', 'pls_correction_surface_energy_change_j']) {
    for (const value of [undefined, NaN, Infinity]) {
      assert(diagnosticFailures({ ...summary, diagnostics: { ...summary.diagnostics, [key]: value } }).length > 0, key);
    }
  }
  for (const sign of [-1, 0, 1]) {
    const diagnostics = { ...summary.diagnostics, pls_correction_volume_change_m3: sign * .0001,
      pls_correction_area_change_m2: sign * .01, pls_correction_surface_energy_change_j: sign * .0005 };
    assert.deepEqual(diagnosticFailures({ ...summary, diagnostics }), [], 'No new signed per-correction volume/energy limit');
  }
  const wrong = { ...summary, diagnostics: { ...summary.diagnostics, pls_correction_surface_energy_change_j: 1e-7 } };
  assert(diagnosticFailures(wrong).some(message => /Correction-only surface-energy/.test(message)));
  const cancelled = { ...summary, diagnostics: { ...summary.diagnostics, pls_correction_area_change_m2: 0,
    pls_correction_surface_energy_change_j: Number.EPSILON * summary.diagnostics.surface_energy_j } };
  assert.deepEqual(diagnosticFailures(cancelled), [], 'Signed sums allow only machine-scale cancellation error');
  const zeroSigma = { ...summary, config: { ...summary.config, surface_tension_n_m: 0 }, diagnostics: { ...summary.diagnostics } };
  for (const key of Object.keys(zeroSigma.diagnostics).filter(key => key.startsWith('pls_'))) delete zeroSigma.diagnostics[key];
  assert.deepEqual(diagnosticFailures(zeroSigma), [], 'Sigma-zero maze has no tracer-correction requirements');
});

test('curvature estimator disagreement is bounded telemetry, not a physical warning or rejection', () => {
  const summary = capillarySummary();
  for (const count of [0, 4, summary.diagnostics.interface_cells]) {
    const tested = { ...summary, diagnostics: { ...summary.diagnostics, curvature_estimator_disagreement_cells: count } };
    assert.deepEqual(diagnosticFailures(tested), []);
    assert.equal(expectsNumericalWarningUi(tested), false);
  }
  for (const patch of [{ curvature_estimator_disagreement_cells: -1 }, { curvature_estimator_disagreement_cells: .5 },
    { curvature_estimator_disagreement_cells: 71 }, { curvature_estimator_disagreement_cells: undefined },
    { curvature_estimator_disagreement_cosine: .4 }, { curvature_estimator_disagreement_cosine: undefined },
    { curvature_estimator_disagreement_is_rejection: true }, { curvature_estimator_disagreement_is_rejection: undefined }]) {
    assert(diagnosticFailures({ ...summary, diagnostics: { ...summary.diagnostics, ...patch } }).length > 0, JSON.stringify(patch));
  }
});

test('horizon batches ramp conservatively and respect measured command latency', () => {
  assert.deepEqual([0, 1, 2, 3].map(n => nextBatch(0.1, 100, n)), [1, 2, 4, 8]);
  assert.equal(nextBatch(2, 100, 8), 1);
  assert.equal(nextBatch(0.1, 3, 8), 3);
});

test('operational motion uses actual baffle faces and tagged droplet descent, not an elapsed clock alone', () => {
  const geometry = [0.8, 0.6, 0.4, 0.2].map(y => ({ kind: 'box', role: 'baffle', center: [0.5, y, 0.5], size: [1, 0.1, 1] }));
  assert(Math.abs(lastBaffleHeight(geometry) - 0.15) < 1e-12);
  assert.throws(() => lastBaffleHeight(geometry.slice(1)), /four/);
  const config = { spacing_m: 0.001, droplet_radius_m: 0.006 };
  assert(motionFailures('drop-impact', config, { maxDisplacementM: 0, dropCount: 5, initialDropMeanY: 0.04, dropMeanY: 0.04, peakDropAtPool: 0 }).length > 0);
  assert.deepEqual(motionFailures('drop-impact', config, { maxDisplacementM: 0.03, dropCount: 5, initialDropMeanY: 0.04, dropMeanY: 0.015, peakDropAtPool: 3 }), []);
  assert.deepEqual(motionFailures('drop-impact-flip', config, { maxDisplacementM: 0.03, dropCount: 5, initialDropMeanY: 0.04, dropMeanY: 0.015, peakDropAtPool: 3 }), []);
  assert(motionFailures('drop-impact-flip', config, { maxDisplacementM: 0.03, dropCount: 5, initialDropMeanY: 0.04, dropMeanY: 0.039, peakDropAtPool: 0 }).length > 0);
  assert.deepEqual(motionFailures('gravity-maze', config, { maxDisplacementM: 0.1, belowLastBaffle: 10, count: 1000 }), []);
  assert(motionFailures('gravity-maze', config, { maxDisplacementM: 0.1, belowLastBaffle: 0, count: 1000 }).length > 0);
});

test('static capillary horizon observes tagged markers without inventing descent or maze passage', () => {
  const config = { spacing_m: .001, droplet_radius_m: .006 };
  const frame = { count: 100, dropCount: 100, initialDropMeanY: .03, dropMeanY: .03, maxDisplacementM: 0, belowLastBaffle: 0, peakDropAtPool: 0 };
  assert.deepEqual(motionFailures('capillary-drop-flip', config, frame), []);
  for (const patch of [{ count: 0 }, { dropCount: 0 }, { dropMeanY: NaN }, { initialDropMeanY: null }, { maxDisplacementM: NaN }]) {
    assert(motionFailures('capillary-drop-flip', config, { ...frame, ...patch }).length > 0);
  }
  assert(motionFailures('drop-impact-flip', config, frame).length > 0, 'The static exception must not waive actual impact motion');
});

test('only large new APIC impact permits explicitly reported deterministic sampling, with unchanged identities', () => {
  const summary = { solver_backend: 'cuda_mac_apic', diagnostics: { fluid_particles: 1_800_000 }, sample_count: HORIZON_BUDGET,
    preview_budget: HORIZON_BUDGET, sampling_generation: 0 };
  const contract = samplingContract('drop-impact-flip', summary);
  assert.equal(contract.mode, 'sampled-operational');
  assert.equal(contract.full_population, 1_800_000); assert.equal(contract.shown_count, 262144);
  assert.equal(contract.sampling_rule, 'floor(k*N/n)');
  assert.deepEqual(samplingFailures(summary, contract, { count: 262144, sampling_generation: 0 }), []);
  for (const preset of ['drop-impact', 'gravity-maze', 'gravity-maze-flip', 'capillary-drop-flip']) {
    assert.throws(() => samplingContract(preset, summary), /Full sampling/);
  }
  assert.throws(() => samplingContract('drop-impact-flip', { ...summary, solver_backend: 'cuda_wcsph' }), /Full sampling/);
  for (const patch of [{ preview_budget: 131072 }, { sampling_generation: 1 }, { sample_count: 131072 }, { diagnostics: { fluid_particles: 1_800_001 } }]) {
    assert(samplingFailures({ ...summary, ...patch }, contract).length > 0);
  }
  assert(samplingFailures(summary, contract, { count: 262144, sampling_generation: 1 }).length > 0);
  assert(samplingFailures(summary, contract, { count: 131072, sampling_generation: 0 }).length > 0);
  assert.throws(() => samplingContract('drop-impact-flip', { ...summary, sample_count: 131072 }), /did not fill/);
  for (const preset of Object.keys(HORIZONS)) {
    const full = samplingContract(preset, { ...summary, diagnostics: { fluid_particles: 100 }, sample_count: 100 });
    assert.equal(full.mode, 'full-canonical'); assert.equal(full.full_population, full.shown_count);
  }
});

test('packet observer counts maze arrivals only inside resolved tank bounds, excluding overflow and below-floor samples', () => {
  class Socket {
    listeners = new Map();
    readyState = 1;
    addEventListener(event, listener) { this.listeners.set(event, listener); }
    emit(data) { this.listeners.get('message')({ data }); }
    send(data) { this.lastSent = data; }
  }
  class Context { drawArrays() {} drawArraysInstanced() {} }
  const sandbox = { window: {}, WebSocket: Socket, WebGL2RenderingContext: Context, ArrayBuffer, DataView, Float32Array,
    options: { config: { droplet_radius_m: 0, spacing_m: .01, fluid_max_m: [100, 100, 100], domain_size_m: [100, 100, 100] },
      belowY: 4, bounds: [1, 2, 3, 9, 11, 8] } };
  vm.runInNewContext('(' + observeBrowser.toString() + ')(options)', sandbox);
  const socket = new sandbox.window.WebSocket();
  const positions = [
    [5, 3, 5], // inside, below final baffle
    [0, 3, 5], [10, 3, 5], // outside either x face, but inside ideal config domain
    [5, 3, 2], [5, 3, 9], // outside either z face
    [5, 1, 5], // below resolved floor
    [5, 4, 5], [5, 5, 5], // on/above final baffle's lower face
    [1, 2, 3], [9, 3, 8], // inclusive lower faces; exclusive upper faces
  ];
  function packet(points, sequence) {
    const buffer = new ArrayBuffer(128 + points.length * 32), header = new DataView(buffer);
    header.setUint32(0, 0x314d4c4e, true); header.setUint32(8, 2, true); header.setUint32(12, points.length, true);
    header.setBigUint64(16, BigInt(sequence), true);
    const values = new Float32Array(buffer, 128);
    points.forEach((p, i) => values.set([...p, 0, 0, 0, 1000, 0], i * 8)); return buffer;
  }
  socket.emit(packet(positions.map(([x, , z]) => [x, 5, z]), 1));
  assert.equal(sandbox.window.__liquidHorizon.frame.belowLastBaffle, 0);
  socket.emit(packet(positions, 2));
  assert.equal(sandbox.window.__liquidHorizon.frame.belowLastBaffle, 2);
  assert.equal(sandbox.window.__liquidHorizon.frame.count, positions.length, 'Overflow remains in the full mass denominator');
  assert.deepEqual(Array.from(sandbox.window.__liquidHorizon.errors), []);
  // Moving only overflow below the baffle must never satisfy the passage gate.
  socket.emit(packet(positions.map((p, i) => [p[0], [0, 6, 7, 8, 9].includes(i) ? 5 : p[1], p[2]]), 3));
  assert.equal(sandbox.window.__liquidHorizon.frame.belowLastBaffle, 0);
  assert(motionFailures('gravity-maze', sandbox.options.config, sandbox.window.__liquidHorizon.frame).length > 0);
  socket.send('ack');
  assert.equal(socket.lastSent, 'ack', 'Instrumentation must forward the real acknowledgement');
  assert.equal(sandbox.window.__liquidHorizon.sockets[0].acknowledgements, 1);
  assert.equal(sandbox.window.__liquidHorizon.sockets[0].lastSequence, '3');
  for (let i = 0; i < 200; i++) socket.send('ack');
  assert.equal(sandbox.window.__liquidHorizon.socketEvents.length, 128, 'Socket journal must remain bounded');
  const newGeneration = packet(positions, 4); new DataView(newGeneration).setUint32(120, 1, true);
  socket.emit(newGeneration);
  assert.equal(sandbox.window.__liquidHorizon.frame.sequence, '3', 'A changed sample mapping cannot overwrite identity-based motion');
  assert(sandbox.window.__liquidHorizon.errors.includes('Selected marker sampling generation changed'));
});

test('failure evidence preserves latest observer errors, socket ACKs and hidden/UI state without clearing failures', () => {
  const state = { frame: { sequence: '4' }, errors: ['bad packet'], glErrors: [1282], draws: 7,
    sockets: [{ id: 1, state: 'open', messages: 4, acknowledgements: 3 }],
    socketEvents: [{ socket: 1, kind: 'message', sequence: '4' }], graphicsChecks: [], contextEvents: [], checkGraphics() {} };
  const sandbox = { window: { __liquidHorizon: state }, document: { hidden: true, visibilityState: 'hidden',
    getElementById(id) { return { textContent: { connection: 'Reconnecting', status: 'Paused', freshness: '10 s since latest field' }[id] }; } } };
  const evidence = vm.runInNewContext('(' + readBrowserEvidence.toString() + ')()', sandbox);
  assert.equal(evidence.hidden, true);
  assert.equal(evidence.connection, 'Reconnecting');
  assert.equal(evidence.status, 'Paused');
  assert.equal(evidence.observer.frame.sequence, '4', 'A frame arriving after timeout remains visible in failure evidence');
  assert.deepEqual(Array.from(evidence.observer.errors), ['bad packet']);
  assert.equal(evidence.observer.sockets[0].acknowledgements, 3);
  assert.equal(evidence.observer.glErrors[0], 1282);
  assert.equal(state.errors.length, 1, 'Collecting evidence must not erase the original failure');
});

function graphicsFixture() {
  class Socket {}
  class Context {
    NO_ERROR = 0;
    reads = 0;
    draws = 0;
    lost = false;
    pendingErrors = [];
    listeners = new Map();
    canvas = { addEventListener: (name, listener) => this.listeners.set(name, listener) };
    drawArrays() { this.draws++; }
    drawArraysInstanced() { this.draws++; }
    getError() { this.reads++; return this.pendingErrors.shift() ?? 0; }
    isContextLost() { return this.lost; }
  }
  const sandbox = { window: {}, WebSocket: Socket, WebGL2RenderingContext: Context,
    options: { config: {}, belowY: null, bounds: [] }, document: { hidden: false, visibilityState: 'visible', getElementById: () => null } };
  vm.runInNewContext('(' + observeBrowser.toString() + ')(options)', sandbox);
  return { state: sandbox.window.__liquidHorizon, context: new Context(),
    evidence: () => vm.runInNewContext('(' + readBrowserEvidence.toString() + ')()', sandbox) };
}

test('draw observer never reads back GL errors; explicit evidence drains sticky errors without erasing them', () => {
  const { context, state, evidence } = graphicsFixture();
  context.pendingErrors.push(1280, 1282);
  for (let i = 0; i < 100; i++) { context.drawArrays(); context.drawArraysInstanced(); }
  assert.equal(context.draws, 200, 'Every real draw must still be forwarded');
  assert.equal(state.draws, 200);
  assert.equal(context.reads, 0, 'No per-draw GPU synchronization may be introduced by observation');
  const first = evidence();
  assert.equal(context.reads, 3);
  assert.deepEqual(Array.from(first.observer.glErrors), [1280, 1282]);
  assert.equal(first.observer.graphicsChecks[0].contexts, 1);
  const second = evidence();
  assert.deepEqual(Array.from(second.observer.glErrors), [1280, 1282], 'Previously detected errors stay fatal');
  const report = { accepted: true, failures: [] };
  recordBrowserEvidence(report, 'capture', second);
  assert.equal(report.accepted, false);
  assert.deepEqual(report.failures, ['WebGL error 1280', 'WebGL error 1282']);
});

test('context loss remains a failure even if restored before the next evidence barrier', () => {
  const { context, state, evidence } = graphicsFixture();
  context.drawArrays();
  context.listeners.get('webglcontextlost')();
  context.listeners.get('webglcontextrestored')();
  assert.equal(evidence().observer.contextEvents.length, 2);
  assert(state.errors.includes('WebGL context lost during horizon validation'));
  context.lost = true;
  const before = context.reads;
  evidence();
  assert.equal(context.reads, before, 'Lost contexts must not spin draining CONTEXT_LOST_WEBGL');
  assert(state.errors.includes('WebGL context is lost at evidence barrier'));
});

test('graphics evidence rejects missing contexts and bounds a non-terminating GL error drain', () => {
  const { context, state, evidence } = graphicsFixture();
  assert.throws(evidence, /No drawn WebGL context/);
  context.drawArrays(); context.pendingErrors = new Array(50).fill(1282);
  evidence();
  assert.equal(context.reads, 16);
  assert(state.errors.some(message => message.includes('16 checks')));
});

test('missing or timed-out browser evidence fails acceptance closed without changing the deadline', async () => {
  const report = { accepted: true, failures: [] };
  let failure;
  try { await collectEvidenceWithin({ evaluate: () => new Promise(() => {}) }, 5); }
  catch (error) { failure = error; }
  assert.match(failure?.message, /timed out/);
  recordBrowserEvidence(report, 'after-capture', null, failure);
  assert.equal(report.accepted, false);
  assert.match(report.failures[0], /after-capture: Browser evidence collection timed out/);
  assert.equal(report.browserEvidence[0].collection_error, failure.message);
  const missing = { accepted: true, failures: [] };
  recordBrowserEvidence(missing, 'missing', {});
  assert.equal(missing.accepted, false);
  await assert.rejects(collectEvidenceWithin({ evaluate: async () => { throw new Error('Lost browser'); } }), /Lost browser/);
});
