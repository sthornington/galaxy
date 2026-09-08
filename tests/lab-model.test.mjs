import test from 'node:test';
import assert from 'node:assert/strict';
import { createApi, createSessionCoordinator } from '../crates/sim-server/static/lab/api.mjs';
import { sceneFromSummary, surfaceCoverageScale, addDerivedRanges, diagnosticsView, scientificNumber, solverInfo, liquidInterfaceInfo, presetForSession, libraryPresets, matchesLibrary, createFieldRate, createDrawRate } from '../crates/sim-server/static/lab/model.mjs';
import { domainBounds, createCamera, cameraMatrices, obstacleMesh, boxLines } from '../crates/sim-server/static/lab/math.mjs';

const aero = { id: 'one', module: 'aero', bounds_m: [0, 0, 0, 2, 1, 1], geometry: [{ kind: 'sphere', center: [0.7, 0.5, 0.5], radius: 0.1 }],
  config: { module: 'aero', nx: 20, ny: 10, nz: 10, dx_m: 0.1, dt_s: 0.01, density_kg_m3: 1.2, reference_velocity_m_s: 2, kinematic_viscosity_m2_s: 0.01 },
  diagnostics: { max_speed_m_s: 3, max_mach: 0.06, mass_relative_error: 0.0001 } };

test('scene metadata preserves actual geometry and derives density from the lattice EOS only', () => {
  const scene = sceneFromSummary(aero); assert.deepEqual(scene.geometry, aero.geometry);
  assert.deepEqual(scene.domain, { min: [0, 0, 0], max: [2, 1, 1] });
  const frame = addDerivedRanges({ module: 'aero', ranges: { pressure: [-10, 10] } }, scene);
  assert(Math.abs(frame.ranges.density[0] - 0.9) < 1e-12); assert(Math.abs(frame.ranges.density[1] - 1.5) < 1e-12);
  assert.equal(sceneFromSummary({ ...aero, config: {} }).densityConversion, undefined);
});

test('telemetry distinguishes reference Re, CFL, mass drift and accumulated stability warnings', () => {
  const view = diagnosticsView(aero); assert.equal(view.resolution, 2000); assert.equal(view.reynolds, 40);
  assert(Math.abs(view.cfl - 0.3) < 1e-12); assert.equal(view.massDrift, 0.0001); assert.deepEqual(view.warnings, []);
  const warning = diagnosticsView({ ...aero, diagnostics: { max_mach: 0.3, unstable: true, timestep_cap_hits: 2, wall_violations: 1, status_flags: 4, max_relative_density_error: 0.12 } });
  assert.equal(warning.warnings.length, 6);
  assert.equal(diagnosticsView({ ...aero, module: 'liquid', diagnostics: { mass_kg: 1.01, initial_mass_kg: 1 } }).massDrift.toFixed(2), '0.01');
  assert.equal(scientificNumber(NaN), '—'); assert.equal(scientificNumber(null), '—');
});

test('liquid display guards use the same 2% density and 0.1 Mach limits as CUDA', () => {
  const summary = { ...aero, module: 'liquid', diagnostics: { warnings: [], max_mach: .099, max_relative_density_error: .019 } };
  assert.deepEqual(diagnosticsView(summary).warnings, []);
  const density = diagnosticsView({ ...summary, diagnostics: { max_relative_density_error: .02001 } });
  assert.match(density.warnings.join(' '), /exceeds 2%/);
  const mach = diagnosticsView({ ...summary, diagnostics: { max_mach: .10001 } });
  assert.match(mach.warnings.join(' '), /exceeds 0\.1/);
  assert.match(diagnosticsView({ ...aero, diagnostics: { max_mach: .15001 } }).warnings.join(' '), /exceeds 0\.15/);
});

test('surface coverage uses only valid full/displayed counts and leaves physical inspection radii unchanged', () => {
  assert.equal(surfaceCoverageScale(252000, 252000), 1);
  assert.equal(surfaceCoverageScale(252000, 126000), Math.cbrt(2));
  assert.equal(surfaceCoverageScale(252000, 1), 4);
  assert.equal(surfaceCoverageScale(3513856, 131072), Math.cbrt(3513856 / 131072));
  assert.equal(surfaceCoverageScale(3513856, 262144), Math.cbrt(3513856 / 262144));
  for (const total of [undefined, null, 0, -1, NaN, Infinity, 100.5, '252000', Number.MAX_SAFE_INTEGER + 1]) assert.equal(surfaceCoverageScale(total, 100), 1);
  for (const shown of [undefined, null, 0, -1, NaN, Infinity, 100.5, '100', 252001]) assert.equal(surfaceCoverageScale(252000, shown), 1);
  const summary = { ...aero, module: 'liquid', config: { module: 'liquid', spacing_m: .001 }, diagnostics: { fluid_particles: 1000, boundary_particles: 4000 } };
  const scene = sceneFromSummary(summary);
  assert.equal(scene.particleCount, 1000, 'Boundary particles are not liquid surface coverage');
  assert.equal(scene.particleRadius, .001 * .48);
  assert.equal(sceneFromSummary({ ...summary, diagnostics: {} }).particleCount, undefined, 'Scene reset cannot retain the previous population');
  assert.equal(sceneFromSummary(aero).particleCount, undefined);
});

test('projection backend identity, material spacing and diagnostics remain distinct from reference SPH', () => {
  const summary = { module: 'liquid', solver_backend: 'cuda_mac_apic', bounds_m: [0, 0, 0, 1, 1, 1], config: { module: 'liquid_flip', spacing_m: .0015, markers_per_axis: 3, flip_ratio: 0,
    pressure_tolerance: 1e-5, volume_warning_fraction: .03 }, diagnostics: { density_is_prescribed: true, mach_applicable: false,
    max_mach: 5, max_relative_density_error: 5, pressure_relative_residual: 1e-6, relative_volume_error: .02 } };
  assert.equal(solverInfo(summary).backend, 'cuda_mac_apic');
  assert.equal(sceneFromSummary(summary).particleRadius, .0005 * .48);
  const view = diagnosticsView(summary); assert.equal(view.mach, null); assert.equal(view.densityError, null); assert.deepEqual(view.warnings, []);
  assert.equal(diagnosticsView({ ...summary, diagnostics: { pressure_relative_residual: .01, relative_volume_error: -.04 } }).warnings.length, 2);
  assert.match(diagnosticsView({ ...summary, diagnostics: { max_dimensionless_divergence: .00011 } }).warnings.join(' '), /divergence limit/);
  assert.match(diagnosticsView({ ...summary, diagnostics: { pressure_relative_residual: -1e-6 } }).warnings.join(' '), /negative projection/);
  const reference = { ...summary, solver_backend: 'cuda_wcsph', config: { module: 'liquid' } }, catalog = { presets: [summary, reference, aero] };
  assert.deepEqual(libraryPresets(catalog, 'liquid', 'cuda_mac_apic'), [summary]);
  assert.deepEqual(libraryPresets(catalog, 'liquid', 'cuda_wcsph'), [reference]);
  assert.equal(matchesLibrary(summary, 'liquid', 'cuda_wcsph'), false);
  assert.equal(matchesLibrary(reference, 'liquid', 'cuda_wcsph'), true);
});

test('physical APIC capillarity requires the session capability and exposes only actual finite diagnostics', () => {
  const summary = { module: 'liquid', solver_backend: 'cuda_mac_apic', config: { module: 'liquid_flip', surface_tension_n_m: .05 },
    capabilities: ['experimental_capillarity'], diagnostics: { capillary_dt_s: .0002, surface_energy_j: .002,
      interface_reconstruction: 'reported_interface', curvature_method: 'reported_curvature' } };
  const view = liquidInterfaceInfo(summary);
  assert.equal(view.experimental, true); assert.equal(view.enabled, true); assert.equal(view.sigma, .05);
  assert.equal(view.capillaryDt, .0002); assert.equal(view.surfaceEnergy, .002); assert.equal(view.reconstruction, 'reported_interface');
  assert.equal(view.curvatureMethod, 'reported_curvature');
  assert.equal(liquidInterfaceInfo({ ...summary, capabilities: [] }, summary).enabled, false, 'Explicit session capabilities cannot inherit a newer catalog’s physics');
  assert.equal(liquidInterfaceInfo({ ...summary, capabilities: undefined }, summary).enabled, true);
  assert.equal(liquidInterfaceInfo({ ...summary, capabilities: undefined }, { capabilities: 'experimental_capillarity' }).enabled, false);
  const disabled = liquidInterfaceInfo({ ...summary, config: { module: 'liquid_flip', surface_tension_n_m: 0 } });
  assert.equal(disabled.enabled, false); assert.equal(disabled.capillaryDt, null); assert.equal(disabled.surfaceEnergy, null);
  for (const value of [undefined, null, -1, NaN, Infinity, '.05']) assert.equal(liquidInterfaceInfo({ ...summary, config: { surface_tension_n_m: value } }).sigma, null);
  const unavailable = liquidInterfaceInfo({ ...summary, diagnostics: { capillary_dt_s: -1, surface_energy_j: Infinity } });
  assert.equal(unavailable.capillaryDt, null); assert.equal(unavailable.surfaceEnergy, null);
  const sph = liquidInterfaceInfo({ ...summary, solver_backend: 'cuda_wcsph', config: { module: 'liquid', surface_tension_n_m: .05 }, capabilities: [] });
  assert.equal(sph.enabled, true); assert.equal(sph.experimental, false, 'Reference SPH remains its own backend');
});

test('persistent level-set volume is separate from marker-CIC volume and never synthesized for legacy/SPH fields', () => {
  const summary = { module: 'liquid', solver_backend: 'cuda_mac_apic', config: { module: 'liquid_flip', surface_tension_n_m: .05, volume_warning_fraction: .03 },
    capabilities: ['experimental_capillarity'], diagnostics: { native_diagnostics_abi_version: 3,
      interface_reconstruction: 'advected_level_set', interface_rebuilt_from_markers: false,
      interface_volume_m3: .000201, initial_interface_volume_m3: .0002, relative_interface_volume_error: .005, relative_volume_error: -.02 } };
  const view = liquidInterfaceInfo(summary);
  assert.equal(view.persistent, true); assert.equal(view.interfaceVolumeDrift, .005);
  assert.equal(view.interfaceVolume, .000201); assert.equal(view.initialInterfaceVolume, .0002);
  assert.equal(diagnosticsView(summary).volumeError, -.02, 'Existing marker-CIC metric must retain its own value');
  assert.deepEqual(diagnosticsView(summary).warnings, []);
  for (const drift of [.031, -.031]) assert.match(diagnosticsView({ ...summary, diagnostics: { ...summary.diagnostics, relative_interface_volume_error: drift } }).warnings.join(' '), /interface volume drift exceeds 3%/);
  for (const value of [undefined, null, NaN, Infinity, '.005']) assert.equal(liquidInterfaceInfo({ ...summary, diagnostics: { ...summary.diagnostics, relative_interface_volume_error: value } }).interfaceVolumeDrift, null);
  assert.equal(liquidInterfaceInfo({ ...summary, diagnostics: { ...summary.diagnostics, interface_rebuilt_from_markers: true } }).interfaceVolumeDrift, null);
  const legacy = { ...summary, diagnostics: { relative_volume_error: .01 } };
  assert.equal(liquidInterfaceInfo(legacy).interfaceVolumeDrift, null, 'A marker proxy cannot stand in for missing interface diagnostics');
  const sph = { ...summary, solver_backend: 'cuda_wcsph', config: { module: 'liquid', surface_tension_n_m: .05 }, diagnostics: { ...summary.diagnostics, relative_interface_volume_error: .5 } };
  assert.equal(liquidInterfaceInfo(sph).persistent, false); assert.deepEqual(diagnosticsView(sph).warnings, []);
  const maze = { ...summary, config: { ...summary.config, surface_tension_n_m: 0 }, diagnostics: { relative_interface_volume_error: .5 } };
  assert.equal(liquidInterfaceInfo(maze).interfaceVolumeDrift, null); assert.deepEqual(diagnosticsView(maze).warnings, []);
});

test('particle-corrected interface metadata distinguishes local geometric correction from a whole-field marker rebuild', () => {
  const summary = { module: 'liquid', solver_backend: 'cuda_mac_apic', config: { module: 'liquid_flip', surface_tension_n_m: .05 },
    capabilities: ['experimental_capillarity'], diagnostics: { interface_reconstruction: 'particle_corrected_advected_level_set',
      interface_rebuilt_from_markers: false, interface_particle_correction: 'two_sign_escaped_particle_level_set',
      interface_correction_changes_zero_set: true, relative_interface_volume_error: .005,
      pls_negative_escaped: 2, pls_positive_escaped: 3, pls_corrected_grid_nodes: 7, pls_positive_tracers: 20,
      pls_reseeded_positive_tracers: 0, pls_negative_undercovered_cells: 0,
      pls_correction_volume_change_m3: -1e-9, pls_correction_area_change_m2: -2e-6, pls_correction_surface_energy_change_j: -1e-7 } };
  const view = liquidInterfaceInfo(summary);
  assert.equal(view.persistent, true); assert.equal(view.particleCorrected, true);
  assert.equal(view.interfaceVolumeDrift, .005);
  assert.deepEqual(view.correction, { negativeEscaped: 2, positiveEscaped: 3, correctedNodes: 7, positiveTracers: 20,
    reseededPositive: 0, negativeUndercovered: 0, volumeChange: -1e-9, areaChange: -2e-6, energyChange: -1e-7 });
  for (const patch of [{ interface_rebuilt_from_markers: true }, { interface_particle_correction: undefined },
    { interface_correction_changes_zero_set: false }, { interface_correction_changes_zero_set: undefined }]) {
    const invalid = liquidInterfaceInfo({ ...summary, diagnostics: { ...summary.diagnostics, ...patch } });
    assert.equal(invalid.particleCorrected, false); assert.equal(invalid.correction, null);
  }
  const absent = liquidInterfaceInfo({ ...summary, diagnostics: { ...summary.diagnostics,
    pls_negative_escaped: undefined, pls_positive_escaped: -1, pls_corrected_grid_nodes: .5, pls_correction_volume_change_m3: NaN } });
  assert.equal(absent.correction.negativeEscaped, null); assert.equal(absent.correction.positiveEscaped, null);
  assert.equal(absent.correction.correctedNodes, null); assert.equal(absent.correction.volumeChange, null);
  const legacy = liquidInterfaceInfo({ ...summary, diagnostics: { interface_reconstruction: 'advected_level_set',
    interface_rebuilt_from_markers: false, relative_interface_volume_error: .004 } });
  assert.equal(legacy.persistent, true); assert.equal(legacy.particleCorrected, false); assert.equal(legacy.correction, null);
  assert.equal(liquidInterfaceInfo({ ...summary, config: { ...summary.config, surface_tension_n_m: 0 } }).correction, null);
});

test('a reused preset ID cannot relabel or reset legacy PIC/FLIP as pure APIC', () => {
  const legacy = { module: 'liquid', preset_id: 'gravity-maze-flip', solver_backend: 'cuda_mac_flip', config: { module: 'liquid_flip', flip_ratio: .95 } };
  const current = { id: legacy.preset_id, module: 'liquid', solver_backend: 'cuda_mac_apic', config: { module: 'liquid_flip', markers_per_axis: 3, flip_ratio: 0 } };
  assert.equal(solverInfo(legacy).apic, false); assert.match(solverInfo(legacy).label, /PIC\/FLIP/);
  assert.equal(solverInfo(current).apic, true); assert.match(solverInfo(current).label, /MAC APIC/);
  assert.equal(presetForSession({ presets: [current] }, legacy), undefined);
  assert.equal(presetForSession({ presets: [current] }, { ...current, preset_id: current.id }), current);
  assert.equal(matchesLibrary(legacy, 'liquid', 'cuda_mac_apic'), false);
  assert.equal(solverInfo({ ...legacy, solver_backend: undefined, config: { module: 'liquid_flip', flip_ratio: 0 } }).apic, false, 'Zero PIC/FLIP blend alone cannot identify APIC');
});

test('received field cadence counts unique sequences in wall time and decays to idle without changing physics', () => {
  let now = 0; const tracker = createFieldRate(() => now), frame = { sequence: 1n, time: .003 };
  tracker.accept(frame); tracker.accept(frame); assert.equal(tracker.rate(), .5);
  now = 1000; tracker.accept({ sequence: 2n, time: .003 }); assert.equal(tracker.rate(), 1);
  now = 2000; assert.equal(tracker.rate(), .5);
  now = 3000; assert.equal(tracker.rate(), 0); assert.equal(frame.time, .003);
  tracker.reset(); tracker.accept({ sequence: 1n, time: 0 }); assert.equal(tracker.rate(), .5);
  const draws = createDrawRate(() => now); draws.accept(10); assert.equal(draws.rate(), 5);
  now += 500; draws.accept(30); assert.equal(draws.rate(), 20);
  now += 2000; assert.equal(draws.rate(), 0, 'A paused renderer cannot advertise stale continuous FPS');
});

test('3D camera and supplied obstacle meshes remain finite and retain physical bounds', () => {
  const bounds = domainBounds([2, 1, 0.5]); assert.equal(boxLines(bounds).length, 396);
  assert.throws(() => domainBounds([0, 1, 1]), /domain/);
  for (const aspect of [0.5, 1, 2]) assert([...cameraMatrices(createCamera([2, 1, 0.5]), aspect).viewProjection].every(Number.isFinite));
  for (const shape of [{ kind: 'sphere', center: [1, 2, 3], radius: 0.1 }, { kind: 'box', center: [0, 0, 0], size: [1, 2, 3] }, { kind: 'foil', center: [0, 0, 0], chord: 1, span: 0.5, angle_deg: 15 }]) {
    const mesh = obstacleMesh(shape); assert(mesh.length > 0); assert([...mesh].every(Number.isFinite)); assert.equal(mesh.length % 18, 0);
  }
});

test('lab API cannot issue Galaxy lifecycle mutations and passes supported payloads to dedicated routes', async () => {
  const calls = [];
  const api = createApi(async (path, options) => { calls.push({ path, options }); return { ok: true, status: 200, json: async () => ({ id: 'lab' }) }; });
  await api.create({ preset_id: 'drop-impact', preview_budget: 32768 }); await api.control('lab', 'step', { steps: 1 });
  assert(calls.every(call => call.path.startsWith('/api/lab/'))); assert.equal(calls[1].path, '/api/lab/sessions/lab/step');
  assert.deepEqual(JSON.parse(calls[1].options.body), { steps: 1 });
  assert.throws(() => api.control('lab', 'snapshot'), /Unsupported/);
});

test('obsolete laboratory polls and control replies cannot replace a newer attachment', async () => {
  let resolvePoll, resolveControl;
  const summaries = [], coordinator = createSessionCoordinator({ api: {
    summary: () => new Promise(resolve => { resolvePoll = resolve; }),
    control: () => new Promise(resolve => { resolveControl = resolve; }),
  }, onSummary: summary => summaries.push(summary) });
  coordinator.attach({ id: 'old' }); const pendingPoll = coordinator.poll(), pendingControl = coordinator.control('play');
  assert.equal(await coordinator.poll(), null, 'poll requests must not overlap');
  coordinator.attach({ id: 'new' }); resolvePoll({ id: 'old', state: 'running' }); resolveControl({ id: 'old', state: 'paused' });
  await Promise.all([pendingPoll, pendingControl]); assert.equal(coordinator.active.id, 'new'); assert.deepEqual(summaries.map(summary => summary.id), ['old', 'new']);
  coordinator.clear(); assert.equal(coordinator.active, null);
});

test('a poll started before a same-session control cannot roll that control state back', async () => {
  let resolvePoll;
  const coordinator = createSessionCoordinator({ api: {
    summary: () => new Promise(resolve => { resolvePoll = resolve; }),
    control: async () => ({ id: 'same', state: 'running' }),
  } });
  coordinator.attach({ id: 'same', state: 'paused' }); const pending = coordinator.poll();
  await coordinator.control('play'); resolvePoll({ id: 'same', state: 'paused' }); await pending;
  assert.equal(coordinator.active.state, 'running');
});
