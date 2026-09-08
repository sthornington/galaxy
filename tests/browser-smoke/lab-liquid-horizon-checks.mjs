// Operational end-to-end gates, not a replacement for quantitative capillary
// reference tests. Numerical limits match scripts/validate-liquids.py.
import { diagnosticsView } from '../../crates/sim-server/static/lab/model.mjs';

export const HORIZONS = Object.freeze({ 'drop-impact': 0.15, 'gravity-maze': 0.5, 'gravity-maze-flip': 0.5,
  'drop-impact-flip': 0.15, 'capillary-drop-flip': 0.15 });
export const HORIZON_BUDGET = 262144;

export function capillaryMethodFailures(summary, uiText) {
  const d = summary.diagnostics ?? {}, failures = [];
  if (d.interface_reconstruction !== 'particle_corrected_advected_level_set' || d.curvature_method !== 'root_projected_hessian'
    || d.interface_rebuilt_from_markers !== false || d.interface_particle_correction !== 'two_sign_escaped_particle_level_set'
    || d.interface_correction_changes_zero_set !== true || d.interface_distance_maintenance !== 'pinned_zero_set_eikonal_tail') {
    failures.push('Expected locally particle-corrected persistent level-set root-projected-Hessian capillarity, not a whole-field rebuild');
  }
  if (d.curvature_estimator_disagreement_cosine !== .5 || d.curvature_estimator_disagreement_is_rejection !== false) {
    failures.push('Expected the declared non-rejecting curvature-estimator disagreement diagnostic at cosine 0.5');
  }
  if (uiText !== undefined && uiText !== 'Interface: particle_corrected_advected_level_set · Curvature: root_projected_hessian') {
    failures.push('Displayed interface methods do not match the known projected-Hessian backend');
  }
  return failures;
}

// This controls only warning-banner evidence, never scientific acceptance.
// Metadata/setup assertions are not numerical warnings. Use the UI's actual
// warning semantics; diagnosticFailures below remains an independent gate.
export function expectsNumericalWarningUi(summary) {
  return Boolean(summary && diagnosticsView(summary).warnings.length > 0);
}

export function samplingContract(preset, summary) {
  const population = summary.diagnostics?.fluid_particles, shown = summary.sample_count;
  if (!Number.isSafeInteger(population) || population <= 0 || !Number.isSafeInteger(shown) || shown <= 0) throw new Error('Missing valid marker population/sample count');
  if (summary.preview_budget !== HORIZON_BUDGET || !Number.isSafeInteger(summary.sampling_generation) || summary.sampling_generation < 0) throw new Error('Horizon requires its fixed preview budget and valid sampling generation');
  const sampled = shown < population;
  // Only the explicitly authorized new large APIC impact uses sampled browser
  // motion. Native acceptance still owns full-population trajectory/contact.
  if (sampled && !(preset === 'drop-impact-flip' && summary.solver_backend === 'cuda_mac_apic')) throw new Error('Full sampling is required for this horizon case');
  if (shown !== Math.min(population, HORIZON_BUDGET)) throw new Error('Preview did not fill the fixed horizon sample budget');
  return { mode: sampled ? 'sampled-operational' : 'full-canonical', full_population: population, shown_count: shown,
    preview_budget: HORIZON_BUDGET, sampling_generation: summary.sampling_generation, sampling_rule: 'floor(k*N/n)',
    identity_basis: sampled ? 'Fixed material order and population; fixed budget/generation preserves selected indices, not a full-population browser check.'
      : 'Every canonical material marker, in unchanged native order.' };
}

export function samplingFailures(summary, contract, frame = null) {
  const failures = [];
  if (summary.diagnostics?.fluid_particles !== contract.full_population) failures.push('Canonical fluid population changed');
  if (summary.sample_count !== contract.shown_count) failures.push('Selected marker count changed');
  if (summary.preview_budget !== contract.preview_budget || summary.sampling_generation !== contract.sampling_generation) failures.push('Fixed sampling budget/generation changed');
  if (frame && (frame.count !== contract.shown_count || frame.sampling_generation !== contract.sampling_generation)) failures.push('Stream sample count/generation changed');
  return failures;
}

export function liquidScenario(preset) {
  if (['drop-impact', 'drop-impact-flip'].includes(preset)) return 'impact';
  if (['gravity-maze', 'gravity-maze-flip'].includes(preset)) return 'maze';
  if (preset === 'capillary-drop-flip') return 'static-capillary';
  throw new Error(`Unsupported liquid horizon preset ${preset}`);
}

// Assert actual session identity, not just a matching card title. The exact
// configured coefficient must survive catalog -> create -> native diagnostics.
export function presetFailures(summary, preset) {
  if (!preset.id.endsWith('-flip')) return [];
  const failures = [];
  if (summary.preset_id !== preset.id) failures.push('Attached preset identity changed');
  if (summary.solver_backend !== 'cuda_mac_apic' || summary.config?.module !== 'liquid_flip') failures.push('Expected the actual CUDA MAC APIC backend');
  if (summary.projection_method !== 'mac_mgpcg') failures.push('Expected MAC MG-PCG pressure projection');
  if (summary.config?.markers_per_axis !== 3 || summary.config?.flip_ratio !== 0) failures.push('Expected pure APIC with three markers per grid axis');
  if (['drop-impact-flip', 'capillary-drop-flip'].includes(preset.id)) {
    const sigma = preset.config?.surface_tension_n_m;
    if (!(Number.isFinite(sigma) && sigma > 0) || summary.config?.surface_tension_n_m !== sigma) failures.push('Capillary preset must preserve its positive catalog surface tension');
    if (!Array.isArray(preset.capabilities) || !preset.capabilities.includes('experimental_capillarity')) failures.push('Catalog is missing experimental capillarity capability');
  }
  return failures;
}

function capillaryFailures(summary) {
  const failures = [], d = summary.diagnostics ?? {}, sigma = summary.config.surface_tension_n_m;
  if (!Array.isArray(summary.capabilities) || !summary.capabilities.includes('experimental_capillarity')) failures.push('Session is missing experimental capillarity capability');
  if (!Number.isFinite(sigma) || d.surface_tension_n_m !== sigma) failures.push('Native surface tension does not match the configuration');
  if (d.native_diagnostics_abi_version !== 4) failures.push('Particle-corrected capillarity requires native diagnostics ABI4 (config remains ABI2)');
  failures.push(...capillaryMethodFailures(summary));
  for (const key of ['pls_negative_escaped', 'pls_positive_escaped', 'pls_corrected_grid_nodes', 'pls_positive_tracers',
    'pls_reseeded_positive_tracers', 'pls_negative_undercovered_cells', 'curvature_estimator_disagreement_cells']) {
    if (!Number.isSafeInteger(d[key]) || d[key] < 0) failures.push(`Invalid or missing accepted correction count ${key}`);
  }
  if (d.curvature_estimator_disagreement_cells > d.interface_cells) failures.push('Curvature-estimator disagreement count exceeds interface cells');
  for (const key of ['pls_correction_volume_change_m3', 'pls_correction_area_change_m2', 'pls_correction_surface_energy_change_j']) {
    if (!Number.isFinite(d[key])) failures.push(`Invalid or missing signed correction diagnostic ${key}`);
  }
  const correctionEnergy = sigma * d.pls_correction_area_change_m2;
  if (Number.isFinite(correctionEnergy) && Number.isFinite(d.pls_correction_surface_energy_change_j)
    && Math.abs(correctionEnergy - d.pls_correction_surface_energy_change_j) > 8 * Number.EPSILON
      * Math.max(Math.abs(correctionEnergy), Math.abs(d.pls_correction_surface_energy_change_j),
        Math.abs(d.surface_energy_j), Math.abs(d.initial_surface_energy_j), Number.MIN_VALUE)) {
    failures.push('Correction-only surface-energy change is inconsistent with sigma times area change');
  }
  for (const key of ['interface_volume_m3', 'initial_interface_volume_m3']) {
    if (!(Number.isFinite(d[key]) && d[key] > 0)) failures.push(`Invalid or missing persistent interface volume ${key}`);
  }
  if (!Number.isFinite(d.relative_interface_volume_error) || Math.abs(d.relative_interface_volume_error) > .03) failures.push('Persistent interface volume drift exceeds 3% or is unavailable');
  const interfaceDrift = (d.interface_volume_m3 - d.initial_interface_volume_m3) / d.initial_interface_volume_m3;
  if (!Number.isFinite(interfaceDrift) || (Number.isFinite(d.relative_interface_volume_error)
    && Math.abs(interfaceDrift - d.relative_interface_volume_error) > 8 * Number.EPSILON * Math.max(1, Math.abs(interfaceDrift)))) failures.push('Reported interface-volume drift is inconsistent with current/initial interface volumes');
  if (!(Number.isFinite(d.capillary_dt_s) && d.capillary_dt_s > 0)) failures.push('Invalid or missing capillary time-step limit');
  for (const key of ['surface_area_m2', 'surface_energy_j', 'initial_surface_energy_j', 'max_abs_curvature_m_inv']) {
    if (!Number.isFinite(d[key]) || d[key] < 0) failures.push(`Invalid or missing capillary diagnostic ${key}`);
  }
  for (const key of ['interface_cells', 'curvature_fallback_cells']) {
    if (!Number.isSafeInteger(d[key]) || d[key] < 0) failures.push(`Invalid or missing capillary count ${key}`);
  }
  if (d.curvature_fallback_cells > d.interface_cells || d.interface_cells > d.grid_cells) failures.push('Capillary interface counts exceed their containing grid');
  const energy = sigma * d.surface_area_m2;
  if (Number.isFinite(energy) && Number.isFinite(d.surface_energy_j)
    && Math.abs(energy - d.surface_energy_j) > 8 * Number.EPSILON * Math.max(Math.abs(energy), Math.abs(d.surface_energy_j), Number.MIN_VALUE)) failures.push('Reported surface energy is inconsistent with sigma times area');
  // This is a units/metadata consistency check, not a new energy-conservation
  // tolerance. All native warning bits (including energy flag 32768) stay fatal.
  return failures;
}

export function diagnosticFailures(summary) {
  const d = summary.diagnostics ?? {}, failures = [];
  if (['failed', 'stopped'].includes(summary.state)) failures.push(`Session ${summary.state}`);
  if (summary.last_error) failures.push(summary.last_error);
  failures.push(...(d.warnings ?? []));
  for (const key of ['status_flags', 'timestep_cap_hits', 'wall_violations']) {
    if (!Number.isFinite(d[key]) || d[key] !== 0) failures.push(`${key} must be zero, got ${d[key]}`);
  }
  const projection = ['cuda_mac_apic', 'cuda_mac_flip'].includes(summary.solver_backend) || summary.config?.module === 'liquid_flip';
  const limits = projection ? [['mass_relative_error', 1e-12], ['pressure_relative_residual', summary.config?.pressure_tolerance],
    ['relative_volume_error', summary.config?.volume_warning_fraction]]
    : [['mass_relative_error', 1e-12], ['max_relative_density_error', 0.02], ['max_mach', 0.1]];
  for (const [key, limit] of limits) {
    if (!Number.isFinite(limit) || !Number.isFinite(d[key]) || Math.abs(d[key]) > limit) failures.push(`${key} exceeds ${limit} or is unavailable`);
  }
  if (projection) {
    if (d.density_is_prescribed !== true || d.mach_applicable !== false) failures.push('Projection applicability metadata is missing or incorrect');
    for (const key of ['max_divergence_s_inv', 'rms_divergence_s_inv', 'max_dimensionless_divergence', 'pressure_iterations',
      'active_cells', 'grid_cells', 'deposited_volume_m3', 'reconstructed_volume_m3']) {
      if (!Number.isFinite(d[key]) || d[key] < 0) failures.push(`Invalid or missing projection diagnostic ${key}`);
    }
    if (d.pressure_relative_residual < 0) failures.push('Negative pressure residual');
    if (d.max_dimensionless_divergence > 1e-4) failures.push('Last-projection dimensionless divergence exceeds 0.0001');
    if (summary.config?.surface_tension_n_m > 0) failures.push(...capillaryFailures(summary));
  }
  for (const key of ['time_s', 'completed_steps']) if (!Number.isFinite(summary[key]) || summary[key] < 0) failures.push(`Invalid ${key}`);
  return [...new Set(failures)];
}

export function nextBatch(secondsPerStep, remaining, batchesCompleted) {
  const startupCap = batchesCompleted < 3 ? 2 ** batchesCompleted : 8;
  const measuredCap = secondsPerStep > 0 ? Math.max(1, Math.floor(1.5 / secondsPerStep)) : 1;
  return Math.min(remaining, startupCap, measuredCap, 8);
}

export function lastBaffleHeight(geometry) {
  const heights = geometry.filter(shape => shape.role === 'baffle' && shape.kind === 'box')
    .map(shape => shape.center[1] - shape.size[1] * 0.5);
  if (heights.length !== 4 || heights.some(height => !Number.isFinite(height))) throw new Error('Expected four actual snapped baffle boxes');
  return Math.min(...heights);
}

export function motionFailures(preset, config, frame) {
  const failures = [], scenario = liquidScenario(preset);
  if (scenario === 'static-capillary') {
    // An equilibrium drop need not move. This records a finite tagged initial
    // sphere through the full horizon; Laplace/oscillation accuracy is a
    // separate native reference gate, not manufactured browser motion.
    if (!(frame?.count > 0) || !(frame?.dropCount > 0)
      || !Number.isFinite(frame?.initialDropMeanY) || !Number.isFinite(frame?.dropMeanY)
      || !Number.isFinite(frame?.maxDisplacementM) || frame.maxDisplacementM < 0) failures.push('Static capillary drop was not observed with finite tagged markers');
    return failures;
  }
  if (!(frame?.maxDisplacementM >= config.spacing_m)) failures.push('No resolved particle motion was observed');
  if (scenario === 'impact') {
    if (!(frame?.dropCount > 0) || !(frame.initialDropMeanY - frame.dropMeanY >= config.droplet_radius_m)) failures.push('Tagged initial droplet centroid did not descend by one radius');
    if (!(frame?.peakDropAtPool > 0)) failures.push('No tagged droplet sample reached the initial pool-height band');
  } else if (!(frame?.belowLastBaffle / frame?.count >= 0.01)) failures.push('Less than 1% of liquid passed below the final baffle inside the resolved tank');
  return failures;
}
