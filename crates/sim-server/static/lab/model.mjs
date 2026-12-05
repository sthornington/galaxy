export function solverInfo(summary) {
  const apic = summary?.solver_backend === 'cuda_mac_apic';
  const projection = apic || summary?.solver_backend === 'cuda_mac_flip' || summary?.config?.module === 'liquid_flip';
  const aero = summary?.module === 'aero';
  return { projection, apic, backend: summary?.solver_backend ?? (aero ? 'cuda_trt_lbm' : projection ? 'cuda_mac_flip' : 'cuda_wcsph'),
    label: summary?.solver_label ?? (aero ? 'D3Q19 TRT lattice Boltzmann' : apic ? 'Incompressible MAC APIC' : projection ? 'Incompressible MAC PIC/FLIP' : 'Weakly compressible SPH'),
    densityPrescribed: projection || summary?.diagnostics?.density_is_prescribed === true };
}

export function liquidInterfaceInfo(summary, preset = null) {
  const solver = solverInfo(summary), d = summary?.diagnostics ?? {}, value = summary?.config?.surface_tension_n_m;
  // An attached session's explicit capability list wins over a newer catalog.
  const capabilities = Array.isArray(summary?.capabilities) ? summary.capabilities : Array.isArray(preset?.capabilities) ? preset.capabilities : [];
  const sigma = typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null;
  const experimental = solver.projection && capabilities.includes('experimental_capillarity');
  const enabled = sigma > 0 && (!solver.projection || experimental);
  const positive = value => typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null;
  const finite = value => typeof value === 'number' && Number.isFinite(value) ? value : null;
  const count = value => Number.isSafeInteger(value) && value >= 0 ? value : null;
  const method = value => typeof value === 'string' && value.trim() ? value : null;
  const particleCorrected = solver.projection && enabled && d.interface_reconstruction === 'particle_corrected_advected_level_set'
    && d.interface_particle_correction === 'two_sign_escaped_particle_level_set' && d.interface_correction_changes_zero_set === true
    && d.interface_rebuilt_from_markers === false;
  const persistent = solver.projection && enabled && d.interface_rebuilt_from_markers === false
    && (d.interface_reconstruction === 'advected_level_set' || particleCorrected);
  return { sigma, enabled, experimental: enabled && experimental, capabilityUnreported: solver.projection && sigma > 0 && !experimental,
    capillaryDt: enabled ? positive(d.capillary_dt_s) : null,
    surfaceEnergy: enabled && typeof d.surface_energy_j === 'number' && Number.isFinite(d.surface_energy_j) && d.surface_energy_j >= 0 ? d.surface_energy_j : null,
    persistent, interfaceVolumeDrift: persistent ? finite(d.relative_interface_volume_error) : null,
    interfaceVolume: persistent ? positive(d.interface_volume_m3) : null,
    initialInterfaceVolume: persistent ? positive(d.initial_interface_volume_m3) : null,
    reconstruction: method(d.interface_reconstruction), curvatureMethod: method(d.curvature_method), particleCorrected,
    curvatureDisagreement: solver.projection && enabled && d.curvature_estimator_disagreement_cosine === .5
      && d.curvature_estimator_disagreement_is_rejection === false
      && count(d.curvature_estimator_disagreement_cells) !== null && count(d.interface_cells) !== null
      && d.curvature_estimator_disagreement_cells <= d.interface_cells
      ? { count: d.curvature_estimator_disagreement_cells, total: d.interface_cells, cosine: .5 } : null,
    correction: particleCorrected ? { negativeEscaped: count(d.pls_negative_escaped), positiveEscaped: count(d.pls_positive_escaped),
      correctedNodes: count(d.pls_corrected_grid_nodes), positiveTracers: count(d.pls_positive_tracers),
      reseededPositive: count(d.pls_reseeded_positive_tracers), negativeUndercovered: count(d.pls_negative_undercovered_cells),
      volumeChange: finite(d.pls_correction_volume_change_m3), areaChange: finite(d.pls_correction_area_change_m2),
      energyChange: finite(d.pls_correction_surface_energy_change_j) } : null };
}

export function presetForSession(catalog, summary) {
  return catalog?.presets.find(preset => preset.id === summary.preset_id && matchesLibrary(summary, preset.module, solverInfo(preset).backend));
}

export function libraryPresets(catalog, mode, backend) {
  return catalog?.presets.filter(preset => preset.module === mode && (mode !== 'liquid' || solverInfo(preset).backend === backend)) ?? [];
}

export function matchesLibrary(summary, mode, backend) {
  return summary?.module === mode && (mode !== 'liquid' || solverInfo(summary).backend === backend);
}

// Count received fields, not RAF callbacks or simulated timesteps. A bounded
// two-second wall-time window naturally returns zero when the stream is idle.
export function createFieldRate(clock = () => performance.now()) {
  let arrivals = [], sequence = null;
  const trim = now => { arrivals = arrivals.filter(time => now - time < 2000); };
  return {
    reset() { arrivals = []; sequence = null; },
    accept(frame) {
      if (sequence !== null && frame.sequence <= sequence) return;
      sequence = frame.sequence; const now = clock(); trim(now); arrivals.push(now);
      if (arrivals.length > 512) arrivals.shift();
    },
    rate() { trim(clock()); return arrivals.length / 2; },
  };
}

// Renderer reports completed draw batches; retain those counts, not its RAF
// interpolation state (a paused camera can still be actively drawing).
export function createDrawRate(clock = () => performance.now()) {
  let batches = [];
  return {
    accept(count) { if (Number.isInteger(count) && count > 0) { batches.push({ at: clock(), count }); if (batches.length > 512) batches.shift(); } },
    rate() { const now = clock(); batches = batches.filter(batch => now - batch.at < 2000); return batches.reduce((sum, batch) => sum + batch.count, 0) / 2; },
  };
}

export function sceneFromSummary(summary) {
  const config = summary.config;
  const bounds = summary.bounds_m;
  const solver = solverInfo(summary);
  const markerSpacing = solver.projection ? config.marker_spacing_m ?? config.spacing_m / config.markers_per_axis : config.spacing_m;
  const scene = { mode: summary.module, solver, domain: { min: bounds.slice(0, 3), max: bounds.slice(3) }, geometry: summary.geometry ?? [],
    particleRadius: markerSpacing > 0 ? markerSpacing * 0.48 : undefined,
    particleCount: summary.module === 'liquid' && Number.isSafeInteger(summary.diagnostics?.fluid_particles) && summary.diagnostics.fluid_particles > 0
      ? summary.diagnostics.fluid_particles : undefined,
    cellSize: config.dx_m,
    capillarySurface: config.module === 'liquid_flip' && config.surface_tension_n_m > 0,
    capillaryImpact: config.module === 'liquid_flip' && config.scenario === 1 && config.surface_tension_n_m > 0,
  };
  if (summary.module === 'aero' && [config.density_kg_m3, config.dx_m, config.dt_s].every(value => Number.isFinite(value) && value > 0)) {
    scene.densityConversion = [config.density_kg_m3, 3 * (config.dt_s / config.dx_m) ** 2];
  }
  return scene;
}

export function surfaceCoverageScale(totalParticles, displayedParticles) {
  if (!Number.isSafeInteger(totalParticles) || !Number.isSafeInteger(displayedParticles)
      || displayedParticles <= 0 || totalParticles < displayedParticles) return 1;
  // Match the mean spacing of the DISPLAYED volume samples. The old 1.5
  // ceiling left the multi-million-marker APIC pool full of holes at a 131k
  // preview budget: its sample-spacing factor is approximately 3, not 1.5.
  // Still cap extreme undersampling; this is display support, never a change
  // to physical marker radii, material volume, or the solver interface.
  return Math.min(4, Math.max(1, Math.cbrt(totalParticles / displayedParticles)));
}

export function addDerivedRanges(frame, scene) {
  if (frame.module === 'aero' && scene.densityConversion) {
    const [base, coefficient] = scene.densityConversion;
    frame.ranges.density = frame.ranges.pressure.map(pressure => base + pressure * coefficient);
  }
  return frame;
}

export function diagnosticsView(summary) {
  const d = summary.diagnostics ?? {}, c = summary.config ?? {};
  const solver = solverInfo(summary);
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  const warnings = [];
  if (Array.isArray(d.warnings)) warnings.push(...d.warnings.filter(item => typeof item === 'string'));
  if (summary.last_error) warnings.push(summary.last_error);
  if (d.unstable) warnings.push('The aerodynamic solver reported instability. Do not interpret this field as a converged solution.');
  const machLimit = summary.module === 'liquid' ? 0.1 : 0.15;
  if (!solver.projection && d.mach_applicable !== false && finite(d.max_mach) && d.max_mach > machLimit) warnings.push(`Mach number exceeds ${machLimit}: this run left the solver's weak-compressibility target.`);
  if ((d.timestep_cap_hits ?? 0) > 0) warnings.push(`${d.timestep_cap_hits} timestep-cap hits. Reduce the physical base step or use a better-resolved stable configuration.`);
  if ((d.wall_violations ?? 0) > 0) warnings.push(`${d.wall_violations} wall violations reported. This state has not passed boundary acceptance.`);
  if ((d.status_flags ?? 0) !== 0 && !(solver.projection && d.status_flags === 4096 && warnings.length)) warnings.push(`Solver diagnostic flags: ${d.status_flags}. Inspect the reported numerical limits.`);
  const densityLimit = summary.module === 'liquid' ? 0.02 : 0.1;
  if (!solver.densityPrescribed && (d.max_relative_density_error ?? 0) > densityLimit) warnings.push(`Density deviation exceeds ${densityLimit * 100}%; this run left the small-compressibility target.`);
  if (solver.projection) {
    const tolerance = d.pressure_tolerance ?? c.pressure_tolerance;
    if (finite(d.pressure_relative_residual) && finite(tolerance) && d.pressure_relative_residual > tolerance) warnings.push('Pressure projection did not meet its configured residual tolerance.');
    const volumeLimit = d.volume_warning_fraction ?? c.volume_warning_fraction ?? .03;
    if (finite(d.relative_volume_error) && finite(volumeLimit) && Math.abs(d.relative_volume_error) > volumeLimit) warnings.push('Marker-CIC volume proxy exceeds the configured drift limit.');
    if (c.surface_tension_n_m > 0 && finite(d.relative_interface_volume_error) && Math.abs(d.relative_interface_volume_error) > volumeLimit) warnings.push(`Persistent capillary-interface volume drift exceeds ${100 * volumeLimit}%, separate from the marker-CIC proxy.`);
    if (finite(d.max_dimensionless_divergence) && d.max_dimensionless_divergence > 1e-4) warnings.push('Last pressure projection exceeds the dimensionless divergence limit (0.0001).');
    if (['pressure_relative_residual', 'max_divergence_s_inv', 'rms_divergence_s_inv', 'max_dimensionless_divergence'].some(key => finite(d[key]) && d[key] < 0)) warnings.push('Invalid negative projection residual or divergence diagnostic.');
  }
  const massDrift = finite(d.mass_relative_error) ? d.mass_relative_error
    : finite(d.initial_mass_kg) && d.initial_mass_kg > 0 && finite(d.mass_kg) ? (d.mass_kg - d.initial_mass_kg) / d.initial_mass_kg : null;
  const cfl = summary.module === 'aero' && finite(d.max_speed_m_s) && c.dx_m > 0 ? d.max_speed_m_s * c.dt_s / c.dx_m : null;
  let reynolds = null;
  if (summary.module === 'aero' && c.kinematic_viscosity_m2_s > 0 && finite(c.reference_velocity_m_s)) {
    const obstacle = summary.geometry?.find(item => item.kind === 'sphere' || item.kind === 'foil');
    const scale = obstacle?.kind === 'sphere' ? 2 * obstacle.radius : obstacle?.kind === 'foil' ? obstacle.chord : summary.bounds_m[4] - summary.bounds_m[1];
    reynolds = c.reference_velocity_m_s * scale / c.kinematic_viscosity_m2_s;
  }
  return { warnings, massDrift, cfl, reynolds, solver, mach: !solver.projection && d.mach_applicable !== false && finite(d.max_mach) ? d.max_mach : null,
    resolution: summary.module === 'aero' ? c.nx * c.ny * c.nz : d.fluid_particles,
    dt: summary.module === 'aero' ? c.dt_s : d.last_dt_s ?? c.base_dt_s,
    densityError: solver.densityPrescribed ? null : d.max_relative_density_error, substeps: d.last_substeps,
    residual: d.pressure_relative_residual, iterations: d.pressure_iterations,
    divergenceMax: d.max_divergence_s_inv, divergenceRms: d.rms_divergence_s_inv,
    volumeError: d.relative_volume_error,
  };
}

export function scientificNumber(value, unit = '') {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  const magnitude = Math.abs(value);
  const formatted = magnitude !== 0 && (magnitude < 0.001 || magnitude >= 100000) ? value.toExponential(2)
    : value.toLocaleString(undefined, { maximumFractionDigits: magnitude < 1 ? 4 : 3 });
  return formatted + (unit ? ' ' + unit : '');
}
