import { createApi, createSessionCoordinator } from './api.mjs';
import { createFrameStream } from './protocol.mjs';
import { createRenderer } from './renderer.mjs';
import { sceneFromSummary, addDerivedRanges, diagnosticsView, solverInfo, liquidInterfaceInfo, presetForSession, libraryPresets, matchesLibrary, createFieldRate, createDrawRate, scientificNumber as number } from './model.mjs';
import { createStudioNavigation, labModuleFromUrl } from '../studio-nav.mjs';

const node = id => document.getElementById(id);
const api = createApi();
let catalog = null, libraryMode = labModuleFromUrl(location.href), selectedPreset = null, busy = false, stream = null, streamedSession = null;
let renderer = null, renderScene = null, lastFrame = null, disposed = false, pollTimer = null;
let materialTouched = false;
let librarySolver = 'cuda_mac_apic', solverChoiceTouched = false;
const fieldRate = createFieldRate();
const drawRate = createDrawRate();
const status = message => { node('status').textContent = message; };
const error = value => status(value.message ?? String(value));
const warningStatus = 'Scientific warnings prevent Play and Step. Review the warnings, choose a revised physics configuration, then Reset.';
try {
  renderer = createRenderer(node('field-canvas'), {
    onStatus: message => { node('render-status').textContent = message; },
    onError: error,
    onLiquidClick: (impulse, pull) => {
      const active = coordinator.active;
      if (busy || !active || active.id !== streamedSession || active.module !== 'liquid' || !['paused', 'running'].includes(active.state)) return;
      if (diagnosticsView(active).warnings.length) { status(warningStatus); return; }
      if (!impulse) { status('Click directly on the liquid to poke or pull it.'); return; }
      control('impulse', impulse, pull ? 'Pull' : 'Poke').catch(error);
    },
    onFramePresented: revealPresentedFrame,
    onCapabilities: capabilities => {
      const option = [...node('liquid-style').options].find(item => item.value === 'surface');
      option.disabled = !capabilities.surface;
      if (!capabilities.surface) { node('liquid-style').value = 'particles'; node('surface-notice').textContent = 'Floating-point surface targets unavailable. Shaded particle samples remain available.'; }
    },
    onStats: stats => {
      node('render-stats').textContent = `${stats.count.toLocaleString()} samples${stats.surface ? ' · surface' : ''}${stats.idle ? ' · idle' : stats.fps ? ' · ' + Math.round(stats.fps) + ' draw/s' : ''}`;
      drawRate.accept(stats.draws); node('draw-rate').textContent = number(drawRate.rate(), 'draw/s');
    },
  });
} catch (failure) { node('render-status').textContent = failure.message; error(failure); }

function disconnect() {
  renderer?.setPlaying(false); stream?.dispose(); stream = null; streamedSession = null; lastFrame = null;
  fieldRate.reset(); node('field-rate').textContent = '0 fields/s';
}
const coordinator = createSessionCoordinator({ api, onSummary: updateSummary, onDetach: disconnect });

function revealPresentedFrame({ scene }) {
  if (!disposed && scene === renderScene && streamedSession !== null && coordinator.active?.id === streamedSession) {
    node('field-canvas').style.visibility = 'visible';
  }
}

function updateMode(mode, solver = renderScene?.solver) {
  document.body.dataset.mode = mode;
  node('aero-tools').hidden = mode !== 'aero'; node('particle-size-label').hidden = mode !== 'liquid';
  node('liquid-appearance').hidden = mode !== 'liquid';
  node('liquid-input').hidden = mode !== 'liquid';
  node('surface-notice').hidden = mode !== 'liquid';
  node('resolution-label').textContent = mode === 'aero' ? 'Simulated cells' : solver?.projection ? 'Material markers' : 'Fluid particles';
  node('stability-label').textContent = mode === 'aero' ? 'CFL / Mach' : solver?.projection ? 'Pressure residual' : 'Mach / substeps';
  node('extra-label').textContent = mode === 'aero' ? 'Reference Reynolds' : solver?.projection ? 'Marker-CIC volume deviation' : 'Density deviation';
  const densityOption = [...node('color-field').options].find(option => option.value === 'density');
  densityOption.disabled = solver?.densityPrescribed || (mode === 'aero' && !renderScene?.densityConversion);
  densityOption.textContent = mode === 'aero' ? 'Density · LBM derived' : solver?.densityPrescribed ? 'Density · prescribed, not a field' : 'Density · kg/m³';
  if (densityOption.disabled && node('color-field').value === 'density') node('color-field').value = 'pressure';
}

function updateSummary(summary) {
  if (disposed) return;
  const diagnostics = diagnosticsView(summary);
  const solver = diagnostics.solver;
  const preset = presetForSession(catalog, summary);
  const interfaceInfo = liquidInterfaceInfo(summary, preset);
  updateMode(summary.module, solver);
  const requiresReset = diagnostics.warnings.length > 0;
  if (summary.id !== streamedSession) node('field-canvas').style.visibility = 'hidden';
  updateLibraryNotice(summary);
  node('scene-title').textContent = summary.title;
  node('scene-category').textContent = summary.module === 'aero' ? '3D LOW-MACH VISCOUS FLOW / SI UNITS' : '3D FREE-SURFACE LIQUID / SI UNITS';
  node('scene-description').textContent = preset?.description ?? '';
  node('solver-badge').hidden = false; node('solver-badge').textContent = solver.label;
  const validation = preset?.validation_status;
  node('validation-badge').hidden = false;
  node('validation-badge').dataset.validation = validation ?? 'unreported';
  node('validation-badge').textContent = solver.projection ? interfaceInfo.experimental
    ? 'Experimental pressure projection + surface tension · not calibrated milk / water'
    : 'Experimental pressure projection · inspect scene-specific limits'
    : validation === 'reference-tested' ? 'Viscous reference tests · not aerodynamic certification'
    : validation === 'experimental' ? 'Experimental liquid model · not calibrated milk / water' : 'Validation status not reported';
  node('domain-caption').hidden = false;
  node('domain-dimensions').textContent = summary.bounds_m.slice(3).map((value, axis) => number(value - summary.bounds_m[axis])).join(' × ');
  node('session-state').textContent = summary.state.charAt(0).toUpperCase() + summary.state.slice(1);
  node('session-id').textContent = summary.id.slice(0, 8) + (summary.liquid_impulses ? ' · impulses ' + summary.liquid_impulses : '');
  node('time').textContent = number(summary.time_s, 's');
  node('resolution').textContent = Number.isFinite(diagnostics.resolution) ? diagnostics.resolution.toLocaleString() : '—';
  node('dt').textContent = number(diagnostics.dt, 's');
  node('stability').textContent = summary.module === 'aero' ? `${number(diagnostics.cfl)} / ${number(diagnostics.mach)}` : solver.projection ? number(diagnostics.residual) : `${number(diagnostics.mach)} / ${number(diagnostics.substeps)}`;
  node('conservation').textContent = diagnostics.massDrift === null ? '—' : number(diagnostics.massDrift * 100, '%');
  const deviation = solver.projection ? diagnostics.volumeError : diagnostics.densityError;
  node('extra').textContent = summary.module === 'aero' ? number(diagnostics.reynolds) : number(typeof deviation === 'number' ? deviation * 100 : null, '%');
  node('projection-telemetry').hidden = !solver.projection;
  node('divergence-max').textContent = number(diagnostics.divergenceMax, 's⁻¹');
  node('divergence-rms').textContent = number(diagnostics.divergenceRms, 's⁻¹');
  node('pressure-iterations').textContent = number(diagnostics.iterations);
  node('projection-grid').textContent = `${number(summary.diagnostics?.active_cells)} / ${number(summary.diagnostics?.grid_cells)}`;
  node('capillary-telemetry').hidden = summary.module !== 'liquid' || interfaceInfo.sigma === null;
  node('surface-tension').textContent = number(interfaceInfo.sigma, 'N/m');
  node('capillary-dt').textContent = interfaceInfo.sigma === 0 ? 'Not applicable' : number(interfaceInfo.capillaryDt, 's');
  node('surface-energy').textContent = number(interfaceInfo.surfaceEnergy, 'J');
  node('interface-volume-telemetry').hidden = !solver.projection || !interfaceInfo.enabled;
  node('interface-volume-label').textContent = `Level-set volume drift · ${number((summary.config?.volume_warning_fraction ?? .03) * 100, '%')} limit`;
  const volume = summary.diagnostics;
  node('volume-control-note').textContent = volume?.interface_volume_control === 'bounded_level_set_offset'
    ? `Before correction ${number(volume.raw_interface_volume_error * 100, '%')} · net volume adjustment ${number(volume.net_interface_volume_adjustment_m3, 'm³')}`
    : 'Persistent interface · separate from marker-CIC volume';
  node('interface-volume-drift').textContent = number(interfaceInfo.interfaceVolumeDrift === null ? null : interfaceInfo.interfaceVolumeDrift * 100, '%');
  node('interface-volume-drift').title = `Current ${number(interfaceInfo.interfaceVolume, 'm³')} · initial ${number(interfaceInfo.initialInterfaceVolume, 'm³')}`;
  node('interface-correction-telemetry').hidden = !interfaceInfo.particleCorrected;
  node('interface-correction-volume-telemetry').hidden = !interfaceInfo.particleCorrected;
  node('interface-correction-description').hidden = !interfaceInfo.particleCorrected;
  const correction = interfaceInfo.correction;
  node('interface-correction-counts').textContent = correction
    ? `${number(correction.negativeEscaped)}− / ${number(correction.positiveEscaped)}+ · ${number(correction.correctedNodes)} nodes` : '—';
  node('interface-correction-counts').title = correction
    ? `Positive geometric tracers: ${number(correction.positiveTracers)}; reseeded: ${number(correction.reseededPositive)}; negative-undercovered cells: ${number(correction.negativeUndercovered)}. No additional material mass.` : '';
  node('interface-correction-volume').textContent = number(correction?.volumeChange, 'm³');
  node('interface-correction-volume').title = correction
    ? `Correction-only Δarea ${number(correction.areaChange, 'm²')}; Δsurface energy ${number(correction.energyChange, 'J')}. Signed sums across both passes; excludes advection and distance maintenance.` : '';
  node('capillary-status').textContent = interfaceInfo.experimental ? 'Experimental' : interfaceInfo.enabled ? 'Enabled'
    : interfaceInfo.sigma === 0 ? 'Disabled' : 'Capability unreported';
  node('interface-methods').textContent = [interfaceInfo.reconstruction && `Interface: ${interfaceInfo.reconstruction}`,
    interfaceInfo.curvatureMethod && `Curvature: ${interfaceInfo.curvatureMethod}`].filter(Boolean).join(' · ')
    || 'Interface-method diagnostics not reported.';
  node('interface-methods').title = interfaceInfo.curvatureDisagreement
    ? `Centered/root-patch gradient disagreement: ${number(interfaceInfo.curvatureDisagreement.count)} / ${number(interfaceInfo.curvatureDisagreement.total)} interface cells (cosine ≤0.5). Resolution telemetry, not a rejection criterion or proof of resolved curvature; known thin-gap inaccuracies remain. Nonfinite/degenerate geometry and invalid root crossings still reject.` : '';
  node('compute-speed').textContent = number(summary.performance?.simulation_seconds_per_wall_second);
  node('compute-caption').textContent = stateCaption(summary.state);
  node('stability-warning').hidden = diagnostics.warnings.length === 0;
  node('stability-warning').textContent = diagnostics.warnings.join(' ');
  node('model-description').textContent = summary.module === 'aero'
    ? 'D3Q19 two-relaxation-time lattice Boltzmann. Low-Mach, weakly compressible viscous flow. Field slices and velocity glyphs show Eulerian samples, not material trajectories. Obstacles are smooth display meshes of a voxelized boundary.'
    : solver.projection ? `Incompressible MAC-grid pressure projection with ${solver.apic ? 'pure affine particle-in-cell (APIC) material-marker transfer; no PIC/FLIP blend' : 'legacy PIC/FLIP material-marker transfer'}.${summary.projection_method === 'mac_mgpcg' ? ' Multigrid-preconditioned conjugate gradients solve the fine-grid pressure equation.' : ''} Density is prescribed, not a measured compressibility result; Mach is not applicable. ${interfaceInfo.experimental ? `Experimental physical surface tension is enabled in this solver (σ = ${number(interfaceInfo.sigma, 'N/m')}).` : interfaceInfo.sigma === 0 ? 'Surface tension is disabled for this configuration.' : interfaceInfo.capabilityUnreported ? 'A surface-tension coefficient is configured, but this session has not reported the required capillarity capability.' : 'Surface-tension capability is not reported for this configuration.'} No air model or noncoalescing air-film bounce is implied. ${interfaceInfo.enabled ? 'Milk and water show the simulated liquid interface.' : 'The surface is reconstructed from displayed marker depths.'}`
    : `Weakly-compressible SPH with gravity, viscosity${summary.config?.surface_tension_n_m > 0 ? ', capillarity' : ''} and pressure-supported solid boundaries.${summary.config?.surface_tension_n_m === 0 ? ' Surface tension is disabled for this configuration.' : ''} Particle mode shows SPH samples; surface mode filters their displayed depths, not additional simulated geometry or a validated optical model.`;
  node('model-limits').textContent = (summary.limitations ?? []).join(' ') || (summary.module === 'aero'
    ? 'Reference and boundary conditions are scenario-specific. This is not a validated aircraft-performance or high-Reynolds-number turbulence model.'
    : 'Air cushioning, entrained bubbles and noncoalescing droplet rebound are not resolved by this liquid-only model. Splash behavior requires resolution and timestep validation.');
  node('provenance').textContent = `NLM1 v1 · ${solver.backend}${summary.projection_method ? ' · ' + summary.projection_method : ''}${summary.diagnostics?.transfer_scheme ? ' · ' + summary.diagnostics.transfer_scheme : ''}${summary.diagnostics?.advection_scheme ? ' · ' + summary.diagnostics.advection_scheme : ''} · ${summary.preset_id} · ${summary.config?.module ?? summary.module}${catalog?.solver_version ? ' · ' + catalog.solver_version : ''}`;
  const state = summary.state;
  for (const action of ['play', 'pause', 'step', 'reset', 'stop']) node(action).disabled = busy || state === 'initializing' || state === 'stopped' || state === 'failed';
  node('stop').disabled = busy || state === 'stopped';
  const compatiblePreset = selectedPreset && matchesLibrary(summary, selectedPreset.module, solverInfo(selectedPreset).backend);
  node('reset').disabled = busy || state === 'initializing' || !compatiblePreset || !matchesLibrary(summary, libraryMode, librarySolver);
  node('reset').title = !compatiblePreset ? 'No compatible scene exists for this running solver in the current catalog. Open a new scene to change solver.'
    : !matchesLibrary(summary, libraryMode, librarySolver) ? 'Select the active experiment’s module and solver before resetting it.' : 'Reset the displayed experiment using its selected physics resolution.';
  node('play').disabled ||= state === 'running' || requiresReset;
  node('pause').disabled ||= state !== 'running';
  node('step').disabled ||= state !== 'paused' || requiresReset;
  if (state === 'initializing') { status('Initializing numerical state on Spark…'); return; }
  if (state === 'failed' || state === 'stopped') { disconnect(); status(summary.last_error ?? 'Experiment ended. Open a scene to begin again.'); return; }
  if (streamedSession !== summary.id) {
    disconnect(); streamedSession = summary.id;
    if (summary.module === 'liquid' && !materialTouched) node('liquid-material').value = summary.preset_id.startsWith('gravity-maze') ? 'water' : 'milk';
    renderScene = sceneFromSummary(summary); renderer?.setScene(renderScene); updateMode(summary.module); configure();
    if (selectedPreset && matchesLibrary(summary, libraryMode, librarySolver)) selectResolution(selectedPreset, summary.config);
    node('empty-state').hidden = true;
    status(requiresReset ? warningStatus : summary.state === 'running' ? 'Simulation running. Camera and display controls remain independent.' : 'Paused. Play to evolve the field, or step through one physical update.');
    node('surface-notice').textContent = summary.config.module === 'liquid_flip' && summary.config.surface_tension_n_m > 0
      ? 'Milk and water follow the simulated interface. Displayed samples control particle and field-color views.'
      : 'The surface is reconstructed from displayed samples. Thin features can disappear at low sample counts.';
    const id = summary.id;
    const budget = String(summary.preview_budget);
    if (Array.from(node('display-quality').options).some(option => option.value === budget)) node('display-quality').value = budget;
    stream = createFrameStream({ id, surface: summary.config.module === 'liquid_flip' && summary.config.surface_tension_n_m > 0,
      onFrame: frame => {
        if (coordinator.active?.id !== id || frame.module !== summary.module) return;
        addDerivedRanges(frame, renderScene);
        if (renderer?.pushFrame(frame)) { lastFrame = frame; fieldRate.accept(frame); node('field-rate').textContent = number(fieldRate.rate(), 'fields/s'); updateLegend(); }
      },
      onStatus: message => { if (coordinator.active?.id === id) node('connection').textContent = message; },
      onError: failure => { if (coordinator.active?.id === id) error(failure); },
    });
  }
  renderer?.setPlaying(summary.state === 'running');
  if (requiresReset) status(warningStatus);
}

function stateCaption(state) {
  return state === 'running' ? 'Latest CUDA batch · 1 = real-time compute' : 'Last CUDA batch · not current playback speed';
}

function updateLegend() {
  const field = node('color-field').value, range = lastFrame?.ranges[field];
  const materialOnly = renderScene?.mode === 'liquid' && node('liquid-style').value === 'surface' && node('liquid-material').value !== 'field';
  node('field-legend').hidden = !range || materialOnly;
  if (!range) return;
  const units = { speed: ['Speed', 'm/s'], pressure: ['Gauge pressure', 'Pa'], density: [lastFrame.module === 'aero' ? 'LBM-derived density' : 'Density', 'kg/m³'] };
  node('legend-label').textContent = units[field].join(' · ');
  node('legend-min').textContent = number(range[0]); node('legend-max').textContent = number(range[1]);
}
function configure() {
  renderer?.configure({ field: node('color-field').value, domain: node('show-domain').checked, obstacle: node('show-obstacle').checked,
    plane: node('show-plane').checked, flow: node('show-flow').checked, axis: Number(node('slice-axis').value),
    slice: Number(node('slice-position').value), radius: Number(node('particle-size').value),
    surface: node('liquid-style').value === 'surface', material: node('liquid-material').value });
  node('material-label').hidden = node('liquid-style').value !== 'surface';
  const surface = renderScene?.mode === 'liquid' && node('liquid-style').value === 'surface';
  const material = node('liquid-material').value;
  const fieldLabel = { speed: 'Speed · m/s', pressure: 'Pressure · Pa', density: 'Density · kg/m³' }[node('color-field').value];
  node('display-mode').textContent = surface && material !== 'field'
    ? `${material === 'water' ? 'Water-like' : 'Milk-like'} surface shading · choose Color by to inspect a numerical field`
    : `${renderScene?.mode === 'liquid' ? surface ? 'Surface' : 'Particle balls' : 'Field colors'} · ${fieldLabel} · physics unchanged`;
  updateLegend();
}
function colorFieldChanged() {
  if (renderScene?.mode === 'liquid') { materialTouched = true; node('liquid-material').value = 'field'; }
  configure();
}
function selectResolution(preset, currentConfig = null) {
  const select = node('physics-quality'), before = select.value;
  select.replaceChildren();
  const resolutions = preset.resolutions?.length ? preset.resolutions : [{ id: 'balanced', label: 'Preset resolution', config: preset.config }];
  for (const resolution of resolutions) { const option = document.createElement('option'); option.value = resolution.id; option.textContent = resolution.label; select.append(option); }
  if (currentConfig) {
    const match = resolutions.find(({ config }) => Object.keys(config).length === Object.keys(currentConfig).length && Object.keys(config).every(key => JSON.stringify(config[key]) === JSON.stringify(currentConfig[key])));
    if (!match) { const option = document.createElement('option'); option.value = 'current'; option.textContent = 'Current custom configuration'; select.append(option); }
    select.value = match?.id ?? 'current';
  } else select.value = resolutions.some(resolution => resolution.id === before) ? before : resolutions[0].id;
}
function updateLibraryNotice(active = coordinator.active) {
  const other = active && !['stopped', 'failed'].includes(active.state) && !matchesLibrary(active, libraryMode, librarySolver);
  node('module-notice').hidden = !other;
  if (other) node('module-notice').textContent = `Browsing ${libraryMode === 'aero' ? 'Aerodynamics' : librarySolver === 'cuda_mac_apic' ? 'APIC pressure-projection liquids' : 'reference WCSPH liquids'}. The canvas and playback controls still belong to ${active.title} · ${solverInfo(active).label} (${active.state}). Browsing preserves this experiment; opening another scene replaces it.`;
}
function showLibrary(mode) {
  libraryMode = mode;
  node('library-title').textContent = mode === 'aero' ? 'Wind, made visible.' : 'A world in motion.';
  node('scene-list').replaceChildren();
  node('solver-choice').hidden = mode !== 'liquid';
  const projectionAvailable = libraryPresets(catalog, 'liquid', 'cuda_mac_apic').length > 0;
  if (catalog && !projectionAvailable && librarySolver === 'cuda_mac_apic') librarySolver = 'cuda_wcsph';
  node('liquid-solver').value = librarySolver;
  for (const option of node('liquid-solver').options) option.disabled = !libraryPresets(catalog, 'liquid', option.value).length;
  const presets = libraryPresets(catalog, mode, librarySolver);
  node('solver-scope').textContent = librarySolver === 'cuda_mac_apic'
    ? `Experimental MAC pressure projection with pure APIC affine transfer. ${presets.some(preset => liquidInterfaceInfo(preset).experimental) ? 'This catalog includes drops with physical surface tension; inspect each scene’s coefficient and scientific limits.' : 'Inspect the available scenes for supported forces and boundaries.'} No air model or validated milk optics. Reference WCSPH remains a separate solver.`
    : 'Reference weakly-compressible SPH: milk impact, capillary drops and the original gravity maze. Acoustic substeps can run far slower than real time.';
  for (const preset of presets) {
    const card = document.createElement('button'); card.className = 'scene-card'; card.dataset.preset = preset.id;
    const title = document.createElement('strong'); title.textContent = preset.title;
    const description = document.createElement('small'); description.textContent = preset.description;
    const tag = document.createElement('span'); tag.className = 'scene-tag'; tag.textContent = 'OPEN EXPERIMENT ↗';
    card.append(title, description, tag); card.addEventListener('click', () => openPreset(preset).catch(error)); node('scene-list').append(card);
  }
  if (!presets.length) node('scene-list').textContent = 'No experiments are available for this solver.';
  const preset = presets.find(item => item.id === selectedPreset?.id) ?? presets[0];
  if (preset) selectResolution(preset, coordinator.active?.preset_id === preset.id && matchesLibrary(coordinator.active, preset.module, solverInfo(preset).backend) ? coordinator.active.config : null);
  if (!coordinator.active) updateMode(mode, solverInfo(presets[0]));
  updateLibraryNotice();
  if (coordinator.active) updateSummary(coordinator.active);
}
let chosenPreviewBudget = null;
async function openPreset(preset, reset = false) {
  if (busy || !renderer) return;
  const active = coordinator.active;
  if (active && active.state !== 'stopped' && active.time_s > 0 && !window.confirm(`${reset ? 'Reset this experiment' : 'Open another experiment'}? The current laboratory state will be discarded. Your separate Galaxy session will not be changed.`)) return;
  busy = true;
  try {
    if (active && active.state !== 'stopped') { updateSummary(active); await coordinator.control('stop'); coordinator.clear(); }
    const qualityId = node('physics-quality').value;
    const resolution = preset.resolutions?.find(item => item.id === qualityId);
    status('Creating a new numerical experiment…');
    const config = reset && qualityId === 'current' ? active.config : resolution?.config ?? preset.config;
    const previewBudget = chosenPreviewBudget ?? (config.module === 'liquid_flip' && config.surface_tension_n_m > 0 ? 32768 : 131072);
    const summary = await api.create({ preset_id: preset.id, config, preview_budget: previewBudget });
    selectedPreset = preset; selectResolution(preset);
    busy = false; coordinator.attach(summary);
    for (const card of document.querySelectorAll('[data-preset]')) card.classList.toggle('active', card.dataset.preset === preset.id);
  } finally { busy = false; if (coordinator.active) updateSummary(coordinator.active); }
}
async function control(action, body, impulseLabel) {
  if (busy || !coordinator.active) return;
  if (['play', 'step'].includes(action) && diagnosticsView(coordinator.active).warnings.length > 0) { status(warningStatus); return; }
  if (action === 'stop' && coordinator.active.time_s > 0 && !window.confirm('End this unsaved laboratory experiment? Your separate Galaxy session will not be changed.')) return;
  busy = true; updateSummary(coordinator.active);
  try {
    const summary = await coordinator.control(action, body);
    if (summary?.id === coordinator.active?.id && action === 'impulse') {
      status(summary.diagnostics.warnings.length ? warningStatus : impulseLabel + ' applied. ' + (summary.state === 'paused' ? 'Advanced one step and paused.' : 'Simulation running.'));
    } else if (summary?.id === coordinator.active?.id && action !== 'stop') status(action === 'preview'
      ? 'Display sample updated without changing the physical state.'
      : summary.state === 'running' ? 'Simulation running. Camera and display controls remain independent.' : 'Paused. Play to evolve the field, or step through one physical update.');
  }
  finally { busy = false; if (coordinator.active) updateSummary(coordinator.active); }
}

const navigation = createStudioNavigation({ onModule: showLibrary });
node('liquid-solver').addEventListener('change', () => { solverChoiceTouched = true; librarySolver = node('liquid-solver').value; showLibrary(libraryMode); });
for (const button of document.querySelectorAll('[data-camera]')) button.addEventListener('click', () => {
  renderer?.setCamera(button.dataset.camera);
  for (const item of document.querySelectorAll('[data-camera]')) item.classList.toggle('active', item === button);
});
for (const id of ['show-domain', 'show-obstacle', 'show-plane', 'show-flow', 'slice-axis', 'slice-position', 'particle-size', 'liquid-style']) node(id).addEventListener('input', configure);
node('liquid-material').addEventListener('input', () => { materialTouched = true; configure(); });
node('color-field').addEventListener('input', colorFieldChanged);
node('display-quality').addEventListener('change', () => {
  chosenPreviewBudget = Number(node('display-quality').value);
  control('preview', { budget: chosenPreviewBudget }).catch(error);
});
for (const action of ['play', 'pause', 'step', 'stop']) node(action).addEventListener('click', () => control(action, action === 'step' ? { steps: 1 } : {}).catch(error));
node('reset').addEventListener('click', () => { if (selectedPreset) openPreset(selectedPreset, true).catch(error); });
node('capture').addEventListener('click', async () => {
  if (node('capture').disabled) return;
  node('capture').disabled = true;
  try {
    const blob = await renderer?.capture(); if (!blob) throw new Error('Image capture is unavailable while graphics are suspended.');
    const url = URL.createObjectURL(blob), anchor = document.createElement('a'); anchor.href = url;
    anchor.download = `field-${coordinator.active?.preset_id ?? libraryMode}-${(lastFrame?.time ?? 0).toFixed(4)}s.png`;
    anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 30000); status('PNG image saved.');
  } catch (failure) { error(failure); }
  finally { node('capture').disabled = false; }
});
document.addEventListener('keydown', event => {
  if (event.code !== 'Space' || ['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(event.target.tagName) || !coordinator.active) return;
  event.preventDefault(); control(coordinator.active.state === 'running' ? 'pause' : 'play').catch(error);
});
node('access-form').addEventListener('submit', async event => {
  event.preventDefault(); const token = node('access-token').value; node('access-token').value = '';
  try { await api.authenticate(token); node('access-dialog').close(); node('access-error').textContent = ''; await boot(); }
  catch (failure) { node('access-error').textContent = failure.message; }
});
async function poll() {
  if (disposed) return;
  if (!document.hidden) {
    try { await coordinator.poll(); } catch (failure) { error(failure); }
    node('freshness').textContent = lastFrame ? `${Math.max(0, (performance.now() - lastFrame.receivedAt) / 1000).toFixed(1)} s since latest field · ${number(lastFrame.stepSeconds, 'CUDA s/base step')}` : 'No frame received.';
    node('field-rate').textContent = number(fieldRate.rate(), 'fields/s');
    node('draw-rate').textContent = number(drawRate.rate(), 'draw/s');
  }
  if (!disposed) pollTimer = setTimeout(poll, 1000);
}
async function boot() {
  try {
    catalog = await api.catalog();
    if (catalog.version !== 1 || !Array.isArray(catalog.presets)) throw new Error('Unsupported laboratory API version');
    showLibrary(libraryMode); node('connection').textContent = 'Spark available';
    const sessions = await api.sessions(); const session = sessions.find(item => !['stopped', 'failed'].includes(item.state));
    if (session) {
      selectedPreset = presetForSession(catalog, session);
      if (session.module === 'liquid' && !solverChoiceTouched && selectedPreset) librarySolver = solverInfo(session).backend;
      coordinator.attach(session); showLibrary(libraryMode);
    }
    if (pollTimer === null) pollTimer = setTimeout(poll, 1000);
  } catch (failure) {
    if (failure.status === 401) node('access-dialog').showModal();
    else { node('connection').textContent = 'Studio unavailable'; error(failure); }
  }
}
window.addEventListener('pagehide', () => { disposed = true; navigation.dispose(); if (pollTimer !== null) clearTimeout(pollTimer); coordinator.clear(); renderer?.dispose(); }, { once: true });
void boot();
