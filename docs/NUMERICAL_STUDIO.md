# FIELD numerical studio

Open the original Galaxy address on port **8080**. The shared studio header
has **Galaxy**, **Aerodynamics**, and **Liquids** tabs. Direct links are `/`,
`/lab/?module=aero`, and `/lab/?module=liquid`; they share one server, origin,
authentication cookie and published port. No second port or proxy is needed.
The Spark owns all physical state and
executes custom CUDA kernels; the browser uses WebGL2 to present bounded SI
samples. Galaxy remains a separate module with its own units, sessions and
restart format.

## Experiments and model boundaries

| Experiment | Physical model | Important boundary |
| --- | --- | --- |
| Flow around a sphere | 3D viscous, low-Mach TRT lattice Boltzmann | Recirculating periodic duct, not an open wind tunnel |
| Finite-span foil | Same solver, voxelized symmetric 12% foil | Low Reynolds number; no validated lift/drag certification |
| Three-dimensional vortex | Periodic Taylor–Green initial field | A viscous-flow reference, not atmospheric turbulence |
| Reference SPH milk-like drop impact | Single Newtonian liquid, gravity and capillarity | Rectangular tank; no resolved gas or air-film rebound |
| Covered gravity maze | Gravity-driven SPH with sample transport, four baffles, surface tension disabled | Solid lid contains liquid; unmodeled gas stays at ambient pressure. Thin sheets, droplets and wetting are not validated |
| Incompressible gravity maze | Quadratic MAC APIC transfer, projected RT0 advection, occupied-cell pressure faces | Constant density and no surface tension; closed water-like maze, not a milk-impact model |
| Incompressible milk-drop impact | MAC APIC with physical capillary pressure and a particle-corrected persistent level set | The balanced 60 mm release passed 1.00 s on GB10. Subgrid films remain unresolved. |
| Incompressible capillary droplet — pending release acceptance | Isolated zero-gravity APIC drop with a particle-corrected persistent interface | Native reference passes are bounded; installed-release acceptance remains separate |
| Reference SPH capillary droplet | Isolated drop without gravity | Static-current and pressure verification matter before splash claims |

### Incompressible APIC solver choice

The source catalog offers **Incompressible MAC APIC** alongside the SPH
reference scenes. The solver chooser filters experiments; changing that
selection does not replace or reinterpret an attached experiment. Opening or
resetting a scene still follows the unsaved-state confirmation rules below.
The preset IDs retain the compatibility suffix `-flip`, and configuration
keeps `module: "liquid_flip"`; the authoritative backend identity is
`cuda_mac_apic`. The compatibility field `flip_ratio` must be exactly zero:
there is no PIC/FLIP velocity blend in this method.

The balanced maze uses the same snapped 53 × 80 × 27 physical grid as the SPH
geometry, at 1.5 mm cell spacing, with three markers per axis (27 per filled
cell). Marker spacing is not an independently refined pressure grid. Quadratic
particle/grid transfer carries a local affine velocity matrix; kinetic energy
includes that subparticle velocity reservoir. Marker advection uses an RT0
field from projected beginning/end grid velocities. Pressure acts at occupied
cell faces, not at a resolved subcell liquid surface. The pressure solver is
multigrid-preconditioned CG (`mac_mgpcg`): exact Galerkin aggregation uses
transpose restriction, omits aggregates that mix physical fluid components,
and retains gauge elimination. Two Chebyshev–Jacobi sweeps on the interval
[0.5, 2] smooth each level before coarse correction and run in reverse order
afterward. The coarse correction has a fixed weight of 1.7. The coarsest solve
uses 64 Jacobi sweeps at weight 2/3.

Midpoint boundaries give integer matrix coefficients that fit exactly in FP32.
The finest level packs its diagonal and six neighbor flags into a 16-bit row.
The two capillary pressure estimates use FP32 storage. Pressure, Krylov vectors,
reductions, and the independently recomputed fine-grid residual use FP64.

Density is prescribed and Mach number is inapplicable. Zero reported density
variation therefore does not certify a compressibility test. Divergence and
pressure residual refer to the last projected grid, not a subsequent marker
re-scatter. Deposited volume is a normalized marker-inventory measure; the
separately clipped CIC reconstruction is a resolution-dependent volume proxy,
not exact geometric free-surface volume. The checks retain a true pressure
residual limit of `1e-5`, `dt * max(divergence) <= 1e-4`, the declared 3% volume
proxy allowance, exact marker inventory, and the closed-system mechanical
energy gate including affine energy. Scientific failures stop progression;
they are not hidden by changing material density or moving markers back into
place.

The maze is a zero-surface-tension, constant-density water-like flow in a closed
solid container. Gas remains at prescribed ambient pressure: no air phase,
contact-angle model, milk rheology or air-film-mediated rebound is resolved.
Transfer-only momentum/angular-momentum checks do not establish conservation
of the entire wall-bounded advected trajectory. Spatial, marker-count and
timestep refinement remain necessary for quantitative drainage claims.
Only Balanced is offered; initialization and a passing source fixture are not
a substitute for final native/API/browser acceptance of the production build.
This source addition alone does not change an already running service.

### Pending incompressible capillary drops

The APIC impact preset starts the bottom of the drop **60 mm above the pool**
inside a 96 mm-tall tank. WCSPH retains 21 mm clearance: a higher-drop control
exceeded its density and Mach limits at impact. Their pool footprints also
differ. Archived lower-drop impact results below used 21 mm clearance and
are not validation of this stronger APIC impact.

The 60 mm release passed [1.00 s of simulated time](../output/validation/drop-continuity-20261203/air.jsonl) on GB10. The older 21 mm trajectories are recorded below. Open **Liquids**, choose **Incompressible MAC APIC**, and select a scene.

- **Incompressible milk-drop impact** (`drop-impact-flip`): a 6 mm-radius drop
  falls into a 60 mm-square pool under gravity and physical surface tension.
  The adopted source configuration is R8/m3: 0.75 mm pressure cells and three
  markers per axis, totaling 3,513,856 material markers. This is a wider pool
  than the retained failed historical scene, not a repaired narrow-pool result.
- **Incompressible capillary droplet** (`capillary-drop-flip`): an isolated drop
  in zero gravity; a stationary drop is not required to manufacture motion.

The impact also offers Fast with a 60 × 96 × 60 grid and 1,482,464 material markers. Choose **Fast · 1 mm cells** in the physics quality selector to run the impact on this coarser grid. The isolated drop offers Balanced. Both default to milk-like display shading. Browsing
does not replace the active run; the existing reference SPH experiments remain
under **Reference WCSPH**. Display material and sample budget do not change
surface tension, the physical clock or solver resolution.

The v19 capillary interface is advected as a persistent level set,
then locally corrected by escaped positive and negative geometric tracers at
their containing cell's eight nodes. It is not rebuilt wholesale from marker
concentration. This correction changes the zero set; the separate pinned
Eikonal distance maintenance preserves zero cuts. Material particle masses and
inventory remain unchanged, and positive tracers add no material mass.
Curvature, area, surface energy and interface volume describe the corrected
field. The UI displays physical `σ` in N/m, the capillary timestep, reported
surface energy and
**level-set volume drift**, separately from **marker-CIC volume deviation**.
The isolated APIC droplet also bounds drift from repeated advection and particle
correction. Its pressure jump uses a three-tap binomial filter along each grid
axis for the curvature derivatives at the unfiltered interface crossing. After
both particle corrections, the solver measures the trial volume. At or above 0.5%
drift and within the configured limit, it offsets the level-set field near the
interface by the signed volume error divided by the measured area, capped at
0.01 grid spacings per substep. It measures the candidate in scratch and accepts
an offset only if the resulting volume lies between the raw and initial volumes.
An overshoot gets one smaller trial. The solver then applies
the energy, pressure, support and volume checks. The telemetry includes the
raw volume error and the net signed volume adjustment. The constraint acts on
the whole drop and cannot establish conservation of individual fragments.
The pool uses the existing impact solver.

The two volume checks independently retain their 3% limits; marker mass alone
cannot establish either one. Correction counts and signed changes describe the
last accepted substep's two correction passes, not total interface drift;
surface-energy change is charged as `σ × area change`. Configuration remains
ABI2; candidate native diagnostics use ABI4 (448 bytes), while the streamed
NLM1 packet remains version 1. The fixed 90-degree wall extension and
Newtonian milk-like coefficients are not calibrated
wetting, dairy rheology, air films or noncoalescing rebound. Milk and water views of capillary APIC sessions raycast the accepted cell-centered level set.
The browser opts into a sequence-matched LSV1 distance volume with one byte per cell,
a zero value at code 128 and 16 codes per grid spacing. Scientific field colors and
the particle view continue to use the canonical sampled markers. Legacy WebSocket
clients receive the original NLM1 packet. The interactive capillary default streams
32,768 markers alongside the full display grid. Live playback queues up to four accepted fields and blends adjacent surface states using the measured arrival cadence. Pausing and taking a capture present an accepted field directly.

The capillary pressure grid includes the negative level-set cells and their marker-occupied surface layer. Detached spray outside this layer carries its deposited APIC velocity and receives gravity. Each resolved pressure boundary still requires a measured surface crossing and curvature. Air-side tracer transport retries from the accepted tracer positions when it needs additional velocity support. In the open rectangular impact tank, a distant tracer triggers a distance transform on the staggered grid. Each newly reached face averages its already-reached neighbors once for both projected time levels. The impact CFL check bounds the time-centered transport velocity using valid face speeds at each endpoint. Wall-flux and nonfinite checks still cover every face.

Current [v19 non-impact tests](../output/validation/capillary-20260907/v19-nonimpact/report.json)
pass all ten cases, including oscillation with **2.762%** frequency error. Its
[15 PLS operator cases](../output/validation/capillary-20260907/v19-pls.jsonl),
[13 additional contracts](../output/validation/capillary-20260907/v19-pls-contract.jsonl),
[two transactional rollback cases](../output/validation/capillary-20260907/v19-rollback.jsonl)
and [14 zero-surface-tension fixtures in three repeats](../output/validation/capillary-20260907/v19-sigma-zero/report.json)
also pass.

The v19 broad R8/m3 impact passes 0.15 s in
[run 1's m3 case](../output/validation/capillary-20260907/v19-broad-bowl-controls/run-1/report.json)
and [run 2](../output/validation/capillary-20260907/v19-broad-bowl-controls/run-2/report.json),
plus a [0.30 s extension](../output/validation/capillary-20260907/v19-broad-bowl-extension/run-1/report.json).
Run 1's separate m2 control fails, so that combined report is still failed
overall. The source preset adopts only the passing R8/m3 geometry. The
[old narrow-pool impact](../output/validation/capillary-20260907/v19-impact/report.json)
still fails at **0.1268316 s**, short of 0.15 s; unresolved subgrid liquid films
and inaccurate thin-gap curvature remain limitations, not accepted physics.

The independent [R6/m3 characterization](../output/validation/capillary-20260907/v19-r6-characterization/run-1/report.json)
**fails**: oscillation-frequency error is **10.186%**, above the unchanged 10%
limit. Geometry, static/half-timestep tests and the 0.30 s broad-pool trajectory
pass, but do not override that failure. **R6 is rejected and is not available as
the default or a faster qualified preset.**
V20 only changes host-side reuse of unchanged geometry; its
[67 kernel instruction streams match v19](../output/validation/capillary-20260907/v20-native/kernel-audit.json),
and [eight exact-byte cache cases](../output/validation/capillary-20260907/v20-cache.jsonl)
plus [two rollback cases](../output/validation/capillary-20260907/v20-rollback.jsonl)
pass. Its [ten non-impact cases](../output/validation/capillary-20260907/v20-nonimpact/report.json)
also pass, with 2.76271% R16 oscillation-frequency error. Its
[three strict R8 references](../output/validation/capillary-20260907/v20-r8-characterization/run-1/report.json)
pass: oscillation-frequency error is 7.81104%, and the maximum static pressure
error across ordinary/half timestep runs is 0.10003%. The
[0.15 s broad-pool trajectory](../output/validation/capillary-20260907/v20-broad-bowl-015/report.json)
passes with 509 substeps. However, its
[0.30 s extension](../output/validation/capillary-20260907/v20-broad-bowl-030/report.json)
**fails at 0.289415806 s**, flag 65536. V19's earlier extension pass is not a
v20 result. Final source qualification and release/browser acceptance remain
unresolved; neither a completed shorter clock nor identical kernel bodies
overrides the failed longer trajectory.
The initial hardware profile is incomplete; no full-run kernel-share claim is
made from it. A separate [audited software trace](../output/validation/capillary-20260907/v19-r6-software-profile-audit.json)
covers a complete R6 run, including pressure-graph nodes. It characterizes a
rejected resolution, not the adopted R8 preset or available performance.

Earlier evidence is retained separately. The
[v16p native suite](../output/validation/capillary-20260907/v16p-full-suite/report.json)
passes all ten non-impact cases: flat-interface and pressure-balance operators,
geometry/refinement, stationary drops, timestep refinement and oscillation.
Its oscillation frequency error is **2.758%**. In that historical suite,
impact first contacts the pool at **0.067 s**, close to the 0.06543 s ballistic
reference. By **0.073 s**, 14,686 of 57,856 tagged drop particles (**25.38%**)
have entered the pool, but the run then halts with unresolved-capillarity flag
**65536** at 0.073 s. That suite remains **failed overall**.

The historical [v18 canonical impact](../output/validation/capillary-20260907/v18-impact/report.json)
also **fails**, at **0.143434309 s** before the required 0.15 s. The separate
[fresh diagnostic](../output/validation/capillary-20260907/v18-impact-diagnostic/run-1/report.json)
fails at 0.131 s and demonstrates a genuine local mismatch between material
markers and the represented interface, not a missed root inside the existing
search bound. This different trajectory is not the canonical failure state.
The [R10/m3 and R12/m2 controls](../output/validation/capillary-20260907/v18-refinement-controls/run-1/report.json)
fail at 0.130925914 s and 0.086647815 s respectively; neither is adopted.
The [v18 zero-surface-tension suite](../output/validation/capillary-20260907/v18-sigma-zero/report.json)
passes all 14 cases in three repeats, and the
[40 original zero-surface-tension kernel bodies](../output/validation/capillary-20260907/v18-native/sigma-zero-kernel-audit.json)
are instruction-identical. These checks do not validate capillarity. An isolated
[v17 static-drop browser run](../output/validation/capillary-20260907/v17-browser-static-rerun/result.json)
passes 0.15 s with all 195,360 markers and successful cleanup, not impact acceptance
or measured Mac rendering performance.

The separate [v14 projected-curvature operator tests](../output/validation/capillary-20260907/v14-projected.jsonl)
also fail the unchanged flat-curvature gate for translated slanted gaps of both
two and four grid cells. Finite curvature and clean scalar volume/energy
measurements do not establish accurate thin-interface geometry. The
[earlier v9b results](../output/validation/capillary-20260907/v9b-full-suite/report.json)
and [v14 suite](../output/validation/capillary-20260907/v14-full-suite/report.json)
remain historical evidence for their methods, not passes transferred to v19.
The [v19 preregistration](../output/validation/capillary-20260907/v19-pls-preregistration/PREREGISTRATION.md)
describes the two-sign particle-level-set correction and its independent
tests. Separately, its predeclared same-root centered/patch-gradient
cosine threshold of 0.5 now counts estimator disagreements rather than rejecting
them: it is a resolution diagnostic, not a mathematical admissibility test or
an accuracy certificate. This changes an algorithmic rejection condition, not
the independent physical acceptance thresholds. Invalid/nonfinite/degenerate
geometry and invalid root crossings still reject. Known thin-gap inaccuracies
remain. See the [method and primary reference](INCOMPRESSIBLE_LIQUIDS.md).
The running service's build revision identifies its installed release.
Longer-horizon qualification is unresolved after v20's extension failure;
immutable-release and end-to-end acceptance are separate from these native records.
Previous SPH passes cannot be transferred
to APIC. See the
[preregistered capillary gates](CAPILLARY_ACCEPTANCE.md) for the independent
physical checks. Do not bypass numerical warnings to obtain a longer animation.

The [airflow methods document](AERODYNAMICS.md) and
[liquid methods document](LIQUIDS.md) specify the actual equations, boundary
conditions, acceptance tests and numerical limitations. A sampled picture is
not proof of convergence. Milk-like material coefficients are an approximation,
not a model of a particular dairy emulsion.
Airflow is labeled **reference-tested** for its documented analytic viscous-flow
checks, not for obstacle force accuracy. Liquid presets are labeled
**experimental** until their surface, wall and impact validation envelope is
established; that label is intentionally visible in the studio. Repaired-source
reference-SPH native tests pass the documented static pressure, unwanted-current,
shape and momentum gates through 0.15 s at both catalog capillary-drop resolutions.
The stock balanced SPH impact also completes 0.15 s without scientific-warning
flags. Its splash shape and rebound are not quantitatively validated.
The earlier tested immutable release `3d4a34ca9fec-dirty-efdb7e64a139` uses scoped
native source `015da7b6…`. Its own covered-maze browser run passes the full
0.5 s horizon with 1,605/9,400 samples inside the bottom bay, no scientific
warnings and successful cleanup. Its historical
[deployment record](../output/validation/liquid-deployment-20260907.json)
describes that artifact's cutover, not the state of a currently attached run.
That SPH maze uses all six exterior liquid walls (`wall_mask=63`),
`c0=80 m/s`, and a non-capillary sample-transport correction. This is a different
problem from the old open-top, `c0=40 m/s` maze that failed near its first baffle;
it does not retroactively validate that fixture. The covered headspace is an
ambient-pressure/vented-gas approximation, not a simulated sealed air volume.
This remains an explicitly zero-surface-tension gravity/inertial baseline,
not a quantitatively complete water model. The
[validation ledger](NUMERICAL_LAB_VALIDATION.md) separates these measured source
candidates from previous-release failures. On the same immutable release,
balanced impact reaches 0.15 s with clean CUDA-to-WebGL rendering, visible
contact and an upward jet. That full harness remains **failed** because its
server received SIGTERM before cleanup; the sender is unknown. A separate
persistent-service impact lifecycle check passes sampling changes, reconnect,
one step, capture and cleanup. Neither proves quantitative splash accuracy.
Prior suites recorded
17/19 and 18/19 results under different arithmetic. They must not be combined
into a current-source all-pass claim. The current maze has its own measured
trajectory, not a pass transferred from another arithmetic variant.

These are slow-motion numerical experiments. Those historical SPH browser checks took
about 299 wall seconds for 0.15 physical seconds of impact and 276 wall seconds
for 0.5 physical seconds of maze flow, including software rendering, API
orchestration and captures. Those durations are not native-only timings or
measurements of the M4 Max display. The reconstructed surfaces remain coarse.

## Controls and ownership

Physics resolution selects a catalog-provided, admission-checked configuration when an
experiment is opened or reset. It changes CUDA work. Display sample budget,
camera, field colors and render resolution do not change the physical state.

Click a visible liquid surface or particle to poke it away from the camera.
Right-click or Control-click to pull it toward you. Drag to orbit, Shift-drag
to pan, and scroll to zoom. Each click applies a smooth local velocity impulse
to material particles and advances one base step. A paused scene stays paused.
Play shows the subsequent waves or droplet motion. The session records the
number of impulses, and the APIC energy check includes their signed work.

Galaxy WebGL and all Aero/Liquid presets use nonblocking GPU completion fences:
only one render is outstanding, and incoming fields replace a single pending
CPU frame until the GPU is ready. Galaxy retains its interpolation history;
paused stationary views stop drawing. This bounds stale graphics work, not CUDA
solver time. WebGPU and Canvas/WASM fallbacks retain their separate paths.

Liquid surfaces prefilter adjacent depth texels before the wider reconstruction
passes to suppress repeating sample-grid bands. Sparse previews receive a
bounded `cbrt(total/shown)` display-radius correction (at most 1.5×); inspection
particles and simulation coordinates are unchanged. The eight reconstruction
passes cost about one third more smoothing reads than the former six-pass
filter, with the same three bounded floating-point targets. Reconstructed
surfaces remain a display approximation, especially at extreme zoom or low
sample budgets; they are not physical volume measurements or resolved optics.

| Liquid experiment | Offered physics resolutions | Why |
| --- | --- | --- |
| Reference SPH milk-like impact | Balanced only | High has no full-horizon proof for this delivery |
| Covered SPH maze | Balanced only | Earlier immutable build passed its 0.5 s browser horizon; High previously failed at 0.303592 s |
| Incompressible MAC APIC maze | Balanced only | Separate experimental method; no refined-grid acceptance is implied |
| Incompressible MAC APIC impact | Balanced R8/m3 and Fast R6/m3 | The 60 mm release passed the fall, impact and waves through 1.00 s on GB10. |
| Incompressible MAC APIC capillary drop | Balanced only | Native isolated-drop passes; final release acceptance remains pending |
| Reference SPH isolated capillary drop | Balanced and High | Both exact catalog cases pass the documented 0.15 s static-drop gates |

The resolution menu follows the selected preset's catalog, not a promise that
every solver supports the same quality choices. A larger display sample budget
does not enable a withdrawn physics resolution. The following near-pair history
concerns reference SPH, not MAC APIC. The balanced SPH failure was
subsequently traced to a removable near-pair density-diffusion singularity
guard, replaced by its analytic limit only for zero-surface-tension cases.
Capillary cases retain their original arithmetic and near-pair guard; this is
not a complete capillary coincidence fix or evidence of general robustness.
The global rewrite and a c0=30 impact experiment failed and were not adopted.
The correction does not cure poor sample spacing; the high failure has not
independently established the same cause. Do not interpret finite prefix values
as a successful continuation or bypass failure guards.

Time is in seconds, length in meters, speed in m/s, density in kg/m³, and gauge
pressure in Pa. The airflow density view is explicitly derived from the LBM
equation of state; pressure bytes are never relabeled directly as density.

For the zero-surface-tension **SPH** branch, displayed sample positions are redistributed
quadrature locations: their rate of motion is physical velocity plus a numerical
transport velocity. The streamed velocity field remains the physical velocity.
Transport is not additional fluid momentum or material-tracer motion; compare
its separate diagnostics before interpreting a trajectory. In the measured
current immutable covered-maze browser run, maximum transport speed at the
final epoch was 1.9163 m/s, versus final maximum physical speed 1.2686 m/s.
Its approximate added acoustic viscosity is `1.8e-4 m²/s`, versus configured
material viscosity `1e-6 m²/s`; drainage rates require resolution and numerical
dissipation studies, not just a visibly completed passage.

The optional liquid surface is a depth-filtered reconstruction of the displayed
particles, not a simulated optical interface. The filter now fills only gaps
bracketed by nearby depths and avoids blending background or unrelated layers
into the surface. This reduces false rims and shading-grid artifacts without
changing particle inspection or simulation state. Sparse samples can still omit
thin features; milk-like white and water-like blue are presentation materials,
not calibrated optics. Screen-space targets remain capped at 1,024 pixels on
their longest axis.

One lab experiment may own the GPU at a time. New experiments start paused.
Opening/resetting/ending an evolved experiment discards its unsaved lab state;
the UI asks before doing so. Lab checkpoints are not implemented: Galaxy's
particle/checkpoint format cannot exactly restart an LBM population field or
this liquid state. PNG capture is a picture, not a checkpoint.

Commands have bounded queues and acknowledgement deadlines. Stop has priority
over queued work, but cannot preempt an already executing native CUDA call.
Numerical failures stop a run with its actual completed clock. Scientific
validity warnings pause it visibly rather than silently clamping state or
resetting time. Runs without a connected viewer pause after three minutes.
Other Galaxy sessions are never stopped by lab controls.

NLM1 streaming keeps one frame in flight per client and only the newest pending
replacement. The default 131,072-record ceiling is approximately 4 MiB per
frame; 30 such frames/s is about 1.0 Gbit/s before transport overhead. The
32,768-record option is about 252 Mbit/s at that rate. The
maximum 262,144-record ceiling is approximately 8 MiB/frame, about 2.0 Gbit/s
at 30 frames/s. Actual packets may be smaller. These are protocol arithmetic,
not measured end-to-end 10GbE throughput. Display interpolation does not
increase simulated seconds per wall second.

## Running the unified studio

Build an immutable release using `./scripts/build-release.sh`. All three
modules are included in that release. Use one supervisor on the existing
port; substitute the printed release directory for `RELEASE_DIRECTORY`:

```bash
env -u SIM_GALAXY_PORT -u SIM_GALAXY_URL -u SIM_SESSION_COOKIE_NAME \
SIM_SERVER_ADDR=0.0.0.0:8080 \
SIM_SNAPSHOT_ROOT=/galaxy/output/snapshots \
python3 scripts/supervise-release.py \
  --release RELEASE_DIRECTORY --state-dir /galaxy/output/service
```

Stop the previous supervisor before replacing its listener. Restarting loses
unsaved in-memory sessions: save a Galaxy checkpoint first unless discarding
that run is intended. Saved checkpoint files survive the server replacement.
The earlier port-8082 sidecar was a temporary deployment to retain an old
unsaved run; it is no longer needed for the unified UI. Do not leave old
sidecar link/cookie environment overrides in the unified launch.

Reload the same `http://SPARK_HOST:8080/` address on the wired Mac. The
container's existing port-8080 mapping works for every module and WebSocket.
Set `SIM_ACCESS_TOKEN` and use a trusted LAN or authenticated TLS proxy as
described in [operations](OPERATIONS.md); the example bind exposes the service
to reachable network peers. The studio does not require a WebGPU secure context.

The supervisor survives terminal loss when detached but not container/host
shutdown. Restarting it does not restore unsaved experiments. Navigation does
not silently stop/reset simulations. Galaxy and lab session limits remain
separate; avoid running heavy experiments in both concurrently when comparing
performance. Aerodynamics and Liquids share one active lab experiment; choosing
a different experiment is an explicit replacement, not a tab-switch side effect.

## Reproduce checks and measurements

Portable configuration/protocol and JavaScript checks:

```bash
cargo test --locked -p sim-core -p sim-lab-core
node --test tests/*.test.mjs
```

CUDA-toolchain builds can also run the CPU FFI-layout, native maze metadata,
fake-backend lifecycle and API/asset checks without launching a CUDA solver:

```bash
cargo test --locked -p sim-lab -p sim-server
```

Reserve an exclusive GPU test window before running ignored tests:

```bash
cargo test --locked -p sim-lab --test gpu -- --ignored --test-threads=1
cargo run --locked --release -p sim-lab --bin lab_bench -- \
  --preset aero-sphere --resolution high --steps 1000 --batch 64 --budget 32768
```

`lab_bench` emits JSON with complete configuration, physical time, diagnostics,
creation/advance/readback/encoding times, packet size and solver throughput.
For characterization it can continue past a scientific warning, unlike the
interactive server. Its `scientific_warning_free` and `first_observed_warning`
fields expose that distinction; the first observed epoch is batch-granular,
not an exact warning-onset time. A completed benchmark with warnings is not a
passed scientific-validity check.
Native analytic/refinement and sanitizer commands are in the methods documents.
The [browser harness](../tests/browser-smoke/LAB.md) separates deterministic
software-WebGL fixtures from actual CUDA-to-browser integration. Software
Chromium tests establish working shaders and behavior, not M4 Max frame-rate
measurements. Run the live harness only against a separately started, empty
test instance; it creates and stops only its own experiments.

## Further physical fidelity

Quantitative splash work requires spatial/timestep convergence and numerical
dissipation sensitivity. A curved bowl needs a matching physical boundary,
not just a display mesh. Noncoalescing rebound needs a gas/air-film or validated
subgrid film model, and entrained bubbles need a resolved second phase. Open
aerodynamic tunnels, body-fitted geometry, force coefficients and validated
high-Reynolds-number turbulence are distinct extensions. None are implied by
the current pictures.
