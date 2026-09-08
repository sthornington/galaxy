# Incompressible liquid backend

The MAC APIC backend is a separate numerical method, not a transparent SPH
optimization. The validated baseline is the closed, gravity-driven maze with
zero surface tension. An ABI2 extension adds milk-like drop/pool impact and an
isolated capillary drop; its independent numerical acceptance is currently in
progress, not an established release result. The weakly compressible SPH
presets remain available separately. Do not apply maze performance numbers to
either capillary method.

The new capillary gates and model limits are specified in
[CAPILLARY_ACCEPTANCE.md](CAPILLARY_ACCEPTANCE.md). Raw candidate results,
including failures, are retained in `output/validation/capillary-20260907/`.

### Current evidence: v20 short horizon passes, longer horizon fails; not deployed

V19 passes all ten [non-impact cases](../output/validation/capillary-20260907/v19-nonimpact/report.json),
including 2.762% oscillation-frequency error. The
[15 PLS operator cases](../output/validation/capillary-20260907/v19-pls.jsonl) and
[13 additional contracts](../output/validation/capillary-20260907/v19-pls-contract.jsonl)
pass, as do [two rollback cases](../output/validation/capillary-20260907/v19-rollback.jsonl)
and [14 zero-surface-tension cases in three repeats](../output/validation/capillary-20260907/v19-sigma-zero/report.json).
These are scoped results, not a claim that every historical capillary scene
now works.

The source impact preset adopts the **60 mm-square pool, R8/m3** geometry:
6 mm drop radius, 0.75 mm grid spacing, three markers per axis, and 3,513,856
material markers. V19's broad-pool case passes 0.15 s in
[run 1](../output/validation/capillary-20260907/v19-broad-bowl-controls/run-1/report.json)
and [run 2](../output/validation/capillary-20260907/v19-broad-bowl-controls/run-2/report.json),
and a [0.30 s extension](../output/validation/capillary-20260907/v19-broad-bowl-extension/run-1/report.json).
Run 1 also includes a failed m2 control; only its m3 case passes, not the
combined report. Adopting the broader geometry is an explicit scene change.
The [original narrow-pool v19 impact](../output/validation/capillary-20260907/v19-impact/report.json)
still fails at **0.1268316 s** against the required 0.15 s. Subgrid wall films
and the known thin-gap curvature errors remain unresolved.

The coarser [R6/m3 broad-pool control](../output/validation/capillary-20260907/v19-broad-bowl-r6-control/run-1/report.json)
passes 0.15 s in 9.41168 native integration seconds and 366 substeps. However,
its [five-case reference characterization](../output/validation/capillary-20260907/v19-r6-characterization/run-1/report.json)
**fails** because oscillation-frequency error is 10.186%, above the unchanged
10% limit. Geometry, static/half-timestep cases and a 0.30 s broad-pool extension
pass. R6 is nevertheless **rejected and not adopted or qualified**; its shorter
timing is not performance offered by an available preset. Native timing also
excludes the browser and does not establish real-time simulation.
V20 changes only host-side geometry reuse, with
[all 67 v19 compiled kernel bodies identical](../output/validation/capillary-20260907/v20-native/kernel-audit.json);
[eight exact-byte cache cases](../output/validation/capillary-20260907/v20-cache.jsonl)
and [two rollback cases](../output/validation/capillary-20260907/v20-rollback.jsonl)
pass. The byte-equality evidence covers those targeted cache cases, not all
full trajectories. Its [ten non-impact cases](../output/validation/capillary-20260907/v20-nonimpact/report.json)
also pass, with 2.76271% R16 Rayleigh-frequency error. Portable checks pass:
94 Node tests, 114 Python tests, 16 core tests, 10 Rust library tests and four
server contract tests.

V20's [three strict R8 references](../output/validation/capillary-20260907/v20-r8-characterization/run-1/report.json)
pass: Rayleigh-frequency error is 7.81104%; maximum static pressure error is
0.09550% at the ordinary timestep and 0.10003% at half timestep. Its
[0.15 s broad-pool impact](../output/validation/capillary-20260907/v20-broad-bowl-015/report.json)
passes in **27.00307 native integration seconds**, with 509 substeps and
0.38321% maximum interface-volume drift. The two same-configuration v19 runs
took 28.49099 s/507 substeps and 28.69072 s/510 substeps: the observed elapsed-time
reduction is only about **5–6%**, not a controlled reproducible speedup claim.
The trajectories and substep counts are not byte-identical. These timings
exclude the browser and are not real-time or Mac-performance measurements.

The [v20 0.30 s extension](../output/validation/capillary-20260907/v20-broad-bowl-030/report.json)
**fails at 0.289415806 s**, with 289 completed base steps and flag 65536. The
generic reconstruction flag does not alone identify the local mechanism.
V19's earlier 0.30 s pass remains valid evidence for that run, not transferred
v20 acceptance. Final source qualification is unresolved; neither the exact
kernel audit nor shorter passes overrides this longer-horizon failure.
Immutable-release/browser acceptance also remains pending.
The [initial hardware trace](../output/validation/capillary-20260907/v19-broad-bowl-profile-completeness.json)
is incomplete, so no full-run profile percentages are attributed to it.
A separate [audited software/node trace](../output/validation/capillary-20260907/v19-r6-software-profile-audit.json)
does cover a complete R6 control: 150 base steps, 364 substeps and 604,626
kernel events, including 526,592 pressure-graph node events. Launch accounting
reconciles and no dropped/incomplete CUPTI diagnostic is recorded. Of its
9.13016 summed GPU-kernel seconds, the two scatter kernels account for 23.44%,
capillary geometry for 9.94% and area reconstruction for 7.72%. These are
initialization-inclusive kernel-time shares for the rejected R6 resolution,
not wall-time shares, R8 performance or Mac FPS. The profiled integration takes
9.90253 s; it is not the separate unprofiled 9.41168 s control.
No capillary release has been deployed on 8080; the existing service is unchanged.

### Retained earlier failures and isolated browser evidence

The historical [v18 canonical impact](../output/validation/capillary-20260907/v18-impact/report.json)
fails at **0.143434309 s**, short of the required 0.15 s. A separate source-exact
[diagnostic run](../output/validation/capillary-20260907/v18-impact-diagnostic/run-1/report.json)
follows a different trajectory and fails at 0.131 s. It demonstrates genuine
local marker/level-set disagreement: a pressure-boundary cell containing
material markers has only level-set air throughout the physical 3h search
ball. This is not the canonical 0.143434309 s acceptance state, and the
diagnostic must not be presented as its exact replay. The independent
[R10/m3 and R12/m2 controls](../output/validation/capillary-20260907/v18-refinement-controls/run-1/report.json)
fail at 0.130925914 s and 0.086647815 s; neither is adopted. Their generic
reconstruction flags alone do not identify the local failure mechanism.

The earlier v16p full suite passes all ten non-impact cases,
including oscillation with 2.758% Rayleigh-frequency error. That suite fails
the required impact horizon. Contact occurs at 0.067 s; by 0.073 s, 14,686 of 57,856 tagged drop
particles (25.38%) have entered the pool. Reconstruction then rejects a trial
with flag 65536, short of the required 0.15 s. The suite is failed overall and
the capillary candidate is not deployed. An isolated
[v17 static-drop browser run](../output/validation/capillary-20260907/v17-browser-static-rerun/result.json)
passes 0.15 s with all 195,360 markers, no numerical warnings and successful
cleanup; that does not establish impact acceptance or deployment. The running
service's build revision and separate release checks establish deployment identity.

The capillary force uses
`sigma * kappa` in the pressure boundary, with a nineteen-sample Cartesian
projected Hessian and matched centered gradient at the current level-set root.
Area and interface volume use marching tetrahedra; the pressure boundary still
uses occupied cell faces, so these are not identical discrete surfaces.
Separate slanted2h and4h air-gap tests expose medial-layer curvature errors.
These failures are retained, not accepted as accurate thin-film behavior.
See the [v16p full report](../output/validation/capillary-20260907/v16p-full-suite/report.json),
the retained [v14 report](../output/validation/capillary-20260907/v14-full-suite/report.json)
and [operator failures](../output/validation/capillary-20260907/v14-projected.jsonl).

The bounded root search introduced in v16p considers the original normal ray
and six coordinate rays, bounded by three grid spacings and the tank.
Within each crossed interpolation
cell, the trilinear scalar restricts to a cubic; its stationary points separate
monotone intervals for bracketed root refinement. The search chooses the nearest
admissible oriented crossing among these seven rays, with deterministic ties.
V17 adds a symmetric gradient trace at exact interpolation knots and two-sided
transverse-crossing checks. V18 also inventories transverse local grid-edge
roots inside the same physical 3h ball, selecting the nearest candidate before
curvature evaluation. This finite ray-and-edge search is not an exact
closest-point calculation, and a valid root does not prove that the wider
projected-Hessian stencil resolves a thin interface.

### V19 particle-level-set method

V19 adds genuine two-sign particle-level-set correction, following the local
escaped-particle principle in [Enright et al. (2002), Sections 2.2–2.3](https://physbam.stanford.edu/papers/stanford2001-04.pdf).
Escaped positive/negative geometric particles correct only their containing
interpolation cell's eight nodes. The two signs accumulate independently and
merge by minimum absolute value, with a positive exact tie. This is local
interface correction, not a whole-field rebuild from marker concentration or
an exact volume-conservation guarantee.

Negative geometric tracers share material positions but have separate geometric
radii/history; positive tracers are persistent and massless. Neither changes
material particle count or mass. Correction changes the zero set before and
after the separate pinned Eikonal distance maintenance, which preserves the
current zero cuts. Actual signed correction changes in area, volume and
`sigma * area` are measured; auxiliary state must commit or roll back with the
material and interface state. No analytic shape prior or physical-parameter
change is introduced. The [independent preregistration](../output/validation/capillary-20260907/v19-pls-preregistration/PREREGISTRATION.md)
retains all physical gates, including independent 3% interface/CIC volume
limits and the total-energy check. The measured passes above apply only to
their declared fixtures; correction is not a cure for unresolved subgrid films.

Separately declared before those results, v19 changes the same-root
centered-gradient/patch-gradient cosine-0.5 check from an algorithmic rejection
to explicit disagreement telemetry. Smooth represented fields can fail that
angle criterion while their projected-Hessian curvature is correct; known
inaccurate thin gaps can pass it. Nonzero disagreement alone therefore does
not reject, and zero disagreement does not certify resolved curvature. This
is an explicit algorithmic guard change, not a relaxation of the physical
acceptance thresholds. Conditioned oriented root crossings, finite nonzero
matched gradients, and finite Hessian/curvature remain required. The retained
2h/4h thin-gap inaccuracies are not waived or repaired by this telemetry.

Configuration remains ABI2. Candidate diagnostics are ABI4, 448 bytes, adding
correction counts and signed geometric/energy changes plus the disagreement
count at byte 440. Correction counts refer to unique events within the last
accepted substep across both passes; signed changes sum the immediate pre/post
correction differences and exclude advection/distance maintenance. The
streamed NLM1 packet remains version 1. Neither this interface contract nor the
earlier stationary-drop passes alone establish full v19 or deployment acceptance.

Independently, the [v18 zero-surface-tension suite](../output/validation/capillary-20260907/v18-sigma-zero/report.json)
passes 14 fixtures in three repeats, and the
[compiled-kernel audit](../output/validation/capillary-20260907/v18-native/sigma-zero-kernel-audit.json)
finds all 40 original zero-surface-tension kernel instruction streams identical.
These are preservation checks for that frozen baseline, not transferred v19
acceptance.

The selected native and production-library builds pass the bounded validation
below for the zero-surface-tension baseline. Browser and deployment evidence
must be checked separately; a passing
standalone executable does not establish which implementation a server ships.

For the current catalog, explicitly select the APIC method and sampling in the
native validator (its generic defaults retain historical PIC/FLIP controls):

```bash
python3 scripts/validate-projection.py \
  --binary FROZEN/flip-native --source FROZEN/flip.cu \
  --source FROZEN/flip.h --source FROZEN/flip_multigrid.cuh \
  --transfer apic --markers-per-axis 3 --p2g warp \
  --preconditioner multigrid --contracts --full --repeats 3 \
  --output NEW_EVIDENCE_DIRECTORY
```

`--contracts` checks byte-preserving rejected/terminal state transitions,
including nonzero affine state. `--sanitizer memcheck`, `initcheck` or
`synccheck` additionally requires an explicit zero-error sanitizer summary;
instrumented timings are not performance evidence. Preserve all frozen build
inputs, including the multigrid header and actual compiler definitions.

## Scope and quantities

- SI units; constant material density; incompressible liquid; ambient-pressure
  air is a boundary condition, not a simulated second phase.
- Closed, impermeable, grid-aligned walls; the zero-surface-tension maze also
  supports baffles. Open boundaries and capillary baffle wetting are unsupported.
  The drop/pool extension uses a closed box with an elevated lid and unsimulated
  ambient-pressure gas. Normal wall velocities are zero;
  paired odd tangential ghosts and half-way viscous wall terms impose the
  discretized no-slip condition. The wall absorbs impulse.
- A staggered MAC velocity grid and pressure projection remove the SPH acoustic
  timestep restriction. Advection, gravity, and viscosity still limit timesteps.
- Material markers have fixed identities and masses. Markers are not created or
  deleted to make the surface look fuller. Conservation of marker mass is not
  evidence of volume conservation: deposited marker volume and reconstructed
  occupied volume are reported separately. The latter is the sum of cell volume
  times clamped deposited fractions: an occupancy/clumping proxy, not a cut-cell
  surface-volume measurement. Its initial reconstruction also has sampling bias.
- Grid spacing controls the pressure discretization. Markers per grid cell
  control material sampling, not independent pressure resolution. The initial
  accepted maze uses a 1.5 mm pressure grid and three markers per axis (27 per
  wet cell), giving 252,000 markers. The two-per-axis candidate failed the
  operational arrival gate and is not the selected configuration.
- Pure quadratic APIC transfers particle velocity and all nine affine velocity
  coefficients. The retained `flip_ratio` configuration field must be zero;
  it is not an adjustable FLIP blend for this backend. Transfer/advection can
  still introduce numerical damping, which is not physical viscosity.
- MG-PCG solves the same fine-grid pressure equation. Coarse operators are
  exact aggregation contractions; the fixed symmetric V-cycle uses two
  pre/post Jacobi sweeps, weight 2/3, and 64 fixed coarse smoothing sweeps.
  These are preconditioner settings, not fixed-iteration pressure acceptance.
  True fine-grid residual and velocity divergence remain authoritative.
- Density is prescribed, so reporting zero SPH density error or Mach number as
  a measured incompressibility pass would be misleading. Pressure residual,
  velocity divergence, occupied-volume drift and wall flux are relevant checks.

## Predeclared validation

`scripts/validate-projection.py` captures native subprocess output, status,
timeouts, input hashes and timing in a fresh evidence directory. The binary and
frozen source files are required explicitly. Supplied source hashes alone do
not attest which source was compiled into a prebuilt executable.

The initial gates are true pressure relative residual at most `1e-5`, maximum
dimensionless divergence `dt * max(abs(div u))` at most `1e-4`, reconstructed
volume drift at most 3%, no wall violations, and no transient warning flags.
These maxima apply across accepted steps, not just the final frame. A failed
provisional substep must not advance the physical clock or material markers.

Analytic fixtures cover manufactured pressure and operator symmetry, divergence
reduction, constant-velocity transfer, free fall, and hydrostatic balance. They
are necessary but not sufficient for general physical certification. The maze
acceptance horizon is 0.5 simulated seconds, with at least 1% of material markers
reaching the interior last bay and all numerical gates still passing. A short
timing run is not full-horizon acceptance.

Do not require equality with SPH particle hashes or trajectories across these
different discretizations. Compare matched physical dimensions, initial state,
material parameters, wall geometry, and simulated horizons; report resolution
and model differences. Native integration timing excludes startup, sampling,
browser rendering and network transport. End-to-end browser timing is separate.

## Numerical reference

The staggered pressure projection, free-surface pressure condition and treatment
of closed-domain pressure gauge follow the concepts in
[Bridson and Müller-Fischer's fluid simulation course notes](https://www.cs.ubc.ca/~rbridson/fluidsimulation/fluids_notes.pdf).
This reference is not a claim that this implementation reproduces every method
or physical effect discussed in those notes.

## Production-library measurements — 2026-09-07

The final `v16-production-m3-full` run passed 14 native fixtures in three repeats,
including rejected-step rollback of particle, clock and nonzero affine state.
All 34 production CUDA kernel instruction streams match this harness; its six
additional kernels are validation probes. This comparison does not establish
host-code equivalence, so the actual Rust library was tested separately.

- All three production-library GPU integration/rollback tests passed.
- Three `lab_bench` runs advanced the balanced maze through 0.5 s in 9.149,
  9.109 and 9.088 wall seconds. The median is 13.07x faster than the previously
  measured 119.043 s SPH maze. This is a different discretization, with 252,000
  material markers and 114,480 grid cells, not an identical-trajectory A/B test.
- A real server's continuous Play loop, with a 131,072-record WebSocket display
  subset and finite-field/clock checks, reached the horizon in 9.738 s. Including
  receipt of its final paused field took 9.974 s. It reported no numerical
  warnings. This test has no renderer and does not measure Mac frame rate.
  A separate longer Play check reached 1.0 s in 20.587 wall seconds and received
  the final 1.003 s field in 20.912 s, also without warnings. This single
  operational extension is separate from the repeated 0.5 s native suite.
- The native accepted-history maxima were pressure residual `9.99997e-6`,
  dimensionless divergence `1.84827e-6`, and occupancy-proxy drift 0.5702%.
  All three full runs had no warnings or wall violations, and 1.211–1.217% of
  markers reached the interior final bay. Memory, initialization and
  synchronization sanitizer checks passed on the selected kernels.

This remains approximately 18–20 times slower than real-time physics, not a
100x speedup. Milk impact and capillary SPH are unchanged. Validation covers
the closed, zero-surface-tension maze, not arbitrary trajectories.
The energy gate bounds growth but does not validate numerical dissipation.

Frozen inputs and raw native evidence are in
`output/validation/projection-20260907/`; production benchmarks, browser checks,
and release verification are in `output/validation/projection-runtime-20260907/`.
Inspect individual browser results: an early software-rendered full-horizon
test failed while its observer forced a synchronous GL-error readback after
every draw. CPU profiles attributed long stalls to those calls; that failure
is retained and is not a measurement of M4 Max graphics performance. Moving
the checks to bounded capture/evidence checkpoints preserved detection of
sticky graphics errors but did not eliminate the full-horizon browser stall;
the test instrumentation was not its only cause.

## Retained prototype evidence — not release acceptance

Evidence is under `output/validation/projection-20260907/`. Each `vN/` directory
contains a frozen native source/header and executable; each runner report hashes
those inputs independently and retains stdout, stderr and exit status.

- `v1-short/`: hydrostatic initialization succeeded, but the first motion trial
  failed its interpolation-support check. Tangential MAC samples near a tank
  wall needed explicit ghost values. Physical time remained zero.
- `v1-maze-short/`: 20 ms advanced in 75.44 ms of native integration, with all
  short-run gates passing. This is not representative of later impact costs.
- `v1-maze-full/`: stopped at 33 ms with an interpolation-support warning. The
  requested 0.5 s trajectory was not completed.
- `v1-maze-profile.nsys-rep`: short-run GPU profiling attributed 37.3% of kernel
  time to PCG block reductions, 21.3% to PCG updates and 9.5% to final reductions.
  The profile motivated skipping known-zero inactive rows and computing the CG
  scalar division once per iteration. It is not a valid full-trajectory timing.
- `v2-suite/`: nonzero manufactured pressure and gradient-projection probes
  passed; the constant-velocity transfer probe missed its `1e-8 m/s` gate with
  a `1.666e-8 m/s` error. The failure remains recorded.
- `v2-physical/`: 20 ms free fall, hydrostatic balance and short maze passed.
  Free-fall center-of-mass error was `1.08e-11 m`; hydrostatic relative pressure
  error was 0.738%, with maximum marker speed `1.90e-7 m/s`.
- `v2-maze-full/`: stopped at 54.53 ms when the next trial exceeded the
  predeclared 3% reconstructed-volume deviation. Fixed marker mass remained
  constant, illustrating why inventory alone is an inadequate conservation
  test. Averaging an unprojected old transfer grid into advection was identified
  as one inconsistency; correcting it is not itself evidence of acceptance.
- `v3-suite/`: all six short fixtures passed after projecting both temporal
  advection fields and correcting a transfer-roundoff issue. `v3-maze-full/`
  still stopped at 67.83 ms with a volume-proxy warning.
- `v4-rt0-maze-full/` and `v5-rt0-maze-full/`: cellwise divergence-preserving RT0
  advection improved the proxy but exposed markers outside the pressure region.
  `v5-rt0-m3-maze-full/` increased sampling from 74,400 to 252,000 markers at the
  same pressure-grid spacing. It reduced the proxy error to 0.67%, but still
  stopped near 79 ms because thin streams lacked pressure/transfer support.
- `v6-occupied-maze-full/`: an explicitly different occupied-cell, cell-face
  free-surface reconstruction retained that support and advanced to 421.78 ms.
  It then exhausted the timestep allowance as particle velocity noise grew.
  `v6-occupied-m3-maze-full/` reached 490.08 ms, but a severe kinetic-energy
  increase made the result invalid despite passing pressure and volume checks.
  Neither run completed the requested horizon; the allowance was not raised.
- `v7-apic-maze-full/`: a quadratic affine particle/grid transfer (APIC) kept total
  energy below its initial value but stopped at 224.46 ms on missing transfer
  support near a baffle corner. This experimental pure-APIC variant predates
  the selected production configuration.
- `v8-apic-suite/` and `v8-apic-transfer/`: all six short analytic/physical
  fixtures and both 50-cycle native transfer fixtures passed. Depositing
  velocity relative to a common reference removed constant-field noise caused
  by independently ordered mass/momentum atomics. The wall transfer check
  allows wall impulse; it does not assert fluid momentum conservation there.
- `v9-apic-full/`: stopped at 224.46 ms with missing transfer support. An
  instrumented search located the required staggered sample five open-face
  hops from projected liquid, beyond the four-layer velocity extension.
  Occupancy-proxy drift was 1.91% and total energy remained below its initial
  value. Avoiding a redundant provisional velocity transfer reduced work but
  did not resolve the support failure. This is not horizon acceptance.
- `v10-apic-full/`: six-layer extension and the static signed ghost-map cache
  completed 0.5 s with no numerical warnings, but only 33 of 74,400 markers
  reached the last bay. The operational gate failed; its 14.85 s integration
  time is not a valid replacement-performance claim.
- `v10-apic-probes/`: both 50-cycle transfer fixtures passed. A native isolated
  baffle-corner test reproduced 75 unsupported queries out of 125 with four
  layers, and zero with six. Independent CPU sweeps of 10,607,664 stencil
  targets, using both exact and FP32 stock-maze geometry, found a maximum
  required distance of five. This is not a universal custom-geometry bound.
- `v10-apic-m3-full/`: explicit material-sampling refinement to three markers
  per axis (252,000 markers), with unchanged 1.5 mm pressure spacing and
  tolerances, passed every gate. It advanced 0.5 s in 24.82 s; 3,428 markers
  reached the last bay, maximum occupancy-proxy drift was 0.557%, and total
  energy never exceeded its initial value by more than `7.69e-8` relatively.
  This was a passing experimental configuration, not yet a catalog promotion.
- `pcg-graph-m3-full/`: the same refined configuration with an optional
  eight-iteration CUDA graph passed all nine fixtures in three repeats. Full
  maze integration times were 24.57, 23.89 and 23.31 s; arrivals were 3,539,
  3,270 and 3,345. The graph alone did not materially solve the performance
  problem. Manual and graph builds have identical device-kernel SASS.
- `v12-graph-hint-m3-full/`: proposing the next timestep from 90% of the
  previous accepted grid CFL bound avoided most discarded trials. All nine
  fixtures passed in three repeats. Full maze integration took 13.01, 12.90
  and 13.20 s, with 3,062, 3,220 and 3,084 arrivals. Trial/accepted counts were
  1,599/1,580, 1,575/1,557 and 1,585/1,568, versus roughly two trials per
  accepted substep previously. Every actual trial still has the original CFL
  and numerical checks; this controller changes adaptive trajectories.
- `v12-memcheck/`: wall transfer, isolated corner support and a short maze
  passed Compute Sanitizer memory checks, with zero errors and zero leaks.
- `v13-warp-m3-full/`: a mapped-node warp reduction combines weight and
  momentum atomics. All ten fixtures passed, including 44 exactly
  representable synthetic partial-warp/key-pattern cases. Full maze integration
  took 11.54 s with 3,233 arrivals. `v13-warp-synccheck/` passed synchronization
  checks on synthetic deposits, wall transfer and a short maze. This changes
  floating-point summation grouping, not the transfer equations; these are not
  bitwise trajectory-equivalence claims.
- `v14-cache-only-m3-full/`: checked cached-only hot lookups retain the legacy
  geometry mapper for initialization/verification. All ten fixtures passed
  in three repeats; full maze integration took 10.93, 10.93 and 11.02 s.
- `mg-v1-m3-full/`, `mg-v2-m3-full/`, `mg-v3-m3-full/`: all twelve fixtures
  passed in each variant, including native Galerkin, fine-operator,
  symmetry/linearity, positive-Rayleigh and repeated-application probes.
  The initial multigrid reduced iterations but took 14.17 s. Skipping cycles
  after convergence reduced this to 12.58 s; cached inverse diagonals reduced
  it to 11.37 s. These variants retained atomic particle deposits.
- `v15-combined-m3-full/`: the selected combination adds warp deposits,
  checked cache-only mapping and a narrow float/flag wall reduction to MG v3.
  All thirteen fixtures passed in three repeats. Full maze times were 9.139,
  8.996 and 9.150 s; arrivals were 2,951, 3,184 and 3,130. Compared with the
  previously validated SPH native integration time of 119.043 s for the same
  0.5 s horizon, this is about 13x, not 100x or real-time. The pressure method,
  particle sampling and quantized initial mass differ between APIC and SPH.
  These are native timings, not browser or Mac frame-rate measurements.
- `v15-combined-memcheck/`: closed/disconnected multigrid probes, synthetic
  deposits, corner support and a short maze passed with zero CUDA memory
  errors and zero leaks.

The first graph-level hardware trace, `pcg-graph-m3-impact-profile.nsys-rep`,
did not expose graph-node kernels and did not contain all expected standalone
launches. Its kernel percentages must not be interpreted as full-solver cost.
The replacement software/node trace,
`pcg-graph-m3-impact-node-profile.nsys-rep`, records all 529 trials and 272
accepted substeps over a diagnostic 0.1 s run: 530 velocity scatters including
initialization, 1,058 projections, and 272 marker advances. Approximately 55%
of recorded GPU kernel time was PCG work and 30% was particle-to-grid scatter.
These measurements motivate separate preconditioner and atomic-deposit work;
profiling overhead is not included in untraced performance comparisons.

The v6 energy failure motivated an additional necessary gate: a closed system
with stationary walls and gravity must not gain more than 1% total energy above
its initial value. The potential-energy reference is the downhill domain corner.
Any affine particle velocity representation must include its affine kinetic
energy reservoir. Good residuals and fixed mass are insufficient to establish
physical validity. This stronger check does not reclassify earlier failed runs.

The APIC transfer fixtures separately check all nine affine coefficients,
linear and angular momentum (including intrinsic affine spin), and the affine
kinetic-energy reservoir. They do not prove conservation by the entire
free-surface integrator. In particular, pressure projection in a geometric grid
norm need not decrease particle-mass-weighted energy; a regression
counterexample is retained in `tests/test_flip_apic_transfer.py`. The
[MAC APIC analysis](https://escholarship.org/content/qt0vc0g86n/qt0vc0g86n.pdf)
also discusses free-surface particle/grid mass mismatch.

`tests/test_flip_volume_proxy.py` also provides a CPU counterexample: exact
determinant-one affine deformation preserves continuum and deposited volume but
can bias the clipped-CIC reconstruction. The proxy is a sampling-quality check,
not a rigorous surface-volume measurement. Its 3% gate remains in these tests.
