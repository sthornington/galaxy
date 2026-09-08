# Numerical-studio validation ledger

The deployed immutable release is `3d4a34ca9fec-dirty-caf03b0ffa7a`, with
optimized native source `7b70bd41…`. Matched full-maze, native impact, production
A/B, targeted safety tests and both full browser horizons pass; exact scopes
and preserved failures are in the [performance ledger](LIQUID_PERFORMANCE.md).
The [deployment receipt](../output/validation/liquid-performance-20260907/deployment-20260907.json)
confirms the port-8080 health/assets and clean post-cutover smoke tests. The user
now permits automatic restarts for validated deployments; in-memory runs may
be discarded, while saved files remain intact.

The previous `efdb7e64a139` / `015da7b6…` reference's covered-maze browser test
passed. Its impact physics/rendering reached the horizon, but that harness
remains failed because an external SIGTERM prevented cleanup; the sender is
unknown. A separate reference impact lifecycle check passed including cleanup.
The 17/19 original and 18/19 global-rewrite suites below are different historical
source states, not a combined current-source all-pass claim. Analytic near-pair
diffusion is used only for `sigma=0`; capillary arithmetic and its original
near-pair guard remain unchanged.

The optimized release's first impact frame-timeout failure is also preserved
separately with unknown cause, not relabeled fixed by the successful instrumented
rerun. Its full maze and instrumented impact browser tests pass including
cleanup. Neither deployment nor that successful rerun erases historical failures.

Native measurements below are from the DGX Spark's GB10 CUDA device (`sm_121`).
The baseline release evidence dates to 2026-09-06; repaired liquid candidates
are separately dated 2026-09-07. They are not M4 Max browser-FPS measurements.
Benchmarks used serialized GPU windows; overlapping liquid characterization
runs are not performance evidence. The original paused Galaxy session was
preserved during baseline testing and later discarded only at the explicitly
authorized unified-port cutover recorded in the implementation log.

## Previous immutable reference release — 2026-09-07

Exact artifact: `output/releases/20260907T015141Z-3d4a34ca9fec-dirty-efdb7e64a139`.
Native `crates/sim-lab/native/liquid.cu` SHA-256:
`015da7b6c3438ded1db3c209877b50ed3aac556856b77c7444fa3a07e9a3844b`.
The following tests used that unchanged release on isolated port 18082 before
its supervised port-8080 deployment. Subsequent documentation changes do not
change the paired runtime files.

| Check | Reference evidence and outcome |
| --- | --- |
| Covered maze, Balanced, full real CUDA/API/WebGL2 path | **Pass**, including cleanup. 0.5 s / 2,000 steps / 76,651 substeps; all 9,400 samples; 1,605 (17.0745%) inside the resolved bottom bay; final density deviation 0.0566542%, Mach 0.0158577; exact reported mass; no warnings, flags, caps, wall violations or rendering errors. [Raw report](../output/validation/liquid-browser-scoped-maze-20260907/result.json) |
| Impact, Balanced, full real CUDA/API/WebGL2 path | 0.15 s / 600 steps / 11,586 substeps; all 66,176 samples; clean scientific diagnostics and rendering, density deviation 0.191891%, Mach 0.0465404. **Overall harness failed** because server SIGTERM prevented cleanup. No signal sender is identified and no application-crash cause is inferred. [Retained failure](../output/validation/liquid-browser-scoped-final-20260907/result.json) |
| Impact, separate persistent-service lifecycle | **Pass**: 66,176 → 128 → 66,176 records with unchanged paused time, steps and mass; reconnect; one exact 0.00025 s step; capture; HTTP stop; stopped-state evidence. This does not overwrite the earlier failure. [Raw report and health provenance](../output/validation/liquid-browser-scoped-lifecycle-20260907/result.json) |
| CUDA memory/runtime checks | All 12 memcheck/initcheck/synccheck probes, both Rust GPU interoperability tests and three short production benchmarks pass. [Runtime report](../output/validation/liquid-runtime-final-20260907/report.json) |
| Portable checks | 52 Rust CPU tests, 50 Node tests, 26 Python tests and strict Clippy pass. These counts are independent of long-horizon numerical acceptance. |
| Deployment | Confirmed 2026-09-07 02:06:22 UTC on port 8080, exact tested revision, supervisor restart count 0 at verification, six served assets matching immutable hashes. Fresh impact paused at t=0 with 66,176 samples and no flags; saved Galaxy files unchanged. [Deployment evidence](../output/validation/liquid-deployment-20260907.json) |

The [compiled-kernel audit](../output/validation/liquid-scoped-kernel-audit-20260907/README.md)
and [per-kernel hashes](../output/validation/liquid-scoped-kernel-audit-20260907/report.json)
show 20/21 scoped kernels exactly matching the original passing capillary
implementation in normalized PTX, encoded SASS and constant data; only
`forces<false>` differs. This strongly contains the capillary GPU changes, but
does not prove host launch/control or arbitrary-trajectory equivalence. The
sigma=0 pipeline is **not equivalent to the preceding global-rewrite build**;
its independently measured current-release maze trajectory is the relevant
acceptance evidence. The retained capillary near-pair guard remains a limit.

The full maze test took 276.054 wall seconds, impact 298.699, including
software-Chromium rendering, orchestration and captures. These are slow-motion
computations, not real-time/Mac-FPS claims. Captures show impact contact/jet
and fluid reaching successive maze baffles and the bottom bay, with visibly
coarse reconstructed surfaces. Passage is an operational mass-distribution
check, not calibrated water transit, material-tracer or wetting validation.
Impact and maze offer Balanced only; capillary drop offers Balanced and High.
Air-film rebound, optical realism and general sample-spacing quality remain
unvalidated.

## Aerodynamics

The complete native analytic suite and three Compute Sanitizer modes passed.
See [method, references and exact commands](AERODYNAMICS.md).

| Check | Result |
| --- | --- |
| Shear-wave relative L2, 16/32/64 cells | 0.007101 / 0.001779 / 0.0004245; approximately second-order |
| Settled planar Poiseuille | Relative L2 between 1.18e-6 and 1.46e-5 at the tested viscosities |
| 3D Taylor–Green reference | Matched-time kinetic energy self-converges over 16³/32³/64³ |
| Native memcheck / initcheck / synccheck | Zero reported errors |
| Rust FFI: batch 37 versus 37 single steps | Full field byte-for-byte identical |
| Rust FFI: change sample budget, then restore it | Same physical sampling identities and values |

The actual catalog high-resolution sphere duct (`192×98×96`, 1,806,336 cells)
ran 1,000 steps in **1.37138 s**, or **1.317 billion cell updates/s**, with batch
size 64. It evolved **0.075 physical seconds**, equivalent to **0.05469 physical
seconds per wall second**. Maximum Mach was 0.04652, relative mass drift was
8.60e-11, and no numerical warnings were raised. Initialization took 0.2094 s;
28,800 sampled records took 0.000417 s to read back and 0.000776 s to encode
into a 921,728-byte packet in this run.

Command (large-grid stepping, no concurrent benchmark):

```bash
cargo run --locked --release -p sim-lab --bin lab_bench -- \
  --preset aero-sphere --resolution high --steps 1000 --batch 64 --budget 32768
```

These figures measure a transient periodic viscous duct. They do not establish
drag/lift accuracy, an open-domain wake, turbulence resolution or aircraft
performance. The smaller default grid has a different accuracy/cost tradeoff.

## Client/server and rendering

The lab has CPU regressions for configuration admission, memory/queue bounds,
owner-thread cleanup, priority stop, stale-command cancellation, terminal
retention, scientific-warning and idle pause, and same-time sample generations.
A real TCP WebSocket test exercises one frame in flight, latest-frame delivery,
reconnection and stop closure. API tests check catalog/asset isolation,
pre-allocation rejection and the existing cross-origin policy. A separate
authentication-cookie test covers side-by-side server instances.

The 2026-09-06 portable baseline passed: 25 Galaxy-core tests, 9 lab-core contracts, 2 lab
FFI-layout/geometry tests, 30 server unit/lifecycle tests, 4 additional API and
checkpoint-fixture tests, 40 Node regressions and 8 Python tests. Strict Clippy,
Rust formatting and patch-whitespace checks pass. The opt-in Rust GPU tests
also pass all six presets at both catalog resolutions through create/two
steps/bounded sampling/destroy, plus exact aero batching/sampling invariance.
Those two-step liquid checks are integration checks, not long-horizon physics
acceptance.

The first real CUDA→HTTP/WebSocket→software-Chromium WebGL2 airflow integration
passed. It received 1,152 field samples, changed the paused budget to obtain
112 samples without changing physical time, reconnected, advanced exactly one
0.00015 s base step, and rendered/captured without WebGL errors. Its images are
under `/tmp/field-live-tKzpU1`; rerun using the
[opt-in browser instructions](../tests/browser-smoke/LAB.md).

The final real CUDA browser harness also passed both modules, including the
stock balanced liquid: 66,176 → 128 → 66,176 samples at unchanged paused time,
step count and mass; reconnect; one exact 0.00025 s interval (18 substeps);
visible experimental labeling; PNG capture; and no WebGL errors. The liquid
had no warnings at that one-step epoch, before that release's later startup failure.
Artifacts are `output/validation/lab-live-browser-20260906T2200/`.

Deterministic browser fixtures separately test actual WebGL shaders, visible
field pixels, particle and reconstructed-liquid-surface modes, camera wakeup,
paused idle rendering, context restoration, PNG capture, mobile layout and
fallback when float render targets are unavailable. These fixtures do not
validate fluid physics. The 10GbE link and M4 Max must be measured on the Mac;
software rendering on the Spark is not a substitute for that measurement.

The 2026-09-07 surface-filter correction passed both dense/sparse software
fixtures and 49 Node regressions. Actual-WebGL depth tests verify unchanged
exterior bounds, filling of bracketed same-layer holes, preservation of gaps
between unrelated layers, and bounded smoothing of a corrugated plane. The
false bright rim shrinks approximately 4–5 pixels in matched views; particle
inspection PNGs are byte-identical before/after. Splat radius, six smoothing
passes and three float targets capped at 1,024 pixels remain unchanged.
Coarse sampling texture remains visible. See the
[before/after measurements and image paths](../output/validation/liquid-surface-comparison.json)
and [actual-GL regression result](../output/validation/liquid-surface-regression-final/result.json).
These changes improve presentation, not fluid physics or optical fidelity.

## Liquids: experimental validation envelope

Liquid presets remain visibly **experimental**. The
[liquid methods/measurements document](LIQUIDS.md) is authoritative for the
current discretization and executed acceptance cases. Early conservative
pair-force and surface-stress variants failed static-drop tests and were
replaced, not declared validated. In particular, a pair-force model had an
unstable transverse lattice mode that smaller timesteps did not cure.

Geometry testing also found that ideal maze faces and float particle-grid
occupancy could disagree, sometimes giving alternating three- and four-row
slabs. Native seeding, penetration checks, Rust metadata and the viewer now
share explicit double-precision face snapping followed by the same resolved
geometry. The penetration tolerance was not widened to hide that discrepancy.

A numerical scene reaching a later time with finite particles is only one
gate. Static-drop pressure/refinement, unwanted currents, momentum, wall
support, past-contact impact and passage through the complete maze must be
reported separately. A smooth reconstructed display cannot establish them.
Air films, noncoalescing rebound, entrained gas, calibrated wetting and a curved
bowl remain outside this first single-liquid model.

### Repaired-source candidate measurements — 2026-09-07

| Exact catalog case | Required horizon and measured result | Status |
| --- | --- | --- |
| Capillary balanced, R/spacing=16, 17,256 particles | 0.15 s; pressure 13.46708 vs 12.5 Pa (+7.74%); max unwanted current 0.003204 m/s; momentum drift 5.42e-9 kg m/s; absolute RMS radius drift 0.00930% | Pass unchanged strict static-drop gates |
| Capillary high, R/spacing=24, 57,856 particles | 0.15 s; pressure 13.12265 vs 12.5 Pa (+4.98%); max unwanted current 0.003514 m/s; momentum drift 3.53e-8 kg m/s; absolute RMS radius drift 0.00598% | Pass the same gates; not a general convergence certificate |
| Balanced impact, 66,176 fluid particles, c0=20 m/s | 0.15 s / 600 base steps; final density deviation 0.19189%; Mach 0.04654; max particle displacement 0.04135 m | Pass bounded native stability after contact, not quantitative splash validation |
| Previous open maze, sigma=0, c0=40 m/s, wall_mask=55 | Stops at 0.0445 s with flag 16, density deviation 2.0568% and zero samples below the last baffle | Failed historical fixture, not the newly selected covered maze |
| Earlier covered candidate, sigma=0, c0=80 m/s, wall_mask=63 | 0.5 s / 2,000 steps; 1,651/9,400 samples (17.56%) inside the final bay; final density deviation 0.0655532%; Mach 0.0146107; no flags or first-warning epoch; exact mass | Historical candidate pass; a subsequent pre-correction binary failed at 0.443991 s; current scoped release has its own pass above |

The passing candidate runs report exact mass, zero flags and no first-warning
epoch. Their raw commands/results are
[capillary balanced](../output/validation/liquid-catalog-capillary-20260907.jsonl),
[capillary high](../output/validation/liquid-catalog-capillary-high-20260907.jsonl),
and [stock impact/maze](../output/validation/liquid-normal-damping-20260907.jsonl).
The current independent acceptance runner also accepts the saved passing
records without loosening its limits. The
[binary/probe manifest](../output/validation/liquid-causal-evidence-20260907.json)
labels these as causal candidate evidence, not final frozen-source/release
attestation. The subsequent pre-correction suite recorded 17 passes and two
maze failures, and browser tests were held at that stage. Current-release
evidence is separately recorded above. High-resolution impact, splash morphology, wetting, oscillation accuracy,
air-film rebound and target-Mac throughput remain unvalidated.

The [covered-maze candidate](../output/validation/liquid-covered-intersection-20260907.json)
is an explicitly changed experiment: six liquid walls include a lid, headspace
pressure stays at ambient with no gas solver, and the non-capillary branch
uses constrained sample transport. It is not a pass for the previous open
maze or for the subsequently failed production-math binary. The last-bay numerator excludes x/z overflow and below-floor samples,
while retaining all 9,400 fluid samples in its denominator. Sample positions
in this branch are redistributed quadrature locations, not exact material
tracers. Final maximum physical speed was 1.16885 m/s; the separate transport
speed was 1.23763 m/s at the final epoch and reached 2.86377 m/s during the run.
The approximate extra acoustic viscosity is `1.8e-4 m²/s` at this resolution,
180 times the configured `1e-6 m²/s` material viscosity. Passage alone therefore
does not validate transit time or water rheology. The artifact's outer
`wall_time_seconds` records tool polling, not solver throughput. The later
pre-correction native suite failed both maze resolutions and paused browser
testing; neither candidate record is the current paired-release attestation.

The balanced impact's real CUDA-to-browser horizon then **passed** on isolated
port 18082: 600 base steps / 0.15 s, 84 bounded command batches, all 66,176 fluid
records present, exact reported mass and zero scientific warnings, cap hits,
wall violations or WebGL errors. Maximum batch-observed density deviation was
1.49065% and Mach 0.08415; the final values were 0.191891% and 0.0465404.
Tagged drop mean height fell from 0.042 to 0.0114854 m; 2,091 of 2,176 drop
particles reached the pool, and 1,558 initial pool particles were observed
rising above its initial surface plus two spacings. Actual captures show a
crater and later upward jet, with remaining sampled-surface texture.

[Full report/config and per-batch evidence](../output/validation/liquid-browser-impact-20260907/result.json)
and [final surface image](../output/validation/liquid-browser-impact-20260907/drop-impact-balanced/final-surface.png)
are retained; owned-session cleanup succeeded. Native advance summed to
112.0841 s; total test wall time was 314.137 s including software-Chromium
rendering, API cadence and captures. This does not establish real-time solver
speed, calibrated splash shape or M4 Max FPS. The source-built candidate reports
solver version `0.1.0`, not an immutable-release fingerprint; final paired-release
validation is separate. Its older preset wording appears in the captures and
is corrected in the current source.

### Offered resolutions and historical pre-correction suite

Impact and covered maze are offered at **Balanced only**. Isolated capillary
drop retains Balanced and High, corresponding to its two passing catalog
reference configurations. High impact is not advertised because a complete
horizon proof is missing; that is different from a demonstrated failure.

The [frozen native report](../output/validation/liquids-final-20260907/report.json)
does record a high-maze failure: native exit `2` at `0.303592 s` with a
nonfinite-state or `[0.5,1.5]*rho0` density-guard error, before the required
`0.5 s`. It produced no final measurement JSON. The subsequent printed
accepted-prefix bounds (`rho=999.344..1000.85`, physical max speed `1.36717 m/s`,
`flags=0`) do not override the failed advance, and its exact triggering cause
remains unresolved. High maze is withdrawn, not passed by relaxing limits.
That completed pre-correction report records **17 of 19 cases passing; both maze cases fail**.
Balanced also exits `2` at `0.443991 s` with no final measurement JSON and
reported prefix `rho=998.968..1002.56`, physical max speed `0.902142 m/s`,
max acceleration `504.886 m/s²`, `flags=513`. An earlier covered candidate's 0.5 s pass cannot certify this
frozen production-math binary. Browser validation was held at that stage;
the independently tested scoped immutable release now has its own full pass.

The balanced failure was subsequently diagnosed with an
[instrumented native dump](../output/validation/liquid-maze-final-failure-20260907.txt):
fluid samples 3883/4354 were 13.30398 nm apart, below an old 15 nm guard, with
equal finite density 999.97113 kg/m³. The density-diffusion contraction has a
removable `1/r²` expression; the current sigma=0 branch evaluates the algebraically
equivalent radial-kernel `F(r)` form with its finite exact coincidence limit.
No spacing, position, pressure or density clamp is added, and physical force
formulas are unchanged. The high run has not independently confirmed this
specific trigger. The dedicated exact-coincidence GPU regression is local
evidence, not a new full-suite or maze-horizon pass.

The [independent spacing characterization](../output/validation/liquid-maze-final-failure-20260907.failure.spacing.json)
still finds 666/9,400 sites closer than 0.1 nominal spacing to a neighbor,
median nearest spacing 0.4954 of nominal, and no exact coincidences. The
analytic limit fixes evaluation of finite near-pair states, **not clumping or
quadrature accuracy**. New final-report spacing/close-site/coincident-pair
metrics expose this limitation without defining a tuned acceptance threshold.
The failed 17/19 suite remains historical evidence; later arithmetic variants
and current-release browser results are recorded separately.

### Rejected global rewrite and scoped branch — 2026-09-07

Before the older release history below, the
[global-rewrite suite](../output/validation/liquids-analytic-final-20260907/report.json)
recorded 18/19: maze and both static capillary catalog cases passed, while c0=20
impact raised density flag 16 at 0.129333261582 s. Its 1.68349% base-boundary
density deviation cannot hide a transient warning. The
[c0=30 trial](../output/validation/liquid-impact-c30-20260907.txt) failed at
0.11993016591 s and was not adopted.

The [current scoped manifest](../output/validation/liquid-scoped-candidate-20260907.json)
and [full impact record](../output/validation/liquid-impact-scoped-20260907.txt)
show source `015da7b6…` completing 0.15 s / 600 steps / 11,586 substeps with exact
reported mass, no warning flags, density deviation 0.191891%, Mach 0.0465404,
and sample hash `1a36aa87e6ac52b7`, matching the original full passing impact.
The scoped maze's short comparison is not bitwise equal to the previously
passing global-rewrite source. Current maze acceptance comes from its own
full immutable-release browser run above, not a transferred candidate pass.
The retained capillary near-pair guard and observed
arithmetic sensitivity remain limitations, not general stability guarantees.

### Previous-release failures and timing — 2026-09-06

The then-deployed stock impact with sound speed 20 m/s first raised a density warning
at approximately **0.0009127 s**, before impact; the enclosing 0.001 s boundary
has 3.434% density deviation. It is a failed startup-stability check, not a
working splash showcase in that release. The UI blocks further Play/Step after a warning.
The native characterization harness can continue warned states, and its later
times must not be confused with interactive scientific acceptance.

At R/spacing = 16 and 0.15 s, the isolated capillary case measured pressure
13.5541 Pa versus the 12.5 Pa Laplace reference (+8.43%), but max unwanted speed
0.04922 m/s exceeds the 0.005 m/s gate and resultant momentum drift
1.059e-7 kg m/s exceeds the 1e-7 gate. Shape drift was 0.1005%; curvature support
flags were clear in this final case. That release failed the overall acceptance
gate; repaired candidates above supersede this result only for the tested configurations.

With that release's final finite-rim geometry, the stock zero-sigma maze first raised its
density warning at **0.0415263 s**, near the first baffle. At 0.04175 s it has
4.338% density deviation, max speed 1.53156 m/s and Mach 0.03829, with no liquid
yet below the last baffle. The earlier 0.5 s / four-baffle passage was a
warning-overridden characterization on the preceding rim geometry, **not** an
accepted playable maze. Boundary/compressibility validation is unfinished.

A serialized stock-maze timing for that release over its initial, warning-free 0.025 s
(100 base steps / 1,834 acoustic substeps) took 5.49–5.50 wall seconds in two
runs: approximately **0.00455 physical seconds per wall second**, or 55 ms per
base step. That measurement did **not** meet the speed objective; it is not a
throughput measurement of the repaired source.
The 9,400-record readback took 0.000238 s and produced a 300,928-byte packet;
the dominant measured cost is simulation advance, not that readback. Raw
second-run JSON is `output/validation/lab-maze-benchmark-20260906T2202.json`.
This short timing ends before the first-baffle warning and is not full-maze
acceptance.
