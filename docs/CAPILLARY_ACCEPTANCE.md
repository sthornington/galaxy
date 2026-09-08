# Incompressible capillary acceptance — preregistered gates

These gates were selected before the new MAC/APIC surface-tension results. The
current evidence below supports a bounded, experimental broad-pool impact to
0.15 s; it does not establish unrestricted impact or thin-film reliability.
The native algorithm is owned separately from the acceptance harness. Changing
a gate after observing a failure requires an explicit rationale and a new
specification version; old failing artifacts must remain available.

Specification version6 retains every original physical threshold, the version2 independent
3% persistent-interface-volume gate, and the version3/4 fail-closed method inventories.
It separately reports the projected-Hessian primary method and accepted maximum.
It requires configuration ABI2 (256 bytes) and diagnostics ABI4 (448 bytes).
Version6 adds two-sign particle-level-set correction accounting: separate
positive geometric tracers and negative geometric radii, strict escape/minmax
correction, per-pass measured area/volume and sigma-times-area energy changes,
accepted count maxima and fail-closed inventory checks. These auxiliary radii
carry no material mass. They are not a volume target or an analytic shape reset.
The independent operator/rollback preregistration is preserved in
`output/validation/capillary-20260907/v19-pls-preregistration/PREREGISTRATION.md`.

Separately, before any v19 GPU result, the estimator cosine>0.5 rejection was
reclassified as explicit disagreement telemetry. This changes an algorithmic
guard, not a physical acceptance threshold. Nonzero/finite matched derivatives
and conditioned transverse roots remain required. The smooth inflection
`phi=x+2*y^5` is a preregistered false-rejection control; known thin-gap curvature
failures remain unresolved characterization. No amount of disagreement telemetry
or clock completion substitutes for the static/refinement/dynamic gates below.
Earlier marker-reconstruction reports remain evidence for their original
method and schema; they are not retroactively converted into level-set passes.

## Model and limits

One liquid of prescribed density, ambient-pressure unsimulated air, stationary
closed walls, APIC marker transfer and incompressible MAC projection. Surface
tension is a physical SI parameter, not a rendering radius. Initial scope is a
flat pool, a free drop and their impact; baffle wetting, dynamic contact angles,
air-film lubrication and noncoalescing milk-drop rebound are not validated.
The fixed wall extension represents a 90-degree contact angle. Approximate milk
parameters are rho=1030 kg/m3, nu=2e-6 m2/s and sigma=.05 N/m, not a certified
milk rheology. Incompressible density is prescribed: zero density variation is
not evidence of a successful pressure solve.

Curvature must come from the current, general reconstructed interface. Neither
initial radius, a best-fit sphere, an imposed analytic curvature, mean-force
cancellation, nor a position/radius reset may enter production capillary forces.
A manufactured constant-curvature diagnostic is separate and clearly labelled.

The persistent-interface implementation initializes a level-set field once from the
configured liquid shape, then transports it with the projected flow. It must
not rebuild that field from marker concentration after every step. Curvature,
area and geometric interface volume must describe the same current field;
marker-deposited inventory and its clamped volume proxy remain separate
measurements. A level set is not inherently volume conservative: the new volume
gate measures that limitation rather than correcting it with a radius reset,
global target-volume fit or a changed physical surface tension. An occupied-cell
pressure domain with `theta=.5` is still a cell-face approximation, not a
subcell pressure interface fitted exactly to the level set. Its geometric
mismatch remains subject to the unchanged pressure/refinement gates.

The implementation uses method5 (Cartesian projected Hessian with matched centered
gradient) on every interface cell. Historical method1 height, method2 normal
divergence, method3 Cartesian height, and method4 tangent cross remain separate
zero-valued buckets: this is not an additional fallback in the prior ladder.
Every accepted physical sample reports all method counts; accepted-substep
maxima must cover all observed activation. Counts must be
finite nonnegative integers, sum to the interface inventory, and not exceed the
occupied-particle bound. Initial method1/2/3/4/5 counts must sum to the combined
initial curvature sample count. Cached counts must retain the accepted epoch
on trial rejection rather than reading overwritten provisional geometry.
These telemetry checks do not replace the combined signed-curvature gates.
The actual method must also be forced in separate planar, two-interface and
curved operator fixtures. An implicit stencil can still cross a medial kink:
finite curvature alone does not establish resolved thin-feature geometry.

## Invariant gates on every physical run

| Quantity | Acceptance |
| --- | --- |
| Physical clock | Requested completed steps and `steps * base_dt`, including accepted-prefix reporting on failure |
| True relative pressure residual | <=1e-5 at every accepted projection |
| Dimensionless divergence `dt * max(abs(div u))` | <=1e-4 at every accepted projection |
| Fixed marker mass | Relative drift <=1e-12; no marker reseeding/deletion |
| Reconstructed volume proxy | Maximum absolute drift <=3%; deposited inventory reported separately |
| Persistent-interface volume | Initial and current measured volumes positive; independently recomputed absolute drift <=3%, including accepted-substep warning maxima |
| Closed-system energy | Maximum increase <=1% of initial kinetic+gravitational+surface energy |
| Surface energy | `sigma * area` from the **current reconstructed interface**, including in rejected-trial energy checks |
| Safety | No nonfinite values, warning flags (including transient/recovered ones), step caps, wall penetrations or unsupported transfer cells |

The area estimator and its convergence are reported. Counting occupied cells is
not a physical surface-area estimator. Energy includes APIC's affine reservoir,
and the sigma-zero energy guard remains active. Solid collision corrections are
reported separately from penetrations and are not silently relabelled as zero.
The interface-volume ratio must equal `current / initial - 1`; its initial
baseline must remain unchanged. Exact fixed marker mass cannot substitute for
this geometric measurement. Independent energy accounting uses the actual
FP32 gravity represented in native parameters, verifies that it is the correct
cast of configured gravity, and retains the original relative identity tolerance
of 1e-10 and the 1% physical growth limit.

## Independent geometry and balanced-force checks

1. A flat liquid interface must reconstruct zero curvature away from its wall
   contact line: `dx * max(abs(kappa)) <= 1e-4`. A stationary full-width flat pool
   with the declared 90-degree wall extension must stay below 1e-4 m/s.
2. A manufactured *constant* capillary pressure jump must use the actual final
   pressure matrix, right-hand side and face-gradient update. With zero gravity
   and initial velocity, projected speed <=1e-6 m/s, true residual <=1e-5 and
   dimensionless divergence <=1e-4. This is an operator-balance test, not a test
   of inferred curvature or a permitted production sphere shortcut.
3. Spheres at R/dx=8,12,16 have their reconstructed signed curvature and area
   compared with 2/R and 4*pi*R^2. Curvature samples must identify actual
   interface cells, not bulk values selectively chosen to look spherical.
   At R12 and R16, area relative error <10% and curvature RMS relative error
   <10%. The original R8 geometry case is convergence characterization, not
   sufficient qualification by itself. The separately preregistered strict R8
   static, half-timestep and oscillation suite below applies the original fine
   resolution gates without the coarse static-R8 exception.
4. R16 pressure and curvature errors must be <=80% of R8 errors, unless already
   below the predeclared absolute floors (pressure 1%, curvature 2%). All three
   raw values and any fallback fraction are retained. No sigma retuning.

## Static 3-D drop

Use R=.006 m, rho=1030, nu=2e-6, sigma=.05, zero gravity, zero initial velocity,
domain [.024,.024,.024] m, centre [.012,.012,.012] m, markers_per_axis=3,
flip_ratio=0, CFL=.5, base_dt=.001 s, and a .15 s horizon. Spacings are .00075,
.0005 and .000375 m (R8/R12/R16). R24 is an additional refinement if resources
allow; it is not substituted for a failed advertised R12.

At R12 **and** R16 require:

- Core mean gauge pressure within 10% of Young–Laplace `2*sigma/R`; also report
  the independent fixed-material-volume equivalent radius and its pressure
  error. Core samples use distance <=R/2 about the current centre of mass.
- Maximum sampled spurious speed <.005 m/s, raw resultant momentum magnitude
  <1e-7 kg m/s, and covariance-tensor Frobenius drift relative to its initial
  norm <.005 throughout the run. Sampling occurs every completed base step;
  projection/volume/energy warning maxima cover native accepted substeps.
- The initial zero-pressure constructor state is retained, not counted as a
  settled pressure measurement. Pressure error is assessed after projection.
- Repeat R12 with base_dt=.0005 s. Final core-pressure difference <=2% of the
  nominal Laplace pressure and covariance difference <=.005 of the initial
  covariance norm. The physical horizon and material parameters remain fixed.

Moment stability is a bounded shape diagnostic, not a complete surface-distance
norm. Record reconstructed volume, area, curvature fallbacks, pressure spread,
and extrema alongside it so unresolved geometry is visible.

## Dynamic restoring-force and frequency gate

Apply a **one-time initial-condition** volume-preserving ellipsoidal deformation
with principal factors `(exp(-epsilon/2), exp(epsilon), exp(-epsilon/2))`,
epsilon=.02, to the isolated drop. Then let the unmodified general solver evolve
it. No prescribed velocities, radius restoration or continuing analytic shape
constraints are allowed. Use R16 and record every base step for at least two
Rayleigh periods (297 steps at .001 s for the material above).

For the persistent-interface method, this one-time initialization must deform
both the material markers and the level-set interface into the same ellipsoid.
Leaving a spherical field around deformed markers would test an inconsistent
initial condition. The initial area, interface volume and energy baselines are
measured after this initialization; neither representation is reset thereafter.

The small-amplitude l=2 free-drop frequency is
`omega2 = sqrt(8*sigma/(rho*R^3))`, period approximately .1482 s. Use the signed
quadrupole of marker covariance `q=(2*Cyy-Cxx-Czz)/(2*trace(C))`, not kinetic
energy peaks (which have twice the shape frequency).

- Initial q must be positive and resolved (>0.01).
- By T/8, q must decrease by at least 5%: the force must be restoring.
- At least three alternating zero crossings and both positive and negative
  lobes are required. Frequency error <=10% from same-direction crossings.
- The first negative lobe must retain at least half the initial quadrupole
  amplitude. Report damping; this deliberately does not certify viscosity.
- All invariant gates remain active, with surface energy in the energy budget.

## Pool impact and preservation of the sigma-zero solver

The original narrow-tank impact was fixed before results: domain [.06,.06,.03] m, pool faces
[0,0,0]..[.06,.015,.03], drop centre [.03,.042,.015], R=.006, material above,
gravity [0,-9.81,0], closed wall mask63, dx=.00075 (R8), markers3, base_dt=.001,
max_particles2m, pressure_max_iterations256, max_substeps64, pressure tolerance
1e-5 and volume warning fraction .03. Run to >=.15 s, past the ballistic contact
estimate sqrt(2*(.042-.006-.015)/9.81), approximately .0654 s.

Keep initial drop/pool membership only as diagnostic tags. Record tagged-drop
centre/velocity before contact, first geometric contact with the pool, subsequent
tagged-drop penetration and pool-surface motion. Finite motion alone is not a
splash validation. Before calling the demonstration complete, require contact
within `2*dx/impact_speed + 2*base_dt` of the ballistic estimate, at least 10% of
the initially tagged drop below the original pool plane by the horizon, and the
usual physical invariant gates. A quantitative splash/rim-height claim requires
a separate spatial/time refinement and experimental comparison; .15 s completion
does not establish correct milk breakup or rebound.

That narrow-tank case failed and remains a failed reference. The separately
preregistered broad-pool configuration uses domain [.06,.06,.06] m, pool faces
[0,0,0]..[.06,.015,.06] and drop centre [.03,.042,.03], with all material,
gravity, radius, timestep, pressure, volume and physical acceptance parameters
unchanged. At R8 with three markers per axis it contains 3,513,856 material
particles, including 57,856 full-population drop tags, and requires max_particles
4,000,000. This is a wider rectangular pool, not a validated curved bowl or a
retroactive pass of the narrow-tank experiment. Its current validated impact
horizon is 0.15 s; the v20 0.30 s extension failed and is not claimed supported.

Run the unchanged sigma-zero manufactured/operator/APIC/rollback suite and the
.5 s gravity maze after the new method is frozen. Failure tests must retain
accepted position, velocity, affine state and clock, including nonzero-sigma
surface state/energy if a provisional capillary step is rejected.
The persistent field itself must also survive rejected trials byte-for-byte.
The separate late-rejection fixture first accepts a clean capillary prefix,
then lowers the private energy budget in test code only. It must reach the real
post-advection surface-energy check with an otherwise valid trial surface and
zero geometry flags, while retaining accepted marker, affine and level-set
bytes, physical clock/counters, interface-volume and surface diagnostics.
Terminal retries must preserve the same state. A separate one-substep cap
checks that an accepted partial base-step prefix remains readable and intact.
`last_substeps` is reported as attempted-base bookkeeping; total accepted
substeps and completed base steps are checked independently and exactly.

## Current retained evidence — 2026-09-08

Frozen v20 native source SHA256 is
`54125357ebc7d1c144c817ed242a0d516c01157efd3e6ed53e052dfa1872a072`.
Configuration ABI2/256 bytes and diagnostics ABI4/448 bytes are unchanged from
v19. All paths below are under `output/validation/capillary-20260907/`.

| Evidence | Result and bounded interpretation |
| --- | --- |
| `v20-nonimpact/report.json` | All 10 selected non-impact cases pass: flat, balanced, R8/R12/R16 geometry and static cases, R12 half-dt, R16 oscillation. This deliberately excludes the failed original narrow impact; it is not an 11-case full-suite pass. |
| `v20-r8-characterization/run-1/report.json` | All three strict R8 cases pass without the coarse static exception. Static/half-dt maximum speeds are 0.000231412/0.000222738 m/s; maximum Laplace errors 0.095505%/0.100027%. R8 Rayleigh frequency error is 7.81104%, within the original 10% bound. |
| `v20-broad-bowl-015/report.json` | Broad R8/M3 passes all original physical and PLS gates through 0.15 s, with 151 full-population samples. Contact is 0.066 s, tagged penetration 98.0676%, maximum independent interface-volume drift 0.383214%, and maximum CIC drift 0.507649%; warnings are zero. |
| `v20-broad-bowl-030/report.json` | **FAIL:** unresolved-interface flag65536 at accepted time 0.289415805833 s, 289 completed base steps. Requested 0.30 s was not completed. The accepted prefix and stop remain visible; there is no waiver or extrapolated long-horizon pass. |
| `v20-sigma-zero/report.json` | All 14 sigma-zero fixtures pass in each of three repetitions, including full 0.5 s maze, transfer, projection and rollback checks. |
| `v19-pls.jsonl`, `v19-pls-contract.jsonl` | All 28 independent PLS operator/contract groups pass, including both escape signs, locality, positive coverage/capacity, invalid inputs and the preregistered disagreement-telemetry controls. These do not waive an impact failure. |
| `v20-cache.jsonl`, `v20-rollback.jsonl` | Eight same-state cache groups and two late-rejection/accepted-prefix rollback groups pass. Rejected material, affine, phi, positive-tracer/radius and accepted diagnostic state remain intact. |

The v20 change is performance-only host reuse: accepted capillary fields may be
reused at the next substep or a pre-interface CFL retry, and final geometry may
reuse the unchanged second post-PLS area/volume scan. Arbitrary `build_grid`
calls, one-time IC replacement and provisional interface mutations invalidate
the cache; manufactured-pressure probes still force reconstruction. The
independent oracle compares complete same-state C/normal/area/volume/curvature/
method/disagreement arrays and masks byte-for-byte, not just aggregate values.
All 67 v19 encoded GPU kernels are identical in `v20-native/kernel-audit.json`.
This is not a claim of bitwise-identical independently evolved trajectories.

The broad 0.15 s v20 integration took 27.0031 s (509 accepted substeps), versus
28.4910/28.6907 s in the two retained v19 runs (507/510 substeps). This is only
an observed roughly 5–6% reduction, not a controlled robust speed benchmark and
not real-time execution. The failed v20 0.30 s attempt took 50.2426 s of native
advance time before stopping.

Earlier broad R8/M3 v19 runs passed 0.15 s twice and a separately registered
0.30 s extension (`v19-broad-bowl-controls/`, `v19-broad-bowl-extension/`). They
do not override the newer v20 extension failure. Broad R8/M2 failed at
0.0996476 s. Original narrow-tank v19 impact failed at 0.1268316 s; a separately
compiled diagnostic failed at a different accepted time and exposed occupied
material cells with no represented interface within the unchanged root-search
bound. Radius-limited PLS correction does not guarantee that arbitrarily thin
wall films are represented on the grid. Earlier narrow-tank and refinement
failures and the 2h/4h thin-gap curvature failures remain retained limitations.

The faster R6/M3 broad control completed 0.15 and 0.30 s, but **R6 was rejected**
because its independent oscillation frequency error was 10.1855%, exceeding the
unchanged 10% gate (`v19-r6-characterization/run-1/report.json`). No threshold
was widened and R6 is not offered as a qualified resolution. The separate
full-mass R6/R8 comparison in
`v19-r6-characterization/broad-r8-versus-r6-015.json` retains 151 matched epochs:
final tagged-drop centres differ by 0.54648 mm and tagged velocities by
0.03314 m/s. This is ungated morphology characterization, not a convergence
claim or a substitute for the failed R6 frequency test.

Compiler commands, all six native input hashes, independent harness hashes and
explicit `nvcc -M` dependency receipts are retained in
`v20-native/acceptance.build.json`. The unused copied R6 characterization binary
in that directory is explicitly marked as a v19-source build in
`UNUSED_R6_BUILD_PROVENANCE.md`; it is not v20 qualification evidence. Frozen
historical runners retain their original no-automatic-adoption labels. Current
release intent is explicitly experimental broad R8/M3, with the existing
fail-closed warning stop, not unrestricted scientific validation or a guarantee
of completion beyond the 0.15 s accepted horizon.

## Reproducibility and primary references

Every report records the exact executable and frozen source/header hashes,
compiler command/feature list, command lines, stdout/stderr, process exit and
timeout status, full trajectory and gates. A printed final JSON record is not
success if its subprocess subsequently fails. The cooperative GPU lock does not
pause unrelated clients; GPU scheduling remains explicit. Never run against a
live user session. Preserve failed runs and accepted-prefix evidence.

- [Basilisk static-drop test](https://basilisk.fr/src/test/spurious.c) demonstrates
  separate current, curvature, shape and refinement measurements. Its 2-D
  numerical results are not claimed as validation of this 3-D particle/grid code.
- [Basilisk capillary stability condition](https://basilisk.fr/src/tension.h)
  provides an explicit grid-scale capillary time bound. A resolved stable time
  step is necessary but does not make noisy curvature accurate.
- [Zhang, Zhou and Ding, JFM 2023](https://doi.org/10.1017/jfm.2023.252), equation1.1,
  states the free spherical-drop Rayleigh–Lamb spectrum used for the l=2 check.
- [Basilisk 3-D oscillation example](https://basilisk.fr/sandbox/jieyun/test/oscillation_3d_ebit.c)
  supplies an independent implementation of the spherical mode and viscous decay
  reference; no code or fitted constants from it are substituted into our solver.
