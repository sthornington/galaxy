# Three-dimensional liquids

This CUDA module evolves a single Newtonian liquid in SI units. Its first
scenes are a drop hitting a liquid-filled **rectangular tank**, a dam break,
and gravity-driven flow through a three-dimensional baffle maze. Material
samples carry fixed mass; pressure, viscosity, gravity and capillary forces
determine the physical velocity. Non-capillary configurations additionally
redistribute sample positions with the transport correction described below.

**Model status: experimental.** The previous reference source (`015da7b6…`) retains
the original capillary arithmetic and passes the balanced c0=20 impact's full
`0.15 s` native horizon with the original passing sample hash. The analytic
near-pair diffusion limit applies only to `sigma=0`; capillary cases retain
their original close-pair rejection limitation. Earlier source variants and
their failures below remain historical evidence. The immutable release
`3d4a34ca9fec-dirty-efdb7e64a139` now has its own `0.5 s` covered-maze browser
pass, including cleanup, with 1,605/9,400 samples inside the bottom bay and no
scientific warnings. Its full impact reaches `0.15 s` with clean physics and
rendering, but that harness remains failed because an external SIGTERM stopped
the server before cleanup; the sender is unknown. A separate impact lifecycle
check on the same persistent release passes, including cleanup. These are
separate records, not a rewritten full-impact harness pass. Deployment of this
exact immutable artifact to port 8080 is confirmed in the
[deployment record](../output/validation/liquid-deployment-20260907.json).

The current optimized source (`7b70bd41…`, immutable build
`3d4a34ca9fec-dirty-caf03b0ffa7a`) is **deployed on port 8080**. Its sigma=0 neighbor cache
and context-specific arithmetic pins match the reference's compared full-maze
fields, summaries and substep count at `0.5 s`; production measurements show
the maze improvement, not a milk/capillary speedup. Its immutable-release full
maze and instrumented impact browser tests also pass, including cleanup.
An earlier impact frame-wait timeout remains a separate failed report with
unknown cause; the successful rerun is not a claimed streaming fix. Bounded
acceptance and the authorized deployment are complete. The user now permits
automatic restarts for validated deployments, including discarding in-memory
runs; saved files remain intact. See the
[deployment receipt](../output/validation/liquid-performance-20260907/deployment-20260907.json)
and the
[performance ledger](LIQUID_PERFORMANCE.md) for exact evidence and limitations.

The covered maze uses `wall_mask=63`, `c0=80 m/s` and non-capillary transport.
It differs from the former open maze and remains a **gravity/inertial baseline
with capillarity neglected**, not validated water-wetting physics. Impact and
maze offer **Balanced only**; capillary drop retains the two measured reference
resolutions. Unsupported High maze previously failed, and High impact has no
full-horizon proof. These restrictions and bounded tests do not establish
general capillary stability, splash accuracy or good local sample spacing.

The gas is not discretized; ambient pressure defines zero gauge pressure.
There is no resolved air cushioning, entrained/compressed bubble model,
lubricating air film, dynamic contact angle, or solid deformation.
**Noncoalescing milk-drop rebound is not supported or claimed.** A splash or
rising jet is not evidence of air-film-mediated rebound. Approximate milk
parameters describe a Newtonian demonstration, not certified milk rheology.
The first impact geometry is a tank, not a bowl.

For the current optimization baseline, numerical A/B requirements and safe
deployment constraints, see the [liquid performance ledger](LIQUID_PERFORMANCE.md).

## Pressure, viscosity and integration

The solver uses weakly compressible smoothed particle hydrodynamics (WCSPH),
following the free-surface approach of
[Monaghan (1994)](https://doi.org/10.1006/jcph.1994.1034).
The three-dimensional Wendland C2 kernel has support `2h`, where
`h=smoothing_length_ratio*spacing`. Density evolves from continuity, not
an uncorrected density sum that loses support at a free surface:

```
rho_dot_i = sum_j m_j (v_i-v_j) dot grad_i W_ij + density_diffusion
p_i = rho0*c0^2/7 * [(rho_i/rho0)^7-1]
a_pressure_i = -sum_j m_j (p_i/rho_i^2+p_j/rho_j^2) grad_i W_ij
a_visc_i = sum_j [4*nu*m_j/(rho_i+rho_j)] *
    [(r_ij dot grad_i W_ij)/(r_ij^2+(0.01*h)^2)] * (v_i-v_j)
```

Pressure and physical laminar viscosity are pairwise linear-momentum
conservative; the non-capillary transport correction is not exactly pairwise
conservative. Position, velocity and density advance together with three-stage
SSPRK3. Every provisional stage rebuilds neighbor and wall state. Its
imaginary-axis stability interval avoids Heun RK2's acoustic-wave growth.
Particle masses never change; particles are neither created nor deleted.

Numerical regularization is explicit rather than hidden in material values:

- Approaching pairs have a small Monaghan acoustic viscosity, `alpha=0.01`.
  Its approximate extra kinematic viscosity is `alpha*c0*h/10`, which can
  exceed physical water/milk viscosity at coarse resolution. Coarse splash
  damping is therefore not a quantitatively certified material prediction.
- In capillary configurations, a symmetric tensile correction adds repulsion proportional to
  `0.2*(W(r)/W(dx))^4` only for negative EOS pressure. It changes a discrete
  tensile force; it does not clamp density or set pressure to zero.
  See [Monaghan (2000)](https://doi.org/10.1006/jcph.2000.6439).
- Acoustic density diffusion uses `delta=0.1` and the linear-field correction
  discussed by [Antuono et al. (2012)](https://www.sciencedirect.com/science/article/pii/S0010465512002342).
  Its pair vector is `2*(rho_i-rho_j)*r_ij/r_ij^2-grad(rho)_i-grad(rho)_j`,
  contracted with the kernel gradient and multiplied by `delta*c0*h*V_j`.
  Guarded first-order moment inverses estimate the density gradients. Thus
  a linear hydrostatic gradient is not spuriously diffused merely because a
  kernel meets a boundary. This regularizes numerical density/volume while
  preserving each material mass.

### Near-coincident density-diffusion limit

For `sigma=0` only, the pair contraction is evaluated before dividing by squared separation. For
the radial Wendland kernel, with `d=x_i-x_j`, `r=|d|` and `g_i=grad(rho)_i`:

```
grad_i W_ij = F(r)*d
F(r) = -105/(16*pi*h^5) * (1-r/(2*h))^3       for 0 <= r < 2*h
[2*(rho_i-rho_j)*d/r^2 - g_i-g_j] dot grad_i W_ij
    = 2*(rho_i-rho_j)*F(r) - (g_i+g_j) dot (F(r)*d)
```

`F(0)` is finite. This form is algebraically equivalent for nonzero separation
and supplies the exact continuous limit at coincidence; it does not invent a
minimum distance or clamp positions, density or pressure. At equal densities,
coincident sites have zero pair diffusion; unequal densities retain a finite
dissipative exchange. The pressure and viscosity force formulas are unchanged.

**Capillary branch limitation:** when `sigma>0`, the source preserves the
original diffusion arithmetic/order and the original `r<1e-5*spacing` rejection
guard. The complete singularity correction is therefore **not** implemented
for near-coincident capillary samples. A global application of the equivalent
contraction changed the dynamic impact trajectory enough to cross the strict
density-warning limit; mathematical equivalence does not imply bitwise or
trajectory equivalence in this sensitive FP32 discretization. No sound-speed
or validity-threshold change was adopted to hide that failure.

This corrects an implementation rejection, not a proven clumping cure. The
previous code rejected fluid pairs closer than `1e-5*spacing` before evaluating
the removable expression. In the failed balanced maze at `0.443991 s`, samples
3883 and 4354 were `1.33039845407e-8 m` apart (13.30398 nm), below that fixture's
15 nm cutoff, with equal finite density `999.97113 kg/m³`. The
[instrumented failure](../output/validation/liquid-maze-final-failure-20260907.txt)
identifies this invalid-evaluation path; the earlier generic state/density
error did not establish that those positions or densities were nonfinite.

A dedicated [exact-coincidence GPU fixture](../output/validation/liquid-coincident-pair-20260907.txt)
checks actual finite force/density rates, exchange symmetry/dissipation, fixed
mass and uncorrected resultant force, alongside 504 contraction probes. It is
a local regression, **not a completed maze-horizon or fresh-suite certificate**.
This fixture concerns the non-capillary analytic branch, not removal of the
capillary guard. Current-build full browser horizons must complete before
delivery is claimed.

The independent [failed-state spacing audit](../output/validation/liquid-maze-final-failure-20260907.failure.spacing.json)
finds 666 of 9,400 fluid sites with a nearest neighbor closer than `0.1*spacing`;
median nearest separation is `0.4954*spacing`, and there are no exact coincident
sites in that dump. Thus finite equations and exact total mass do not imply
good local quadrature spacing. Final native reports now include
`minimum_pair_spacing_ratio`, `close_pair_particles` (nearest separation below
`0.1*spacing`) and `coincident_pairs`. These disclose distribution quality;
they are not a fitted new pass threshold or evidence that the analytic-limit
change repairs under-resolved sample distributions.

### Non-capillary sample transport

With `sigma=0`, sample positions use a Fickian concentration-gradient
redistribution instead of the short-range tensile stress. The continuum
chain-rule correction follows the transport-velocity derivation in
[Adepu and Ramachandran (2022), equations 10 and 18](https://arxiv.org/html/2106.00756v2):

```
w_i = constrained(-2*h*max_j|v_j| * sum_j V_j grad_i W_ij)
x_dot_i = v_i + w_i
rho_dot_i = original_continuity_and_diffusion + w_i dot grad(rho)_i
v_dot_i = original_physical_and_acoustic_forces + (w_i dot grad) v_i
```

The same guarded, fluid-only moment inverse used for density diffusion makes
the added field derivatives exact for affine fields on valid neighborhoods.
All three RK stages recompute their own transport and derivative corrections;
rejected trial stages do not contaminate accepted warning history. An additional
step restriction is `dt <= 0.25*spacing/max|w|`.

Actual exposed samples have zero shift. Adjacent interior samples are constrained
to the common tangent space of nearby exposed-surface normals and wall normals.
An orthonormal basis enforces these constraints simultaneously: opposite
normals define the same plane, two independent normals leave a line, and three
leave exactly zero shift. This avoids a cancelling averaged normal and does
not reflect, clamp, or replace the physical liquid velocity. A nonzero admissible
shift without a valid derivative reconstruction produces warning flag `1024`.

The exposure test is a raw color-gradient/empty-cone variant, not an exact
reproduction of the paper's smoothed-normal detector. The additional weighted
short-range shifting term is omitted: a CPU lattice audit found it worsens
transverse modes for this particular Wendland stencil. Plain shifting is not
claimed unconditionally stable either. Its scale uses absolute maximum speed,
so the discrete regularization is frame-dependent. Fixed sample mass alone
does not prove local volume accuracy or exact momentum conservation; boosted
freefall and a nonuniform, jittered-cloud momentum fixture explicitly test the
redistribution path. Capillary configurations retain material advection
without this position redistribution.

Consequently, transported sample positions represent quadrature locations,
not exact material-tracer trajectories: `x_dot` is not the streamed physical
velocity `v`. In the covered-maze candidate at `0.5 s`, final maximum physical
speed is `1.16885 m/s`, final maximum transport speed is `1.23763 m/s`, and the
largest transport speed recorded during the run is `2.86377 m/s`. These are
separate quantities; transport is not additional physical liquid momentum.
The transport correction and numerical dissipation require their own accuracy
and resolution checks beyond a finite, warning-free trajectory.

At the stock resolutions, the approximate acoustic-viscosity contribution is
`2.25e-5 m^2/s` for the impact (`h=1.125 mm`, `c0=20 m/s`) and
`1.8e-4 m^2/s` for the covered maze (`h=2.25 mm`, `c0=80 m/s`). These exceed the configured
physical viscosities `2e-6` and `1e-6 m^2/s`, respectively. Resolution and
regularization sensitivity are required before treating splash damping or
maze transit time as quantitative material predictions.

## Walls and geometry

Stationary samples fill at least `2h` of enabled walls. The hydrostatic ghost
construction is inspired by
[Adami, Hu and Adams (2012)](https://doi.org/10.1016/j.jcp.2012.05.005),
but uses **pair-local one-sided states**, not an average that can mix
disconnected fluid pressures across a thin baffle. With `n` the actual solid
face/corner normal pointing into the liquid, stationary-wall states are:

```
rho_R = rho_i; V_R = spacing^3
p_R = p_i + rho_i*g dot (x_wall-x_i)
v_R = -v_i
p_average = (p_i+p_R)/2
a_wall_pressure = -sum_R m_R*[2*p_average/(rho_i*rho_R)+T_iR]*grad_i W_iR
a_wall_acoustic = -sum_R 2*V_R*c0*|grad_i W_iR|*(v_i dot n)*n
```

The compressive acoustic reaction follows the reflected normal Riemann-state
construction described by
[Zhang, Hu and Adams (2017)](https://doi.org/10.1016/j.jcp.2017.01.027)
and the [SPHinXsys wall implementation](https://github.com/Xiangyu-Hu/SPHinXsys/blob/master/src/shared/particle_dynamics/fluid_dynamics/fluid_integration.hpp).
`T_iR` is the same negative-pressure tensile regularization used for fluid
pairs. Signed pressure is essential: zero gauge pressure is atmospheric
reference, not a vacuum/cavitation cutoff. Clipping wall pressure while
retaining reflected continuity caused the previous pool-corner runaway.
Omitting the ghost's tensile stress separately broke constant-pressure balance.
The acoustic force acts along the same wall normal as its velocity jump;
its mechanical power is nonpositive for every pair. Pair-local ghost velocity also supplies
the no-slip viscous/continuity interaction. It is not a reflected physical
particle velocity. Fixed walls exchange momentum with the liquid; isolated
momentum tests disable them. No position clamp or manufactured rebound is used.

The origin is the lower corner and **y points up**. Fluid bounds are region
faces; centers occupy the global lattice `(index+0.5)*spacing`. Obstacles and
upper exterior walls have physical faces
`spacing*ceil(ideal_face/spacing-0.5-1e-9)`. Ideal faces are computed in double
precision before conversion to particle precision. Seeding, penetration
checks and exported geometry use these same snapped faces. Geometry therefore
has a disclosed sub-spacing approximation; an unsnapped ideal plane must not
incorrectly reject a particle outside the actual wall lattice.

Exterior face bits are `xmin,xmax,ymin,ymax,zmin,zmax`; a top-open tank uses
`wall_mask=55`. The current maze uses all six exterior walls (`wall_mask=63`),
including a liquid-containing lid. The unmodeled headspace remains at ambient
pressure, a vented/ambient-gas approximation rather than a sealed compressible
gas calculation. No resolved vent or gas phase is claimed. The earlier open-top
maze remains a distinct historical fixture, not a pass for this new boundary
condition. Both maze layouts have four horizontal slabs centered at normalized
heights `0.80,0.60,0.40,0.20`, each with ideal thickness
`max(3*spacing,0.035*Ly)`. Successive openings are `x>0.72Lx`,
`z<0.28Lz`, `x<0.28Lx`, and `z>0.72Lz`, requiring turns along both
horizontal axes. `lab_liquid_geometry` returns the four snapped obstacle
AABBs; the renderer must draw those same boxes.

Disabled exterior faces are genuinely open: side-wall samples stop at an
open rim, contact normals use the finite rim edge, and an ejecta sample above
the rim is not tested against an imaginary infinite side wall. Escape beyond
the separate padded computational domain remains a terminal error. CPU probes
distinguish above-rim non-contact, actual side-wall penetration, and grid escape.

For downward vertical gravity, hydrostatic initialization integrates the EOS:
`rho(y)=rho0*[1+6*g*(resolved_surface_y-y)/c0^2]^(1/6)`. Initial masses use
that density times lattice volume. A sphere can start with Young–Laplace
pressure `2*sigma/R`; this is only an initial condition, never an enforced
radius or ongoing analytical pressure constraint.

## Surface tension and its limits

Capillarity uses smoothed normals and a first-order curvature correction
inspired by [Blank, Nair and Pöschel (2024)](https://doi.org/10.1017/jfm.2024.410).
Their method uses an incompressible solve and a different free-surface pressure
operator. This implementation does not copy their empirical multiplier or
claim to reproduce their complete scheme.

Let `g_i=sum_j V_j*grad_i W_ij` point into the liquid. Neighbor smoothing
provides reliable outward unit normals `n_i`. On reliable normal samples:

```
M_i = sum_j V_j*(x_j-x_i) tensor grad_i W_ij
K_i = sum_j V_j*(n_j-n_i) dot (M_i^-1*grad_i W_ij)
a_capillary_i = (2*sigma*K_i/rho_i)*g_i
```

For an outward spherical normal, `K=2/R`, so acceleration points inward.
The dimensions are `(N/m)*(1/m)*(1/m)/(kg/m^3)=m/s^2`. A determinant guard
relative to the cubed matrix trace prevents unbounded inverses; unresolved
surface patches are explicitly flagged.

Unit normals extend deeper than the curvature-sampling layer to provide
derivative support. Reliable curvature samples require `|g|>0.01/h` and
Shepard support `sum V_j W_ij<0.97`. A local Shepard reconstruction extends
their curvature to every fluid target with such neighbors, including the
inner interface band. The raw-gradient force is not masked by those sample
criteria: doing so left pressure unbalanced even with exact constant curvature.
An active curvature sample without valid reconstruction support sets
`CURVATURE_UNRESOLVED=128`; unused bulk sites without interface support do not.
This classification is not a proof that arbitrary under-resolved interfaces
have valid curvature. Accepted RK stages retain unresolved-curvature warnings;
rejected trial stages do not pollute accepted-state history. No analytical
radius, fitted sigma, or global resultant-force subtraction is used.

The factor two matches the liquid-only pressure discretization. Constant
density and pressure give `a_pressure=-(2*p/rho)*g_i`, so the discrete
operators balance at `p=sigma*K` on the same particle geometry. Force uses
the raw gradient for this balance; smoothing estimates curvature only.
Equivalently, a symmetric planar interface has
`integral_liquid |grad c| dn=1/2`, so its liquid-side delta must be doubled.
This is not an exact finite-curvature correction. Axis-aligned discrete planar
integration gives `0.978896*sigma` at `h/dx=1.3` and `1.000619*sigma` at
`h/dx=1.5`.

Corrected CSF is **not exactly discrete-momentum-conservative**. Curvature
and quadrature errors can give a nonzero resultant. No global mean force is
removed. Static pressure, shape, spurious currents, raw momentum drift and
spatial refinement must all be measured; an initial Laplace pressure is not a
pass. Exact angular conservation and quantitative thin-jet breakup are not
claimed. Wall normal support uses stationary samples, but no calibrated
adhesion/contact-angle model exists; wetting predictions are outside the
validation envelope. Finite wall padding can influence smoothed normals near
contact lines. Isolated-drop pressure gates therefore exclude walls.

An earlier normalized pair-force polynomial was rejected after an independent
lattice-Hessian check exposed unstable transverse modes despite exact pair
momentum. A symmetric surface-stress variant also failed tensile-stability
tests. Neither rejected operator remains active. Their failures were not
hidden by pressure clipping or by fitting sigma to EOS-only pressure.

## Time, resource bounds and errors

`advance(steps)` requests intervals of `base_dt_s`, subdivided by the minimum:

```
acoustic:      CFL*h/(max local sound speed+2*(max physical speed+max shift speed))
acceleration:  CFL*sqrt(h/max acceleration)
viscosity:     0.125*h^2/(nu+0.001*c0*h)
capillary:     0.25*sqrt(rho0*h^3/(2*pi*sigma))
transport:     0.25*spacing/max shift speed
```

Every stage is checked against its own limits. Finite provisional density or
wall excursions retry with a smaller timestep while preserving the valid
original state. Exhausted retries or insufficient `max_substeps` halt visibly
at the actual completed prefix; no oversized step satisfies a requested
cadence. A failed run does not silently restart or reset its clock.
After a failed advance, reductions are refreshed from the accepted current
state. If that refresh fails, `TELEMETRY_INVALID=512` makes the diagnostics API
return an error; the accepted-prefix clock remains meaningful, but stale
field reductions must not be presented as current measurements.

Allocation is bounded to 500,000 total fluid plus wall particles, two million
neighbor cells, and twenty million initialization candidates. Particle,
force, sampling and CUB radix-sort buffers are allocated at creation.
Cells store canonical indices. A neighbor cap is a visible error, not silently
omitted forces. CUDA resources belong to the handle and its private stream.

Escape from the padded domain, penetration beyond `0.15*spacing`, nonfinite
state, or density outside `[0.5,1.5]*rho0` is terminal. Density error above
2% and Mach above 0.1 are earlier warnings. Warnings latch for the run; physical
extrema describe the latest published state. Diagnostics include time, base
steps, substeps, four timestep bounds, mass, momentum, center of mass, kinetic
energy, pressure/density extrema and neighbor/cap counters.

## Reproducible numerical harness

Ordinary library builds exclude the opt-in standalone harness. On a CUDA host,
choose its architecture and build:

```sh
nvcc -std=c++17 -O2 -arch=sm_121 -DLAB_LIQUID_TEST_MAIN \
  crates/sim-lab/native/liquid.cu -o /tmp/galaxy-liquid-tests
/tmp/galaxy-liquid-tests freefall 100 .0015 .0001
/tmp/galaxy-liquid-tests hydrostatic 1000 .0015 .0001 0 .000002 20 1.5
/tmp/galaxy-liquid-tests momentum 100 .0015 .0001 .05 .000002 10 1.5
/tmp/galaxy-liquid-tests geometry 1 .0015 .0001
/tmp/galaxy-liquid-tests step_limit 1 .0015 .0001
/tmp/galaxy-liquid-tests laplace 1500 .0005 .0001 .05 .000002 10 1.5
/tmp/galaxy-liquid-tests catalog_impact 600 .00075 .00025 .05 .000002 20 1.5
/tmp/galaxy-liquid-tests catalog_maze_covered 2000 .0015 .00025 0 .000001 80 1.5
```

Arguments are case, base-step count, spacing, base dt, optional surface tension,
physical viscosity, sound speed and h/spacing. JSON records expose measured
outcomes. Free-fall and isolated momentum cases gate conservation; every case
gates fixed material mass. Other measurements are not automatically acceptance
passes merely because the process exits successfully. Halve dt at equal
physical duration for temporal refinement; decrease spacing for spatial
refinement. An impact run must continue past contact, and maze acceptance must
show material reaching below the last baffle. Unexecuted or failing cases must
not be described as passed.

The isolated Laplace case requires all of: interior pressure error below 10%,
maximum speed below `0.005 m/s`, RMS radius drift below 0.5%, resultant momentum
drift below `1e-7 kg m/s`, and no unresolved-curvature flag. Hydrostatic gates
are speed below `0.01 m/s` and maximum material displacement below `0.25*dx`.
Free-fall gates are center-of-mass position error below `1e-6 m` and momentum
error below `1e-7 kg m/s`; the mass relative-error gate is `1e-12`.

The harness records first-warning time on an accepted state (negative means
none). Add `until_warning` after the optional h/spacing argument to stop at the
first completed base interval containing a warning. Full characterization
intentionally continues warnings; the interactive API pauses instead. For
wall scenes, ballistic center-of-mass/momentum errors in raw output are **not**
conservation failures: fixed walls supply external forces.

For an acceptance run rather than raw characterization, use:

```sh
python3 scripts/validate-liquids.py
# A bounded subset is explicitly labeled as such in the report:
python3 scripts/validate-liquids.py --case impact --case maze
python3 -m unittest discover -s tests -p 'test_liquid_runner.py'
```

The runner builds a uniquely located native harness, records source/binary
hashes, preserves measurements and stderr after every case, and returns failure
for any warning, incomplete physical horizon, or failed numerical gate. Impact
must reach `0.15 s`; the maze must reach `0.5 s` with at least 1% of its samples
inside the resolved tank below the final baffle. The numerator excludes x/z
overflow and samples below the floor; all fluid samples remain in the
denominator. For the transport branch this is a quadrature/mass-distribution
gate, not an exact material-tracer transit test. A transient warning is a failure even if final density
has recovered. The same `2%` density and `0.1` Mach limits apply throughout;
static-drop criteria are unchanged. Reported process wall time includes CUDA
initialization and final sampling and is not an isolated integration benchmark.
Cooperating science runners share a lock; this does not pause other simulations.
Run only in an exclusive GPU window. Browser/API event tests are documented in
[the studio browser-test guide](../tests/browser-smoke/LAB.md).

## Measured repair candidates — 2026-09-07

The following native runs use the catalog capillary configurations, the balanced
impact parameters, and separately identified open/covered maze candidates.
Applying the unchanged capillary/impact acceptance limits to the saved
measurements passes those three cases. Those runs reach 600 base steps / `0.15 s`, report
zero warning flags and no first-warning epoch, and preserve reported material
mass exactly.

| Case | Measurements at the required horizon | Result |
| --- | --- | --- |
| Catalog capillary balanced, R/dx=16, dx=0.5 mm | 17,256 particles; pressure 13.46708 vs 12.5 Pa (+7.7366%); max unwanted speed 0.00320374 m/s; momentum drift 5.42385e-9 kg m/s; RMS radius drift -0.009300%; density deviation 0.013626% | Pass unchanged pressure, current, shape and conservation gates through 0.15 s |
| Catalog capillary high, R/dx=24, dx=1/3 mm | 57,856 particles; pressure 13.12265 vs 12.5 Pa (+4.9812%); max unwanted speed 0.00351445 m/s; momentum drift 3.52960e-8 kg m/s; RMS radius drift -0.005981%; density deviation 0.013733% | Pass the same gates through 0.15 s; two resolutions are not a general convergence certificate |
| Stock balanced impact, dx=0.75 mm, c0=20 m/s | 66,176 fluid + 72,348 wall samples; 11,586 substeps; final density deviation 0.191891%; max speed 0.930808 m/s; Mach 0.0465404; max particle displacement 0.0413541 m | Pass warning-free native stability through 0.15 s, not quantitative splash shape or wetting |
| Previous open maze, sigma=0, dx=1.5 mm, c0=40 m/s, wall_mask=55 | First warning at 0.0445 s; density deviation 2.05680%; flag 16; no samples below final baffle | Fail; distinct historical fixture, not the selected covered configuration |
| Earlier covered candidate, sigma=0, dx=1.5 mm, c0=80 m/s, wall_mask=63 | 0.5 s / 2,000 base steps / 77,088 substeps; 9,400 fluid + 68,157 wall samples; 1,651 fluid samples (17.56%) inside tank below last baffle; final density deviation 0.0655532%; Mach 0.0146107; flags 0, no first warning, exact reported mass | Historical candidate pass; a subsequent pre-correction binary failed at 0.443991 s; current scoped-release result is separate below |

Raw commands and measurements are retained in
[balanced capillary](../output/validation/liquid-catalog-capillary-20260907.jsonl),
[high capillary](../output/validation/liquid-catalog-capillary-high-20260907.jsonl),
and [impact/maze candidates](../output/validation/liquid-normal-damping-20260907.jsonl).
The last artifact also records a non-catalog `c0=160 m/s` maze that still fails
at about `0.0825 s`; increasing sound speed alone did not repair that open fixture.

The [covered-maze evidence](../output/validation/liquid-covered-intersection-20260907.json)
records the new `catalog_maze_covered` command, output and canonical sample hash
`b90f85a7056b1c53`. The solid lid, `c0=80 m/s` and constrained non-capillary
transport branch are explicit model choices, not a claimed validation of the
original open maze. A subsequent pre-correction production-math failure
superseded that candidate; the current scoped release has its own pass below.
The 17.56% historical passage count includes only samples within the
resolved x/z walls and at/above the floor, below the last snapped baffle face;
exterior overflow cannot satisfy this gate. Final maximum physical speed is
`1.16885 m/s`; transport speeds are reported separately above. The artifact's
outer `wall_time_seconds` is a tool-poll duration, **not simulation timing**.
No covered-maze throughput claim or final immutable-source attestation follows
from that field. Browser checks were held at that pre-correction stage;
higher-resolution impact/maze remain unsupported.

The [causal-evidence manifest](../output/validation/liquid-causal-evidence-20260907.json)
records binary hashes, signed uniform-wall-pressure cancellation, bounded
neighbor rejection and CPU wall-damping power probes. It explicitly identifies
these runs as candidate evidence, **not a final release-source attestation**.
Some characterization runs overlapped on the GPU, so their durations are not
isolated performance measurements. The pre-correction suite's two maze failures
and held browser checks remain historical evidence; the later scoped release
was tested independently. The earlier failures below remain historical evidence,
not the current capillary/impact acceptance result. Splash morphology,
oscillation frequency, wetting, dissipation sensitivity and air-film rebound
are still unvalidated.

The balanced impact subsequently passed the real CUDA→HTTP/WebSocket→WebGL2
browser harness through `0.15 s` on an isolated source-built candidate. All
66,176 fluid records remained present; every accepted batch was journaled, and
latched scientific warnings, step caps and wall violations remained zero.
The 2,176 initially tagged drop particles moved from mean height `0.042 m` to
`0.0114854 m`; 2,091 reached the initial pool level, and 1,558 initially pool
particles were observed above the initial surface plus two spacings with upward
velocity. Captures show contact, a crater/raised rim and a later central jet.
These are operational motion checks, not validated splash morphology or
air-film rebound. The complete run took `314.137 s` including software graphics,
API orchestration and captures; summed native advance was `112.0841 s`.
This is not real-time fluid performance or a Mac display-FPS measurement.
[Raw per-batch diagnostics, config and results](../output/validation/liquid-browser-impact-20260907/result.json)
and [final surface capture](../output/validation/liquid-browser-impact-20260907/drop-impact-balanced/final-surface.png)
are retained. The test session was stopped. Its older compiled preset text
still states the superseded startup failure; the source description is fixed,
but the tested binary was not replaced during the run.

### Resolution restrictions and historical pre-correction maze failures

For this delivery, impact and covered maze offer Balanced only. High impact is
withheld because no full-horizon proof has been completed; it is not recorded
as a passed or a demonstrated failed physical run. The isolated capillary drop
offers both Balanced and High, matching its measured reference configurations.

The [frozen-source suite](../output/validation/liquids-final-20260907/report.json)
records the high-maze failure: native exit code `2` at `t=0.303592 s`,
before the required `0.5 s`. Its error reports a nonfinite state or density
outside `[0.5,1.5]*rho0`; the exact triggering field/stage is not yet diagnosed.
The retained diagnostic prefix (`rho=999.344..1000.85 kg/m³`, `vmax=1.36717 m/s`,
`flags=0`) is not evidence that the rejected advance succeeded. No final
measurement JSON or full-horizon passage proof was produced. The high
configuration is therefore withdrawn from offered resolutions, not accepted
by weakening guards.

That pre-correction Balanced covered maze also exits `2` at `t=0.443991 s` with the same
state/density-range error, no final measurement JSON, and printed accepted-prefix
values `rho=998.968..1002.56 kg/m³`, `vmax=0.902142 m/s`, `amax=504.886 m/s²`,
`flags=513`. The later instrumented balanced run identifies the near-pair
diffusion cutoff described above; the high run's generic error alone does not
prove the same triggering pair. Finite prefix values did not establish
successful continuation. The completed pre-correction 19-case suite has **17 passes and two
maze failures**, not 18 or 19 passes. The earlier candidate's 0.5 s result is
preserved but is not a certificate for this frozen production-math binary.
At that point, browser testing and deployment were held. The scoped immutable
release's later measured result below supersedes that hold, not the historical
failure record.

### Scoped implementation and rejected global rewrite

The [global analytic-rewrite suite](../output/validation/liquids-analytic-final-20260907/report.json)
(`6c2cf876…`) completed **18/19**, not 19/19: balanced maze and both capillary
reference cases passed, but c0=20 impact first raised density flag 16 at
`0.129333261582 s`. Its later base-boundary density deviation was 1.68349%,
which does not erase that transient warning. A separate
[c0=30 diagnostic](../output/validation/liquid-impact-c30-20260907.txt) also failed
at `0.11993016591 s` (density flag 16); c0=30 was **not adopted**.

The [scoped candidate manifest](../output/validation/liquid-scoped-candidate-20260907.json)
identifies source `015da7b6c3438ded1db3c209877b50ed3aac556856b77c7444fa3a07e9a3844b`.
Its [full c0=20 impact](../output/validation/liquid-impact-scoped-20260907.txt)
completes `0.15 s`, 600 steps and 11,586 substeps with flags 0, no first warning,
exact reported mass, final density deviation 0.191891% and Mach 0.0465404.
Canonical sample hash `1a36aa87e6ac52b7` matches the original full-horizon passing
impact, not merely its initial prefix. This is a bounded native regression;
it does not establish general capillary robustness. Minimum pair separation
was 0.08347 nominal spacing, with four samples below 0.1 spacing and no exact
coincidences.

The scoped non-capillary short comparison is clean but **not bitwise equal**
to `6c2cf876…`. That prior source's 0.5 s maze (1,639/9,400 samples in the bottom
bay) is therefore separate evidence. The current immutable maze's own full
browser result is recorded below. Historical
17/19 and 18/19 failures are retained; no all-suite pass is claimed for the
source by combining results from different arithmetic branches.

### Tested immutable release — 2026-09-07

Release `3d4a34ca9fec-dirty-efdb7e64a139` contains native `liquid.cu` SHA-256
`015da7b6c3438ded1db3c209877b50ed3aac556856b77c7444fa3a07e9a3844b`.
The release is paired and unchanged by this post-test documentation update.

| Actual CUDA-to-WebGL check | Measured result | Outcome |
| --- | --- | --- |
| Covered maze, Balanced | 0.5 s / 2,000 steps / 76,651 substeps; 1,605/9,400 samples (17.0745%) inside resolved tank below the last baffle; final density deviation 0.0566542%, Mach 0.0158577, exact reported mass; no warnings, flags, caps or wall violations | Full harness pass, no rendering errors, owned session stopped |
| Impact, Balanced, full horizon | 0.15 s / 600 steps / 11,586 substeps; all 66,176 samples; final density deviation 0.191891%, Mach 0.0465404, exact reported mass; no scientific or rendering errors | Physics/rendering horizon reached; **overall harness failed** when server SIGTERM prevented cleanup |
| Impact, separate persistent-service lifecycle | 66,176 → 128 → 66,176 samples without changing paused time, steps or mass; reconnect; exactly one 0.00025 s step; PNG capture | Pass including HTTP stop and stopped-state evidence |

Raw reports: [maze](../output/validation/liquid-browser-scoped-maze-20260907/result.json),
[full impact, retained failure](../output/validation/liquid-browser-scoped-final-20260907/result.json),
and [impact lifecycle](../output/validation/liquid-browser-scoped-lifecycle-20260907/result.json).
The signal sender is unknown; no application-crash cause is inferred.
The maze counts only x/z-interior samples above the resolved floor and below
the final baffle, not overflow. The tagged impact drop descends from mean
y=0.042 m to 0.0114854 m; 1,553 initially pool samples rise above the original
surface plus two spacings. These motion checks are not calibrated splash or
material-tracer/transit validation.

Software-Chromium orchestration and captures took 276.054 wall seconds for the
maze and 298.699 for impact. The scenes are slow-motion computation, not
real-time fluid simulation; these are not native-only timings or Mac FPS.
Actual images show the impact crater/jet and liquid on successive maze baffles,
but visibly coarse surfaces remain. Air-film bounce, wetting, optical accuracy
and good local quadrature spacing are still unvalidated.

The [compiled-kernel audit](../output/validation/liquid-scoped-kernel-audit-20260907/README.md)
finds 20/21 scoped kernels identical to the original passing capillary source
in normalized PTX, encoded SASS and kernel constant data; only `forces<false>`
differs. This is strong capillary-path containment evidence, not host-control
or arbitrary-trajectory equivalence. The sigma=0 pipeline differs from the
global-rewrite reference and is **not claimed equivalent**. Its separate full
browser run is therefore essential. The original capillary near-pair guard
remains a limitation.

The [runtime report](../output/validation/liquid-runtime-final-20260907/report.json)
passes all 12 memcheck/initcheck/synccheck probes, two Rust GPU interoperability
tests and three short production benchmarks. Final portable verification
passes 52 Rust CPU tests, 50 Node tests, 26 Python tests and strict Clippy.
Neither short runtime checks nor prior 17/19 and 18/19 source suites are
relabeled as a single current-source all-physics-suite pass.

## Previous-release acceptance and failures

On 2026-09-06, the frozen corrected-CSF/pair-local-wall method produced the
following physical-horizon checks. The three historical full-horizon runs
overlapped on the GPU; their wall-clock durations are not performance
measurements. Final finite-rim and safety checks ran serially.

| Case | Horizon | Measurements | Interpretation |
| --- | --- | --- | --- |
| Isolated sphere, R/dx=16, c0=10 | 0.15 s | Pressure 13.5541 vs 12.5 Pa (+8.43%); max current 0.0492232 m/s; momentum drift 1.05918e-7 kg m/s; RMS radius drift 0.1005%; support flags 0; exact material mass | **Fails** current and momentum gates; capillarity remains experimental |
| Impact, dx=0.75 mm, c0=10 | 0.15 s | 66,176 fluid + 74,616 wall samples; density error 3.7422%; final Mach 0.09746; flags 48; exact mass | Completed past contact, but density/Mach warnings latched; not UI-reachable completion under warning auto-pause. Revised c0=20 likewise fails, as recorded below |
| Impact, dx=0.75 mm, c0=20 | First warning 0.000912697552 s | Density flag 16 before physical contact; at 0.001 s, density error 3.4340% and speed 1.0573 m/s | **Fails** the interactive validity guard during initialization relaxation; raising sound speed did not validate this capillary/contact-support case |
| Gravity-only maze, dx=1.5 mm, c0=40 | 0.5 s | 9,400 fluid + 63,864 wall samples; 2,331 fluid samples below final baffle; final density error 0.4184%; final Mach 0.02647; flags 16; exact mass | Finite passage through all four baffles, but an earlier density warning latched; not a warning-free UI trajectory |
| Final finite-rim maze, same dx/c0 | First warning 0.0415263347431 s | 9,400 fluid + 62,217 wall samples; at 0.04175 s, density error 4.3378%, Mach 0.03829, no material below last baffle | **Fails** the interactive density guard near the first baffle; not a working full-maze showcase |

The unchanged isolated-sphere limits were not relaxed to accept a visually
plausible droplet. Earlier R/dx=8 and 12 runs of the preceding curvature-support
variant had approximately 20.1% and 10.01% mean-pressure errors; they are not a
convergence certificate for the final variant. Rayleigh-frequency, contact-angle,
quantitative splash-height and air-film rebound gates remain unvalidated.

The c0=20 characterization later stopped at 0.0816611 s because its old
infinite-plane wall check incorrectly classified ejecta above the open rim as
wall penetration. The finite-rim geometry bug was subsequently corrected and
covered by CPU probes. That correction does not excuse or remove the genuine
sub-millisecond density warning, and that release did not complete the 0.15 s
revised-impact acceptance horizon. The tabulated full impact/maze trajectories predate the
finite-rim correction; they remain historical characterization, not final
geometry acceptance certificates.

That release's safety and bounded regression results:

| Check | Measured outcome | Gate |
| --- | --- | --- |
| Free fall, 0.01 s, dt=0.0001 / 0.00005 s | COM error 1.52e-9 / 5.25e-9 m; momentum error 2.07e-10 / 8.40e-12 kg m/s; exact mass; no warnings | Pass both timesteps; errors are near FP32 roundoff, not an observed convergence-order claim |
| Translating isolated drop, 0.01 s | Raw momentum drift 6.65e-8 kg m/s; exact mass; no warnings | Pass short momentum gate; does not override long static-capillary failure |
| Hydrostatic column, 0.1 s | Max speed 0.00041697 m/s; max displacement 4.95315e-5 m; exact mass; no warnings | Pass speed 0.01 m/s and displacement 0.25dx limits |
| CPU snapped/finite geometry | 21 probes | Pass, including finite open rim and separate grid escape |
| Forced adaptive-step cap | Accepted time 3.8999998942e-5 s; one substep; zero completed base intervals; flag 64; valid refreshed diagnostics | Pass; poisoned continuation rejected without clock change |
| CUDA memcheck / initcheck / synccheck | Zero errors in each, coarse impact 10 steps / 0.001 s | Memory/initialization/synchronization safety only, not impact-physics validation |

Reproduce the sanitizer checks independently, with no concurrent GPU timing
work:

```sh
compute-sanitizer --tool memcheck --error-exitcode 91 /tmp/galaxy-liquid-tests impact 10 .0015 .0001 .05 .000002 20 1.5
compute-sanitizer --tool initcheck --error-exitcode 91 /tmp/galaxy-liquid-tests impact 10 .0015 .0001 .05 .000002 20 1.5
compute-sanitizer --tool synccheck --error-exitcode 91 /tmp/galaxy-liquid-tests impact 10 .0015 .0001 .05 .000002 20 1.5
```


Final finite-rim measurements (warning runs intentionally stop at the first
completed base interval containing the warning):

```json
{"case":"hydrostatic","spacing_m":0.0015,"base_dt_s":0.0001,"h_ratio":1.5,"sound_speed_m_s":20,"surface_tension_N_m":0,"viscosity_m2_s":2e-06,"time_s":0.1,"particles":21600,"walls":27768,"steps":1000,"substeps":5000,"relative_mass_error":0,"density_error":0.000715851783752,"max_speed":0.000416969385697,"max_acceleration":0.0154307866469,"max_mach":2.0848468921e-05,"center_of_mass_error_m":0.0490491646355,"momentum_error_kg_m_s":0.0715407890956,"center_of_mass_displacement_m":8.56859889239e-07,"max_particle_displacement_m":4.95314598083e-05,"relative_rms_radius_change":-1.88093091713e-05,"min_y_m":0.000749824102968,"particles_below_last_baffle":0,"rms_radius_m":0.0226076485754,"interior_pressure_Pa":147.073029654,"laplace_pressure_Pa":0,"min_pressure_Pa":9.72818660736,"max_pressure_Pa":286.956359863,"first_warning_time_s":-1,"first_warning_flags":0,"flags":0}
{"case":"catalog_impact","spacing_m":0.00075,"base_dt_s":0.00025,"h_ratio":1.5,"sound_speed_m_s":20,"surface_tension_N_m":0.05,"viscosity_m2_s":2e-06,"time_s":0.001,"particles":66176,"walls":72348,"steps":4,"substeps":73,"relative_mass_error":0,"density_error":0.0343402028084,"max_speed":1.05726826191,"max_acceleration":6629.31103516,"max_mach":0.0528634116054,"center_of_mass_error_m":4.77622841467e-06,"momentum_error_kg_m_s":0.000274107569115,"center_of_mass_displacement_m":1.28866037409e-07,"max_particle_displacement_m":0.000150457548443,"relative_rms_radius_change":-1.31497169666e-05,"min_y_m":0.000375000439817,"particles_below_last_baffle":0,"rms_radius_m":0.0204749561813,"interior_pressure_Pa":63.7117740086,"laplace_pressure_Pa":16.6666666667,"min_pressure_Pa":-12771.2265625,"max_pressure_Pa":1358.5880127,"first_warning_time_s":0.000912697552146,"first_warning_flags":16,"flags":16}
{"case":"catalog_maze","spacing_m":0.0015,"base_dt_s":0.00025,"h_ratio":1.5,"sound_speed_m_s":40,"surface_tension_N_m":0,"viscosity_m2_s":1e-06,"time_s":0.04175,"particles":9400,"walls":62217,"steps":167,"substeps":3108,"relative_mass_error":0,"density_error":0.0433782339096,"max_speed":1.53155720234,"max_acceleration":4181.47705078,"max_mach":0.0382889285684,"center_of_mass_error_m":0.00369970116515,"momentum_error_kg_m_s":0.00872917426029,"center_of_mass_displacement_m":0.00486399125771,"max_particle_displacement_m":0.0121442852542,"relative_rms_radius_change":0.0565030613768,"min_y_m":0.0893023759127,"particles_below_last_baffle":0,"rms_radius_m":0.0237977167918,"interior_pressure_Pa":84.0365438625,"laplace_pressure_Pa":0,"min_pressure_Pa":-60998.5390625,"max_pressure_Pa":15370.8027344,"first_warning_time_s":0.0415263347431,"first_warning_flags":16,"flags":16}
```

Raw historical full-horizon measurements (the first-warning
instrumentation was added afterward; a missing timestamp is not evidence of
no warning):

```json
{"case":"laplace","spacing_m":0.0005,"base_dt_s":0.0001,"h_ratio":1.5,"sound_speed_m_s":10,"surface_tension_N_m":0.05,"viscosity_m2_s":2e-06,"time_s":0.15,"particles":17256,"walls":0,"steps":1500,"substeps":10500,"relative_mass_error":0,"density_error":0.00031054019928,"max_speed":0.0492231920362,"max_acceleration":14.5532226562,"max_mach":0.00492231920362,"center_of_mass_error_m":1.27504692378e-06,"momentum_error_kg_m_s":1.05918405342e-07,"center_of_mass_displacement_m":1.27504692378e-06,"max_particle_displacement_m":0.000806568481494,"relative_rms_radius_change":0.00100484755202,"min_y_m":0.047186024487,"particles_below_last_baffle":0,"rms_radius_m":0.00621480783581,"interior_pressure_Pa":13.5541100192,"laplace_pressure_Pa":12.5,"min_pressure_Pa":-0.0894067212939,"max_pressure_Pa":31.0829658508,"flags":0}
{"case":"catalog_impact","spacing_m":0.00075,"base_dt_s":0.00025,"h_ratio":1.5,"sound_speed_m_s":10,"surface_tension_N_m":0.05,"viscosity_m2_s":2e-06,"time_s":0.15,"particles":66176,"walls":74616,"steps":600,"substeps":6812,"relative_mass_error":0,"density_error":0.0374222397804,"max_speed":0.974581956863,"max_acceleration":1898.78820801,"max_mach":0.0974581986666,"center_of_mass_error_m":0.109761923936,"momentum_error_kg_m_s":0.0422983816183,"center_of_mass_displacement_m":0.000600857627213,"max_particle_displacement_m":0.03939589113,"relative_rms_radius_change":0.00980485357447,"min_y_m":0.000285453948891,"particles_below_last_baffle":0,"rms_radius_m":0.0206759822438,"interior_pressure_Pa":106.308511833,"laplace_pressure_Pa":16.6666666667,"min_pressure_Pa":-3447.76196289,"max_pressure_Pa":4183.38085938,"flags":48}
{"case":"catalog_maze","spacing_m":0.0015,"base_dt_s":0.00025,"h_ratio":1.5,"sound_speed_m_s":40,"surface_tension_N_m":0,"viscosity_m2_s":1e-06,"time_s":0.5,"particles":9400,"walls":63864,"steps":2000,"substeps":38700,"relative_mass_error":0,"density_error":0.00418400764465,"max_speed":1.05882334709,"max_acceleration":586.95324707,"max_mach":0.0264705829322,"center_of_mass_error_m":1.1687754737,"momentum_error_kg_m_s":0.151381056266,"center_of_mass_displacement_m":0.0577320361939,"max_particle_displacement_m":0.132004216313,"relative_rms_radius_change":0.832097760133,"min_y_m":0.00164887378924,"particles_below_last_baffle":2331,"rms_radius_m":0.041267976615,"interior_pressure_Pa":-6.62244647125,"laplace_pressure_Pa":0,"min_pressure_Pa":-6610.96679688,"max_pressure_Pa":2781.58032227,"flags":16}
```
