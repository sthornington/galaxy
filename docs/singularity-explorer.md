# Legacy singularity illustration

The current `/singularity/` page uses the [computed paper-inner-core
demo](paper-core-demo.md). This document describes the retired Gaussian UI and
its still-available legacy API, not the new page. The models and protocols must
not be interchanged.

This viewer illustrates shrinking length scales and increasing velocity in an
explicit, divergence-free Gaussian field. It does **not** evaluate the paper's
profiles, oscillatory corrections, pressure, or forcing; it does not integrate
the Navier–Stokes equations or independently verify their finite-time blowup.
It must not be labeled the original proof's solution or a reproduction of it.
The formulas below define our illustration, not an approximation with a known
error bound to that solution.

## What is borrowed, and what is not

Section 2.1 of OpenAI's *Finite time blowup for Navier–Stokes* describes radial
scale proportional to τ^(1/2), axial scale τ^(1/2−h), characteristic axial/swirl
speed τ^(−1/2−h), and core energy of order τ^(1/2−3h), with 0<h<1/100.
We copy these exponents, not the constructed functions or coefficients.
Our choice h=0.005 lies in that displayed interval; it is not certified to
satisfy the full construction's later parameter constraints.
[Paper, §2.1](https://cdn.openai.com/pdf/32d9f210-8b73-45e0-91bc-82a30aef8a9a/navier-stokes.pdf#page=4).

The paper requires additional corrections to obtain forcing smooth through the
singular time, and a temporal cutoff to start from rest. Those operations are
absent here. Its public repository supplies Lean construction/proof definitions,
not a numerical initializer used by this viewer.
[Paper, §§2 and 10](https://cdn.openai.com/pdf/32d9f210-8b73-45e0-91bc-82a30aef8a9a/navier-stokes.pdf#page=3),
[public formalization](https://github.com/openai/NavierStokesAndEuler).

## Model and clock

All coordinates, times, velocities, vorticities, and energies in this model are
dimensionless. No SI length/time calibration, viscosity, pressure solution, or
material law is implied. The vertical coordinate is z.

```text
h = 0.005;                  0 <= s <= 12
τ = exp(−s);                t = 1 − τ
lr = τ^(1/2);               lz = τ^(1/2 − h)
A = τ^(−1/2 − h);           q = lr/lz = τ^h
R = r/lr;                   Z = z/lz
e = exp[−(R² + Z²)/2]

ψ = (1/2) A lr² R² Z e
ur = −(1/r) ∂z ψ = −(1/2) A q R (1 − Z²) e
uz =  (1/r) ∂r ψ = A Z (1 − R²/2) e
uθ = A R e
```

The apparent factors 1/r in the streamfunction definition have removable axis
limits; evaluate the Cartesian formulas below without a radius epsilon.
Radial inflow occurs for |Z|<1 and radial outflow for |Z|>1. Axial outflow from
z=0 changes to return flow beyond R=√2. This is a localized recirculating field,
not a literal all-space vortex column with outward axial flow everywhere.

Since ∂θuθ=0, incompressibility follows from commuting the streamfunction's
mixed derivatives. Explicitly,

```text
(1/r) ∂r(r ur) = −(A/lz) (1 − R²/2)(1 − Z²)e
         ∂z uz = +(A/lz) (1 − R²/2)(1 − Z²)e.
```

Every frame with finite s is smooth. The display stops before t=1:
s=12 corresponds to t≈0.9999938558. It never computes infinite values.
The physical aspect-ratio factor at this endpoint is only exp(0.005×12)≈1.0618;
exaggerated anisotropy must be labeled a display transformation.

For physical-time pathlines, dx/ds=τu, because dt/ds=τ. Advecting using u with
s as time instead produces a different pathline. In moving coordinates
X=x/lr, Y=y/lr, Z=z/lz, the corresponding derivatives are

```text
dX/ds = τ ux/lr + X/2
dY/ds = τ uy/lr + Y/2
dZ/ds = τ uz/lz + (1/2 − h) Z.
```

Instantaneous streamlines, artificial-speed visualization tracers, and
physical-time pathlines must remain distinguishable. Remeshed/resampled frame
points are not automatically material particles. A moving-camera view can keep
the core visible, but it does not show its physical shrinking size directly.

## Material-tracer pathline contract

The material-tracer mode follows massless dye through this **prescribed** field.
It integrates the particle equation dx/dt=u(x,t), not the fluid's momentum
equation. Adding true particle motion therefore does not make this a
Navier–Stokes simulation or the paper's solution. The instantaneous-streamline
mode and material-tracer mode describe different curves.

For stable numerical integration use logarithmic time and the moving
coordinates above. Substitution gives an especially simple right-hand side:

```text
dX/ds = X/2 − X(1−Z²)e/2 − exp(hs)Y e
dY/ds = Y/2 − Y(1−Z²)e/2 + exp(hs)X e
dZ/ds = (1/2−h)Z + Z(1−R²/2)e.
```

These equations include both dt/ds=τ and the changing coordinate scales.
Omitting either term changes the material tracks. FP64 RK4 uses a lattice
anchored at each particle's birth, with a maximum log-time step of 1/128.
Evaluate an off-lattice history time with one partial step from the preceding
lattice state. Do not make the integration lattice depend on the number of
drawn trail vertices: changing trail detail must not move the head.

The useful motion diagnostics concern physical positions, not X,Y,Z:

```text
d(log r)/ds   = −(1/2)(1−Z²)e
d(log |z|)/ds = (1−R²/2)e
dθ/ds        = exp(hs)e.
```

Thus a particle in |Z|<1, R<√2 spirals inward and moves away from z=0. Its
normalized radius can simultaneously increase because the core scale shrinks.
Outside that region radial outflow or axial return flow is genuine behavior
of this model; do not force every particle to tighten indefinitely. Neither
angle nor angular speed is multiplied to manufacture extra revolutions.

The deterministic dye layout uses birth radii R∈[0.5,1), |Z|∈[0.03,0.2),
both signs of Z, and distributed azimuths. A representative central seed
(cohort 0, seed 0; R≈0.68872, Z≈−0.07844) reaches about 49.15% of its birth
physical radius and 2.86 times its birth axial distance after 2.5 log-time
units in the independent CPU reference. These are pathline checks, not a
claim that the whole rendered population has identical motion.

Cohorts are introduced every 0.25 log-time units and displayed for age<3.
At display time s, their birth indices run from max(0,floor(4s)−11) through
floor(4s). Startup consequently has fewer particles; there must be no unborn
points, backward integration, or future history. At an exact birth time a new
trail has zero duration and may repeat the birth point. At exact age 3 the
old identity leaves the displayed population; it does not wrap or reset to
a new location. These are visibility/seeding rules for massless dye, not
injection, removal, or conservation of material fluid mass.

The requested budget is a multiple of 12, with 12–1536 total steady-state
tracers (default 384); each cohort has budget/12 seeds. Identity consists of
birth index and seed index within a fixed population. If packed IDs depend
on seeds per cohort, changing that budget starts a new identity epoch: never
interpolate the same integer ID across different budgets as though it were
the same particle. Hemisphere parity includes both cohort and seed index, so
even one seed per cohort eventually populates both lobes.

A trail covers [max(birth,s−0.6),s], sampled at 16–64 log-time positions. Every
historical world point is transformed using the **display time's** scale:

```text
displayed_history = diag(lr(s), lr(s), lz(s))^−1
                    diag(lr(sh),lr(sh),lz(sh)) [X(sh),Y(sh),Z(sh)]
```

Using each historical point's own scale as its display scale would distort
the path. Interpolation between snapshots with matching identity must likewise
compare world positions, not differently normalized coordinates. Births,
deaths, seeks, and population changes require explicit handling; never join
unrelated heads with a fabricated connecting segment.

If colors vary along a trail, speed and vorticity are evaluated at each
historical position **and historical time**. Division by the current frame's
A or A/lr is only a transport/display normalization and must be reversed with
that same current scale. Label this historical coloring; alternatively a
uniform head-value color is valid if labeled accordingly. Historical velocity
directions are not the moving-coordinate right-hand side above, nor necessarily
unit tangents of an anisotropically transformed display curve.

There is no need to kill or wrap these particles at the old streamline crop.
The analytic bounds d(log R)/ds≤1/2+exp(−3/2) and
d(log |Z|)/ds≤1.5−h imply R<9 and |Z|<18 for the stated seeds and age<3.
Historical points normalized at the current display time satisfy the same
bounds: the extra camera-scale rates 1/2 and 1/2−h are smaller than those
bounds. A coordinate assertion of 32 therefore has conservative margin; it
is a numerical validity check, not a wall, clipping rule, or periodic domain.

The independent CPU pathline tests compare moving- and world-coordinate
integration, verify approximately 16-fold error reduction under step halving,
track the same central identities through inward/axial motion, and check birth
and expiry boundaries, newborn history, head invariance under trail-detail
changes, historical display transforms, deterministic seeding, and these bounds.
They do not themselves execute or certify the GPU implementation.

## Analytic vorticity and stable Cartesian evaluation

With cylindrical right-handed components, ω=∇×u is

```text
ωr = (A/lz) R Z e
ωθ = (A/lr) R Z e [2 − R²/2 + (q²/2)(3 − Z²)]
ωz = (A/lr) (2 − R²)e.
```

The q² term in ωθ has a plus sign: ωθ=∂zur−∂ruz. For axis-safe evaluation set
X=x/lr, Y=y/lr, R²=X²+Y², and B=2−R²/2+(q²/2)(3−Z²):

```text
ux = A e [−(q/2)X(1−Z²) − Y]
uy = A e [−(q/2)Y(1−Z²) + X]
uz = A e Z(1−R²/2)

ωx = A e Z [X/lz − Y B/lr]
ωy = A e Z [Y/lz + X B/lr]
ωz = (A/lr)e(2−R²).
```

At r=0, transverse velocity and vorticity vanish; uz=A Z exp(−Z²/2) and
ωz=2A exp(−Z²/2)/lr. In particular velocity is zero at the origin, even while
nearby speeds and the origin's axial vorticity grow. ωz(0)=2τ^(−1−h).

## Exact energy and the limits of the analogy

For unit density, integrate the full field over R³, not over the displayed
crop and not by an unweighted sample average:

```text
E = (1/2) ∫ |u|² dx
  = π^(3/2) A² lr² lz [5/8 + 3q²/32]
  = π^(3/2) [(5/8)τ^(1/2−3h) + (3/32)τ^(1/2−h)].
```

The radial, swirl, and axial contributions to the bracket are respectively
3q²/32, 1/2, and 1/8. They follow from Gaussian moments
∫₀∞R exp(−R²)dR=1/2, ∫₀∞R³ exp(−R²)dR=1/2,
∫₀∞R⁵ exp(−R²)dR=1 and the zeroth/second/fourth axial moments
√π, √π/2, 3√π/4. At h=0.005, E tends to zero as τ tends to zero, although
uθ at R=1,Z=0 equals A exp(−1/2) and diverges. Finite energy does not imply
bounded pointwise speed, and this calculation does not establish a PDE result.

This illustration is already moving at s=0 and is Gaussian, not compactly
supported. More decisively, its exact velocity cannot be realized by a forcing
smooth through t=1 in the incompressible Navier–Stokes equation, for any fixed
viscosity ν≥0 and a single-valued pressure. At R=1,Z=0 its azimuthal momentum
residual is

```text
∂t uθ + ur ∂r uθ + uz ∂z uθ + ur uθ/r − ν(Δuθ − uθ/r²)
 = (A/τ) exp(−1/2)
   [1/2 + h − (1/2)exp(−1/2) + ν(3 + τ^(2h))].
```

The positive bracket stays bounded away from zero, and A/τ diverges. The
azimuthal average of a single-valued pressure gradient around each circle is
zero, so pressure cannot cancel this divergent average. This is a limitation
of the prescribed model, not a statement about the paper's corrected field.
There is no independently solved momentum equation or smooth-force validation
to report in this viewer.

## Independent CPU checks

Run `python3 tests/test_singularity_model.py`. The deterministic standard-library
tests check streamfunction derivatives; Cartesian finite-difference divergence
and curl; axis limits; rotational covariance; separate component energies by
cylindrical quadrature; energy/speed scaling; the log-clock chain rule; and the
non-smooth azimuthal residual. They test the mathematics of this prescribed
model, not CUDA implementation conformance, rendering fidelity, a numerical
Navier–Stokes integration, or the cited proof. Any sampled implementation
requires separate comparisons to this reference.

## Implementation and API

Open the **Singularity** tab on the existing server, at `/singularity/`.
The ordinary same-origin authentication policy also protects its endpoints.
No galaxy, aerodynamic, or liquid session is created or advanced.

`GET /api/singularity/info` returns scientific limitations, source links and
model constants without initializing CUDA. `POST /api/singularity/frame` takes
`{"s":6,"lines":256,"vertices_per_line":128}`. The server accepts s in [0,12],
8–1024 lines, 16–256 vertices per line, and at most 131,072 vertices in total.
Invalid work is rejected before device initialization. A lazy owner thread
creates and reuses the native CUDA handle, with at most two queued requests
and one executing request. Cancelled or expired queued work is skipped.
An already executing CUDA operation cannot be interrupted by HTTP cancellation.

The default material-dye mode uses `POST /api/singularity/pathlines` with
`{"s":6,"count":384,"vertices_per_line":32}`. Count is a multiple of 12 in
[12,1536], specifying the maximum live dye slots; there are fewer heads during
startup. Trails have 16–64 vertices. The response uses **SGP1**, the same header
and record layout as SGX1, plus stable `ids`, `birth_s`, `trail_start_s`, cohort
and integration metadata. All historical positions use the current snapshot's
coordinate scales; historical speed and vorticity likewise use its amplitude
scales. The quantities themselves belong to each historical sample time.
This endpoint shares the bounded CUDA owner queue with the streamline endpoint.

The SGX1 response begins with four ASCII magic bytes and a little-endian u32
JSON-header length. The UTF-8 JSON header is padded with spaces to a multiple
of four bytes; packed little-endian float32 records follow. Each record holds
`[X,Y,Z, tangent_X,tangent_Y,tangent_Z, speed/A, vorticity/(A/lr)]`.
Consecutive groups of `vertices_per_line` records form separate instantaneous
streamlines. The binary header carries the time, scales, exact model energy,
sampled extrema, line counts, limitations and evaluation timing. This is a
separate protocol: the existing SI liquid/aerodynamic packet is unchanged.

A custom CUDA kernel traces deterministic seeds in both directions using
normalized instantaneous velocity, FP64 RK4 evaluation and internal rescaled
arclength steps no larger than 0.04. The output is cropped to [-3.5,3.5]³ in
rescaled coordinates; terminated branches repeat their endpoint and never
wrap. The crop is not a physical wall or boundary condition. GPU allocations
are reused. Float32 is used only for the streamed display records.

The browser draws instanced screen-space line segments and retains at most
one outstanding WebGL fence plus the latest waiting snapshot. Field color and
camera changes require no CUDA request. Material heads and trails interpolate
between matching IDs in **world coordinates**, then apply the camera transform;
new or retired IDs are never connected. Scrubbing and geometry/detail changes
reset this presentation history. Display interpolation is not an additional
fluid integration, and its time is labeled separately from the latest CUDA
snapshot's diagnostics. The fixed-world view applies physical scales
[lr,lr,lz]; core-following uses an isotropic zoom of 1/lr. A fixed-world inset
shows core contraction without that magnification. Colors may use fixed
log(1+magnitude) limits (speed 1000, vorticity 1e6), or linear limits relative
to the snapshot's sampled extrema. These are model units, not SI measurements
or mathematical continuum maxima. No pressure is fabricated.

The reported `compute_ms` is owner-thread wall time including CUDA evaluation,
host transfer and sample extrema, excluding binary encoding and HTTP. Its first
value can include device initialization. It is not a pure kernel event time,
remote-network measurement or browser FPS.

Additional checks:

```bash
cargo test --locked -p sim-lab -p sim-server --lib
cargo test --locked -p sim-server --test lab_contracts
node --test tests/singularity-*.test.mjs
flock -n /tmp/galaxy-science-validation.lock cargo test --locked -p sim-lab \
  singularity::tests::gpu_streamlines_match_cpu_field_and_reuse_allocations \
  -- --ignored --nocapture
```

`scripts/validate-singularity.py` checks a running server's real field packets
against independent scalar formulas and records warmed evaluation/HTTP timings.
`scripts/validate-singularity-paths.py --base-url http://127.0.0.1:18082
--output <new-report.json>` compares actual GPU histories with an independent
world-coordinate physical-time RK4 reference, checks inward/axial motion,
identity across seeks, trail-detail-independent heads, bounds and timing.
The ignored native test
`singularity::tests::gpu_material_paths_match_cpu_history_and_head_resolution`
also exercises this path kernel; run it under the same validation lock.
`tests/browser-smoke/singularity-live-smoke.mjs` checks actual WebGL drawing,
field/view controls, finite-cutoff playback, desktop/phone layout and the absence
of physics-session mutations. Run live GPU checks sequentially under the lock;
see the browser test directory's README for the Playwright environment.
Software Chromium checks do not establish M4 Max frame rates.
