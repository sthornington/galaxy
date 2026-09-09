# Reconstructing the paper's flow

Status: **complete paper dynamics not demonstrated**. The live
[inner-core animation](paper-core-demo.md) now uses computed nonlinear profiles
and checked CUDA material transport. It is explicitly a leading-core
approximation, not the complete corrected construction, and has no Gaussian
fallback.

## Frozen sources

- [Paper](https://cdn.openai.com/pdf/32d9f210-8b73-45e0-91bc-82a30aef8a9a/navier-stokes.pdf):
  166 pages; downloaded SHA256
  `0e779481c4da40bd28d1e642e1d8ca57447d129610df28dfa5a11e9af8ae228f`.
- [Formalization](https://github.com/openai/NavierStokesAndEuler/tree/8937a8f4cbc7abaab5e9e97d1cc7f5d2319d9538):
  commit `8937a8f4cbc7abaab5e9e97d1cc7f5d2319d9538`.
- Local research copies are in ignored `output/research/`. They are reference
  material, not server runtime dependencies. No Lean build has been run here.

The repository selects an actual profile through an existence theorem
([FinalSlowBase, lines 619–634](https://github.com/openai/NavierStokesAndEuler/blob/8937a8f4cbc7abaab5e9e97d1cc7f5d2319d9538/NavierStokes/FinalSlowBase.lean#L619)).
It does not export numerical profile/forcing tables. This is a missing numerical
instantiation, not evidence against the proof. Its correction sums are locally
finite for positive concentration coordinate q
([SolenoidalDiagonal](https://github.com/openai/NavierStokesAndEuler/blob/8937a8f4cbc7abaab5e9e97d1cc7f5d2319d9538/NavierStokes/SolenoidalDiagonal.lean#L10)).
Consequently finite-time evaluation is a possible engineering target once
concrete witnesses, cutoffs and error-controlled evaluators exist.

## Implementation boundary

Two different deliverables must not be conflated:

1. Evaluate a finite-time numerical reconstruction of the constructed velocity,
   pressure, and corrections, checking its residual independently.
2. Independently evolve forced Navier–Stokes from rest using the construction's
   instantiated forcing, and compare against that reconstruction.

The first is the immediate target. Neither is currently implemented. A force
defined as the residual of an arbitrary truncated field does not establish the
required smooth-forcing behavior through the limiting time.

## Numerical construction implemented

The offline reconstruction now contains real components of Appendices A and B,
not a Gaussian or a fitted Bessel substitute:

- `scripts/paper_pressure_datum.py` evaluates the exterior-derived axis pressure
  (A.21), including all 14 schedule stages and analytic infinite tails. It
  reports quadrature refinement and explicit parameter inequalities. A failed
  known inequality is reported separately from an unproved smallness condition.
- `scripts/paper_pressure_array.py` evaluates the same quadrature smoothly in
  native arithmetic. It retains the schedule's nonconstant angular-profile
  factors; it does not replace the datum with a convenient rational fit.
- `scripts/paper_axis_profile.py` solves the coupled nonlinear radial Taylor
  recurrence (B.15), including pressure feedback. A sinh-mapped Chebyshev
  coordinate resolves the narrow axial transition; eta derivatives include its
  Jacobian. Collocation residuals, off-node residuals, spectral tails, and
  resolution comparisons are separate checks.
- `scripts/paper_axis_precision.py` evaluates the axis log amplitude using a
  six-pole rational antiderivative with explicit decimal parameters. Precision
  refinement and independently split quadrature test this calculation. Log
  amplitude accuracy does **not** make the physical amplitude representable.
- `scripts/paper_profile_fd.py` independently differentiates only sampled
  `Phi`, `U`, and `Pi` values. Its log-angular equation remains meaningful when
  physical `F` underflows; it never accepts an all-zero swirl residual as
  validation. It does not consume the solver's derivative arrays.
- `scripts/paper_profile_evolution.py` integrates material paths through an
  explicitly supplied inner field. On the axis, azimuth is undefined and no
  artificial angular rate is assigned. Off-axis unrepresentable amplitudes
  remain a numerical failure. These are leading-field paths, not the full
  corrected Navier–Stokes evolution.
- `scripts/paper_physical_residual.py` applies the full Cartesian momentum
  operator using binary128 and anisotropic eighth-order stencils. It retains
  every viscous direction, pressure gradient, time derivative and advection
  term. Source-amplitude underflow is reported, not hidden in a zero residual.

The actual-schedule experimental input is
`tests/fixtures/paper-profile-experimental.json`. All physical parameters are
explicit decimal strings. Its `Tf=64` passes the checked A.10 slope condition;
`Tf=16` does not. This input is **not a theorem-qualified parameter witness**.
The quadrature coefficients originate in binary64 even when their smooth
evaluation and the inner recurrence use native binary128; the reports disclose
both precisions.

```bash
python3 -m unittest discover -s tests -p 'test_paper_*.py' -v
python3 scripts/construct_paper_profile.py \
  --input tests/fixtures/paper-profile-experimental.json \
  --output output/validation/my-new-paper-profile-run
```

The integrated construction runner requires NumPy, SciPy, mpmath, and genuine
native binary128 `longdouble` (available on this Spark's aarch64 CPU). Merely
promoting binary64 samples or using an 80-bit `longdouble` is insufficient for
this experiment. Ordinary reference tests remain available separately.

Each new output directory contains the input, source fingerprints, pressure
audit, both-resolution diagnostics, independent finite differences, axis paths,
and a native-precision profile archive. Existing directories are never
overwritten. Exit status **2** deliberately means no render-eligible complete
paper reconstruction, even if normalized-profile numerical checks pass.
No offline audit is automatically promoted to a complete-paper simulation.
`paper_render_profile.py` separately exports only the validated meridional
transport quantities for the clearly labeled leading-core animation. Its
off-grid export checks do not relax the full-solution gates below.

### What the first actual-schedule experiment establishes

The 512/768 axial-mode and 24/32 radial-degree comparison resolves the
normalized inner profiles. Independent value-only finite differences measure
maximum relative log-angular error below `4.4e-13` on the declared probes. The
pressure and recurrence are genuinely coupled; the result is not the leading
Bessel comparison function substituted for the nonlinear solution.

This is **not** evidence that the full flow is ready. At `(x,y,z)=(0,0,.1)` and
`tau=1`, the full axial momentum residual under stencil refinement is
`2.369103777 -> 2.369446413 -> 2.369447751`, approaching the independently
computed omitted axial-viscosity term `2.36944775666`. Pressure and radial
viscosity each have magnitude about `2.016e13`: the apparent relative error
around `5.9e-14` would conceal this order-one absolute defect.

The paper is a **forced** construction, so a nonzero raw momentum operator is
not by itself a contradiction. What is missing is its instantiated correction
and smooth-forcing construction. In this uncorrected leading field the exact
omitted term at the origin is
`-dzz(uz) = (1+2h) j0 tau^(-3/2+h)`, which diverges as `tau -> 0`.
Calling that raw residual the paper's smooth force would be incorrect.

For the conservative experimental `Lambda=1e18, logC=3e20`, physical swirl
underflows even binary128, although its logarithm and normalized profile can be
computed. The archive preserves those logs and keeps the physical-field gate
closed. No growth plot or particle animation removes these missing terms.

## Coordinate reference

`scripts/paper_similarity.py` implements the paper's coordinate and chain-rule
identities (§4.1) for explicitly supplied profiles. It has no Gaussian fallback,
no default profile witness, no momentum solver, and no rendering endpoint.
Its tests exercise coordinate inversion, physical derivatives and assembly
using manufactured test functions. Passing those tests establishes the
reference identities, **not** a reconstructed paper solution.

```bash
python3 tests/test_paper_similarity.py
python3 tests/test_paper_similarity_high_precision.py  # optional mpmath check
```

Current checks: nine reference unit tests pass. An independent 100-digit
forward-coordinate comparison passes 84 cases from q=10^-250 to q=10^250;
the largest measured relative inversion error is 1.146e-13. This measures only
the coordinate implementation, not any profile, force, correction or solver.

Do not use the old viewer's time interval or exponent as certified paper
parameters. In particular the inspected Lean prepared profile constrains
h ≤ 1/1000; the Gaussian used h = .005
([PreparedOutgoing, lines 22–30](https://github.com/openai/NavierStokesAndEuler/blob/8937a8f4cbc7abaab5e9e97d1cc7f5d2319d9538/NavierStokes/PreparedOutgoing.lean#L22)).

## Gates before a paper-dynamics viewer

Each gate needs a reproducible artifact and an independent numerical check.
An unset value means incomplete, not permission to select an aesthetic default.

| Gate | Required artifact | Acceptance checks |
| --- | --- | --- |
| Concrete profile | Explicit parameters, exterior-derived axis pressure, inner and continued profiles | Radial/axial resolution refinement; profile-equation residuals; axis regularity; five matching moments; stress-cone margins |
| Corrected background | Evaluators for velocity, pressure, stress and each retained correction | Full momentum residual, including axial viscosity and radial momentum; divergence and cutoff terms |
| Oscillatory disturbances | Fixed labels, phase coefficients, pulse amplitudes and supported vector potentials | Amplitude ODE refinement; transverse constraint; shear-energy transfer; covariance matching; full-curl divergence |
| Correction cycle | Harmonic, stress, mean and moment corrections with updated pressure | Recompute full Cartesian residual after each operation; retain all nonlinear and cutoff terms; convergence on a declared time window |
| Finite-time reconstruction | Explicit active-term schedule, truncation and precision budgets | Independent derivative checks; residual improvement under refinement; record unresolved tails and subtraction conditioning |
| Presentation | Streamed qualified fields with provenance | Signed axial velocity, physical clock and remaining time, fixed-scale/core views, peak-speed and residual plots; no artificial particle acceleration |

The mathematical construction behind these gates is in §§4–10 and Appendices
A–C. A finite computation can measure accuracy on a stated interval; it cannot
replace the theorem's limiting argument with a frame containing infinity.

## Numerical approach

Start with a CPU coefficient-space reference and explicit parameter search.
Use higher precision where cancellation or the parameter hierarchy requires
it. Do not hard-code sufficiently-small thresholds without checking the
associated inequalities. In particular, a small error relative to a diverging
term may still be a large absolute momentum residual.

Only after the reference passes the gates should a **complete-paper** mode
stream its velocity, corrections and forcing. The separate leading-core mode
can display its own checked material transport with the missing terms explicit;
it must never report the full construction qualified. Reuse the bounded owner
queue and stream validated samples to WebGL. Evaluate only active local charts; do not allocate
the entire proof's chart enumeration. Profile actual precision, active terms,
and device memory before estimating Spark throughput.

All result files should record the source fingerprints, explicit parameter
witness, spatial/time window, correction order, precision, numerical tolerances,
resolution comparisons, and any missing terms. A reconstruction failure must
remain visible; it must never silently display the Gaussian illustration under
the paper's name.
