# Animated paper inner core

Open the existing **Singularity** tab at `/singularity/` on port 8080. It starts
playing automatically (except when reduced motion is requested). The Spark
integrates material trajectories; WebGL2 displays interpolated heads and trails.

The profile data is computed from the paper's exterior pressure construction
(A.21) and coupled nonlinear inner equations (B.15). The Gaussian illustration
is no longer used by this page. This is nevertheless a **leading-core
approximation**, not the complete corrected Navier–Stokes solution.

## What moves and what grows

CUDA advances actual material coordinates through the supplied profile:

```
dY/dS   = (1-eta²) Y W/L
deta/dS = (1-eta²) [D eta + (1-eta²)U]/L
```

`S=-ln(tau)`, `Y=Lambda X`, `D=.5-h`, `L=1-2h eta²`; `W` is computed from the
radial average of the solved axial profile. Hence tracer motion changes in the
core-following frame too; the animation is not a uniform shrinking mesh.

At the fixed spatial origin the reconstructed axis data gives
`u_z=j0 tau^(-.5-h)`, which diverges as `tau -> 0`. The UI displays its finite
current value, amplification and logarithmic history. The finite cutoff is
`S=80`; no frame contains infinity and no simulation crosses the singular time.

The default core-following coordinates divide physical radial/axial positions
by their current shrinking scales. Radial distances are also magnified by the
constant `sqrt(Lambda)=10^9` relative to axial distances, explicitly labeled.
The fixed-time view removes the time-dependent magnification, but retains that
constant radial magnification so the exceptionally thin core remains visible.

Bright heads are injected, massless dye, not a closed inventory of fluid mass.
New cohorts enter every `.25` log-time units and retire at age `2`; trails show
up to `.5` units of real position history. A path leaving `Y in [0,4.1]` or
`eta in [-.98,.98]` stops; it is never clamped, wrapped or reflected. Injection
azimuths are stationary, and each material path has constant azimuth because
the physical swirl is unrepresentably small for these conservative parameters.
This is a disclosed finite-window omission, not an invented rotational field.

Colors represent signed similarity-normalized axial velocity, historical
physical log-speed, or historical negative-pressure magnitude. Pressure comes
from the computed profile, not a decorative scalar. Camera and color changes
are local to the Mac and do not request more CUDA work.

## Numerical and transport chain

- The reference solves use native binary128 and multiprecision log amplitudes.
- `scripts/paper_render_profile.py` exports a checked 129-by-513 table containing
  `U`, its radial average and that average's eta derivative, and `Pi/Pstar²`.
- The little-endian `PCP1` asset has a 64-byte header and float32 table values.
  The manifest pins its SHA256 and records separate reference/export accuracy.
  Maximum off-grid absolute U error is `1.154e-7`; pressure-normalization error
  is `2.502e-5`. These are presentation/transport errors, not full-NS bounds.
- The server verifies the manifest, digest, parameters, shape and finite values
  before lazy CUDA initialization. Missing/invalid data fails closed.
- A single CUDA owner integrates FP64 RK4 on a birth-anchored `1/256` lattice.
  Stable IDs and endpoints do not depend on trail tessellation or seek order.
- Bounded `PCF1` responses carry historical positions in the **current** core
  frame. The browser restores a common physical display frame before blending
  matching IDs. There is no browser-side invented advection.
- WebGL allows only one unfinished draw and one latest pending snapshot. A
  transition must actually present its endpoint before replacement. Slow GPUs
  advance the display clock in bounded increments, showing intermediate motion
  instead of perpetually dropping the transition; requested and displayed times
  remain separately labeled.

Endpoints are `GET /api/singularity/paper` and
`POST /api/singularity/paper/frame`, both on the existing server/origin. The
request is `{s, count, vertices_per_line}`; limits are `S=0..80`, 256..8192 paths
in multiples of 8, and 16..48 trail vertices. Metadata/invalid requests do not
allocate CUDA; the owner queue holds at most two pending requests. No galaxy or
liquid session is created or advanced by this view.

## Validation and scientific limit

```bash
python -m unittest discover -s tests -p 'test_paper_*.py'
cargo test --locked --release -p sim-lab paper_core --lib
cargo test --locked --release -p sim-server paper_core --lib
node --test tests/paper-core-model.test.mjs
# Own the exclusive science lock for GPU/API and real-browser checks:
flock /tmp/galaxy-science-validation.lock \
  python scripts/validate-paper-core.py --base-url http://127.0.0.1:18082 \
  --output output/validation/a-new-paper-transport-report.json
```

The transport validator independently integrates birth-frame physical
coordinates, not the CUDA similarity-coordinate ODE. It checks geometry,
historical velocity/pressure, actual radial contraction and axial displacement,
scrub replay and trail-detail independence. Browser checks cover autoplay,
interpolation, controls, finite cutoff, graphics errors and responsive layout.
Linux software-rendered browser tests are not an M4 Max FPS benchmark.

On this DGX Spark, the live transport acceptance run measured **12.52 ms median
CUDA-owner compute time** for 2,048 paths with 24 history vertices, and 14.34 ms
median local HTTP round trip. The default UI requests 1,024 paths at up to
10 snapshots/second; display interpolation runs independently between snapshots.
These measurements include transport integration, not a fresh high-precision
profile solve, and do not measure the Mac's GPU or the 10GbE link.

The actual full momentum check remains nonzero: the rounded leading field has
axial raw operator about `2.36944775` at `(0,0,.1), tau=1`, matching the omitted
axial-viscosity term. The paper is forced, but the required oscillatory
corrections, outer matching and smooth terminal forcing are not implemented.
At the origin the uncorrected omitted viscosity diverges like
`(1+2h) j0 tau^(-3/2+h)`. This animation does not establish that the paper's full
forced equations have been reconstructed. See the
[full reconstruction audit](navier-stokes-reconstruction.md) for those gates.
