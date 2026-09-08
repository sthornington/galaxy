# Numerical studio browser regressions

The studio is WebGL2-only. These tests never issue Galaxy lifecycle commands.
Install the pinned Playwright dependency using the parent [README](README.md).

## Portable and software-rendered checks

From the repository root:

```bash
node --test tests/lab-*.test.mjs
node tests/browser-smoke/lab-smoke.mjs
SMOKE_SPARSE=1 node tests/browser-smoke/lab-smoke.mjs
```

The second command uses deterministic HTTP and WebSocket fixtures. It does not
need a server or CUDA. Actual Chromium WebGL2 shader draws are checked for
errors; PNG pixels verify the aerodynamic field and depth-shaded liquid
samples, and disabling all layers must change those pixels. Additional checks
cover SI field labels, paused idle rendering, camera wakeup, context recovery,
capture, mobile layout and separation from Galaxy API routes.

Liquid checks exercise floating-point depth splats, bilateral smoothing and
normal-reconstructed surface shading, verify distinct milk/water materials,
switch back to particle inspection, restore an allocated surface after context
loss, and disable floating-point capability to verify the particle fallback.
The offscreen surface targets are capped at 1,024 pixels along their longest
axis. Material shading is presentation-only; sampling may omit thin features.
The overlapping depth splats and smoothing can shift the apparent boundary;
use the unexpanded particle mode and numerical diagnostics for inspection.
The sparse run deliberately uses only 2,428 liquid samples to exercise coarse
reconstruction without hiding its limitations behind a dense fixture.

These are visualization/contract fixtures, not solver validation or measured
Mac performance. Velocity glyphs encode instantaneous sampled velocity, not
advected trajectories. Liquid spheres show SPH samples; reconstructed surfaces
are display filters, not a validated optical or experimental surface.

## Real laboratory integration — requires an exclusive GPU window

Start a separately configured, current lab-enabled server on port 18082. Do not
reuse the user's live port or run concurrently with solver benchmarks. Then:

```bash
SMOKE_BASE_URL=http://127.0.0.1:18082 node tests/browser-smoke/lab-live-smoke.mjs
```

The script refuses an existing active laboratory session. It creates bounded
airflow and drop/pool fixtures, receives real NLM1 streams, changes preview
sampling at constant physical time, reconnects, advances exactly one physical
step and captures images. It stops only its owned laboratory sessions in
`finally`; it does not terminate the server. The current harness expects an
unauthenticated isolated loopback fixture, not a public service.
Set `SMOKE_MODULE=aero` or `SMOKE_MODULE=liquid` to exercise only one backend
during a coordinated, bounded GPU window.

Both scripts print their screenshot directory. `SMOKE_OUTPUT_DIR` may name an
existing directory. The same `PLAYWRIGHT_MODULE`, `LD_LIBRARY_PATH`, and
`PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS` overrides documented for the
Galaxy browser tests are supported. Neither script uses WebGPU.

## Full liquid horizons — separate acceptance, exclusive GPU window

```bash
node --test tests/browser-smoke/lab-liquid-horizon.test.mjs
SMOKE_BASE_URL=http://127.0.0.1:18082 node tests/browser-smoke/lab-liquid-horizon.mjs
```

This opt-in test requires **0.15 s impact and 0.5 s maze evolution**, not one
successful step. It uses exact catalog configurations and full particle
sampling, ramps Step batches from 1 to at most 8 with a measured latency cap,
and journals diagnostics after every batch. Warnings, flags, caps, wall
violations, missing diagnostics, excessive mass/density/Mach error, a stalled
clock or an unmet horizon fail the run. No warning is retried away.

The browser tracks canonical initial droplet particles and requires actual
centroid descent and arrival at the initial pool-height band. Maze passage
requires at least 1% of samples below the actual last snapped baffle face,
matching the operational gate in `scripts/validate-liquids.py`. This is not
quantitative transit-time validation. Rising initial-pool samples are reported
as a splash observation, not required or manufactured. Quantitative static
capillarity must pass the independent native harness separately.

Initial/milestone/final (or failure) screenshots and diagnostic JSON are saved
even when the requested horizon is not reached. Failure evidence also checks
that scientific warnings are visible and Play/Step are disabled. Surface and
particle views are both captured. Only owned sessions are stopped.

Use `SMOKE_PRESET=drop-impact|gravity-maze` for one case,
`SMOKE_RESOLUTION=balanced|high`, and `SMOKE_MAX_WALL_SECONDS` (default 600 per
case) to bound runtime. A timeout is failure, never evidence of a working
showcase. The existing one-step `lab-live-smoke.mjs` remains a fast transport
regression, not this longer physical/visual acceptance test.
