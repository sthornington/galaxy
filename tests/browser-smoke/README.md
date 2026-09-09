# Browser regressions

## Computed paper inner-core animation

`node tests/browser-smoke/paper-core-live-smoke.mjs` checks the current
`/singularity/` page against the actual CUDA paper-core endpoint. Use an isolated
server on port 18082 and own `/tmp/galaxy-science-validation.lock`. It checks
autoplay, moving/interpolated material heads, pause/seek/reset, signed velocity,
speed and pressure colors, world/core views, finite cutoff and mobile layout.
It never creates or advances another simulation session. Independent physical
transport checks are in `scripts/validate-paper-core.py`.

These checks establish this leading-core animation's correctness, not complete
paper dynamics or M4 Max FPS. The same environment overrides documented below
apply; live port-8080 checks require `SMOKE_ALLOW_LIVE=1`.

## Legacy prescribed singularity illustration

The former Gaussian UI has been replaced. Its old smoke script below describes
that retired page and is not the current presentation acceptance command.

`node tests/browser-smoke/singularity-live-smoke.mjs` (from the repository root)
uses the real CUDA material-path and field endpoints with software WebGL2 against an isolated server
at `http://127.0.0.1:18082`. Run under `/tmp/galaxy-science-validation.lock`,
separately from GPU benchmarks. It never creates or advances physics sessions.
It checks moving dye heads and interpolated displays, actual draws, bounded
fences, scrubbing/playback/cutoff, field colors, optional instantaneous
streamlines, world/core views and desktop/phone layout. Screenshots and JSON
are saved; physical trajectory accuracy is checked separately by
`scripts/validate-singularity-paths.py` against a world-coordinate ODE reference.
The checks establish presentation correctness, not a Navier–Stokes result or
Mac FPS. `SMOKE_BASE_URL`, `SMOKE_OUTPUT_DIR` and `PLAYWRIGHT_MODULE` work as below.
Testing port8080 requires explicit `SMOKE_ALLOW_LIVE=1`.

These tests run actual renderer shaders in headless Chromium. Playwright is
pinned in `package-lock.json`.

```bash
cd tests/browser-smoke
npm ci
npx playwright install chromium
# Linux hosts also need Chromium's system libraries, including NSS/NSPR.
# If they are not already installed:
npx playwright install-deps chromium
```

## WebGL, worker transport, JSON, and WASM

Build the current server and WASM viewer from the repository root:

```bash
cargo build --release -p sim-server
./scripts/build-viewer.sh
SIM_SERVER_ADDR=127.0.0.1:18081 target/release/sim-server
```

In a second terminal:

```bash
cd tests/browser-smoke
npm run test:webgl
```

The server must be isolated: the test refuses to run when any existing session
is present. It creates its own 4,098-particle CUDA fixture, runs it briefly,
and stops it in finally. It never connects to port 8080 by default. Do not
run concurrently with GPU physics benchmarks.

Assertions cover shader draws and visible pixels, exact paused budget
replacement without advancing physics time, idle redraw suspension, camera
wakeup, reconnect after the first frame, pause/resume, WebGL context-loss
fallback to JSON, mobile layout overflow, and WASM protocol/resize rendering.

## WebGPU

```bash
cd tests/browser-smoke
npm run test:webgpu
```

This test uses deterministic HTTP/WebSocket fixtures and Vulkan SwiftShader.
It needs no simulation server or CUDA device. The script enables unsafe WebGPU
and software Vulkan only for its isolated test browser. It asserts actual
WebGPU pipeline submissions, the expected six vertices per particle, no
renderer fallback/errors, PNG capture and download, component filtering,
radial-velocity coloring, and an actual MediaRecorder video download.
The same deterministic test can exercise WebGL without CUDA:

```bash
SMOKE_RENDERER=webgl node webgpu-smoke.mjs
```

Inline transport is used because
Playwright's WebSocket fixture intercepts the page socket; the WebGL test
independently covers the real worker socket.

These software tests verify correctness and compatibility. They do not measure
M4 Max frame rate or verify physical HDR display output. Check Safari and Chrome
on the target Mac, including 60/120 Hz displays, when validating performance.

## Environment overrides

- SMOKE_BASE_URL: isolated WebGL server URL; default http://127.0.0.1:18081.
- SMOKE_OUTPUT_DIR: existing directory for screenshots; defaults to a new
  temporary directory printed with the test result.
- PLAYWRIGHT_MODULE: optional absolute path to an existing Playwright
  index.mjs; normally omitted after npm ci.
- On containers using locally extracted NSS/NSPR libraries, set LD_LIBRARY_PATH
  to that library directory and PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1.
  This skips only Playwright's dependency precheck; the libraries still must exist.

Both scripts exit nonzero on assertion failure and close their browser.

## Numerical studio and projection liquids

`node tests/browser-smoke/lab-smoke.mjs` (repository root) uses HTTP/WebSocket
fixtures and real software WebGL2, without CUDA. It covers Aero, reference WCSPH
and experimental MAC APIC presentation, same-origin navigation, backend
browsing without session mutation, prescribed-density labeling, PNG capture,
mobile layout, idle drawing and context restoration. Set `SMOKE_SPARSE=1` for
the sparse-particle display fixture; neither fixture validates fluid physics.

`node tests/browser-smoke/lab-surface-smoke.mjs` checks analytic depth smoothing,
interior-hole filling, unchanged silhouette bounds and disconnected depth layers.
`node tests/browser-smoke/lab-surface-aliasing.mjs` measures a regular three-layer
APIC marker lattice at three zoom levels, full/52% sampling and five subpixel
camera offsets. It uses the production depth shader and an analytic plane control;
positions and sample identities remain fixed. Both run without CUDA or a server.
For a repeatable anti-aliasing comparison, use fresh output directories:

```bash
SURFACE_MODULE_PATH=/absolute/baseline/surface.mjs \\
  SMOKE_OUTPUT_DIR=/absolute/results/before node tests/browser-smoke/lab-surface-aliasing.mjs
SURFACE_REFERENCE_REPORT=/absolute/results/before/result.json \\
  SURFACE_MAX_RESIDUAL_RATIO=1 SMOKE_OUTPUT_DIR=/absolute/results/after \\
  node tests/browser-smoke/lab-surface-aliasing.mjs
```

The explicit ratio gate rejects any increase in spatial residual, high-frequency
residual or temporal residual in any case. Without it the test is measurement-only
for aliasing, while finite-depth, coverage and layer-separation assertions still
apply. Software-rendered timings do not measure M4 Max performance.

The current projection scene identifies `cuda_mac_apic`, pure affine transfer
with three markers per grid axis and zero PIC/FLIP blend, and the server-reported
`mac_mgpcg` pressure method. The compatibility route/config names still contain
`gravity-maze-flip` / `liquid_flip`; they do not identify the transfer algorithm.
Legacy attached PIC/FLIP sessions keep their own identity and cannot reset
through a newly promoted APIC preset with the same ID. Display draw rate, received
field cadence and physical seconds per compute-wall-second remain separate;
these fixtures do not establish Mac performance or real-time simulation.

With an explicitly reserved GPU window and an isolated, empty lab server:

```bash
SMOKE_BASE_URL=http://127.0.0.1:18082 SMOKE_PRESET=gravity-maze-flip \
  node tests/browser-smoke/lab-live-smoke.mjs
SMOKE_BASE_URL=http://127.0.0.1:18082 SMOKE_PRESET=gravity-maze-flip \
  SMOKE_MAX_WALL_SECONDS=1800 node tests/browser-smoke/lab-liquid-horizon.mjs
```

The first command checks one physical step, paused sampling, reconnect and
cleanup. The second requires 0.5 physical seconds and actual inside-tank maze
passage, recording every batch. Projection acceptance checks configured pressure
residual and volume-drift limits, last-projection dimensionless divergence
≤ 1e-4, and zero numerical warnings/flags/cap hits/wall violations. It never
interprets prescribed density or inapplicable Mach placeholders as validation.
The existing `SMOKE_PRESET=both` horizon command still runs the two reference
scenes (impact and SPH maze), not a substituted projection backend.

Both scripts also accept `SMOKE_PRESET=drop-impact-flip` and
`SMOKE_PRESET=capillary-drop-flip`. These select the actual experimental MAC APIC
capillary backend, check the positive catalog/native surface-tension coefficient,
capillary timestep, interface counts and finite surface-area/energy diagnostics,
and capture the milk presentation. Energy must equal the reported coefficient
times area; this is metadata consistency, not a conservation certificate. Native
warning flags, including the total-energy guard, remain fatal.

New positive-surface-tension APIC sessions additionally require diagnostics ABI3
(configuration remains ABI2): a persistent `advected_level_set` interface,
`closest_point_level_set_normal_divergence` curvature, and no rebuilding from
markers. Current/initial interface volumes must be positive and their reported
relative drift must agree with the volume ratio and stay within 3%, independently
of the existing marker-CIC volume-proxy gate. The UI displays those two drift
measurements separately. Reference SPH and the zero-surface-tension maze do not
inherit these new diagnostic requirements.

The impact horizon is 0.15 physical seconds and requires tagged initial-drop
descent and arrival at the pool. The isolated capillary-drop horizon is also
0.15 seconds, but does **not** require artificial motion from an equilibrium
drop. It is an operational stability check, not a Laplace-pressure,
oscillation-frequency, refinement or optical reference test. All previous horizon
cases and the new isolated drop require the complete canonical marker population.
Only a new `drop-impact-flip` population exceeding the fixed 262144-record budget
uses deterministic `floor(k*N/n)` samples: its report explicitly records the full
population, shown count and sampled-operational scope. Budget, generation and
material population must stay fixed, preserving the selected identities. Native
acceptance separately owns full-population trajectory/contact checks; sampled
browser counts are never called full-population evidence. Lifecycle checks use a
bounded preview independently.
