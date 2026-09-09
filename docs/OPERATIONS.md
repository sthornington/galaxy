# DGX Spark + M4 Max

The Spark runs CUDA physics and serves a compact particle stream. The Mac runs
the camera, interpolation, and rendering locally. Display FPS and simulation
steps/second are different measurements: a smooth camera does not require a
120 Hz million-particle physics solver.

The same port-8080 UI now contains Galaxy, Aerodynamics, Liquids and Singularity tabs.
Galaxy uses `/`; the numerical modules use `/lab/?module=aero` and
`/lab/?module=liquid`; the computed paper-inner-core animation uses `/singularity/`.
All APIs and WebSockets share that server and origin.
Do not configure a second published lab port for the unified deployment.
Unset legacy `SIM_GALAXY_URL`, `SIM_GALAXY_PORT` and `SIM_SESSION_COOKIE_NAME`
sidecar overrides when starting it. See the [studio guide](NUMERICAL_STUDIO.md)
for the liquid models' current experimental limitations.

## Build and run on the Spark

The tested host toolchain is Rust 1.97.0, CUDA 13.3, and GB10 (`sm_121`).
Builds need CMake, a C++ compiler, CUDA/cuFFT, the Rust
`wasm32-unknown-unknown` target, and wasm-pack. Cargo.lock is checked in.

```bash
./scripts/build-release.sh
# Use the immutable release directory printed by the build:
SIM_SERVER_ADDR=0.0.0.0:8080 \
SIM_STATIC_DIR=/path/to/release/static \
SIM_SNAPSHOT_ROOT=/path/to/persistent/snapshots \
/path/to/release/sim-server
```

Source development uses `./scripts/run-server.sh`; its default bind is
loopback. Keep the process in a supervisor for unattended use. An immutable
release keeps the server and its versioned browser protocol together while
you edit or build the next version.
The release includes `BUILD_REVISION` and `SOURCE_SHA256`; dirty builds include
the source fingerprint in their revision. The build refuses to publish if
source files change while it is compiling. `/api/health` reports the embedded
build revision so you can check which binary is actually serving the browser.

**Standing project deployment preference (2026-09-07):** the user authorizes
automatic service restarts when deploying a validated release, even if a
simulation is running or paused. Do not block an otherwise ready deployment
to preserve in-memory runs or request restart approval again. Those unsaved
runs may be discarded; this permission does **not** authorize deleting saved
checkpoints, exports, snapshots or other persistent files. Preserve the
persistent storage paths and authentication/network configuration, use the
supervisor's orderly shutdown, and verify the new health revision and paired
assets after restart. This preference does not bypass numerical or release
validation and does not automatically resume a simulation.

For this notebook-based development container, the release includes a small
standard-library Python supervisor. Use the exact immutable release path
printed by the builder:

```bash
SIM_SERVER_ADDR=0.0.0.0:8080 \
SIM_SNAPSHOT_ROOT=/galaxy/output/snapshots \
nohup setsid python3 /path/to/release/supervise-release.py \
  --release /path/to/release --state-dir /galaxy/output/service \
  >> /galaxy/output/sim-server.log 2>&1 < /dev/null &

python3 /path/to/release/supervise-release.py \
  --state-dir /galaxy/output/service --status
# Validated deployments may discard in-memory runs under the standing preference:
python3 /path/to/release/supervise-release.py \
  --state-dir /galaxy/output/service --stop
```

The supervisor pins the matching static directory, prevents duplicate owners,
and restarts nonzero server exits with bounded backoff (at most five restarts
per ten minutes). Its private control socket avoids signaling a reused PID.
A requested shutdown allows 30 seconds before terminating its owned child.
It never automatically resumes a simulation: only explicitly saved
checkpoints survive a crash. Terminal disconnection is supported; container
or host restart still needs external service/container startup configuration.
Do not launch a second server on the same port until the old listener has
stopped. In-memory runs may be ended for a validated deployment under the
standing preference above; existing saved files must remain intact.

The separate runtime image excludes development agents, notebook servers,
source trees, and personal credential mounts:

```bash
docker build -f Dockerfile.runtime \
  --build-arg SIM_BUILD_REVISION="$(git rev-parse HEAD)" \
  -t galaxy-runtime:latest .
./scripts/run-runtime.sh
```

The runtime launcher publishes on `127.0.0.1:8080` by default; connect through
the SSH tunnel below or a local TLS reverse proxy. Direct LAN publishing must
be explicit, for example `BIND_ADDRESS=0.0.0.0 ./scripts/run-runtime.sh` (all
interfaces), or set `BIND_ADDRESS` to the Spark's dedicated 10GbE IP. Configure
`SIM_ACCESS_TOKEN` before non-loopback use and keep the connection encrypted
with HTTPS/SSH; the launcher warns when LAN publishing has no token.

The launcher uses a named `galaxy-snapshots` volume, drops Linux capabilities,
runs the image's unprivileged user, and refuses to replace an existing
container. Its NVIDIA device injection requires a working
[Container Device Interface setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html).
The Docker build has not been validated inside environments without Docker;
host release validation does not imply that the image itself was tested.

## Connect the Mac

For an explicitly LAN-bound server, open `http://SPARK_HOST:8080/` on the wired
network; the default runtime launch requires the SSH tunnel below instead.
Start at **High** detail
(approximately 512k preview particles); increase only while the displayed
render FPS and frame freshness remain healthy. The simulated population is
independent of this preview budget. A 512k uncompressed frame is about 8 MiB;
at 30 frames/s that is about 2.0 Gbit/s before overhead. Delta encoding can
reduce this, but 10 GbE link speed is not a measurement of application
throughput.

For immediate exploration, open **Interactive Major Merger** first. It
explicitly simulates 254,002 particles (102,002 visible stars/gas/SMBHs), while
the separate **Equal-Mass Major Merger** retains the full 2,540,002 population.
The interactive scene uses shorter base steps and a larger substep allowance;
these replace its old debug cadence. Full-resolution defaults also use
0.1 Myr base steps and now allow 32 adaptive substeps to avoid the measured
initial accuracy-cap hits. Neither change reduces an existing run's particle
population. [Measured results](VALIDATION.md) separate physics cost from
display smoothness and document the accuracy/performance tradeoff.
The interactive encounter allows up to 64 substeps: its dense phase needs
more than the initial four. A larger ceiling does not force unused substeps.

WebGL2 is available on an ordinary LAN HTTP connection. WebGPU requires a
[secure context](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API).
Use HTTPS with a certificate trusted by the Mac for a direct WebGPU connection,
or forward a loopback port over SSH:

```bash
ssh -N -L 8080:127.0.0.1:8080 USER@SPARK_HOST
```

Then open `http://localhost:8080/`. The tunnel is encrypted but can impose
its own throughput/CPU limit. The viewer detects available renderers;
`?renderer=webgl`, `?renderer=webgpu`, `?renderer=wasm`, and `?renderer=json`
are useful for diagnosis. WebGPU availability is checked at runtime, not
inferred from the Mac's model name.

For meaningful Mac measurements, use the normal display resolution, connect
power, disable Low Power Mode, and record the browser/version, display refresh
rate, rendered count, FPS, and frame freshness. Repeat during a dense
collision, not just the initial scene. Linux software-rendered browser tests
establish correctness, not M4 Max frame rates.

## Network safety

This is a single-owner simulation service, not a multi-tenant public host.
Use a private trusted LAN, a VPN/SSH tunnel, or a TLS reverse proxy. Do not
publish the development notebook or Docker socket. The development launcher
binds its notebook port to loopback and deliberately refuses to destroy a
pre-existing container. Access to the service permits allocating GPU work and
saving simulation data. Resource limits are not a substitute for network
isolation.

Set `SIM_ACCESS_TOKEN` in the server's environment to require the browser's
login gate (the runtime launcher forwards it without putting its value on the
command line). Use HTTPS or SSH when sending that token. API clients may use
`Authorization: Bearer TOKEN`; browser login receives an HttpOnly, SameSite
session cookie. Cross-origin API/WebSocket requests are rejected unless
explicitly listed in comma-separated `SIM_ALLOWED_ORIGINS`. This is still a
single-owner gate, not separate user accounts or per-session authorization.

Default server-wide admission is four sessions and 20 million particles,
with at most eight million particles in any one configuration. Override
`SIM_SERVER_MAX_SESSIONS` / `SIM_SERVER_MAX_PARTICLES` deliberately. Checkpoint
storage defaults to 64 committed checkpoints and 64 GiB total under
`SIM_SNAPSHOT_ROOT`; `SIM_MAX_CHECKPOINTS` / `SIM_MAX_SNAPSHOT_BYTES` change
these limits. The server never automatically deletes old saves. Automatic
checkpoint cadence is zero by default; positive `snapshots.cadence_steps`
opts in. A failed automatic save suspends further automatic saves and reports
the error without stopping physics.

Equilibrium inputs are restricted to the snapshot root or
`SIM_EQUILIBRIUM_ROOT` (default `assets/equilibrium`). A restart checkpoint
contains its complete backend state and does not depend on the original
equilibrium file. Keep the complete snapshot root in backups; particle export
manifests refer to immutable generation directories, so copying just
`manifest.json` is insufficient. The `.galaxy` checkpoint download is a
self-contained artifact with integrity checks.

## Validation

Ordinary unit tests do not need the GPU:

```bash
cargo test --locked -p sim-core
cargo check --locked -p sim-viewer --target wasm32-unknown-unknown
node --test tests/*.test.mjs
```

Serialize native tests and benchmarks on the Spark. An active UI simulation
will contaminate the timing results:

```bash
cargo test --locked --workspace -- --test-threads=1
cargo test --locked --workspace -- --ignored --test-threads=1
cargo build --locked --release -p sim-cuda --bins
target/release/force_check --samples 300 --json
target/release/solver_diag --preset major-merger-debug --analytic-ics \
  --collisionless --steps 25 --batch 5 --json
target/release/sim_bench --preset major-merger --steps 12 --batch 4 --preview 524288
```

`force_check` tests production reorder/PM settings by default. Supply
`--max-p99` and `--max-error` to turn measured accuracy into failing gates.
`solver_diag` reports fresh epochs against true t=0, has explicit structural
and energy gates, and does no hidden relaxation by default. Its potential
energy is still a solver estimate. Isothermal gas dissipates mechanical
energy, so a collisionless conservation gate cannot be reused for gas runs.
Mechanical-energy gates require `--collisionless --newtonian`: the reported
energy does not contain the optional PN correction's energy terms.

Low-latency session/preview summaries do not perform an extra force evaluation
or potential solve: consult `potential_energy_available` and
`velocities_synchronized` before interpreting their energy fields. The fresh
diagnostic tool explicitly requests synchronized velocities and current
softened gravitational potential (direct summation for up to 4,096 particles,
a tighter full-range tree estimate above that). Timestep-cap telemetry reports
when the configured integration limit prevented the requested accuracy;
`solver_diag --fail-on-timestep-limit` turns that warning into a failing gate.

`python3 scripts/validate-science.py` saves raw results, configuration,
toolchain/device provenance, force gates, and equal-physical-time timestep
sweeps under `output/validation/`. Its default force gates are p99 below 5%
and maximum below 10%; stability thresholds are explicit command-line
options. A passing force sample is not a universal force-accuracy guarantee,
and an equal-time sweep by itself is not proof of convergence order.
Use `--isolate-galaxy 0 --max-substeps 32 --fail-on-timestep-limit` for an
isolated, uncapped validation sweep; choose structural/energy thresholds
explicitly for the physical experiment. The maximum may need further tuning
if the system evolves toward a denser state.

`sim_bench` measures simulation advance separately from optional preview
capture, without a fresh potential solve or full particle readback. It reports
initialization time, batch-average step times, simulated Myr/second, and
timestep-cap telemetry. Compare physical time per wall second and declared
accuracy settings, not just base-step counts. Fresh scientific diagnostics
can be substantially more expensive than the live preview path.

Run integration smoke tests against an isolated server and disposable
snapshot root. The headless script creates a small, explicitly gas-bounded
fixture and always stops its session:

```bash
SIM_SERVER_ADDR=127.0.0.1:18081 SIM_SNAPSHOT_ROOT=/tmp/galaxy-smoke-snapshots \
  target/release/sim-server
# In a second shell (aiohttp and websockets are required):
python3 scripts/live_headless_smoke.py --base-url http://127.0.0.1:18081
```

The browser harness is documented in `tests/browser-smoke/README.md`.
GitHub Actions runs portable checks; the manually triggered GPU workflow
requires a labeled, trusted Spark runner. No GPU CI result should be inferred
from a portable-only run.
