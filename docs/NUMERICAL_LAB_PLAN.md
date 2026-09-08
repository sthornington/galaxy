# Numerical Lab: CUDA solvers, WebGL presentation

This extends the existing Galaxy project without replacing its solver, units,
preview protocol, checkpoints or live sessions. The first additional modules
are low-Mach 3D viscous aerodynamics and free-surface liquids under gravity.
The fluid showcase targets are drop impact into a pool and water descending
through a three-dimensional maze. Droplet rebound involving a thin air film
is a validation target, not permission to add a scripted collision response.

Deployment update: the user subsequently requested a unified tabbed UI on
the original port 8080 and explicitly authorized discarding the old paused
Galaxy session. The current deployment therefore uses one server for all
three tabs; the earlier sidecar/preservation plan below records its original
constraint, not a requirement to keep using a second port.

## Delivery boundaries

1. Add isolated `sim-lab-core` types/protocol and `sim-lab` native CUDA backend.
2. Validate the aerodynamic kernel against analytic viscous-flow references.
3. Validate liquid mass, gravity, wall support, capillarity and step refinement.
4. Add bounded session ownership, separate SI telemetry and streaming routes.
5. Add a WebGL2-only studio with independent camera/render cadence, field
   inspection, liquid shading and honest numerical/performance indicators.
6. Run portable, GPU, real-browser and resource/lifecycle regressions; measure
   throughput separately from render/network speed on the Spark.
7. Deliver a paired release beside the live Galaxy process if preserving its
   unsaved paused session prevents an in-place upgrade. Do not discard it.

The initial aerodynamics method is D3Q19 two-relaxation-time lattice Boltzmann,
with viscous low-Mach limits and explicitly described wall/periodic boundaries.
This is not automatically a validated high-Reynolds-number aircraft solver.
The initial liquid method is weakly-compressible SPH with gravity, viscosity,
surface tension and pressure-supported solid walls. A liquid-only atmospheric
boundary does not resolve air cushioning, bubbles or noncoalescing rebound.
Published results must state which of these phenomena are actually modeled.

### Current gate status

The architecture, native solvers, streaming studio and analytic airflow tests
are implemented. Liquid validation is **not complete**: the strict static-drop
spurious-current and momentum gates still fail. Consequently, the
maze ships as an explicitly zero-surface-tension gravity/inertial experiment,
and the capillary/impact cases remain visibly experimental. See the
[measurement ledger](NUMERICAL_LAB_VALIDATION.md) for executed checks.

Before claiming the requested physically correct milk splash/rebound, resolve
those capillary failures without fitting sigma or hiding unwanted currents;
establish spatial/timestep and numerical-viscosity sensitivity; validate wall
contact and a genuinely curved bowl; then add and validate the gas/film physics
needed for noncoalescing rebound. Profiling or a divergence-free pressure
projection can address the liquid solver's acoustic-step cost, but must retain
the same conservation and convergence gates. Mac render/10GbE measurements
remain separate from CUDA-throughput acceptance.

## Integration contract (version 1)

New routes do not overload Galaxy's kiloparsec-based GPKT packets:

- `GET /api/lab/catalog`: `{version:1, presets:[...], limits:{...}}`.
- `GET /api/lab/sessions`: array of session summaries.
- `POST /api/lab/sessions`: `{preset_id, preview_budget?}`; optional validated
  `config` overrides are exposed only if their types/limits are supported.
- `GET /api/lab/sessions/{id}`: current summary.
- `POST /api/lab/sessions/{id}/{play,pause,step,stop}`; step body `{steps:1}`.
- `POST /api/lab/sessions/{id}/preview`: `{budget:32768}`; same-time refresh.
- `GET /ws/lab/{id}`: NLM1 binary frames. Client acknowledges every accepted
  or discarded packet with text `ack`. Reconnection gets the current frame.

Session summary fields: `id, preset_id, module` (`aero` or `liquid`), `title`,
`state` (`initializing`, `paused`, `running`, `stopped`, `failed`), `time_s`,
`completed_steps`, `preview_budget`, `sample_count`, `frame_sequence`,
`sampling_generation`, `last_error`, `config`, `bounds_m:[xmin,ymin,zmin,xmax,ymax,zmax]`,
`geometry:[...]`, `diagnostics:{...}`, `performance:{...}`, `limitations:[...]`.
Catalog presets have `id,module,title,description,config,bounds_m,geometry,limitations`.
Geometry primitives: `{kind:"box",center:[x,y,z],size:[sx,sy,sz]}`,
`{kind:"sphere",center:[x,y,z],radius:r}`, or
`{kind:"foil",center:[x,y,z],chord:c,span:s,angle_deg:a}`. These must describe
the actual native geometry, not an unrelated display model. Liquid wall-particle
samples may also be provided as geometry points if that is more faithful.

NLM1 is little-endian, with a 128-byte header and 32-byte records. Every record
is eight f32 values: position XYZ in meters, velocity XYZ in meters/second,
scalar and auxiliary. Aero scalar is gauge pressure (Pa), auxiliary is the
solid-cell mask. Liquid scalar is density (kg/m³), auxiliary is pressure (Pa).
Eulerian aero samples are field samples, not advected physical particles.

| Offset | Type | Meaning |
| ---: | --- | --- |
| 0 | 4 bytes | ASCII `NLM1` |
| 4 | u32 | Version 1 |
| 8 | u32 | Module: aero 1, liquid 2 |
| 12 | u32 | Record count |
| 16 | u64 | Monotonic frame sequence |
| 24 | f64 | Physical time (seconds) |
| 32 | f64 | Configured physical base step (seconds) |
| 40 | 6 × f32 | Bounds xmin,ymin,zmin,xmax,ymax,zmax |
| 64 | u32 | Record stride, 32 |
| 68 | u32 | Flags, reserved zero in v1 |
| 72 | 3 × u32 | Original Eulerian grid dimensions, zero for particles |
| 84 | u32 | Uniform sample stride per grid axis, zero for particles |
| 88 | 2 × f32 | Scalar min/max |
| 96 | 2 × f32 | Auxiliary min/max |
| 104 | f64 | Last measured average seconds/base step |
| 112 | u64 | Completed physical base steps |
| 120 | u32 | Sampling generation |
| 124 | u32 | Reserved zero |

Root owns these contracts, Cargo/CMake/build integration, Rust adapters,
session/API code and acceptance. The aerodynamic and liquid solver agents own
their separate native translation units and methods documents. The frontend
agent owns only new `/static/lab/` assets and lab browser/JS tests. GPU execution
is serialized by explicit handoff; the existing Galaxy session is never ended
as a side effect of validation or release.
