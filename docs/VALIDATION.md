# Release validation — DGX Spark, 2026-09-06

These measurements were taken on this NVIDIA GB10 host with CUDA 13.3 and
Rust 1.97.0. GPU jobs were serialized and the existing server had no active
sessions. Raw evidence is retained in `output/validation/`. They are not
measurements of the Mac, Safari, a physical HDR display, or the 10 GbE link.

## Physics and performance

The default production-path, component-stratified 300-particle direct-force
comparison has relative error p99 **1.66%**, maximum **2.25%**. A separate
historical random sample gives p99 **2.20%**, maximum **2.49%**, compared with
the original audit's 16.85% and 89.02%. These are initial-state samples, not
universal error bounds. The default opening angle remains 0.55.

Three collisionless, Newtonian 224,002-particle merger runs reached the same
20 Myr epoch using base steps of 0.2, 0.1 and 0.05 Myr. All passed the declared
1% estimated-energy-drift gate and the zero-capped-step gate. Final absolute
energy changes relative to true t=0 were **0.1276%, 0.1312%, and 0.1310%**.
The non-monotonic residual includes force/potential approximations: this is
not a convergence-order certificate. Merger disk height changes are reported,
not treated as isolated-equilibrium measurements.
Evidence: `20260906T162340.888211Z/report.json`.

An independent 118,401-particle isolated-primary sweep at the same timesteps
also reached 20 Myr without capped steps. Final estimated energy drift was
0.0026–0.0030%; disk half-mass radius changed from 4.371 kpc to 4.406–4.407
kpc and RMS height from 0.351 kpc to 0.329–0.338 kpc. This is a short-horizon
structural check, not proof of exact equilibrium.
Evidence: `20260906T162937.880213Z/report.json`.

Short early-state throughput, including gas, with analytic ICs and seed 42:

| Scene | Simulated particles | Base step / cap | Median seconds/base step | Simulated Myr/second | Capped steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interactive Major Merger | 254,002 | 0.1 Myr / 64 | 0.0467 | 2.148 | 0 / 20 |
| Equal-Mass Major Merger | 2,540,002 | 0.1 Myr / 32 | 0.8539 | 0.117 | 0 / 12 |

Medians are of four-step batch averages, not individual-step latency
percentiles. Timings exclude initialization, preview capture, fresh potential
diagnostics, network delivery and rendering. The interactive scene has
102,002 visible stars/gas/SMBHs; dark matter still participates in physics.
The full population has not been reduced. Evidence:
`interactive-final.jsonl` and `major-final-uncapped.jsonl`.

The interactive scene also completed **100 Myr / 1,000 base steps with gas**,
finite diagnostics and zero capped steps. Advance time was 210.3 seconds
(0.475 simulated Myr/second); 100-step batch averages ranged from 0.046 to
0.296 seconds/base step as the encounter became denser. Its peak requirement
was 40 substeps. This is why the released interactive ceiling is 64, not the
provisional 16, which hit caps in the longer run. The interrupted capped
experiment is retained in `interactive-100myr-final.jsonl`; the accepted run
is `interactive-100myr-uncapped.jsonl`. This gas run establishes bounded-horizon
stability, not a conserved-energy or evolved-state force-accuracy certificate.

Full-resolution early physics is **slower than the old solver**, whose audit
baseline was 0.204–0.224 seconds per 0.2 Myr step. The new solver covers
previously missed close halo forces and enforces stronger timestep criteria.
Its first provisional tree took 9.795 seconds/base step; variable-prefix
leaves and warp-coherent traversal reduced that to about 0.72 seconds at the
old, accuracy-capped cadence. That old cap is no longer the preset default.
Do not confuse optimization against the provisional tree with a speedup
against the original application, or compare different base steps without
also comparing physical time advanced.

Opening angles 0.7 and 0.8 passed the initial 5% p99 / 10% maximum force gates
and improved early throughput, but they remain optional experiments rather
than changed defaults. A realistic late-merger, equal-error-budget speedup
over the original solver has not been established.

All 16 presets were additionally initialized at their full declared analytic
particle counts and advanced two base steps. Every run was finite and had
zero capped steps. This checks startup, not the entire encounter. Defaults
now use 0.1 Myr / 32 substeps, with the interactive scene allowing 64 and the
collapse scenes using their explicit 0.05 Myr / 16 settings. Monitor cap telemetry as density
and velocities evolve. Evidence: `preset-final-*.jsonl`.

The coincident, uniformly softened cloud regression evolves 1,024, 8,192 and
65,536 particles in roughly 1.5, 2.9 and 7.0 ms for three steps, respectively.
It guards the former dense all-pairs failure mode; it does not bound the
worst-case traversal cost of every heterogeneous distribution.

## Contracts and reproducibility

- Core: 20 unit tests and five IC/configuration integration tests.
- Server: 19 unit tests and a portable checkpoint-fixture identity test.
- GPU: 23 native tests and the real HTTP lifecycle/restart test. The shared
  test fixture retains its previous physical durations despite faster preset
  publication cadence; thresholds were not loosened.
- Browser contracts: 22 Node tests. Linux Chromium software WebGPU and WebGL
  render actual particles, support filtering/velocity views, and produce
  actual PNG and video downloads. These do not establish hardware FPS.
- Workspace Clippy with warnings denied, formatting, and WASM-target checks
  pass. The scientific runner has portable failure/provenance tests.
- Eight Python regressions cover the scientific runner and bounded-restart
  release supervisor, including signal forwarding, private control, duplicate
  ownership, restart limits, immutable asset paths and forced shutdown.
- Checkpoint capture and immediate restore are byte-exact. Future integration
  is roundoff-equivalent, not bitwise deterministic across independent CUDA
  launches. The fresh-registry HTTP test also deletes its original IC files,
  verifies saved clocks/counts, and compares subsequent tagged particles.
- Four checkpoint tests pass CUDA memory checking with zero reported errors.
- Finite-extreme particle/configuration/checkpoint inputs are rejected before
  upload; gas-grid dimensions are coarsened before checked integer conversion.
  The additional near-envelope domain regression also passes memory checking.
- Adaptive-checkpoint and coincident-cloud tests pass CUDA synchronization
  checking with zero reported errors for the warp-coherent traversal.

Native contracts, approximation domains and validation commands are in
[the solver methods](../crates/sim-cuda/README.md). The raw reports preserve
provisional and failed experiments; their presence is not a claim that every
experiment passed or was shipped.

## Host release acceptance

The paired release `3d4a34ca9fec-dirty-4d7c1f9cc36b` is deployed on the
existing port 8080 under bounded crash supervision. Its health revision,
v3 protocols, served JavaScript/WASM and interactive preset settings were
verified. Existing particle exports compare unchanged with the preservation
copy, and isolated test sessions/servers were stopped.

The final release passed authenticated live HTTP/WebSocket checkpoint
save/export/import/resume, rejected unauthenticated API requests and untrusted
origins, and correctly restored clocks/counts. The real browser lifecycle test
passed on the preceding paired candidate; the only runtime change afterward
was the interactive substep ceiling. See
[the implementation log](../IMPLEMENTATION_LOG.md) for exact release and
artifact locations. Normal LAN access was preserved, without silently
enabling a new token requirement on the owner's endpoint.

## Remaining validation boundaries

Long-horizon particle-count/mesh/timestep convergence, calibrated equilibrium
ICs, SPH reference problems, PN precession/comparable-mass relativistic
validation, and realistic late-state performance remain research work.
The presets and feedback model are illustrative, not calibrated observations.
The runtime Docker image cannot be built here because Docker is unavailable.
The host release is validated separately; it does not certify that image.

For the target Mac, measure actual display FPS, frame freshness, memory,
Safari/Chrome behavior and wired throughput using
[the operations checklist](OPERATIONS.md). Secure-context WebGPU and an
independent renderer clock enable the intended architecture, but are not a
substitute for measurements on the M4 Max.
