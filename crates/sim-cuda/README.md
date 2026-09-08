# CUDA solver contracts and validation

The supported GPU target is DGX Spark (`sm_121`). The Rust interface owns one
native state and serializes access through `&mut self`. Set
`CMAKE_CUDA_ARCHITECTURES=121` when building without a locally discoverable GPU.

## Forces and stepping

The isolated particle-mesh field is combined with a global Morton-ordered
short-range gravity tree. All massive components, including outer-halo close
pairs, are sources; SMBHs are handled as explicit point sources. Variable-size
prefix leaves contain at most 32 sources and retain local double-precision
origins for their packed float offsets. Radix splits follow the highest differing
Morton bit, with stable index bits resolving duplicate codes (the
[parallel radix construction](https://developer.nvidia.com/blog/thinking-parallel-part-iii-tree-construction-gpu/)
pattern). They do not split solely at fixed particle-count boundaries, which
can create broad overlapping leaves across Morton discontinuities.
`gravity.opening_angle` controls the tree's acceptance criterion. Uniformly
softened compact nodes can be accepted inside the softening radius after
subtracting the target's own mass and adjusting the center of mass. This avoids
enumerating every pair in unresolved dense clouds.

Warp-coherent traversal opens an internal node if any active target requires
it, preserving or tightening each target's opening criterion while sharing
node loads and control flow. `SIM_CUDA_SCALAR_TREE=1` selects the independent
per-target reference walk; restart tuning must match this choice too.

The default PM field is refreshed every two force builds. Source particles,
stable internal IDs, smoothing lengths, birth times, time bins and acceleration
estimates are permuted together. Stochastic formation uses IDs and a persistent
physical epoch, not the current position in the particle array.

Each base step selects substeps using displacement, each particle's
`sqrt(2 * CFL * softening / acceleration)` limit, and the gas smoothing
length divided by its local acoustic/approach signal. The signal includes the
Jeans pressure floor and artificial viscosity. Slow time bins must satisfy the
same criteria at their doubled step. If the configured cap is insufficient,
the solver continues with that cap, emits a warning, and exposes
`required_substeps`, `selected_substeps`, and `timestep_limited_steps`.
These fields describe maxima within the latest advance and cumulative capped steps;
they do not claim that capped steps meet the accuracy criterion.

Simulation time advances with each drift. Formation is evaluated on physical
epochs separated by eight configured base timesteps, using the actual elapsed
time in its Poisson probability. Birth ages and feedback use that physical
clock, independently of `advance(n)` call boundaries. Changing the integration
resolution can still change the resolved density and therefore the physical
formation history.

## Observations are not integration operations

- `advance` and `step` return inexpensive summaries. Their velocities are
  staggered and potential energy is unavailable (represented by zero).
  Check `velocities_synchronized` and `potential_energy_available` before using
  energy values. The preview protocol carries these provenance flags.
- `download_particles` returns synchronized velocities by applying any deferred
  closing kick to a scratch copy. It does not consume the live pending kick.
- `diagnostics` returns synchronized current-time kinetic energy/momentum and
  full softened Newtonian potential energy. Up to 4,096 particles the potential
  uses an independent double-precision direct sum. Above that it uses the
  current global tree at opening angle `min(0.3, configured opening angle)`,
  with local-origin float node arithmetic and double total reduction, without
  a mesh self term or stale density cache. The first call can establish the initial force cache, but
  subsequent observations do not change continuation state.

Newtonian kinetic plus potential energy is not a conserved energy for the
isothermal gas model with viscosity, pressure floor, formation and feedback,
nor for the optional velocity-dependent PN correction. The implemented PN term
is a test-mass 1PN approximation, not a complete comparable-mass relativistic
integrator. Precession and timestep/mesh/particle-count convergence remain
necessary scientific validation beyond the smoke/regression suite.

## Exact restart state

`checkpoint_bytes` captures the native `GCUDA001` continuation format without
synchronizing away deferred kicks. `from_checkpoint(config, bytes)` restores
particles, internal IDs, birth times, smoothing lengths, time bins, physical
clocks, pending kicks, current acceleration/hydro caches, global tree and PM
fields. Scratch buffers are rebuilt. Configuration and force-affecting tuning
must match; malformed dimensions, indices, IDs, booleans, clocks and non-finite
state are rejected. The server wraps these opaque bytes in its versioned,
checksummed, atomic checkpoint container.

Capture and immediate restore preserve serialized continuation state byte for
byte. Future trajectories are equivalent to floating-point roundoff, not a
cross-device bitwise determinism promise: subsequent CIC deposits use floating
atomic additions whose ordering can vary between independent CUDA launches.
Those differences can amplify in chaotic or underresolved close encounters;
the continuation regression uses adaptive, uncapped timesteps and compares
against independent uninterrupted-repeat variability.
The native format is for the supported little-endian host/CUDA ABI; it is not
an interchange format for other solvers. Particle-only exports are deliberately
not exact restarts.

Native creation and restore reject finite-but-unrepresentable inputs too:
particle coordinates are limited to ±`1e8` kpc per axis, velocities to ±`1e6`
km/s per axis, individual masses to `1e16` solar masses, and softenings to
`1e-6..1e5` kpc. These numerical envelopes allow headroom beyond the stricter
public galaxy-center/bulk-motion inputs; they are not claims of physical
validity at those extremes. Restart domains are limited to `1e9` kpc and
physical clocks to `1e9` Myr; pending kicks cannot exceed one configured base
step, and gas smoothing lengths must remain in the solver's `0.05..0.45` kpc
range. Gas-grid dimensions are coarsened in double precision within a bounded
64-iteration loop before any integer conversion, with at most 4,194,304 cells.

## Reproducible checks

Run GPU tests serially and keep other GPU sessions idle:

```sh
cargo test -p sim-cuda --lib -- --ignored --test-threads=1
cargo run --release -p sim-cuda --bin force_check -- \
  --samples 300 --json --max-p99 0.05 --max-error 0.10
cargo run --release -p sim-cuda --bin solver_diag -- \
  --preset major-merger-debug --analytic-ics --collisionless \
  --isolate-galaxy 0 --steps 100 --batch 10 --json
```

The force checker uses production reordering and PM settings by default,
preserves stable sample identities, and compares to a direct sum. Its default
sample is component-stratified; `--random-sampling` reproduces the historical
random-sample sequence. `--reference-settings` explicitly selects the old
reorder-disabled/PM-every-build comparison. Thresholds are fractions and fail
the process when exceeded. Sweep `--opening-angle`, mesh resolution and physical
state rather than treating one passing initial condition as an accuracy proof.

`SIM_CUDA_PROFILE_FORCE_STAGES=1` inserts synchronization around stages and is
useful for attribution, not uncontaminated throughput measurements. Keep raw
JSONL/JSON artifacts and distinguish early-state, dense-state, simulation-only
and observation-inclusive timings. The dedicated coincident-cloud regression
prints scaling timings and guards against reintroducing dense all-pairs work.

The `SIM_CUDA_SHORT_RANGE_BARYONS_ONLY` and
`SIM_CUDA_SHORT_RANGE_TARGET_BARYONS_ONLY` overrides intentionally change the
force model and are diagnostic experiments, not validated production modes.
