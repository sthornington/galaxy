# Galaxy

A GPU galactic simulation for the DGX Spark, with a locally rendered browser
viewer for an M4 Max MacBook Pro over 10 GbE.

The Spark evolves the full particle population; the Mac renders a bounded
sample with adaptive render resolution using WebGPU or WebGL2, with
WASM/Canvas fallbacks. Rendering,
camera movement, and interpolation run independently of physics throughput.

The unified studio on the original **port 8080** has **Galaxy**, **Aerodynamics**
and **Liquids** navigation tabs. Galaxy is at `/`; the other tabs use
`/lab/?module=aero` and `/lab/?module=liquid` on the same server and origin.
The numerical lab adds custom CUDA solvers for 3D low-speed airflow and
free-surface liquids, with a WebGL2 presentation layer. Its first
liquid experiments are a milk-like drop hitting a pool, an isolated capillary
drop, and water descending through a four-baffle 3D maze. These use SI units
and a separate protocol; Galaxy sessions and checkpoint formats are unchanged.
The **Incompressible MAC APIC** solver choice is separate from **Reference
WCSPH**. Its source catalog contains the covered zero-surface-tension maze plus
new `drop-impact-flip` and `capillary-drop-flip` experiments with physical
surface tension. The v19 capillary method transports a persistent,
particle-corrected level set; local escaped-particle correction changes its zero
set without changing material mass. This is distinct from the zero-set-pinned
distance maintenance. Its measured volume drift is separate from the marker-CIC volume proxy and
from display-surface smoothing. Constant density remains an assumption, not
evidence of a successful pressure solve.

The APIC impact preset now releases the drop with **60 mm clearance above the pool**
in a 96 mm-tall tank (previously 21 mm clearance). WCSPH retains the lower
reference height: a 60 mm control exceeded its density and Mach limits at
impact. The archived impact results below use the earlier, lower release
point and do not validate the stronger APIC impact or its jet shape.

**Earlier lower-drop broad-pool impact passes 0.15 s; v20 fails its 0.30 s extension.**
V19 passes all ten [non-impact cases](output/validation/capillary-20260907/v19-nonimpact/report.json),
28 particle-level-set operator/contract cases, two rollback cases and 14
zero-surface-tension cases in three repeats. The source preset now uses the
**60 mm-square pool, R8/m3** geometry: its 6 mm drop radius spans eight pressure
cells, with three markers per axis. V19 passes 0.15 s in
[two runs](output/validation/capillary-20260907/v19-broad-bowl-controls/run-2/report.json)
and a [0.30 s extension](output/validation/capillary-20260907/v19-broad-bowl-extension/run-1/report.json).
This changed scene does not repair the retained
[narrow-pool impact failure at 0.1268316 s](output/validation/capillary-20260907/v19-impact/report.json).
Subgrid liquid films remain unresolved; separate
[two- and four-cell slanted-gap tests](output/validation/capillary-20260907/v14-projected.jsonl)
also fail the unchanged flat-curvature gate. The coarser
[R6/m3 reference control](output/validation/capillary-20260907/v19-r6-characterization/run-1/report.json)
fails the 10% oscillation-frequency gate and is **rejected, not adopted**,
despite passing its broad-pool trajectories.
V20 only changes host-side geometry reuse; all 67 compiled kernel bodies match
v19, and eight exact-byte cache cases, two rollback cases and
[all ten non-impact cases](output/validation/capillary-20260907/v20-nonimpact/report.json)
pass. Its [three strict R8 references](output/validation/capillary-20260907/v20-r8-characterization/run-1/report.json)
and [0.15 s broad-pool run](output/validation/capillary-20260907/v20-broad-bowl-015/report.json)
pass, but its [0.30 s extension](output/validation/capillary-20260907/v20-broad-bowl-030/report.json)
fails at **0.289415806 s**, flag 65536. The earlier v19 extension pass cannot be
transferred to v20; longer-horizon qualification remains unresolved.
Installed-release and browser checks are separate evidence. The v19 gradient-angle
disagreement count is resolution telemetry, not a hard rejection or proof of
accurate curvature; the physical acceptance gates are unchanged. Configuration
remains ABI2; diagnostics are ABI4 (448 bytes). Check the running service's
build revision for deployment identity. Native trajectory passes are not
immutable-release/browser acceptance or Mac FPS measurements.
See the
[new preset instructions](docs/NUMERICAL_STUDIO.md#pending-incompressible-capillary-drops)
and [independent acceptance gates](docs/CAPILLARY_ACCEPTANCE.md).

Liquids remain experimental. An earlier tested immutable release was
`3d4a34ca9fec-dirty-efdb7e64a139`, with scoped native source `015da7b6…`;
its deployment and SPH checks are historical evidence, not a description of
the currently running binary. Its covered maze passes
the full 0.5-second CUDA-to-WebGL browser test: 1,605/9,400 samples reach the
interior bottom bay, with no scientific warnings and successful cleanup.
Balanced impact reaches 0.15 seconds with clean physics and rendering; that
harness remains recorded as failed because an external SIGTERM prevented
cleanup. A separate impact lifecycle test on the same persistent release
passes, including cleanup. The signal sender is unknown.

For the reference SPH backend, strict isolated capillary-drop checks pass at
both catalog resolutions.
These are bounded numerical checks, not validated splash shape, milk rheology,
wetting or noncoalescing air-film rebound. Expect slow-motion computation and
coarse reconstructed surfaces, not real-time or photorealistic liquid.
Only non-capillary configurations use the analytic near-pair diffusion limit;
capillary cases retain the original near-pair rejection limitation. Sample
clumping and arithmetic sensitivity remain limitations. The covered maze's
sample positions include numerical transport, and its unmodeled gas stays at
ambient pressure; its pass does not validate the earlier failed open maze.
SPH impact and covered maze offer **Balanced only**. High SPH maze failed and
High SPH impact has no full-horizon proof; the SPH capillary drop retains
Balanced and High. The new APIC drops offer Balanced only while acceptance
remains pending; the older SPH passes do not validate this different method.
Airflow has analytic viscous-flow reference tests, not validated aircraft force
coefficients. See the [measured passes and remaining failures](docs/NUMERICAL_LAB_VALIDATION.md).
See the [studio guide](docs/NUMERICAL_STUDIO.md),
[architecture and delivery boundaries](docs/NUMERICAL_LAB_PLAN.md),
[airflow method and measurements](docs/AERODYNAMICS.md), and
[liquid method and validation limits](docs/LIQUIDS.md).

## Singularity explorer

The **Singularity** tab at `/singularity/` animates the **computed paper inner
core**: nonlinear profile construction on the Spark, CUDA material trajectories,
and WebGL2 heads/trails with interpolation on the Mac. Particles contract
radially and move axially in the computed field; this is no longer the Gaussian
illustration. The growing fixed-origin axial velocity is shown beside the
remaining-time clock and logarithmic history plot.

Controls include autoplay/pause/scrubbing, detail, signed axial velocity,
logarithmic speed and pressure colors, core-following and fixed-time-scale
views. The radial display magnification of `sqrt(Lambda)=10^9` is explicit.
Playback stops at finite `S=80`, not at a floating-point infinity.

This is **not the complete corrected Navier–Stokes paper solution**: outer
matching, oscillatory corrections and smooth forcing remain absent. The
unrepresentably small swirl is explicitly omitted from this finite-window
meridional transport approximation. No Gaussian fallback or independent PDE
evolution is claimed. See [the animated demo and validation](docs/paper-core-demo.md)
and [the full reconstruction's remaining gates](docs/navier-stokes-reconstruction.md).

## Run

```bash
./scripts/build-release.sh
```

Launch the immutable release printed by that script and open the server from
the Mac. See [operations and Mac setup](docs/OPERATIONS.md) for networking,
secure-context WebGPU, the runtime image, and reproducible validation commands.
Start with **Interactive Major Merger**: its 254k-particle simulation measured
about 21 base steps/second initially on this Spark and completed a 100 Myr
gas encounter without hitting its timestep cap. The separate 2.54M-particle scene
retains full resolution. See [measured results and limits](docs/VALIDATION.md);
simulation throughput is not browser display FPS.

## Project

- `sim-core`: validated configuration, 16 presets, initial conditions, compact
  preview protocol, particle exports, and persistence formats.
- `sim-cuda`: isolated particle-mesh gravity, adaptive short-range forces,
  leapfrog integration, isothermal SPH gas, star formation/feedback, and
  optional SMBH post-Newtonian corrections.
- `sim-server`: asynchronous session lifecycle, bounded resource admission,
  commands, durable saves, and sequence-identified preview streaming.
- `sim-lab-core` and `sim-lab`: SI configurations, numerical-studio packets,
  D3Q19 TRT airflow, adaptive liquid SPH, and incompressible MAC APIC on custom
  CUDA kernels.
- `sim-viewer` and `sim-server/static`: high-detail browser rendering,
  reconnecting streams, camera controls, quality adaptation, and fallback tiers.

The simulation is an approximation, not a general-relativistic or calibrated
cosmological research code. Analytic galaxy initial conditions use Jeans and
disk approximations; gas uses an isothermal equation of state with a
resolution-dependent pressure floor. Stellar formation/feedback are simplified
subgrid models. Rendered colors and glow are visual encodings, not a synthetic
observatory. Validate the force error and convergence of any scientific use.
The [solver contracts](crates/sim-cuda/README.md) describe stepping, diagnostic
provenance, restart state, and the limits of the implemented physics.
The new liquid model does not resolve the gas phase, thin air films, or
noncoalescing droplet rebound. Its first impact scene uses a rectangular tank,
not a curved bowl. The airflow scenes are low-Mach viscous periodic ducts,
not open high-Reynolds-number aircraft wind tunnels.

[PROJECT_REVIEW.md](PROJECT_REVIEW.md) records the original audit and its
baseline measurements. [IMPLEMENTATION_LOG.md](IMPLEMENTATION_LOG.md) tracks
the changes and new evidence. Historical timings are not promises of current
throughput or measurements on the Mac.
