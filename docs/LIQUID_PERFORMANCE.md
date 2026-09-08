# Liquid performance: measurement and validation ledger

## Scope and current status — 2026-09-07

The optimized release passes the bounded acceptance below and is **deployed
on port 8080** as `3d4a34ca9fec-dirty-caf03b0ffa7a`.
The scoped production measurements below do not certify arbitrary
trajectories. The current arithmetic-pinned warp-cache candidate passes the
strict 200-step and full 0.5-second maze comparisons, full native impact,
production A/B, targeted sanitizer checks and the immutable release's full
maze and impact browser tests. The first full impact browser attempt failed
a frame wait; its separate instrumented rerun passes. The original failure
remains preserved with unknown cause, not relabeled fixed or erased.
An earlier unpinned candidate failed its full maze gate; that failure remains
preserved below, not reclassified as a pass. The previous reference was immutable
release `3d4a34ca9fec-dirty-efdb7e64a139`; its bounded evidence remains in
the [validation ledger](NUMERICAL_LAB_VALIDATION.md). The user has now authorized
automatic restarts for validated deployments, including discarding in-memory
runs; saved files must remain intact. See the standing preference in
[operations](OPERATIONS.md).

The preserved [baseline source](../output/validation/liquid-performance-20260907/baseline/liquid.cu)
has SHA-256 `015da7b6c3438ded1db3c209877b50ed3aac556856b77c7444fa3a07e9a3844b`;
its [header](../output/validation/liquid-performance-20260907/baseline/liquid.h)
is `8ab161a291f31e13a51c21f72771c39f75ddc6694ae1917173318cc83ba6bcb9`.
The profiled standalone binary `baseline/liquid-native` has SHA-256
`5506e6db9dd53ddfd896969c6844fa7dfab5d83943ad25da040eff820bd1cab8`.

## Baseline profile

The stock covered maze ran 20 base steps (0.005 physical seconds), including
initialization, under Nsight Systems. It contains 9,400 fluid particles and
68,157 wall samples. The [GPU kernel summary](../output/validation/liquid-performance-20260907/baseline/maze-summary_cuda_gpu_kern_sum.csv)
reports:

| Kernel | GPU kernel time share | Calls | Mean duration |
| --- | ---: | ---: | ---: |
| Non-capillary forces | 35.8% | 2,181 | 336.4 µs |
| Transport velocity | 20.9% | 2,181 | 196.1 µs |
| Non-capillary surface/density gradients | 20.2% | 2,181 | 189.6 µs |
| Transport surface constraints | 15.4% | 2,181 | 144.4 µs |

Together these four neighbor-processing kernels account for **92.3%** of the
reported kernel time. This prioritizes cache/coherence and redundant-neighbor
work, not changes to physical forces or validity tolerances. It is a short
initial-state profile, not a full-horizon timing or demonstrated speedup.

The [CUDA API summary](../output/validation/liquid-performance-20260907/baseline/maze-summary_cuda_api_sum.csv)
attributes 82.8% of host API time to `cudaMemcpyAsync`. This is **not evidence
that PCIe transfer bandwidth dominates**: evaluation downloads small reductions
and flags, with synchronization after queued GPU work. API time and kernel time
are separate, overlapping accounting categories; do not add them.

Recorded profiling commands, run from `/galaxy` with exclusive GPU ownership:

```bash
baseline=output/validation/liquid-performance-20260907/baseline
nvcc -std=c++17 -O3 -lineinfo -arch=sm_121 -DLAB_LIQUID_TEST_MAIN \
  "$baseline/liquid.cu" -o "$baseline/liquid-native"
flock -n /tmp/galaxy-science-validation.lock nsys profile \
  --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=false \
  -o "$baseline/maze-profile" "$baseline/liquid-native" \
  catalog_maze_covered 20 .0015 .00025 0 .000001 80 1.5 until_warning
ncu --set basic --kernel-name regex:forces --launch-count 1 \
  --export "$baseline/maze-forces" "$baseline/liquid-native" \
  catalog_maze_covered 1 .0015 .00025 0 .000001 80 1.5
```

These reproduce the original invocations, not instructions to overwrite retained
evidence: use a fresh output directory when rerunning. The recorded canonical
sample fingerprints are `df56773b70120aaa` at 20 steps and `e1de15d07c2fc4dd`
at one step. Profiler timing is not used as production throughput evidence.

## Release-equivalent A/B and acceptance

### Tested candidate: full maze, production A/B and both browser horizons passed

The current frozen candidate is
[fp-pinned2-candidate/liquid.cu](../output/validation/liquid-performance-20260907/fp-pinned2-candidate/liquid.cu),
SHA-256 `7b70bd41e2f1abab3271566a6cca0c70552c040b0ab42b986a3b7cc9bfd64048`,
with its [header](../output/validation/liquid-performance-20260907/fp-pinned2-candidate/liquid.h)
and [cache header](../output/validation/liquid-performance-20260907/fp-pinned2-candidate/liquid_neighbors.cuh).
It retains the sigma=0-only warp-cache architecture described below and pins
specific arithmetic to the original compiled context, without changing forces,
neighbor order, tolerances or adaptive timestep criteria.

The [PTX/stage investigation](../output/validation/liquid-performance-20260907/force-fp-audit/README.md)
localized differences in force-denominator fusion, inverse-determinant grouping,
gradient matrix-vector grouping and fluid-constraint normalization. The first
attempt incorrectly forced cofactor products/subtractions to remain unfused;
plain PTX MUL/SUB was not proof of final machine arithmetic. That rejected
attempt and its internal-field mismatch remain recorded. Restoring the original
cofactor expressions while retaining only the targeted pins produced
[all 16 saved stages byte-identical](../output/validation/liquid-performance-20260907/stage-audit/reference-vs-pinned2.json)
to the reference. This is bounded measured evidence, not formal equivalence of
arbitrary state or a claim based solely on PTX instruction counts.

The [strict 200-step maze A/B](../output/validation/liquid-performance-20260907/pinned2-maze200-ab/report.json)
passes at **0.05 physical seconds**, including wall contact: both runs have
7,292 adaptive substeps, zero warning flags and exact matching canonical sample
hash `e35e829b41889c32` and compared physical values. One serialized AB pair,
without warmups, measured integration-only `advance_wall_s` of **22.212 s
reference / 11.131 s candidate**, a **1.996×** ratio. Initialization and final
sampling are excluded from that metric. It is not a confidence interval,
full-horizon result, real-time promise or measured production-server speedup.
The unchanged acoustic/adaptive work still requires many substeps per base step.

The [full maze A/B](../output/validation/liquid-performance-20260907/pinned2-maze-full-ab/report.json)
also **passes at 0.5 physical seconds / 2,000 base steps**. Both runs have
76,651 adaptive substeps, zero transient/final warning flags and exact matching
canonical fingerprint `41c2259f759d5ab3` and all compared physical summary
values. Both report zero mass error, 0.0566542% final density deviation,
Mach 0.0158577 and 1,605 of 9,400 fluid particles inside the final maze bay.
This is the same bounded operational passage gate, not quantitative transit
or fine-scale-flow validation.

One serialized full-horizon AB pair, without warmups, measured integration-only
time **234.869 s reference / 119.043 s candidate**, a **1.973×** ratio. The
candidate still needs approximately 119 wall seconds for half a physical
second: this is not real-time simulation. The result excludes initialization
and final sampling and is not a confidence interval or server/browser timing.

Immutable release
`20260907T030651Z-3d4a34ca9fec-dirty-caf03b0ffa7a` is **deployed**. Its full maze
and impact browser horizons pass below. The isolated
port-18082 supervisor has stopped cleanly with no restarts, as recorded in its
[status artifact](../output/validation/liquid-performance-20260907/browser-service/status.json).
The authorized port-8080 cutover completed on 2026-09-07 at 12:26:45 UTC, with
supervisor/child PIDs 744098/744099 and restart count zero at verification.
The [deployment receipt](../output/validation/liquid-performance-20260907/deployment-20260907.json)
passes health revision, five byte-identical served assets and four-step/full-
sampling CUDA smoke tests for maze, impact and capillary drop, with clean
diagnostics and stopped test-session cleanup. Existing in-memory runs were
discarded under the standing preference; saved files were not modified and
the existing snapshot/authentication configuration was retained.

The [full native impact report](../output/validation/liquid-performance-20260907/pinned2-impact-full/report.json)
passes at 0.15 s / 600 base steps / 11,586 substeps, with all 66,176 fluid
particles, original canonical fingerprint `1a36aa87e6ac52b7`, zero warning
flags and zero reported mass error. Final density deviation is 0.191891% and
Mach 0.0465404. All non-timing measurement fields match the earlier passing
impact record in `final-science`; its failed maze does not invalidate that
separately preserved impact result. This run measured 111.444 s integration
and 111.841 s process time. It is not evidence of a capillary speedup: the
paired production measurements below remain effectively unchanged.

### Production runtime and targeted safety checks

The [release `lab_bench` A/B report](../output/validation/liquid-performance-20260907/runtime-audit/run-1/report.json)
passes all 18 subprocess runs: three AB/BA pairs per Balanced preset, 40 base
steps (0.01 physical seconds), batch size 1, preview budget 262,144, no warmups.
All common physical JSON values match exactly across binaries/repeats, and the
candidate's full-sample fingerprints repeat. Integration excludes construction,
final sampling and encoding:

| Preset | Reference median ms/base step | Candidate median ms/base step | Median paired integration speed ratio |
| --- | ---: | ---: | ---: |
| Covered maze, sigma=0 | 105.863 | 55.176 | 1.915×; pair range 1.909–1.925× |
| Milk impact, capillary | 158.042 | 158.096 | 0.9991×; effectively unchanged |
| Capillary drop | 56.950 | 56.991 | 0.9993×; effectively unchanged |

The physics throughput improvement is confined to the sigma=0 path, not milk
impact or capillary drops. These three pairs are not confidence intervals or
long-horizon runtime measurements. The old Rust reference binary does not emit
a sample hash: this production report **does not prove cross-binary full-field
equality**. The exact native full-maze comparison is separate evidence above.
The short capillary run is not a settled Laplace-pressure acceptance test.

Readback and encoding are separately recorded, not added to kernel accounting.
Maze's median final readback is slightly slower, 0.2306 to 0.2418 ms (about
11 microseconds); impact readback paired ratios range 0.588–3.570×. Do not infer
a credible readback speedup from these small, variable samples.

Pinned2 [neighbor-cache memcheck](../output/validation/liquid-performance-20260907/safety-pinned2/neighbor-cache-memcheck.log)
reports zero errors and zero leaked bytes;
[neighbor-cache synccheck](../output/validation/liquid-performance-20260907/safety-pinned2/neighbor-cache-synccheck.log)
and [one-base-step maze initcheck](../output/validation/liquid-performance-20260907/safety-pinned2/maze-initcheck.log)
also report zero errors. The final
[one-base-step maze consumer memcheck](../output/validation/liquid-performance-20260907/safety-pinned2/maze-memcheck.log)
reports zero errors and zero leaked bytes across 36 substeps. These four
sanitizer invocations are complete. The coordinator additionally reports all three ignored
GPU interoperability tests passed, confirmed by the
[persisted rerun log](../output/validation/liquid-performance-20260907/safety-pinned2/rust-gpu-tests.log):
all three pass in 3.57 s, including liquid batching/preview-budget independence
and preset create/step/sample/destroy. The
[final targeted native report](../output/validation/liquid-performance-20260907/pinned2-science-targeted/report.json)
also passes all 16 selected cases: geometry/walls, transport constraints,
coincident pairs, warning and neighbor/step limits, cache ordering/fallback,
free fall, hydrostatics and momentum. These are explicit selected tests, not
a claim that every trajectory has been sanitized or the entire catalog has
been rerun at every resolution.

Arithmetic equivalence remains toolchain/context-sensitive, and original/cached
kernel duplication adds maintenance risk. Rebuilds or kernel edits must rerun
the stage/full-horizon comparisons; a different compiler is not covered merely
because the source expressions look identical.
The final portable checks also pass: 51 Node tests, 49 Python tests, strict
Clippy and formatting checks. The full instrumented impact browser rerun also
passes below; the tested immutable artifact has now completed its authorized
port-8080 deployment.

### Immutable-release browser acceptance

The [full browser report](../output/validation/liquid-performance-20260907/pinned2-browser-maze/result.json)
passes on exact release `3d4a34ca9fec-dirty-caf03b0ffa7a`, with matching health
and solver revisions. The real CUDA → API → WebGL2 path reaches 0.5 s
(`0.49999999999999883` in binary floating-point), 2,000 base steps and 76,651
substeps, with all 9,400 samples visible. It observes actual motion and 1,605
samples inside the resolved final maze bay. Scientific flags, timestep caps
and wall violations remain zero, warnings are empty, and no WebGL errors are
reported. Owned-session cleanup is confirmed `stopped`.

The harness took **191.642 wall seconds**, including software-browser rendering,
API orchestration and screenshots. Do not compare that directly with the
119.043-second standalone integration result or label it Mac/browser FPS.
This is bounded operational motion and full-horizon integration evidence,
not quantitative transit-time, optical or fine-scale-flow validation. The
port-8080 reference remained unchanged during this isolated test; the later
authorized deployment is recorded above.

The [first full impact browser attempt](../output/validation/liquid-performance-20260907/pinned2-browser-impact/drop-impact-balanced/result.json)
remains **failed**: after 7 base steps / 0.00175 s, a 10-second wait for frame
sequence 4 timed out; the report's last successful observation was sequence 3.
CUDA diagnostics had no scientific warnings and owned-session cleanup stopped
successfully. This is a failed streaming/browser acceptance attempt, not a
native physical-horizon pass or an established server ACK defect. Its original
failure path did not retain the observer's state after timeout, so a late
frame cannot be excluded from that report alone.

A [separate impact lifecycle smoke](../output/validation/liquid-performance-20260907/pinned2-browser-lifecycle/stdout.log)
passes full 66,176 → 128 → 66,176 paused sampling, reconnect, one physical step,
capture and cleanup without WebGL errors. This does not replace the failed
full-horizon attempt.

The [separate instrumented full impact rerun](../output/validation/liquid-performance-20260907/pinned2-browser-impact-traced/result.json)
**passes**, including stopped cleanup, on the same immutable `caf03b0ffa7a`
release. It reaches 0.15 s (`0.15000000000000077`), 600 base steps and 11,586
substeps with all 66,176 samples; observed tagged-droplet descent/contact and
rising pool samples satisfy the unchanged operational motion gate. Flags,
wall violations, timestep caps and scientific warnings remain clear.
Before and after final captures, evidence records an unhidden page, one open
socket, 85 received messages and 85 ACKs through sequence 85, with no observer,
page or WebGL errors. The 10-second frame timeout and all numerical acceptance
gates are unchanged.

Its **316.635 wall seconds** include API orchestration, software-browser
rendering and captures, not just CUDA integration. This is not Mac FPS or a
milk-performance improvement. The first timeout was not reproduced in this
run and its cause remains unknown; no production streaming fix was applied
or claimed. Preserve both reports when assessing reliability.

### Post-optimization profile

The [pinned2 kernel summary](../output/validation/liquid-performance-20260907/fp-pinned2-candidate/maze-summary_cuda_gpu_kern_sum.csv)
uses the same 20-step maze fixture and 2,181 evaluations as the initial profile:

| Kernel role | Baseline mean µs | Pinned2 mean µs |
| --- | ---: | ---: |
| Forces | 336.4 | 121.70 |
| Surface/density gradients | 189.6 | 71.06 |
| Surface classification | 144.4 | 29.02 |
| Transport velocity | 196.1 | 93.54 |
| New warp cache construction | — | 82.95 |

The new cache builder costs 17.4% of pinned2 kernel time: reduced neighbor work
is not free. These are profiled GPU kernel durations, not additional production
or full-horizon speed measurements; do not add them to the host API timing.

### Previous failed candidate: sigma=0-only warp cache

The tested design is preserved in
[final-candidate/liquid.cu](../output/validation/liquid-performance-20260907/final-candidate/liquid.cu),
[liquid.h](../output/validation/liquid-performance-20260907/final-candidate/liquid.h)
and [liquid_neighbors.cuh](../output/validation/liquid-performance-20260907/final-candidate/liquid_neighbors.cuh).
Its [full maze gate failed](../output/validation/liquid-performance-20260907/final-science/report.json):
first `TRANSPORT_UNRESOLVED` flag 1024 at **0.339114339353 s**, with a final
base-boundary record at 0.33925 s / 1,357 steps, short of the required 0.5 s.
That record has exact reported mass, density deviation 0.132012% and Mach
0.0125011, but those finite values do not erase the transport-conditioning
warning. Native exit zero from `until_warning` is not acceptance. The completed
report records **19 of 20 selected cases passed**, with maze the sole failed
case; the withdrawn High maze was not part of that selected scope. That
candidate remains rejected. The arithmetic-pinned
successor above passed its separate validation and was deployed later. Neither
that success nor the authorized restart rewrites this earlier failed result.

- Only zero-surface-tension (`sigma=0`) runs allocate the neighbor cache and
  compact fluid target list. One warp filters one target's candidate cells;
  ballot-prefix compaction preserves cell order and sorted-slot order. The
  cached values are IDs, not precomputed or regrouped floating-point forces.
- Cache storage is capped at 256 MiB, plus 12 bytes per fluid particle for the
  compact work list and row/count metadata, a selection counter and bounded
  CUB scratch. Oversized configurations or overflowing rows fall back to the
  original traversal; no neighbors or physical safety checks are discarded.
  Conservative admission accounting reserves the ceiling plus 16 bytes per
  configured maximum particle, rather than claiming an exact allocation size.
- Every current/predictor/corrector evaluation rebuilds its own cache. The
  union of original squared-distance and square-root support tests avoids
  dropping a boundary neighbor; each consumer still applies its original test.
  This candidate's production build uses the warp builder by default; the test-only
  `LAB_LIQUID_TEST_SCALAR_CACHE` macro opts out to the scalar reference builder.
  The former `LAB_LIQUID_TEST_WARP_CACHE` opt-in is not required by the final design.
- The cached surface-classification walk exits once exposure is false; the
  cached transport walk exits once three independent constraints imply exactly
  zero shift. The preceding full gradient traversal checks the same support
  occupancy, retaining overflow warnings. Original capillary types, loops,
  kernel bodies and 128-thread launch sizes remain untouched.

Early short-run measurements put the warp candidate around **1.8–1.9×** the
pristine maze throughput. This is provisional, not a final production or
full-horizon speed claim. The isolated
[shortcut A/B report](../output/validation/liquid-performance-20260907/candidate2/shortcuts-ab/report.json)
measures **1.037×** versus the same warp path without the two early exits:
40 base steps, two AB/BA pairs, exact canonical field hashes and all compared
physical values. Do not multiply small-screen ratios into a promised speedup.

The earlier all-liquid cache improved a short maze case but slowed impact by
about **16%**, so that capillary change was rejected. Restoring the original
capillary path is supported by the
[candidate2 encoded-SASS audit](../output/validation/liquid-performance-20260907/candidate2/capillary-sass-audit.json):
all four capillary neighbor kernels match the pristine baseline exactly.
This does not prove host-control or sigma=0 equivalence and is not a final
release-binary attestation.

An earlier cache candidate's 20-step maze comparison against pristine source
was **not bitwise equal**: three of 75,200 float values differ by one ULP
(one vx value, two vz values; maximum absolute difference 4.2352e-22 m/s).
Positions, density and pressure match at that epoch. The
[zero-tolerance raw comparison](../output/validation/liquid-performance-20260907/maze20-raw-sample-comparison-20260907.json)
correctly remains failed; its small discrepancy must not be relabeled exact or
used to bypass independent full-horizon gates. This artifact concerns that
earlier candidate, not a measurement of the final frozen source.
The hypothesis that small FP32 differences eventually triggered the later
conditioning warning is **not a demonstrated causal diagnosis**. The targeted
compiled-arithmetic and matched-stage investigation above does not remove a
warning or relax a tolerance to make a candidate pass.

### Rejected capillary launch-size sweep

Four isolated variants changed only the host block/grid launch dimensions for
`surface_gradients<true>`, `surface_normals`, `forces<true>` and
`capillary_forces`. Global `BLOCK`, reductions and all kernel expressions/types
remained unchanged at 128. Each build used the pristine baseline with identical
host-only `advance_wall_s` instrumentation and
`-std=c++17 -O3 -DNDEBUG -lineinfo -arch=sm_121 -DLAB_LIQUID_TEST_MAIN`.
The [CPU codegen audit](../output/validation/liquid-performance-20260907/capillary-launch/audit.json)
confirms identical PTX, encoded SASS and per-kernel constants for **all 21
kernels**, both between the variants and against the original profiled binary,
after normalizing source-path-derived function/local symbol names.

Root-run strict impact comparisons used 20 base steps, two AB/BA timed pairs,
no warmups, and integration-only `advance_wall_s`. Every canonical field hash
and compared physical value matched exactly; none improved throughput:

| Launch sizes | Median reference/candidate speed ratio | Decision / raw evidence |
| --- | ---: | --- |
| All four capillary kernels 64 | 0.960× | Reject: exceeds allowed 3% slowdown; [report](../output/validation/liquid-performance-20260907/capillary-launch/all64/ab/report.json) |
| All four 256 | 0.989× | No improvement; [report](../output/validation/liquid-performance-20260907/capillary-launch/all256/ab/report.json) |
| Only `forces<true>` 64; others 128 | 0.982× | No improvement; [report](../output/validation/liquid-performance-20260907/capillary-launch/force64/ab/report.json) |
| Only `forces<true>` 256; others 128 | 0.982× | No improvement; [report](../output/validation/liquid-performance-20260907/capillary-launch/force256/ab/report.json) |

Retain the original 128-thread launches. The latter three reports pass their
regression allowance, **not a speedup gate**. This bounded screen is not a
confidence interval or a full-horizon capillary validation.

### Build and numerical comparison requirements

Current CMake Release flags are `-O3 -DNDEBUG -std=c++17 -arch=native
-Xcompiler=-fPIC`, with `-forward-unknown-to-host-compiler`. The profile above
uses O3 plus line information, but omits `NDEBUG`/PIC and chooses explicit
`sm_121`. The generic `validate-liquids.py` default uses **O2**, not these
production flags. Use an explicitly built binary for release comparisons:

```bash
ab_dir="$(mktemp -d /tmp/galaxy-liquid-ab.XXXXXXXX)"
baseline=output/validation/liquid-performance-20260907/baseline
nvcc -forward-unknown-to-host-compiler -O3 -DNDEBUG -std=c++17 \
  -arch=native -Xcompiler=-fPIC -DLAB_LIQUID_TEST_MAIN \
  "$baseline/liquid.cu" -o "$ab_dir/baseline"
# After the candidate source/header freeze, build the candidate with the same
# command and flags, replacing the source path and output with frozen copies.
```

Record both source/header and binary SHA-256 hashes, compiler version, actual
GPU architecture, commands, exit codes and raw output. With a prebuilt binary,
repeat `--source` for each actual frozen build input. The runner records those
hashes in `source_sha256`; without supplied files that field is null because
prebuilt provenance is unknown. `workspace_source_sha256` is separate, never
attributed to an old binary. A caller-supplied hash still does not itself prove
which compiler invocation produced the executable. Do not substitute the O2
historical fingerprints for a newly compiled production-equivalent baseline.

1. Compare the same initial state and matched physical epochs, including early
   steps and the full horizons. Canonical FNV-1a fingerprints cover every
   streamed fluid x/y/z/vx/vy/vz/density/pressure float, not merely aggregates.
   They are regression fingerprints, not cryptographic hashes or restart files.
   A mismatch requires field-level absolute/relative error and first-divergence
   analysis, not a relaxed tolerance chosen after seeing the result.
2. Keep neighbor membership and summation order, compiler contraction settings,
   adaptive substep history and transient scientific warnings visible. Prior
   mathematically equivalent FP32 changes broke capillary impact near 0.13 s;
   a 20-step match or a clean final density cannot certify the full run.
3. Run unchanged final gates for impact (0.15 s), covered maze (0.5 s), and both
   catalog capillary drops (0.15 s). Short capillary checkpoints are not settled
   static-drop tests: the standalone harness applies its final current gate
   even at transient epochs. Distinguish baseline transient failure from a new
   regression, without suppressing scientific warnings or full-horizon gates.
4. Run the local geometry, wall, transport, coincidence, conservation, warning
   and resource-cap regressions plus sanitizers and Rust interoperability.
   The generic default suite includes withdrawn High maze; name the supported
   scope explicitly and keep unsupported characterization separate.
5. Measure non-profiled `lab_bench` release throughput with identical config,
   batch size and physical epochs. Compare repeated serialized runs. Its
   `advance_seconds` excludes initialization/readback/encoding; standalone
   harness wall time additionally includes pair-geometry analysis. Require
   `scientific_warning_free=true`: `lab_bench` can otherwise exit zero after a
   warned characterization run. Report substeps/physical seconds, not just
   base steps/s or browser FPS.

Example full showcase/reference gates for each frozen A/B binary:

```bash
python3 scripts/validate-liquids.py --binary "$ab_dir/baseline" \
  --source "$baseline/liquid.cu" --source "$baseline/liquid.h" \
  --case impact --case maze --case catalog-capillary \
  --case catalog-capillary-high --timeout-s 1800
```

The cache candidate has a third build input; include it explicitly when
recording/reproducing its gates. The current pinned candidate's full maze A/B
passes; `final-candidate` above preserves the earlier known failure:

```bash
candidate=output/validation/liquid-performance-20260907/fp-pinned2-candidate
python3 scripts/validate-liquids.py --binary "$candidate/liquid-native" \
  --source "$candidate/liquid.cu" --source "$candidate/liquid.h" \
  --source "$candidate/liquid_neighbors.cuh" --case maze --timeout-s 1800
```

The [compiled-kernel audit method](../output/validation/liquid-scoped-kernel-audit-20260907/README.md)
can establish containment of unchanged capillary kernels through PTX, encoded
SASS and constants. It does not establish host-control equivalence, and its
historical fixed 21-kernel inventory must not silently omit new candidate
kernels. A changed sigma=0 path needs its own full trajectory and actual
immutable-server/browser test.

## Validated deployment and persistent-data preservation

Build with `./scripts/build-release.sh` only after all tracked/unignored inputs
are frozen; it fingerprints the whole source tree and rejects concurrent
changes. Keep paired executable/static assets in the resulting immutable
directory. Test it with a **separate** supervisor state directory, snapshot
root and loopback listener such as 18082. GPU jobs still require coordination:
the advisory science lock does not pause or exclude the live server by itself.

The liquid API has no checkpoint/restore. Canonical samples, warning/failure
dumps, PNGs and Galaxy `.galaxy` checkpoints **cannot resume this maze**.
Pausing preserves the old process's state but does not permit replacing it.
There is no current lossless binary hot-swap on port 8080. The user's standing
preference now permits automatic restarts for validated deployments, even when
in-memory runs are active; do not wait for another approval. It does not permit
deleting persistent saved data or bypassing validation. Use the old supervisor's private control socket to
stop it, verify the listener has closed, launch the exact tested release under
`nohup setsid` supervision, and verify health revision/asset hashes. Preserve
saved Galaxy files and environment/authentication settings. See
[operations](OPERATIONS.md) for the launch/control commands.
