# CPU tree-layout probe

Run without CUDA:

```bash
cargo run --release -p sim-core --example tree_layout_probe
cargo clippy -p sim-core --example tree_layout_probe -- -D warnings
```

The probe generates the full built-in major merger at seed 42: 2,540,000
non-SMBH force sources. It compares the original balanced rank heap (groups of
32 consecutive Morton-sorted particles) with a binary radix tree split at the
highest differing Morton bit. Both cap leaves at 32 particles; duplicate Morton
keys split by rank to retain that bound.

The two walks use the same opening angle, cutoff, self-exclusion, and optional
mixed-softening guard. Each samples 64 evenly spaced Morton-ranked targets per
component. Direct counts include candidate source visits before individual
distance rejection, matching the CUDA interaction counter's meaning.

Observed mean work per target with the mixed-softening guard enabled:

| Component | Rank nodes | Radix nodes | Rank direct pairs | Radix direct pairs |
| --- | ---: | ---: | ---: | ---: |
| Halo | 2,577.6 | 912.1 | 7,359.5 | 1,017.9 |
| Disk | 6,828.2 | 2,224.2 | 15,621.0 | 1,898.2 |
| Bulge | 7,698.6 | 2,675.6 | 18,519.5 | 3,712.8 |
| Gas | 5,643.9 | 1,827.9 | 13,134.5 | 1,488.1 |

Rank leaves can straddle large spatial Morton-prefix discontinuities. In this
fixture, 1.497% of rank leaves span more than the 28.175 kpc cutoff, versus
0.015% of radix leaves. Maximum leaf width falls from 305.80 to 43.49 kpc.
The radix tree contains more nodes, but substantially reduces sampled traversal
and direct-pair work. Raw output and command are recorded in
`output/validation/tree-layout-seed42-cpu.txt`.

These are f64 CPU geometry counts, not GPU timing, a speedup guarantee, or a
force-accuracy validation. GPU fp32 bounds, warp divergence, memory behavior,
different particle distributions, and later simulation states need separate
measurement. Turning the mixed-softening guard off is an isolated sensitivity
experiment, not a complete reproduction of an earlier solver version.

For parallel radix-tree construction background, see the primary paper,
[Karras, *Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees* (2012)](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees).
This probe uses a simple recursive CPU builder, not that parallel GPU algorithm.
