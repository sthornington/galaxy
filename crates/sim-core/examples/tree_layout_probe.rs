//! CPU-only traversal-work comparison; no force evaluation or CUDA dependency.
//! Run: cargo run --release -p sim-core --example tree_layout_probe
//! Uses f64 geometry and 64 evenly spaced Morton-ranked targets per component.
//! This is a topology/work probe, not a force-accuracy or GPU timing benchmark.
use sim_core::{InitialConditions, ParticleComponent, built_in_presets};

#[derive(Clone, Copy)]
struct Point {
    p: [f64; 3],
    mass: f64,
    eps: f64,
    component: usize,
    key: u64,
}
#[derive(Clone, Copy)]
struct Node {
    lo: [f64; 3],
    hi: [f64; 3],
    com: [f64; 3],
    mass: f64,
    min_eps: f64,
    max_eps: f64,
    begin: usize,
    end: usize,
    children: Option<[usize; 2]>,
}
fn spread(mut x: u64) -> u64 {
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffff;
    x = (x | x << 16) & 0x1f0000ff0000ff;
    x = (x | x << 8) & 0x100f00f00f00f00f;
    x = (x | x << 4) & 0x10c30c30c30c30c3;
    (x | x << 2) & 0x1249249249249249
}
fn build(points: &[Point], nodes: &mut Vec<Node>, begin: usize, end: usize, radix: bool) -> usize {
    let actual_end = end.min(points.len());
    let mut node = Node {
        lo: [f64::INFINITY; 3],
        hi: [f64::NEG_INFINITY; 3],
        com: [0.; 3],
        mass: 0.,
        min_eps: f64::INFINITY,
        max_eps: 0.,
        begin,
        end: actual_end,
        children: None,
    };
    let index = nodes.len();
    nodes.push(node);
    if end - begin > 32 && begin < actual_end {
        let split = if radix {
            let differing = points[begin].key ^ points[actual_end - 1].key;
            if differing == 0 {
                (begin + actual_end) / 2
            } else {
                let bit = 1u64 << (63 - differing.leading_zeros());
                begin + points[begin..actual_end].partition_point(|point| point.key & bit == 0)
            }
        } else {
            (begin + end) / 2
        };
        let children = [
            build(points, nodes, begin, split, radix),
            build(points, nodes, split, end, radix),
        ];
        node.children = Some(children);
        for child in children {
            let c = nodes[child];
            if c.mass == 0. {
                continue;
            }
            node.mass += c.mass;
            node.min_eps = node.min_eps.min(c.min_eps);
            node.max_eps = node.max_eps.max(c.max_eps);
            for axis in 0..3 {
                node.lo[axis] = node.lo[axis].min(c.lo[axis]);
                node.hi[axis] = node.hi[axis].max(c.hi[axis]);
                node.com[axis] += c.com[axis] * c.mass;
            }
        }
    } else if begin < actual_end {
        for p in &points[begin..actual_end] {
            node.mass += p.mass;
            node.min_eps = node.min_eps.min(p.eps);
            node.max_eps = node.max_eps.max(p.eps);
            for axis in 0..3 {
                node.lo[axis] = node.lo[axis].min(p.p[axis]);
                node.hi[axis] = node.hi[axis].max(p.p[axis]);
                node.com[axis] += p.p[axis] * p.mass;
            }
        }
    }
    if node.mass > 0. {
        for value in &mut node.com {
            *value /= node.mass;
        }
    }
    nodes[index] = node;
    index
}
fn walk(
    points: &[Point],
    nodes: &[Node],
    target: usize,
    theta2: f64,
    cutoff2: f64,
    mixed_guard: bool,
) -> [u64; 3] {
    let p = points[target];
    let mut stack = vec![0];
    let mut counts = [0; 3];
    while let Some(index) = stack.pop() {
        counts[0] += 1;
        let node = nodes[index];
        if node.mass <= 0. {
            continue;
        }
        let box_distance: f64 = (0..3)
            .map(|a| {
                (node.lo[a] - p.p[a])
                    .max(p.p[a] - node.hi[a])
                    .max(0.)
                    .powi(2)
            })
            .sum();
        if box_distance > cutoff2 {
            continue;
        }
        let contains = target >= node.begin && target < node.end;
        let mass = node.mass - if contains { p.mass } else { 0. };
        let correction = if contains && mass > 0. {
            node.mass / mass
        } else {
            1.
        };
        let r2: f64 = (0..3)
            .map(|a| ((node.com[a] - p.p[a]) * correction).powi(2))
            .sum();
        let width = (0..3).map(|a| node.hi[a] - node.lo[a]).fold(0., f64::max);
        let eps = p.eps.max(node.max_eps);
        let minimum = p.eps.max(node.min_eps);
        let uniform = p.eps >= node.max_eps || node.min_eps == node.max_eps;
        let resolved = !mixed_guard
            || uniform
            || eps * eps - minimum * minimum <= 0.05 * theta2 * (r2 + minimum * minimum);
        if mass > 0.
            && resolved
            && width * width <= theta2 * (r2 + if uniform { eps * eps } else { 0. })
            && (!contains || uniform)
        {
            counts[2] += 1;
        } else if let Some([left, right]) = node.children {
            stack.push(right);
            stack.push(left);
        } else {
            counts[1] += (node.end - node.begin - usize::from(contains)) as u64;
        }
    }
    counts
}
fn main() -> anyhow::Result<()> {
    let preset = built_in_presets()
        .into_iter()
        .find(|p| p.id == "major-merger")
        .unwrap();
    let ic = InitialConditions::generate(&preset.config, 42)?;
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &ic.particles {
        for (a, value) in [p.position_kpc.x, p.position_kpc.y, p.position_kpc.z]
            .into_iter()
            .enumerate()
        {
            lo[a] = lo[a].min(value);
            hi[a] = hi[a].max(value);
        }
    }
    let length: [f64; 3] = std::array::from_fn(|a| ((hi[a] - lo[a]).max(1.) * 2.15).max(64.));
    let origin: [f64; 3] = std::array::from_fn(|a| (hi[a] + lo[a] - length[a]) * 0.5);
    let mut points: Vec<Point> = ic
        .particles
        .iter()
        .filter(|p| p.component != ParticleComponent::Smbh && p.mass_msun > 0.)
        .map(|p| {
            let xyz = [p.position_kpc.x, p.position_kpc.y, p.position_kpc.z];
            let q: [u64; 3] = std::array::from_fn(|a| {
                (((xyz[a] - origin[a]) / length[a]).clamp(0., 1.) * 2097151.) as u64
            });
            Point {
                p: xyz,
                mass: p.mass_msun,
                eps: p.softening_kpc,
                component: p.component as usize,
                key: spread(q[0]) << 2 | spread(q[1]) << 1 | spread(q[2]),
            }
        })
        .collect();
    drop(ic);
    points.sort_by_key(|p| p.key);
    let cutoff = 6.
        * (1.25
            * (0..3)
                .map(|a| length[a] / f64::from(preset.config.gravity.mesh_resolution[a]))
                .fold(0., f64::max))
        .max(2. * points.iter().map(|p| p.eps).fold(0., f64::max));
    println!("sources={} box={length:?} cutoff={cutoff:.3}", points.len());
    for radix in [false, true] {
        let mut nodes = Vec::new();
        let end = if radix {
            points.len()
        } else {
            points.len().div_ceil(32).next_power_of_two() * 32
        };
        build(&points, &mut nodes, 0, end, radix);
        let mut widths: Vec<f64> = nodes
            .iter()
            .filter(|n| n.children.is_none() && n.mass > 0.)
            .map(|n| (0..3).map(|a| n.hi[a] - n.lo[a]).fold(0., f64::max))
            .collect();
        widths.sort_by(f64::total_cmp);
        println!(
            "layout={} nodes={} leaves={} leaf_width_kpc p50={:.4} p95={:.4} p99={:.4} max={:.4}",
            if radix { "radix" } else { "rank" },
            nodes.len(),
            widths.len(),
            widths[widths.len() / 2],
            widths[widths.len() * 95 / 100],
            widths[widths.len() * 99 / 100],
            widths[widths.len() - 1]
        );
        println!(
            "leaf_width_gt_10kpc_pct={:.3} leaf_width_gt_cutoff_pct={:.3}",
            100. * widths.iter().filter(|w| **w > 10.).count() as f64 / widths.len() as f64,
            100. * widths.iter().filter(|w| **w > cutoff).count() as f64 / widths.len() as f64
        );
        for component in [0, 1, 2, 4] {
            let members: Vec<usize> = points
                .iter()
                .enumerate()
                .filter(|(_, p)| p.component == component)
                .map(|(i, _)| i)
                .collect();
            if members.is_empty() {
                continue;
            }
            for guarded in [false, true] {
                let mut totals = [0u64; 3];
                let samples = 64.min(members.len());
                for sample in 0..samples {
                    let i = members[(2 * sample + 1) * members.len() / (2 * samples)];
                    let counts = walk(
                        &points,
                        &nodes,
                        i,
                        preset.config.gravity.opening_angle.powi(2),
                        cutoff * cutoff,
                        guarded,
                    );
                    for a in 0..3 {
                        totals[a] += counts[a];
                    }
                }
                println!(
                    "component={component} mixed_guard={guarded} targets={samples} nodes={:.1} direct={:.1} accepted={:.1}",
                    totals[0] as f64 / samples as f64,
                    totals[1] as f64 / samples as f64,
                    totals[2] as f64 / samples as f64
                );
            }
        }
    }
    Ok(())
}
