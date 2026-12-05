import { clamp, normalize } from './math.mjs';

export function viewRay(matrices, x, y) {
  const { view, projection } = matrices;
  const dx = x / projection[0], dy = y / projection[5];
  return normalize([0, 4, 8].map(i => dx * view[i] + dy * view[i + 1] - view[i + 2]));
}

function slab(eye, ray, min, max) {
  let enter = -Infinity, exit = Infinity;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(ray[i]) < 1e-12) {
      if (eye[i] < min[i] || eye[i] > max[i]) return null;
    } else {
      const a = (min[i] - eye[i]) / ray[i], b = (max[i] - eye[i]) / ray[i];
      enter = Math.max(enter, Math.min(a, b)); exit = Math.min(exit, Math.max(a, b));
    }
  }
  return exit > Math.max(0, enter) ? [enter, exit] : null;
}

// Match the renderer's cell-centered, clamp-to-edge, linearly filtered R8 texture.
function distanceSample(surface, bounds, point) {
  const { dims, distance } = surface;
  const q = point.map((v, d) => clamp((v - bounds.min[d]) * dims[d] / bounds.size[d] - 0.5, 0, dims[d] - 1));
  const base = q.map(Math.floor);
  const weights = q.map((v, i) => v - base[i]);
  let value = 0;
  for (let z = 0; z < 2; z++) for (let y = 0; y < 2; y++) for (let x = 0; x < 2; x++) {
    const index = Math.min(base[0] + x, dims[0] - 1) + dims[0] * (Math.min(base[1] + y, dims[1] - 1)
      + dims[1] * Math.min(base[2] + z, dims[2] - 1));
    value += distance[index] * (x ? weights[0] : 1 - weights[0]) * (y ? weights[1] : 1 - weights[1]) * (z ? weights[2] : 1 - weights[2]);
  }
  return (value - 128) / 16;
}

function surfaceDepth(eye, ray, bounds, interval, surface, prior, alpha) {
  const position = t => eye.map((v, i) => v + ray[i] * t);
  const sample = t => {
    const point = position(t), d = distanceSample(surface, bounds, point);
    return prior && alpha < 1 ? alpha * d + (1 - alpha) * distanceSample(prior, bounds, point) : d;
  };
  const [entry, end] = interval, cell = bounds.size[0] / surface.dims[0];
  let t = Math.max(0, entry), d = sample(t);
  if (entry >= 0 && d <= 0) return t;
  const inside = d < 0;
  while (t < end) {
    const next = Math.min(end, t + cell * clamp(Math.abs(d) * .72, .22, 3));
    const nextD = sample(next);
    if (inside ? nextD >= 0 : nextD <= 0) {
      let a = t, b = next;
      for (let i = 0; i < 6; i++) {
        const mid = (a + b) / 2;
        if ((sample(mid) > 0) !== inside) a = mid; else b = mid;
      }
      return (a + b) / 2;
    }
    t = next; d = nextD;
  }
  return inside ? end : Infinity;
}

function particleDepth(eye, ray, current, previous, alpha, radius) {
  const a = previous.records, b = current.records, radius2 = radius * radius;
  let nearest = Infinity;
  for (let i = 0; i < b.length; i += 8) {
    const x = a[i] + (b[i] - a[i]) * alpha - eye[0];
    const y = a[i + 1] + (b[i + 1] - a[i + 1]) * alpha - eye[1];
    const z = a[i + 2] + (b[i + 2] - a[i + 2]) * alpha - eye[2];
    const depth = x * ray[0] + y * ray[1] + z * ray[2];
    if (depth + radius <= 0 || depth - radius >= nearest) continue;
    const dist2 = x*x + y*y + z*z - depth*depth;
    if (dist2 <= radius2) {
      const halfChord = Math.sqrt(Math.max(0, radius2 - dist2));
      const hit = depth >= halfChord ? depth - halfChord : depth + halfChord;
      if (hit >= 0) nearest = Math.min(nearest, hit);
    }
  }
  return nearest;
}

export function pickLiquid(view, bounds, x, y, pull) {
  const { matrices, current, previous, alpha, surface, priorSurface, radius, obstacles } = view;
  const eye = matrices.eye, ray = viewRay(matrices, x, y);
  const interval = slab(eye, ray, bounds.min, bounds.max);
  if (!interval) return null;
  const depth = surface ? surfaceDepth(eye, ray, bounds, interval, surface, priorSurface, alpha)
    : particleDepth(eye, ray, current, previous, alpha, radius);
  if (!Number.isFinite(depth)) return null;
  for (const box of obstacles) {
    if (box.role !== 'baffle') continue;
    const half = box.size.map(v => v / 2);
    const hit = slab(eye, ray, box.center.map((v,i) => v-half[i]), box.center.map((v,i) => v+half[i]));
    if (hit && Math.max(0, hit[0]) < depth) return null;
  }
  return { center_m: eye.map((v, i) => clamp(v + ray[i] * depth, bounds.min[i], bounds.max[i])),
    direction: pull ? ray.map(v => -v) : ray };
}
