export const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
export const length = vector => Math.hypot(...vector);
export const subtract = (a, b) => a.map((value, i) => value - b[i]);
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const normalize = vector => { const norm = length(vector) || 1; return vector.map(value => value / norm); };
export const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);

export function perspective(fov, aspect, near, far) {
  const scale = 1 / Math.tan(fov / 2), inverse = 1 / (near - far);
  return new Float32Array([scale / aspect, 0, 0, 0, 0, scale, 0, 0, 0, 0, (far + near) * inverse, -1, 0, 0, 2 * far * near * inverse, 0]);
}

export function lookAt(eye, target, up = [0, 1, 0]) {
  const forward = normalize(subtract(eye, target));
  const right = normalize(cross(up, forward));
  const vertical = cross(forward, right);
  return new Float32Array([right[0], vertical[0], forward[0], 0, right[1], vertical[1], forward[1], 0, right[2], vertical[2], forward[2], 0, -dot(right, eye), -dot(vertical, eye), -dot(forward, eye), 1]);
}

export function multiply(a, b) {
  const result = new Float32Array(16);
  for (let column = 0; column < 4; column++) for (let row = 0; row < 4; row++) {
    for (let k = 0; k < 4; k++) result[column * 4 + row] += a[k * 4 + row] * b[column * 4 + k];
  }
  return result;
}

export function domainBounds(domain) {
  const min = Array.isArray(domain?.min) ? domain.min : [0, 0, 0];
  const max = Array.isArray(domain?.max) ? domain.max : Array.isArray(domain) ? domain : [1, 1, 1];
  if (min.length !== 3 || max.length !== 3 || !min.every(Number.isFinite) || !max.every((value, i) => Number.isFinite(value) && value > min[i])) throw new Error('Invalid simulation domain');
  return { min: [...min], max: [...max], size: max.map((value, i) => value - min[i]), center: max.map((value, i) => (value + min[i]) / 2) };
}

export function createCamera(domain = [1, 1, 1]) {
  const bounds = domainBounds(domain);
  return { target: bounds.center, yaw: -0.72, pitch: 0.43, distance: length(bounds.size) * 1.35, span: length(bounds.size) };
}

export function cameraMatrices(camera, aspect) {
  const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
  // Fit the same domain in a portrait viewport rather than cropping its sides.
  const distance = camera.distance / Math.min(1, Math.max(aspect, 0.1));
  const eye = camera.target.map((value, i) => value + distance * [cp * Math.sin(camera.yaw), sp, cp * Math.cos(camera.yaw)][i]);
  const view = lookAt(eye, camera.target);
  const projection = perspective(Math.PI / 4, aspect, Math.max(camera.span * 0.001, distance - camera.span * 5), distance + camera.span * 15);
  return { view, projection, viewProjection: multiply(projection, view), eye };
}

export function boxLines(bounds, floorGrid = true) {
  const vertices = [], add = (a, b, color) => vertices.push(...a, ...color, ...b, ...color);
  const { min, max, size } = bounds;
  for (let axis = 0; axis < 3; axis++) for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
    const start = [...min], end = [...min];
    start[(axis + 1) % 3] = end[(axis + 1) % 3] = a ? max[(axis + 1) % 3] : min[(axis + 1) % 3];
    start[(axis + 2) % 3] = end[(axis + 2) % 3] = b ? max[(axis + 2) % 3] : min[(axis + 2) % 3];
    end[axis] = max[axis]; add(start, end, [0.21, 0.31, 0.40]);
  }
  if (floorGrid) for (let i = 1; i < 10; i++) {
    const t = i / 10;
    add([min[0] + size[0] * t, min[1], min[2]], [min[0] + size[0] * t, min[1], max[2]], [0.12, 0.20, 0.27]);
    add([min[0], min[1], min[2] + size[2] * t], [max[0], min[1], min[2] + size[2] * t], [0.12, 0.20, 0.27]);
  }
  const axisLength = Math.min(...size) * 0.18;
  [[0.82, 0.40, 0.31], [0.40, 0.71, 0.52], [0.35, 0.59, 0.87]].forEach((color, axis) => {
    const end = [...min]; end[axis] += axisLength; add(min, end, color);
  });
  return new Float32Array(vertices);
}

// Flat-shaded triangles keep obstacle shape legible, including in an SDR
// browser. These are visualization geometry, not a second boundary solver.
export function obstacleMesh(obstacle) {
  if (!obstacle || obstacle.kind === 'none') return new Float32Array();
  const center = obstacle.center ?? [0.5, 0.5, 0.5];
  const vertices = [];
  const triangle = (a, b, c) => { const normal = normalize(cross(subtract(b, a), subtract(c, a))); for (const point of [a, b, c]) vertices.push(...point, ...normal); };
  if (obstacle.kind === 'sphere') {
    const radius = obstacle.radius ?? 0.1;
    const at = (latitude, longitude) => [center[0] + radius * Math.cos(latitude) * Math.cos(longitude), center[1] + radius * Math.sin(latitude), center[2] + radius * Math.cos(latitude) * Math.sin(longitude)];
    for (let j = 0; j < 20; j++) for (let i = 0; i < 32; i++) {
      const a = at((j / 20 - 0.5) * Math.PI, i / 32 * Math.PI * 2), b = at(((j + 1) / 20 - 0.5) * Math.PI, i / 32 * Math.PI * 2);
      const c = at(((j + 1) / 20 - 0.5) * Math.PI, (i + 1) / 32 * Math.PI * 2), d = at((j / 20 - 0.5) * Math.PI, (i + 1) / 32 * Math.PI * 2);
      triangle(a, b, c); triangle(a, c, d);
    }
  } else if (obstacle.kind === 'foil') {
    // Match the native closed-trailing-edge NACA0012 section. The display
    // is smooth; the LBM boundary remains voxelized at the configured dx.
    const chord = obstacle.chord, span = obstacle.span, angle = (obstacle.angle_deg ?? 0) * Math.PI / 180;
    const point = (s, side, z) => {
      const thickness = 0.6 * chord * (0.2969 * Math.sqrt(s) - 0.126 * s - 0.3516 * s ** 2 + 0.2843 * s ** 3 - 0.1036 * s ** 4);
      const x = (s - 0.5) * chord, y = side * thickness;
      return [center[0] + x * Math.cos(angle) - y * Math.sin(angle), center[1] + x * Math.sin(angle) + y * Math.cos(angle), center[2] + z * span / 2];
    };
    for (let i = 0; i < 64; i++) {
      // Cosine spacing resolves the rounded leading edge without many cells.
      const s0 = (1 - Math.cos(i / 64 * Math.PI)) / 2, s1 = (1 - Math.cos((i + 1) / 64 * Math.PI)) / 2;
      for (const side of [-1, 1]) { const a = point(s0, side, -1), b = point(s1, side, -1), c = point(s1, side, 1), d = point(s0, side, 1); triangle(a, b, c); triangle(a, c, d); }
      for (const z of [-1, 1]) { const a = point(s0, -1, z), b = point(s1, -1, z), c = point(s1, 1, z), d = point(s0, 1, z); triangle(a, b, c); triangle(a, c, d); }
    }
  } else if (obstacle.kind === 'cylinder') {
    const radius = obstacle.radius ?? 0.1, height = obstacle.height ?? 1, axis = obstacle.axis ?? 2;
    const point = (angle, side) => { const p = [...center]; p[axis] += side * height / 2; p[(axis + 1) % 3] += Math.cos(angle) * radius; p[(axis + 2) % 3] += Math.sin(angle) * radius; return p; };
    for (let i = 0; i < 48; i++) {
      const a = point(i / 48 * Math.PI * 2, -1), b = point(i / 48 * Math.PI * 2, 1), c = point((i + 1) / 48 * Math.PI * 2, 1), d = point((i + 1) / 48 * Math.PI * 2, -1);
      triangle(a, b, c); triangle(a, c, d);
      const low = [...center], high = [...center]; low[axis] -= height / 2; high[axis] += height / 2;
      triangle(low, d, a); triangle(high, b, c);
    }
  } else {
    const size = obstacle.size ?? [0.2, 0.2, 0.2];
    const corners = Array.from({ length: 8 }, (_, i) => center.map((value, axis) => value + ((i >> axis) & 1 ? 0.5 : -0.5) * size[axis]));
    for (const face of [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]) { const [a, b, c, d] = face.map(i => corners[i]); triangle(a, b, c); triangle(a, c, d); }
  }
  return new Float32Array(vertices);
}
