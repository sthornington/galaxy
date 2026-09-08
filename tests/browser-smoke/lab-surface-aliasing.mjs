// Isolated presentation-only A/B fixture: no API, sockets, simulation or random jitter.
// Run with the same Chromium build/flags for both source files. This deliberately
// reads GPU targets; elapsed time here is NOT a production renderer benchmark.
//
// SURFACE_MODULE_PATH=/absolute/frozen/surface.mjs SMOKE_OUTPUT_DIR=/new/output \
//   PLAYWRIGHT_MODULE=/path/to/playwright/index.mjs node tests/browser-smoke/lab-surface-aliasing.mjs
// Optional: SURFACE_REFERENCE_REPORT=/baseline/result.json reports A/B ratios.
// Optional: SURFACE_MAX_RESIDUAL_RATIO=.9 explicitly gates EACH spatial/temporal
// residual ratio; no visual-quality threshold is silently inferred by default.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile, mkdir, mkdtemp, writeFile, stat } from 'node:fs/promises';
import { resolve, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';

const sha256 = data => createHash('sha256').update(data).digest('hex');
const sourcePath = resolve(process.env.SURFACE_MODULE_PATH ?? fileURLToPath(new URL('../../crates/sim-server/static/lab/surface.mjs', import.meta.url)));
const source = await readFile(sourcePath, 'utf8');
const output = process.env.SMOKE_OUTPUT_DIR ?? await mkdtemp(join(tmpdir(), 'field-surface-aliasing-'));
await mkdir(output, { recursive: true });
// Refuse an existing result before launching a browser, and retain the exact shader
// input even if a later assertion fails. All artifact writes are exclusive.
await stat(join(output, 'result.json')).then(() => { throw new Error('Output result.json already exists'); }, error => { if (error.code !== 'ENOENT') throw error; });
await writeFile(join(output, 'surface-input.mjs'), source, { flag: 'wx' });
const reference = process.env.SURFACE_REFERENCE_REPORT ? JSON.parse(await readFile(process.env.SURFACE_REFERENCE_REPORT, 'utf8')) : null;
const maximumRatio = process.env.SURFACE_MAX_RESIDUAL_RATIO === undefined ? null : Number(process.env.SURFACE_MAX_RESIDUAL_RATIO);
if (maximumRatio !== null && (!reference || !(maximumRatio > 0) || !Number.isFinite(maximumRatio))) throw new Error('A positive finite SURFACE_MAX_RESIDUAL_RATIO requires SURFACE_REFERENCE_REPORT');
const settings = {
  fixture_version: 1, width: 768, height: 480, target_scale: .85,
  marker_spacing_m: .0005, radius_to_spacing: .48 * 1.65, layer_count: 3,
  sparse_radius_rule: 'min(1.5,cbrt(total_markers/shown_markers))',
  target_pixel_radii: [2, 12, 20], material: 'water',
  // Same native sample-index rule as floor(k * particle_count / sample_count).
  sample_fractions: [1, 131072 / 252000],
  camera_offsets_target_pixels: [[0, 0], [.25, .125], [.5, .25], [.75, .375], [1, .5]],
  roi_fraction: [.38, .34, .62, .66],
};
const report = {
  ok: false, aliasing_acceptance: maximumRatio === null ? 'measurement_only' : 'explicit_reference_ratio',
  no_simulation: true, timing_is_not_renderer_throughput: true, settings,
  source: { path: sourcePath, sha256: sha256(source) },
  harness: { path: fileURLToPath(import.meta.url), sha256: sha256(await readFile(new URL(import.meta.url))) },
  reference: process.env.SURFACE_REFERENCE_REPORT ?? null, maximum_residual_ratio: maximumRatio,
  metrics_units: { luminance: 'linear RGBA8 normalized 0..1', depth: 'metres', temporal: 'per-pixel residual against the matching translated analytic-plane control' },
  limitations: [
    'Deterministic presentation fixture, not a fluid-physics validation or a performance benchmark.',
    'A three-layer planar APIC lattice is a controlled surface-support surrogate, not the complete 252000-marker maze.',
    'The sparse fixture uses the native index-selection rule and stock sampling fraction; its smaller particle count does not reproduce every full-maze sampling phase.',
    'Analytic plane is the continuous radius-offset envelope of the centre plane; sphere discretization can retain a nonzero depth bias.',
    'Analytic control passes through the same reconstruction/composite module: analytic-control roughness is also reported, not assumed zero.',
  ],
};
const errors = [];
let browser;
try {
  const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
  const launchArgs = ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
  browser = await chromium.launch({ args: launchArgs });
  report.browser = { version: browser.version(), launch_args: launchArgs };
  const page = await browser.newPage({ viewport: { width: settings.width, height: settings.height } });
  page.on('pageerror', error => errors.push(String(error)));
  await page.route('**/*', route => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/surface.mjs') return route.fulfill({ body: source, contentType: 'text/javascript' });
    if (path === '/') return route.fulfill({ body: `<canvas width="${settings.width}" height="${settings.height}"></canvas>`, contentType: 'text/html' });
    return route.abort();
  });
  await page.goto('http://surface-aliasing.test/');
  const result = await page.evaluate(async settings => {
    const { createSurfacePass, DEPTH_FRAGMENT } = await import('/surface.mjs');
    const canvas = document.querySelector('canvas');
    const gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true, antialias: false });
    if (!gl) throw new Error('WebGL2 required');
    const allocations = [], framebuffers = [];
    const createFramebuffer = gl.createFramebuffer.bind(gl), texImage2D = gl.texImage2D.bind(gl);
    gl.createFramebuffer = () => { const framebuffer = createFramebuffer(); framebuffers.push(framebuffer); return framebuffer; };
    gl.texImage2D = (...args) => { allocations.push([args[3], args[4]]); return texImage2D(...args); };
    function compile(context, vertex, fragment) {
      const program = context.createProgram();
      for (const [type, text] of [[context.VERTEX_SHADER, vertex], [context.FRAGMENT_SHADER, fragment]]) {
        const shader = context.createShader(type);
        context.shaderSource(shader, text); context.compileShader(shader);
        if (!context.getShaderParameter(shader, context.COMPILE_STATUS)) throw new Error(context.getShaderInfoLog(shader));
        context.attachShader(program, shader); context.deleteShader(shader);
      }
      context.linkProgram(program);
      if (!context.getProgramParameter(program, context.LINK_STATUS)) throw new Error(context.getProgramInfoLog(program));
      return program;
    }
    // Matches production billboard construction: same centres, projected camera-
    // facing quads, and the module's actual spherical DEPTH_FRAGMENT.
    const splatVertex = `#version 300 es
      precision highp float;layout(location=0)in vec3 a_position;
      uniform mat4 u_projection;uniform float u_radius;uniform vec2 u_camera;
      out vec2 v_uv;out vec3 v_center;out vec3 v_color;flat out int v_pass;
      const vec2 Q[6]=vec2[6](vec2(-1,-1),vec2(1,-1),vec2(1,1),vec2(-1,-1),vec2(1,1),vec2(-1,1));
      void main(){v_uv=Q[gl_VertexID];v_center=a_position-vec3(u_camera,0.);v_color=vec3(.1,.5,.7);v_pass=0;
        gl_Position=u_projection*vec4(v_center+vec3(v_uv*u_radius,0.),1.);}`;
    const fullVertex = `#version 300 es
      precision highp float;out vec2 uv;
      void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));uv=p;gl_Position=vec4(p*2.-1.,0.,1.);}`;
    const analyticFragment = `#version 300 es
      precision highp float;in vec2 uv;uniform mat4 u_projection;uniform vec4 u_plane;
      uniform int u_mode;uniform float u_target_width;out vec4 color;
      void main(){
        if(uv.x<.12||uv.x>.88||uv.y<.10||uv.y>.90)discard;
        float depth;
        if(u_mode==1){if(abs(uv.x-.5)<1./u_target_width)discard;depth=uv.x<.5?.025:.05;}
        else{vec3 ray=vec3((uv*2.-1.)/vec2(u_projection[0][0],u_projection[1][1]),-1.);depth=u_plane.w/dot(u_plane.xyz,ray);}
        vec4 clip=u_projection*vec4((uv*2.-1.)*depth/vec2(u_projection[0][0],u_projection[1][1]),-depth,1.);
        gl_FragDepth=clip.z/clip.w*.5+.5;color=vec4(depth,.1,.5,.7);
      }`;
    const splat = compile(gl, splatVertex, DEPTH_FRAGMENT), analytic = compile(gl, fullVertex, analyticFragment);
    const splatVao = gl.createVertexArray(), fullVao = gl.createVertexArray(), buffer = gl.createBuffer();
    gl.bindVertexArray(splatVao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0); gl.vertexAttribDivisor(0, 1);
    const su = Object.fromEntries(['projection', 'radius', 'camera'].map(name => [name, gl.getUniformLocation(splat, 'u_' + name)]));
    const au = Object.fromEntries(['projection', 'plane', 'mode', 'target_width'].map(name => [name, gl.getUniformLocation(analytic, 'u_' + name)]));
    const surface = createSurfacePass(gl, compile);
    if (!surface) throw new Error('EXT_color_buffer_float required');
    const width = Math.round(canvas.width * settings.target_scale), height = Math.round(canvas.height * settings.target_scale);
    const dx = settings.marker_spacing_m, radius = dx * settings.radius_to_spacing, centreDepth = .04;
    const normalize = v => { const length = Math.hypot(...v); return v.map(x => x / length); };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const normal = normalize([-.28, .23, 1]), tangentX = normalize([1, 0, .28]), tangentY = normalize(cross(normal, tangentX));
    const luminance = (data, x, y) => { const i = (y * canvas.width + x) * 4; return (.2126 * data[i] + .7152 * data[i + 1] + .0722 * data[i + 2]) / 255; };
    const roi = (w, h) => settings.roi_fraction.map((v, i) => Math.round(v * (i % 2 ? h : w)));
    const [x0, y0, x1, y1] = roi(canvas.width, canvas.height);
    const roiCount = (x1 - x0) * (y1 - y0);
    function signature(array) {
      let hash = 2166136261;
      for (const byte of new Uint8Array(array.buffer, array.byteOffset, array.byteLength)) hash = Math.imul(hash ^ byte, 16777619) >>> 0;
      return hash.toString(16).padStart(8, '0');
    }
    function render(projection, camera, plane, count, mode, effectiveRadius = radius) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(.043, .071, .102, 1); gl.depthMask(true); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      surface.render({ canvasWidth: canvas.width, canvasHeight: canvas.height, projection, radius: effectiveRadius, material: settings.material, drawDepth() {
        if (mode === 'particles') {
          gl.useProgram(splat); gl.bindVertexArray(splatVao); gl.uniformMatrix4fv(su.projection, false, projection);
          gl.uniform1f(su.radius, effectiveRadius); gl.uniform2fv(su.camera, camera); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
        } else {
          gl.useProgram(analytic); gl.bindVertexArray(fullVao); gl.uniformMatrix4fv(au.projection, false, projection);
          gl.uniform4fv(au.plane, plane); gl.uniform1i(au.mode, mode === 'separate' ? 1 : 0);
          gl.uniform1f(au.target_width, width); gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
      } });
      if (allocations.length !== 3 || allocations.some(size => size[0] !== width || size[1] !== height)) throw new Error('Fixture target schema changed: expected three fixed-size RGBA32F surface targets');
      const colors = new Uint8Array(canvas.width * canvas.height * 4);
      gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, colors);
      const png = canvas.toDataURL('image/png').split(',')[1];
      const raw = new Float32Array(width * height * 4), filtered = new Float32Array(raw.length);
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffers[0]); gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, raw);
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffers[2]); gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, filtered);
      const error = gl.getError(); if (error) throw new Error(`WebGL error ${error}`);
      return { colors, raw, filtered, png };
    }
    function depthStats(raw, filtered, projection, plane) {
      const bounds = [width, height, -1, -1], finalBounds = [...bounds];
      let rawCount = 0, finalCount = 0, lost = 0, rawHoles = 0, finalHoles = 0, errorSum = 0, error2 = 0, count = 0, exteriorGrowth = 0;
      const [rx0, ry0, rx1, ry1] = roi(width, height);
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const index = (y * width + x) * 4, before = raw[index], after = filtered[index];
        for (let channel = 0; channel < 4; channel++) if (!Number.isFinite(raw[index + channel]) || !Number.isFinite(filtered[index + channel])) throw new Error('Nonfinite surface target');
        if (before < 0 || after < 0) throw new Error('Negative surface depth');
        if (before > 0) { rawCount++; bounds[0] = Math.min(bounds[0], x); bounds[1] = Math.min(bounds[1], y); bounds[2] = Math.max(bounds[2], x); bounds[3] = Math.max(bounds[3], y); if (!after) lost++; }
        if (after > 0) { finalCount++; finalBounds[0] = Math.min(finalBounds[0], x); finalBounds[1] = Math.min(finalBounds[1], y); finalBounds[2] = Math.max(finalBounds[2], x); finalBounds[3] = Math.max(finalBounds[3], y); }
        if (x >= rx0 && x < rx1 && y >= ry0 && y < ry1) {
          if (!before) rawHoles++; if (!after) finalHoles++;
          if (after) {
            const ray = [((x + .5) / width * 2 - 1) / projection[0], ((y + .5) / height * 2 - 1) / projection[5], -1];
            const expected = plane[3] / normalDot(plane, ray), error = after - expected;
            errorSum += error; error2 += error * error; count++;
          }
        }
      }
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if ((x < bounds[0] || x > bounds[2] || y < bounds[1] || y > bounds[3]) && filtered[(y * width + x) * 4]) exteriorGrowth++;
      return { raw_pixels: rawCount, filtered_pixels: finalCount, raw_bounds: bounds, filtered_bounds: finalBounds,
        lost_covered_pixels: lost, exterior_growth_pixels: exteriorGrowth, roi_pixels: (rx1 - rx0) * (ry1 - ry0),
        raw_roi_holes: rawHoles, filtered_roi_holes: finalHoles, roi_valid_depth_samples: count,
        depth_bias_m: count ? errorSum / count : null, depth_rmse_m: count ? Math.sqrt(error2 / count) : null,
        depth_demeaned_rms_m: count ? Math.sqrt(Math.max(0, error2 / count - (errorSum / count) ** 2)) : null };
    }
    // Plane has four entries but rays have three; use an explicit normal dot.
    const normalDot = (plane, ray) => plane[0] * ray[0] + plane[1] * ray[1] + plane[2] * ray[2];
    function colorStats(field, control) {
      const residual = new Float64Array(roiCount); let sum = 0, squares = 0, high2 = 0, fieldHigh2 = 0, controlHigh2 = 0, index = 0;
      const difference = (x, y) => luminance(field, x, y) - luminance(control, x, y);
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
        const value = difference(x, y); residual[index++] = value; sum += value; squares += value * value;
        for (const [sx, sy] of [[1, 0], [0, 1]]) {
          high2 += (difference(x - sx, y - sy) + difference(x + sx, y + sy) - 2 * value) ** 2;
          fieldHigh2 += (luminance(field, x - sx, y - sy) + luminance(field, x + sx, y + sy) - 2 * luminance(field, x, y)) ** 2;
          controlHigh2 += (luminance(control, x - sx, y - sy) + luminance(control, x + sx, y + sy) - 2 * luminance(control, x, y)) ** 2;
        }
      }
      return { residual, metrics: { mean_luminance_residual: sum / roiCount, shading_residual_rms: Math.sqrt(squares / roiCount),
        shading_demeaned_residual_rms: Math.sqrt(Math.max(0, squares / roiCount - (sum / roiCount) ** 2)),
        residual_second_difference_rms: Math.sqrt(high2 / (2 * roiCount)), field_second_difference_rms: Math.sqrt(fieldHigh2 / (2 * roiCount)), analytic_control_second_difference_rms: Math.sqrt(controlHigh2 / (2 * roiCount)) } };
    }
    const cases = [], pictures = [];
    for (const pixelRadius of settings.target_pixel_radii) {
      const fy = 2 * pixelRadius * centreDepth / (radius * height), fx = fy / (canvas.width / canvas.height), near = .001, far = .3;
      const projection = new Float32Array([fx, 0, 0, 0, 0, fy, 0, 0, 0, 0, -(far + near) / (far - near), -1, 0, 0, -2 * far * near / (far - near), 0]);
      // Large enough to cover the fixed interior ROI, including tilted perspective
      // and all camera phases, without filling the entire canvas artificially.
      const halfX = Math.ceil(.72 * centreDepth / (fx * dx)), halfY = Math.ceil(.72 * centreDepth / (fy * dx));
      const positions = [];
      for (let layer = 0; layer < settings.layer_count; layer++) for (let y = -halfY; y <= halfY; y++) for (let x = -halfX; x <= halfX; x++) {
        for (let k = 0; k < 3; k++) positions.push(dx * (x * tangentX[k] + y * tangentY[k] - layer * normal[k]) - (k === 2 ? centreDepth : 0));
      }
      const full = new Float32Array(positions), fullCount = full.length / 3;
      for (const fraction of settings.sample_fractions) {
        const count = Math.floor(fullCount * fraction), sampled = new Float32Array(count * 3);
        const coverageScale = Math.min(1.5, Math.cbrt(fullCount / count)), effectiveRadius = radius * coverageScale;
        for (let k = 0; k < count; k++) sampled.set(full.subarray(3 * Math.floor(k * fullCount / count), 3 * Math.floor(k * fullCount / count) + 3), 3 * k);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, sampled, gl.STATIC_DRAW);
        const name = `radius-${pixelRadius}-${fraction === 1 ? 'full' : 'stock-preview-fraction'}`;
        const phases = [], residuals = [];
        for (const [phase, offset] of settings.camera_offsets_target_pixels.entries()) {
          const camera = [offset[0] * 2 * centreDepth / (width * fx), offset[1] * 2 * centreDepth / (height * fy)];
          const plane = [...normal, normalDot(normal, [-camera[0], -camera[1], -centreDepth]) + effectiveRadius];
          const control = render(projection, camera, plane, count, 'analytic', effectiveRadius);
          const field = render(projection, camera, plane, count, 'particles', effectiveRadius);
          const colors = colorStats(field.colors, control.colors);
          residuals.push(colors.residual);
          phases.push({ offset_target_pixels: offset, camera_translation_m: camera, ...depthStats(field.raw, field.filtered, projection, plane), ...colors.metrics });
          if (phase === 0 || phase === settings.camera_offsets_target_pixels.length - 1) pictures.push({ name: `${name}-phase-${phase}.png`, png: field.png });
          if (phase === 0) pictures.push({ name: `${name}-analytic.png`, png: control.png });
        }
        let temporal2 = 0, maximumTemporal = 0, delta2 = 0;
        for (let i = 0; i < roiCount; i++) {
          let mean = 0; for (const residual of residuals) mean += residual[i] / residuals.length;
          for (const residual of residuals) { const delta = residual[i] - mean; temporal2 += delta * delta; maximumTemporal = Math.max(maximumTemporal, Math.abs(delta)); }
          for (let phase = 1; phase < residuals.length; phase++) delta2 += (residuals[phase][i] - residuals[0][i]) ** 2;
        }
        const rmsAcross = key => Math.sqrt(phases.reduce((sum, phase) => sum + phase[key] ** 2, 0) / phases.length);
        cases.push({ name, base_target_pixel_radius_at_centre: pixelRadius, target_pixel_radius_at_centre: pixelRadius * coverageScale,
          radius_m: effectiveRadius, coverage_radius_scale: coverageScale, projection: [...projection], full_particle_count: fullCount, sampled_particle_count: count,
          sample_fraction_requested: fraction, position_fnv1a32: signature(sampled), world_positions_unchanged_between_phases: true,
          spatial_residual_rms: rmsAcross('shading_demeaned_residual_rms'), spatial_high_frequency_rms: rmsAcross('residual_second_difference_rms'),
          temporal_residual_rms: Math.sqrt(temporal2 / (roiCount * residuals.length)), maximum_temporal_residual: maximumTemporal,
          relative_to_phase_zero_rms: Math.sqrt(delta2 / (roiCount * (residuals.length - 1))), phases });
      }
    }
    // Independent preservation gate: a two-target-pixel gap has close neighbours
    // on both sides, but their distinct depths must never be averaged/bridged.
    const fy = 2, fx = fy / (canvas.width / canvas.height);
    const projection = new Float32Array([fx, 0, 0, 0, 0, fy, 0, 0, 0, 0, -1.006689, -1, 0, 0, -.002006689, 0]);
    const separate = render(projection, [0, 0], [0, 0, 1, -.04], 0, 'separate');
    let gapPixels = 0, bridgedPixels = 0, mixedPixels = 0;
    for (let y = Math.round(height * .25); y < height * .75; y++) for (let x = Math.floor(width * .5) - 1; x <= Math.ceil(width * .5); x++) {
      const i = (y * width + x) * 4, before = separate.raw[i], after = separate.filtered[i];
      if (!before) { gapPixels++; if (after) bridgedPixels++; }
      if (after && Math.min(Math.abs(after - .025), Math.abs(after - .05)) > 1e-6) mixedPixels++;
    }
    pictures.push({ name: 'separate-depth-layers.png', png: separate.png });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); surface.dispose();
    gl.deleteBuffer(buffer); gl.deleteVertexArray(splatVao); gl.deleteVertexArray(fullVao); gl.deleteProgram(splat); gl.deleteProgram(analytic);
    return { cases, pictures, allocations, plane_normal: normal, separated_layers: { gap_pixels: gapPixels, bridged_pixels: bridgedPixels, mixed_depth_pixels: mixedPixels }, gl_error: gl.getError() };
  }, settings);
  for (const picture of result.pictures) await writeFile(join(output, picture.name), Buffer.from(picture.png, 'base64'), { flag: 'wx' });
  delete result.pictures;
  Object.assign(report, result);
  assert.deepEqual(errors, [], 'Page errors'); assert.equal(result.gl_error, 0);
  for (const item of result.cases) for (const phase of item.phases) {
    assert(phase.raw_pixels > 0 && phase.roi_valid_depth_samples > 0, `${item.name}: fixture must contain an actual surface`);
    assert.equal(phase.exterior_growth_pixels, 0, `${item.name}: no exterior silhouette growth`);
    assert.deepEqual(phase.filtered_bounds, phase.raw_bounds, `${item.name}: unchanged silhouette bounds`);
    assert.equal(phase.lost_covered_pixels, 0, `${item.name}: smoothing cannot erase covered pixels`);
    if (item.sample_fraction_requested === 1) assert.equal(phase.filtered_roi_holes, 0, `${item.name}: dense lattice must cover the entire measured ROI`);
    for (const [key, value] of Object.entries(phase)) if (typeof value === 'number') assert(Number.isFinite(value), `${item.name}: ${key} must be finite`);
  }
  assert(result.separated_layers.gap_pixels > 0, 'Layer-gap probe must contain uncovered pixels');
  assert.equal(result.separated_layers.bridged_pixels, 0, 'Separate depth layers must remain separated');
  assert.equal(result.separated_layers.mixed_depth_pixels, 0, 'Separate depth layers must not blend');
  if (reference) {
    assert.equal(reference.ok, true, 'Reference structural checks must have passed');
    assert.deepEqual(reference.settings, settings, 'A/B fixture settings must match');
    report.comparisons = result.cases.map(item => {
      const before = reference.cases.find(candidate => candidate.name === item.name);
      assert(before, `Missing reference case ${item.name}`);
      assert.equal(item.position_fnv1a32, before.position_fnv1a32, 'A/B canonical particle positions must match');
      assert.equal(item.sampled_particle_count, before.sampled_particle_count);
      const metrics = {};
      for (const key of ['spatial_residual_rms', 'spatial_high_frequency_rms', 'temporal_residual_rms']) {
        const ratio = before[key] > 0 ? item[key] / before[key] : item[key] === 0 ? 1 : null;
        metrics[key] = { reference: before[key], candidate: item[key], ratio };
        if (maximumRatio !== null) assert(ratio !== null && ratio <= maximumRatio, `${item.name}: ${key} ratio ${ratio} exceeds explicitly requested ${maximumRatio}`);
      }
      for (let i = 0; i < item.phases.length; i++) assert(item.phases[i].filtered_roi_holes <= before.phases[i].filtered_roi_holes, `${item.name}: A/B must not trade less aliasing for more holes`);
      return { name: item.name, metrics };
    });
  }
  report.ok = true;
} catch (error) {
  report.error = error.stack ?? String(error); process.exitCode = 1;
} finally {
  report.page_errors = errors;
  await browser?.close();
  await writeFile(join(output, 'result.json'), JSON.stringify(report, null, 2) + '\n', { flag: 'wx' });
  console.log(JSON.stringify({ ok: report.ok, aliasing_acceptance: report.aliasing_acceptance, output, error: report.error ?? null }));
}
