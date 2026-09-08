// Isolated software-WebGL reconstruction regressions. No API, sockets or CUDA.
import assert from 'node:assert/strict';
import { readFile, mkdir, mkdtemp, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

const { chromium } = await import(process.env.PLAYWRIGHT_MODULE ?? 'playwright');
const output = process.env.SMOKE_OUTPUT_DIR ?? await mkdtemp(join(tmpdir(), 'field-surface-'));
await mkdir(output, { recursive: true });
const source = await readFile(new URL('../../crates/sim-server/static/lab/surface.mjs', import.meta.url), 'utf8');
const browser = await chromium.launch({ args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
const errors = [];
try {
  const page = await browser.newPage({ viewport: { width: 768, height: 384 } });
  page.on('pageerror', error => errors.push(String(error)));
  await page.route('**/*', route => route.fulfill({
    body: new URL(route.request().url()).pathname.endsWith('.mjs') ? source : '<canvas width="768" height="384"></canvas>',
    contentType: new URL(route.request().url()).pathname.endsWith('.mjs') ? 'text/javascript' : 'text/html',
  }));
  await page.goto('http://surface.test/');
  const result = await page.evaluate(async () => {
    const { createSurfacePass } = await import('/surface.mjs');
    const canvas = document.querySelector('canvas'), gl = canvas.getContext('webgl2');
    if (!gl) throw new Error('Software WebGL2 required');
    const framebuffers = [], allocations = [];
    const createFramebuffer = gl.createFramebuffer.bind(gl), texImage2D = gl.texImage2D.bind(gl);
    gl.createFramebuffer = () => { const framebuffer = createFramebuffer(); framebuffers.push(framebuffer); return framebuffer; };
    gl.texImage2D = (...args) => { allocations.push([args[3], args[4]]); texImage2D(...args); };
    function compile(context, vertex, fragment) {
      const program = context.createProgram(), shaders = [];
      for (const [type, source] of [[context.VERTEX_SHADER, vertex], [context.FRAGMENT_SHADER, fragment]]) {
        const shader = context.createShader(type); shaders.push(shader);
        context.shaderSource(shader, source); context.compileShader(shader);
        if (!context.getShaderParameter(shader, context.COMPILE_STATUS)) throw new Error(context.getShaderInfoLog(shader));
        context.attachShader(program, shader);
      }
      context.linkProgram(program);
      if (!context.getProgramParameter(program, context.LINK_STATUS)) throw new Error(context.getProgramInfoLog(program));
      shaders.forEach(shader => context.deleteShader(shader)); return program;
    }
    const vertex = `#version 300 es
      precision highp float;out vec2 uv;
      void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));uv=p;gl_Position=vec4(p*2.-1.,0.,1.);}`;
    const fragment = `#version 300 es
      precision highp float;uniform int mode;uniform float width;in vec2 uv;out vec4 color;
      void main(){
        if(uv.x<.25||uv.x>.75||uv.y<.2||uv.y>.8)discard;
        if(mode<2&&abs(uv.x-.5)<1./width)discard;
        float depth=mode==1?(uv.x<.5?.8:1.4):.8+.05*uv.x+.03*uv.y;
        if(mode==2)depth+=.002*sin(uv.x*300.)*sin(uv.y*200.);
        color=vec4(depth,.85,.89,.86);gl_FragDepth=.5;
      }`;
    const depthProgram = compile(gl, vertex, fragment), vao = gl.createVertexArray();
    const modeUniform = gl.getUniformLocation(depthProgram, 'mode'), widthUniform = gl.getUniformLocation(depthProgram, 'width');
    const projection = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1.020202, -1, 0, 0, -.2020202, 0]);
    const surface = createSurfacePass(gl, compile);
    if (!surface) throw new Error('EXT_color_buffer_float required for this regression');
    const cases = [];
    function stats(data, width, height) {
      const bounds = [width, height, -1, -1]; let valid = 0, squaredResidual = 0, residualCount = 0;
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const value = data[(y * width + x) * 4];
        if (!Number.isFinite(value) || value < 0) throw new Error('Invalid reconstructed depth');
        if (!value) continue;
        valid++; bounds[0] = Math.min(bounds[0], x); bounds[1] = Math.min(bounds[1], y);
        bounds[2] = Math.max(bounds[2], x); bounds[3] = Math.max(bounds[3], y);
        const u = (x + .5) / width, v = (y + .5) / height;
        if (u > .35 && u < .65 && v > .3 && v < .7) {
          squaredResidual += (value - (.8 + .05 * u + .03 * v)) ** 2; residualCount++;
        }
      }
      return { bounds, valid, planeRmse: Math.sqrt(squaredResidual / residualCount) };
    }
    for (let mode = 0; mode < 4; mode++) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(.043, .071, .102, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      surface.render({ canvasWidth: canvas.width, canvasHeight: canvas.height, projection, radius: .008, material: 'milk', drawDepth() {
        gl.useProgram(depthProgram); gl.bindVertexArray(vao); gl.uniform1i(modeUniform, mode);
        gl.uniform1f(widthUniform, allocations[0][0]); gl.drawArrays(gl.TRIANGLES, 0, 3);
      } });
      const png = canvas.toDataURL('image/png').split(',')[1];
      const colors = new Uint8Array(canvas.width * canvas.height * 4);
      gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, colors);
      let shadingRoughness = 0, colorSamples = 0;
      const luminance = (x, y) => {
        const i = (y * canvas.width + x) * 4;
        return (colors[i] + colors[i + 1] + colors[i + 2]) / 3;
      };
      for (let y = Math.ceil(canvas.height * .3); y < canvas.height * .7; y++) for (let x = Math.ceil(canvas.width * .35); x < canvas.width * .65; x++) {
        const center = luminance(x, y);
        shadingRoughness += Math.abs(luminance(x - 1, y) + luminance(x + 1, y) - 2 * center)
          + Math.abs(luminance(x, y - 1) + luminance(x, y + 1) - 2 * center);
        colorSamples++;
      }
      const [width, height] = allocations[0], raw = new Float32Array(width * height * 4), filtered = new Float32Array(raw.length);
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffers[0]); gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, raw);
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffers[2]); gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, filtered);
      let exteriorGrowth = 0;
      const original = stats(raw, width, height), reconstructed = stats(filtered, width, height);
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        if ((x < original.bounds[0] || x > original.bounds[2] || y < original.bounds[1] || y > original.bounds[3]) && filtered[(y * width + x) * 4] > 0) exteriorGrowth++;
      }
      const middle = (Math.floor(height / 2) * width + Math.floor(width / 2)) * 4;
      cases.push({ mode, original, reconstructed, exteriorGrowth, gapBefore: raw[middle], gapAfter: filtered[middle], shadingRoughness: shadingRoughness / colorSamples, png });
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const error = gl.getError(); surface.dispose(); gl.deleteVertexArray(vao); gl.deleteProgram(depthProgram);
    return { cases, allocations, error };
  });
  for (const item of result.cases) {
    await writeFile(join(output, ['interior-gap', 'separate-depth-layers', 'corrugated-plane', 'smooth-plane'][item.mode] + '.png'), Buffer.from(item.png, 'base64'));
    delete item.png;
    assert.equal(item.exteriorGrowth, 0, 'Hole filling must not dilate an exterior silhouette');
    assert.deepEqual(item.reconstructed.bounds, item.original.bounds, 'Reconstructed coverage must retain the original bounds');
  }
  assert.equal(result.cases[0].gapBefore, 0);
  assert(result.cases[0].gapAfter > .8 && result.cases[0].gapAfter < .9, 'A bracketed same-layer hole must fill with a valid depth');
  assert.equal(result.cases[1].gapAfter, 0, 'A gap between unrelated depth layers must not be bridged');
  assert(result.cases[2].reconstructed.planeRmse < result.cases[2].original.planeRmse * .25, 'Physical-scale smoothing must attenuate corrugation');
  assert(result.cases[3].shadingRoughness < .8, 'Subpixel depth reconstruction must not produce a stair-step normal grid on a smooth plane');
  assert.equal(result.error, 0); assert.deepEqual(errors, []);
  assert.equal(result.allocations.length, 3); assert(result.allocations.every(size => Math.max(...size) <= 1024));
  const report = { ok: true, software: true, renderer: 'webgl2', ...result, output };
  await writeFile(join(output, 'result.json'), JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report));
} finally { await browser.close(); }
