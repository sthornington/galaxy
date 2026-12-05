import { clamp, createCamera, cameraMatrices, domainBounds, boxLines, obstacleMesh } from './math.mjs';
import { createGpuQueue, recordGpuWork } from './gpu-queue.mjs';
import { createSurfacePass, DEPTH_FRAGMENT } from './surface.mjs';
import { createInterfacePass } from './interface.mjs';
import { createSurfacePlayback } from './playback.mjs';
import { canInterpolate } from './protocol.mjs';
import { pickLiquid } from './picking.mjs';
import { surfaceCoverageScale } from './model.mjs';

const FIELD_VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 a_position;
layout(location=1) in vec3 a_velocity;
layout(location=2) in vec2 a_fields;
layout(location=3) in vec3 a_previous;
uniform mat4 u_view;
uniform mat4 u_projection;
uniform float u_alpha;
uniform float u_radius;
uniform int u_pass;
uniform int u_color;
uniform vec2 u_range;
uniform vec3 u_min;
uniform vec3 u_size;
uniform int u_axis;
uniform float u_slice;
uniform float u_cell;
uniform float u_traceScale;
uniform int u_traceStride;
uniform bool u_liquid;
uniform vec2 u_density;
out vec2 v_uv;
out vec3 v_color;
out vec3 v_center;
flat out int v_pass;
const vec2 QUAD[4]=vec2[4](vec2(-1,-1),vec2(1,-1),vec2(-1,1),vec2(1,1));
vec3 palette(float t) {
  vec3 a=vec3(.065,.21,.40),b=vec3(.11,.64,.71),c=vec3(.63,.83,.62),d=vec3(.95,.70,.35),e=vec3(.90,.27,.16);
  if(t<.3)return mix(a,b,t/.3);if(t<.55)return mix(b,c,(t-.3)/.25);if(t<.8)return mix(c,d,(t-.55)/.25);return mix(d,e,(t-.8)/.2);
}
void main(){
  v_pass=u_pass;v_uv=QUAD[gl_VertexID];v_center=vec3(0.);v_color=vec3(0.);
  if((!u_liquid&&a_fields.y>.5)||(u_pass==2&&gl_InstanceID%u_traceStride!=0)){
    gl_Position=vec4(3.,3.,3.,1.);return;
  }
  vec3 p=mix(a_previous,a_position,u_alpha);
  float pressure=u_liquid?a_fields.y:a_fields.x;
  float density=u_liquid?a_fields.x:u_density.x+a_fields.x*u_density.y;
  float field=u_color==0?length(a_velocity):(u_color==1?pressure:density);
  v_color=palette(clamp((field-u_range.x)/max(u_range.y-u_range.x,1e-12),0.,1.));
  vec4 center=u_view*vec4(p,1.);v_center=center.xyz;
  if(u_pass==0){center.xy+=v_uv*u_radius;gl_Position=u_projection*center;}
  else if(u_pass==1){
    float plane=u_min[u_axis]+u_size[u_axis]*u_slice;
    if(abs(p[u_axis]-plane)>u_cell*.6){gl_Position=vec4(3.,3.,3.,1.);return;}
    p[u_axis]=plane;
    p[(u_axis+1)%3]+=v_uv.x*u_cell*.53;
    p[(u_axis+2)%3]+=v_uv.y*u_cell*.53;
    gl_Position=u_projection*u_view*vec4(p,1.);
  }else{
    p+=a_velocity*u_traceScale*float(gl_VertexID%2);
    gl_Position=u_projection*u_view*vec4(p,1.);
  }
}`;

const FIELD_FRAGMENT = `#version 300 es
precision highp float;
uniform mat4 u_projection;
uniform float u_radius;
in vec2 v_uv;
in vec3 v_color;
in vec3 v_center;
flat in int v_pass;
out vec4 outputColor;
void main(){
  gl_FragDepth=gl_FragCoord.z;
  if(v_pass==0){
    float r2=dot(v_uv,v_uv);if(r2>1.)discard;
    vec3 n=vec3(v_uv,sqrt(max(0.,1.-r2)));
    vec3 point=v_center+n*u_radius;
    vec4 depth=u_projection*vec4(point,1.);gl_FragDepth=depth.z/depth.w*.5+.5;
    float diffuse=.3+.7*max(dot(n,normalize(vec3(-.5,.8,1.))),0.);
    float spec=pow(max(dot(n,normalize(vec3(-.25,.4,1.))),0.),38.);
    float rim=pow(1.-n.z,3.);
    outputColor=vec4(v_color*diffuse+vec3(.65,.83,.93)*spec*.65+vec3(.15,.32,.40)*rim,1.);
  }else if(v_pass==1){outputColor=vec4(v_color,.62);}
  else{
    // Brighten toward the velocity tip so the flow direction reads at rest.
    float tip=v_uv.x*.5+.5;
    outputColor=vec4(mix(v_color,vec3(.83,.93,1.),.18+.40*tip),.35+.55*tip);
  }
}`;

const GEOMETRY_VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 a_position;
layout(location=1) in vec3 a_normal;
uniform mat4 u_viewProjection;
out vec3 v_normal;
void main(){gl_Position=u_viewProjection*vec4(a_position,1.);v_normal=a_normal;}`;
const GEOMETRY_FRAGMENT = `#version 300 es
precision highp float;
uniform bool u_lines;
uniform float u_opacity;
in vec3 v_normal;
out vec4 outputColor;
void main(){
  if(u_lines){outputColor=vec4(v_normal,u_opacity);return;}
  vec3 n=normalize(v_normal);float light=.38+.62*abs(dot(n,normalize(vec3(-.5,1.,.65))));
  outputColor=vec4(vec3(.42,.48,.53)*light+vec3(.16,.13,.10)*pow(light,8.),u_opacity);
}`;

function compile(gl, vertex, fragment) {
  const shaders = [];
  const program = gl.createProgram();
  try {
    for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(type); shaders.push(shader); gl.shaderSource(shader, source); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    return program;
  } catch (error) { gl.deleteProgram(program); throw error; }
  finally { shaders.forEach(shader => gl.deleteShader(shader)); }
}

export function createRenderer(canvas, { onStatus = () => {}, onStats = () => {}, onError = () => {}, onCapabilities = () => {}, onFramePresented = () => {}, onLiquidClick = () => {} } = {}) {
  // Preserve the completed image for asynchronous PNG capture after its fence
  // signals, rather than forcing a synchronous GPU readback immediately after
  // submitting the render. Physics/field buffers remain unchanged.
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, depth: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  if (!gl) throw new Error('WebGL2 is unavailable. Enable browser graphics acceleration and reload.');
  let disposed = false, lost = false, graphicsFailed = false, raf = null, dirty = true;
  let scene = { mode: 'aero', domain: [1, 1, 1] }, bounds = domainBounds(scene.domain), camera = createCamera(scene.domain);
  let current = null, previous = null, pendingFrame = null, arrival = 0, duration = 0, drawCount = 0, statsStart = 0;
  const playback = createSurfacePlayback();
  let playing = false;
  let geometryDirty = false, lastDraw = null;
  let programs, fieldUniforms, geometryUniforms, frameBuffers, frameVao, geometryVao, domainBuffer, obstacleBuffer, wallBuffer;
  let interfacePass = null, surfacePass = null, surfaceProgram = null, surfaceUniforms = null;
  let domainCount = 0, obstacleCount = 0, wallCount = 0;
  const captures = [];
  const encoding = new Set(); let captureEpoch = 0;
  const settings = { field: 'speed', domain: true, obstacle: true, plane: true, flow: true, axis: 2, slice: 0.5, radius: 1, surface: true, material: 'milk' };
  const quality = { renderScale: 1, qualityCooldown: 0 };
  const gpu = createGpuQueue(gl, { onComplete: milliseconds => recordGpuWork(quality, milliseconds) });
  const uniformNames = ['view', 'projection', 'alpha', 'radius', 'pass', 'color', 'range', 'min', 'size', 'axis', 'slice', 'cell', 'traceScale', 'traceStride', 'liquid', 'density'];
  function supportsSurface() {
    return !!surfacePass || !!(scene.capillarySurface && interfacePass);
  }
  function initialize() {
    programs = [];
    try {
      programs.push(compile(gl, FIELD_VERTEX, FIELD_FRAGMENT));
      programs.push(compile(gl, GEOMETRY_VERTEX, GEOMETRY_FRAGMENT));
      fieldUniforms = Object.fromEntries(uniformNames.map(name => [name, gl.getUniformLocation(programs[0], 'u_' + name)]));
      geometryUniforms = Object.fromEntries(['viewProjection', 'lines', 'opacity'].map(name => [name, gl.getUniformLocation(programs[1], 'u_' + name)]));
      frameBuffers = [gl.createBuffer(), gl.createBuffer()];
      frameVao = gl.createVertexArray(); geometryVao = gl.createVertexArray();
      domainBuffer = gl.createBuffer(); obstacleBuffer = gl.createBuffer(); wallBuffer = gl.createBuffer();
      try { interfacePass = createInterfacePass(gl, compile); }
      catch { interfacePass = null; onStatus('Liquid interface shader unavailable · using particle reconstruction'); }
      surfacePass = null; surfaceProgram = null;
      try {
        surfacePass = createSurfacePass(gl, compile);
        if (surfacePass) {
          surfaceProgram = compile(gl, FIELD_VERTEX, DEPTH_FRAGMENT);
          surfaceUniforms = Object.fromEntries(uniformNames.map(name => [name, gl.getUniformLocation(surfaceProgram, 'u_' + name)]));
        }
      } catch (error) {
        surfacePass?.dispose(); surfacePass = null;
        if (surfaceProgram) gl.deleteProgram(surfaceProgram); surfaceProgram = null;
        onStatus('Surface filter unavailable; shaded particles remain available.');
      }
      onCapabilities({ surface: supportsSurface() });
      uploadGeometry();
      if (current) { upload(frameBuffers[0], current.records); upload(frameBuffers[1], current.records); previous = current; duration = 0; }
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
    } catch (error) { releaseResources(); throw error; }
  }
  function releaseResources() {
    gpu.reset();
    programs?.forEach(program => gl.deleteProgram(program));
    frameBuffers?.forEach(buffer => gl.deleteBuffer(buffer));
    if (frameVao) gl.deleteVertexArray(frameVao);
    if (geometryVao) gl.deleteVertexArray(geometryVao);
    if (domainBuffer) gl.deleteBuffer(domainBuffer);
    if (obstacleBuffer) gl.deleteBuffer(obstacleBuffer);
    if (wallBuffer) gl.deleteBuffer(wallBuffer);
    interfacePass?.dispose(); surfacePass?.dispose(); if (surfaceProgram) gl.deleteProgram(surfaceProgram);
  }
  function upload(buffer, values) { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, values, gl.DYNAMIC_DRAW); }
  function uploadGeometry() {
    const combine = shapes => {
      const arrays = shapes.map(obstacleMesh), mesh = new Float32Array(arrays.reduce((sum, shape) => sum + shape.length, 0));
      let offset = 0; for (const shape of arrays) { mesh.set(shape, offset); offset += shape.length; } return mesh;
    };
    const lines = boxLines(bounds), mesh = combine((scene.geometry ?? []).filter(shape => shape.role !== 'wall'));
    const walls = combine((scene.geometry ?? []).filter(shape => shape.role === 'wall'));
    domainCount = lines.length / 6; obstacleCount = mesh.length / 6; wallCount = walls.length / 6;
    upload(domainBuffer, lines); upload(obstacleBuffer, mesh); upload(wallBuffer, walls);
  }
  function schedule() {
    if (!disposed && !lost && !graphicsFailed && !document.hidden && raf === null) raf = requestAnimationFrame(render);
  }
  function invalidate() { dirty = true; schedule(); }
  function invalidateView() { cancelCaptures(); lastDraw = null; invalidate(); }
  function cancelCaptures() {
    captureEpoch++;
    captures.splice(0).forEach(request => request.resolve(null));
    for (const resolve of encoding) resolve(null);
    encoding.clear();
  }
  function applyPending(now) {
    if (geometryDirty) {
      uploadGeometry(); upload(frameBuffers[0], new Float32Array()); upload(frameBuffers[1], new Float32Array());
      geometryDirty = false;
    }
    if (captures.length && playback.latest) flushPlayback();
    const segment = pendingFrame ? null : playback.take(current, now, arrival + duration);
    const frame = pendingFrame ?? segment?.frame;
    if (!frame) return;
    pendingFrame = null;
    const continuous = canInterpolate(current, frame);
    previous = continuous ? current : frame;
    duration = segment?.duration ?? (continuous && !frame.surface ? clamp(now - arrival, 16, 250) : 0);
    arrival = segment?.start ?? now;
    dirty = true;
    current = frame;
    if (continuous) frameBuffers.reverse();
    else upload(frameBuffers[1], frame.records);
    upload(frameBuffers[0], frame.records);
  }
  function geometry(buffer, count, lines, matrices, opacity = 1) {
    if (!count) return;
    gl.useProgram(programs[1]); gl.bindVertexArray(geometryVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    for (let i = 0; i < 2; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, i * 12); }
    gl.uniformMatrix4fv(geometryUniforms.viewProjection, false, matrices.viewProjection);
    gl.uniform1i(geometryUniforms.lines, lines);
    gl.uniform1f(geometryUniforms.opacity, opacity);
    if (opacity < 1) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false); }
    gl.drawArrays(lines ? gl.LINES : gl.TRIANGLES, 0, count);
    if (opacity < 1) { gl.depthMask(true); gl.disable(gl.BLEND); }
  }
  function particleCellSize() { return current.cellSize ?? scene.cellSize ?? Math.min(...bounds.size) / Math.max(4, Math.cbrt(current.count)); }
  function particles(matrices, alpha, program = programs[0], uniforms = fieldUniforms,
    radiusScale = scene.mode === 'liquid' ? surfaceCoverageScale(scene.particleCount, current.count) : 1) {
    gl.useProgram(program); gl.bindVertexArray(frameVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, frameBuffers[0]);
    for (const [location, size, offset] of [[0, 3, 0], [1, 3, 12], [2, 2, 24]]) {
      gl.enableVertexAttribArray(location); gl.vertexAttribPointer(location, size, gl.FLOAT, false, 32, offset); gl.vertexAttribDivisor(location, 1);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, frameBuffers[1]); gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 32, 0); gl.vertexAttribDivisor(3, 1);
    const u = uniforms;
    const cell = particleCellSize();
    const radius = (scene.particleRadius ?? cell * 0.38) * settings.radius * radiusScale;
    const range = current.ranges?.[settings.field] ?? (settings.field === 'density' ? [0, 1000] : [0, 1]);
    gl.uniformMatrix4fv(u.view, false, matrices.view); gl.uniformMatrix4fv(u.projection, false, matrices.projection);
    gl.uniform1f(u.alpha, alpha); gl.uniform1f(u.radius, radius);
    gl.uniform1i(u.color, { speed: 0, pressure: 1, density: 2 }[settings.field]); gl.uniform2fv(u.range, range);
    gl.uniform3fv(u.min, bounds.min); gl.uniform3fv(u.size, bounds.size);
    let slice = settings.slice;
    if (scene.mode === 'aero') {
      const axis = settings.axis, dx = bounds.size[axis] / current.grid[axis];
      const count = Math.ceil(current.grid[axis] / current.stride);
      const index = clamp(Math.round((bounds.size[axis] * slice - dx * 0.5) / (dx * current.stride)), 0, count - 1);
      slice = (dx * 0.5 + index * dx * current.stride) / bounds.size[axis];
    }
    gl.uniform1i(u.axis, settings.axis); gl.uniform1f(u.slice, slice); gl.uniform1f(u.cell, cell);
    gl.uniform1f(u.traceScale, Math.min(...bounds.size) * 0.05 / Math.max(current.ranges?.speed?.[1] ?? 1, 1e-9));
    gl.uniform1i(u.traceStride, Math.max(1, Math.ceil(current.count / 6000)));
    gl.uniform1i(u.liquid, scene.mode === 'liquid'); gl.uniform2fv(u.density, scene.densityConversion ?? [0, 0]);
    if (scene.mode === 'liquid') {
      gl.uniform1i(u.pass, 0); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, current.count);
    } else {
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      if (settings.plane) { gl.uniform1i(u.pass, 1); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, current.count); }
      if (settings.flow) { gl.uniform1i(u.pass, 2); gl.drawArraysInstanced(gl.LINES, 0, 2, current.count); }
      gl.depthMask(true); gl.disable(gl.BLEND);
    }
  }
  function render(now) {
    raf = null;
    if (disposed || lost || graphicsFailed || gl.isContextLost() || document.hidden) return;
    try {
      if (!gpu.poll()) { schedule(); return; }
    } catch (error) {
      graphicsFailed = true; gpu.reset(gl.isContextLost()); cancelCaptures();
      onStatus('GPU completion failed · reload to recover graphics'); onError(error); return;
    }
    // CPU acceptance and command submission do not mean the new scene is
    // visible. Notify only after its existing completion fence has signaled.
    // Replacing a scene or losing the context clears lastDraw, invalidating
    // an older scene's notification without changing queue/capture ordering.
    if (lastDraw && !lastDraw.presented && lastDraw.sequence !== undefined) {
      lastDraw.presented = true;
      onFramePresented({ scene: lastDraw.scene, sequence: lastDraw.sequence });
    }
    // A capture pins a minimum accepted sequence at request time. A newer
    // incoming stream must not starve a completed image while the GPU is slow.
    // Scene/camera/settings changes cancel requests instead of saving a view
    // different from the one the user requested.
    const batch = lastDraw?.alpha === 1 ? captures.filter(request => request.target === null
      || (lastDraw.sequence !== undefined && lastDraw.sequence >= request.target)) : [];
    if (batch.length) {
      for (const request of batch) captures.splice(captures.indexOf(request), 1);
      const epoch = captureEpoch;
      for (const { resolve } of batch) {
        encoding.add(resolve);
        canvas.toBlob(blob => {
          encoding.delete(resolve);
          resolve(!disposed && !lost && !document.hidden && epoch === captureEpoch ? blob : null);
        }, 'image/png');
      }
      if (dirty || pendingFrame || playback.latest || captures.length) schedule();
      return;
    }
    const startedAt = performance.now();
    applyPending(now);
    const alpha = captures.length ? 1 : duration > 0 ? clamp((now - arrival) / duration, 0, 1) : 1;
    if (!dirty && alpha >= 1 && captures.length === 0) return;
    const scale = Math.min(window.devicePixelRatio || 1, 2) * quality.renderScale;
    const width = Math.max(1, Math.round(canvas.clientWidth * scale)), height = Math.max(1, Math.round(canvas.clientHeight * scale));
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
    gl.viewport(0, 0, width, height); gl.clearColor(0.043, 0.071, 0.102, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const matrices = cameraMatrices(camera, width / height);
    const nativeSurface = settings.surface && settings.material !== 'field' && interfacePass?.supports(current?.surface);
    const priorSurface = nativeSurface && previous && current.time - previous.time <= 2.01 * current.dt ? previous.surface : null;
    if (settings.domain && !nativeSurface) geometry(domainBuffer, domainCount, true, matrices);
    if (settings.obstacle) geometry(obstacleBuffer, obstacleCount, false, matrices);
    if (current) {
      if (nativeSurface) {
        interfacePass.draw(current.surface, priorSurface, alpha, bounds, matrices, settings.material);
      } else if (scene.mode === 'liquid' && settings.surface && surfacePass) {
        try {
          // Overlapping depth kernels reconstruct a display surface from the
          // samples. Both views account for preview thinning; particle balls
          // retain smaller radii than the overlapping surface kernels. These
          // are display radii only, never additional physical material.
          const surfaceScale = 1.65 * surfaceCoverageScale(scene.particleCount, current.count);
          surfacePass.render({ canvasWidth: width, canvasHeight: height, projection: matrices.projection,
            radius: (scene.particleRadius ?? particleCellSize() * 0.38) * settings.radius * surfaceScale, material: settings.material,
            drawDepth: () => particles(matrices, alpha, surfaceProgram, surfaceUniforms, surfaceScale) });
        } catch (error) {
          surfacePass.dispose(); surfacePass = null;
          gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, width, height); gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
          onCapabilities({ surface: supportsSurface() }); onStatus('Surface target unavailable · showing shaded particles'); particles(matrices, alpha);
        }
      } else particles(matrices, alpha);
    }
    if (settings.domain && nativeSurface) geometry(domainBuffer, domainCount, true, matrices, 0.29);
    if (settings.obstacle) geometry(wallBuffer, wallCount, false, matrices, nativeSurface ? 0.035 : 0.14);
    gl.bindVertexArray(null);
    try { gpu.submit(startedAt); }
    catch (error) {
      graphicsFailed = true; gpu.reset(gl.isContextLost()); cancelCaptures(); onError(error); return;
    }
    lastDraw = { alpha, sequence: current?.sequence, scene, presented: false };
    if (current && scene.mode === 'liquid') {
      const size = surfaceCoverageScale(scene.particleCount, current.count) * (settings.surface && surfacePass ? 1.65 : 1);
      lastDraw.pick = { matrices, current, previous, alpha, surface: nativeSurface ? current.surface : null, priorSurface,
        radius: (scene.particleRadius ?? particleCellSize() * .38) * settings.radius * size, obstacles: settings.obstacle ? scene.geometry ?? [] : [] };
    }
    drawCount++;
    if (!statsStart) statsStart = now;
    if (now - statsStart >= 500 || alpha >= 1) {
      onStats({ count: current?.count ?? 0, draws: drawCount, fps: now > statsStart ? drawCount * 1000 / (now - statsStart) : null,
        idle: alpha >= 1, scale: quality.renderScale, surface: scene.mode === 'liquid' && settings.surface && !!(nativeSurface || surfacePass), receivedAt: current?.receivedAt, time: current?.time ?? 0 });
      drawCount = 0; statsStart = now;
    }
    dirty = false;
    // Continue polling even when interpolation has ended, so a slow final
    // frame is measured and captures can wait without blocking the UI.
    if (alpha < 1) dirty = true;
    schedule();
  }
  function defaultCamera() {
    const result = createCamera(scene.domain);
    if (scene.capillaryImpact) {
      result.yaw = -0.46; result.pitch = 0.35;
      result.target[1] -= bounds.size[1] * 0.055;
    }
    return result;
  }
  function setScene(next) {
    cancelCaptures();
    scene = next; bounds = domainBounds(next.domain); camera = defaultCamera();
    current = previous = pendingFrame = null; playback.reset(); playing = false; duration = 0; lastDraw = null; geometryDirty = true;
    onCapabilities({ surface: supportsSurface() });
    invalidate();
  }
  function flushPlayback() {
    pendingFrame = playback.latest ?? pendingFrame;
    playback.reset(); duration = 0;
  }
  function setPlaying(value) {
    if (playing === value) return;
    playing = value;
    if (!value) { flushPlayback(); invalidate(); }
  }
  function pushFrame(frame) {
    const latest = playback.latest ?? pendingFrame ?? current;
    if (disposed || graphicsFailed || (latest && frame.sequence <= latest.sequence)) return false;
    if (playing && frame.surface && latest && canInterpolate(latest, frame) && !document.hidden && !lost) {
      playback.push(frame);
    } else {
      playback.reset(); pendingFrame = frame;
    }
    onStatus('WebGL2 · connected'); invalidate(); return true;
  }
  function setCamera(view) {
    cancelCaptures(); lastDraw = null;
    if (view === 'reset') camera = defaultCamera();
    else if (view === 'top') { camera.yaw = 0; camera.pitch = Math.PI / 2 - 0.001; }
    else if (view === 'front') { camera.yaw = 0; camera.pitch = 0; }
    else if (view === 'side') { camera.yaw = Math.PI / 2; camera.pitch = 0; }
    else { const oblique = defaultCamera(); camera.yaw = oblique.yaw; camera.pitch = oblique.pitch; }
    invalidate();
  }
  const pointers = new Map(); let lastPinch = 0;
  const pinch = () => { const [a, b] = [...pointers.values()]; return a && b ? Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) : 0; };
  const pan = (dx, dy) => {
    const scale = camera.distance * 0.0015;
    camera.target[0] -= Math.cos(camera.yaw) * dx * scale; camera.target[2] += Math.sin(camera.yaw) * dx * scale; camera.target[1] += dy * scale;
  };
  let click = null;
  const down = event => {
    canvas.focus({ preventScroll: true }); canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, event); lastPinch = pinch();
    click = pointers.size === 1 && scene.mode === 'liquid' && lastDraw?.pick && !event.shiftKey && [0, 2].includes(event.button)
      ? { id: event.pointerId, x: event.clientX, y: event.clientY, scene, pull: event.button === 2 || event.ctrlKey } : null;
  };
  const move = event => {
    const before = pointers.get(event.pointerId); if (!before) return;
    pointers.set(event.pointerId, event);
    if (click) {
      if (Math.hypot(event.clientX - click.x, event.clientY - click.y) <= 4 && !event.shiftKey) return;
      click = null;
    }
    if (pointers.size > 1) { const next = pinch(); if (lastPinch > 0 && next > 0) camera.distance = clamp(camera.distance * lastPinch / next, camera.span * 0.05, camera.span * 12); lastPinch = next; }
    else if (event.shiftKey || event.buttons === 2) pan(event.clientX - before.clientX, event.clientY - before.clientY);
    else { camera.yaw -= (event.clientX - before.clientX) * 0.006; camera.pitch = clamp(camera.pitch + (event.clientY - before.clientY) * 0.006, -1.56, 1.56); }
    invalidateView();
  };
  const up = event => {
    const gesture = click;
    click = null; pointers.delete(event.pointerId); lastPinch = pinch();
    if (event.type !== 'pointerup' || !gesture || gesture.id !== event.pointerId || gesture.scene !== scene
        || event.shiftKey || Math.hypot(event.clientX - gesture.x, event.clientY - gesture.y) > 4 || !lastDraw?.pick || lost || graphicsFailed) return;
    const rect = canvas.getBoundingClientRect();
    const x = 2 * (event.clientX - rect.left) / rect.width - 1, y = 1 - 2 * (event.clientY - rect.top) / rect.height;
    onLiquidClick(pickLiquid(lastDraw.pick, bounds, x, y, gesture.pull), gesture.pull);
  };
  const wheel = event => { event.preventDefault(); camera.distance = clamp(camera.distance * Math.exp(event.deltaY * 0.001), camera.span * 0.05, camera.span * 12); invalidateView(); };
  const key = event => {
    const directions = { ArrowLeft: [-15, 0], ArrowRight: [15, 0], ArrowUp: [0, -15], ArrowDown: [0, 15] };
    if (directions[event.key]) {
      event.preventDefault(); const [dx, dy] = directions[event.key];
      if (event.shiftKey) pan(dx, dy); else { camera.yaw -= dx * 0.006; camera.pitch = clamp(camera.pitch + dy * 0.006, -1.56, 1.56); }
      invalidateView();
    } else if (['+', '=', '-'].includes(event.key)) wheel({ deltaY: event.key === '-' ? 100 : -100, preventDefault: () => event.preventDefault() });
    else if (event.key === 'Home') { event.preventDefault(); setCamera('reset'); }
  };
  const contextMenu = event => event.preventDefault();
  const contextLost = event => { event.preventDefault(); lost = true; gpu.reset(true); flushPlayback(); lastDraw = null; if (raf !== null) cancelAnimationFrame(raf); raf = null; cancelCaptures(); onStatus('WebGL2 context lost · waiting for browser recovery'); };
  const contextRestored = () => { if (disposed) return; try { lost = false; graphicsFailed = false; initialize(); invalidate(); onStatus('WebGL2 · graphics restored'); } catch (error) { graphicsFailed = true; lost = gl.isContextLost(); onError(error); } };
  const visibility = () => { if (document.hidden) { flushPlayback(); gpu.suspendTiming(); if (raf !== null) cancelAnimationFrame(raf); raf = null; cancelCaptures(); } else { duration = 0; invalidate(); } };
  const listeners = { pointerdown: down, pointermove: move, pointerup: up, pointercancel: up, lostpointercapture: up, wheel, keydown: key,
    contextmenu: contextMenu, dblclick: () => { if (scene.mode !== 'liquid') setCamera('reset'); }, webglcontextlost: contextLost, webglcontextrestored: contextRestored };
  initialize();
  for (const [name, listener] of Object.entries(listeners)) canvas.addEventListener(name, listener, name === 'wheel' ? { passive: false } : undefined);
  document.addEventListener('visibilitychange', visibility);
  const resizeObserver = new ResizeObserver(invalidateView); resizeObserver.observe(canvas); invalidate();
  return {
    setScene, pushFrame, setCamera, setPlaying,
    get capabilities() { return { surface: supportsSurface() }; },
    configure(next) { Object.assign(settings, next); invalidateView(); },
    capture() { if (lost || graphicsFailed || disposed || document.hidden) return Promise.resolve(null); return new Promise(resolve => {
      captures.push({ resolve, target: (playback.latest ?? pendingFrame ?? current)?.sequence ?? null }); schedule();
    }); },
    dispose() {
      if (disposed) return;
      disposed = true; if (raf !== null) cancelAnimationFrame(raf);
      cancelCaptures(); resizeObserver.disconnect();
      for (const [name, listener] of Object.entries(listeners)) canvas.removeEventListener(name, listener);
      document.removeEventListener('visibilitychange', visibility);
      playback.reset(); if (!lost) releaseResources(); current = previous = pendingFrame = null;
    },
  };
}
