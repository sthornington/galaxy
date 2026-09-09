import { createCamera, cameraMatrices, clamp } from '../lab/math.mjs';
import { packPresentation, colorMaximum, modelScales } from './model.mjs';

const VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 aOldStart;
layout(location=1) in vec3 aOldEnd;
layout(location=2) in vec4 aOldValues;
layout(location=3) in vec3 aStart;
layout(location=4) in vec3 aEnd;
layout(location=5) in vec4 aValues;
layout(location=6) in float aMatched;
uniform mat4 uMatrix;
uniform vec3 uScale;
uniform vec2 uResolution;
uniform float uWidth;
uniform int uField;
uniform float uMaximum;
uniform float uAlpha;
uniform bool uHeads;
uniform bool uLog;
out float vSide;
out float vMagnitude;
out vec2 vUv;
const vec2 corners[6]=vec2[6](vec2(0.,-1.),vec2(0.,1.),vec2(1.,-1.),vec2(1.,-1.),vec2(0.,1.),vec2(1.,1.));
void main(){
  vec2 corner=corners[gl_VertexID];
  vUv=vec2(corner.x*2.-1.,corner.y);
  vec4 a=uMatrix*vec4((mix(aOldStart,aStart,uAlpha)*uScale).xzy,1.);
  vec4 b=uMatrix*vec4((mix(aOldEnd,aEnd,uAlpha)*uScale).xzy,1.);
  if(a.w<=0.||b.w<=0.||(aMatched<.5&&uAlpha<.99999)){gl_Position=vec4(2.,2.,2.,1.);vSide=2.;vMagnitude=0.;return;}
  vec2 delta=(b.xy/b.w-a.xy/a.w)*uResolution;
  float span=length(delta);
  vec2 normal=span>1e-6?vec2(-delta.y,delta.x)/span:vec2(0.,1.);
  vec4 p=mix(a,b,corner.x);
  p.xy+=(uHeads?vUv:normal*corner.y)*uWidth*2./uResolution*p.w;
  gl_Position=p;vSide=corner.y;
  vec4 fields=mix(aOldValues,aValues,uAlpha);
  float value=uField==0?mix(fields.x,fields.z,corner.x):mix(fields.y,fields.w,corner.x);
  vMagnitude=clamp(uLog?log(1.+value)/log(1.+uMaximum):value/max(uMaximum,1e-20),0.,1.);
}`;
const FRAGMENT = `#version 300 es
precision highp float;
in float vSide;in float vMagnitude;
in vec2 vUv;
uniform float uOpacity;uniform bool uGuide;uniform bool uHeads;
out vec4 color;
void main(){
  float radius=length(vUv);
  float edge=1.-smoothstep(uHeads?.65:.55,1.,uHeads?radius:abs(vSide));
  vec3 cold=vec3(.035,.27,.38),cyan=vec3(.14,.72,.85),white=vec3(.83,.94,.88),hot=vec3(1.,.48,.19);
  vec3 tint=vMagnitude<.35?mix(cold,cyan,vMagnitude/.35):vMagnitude<.7?mix(cyan,white,(vMagnitude-.35)/.35):mix(white,hot,(vMagnitude-.7)/.3);
  if(uGuide)tint=vec3(.11,.22,.3);
  if(uHeads)tint=mix(tint,vec3(.92,.98,1.),.65*(1.-smoothstep(.0,.8,radius)));
  float alpha=edge*uOpacity;
  if(alpha<.001)discard;
  color=vec4(tint*alpha,alpha);
}`;

function guideSegments() {
  const result = [];
  for (let axis = 0; axis < 3; axis++) for (const a of [-3.5, 3.5]) for (const b of [-3.5, 3.5]) {
    const start = [-3.5, -3.5, -3.5], end = [...start];
    start[(axis + 1) % 3] = end[(axis + 1) % 3] = a;
    start[(axis + 2) % 3] = end[(axis + 2) % 3] = b;
    end[axis] = 3.5; result.push(...start, ...end, 0, 0, 0, 0, ...start, ...end, 0, 0, 0, 0, 1);
  }
  return new Float32Array(result);
}

export function createRenderer(canvas, { onStatus = () => {}, onError = () => {}, onPresented = () => {} } = {}) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, depth: true, powerPreference: 'high-performance' });
  if (!gl) throw new Error('WebGL2 is required for the streamline view.');
  let program, vao, buffer, headBuffer, guides, uniforms, frame = null, pending = null, count = 0, headCount = 0;
  let raf = null, fence = null, drawnFrame = null, disposed = false, lost = false, failed = false, dirty = true;
  let view = 'core', field = 'speed', colorScale = 'absolute', transition = null;
  const freshCamera = () => { const c = createCamera({ min: [-3.5, -3.5, -3.5], max: [3.5, 3.5, 3.5] }); c.distance = c.span * .92; c.yaw = -.75; c.pitch = .32; return c; };
  let camera = freshCamera();
  const pointers = new Map(), listeners = [];
  function listen(target, event, fn, options) { target.addEventListener(event, fn, options); listeners.push(() => target.removeEventListener(event, fn, options)); }
  function shader(type, source) {
    const shader = gl.createShader(type); if (!shader) throw new Error('Cannot allocate shader.');
    gl.shaderSource(shader, source); gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) { const error = gl.getShaderInfoLog(shader); gl.deleteShader(shader); throw new Error('Streamline shader: ' + error); }
    return shader;
  }
  function release() {
    if (fence) gl.deleteSync(fence); fence = null;
    if (buffer) gl.deleteBuffer(buffer); if (headBuffer) gl.deleteBuffer(headBuffer); if (guides) gl.deleteBuffer(guides); if (vao) gl.deleteVertexArray(vao); if (program) gl.deleteProgram(program);
    buffer = headBuffer = guides = vao = program = null;
  }
  function create() {
    let vs, fs;
    try {
      vs = shader(gl.VERTEX_SHADER, VERTEX); fs = shader(gl.FRAGMENT_SHADER, FRAGMENT);
      program = gl.createProgram(); gl.attachShader(program, vs); gl.attachShader(program, fs); gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('Streamline pipeline: ' + gl.getProgramInfoLog(program));
      vao = gl.createVertexArray(); buffer = gl.createBuffer(); headBuffer = gl.createBuffer(); guides = gl.createBuffer();
      if (!vao || !buffer || !headBuffer || !guides) throw new Error('Cannot allocate geometry buffers.');
      gl.bindBuffer(gl.ARRAY_BUFFER, guides); gl.bufferData(gl.ARRAY_BUFFER, guideSegments(), gl.STATIC_DRAW);
      uniforms = Object.fromEntries(['Matrix', 'Scale', 'Resolution', 'Width', 'Field', 'Maximum', 'Opacity', 'Guide', 'Alpha', 'Heads', 'Log'].map(name => [name, gl.getUniformLocation(program, 'u' + name)]));
    } catch (error) { release(); throw error; }
    finally { if (vs) gl.deleteShader(vs); if (fs) gl.deleteShader(fs); }
  }
  const wake = () => { if (raf === null && !disposed && !lost && !failed && !document.hidden) raf = requestAnimationFrame(render); };
  const invalidate = () => { dirty = true; wake(); };
  function attributes(source) {
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, source);
    for (const [location, size, offset] of [[0, 3, 0], [1, 3, 12], [2, 4, 24], [3, 3, 40], [4, 3, 52], [5, 4, 64], [6, 1, 80]]) {
      gl.enableVertexAttribArray(location); gl.vertexAttribPointer(location, size, gl.FLOAT, false, 84, offset); gl.vertexAttribDivisor(location, 1);
    }
  }
  function render(now) {
    raf = null;
    if (disposed || lost || failed || document.hidden) return;
    try {
      if (fence) {
        const status = gl.clientWaitSync(fence, 0, 0);
        if (status === gl.WAIT_FAILED) throw new Error('Streamline GPU fence failed. Reload to recover.');
        if (status === gl.TIMEOUT_EXPIRED) { wake(); return; }
        gl.deleteSync(fence); fence = null;
        if (drawnFrame) { onPresented(drawnFrame); drawnFrame = null; }
      }
      if (pending && (!transition || now >= transition.start + transition.duration || !pending.animate || pending.presentationEpoch !== frame.presentationEpoch)) {
        const previous = frame; frame = pending; pending = null; const data = packPresentation(previous, frame);
        count = data.segments.length / 21; headCount = data.heads.length / 21;
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, data.segments, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, headBuffer); gl.bufferData(gl.ARRAY_BUFFER, data.heads, gl.DYNAMIC_DRAW);
        transition = data.interpolate ? { start: now, duration: clamp(frame.presentationMs ?? 140, 60, 250), from: previous.s, to: frame.s } : null;
        dirty = true;
      }
      const alpha = transition ? clamp((now - transition.start) / transition.duration, 0, 1) : 1;
      if ((!dirty && alpha >= 1) || !frame) return;
      const presentationS = transition ? transition.from + (transition.to - transition.from) * alpha : frame.s;
      const presentationScales = modelScales(presentationS);
      if (transition && alpha >= 1) transition = null;
      dirty = false;
      // Fixed bounded resolution: shader warm-up must not permanently degrade
      // one-pixel curves. The fence already bounds slow-GPU queue growth.
      const rect = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 1.5);
      const width = Math.max(1, Math.round(rect.width * dpr)), height = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      gl.viewport(0, 0, width, height); gl.clearColor(.025, .046, .071, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(program); gl.uniformMatrix4fv(uniforms.Matrix, false, cameraMatrices(camera, width / height).viewProjection);
      gl.uniform2f(uniforms.Resolution, width, height); gl.uniform1i(uniforms.Field, field === 'speed' ? 0 : 1);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.disable(gl.DEPTH_TEST); gl.depthMask(false);
      attributes(guides); gl.uniform3f(uniforms.Scale, 1, 1, 1); gl.uniform1f(uniforms.Maximum, 1); gl.uniform1i(uniforms.Guide, 1); gl.uniform1f(uniforms.Alpha, 1); gl.uniform1i(uniforms.Heads, 0); gl.uniform1i(uniforms.Log, 0);
      gl.uniform1f(uniforms.Width, .7 * dpr); gl.uniform1f(uniforms.Opacity, .75); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, 12);
      attributes(buffer); const zoom = view === 'core' ? 1 / presentationScales.lr : 1; gl.uniform3f(uniforms.Scale, zoom, zoom, zoom); gl.uniform1i(uniforms.Guide, 0); gl.uniform1f(uniforms.Alpha, alpha); gl.uniform1i(uniforms.Log, colorScale === 'absolute' ? 1 : 0);
      gl.uniform1f(uniforms.Maximum, colorMaximum(frame, field, colorScale));
      gl.uniform1f(uniforms.Width, 3.8 * dpr); gl.uniform1f(uniforms.Opacity, headCount ? .001 : .004); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      // Keep the field palette legible where many projected curves overlap.
      // Only the faint halo is additive; the main curve is depth-occluded and
      // uses premultiplied-alpha compositing instead of whitening by addition.
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
      gl.uniform1f(uniforms.Width, (headCount ? .8 : 1.2) * dpr); gl.uniform1f(uniforms.Opacity, headCount ? .23 : .94); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      if (headCount) {
        attributes(headBuffer); gl.uniform1i(uniforms.Heads, 1); gl.uniform1f(uniforms.Width, 3.6 * dpr); gl.uniform1f(uniforms.Opacity, 1);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, headCount);
      }
      gl.depthMask(true); gl.disable(gl.BLEND);
      fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); if (!fence) throw new Error('Cannot fence streamline rendering.');
      drawnFrame = { ...frame, presentation_s: presentationS, interpolation_alpha: alpha }; gl.flush(); wake();
      if (alpha < 1) dirty = true;
      onStatus(headCount ? `WebGL2 · ${headCount} dye heads + sampled trails · ${alpha < 1 ? 'interpolated display' : 'snapshot'}` : `WebGL2 · ${frame.lines.toLocaleString()} instantaneous streamlines · ${count.toLocaleString()} segments`);
    } catch (error) { failed = true; release(); onError(error); onStatus('Graphics unavailable · reload to recover'); }
  }
  create();
  const resize = new ResizeObserver(invalidate); resize.observe(canvas);
  listen(canvas, 'pointerdown', event => { canvas.focus(); canvas.setPointerCapture(event.pointerId); pointers.set(event.pointerId, [event.clientX, event.clientY]); });
  listen(canvas, 'pointermove', event => {
    const before = pointers.get(event.pointerId); if (!before) return;
    const after = [event.clientX, event.clientY];
    if (pointers.size === 2) {
      const other = [...pointers.entries()].find(([id]) => id !== event.pointerId)[1];
      const d0 = Math.hypot(before[0] - other[0], before[1] - other[1]), d1 = Math.hypot(after[0] - other[0], after[1] - other[1]);
      if (d1 > 1) camera.distance = clamp(camera.distance * d0 / d1, camera.span * .15, camera.span * 7);
    } else if (event.shiftKey || event.buttons === 2) {
      const factor = camera.distance / Math.max(canvas.clientHeight, 1) * .7;
      camera.target[0] -= (after[0] - before[0]) * factor; camera.target[1] += (after[1] - before[1]) * factor;
    } else { camera.yaw -= (after[0] - before[0]) * .007; camera.pitch = clamp(camera.pitch + (after[1] - before[1]) * .007, -1.45, 1.45); }
    pointers.set(event.pointerId, after); invalidate();
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) listen(canvas, type, event => pointers.delete(event.pointerId));
  listen(canvas, 'contextmenu', event => event.preventDefault());
  listen(canvas, 'wheel', event => { event.preventDefault(); camera.distance = clamp(camera.distance * Math.exp(event.deltaY * .001), camera.span * .15, camera.span * 7); invalidate(); }, { passive: false });
  listen(canvas, 'keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', '+', '-', '='].includes(event.key)) return;
    event.preventDefault(); if (event.key === 'Home') camera = freshCamera();
    if (event.key === 'ArrowLeft') camera.yaw -= .1; if (event.key === 'ArrowRight') camera.yaw += .1;
    if (event.key === 'ArrowUp') camera.pitch = clamp(camera.pitch + .1, -1.45, 1.45); if (event.key === 'ArrowDown') camera.pitch = clamp(camera.pitch - .1, -1.45, 1.45);
    if (['+', '=', '-'].includes(event.key)) camera.distance = clamp(camera.distance * (event.key === '-' ? 1.1 : .9), camera.span * .15, camera.span * 7);
    invalidate();
  });
  listen(document, 'visibilitychange', () => { pointers.clear(); if (document.hidden && raf !== null) { cancelAnimationFrame(raf); raf = null; } else invalidate(); });
  listen(canvas, 'webglcontextlost', event => { event.preventDefault(); lost = true; fence = null; if (raf !== null) cancelAnimationFrame(raf); raf = null; onStatus('Graphics context lost · waiting for restoration'); });
  listen(canvas, 'webglcontextrestored', () => { if (disposed) return; try { lost = false; failed = false; create(); pending ??= frame; invalidate(); } catch (error) { failed = true; onError(error); } });
  return {
    pushFrame(value) { if (!disposed && !failed) { pending = value; wake(); } },
    configure(options) { if (options.view) view = options.view; if (options.field) field = options.field; if (options.colorScale) colorScale = options.colorScale; if (options.animate === false) { transition = null; if (pending) pending.animate = false; } invalidate(); },
    resetCamera() { camera = freshCamera(); invalidate(); },
    dispose() { if (disposed) return; disposed = true; if (raf !== null) cancelAnimationFrame(raf); resize.disconnect(); listeners.forEach(remove => remove()); if (!lost) release(); pending = frame = drawnFrame = null; pointers.clear(); },
  };
}
