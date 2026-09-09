import { createCamera, cameraMatrices, clamp } from '../lab/math.mjs';
import { packPresentation, colorRange, scales, STRIDE } from './paper-model.mjs';

const VERTEX = `#version 300 es
precision highp float;
layout(location=0) in vec3 aOldStart;
layout(location=1) in vec3 aOldEnd;
layout(location=2) in vec3 aStart;
layout(location=3) in vec3 aEnd;
layout(location=4) in vec3 aOldA;
layout(location=5) in vec3 aOldB;
layout(location=6) in vec3 aA;
layout(location=7) in vec3 aB;
layout(location=8) in vec3 aMeta;
uniform mat4 uMatrix;
uniform vec3 uScale;
uniform vec2 uResolution;
uniform vec2 uRange;
uniform float uWidth;
uniform int uField;
uniform float uAlpha;
uniform bool uHeads;
out vec2 vUv;
out float vMagnitude;
out float vAge;
const vec2 corners[6]=vec2[6](vec2(0.,-1.),vec2(0.,1.),vec2(1.,-1.),vec2(1.,-1.),vec2(0.,1.),vec2(1.,1.));
void main(){
 vec2 corner=corners[gl_VertexID];vUv=vec2(corner.x*2.-1.,corner.y);
 vAge=mix(aMeta.y,aMeta.z,corner.x);
 vec4 a=uMatrix*vec4((mix(aOldStart,aStart,uAlpha)*uScale).xzy,1.);
 vec4 b=uMatrix*vec4((mix(aOldEnd,aEnd,uAlpha)*uScale).xzy,1.);
 if(a.w<=0.||b.w<=0.||(aMeta.x<.5&&uAlpha<.99999)){gl_Position=vec4(2.,2.,2.,1.);vMagnitude=0.;return;}
 vec2 delta=(b.xy/b.w-a.xy/a.w)*uResolution;
 float span=length(delta);vec2 normal=span>1e-6?vec2(-delta.y,delta.x)/span:vec2(0.,1.);
 vec4 p=mix(a,b,corner.x);
 float taper=uHeads?1.:mix(.35,1.,vAge);
 p.xy+=(uHeads?vUv:normal*corner.y)*uWidth*taper*2./uResolution*p.w;
 gl_Position=p;
 vec3 values=mix(mix(aOldA,aA,uAlpha),mix(aOldB,aB,uAlpha),corner.x);
 float value=uField==0?values.x:uField==1?values.y:values.z;
 vMagnitude=clamp((value-uRange.x)/max(uRange.y-uRange.x,1e-20),0.,1.);
}`;
const FRAGMENT = `#version 300 es
precision highp float;
in vec2 vUv;in float vMagnitude;in float vAge;
uniform float uOpacity;uniform bool uGuide;uniform bool uHeads;
out vec4 color;
void main(){
 float radius=uHeads?length(vUv):abs(vUv.y);
 float aa=max(fwidth(radius),.03);
 float edge=1.-smoothstep(1.-aa*1.5,1.,radius);
 vec3 tint=vMagnitude<.5?mix(vec3(.07,.39,.64),vec3(.65,.87,.88),vMagnitude*2.):mix(vec3(.65,.87,.88),vec3(1.,.47,.19),(vMagnitude-.5)*2.);
 if(uGuide)tint=vec3(.11,.23,.32);
 if(uHeads)tint=mix(tint,vec3(.95,.99,1.),.68*(1.-smoothstep(0.,.75,radius)));
 float alpha=edge*uOpacity*(uHeads||uGuide?1.:mix(.06,1.,vAge*vAge));
 if(alpha<.002)discard;
 color=vec4(tint*alpha,alpha);
}`;

function guideSegments() {
 const result=new Float32Array(12*STRIDE);let line=0;
 for(let axis=0;axis<3;axis++)for(const a of [-3.5,3.5])for(const b of [-3.5,3.5]){
  const extents=[3.5,3.5,5.2],start=extents.map(v=>-v),end=[...start];
  start[(axis+1)%3]=end[(axis+1)%3]=Math.sign(a)*extents[(axis+1)%3];start[(axis+2)%3]=end[(axis+2)%3]=Math.sign(b)*extents[(axis+2)%3];end[axis]=extents[axis];
  const at=line++*STRIDE;
  result.set(start,at);result.set(end,at+3);result.set(start,at+6);result.set(end,at+9);
  result[at+24]=result[at+25]=result[at+26]=1;
 }
 return result;
}

export function createRenderer(canvas, { onStatus = () => {}, onError = () => {}, onPresented = () => {} } = {}) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true, depth: true, powerPreference: 'high-performance' });
  if (!gl) throw new Error('WebGL2 is required for the material-path view.');
  let program, vao, buffer, headBuffer, guides, uniforms, frame = null, pending = null, count = 0, headCount = 0;
  let raf = null, fence = null, drawnFrame = null, disposed = false, lost = false, failed = false, dirty = true;
  let view = 'core', field = 'axial', transition = null;
  const freshCamera = () => { const c = createCamera({ min: [-3.5, -5.2, -3.5], max: [3.5, 5.2, 3.5] }); c.distance = c.span * .98; c.yaw = -.7; c.pitch = .16; return c; };
  let camera = freshCamera();
  const pointers = new Map(), listeners = [];
  function listen(target, event, fn, options) { target.addEventListener(event, fn, options); listeners.push(() => target.removeEventListener(event, fn, options)); }
  function shader(type, source) {
    const shader = gl.createShader(type); if (!shader) throw new Error('Cannot allocate shader.');
    gl.shaderSource(shader, source); gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) { const error = gl.getShaderInfoLog(shader); gl.deleteShader(shader); throw new Error('Material-path shader: ' + error); }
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
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('Material-path pipeline: ' + gl.getProgramInfoLog(program));
      vao = gl.createVertexArray(); buffer = gl.createBuffer(); headBuffer = gl.createBuffer(); guides = gl.createBuffer();
      if (!vao || !buffer || !headBuffer || !guides) throw new Error('Cannot allocate geometry buffers.');
      gl.bindBuffer(gl.ARRAY_BUFFER, guides); gl.bufferData(gl.ARRAY_BUFFER, guideSegments(), gl.STATIC_DRAW);
      uniforms = Object.fromEntries(['Matrix', 'Scale', 'Resolution', 'Width', 'Field', 'Range', 'Opacity', 'Guide', 'Alpha', 'Heads'].map(name => [name, gl.getUniformLocation(program, 'u' + name)]));
    } catch (error) { release(); throw error; }
    finally { if (vs) gl.deleteShader(vs); if (fs) gl.deleteShader(fs); }
  }
  const wake = () => { if (raf === null && !disposed && !lost && !failed && !document.hidden) raf = requestAnimationFrame(render); };
  const invalidate = () => { dirty = true; wake(); };
  function attributes(source) {
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, source);
    for (const [location, size, offset] of Array.from({ length: 9 }, (_, i) => [i, 3, i * 12])) {
      gl.enableVertexAttribArray(location); gl.vertexAttribPointer(location, size, gl.FLOAT, false, STRIDE * 4, offset); gl.vertexAttribDivisor(location, 1);
    }
  }
  function render(now) {
    raf = null;
    if (disposed || lost || failed || document.hidden) return;
    try {
      if (fence) {
        const status = gl.clientWaitSync(fence, 0, 0);
        if (status === gl.WAIT_FAILED) throw new Error('Material-path GPU fence failed. Reload to recover.');
        if (status === gl.TIMEOUT_EXPIRED) { wake(); return; }
        gl.deleteSync(fence); fence = null;
        if (drawnFrame) {
          // A target is complete only when its endpoint has actually finished
          // drawing. Wall-clock expiry alone cannot retire a slow-GPU blend.
          if (transition && drawnFrame.s === frame.s && drawnFrame.presentationEpoch === frame.presentationEpoch && drawnFrame.interpolation_alpha === 1) transition = null;
          onPresented(drawnFrame); drawnFrame = null;
        }
      }
      if (pending && (!transition || !pending.animate || pending.presentationEpoch !== frame.presentationEpoch)) {
        const previous = frame; frame = pending; pending = null; const data = packPresentation(previous, frame);
        count = data.segments.length / STRIDE; headCount = data.heads.length / STRIDE;
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, data.segments, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, headBuffer); gl.bufferData(gl.ARRAY_BUFFER, data.heads, gl.DYNAMIC_DRAW);
        transition = data.interpolate ? { lastTime: now, progress: 0, duration: clamp(frame.presentationMs ?? 140, 80, 350), from: previous.s, to: frame.s } : null;
        dirty = true;
      }
      let alpha = 1;
      if (transition) {
        const elapsed = transition.lastTime === null ? 0 : Math.max(0, now - transition.lastTime);
        transition.lastTime = now;
        // This is only the display clock: interpolate matching physical
        // samples, never extrapolate or modify CUDA's requested model time.
        // Slow GPUs still present an intermediate state before the endpoint;
        // fast GPUs retain their normal RAF-paced fractional progression.
        transition.progress = Math.min(1, transition.progress + Math.min(.5, elapsed / transition.duration));
        alpha = transition.progress;
      }
      if ((!dirty && alpha >= 1) || !frame) return;
      const presentationS = transition ? transition.from + (transition.to - transition.from) * alpha : frame.s;
      const presentationScales = scales(presentationS, frame.h, frame.Lambda);
      dirty = false;
      // Fixed bounded resolution: shader warm-up must not permanently degrade
      // one-pixel curves. The fence already bounds slow-GPU queue growth.
      const rect = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 1.5);
      const width = Math.max(1, Math.round(rect.width * dpr)), height = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      gl.viewport(0, 0, width, height); gl.clearColor(.025, .046, .071, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(program); gl.uniformMatrix4fv(uniforms.Matrix, false, cameraMatrices(camera, width / height).viewProjection);
      gl.uniform2f(uniforms.Resolution, width, height); gl.uniform1i(uniforms.Field, field === 'axial' ? 0 : field === 'speed' ? 1 : 2);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.disable(gl.DEPTH_TEST); gl.depthMask(false);
      attributes(guides); gl.uniform3f(uniforms.Scale, 1, 1, 1); gl.uniform2f(uniforms.Range, -1, 1); gl.uniform1i(uniforms.Guide, 1); gl.uniform1f(uniforms.Alpha, 1); gl.uniform1i(uniforms.Heads, 0);
      gl.uniform1f(uniforms.Width, .7 * dpr); gl.uniform1f(uniforms.Opacity, .75); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, 12);
      attributes(buffer); const radialZoom = view === 'core' ? 1 / (presentationScales.radial * Math.sqrt(frame.Lambda)) : 1, axialZoom = view === 'core' ? 1 / presentationScales.axial : 1;
      gl.uniform3f(uniforms.Scale, radialZoom, radialZoom, axialZoom); gl.uniform1i(uniforms.Guide, 0); gl.uniform1f(uniforms.Alpha, alpha);
      const range = colorRange(frame, field); gl.uniform2f(uniforms.Range, range.min, range.max);
      gl.uniform1f(uniforms.Width, 3.8 * dpr); gl.uniform1f(uniforms.Opacity, .003); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      // Keep the field palette legible where many projected curves overlap.
      // Only the faint halo is additive; the main curve is depth-occluded and
      // uses premultiplied-alpha compositing instead of whitening by addition.
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
      gl.uniform1f(uniforms.Width, 1.1 * dpr); gl.uniform1f(uniforms.Opacity, .47); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, count);
      if (headCount) {
        attributes(headBuffer); gl.uniform1i(uniforms.Heads, 1); gl.uniform1f(uniforms.Width, 3.6 * dpr); gl.uniform1f(uniforms.Opacity, 1);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, headCount);
      }
      gl.depthMask(true); gl.disable(gl.BLEND);
      fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); if (!fence) throw new Error('Cannot fence material-path rendering.');
      drawnFrame = { ...frame, presentation_s: presentationS, interpolation_alpha: alpha }; gl.flush(); wake();
      if (alpha < 1) dirty = true;
      onStatus(`WebGL2 · ${headCount.toLocaleString()} material heads · ${count.toLocaleString()} trail segments · ${alpha < 1 ? 'interpolated display' : 'CUDA sample'}`);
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
  listen(document, 'visibilitychange', () => { pointers.clear(); if (transition) transition.lastTime = null; if (document.hidden && raf !== null) { cancelAnimationFrame(raf); raf = null; } else invalidate(); });
  listen(canvas, 'webglcontextlost', event => { event.preventDefault(); lost = true; fence = null; drawnFrame = transition = null; if (raf !== null) cancelAnimationFrame(raf); raf = null; onStatus('Graphics context lost · waiting for restoration'); });
  listen(canvas, 'webglcontextrestored', () => { if (disposed) return; try { lost = false; failed = false; create(); pending ??= frame; invalidate(); } catch (error) { failed = true; onError(error); } });
  return {
    pushFrame(value) { if (!disposed && !failed) { pending = value; wake(); } },
    configure(options) { if (options.view) view = options.view; if (options.field) field = options.field; if (options.animate === false) { transition = null; if (pending) pending.animate = false; } invalidate(); },
    resetCamera() { camera = freshCamera(); invalidate(); },
    dispose() { if (disposed) return; disposed = true; if (raf !== null) cancelAnimationFrame(raf); resize.disconnect(); listeners.forEach(remove => remove()); if (!lost) release(); pending = frame = drawnFrame = null; pointers.clear(); },
  };
}
