// Screen-space reconstruction uses only the displayed liquid sample depths.
// It is a presentation filter, not additional simulated geometry or optics.
export const DEPTH_FRAGMENT = `#version 300 es
precision highp float;
uniform mat4 u_projection;
uniform float u_radius;
in vec2 v_uv;
in vec3 v_color;
in vec3 v_center;
flat in int v_pass;
out vec4 outputColor;
void main(){
  float r2=dot(v_uv,v_uv);if(r2>1.)discard;
  vec3 point=v_center+vec3(v_uv,sqrt(max(0.,1.-r2)))*u_radius;
  vec4 clip=u_projection*vec4(point,1.);gl_FragDepth=clip.z/clip.w*.5+.5;
  outputColor=vec4(-point.z,v_color);
}`;

const FULLSCREEN_VERTEX = `#version 300 es
precision highp float;
out vec2 v_uv;
void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));v_uv=p;gl_Position=vec4(p*2.-1.,0.,1.);}`;

const SMOOTH_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D u_depth;
uniform vec2 u_texel;
uniform vec2 u_direction;
uniform float u_radius;
uniform float u_projectionY;
uniform bool u_fillHoles;
uniform bool u_prefilter;
in vec2 v_uv;
out vec4 outputColor;
void main(){
  vec4 center=texture(u_depth,v_uv);float reference=center.r;
  if(reference<=0.&&!u_fillHoles){outputColor=vec4(0.);return;}
  if(reference<=0.){
    // Fill only an interior gap, never grow an exterior silhouette from a
    // one-sided sample. The latter made a four-pixel false rim around drops.
    vec4 left=vec4(0.),right=vec4(0.);float leftDistance=0.,rightDistance=0.;
    for(int i=1;i<=4;i++){
      if(left.r<=0.){left=texture(u_depth,v_uv-u_direction*u_texel*float(i));leftDistance=float(i);}
      if(right.r<=0.){right=texture(u_depth,v_uv+u_direction*u_texel*float(i));rightDistance=float(i);}
    }
    if(left.r<=0.||right.r<=0.||abs(left.r-right.r)>u_radius*2.){outputColor=vec4(0.);return;}
    center=mix(left,right,leftDistance/(leftDistance+rightDistance));reference=center.r;
  }
  if(reference<=0.){outputColor=vec4(0.);return;}
  // First remove the texel-grid frequencies with a contiguous low-pass.
  // The wider passes can then smooth splats without preserving stride-four
  // comb patterns. Keep their broad physical footprint for close-up views.
  float pixelRadius=u_radius*u_projectionY/(2.*reference*u_texel.y);
  float spacing=u_prefilter?1.:clamp(pixelRadius*.65,1.,4.);
  float total=0.,weightSum=0.;
  for(int i=-5;i<=5;i++){
    float offset=float(i);vec4 neighbor=texture(u_depth,v_uv+u_direction*u_texel*offset*spacing);
    if(neighbor.r<=0.)continue;
    float difference=(neighbor.r-reference)/max(u_radius*2.,1e-8);
    float weight=exp(-offset*offset/12.-difference*difference*2.);
    total+=neighbor.r*weight;weightSum+=weight;
  }
  outputColor=vec4(total/max(weightSum,1e-8),center.gba);
}`;

const COMPOSITE_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D u_depth;
uniform vec2 u_texel;
uniform mat4 u_projection;
uniform int u_material;
uniform float u_radius;
in vec2 v_uv;
out vec4 outputColor;
vec3 point(vec2 uv,float depth){return vec3((uv*2.-1.)*depth/vec2(u_projection[0][0],u_projection[1][1]),-depth);}
vec4 filteredSurface(vec2 uv,float reference){
  // Upsampling nearest depths made the reconstructed normals jump on the
  // target's pixel grid. Interpolate valid, nearby layers only: ordinary
  // linear filtering mixes zero background into false foreground depths.
  vec2 pixel=uv/u_texel-.5,part=fract(pixel);ivec2 base=ivec2(floor(pixel));
  ivec2 maximum=textureSize(u_depth,0)-1;vec4 total=vec4(0.);float weightSum=0.;
  for(int y=0;y<2;y++)for(int x=0;x<2;x++){
    vec4 sampleValue=texelFetch(u_depth,clamp(base+ivec2(x,y),ivec2(0),maximum),0);
    float value=sampleValue.r;
    if(value<=0.)continue;
    float weight=(x==0?1.-part.x:part.x)*(y==0?1.-part.y:part.y);
    // Smoothly suppress separate layers without extending the old 2r cutoff.
    float layer=abs(value-reference)/max(u_radius*2.,1e-8);
    weight*=1.-smoothstep(.75,1.,layer);
    total+=sampleValue*weight;weightSum+=weight;
  }
  return weightSum>0.?total/weightSum:vec4(0.);
}
void main(){
  vec4 sampleValue=texture(u_depth,v_uv);float depth=sampleValue.r;if(depth<=0.)discard;
  // Interpolate field color on the same visible layer as the surface depth.
  sampleValue=filteredSurface(v_uv,depth);depth=sampleValue.r;
  vec2 stepSize=u_texel*clamp(u_radius*u_projection[1][1]/(depth*u_texel.y)*.3,1.,8.);
  float dl=filteredSurface(v_uv-vec2(stepSize.x,0.),depth).r;
  float dr=filteredSurface(v_uv+vec2(stepSize.x,0.),depth).r;
  float dd=filteredSurface(v_uv-vec2(0.,stepSize.y),depth).r;
  float du=filteredSurface(v_uv+vec2(0.,stepSize.y),depth).r;
  vec3 p=point(v_uv,depth);
  // At a silhouette use the remaining one-sided tangent. Replacing a missing
  // neighbor with the center depth invents a front-facing, specular rim.
  vec3 left=dl>0.?p-point(v_uv-vec2(stepSize.x,0.),dl):vec3(0.);
  vec3 right=dr>0.?point(v_uv+vec2(stepSize.x,0.),dr)-p:vec3(0.);
  vec3 down=dd>0.?p-point(v_uv-vec2(0.,stepSize.y),dd):vec3(0.);
  vec3 up=du>0.?point(v_uv+vec2(0.,stepSize.y),du)-p:vec3(0.);
  vec3 dx=dl>0.||dr>0.?left+right:vec3(1.,0.,0.);
  vec3 dy=dd>0.||du>0.?down+up:vec3(0.,1.,0.);
  vec3 normal=normalize(cross(dx,dy));
  if(normal.z<0.)normal=-normal;
  vec3 view=normalize(-p),light=normalize(vec3(-.55,.9,1.));
  float diffuse=.48+.52*max(dot(normal,light),0.);
  // Filter highlights when the reconstructed normal varies inside a pixel.
  // This is display antialiasing, not additional surface-tension physics.
  vec3 normalDx=dFdx(normal),normalDy=dFdy(normal);
  float variance=.5*(dot(normalDx,normalDx)+dot(normalDy,normalDy));
  float exponent=u_material==1?24.:48.;
  float filteredExponent=exponent/(1.+exponent*variance);
  float specular=pow(max(dot(normal,normalize(light+view)),0.),filteredExponent)
    *(filteredExponent+2.)/(exponent+2.);
  float fresnel=.035+.965*pow(1.-max(dot(normal,view),0.),5.);
  vec3 base=u_material==1?vec3(.85,.89,.86):(u_material==2?vec3(.045,.24,.36):sampleValue.gba);
  vec3 reflection=mix(vec3(.07,.15,.23),vec3(.78,.89,.94),clamp(normal.y*.5+.5,0.,1.));
  vec3 color=base*diffuse+vec3(.85,.94,1.)*specular*(u_material==1?.28:.55);
  color=mix(color,reflection,fresnel*(u_material==1?.28:.8));
  outputColor=vec4(color,1.);
  vec4 clip=u_projection*vec4(p,1.);gl_FragDepth=clip.z/clip.w*.5+.5;
}`;

export function createSurfacePass(gl, compile) {
  if (!gl.getExtension('EXT_color_buffer_float')) return null;
  let width = 0, height = 0, targets = [], depthBuffer = null, disposed = false;
  let smooth = null, composite = null, vao = null;
  let linearSampler = null, nearestSampler = null;
  function freeTargets() {
    for (const target of targets) { gl.deleteFramebuffer(target.framebuffer); gl.deleteTexture(target.texture); }
    targets = []; if (depthBuffer) gl.deleteRenderbuffer(depthBuffer); depthBuffer = null;
  }
  const uniforms = (program, names) => Object.fromEntries(names.map(name => [name, gl.getUniformLocation(program, 'u_' + name)]));
  let smoothUniforms, compositeUniforms;
  try {
    smooth = compile(gl, FULLSCREEN_VERTEX, SMOOTH_FRAGMENT); composite = compile(gl, FULLSCREEN_VERTEX, COMPOSITE_FRAGMENT);
    vao = gl.createVertexArray();
    linearSampler = gl.createSampler(); nearestSampler = gl.createSampler();
    // Never linearly blend cleared background depth (zero) into a valid
    // surface. It creates false foreground layers along every splat edge.
    // The bilateral passes themselves perform the depth-aware smoothing.
    for (const [sampler, filter] of [[linearSampler, gl.NEAREST], [nearestSampler, gl.NEAREST]]) {
      gl.samplerParameteri(sampler, gl.TEXTURE_MIN_FILTER, filter); gl.samplerParameteri(sampler, gl.TEXTURE_MAG_FILTER, filter);
      gl.samplerParameteri(sampler, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.samplerParameteri(sampler, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    smoothUniforms = uniforms(smooth, ['depth', 'texel', 'direction', 'radius', 'projectionY', 'fillHoles', 'prefilter']);
    compositeUniforms = uniforms(composite, ['depth', 'texel', 'projection', 'material', 'radius']);
  } catch (error) { if (smooth) gl.deleteProgram(smooth); if (composite) gl.deleteProgram(composite); if (vao) gl.deleteVertexArray(vao); if (linearSampler) gl.deleteSampler(linearSampler); if (nearestSampler) gl.deleteSampler(nearestSampler); throw error; }
  function resize(canvasWidth, canvasHeight) {
    // At most 1,024 pixels along the longest axis; three RGBA32F targets
    // and one depth attachment use at most 52 MiB. Full float precision
    // avoids half-float depth quantization becoming noisy reconstructed normals.
    const scale = Math.min(0.85, 1024 / Math.max(canvasWidth, canvasHeight));
    const nextWidth = Math.max(1, Math.round(canvasWidth * scale)), nextHeight = Math.max(1, Math.round(canvasHeight * scale));
    if (width === nextWidth && height === nextHeight) return;
    freeTargets(); width = nextWidth; height = nextHeight;
    try {
      depthBuffer = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, depthBuffer);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
      for (let i = 0; i < 3; i++) {
        const texture = gl.createTexture(), framebuffer = gl.createFramebuffer(); targets.push({ texture, framebuffer });
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, null);
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
        if (i === 0) gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthBuffer);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('Floating-point surface framebuffer is unavailable');
      }
    } catch (error) { freeTargets(); width = height = 0; throw error; }
    finally { gl.bindFramebuffer(gl.FRAMEBUFFER, null); }
  }
  return {
    render({ canvasWidth, canvasHeight, projection, radius, material, drawDepth }) {
      if (disposed) return;
      resize(canvasWidth, canvasHeight);
      gl.bindFramebuffer(gl.FRAMEBUFFER, targets[0].framebuffer); gl.viewport(0, 0, width, height);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
      drawDepth();
      gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(vao); gl.useProgram(smooth); gl.activeTexture(gl.TEXTURE0);
      gl.bindSampler(0, linearSampler);
      gl.uniform1i(smoothUniforms.depth, 0); gl.uniform2f(smoothUniforms.texel, 1 / width, 1 / height); gl.uniform1f(smoothUniforms.radius, radius);
      gl.uniform1f(smoothUniforms.projectionY, projection[5]);
      // One contiguous prefilter pair removes the pixel-grid comb, followed
      // by the original three wide pairs: 88 neighbor taps plus eight center
      // reads per covered pixel (hole searches only run on background).
      for (let pass = 0; pass < 8; pass++) {
        const source = pass === 0 ? 0 : (pass % 2 ? 1 : 2), destination = pass % 2 ? 2 : 1;
        gl.bindFramebuffer(gl.FRAMEBUFFER, targets[destination].framebuffer); gl.bindTexture(gl.TEXTURE_2D, targets[source].texture);
        gl.uniform1i(smoothUniforms.fillHoles, pass < 2);
        gl.uniform1i(smoothUniforms.prefilter, pass < 2);
        gl.uniform2f(smoothUniforms.direction, pass % 2 === 0 ? 1 : 0, pass % 2 === 1 ? 1 : 0); gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvasWidth, canvasHeight); gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
      gl.useProgram(composite); gl.bindTexture(gl.TEXTURE_2D, targets[2].texture);
      gl.bindSampler(0, nearestSampler);
      gl.uniform1i(compositeUniforms.depth, 0); gl.uniform2f(compositeUniforms.texel, 1 / width, 1 / height);
      gl.uniformMatrix4fv(compositeUniforms.projection, false, projection); gl.uniform1i(compositeUniforms.material, { field: 0, milk: 1, water: 2 }[material] ?? 0);
      gl.uniform1f(compositeUniforms.radius, radius);
      gl.drawArrays(gl.TRIANGLES, 0, 3); gl.bindVertexArray(null); gl.bindSampler(0, null);
    },
    dispose() { if (disposed) return; disposed = true; freeTargets(); gl.deleteProgram(smooth); gl.deleteProgram(composite); gl.deleteVertexArray(vao); gl.deleteSampler(linearSampler); gl.deleteSampler(nearestSampler); },
  };
}
