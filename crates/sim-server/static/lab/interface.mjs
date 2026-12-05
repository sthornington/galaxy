// The signed distance lives at the centers of the solver's MAC cells.
const VERTEX = `#version 300 es
out vec2 ndc;
void main(){
  ndc=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.;
  gl_Position=vec4(ndc,0.,1.);
}`;
const FRAGMENT = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D oldField, newField;
uniform vec3 lower, extent, eye;
uniform mat4 view, projection;
uniform float blend, cell;
uniform bool milk;
in vec2 ndc;
out vec4 color;
float distanceAt(vec3 p){
  vec3 uv=(p-lower)/extent;
  float d=texture(newField,uv).r;
  if(blend<1.) d=mix(texture(oldField,uv).r,d,blend);
  return (d*255.-128.)*(cell/16.);
}
vec3 normalAt(vec3 p){
  vec3 e=vec3(cell*.65,0.,0.);
  return vec3(distanceAt(p+e.xyy)-distanceAt(p-e.xyy),
              distanceAt(p+e.yxy)-distanceAt(p-e.yxy),
              distanceAt(p+e.yyx)-distanceAt(p-e.yyx));
}
void main(){
  vec3 ray=normalize(transpose(mat3(view))*vec3(ndc.x/projection[0][0],ndc.y/projection[1][1],-1.));
  vec3 upper=lower+extent;
  vec3 safeRay=mix(vec3(1e-8),ray,greaterThan(abs(ray),vec3(1e-8)));
  vec3 t0=(lower-eye)/safeRay,t1=(upper-eye)/safeRay;
  vec3 slabIn=min(t0,t1),slabOut=max(t0,t1);
  float entry=max(max(slabIn.x,slabIn.y),slabIn.z),end=min(min(slabOut.x,slabOut.y),slabOut.z);
  vec3 light=normalize(vec3(-.5,.95,.42));
  float t=max(entry,0.);
  bool hit=false, wall=false, exitWall=false;
  if(t<end){
    float d=distanceAt(eye+ray*t);
    wall=d<=0. && entry>=0.;
    bool inside=d<0. && entry<0.;
    hit=wall;
    // Distances beyond the narrow band are clipped. Short bounded steps
    // around the zero set retain resolved sheets, then bisect the crossing.
    for(int i=0;i<2048;i++){
      if(hit || t>=end)break;
      float nextT=min(end,t+clamp(abs(d)*.72,.22*cell,3.*cell));
      float nextD=distanceAt(eye+ray*nextT);
      if(inside ? nextD>=0. : nextD<=0.){
        float a=t,b=nextT;
        for(int j=0;j<6;j++){float m=.5*(a+b);if((distanceAt(eye+ray*m)>0.)!=inside)a=m;else b=m;}
        t=.5*(a+b);hit=true;
      }else{t=nextT;d=nextD;}
    }
    if(inside && !hit && t>=end){wall=true;exitWall=true;hit=true;t=end;}
  }
  if(!hit){
    float glow=exp(-1.5*dot(ndc-vec2(-.2,.18),ndc-vec2(-.2,.18)));
    vec3 backdrop=mix(vec3(.038,.064,.095),vec3(.14,.215,.26),glow);
    if(ray.y<-.001){
      float floorT=(lower.y-cell-eye.y)/ray.y;
      if(floorT>0.){
        vec2 q=abs((eye+floorT*ray-lower).xz/extent.xz-.5)-.5;
        float shadow=exp(-8.*length(max(q,0.)));
        backdrop*=1.-.52*shadow;
      }
    }
    color=vec4(backdrop,1.);gl_FragDepth=1.;return;
  }
  vec3 p=eye+ray*t, n;
  if(wall){
    if(exitWall)slabIn=-slabOut;
    n=slabIn.x>=slabIn.y && slabIn.x>=slabIn.z?vec3(-sign(ray.x),0,0):
      slabIn.y>=slabIn.z?vec3(0,-sign(ray.y),0):vec3(0,0,-sign(ray.z));
  }else{
    vec3 g=normalAt(p);n=dot(g,g)>1e-16?normalize(g):-ray;
  }
  if(dot(n,ray)>0.)n=-n;
  vec3 v=-ray,r=reflect(ray,n);
  float sky=clamp(n.y*.5+.5,0.,1.);
  float direct=max(0.,dot(n,light));
  // A soft key reflection and narrow rim pick out changes in surface slope.
  vec3 key=normalize(vec3(-.42,.81,.42)),strip=normalize(vec3(.84,.39,-.31));
  float softbox=smoothstep(.78,.99,dot(r,key));
  float rim=smoothstep(.90,.997,dot(r,strip));
  float fresnel=.035+.965*pow(1.-max(dot(n,v),0.),5.);
  float shadow=1.;
  if(!wall && direct>0.){
    float travel=cell*1.5;
    for(int i=0;i<36;i++){
      vec3 q=p+n*cell*.6+light*travel;
      if(any(greaterThan(q,upper))||any(lessThan(q,lower)))break;
      float sd=distanceAt(q);
      if(sd<7.8*cell)shadow=min(shadow,clamp(7.*sd/travel,0.,1.));
      if(shadow<.02)break;
      travel+=clamp(sd,cell*.6,cell*6.);
    }
  }
  vec3 ambient=mix(vec3(.105,.16,.22),vec3(.45,.54,.59),sky);
  vec3 diffuse=(milk?vec3(.97,.933,.844):vec3(.047,.31,.40))*(ambient+vec3(.50,.445,.36)*direct*mix(.18,1.,shadow));
  if(wall) diffuse*=mix(.84,1.,smoothstep(0.,.16,(p.y-lower.y)/extent.y));
  vec3 env=mix(vec3(.10,.17,.22),vec3(.51,.68,.79),clamp(r.y*.5+.5,0.,1.))
          +vec3(1.,.95,.83)*softbox+vec3(.68,.86,1.)*rim;
  vec3 lit=mix(diffuse,env,clamp(fresnel+(milk?.04:.18),0.,1.))
          +vec3(.75,.83,.87)*pow(max(dot(r,light),0.),90.)*.18*shadow;
  color=vec4(pow(clamp(lit,0.,1.),vec3(1./2.2)),1.);
  vec4 clip=projection*view*vec4(p,1.);gl_FragDepth=clip.z/clip.w*.5+.5;
}`;

export function createInterfacePass(gl, compile) {
  const program = compile(gl, VERTEX, FRAGMENT), vao = gl.createVertexArray();
  const maxSize = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
  const locations = Object.fromEntries(['oldField','newField','lower','extent','eye','view','projection','blend','cell','milk']
    .map(name => [name, gl.getUniformLocation(program, name)]));
  const slots = Array.from({ length: 2 }, () => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_3D, tex);
    for (const axis of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, axis, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return { tex, source: null, shape: '' };
  });
  let newest = 0;
  function upload(slot, source) {
    if (slot.source === source) return;
    gl.bindTexture(gl.TEXTURE_3D, slot.tex);
    const shape = source.dims.join('x');
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    if (shape === slot.shape) gl.texSubImage3D(gl.TEXTURE_3D,0,0,0,0,...source.dims,gl.RED,gl.UNSIGNED_BYTE,source.distance);
    else gl.texImage3D(gl.TEXTURE_3D,0,gl.R8,...source.dims,0,gl.RED,gl.UNSIGNED_BYTE,source.distance);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    slot.source = source; slot.shape = shape;
  }
  return {
    supports(field) { return field && field.dims.every(n => n <= maxSize && n <= 256); },
    draw(current, previous, alpha, bounds, matrices, material) {
      gl.activeTexture(gl.TEXTURE0);
      if (slots[newest].source !== current) { newest = 1 - newest; upload(slots[newest], current); }
      const older = 1 - newest;
      if (previous && alpha < 1) upload(slots[older],previous);
      gl.bindTexture(gl.TEXTURE_3D, previous && alpha < 1 ? slots[older].tex : slots[newest].tex);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D,slots[newest].tex);
      gl.useProgram(program); gl.bindVertexArray(vao);
      const u = locations;
      gl.uniform1i(u.oldField,0); gl.uniform1i(u.newField,1);
      gl.uniform3fv(u.lower,bounds.min); gl.uniform3fv(u.extent,bounds.size); gl.uniform3fv(u.eye,matrices.eye);
      gl.uniformMatrix4fv(u.view,false,matrices.view); gl.uniformMatrix4fv(u.projection,false,matrices.projection);
      gl.uniform1f(u.blend,previous ? alpha : 1); gl.uniform1f(u.cell,bounds.size[0]/current.dims[0]);
      gl.uniform1i(u.milk,material === 'milk'); gl.drawArrays(gl.TRIANGLES,0,3); gl.activeTexture(gl.TEXTURE0);
    },
    dispose() { for (const slot of slots) gl.deleteTexture(slot.tex); gl.deleteVertexArray(vao); gl.deleteProgram(program); },
  };
}
