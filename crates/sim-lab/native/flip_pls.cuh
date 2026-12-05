// Two-sign particle-level-set characteristic correction. Material particle
// positions are negative tracers; their masses, velocities and affine state
// are NEVER modified here. Positive tracers are massless geometric float4s.
constexpr unsigned PLS_MAX_POSITIVE=4000000;
enum PlsCounter {PLS_NEGATIVE_ESCAPED,PLS_POSITIVE_ESCAPED,PLS_CHANGED_NODES,
    PLS_RESEEDED,PLS_NEGATIVE_UNDERCOVERED,PLS_POSITIVE_RETIRED,
    PLS_POSITIVE_CULLED,PLS_POSITIVE_UNCOVERED_SLOTS,PLS_COUNTER_COUNT};
struct PlsFields {
    float *minus,*plus;
    unsigned char *negative_escaped,*positive_escaped,*changed;
    unsigned *positive_slots,*count;
    unsigned long long* counters;
    unsigned* positive_owner=nullptr;
};
struct PlsTrial {
    unsigned long long counts[PLS_COUNTER_COUNT]{};
    unsigned positive_count=0;
    double volume_change=0,area_change=0;
    double before_volume[2]{},after_volume[2]{},before_area[2]{},after_area[2]{};
    unsigned passes=0;
    float volume_offset_m=0;
};
__device__ double pls_phi_at(V position,Params p,const float* phi){
    double q[3]={double(position.x)/p.h-.5,double(position.y)/p.h-.5,double(position.z)/p.h-.5};
    if(!isfinite(q[0])||!isfinite(q[1])||!isfinite(q[2])||q[0]<-2||q[1]<-2||q[2]<-2||
       q[0]>p.nx+1||q[1]>p.ny+1||q[2]>p.nz+1)return NAN;
    int base[3]={int(floor(q[0])),int(floor(q[1])),int(floor(q[2]))};
    double t[3]={q[0]-base[0],q[1]-base[1],q[2]-base[2]},value=0;
    // Reflection is separable. Compute the six addresses once per tracer.
    const int xs[2]={capillary_reflect(base[0],p.nx),capillary_reflect(base[0]+1,p.nx)};
    const int ys[2]={capillary_reflect(base[1],p.ny),capillary_reflect(base[1]+1,p.ny)};
    const int zs[2]={capillary_reflect(base[2],p.nz),capillary_reflect(base[2]+1,p.nz)};
    for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++){
        double weight=(dx?t[0]:1-t[0])*(dy?t[1]:1-t[1])*(dz?t[2]:1-t[2]);
        if(weight==0)continue;
        value+=weight*phi[cell(xs[dx],ys[dy],zs[dz],p)];
    }
    return value;
}
__device__ float pls_radius(double signed_phi,Params p){
    if(!isfinite(signed_phi))return NAN;
    return float(fmin(.5*double(p.h),fmax(.1*double(p.h),signed_phi)));
}
__device__ bool pls_valid_radius(float radius,Params p){
    return isfinite(radius)&&radius>=float(.1*double(p.h))&&radius<=float(.5*double(p.h));
}
__device__ void pls_atomic_min(float* address,float value){
    unsigned* bits=reinterpret_cast<unsigned*>(address);unsigned old=*bits;
    while(value<__uint_as_float(old)){unsigned assumed=old;old=atomicCAS(bits,assumed,__float_as_uint(value));if(old==assumed)break;}
}
__device__ void pls_atomic_max(float* address,float value){
    unsigned* bits=reinterpret_cast<unsigned*>(address);unsigned old=*bits;
    while(value>__uint_as_float(old)){unsigned assumed=old;old=atomicCAS(bits,assumed,__float_as_uint(value));if(old==assumed)break;}
}
__device__ bool pls_correct_particle(V position,float radius,int sign,Params p,PlsFields s){
    double q[3]={double(position.x)/p.h-.5,double(position.y)/p.h-.5,double(position.z)/p.h-.5};
    if((sign!=-1&&sign!=1)||!isfinite(q[0])||!isfinite(q[1])||!isfinite(q[2])||!pls_valid_radius(radius,p)||
       q[0]<-1||q[1]<-1||q[2]<-1||q[0]>p.nx||q[1]>p.ny||q[2]>p.nz)return false;
    int base[3]={int(floor(q[0])),int(floor(q[1])),int(floor(q[2]))};
    for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++){
        int x=base[0]+dx,y=base[1]+dy,z=base[2]+dz;
        double a=(x+.5)*p.h-position.x,b=(y+.5)*p.h-position.y,c=(z+.5)*p.h-position.z;
        float value=float(sign*(double(radius)-sqrt(a*a+b*b+c*c)));
        if(!isfinite(value))return false;
        // Distances use the original ghost node; folding the local correction
        // gives the same even scalar wall extension as the persistent phi.
        unsigned i=cell(capillary_reflect(x,p.nx),capillary_reflect(y,p.ny),capillary_reflect(z,p.nz),p);
        if(sign<0)pls_atomic_min(s.minus+i,value);else pls_atomic_max(s.plus+i,value);
    }
    return true;
}
// A trilinear value is a convex combination. When every possible corner in
// this material cell is below -h, no negative tracer escapes and its radius
// saturates at h/2. Rebuild this classification for each immutable phi epoch.
__global__ void classify_pls_interior(Params p,const float* phi,unsigned char* interior){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    interior[i]=0;if(!(phi[i]<-p.h))return;
    int x,y,z;cell_coords(i,p,x,y,z);
    for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
        float v=phi[cell(capillary_reflect(x+dx,p.nx),capillary_reflect(y+dy,p.ny),capillary_reflect(z+dz,p.nz),p)];
        if(!(v<-p.h)||!isfinite(v))return;
    }
    interior[i]=1;
}
__device__ bool pls_inside_bulk(V position,Params p,const unsigned char* interior){
    if(!interior)return false;
    int x=__float2int_rd(position.x/p.h),y=__float2int_rd(position.y/p.h),z=__float2int_rd(position.z/p.h);
    return cell_inside(x,y,z,p)&&interior[cell(x,y,z,p)];
}
__global__ void pls_negative_correct(Params p,Fields f,PlsFields s,const Particle* particles,const float* radii,const float* phi,const unsigned char* interior=nullptr){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.np)return;
    float radius=radii[i];
    if(pls_inside_bulk(particles[i].x,p,interior)&&pls_valid_radius(radius,p))return;
    double value=pls_phi_at(particles[i].x,p,phi);
    if(!isfinite(value)||!pls_valid_radius(radius,p)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    if(value<=radius)return; // negative tracer escapes only into phi>r
    if(!s.negative_escaped[i]){s.negative_escaped[i]=1;atomicAdd(s.counters+PLS_NEGATIVE_ESCAPED,1ull);}
    if(!pls_correct_particle(particles[i].x,radius,-1,p,s))atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);
}
__global__ void pls_positive_correct(Params p,Fields f,PlsFields s,const float4* particles,unsigned count,const float* phi){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;float4 a=particles[i];if(a.w==0)return;
    V position{a.x,a.y,a.z};double value=pls_phi_at(position,p,phi);
    if(!isfinite(value)||!pls_valid_radius(a.w,p)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    if(value>=-a.w)return;
    if(!s.positive_escaped[i]){s.positive_escaped[i]=1;atomicAdd(s.counters+PLS_POSITIVE_ESCAPED,1ull);}
    if(!pls_correct_particle(position,a.w,1,p,s))atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);
}
__global__ void pls_merge(Params p,Fields f,PlsFields s,float* phi){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    float negative=s.minus[i],positive=s.plus[i];
    if(!isfinite(negative)||!isfinite(positive)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    float result=fabsf(positive)<=fabsf(negative)?positive:negative; // fixed positive tie
    if(__float_as_uint(result)!=__float_as_uint(phi[i])&&!s.changed[i]){
        s.changed[i]=1;atomicAdd(s.counters+PLS_CHANGED_NODES,1ull);
    }
    phi[i]=result;
}
__global__ void pls_negative_radius(Params p,Fields f,const Particle* particles,const float* phi,float* radii,const unsigned char* interior=nullptr){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.np)return;
    if(pls_inside_bulk(particles[i].x,p,interior)){radii[i]=.5f*p.h;return;}
    double value=pls_phi_at(particles[i].x,p,phi);
    if(!isfinite(value)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}radii[i]=pls_radius(-value,p);
}
// Internal trial signal. The host retries from the accepted tracers with an
// extended velocity band before publishing any scientific flags or counters.
constexpr unsigned PLS_NEEDS_VELOCITY=1u<<29;
__global__ void pls_advect_positive(Params p,Fields f,PlsFields s,const float* phi,const float4* input,float4* output,unsigned count,float dt,bool retry_missing=false){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;float4 a=input[i];V position{a.x,a.y,a.z};
    output[i]=a;double value=pls_phi_at(position,p,phi);
    if(!isfinite(value)||!pls_valid_radius(a.w,p)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    // Only nonescaped tracers far on their OWN side can be retired. Their
    // characteristic information no longer describes the nearby interface.
    if(value>3*double(p.h)){output[i].w=0;atomicAdd(s.counters+PLS_POSITIVE_RETIRED,1ull);return;}
    bool okay=true,missing=false;V first=levelset_velocity(position,p,f,okay,&missing);
    if(!okay&&missing&&retry_missing){atomicOr(f.flags,PLS_NEEDS_VELOCITY);return;}
    V middle=position+first*(.5f*dt),adv=levelset_velocity(middle,p,f,okay,&missing);
    if(!okay&&missing&&retry_missing){atomicOr(f.flags,PLS_NEEDS_VELOCITY);return;}
    unsigned collisions=0,bits=0;V dummy=adv;
    V moved=collide(position,position+adv*dt,dummy,p,collisions,bits);
    if(!okay||bits||!finite_v(moved)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED|bits);return;}
    output[i]={moved.x,moved.y,moved.z,a.w};
}
__device__ unsigned pls_slot(V position,Params p,unsigned& grid_cell){
    V q=position*(1/p.h);int x=int(floorf(q.x)),y=int(floorf(q.y)),z=int(floorf(q.z));
    if(!cell_inside(x,y,z,p))return NONE;grid_cell=cell(x,y,z,p);
    unsigned sx=min(2u,unsigned(fmaxf(0,3*(q.x-x)))),sy=min(2u,unsigned(fmaxf(0,3*(q.y-y)))),sz=min(2u,unsigned(fmaxf(0,3*(q.z-z))));
    return sx+3*sy+9*sz;
}
__global__ void pls_choose_positive_owners(Params p,Fields f,PlsFields s,const float* phi,
        const float4* input,unsigned count){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;float4 a=input[i];if(a.w==0||s.positive_escaped[i])return;
    V position{a.x,a.y,a.z};double value=pls_phi_at(position,p,phi);
    if(!isfinite(value)||!pls_valid_radius(a.w,p)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    if(value>3*double(p.h))return;
    unsigned grid_cell=0,slot=pls_slot(position,p,grid_cell);
    if(slot==NONE){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    atomicMin(s.positive_owner+27*grid_cell+slot,i);
}
__global__ void pls_compact_positive(Params p,Fields f,PlsFields s,const float* phi,const float4* input,
        float4* output,unsigned count,unsigned capacity){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;float4 a=input[i];if(a.w==0)return;
    V position{a.x,a.y,a.z};double value=pls_phi_at(position,p,phi);
    if(!isfinite(value)||!pls_valid_radius(a.w,p)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    if(value>3*double(p.h)&&!s.positive_escaped[i]){atomicAdd(s.counters+PLS_POSITIVE_RETIRED,1ull);return;}
    unsigned grid_cell=0,slot=pls_slot(position,p,grid_cell);
    if(slot==NONE){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    // One deterministic representative per slot for NONescaped tracers.
    // Every escaped tracer survives, including all duplicates in a slot.
    if(!s.positive_escaped[i]&&s.positive_owner[27*grid_cell+slot]!=i){atomicAdd(s.counters+PLS_POSITIVE_CULLED,1ull);return;}
    unsigned index=atomicAdd(s.count,1u);if(index>=capacity){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    a.w=pls_radius(value,p);output[index]=a;
    // Escaped characteristic information is preserved, but does not count
    // as correct-side coverage and cannot suppress a new eligible seed.
    if(!s.positive_escaped[i])atomicOr(s.positive_slots+grid_cell,1u<<slot);
}
__global__ void pls_seed_positive(Params p,Fields f,PlsFields s,const float* phi,float4* output,unsigned capacity,bool count_only){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc||f.solid[i])return;int x,y,z;cell_coords(i,p,x,y,z);
    // Trilinear interpolation stays inside the extrema of its donor nodes.
    // This cheap bound avoids27 samples in remote bulk/air cells.
    float minimum=INFINITY,maximum=-INFINITY;
    for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
        float a=phi[cell(capillary_reflect(x+dx,p.nx),capillary_reflect(y+dy,p.ny),capillary_reflect(z+dz,p.nz),p)];
        if(!isfinite(a)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
        minimum=fminf(minimum,a);maximum=fmaxf(maximum,a);
    }
    if(maximum<.1f*p.h||minimum>3*p.h)return;
    unsigned slots=count_only?0:s.positive_slots[i];
    for(unsigned k=0;k<27;k++){
        if(slots&(1u<<k))continue;unsigned sx=k%3,sy=k/3%3,sz=k/9;
        V position{float((x+(sx+.5)/3)*p.h),float((y+(sy+.5)/3)*p.h),float((z+(sz+.5)/3)*p.h)};
        double value=pls_phi_at(position,p,phi);
        if(!isfinite(value)){atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);continue;}
        if(value<.1*double(p.h)||value>3*double(p.h))continue;
        unsigned index=atomicAdd(s.count,1u);if(count_only)continue;
        if(index>=capacity){atomicAdd(s.counters+PLS_POSITIVE_UNCOVERED_SLOTS,1ull);atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);continue;}
        output[index]={position.x,position.y,position.z,pls_radius(value,p)};
        atomicOr(s.positive_slots+i,1u<<k);
        atomicAdd(s.counters+PLS_RESEEDED,1ull);
    }
}
__global__ void pls_measure_undercoverage(Params p,Fields f,PlsFields s,const float* phi){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc||f.solid[i])return;
    if(phi[i]<0&&phi[i]>=-3*p.h&&!f.occupied[i])atomicAdd(s.counters+PLS_NEGATIVE_UNDERCOVERED,1ull);
}
