#include "liquid.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <array>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <exception>
#ifdef LAB_LIQUID_TEST_MAIN
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <type_traits>
#endif
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// An intentionally bounded, single-liquid WCSPH solver. See docs/LIQUIDS.md
// for the equations, capillary pressure balance, and validation envelope.
namespace {
static_assert(sizeof(LabLiquidConfig)==248,"liquid config ABI mismatch");
static_assert(sizeof(LabLiquidDiagnostics)==256,"liquid diagnostics ABI mismatch");
constexpr double PI = 3.14159265358979323846;
constexpr unsigned BLOCK = 128;
constexpr unsigned MAX_PARTICLES = 500000;
constexpr unsigned MAX_CELLS = 2000000;
// Optional stage cache is bounded independently of the public neighbor limit.
// Larger configurations retain the original grid traversal without truncation.
constexpr size_t MAX_NEIGHBOR_CACHE_BYTES = size_t(256)*1024*1024;
constexpr float TENSILE_EPSILON = 0.2f;
constexpr unsigned INVALID_STATE = 1, OUTSIDE_GRID = 2, NEIGHBOR_LIMIT = 4,
                   WALL_PENETRATION = 8, DENSITY_WARNING = 16, MACH_WARNING = 32,
                   STEP_LIMIT = 64, CURVATURE_UNRESOLVED = 128, DENSITY_LIMIT = 256,
                   TELEMETRY_INVALID = 512, TRANSPORT_UNRESOLVED = 1024;
struct StageFailure:std::runtime_error {
    unsigned flags;
    StageFailure(unsigned value,const std::string& message):std::runtime_error(message),flags(value) {}
};

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void require(bool ok, const char* message) { if (!ok) throw std::invalid_argument(message); }
void error_text(char* target, size_t capacity, const char* message) {
    if (target && capacity) std::snprintf(target, capacity, "%s", message);
}
template<class T> struct Buffer {
    T* p = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (p) cudaFree(p); }
    void alloc(size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "liquid allocation"); }
};
struct Stream {
    cudaStream_t value=nullptr;
    operator cudaStream_t() const { return value; }
    ~Stream() { if(value) { cudaStreamSynchronize(value);cudaStreamDestroy(value); } }
};
struct V {
    float x, y, z;
    __host__ __device__ V operator+(V b) const { return {x+b.x,y+b.y,z+b.z}; }
    __host__ __device__ V operator-(V b) const { return {x-b.x,y-b.y,z-b.z}; }
    __host__ __device__ V operator*(float a) const { return {x*a,y*a,z*a}; }
    __host__ __device__ V& operator+=(V b) { x+=b.x; y+=b.y; z+=b.z; return *this; }
};
__host__ __device__ float dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__host__ __device__ float length(V a) { return sqrtf(dot(a,a)); }
__host__ __device__ V wall_acoustic_acceleration(V normal,V velocity,float gradient_norm,float volume,float sound_speed) {
    // The characteristic jump AND dissipative traction use the wall normal.
    // Its power is -2 V c |grad W| (v.n)^2 <= 0 for every stationary sample.
    return normal*(-2*volume*sound_speed*gradient_norm*dot(velocity,normal));
}
__host__ __device__ bool finite_value(float x) {return x==x&&fabsf(x)<=FLT_MAX;}
struct Particle { V x,v; float rho,p,mass; };
#include "liquid_impulse.cuh"
struct Rate { V a; float rho,curvature; V shift;
#ifdef LAB_LIQUID_DEBUG_FORCES
    V pressure_a,wall_a,viscous_a,capillary_a;
    float continuity_rho,diffusion_rho;
#endif
};
struct Surface { V gradient; float support; V density_gradient; };
struct Normal { V unit; float delta; };
struct Stress { float xx,yy,zz,xy,xz,yz; };
struct Transport { Stress correction; V normal,shift; unsigned surface,valid; };
__device__ V apply_stress(Stress t,V v) {
    return {t.xx*v.x+t.xy*v.y+t.xz*v.z,t.xy*v.x+t.yy*v.y+t.yz*v.z,t.xz*v.x+t.yz*v.y+t.zz*v.z};
}
__device__ bool inverse(Stress a,Stress& out) {
    float xx=a.yy*a.zz-a.yz*a.yz,yy=a.xx*a.zz-a.xz*a.xz,zz=a.xx*a.yy-a.xy*a.xy;
    float xy=a.xz*a.yz-a.xy*a.zz,xz=a.xy*a.yz-a.xz*a.yy,yz=a.xy*a.xz-a.xx*a.yz;
    float det=a.xx*xx+a.xy*xy+a.xz*xz,trace=a.xx+a.yy+a.zz;
    if(!(det>1e-6f*trace*trace*trace) || !isfinite(det)) return false;
    float s=1/det;out={xx*s,yy*s,zz*s,xy*s,xz*s,yz*s};return true;
}
__device__ bool inverse_transport_reference(Stress a,Stress& out) {
    // Preserve original cofactor expressions: PTX mul/sub pairs may fuse
    // during SASS generation, so forcibly unfusing them changes the result.
    // Only pin the confirmed determinant grouping: rounded xx*cofactor_xx,
    // then the xy and xz FMAs.
    float xx=a.yy*a.zz-a.yz*a.yz,yy=a.xx*a.zz-a.xz*a.xz,zz=a.xx*a.yy-a.xy*a.xy;
    float xy=a.xz*a.yz-a.xy*a.zz,xz=a.xy*a.yz-a.xz*a.yy,yz=a.xy*a.xz-a.xx*a.yz;
    float det=__fmaf_rn(a.xz,xz,__fmaf_rn(a.xy,xy,__fmul_rn(a.xx,xx)));
    float trace=a.xx+a.yy+a.zz;
    if(!(det>1e-6f*trace*trace*trace)||!isfinite(det))return false;
    float s=1/det;out={xx*s,yy*s,zz*s,xy*s,xz*s,yz*s};return true;
}
__device__ V apply_stress_gradient_reference(Stress t,V d) {
    // The original gradient kernel rounds different first products per row.
    // Its force-kernel counterpart has another ordering: do not reuse here.
    return {
        __fmaf_rn(d.z,t.xz,__fmaf_rn(d.y,t.xy,__fmul_rn(d.x,t.xx))),
        __fmaf_rn(d.z,t.yz,__fmaf_rn(d.x,t.xy,__fmul_rn(d.y,t.yy))),
        __fmaf_rn(d.z,t.zz,__fmaf_rn(d.y,t.yz,__fmul_rn(d.x,t.xz)))
    };
}
__device__ void add_outer(Stress& a,V x,V y,float factor) {
    a.xx+=factor*x.x*y.x;a.yy+=factor*x.y*y.y;a.zz+=factor*x.z*y.z;
    a.xy+=factor*.5f*(x.x*y.y+x.y*y.x);a.xz+=factor*.5f*(x.x*y.z+x.z*y.x);a.yz+=factor*.5f*(x.y*y.z+x.z*y.y);
}
struct Box { V lo,hi; };
struct Params {
    unsigned n,nf,ncells,max_neighbors,wall_mask,nboxes;
    int gx,gy,gz;
    float dx,h,range,cell,pad,rho0,c0,nu,B,sigma;
    V gravity,domain;
    Box boxes[4];
};
struct Grid { const unsigned* ids; const unsigned* begin; const unsigned* end; };
struct CachedGrid:Grid {
    const unsigned* fluid_ids=nullptr;
    const unsigned* neighbor_ids=nullptr;
    const unsigned* neighbor_rows=nullptr;
    const unsigned* neighbor_counts=nullptr;
    unsigned neighbor_stride=0;
};
__device__ unsigned work_particle(Grid g,unsigned slot) {
#if defined(LAB_LIQUID_TEST_MAIN) && defined(LAB_LIQUID_CANONICAL_EXECUTION)
    // Manufactured execution-order reference for exact field comparisons.
    return slot;
#else
    return g.ids[slot];
#endif
}
__device__ unsigned fluid_work_particle(CachedGrid g,unsigned slot) {
#if defined(LAB_LIQUID_TEST_MAIN) && defined(LAB_LIQUID_CANONICAL_EXECUTION)
    return slot;
#else
    return g.fluid_ids?g.fluid_ids[slot]:work_particle(g,slot);
#endif
}
struct FluidIndex {
    unsigned count;
    __host__ __device__ bool operator()(unsigned id) const { return id<count; }
};
struct Stats {
    float max_v,max_a,max_c,max_shift,min_rho,max_rho,min_p,max_p;
    unsigned neighbors,flags,walls;
    double mass,px,py,pz,energy,mx,my,mz;
};
__device__ Stats empty_stats() {
    Stats s{}; s.min_rho=FLT_MAX; s.min_p=FLT_MAX; s.max_p=-FLT_MAX; return s;
}
__host__ __device__ Stats merge(Stats a,Stats b) {
    a.max_v=fmaxf(a.max_v,b.max_v); a.max_a=fmaxf(a.max_a,b.max_a);
    a.max_c=fmaxf(a.max_c,b.max_c); a.min_rho=fminf(a.min_rho,b.min_rho);
    a.max_shift=fmaxf(a.max_shift,b.max_shift);
    a.max_rho=fmaxf(a.max_rho,b.max_rho); a.min_p=fminf(a.min_p,b.min_p);
    a.max_p=fmaxf(a.max_p,b.max_p); a.neighbors=a.neighbors>b.neighbors?a.neighbors:b.neighbors;
    a.flags|=b.flags; a.walls+=b.walls; a.mass+=b.mass; a.px+=b.px; a.py+=b.py;
    a.pz+=b.pz; a.energy+=b.energy; a.mx+=b.mx; a.my+=b.my; a.mz+=b.mz; return a;
}
__host__ __device__ bool inside(V x,Box b) {
    return x.x>=b.lo.x && x.x<b.hi.x && x.y>=b.lo.y && x.y<b.hi.y && x.z>=b.lo.z && x.z<b.hi.z;
}
__host__ __device__ bool outside_open_face(V x,Params p) {
    return (!(p.wall_mask&1)&&x.x<0)||(!(p.wall_mask&2)&&x.x>=p.domain.x)||
        (!(p.wall_mask&4)&&x.y<0)||(!(p.wall_mask&8)&&x.y>=p.domain.y)||
        (!(p.wall_mask&16)&&x.z<0)||(!(p.wall_mask&32)&&x.z>=p.domain.z);
}
__host__ __device__ V wall_direction(V fluid,V boundary,Params p) {
    V n{0,0,0},fallback{0,0,0};
    if((p.wall_mask&1)&&boundary.x<0) {n.x=fmaxf(fluid.x,0);fallback.x=1;}
    if((p.wall_mask&2)&&boundary.x>=p.domain.x) {n.x=-fmaxf(p.domain.x-fluid.x,0);fallback.x=-1;}
    if((p.wall_mask&4)&&boundary.y<0) {n.y=fmaxf(fluid.y,0);fallback.y=1;}
    if((p.wall_mask&8)&&boundary.y>=p.domain.y) {n.y=-fmaxf(p.domain.y-fluid.y,0);fallback.y=-1;}
    if((p.wall_mask&16)&&boundary.z<0) {n.z=fmaxf(fluid.z,0);fallback.z=1;}
    if((p.wall_mask&32)&&boundary.z>=p.domain.z) {n.z=-fmaxf(p.domain.z-fluid.z,0);fallback.z=-1;}
    if(dot(fallback,fallback)>0) {
        // Open faces truncate the solid. Above an open rim the closest solid
        // point is on its edge, not on an imaginary infinite side plane.
        if(!(p.wall_mask&1)&&fluid.x<0) n.x=fluid.x;
        if(!(p.wall_mask&2)&&fluid.x>=p.domain.x) n.x=fluid.x-p.domain.x;
        if(!(p.wall_mask&4)&&fluid.y<0) n.y=fluid.y;
        if(!(p.wall_mask&8)&&fluid.y>=p.domain.y) n.y=fluid.y-p.domain.y;
        if(!(p.wall_mask&16)&&fluid.z<0) n.z=fluid.z;
        if(!(p.wall_mask&32)&&fluid.z>=p.domain.z) n.z=fluid.z-p.domain.z;
        return dot(n,n)>0?n*(1/length(n)):fallback*(1/length(fallback));
    }
    if(dot(n,n)>0) return n*(1/length(n));
    for(unsigned k=0;k<p.nboxes;k++) if(inside(boundary,p.boxes[k])) {
        Box b=p.boxes[k];
        V closest{fminf(fmaxf(fluid.x,b.lo.x),b.hi.x),fminf(fmaxf(fluid.y,b.lo.y),b.hi.y),fminf(fmaxf(fluid.z,b.lo.z),b.hi.z)};
        n=fluid-closest;
        if(dot(n,n)>0) return n*(1/length(n));
        // A provisional penetrating stage uses the nearest face of the same
        // solid; the integration retry still rejects the geometric violation.
        float distances[6]={fluid.x-b.lo.x,b.hi.x-fluid.x,fluid.y-b.lo.y,b.hi.y-fluid.y,fluid.z-b.lo.z,b.hi.z-fluid.z};
        unsigned face=0;for(unsigned q=1;q<6;q++) if(distances[q]<distances[face]) face=q;
        if(face==0) return {-1,0,0};if(face==1) return {1,0,0};if(face==2) return {0,-1,0};
        if(face==3) return {0,1,0};if(face==4) return {0,0,-1};return {0,0,1};
    }
    return {0,0,0};
}
__host__ __device__ unsigned state_flags(const Particle& a,Params p) {
    if (!finite_value(a.x.x)||!finite_value(a.x.y)||!finite_value(a.x.z)||!finite_value(a.v.x)||
        !finite_value(a.v.y)||!finite_value(a.v.z)||!finite_value(a.rho)) return INVALID_STATE;
    if(a.rho<0.5f*p.rho0||a.rho>1.5f*p.rho0) return DENSITY_LIMIT;
    if(!finite_value(a.p)) return INVALID_STATE;
    unsigned flags=0;
    if(a.x.x < -p.pad || a.x.y < -p.pad || a.x.z < -p.pad ||
       a.x.x >= p.gx*p.cell-p.pad || a.x.y >= p.gy*p.cell-p.pad || a.x.z >= p.gz*p.cell-p.pad) flags|=OUTSIDE_GRID;
    // No reflective/clamped wall collision is used. Penetration is a failed
    // physical resolution test, never repaired by manufacturing a rebound.
    const float allowance=0.15f*p.dx;
    if (!outside_open_face(a.x,p) && (((p.wall_mask&1)&&a.x.x < -allowance)||((p.wall_mask&2)&&a.x.x>p.domain.x+allowance)||
        ((p.wall_mask&4)&&a.x.y < -allowance)||((p.wall_mask&8)&&a.x.y>p.domain.y+allowance)||
        ((p.wall_mask&16)&&a.x.z < -allowance)||((p.wall_mask&32)&&a.x.z>p.domain.z+allowance))) flags|=WALL_PENETRATION;
    for(unsigned k=0;k<p.nboxes;k++) {
        Box b=p.boxes[k]; b.lo=b.lo+V{allowance,allowance,allowance}; b.hi=b.hi-V{allowance,allowance,allowance};
        if(inside(a.x,b)) flags|=WALL_PENETRATION;
    }
    if(fabsf(a.rho/p.rho0-1)>0.02f) flags|=DENSITY_WARNING;
    if(length(a.v)>0.1f*p.c0) flags|=MACH_WARNING;
    return flags;
}
__device__ float pressure(float rho,Params p) {
    // expm1 preserves the small pressure signal of a weakly compressed liquid.
    return p.B*expm1f(7*logf(rho/p.rho0));
}
__device__ float kernel(float r,Params p) {
    float q=r/p.h; if(q>=2) return 0;
    float t=1-0.5f*q,t2=t*t;
    return (21.0f/(16.0f*float(PI)*p.h*p.h*p.h))*t2*t2*(1+2*q);
}
__host__ __device__ float gradient_factor(float r,Params p) {
    float q=r/p.h; if(q>=2) return 0;
    float t=1-0.5f*q;
    return -105.0f/(16.0f*float(PI)*p.h*p.h*p.h*p.h*p.h)*t*t*t;
}
__device__ V gradient(V d,float r,Params p) {
    float q=r/p.h; if(q>=2) return {0,0,0};
    float t=1-0.5f*q;
    return d*(-105.0f/(16.0f*float(PI)*p.h*p.h*p.h*p.h*p.h)*t*t*t);
}
__host__ __device__ float density_diffusion_contraction(float density_difference,V gradient_sum,V d,float r,Params p) {
    // For radial Wendland W, grad_i W = F(r) d. Contract before
    // dividing: [2 d (rho_i-rho_j)/r^2 - g_i-g_j] . grad_i W
    // = 2 (rho_i-rho_j) F(r) - (g_i+g_j) . grad_i W.
    // F(0) is finite, so coincident quadrature sites have a well-defined,
    // dissipative density exchange. No positions or pressures are repaired.
    const float factor=gradient_factor(r,p);
    return 2*density_difference*factor-dot(gradient_sum,d*factor);
}
__device__ int3 cell_of(V x,Params p) {
    return make_int3(int(floorf((x.x+p.pad)/p.cell)),int(floorf((x.y+p.pad)/p.cell)),int(floorf((x.z+p.pad)/p.cell)));
}
__device__ unsigned cell_key(int3 c,Params p) { return unsigned((c.z*p.gy+c.y)*p.gx+c.x); }
__global__ void hashes(Particle* a,unsigned* keys,unsigned* ids,unsigned* flags,Params p) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=p.n) return;
    int3 c=cell_of(a[i].x,p);
    bool bad=c.x<0||c.y<0||c.z<0||c.x>=p.gx||c.y>=p.gy||c.z>=p.gz;
    if(bad) atomicOr(flags,OUTSIDE_GRID);
    keys[i]=bad?0:cell_key(c,p); ids[i]=i;
    if(i<p.nf) a[i].p=pressure(a[i].rho,p);
}
__global__ void ranges(const unsigned* keys,unsigned* begin,unsigned* end,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    unsigned k=keys[i]; if(i==0||keys[i-1]!=k) begin[k]=i;
    if(i+1==n||keys[i+1]!=k) end[k]=i+1;
}

// The cell width equals the largest support radius. Every in-support neighbor
// is visited exactly once. A configured occupancy limit is checked, not used
// to truncate forces. No per-particle fixed-size neighbor list can overflow.
#define NEIGHBORS(X,P,G) \
    int3 cc=cell_of((X),(P)); \
    for(int zz=max(0,cc.z-1);zz<=min((P).gz-1,cc.z+1);++zz) \
    for(int yy=max(0,cc.y-1);yy<=min((P).gy-1,cc.y+1);++yy) \
    for(int xx=max(0,cc.x-1);xx<=min((P).gx-1,cc.x+1);++xx) \
    for(unsigned cell=cell_key(make_int3(xx,yy,zz),(P)),slot=(G).begin[cell],last=(G).end[cell];slot<last;++slot) \
    for(unsigned j=(G).ids[slot],once=1;once;once=0)

// The cache contains only IDs: consumers retain their original distance tests
// and all floating-point expressions. Its order is exactly the original cell
// order and stable sorted-slot order, including self. The union is necessary:
// sqrt(r2)<2h and r2<(2h)^2 can disagree at their FP32 support boundary.
__global__ void cache_neighbors(const Particle* a,CachedGrid g,unsigned* ids,unsigned* rows,unsigned* counts,unsigned capacity,Params p) {
    unsigned row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=p.nf)return;
    unsigned i=g.fluid_ids[row],count=0;rows[i]=row;
    NEIGHBORS(a[i].x,p,g) {
        V d=a[i].x-a[j].x;float r2=dot(d,d);
        if(sqrtf(r2)>=p.range&&r2>=p.range*p.range)continue;
        if(count==capacity) {
            // Fall back for this site; no safety bit is manufactured and no
            // neighbor is silently discarded. Consumers retain their limits.
            counts[row]=~0u;return;
        }
        ids[size_t(count)*p.nf+row]=j;++count;
    }
    counts[row]=count;
}
#include "liquid_neighbors.cuh"
struct NeighborIterator {
    CachedGrid grid;
    int3 low,high,cell;
    int gx,gy;
    unsigned slot,last,row=0,index=0,count=0;
    bool cached=false,done=false;
    __device__ NeighborIterator(unsigned i,V x,Params p,CachedGrid g):grid(g),gx(p.gx),gy(p.gy) {
        if(g.neighbor_ids&&i<p.nf) {
            row=g.neighbor_rows[i];count=g.neighbor_counts[row];
            if(count!=~0u){cached=true;return;}
        }
        int3 center=cell_of(x,p);
        low=make_int3(max(0,center.x-1),max(0,center.y-1),max(0,center.z-1));
        high=make_int3(min(p.gx-1,center.x+1),min(p.gy-1,center.y+1),min(p.gz-1,center.z+1));
        cell=low;done=low.x>high.x||low.y>high.y||low.z>high.z;
        if(!done){unsigned key=unsigned((cell.z*gy+cell.y)*gx+cell.x);slot=g.begin[key];last=g.end[key];}
    }
    __device__ bool next(unsigned& j) {
        if(cached) {
            if(index==count)return false;
            j=grid.neighbor_ids[size_t(index++)*grid.neighbor_stride+row];return true;
        }
        while(!done) {
            if(slot<last){j=grid.ids[slot++];return true;}
            if(++cell.x>high.x){cell.x=low.x;if(++cell.y>high.y){cell.y=low.y;if(++cell.z>high.z){done=true;break;}}}
            unsigned key=unsigned((cell.z*gy+cell.y)*gx+cell.x);slot=grid.begin[key];last=grid.end[key];
        }
        return false;
    }
};
#ifdef LAB_LIQUID_TEST_MAIN
__global__ void verify_neighbor_cache(const Particle* a,CachedGrid g,unsigned capacity,unsigned* result,Params p) {
    unsigned row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=p.nf)return;
    unsigned i=g.fluid_ids[row];
    if(i>=p.nf||g.neighbor_rows[i]!=row){atomicOr(result,1u);return;}
    unsigned recorded=g.neighbor_counts[row];
    if(recorded!=~0u&&recorded>capacity){atomicOr(result,2u);return;}
    NeighborIterator walk(i,a[i].x,p,g);unsigned expected=0,actual=0;
    NEIGHBORS(a[i].x,p,g) {
        V delta=a[i].x-a[j].x;float squared=dot(delta,delta);
        if(sqrtf(squared)>=p.range&&squared>=p.range*p.range)continue;
        bool found=false;
        while(walk.next(actual)) {
            if(actual>=p.n){atomicOr(result,4u);return;}
            V d=a[i].x-a[actual].x;float r2=dot(d,d);
            if(sqrtf(r2)>=p.range&&r2>=p.range*p.range)continue;
            found=true;break;
        }
        if(!found||actual!=j){atomicOr(result,8u);return;}
        ++expected;
    }
    while(walk.next(actual)) {
        if(actual>=p.n){atomicOr(result,4u);return;}
        V d=a[i].x-a[actual].x;float r2=dot(d,d);
        if(!(sqrtf(r2)>=p.range&&r2>=p.range*p.range)){atomicOr(result,16u);return;}
    }
    if((recorded==~0u)!=(expected>capacity)||(recorded!=~0u&&recorded!=expected))atomicOr(result,32u);
    atomicAdd(result+1,1u);if(recorded==~0u)atomicAdd(result+2,1u);
}
#endif
#if defined(LAB_LIQUID_TEST_MAIN) && defined(LAB_LIQUID_REFERENCE_NEIGHBORS)
#define STAGE_NEIGHBORS(I,X,P,G) NEIGHBORS(X,P,G)
#else
#define STAGE_NEIGHBORS(I,X,P,G) \
    for(unsigned j=0,neighbor_once=1;neighbor_once;neighbor_once=0) \
    for(NeighborIterator neighbor_walk((I),(X),(P),(G));neighbor_walk.next(j);)
#endif

template<bool Capillary>
__global__ void surface_gradients(const Particle* a,Surface* surface,Transport* transport,Grid g,unsigned* flags,Params p) {
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=p.n) return;
    unsigned i=work_particle(g,slot);
    // Delta-SPH and transport use only fluid-site fields. Rigid samples still
    // participate in every neighborhood, but need no field at their own sites.
    if(!Capillary && i>=p.nf) return;
    V grad{0,0,0},density{0,0,0};float sum=0;unsigned count=0;Stress moment{};
    NEIGHBORS(a[i].x,p,g) {
        V d=a[i].x-a[j].x;float r=length(d);if(r>=2*p.h) continue;
        if(++count>p.max_neighbors+1) {atomicOr(flags,NEIGHBOR_LIMIT);goto gradient_done;}
        float volume=a[j].mass/a[j].rho;
        V dw=gradient(d,r,p);
        // Occupancy also drives the non-capillary transport regularization.
        sum+=volume*kernel(r,p);grad+=dw*volume;
        if(j<p.nf) {add_outer(moment,d,dw,-volume);density+=dw*(volume*(a[j].rho-a[i].rho));}
    }
gradient_done:
    Stress inv{};V corrected{0,0,0};bool valid=inverse(moment,inv);if(valid) corrected=apply_stress(inv,density);
    surface[i]={grad,sum,corrected};
    if constexpr(!Capillary) {transport[i].correction=inv;transport[i].valid=valid;}
}
// Sigma=0-only cached path; preserve the reference kernel above verbatim.
__global__ void transport_gradients(const Particle* a,Surface* surface,Transport* transport,CachedGrid g,unsigned* flags,Params p) {
    constexpr bool Capillary=false;
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=(Capillary?p.n:(g.fluid_ids?p.nf:p.n))) return;
    unsigned i=Capillary?work_particle(g,slot):fluid_work_particle(g,slot);
    // Delta-SPH and transport use only fluid-site fields. Rigid samples still
    // participate in every neighborhood, but need no field at their own sites.
    if(!Capillary && i>=p.nf) return;
    V grad{0,0,0},density{0,0,0};float sum=0;unsigned count=0;Stress moment{};
    STAGE_NEIGHBORS(i,a[i].x,p,g) {
        V d=a[i].x-a[j].x;float r=length(d);if(r>=2*p.h) continue;
        if(++count>p.max_neighbors+1) {atomicOr(flags,NEIGHBOR_LIMIT);goto gradient_done;}
        float volume=a[j].mass/a[j].rho;
        V dw=gradient(d,r,p);
        // Occupancy also drives the non-capillary transport regularization.
        sum+=volume*kernel(r,p);grad+=dw*volume;
        if(j<p.nf) {add_outer(moment,d,dw,-volume);density+=dw*(volume*(a[j].rho-a[i].rho));}
    }
gradient_done:
    Stress inv{};V corrected{0,0,0};bool valid=inverse_transport_reference(moment,inv);if(valid) corrected=apply_stress_gradient_reference(inv,density);
    surface[i]={grad,sum,corrected};
    if constexpr(!Capillary) {transport[i].correction=inv;transport[i].valid=valid;}
}
__global__ void transport_speeds(const Particle* a,float* blocks,unsigned n) {
    __shared__ float values[BLOCK];unsigned lane=threadIdx.x,i=blockIdx.x*BLOCK+lane;
    values[lane]=i<n?length(a[i].v):0;__syncthreads();
    for(unsigned k=BLOCK/2;k;k/=2){if(lane<k)values[lane]=fmaxf(values[lane],values[lane+k]);__syncthreads();}
    if(!lane)blocks[blockIdx.x]=values[0];
}
__global__ void transport_speed_max(const float* blocks,float* maximum,unsigned n) {
    __shared__ float values[BLOCK];unsigned lane=threadIdx.x;float value=0;
    for(unsigned i=lane;i<n;i+=BLOCK)value=fmaxf(value,blocks[i]);
    values[lane]=value;__syncthreads();
    for(unsigned k=BLOCK/2;k;k/=2){if(lane<k)values[lane]=fmaxf(values[lane],values[lane+k]);__syncthreads();}
    if(!lane)*maximum=values[0];
}
__global__ void transport_surface(const Particle* a,const Surface* fields,Transport* transport,unsigned* flags,Grid g,Params p) {
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=p.n)return;
    unsigned i=work_particle(g,slot);if(i>=p.nf)return;
    float magnitude=length(fields[i].gradient);V normal=magnitude>=.25f/p.h?fields[i].gradient*(-1/magnitude):V{};
    bool exposed=dot(normal,normal)>.5f;unsigned count=0;
    NEIGHBORS(a[i].x,p,g) {
        V delta=a[j].x-a[i].x;float r=length(delta);if(r>=2*p.h)continue;
        if(++count>p.max_neighbors+1){atomicOr(flags,NEIGHBOR_LIMIT);goto classify_done;}
        if(j!=i&&dot(delta,normal)>.5f*r)exposed=false;
    }
classify_done:
    transport[i].normal=normal;transport[i].surface=exposed||fields[i].support<.5f;
}
// Sigma=0-only cached path; preserve the reference kernel above verbatim.
__global__ void cached_transport_surface(const Particle* a,const Surface* fields,Transport* transport,unsigned* flags,CachedGrid g,Params p) {
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=(g.fluid_ids?p.nf:p.n))return;
    unsigned i=fluid_work_particle(g,slot);if(i>=p.nf)return;
    float magnitude=length(fields[i].gradient);V normal=magnitude>=.25f/p.h?fields[i].gradient*(-1/magnitude):V{};
    bool exposed=dot(normal,normal)>.5f;unsigned count=0;
#if !defined(LAB_LIQUID_TEST_MAIN) || (!defined(LAB_LIQUID_TEST_FULL_TRANSPORT_WALKS) && !defined(LAB_LIQUID_REFERENCE_NEIGHBORS))
    // The preceding gradient pass already checked the entire identical
    // sqrt(2h) support for NEIGHBOR_LIMIT. Exposure can only turn false.
    if(!exposed)goto classify_done;
#endif
    STAGE_NEIGHBORS(i,a[i].x,p,g) {
        V delta=a[j].x-a[i].x;float r=length(delta);if(r>=2*p.h)continue;
        if(++count>p.max_neighbors+1){atomicOr(flags,NEIGHBOR_LIMIT);goto classify_done;}
        if(j!=i&&dot(delta,normal)>.5f*r)exposed=false;
#if !defined(LAB_LIQUID_TEST_MAIN) || (!defined(LAB_LIQUID_TEST_FULL_TRANSPORT_WALKS) && !defined(LAB_LIQUID_REFERENCE_NEIGHBORS))
        if(!exposed)goto classify_done;
#endif
    }
classify_done:
    transport[i].normal=normal;transport[i].surface=exposed||fields[i].support<.5f;
}
__host__ __device__ void add_constraint(V normal,V* basis,unsigned& rank) {
    for(unsigned k=0;k<rank;k++)normal=normal-basis[k]*dot(normal,basis[k]);
    float squared=dot(normal,normal);if(rank<3&&squared>1e-6f)basis[rank++]=normal*(1/sqrtf(squared));
}
__device__ void add_fluid_constraint_reference(V normal,V* basis,unsigned& rank) {
    for(unsigned k=0;k<rank;k++)normal=normal-basis[k]*dot(normal,basis[k]);
    // Original fluid-neighbor normalization rounds x*x before the y/z FMAs.
    // Wall-neighbor code rounds y*y first and keeps its original helper.
    float squared=__fmaf_rn(normal.z,normal.z,__fmaf_rn(normal.y,normal.y,__fmul_rn(normal.x,normal.x)));
    if(rank<3&&squared>1e-6f)basis[rank++]=normal*(1/sqrtf(squared));
}
__host__ __device__ V project_constraints(V shift,const V* basis,unsigned rank) {
    if(rank==3)return {}; // Exact zero, not accumulated projection roundoff.
    for(unsigned k=0;k<rank;k++)shift=shift-basis[k]*dot(shift,basis[k]);
    return shift;
}
__global__ void transport_velocity(const Particle* a,const Surface* fields,Transport* transport,const float* maximum,unsigned* flags,Grid g,Params p) {
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=p.n)return;
    unsigned i=work_particle(g,slot);if(i>=p.nf)return;
    transport[i].shift={};if(transport[i].surface)return;
    V basis[3];unsigned rank=0,count=0;
    NEIGHBORS(a[i].x,p,g) {
        float r=length(a[i].x-a[j].x);if(r>=2*p.h)continue;
        if(++count>p.max_neighbors+1){atomicOr(flags,NEIGHBOR_LIMIT);return;}
        if(j<p.nf){
            if(transport[j].surface){
                // Opposing interfaces must not cancel into an undefined mean
                // normal. Enforce their common tangent space instead. An
                // isolated surface without a direction admits the safe exact
                // choice w=0; this omits no physical force or fluid velocity.
                if(dot(transport[j].normal,transport[j].normal)<.5f)return;
                add_constraint(transport[j].normal,basis,rank);
            }
        }
        else add_constraint(wall_direction(a[i].x,a[j].x,p),basis,rank);
    }
    // Fickian concentration-gradient PST. R=0 omits the short-range weighted
    // term whose shear modes are unstable for this Wendland discretization.
    V shift=fields[i].gradient*(-2*p.h*(*maximum));
    shift=project_constraints(shift,basis,rank);
    if(!transport[i].valid&&dot(shift,shift)>1e-20f){atomicOr(flags,TRANSPORT_UNRESOLVED);return;}
    transport[i].shift=shift;
}
// Sigma=0-only cached path; preserve the reference kernel above verbatim.
__global__ void cached_transport_velocity(const Particle* a,const Surface* fields,Transport* transport,const float* maximum,unsigned* flags,CachedGrid g,Params p) {
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=(g.fluid_ids?p.nf:p.n))return;
    unsigned i=fluid_work_particle(g,slot);if(i>=p.nf)return;
    transport[i].shift={};if(transport[i].surface)return;
    V basis[3];unsigned rank=0,count=0;
    STAGE_NEIGHBORS(i,a[i].x,p,g) {
        float r=length(a[i].x-a[j].x);if(r>=2*p.h)continue;
        if(++count>p.max_neighbors+1){atomicOr(flags,NEIGHBOR_LIMIT);return;}
        if(j<p.nf){
            if(transport[j].surface){
                // Opposing interfaces must not cancel into an undefined mean
                // normal. Enforce their common tangent space instead. An
                // isolated surface without a direction admits the safe exact
                // choice w=0; this omits no physical force or fluid velocity.
                if(dot(transport[j].normal,transport[j].normal)<.5f)return;
                add_fluid_constraint_reference(transport[j].normal,basis,rank);
            }
        }
        else add_constraint(wall_direction(a[i].x,a[j].x,p),basis,rank);
#if !defined(LAB_LIQUID_TEST_MAIN) || (!defined(LAB_LIQUID_TEST_FULL_TRANSPORT_WALKS) && !defined(LAB_LIQUID_REFERENCE_NEIGHBORS))
        // Rank three projects every vector to exact zero. shift was already
        // initialized to zero, and the full gradient pass checked occupancy.
        if(rank==3)return;
#endif
    }
    // Fickian concentration-gradient PST. R=0 omits the short-range weighted
    // term whose shear modes are unstable for this Wendland discretization.
    V shift=fields[i].gradient*(-2*p.h*(*maximum));
    shift=project_constraints(shift,basis,rank);
    if(!transport[i].valid&&dot(shift,shift)>1e-20f){atomicOr(flags,TRANSPORT_UNRESOLVED);return;}
    transport[i].shift=shift;
}
__global__ void surface_normals(const Particle* a,const Surface* surface,Normal* normal,Grid g,unsigned* flags,Params p) {
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=p.n) return;
    unsigned i=work_particle(g,slot);
    V smooth{0,0,0};unsigned count=0;
    NEIGHBORS(a[i].x,p,g) {
        float r=length(a[i].x-a[j].x);if(r>=2*p.h) continue;
        if(++count>p.max_neighbors+1) {atomicOr(flags,NEIGHBOR_LIMIT);goto normal_done;}
        smooth+=surface[j].gradient*(a[j].mass/a[j].rho*kernel(r,p));
    }
normal_done:
    float norm=length(smooth),delta=length(surface[i].gradient);
    if(norm<0.01f/p.h) {normal[i]={};return;}
    // Smoothed normals extend deeper than the force-carrying delta layer.
    // Keep those inner normals for a well-supported curvature derivative.
    normal[i]={smooth*(-1/norm),(delta>=0.01f/p.h&&surface[i].support<.97f)?delta:0};
}
template<bool Capillary>
__global__ void forces(const Particle* a,const Surface* surface,const Normal* normal,const Transport* transport,float* raw_curvature,Rate* rhs,unsigned* counts,unsigned* flags,Grid g,Params p) {
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=p.n) return;
    unsigned i=work_particle(g,slot);if(i>=p.nf) return;
    Particle ai=a[i]; V acceleration=p.gravity; float drho=0,curvature=0; unsigned count=0;Stress moment{},normal_derivative{};
    V shift{},transport_gradient{};
    if constexpr(!Capillary){shift=transport[i].shift;transport_gradient=apply_stress(transport[i].correction,shift);drho+=dot(shift,surface[i].density_gradient);}
#ifdef LAB_LIQUID_DEBUG_FORCES
    V pressure_a{},wall_a{},viscous_a{};float continuity_rho=0,diffusion_rho=0;
#endif
    NEIGHBORS(ai.x,p,g) {
        if(j==i) continue;
        Particle b=a[j]; V d=ai.x-b.x; float r2=dot(d,d);
        if(r2>=p.range*p.range) continue;
        ++count;
        if(count>p.max_neighbors) { atomicOr(flags,NEIGHBOR_LIMIT);goto neighbors_done; }
        if constexpr(Capillary) {
            // The experimental capillary branch retains its established
            // arithmetic and degeneracy guard. The analytic transport-branch
            // repair is not a claim that underresolved capillary pairs work.
            if(r2<1e-10f*p.dx*p.dx) {atomicOr(flags,INVALID_STATE);continue;}
        }
        V acoustic_a{};
        if(j>=p.nf) {
            // Pair-local one-sided wall state. A thin wall's stored sample
            // must not average disconnected fluid pressures across the slab.
            b.rho=ai.rho;b.mass=ai.rho*p.dx*p.dx*p.dx;b.v=ai.v*(-1);
            b.p=ai.p-ai.rho*dot(p.gravity,d);
        }
        float r=sqrtf(r2); V grad=gradient(d,r,p),dv=ai.v-b.v;
        float pres=ai.p/(ai.rho*ai.rho)+b.p/(b.rho*b.rho);
        // Monaghan tensile correction acts only on negative EOS pressure.
        // It is symmetric, short-range, and separate from physical capillarity.
        float wrel=kernel(r,p)/kernel(p.dx,p); float w2=wrel*wrel;
        float tensile=Capillary?TENSILE_EPSILON*(-fminf(ai.p,0.0f)/(ai.rho*ai.rho)-fminf(b.p,0.0f)/(b.rho*b.rho))*w2*w2:0;
        pres+=tensile;
        float approach=dot(dv,d);
        // Small explicit acoustic shock dissipation; see viscosity caveat.
        if(approach<0) {
            float mu=p.h*approach/(r2+0.01f*p.h*p.h);
            pres+=(-0.01f*p.c0*mu)/(0.5f*(ai.rho+b.rho));
        }
        if(j>=p.nf) {
            // Signed stationary-wall acoustic Riemann traction. Zero gauge
            // pressure is ambient pressure, not a cavitation/vacuum cutoff.
            // Clamping it breaks force balance against negative gauge fluid p.
            // The same short-range stress must extend into the wall ghost;
            // otherwise even a constant negative pressure has a boundary force.
            pres=(ai.p+b.p)/(ai.rho*b.rho)+tensile;
            // SPHinXsys's one-sided wall Riemann interaction applies its
            // dissipative P jump along the wall normal, not the pair radius.
            // Folding that jump into pres would create a nonsymmetric damping
            // matrix and can inject tangential energy at discrete corners.
            acoustic_a=wall_acoustic_acceleration(wall_direction(ai.x,b.x,p),ai.v,length(grad),b.mass/ai.rho,p.c0);
        }
        acceleration+=grad*(-b.mass*pres);
        acceleration+=acoustic_a;
        float visc=4*p.nu*b.mass/(ai.rho+b.rho)*dot(d,grad)/(r2+0.0001f*p.h*p.h);
        acceleration+=dv*visc;
        drho+=b.mass*dot(dv,grad);
#ifdef LAB_LIQUID_DEBUG_FORCES
        if(j<p.nf) pressure_a+=grad*(-b.mass*pres);else wall_a+=grad*(-b.mass*pres)+acoustic_a;
        viscous_a+=dv*visc;continuity_rho+=b.mass*dot(dv,grad);
#endif
        // Delta-SPH density diffusion damps unresolved acoustic density noise.
        // Material particle mass remains fixed; this is a disclosed numerical
        // regularization of the evolved volume/density, not pressure clipping.
        if(j<p.nf) {
            if constexpr(!Capillary) acceleration+=(b.v-ai.v)*((b.mass/b.rho)*dot(grad,transport_gradient));
            if constexpr(Capillary) {
                V diffusion=d*(2*(ai.rho-b.rho)/r2)-surface[i].density_gradient-surface[j].density_gradient;
                drho+=0.1f*p.c0*p.h*(b.mass/b.rho)*dot(diffusion,grad);
#ifdef LAB_LIQUID_DEBUG_FORCES
                diffusion_rho+=0.1f*p.c0*p.h*(b.mass/b.rho)*dot(diffusion,grad);
#endif
            } else {
                float diffusion=density_diffusion_contraction(ai.rho-b.rho,surface[i].density_gradient+surface[j].density_gradient,d,r,p);
                drho+=0.1f*p.c0*p.h*(b.mass/b.rho)*diffusion;
#ifdef LAB_LIQUID_DEBUG_FORCES
                diffusion_rho+=0.1f*p.c0*p.h*(b.mass/b.rho)*diffusion;
#endif
            }
        }
        if(Capillary && normal[i].delta>0 && dot(normal[j].unit,normal[j].unit)>.5f) {
            float volume=b.mass/b.rho;
            add_outer(moment,d,grad,-volume);
            add_outer(normal_derivative,normal[j].unit-normal[i].unit,grad,volume);
        }
    }
neighbors_done:
    if(Capillary && normal[i].delta>0) {
        Stress inv{};
        if(inverse(moment,inv)) {
            curvature=inv.xx*normal_derivative.xx+inv.yy*normal_derivative.yy+inv.zz*normal_derivative.zz+
                2*(inv.xy*normal_derivative.xy+inv.xz*normal_derivative.xz+inv.yz*normal_derivative.yz);
        } else curvature=CUDART_NAN_F;
    }
    if(!isfinite(acceleration.x)||!isfinite(acceleration.y)||!isfinite(acceleration.z)||!isfinite(drho)) atomicOr(flags,INVALID_STATE);
    raw_curvature[i]=curvature;counts[i]=count;rhs[i]={acceleration,drho,0,shift};
#ifdef LAB_LIQUID_DEBUG_FORCES
    rhs[i].pressure_a=pressure_a;rhs[i].wall_a=wall_a;rhs[i].viscous_a=viscous_a;
    rhs[i].continuity_rho=continuity_rho;rhs[i].diffusion_rho=diffusion_rho;
#endif
}
// Sigma=0-only cached path; preserve the reference kernel above verbatim.
__global__ void transport_forces(const Particle* a,const Surface* surface,const Normal* normal,const Transport* transport,float* raw_curvature,Rate* rhs,unsigned* counts,unsigned* flags,CachedGrid g,Params p) {
    constexpr bool Capillary=false;
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=(g.fluid_ids?p.nf:p.n)) return;
    unsigned i=fluid_work_particle(g,slot);if(i>=p.nf) return;
    Particle ai=a[i]; V acceleration=p.gravity; float drho=0,curvature=0; unsigned count=0;Stress moment{},normal_derivative{};
    V shift{},transport_gradient{};
    if constexpr(!Capillary){shift=transport[i].shift;transport_gradient=apply_stress(transport[i].correction,shift);drho+=dot(shift,surface[i].density_gradient);}
#ifdef LAB_LIQUID_DEBUG_FORCES
    V pressure_a{},wall_a{},viscous_a{};float continuity_rho=0,diffusion_rho=0;
#endif
    STAGE_NEIGHBORS(i,ai.x,p,g) {
        if(j==i) continue;
        Particle b=a[j]; V d=ai.x-b.x; float r2=dot(d,d);
        if(r2>=p.range*p.range) continue;
        ++count;
        if(count>p.max_neighbors) { atomicOr(flags,NEIGHBOR_LIMIT);goto neighbors_done; }
        if constexpr(Capillary) {
            // The experimental capillary branch retains its established
            // arithmetic and degeneracy guard. The analytic transport-branch
            // repair is not a claim that underresolved capillary pairs work.
            if(r2<1e-10f*p.dx*p.dx) {atomicOr(flags,INVALID_STATE);continue;}
        }
        V acoustic_a{};
        if(j>=p.nf) {
            // Pair-local one-sided wall state. A thin wall's stored sample
            // must not average disconnected fluid pressures across the slab.
            b.rho=ai.rho;b.mass=ai.rho*p.dx*p.dx*p.dx;b.v=ai.v*(-1);
            b.p=ai.p-ai.rho*dot(p.gravity,d);
        }
        float r=sqrtf(r2); V grad=gradient(d,r,p),dv=ai.v-b.v;
        float pres=ai.p/(ai.rho*ai.rho)+b.p/(b.rho*b.rho);
        // Monaghan tensile correction acts only on negative EOS pressure.
        // It is symmetric, short-range, and separate from physical capillarity.
        float wrel=kernel(r,p)/kernel(p.dx,p); float w2=wrel*wrel;
        float tensile=Capillary?TENSILE_EPSILON*(-fminf(ai.p,0.0f)/(ai.rho*ai.rho)-fminf(b.p,0.0f)/(b.rho*b.rho))*w2*w2:0;
        pres+=tensile;
        float approach=dot(dv,d);
        // Small explicit acoustic shock dissipation; see viscosity caveat.
        if(approach<0) {
            // Match the original force kernel's fused distance regularizer.
            float mu=p.h*approach/__fmaf_rn(p.h,0.01f*p.h,r2);
            pres+=(-0.01f*p.c0*mu)/(0.5f*(ai.rho+b.rho));
        }
        if(j>=p.nf) {
            // Signed stationary-wall acoustic Riemann traction. Zero gauge
            // pressure is ambient pressure, not a cavitation/vacuum cutoff.
            // Clamping it breaks force balance against negative gauge fluid p.
            // The same short-range stress must extend into the wall ghost;
            // otherwise even a constant negative pressure has a boundary force.
            pres=(ai.p+b.p)/(ai.rho*b.rho)+tensile;
            // SPHinXsys's one-sided wall Riemann interaction applies its
            // dissipative P jump along the wall normal, not the pair radius.
            // Folding that jump into pres would create a nonsymmetric damping
            // matrix and can inject tangential energy at discrete corners.
            acoustic_a=wall_acoustic_acceleration(wall_direction(ai.x,b.x,p),ai.v,length(grad),b.mass/ai.rho,p.c0);
        }
        acceleration+=grad*(-b.mass*pres);
        acceleration+=acoustic_a;
        // Preserve the original grid kernel's verified PTX operation order:
        // mul(h,0.0001), then fma(h,tmp,r2). The cached loop otherwise hoists
        // and rounds h*tmp before adding r2, changing low velocity bits.
        float visc=4*p.nu*b.mass/(ai.rho+b.rho)*dot(d,grad)/__fmaf_rn(p.h,0.0001f*p.h,r2);
        acceleration+=dv*visc;
        drho+=b.mass*dot(dv,grad);
#ifdef LAB_LIQUID_DEBUG_FORCES
        if(j<p.nf) pressure_a+=grad*(-b.mass*pres);else wall_a+=grad*(-b.mass*pres)+acoustic_a;
        viscous_a+=dv*visc;continuity_rho+=b.mass*dot(dv,grad);
#endif
        // Delta-SPH density diffusion damps unresolved acoustic density noise.
        // Material particle mass remains fixed; this is a disclosed numerical
        // regularization of the evolved volume/density, not pressure clipping.
        if(j<p.nf) {
            if constexpr(!Capillary) acceleration+=(b.v-ai.v)*((b.mass/b.rho)*dot(grad,transport_gradient));
            if constexpr(Capillary) {
                V diffusion=d*(2*(ai.rho-b.rho)/r2)-surface[i].density_gradient-surface[j].density_gradient;
                drho+=0.1f*p.c0*p.h*(b.mass/b.rho)*dot(diffusion,grad);
#ifdef LAB_LIQUID_DEBUG_FORCES
                diffusion_rho+=0.1f*p.c0*p.h*(b.mass/b.rho)*dot(diffusion,grad);
#endif
            } else {
                float diffusion=density_diffusion_contraction(ai.rho-b.rho,surface[i].density_gradient+surface[j].density_gradient,d,r,p);
                drho+=0.1f*p.c0*p.h*(b.mass/b.rho)*diffusion;
#ifdef LAB_LIQUID_DEBUG_FORCES
                diffusion_rho+=0.1f*p.c0*p.h*(b.mass/b.rho)*diffusion;
#endif
            }
        }
        if(Capillary && normal[i].delta>0 && dot(normal[j].unit,normal[j].unit)>.5f) {
            float volume=b.mass/b.rho;
            add_outer(moment,d,grad,-volume);
            add_outer(normal_derivative,normal[j].unit-normal[i].unit,grad,volume);
        }
    }
neighbors_done:
    if(Capillary && normal[i].delta>0) {
        Stress inv{};
        if(inverse(moment,inv)) {
            curvature=inv.xx*normal_derivative.xx+inv.yy*normal_derivative.yy+inv.zz*normal_derivative.zz+
                2*(inv.xy*normal_derivative.xy+inv.xz*normal_derivative.xz+inv.yz*normal_derivative.yz);
        } else curvature=CUDART_NAN_F;
    }
    if(!isfinite(acceleration.x)||!isfinite(acceleration.y)||!isfinite(acceleration.z)||!isfinite(drho)) atomicOr(flags,INVALID_STATE);
    raw_curvature[i]=curvature;counts[i]=count;rhs[i]={acceleration,drho,0,shift};
#ifdef LAB_LIQUID_DEBUG_FORCES
    rhs[i].pressure_a=pressure_a;rhs[i].wall_a=wall_a;rhs[i].viscous_a=viscous_a;
    rhs[i].continuity_rho=continuity_rho;rhs[i].diffusion_rho=diffusion_rho;
#endif
}
__global__ void capillary_forces(const Particle* a,const Surface* surface,const Normal* normal,const float* raw,const unsigned* counts,Rate* rhs,unsigned* flags,Grid g,Params p) {
    unsigned slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=p.n) return;
    unsigned i=work_particle(g,slot);if(i>=p.nf) return;
    // The preceding force kernel already flagged this malformed neighborhood.
    // Do not scan an arbitrarily dense cell again before the host sees it.
    if(counts[i]>p.max_neighbors) return;
    float sum=0,curvature=0;
    NEIGHBORS(a[i].x,p,g) {
        if(j>=p.nf||normal[j].delta==0||!isfinite(raw[j])) continue;
        float w=(a[j].mass/a[j].rho)*kernel(length(a[i].x-a[j].x),p);
        sum+=w;curvature+=w*raw[j];
    }
    if(sum<=1e-6f) {if(normal[i].delta>0) atomicOr(flags,CURVATURE_UNRESOLVED);return;}
    curvature/=sum;
    // Shepard reconstruction damps particle-scale curvature noise and fills
    // a rejected local inverse ONLY from valid nearby surface estimates.
    // A neighborhood without such support remains an explicit failure flag.
    // Normal validity selects curvature SAMPLES, not force targets. The same
    // raw gradient as the pressure operator must receive the reconstructed K,
    // including the inner interface band; masking it breaks constant-p balance.
    rhs[i].curvature=curvature;
    rhs[i].a+=surface[i].gradient*(2*p.sigma*curvature/a[i].rho);
#ifdef LAB_LIQUID_DEBUG_FORCES
    rhs[i].capillary_a=surface[i].gradient*(2*p.sigma*curvature/a[i].rho);
#endif
    if(!isfinite(rhs[i].a.x)||!isfinite(rhs[i].a.y)||!isfinite(rhs[i].a.z)) atomicOr(flags,INVALID_STATE);
}
__global__ void reduce_stats(const Particle* a,const Rate* rhs,const unsigned* counts,Stats* blocks,Params p) {
    __shared__ Stats s[BLOCK];
    unsigned t=threadIdx.x,i=blockIdx.x*blockDim.x+t; Stats out=empty_stats();
    if(i<p.nf) {
        Particle b=a[i]; float v=length(b.v),acc=length(rhs[i].a),ratio=b.rho/p.rho0;
        out.max_v=v; out.max_a=acc; out.max_c=p.c0*ratio*ratio*ratio;
        out.max_shift=length(rhs[i].shift);
        out.min_rho=out.max_rho=b.rho; out.min_p=out.max_p=b.p; out.neighbors=counts[i];
        out.flags=state_flags(b,p); out.walls=(out.flags&WALL_PENETRATION)?1:0;
        out.mass=b.mass; out.px=double(b.mass)*b.v.x; out.py=double(b.mass)*b.v.y; out.pz=double(b.mass)*b.v.z;
        out.energy=0.5*double(b.mass)*dot(b.v,b.v);
        out.mx=double(b.mass)*b.x.x; out.my=double(b.mass)*b.x.y; out.mz=double(b.mass)*b.x.z;
    }
    s[t]=out; __syncthreads();
    for(unsigned offset=BLOCK/2;offset;offset/=2) { if(t<offset) s[t]=merge(s[t],s[t+offset]); __syncthreads(); }
    if(t==0) blocks[blockIdx.x]=s[0];
}
__global__ void predictor(const Particle* a,const Rate* rhs,Particle* out,float dt,Params p) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=p.n) return;
    Particle b=a[i]; if(i<p.nf) { b.x+=(p.sigma>0?b.v:b.v+rhs[i].shift)*dt; b.v+=rhs[i].a*dt; b.rho+=rhs[i].rho*dt; }
    out[i]=b;
}
__global__ void corrector(const Particle* a,const Particle* stage,const Rate* rate,Particle* out,unsigned* flags,float dt,float weight,Params p) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=p.n) return;
    Particle b=a[i]; if(i<p.nf) {
        Particle q=stage[i];
        b.x+=(q.x-b.x+(p.sigma>0?q.v:q.v+rate[i].shift)*dt)*weight;
        b.v+=(q.v-b.v+rate[i].a*dt)*weight;
        b.rho+=(q.rho-b.rho+rate[i].rho*dt)*weight;b.p=pressure(b.rho,p);
        // Healthy particles need not serialize a global atomic OR with zero.
        // Preserve every nonzero status bit from provisional/final stages.
        unsigned status=state_flags(b,p);if(status) atomicOr(flags,status);
    }
    out[i]=b;
}
__global__ void samples(const Particle* a,unsigned n,unsigned nf,float* out) {
    unsigned k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=n) return;
    unsigned i=unsigned((static_cast<unsigned long long>(k)*nf)/n);
    Particle p=a[i]; float* v=out+size_t(k)*8;
    v[0]=p.x.x;v[1]=p.x.y;v[2]=p.x.z;v[3]=p.v.x;v[4]=p.v.y;v[5]=p.v.z;v[6]=p.rho;v[7]=p.p;
}

V vec(const double a[3]) { return {float(a[0]),float(a[1]),float(a[2])}; }
double snapped_face(double face,double dx) { return dx*std::ceil(face/dx-.5-1e-9); }
std::vector<Box> boxes(const LabLiquidConfig& c) {
    if(c.scenario!=2) return {};
    double lx=c.domain_size_m[0],ly=c.domain_size_m[1],lz=c.domain_size_m[2];
    double half=.5*std::max(3*c.spacing_m,.035*ly);
    const double raw[4][6]={{0,.8*ly-half,0,.72*lx,.8*ly+half,lz},
        {0,.6*ly-half,.28*lz,lx,.6*ly+half,lz},
        {.28*lx,.4*ly-half,0,lx,.4*ly+half,lz},
        {0,.2*ly-half,0,lx,.2*ly+half,.72*lz}};
    std::vector<Box> result;
    for(auto& b:raw) result.push_back({{float(snapped_face(b[0],c.spacing_m)),float(snapped_face(b[1],c.spacing_m)),float(snapped_face(b[2],c.spacing_m))},
        {float(snapped_face(b[3],c.spacing_m)),float(snapped_face(b[4],c.spacing_m)),float(snapped_face(b[5],c.spacing_m))}});
    return result;
}
void validate(const LabLiquidConfig& c) {
    require(c.abi_version==1 && c.reserved==0,"unsupported liquid ABI/reserved field");
    require(c.scenario<=3,"unknown liquid scenario");
    require(c.max_particles>=1 && c.max_particles<=MAX_PARTICLES,"max_particles must be 1..500000 including walls");
    require(c.max_neighbors>=16 && c.max_neighbors<=4096,"max_neighbors must be 16..4096");
    require(c.max_substeps>=1 && c.max_substeps<=4096,"max_substeps must be 1..4096");
    require(c.wall_mask<=63 && c.hydrostatic_initialization<=1,"invalid wall/hydrostatic flags");
    const double scalars[]={c.spacing_m,c.smoothing_length_ratio,c.rest_density_kg_m3,c.kinematic_viscosity_m2_s,
        c.surface_tension_N_m,c.sound_speed_m_s,c.base_dt_s,c.cfl_factor,c.droplet_radius_m};
    for(double v:scalars) require(std::isfinite(v),"liquid parameters must be finite");
    require(c.spacing_m>=1e-5 && c.spacing_m<=1,"spacing must be 1e-5..1 m");
    require(c.smoothing_length_ratio>=1.1 && c.smoothing_length_ratio<=2,"h/spacing must be 1.1..2");
    require(c.rest_density_kg_m3>=1 && c.rest_density_kg_m3<=20000,"rest density must be 1..20000 kg/m3");
    require(c.kinematic_viscosity_m2_s>=0 && c.kinematic_viscosity_m2_s<=1,"viscosity must be 0..1 m2/s");
    require(c.surface_tension_N_m>=0 && c.surface_tension_N_m<=10,"surface tension must be 0..10 N/m");
    require(c.sound_speed_m_s>=0.1 && c.sound_speed_m_s<=2000,"sound speed must be .1..2000 m/s");
    require(c.base_dt_s>=1e-8 && c.base_dt_s<=1,"base dt must be 1e-8..1 s");
    require(c.cfl_factor>=0.05 && c.cfl_factor<=0.3,"CFL factor must be .05...3");
    for(unsigned k=0;k<3;k++) {
        require(std::isfinite(c.domain_size_m[k]) && c.domain_size_m[k]>=4*c.spacing_m && c.domain_size_m[k]<=100,"domain size must be finite, at least four spacings and <=100m");
        require(std::isfinite(c.fluid_min_m[k]) && std::isfinite(c.fluid_max_m[k]) && c.fluid_min_m[k]>=0 && c.fluid_max_m[k]<=c.domain_size_m[k] && c.fluid_min_m[k]<=c.fluid_max_m[k],"fluid bounds must lie within the domain");
        require(std::isfinite(c.gravity_m_s2[k]) && std::abs(c.gravity_m_s2[k])<=1e4,"gravity must be finite and <=1e4 m/s2");
        require(std::isfinite(c.initial_velocity_m_s[k]) && std::abs(c.initial_velocity_m_s[k])<=1000,"initial velocity must be finite and <=1000 m/s");
        require(std::isfinite(c.droplet_center_m[k]),"droplet center must be finite");
        if(c.scenario==1||c.scenario==3) require(c.droplet_center_m[k]-c.droplet_radius_m>=0 && c.droplet_center_m[k]+c.droplet_radius_m<=c.domain_size_m[k],"droplet must lie inside domain");
    }
    if(c.scenario==1||c.scenario==3) require(c.droplet_radius_m>=2*c.spacing_m,"droplet radius must resolve at least two spacings (quantitative capillarity needs more)");
    if(c.hydrostatic_initialization) require(c.gravity_m_s2[0]==0 && c.gravity_m_s2[2]==0 && c.gravity_m_s2[1]<=0,"hydrostatic initialization requires gravity along negative y");
    if(c.scenario==2) require(c.domain_size_m[1]>=20*c.spacing_m,"maze height must resolve at least twenty spacings");
    // Reject pathological host iteration before allocating or enumerating.
    double lattice=1;
    for(double d:c.domain_size_m) lattice*=std::ceil(d/c.spacing_m)+8;
    require(lattice<=20000000,"domain lattice exceeds 20 million candidate sites; reduce domain or increase spacing");
}
struct Solver {
    LabLiquidConfig config; Params p{}; Stream stream;
    Buffer<Particle> current,predicted,corrected;
    Buffer<Rate> r0,r1,r2;
    Buffer<Surface> surface;
    Buffer<Normal> normal;
    Buffer<Transport> transport;
    Buffer<float> transport_speed_blocks,transport_max_speed;
    Buffer<float> curvature;
    Buffer<unsigned> keys0,keys1,ids0,ids1,begin,end,counts,flags;
    int cell_key_bits = 1;
    Buffer<unsigned> fluid_ids,selected_fluid_count,neighbor_ids,neighbor_rows,neighbor_counts;
    unsigned neighbor_capacity=0;
    Buffer<unsigned char> scratch; size_t scratch_size=0;
    Buffer<Stats> stats; std::vector<Stats> host_stats;
    Buffer<float> sample_buffer;
    LabLiquidDiagnostics diag{};
    bool poisoned=false;
#ifdef LAB_LIQUID_TEST_MAIN
    double first_warning_time_s=-1;
    unsigned first_warning_flags=0;
    float first_warning_density=0;V first_warning_position{};
    std::string first_warning_dump_path;
    unsigned test_unpublished_flags=0;
    bool test_reject_flagged_trial=false;
    double max_shift_speed_seen=0,last_shift_speed=0;
    unsigned stage_dump_count=0;
#endif
    explicit Solver(const LabLiquidConfig& c):config(c) {
        validate(c);
        p.dx=float(c.spacing_m);p.h=float(c.spacing_m*c.smoothing_length_ratio);
        p.range=2*p.h;
        p.cell=p.range;p.pad=4*p.range;p.rho0=float(c.rest_density_kg_m3);p.c0=float(c.sound_speed_m_s);
        p.nu=float(c.kinematic_viscosity_m2_s);p.B=p.rho0*p.c0*p.c0/7;p.sigma=float(c.surface_tension_N_m);
        p.gravity=vec(c.gravity_m_s2);p.domain={float(snapped_face(c.domain_size_m[0],c.spacing_m)),float(snapped_face(c.domain_size_m[1],c.spacing_m)),float(snapped_face(c.domain_size_m[2],c.spacing_m))};p.wall_mask=c.wall_mask;p.max_neighbors=c.max_neighbors;
        auto walls=boxes(c);p.nboxes=unsigned(walls.size());for(unsigned k=0;k<p.nboxes;k++) p.boxes[k]=walls[k];
        p.gx=int(std::ceil((p.domain.x+2*p.pad)/p.cell));p.gy=int(std::ceil((p.domain.y+2*p.pad)/p.cell));p.gz=int(std::ceil((p.domain.z+2*p.pad)/p.cell));
        uint64_t cells=uint64_t(p.gx)*p.gy*p.gz; require(cells<=MAX_CELLS,"neighbor grid exceeds two million cells");p.ncells=unsigned(cells);
        // All cell IDs (including the invalid-particle sentinel 0) fit these bits.
        for (unsigned high = (p.ncells - 1) >> 1; high; high >>= 1) ++cell_key_bits;
        std::vector<Particle> particles; particles.reserve(std::min(c.max_particles,100000u));
        V lo=vec(c.fluid_min_m),hi=vec(c.fluid_max_m),drop=vec(c.droplet_center_m);
        int nx=int(std::ceil(c.domain_size_m[0]/c.spacing_m)),ny=int(std::ceil(c.domain_size_m[1]/c.spacing_m)),nz=int(std::ceil(c.domain_size_m[2]/c.spacing_m));
        auto push=[&](V x,bool fluid,bool droplet) {
            require(particles.size()<c.max_particles,"fluid plus boundary particle count exceeds max_particles");
            double rho=c.rest_density_kg_m3;
            if(fluid && c.hydrostatic_initialization && !droplet) {
                double depth=std::max(0.0,snapped_face(c.fluid_max_m[1],c.spacing_m)-double(x.y));
                rho*=std::pow(1+6*(-c.gravity_m_s2[1])*depth/(c.sound_speed_m_s*c.sound_speed_m_s),1.0/6);
            }
            // A pressure-balanced sphere is only an initial condition, not an
            // enforced radius or ongoing analytical pressure constraint.
            if(fluid && droplet && c.surface_tension_N_m>0)
                rho*=std::pow(1+14*c.surface_tension_N_m/(c.droplet_radius_m*c.rest_density_kg_m3*c.sound_speed_m_s*c.sound_speed_m_s),1.0/7);
            double pressure=c.rest_density_kg_m3*c.sound_speed_m_s*c.sound_speed_m_s/7*std::expm1(7*std::log(rho/c.rest_density_kg_m3));
            particles.push_back({x,fluid?vec(c.initial_velocity_m_s):V{0,0,0},float(rho),float(pressure),float(rho*c.spacing_m*c.spacing_m*c.spacing_m)});
        };
        for(int z=0;z<nz;z++) for(int y=0;y<ny;y++) for(int x=0;x<nx;x++) {
            V pos{float((x+.5)*c.spacing_m),float((y+.5)*c.spacing_m),float((z+.5)*c.spacing_m)};
            if(pos.x>=p.domain.x||pos.y>=p.domain.y||pos.z>=p.domain.z) continue;
            bool solid=false;for(auto b:walls) if(inside(pos,b)) solid=true;
            if(solid) continue;
            bool in_drop=(c.scenario==1||c.scenario==3)&&length(pos-drop)<=c.droplet_radius_m;
            bool in_box=c.scenario!=3&&inside(pos,Box{lo,hi});
            if(in_drop||in_box) push(pos,true,in_drop&&!in_box);
        }
        p.nf=unsigned(particles.size());require(p.nf>0,"fluid region contains no particle centers");
        // Wall lattice is filled to >=2h thickness, including sharp corners.
        int layers=int(std::ceil(p.range/p.dx));
        for(int z=-layers;z<nz+layers;z++) for(int y=-layers;y<ny+layers;y++) for(int x=-layers;x<nx+layers;x++) {
            V pos{float((x+.5)*c.spacing_m),float((y+.5)*c.spacing_m),float((z+.5)*c.spacing_m)};
            bool solid=((c.wall_mask&1)&&pos.x<0)||((c.wall_mask&2)&&pos.x>=p.domain.x)||
                ((c.wall_mask&4)&&pos.y<0)||((c.wall_mask&8)&&pos.y>=p.domain.y)||
                ((c.wall_mask&16)&&pos.z<0)||((c.wall_mask&32)&&pos.z>=p.domain.z);
            for(auto b:walls) if(inside(pos,b)) solid=true;
            if(outside_open_face(pos,p)) solid=false;
            if(solid) push(pos,false,false);
        }
        p.n=unsigned(particles.size());
        for(unsigned i=0;i<p.nf;i++) diag.initial_mass_kg+=particles[i].mass;
        check(cudaStreamCreateWithFlags(&stream.value,cudaStreamNonBlocking),"create liquid stream");
        current.alloc(p.n);predicted.alloc(p.n);corrected.alloc(p.n);r0.alloc(p.nf);r1.alloc(p.nf);r2.alloc(p.nf);
        surface.alloc(p.n);normal.alloc(p.n);curvature.alloc(p.nf);
        if(p.sigma==0){transport.alloc(p.nf);transport_speed_blocks.alloc((p.nf+BLOCK-1)/BLOCK);transport_max_speed.alloc(1);}
        keys0.alloc(p.n);keys1.alloc(p.n);ids0.alloc(p.n);ids1.alloc(p.n);begin.alloc(p.ncells);end.alloc(p.ncells);
        counts.alloc(p.nf);flags.alloc(1);sample_buffer.alloc(size_t(p.nf)*8);
        host_stats.resize((p.nf+BLOCK-1)/BLOCK);stats.alloc(host_stats.size());
        check(cub::DeviceRadixSort::SortPairs(nullptr,scratch_size,keys0.p,keys1.p,ids0.p,ids1.p,p.n,0,cell_key_bits,stream),"query liquid radix scratch");
#if !defined(LAB_LIQUID_TEST_MAIN) || !defined(LAB_LIQUID_REFERENCE_NEIGHBORS)
        if(p.sigma==0) {
        fluid_ids.alloc(p.nf);selected_fluid_count.alloc(1);
        size_t select_scratch=0;
        check(cub::DeviceSelect::If(nullptr,select_scratch,ids1.p,fluid_ids.p,selected_fluid_count.p,p.n,FluidIndex{p.nf},stream),"query fluid selection scratch");
        scratch_size=std::max(scratch_size,select_scratch);
        // One extra self entry and one support-union/overflow entry. Size
        // arithmetic uses size_t, including the transposed device indexing.
        const size_t capacity=size_t(p.max_neighbors)+2;
        const size_t entries=size_t(p.nf)*capacity;
        if(entries<=MAX_NEIGHBOR_CACHE_BYTES/sizeof(unsigned)) {
            neighbor_capacity=unsigned(capacity);
            neighbor_ids.alloc(entries);neighbor_rows.alloc(p.nf);neighbor_counts.alloc(p.nf);
        }
        }
#endif
        scratch.alloc(scratch_size);
        check(cudaMemcpyAsync(current.p,particles.data(),p.n*sizeof(Particle),cudaMemcpyHostToDevice,stream),"upload liquid particles");
        diag.abi_version=2;diag.fluid_particles=p.nf;diag.boundary_particles=p.n-p.nf;
        evaluate(current.p,r0.p,true);
    }
    unsigned read_flags() {
        unsigned value=0;check(cudaMemcpyAsync(&value,flags.p,sizeof(value),cudaMemcpyDeviceToHost,stream),"read liquid flags");
        check(cudaStreamSynchronize(stream),"synchronize liquid flags");return value;
    }
#ifdef LAB_LIQUID_TEST_MAIN
    void dump_stage(Particle* a,Rate* rate,bool publish,unsigned stage_flags) {
        const char* prefix=std::getenv("LAB_LIQUID_STAGE_DUMP");if(!prefix||!*prefix)return;
        unsigned limit=1;
        if(const char* value=std::getenv("LAB_LIQUID_STAGE_DUMP_LIMIT")) {
            char* end=nullptr;unsigned long parsed=std::strtoul(value,&end,10);
            require(end!=value&&!*end&&parsed>=1&&parsed<=16,"stage dump limit must be1..16");limit=unsigned(parsed);
        }
        if(stage_dump_count>=limit)return;
        char suffix[32];std::snprintf(suffix,sizeof(suffix),".%06u.bin",stage_dump_count++);
        std::string path=std::string(prefix)+suffix;
        auto close=[](std::FILE* f){std::fclose(f);};
        std::unique_ptr<std::FILE,decltype(close)> file(std::fopen(path.c_str(),"wbx"),close);
        require(bool(file),"cannot exclusively create stage dump");
        // Native little-endian header: ten u32 (magic/version/nf/record-byte
        // sizes for Particle,Surface,Transport,Rate,counts/publish/flags),
        // then diagnostic clock f64. Sections follow in that order, nf rows
        // each; Transport is absent for capillary. No padding in these records.
        const uint32_t header[]={0x534c4c31u,1,p.nf,sizeof(Particle),sizeof(Surface),p.sigma==0?uint32_t(sizeof(Transport)):0u,sizeof(Rate),sizeof(unsigned),publish?1u:0u,stage_flags};
        require(std::fwrite(header,sizeof(header),1,file.get())==1,"cannot write stage header");
        require(std::fwrite(&diag.time_s,sizeof(diag.time_s),1,file.get())==1,"cannot write stage clock");
        auto section=[&](auto* source) {
            using Value=std::remove_pointer_t<decltype(source)>;
            std::vector<Value> host(p.nf);
            check(cudaMemcpyAsync(host.data(),source,size_t(p.nf)*sizeof(Value),cudaMemcpyDeviceToHost,stream),"download stage field");
            check(cudaStreamSynchronize(stream),"stage field download sync");
            require(std::fwrite(host.data(),sizeof(Value),p.nf,file.get())==p.nf,"cannot write stage field");
        };
        section(a);section(surface.p);if(p.sigma==0)section(transport.p);section(rate);section(counts.p);
        require(std::fflush(file.get())==0,"cannot flush stage dump");
    }
#endif
    Stats evaluate(Particle* a,Rate* rate,bool publish) {
        check(cudaMemsetAsync(flags.p,0,sizeof(unsigned),stream),"clear liquid flags");
        hashes<<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,keys0.p,ids0.p,flags.p,p);
        check(cub::DeviceRadixSort::SortPairs(scratch.p,scratch_size,keys0.p,keys1.p,ids0.p,ids1.p,p.n,0,cell_key_bits,stream),"sort liquid grid");
        check(cudaMemsetAsync(begin.p,0,p.ncells*sizeof(unsigned),stream),"clear cell starts");
        check(cudaMemsetAsync(end.p,0,p.ncells*sizeof(unsigned),stream),"clear cell ends");
        ranges<<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(keys1.p,begin.p,end.p,p.n);
        Grid grid{ids1.p,begin.p,end.p};
        CachedGrid cache{grid};
        if(fluid_ids.p) {
            // Stable selection emits exactly nf fluid IDs; no host readback.
            // The capillary branch never allocates or builds this cache.
            check(cub::DeviceSelect::If(scratch.p,scratch_size,ids1.p,fluid_ids.p,selected_fluid_count.p,p.n,FluidIndex{p.nf},stream),"select liquid fluid work");
            cache.fluid_ids=fluid_ids.p;
            if(neighbor_ids.p) {
#if defined(LAB_LIQUID_TEST_MAIN) && defined(LAB_LIQUID_TEST_SCALAR_CACHE)
                cache_neighbors<<<(p.nf+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,cache,neighbor_ids.p,neighbor_rows.p,neighbor_counts.p,neighbor_capacity,p);
#else
                cache_neighbors_warp<<<(p.nf*32+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,cache,neighbor_ids.p,neighbor_rows.p,neighbor_counts.p,neighbor_capacity,p);
#endif
                cache.neighbor_ids=neighbor_ids.p;cache.neighbor_rows=neighbor_rows.p;
                cache.neighbor_counts=neighbor_counts.p;cache.neighbor_stride=p.nf;
            }
        }
        const unsigned fluid_blocks=(p.nf+BLOCK-1)/BLOCK;
        // Spatially adjacent lanes reuse the same neighbor cells/cache lines.
        // Only execution order changes: all arrays remain in canonical particle
        // order and each site's neighbor summation order is unchanged.
        if(p.sigma>0) surface_gradients<true><<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,surface.p,nullptr,grid,flags.p,p);
        else {
            if(cache.fluid_ids) transport_gradients<<<fluid_blocks,BLOCK,0,stream>>>(a,surface.p,transport.p,cache,flags.p,p);
            else surface_gradients<false><<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,surface.p,transport.p,grid,flags.p,p);
            transport_speeds<<<(p.nf+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,transport_speed_blocks.p,p.nf);
            transport_speed_max<<<1,BLOCK,0,stream>>>(transport_speed_blocks.p,transport_max_speed.p,(p.nf+BLOCK-1)/BLOCK);
            if(cache.fluid_ids) cached_transport_surface<<<fluid_blocks,BLOCK,0,stream>>>(a,surface.p,transport.p,flags.p,cache,p);
            else transport_surface<<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,surface.p,transport.p,flags.p,grid,p);
            if(cache.fluid_ids) cached_transport_velocity<<<fluid_blocks,BLOCK,0,stream>>>(a,surface.p,transport.p,transport_max_speed.p,flags.p,cache,p);
            else transport_velocity<<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,surface.p,transport.p,transport_max_speed.p,flags.p,grid,p);
        }
        if(p.sigma>0) surface_normals<<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,surface.p,normal.p,grid,flags.p,p);
        if(p.sigma>0) forces<true><<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,surface.p,normal.p,nullptr,curvature.p,rate,counts.p,flags.p,grid,p);
#if defined(LAB_LIQUID_TEST_MAIN) && defined(LAB_LIQUID_TEST_ORIGINAL_TRANSPORT_FORCES)
        else forces<false><<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,surface.p,normal.p,transport.p,curvature.p,rate,counts.p,flags.p,grid,p);
#else
        else if(cache.fluid_ids) transport_forces<<<fluid_blocks,BLOCK,0,stream>>>(a,surface.p,normal.p,transport.p,curvature.p,rate,counts.p,flags.p,cache,p);
        else forces<false><<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,surface.p,normal.p,transport.p,curvature.p,rate,counts.p,flags.p,grid,p);
#endif
        if(p.sigma>0) capillary_forces<<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(a,surface.p,normal.p,curvature.p,counts.p,rate,flags.p,grid,p);
        reduce_stats<<<host_stats.size(),BLOCK,0,stream>>>(a,rate,counts.p,stats.p,p);
        check(cudaGetLastError(),"launch liquid force kernels");
        check(cudaMemcpyAsync(host_stats.data(),stats.p,host_stats.size()*sizeof(Stats),cudaMemcpyDeviceToHost,stream),"download liquid reductions");
        unsigned f=read_flags(); Stats total=host_stats[0];
        for(size_t k=1;k<host_stats.size();k++) total=merge(total,host_stats[k]);total.flags|=f;
#ifdef LAB_LIQUID_TEST_MAIN
        dump_stage(a,rate,publish,total.flags);
        // Manufactured telemetry-path regression, never part of the library.
        if(!publish && test_unpublished_flags) {
            total.flags|=test_unpublished_flags;test_unpublished_flags=0;
            if(test_reject_flagged_trial) total.max_c*=100;
        }
#endif
        if(publish) update(total);
        if(total.flags&(INVALID_STATE|OUTSIDE_GRID|NEIGHBOR_LIMIT|WALL_PENETRATION|DENSITY_LIMIT)) {
            if(total.flags&NEIGHBOR_LIMIT) throw StageFailure(total.flags,"liquid neighbor limit exceeded; no neighbors were silently discarded");
            if(total.flags&OUTSIDE_GRID) throw StageFailure(total.flags,"liquid escaped bounded computational domain"+failure_context(a));
            if(total.flags&WALL_PENETRATION) throw StageFailure(total.flags,"liquid wall penetration: increase resolution or reduce timestep/impact speed");
            throw StageFailure(total.flags,"liquid invalid state/force evaluation (flags="+std::to_string(total.flags)+")"+failure_context(a,rate));
        }
        return total;
    }
    void update(const Stats& s) {
        diag.status_flags|=s.flags;diag.max_neighbors_seen=std::max(diag.max_neighbors_seen,s.neighbors);
#ifdef LAB_LIQUID_TEST_MAIN
        last_shift_speed=s.max_shift;max_shift_speed_seen=std::max(max_shift_speed_seen,last_shift_speed);
        if(first_warning_time_s<0 && (diag.status_flags&(DENSITY_WARNING|MACH_WARNING|CURVATURE_UNRESOLVED|TRANSPORT_UNRESOLVED))) {
            first_warning_time_s=diag.time_s;first_warning_flags=diag.status_flags;
            std::vector<Particle> a(p.nf);
            check(cudaMemcpyAsync(a.data(),current.p,p.nf*sizeof(Particle),cudaMemcpyDeviceToHost,stream),"first-warning state");
            check(cudaStreamSynchronize(stream),"first-warning sync");
            unsigned worst=0;for(unsigned i=1;i<p.nf;i++)if(std::abs(a[i].rho-p.rho0)>std::abs(a[worst].rho-p.rho0))worst=i;
            first_warning_density=a[worst].rho;first_warning_position=a[worst].x;
            if(!first_warning_dump_path.empty()) {
                std::vector<Surface> fields(p.nf);
                check(cudaMemcpyAsync(fields.data(),surface.p,p.nf*sizeof(Surface),cudaMemcpyDeviceToHost,stream),"first-warning gradients");
                check(cudaStreamSynchronize(stream),"first-warning gradient sync");
                auto close_file=[](FILE* file){std::fclose(file);};
                std::unique_ptr<FILE,decltype(close_file)> dump(std::fopen(first_warning_dump_path.c_str(),"w"),close_file);
                require(bool(dump),"cannot open first-warning particle artifact");
                std::fprintf(dump.get(),"{\"schema\":\"liquid-warning-particles-v1\",\"time_s\":%.17g,\"flags\":%u,\"count\":%u,\"spacing_m\":%.17g,\"h_m\":%.17g,\"rho0\":%.17g,\"c0\":%.17g,\"fields\":[\"x\",\"y\",\"z\",\"vx\",\"vy\",\"vz\",\"rho\",\"p\",\"mass\",\"density_gradient_x\",\"density_gradient_y\",\"density_gradient_z\",\"surface_gradient_x\",\"surface_gradient_y\",\"surface_gradient_z\",\"support\"]}\n",diag.time_s,diag.status_flags,p.nf,double(p.dx),double(p.h),double(p.rho0),double(p.c0));
                for(unsigned i=0;i<p.nf;i++) {
                    auto b=a[i];auto f=fields[i];
                    std::fprintf(dump.get(),"[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]\n",b.x.x,b.x.y,b.x.z,b.v.x,b.v.y,b.v.z,b.rho,b.p,b.mass,f.density_gradient.x,f.density_gradient.y,f.density_gradient.z,f.gradient.x,f.gradient.y,f.gradient.z,f.support);
                }
                require(std::fflush(dump.get())==0&&!std::ferror(dump.get()),"cannot flush first-warning particle artifact");
            }
        }
#endif
        diag.wall_violations=std::max(diag.wall_violations,uint64_t(s.walls));
        diag.min_density_kg_m3=s.min_rho;diag.max_density_kg_m3=s.max_rho;
        diag.max_relative_density_error=std::max(std::abs(s.min_rho/p.rho0-1),std::abs(s.max_rho/p.rho0-1));
        diag.mass_kg=s.mass;diag.momentum_kg_m_s[0]=s.px;diag.momentum_kg_m_s[1]=s.py;diag.momentum_kg_m_s[2]=s.pz;
        diag.kinetic_energy_J=s.energy;diag.max_speed_m_s=s.max_v;diag.max_acceleration_m_s2=s.max_a;diag.max_mach=s.max_v/p.c0;
        diag.center_of_mass_m[0]=s.mx/s.mass;diag.center_of_mass_m[1]=s.my/s.mass;diag.center_of_mass_m[2]=s.mz/s.mass;
        diag.min_pressure_Pa=s.min_p;diag.max_pressure_Pa=s.max_p;
        diag.acoustic_dt_s=config.cfl_factor*p.h/(s.max_c+2*(s.max_v+s.max_shift)+1e-30);
        diag.acceleration_dt_s=config.cfl_factor*std::sqrt(p.h/(s.max_a+1e-30));
        // Monaghan alpha=.01 adds roughly alpha*c*h/10 of numerical viscosity.
        double effective_nu=p.nu+0.001*p.c0*p.h;
        diag.viscous_dt_s=0.125*p.h*p.h/effective_nu;
        diag.capillary_dt_s=p.sigma>0?0.25*std::sqrt(p.rho0*double(p.h)*p.h*p.h/(2*PI*p.sigma)):1e30;
        diag.max_shift_speed_m_s=s.max_shift;
        diag.transport_dt_s=s.max_shift>0?.25*p.dx/s.max_shift:1e30;
    }
    double stable_dt(const Stats& s) {
        double acoustic=config.cfl_factor*p.h/(s.max_c+2*(s.max_v+s.max_shift)+1e-30);
        double acceleration=config.cfl_factor*std::sqrt(p.h/(s.max_a+1e-30));
        double viscosity=.125*p.h*p.h/(p.nu+.001*p.c0*p.h);
        double capillary=p.sigma>0?.25*std::sqrt(p.rho0*double(p.h)*p.h*p.h/(2*PI*p.sigma)):1e30;
        double shift=.25*p.dx/(s.max_shift+1e-30);
        return std::min({acoustic,acceleration,viscosity,capillary,shift});
    }
    std::string failure_context(Particle* a,Rate* rate=nullptr) {
        std::vector<Particle> host(p.n);
        check(cudaMemcpyAsync(host.data(),a,p.n*sizeof(Particle),cudaMemcpyDeviceToHost,stream),"read failed liquid stage");
        check(cudaStreamSynchronize(stream),"synchronize failed stage");
        for(unsigned i=0;i<p.nf;i++) {
            unsigned f=state_flags(host[i],p);
            if(f&(INVALID_STATE|WALL_PENETRATION|DENSITY_LIMIT|OUTSIDE_GRID)) {
                char text[384];auto b=host[i];
                std::snprintf(text,sizeof(text),"; particle=%u flags=%u xyz=(%.9g,%.9g,%.9g) velocity=(%.6g,%.6g,%.6g) rho=%.6g p=%.6g",i,f,b.x.x,b.x.y,b.x.z,b.v.x,b.v.y,b.v.z,b.rho,b.p);
                return text;
            }
        }
        if(rate) {
            std::vector<Rate> rates(p.nf);
            std::vector<unsigned> ids(p.n),starts(p.ncells),ends(p.ncells);
            check(cudaMemcpyAsync(rates.data(),rate,p.nf*sizeof(Rate),cudaMemcpyDeviceToHost,stream),"read failed force rates");
            check(cudaMemcpyAsync(ids.data(),ids1.p,p.n*sizeof(unsigned),cudaMemcpyDeviceToHost,stream),"read failed neighbor IDs");
            check(cudaMemcpyAsync(starts.data(),begin.p,p.ncells*sizeof(unsigned),cudaMemcpyDeviceToHost,stream),"read failed cell starts");
            check(cudaMemcpyAsync(ends.data(),end.p,p.ncells*sizeof(unsigned),cudaMemcpyDeviceToHost,stream),"read failed cell ends");
            check(cudaStreamSynchronize(stream),"synchronize failed force context");
#ifdef LAB_LIQUID_TEST_MAIN
            if(!first_warning_dump_path.empty()) {
                // Private same-build diagnostic fixture, not a public restart
                // format: config, accepted-prefix clock, failed stage, RHS.
                std::ofstream dump(first_warning_dump_path+".failure.bin",std::ios::binary|std::ios::trunc);
                if(dump) {
                    dump.write("LQLFAIL1",8);
                    dump.write(reinterpret_cast<const char*>(&config),sizeof(config));
                    dump.write(reinterpret_cast<const char*>(&diag),sizeof(diag));
                    dump.write(reinterpret_cast<const char*>(&p.n),sizeof(p.n));
                    dump.write(reinterpret_cast<const char*>(&p.nf),sizeof(p.nf));
                    dump.write(reinterpret_cast<const char*>(host.data()),host.size()*sizeof(Particle));
                    dump.write(reinterpret_cast<const char*>(rates.data()),rates.size()*sizeof(Rate));
                }
            }
#endif
            for(unsigned i=0;i<p.nf;i++) {
                auto q=rates[i];
                if(!finite_value(q.a.x)||!finite_value(q.a.y)||!finite_value(q.a.z)||!finite_value(q.rho)) {
                    char text[384];
                    std::snprintf(text,sizeof(text),"; nonfinite RHS particle=%u xyz=(%.9g,%.9g,%.9g) acceleration=(%.9g,%.9g,%.9g) density_rate=%.9g shift=(%.9g,%.9g,%.9g)",i,host[i].x.x,host[i].x.y,host[i].x.z,q.a.x,q.a.y,q.a.z,q.rho,q.shift.x,q.shift.y,q.shift.z);
                    return text;
                }
                int cx=int(std::floor((host[i].x.x+p.pad)/p.cell)),cy=int(std::floor((host[i].x.y+p.pad)/p.cell)),cz=int(std::floor((host[i].x.z+p.pad)/p.cell));
                for(int z=std::max(0,cz-1);z<=std::min(p.gz-1,cz+1);z++)
                for(int y=std::max(0,cy-1);y<=std::min(p.gy-1,cy+1);y++)
                for(int x=std::max(0,cx-1);x<=std::min(p.gx-1,cx+1);x++) {
                    unsigned cell=unsigned((z*p.gy+y)*p.gx+x);
                    for(unsigned slot=starts[cell];slot<ends[cell];slot++) {
                        unsigned j=ids[slot];if(j==i)continue;
                        V d=host[i].x-host[j].x;float r2=dot(d,d);
                        if(r2<1e-10f*p.dx*p.dx) {
                            char text[512];
                            std::snprintf(text,sizeof(text),"; near-coincident pair i=%u j=%u kind=%s distance=%.12g m dx=%.9g xyz_i=(%.9g,%.9g,%.9g) xyz_j=(%.9g,%.9g,%.9g) rho_i=%.9g rho_j=%.9g",i,j,j<p.nf?"fluid-fluid":"fluid-wall",std::sqrt(double(r2)),p.dx,host[i].x.x,host[i].x.y,host[i].x.z,host[j].x.x,host[j].x.y,host[j].x.z,host[i].rho,host[j].rho);
                            return text;
                        }
                    }
                }
            }
        }
        return "; provisional-stage stability bound remained unresolved";
    }
    void advance(unsigned steps) {
        require(!poisoned,"liquid session is halted after a numerical error; create a new run with corrected parameters");
        require(steps>=1&&steps<=10000,"advance base steps must be 1..10000");
        try {
            for(unsigned base=0;base<steps;base++) {
                double remaining=config.base_dt_s;diag.last_substeps=0;
                while(remaining>config.base_dt_s*1e-10) {
                    Stats old=evaluate(current.p,r0.p,true);
                    if(diag.last_substeps>=config.max_substeps) {
                        ++diag.timestep_cap_hits;diag.status_flags|=STEP_LIMIT;
                        throw std::runtime_error("liquid adaptive timestep requires more than max_substeps; no oversized step was taken");
                    }
                    double dt=std::min(remaining,stable_dt(old));
                    require(std::isfinite(dt)&&dt>=1e-12,"liquid stable timestep fell below 1e-12 seconds");
                    bool accepted=false;Particle* failed_state=predicted.p;
                    for(unsigned retry=0;retry<12&&!accepted;retry++) {
                        if(dt<1e-12) break;
                        try {
                        predictor<<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(current.p,r0.p,predicted.p,float(dt),p);
                        failed_state=predicted.p;
                        Stats prediction=evaluate(predicted.p,r1.p,false);
                        if(dt>1.02*stable_dt(prediction)) { dt*=.5;continue; }
                        check(cudaMemsetAsync(flags.p,0,sizeof(unsigned),stream),"clear corrected flags");
                        corrector<<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(current.p,predicted.p,r1.p,corrected.p,flags.p,float(dt),.25f,p);
                        failed_state=corrected.p;
                        unsigned f=read_flags();
                        if(f&(INVALID_STATE|WALL_PENETRATION|DENSITY_LIMIT)) { dt*=.5;continue; }
                        Stats stage2=evaluate(corrected.p,r2.p,false);
                        if(dt>1.02*stable_dt(stage2)) {dt*=.5;continue;}
                        check(cudaMemsetAsync(flags.p,0,sizeof(unsigned),stream),"clear final stage flags");
                        corrector<<<(p.n+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(current.p,corrected.p,r2.p,predicted.p,flags.p,float(dt),2.0f/3.0f,p);
                        failed_state=predicted.p;
                        f=read_flags();
                        if(f&(INVALID_STATE|WALL_PENETRATION|DENSITY_LIMIT)) {dt*=.5;continue;}
                        std::swap(current.p,predicted.p);accepted=true;
                        // Only forces from this accepted RK trial contributed
                        // to the state. A missing capillary stage cannot become
                        // invisible merely because endpoint support recovers.
                        diag.status_flags|=(prediction.flags|stage2.flags)&(CURVATURE_UNRESOLVED|TRANSPORT_UNRESOLVED);
                        } catch(const StageFailure& e) {
                            if(e.flags&(OUTSIDE_GRID|NEIGHBOR_LIMIT)) throw;
                            if(!(e.flags&(WALL_PENETRATION|DENSITY_LIMIT))) throw;
                            dt*=.5;
                        }
                    }
                    if(!accepted) throw std::runtime_error("liquid predictor/corrector could not obtain a stable bounded step"+failure_context(failed_state));
                    remaining-=dt;diag.time_s+=dt;diag.last_dt_s=dt;++diag.total_substeps;++diag.last_substeps;
                }
                ++diag.completed_base_steps;
            }
            evaluate(current.p,r0.p,true);
        } catch(...) {
            auto failure=std::current_exception();poisoned=true;
            // Accepted substeps may precede the failure. Never attach a new
            // physical clock to reductions from before that accepted prefix.
            try {evaluate(current.p,r0.p,true);} catch(...) {diag.status_flags|=TELEMETRY_INVALID;}
            std::rethrow_exception(failure);
        }
    }
};
template<class F> int guarded(char* error,size_t capacity,F f) {
    try { f();error_text(error,capacity,"");return 0; }
    catch(const std::exception& e) {error_text(error,capacity,e.what());return 1;}
    catch(...) {error_text(error,capacity,"unknown liquid solver failure");return 1;}
}
Solver& solver(void* p) { require(p!=nullptr,"null liquid handle");return *static_cast<Solver*>(p); }
} // namespace

extern "C" int lab_liquid_create(const LabLiquidConfig* c,void** handle,char* error,size_t cap) {
    if(handle) *handle=nullptr;
    return guarded(error,cap,[&] {require(c&&handle,"null liquid config/output handle");auto s=std::make_unique<Solver>(*c);*handle=s.release();});
}
extern "C" int lab_liquid_impulse(void* handle,const double* center,const double* direction,char* error,size_t cap) {
    return guarded(error,cap,[&] {
        auto& s=solver(handle);require(!s.poisoned,"liquid solver unavailable");
        auto impulse=make_liquid_impulse(s.config,center,direction,std::min(.24,.025*s.config.sound_speed_m_s));
        apply_liquid_impulse<<<(s.p.nf+BLOCK-1)/BLOCK,BLOCK,0,s.stream>>>(s.current.p,s.p.nf,impulse);
        check(cudaGetLastError(),"launch liquid impulse");
        s.evaluate(s.current.p,s.r0.p,true);
    });
}
extern "C" int lab_liquid_advance(void* handle,uint32_t steps,LabLiquidDiagnostics* out,char* error,size_t cap) {
    int status=guarded(error,cap,[&] {require(out,"null liquid diagnostics output");solver(handle).advance(steps);});
    if(handle&&out) *out=static_cast<Solver*>(handle)->diag;
    return status;
}
extern "C" int lab_liquid_diagnostics(void* handle,LabLiquidDiagnostics* out,char* error,size_t cap) {
    return guarded(error,cap,[&] {require(out,"null liquid diagnostics output");*out=solver(handle).diag;
        require(!(out->status_flags&TELEMETRY_INVALID),"liquid current-state telemetry unavailable after failure; clock is preserved but field reductions are invalid");});
}
extern "C" int lab_liquid_sample(void* handle,uint32_t capacity,float* out,uint32_t* written,char* error,size_t cap) {
    if(written) *written=0;
    return guarded(error,cap,[&] {
        require(out&&written&&capacity,"null/empty liquid sample buffer");Solver& s=solver(handle);unsigned n=std::min(capacity,s.p.nf);
        samples<<<(n+BLOCK-1)/BLOCK,BLOCK,0,s.stream>>>(s.current.p,n,s.p.nf,s.sample_buffer.p);
        check(cudaGetLastError(),"launch liquid sampling");
        check(cudaMemcpyAsync(out,s.sample_buffer.p,size_t(n)*8*sizeof(float),cudaMemcpyDeviceToHost,s.stream),"download liquid sample");
        check(cudaStreamSynchronize(s.stream),"synchronize liquid sample");*written=n;
    });
}
extern "C" void lab_liquid_destroy(void* handle) { delete static_cast<Solver*>(handle); }
extern "C" int lab_liquid_geometry(const LabLiquidConfig* c,uint32_t capacity,double* out,uint32_t* written,char* error,size_t cap) {
    if(written) *written=0;
    return guarded(error,cap,[&] {
        require(c&&written,"null liquid geometry arguments");validate(*c);auto b=boxes(*c);
        require(capacity>=b.size() && (b.empty()||out),"liquid geometry output capacity too small");
        for(size_t k=0;k<b.size();k++) {out[6*k]=b[k].lo.x;out[6*k+1]=b[k].lo.y;out[6*k+2]=b[k].lo.z;out[6*k+3]=b[k].hi.x;out[6*k+4]=b[k].hi.y;out[6*k+5]=b[k].hi.z;}
        *written=unsigned(b.size());
    });
}

#ifdef LAB_LIQUID_TEST_MAIN
// Standalone numerical harness; not compiled into the Rust library. All GPU
// tests explicitly opt in by building this executable and naming a case.
#include <iostream>
#include <iomanip>
void probe(Solver& s) {
#ifdef LAB_LIQUID_DEBUG_FORCES
    const unsigned n=s.p.nf;std::vector<Particle> a(n);std::vector<Rate> r(n);std::vector<Surface> surf(n);std::vector<Normal> normals(n);
    check(cudaMemcpyAsync(a.data(),s.current.p,n*sizeof(Particle),cudaMemcpyDeviceToHost,s.stream),"probe particles");
    check(cudaMemcpyAsync(r.data(),s.r0.p,n*sizeof(Rate),cudaMemcpyDeviceToHost,s.stream),"probe rates");
    check(cudaMemcpyAsync(surf.data(),s.surface.p,n*sizeof(Surface),cudaMemcpyDeviceToHost,s.stream),"probe gradients");
    if(s.p.sigma>0) check(cudaMemcpyAsync(normals.data(),s.normal.p,n*sizeof(Normal),cudaMemcpyDeviceToHost,s.stream),"probe normals");
    check(cudaStreamSynchronize(s.stream),"probe sync");
    std::vector<unsigned> ids(n);for(unsigned i=0;i<n;i++)ids[i]=i;
    std::sort(ids.begin(),ids.end(),[&](unsigned i,unsigned j){return length(r[i].a)>length(r[j].a);});
    auto vector=[](V v){std::cout<<'['<<v.x<<','<<v.y<<','<<v.z<<']';};
    std::vector<unsigned> selected(ids.begin(),ids.begin()+std::min(12u,n));
    unsigned minrho=0,maxrho=0;for(unsigned i=1;i<n;i++){if(a[i].rho<a[minrho].rho)minrho=i;if(a[i].rho>a[maxrho].rho)maxrho=i;}
    selected.push_back(minrho);selected.push_back(maxrho);
    for(unsigned i:selected) {
        std::cout<<std::setprecision(10)<<"{\"probe_time\":"<<s.diag.time_s<<",\"id\":"<<i<<",\"x\":";vector(a[i].x);
        std::cout<<",\"rho\":"<<a[i].rho<<",\"p\":"<<a[i].p<<",\"a\":";vector(r[i].a);
        std::cout<<",\"pressure_a\":";vector(r[i].pressure_a);std::cout<<",\"wall_a\":";vector(r[i].wall_a);
        std::cout<<",\"viscous_a\":";vector(r[i].viscous_a);std::cout<<",\"capillary_a\":";vector(r[i].capillary_a);
        std::cout<<",\"rho_continuity\":"<<r[i].continuity_rho<<",\"rho_diffusion\":"<<r[i].diffusion_rho<<",\"curvature\":"<<r[i].curvature;
        std::cout<<",\"gradient\":";vector(surf[i].gradient);std::cout<<",\"normal\":";vector(normals[i].unit);
        std::cout<<",\"support\":"<<surf[i].support<<"}\n";
    }
#else
    (void)s;
    throw std::runtime_error("force probes require an explicit LAB_LIQUID_DEBUG_FORCES build");
#endif
}
struct PairGeometry {double minimum_spacing_ratio=1e30;unsigned close_particles=0;uint64_t coincident_pairs=0;};
PairGeometry pair_geometry(Solver& s,const std::vector<float>& records) {
    // Characterization only: these are quadrature sites, not hard spheres.
    // Reuse the final bounded grid; no runtime kernel or invented quality gate.
    std::vector<unsigned> ids(s.p.n),starts(s.p.ncells),ends(s.p.ncells);
    check(cudaMemcpyAsync(ids.data(),s.ids1.p,s.p.n*sizeof(unsigned),cudaMemcpyDeviceToHost,s.stream),"pair geometry IDs");
    check(cudaMemcpyAsync(starts.data(),s.begin.p,s.p.ncells*sizeof(unsigned),cudaMemcpyDeviceToHost,s.stream),"pair geometry starts");
    check(cudaMemcpyAsync(ends.data(),s.end.p,s.p.ncells*sizeof(unsigned),cudaMemcpyDeviceToHost,s.stream),"pair geometry ends");
    check(cudaStreamSynchronize(s.stream),"pair geometry sync");
    PairGeometry result;
    for(unsigned i=0;i<s.p.nf;i++) {
        const float* a=records.data()+8*i;bool close=false;
        int cx=int(std::floor((a[0]+s.p.pad)/s.p.cell)),cy=int(std::floor((a[1]+s.p.pad)/s.p.cell)),cz=int(std::floor((a[2]+s.p.pad)/s.p.cell));
        for(int z=std::max(0,cz-1);z<=std::min(s.p.gz-1,cz+1);z++)
        for(int y=std::max(0,cy-1);y<=std::min(s.p.gy-1,cy+1);y++)
        for(int x=std::max(0,cx-1);x<=std::min(s.p.gx-1,cx+1);x++) {
            unsigned cell=unsigned((z*s.p.gy+y)*s.p.gx+x);
            for(unsigned slot=starts[cell];slot<ends[cell];slot++) {
                unsigned j=ids[slot];if(j==i||j>=s.p.nf)continue;
                const float* b=records.data()+8*j;double r2=0;
                for(unsigned k=0;k<3;k++){double d=double(a[k])-b[k];r2+=d*d;}
                double ratio=std::sqrt(r2)/s.p.dx;
                result.minimum_spacing_ratio=std::min(result.minimum_spacing_ratio,ratio);
                if(ratio<.1)close=true;
                if(r2==0&&i<j)result.coincident_pairs++;
            }
        }
        if(close)result.close_particles++;
    }
    return result;
}
int main(int argc,char** argv) {
    try {
        std::string name=argc>1?argv[1]:"freefall";
        unsigned steps=argc>2?unsigned(std::stoul(argv[2])):100;
        LabLiquidConfig c{};c.abi_version=1;c.max_particles=500000;c.max_neighbors=512;c.max_substeps=128;
        c.spacing_m=argc>3?std::stod(argv[3]):.0015;c.smoothing_length_ratio=1.3;c.rest_density_kg_m3=1000;
        c.kinematic_viscosity_m2_s=2e-6;c.sound_speed_m_s=10;c.base_dt_s=argc>4?std::stod(argv[4]):.0001;c.cfl_factor=.2;
        c.domain_size_m[0]=.06;c.domain_size_m[1]=.08;c.domain_size_m[2]=.04;
        c.fluid_min_m[0]=.015;c.fluid_min_m[1]=.04;c.fluid_min_m[2]=.012;
        c.fluid_max_m[0]=.045;c.fluid_max_m[1]=.06;c.fluid_max_m[2]=.028;
        c.gravity_m_s2[1]=-9.81;
        c.droplet_center_m[0]=.03;c.droplet_center_m[1]=.055;c.droplet_center_m[2]=.02;c.droplet_radius_m=.008;
        if(name=="hydrostatic") {
            c.wall_mask=55;c.hydrostatic_initialization=1;
            for(unsigned k=0;k<3;k++) {c.fluid_min_m[k]=0;c.fluid_max_m[k]=c.domain_size_m[k];}
            c.fluid_max_m[1]=.03;
        } else if(name=="droplet"||name=="laplace"||name=="catalog_capillary"||name=="neighbor_limit") {
            c.scenario=3;c.gravity_m_s2[1]=0;c.surface_tension_N_m=.05;
        } else if(name=="impact"||name=="catalog_impact") {
            c.scenario=1;c.wall_mask=55;c.surface_tension_N_m=.05;c.hydrostatic_initialization=1;
            for(unsigned k=0;k<3;k++) {c.fluid_min_m[k]=0;c.fluid_max_m[k]=c.domain_size_m[k];}
            c.fluid_max_m[1]=.018;
        } else if(name=="maze"||name=="catalog_maze"||name=="catalog_maze_covered"||name=="geometry") {
            c.scenario=2;c.wall_mask=55;c.surface_tension_N_m=.072;
            c.fluid_min_m[0]=0;c.fluid_min_m[1]=.069;c.fluid_min_m[2]=0;
            c.fluid_max_m[0]=.06;c.fluid_max_m[1]=.078;c.fluid_max_m[2]=.04;
        } else if(name=="dam_break") {
            c.wall_mask=55;c.hydrostatic_initialization=1;
            c.fluid_min_m[0]=c.fluid_min_m[1]=c.fluid_min_m[2]=0;
            c.fluid_max_m[0]=.024;c.fluid_max_m[1]=.05;c.fluid_max_m[2]=.04;
        } else if(name=="momentum"||name=="transport_momentum") {
            c.scenario=3;c.gravity_m_s2[1]=0;c.surface_tension_N_m=.05;
            c.initial_velocity_m_s[0]=.13;c.initial_velocity_m_s[1]=-.07;c.initial_velocity_m_s[2]=.09;
            if(name=="transport_momentum"){c.surface_tension_N_m=0;for(double& v:c.initial_velocity_m_s)v=0;}
        } else if(name!="freefall"&&name!="freefall_boost"&&name!="step_limit"&&name!="wall_pressure"&&name!="wall_damping"&&name!="stage_warning"&&name!="transport_constraints"&&name!="coincident_pair"&&name!="neighbor_cache") throw std::runtime_error("unknown liquid numerical harness case");
        if(name=="catalog_impact") {
            c.domain_size_m[0]=.06;c.domain_size_m[1]=.06;c.domain_size_m[2]=.03;
            c.fluid_max_m[0]=.06;c.fluid_max_m[1]=.015;c.fluid_max_m[2]=.03;
            c.droplet_center_m[0]=.03;c.droplet_center_m[1]=.042;c.droplet_center_m[2]=.015;c.droplet_radius_m=.006;
            c.rest_density_kg_m3=1030;c.cfl_factor=.25;
        }
        if(name=="catalog_maze"||name=="catalog_maze_covered") {
            c.domain_size_m[0]=.08;c.domain_size_m[1]=.12;c.domain_size_m[2]=.04;
            c.fluid_min_m[0]=.005;c.fluid_min_m[1]=.101;c.fluid_min_m[2]=.005;
            c.fluid_max_m[0]=.075;c.fluid_max_m[1]=.116;c.fluid_max_m[2]=.035;
            c.kinematic_viscosity_m2_s=1e-6;c.cfl_factor=.25;c.sound_speed_m_s=20;
            if(name=="catalog_maze_covered")c.wall_mask=63;
        }
        if(name=="catalog_capillary") {
            for(unsigned k=0;k<3;k++){c.domain_size_m[k]=.03;c.droplet_center_m[k]=.015;c.fluid_min_m[k]=c.fluid_max_m[k]=0;}
            c.droplet_radius_m=.008;c.rest_density_kg_m3=1030;c.cfl_factor=.25;
        }
        if(argc>5) c.surface_tension_N_m=std::stod(argv[5]);
        if(argc>6) c.kinematic_viscosity_m2_s=std::stod(argv[6]);
        if(argc>7) c.sound_speed_m_s=std::stod(argv[7]);
        if(argc>8) c.smoothing_length_ratio=std::stod(argv[8]);
        if(name=="step_limit") {c.max_substeps=1;c.base_dt_s=.01;}
        if(name=="stage_warning") {c.base_dt_s=.00001;c.surface_tension_N_m=0;}
        if(name=="freefall_boost") {c.initial_velocity_m_s[0]=.2;c.initial_velocity_m_s[1]=-.1;c.initial_velocity_m_s[2]=.15;}
        if(name=="wall_pressure") {
            c.wall_mask=63;c.gravity_m_s2[1]=0;c.surface_tension_N_m=0;
            for(unsigned k=0;k<3;k++){c.domain_size_m[k]=12*c.spacing_m;c.fluid_min_m[k]=0;c.fluid_max_m[k]=c.domain_size_m[k];}
        }
        if(name=="coincident_pair") {
            c.gravity_m_s2[1]=0;c.surface_tension_N_m=0;
            for(unsigned k=0;k<3;k++){c.domain_size_m[k]=20*c.spacing_m;c.fluid_min_m[k]=4*c.spacing_m;c.fluid_max_m[k]=16*c.spacing_m;}
        }
        if(name=="wall_damping") {
            // Calls the same host/device characteristic helper as forces().
            // Arbitrary oblique normals include sharp-corner/rim directions.
            unsigned probes=0;double max_power=0,max_relative_error=0;
            const V directions[]={{1,0,0},{0,-1,0},{0,0,1},{1,1,0},{1,0,-1},{0,-1,1},{1,-2,3}};
            for(V normal:directions) {
                normal=normal*(1/length(normal));
                for(int x=-5;x<=5;x++)for(int y=-5;y<=5;y++)for(int z=-5;z<=5;z++) {
                    V velocity{.1f*x,.1f*y,.1f*z};
                    V acceleration=wall_acoustic_acceleration(normal,velocity,17,.001f,40);
                    double work=dot(velocity,acceleration),vn=dot(normal,velocity),expected=-2*.001*40*17*vn*vn;
                    max_power=std::max(max_power,work);
                    max_relative_error=std::max(max_relative_error,std::abs(work-expected)/std::max(1.0,std::abs(expected)));probes++;
                }
            }
            require(max_power<1e-7 && max_relative_error<1e-6,"stationary wall acoustic traction injects energy");
            std::cout<<std::setprecision(12)<<"{\"case\":\"wall_damping\",\"cpu_only\":true,\"power_probes\":"<<probes<<",\"max_positive_power\":"<<max_power<<",\"max_relative_power_error\":"<<max_relative_error<<"}\n";return 0;
        }
        if(name=="transport_constraints") {
            const V normals[3][3]={{{1,0,0},{-1,0,0},{1,0,0}},{{1,2,0},{0,1,1},{1,2,0}},{{1,0,0},{1,1,0},{1,1,1}}};
            unsigned probes=0;double residual=0,increase=0;
            for(unsigned example=0;example<3;example++) {
                V basis[3];unsigned rank=0;for(V normal:normals[example])add_constraint(normal,basis,rank);
                require(rank==example+1,"constraint rank/opposite-normal regression failed");
                for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)for(int z=-1;z<=1;z++) {
                    V candidate{float(x),float(y),float(z)},projected=project_constraints(candidate,basis,rank);
                    for(V normal:normals[example])residual=std::max(residual,double(std::abs(dot(projected,normal))/length(normal)));
                    increase=std::max(increase,double(length(projected)-length(candidate)));
                    if(rank==3)require(dot(projected,projected)==0,"rank-three projection must be exactzero");probes++;
                }
            }
            require(residual<1e-6&&increase<1e-6,"intersection projection introduced normal motion or amplified shift");
            std::cout<<std::setprecision(12)<<"{\"case\":\"transport_constraints\",\"cpu_only\":true,\"constraint_probes\":"<<probes<<",\"rank_checks\":[1,2,3],\"max_normal_residual\":"<<residual<<",\"max_norm_increase\":"<<increase<<"}\n";return 0;
        }
        if(name=="geometry") {
            validate(c);auto geometry=boxes(c);require(geometry.size()==4,"maze geometry count");
            Params p{};p.dx=float(c.spacing_m);p.rho0=1000;p.c0=10;p.nboxes=4;p.wall_mask=55;
            p.domain={float(snapped_face(c.domain_size_m[0],c.spacing_m)),float(snapped_face(c.domain_size_m[1],c.spacing_m)),float(snapped_face(c.domain_size_m[2],c.spacing_m))};
            p.h=float(c.spacing_m*c.smoothing_length_ratio);p.cell=2*p.h;p.pad=4*p.cell;
            p.gx=int(std::ceil((p.domain.x+2*p.pad)/p.cell));p.gy=int(std::ceil((p.domain.y+2*p.pad)/p.cell));p.gz=int(std::ceil((p.domain.z+2*p.pad)/p.cell));
            for(unsigned k=0;k<4;k++) p.boxes[k]=geometry[k];
            unsigned probes=0;
            for(auto box:geometry) for(unsigned upper=0;upper<2;upper++) {
                V center=(box.lo+box.hi)*.5f;float face=upper?box.hi.y:box.lo.y;
                float nearest=std::round(face/p.dx)*p.dx;require(std::abs(face-nearest)<1e-7,"unsnapped maze face");
                Particle sample{};sample.rho=1000;sample.x=center;sample.x.y=face+(upper?1:-1)*.2f*p.dx;
                require(!(state_flags(sample,p)&WALL_PENETRATION),"false outside-wall penetration");
                sample.x.y=face+(upper?-1:1)*.2f*p.dx;
                require(state_flags(sample,p)&WALL_PENETRATION,"missed inside-wall penetration");probes+=2;
            }
            Particle rim{};rim.rho=1000;rim.x={.5f*p.domain.x,p.domain.y+.2f*p.dx,-.2f*p.dx};
            require(!(state_flags(rim,p)&(WALL_PENETRATION|OUTSIDE_GRID)),"open rim is an imaginary infinite wall");
            require(outside_open_face(rim.x,p),"wall seeder would place phantom samples above rim");
            V direction=wall_direction(rim.x,{rim.x.x,p.domain.y-.5f*p.dx,-.5f*p.dx},p);
            require(direction.y>.99f&&std::abs(direction.z)<1e-6,"open-rim traction uses infinite-plane normal");
            rim.x.y=.5f*p.domain.y;require(state_flags(rim,p)&WALL_PENETRATION,"actual finite side wall was ignored");
            rim.x.y=p.domain.y+.2f*p.dx;rim.x.z=-p.pad-p.dx;
            require((state_flags(rim,p)&OUTSIDE_GRID)&&!(state_flags(rim,p)&WALL_PENETRATION),"escape and finite wall flags conflated");
            probes+=5;
            std::cout<<"{\"case\":\"geometry\",\"cpu_only\":true,\"face_probes\":"<<probes<<"}\n";return 0;
        }
        Solver s(c);LabLiquidDiagnostics initial=s.diag;
        if(argc>10) s.first_warning_dump_path=argv[10];
        if(name=="neighbor_cache") {
            require(s.neighbor_ids.p&&s.fluid_ids.p,"neighbor_cache requires optimized sigma=0 build with cache allocation");
            require(s.p.nf>=7,"neighbor_cache fixture needs seven fluid sites");
            Buffer<unsigned> result;result.alloc(3);
            unsigned passes=0,checked=0,overflows=0;
            auto verify=[&](Particle* particles,unsigned capacity,bool expect_overflow) {
                check(cudaMemsetAsync(s.flags.p,0,sizeof(unsigned),s.stream),"clear cache fixture flags");
                hashes<<<(s.p.n+BLOCK-1)/BLOCK,BLOCK,0,s.stream>>>(particles,s.keys0.p,s.ids0.p,s.flags.p,s.p);
                check(cub::DeviceRadixSort::SortPairs(s.scratch.p,s.scratch_size,s.keys0.p,s.keys1.p,s.ids0.p,s.ids1.p,s.p.n,0,s.cell_key_bits,s.stream),"sort cache fixture");
                check(cudaMemsetAsync(s.begin.p,0,s.p.ncells*sizeof(unsigned),s.stream),"clear cache fixture starts");
                check(cudaMemsetAsync(s.end.p,0,s.p.ncells*sizeof(unsigned),s.stream),"clear cache fixture ends");
                ranges<<<(s.p.n+BLOCK-1)/BLOCK,BLOCK,0,s.stream>>>(s.keys1.p,s.begin.p,s.end.p,s.p.n);
                check(cub::DeviceSelect::If(s.scratch.p,s.scratch_size,s.ids1.p,s.fluid_ids.p,s.selected_fluid_count.p,s.p.n,FluidIndex{s.p.nf},s.stream),"select cache fixture work");
                CachedGrid grid{{s.ids1.p,s.begin.p,s.end.p}};grid.fluid_ids=s.fluid_ids.p;
#ifdef LAB_LIQUID_TEST_SCALAR_CACHE
                cache_neighbors<<<(s.p.nf+BLOCK-1)/BLOCK,BLOCK,0,s.stream>>>(particles,grid,s.neighbor_ids.p,s.neighbor_rows.p,s.neighbor_counts.p,capacity,s.p);
#else
                cache_neighbors_warp<<<(s.p.nf*32+BLOCK-1)/BLOCK,BLOCK,0,s.stream>>>(particles,grid,s.neighbor_ids.p,s.neighbor_rows.p,s.neighbor_counts.p,capacity,s.p);
#endif
                grid.neighbor_ids=s.neighbor_ids.p;grid.neighbor_rows=s.neighbor_rows.p;
                grid.neighbor_counts=s.neighbor_counts.p;grid.neighbor_stride=s.p.nf;
                check(cudaMemsetAsync(result.p,0,3*sizeof(unsigned),s.stream),"clear cache comparison");
                verify_neighbor_cache<<<(s.p.nf+BLOCK-1)/BLOCK,BLOCK,0,s.stream>>>(particles,grid,capacity,result.p,s.p);
                unsigned values[3]{};
                check(cudaMemcpyAsync(values,result.p,sizeof(values),cudaMemcpyDeviceToHost,s.stream),"read cache comparison");
                check(cudaStreamSynchronize(s.stream),"finish cache comparison");
                require(values[0]==0&&values[1]==s.p.nf,"cached traversal differs from original filtered cell order");
                require(!expect_overflow||values[2]>0,"cache fallback was not exercised");
                checked+=values[1];overflows+=values[2];++passes;
            };
            verify(s.current.p,s.neighbor_capacity,false);
            check(cudaMemcpyAsync(s.predicted.p,s.current.p,s.p.n*sizeof(Particle),cudaMemcpyDeviceToDevice,s.stream),"copy provisional cache fixture");
            Particle boundary[7];
            check(cudaMemcpyAsync(boundary,s.current.p,sizeof(boundary),cudaMemcpyDeviceToHost,s.stream),"read cache boundary fixture");
            check(cudaStreamSynchronize(s.stream),"cache boundary fixture sync");
            V center=boundary[0].x;
            for(unsigned k=1;k<7;k++)boundary[k].x=center;
            boundary[1].x.x=center.x+s.p.range;
            boundary[2].x.x=std::nextafter(boundary[1].x.x,-std::numeric_limits<float>::infinity());
            boundary[3].x.x=std::nextafter(boundary[1].x.x,std::numeric_limits<float>::infinity());
            // Includes exact coincident sites, both support shells and a
            // different particle array from the preceding accepted stage.
            boundary[5].x.y=center.y+s.p.range;boundary[6].x.y=center.y-s.p.range;
            check(cudaMemcpyAsync(s.predicted.p,boundary,sizeof(boundary),cudaMemcpyHostToDevice,s.stream),"upload provisional boundary fixture");
            verify(s.predicted.p,s.neighbor_capacity,false);
            verify(s.predicted.p,2,true);
            verify(s.current.p,s.neighbor_capacity,false);
            std::cout<<"{\"case\":\"neighbor_cache\",\"passes\":"<<passes<<",\"rows_checked\":"<<checked<<",\"overflow_rows\":"<<overflows<<",\"support_shells_and_coincidence\":true,\"stage_rebuild\":true}\n";
            return 0;
        }
        if(name=="coincident_pair") {
            unsigned probes=0;double error=0,positive_power=0,exchange_imbalance=0,kernel_error=0,kernel_bound_ratio=0;
            const V directions[]={{1,0,0},{0,-1,0},{0,0,1},{1,1,0},{1,0,-1},{0,-1,1},{1,-2,3}};
            for(float h:{.0005f,.0015f,.005f})for(float ratio:{0.0f,1e-8f,1e-6f,1e-4f,.1f,.5f,1.0f,1.9f})
            for(V direction:directions)for(float difference:{-1.0f,0.0f,1.0f}) {
                Params p=s.p;p.h=h;V d=direction*(ratio*h/length(direction));float r=length(d);
                const V g{17/h,-29/h,11/h};
                float value=density_diffusion_contraction(difference,g,d,r,p);
                // Compare the algebra using the SAME rounded kernel factor as
                // the original production gradient. Kernel interpolation error
                // near its support edge is not an error in this contraction.
                double f=gradient_factor(r,p);
                double q=double(r)/h,t=1-.5*q;
                double exact_f=-105/(16*PI*std::pow(double(h),5))*t*t*t;
                double relative_kernel_error=std::abs(f/exact_f-1);
                // Forward-error envelope over this q<=1.9 sweep: ordinary
                // products/division plus the t=(1-q/2) cancellation condition.
                double kernel_bound=FLT_EPSILON*(16+3*.5*q/t);
                kernel_error=std::max(kernel_error,relative_kernel_error);
                kernel_bound_ratio=std::max(kernel_bound_ratio,relative_kernel_error/kernel_bound);
                double first=2*difference*f,second=(double(g.x)*d.x+double(g.y)*d.y+double(g.z)*d.z)*f;
                double reference=first-second;
                // Independent uncontracted Float64 expression away r=0.
                if(r>0) {
                    double distance2=double(d.x)*d.x+double(d.y)*d.y+double(d.z)*d.z;
                    reference=(2*d.x*difference/distance2-g.x)*d.x*f+
                        (2*d.y*difference/distance2-g.y)*d.y*f+(2*d.z*difference/distance2-g.z)*d.z*f;
                }
                require(std::isfinite(value),"analytic pair contraction is nonfinite");
                error=std::max(error,std::abs(double(value)-reference)/std::max(1.0,std::abs(first)+std::abs(second)));
                float exchange=density_diffusion_contraction(difference,{},d,r,p);
                float reverse=density_diffusion_contraction(-difference,{},d*(-1),r,p);
                positive_power=std::max(positive_power,double(difference)*exchange);
                exchange_imbalance=std::max(exchange_imbalance,std::abs(double(exchange)+reverse)/std::max(1.0,std::abs(double(exchange))));
                if(r==0&&difference==0)require(value==0&&exchange==0,"equal-density coincidence must have zero exchange");
                probes++;
            }
            require(error<1e-6&&positive_power<=0&&exchange_imbalance<1e-7,"analytic coincident-pair consistency failed");
            require(kernel_bound_ratio<1,"Wendland factor exceeds its FP32 roundoff envelope");
            std::vector<Particle> a(s.p.n);std::vector<Rate> rates(s.p.nf);
            check(cudaMemcpyAsync(a.data(),s.current.p,a.size()*sizeof(Particle),cudaMemcpyDeviceToHost,s.stream),"coincident fixture download");
            check(cudaStreamSynchronize(s.stream),"coincident fixture sync");
            V center=vec(s.diag.center_of_mass_m);unsigned first=0;
            for(unsigned i=1;i<s.p.nf;i++)if(length(a[i].x-center)<length(a[first].x-center))first=i;
            unsigned second=first?0:1;
            for(unsigned i=0;i<s.p.nf;i++)if(i!=first&&length(a[i].x-a[first].x)<length(a[second].x-a[first].x))second=i;
            a[second].x=a[first].x;a[first].rho=s.p.rho0-.5f;a[second].rho=s.p.rho0+.5f;
            check(cudaMemcpyAsync(s.current.p,a.data(),a.size()*sizeof(Particle),cudaMemcpyHostToDevice,s.stream),"coincident fixture upload");
            s.evaluate(s.current.p,s.r0.p,true);
            check(cudaMemcpyAsync(rates.data(),s.r0.p,rates.size()*sizeof(Rate),cudaMemcpyDeviceToHost,s.stream),"coincident RHS download");
            check(cudaStreamSynchronize(s.stream),"coincident RHS sync");
            double resultant[3]={};
            for(unsigned i=0;i<s.p.nf;i++) {
                auto r=rates[i];require(finite_value(r.a.x)&&finite_value(r.a.y)&&finite_value(r.a.z)&&finite_value(r.rho),"coincident GPU RHS is nonfinite");
                resultant[0]+=double(a[i].mass)*r.a.x;resultant[1]+=double(a[i].mass)*r.a.y;resultant[2]+=double(a[i].mass)*r.a.z;
            }
            double raw_resultant=std::sqrt(resultant[0]*resultant[0]+resultant[1]*resultant[1]+resultant[2]*resultant[2]);
            require(s.diag.status_flags==0&&raw_resultant<1e-7,"coincident GPU fixture violated force or validity gates");
            require(s.diag.mass_kg==initial.mass_kg,"coincident fixture changed material mass");
            std::cout<<std::setprecision(12)<<"{\"case\":\"coincident_pair\",\"cpu_only\":false,\"pair_probes\":"<<probes<<",\"max_relative_contraction_error\":"<<error<<",\"max_relative_kernel_factor_error\":"<<kernel_error<<",\"max_kernel_roundoff_bound_ratio\":"<<kernel_bound_ratio<<",\"max_positive_diffusion_power\":"<<positive_power<<",\"max_pair_exchange_imbalance\":"<<exchange_imbalance<<",\"gpu_rhs_finite\":true,\"gpu_particles\":"<<s.p.nf<<",\"gpu_pair_distance_m\":0,\"raw_force_resultant_N\":"<<raw_resultant<<",\"relative_mass_error\":0,\"flags\":"<<s.diag.status_flags<<"}\n";return 0;
        }
        if(name=="transport_momentum") {
            std::vector<Particle> a(s.p.nf);
            check(cudaMemcpyAsync(a.data(),s.current.p,a.size()*sizeof(Particle),cudaMemcpyDeviceToHost,s.stream),"transport momentum fixture");
            check(cudaStreamSynchronize(s.stream),"transport momentum fixture sync");
            V center=vec(initial.center_of_mass_m),mean{};
            for(unsigned i=0;i<s.p.nf;i++) {
                a[i].x+=V{std::sin(1.7f*i),std::sin(2.3f*i),std::cos(1.3f*i)}*(.02f*s.p.dx);
                V d=a[i].x-center;a[i].v={3*d.x-5*d.y,5*d.x-3*d.y,0};mean+=a[i].v*(1.0f/s.p.nf);
            }
            for(auto& b:a)b.v=b.v-mean;
            check(cudaMemcpyAsync(s.current.p,a.data(),a.size()*sizeof(Particle),cudaMemcpyHostToDevice,s.stream),"transport momentum upload");
            s.evaluate(s.current.p,s.r0.p,true);initial=s.diag;
        }
        const bool probe_enabled=argc>9 && std::string(argv[9])=="probe";
        if(probe_enabled) probe(s);
        if(name=="stage_warning") {
            s.test_unpublished_flags=CURVATURE_UNRESOLVED;
            s.advance(1);
            require(s.diag.status_flags==CURVATURE_UNRESOLVED,"accepted force-stage warning was discarded");
            Solver rejected(c);rejected.test_unpublished_flags=CURVATURE_UNRESOLVED;rejected.test_reject_flagged_trial=true;
            rejected.advance(1);
            require(rejected.diag.status_flags==0,"rejected trial warning polluted accepted history");
            require(s.diag.total_substeps==1&&rejected.diag.total_substeps==2,"manufactured stage rejection was not exercised");
            require(std::abs(s.diag.time_s-c.base_dt_s)<1e-14&&std::abs(rejected.diag.time_s-c.base_dt_s)<1e-14,"stage warning changed final clock");
            Solver transport_accepted(c);transport_accepted.test_unpublished_flags=TRANSPORT_UNRESOLVED;transport_accepted.advance(1);
            Solver transport_rejected(c);transport_rejected.test_unpublished_flags=TRANSPORT_UNRESOLVED;transport_rejected.test_reject_flagged_trial=true;transport_rejected.advance(1);
            require(transport_accepted.diag.status_flags==TRANSPORT_UNRESOLVED&&transport_rejected.diag.status_flags==0,"transport stage warning latch failed");
            require(transport_accepted.diag.total_substeps==1&&transport_rejected.diag.total_substeps==2,"transport rejected trial was not exercised");
            std::cout<<std::setprecision(12)<<"{\"case\":\"stage_warning\",\"time_s\":"<<s.diag.time_s<<",\"accepted_flags\":"<<s.diag.status_flags<<",\"rejected_flags\":"<<rejected.diag.status_flags<<",\"accepted_substeps\":"<<s.diag.total_substeps<<",\"rejected_substeps\":"<<rejected.diag.total_substeps<<",\"accepted_transport_flags\":"<<transport_accepted.diag.status_flags<<",\"rejected_transport_flags\":"<<transport_rejected.diag.status_flags<<"}\n";return 0;
        }
        if(name=="neighbor_limit") {
            std::vector<Particle> a(s.p.n);
            check(cudaMemcpyAsync(a.data(),s.current.p,a.size()*sizeof(Particle),cudaMemcpyDeviceToHost,s.stream),"dense neighborhood fixture");
            check(cudaStreamSynchronize(s.stream),"dense neighborhood fixture sync");
            for(unsigned i=0;i<s.p.nf;i++) a[i].x=vec(c.droplet_center_m);
            check(cudaMemcpyAsync(s.current.p,a.data(),a.size()*sizeof(Particle),cudaMemcpyHostToDevice,s.stream),"dense neighborhood upload");
            unsigned rejected=0;
            try {s.evaluate(s.current.p,s.r0.p,true);} catch(const StageFailure& e) {rejected=e.flags;}
            require(rejected&NEIGHBOR_LIMIT,"dense capillary neighborhood was not rejected");
            std::cout<<"{\"case\":\"neighbor_limit\",\"particles\":"<<s.p.nf<<",\"flags\":"<<rejected<<",\"max_neighbors\":"<<s.p.max_neighbors<<"}\n";return 0;
        }
        if(name=="wall_pressure") {
            std::vector<Particle> a(s.p.n);std::vector<Rate> rates(s.p.nf);
            check(cudaMemcpyAsync(a.data(),s.current.p,a.size()*sizeof(Particle),cudaMemcpyDeviceToHost,s.stream),"wall pressure fixture");
            check(cudaStreamSynchronize(s.stream),"wall pressure fixture sync");
            double worst=0;
            for(double gauge:{100.0,-100.0}) {
                float rho=float(c.rest_density_kg_m3*std::pow(1+7*gauge/(c.rest_density_kg_m3*c.sound_speed_m_s*c.sound_speed_m_s),1.0/7));
                s.diag.initial_mass_kg=0;
                for(unsigned i=0;i<s.p.nf;i++){a[i].rho=rho;a[i].mass=rho*s.p.dx*s.p.dx*s.p.dx;s.diag.initial_mass_kg+=a[i].mass;}
                check(cudaMemcpyAsync(s.current.p,a.data(),a.size()*sizeof(Particle),cudaMemcpyHostToDevice,s.stream),"wall pressure upload");
                s.evaluate(s.current.p,s.r0.p,true);
                check(cudaMemcpyAsync(rates.data(),s.r0.p,rates.size()*sizeof(Rate),cudaMemcpyDeviceToHost,s.stream),"wall pressure rates");
                check(cudaStreamSynchronize(s.stream),"wall pressure rate sync");
                double max_continuity=0;for(auto r:rates)max_continuity=std::max(max_continuity,double(std::abs(r.rho)));
                worst=std::max(worst,s.diag.max_acceleration_m_s2);
                std::cout<<std::setprecision(12)<<"{\"case\":\"wall_pressure\",\"gauge_pressure_Pa\":"<<gauge<<",\"max_acceleration\":"<<s.diag.max_acceleration_m_s2<<",\"max_density_rate\":"<<max_continuity<<",\"flags\":"<<s.diag.status_flags<<"}\n";
            }
            require(worst<.001,"constant signed fluid/wall pressure does not balance");return 0;
        }
        if(name=="step_limit") {
            LabLiquidDiagnostics failed{},observed{};char error[512];
            require(lab_liquid_advance(&s,1,&failed,error,sizeof(error))!=0,"step cap unexpectedly succeeded");
            require(failed.time_s>0 && failed.time_s<c.base_dt_s,"failed advance lost accepted-prefix clock");
            require(failed.completed_base_steps==0 && failed.total_substeps==1,"failed advance miscounted accepted prefix");
            require((failed.status_flags&STEP_LIMIT)!=0,"step cap flag missing");
            require(lab_liquid_diagnostics(&s,&observed,error,sizeof(error))==0,error);
            require(observed.time_s==failed.time_s && !(observed.status_flags&TELEMETRY_INVALID),"failure diagnostics are stale or invalid");
            require(lab_liquid_advance(&s,1,&observed,error,sizeof(error))!=0,"poisoned solver resumed");
            require(observed.time_s==failed.time_s,"rejected continuation changed failed clock");
            std::cout<<std::setprecision(12)<<"{\"case\":\"step_limit\",\"accepted_prefix_time_s\":"<<failed.time_s<<",\"flags\":"<<failed.status_flags<<",\"substeps\":"<<failed.total_substeps<<"}\n";return 0;
        }
        std::vector<Particle> initial_particles(s.p.nf);
        check(cudaMemcpyAsync(initial_particles.data(),s.current.p,s.p.nf*sizeof(Particle),cudaMemcpyDeviceToHost,s.stream),"test initial particles");
        check(cudaStreamSynchronize(s.stream),"test initial sync");
        double initial_radius2=0;
        for(auto b:initial_particles) {V center=vec(initial.center_of_mass_m);initial_radius2+=dot(b.x-center,b.x-center);}
        initial_radius2/=s.p.nf;
        const auto advance_start=std::chrono::steady_clock::now();
        try {
            if(argc>9 && std::string(argv[9])=="until_warning") {
                for(unsigned k=0;k<steps && s.first_warning_time_s<0;k++) s.advance(1);
            } else if(steps) s.advance(steps);
        } catch(const std::exception& e) {
            std::cerr<<"advance error at t="<<s.diag.time_s<<": "<<e.what()<<"\n";
            std::cerr<<"rho="<<s.diag.min_density_kg_m3<<".."<<s.diag.max_density_kg_m3<<" vmax="<<s.diag.max_speed_m_s<<" amax="<<s.diag.max_acceleration_m_s2<<" flags="<<s.diag.status_flags<<"\n";return 2;
        }
        const double advance_wall_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-advance_start).count();
        const auto& d=s.diag;std::vector<float> records(size_t(d.fluid_particles)*8);unsigned written=0;char error[512];
        if(probe_enabled && steps) probe(s);
        require(lab_liquid_sample(&s,d.fluid_particles,records.data(),&written,error,sizeof(error))==0,error);
        if(const char* path=std::getenv("LAB_LIQUID_SAMPLE_DUMP")) {
            // Explicit opt-in validation artifact, never overwrite an existing
            // file. Canonical records are little-endian native FP32 x/v/rho/p.
            std::FILE* dump=std::fopen(path,"wbx");require(dump!=nullptr,"cannot exclusively create sample dump");
            const size_t values=size_t(written)*8;
            bool complete=std::fwrite(records.data(),sizeof(float),values,dump)==values;
            complete=std::fclose(dump)==0&&complete;
            require(complete,"cannot complete canonical sample dump");
        }
        PairGeometry pairs=pair_geometry(s,records);
        double interior_p=0;unsigned interior_n=0;double radius2=0,max_displacement=0,min_y=1e30;unsigned below_last=0;
        for(unsigned i=0;i<written;i++) {
            double r2=0;for(unsigned k=0;k<3;k++) r2+=std::pow(records[8*i+k]-d.center_of_mass_m[k],2);
            radius2+=r2;
            V current{records[8*i],records[8*i+1],records[8*i+2]};
            max_displacement=std::max(max_displacement,double(length(current-initial_particles[i].x)));
            min_y=std::min(min_y,double(current.y));
            // Overflow descending outside the container has not traversed the
            // labyrinth. Count only fluid that arrives inside its final bay.
            if(c.scenario==2 && current.y>=0&&current.y<s.p.boxes[3].lo.y&&
               current.x>=0&&current.x<s.p.domain.x&&current.z>=0&&current.z<s.p.domain.z)below_last++;
            if(r2<std::pow(c.droplet_radius_m*.45,2)) {interior_p+=records[8*i+7];interior_n++;}
        }
        double com_error=0,momentum_error=0,com_displacement=0;
        for(unsigned k=0;k<3;k++) {
            double expected=initial.center_of_mass_m[k]+c.initial_velocity_m_s[k]*d.time_s+.5*c.gravity_m_s2[k]*d.time_s*d.time_s;
            com_error+=std::pow(d.center_of_mass_m[k]-expected,2);
            double expected_p=initial.momentum_kg_m_s[k]+d.mass_kg*c.gravity_m_s2[k]*d.time_s;
            momentum_error+=std::pow(d.momentum_kg_m_s[k]-expected_p,2);
            com_displacement+=std::pow(d.center_of_mass_m[k]-initial.center_of_mass_m[k],2);
        }
        // All canonical x/v/rho/p bytes, not just a few aggregate statistics.
        // This regression fingerprint is not a cryptographic content hash.
        uint64_t sample_hash=14695981039346656037ull;
        const auto* sample_bytes=reinterpret_cast<const unsigned char*>(records.data());
        for(size_t k=0;k<size_t(written)*8*sizeof(float);k++) {sample_hash^=sample_bytes[k];sample_hash*=1099511628211ull;}
        std::cout<<std::setprecision(12)<<"{\"case\":\""<<name<<"\",\"spacing_m\":"<<c.spacing_m
            <<",\"base_dt_s\":"<<c.base_dt_s<<",\"h_ratio\":"<<c.smoothing_length_ratio<<",\"sound_speed_m_s\":"<<c.sound_speed_m_s
            <<",\"surface_tension_N_m\":"<<c.surface_tension_N_m<<",\"viscosity_m2_s\":"<<c.kinematic_viscosity_m2_s
            <<",\"wall_mask\":"<<c.wall_mask
            <<",\"time_s\":"<<d.time_s<<",\"particles\":"<<d.fluid_particles<<",\"walls\":"<<d.boundary_particles
            <<",\"steps\":"<<d.completed_base_steps<<",\"substeps\":"<<d.total_substeps
            <<",\"advance_wall_s\":"<<advance_wall_s
            <<",\"relative_mass_error\":"<<std::abs(d.mass_kg/d.initial_mass_kg-1)
            <<",\"density_error\":"<<d.max_relative_density_error<<",\"max_speed\":"<<d.max_speed_m_s
            <<",\"max_acceleration\":"<<d.max_acceleration_m_s2<<",\"max_mach\":"<<d.max_mach
            <<",\"max_shift_speed_m_s\":"<<s.last_shift_speed<<",\"max_shift_speed_seen_m_s\":"<<s.max_shift_speed_seen
            <<",\"minimum_pair_spacing_ratio\":"<<pairs.minimum_spacing_ratio<<",\"close_pair_particles\":"<<pairs.close_particles<<",\"coincident_pairs\":"<<pairs.coincident_pairs
            <<",\"center_of_mass_error_m\":"<<std::sqrt(com_error)<<",\"momentum_error_kg_m_s\":"<<std::sqrt(momentum_error)
            <<",\"center_of_mass_displacement_m\":"<<std::sqrt(com_displacement)<<",\"max_particle_displacement_m\":"<<max_displacement
            <<",\"relative_rms_radius_change\":"<<std::sqrt(radius2/written/initial_radius2)-1
            <<",\"min_y_m\":"<<min_y<<",\"particles_below_last_baffle\":"<<below_last
            <<",\"rms_radius_m\":"<<std::sqrt(radius2/written)<<",\"interior_pressure_Pa\":"<<(interior_n?interior_p/interior_n:0)
            <<",\"laplace_pressure_Pa\":"<<(2*c.surface_tension_N_m/c.droplet_radius_m)
            <<",\"min_pressure_Pa\":"<<d.min_pressure_Pa<<",\"max_pressure_Pa\":"<<d.max_pressure_Pa
            <<",\"first_warning_time_s\":"<<s.first_warning_time_s<<",\"first_warning_flags\":"<<s.first_warning_flags
            <<",\"first_warning_density\":"<<s.first_warning_density<<",\"first_warning_position\":["<<s.first_warning_position.x<<','<<s.first_warning_position.y<<','<<s.first_warning_position.z<<']'
            <<",\"sample_fnv1a64\":\""<<std::hex<<sample_hash<<std::dec<<"\",\"flags\":"<<d.status_flags<<"}\n";
        require(std::abs(d.mass_kg/d.initial_mass_kg-1)<1e-12,"mass conservation gate failed");
        if(name=="freefall"||name=="freefall_boost") {require(std::sqrt(com_error)<1e-6,"free fall position gate failed");require(std::sqrt(momentum_error)<1e-7,"free fall momentum gate failed");}
        if(name=="momentum") require(std::sqrt(momentum_error)<1e-7,"isolated momentum gate failed");
        if(name=="transport_momentum") {
            require(s.max_shift_speed_seen>1e-5,"transport momentum fixture did not exercise redistribution");
            require(std::sqrt(momentum_error)<1e-7,"nonuniform transport momentum drift exceeds1e-7 kg m/s");
            require(d.status_flags==0,"nonuniform transport fixture has a numerical warning");
        }
        if(name=="hydrostatic") {require(d.max_speed_m_s<.01,"hydrostatic speed gate failed");require(max_displacement<.25*c.spacing_m,"hydrostatic displacement gate failed");}
        if(name=="laplace"||name=="catalog_capillary") {
            require(interior_n>0,"Laplace interior has no samples");
            require(std::abs(interior_p/interior_n/(2*c.surface_tension_N_m/c.droplet_radius_m)-1)<.1,"Laplace pressure error exceeds10%");
            require(d.max_speed_m_s<.005,"static capillary current exceeds .005 m/s");
            require(std::abs(std::sqrt(radius2/written/initial_radius2)-1)<.005,"static drop RMS shape drift exceeds .5%");
            require(std::sqrt(momentum_error)<1e-7,"static capillary resultant momentum exceeds1e-7 kg m/s");
            require((d.status_flags&CURVATURE_UNRESOLVED)==0,"unresolved curvature invalidates Laplace gate");
        }
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
#endif
