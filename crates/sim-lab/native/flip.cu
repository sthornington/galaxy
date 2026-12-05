#include "flip.h"
#include <type_traits>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Production and the validation harness share these feature guards. Legacy
// test-build aliases preserve reproduction of the frozen experimental binaries.
#if defined(LAB_FLIP_TEST_APIC) && !defined(LAB_FLIP_APIC)
#define LAB_FLIP_APIC 1
#endif
#if defined(LAB_FLIP_TEST_RT0_ADVECTION) && !defined(LAB_FLIP_RT0_ADVECTION)
#define LAB_FLIP_RT0_ADVECTION 1
#endif
#if defined(LAB_FLIP_TEST_OCCUPIED_SURFACE) && !defined(LAB_FLIP_OCCUPIED_SURFACE)
#define LAB_FLIP_OCCUPIED_SURFACE 1
#endif
#if defined(LAB_FLIP_TEST_GRID_CFL_HINT) && !defined(LAB_FLIP_GRID_CFL_HINT)
#define LAB_FLIP_GRID_CFL_HINT 1
#endif
#if defined(LAB_FLIP_TEST_PCG_GRAPH) && !defined(LAB_FLIP_PCG_GRAPH)
#define LAB_FLIP_PCG_GRAPH 1
#endif
#if defined(LAB_FLIP_TEST_P2G_WARP) && !defined(LAB_FLIP_P2G_WARP)
#define LAB_FLIP_P2G_WARP 1
#endif
#if defined(LAB_FLIP_TEST_CACHE_ONLY) && !defined(LAB_FLIP_CACHE_ONLY)
#define LAB_FLIP_CACHE_ONLY 1
#endif
#if defined(LAB_FLIP_TEST_MULTIGRID) && !defined(LAB_FLIP_MULTIGRID)
#define LAB_FLIP_MULTIGRID 1
#endif
#if defined(LAB_FLIP_TEST_WALL_REDUCTION) && !defined(LAB_FLIP_WALL_REDUCTION)
#define LAB_FLIP_WALL_REDUCTION 1
#endif

#if defined(LAB_FLIP_PCG_GRAPH) && !defined(LAB_FLIP_APIC)
#error "LAB_FLIP_PCG_GRAPH requires LAB_FLIP_APIC"
#endif
#if defined(LAB_FLIP_GRID_CFL_HINT) && !defined(LAB_FLIP_APIC)
#error "LAB_FLIP_GRID_CFL_HINT requires LAB_FLIP_APIC"
#endif
#if defined(LAB_FLIP_MULTIGRID) && !defined(LAB_FLIP_APIC)
#error "LAB_FLIP_MULTIGRID requires LAB_FLIP_APIC"
#endif
#if defined(LAB_FLIP_P2G_WARP) && !defined(LAB_FLIP_APIC)
#error "LAB_FLIP_P2G_WARP requires LAB_FLIP_APIC"
#endif
#if defined(LAB_FLIP_CACHE_ONLY) && !defined(LAB_FLIP_APIC)
#error "LAB_FLIP_CACHE_ONLY requires LAB_FLIP_APIC"
#endif

namespace {
constexpr unsigned BLOCK=128, MAX_CELLS=2000000, MAX_PARTICLES=4000000;
constexpr unsigned NONE=~0u;
static_assert(sizeof(LabFlipConfig)==256,"FLIP configuration ABI");
static_assert(sizeof(LabFlipDiagnostics)==448,"FLIP diagnostic ABI");
static_assert(offsetof(LabFlipDiagnostics,time_s)==80,"FLIP diagnostic prefix");
static_assert(offsetof(LabFlipConfig,surface_tension_n_m)==248,"FLIP capillary configuration tail");
static_assert(offsetof(LabFlipDiagnostics,interface_cells)==328,"FLIP capillary diagnostic tail");
static_assert(offsetof(LabFlipDiagnostics,interface_volume_m3)==344,"FLIP level-set diagnostic tail");
static_assert(offsetof(LabFlipDiagnostics,pls_negative_escaped)==368,"FLIP PLS diagnostic tail");
static_assert(offsetof(LabFlipDiagnostics,pls_correction_volume_change_m3)==416,"FLIP PLS geometry diagnostic tail");
static_assert(offsetof(LabFlipDiagnostics,curvature_estimator_disagreement_cells)==440,"FLIP curvature disagreement tail");
struct V { float x,y,z; };
__host__ __device__ V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__host__ __device__ V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__host__ __device__ V operator*(V a,float b){return {a.x*b,a.y*b,a.z*b};}
__host__ __device__ float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__host__ __device__ float component(V a,int d){return d==0?a.x:d==1?a.y:a.z;}
__host__ __device__ V axis_vector(int d,float a){return {d==0?a:0,d==1?a:0,d==2?a:0};}
struct Box {V lo,hi;};
struct Particle {V x,v;float pressure;};
#include "liquid_impulse.cuh"
struct Affine {V row[3];};
#if defined(LAB_FLIP_APIC)
// Full quadratic support can fold around a solid corner into an air node
// beyond the four-layer trilinear band. The stock second-baffle regression
// needs five OPEN-face graph hops; six layers provide a larger bounded band.
// Missing support remains a hard error, not a zero-valued ghost or a clamp.
constexpr unsigned VELOCITY_EXTRAPOLATION_LAYERS=6;
#else
constexpr unsigned VELOCITY_EXTRAPOLATION_LAYERS=4;
#endif
struct NodeProbe {unsigned reason,component;int original[3],mapped[3];};
struct FailureProbe {unsigned id,reasons,fluid,face_valid_mask;Particle source,target;V midpoint;int cell[3];float fraction;NodeProbe apic_node;};
struct Params {
    int nx,ny,nz;unsigned nc,nf,np,nboxes;float h,rho,nu,beta;V gravity,domain,transfer_reference;Box boxes[4];
};
struct Fields {
    float *fraction,*velocity,*old_velocity,*face_weight,*work_velocity,*advection_start;
    unsigned char *solid,*fluid,*valid,*work_valid,*old_valid,*advection_valid;
    unsigned *parent,*has_air,*flags,*occupied;
    double *pressure,*diagonal,*rhs,*residual,*z,*search,*product,*component_sum,*component_abs;
    unsigned long long* advection_air_count;
    unsigned* unsupported_reasons;FailureProbe* failure_probe;
    const Affine* affine;Affine* next_affine;
    const unsigned* apic_map=nullptr;
    bool capillary_spray=false;
};
struct Scalar {double rz,denom,rr,bb,beta,alpha;unsigned converged,invalid,iterations,pad;};
struct Reduction {double a,b,c;};
struct AddReduction {__device__ Reduction operator()(Reduction a,Reduction b)const{return {a.a+b.a,a.b+b.b,a.c+b.c};}};
struct Stats {
    double mass,px,py,pz,mx,my,mz,energy,deposited,reconstructed,div2;
    float max_speed,max_fraction,max_div,max_wall,min_pressure,max_pressure;
    unsigned active,invalid;unsigned long long collisions;
};
struct AddStats {
    __device__ Stats operator()(Stats a,Stats b)const {
        return {a.mass+b.mass,a.px+b.px,a.py+b.py,a.pz+b.pz,a.mx+b.mx,a.my+b.my,a.mz+b.mz,
            a.energy+b.energy,a.deposited+b.deposited,a.reconstructed+b.reconstructed,a.div2+b.div2,
            fmaxf(a.max_speed,b.max_speed),fmaxf(a.max_fraction,b.max_fraction),fmaxf(a.max_div,b.max_div),
            fmaxf(a.max_wall,b.max_wall),fminf(a.min_pressure,b.min_pressure),fmaxf(a.max_pressure,b.max_pressure),
            a.active+b.active,a.invalid|b.invalid,a.collisions+b.collisions};
    }
};
__host__ __device__ Stats empty_stats(){Stats s{};s.min_pressure=INFINITY;s.max_pressure=-INFINITY;return s;}
void require(bool okay,const char* message){if(!okay)throw std::runtime_error(message);}
void check(cudaError_t code,const char* operation){if(code!=cudaSuccess)throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(code));}
int failure(char* out,size_t cap,const char* message)noexcept{if(out&&cap)std::snprintf(out,cap,"%s",message);return 1;}
template<class T>struct Buffer {
    T* p=nullptr;size_t count=0;
    void alloc(size_t n){require(n<=SIZE_MAX/sizeof(T),"FLIP allocation overflow");count=n;check(cudaMalloc(&p,n*sizeof(T)),"allocate FLIP buffer");}
    ~Buffer(){cudaFree(p);}
    Buffer()=default;Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
struct Stream {cudaStream_t value=nullptr;~Stream(){if(value){cudaStreamSynchronize(value);cudaStreamDestroy(value);}}operator cudaStream_t()const{return value;}};
#if defined(LAB_FLIP_PCG_GRAPH)
struct PcgIterationGraph {
    cudaGraph_t graph=nullptr;cudaGraphExec_t executable=nullptr;cudaStream_t stream=nullptr;
    PcgIterationGraph()=default;PcgIterationGraph(const PcgIterationGraph&)=delete;PcgIterationGraph& operator=(const PcgIterationGraph&)=delete;
    ~PcgIterationGraph(){
        // Solver declares this member after all device buffers: drain work
        // before its graph and then those buffers and the stream are released.
        if(stream)cudaStreamSynchronize(stream);
        if(executable)cudaGraphExecDestroy(executable);
        if(graph)cudaGraphDestroy(graph);
    }
    template<class Launch>void launch_eight(cudaStream_t solver_stream,Launch kernels){
        if(!executable){
            cudaGraph_t captured=nullptr;cudaGraphExec_t instance=nullptr;bool capturing=false;
            try{
                check(cudaStreamBeginCapture(solver_stream,cudaStreamCaptureModeThreadLocal),"begin FLIP PCG graph capture");capturing=true;
                kernels();check(cudaGetLastError(),"capture FLIP PCG kernels");
                cudaError_t ended=cudaStreamEndCapture(solver_stream,&captured);capturing=false;
                check(ended,"end FLIP PCG graph capture");
                check(cudaGraphInstantiate(&instance,captured,0),"instantiate FLIP PCG graph");
            }catch(...){
                // Even an invalidated capture must be ended before the stream
                // can be destroyed. Preserve the original exception on cleanup.
                if(capturing){cudaGraph_t abandoned=nullptr;cudaStreamEndCapture(solver_stream,&abandoned);if(abandoned)cudaGraphDestroy(abandoned);}
                if(instance)cudaGraphExecDestroy(instance);
                if(captured)cudaGraphDestroy(captured);
                throw;
            }
            graph=captured;executable=instance;stream=solver_stream;
        }
        require(stream==solver_stream,"FLIP PCG graph cannot move between streams");
        // Capture records work without executing it. This launch performs the
        // first chunk as well as each later chunk; there is no warm-up solve.
        check(cudaGraphLaunch(executable,solver_stream),"launch FLIP PCG graph");
    }
};
#endif
__host__ __device__ bool in_box(V x,Box b){return x.x>=b.lo.x&&x.y>=b.lo.y&&x.z>=b.lo.z&&x.x<b.hi.x&&x.y<b.hi.y&&x.z<b.hi.z;}
__device__ bool finite_v(V x){return isfinite(x.x)&&isfinite(x.y)&&isfinite(x.z);}
__host__ __device__ unsigned cell(int x,int y,int z,Params p){return unsigned(x+p.nx*(y+p.ny*z));}
__host__ __device__ unsigned face(int x,int y,int z,Params p){return unsigned(x+(p.nx+1)*(y+(p.ny+1)*z));}
__host__ __device__ bool cell_inside(int x,int y,int z,Params p){return x>=0&&y>=0&&z>=0&&x<p.nx&&y<p.ny&&z<p.nz;}
__device__ void cell_coords(unsigned i,Params p,int& x,int& y,int& z){x=int(i%p.nx);i/=p.nx;y=int(i%p.ny);z=int(i/p.ny);}
__device__ void face_coords(unsigned i,Params p,int& x,int& y,int& z){x=int(i%(p.nx+1));i/=p.nx+1;y=int(i%(p.ny+1));z=int(i/(p.ny+1));}
__device__ bool face_cells(unsigned i,int d,Params p,unsigned& lo,unsigned& hi){
    int x,y,z;face_coords(i,p,x,y,z);int lx=x-(d==0),ly=y-(d==1),lz=z-(d==2);
    if(!cell_inside(lx,ly,lz,p)||!cell_inside(x,y,z,p))return false;
    lo=cell(lx,ly,lz,p);hi=cell(x,y,z,p);return true;
}
__device__ bool open_face(unsigned i,int d,Params p,Fields f){unsigned a,b;return face_cells(i,d,p,a,b)&&!f.solid[a]&&!f.solid[b];}
__device__ float tent(float t){return fmaxf(0,1-fabsf(t));}
#if defined(LAB_FLIP_APIC)
__device__ float quadratic(float t){t=fabsf(t);return t<=.5f?.75f-t*t:t<1.5f?.5f*(1.5f-t)*(1.5f-t):0;}
__device__ bool map_apic_node(int,int,int,int,Params,Fields,unsigned&,float&,bool&);
#endif
__global__ void make_solids(Params p,Fields f){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    int x,y,z;cell_coords(i,p,x,y,z);V point{(x+.5f)*p.h,(y+.5f)*p.h,(z+.5f)*p.h};
    bool solid=false;for(unsigned k=0;k<p.nboxes;k++)solid|=in_box(point,p.boxes[k]);f.solid[i]=solid;
}
#if defined(LAB_FLIP_APIC)
__device__ bool interior_apic_stencil(int x,int y,int z,Params p){
    return p.nboxes==0&&x>0&&y>0&&z>0&&x+2<p.nx&&y+2<p.ny&&z+2<p.nz;
}
#endif
#if defined(LAB_FLIP_P2G_WARP)
__device__ void apic_warp_deposit(Fields f,unsigned node,float weight,float momentum){
    // Only lanes reaching this same node-loop iteration participate. Fixed
    // walls, zero weights, final partial warps and failed mappings may have
    // removed arbitrary lanes. Never name those lanes in a sync/shuffle mask.
    unsigned active=__activemask(),peers=__match_any_sync(active,node);
    unsigned lane=threadIdx.x&31u,rank=__popc(peers&((1u<<lane)-1u)),size=__popc(peers);
    for(unsigned offset=1;offset<size;offset*=2){
        unsigned partner_rank=rank+offset;
        // __fns maps a compact subgroup rank back to its physical lane (the
        // same primitive used by CUDA coalesced_group::shfl). Inactive source
        // ranks shuffle from self, and are never accumulated.
        unsigned source=partner_rank<size?__fns(peers,0,int(partner_rank+1)):lane;
        float other_weight=__shfl_sync(peers,weight,source),other_momentum=__shfl_sync(peers,momentum,source);
        if((rank&(2*offset-1u))==0&&partner_rank<size){weight+=other_weight;momentum+=other_momentum;}
    }
    if(rank==0){atomicAdd(f.face_weight+node,weight);atomicAdd(f.velocity+node,momentum);}
}
// Inside the tank all 27 stencil offsets preserve the same partition of
// warp lanes. Compute the shuffle partners once for that staggered stencil.
__device__ void apic_interior_stencil(Params p,Fields f,int d,int ix,int iy,int iz,V s,V affine,float velocity){
    const unsigned base=face(ix,iy,iz,p)+d*p.nf;
    const unsigned peers=__match_any_sync(__activemask(),base),lane=threadIdx.x%32;
    const unsigned rank=__popc(peers&((1u<<lane)-1u)),size=__popc(peers);
    unsigned partners=0,additions=0,stages=0;
    for(unsigned offset=1;offset<size;offset*=2,stages++){
        const unsigned other=rank+offset;
        const unsigned source=other<size?__fns(peers,0,int(other+1)):lane;
        partners|=source<<(5*stages);
        if(other<size&&(rank&(2*offset-1u))==0)additions|=1u<<stages;
    }
    float wx[3],wy[3],wz[3];
    #pragma unroll
    for(int i=0;i<3;i++){
        wx[i]=quadratic(s.x-(ix+i));wy[i]=quadratic(s.y-(iy+i));wz[i]=quadratic(s.z-(iz+i));
    }
    for(int z=0;z<3;z++)for(int y=0;y<3;y++)for(int x=0;x<3;x++){
        const unsigned node=base+x+(p.nx+1)*(y+(p.ny+1)*z);
        V r{(ix+x-s.x)*p.h,(iy+y-s.y)*p.h,(iz+z-s.z)*p.h};
        float weight=wx[x]*wy[y]*wz[z];
        float momentum=weight==0?0:weight*((velocity+dot(affine,r))-component(p.transfer_reference,d));
        for(unsigned stage=0;stage<stages;stage++){
            const unsigned source=(partners>>(5*stage))&31u;
            float w=__shfl_sync(peers,weight,source),m=__shfl_sync(peers,momentum,source);
            if(additions&(1u<<stage)){weight+=w;momentum+=m;}
        }
        if(rank==0&&weight>0){atomicAdd(f.face_weight+node,weight);atomicAdd(f.velocity+node,momentum);}
    }
}
#endif
// Normalizing the cell-center scatter over non-solid support preserves the
// deposited marker volume, including markers next to a closed wall. Clamping
// is ONLY for a separately reported geometric reconstruction, never inventory.
template<bool VelocityTransfer, bool GeometryTransfer = true>
__global__ void scatter(Params p,Fields f,const Particle* particles,float marker_volume){
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=p.np)return;Particle a=particles[id];
    if constexpr (GeometryTransfer) {
        int material_x=int(floorf(a.x.x/p.h)),material_y=int(floorf(a.x.y/p.h)),material_z=int(floorf(a.x.z/p.h));
        if(!cell_inside(material_x,material_y,material_z,p)){atomicOr(f.flags,LAB_FLIP_OUTSIDE_GRID);return;}
        unsigned material_cell=cell(material_x,material_y,material_z,p);
        if(f.solid[material_cell]){atomicOr(f.flags,LAB_FLIP_WALL_PENETRATION);return;}
        atomicExch(f.occupied+material_cell,1u);
        V q=a.x*(1/p.h)-V{.5f,.5f,.5f};int bx=int(floorf(q.x)),by=int(floorf(q.y)),bz=int(floorf(q.z));
        float sum=0;
        for(int z=bz;z<=bz+1;z++)for(int y=by;y<=by+1;y++)for(int x=bx;x<=bx+1;x++)
            if(cell_inside(x,y,z,p)&&!f.solid[cell(x,y,z,p)])sum+=tent(q.x-x)*tent(q.y-y)*tent(q.z-z);
        if(!(sum>0)||!finite_v(a.x)||!finite_v(a.v)){atomicOr(f.flags,LAB_FLIP_INVALID_STATE);return;}
        float volume_scale=marker_volume/(p.h*p.h*p.h*sum);
        for(int z=bz;z<=bz+1;z++)for(int y=by;y<=by+1;y++)for(int x=bx;x<=bx+1;x++)
            if(cell_inside(x,y,z,p)&&!f.solid[cell(x,y,z,p)])atomicAdd(f.fraction+cell(x,y,z,p),volume_scale*tent(q.x-x)*tent(q.y-y)*tent(q.z-z));
    }
    if constexpr (!VelocityTransfer) return;
    for(int d=0;d<3;d++){
        V s=a.x*(1/p.h)-V{d==0?0:.5f,d==1?0:.5f,d==2?0:.5f};
#if defined(LAB_FLIP_APIC)
        int ix=int(floorf(s.x+.5f))-1,iy=int(floorf(s.y+.5f))-1,iz=int(floorf(s.z+.5f))-1;
        // Every face in an interior stencil of an empty rectangular tank maps to itself.
        const bool interior=interior_apic_stencil(ix,iy,iz,p);
        const V affine_row=f.affine[id].row[d];
#if defined(LAB_FLIP_P2G_WARP)
        if(interior){apic_interior_stencil(p,f,d,ix,iy,iz,s,affine_row,component(a.v,d));continue;}
#endif
        for(int z=iz;z<=iz+2;z++)for(int y=iy;y<=iy+2;y++)for(int x=ix;x<=ix+2;x++){
            float w=quadratic(s.x-x)*quadratic(s.y-y)*quadratic(s.z-z);if(w==0)continue;
            unsigned j=0;float sign=1;bool fixed=false;
            if(interior) j=face(x,y,z,p)+d*p.nf;
            else if(!map_apic_node(x,y,z,d,p,f,j,sign,fixed)){atomicOr(f.flags,LAB_FLIP_UNSUPPORTED_CELL);continue;}
            if(fixed)continue; // prescribed-zero DOF: the wall absorbs its impulse
            V r={(x-s.x)*p.h,(y-s.y)*p.h,(z-s.z)*p.h};
            float momentum=component(a.v,d)+dot(affine_row,r);
            // Subtract a common velocity AFTER the signed wall fold. Mass and
            // momentum atomics need not serialize in the same order; constant
            // fields still deposit exact zero residual instead of two rounded
            // sums whose ratio can manufacture a velocity perturbation.
#if defined(LAB_FLIP_P2G_WARP)
            apic_warp_deposit(f,j,w,w*(sign*momentum-component(p.transfer_reference,d)));
#else
            atomicAdd(f.face_weight+j,w);atomicAdd(f.velocity+j,w*(sign*momentum-component(p.transfer_reference,d)));
#endif
        }
#else
        int ix=int(floorf(s.x)),iy=int(floorf(s.y)),iz=int(floorf(s.z));
        for(int z=iz;z<=iz+1;z++)for(int y=iy;y<=iy+1;y++)for(int x=ix;x<=ix+1;x++){
            if(x<0||y<0||z<0||x>p.nx||y>p.ny||z>p.nz)continue;
            unsigned j=face(x,y,z,p)+d*p.nf;float w=tent(s.x-x)*tent(s.y-y)*tent(s.z-z);
            atomicAdd(f.face_weight+j,w);atomicAdd(f.velocity+j,w*component(a.v,d));
        }
#endif
    }
}
__global__ void classify(Params p,Fields f,const float* phi){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
#if defined(LAB_FLIP_OCCUPIED_SURFACE)
    // A negative level-set sample represents bulk liquid. Retain marker cells
    // sharing a trilinear patch with that liquid as the occupied surface layer.
    // Detached subcell spray still carries mass and momentum, but cannot define
    // a pressure jump at a surface crossing that the grid does not resolve.
    bool liquid=f.occupied[i]!=0;
    if(phi){
        liquid=phi[i]<=0;
        if(!liquid&&f.occupied[i]){
            int x,y,z;cell_coords(i,p,x,y,z);
            for(int dz=-1;dz<=1&&!liquid;dz++)
                for(int dy=-1;dy<=1&&!liquid;dy++)
                    for(int dx=-1;dx<=1&&!liquid;dx++){
                        const int xx=x+dx,yy=y+dy,zz=z+dz;
                        liquid=cell_inside(xx,yy,zz,p)&&phi[cell(xx,yy,zz,p)]<=0;
                    }
        }
    }
    f.fluid[i]=!f.solid[i]&&liquid;
#else
    f.fluid[i]=!f.solid[i]&&f.fraction[i]>.5f;
#endif
    f.parent[i]=f.fluid[i]?i:NONE;
    f.has_air[i]=0;f.component_sum[i]=0;f.component_abs[i]=0;
}
__global__ void normalize_faces(Params p,Fields f){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=3*p.nf)return;
    unsigned local=i%p.nf;int d=int(i/p.nf);
    bool open=open_face(local,d,p,f);float w=f.face_weight[i];
    f.velocity[i]=open&&w>1e-15f?f.velocity[i]/w:0;
#if defined(LAB_FLIP_APIC)
    if(open&&w>1e-15f)f.velocity[i]+=component(p.transfer_reference,d);
#endif
    f.valid[i]=!open||w>1e-15f;
}
// Synchronous one-layer extrapolation; never read the layer being written.
__global__ void extrapolate(Params p,Fields f,const float* input,const unsigned char* valid,float* output,unsigned char* output_valid){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=3*p.nf)return;
    output[i]=input[i];output_valid[i]=valid[i];if(valid[i])return;
    unsigned local=i%p.nf;int d=int(i/p.nf),x,y,z;face_coords(local,p,x,y,z);float sum=0;unsigned count=0;
    for(int axis=0;axis<3;axis++)for(int sign=-1;sign<=1;sign+=2){
        int xx=x+(axis==0)*sign,yy=y+(axis==1)*sign,zz=z+(axis==2)*sign;
        if(xx<0||yy<0||zz<0||xx>p.nx||yy>p.ny||zz>p.nz)continue;
        unsigned j=face(xx,yy,zz,p)+d*p.nf;
        if(valid[j]&&open_face(j%p.nf,d,p,f)){sum+=input[j];count++;}
    }
    if(count){output[i]=sum/count;output_valid[i]=1;}
}
// In an unobstructed tank the open faces for each velocity component form a
// rectangular lattice. Three separable Manhattan-distance sweeps give the
// exact layer in the existing six-neighbour synchronous extrapolation.
__global__ void velocity_distance_lines(Params p,Fields f,unsigned* distance,int axis,unsigned unreachable){
    const unsigned dims[]={unsigned(p.nx+1),unsigned(p.ny+1),unsigned(p.nz+1)};
    const unsigned length=dims[axis],lines=p.nf/length;
    unsigned thread=blockIdx.x*blockDim.x+threadIdx.x;if(thread>=3*lines)return;
    const unsigned component=thread/lines,line=thread%lines;
    const unsigned stride=axis==0?1:(axis==1?dims[0]:dims[0]*dims[1]);
    const unsigned base=component*p.nf+(line/stride)*stride*length+line%stride;
    unsigned nearest=unreachable;
    for(unsigned k=0;k<length;k++){
        unsigned i=base+k*stride;
        unsigned previous=axis==0?(f.valid[i]&&open_face(i%p.nf,component,p,f)?0:unreachable):distance[i];
        nearest=min(previous,nearest+1);distance[i]=nearest;
    }
    for(unsigned k=length-1;k>0;k--){
        unsigned i=base+(k-1)*stride;
        nearest=min(distance[i],nearest+1);distance[i]=nearest;
    }
}
// Count then group unresolved open faces by layer. Each face appears once.
template<bool Group>
__global__ void velocity_layer_indices(Params p,Fields f,const unsigned* distance,unsigned limit,unsigned* counts,unsigned* indices){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=3*p.nf||f.valid[i])return;
    unsigned layer=distance[i];
    if(layer>limit||!open_face(i%p.nf,i/p.nf,p,f))return;
    unsigned slot=atomicAdd(counts+layer,1u);
    if constexpr(Group)indices[slot]=i;
}
__global__ void extend_velocity_layer(Params p,Fields f,const unsigned* distance,const unsigned* indices,unsigned count,unsigned layer){
    unsigned index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=count)return;
    unsigned i=indices[index],component=i/p.nf,local=i%p.nf;
    int x,y,z;face_coords(local,p,x,y,z);float end_sum=0,start_sum=0;unsigned donors=0;
    for(int axis=0;axis<3;axis++)for(int sign=-1;sign<=1;sign+=2){
        int xx=x+(axis==0)*sign,yy=y+(axis==1)*sign,zz=z+(axis==2)*sign;
        if(xx<0||yy<0||zz<0||xx>p.nx||yy>p.ny||zz>p.nz)continue;
        unsigned node=face(xx,yy,zz,p),j=node+component*p.nf;
        if(distance[j]<layer&&open_face(node,component,p,f)){
            end_sum+=f.velocity[j];start_sum+=f.advection_start[j];donors++;
        }
    }
    if(!donors){atomicOr(f.flags,LAB_FLIP_INVALID_STATE);return;}
    f.velocity[i]=end_sum/donors;f.advection_start[i]=start_sum/donors;
    f.valid[i]=1;f.advection_valid[i]=1;
}
// Called only for open faces with air on both sides. A marker-only cell
// deposits actual APIC momentum. Carry that velocity and its gravity impulse
// through projection, and let extrapolation fill the remaining air faces.
__device__ bool spray_face(unsigned i,unsigned a,unsigned b,Fields f){
    return f.capillary_spray&&(f.occupied[a]||f.occupied[b])&&f.face_weight[i]>1e-15f;
}
__global__ void apply_body_forces(Params p,Fields f,float dt){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=3*p.nf)return;
    int d=int(i/p.nf);unsigned local=i%p.nf,a,b;
    if(!face_cells(local,d,p,a,b)||f.solid[a]||f.solid[b]){f.work_velocity[i]=0;return;}
    if(!f.fluid[a]&&!f.fluid[b]){
        f.work_velocity[i]=f.velocity[i];
        if(spray_face(i,a,b,f))f.work_velocity[i]+=dt*component(p.gravity,d);
        return;
    }
    int x,y,z;face_coords(local,p,x,y,z);float u=f.velocity[i],lap=0;
    for(int axis=0;axis<3;axis++)for(int sign=-1;sign<=1;sign+=2){
        int xx=x+(axis==0)*sign,yy=y+(axis==1)*sign,zz=z+(axis==2)*sign;
        float neighbor=u;
        if(xx>=0&&yy>=0&&zz>=0&&xx<=p.nx&&yy<=p.ny&&zz<=p.nz){
            unsigned j=face(xx,yy,zz,p);unsigned ca,cb;
            if(face_cells(j,d,p,ca,cb)&&!f.solid[ca]&&!f.solid[cb]){
                if(f.fluid[ca]||f.fluid[cb])neighbor=f.velocity[j+d*p.nf]; // zero normal derivative at air
            }else neighbor=axis==d?0:-u; // wall-normal face / half-way no-slip tangential ghost
        }else neighbor=axis==d?0:-u;
        lap+=neighbor-u;
    }
    f.work_velocity[i]=u+dt*(component(p.gravity,d)+p.nu*lap/(p.h*p.h));
}
__device__ unsigned root_of(unsigned x,const unsigned* parent){while(parent[x]!=x)x=parent[x];return x;}
__device__ void unite(unsigned a,unsigned b,unsigned* parent){
    for(;;){a=root_of(a,parent);b=root_of(b,parent);if(a==b)return;unsigned high=max(a,b),low=min(a,b);if(atomicCAS(parent+high,high,low)==high)return;}
}
__global__ void connect_cells(Params p,Fields f){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc||!f.fluid[i])return;
    int x,y,z;cell_coords(i,p,x,y,z);
    if(x+1<p.nx&&f.fluid[i+1])unite(i,i+1,f.parent);
    if(y+1<p.ny&&f.fluid[i+p.nx])unite(i,i+p.nx,f.parent);
    if(z+1<p.nz&&f.fluid[i+p.nx*p.ny])unite(i,i+p.nx*p.ny,f.parent);
}
__global__ void label_components(Params p,Fields f){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc||!f.fluid[i])return;
    unsigned root=root_of(i,f.parent);f.parent[i]=root;
    int x,y,z;cell_coords(i,p,x,y,z);
    for(int d=0;d<3;d++)for(int s=-1;s<=1;s+=2){
        int xx=x+(d==0)*s,yy=y+(d==1)*s,zz=z+(d==2)*s;if(!cell_inside(xx,yy,zz,p))continue;
        unsigned j=cell(xx,yy,zz,p);if(!f.solid[j]&&!f.fluid[j])atomicOr(f.has_air+root,1u);
    }
}
__device__ bool pinned(unsigned i,Fields f){return f.parent[i]==i&&!f.has_air[i];}
__device__ double theta(unsigned fluid,unsigned air,Fields f){
#if defined(LAB_FLIP_OCCUPIED_SURFACE)
    return .5;
#else
    // phi=(.5-fraction)*h. Retain a small explicit subcell conditioning floor;
    // use precisely this fraction in both matrix and corrected face gradient.
    double inside=double(f.fraction[fluid])-.5,outside=.5-double(f.fraction[air]);
    return fmax(1e-3,inside/(inside+outside));
#endif
}
__device__ double divergence(unsigned i,Params p,Fields f){
    int x,y,z;cell_coords(i,p,x,y,z);double sum=0;
    sum+=double(f.velocity[face(x+1,y,z,p)])-double(f.velocity[face(x,y,z,p)]);
    sum+=double(f.velocity[p.nf+face(x,y+1,z,p)])-double(f.velocity[p.nf+face(x,y,z,p)]);
    sum+=double(f.velocity[2*p.nf+face(x,y,z+1,p)])-double(f.velocity[2*p.nf+face(x,y,z,p)]);
    return sum/p.h;
}
// Only an enclosed component has a pressure gauge and a compatibility
// constraint. Open components can exchange flux at the free surface.
__device__ void add_closed_component_rhs(unsigned i,double b,Fields f){
    unsigned root=f.parent[i];
    if(!f.has_air[root]){
        atomicAdd(f.component_sum+root,b);
        atomicAdd(f.component_abs+root,fabs(b));
    }
}
__global__ void assemble(Params p,Fields f,double dt){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    f.pressure[i]=0;f.diagonal[i]=1;f.rhs[i]=0;
    if(!f.fluid[i])return;
    int x,y,z;cell_coords(i,p,x,y,z);double diagonal=0;
    for(int d=0;d<3;d++)for(int sign=-1;sign<=1;sign+=2){
        int xx=x+(d==0)*sign,yy=y+(d==1)*sign,zz=z+(d==2)*sign;if(!cell_inside(xx,yy,zz,p))continue;
        unsigned j=cell(xx,yy,zz,p);if(f.solid[j])continue;diagonal+=f.fluid[j]?1:1/theta(i,j,f);
    }
    double b=-double(p.rho)*p.h*p.h/dt*divergence(i,p,f);
    add_closed_component_rhs(i,b,f);
    if(!pinned(i,f)){f.diagonal[i]=diagonal;f.rhs[i]=b;if(!(diagonal>0))atomicOr(f.flags,LAB_FLIP_UNSUPPORTED_CELL);}
}
__global__ void check_compatibility(Params p,Fields f){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc||!f.fluid[i]||!pinned(i,f))return;
    if(fabs(f.component_sum[i])>1e-9*(f.component_abs[i]+1))atomicOr(f.flags,LAB_FLIP_UNSUPPORTED_CELL);
}
__global__ void apply_matrix(Params p,Fields f,const double* xvalue,double* out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    if(!f.fluid[i]||pinned(i,f)){out[i]=xvalue[i];return;}
    int x,y,z;cell_coords(i,p,x,y,z);double value=f.diagonal[i]*xvalue[i];
    for(int d=0;d<3;d++)for(int sign=-1;sign<=1;sign+=2){
        int xx=x+(d==0)*sign,yy=y+(d==1)*sign,zz=z+(d==2)*sign;if(!cell_inside(xx,yy,zz,p))continue;
        unsigned j=cell(xx,yy,zz,p);if(f.fluid[j]&&!pinned(j,f))value-=xvalue[j];
    }
    out[i]=value;
}
__global__ void initialize_pcg(Params p,Fields f,bool zero_guess){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    f.residual[i]=zero_guess?f.rhs[i]:f.rhs[i]-f.product[i];f.z[i]=f.residual[i]/f.diagonal[i];f.search[i]=f.z[i];
}
// mode0: initialization/true residual; mode1: search.Asearch; mode2: new rz/rr.
__global__ void reduce_pcg(Params p,Fields f,Reduction* block,int mode){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;Reduction value{};
    const bool active=i<p.nc&&f.fluid[i];
    // Most complete blocks are air/solid in a free-surface maze. A uniform
    // block decision may bypass the FP64 tree entirely; every output block
    // is still explicitly written, and all threads agree before returning.
    if(!__syncthreads_or(active)){
        if(!threadIdx.x)block[blockIdx.x]=value;
        return;
    }
    // Inactive rows are identity with exactly zero RHS/search/residual. Avoid
    // spending the GB10's limited FP64 throughput on those known-zero terms.
    if(active){if(mode==1)value.a=f.search[i]*f.product[i];
        else value={f.residual[i]*f.z[i],f.residual[i]*f.residual[i],mode==0?f.rhs[i]*f.rhs[i]:0};}
    __shared__ typename cub::BlockReduce<Reduction,BLOCK>::TempStorage temp;
    value=cub::BlockReduce<Reduction,BLOCK>(temp).Reduce(value,AddReduction{});if(!threadIdx.x)block[blockIdx.x]=value;
}
__global__ void finish_pcg(const Reduction* blocks,unsigned n,Scalar* scalar,int mode,double tolerance){
    if(mode!=0&&(scalar->converged||scalar->invalid))return;
    Reduction value{};for(unsigned i=threadIdx.x;i<n;i+=blockDim.x)value=AddReduction{}(value,blocks[i]);
    __shared__ typename cub::BlockReduce<Reduction,BLOCK>::TempStorage temp;
    value=cub::BlockReduce<Reduction,BLOCK>(temp).Reduce(value,AddReduction{});
    if(threadIdx.x)return;Scalar& s=*scalar;
    if(mode==1){s.denom=value.a;if(!s.converged&&(!(s.denom>0)||!isfinite(s.denom)))s.invalid=1;
        // Identical for every row: one double division per CG iteration, not
        // one per grid cell. Preserve the same arithmetic and convergence gate.
        s.alpha=!s.converged&&!s.invalid?s.rz/s.denom:0;return;}
    if(mode==0){s={value.a,0,value.b,value.c,0,0,0,0,0,0};}
    else if(!s.converged){s.beta=s.rz>0?value.a/s.rz:0;s.rz=value.a;s.rr=value.b;s.iterations++;}
    if(!isfinite(s.rz)||!isfinite(s.rr)||!isfinite(s.bb))s.invalid=1;
    if(s.rr<=tolerance*tolerance*fmax(s.bb,1e-30))s.converged=1;
}
__global__ void update_pcg(Params p,Fields f,const Scalar* scalar){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc||!f.fluid[i]||scalar->converged||scalar->invalid)return;
    double alpha=scalar->alpha;f.pressure[i]+=alpha*f.search[i];f.residual[i]-=alpha*f.product[i];
#if !defined(LAB_FLIP_MULTIGRID)
    f.z[i]=f.residual[i]/f.diagonal[i];
#endif
}
__global__ void update_search(Params p,Fields f,const Scalar* scalar){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc||!f.fluid[i]||scalar->converged||scalar->invalid)return;f.search[i]=f.z[i]+scalar->beta*f.search[i];
}
__global__ void store_force_pressure(unsigned nc,const double* end,const float* begin,float* force){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nc)return;
    const float candidate=float(end[i]-begin[i]);
    force[i]=isfinite(candidate)?candidate:0;
}
__global__ void true_residual(Params p,Fields f){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<p.nc){f.residual[i]=f.rhs[i]-f.product[i];f.z[i]=f.residual[i]/f.diagonal[i];}}
#if defined(LAB_FLIP_MULTIGRID)
#include "flip_multigrid.cuh"
#if defined(LAB_FLIP_OCCUPIED_SURFACE)
__global__ void pcg_search_product(Params p,Fields f,const uint16_t* stencil,const Scalar* state,Reduction* blocks){
    if(state->converged||state->invalid)return;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned row=i<p.nc?stencil[i]:0;
    double dot=0;
    if(row){
        double value=mg_fine_product(i,row,f.search,p.nx,p.nx*p.ny);
        f.product[i]=value;dot=f.search[i]*value;
    }else if(i<p.nc)f.product[i]=f.search[i];
    __shared__ typename cub::BlockReduce<double,BLOCK>::TempStorage temp;
    if(__syncthreads_or(row!=0))dot=cub::BlockReduce<double,BLOCK>(temp).Sum(dot);
    if(threadIdx.x==0)blocks[blockIdx.x]={dot,0,0};
}
#endif
#endif
__global__ void project_faces(Params p,Fields f,double dt){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=3*p.nf)return;
    unsigned local=i%p.nf,a,b;int d=int(i/p.nf);
    if(!face_cells(local,d,p,a,b)||f.solid[a]||f.solid[b]){f.velocity[i]=0;f.valid[i]=1;return;}
    if(!f.fluid[a]&&!f.fluid[b]){f.valid[i]=spray_face(i,a,b,f);return;}
    double gradient=f.pressure[b]-f.pressure[a];
    if(!f.fluid[a])gradient=f.pressure[b]/theta(b,a,f);
    if(!f.fluid[b])gradient=-f.pressure[a]/theta(a,b,f);
    f.velocity[i]=float(double(f.velocity[i])-dt/(double(p.rho)*p.h)*gradient);f.valid[i]=1;
}
#include "flip_capillary.cuh"
__device__ float face_ghost(int x,int y,int z,int d,Params p,Fields f,const float* values,const unsigned char* valid,bool* okay){
    int q[3]={x,y,z},n[3]={p.nx,p.ny,p.nz};float sign=1;
    for(int attempt=0;attempt<6;attempt++){
        // Odd reflection supplies no-slip tangential ghost samples at a
        // half-cell wall offset. Normal components live ON the wall and are0.
        for(int axis=0;axis<3;axis++){
            int maxindex=n[axis]-(axis!=d);
            if(q[axis]<0){q[axis]=-q[axis]-(axis!=d);sign=-sign;}
            if(q[axis]>maxindex){q[axis]=2*n[axis]-q[axis]-(axis!=d);sign=-sign;}
            if(q[axis]<0||q[axis]>maxindex){*okay=false;return 0;}
        }
        V point{(q[0]+(d==0?0:.5f))*p.h,(q[1]+(d==1?0:.5f))*p.h,(q[2]+(d==2?0:.5f))*p.h};
        bool reflected=false;
        for(unsigned k=0;k<p.nboxes;k++)if(in_box(point,p.boxes[k])){
            Box b=p.boxes[k];float nearest=INFINITY;int nearest_axis=0;float boundary=0;
            for(int axis=0;axis<3;axis++)for(int side=0;side<2;side++){
                float plane=component(side?b.hi:b.lo,axis),distance=fabsf(component(point,axis)-plane);
                V mirror=point+axis_vector(axis,2*(plane-component(point,axis)));
                bool exposed=mirror.x>=0&&mirror.y>=0&&mirror.z>=0&&mirror.x<=p.domain.x&&mirror.y<=p.domain.y&&mirror.z<=p.domain.z;
                // A face buried in an exterior wall/another solid cannot supply
                // a fluid ghost sample. Reflecting it merely cycles between
                // two solid regions at a true wall-baffle intersection.
                V probe=mirror+axis_vector(axis,side?1e-4f*p.h:-1e-4f*p.h);
                for(unsigned other=0;other<p.nboxes;other++)if(in_box(probe,p.boxes[other]))exposed=false;
                if(exposed&&distance<nearest){nearest=distance;nearest_axis=axis;boundary=plane;}
            }
            if(!isfinite(nearest)){*okay=false;return 0;}
            if(nearest<1e-4f*p.h)return 0;
            int plane=int(roundf(boundary/p.h));q[nearest_axis]=2*plane-q[nearest_axis]-(nearest_axis!=d);sign=-sign;reflected=true;break;
        }
        if(reflected)continue;
        unsigned index=face(q[0],q[1],q[2],p)+d*p.nf;
        if(!valid[index]){*okay=false;return 0;}return sign*values[index];
    }
    *okay=false;return 0;
}
#if defined(LAB_FLIP_APIC)
// Quadratic APIC uses every original lattice node, including wall ghosts.
// Reduce odd-reflected ghost DOFs to an interior DOF using the SAME mapping
// for signed P2G momentum and G2P velocity. Weights stay unsigned and are never
// truncated/renormalized; affine moments always use ORIGINAL node coordinates.
__device__ bool compute_apic_node(int x,int y,int z,int d,Params p,Fields f,unsigned& index,float& sign,bool& fixed){
    int q[3]={x,y,z},n[3]={p.nx,p.ny,p.nz};sign=1;fixed=false;
    for(int attempt=0;attempt<6;attempt++){
        for(int axis=0;axis<3;axis++){
            int last=n[axis]-(axis!=d);
            if(q[axis]<0){q[axis]=-q[axis]-(axis!=d);sign=-sign;}
            if(q[axis]>last){q[axis]=2*n[axis]-q[axis]-(axis!=d);sign=-sign;}
            if(q[axis]<0||q[axis]>last)return false;
        }
        if(q[d]==0||q[d]==n[d]){fixed=true;return true;}
        V point{(q[0]+(d==0?0:.5f))*p.h,(q[1]+(d==1?0:.5f))*p.h,(q[2]+(d==2?0:.5f))*p.h};
        bool reflected=false;
        for(unsigned k=0;k<p.nboxes;k++)if(in_box(point,p.boxes[k])){
            Box box=p.boxes[k];float nearest=INFINITY;int axis_best=0;float plane_best=0;
            for(int axis=0;axis<3;axis++)for(int side=0;side<2;side++){
                float plane=component(side?box.hi:box.lo,axis),distance=fabsf(component(point,axis)-plane);
                V mirror=point+axis_vector(axis,2*(plane-component(point,axis)));
                bool exposed=mirror.x>=0&&mirror.y>=0&&mirror.z>=0&&mirror.x<=p.domain.x&&mirror.y<=p.domain.y&&mirror.z<=p.domain.z;
                V probe=mirror+axis_vector(axis,side?1e-4f*p.h:-1e-4f*p.h);
                for(unsigned other=0;other<p.nboxes;other++)if(in_box(probe,p.boxes[other]))exposed=false;
                if(exposed&&distance<nearest){nearest=distance;axis_best=axis;plane_best=plane;}
            }
            if(!isfinite(nearest))return false;
            if(nearest<1e-4f*p.h){fixed=true;return true;}
            int plane=int(roundf(plane_best/p.h));q[axis_best]=2*plane-q[axis_best]-(axis_best!=d);sign=-sign;reflected=true;break;
        }
        if(reflected)continue;
        index=face(q[0],q[1],q[2],p)+d*p.nf;
        // A normal face exactly on the upper (half-open) side of a box is
        // outside its box predicate but still a prescribed wall DOF.
        if(!open_face(index%p.nf,d,p,f))fixed=true;
        return true;
    }
    return false;
}
// Static geometry only: this map does not cache velocity, fluid occupancy, or
// extrapolation validity. Preserve even unused early-return outputs so the
// cached and uncached interfaces are interchangeable for diagnostic callers.
constexpr unsigned APIC_MAP_INDEX=0x0fffffffu,APIC_MAP_UNCHANGED=0x10000000u;
constexpr unsigned APIC_MAP_INVALID=0x20000000u,APIC_MAP_FIXED=0x40000000u,APIC_MAP_NEGATIVE=0x80000000u;
__host__ __device__ unsigned apic_map_nodes(Params p){return unsigned(uint64_t(p.nx+3)*(p.ny+3)*(p.nz+3));}
__device__ unsigned apic_map_offset(int x,int y,int z,int d,Params p){
    return unsigned(x+1)+unsigned(p.nx+3)*(unsigned(y+1)+unsigned(p.ny+3)*unsigned(z+1))+unsigned(d)*apic_map_nodes(p);
}
__device__ void apic_map_coords(unsigned entry,Params p,int& x,int& y,int& z,int& d){
    unsigned nodes=apic_map_nodes(p);d=int(entry/nodes);entry%=nodes;
    x=int(entry%unsigned(p.nx+3))-1;entry/=unsigned(p.nx+3);
    y=int(entry%unsigned(p.ny+3))-1;z=int(entry/unsigned(p.ny+3))-1;
}
__device__ bool map_apic_node(int x,int y,int z,int d,Params p,Fields f,unsigned& index,float& sign,bool& fixed){
    if(d<0||d>=3){sign=1;fixed=false;return false;}
    if(!f.apic_map||x<-1||y<-1||z<-1||x>p.nx+1||y>p.ny+1||z>p.nz+1){
#if defined(LAB_FLIP_CACHE_ONLY)
        // Every solver creates the complete static map before any transfer.
        // An in-domain marker's quadratic stencil is within these virtual
        // bounds. Preserve a checked failure for violated preconditions,
        // without embedding the cold reflection search in transfer kernels.
        sign=1;fixed=false;return false;
#else
        return compute_apic_node(x,y,z,d,p,f,index,sign,fixed);
#endif
    }
    unsigned packed=f.apic_map[apic_map_offset(x,y,z,d,p)];
    sign=(packed&APIC_MAP_NEGATIVE)?-1.f:1.f;fixed=(packed&APIC_MAP_FIXED)!=0;
    if(!(packed&APIC_MAP_UNCHANGED))index=packed&APIC_MAP_INDEX;
    return (packed&APIC_MAP_INVALID)==0;
}
__global__ void initialize_apic_map(Params p,Fields f,unsigned* cache,unsigned count){
    unsigned entry=blockIdx.x*blockDim.x+threadIdx.x;if(entry>=count)return;
    int x,y,z,d;apic_map_coords(entry,p,x,y,z,d);
    unsigned index=NONE;float sign=1;bool fixed=false;
    bool valid=compute_apic_node(x,y,z,d,p,f,index,sign,fixed);
    cache[entry]=(index==NONE?APIC_MAP_UNCHANGED:index)|(sign<0?APIC_MAP_NEGATIVE:0u)
        |(fixed?APIC_MAP_FIXED:0u)|(valid?0u:APIC_MAP_INVALID);
}
#if defined(LAB_FLIP_TEST_APIC_CACHE_VERIFY)
// Exhaustive virtual-node comparison, including fixed walls, invalid buried
// ghosts, every reflection parity, and preservation of caller-provided index.
__global__ void verify_apic_map(Params p,Fields f,unsigned count,unsigned* mismatches){
    unsigned entry=blockIdx.x*blockDim.x+threadIdx.x;if(entry>=count)return;
    int x,y,z,d;apic_map_coords(entry,p,x,y,z,d);
    unsigned expected=0x13579bdfu,actual=expected;float expected_sign=0,actual_sign=0;bool expected_fixed=false,actual_fixed=false;
    bool expected_valid=compute_apic_node(x,y,z,d,p,f,expected,expected_sign,expected_fixed);
    bool actual_valid=map_apic_node(x,y,z,d,p,f,actual,actual_sign,actual_fixed);
    if(expected_valid!=actual_valid||expected!=actual||expected_sign!=actual_sign||expected_fixed!=actual_fixed)atomicAdd(mismatches,1u);
}
#endif
__device__ void apic_bad_node(NodeProbe* probe,unsigned reason,int d,int x,int y,int z,unsigned mapped,Params p){
    if(!probe||probe->reason)return;probe->reason=reason;probe->component=d;probe->original[0]=x;probe->original[1]=y;probe->original[2]=z;
    if(reason==1){probe->mapped[0]=probe->mapped[1]=probe->mapped[2]=-1;return;}
    int xx,yy,zz;face_coords(mapped%p.nf,p,xx,yy,zz);probe->mapped[0]=xx;probe->mapped[1]=yy;probe->mapped[2]=zz;
}
__device__ V gather_apic(V position,Params p,Fields f,const float* values,const unsigned char* valid,Affine& affine,bool* okay,NodeProbe* detail){
    V result{};
    for(int d=0;d<3;d++){
        V q=position*(1/p.h)-V{d==0?0:.5f,d==1?0:.5f,d==2?0:.5f};
        int ix=int(floorf(q.x+.5f))-1,iy=int(floorf(q.y+.5f))-1,iz=int(floorf(q.z+.5f))-1;
        const bool interior=interior_apic_stencil(ix,iy,iz,p);
        unsigned ref_index=0;float ref_sign=1;bool ref_fixed=false;
        if(interior)ref_index=face(ix+1,iy+1,iz+1,p)+d*p.nf;
        else if(!map_apic_node(ix+1,iy+1,iz+1,d,p,f,ref_index,ref_sign,ref_fixed)){*okay=false;apic_bad_node(detail,1,d,ix+1,iy+1,iz+1,ref_index,p);}
        float reference=0;if(!ref_fixed){if(!valid[ref_index]){*okay=false;apic_bad_node(detail,2,d,ix+1,iy+1,iz+1,ref_index,p);}reference=ref_sign*values[ref_index];}
        // Partition of unity and zero first moment make this algebraically
        // identical to sum(w*u), sum(w*u*r), while preserving constant fields
        // without cancellation from27 independently rounded weight products.
        float velocity=reference;V moment{};
        for(int z=iz;z<=iz+2;z++)for(int y=iy;y<=iy+2;y++)for(int x=ix;x<=ix+2;x++){
            float w=quadratic(q.x-x)*quadratic(q.y-y)*quadratic(q.z-z);if(w==0)continue;
            unsigned index=0;float sign=1;bool fixed=false;
            if(interior)index=face(x,y,z,p)+d*p.nf;
            else if(!map_apic_node(x,y,z,d,p,f,index,sign,fixed)){*okay=false;apic_bad_node(detail,1,d,x,y,z,index,p);continue;}
            float u=0;if(!fixed){if(!valid[index]){*okay=false;apic_bad_node(detail,2,d,x,y,z,index,p);}u=sign*values[index];}
            float weighted=w*(u-reference);velocity+=weighted;V r{(x-q.x)*p.h,(y-q.y)*p.h,(z-q.z)*p.h};moment=moment+r*weighted;
        }
        result=result+axis_vector(d,velocity);affine.row[d]=moment*(4/(p.h*p.h));
        if(!finite_v(affine.row[d]))*okay=false;
    }
    return result;
}
#endif
__device__ float interpolate_component(V position,int d,Params p,Fields f,const float* values,const unsigned char* valid,bool* okay){
    V q=position*(1/p.h)-V{d==0?0:.5f,d==1?0:.5f,d==2?0:.5f};
    int bx=int(floorf(q.x)),by=int(floorf(q.y)),bz=int(floorf(q.z));float sum=0,weight=0;
    for(int z=bz;z<=bz+1;z++)for(int y=by;y<=by+1;y++)for(int x=bx;x<=bx+1;x++){
        float w=tent(q.x-x)*tent(q.y-y)*tent(q.z-z);
        if(w>0){sum+=w*face_ghost(x,y,z,d,p,f,values,valid,okay);weight+=w;}
    }
    if(weight<.999f)*okay=false;return weight>0?sum/weight:0;
}
__device__ V interpolate(V x,Params p,Fields f,const float* values,const unsigned char* valid,bool* okay){
    return {interpolate_component(x,0,p,f,values,valid,okay),interpolate_component(x,1,p,f,values,valid,okay),interpolate_component(x,2,p,f,values,valid,okay)};
}
#if defined(LAB_FLIP_RT0_ADVECTION)
// Lowest-order H(div) reconstruction, test-only: each component is linear in
// its own coordinate and constant transversely. Its pointwise divergence in a
// projected liquid cell is precisely the six-face MAC divergence. Tangential
// jumps at cell faces make this a diagnostic, not a claimed high-order method.
__device__ V rt0_advection(V position,Params p,Fields f,bool* okay){
    V q=position*(1/p.h);int x=int(floorf(q.x)),y=int(floorf(q.y)),z=int(floorf(q.z));
    if(!cell_inside(x,y,z,p)){*okay=false;return {};}
    unsigned c=cell(x,y,z,p);if(!f.fluid[c])atomicAdd(f.advection_air_count,1ull);
    V result{};
    for(int d=0;d<3;d++){
        unsigned lo=face(x,y,z,p)+d*p.nf,hi=face(x+(d==0),y+(d==1),z+(d==2),p)+d*p.nf;
        if(!f.valid[lo]||!f.valid[hi]||!f.advection_valid[lo]||!f.advection_valid[hi])*okay=false;
        float a=.5f*(f.velocity[lo]+f.advection_start[lo]),b=.5f*(f.velocity[hi]+f.advection_start[hi]);
        float t=component(q,d)-(d==0?x:d==1?y:z);result=result+axis_vector(d,a+t*(b-a));
    }
    return result;
}
#endif
// New capillary-only transport kernels; existing marker advection is unchanged.
#include "flip_levelset.cuh"
__device__ float pressure_at(V position,Params p,Fields f){
    V q=position*(1/p.h)-V{.5f,.5f,.5f};int bx=int(floorf(q.x)),by=int(floorf(q.y)),bz=int(floorf(q.z));double sum=0,weights=0;
    for(int z=bz;z<=bz+1;z++)for(int y=by;y<=by+1;y++)for(int x=bx;x<=bx+1;x++){
        if(!cell_inside(x,y,z,p))continue;unsigned j=cell(x,y,z,p);if(!f.fluid[j])continue;
        float w=tent(q.x-x)*tent(q.y-y)*tent(q.z-z);sum+=w*f.pressure[j];weights+=w;
    }
    return weights>0?float(sum/weights):0;
}
__device__ bool segment_box(V start,V delta,Box box,float& earliest,V& normal){
    float enter=0,leave=1;V entry_normal{};
    for(int d=0;d<3;d++){
        float s=component(start,d),v=component(delta,d),lo=component(box.lo,d),hi=component(box.hi,d);
        if(fabsf(v)<1e-30f){if(s<=lo||s>=hi)return false;continue;}
        float a=(lo-s)/v,b=(hi-s)/v;V n=axis_vector(d,v>0?-1:1);if(a>b){float t=a;a=b;b=t;}
        if(a>enter){enter=a;entry_normal=n;}leave=fminf(leave,b);if(enter>leave)return false;
    }
    if(leave<0||enter<0||enter>=earliest||dot(entry_normal,entry_normal)==0)return false;
    earliest=enter;normal=entry_normal;return true;
}
__device__ V collide(V start,V desired,V& velocity,Params p,unsigned& count,unsigned& flags){
    V remaining=desired-start;float skin=1e-5f*p.h;bool finished=false;
    for(int iteration=0;iteration<6;iteration++){
        float t=1;V normal{};
        for(int d=0;d<3;d++){
            float x=component(start,d),v=component(remaining,d),extent=component(p.domain,d);
            if(v<0&&x+v<skin){float hit=fmaxf(0,(skin-x)/v);if(hit<t){t=hit;normal=axis_vector(d,1);}}
            if(v>0&&x+v>extent-skin){float hit=fmaxf(0,(extent-skin-x)/v);if(hit<t){t=hit;normal=axis_vector(d,-1);}}
        }
        for(unsigned k=0;k<p.nboxes;k++)segment_box(start,remaining,p.boxes[k],t,normal);
        start=start+remaining*t;
        if(dot(normal,normal)==0){finished=true;break;}
        count++;start=start+normal*skin;remaining=remaining*(1-t);
        float into=dot(remaining,normal);if(into<0)remaining=remaining-normal*into;
        float vn=dot(velocity,normal);if(vn<0)velocity=velocity-normal*vn;
        if(dot(remaining,remaining)<skin*skin){finished=true;break;}
    }
    if(!finished)flags|=LAB_FLIP_WALL_PENETRATION;
    if(start.x<0||start.y<0||start.z<0||start.x>=p.domain.x||start.y>=p.domain.y||start.z>=p.domain.z)flags|=LAB_FLIP_OUTSIDE_GRID;
    for(unsigned k=0;k<p.nboxes;k++)if(in_box(start,p.boxes[k]))flags|=LAB_FLIP_WALL_PENETRATION;
    return start;
}
#include "flip_pls.cuh"
__global__ void move_particles(Params p,Fields f,const Particle* current,Particle* next,unsigned* contacts,float dt){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.np)return;Particle a=current[i];bool new_okay=true,old_okay=true,start_okay=true,mid_okay=true;
#if defined(LAB_FLIP_APIC)
    NodeProbe node{};Affine transferred{};V pic=gather_apic(a.x,p,f,f.velocity,f.valid,transferred,&new_okay,&node);V v=pic;
    f.next_affine[i]=transferred;
#else
    V pic=interpolate(a.x,p,f,f.velocity,f.valid,&new_okay),old=interpolate(a.x,p,f,f.old_velocity,f.old_valid,&old_okay);
    // Algebraically the PIC/FLIP blend, without separately rounded beta*pic
    // and (1-beta)*pic terms that can perturb a constant velocity field.
    V v=pic+(a.v-old)*p.beta;
#endif
    // Midpoint integration of the temporally averaged beginning/end grid
    // velocities. This is not just spatial RK2 in the end-of-step velocity;
    // in particular uniform gravitational acceleration is time-centered.
#if defined(LAB_FLIP_RT0_ADVECTION)
    V middle=a.x+rt0_advection(a.x,p,f,&start_okay)*(.5f*dt);
    V adv=rt0_advection(middle,p,f,&mid_okay);
#else
    V start=interpolate(a.x,p,f,f.advection_start,f.advection_valid,&start_okay);
    V middle=a.x+(pic+start)*(.25f*dt);
    V adv=(interpolate(middle,p,f,f.velocity,f.valid,&mid_okay)+interpolate(middle,p,f,f.advection_start,f.advection_valid,&mid_okay))*.5f;
#endif
    unsigned count=0,flags=0;V position=collide(a.x,a.x+adv*dt,v,p,count,flags);
    if(!new_okay||!old_okay||!start_okay||!mid_okay)flags|=LAB_FLIP_UNSUPPORTED_CELL;
    if(!finite_v(position)||!finite_v(v))flags|=LAB_FLIP_INVALID_STATE;
    next[i]={position,v,pressure_at(position,p,f)};contacts[i]=count;if(flags){
        unsigned reasons=(!new_okay?1u:0)|(!old_okay?2u:0)|(!start_okay?4u:0)|(!mid_okay?8u:0)|((flags&(LAB_FLIP_WALL_PENETRATION|LAB_FLIP_OUTSIDE_GRID))?16u:0)|((flags&LAB_FLIP_INVALID_STATE)?32u:0);
        for(unsigned bit=0;bit<6;bit++)if(reasons&(1u<<bit))atomicAdd(f.unsupported_reasons+bit,1u);
        if(atomicCAS(&f.failure_probe->id,NONE,i)==NONE){
            FailureProbe& probe=*f.failure_probe;probe.reasons=reasons;probe.source=a;probe.target=next[i];probe.midpoint=middle;probe.fraction=-1;probe.fluid=0;probe.face_valid_mask=0;
#if defined(LAB_FLIP_APIC)
            probe.apic_node=node;
#else
            probe.apic_node={};
#endif
            int x=int(floorf(middle.x/p.h)),y=int(floorf(middle.y/p.h)),z=int(floorf(middle.z/p.h));probe.cell[0]=x;probe.cell[1]=y;probe.cell[2]=z;
            if(cell_inside(x,y,z,p)){
                unsigned c=cell(x,y,z,p);probe.fraction=f.fraction[c];probe.fluid=f.fluid[c];
                for(int d=0;d<3;d++)for(int side=0;side<2;side++){
                    unsigned face_id=face(x+(d==0)*side,y+(d==1)*side,z+(d==2)*side,p)+d*p.nf;
                    if(f.valid[face_id])probe.face_valid_mask|=1u<<(2*d+side);
                    if(f.advection_valid[face_id])probe.face_valid_mask|=1u<<(6+2*d+side);
                }
            }
        }
        atomicOr(f.flags,flags);
    }
}
__global__ void measure_particles(Params p,const Particle* particles,const Affine* affine,const unsigned* contacts,double marker_mass,Stats* blocks){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;Stats s=empty_stats();
    if(i<p.np){Particle a=particles[i];s.mass=marker_mass;s.px=marker_mass*a.v.x;s.py=marker_mass*a.v.y;s.pz=marker_mass*a.v.z;
        s.mx=marker_mass*a.x.x;s.my=marker_mass*a.x.y;s.mz=marker_mass*a.x.z;s.energy=.5*marker_mass*double(dot(a.v,a.v));
        if(affine){double norm=0;for(int d=0;d<3;d++){V row=affine[i].row[d];norm+=double(row.x)*row.x+double(row.y)*row.y+double(row.z)*row.z;if(!finite_v(row))s.invalid=LAB_FLIP_INVALID_STATE;}
            s.energy+=.5*marker_mass*.25*double(p.h)*p.h*norm;}
        s.max_speed=sqrtf(dot(a.v,a.v));s.min_pressure=s.max_pressure=a.pressure;s.collisions=contacts?contacts[i]:0;
        if(!finite_v(a.x)||!finite_v(a.v)||!isfinite(a.pressure))s.invalid=LAB_FLIP_INVALID_STATE;
    }
    __shared__ typename cub::BlockReduce<Stats,BLOCK>::TempStorage temp;
    s=cub::BlockReduce<Stats,BLOCK>(temp).Reduce(s,AddStats{});if(!threadIdx.x)blocks[blockIdx.x]=s;
}
__global__ void measure_grid(Params p,Fields f,Stats* blocks,bool projected){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;Stats s=empty_stats();
    if(i<p.nc&&!f.solid[i]){
        float fraction=f.fraction[i];double volume=double(p.h)*p.h*p.h;s.deposited=volume*fraction;s.reconstructed=volume*fminf(1,fmaxf(0,fraction));s.max_fraction=fraction;
        if(f.fluid[i]){s.active=1;if(projected){double div=divergence(i,p,f);s.max_div=float(fabs(div));s.div2=div*div;}
            s.min_pressure=s.max_pressure=float(f.pressure[i]);}
        if(!isfinite(fraction)||!isfinite(s.max_div))s.invalid=LAB_FLIP_INVALID_STATE;
    }
    __shared__ typename cub::BlockReduce<Stats,BLOCK>::TempStorage temp;
    s=cub::BlockReduce<Stats,BLOCK>(temp).Reduce(s,AddStats{});if(!threadIdx.x)blocks[blockIdx.x]=s;
}
#if defined(LAB_FLIP_WALL_REDUCTION)
struct WallStats {float max_speed,max_wall;unsigned invalid;};
struct AddWallStats {
    __device__ WallStats operator()(WallStats a,WallStats b)const{
        return {fmaxf(a.max_speed,b.max_speed),fmaxf(a.max_wall,b.max_wall),a.invalid|b.invalid};
    }
};
#endif
// RT0 uses the mean of the two projected velocities on each face. Each
// component in a cell interpolates between its two face values. Air extension
// is a convex average of valid sources at each endpoint, including spray.
double rt0_transport_speed_bound(V start,V end){
    double x=.5*(double(start.x)+end.x);
    double y=.5*(double(start.y)+end.y);
    double z=.5*(double(start.z)+end.z);
    return std::sqrt(x*x+y*y+z*z);
}
__global__ void measure_wall(Params p,Fields f,Stats* blocks,bool valid_speed_only=false){
    unsigned local=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned i=local+blockIdx.y*p.nf;
    unsigned block=blockIdx.x+blockIdx.y*gridDim.x;
#if defined(LAB_FLIP_WALL_REDUCTION)
    WallStats s{};
#else
    Stats s=empty_stats();
#endif
    if(local<p.nf){
        const float speed=fabsf(f.velocity[i]);
        s.max_speed=valid_speed_only&&!f.valid[i]?0:speed;
        if(!open_face(local,int(blockIdx.y),p,f))s.max_wall=speed;
        if(!isfinite(f.velocity[i]))s.invalid=LAB_FLIP_INVALID_STATE;
    }
#if defined(LAB_FLIP_WALL_REDUCTION)
    __shared__ typename cub::BlockReduce<WallStats,BLOCK>::TempStorage temp;
    s=cub::BlockReduce<WallStats,BLOCK>(temp).Reduce(s,AddWallStats{});
    if(!threadIdx.x){
        // The outer reduction retains its unchanged Stats ABI. Fields not
        // measured by this pass have exactly their original neutral values.
        Stats out=empty_stats();out.max_speed=s.max_speed;out.max_wall=s.max_wall;out.invalid=s.invalid;blocks[block]=out;
    }
#else
    __shared__ typename cub::BlockReduce<Stats,BLOCK>::TempStorage temp;s=cub::BlockReduce<Stats,BLOCK>(temp).Reduce(s,AddStats{});if(!threadIdx.x)blocks[block]=s;
#endif
}
__global__ void finish_stats(const Stats* blocks,unsigned count,Stats* out){
    Stats s=empty_stats();blocks+=blockIdx.x*count;for(unsigned i=threadIdx.x;i<count;i+=blockDim.x)s=AddStats{}(s,blocks[i]);
    __shared__ typename cub::BlockReduce<Stats,BLOCK>::TempStorage temp;s=cub::BlockReduce<Stats,BLOCK>(temp).Reduce(s,AddStats{});if(!threadIdx.x)out[blockIdx.x]=s;
}
// Display-only narrow band in units of h/16. The solver retains its full precision field.
__global__ void pack_surface_distance(const float* phi,unsigned cells,float h,unsigned char* out){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<cells)out[i]=static_cast<unsigned char>(128+__float2int_rn(fminf(127.f,fmaxf(-127.f,phi[i]*(16.f/h)))));
}

__global__ void sample_particles(const Particle* particles,unsigned count,unsigned n,float density,float* out){
    unsigned k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n)return;unsigned i=unsigned(uint64_t(k)*count/n);Particle a=particles[i];float* row=out+size_t(k)*8;
    row[0]=a.x.x;row[1]=a.x.y;row[2]=a.x.z;row[3]=a.v.x;row[4]=a.v.y;row[5]=a.v.z;row[6]=density;row[7]=a.pressure;
}

double snapped(double x,double h){return h*std::ceil(x/h-.5-1e-9);}
V vector(const double* x){return {float(x[0]),float(x[1]),float(x[2])};}
std::vector<std::array<double,6>> geometry(const LabFlipConfig& c){
    if(c.scenario!=2)return {};double x=c.domain_size_m[0],y=c.domain_size_m[1],z=c.domain_size_m[2],half=.5*std::max(3*c.spacing_m,.035*y);
    std::vector<std::array<double,6>> boxes={{{0,.8*y-half,0,.72*x,.8*y+half,z}},{{0,.6*y-half,.28*z,x,.6*y+half,z}},
        {{.28*x,.4*y-half,0,x,.4*y+half,z}},{{0,.2*y-half,0,x,.2*y+half,.72*z}}};
    for(auto& b:boxes)for(double& face:b)face=snapped(face,c.spacing_m);return boxes;
}
bool bounded(double x,double lo,double hi){return std::isfinite(x)&&x>=lo&&x<=hi;}
Params validate(const LabFlipConfig& c){
    require(c.abi_version==2&&c.reserved==0,"unsupported FLIP ABI/reserved field");
    require(c.scenario<=3,"unsupported FLIP scenario");require(c.wall_mask==63,"FLIP currently requires six closed walls");
    require(bounded(c.surface_tension_n_m,0,1),"invalid FLIP surface tension");
    require(c.surface_tension_n_m==0||c.scenario!=2,"capillary FLIP does not yet support baffle contact geometry");
    require(c.max_particles>=1&&c.max_particles<=MAX_PARTICLES,"FLIP marker limit exceeds four million");
    require(c.max_substeps>=1&&c.max_substeps<=256,"FLIP max_substeps must be1..256");
    require(c.pressure_max_iterations>=1&&c.pressure_max_iterations<=4096,"FLIP pressure iteration limit must be1..4096");
    require(c.markers_per_axis>=1&&c.markers_per_axis<=3,"FLIP markers_per_axis must be1..3");
    require(bounded(c.spacing_m,1e-5,.5)&&bounded(c.rest_density_kg_m3,1,20000)&&bounded(c.kinematic_viscosity_m2_s,0,1),"invalid FLIP spacing/material");
    require(bounded(c.base_dt_s,1e-8,.1)&&bounded(c.cfl_factor,.05,.9)&&bounded(c.pressure_tolerance,1e-8,1e-3),"invalid FLIP timestep/pressure tolerance");
    require(bounded(c.flip_ratio,0,1)&&bounded(c.volume_warning_fraction,1e-5,.1),"invalid FLIP blend/volume gate");
#if defined(LAB_FLIP_APIC)
    require(c.flip_ratio==0,"pure APIC requires flip_ratio=0");
#endif
    int dims[3];
    for(int d=0;d<3;d++){
        require(bounded(c.domain_size_m[d],6*c.spacing_m,10)&&bounded(c.gravity_m_s2[d],-10000,10000)&&bounded(c.initial_velocity_m_s[d],-100,100),"invalid FLIP domain/velocity/gravity");
        require(bounded(c.fluid_min_m[d],0,c.domain_size_m[d])&&bounded(c.fluid_max_m[d],c.fluid_min_m[d],c.domain_size_m[d]),"invalid FLIP fluid box");
        require(bounded(c.droplet_center_m[d],0,c.domain_size_m[d]),"invalid FLIP sphere center");
        double n=std::ceil(c.domain_size_m[d]/c.spacing_m-.5-1e-9);require(n>=6&&n<=MAX_CELLS,"FLIP grid dimension exceeds bound");dims[d]=int(n);
    }
    uint64_t cells=uint64_t(dims[0])*dims[1]*dims[2];require(cells<=MAX_CELLS,"FLIP grid exceeds two million cells");
    require(bounded(c.droplet_radius_m,0,.45*std::min({c.domain_size_m[0],c.domain_size_m[1],c.domain_size_m[2]})),"invalid FLIP sphere radius");
    if(c.scenario==1||c.scenario==3){require(c.droplet_radius_m>=2*c.spacing_m,"FLIP sphere must resolve four cells across");for(int d=0;d<3;d++)require(c.droplet_center_m[d]-c.droplet_radius_m>=0&&c.droplet_center_m[d]+c.droplet_radius_m<=snapped(c.domain_size_m[d],c.spacing_m),"FLIP sphere must fit resolved tank");}
    if(c.scenario==2)require(c.domain_size_m[1]>=20*c.spacing_m,"FLIP maze needs20 vertical cells");
    if(c.scenario!=3)for(int d=0;d<3;d++)require(c.fluid_max_m[d]>c.fluid_min_m[d],"FLIP fluid box must have positive extent");
    Params p{};p.nx=dims[0];p.ny=dims[1];p.nz=dims[2];p.nc=unsigned(cells);p.nf=unsigned(uint64_t(p.nx+1)*(p.ny+1)*(p.nz+1));
    p.h=float(c.spacing_m);p.rho=float(c.rest_density_kg_m3);p.nu=float(c.kinematic_viscosity_m2_s);p.beta=float(c.flip_ratio);p.gravity=vector(c.gravity_m_s2);
    p.domain={p.nx*p.h,p.ny*p.h,p.nz*p.h};auto b=geometry(c);p.nboxes=unsigned(b.size());for(unsigned i=0;i<p.nboxes;i++)p.boxes[i]={vector(b[i].data()),vector(b[i].data()+3)};return p;
}

struct Solver {
    LabFlipConfig config;Params p{};Fields f{};LabFlipDiagnostics diag{};Stream stream;
    Buffer<Particle> current,next;Buffer<unsigned> contacts,parent,has_air,flags,occupied;
    Buffer<float> fraction,velocity,old_velocity,face_weight,work_velocity,samples,advection_start;
    Buffer<unsigned char> solid,fluid,valid,work_valid,old_valid,advection_valid;
    Buffer<float> beginning_pressure,accepted_force_pressure;
    Buffer<double> pressure,diagonal,rhs,residual,z,search,product,component_sum,component_abs;
    Buffer<Reduction> reductions;Buffer<Scalar> scalar;Buffer<Stats> stats_blocks,stats_result;
    Buffer<unsigned long long> advection_air_count;
    Buffer<unsigned> unsupported_reasons;Buffer<FailureProbe> failure_probe;
    Buffer<Affine> current_affine,next_affine;
    Buffer<unsigned> apic_map_cache;
    CapillaryFields capillary{};
    Buffer<float> capillary_concentration,capillary_curvature;
    Buffer<V> capillary_normal;Buffer<double> capillary_area,capillary_volume,capillary_vertices;
    Buffer<float> current_phi,next_phi,phi_forward,phi_distance_work;
    Buffer<unsigned> phi_pinned;
    Buffer<unsigned char> phi_band,phi_band_work,phi_forward_valid;
    Buffer<unsigned char> capillary_method;
    Buffer<float> capillary_band_curvature;Buffer<unsigned char> capillary_band_valid;
    Buffer<unsigned> capillary_crossing_failures;
    Buffer<CapillaryStats> capillary_blocks,capillary_result;
    Buffer<unsigned char> capillary_disagreement;
    Buffer<float> current_negative_radius,next_negative_radius,pls_minus,pls_plus;
    Buffer<float4> current_positive,next_positive,work_positive;
    Buffer<unsigned char> pls_interior,pls_negative_escaped,pls_positive_escaped,pls_changed;
    Buffer<unsigned> pls_positive_slots,pls_positive_owner,pls_count;
    Buffer<unsigned long long> pls_counters;
    PlsFields pls{};PlsTrial pending_pls{},last_pls{};
    Buffer<unsigned> velocity_distance,velocity_indices,velocity_layer_counts;
    std::vector<unsigned> velocity_counts,velocity_offsets;
    unsigned positive_count=0,positive_capacity=0;
    // Scratch is reusable only while it describes the fully accepted state.
    // Pointer identity alone is insufficient: IC replacement and PLS writes
    // can change geometry without changing the allocation.
    bool accepted_capillary_geometry_valid=false,post_pls_area_valid=false;
    uint64_t accepted_capillary_geometry_substep=~uint64_t(0);
    uint64_t max_pls_negative_escaped_seen=0,max_pls_positive_escaped_seen=0,max_pls_corrected_grid_nodes_seen=0;
    uint64_t max_pls_negative_undercovered_cells_seen=0,max_curvature_estimator_disagreement_cells_seen=0;
    double max_abs_pls_correction_volume_change_seen=0,max_abs_pls_correction_area_change_seen=0;
    double total_abs_pls_correction_volume_change=0,total_abs_pls_correction_area_change=0;
#if defined(LAB_FLIP_MULTIGRID)
    MgHierarchy multigrid;
    uint64_t mg_geometry_generation=0,mg_built_generation=~uint64_t(0);
#endif
#if defined(LAB_FLIP_PCG_GRAPH)
    PcgIterationGraph pcg_graph;
#endif
    double marker_volume=0,marker_mass=0;bool failed=false;
    double max_dimensionless_divergence_seen=0,max_projection_relative_residual_seen=0,max_volume_error_seen=0;
    double max_interface_volume_error_seen=0;
    uint64_t max_oriented_height_cells_seen=0;
    uint64_t tangent_height_cells=0,max_tangent_height_cells_seen=0;
    uint64_t projected_hessian_cells=0,max_projected_hessian_cells_seen=0;
    double first_warning_time=-1;unsigned first_warning_flags=0;
    uint64_t nonfluid_marker_stage_count=0;
    uint64_t projection_trial_count=0;
    double accepted_grid_cfl_hint_s=1e30;
    LabDropVolumeDiagnostics drop_volume{};
    bool isolated_capillary_drop() const {return config.scenario==3 && config.surface_tension_n_m>0;}
    double interaction_work_J=0,initial_total_energy_J=0,total_energy_J=0,max_relative_total_energy_gain_seen=0,energy_absolute_floor_J=0;
    unsigned cells_blocks()const{return (p.nc+BLOCK-1)/BLOCK;}
    unsigned face_blocks()const{return (3*p.nf+BLOCK-1)/BLOCK;}
    unsigned marker_blocks()const{return (p.np+BLOCK-1)/BLOCK;}
    void sync(){check(cudaGetLastError(),"FLIP kernel launch");check(cudaStreamSynchronize(stream),"FLIP stream");}
    void clear(void* ptr,size_t bytes){check(cudaMemsetAsync(ptr,0,bytes,stream),"clear FLIP buffer");}
    unsigned read_flags(){unsigned v;check(cudaMemcpyAsync(&v,flags.p,sizeof v,cudaMemcpyDeviceToHost,stream),"read FLIP flags");sync();return v;}
    explicit Solver(const LabFlipConfig& c):config(c),p(validate(c)){
        check(cudaStreamCreateWithFlags(&stream.value,cudaStreamNonBlocking),"create FLIP stream");
        std::vector<Particle> host;host.reserve(std::min(c.max_particles,100000u));V lo=vector(c.fluid_min_m),hi=vector(c.fluid_max_m),center=vector(c.droplet_center_m);
        unsigned m=c.markers_per_axis;
        for(int zz=0;zz<p.nz;zz++)for(int yy=0;yy<p.ny;yy++)for(int xx=0;xx<p.nx;xx++){
            V cell_center{(xx+.5f)*p.h,(yy+.5f)*p.h,(zz+.5f)*p.h};bool is_solid=false;for(unsigned k=0;k<p.nboxes;k++)is_solid|=in_box(cell_center,p.boxes[k]);if(is_solid)continue;
            for(unsigned z=0;z<m;z++)for(unsigned y=0;y<m;y++)for(unsigned x=0;x<m;x++){
                V position{float((xx+(x+.5)/m)*c.spacing_m),float((yy+(y+.5)/m)*c.spacing_m),float((zz+(z+.5)/m)*c.spacing_m)};
                bool sphere=(c.scenario==1||c.scenario==3)&&double(dot(position-center,position-center))<=c.droplet_radius_m*c.droplet_radius_m;
                bool wet=c.scenario==3?sphere:in_box(position,{lo,hi})||(c.scenario==1&&sphere);
                if(!wet)continue;require(host.size()<c.max_particles,"FLIP initial marker count exceeds max_particles");host.push_back({position,vector(c.initial_velocity_m_s),0});
            }
        }
        require(!host.empty(),"FLIP initial region contains no markers");p.np=unsigned(host.size());marker_volume=std::pow(c.spacing_m,3)/(m*m*m);marker_mass=marker_volume*c.rest_density_kg_m3;
        current.alloc(p.np);next.alloc(p.np);contacts.alloc(p.np);samples.alloc(std::max(size_t(std::min(p.np,1048576u))*8,(size_t(p.nc)+3)/4));
#if defined(LAB_FLIP_APIC)
        current_affine.alloc(p.np);next_affine.alloc(p.np);clear(current_affine.p,p.np*sizeof(Affine));clear(next_affine.p,p.np*sizeof(Affine));
#endif
        fraction.alloc(p.nc);solid.alloc(p.nc);fluid.alloc(p.nc);parent.alloc(p.nc);has_air.alloc(p.nc);flags.alloc(1);occupied.alloc(p.nc);
        velocity.alloc(3*p.nf);old_velocity.alloc(3*p.nf);face_weight.alloc(3*p.nf);work_velocity.alloc(3*p.nf);valid.alloc(3*p.nf);work_valid.alloc(3*p.nf);old_valid.alloc(3*p.nf);
        advection_start.alloc(3*p.nf);advection_valid.alloc(3*p.nf);
        pressure.alloc(p.nc);diagonal.alloc(p.nc);rhs.alloc(p.nc);residual.alloc(p.nc);z.alloc(p.nc);search.alloc(p.nc);product.alloc(p.nc);component_sum.alloc(p.nc);component_abs.alloc(p.nc);
        reductions.alloc(cells_blocks());scalar.alloc(1);stats_blocks.alloc(std::max({cells_blocks(),3*((p.nf+BLOCK-1)/BLOCK),marker_blocks()}));stats_result.alloc(3);
        advection_air_count.alloc(1);clear(advection_air_count.p,sizeof(unsigned long long));
        unsupported_reasons.alloc(6);failure_probe.alloc(1);clear(unsupported_reasons.p,6*sizeof(unsigned));
        check(cudaMemsetAsync(failure_probe.p,0xff,sizeof(FailureProbe),stream),"initialize FLIP failed-marker probe");
        f={fraction.p,velocity.p,old_velocity.p,face_weight.p,work_velocity.p,advection_start.p,solid.p,fluid.p,valid.p,work_valid.p,old_valid.p,advection_valid.p,parent.p,has_air.p,flags.p,occupied.p,
            pressure.p,diagonal.p,rhs.p,residual.p,z.p,search.p,product.p,component_sum.p,component_abs.p,advection_air_count.p,unsupported_reasons.p,failure_probe.p,current_affine.p,next_affine.p};
#if defined(LAB_FLIP_OCCUPIED_SURFACE)
        f.capillary_spray=c.surface_tension_n_m>0;
#endif
        if(c.surface_tension_n_m>0){
            beginning_pressure.alloc(p.nc);accepted_force_pressure.alloc(p.nc);
            capillary_concentration.alloc(p.nc);capillary_normal.alloc(p.nc);capillary_curvature.alloc(p.nc);capillary_area.alloc(p.nc);capillary_method.alloc(p.nc);
            capillary_blocks.alloc(cells_blocks());capillary_result.alloc(1);
            capillary_band_curvature.alloc(p.nc);capillary_band_valid.alloc(p.nc);capillary_crossing_failures.alloc(3);
            capillary_volume.alloc(p.nc);capillary_vertices.alloc(p.nf);current_phi.alloc(p.nc);next_phi.alloc(p.nc);phi_forward.alloc(p.nc);
            phi_band.alloc(p.nc);phi_band_work.alloc(p.nc);phi_forward_valid.alloc(p.nc);
            phi_distance_work.alloc(p.nc);phi_pinned.alloc(p.nc);
            capillary_disagreement.alloc(p.nc);
            capillary={capillary_concentration.p,capillary_normal.p,capillary_curvature.p,capillary_area.p,capillary_method.p,capillary_band_curvature.p,capillary_band_valid.p,capillary_crossing_failures.p,capillary_volume.p};
            capillary.estimator_disagreement=capillary_disagreement.p;
            current_negative_radius.alloc(p.np);next_negative_radius.alloc(p.np);pls_negative_escaped.alloc(p.np);
            pls_interior.alloc(p.nc);pls_minus.alloc(p.nc);pls_plus.alloc(p.nc);pls_changed.alloc(p.nc);pls_positive_slots.alloc(p.nc);pls_count.alloc(1);pls_counters.alloc(PLS_COUNTER_COUNT);
            pls_positive_owner.alloc(size_t(27)*p.nc);
            pls={pls_minus.p,pls_plus.p,pls_negative_escaped.p,nullptr,pls_changed.p,pls_positive_slots.p,pls_count.p,pls_counters.p};
            pls.positive_owner=pls_positive_owner.p;
            // Analytic shapes are used ONLY to define the initial condition.
            // Omit liquid-box constraints coincident with closed tank walls:
            // the stock pool has one free top, not an air sheet at each wall.
            std::vector<float> initial_phi(p.nc);
            for(int z=0;z<p.nz;z++)for(int y=0;y<p.ny;y++)for(int x=0;x<p.nx;x++){
                double q[3]={(x+.5)*p.h,(y+.5)*p.h,(z+.5)*p.h};
                double box_phi=-std::max({double(p.domain.x),double(p.domain.y),double(p.domain.z)});
                for(int d=0;d<3;d++){
                    // Compare geometric bounds in the same double grid units;
                    // float Params.domain differs by several millionths of h.
                    double extent=(d==0?p.nx:d==1?p.ny:p.nz)*c.spacing_m;
                    if(c.fluid_min_m[d]>1e-9*c.spacing_m)box_phi=std::max(box_phi,c.fluid_min_m[d]-q[d]);
                    if(c.fluid_max_m[d]<extent-1e-9*c.spacing_m)box_phi=std::max(box_phi,q[d]-c.fluid_max_m[d]);
                }
                double r2=0;for(int d=0;d<3;d++){double delta=q[d]-c.droplet_center_m[d];r2+=delta*delta;}
                double sphere_phi=std::sqrt(r2)-c.droplet_radius_m;
                initial_phi[cell(x,y,z,p)]=float(c.scenario==3?sphere_phi:c.scenario==1?std::min(box_phi,sphere_phi):box_phi);
            }
            check(cudaMemcpyAsync(current_phi.p,initial_phi.data(),p.nc*sizeof(float),cudaMemcpyHostToDevice,stream),"initialize FLIP persistent interface");sync();
        }
#if defined(LAB_FLIP_MULTIGRID)
        multigrid.initialize(p,f,stream);
#endif
        check(cudaMemcpyAsync(current.p,host.data(),host.size()*sizeof(Particle),cudaMemcpyHostToDevice,stream),"upload FLIP markers");
        make_solids<<<cells_blocks(),BLOCK,0,stream>>>(p,f);clear(pressure.p,p.nc*sizeof(double));clear(contacts.p,p.np*sizeof(unsigned));
#if defined(LAB_FLIP_APIC)
        const uint64_t cache_entries=3ull*uint64_t(p.nx+3)*uint64_t(p.ny+3)*uint64_t(p.nz+3);
        require(3ull*p.nf<=uint64_t(APIC_MAP_INDEX)+1&&cache_entries<=std::numeric_limits<unsigned>::max(),"APIC ghost-map packed index overflow");
        apic_map_cache.alloc(size_t(cache_entries));
        initialize_apic_map<<<unsigned((cache_entries+BLOCK-1)/BLOCK),BLOCK,0,stream>>>(p,f,apic_map_cache.p,unsigned(cache_entries));
        f.apic_map=apic_map_cache.p;
#if defined(LAB_FLIP_TEST_APIC_CACHE_VERIFY)
        Buffer<unsigned> mismatches;mismatches.alloc(1);clear(mismatches.p,sizeof(unsigned));
        verify_apic_map<<<unsigned((cache_entries+BLOCK-1)/BLOCK),BLOCK,0,stream>>>(p,f,unsigned(cache_entries),mismatches.p);
        unsigned mismatch_count=0;check(cudaMemcpyAsync(&mismatch_count,mismatches.p,sizeof(unsigned),cudaMemcpyDeviceToHost,stream),"read APIC ghost-map equivalence");sync();
        require(mismatch_count==0,"cached APIC ghost map differs from uncached geometry mapping");
#endif
#endif
        diag.abi_version=4;diag.fluid_particles=p.np;diag.grid_cells=p.nc;diag.initial_mass_kg=marker_mass*p.np;
        // A conservative fraction of the shortest resolved capillary-wave
        // period, independent of (and in addition to) all existing CFL gates.
        diag.capillary_dt_s=c.surface_tension_n_m>0?.25*std::sqrt(c.rest_density_kg_m3*std::pow(c.spacing_m,3)/(3.14159265358979323846*c.surface_tension_n_m)):1e30;
        build_grid(current.p);Stats initial=grid_stats(false);require(initial.active>0,"FLIP initial scatter has no resolved liquid cell");
        if(c.surface_tension_n_m>0){CapillaryStats surface=capillary_stats();require(!surface.invalid&&surface.area>=0&&surface.volume>0&&(surface.area>0||!surface.interfaces),"invalid initial FLIP capillary surface");diag.initial_interface_volume_m3=surface.volume;update_capillary(surface);diag.initial_surface_energy_J=diag.surface_energy_J;}
        diag.initial_reconstructed_volume_m3=initial.reconstructed;update_geometry(initial);update_particles(particle_stats(current.p,nullptr));
        initial_total_energy_J=total_energy_J;energy_absolute_floor_J=initial_total_energy_J==0?1e-12:0;
        if(c.surface_tension_n_m>0)initialize_pls();
        unsigned bits=read_flags();require(!bits,"invalid initial FLIP marker/grid state");
    }
    void extrapolate_velocity(){
        for(unsigned i=0;i<VELOCITY_EXTRAPOLATION_LAYERS;i++){
            extrapolate<<<face_blocks(),BLOCK,0,stream>>>(p,f,velocity.p,valid.p,work_velocity.p,work_valid.p);
            std::swap(velocity.p,work_velocity.p);std::swap(valid.p,work_valid.p);f.velocity=velocity.p;f.work_velocity=work_velocity.p;f.valid=valid.p;f.work_valid=work_valid.p;
        }
    }
    static constexpr bool capillary_reuse_enabled(){
#if defined(LAB_FLIP_TEST_FORCE_CAPILLARY_RECOMPUTE) || !defined(LAB_FLIP_OCCUPIED_SURFACE)
        return false;
#else
        return true;
#endif
    }
    void invalidate_capillary_reuse(){accepted_capillary_geometry_valid=false;post_pls_area_valid=false;}
    // Independent callers deliberately default to a full reconstruction,
    // including manufactured-pressure probes that overwrite curvature.
    void build_grid(const Particle* a,bool reuse_accepted_capillary=false){
        bool reuse=config.surface_tension_n_m>0&&capillary_reuse_enabled()&&reuse_accepted_capillary&&
            a==current.p&&accepted_capillary_geometry_valid&&accepted_capillary_geometry_substep==diag.total_substeps;
        if(!reuse)invalidate_capillary_reuse();
#if defined(LAB_FLIP_MULTIGRID)
        ++mg_geometry_generation;
#endif
        p.transfer_reference=diag.mass_kg>0?V{float(diag.momentum_kg_m_s[0]/diag.mass_kg),float(diag.momentum_kg_m_s[1]/diag.mass_kg),float(diag.momentum_kg_m_s[2]/diag.mass_kg)}:vector(config.initial_velocity_m_s);
        f.affine=a==current.p?current_affine.p:next_affine.p;f.next_affine=next_affine.p;
        clear(flags.p,sizeof(unsigned));
        clear(velocity.p,3*p.nf*sizeof(float));clear(face_weight.p,3*p.nf*sizeof(float));
        if(reuse){
            // The acceptance check already scattered these exact marker positions.
            scatter<true,false><<<marker_blocks(),BLOCK,0,stream>>>(p,f,a,float(marker_volume));
        }else{
            clear(fraction.p,p.nc*sizeof(float));clear(occupied.p,p.nc*sizeof(unsigned));
            scatter<true><<<marker_blocks(),BLOCK,0,stream>>>(p,f,a,float(marker_volume));
        }
        classify<<<cells_blocks(),BLOCK,0,stream>>>(p,f,a==current.p?current_phi.p:next_phi.p);
        normalize_faces<<<face_blocks(),BLOCK,0,stream>>>(p,f);extrapolate_velocity();
        check(cudaMemcpyAsync(old_velocity.p,velocity.p,3*p.nf*sizeof(float),cudaMemcpyDeviceToDevice,stream),"save pre-force FLIP grid");
        check(cudaMemcpyAsync(old_valid.p,valid.p,3*p.nf*sizeof(unsigned char),cudaMemcpyDeviceToDevice,stream),"save pre-force FLIP validity");
        // Initialized for read-only transfer probes; physical advancement
        // replaces this with the divergence-free beginning-of-step field.
        if(!reuse_accepted_capillary){
            check(cudaMemcpyAsync(advection_start.p,velocity.p,3*p.nf*sizeof(float),cudaMemcpyDeviceToDevice,stream),"initialize FLIP advection start");
            check(cudaMemcpyAsync(advection_valid.p,valid.p,3*p.nf*sizeof(unsigned char),cudaMemcpyDeviceToDevice,stream),"initialize FLIP advection validity");
        }
        if(config.surface_tension_n_m>0&&!reuse)reconstruct_capillary(a==current.p?current_phi.p:next_phi.p);
    }
    void build_geometry(const Particle* a,bool reuse_post_pls_area=false){
        bool reuse_area=config.surface_tension_n_m>0&&capillary_reuse_enabled()&&reuse_post_pls_area&&
            a==next.p&&post_pls_area_valid&&pending_pls.passes==2;
        invalidate_capillary_reuse();
#if defined(LAB_FLIP_MULTIGRID)
        ++mg_geometry_generation;
#endif
        // The provisional acceptance check needs only material support and
        // volume. Its grid velocity is never advanced or published, and the
        // next substep rebuilds velocity from the accepted markers. Preserve
        // the identical CIC arithmetic without redundant APIC transfer work.
        clear(flags.p,sizeof(unsigned));clear(fraction.p,p.nc*sizeof(float));clear(occupied.p,p.nc*sizeof(unsigned));
        scatter<false><<<marker_blocks(),BLOCK,0,stream>>>(p,f,a,float(marker_volume));
        classify<<<cells_blocks(),BLOCK,0,stream>>>(p,f,a==current.p?current_phi.p:next_phi.p);
        if(config.surface_tension_n_m>0)reconstruct_capillary(a==current.p?current_phi.p:next_phi.p,reuse_area);
    }
    void reconstruct_area(){
        capillary_sample_vertices<<<(p.nf+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(p,capillary,capillary_vertices.p);
        capillary_reconstruct_area<<<cells_blocks(),BLOCK,0,stream>>>(p,f,capillary,capillary_vertices.p);
    }
    void reconstruct_capillary(const float* phi=nullptr,bool reuse_area=false){
        invalidate_capillary_reuse();
        if(!phi)phi=current_phi.p;
        clear(capillary_crossing_failures.p,3*sizeof(unsigned));
        capillary_from_phi<<<cells_blocks(),BLOCK,0,stream>>>(p,f,capillary,phi);
        capillary_normals<<<cells_blocks(),BLOCK,0,stream>>>(p,capillary);
        // Area and geometric volume use the same advected zero set as force.
        // The second post-PLS scan already measured this exact immutable phi.
        // Radius refresh/reseeding changes tracers only, not interface values.
        if(!reuse_area||!capillary_reuse_enabled())reconstruct_area();
        // The band-curvature allocation is scratch for the projected-Hessian method.
        float* filtered=isolated_capillary_drop()?capillary_band_curvature.p:nullptr;
        if(filtered)filter_curvature_field<<<cells_blocks(),BLOCK,0,stream>>>(p,capillary,filtered);
        capillary_geometry<<<cells_blocks(),BLOCK,0,stream>>>(p,f,capillary,filtered);
    }
    CapillaryStats capillary_stats(){
        capillary_measure<<<cells_blocks(),BLOCK,0,stream>>>(p,capillary,capillary_blocks.p);
        capillary_finish<<<1,BLOCK,0,stream>>>(capillary_blocks.p,cells_blocks(),capillary_result.p);CapillaryStats s;
        check(cudaMemcpyAsync(&s,capillary_result.p,sizeof s,cudaMemcpyDeviceToHost,stream),"read FLIP capillary geometry");sync();return s;
    }
    void update_capillary(const CapillaryStats& s){
        diag.surface_area_m2=s.area;diag.surface_energy_J=config.surface_tension_n_m*s.area;
        diag.max_abs_curvature_m_inv=s.max_curvature;diag.interface_cells=s.interfaces;diag.curvature_fallback_cells=s.fallback;
        diag.curvature_estimator_disagreement_cells=s.disagreement;
        max_curvature_estimator_disagreement_cells_seen=std::max(max_curvature_estimator_disagreement_cells_seen,uint64_t(s.disagreement));
        max_oriented_height_cells_seen=std::max(max_oriented_height_cells_seen,uint64_t(s.fallback));
        tangent_height_cells=s.tangent;max_tangent_height_cells_seen=std::max(max_tangent_height_cells_seen,tangent_height_cells);
        projected_hessian_cells=s.projected;max_projected_hessian_cells_seen=std::max(max_projected_hessian_cells_seen,projected_hessian_cells);
        diag.interface_volume_m3=s.volume;diag.relative_interface_volume_error=s.volume/diag.initial_interface_volume_m3-1;
    }
    // Independent validation can replace the IC once (e.g. an ellipsoid).
    // No advance path calls this or knows a configured drop radius/centre.
    void initialize_interface_phi(const std::vector<float>& values){
        require(config.surface_tension_n_m>0&&diag.time_s==0&&diag.total_substeps==0&&!failed,"interface IC replacement is initialization-only");
        require(values.size()==p.nc,"interface IC grid size mismatch");for(float value:values)require(std::isfinite(value),"nonfinite interface initial condition");
        invalidate_capillary_reuse();
        check(cudaMemcpyAsync(current_phi.p,values.data(),p.nc*sizeof(float),cudaMemcpyHostToDevice,stream),"replace FLIP interface IC");
        build_grid(current.p);Stats initial=grid_stats(false);CapillaryStats surface=capillary_stats();
        require(initial.active>0&&!surface.invalid&&surface.volume>0&&surface.area>=0&&(surface.area>0||!surface.interfaces)&&!read_flags(),"invalid replacement FLIP interface IC");
        diag.initial_reconstructed_volume_m3=initial.reconstructed;diag.initial_interface_volume_m3=surface.volume;
        update_geometry(initial);update_capillary(surface);diag.initial_surface_energy_J=diag.surface_energy_J;update_particles(particle_stats(current.p,nullptr));
        initial_total_energy_J=total_energy_J;energy_absolute_floor_J=initial_total_energy_J==0?1e-12:0;
        max_volume_error_seen=0;max_interface_volume_error_seen=0;max_relative_total_energy_gain_seen=0;max_oriented_height_cells_seen=surface.fallback;max_tangent_height_cells_seen=surface.tangent;max_projected_hessian_cells_seen=surface.projected;
        initialize_pls();drop_volume={};
    }
    unsigned read_pls_count(){
        unsigned count=0;check(cudaMemcpyAsync(&count,pls_count.p,sizeof count,cudaMemcpyDeviceToHost,stream),"read PLS count");sync();return count;
    }
    void initialize_pls(){
        clear(pls_count.p,sizeof(unsigned));clear(pls_counters.p,PLS_COUNTER_COUNT*sizeof(unsigned long long));
        pls_seed_positive<<<cells_blocks(),BLOCK,0,stream>>>(p,f,pls,current_phi.p,nullptr,0,true);
        unsigned initial=read_pls_count();require(initial<=PLS_MAX_POSITIVE,"PLS initial positive tracers exceed four million");
        if(!positive_capacity){
            positive_capacity=unsigned(std::min<uint64_t>(PLS_MAX_POSITIVE,std::max<uint64_t>(4096,4ull*initial)));
            current_positive.alloc(positive_capacity);next_positive.alloc(positive_capacity);work_positive.alloc(positive_capacity);pls_positive_escaped.alloc(positive_capacity);
            pls.positive_escaped=pls_positive_escaped.p;
        }
        require(initial<=positive_capacity,"replacement interface exceeds existing PLS tracer capacity");
        clear(pls_positive_slots.p,p.nc*sizeof(unsigned));clear(pls_count.p,sizeof(unsigned));
        pls_seed_positive<<<cells_blocks(),BLOCK,0,stream>>>(p,f,pls,current_phi.p,current_positive.p,positive_capacity,false);
        positive_count=read_pls_count();require(positive_count==initial&&positive_count<=positive_capacity,"PLS initial seed inventory mismatch");
        pls_negative_radius<<<marker_blocks(),BLOCK,0,stream>>>(p,f,current.p,current_phi.p,current_negative_radius.p);
        clear(pls_counters.p,PLS_COUNTER_COUNT*sizeof(unsigned long long));
        pls_measure_undercoverage<<<cells_blocks(),BLOCK,0,stream>>>(p,f,pls,current_phi.p);
        PlsTrial initial_state{};initial_state.positive_count=positive_count;
        check(cudaMemcpyAsync(initial_state.counts,pls_counters.p,sizeof initial_state.counts,cudaMemcpyDeviceToHost,stream),"read PLS initial coverage");sync();
        require(!read_flags(),"invalid PLS geometric tracer initialization");
        max_pls_negative_escaped_seen=max_pls_positive_escaped_seen=max_pls_corrected_grid_nodes_seen=0;
        max_pls_negative_undercovered_cells_seen=0;max_abs_pls_correction_volume_change_seen=max_abs_pls_correction_area_change_seen=0;
        total_abs_pls_correction_volume_change=total_abs_pls_correction_area_change=0;
        update_pls(initial_state);
    }
    unsigned begin_pls_trial(float dt){
        invalidate_capillary_reuse();
        pending_pls={};clear(pls_counters.p,PLS_COUNTER_COUNT*sizeof(unsigned long long));
        clear(pls_negative_escaped.p,p.np);clear(pls_changed.p,p.nc);
        if(positive_count){
            clear(pls_positive_escaped.p,positive_count);
            // Each layer preserves every already valid face. Bound retries by
            // the grid diameter, and keep nonfinite and collision failures fatal.
            const unsigned diameter=p.nx+p.ny+p.nz;
            for(unsigned extra=0;;){
                const bool retry=extra<diameter;
                pls_advect_positive<<<(positive_count+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(p,f,pls,current_phi.p,current_positive.p,work_positive.p,positive_count,dt,retry);
                unsigned bits=read_flags();
                if(bits!=PLS_NEEDS_VELOCITY){
                    if(bits&PLS_NEEDS_VELOCITY)bits=(bits&~PLS_NEEDS_VELOCITY)|LAB_FLIP_CAPILLARY_UNRESOLVED;
                    return bits;
                }
                clear(flags.p,sizeof(unsigned));clear(pls_counters.p,PLS_COUNTER_COUNT*sizeof(unsigned long long));
                if(config.scenario==1&&!p.nboxes&&extra>=4){
                    extend_distant_tracer_velocities();extra=diameter;
                }else{
                    extend_interface_velocity(4);extra+=4;
                }
            }
        }
        return read_flags();
    }
    CapillaryStats pls_geometry(const float* phi){
        invalidate_capillary_reuse();
        // Do NOT require a curvature root while measuring correction geometry:
        // the uncorrected intermediate field is precisely what PLS repairs.
        capillary_from_phi<<<cells_blocks(),BLOCK,0,stream>>>(p,f,capillary,phi);
        reconstruct_area();
        return capillary_stats();
    }
    void correct_pls_interface(){
        require(pending_pls.passes<2,"PLS correction pass overflow");unsigned pass=pending_pls.passes;
        CapillaryStats before=pls_geometry(next_phi.p);
        check(cudaMemcpyAsync(pls_minus.p,next_phi.p,p.nc*sizeof(float),cudaMemcpyDeviceToDevice,stream),"initialize negative PLS candidate");
        check(cudaMemcpyAsync(pls_plus.p,next_phi.p,p.nc*sizeof(float),cudaMemcpyDeviceToDevice,stream),"initialize positive PLS candidate");
        // Both signs read the SAME immutable pre-correction phi. Geometric
        // radii remain the accepted radii until both escape tests have run.
        classify_pls_interior<<<cells_blocks(),BLOCK,0,stream>>>(p,next_phi.p,pls_interior.p);
        pls_negative_correct<<<marker_blocks(),BLOCK,0,stream>>>(p,f,pls,next.p,current_negative_radius.p,next_phi.p,pls_interior.p);
        if(positive_count)pls_positive_correct<<<(positive_count+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(p,f,pls,work_positive.p,positive_count,next_phi.p);
        pls_merge<<<cells_blocks(),BLOCK,0,stream>>>(p,f,pls,next_phi.p);
        CapillaryStats after=pls_geometry(next_phi.p);
        pending_pls.before_volume[pass]=before.volume;pending_pls.after_volume[pass]=after.volume;
        pending_pls.before_area[pass]=before.area;pending_pls.after_area[pass]=after.area;
        pending_pls.volume_change+=after.volume-before.volume;pending_pls.area_change+=after.area-before.area;pending_pls.passes++;
        post_pls_area_valid=pending_pls.passes==2;
    }
    void correct_droplet_volume(){
        const double target=diag.initial_interface_volume_m3,raw=pending_pls.after_volume[1],area=pending_pls.after_area[1];
        if(!(target>0&&raw>0&&area>0)||!std::isfinite(raw)||!std::isfinite(area))return;
        const double error=(raw-target)/target;
        // An already out-of-limit trial goes directly to the volume gate.
        if(std::abs(error)>config.volume_warning_fraction||std::abs(error)<.005)return;
        // dV/dphi is approximately -area for a signed distance field. A
        // transported phi can have a much smaller gradient near a stretched
        // interface, so measure the resulting volume before committing it.
        float shift=float(std::clamp((raw-target)/area,-.01*p.h,.01*p.h));
        for(unsigned attempt=0;attempt<2;attempt++){
            shift_interface_band<<<cells_blocks(),BLOCK,0,stream>>>(p,next_phi.p,phi_forward.p,shift);
            const double measured=pls_geometry(phi_forward.p).volume;
            const double fraction=(raw-measured)/(raw-target);
            if(fraction>0 && fraction<=1){
                std::swap(next_phi.p,phi_forward.p);
                pending_pls.volume_offset_m=shift;
                post_pls_area_valid=true;
                return;
            }
            if(!(fraction>1)||!std::isfinite(fraction))break;
            // Interpolate within the measured bracket. Aim halfway to the
            // target to leave room for nonlinear variation of cut-cell area.
            shift=float(.5*shift/fraction);
        }
        // Both candidates were measured in scratch. Keep the original phi
        // and let final reconstruction recompute its matching area and volume.
    }
    void finish_pls_trial(){
        classify_pls_interior<<<cells_blocks(),BLOCK,0,stream>>>(p,next_phi.p,pls_interior.p);
        pls_negative_radius<<<marker_blocks(),BLOCK,0,stream>>>(p,f,next.p,next_phi.p,next_negative_radius.p,pls_interior.p);
        clear(pls_positive_slots.p,p.nc*sizeof(unsigned));clear(pls_count.p,sizeof(unsigned));
        check(cudaMemsetAsync(pls_positive_owner.p,0xff,size_t(27)*p.nc*sizeof(unsigned),stream),"initialize PLS deterministic slot owners");
        if(positive_count){
            pls_choose_positive_owners<<<(positive_count+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(p,f,pls,next_phi.p,work_positive.p,positive_count);
            pls_compact_positive<<<(positive_count+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(p,f,pls,next_phi.p,work_positive.p,next_positive.p,positive_count,positive_capacity);
        }
        // Retain all escaped tracers. Only unescaped far-air tracers retire;
        // fill uncovered deterministic3³ slots in the current positive band.
        pls_seed_positive<<<cells_blocks(),BLOCK,0,stream>>>(p,f,pls,next_phi.p,next_positive.p,positive_capacity,false);
        pending_pls.positive_count=read_pls_count();
        if(pending_pls.positive_count>positive_capacity){warning(LAB_FLIP_CAPILLARY_UNRESOLVED);throw std::runtime_error("PLS positive tracer capacity exhausted; trial rolled back");}
    }
    void collect_pls_trial(){
        pls_measure_undercoverage<<<cells_blocks(),BLOCK,0,stream>>>(p,f,pls,next_phi.p);
        check(cudaMemcpyAsync(pending_pls.counts,pls_counters.p,sizeof pending_pls.counts,cudaMemcpyDeviceToHost,stream),"read PLS correction accounting");sync();
    }
    void update_pls(const PlsTrial& s){
        last_pls=s;
        diag.pls_negative_escaped=s.counts[PLS_NEGATIVE_ESCAPED];diag.pls_positive_escaped=s.counts[PLS_POSITIVE_ESCAPED];
        diag.pls_corrected_grid_nodes=s.counts[PLS_CHANGED_NODES];diag.pls_positive_tracers=s.positive_count;
        diag.pls_reseeded_positive_tracers=s.counts[PLS_RESEEDED];diag.pls_negative_undercovered_cells=s.counts[PLS_NEGATIVE_UNDERCOVERED];
        diag.pls_correction_volume_change_m3=s.volume_change;diag.pls_correction_area_change_m2=s.area_change;
        diag.pls_correction_surface_energy_change_J=config.surface_tension_n_m*s.area_change;
        max_pls_negative_escaped_seen=std::max(max_pls_negative_escaped_seen,diag.pls_negative_escaped);
        max_pls_positive_escaped_seen=std::max(max_pls_positive_escaped_seen,diag.pls_positive_escaped);
        max_pls_corrected_grid_nodes_seen=std::max(max_pls_corrected_grid_nodes_seen,diag.pls_corrected_grid_nodes);
        max_pls_negative_undercovered_cells_seen=std::max(max_pls_negative_undercovered_cells_seen,diag.pls_negative_undercovered_cells);
        max_abs_pls_correction_volume_change_seen=std::max(max_abs_pls_correction_volume_change_seen,std::abs(s.volume_change));
        max_abs_pls_correction_area_change_seen=std::max(max_abs_pls_correction_area_change_seen,std::abs(s.area_change));
        for(unsigned pass=0;pass<s.passes;pass++){
            total_abs_pls_correction_volume_change+=std::abs(s.after_volume[pass]-s.before_volume[pass]);
            total_abs_pls_correction_area_change+=std::abs(s.after_area[pass]-s.before_area[pass]);
        }
    }
    void extend_distant_tracer_velocities(){
        const unsigned limit=p.nx+p.ny+p.nz,entries=limit+1;
        if(!velocity_distance.p){
            velocity_distance.alloc(3*p.nf);velocity_indices.alloc(3*p.nf);velocity_layer_counts.alloc(entries);
            velocity_counts.resize(entries);velocity_offsets.resize(entries);
        }
        for(int axis=0;axis<3;axis++){
            unsigned length=1+(axis==0?p.nx:(axis==1?p.ny:p.nz));
            unsigned lines=3*(p.nf/length);
            velocity_distance_lines<<<(lines+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(p,f,velocity_distance.p,axis,limit+1);
        }
        clear(velocity_layer_counts.p,entries*sizeof(unsigned));
        velocity_layer_indices<false><<<face_blocks(),BLOCK,0,stream>>>(p,f,velocity_distance.p,limit,velocity_layer_counts.p,nullptr);
        check(cudaMemcpyAsync(velocity_counts.data(),velocity_layer_counts.p,entries*sizeof(unsigned),cudaMemcpyDeviceToHost,stream),"read velocity layer sizes");sync();
        unsigned offset=0;
        for(unsigned layer=0;layer<entries;layer++){velocity_offsets[layer]=offset;offset+=velocity_counts[layer];}
        if(!offset)return;
        check(cudaMemcpyAsync(velocity_layer_counts.p,velocity_offsets.data(),entries*sizeof(unsigned),cudaMemcpyHostToDevice,stream),"upload velocity layer offsets");
        velocity_layer_indices<true><<<face_blocks(),BLOCK,0,stream>>>(p,f,velocity_distance.p,limit,velocity_layer_counts.p,velocity_indices.p);
        // Both projections have identical valid face masks on this fixed
        // material grid. Process each reachable face exactly once, after its
        // donors. No averaging order or already-valid velocity changes.
        for(unsigned layer=1;layer<entries;layer++)if(velocity_counts[layer]){
            unsigned count=velocity_counts[layer];
            extend_velocity_layer<<<(count+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(p,f,velocity_distance.p,
                velocity_indices.p+velocity_offsets[layer],count,layer);
        }
    }
    void extend_interface_velocity(unsigned layers){
        // Extra air-band velocity support is capillary-only, after marker
        // transfer/advection. Already-valid values are never modified.
        for(unsigned k=0;k<layers;k++){
            extrapolate<<<face_blocks(),BLOCK,0,stream>>>(p,f,velocity.p,valid.p,work_velocity.p,work_valid.p);
            std::swap(velocity.p,work_velocity.p);std::swap(valid.p,work_valid.p);f.velocity=velocity.p;f.work_velocity=work_velocity.p;f.valid=valid.p;f.work_valid=work_valid.p;
            extrapolate<<<face_blocks(),BLOCK,0,stream>>>(p,f,advection_start.p,advection_valid.p,old_velocity.p,old_valid.p);
            std::swap(advection_start.p,old_velocity.p);std::swap(advection_valid.p,old_valid.p);
            f.advection_start=advection_start.p;f.advection_valid=advection_valid.p;f.old_velocity=old_velocity.p;f.old_valid=old_valid.p;
        }
    }
    void advect_interface(float dt){
        invalidate_capillary_reuse();
        extend_interface_velocity(4);
        levelset_seed_band<<<cells_blocks(),BLOCK,0,stream>>>(p,current_phi.p,phi_band.p);
        for(unsigned k=0;k<6;k++){
            levelset_expand_band<<<cells_blocks(),BLOCK,0,stream>>>(p,phi_band.p,phi_band_work.p);std::swap(phi_band.p,phi_band_work.p);
        }
        levelset_forward<<<cells_blocks(),BLOCK,0,stream>>>(p,f,current_phi.p,phi_forward.p,phi_band.p,phi_forward_valid.p,dt);
        levelset_correct<<<cells_blocks(),BLOCK,0,stream>>>(p,f,current_phi.p,phi_forward.p,next_phi.p,phi_band.p,phi_forward_valid.p,dt);
    }
    void maintain_interface_distance(){
        invalidate_capillary_reuse();
        check(cudaMemcpyAsync(phi_forward.p,next_phi.p,p.nc*sizeof(float),cudaMemcpyDeviceToDevice,stream),"save transported interface before distance maintenance");
        clear(phi_pinned.p,p.nc*sizeof(unsigned));
        capillary_from_phi<<<cells_blocks(),BLOCK,0,stream>>>(p,f,capillary,phi_forward.p);
        levelset_pin_interface<<<cells_blocks(),BLOCK,0,stream>>>(p,capillary,phi_forward.p,phi_pinned.p);
        levelset_seed_band<<<cells_blocks(),BLOCK,0,stream>>>(p,phi_forward.p,phi_band.p);
        for(unsigned k=0;k<8;k++){
            levelset_expand_band<<<cells_blocks(),BLOCK,0,stream>>>(p,phi_band.p,phi_band_work.p);std::swap(phi_band.p,phi_band_work.p);
        }
        levelset_distance_initialize<<<cells_blocks(),BLOCK,0,stream>>>(p,phi_forward.p,next_phi.p,phi_pinned.p,phi_band.p);
        for(unsigned k=0;k<24;k++){
            levelset_distance_sweep<<<cells_blocks(),BLOCK,0,stream>>>(p,phi_forward.p,next_phi.p,phi_distance_work.p,phi_pinned.p,phi_band.p);
            std::swap(next_phi.p,phi_distance_work.p);
        }
        levelset_distance_check<<<cells_blocks(),BLOCK,0,stream>>>(p,f,phi_forward.p,next_phi.p,phi_pinned.p,phi_band.p);
    }
    Stats collect_stats(unsigned blocks){
        finish_stats<<<1,BLOCK,0,stream>>>(stats_blocks.p,blocks,stats_result.p);Stats s;
        check(cudaMemcpyAsync(&s,stats_result.p,sizeof s,cudaMemcpyDeviceToHost,stream),"read FLIP statistics");sync();return s;
    }
    Stats grid_stats(bool projected){measure_grid<<<cells_blocks(),BLOCK,0,stream>>>(p,f,stats_blocks.p,projected);return collect_stats(cells_blocks());}
    Stats particle_stats(const Particle* a,const unsigned* counts){measure_particles<<<marker_blocks(),BLOCK,0,stream>>>(p,a,a==current.p?current_affine.p:next_affine.p,counts,marker_mass,stats_blocks.p);return collect_stats(marker_blocks());}
    Stats wall_stats(V* components=nullptr){
        unsigned blocks=(p.nf+BLOCK-1)/BLOCK;
        const bool valid_speed_only=components&&config.scenario==1&&config.surface_tension_n_m>0;
        measure_wall<<<dim3(blocks,3),BLOCK,0,stream>>>(p,f,stats_blocks.p,valid_speed_only);
        finish_stats<<<3,BLOCK,0,stream>>>(stats_blocks.p,blocks,stats_result.p);
        Stats axis[3];
        check(cudaMemcpyAsync(axis,stats_result.p,sizeof axis,cudaMemcpyDeviceToHost,stream),"read FLIP face extrema");sync();
        if(components)*components=V{axis[0].max_speed,axis[1].max_speed,axis[2].max_speed};
        Stats result=empty_stats();
        for(const Stats& a:axis){
            result.max_speed=std::max(result.max_speed,a.max_speed);
            result.max_wall=std::max(result.max_wall,a.max_wall);result.invalid|=a.invalid;
        }
        return result;
    }
    void update_geometry(const Stats& s){
        diag.active_cells=s.active;diag.deposited_volume_m3=s.deposited;diag.reconstructed_volume_m3=s.reconstructed;
        diag.relative_volume_error=diag.initial_reconstructed_volume_m3>0?(s.reconstructed/diag.initial_reconstructed_volume_m3-1):0;diag.max_fraction=s.max_fraction;
    }
    void update_particles(const Stats& s){
        diag.mass_kg=s.mass;diag.momentum_kg_m_s[0]=s.px;diag.momentum_kg_m_s[1]=s.py;diag.momentum_kg_m_s[2]=s.pz;
        diag.center_of_mass_m[0]=s.mx/s.mass;diag.center_of_mass_m[1]=s.my/s.mass;diag.center_of_mass_m[2]=s.mz/s.mass;
        diag.kinetic_energy_J=s.energy;diag.max_speed_m_s=s.max_speed;diag.min_pressure_Pa=s.min_pressure;diag.max_pressure_Pa=s.max_pressure;
        diag.advective_dt_s=s.max_speed>0?config.cfl_factor*p.h/s.max_speed:1e30;
        double g=std::sqrt(double(dot(p.gravity,p.gravity)));diag.gravity_dt_s=g>0?std::sqrt(2*config.cfl_factor*p.h/g):1e30;
        // Half-way no-slip ghost contributions can double a tangential term.
        diag.viscous_dt_s=p.nu>0?double(p.h)*p.h/(12*p.nu):1e30;
        total_energy_J=closed_energy(s);
        if(config.surface_tension_n_m>0)total_energy_J+=diag.surface_energy_J;
    }
    double closed_energy(const Stats& s)const{
        // Potential is referenced to the downhill tank corner, making it
        // nonnegative for any allowed constant-gravity direction.
        double potential=0;double moments[3]={s.mx,s.my,s.mz};
        for(int d=0;d<3;d++){double g=component(p.gravity,d),origin=g>0?component(p.domain,d):0;potential-=g*(moments[d]-s.mass*origin);}
        return s.energy+potential;
    }
    double effective_pressure_tolerance()const{return config.surface_tension_n_m>0?std::min(config.pressure_tolerance,1e-7):config.pressure_tolerance;}
    void reduce(int mode){reduce_pcg<<<cells_blocks(),BLOCK,0,stream>>>(p,f,reductions.p,mode);finish_pcg<<<1,BLOCK,0,stream>>>(reductions.p,cells_blocks(),scalar.p,mode,effective_pressure_tolerance());}
    Scalar read_scalar(){Scalar s;check(cudaMemcpyAsync(&s,scalar.p,sizeof s,cudaMemcpyDeviceToHost,stream),"read FLIP pressure convergence");sync();return s;}
    void prepare_pressure(double dt,bool with_capillary=false,bool reuse_components=false,float* beginning=nullptr,const float* accepted_force=nullptr){
        clear(component_sum.p,p.nc*sizeof(double));clear(component_abs.p,p.nc*sizeof(double));
        if(!reuse_components){
            connect_cells<<<cells_blocks(),BLOCK,0,stream>>>(p,f);
            label_components<<<cells_blocks(),BLOCK,0,stream>>>(p,f);
        }
        if(with_capillary&&config.surface_tension_n_m>0)assemble_capillary<<<cells_blocks(),BLOCK,0,stream>>>(p,f,capillary,dt,config.surface_tension_n_m,beginning,accepted_force);
        else assemble<<<cells_blocks(),BLOCK,0,stream>>>(p,f,dt);
        check_compatibility<<<cells_blocks(),BLOCK,0,stream>>>(p,f);
#if defined(LAB_FLIP_MULTIGRID)
        // dt and velocity change RHS, not the dimensionless pressure matrix.
        // The two endpoint projections share one immutable material geometry.
        if(mg_built_generation!=mg_geometry_generation){multigrid.setup(p,f);mg_built_generation=mg_geometry_generation;}
#endif
    }
    void launch_pcg_iterations(unsigned count){
        for(unsigned k=0;k<count;k++){
#if defined(LAB_FLIP_MULTIGRID) && defined(LAB_FLIP_OCCUPIED_SURFACE)
            pcg_search_product<<<cells_blocks(),BLOCK,0,stream>>>(p,f,multigrid.levels[0].stencil,scalar.p,reductions.p);
            finish_pcg<<<1,BLOCK,0,stream>>>(reductions.p,cells_blocks(),scalar.p,1,effective_pressure_tolerance());
#else
            apply_matrix<<<cells_blocks(),BLOCK,0,stream>>>(p,f,search.p,product.p);reduce(1);
#endif
            update_pcg<<<cells_blocks(),BLOCK,0,stream>>>(p,f,scalar.p);
#if defined(LAB_FLIP_MULTIGRID)
            multigrid.cycle(0,scalar.p);
#endif
            reduce(2);update_search<<<cells_blocks(),BLOCK,0,stream>>>(p,f,scalar.p);
        }
    }
    Scalar start_pcg(bool zero_guess){
        if(!zero_guess)apply_matrix<<<cells_blocks(),BLOCK,0,stream>>>(p,f,pressure.p,product.p);
        initialize_pcg<<<cells_blocks(),BLOCK,0,stream>>>(p,f,zero_guess);
#if defined(LAB_FLIP_MULTIGRID)
        multigrid.cycle();
        check(cudaMemcpyAsync(search.p,z.p,p.nc*sizeof(double),cudaMemcpyDeviceToDevice,stream),"initialize multigrid PCG search");
#endif
        reduce(0);return read_scalar();
    }
    Scalar solve_assembled(bool zero_guess=false){
        Scalar s=start_pcg(zero_guess);
        // Discard a warm start if zero gives a smaller initial residual.
        if(!zero_guess&&!s.invalid&&s.rr>s.bb){
            clear(pressure.p,p.nc*sizeof(double));s=start_pcg(true);
        }
        unsigned iterations=0;
        while(!s.converged&&!s.invalid&&iterations<config.pressure_max_iterations){
            unsigned count=std::min(8u,config.pressure_max_iterations-iterations);
#if defined(LAB_FLIP_PCG_GRAPH)
            // These kernels read only fixed pressure/topology buffer pointers,
            // static grid dimensions, and the immutable pressure tolerance.
            // Swapped velocity/marker pointers in Fields/Params are not read.
            // Fresh masks and matrix contents remain visible at the same addresses.
            if(count==8)pcg_graph.launch_eight(stream,[this]{launch_pcg_iterations(8);});
            else launch_pcg_iterations(count);
#else
            launch_pcg_iterations(count);
#endif
            iterations+=count;s=read_scalar();
        }
        unsigned performed=s.iterations;unsigned invalid=s.invalid;
        // Acceptance uses b-Ap recomputed from the actual final pressure, not
        // the recursively updated PCG residual. No fixed-iteration acceptance.
        apply_matrix<<<cells_blocks(),BLOCK,0,stream>>>(p,f,pressure.p,product.p);true_residual<<<cells_blocks(),BLOCK,0,stream>>>(p,f);reduce(0);s=read_scalar();s.iterations=performed;s.invalid|=invalid;
        return s;
    }
    Scalar solve_pressure(double dt,bool with_capillary=false,bool reuse_components=false){
        float* seed=with_capillary&&reuse_components?beginning_pressure.p:nullptr;
        prepare_pressure(dt,with_capillary,reuse_components,seed,diag.total_substeps?accepted_force_pressure.p:nullptr);
        return solve_assembled(!seed);
    }
    void warning(unsigned bits){diag.status_flags|=bits;if(first_warning_time<0){first_warning_time=diag.time_s;first_warning_flags=bits;}}
    std::string particle_failure_context(){
        FailureProbe probe;unsigned reasons[6];
        check(cudaMemcpyAsync(&probe,failure_probe.p,sizeof probe,cudaMemcpyDeviceToHost,stream),"read failed FLIP marker");
        check(cudaMemcpyAsync(reasons,unsupported_reasons.p,sizeof reasons,cudaMemcpyDeviceToHost,stream),"read FLIP unsupported reasons");sync();
        if(probe.id==NONE)return "";
        int support_distance=-1;
        if(probe.apic_node.reason==2){
            // Failure-only CPU graph audit: distance from the missing mapped
            // node to an original projected-face seed, through exactly the
            // open-face adjacency used by the extrapolation kernel.
            std::vector<unsigned char> host_fluid(p.nc),host_solid(p.nc);
            check(cudaMemcpyAsync(host_fluid.data(),fluid.p,p.nc,cudaMemcpyDeviceToHost,stream),"read failed FLIP fluid mask");
            check(cudaMemcpyAsync(host_solid.data(),solid.p,p.nc,cudaMemcpyDeviceToHost,stream),"read failed FLIP solid mask");sync();
            auto properties=[&](int x,int y,int z,int d,bool& seed){
                int lx=x-(d==0),ly=y-(d==1),lz=z-(d==2);seed=false;
                if(!cell_inside(x,y,z,p)||!cell_inside(lx,ly,lz,p))return false;
                unsigned a=cell(x,y,z,p),b=cell(lx,ly,lz,p);if(host_solid[a]||host_solid[b])return false;
                seed=host_fluid[a]||host_fluid[b];return true;
            };
            int d=int(probe.apic_node.component);auto* q=probe.apic_node.mapped;
            if(q[0]>=0&&q[1]>=0&&q[2]>=0&&q[0]<=p.nx&&q[1]<=p.ny&&q[2]<=p.nz){
                std::vector<int> distance(p.nf,-1);std::vector<unsigned> queue;unsigned start=face(q[0],q[1],q[2],p);queue.push_back(start);distance[start]=0;
                for(size_t head=0;head<queue.size();head++){
                    unsigned index=queue[head],rest=index;int x=rest%(p.nx+1);rest/=p.nx+1;int y=rest%(p.ny+1),z=rest/(p.ny+1);bool seed=false;
                    if(!properties(x,y,z,d,seed))continue;if(seed){support_distance=distance[index];break;}
                    for(int axis=0;axis<3;axis++)for(int sign=-1;sign<=1;sign+=2){
                        int xx=x+(axis==0)*sign,yy=y+(axis==1)*sign,zz=z+(axis==2)*sign;if(xx<0||yy<0||zz<0||xx>p.nx||yy>p.ny||zz>p.nz)continue;
                        unsigned j=face(xx,yy,zz,p);bool other_seed=false;if(distance[j]<0&&properties(xx,yy,zz,d,other_seed)){distance[j]=distance[index]+1;queue.push_back(j);}
                    }
                }
            }
        }
        char buffer[1500];std::snprintf(buffer,sizeof buffer,
            "; first_marker=%u reasons=%u source=(%.9g,%.9g,%.9g) midpoint=(%.9g,%.9g,%.9g) pressure_cell=(%d,%d,%d) fraction=%.9g fluid=%u face_valid_mask=%u reason_counts=[%u,%u,%u,%u,%u,%u] (newG2P,oldG2P,startAdv,midAdv,collision,nonfinite) apic_node_reason=%u component=%u original_node=(%d,%d,%d) mapped_node=(%d,%d,%d) open_face_seed_distance=%d",
            probe.id,probe.reasons,probe.source.x.x,probe.source.x.y,probe.source.x.z,probe.midpoint.x,probe.midpoint.y,probe.midpoint.z,probe.cell[0],probe.cell[1],probe.cell[2],probe.fraction,probe.fluid,probe.face_valid_mask,
            reasons[0],reasons[1],reasons[2],reasons[3],reasons[4],reasons[5],probe.apic_node.reason,probe.apic_node.component,
            probe.apic_node.original[0],probe.apic_node.original[1],probe.apic_node.original[2],probe.apic_node.mapped[0],probe.apic_node.mapped[1],probe.apic_node.mapped[2],support_distance);return buffer;
    }
    void advance(unsigned steps){
        require(!failed,"FLIP session is terminal after a rejected numerical step");require(steps<=10000,"FLIP advance exceeds10000 base steps");
        try{
            for(unsigned step=0;step<steps;step++){
                double remaining=config.base_dt_s;diag.last_substeps=0;
                unsigned surface_retries=0;
                while(remaining>config.base_dt_s*1e-12){
                    if(diag.last_substeps>=config.max_substeps){diag.timestep_cap_hits++;warning(LAB_FLIP_STEP_LIMIT);throw std::runtime_error("FLIP timestep needs more than max_substeps; no oversized step accepted");}
                    double dt=std::min({remaining,diag.advective_dt_s,diag.gravity_dt_s,diag.viscous_dt_s});
                    if(config.surface_tension_n_m>0)dt=std::min(dt,diag.capillary_dt_s);
#if defined(LAB_FLIP_GRID_CFL_HINT)
                    // Only a proposal hint from a PREVIOUS fully accepted
                    // state. Headroom avoids solving twice just to discover
                    // a small acceleration-induced CFL reduction. The actual
                    // current-grid/marker checks below still decide acceptance.
                    dt=std::min(dt,accepted_grid_cfl_hint_s);
#endif
                    require(dt>0&&std::isfinite(dt),"invalid FLIP adaptive timestep");
                    Scalar pressure_result{};Stats projection{},walls{},moved{},volume{};CapillaryStats trial_surface{};
                    double relative=0,volume_error=0,next_grid_hint=1e30;bool accepted=false;unsigned long long trial_air=0;
                    for(unsigned attempt=0;attempt<16;attempt++){
                        projection_trial_count++;
                        build_grid(current.p,true);
                        // Particle-to-grid transfer is not divergence-preserving.
                        // Project BOTH fields used by centered advection. Keep
                        // raw old_velocity separately: FLIP must still receive
                        // the complete raw-grid -> final-grid pressure impulse.
                        Scalar start_result=solve_pressure(dt);
                        double start_relative=std::sqrt(start_result.rr/std::max(start_result.bb,1e-30));
                        unsigned start_bits=read_flags();
                        if(!start_result.converged||start_result.invalid)start_bits|=LAB_FLIP_PRESSURE_NOT_CONVERGED;
                        if(start_bits){warning(start_bits);throw std::runtime_error("FLIP beginning-field projection failed; trial rolled back");}
                        if(config.surface_tension_n_m>0){
                            accepted_capillary_geometry_valid=true;accepted_capillary_geometry_substep=diag.total_substeps;
                        }
                        V start_components{},end_components{};
                        project_faces<<<face_blocks(),BLOCK,0,stream>>>(p,f,dt);Stats start_projection=grid_stats(true),start_walls=wall_stats(&start_components);
                        if(dt*start_projection.max_div>1e-4||start_projection.invalid||start_walls.invalid||start_walls.max_wall>0){warning(LAB_FLIP_DIVERGENCE_LIMIT|start_projection.invalid|start_walls.invalid);throw std::runtime_error("FLIP beginning-field divergence/wall flux failed; trial rolled back");}
                        extrapolate_velocity();
                        check(cudaMemcpyAsync(advection_start.p,velocity.p,3*p.nf*sizeof(float),cudaMemcpyDeviceToDevice,stream),"save projected FLIP advection start");
                        check(cudaMemcpyAsync(advection_valid.p,valid.p,3*p.nf*sizeof(unsigned char),cudaMemcpyDeviceToDevice,stream),"save projected FLIP advection validity");
                        check(cudaMemcpyAsync(velocity.p,old_velocity.p,3*p.nf*sizeof(float),cudaMemcpyDeviceToDevice,stream),"restore raw pre-force FLIP grid");
                        check(cudaMemcpyAsync(valid.p,old_valid.p,3*p.nf*sizeof(unsigned char),cudaMemcpyDeviceToDevice,stream),"restore raw pre-force FLIP validity");
                        apply_body_forces<<<face_blocks(),BLOCK,0,stream>>>(p,f,float(dt));std::swap(velocity.p,work_velocity.p);f.velocity=velocity.p;f.work_velocity=work_velocity.p;
                        // The beginning projection removes transfer divergence
                        // only. Apply the physical capillary impulse ONCE here.
                        pressure_result=solve_pressure(dt,true,true);relative=std::sqrt(pressure_result.rr/std::max(pressure_result.bb,1e-30));
                        unsigned bits=read_flags();if(!pressure_result.converged||pressure_result.invalid)bits|=LAB_FLIP_PRESSURE_NOT_CONVERGED;
                        if(bits){warning(bits);throw std::runtime_error("FLIP pressure solve failed its true residual or component compatibility gate; trial rolled back");}
                        if(config.surface_tension_n_m>0)project_capillary_faces<<<face_blocks(),BLOCK,0,stream>>>(p,f,capillary,dt,config.surface_tension_n_m);
                        else project_faces<<<face_blocks(),BLOCK,0,stream>>>(p,f,dt);
                        projection=grid_stats(true);walls=wall_stats(&end_components);
                        if(dt*projection.max_div>1e-4||projection.invalid||walls.invalid||walls.max_wall>0){warning(LAB_FLIP_DIVERGENCE_LIMIT|projection.invalid|walls.invalid);throw std::runtime_error("FLIP final projected divergence/wall flux failed; trial rolled back");}
                        // Each trilinear component is bounded by the largest
                        // face magnitude (odd ghosts preserve its magnitude).
                        // sqrt(3)*maxFace is a conservative full velocity bound.
                        relative=std::max(relative,start_relative);pressure_result.iterations+=start_result.iterations;
                        projection.max_div=std::max(projection.max_div,start_projection.max_div);
                        double grid_speed_bound=std::sqrt(3.0)*std::max(walls.max_speed,start_walls.max_speed);
                        if(config.scenario==1&&config.surface_tension_n_m>0)
                            grid_speed_bound=rt0_transport_speed_bound(start_components,end_components);
                        if(dt*grid_speed_bound>config.cfl_factor*p.h){dt*=.5;continue;}
#if defined(LAB_FLIP_GRID_CFL_HINT)
                        next_grid_hint=grid_speed_bound>0?.9*config.cfl_factor*p.h/grid_speed_bound:1e30;
#endif
                        extrapolate_velocity();clear(advection_air_count.p,sizeof(unsigned long long));clear(unsupported_reasons.p,6*sizeof(unsigned));
                        check(cudaMemsetAsync(failure_probe.p,0xff,sizeof(FailureProbe),stream),"reset failed FLIP marker probe");
                        move_particles<<<marker_blocks(),BLOCK,0,stream>>>(p,f,current.p,next.p,contacts.p,float(dt));moved=particle_stats(next.p,contacts.p);
                        check(cudaMemcpyAsync(&trial_air,advection_air_count.p,sizeof trial_air,cudaMemcpyDeviceToHost,stream),"read FLIP advection support count");
                        bits=read_flags()|moved.invalid;
                        double trial_energy=closed_energy(moved);
                        if(config.surface_tension_n_m==0&&(!std::isfinite(trial_energy)||trial_energy>1.01*initial_total_energy_J+interaction_work_J+energy_absolute_floor_J)){
                            warning(LAB_FLIP_ENERGY_LIMIT);throw std::runtime_error("FLIP/APIC closed-system total energy exceeds initial+1% plus external work; trial rolled back");
                        }
                        if(dt*moved.max_speed>config.cfl_factor*p.h){dt*=.5;continue;}
                        if(bits){warning(bits);throw std::runtime_error("FLIP particle interpolation/collision trial failed; markers and clock rolled back"+particle_failure_context());}
                        if(config.surface_tension_n_m>0){
                            advect_interface(float(dt));bits=read_flags();
                            if(bits){warning(bits);throw std::runtime_error("Could not transport the liquid surface using the available grid velocities; last accepted state retained");}
                            bits=begin_pls_trial(float(dt));
                            if(bits){warning(bits);throw std::runtime_error("Could not advance an air-side surface tracer; last accepted state retained");}
                            correct_pls_interface();bits=read_flags();
                            if(bits){warning(bits);throw std::runtime_error("FLIP first PLS correction failed; trial rolled back");}
                            maintain_interface_distance();bits=read_flags();
                            if(bits){warning(bits);throw std::runtime_error("FLIP interface-preserving distance maintenance failed; trial rolled back");}
                            correct_pls_interface();bits=read_flags();
                            if(bits){warning(bits);throw std::runtime_error("FLIP second PLS correction failed; trial rolled back");}
                            if(isolated_capillary_drop())correct_droplet_volume();
                            finish_pls_trial();bits=read_flags();
                            if(bits){warning(bits);throw std::runtime_error("FLIP PLS tracer replenishment failed; trial rolled back");}
                        }
                        // Re-scatter provisional markers to validate the actually
                        // accepted geometry and volume, not the pre-advection field.
                        build_geometry(next.p,true);volume=grid_stats(false);bits=read_flags()|volume.invalid;
                        if(config.surface_tension_n_m>0){
                            trial_surface=capillary_stats();bits|=trial_surface.invalid;
                            collect_pls_trial();
                            if(!(trial_surface.area>=0)||(trial_surface.area==0&&trial_surface.interfaces))bits|=LAB_FLIP_CAPILLARY_UNRESOLVED;
                            double interface_error=trial_surface.volume/diag.initial_interface_volume_m3-1;
                            if(!(trial_surface.volume>0)||!std::isfinite(interface_error)||std::abs(interface_error)>config.volume_warning_fraction)bits|=LAB_FLIP_VOLUME_WARNING;
                            trial_energy+=config.surface_tension_n_m*trial_surface.area;
                            if(!std::isfinite(trial_energy)||trial_energy>1.01*initial_total_energy_J+interaction_work_J+energy_absolute_floor_J){
                                warning(LAB_FLIP_ENERGY_LIMIT);throw std::runtime_error("FLIP/APIC kinetic+gravitational+surface energy exceeds initial+1% plus external work; trial rolled back");
                            }
                        }
                        volume_error=volume.reconstructed/diag.initial_reconstructed_volume_m3-1;
                        if(!std::isfinite(volume_error)||std::abs(volume_error)>config.volume_warning_fraction)bits|=LAB_FLIP_VOLUME_WARNING;
                        if(!volume.active)bits|=LAB_FLIP_UNSUPPORTED_CELL;
                        if(bits){
                            if(bits&LAB_FLIP_CAPILLARY_UNRESOLVED){
                                unsigned failures[3]{};
                                check(cudaMemcpyAsync(failures,capillary_crossing_failures.p,sizeof failures,cudaMemcpyDeviceToHost,stream),"read surface reconstruction failures");sync();
                                // Near pinch-off a provisional advection can skip a resolved
                                // crossing. Retry from the accepted markers, tracers and phi.
                                // Every smaller trial still needs a measured pressure boundary.
                                if(bits==LAB_FLIP_CAPILLARY_UNRESOLVED&&failures[0]&&!failures[1]&&!failures[2]&&surface_retries<4&&attempt+1<16){
                                    ++surface_retries;dt*=.5;continue;
                                }
                                warning(bits);
                                if(failures[0])throw std::runtime_error("No resolved liquid surface crossing at a pressure boundary; last accepted state retained");
                                if(failures[1]||failures[2])throw std::runtime_error("Could not measure curvature at a liquid surface crossing; last accepted state retained");
                            }else warning(bits);
                            if(bits==LAB_FLIP_VOLUME_WARNING){
                                char reason[300];
                                if(config.surface_tension_n_m>0){
                                    double interface_error=trial_surface.volume/diag.initial_interface_volume_m3-1;
                                    std::snprintf(reason,sizeof reason,"Volume limit %.3f%% exceeded in trial: geometric interface %+.4f%%, marker-CIC %+.4f%%. Last accepted state retained.",
                                        100*config.volume_warning_fraction,100*interface_error,100*volume_error);
                                }else{
                                    std::snprintf(reason,sizeof reason,"Marker-CIC volume drift %+.4f%% exceeded the %.3f%% limit in trial. Last accepted state retained.",
                                        100*volume_error,100*config.volume_warning_fraction);
                                }
                                throw std::runtime_error(reason);
                            }
                            throw std::runtime_error("FLIP provisional reconstructed volume/support failed; trial rolled back");
                        }
                        accepted=true;break;
                    }
                    if(!accepted){diag.timestep_cap_hits++;warning(LAB_FLIP_STEP_LIMIT);throw std::runtime_error("FLIP provisional CFL did not resolve in16 retries; trial rolled back");}
                    if(config.surface_tension_n_m>0)
                        store_force_pressure<<<cells_blocks(),BLOCK,0,stream>>>(p.nc,pressure.p,beginning_pressure.p,accepted_force_pressure.p);
                    std::swap(current.p,next.p);diag.time_s+=dt;remaining-=dt;diag.last_dt_s=dt;diag.last_substeps++;diag.total_substeps++;
                    std::swap(current_affine.p,next_affine.p);
                    if(config.surface_tension_n_m>0){
                        std::swap(current_phi.p,next_phi.p);std::swap(current_negative_radius.p,next_negative_radius.p);
                        std::swap(current_positive.p,next_positive.p);positive_count=pending_pls.positive_count;update_pls(pending_pls);
                        accepted_capillary_geometry_valid=true;accepted_capillary_geometry_substep=diag.total_substeps;
                    }
#if defined(LAB_FLIP_GRID_CFL_HINT)
                    accepted_grid_cfl_hint_s=next_grid_hint;
#endif
                    nonfluid_marker_stage_count+=trial_air;
                    diag.pressure_iterations=pressure_result.iterations;diag.pressure_iterations_total+=pressure_result.iterations;
                    diag.pressure_relative_residual=relative;diag.max_divergence_s_inv=projection.max_div;diag.rms_divergence_s_inv=std::sqrt(projection.div2/std::max(1u,projection.active));
                    diag.max_wall_normal_speed_m_s=walls.max_wall;diag.collision_corrections+=moved.collisions;update_geometry(volume);
                    if(isolated_capillary_drop()){
                        const double raw=pending_pls.after_volume[1];
                        drop_volume.raw_relative_error=raw/diag.initial_interface_volume_m3-1;
                        drop_volume.max_abs_raw_relative_error=std::max(drop_volume.max_abs_raw_relative_error,std::abs(drop_volume.raw_relative_error));
                        drop_volume.phi_offset_m=pending_pls.volume_offset_m;
                        drop_volume.volume_change_m3=drop_volume.phi_offset_m!=0?trial_surface.volume-raw:0;
                        drop_volume.net_volume_change_m3+=drop_volume.volume_change_m3;
                    }
                    if(config.surface_tension_n_m>0){update_capillary(trial_surface);max_interface_volume_error_seen=std::max(max_interface_volume_error_seen,std::abs(diag.relative_interface_volume_error));}
                    update_particles(moved);
                    if(initial_total_energy_J>0)max_relative_total_energy_gain_seen=std::max(max_relative_total_energy_gain_seen,(total_energy_J-interaction_work_J-initial_total_energy_J)/initial_total_energy_J);
                    max_dimensionless_divergence_seen=std::max(max_dimensionless_divergence_seen,dt*projection.max_div);
                    max_projection_relative_residual_seen=std::max(max_projection_relative_residual_seen,relative);max_volume_error_seen=std::max(max_volume_error_seen,std::abs(volume_error));
                }
                diag.completed_base_steps++;
            }
        }catch(...){failed=true;throw;}
    }
    void sample(unsigned capacity,float* output,unsigned* written){
        require(written,"FLIP written pointer is null");*written=0;require(capacity<=1048576,"FLIP sample capacity exceeds one million");
        unsigned count=std::min(capacity,p.np);if(!count)return;require(output,"FLIP sample output is null");
        sample_particles<<<(count+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(current.p,p.np,count,p.rho,samples.p);
        check(cudaMemcpyAsync(output,samples.p,size_t(count)*8*sizeof(float),cudaMemcpyDeviceToHost,stream),"download FLIP samples");sync();*written=count;
    }
};
} // namespace

extern "C" int lab_flip_create(const LabFlipConfig* c,void** handle,char* error,size_t cap){
    if(handle)*handle=nullptr;try{require(c&&handle,"null FLIP configuration/handle");require(c->abi_version==2,"unsupported FLIP ABI");auto s=std::make_unique<Solver>(*c);*handle=s.release();return 0;}catch(const std::exception& e){return failure(error,cap,e.what());}catch(...){return failure(error,cap,"unknown FLIP creation failure");}
}
extern "C" int lab_flip_impulse(void* handle,const double* center,const double* direction,char* error,size_t cap){
    try {
        auto* s=static_cast<Solver*>(handle);
        require(s && !s->failed,"liquid solver unavailable");
        auto impulse=make_liquid_impulse(s->config,center,direction,.24);
        double before=s->diag.kinetic_energy_J;
        apply_liquid_impulse<<<s->marker_blocks(),BLOCK,0,s->stream>>>(s->current.p,s->p.np,impulse);
        // Positions and affine velocities are fixed during the kick. The signed
        // change in kinetic energy is exactly the work supplied by the brush.
        s->update_particles(s->particle_stats(s->current.p,nullptr));
        s->interaction_work_J+=s->diag.kinetic_energy_J-before;
        return 0;
    } catch(const std::exception& e){return failure(error,cap,e.what());}
}
extern "C" int lab_flip_advance(void* handle,uint32_t steps,LabFlipDiagnostics* out,char* error,size_t cap){
    auto* s=static_cast<Solver*>(handle);try{require(s&&out,"null FLIP handle/diagnostics");s->advance(steps);*out=s->diag;return 0;}catch(const std::exception& e){if(s&&out)*out=s->diag;return failure(error,cap,e.what());}catch(...){if(s&&out)*out=s->diag;return failure(error,cap,"unknown FLIP advance failure");}
}
extern "C" int lab_flip_diagnostics(void* handle,LabFlipDiagnostics* out,char* error,size_t cap){
    try{require(handle&&out,"null FLIP handle/diagnostics");*out=static_cast<Solver*>(handle)->diag;return 0;}catch(const std::exception& e){return failure(error,cap,e.what());}catch(...){return failure(error,cap,"unknown FLIP diagnostic failure");}
}
extern "C" int lab_flip_drop_volume(void* handle,LabDropVolumeDiagnostics* out,char* error,size_t cap){
    try{require(handle&&out,"null drop-volume diagnostics");*out=static_cast<Solver*>(handle)->drop_volume;return 0;}
    catch(const std::exception& e){return failure(error,cap,e.what());}
}
extern "C" int lab_flip_sample(void* handle,uint32_t capacity,float* out,uint32_t* written,char* error,size_t cap){
    if(written)*written=0;try{require(handle,"null FLIP handle");static_cast<Solver*>(handle)->sample(capacity,out,written);return 0;}catch(const std::exception& e){return failure(error,cap,e.what());}catch(...){return failure(error,cap,"unknown FLIP sample failure");}
}
extern "C" int lab_flip_surface(void* handle,unsigned char* out,size_t cells,char* error,size_t cap){
    try{
        auto* s=static_cast<Solver*>(handle);
        require(s&&out&&s->config.surface_tension_n_m>0&&cells==s->p.nc,"invalid capillary preview grid");
        auto* packed=reinterpret_cast<unsigned char*>(s->samples.p);
        pack_surface_distance<<<s->cells_blocks(),BLOCK,0,s->stream>>>(s->current_phi.p,s->p.nc,s->p.h,packed);
        check(cudaMemcpyAsync(out,packed,cells,cudaMemcpyDeviceToHost,s->stream),"download capillary preview");s->sync();return 0;
    }catch(const std::exception& e){return failure(error,cap,e.what());}catch(...){return failure(error,cap,"unknown capillary preview failure");}
}
extern "C" void lab_flip_destroy(void* handle){delete static_cast<Solver*>(handle);}
extern "C" int lab_flip_geometry(const LabFlipConfig* c,uint32_t capacity,double* out,uint32_t* written,char* error,size_t cap){
    if(written)*written=0;try{require(c&&written,"null FLIP geometry input");require(c->abi_version==2,"unsupported FLIP ABI");validate(*c);auto b=geometry(*c);require(capacity>=b.size()&&(b.empty()||out),"FLIP geometry capacity too small");for(size_t i=0;i<b.size();i++)std::copy(b[i].begin(),b[i].end(),out+6*i);*written=unsigned(b.size());return 0;}catch(const std::exception& e){return failure(error,cap,e.what());}catch(...){return failure(error,cap,"unknown FLIP geometry failure");}
}

#ifdef LAB_FLIP_TEST_MAIN
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
__global__ void probe_vectors(Params p,Fields f,double* a,double* b){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    bool active=f.fluid[i]&&!pinned(i,f);a[i]=active?(sin(.17*x+.21*y+.13*z)+.03*x*y):0;
    b[i]=active?(cos(.31*x-.19*y+.23*z)-.02*y*z):0;
}
__global__ void probe_velocity(Params p,Fields f,const double* exact,double dt){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=3*p.nf)return;unsigned a,b;int d=int(i/p.nf);
    if(!face_cells(i%p.nf,d,p,a,b)||f.solid[a]||f.solid[b]||(!f.fluid[a]&&!f.fluid[b])){f.velocity[i]=0;return;}
    double gradient=exact[b]-exact[a];if(!f.fluid[a])gradient=exact[b]/theta(b,a,f);if(!f.fluid[b])gradient=-exact[a]/theta(a,b,f);
    f.velocity[i]=float(dt/(p.rho*p.h)*gradient);
}
__global__ void probe_affine(Params p,Particle* particles){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.np)return;
    V center=p.domain*.5f,delta=particles[i].x-center;
    particles[i].x=center+V{3*delta.x,delta.y/3,delta.z};
}
#if defined(LAB_FLIP_APIC)
struct RollbackMetrics {
    unsigned cases=0,pressure_flags=0,prefix_flags=0;double prefix_time=0;
    bool pressure_unchanged=false,pressure_retry=false,prefix_accepted=false,prefix_affine=false,prefix_retry=false;
};
struct AcceptedStateBytes {
    std::vector<unsigned char> bytes;double time=0,last_dt=0;uint64_t base_steps=0,substeps=0;
};
AcceptedStateBytes capture_accepted_state(Solver& s){
    AcceptedStateBytes a;size_t particle_bytes=size_t(s.p.np)*sizeof(Particle),affine_bytes=size_t(s.p.np)*sizeof(Affine);
    a.bytes.resize(particle_bytes+affine_bytes);
    check(cudaMemcpyAsync(a.bytes.data(),s.current.p,particle_bytes,cudaMemcpyDeviceToHost,s.stream),"capture rollback particle bytes");
    check(cudaMemcpyAsync(a.bytes.data()+particle_bytes,s.current_affine.p,affine_bytes,cudaMemcpyDeviceToHost,s.stream),"capture rollback affine bytes");s.sync();
    a.time=s.diag.time_s;a.last_dt=s.diag.last_dt_s;a.base_steps=s.diag.completed_base_steps;a.substeps=s.diag.total_substeps;return a;
}
bool same_accepted_state(const AcceptedStateBytes& a,const AcceptedStateBytes& b){
    return a.bytes==b.bytes&&a.time==b.time&&a.last_dt==b.last_dt&&a.base_steps==b.base_steps&&a.substeps==b.substeps;
}
bool rejects_advance(Solver& s){try{s.advance(1);return false;}catch(const std::exception&){return true;}}
RollbackMetrics rollback_probe(const LabFlipConfig& source){
    RollbackMetrics result;LabFlipConfig c=source;c.scenario=0;c.base_dt_s=.001;c.max_substeps=64;c.pressure_max_iterations=1;
    for(int d=0;d<3;d++){c.domain_size_m[d]=24*c.spacing_m;c.fluid_min_m[d]=0;c.fluid_max_m[d]=(d==1?12:24)*c.spacing_m;c.initial_velocity_m_s[d]=0;}
    {
        Solver pressure_failure(c);auto before=capture_accepted_state(pressure_failure);
        require(rejects_advance(pressure_failure),"one-iteration pressure fixture did not reject");result.pressure_flags=pressure_failure.diag.status_flags;
        require(result.pressure_flags&LAB_FLIP_PRESSURE_NOT_CONVERGED,"pressure rollback fixture failed for the wrong reason");
        result.pressure_unchanged=same_accepted_state(before,capture_accepted_state(pressure_failure));
        result.pressure_retry=rejects_advance(pressure_failure)&&same_accepted_state(before,capture_accepted_state(pressure_failure));
        require(result.pressure_unchanged&&result.pressure_retry,"pressure rejection or terminal retry changed accepted particle/affine state or clock");result.cases++;
    }
    c.base_dt_s=.05;c.max_substeps=1;c.pressure_max_iterations=256;
    for(int d=0;d<3;d++){c.fluid_min_m[d]=6*c.spacing_m;c.fluid_max_m[d]=18*c.spacing_m;}
    {
        Solver prefix(c);std::vector<Particle> particles(prefix.p.np);std::vector<Affine> affine(prefix.p.np);
        check(cudaMemcpyAsync(particles.data(),prefix.current.p,particles.size()*sizeof(Particle),cudaMemcpyDeviceToHost,prefix.stream),"read prefix rollback fixture");prefix.sync();
        // A small divergence-free shear makes the hidden affine-state check
        // non-vacuous. This is test input, not a production velocity correction.
        for(unsigned i=0;i<prefix.p.np;i++){particles[i].v.x=.25f*(particles[i].x.y-.5f*prefix.p.domain.y);affine[i].row[0].y=.25f;}
        check(cudaMemcpyAsync(prefix.current.p,particles.data(),particles.size()*sizeof(Particle),cudaMemcpyHostToDevice,prefix.stream),"upload rollback shear particles");
        check(cudaMemcpyAsync(prefix.current_affine.p,affine.data(),affine.size()*sizeof(Affine),cudaMemcpyHostToDevice,prefix.stream),"upload rollback shear affine state");
        prefix.update_particles(prefix.particle_stats(prefix.current.p,nullptr));prefix.initial_total_energy_J=prefix.total_energy_J;
        require(rejects_advance(prefix),"one-substep fixture did not reach its base-step cap");result.prefix_flags=prefix.diag.status_flags;
        require(result.prefix_flags==LAB_FLIP_STEP_LIMIT,"accepted-prefix fixture failed for the wrong reason");
        result.prefix_time=prefix.diag.time_s;result.prefix_accepted=result.prefix_time>0&&result.prefix_time<c.base_dt_s&&prefix.diag.completed_base_steps==0&&prefix.diag.total_substeps==1;
        auto accepted=capture_accepted_state(prefix);
        check(cudaMemcpyAsync(affine.data(),prefix.current_affine.p,affine.size()*sizeof(Affine),cudaMemcpyDeviceToHost,prefix.stream),"read retained rollback affine state");prefix.sync();
        for(const auto& a:affine)for(V row:a.row)result.prefix_affine|=row.x!=0||row.y!=0||row.z!=0;
        result.prefix_retry=rejects_advance(prefix)&&same_accepted_state(accepted,capture_accepted_state(prefix));
        require(result.prefix_accepted&&result.prefix_affine&&result.prefix_retry,"capped accepted prefix lost its particle/affine state or clock");result.cases++;
    }
    return result;
}
struct WarpScatterMetrics {unsigned cases=0;double max_error=0;};
__global__ void probe_warp_scatter(Fields f,unsigned count,unsigned pattern){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    if(pattern==2&&i%3==1)return;if(pattern==3&&((i&7)==2||(i&7)==5))return;
    unsigned key=pattern==0?0:pattern==1?i%7:pattern==2?(i*5)%13:i%2;
    float weight=float(i%8+1)*.125f,momentum=pattern==3?0:weight*float(int(i%13)-6)*.0625f;
#if defined(LAB_FLIP_P2G_WARP)
    apic_warp_deposit(f,key,weight,momentum);
#else
    atomicAdd(f.face_weight+key,weight);atomicAdd(f.velocity+key,momentum);
#endif
}
WarpScatterMetrics warp_scatter_probe(Solver& s){
    Buffer<float> sums;sums.alloc(32);Fields f=s.f;f.face_weight=sums.p;f.velocity=sums.p+16;WarpScatterMetrics result;
    for(unsigned count:{1u,2u,7u,17u,31u,33u,63u,65u,127u,128u,129u})for(unsigned pattern=0;pattern<4;pattern++){
        s.clear(sums.p,32*sizeof(float));probe_warp_scatter<<<(count+BLOCK-1)/BLOCK,BLOCK,0,s.stream>>>(f,count,pattern);
        std::array<float,32> actual{},expected{};check(cudaMemcpyAsync(actual.data(),sums.p,32*sizeof(float),cudaMemcpyDeviceToHost,s.stream),"read paired warp scatter probe");s.sync();
        for(unsigned i=0;i<count;i++){
            if(pattern==2&&i%3==1)continue;if(pattern==3&&((i&7)==2||(i&7)==5))continue;
            unsigned key=pattern==0?0:pattern==1?i%7:pattern==2?(i*5)%13:i%2;
            float weight=float(i%8+1)*.125f,momentum=pattern==3?0:weight*float(int(i%13)-6)*.0625f;expected[key]+=weight;expected[16+key]+=momentum;
        }
        for(unsigned i=0;i<32;i++){require(std::isfinite(actual[i]),"nonfinite paired warp scatter probe");result.max_error=std::max(result.max_error,double(std::abs(actual[i]-expected[i])));}
        result.cases++;
    }
    require(result.max_error==0,"paired warp scatter lost/duplicated a partial or divergent lane");return result;
}
struct SupportMetrics {unsigned samples=0,missing_four=0,missing_final=0;};
__global__ void probe_apic_support(Params p,Fields f,const V* points,unsigned count,unsigned* missing){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    bool okay=true;Affine affine{};NodeProbe detail{};gather_apic(points[i],p,f,f.velocity,f.valid,affine,&okay,&detail);missing[i]=!okay;
}
SupportMetrics support_probe(Solver& s){
    require(s.p.nboxes==4,"APIC support probe requires maze geometry");
    // Isolate a single material cell immediately in FRONT of the second
    // baffle, midway through its thickness. Its reflected quadratic nodes
    // straddle the front/lower/upper corner, reproducing the actual late-run
    // missing-node geometry without requiring a particular fluid trajectory.
    Box b=s.p.boxes[1];int x=s.p.nx/2,y=int(.5f*(b.lo.y+b.hi.y)/s.p.h),z=int(roundf(b.lo.z/s.p.h))-1;
    require(cell_inside(x,y,z,s.p),"APIC support probe cell outside grid");unsigned index=cell(x,y,z,s.p);unsigned char is_solid=0;
    check(cudaMemcpyAsync(&is_solid,s.solid.p+index,1,cudaMemcpyDeviceToHost,s.stream),"read APIC support probe solid");s.sync();require(!is_solid,"APIC support probe cell is solid");
    std::vector<V> points;for(float dz:{.01f,.25f,.5f,.75f,.99f})for(float dy:{.01f,.25f,.5f,.75f,.99f})for(float dx:{.01f,.25f,.5f,.75f,.99f})points.push_back({(x+dx)*s.p.h,(y+dy)*s.p.h,(z+dz)*s.p.h});
    Buffer<V> queries;Buffer<unsigned> missing;queries.alloc(points.size());missing.alloc(points.size());
    check(cudaMemcpyAsync(queries.p,points.data(),points.size()*sizeof(V),cudaMemcpyHostToDevice,s.stream),"upload APIC support queries");
    s.clear(s.fluid.p,s.p.nc);s.clear(s.fraction.p,s.p.nc*sizeof(float));s.clear(s.pressure.p,s.p.nc*sizeof(double));s.clear(s.velocity.p,3*s.p.nf*sizeof(float));
    unsigned char wet=1;float fraction=1;check(cudaMemcpyAsync(s.fluid.p+index,&wet,1,cudaMemcpyHostToDevice,s.stream),"set APIC support fluid");
    check(cudaMemcpyAsync(s.fraction.p+index,&fraction,sizeof(float),cudaMemcpyHostToDevice,s.stream),"set APIC support fraction");
    project_faces<<<s.face_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,0);
    SupportMetrics result;result.samples=unsigned(points.size());std::vector<unsigned> host(points.size());
    for(unsigned layer=1;layer<=VELOCITY_EXTRAPOLATION_LAYERS;layer++){
        extrapolate<<<s.face_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,s.velocity.p,s.valid.p,s.work_velocity.p,s.work_valid.p);
        std::swap(s.velocity.p,s.work_velocity.p);std::swap(s.valid.p,s.work_valid.p);s.f.velocity=s.velocity.p;s.f.work_velocity=s.work_velocity.p;s.f.valid=s.valid.p;s.f.work_valid=s.work_valid.p;
        if(layer!=4&&layer!=VELOCITY_EXTRAPOLATION_LAYERS)continue;
        probe_apic_support<<<(points.size()+BLOCK-1)/BLOCK,BLOCK,0,s.stream>>>(s.p,s.f,queries.p,unsigned(points.size()),missing.p);
        check(cudaMemcpyAsync(host.data(),missing.p,host.size()*sizeof(unsigned),cudaMemcpyDeviceToHost,s.stream),"read APIC support coverage");s.sync();unsigned count=0;for(auto value:host)count+=value;
        if(layer==4)result.missing_four=count;if(layer==VELOCITY_EXTRAPOLATION_LAYERS)result.missing_final=count;
    }
    require(result.missing_four>0,"APIC support probe did not reproduce four-layer corner failure");
    require(result.missing_final==0,"APIC support band does not cover isolated-cell corner stencil");return result;
}
struct TransferMetrics {
    double affine_velocity_error=0,affine_matrix_error=0,momentum_error=0,angular_error=0,energy_gain=0;
};
struct TransferTotals {double momentum[3]{},angular[3]{},energy=0;};
TransferTotals particle_transfer_totals(const std::vector<Particle>& a,const std::vector<Affine>& affine,double mass,double h){
    TransferTotals t;double d=h*h/4;
    for(size_t i=0;i<a.size();i++){
        V x=a[i].x,v=a[i].v;const auto& c=affine[i];
        t.momentum[0]+=mass*v.x;t.momentum[1]+=mass*v.y;t.momentum[2]+=mass*v.z;
        t.angular[0]+=mass*(double(x.y)*v.z-double(x.z)*v.y+d*(double(c.row[2].y)-c.row[1].z));
        t.angular[1]+=mass*(double(x.z)*v.x-double(x.x)*v.z+d*(double(c.row[0].z)-c.row[2].x));
        t.angular[2]+=mass*(double(x.x)*v.y-double(x.y)*v.x+d*(double(c.row[1].x)-c.row[0].y));
        double norm=0;for(auto row:c.row)norm+=double(row.x)*row.x+double(row.y)*row.y+double(row.z)*row.z;
        t.energy+=.5*mass*(double(v.x)*v.x+double(v.y)*v.y+double(v.z)*v.z+d*norm);
    }
    return t;
}
double vector_relative_error(const double* a,const double* b){double error=0,norm=0;for(int d=0;d<3;d++){error+=std::pow(a[d]-b[d],2);norm+=b[d]*b[d];}return std::sqrt(error/std::max(norm,1e-30));}
TransferMetrics transfer_probe(Solver& s,unsigned cycles,bool walls){
    std::vector<Particle> particles(s.p.np),after(s.p.np);std::vector<Affine> affine(s.p.np),after_affine(s.p.np);
    check(cudaMemcpyAsync(particles.data(),s.current.p,s.p.np*sizeof(Particle),cudaMemcpyDeviceToHost,s.stream),"read APIC probe markers");s.sync();
    TransferMetrics metrics;Affine exact{{{.7f,-1.2f,.3f},{.4f,.2f,-.8f},{-.5f,.9f,1.1f}}};
    auto upload=[&]{check(cudaMemcpyAsync(s.current.p,particles.data(),s.p.np*sizeof(Particle),cudaMemcpyHostToDevice,s.stream),"upload APIC probe velocities");
        check(cudaMemcpyAsync(s.current_affine.p,affine.data(),s.p.np*sizeof(Affine),cudaMemcpyHostToDevice,s.stream),"upload APIC probe affine state");};
    auto transfer=[&]{
        move_particles<<<s.marker_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,s.current.p,s.next.p,s.contacts.p,0);
        require(!s.read_flags(),"APIC transfer probe raised a support/finite flag");
        check(cudaMemcpyAsync(after.data(),s.next.p,s.p.np*sizeof(Particle),cudaMemcpyDeviceToHost,s.stream),"read APIC transfer particles");
        check(cudaMemcpyAsync(after_affine.data(),s.next_affine.p,s.p.np*sizeof(Affine),cudaMemcpyDeviceToHost,s.stream),"read APIC transfer moments");s.sync();
    };
    if(!walls){
        for(unsigned i=0;i<s.p.np;i++){
            // Irregular subcell phases, with full support well inside the tank.
            particles[i].x=particles[i].x+V{float(.13*std::sin(i*.71)*s.p.h),float(.11*std::sin(i*.43)*s.p.h),float(.09*std::cos(i*.37)*s.p.h)};
            particles[i].v={.125f+dot(exact.row[0],particles[i].x),-.0625f+dot(exact.row[1],particles[i].x),.03125f+dot(exact.row[2],particles[i].x)};affine[i]=exact;
        }
        upload();s.build_grid(s.current.p);transfer();
        for(unsigned i=0;i<s.p.np;i++){
            V e=after[i].v-particles[i].v;metrics.affine_velocity_error=std::max(metrics.affine_velocity_error,double(std::sqrt(dot(e,e))));
            for(int d=0;d<3;d++)for(int axis=0;axis<3;axis++)metrics.affine_matrix_error=std::max(metrics.affine_matrix_error,double(std::abs(component(after_affine[i].row[d],axis)-component(exact.row[d],axis))));
        }
    }
    for(unsigned i=0;i<s.p.np;i++){
        particles[i].v={float(.125+.1*std::sin(.37*i)),float(-.0625+.07*std::cos(.51*i)),float(.03125+.09*std::sin(.23*i))};
        for(int d=0;d<3;d++)affine[i].row[d]={float(20*std::sin(.19*i+d)),float(15*std::cos(.27*i+2*d)),float(17*std::sin(.11*i+3*d))};
    }
    upload();std::vector<float> velocity(3*s.p.nf),weight(3*s.p.nf);
    for(unsigned iteration=0;iteration<std::max(1u,cycles);iteration++){
        auto before=particle_transfer_totals(particles,affine,s.marker_mass,s.p.h);s.build_grid(s.current.p);
        check(cudaMemcpyAsync(velocity.data(),s.velocity.p,velocity.size()*sizeof(float),cudaMemcpyDeviceToHost,s.stream),"read APIC transfer grid velocities");
        check(cudaMemcpyAsync(weight.data(),s.face_weight.p,weight.size()*sizeof(float),cudaMemcpyDeviceToHost,s.stream),"read APIC transfer grid masses");s.sync();
        TransferTotals grid;
        for(int d=0;d<3;d++)for(unsigned f=0;f<s.p.nf;f++){
            double mass=s.marker_mass*weight[d*s.p.nf+f],u=velocity[d*s.p.nf+f];grid.momentum[d]+=mass*u;grid.energy+=.5*mass*u*u;
            unsigned index=f;int x=index%(s.p.nx+1);index/=s.p.nx+1;int y=index%(s.p.ny+1),z=index/(s.p.ny+1);
            double point[3]={(x+(d==0?0:.5))*s.p.h,(y+(d==1?0:.5))*s.p.h,(z+(d==2?0:.5))*s.p.h};
            if(d==0){grid.angular[1]+=point[2]*mass*u;grid.angular[2]-=point[1]*mass*u;}
            if(d==1){grid.angular[0]-=point[2]*mass*u;grid.angular[2]+=point[0]*mass*u;}
            if(d==2){grid.angular[0]+=point[1]*mass*u;grid.angular[1]-=point[0]*mass*u;}
        }
        transfer();auto final=particle_transfer_totals(after,after_affine,s.marker_mass,s.p.h);
        if(!walls){metrics.momentum_error=std::max({metrics.momentum_error,vector_relative_error(grid.momentum,before.momentum),vector_relative_error(final.momentum,grid.momentum)});
            metrics.angular_error=std::max({metrics.angular_error,vector_relative_error(grid.angular,before.angular),vector_relative_error(final.angular,grid.angular)});}
        metrics.energy_gain=std::max({metrics.energy_gain,(grid.energy-before.energy)/std::max(before.energy,1e-30),(final.energy-grid.energy)/std::max(before.energy,1e-30)});
        std::swap(s.current.p,s.next.p);std::swap(s.current_affine.p,s.next_affine.p);particles.swap(after);affine.swap(after_affine);
    }
    s.update_particles(s.particle_stats(s.current.p,nullptr));return metrics;
}
#endif
int main(int argc,char** argv){
    try{
        std::string name=argc>1?argv[1]:"maze";unsigned steps=argc>2?unsigned(std::stoul(argv[2])):20;
        LabFlipConfig c{};c.abi_version=2;c.scenario=name=="maze"||name=="support"?2:0;c.max_particles=2000000;c.max_substeps=64;c.wall_mask=63;c.pressure_max_iterations=argc>5?unsigned(std::stoul(argv[5])):256;c.markers_per_axis=argc>6?unsigned(std::stoul(argv[6])):2;
        c.spacing_m=argc>3?std::stod(argv[3]):.0015;c.rest_density_kg_m3=1000;c.kinematic_viscosity_m2_s=1e-6;c.base_dt_s=argc>4?std::stod(argv[4]):.001;c.cfl_factor=.5;c.pressure_tolerance=1e-5;c.flip_ratio=.95;c.volume_warning_fraction=.03;
#if defined(LAB_FLIP_APIC)
        c.flip_ratio=0;
#endif
        c.gravity_m_s2[1]=-9.81;
        if(name=="maze"||name=="support"){
            double domain[]={.08,.12,.04},lo[]={.005,.101,.005},hi[]={.075,.116,.035};std::copy(domain,domain+3,c.domain_size_m);std::copy(lo,lo+3,c.fluid_min_m);std::copy(hi,hi+3,c.fluid_max_m);
        }else{
            for(int d=0;d<3;d++){c.domain_size_m[d]=24*c.spacing_m;c.fluid_min_m[d]=6*c.spacing_m;c.fluid_max_m[d]=18*c.spacing_m;}
            if(name=="hydrostatic"){for(int d=0;d<3;d++){c.fluid_min_m[d]=0;c.fluid_max_m[d]=(d==1?12:24)*c.spacing_m;}}
            else if(name=="freefall"||name=="rollback"){}
            else if(name=="prescribed"){c.gravity_m_s2[1]=0;c.initial_velocity_m_s[0]=.125;c.initial_velocity_m_s[2]=-.0625;}
            else if(name=="project"||name=="manufactured"||name=="multigrid"||name=="multigrid_closed"||name=="multigrid_components"){
                c.gravity_m_s2[1]=0;
                // Manufactured full tank explicitly exercises its all-Neumann
                // pressure nullspace. Project also exercises ghost-fluid faces.
                if(name=="manufactured"||name=="multigrid_closed")for(int d=0;d<3;d++){c.fluid_min_m[d]=0;c.fluid_max_m[d]=c.domain_size_m[d];}
            }
            else if(name=="scatter"){
                c.gravity_m_s2[1]=0;
                for(int d=0;d<3;d++){c.domain_size_m[d]=48*c.spacing_m;c.fluid_min_m[d]=18*c.spacing_m;c.fluid_max_m[d]=30*c.spacing_m;}
            }
            else if(name=="transfer"||name=="transfer_wall"||name=="warp_scatter"){
#if defined(LAB_FLIP_APIC)
                c.gravity_m_s2[1]=0;if(name=="transfer_wall"){c.fluid_min_m[0]=0;c.fluid_max_m[0]=8*c.spacing_m;}
#else
                throw std::runtime_error("transfer probes require TEST_APIC");
#endif
            }
            else throw std::runtime_error("unknown FLIP case (maze/freefall/hydrostatic/prescribed/project/manufactured)");
        }
        Solver s(c);LabFlipDiagnostics initial=s.diag;std::string error;
        double symmetry_error=0,manufactured_error=0,projection_ratio=0;
#if defined(LAB_FLIP_APIC)
        TransferMetrics transfer_metrics;SupportMetrics support_metrics;WarpScatterMetrics warp_metrics;RollbackMetrics rollback_metrics;
#endif
#if defined(LAB_FLIP_MULTIGRID)
        MgProbeMetrics mg_metrics;
#endif
        auto begin=std::chrono::steady_clock::now();try{
            if(name=="project"||name=="manufactured"){
                s.prepare_pressure(c.base_dt_s);s.sync();
                Buffer<double> a,b,aa,ab;a.alloc(s.p.nc);b.alloc(s.p.nc);aa.alloc(s.p.nc);ab.alloc(s.p.nc);
                probe_vectors<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,a.p,b.p);
                apply_matrix<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,a.p,aa.p);
                apply_matrix<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,b.p,ab.p);
                std::vector<double> ha(s.p.nc),hb(s.p.nc),haa(s.p.nc),hab(s.p.nc),solution(s.p.nc);
                for(auto entry:{std::pair<double*,double*>{ha.data(),a.p},{hb.data(),b.p},{haa.data(),aa.p},{hab.data(),ab.p}})
                    check(cudaMemcpyAsync(entry.first,entry.second,s.p.nc*sizeof(double),cudaMemcpyDeviceToHost,s.stream),"read projection probe");
                s.sync();double xay=0,yax=0,norm=0;for(unsigned i=0;i<s.p.nc;i++){xay+=ha[i]*hab[i];yax+=hb[i]*haa[i];norm+=std::abs(ha[i]*hab[i])+std::abs(hb[i]*haa[i]);}
                symmetry_error=std::abs(xay-yax)/std::max(norm,1e-30);
                if(name=="manufactured"){
                    check(cudaMemcpyAsync(s.rhs.p,aa.p,s.p.nc*sizeof(double),cudaMemcpyDeviceToDevice,s.stream),"set manufactured RHS");
                    auto result=s.solve_assembled();require(result.converged&&!result.invalid,"manufactured pressure solve did not converge");
                    check(cudaMemcpyAsync(solution.data(),s.pressure.p,s.p.nc*sizeof(double),cudaMemcpyDeviceToHost,s.stream),"read manufactured pressure");s.sync();
                    double error2=0,norm2=0;for(unsigned i=0;i<s.p.nc;i++){error2+=std::pow(solution[i]-ha[i],2);norm2+=ha[i]*ha[i];}manufactured_error=std::sqrt(error2/std::max(norm2,1e-30));
                    s.diag.pressure_relative_residual=std::sqrt(result.rr/std::max(result.bb,1e-30));s.diag.pressure_iterations=result.iterations;
                }else{
                    probe_velocity<<<s.face_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,a.p,c.base_dt_s);auto before=s.grid_stats(true);
                    auto result=s.solve_pressure(c.base_dt_s);require(result.converged&&!result.invalid,"projection probe solve did not converge");
                    project_faces<<<s.face_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,c.base_dt_s);auto after=s.grid_stats(true);
                    projection_ratio=std::sqrt(after.div2/std::max(before.div2,1e-30));s.diag.pressure_relative_residual=std::sqrt(result.rr/std::max(result.bb,1e-30));s.diag.pressure_iterations=result.iterations;
                    s.diag.max_divergence_s_inv=after.max_div;s.diag.rms_divergence_s_inv=std::sqrt(after.div2/std::max(1u,after.active));
                }
                unsigned bits=s.read_flags();require(!bits,"matrix probe raised an operator/component flag");
            }
            else if(name=="multigrid"||name=="multigrid_closed"||name=="multigrid_components"){
#if defined(LAB_FLIP_MULTIGRID)
                if(name=="multigrid_components"){
                    // Operator-only fixture: disconnected diagonal columns in
                    // the same 2x2 aggregates; no physical trajectory claimed.
                    std::vector<unsigned char> mask(s.p.nc);std::vector<float> fraction(s.p.nc);std::vector<unsigned> parent(s.p.nc),air(s.p.nc);
                    for(unsigned i=0;i<s.p.nc;i++){
                        int x,y,z;mg_coords(i,s.multigrid.levels[0],x,y,z);
                        mask[i]=((x==10&&y==10)||(x==11&&y==11))&&z>=6&&z<18;fraction[i]=mask[i]?1:0;parent[i]=i;
                    }
                    check(cudaMemcpyAsync(s.fluid.p,mask.data(),s.p.nc*sizeof(unsigned char),cudaMemcpyHostToDevice,s.stream),"set disconnected multigrid fluid mask");
                    check(cudaMemcpyAsync(s.fraction.p,fraction.data(),s.p.nc*sizeof(float),cudaMemcpyHostToDevice,s.stream),"set disconnected multigrid fractions");
                    check(cudaMemcpyAsync(s.parent.p,parent.data(),s.p.nc*sizeof(unsigned),cudaMemcpyHostToDevice,s.stream),"set disconnected multigrid parents");
                    check(cudaMemcpyAsync(s.has_air.p,air.data(),s.p.nc*sizeof(unsigned),cudaMemcpyHostToDevice,s.stream),"clear disconnected multigrid labels");s.sync();++s.mg_geometry_generation;
                }
                s.prepare_pressure(c.base_dt_s);mg_metrics=mg_probe(s.multigrid,s.p,s.f);require(!s.read_flags(),"multigrid matrix probe raised a numerical flag");
#else
                throw std::runtime_error("multigrid probes require TEST_MULTIGRID");
#endif
            }
#if defined(LAB_FLIP_APIC)
            else if(name=="transfer"||name=="transfer_wall"){transfer_metrics=transfer_probe(s,steps,name=="transfer_wall");}
            else if(name=="support"){support_metrics=support_probe(s);}
            else if(name=="warp_scatter"){warp_metrics=warp_scatter_probe(s);}
            else if(name=="rollback"){rollback_metrics=rollback_probe(c);}
#endif
            else if(name=="scatter"){
                // Fixed marker masses under the prescribed det(F)=3*(1/3)*1=1
                // map. This isolates CIC-clipped reconstruction response from
                // ANY integration, pressure, collision, or continuum compression.
                probe_affine<<<s.marker_blocks(),BLOCK,0,s.stream>>>(s.p,s.current.p);s.build_grid(s.current.p);
                s.update_geometry(s.grid_stats(false));s.update_particles(s.particle_stats(s.current.p,nullptr));
                require(!s.read_flags(),"determinant-one scatter probe has invalid support");
            }else if(name=="prescribed"){
                // Transfer-only constant-vector reproduction, no physical clock.
                move_particles<<<s.marker_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,s.current.p,s.next.p,s.contacts.p,0);
                require(!s.read_flags(),"prescribed transfer lacks interpolation support");std::swap(s.current.p,s.next.p);std::swap(s.current_affine.p,s.next_affine.p);s.update_particles(s.particle_stats(s.current.p,nullptr));
            }else s.advance(steps);
        }catch(const std::exception& e){error=e.what();}
        double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        std::vector<float> samples(size_t(s.p.np)*8);unsigned written;s.sample(s.p.np,samples.data(),&written);
        // Optional host-only canonical field artifact. Exclusive creation
        // prevents a typo from overwriting an existing validation snapshot.
        if(const char* path=std::getenv("LAB_FLIP_SAMPLE_DUMP")){
            require(*path,"empty LAB_FLIP_SAMPLE_DUMP path");FILE* file=std::fopen(path,"wbx");require(file,"cannot exclusively create FLIP sample dump");
            size_t count=std::fwrite(samples.data(),sizeof(float),size_t(written)*8,file);int closed=std::fclose(file);
            require(count==size_t(written)*8&&closed==0,"incomplete FLIP sample dump");
        }
        double com_error2=0,max_velocity_error=0;for(int d=0;d<3;d++){double exact=initial.center_of_mass_m[d]+c.initial_velocity_m_s[d]*s.diag.time_s+.5*c.gravity_m_s2[d]*s.diag.time_s*s.diag.time_s;com_error2+=std::pow(s.diag.center_of_mass_m[d]-exact,2);}
        unsigned below=0;double pressure_error=0,pressure_norm=0;uint64_t hash=14695981039346656037ull;
        unsigned bay_count[5]{};double bay_y[5]{},bay_kinetic[5]{},bay_vertical_momentum[5]{};
        for(unsigned i=0;i<written;i++){
            auto* a=samples.data()+size_t(i)*8;double e2=0;for(int d=0;d<3;d++)e2+=std::pow(a[3+d]-(c.initial_velocity_m_s[d]+c.gravity_m_s2[d]*s.diag.time_s),2);max_velocity_error=std::max(max_velocity_error,std::sqrt(e2));
            if(name=="maze"&&a[1]<s.p.boxes[3].lo.y)below++;
            if(name=="maze"){
                unsigned bay=0;while(bay<4&&a[1]<s.p.boxes[bay].lo.y)bay++;
                bay_count[bay]++;bay_y[bay]+=a[1];bay_vertical_momentum[bay]+=s.marker_mass*a[4];
                bay_kinetic[bay]+=.5*s.marker_mass*(double(a[3])*a[3]+double(a[4])*a[4]+double(a[5])*a[5]);
            }
            if(name=="hydrostatic"&&a[1]<c.fluid_max_m[1]-2*c.spacing_m){double exact=c.rest_density_kg_m3*9.81*(c.fluid_max_m[1]-a[1]);pressure_error+=std::pow(a[7]-exact,2);pressure_norm+=exact*exact;}
            const auto* bytes=reinterpret_cast<const unsigned char*>(a);for(unsigned j=0;j<32;j++){hash^=bytes[j];hash*=1099511628211ull;}
        }
        const auto& d=s.diag;
        std::cout<<std::setprecision(12)<<"{\"case\":\""<<name<<"\",\"abi_version\":1,\"spacing_m\":"<<c.spacing_m<<",\"base_dt_s\":"<<c.base_dt_s
            <<",\"steps\":"<<steps<<",\"particles\":"<<d.fluid_particles<<",\"flags\":"<<d.status_flags<<",\"viscosity_m2_s\":"<<c.kinematic_viscosity_m2_s
            <<",\"pressure_tolerance\":"<<c.pressure_tolerance<<",\"volume_warning_fraction\":"<<c.volume_warning_fraction<<",\"flip_ratio\":"<<c.flip_ratio<<",\"markers_per_axis\":"<<c.markers_per_axis<<",\"wall_mask\":"<<c.wall_mask
            <<",\"time_s\":"<<d.time_s<<",\"completed_base_steps\":"<<d.completed_base_steps<<",\"total_substeps\":"<<d.total_substeps<<",\"fluid_particles\":"<<d.fluid_particles<<",\"grid_cells\":"<<d.grid_cells<<",\"active_cells\":"<<d.active_cells
            <<",\"last_substeps\":"<<d.last_substeps<<",\"pressure_iterations\":"<<d.pressure_iterations<<",\"pressure_iterations_total\":"<<d.pressure_iterations_total<<",\"status_flags\":"<<d.status_flags<<",\"last_dt_s\":"<<d.last_dt_s
            <<",\"mass_kg\":"<<d.mass_kg<<",\"relative_mass_error\":"<<d.mass_kg/d.initial_mass_kg-1<<",\"kinetic_energy_J\":"<<d.kinetic_energy_J<<",\"max_speed_m_s\":"<<d.max_speed_m_s
            <<",\"initial_total_energy_J\":"<<s.initial_total_energy_J<<",\"total_energy_J\":"<<s.total_energy_J<<",\"max_relative_total_energy_gain_seen\":"<<s.max_relative_total_energy_gain_seen<<",\"energy_absolute_floor_J\":"<<s.energy_absolute_floor_J
            <<",\"pressure_relative_residual\":"<<d.pressure_relative_residual<<",\"max_divergence_s_inv\":"<<d.max_divergence_s_inv<<",\"rms_divergence_s_inv\":"<<d.rms_divergence_s_inv
            <<",\"deposited_volume_m3\":"<<d.deposited_volume_m3<<",\"reconstructed_volume_m3\":"<<d.reconstructed_volume_m3<<",\"initial_reconstructed_volume_m3\":"<<d.initial_reconstructed_volume_m3<<",\"relative_volume_error\":"<<d.relative_volume_error<<",\"max_fraction\":"<<d.max_fraction
            <<",\"max_wall_normal_speed_m_s\":"<<d.max_wall_normal_speed_m_s<<",\"wall_violations\":"<<d.wall_violations<<",\"collision_corrections\":"<<d.collision_corrections<<",\"timestep_cap_hits\":"<<d.timestep_cap_hits
            <<",\"min_pressure_Pa\":"<<d.min_pressure_Pa<<",\"max_pressure_Pa\":"<<d.max_pressure_Pa<<",\"advective_dt_s\":"<<d.advective_dt_s<<",\"gravity_dt_s\":"<<d.gravity_dt_s<<",\"viscous_dt_s\":"<<d.viscous_dt_s
            <<",\"advance_wall_s\":"<<wall<<",\"max_dimensionless_divergence_seen\":"<<s.max_dimensionless_divergence_seen<<",\"max_projection_relative_residual_seen\":"<<s.max_projection_relative_residual_seen<<",\"max_volume_error_seen\":"<<s.max_volume_error_seen
            <<",\"first_warning_flags\":"<<s.first_warning_flags<<",\"first_warning_time_s\":"<<s.first_warning_time<<",\"particles_below_last_baffle\":"<<below<<",\"sample_fnv1a64\":\""<<std::hex<<hash<<std::dec<<"\"";
        std::cout<<",\"nonfluid_marker_stage_count\":"<<s.nonfluid_marker_stage_count
            <<",\"velocity_extrapolation_layers\":"<<VELOCITY_EXTRAPOLATION_LAYERS
            <<",\"projection_trial_count\":"<<s.projection_trial_count;
#if defined(LAB_FLIP_GRID_CFL_HINT)
        std::cout<<",\"grid_cfl_hint_enabled\":true,\"grid_cfl_hint_safety\":0.9,\"accepted_grid_cfl_hint_s\":"<<s.accepted_grid_cfl_hint_s;
#else
        std::cout<<",\"grid_cfl_hint_enabled\":false";
#endif
        std::cout<<",\"center_of_mass_m\":["<<d.center_of_mass_m[0]<<","<<d.center_of_mass_m[1]<<","<<d.center_of_mass_m[2]<<"]"
            <<",\"momentum_kg_m_s\":["<<d.momentum_kg_m_s[0]<<","<<d.momentum_kg_m_s[1]<<","<<d.momentum_kg_m_s[2]<<"]"
            <<",\"pressure_cell_volume_m3\":"<<double(d.active_cells)*c.spacing_m*c.spacing_m*c.spacing_m
            <<",\"pressure_cell_to_material_volume_ratio\":"<<double(d.active_cells)*c.spacing_m*c.spacing_m*c.spacing_m/(s.marker_volume*s.p.np);
        if(name=="maze"){
            std::cout<<",\"bay_particle_counts\":[";for(int i=0;i<5;i++)std::cout<<(i?",":"")<<bay_count[i];std::cout<<"]";
            std::cout<<",\"bay_center_of_mass_y_m\":[";for(int i=0;i<5;i++)std::cout<<(i?",":"")<<(bay_count[i]?bay_y[i]/bay_count[i]:0);std::cout<<"]";
            std::cout<<",\"bay_translational_ke_J\":[";for(int i=0;i<5;i++)std::cout<<(i?",":"")<<bay_kinetic[i];std::cout<<"]";
            std::cout<<",\"bay_vertical_momentum_kg_m_s\":[";for(int i=0;i<5;i++)std::cout<<(i?",":"")<<bay_vertical_momentum[i];std::cout<<"]";
            std::cout<<",\"bay_lower_faces_y_m\":[";for(int i=0;i<4;i++)std::cout<<(i?",":"")<<s.p.boxes[i].lo.y;std::cout<<"]";
        }
#if defined(LAB_FLIP_RT0_ADVECTION)
        std::cout<<",\"advection_scheme\":\"rt0_test\"";
#else
        std::cout<<",\"advection_scheme\":\"trilinear_projected_endpoints\"";
#endif
#if defined(LAB_FLIP_OCCUPIED_SURFACE)
        std::cout<<",\"pressure_surface_reconstruction\":\"occupied_cell_faces_test\"";
#else
        std::cout<<",\"pressure_surface_reconstruction\":\"cic_half_fraction\"";
#endif
#if defined(LAB_FLIP_APIC)
        std::cout<<",\"transfer_scheme\":\"apic_test\"";
#if defined(LAB_FLIP_CACHE_ONLY)
        std::cout<<",\"apic_cache_only_enabled\":true";
#else
        std::cout<<",\"apic_cache_only_enabled\":false";
#endif
#if defined(LAB_FLIP_P2G_WARP)
        std::cout<<",\"p2g_aggregation_scheme\":\"mapped_node_warp_tree_test\"";
#else
        std::cout<<",\"p2g_aggregation_scheme\":\"particle_atomic\"";
#endif
        if(name=="warp_scatter")std::cout<<",\"p2g_group_probe_case_count\":"<<warp_metrics.cases<<",\"p2g_group_probe_max_absolute_error\":"<<warp_metrics.max_error;
        if(name=="rollback")std::cout<<",\"rollback_case_count\":"<<rollback_metrics.cases
            <<",\"pressure_failure_state_unchanged\":"<<(rollback_metrics.pressure_unchanged?"true":"false")
            <<",\"pressure_terminal_retry_unchanged\":"<<(rollback_metrics.pressure_retry?"true":"false")
            <<",\"prefix_accepted_before_cap\":"<<(rollback_metrics.prefix_accepted?"true":"false")
            <<",\"prefix_affine_nonzero\":"<<(rollback_metrics.prefix_affine?"true":"false")
            <<",\"prefix_terminal_retry_unchanged\":"<<(rollback_metrics.prefix_retry?"true":"false")
            <<",\"pressure_rejection_flags\":"<<rollback_metrics.pressure_flags<<",\"prefix_cap_flags\":"<<rollback_metrics.prefix_flags
            <<",\"prefix_time_s\":"<<rollback_metrics.prefix_time;
        if(name=="support")std::cout<<",\"support_query_count\":"<<support_metrics.samples
            <<",\"unsupported_queries_four_layers\":"<<support_metrics.missing_four<<",\"unsupported_queries_final_layers\":"<<support_metrics.missing_final;
        if(name=="transfer"||name=="transfer_wall")std::cout<<",\"transfer_cycles\":"<<steps
            <<",\"affine_velocity_max_error_m_s\":"<<transfer_metrics.affine_velocity_error<<",\"affine_matrix_max_error_s_inv\":"<<transfer_metrics.affine_matrix_error
            <<",\"transfer_momentum_relative_error\":"<<transfer_metrics.momentum_error<<",\"transfer_angular_momentum_relative_error\":"<<transfer_metrics.angular_error
            <<",\"max_relative_transfer_energy_gain\":"<<transfer_metrics.energy_gain<<",\"wall_impulse_present\":"<<(name=="transfer_wall"?"true":"false");
#else
        std::cout<<",\"transfer_scheme\":\"pic_flip\"";
#endif
        if(name=="freefall"||name=="prescribed")std::cout<<",\"center_of_mass_error_m\":"<<std::sqrt(com_error2)<<",\"max_velocity_error_m_s\":"<<max_velocity_error;
        if(name=="hydrostatic")std::cout<<",\"hydrostatic_pressure_relative_error\":"<<std::sqrt(pressure_error/std::max(pressure_norm,1e-30))<<",\"hydrostatic_max_speed\":"<<d.max_speed_m_s;
        if(name=="manufactured")std::cout<<",\"operator_symmetry_error\":"<<symmetry_error<<",\"manufactured_pressure_relative_error\":"<<manufactured_error;
        if(name=="project")std::cout<<",\"projection_reduction_ratio\":"<<projection_ratio;
        if(name=="scatter")std::cout<<",\"affine_determinant\":1,\"prescribed_affine_scale\":[3,0.3333333333333333,1]";
#if defined(LAB_FLIP_MULTIGRID)
        std::cout<<",\"pressure_preconditioner\":\"aggregation_vcycle_test\",\"multigrid_levels\":"<<s.multigrid.levels.size()<<",\"multigrid_bytes\":"<<s.multigrid.bytes<<",\"multigrid_builds\":"<<s.multigrid.builds;
        if(name=="multigrid"||name=="multigrid_closed"||name=="multigrid_components")std::cout
            <<",\"multigrid_galerkin_error\":"<<mg_metrics.galerkin_error<<",\"multigrid_fine_operator_error\":"<<mg_metrics.fine_operator_error
            <<",\"multigrid_symmetry_error\":"<<mg_metrics.symmetry_error<<",\"multigrid_linearity_error\":"<<mg_metrics.linearity_error
            <<",\"multigrid_min_rayleigh\":"<<mg_metrics.min_rayleigh<<",\"multigrid_repeat_bytes_equal\":"<<(mg_metrics.repeat_bytes_equal?"true":"false")
            <<",\"multigrid_free_rows\":"<<mg_metrics.free_rows<<",\"multigrid_omitted_rows\":"<<mg_metrics.omitted_rows;
#else
        std::cout<<",\"pressure_preconditioner\":\"diagonal_jacobi\"";
#endif
        std::cout<<"}\n";if(!error.empty()){std::cerr<<error<<"\n";return 1;}return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
#endif
