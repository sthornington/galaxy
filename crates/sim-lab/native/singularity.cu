#include "singularity.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr double kH = .005, kBox = 3.5, kArcLength = 12., kMaxStep = .04;
constexpr uint32_t kMaxLines = 4096, kMaxVertices = 512;
constexpr size_t kMaxRecords = 1048576;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kPathStep=1./128.,kCohortInterval=.25,kLifetime=3.,kHistory=.6,kPathBox=32.;
struct Point { double x,y,z; };
struct Scales { double tau,lr,lz,a,q; };
struct Field { Point velocity,omega,tangent; };
struct LineStats { double speed,omega; uint32_t truncated; };
static_assert(sizeof(LabSingularityMetrics)==88,"singularity metrics ABI");

void require(bool okay,const char* message) { if(!okay) throw std::runtime_error(message); }
void check(cudaError_t status,const char* operation) {
    if(status!=cudaSuccess) throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(status));
}
int fail(char* error,size_t size,const char* message) {
    if(error&&size) std::snprintf(error,size,"%s",message);
    return 1;
}
Scales scales(double s) {
    require(std::isfinite(s)&&s>=0&&s<=12,"s must be finite and in [0,12]");
    return {std::exp(-s),std::exp(-.5*s),std::exp(-(.5-kH)*s),
        std::exp((.5+kH)*s),std::exp(-kH*s)};
}
__host__ __device__ Point plus(Point a,Point b,double scale=1) {
    return {a.x+scale*b.x,a.y+scale*b.y,a.z+scale*b.z};
}
__host__ __device__ double norm(Point a) { return sqrt(a.x*a.x+a.y*a.y+a.z*a.z); }
__host__ __device__ bool finite(Point a) { return isfinite(a.x)&&isfinite(a.y)&&isfinite(a.z); }
__host__ __device__ Point direction(Point p,double q) {
    // Common positive factor A*exp(-|p|²/2)/lr cancels in normalization.
    Point v={-.5*q*p.x*(1-p.z*p.z)-p.y,
              -.5*q*p.y*(1-p.z*p.z)+p.x,
              q*p.z*(1-.5*(p.x*p.x+p.y*p.y))};
    double length=norm(v);
    return length>0?Point{v.x/length,v.y/length,v.z/length}:Point{0,0,0};
}
__host__ __device__ Field field(Point p,Scales c) {
    double r2=p.x*p.x+p.y*p.y, e=exp(-.5*(r2+p.z*p.z));
    double b=2-.5*r2+.5*c.q*c.q*(3-p.z*p.z);
    Point velocity={e*(-.5*c.q*p.x*(1-p.z*p.z)-p.y),
                    e*(-.5*c.q*p.y*(1-p.z*p.z)+p.x),
                    e*p.z*(1-.5*r2)};
    // These are normalized quantities; no division by cylindrical radius.
    Point omega={e*p.z*(c.q*p.x-b*p.y),e*p.z*(c.q*p.y+b*p.x),e*(2-r2)};
    return {velocity,omega,direction(p,c.q)};
}
__device__ bool inside(Point p) {
    return finite(p)&&fabs(p.x)<=kBox&&fabs(p.y)<=kBox&&fabs(p.z)<=kBox;
}
__device__ bool step(Point p,double q,double ds,Point& next) {
    Point a=direction(p,q);
    if(norm(a)==0) return false;
    Point b=direction(plus(p,a,.5*ds),q);
    Point c=direction(plus(p,b,.5*ds),q);
    Point d=direction(plus(p,c,ds),q);
    Point weighted={a.x+2*b.x+2*c.x+d.x,a.y+2*b.y+2*c.y+d.y,a.z+2*b.z+2*c.z+d.z};
    next=plus(p,weighted,ds/6);
    return inside(next);
}
__device__ void save(Point p,Scales c,float* target,LineStats& stats,unsigned* invalid) {
    Field f=field(p,c);
    double speed=norm(f.velocity),omega=norm(f.omega);
    if(!finite(p)||!finite(f.tangent)||!isfinite(speed)||!isfinite(omega)) atomicOr(invalid,1u);
    target[0]=float(p.x);target[1]=float(p.y);target[2]=float(p.z);
    target[3]=float(f.tangent.x);target[4]=float(f.tangent.y);target[5]=float(f.tangent.z);
    target[6]=float(speed);target[7]=float(omega);
    stats.speed=fmax(stats.speed,speed);stats.omega=fmax(stats.omega,omega);
}
__global__ void streamlines(Scales c,uint32_t lines,uint32_t vertices,
                            float* records,LineStats* line_stats,unsigned* invalid) {
    uint32_t line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=lines) return;
    // Low-discrepancy off-axis seeds cover both lobes, independently of s.
    double fr=fmod((double(line)+.5)*.7548776662466927,1.);
    double fz=fmod((double(line)+.5)*.5698402909980532,1.);
    double phase=2*kPi*fmod((double(line)+.5)*.6180339887498948,1.);
    double radius=.45+1.7*fr,z=(line&1?1.:-1.)*(.18+1.42*fz);
    Point seed={radius*cos(phase),radius*sin(phase),z};
    uint32_t middle=(vertices-1)/2;
    double output_step=kArcLength/double(vertices-1);
    int substeps=int(ceil(output_step/kMaxStep));
    double ds=output_step/double(substeps);
    LineStats stats={0,0,0};
    size_t base=size_t(line)*vertices*8;
    save(seed,c,records+base+size_t(middle)*8,stats,invalid);
    for(int branch=0;branch<2;++branch) {
        Point p=seed;
        bool stopped=false;
        uint32_t count=branch?vertices-middle-1:middle;
        double signed_step=branch?ds:-ds;
        for(uint32_t j=1;j<=count;++j) {
            for(int k=0;k<substeps&&!stopped;++k) {
                Point next;
                if(step(p,c.q,signed_step,next)) p=next;
                else { stopped=true;stats.truncated=1; }
            }
            uint32_t index=branch?middle+j:middle-j;
            save(p,c,records+base+size_t(index)*8,stats,invalid);
        }
    }
    line_stats[line]=stats;
}
__host__ __device__ Point path_seed(uint32_t cohort,uint32_t seed) {
    double fr=fmod((double(seed)+.5)*.7548776662466927,1.);
    double fz=fmod((double(seed)+.5)*.5698402909980532,1.);
    double phase=2*kPi*fmod((double(seed)+.5)*.6180339887498948+.37*cohort,1.);
    double radius=.5+.5*fr,z=((seed+cohort)&1?1.:-1.)*(.03+.17*fz);
    return {radius*cos(phase),radius*sin(phase),z};
}
__host__ __device__ Point path_derivative(Point p,double s) {
    // dx/dt=u, dt/ds=tau, in a moving anisotropic coordinate system.
    // These are velocities in log time, NOT unit arc-length directions.
    double r2=p.x*p.x+p.y*p.y,e=exp(-.5*(r2+p.z*p.z));
    double rotation=exp(kH*s);
    return {.5*p.x+e*(-.5*p.x*(1-p.z*p.z)-rotation*p.y),
            .5*p.y+e*(-.5*p.y*(1-p.z*p.z)+rotation*p.x),
            (.5-kH)*p.z+e*p.z*(1-.5*r2)};
}
__host__ __device__ Point path_step(Point p,double s,double ds) {
    Point a=path_derivative(p,s);
    Point b=path_derivative(plus(p,a,.5*ds),s+.5*ds);
    Point c=path_derivative(plus(p,b,.5*ds),s+.5*ds);
    Point d=path_derivative(plus(p,c,ds),s+ds);
    Point weighted={a.x+2*b.x+2*c.x+d.x,a.y+2*b.y+2*c.y+d.y,a.z+2*b.z+2*c.z+d.z};
    return plus(p,weighted,ds/6);
}
__host__ __device__ Point path_sample(Point& lattice,uint32_t& tick,double birth,
                                    double target,double max_step) {
    // Partial output steps never feed back into the canonical trajectory.
    // Hence changing history vertex count cannot change the material head.
    while(birth+double(tick+1)*max_step<=target) {
        lattice=path_step(lattice,birth+double(tick)*max_step,max_step);
        ++tick;
    }
    double time=birth+double(tick)*max_step;
    return target>time?path_step(lattice,time,target-time):lattice;
}
__host__ __device__ Scales history_scales(double s) {
    return {exp(-s),exp(-.5*s),exp(-(.5-kH)*s),exp((.5+kH)*s),exp(-kH*s)};
}
__global__ void material_paths(double head,uint32_t first_cohort,uint32_t seeds,
    uint32_t paths,uint32_t vertices,float* records,LineStats* line_stats,unsigned* invalid) {
    uint32_t line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=paths)return;
    uint32_t cohort=first_cohort+line/seeds,seed=line%seeds;
    double birth=double(cohort)*kCohortInterval,start=fmax(birth,head-kHistory);
    Point lattice=path_seed(cohort,seed);
    uint32_t tick=0;
    LineStats stats={0,0,0};
    for(uint32_t j=0;j<vertices;++j) {
        double time=j+1==vertices?head:start+(head-start)*double(j)/double(vertices-1);
        Point p=path_sample(lattice,tick,birth,time,kPathStep);
        Field f=field(p,history_scales(time));
        double speed=norm(f.velocity),omega=norm(f.omega);
        Point tangent=speed>0?Point{f.velocity.x/speed,f.velocity.y/speed,f.velocity.z/speed}:Point{0,0,0};
        // Convert ALL historical world positions into the single CURRENT frame.
        double radial_ratio=exp(.5*(head-time)),axial_ratio=exp((.5-kH)*(head-time));
        Point current={p.x*radial_ratio,p.y*radial_ratio,p.z*axial_ratio};
        double speed_current=speed*exp((.5+kH)*(time-head));
        double omega_current=omega*exp((1+kH)*(time-head));
        if(!finite(current)||!finite(tangent)||!isfinite(speed_current)||!isfinite(omega_current)
            ||fabs(current.x)>kPathBox||fabs(current.y)>kPathBox||fabs(current.z)>kPathBox)atomicOr(invalid,1u);
        float* out=records+(size_t(line)*vertices+j)*8;
        out[0]=float(current.x);out[1]=float(current.y);out[2]=float(current.z);
        out[3]=float(tangent.x);out[4]=float(tangent.y);out[5]=float(tangent.z);
        out[6]=float(speed_current);out[7]=float(omega_current);
        stats.speed=fmax(stats.speed,speed_current);stats.omega=fmax(stats.omega,omega_current);
    }
    line_stats[line]=stats;
}
struct Explorer {
    cudaStream_t stream=nullptr;
    float* records=nullptr;
    LineStats* stats=nullptr;
    unsigned* invalid=nullptr;
    size_t capacity=0;
    std::vector<LineStats> host_stats;
    Explorer() {
        try {
            check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create prescribed-field stream");
            check(cudaMalloc(reinterpret_cast<void**>(&stats),kMaxLines*sizeof(LineStats)),"allocate streamline statistics");
            check(cudaMalloc(reinterpret_cast<void**>(&invalid),sizeof(unsigned)),"allocate streamline validity");
            host_stats.resize(kMaxLines);
        } catch(...) { release();throw; }
    }
    void release() { cudaFree(records);cudaFree(stats);cudaFree(invalid);if(stream)cudaStreamDestroy(stream); }
    ~Explorer() { release(); }
    void reserve(size_t count) {
        if(count<=capacity) return;
        float* replacement=nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&replacement),count*8*sizeof(float)),"allocate streamline samples");
        cudaFree(records);records=replacement;capacity=count;
    }
};
}

extern "C" int lab_singularity_create(void** out,char* error,size_t size) {
    try { require(out,"null prescribed-field handle output");*out=nullptr;
        std::unique_ptr<Explorer> explorer(new Explorer);*out=explorer.release();return 0;
    } catch(const std::exception& e) { return fail(error,size,e.what()); }
}
extern "C" void lab_singularity_destroy(void* handle) { delete static_cast<Explorer*>(handle); }
extern "C" int lab_singularity_frame(void* handle,double s,uint32_t lines,uint32_t vertices,
    float* records,size_t capacity,LabSingularityMetrics* metrics,char* error,size_t size) {
    Explorer* active=nullptr;
    unsigned invalid=0;
    try {
        Scales c=scales(s);
        require(lines>=8&&lines<=kMaxLines,"streamline count must be in [8,4096]");
        require(vertices>=16&&vertices<=kMaxVertices,"vertices per line must be in [16,512]");
        size_t count=size_t(lines)*vertices;
        require(count<=kMaxRecords,"prescribed-field sample budget exceeds 1,048,576 records");
        require(handle&&records&&metrics&&capacity>=count,"invalid prescribed-field output buffer");
        Explorer& explorer=*static_cast<Explorer*>(handle);
        active=&explorer;
        explorer.reserve(count);
        check(cudaMemsetAsync(explorer.invalid,0,sizeof(unsigned),explorer.stream),"clear streamline validity");
        streamlines<<<(lines+127)/128,128,0,explorer.stream>>>(c,lines,vertices,explorer.records,explorer.stats,explorer.invalid);
        check(cudaGetLastError(),"launch prescribed streamlines");
        check(cudaMemcpyAsync(records,explorer.records,count*8*sizeof(float),cudaMemcpyDeviceToHost,explorer.stream),"copy streamline samples");
        check(cudaMemcpyAsync(explorer.host_stats.data(),explorer.stats,lines*sizeof(LineStats),cudaMemcpyDeviceToHost,explorer.stream),"copy streamline statistics");
        check(cudaMemcpyAsync(&invalid,explorer.invalid,sizeof(invalid),cudaMemcpyDeviceToHost,explorer.stream),"copy streamline validity");
        check(cudaStreamSynchronize(explorer.stream),"finish prescribed streamlines");
        require(invalid==0,"nonfinite prescribed-field sample");
        double max_speed=0,max_omega=0;uint32_t truncated=0;
        for(uint32_t i=0;i<lines;++i) {
            max_speed=std::max(max_speed,explorer.host_stats[i].speed);
            max_omega=std::max(max_omega,explorer.host_stats[i].omega);
            truncated+=explorer.host_stats[i].truncated;
        }
        double energy=std::pow(kPi,1.5)*c.a*c.a*c.lr*c.lr*c.lz*(5./8.+3.*c.q*c.q/32.);
        *metrics={1,lines,vertices,truncated,s,c.tau,c.lr,c.lz,c.a,c.a/c.lr,energy,c.a*max_speed,c.a/c.lr*max_omega};
        return 0;
    } catch(const std::exception& e) {
        // A preceding async copy may still reference the caller's host buffer.
        // Complete it before Rust is allowed to drop that buffer on error.
        if(active) cudaStreamSynchronize(active->stream);
        return fail(error,size,e.what());
    }
}
extern "C" int lab_singularity_evaluate(double s,const double position[3],
    double velocity[3],double vorticity[3],char* error,size_t size) {
    try {
        Scales c=scales(s);
        require(position&&velocity&&vorticity,"null prescribed-field point buffer");
        Point p={position[0],position[1],position[2]};
        require(finite(p)&&std::abs(p.x)<=kBox&&std::abs(p.y)<=kBox&&std::abs(p.z)<=kBox,
                "rescaled field point must be finite and in [-3.5,3.5]^3");
        Field f=field(p,c);
        velocity[0]=c.a*f.velocity.x;velocity[1]=c.a*f.velocity.y;velocity[2]=c.a*f.velocity.z;
        vorticity[0]=c.a/c.lr*f.omega.x;vorticity[1]=c.a/c.lr*f.omega.y;vorticity[2]=c.a/c.lr*f.omega.z;
        return 0;
    } catch(const std::exception& e) { return fail(error,size,e.what()); }
}
extern "C" int lab_singularity_paths(void* handle,double s,uint32_t count,uint32_t vertices,
    float* records,size_t capacity,uint64_t* ids,double* births,double* starts,size_t path_capacity,
    LabSingularityMetrics* metrics,char* error,size_t size) {
    Explorer* active=nullptr;unsigned invalid=0;
    try {
        Scales c=scales(s);
        require(count>=12&&count<=1536,"path count must be in[12,1536]");
        require(vertices>=16&&vertices<=64,"path vertices must be in[16,64]");
        uint32_t newest=uint32_t(floor(s/kCohortInterval)),first=newest>=11?newest-11:0;
        uint32_t seeds=count/12,paths=(newest-first+1)*seeds;
        size_t records_count=size_t(paths)*vertices;
        require(handle&&records&&ids&&births&&starts&&metrics&&capacity>=records_count&&path_capacity>=paths,
                "invalid material-path output buffers");
        Explorer& explorer=*static_cast<Explorer*>(handle);active=&explorer;
        explorer.reserve(records_count);
        check(cudaMemsetAsync(explorer.invalid,0,sizeof(unsigned),explorer.stream),"clear path validity");
        material_paths<<<(paths+127)/128,128,0,explorer.stream>>>(s,first,seeds,paths,vertices,explorer.records,explorer.stats,explorer.invalid);
        check(cudaGetLastError(),"launch material pathlines");
        check(cudaMemcpyAsync(records,explorer.records,records_count*8*sizeof(float),cudaMemcpyDeviceToHost,explorer.stream),"copy material paths");
        check(cudaMemcpyAsync(explorer.host_stats.data(),explorer.stats,paths*sizeof(LineStats),cudaMemcpyDeviceToHost,explorer.stream),"copy path statistics");
        check(cudaMemcpyAsync(&invalid,explorer.invalid,sizeof(invalid),cudaMemcpyDeviceToHost,explorer.stream),"copy path validity");
        check(cudaStreamSynchronize(explorer.stream),"finish material paths");
        require(invalid==0,"nonfinite or out-of-bound material path (no crop or particle removal applied)");
        double max_speed=0,max_omega=0;
        for(uint32_t i=0;i<paths;++i) {
            uint32_t cohort=first+i/seeds;
            ids[i]=uint64_t(cohort)*seeds+i%seeds;births[i]=double(cohort)*kCohortInterval;starts[i]=std::max(births[i],s-kHistory);
            max_speed=std::max(max_speed,explorer.host_stats[i].speed);
            max_omega=std::max(max_omega,explorer.host_stats[i].omega);
        }
        double energy=std::pow(kPi,1.5)*c.a*c.a*c.lr*c.lr*c.lz*(5./8.+3.*c.q*c.q/32.);
        *metrics={1,paths,vertices,0,s,c.tau,c.lr,c.lz,c.a,c.a/c.lr,energy,c.a*max_speed,c.a/c.lr*max_omega};
        return 0;
    }catch(const std::exception& e){if(active)cudaStreamSynchronize(active->stream);return fail(error,size,e.what());}
}
extern "C" int lab_singularity_path_evaluate(uint32_t cohort,uint32_t seed,double head,double max_step,
    double position[3],double velocity[3],double vorticity[3],char* error,size_t size) {
    try {
        Scales c=scales(head);double birth=double(cohort)*kCohortInterval;
        require(cohort<=48&&seed<128&&head>=birth&&head-birth<=kLifetime,"invalid path age/cohort/seed");
        require(std::isfinite(max_step)&&max_step>=1./2048.&&max_step<=kPathStep,"invalid path integration step");
        require(position&&velocity&&vorticity,"null path evaluation output");
        Point lattice=path_seed(cohort,seed);uint32_t tick=0;
        Point p=path_sample(lattice,tick,birth,head,max_step);Field f=field(p,c);
        require(finite(p)&&fabs(p.x)<=kPathBox&&fabs(p.y)<=kPathBox&&fabs(p.z)<=kPathBox,"invalid path integration result");
        position[0]=p.x;position[1]=p.y;position[2]=p.z;
        velocity[0]=c.a*f.velocity.x;velocity[1]=c.a*f.velocity.y;velocity[2]=c.a*f.velocity.z;
        vorticity[0]=c.a/c.lr*f.omega.x;vorticity[1]=c.a/c.lr*f.omega.y;vorticity[2]=c.a/c.lr*f.omega.z;
        return 0;
    }catch(const std::exception& e){return fail(error,size,e.what());}
}
