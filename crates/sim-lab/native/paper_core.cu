#include "paper_core.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr double kStep=1./256., kInterval=.25, kHistory=.5, kLifetime=2.;
constexpr double kPi=3.141592653589793238462643383279502884, kLog10=2.302585092994045684;
constexpr uint32_t kMaxPaths=8192, kMaxVertices=48;
struct Point { double y,eta,theta; };
struct Profile { double u,avg,avg_eta,pressure; };
struct Stats { uint32_t exited,valid,invalid; };
struct Prefix { Point head; uint32_t ticks; bool exited; double last; };
static_assert(sizeof(LabPaperCoreConfig)==64,"paper core config ABI");
static_assert(sizeof(LabPaperCoreMetrics)==64,"paper core metrics ABI");
void require(bool condition,const char* message) { if(!condition)throw std::runtime_error(message); }
void check(cudaError_t code,const char* operation) {
    if(code!=cudaSuccess)throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(code));
}
int fail(char* error,size_t n,const char* message) {
    if(error&&n)std::snprintf(error,n,"%s",message);return 1;
}
void validate(const LabPaperCoreConfig& c,const float* table,size_t count) {
    require(c.abi_version==1&&c.ny>=2&&c.ny<=2049&&c.neta>=2&&c.neta<=4097,"invalid paper profile grid/ABI");
    require(count==size_t(c.ny)*c.neta&&count<=4000000&&table,"invalid paper profile table size");
    require(std::isfinite(c.ymax)&&c.ymax>0&&c.ymax<=4.1&&
        std::isfinite(c.eta_min)&&std::isfinite(c.eta_max)&&c.eta_min<=-.98&&c.eta_max>=.98&&
        c.eta_min>=-1&&c.eta_max<=1&&std::isfinite(c.h)&&c.h>0&&c.h<=.01&&
        std::isfinite(c.lambda)&&c.lambda>=1&&std::isfinite(c.log_pstar),"invalid paper profile parameters");
    for(size_t i=0;i<count;++i) {
        for(int j=0;j<4;++j)require(std::isfinite(table[4*i+j]),"nonfinite paper profile cell");
        require(table[4*i+3]<0,"paper pressure must be negative in the supplied profile");
    }
}
__host__ __device__ bool inside(Point p,const LabPaperCoreConfig& c) {
    return isfinite(p.y)&&isfinite(p.eta)&&isfinite(p.theta)&&p.y>=0&&p.y<=c.ymax&&fabs(p.eta)<=.98;
}
__host__ __device__ Profile sample(const LabPaperCoreConfig& c,const float* table,Point p) {
    double gy=p.y*(c.ny-1)/c.ymax, ge=(p.eta-c.eta_min)*(c.neta-1)/(c.eta_max-c.eta_min);
    int iy=int(floor(gy)),ie=int(floor(ge));
    if(iy>=int(c.ny)-1)iy=int(c.ny)-2;
    if(ie>=int(c.neta)-1)ie=int(c.neta)-2;
    double fy=gy-iy,fe=ge-ie,v[4]={0,0,0,0};
    for(int a=0;a<2;++a)for(int b=0;b<2;++b) {
        double weight=(a?fy:1-fy)*(b?fe:1-fe);
        size_t at=(size_t(iy+a)*c.neta+size_t(ie+b))*4;
        for(int k=0;k<4;++k)v[k]+=weight*double(table[at+k]);
    }
    return {v[0],v[1],v[2],v[3]};
}
__host__ __device__ Point seed(uint32_t cohort,uint32_t index) {
    double f=fmod((double(index)+.5)*.7548776662466927,1.);
    double z=fmod((double(index)+.5)*.5698402909980532,1.);
    // Keep the injection pattern stationary too: rotating new cohorts could
    // visually imply swirl even though each material trajectory has fixed theta.
    double theta=2*kPi*fmod((double(index)+.5)*.6180339887498948,1.);
    return {.5+3.3*f,-.011110958707468775+(((index+cohort)&1)?1.:-1.)*(.004+.028*z),theta};
}
__host__ __device__ bool rhs(const LabPaperCoreConfig& c,const float* table,Point p,Point& out) {
    if(!inside(p,c))return false;
    Profile f=sample(c,table,p);
    double d=1-p.eta*p.eta,L=1-2*c.h*p.eta*p.eta,D=.5-c.h;
    double W=1-2*D*p.eta*f.avg-d*f.avg_eta;
    out={d*p.y*W/L,d*(D*p.eta+d*f.u)/L,0};
    return isfinite(out.y)&&isfinite(out.eta);
}
__host__ __device__ Point add(Point p,Point v,double amount) {
    return {p.y+amount*v.y,p.eta+amount*v.eta,p.theta};
}
__host__ __device__ bool step(const LabPaperCoreConfig& c,const float* table,Point p,double ds,Point& out) {
    Point a,b,cc,d;
    if(!rhs(c,table,p,a)||!rhs(c,table,add(p,a,ds/2),b)||
       !rhs(c,table,add(p,b,ds/2),cc)||!rhs(c,table,add(p,cc,ds),d))return false;
    out={p.y+ds*(a.y+2*b.y+2*cc.y+d.y)/6,
         p.eta+ds*(a.eta+2*b.eta+2*cc.eta+d.eta)/6,p.theta};
    return inside(out,c);
}
__host__ __device__ Prefix prefix(const LabPaperCoreConfig& c,const float* table,
    uint32_t cohort,uint32_t index,double head,double ds) {
    double birth=cohort*kInterval;
    Point p=seed(cohort,index),next;
    uint32_t tick=0;
    while(birth+double(tick+1)*ds<=head) {
        if(!step(c,table,p,ds,next))return {p,tick,true,birth+tick*ds};
        p=next;++tick;
    }
    double time=birth+tick*ds;
    if(head>time&&!step(c,table,p,head-time,next))return {p,tick,true,time};
    return {head>time?next:p,tick,false,head};
}
__device__ bool write_record(const LabPaperCoreConfig& c,const float* table,Point p,
    double time,double head,double birth,float* out) {
    Profile f=sample(c,table,p);
    double d=1-p.eta*p.eta,L=1-2*c.h*p.eta*p.eta,A=.5+c.h,D=.5-c.h;
    double radius=sqrt(2*p.y/d)*exp(.5*(head-time));
    double z=p.eta*pow(d,-D)*exp(D*(head-time));
    double B=2*p.eta*f.u-2*D*p.eta*f.avg-d*f.avg_eta;
    double logur=(p.y>0&&B!=0)? .5*(log(p.y)-log(2.)-log(c.lambda)+time+log(d))+log(fabs(B/L)):-INFINITY;
    double loguz=f.u!=0?A*(time+log(d))+log(fabs(f.u)):-INFINITY;
    double top=fmax(logur,loguz);
    double logspeed=isfinite(top)?top+.5*log(exp(2*(logur-top))+exp(2*(loguz-top))):-300*kLog10;
    double logpressure=2*c.log_pstar+log(-f.pressure)+2*A*(time+log(d));
    double values[8]={radius*cos(p.theta),radius*sin(p.theta),z,logspeed/kLog10,
        f.u*pow(d,A),logpressure/kLog10,time-birth,1};
    for(int k=0;k<8;++k) {out[k]=float(values[k]);if(!isfinite(values[k])||!isfinite(out[k]))return false;}
    return true;
}
__global__ void paths_kernel(LabPaperCoreConfig c,const float* table,double head,
    uint32_t first,uint32_t seeds,uint32_t paths,uint32_t vertices,float* records,Stats* stats) {
    uint32_t line=blockIdx.x*blockDim.x+threadIdx.x;
    if(line>=paths)return;
    uint32_t cohort=first+line/seeds,index=line%seeds;
    double birth=cohort*kInterval,start=fmax(birth,head-kHistory);
    Prefix limit=prefix(c,table,cohort,index,head,kStep);
    Point lattice=seed(cohort,index),next;
    uint32_t tick=0;
    Stats status={limit.exited?1u:0u,0,0};
    for(uint32_t j=0;j<vertices;++j) {
        double time=j+1==vertices?head:start+(head-start)*double(j)/double(vertices-1);
        float* out=records+(size_t(line)*vertices+j)*8;
        for(int k=0;k<8;++k)out[k]=0;
        out[6]=float(time-birth);
        if(time>limit.last)continue;
        while(birth+double(tick+1)*kStep<=time) {
            if(!step(c,table,lattice,kStep,next)){status.invalid=1;break;}
            lattice=next;++tick;
        }
        if(status.invalid)continue;
        double base=birth+tick*kStep;
        Point at=lattice;
        if(time>base&&!step(c,table,lattice,time-base,at)){status.invalid=1;continue;}
        if(!write_record(c,table,at,time,head,birth,out)){status.invalid=1;continue;}
        ++status.valid;
    }
    stats[line]=status;
}
struct Explorer {
    LabPaperCoreConfig c;
    cudaStream_t stream=nullptr;
    float *table=nullptr,*records=nullptr;
    Stats* stats=nullptr;
    size_t capacity=0;
    std::vector<Stats> host_stats;
    Explorer(const LabPaperCoreConfig& config,const float* data,size_t count):c(config) {
        try {
            check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create paper stream");
            check(cudaMalloc(reinterpret_cast<void**>(&table),count*4*sizeof(float)),"allocate paper table");
            check(cudaMemcpyAsync(table,data,count*4*sizeof(float),cudaMemcpyHostToDevice,stream),"upload paper table");
            check(cudaMalloc(reinterpret_cast<void**>(&stats),kMaxPaths*sizeof(Stats)),"allocate paper statistics");
            check(cudaStreamSynchronize(stream),"finish paper table upload");
            host_stats.resize(kMaxPaths);
        }catch(...){release();throw;}
    }
    void release(){if(stream)cudaStreamSynchronize(stream);cudaFree(table);cudaFree(records);cudaFree(stats);if(stream)cudaStreamDestroy(stream);}
    ~Explorer(){release();}
    void reserve(size_t n){if(n<=capacity)return;float* replacement=nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&replacement),n*8*sizeof(float)),"allocate paper paths");
        cudaFree(records);records=replacement;capacity=n;}
};
}
extern "C" int lab_paper_core_create(const LabPaperCoreConfig* c,const float* table,size_t count,
    void** out,char* error,size_t n) {
    try{require(c&&out,"null paper configuration/output");*out=nullptr;validate(*c,table,count);
        std::unique_ptr<Explorer> e(new Explorer(*c,table,count));*out=e.release();return 0;
    }catch(const std::exception& e){return fail(error,n,e.what());}
}
extern "C" void lab_paper_core_destroy(void* e){delete static_cast<Explorer*>(e);}
extern "C" int lab_paper_core_frame(void* handle,double s,uint32_t count,uint32_t vertices,
    float* records,size_t capacity,uint64_t* ids,double* births,double* starts,uint32_t* flags,
    size_t path_capacity,LabPaperCoreMetrics* metrics,char* error,size_t n) {
    Explorer* active=nullptr;
    try {
        require(std::isfinite(s)&&s>=0&&s<=80,"paper log time must be in [0,80]");
        require(count>=256&&count<=kMaxPaths&&count%8==0,"paper count must be 256..8192 and multiple8");
        require(vertices>=16&&vertices<=kMaxVertices,"paper vertices must be in [16,48]");
        uint32_t last=uint32_t(floor(s/kInterval)),cohorts=std::min(last+1,8u),first=last+1-cohorts,seeds=count/8;
        uint32_t paths=cohorts*seeds;size_t total=size_t(paths)*vertices;
        require(handle&&records&&ids&&births&&starts&&flags&&metrics&&capacity>=total&&path_capacity>=paths,"invalid paper frame buffers");
        Explorer& e=*static_cast<Explorer*>(handle);active=&e;e.reserve(total);
        paths_kernel<<<(paths+127)/128,128,0,e.stream>>>(e.c,e.table,s,first,seeds,paths,vertices,e.records,e.stats);
        check(cudaGetLastError(),"launch paper trajectories");
        check(cudaMemcpyAsync(records,e.records,total*8*sizeof(float),cudaMemcpyDeviceToHost,e.stream),"read paper trajectories");
        check(cudaMemcpyAsync(e.host_stats.data(),e.stats,paths*sizeof(Stats),cudaMemcpyDeviceToHost,e.stream),"read paper statistics");
        check(cudaStreamSynchronize(e.stream),"finish paper trajectories");
        LabPaperCoreMetrics m={1,paths,vertices,count,0,0,0,0,s,exp(-s),exp(-.5*s)/sqrt(e.c.lambda),exp(-(.5-e.c.h)*s)};
        for(uint32_t i=0;i<paths;++i){const Stats& st=e.host_stats[i];require(!st.invalid,"paper trajectory numerical/intermediate-domain failure");
            uint32_t cohort=first+i/seeds;ids[i]=uint64_t(cohort)*1024+i%seeds;
            births[i]=cohort*kInterval;starts[i]=std::max(births[i],s-kHistory);flags[i]=st.exited;
            m.exited_paths+=st.exited;m.valid_vertices+=st.valid;m.live_heads+=!st.exited;}
        *metrics=m;return 0;
    }catch(const std::exception& e){if(active)cudaStreamSynchronize(active->stream);return fail(error,n,e.what());}
}
extern "C" int lab_paper_core_path_evaluate(const LabPaperCoreConfig* c,const float* table,size_t count,
    uint32_t cohort,uint32_t index,double head,double ds,double* out,uint32_t* valid,char* error,size_t n){
    try{require(c&&out&&valid,"null paper CPU probe");validate(*c,table,count);
        require(cohort<=320&&index<1024&&std::isfinite(head)&&head>=cohort*kInterval&&head<cohort*kInterval+kLifetime&&head<=80,
                "invalid paper CPU probe time/id");
        require(std::isfinite(ds)&&ds>=1./2048&&ds<=kStep,"invalid paper CPU probe timestep");
        Prefix p=prefix(*c,table,cohort,index,head,ds);out[0]=p.head.y;out[1]=p.head.eta;out[2]=p.head.theta;*valid=!p.exited;return 0;
    }catch(const std::exception& e){return fail(error,n,e.what());}
}
