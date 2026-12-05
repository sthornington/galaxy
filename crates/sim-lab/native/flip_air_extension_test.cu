// Compile with the production FLIP definitions, like the capillary geometry probes.
#include <limits>
#include "flip.cu"

namespace {
template<class T> void upload(Solver& solver,T* dest,const std::vector<T>& src){
    check(cudaMemcpyAsync(dest,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice,solver.stream),"upload extension fixture");
}
template<class T> std::vector<T> read_field(Solver& solver,const T* src,unsigned count){
    std::vector<T> result(count);
    check(cudaMemcpyAsync(result.data(),src,count*sizeof(T),cudaMemcpyDeviceToHost,solver.stream),"read extended field");
    solver.sync();return result;
}
void verify_extension(){
    LabFlipConfig c={2,0,100000,64,63,256,3,0,.001,1030,2e-6,.001,.5,1e-5,0,.03,
        {0,-9.81,0},{.013,.019,.011},{0,0,0},{.013,.006,.011},{0,0,0},{.006,.012,.005},.003,0};
    Solver solver(c);const Params& p=solver.p;unsigned count=3*p.nf;
    std::vector<float> start(count,4096),end(count,-4096);
    std::vector<unsigned char> valid(count,0);
    for(unsigned d=0;d<3;d++)for(int z=0;z<=p.nz;z++)for(int y=0;y<=p.ny;y++)for(int x=0;x<=p.nx;x++){
        unsigned i=d*p.nf+face(x,y,z,p);
        int coordinate[3]={x,y,z};
        bool open=x<p.nx&&y<p.ny&&z<p.nz&&coordinate[d]>0;
        if(!open){valid[i]=1;start[i]=end[i]=0;}
    }
    // Two seeds on each of two axes, including a near-wall face. All open
    // z faces are unreachable. Dirty invalid values must never become donors.
    for(unsigned d=0;d<2;d++){
        unsigned a=d*p.nf+face(1,1,0,p),b=d*p.nf+face(p.nx-1,p.ny-2,p.nz-1,p);
        valid[a]=valid[b]=1;start[a]=8.0f/(d+1);start[b]=-.37f;
        end[a]=.13f;end[b]=-6.0f/(2-d);
    }
    auto reset=[&]{
        upload(solver,solver.f.velocity,end);upload(solver,solver.f.advection_start,start);
        upload(solver,solver.f.valid,valid);upload(solver,solver.f.advection_valid,valid);solver.sync();
    };
    reset();solver.extend_interface_velocity(p.nx+p.ny+p.nz);
    auto ref_end=read_field(solver,solver.f.velocity,count),ref_start=read_field(solver,solver.f.advection_start,count);
    auto ref_valid=read_field(solver,solver.f.valid,count),ref_start_valid=read_field(solver,solver.f.advection_valid,count);
    reset();solver.extend_interface_velocity(4);solver.extend_distant_tracer_velocities();
    require(!solver.read_flags(),"distance-ordered extension raised a flag");
    require(read_field(solver,solver.f.velocity,count)==ref_end&&read_field(solver,solver.f.advection_start,count)==ref_start,
        "distance-ordered velocities differ from synchronous layers");
    require(read_field(solver,solver.f.valid,count)==ref_valid&&read_field(solver,solver.f.advection_valid,count)==ref_start_valid,
        "distance-ordered support differs from synchronous layers");
    reset();solver.config.scenario=1;solver.config.surface_tension_n_m=.05;
    V speeds{};auto clean=solver.wall_stats(&speeds);
    require(speeds.x==3&&speeds.y==6&&speeds.z==0&&clean.max_wall==0,"impact CFL sampled invalid air velocities");
    require(rt0_transport_speed_bound(V{8,0,0},V{0,6,0})==5,"time-centered RT0 bound is incorrect");
    unsigned wall=face(0,1,1,p);valid[wall]=0;end[wall]=.75f;
    end[face(2,2,1,p)]=std::numeric_limits<float>::quiet_NaN();reset();
    auto dirty=solver.wall_stats(&speeds);
    require(dirty.max_wall==.75f&&(dirty.invalid&LAB_FLIP_INVALID_STATE),"CFL filtering hid a wall or nonfinite error");
}
}
int main(){
    try{verify_extension();std::puts("air extension and CFL contracts passed");}
    catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
    return 0;
}
