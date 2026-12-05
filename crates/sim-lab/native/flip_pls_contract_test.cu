// Additional independent v19 controls. Reuse only the previously frozen test
// buffer utilities; compile against the same immutable native source snapshot.
#define main previous_pls_operator_main
#include "flip_pls_correction_test.cu"
#undef main

namespace {
void result(const char* name,bool passed,unsigned probes=1){
    cases++;failed+=!passed;
    std::cout<<"{\"case\":\""<<name<<"\",\"passed\":"<<passed<<",\"probes\":"<<probes<<"}\n";
}
__global__ void direct_pls_guards(Params p,PlsFields s,unsigned* output,float* radii){
    if(threadIdx.x||blockIdx.x)return;
    const float values[]={-3,0,.1f,.25f,.5f,3,NAN};
    for(unsigned i=0;i<7;i++)radii[i]=pls_radius(values[i],p);
    const float test_radius[]={.1f,.5f,nextafterf(.1f,0),nextafterf(.5f,INFINITY),NAN,.25f,.25f,.25f};
    const int signs[]={-1,1,-1,1,1,0,2,-2};
    for(unsigned i=0;i<8;i++)output[i]=pls_correct_particle({5.75f,5.75f,5.75f},test_radius[i],signs[i],p,s);
}
struct EstimatorProbe {unsigned accepted,disagrees,reverse_rejected;double curvature;};
__global__ void inflection_probe(Params p,CapillaryFields c,EstimatorProbe* out){
    if(threadIdx.x||blockIdx.x)return;
    CapillaryPoint root{6*double(p.h),6*double(p.h),6*double(p.h)};
    double k=0;bool disagreement=false;
    bool accepted=capillary_projected_hessian(root,{1,0,0},p,c,k,&disagreement);
    double ignored=0;bool reversed=capillary_projected_hessian(root,{-1,0,0},p,c,ignored);
    *out={unsigned(accepted),unsigned(disagreement),unsigned(!reversed),k};
}
void radius_and_input_controls(PlsProbe& probe){
    Buffer<unsigned> output;output.alloc(8);Buffer<float> radii;radii.alloc(7);
    auto initial=field([](double,double,double){return 1.;});
    probe.upload(probe.minus.p,initial);probe.upload(probe.plus.p,initial);
    direct_pls_guards<<<1,1,0,probe.stream>>>(probe.p,probe.s,output.p,radii.p);
    auto actual=probe.download(output.p,8);
    auto radius=probe.download(radii.p,7);
    bool correct=actual==std::vector<unsigned>({1,1,0,0,0,0,0,0});
    correct&=radius[0]==.1f&&radius[1]==.1f&&radius[2]==.1f&&radius[3]==.25f&&radius[4]==.5f&&radius[5]==.5f&&std::isnan(radius[6]);
    result("radius_bounds_invalid_sign_and_nextafter",correct,15);
    auto invalid=probe.run(initial,{{{NAN,5.75f,5.75f},.25f,-1}});
    result("nonfinite_position_rejected",invalid.flags==LAB_FLIP_CAPILLARY_UNRESOLVED);
    initial[(5*12+5)*12+5]=NAN;
    invalid=probe.run(initial,{{{5.75f,5.75f,5.75f},.25f,-1}});
    result("nonfinite_scalar_rejected",invalid.flags==LAB_FLIP_CAPILLARY_UNRESOLVED);
}
void coverage_controls(PlsProbe& probe){
    constexpr unsigned capacity=20000;
    Buffer<unsigned> owners;owners.alloc(27*probe.p.nc);Buffer<float4> retained;retained.alloc(capacity);
    Buffer<unsigned char> solid;solid.alloc(probe.p.nc);probe.clear(solid.p,probe.p.nc);
    probe.f.solid=solid.p;probe.s.positive_owner=owners.p;
    auto plane=field([](double x,double,double){return x-6;});probe.upload(probe.phi.p,plane);
    probe.clear(probe.flags.p,sizeof(unsigned));probe.clear(probe.count.p,sizeof(unsigned));
    pls_seed_positive<<<probe.blocks(),BLOCK,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p,nullptr,0,true);
    unsigned expected=3*12*12*27,counted=probe.download(probe.count.p,1)[0];
    result("planar_positive_seed_count_matches_independent_lattice",counted==expected);
    std::vector<float4> input={{5.25f,5.25f,5.25f,.25f},{5.25f,5.25f,5.25f,.25f},
        {6.25f,5.25f,5.25f,.25f},{6.25f,5.25f,5.25f,.25f},
        {10,5,5,.5f},{10,6,6,.5f}};
    std::vector<unsigned char> escaped={1,1,0,0,0,1};
    probe.upload(probe.positive.p,input);probe.upload(probe.positive_escaped.p,escaped);
    probe.clear(probe.count.p,sizeof(unsigned));probe.clear(probe.slots.p,probe.p.nc*sizeof(unsigned));
    probe.clear(probe.counters.p,PLS_COUNTER_COUNT*sizeof(unsigned long long));
    check(cudaMemsetAsync(owners.p,0xff,27*probe.p.nc*sizeof(unsigned),probe.stream),"PLS contract owners");
    pls_choose_positive_owners<<<1,BLOCK,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p,probe.positive.p,unsigned(input.size()));
    pls_compact_positive<<<1,BLOCK,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p,probe.positive.p,retained.p,unsigned(input.size()),capacity);
    unsigned compacted=probe.download(probe.count.p,1)[0];auto kept=probe.download(retained.p,compacted);
    unsigned near_escaped=0,far_escaped=0,near_owned=0,far_unescaped=0;
    for(auto a:kept){near_escaped+=a.x==5.25f;far_escaped+=a.x==10&&a.y==6;near_owned+=a.x==6.25f;far_unescaped+=a.x==10&&a.y==5;}
    auto counts=probe.download(probe.counters.p,PLS_COUNTER_COUNT);
    result("escaped_duplicates_and_history_survive_compaction",compacted==4&&near_escaped==2&&far_escaped==1&&near_owned==1&&far_unescaped==0&&
        counts[PLS_POSITIVE_RETIRED]==1&&counts[PLS_POSITIVE_CULLED]==1);
    pls_seed_positive<<<probe.blocks(),BLOCK,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p,retained.p,capacity,false);
    unsigned total=probe.download(probe.count.p,1)[0];auto slots=probe.download(probe.slots.p,probe.p.nc);
    counts=probe.download(probe.counters.p,PLS_COUNTER_COUNT);
    bool coverage=total==expected+3&&counts[PLS_RESEEDED]==expected-1&&counts[PLS_POSITIVE_UNCOVERED_SLOTS]==0;
    for(unsigned i=0;i<probe.p.nc;i++){
        unsigned x=i%12;unsigned expected_slots=x>=6&&x<=8?((1u<<27)-1):0;
        coverage&=slots[i]==expected_slots;
    }
    coverage&=probe.download(probe.flags.p,1)[0]==0;
    result("replenishment_covers_every_eligible_positive_slot",coverage,expected);
    // A declared finite capacity must fail explicitly, never silently produce
    // a one-sign or undercovered accepted state. Output is not committed.
    probe.clear(probe.count.p,sizeof(unsigned));probe.clear(probe.slots.p,probe.p.nc*sizeof(unsigned));
    probe.clear(probe.counters.p,PLS_COUNTER_COUNT*sizeof(unsigned long long));probe.clear(probe.flags.p,sizeof(unsigned));
    pls_seed_positive<<<probe.blocks(),BLOCK,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p,retained.p,1,false);
    counts=probe.download(probe.counters.p,PLS_COUNTER_COUNT);
    bool overflow=probe.download(probe.flags.p,1)[0]==LAB_FLIP_CAPILLARY_UNRESOLVED&&
        probe.download(probe.count.p,1)[0]==expected&&counts[PLS_POSITIVE_UNCOVERED_SLOTS]==expected-1;
    result("positive_capacity_exhaustion_is_explicit",overflow);
    probe.s.positive_owner=nullptr;probe.f.solid=nullptr;
}
void advection_controls(PlsProbe& probe){
    probe.p.nf=13*13*13;
    Buffer<float> velocities;velocities.alloc(3*probe.p.nf);
    Buffer<unsigned char> valid;valid.alloc(3*probe.p.nf);
    Buffer<float4> output;output.alloc(1);
    std::vector<float> data(3*probe.p.nf);
    for(unsigned i=0;i<probe.p.nf;i++){data[i]=.125f;data[i+probe.p.nf]=-.25f;data[i+2*probe.p.nf]=.375f;}
    probe.upload(velocities.p,data);probe.f.velocity=velocities.p;probe.f.advection_start=velocities.p;
    probe.f.valid=valid.p;probe.f.advection_valid=valid.p;
    check(cudaMemsetAsync(valid.p,1,3*probe.p.nf,probe.stream),"PLS contract valid faces");
    probe.upload(probe.phi.p,field([](double x,double,double){return x-6;}));
    std::vector<float4> input={{6.25f,5.25f,5.25f,.25f}};probe.upload(probe.positive.p,input);
    probe.clear(probe.flags.p,sizeof(unsigned));probe.clear(probe.counters.p,PLS_COUNTER_COUNT*sizeof(unsigned long long));
    pls_advect_positive<<<1,1,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p,probe.positive.p,output.p,1,1.f);
    auto moved=probe.download(output.p,1)[0];
    result("positive_tracer_same_constant_projected_flow",probe.download(probe.flags.p,1)[0]==0&&moved.x==6.375f&&moved.y==5&&moved.z==5.625f&&moved.w==.25f);
    probe.clear(valid.p,3*probe.p.nf);probe.clear(probe.flags.p,sizeof(unsigned));
    pls_advect_positive<<<1,1,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p,probe.positive.p,output.p,1,1.f);
    result("unsupported_positive_velocity_rejected",probe.download(probe.flags.p,1)[0]==LAB_FLIP_CAPILLARY_UNRESOLVED);
    probe.clear(probe.flags.p,sizeof(unsigned));
    pls_advect_positive<<<1,1,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p,probe.positive.p,output.p,1,1.f,true);
    result("missing_positive_velocity_requests_extension",probe.download(probe.flags.p,1)[0]==PLS_NEEDS_VELOCITY);
    input[0].w=NAN;probe.upload(probe.positive.p,input);probe.clear(probe.flags.p,sizeof(unsigned));
    pls_advect_positive<<<1,1,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p,probe.positive.p,output.p,1,1.f,true);
    result("nonfinite_positive_tracer_fails_without_extension",probe.download(probe.flags.p,1)[0]==LAB_FLIP_CAPILLARY_UNRESOLVED);
    probe.f.velocity=nullptr;probe.f.advection_start=nullptr;probe.f.valid=nullptr;probe.f.advection_valid=nullptr;
}
void inflection_controls(PlsProbe& probe){
    Buffer<EstimatorProbe> output;output.alloc(1);CapillaryFields c{};c.concentration=probe.color.p;
    for(double h:{1.,.5,.25,.125}){
        probe.p.h=float(h);probe.p.domain={float(12*h),float(12*h),float(12*h)};
        auto values=field([&](double x,double y,double){double a=(x-6)*h,b=(y-6)*h;return a+2*b*b*b*b*b;});
        probe.upload(probe.phi.p,values);probe.clear(probe.flags.p,sizeof(unsigned));
        capillary_from_phi<<<probe.blocks(),BLOCK,0,probe.stream>>>(probe.p,probe.f,c,probe.phi.p);
        inflection_probe<<<1,1,0,probe.stream>>>(probe.p,c,output.p);
        auto measured=probe.download(output.p,1)[0];bool okay=measured.accepted&&measured.reverse_rejected&&
            measured.disagrees==unsigned(h==1)&&std::isfinite(measured.curvature)&&std::abs(h*measured.curvature)<=1e-6;
        cases++;failed+=!okay;
        std::cout<<"{\"case\":\"smooth_inflection_estimator_telemetry\",\"spacing\":"<<h<<",\"passed\":"<<okay
            <<",\"accepted\":"<<bool(measured.accepted)<<",\"disagrees\":"<<bool(measured.disagrees)
            <<",\"wrong_orientation_rejected\":"<<bool(measured.reverse_rejected)<<",\"curvature\":"<<measured.curvature<<"}\n";
    }
}
}
int main(){
    try{std::cout<<std::boolalpha<<std::setprecision(17);PlsProbe probe;
        radius_and_input_controls(probe);coverage_controls(probe);advection_controls(probe);inflection_controls(probe);
        std::cout<<"{\"case\":\"pls_contract_summary\",\"passed\":"<<(failed==0)<<",\"case_count\":"<<cases<<",\"failed_cases\":"<<failed<<"}\n";
        return failed?2:0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 2;}
}
