// Independent algebra/geometry probe of the actual two-sign PLS kernels.
// No trajectory correction, material force, or production tolerance is changed.
#include <iomanip>
#include <iostream>
#include <numeric>
#ifndef LAB_CAPILLARY_SOLVER_SOURCE
#define LAB_CAPILLARY_SOLVER_SOURCE "flip.cu"
#endif
#include LAB_CAPILLARY_SOLVER_SOURCE
#ifdef LAB_FLIP_TEST_MAIN
#error "Compile the independent PLS probe without LAB_FLIP_TEST_MAIN"
#endif
static_assert(sizeof(LabFlipDiagnostics)==448,"PLS probe requires diagnostics ABI4");

namespace {
struct ProbeParticle {V x;float radius;int sign;};
struct ProbeResult {
    std::vector<float> phi;
    std::vector<unsigned long long> counters;
    unsigned flags=0;
    double volume_before=0,volume_after=0,area_before=0,area_after=0;
};
struct PlsProbe {
    Params p{};Fields f{};PlsFields s{};Stream stream;
    Buffer<float> phi,minus,plus,radii,color;
    Buffer<Particle> negative;Buffer<float4> positive;
    Buffer<unsigned char> negative_escaped,positive_escaped,changed;
    Buffer<unsigned> flags,slots,count;
    Buffer<unsigned long long> counters;
    Buffer<double> area,volume;
    PlsProbe(){
        check(cudaStreamCreate(&stream.value),"PLS probe stream");
        p.nx=p.ny=p.nz=12;p.nc=12*12*12;p.h=1;p.domain={12,12,12};
        phi.alloc(p.nc);minus.alloc(p.nc);plus.alloc(p.nc);color.alloc(p.nc);
        radii.alloc(64);negative.alloc(64);positive.alloc(64);
        negative_escaped.alloc(64);positive_escaped.alloc(64);changed.alloc(p.nc);
        flags.alloc(1);slots.alloc(p.nc);count.alloc(1);counters.alloc(PLS_COUNTER_COUNT);
        area.alloc(p.nc);volume.alloc(p.nc);f.flags=flags.p;
        s={minus.p,plus.p,negative_escaped.p,positive_escaped.p,changed.p,slots.p,count.p,counters.p};
    }
    template<class T>void upload(T* target,const std::vector<T>& values){
        if(!values.empty())check(cudaMemcpyAsync(target,values.data(),values.size()*sizeof(T),cudaMemcpyHostToDevice,stream),"PLS probe upload");
    }
    template<class T>std::vector<T> download(const T* source,size_t n){
        std::vector<T> out(n);if(n)check(cudaMemcpyAsync(out.data(),source,n*sizeof(T),cudaMemcpyDeviceToHost,stream),"PLS probe download");
        check(cudaStreamSynchronize(stream),"PLS probe synchronize");return out;
    }
    void clear(void* pointer,size_t bytes){check(cudaMemsetAsync(pointer,0,bytes,stream),"PLS probe clear");}
    unsigned blocks()const{return (p.nc+BLOCK-1)/BLOCK;}
    std::pair<double,double> geometry();
    ProbeResult run(const std::vector<float>& field,const std::vector<ProbeParticle>& particles){
        require(field.size()==p.nc,"PLS probe field shape");
        std::vector<Particle> neg;std::vector<float> radius;std::vector<float4> pos;
        for(auto a:particles)if(a.sign<0){neg.push_back({a.x,{0,0,0},0});radius.push_back(a.radius);}
            else pos.push_back({a.x.x,a.x.y,a.x.z,a.radius});
        require(neg.size()<=64&&pos.size()<=64,"PLS probe particle capacity");p.np=unsigned(neg.size());
        upload(phi.p,field);upload(minus.p,field);upload(plus.p,field);
        upload(negative.p,neg);upload(radii.p,radius);upload(positive.p,pos);
        clear(flags.p,sizeof(unsigned));clear(counters.p,PLS_COUNTER_COUNT*sizeof(unsigned long long));
        clear(negative_escaped.p,64);clear(positive_escaped.p,64);clear(changed.p,p.nc);
        auto before=geometry();
        if(!neg.empty())pls_negative_correct<<<1,BLOCK,0,stream>>>(p,f,s,negative.p,radii.p,phi.p);
        if(!pos.empty())pls_positive_correct<<<1,BLOCK,0,stream>>>(p,f,s,positive.p,unsigned(pos.size()),phi.p);
        pls_merge<<<blocks(),BLOCK,0,stream>>>(p,f,s,phi.p);
        ProbeResult result;result.phi=download(phi.p,p.nc);result.flags=download(flags.p,1)[0];
        result.counters=download(counters.p,PLS_COUNTER_COUNT);auto after=geometry();
        result.area_before=before.first;result.volume_before=before.second;
        result.area_after=after.first;result.volume_after=after.second;return result;
    }
};
__global__ void probe_pls_geometry(Params p,CapillaryFields c,double* area,double* volume){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    int x,y,z;cell_coords(i,p,x,y,z);area[i]=capillary_cell_area(x,y,z,p,c,volume[i]);
}
std::pair<double,double> PlsProbe::geometry(){
    CapillaryFields c{};c.concentration=color.p;
    capillary_from_phi<<<blocks(),BLOCK,0,stream>>>(p,f,c,phi.p);
    probe_pls_geometry<<<blocks(),BLOCK,0,stream>>>(p,c,area.p,volume.p);
    auto a=download(area.p,p.nc),v=download(volume.p,p.nc);
    return {std::accumulate(a.begin(),a.end(),0.),std::accumulate(v.begin(),v.end(),0.)};
}
template<class F>std::vector<float> field(F function){
    std::vector<float> values(12*12*12);for(int z=0;z<12;z++)for(int y=0;y<12;y++)for(int x=0;x<12;x++)
        values[(z*12+y)*12+x]=float(function(x+.5,y+.5,z+.5));return values;
}
std::vector<float> oracle(const std::vector<float>& phi,const std::vector<ProbeParticle>& particles,
        std::vector<unsigned char>& supported,unsigned& escapes_negative,unsigned& escapes_positive){
    auto minus=phi,plus=phi;supported.assign(phi.size(),0);escapes_negative=escapes_positive=0;
    for(auto a:particles){
        double q[3]={double(a.x.x)-.5,double(a.x.y)-.5,double(a.x.z)-.5};
        int base[3]={int(floor(q[0])),int(floor(q[1])),int(floor(q[2]))};
        double t[3]={q[0]-base[0],q[1]-base[1],q[2]-base[2]},sample=0;
        for(int z=0;z<2;z++)for(int y=0;y<2;y++)for(int x=0;x<2;x++){
            require(base[0]>=0&&base[1]>=0&&base[2]>=0&&base[0]<11&&base[1]<11&&base[2]<11,"oracle requires interior support");
            unsigned index=((base[2]+z)*12+base[1]+y)*12+base[0]+x;
            sample+=(x?t[0]:1-t[0])*(y?t[1]:1-t[1])*(z?t[2]:1-t[2])*phi[index];
        }
        if(a.sign*sample>=-a.radius)continue;
        if(a.sign<0)escapes_negative++;else escapes_positive++;
        for(int z=0;z<2;z++)for(int y=0;y<2;y++)for(int x=0;x<2;x++){
            unsigned index=((base[2]+z)*12+base[1]+y)*12+base[0]+x;supported[index]=1;
            double dx=base[0]+x+.5-a.x.x,dy=base[1]+y+.5-a.x.y,dz=base[2]+z+.5-a.x.z;
            float proposal=float(a.sign*(double(a.radius)-std::sqrt(dx*dx+dy*dy+dz*dz)));
            if(a.sign<0)minus[index]=std::min(minus[index],proposal);else plus[index]=std::max(plus[index],proposal);
        }
    }
    auto result=phi;for(size_t i=0;i<phi.size();i++)result[i]=std::abs(plus[i])<=std::abs(minus[i])?plus[i]:minus[i];
    return result;
}
bool equal_bits(float a,float b){return std::memcmp(&a,&b,sizeof(float))==0;}
unsigned cases=0,failed=0;
void check_case(PlsProbe& probe,const char* name,const std::vector<float>& input,
        const std::vector<ProbeParticle>& particles,bool no_op=false){
    std::vector<unsigned char> support;unsigned neg=0,pos=0;
    auto expected=oracle(input,particles,support,neg,pos);
    auto actual=probe.run(input,particles);
    unsigned changed=0,outside_changed=0;double max_error=0;
    for(size_t i=0;i<input.size();i++){
        changed+=!equal_bits(input[i],actual.phi[i]);outside_changed+=!support[i]&&!equal_bits(input[i],actual.phi[i]);
        if(!std::isfinite(actual.phi[i]))max_error=INFINITY;
        else max_error=std::max(max_error,std::abs(double(expected[i])-actual.phi[i]));
    }
    bool okay=actual.flags==0&&max_error<=16*0x1p-24&&outside_changed==0&&
        actual.counters[PLS_NEGATIVE_ESCAPED]==neg&&actual.counters[PLS_POSITIVE_ESCAPED]==pos&&
        actual.counters[PLS_CHANGED_NODES]==changed;
    if(no_op)okay&=changed==0&&neg==0&&pos==0&&actual.area_before==actual.area_after&&actual.volume_before==actual.volume_after;
    cases++;failed+=!okay;
    std::cout<<"{\"case\":\""<<name<<"\",\"passed\":"<<okay<<",\"flags\":"<<actual.flags
        <<",\"max_absolute_phi_error_h\":"<<max_error<<",\"negative_escaped\":"<<neg<<",\"positive_escaped\":"<<pos
        <<",\"changed_grid_nodes\":"<<changed<<",\"outside_stencil_changes\":"<<outside_changed
        <<",\"area_before_h2\":"<<actual.area_before<<",\"area_after_h2\":"<<actual.area_after
        <<",\"volume_before_h3\":"<<actual.volume_before<<",\"volume_after_h3\":"<<actual.volume_after
        <<",\"signed_area_change_h2\":"<<actual.area_after-actual.area_before
        <<",\"signed_volume_change_h3\":"<<actual.volume_after-actual.volume_before<<"}\n";
}
void extra_controls(PlsProbe& probe){
    auto minus=field([](double,double,double){return -.25;}),plus=field([](double,double,double){return .25;});
    probe.upload(probe.minus.p,minus);probe.upload(probe.plus.p,plus);probe.upload(probe.phi.p,minus);
    probe.clear(probe.flags.p,sizeof(unsigned));probe.clear(probe.changed.p,probe.p.nc);probe.clear(probe.counters.p,PLS_COUNTER_COUNT*sizeof(unsigned long long));
    pls_merge<<<probe.blocks(),BLOCK,0,probe.stream>>>(probe.p,probe.f,probe.s,probe.phi.p);
    bool tie=probe.download(probe.phi.p,probe.p.nc)==plus;
    cases++;failed+=!tie;std::cout<<"{\"case\":\"positive_exact_tie\",\"passed\":"<<tie<<"}\n";
    auto base=field([](double x,double,double){return x-6;});
    std::vector<ProbeParticle> particles={{{5.25f,5.8f,5.7f},.25f,1},{{6.75f,5.8f,5.7f},.25f,-1},
        {{5.4f,5.9f,5.8f},.5f,1},{{6.6f,5.9f,5.8f},.5f,-1}};
    auto original=probe.run(base,particles);std::reverse(particles.begin(),particles.end());
    auto doubled=particles;particles.insert(particles.end(),doubled.begin(),doubled.end());
    auto reordered=probe.run(base,particles);bool invariant=original.phi==reordered.phi&&original.flags==0&&reordered.flags==0;
    cases++;failed+=!invariant;std::cout<<"{\"case\":\"permutation_duplicate_invariance\",\"passed\":"<<invariant<<"}\n";
    auto invalid=probe.run(base,{{{5.25f,5.8f,5.7f},NAN,1}});
    bool rejected=invalid.flags==LAB_FLIP_CAPILLARY_UNRESOLVED;
    cases++;failed+=!rejected;std::cout<<"{\"case\":\"nonfinite_radius_rejected\",\"passed\":"<<rejected<<",\"flags\":"<<invalid.flags<<"}\n";
}
}
int main(){
    try{
        std::cout<<std::boolalpha<<std::setprecision(17);PlsProbe probe;
        check_case(probe,"axis_plane_noop",field([](double x,double,double){return x-6;}),
            {{{5.9f,6,6},.5f,-1},{{6.1f,6,6},.5f,1}},true);
        check_case(probe,"slanted_plane_noop",field([](double x,double y,double z){return (x+2*y+2*z-30)/3;}),
            {{{5.75f,5.5f,5.5f},.5f,-1},{{6.25f,6.5f,6.5f},.5f,1}},true);
        check_case(probe,"sphere_noop",field([](double x,double y,double z){return std::sqrt((x-6)*(x-6)+(y-6)*(y-6)+(z-6)*(z-6))-3;}),
            {{{8,6,6},.5f,-1},{{10,6,6},.5f,1}},true);
        for(int sign:{-1,1})check_case(probe,sign<0?"negative_escape_locality":"positive_escape_locality",
            field([&](double,double,double){return -2*sign;}),{{{5.75f,5.875f,5.625f},.5f,sign}});
        check_case(probe,"strict_escape_threshold",field([](double x,double,double){return x-6;}),
            {{{5.75f,5.75f,5.75f},.25f,1},{{6.25f,5.75f,5.75f},.25f,-1}},true);
        check_case(probe,"retained_radius_before_adjustment",field([](double x,double,double){return x-6;}),
            {{{5.75f,5.75f,5.75f},.5f,1}},true);
        check_case(probe,"interpolation_knot_locality",field([](double,double,double){return -2.;}),
            {{{5.5f,5.5f,5.5f},.5f,1}});
        for(unsigned step=1;step<=4;step++){
            double dx=.125*step,dy=-.25*step,dz=.375*step;
            std::string name="translated_plane_"+std::to_string(step);
            check_case(probe,name.c_str(),field([&](double x,double y,double z){return (x-dx+2*(y-dy)+2*(z-dz)-30)/3;}),
                {{{float(5.75+dx),float(5.5+dy),float(5.5+dz)},.5f,-1},{{float(6.25+dx),float(6.5+dy),float(6.5+dz)},.5f,1}},true);
        }
        extra_controls(probe);
        std::cout<<"{\"case\":\"pls_operator_summary\",\"passed\":"<<(failed==0)<<",\"case_count\":"<<cases<<",\"failed_cases\":"<<failed<<"}\n";
        return failed?2:0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 2;}
}
