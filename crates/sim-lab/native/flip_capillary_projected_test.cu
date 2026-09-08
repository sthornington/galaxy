// Forced operator validation: always invokes the actual projected-Hessian helper,
// even where the production hybrid would have used normal divergence instead.
#define main frozen_capillary_acceptance_main
#include "flip_capillary_test.cu"
#undef main

namespace {
struct HeightProbe {double curvature,expected;unsigned status,orientation;};
__global__ void forced_height_probe(Params p,CapillaryFields c,const float* phi,
        HeightProbe* result,unsigned fixture,double radius,double thickness){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;result[i]={};
    int x,y,z;cell_coords(i,p,x,y,z);
    if(x<4||y<4||z<4||x+4>=p.nx||y+4>=p.ny||z+4>=p.nz||phi[i]>=0)return;
    bool boundary=false;
    for(int d=0;d<3;d++)for(int sign=-1;sign<=1;sign+=2)
        boundary|=phi[cell(x+(d==0)*sign,y+(d==1)*sign,z+(d==2)*sign,p)]>=0;
    if(!boundary)return;
    HeightProbe q{};q.status=1;unsigned reason=0;
    CapillaryPoint crossing{};V selected_ray{};
    bool primary=capillary_surface_root(x,y,z,p,c,crossing,reason,&selected_ray);
    if(!primary){result[i]=q;return;}
    q.status=2;V n=c.normal[i];
    if(!capillary_projected_hessian(crossing,selected_ray,p,c,q.curvature)){result[i]=q;return;}
    q.status=3;
    if(fixture>=3){
        double radial=(crossing.x-.012)*n.x+(crossing.y-.012)*n.y+(crossing.z-.012)*n.z;
        bool outer=radial>0;q.orientation=outer?1:2;
        q.expected=fixture==3?2/radius:outer?2/(radius+thickness/2):-2/(radius-thickness/2);
    }else q.orientation=n.y>0?1:2;
    result[i]=q;
}
bool fixture_case(unsigned fixture,double spacing,double gap,double phase){
    Solver s(configuration("static",spacing,.001));std::vector<float> phi(s.p.nc);
    for(unsigned i=0;i<s.p.nc;i++){
        double x=(i%s.p.nx+.5)*s.p.h-.012,y=(i/s.p.nx%s.p.ny+.5)*s.p.h-.012-phase*s.p.h,z=(i/(s.p.nx*s.p.ny)+.5)*s.p.h-.012;
        double signed_plane=y+(fixture==1||fixture==2?.3*x+.2*z:0),value=0;
        if(fixture==0||fixture==1)value=signed_plane;
        if(fixture==2)value=gap*s.p.h/2-std::abs(signed_plane); // Two liquid regions separated by an air gap.
        if(fixture==3)value=std::sqrt(x*x+(y+phase*s.p.h)*(y+phase*s.p.h)+z*z)-test_radius;
        if(fixture==4)value=std::abs(std::sqrt(x*x+y*y+z*z)-test_radius)-gap*s.p.h/2;
        phi[i]=float(value);
    }
    // These are test initial conditions only. No advancing or reinitializing
    // step knows their analytic shape; expected curvature is a host test oracle.
    check(cudaMemcpyAsync(s.next_phi.p,phi.data(),phi.size()*sizeof(float),cudaMemcpyHostToDevice,s.stream),"upload height operator field");
    s.clear(s.flags.p,sizeof(unsigned));
    capillary_from_phi<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,s.capillary,s.next_phi.p);
    capillary_normals<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary);
    capillary_curvature_band<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary);
    Buffer<HeightProbe> probes;probes.alloc(s.p.nc);
    forced_height_probe<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary,s.next_phi.p,probes.p,fixture,test_radius,gap*s.p.h);
    const auto host=download(s,probes.p,s.p.nc);uint64_t count=0,root_failures=0,height_failures=0,positive=0,negative=0;
    double max_flat=0,squared=0,max_error=0;
    for(const auto& q:host)if(q.status){
        count++;root_failures+=q.status==1;height_failures+=q.status==2;if(q.status!=3)continue;
        positive+=q.orientation==1;negative+=q.orientation==2;
        max_flat=std::max(max_flat,std::abs(q.curvature)*spacing);
        if(fixture>=3){double error=(q.curvature-q.expected)/std::abs(q.expected);squared+=error*error;max_error=std::max(max_error,std::abs(error));}
    }
    double rms=std::sqrt(squared/std::max<uint64_t>(1,count-root_failures-height_failures));
    bool passed=count>=32&&!root_failures&&!height_failures&&!s.read_flags()&&(fixture>=3?rms<.10:max_flat<=1e-4);
    if(fixture==2||fixture==4)passed&=positive>0&&negative>0;
    {
        const char* names[]={"axis_plane","slanted_plane","translating_slanted_gap","sphere","curved_liquid_sheet"};
        JsonLine out;out.text("case",names[fixture]);out.boolean("forced_actual_projected_hessian_operator",true);out.boolean("passed",passed);
        out.number("spacing_m",spacing);out.number("gap_or_thickness_h",gap);out.number("translation_h",phase);out.integer("probes",count);
        out.integer("root_failures",root_failures);out.integer("height_failures",height_failures);out.integer("positive_orientation_probes",positive);out.integer("negative_orientation_probes",negative);
        out.number("flat_max_dimensionless_curvature",max_flat);out.number("signed_curvature_rms_relative_error",rms);out.number("signed_curvature_max_relative_error",max_error);
    }
    return passed;
}
}
int main(){
    try{
        bool passed=true;passed=fixture_case(0,.0005,0,.13)&&passed;passed=fixture_case(1,.0005,0,.13)&&passed;
        for(double gap:{2.,4.})for(double phase:{0.,.13,.47})passed=fixture_case(2,.0005,gap,phase)&&passed;
        passed=fixture_case(3,.0005,0,0)&&passed;passed=fixture_case(3,.000375,0,0)&&passed;
        passed=fixture_case(4,.000375,4,0)&&passed;
        return passed?0:2;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 2;}
}
