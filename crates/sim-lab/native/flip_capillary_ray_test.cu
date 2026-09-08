// Exact manufactured first-crossing tests of the actual per-ray and seven-ray
// helpers. These change dedicated test input fields, never a live trajectory.
#define main frozen_capillary_acceptance_main
#include "flip_capillary_test.cu"
#undef main

namespace {
constexpr int ray_cell=16;
__global__ void ray_field(Params p,CapillaryFields c,unsigned fixture){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    int x,y,z;cell_coords(i,p,x,y,z);double u=x-ray_cell,v=y-ray_cell,w=z-ray_cell,F=0;
    if(fixture==0)F=3*sqrt(3.)*u*v*w-3*(u*v+u*w+v*w)+.75*sqrt(3.)*(u+v+w)-.55;
    else if(fixture==1||fixture==4||fixture==6)F=(u-.03125)*(v-.0625)*(w-.09375);
    else if(fixture==2)F=(u-.0625)*(v-.09375);
    else if(fixture==3)F=(u-.5)*(v-.5);
    else if(fixture==5)F=u-1.75;
    else if(fixture==7)F=(u-.125)*(v-.125);
    c.concentration[i]=float(.5-F);
}
struct RayResult {unsigned resolved;double distance_h,root_residual;CapillaryPoint root;V selected;};
__global__ void ray_probe(Params p,CapillaryFields c,unsigned fixture,RayResult* result){
    if(threadIdx.x)return;RayResult out{};unsigned reason=0;
    CapillaryPoint origin{(ray_cell+.5)*p.h,(ray_cell+.5)*p.h,(ray_cell+.5)*p.h};
    if(fixture>=6){
        out.resolved=capillary_surface_root(ray_cell,ray_cell,ray_cell,p,c,out.root,reason,&out.selected);
        double x=out.root.x-origin.x,y=out.root.y-origin.y,z=out.root.z-origin.z;
        out.distance_h=sqrt(x*x+y*y+z*z)/p.h;
    }else{
        CapillaryPoint ray{1/sqrt(3.),1/sqrt(3.),1/sqrt(3.)};
        if(fixture==2||fixture==3)ray={1/sqrt(2.),1/sqrt(2.),0};
        if(fixture==4)ray={-ray.x,-ray.y,-ray.z};
        if(fixture==5)ray={1,0,0};
        out.resolved=capillary_ray_first_root(origin,ray,p,c,out.root,out.distance_h);
    }
    if(out.resolved)out.root_residual=capillary_color_at(out.root,p,c)-.5;
    *result=out;
}
}
int main(){
    try{
        Solver s(configuration("static",.0005,.001));Buffer<RayResult> result;result.alloc(1);bool all=true;
        const char* names[]={"nonmonotone_cubic","three_crossings_same_quarter","paired_crossings_same_quarter","tangent_double_root","wrong_search_direction","cross_trilinear_cell_face","nearest_axis_candidate","deterministic_equal_distance_tie"};
        const double expected[]={2.0215959018274736,std::sqrt(3.)*.03125,std::sqrt(2.)*.0625,0,0,1.75,.03125,.125};
        for(unsigned fixture=0;fixture<8;fixture++){
            s.clear(s.flags.p,sizeof(unsigned));ray_field<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary,fixture);
            capillary_normals<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary);
            ray_probe<<<1,1,0,s.stream>>>(s.p,s.capillary,fixture,result.p);auto q=download(s,result.p,1)[0];
            bool should_resolve=fixture!=3&&fixture!=4;
            double error=std::abs(q.distance_h-expected[fixture]);
            bool passed=bool(q.resolved)==should_resolve&&!s.read_flags();
            if(should_resolve)passed&=std::isfinite(q.distance_h)&&error<1e-5&&std::abs(q.root_residual)<1e-6;
            if(fixture==6)passed&=q.selected.x==1&&q.selected.y==0&&q.selected.z==0;
            if(fixture==7)passed&=q.selected.x==-1&&q.selected.y==0&&q.selected.z==0;
            all&=passed;JsonLine out;out.text("case",names[fixture]);out.boolean("passed",passed);out.boolean("resolved",q.resolved);out.boolean("expected_resolved",should_resolve);
            out.number("root_distance_h",q.distance_h);out.number("expected_distance_h",expected[fixture]);out.number("root_distance_error_h",error);out.number("root_scalar_residual",q.root_residual);
            double selected[]={q.selected.x,q.selected.y,q.selected.z};out.array("selected_outward_ray",selected,3);
        }
        return all?0:2;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 2;}
}
