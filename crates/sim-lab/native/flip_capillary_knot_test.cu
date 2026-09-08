// Independent exact-knot convention and phase-crossing tests. Dedicated
// manufactured fields only; no trajectory state, physical gate or API changes.
#define main frozen_capillary_acceptance_main
#include "flip_capillary_test.cu"
#undef main

namespace {
constexpr int knot_cell=16;
struct Transform {int axis[3];int sign[3];};
__host__ __device__ double local_value(double u,double v,double w,unsigned fixture){
    if(fixture==0)return .5*u+v+1.5*w+.25*fabs(u)+.125*fabs(v)+.375*fabs(w)
        +.125*u*v+.0625*u*w-.125*v*w+.03125*u*v*w;
    if(fixture==1)return u<0?-2*u:-u;
    if(fixture==2)return u<0?-2*u:u;
    if(fixture==3)return fabs(u);
    if(fixture==4)return -(u<0?-2*u:u);
    if(fixture==5)return u<0?-u:u<=1?0:-(u-1);
    if(fixture==6)return (u<0?-2*u:-u)+(v<0?-2*v:-v)+(w<0?-2*w:-w);
    if(fixture==7)return (u<0?-2*u:u)+(v<0?-2*v:v)+(w<0?-2*w:w);
    return -v+fabs(u)+2*fabs(w);
}
__global__ void knot_field(Params p,CapillaryFields c,Transform transform,unsigned fixture){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    int x,y,z;cell_coords(i,p,x,y,z);double world[3]={double(x-knot_cell),double(y-knot_cell),double(z-knot_cell)};
    double u[3];for(int d=0;d<3;d++)u[d]=transform.sign[d]*world[transform.axis[d]];
    c.concentration[i]=float(.5+local_value(u[0],u[1],u[2],fixture));
}
struct GradientResult {CapillaryPoint gradient,patch,trace_average;double local[3];unsigned okay,knots;};
__global__ void knot_gradient_probe(Params p,CapillaryFields c,Transform transform,GradientResult* result){
    unsigned i=threadIdx.x;if(i>=8)return;
    const double input[8][3]={{0,.25,.375},{0,0,.375},{0,0,0},{.25,.375,.125},
        {0x1p-20,.25,.375},{-0x1p-20,.25,.375},{.25,0x1p-20,-0x1p-20},{.25,-0x1p-20,0x1p-20}};
    double world[3]{};for(int d=0;d<3;d++)world[transform.axis[d]]=transform.sign[d]*input[i][d];
    CapillaryPoint point{(knot_cell+.5+world[0])*p.h,(knot_cell+.5+world[1])*p.h,(knot_cell+.5+world[2])*p.h};
    double coordinate[3]={point.x/p.h-.5-knot_cell,point.y/p.h-.5-knot_cell,point.z/p.h-.5-knot_cell};
    GradientResult out{};for(int d=0;d<3;d++)out.local[d]=transform.sign[d]*coordinate[transform.axis[d]];
    double scale=0;out.okay=capillary_color_gradient(point,p,c,out.gradient,&scale)
        &&capillary_patch_gradient(point,CapillaryPoint{},p,c,out.patch,nullptr);
    int dimensions[3],count=0;for(int d=0;d<3;d++)if(coordinate[d]==floor(coordinate[d]))dimensions[count++]=d;
    out.knots=count;
    for(int bits=0;bits<(1<<count);bits++){
        double sides[3]{};for(int k=0;k<count;k++)sides[dimensions[k]]=(bits&(1<<k))?1:-1;
        CapillaryPoint trace{};out.okay&=capillary_patch_gradient(point,{sides[0],sides[1],sides[2]},p,c,trace,nullptr);
        out.trace_average.x+=trace.x/(1<<count);out.trace_average.y+=trace.y/(1<<count);out.trace_average.z+=trace.z/(1<<count);
    }
    result[i]=out;
}
struct CrossingResult {unsigned ray_ok,at_root_ok;double distance_h,residual,average_derivative;};
__global__ void knot_crossing_probe(Params p,CapillaryFields c,Transform transform,unsigned fixture,CrossingResult* result){
    unsigned side=threadIdx.x;if(side>=2)return;double ray_local[3]={side? -1.:1.,0,0};
    if(fixture==6||fixture==7)for(int d=0;d<3;d++)ray_local[d]=(side?-1.:1.)/sqrt(3.);
    if(fixture==8){ray_local[0]=0;ray_local[1]=side?-1.:1.;}
    double ray_world[3]{};for(int d=0;d<3;d++)ray_world[transform.axis[d]]=transform.sign[d]*ray_local[d];
    CapillaryPoint ray{ray_world[0],ray_world[1],ray_world[2]},zero{(knot_cell+.5)*p.h,(knot_cell+.5)*p.h,(knot_cell+.5)*p.h};
    CapillaryPoint origin{zero.x-.5*p.h*ray.x,zero.y-.5*p.h*ray.y,zero.z-.5*p.h*ray.z};
    double phase=capillary_color_at(origin,p,c)>=.5?1:-1;CapillaryPoint outward{phase*ray.x,phase*ray.y,phase*ray.z};
    CrossingResult out{};CapillaryPoint root{},gradient{};
    out.ray_ok=capillary_ray_first_root(origin,ray,p,c,root,out.distance_h);
    out.at_root_ok=capillary_transverse_root(zero,outward,p,c);
    if(out.ray_ok)out.residual=capillary_color_at(root,p,c)-.5;
    if(capillary_color_gradient(zero,p,c,gradient,nullptr))out.average_derivative=-(gradient.x*outward.x+gradient.y*outward.y+gradient.z*outward.z);
    result[side]=out;
}
double signum(double x){return x>0?1:x<0?-1:0;}
std::array<double,3> expected_gradient(const double* q){
    double u=q[0],v=q[1],w=q[2];return {
        .5+.25*signum(u)+.125*v+.0625*w+.03125*v*w,
        1+.125*signum(v)+.125*u-.125*w+.03125*u*w,
        1.5+.375*signum(w)+.0625*u-.125*v+.03125*u*v};
}
}
int main(){
    try{
        Solver s(configuration("static",.0005,.001));Buffer<GradientResult> gradients;gradients.alloc(8);
        Buffer<CrossingResult> crossings;crossings.alloc(2);bool all=true;
        const int permutations[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        unsigned gradient_count=0,interior_count=0;double maximum_analytic_error=0,maximum_trace_error=0,maximum_interior_error=0;
        for(unsigned permutation=0;permutation<6;permutation++)for(unsigned signs=0;signs<8;signs++){
            Transform transform{};for(int d=0;d<3;d++){transform.axis[d]=permutations[permutation][d];transform.sign[d]=(signs&(1<<d))?-1:1;}
            s.clear(s.flags.p,sizeof(unsigned));knot_field<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary,transform,0);
            knot_gradient_probe<<<1,8,0,s.stream>>>(s.p,s.capillary,transform,gradients.p);auto host=download(s,gradients.p,8);
            for(unsigned i=0;i<host.size();i++){
                const auto& q=host[i];auto expected=expected_gradient(q.local);double actual[]={q.gradient.x,q.gradient.y,q.gradient.z};
                double patch[]={q.patch.x,q.patch.y,q.patch.z},average[]={q.trace_average.x,q.trace_average.y,q.trace_average.z};
                all&=q.okay&&q.knots==(i==0?1:i==1?2:i==2?3:0);
                for(int d=0;d<3;d++){
                    maximum_analytic_error=std::max(maximum_analytic_error,std::abs(actual[transform.axis[d]]-transform.sign[d]*expected[d]));
                    maximum_trace_error=std::max(maximum_trace_error,std::abs(actual[d]-average[d]));
                    if(q.knots==0)maximum_interior_error=std::max(maximum_interior_error,std::abs(actual[d]-patch[d]));
                }
                gradient_count++;interior_count+=q.knots==0;
            }
        }
        bool gradient_pass=all&&gradient_count==384&&interior_count==240&&maximum_analytic_error<1e-10&&maximum_trace_error<1e-10&&maximum_interior_error==0;
        all&=gradient_pass;
        {JsonLine out;out.text("case","exact_knot_permutation_reflection_and_near_knot");out.boolean("passed",gradient_pass);
         out.integer("gradient_probes",gradient_count);out.integer("strict_interior_probes",interior_count);out.number("max_analytic_gradient_error",maximum_analytic_error);
         out.number("max_explicit_trace_average_error",maximum_trace_error);out.number("max_interior_patch_difference",maximum_interior_error);}
        const char* names[]={"unused","true_slope_jump","asymmetric_cusp_touch","symmetric_cusp_touch","negative_asymmetric_cusp","zero_plateau","vertex_true_crossing","vertex_asymmetric_cusp","ray_tangent_to_knot_planes"};
        for(unsigned fixture=1;fixture<=8;fixture++){
            unsigned probes=0,unexpected=0;double maximum_distance_error=0,maximum_residual=0,maximum_average_derivative=0;
            bool should_resolve=fixture==1||fixture==6||fixture==8;
            for(unsigned permutation=0;permutation<6;permutation++){
                Transform transform{};for(int d=0;d<3;d++){transform.axis[d]=permutations[permutation][d];transform.sign[d]=1;}
                s.clear(s.flags.p,sizeof(unsigned));knot_field<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary,transform,fixture);
                knot_crossing_probe<<<1,2,0,s.stream>>>(s.p,s.capillary,transform,fixture,crossings.p);auto host=download(s,crossings.p,2);
                for(const auto& q:host){probes++;unexpected+=bool(q.ray_ok)!=should_resolve||bool(q.at_root_ok)!=should_resolve;
                    if(should_resolve){maximum_distance_error=std::max(maximum_distance_error,std::abs(q.distance_h-.5));maximum_residual=std::max(maximum_residual,std::abs(q.residual));}
                    maximum_average_derivative=std::max(maximum_average_derivative,q.average_derivative);
                }
                unexpected+=s.read_flags()!=0;
            }
            bool passed=probes==12&&unexpected==0&&maximum_distance_error<1e-5&&maximum_residual<1e-6;
            // The asymmetric touch must really tempt an average-only guard.
            if(fixture==2||fixture==4||fixture==7)passed&=maximum_average_derivative>.1;
            all&=passed;JsonLine out;out.text("case",names[fixture]);out.boolean("passed",passed);out.boolean("expected_resolved",should_resolve);
            out.integer("probes",probes);out.integer("unexpected_decisions",unexpected);out.number("max_root_distance_error_h",maximum_distance_error);
            out.number("max_root_scalar_residual",maximum_residual);out.number("max_average_only_oriented_derivative",maximum_average_derivative);
        }
        return all?0:2;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 2;}
}
