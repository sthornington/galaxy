// Independent actual-helper regression for a smooth, oblique root crossing.
// No trajectory or production field is changed; all fields below are explicit
// manufactured operator inputs in a dedicated test Solver.
#define main frozen_capillary_acceptance_main
#include "flip_capillary_test.cu"
#undef main

namespace {
constexpr int guard_cell=16;
__global__ void guard_field(Params p,CapillaryFields c,int axis,double scale,bool constant){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    int x,y,z;cell_coords(i,p,x,y,z);int q[3]={x,y,z};
    double a=q[axis]+.5-guard_cell-.49,b=q[(axis+1)%3]+.5-guard_cell-.4;
    c.concentration[i]=constant?.5f:float(.5-scale*(a*b-1));
}
struct GuardResult {
    unsigned root_ok,curvature_ok,reversed_rejected,tangent_rejected,degenerate_rejected;
    double distance_h,curvature_h,start_root_cosine,root_gradient_cosine;
};
__global__ void guard_probe(Params p,CapillaryFields c,int axis,bool constant,GuardResult* result){
    if(threadIdx.x)return;GuardResult out{};unsigned i=cell(guard_cell,guard_cell,guard_cell,p);
    V n=c.normal[i],selected_ray{};CapillaryPoint root{};unsigned reason=0;double k=0;
    if(constant){
        CapillaryPoint origin{(guard_cell+.5)*p.h,(guard_cell+.5)*p.h,(guard_cell+.5)*p.h};
        out.degenerate_rejected=!capillary_projected_hessian(origin,axis_vector(axis,1),p,c,k);
        *result=out;return;
    }
    out.root_ok=capillary_surface_root(guard_cell,guard_cell,guard_cell,p,c,root,reason,&selected_ray);
    if(out.root_ok){
        out.curvature_ok=capillary_projected_hessian(root,selected_ray,p,c,k);out.curvature_h=k*p.h;
        CapillaryPoint origin{(guard_cell+.5)*p.h,(guard_cell+.5)*p.h,(guard_cell+.5)*p.h};
        double dx=root.x-origin.x,dy=root.y-origin.y,dz=root.z-origin.z;
        out.distance_h=sqrt(dx*dx+dy*dy+dz*dz)/p.h;
        CapillaryPoint g{};capillary_color_gradient(root,p,c,g);double norm=sqrt(g.x*g.x+g.y*g.y+g.z*g.z);
        out.start_root_cosine=-(g.x*n.x+g.y*n.y+g.z*n.z)/norm;
        double cg[3]{};for(int d=0;d<3;d++)cg[d]=.5*(capillary_color_at(capillary_offset(root,d,p.h),p,c)-capillary_color_at(capillary_offset(root,d,-p.h),p,c));
        out.root_gradient_cosine=(cg[0]*g.x+cg[1]*g.y+cg[2]*g.z)/(sqrt(cg[0]*cg[0]+cg[1]*cg[1]+cg[2]*cg[2])*norm);
        out.reversed_rejected=!capillary_projected_hessian(root,selected_ray*(-1),p,c,k);
        out.tangent_rejected=!capillary_projected_hessian(root,axis_vector((axis+2)%3,1),p,c,k);
    }
    *result=out;
}
}
int main(){
    try{
        Solver s(configuration("static",.0005,.001));Buffer<GuardResult> buffer;buffer.alloc(1);bool all=true;
        constexpr double expected_distance=2.70923045538,expected_curvature=-.0981993386983;
        for(int axis=0;axis<3;axis++)for(double scale:{.25,1.,4.}){
            s.clear(s.flags.p,sizeof(unsigned));guard_field<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary,axis,scale,false);
            capillary_normals<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary);
            guard_probe<<<1,1,0,s.stream>>>(s.p,s.capillary,axis,false,buffer.p);const auto q=download(s,buffer.p,1)[0];
            double error=std::abs(q.curvature_h/expected_curvature-1),distance_error=std::abs(q.distance_h-expected_distance);
            bool passed=q.root_ok&&q.curvature_ok&&q.reversed_rejected&&q.tangent_rejected&&!s.read_flags()&&
                q.start_root_cosine>0&&q.start_root_cosine<.5&&q.root_gradient_cosine>.99999&&error<1e-5&&distance_error<1e-5;
            all&=passed;JsonLine out;out.text("case","smooth_oblique_root");out.boolean("passed",passed);out.integer("axis",axis);out.number("field_scale",scale);
            out.boolean("actual_root_helper_resolved",q.root_ok);out.boolean("actual_ph_helper_resolved",q.curvature_ok);
            out.boolean("reversed_crossing_rejected",q.reversed_rejected);out.boolean("tangent_crossing_rejected",q.tangent_rejected);
            out.number("root_distance_h",q.distance_h);out.number("root_distance_error_h",distance_error);out.number("dimensionless_curvature",q.curvature_h);
            out.number("curvature_relative_error",error);out.number("root_start_cosine",q.start_root_cosine);out.number("same_root_gradient_cosine",q.root_gradient_cosine);
        }
        guard_field<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary,0,1,true);
        capillary_normals<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary);
        guard_probe<<<1,1,0,s.stream>>>(s.p,s.capillary,0,true,buffer.p);const auto q=download(s,buffer.p,1)[0];
        bool passed=q.degenerate_rejected&&!s.read_flags();all&=passed;
        {JsonLine out;out.text("case","degenerate_interface_gradient");out.boolean("passed",passed);out.boolean("actual_ph_helper_rejected",q.degenerate_rejected);}
        return all?0:2;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 2;}
}
