// Bounded grid-edge inventory tests against a separate host enumeration with
// NO distance pruning. Dedicated manufactured fields, not trajectory repairs.
#define main frozen_capillary_acceptance_main
#include "flip_capillary_test.cu"
#undef main

namespace {
struct Query {int q[3];int sign;};
__global__ void edge_field(Params p,CapillaryFields c,Query query,unsigned fixture){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    int u=(x-query.q[0])*query.sign,v=(y-query.q[1])*query.sign,w=(z-query.q[2])*query.sign;double F=-1;
    if(fixture==0)F=u==1&&v==1&&w==1?1:-1;
    if(fixture==1)F=u==2&&v==1&&w==0?1:-1;
    if(fixture==3)F=u-3;
    if(fixture==4)F=u-3.125;
    if(fixture==5)F=u<2?-2*(u-2):u-2;
    if(fixture==6)F=1e-7*(u-.5);
    if(fixture==7)F=0;
    if(fixture==8)F=u+2*v+3*w-2.75;
    if(fixture==9)F=u-.5;
    if(fixture==10)F=u==1&&v==1&&w==1?1:-abs(u)-abs(v)-abs(w);
    c.concentration[i]=float(.5+F);
}
struct EdgeResult {CapillaryPoint root,selected_root,pruned_root;V outward,selected_outward;double distance_h,pruned_distance_h;unsigned improved,selected,pruned_improved;};
__global__ void edge_probe(Params p,CapillaryFields c,Query query,EdgeResult* result){
    if(threadIdx.x)return;EdgeResult out{};out.distance_h=1e30;
    out.improved=capillary_grid_edge_root(query.q[0],query.q[1],query.q[2],p,c,out.root,out.outward,out.distance_h);
    unsigned reason=0;out.selected=capillary_surface_root(query.q[0],query.q[1],query.q[2],p,c,out.selected_root,reason,&out.selected_outward);
    if(out.selected){
        double dx=out.selected_root.x/p.h-.5-query.q[0],dy=out.selected_root.y/p.h-.5-query.q[1],dz=out.selected_root.z/p.h-.5-query.q[2];
        out.pruned_distance_h=sqrt(dx*dx+dy*dy+dz*dz);out.pruned_root=out.selected_root;V direction=out.selected_outward;
        out.pruned_improved=capillary_grid_edge_root(query.q[0],query.q[1],query.q[2],p,c,out.pruned_root,direction,out.pruned_distance_h);
    }
    *result=out;
}
struct Reference {bool found=false;double distance=1e30;std::array<double,3> root{},outward{};unsigned candidates=0;};
Reference enumerate(const std::vector<float>& colors,const Params& p,Query query){
    const int size[]={p.nx,p.ny,p.nz};
    auto sample=[&](std::array<int,3> q){
        for(int d=0;d<3;d++)while(q[d]<0||q[d]>=size[d])q[d]=q[d]<0?-q[d]-1:2*size[d]-q[d]-1;
        return double(colors[q[0]+p.nx*(q[1]+p.ny*q[2])]);
    };
    Reference result;
    for(int axis=0;axis<3;axis++)for(int a=-3;a<=2;a++)for(int b=-3;b<=3;b++)for(int d=-3;d<=3;d++){
        int u=(axis+1)%3,v=(axis+2)%3;std::array<int,3> q{query.q[0],query.q[1],query.q[2]};q[axis]+=a;q[u]+=b;q[v]+=d;
        auto end=q;end[axis]++;double left=sample(q)-.5,right=sample(end)-.5;
        if(left==right||left*right>0)continue;
        double alpha=left/(left-right);std::array<double,3> root{double(q[0]),double(q[1]),double(q[2])};root[axis]+=alpha;
        bool physical=true;double radius2=0;
        for(int k=0;k<3;k++){physical&=root[k]>=-.5&&root[k]<=size[k]-.5;double delta=root[k]-query.q[k];radius2+=delta*delta;}
        if(!physical||radius2>9)continue;
        // Axis-edge directional derivatives can be computed independently from
        // their one-dimensional scalar traces, including either side of a knot.
        double incoming=right-left,outgoing=incoming;
        if(alpha==0){auto previous=q;previous[axis]--;incoming=sample(q)-sample(previous);}
        if(alpha==1){auto next=end;next[axis]++;outgoing=sample(next)-sample(end);}
        double orientation=right<left?1:-1,scale=.5;
        for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
            auto corner=q;corner[0]+=dx;corner[1]+=dy;corner[2]+=dz;scale=std::max(scale,std::abs(sample(corner)));
        }
        // These fixtures keep a large margin: conservative union support in
        // this host oracle cannot move a nearly-on-threshold acceptance.
        if(-orientation*incoming<=0x1p-12*scale||-orientation*outgoing<=0x1p-12*scale)continue;
        result.candidates++;double distance=std::sqrt(radius2);
        if(distance<result.distance){result.found=true;result.distance=distance;result.root=root;result.outward={};result.outward[axis]=orientation;}
    }
    return result;
}
}
int main(){
    try{
        Solver s(configuration("static",.0005,.001));Buffer<EdgeResult> result;result.alloc(1);bool all=true;
        const char* names[]={"off_axis_island_nearest_tie","nonincident_island","no_zero","closed_radius_exact_boundary","outside_radius","asymmetric_cusp","ill_conditioned_edge","zero_plateau","short_oblique_ray_pruning","short_axis_ray_pruning","undefined_zero_query"};
        for(unsigned run=0;run<13;run++){
            unsigned fixture=run<11?run:0;Query query{{16,16,16},1};
            if(run==11)query={{0,0,0},1};if(run==12)query={{s.p.nx-1,s.p.ny-1,s.p.nz-1},-1};
            s.clear(s.flags.p,sizeof(unsigned));edge_field<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary,query,fixture);
            capillary_normals<<<s.cells_blocks(),BLOCK,0,s.stream>>>(s.p,s.capillary);
            edge_probe<<<1,1,0,s.stream>>>(s.p,s.capillary,query,result.p);auto q=download(s,result.p,1)[0];auto colors=download(s,s.capillary_concentration.p,s.p.nc);
            auto reference=enumerate(colors,s.p,query);bool passed=bool(q.improved)==reference.found&&!s.read_flags();double error=0,point_error=0;
            if(reference.found){
                error=std::abs(q.distance_h-reference.distance);double root[]={q.root.x/s.p.h-.5,q.root.y/s.p.h-.5,q.root.z/s.p.h-.5};double outward[]={q.outward.x,q.outward.y,q.outward.z};
                for(int d=0;d<3;d++){point_error=std::max(point_error,std::abs(root[d]-reference.root[d]));passed&=outward[d]==reference.outward[d];}
                passed&=error<1e-10&&point_error<1e-10;
            }
            if(fixture==0){passed&=q.selected&&reference.found&&std::abs(reference.distance-1.5)<1e-12;}
            if(fixture==3)passed&=q.selected&&reference.distance==3;
            if(fixture==8||fixture==9){passed&=q.selected&&!q.pruned_improved&&q.pruned_distance_h<1;}
            if(fixture==2||fixture==4||fixture==5||fixture==6||fixture==7||fixture==10)passed&=!q.selected;
            all&=passed;JsonLine out;out.text("case",run==11?"tank_min_corner":run==12?"tank_max_corner":names[fixture]);out.boolean("passed",passed);
            out.boolean("edge_resolved",q.improved);out.boolean("selector_resolved",q.selected);out.boolean("reference_resolved",reference.found);out.integer("unpruned_admissible_candidates",reference.candidates);
            out.number("edge_distance_h",q.improved?q.distance_h:0);out.number("reference_distance_h",reference.found?reference.distance:0);out.number("distance_error_h",error);out.number("point_error_h",point_error);
            out.boolean("post_selector_inventory_improved",q.pruned_improved);out.number("post_selector_distance_h",q.pruned_distance_h);
        }
        return all?0:2;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 2;}
}
