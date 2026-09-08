// Independent same-state cache oracle. This does not change production math.
// Include the established physical fixture helpers, but supply a separate main.
#define main prior_capillary_acceptance_main
#include "flip_capillary_test.cu"
#undef main
#include <cstring>

namespace {
using Bytes=std::vector<unsigned char>;
template<class T> Bytes bytes(Solver& s,const T* input,size_t count){
    return download(s,reinterpret_cast<const unsigned char*>(input),count*sizeof(T));
}
struct GeometryBytes {
    std::array<Bytes,10> arrays;
    bool operator==(const GeometryBytes& b) const{return arrays==b.arrays;}
};
GeometryBytes geometry_bytes(Solver& s){
    auto stats=s.capillary_stats();
    require(!s.read_flags()&&!stats.invalid&&stats.area>0&&stats.volume>0&&stats.interfaces>0,
        "cache oracle geometry is not clean");
    return {{bytes(s,s.capillary_concentration.p,s.p.nc),bytes(s,s.capillary_normal.p,s.p.nc),
        bytes(s,s.capillary_area.p,s.p.nc),bytes(s,s.capillary_volume.p,s.p.nc),
        bytes(s,s.capillary_curvature.p,s.p.nc),bytes(s,s.capillary_method.p,s.p.nc),
        bytes(s,s.capillary_disagreement.p,s.p.nc),bytes(s,s.fluid.p,s.p.nc),
        bytes(s,s.occupied.p,s.p.nc),bytes(s,s.capillary_crossing_failures.p,3)}};
}
struct AcceptedBytes {
    std::array<Bytes,5> arrays;
    unsigned positive_count;
    double time;
    uint64_t steps,substeps;
    bool operator==(const AcceptedBytes& b)const{
        return arrays==b.arrays&&positive_count==b.positive_count&&time==b.time&&
            steps==b.steps&&substeps==b.substeps;
    }
};
AcceptedBytes accepted_bytes(Solver& s){
    return {{bytes(s,s.current.p,s.p.np),bytes(s,s.current_affine.p,s.p.np),
        bytes(s,s.current_phi.p,s.p.nc),bytes(s,s.current_negative_radius.p,s.p.np),
        bytes(s,s.current_positive.p,s.positive_count)},s.positive_count,
        s.diag.time_s,s.diag.completed_base_steps,s.diag.total_substeps};
}
void emit(const char* name,Solver& s,size_t compared=0){
    JsonLine out;out.text("case",name);out.boolean("passed",true);
    out.boolean("same_state_byte_comparison",true);out.integer("compared_bytes",compared);
    out.integer("grid_cells",s.p.nc);out.integer("material_particles",s.p.np);
    out.integer("status_flags",s.read_flags());out.number("accepted_time_s",s.diag.time_s);
}
size_t byte_count(const GeometryBytes& b){size_t n=0;for(const auto& a:b.arrays)n+=a.size();return n;}
void advance_clean(Solver& s){
    LabFlipDiagnostics out{};char error[1024]{};
    require(lab_flip_advance(&s,1,&out,error,sizeof error)==0,error);
    require(!out.status_flags&&s.accepted_capillary_geometry_valid&&
        s.accepted_capillary_geometry_substep==out.total_substeps,"accepted cache generation missing");
}
void overwrite_curvature(Solver& s){
    std::vector<float> sentinel(s.p.nc,12345.0f);
    check(cudaMemcpyAsync(s.capillary_curvature.p,sentinel.data(),sentinel.size()*sizeof(float),
        cudaMemcpyHostToDevice,s.stream),"cache oracle sentinel");
}
void accepted_and_forced(){
    Solver s(configuration("static",.001,.001));
    require(Solver::capillary_reuse_enabled(),"oracle requires the enabled production cache");
    require(!s.accepted_capillary_geometry_valid&&!s.post_pls_area_valid,"IC silently marked reusable");
    auto initial=geometry_bytes(s);s.build_grid(s.current.p);
    require(initial==geometry_bytes(s)&&!s.accepted_capillary_geometry_valid,
        "default IC rebuild changed geometry or marked a cache");
    emit("initial_default_reconstruction_exact",s,byte_count(initial));
    advance_clean(s);auto before=geometry_bytes(s);auto accepted=accepted_bytes(s);
    for(unsigned retry=0;retry<3;retry++){
        s.build_grid(s.current.p,true);
        require(s.accepted_capillary_geometry_valid&&before==geometry_bytes(s)&&accepted==accepted_bytes(s),
            "same accepted/CFL-retry cache changed geometry or physical state");
    }
    emit("accepted_and_retry_reuse_exact",s,3*byte_count(before));
    s.build_grid(s.current.p);
    require(!s.accepted_capillary_geometry_valid&&!s.post_pls_area_valid&&
        before==geometry_bytes(s)&&accepted==accepted_bytes(s),"forced accepted reconstruction differs");
    emit("accepted_forced_reconstruction_exact",s,byte_count(before));
    // Private test-only stale capability and sentinel: generation must reject it.
    s.accepted_capillary_geometry_valid=true;
    s.accepted_capillary_geometry_substep=s.diag.total_substeps+1;
    overwrite_curvature(s);s.build_grid(s.current.p,true);
    require(!s.accepted_capillary_geometry_valid&&before==geometry_bytes(s)&&accepted==accepted_bytes(s),
        "stale generation reused overwritten curvature");
    emit("stale_generation_forces_reconstruction",s,byte_count(before));
}
void initialization(){
    Solver s(configuration("static",.001,.001));auto sphere=geometry_bytes(s);
    s.accepted_capillary_geometry_valid=true;s.accepted_capillary_geometry_substep=0;
    s.post_pls_area_valid=true;
    perturb_initial_ellipsoid(s);
    require(!s.accepted_capillary_geometry_valid&&!s.post_pls_area_valid&&s.diag.time_s==0,
        "one-time interface IC did not invalidate all cache capabilities");
    auto ellipsoid=geometry_bytes(s);
    require(sphere.arrays[0]!=ellipsoid.arrays[0],"ellipsoid IC fixture did not alter the interface");
    auto accepted=accepted_bytes(s);s.build_grid(s.current.p,true);
    require(ellipsoid==geometry_bytes(s)&&accepted==accepted_bytes(s),
        "ellipsoid IC forced reconstruction differs");
    emit("one_time_ellipsoid_ic_invalidation",s,byte_count(ellipsoid));
}
void manufactured(){
    Solver s(configuration("balanced",.001,.001));auto before=geometry_bytes(s);
    s.accepted_capillary_geometry_valid=true;s.accepted_capillary_geometry_substep=0;
    auto accepted=accepted_bytes(s);auto result=balanced_probe(s);
    require(result.cases==2&&result.max_speed<=1e-6&&result.pressure_error<=1e-4,
        "unchanged balanced-pressure physical gates failed");
    require(!s.accepted_capillary_geometry_valid&&before==geometry_bytes(s)&&accepted==accepted_bytes(s),
        "manufactured curvature overwrite leaked through default build_grid");
    emit("manufactured_pressure_default_rebuild",s,byte_count(before));
}
void post_pls(){
    Solver s(configuration("static",.001,.001));auto accepted=accepted_bytes(s);
    check(cudaMemcpyAsync(s.next.p,s.current.p,size_t(s.p.np)*sizeof(Particle),
        cudaMemcpyDeviceToDevice,s.stream),"cache oracle next material");
    check(cudaMemcpyAsync(s.next_affine.p,s.current_affine.p,size_t(s.p.np)*sizeof(Affine),
        cudaMemcpyDeviceToDevice,s.stream),"cache oracle next affine");
    // Actual production operators, dt=0, with all validity/geometry checks.
    // These modify trial scratch only; no physical trajectory is committed.
    s.advect_interface(0);s.begin_pls_trial(0);s.correct_pls_interface();
    s.maintain_interface_distance();s.correct_pls_interface();s.finish_pls_trial();
    require(!s.read_flags()&&s.pending_pls.passes==2&&s.post_pls_area_valid,
        "clean two-pass post-PLS capability was not established");
    const auto area_before=bytes(s,s.capillary_area.p,s.p.nc);
    const auto volume_before=bytes(s,s.capillary_volume.p,s.p.nc);
    s.build_geometry(s.next.p,true);auto cached=geometry_bytes(s);
    require(!s.post_pls_area_valid&&!s.accepted_capillary_geometry_valid&&
        area_before==cached.arrays[2]&&volume_before==cached.arrays[3],
        "post-PLS geometry did not consume/preserve the exact area capability");
    s.build_geometry(s.next.p,false);
    require(cached==geometry_bytes(s)&&accepted==accepted_bytes(s),
        "same trial forced reconstruction differs from post-PLS reuse");
    emit("post_pls_one_use_area_volume_exact",s,byte_count(cached));
}
void rejection(){
    Solver s(configuration("static",.001,.001));advance_clean(s);
    auto accepted=accepted_bytes(s);auto physical=s.diag;
    s.initial_total_energy_J=.25*s.total_energy_J; // Test-only late-rejection injection.
    LabFlipDiagnostics out{};char error[1024]{};
    int code=lab_flip_advance(&s,1,&out,error,sizeof error);
    require(code!=0&&std::string(error).find("kinetic+gravitational+surface energy")!=std::string::npos&&
        out.status_flags==LAB_FLIP_ENERGY_LIMIT,"test did not reach the actual late energy rejection");
    require(!s.accepted_capillary_geometry_valid&&!s.post_pls_area_valid&&
        s.pending_pls.passes==2&&accepted==accepted_bytes(s)&&
        out.surface_area_m2==physical.surface_area_m2&&out.interface_volume_m3==physical.interface_volume_m3,
        "rejected provisional geometry remained reusable or changed the accepted state");
    code=lab_flip_advance(&s,1,&out,error,sizeof error);
    require(code!=0&&std::string(error).find("terminal")!=std::string::npos&&
        accepted==accepted_bytes(s)&&!s.accepted_capillary_geometry_valid&&!s.post_pls_area_valid,
        "terminal retry revalidated provisional cache");
    emit("late_rejection_and_terminal_cache_invalidation",s);
}
}
int main(){
    try{
        accepted_and_forced();initialization();manufactured();post_pls();rejection();
        return 0;
    }catch(const std::exception& e){std::cerr<<"cache oracle failed: "<<e.what()<<'\n';return 2;}
}

