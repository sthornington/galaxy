// Independent late-rejection contract test. Includes the frozen production
// solver without changing its API, trajectory harness, or numerical gates.
#include <cstring>
#include <iomanip>
#include <iostream>
#ifndef LAB_CAPILLARY_SOLVER_SOURCE
#define LAB_CAPILLARY_SOLVER_SOURCE "flip.cu"
#endif
#include LAB_CAPILLARY_SOLVER_SOURCE
#if !defined(LAB_FLIP_APIC) || !defined(LAB_FLIP_MULTIGRID) || !defined(LAB_FLIP_RT0_ADVECTION) || !defined(LAB_FLIP_OCCUPIED_SURFACE) || !defined(LAB_FLIP_GRID_CFL_HINT) || !defined(LAB_FLIP_PCG_GRAPH) || !defined(LAB_FLIP_P2G_WARP) || !defined(LAB_FLIP_CACHE_ONLY) || !defined(LAB_FLIP_WALL_REDUCTION)
#error "Rollback acceptance must use the complete production feature set"
#endif
#ifdef LAB_FLIP_TEST_MAIN
#error "Compile the independent rollback harness without LAB_FLIP_TEST_MAIN"
#endif
static_assert(sizeof(LabFlipConfig)==256,"Rollback acceptance requires configuration ABI2");
static_assert(sizeof(LabFlipDiagnostics)==448,"Rollback acceptance requires diagnostics ABI4");

namespace {
LabFlipConfig rollback_config() {
    LabFlipConfig c{};
    c.abi_version=2;c.scenario=3;c.max_particles=2000000;c.max_substeps=64;
    c.wall_mask=63;c.pressure_max_iterations=256;c.markers_per_axis=3;
    c.spacing_m=.0005;c.rest_density_kg_m3=1030;c.kinematic_viscosity_m2_s=2e-6;
    c.base_dt_s=.001;c.cfl_factor=.5;c.pressure_tolerance=1e-5;
    c.flip_ratio=0;c.volume_warning_fraction=.03;c.surface_tension_n_m=.05;
    for(unsigned d=0;d<3;d++){
        c.domain_size_m[d]=.024;c.fluid_max_m[d]=.024;c.droplet_center_m[d]=.012;
    }
    c.droplet_radius_m=.006;
    return c;
}

template<class T> std::vector<T> readback(Solver& s,const T* input,size_t count) {
    std::vector<T> result(count);
    check(cudaMemcpyAsync(result.data(),input,count*sizeof(T),cudaMemcpyDeviceToHost,s.stream),"rollback test readback");
    s.sync();return result;
}

struct Snapshot {
    LabFlipDiagnostics diagnostics{};
    std::vector<unsigned char> particle_bytes,affine_bytes,phi_bytes;
    std::vector<unsigned char> negative_radius_bytes,positive_bytes;
    PlsTrial accepted_pls{};
    unsigned positive_count=0,positive_capacity=0;
    std::array<uint64_t,4> pls_max_counts{};
    std::array<double,4> pls_max_changes{};
    double total_energy=0;
};

Snapshot capture(Solver& s) {
    Snapshot result;char error[1024]{};
    require(lab_flip_diagnostics(&s,&result.diagnostics,error,sizeof error)==0,"accepted diagnostics unavailable after rejection");
    result.particle_bytes=readback(s,reinterpret_cast<const unsigned char*>(s.current.p),size_t(s.p.np)*sizeof(Particle));
    result.affine_bytes=readback(s,reinterpret_cast<const unsigned char*>(s.current_affine.p),size_t(s.p.np)*sizeof(Affine));
    result.phi_bytes=readback(s,reinterpret_cast<const unsigned char*>(s.current_phi.p),size_t(s.p.nc)*sizeof(float));
    result.negative_radius_bytes=readback(s,reinterpret_cast<const unsigned char*>(s.current_negative_radius.p),size_t(s.p.np)*sizeof(float));
    result.positive_bytes=readback(s,reinterpret_cast<const unsigned char*>(s.current_positive.p),size_t(s.positive_count)*sizeof(float4));
    result.accepted_pls=s.last_pls;result.positive_count=s.positive_count;result.positive_capacity=s.positive_capacity;
    result.pls_max_counts={s.max_pls_negative_escaped_seen,s.max_pls_positive_escaped_seen,
        s.max_pls_corrected_grid_nodes_seen,s.max_pls_negative_undercovered_cells_seen};
    result.pls_max_changes={s.max_abs_pls_correction_volume_change_seen,s.max_abs_pls_correction_area_change_seen,
        s.total_abs_pls_correction_volume_change,s.total_abs_pls_correction_area_change};
    result.total_energy=s.total_energy_J;return result;
}

bool same_physical_diagnostics(LabFlipDiagnostics a,LabFlipDiagnostics b) {
    // Failure flags and cap counters describe the attempt, not a committed
    // physical state. last_substeps is reset at the start of an attempted
    // base step; total_substeps and completed_base_steps remain strict below.
    a.status_flags=b.status_flags=0;
    a.timestep_cap_hits=b.timestep_cap_hits=0;
    a.last_substeps=b.last_substeps=0;
    return std::memcmp(&a,&b,sizeof a)==0;
}

bool same_pls(const Snapshot& a,const Snapshot& b){
    const auto& x=a.accepted_pls;const auto& y=b.accepted_pls;
    return a.negative_radius_bytes==b.negative_radius_bytes&&a.positive_bytes==b.positive_bytes&&
        a.positive_count==b.positive_count&&a.positive_capacity==b.positive_capacity&&
        a.pls_max_counts==b.pls_max_counts&&a.pls_max_changes==b.pls_max_changes&&
        std::memcmp(x.counts,y.counts,sizeof x.counts)==0&&x.positive_count==y.positive_count&&
        x.volume_change==y.volume_change&&x.area_change==y.area_change&&x.passes==y.passes&&
        std::memcmp(x.before_volume,y.before_volume,sizeof x.before_volume)==0&&
        std::memcmp(x.after_volume,y.after_volume,sizeof x.after_volume)==0&&
        std::memcmp(x.before_area,y.before_area,sizeof x.before_area)==0&&
        std::memcmp(x.after_area,y.after_area,sizeof x.after_area)==0;
}
bool same_accepted(const Snapshot& a,const Snapshot& b) {
    return a.particle_bytes==b.particle_bytes&&a.affine_bytes==b.affine_bytes&&a.phi_bytes==b.phi_bytes&&
        same_pls(a,b)&&
        same_physical_diagnostics(a.diagnostics,b.diagnostics)&&
        std::memcmp(&a.total_energy,&b.total_energy,sizeof(double))==0;
}

bool same_surface(const LabFlipDiagnostics& a,const LabFlipDiagnostics& b) {
    return a.surface_area_m2==b.surface_area_m2&&a.surface_energy_J==b.surface_energy_J&&
        a.initial_surface_energy_J==b.initial_surface_energy_J&&
        a.max_abs_curvature_m_inv==b.max_abs_curvature_m_inv&&
        a.interface_volume_m3==b.interface_volume_m3&&a.initial_interface_volume_m3==b.initial_interface_volume_m3&&
        a.relative_interface_volume_error==b.relative_interface_volume_error&&
        a.interface_cells==b.interface_cells&&a.curvature_fallback_cells==b.curvature_fallback_cells;
}

void verify_returned(const LabFlipDiagnostics& returned,const Snapshot& actual) {
    require(std::memcmp(&returned,&actual.diagnostics,sizeof returned)==0,
        "advance failure output differs from subsequent cached diagnostics");
}

bool retry_retains(Solver& s,const Snapshot& accepted) {
    LabFlipDiagnostics returned{};char error[1024]{};
    int code=lab_flip_advance(&s,1,&returned,error,sizeof error);
    auto after=capture(s);verify_returned(returned,after);
    return code!=0&&std::string(error).find("terminal")!=std::string::npos&&
        same_accepted(accepted,after)&&
        std::memcmp(&accepted.diagnostics,&after.diagnostics,sizeof returned)==0;
}

struct Results {
    bool energy_stage=false,energy_preserved=false,energy_retry=false;
    bool energy_scratch_changed=false,energy_affine_nonzero=false,energy_trial_surface_clean=false;
    bool energy_phi_preserved=false,energy_pls_preserved=false,energy_trial_pls_complete=false;
    bool cap_prefix=false,cap_surface_current=false,cap_retry=false;
    unsigned energy_flags=0,cap_flags=0,energy_trial_flags=0,energy_last_substeps_before=0,energy_last_substeps_after=0;
    uint64_t energy_base_steps=0,energy_substeps=0,cap_substeps=0;
    double energy_time=0,energy_area_before=0,energy_area_after=0,energy_scratch_area=0;
    double cap_time=0,cap_last_dt=0;
};

Results run() {
    Results r;auto config=rollback_config();
    {
        Solver solver(config);LabFlipDiagnostics returned{};char error[1024]{};
        require(lab_flip_advance(&solver,1,&returned,error,sizeof error)==0,
            "nonzero-sigma valid accepted prefix failed before rollback test");
        auto before=capture(solver);
        require(before.diagnostics.status_flags==0&&before.diagnostics.completed_base_steps==1&&
            before.diagnostics.total_substeps>0&&before.diagnostics.time_s>0&&before.diagnostics.surface_energy_J>0,
            "rollback test did not establish a clean capillary prefix");
        auto scratch_before=readback(solver,solver.capillary_area.p,solver.p.nc);
        for(auto byte:before.affine_bytes)r.energy_affine_nonzero|=byte!=0;
        // Test-only fault injection: force the ACTUAL late energy check to
        // reject, after next-marker geometry and surface area are computed.
        // This is not a production input, acceptance-tolerance change, or
        // trajectory correction. Accepted cached physical energy stays intact.
        solver.initial_total_energy_J=.25*solver.total_energy_J;
        int code=lab_flip_advance(&solver,1,&returned,error,sizeof error);
        auto after=capture(solver);verify_returned(returned,after);
        r.energy_stage=code!=0&&std::string(error).find("kinetic+gravitational+surface energy")!=std::string::npos;
        r.energy_flags=after.diagnostics.status_flags;
        r.energy_phi_preserved=before.phi_bytes==after.phi_bytes;
        r.energy_pls_preserved=same_pls(before,after);
        r.energy_trial_pls_complete=solver.pending_pls.passes==2&&solver.pending_pls.positive_count>0&&
            solver.pending_pls.positive_count<=solver.positive_capacity;
        r.energy_preserved=same_accepted(before,after)&&same_surface(before.diagnostics,after.diagnostics);
        auto scratch_after=readback(solver,solver.capillary_area.p,solver.p.nc);
        r.energy_scratch_changed=scratch_before!=scratch_after;
        auto trial_surface=solver.capillary_stats();r.energy_scratch_area=trial_surface.area;
        auto trial_geometry=solver.grid_stats(false);
        r.energy_trial_flags=solver.read_flags();
        r.energy_trial_surface_clean=r.energy_trial_flags==0&&!trial_surface.invalid&&
            std::isfinite(trial_surface.area)&&trial_surface.area>0&&
            std::isfinite(trial_surface.max_curvature)&&trial_surface.interfaces>0&&
            std::isfinite(trial_surface.volume)&&trial_surface.volume>0&&
            std::abs(trial_surface.volume/before.diagnostics.initial_interface_volume_m3-1)<=config.volume_warning_fraction&&
            !trial_geometry.invalid&&trial_geometry.active>0&&
            std::abs(trial_geometry.reconstructed/before.diagnostics.initial_reconstructed_volume_m3-1)<=config.volume_warning_fraction;
        r.energy_area_before=before.diagnostics.surface_area_m2;r.energy_area_after=after.diagnostics.surface_area_m2;
        r.energy_time=after.diagnostics.time_s;r.energy_base_steps=after.diagnostics.completed_base_steps;
        r.energy_substeps=after.diagnostics.total_substeps;
        r.energy_last_substeps_before=before.diagnostics.last_substeps;
        r.energy_last_substeps_after=after.diagnostics.last_substeps;
        r.energy_retry=retry_retains(solver,after);
        require(r.energy_stage&&r.energy_trial_surface_clean&&r.energy_trial_pls_complete&&r.energy_pls_preserved&&
            r.energy_flags==LAB_FLIP_ENERGY_LIMIT&&r.energy_preserved&&r.energy_retry,
            "late capillary energy rejection or terminal retry changed accepted physical state");
    }
    {
        config.max_substeps=1;Solver solver(config);
        const auto initial=capture(solver);LabFlipDiagnostics returned{};char error[1024]{};
        require(initial.diagnostics.capillary_dt_s<config.base_dt_s,
            "one-substep fixture does not require more than one capillary substep");
        int code=lab_flip_advance(&solver,1,&returned,error,sizeof error);
        auto after=capture(solver);verify_returned(returned,after);
        r.cap_flags=after.diagnostics.status_flags;r.cap_time=after.diagnostics.time_s;
        r.cap_last_dt=after.diagnostics.last_dt_s;r.cap_substeps=after.diagnostics.total_substeps;
        r.cap_prefix=code!=0&&r.cap_flags==LAB_FLIP_STEP_LIMIT&&r.cap_time>0&&r.cap_time<config.base_dt_s&&
            r.cap_time==r.cap_last_dt&&after.diagnostics.completed_base_steps==0&&r.cap_substeps==1&&
            after.diagnostics.last_substeps==1&&after.diagnostics.timestep_cap_hits==1;
        // The cap fires before another trial begins, so existing scratch is
        // precisely the last accepted next-marker reconstruction. Do not
        // re-scatter markers and introduce a different reduction order here.
        auto surface=solver.capillary_stats();const auto& d=after.diagnostics;
        r.cap_surface_current=solver.last_pls.passes==2&&solver.positive_count==d.pls_positive_tracers&&
            solver.last_pls.positive_count==solver.positive_count&&solver.positive_count>0&&
            !surface.invalid&&surface.area==d.surface_area_m2&&
            config.surface_tension_n_m*surface.area==d.surface_energy_J&&
            surface.max_curvature==d.max_abs_curvature_m_inv&&surface.interfaces==d.interface_cells&&
            surface.fallback==d.curvature_fallback_cells&&d.initial_surface_energy_J==initial.diagnostics.initial_surface_energy_J&&
            surface.volume==d.interface_volume_m3&&d.initial_interface_volume_m3==initial.diagnostics.initial_interface_volume_m3&&
            surface.volume/d.initial_interface_volume_m3-1==d.relative_interface_volume_error;
        r.cap_retry=retry_retains(solver,after);
        require(r.cap_prefix&&r.cap_surface_current&&r.cap_retry,
            "capped nonzero-sigma accepted prefix lost current surface telemetry or terminal state");
    }
    return r;
}
}

int main() {
    try {
        const auto r=run();
        std::cout<<std::boolalpha<<std::setprecision(17)
            <<"{\"case\":\"capillary_rollback\",\"passed\":true,\"case_count\":2,\"surface_tension_n_m\":0.05"
            <<",\"energy_rejected_after_trial_surface\":"<<r.energy_stage
            <<",\"energy_rejection_flags\":"<<r.energy_flags
            <<",\"energy_trial_geometry_flags\":"<<r.energy_trial_flags
            <<",\"energy_trial_surface_clean\":"<<r.energy_trial_surface_clean
            <<",\"energy_accepted_phi_bytes_preserved\":"<<r.energy_phi_preserved
            <<",\"energy_accepted_pls_tracer_radius_history_preserved\":"<<r.energy_pls_preserved
            <<",\"energy_provisional_pls_correction_and_replenishment_completed\":"<<r.energy_trial_pls_complete
            <<",\"energy_particle_affine_clock_diagnostics_preserved\":"<<r.energy_preserved
            <<",\"energy_terminal_retry_preserved\":"<<r.energy_retry
            <<",\"energy_provisional_scratch_changed\":"<<r.energy_scratch_changed
            <<",\"energy_accepted_affine_nonzero\":"<<r.energy_affine_nonzero
            <<",\"energy_accepted_time_s\":"<<r.energy_time
            <<",\"energy_accepted_base_steps\":"<<r.energy_base_steps
            <<",\"energy_accepted_total_substeps\":"<<r.energy_substeps
            <<",\"energy_attempt_last_substeps_before\":"<<r.energy_last_substeps_before
            <<",\"energy_attempt_last_substeps_after\":"<<r.energy_last_substeps_after
            <<",\"energy_accepted_area_before_m2\":"<<r.energy_area_before
            <<",\"energy_accepted_area_after_m2\":"<<r.energy_area_after
            <<",\"energy_rejected_scratch_area_m2\":"<<r.energy_scratch_area
            <<",\"cap_rejection_flags\":"<<r.cap_flags
            <<",\"cap_accepted_prefix\":"<<r.cap_prefix
            <<",\"cap_surface_matches_accepted_geometry\":"<<r.cap_surface_current
            <<",\"cap_terminal_retry_preserved\":"<<r.cap_retry
            <<",\"cap_accepted_time_s\":"<<r.cap_time
            <<",\"cap_accepted_last_dt_s\":"<<r.cap_last_dt
            <<",\"cap_accepted_total_substeps\":"<<r.cap_substeps<<"}\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<'\n';return 2;
    }
}
