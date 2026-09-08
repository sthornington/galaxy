// Independent acceptance translation unit: includes the exact production
// solver, not its legacy TEST_MAIN. No production file is edited by this test.
// Compile with the same nine LAB_FLIP_* feature definitions as CMakeLists.txt.
#include <chrono>
#include <iomanip>
#include <iostream>
#ifndef LAB_CAPILLARY_SOLVER_SOURCE
#define LAB_CAPILLARY_SOLVER_SOURCE "flip.cu"
#endif
#include LAB_CAPILLARY_SOLVER_SOURCE
#if !defined(LAB_FLIP_APIC) || !defined(LAB_FLIP_MULTIGRID) || !defined(LAB_FLIP_RT0_ADVECTION) || !defined(LAB_FLIP_OCCUPIED_SURFACE) || !defined(LAB_FLIP_GRID_CFL_HINT) || !defined(LAB_FLIP_PCG_GRAPH) || !defined(LAB_FLIP_P2G_WARP) || !defined(LAB_FLIP_CACHE_ONLY) || !defined(LAB_FLIP_WALL_REDUCTION)
#error "Capillary acceptance must use the complete production feature set"
#endif
#ifdef LAB_FLIP_TEST_MAIN
#error "Compile the independent capillary harness without LAB_FLIP_TEST_MAIN"
#endif
static_assert(sizeof(LabFlipConfig)==256,"Acceptance requires configuration ABI2");
static_assert(sizeof(LabFlipDiagnostics)==448,"Acceptance requires diagnostics ABI4");

namespace {
constexpr double test_radius=.006,test_density=1030,test_sigma=.05,test_viscosity=2e-6;
struct JsonLine {
    bool first=true;
    JsonLine(){std::cout<<"{"<<std::setprecision(17);}
    void key(const char* name){std::cout<<(first?"":",")<<'"'<<name<<"\":";first=false;}
    void text(const char* name,const std::string& value){key(name);std::cout<<'"'<<value<<'"';}
    void number(const char* name,double value){key(name);if(std::isfinite(value))std::cout<<value;else std::cout<<"null";}
    void integer(const char* name,uint64_t value){key(name);std::cout<<value;}
    void boolean(const char* name,bool value){key(name);std::cout<<(value?"true":"false");}
    void array(const char* name,const double* values,unsigned count){key(name);std::cout<<'[';for(unsigned i=0;i<count;i++){if(i)std::cout<<',';if(std::isfinite(values[i]))std::cout<<values[i];else std::cout<<"null";}std::cout<<']';}
    ~JsonLine(){std::cout<<"}\n";std::cout.flush();}
};
template<class T> std::vector<T> download(Solver& s,const T* data,size_t count){
    std::vector<T> host(count);check(cudaMemcpyAsync(host.data(),data,count*sizeof(T),cudaMemcpyDeviceToHost,s.stream),"acceptance readback");s.sync();return host;
}
LabFlipConfig configuration(const std::string& name,double spacing,double dt){
    LabFlipConfig c{};c.abi_version=2;c.scenario=name=="flat"?0:name=="impact"?1:3;
    c.max_particles=2000000;c.max_substeps=64;c.wall_mask=63;c.pressure_max_iterations=256;c.markers_per_axis=3;
    c.spacing_m=spacing;c.rest_density_kg_m3=test_density;c.kinematic_viscosity_m2_s=test_viscosity;
    c.base_dt_s=dt;c.cfl_factor=.5;c.pressure_tolerance=1e-5;c.flip_ratio=0;c.volume_warning_fraction=.03;c.surface_tension_n_m=test_sigma;
    c.droplet_radius_m=test_radius;
    for(unsigned d=0;d<3;d++){c.domain_size_m[d]=.024;c.droplet_center_m[d]=.012;c.fluid_max_m[d]=.024;}
    if(name=="flat")c.fluid_max_m[1]=.012;
    if(name=="impact"){
        const double domain[]={.06,.06,.03},pool[]={.06,.015,.03},centre[]={.03,.042,.015};
        for(unsigned d=0;d<3;d++){c.domain_size_m[d]=domain[d];c.fluid_max_m[d]=pool[d];c.droplet_center_m[d]=centre[d];}
        c.gravity_m_s2[1]=-9.81;
    }
    return c;
}
struct Moments {
    double covariance[9]{},centre[3]{},core_pressure=0,drop_centre[3]{},drop_velocity[3]{};
    uint64_t core_count=0,drop_count=0,drop_below=0;
    double drop_min_y=std::numeric_limits<double>::infinity(),pool_top=-std::numeric_limits<double>::infinity();
};
Moments measure(const std::vector<Particle>& particles,const std::vector<unsigned char>& drop_tags){
    Moments result;
    for(const auto& particle:particles)for(unsigned d=0;d<3;d++)result.centre[d]+=double(component(particle.x,d));
    for(double& coordinate:result.centre)coordinate/=double(particles.size());
    for(size_t i=0;i<particles.size();i++){
        const auto& particle=particles[i];double delta[3];
        for(unsigned d=0;d<3;d++)delta[d]=component(particle.x,d)-result.centre[d];
        for(unsigned a=0;a<3;a++)for(unsigned b=0;b<3;b++)result.covariance[3*a+b]+=delta[a]*delta[b]/particles.size();
        if(delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2]<=.25*test_radius*test_radius){result.core_pressure+=particle.pressure;result.core_count++;}
        if(!drop_tags.empty()&&drop_tags[i]){
            result.drop_count++;result.drop_min_y=std::min(result.drop_min_y,double(particle.x.y));result.drop_below+=particle.x.y<.015;
            for(unsigned d=0;d<3;d++){result.drop_centre[d]+=component(particle.x,d);result.drop_velocity[d]+=component(particle.v,d);}
        }else if(!drop_tags.empty()&&std::hypot(double(particle.x.x)-.03,double(particle.x.z)-.015)<2*test_radius)result.pool_top=std::max(result.pool_top,double(particle.x.y));
    }
    if(result.core_count)result.core_pressure/=result.core_count;
    if(result.drop_count)for(unsigned d=0;d<3;d++){result.drop_centre[d]/=result.drop_count;result.drop_velocity[d]/=result.drop_count;}
    return result;
}
struct GeometryMetrics {uint64_t count=0,interior=0,method_count[5]{};double sum=0,squared=0,interior_max=0,method_sum[5]{},method_squared[5]{},method_max_error[5]{};};
GeometryMetrics geometry_metrics(Solver& s){
    const auto curvature=download(s,s.capillary_curvature.p,s.p.nc);
    const auto method=download(s,s.capillary_method.p,s.p.nc);GeometryMetrics result;
    for(unsigned i=0;i<s.p.nc;i++)if(method[i]){
        double value=curvature[i];result.count++;result.sum+=value;result.squared+=value*value;
        require(method[i]<=5,"unknown capillary geometry method");unsigned which=method[i]-1;
        result.method_count[which]++;result.method_sum[which]+=value;result.method_squared[which]+=value*value;
        result.method_max_error[which]=std::max(result.method_max_error[which],std::abs(value-2/test_radius));
        unsigned x=i%s.p.nx,y=(i/s.p.nx)%s.p.ny,z=i/(s.p.nx*s.p.ny);
        if(x>=4&&x+4<unsigned(s.p.nx)&&y>=4&&y+4<unsigned(s.p.ny)&&z>=4&&z+4<unsigned(s.p.nz)){
            result.interior++;result.interior_max=std::max(result.interior_max,std::abs(value));
        }
    }
    return result;
}
// A one-time volume-preserving INITIAL perturbation. The later solver only sees
// these marker locations, not a target radius, ellipsoid, mode or frequency.
void perturb_initial_ellipsoid(Solver& s){
    auto particles=download(s,s.current.p,s.p.np);const double factors[]={std::exp(-.01),std::exp(.02),std::exp(-.01)};
    for(auto& particle:particles)for(unsigned d=0;d<3;d++){
        double coordinate=s.config.droplet_center_m[d]+factors[d]*(component(particle.x,d)-s.config.droplet_center_m[d]);
        if(d==0)particle.x.x=float(coordinate);else if(d==1)particle.x.y=float(coordinate);else particle.x.z=float(coordinate);
    }
    check(cudaMemcpyAsync(s.current.p,particles.data(),particles.size()*sizeof(Particle),cudaMemcpyHostToDevice,s.stream),"initialize ellipsoid markers");
    std::vector<float> phi(s.p.nc);
    for(unsigned i=0;i<s.p.nc;i++){
        unsigned coordinate[3]={i%unsigned(s.p.nx),(i/unsigned(s.p.nx))%unsigned(s.p.ny),i/(unsigned(s.p.nx)*unsigned(s.p.ny))};
        double squared=0;
        for(unsigned d=0;d<3;d++){
            double relative=((coordinate[d]+.5)*double(s.p.h)-s.config.droplet_center_m[d])/(test_radius*factors[d]);
            squared+=relative*relative;
        }
        // An ellipsoidal implicit distance, negative in liquid, initialized
        // ONCE. Its zero set has the same determinant-one deformation as the
        // markers. No target shape is retained by the subsequent evolution.
        phi[i]=float(test_radius*(std::sqrt(squared)-1));
    }
    // This initialization-only helper rebuilds current marker geometry and
    // measures all initial volume/area/energy baselines from the new field.
    s.initialize_interface_phi(phi);
    require(!s.read_flags()&&s.diag.interface_volume_m3>0&&s.diag.surface_area_m2>0,
        "invalid matched initial ellipsoid interface");
}
void pls_line(JsonLine& out,const Solver& s){
    const auto& d=s.diag;const auto& stage=s.last_pls;
    require(stage.passes<=2,"invalid accepted PLS pass inventory");
    out.integer("pls_negative_escaped",d.pls_negative_escaped);out.integer("pls_positive_escaped",d.pls_positive_escaped);
    out.integer("pls_corrected_grid_nodes",d.pls_corrected_grid_nodes);out.integer("pls_positive_tracers",d.pls_positive_tracers);
    out.integer("pls_reseeded_positive_tracers",d.pls_reseeded_positive_tracers);out.integer("pls_negative_undercovered_cells",d.pls_negative_undercovered_cells);
    out.number("pls_correction_volume_change_m3",d.pls_correction_volume_change_m3);
    out.number("pls_correction_area_change_m2",d.pls_correction_area_change_m2);
    out.number("pls_correction_surface_energy_change_J",d.pls_correction_surface_energy_change_J);
    out.integer("curvature_estimator_disagreement_cells",d.curvature_estimator_disagreement_cells);
    out.integer("pls_correction_passes",stage.passes);
    out.integer("pls_positive_retired",stage.counts[PLS_POSITIVE_RETIRED]);out.integer("pls_positive_culled",stage.counts[PLS_POSITIVE_CULLED]);
    out.integer("pls_positive_uncovered_slots",stage.counts[PLS_POSITIVE_UNCOVERED_SLOTS]);
    out.number("total_abs_pls_correction_volume_change_m3",s.total_abs_pls_correction_volume_change);
    out.number("total_abs_pls_correction_area_change_m2",s.total_abs_pls_correction_area_change);
    out.array("pls_volume_before_m3",stage.before_volume,stage.passes);out.array("pls_volume_after_m3",stage.after_volume,stage.passes);
    out.array("pls_area_before_m2",stage.before_area,stage.passes);out.array("pls_area_after_m2",stage.after_area,stage.passes);
}
void sample_line(Solver& s,const Moments& moments){
    const auto& d=s.diag;JsonLine out;out.text("kind","sample");out.number("time_s",d.time_s);out.integer("completed_base_steps",d.completed_base_steps);
    require(d.curvature_fallback_cells+s.projected_hessian_cells<=d.interface_cells,"invalid accepted curvature method inventory");
    out.integer("interface_cells",d.interface_cells);out.integer("curvature_fallback_cells",d.curvature_fallback_cells);
    out.integer("normal_divergence_cells",d.interface_cells-d.curvature_fallback_cells-s.projected_hessian_cells);out.integer("oriented_height_cells",d.curvature_fallback_cells);
    out.integer("projected_hessian_cells",s.projected_hessian_cells);
    require(s.tangent_height_cells<=d.curvature_fallback_cells,"invalid accepted tangent method inventory");
    out.integer("cartesian_height_cells",d.curvature_fallback_cells-s.tangent_height_cells);out.integer("tangent_height_cells",s.tangent_height_cells);
    out.integer("flags",d.status_flags);out.number("pressure_relative_residual",d.pressure_relative_residual);out.number("relative_volume_error",d.relative_volume_error);
    out.number("max_speed_m_s",d.max_speed_m_s);out.array("center_of_mass_m",moments.centre,3);out.array("covariance_m2",moments.covariance,9);
    out.array("momentum_kg_m_s",d.momentum_kg_m_s,3);out.number("core_pressure_Pa",moments.core_pressure);out.integer("core_pressure_samples",moments.core_count);
    out.number("surface_area_m2",d.surface_area_m2);out.number("surface_energy_J",d.surface_energy_J);out.number("total_energy_J",s.total_energy_J);out.number("kinetic_energy_J",d.kinetic_energy_J);
    out.number("mass_kg",d.mass_kg);out.number("capillary_dt_s",d.capillary_dt_s);
    out.number("interface_volume_m3",d.interface_volume_m3);out.number("initial_interface_volume_m3",d.initial_interface_volume_m3);
    out.number("relative_interface_volume_error",d.relative_interface_volume_error);
    pls_line(out,s);
    if(moments.drop_count){out.integer("tagged_drop_particles",moments.drop_count);out.array("drop_center_of_mass_m",moments.drop_centre,3);out.array("drop_mean_velocity_m_s",moments.drop_velocity,3);
        out.integer("drop_particles_below_initial_pool",moments.drop_below);out.number("tagged_drop_bottom_m",moments.drop_min_y);out.number("local_pool_top_m",moments.pool_top);}
}
struct BalancedMetrics {double max_speed=0,pressure_error=0;unsigned cases=0;};
BalancedMetrics balanced_probe(Solver& s){
    BalancedMetrics metrics;
    for(double jump:{-100.,100.}){
        s.build_grid(s.current.p);
        // Diagnostic-only boundary field. Production reconstruction is called
        // above; replacing curvature here tests only the actual jump operator.
        std::vector<float> curvature(s.p.nc,float(jump/s.config.surface_tension_n_m));
        check(cudaMemcpyAsync(s.capillary_curvature.p,curvature.data(),curvature.size()*sizeof(float),cudaMemcpyHostToDevice,s.stream),"manufacture constant boundary pressure");
        auto solved=s.solve_pressure(s.config.base_dt_s,true);
        require(solved.converged&&!solved.invalid&&!s.read_flags(),"manufactured capillary pressure did not converge");
        project_capillary_faces<<<s.face_blocks(),BLOCK,0,s.stream>>>(s.p,s.f,s.capillary,s.config.base_dt_s,s.config.surface_tension_n_m);
        const auto grid=s.grid_stats(true),walls=s.wall_stats();
        require(!grid.invalid&&!walls.invalid&&!s.read_flags(),"manufactured capillary projection invalid");
        s.max_projection_relative_residual_seen=std::max(s.max_projection_relative_residual_seen,std::sqrt(solved.rr/std::max(solved.bb,1e-30)));
        s.max_dimensionless_divergence_seen=std::max(s.max_dimensionless_divergence_seen,s.config.base_dt_s*grid.max_div);
        metrics.max_speed=std::max(metrics.max_speed,std::sqrt(3.)*walls.max_speed);
        auto pressure=download(s,s.pressure.p,s.p.nc);auto fluid=download(s,s.fluid.p,s.p.nc);
        for(unsigned i=0;i<s.p.nc;i++)if(fluid[i])metrics.pressure_error=std::max(metrics.pressure_error,std::abs(pressure[i]/jump-1));
        metrics.cases++;
    }
    s.build_grid(s.current.p);s.update_capillary(s.capillary_stats());return metrics;
}
}

int main(int argc,char** argv){
    try{
        require(argc==5,"usage: flip-capillary CASE STEPS SPACING_M BASE_DT_S");
        std::string name=argv[1];require(name=="geometry"||name=="balanced"||name=="flat"||name=="static"||name=="oscillation"||name=="impact","unknown capillary acceptance fixture");
        unsigned steps=unsigned(std::stoul(argv[2]));require(steps<=10000,"too many acceptance steps");
        const auto c=configuration(name,std::stod(argv[3]),std::stod(argv[4]));Solver s(c);
        bool ellipsoid_interface_initialized=false;
        if(name=="oscillation"){perturb_initial_ellipsoid(s);ellipsoid_interface_initialized=true;}
        std::vector<unsigned char> drop_tags;auto particles=download(s,s.current.p,s.p.np);
        if(name=="impact"){
            drop_tags.resize(s.p.np);V centre=vector(c.droplet_center_m);
            for(unsigned i=0;i<s.p.np;i++)drop_tags[i]=double(dot(particles[i].x-centre,particles[i].x-centre))<=test_radius*test_radius;
        }
        Moments moments=measure(particles,drop_tags);double first_contact=-1,advance_seconds=0;std::string error;
        GeometryMetrics geometry=geometry_metrics(s);BalancedMetrics balanced;
        if(steps)sample_line(s,moments);
        try{
            if(name=="balanced")balanced=balanced_probe(s);
            else for(unsigned i=0;i<steps;i++){
                auto begin=std::chrono::steady_clock::now();try{s.advance(1);}catch(...){advance_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();throw;}
                advance_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
                particles=download(s,s.current.p,s.p.np);moments=measure(particles,drop_tags);
                // Diagnostic contact uses the two sampled interfaces and the
                // marker half-spacing on either side. It never moves a marker.
                if(name=="impact"&&first_contact<0&&moments.drop_min_y-moments.pool_top<=c.spacing_m/c.markers_per_axis)first_contact=s.diag.time_s;
                sample_line(s,moments);
            }
        }catch(const std::exception& e){error=e.what();}
        const auto& d=s.diag;
        {
            JsonLine out;out.text("kind","summary");out.text("case",name);out.integer("config_abi_version",c.abi_version);out.integer("diagnostics_abi_version",d.abi_version);
            out.integer("steps",steps);out.integer("completed_base_steps",d.completed_base_steps);out.integer("total_substeps",d.total_substeps);
            out.number("time_s",d.time_s);out.number("spacing_m",c.spacing_m);out.number("base_dt_s",c.base_dt_s);out.number("radius_m",test_radius);
            out.number("surface_tension_n_m",c.surface_tension_n_m);out.number("density_kg_m3",c.rest_density_kg_m3);out.number("viscosity_m2_s",c.kinematic_viscosity_m2_s);
            out.array("gravity_m_s2",c.gravity_m_s2,3);out.array("domain_size_m",c.domain_size_m,3);out.array("fluid_min_m",c.fluid_min_m,3);out.array("fluid_max_m",c.fluid_max_m,3);out.array("droplet_center_m",c.droplet_center_m,3);
            const double effective_gravity[]={double(s.p.gravity.x),double(s.p.gravity.y),double(s.p.gravity.z)};
            out.array("effective_gravity_m_s2",effective_gravity,3);
            out.number("pressure_tolerance",c.pressure_tolerance);out.number("volume_warning_fraction",c.volume_warning_fraction);out.number("flip_ratio",c.flip_ratio);
            out.number("cfl_factor",c.cfl_factor);out.integer("pressure_max_iterations",c.pressure_max_iterations);out.integer("max_substeps",c.max_substeps);
            out.integer("markers_per_axis",c.markers_per_axis);out.integer("wall_mask",c.wall_mask);out.integer("particles",d.fluid_particles);
            out.integer("flags",d.status_flags);out.integer("first_warning_flags",s.first_warning_flags);out.number("first_warning_time_s",s.first_warning_time);
            out.integer("wall_violations",d.wall_violations);out.integer("collision_corrections",d.collision_corrections);out.integer("timestep_cap_hits",d.timestep_cap_hits);
            out.number("relative_mass_error",d.mass_kg/d.initial_mass_kg-1);out.number("initial_mass_kg",d.initial_mass_kg);out.number("mass_kg",d.mass_kg);
            out.number("max_projection_relative_residual_seen",s.max_projection_relative_residual_seen);out.number("max_dimensionless_divergence_seen",s.max_dimensionless_divergence_seen);
            out.number("max_volume_error_seen",s.max_volume_error_seen);out.number("max_relative_total_energy_gain_seen",s.max_relative_total_energy_gain_seen);
            out.number("initial_total_energy_J",s.initial_total_energy_J);out.number("total_energy_J",s.total_energy_J);out.number("surface_area_m2",d.surface_area_m2);
            out.number("surface_energy_J",d.surface_energy_J);out.number("initial_surface_energy_J",d.initial_surface_energy_J);out.boolean("surface_energy_in_total",true);
            out.number("interface_volume_m3",d.interface_volume_m3);out.number("initial_interface_volume_m3",d.initial_interface_volume_m3);
            out.number("relative_interface_volume_error",d.relative_interface_volume_error);
            out.number("max_interface_volume_error_seen",s.max_interface_volume_error_seen);
            out.text("interface_geometry","two_sign_particle_corrected_advected_level_set");out.boolean("ellipsoid_interface_initialized",ellipsoid_interface_initialized);
            out.integer("grid_cells",s.p.nc);out.integer("pls_positive_capacity",s.positive_capacity);
            out.boolean("pls_geometric_particles_carry_material_mass",false);
            out.boolean("curvature_estimator_alignment_is_hard_guard",false);
            pls_line(out,s);
            out.integer("max_pls_negative_escaped_seen",s.max_pls_negative_escaped_seen);
            out.integer("max_pls_positive_escaped_seen",s.max_pls_positive_escaped_seen);
            out.integer("max_pls_corrected_grid_nodes_seen",s.max_pls_corrected_grid_nodes_seen);
            out.integer("max_pls_negative_undercovered_cells_seen",s.max_pls_negative_undercovered_cells_seen);
            out.number("max_abs_pls_correction_volume_change_seen",s.max_abs_pls_correction_volume_change_seen);
            out.number("max_abs_pls_correction_area_change_seen",s.max_abs_pls_correction_area_change_seen);
            out.number("capillary_dt_s",d.capillary_dt_s);out.integer("interface_cells",d.interface_cells);out.integer("curvature_fallback_cells",d.curvature_fallback_cells);
            require(d.curvature_fallback_cells+s.projected_hessian_cells<=d.interface_cells,"invalid accepted curvature method inventory");
            out.integer("normal_divergence_cells",d.interface_cells-d.curvature_fallback_cells-s.projected_hessian_cells);out.integer("oriented_height_cells",d.curvature_fallback_cells);
            out.integer("projected_hessian_cells",s.projected_hessian_cells);
            require(s.tangent_height_cells<=d.curvature_fallback_cells,"invalid accepted tangent method inventory");
            out.integer("cartesian_height_cells",d.curvature_fallback_cells-s.tangent_height_cells);out.integer("tangent_height_cells",s.tangent_height_cells);
            out.integer("curvature_method_schema",5);
            out.integer("max_oriented_height_cells_seen",s.max_oriented_height_cells_seen);
            out.integer("max_tangent_height_cells_seen",s.max_tangent_height_cells_seen);
            out.integer("max_projected_hessian_cells_seen",s.max_projected_hessian_cells_seen);
            out.number("max_abs_curvature_m_inv",d.max_abs_curvature_m_inv);out.number("advance_wall_s",advance_seconds);
            out.integer("interface_curvature_samples",geometry.count);out.number("interface_curvature_sum_m_inv",geometry.sum);out.number("interface_curvature_sum_squared_m_inv2",geometry.squared);
            out.integer("height_curvature_samples",geometry.method_count[0]);out.number("height_curvature_sum_m_inv",geometry.method_sum[0]);out.number("height_curvature_sum_squared_m_inv2",geometry.method_squared[0]);out.number("height_curvature_max_sphere_error_m_inv",geometry.method_max_error[0]);
            out.integer("fallback_curvature_samples",geometry.method_count[1]);out.number("fallback_curvature_sum_m_inv",geometry.method_sum[1]);out.number("fallback_curvature_sum_squared_m_inv2",geometry.method_squared[1]);out.number("fallback_curvature_max_sphere_error_m_inv",geometry.method_max_error[1]);
            // The legacy fallback_* moment names above describe method2 and
            // are retained only for historical artifact comparability. These
            // explicit names distinguish actual method3/4 fallback activation.
            out.integer("normal_divergence_curvature_samples",geometry.method_count[1]);out.number("normal_divergence_curvature_sum_m_inv",geometry.method_sum[1]);out.number("normal_divergence_curvature_sum_squared_m_inv2",geometry.method_squared[1]);out.number("normal_divergence_curvature_max_sphere_error_m_inv",geometry.method_max_error[1]);
            out.integer("oriented_height_curvature_samples",geometry.method_count[2]);out.number("oriented_height_curvature_sum_m_inv",geometry.method_sum[2]);out.number("oriented_height_curvature_sum_squared_m_inv2",geometry.method_squared[2]);out.number("oriented_height_curvature_max_sphere_error_m_inv",geometry.method_max_error[2]);
            out.integer("tangent_height_curvature_samples",geometry.method_count[3]);out.number("tangent_height_curvature_sum_m_inv",geometry.method_sum[3]);out.number("tangent_height_curvature_sum_squared_m_inv2",geometry.method_squared[3]);out.number("tangent_height_curvature_max_sphere_error_m_inv",geometry.method_max_error[3]);
            out.integer("projected_hessian_curvature_samples",geometry.method_count[4]);out.number("projected_hessian_curvature_sum_m_inv",geometry.method_sum[4]);out.number("projected_hessian_curvature_sum_squared_m_inv2",geometry.method_squared[4]);out.number("projected_hessian_curvature_max_sphere_error_m_inv",geometry.method_max_error[4]);
            out.integer("interior_interface_cells",geometry.interior);out.number("interior_dimensionless_max_curvature",geometry.interior_max*c.spacing_m);
            out.text("curvature_moment_epoch","initial_unmodified_reconstruction");
            if(name=="balanced"){out.integer("manufactured_pressure_case_count",balanced.cases);out.boolean("positive_and_negative_jump_tested",balanced.cases==2);
                out.number("balanced_max_speed_m_s",balanced.max_speed);out.number("balanced_pressure_relative_error",balanced.pressure_error);}
            if(name=="impact"){out.number("first_drop_pool_contact_s",first_contact);out.integer("initial_drop_particles",moments.drop_count);out.integer("drop_particles_below_initial_pool",moments.drop_below);}
            out.boolean("advance_completed",error.empty());
        }
        if(!error.empty()){std::cerr<<error<<'\n';return 2;}
        return 0;
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 2;}
}
