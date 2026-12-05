// Symmetric aggregation V-cycle for the pressure preconditioner. Included inside flip.cu's
// anonymous namespace after the authoritative fine pressure kernels.
// No rediscretization: every coarse matrix is P^T A P on free pressure DOFs.
constexpr double MG_OMEGA=2.0/3.0;
// Two Chebyshev-Jacobi weights for normalized eigenvalues in [0.5, 2].
// Reverse their order after coarse correction so the cycle stays symmetric.
constexpr double MG_FIRST=1.0/(1.25+.75*.7071067811865475);
constexpr double MG_SECOND=1.0/(1.25-.75*.7071067811865475);
// Positive scaling strengthens piecewise-constant coarse corrections while
// preserving the positive coarse term in the symmetric preconditioner.
constexpr double MG_COARSE_WEIGHT=1.7;
constexpr unsigned MG_TILE_THRESHOLD=8192;
constexpr unsigned MG_COARSE_LIMIT=64,MG_COARSE_SWEEPS=64;
// With midpoint air boundaries these are integers. Each of fewer than 3*N
// grid faces contributes at most two to any aggregate diagonal.
static_assert(6ull*MAX_CELLS < (1ull<<24), "FP32 must represent every aggregate coefficient exactly");
#if defined(LAB_FLIP_OCCUPIED_SURFACE)
using MgCoefficient = float;
#else
using MgCoefficient = double;
#endif
struct MgLevel {
    int nx,ny,nz;unsigned nc;
    MgCoefficient *diagonal,*edge[3];
    double *inverse_diagonal,*rhs,*x,*temporary;
    unsigned* component;
    unsigned* tiles;
    uint16_t* stencil;
};
__host__ __device__ unsigned mg_index(int x,int y,int z,MgLevel l){return unsigned(x+l.nx*(y+l.ny*z));}
__host__ __device__ void mg_coords(unsigned i,MgLevel l,int& x,int& y,int& z){x=int(i%l.nx);i/=l.nx;y=int(i%l.ny);z=int(i/l.ny);}
__host__ __device__ unsigned mg_parent(unsigned i,MgLevel fine,MgLevel coarse){int x,y,z;mg_coords(i,fine,x,y,z);return mg_index(x/2,y/2,z/2,coarse);}
// The fine MAC operator has unit off-diagonals and an integer diagonal
// with midpoint air boundaries. Pack the six free neighbours and diagonal.
__device__ double mg_fine_product(unsigned i,unsigned row,const double* x,unsigned sy,unsigned sz){
    double value=double(row>>6)*x[i];
    if(row&1u)value-=x[i-1];
    if(row&2u)value-=x[i+1];
    if(row&4u)value-=x[i-sy];
    if(row&8u)value-=x[i+sy];
    if(row&16u)value-=x[i-sz];
    if(row&32u)value-=x[i+sz];
    return value;
}
__device__ double mg_product(unsigned i,MgLevel l,const double* x){
    if(l.stencil)return mg_fine_product(i,l.stencil[i],x,l.nx,l.nx*l.ny);
    if(l.diagonal[i]==0)return 0;
    int xx,yy,zz;mg_coords(i,l,xx,yy,zz);double value=l.diagonal[i]*x[i];
    if(xx+1<l.nx)value-=l.edge[0][i]*x[i+1];
    if(xx>0)value-=l.edge[0][i-1]*x[i-1];
    if(yy+1<l.ny)value-=l.edge[1][i]*x[i+l.nx];
    if(yy>0)value-=l.edge[1][i-l.nx]*x[i-l.nx];
    if(zz+1<l.nz)value-=l.edge[2][i]*x[i+l.nx*l.ny];
    if(zz>0)value-=l.edge[2][i-l.nx*l.ny]*x[i-l.nx*l.ny];
    return value;
}
__global__ void mg_fine_matrix(Params p,Fields f,MgLevel l){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    bool active=f.fluid[i]&&!pinned(i,f);l.diagonal[i]=active?f.diagonal[i]:0;
    l.inverse_diagonal[i]=active?1.0/f.diagonal[i]:0;
    // Retain physical component labels even at the eliminated gauge row, so
    // the first geometric aggregate cannot hide a second physical component.
    l.component[i]=f.fluid[i]?f.parent[i]:NONE;
    int x,y,z;cell_coords(i,p,x,y,z);
    int coordinate[3]={x,y,z},extent[3]={p.nx,p.ny,p.nz};unsigned stride[3]={1u,unsigned(p.nx),unsigned(p.nx*p.ny)};
    for(int d=0;d<3;d++){
        unsigned j=i+stride[d];bool adjacent=coordinate[d]+1<extent[d];
        l.edge[d][i]=active&&adjacent&&f.fluid[j]&&!pinned(j,f)?1:0;
    }
    if(l.stencil){
        unsigned row=unsigned(l.diagonal[i])<<6;
        if(active)for(int d=0;d<3;d++){
            if(coordinate[d]>0&&f.fluid[i-stride[d]]&&!pinned(i-stride[d],f))row|=1u<<(2*d);
            if(l.edge[d][i])row|=2u<<(2*d);
        }
        l.stencil[i]=row;
    }
}
__global__ void mg_aggregate_labels(MgLevel fine,MgLevel coarse){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=coarse.nc)return;
    int x,y,z;mg_coords(i,coarse,x,y,z);unsigned label=NONE;bool mixed=false,active=false;
    for(int dz=0;dz<2;dz++)for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++){
        int xx=2*x+dx,yy=2*y+dy,zz=2*z+dz;if(xx>=fine.nx||yy>=fine.ny||zz>=fine.nz)continue;
        unsigned j=mg_index(xx,yy,zz,fine),other=fine.component[j];active|=fine.diagonal[j]>0;
        if(other!=NONE){if(label==NONE)label=other;else mixed|=label!=other;}
    }
    // Omitted columns leave their rows on the next finer level, where they
    // still receive symmetric smoothing. Never replace the fine operator.
    coarse.component[i]=active&&!mixed?label:NONE;
}
__global__ void mg_aggregate_matrix(MgLevel fine,MgLevel coarse,unsigned* flags){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=coarse.nc)return;
    double diagonal=0,weight[3]={};
    if(coarse.component[i]!=NONE){
        int x,y,z;mg_coords(i,coarse,x,y,z);
        for(int dz=0;dz<2;dz++)for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++){
            int xx=2*x+dx,yy=2*y+dy,zz=2*z+dz;if(xx>=fine.nx||yy>=fine.ny||zz>=fine.nz)continue;
            unsigned j=mg_index(xx,yy,zz,fine);if(fine.diagonal[j]==0)continue;
            diagonal+=fine.diagonal[j];
            int coordinate[3]={xx,yy,zz},extent[3]={fine.nx,fine.ny,fine.nz};unsigned stride[3]={1u,unsigned(fine.nx),unsigned(fine.nx*fine.ny)};
            for(int d=0;d<3;d++)if(coordinate[d]+1<extent[d]){
                double edge=fine.edge[d][j];unsigned other=mg_parent(j+stride[d],fine,coarse);
                if(other==i)diagonal-=2*edge;
                else if(coarse.component[other]!=NONE)weight[d]+=edge;
                // Edges to omitted columns remain in the diagonal, exactly
                // as required by P^T A P with zero prolongation on those rows.
            }
        }
        if(!(diagonal>0)||!isfinite(diagonal))atomicOr(flags,LAB_FLIP_INVALID_STATE);
    }
    coarse.diagonal[i]=diagonal;coarse.inverse_diagonal[i]=diagonal>0?1.0/diagonal:0;for(int d=0;d<3;d++)coarse.edge[d][i]=weight[d];
}
// A tile may contain only air after a moving interface leaves it. Clear
// its old work vectors during setup, then skip it throughout this solve.
__global__ void mg_pack_tiles(MgLevel l){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    bool active=i<l.nc&&l.diagonal[i]>0;
    if(i<l.nc&&!active){l.x[i]=0;l.temporary[i]=0;}
    if(__syncthreads_or(active)&&threadIdx.x==0){
        unsigned slot=atomicAdd(l.tiles+gridDim.x,1u);
        l.tiles[slot]=blockIdx.x;
    }
}
__device__ unsigned mg_work_row(MgLevel l){
    unsigned tile=blockIdx.x;
    if(l.tiles){
        if(tile>=l.tiles[gridDim.x])return l.nc;
        tile=l.tiles[tile];
    }
    return tile*blockDim.x+threadIdx.x;
}
__device__ bool mg_skip(const Scalar* state){return state&&(state->converged||state->invalid);}
__global__ void mg_zero_smooth(MgLevel l,const Scalar* state){
    if(mg_skip(state))return;
    unsigned i=mg_work_row(l);if(i<l.nc)l.x[i]=l.diagonal[i]>0?MG_FIRST*l.rhs[i]*l.inverse_diagonal[i]:0;
}
__global__ void mg_smooth(MgLevel l,const double* x,double* output,const Scalar* state,double weight){
    if(mg_skip(state))return;
    unsigned i=mg_work_row(l);if(i<l.nc)output[i]=l.diagonal[i]>0?x[i]+weight*(l.rhs[i]-mg_product(i,l,x))*l.inverse_diagonal[i]:0;
}
__global__ void mg_restrict(MgLevel fine,MgLevel coarse,const Scalar* state){
    if(mg_skip(state))return;
    unsigned i=mg_work_row(coarse);if(i>=coarse.nc)return;double sum=0;
    if(coarse.diagonal[i]>0){
        int x,y,z;mg_coords(i,coarse,x,y,z);
        for(int dz=0;dz<2;dz++)for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++){
            int xx=2*x+dx,yy=2*y+dy,zz=2*z+dz;if(xx>=fine.nx||yy>=fine.ny||zz>=fine.nz)continue;
            unsigned j=mg_index(xx,yy,zz,fine);if(fine.diagonal[j]>0)sum+=fine.rhs[j]-mg_product(j,fine,fine.temporary);
        }
    }
    coarse.rhs[i]=sum; // R=P^T is a SUM, never an average by aggregate size.
}
__global__ void mg_prolong(MgLevel fine,MgLevel coarse,const Scalar* state){
    if(mg_skip(state))return;
    unsigned i=mg_work_row(fine);if(i>=fine.nc)return;
    unsigned parent=mg_parent(i,fine,coarse);
    fine.x[i]=fine.diagonal[i]>0?fine.temporary[i]+(coarse.diagonal[parent]>0?MG_COARSE_WEIGHT*coarse.x[parent]:0):0;
}
__global__ void mg_coarse_solve(MgLevel l,const Scalar* state){
    // The same immutable per-iteration Scalar is read by every thread. This
    // uniform exit is before every block barrier, including inactive lanes.
    if(mg_skip(state))return;
    // Fixed polynomial from zero, not tolerance-driven inner CG: ordinary
    // outer PCG requires a fixed linear SPD preconditioner for every RHS.
    __shared__ double diagonal[MG_COARSE_LIMIT],inverse_diagonal[MG_COARSE_LIMIT],edges[3][MG_COARSE_LIMIT],rhs[MG_COARSE_LIMIT],x[MG_COARSE_LIMIT],next[MG_COARSE_LIMIT];
    unsigned i=threadIdx.x;
    if(i<l.nc){diagonal[i]=l.diagonal[i];inverse_diagonal[i]=l.inverse_diagonal[i];rhs[i]=l.rhs[i];x[i]=0;for(int d=0;d<3;d++)edges[d][i]=l.edge[d][i];}
    __syncthreads();
    for(unsigned iteration=0;iteration<MG_COARSE_SWEEPS;iteration++){
        if(i<l.nc){
            int xx,yy,zz;mg_coords(i,l,xx,yy,zz);double value=diagonal[i]*x[i];
            if(xx+1<l.nx)value-=edges[0][i]*x[i+1];if(xx>0)value-=edges[0][i-1]*x[i-1];
            if(yy+1<l.ny)value-=edges[1][i]*x[i+l.nx];if(yy>0)value-=edges[1][i-l.nx]*x[i-l.nx];
            if(zz+1<l.nz)value-=edges[2][i]*x[i+l.nx*l.ny];if(zz>0)value-=edges[2][i-l.nx*l.ny]*x[i-l.nx*l.ny];
            next[i]=diagonal[i]>0?x[i]+MG_OMEGA*(rhs[i]-value)*inverse_diagonal[i]:0;
        }
        __syncthreads();if(i<l.nc)x[i]=next[i];__syncthreads();
    }
    if(i<l.nc)l.x[i]=x[i];
}
struct MgStorage {
    Buffer<MgCoefficient> diagonal,edges[3];
    Buffer<double> inverse_diagonal,rhs,x,temporary;
    Buffer<unsigned> component,tiles;
    Buffer<uint16_t> stencil;
};
struct MgHierarchy {
    std::vector<std::unique_ptr<MgStorage>> storage;std::vector<MgLevel> levels;
    cudaStream_t stream=nullptr;uint64_t bytes=0,builds=0;
    ~MgHierarchy(){if(stream)cudaStreamSynchronize(stream);}
    void initialize(Params p,Fields f,cudaStream_t owned_stream){
        stream=owned_stream;int nx=p.nx,ny=p.ny,nz=p.nz;
        // Fixed geometric extents and stable pointers permit graph reuse even
        // when occupied cells, components, gauges and coarse masks change.
        for(unsigned level=0;;level++){
            require(level<24,"FLIP multigrid level bound exceeded");unsigned nc=unsigned(uint64_t(nx)*ny*nz);
            unsigned tile_words=nc>=MG_TILE_THRESHOLD?(nc+BLOCK-1)/BLOCK+1:0;
            bool packed=false;
#if defined(LAB_FLIP_OCCUPIED_SURFACE)
            packed=level==0;
#endif
            const uint64_t row_bytes=4*sizeof(MgCoefficient)+sizeof(unsigned)+(level==0?2:4)*sizeof(double);
            const uint64_t next_bytes=bytes+uint64_t(nc)*(row_bytes+(packed?sizeof(uint16_t):0))+tile_words*sizeof(unsigned);
            require(next_bytes<=256ull*1024*1024,"FLIP multigrid memory exceeds256MiB");bytes=next_bytes;
            auto data=std::make_unique<MgStorage>();data->diagonal.alloc(nc);data->inverse_diagonal.alloc(nc);for(auto& edge:data->edges)edge.alloc(nc);data->temporary.alloc(nc);data->component.alloc(nc);
            if(tile_words)data->tiles.alloc(tile_words);
            if(packed)data->stencil.alloc(nc);
            if(level){data->rhs.alloc(nc);data->x.alloc(nc);}
            levels.push_back({nx,ny,nz,nc,data->diagonal.p,{data->edges[0].p,data->edges[1].p,data->edges[2].p},data->inverse_diagonal.p,level?data->rhs.p:f.residual,level?data->x.p:f.z,data->temporary.p,data->component.p,data->tiles.p,data->stencil.p});
            storage.push_back(std::move(data));if(nc<=MG_COARSE_LIMIT)break;nx=(nx+1)/2;ny=(ny+1)/2;nz=(nz+1)/2;
        }
    }
    void setup(Params p,Fields f){
        mg_fine_matrix<<<(p.nc+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(p,f,levels[0]);
        for(size_t k=1;k<levels.size();k++){
            unsigned blocks=(levels[k].nc+BLOCK-1)/BLOCK;
            mg_aggregate_labels<<<blocks,BLOCK,0,stream>>>(levels[k-1],levels[k]);
            mg_aggregate_matrix<<<blocks,BLOCK,0,stream>>>(levels[k-1],levels[k],f.flags);
        }
        for(auto l:levels)if(l.tiles){
            unsigned blocks=(l.nc+BLOCK-1)/BLOCK;
            check(cudaMemsetAsync(l.tiles+blocks,0,sizeof(unsigned),stream),"clear multigrid tile count");
            mg_pack_tiles<<<blocks,BLOCK,0,stream>>>(l);
        }
        builds++;
    }
    void cycle(size_t level=0,const Scalar* state=nullptr){
        MgLevel l=levels[level];unsigned blocks=(l.nc+BLOCK-1)/BLOCK;
        if(level+1==levels.size()){mg_coarse_solve<<<1,BLOCK,0,stream>>>(l,state);return;}
        mg_zero_smooth<<<blocks,BLOCK,0,stream>>>(l,state);
        mg_smooth<<<blocks,BLOCK,0,stream>>>(l,l.x,l.temporary,state,MG_SECOND);
        MgLevel coarse=levels[level+1];mg_restrict<<<(coarse.nc+BLOCK-1)/BLOCK,BLOCK,0,stream>>>(l,coarse,state);
        cycle(level+1,state);
        mg_prolong<<<blocks,BLOCK,0,stream>>>(l,coarse,state);
        mg_smooth<<<blocks,BLOCK,0,stream>>>(l,l.x,l.temporary,state,MG_SECOND);
        mg_smooth<<<blocks,BLOCK,0,stream>>>(l,l.temporary,l.x,state,MG_FIRST);
    }
};
// Exercise the stencil that feeds the Krylov iterations against the
// independently assembled FP64 fine operator in the native algebra probe.
__global__ void mg_probe_product(MgLevel level,const double* x,double* product){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<level.nc)product[i]=mg_product(i,level,x);
}
struct MgProbeMetrics {
    double galerkin_error=0,fine_operator_error=0,symmetry_error=0,linearity_error=0,min_rayleigh=INFINITY;
    uint64_t free_rows=0,omitted_rows=0;bool repeat_bytes_equal=false;
};
MgProbeMetrics mg_probe(MgHierarchy& hierarchy,Params p,Fields f){
    struct HostLevel {MgLevel level;std::vector<double> diagonal,edge[3];std::vector<unsigned> component;};
    std::vector<HostLevel> host;host.reserve(hierarchy.levels.size());
    auto read=[&](auto* source,unsigned n){using Value=std::remove_pointer_t<decltype(source)>;std::vector<Value> out(n);check(cudaMemcpyAsync(out.data(),source,n*sizeof(Value),cudaMemcpyDeviceToHost,hierarchy.stream),"read multigrid probe");check(cudaStreamSynchronize(hierarchy.stream),"synchronize multigrid probe");return std::vector<double>(out.begin(),out.end());};
    for(auto level:hierarchy.levels){
        HostLevel h;h.level=level;h.diagonal=read(level.diagonal,level.nc);for(int d=0;d<3;d++)h.edge[d]=read(level.edge[d],level.nc);
        h.component.resize(level.nc);check(cudaMemcpyAsync(h.component.data(),level.component,level.nc*sizeof(unsigned),cudaMemcpyDeviceToHost,hierarchy.stream),"read multigrid components");check(cudaStreamSynchronize(hierarchy.stream),"synchronize multigrid components");host.push_back(std::move(h));
    }
    auto product=[](const HostLevel& h,unsigned i,const std::vector<double>& x){
        int xx,yy,zz;mg_coords(i,h.level,xx,yy,zz);double value=h.diagonal[i]*x[i];
        int coordinate[3]={xx,yy,zz},extent[3]={h.level.nx,h.level.ny,h.level.nz};unsigned stride[3]={1u,unsigned(h.level.nx),unsigned(h.level.nx*h.level.ny)};
        for(int d=0;d<3;d++){if(coordinate[d]+1<extent[d])value-=h.edge[d][i]*x[i+stride[d]];if(coordinate[d]>0)value-=h.edge[d][i-stride[d]]*x[i-stride[d]];}
        return value;
    };
    MgProbeMetrics result;
    for(size_t level=1;level<host.size();level++){
        const auto& fine=host[level-1];const auto& coarse=host[level];std::vector<double> expected(coarse.level.nc),edge[3];for(auto& e:edge)e.resize(coarse.level.nc);
        for(unsigned i=0;i<fine.level.nc;i++)if(fine.diagonal[i]>0){
            unsigned parent=mg_parent(i,fine.level,coarse.level);if(coarse.diagonal[parent]==0){if(level==1)result.omitted_rows++;continue;}
            require(fine.component[i]==coarse.component[parent],"multigrid aggregate mixes components");expected[parent]+=fine.diagonal[i];
            int x,y,z;mg_coords(i,fine.level,x,y,z);int coordinate[3]={x,y,z},extent[3]={fine.level.nx,fine.level.ny,fine.level.nz};unsigned stride[3]={1u,unsigned(fine.level.nx),unsigned(fine.level.nx*fine.level.ny)};
            for(int d=0;d<3;d++)if(coordinate[d]+1<extent[d]){
                unsigned other=mg_parent(i+stride[d],fine.level,coarse.level);double weight=fine.edge[d][i];
                if(other==parent)expected[parent]-=2*weight;else if(coarse.diagonal[other]>0)edge[d][parent]+=weight;
            }
        }
        for(unsigned i=0;i<coarse.level.nc;i++){
            result.galerkin_error=std::max(result.galerkin_error,std::abs(expected[i]-coarse.diagonal[i])/std::max(1.0,std::abs(expected[i])));
            for(int d=0;d<3;d++)result.galerkin_error=std::max(result.galerkin_error,std::abs(edge[d][i]-coarse.edge[d][i])/std::max(1.0,std::abs(edge[d][i])));
        }
    }
    std::vector<double> a(p.nc),b(p.nc),combination(p.nc);
    for(unsigned i=0;i<p.nc;i++)if(host[0].diagonal[i]>0){result.free_rows++;a[i]=std::sin(.17*i)+.3*std::cos(.11*i);b[i]=std::cos(.23*i)-.2*std::sin(.071*i);combination[i]=a[i]+.37*b[i];}
    require(result.free_rows>0,"multigrid probe has no free pressure rows");
    check(cudaMemcpyAsync(f.search,a.data(),p.nc*sizeof(double),cudaMemcpyHostToDevice,hierarchy.stream),"upload fine multigrid operator probe");
    apply_matrix<<<(p.nc+BLOCK-1)/BLOCK,BLOCK,0,hierarchy.stream>>>(p,f,f.search,f.product);auto actual=read(f.product,p.nc);
    for(unsigned i=0;i<p.nc;i++){double expected=product(host[0],i,a);result.fine_operator_error=std::max(result.fine_operator_error,std::abs(expected-actual[i])/std::max(1.0,std::abs(expected)));}
    mg_probe_product<<<(p.nc+BLOCK-1)/BLOCK,BLOCK,0,hierarchy.stream>>>(hierarchy.levels[0],f.search,f.product);
    auto packed_product=read(f.product,p.nc);
    for(unsigned i=0;i<p.nc;i++){
        double error=std::abs(packed_product[i]-actual[i])/std::max(1.0,std::abs(actual[i]));
        result.fine_operator_error=std::max(result.fine_operator_error,error);
    }
    auto apply=[&](const std::vector<double>& rhs){check(cudaMemcpyAsync(f.residual,rhs.data(),p.nc*sizeof(double),cudaMemcpyHostToDevice,hierarchy.stream),"upload multigrid RHS probe");hierarchy.cycle();return read(f.z,p.nc);};
    auto ma=apply(a),mb=apply(b),mc=apply(combination),repeat=apply(a);
    result.repeat_bytes_equal=std::memcmp(ma.data(),repeat.data(),p.nc*sizeof(double))==0;
    double amb=0,bma=0,symmetry_scale=0,qa=0,qb=0,na=0,nb=0,linear_error=0,linear_norm=0;
    for(unsigned i=0;i<p.nc;i++){
        require(std::isfinite(ma[i])&&std::isfinite(mb[i])&&std::isfinite(mc[i]),"multigrid probe produced nonfinite correction");
        if(host[0].diagonal[i]==0)require(ma[i]==0&&mb[i]==0&&mc[i]==0,"multigrid changed inactive or gauge row");
        amb+=a[i]*mb[i];bma+=b[i]*ma[i];symmetry_scale+=std::abs(a[i]*mb[i])+std::abs(b[i]*ma[i]);
        qa+=a[i]*ma[i];qb+=b[i]*mb[i];na+=a[i]*a[i];nb+=b[i]*b[i];
        double expected=ma[i]+.37*mb[i];linear_error+=(mc[i]-expected)*(mc[i]-expected);linear_norm+=expected*expected;
    }
    result.symmetry_error=std::abs(amb-bma)/std::max(symmetry_scale,1e-30);result.linearity_error=std::sqrt(linear_error/std::max(linear_norm,1e-30));result.min_rayleigh=std::min(qa/na,qb/nb);
    require(result.galerkin_error<5e-12&&result.fine_operator_error<5e-12,"multigrid Galerkin/fine operator probe failed");
    require(result.symmetry_error<5e-11&&result.linearity_error<5e-11&&result.min_rayleigh>0&&result.repeat_bytes_equal,"multigrid fixed SPD preconditioner probe failed");
    return result;
}
