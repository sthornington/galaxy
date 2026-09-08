// Included inside liquid.cu's implementation namespace after Grid/Params.
// A warp cooperatively filters one particle's candidate cells. Ballot-prefix
// compaction preserves the scalar traversal's cell and sorted-slot order;
// floating-point force accumulation remains in the existing consumer kernels.
template<class CachedGridType>
__global__ void cache_neighbors_warp(const Particle* a,CachedGridType grid,
        unsigned* ids,unsigned* rows,unsigned* counts,unsigned capacity,Params p) {
    constexpr unsigned MASK=0xffffffffu;
    const unsigned lane=threadIdx.x&31u;
    const unsigned row=(blockIdx.x*blockDim.x+threadIdx.x)/32u;
    // Launches use a multiple of 32 threads; the whole warp takes this exit.
    if(row>=p.nf)return;
    const unsigned i=grid.fluid_ids[row];
    if(lane==0)rows[i]=row;
    const V position=a[i].x;
    const int3 center=cell_of(position,p);
    unsigned count=0;
    for(int z=max(0,center.z-1);z<=min(p.gz-1,center.z+1);++z)
    for(int y=max(0,center.y-1);y<=min(p.gy-1,center.y+1);++y)
    for(int x=max(0,center.x-1);x<=min(p.gx-1,center.x+1);++x) {
        const unsigned cell=cell_key(make_int3(x,y,z),p);
        const unsigned last=grid.end[cell];
        for(unsigned slot=grid.begin[cell];slot<last;slot+=32) {
            unsigned j=0;
            bool keep=false;
            if(slot+lane<last) {
                j=grid.ids[slot+lane];
                const V delta=position-a[j].x;
                const float squared=dot(delta,delta);
                // Conservative union of the consumers' original support tests.
                // The consumers still apply their own exact radius cutoffs.
                keep=!(sqrtf(squared)>=p.range&&squared>=p.range*p.range);
            }
            const unsigned mask=__ballot_sync(MASK,keep);
            const unsigned accepted=__popc(mask);
            if(accepted>capacity-count) {
                // No truncation: the consumer switches to the original grid
                // walk and retains its ordinary occupancy/error checks.
                if(lane==0)counts[row]=~0u;
                return;
            }
            if(keep) {
                const unsigned prefix=__popc(mask&((1u<<lane)-1u));
                ids[size_t(count+prefix)*p.nf+row]=j;
            }
            count+=accepted;
        }
    }
    if(lane==0)counts[row]=count;
}
