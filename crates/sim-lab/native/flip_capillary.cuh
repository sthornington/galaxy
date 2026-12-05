// This implementation is included inside flip.cu's anonymous namespace.
// Persistent level-set geometry: C=.5-phi/h is an UNCLAMPED coordinate of
// the current advected interface, never reconstructed from marker scatter.
// Curvature uses a matched centered gradient and Cartesian projected Hessian
// at its oriented zero crossing. Historical normal/height helpers remain for
// independent comparisons, but are not production fallbacks.
// No reconstruction knows a drop radius/center or rescales physical sigma.
// The sharp pressure boundary uses sigma*kappa in BOTH RHS and face correction.
// See https://basilisk.fr/src/tension.h for the explicit capillary-wave bound.
struct CapillaryFields {
    float* concentration;V* normal;float* curvature;double* area;
    unsigned char* method; // 0=not interface, 2/3/4=historical, 5=Cartesian projected Hessian
    float* band_curvature;unsigned char* band_valid;
    unsigned* crossing_failures; // missing crossing, unreliable derivatives, bad normal
    double* volume;
    unsigned char* estimator_disagreement=nullptr;
};
struct CapillaryStats {
    double area,max_curvature,volume;
    unsigned long long interfaces,fallback,tangent,projected,disagreement;
    unsigned invalid;
};
struct AddCapillaryStats {
    __device__ CapillaryStats operator()(CapillaryStats a,CapillaryStats b)const{
        return {a.area+b.area,fmax(a.max_curvature,b.max_curvature),a.volume+b.volume,a.interfaces+b.interfaces,
            a.fallback+b.fallback,a.tangent+b.tangent,a.projected+b.projected,a.disagreement+b.disagreement,a.invalid|b.invalid};
    }
};
__global__ void capillary_from_phi(Params p,Fields f,CapillaryFields c,const float* phi){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    if(!isfinite(phi[i]))atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);
    c.concentration[i]=.5f-phi[i]/p.h;
}
__device__ int capillary_reflect(int i,int n){
    // Cell-centered even extension: zero normal color derivative, hence a
    // prescribed 90-degree contact angle. The largest current stencil is +/-5.
    while(i<0||i>=n){if(i<0)i=-i-1;if(i>=n)i=2*n-i-1;}return i;
}
__device__ float capillary_color(int x,int y,int z,Params p,Fields f){
    x=capillary_reflect(x,p.nx);y=capillary_reflect(y,p.ny);z=capillary_reflect(z,p.nz);
    // Only geometric reconstruction is bounded; deposited mass diagnostics
    // still use the original, unclamped, normalized-conservative scatter.
    return fminf(1,fmaxf(0,f.fraction[cell(x,y,z,p)]));
}
__device__ float capillary_smooth_color(int x,int y,int z,Params p,CapillaryFields c){
    return c.concentration[cell(capillary_reflect(x,p.nx),capillary_reflect(y,p.ny),capillary_reflect(z,p.nz),p)];
}
__device__ V capillary_normal_at(int x,int y,int z,Params p,CapillaryFields c){
    int reflected[3]={capillary_reflect(x,p.nx),capillary_reflect(y,p.ny),capillary_reflect(z,p.nz)};
    V n=c.normal[cell(reflected[0],reflected[1],reflected[2],p)];
    // A vector normal is odd in its wall-normal component under the scalar's
    // even reflection, including corners where multiple components reverse.
    if(x<0||x>=p.nx)n.x=-n.x;if(y<0||y>=p.ny)n.y=-n.y;if(z<0||z>=p.nz)n.z=-n.z;return n;
}
__global__ void capillary_smooth(Params p,Fields f,CapillaryFields c){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    // A common separable five-tap binomial reconstruction, B=[1,4,6,4,1]/16,
    // precedes the unchanged normalized gradient and normal divergence. This
    // geometric diagnostic changes neither physical sigma nor the area/volume
    // inventory and has nonnegative Fourier multiplier cos^4(k/2) per axis.
    const int weight[5]={1,4,6,4,1};float value=0;
    for(int dz=-2;dz<=2;dz++)for(int dy=-2;dy<=2;dy++)for(int dx=-2;dx<=2;dx++)
        value+=float(weight[dx+2]*weight[dy+2]*weight[dz+2])*capillary_color(x+dx,y+dy,z+dz,p,f);
    c.concentration[i]=value/4096;
}
__global__ void capillary_normals(Params p,CapillaryFields c){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    V gradient{capillary_smooth_color(x+1,y,z,p,c)-capillary_smooth_color(x-1,y,z,p,c),
        capillary_smooth_color(x,y+1,z,p,c)-capillary_smooth_color(x,y-1,z,p,c),
        capillary_smooth_color(x,y,z+1,p,c)-capillary_smooth_color(x,y,z-1,p,c)};
    float length=sqrtf(dot(gradient,gradient));c.normal[i]=length>1e-12f?gradient*(-1/length):V{};
}
__device__ int capillary_column(int x,int y,int z,int axis,Params p,Fields f,double& height){
    int center[3]={x,y,z};double first=0,last=0;unsigned crossings=0;bool previous=false;height=0;
    for(int k=-5;k<=5;k++){
        int q[3]={x,y,z};q[axis]=center[axis]+k;double value=capillary_color(q[0],q[1],q[2],p,f);
        if(k==-5)first=value;else crossings+=(value>=.5)!=previous;
        previous=value>=.5;if(k==5)last=value;height+=value;
    }
    // Reject unresolved or multiple interfaces, including pool/drop columns
    // spanning an intervening air gap. A longer bounded column accommodates
    // the wider transverse stencil without inventing endpoint contributions.
    if(crossings!=1)return 0;return first>=.999&&last<=.001?1:first<=.001&&last>=.999?-1:0;
}
__device__ bool capillary_height(int x,int y,int z,int axis,Params p,Fields f,double& result){
    int center[3]={x,y,z},u=(axis+1)%3,v=(axis+2)%3;double center_height=0;
    int orientation=capillary_column(x,y,z,axis,p,f,center_height);if(!orientation)return false;
    double heights[5][5];
    for(int a=-2;a<=2;a++)for(int b=-2;b<=2;b++){
        int q[3]={center[0],center[1],center[2]};q[u]+=a;q[v]+=b;
        if(capillary_column(q[0],q[1],q[2],axis,p,f,heights[a+2][b+2])!=orientation)return false;
        // Constant subtraction reduces cancellation without changing any
        // derivative. Invalid heights are NOT filled or renormalized.
        heights[a+2][b+2]-=center_height;
    }
    // The SAME scalar smoothing is applied before every derivative, including
    // the mixed derivative. A 5-point polynomial second derivative instead
    // has positive high-frequency eigenvalues and is not used here.
    double smooth[3][3];
    for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++){
        double sum=0;for(int da=-1;da<=1;da++)for(int db=-1;db<=1;db++)
            sum+=double((da==0?2:1)*(db==0?2:1))*heights[a+da+2][b+db+2];
        smooth[a+1][b+1]=sum/16;
    }
    double hx=(smooth[2][1]-smooth[0][1])*.5,hy=(smooth[1][2]-smooth[1][0])*.5;
    double hxx=smooth[2][1]+smooth[0][1]-2*smooth[1][1],hyy=smooth[1][2]+smooth[1][0]-2*smooth[1][1];
    double hxy=(smooth[2][2]+smooth[0][0]-smooth[2][0]-smooth[0][2])*.25;
    // H is LIQUID column volume, not signed geometric height: the leading
    // minus sign therefore gives positive outward curvature on either pole.
    result=-(hxx*(1+hy*hy)+hyy*(1+hx*hx)-2*hxy*hx*hy)/(pow(1+hx*hx+hy*hy,1.5)*p.h);
    return isfinite(result);
}
struct CapillaryPoint {double x,y,z;};
__device__ double capillary_color_at(CapillaryPoint point,Params p,CapillaryFields c){
    double q[3]={point.x/p.h-.5,point.y/p.h-.5,point.z/p.h-.5};int base[3]={int(floor(q[0])),int(floor(q[1])),int(floor(q[2]))};
    double t[3]={q[0]-base[0],q[1]-base[1],q[2]-base[2]},value=0;
    for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++)
        value+=(dx?t[0]:1-t[0])*(dy?t[1]:1-t[1])*(dz?t[2]:1-t[2])*capillary_smooth_color(base[0]+dx,base[1]+dy,base[2]+dz,p,c);
    return value;
}
__device__ bool capillary_band_at(CapillaryPoint point,V expected_normal,Params p,CapillaryFields c,double& curvature){
    double q[3]={point.x/p.h-.5,point.y/p.h-.5,point.z/p.h-.5};int base[3]={int(floor(q[0])),int(floor(q[1])),int(floor(q[2]))};
    double t[3]={q[0]-base[0],q[1]-base[1],q[2]-base[2]},normal[3]{};curvature=0;
    for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++){
        double weight=(dx?t[0]:1-t[0])*(dy?t[1]:1-t[1])*(dz?t[2]:1-t[2]);if(weight==0)continue;
        int x=base[0]+dx,y=base[1]+dy,z=base[2]+dz;
        unsigned i=cell(capillary_reflect(x,p.nx),capillary_reflect(y,p.ny),capillary_reflect(z,p.nz),p);
        // Do not renormalize away missing corners or blend zero-filled bulk
        // curvature. Normal parity differs from the even scalar curvature.
        if(!c.band_valid[i])return false;V n=capillary_normal_at(x,y,z,p,c);
        if(dot(n,expected_normal)<=.5f)return false;
        curvature+=weight*c.band_curvature[i];normal[0]+=weight*n.x;normal[1]+=weight*n.y;normal[2]+=weight*n.z;
    }
    double facing=normal[0]*expected_normal.x+normal[1]*expected_normal.y+normal[2]*expected_normal.z;
    return isfinite(curvature)&&facing>.5;
}
__global__ void capillary_curvature_band(Params p,CapillaryFields c){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    c.band_curvature[i]=0;c.band_valid[i]=0;if(dot(c.normal[i],c.normal[i])<.5f)return;
    V xp=capillary_normal_at(x+1,y,z,p,c),xm=capillary_normal_at(x-1,y,z,p,c),yp=capillary_normal_at(x,y+1,z,p,c),ym=capillary_normal_at(x,y-1,z,p,c),zp=capillary_normal_at(x,y,z+1,p,c),zm=capillary_normal_at(x,y,z-1,p,c);
    if(dot(xp,xp)<.5f||dot(xm,xm)<.5f||dot(yp,yp)<.5f||dot(ym,ym)<.5f||dot(zp,zp)<.5f||dot(zm,zm)<.5f)return;
    // A central difference spanning opposing interfaces is not a curvature
    // stencil: a thin planar sheet would otherwise acquire spurious 1/h.
    V n=c.normal[i];if(dot(xp,n)<=.5f||dot(xm,n)<=.5f||dot(yp,n)<=.5f||dot(ym,n)<=.5f||dot(zp,n)<=.5f||dot(zm,n)<=.5f)return;
    double curvature=(double(xp.x)-xm.x+double(yp.y)-ym.y+double(zp.z)-zm.z)/(2*p.h);
    if(!isfinite(curvature))return;c.band_curvature[i]=float(curvature);c.band_valid[i]=1;
}
__device__ bool capillary_color_gradient(CapillaryPoint,Params,CapillaryFields,CapillaryPoint&,double*);
__device__ bool capillary_patch_gradient(CapillaryPoint,CapillaryPoint,Params,CapillaryFields,CapillaryPoint&,double*);
__device__ double capillary_cubic_value(const double* a,double t){return ((a[3]*t+a[2])*t+a[1])*t+a[0];}
__device__ void capillary_stationary_insert(double t,double length,double* cuts,int& count){
    if(!isfinite(t)||t<=0||t>=length)return;
    for(int k=0;k<count;k++)if(t==cuts[k])return;cuts[count++]=t;
}
__device__ bool capillary_transverse_root(CapillaryPoint root,CapillaryPoint outward,Params p,CapillaryFields c){
    // At exact knots an averaged normal cannot certify a phase crossing:
    // both entering/exiting traces must be correctly oriented. A cusp touch
    // may have a nonzero average gradient but must still be rejected.
    for(int sign=-1;sign<=1;sign+=2){
        CapillaryPoint side{sign*outward.x,sign*outward.y,sign*outward.z},gradient{};double scale=0;
        if(!capillary_patch_gradient(root,side,p,c,gradient,&scale))return false;
        double norm2=gradient.x*gradient.x+gradient.y*gradient.y+gradient.z*gradient.z;
        double derivative=-(gradient.x*outward.x+gradient.y*outward.y+gradient.z*outward.z);
        if(!isfinite(norm2)||norm2<=1e-16||derivative<=0x1p-12*scale)return false;
    }
    return true;
}
__device__ bool capillary_ray_first_root(CapillaryPoint origin,CapillaryPoint ray,Params p,CapillaryFields c,CapillaryPoint& root,double& distance_h){
    double ray_norm=sqrt(ray.x*ray.x+ray.y*ray.y+ray.z*ray.z);
    if(!isfinite(ray_norm)||ray_norm==0)return false;ray={ray.x/ray_norm,ray.y/ray_norm,ray.z/ray_norm};
    double value=capillary_color_at(origin,p,c)-.5;if(!isfinite(value))return false;
    double phase=value>=0?1:-1;CapillaryPoint outward{phase*ray.x,phase*ray.y,phase*ray.z};
    if(value==0){root=origin;distance_h=0;return capillary_transverse_root(root,outward,p,c);}
    double q[3]={origin.x/p.h-.5,origin.y/p.h-.5,origin.z/p.h-.5},direction[3]={ray.x,ray.y,ray.z};
    int dimensions[3]={p.nx,p.ny,p.nz},base[3];double next[3],delta[3],limit=3;
    for(int d=0;d<3;d++){
        if(!isfinite(q[d])||q[d]<-.5||q[d]>dimensions[d]-.5)return false;
        // Candidate roots must lie in the tank; mirrored scalar ghosts are
        // still used by derivative stencils, not as extra physical surfaces.
        if(direction[d]>0)limit=fmin(limit,(dimensions[d]-.5-q[d])/direction[d]);
        if(direction[d]<0)limit=fmin(limit,(-.5-q[d])/direction[d]);
        base[d]=int(floor(q[d]));if(direction[d]<0&&q[d]==base[d])base[d]--;
        if(direction[d]==0){next[d]=delta[d]=1e30;}
        else{next[d]=((direction[d]>0?base[d]+1:base[d])-q[d])/direction[d];delta[d]=1/fabs(direction[d]);}
    }
    if(!(limit>0))return false;double start=0;
    // A unit ray of length3 crosses at most about7 cells;32 also covers
    // roundoff-separated coincident plane crossings without an unbounded loop.
    #pragma unroll 1
    for(int interval=0;interval<32&&start<limit;interval++){
        double end=fmin(limit,fmin(next[0],fmin(next[1],next[2])));
        if(end<start||!isfinite(end))return false;
        double length=end-start;
        if(length>0){
            double fraction[3]={q[0]+start*direction[0]-base[0],q[1]+start*direction[1]-base[1],q[2]+start*direction[2]-base[2]},a[4]{};
            for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++){
                double color=capillary_smooth_color(base[0]+dx,base[1]+dy,base[2]+dz,p,c);if(!isfinite(color))return false;
                double x0=dx?fraction[0]:1-fraction[0],x1=dx?direction[0]:-direction[0];
                double y0=dy?fraction[1]:1-fraction[1],y1=dy?direction[1]:-direction[1];
                double z0=dz?fraction[2]:1-fraction[2],z1=dz?direction[2]:-direction[2];
                double xy0=x0*y0,xy1=x1*y0+x0*y1,xy2=x1*y1;
                a[0]+=color*xy0*z0;a[1]+=color*(xy1*z0+xy0*z1);
                a[2]+=color*(xy2*z0+xy1*z1);a[3]+=color*xy2*z1;
            }
            a[0]-=.5;for(double coefficient:a)if(!isfinite(coefficient))return false;
            // Exact trilinear restriction is cubic. Its stationary points
            // partition the cell interval into monotone pieces, so paired
            // crossings shorter than the old quarter-cell sample cannot hide.
            double cuts[4]={0,length,0,0};int count=2;
            double A=3*a[3],B=2*a[2],C=a[1];
            if(A==0){if(B!=0)capillary_stationary_insert(-C/B,length,cuts,count);}
            else{
                double discriminant=B*B-4*A*C;
                if(discriminant>=0&&isfinite(discriminant)){
                    double stable=-.5*(B+copysign(sqrt(discriminant),B));
                    if(stable==0)capillary_stationary_insert(-B/(2*A),length,cuts,count);
                    else{capillary_stationary_insert(stable/A,length,cuts,count);capillary_stationary_insert(C/stable,length,cuts,count);}
                }
            }
            for(int i=0;i<count-1;i++)for(int j=i+1;j<count;j++)if(cuts[j]<cuts[i]){double t=cuts[i];cuts[i]=cuts[j];cuts[j]=t;}
            for(int piece=0;piece<count-1;piece++){
                double lo=cuts[piece],hi=cuts[piece+1],left=capillary_cubic_value(a,lo),right=capillary_cubic_value(a,hi);
                if(!isfinite(left)||!isfinite(right))return false;
                if(!(phase*left>=0&&phase*right<=0)||left==right)continue;
                if(left==0)hi=lo;else if(right==0)lo=hi;
                else{
                    #pragma unroll 1
                    for(int iteration=0;iteration<24;iteration++){
                        double middle=.5*(lo+hi),current=capillary_cubic_value(a,middle);
                        if(phase*current>0)lo=middle;else hi=middle;
                    }
                }
                double t=.5*(lo+hi),oriented_derivative=-phase*((3*a[3]*t+2*a[2])*t+a[1]);
                if(!(oriented_derivative>0))continue; // tangent touches are not transverse crossings
                distance_h=start+t;root={origin.x+p.h*distance_h*ray.x,origin.y+p.h*distance_h*ray.y,origin.z+p.h*distance_h*ray.z};
                // Do not skip an ill-conditioned first crossing in order to
                // return a more convenient later surface on the same ray.
                return capillary_transverse_root(root,outward,p,c);
            }
        }
        if(end==limit)break;
        for(int d=0;d<3;d++)if(next[d]<=end){base[d]+=direction[d]>0?1:-1;next[d]+=delta[d];}
        start=end;
    }
    return false;
}
__device__ bool capillary_grid_edge_root(int x,int y,int z,Params p,CapillaryFields c,
        CapillaryPoint& crossing,V& chosen,double& best_distance_h){
    // A lattice-node query has no nonincident edge within1h. Incident edges
    // are already covered by the six exact axial ray searches. Otherwise
    // enumerate the complete local edge inventory, not another direction set.
    if(best_distance_h<1)return false;
    int dimensions[3]={p.nx,p.ny,p.nz};bool improved=false;
    // Fixed order: axis x/y/z, increasing axial start, then cyclic transverse
    // offsets. Closed-radius boundary vertices also occur on inward edges.
    #pragma unroll 1
    for(int axis=0;axis<3;axis++){
        int u=(axis+1)%3,v=(axis+2)%3;
        #pragma unroll 1
        for(int a=-3;a<3;a++){
            int nearest=a>0?a:(a+1<0?a+1:0);
            #pragma unroll 1
            for(int b=-3;b<=3;b++){
                #pragma unroll 1
                for(int d=-3;d<=3;d++){
                    double lower=double(nearest*nearest+b*b+d*d);
                    if(lower>9||lower>best_distance_h*best_distance_h)continue;
                    int q[3]={x,y,z};q[axis]+=a;q[u]+=b;q[v]+=d;
                    if(q[u]<0||q[u]>=dimensions[u]||q[v]<0||q[v]>=dimensions[v])continue;
                    if(q[axis]+1<-.5||q[axis]>dimensions[axis]-.5)continue;
                    double left=capillary_smooth_color(q[0],q[1],q[2],p,c)-.5;
                    q[axis]++;double right=capillary_smooth_color(q[0],q[1],q[2],p,c)-.5;q[axis]--;
                    if(!isfinite(left)||!isfinite(right)||left==right||
                       (left>0&&right>0)||(left<0&&right<0))continue;
                    double alpha=-left/(right-left),axial=a+alpha;
                    double distance2=axial*axial+b*b+d*d;
                    if(distance2>9)continue;double distance=sqrt(distance2);
                    if(!(distance<best_distance_h))continue;
                    double coordinate=q[axis]+alpha;
                    if(coordinate<-.5||coordinate>dimensions[axis]-.5)continue;
                    double point[3]={(q[0]+.5)*p.h,(q[1]+.5)*p.h,(q[2]+.5)*p.h};
                    point[axis]+=alpha*p.h;CapillaryPoint root{point[0],point[1],point[2]},outward{};
                    double sign=right<left?1:-1;
                    if(axis==0)outward.x=sign;else if(axis==1)outward.y=sign;else outward.z=sign;
                    // Root geometry is ranked BEFORE the PH estimator. Never
                    // choose a farther interface because its curvature passes.
                    if(!capillary_transverse_root(root,outward,p,c))continue;
                    crossing=root;chosen={float(outward.x),float(outward.y),float(outward.z)};
                    best_distance_h=distance;improved=true;
                }
            }
        }
    }
    return improved;
}
__device__ bool capillary_surface_root(int x,int y,int z,Params p,CapillaryFields c,CapillaryPoint& crossing,unsigned& failure_kind,V* selected_outward_ray=nullptr){
    CapillaryPoint origin{(x+.5)*p.h,(y+.5)*p.h,(z+.5)*p.h};double value=capillary_color_at(origin,p,c)-.5;failure_kind=0;
    if(!isfinite(value))return false;double phase=value>=0?1:-1,best=1e30;bool found=false;V chosen{};
    V normal=c.normal[cell(x,y,z,p)];double norm=sqrt(double(normal.x)*normal.x+double(normal.y)*normal.y+double(normal.z)*normal.z);
    // Nearest of a finite candidate set, NOT the exact closest surface point.
    // Original normal ray wins exact ties, followed by-x,+x,-y,+y,-z,+z.
    #pragma unroll 1
    for(int candidate=0;candidate<7;candidate++){
        CapillaryPoint ray{};
        if(candidate==0){if(!isfinite(norm)||norm==0)continue;ray={phase*normal.x/norm,phase*normal.y/norm,phase*normal.z/norm};}
        else{int axis=(candidate-1)/2;double sign=candidate%2?-1:1;if(axis==0)ray.x=sign;else if(axis==1)ray.y=sign;else ray.z=sign;}
        CapillaryPoint root{};double distance=0;
        if(capillary_ray_first_root(origin,ray,p,c,root,distance)&&distance<best){
            best=distance;crossing=root;chosen={float(phase*ray.x),float(phase*ray.y),float(phase*ray.z)};found=true;
        }
    }
    // If the query itself is a zero plateau/cusp and no incident ray is
    // transverse there, a more distant edge cannot repair that undefined root.
    if(value!=0&&capillary_grid_edge_root(x,y,z,p,c,crossing,chosen,best))found=true;
    if(!found)return false;if(selected_outward_ray)*selected_outward_ray=chosen;failure_kind=1;return true;
}
__device__ bool capillary_surface_curvature(int x,int y,int z,Params p,CapillaryFields c,double& curvature,unsigned& failure_kind,CapillaryPoint* surface_point=nullptr){
    CapillaryPoint crossing{};if(!capillary_surface_root(x,y,z,p,c,crossing,failure_kind))return false;
    if(surface_point)*surface_point=crossing;
    return capillary_band_at(crossing,c.normal[cell(x,y,z,p)],p,c,curvature);
}
__device__ CapillaryPoint capillary_offset(CapillaryPoint q,int axis,double distance){
    if(axis==0)q.x+=distance;else if(axis==1)q.y+=distance;else q.z+=distance;return q;
}
__device__ bool capillary_oriented_column(CapillaryPoint origin,int axis,int orientation,V expected,
        Params p,CapillaryFields c,double& height){
    double value=capillary_color_at(origin,p,c)-.5;if(!isfinite(value))return false;
    double lo=0,hi=0;bool found=value==0;
    if(!found){
        double direction=value>0?orientation:-orientation,previous=value;
        for(int k=1;k<=16;k++){
            hi=direction*k*.25*p.h;double next=capillary_color_at(capillary_offset(origin,axis,hi),p,c)-.5;
            if(!isfinite(next)||orientation*direction*(next-previous)>1e-6)return false;
            if((value>0&&next<=0)||(value<0&&next>=0)){found=true;break;}
            lo=hi;previous=next;
        }
        if(!found)return false;
        for(int k=0;k<24;k++){
            double middle=.5*(lo+hi),next=capillary_color_at(capillary_offset(origin,axis,middle),p,c)-.5;
            if(!isfinite(next))return false;
            if((value>0&&next>0)||(value<0&&next<0))lo=middle;else hi=middle;
        }
    }
    height=.5*(lo+hi)/p.h;CapillaryPoint root=capillary_offset(origin,axis,.5*(lo+hi));
    // Check the orientation AT the interface, not in an air medial layer.
    // Small symmetric samples differentiate its trilinear scalar patch.
    double gradient[3],norm2=0;
    for(int d=0;d<3;d++){
        gradient[d]=capillary_color_at(capillary_offset(root,d,-.0625*p.h),p,c)-capillary_color_at(capillary_offset(root,d,.0625*p.h),p,c);
        norm2+=gradient[d]*gradient[d];
    }
    double facing=gradient[0]*expected.x+gradient[1]*expected.y+gradient[2]*expected.z;
    return isfinite(height)&&isfinite(norm2)&&norm2>1e-16&&orientation*gradient[axis]>0&&facing>.5*sqrt(norm2);
}
__device__ bool capillary_oriented_height_axis(CapillaryPoint origin,V normal,int axis,Params p,CapillaryFields c,double& curvature){
    if(component(normal,axis)==0)return false;
    int u=(axis+1)%3,v=(axis+2)%3,orientation=component(normal,axis)>0?1:-1;
    double height[3][3];
    for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++){
        CapillaryPoint column=capillary_offset(capillary_offset(origin,u,a*p.h),v,b*p.h);
        if(!capillary_oriented_column(column,axis,orientation,normal,p,c,height[a+1][b+1]))return false;
    }
    double hx=(height[2][1]-height[0][1])*.5,hy=(height[1][2]-height[1][0])*.5;
    double hxx=height[2][1]+height[0][1]-2*height[1][1],hyy=height[1][2]+height[1][0]-2*height[1][1];
    double hxy=(height[2][2]+height[0][0]-height[2][0]-height[0][2])*.25;
    // Central derivatives of the SAME scalar graph. The flat-chart symbol is
    // restoring at every nonzero grid mode, unlike a broad polynomial fit.
    curvature=-orientation*((1+hy*hy)*hxx+(1+hx*hx)*hyy-2*hx*hy*hxy)/(pow(1+hx*hx+hy*hy,1.5)*p.h);
    V graph=axis_vector(axis,float(orientation))+axis_vector(u,float(-orientation*hx))+axis_vector(v,float(-orientation*hy));
    return isfinite(curvature)&&dot(graph,normal)>.5f*sqrtf(dot(graph,graph));
}
__device__ bool capillary_oriented_height(CapillaryPoint origin,V normal,Params p,CapillaryFields c,double& curvature){
    int axes[3]={0,1,2};
    // Prefer the best-conditioned chart, but a large normal component at the
    // centre does not guarantee its whole3x3 stencil remains on a graph.
    // Stable ordering resolves ties; choose the FIRST complete oriented chart,
    // never the smallest curvature or an average across incompatible charts.
    for(int a=0;a<2;a++)for(int b=a+1;b<3;b++)
        if(fabsf(component(normal,axes[b]))>fabsf(component(normal,axes[a]))||
           (fabsf(component(normal,axes[b]))==fabsf(component(normal,axes[a]))&&axes[b]<axes[a])){int t=axes[a];axes[a]=axes[b];axes[b]=t;}
    for(int k=0;k<3;k++)if(capillary_oriented_height_axis(origin,normal,axes[k],p,c,curvature))return true;
    return false;
}
__device__ bool capillary_patch_gradient(CapillaryPoint point,CapillaryPoint side,Params p,CapillaryFields c,CapillaryPoint& gradient,double* scalar_scale){
    double q[3]={point.x/p.h-.5,point.y/p.h-.5,point.z/p.h-.5};
    int base[3]={int(floor(q[0])),int(floor(q[1])),int(floor(q[2]))};
    double direction[3]={side.x,side.y,side.z};
    for(int d=0;d<3;d++)if(q[d]==base[d]&&direction[d]<0)base[d]--;
    double t[3]={q[0]-base[0],q[1]-base[1],q[2]-base[2]};gradient={};double scale=.5;
    for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++){
        double wx=dx?t[0]:1-t[0],wy=dy?t[1]:1-t[1],wz=dz?t[2]:1-t[2];
        double color=capillary_smooth_color(base[0]+dx,base[1]+dy,base[2]+dz,p,c);
        scale=fmax(scale,fabs(color));
        gradient.x+=(dx?1:-1)*wy*wz*color;gradient.y+=(dy?1:-1)*wx*wz*color;gradient.z+=(dz?1:-1)*wx*wy*color;
    }
    if(scalar_scale)*scalar_scale=scale;
    return isfinite(gradient.x)&&isfinite(gradient.y)&&isfinite(gradient.z)&&isfinite(scale);
}
__device__ bool capillary_color_gradient(CapillaryPoint point,Params p,CapillaryFields c,CapillaryPoint& gradient,double* scalar_scale=nullptr){
    double scale=0;if(!capillary_patch_gradient(point,CapillaryPoint{},p,c,gradient,&scale))return false;
    double q[3]={point.x/p.h-.5,point.y/p.h-.5,point.z/p.h-.5};
    // A component jumps only at its OWN coordinate knot: tangential traces
    // are equal by scalar continuity. These centered traces equal the average
    // of all adjacent patch gradients, with no epsilon neighborhood. Interior
    // points retain the exact old one-sided patch derivative.
    for(int d=0;d<3;d++)if(q[d]==floor(q[d])){
        double lo=capillary_color_at(capillary_offset(point,d,-p.h),p,c);
        double hi=capillary_color_at(capillary_offset(point,d,p.h),p,c);
        if(!isfinite(lo)||!isfinite(hi))return false;double value=.5*(hi-lo);
        if(d==0)gradient.x=value;else if(d==1)gradient.y=value;else gradient.z=value;
        scale=fmax(scale,fmax(fabs(lo),fabs(hi)));
    }
    if(scalar_scale)*scalar_scale=scale;
    return isfinite(gradient.x)&&isfinite(gradient.y)&&isfinite(gradient.z)&&isfinite(scale);
}
__device__ CapillaryPoint capillary_ray(CapillaryPoint origin,CapillaryPoint direction,double distance){
    return {origin.x+distance*direction.x,origin.y+distance*direction.y,origin.z+distance*direction.z};
}
__device__ bool capillary_tangent_column(CapillaryPoint origin,CapillaryPoint normal,Params p,CapillaryFields c,double& height){
    double value=capillary_color_at(origin,p,c)-.5;if(!isfinite(value))return false;
    double lo=0,hi=0;bool found=value==0;
    if(!found){
        double direction=value>0?1:-1,previous=value;
        for(int k=1;k<=16;k++){
            hi=direction*k*.25*p.h;double next=capillary_color_at(capillary_ray(origin,normal,hi),p,c)-.5;
            if(!isfinite(next)||direction*(next-previous)>1e-6)return false;
            if((value>0&&next<=0)||(value<0&&next>=0)){found=true;break;}
            lo=hi;previous=next;
        }
        if(!found)return false;
        for(int k=0;k<24;k++){
            double middle=.5*(lo+hi),next=capillary_color_at(capillary_ray(origin,normal,middle),p,c)-.5;
            if(!isfinite(next))return false;
            if((value>0&&next>0)||(value<0&&next<0))lo=middle;else hi=middle;
        }
    }
    height=.5*(lo+hi)/p.h;CapillaryPoint gradient{};
    if(!capillary_color_gradient(capillary_ray(origin,normal,.5*(lo+hi)),p,c,gradient))return false;
    double norm2=gradient.x*gradient.x+gradient.y*gradient.y+gradient.z*gradient.z;
    double facing=-(gradient.x*normal.x+gradient.y*normal.y+gradient.z*normal.z);
    return isfinite(height)&&isfinite(norm2)&&norm2>1e-16&&facing>.5*sqrt(norm2);
}
__device__ bool capillary_tangent_height(CapillaryPoint origin,V expected,Params p,CapillaryFields c,double& curvature){
    CapillaryPoint gradient{};if(!capillary_color_gradient(origin,p,c,gradient))return false;
    double norm2=gradient.x*gradient.x+gradient.y*gradient.y+gradient.z*gradient.z;
    if(!isfinite(norm2)||norm2<=1e-16)return false;double inverse=1/sqrt(norm2);
    CapillaryPoint normal{-gradient.x*inverse,-gradient.y*inverse,-gradient.z*inverse};
    if(normal.x*expected.x+normal.y*expected.y+normal.z*expected.z<=.5)return false;
    // Deterministic least-aligned reference axis, ties x then y then z.
    int axis=0;double magnitude=fabs(normal.x);
    if(fabs(normal.y)<magnitude){axis=1;magnitude=fabs(normal.y);}if(fabs(normal.z)<magnitude)axis=2;
    CapillaryPoint u=axis==0?CapillaryPoint{0,normal.z,-normal.y}:
        (axis==1?CapillaryPoint{-normal.z,0,normal.x}:CapillaryPoint{normal.y,-normal.x,0});
    double u_inverse=1/sqrt(u.x*u.x+u.y*u.y+u.z*u.z);u={u.x*u_inverse,u.y*u_inverse,u.z*u_inverse};
    CapillaryPoint v{normal.y*u.z-normal.z*u.y,normal.z*u.x-normal.x*u.z,normal.x*u.y-normal.y*u.x};
    double center,up,um,vp,vm;
    if(!capillary_tangent_column(origin,normal,p,c,center)||
       !capillary_tangent_column(capillary_ray(origin,u,p.h),normal,p,c,up)||
       !capillary_tangent_column(capillary_ray(origin,u,-p.h),normal,p,c,um)||
       !capillary_tangent_column(capillary_ray(origin,v,p.h),normal,p,c,vp)||
       !capillary_tangent_column(capillary_ray(origin,v,-p.h),normal,p,c,vm))return false;
    // The frame normal is the gradient AT the root, so the exact local graph
    // has H_u=H_v=0 there. Its signed curvature is minus the Hessian trace.
    // This is a full intrinsic cross stencil, not an incomplete Cartesian fit.
    curvature=-(up+um+vp+vm-4*center)/p.h;return isfinite(curvature);
}
// Filter the curvature stencil on the grid. Root location and crossing tests
// still sample the unfiltered, particle-corrected interface.
__global__ void filter_curvature_field(Params p,CapillaryFields c,float* output) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    int x,y,z;cell_coords(i,p,x,y,z);
    float sum=0;
    for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
        int weight=(dx==0?2:1)*(dy==0?2:1)*(dz==0?2:1);
        sum+=weight*capillary_smooth_color(x+dx,y+dy,z+dz,p,c);
    }
    output[i]=sum/64;
}
__device__ bool capillary_projected_hessian(CapillaryPoint origin,V expected,Params p,CapillaryFields c,double& curvature,bool* disagreement=nullptr,float* filtered=nullptr){
    CapillaryFields raw=c;
    if(filtered)c.concentration=filtered;
    if(disagreement)*disagreement=false;
    double center=capillary_color_at(origin,p,c);if(!isfinite(center))return false;
    double gradient[3]{},hessian[3][3]{};
    for(int d=0;d<3;d++){
        double plus=capillary_color_at(capillary_offset(origin,d,p.h),p,c);
        double minus=capillary_color_at(capillary_offset(origin,d,-p.h),p,c);
        if(!isfinite(plus)||!isfinite(minus))return false;
        gradient[d]=.5*(plus-minus);hessian[d][d]=plus-2*center+minus;
        for(int e=0;e<d;e++){
            double pp=capillary_color_at(capillary_offset(capillary_offset(origin,d,p.h),e,p.h),p,c);
            double pm=capillary_color_at(capillary_offset(capillary_offset(origin,d,p.h),e,-p.h),p,c);
            double mp=capillary_color_at(capillary_offset(capillary_offset(origin,d,-p.h),e,p.h),p,c);
            double mm=capillary_color_at(capillary_offset(capillary_offset(origin,d,-p.h),e,-p.h),p,c);
            if(!isfinite(pp)||!isfinite(pm)||!isfinite(mp)||!isfinite(mm))return false;
            hessian[d][e]=hessian[e][d]=.25*(pp-pm-mp+mm);
        }
    }
    // Integer Cartesian offsets preserve the same trilinear interpolation
    // phase. BOTH gradient and Hessian use centered differences of that scalar;
    // mixing the Hessian with a cell-secant analytic gradient loses consistency.
    double norm2=gradient[0]*gradient[0]+gradient[1]*gradient[1]+gradient[2]*gradient[2];
    if(!isfinite(norm2)||norm2<=1e-16)return false;
    double norm=sqrt(norm2),scalar_scale=0;
    CapillaryPoint root_gradient{};if(!capillary_color_gradient(origin,p,raw,root_gradient,&scalar_scale))return false;
    double root_norm2=root_gradient.x*root_gradient.x+root_gradient.y*root_gradient.y+root_gradient.z*root_gradient.z;
    if(!isfinite(root_norm2)||root_norm2<=1e-16)return false;
    double root_norm=sqrt(root_norm2);
    // Use the SAME one-sided crossing contract as candidate selection. The
    // symmetric trace normal alone must not accept an asymmetric cusp touch.
    if(!capillary_transverse_root(origin,CapillaryPoint{expected.x,expected.y,expected.z},p,raw))return false;
    // This comparison diagnoses estimator-scale disagreement. It is not a
    // mathematical admissibility condition for the matched PH discretization:
    // even a smooth regular scalar can have differing local/centered slopes.
    bool differs=gradient[0]*root_gradient.x+gradient[1]*root_gradient.y+gradient[2]*root_gradient.z<=.5*norm*root_norm;
    if(disagreement)*disagreement=differs;
    double projected=0;for(int d=0;d<3;d++)for(int e=0;e<3;e++)projected+=gradient[d]*hessian[d][e]*gradient[e];
    // C=.5-phi/h, so outward curvature has the opposite sign. No clamp,
    // regularizing denominator, shape constraint or material rescaling.
    curvature=-(hessian[0][0]+hessian[1][1]+hessian[2][2]-projected/norm2)/(norm*p.h);
    return isfinite(curvature);
}
__device__ CapillaryPoint capillary_crossing(CapillaryPoint a,CapillaryPoint b,double ca,double cb){
    double t=(.5-ca)/(cb-ca);return {a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),a.z+t*(b.z-a.z)};
}
__device__ double capillary_triangle(CapillaryPoint a,CapillaryPoint b,CapillaryPoint c){
    double ux=b.x-a.x,uy=b.y-a.y,uz=b.z-a.z,vx=c.x-a.x,vy=c.y-a.y,vz=c.z-a.z;
    double x=uy*vz-uz*vy,y=uz*vx-ux*vz,z=ux*vy-uy*vx;return .5*sqrt(x*x+y*y+z*z);
}
__device__ double capillary_tetrahedron(const CapillaryPoint* point,const double* color,const int* indices){
    int inside[4],outside[4],ni=0,no=0;
    for(int k=0;k<4;k++){int i=indices[k];if(color[i]>=.5)inside[ni++]=i;else outside[no++]=i;}
    if(ni==0||ni==4)return 0;
    if(ni==1||ni==3){int a=ni==1?inside[0]:outside[0];const int* other=ni==1?outside:inside;
        CapillaryPoint q[3];for(int k=0;k<3;k++)q[k]=capillary_crossing(point[a],point[other[k]],color[a],color[other[k]]);
        return capillary_triangle(q[0],q[1],q[2]);}
    CapillaryPoint q[4];for(int a=0;a<2;a++)for(int b=0;b<2;b++)q[2*a+b]=capillary_crossing(point[inside[a]],point[outside[b]],color[inside[a]],color[outside[b]]);
    return capillary_triangle(q[0],q[1],q[2])+capillary_triangle(q[1],q[3],q[2]);
}
__device__ double capillary_tetra_volume_fraction(const double* color,const int* indices){
    int inside[4],outside[4],ni=0,no=0;
    for(int k=0;k<4;k++){int i=indices[k];if(color[i]>=.5)inside[ni++]=i;else outside[no++]=i;}
    if(ni==0)return 0;if(ni==4)return 1;
    if(ni==1||ni==3){int i=ni==1?inside[0]:outside[0];const int* other=ni==1?outside:inside;double fraction=1;
        for(int k=0;k<3;k++)fraction*=(.5-color[i])/(color[other[k]]-color[i]);
        return ni==1?fraction:1-fraction;
    }
    // Two-inside clipped wedge, decomposed into three nonoverlapping tets.
    // Fractions are distances along the four inside-to-outside edges.
    double a=(.5-color[inside[0]])/(color[outside[0]]-color[inside[0]]);
    double b=(.5-color[inside[0]])/(color[outside[1]]-color[inside[0]]);
    double cc=(.5-color[inside[1]])/(color[outside[0]]-color[inside[1]]);
    double d=(.5-color[inside[1]])/(color[outside[1]]-color[inside[1]]);
    return cc*d+a*b*(1-d)+a*d*(1-cc);
}
__device__ double capillary_vertex_color(int x,int y,int z,Params p,CapillaryFields c){
    double sum=0;
    for(int az=-1;az<=0;az++)for(int ay=-1;ay<=0;ay++)for(int ax=-1;ax<=0;ax++)
        sum+=capillary_smooth_color(x+ax,y+ay,z+az,p,c);
    return sum/8;
}
__global__ void capillary_sample_vertices(Params p,CapillaryFields c,double* colors){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nf)return;
    int x,y,z;face_coords(i,p,x,y,z);colors[i]=capillary_vertex_color(x,y,z,p,c);
}
__device__ double capillary_cell_area(int x,int y,int z,Params p,CapillaryFields c,double& volume,const double* vertices=nullptr){
    // Adjacent tetrahedral cells share each physical vertex color.
    CapillaryPoint point[8];double color[8];bool below=false,above=false;
    for(int k=0;k<8;k++){
        int dx=k&1,dy=(k>>1)&1,dz=(k>>2)&1;point[k]={double(dx),double(dy),double(dz)};
        color[k]=vertices?vertices[face(x+dx,y+dy,z+dz,p)]:capillary_vertex_color(x+dx,y+dy,z+dz,p,c);
        below|=color[k]<.5;above|=color[k]>=.5;
    }
    double h3=double(p.h)*p.h*p.h;
    if(!below||!above){volume=above?h3:0;return 0;}
    const int tetra[6][4]={{0,1,3,7},{0,3,2,7},{0,2,6,7},{0,6,4,7},{0,4,5,7},{0,5,1,7}};
    double area=0,fraction=0;for(int k=0;k<6;k++){area+=capillary_tetrahedron(point,color,tetra[k]);fraction+=capillary_tetra_volume_fraction(color,tetra[k]);}
    volume=fraction*h3/6;return area*double(p.h)*p.h;
}
__global__ void capillary_reconstruct_area(Params p,Fields f,CapillaryFields c,const double* vertices=nullptr){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    c.area[i]=capillary_cell_area(x,y,z,p,c,c.volume[i],vertices);
}
__global__ void capillary_geometry(Params p,Fields f,CapillaryFields c,float* filtered=nullptr){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    c.curvature[i]=0;c.method[i]=0;if(c.estimator_disagreement)c.estimator_disagreement[i]=0;
    if(!f.fluid[i])return;bool boundary=false;
    for(int d=0;d<3;d++)for(int sign=-1;sign<=1;sign+=2){int xx=x+(d==0)*sign,yy=y+(d==1)*sign,zz=z+(d==2)*sign;
        if(cell_inside(xx,yy,zz,p)){unsigned j=cell(xx,yy,zz,p);boundary|=!f.solid[j]&&!f.fluid[j];}}
    if(!boundary)return;
    double curvature=0;unsigned failure_kind=0;CapillaryPoint crossing{};unsigned char method=5;V selected_ray{};
    bool resolved=capillary_surface_root(x,y,z,p,c,crossing,failure_kind,&selected_ray);
    bool differs=false;
    if(resolved)resolved=capillary_projected_hessian(crossing,selected_ray,p,c,curvature,&differs,filtered);
    if(c.estimator_disagreement)c.estimator_disagreement[i]=differs;
    if(!resolved){
        atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);atomicAdd(c.crossing_failures+failure_kind,1u);
    }
    // No curvature clamp, surface-tension rescaling, or analytic shape fallback.
    if(!isfinite(curvature)||!isfinite(c.area[i]))atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);
    c.curvature[i]=float(curvature);c.method[i]=method;
}
__global__ void capillary_measure(Params p,CapillaryFields c,CapillaryStats* blocks){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;CapillaryStats s{};
    if(i<p.nc){s.area=c.area[i];s.volume=c.volume[i];s.max_curvature=fabs(double(c.curvature[i]));s.interfaces=c.method[i]!=0;s.fallback=c.method[i]==3||c.method[i]==4;s.tangent=c.method[i]==4;s.projected=c.method[i]==5;s.disagreement=c.estimator_disagreement?c.estimator_disagreement[i]:0;
        if(!isfinite(s.area)||!isfinite(s.volume)||s.volume<0||!isfinite(s.max_curvature))s.invalid=LAB_FLIP_CAPILLARY_UNRESOLVED;}
    __shared__ typename cub::BlockReduce<CapillaryStats,BLOCK>::TempStorage temp;
    s=cub::BlockReduce<CapillaryStats,BLOCK>(temp).Reduce(s,AddCapillaryStats{});if(!threadIdx.x)blocks[blockIdx.x]=s;
}
__global__ void capillary_finish(const CapillaryStats* blocks,unsigned n,CapillaryStats* out){
    CapillaryStats s{};for(unsigned i=threadIdx.x;i<n;i+=blockDim.x)s=AddCapillaryStats{}(s,blocks[i]);
    __shared__ typename cub::BlockReduce<CapillaryStats,BLOCK>::TempStorage temp;
    s=cub::BlockReduce<CapillaryStats,BLOCK>(temp).Reduce(s,AddCapillaryStats{});if(!threadIdx.x)*out=s;
}
__global__ void assemble_capillary(Params p,Fields f,CapillaryFields c,double dt,double sigma,float* beginning=nullptr,const float* accepted_force=nullptr){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    // Both projections use the same matrix. Seed the end solve with the
    // current transfer pressure plus the previous accepted force contribution.
    const double transfer=beginning?f.pressure[i]:0;
    if(beginning)beginning[i]=float(transfer);
    f.pressure[i]=0;f.diagonal[i]=1;f.rhs[i]=0;if(!f.fluid[i])return;
    int x,y,z;cell_coords(i,p,x,y,z);double diagonal=0,boundary=0;
    for(int d=0;d<3;d++)for(int sign=-1;sign<=1;sign+=2){
        int xx=x+(d==0)*sign,yy=y+(d==1)*sign,zz=z+(d==2)*sign;if(!cell_inside(xx,yy,zz,p))continue;
        unsigned j=cell(xx,yy,zz,p);if(f.solid[j])continue;
        if(f.fluid[j])diagonal+=1;else {double inverse=1/theta(i,j,f);diagonal+=inverse;boundary+=sigma*c.curvature[i]*inverse;}
    }
    double b=-double(p.rho)*p.h*p.h/dt*divergence(i,p,f)+boundary;
    add_closed_component_rhs(i,b,f);
    if(!pinned(i,f)){
        if(beginning)f.pressure[i]=transfer+(accepted_force?accepted_force[i]:0);
        f.diagonal[i]=diagonal;f.rhs[i]=b;if(!(diagonal>0))atomicOr(f.flags,LAB_FLIP_UNSUPPORTED_CELL);}
}
__global__ void project_capillary_faces(Params p,Fields f,CapillaryFields c,double dt,double sigma){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=3*p.nf)return;unsigned a,b;int d=int(i/p.nf);
    if(!face_cells(i%p.nf,d,p,a,b)||f.solid[a]||f.solid[b]){f.velocity[i]=0;f.valid[i]=1;return;}
    if(!f.fluid[a]&&!f.fluid[b]){f.valid[i]=spray_face(i,a,b,f);return;}
    double gradient=f.pressure[b]-f.pressure[a];
    if(!f.fluid[a])gradient=(f.pressure[b]-sigma*c.curvature[b])/theta(b,a,f);
    if(!f.fluid[b])gradient=(sigma*c.curvature[a]-f.pressure[a])/theta(a,b,f);
    f.velocity[i]=float(double(f.velocity[i])-dt/(double(p.rho)*p.h)*gradient);f.valid[i]=1;
}
