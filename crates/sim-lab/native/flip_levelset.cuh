// Included after the MAC advection helpers, inside flip.cu's namespace.
// The field is persistent: these operators have no access to shape/radius ICs.
// Bounded MacCormack semi-Lagrangian transport (forward, reverse, correction)
// uses the same time-centred projected RT0 velocity as particle advection.
// The donor min/max limiter prevents interpolation overshoots; it is not a
// volume correction or a constraint on the physical interface geometry.
__device__ V levelset_velocity(V position,Params p,Fields f,bool& okay,bool* missing_support=nullptr){
    if(!isfinite(position.x)||!isfinite(position.y)||!isfinite(position.z)||position.x<0||position.y<0||position.z<0||
       position.x>=p.domain.x||position.y>=p.domain.y||position.z>=p.domain.z){okay=false;return {};}
    V q=position*(1/p.h);int x=int(floorf(q.x)),y=int(floorf(q.y)),z=int(floorf(q.z));
    if(!cell_inside(x,y,z,p)){okay=false;return {};}
    V result{};
    for(int d=0;d<3;d++){
        unsigned lo=face(x,y,z,p)+d*p.nf,hi=face(x+(d==0),y+(d==1),z+(d==2),p)+d*p.nf;
        if(!f.valid[lo]||!f.valid[hi]||!f.advection_valid[lo]||!f.advection_valid[hi]){
            okay=false;if(missing_support)*missing_support=true;
        }
        float a=.5f*(f.velocity[lo]+f.advection_start[lo]),b=.5f*(f.velocity[hi]+f.advection_start[hi]);
        float t=component(q,d)-(d==0?x:d==1?y:z);result=result+axis_vector(d,a+t*(b-a));
    }
    if(!isfinite(result.x)||!isfinite(result.y)||!isfinite(result.z))okay=false;
    return result;
}
__device__ V levelset_departure(V position,Params p,Fields f,float dt,bool& okay){
    V midpoint=position-levelset_velocity(position,p,f,okay)*(.5f*dt);
    return position-levelset_velocity(midpoint,p,f,okay)*dt;
}
__device__ float levelset_sample(V position,Params p,const float* phi,const unsigned char* valid,
        float& minimum,float& maximum,bool& okay){
    if(!isfinite(position.x)||!isfinite(position.y)||!isfinite(position.z)){okay=false;return 0;}
    V q=position*(1/p.h)-V{.5f,.5f,.5f};
    // Characteristics move <one cell under the already accepted grid CFL.
    // Bound integer conversion independently, including failed provisional data.
    if(q.x< -2||q.y< -2||q.z< -2||q.x>p.nx+1||q.y>p.ny+1||q.z>p.nz+1){okay=false;return 0;}
    int x=int(floorf(q.x)),y=int(floorf(q.y)),z=int(floorf(q.z));
    double t[3]={double(q.x)-x,double(q.y)-y,double(q.z)-z},sum=0;minimum=INFINITY;maximum=-INFINITY;
    for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++){
        double weight=(dx?t[0]:1-t[0])*(dy?t[1]:1-t[1])*(dz?t[2]:1-t[2]);if(weight==0)continue;
        unsigned i=cell(capillary_reflect(x+dx,p.nx),capillary_reflect(y+dy,p.ny),capillary_reflect(z+dz,p.nz),p);
        float value=phi[i];if(!isfinite(value)||(valid&&!valid[i]))okay=false;
        minimum=fminf(minimum,value);maximum=fmaxf(maximum,value);sum+=weight*value;
    }
    return float(sum);
}
__global__ void levelset_seed_band(Params p,const float* phi,unsigned char* band){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    bool interface=phi[i]==0;
    for(int d=0;d<3;d++)for(int sign=-1;sign<=1;sign+=2){int xx=x+(d==0)*sign,yy=y+(d==1)*sign,zz=z+(d==2)*sign;
        if(cell_inside(xx,yy,zz,p))interface|=(phi[i]<0)!=(phi[cell(xx,yy,zz,p)]<0);}
    band[i]=interface?0:255;
}
__global__ void levelset_expand_band(Params p,const unsigned char* input,unsigned char* output){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);unsigned distance=input[i];
    for(int d=0;d<3;d++)for(int sign=-1;sign<=1;sign+=2){int xx=x+(d==0)*sign,yy=y+(d==1)*sign,zz=z+(d==2)*sign;
        if(cell_inside(xx,yy,zz,p))distance=min(distance,unsigned(input[cell(xx,yy,zz,p)])+1);}
    output[i]=static_cast<unsigned char>(min(distance,255u));
}
__global__ void levelset_forward(Params p,Fields f,const float* phi,float* forward,
        const unsigned char* band,unsigned char* valid,float dt){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    forward[i]=phi[i];valid[i]=0;
    V position{(x+.5f)*p.h,(y+.5f)*p.h,(z+.5f)*p.h};bool okay=true;
    V departure=levelset_departure(position,p,f,dt,okay);float lo,hi;
    float value=okay?levelset_sample(departure,p,phi,nullptr,lo,hi,okay):phi[i];
    if(!okay){if(band[i]<=6)atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    forward[i]=value;valid[i]=1;
}
__global__ void levelset_correct(Params p,Fields f,const float* phi,const float* forward,float* output,
        const unsigned char* band,const unsigned char* valid,float dt){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;output[i]=forward[i];if(!valid[i])return;
    int x,y,z;cell_coords(i,p,x,y,z);V position{(x+.5f)*p.h,(y+.5f)*p.h,(z+.5f)*p.h};bool okay=true;
    V reverse_point=levelset_departure(position,p,f,-dt,okay);float unused_lo,unused_hi;
    float reverse=okay?levelset_sample(reverse_point,p,forward,valid,unused_lo,unused_hi,okay):0;
    V departure=levelset_departure(position,p,f,dt,okay);float lo,hi;
    if(okay)levelset_sample(departure,p,phi,nullptr,lo,hi,okay);
    if(!okay){if(band[i]<=6)atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    float corrected=forward[i]+.5f*(phi[i]-reverse);
    output[i]=fminf(hi,fmaxf(lo,corrected));
    if(!isfinite(output[i]))atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);
}

// Interface-preserving maintenance of the transported field, not a shape or
// volume reset. Pin all contributors of every current marching surface cube,
// and every mixed-sign trilinear cell-centred cube. Thus every zero patch,
// cancellation-sensitive averaged vertex and marching-tetra cut is unchanged.
__global__ void levelset_pin_interface(Params p,CapillaryFields c,const float* phi,unsigned* pinned){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;int x,y,z;cell_coords(i,p,x,y,z);
    bool negative=false,positive=false,phi_negative=false,phi_positive=false;
    for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++){
        unsigned j=cell(capillary_reflect(x+dx,p.nx),capillary_reflect(y+dy,p.ny),capillary_reflect(z+dz,p.nz),p);
        negative|=c.concentration[j]>=.5f;positive|=c.concentration[j]<.5f;
        phi_negative|=phi[j]<=0;phi_positive|=phi[j]>0;
    }
    if((negative&&positive)||(phi_negative&&phi_positive))for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++)
        atomicOr(pinned+cell(capillary_reflect(x+dx,p.nx),capillary_reflect(y+dy,p.ny),capillary_reflect(z+dz,p.nz),p),1u);
    negative=false;positive=false;
    for(int dz=0;dz<=1;dz++)for(int dy=0;dy<=1;dy++)for(int dx=0;dx<=1;dx++){
        // Match the geometric representation's arithmetic: its vertex is an
        // average of C=.5-phi/h, not a separately rounded average of phi.
        double sum=0;
        for(int az=-1;az<=0;az++)for(int ay=-1;ay<=0;ay++)for(int ax=-1;ax<=0;ax++){
            sum+=c.concentration[cell(capillary_reflect(x+dx+ax,p.nx),capillary_reflect(y+dy+ay,p.ny),capillary_reflect(z+dz+az,p.nz),p)];
        }
        negative|=sum/8>=.5;positive|=sum/8<.5;
    }
    if(negative&&positive)for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++)
        atomicOr(pinned+cell(capillary_reflect(x+dx,p.nx),capillary_reflect(y+dy,p.ny),capillary_reflect(z+dz,p.nz),p),1u);
    if(phi[i]==0||c.concentration[i]==.5f)atomicOr(pinned+i,1u);
}
__host__ __device__ float levelset_eikonal(float a,float b,float c,float h){
    if(a>b){float t=a;a=b;b=t;}if(b>c){float t=b;b=c;c=t;}if(a>b){float t=a;a=b;b=t;}
    if(a>=1e20f)return 1e30f;
    // Solve sum(max(u-a_d,0)^2)=h². Subtracting the smallest neighbor avoids
    // cancellation in the quadratic formula far from the interface.
    b-=a;c-=a;float u=h;
    if(u>b)u=.5f*(b+sqrtf(fmaxf(0,2*h*h-b*b)));
    if(u>c)u=(b+c+sqrtf(fmaxf(0,3*h*h-2*(b*b+c*c-b*c))))/3;
    return a+u;
}
__global__ void levelset_distance_initialize(Params p,const float* original,float* distance,
        const unsigned* pinned,const unsigned char* band){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    distance[i]=pinned[i]||band[i]>8?original[i]:(original[i]<0?-1e30f:1e30f);
}
__device__ float levelset_distance_update(unsigned i,int x,int y,int z,Params p,const float* original,
        const float* distance,const unsigned char* band){
    float neighbor[3]={1e30f,1e30f,1e30f};
    for(int d=0;d<3;d++)for(int sign=-1;sign<=1;sign+=2){int xx=x+(d==0)*sign,yy=y+(d==1)*sign,zz=z+(d==2)*sign;
        if(!cell_inside(xx,yy,zz,p))continue;unsigned j=cell(xx,yy,zz,p);
        if(band[j]<=8&&(original[j]<0)==(original[i]<0))neighbor[d]=fminf(neighbor[d],fabsf(distance[j]));
    }
    return levelset_eikonal(neighbor[0],neighbor[1],neighbor[2],p.h);
}
__global__ void levelset_distance_sweep(Params p,const float* original,const float* input,float* output,
        const unsigned* pinned,const unsigned char* band){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    if(pinned[i]||band[i]>8){output[i]=original[i];return;}
    int x,y,z;cell_coords(i,p,x,y,z);float value=fminf(fabsf(input[i]),levelset_distance_update(i,x,y,z,p,original,input,band));
    output[i]=original[i]<0?-value:value;
}
__global__ void levelset_distance_check(Params p,Fields f,const float* original,const float* distance,
        const unsigned* pinned,const unsigned char* band){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    if(pinned[i]||band[i]>8){if(__float_as_uint(distance[i])!=__float_as_uint(original[i]))atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);return;}
    int x,y,z;cell_coords(i,p,x,y,z);float value=fabsf(distance[i]);
    float update=levelset_distance_update(i,x,y,z,p,original,distance,band);
    if(!isfinite(value)||value>=1e20f||(distance[i]<0)!=(original[i]<0)||fabsf(value-update)>1e-3f*p.h)
        atomicOr(f.flags,LAB_FLIP_CAPILLARY_UNRESOLVED);
}

// Shift phi uniformly around the interface. Fade the shift into the distant
// field so repeated repairs cannot introduce zero crossings in remote air.
__global__ void shift_interface_band(Params p,const float* original,float* phi,float shift){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=p.nc)return;
    float value=original[i],weight=fminf(1.f,fmaxf(0.f,4.f-fabsf(value)/p.h));
    phi[i]=value+weight*shift;
}
