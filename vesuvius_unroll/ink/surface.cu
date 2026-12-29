// Compiled after the voxel and sample3 helpers from fullroll/sample.cu.
// The 50x50 source patch contains the required halo for both models.
struct Cell {unsigned short pos[3]; signed char n[3],move[2]; unsigned char g;};
static_assert(sizeof(Cell)==12,"Packed map must be twelve bytes per vertex");

__device__ float cubic(float x,int i){
    switch(i){
      case 0:return -.5f*x*(x-1)*(x-1);
      case 1:return 1+x*x*(-2.5f+1.5f*x);
      case 2:return x*(.5f+x*(2-1.5f*x));
      default:return .5f*x*x*(x-1);
    }
}
__device__ float catmull(const unsigned long long *ptr,float z,float y,float x){
    int i=__float2int_rd(z),j=__float2int_rd(y),k=__float2int_rd(x);
    float s=0;
    for(int a=0;a<4;a++)for(int b=0;b<4;b++){
        float q=0;
        for(int c=0;c<4;c++)
            q+=cubic(x-k,c)*voxel(ptr,i+a-1,j+b-1,k+c-1);
        s+=q*cubic(y-j,b)*cubic(z-i,a);
    }
    return s;
}
__device__ float2 shift(const Cell &p){return make_float2(p.move[0]/128.f,p.move[1]/128.f);}
// Solve X + d(X) = target. Bilinear interpolation is contractive by
// construction. Final residual is checked separately for every pixel.
__device__ bool inverse(const Cell*g,float&x,float&y){
    float tx=x,ty=y;
    for(int n=0;n<28;n++){
        int i=int(y)*50+int(x);
        float u=x-int(x),v=y-int(y);
        float2 a=shift(g[i]),b=shift(g[i+1]),c=shift(g[i+50]),d=shift(g[i+51]);
        float e=tx-lerp1(v,lerp1(u,a.x,b.x),lerp1(u,c.x,d.x))-x;
        float f=ty-lerp1(v,lerp1(u,a.y,b.y),lerp1(u,c.y,d.y))-y;
        if(fmaxf(fabsf(e),fabsf(f))<.00005f)return true;
        float xx=1+lerp1(v,b.x-a.x,d.x-c.x),xy=lerp1(u,c.x-a.x,d.x-b.x);
        float yx=lerp1(v,b.y-a.y,d.y-c.y),yy=1+lerp1(u,c.y-a.y,d.y-b.y);
        float r=1/(xx*yy-xy*yx);
        float nx=x+(yy*e-xy*f)*r,ny=y+(xx*f-yx*e)*r;
        if(n>=5||fmaxf(fabsf(nx-tx),fabsf(ny-ty))>.34f){x+=e;y+=f;}
        else{x=nx;y=ny;}
    }
    return false;
}
extern "C" __global__ void surface(const unsigned long long*ptr,const Cell*batch,U*out,
                                    unsigned short*coords,int*bad,int pitch){
    int n=384/pitch,t=blockIdx.x*blockDim.x+threadIdx.x;
    int k=t/(n*n),pos=t%(n*n);
    const Cell*g=batch+k*2500;
    float x=.5f+(pos%n+.5f)*pitch/8,y=.5f+(pos/n+.5f)*pitch/8;
    if(!inverse(g,x,y)){atomicAdd(bad,1);return;}
    int base=int(y+.5f)*50+int(x+.5f);
    if(!g[base].g)return;
    int q0=int(y)*50+int(x);
    float u=x-int(x),v=y-int(y),sum=0,p[6]={};
    for(int q=0;q<4;q++){
        int a=q0+(q&1)+(q>>1)*50;
        if(!g[a].g)continue;
        float dist=0,dot=0;
        for(int i=0;i<3;i++){
            float d=(g[a].pos[i]-g[base].pos[i])*.25f;
            dist+=d*d;
            dot+=float(g[a].n[i])*g[base].n[i];
        }
        int del=abs(a-base);
        if(dot<0||dist>324.f*((del==1||del==50)?1:2))continue;
        float w=((q&1)?u:1-u)*((q&2)?v:1-v);
        sum+=w;
        for(int i=0;i<3;i++){
            p[i]+=w*(g[a].pos[i]*.25f+.5f);
            p[i+3]+=w*g[a].n[i]/127.f;
        }
    }
    if(sum<.499f)return;
    float norm=sqrtf(p[3]*p[3]+p[4]*p[4]+p[5]*p[5]);
    if(norm<.65f*sum)return;
    for(int i=0;i<3;i++){
        p[i]/=sum;
        if(pitch==2)coords[t*3+i]=(unsigned short)__float2int_rn(p[i]*4);
    }
    int depth=pitch==1?21:16;
    for(int i=0;i<depth;i++){
        float f=(pitch==1?(10-i)*.75f:7.5f-i)/norm;
        float z=p[0]+f*p[3],yy=p[1]+f*p[4],xx=p[2]+f*p[5];
        float b=pitch==1?sample3(ptr,z,yy,xx):nearbyintf(catmull(ptr,z,yy,xx));
        out[(k*depth+i)*n*n+pos]=(U)fminf(255.f,fmaxf(0.f,b));
    }
}
