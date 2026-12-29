// Fit the symmetric part of the local surface differential. All quantities
// below are in eight-voxel map cells. Never modify a source position or normal.
#include <cstdint>
#include <cmath>
#include <algorithm>
using namespace std;
struct P {uint16_t z,y,x;};
struct D {int8_t x,y;};
struct V {
    float x=0,y=0;
    V operator+(V a) const {return {x+a.x,y+a.y};}
    V operator-(V a) const {return {x-a.x,y-a.y};}
    V operator*(float f) const {return {x*f,y*f};}
    float sq()const{return x*x+y*y;}
};
struct R {
    float z,y,x;
    float dot(R b)const{return z*b.z+y*b.y+x*b.x;}
};
static inline R delta(P a,P b){
    return {(a.z-b.z)/32.f,(a.y-b.y)/32.f,(a.x-b.x)/32.f};
}
static inline V cap(V v,float r){return v.sq()>r*r?v*(r/sqrtf(v.sq())):v;}
static inline V read(D a){return {a.x/128.f,a.y/128.f};}
struct Edge {V f;float weight=0;};
struct Cell {Edge u,v;};
static inline bool continuous(R a){return a.dot(a)>=.09f && a.dot(a)<=4.f;}
// The positive square root of the 2x2 first fundamental form removes
// arbitrary rigid rotation, retaining length and shear. Ignore cut edges.
static inline Cell metric(int i,int w,const P*p,const uint8_t*g){
    Cell out{};
    for(int sy:{-1,1})for(int sx:{-1,1}){
        if(!g[i+sx]||!g[i+sy*w])continue;
        R u=delta(p[i+sx],p[i]),v=delta(p[i+sy*w],p[i]);
        if(!continuous(u)||!continuous(v))continue;
        float a=u.dot(u),b=v.dot(v),c=u.dot(v)*sx*sy;
        float det=a*b-c*c;
        if(det<.13f*a*b)continue;
        float d=sqrtf(det),q=1/sqrtf(a+b+2*d);
        V h=cap({(a+d)*q-1,c*q},.45f),k=cap({c*q,(b+d)*q-1},.45f);
        if(sx==1){out.u.f=out.u.f+h;out.u.weight++;}
        if(sy==1){out.v.f=out.v.f+k;out.v.weight++;}
    }
    return out;
}
extern "C" void fit(int h,int w,const P*p,const uint8_t*g,D*out,Cell*m,V*tmp,V*next,int cycles){
    for(int y=1;y<h-1;y++)for(int i=y*w+1;i<(y+1)*w-1;i++)
        if(g[i])m[i]=metric(i,w,p,g);
    for(int it=0;it<cycles;it++){
        for(int y=1;y<h-1;y++)for(int i=y*w+1;i<(y+1)*w-1;i++){
            if(!g[i])continue;
            Edge l=m[i-1].u,r=m[i].u,t=m[i-w].v,b=m[i].v;
            float q=l.weight+r.weight+t.weight+b.weight+.082f;
            V a=tmp[i-1]*l.weight+tmp[i+1]*r.weight+tmp[i-w]*t.weight+tmp[i+w]*b.weight;
            V value=(a+l.f-r.f+t.f-b.f)*(1/q);
            next[i]=cap(tmp[i]*.22f+value*.78f,.333f);
        }
        swap(tmp,next);
    }
    // Even after quantization ||grad offset||_2 <= 2 sqrt(2)*.339 < 1.
    // The global bilinear warp is injective, including across masked regions.
    for(int i=0;i<w*h;i++)out[i]={(int8_t)roundf(tmp[i].x*128),(int8_t)roundf(tmp[i].y*128)};
}
static_assert(sizeof(Cell)==24 && sizeof(V)==8 && sizeof(P)==6 && sizeof(D)==2);
static inline void add(double*a,float x){
    a[0]++; a[1]+=fabs(log(max(x,1e-8f))); a[2]+=x<.5f||x>2; a[3]+=x<.25f||x>4;
}
extern "C" void audit(int h,int w,int left,int right,const P*p,const uint8_t*g,const D*off,double*out){
    for(int y=0;y<h;y++)for(int x=left;x<right;x++){
        int i=y*w+x;
        if(!g[i])continue;
        V a=read(off[i]); int t=0;
        for(int dir:{1,w,w+1}){
            int pos=i;
            bool valid=true;
            for(int j=1;j<=12;j++){
                if((dir!=1&&y+j>=h)||(dir!=w&&x+j>=w)||!g[pos+dir])break;
                R r=delta(p[pos+dir],p[pos]);
                valid=r.dot(r)<=4*(dir==w+1?2:1);
                if(!valid)break;
                pos+=dir;
                if(j!=1&&j!=4&&j!=12)continue;
                V v={(dir==w?0.f:float(j)),(dir==1?0.f:float(j))};
                R b=delta(p[pos],p[i]);
                float length=b.dot(b);
                double* addr=out+8*(3*t+(j==1?0:j==4?1:2));
                add(addr,sqrtf(length/v.sq()));
                add(addr+4,sqrtf(length/(v+read(off[pos])-a).sq()));
            }
            t++;
        }
    }
}

// Each endpoint may be reset by a different constraint. Check every
// combination of the two states, so imposing them in parallel is safe.
extern "C" void protect(int h,int w,int left,int right,const P*p,const uint8_t*g,const D*off,uint8_t*stop){
    for(int y=0;y<h;y++)for(int x=left;x<right;x++){
        int i=y*w+x;
        if(!g[i])continue;
        V a=read(off[i]);
        for(int dir:{1,w,w+1,w-1}){
            int pos=i;
            int dx=dir==w-1?-1:dir==w?0:1,dy=dir!=1;
            for(int j=1;j<=12;j++){
                if(y+j*dy>=h||unsigned(x+j*dx)>=w||!g[pos+dir])break;
                R r=delta(p[pos+dir],p[pos]);
                if(r.dot(r)>4*(dx*dx+dy))break;
                pos+=dir;
                if(j!=1&&j!=4&&j!=12)continue;
                V v={float(j*dx),float(j*dy)};
                R b=delta(p[pos],p[i]);
                float l=b.dot(b);
                // The endpoints can only move by 0.68 cells in total.
                if(l>.25f*(v.sq()+2*j+.47f)&&l<4*(v.sq()-2*j))continue;
                V u=read(off[pos]);
                float low=min({(v-a).sq(),(v+u).sq(),(v+u-a).sq()});
                float high=max({(v-a).sq(),(v+u).sq(),(v+u-a).sq()});
                if(low<min(v.sq(),.25f*l)||high>max(v.sq(),4*l)){
                    stop[i]=1;
                    stop[pos]=1;
                }
            }
        }
    }
}

// Reject new severe principal compression or extension in local tangent
// frames. The generalized eigenvalues of (3D Gram, UV Gram) must both
// remain in [1/4,4] when the starting triangle passes. Require the two
// equivalent 2x2 positive-semidefinite tests for each endpoint subset.
static inline bool valid(double a,double b,double c,double m,double s,double n,double q2){
    double p=q2*m-a,q=q2*s-b,r=q2*n-c;
    if(p<0||r<0||p*r<q*q)return false;
    p=q2*a-m;q=q2*b-s;r=q2*c-n;
    return p>=0&&r>=0&&p*r>=q*q;
}
extern "C" void guard(int h,int w,int left,int right,const P*p,const uint8_t*g,const D*off,uint8_t*stop){
    for(int y=0;y<h;y++)for(int x=left;x<right;x++){
        int i=y*w+x;
        if(!g[i])continue;
        V a=read(off[i]);
        for(int k=1;k<=16;k++){
            if(y+k>=h||x+k>=w||!g[i+k]||!g[i+k*w])break;
            R u=delta(p[i+k],p[i+k-1]),v=delta(p[i+k*w],p[i+(k-1)*w]);
            if(u.dot(u)>4||v.dot(v)>4)break;
            u=delta(p[i+k],p[i]);v=delta(p[i+k*w],p[i]);
            double r=u.dot(u),s=u.dot(v),t=v.dot(v);
            // Bound changes of UV singular values by the Frobenius norm
            // of the largest displacement gradient, < 0.96 map cells.
            if(k>=2 && min(r,t)-fabs(s)>.25*(k+.96)*(k+.96) &&
               max(r,t)+fabs(s)<4*(k-.96)*(k-.96))continue;
            // Preserve each original severity band (2x, 4x, 8x).
            double bound=4;
            while(bound<=64&&!valid(r,s,t,k*k,0,k*k,bound))bound*=4;
            if(bound>64)continue;
            V b=read(off[i+k]),c=read(off[i+k*w]);
            for(int j=7;j;j--){
                V o=(j&1)?a:V{};
                V l=(j&2)?b:V{},m=(j&4)?c:V{};
                double dx=k+l.x-o.x,dy=l.y-o.y,ex=m.x-o.x,ey=k+m.y-o.y;
                if(!valid(r,s,t,dx*dx+dy*dy,dx*ex+dy*ey,ex*ex+ey*ey,bound)){
                    stop[i]=stop[i+k]=stop[i+k*w]=1;
                    break;
                }
            }
        }
    }
}
