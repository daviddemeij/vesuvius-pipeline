// Surface-only metric graph. The winding solve already fixed each patch label.
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <omp.h>
#ifdef VESUVIUS_LDLT
#include <Eigen/SparseCholesky>
#include <stdexcept>
#endif
using namespace std;
namespace {
struct V {
 float z,y,x;
 V operator+(V b)const{return {z+b.z,y+b.y,x+b.x};}
 V operator-(V b)const{return {z-b.z,y-b.y,x-b.x};}
 V operator*(float s)const{return {z*s,y*s,x*s};}
 float dot(V b)const{return z*b.z+y*b.y+x*b.x;}
 float length()const{return sqrtf(dot(*this));}
 V unit()const{return *this*(1.f/max(length(),1e-8f));}
};
struct F {
 V p,n;
 float w,u0,v0,u,v,alpha;
 V horizontal()const{
  return V{0.f,-n.x,n.y}.unit();
 }
 V vertical()const{
  float l=max(hypotf(n.x,n.y),1e-6f);
  return {l,-n.z*n.y/l,-n.z*n.x/l};
 }
 void basis(V& ex,V& ey)const{
  V a=horizontal(),b=vertical();
  float c=cosf(alpha),s=sinf(alpha);
  ex=a*c-b*s;ey=a*s+b*c;
 }
};
struct Node {V p;uint16_t size;uint8_t conf,band;};
struct Edge {int a,b,k;float w;};
struct Point {
 int id;uint16_t z,y,x;int8_t nz,ny,nx;uint8_t conf,band,pad;
 V pos()const{return V{float(z),float(y),float(x)}*.125f;}
 V normal()const{return V{float(nz),float(ny),float(nx)}.unit();}
};
struct Spring {int a,b;float w,phi,du,dv;};
#ifdef VESUVIUS_LDLT
#include "layout_ldlt.h"
#endif
struct Pixel {V p;float w;int8_t nz,ny,nx;uint8_t grade,conf,band,conflict,pad;};
static_assert(sizeof(F)==48&&sizeof(Edge)==16&&sizeof(Point)==16&&sizeof(Pixel)==24);

float dot(const vector<float> &a,const vector<float> &b){
 double out=0;
 for(size_t i=0;i<a.size();i++)out+=double(a[i])*b[i];
 return float(out);
}
// Preconditioned CG on a screened Laplacian. Solve for increments around a
// reference layout to preserve float precision along multi-metre sheets.
int fit(F* frame,int n,const vector<Spring> &spr,int j,float lambda,int it){
 vector<float> diag(n,lambda),r(n),d(n),v(n),x(n);
 for(const Spring &s:spr){
  float t=s.w*(j==0?s.phi:j==1?s.du:s.dv);
  r[s.a]-=t;r[s.b]+=t;
  diag[s.a]+=s.w;diag[s.b]+=s.w;
 }
 for(int i=0;i<n;i++)d[i]=r[i]/diag[i];
 float rs=dot(d,r),start=rs;
 int k=0;
 for(;k<it && rs>max(1e-12f,1e-8f*start);k++){
  for(int i=0;i<n;i++)v[i]=diag[i]*d[i];
  for(const Spring &s:spr){v[s.a]-=s.w*d[s.b];v[s.b]-=s.w*d[s.a];}
  float scale=rs/max(1e-16f,dot(d,v));
  for(int i=0;i<n;i++){
   x[i]+=scale*d[i];
   r[i]-=scale*v[i];
   v[i]=r[i]/diag[i];
  }
  float nr=dot(v,r),beta=nr/max(1e-16f,rs);
  for(int i=0;i<n;i++)d[i]=v[i]+beta*d[i];
  rs=nr;
 }
 for(int i=0;i<n;i++){
  F &f=frame[i];
  if(j==0)f.alpha=clamp(x[i],-.95f,.95f);
  if(j==1)f.u=f.u0+x[i];
  if(j==2)f.v=f.v0+x[i];
 }
 return k;
}
}
extern "C" void moments(F *f,int m,const Point *points){
 for(int i=0;i<m;i++){
  const Point &p=points[i]; F &a=f[p.id];
  float w=(p.conf+20.f)*(p.band+100.f)/65536.f;
  a.p=a.p+p.pos()*w;a.n=a.n+p.normal()*w;a.w+=w;
 }
}
extern "C" void normalize(F *f,int n){
 for(int i=0;i<n;i++){
  F &a=f[i];
  if(a.w<=0)continue;
  a.p=a.p*(1.f/a.w);
  if(a.n.length()<.40f*a.w){a.w=0;continue;}
  a.n=a.n.unit();
  if(abs(a.n.z)>.99999f)a.w=0;
 }
}
extern "C" int unfold(F *f,int n,const Edge *edges,int m,const int *turn,const float *theta,const uint8_t *grade,
                      float lambda,int it,float *stats,int cycles,float stiffness) try {
 vector<Spring> springs;
 springs.reserve(m/2);
 for(int i=0;i<m;i++){
  const Edge &e=edges[i];
  int a=e.a,b=e.b;
  auto &A=f[a];auto &B=f[b];
  if(!grade[a]||!grade[b]||A.w<=0||B.w<=0||e.w<.04f)continue;
  int cross=lrintf(theta[a]-theta[b]);
  if(turn[b]-turn[a]!=cross||e.k!=cross)continue;
  V d=B.p-A.p;
  float l=d.length(),du=B.u0-A.u0;
  if(l>44||abs(du)>max(160.f,l*7)||l<.01f)continue;
  float cn=A.n.dot(B.n);
  if(cn<-.25f)continue;
  float h=abs(d.dot((A.n+B.n).unit()));
  if(h>min(8.f,l*.7f+1))continue;
  V ua=A.horizontal(),va=A.vertical(),ub=B.horizontal(),vb=B.vertical();
  float phi=atan2f(va.dot(ub)-ua.dot(vb),ua.dot(ub)+va.dot(vb));
  float w=min(2.5f,sqrtf(e.w*.028f))*(.2f+.8f*max(0.f,cn))/(1.f+.25f*h*h);
  if(grade[a]==2||grade[b]==2)w*=.7f;
  springs.push_back({a,b,w,phi,0,0});
 }
 stats[0]=fit(f,n,springs,0,stiffness,70);
#ifdef VESUVIUS_LDLT
 MetricFactor metric(n,springs,lambda);
#endif
 vector<float> anchor(n);
 for(int i=0;i<n;i++)anchor[i]=f[i].alpha;
 for(int step=0;step<=cycles;step++){
 if(step){
  // Local rotation from the cross-covariance with the latest metric fit,
  // regularized by parallel transport, with clipped outlying edge influence.
  vector<float> re(n),im(n),sw(n);
  for(auto &s:springs){
   F &A=f[s.a],&B=f[s.b];V d=B.p-A.p;
   float x=B.u-A.u,y=B.v-A.v;
   float rho=hypotf(x,y),ell=d.length();
   if(rho<.1f || ell<.1f)continue;
   float k=s.w/(max(rho,ell)*max(rho,ell));
   for(int i:{s.a,s.b}){
    float u=f[i].horizontal().dot(d),v=f[i].vertical().dot(d);
    re[i]+=k*(u*x+v*y);im[i]+=k*(u*y-v*x);sw[i]+=s.w;
   }
  }
  for(int i=0;i<n;i++)if(sw[i]>0){
   float angle=atan2f(im[i]+.18f*sw[i]*sinf(anchor[i]),re[i]+.18f*sw[i]*cosf(anchor[i]));
   f[i].alpha+=clamp(angle-f[i].alpha,-.32f,.32f);
  }
 }
 for(auto &s:springs){
  auto &A=f[s.a];auto &B=f[s.b];V d=B.p-A.p;
  V ua,va,ub,vb;
  A.basis(ua,va);B.basis(ub,vb);
  float tu=d.dot((ua+ub).unit()),tv=d.dot((va+vb).unit());
  float norm=hypotf(tu,tv);
  float correction=clamp(d.length()/max(norm,.1f),1.f,1.08f);
  s.du=tu*correction-(B.u0-A.u0);
  s.dv=tv*correction-(B.v0-A.v0);
 }
#ifdef VESUVIUS_LDLT
 metric.fit(f,springs);
#else
 stats[1]=fit(f,n,springs,1,lambda,it);
 stats[2]=fit(f,n,springs,2,lambda,it);
#endif
 }
 double before=0,after=0,weight=0;
 for(auto &s:springs){
  auto &A=f[s.a];auto &B=f[s.b];
  float dx=(B.u-B.u0)-(A.u-A.u0)-s.du,dy=(B.v-B.v0)-(A.v-A.v0)-s.dv;
  after+=s.w*hypotf(dx,dy);before+=s.w*hypotf(s.du,s.dv);weight+=s.w;
 }
 stats[3]=before/max(1.,weight);stats[4]=after/max(1.,weight);
 return springs.size();
} catch (const std::exception& e) {
 std::fprintf(stderr,"unfold: %s\n", e.what());
 return -1;
}
template<bool separate>
int rasterize(const F *f,const uint8_t *grade,int m,const Point *points,
                     int rows,int cols,float v0,float u0,Pixel *image,float stride,float kernel,
                     float blend_limit,float flag_limit,const int *slots){
 int dropped=0;
 for(int i=0;i<m;i++){
  const auto &p=points[i]; const F &a=f[p.id];
  if(!grade[p.id]||a.w<=0)continue;
  V n=p.normal();
  if(a.n.dot(n)<.38f)continue;
  V du,dv;
  a.basis(du,dv);
  V d=p.pos()-a.p;
  float x=(a.u+du.dot(d)-u0)/stride,y=(a.v+dv.dot(d)-v0)/stride;
  if(x<0||y<0||x>=cols-1||y>=rows-1){dropped++;continue;}
  // Transport local axes onto the sample tangent plane before splatting.
  V k=(n+a.n)*(1.f/(1.f+n.dot(a.n)));
  du=du-k*du.dot(n);dv=dv-k*dv.dot(n);
  float w=(.2f+.8f*p.conf/255.f)*(.25f+p.band/255.f)*(grade[p.id]==3?1.f:.65f);
  for(int r=int(ceilf(y-kernel));r<=int(floorf(y+kernel));r++)
   for(int c=int(ceilf(x-kernel));c<=int(floorf(x+kernel));c++){
    if(r<0||r>=rows||c<0||c>=cols)continue;
    int id=r*cols+c;
    if constexpr(separate){
     id=slots[id];
     if(id<0)continue;
    }
    float dx=c-x,dy=r-y,dr=(dx*dx+dy*dy)/(kernel*kernel);
    if(dr>=1.f)continue;
    float q=w*(1.f-dr)*(1.f-dr);
    if(q<.0025f)continue;
    V pos=p.pos()+du*(dx*stride)+dv*(dy*stride);
    if constexpr(separate){
     // Keep up to four local modes, never average across a layer gap.
     int pick=-1;
     float best=5.f;
     for(int j=0;j<4;++j){
      const auto &candidate=image[4*id+j];
      if(candidate.w==0){
       if(pick<0)pick=j;
       break;
      }
      float dist=(pos-candidate.p).length();
      if(dist<best){best=dist;pick=j;}
     }
     if(pick<0)continue;
     id=4*id+pick;
    }
    auto &pix=image[id];
    if constexpr(!separate){
    // The first conflict under the conservative rule precedes any difference
    // in the running average. Retain it even when rendering the wider fit.
    float delta=pix.w>0?(pix.p-pos).length():0;
    if(delta>4.5f)pix.pad=1;
    if(delta>flag_limit)pix.conflict=1;
    if(delta>blend_limit){
     if(pix.w>=q)continue;
     pix.w=0;
    }
    }
    float t=q/(q+pix.w);
    pix.p=pix.p*(1-t)+pos*t;
    if(pix.w==0||q>pix.w*.55f){
     pix.nz=p.nz;pix.ny=p.ny;pix.nx=p.nx;
     pix.grade=grade[p.id];pix.conf=p.conf;pix.band=p.band;
    }
    pix.w+=q;
   }
 }
 return dropped;
}
extern "C" int splat(const F *f,const uint8_t *grade,int m,const Point *points,
                     int rows,int cols,float v0,float u0,Pixel *image,float stride,float kernel,
                     float blend_limit,float flag_limit){
 return rasterize<false>(f,grade,m,points,rows,cols,v0,u0,image,stride,kernel,
                          blend_limit,flag_limit,nullptr);
}
extern "C" int trace_candidates(const F *f,const uint8_t *grade,int m,const Point *points,
                     int rows,int cols,float v0,float u0,Pixel *image,const int *slots,float kernel){
 return rasterize<true>(f,grade,m,points,rows,cols,v0,u0,image,4.f,kernel,0.f,0.f,slots);
}
#include "trace.h"

// Short gaps are plausible bridges only if the two ends are geometrically
// compatible. Longer jumps and overlapping claims stay explicitly unresolved.
extern "C" int bridge(Pixel *image,int rows,int cols,int span,float stride){
 int count=0;
 #pragma omp parallel for reduction(+:count)
 for(int y=0;y<rows;y++){
  for(int x=0;x<cols;x++){
   auto &p=image[size_t(y)*cols+x];
   if(p.grade)continue;
   V sum={};float score=0.f;
   for(int axis=0;axis<2;axis++){
    int step=axis?cols:1,maxL=min(span,axis?y:x),maxR=min(span,axis?rows-1-y:cols-1-x);
    int l=1,r=1;
    while(l<=maxL&&(&p-l*step)->grade<2)l++;
    while(r<=maxR&&(&p+r*step)->grade<2)r++;
    if(l>maxL||r>maxR||l+r>span+1)continue;
    const auto &a=*(&p-l*step);const auto &b=*(&p+r*step);
    if(a.conflict||b.conflict)continue;
    float ratio=(b.p-a.p).length()/(stride*(l+r));
    if(ratio<.56f||ratio>1.28f)continue;
    V na={float(a.nz),float(a.ny),float(a.nx)},nb={float(b.nz),float(b.ny),float(b.nx)};
    if(na.dot(nb)<.4f*127*127)continue;
    if(abs((b.p-a.p).dot((na+nb).unit()))>1.6f+.35f*(l+r))continue;
    V val=(a.p*r+b.p*l)*(1.f/(l+r));
    if(score>0 && (val-sum*(1.f/score)).length()>3.f){score=0;break;}
    float w=1.f/(l+r);
    sum=sum+val*w;score+=w;
   }
   if(score>0){p.p=sum*(1.f/score);p.w=-1;count++;}
  }
 }
 for(size_t i=0;i<size_t(rows)*cols;i++)if(image[i].w<0)image[i].grade=1;
 return count;
}
