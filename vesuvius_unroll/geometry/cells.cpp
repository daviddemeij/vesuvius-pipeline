// Scan coordinates throughout are z,y,x in 2-voxel cells. WSM phases are
// periodic in one turn, with the predicted sheet near the integer crossing.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>
#include <unordered_map>
#include <utility>
#include <omp.h>
using namespace std;
namespace {
constexpr int T=96, S=T*T, N=S*T, B=16, F=B*B, K=B*F;
constexpr float tau=6.28318530718f;
struct Cell {uint8_t phi,band;};  // zero band code reserved for missing CT
struct Tile {int z,y,x,id;};
struct LUT {
 float c[256],s[256],t[T];
 LUT(){
  for(int j=0;j<256;j++){c[j]=cosf(tau*j/256.f);s[j]=sinf(tau*j/256.f);}
  for(int i=0;i<T;i++){
   float edge=min(i+0.5f,T-i-0.5f);
   float a=sin(min(edge/19.f,1.f)*tau*0.25f);t[i]=a*a;
  }
 }
} lut;
inline int wrap(int q){return int((q+128)&255)-128;}
inline int loc(int z,int y,int x){return z*S+y*T+x;}
inline float square(float x){return x*x;}
}
extern "C" void compact(const int16_t *raw,float bias,float scale,const uint8_t *band,
                        const uint8_t *fg,Cell *dst,float cy,float cx,float *out){
 // Band probability determines a small phase origin correction. Tiny or
 // incoherent bands cannot anchor a tile by themselves.
 int good=0;
 double h[256]={};
 for(int i=0;i<N;i++){
  int p=lrintf((bias+raw[i]*scale)*256.f);
  dst[i].phi=uint8_t(p);
  dst[i].band=fg[i]?max(1,int(band[i])):0;
  if(fg[i]){
   ++good;
   h[uint8_t(p)]+=square(band[i]*(1.f/255.f));
  }
 }
 double re=0,im=0,sw=0;
 for(int i=0;i<256;i++){re+=lut.c[i]*h[i];im+=lut.s[i]*h[i];sw+=h[i];}
 double radial=0,den=0,gradient=0;
 for(int z=4;z<T-4;z+=3)for(int y=4;y<T-4;y+=3)for(int x=4;x<T-4;x+=3){
  int i=loc(z,y,x);
  if(!dst[i].band || !fg[i-1] || !fg[i+1] || !fg[i-T] || !fg[i+T])continue;
  float gx=wrap(dst[i+1].phi-dst[i-1].phi);
  float gy=wrap(dst[i+T].phi-dst[i-T].phi);
  float gz=wrap(dst[i+S].phi-dst[i-S].phi);
  float m=sqrtf(gx*gx+gy*gy+gz*gz+1.f);
  float d=sqrtf(square(y-cy)+square(x-cx)+1.f);
  float w=(10.f+band[i])*lut.t[z]*lut.t[y]*lut.t[x];
  radial+=w*(gx*(x-cx)+gy*(y-cy))/(d*m);
  gradient+=w*m/512.;den+=w;
 }
 out[0]=good;
 out[1]=atan2(im,re)/tau;
 out[2]=hypot(im,re)/max(sw,1.);
 out[3]=radial/max(den,1.);
 out[4]=gradient/max(den,1.);
 out[5]=sw/max(good,1);
}

extern "C" void correlate(int n, const Tile *tiles,const Cell **data,int m,
                          const int *pairs,const float *stat,float *out){
 #pragma omp parallel for schedule(dynamic,64)
 for(int e=0;e<m;e++){
  int a=pairs[e*2], b=pairs[e*2+1];
  Tile u=tiles[a], v=tiles[b];
  int dz=v.z-u.z, dy=v.y-u.y,dx=v.x-u.x,delta=loc(dz,dy,dx);
  auto A=data[a],D=data[b];
  float sum=0, re[2]={},im[2]={};
  for(int z=max(3,3+dz);z<min(T-3,T-3+dz);z+=5)
   for(int y=max(3,3+dy);y<min(T-3,T-3+dy);y+=5)
    for(int x=max(3,3+dx);x<min(T-3,T-3+dx);x+=5){
     int i=loc(z,y,x);
     Cell p=A[i],q=D[i-delta];
     if(!p.band||!q.band)continue;
     float w=lut.t[z]*lut.t[y]*lut.t[x]*lut.t[z-dz]*lut.t[y-dy]*lut.t[x-dx];
     int j=uint8_t(p.phi-q.phi),k=uint8_t(p.phi+q.phi);
     sum+=w;
     re[0]+=w*lut.c[j];im[0]+=w*lut.s[j];
     re[1]+=w*lut.c[k];im[1]+=w*lut.s[k];
    }
  float *r=out+e*5; r[0]=sum;
  for(int k=0;k<2;k++){
   r[1+2*k]=hypotf(re[k],im[k])/max(1.f,sum);
   r[2+2*k]=atan2f(im[k],re[k])/tau;
  }
 }
}
namespace {
struct Voxel {int8_t q;uint8_t confidence,band,lab;};
struct Node {float z,y,x;uint16_t size;uint8_t conf,band;};
struct Edge {int a,b,k;float w;};
struct Point {int id;uint16_t z,y,x;int8_t nz,ny,nx;uint8_t conf,band,reserved;};
struct Border {int id;Voxel v;};
static_assert(sizeof(Node)==16&&sizeof(Edge)==16&&sizeof(Point)==16&&sizeof(Border)==8);
struct Block {
 vector<Voxel> vox;
 vector<int> tiles;
 vector<Node> nodes;
 vector<Edge> edges;
 vector<Point> points;
 int base;
};
struct Acc {float c,s,b,w;};
struct Group {int n,z,y,x,conf,band;};
struct Local {
 int d[K];
 int find(int i){while(i!=d[i]){d[i]=d[d[i]];i=d[i];}return i;}
 void join(int i,int j){i=find(i);j=find(j);if(i!=j)d[max(i,j)]=min(i,j);}
};
struct Mass {float w,z,y,x,nz,ny,nx,conf,band;};
inline int quant(float f){return int(clamp(lrintf(f),1L,255L));}
inline int size3(int z,int y,int x){return (z*B+y)*B+x;}
// Votes are native phase fractions. No nearest-radius association is used.
void patch(Block &b,int z0,int y0,int x0,int Z,int Y,int X,
           const Tile *tiles,const Cell **data,const float *par){
 if(b.tiles.empty())return;
 alignas(64) Acc sum[K]={};
 for(int h:b.tiles){
  const Tile &t=tiles[h];
  int dz=t.z-z0,dy=t.y-y0,dx=t.x-x0;
  auto A=data[h];
  int sign=par[3*h]>0?1:-1;
  int off=lrintf(par[3*h+1]*256);
  float quality=par[3*h+2];
  int x1=min({B,T+dx,X-x0}),y1=min({B,T+dy,Y-y0}),z1=min({B,T+dz,Z-z0});
  int xstart=max(0,dx);
  for(int z=max(0,dz);z<z1;z++){
   float wz=lut.t[z-dz]*quality;
   for(int y=max(0,dy);y<y1;y++){
    float wy=wz*lut.t[y-dy];
    auto p=A+loc(z-dz,y-dy,xstart-dx);
    auto r=sum+size3(z,y,xstart);
    for(int x=xstart;x<x1;x++,p++,r++){
     if(!p->band)continue;
     int k=uint8_t(sign*p->phi-off);
     float w=wy*lut.t[x-dx];
     r->c+=w*lut.c[k];r->s+=w*lut.s[k];r->b+=w*p->band;r->w+=w;
    }
   }
  }
 }
 b.vox.resize(K);
 auto v=b.vox.data();
 Local ds;
 for(int i=0;i<K;i++){
  const auto &a=sum[i];
  if(a.w<.065f)continue;
  float r=sqrtf(a.c*a.c+a.s*a.s);
  if(r<.48f*a.w)continue;
  float quality=min(1.f,a.w*.7f)*r/a.w;
  v[i]={int8_t(clamp(lrintf(256.f*atan2f(a.s,a.c)/tau),-127L,127L)),uint8_t(quant(quality*255)),uint8_t(quant(a.b/a.w)),0};
  ds.d[i]=i;
  auto join=[&](int j){if(v[j].confidence && abs(int(v[i].q)-int(v[j].q))<=74)ds.join(i,j);};
  if(i%B)join(i-1);
  if(i%F>=B)join(i-B);
  if(i>=F)join(i-F);
 }
 Group g[K]={};
 for(int i=0;i<K;i++)if(v[i].confidence){
  int root=ds.find(i);
  auto &a=g[root];
  a.n++;a.z+=i/F;a.y+=(i/B)%B;a.x+=i%B;
  a.conf+=v[i].confidence;a.band+=v[i].band;
 }
 uint8_t label[K]={};
 for(int i=0;i<K;i++)if(g[i].n>=24){
  auto &a=g[i];
  b.nodes.push_back({z0+a.z/float(a.n),y0+a.y/float(a.n),x0+a.x/float(a.n),
   uint16_t(a.n),uint8_t(a.conf/a.n),uint8_t(a.band/a.n)});
  label[i]=b.nodes.size();
 }
 if(b.nodes.empty()){b.vox.clear();return;}
 for(int i=0;i<K;i++)if(v[i].confidence)v[i].lab=label[ds.d[i]];
}
struct Index {
 Block *blocks;
 int Y,X,by,bx;
 const Border *prev;
 inline Voxel get(int z,int y,int x)const{
  if(z<0||z>=B||y<0||x<0||y>=Y||x>=X)return {};
  auto &r=blocks[(y/B)*bx+x/B].vox;
  return r.empty()?Voxel{}:r[size3(z,y%B,x%B)];
 }
};
// The angular seam correction is applied later between patch centroids. Thus
// a distorted sheet crossing that seam is still a connected local patch.
void link(Block &b,const Index &idx,int z0,int y0,int x0,Border *next){
 if(b.nodes.empty())return;
 auto v=b.vox.data();
 unordered_map<uint64_t,float> edges;
 edges.reserve(b.nodes.size()*6);
 vector<Mass> masses(b.nodes.size()*64);
 auto connect=[&](int id,const Voxel &p,int jd,const Voxel &q){
  if(!q.lab || id==jd)return;
  int d=int(p.q)-int(q.q), k=d>128?1:(d< -128?-1:0);
  int residual=abs(d-k*256);
  if(residual>=96)return;
  float weight=(.05f+.95f*min(p.confidence,q.confidence)/255.f)*min(1.f,(96-residual)/42.f);
  weight*= k?.1f:1.f;
  if(id>jd){swap(id,jd);k=-k;}
  uint64_t key=(uint64_t(id)<<33)|(uint64_t(jd)<<2)|uint64_t(k+1);
  edges[key]+=weight;
 };
 for(int i=0;i<K;i++)if(v[i].lab){
  const Voxel &p=v[i];
  int z=i/F,y=(i/B)%B,x=i%B,id=b.base+p.lab-1;
  int yy=y0+y,xx=x0+x;
  if(z==B-1)next[yy*idx.X+xx]={id,p};
  if(z) {
   const auto &q=v[i-F];if(p.lab!=q.lab)connect(id,p,b.base+q.lab-1,q);
  } else {
   const auto &q=idx.prev[yy*idx.X+xx];connect(id,p,q.id,q.v);
  }
  if(y){
   const auto &q=v[i-B];if(p.lab!=q.lab)connect(id,p,b.base+q.lab-1,q);
  }else if(y0){
   const auto &r=*(&b-idx.bx);
   if(!r.vox.empty()){auto q=r.vox[i+F-B];connect(id,p,r.base+q.lab-1,q);}
  }
  if(x){
   const auto &q=v[i-1];if(p.lab!=q.lab)connect(id,p,b.base+q.lab-1,q);
  }else if(x0){
   const auto &r=*(&b-1);
   if(!r.vox.empty()){auto q=r.vox[i+B-1];connect(id,p,r.base+q.lab-1,q);}
  }
  if(abs(p.q)>60)continue;
  auto grad=[&](int d,int q,int offset)->float{
   int n=0,s=0;
   if(q>0 && v[i-d].lab){int u=wrap(p.q-v[i-d].q); if(abs(u)<92){s+=u;n++;}}
   if(q<B-1 && v[i+d].lab){int u=wrap(v[i+d].q-p.q); if(abs(u)<92){s+=u;n++;}}
   return n?s/float(n):0.f;
  };
  float gz=grad(F,z,0),gy=grad(B,y,0),gx=grad(1,x,0);
  float norm=sqrtf(square(gz)+square(gy)+square(gx));
  if(norm<2.2f||norm>88.f||abs(p.q)>norm*1.12f)continue;
  gz/=norm;gy/=norm;gx/=norm;
  float d=-p.q/norm;
  float w=(1.15f-abs(d))*(.2f+p.confidence/255.f)*(.25f+p.band/255.f);
  Mass &m=masses[(p.lab-1)*64+(z/4)*16+(y/4)*4+x/4];
  m.w+=w;m.z+=w*(z+gz*d);m.y+=w*(y+gy*d);m.x+=w*(x+gx*d);
  m.nz+=w*gz;m.ny+=w*gy;m.nx+=w*gx;m.band+=w*p.band;m.conf+=w*p.confidence;
 }
 b.edges.reserve(edges.size());
 for(auto &e:edges)b.edges.push_back({int(e.first>>33),int((e.first>>2)&0x7fffffff),int(e.first&3)-1,e.second});
 sort(b.edges.begin(),b.edges.end(),[](auto &a,auto &b){return a.a!=b.a?a.a<b.a:a.b!=b.b?a.b<b.b:a.k<b.k;});
 for(size_t j=0;j<masses.size();++j){
  const auto &m=masses[j];
  if(m.w<.1f)continue;
  float r=sqrtf(square(m.nz)+square(m.ny)+square(m.nx));
  if(r<.68f*m.w)continue;
  auto pos=[&](int o,float u){return uint16_t(clamp(lrintf((o+u/m.w)*8),0L,65535L));};
  auto normal=[&](float v){return int8_t(lrintf(v/r*127.f));};
  b.points.push_back({b.base+int(j/64),pos(z0,m.z),pos(y0,m.y),pos(x0,m.x),
      normal(m.nz),normal(m.ny),normal(m.nx),uint8_t(quant(m.conf/m.w)),uint8_t(quant(m.band/m.w)),0});
 }
}
}
extern "C" int band16(int z0,int Z,int Y,int X,int n,const Tile *tiles,const Cell **data,
                      const float *par,int base,const Border *prev,Border *next,
                      const char *path,int64_t *totals){
 if(Z>8190||Y>8190||X>8190||base<0||base>=1800000000)return 1;
 int by=(Y+B-1)/B,bx=(X+B-1)/B;
 vector<Block> blocks(by*bx);
 for(int i=0;i<n;++i){
  auto &t=tiles[i];
  if(t.z>=z0+B||t.z+T<=z0||par[3*i+2]<=0)continue;
  for(int y=t.y/B;y<=min(by-1,(t.y+T-1)/B);++y)
   for(int x=t.x/B;x<=min(bx-1,(t.x+T-1)/B);++x)blocks[y*bx+x].tiles.push_back(i);
 }
 #pragma omp parallel for schedule(dynamic,8)
 for(int i=0;i<by*bx;i++)patch(blocks[i],z0,(i/bx)*B,(i%bx)*B,Z,Y,X,tiles,data,par);
 int id=base;
 for(auto &b:blocks){b.base=id;id+=int(b.nodes.size());}
 memset(next,0,sizeof(Border)*Y*X);
 Index index{blocks.data(),Y,X,by,bx,prev};
 #pragma omp parallel for schedule(dynamic,8)
 for(int i=0;i<by*bx;i++)link(blocks[i],index,z0,(i/bx)*B,(i%bx)*B,next);
 FILE *file=fopen(path,"wb");
 if(!file)return 2;
 int64_t head[4]={base,id-base,0,0};
 for(auto &b:blocks){head[2]+=b.edges.size();head[3]+=b.points.size();}
 bool ok=fwrite(head,sizeof(int64_t),4,file)==4;
 auto put=[&](auto &v){if(!v.empty())ok&=fwrite(v.data(),sizeof(v[0]),v.size(),file)==v.size();};
 for(auto &b:blocks)put(b.nodes);
 for(auto &b:blocks)put(b.edges);
 for(auto &b:blocks)put(b.points);
 ok&=fclose(file)==0;
 memcpy(totals,head,sizeof(head));
 return ok?0:3;
}
