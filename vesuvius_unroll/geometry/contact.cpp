// Nearby measured points only. Fixed coordinate units of one quarter scan voxel.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
struct V {
 float z,y,x;
 V operator-(V b)const{return {z-b.z,y-b.y,x-b.x};}
 V operator+(V b)const{return {z+b.z,y+b.y,x+b.x};}
 V operator*(float t)const{return {z*t,y*t,x*t};}
 float dot(V b)const{return z*b.z+y*b.y+x*b.x;}
 V unit()const{return *this*(1.f/sqrtf(max(1.e-7f,dot(*this))));}
};
extern "C" int contact(const uint16_t *xyz,const int8_t *normal,const uint8_t *valid,
                       int height,int width,int nz,int ny,int nx,float *out,const uint8_t *priority,uint8_t *suspect,
                       int taper){
 constexpr int S=10*4;
 int X=(4*nx+S-1)/S+3,Y=(4*ny+S-1)/S+3,Z=(4*nz+S-1)/S+3;
 size_t n=size_t(height)*width,ng=size_t(X)*Y*Z;
 // 846B uses 869M buckets. Preserve signed index headroom.
 if(ng>1100000000 || n>500000000)return 1;
 vector<int> first(ng,-1),next(n,-1);
 auto index=[&](int i){
  auto p=xyz+3*i;
  return ((p[0]/S+1)*Y+(p[1]/S+1))*X+(p[2]/S+1);
 };
 auto xyz_at=[&](int i){
  auto p=xyz+3*i;
  return V{float(p[0]),float(p[1]),float(p[2])}*.25f;
 };
 auto norm_at=[&](int i){
  auto p=normal+3*i;
  return V{float(p[0]),float(p[1]),float(p[2])}.unit();
 };
 for(int i=0;i<int(n);i++)if(valid[i]){
  auto p=xyz+3*i;
  if(p[0]>=4*(nz+5)||p[1]>=4*(ny+5)||p[2]>=4*(nx+5))return 2;
  int slot=index(i);
  next[i]=first[slot];first[slot]=i;
 }
 #pragma omp parallel for schedule(dynamic,8192)
 for(int i=0;i<int(n);i++)if(valid[i]){
  V a=xyz_at(i),na=norm_at(i);
  int u=i%width,v=i/width,idx=index(i);
  float inner=0,outer=0,minimum=10000,projection=0,parallel=0;
  for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
   for(int j=first[idx+(z*Y+y)*X+x];j>=0;j=next[j]){
    int du=j%width-u,dv=j/width-v;
    if(abs(du)<48 && abs(dv)<48 && du*du+dv*dv<48*48)continue;
    V d=xyz_at(j)-a;
    float r2=d.dot(d);
    if(r2>100.f)continue;
    V nb=norm_at(j),axis=(na+nb).unit();
    float sine=na.dot(nb);
    float signed_gap=(du>0?1.f:-1.f)*d.dot(axis);
    if(r2<minimum){minimum=r2;projection=signed_gap;parallel=sine;}
    // At less than one output pitch, an ambiguous ordering or strongly
    // divergent directions warrant a separate warning on the weaker point.
    // Retain both points in the unfiltered diagnostic.
    if(priority && r2<64.f && (signed_gap<4.f || sine<.5f || abs(du)<128)){
     if(priority[i]<priority[j] || (priority[i]==priority[j] && i>j))suspect[i]=1;
    }
    // Local contact on two similarly oriented ordered turns. Avoid moving
    // points across a layer, sideways over tears, or along the same turn.
    float lower=taper?.25f:.6f;
    if(abs(du)<128 || sine<lower || signed_gap<.5f || r2>=64.f)continue;
    float lateral=max(0.f,r2-signed_gap*signed_gap);
    float desired=sqrtf(max(0.f,64.f-lateral));
    float repel=(desired-signed_gap)*clamp((sine-lower)/(.8f-lower),0.f,1.f);
    if(du<0)inner=max(inner,repel);else outer=max(outer,repel);
   }
  }
  float *p=out+4*i;
  p[0]=sqrtf(minimum);p[1]=projection;p[2]=parallel;p[3]=inner-outer;
 }
 return 0;
}
