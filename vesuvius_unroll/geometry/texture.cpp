#include <algorithm>
#include <cstdint>
#include <cmath>
using namespace std;
struct Sample {uint16_t pos[3];int8_t norm[3];uint8_t g;};
static_assert(sizeof(Sample)==10);
// A sample is referenced exactly once by each CT chunk that can contribute
// to one of its five trilinear evaluations. Missing chunks have zero fill.
extern "C" void assign(int n,const Sample *points,int Z,int Y,int X,int64_t *at,int *refs){
 for(int i=0;i<n;i++){
  const Sample &p=points[i];
  if(!p.g)continue;
  int lo[3],hi[3];
  for(int j=0;j<3;j++){
   int u=int(p.pos[j])/4;
   lo[j]=max(0,u-4)/128;
   hi[j]=(u+5)/128;
  }
  for(int z=lo[0];z<=hi[0]&&z<Z;z++)for(int y=lo[1];y<=hi[1]&&y<Y;y++)
   for(int x=lo[2];x<=hi[2]&&x<X;x++){
    int j=(z*Y+y)*X+x;
    if(refs)refs[at[j]++]=i;
    else ++at[j+1];
   }
 }
}
extern "C" void project(int n,const int *refs,const Sample *points,int z,int y,int x,
                        const uint8_t *ct,float *out){
 for(int i=0;i<n;i++){
  int j=refs[i];
  const Sample &p=points[j];
  float origin[3]={float(128*z),float(128*y),float(128*x)};
  float norm=sqrtf(float(p.norm[0]*p.norm[0]+p.norm[1]*p.norm[1]+p.norm[2]*p.norm[2]));
  int span=norm>0?2:0;
  float value=0,peak=0;
  for(int k=-span;k<=span;k++){
   float w[3];int a[3];
   for(int axis=0;axis<3;axis++){
    float u=.25f*p.pos[axis]+.5f-origin[axis]+1.4f*k*p.norm[axis]/max(1.f,norm);
    a[axis]=int(floorf(u));w[axis]=u-a[axis];
   }
   for(int dz=0;dz<2;dz++){
    int iz=a[0]+dz;if(unsigned(iz)>=128)continue;
    float wz=dz?w[0]:1-w[0];
    for(int dy=0;dy<2;dy++){
     int iy=a[1]+dy;if(unsigned(iy)>=128)continue;
     float wy=wz*(dy?w[1]:1-w[1]);
     for(int dx=0;dx<2;dx++){
      int ix=a[2]+dx;if(unsigned(ix)>=128)continue;
      float weight=wy*(dx?w[2]:1-w[2]);
      float sample=ct[(iz*128+iy)*128+ix];
      value+=weight*sample;
      if(weight>0)peak=max(peak,sample);
     }
    }
   }
  }
  out[2*j]+=value/(span*2+1);
  out[2*j+1]=max(out[2*j+1],peak);
 }
}
