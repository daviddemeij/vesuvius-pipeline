// Optional 846B review mask, using only existing XYZ measurements.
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
 float sq()const{return dot(*this);}
};
extern "C" int attach(int h,int w,const uint16_t *xyz,const int8_t *normal,const uint8_t *state,uint8_t *out){
 if(h<12 || w<12 || uint64_t(h)*w>500000000)return 1;
 auto at=[&](int i){auto p=xyz+3*i;return V{float(p[0]),float(p[1]),float(p[2])}*.25f;};
 auto norm=[&](int i){auto p=normal+3*i;return V{float(p[0]),float(p[1]),float(p[2])}*(1.f/127);};
 const int n=h*w;
 const int axes[]={1,w,w-1,w+1};
 vector<uint8_t> member(n,0);
 for(int y=5;y<h-5;y++)for(int x=5;x<w-5;x++){
  int i=y*w+x;
  if(state[i]!=2)continue;
  V a=at(i),na=norm(i);
  int votes=0,local=0;
  bool bad=false,anchor=false;
  for(int axis:axes){
   float scale2=axis==1||axis==w?64:128;
   V near[2],far[2];
   int nn=0,nf=0;
   for(int step:{-axis,axis}){
    for(int k=1;k<=5;k++){
     int j=i+k*step;
     if(!state[j]||(k>1&&state[j]!=1))continue;
     V d=(at(j)-a)*(1.f/k);
     bool valid=d.sq()>.62f*.62f*scale2&&d.sq()<1.38f*1.38f*scale2;
     if(k==1){
      bad|=!valid&&state[j]==1;
      if(valid&&na.dot(norm(j))>.65f){
       near[nn++]=d;
       anchor|=state[j]==1 && (axis==1||axis==w);
      }
     }
     if(state[j]==1){
      if(valid)far[nf++]=d;
      break;
     }
    }
   }
   votes+=nf==2&&(far[0]+far[1]).sq()<.16f*scale2;
   local+=nn==2&&(near[0]+near[1]).sq()<.16f*scale2;
  }
  if(bad)continue;
  if(votes>=2)out[i]=1;
  if(local>=2)member[i]=anchor?2:1;
 }
 // Only directly bracketed observations or locally regular observations
 // with a short, measured connection to reliable geometry. Drop both sides
 // of an incompatible edge so traversal order cannot decide which survives.
 vector<uint8_t> veto(n,0);
 for(int i=0;i<n;i++)if(out[i]||member[i]){
  for(int step:{1,w}){
   int j=i+step;
   if(!out[j]&&!member[j])continue;
   float d=(at(j)-at(i)).sq();
   if(d<=16||d>=256||norm(i).dot(norm(j))<.5f)veto[i]=veto[j]=1;
  }
 }
 vector<int> queue;
 for(int i=0;i<n;i++){
  if(veto[i]){out[i]=0;member[i]=0;}
  if(member[i]==2||out[i]){if(!out[i])out[i]=2;queue.push_back(i);}
 }
 size_t start=0;
 for(int depth=1;depth<8&&start<queue.size();depth++){
  size_t end=queue.size();
  for(;start<end;start++){
   int i=queue[start];
   for(int j:{i-1,i+1,i-w,i+w})if(member[j]&&!out[j]){
    float d=(at(j)-at(i)).sq();
    if(d>25&&d<121&&norm(i).dot(norm(j))>.65f){
     out[j]=2;queue.push_back(j);
    }
   }
  }
 }
 return 0;
}
