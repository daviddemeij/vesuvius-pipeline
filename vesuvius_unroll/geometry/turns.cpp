#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>
#include <cmath>
#include <cstring>
#include <limits>
using namespace std;
struct Edge {int a,b,k;float w;};
struct UF {
 vector<int> p,y,size;
 UF(int n):p(n),y(n),size(n,1){iota(p.begin(),p.end(),0);}
 int root(int i){
  if(p[i]==i)return i;
  int t=p[i];p[i]=root(t);y[i]+=y[t];
  return p[i];
 }
 void link(int a,int b,int k){
  int i=root(a),j=root(b);
  if(i==j)return;
  int d=k+y[a]-y[b];
  if(size[i]<size[j]){swap(i,j);d=-d;}
  p[j]=i;y[j]=d;size[i]+=size[j];
 }
};
// Descending finite positive binary32 weights have the same ordering as
// their complemented bits. Stable passes preserve the input order for ties.
static bool weight_order(const Edge *e, vector<int> &order){
 if(order.size()<32768 || !numeric_limits<float>::is_iec559)return false;
 constexpr int bits=11,bins=1<<bits;
 struct Item {uint32_t key; int id;};
 vector<Item> a(order.size()),b(order.size());
 int start[3][bins]={};
 for(int i=0;i<int(a.size());i++){
  if(!(e[i].w>0 && isfinite(e[i].w)))return false;
  uint32_t key;
  memcpy(&key,&e[i].w,sizeof(key));
  a[i]={~key,i};
  for(int pass=0;pass<3;pass++)++start[pass][(~key>>(pass*bits))&(bins-1)];
 }
 for(int pass=0;pass<3;pass++){
  int *at=start[pass],offset=0;
  for(int k=0;k<bins;k++){int count=at[k];at[k]=offset;offset+=count;}
  for(const Item &item:a){
   int index=at[(item.key>>(pass*bits))&(bins-1)]++;
   if(pass==2)order[index]=item.id;
   else b[index]=item;
  }
  a.swap(b);
 }
 return true;
}
extern "C" int forest(int n,int m,const Edge *e,int *c,int *y,const uint8_t *take){
 UF uf(n);
 vector<int> order;
 // Apply only consistent, preselected links for contraction. The global
 // and local initializations each use a strongest-evidence spanning forest.
 if(take){
  for(int i=0;i<m;i++)if(take[i])uf.link(e[i].a,e[i].b,e[i].k);
 } else {
  order.resize(m);
  if(!weight_order(e,order)){
   iota(order.begin(),order.end(),0);
   sort(order.begin(),order.end(),[&](int a,int b){
    return e[a].w==e[b].w?a<b:e[a].w>e[b].w;
   });
  }
  for(int i:order)uf.link(e[i].a,e[i].b,e[i].k);
 }
 vector<int> renum(n,-1);
 int nc=0;
 for(int i=0;i<n;i++){
  int j=uf.root(i);
  if(renum[j]<0)renum[j]=nc++;
  c[i]=renum[j];y[i]=uf.y[i];
 }
 return nc;
}
extern "C" int contract(int m,Edge *e,const int *c,const int *y){
 int last=0;
 for(int j=0;j<m;j++){
  Edge a=e[j];
  if(c[a.a]==c[a.b])continue;
  a.k+=y[a.a]-y[a.b];a.a=c[a.a];a.b=c[a.b];
  if(a.a>a.b){swap(a.a,a.b);a.k=-a.k;}
  e[last++]=a;
 }
 sort(e,e+last,[](Edge a,Edge b){
  if(a.a!=b.a)return a.a<b.a;
  if(a.b!=b.b)return a.b<b.b;
  return a.k!=b.k?a.k<b.k:a.w<b.w;
 });
 int nr=0;
 for(int j=0;j<last;j++){
  if(nr>0&&e[j].a==e[nr-1].a&&e[j].b==e[nr-1].b&&e[j].k==e[nr-1].k)e[nr-1].w+=e[j].w;
  else e[nr++]=e[j];
 }
 return nr;
}
extern "C" int incidence(int m,const Edge*e,const int *y,int64_t *h,int *a,int *b,int64_t *w){
 int n=0;
 for(int j=0;j<m;j++){
  auto &v=e[j];int d=y[v.b]-y[v.a]-v.k;
  int64_t mass=max(1L,lrint(1024.*v.w));
  if(!d){a[n]=v.a;b[n]=v.b;w[n]=mass;n++;}
  else {
   int64_t r=d>0?mass:-mass; h[v.a]-=r;h[v.b]+=r;
  }
 }
 return n;
}
