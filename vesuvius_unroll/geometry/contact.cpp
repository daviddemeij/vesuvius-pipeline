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

// Apply a soft spacing prior to PHerc1667 only. Coordinates are in quarter
// voxels. All distances in the iteration are in working CT voxels.
// Each outgoing pair gives an upper or lower bound on the normal offset.
// Iterate in parallel with separate buffers so thread count cannot change it.
namespace {
struct LimitPair {
  int neighbor; // signed one-based index. Positive is an upper bound.
  float change;
};
} // namespace

extern "C" int balance_scan(const uint16_t *xyz, const int8_t *normal, const uint8_t *valid,
                           int h, int w, int nz, int ny, int nx, uint16_t *adjusted, int scan_b) {
  constexpr int cell = 17, block = 8192;
  constexpr float lateral = .018f, smooth = .40f, anchor = .17f, huber = 1.f;
  const float spacing = scan_b ? 9.5f : 14.6f;
  const float clip = scan_b ? .75f : .96f, bias = scan_b ? 0.f : .18f;
  const int cap2 = scan_b ? 9 : 100;
  // The target spacing is soft, but a gap below a single raster pitch
  // needs additional resistance, including when both neighbors are close.
  const float clearance = spacing - 8.f;
  if (h <= 0 || w <= 0 || nz <= 0 || ny <= 0 || nx <= 0)
    return 1;
  if (scan_b) {
    if (size_t(h) * w > 224000000 || nz > 13926 || ny > 7859 || nx > 7859)
      return 1;
  } else if (size_t(h) * w > 54000000 || nz > 9269 || ny > 3808 || nx > 3808)
    return 1;
  const int n = h * w, nb = (n + block - 1) / block;
  const int Z = (nz + cell - 1) / cell + 2, Y = (ny + cell - 1) / cell + 2,
            X = (nx + cell - 1) / cell + 2;

  auto pos = [&](int i) {
    auto p = xyz + 3 * i;
    return V{float(p[0]), float(p[1]), float(p[2])} * .25f;
  };
  auto unit = [&](int i) {
    auto p = normal + 3 * i;
    return V{float(p[0]), float(p[1]), float(p[2])}.unit();
  };
  auto key = [&](int i) {
    auto p = xyz + 3 * i;
    return ((1 + p[0] / (cell * 4)) * Y + 1 + p[1] / (cell * 4)) * X + 1 + p[2] / (cell * 4);
  };
  vector<int> first(Z * Y * X, -1), next(n, -1);
  for (int i = 0; i < n; ++i)
    if (valid[i]) {
      auto a = pos(i);
      if (a.z >= nz || a.y >= ny || a.x >= nx)
        return 2;
      int k = key(i);
      next[i] = first[k];
      first[k] = i;
    }

  vector<vector<LimitPair>> pairs(nb);
  vector<int> count(n);
  vector<uint8_t> link(n);
#pragma omp parallel for schedule(dynamic, 2)
  for (int b = 0; b < nb; ++b) {
    auto &out = pairs[b];
    for (int i = b * block; i < min(n, (b + 1) * block); ++i)
      if (valid[i]) {
        V p = pos(i), normal_i = unit(i);
        int k = key(i), u = i % w;
        // Do not smooth offsets across a tear, conflict or row boundary.
        const int around[] = {i - w, i - 1, i + 1, i + w};
        for (int t = 0; t < 4; t++) {
          int j = around[t];
          if (j < 0 || j >= n || !valid[j] || abs(j % w - u) > 1)
            continue;
          V d = pos(j) - p;
          if (d.dot(d) < 169)
            link[i] |= 1 << t;
        }
        for (int z = -1; z <= 1; z++)
          for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) {
              for (int j = first[k + (z * Y + y) * X + x]; j >= 0; j = next[j]) {
                int du = j % w - u;
                if (abs(du) < 128)
                  continue;
                V d = pos(j) - p;
                float r2 = d.dot(d);
                if (r2 > cell * cell || r2 < 1)
                  continue;
                V normal_j = unit(j);
                if (normal_i.dot(normal_j) < .5f)
                  continue;
                float dist = d.dot((normal_i + normal_j).unit());
                if (abs(dist) < .6f || du * dist < 0)
                  continue;
                float tangent2 = max(0.f, r2 - dist * dist);
                if (tangent2 > 75.f)
                  continue;
                float gap = spacing - lateral * tangent2;
                if (abs(dist) > gap + 3.f)
                  continue;
                out.push_back({dist > 0 ? j + 1 : -j - 1, dist - copysignf(gap, dist)});
                count[i]++;
              }
            }
      }
  }
  vector<int>().swap(first);
  vector<int>().swap(next);
  vector<float> old(n), update(n);
  const int steps = scan_b ? 14 : 32;
  for (int iteration = 0; iteration < steps; iteration++) {
#pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < nb; b++) {
      const auto &edges = pairs[b];
      size_t e = 0;
      for (int i = b * block; i < min(n, (b + 1) * block); ++i)
        if (valid[i]) {
          float lo = -100, hi = 100;
          for (int t = 0; t < count[i]; t++) {
            const auto &p = edges[e++];
            float q = old[abs(p.neighbor) - 1] + p.change;
            if (p.neighbor > 0)
              hi = min(hi, q);
            else
              lo = max(lo, q);
          }
          int bits = link[i];
          float sum = 0;
          if (bits & 1)
            sum += old[i - w];
          if (bits & 2)
            sum += old[i - 1];
          if (bits & 4)
            sum += old[i + 1];
          if (bits & 8)
            sum += old[i + w];
          // Saturate large residuals. Thin layers are real and a single
          // tight gap must not drag its neighbors off the CT signal.
          float value = smooth * sum, weight = smooth * __builtin_popcount(bits) + anchor;
          if (lo > old[i]) {
            value += min(lo, old[i] + huber) + max(0.f, lo - old[i] - clearance);
            weight += 1;
          }
          if (hi < old[i]) {
            value += max(hi, old[i] - huber) - max(0.f, old[i] - hi - clearance);
            weight += 1;
          }
          update[i] = clamp(old[i] * .55f + .45f * value / weight, -2.5f, 2.5f);
        }
    }
    old.swap(update);
  }

// Enforce the total cap after rounding to the quarter-voxel grid.
// 846B starts from the original observations and has a 0.75-voxel limit.
#pragma omp parallel for
  for (int i = 0; i < n; ++i)
    if (valid[i]) {
      const auto p = xyz + 3 * i;
      auto q = adjusted + 3 * i;
      const V v = unit(i);
      const V delta{float(q[0] - p[0]), float(q[1] - p[1]), float(q[2] - p[2])};
      V add = delta + v * (4.f * (clamp(old[i] - delta.dot(v) * .25f, -clip, clip) + bias));
      int d[3] = {int(nearbyintf(add.z)), int(nearbyintf(add.y)), int(nearbyintf(add.x))};
      while (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > cap2) {
        int k = (abs(d[1]) > abs(d[0]));
        if (abs(d[2]) > abs(d[k]))
          k = 2;
        d[k] += (d[k] > 0 ? -1 : 1);
      }
      const int shape[] = {nz, ny, nx};
      bool inside = true;
      for (int k = 0; k < 3; k++)
        inside &= (p[k] + d[k] >= 0 && p[k] + d[k] < 4 * shape[k] - 2);
      if (inside)
        for (int k = 0; k < 3; k++)
          q[k] = p[k] + d[k];
    }
  return 0;
}
