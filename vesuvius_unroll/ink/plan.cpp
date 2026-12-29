#include <algorithm>
#include <cstdint>
struct Cell {uint16_t pos[3]; int8_t n[3],move[2];uint8_t g;};
static_assert(sizeof(Cell)==12);
// Conservative bound for weighted neighbors, +/-7.5 voxels and cubic support.
// Reader rejects points farther than 18 sqrt(2) from the nearest accepted
// vertex. Enumerate the bounding box even for arbitrary deformations.
extern "C" void scan(int w,int width,const Cell*p,uint8_t*needs){
    for(int y=0;y<50;y++)for(int x=0;x<width;x++){
        auto &q=p[y*w+x];if(!q.g)continue;
        int a[3],b[3];
        for(int k=0;k<3;k++){
            int t=(int(q.pos[k])+2)/4;
            a[k]=std::max(0,t-36)/128;
            b[k]=(t+36)/128;
        }
        for(int z=a[0];z<=b[0]&&z<109;z++)
        for(int v=a[1];v<=b[1]&&v<62;v++)
        for(int u=a[2];u<=b[2]&&u<62;u++)needs[(z*62+v)*62+u]=1;
    }
}
