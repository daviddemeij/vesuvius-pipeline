// Axis order ZYX, volume is a sparse collection of 128-cubes in CUDA memory.
typedef unsigned char U;
extern "C" __device__ float voxel(const unsigned long long *ptr, int z,int y,int x) {
    if((unsigned)z>=13926 || (unsigned)y>=7859 || (unsigned)x>=7859) return 0;
    const auto *p=reinterpret_cast<const U*>(ptr[((z>>7)*62+(y>>7))*62+(x>>7)]);
    return p ? (float)p[((z&127)*128+(y&127))*128+(x&127)] : 0;
}
extern "C" __device__ float lerp1(float x,float a,float b){return a+x*(b-a);}
extern "C" __device__ float sample3(const unsigned long long *ptr,float z,float y,float x){
    int i=__float2int_rd(z),j=__float2int_rd(y),k=__float2int_rd(x);
    float fa=z-i,fb=y-j,fc=x-k;
    float a=lerp1(fc,voxel(ptr,i,j,k),voxel(ptr,i,j,k+1));
    float b=lerp1(fc,voxel(ptr,i,j+1,k),voxel(ptr,i,j+1,k+1));
    float c=lerp1(fc,voxel(ptr,i+1,j,k),voxel(ptr,i+1,j,k+1));
    float d=lerp1(fc,voxel(ptr,i+1,j+1,k),voxel(ptr,i+1,j+1,k+1));
    return lerp1(fa,lerp1(fb,a,b),lerp1(fb,c,d));
}
