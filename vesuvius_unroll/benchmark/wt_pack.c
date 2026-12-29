/* Compile against the external max/src/wsmtile.h. Only for paired voting tests. */
#include "wsmtile.h"
int packcheck(const char *file, const uint8_t *data) {
 const size_t h=96,n=h*h*h;
 uint8_t *stream=NULL;
 size_t count=wt_pack((const int16_t*)data,data+2*n,data+3*n,h,&stream);
 FILE *f=fopen(file,"wb");
 if(!f || !count || fwrite(stream,1,count,f)!=count || fclose(f))return 1;
 free(stream);
 uint8_t *raw=malloc(4*n);
 int err=wt_read(file,h,(int16_t*)raw,raw+n*2,raw+n*3)||memcmp(data,raw,4*n);
 free(raw);
 return err;
}
