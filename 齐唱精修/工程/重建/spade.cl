// Tight zero-padded DFT, 1024-sample real frame and 2048 complex coefficients.
// Douglas-Rachford form of the two SPADE projections. Positive and negative caps differ.
#define N 2048
#define W 256
#define B 8
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
inline uint reverse11(uint v){
 v=((v&0x5555)<<1)|((v&0xaaaa)>>1);
 v=((v&0x3333)<<2)|((v&0xcccc)>>2);
 v=((v&0x0f0f)<<4)|((v&0xf0f0)>>4);
 return ((v<<8)|(v>>8))>>5 & 2047;
}
inline void fft(__local float2 *a,__constant float2 *roots,int sign){
 int j=get_local_id(0);
 for(int h=1;h<N;h*=2){
  for(int b=j;b<N/2;b+=W){
   int k=b&(h-1),i=2*b-k; float2 v=a[i+h],u=a[i],q=roots[k*(1024/h)];
   q.y*=sign;
   float2 s=(float2)(q.x*v.x-q.y*v.y,q.x*v.y+q.y*v.x);
   a[i]=u+s;a[i+h]=u-s;
  }
  SYNC;
 }
}
__kernel void project(__global const float *data,__global const float *rail,__global float *out,
 __constant float2 *roots,int variant,int steps,int k0,int inc){
 int j=get_local_id(0),row=get_group_id(0),offset=row*1024;
 __local float2 buf[N];__local unsigned int hist[256],prefix,left;
 float2 w[B],p[B],z[B];float y[4],r[4];
 for(int b=0;b<4;b++){int i=j+b*W;y[b]=data[offset+i];r[b]=rail[offset+i];}
 for(int b=0;b<B;b++){int i=j+b*W;buf[reverse11(i)]=(float2)(b<4?y[b]:0.f,0.f);}
 SYNC;fft(buf,roots,-1);
 for(int b=0;b<B;b++)w[b]=buf[j+b*W];
 for(int it=0;it<steps;it++){
  if(it==0){for(int b=0;b<B;b++)p[b]=w[b];}
  else{
   SYNC;
   for(int b=0;b<B;b++)buf[reverse11(j+b*W)]=w[b];
   SYNC;fft(buf,roots,1);
   float vals[4];
   for(int b=0;b<4;b++){
    int i=j+b*W;float a=buf[i].x/N;
    float v=r[b]>0.f?clamp(a,y[b],r[b]):(r[b]<0.f?clamp(a,r[b],y[b]):y[b]);
    if(it==steps-1)out[offset+i]=v;
    vals[b]=variant?v-a:v;
   }
   if(it==steps-1)return;
   SYNC;for(int b=0;b<B;b++)buf[reverse11(j+b*W)]=(float2)(b<4?vals[b]:0.f,0.f);
   SYNC;fft(buf,roots,-1);
   for(int b=0;b<B;b++)p[b]=buf[j+b*W]+(variant?w[b]:(float2)(0.f));
  }
  // Exact radix selection of the k largest magnitudes. Pair conjugates explicitly.
  SYNC;for(int b=0;b<B;b++)buf[j+b*W]=2.f*p[b]-w[b];SYNC;
  uint key[5];
  for(int b=0;b<B;b++){
   int i=j+b*W;
   float2 v=buf[(-i)&2047];
   z[b]=.5f*(buf[i]+(float2)(v.x,-v.y));
   if(i<=1024)key[b]=as_uint(dot(z[b],z[b]));
  }
  if(j==0){prefix=0;left=k0+inc*(it/3);}SYNC;
  for(int s=24;s>=0;s-=8){
   hist[j]=0;SYNC;uint pf=prefix;
   for(int b=0;b<5;b++)if((j+b*W<=1024) && ((key[b] & (0xffffff00u<<s))==pf))
    atomic_inc(&hist[(key[b]>>s)&255]);
   SYNC;
   if(j==0){uint k=left;for(int h=255;h>=0;h--){if(hist[h]>=k){prefix|=((uint)h)<<s;left=k;break;} k-=hist[h];}}
   SYNC;
  }
  uint kth=prefix;
  for(int b=0;b<B;b++)w[b]=w[b]-p[b]+(as_uint(dot(z[b],z[b]))>=kth?z[b]:(float2)(0.f));
 }
}
