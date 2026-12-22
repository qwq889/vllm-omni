#include <cmath>
#include <cstring>
#include <cstdint>
using B=uint16_t;
inline float bf(B b){uint32_t u=uint32_t(b)<<16;float f;memcpy(&f,&u,4);return f;}
extern "C" void run(int n,int h,int post,const B*x,const B*z,const B*y,const B*a,const B*u,const B*p,const double*c64,const float*c32,const float*cn,double*out){
 #pragma omp parallel
 {
 double v[10]={};
 #pragma omp for schedule(static)
 for(int t=0;t<n;t++)for(int j=0;j<(post?4:1);j++){
  int row=post?t*4+j:t;
  double d[4];for(int i=0;i<4;i++) d[i]=post?bf(a[row*4+i]):c64[row*4+i];
  for(int l=0;l<h;l++){
   double ref=post?double(bf(p[row]))*double(bf(u[t*h+l])):0;
   for(int i=3;i>=0;i--)ref+=d[i]*double(bf(x[(4*t+i)*h+l]));
   double native=bf(z[row*h+l]), fused=bf(y[row*h+l]);
   double en=fabs(native-ref),ef=fabs(fused-ref),lim=.01+.016*fabs(ref);
   v[0]++;v[1]+=en>lim;v[2]+=ef>lim;v[3]+=en;v[4]+=ef;
   v[5]+=ef<en;v[6]+=ef>en;
   bool bad=fabsf(float(fused-native))>(.01f+.016f*fabsf(float(native)));
   v[7]+=bad && en>lim;v[8]+=bad && ef>lim;v[9]+=bad && ef<en;
  }
 }
 #pragma omp critical
 for(int i=0;i<10;i++)out[i]+=v[i];
 }
}
