#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
using B=uint16_t;
inline float bf(B b){uint32_t u=uint32_t(b)<<16;float f;memcpy(&f,&u,4);return f;}
inline float rnd(float f){uint32_t u;memcpy(&u,&f,4);return bf((u+0x7fff+((u>>16)&1))>>16);}
inline float nearest(double d){uint64_t v;memcpy(&v,&d,8);v=(v+((1ULL<<44)-1)+((v>>45)&1))&~((1ULL<<45)-1);memcpy(&d,&v,8);return float(d);}
struct Stats{
 double s[32]={};
 inline void add(float z,float y,float f,float staged,float control,double ref,float raw){
  double e0=fabs(z-ref),e1=fabs(y-ref),e2=fabs(f-ref),e3=fabs(raw-ref);
  auto target=nearest(ref);
  s[0]++;s[1]+=ref*ref;s[2]+=e0;s[3]+=e1;s[4]+=e2;s[5]+=e3;
  s[6]+=e0*e0;s[7]+=e1*e1;s[8]+=e2*e2;s[9]+=e3*e3;
  s[10]+=z==target;s[11]+=y==target;s[12]+=f==target;
  s[13]+=e1<e0;s[14]+=e1>e0;s[15]+=z!=y;s[16]+=z==staged;s[17]+=y==f;s[18]+=y==control;s[19]+=z==f;
  s[20]+=z!=y && y==control && z==staged;
  s[21]+=z!=y && y==f;s[22]+=fabsf(y-z)>(.01f+.016f*fabsf(z));
  s[23]+=!std::isfinite(e0+e1+e2+e3);
  s[24]+=fabs(target-ref);s[25]+=z==control;s[26]+=control==target;s[27]+=fabs(control-ref);
  s[28]+=z!=y && y==target;s[29]+=z!=y && z==target;
  s[30]+=ref!=0 && fabs(ref)<1e-37;
  s[31]+=z!=y && y==control;
 }
};
extern "C" void run(int n,int h,int post,const B*x,const B*z,const B*y,const B*a,const B*u,const B*p,const double*c64,const float*c32,const float*cn,double*out){
 #pragma omp parallel
 {
 Stats all,bad;
 #pragma omp for schedule(static)
 for(int t=0;t<n;t++)for(int j=0;j<(post?4:1);j++){
  int row=post?t*4+j:t;
  double d[4];float q[4],s[4],k[4];
  for(int i=0;i<4;i++){
   int m=row*4+i;
   d[i]=post?bf(a[m]):c64[m];q[i]=post?bf(a[m]):c32[m];
   k[i]=post?q[i]:cn[m];s[i]=post?q[i]:rnd(k[i]);
  }
  for(int l=0;l<h;l++){
   double ref=0;float fp=0,st=0,ctrl=0;
   for(int i=0;i<4;i++){
    float v=bf(x[(4*t+i)*h+l]);
    ref+=d[i]*v;fp+=q[i]*v;st+=s[i]*v;ctrl+=k[i]*v;
   }
   if(post){float term=bf(p[row])*bf(u[t*h+l]);ref+=double(term);fp+=term;ctrl=fp;st=rnd(st)+rnd(term);}
   float native=bf(z[row*h+l]), fused=bf(y[row*h+l]);
   all.add(native,fused,rnd(fp),rnd(st),rnd(ctrl),ref,fp);
   if(fabsf(fused-native)>(.01f+.016f*fabsf(native)))bad.add(native,fused,rnd(fp),rnd(st),rnd(ctrl),ref,fp);
  }
 }
 #pragma omp critical
 for(int i=0;i<32;i++){out[i]+=all.s[i];out[i+32]+=bad.s[i];}
 }
}
