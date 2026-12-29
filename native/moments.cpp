// BP for the two detector projections of the 18-round Mid-SWAP memory.
// The first 34500 variables are main signatures. The next 31248 are companions.
// Omitted interactions are approximated by independent edge cavity moments.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace {

inline double llr(double s) {
    s=std::clamp(s,-.99999999999,.99999999999);
    return std::log((1+s)/(1-s));
}
}
extern "C" int update11(int Z,int N,int M,const int* ptr,const int* cols,const uint8_t* obs,
       const double* keep,const double* solo,int ne,const int* zi,const int* xi,const double* paired,
       double* prior_bias,double* m0,double* m1,double* L,double* edge,double* soft,double damp){
    std::vector<double> total(N),extrinsic(N),m(N);
    for(int j=0;j<N;j++)total[j]=llr(prior_bias[j]*keep[j])+L[j];
    for(int a=0;a<M;a++){
        double prod=obs[a]?-1.:1.;
        double prefix[4096],bit[4096];
        const int count=ptr[a+1]-ptr[a];
        if(count>4096)return 1;
        for(int k=0;k<count;k++){
            int h=ptr[a]+k;
            prefix[k]=prod;
            bit[k]=std::tanh(.5*(total[cols[h]]-edge[h]));
            prod*=bit[k];
        }
        prod=1.;
        for(int k=count-1;k>=0;k--){
            int h=ptr[a]+k;
            double u=llr(prod*prefix[k]);
            edge[h]+=damp*(u-edge[h]);
            extrinsic[cols[h]]+=edge[h];
            prod*=bit[k];
        }
    }
    for(int i=0;i<N;i++){
        L[i]=extrinsic[i];
        soft[i]=std::tanh(.5*L[i]);
        m[i]=solo[i];
    }
    for(int h=0;h<ne;h++){
        int z=zi[h],x=xi[h]+Z;
        const double p=paired[h];
        auto update=[&](int j,double other){
            const double t=std::clamp(soft[j]*keep[j]*prior_bias[j]/std::max(1e-14,other),-1.,1.);
            return 1.-2.*std::min(.5,p*(1-t)/std::max(1.e-14,1+t*(1-2*p)));
        };
        const double u=update(x,m1[h]),v=update(z,m0[h]);
        m0[h]+=.6*(u-m0[h]);
        m1[h]+=.6*(v-m1[h]);
        m[z]*=m0[h]; m[x]*=m1[h];
    }
    for(int j=0;j<N;j++)prior_bias[j]=m[j];
    return 0;
}
