// Portable differential check, including partial groups and sparse SR updates.
#include "mara_c_api.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>

int main() {
    std::mt19937_64 rng(55);
    std::printf("selected %d\n",mara_simd_select(0));
    for(int mode=1;mode<=4;mode++) {
        if(mara_simd_select(mode)<0) continue;
        for(int n:{1,63,64,127,128,256,511,512,513,10000}) {
            int m=(n+63)/64;
            uint64_t a[640],b[640],x[640],gate[320];
            for(int j=0;j<4*m;j++) {
                a[j]=b[j]=rng();
                x[j]=rng();
            }
            for(int t=0;t<12;t++) {
                for(int j=0;j<m;j++) {
                    gate[j]=rng();
                    gate[j+m]=rng()&~gate[j];
                }
                int64_t first=0,second=0;
                assert(!mara_simd_cycle(1,n,a,x,gate,&first));
                assert(!mara_simd_cycle(mode,n,b,x,gate,&second));
                assert(first==second && !std::memcmp(a,b,32*m));
            }
        }
        double src[1024],draws[1024],x[32],err[32],a[32],b[32];
        uint8_t w[640],out[640],ref[640];
        int used=0,ref_used=0;
        for(int t=0;t<20;t++) {
            for(int i=0;i<1024;i++) {
                src[i]=(int(rng()%99)-49)*.0123;
                draws[i]=(rng()%1000)*.001;
            }
            for(int i=0;i<32;i++) {
                x[i]=src[i];
                err[i]=src[i+64];
            }
            assert(!mara_slice_pack(src,1024,nullptr,w,&used));
            assert(!mara_simd_project(1,w,x,a));
            assert(!mara_simd_project(mode,w,x,b));
            assert(!std::memcmp(a,b,sizeof(a)));
            auto random=t%2 ? draws : nullptr;
            assert(!mara_simd_adjust(1,w,x,err,.24,ref,random,&ref_used));
            assert(!mara_simd_adjust(mode,w,x,err,.24,out,random,&used));
            assert(used==ref_used && !std::memcmp(ref,out,sizeof(out)));
        }
        std::printf("pass %d\n",mode);
    }
}
