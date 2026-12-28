// Standalone differential checks, also runnable under qemu-aarch64.
#include "mara_c_api.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>

int main() {
    std::mt19937_64 rng(58);
    for(int mode=1;mode<=4;mode++) {
        if(mara_simd_select(mode)<0) continue;
        for(int i=0;i<512;i++) {
            double x[32];
            for(double &v:x) v=(int(rng()%65536)-32768)/32768.;
            uint8_t ref[20],test[20];
            uint64_t a=rng()|1,b=a;
            assert(!mara_sr4(1,x,ref,&a));
            assert(!mara_sr4(mode,x,test,&b));
            assert(a==b && !std::memcmp(ref,test,20));
        }
        // A cooling origin feeds a winning cue. Its unreadable pointers must
        // never reach either pooling or plasticity.
        MaraSparseRow rows[2]{};
        rows[0].cooldown=1;
        rows[0].projection=reinterpret_cast<double*>(1);
        for(auto &p:rows[0].block) p=reinterpret_cast<uint8_t*>(1);
        double x[32]={1},noise[2]={};
        uint8_t weights[3][20]{};
        rows[1].projection=x;
        rows[1].inhibit=1;
        for(int j=0;j<3;j++) rows[1].block[j]=weights[j];
        MaraSparse c{};
        c.rng=58;
        c.stride=1;
        MaraRhythm s{};
        s.energy=1;
        assert(!mara_rest58(mode,1,2,&s,rows,noise,&c));
        assert(c.writes==3 && c.reads==4 && c.skipped==1 && c.winners==1);
        std::printf("mode %d OK\n",mode);
    }
}
