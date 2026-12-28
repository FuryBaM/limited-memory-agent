// Standalone differential check for cross-compiled rest kernels.
#include "mara_c_api.h"
#include <cassert>
#include <cstdio>
#include <cstring>

int main() {
    MaraTransition initial[3]{};
    double noise[30]{}, draws[2880]{};
    for(int i=0;i<3;i++) {
        auto &r=initial[i];
        r.cue=i;
        r.dest=(i+1)%3;
        r.inhibit=1;
        r.inner[1]=.7;
        r.strength=.85;
        for(int j=0;j<32;j++) {
            r.projection[j]=(j-16)*.01;
            r.origin[j]=(j-15)*.005;
            r.inhibition[j]=(j-14)*.003;
        }
    }
    for(int i=0;i<2880;i++) draws[i]=(i%97)/97.;
    for(int bits=4;bits<=16;bits*=4) {
        MaraTransition reference[3]{};
        MaraRhythm ref{};
        for(int mode=1;mode<=4;mode++) {
            if(mara_simd_select(mode)<0) continue;
            MaraRhythm s{};
            s.energy=s.spread=s.plasticity=s.replay=1;
            s.persistence=.95;
            MaraTransition rows[3];
            std::memcpy(rows,initial,sizeof rows);
            int rc=mara_rest(mode,10,3,bits,&s,rows,noise,bits==4?draws:nullptr);
            assert(!rc && s.energy<1 && s.hypothesis_cost>0);
            if(mode==1) {
                ref=s;
                std::memcpy(reference,rows,sizeof rows);
            }
            assert(!std::memcmp(reference,rows,sizeof rows));
            assert(!std::memcmp(&s,&ref,sizeof s));
            std::printf("%d bits, mode %d OK\n",bits,mode);
        }
    }
}
