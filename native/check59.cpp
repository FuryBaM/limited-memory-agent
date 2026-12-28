// Differential check for production SIMD paths, including NEON via qemu.
#include "mara_c_api.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

int main() {
    std::mt19937 rng(59);
    for(int mode=1;mode<=4;mode++) {
        if(mara_simd_select(mode)<0) continue;
        for(int k=0;k<50;k++) {
            constexpr int n=33;
            uint8_t bank[2][n][3][20]{};
            MaraSparseRow rows[2][n]{};
            MaraRhythm s[2]{};
            MaraSparse c[2]{};
            double noise[n*3]{},v[32]{};
            for(double &x:noise) x=double(rng()%255)/2550-.05;
            v[k%32]=1;
            for(int i=0;i<n;i++) for(auto &block:bank[0][i]) {
                float scale=.001f*(1+rng()%100);
                std::memcpy(block,&scale,4);
                for(int j=4;j<20;j++) block[j]=rng();
            }
            std::memcpy(bank[1],bank[0],sizeof bank[0]);
            for(int b=0;b<2;b++) {
                for(int i=0;i<n;i++) {
                    auto &r=rows[b][i];
                    r.projection=v;
                    r.inhibit=1;
                    r.dest=(i+1)%5;
                    r.cue=i%5;
                    r.inner[0]=.02*i;
                    r.strength=.7;
                    for(int j=0;j<3;j++) r.block[j]=bank[b][i][j];
                }
                s[b].energy=s[b].plasticity=s[b].spread=1;
                c[b].stride=2;
                c[b].rng=59;
                c[b].hold=1;
                assert(!mara_rest59(b?mode:1,3,n,&s[b],rows[b],noise,&c[b],3));
            }
            assert(!std::memcmp(bank[0],bank[1],sizeof bank[0]));
            assert(!std::memcmp(s,s+1,sizeof *s));
            for(int i=0;i<n;i++) assert(!std::memcmp(rows[0][i].inner,rows[1][i].inner,32));
        }
        std::printf("mode %d OK\n",mode);
    }
}
