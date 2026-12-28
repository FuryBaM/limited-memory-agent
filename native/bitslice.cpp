#include "mara_c_api.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {
using U = uint64_t;

// Ripple carry/borrow across three magnitude planes, never between lanes.
void change(U *p, U up, U down) {
    up &= ~(p[0] & p[1] & p[2]);
    down &= p[0] | p[1] | p[2];
    for (int j=0; j<3; ++j) {
        U old = p[j];
        p[j] ^= up | down;
        up &= old;
        down &= ~old;
    }
}

int count(U x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x -= (x>>1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x>>2) & 0x3333333333333333ULL);
    return int((((x+(x>>4)) & 0x0f0f0f0f0f0f0f0fULL)*0x0101010101010101ULL)>>56);
#endif
}
}

int mara_slice_update(U *p, U plus, U minus) {
    if (!p || (plus & minus)) return MARA_INVALID;
    U nonzero = p[0] | p[1] | p[2];
    U sign = p[3] & nonzero;
    U toward = (plus & sign) | (minus & ~sign & nonzero);
    U away = (plus | minus) & ~toward;
    change(p, away, toward);
    p[3] = (sign | (minus & ~nonzero)) & (p[0] | p[1] | p[2]);
    return 0;
}

int mara_slice_dot(const U *a, const U *b, int64_t *out) {
    if (!a || !b || !out) return MARA_INVALID;
    U negative = a[3] ^ b[3];
    int sum = 0;
    for (int i=0;i<3;i++) for (int j=0;j<3;j++) {
        U pair = a[i] & b[j];
        sum += (count(pair) - 2*count(pair & negative)) * (1<<(i+j));
    }
    *out = sum;
    return 0;
}

int mara_slice_pack(const double *x, int n, const double *draws, uint8_t *out, int *used) {
    if (!x || !out || !used || (n!=32 && n!=64 && n!=1024)) return MARA_INVALID;
    *used = 0;
    const int width = std::min(64,n);
    for (int base=0; base<n; base+=width) {
        U p[4]={}, round_up=0;
        for (int block=0; block<width; block+=32) {
            const double *v=x+base+block;
            double peak=0;
            for (int i=0;i<32;++i) {
                if (!std::isfinite(v[i]) || std::abs(v[i])>1e6) return MARA_INVALID;
                peak=std::max(peak,std::abs(v[i]));
            }
            float scale=float(peak/7);
            std::memcpy(out,&scale,4);
            out+=4;
            if (!scale) continue;
            for (int i=0;i<32;++i) {
                double z=std::abs(v[i])/scale;
                int k=std::min(7,int(z));
                U lane=U(1)<<(block+i);
                for (int j=0;j<3;j++) p[j] |= U((k>>j)&1)<<(block+i);
                p[3] |= U(v[i]<0)<<(block+i);
                double f=z-k;
                bool up=draws ? draws[(*used)++]<f : (f>.5 || (f==.5 && (k&1)));
                round_up |= U(up)*lane;
            }
        }
        change(p, round_up, 0);
        for (U plane:p) {
            std::memcpy(out,&plane,width/8);
            out+=width/8;
        }
    }
    return 0;
}

// Without a query return n decoded values. With a real-valued query consume
// planes directly and write one projection per row. No quantization of inputs.
int mara_slice_read(const uint8_t *data, int n, const double *query, double *out) {
    if (!data || !out || (n!=32 && n!=64 && n!=1024)) return MARA_INVALID;
    // Each 4-bit subset selects four coordinates of the real-valued query.
    // Reuse the same table over every plane and row, without unpacking lanes.
    double sums[8][16]={};
    if (query) {
        for(int g=0;g<8;g++) for(int b=0;b<4;b++)
            for(int m=0;m<(1<<b);m++)
                sums[g][m+(1<<b)]=sums[g][m]+query[4*g+b];
    }
    const int width=std::min(64,n);
    for (int base=0;base<n;base+=width) {
        float scales[2]={};
        std::memcpy(scales,data,width/8);
        data+=width/8;
        U p[4]={};
        for (U &plane:p) {
            std::memcpy(&plane,data,width/8);
            data+=width/8;
        }
        for (int block=0;block<width;block+=32) {
            double scale=scales[block/32];
            if (!std::isfinite(scale) || scale<0) return MARA_INVALID;
            if (query) {
                double sum=0;
                for(int j=0;j<3;j++) {
                    U mask=p[j]>>block, neg=mask & (p[3]>>block);
                    double partial=0;
                    for(int g=0;g<8;g++,mask>>=4,neg>>=4)
                        partial+=sums[g][mask&15]-2*sums[g][neg&15];
                    sum+=partial*(1<<j);
                }
                if(n==32) {
                    int64_t square=0;
                    mara_slice_dot(p,p,&square);
                    scale/=std::max(1.,std::sqrt(double(square))*scale);
                }
                *out++=sum*scale;
                continue;
            }
            for (int i=0;i<32;i++) {
                int j=block+i;
                int q=int((p[0]>>j)&1)+2*int((p[1]>>j)&1)+4*int((p[2]>>j)&1);
                double value=((p[3]>>j)&1 ? -q : q)*scale;
                *out++=value;
            }

        }
    }
    return 0;
}
