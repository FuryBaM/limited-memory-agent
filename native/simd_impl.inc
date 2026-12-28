// Compiled once per instruction set, with the same sign-magnitude arithmetic.
namespace ISA {
using V = U __attribute__((vector_size(BYTES)));
using D = double __attribute__((vector_size(BYTES)));
constexpr int lanes=BYTES/8;

ATTR static inline V read(const U *p) {
    V v;
    std::memcpy(&v,p,BYTES);
    return v;
}

ATTR static inline V counts(V v) {
#if BYTES == 64
    return (V)_mm512_popcnt_epi64((__m512i)v);
#elif BYTES == 32
    const auto lut=_mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
                                    0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    const auto mask=_mm256_set1_epi8(15);
    auto lo=_mm256_shuffle_epi8(lut,_mm256_and_si256((__m256i)v,mask));
    auto hi=_mm256_shuffle_epi8(lut,_mm256_and_si256(_mm256_srli_epi16((__m256i)v,4),mask));
    return (V)_mm256_sad_epu8(_mm256_add_epi8(lo,hi),_mm256_setzero_si256());
#else
    return (V)vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vcntq_u8((uint8x16_t)v))));
#endif
}

ATTR static int64_t cycle(size_t length,size_t words,U *w,const U *x,const U *gate) {
    V total{};
    size_t k=0;
    for (; k+lanes<=length; k+=lanes) {
        V a[4], b[4];
        for(int j=0;j<4;j++) {
            a[j]=read(w+j*words+k);
            b[j]=read(x+j*words+k);
        }
        V plus=read(gate+k), minus=read(gate+words+k);
        V nz=a[0]|a[1]|a[2], sign=a[3]&nz;
        V down=(plus&sign)|(minus&~sign&nz);
        V up=(plus|minus)&~down&~(a[0]&a[1]&a[2]);
        for(int j=0;j<3;j++) {
            V old=a[j];
            a[j]^=up|down;
            up &= old;
            down &= ~old;
        }
        a[3]=(sign|(minus&~nz))&(a[0]|a[1]|a[2]);
        for(int j=0;j<4;j++) std::memcpy(w+j*words+k,&a[j],BYTES);
        V negative=a[3]^b[3];
        for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
            V overlap=a[i]&b[j];
            total+=(counts(overlap)-(counts(overlap&negative)<<1))<<(i+j);
        }
    }
    U sum=0;
    for(int i=0;i<lanes;i++) sum+=total[i];
    return int64_t(sum)+scalar_cycle(k,length,words,w,x,gate);
}

// Sum four-coordinate subsets in V54 order for independent rows in parallel.
ATTR static int project(const uint8_t *matrix,const double *x,double *out) {
    double table[8][16]={};
    for(int g=0;g<8;g++) for(int b=0;b<4;b++) for(int m=0;m<(1<<b);m++)
        table[g][m+(1<<b)]=table[g][m]+x[g*4+b];
    for(int base=0;base<32;base+=lanes) {
        D scale{},sum{};
        uint32_t masks[4][lanes];
        for(int l=0;l<lanes;l++) {
            auto row=matrix+40*((base+l)/2);
            float s;
            std::memcpy(&s,row+4*(l%2),4);
            if(!std::isfinite(s) || s<0) return MARA_INVALID;
            scale[l]=s;
            for(int j=0;j<4;j++)
                std::memcpy(&masks[j][l],row+8+8*j+4*(l%2),4);
        }
        for(int j=0;j<3;j++) {
            D partial{};
            for(int g=0;g<8;g++) {
                D all{},negative{};
                for(int l=0;l<lanes;l++) {
                    auto mask=masks[j][l];
                    all[l]=table[g][(mask>>(4*g))&15];
                    negative[l]=table[g][((mask&masks[3][l])>>(4*g))&15];
                }
                partial+=all-2.*negative;
            }
            sum+=partial*double(1<<j);
        }
        D value=sum*scale;
        std::memcpy(out+base,&value,BYTES);
    }
    return 0;
}

ATTR static void delta(double *row,const double *x,double rate) {
    for(int i=0;i<32;i+=lanes) {
        D w,v;
        std::memcpy(&w,row+i,BYTES);
        std::memcpy(&v,x+i,BYTES);
        w+=rate*v;
        std::memcpy(row+i,&w,BYTES);
    }
}
#include "transport.inc"
#include "round58.inc"
}
#undef ISA
#undef BYTES
#undef ATTR
