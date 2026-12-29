#include <algorithm>
#include <vector>
static double length32(const double *v);
#include "mara_c_api.h"
#include <cmath>
#include <cstring>

namespace {
using U=uint64_t;
int64_t scalar_cycle(size_t start,size_t end,size_t words,U *w,const U *x,const U *gate) {
    int64_t total=0;
    for(size_t k=start;k<end;k++) {
        U a[4], b[4];
        for(int j=0;j<4;j++) {
            a[j]=w[j*words+k];
            b[j]=x[j*words+k];
        }
        mara_slice_update(a,gate[k],gate[words+k]);
        for(int j=0;j<4;j++) w[j*words+k]=a[j];
        int64_t term=0;
        mara_slice_dot(a,b,&term);
        total+=term;
    }
    return total;
}
}

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SIMD_X86 1
#define ISA avx2
#define BYTES 32
#define ATTR __attribute__((target("avx2")))
#include "simd_impl.inc"
#define ISA avx512
#define BYTES 64
#define ATTR __attribute__((target("avx512f,avx512vpopcntdq")))
#include "simd_impl.inc"
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define SIMD_ARM 1
#define ISA neon
#define BYTES 16
#define ATTR
#include "simd_impl.inc"
#endif

namespace {
int best() {
#if SIMD_X86
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vpopcntdq")) return MARA_AVX512;
    if (__builtin_cpu_supports("avx2")) return MARA_AVX2;
#elif SIMD_ARM
    return MARA_NEON;
#endif
    return MARA_SCALAR;
}
void scalar_delta(double *w,const double *x,double r) {
    for(int i=0;i<32;i++) w[i]+=r*x[i];
}
}
int mara_simd_select(int request) {
    static const int cpu=best();
    if(request==MARA_AUTO) return cpu;
    if(request==MARA_SCALAR || request==cpu) return request;
#if SIMD_X86
    if(request==MARA_AVX2 && __builtin_cpu_supports("avx2")) return request;
#endif
    return MARA_INVALID;
}

int mara_simd_cycle(int request,int64_t n,U *w,const U *x,const U *gate,int64_t *out) {
    int mode=mara_simd_select(request);
    if(mode<0 || n<1 || n>INT32_MAX || !w || !x || !gate || !out) return MARA_INVALID;
    size_t words=(n+63)/64, full=n/64;
    for(size_t i=0;i<words;i++) if(gate[i]&gate[i+words]) return MARA_INVALID;
    int64_t sum=0;
    switch(mode) {
#if SIMD_X86
    case MARA_AVX2: sum=avx2::cycle(full,words,w,x,gate); break;
    case MARA_AVX512: sum=avx512::cycle(full,words,w,x,gate); break;
#elif SIMD_ARM
    case MARA_NEON: sum=neon::cycle(full,words,w,x,gate); break;
#endif
    default: sum=scalar_cycle(0,full,words,w,x,gate);
    }
    if(n%64) {
        U mask=(U(1)<<(n%64))-1;
        U a[4],b[4];
        for(int j=0;j<4;j++) {
            a[j]=w[j*words+full]&mask;
            b[j]=x[j*words+full]&mask;
        }
        mara_slice_update(a,gate[full]&mask,gate[words+full]&mask);
        for(int j=0;j<4;j++) w[j*words+full]=a[j];
        int64_t tail=0;
        mara_slice_dot(a,b,&tail);
        sum+=tail;
    }
    *out=sum;
    return 0;
}

int mara_simd_project(int request,const uint8_t *matrix,const double *x,double *out) {
    if(!matrix || !x || !out) return MARA_INVALID;
    switch(mara_simd_select(request)) {
#if SIMD_X86
    case MARA_AVX2: return avx2::project(matrix,x,out);
    case MARA_AVX512: return avx512::project(matrix,x,out);
#elif SIMD_ARM
    case MARA_NEON: return neon::project(matrix,x,out);
#endif
    case MARA_SCALAR: return mara_slice_read(matrix,1024,x,out);
    default: return MARA_INVALID;
    }
}

// Only the current pair of rows is materialized. Leave the other planes resident.
int mara_simd_adjust(int request,const uint8_t *matrix,const double *x,
                     const double *delta,double rate,uint8_t *out, const double *draws,int *count) {
    if(!matrix || !x || !delta || !out || !count || !std::isfinite(rate)) return MARA_INVALID;
    *count=0;
    auto add=scalar_delta;
    switch(mara_simd_select(request)) {
#if SIMD_X86
    case MARA_AVX2: add=avx2::delta; break;
    case MARA_AVX512: add=avx512::delta; break;
#elif SIMD_ARM
    case MARA_NEON: add=neon::delta; break;
#endif
    case MARA_SCALAR: break;
    default: return MARA_INVALID;
    }
    for(int r=0;r<32;r+=2) {
        double pair[64];
        int used=0;
        if(mara_slice_read(matrix+20*r,64,nullptr,pair)) return MARA_INVALID;
        add(pair,x,rate*delta[r]);
        add(pair+32,x,rate*delta[r+1]);
        if(mara_slice_pack(pair,64,draws ? draws+*count : nullptr,out+20*r,&used)) return MARA_INVALID;
        *count+=used;
    }
    return 0;
}
#include "rest.inc"
#include "sparse58.inc"
#include "packed59.inc"
#include "context60.inc"
#include "links62.inc"
#include "noise64.inc"
