// Hardware input is optional. Never invoke RDSEED without the CPUID bit.
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
__attribute__((target("rdseed")))
static int read_seed64(uint64_t *words,int n) {
    for(int i=0;i<n;i++) {
        unsigned long long x;
        int tries=64;
        while(!_rdseed64_step(&x)) {
            if(!--tries) return i;
            _mm_pause();
        }
        words[i]=x;
    }
    return n;
}
#endif

int mara_entropy64(uint64_t *words,int count) {
    if(!words || count<1) return 0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    unsigned a,b,c,d;
    if(__get_cpuid_count(7,0,&a,&b,&c,&d) && (b&(1u<<18)))
        return read_seed64(words,count);
#endif
    return 0;
}

int mara_links64_idle(MaraLinks62 *s,MaraStability63 *m,int ticks,const float *depth,
    MaraNoise64 *noise,float amplitude,const float *gain,const uint64_t *entropy,int words,float *activity) {
    if(!s || !m || !s->rng || !noise || !noise->rng || noise->phase>=64 ||
       ticks<0 || !(amplitude>=0 && amplitude<=1) || words<0) return MARA_INVALID;
    int needed=(ticks+((noise->phase+63)%64))/64;
    if(words!=(entropy?needed:0)) return MARA_INVALID;
    for(int t=0;t<ticks;t++) {
        if(depth && !(depth[t]>=0 && depth[t]<=1)) return MARA_INVALID;
        if(gain && !(gain[t]>=0 && gain[t]<=1)) return MARA_INVALID;
    }
    int cursor=0;
    for(int t=0;t<ticks;t++) {
        links62::spread(*s,s->activity,s->activity);
        for(float &v:s->trace) v*=.96f;
        stability63::age(*s,m,depth?depth[t]:0);
        if(entropy && !noise->phase) {
            noise->rng^=entropy[cursor++];
            if(!noise->rng) noise->rng=1;
        }
        noise->phase=(noise->phase+1)%64;
        uint64_t bits=sparse58::next(noise->rng);
        float scale=amplitude*(gain?gain[t]:1.f)/127.5f;
        for(int j=0;j<8;j++) {
            float v=s->activity[j]+scale*(float(bits&255)-127.5f);
            s->activity[j]=std::clamp(v,-1.f,1.f);
            bits>>=8;
        }
        if(activity) std::copy_n(s->activity,8,activity+size_t(t)*8);
    }
    return 0;
}
