namespace NS {
#if WIDTH==1
using F=float;
using I=int;
#else
using F=float __attribute__((vector_size(WIDTH*4)));
using I=int __attribute__((vector_size(WIDTH*4)));
#endif

// [7/6] Pade on [-5,5], clipped to the physical range.
TARGET static inline F pade(F x) {
    x=x>5.f ? 5.f : x;
    x=x< -5.f ? -5.f : x;
    F z=x*x;
    F y=x*(135135.f+z*(17325.f+z*(378.f+z)))/
            (135135.f+z*(62370.f+z*(3150.f+28.f*z)));
    y=y>1.f ? 1.f : y;
    return y< -1.f ? -1.f : y;
}
TARGET static void squash(const float *x,float *y) {
    F v;
    std::memcpy(&v,x,sizeof v);
    v=pade(v);
    std::memcpy(y,&v,sizeof v);
}

TARGET static void encode(const float *x,float scale,uint64_t lo,uint64_t hi,uint8_t *out,bool stochastic) {
    uint8_t code[32];
    for(int i=0;i<32;i+=WIDTH) {
        uint64_t word=i<16 ? lo : hi;
#if WIDTH==1
        float z=std::abs(x[i])/scale;
        float t=stochastic ? (((word>>(4*(i%16)))&15)+.5f)/16 : .5f;
        int q=int(z);
        code[i]=std::min(7,q+int(z-q>t))+(x[i]<0)*8;
#else
        F v,t;
        std::memcpy(&v,x+i,sizeof v);
        for(int j=0;j<WIDTH;j++) t[j]=stochastic ? (((word>>(4*((i+j)%16)))&15)+.5f)/16 : .5f;
        F z=(v<0.f ? -v : v)/scale;
        I q=__builtin_convertvector(z,I);
        q-=z-__builtin_convertvector(q,F)>t;
        q=(q>7 ? 7 : q)|((v<0.f)&8);
        using Bytes=uint8_t __attribute__((vector_size(WIDTH)));
        Bytes b=__builtin_convertvector(q,Bytes);
        std::memcpy(code+i,&b,WIDTH);
#endif
    }
#if WIDTH>=8
    auto q=_mm256_loadu_si256((const __m256i*)code);
    auto pairs=_mm256_maddubs_epi16(q,_mm256_set1_epi16(0x1001));
    _mm_storeu_si128((__m128i*)out,_mm_packus_epi16(_mm256_castsi256_si128(pairs),
                                                    _mm256_extracti128_si256(pairs,1)));
#else
    for(int i=0;i<16;i++) out[i]=code[2*i]|(code[2*i+1]<<4);
#endif
}

TARGET static void step(MaraSparseRow *rows,int n,const Pool *pool,const double *noise,
                        const uint8_t *active,float gain,float eta,float spread,float replay,
                        float depth,float &burn,float &conflict) {
    for(int i=0;i<n;i+=WIDTH) {
        const int count=std::min(WIDTH,n-i);
        struct Batch { float pulse[WIDTH],a[WIDTH],fatigue[WIDTH],f[WIDTH],s[WIDTH],
            sal[WIDTH],incoming[WIDTH],rival[WIDTH],others[WIDTH],jitter[WIDTH],mask[WIDTH]; };
        Batch b;
        if(count!=WIDTH) b={};
        for(int j=0;j<count;j++) {
            auto &r=rows[i+j];
            b.pulse[j]=r.inner[0]; b.a[j]=r.inner[1]; b.fatigue[j]=r.inner[2]; b.f[j]=r.inner[3];
            b.s[j]=r.strength; b.sal[j]=r.salience;
            b.incoming[j]=pool[r.cue].incoming;
            b.rival[j]=pool[r.cue].competing-b.a[j];
            b.others[j]=pool[r.speaker].total-b.a[j];
            b.jitter[j]=noise[i+j]; b.mask[j]=active[i+j];
        }
#define LOAD59(name) F name; std::memcpy(&name,b.name,sizeof(F))
        LOAD59(pulse); LOAD59(a); LOAD59(fatigue); LOAD59(f); LOAD59(s); LOAD59(sal);
        LOAD59(incoming); LOAD59(rival); LOAD59(others); LOAD59(jitter); LOAD59(mask);
#undef LOAD59
        F pre=pade(incoming);
        F w=s*(1.f+.6f*f);
        F stim=2.f*pulse+spread*2.6f*w*pre+(.55f+.35f*s)*a+.12f*sal+
               replay*depth*(.16f+.27f*w+.11f*sal)+jitter*(1.f+depth);
        F inhibit=.16f*others+.7f*rival+1.4f*fatigue;
        F target=.5f+.5f*pade(4.f*(gain*stim-inhibit-.64f));
        F delta=.1f*eta*(spread*pre*a*(1.f-f)-.14f*f)*mask;
        F next=a+float(1-std::exp(-.1/.34))*(target-a);
        F adapt=fatigue+float(1-std::exp(-.1/1.6))*(a-fatigue);
        float u[WIDTH],v[WIDTH],d[WIDTH];
        std::memcpy(u,&next,sizeof next);
        std::memcpy(v,&adapt,sizeof adapt);
        std::memcpy(d,&delta,sizeof delta);
        for(int j=0;j<count;j++) {
            auto &r=rows[i+j];
            r.inner[0]=b.pulse[j]*float(std::exp(-.1/.35));
            r.inner[1]=u[j]; r.inner[2]=v[j]; r.inner[3]=b.f[j]+d[j];
            burn+=.0012f*u[j]*u[j]+.035f*std::abs(d[j]);
            conflict+=b.a[j]*b.rival[j];
        }
    }
}
}
#undef WIDTH
#undef TARGET
#undef NS
