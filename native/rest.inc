static double length32(const double *v) {
    long double sum=0;
    for(int i=0;i<32;i++) sum+=static_cast<long double>(v[i])*v[i];
    return std::sqrt(sum);
}

namespace rest {
constexpr double dt=.1;
using D=double;
constexpr int lanes=1;
#define ATTR
#define BYTES 8
#include "transport.inc"
#undef ATTR
#undef BYTES

void bound(double *v) {
    double norm=length32(v);
    if(norm>1) for(int j=0;j<32;j++) v[j]/=norm;
}

// V48 rhythm. Keep the order of the two metabolic charges.
void rhythm(MaraRhythm &s) {
    double rest=s.adenosine+.18*(1-s.energy)+s.persistence*s.sleep_depth;
    double wake=.98+.65*s.noradrenaline;
    double target=1/(1+std::exp(10*(wake-rest)));
    s.sleep_depth+=(1-std::exp(-1.85*dt))*(target-s.sleep_depth);
    double d=s.sleep_depth, active=1-d;
    s.adenosine+=dt*(.021*active*(1-s.adenosine)-.07*d*s.adenosine);
    s.noradrenaline*=std::exp(-dt*(.29+.4*d));
    s.cortisol*=std::exp(-dt*(.035+.15*d));
    s.serotonin+=(1-std::exp(-.2*dt))*(.5-s.serotonin);
    s.dopamine*=std::exp(-.45*dt);
    s.acetylcholine*=std::exp(-.28*dt);
    s.progress*=std::exp(-.15*dt);
    double recovery=(.041*active+.10*d)*(1-s.energy);
    double demand=.009*active*(1+s.noradrenaline+.4*s.cortisol);
    s.energy=std::clamp(s.energy+dt*(recovery-demand),0.,1.);
}

double plastic(const MaraRhythm &s) {
    return s.enabled ? 1+.8*s.acetylcholine+.35*s.noradrenaline+.2*std::abs(s.dopamine)
                        -.45*s.adenosine-.3*s.cortisol : 1.;
}

double charge(MaraRhythm &s,double burn) {
    double cost=s.energy*(1-std::exp(-burn));
    s.energy-=cost;
    s.adenosine+=.16*cost*(1-s.adenosine);
    return cost;
}

struct Pool {
    double incoming, competing, total, origin[32];
};

struct Activity { double v[4]; };

template<bool Double, class Row, class Totals>
double integrate(MaraRhythm &s, Row *rows,int n,Totals *p,const double *noise,
                 const Activity *src,Activity *dst,const uint8_t *winners=nullptr) {
    double d=s.sleep_depth;
    double attention=s.enabled ? 1+.8*s.acetylcholine-.3*s.adenosine : 1.;
    double gain=s.energy*(.85+.15*attention+.2*d);
    double eta=s.plasticity*plastic(s)*(.09+.23*d);
    double burn=0;
    s.conflict=0;
    for(int i=0;i<n;i++) {
        auto &r=rows[i];
        const auto &[pulse,a,fatigue,f]=Double ? src[i].v : r.inner;
        double pre=std::tanh(p[r.cue].incoming), rivals=p[r.cue].competing-a;
        s.conflict+=a*rivals;
        double inhibition=.16*(p[r.speaker].total-a)+.7*rivals+1.4*fatigue;
        double w=r.strength*(1+.6*f);
        double replay=s.replay*d*(.16+.27*w+.11*r.salience);
        double stim=2*pulse+s.spread*2.6*w*pre+(.55+.35*r.strength)*a+
                    .12*r.salience+replay+noise[i]*(1+d);
        double target=.5+.5*std::tanh(4*(gain*stim-inhibition-.64));
        double delta=dt*eta*(s.spread*pre*a*(1-f)-.14*f);
        if(winners) delta*=winners[i];
        auto &out=Double ? dst[i].v : r.inner;
        out[2]=fatigue+(1-std::exp(-dt/1.6))*(a-fatigue);
        out[0]=pulse*std::exp(-dt/.35);
        out[1]=a+(1-std::exp(-dt/.34))*(target-a);
        out[3]=f+delta;
        burn+=dt*.012*std::pow(out[1],2.)+.035*std::abs(delta);
    }
    return burn;
}

// Round bounded binary64 directly to binary16, including subnormals.
void half(double &v,uint8_t *out) {
    int e=0;
    double m=std::frexp(std::abs(v),&e);
    int bias=v==0 ? 0 : std::max(0,e+13);
    int q=int(std::nearbyint(std::ldexp(m,e+24-bias)));
    uint16_t bits=(std::signbit(v)?32768:0)+bias*1024+q;
    std::memcpy(out,&bits,2);
    v=std::copysign(std::ldexp(double(q),bias-24),v);
}

bool store(MaraRhythm &s,MaraTransition &r,int bits,const double *draws) {
    double *fields[]={r.origin,r.hypothesis,r.inhibition};
    for(int k=0;k<2+r.inhibit;k++) {
        auto v=fields[k];
        if(bits==16) {
            for(int j=0;j<32;j++) half(v[j],r.blocks[k]+2*j);
        } else {
            int used=0;
            if(mara_slice_pack(v,32,draws?draws+s.used:nullptr,r.blocks[k],&used) ||
               mara_slice_read(r.blocks[k],32,nullptr,v)) return false;
            s.used+=used;
        }
        bound(v);
    }
    return true;
}
}

template<bool Double, bool Blocked>
static int run_rest(int request,int ticks,int n,int bits,MaraRhythm *state,MaraTransition *rows,
              const double *noise,const double *draws) try {
    using namespace rest;
    if(!state || ticks<1 || ticks>10 || n<0 || n>1000000 || (n && (!rows || !noise))
       || (bits!=4 && bits!=16) || (bits==16 && draws)) return MARA_INVALID;
    auto move=transport;
    switch(mara_simd_select(request)) {
#if SIMD_X86
    case MARA_AVX2: move=avx2::transport; break;
    case MARA_AVX512: move=avx512::transport; break;
#elif SIMD_ARM
    case MARA_NEON: move=neon::transport; break;
#endif
    case MARA_SCALAR: break;
    default: return MARA_INVALID;
    }
    for(int i=0;i<n;i++) {
        auto &r=rows[i];
        if(r.cue<0 || r.cue>=2*n || r.dest<0 || r.dest>=2*n || r.speaker<0 ||
           r.speaker>=n || (r.inhibit!=0 && r.inhibit!=1)) return MARA_INVALID;
    }
    auto &s=*state;
    s.used=0;
    std::vector<Pool> pool(2*n);
    // Transition metadata and projections stay resident. Vector writes are
    // already independent after pooling, so only the four recurrent scalars
    // need a second bank for the ping-pong experiment.
    std::vector<Activity> banks(Double ? 2*n : 0);
    Activity *src=banks.data(), *dst=Double && n ? src+n : nullptr;
    if constexpr(Double)
        for(int i=0;i<n;i++) std::memcpy(src[i].v,rows[i].inner,sizeof src[i].v);
    for(int t=0;t<ticks;t++) {
        rhythm(s);
        std::fill(pool.begin(),pool.end(),Pool{});
        for(int i=0;i<n;i++) {
            auto &r=rows[i];
            double a=Double ? src[i].v[1] : r.inner[1];
            pool[r.dest].incoming+=a;
            pool[r.cue].competing+=a;
            pool[r.speaker].total+=a;
            for(int j=0;j<32;j++) pool[r.dest].origin[j]+=r.origin[j];
        }
        s.inner_cost=charge(s,integrate<Double>(s,rows,n,pool.data(),n?noise+t*n:nullptr,src,dst));
        if constexpr(Double) std::swap(src,dst);
        double rate=4*s.energy*plastic(s)*s.plasticity*s.spread;
        double burn=0;
        // Gather irregular reads before streaming contiguous transitions.
        // 16 rows + 4 KiB scratch fit in a typical 32 KiB L1 data cache.
        constexpr int tile=Blocked ? 16 : 1;
        alignas(64) double pre[tile][32];
        for(int base=0;base<n;base+=tile) {
            int count=std::min(tile,n-base);
            for(int j=0;j<count;j++) {
                std::memcpy(pre[j],pool[rows[base+j].cue].origin,sizeof pre[j]);
                bound(pre[j]);
            }
            for(int j=0;j<count;j++) {
                int i=base+j;
                auto &r=rows[i];
                double a=Double ? src[i].v[1] : r.inner[1];
                double diff[32];
                std::memcpy(diff,r.hypothesis,sizeof diff);
                double growth=dt*rate*a*r.strength;
                move(r,pre[j],a,growth,1+growth*length32(pre[j])+dt/45,
                     1-std::exp(-dt/.5),std::exp(-dt/120));
                bound(r.hypothesis);
                for(int k=0;k<32;k++) diff[k]-=r.hypothesis[k];
                burn+=.025*length32(diff);
            }
            for(int j=0;j<count;j++)
                if(!store(s,rows[base+j],bits,draws)) return MARA_INVALID;
        }
        s.hypothesis_cost=charge(s,burn);
        s.inner_cost+=s.hypothesis_cost;
    }
    if constexpr(Double)
        for(int i=0;i<n;i++) std::memcpy(rows[i].inner,src[i].v,sizeof src[i].v);
    return 0;
} catch(...) { return MARA_INVALID; }

int mara_rest(int request,int ticks,int n,int bits,MaraRhythm *state,MaraTransition *rows,
              const double *noise,const double *draws) {
    return run_rest<false,false>(request,ticks,n,bits,state,rows,noise,draws);
}

int mara_rest57(int request,int ticks,int n,int bits,MaraRhythm *state,MaraTransition *rows,
                const double *noise,const double *draws,int layout) {
    using Run=decltype(&mara_rest);
    static const Run run[]={mara_rest,run_rest<true,false>,run_rest<false,true>,run_rest<true,true>};
    if(layout<0 || layout>3) return MARA_INVALID;
    return run[layout](request,ticks,n,bits,state,rows,noise,draws);
}
