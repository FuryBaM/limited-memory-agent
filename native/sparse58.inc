namespace sparse58 {
using Round=void(*)(const double*,double,const uint64_t*,uint32_t*);
void scalar(const double *x,double scale,const uint64_t *bits,uint32_t *p) {
    for(int i=0;i<32;i++) {
        double threshold=(((bits[i/16]>>(4*(i%16)))&15)+.5)/16.;
        double z=std::abs(x[i])/scale;
        unsigned q=unsigned(z);
        q=std::min(7u,q+unsigned(z-q>threshold));
        for(int k=0;k<3;k++) p[k]|=((q>>k)&1)<<i;
        p[3]|=uint32_t(x[i]<0)<<i;
    }
}

struct Ops {
    Round quantize;
    decltype(&rest::transport) move;
};
Ops ops(int request) {
    switch(mara_simd_select(request)) {
#if SIMD_X86
    case MARA_AVX2: return {avx2::round58,avx2::transport};
    case MARA_AVX512: return {avx512::round58,avx512::transport};
#elif SIMD_ARM
    case MARA_NEON: return {neon::round58,neon::transport};
#endif
    case MARA_SCALAR: return {scalar,rest::transport};
    default: return {};
    }
}

uint64_t next(uint64_t &x) {
    x^=x>>12;
    x^=x<<25;
    x^=x>>27;
    return x*UINT64_C(2685821657736338717);
}
bool pack(Round fn,const double *x,uint8_t *block,uint64_t &rng) {
    double peak=0;
    for(int i=0;i<32;i++) {
        if(!std::isfinite(x[i])) return false;
        peak=std::max(peak,std::abs(x[i]));
    }
    if(peak>1e6) return false;
    float scale=float(peak/7);
    uint64_t bits[]={next(rng),next(rng)};
    uint32_t planes[4]={};
    if(scale) fn(x,scale,bits,planes);
    std::memcpy(block,&scale,4);
    std::memcpy(block+4,planes,16);
    return true;
}

struct Pool { double incoming,competing,total; int index; };
struct Origin { double v[32]; };

bool read(const uint8_t *p,double *v,MaraSparse &c) {
    ++c.reads;
    if(mara_slice_read(p,32,nullptr,v)) return false;
    rest::bound(v);
    return true;
}
}

int mara_sr4(int request,const double *x,uint8_t *block,uint64_t *rng) {
    auto fn=sparse58::ops(request).quantize;
    return fn && x && block && rng && *rng && sparse58::pack(fn,x,block,*rng) ? 0 : MARA_INVALID;
}

int mara_rest58(int request,int ticks,int n,MaraRhythm *state,MaraSparseRow *rows,
                const double *noise,MaraSparse *control) try {
    using namespace sparse58;
    auto op=ops(request);
    if(!op.move || !state || !control || !control->rng || ticks<1 || ticks>10 ||
       n<0 || n>1000000 || (n && (!rows || !noise)) || control->stride<1 ||
       control->stride>1000000 || control->hold<0 || control->hold>10000) return MARA_INVALID;
    auto &c=*control;
    auto &s=*state;
    c.skipped=c.winners=c.reads=c.writes=s.used=0;
    int speakers=0;
    for(int i=0;i<n;i++) {
        auto &r=rows[i];
        if(r.speaker<0 || r.speaker>=n || r.cue<0 || r.cue>=2*n || r.dest<0 ||
           r.dest>=2*n || r.cooldown<0 || (r.inhibit!=0 && r.inhibit!=1)) return MARA_INVALID;
        speakers=std::max(speakers,r.speaker+1);
        r.won=0;
    }
    std::vector<std::vector<int>> groups(speakers);
    std::vector<uint8_t> active(n);
    std::vector<Pool> pool(2*n);
    std::vector<Origin> inputs;
    for(int t=0;t<ticks;t++) {
        rest::rhythm(s);
        for(auto &g:groups) g.clear();
        std::fill(pool.begin(),pool.end(),Pool{});
        std::fill(active.begin(),active.end(),0);
        inputs.clear();
        // Competition sees only scalar state, never packed planes.
        for(int i=0;i<n;i++) {
            auto &r=rows[i];
            double a=r.inner[1];
            pool[r.dest].incoming+=a;
            pool[r.cue].competing+=a;
            pool[r.speaker].total+=a;
            if(r.cooldown) { ++c.skipped; continue; }
            groups[r.speaker].push_back(i);
        }
        for(auto &g:groups) {
            size_t k=(g.size()+c.stride-1)/c.stride;
            auto score=[&](int i){return rows[i].inner[0]+rows[i].inner[1];};
            if(k<g.size()) std::nth_element(g.begin(),g.begin()+k,g.end(),[&](int a,int b){
                double x=score(a),y=score(b);
                return x==y ? a<b : x>y;
            });
            for(size_t j=0;j<k;j++) {
                int i=g[j];
                active[i]=1;
                auto &id=pool[rows[i].cue].index;
                if(!id) {
                    inputs.push_back(Origin{});
                    id=int(inputs.size());
                }
            }
        }
        // Pool only origins requested by winners, before any in-place writes.
        for(int i=0;i<n;i++) {
            auto &r=rows[i];
            if(r.cooldown) { --r.cooldown; continue; }
            int id=pool[r.dest].index;
            if(!id) continue;
            double v[32];
            if(!read(r.block[0],v,c)) return MARA_INVALID;
            for(int j=0;j<32;j++) inputs[id-1].v[j]+=v[j];
        }
        s.inner_cost=rest::charge(s,rest::integrate<false>(s,rows,n,pool.data(),
                                  n?noise+t*n:nullptr,nullptr,nullptr,active.data()));
        for(auto &v:inputs) rest::bound(v.v);
        double rate=4*s.energy*rest::plastic(s)*s.plasticity*s.spread;
        double burn=0;
        for(int i=0;i<n;i++) {
            if(!active[i]) continue;
            auto &r=rows[i];
            ++c.winners;
            r.won=1;
            r.cooldown=c.hold;
            MaraTransition tmp{};
            if(!r.projection) return MARA_INVALID;
            std::memcpy(tmp.projection,r.projection,sizeof tmp.projection);
            double *fields[]={tmp.origin,tmp.hypothesis,tmp.inhibition};
            for(int k=0;k<2+r.inhibit;k++)
                if(!read(r.block[k],fields[k],c)) return MARA_INVALID;
            double diff[32];
            std::memcpy(diff,tmp.hypothesis,sizeof diff);
            auto pre=inputs[pool[r.cue].index-1].v;
            double growth=rest::dt*rate*r.inner[1]*r.strength;
            op.move(tmp,pre,r.inner[1],growth,1+growth*length32(pre)+rest::dt/45,
                    1-std::exp(-rest::dt/.5),std::exp(-rest::dt/120));
            rest::bound(tmp.hypothesis);
            for(int j=0;j<32;j++) diff[j]-=tmp.hypothesis[j];
            burn+=.025*length32(diff);
            for(int k=0;k<2+r.inhibit;k++) {
                if(!pack(op.quantize,fields[k],r.block[k],c.rng)) return MARA_INVALID;
                ++c.writes;
            }
        }
        s.hypothesis_cost=rest::charge(s,burn);
        s.inner_cost+=s.hypothesis_cost;
    }
    s.used=c.writes*32;
    return 0;
} catch(...) { return MARA_INVALID; }

// Isolated V57-style prototype experiment. No input text or labels in the bank.
int mara_compete58(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                   int learn,MaraSparse *control,int *winner,double *similarity) {
    auto op=sparse58::ops(request);
    if(!op.quantize || n<1 || n>1000000 || !weights || !cooldown || !input ||
       !control || !control->rng || control->hold<0 || !winner || !similarity ||
       (learn!=0 && learn!=1) || std::abs(length32(input)-1.)>1e-8) return MARA_INVALID;
    auto &c=*control;
    c.winners=c.skipped=c.reads=c.writes=0;
    int best=-1;
    double score=-2.;
    for(int i=0;i<n;i++) {
        if(cooldown[i]>0) {
            ++c.skipped;
            cooldown[i]-=learn;
            continue;
        }
        double value=0;
        ++c.reads;
        if(mara_slice_read(weights+20*i,32,input,&value)) return MARA_INVALID;
        if(value>score) { best=i; score=value; }
    }
    *winner=best;
    *similarity=best<0 ? 0 : score;
    c.winners=(best>=0);
    if(!learn || best<0) return 0;
    double v[32];
    auto block=weights+20*best;
    if(!sparse58::read(block,v,c)) return MARA_INVALID;
    double rate=.12+.20*(1-score);
    for(int j=0;j<32;j++) v[j]+=rate*(input[j]-v[j]);
    double scale=std::max(1e-12,length32(v));
    for(double &x:v) x/=scale;
    if(!sparse58::pack(op.quantize,v,block,c.rng)) return MARA_INVALID;
    cooldown[best]=c.hold;
    c.writes=1;
    return 0;
}
