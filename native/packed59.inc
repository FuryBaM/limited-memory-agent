// V59. Persistent sign-magnitude nibbles, no binary64 weight scratch.
namespace packed59 {
struct Vec { float x[32]; };
struct Pool { float incoming,competing,total; int slot; };
struct Candidate { float score; int id; };
struct Ops {
    void (*decode)(const uint8_t*,int8_t*,int&);
    int (*dot)(const int8_t*,const int8_t*);
    void (*encode)(const float*,float,uint64_t,uint64_t,uint8_t*,bool);
    void (*squash)(const float*,float*);
    void (*step)(MaraSparseRow*,int,const Pool*,const double*,const uint8_t*,float,float,
                 float,float,float,float&,float&);
    int width;
};

static void unpack(const uint8_t *src,int8_t *q,int &sq) {
    sq=0;
    for(int j=0;j<32;j++) {
        int v=(src[j/2]>>((j%2)*4))&15;
        q[j]=(v&8)?-(v&7):(v&7);
        sq+=q[j]*q[j];
    }
}
static int dot8(const int8_t *a,const int8_t *b) {
    int s=0;
    for(int i=0;i<32;i++) s+=a[i]*b[i];
    return s;
}

#if SIMD_X86
__attribute__((target("avx2")))
static void unpack_x86(const uint8_t *src,int8_t *q,int &sq) {
    auto bytes=_mm_loadu_si128((const __m128i*)src);
    auto mask=_mm_set1_epi8(15);
    auto lo=_mm_and_si128(bytes,mask);
    auto hi=_mm_and_si128(_mm_srli_epi16(bytes,4),mask);
    auto idx=_mm256_set_m128i(_mm_unpackhi_epi8(lo,hi),_mm_unpacklo_epi8(lo,hi));
    auto lut=_mm_setr_epi8(0,1,2,3,4,5,6,7,0,-1,-2,-3,-4,-5,-6,-7);
    auto squares=_mm_setr_epi8(0,1,4,9,16,25,36,49,0,1,4,9,16,25,36,49);
    _mm256_storeu_si256((__m256i*)q,_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(lut),idx));
    auto s=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(squares),idx);
    auto sums=_mm256_sad_epu8(s,_mm256_setzero_si256());
    auto half=_mm_add_epi64(_mm256_castsi256_si128(sums),_mm256_extracti128_si256(sums,1));
    sq=_mm_cvtsi128_si32(_mm_add_epi64(half,_mm_srli_si128(half,8)));
}

__attribute__((target("avx2")))
static int dot_x86(const int8_t *a,const int8_t *b) {
    auto x=_mm256_loadu_si256((const __m256i*)a);
    auto y=_mm256_loadu_si256((const __m256i*)b);
    auto pairs=_mm256_maddubs_epi16(_mm256_abs_epi8(x),_mm256_sign_epi8(y,x));
    auto sums=_mm256_madd_epi16(pairs,_mm256_set1_epi16(1));
    auto h=_mm_add_epi32(_mm256_castsi256_si128(sums),_mm256_extracti128_si256(sums,1));
    h=_mm_hadd_epi32(h,h);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(h,h));
}
#endif

#define WIDTH 1
#define TARGET
#define NS plain
#include "fp59.inc"
#if SIMD_X86
#define WIDTH 8
#define TARGET __attribute__((target("avx2")))
#define NS wide
#include "fp59.inc"
#define WIDTH 16
#define TARGET __attribute__((target("avx512f,avx2")))
#define NS widest
#include "fp59.inc"
#elif SIMD_ARM
#define WIDTH 4
#define TARGET
#define NS arm
#include "fp59.inc"
#endif

static Ops select_ops(int isa) {
    switch(mara_simd_select(isa)) {
    case MARA_SCALAR: return {unpack,dot8,plain::encode,plain::squash,plain::step,1};
#if SIMD_X86
    case MARA_AVX2: return {unpack_x86,dot_x86,wide::encode,wide::squash,wide::step,8};
    case MARA_AVX512: return {unpack_x86,dot_x86,widest::encode,widest::squash,widest::step,16};
#elif SIMD_ARM
    case MARA_NEON: return {unpack,dot8,arm::encode,arm::squash,arm::step,4};
#endif
    default: return {};
    }
}

static float norm(const Vec &v) {
    float a=0,b=0,c=0,d=0;
    for(int j=0;j<32;j+=4) {
        a+=v.x[j]*v.x[j]; b+=v.x[j+1]*v.x[j+1];
        c+=v.x[j+2]*v.x[j+2]; d+=v.x[j+3]*v.x[j+3];
    }
    return std::sqrt((a+b)+(c+d));
}
static float bound(Vec &v) {
    float mag=norm(v);
    if(mag<=1) return mag;
    for(float &x:v.x) x/=mag;
    return 1;
}
static float decode(const Ops &op,const uint8_t *block,int8_t *q) {
    if(!block) return -1;
    float scale;
    std::memcpy(&scale,block,4);
    if(!std::isfinite(scale) || scale<0) return -1;
    int sq;
    op.decode(block+4,q,sq);
    float mag=scale*std::sqrt(float(sq));
    return mag>1 ? 1/std::sqrt(float(sq)) : scale;
}
static bool read(const Ops &op,const uint8_t *block,Vec &v,bool add=false) {
    int8_t q[32];
    float scale=decode(op,block,q);
    if(scale<0) return false;
    if(add) for(int j=0;j<32;j++) v.x[j]+=scale*q[j];
    else for(int j=0;j<32;j++) v.x[j]=scale*q[j];
    return true;
}
static bool write(const Ops &op,const Vec &v,uint8_t *block,MaraSparse &c,bool stochastic=true) {
    float peak=0;
    for(float x:v.x) {
        if(!std::isfinite(x)) return false;
        peak=std::max(peak,std::abs(x));
    }
    float scale=peak/7;
    std::memcpy(block,&scale,4);
    auto lo=stochastic ? sparse58::next(c.rng) : 0;
    auto hi=stochastic ? sparse58::next(c.rng) : 0;
    if(scale) op.encode(v.x,scale,lo,hi,block+4,stochastic);
    else std::memset(block+4,0,16);
    ++c.writes;
    return true;
}
}

int mara_convert59(int n,uint8_t *blocks,int to_nibbles) {
    if(n<0 || (n && !blocks) || (to_nibbles!=0 && to_nibbles!=1)) return MARA_INVALID;
    for(int k=0;k<n;k++,blocks+=20) {
        uint32_t planes[4]={};
        uint8_t bytes[16]={};
        if(to_nibbles) std::memcpy(planes,blocks+4,16);
        else std::memcpy(bytes,blocks+4,16);
        for(int i=0;i<32;i++) for(int b=0;b<4;b++) {
            int shift=(i%2)*4+b;
            if(to_nibbles) bytes[i/2]|=((planes[b]>>i)&1)<<shift;
            else planes[b]|=uint32_t((bytes[i/2]>>shift)&1)<<i;
        }
        if(to_nibbles) std::memcpy(blocks+4,bytes,16);
        else std::memcpy(blocks+4,planes,16);
    }
    return 0;
}

int mara_tanh59(int request,int n,const float *x,float *y) {
    auto op=packed59::select_ops(request);
    if(!op.width || !x || !y || n<0) return MARA_INVALID;
    int i=0;
    for(;i<=n-op.width;i+=op.width) op.squash(x+i,y+i);
    for(;i<n;i++) y[i]=packed59::plain::pade(x[i]);
    return 0;
}

int mara_rest64(int request,int ticks,int n,MaraRhythm *state,MaraSparseRow *rows,
                const double *noise,MaraSparse *control,int flags,float *depth,float *level) try {
    using namespace packed59;
    auto op=select_ops(request);
    if(!op.width || !state || !control || !control->rng || flags<0 || flags>3 ||
       ticks<1 || ticks>10 || n<0 || n>1000000 || (n && (!rows || !noise)) ||
       control->stride<1 || control->stride>1000000 || control->hold<0 ||
       control->hold>10000) return MARA_INVALID;
    auto &c=*control;
    auto &s=*state;
    c.skipped=c.winners=c.reads=c.writes=s.used=0;
    int speakers=0,nodes=0;
    for(int i=0;i<n;i++) {
        auto &r=rows[i];
        if(r.speaker<0 || r.speaker>=n || r.cue<0 || r.cue>=2*n || r.dest<0 ||
           r.dest>=2*n || r.cooldown<0 || (r.inhibit!=0 && r.inhibit!=1)) return MARA_INVALID;
        speakers=std::max(speakers,r.speaker+1);
        nodes=std::max(nodes,1+std::max(r.cue,r.dest));
        r.won=0;
    }
    std::vector<std::vector<Candidate>> groups(speakers);
    std::vector<Pool> pool(std::max(nodes,speakers));
    std::vector<uint8_t> active(n);
    std::vector<int> winners, cooling;
    // A bit per row gives an ordered winner list without sorting their IDs.
    std::vector<uint64_t> mask((n+63)/64);
    std::vector<Vec> inputs;
    // Cached fan-in. Preserve row order for deterministic vector addition.
    std::vector<int> head(nodes,-1),link(n);
    for(int i=n-1;i>=0;i--) {
        int id=rows[i].dest;
        link[i]=head[id];
        head[id]=i;
    }
    for(int t=0;t<ticks;t++) {
        rest::rhythm(s);
        if(depth) depth[t]=float(s.sleep_depth);
        if(level) level[t]=float(s.energy*(.35+.65*s.sleep_depth)/
                                 (1+s.adenosine+s.cortisol));
        for(auto &g:groups) g.clear();
        std::fill(pool.begin(),pool.end(),Pool{});
        for(int i:winners) active[i]=0;
        inputs.clear();
        winners.clear();
        cooling.clear();
        // Every row still feels fatigue, noise and replay, even in silence.
        for(int i=0;i<n;i++) {
            auto &r=rows[i];
            float a=r.inner[1];
            pool[r.dest].incoming+=a;
            pool[r.cue].competing+=a;
            pool[r.speaker].total+=a;
            if(r.cooldown) { cooling.push_back(i); ++c.skipped; continue; }
            float score=float(r.inner[0])+a;
            if((flags&2) && score==0) continue;
            groups[r.speaker].push_back({score,i});
        }
        for(auto &g:groups) {
            size_t k=(g.size()+c.stride-1)/c.stride;
            if(k<g.size()) std::nth_element(g.begin(),g.begin()+k,g.end(),[](Candidate a,Candidate b){
                return a.score==b.score ? a.id<b.id : a.score>b.score;
            });
            for(size_t j=0;j<k;j++) {
                int i=g[j].id;
                active[i]=1;
                mask[i/64]|=uint64_t(1)<<(i%64);
                auto &id=pool[rows[i].cue].slot;
                if(id) continue;
                inputs.push_back(Vec{});
                id=int(inputs.size());
                for(int src=head[rows[i].cue];src>=0;src=link[src]) {
                    if(rows[src].cooldown) continue;
                    ++c.reads;
                    if(!read(op,rows[src].block[0],inputs.back(),true)) return MARA_INVALID;
                }
                bound(inputs.back());
            }
        }
        // Random words are consumed in global row order.
        for(size_t j=0;j<mask.size();j++) {
            for(uint64_t m=mask[j];m;m&=m-1) {
#if defined(__GNUC__) || defined(__clang__)
                int bit=__builtin_ctzll(m);
#else
                int bit=0;
                while(((m>>bit)&1)==0) ++bit;
#endif
                winners.push_back(int(j*64)+bit);
            }
            mask[j]=0;
        }
        for(int i:cooling) --rows[i].cooldown;
        const double *jitter=n?noise+t*n:nullptr;
        if(flags&1) {
            float d=s.sleep_depth;
            float attention=s.enabled ? 1+.8*s.acetylcholine-.3*s.adenosine : 1.;
            float gain=s.energy*(.85+.15*attention+.2*d);
            float eta=s.plasticity*rest::plastic(s)*(.09+.23*d);
            float cost=0,conflict=0;
            op.step(rows,n,pool.data(),jitter,active.data(),gain,eta,s.spread,s.replay,d,cost,conflict);
            s.conflict=conflict;
            s.inner_cost=rest::charge(s,cost);
        } else {
            s.inner_cost=rest::charge(s,rest::integrate<false>(s,rows,n,pool.data(),
                                      jitter,nullptr,nullptr,active.data()));
        }
        float rate=4*s.energy*rest::plastic(s)*s.plasticity*s.spread;
        float burn=0;
        for(int i:winners) {
            auto &r=rows[i];
            ++c.winners;
            r.won=1;
            r.cooldown=c.hold;
            if(!r.projection) return MARA_INVALID;
            Vec v[3],drive,diff;
            for(int k=0;k<2+r.inhibit;k++) {
                ++c.reads;
                if(!read(op,r.block[k],v[k])) return MARA_INVALID;
            }
            const auto &pre=inputs[pool[r.cue].slot-1];
            float a=r.inner[1],growth=.1f*rate*a*float(r.strength);
            float scale=1+growth*norm(pre)+.1f/45;
            for(int j=0;j<32;j++) drive.x[j]=.55f*float(r.projection[j])+.85f*pre.x[j];
            bound(drive);
            diff=v[1];
            for(int j=0;j<32;j++) {
                v[0].x[j]+=float(1-std::exp(-.2))*(a*drive.x[j]-v[0].x[j]);
                v[1].x[j]=(v[1].x[j]+growth*pre.x[j])/scale;
            }
            if(r.inhibit) for(float &x:v[2].x) x*=float(std::exp(-.1/120));
            bound(v[1]);
            for(int j=0;j<32;j++) diff.x[j]-=v[1].x[j];
            burn+=.025f*norm(diff);
            for(int k=0;k<2+r.inhibit;k++)
                if(!write(op,v[k],r.block[k],c)) return MARA_INVALID;
        }
        s.hypothesis_cost=rest::charge(s,burn);
        s.inner_cost+=s.hypothesis_cost;
    }
    s.used=c.writes*32;
    return 0;
} catch(...) { return MARA_INVALID; }

static int compete_packed(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                   int learn,MaraSparse *control,int *winner,double *similarity,const MaraExcitation61 *state,
                   const float *drive=nullptr) {
    using namespace packed59;
    auto op=select_ops(request);
    if(!op.width || n<1 || n>1000000 || !weights || !cooldown || !input || !winner ||
       !similarity || !control || !control->rng || control->hold<0 || (learn!=0 && learn!=1))
        return MARA_INVALID;
    float peak=0;
    for(int j=0;j<32;j++) {
        if(!std::isfinite(input[j]) || std::abs(input[j])>1.001) return MARA_INVALID;
        peak=std::max(peak,std::abs(float(input[j])));
    }
    if(peak<1e-8f) return MARA_INVALID;
    int8_t query[32];
    float unit=peak/127;
    for(int j=0;j<32;j++) query[j]=int8_t(std::round(float(input[j])/unit));
    auto &c=*control;
    c.winners=c.skipped=c.reads=c.writes=0;
    int best=-1;
    float score=-2,best_rank=-3;
    for(int i=0;i<n;i++) {
        if(cooldown[i]>0) { ++c.skipped; cooldown[i]-=learn; continue; }
        int8_t q[32];
        ++c.reads;
        float scale=decode(op,weights+20*i,q);
        if(scale<0) return MARA_INVALID;
        float dot=op.dot(q,query)*scale*unit;
        // Modulate positive excitation only. Preserve raw evidence for learning.
        float rank=dot;
        if(state) {
            float gain=(1+1.6f*state[i].facilitation)/(1+1.5f*state[i].fatigue);
            rank+=std::max(0.f,dot)*(gain-1);
        }
        if(drive) rank+=drive[i];
        if(rank>best_rank) { best=i; best_rank=rank; score=dot; }
    }
    *winner=best;
    *similarity=best<0 ? 0 : std::clamp(score,-1.f,1.f);
    c.winners=best>=0;
    if(!learn || best<0) return 0;
    Vec v;
    ++c.reads;
    auto p=weights+20*best;
    if(!read(op,p,v)) return MARA_INVALID;
    float rate=.12f+.20f*(1-float(*similarity));
    for(int j=0;j<32;j++) v.x[j]+=rate*(float(input[j])-v.x[j]);
    float mag=std::max(1e-12f,norm(v));
    for(auto &x:v.x) x/=mag;
    cooldown[best]=c.hold;
    return write(op,v,p,c) ? 0 : MARA_INVALID;
}

int mara_compete59(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                   int learn,MaraSparse *control,int *winner,double *similarity) {
    return compete_packed(request,n,weights,cooldown,input,learn,control,winner,similarity,nullptr);
}

int mara_rest59(int request,int ticks,int n,MaraRhythm *state,MaraSparseRow *rows,
                const double *noise,MaraSparse *control,int flags) {
    return mara_rest63(request,ticks,n,state,rows,noise,control,flags,nullptr);
}

int mara_rest63(int request,int ticks,int n,MaraRhythm *state,MaraSparseRow *rows,
                const double *noise,MaraSparse *control,int flags,float *depth) {
    return mara_rest64(request,ticks,n,state,rows,noise,control,flags,depth,nullptr);
}
