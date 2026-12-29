// One directed signed nibble per potential synapse. Zero means disconnected.
namespace links62 {
constexpr int N=8;
static int weight(const MaraLinks62 &s,int k) {
    int q=(s.edges[k/2]>>(4*(k%2)))&15;
    return q<8?q:q-16;
}
static void put(MaraLinks62 &s,int k,int q) {
    int shift=4*(k%2);
    s.edges[k/2]=uint8_t((s.edges[k/2]&~(15<<shift))|((q&15)<<shift));
}
static void assign(MaraLinks62 &s,int k,float value) {
    value=std::clamp(value,-7.f,7.f);
    int lo=int(std::floor(value));
    double u=double(sparse58::next(s.rng)>>32)*0x1p-32;
    put(s,k,lo+(u<value-lo));
}
// Each source has a finite outgoing current. Simultaneous signed summation.
static void spread(const MaraLinks62 &s,const float *a,float *out) {
    float next[N]={};
    for(int i=0;i<N;i++) {
        float drive=std::max(0.f,a[i]);
        int total=0;
        for(int j=0;j<N;j++) total+=std::abs(weight(s,N*i+j));
        float gain=.85f*drive/std::max(7,total);
        for(int j=0;j<N;j++) next[j]+=gain*weight(s,N*i+j);
    }
    for(int i=0;i<N;i++) out[i]=std::clamp(next[i],-1.f,1.f);
}
}

#include "stability63.inc"

static int observe_link(MaraLinks62 *s,int winner,float modulation,MaraStability63 *m) {
    using namespace links62;
    if(!s || !s->rng || winner<0 || winner>=N || !(modulation>=0 && modulation<=1))
        return MARA_INVALID;
    stability63::age(*s,m,0);
    for(int i=0;i<N;i++) {
        if(i==winner || !s->trace[i]) continue;
        // Prediction error on the entire outgoing row. Competing predictions
        // weaken. Reverse temporal order contributes a smaller negative update.
        float eta=.38f*modulation*s->trace[i];
        for(int j=0;j<N;j++) {
            int k=N*i+j, q=weight(*s,k);
            if(q || j==winner) {
                assign(*s,k,q+eta*(7*(j==winner)-q));
                if(m) stability63::external(*m,k,q,weight(*s,k),j==winner?1:0,eta);
            }
        }
        int back=N*winner+i;
        int q=weight(*s,back);
        assign(*s,back,q+.18f*eta*(-7-q));
        if(m) stability63::external(*m,back,q,weight(*s,back),-1,.18f*eta);
    }
    for(int i=0;i<N;i++) s->activity[i]=s->trace[i]=float(i==winner);
    return 0;
}

int mara_links62_observe(MaraLinks62 *s,int winner,float modulation) {
    return observe_link(s,winner,modulation,nullptr);
}

int mara_links63_observe(MaraLinks62 *s,MaraStability63 *m,int winner,float modulation) {
    return m ? observe_link(s,winner,modulation,m) : MARA_INVALID;
}

static int idle_links(MaraLinks62 *s,MaraStability63 *m,int ticks,const float *depth) {
    if(!s || !s->rng || ticks<0) return MARA_INVALID;
    for(int t=0;t<ticks;t++) {
        links62::spread(*s,s->activity,s->activity);
        for(float &v:s->trace) v*=.96f;
        stability63::age(*s,m,depth?depth[t]:0);
    }
    return 0;
}

int mara_links62_probe(const MaraLinks62 *s,int cue,int hops,float *out) {
    if(!s || !out || cue<0 || cue>=8 || hops<1 || hops>128) return MARA_INVALID;
    float a[8]={};
    a[cue]=1;
    for(int t=0;t<hops;t++) links62::spread(*s,a,a);
    std::copy_n(a,8,out);
    return 0;
}

int mara_links62_idle(MaraLinks62 *s,int ticks) {
    return idle_links(s,nullptr,ticks,nullptr);
}

int mara_links63_idle(MaraLinks62 *s,MaraStability63 *m,int ticks,const float *depth) {
    if(!m) return MARA_INVALID;
    if(depth) for(int t=0;t<ticks;t++)
        if(!(depth[t]>=0 && depth[t]<=1)) return MARA_INVALID;
    return idle_links(s,m,ticks,depth);
}
