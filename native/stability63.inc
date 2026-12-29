// Only observations can add evidence. Rest converts a finite pending reserve.
namespace stability63 {
constexpr int Q=32768;
static void external(MaraStability63 &m,int k,int old,int now,int sign,float eta) {
    if(old*now<=0) {
        m.stable[k]=m.pending[k]=0;
        return;
    }
    if(old*sign>0) {
        float credit=eta*(Q-m.stable[k]-m.pending[k]);
        m.stable[k]+=int(.35f*credit);
        m.pending[k]+=int(.75f*credit);
    } else {
        m.stable[k]-=int(eta*m.stable[k]);
        m.pending[k]-=int(eta*m.pending[k]);
    }
}

// Support from externally confirmed adjacent forward steps, excluding reversal.
static float neighbor(const MaraLinks62 &s,const MaraStability63 &m,int k) {
    int src=k/8,dst=k%8,best=0;
    for(int j=0;j<8;j++) {
        if(j==src || j==dst) continue;
        for(int p:{8*j+src,8*dst+j}) {
            if(links62::weight(s,p)>0)
                best=std::max(best,m.stable[p]+m.pending[p]);
        }
    }
    return float(best)/Q;
}

static void age(MaraLinks62 &s,MaraStability63 *m,float depth) {
    using namespace links62;
    // Share V62's random address and rounding draw with the control.
    int k=int(sparse58::next(s.rng)>>58);
    int q=weight(s,k);
    float rate=.0625f;
    if(m && q) {
        int reserve=m->pending[k];
        if(reserve) {
            float support=neighbor(s,*m,k);
            int transfer=int(reserve*depth*(.4f+.55f*support));
            m->stable[k]+=transfer;
            m->pending[k]=(reserve-transfer)*63/64;
        }
        float vulnerability=1-float(m->stable[k])/Q;
        rate*=.01f+.99f*vulnerability*vulnerability;
    }
    assign(s,k,q*(1-rate));
    if(m && !weight(s,k)) m->stable[k]=m->pending[k]=0;
}
}
