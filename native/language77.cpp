#include "mara_c_api.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
constexpr int chunks=28125, width=160, beam=8, length=32;
uint32_t mix(uint32_t x) {
    x^=x>>16; x*=0x7feb352dU; x^=x>>15; x*=0x846ca68bU;
    return x^(x>>16);
}
struct Address {
    int base[3],rot[3];
    Address(uint32_t cue,uint32_t prefix,int group) {
        for(int i=0;i<3;i++){
            uint32_t h=mix(cue^mix(prefix)^mix(uint32_t(3*group+i+1)));
            base[i]=32*(h%chunks);
            rot[i]=(h>>24)&31;
        }
    }
    int offset(int i,int c) const {return base[i]+((c+rot[i])&31);}
    int read(const uint8_t *w,int c) const {
        int v=15;
        for(int i=0;i<3;i++){
            int p=offset(i,c);
            v=std::min(v,(w[p/2]>>(4*(p%2)))&15);
        }
        return v;
    }
    void learn(uint8_t *w,int c) const {
        int v=read(w,c);
        if(v==15) return;
        for(int i=0;i<3;i++){
            int p=offset(i,c),s=4*(p%2);
            if(((w[p/2]>>s)&15)==v) w[p/2]+=1<<s;
        }
    }
};
struct Path {
    std::array<uint8_t,length> text{};
    uint32_t hash=0x811c9dc5U;
    double support=0;
    void append(int k,int c){
        text[k]=uint8_t(c);
        hash=(hash^uint32_t(c+1))*16777619U;
    }
};
bool stronger(const Path &a,const Path &b){
    if(a.support!=b.support) return a.support>b.support;
    return a.text<b.text;
}
}

// Learn one masked span, or predict up to eight spans without storing any strings.
int mara_language77(uint8_t *w,int bytes,const uint32_t *keys,const float *gain,int n,
                    int alphabet,const uint8_t *target,int size,uint8_t *out,double *scores) try {
    if(!w || bytes!=16*chunks || !keys || n<1 || n>512 || alphabet<2 || alphabet>width)
        return MARA_INVALID;
    if(target) {
        if(size<1 || size>length) return MARA_INVALID;
        for(int k=0;k<size;k++) if(target[k]<2 || target[k]>=alphabet) return MARA_INVALID;
        Path path;
        for(int k=0;k<=size;k++){
            int c=k<size?target[k]:0;
            for(int i=0;i<n;i++) Address(keys[i],path.hash,c/32).learn(w,c);
            if(c) path.append(k,c);
        }
        return 0;
    }
    if(!out || !gain || !scores || size!=0) return MARA_INVALID;
    for(int i=0;i<n;i++) if(!(gain[i]>=0 && gain[i]<=100)) return MARA_INVALID;
    std::vector<Path> active(1),next,done;
    for(int k=0;k<=length && !active.empty();k++){
        next.clear();
        for(auto &p:active){
            double votes[width]={};
            for(int i=0;i<n;i++){
                for(int j=0;j<(k==length?1:alphabet);j+=32){
                    Address a(keys[i],p.hash,j/32);
                    for(int c=j;c<std::min(j+32,alphabet);c++)
                        votes[c]+=double(gain[i])*a.read(w,c);
                }
            }
            if(k && votes[0]>0){
                Path end=p;
                // Lateral inhibition from a frequently predicted span.
                const int prior=Address(0,p.hash,0).read(w,0);
                end.support=std::min(p.support,votes[0])/std::sqrt(1.+prior);
                done.push_back(end);
            }
            if(k<length) for(int c=2;c<alphabet;c++) if(votes[c]>0){
                Path child=p;
                child.append(k,c);
                child.support=k?std::min(p.support,votes[c]):votes[c];
                next.push_back(child);
            }
        }
        std::sort(next.begin(),next.end(),stronger);
        if(next.size()>beam) next.resize(beam);
        active.swap(next);
    }
    std::sort(done.begin(),done.end(),stronger);
    int count=std::min(beam,int(done.size()));
    for(int i=0;i<count;i++){
        std::copy(done[i].text.begin(),done[i].text.end(),out+i*length);
        scores[i]=done[i].support;
    }
    return count;
} catch(...) { return MARA_INVALID; }

// Squared displacement in nibble units over one utterance, including depression.
int mara_delta78(const uint8_t *before, const uint8_t *after, int bytes) {
    if (!before || !after || bytes < 0 || bytes > 500000) return MARA_INVALID;
    int sum = 0;
    for (int i = 0; i < bytes; ++i) {
        int lo = (after[i] & 15) - (before[i] & 15);
        int hi = (after[i] >> 4) - (before[i] >> 4);
        sum += lo*lo + hi*hi;
    }
    return sum;
}
