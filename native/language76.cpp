#include "mara_c_api.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int width=160, chunks=3125, copies=3;
constexpr int orders[]={0,1,2,3,4,5,6,8,12,16,24,32};
uint32_t mix76(uint32_t x) {
    x ^= x>>16; x *= 0x7feb352dU; x ^= x>>15; x *= 0x846ca68bU;
    return x^(x>>16);
}
uint32_t projection(uint32_t hash,int order,int base,int copy) {
    return mix76(hash^mix76(1+order*1000+base+copy));
}
int lane(uint32_t h,int symbol) {
    return 32*(h%chunks)+((symbol+(h>>24))&31);
}
int read76(const uint8_t *w,int i) { return (w[i/2]>>(4*(i%2)))&15; }
void set76(uint8_t *w,int i,int v) {
    const int shift=4*(i%2);
    w[i/2]=uint8_t((w[i/2]&~(15<<shift))|(v<<shift));
}
}

// A call covers a full utterance. 0=score, 1=online update, 2=greedy continuation.
// Each suffix votes through three independently addressed packed projections.
int mara_language76(uint8_t *w,int bytes,const uint32_t *prefix,int size,
                    uint8_t *ids,int count,int mode,int alphabet,double *stats) try {
    if(!w || bytes!=chunks*16 || size<0 || size>32 || (size && !prefix)
       || !ids || count<1 || count>65536 || mode<0 || mode>2
       || alphabet<1 || alphabet>width || !stats) return MARA_INVALID;
    if(mode!=2) for(int i=0;i<count;i++) if(ids[i]>=(mode==1?width:alphabet)) return MARA_INVALID;
    std::vector<uint32_t> history;
    history.reserve(size+count);
    for(int i=0;i<size;i++) history.push_back(prefix[i]);
    double loss=0,hits=0,confidence=0;
    int steps=0;
    double support=1.;
    for(int t=0;t<count;t++) {
        double scores[width]={};
        int longest[width]={};
        uint32_t hash=0x811c9dc5U;
        int used=0;
        for(int k:orders) {
            if(k>int(history.size())) break;
            while(used<k) hash=(hash^(history[history.size()-1-used++]+1))*16777619U;
            const double scale=(1.+k)*(1.+k);
            for(int base=0;base<alphabet;base+=32) {
                int pos[copies],rot[copies];
                for(int p=0;p<copies;p++) {
                    uint32_t h=projection(hash,k,base,p);
                    pos[p]=32*(h%chunks);
                    rot[p]=(h>>24)&31;
                }
                for(int j=0;j<32 && base+j<alphabet;j++) {
                    int n=15;
                    for(int p=0;p<copies;p++) {
                        int ix=pos[p]+((j+rot[p])&31);
                        n=std::min(n,read76(w,ix));
                    }
                    scores[base+j]+=scale*n*n;
                    if(n) longest[base+j]=k;
                }
            }
        }
        double sum=0;
        int best=0;
        for(int j=0;j<alphabet;j++) {
            sum+=scores[j];
            if(scores[j]>scores[best]) best=j;
        }
        if(mode==2) {
            if(!sum || best<2 || !longest[best]) break;
            // Weight a speech candidate by actual evidence at its first character.
            if(t==0) support=double(longest[best])/std::max(1,size);
            ids[t]=uint8_t(best);
        }
        int target=ids[t];
        // Fixed uniform escape mass leaves every possible output finite.
        double prob=.02/width+.98*(sum?scores[target]/sum:1./width);
        loss-=std::log2(prob);
        confidence+=sum?scores[best]/sum:0.;
        hits+=sum && target!=1 && best==target;
        ++steps;
        if(mode==1) {
            alphabet=std::max(alphabet,target+1);
            // Second pass protects the current prediction from its own target.
            hash=0x811c9dc5U;
            used=0;
            for(int k:orders) {
                if(k>int(history.size())) break;
                while(used<k) hash=(hash^(history[history.size()-1-used++]+1))*16777619U;
                int ix[copies],n=15;
                for(int p=0;p<copies;p++) {
                    uint32_t h=projection(hash,k,(target/32)*32,p);
                    ix[p]=lane(h,target);
                    n=std::min(n,read76(w,ix[p]));
                }
                // Conservative update keeps collisions from inflating all copies.
                for(int i:ix) if(read76(w,i)==n) set76(w,i,std::min(n+1,15));
                // Local depression of a competing prediction on an error.
                if(best!=target && scores[best]>0) {
                    for(int p=0;p<copies;p++) {
                        uint32_t h=projection(hash,k,(best/32)*32,p);
                        int i=lane(h,best);
                        if(read76(w,i)>0 && std::find(ix,ix+copies,i)==ix+copies)
                            set76(w,i,read76(w,i)-1);
                    }
                }
            }
        }
        history.push_back(target);
    }
    stats[0]=steps; stats[1]=hits; stats[2]=loss; stats[3]=support*confidence;
    return 0;
} catch(...) { return MARA_INVALID; }
