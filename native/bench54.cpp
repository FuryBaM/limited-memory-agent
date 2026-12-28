// Standalone CPU driver, linked against the same libmara source.
#include "mara_c_api.h"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>

using U = uint64_t;
using Clock = std::chrono::steady_clock;
using Byte = uint8_t;
using Lane = int8_t;

static int code(int x) { return std::abs(x) + 8*(x<0); }
static int value(int x) { return (x&7)*(1-2*((x>>3)&1)); }
static int clamp(int x) { return std::max(-7,std::min(7,x)); }

struct Block { U w[4]{}; };
struct Gate { U increase, decrease; };

struct Input {
    size_t n;
    std::vector<Lane> a,b;
    std::vector<Gate> gates;
    explicit Input(size_t size):n(size),a(n),b(n),gates((n+63)/64) {
        std::mt19937_64 rng(54);
        for (size_t i=0;i<n;i++) {
            a[i]=int(rng()%15)-7;
            b[i]=int(rng()%15)-7;
            U bit=U(1)<<(i%64);
            auto &g=gates[i/64];
            (b[i]<0 ? g.decrease : g.increase) |= bit;
        }
    }
};

struct Bank {
    std::vector<float> a,b;
    std::vector<Byte> c,d;
    std::vector<Block> p,q;
    size_t split;
    // Mixed: one eighth of the lanes held in binary16. Values are integers
    // in [-7,7], exactly representable in all three formats.
    std::vector<uint16_t> h,k;
    static uint16_t half(int v) {
        static constexpr uint16_t bits[]={0,0x3c00,0x4000,0x4200,0x4400,0x4500,0x4600,0x4700};
        return bits[std::abs(v)] | ((v<0)<<15);
    }
    static int integer(uint16_t v) {
        int e=(v>>10)&31;
        int x=((1024+(v&1023))>>(25-e));
        return (v>>15) ? -x:x;
    }
    Bank(const Input &in,int mode) {
        split = mode==4 ? (in.n*7/8/64)*64 : in.n;
        if (mode==0) {
            a.assign(in.a.begin(),in.a.end());
            b.assign(in.b.begin(),in.b.end());
        } else if (mode==1) {
            c.resize((in.n+1)/2);
            d.resize(c.size());
            for(size_t i=0;i<in.n;i++) {
                c[i/2] |= code(in.a[i])<<(4*(i%2));
                d[i/2] |= code(in.b[i])<<(4*(i%2));
            }
        } else {
            p.resize((split+63)/64);
            q.resize(p.size());
            for(size_t i=0;i<split;i++) for(int j=0;j<4;j++) {
                p[i/64].w[j] |= U((code(in.a[i])>>j)&1)<<(i%64);
                q[i/64].w[j] |= U((code(in.b[i])>>j)&1)<<(i%64);
            }
            h.resize(in.n-split);
            k.resize(h.size());
            for(size_t i=split;i<in.n;i++) {
                h[i-split]=half(in.a[i]);
                k[i-split]=half(in.b[i]);
            }
        }
    }
    size_t bytes() const {
        return a.size()*sizeof(float)+c.size()+p.size()*sizeof(Block)+h.size()*2;
    }

    // Integrate signed changes, then read both excitatory and inhibitory terms.
    int64_t cycle(const Input &in,int mode,std::mt19937_64 &rng) {
        int64_t result=0;
        for(size_t g=0;g<in.gates.size();g++) {
            U mask=mode==3 ? rng()&rng() : ~U(0);
            U up=in.gates[g].increase&mask, down=in.gates[g].decrease&mask;
            if(mode>=2 && g*64<split) {
                int64_t term=0;
                mara_slice_update(p[g].w,up,down);
                mara_slice_dot(p[g].w,q[g].w,&term);
                result+=term;
                continue;
            }
            for(size_t i=g*64;i<std::min(g*64+64,in.n);i++) {
                int delta=int((up>>(i%64))&1)-int((down>>(i%64))&1);
                if(mode==0) {
                    a[i]=std::clamp(a[i]+delta,-7.f,7.f);
                    result+=int(a[i]*b[i]);
                } else if(mode==1) {
                    int shift=4*(i%2);
                    int v=clamp(value(c[i/2]>>shift)+delta);
                    c[i/2]=(c[i/2]&~(15<<shift))|(code(v)<<shift);
                    result+=v*value(d[i/2]>>shift);
                } else {
                    int v=clamp(integer(h[i-split])+delta);
                    h[i-split]=half(v);
                    result+=v*integer(k[i-split]);
                }
            }
        }
        return result;
    }
};

static volatile int64_t sink;
int main() {
    for(size_t n:{10000,100000,1000000}) {
        Input in(n);
        for(int mode=0;mode<5;mode++) {
            Bank bank(in,mode);
            std::mt19937_64 rng(101),ref(101);
            std::vector<double> hot,full;
            for(int pass=0;pass<9;pass++) {
                // Identical unsaturated starting data on every repetition.
                Bank ready=bank;
                auto t0=Clock::now();
                auto result=ready.cycle(in,mode,rng);
                auto t1=Clock::now();
                Bank built(in,mode);
                auto other=built.cycle(in,mode,ref);
                auto t2=Clock::now();
                if(result!=other) return 2;
                sink=result;
                if(pass>1) {
                    hot.push_back(std::chrono::duration<double,std::micro>(t1-t0).count());
                    full.push_back(std::chrono::duration<double,std::micro>(t2-t1).count());
                }
            }
            std::sort(hot.begin(),hot.end());
            std::sort(full.begin(),full.end());
            std::cout<<n<<" "<<mode<<" "<<bank.bytes()<<" "<<hot[3]<<" "<<full[3]<<" "<<sink<<"\n";
        }
    }
}
