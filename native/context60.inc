// Per-stream state, never stored in an individual prototype.
namespace context60 {
constexpr int Q=16384;
static int16_t fade(int16_t x,int shift) {
    // Truncate towards zero on both signs. No permanent one-bit remnant.
    return int16_t(int(x)*((1<<shift)-1)/(1<<shift));
}
static int16_t mix(int16_t x,float y,int shift) {
    int next=fade(x,shift)+int(std::round(y*(Q>>shift)));
    return int16_t(std::clamp(next,-Q,Q));
}
static float unit(float x) { return std::clamp(x,0.f,1.f); }
}

int mara_decay60(MaraHistory60 *h,int shift,int ticks) {
    if(!h || (shift!=2 && shift!=3) || ticks<0) return MARA_INVALID;
    // Even the longest possible Q14 trace vanishes well before 128 ticks.
    for(int t=0;t<std::min(ticks,128);t++) {
        for(auto &x:h->context) x=context60::fade(x,shift);
        for(auto &x:h->eligible) x=context60::fade(x,2);
    }
    return 0;
}

static int context_step(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                   int learn,MaraSparse *control,int *winner,double *similarity,
                   MaraHistory60 *h,int variant,int shift,float beta,float *effective,
                   MaraExcitation61 *state,int facilitate,
                   bool stochastic=true,const float *drive=nullptr) {
    using namespace context60;
    if(!input || !h || !effective || variant<0 || variant>3 || (shift!=2 && shift!=3)
       || !(beta>=.4f && beta<=.65f) || !control || !winner || !similarity ||
       (learn!=0 && learn!=1)) return MARA_INVALID;
    double query[32];
    float x[16],sq=0;
    for(int j=0;j<16;j++) {
        // Fold a unit 32-D sensory projection into 16 coordinates.
        x[j]=float(input[j]+input[j+16]);
        sq+=x[j]*x[j];
    }
    if(!std::isfinite(sq)) return MARA_INVALID;
    if(sq<1.e-12f) {
        sq=0;
        for(int j=0;j<16;j++) { x[j]=float(input[j]); sq+=x[j]*x[j]; }
        if(!(sq>0) || !std::isfinite(sq)) return MARA_INVALID;
    }
    float inv=1/std::sqrt(sq);
    // Reliability and familiarity come only from completed observations.
    float reliability=1-h->surprise;
    float b=variant<2 ? beta : .4f+(beta-.4f)*(1-h->familiarity)*reliability;
    *effective=b;
    float power=1;
    for(int j=0;j<16;j++) {
        x[j]*=inv;
        query[j]=x[j];
        float ctx=b*h->context[j]/Q;
        query[j+16]=ctx;
        power+=ctx*ctx;
    }
    for(double &v:query) v/=std::sqrt(power);

    // The actual INT4 x INT8 loop is shared with V59. No learning on lookup.
    int rc=compete_packed(request,n,weights,cooldown,query,0,control,winner,similarity,state,drive);
    if(rc || !learn) return rc;
    for(int i=0;i<n;i++) cooldown[i]-=cooldown[i]>0;
    float sensory=0,context=0;
    packed59::Vec w{};
    const int i=*winner;
    if(i>=0) {
        auto op=packed59::select_ops(request);
        auto ptr=weights+20*i;
        ++control->reads;
        if(!packed59::read(op,ptr,w)) return MARA_INVALID;
        for(int j=0;j<16;j++) {
            sensory+=w.x[j]*x[j];
            context+=w.x[j+16]*float(query[j+16]);
        }
        float eta=.12f+.20f*(1-float(*similarity));
        float rate=eta*(1+.25f*unit(context-sensory));
        // On a later predictable observation, its winner can absorb a
        // contribution from earlier, weakly recognized sensory inputs.
        // Positive change in recognition supplies the delayed teaching signal.
        float credit=variant==3 ? unit(sensory-h->familiarity) : 0;
        for(int j=0;j<16;j++) {
            float target=x[j]+credit*h->eligible[j]/Q;
            w.x[j]+=rate*(target-w.x[j]);
            w.x[j+16]+=.5f*eta*(float(query[j+16])-w.x[j+16]);
        }
        float length=std::max(1.e-8f,packed59::norm(w));
        for(float &v:w.x) v/=length;
        if(!packed59::write(op,w,ptr,*control,stochastic)) return MARA_INVALID;
        cooldown[i]=control->hold;
    }
    if(state) {
        // Compare the current sensory vector with the previous winners' trace.
        float agreement=0;
        for(int j=0;j<16;j++) agreement+=x[j]*h->context[j]/Q;
        mara_decay61(state,n,1);
        if(i>=0) {
            state[i].fatigue+=.25f;
            state[i].facilitation+=.5f*facilitate*unit(4*agreement);
        }
    }
    float share=variant==0 ? 0.f : variant==1 ? 1.f : reliability;
    for(int j=0;j<16;j++) {
        float source=(1-share)*x[j]+share*w.x[j];
        h->context[j]=mix(h->context[j],source,shift);
        if(variant==3)
            h->eligible[j]=mix(h->eligible[j],4*(1-unit(sensory))*x[j],2);
    }
    h->familiarity+=.25f*(unit(sensory)-h->familiarity);
    h->surprise+=.25f*(1-unit(float(*similarity))-h->surprise);
    return 0;
}

int mara_context60(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                   int learn,MaraSparse *control,int *winner,double *similarity,
                   MaraHistory60 *h,int variant,int shift,float beta,float *effective) {
    return context_step(request,n,weights,cooldown,input,learn,control,winner,similarity,
                        h,variant,shift,beta,effective,nullptr,0);
}

int mara_decay61(MaraExcitation61 *state,int n,int ticks) {
    if(!state || n<1 || n>1000000 || ticks<0) return MARA_INVALID;
    // Avoid subnormal fixed points after long idle intervals.
    if(ticks>=512) { std::fill_n(state,n,MaraExcitation61{}); return 0; }
    for(int t=0;t<ticks;t++) {
        for(int i=0;i<n;i++) {
            state[i].fatigue*=.75f;
            state[i].facilitation*=.5f;
        }
    }
    return 0;
}

int mara_context61(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                   int learn,MaraSparse *control,int *winner,double *similarity,
                   MaraHistory60 *h,int variant,int shift,float beta,float *effective,
                   MaraExcitation61 *state,int facilitate) {
    if(!state || !control || control->hold!=0 || (facilitate!=0 && facilitate!=1))
        return MARA_INVALID;
    return context_step(request,n,weights,cooldown,input,learn,control,winner,similarity,
                        h,variant,shift,beta,effective,state,facilitate);
}

int mara_context72(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                   int learn,MaraSparse *control,int *winner,double *similarity,
                   MaraHistory60 *h,int variant,int shift,float beta,float *effective,
                   MaraExcitation61 *state,int stochastic,const float *drive) {
    if(n!=8 || !control || control->hold!=0 || (stochastic!=0 && stochastic!=1))
        return MARA_INVALID;
    if(drive) for(int i=0;i<n;i++)
        if(!(drive[i]>=-1.f && drive[i]<=1.f)) return MARA_INVALID;
    return context_step(request,n,weights,cooldown,input,learn,control,winner,similarity,
                        h,variant,shift,beta,effective,state,0,stochastic,drive);
}
