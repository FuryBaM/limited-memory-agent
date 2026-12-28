// Instantiated for binary64 scalar and each available SIMD width.
ATTR static void transport(MaraTransition &r, const double *pre, double activity, double growth, double scale,
                           double blend, double fade) {
    double drive[32];
    for(int i=0;i<32;i+=lanes) {
        D cue,p;
        std::memcpy(&cue,r.projection+i,BYTES);
        std::memcpy(&p,pre+i,BYTES);
        D v=.55*cue+.85*p;
        std::memcpy(drive+i,&v,BYTES);
    }
    double divisor=std::max(1.,length32(drive));
    for(int i=0;i<32;i+=lanes) {
        D x,y,z,p,d;
        std::memcpy(&x,r.origin+i,BYTES);
        std::memcpy(&y,r.hypothesis+i,BYTES);
        std::memcpy(&z,r.inhibition+i,BYTES);
        std::memcpy(&p,pre+i,BYTES);
        std::memcpy(&d,drive+i,BYTES);
        x+=blend*(activity*(d/divisor)-x);
        y=(y+growth*p)/scale;
        z*=fade;
        std::memcpy(r.origin+i,&x,BYTES);
        std::memcpy(r.hypothesis+i,&y,BYTES);
        std::memcpy(r.inhibition+i,&z,BYTES);
    }
}
