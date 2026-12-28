// Vectorized magnitude quantization. Midpoints limit probability error to 1/32.
ATTR static void round58(const double *x,double scale,const uint64_t *bits,uint32_t *p) {
    for(int i=0;i<32;i+=lanes) {
        D v,threshold;
        std::memcpy(&v,x+i,BYTES);
        for(int j=0;j<lanes;j++)
            threshold[j]=(((bits[i/16]>>(4*((i+j)%16)))&15)+.5)/16.;
        V negative=V(v<0.);
        D z=((v<0.) ? -v : v)/scale;
        V q=__builtin_convertvector(z,V);
        q-=V((z-__builtin_convertvector(q,D))>threshold);
        q=(q>U(7)) ? U(7) : q;
        for(int j=0;j<lanes;j++) {
            for(int k=0;k<3;k++) p[k]|=uint32_t((q[j]>>k)&1)<<(i+j);
            p[3]|=uint32_t(negative[j]&1)<<(i+j);
        }
    }
}
