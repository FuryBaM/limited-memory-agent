#ifndef MARA_C_API_H
#define MARA_C_API_H
#include <stdint.h>
#ifdef _WIN32
#ifdef MARA_BUILD
#define MARA __declspec(dllexport)
#else
#define MARA __declspec(dllimport)
#endif
#else
#define MARA __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
MARA int mara_delta78(const uint8_t *before, const uint8_t *after, int bytes);
MARA int mara_language77(uint8_t *weights,int bytes,const uint32_t *keys,const float *gain,int n,
                         int alphabet,const uint8_t *target,int size,uint8_t *out,double *scores);
MARA int mara_language76(uint8_t *weights,int bytes,const uint32_t *prefix,int size,
                         uint8_t *ids,int count,int mode,int alphabet,double *stats);
enum { MARA_F32 = 1, MARA_I32 = 2 };
enum { MARA_INVALID = -1, MARA_MEMORY = -2, MARA_FILE = -3, MARA_FORMAT = -4 };
typedef struct {
  void *data;
  int32_t ndim, dtype;
  int64_t shape[4], stride[4];
  int32_t owns_data;
} MaraTensor;
typedef struct {
  const char *name;
  MaraTensor tensor;
} MaraEntry;
typedef struct {
  const char *key, *value;
} MaraMetadata;
typedef struct {
  int64_t count, metadata_count;
  MaraEntry *entries;
  MaraMetadata *metadata;
} MaraFile;

/* Zero-initialize outputs before create/load. Caller frees once. Strides in
   elements. Arithmetic operates on contiguous F32. Matrices and vectors must
   not alias outputs. */
MARA int mara_tensor_create(MaraTensor *, int32_t dtype, int32_t ndim,
                            const int64_t *shape);
MARA int mara_tensor_free(MaraTensor *);
#define BINARY(op)                                                             \
  MARA int mara_##op(const MaraTensor *, const MaraTensor *, MaraTensor *)
BINARY(matmul);
BINARY(matvec);
BINARY(dot);
BINARY(add);
BINARY(mul);
#undef BINARY
MARA int mara_scale(const MaraTensor *, float, MaraTensor *);
MARA int mara_axpy(const MaraTensor *x, float a, MaraTensor *y);
MARA int mara_clamp(const MaraTensor *, float, float, MaraTensor *);
MARA int mara_softmax(const MaraTensor *, MaraTensor *);
MARA int mara_rmsnorm(const MaraTensor *, float epsilon, MaraTensor *);
MARA int mara_silu(const MaraTensor *, MaraTensor *);
MARA int mara_decay(MaraTensor *, float);
MARA int mara_argmin(const MaraTensor *, int64_t *);
MARA int mara_argmax(const MaraTensor *, int64_t *);
MARA int mara_gather_row(const MaraTensor *, int64_t, MaraTensor *);
MARA int mara_scatter_row(MaraTensor *, int64_t, const MaraTensor *);
MARA int mara_safetensors_save(const char *path, const MaraFile *);
MARA int mara_safetensors_load(const char *path, MaraFile *);
MARA int mara_file_free(MaraFile *);
/* Borrowed, contiguous SoA. The caller owns all five buffers. Active ids
   are I32; vectors must not overlap any of the layer's buffers. */
typedef struct {
  MaraTensor core, plastic, gain, heat, obs;
  float plastic_max_norm;
} MaraSynapticLayer;
MARA int mara_l2_norm(const MaraTensor *, MaraTensor *);
MARA int mara_synaptic_forward(const MaraSynapticLayer *, const int32_t *,
                               int64_t count, MaraTensor *out_vec);
MARA int mara_synaptic_update(MaraSynapticLayer *, const int32_t *, int64_t count,
                              const MaraTensor *state_ctx, float prev_delta,
                              float lr_plast, float lr_gain);
MARA int mara_synaptic_decay(MaraSynapticLayer *, float gamma_heat, float gamma_plastic);
MARA int mara_synaptic_alloc(MaraSynapticLayer *, const MaraTensor *core_vec,
                             float init_heat, int32_t *out_slot_id);
/* V25 Broca slot profiles. */
MARA int mara_token_project_form(const char *utf8, int64_t byte_len,
                                 uint64_t seed, MaraTensor *out_vec);
MARA int mara_broca_slot_update(MaraTensor *protos, MaraTensor *obs,
                                MaraTensor *tightness, int64_t frame_id,
                                int64_t slot_idx, const MaraTensor *tok_vec,
                                int64_t d_slot, float alpha);
MARA int mara_broca_slot_score(const MaraTensor *protos, const MaraTensor *obs,
                               const MaraTensor *tightness,
                               const int32_t *frame_ids, int64_t n_frames,
                               const MaraTensor *tok_vecs, int64_t n_toks,
                               int64_t d_slot, MaraTensor *out_fit,
                               MaraTensor *out_pass);
/* V26 Broca distributive word context (hash-bucket Random Indexing). */
MARA int mara_broca_ctx_hash(const char *utf8, int64_t byte_len,
                             uint64_t seed, int64_t ctx_cap,
                             int64_t *out_bucket);
MARA int mara_broca_ctx_update(MaraTensor *ctx_vecs, MaraTensor *ctx_obs,
                               int64_t bucket, const char *left_utf8,
                               int64_t left_len, const char *right_utf8,
                               int64_t right_len, uint64_t seed);
/* V54: 32, 64 or 1024 weights, 20 bytes per 32 including float scale.
   Each full group stores two scales followed by four uint64 planes.
   Optional draws contain n uniform doubles, consumed only for nonzero blocks. */
MARA int mara_slice_pack(const double *x, int n, const double *draws,
                         uint8_t *out, int *used);
MARA int mara_slice_read(const uint8_t *data, int n, const double *query32,
                         double *out);
MARA int mara_slice_update(uint64_t *planes, uint64_t increase, uint64_t decrease);
MARA int mara_slice_dot(const uint64_t *a, const uint64_t *b, int64_t *out);
/* V55. Request 0 for automatic dispatch. Unsupported explicit paths return -1. */
enum { MARA_AUTO=0, MARA_SCALAR=1, MARA_AVX2=2, MARA_AVX512=3, MARA_NEON=4 };
MARA int mara_simd_select(int request);
/* w and x have four contiguous planes, ceil(n/64) words each. gate has
   two planes (positive and negative update masks). Arrays do not alias. */
MARA int mara_simd_cycle(int request, int64_t n, uint64_t *w, const uint64_t *x,
                         const uint64_t *gate, int64_t *out);
/* Persistent V54 residual, exactly 640 bytes. Input and delta are 32 doubles. */
MARA int mara_simd_project(int request, const uint8_t *matrix, const double *x, double *out);
MARA int mara_simd_adjust(int request, const uint8_t *matrix, const double *x,
                          const double *delta, double rate, uint8_t *out,
                          const double *draws, int *count);
/* V56. Dense speaker and cue ids. noise[ticks*n], optional draws[ticks*n*96].
   Output blocks hold 32 half values or one 20-byte V54 slice. */
typedef struct {
    int speaker, cue, dest, inhibit;
    double strength, salience, inner[4], projection[32], origin[32], hypothesis[32], inhibition[32];
    uint8_t blocks[3][64];
} MaraTransition;
typedef struct {
    double energy, dopamine, noradrenaline, serotonin, acetylcholine, cortisol,
           adenosine, progress, sleep_depth, persistence, spread, plasticity, replay,
           conflict, inner_cost, hypothesis_cost;
    int enabled, used;
} MaraRhythm;
MARA int mara_rest(int request, int ticks, int n, int bits, MaraRhythm *state,
                   MaraTransition *rows, const double *noise, const double *draws);
/* V57 layout flags 1 = ping-pong activity, 2 = tiled vector transport.
   Same buffers and ownership as mara_rest. */
MARA int mara_rest57(int request, int ticks, int n, int bits, MaraRhythm *state,
                     MaraTransition *rows, const double *noise, const double *draws,
                     int layout);
/* V58. Each caller-owned block points to 20 writable V54 bytes (scale + planes).
   Keep metadata separate so cooling rows require no weight reads. */
typedef struct {
    int speaker, cue, dest, inhibit, cooldown, won;
    double strength, salience, inner[4];
    const double *projection;
    uint8_t *block[3];
} MaraSparseRow;
typedef struct {
    uint64_t rng;
    int stride, hold, skipped, winners, reads, writes;
} MaraSparse;
MARA int mara_rest58(int request,int ticks,int n,MaraRhythm *state,MaraSparseRow *rows,
                     const double *noise,MaraSparse *control);
MARA int mara_sr4(int request,const double *values,uint8_t *block,uint64_t *rng);
/* V58 isolated prototype bank. weights[n][20], cooldown[n], input[32] unit vector. */
MARA int mara_compete58(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                        int learn,MaraSparse *control,int *winner,double *similarity);
/* V59: scale followed by 16 bytes, low nibble first, sign-magnitude.
   flags: bit 0 approximate vector tanh, bit 1 exclude zero drive candidates. */
MARA int mara_rest59(int request,int ticks,int n,MaraRhythm *state,MaraSparseRow *rows,
                     const double *noise,MaraSparse *control,int flags);
MARA int mara_compete59(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                        int learn,MaraSparse *control,int *winner,double *similarity);
MARA int mara_tanh59(int request,int n,const float *x,float *y);
MARA int mara_convert59(int n,uint8_t *blocks,int to_nibbles);
/* V60: fixed-point history per bank, independent of its 20-byte blocks. */
typedef struct {
    int16_t context[16], eligible[16];
    float familiarity, surprise;
} MaraHistory60;
MARA int mara_context60(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                        int learn,MaraSparse *control,int *winner,double *similarity,
                        MaraHistory60 *history,int variant,int shift,float beta,float *effective);
MARA int mara_decay60(MaraHistory60 *history,int shift,int ticks);
typedef struct { float fatigue, facilitation; } MaraExcitation61;
MARA int mara_context61(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                        int learn,MaraSparse *control,int *winner,double *similarity,
                        MaraHistory60 *history,int variant,int shift,float beta,float *effective,
                        MaraExcitation61 *state,int facilitate);
// Eight channels. Optional fatigue and additive rank drive. Rounding 0 = nearest (ties toward zero).
MARA int mara_context72(int request,int n,uint8_t *weights,int *cooldown,const double *input,
                   int learn,MaraSparse *control,int *winner,double *similarity,
                   MaraHistory60 *h,int variant,int shift,float beta,float *effective,
                   MaraExcitation61 *state,int stochastic,const float *drive);
MARA int mara_decay61(MaraExcitation61 *state,int n,int ticks);
typedef struct {
    uint64_t rng;
    uint8_t edges[32];
    float trace[8], activity[8];
} MaraLinks62;
MARA int mara_links62_observe(MaraLinks62 *s,int winner,float modulation);
MARA int mara_links62_idle(MaraLinks62 *s,int ticks);
MARA int mara_links62_probe(const MaraLinks62 *s,int cue,int hops,float *out);
/* Per-edge fractions of a single bounded evidence budget (Q15). */
typedef struct { uint16_t stable[64], pending[64]; } MaraStability63;
MARA int mara_links63_observe(MaraLinks62 *s,MaraStability63 *m,int winner,float modulation);
MARA int mara_links63_idle(MaraLinks62 *s,MaraStability63 *m,int ticks,const float *depth);
MARA int mara_rest63(int request,int ticks,int n,MaraRhythm *state,MaraSparseRow *rows,
                     const double *noise,MaraSparse *control,int flags,float *depth);
/* Isolated spontaneous input. entropy supplies one word per 64 ticks. */
typedef struct { uint64_t rng; uint32_t phase; } MaraNoise64;
MARA int mara_entropy64(uint64_t *words,int count);
MARA int mara_links64_idle(MaraLinks62 *s,MaraStability63 *m,int ticks,const float *depth,
    MaraNoise64 *noise,float amplitude,const float *gain,const uint64_t *entropy,int words,float *activity);
MARA int mara_rest64(int request,int ticks,int n,MaraRhythm *state,MaraSparseRow *rows,
                     const double *noise,MaraSparse *control,int flags,float *depth,float *gain);
/* Preserve V22 binary64 threshold behavior in the online policy. */
MARA int mara_update64(double *weights, double *heat, int64_t *age, int64_t n,
                       int64_t index, double net, double rate, double bonus,
                       double cooling);
MARA int mara_tick64(double *heat, int64_t *age, int64_t n, double gamma);
MARA int mara_extreme64(const double *values, int64_t n, int maximum,
                        int64_t *index);
#ifdef __cplusplus
}
#endif
#endif
