#include "layout.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

uint64_t fnv1a64(const char *a, size_t na, const char *b, size_t nb,
                 uint64_t seed) {
  uint64_t h = 0xcbf29ce484222325ULL ^ seed;
  for (size_t i = 0; i < na; ++i) {
    h ^= static_cast<unsigned char>(a[i]);
    h *= 0x100000001b3ULL;
  }
  for (size_t i = 0; i < nb; ++i) {
    h ^= static_cast<unsigned char>(b[i]);
    h *= 0x100000001b3ULL;
  }
  return mix64(h);
}

uint64_t fnv1a64_3(const char *a, size_t na, const char *b, size_t nb,
                   const char *c, size_t nc, uint64_t seed) {
  uint64_t h = 0xcbf29ce484222325ULL ^ seed;
  for (size_t i = 0; i < na; ++i) {
    h ^= static_cast<unsigned char>(a[i]);
    h *= 0x100000001b3ULL;
  }
  for (size_t i = 0; i < nb; ++i) {
    h ^= static_cast<unsigned char>(b[i]);
    h *= 0x100000001b3ULL;
  }
  for (size_t i = 0; i < nc; ++i) {
    h ^= static_cast<unsigned char>(c[i]);
    h *= 0x100000001b3ULL;
  }
  return mix64(h);
}

float *fptr(const MaraTensor *t) { return static_cast<float *>(t->data); }
int32_t *iptr(const MaraTensor *t) { return static_cast<int32_t *>(t->data); }

bool valid_profile_buffers(const MaraTensor *protos, const MaraTensor *obs,
                           const MaraTensor *tightness, int64_t d_slot,
                           int64_t *out_fcap, int64_t *out_mslots) {
  if (size_of(protos) < 0 || size_of(obs) < 0 || size_of(tightness) < 0)
    return false;
  if (protos->ndim != 3 || protos->dtype != MARA_F32)
    return false;
  if (obs->ndim != 2 || obs->dtype != MARA_I32)
    return false;
  if (tightness->ndim != 2 || tightness->dtype != MARA_F32)
    return false;
  const int64_t fcap = protos->shape[0];
  const int64_t mslots = protos->shape[1];
  if (fcap < 1 || mslots < 1 || d_slot < 1 || protos->shape[2] != d_slot)
    return false;
  if (obs->shape[0] != fcap || obs->shape[1] != mslots)
    return false;
  if (tightness->shape[0] != fcap || tightness->shape[1] != mslots)
    return false;
  *out_fcap = fcap;
  *out_mslots = mslots;
  return true;
}

double fit_floor(double tight, int32_t n) {
  if (n < 3 || tight < 0.16)
    return -1.0;
  const double conf = std::min(1.0, double(n - 2) / 3.0);
  return tight * 0.50 * conf;
}

} // namespace

int mara_token_project_form(const char *utf8, int64_t byte_len, uint64_t seed,
                            MaraTensor *out_vec) {
  if (byte_len < 0 || (byte_len && !utf8) || !out_vec ||
      size_of(out_vec) <= 0 || out_vec->ndim != 1 ||
      out_vec->dtype != MARA_F32)
    return MARA_INVALID;
  const int64_t d = out_vec->shape[0];
  float *out = fptr(out_vec);

  int64_t pos[129];
  int64_t len = 0;
  for (int64_t i = 0; i < byte_len && len < 128;) {
    pos[len++] = i;
    const unsigned char c = static_cast<unsigned char>(utf8[i]);
    if (c < 0x80)
      i += 1;
    else if ((c & 0xE0) == 0xC0)
      i += 2;
    else if ((c & 0xF0) == 0xE0)
      i += 3;
    else if ((c & 0xF8) == 0xF0)
      i += 4;
    else
      i += 1;
    if (i > byte_len)
      i = byte_len;
  }
  pos[len] = byte_len;
  if (len == 0) {
    std::fill_n(out, d, 0.f);
    return 0;
  }

  std::vector<double> v(static_cast<size_t>(d), 0.0);
  auto add_hash = [&](uint64_t h, double wt) {
    v[static_cast<size_t>((h >> 1) % static_cast<uint64_t>(d))] +=
        (h & 1) ? wt : -wt;
  };
  auto add_suffix = [&](int64_t k, double wt) {
    const int64_t start = pos[len - k];
    const int64_t end = pos[len];
    add_hash(fnv1a64(utf8 + start, static_cast<size_t>(end - start), "$", 1,
                     seed),
             wt);
  };
  auto add_prefix = [&](int64_t k, double wt) {
    const int64_t end = pos[k];
    add_hash(fnv1a64("^", 1, utf8, static_cast<size_t>(end), seed), wt);
  };
  auto add_tag = [&](const char *tag, int64_t val, double wt) {
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%lld",
                                static_cast<long long>(val));
    add_hash(fnv1a64_3(tag, std::strlen(tag), buf, static_cast<size_t>(n), "",
                       0, seed),
             wt);
  };

  add_suffix(1, 2.2);
  if (len >= 2)
    add_suffix(2, 3.0);
  if (len >= 3)
    add_suffix(3, 2.8);
  if (len >= 4)
    add_suffix(4, 2.0);

  add_tag("L2=", std::min<int64_t>(len, 14) / 2, 0.9);
  add_tag("L2s=", (std::min<int64_t>(len, 14) + 1) / 2, 0.9);

  add_prefix(1, 0.25);
  if (len >= 2)
    add_prefix(2, 0.25);

  double sum = 0.0;
  for (int64_t j = 0; j < d; ++j)
    sum += v[static_cast<size_t>(j)] * v[static_cast<size_t>(j)];
  const double norm = std::sqrt(sum);
  if (norm < 1e-8) {
    std::fill_n(out, d, 0.f);
  } else {
    for (int64_t j = 0; j < d; ++j)
      out[j] = float(v[static_cast<size_t>(j)] / norm);
  }
  return 0;
}

int mara_broca_slot_update(MaraTensor *protos, MaraTensor *obs,
                           MaraTensor *tightness, int64_t frame_id,
                           int64_t slot_idx, const MaraTensor *tok_vec,
                           int64_t d_slot, float alpha) {
  int64_t fcap = 0, mslots = 0;
  if (!valid_profile_buffers(protos, obs, tightness, d_slot, &fcap, &mslots))
    return MARA_INVALID;
  if (frame_id < 0 || frame_id >= fcap || slot_idx < 0 || slot_idx >= mslots)
    return MARA_INVALID;
  if (!tok_vec || size_of(tok_vec) != d_slot || tok_vec->ndim != 1 ||
      tok_vec->dtype != MARA_F32)
    return MARA_INVALID;
  if (!std::isfinite(alpha) || alpha < 0.0f || alpha > 1.0f)
    return MARA_INVALID;

  const float *tv = fptr(tok_vec);
  double sum = 0.0;
  for (int64_t j = 0; j < d_slot; ++j) {
    if (!std::isfinite(tv[j]))
      return MARA_INVALID;
    sum += double(tv[j]) * tv[j];
  }
  if (!std::isfinite(sum))
    return MARA_INVALID;
  const double norm = std::sqrt(sum);
  if (norm < 1e-8)
    return 0;

  std::vector<double> u(static_cast<size_t>(d_slot));
  for (int64_t j = 0; j < d_slot; ++j)
    u[static_cast<size_t>(j)] = double(tv[j]) / norm;

  const int64_t slot_flat = frame_id * mslots + slot_idx;
  int32_t *obs_p = iptr(obs);
  float *tight_p = fptr(tightness);
  float *proto = fptr(protos) + slot_flat * d_slot;
  const int32_t n = obs_p[slot_flat];

  if (n <= 0) {
    for (int64_t j = 0; j < d_slot; ++j)
      proto[j] = float(u[static_cast<size_t>(j)]);
    tight_p[slot_flat] = 1.0f;
    obs_p[slot_flat] = 1;
    return 0;
  }

  double sim = 0.0;
  for (int64_t j = 0; j < d_slot; ++j)
    sim += double(proto[j]) * u[static_cast<size_t>(j)];

  const double w = (alpha == 0.0f) ? (1.0 / (double(n) + 1.0)) : double(alpha);
  std::vector<double> tmp(static_cast<size_t>(d_slot));
  double psum = 0.0;
  for (int64_t j = 0; j < d_slot; ++j) {
    const double val =
        (1.0 - w) * double(proto[j]) + w * u[static_cast<size_t>(j)];
    tmp[static_cast<size_t>(j)] = val;
    psum += val * val;
  }
  const double pnorm = std::sqrt(psum);
  if (pnorm < 1e-8) {
    std::fill_n(proto, d_slot, 0.f);
  } else {
    for (int64_t j = 0; j < d_slot; ++j)
      proto[j] = float(tmp[static_cast<size_t>(j)] / pnorm);
  }

  if (n == 1) {
    tight_p[slot_flat] = float(sim);
  } else {
    const double tw = (alpha == 0.0f) ? (1.0 / double(n)) : double(alpha);
    tight_p[slot_flat] =
        float(double(tight_p[slot_flat]) +
              tw * (sim - double(tight_p[slot_flat])));
  }
  if (obs_p[slot_flat] < INT32_MAX)
    ++obs_p[slot_flat];
  return 0;
}

int mara_broca_slot_score(const MaraTensor *protos, const MaraTensor *obs,
                          const MaraTensor *tightness, const int32_t *frame_ids,
                          int64_t n_frames, const MaraTensor *tok_vecs,
                          int64_t n_toks, int64_t d_slot, MaraTensor *out_fit,
                          MaraTensor *out_pass) {
  int64_t fcap = 0, mslots = 0;
  if (!valid_profile_buffers(protos, obs, tightness, d_slot, &fcap, &mslots))
    return MARA_INVALID;
  if (n_frames < 0 || n_toks < 0 || (n_frames && !frame_ids))
    return MARA_INVALID;
  if (!tok_vecs || size_of(tok_vecs) < 0 || tok_vecs->ndim != 2 ||
      tok_vecs->dtype != MARA_F32 || tok_vecs->shape[0] != n_toks ||
      tok_vecs->shape[1] != d_slot)
    return MARA_INVALID;
  if (!out_fit || !out_pass || size_of(out_fit) < 0 || size_of(out_pass) < 0 ||
      out_fit->dtype != MARA_F32 || out_pass->dtype != MARA_I32 ||
      out_fit->ndim != out_pass->ndim)
    return MARA_INVALID;

  int64_t n_slots = 0;
  if (out_fit->ndim == 2) {
    if (out_fit->shape[0] != n_frames || out_fit->shape[1] != n_toks ||
        out_pass->shape[0] != n_frames || out_pass->shape[1] != n_toks)
      return MARA_INVALID;
    n_slots = 1;
  } else if (out_fit->ndim == 3) {
    if (out_fit->shape[0] != n_frames || out_fit->shape[1] != mslots ||
        out_fit->shape[2] != n_toks || out_pass->shape[0] != n_frames ||
        out_pass->shape[1] != mslots || out_pass->shape[2] != n_toks)
      return MARA_INVALID;
    n_slots = mslots;
  } else {
    return MARA_INVALID;
  }

  for (int64_t fi = 0; fi < n_frames; ++fi) {
    if (frame_ids[fi] < 0 || frame_ids[fi] >= fcap)
      return MARA_INVALID;
  }

  const float *protos_p = fptr(protos);
  const int32_t *obs_p = iptr(obs);
  const float *tight_p = fptr(tightness);
  const float *toks_p = fptr(tok_vecs);
  float *fit_p = fptr(out_fit);
  int32_t *pass_p = iptr(out_pass);

  for (int64_t fi = 0; fi < n_frames; ++fi) {
    const int64_t fid = frame_ids[fi];
    for (int64_t s = 0; s < n_slots; ++s) {
      const int64_t slot_flat = fid * mslots + s;
      const int32_t n = obs_p[slot_flat];
      const int64_t out_base = (fi * n_slots + s) * n_toks;
      if (n <= 0) {
        for (int64_t ti = 0; ti < n_toks; ++ti) {
          fit_p[out_base + ti] = 0.0f;
          pass_p[out_base + ti] = 1;
        }
        continue;
      }
      const float *proto = protos_p + slot_flat * d_slot;
      const double fl = fit_floor(double(tight_p[slot_flat]), n);
      for (int64_t ti = 0; ti < n_toks; ++ti) {
        const float *tok = toks_p + ti * d_slot;
        double dot = 0.0;
        for (int64_t j = 0; j < d_slot; ++j)
          dot += double(proto[j]) * double(tok[j]);
        fit_p[out_base + ti] = float(dot);
        pass_p[out_base + ti] = (dot >= fl) ? 1 : 0;
      }
    }
  }
  return 0;
}

int mara_broca_ctx_hash(const char *utf8, int64_t byte_len, uint64_t seed,
                        int64_t ctx_cap, int64_t *out_bucket) {
  if (byte_len < 0 || (byte_len && !utf8) || ctx_cap < 1 || !out_bucket)
    return MARA_INVALID;
  const uint64_t h = fnv1a64("ctx:", 4, utf8 ? utf8 : "",
                             static_cast<size_t>(byte_len), seed);
  *out_bucket = static_cast<int64_t>(h % static_cast<uint64_t>(ctx_cap));
  return 0;
}

int mara_broca_ctx_update(MaraTensor *ctx_vecs, MaraTensor *ctx_obs,
                          int64_t bucket, const char *left_utf8,
                          int64_t left_len, const char *right_utf8,
                          int64_t right_len, uint64_t seed) {
  if (!ctx_vecs || !ctx_obs || size_of(ctx_vecs) < 0 || size_of(ctx_obs) < 0 ||
      ctx_vecs->ndim != 2 || ctx_vecs->dtype != MARA_F32 ||
      ctx_obs->ndim != 1 || ctx_obs->dtype != MARA_I32)
    return MARA_INVALID;
  const int64_t ccap = ctx_vecs->shape[0];
  const int64_t d = ctx_vecs->shape[1];
  if (ccap < 1 || d < 1 || ctx_obs->shape[0] != ccap || bucket < 0 ||
      bucket >= ccap)
    return MARA_INVALID;
  if (left_len < 0 || right_len < 0 || (left_len && !left_utf8) ||
      (right_len && !right_utf8))
    return MARA_INVALID;
  if (left_len == 0 && right_len == 0)
    return 0;

  std::vector<double> u(static_cast<size_t>(d), 0.0);
  auto add_neighbor = [&](const char *const tags[4], const char *ptr,
                          int64_t len, double wt) {
    if (len <= 0)
      return;
    for (int k = 0; k < 4; ++k) {
      const uint64_t h =
          fnv1a64(tags[k], 3, ptr, static_cast<size_t>(len), seed);
      u[static_cast<size_t>((h >> 1) % static_cast<uint64_t>(d))] +=
          (h & 1) ? wt : -wt;
    }
  };
  static const char *const LTAGS[4] = {"L0:", "L1:", "L2:", "L3:"};
  static const char *const RTAGS[4] = {"R0:", "R1:", "R2:", "R3:"};
  add_neighbor(LTAGS, left_utf8, left_len, 1.5);
  add_neighbor(RTAGS, right_utf8, right_len, 1.0);

  double sum = 0.0;
  for (int64_t j = 0; j < d; ++j)
    sum += u[static_cast<size_t>(j)] * u[static_cast<size_t>(j)];
  const double norm = std::sqrt(sum);
  if (norm < 1e-8)
    return 0;
  for (int64_t j = 0; j < d; ++j)
    u[static_cast<size_t>(j)] /= norm;

  int32_t *obs_p = iptr(ctx_obs);
  float *row = fptr(ctx_vecs) + bucket * d;
  const int32_t n = obs_p[bucket];
  if (n <= 0) {
    for (int64_t j = 0; j < d; ++j)
      row[j] = float(u[static_cast<size_t>(j)]);
    obs_p[bucket] = 1;
    return 0;
  }
  const double w = std::max(0.02, 1.0 / (double(n) + 1.0));
  std::vector<double> tmp(static_cast<size_t>(d));
  double psum = 0.0;
  for (int64_t j = 0; j < d; ++j) {
    const double val =
        (1.0 - w) * double(row[j]) + w * u[static_cast<size_t>(j)];
    tmp[static_cast<size_t>(j)] = val;
    psum += val * val;
  }
  const double pnorm = std::sqrt(psum);
  if (pnorm < 1e-8) {
    std::fill_n(row, d, 0.f);
  } else {
    for (int64_t j = 0; j < d; ++j)
      row[j] = float(tmp[static_cast<size_t>(j)] / pnorm);
  }
  if (obs_p[bucket] < INT32_MAX)
    ++obs_p[bucket];
  return 0;
}
