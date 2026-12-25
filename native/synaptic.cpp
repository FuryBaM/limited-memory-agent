#include "layout.hpp"
#include <cmath>
#include <cstring>

namespace {
using Layer = MaraSynapticLayer;

bool vector(const MaraTensor *t, int64_t n, int dtype = MARA_F32) {
  return size_of(t) == n && t->ndim == 1 && t->dtype == dtype;
}
bool valid(const Layer *l) {
  if (!l || !std::isfinite(l->plastic_max_norm) || l->plastic_max_norm <= 0)
    return false;
  auto n = l->core.shape[0];
  for (auto t : {&l->core, &l->plastic})
    if (size_of(t) <= 0 || t->ndim != 2 || t->dtype != MARA_F32 ||
        t->shape[0] != n)
      return false;
  return vector(&l->gain, n) && vector(&l->heat, n) &&
         vector(&l->obs, n, MARA_I32);
}
bool active(const Layer *l, const int32_t *ids, int64_t count) {
  if (!valid(l) || count < 0 || (count && !ids))
    return false;
  auto obs = static_cast<const int32_t *>(l->obs.data);
  for (int64_t k = 0; k < count; ++k)
    if (ids[k] < 0 || ids[k] >= l->core.shape[0] || obs[ids[k]] <= 0)
      return false;
  return true;
}
float *ptr(const MaraTensor &t) { return static_cast<float *>(t.data); }
bool normalize(const float *x, float *y, int64_t d) {
  double sum = 0;
  for (int64_t j = 0; j < d; ++j)
    sum += double(x[j]) * x[j];
  if (!std::isfinite(sum))
    return false;
  double norm = std::sqrt(sum);
  for (int64_t j = 0; j < d; ++j)
    y[j] = norm < 1e-8 ? 0.f : float(x[j] / norm);
  return true;
}
} // namespace

int mara_l2_norm(const MaraTensor *x, MaraTensor *y) {
  if (size_of(x) <= 0 || size_of(y) != size_of(x) || x->dtype != MARA_F32 ||
      y->dtype != MARA_F32 || x->ndim != y->ndim || x->ndim < 1 ||
      x->ndim > 2 || x->shape[0] != y->shape[0])
    return MARA_INVALID;
  auto d = x->shape[x->ndim-1], n = size_of(x);
  for (int64_t i = 0; i < n; i += d)
    if (!normalize(ptr(*x)+i, ptr(*y)+i, d))
      return MARA_INVALID;
  return 0;
}

int mara_synaptic_alloc(Layer *l, const MaraTensor *input, float heat, int32_t *out) {
  if (!valid(l) || !out || !std::isfinite(heat) || heat < 0 ||
      !vector(input, l->core.shape[1]))
    return MARA_INVALID;
  auto obs = static_cast<int32_t *>(l->obs.data);
  int32_t i = 0;
  for (int32_t k = 0; k < l->core.shape[0]; ++k) {
    if (!obs[k]) { i = k; break; }
    if (ptr(l->heat)[k] < ptr(l->heat)[i]) i = k;
  }
  auto d = l->core.shape[1], p = l->plastic.shape[1];
  if (!normalize(ptr(*input), ptr(l->core)+i*d, d))
    return MARA_INVALID;
  std::fill_n(ptr(l->plastic)+i*p, p, 0.f);
  ptr(l->gain)[i] = 1;
  ptr(l->heat)[i] = heat;
  obs[i] = 1;
  *out = i;
  return 0;
}

int mara_synaptic_forward(const Layer *l, const int32_t *ids, int64_t n,
                          MaraTensor *out) {
  if (!active(l, ids, n)) return MARA_INVALID;
  auto d = l->core.shape[1], p = l->plastic.shape[1];
  if (!vector(out, d+p)) return MARA_INVALID;
  for (int64_t j = 0; j < d+p; ++j) {
    double sum = 0;
    for (int64_t k = 0; k < n; ++k) {
      auto i = ids[k];
      auto v = j < d ? ptr(l->core)[i*d+j] : ptr(l->plastic)[i*p+j-d];
      sum += double(v)*ptr(l->gain)[i];
    }
    ptr(*out)[j] = n ? float(sum/n) : 0.f;
  }
  return normalize(ptr(*out), ptr(*out), d+p) ? 0 : MARA_INVALID;
}

int mara_synaptic_update(Layer *l, const int32_t *ids, int64_t n,
                         const MaraTensor *ctx, float delta, float lr, float eta) {
  if (!active(l, ids, n) || !vector(ctx, l->plastic.shape[1]) ||
      !std::isfinite(delta) || !std::isfinite(lr) || !std::isfinite(eta) ||
      lr < 0 || eta < 0) return MARA_INVALID;
  auto d = l->plastic.shape[1];
  for (int64_t j = 0; j < d; ++j)
    if (!std::isfinite(ptr(*ctx)[j])) return MARA_INVALID;
  auto obs = static_cast<int32_t *>(l->obs.data);
  double mag = std::abs(double(delta)), step = double(lr)*delta;
  for (int64_t k = 0; k < n; ++k) {
    int32_t i = ids[k];
    float *row = ptr(l->plastic)+i*d;
    double sum = 0;
    for (int64_t j = 0; j < d; ++j) {
      double x = row[j]+step*ptr(*ctx)[j];
      sum += x*x;
    }
    double norm = std::sqrt(sum);
    double scale = norm > l->plastic_max_norm ? l->plastic_max_norm/norm : 1.;
    for (int64_t j = 0; j < d; ++j)
      row[j] = float((row[j]+step*ptr(*ctx)[j])*scale);
    double effect = mag > .02f ? mag : (obs[i] >= 4 ? -.1 : 0.);
    ptr(l->gain)[i] = float(std::clamp(ptr(l->gain)[i]+eta*effect, .1, 2.5));
    ptr(l->heat)[i] = float(std::min(1e30, ptr(l->heat)[i]+1.+mag));
    if (obs[i] < INT32_MAX) ++obs[i];
  }
  return 0;
}

int mara_synaptic_decay(Layer *l, float gh, float gp) {
  if (!valid(l) || !(gh >= 0 && gh <= 1 && gp >= 0 && gp <= 1))
    return MARA_INVALID;
  for (int64_t i = 0; i < l->heat.shape[0]; ++i) ptr(l->heat)[i] *= gh;
  auto n = size_of(&l->plastic);
  for (int64_t i = 0; i < n; ++i) ptr(l->plastic)[i] *= gp;
  return 0;
}
