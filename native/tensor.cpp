#include "layout.hpp"
#include <cmath>
#include <cstring>
#include <new>

using T = MaraTensor;
int mara_tensor_create(T *out, int32_t dtype, int32_t rank,
                       const int64_t *shape) {
  if (!out || out->data || rank < 0 || rank > 4 || (rank && !shape) ||
      (dtype != MARA_F32 && dtype != MARA_I32))
    return MARA_INVALID;
  T t{};
  t.dtype = dtype;
  t.ndim = rank;
  int64_t n = 1;
  for (int i = rank - 1; i >= 0; --i) {
    auto d = shape[i];
    if (d < 0 || d > max_bytes / 4 || (d && n > max_bytes / 4 / d))
      return MARA_INVALID;
    t.shape[i] = d;
    t.stride[i] = n;
    n *= d;
  }
  const auto bytes = static_cast<size_t>(std::max<int64_t>(1, n) * 4);
  t.data = ::operator new(bytes, std::align_val_t(64), std::nothrow);
  if (!t.data)
    return MARA_MEMORY;
  std::memset(t.data, 0, bytes);
  t.owns_data = 1;
  *out = t;
  return 0;
}
int mara_tensor_free(T *t) {
  if (!t)
    return MARA_INVALID;
  if (t->owns_data)
    ::operator delete(t->data, std::align_val_t(64));
  *t = {};
  return 0;
}
namespace {
float *ptr(const T *t) { return static_cast<float *>(t->data); }
bool valid(const T *t) { return size_of(t) >= 0 && t->dtype == MARA_F32; }
bool same(const T *a, const T *b) {
  return valid(a) && valid(b) && a->ndim == b->ndim &&
         std::equal(a->shape, a->shape + a->ndim, b->shape);
}
int product(const T *a, const T *b, T *c, int ra, int rb) {
  if (!valid(a) || !valid(b) || !valid(c) || a->ndim != ra || b->ndim != rb ||
      a->shape[ra - 1] != b->shape[0] || c->ndim != ra + rb - 2 ||
      a->data == c->data || b->data == c->data)
    return MARA_INVALID;
  const int64_t m = ra == 2 ? a->shape[0] : 1, n = rb == 2 ? b->shape[1] : 1,
                k = b->shape[0];
  if ((ra == 2 && c->shape[0] != m) || (rb == 2 && c->shape[1] != n))
    return MARA_INVALID;
  for (int64_t i = 0; i < m; ++i)
    for (int64_t j = 0; j < n; ++j) {
      double s = 0;
      for (int64_t p = 0; p < k; ++p)
        s += double(ptr(a)[i * k + p]) * ptr(b)[p * n + j];
      ptr(c)[i * n + j] = float(s);
    }
  return 0;
}
template <class F> int apply(const T *x, T *y, F fn) {
  if (!same(x, y))
    return MARA_INVALID;
  auto n = size_of(x);
  for (int64_t i = 0; i < n; ++i)
    ptr(y)[i] = float(fn(ptr(x)[i], i));
  return 0;
}
int normalize(const T *x, T *y, bool soft, double eps) {
  if (!same(x, y) || !x->ndim || size_of(x) <= 0)
    return MARA_INVALID;
  auto k = x->shape[x->ndim - 1], n = size_of(x);
  for (int64_t i = 0; i < n; i += k) {
    auto p = ptr(x) + i;
    double high = soft ? *std::max_element(p, p + k) : 0, sum = 0;
    for (int64_t j = 0; j < k; ++j)
      sum += soft ? std::exp(p[j] - high) : double(p[j]) * p[j];
    double divisor = soft ? sum : std::sqrt(sum / k + eps);
    for (int64_t j = 0; j < k; ++j)
      ptr(y)[i + j] = float((soft ? std::exp(p[j] - high) : p[j]) / divisor);
  }
  return 0;
}
template <class V> int extreme(V *p, int64_t n, bool high, int64_t *idx) {
  if (!p || !idx || n <= 0)
    return MARA_INVALID;
  *idx = (high ? std::max_element(p, p + n) : std::min_element(p, p + n)) - p;
  return 0;
}
int row(const T *a, int64_t i, const T *b, bool write) {
  if (size_of(a) < 0 || size_of(b) < 0 || a->ndim != 2 || b->ndim != 1 ||
      a->dtype != b->dtype || i < 0 || i >= a->shape[0] ||
      b->shape[0] != a->shape[1])
    return MARA_INVALID;
  auto bytes = b->shape[0] * 4;
  void *r = static_cast<char *>(a->data) + i * bytes;
  std::memmove(write ? r : b->data, write ? b->data : r, bytes);
  return 0;
}
} // namespace
int mara_matmul(const T *a, const T *b, T *c) { return product(a, b, c, 2, 2); }
int mara_matvec(const T *a, const T *b, T *c) { return product(a, b, c, 2, 1); }
int mara_dot(const T *a, const T *b, T *c) { return product(a, b, c, 1, 1); }
int mara_add(const T *a, const T *b, T *c) {
  return same(a, b)
             ? apply(a, c, [&](float x, int64_t i) { return x + ptr(b)[i]; })
             : MARA_INVALID;
}
int mara_mul(const T *a, const T *b, T *c) {
  return same(a, b)
             ? apply(a, c, [&](float x, int64_t i) { return x * ptr(b)[i]; })
             : MARA_INVALID;
}
int mara_scale(const T *x, float a, T *y) {
  return apply(x, y, [=](float v, int64_t) { return v * a; });
}
int mara_axpy(const T *x, float a, T *y) {
  return apply(x, y,
               [=](float v, int64_t i) { return double(v) * a + ptr(y)[i]; });
}
int mara_clamp(const T *x, float a, float b, T *y) {
  return a <= b ? apply(x, y,
                        [=](float v, int64_t) { return std::clamp(v, a, b); })
                : MARA_INVALID;
}
int mara_silu(const T *x, T *y) {
  return apply(
      x, y, [](float v, int64_t) { return v / (1. + std::exp(-double(v))); });
}
int mara_softmax(const T *x, T *y) { return normalize(x, y, true, 0); }
int mara_rmsnorm(const T *x, float eps, T *y) {
  return eps > 0 ? normalize(x, y, false, eps) : MARA_INVALID;
}
int mara_decay(T *x, float a) { return mara_scale(x, a, x); }
int mara_argmin(const T *x, int64_t *i) {
  return valid(x) ? extreme(ptr(x), size_of(x), false, i) : MARA_INVALID;
}
int mara_argmax(const T *x, int64_t *i) {
  return valid(x) ? extreme(ptr(x), size_of(x), true, i) : MARA_INVALID;
}
int mara_gather_row(const T *a, int64_t i, T *b) { return row(a, i, b, false); }
int mara_scatter_row(T *a, int64_t i, const T *b) { return row(a, i, b, true); }
int mara_tick64(double *heat, int64_t *age, int64_t n, double gamma) {
  if (!heat || n < 0)
    return MARA_INVALID;
  for (int64_t i = 0; i < n; ++i) {
    heat[i] *= gamma;
    if (age && age[i] < INT64_MAX)
      ++age[i];
  }
  return 0;
}
int mara_extreme64(const double *v, int64_t n, int high, int64_t *i) {
  return extreme(v, n, high != 0, i);
}

int mara_update64(double *weights, double *heat, int64_t *age, int64_t n,
                  int64_t i, double net, double rate, double bonus,
                  double cooling) {
  if (!weights || !heat || !age || i < 0 || i >= n)
    return MARA_INVALID;
  age[i] = 0;
  weights[i] += rate * (net - weights[i]);
  heat[i] = net > 0 ? std::min(12., heat[i] + std::min(1., bonus + net))
                    : heat[i] * cooling;
  return 0;
}
