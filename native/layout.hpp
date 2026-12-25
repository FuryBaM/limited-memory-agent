#pragma once
#include "mara_c_api.h"
#include <algorithm>
#include <limits>
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr int64_t max_bytes = 1LL << 30;
inline int64_t size_of(const MaraTensor *t) {
  if (!t || !t->data || t->ndim < 0 || t->ndim > 4 ||
      (t->dtype != MARA_F32 && t->dtype != MARA_I32))
    return -1;
  int64_t n = 1;
  for (int i = t->ndim - 1; i >= 0; --i) {
    const auto d = t->shape[i];
    if (d < 0 || d > max_bytes / 4 || t->stride[i] != n ||
        (d && n > max_bytes / 4 / d))
      return -1;
    n *= d;
  }
  return n;
}
