#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>
#if defined(__aarch64__) && !defined(SCALAR_ONLY)
#include <arm_neon.h>
#define USE_NEON
#endif

namespace mini {
using Vec = std::vector<float>;
inline float dot(const float *x, const float *y, int n) {
  int i = 0;
  float s = 0;
#ifdef USE_NEON
  float32x4_t a = vdupq_n_f32(0);
  for (; i + 4 <= n; i += 4)
    a = vfmaq_f32(a, vld1q_f32(x + i), vld1q_f32(y + i));
  s = vaddvq_f32(a);
#endif
  for (; i < n; ++i)
    s += x[i] * y[i];
  return s;
}
inline void rms(const float *x, const float *w, float *y, int n,
                float eps = 1e-5f) {
  float scale = 1 / std::sqrt(dot(x, x, n) / n + eps);
  for (int i = 0; i < n; ++i)
    y[i] = x[i] * scale * w[i];
}
inline void rope(float *x, int n, int pos) {
  for (int i = 0; i < n; i += 2) {
    float t = pos * std::pow(10000.f, -float(i) / n), a = x[i], b = x[i + 1];
    x[i] = a * std::cos(t) - b * std::sin(t);
    x[i + 1] = a * std::sin(t) + b * std::cos(t);
  }
}
inline void softmax(float *x, int n) {
  float mx = *std::max_element(x, x + n), s = 0;
  for (int i = 0; i < n; i++) {
    x[i] = std::exp(x[i] - mx);
    s += x[i];
  }
  for (int i = 0; i < n; i++)
    x[i] /= s;
}
// Immutable row-major view into the checkpoint arena.
struct Matrix {
  const float *w;
  int out, in;
};
struct Linear {
  virtual ~Linear() = default;
  virtual void run(Matrix m, const float *x, float *y, int batch) = 0;
  virtual size_t device_bytes() const { return 0; }
};
struct Host : Linear {
  int parts;
  explicit Host(int p) : parts(p) {}
  void run(Matrix m, const float *x, float *y, int batch) override {
    if (m.in % parts)
      throw std::runtime_error("incompatible TP split");
    int width = m.in / parts;
    for (int r = 0; r < m.out; r++)
      for (int b = 0; b < batch; b++) {
        float sum = 0;
        for (int p = 0; p < parts; p++)
          sum +=
              dot(x + b * m.in + p * width, m.w + r * m.in + p * width, width);
        y[b * m.out + r] = sum;
      }
  }
};
#ifdef WITH_CUDA
std::unique_ptr<Linear> gpu(int parts, int batch, int max_width);
#endif
} // namespace mini
