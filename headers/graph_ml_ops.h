#pragma once

#include "graph_autodiff.h"
#include <cassert>
#include <cmath>
#include <vector>

namespace AD {

// -------------------------------------------------------------------------------
//                            Activation Functions
// -------------------------------------------------------------------------------

inline Value relu(const Value &a) {
  bool temp = a.scalar->data > 0;

  double x = (temp) ? a.scalar->data : 0.0;
  return make_Op(x, a.scalar, (temp) ? 1.0 : 0.0);
}

inline Value leaky_relu(const Value &a, double alpha = 0.01) {
  bool temp = a.scalar->data > 0;

  double x = (temp) ? a.scalar->data : alpha * a.scalar->data;
  return make_Op(x, a.scalar, (temp) ? 1.0 : alpha);
}

inline Value sigmoid(const Value &a) {
  double x = 1 + std::exp(-a.scalar->data);
  double y = 1 / x;
  return make_Op(y, a.scalar, y * (1 - y));
}

inline std::vector<Value> softmax(const std::vector<Value> &a) {
  const size_t n = a.size();
  if (n == 0)
    return {};

  double m = a[0].scalar->data;
  for (const auto &v : a)
    m = m < v.scalar->data ? v.scalar->data : m;

  std::vector<double> e(n);
  for (size_t i = 0; i < n; i++)
    e[i] = std::exp(a[i].scalar->data - m);

  Value S = make_Op(e[0], a[0].scalar, e[0]);
  for (size_t i = 1; i < n; i++)
    S = make_Op(S.scalar->data + e[i], S.scalar, a[i].scalar, 1.0, e[i]);

  const double s = S.scalar->data;
  std::vector<Value> out;
  out.reserve(n);
  for (size_t i = 0; i < n; i++) {
    double y = e[i] / s;
    out.push_back(make_Op(y, a[i].scalar, S.scalar, y, -y / s));
  }

  return out;
}

inline std::vector<Value> log_softmax(const std::vector<Value> &a) {
  const size_t n = a.size();
  if (n == 0)
    return {};

  double m = a[0].scalar->data;
  for (const auto &v : a)
    m = m < v.scalar->data ? v.scalar->data : m;

  std::vector<double> e(n);
  for (size_t i = 0; i < n; i++)
    e[i] = std::exp(a[i].scalar->data - m);

  Value S = make_Op(e[0], a[0].scalar, e[0]);
  for (size_t i = 1; i < n; i++)
    S = make_Op(S.scalar->data + e[i], S.scalar, a[i].scalar, 1.0, e[i]);

  const double s = S.scalar->data;
  const double l_sm = m + std::log(s);
  std::vector<Value> out;
  out.reserve(n);
  for (size_t i = 0; i < n; i++) {
    out.push_back(make_Op(a[i].scalar->data - l_sm, a[i].scalar, S.scalar, 1.0,
                          -1.0 / s));
  }

  return out;
}

// -------------------------------------------------------------------------------
//                            Loss Functions
// -------------------------------------------------------------------------------

inline Value cross_entropy_loss(const std::vector<Value> &a, size_t index) {
  const size_t n = a.size();

  double m = a[0].scalar->data;
  for (const auto &v : a)
    m = m < v.scalar->data ? v.scalar->data : m;

  double e0 = std::exp(a[0].scalar->data - m);
  Value S = make_Op(e0, a[0].scalar, e0);
  for (size_t i = 1; i < n; i++) {
    double ei = std::exp(a[i].scalar->data - m);
    S = make_Op(S.scalar->data + ei, S.scalar, a[i].scalar, 1.0, ei);
  }

  const double s = S.scalar->data;

  return make_Op(m + std::log(s) - a[index].scalar->data, a[index].scalar,
                 S.scalar, -1.0, 1.0 / s);
}

// -------------------------------------------------------------------------------
//                            Convolution
// -------------------------------------------------------------------------------
 
inline size_t conv_out_size(size_t n, size_t k, size_t stride, size_t pad) {
  return (n + 2 * pad - k) / stride + 1;
}
 
inline std::vector<Value> conv2d(const std::vector<Value> &x, size_t C,
                                 size_t H, size_t W,
                                 const std::vector<Value> &w,
                                 const std::vector<Value> &b, size_t K,
                                 size_t stride = 1, size_t pad = 0) {
  const size_t OC = b.size();
  const size_t OH = conv_out_size(H, K, stride, pad);
  const size_t OW = conv_out_size(W, K, stride, pad);
  assert(x.size() == C * H * W && w.size() == OC * C * K * K);
 
  std::vector<Value> out;
  out.reserve(OC * OH * OW);
 
  for (size_t oc = 0; oc < OC; oc++)       
    for (size_t oy = 0; oy < OH; oy++)    
      for (size_t ox = 0; ox < OW; ox++) {
        Value sum = b[oc];
 
        for (size_t c = 0; c < C; c++) 
          for (size_t ky = 0; ky < K; ky++)
            for (size_t kx = 0; kx < K; kx++) {
              long iy = long(oy * stride + ky) - long(pad);
              long ix = long(ox * stride + kx) - long(pad);
              if (iy < 0 || ix < 0 || iy >= long(H) || ix >= long(W))
                continue; 
 
              sum += x[(c * H + iy) * W + ix] *
                     w[((oc * C + c) * K + ky) * K + kx];
            }
 
        out.push_back(sum);
      }
 
  return out;
}
 
inline std::vector<Value> max_pool2d(const std::vector<Value> &x, size_t C,
                                     size_t H, size_t W, size_t P = 2) {
  const size_t OH = H / P, OW = W / P;
  assert(x.size() == C * H * W);
 
  std::vector<Value> out;
  out.reserve(C * OH * OW);
 
  for (size_t c = 0; c < C; c++)
    for (size_t oy = 0; oy < OH; oy++)
      for (size_t ox = 0; ox < OW; ox++) {
        const Value *best = &x[(c * H + oy * P) * W + ox * P];
        for (size_t dy = 0; dy < P; dy++)
          for (size_t dx = 0; dx < P; dx++) {
            const Value &v = x[(c * H + oy * P + dy) * W + ox * P + dx];
            if (v.data() > best->data())
              best = &v;
          }
        out.push_back(*best);
      }
 
  return out;
}

} // namespace AD
