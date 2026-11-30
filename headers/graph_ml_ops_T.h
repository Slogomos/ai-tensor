#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "graph_autodiff_T.h"

namespace AD {
namespace OP {

inline void check(bool ok, const char *msg) {
  if (!ok)
    throw std::invalid_argument(msg);
}

inline void transpose(size_t R, size_t C, const double *in, double *out) {
  for (size_t r = 0; r < R; r++)
    for (size_t c = 0; c < C; c++)
      out[c * R + r] = in[r * C + c];
}

// general matrix multiplication accumulation
inline void gemm(size_t M, size_t N, size_t K, const double *A, const double *B,
                 double *C) {
  for (size_t i = 0; i < M; i++)
    for (size_t k = 0; k < K; k++) {
      const double a = A[i * K + k];
      if (a == 0.0)
        continue;

      const double *b = B + k * N;
      double *c = C + i * N;

      for (size_t j = 0; j < N; j++)
        c[j] += a * b[j];
    }
}

// C[M, N] += A[M, K] * B^T, where B is stored as [N, K].
// Reads B's rows directly, so B never has to be transposed into a copy.
inline void gemm_nt(size_t M, size_t N, size_t K, const double *A,
                    const double *B, double *C) {
  for (size_t i = 0; i < M; i++) {
    const double *a = A + i * K;
    double *c = C + i * N;

    for (size_t j = 0; j < N; j++) {
      const double *b = B + j * K;
      double s = 0.0;
      // lets the compiler use SIMD for the sum (needs -fopenmp)
#pragma omp simd reduction(+ : s)
      for (size_t k = 0; k < K; k++)
        s += a[k] * b[k];
      c[j] += s;
    }
  }
}

// C[M, N] += A^T * B[K, N], where A is stored as [K, M].
// Reads A's columns in place, so A never has to be transposed into a copy.
// Each row of C is finished before moving on, so it stays in cache.
inline void gemm_tn(size_t M, size_t N, size_t K, const double *A,
                    const double *B, double *C) {
  for (size_t i = 0; i < M; i++) {
    double *c = C + i * N;

    for (size_t k = 0; k < K; k++) {
      const double a = A[k * M + i];
      if (a == 0.0)
        continue;

      const double *b = B + k * N;
      for (size_t j = 0; j < N; j++)
        c[j] += a * b[j];
    }
  }
}

// image-to-column transformation: makes an image (with x, y, channels/colors)
// into a 2d matrix
inline void im2col(const double *x, size_t C, size_t H, size_t W, size_t KH,
                   size_t KW, size_t S, size_t P, size_t OH, size_t OW,
                   double *col) {
  for (size_t c = 0; c < C; c++)
    for (size_t kh = 0; kh < KH; kh++)
      for (size_t kw = 0; kw < KW; kw++)
        for (size_t oh = 0; oh < OH; oh++)
          for (size_t ow = 0; ow < OW; ow++) {
            const std::ptrdiff_t ih =
                std::ptrdiff_t(oh * S + kh) - std::ptrdiff_t(P);
            const std::ptrdiff_t iw =
                std::ptrdiff_t(ow * S + kw) - std::ptrdiff_t(P);
            const bool in = ih >= 0 && iw >= 0 && ih < std::ptrdiff_t(H) &&
                            iw < std::ptrdiff_t(W);

            col[(((c * KH + kh) * KW + kw) * OH + oh) * OW + ow] =
                in ? x[(c * H + ih) * W + iw] : 0.0;
          }
}

// backwards rule for im2col
inline void col2im(const double *col, size_t C, size_t H, size_t W, size_t KH,
                   size_t KW, size_t S, size_t P, size_t OH, size_t OW,
                   double *x) {
  for (size_t c = 0; c < C; c++)
    for (size_t kh = 0; kh < KH; kh++)
      for (size_t kw = 0; kw < KW; kw++)
        for (size_t oh = 0; oh < OH; oh++)
          for (size_t ow = 0; ow < OW; ow++) {
            const std::ptrdiff_t ih =
                std::ptrdiff_t(oh * S + kh) - std::ptrdiff_t(P);
            const std::ptrdiff_t iw =
                std::ptrdiff_t(ow * S + kw) - std::ptrdiff_t(P);

            if (ih >= 0 && iw >= 0 && ih < std::ptrdiff_t(H) &&
                iw < std::ptrdiff_t(W))
              x[(c * H + ih) * W + iw] +=
                  col[(((c * KH + kh) * KW + kw) * OH + oh) * OW + ow];
          }
}

struct relu {
  static double f(double x, double) { return x > 0.0 ? x : 0.0; }
  static double d(double x, double, double) { return x > 0.0 ? 1.0 : 0.0; }
};

inline void backward_softmax(Tensor &self) {
  Tensor &z = *self.parents[0];
  const size_t K = self.shape.back();
  const size_t rows = self.data.size() / K;

  for (size_t r = 0; r < rows; r++) {
    const double *p = self.data.data() + r * K;
    const double *g = self.gradient.data() + r * K;
    double dot = 0.0;

    for (size_t k = 0; k < K; k++)
      dot += g[k] * p[k];
    for (size_t k = 0; k < K; k++)
      z.gradient[r * K + k] += p[k] * (g[k] - dot);
  }
}

constexpr double epsilon = 1e-12;

// meta = {N, K}, cache = labels
inline void backward_cross_entropy(Tensor &self) {
  Tensor &p = *self.parents[0];
  const size_t N = self.meta[0];
  const size_t K = self.meta[1];

  const double g = self.gradient[0] / double(N);

  for (size_t n = 0; n < N; n++) {
    const size_t i = n * K + self.cache[n];

    if (p.data[i] > epsilon)
      p.gradient[i] -= g / p.data[i];
  }
}

// Softmax of one row of K logits, written to p. Subtracts the max first so
// exp() never overflows.
inline void softmax_row(const double *z, size_t K, double *p) {
  const double mx = *std::max_element(z, z + K);
  double s = 0.0;
  for (size_t k = 0; k < K; k++)
    s += (p[k] = std::exp(z[k] - mx));
  for (size_t k = 0; k < K; k++)
    p[k] /= s;
}

// meta = {N, K}, cache = labels.
// d(loss)/d(logits) = (softmax(logits) - onehot(label)) / N. This never
// divides by a probability, so it stays correct even when the network is
// confidently wrong and the true class's probability underflows to 0.
inline void backward_softmax_cross_entropy(Tensor &self) {
  Tensor &z = *self.parents[0];
  const size_t N = self.meta[0];
  const size_t K = self.meta[1];
  const double g = self.gradient[0] / double(N);

  std::vector<double> p(K);
  for (size_t n = 0; n < N; n++) {
    softmax_row(z.data.data() + n * K, K, p.data());
    p[self.cache[n]] -= 1.0;

    double *dz = z.gradient.data() + n * K;
    for (size_t k = 0; k < K; k++)
      dz[k] += g * p[k];
  }
}

// out[r, m] = A[r, m] + b[m]
inline void backward_add_bias(Tensor &self) {
  Tensor &A = *self.parents[0];
  Tensor &b = *self.parents[1];
  const size_t M = b.data.size();
  const size_t rows = self.data.size() / M;

  for (size_t r = 0; r < rows; r++)
    for (size_t m = 0; m < M; m++) {
      const double g = self.gradient[r * M + m];
      A.gradient[r * M + m] += g;
      b.gradient[m] += g;
    }
}

// meta = {N, K, M}
inline void backward_matmul(Tensor &self) {
  Tensor &A = *self.parents[0];
  Tensor &B = *self.parents[1];

  const size_t N = self.meta[0];
  const size_t K = self.meta[1];
  const size_t M = self.meta[2];

  const double *g = self.gradient.data();

  // dA[N, K] += g[N, M] * B^T   (B is [K, M])
  gemm_nt(N, K, M, g, B.data.data(), A.gradient.data());

  // dB[K, M] += A^T * g[N, M]   (A is [N, K])
  gemm_tn(K, M, N, A.data.data(), g, B.gradient.data());
}

inline void backward_conv2d(Tensor &self) {
  Tensor &X = *self.parents[0];
  Tensor &Wt = *self.parents[1];
  Tensor &b = *self.parents[2];
  const uint32_t *m = self.meta.data();
  const size_t N = m[0], C = m[1], H = m[2], W = m[3], F = m[4], KH = m[5],
               KW = m[6], S = m[7], P = m[8], OH = m[9], OW = m[10];
  const size_t CKK = C * KH * KW, L = OH * OW;

  std::vector<double> WT(CKK * F);
  transpose(F, CKK, Wt.data.data(), WT.data());

#pragma omp parallel
  {
    std::vector<double> col(CKK * L), colT(L * CKK), dcol(CKK * L);
    std::vector<double> dW(F * CKK, 0.0), db(F, 0.0);

#pragma omp for schedule(static)
    for (int n = 0; n < int(N); n++) {
      const double *g = self.gradient.data() + size_t(n) * F * L;
      for (size_t f = 0; f < F; f++)
        for (size_t l = 0; l < L; l++)
          db[f] += g[f * L + l];

      im2col(X.data.data() + size_t(n) * C * H * W, C, H, W, KH, KW, S, P, OH,
             OW, col.data());
      transpose(CKK, L, col.data(), colT.data());
      gemm(F, CKK, L, g, colT.data(), dW.data());

      std::fill(dcol.begin(), dcol.end(), 0.0);
      gemm(CKK, L, F, WT.data(), g, dcol.data());
      col2im(dcol.data(), C, H, W, KH, KW, S, P, OH, OW,
             X.gradient.data() + size_t(n) * C * H * W);
    }

#pragma omp critical
    {
      for (size_t i = 0; i < F * CKK; i++)
        Wt.gradient[i] += dW[i];
      for (size_t f = 0; f < F; f++)
        b.gradient[f] += db[f];
    }
  }
}

} // namespace OP

// -------------------------------------------------------------------------------
//                            ML Operations
// -------------------------------------------------------------------------------

inline Value_T relu(const Value_T &a) { return OP::make_unary<OP::relu>(a); }

// softmax over the last dimension
inline Value_T softmax(const Value_T &Z) {
  const size_t K = Z.shape().back();
  const size_t rows = Z.size() / K;

  auto out = std::make_shared<Tensor>();
  out->data.resize(Z.size());
  out->shape = Z.shape();

  for (size_t r = 0; r < rows; r++)
    OP::softmax_row(Z.data().data() + r * K, K, out->data.data() + r * K);

  out->parents = {Z.tensor};
  out->local_backward = &OP::backward_softmax;

  return Value_T(std::move(out));
}

// Takes probabilities (the output of softmax). When probs come from softmax,
// prefer softmax_cross_entropy below: this version loses the gradient for
// any example whose true-class probability falls below OP::epsilon.
inline Value_T cross_entropy_loss(const Value_T &probs,
                                  const std::vector<uint32_t> &labels) {
  const uint32_t N = probs.shape().at(0);
  const uint32_t K = static_cast<uint32_t>(probs.size() / N);
  OP::check(labels.size() == N,
            "AD::cross_entropy_loss: need one label per row");

  double loss = 0.0;
  for (size_t n = 0; n < N; n++) {
    OP::check(labels[n] < K, "AD::cross_entropy_loss: label out of range");
    loss -= std::log(std::max(probs.data()[n * K + labels[n]], OP::epsilon));
  }

  auto out = std::make_shared<Tensor>();
  out->data = {loss / double(N)};
  out->shape = {1};
  out->meta = {N, K};
  out->cache = labels;
  out->parents = {probs.tensor};
  out->local_backward = &OP::backward_cross_entropy;
  return Value_T(std::move(out));
}

// Mean cross-entropy loss computed straight from raw scores (logits [N, K]).
// Equivalent to cross_entropy_loss(softmax(logits), labels), but uses
// log-sum-exp in the forward pass and (p - onehot) / N in the backward pass,
// so it is numerically stable and never loses the gradient.
inline Value_T softmax_cross_entropy(const Value_T &logits,
                                     const std::vector<uint32_t> &labels) {
  OP::check(!logits.shape().empty(),
            "AD::softmax_cross_entropy: logits must be [N, K]");
  const uint32_t N = logits.shape()[0];
  const uint32_t K = static_cast<uint32_t>(logits.size() / N);
  OP::check(labels.size() == N,
            "AD::softmax_cross_entropy: need one label per row");

  double loss = 0.0;
  for (size_t n = 0; n < N; n++) {
    OP::check(labels[n] < K, "AD::softmax_cross_entropy: label out of range");
    const double *z = logits.data().data() + n * K;
    const double mx = *std::max_element(z, z + K);
    double s = 0.0;
    for (size_t k = 0; k < K; k++)
      s += std::exp(z[k] - mx);

    // -log(softmax(z)[label]) = log(sum(exp(z))) - z[label]
    loss += mx + std::log(s) - z[labels[n]];
  }

  auto out = std::make_shared<Tensor>();
  out->data = {loss / double(N)};
  out->shape = {1};
  out->meta = {N, K};
  out->cache = labels;
  out->parents = {logits.tensor};
  out->local_backward = &OP::backward_softmax_cross_entropy;
  return Value_T(std::move(out));
}

inline Value_T matmul(const Value_T &A, const Value_T &B) {
  OP::check(!A.shape().empty() && B.shape().size() == 2,
            "AD::matmul: A must be [N, ...] and B must be [K, M]");
  const uint32_t N = A.shape()[0], K = B.shape()[0], M = B.shape()[1];
  OP::check(A.size() == size_t(N) * K,
            "AD::matmul: A features must equal B rows");

  auto out = std::make_shared<Tensor>();
  out->data.assign(size_t(N) * M, 0.0);
  out->shape = {N, M};
  OP::gemm(N, M, K, A.data().data(), B.data().data(), out->data.data());

  out->meta = {N, K, M};
  out->parents = {A.tensor, B.tensor};
  out->local_backward = &OP::backward_matmul;
  return Value_T(std::move(out));
}

// adds the bias vector b (size M) to every row of A (shape [..., M])
inline Value_T add_bias(const Value_T &A, const Value_T &b) {
  OP::check(!A.shape().empty() && A.shape().back() == b.size(),
            "AD::add_bias: bias size must equal A's last dimension");
  const size_t M = b.size();
  const size_t rows = A.size() / M;

  auto out = std::make_shared<Tensor>();
  out->shape = A.shape();
  out->data.resize(A.size());
  for (size_t r = 0; r < rows; r++)
    for (size_t m = 0; m < M; m++)
      out->data[r * M + m] = A.data()[r * M + m] + b.data()[m];

  out->parents = {A.tensor, b.tensor};
  out->local_backward = &OP::backward_add_bias;
  return Value_T(std::move(out));
}

inline Value_T conv2d(const Value_T &X, const Value_T &Wt, const Value_T &b,
                      uint32_t stride = 1, uint32_t pad = 0) {

  OP::check(X.shape().size() == 4 && Wt.shape().size() == 4,
            "AD::conv2d: X must be [N,C,H,W] and W must be [F,C,KH,KW]");

  const uint32_t N = X.shape()[0], C = X.shape()[1], H = X.shape()[2],
                 W = X.shape()[3];
  const uint32_t F = Wt.shape()[0], KH = Wt.shape()[2], KW = Wt.shape()[3];

  OP::check(Wt.shape()[1] == C, "AD::conv2d: channel mismatch");
  OP::check(b.size() == F, "AD::conv2d: bias size must equal filters");
  OP::check(stride >= 1 && H + 2 * pad >= KH && W + 2 * pad >= KW,
            "AD::conv2d: bad stride or kernel larger than padded input");

  const uint32_t OH = (H + 2 * pad - KH) / stride + 1;
  const uint32_t OW = (W + 2 * pad - KW) / stride + 1;
  const size_t CKK = size_t(C) * KH * KW, L = size_t(OH) * OW;

  auto out = std::make_shared<Tensor>();
  out->data.resize(size_t(N) * F * L);
  out->shape = {N, F, OH, OW};

#pragma omp parallel
  {
    std::vector<double> col(CKK * L);
#pragma omp for schedule(static)
    for (int n = 0; n < int(N); n++) {
      OP::im2col(X.data().data() + size_t(n) * C * H * W, C, H, W, KH, KW,
                 stride, pad, OH, OW, col.data());
      double *o = out->data.data() + size_t(n) * F * L;
      for (size_t f = 0; f < F; f++)
        std::fill(o + f * L, o + (f + 1) * L, b.data()[f]);
      OP::gemm(F, L, CKK, Wt.data().data(), col.data(), o);
    }
  }

  out->meta = {N, C, H, W, F, KH, KW, stride, pad, OH, OW};
  out->parents = {X.tensor, Wt.tensor, b.tensor};
  out->local_backward = &OP::backward_conv2d;
  return Value_T(std::move(out));
}

// -------------------------------------------------------------------------------
//                            Adam
//   step() updates every parameter, then zeroes its gradient
//   (backward() adds into leaf gradients, so they must be cleared each step).
// -------------------------------------------------------------------------------

struct Adam {
  std::vector<Value_T> params;
  double lr, beta1, beta2, eps;
  uint64_t t = 0;
  std::vector<std::vector<double>> m, v;

  Adam(std::vector<Value_T> p, double lr_ = 1e-3, double beta1_ = 0.9,
       double beta2_ = 0.999, double eps_ = 1e-8)
      : params(std::move(p)), lr(lr_), beta1(beta1_), beta2(beta2_), eps(eps_),
        m(params.size()), v(params.size()) {}

  void step() {
    t++;
    // Bias corrections, folded into two constants so the inner loop only
    // does multiplies (plus one sqrt and one divide).
    const double step_size = lr / (1.0 - std::pow(beta1, double(t)));
    const double inv_bc2 = 1.0 / (1.0 - std::pow(beta2, double(t)));
    for (size_t i = 0; i < params.size(); i++) {
      Tensor &p = *params[i].tensor;
      if (p.gradient.size() != p.data.size())
        continue;
      m[i].resize(p.data.size(), 0.0);
      v[i].resize(p.data.size(), 0.0);
      double *mi = m[i].data(), *vi = v[i].data();
      for (size_t j = 0; j < p.data.size(); j++) {
        const double g = p.gradient[j];
        mi[j] = beta1 * mi[j] + (1.0 - beta1) * g;
        vi[j] = beta2 * vi[j] + (1.0 - beta2) * g * g;
        p.data[j] -= step_size * mi[j] / (std::sqrt(vi[j] * inv_bc2) + eps);
      }
      std::fill(p.gradient.begin(), p.gradient.end(), 0.0);
    }
  }
};

} // namespace AD
