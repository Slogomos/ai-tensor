#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace AD {

// -------------------------------------------------------------------------------
// Scalar: A Scalar in the computation graph
//    Data      - Value of the scalar
//    Gradient  - d(Final Output) / d(Current Scalar) - filled during
//    backpropagation
//    Parents   - Parent scalars to current scalar
//    Backwards - Local backwards rule
// -------------------------------------------------------------------------------
struct Scalar {
  double data = 0;
  double gradient = 0;

  std::shared_ptr<Scalar> parents[2];
  double local_gradients[2];
  uint8_t n_parents = 0;

  uint64_t visited = 0;

  Scalar() = default;
  Scalar(const Scalar &) = delete;
  Scalar &operator=(const Scalar &) = delete;

  ~Scalar() {
    std::vector<std::shared_ptr<Scalar>> stack;

    for (size_t i = 0; i < n_parents; i++)
      if (parents[i])
        stack.push_back(std::move(parents[i]));

    while (!stack.empty()) {
      auto n = std::move(stack.back());
      stack.pop_back();

      if (n.use_count() == 1) {
        for (size_t i = 0; i < n->n_parents; i++)
          if (n->parents[i])
            stack.push_back(std::move(n->parents[i]));

        n->n_parents = 0;
      }
    }
  }
};

// -------------------------------------------------------------------------------
//                          Value: A Scalar Handler
// -------------------------------------------------------------------------------
struct Value {
  std::shared_ptr<Scalar> scalar;

  Value() : Value(0.0) {}
  Value(double x) : scalar(std::make_shared<Scalar>()) { scalar->data = x; }
  explicit Value(std::shared_ptr<Scalar> p) : scalar(std::move(p)) {}

  double data() const { return scalar->data; }
  double gradient() const { return scalar->gradient; }
  void zero_gradient() const { scalar->gradient = 0.0; }
  void set_data(double x) const { scalar->data = x; }
};

inline void backward(const std::shared_ptr<Scalar> &scalar) {
  thread_local std::vector<Scalar *> topology;
  thread_local std::vector<std::pair<Scalar *, int>> stack;

  static std::atomic<uint64_t> next_epoch{0};
  const uint64_t epoch = ++next_epoch;

  topology.clear();
  stack.clear();

  scalar->visited = epoch;
  stack.push_back({scalar.get(), 0});

  while (!stack.empty()) {
    Scalar *n = stack.back().first;
    size_t i = stack.back().second;

    if (i < n->n_parents) {
      stack.back().second = i + 1;
      Scalar *p = n->parents[i].get();

      if (p->visited != epoch) {
        p->visited = epoch;
        stack.push_back({p, 0});
      }
    } else {
      topology.push_back(n);
      stack.pop_back();
    }
  }

  for (Scalar *n : topology)
    if (n->n_parents > 0)
      n->gradient = 0.0;

  scalar->gradient = 1.0;
  for (auto it = topology.rbegin(); it != topology.rend(); it++) {
    Scalar *n = *it;
    for (size_t i = 0; i < n->n_parents; i++)
      n->parents[i]->gradient += n->local_gradients[i] * n->gradient;
  }

  constexpr size_t kKeep = size_t(1) << 16;
  if (topology.capacity() > kKeep)
    std::vector<Scalar *>().swap(topology);
  if (stack.capacity() > kKeep)
    std::vector<std::pair<Scalar *, int>>().swap(stack);
}

inline void backward(const Value &v) {backward(v.scalar);}

// -------------------------------------------------------------------------------
//                            Operation Helper Function
// -------------------------------------------------------------------------------

inline Value make_Op(double data, const std::shared_ptr<Scalar> &a,
                     const std::shared_ptr<Scalar> &b, double grad_a,
                     double grad_b) {
  auto out = std::make_shared<Scalar>();

  out->data = data;
  out->parents[0] = a;
  out->parents[1] = b;
  out->local_gradients[0] = grad_a;
  out->local_gradients[1] = grad_b;
  out->n_parents = 2;

  return Value(std::move(out));
}

inline Value make_Op(double data, const std::shared_ptr<Scalar> &a,
                     double grad_a) {
  auto out = std::make_shared<Scalar>();

  out->data = data;
  out->parents[0] = a;
  out->local_gradients[0] = grad_a;
  out->n_parents = 1;

  return Value(std::move(out));
}

// -------------------------------------------------------------------------------
//                            Operation Overloads
// -------------------------------------------------------------------------------

inline Value operator*(const Value &a, const Value &b) {
  double x = a.scalar->data, y = b.scalar->data;
  return make_Op(x * y, a.scalar, b.scalar, y, x);
}
inline Value operator/(const Value &a, const Value &b) {
  double x = a.scalar->data, y = b.scalar->data;
  double q = x / y;
  return make_Op(x / y, a.scalar, b.scalar, 1.0 / y, -q / y);
}
inline Value operator+(const Value &a, const Value &b) {
  double x = a.scalar->data, y = b.scalar->data;
  return make_Op(x + y, a.scalar, b.scalar, 1.0, 1.0);
}
inline Value operator-(const Value &a, const Value &b) {
  double x = a.scalar->data, y = b.scalar->data;
  return make_Op(x - y, a.scalar, b.scalar, 1.0, -1.0);
}

// -------------------------------------------------------------------------------
//                            Scalar Overloads
// -------------------------------------------------------------------------------

inline Value operator*(const Value &a, double c) {
  return make_Op(a.scalar->data * c, a.scalar, c);
}
inline Value operator*(double c, const Value &a) { return a * c; }

inline Value operator/(const Value &a, double c) {
  return make_Op(a.scalar->data / c, a.scalar, 1.0 / c);
}
inline Value operator/(double c, const Value &a) {
  double x = a.scalar->data;
  double q = c / x;
  return make_Op(c / x, a.scalar, -q / x);
}

inline Value operator+(const Value &a, double c) {
  return make_Op(a.scalar->data + c, a.scalar, 1.0);
}
inline Value operator+(double c, const Value &a) { return a + c; }

inline Value operator-(const Value &a, double c) {
  return make_Op(a.scalar->data - c, a.scalar, 1.0);
}
inline Value operator-(double c, const Value &a) {
  return make_Op(c - a.scalar->data, a.scalar, -1.0);
}

// -------------------------------------------------------------------------------
//                            Compound Assignment
//
// These rebind the handle to a NEW scalar whose parent is the old one:
// they do not modify a value in place. Never use them to update parameters
// (e.g. `w -= lr * w.gradient()`): every step adds a scalar to w's history,
// so memory and backward() time keep growing. Use set_data() instead.
// (e.g. 'w.set_data(w.data() - lr * w.gradient())')
// -------------------------------------------------------------------------------

inline Value &operator*=(Value &a, const Value &b) { return a = a * b; }
inline Value &operator/=(Value &a, const Value &b) { return a = a / b; }
inline Value &operator+=(Value &a, const Value &b) { return a = a + b; }
inline Value &operator-=(Value &a, const Value &b) { return a = a - b; }

inline Value &operator*=(Value &a, double c) { return a = a * c; }
inline Value &operator/=(Value &a, double c) { return a = a / c; }
inline Value &operator+=(Value &a, double c) { return a = a + c; }
inline Value &operator-=(Value &a, double c) { return a = a - c; }

inline Value operator-(const Value &a) {
  return make_Op(-a.scalar->data, a.scalar, -1.0);
}

// -------------------------------------------------------------------------------
//                            Unary Functions
// -------------------------------------------------------------------------------

// -------------------------------
// Trigonometric & Hyperbolic
// -------------------------------

inline Value sin(const Value &a) {
  double x = a.scalar->data;
  return make_Op(std::sin(x), a.scalar, std::cos(x));
}
inline Value cos(const Value &a) {
  double x = a.scalar->data;
  return make_Op(std::cos(x), a.scalar, -std::sin(x));
}
inline Value tan(const Value &a) {
  double x = a.scalar->data;
  return make_Op(std::tan(x), a.scalar, 1.0 / (std::cos(x) * std::cos(x)));
}
inline Value tanh(const Value &a) {
  double x = std::tanh(a.scalar->data);
  return make_Op(x, a.scalar, 1.0 - x * x);
}

// -------------------------------
// Exponentials & Logarithms
// -------------------------------

inline Value exp(const Value &a) {
  double e = std::exp(a.scalar->data);
  return make_Op(e, a.scalar, e);
}
inline Value log(const Value &a) {
  double l = std::log(a.scalar->data);
  double x = a.scalar->data;
  return make_Op(l, a.scalar, 1.0 / x);
}
inline Value log2(const Value &a) {
  double l = std::log2(a.scalar->data);
  double x = a.scalar->data;
  return make_Op(l, a.scalar, 1.0 / (x * std::log(2)));
}
inline Value log10(const Value &a) {
  double l = std::log10(a.scalar->data);
  double x = a.scalar->data;
  return make_Op(l, a.scalar, 1.0 / (x * std::log(10)));
}

} // namespace AD
