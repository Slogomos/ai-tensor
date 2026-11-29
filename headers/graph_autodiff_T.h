#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace AD {

struct Tensor {
  std::vector<double> data{};
  std::vector<double> gradient{};
  std::vector<uint32_t> shape{};

  std::vector<std::shared_ptr<Tensor>> parents{};
  void (*local_backward)(Tensor &self) = nullptr;

  double constant = 0.0;
  std::vector<uint32_t> meta{};
  std::vector<uint32_t> cache{};

  uint64_t visited = 0;

  Tensor() = default;
  Tensor(const Tensor &) = delete;
  Tensor &operator=(const Tensor &) = delete;

  ~Tensor() {
    std::vector<std::shared_ptr<Tensor>> stack;

    for (auto &p : parents)
      if (p)
        stack.push_back(std::move(p));
    parents.clear();

    while (!stack.empty()) {
      auto n = std::move(stack.back());
      stack.pop_back();

      if (n.use_count() == 1) {
        for (auto &p : n->parents)
          if (p)
            stack.push_back(std::move(p));
        n->parents.clear();
      }
    }
  }
};

struct Value_T {
  std::shared_ptr<Tensor> tensor;

  Value_T() : Value_T(std::vector<double>{0.0}) {}
  Value_T(std::vector<double> x) : Value_T(std::move(x), {}) {}
  Value_T(std::vector<double> x, std::vector<uint32_t> dims)
      : tensor(std::make_shared<Tensor>()) {
    if (dims.empty())
      dims = {static_cast<uint32_t>(x.size())};

    size_t count = 1;
    for (uint32_t d : dims)
      count *= d;

    if (count != x.size())
      throw std::invalid_argument(
          "AD::Value_T: shape does not match data size");

    tensor->data = std::move(x);
    tensor->shape = std::move(dims);
  }
  explicit Value_T(std::shared_ptr<Tensor> x) : tensor(std::move(x)) {}

  const std::vector<double> &data() const { return tensor->data; }
  const std::vector<double> &gradient() const { return tensor->gradient; }
  const std::vector<uint32_t> &shape() const { return tensor->shape; }
  size_t size() const { return tensor->data.size(); }

  void zero_gradient() const {
    tensor->gradient.assign(tensor->data.size(), 0.0);
  }

  void set_data(std::vector<double> x) const {
    if (x.size() != tensor->data.size())
      tensor->shape = {static_cast<uint32_t>(x.size())};

    tensor->data = std::move(x);
  }
};

inline void backward(const std::shared_ptr<Tensor> &tensor) {
  thread_local std::vector<Tensor *> topology;
  thread_local std::vector<std::pair<Tensor *, size_t>> stack;

  static std::atomic<uint64_t> next_epoch{0};
  const uint64_t epoch = ++next_epoch;

  topology.clear();
  stack.clear();

  tensor->visited = epoch;
  stack.push_back({tensor.get(), 0});

  while (!stack.empty()) {
    Tensor *n = stack.back().first;
    size_t i = stack.back().second;

    if (i < n->parents.size()) {
      stack.back().second = i + 1;
      Tensor *p = n->parents[i].get();

      if (p && p->visited != epoch) {
        p->visited = epoch;
        stack.push_back({p, 0});
      }
    } else {
      topology.push_back(n);
      stack.pop_back();
    }
  }

  for (Tensor *n : topology)
    if (n->parents.size() > 0 || n->gradient.size() != n->data.size())
      n->gradient.assign(n->data.size(), 0.0);

  tensor->gradient.assign(tensor->data.size(), 1.0);

  for (auto it = topology.rbegin(); it != topology.rend(); it++) {
    Tensor *n = *it;
    if (n->local_backward)
      n->local_backward(*n);
  }

  constexpr size_t kKeep = size_t(1) << 16;
  if (topology.capacity() > kKeep)
    std::vector<Tensor *>().swap(topology);
  if (stack.capacity() > kKeep)
    std::vector<std::pair<Tensor *, size_t>>().swap(stack);
}

inline void backward(const Value_T &v) { backward(v.tensor); }

// -------------------------------------------------------------------------------
//                            Operation Helper Function
// -------------------------------------------------------------------------------

namespace OP {

// -------------------------------
// Binary Helpers
// -------------------------------

template <class op> void backward_binary(Tensor &self) {
  Tensor &a = *self.parents[0];
  Tensor &b = *self.parents[1];

  const size_t size = self.data.size();
  const size_t size_a = (a.data.size() == size) ? 1 : 0;
  const size_t size_b = (b.data.size() == size) ? 1 : 0;

  for (size_t i = 0; i < size; i++) {
    const double x = a.data[i * size_a];
    const double y = b.data[i * size_b];
    const double gradient = self.gradient[i];
    const double out = self.data[i];

    a.gradient[i * size_a] += gradient * op::dx(x, y, out);
    b.gradient[i * size_b] += gradient * op::dy(x, y, out);
  }
}

template <class op> Value_T make_binary(const Value_T &A, const Value_T &B) {
  const Tensor &a = *A.tensor;
  const Tensor &b = *B.tensor;
  const size_t size_a = a.data.size();
  const size_t size_b = b.data.size();

  const Tensor *like;
  if (size_a == size_b && a.shape == b.shape)
    like = &a;
  else if (size_b == 1)
    like = &a;
  else if (size_a == 1)
    like = &b;
  else
    throw std::invalid_argument("AD: shape mismatch in element-wise op");

  const size_t n = like->data.size();
  const size_t na = (size_a == n) ? 1 : 0;
  const size_t nb = (size_b == n) ? 1 : 0;

  auto out = std::make_shared<Tensor>();
  out->shape = like->shape;
  out->data.resize(n);
  for (size_t i = 0; i < n; i++)
    out->data[i] = op::f(a.data[i * na], b.data[i * nb]);

  out->parents = {A.tensor, B.tensor};
  out->local_backward = &backward_binary<op>;

  return Value_T(std::move(out));
}

// -------------------------------
// Unary Helpers
// -------------------------------

template <class op> void backward_unary(Tensor &self) {
  Tensor &a = *self.parents[0];

  const double c = self.constant;

  for (size_t i = 0; i < self.data.size(); i++) {
    a.gradient[i] += self.gradient[i] * op::d(a.data[i], self.data[i], c);
  }
}

template <class op> Value_T make_unary(const Value_T &A, double c = 0.0) {
  const Tensor &a = *A.tensor;
  const size_t size = a.data.size();

  auto out = std::make_shared<Tensor>();
  out->shape = a.shape;
  out->data.resize(size);
  for (size_t i = 0; i < size; i++)
    out->data[i] = op::f(a.data[i], c);

  out->constant = c;
  out->parents = {A.tensor};
  out->local_backward = backward_unary<op>;

  return Value_T(std::move(out));
}

// -------------------------------
// Arithmetic Structs
// -------------------------------

struct Add {
  static double f(double x, double y) { return x + y; }
  static double dx(double, double, double) { return 1.0; }
  static double dy(double, double, double) { return 1.0; }
};
struct Sub {
  static double f(double x, double y) { return x - y; }
  static double dx(double, double, double) { return 1.0; }
  static double dy(double, double, double) { return -1.0; }
};
struct Mul {
  static double f(double x, double y) { return x * y; }
  static double dx(double x, double y, double) { return y; }
  static double dy(double x, double y, double) { return x; }
};
struct Div {
  static double f(double x, double y) { return x / y; }
  static double dx(double x, double y, double) { return 1.0 / y; }
  static double dy(double x, double y, double out) { return -out / y; }
};

// -------------------------------
// Scalar Arithmetic Structs
// -------------------------------

struct AddC {
  static double f(double x, double c) { return x + c; }
  static double d(double, double, double) { return 1.0; }
};
struct SubC {
  static double f(double x, double c) { return x - c; }
  static double d(double, double, double) { return 1.0; }
};
struct RSubC {
  static double f(double x, double c) { return c - x; }
  static double d(double, double, double) { return -1.0; }
};
struct MulC {
  static double f(double x, double c) { return x * c; }
  static double d(double, double, double c) { return c; }
};
struct DivC {
  static double f(double x, double c) { return x / c; }
  static double d(double, double, double c) { return 1.0 / c; }
};
struct RDivC {
  static double f(double x, double c) { return c / x; }
  static double d(double x, double out, double) { return -out / x; }
};
struct Neg {
  static double f(double x, double) { return -x; }
  static double d(double, double, double) { return -1.0; }
};

// -------------------------------
// Unary Functions Structs
// -------------------------------

struct Sin {
  static double f(double x, double) { return std::sin(x); }
  static double d(double x, double, double) { return std::cos(x); }
};
struct Cos {
  static double f(double x, double) { return std::cos(x); }
  static double d(double x, double, double) { return -std::sin(x); }
};
struct Tan {
  static double f(double x, double) { return std::tan(x); }
  static double d(double, double out, double) { return 1.0 + out * out; }
};
struct Tanh {
  static double f(double x, double) { return std::tanh(x); }
  static double d(double, double out, double) { return 1.0 - out * out; }
};
struct Exp {
  static double f(double x, double) { return std::exp(x); }
  static double d(double, double out, double) { return out; }
};
struct Log {
  static double f(double x, double) { return std::log(x); }
  static double d(double x, double, double) { return 1.0 / x; }
};
struct Log2 {
  static double f(double x, double) { return std::log2(x); }
  static double d(double x, double, double) { return 1.0 / (x * std::log(2)); }
};
struct Log10 {
  static double f(double x, double) { return std::log10(x); }
  static double d(double x, double, double) { return 1.0 / (x * std::log(10)); }
};

} // namespace OP

// -------------------------------------------------------------------------------
//                            Overloads
// -------------------------------------------------------------------------------

// -------------------------------
// Operation Overloads
// -------------------------------

inline Value_T operator+(const Value_T &a, const Value_T &b) {
  return OP::make_binary<OP::Add>(a, b);
}
inline Value_T operator-(const Value_T &a, const Value_T &b) {
  return OP::make_binary<OP::Sub>(a, b);
}
inline Value_T operator*(const Value_T &a, const Value_T &b) {
  return OP::make_binary<OP::Mul>(a, b);
}
inline Value_T operator/(const Value_T &a, const Value_T &b) {
  return OP::make_binary<OP::Div>(a, b);
}

// -------------------------------
// Scalar Overloads
// -------------------------------

inline Value_T operator+(const Value_T &a, double c) {
  return OP::make_unary<OP::AddC>(a, c);
}
inline Value_T operator+(double c, const Value_T &a) { return a + c; }

inline Value_T operator-(const Value_T &a, double c) {
  return OP::make_unary<OP::SubC>(a, c);
}
inline Value_T operator-(double c, const Value_T &a) {
  return OP::make_unary<OP::RSubC>(a, c);
}

inline Value_T operator*(const Value_T &a, double c) {
  return OP::make_unary<OP::MulC>(a, c);
}
inline Value_T operator*(double c, const Value_T &a) { return a * c; }

inline Value_T operator/(const Value_T &a, double c) {
  return OP::make_unary<OP::DivC>(a, c);
}
inline Value_T operator/(double c, const Value_T &a) {
  return OP::make_unary<OP::RDivC>(a, c);
}

inline Value_T operator-(const Value_T &a) {
  return OP::make_unary<OP::Neg>(a);
}

// -------------------------------
// Compound Overloads
// -------------------------------

inline Value_T &operator*=(Value_T &a, const Value_T &b) { return a = a * b; }
inline Value_T &operator/=(Value_T &a, const Value_T &b) { return a = a / b; }
inline Value_T &operator+=(Value_T &a, const Value_T &b) { return a = a + b; }
inline Value_T &operator-=(Value_T &a, const Value_T &b) { return a = a - b; }

inline Value_T &operator*=(Value_T &a, const double &b) { return a = a * b; }
inline Value_T &operator/=(Value_T &a, const double &b) { return a = a / b; }
inline Value_T &operator+=(Value_T &a, const double &b) { return a = a + b; }
inline Value_T &operator-=(Value_T &a, const double &b) { return a = a - b; }

// -------------------------------
// Trigonometric & Hyperbolic Overloads
// -------------------------------

inline Value_T sin(const Value_T &a) { return OP::make_unary<OP::Sin>(a); }
inline Value_T cos(const Value_T &a) { return OP::make_unary<OP::Cos>(a); }
inline Value_T tan(const Value_T &a) { return OP::make_unary<OP::Tan>(a); }
inline Value_T tanh(const Value_T &a) { return OP::make_unary<OP::Tanh>(a); }

// -------------------------------
// Exponent & Logarithm Overloads
// -------------------------------

inline Value_T exp(const Value_T &a) { return OP::make_unary<OP::Exp>(a); }
inline Value_T log(const Value_T &a) { return OP::make_unary<OP::Log>(a); }
inline Value_T log2(const Value_T &a) { return OP::make_unary<OP::Log2>(a); }
inline Value_T log10(const Value_T &a) { return OP::make_unary<OP::Log10>(a); }

} // namespace AD
