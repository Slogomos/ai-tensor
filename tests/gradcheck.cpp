// Compares each op's backward pass against a finite-difference estimate.
// Build and run with: make test
#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

#include "ai.h"

using namespace AD;

static int failures = 0;

static Value_T random_tensor(std::vector<uint32_t> shape) {
  size_t n = 1;
  for (uint32_t d : shape)
    n *= d;
  std::vector<double> v(n);
  for (auto &x : v)
    x = randFloat(-1.0f, 1.0f);
  return Value_T(std::move(v), std::move(shape));
}

// Checks d(f)/d(x) for every element of every input against central
// differences. f must return a single-number loss.
static void check(const char *name, std::vector<Value_T> inputs,
                  const std::function<Value_T()> &f, double tol = 1e-6) {
  for (auto &x : inputs)
    x.zero_gradient();
  backward(f());

  double worst = 0.0;
  const double h = 1e-6;
  for (auto &x : inputs) {
    std::vector<double> &d = x.tensor->data;
    for (size_t i = 0; i < d.size(); i++) {
      const double keep = d[i];
      d[i] = keep + h;
      const double up = f().data()[0];
      d[i] = keep - h;
      const double down = f().data()[0];
      d[i] = keep;
      worst = std::max(worst, std::abs((up - down) / (2 * h) - x.gradient()[i]));
    }
  }

  const bool ok = worst < tol;
  failures += !ok;
  std::printf("%-30s %s  (max error %.2e)\n", name, ok ? "ok  " : "FAIL", worst);
}

static void expect(const char *name, bool ok) {
  failures += !ok;
  std::printf("%-30s %s\n", name, ok ? "ok  " : "FAIL");
}

int main() {
  srand(1);

  // matmul with non-square shapes, so a transposed index would be caught
  Value_T A = random_tensor({3, 5}), B = random_tensor({5, 4});
  Value_T R = random_tensor({3, 4});
  check("matmul", {A, B}, [&] {
    return softmax_cross_entropy(matmul(A, B) * R, {0, 3, 1});
  });

  Value_T X = random_tensor({4, 3}), W = random_tensor({3, 6});
  Value_T b = random_tensor({6});
  const std::vector<uint32_t> y = {5, 0, 2, 2};
  check("mlp + softmax_cross_entropy", {X, W, b}, [&] {
    return softmax_cross_entropy(relu(add_bias(matmul(X, W), b)), y);
  });
  check("mlp + softmax + cross_entropy", {X, W, b}, [&] {
    return cross_entropy_loss(softmax(relu(add_bias(matmul(X, W), b))), y);
  });

  // Fused and unfused losses must agree on ordinary inputs.
  Value_T Z = random_tensor({4, 6});
  const double fused = softmax_cross_entropy(Z, y).data()[0];
  const double plain = cross_entropy_loss(softmax(Z), y).data()[0];
  expect("fused loss == unfused loss", std::abs(fused - plain) < 1e-12);

  // A confidently wrong guess must still get the full gradient (p - onehot).
  Value_T wrong(std::vector<double>{0.0, 40.0}, {1, 2});
  wrong.zero_gradient();
  Value_T loss = softmax_cross_entropy(wrong, {0});
  backward(loss);
  expect("confidently wrong gradient",
         std::abs(wrong.gradient()[0] + 1.0) < 1e-9 &&
             std::abs(wrong.gradient()[1] - 1.0) < 1e-9);
  expect("confidently wrong loss", std::abs(loss.data()[0] - 40.0) < 1e-9);

  // Adam should drive a simple quadratic, sum((w - 3)^2), to its minimum.
  Value_T w(std::vector<double>{0.0, -2.0, 5.0});
  Adam opt({w}, 0.1);
  for (int i = 0; i < 2000; i++) {
    Value_T d = w - 3.0;
    // backward() seeds every output element with 1, so backward on the
    // element-wise squares gives the gradient of their sum.
    backward(d * d);
    opt.step(); // also clears w's gradient
  }
  bool near = true;
  for (double v : w.data())
    near = near && std::abs(v - 3.0) < 1e-3;
  expect("adam converges", near);

  std::printf("\n%s\n", failures ? "SOME CHECKS FAILED" : "all checks passed");
  return failures ? 1 : 0;
}
