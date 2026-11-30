#pragma once

#include "graph_autodiff_T.h"
#include "graph_ml_ops_T.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

inline float randFloat(float min, float max) {
  return min + (float)rand() / RAND_MAX * (max - min);
}

// One fully connected layer. It works on a whole batch at once:
//   input [N, IN]  ->  output [N, OUT]
class Layer {
private:
  uint32_t IN, OUT;
  AD::Value_T weights; // [IN, OUT]
  AD::Value_T biases;  // [OUT]

public:
  Layer(uint32_t in, uint32_t out) : IN(in), OUT(out) {
    float scale = std::sqrt(2.0f / IN);

    // Filled in the same order as the scalar version (all of one output's
    // weights, then the next), so both versions start from the same weights.
    std::vector<double> w(size_t(IN) * OUT);
    for (uint32_t o = 0; o < OUT; o++)
      for (uint32_t i = 0; i < IN; i++)
        w[size_t(i) * OUT + o] =
            randFloat(-1.0f, 1.0f) * scale * std::sqrt(3.0f);

    weights = AD::Value_T(std::move(w), {IN, OUT});
    biases = AD::Value_T(std::vector<double>(OUT, 0.0), {OUT});
  }

  AD::Value_T forward(const AD::Value_T &input, bool isOutput) const {
    AD::Value_T sum = AD::add_bias(AD::matmul(input, weights), biases);
    return isOutput ? sum : AD::relu(sum);
  }

  void collect(std::vector<AD::Value_T> &out) const {
    out.push_back(weights);
    out.push_back(biases);
  }
};

class network {
private:
  std::vector<Layer> layers;
  std::vector<AD::Value_T> params;

public:
  network(const std::vector<uint32_t> &layerSizes) {
    for (size_t i = 0; i < layerSizes.size() - 1; i++)
      layers.emplace_back(layerSizes[i], layerSizes[i + 1]);

    for (auto &layer : layers)
      layer.collect(params);
  }

  // X is [N, inputs], one example per row. Returns [N, outputs] scores.
  AD::Value_T run(const AD::Value_T &X) const {
    AD::Value_T activations = X;

    for (size_t i = 0; i < layers.size(); i++)
      activations = layers[i].forward(activations, i == layers.size() - 1);

    return activations;
  }

  void zero_grad() {
    for (auto &p : params)
      p.zero_gradient();
  }

  // Forward and backward pass for a whole batch. Gradients add up in the
  // parameters until zero_grad(). Returns the batch's mean loss.
  double accumulate(const AD::Value_T &X, const std::vector<uint32_t> &labels) {
    // softmax_cross_entropy takes the raw scores and applies softmax itself,
    // which keeps the gradient correct even for confidently wrong guesses.
    AD::Value_T loss = AD::softmax_cross_entropy(run(X), labels);
    AD::backward(loss);

    return loss.data()[0];
  }

  // Plain gradient descent. The loss is already the mean over the batch,
  // so the gradient doesn't need dividing by the batch size.
  void step(double lr) {
    for (auto &p : params) {
      AD::Tensor &t = *p.tensor;
      if (t.gradient.size() != t.data.size())
        continue;

      for (size_t i = 0; i < t.data.size(); i++)
        t.data[i] -= lr * t.gradient[i];
    }
  }

  double train(const AD::Value_T &X, const std::vector<uint32_t> &labels,
               double lr) {
    zero_grad();
    double loss = accumulate(X, labels);
    step(lr);

    return loss;
  }

  // The highest-scoring output for each row of X.
  std::vector<uint32_t> prediction(const AD::Value_T &X) const {
    AD::Value_T out = run(X);
    const size_t K = out.shape().back();
    const size_t N = out.size() / K;
    const double *s = out.data().data();

    std::vector<uint32_t> best(N, 0);
    for (size_t n = 0; n < N; n++)
      for (size_t k = 1; k < K; k++)
        if (s[n * K + k] > s[n * K + best[n]])
          best[n] = uint32_t(k);

    return best;
  }

  // For optimizers such as AD::Adam.
  const std::vector<AD::Value_T> &parameters() const { return params; }
};
