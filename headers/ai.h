#pragma once

#include "graph_autodiff.h"
#include "graph_ml_ops.h"

#include <cmath>
#include <cstdlib>

inline float randFloat(float min, float max) {
  return min + (float)rand() / RAND_MAX * (max - min);
}

class Layer {
private:
  size_t NODES, OUT;
  std::vector<AD::Value> weights;
  std::vector<AD::Value> biases;

public:
  Layer(size_t nodes, size_t nodesOUT) : NODES(nodes), OUT(nodesOUT) {
    float scale = std::sqrt(2.0f / NODES);

    weights.resize(NODES * OUT);
    for (auto &w : weights)
      w = randFloat(-1.0f, 1.0f) * scale * std::sqrt(3.0f);

    biases.resize(OUT);
    for (size_t i = 0; i < OUT; i++) {
      biases[i] = 0;
    }
  }

  std::vector<AD::Value> forward(const std::vector<AD::Value> &input,
                                 bool isOutput) const {
    std::vector<AD::Value> outPut;
    outPut.reserve(OUT);

    for (size_t i = 0; i < OUT; i++) {
      const AD::Value *row = &weights[i * NODES];
      AD::Value sum = biases[i];

      for (size_t j = 0; j < NODES; j++)
        sum += input[j] * row[j];

      outPut.push_back(isOutput ? sum : AD::relu(sum));
    }

    return outPut;
  }

  void collect(std::vector<AD::Value> &out) const {
    for (auto &w : weights)
      out.push_back(w);

    for (auto &b : biases)
      out.push_back(b);
  }
};

class network {
private:
  std::vector<Layer> layers;
  std::vector<AD::Value> params;

public:
  network(const std::vector<size_t> &layerSizes) {
    for (size_t i = 0; i < layerSizes.size() - 1; i++)
      layers.emplace_back(layerSizes[i], layerSizes[i + 1]);

    for (auto &layer : layers)
      layer.collect(params);
  }

  std::vector<AD::Value> run(const std::vector<double> &input) const {
    std::vector<AD::Value> activations(input.begin(), input.end());

    for (size_t i = 0; i < layers.size(); i++)
      activations = layers[i].forward(activations, i == layers.size() - 1);

    return activations;
  }

  void zero_grad() {
    for (auto &p : params)
      p.zero_gradient();
  }

  double accumulate(const std::vector<double> &x, size_t label) {
    AD::Value loss = AD::cross_entropy_loss(run(x), label);
    AD::backward(loss);

    return loss.data();
  }

  void step(double lr, size_t batch) {
    for (auto &p : params)
      p.set_data(p.data() - lr / batch * p.gradient());
  }

  double train(const std::vector<double> &input, size_t label, double lr) {
    AD::Value loss = AD::cross_entropy_loss(run(input), label);

    for (auto &p : params)
      p.zero_gradient();

    AD::backward(loss);

    for (auto &p : params)
      p.set_data(p.data() - lr * p.gradient());

    return loss.data();
  }

  size_t prediction(const std::vector<double> &input) const {
    auto out = run(input);

    size_t best = 0;
    for (size_t i = 1; i < out.size(); i++)
      if (out[i].data() > out[best].data())
        best = i;

    return best;
  }
};
