#pragma once

#include "telex/layer/decode_preprocessing.hpp"
#include "telex/nonlinear/silu.hpp"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace reference {
using telex::Matrix;

inline Matrix linear(const Matrix &input, const Matrix &weight) {
  Matrix output(input.size(), std::vector<double>(weight.size()));
  for (std::size_t lane = 0; lane < input.size(); ++lane)
    for (std::size_t row = 0; row < weight.size(); ++row)
      for (std::size_t column = 0; column < weight[row].size(); ++column)
        output[lane][row] += input[lane][column] * weight[row][column];
  return output;
}

inline Matrix norm(Matrix input, const std::vector<double> &gamma, double eps) {
  for (auto &row : input) {
    double squared = 0.0;
    for (double value : row) squared += value * value;
    const double inverse = 1.0 / std::sqrt(squared / row.size() + eps);
    for (std::size_t j = 0; j < row.size(); ++j) row[j] *= gamma[j] * inverse;
  }
  return input;
}

inline Matrix layer(Matrix hidden, std::vector<std::pair<Matrix, Matrix>> &tail,
    const telex::TransformerLayerWeights &weights, const telex::ModelParams &params,
    std::size_t prefix) {
  const auto normalized = norm(hidden, weights.input_norm, params.rms_norm_eps);
  const auto qw = telex::layer::decode_preprocessing::fuse_llama3_rope_rows(
      weights.W_q, params, params.num_heads, prefix + tail.size());
  const auto kw = telex::layer::decode_preprocessing::fuse_llama3_rope_rows(
      weights.W_k, params, params.num_kv_heads, prefix + tail.size());
  const auto query = linear(normalized, qw);
  tail.push_back({linear(normalized, kw), linear(normalized, weights.W_v)});
  Matrix attention(params.bsz, std::vector<double>(params.hidden_size));
  for (std::size_t lane = 0; lane < params.bsz; ++lane) {
    for (std::size_t head = 0; head < params.num_heads; ++head) {
      const auto kv = head / (params.num_heads / params.num_kv_heads);
      std::vector<double> scores(tail.size());
      double maximum = 0.0;
      for (std::size_t t = 0; t < tail.size(); ++t) {
        for (std::size_t j = 0; j < params.head_size; ++j)
          scores[t] += query[lane][head * params.head_size + j] *
              tail[t].first[lane][kv * params.head_size + j];
        scores[t] /= std::sqrt(params.head_size);
        maximum = std::max(maximum, scores[t]);
      }
      const double prefix_exp = std::exp(-maximum);
      double denominator = prefix * prefix_exp;
      for (double &score : scores) {
        score = std::exp(score - maximum);
        denominator += score;
      }
      for (std::size_t j = 0; j < params.head_size; ++j) {
        double numerator = prefix * prefix_exp * (0.02 + 0.0001 * j);
        for (std::size_t t = 0; t < tail.size(); ++t)
          numerator += scores[t] * tail[t].second[lane][kv * params.head_size + j];
        attention[lane][head * params.head_size + j] = numerator / denominator;
      }
    }
  }
  const auto update = linear(attention, weights.W_o);
  for (std::size_t lane = 0; lane < hidden.size(); ++lane)
    for (std::size_t j = 0; j < hidden[lane].size(); ++j)
      hidden[lane][j] += update[lane][j];
  const auto ffn_input = norm(hidden, weights.post_attn_norm, params.rms_norm_eps);
  auto gate = linear(ffn_input, weights.W_gate);
  const auto up = linear(ffn_input, weights.W_up);
  for (std::size_t lane = 0; lane < gate.size(); ++lane)
    for (std::size_t j = 0; j < gate[lane].size(); ++j)
      gate[lane][j] = telex::nonlinear::silu_plaintext(gate[lane][j]) * up[lane][j];
  const auto down = linear(gate, weights.W_down);
  for (std::size_t lane = 0; lane < hidden.size(); ++lane)
    for (std::size_t j = 0; j < hidden[lane].size(); ++j)
      hidden[lane][j] += down[lane][j];
  return hidden;
}
} // namespace reference
