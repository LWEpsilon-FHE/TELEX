#include "telex/experiment/plaintext_bridge.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace telex::experiment {
namespace {

void require_vector_size(const std::vector<double> &values,
                         std::size_t expected,
                         std::string_view name) {
  if (values.size() != expected) {
    throw std::invalid_argument(
        std::string(name) + " has an unexpected length");
  }
}

void require_matrix_shape(const Matrix &matrix, std::size_t rows,
                          std::size_t columns, std::string_view name) {
  if (matrix.size() != rows) {
    throw std::invalid_argument(
        std::string(name) + " has an unexpected row count");
  }
  for (const auto &row : matrix) {
    if (row.size() != columns) {
      throw std::invalid_argument(
          std::string(name) + " has an unexpected column count");
    }
  }
}

std::vector<double> linear(const std::vector<double> &input,
                           const Matrix &weight,
                           const std::vector<double> &bias,
                           std::string_view name) {
  require_matrix_shape(weight, bias.size(), input.size(), name);
  std::vector<double> output(weight.size(), 0.0);
  for (std::size_t row = 0; row < weight.size(); ++row) {
    double value = bias[row];
    for (std::size_t column = 0; column < input.size(); ++column) {
      value += weight[row][column] * input[column];
    }
    output[row] = value;
  }
  return output;
}

} // namespace

PlaintextBridgeTrace apply_plaintext_bridge(
    const std::vector<double> &transformer_output,
    const PlaintextBridgeWeights &weights, double final_rmsnorm_eps,
    double projector_layernorm_eps) {
  if (transformer_output.empty()) {
    throw std::invalid_argument("plaintext bridge input must not be empty");
  }
  if (!(final_rmsnorm_eps > 0.0) ||
      !(projector_layernorm_eps > 0.0)) {
    throw std::invalid_argument("normalization epsilons must be positive");
  }

  const std::size_t hidden_size = transformer_output.size();
  require_vector_size(weights.final_norm, hidden_size, "final norm");
  require_matrix_shape(weights.projector_in, hidden_size, hidden_size,
                       "projector input weight");
  require_vector_size(weights.projector_in_bias, hidden_size,
                      "projector input bias");
  require_matrix_shape(weights.projector_out, hidden_size, hidden_size,
                       "projector output weight");
  require_vector_size(weights.projector_out_bias, hidden_size,
                      "projector output bias");
  require_vector_size(weights.projector_norm, hidden_size,
                      "projector LayerNorm weight");
  require_vector_size(weights.projector_norm_bias, hidden_size,
                      "projector LayerNorm bias");

  PlaintextBridgeTrace trace;
  trace.final_rmsnorm.resize(hidden_size);
  double mean_square = 0.0;
  for (const double value : transformer_output) {
    mean_square += value * value;
  }
  mean_square /= static_cast<double>(hidden_size);
  const double inverse_rms =
      1.0 / std::sqrt(mean_square + final_rmsnorm_eps);
  for (std::size_t index = 0; index < hidden_size; ++index) {
    trace.final_rmsnorm[index] =
        transformer_output[index] * inverse_rms * weights.final_norm[index];
  }

  trace.projector_pre_activation = linear(
      trace.final_rmsnorm, weights.projector_in,
      weights.projector_in_bias, "projector input weight");
  trace.projector_activation.resize(hidden_size);
  constexpr double inverse_sqrt_two = 0.70710678118654752440;
  for (std::size_t index = 0; index < hidden_size; ++index) {
    const double value = trace.projector_pre_activation[index];
    trace.projector_activation[index] =
        0.5 * value * (1.0 + std::erf(value * inverse_sqrt_two));
  }
  trace.projector_pre_layernorm = linear(
      trace.projector_activation, weights.projector_out,
      weights.projector_out_bias, "projector output weight");

  for (const double value : trace.projector_pre_layernorm) {
    trace.layernorm_mean += value;
  }
  trace.layernorm_mean /= static_cast<double>(hidden_size);
  for (const double value : trace.projector_pre_layernorm) {
    const double centered = value - trace.layernorm_mean;
    trace.layernorm_variance += centered * centered;
  }
  trace.layernorm_variance /= static_cast<double>(hidden_size);
  const double inverse_standard_deviation =
      1.0 /
      std::sqrt(trace.layernorm_variance + projector_layernorm_eps);
  trace.post_projector.resize(hidden_size);
  for (std::size_t index = 0; index < hidden_size; ++index) {
    trace.post_projector[index] =
        (trace.projector_pre_layernorm[index] - trace.layernorm_mean) *
            inverse_standard_deviation * weights.projector_norm[index] +
        weights.projector_norm_bias[index];
  }
  return trace;
}

} // namespace telex::experiment
