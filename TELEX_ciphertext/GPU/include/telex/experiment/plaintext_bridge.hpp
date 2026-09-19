#pragma once

#include "telex/types.hpp"

#include <vector>

namespace telex::experiment {

struct PlaintextBridgeWeights {
  std::vector<double> final_norm;
  Matrix projector_in;
  std::vector<double> projector_in_bias;
  Matrix projector_out;
  std::vector<double> projector_out_bias;
  std::vector<double> projector_norm;
  std::vector<double> projector_norm_bias;
};

struct PlaintextBridgeTrace {
  std::vector<double> final_rmsnorm;
  std::vector<double> projector_pre_activation;
  std::vector<double> projector_activation;
  std::vector<double> projector_pre_layernorm;
  double layernorm_mean{};
  double layernorm_variance{};
  std::vector<double> post_projector;
};

[[nodiscard]] PlaintextBridgeTrace apply_plaintext_bridge(
    const std::vector<double> &transformer_output,
    const PlaintextBridgeWeights &weights,
    double final_rmsnorm_eps = 1.0e-5,
    double projector_layernorm_eps = 1.0e-5);

} // namespace telex::experiment
