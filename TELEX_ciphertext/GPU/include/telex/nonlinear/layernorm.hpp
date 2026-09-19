#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/types.hpp"

#include <vector>
#include <phantom.h>

namespace telex::nonlinear {

struct PackedLayerNormStatistics {
  PhantomCiphertext mean;
  std::vector<PhantomCiphertext> centered;
  PhantomCiphertext scaled_variance;
};

PackedLayerNormStatistics compute_packed_layernorm_statistics(
    const std::vector<PhantomCiphertext> &input,
    he::gpu::Runtime &runtime, const ModelParams &model_params,
    double epsilon = 1.0e-5, double statistic_alpha = 0.125);

std::vector<PhantomCiphertext> apply_packed_layernorm(
    const std::vector<PhantomCiphertext> &centered,
    const PhantomCiphertext &inverse_std, he::gpu::Runtime &runtime,
    const ModelParams &model_params, const std::vector<double> &gamma,
    const std::vector<double> &beta, double statistic_alpha = 0.125);

} // namespace telex::nonlinear
