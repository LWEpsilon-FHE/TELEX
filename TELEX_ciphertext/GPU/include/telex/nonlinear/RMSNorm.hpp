#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/types.hpp"

#include <cstddef>
#include <optional>
#include <vector>

#include <phantom.h>

namespace telex::nonlinear {

PhantomCiphertext compute_inverse_sqrt(
    const PhantomCiphertext &input, he::gpu::Runtime &runtime);

std::vector<PhantomCiphertext> input_RMSNorm(
    std::vector<PhantomCiphertext> &enc_x, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &norm_weight = {},
    double statistic_alpha = 1.0);

PhantomCiphertext compute_packed_inverse_rms(
    const std::vector<PhantomCiphertext> &enc_x,
    he::gpu::Runtime &runtime, const ModelParams &model_params,
    std::optional<he::gpu::LogicalLevel> statistics_level = std::nullopt,
    double statistic_alpha = 1.0);

std::vector<PhantomCiphertext> apply_packed_inverse_rms(
    const std::vector<PhantomCiphertext> &enc_x,
    const PhantomCiphertext &inverse_rms, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &norm_weight = {});

std::vector<PhantomCiphertext> post_attn_RMSNorm(
    std::vector<PhantomCiphertext> &enc_att, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &norm_weight = {},
    double statistic_alpha = 1.0);

} // namespace telex::nonlinear
