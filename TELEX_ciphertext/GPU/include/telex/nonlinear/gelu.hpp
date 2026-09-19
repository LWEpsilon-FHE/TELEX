#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/types.hpp"

#include <cstddef>
#include <vector>
#include <phantom.h>

namespace telex::nonlinear {

inline constexpr double kGeluNormalizedRadius = 40.0;
inline constexpr std::size_t kGeluEvenChebyshevCoefficientCount = 64;
inline constexpr std::size_t kGeluNormalizedDepth = 8;

[[nodiscard]] double gelu_plaintext(double input) noexcept;
[[nodiscard]] const std::vector<double> &gelu_normalized_coefficients();
[[nodiscard]] double evaluate_gelu_normalized_plaintext(
    double input,
    const std::vector<double> &coefficients = gelu_normalized_coefficients());

std::vector<PhantomCiphertext> gelu_normalized(
    const std::vector<PhantomCiphertext> &input,
    he::gpu::Runtime &runtime, const ModelParams &model_params,
    const std::vector<double> &coefficients = gelu_normalized_coefficients());

} // namespace telex::nonlinear
