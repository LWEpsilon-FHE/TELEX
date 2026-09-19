#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/nonlinear/chebyshev.hpp"
#include "telex/types.hpp"

#include <array>
#include <cstddef>
#include <vector>

#include <phantom.h>

namespace telex::nonlinear {

inline constexpr std::size_t kSiluChebyshevDegree = 31;
inline constexpr double kSiluChebyshevLowerBound = -12.0;
inline constexpr double kSiluChebyshevUpperBound = 12.0;
inline constexpr std::size_t kSiluPowerCoefficientCount = 16;
inline constexpr double kSiluNormalized20Range = 20.0;
inline constexpr double kSiluNormalized20LowerBound = -1.0;
inline constexpr double kSiluNormalized20UpperBound = 1.0;

[[nodiscard]] double silu_plaintext(double input) noexcept;
[[nodiscard]] const ChebyshevInterpolant &silu_chebyshev_polynomial();
[[nodiscard]] double approximate_silu_plaintext(double input);
[[nodiscard]] const std::array<double, kSiluPowerCoefficientCount> &
silu_preprocessed_coefficients() noexcept;
[[nodiscard]] double evaluate_preprocessed_silu_plaintext(
    double input) noexcept;

[[nodiscard]] double silu_normalized_20_plaintext(double input) noexcept;
[[nodiscard]] const std::array<double, kSiluPowerCoefficientCount> &
silu_normalized_20_preprocessed_coefficients() noexcept;
[[nodiscard]] double evaluate_preprocessed_silu_normalized_20_plaintext(
    double input) noexcept;
[[nodiscard]] double evaluate_preprocessed_silu_normalized_20_plaintext(
    double input,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients);

std::vector<PhantomCiphertext> silu(
    std::vector<PhantomCiphertext> &enc_x, he::gpu::Runtime &runtime,
    const ModelParams &model_params);

PhantomCiphertext silu(PhantomCiphertext &enc_x,
                       he::gpu::Runtime &runtime,
                       const ModelParams &model_params);

std::vector<PhantomCiphertext> silu_normalized_20(
    std::vector<PhantomCiphertext> &enc_y, he::gpu::Runtime &runtime,
    const ModelParams &model_params);

PhantomCiphertext silu_normalized_20(
    PhantomCiphertext &enc_y, he::gpu::Runtime &runtime,
    const ModelParams &model_params);

std::vector<PhantomCiphertext> silu_normalized_20(
    std::vector<PhantomCiphertext> &enc_y, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients);

PhantomCiphertext silu_normalized_20(
    PhantomCiphertext &enc_y, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients);

} // namespace telex::nonlinear
