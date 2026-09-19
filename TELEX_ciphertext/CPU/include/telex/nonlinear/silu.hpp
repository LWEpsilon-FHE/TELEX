#pragma once
#include "telex/types.hpp"
#include "telex/nonlinear/chebyshev.hpp"

#include <array>
#include <cstddef>
#include <seal/seal.h>

namespace telex::nonlinear {

inline constexpr std::size_t kSiluChebyshevDegree = 31;
inline constexpr double kSiluChebyshevLowerBound = -12.0;
inline constexpr double kSiluChebyshevUpperBound = 12.0;
inline constexpr std::size_t kSiluPowerCoefficientCount = 16;
inline constexpr double kSiluNormalized20Range = 20.0;

[[nodiscard]] double silu_plaintext(double input) noexcept;

// Lazily generates and then reuses the standard degree-31 Chebyshev
// interpolant for SiLU on [-12, 12].
[[nodiscard]] const ChebyshevInterpolant &silu_chebyshev_polynomial();

[[nodiscard]] double approximate_silu_plaintext(double input);

// Offline-preprocessed coefficients for
//   P_31(x) = x / 2 + Q(u), u = x^2 / 72 - 1,
// where Q is stored in the ordinary power basis, low order first.
[[nodiscard]] const std::array<double, kSiluPowerCoefficientCount> &
silu_preprocessed_coefficients() noexcept;

[[nodiscard]] double evaluate_preprocessed_silu_plaintext(
    double input) noexcept;

std::vector<seal::Ciphertext> silu(
    std::vector<seal::Ciphertext> &enc_x,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys);

seal::Ciphertext silu(
    seal::Ciphertext &enc_x,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys);

const std::array<double, kSiluPowerCoefficientCount> &
silu_normalized_20_preprocessed_coefficients() noexcept;

double evaluate_preprocessed_silu_normalized_20_plaintext(double input) noexcept;

// Input y=x/20; output is SiLU(x)/20. Six levels, same as unscaled SiLU.
std::vector<seal::Ciphertext> silu_normalized_20(
    const std::vector<seal::Ciphertext> &input,
    const seal::SEALContext &context, const seal::RelinKeys &relin_keys,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients =
        silu_normalized_20_preprocessed_coefficients());

} // namespace telex::nonlinear
