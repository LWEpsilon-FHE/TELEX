#pragma once
#include "telex/types.hpp"
#include <seal/seal.h>

#include <cstddef>
#include <optional>
#include <vector>

namespace telex::nonlinear {

// input X is repeated column packing
std::vector<seal::Ciphertext> input_RMSNorm(
    std::vector<seal::Ciphertext> &enc_x,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const std::vector<double> &norm_weight = {});

// Computes 1 / sqrt(alpha * (mean(x^2) + epsilon)) for row-packed states.
// Fold sqrt(alpha) into the following projection weights to recover RMSNorm.
// When statistics_chain_index is set, a copy of each input ciphertext is
// first moved to that chain index. The input ciphertexts themselves remain
// unchanged, which allows the single inverse-RMS ciphertext to be refreshed
// independently before it is applied to the original packed hidden state.
seal::Ciphertext compute_packed_inverse_rms(
    const std::vector<seal::Ciphertext> &enc_x,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    std::optional<std::size_t> statistics_chain_index = std::nullopt,
    double statistic_alpha = 1.0);

// Applies a previously computed (or refreshed) inverse RMS to a row-packed
// hidden state and optionally applies the learned per-feature RMSNorm weight.
std::vector<seal::Ciphertext> apply_packed_inverse_rms(
    const std::vector<seal::Ciphertext> &enc_x,
    const seal::Ciphertext &inverse_rms,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const std::vector<double> &norm_weight = {});

// input is row packing
std::vector<seal::Ciphertext> post_attn_RMSNorm(
    std::vector<seal::Ciphertext> &enc_att,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    const std::vector<double> &norm_weight = {});

} // namespace telex::nonlinear
