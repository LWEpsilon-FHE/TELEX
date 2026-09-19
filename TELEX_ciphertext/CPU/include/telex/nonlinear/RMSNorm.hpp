#pragma once
#include "telex/types.hpp"
#include <seal/seal.h>

#include <cstddef>
#include <optional>
#include <vector>

namespace telex::nonlinear {

std::vector<seal::Ciphertext> input_RMSNorm(
    std::vector<seal::Ciphertext> &enc_x,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const std::vector<double> &norm_weight = {});

seal::Ciphertext compute_packed_inverse_rms(
    const std::vector<seal::Ciphertext> &enc_x,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    std::optional<std::size_t> statistics_chain_index = std::nullopt,
    double statistic_alpha = 1.0);

std::vector<seal::Ciphertext> apply_packed_inverse_rms(
    const std::vector<seal::Ciphertext> &enc_x,
    const seal::Ciphertext &inverse_rms,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const std::vector<double> &norm_weight = {});

std::vector<seal::Ciphertext> post_attn_RMSNorm(
    std::vector<seal::Ciphertext> &enc_att,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    const std::vector<double> &norm_weight = {});

} // namespace telex::nonlinear
