#pragma once

#include "telex/types.hpp"

#include <seal/seal.h>

#include <vector>

namespace telex::attention {

struct DecodeAttentionBranch {
  seal::Ciphertext denominator;
  seal::Ciphertext numerator;
};

std::vector<seal::Ciphertext> expand_query_head(
    const seal::Ciphertext &packed_query_head,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys);

DecodeAttentionBranch cache_branch(
    const std::vector<seal::Ciphertext> &expanded_query_head,
    const std::vector<seal::Ciphertext> &key_cache_head,
    const std::vector<seal::Ciphertext> &value_cache_head,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    const std::vector<double> &score_bias = {},
    double exponential_root_scale = 1.0);

DecodeAttentionBranch vector_branch(
    const seal::Ciphertext &packed_query_head,
    const seal::Ciphertext &packed_key_head,
    const seal::Ciphertext &packed_value_head,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    const std::vector<double> &score_bias = {},
    double exponential_root_scale = 1.0);

seal::Ciphertext merge_normalize(
    DecodeAttentionBranch cache,
    DecodeAttentionBranch current,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys);

seal::Ciphertext merge_normalize(
    std::vector<DecodeAttentionBranch> branches,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys);

} // namespace telex::attention
