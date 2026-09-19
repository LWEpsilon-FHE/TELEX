#pragma once

#include "telex/types.hpp"

#include <seal/seal.h>

#include <vector>

namespace telex::attention {

// One half of decode attention before the final division:
//   denominator = sum(exp(score))
//   numerator   = sum(exp(score) * V)
// Both ciphertexts use slot = feature * batch_size + batch. The denominator
// is repeated over every feature block.
struct DecodeAttentionBranch {
  seal::Ciphertext denominator;
  seal::Ciphertext numerator;
};

// Expands one packed query head
//   slot = feature * batch_size + batch
// into one ciphertext per feature, with that feature repeated as
//   slot = sequence * batch_size + batch.
// The operation consumes one level for the feature mask; rotations do not
// consume levels.
std::vector<seal::Ciphertext> expand_query_head(
    const seal::Ciphertext &packed_query_head,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys);

// Computes the historical-cache half of one attention head. Query, key, and
// value cache vectors contain exactly head_size ciphertexts in repeated-column
// layout. The returned numerator is packed by feature; the denominator is
// repeated over all feature blocks. score_bias is either empty or a fully
// packed slot_count vector and is added after qK^T, before exp, without
// consuming a level. For the returned denominator to remain feature-repeated,
// every sequence-block bias must use the same per-batch value across the
// feature dimension expected by that branch. Q/K projection weights are
// expected to have already fused RoPE and exactly one 1/sqrt(head_size)
// attention scale factor.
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

// Computes the current-token half of one attention head. Q, K, and V use the
// packed slot layout feature * batch_size + batch. score_bias follows the same
// empty-or-slot_count convention as cache_branch and must repeat the same
// per-batch score shift over all feature blocks.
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

// Aligns and merges the cache/current numerators and denominators, then
// returns numerator / denominator using telex::nonlinear::softmax.
seal::Ciphertext merge_normalize(
    DecodeAttentionBranch cache,
    DecodeAttentionBranch current,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys);

// Multi-token overload. Each branch may represent one historical packed K/V
// token, the current packed K/V token, or one column-cache chunk. All
// numerators and denominators are aligned and accumulated before a single
// normalization. Adding more branches increases work but not multiplicative
// depth.
seal::Ciphertext merge_normalize(
    std::vector<DecodeAttentionBranch> branches,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys);

} // namespace telex::attention
