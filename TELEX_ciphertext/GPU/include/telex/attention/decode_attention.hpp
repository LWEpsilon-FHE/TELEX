#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/types.hpp"

#include <phantom.h>

#include <vector>

namespace telex::attention {

struct DecodeAttentionBranch {
  PhantomCiphertext denominator;
  PhantomCiphertext numerator;
};

struct DecodeAttentionBranchTiming {
  double score_and_exponential_wall_seconds{};
  double value_wall_seconds{};
};

std::vector<PhantomCiphertext> expand_query_head(
    const PhantomCiphertext &packed_query_head,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params);

DecodeAttentionBranch cache_branch(
    const std::vector<PhantomCiphertext> &expanded_query_head,
    const std::vector<PhantomCiphertext> &key_cache_head,
    const std::vector<PhantomCiphertext> &value_cache_head,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &score_bias = {},
    DecodeAttentionBranchTiming *timing = nullptr,
    double exponential_root_scale = 1.0);

DecodeAttentionBranch vector_branch(
    const PhantomCiphertext &packed_query_head,
    const PhantomCiphertext &packed_key_head,
    const PhantomCiphertext &packed_value_head,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &score_bias = {},
    DecodeAttentionBranchTiming *timing = nullptr,
    double exponential_root_scale = 1.0);

PhantomCiphertext merge_normalize(
    DecodeAttentionBranch cache,
    DecodeAttentionBranch current,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params);

PhantomCiphertext merge_normalize(
    std::vector<DecodeAttentionBranch> branches,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params);

} // namespace telex::attention
