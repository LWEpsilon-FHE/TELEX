#pragma once

#include "telex/types.hpp"

#include <cstddef>
#include <vector>

namespace telex::layer::decode_preprocessing {

// Fold an RMSNorm learned weight into the input columns of an [out][in]
// projection. The returned matrix satisfies
//
//   fused[out][in] = weight[out][in] * gamma[in] * scalar.
//
// The input matrix and gamma vector are not modified.
Matrix fuse_rmsnorm_columns(
    const Matrix &weight,
    const std::vector<double> &gamma,
    double scalar = 1.0);

// Fold the Llama 3.x RoPE rotation at position into the output rows of one
// [out][in] projection. Rows are grouped by head and use the split-half
// rotate_half convention: row i is paired with row i + head_size / 2.
//
// num_heads is explicit so the same function supports Q and K projections,
// whose head counts differ under grouped-query attention.
Matrix fuse_llama3_rope_rows(
    const Matrix &weight,
    const ModelParams &params,
    std::size_t num_heads,
    std::size_t position);

struct FusedQKProjectionWeights {
  Matrix query;
  Matrix key;
};

// Convenience entry point for decode preprocessing. RMSNorm is folded into
// both projections first, then position-specific RoPE is folded into their
// output rows. query_scalar is useful for fusing the attention scale into Q.
FusedQKProjectionWeights fuse_rmsnorm_and_rope_qk(
    const Matrix &query_weight,
    const Matrix &key_weight,
    const std::vector<double> &gamma,
    const ModelParams &params,
    std::size_t position,
    double query_scalar = 1.0,
    double key_scalar = 1.0);

} // namespace telex::layer::decode_preprocessing
