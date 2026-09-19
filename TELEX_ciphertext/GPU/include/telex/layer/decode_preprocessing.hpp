#pragma once

#include "telex/types.hpp"

#include <cstddef>
#include <vector>

namespace telex::layer::decode_preprocessing {

Matrix fuse_rmsnorm_columns(
    const Matrix &weight,
    const std::vector<double> &gamma,
    double scalar = 1.0);

Matrix fuse_llama3_rope_rows(
    const Matrix &weight,
    const ModelParams &params,
    std::size_t num_heads,
    std::size_t position);

struct FusedQKProjectionWeights {
  Matrix query;
  Matrix key;
};

FusedQKProjectionWeights fuse_rmsnorm_and_rope_qk(
    const Matrix &query_weight,
    const Matrix &key_weight,
    const std::vector<double> &gamma,
    const ModelParams &params,
    std::size_t position,
    double query_scalar = 1.0,
    double key_scalar = 1.0);

} // namespace telex::layer::decode_preprocessing
