#pragma once

#include "telex/types.hpp"

#include <seal/seal.h>

#include <vector>

namespace telex::cache {

// XW^T with W stored as [out_features][in_features].
// Returns one ciphertext per output feature and preserves the input slot
// layout inside every ciphertext.
std::vector<seal::Ciphertext> VecPlainMatrixMultCache_full(
    const std::vector<seal::Ciphertext> &enc_vec,
    const Matrix &weight_matrix,
    const seal::SEALContext &context);

//KV Cache layout: column-packing 128 cts, vec_cache: 128 cts -> 1 ct
seal::Ciphertext VecCipherMatrixMultCache_single_head(
    std::vector<seal::Ciphertext> &enc_vec,
    std::vector<seal::Ciphertext> &enc_matrix,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys
);

} // namespace telex::cache
