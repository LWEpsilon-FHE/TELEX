#pragma once

#include "telex/types.hpp"

#include <seal/seal.h>

#include <vector>

namespace telex::cache {

std::vector<seal::Ciphertext> VecPlainMatrixMultCache_full(
    const std::vector<seal::Ciphertext> &enc_vec,
    const Matrix &weight_matrix,
    const seal::SEALContext &context);

seal::Ciphertext VecCipherMatrixMultCache_single_head(
    std::vector<seal::Ciphertext> &enc_vec,
    std::vector<seal::Ciphertext> &enc_matrix,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys
);

} // namespace telex::cache
