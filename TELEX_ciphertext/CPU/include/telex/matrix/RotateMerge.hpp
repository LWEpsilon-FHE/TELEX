#pragma once
#include "telex/types.hpp"
#include <seal/seal.h>

#include <cstddef>
#include <vector>

namespace telex {

seal::Ciphertext RotateMerge(
    const seal::Ciphertext &input,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys,
    std::size_t step = 0);

} // namespace telex
