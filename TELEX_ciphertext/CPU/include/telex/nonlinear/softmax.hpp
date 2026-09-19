#pragma once
#include "telex/types.hpp"
#include <seal/seal.h>

#include <cstddef>
#include <vector>

namespace telex::nonlinear {

seal::Ciphertext softmax(
    seal::Ciphertext &u,
    seal::Ciphertext &l,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys
);

}
