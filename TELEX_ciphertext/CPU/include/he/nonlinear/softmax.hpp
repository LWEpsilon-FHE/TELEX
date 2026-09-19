#pragma once

#include <seal/seal.h>

#include <vector>

namespace he {

class Bootstrapper;

seal::Ciphertext exp(
    const seal::Ciphertext &input,
    const seal::SEALContext &context,
    const seal::RelinKeys &relinearization_keys,
    double root_scale = 1.0);

seal::Ciphertext inverse(
    const seal::Ciphertext &input,
    const seal::SEALContext &context,
    const seal::RelinKeys &relinearization_keys,
    int iterations);

} // namespace he
