#pragma once

#include <seal/seal.h>

#include <vector>

namespace he {

seal::Ciphertext evalLine(
    seal::Ciphertext input,
    seal::Plaintext multiplier,
    seal::Plaintext constant,
    const seal::SEALContext &context);

seal::Ciphertext initGuess(
    seal::Ciphertext input,
    const seal::SEALContext &context);

seal::Ciphertext newtonIter(
    seal::Ciphertext input,
    seal::Ciphertext result,
    int iterations,
    const seal::SEALContext &context,
    const seal::RelinKeys &relinearization_keys);

seal::Ciphertext goldSchmidtIter(
    seal::Ciphertext value,
    seal::Ciphertext estimate,
    int iterations,
    const seal::SEALContext &context,
    const seal::RelinKeys &relinearization_keys);

seal::Ciphertext invert_sqrt(
    seal::Ciphertext input,
    int newton_iterations,
    int goldschmidt_iterations,
    const seal::SEALContext &context,
    const seal::RelinKeys &relinearization_keys);

} // namespace he
