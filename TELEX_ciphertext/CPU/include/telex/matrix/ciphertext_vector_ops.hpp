#pragma once

#include <seal/seal.h>

#include <cstddef>
#include <vector>

namespace telex::ciphertext_vector {

// Moves every ciphertext down to target_chain. Independent ciphertexts are
// processed in parallel; a ciphertext can never be moved up the chain.
void mod_switch_to_chain(
    std::vector<seal::Ciphertext> &ciphertexts,
    std::size_t target_chain,
    const seal::SEALContext &context);

// Element-wise ciphertext addition. lhs and rhs must have identical shapes,
// levels, and compatible scales. Each output ciphertext is owned by one worker.
void add_inplace(
    std::vector<seal::Ciphertext> &lhs,
    const std::vector<seal::Ciphertext> &rhs,
    const seal::SEALContext &context);

// Element-wise ciphertext multiplication followed by relinearization and one
// rescale. rhs scales are normalized to the corresponding lhs scales in-place,
// matching the existing SwiGLU schedule without copying a full ciphertext
// vector. The returned ciphertexts use output_scale.
std::vector<seal::Ciphertext> multiply_relinearize_rescale(
    const std::vector<seal::Ciphertext> &lhs,
    std::vector<seal::Ciphertext> &rhs,
    const seal::SEALContext &context,
    const seal::RelinKeys &relin_keys,
    double output_scale);

} // namespace telex::ciphertext_vector
