#pragma once

#include <seal/seal.h>

#include <cstddef>
#include <vector>

namespace telex::ciphertext_vector {

void mod_switch_to_chain(
    std::vector<seal::Ciphertext> &ciphertexts,
    std::size_t target_chain,
    const seal::SEALContext &context);

void add_inplace(
    std::vector<seal::Ciphertext> &lhs,
    const std::vector<seal::Ciphertext> &rhs,
    const seal::SEALContext &context);

std::vector<seal::Ciphertext> multiply_relinearize_rescale(
    const std::vector<seal::Ciphertext> &lhs,
    std::vector<seal::Ciphertext> &rhs,
    const seal::SEALContext &context,
    const seal::RelinKeys &relin_keys,
    double output_scale);

} // namespace telex::ciphertext_vector
