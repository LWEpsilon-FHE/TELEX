#pragma once

#include <seal/seal.h>

#include <cstddef>
#include <vector>

namespace telex {

std::vector<seal::Ciphertext> batch_vector_encode_encrypt_feature(
    const std::vector<std::vector<double>>& input,
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    double scale,
    std::size_t bsz,
    std::size_t pre_fill_sequence_length,
    std::size_t num_col);

std::vector<seal::Ciphertext> batch_vector_encode_encrypt_sequence(
    const std::vector<std::vector<double>>& input,
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    double scale);

// [128,] --each element repeats bsz times--> [128*bsz,], 128*bsz <= slot_count
std::vector<double> batch_matrix_encode(
    const std::vector<double>& input,
    std::size_t bsz
);

} // namespace telex
