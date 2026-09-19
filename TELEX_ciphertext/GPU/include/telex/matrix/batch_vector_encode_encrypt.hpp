#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/types.hpp"

#include <cstddef>
#include <vector>

namespace telex {

std::vector<PhantomCiphertext> batch_vector_encode_encrypt_feature(
    const Matrix &input,
    const he::gpu::Runtime &runtime,
    double scale,
    std::size_t bsz,
    std::size_t pre_fill_sequence_length,
    std::size_t num_col,
    he::gpu::LogicalLevel level = he::gpu::LogicalLevel{20});

std::vector<PhantomCiphertext> batch_vector_encode_encrypt_sequence(
    const Matrix &input,
    const he::gpu::Runtime &runtime,
    double scale,
    he::gpu::LogicalLevel level = he::gpu::LogicalLevel{20});

std::vector<double> batch_matrix_encode(
    const std::vector<double> &input,
    std::size_t bsz);

} // namespace telex
