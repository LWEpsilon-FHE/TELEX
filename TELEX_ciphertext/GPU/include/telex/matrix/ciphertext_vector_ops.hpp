#pragma once

#include "he/gpu/runtime.hpp"

#include <vector>

namespace telex::ciphertext_vector {

void mod_switch_to_chain(
    std::vector<PhantomCiphertext> &ciphertexts,
    he::gpu::LogicalLevel target_chain,
    const he::gpu::Runtime &runtime);

void add_inplace(
    std::vector<PhantomCiphertext> &lhs,
    const std::vector<PhantomCiphertext> &rhs,
    const he::gpu::Runtime &runtime);

std::vector<PhantomCiphertext> multiply_relinearize_rescale(
    const std::vector<PhantomCiphertext> &lhs,
    std::vector<PhantomCiphertext> &rhs,
    const he::gpu::Runtime &runtime,
    double output_scale);

} // namespace telex::ciphertext_vector
