#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/types.hpp"

#include <vector>

namespace telex::cache {

std::vector<PhantomCiphertext> VecPlainMatrixMultCache_full(
    const std::vector<PhantomCiphertext> &enc_vec,
    const Matrix &weight_matrix,
    const he::gpu::Runtime &runtime);

PhantomCiphertext VecCipherMatrixMultCache_single_head(
    std::vector<PhantomCiphertext> &enc_vec,
    std::vector<PhantomCiphertext> &enc_matrix,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params);

} // namespace telex::cache
