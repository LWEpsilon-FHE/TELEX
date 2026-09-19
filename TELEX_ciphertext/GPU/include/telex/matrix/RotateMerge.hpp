#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/types.hpp"

#include <cstddef>

namespace telex {

PhantomCiphertext RotateMerge(
    const PhantomCiphertext &input,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    std::size_t step = 0);

PhantomCiphertext RotateMerge(
    const PhantomCiphertext &input,
    const he::gpu::Runtime &runtime,
    he::gpu::parallel::WorkerContext &worker,
    const ModelParams &model_params,
    std::size_t step = 0);

} // namespace telex
