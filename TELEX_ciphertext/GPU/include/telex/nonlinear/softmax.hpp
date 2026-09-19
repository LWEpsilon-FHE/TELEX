#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/types.hpp"

#include <phantom.h>

namespace telex::nonlinear {

PhantomCiphertext softmax(PhantomCiphertext &u, PhantomCiphertext &l,
                          he::gpu::Runtime &runtime,
                          const ModelParams &model_params);

} // namespace telex::nonlinear
