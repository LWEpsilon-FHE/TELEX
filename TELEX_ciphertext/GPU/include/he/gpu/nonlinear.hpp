#pragma once

#include "he/gpu/runtime.hpp"

#include <phantom.h>

namespace he {

[[nodiscard]] PhantomCiphertext exp(const PhantomCiphertext &input,
                                    gpu::Runtime &runtime,
                                    double root_scale = 1.0);

} // namespace he
