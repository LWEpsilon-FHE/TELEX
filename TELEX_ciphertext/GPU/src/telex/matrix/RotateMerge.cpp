#include "telex/matrix/RotateMerge.hpp"

#include <phantom.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace telex {
namespace {

bool is_power_of_two(std::size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

std::size_t exact_log2(std::size_t value) noexcept {
  std::size_t result = 0;
  while (value > 1) {
    value >>= 1U;
    ++result;
  }
  return result;
}

} // namespace

namespace {

std::size_t validate_rotate_merge(
    const PhantomCiphertext &input,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    std::size_t step) {
  if (he::gpu::Runtime::native_level(input) == 0 ||
      !std::isfinite(input.scale()) || input.scale() <= 0.0) {
    throw std::invalid_argument(
        "input must be a valid CKKS data-chain ciphertext");
  }
  if (model_params.bsz == 0) {
    throw std::invalid_argument("batch size must be positive");
  }
  const std::size_t slot_count = runtime.slot_count();
  if (model_params.bsz > slot_count ||
      slot_count % model_params.bsz != 0) {
    throw std::invalid_argument(
        "CKKS slot count must be divisible by batch size");
  }

  const std::size_t feature_blocks = slot_count / model_params.bsz;
  if (!is_power_of_two(feature_blocks)) {
    throw std::invalid_argument(
        "slot_count / batch_size must be a power of two");
  }
  const std::size_t full_step = exact_log2(feature_blocks);
  const std::size_t requested_steps = step == 0 ? full_step : step;
  if (requested_steps > full_step) {
    throw std::invalid_argument(
        "step must not exceed log2(slot_count / batch_size)");
  }
  if (requested_steps != 0) {
    const std::size_t largest_rotation =
        (feature_blocks / 2) * model_params.bsz;
    if (largest_rotation >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("rotation step does not fit Phantom's API");
    }
  }

  return requested_steps;
}

} // namespace

PhantomCiphertext RotateMerge(
    const PhantomCiphertext &input,
    const he::gpu::Runtime &runtime,
    he::gpu::parallel::WorkerContext &worker,
    const ModelParams &model_params,
    std::size_t step) {
  const std::size_t requested_steps =
      validate_rotate_merge(input, runtime, model_params, step);
  const std::size_t feature_blocks = runtime.slot_count() / model_params.bsz;
  const std::size_t full_step = exact_log2(feature_blocks);

  auto output = runtime.deep_copy(worker, input);
  for (std::size_t exponent = full_step;
       exponent > full_step - requested_steps; --exponent) {
    const std::size_t rotation =
        (std::size_t{1} << (exponent - 1)) * model_params.bsz;
    auto rotated = runtime.rotate(worker, output, static_cast<int>(rotation));
    runtime.add_inplace(worker, output, rotated);
  }
  return output;
}

PhantomCiphertext RotateMerge(
    const PhantomCiphertext &input,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    std::size_t step) {
  PhantomCiphertext output;
  runtime.for_each(
      1, [&](std::size_t, he::gpu::parallel::WorkerContext &worker) {
        output = RotateMerge(input, runtime, worker, model_params, step);
      });
  return output;
}

} // namespace telex
