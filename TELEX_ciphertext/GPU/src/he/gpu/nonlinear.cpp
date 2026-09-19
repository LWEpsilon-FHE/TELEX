#include "he/gpu/nonlinear.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace he {
namespace {

constexpr std::size_t kSquarings = 7;
constexpr std::size_t kDepth = kSquarings + 1;

void validate_input(const PhantomCiphertext &input,
                    const gpu::Runtime &runtime, double root_scale) {
  if (input.size() != 2 || !input.is_ntt_form()) {
    throw std::invalid_argument(
        "exponential input must be a size-2 NTT ciphertext");
  }
  if (gpu::Runtime::native_level(input) == 0 ||
      !std::isfinite(input.scale()) || input.scale() <= 0.0) {
    throw std::invalid_argument(
        "exponential input must use a data-chain level and positive scale");
  }
  if (runtime.logical_level(input).remaining < kDepth) {
    throw std::invalid_argument(
        "exponential needs eight remaining logical levels");
  }
  if (!std::isfinite(root_scale) || root_scale <= 0.0) {
    throw std::invalid_argument(
        "exponential root scale must be finite and positive");
  }
}

} // namespace

PhantomCiphertext exp(const PhantomCiphertext &input,
                      gpu::Runtime &runtime, double root_scale) {
  validate_input(input, runtime, root_scale);
  const auto input_level = runtime.logical_level(input);
  const double scale = input.scale();
  PhantomCiphertext output;

  runtime.for_each(
      1, [&](std::size_t, gpu::parallel::WorkerContext &worker) {
        const auto scaled_inverse_128 = runtime.encode_constant(
            worker, root_scale / 128.0, scale, input_level);
        output = runtime.deep_copy(worker, input);
        runtime.multiply_plain_inplace(worker, output, scaled_inverse_128);
        runtime.rescale_to_next_inplace(worker, output);
        output.set_scale(scale);

        const auto root_constant = runtime.encode_constant(
            worker, root_scale, scale, runtime.logical_level(output));
        ::add_plain_inplace(worker.context(), output, root_constant,
                            worker.stream().native());
        output.set_scale(scale);

        for (std::size_t square = 0; square < kSquarings; ++square) {
          runtime.square_inplace(worker, output);
          runtime.relinearize_inplace(worker, output);
          runtime.rescale_to_next_inplace(worker, output);
          output.set_scale(scale);
        }
      });

  if (runtime.logical_level(output).remaining !=
          input_level.remaining - kDepth ||
      output.size() != 2 || !output.is_ntt_form()) {
    throw std::logic_error(
        "exponential violated its logical-level/shape contract");
  }
  return output;
}

} // namespace he
