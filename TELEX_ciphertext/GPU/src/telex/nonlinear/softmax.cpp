#include "telex/nonlinear/softmax.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace telex::nonlinear {
namespace {

void validate_ciphertext(const PhantomCiphertext &cipher,
                         std::string_view name) {
  if (cipher.size() != 2 || !cipher.is_ntt_form()) {
    throw std::invalid_argument(std::string(name) +
                                " must be a size-2 NTT ciphertext");
  }
  if (he::gpu::Runtime::native_level(cipher) == 0) {
    throw std::invalid_argument(std::string(name) +
                                " cannot use Phantom key level 0");
  }
  if (!std::isfinite(cipher.scale()) || cipher.scale() <= 0.0) {
    throw std::invalid_argument(std::string(name) +
                                " must have a finite positive scale");
  }
}

PhantomPlaintext encode_constant(he::gpu::Runtime &runtime,
                                 he::gpu::parallel::WorkerContext &worker,
                                 double value, double scale,
                                 he::gpu::NativeLevel level) {
  return runtime.encode_native(
      worker, std::vector<double>(runtime.slot_count(), value), scale, level);
}

PhantomCiphertext rescale_fixed(he::gpu::Runtime &runtime,
                                he::gpu::parallel::WorkerContext &worker,
                                PhantomCiphertext input,
                                double scale) {
  const auto source_level = he::gpu::Runtime::native_level(input);
  runtime.rescale_to_next_inplace(worker, input);
  if (he::gpu::Runtime::native_level(input) != source_level + 1) {
    throw std::logic_error("Phantom rescale did not advance native level");
  }
  input.set_scale(scale);
  return input;
}

PhantomCiphertext multiply_rescaled(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &left, const PhantomCiphertext &right,
    double scale) {
  if (he::gpu::Runtime::native_level(left) !=
      he::gpu::Runtime::native_level(right)) {
    throw std::invalid_argument(
        "softmax multiplication requires matching native levels");
  }
  auto result = runtime.deep_copy(worker, left);
  runtime.multiply_inplace(worker, result, right);
  runtime.relinearize_inplace(worker, result);
  return rescale_fixed(runtime, worker, std::move(result), scale);
}

void add_plain_inplace(he::gpu::parallel::WorkerContext &worker,
                       PhantomCiphertext &input,
                       const PhantomPlaintext &plain) {
  ::add_plain_inplace(worker.context(), input, plain,
                      worker.stream().native());
}

PhantomCiphertext aligned(he::gpu::Runtime &runtime,
                          he::gpu::parallel::WorkerContext &worker,
                          const PhantomCiphertext &input,
                          he::gpu::NativeLevel target, double scale) {
  if (he::gpu::Runtime::native_level(input) > target) {
    throw std::invalid_argument(
        "softmax cannot move a ciphertext toward an earlier native level");
  }
  auto result = runtime.mod_switch_to_native(worker, input, target);
  result.set_scale(scale);
  return result;
}

PhantomCiphertext inverse(he::gpu::Runtime &runtime,
                          he::gpu::parallel::WorkerContext &worker,
                          const PhantomCiphertext &input, int iterations,
                          double scale) {
  const auto input_level = he::gpu::Runtime::native_level(input);
  const auto one = encode_constant(runtime, worker, 1.0, scale, input_level);
  auto y = runtime.deep_copy(worker, input);
  ::sub_plain_inplace(worker.context(), y, one, worker.stream().native());
  ::negate_inplace(worker.context(), y, worker.stream().native());
  y.set_scale(scale); // y = 1 - input
  auto result = runtime.deep_copy(worker, y);
  add_plain_inplace(worker, result, one); // 2 - input
  result.set_scale(scale);

  for (int iteration = 0; iteration < iterations; ++iteration) {
    y = multiply_rescaled(runtime, worker, y, y, scale);
    const auto one_at_y = encode_constant(
        runtime, worker, 1.0, scale,
        he::gpu::Runtime::native_level(y));
    auto factor = runtime.deep_copy(worker, y);
    add_plain_inplace(worker, factor, one_at_y);
    factor.set_scale(scale);
    result = aligned(runtime, worker, result,
                     he::gpu::Runtime::native_level(factor), scale);
    result = multiply_rescaled(runtime, worker, result, factor, scale);
  }
  if (he::gpu::Runtime::native_level(result) !=
      input_level + static_cast<std::size_t>(iterations) + 1) {
    throw std::logic_error(
        "softmax inverse violated its native-level contract");
  }
  return result;
}

} // namespace

PhantomCiphertext softmax(PhantomCiphertext &u, PhantomCiphertext &l,
                          he::gpu::Runtime &runtime,
                          const ModelParams &model_params) {
  (void)model_params;
  validate_ciphertext(u, "softmax denominator");
  validate_ciphertext(l, "softmax numerator");
  if (u.poly_modulus_degree() != l.poly_modulus_degree()) {
    throw std::invalid_argument(
        "softmax numerator and denominator must have matching shape");
  }
  const double scale_error =
      std::abs(u.scale() - l.scale()) / std::max(u.scale(), l.scale());
  if (!std::isfinite(scale_error) || scale_error > 1.0e-3) {
    throw std::invalid_argument(
        "softmax numerator and denominator scales are incompatible");
  }

  const auto input_level = he::gpu::Runtime::native_level(u);
  constexpr std::size_t inverse_depth = 5;
  if (he::gpu::Runtime::native_level(l) > input_level + inverse_depth) {
    throw std::invalid_argument(
        "softmax numerator is below the inverse-denominator level");
  }
  const double scale = u.scale();
  PhantomCiphertext output;
  runtime.for_each(1, [&](std::size_t,
                          he::gpu::parallel::WorkerContext &worker) {
    auto inverse_u = inverse(runtime, worker, u, 4, scale);
    auto numerator = aligned(runtime, worker, l,
                             he::gpu::Runtime::native_level(inverse_u),
                             scale);
    output = multiply_rescaled(
        runtime, worker, numerator, inverse_u, scale);
  });
  if (he::gpu::Runtime::native_level(output) != input_level + 6 ||
      output.size() != 2 || !output.is_ntt_form()) {
    throw std::logic_error(
        "softmax output violated native-level/size/NTT contract");
  }
  return output;
}

} // namespace telex::nonlinear
