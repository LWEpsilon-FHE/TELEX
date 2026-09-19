#include "telex/nonlinear/gelu.hpp"
#include "telex/nonlinear/chebyshev.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace telex::nonlinear {
namespace {

using Worker = he::gpu::parallel::WorkerContext;

void validate_coefficients(const std::vector<double> &coefficients) {
  if (coefficients.size() != kGeluEvenChebyshevCoefficientCount ||
      !std::all_of(coefficients.begin(), coefficients.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument("GELU requires 64 finite Chebyshev coefficients");
  }
}

PhantomPlaintext constant(he::gpu::Runtime &runtime, Worker &worker,
                          double value, double scale,
                          he::gpu::NativeLevel level) {
  return runtime.encode_native(
      worker, std::vector<double>(runtime.slot_count(), value), scale, level);
}

PhantomCiphertext aligned(he::gpu::Runtime &runtime, Worker &worker,
                          const PhantomCiphertext &input,
                          he::gpu::NativeLevel level, double scale) {
  auto result = runtime.mod_switch_to_native(worker, input, level);
  result.set_scale(scale);
  return result;
}

PhantomCiphertext multiply(he::gpu::Runtime &runtime, Worker &worker,
                           const PhantomCiphertext &left,
                           const PhantomCiphertext &right, double scale) {
  const auto level = std::max(he::gpu::Runtime::native_level(left),
                              he::gpu::Runtime::native_level(right));
  auto result = aligned(runtime, worker, left, level, scale);
  auto rhs = aligned(runtime, worker, right, level, scale);
  runtime.multiply_inplace(worker, result, rhs);
  runtime.relinearize_inplace(worker, result);
  runtime.rescale_to_next_inplace(worker, result);
  result.set_scale(scale);
  return result;
}

PhantomCiphertext multiply_constant(he::gpu::Runtime &runtime, Worker &worker,
                                    const PhantomCiphertext &input,
                                    double value, double scale) {
  const auto plain = constant(runtime, worker, value, scale,
                              he::gpu::Runtime::native_level(input));
  auto result = runtime.deep_copy(worker, input);
  runtime.multiply_plain_inplace(worker, result, plain);
  runtime.rescale_to_next_inplace(worker, result);
  result.set_scale(scale);
  return result;
}

PhantomCiphertext evaluate(const PhantomCiphertext &input,
                           he::gpu::Runtime &runtime, Worker &worker,
                           const std::vector<double> &coefficients) {
  const double scale = input.scale();
  const auto output_level = he::gpu::Runtime::native_level(input) +
                            kGeluNormalizedDepth;
  std::vector<PhantomCiphertext> basis(coefficients.size());
  auto squared = multiply(runtime, worker, input, input, scale);
  auto twice_squared = runtime.add(worker, squared, squared);
  basis[1] = runtime.add_plain(
      worker, twice_squared,
      constant(runtime, worker, -1.0, scale,
               he::gpu::Runtime::native_level(twice_squared)));
  basis[1].set_scale(scale);

  for (std::size_t degree = 2; degree < basis.size(); ++degree) {
    const std::size_t lower = degree / 2;
    const std::size_t upper = degree - lower;
    auto product = multiply(runtime, worker, basis[lower], basis[upper], scale);
    auto doubled = runtime.add(worker, product, product);
    if (degree % 2 == 0) {
      basis[degree] = runtime.add_plain(
          worker, doubled,
          constant(runtime, worker, -1.0, scale,
                   he::gpu::Runtime::native_level(doubled)));
    } else {
      auto u = aligned(runtime, worker, basis[1],
                        he::gpu::Runtime::native_level(doubled), scale);
      basis[degree] = runtime.sub(worker, doubled, u);
    }
    basis[degree].set_scale(scale);
  }

  auto linear = multiply_constant(runtime, worker, input, 0.5, scale);
  auto result = aligned(runtime, worker, linear, output_level, scale);
  for (std::size_t degree = 1; degree < basis.size(); ++degree) {
    auto term = multiply_constant(
        runtime, worker, basis[degree], coefficients[degree], scale);
    term = aligned(runtime, worker, term, output_level, scale);
    runtime.add_inplace(worker, result, term);
  }
  result = runtime.add_plain(
      worker, result,
      constant(runtime, worker, coefficients[0], scale, output_level));
  result.set_scale(scale);
  return result;
}

} // namespace

double gelu_plaintext(double input) noexcept {
  return 0.5 * input * (1.0 + std::erf(input / std::sqrt(2.0)));
}

const std::vector<double> &gelu_normalized_coefficients() {
  static const auto interpolant = chebyshev_interpolate(
      [](double u) {
        const double y = std::sqrt((u + 1.0) / 2.0);
        return 0.5 * y * std::erf(kGeluNormalizedRadius * y / std::sqrt(2.0));
      },
      kGeluEvenChebyshevCoefficientCount - 1, -1.0, 1.0);
  return interpolant.coefficients();
}

double evaluate_gelu_normalized_plaintext(
    double input, const std::vector<double> &coefficients) {
  validate_coefficients(coefficients);
  const double u = 2.0 * input * input - 1.0;
  std::vector<double> basis(coefficients.size(), 1.0);
  basis[1] = u;
  for (std::size_t degree = 2; degree < basis.size(); ++degree) {
    const auto lower = degree / 2;
    basis[degree] = 2.0 * basis[lower] * basis[degree - lower] -
                    (degree % 2 == 0 ? 1.0 : u);
  }
  double result = 0.5 * input;
  for (std::size_t degree = 1; degree < basis.size(); ++degree) {
    result += coefficients[degree] * basis[degree];
  }
  return result + coefficients[0];
}

std::vector<PhantomCiphertext> gelu_normalized(
    const std::vector<PhantomCiphertext> &input,
    he::gpu::Runtime &runtime, const ModelParams &model_params,
    const std::vector<double> &coefficients) {
  (void)model_params;
  validate_coefficients(coefficients);
  if (input.empty()) {
    throw std::invalid_argument("GELU ciphertext batch must not be empty");
  }
  const auto level = he::gpu::Runtime::native_level(input.front());
  const double scale = input.front().scale();
  for (const auto &cipher : input) {
    if (cipher.size() != 2 || !cipher.is_ntt_form() ||
        he::gpu::Runtime::native_level(cipher) != level ||
        !std::isfinite(cipher.scale()) || cipher.scale() <= 0.0 ||
        std::abs(cipher.scale() / scale - 1.0) > 1.0e-3 ||
        runtime.logical_level(cipher).remaining < kGeluNormalizedDepth) {
      throw std::invalid_argument("GELU needs matching ciphertexts with eight levels");
    }
  }
  std::vector<PhantomCiphertext> result(input.size());
  runtime.for_each(input.size(), [&](std::size_t index, Worker &worker) {
    result[index] = evaluate(input[index], runtime, worker, coefficients);
  });
  return result;
}

} // namespace telex::nonlinear
