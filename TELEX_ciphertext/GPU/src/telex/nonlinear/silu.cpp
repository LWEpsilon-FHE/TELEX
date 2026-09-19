#include "telex/nonlinear/silu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace telex::nonlinear {
namespace {

constexpr std::array<double, kSiluPowerCoefficientCount>
    kPreprocessedSiluCoefficients{{
#include "silu_coefficients.inc"
    }};

void validate_coefficients(
    const std::array<double, kSiluPowerCoefficientCount> &coefficients) {
  if (!std::all_of(coefficients.begin(), coefficients.end(),
                   [](double coefficient) {
                     return std::isfinite(coefficient);
                   })) {
    throw std::invalid_argument(
        "normalized SiLU coefficients must all be finite");
  }
}

double evaluate_normalized_20_plaintext_unchecked(
    double input,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients)
    noexcept {
  const double u = 2.0 * input * input - 1.0;
  double even_part = 0.0;
  for (auto coefficient = coefficients.rbegin();
       coefficient != coefficients.rend(); ++coefficient) {
    even_part = even_part * u + *coefficient;
  }
  return input * 0.5 + even_part;
}

constexpr std::array<double, kSiluPowerCoefficientCount>
    kPreprocessedSiluNormalized20Coefficients{{
        0.35361589448922026,
        0.17672000396696613,
        -0.05221453417728598,
        0.02975765194859425,
        0.1482398631470077,
        -0.1446966456427513,
        -1.2152715076609917,
        1.1568261492675642,
        4.221823719975457,
        -4.023190558858538,
        -7.522714820095947,
        7.167641627759636,
        6.591802574818885,
        -6.280823681630665,
        -2.274595345938053,
        2.167111874518241,
    }};

void validate_ciphertext(const PhantomCiphertext &cipher,
                         std::string_view name) {
  if (cipher.size() != 2) {
    throw std::invalid_argument(std::string(name) +
                                " must be a size-2 ciphertext");
  }
  if (!cipher.is_ntt_form()) {
    throw std::invalid_argument(std::string(name) +
                                " must be in NTT form");
  }
  if (he::gpu::Runtime::native_level(cipher) == 0) {
    throw std::invalid_argument(std::string(name) +
                                " must use a data level, not key level 0");
  }
  if (!std::isfinite(cipher.scale()) || cipher.scale() <= 0.0) {
    throw std::invalid_argument(std::string(name) +
                                " must have a finite positive scale");
  }
}

void validate_batch(const std::vector<PhantomCiphertext> &input) {
  if (input.empty()) {
    throw std::invalid_argument("SiLU input must not be empty");
  }
  validate_ciphertext(input.front(), "SiLU input");
  const auto level = he::gpu::Runtime::native_level(input.front());
  const auto degree = input.front().poly_modulus_degree();
  const double scale = input.front().scale();
  for (const auto &cipher : input) {
    validate_ciphertext(cipher, "SiLU input");
    const double relative_scale_error =
        std::abs(cipher.scale() - scale) / std::max(cipher.scale(), scale);
    if (he::gpu::Runtime::native_level(cipher) != level ||
        cipher.poly_modulus_degree() != degree ||
        relative_scale_error > 1.0e-3) {
      throw std::invalid_argument(
          "SiLU ciphertexts must have matching native level, shape, and scale");
    }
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
        "SiLU ciphertext multiplication requires matching native levels");
  }
  auto product = runtime.deep_copy(worker, left);
  runtime.multiply_inplace(worker, product, right);
  runtime.relinearize_inplace(worker, product);
  return rescale_fixed(runtime, worker, std::move(product), scale);
}

PhantomCiphertext square_rescaled(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &input, double scale) {
  return multiply_rescaled(runtime, worker, input, input, scale);
}

PhantomCiphertext multiply_plain_rescaled(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &input, double value, double scale) {
  const auto plain = encode_constant(runtime, worker, value, scale,
                                     he::gpu::Runtime::native_level(input));
  auto product = runtime.deep_copy(worker, input);
  runtime.multiply_plain_inplace(worker, product, plain);
  return rescale_fixed(runtime, worker, std::move(product), scale);
}

PhantomCiphertext sub_plain(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &input, const PhantomPlaintext &plain) {
  auto result = runtime.deep_copy(worker, input);
  ::sub_plain_inplace(worker.context(), result, plain,
                      worker.stream().native());
  return result;
}

void add_plain_inplace(he::gpu::parallel::WorkerContext &worker,
                       PhantomCiphertext &input,
                       const PhantomPlaintext &plain) {
  ::add_plain_inplace(worker.context(), input, plain,
                      worker.stream().native());
}

void add_lower_level(he::gpu::Runtime &runtime,
                     he::gpu::parallel::WorkerContext &worker,
                     PhantomCiphertext &result,
                     const PhantomCiphertext &lower_term,
                     double scale) {
  const auto target = he::gpu::Runtime::native_level(result);
  if (he::gpu::Runtime::native_level(lower_term) > target) {
    throw std::invalid_argument(
        "SiLU cannot raise a lower-depth term to an earlier native level");
  }
  auto aligned = runtime.mod_switch_to_native(worker, lower_term, target);
  aligned.set_scale(scale);
  result.set_scale(scale);
  runtime.add_inplace(worker, result, aligned);
  result.set_scale(scale);
}

PhantomCiphertext evaluate_silu_ciphertext(
    const PhantomCiphertext &enc_x, he::gpu::Runtime &runtime,
    he::gpu::parallel::WorkerContext &worker,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients,
    double squared_input_scale) {
  validate_ciphertext(enc_x, "SiLU input");
  const auto input_level = he::gpu::Runtime::native_level(enc_x);
  const double scale = enc_x.scale();

  auto u = square_rescaled(runtime, worker, enc_x, scale);
  u = multiply_plain_rescaled(
      runtime, worker, u, squared_input_scale, scale);
  const auto one = encode_constant(runtime, worker, 1.0, scale,
                                   he::gpu::Runtime::native_level(u));
  u = sub_plain(runtime, worker, u, one);

  std::vector<PhantomCiphertext> p(8);
  for (std::size_t index = 0; index < p.size(); ++index) {
    p[index] = multiply_plain_rescaled(
        runtime, worker, u, coefficients[2 * index + 1], scale);
    const auto even = encode_constant(
        runtime, worker, coefficients[2 * index], scale,
        he::gpu::Runtime::native_level(p[index]));
    add_plain_inplace(worker, p[index], even);
    p[index].set_scale(scale);
  }

  const auto u_squared = square_rescaled(runtime, worker, u, scale);
  std::vector<PhantomCiphertext> q(4);
  for (std::size_t index = 0; index < q.size(); ++index) {
    q[index] = multiply_rescaled(
        runtime, worker, p[2 * index + 1], u_squared, scale);
    add_lower_level(runtime, worker, q[index], p[2 * index], scale);
  }

  const auto u_fourth = square_rescaled(runtime, worker, u_squared, scale);
  std::vector<PhantomCiphertext> r(2);
  for (std::size_t index = 0; index < r.size(); ++index) {
    r[index] = multiply_rescaled(
        runtime, worker, q[2 * index + 1], u_fourth, scale);
    add_lower_level(runtime, worker, r[index], q[2 * index], scale);
  }

  const auto u_eighth = square_rescaled(runtime, worker, u_fourth, scale);
  auto output = multiply_rescaled(runtime, worker, r[1], u_eighth, scale);
  add_lower_level(runtime, worker, output, r[0], scale);

  auto linear = multiply_plain_rescaled(runtime, worker, enc_x, 0.5, scale);
  linear = runtime.mod_switch_to_native(
      worker, linear, he::gpu::Runtime::native_level(output));
  linear.set_scale(scale);
  output.set_scale(scale);
  runtime.add_inplace(worker, output, linear);
  output.set_scale(scale);

  if (he::gpu::Runtime::native_level(output) != input_level + 6 ||
      output.size() != 2 || !output.is_ntt_form()) {
    throw std::logic_error(
        "SiLU output violated native-level/size/NTT contract");
  }
  return output;
}

} // namespace

double silu_plaintext(double input) noexcept {
  if (input >= 0.0) {
    return input / (1.0 + std::exp(-input));
  }
  const double exp_input = std::exp(input);
  return input * exp_input / (1.0 + exp_input);
}

const ChebyshevInterpolant &silu_chebyshev_polynomial() {
  static const ChebyshevInterpolant polynomial = chebyshev_interpolate(
      [](double input) { return silu_plaintext(input); }, kSiluChebyshevDegree,
      kSiluChebyshevLowerBound, kSiluChebyshevUpperBound);
  return polynomial;
}

double approximate_silu_plaintext(double input) {
  return silu_chebyshev_polynomial().evaluate(input);
}

const std::array<double, kSiluPowerCoefficientCount> &
silu_preprocessed_coefficients() noexcept {
  return kPreprocessedSiluCoefficients;
}

double evaluate_preprocessed_silu_plaintext(double input) noexcept {
  const double u = input * input / 72.0 - 1.0;
  double even_part = 0.0;
  for (auto coefficient = kPreprocessedSiluCoefficients.rbegin();
       coefficient != kPreprocessedSiluCoefficients.rend(); ++coefficient) {
    even_part = even_part * u + *coefficient;
  }
  return input * 0.5 + even_part;
}

double silu_normalized_20_plaintext(double input) noexcept {
  return silu_plaintext(kSiluNormalized20Range * input) /
         kSiluNormalized20Range;
}

const std::array<double, kSiluPowerCoefficientCount> &
silu_normalized_20_preprocessed_coefficients() noexcept {
  return kPreprocessedSiluNormalized20Coefficients;
}

double evaluate_preprocessed_silu_normalized_20_plaintext(
    double input) noexcept {
  return evaluate_normalized_20_plaintext_unchecked(
      input, kPreprocessedSiluNormalized20Coefficients);
}

double evaluate_preprocessed_silu_normalized_20_plaintext(
    double input,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients) {
  validate_coefficients(coefficients);
  return evaluate_normalized_20_plaintext_unchecked(input, coefficients);
}

std::vector<PhantomCiphertext> silu(
    std::vector<PhantomCiphertext> &enc_x, he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  (void)model_params;
  validate_batch(enc_x);
  std::vector<PhantomCiphertext> output(enc_x.size());
  runtime.for_each(enc_x.size(),
                   [&](std::size_t index,
                       he::gpu::parallel::WorkerContext &worker) {
                     output[index] = evaluate_silu_ciphertext(
                         enc_x[index], runtime, worker,
                         kPreprocessedSiluCoefficients, 1.0 / 72.0);
                   });
  return output;
}

PhantomCiphertext silu(PhantomCiphertext &enc_x,
                       he::gpu::Runtime &runtime,
                       const ModelParams &model_params) {
  (void)model_params;
  validate_ciphertext(enc_x, "SiLU input");
  PhantomCiphertext output;
  runtime.for_each(1, [&](std::size_t,
                          he::gpu::parallel::WorkerContext &worker) {
    output = evaluate_silu_ciphertext(
        enc_x, runtime, worker, kPreprocessedSiluCoefficients,
        1.0 / 72.0);
  });
  return output;
}

std::vector<PhantomCiphertext> silu_normalized_20(
    std::vector<PhantomCiphertext> &enc_y, he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  return silu_normalized_20(
      enc_y, runtime, model_params,
      kPreprocessedSiluNormalized20Coefficients);
}

PhantomCiphertext silu_normalized_20(
    PhantomCiphertext &enc_y, he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  return silu_normalized_20(
      enc_y, runtime, model_params,
      kPreprocessedSiluNormalized20Coefficients);
}

std::vector<PhantomCiphertext> silu_normalized_20(
    std::vector<PhantomCiphertext> &enc_y, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients) {
  (void)model_params;
  validate_coefficients(coefficients);
  validate_batch(enc_y);
  std::vector<PhantomCiphertext> output(enc_y.size());
  runtime.for_each(enc_y.size(),
                   [&](std::size_t index,
                       he::gpu::parallel::WorkerContext &worker) {
                     output[index] = evaluate_silu_ciphertext(
                         enc_y[index], runtime, worker,
                         coefficients, 2.0);
                   });
  return output;
}

PhantomCiphertext silu_normalized_20(
    PhantomCiphertext &enc_y, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients) {
  (void)model_params;
  validate_coefficients(coefficients);
  validate_ciphertext(enc_y, "normalized SiLU input");
  PhantomCiphertext output;
  runtime.for_each(1, [&](std::size_t,
                          he::gpu::parallel::WorkerContext &worker) {
    output = evaluate_silu_ciphertext(
        enc_y, runtime, worker, coefficients, 2.0);
  });
  return output;
}

} // namespace telex::nonlinear
