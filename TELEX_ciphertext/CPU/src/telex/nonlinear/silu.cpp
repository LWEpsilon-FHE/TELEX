#include "telex/nonlinear/silu.hpp"

#include "he/timing/plaintext_encode.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <exception>
#include <optional>
#include <vector>

namespace telex::nonlinear {
namespace {

// Generated offline from the degree-31 Chebyshev interpolant on [-12, 12].
// These are the low-to-high power coefficients of Q(u), where
// u = T_2(x / 12) = x^2 / 72 - 1. Keeping u in [-1, 1] avoids the tiny
// high-order coefficients and cancellation caused by using raw x^2.
constexpr std::array<double, kSiluPowerCoefficientCount>
    kPreprocessedSiluCoefficients{{
#include "silu_coefficients.inc"
    }};

constexpr std::array<double, kSiluPowerCoefficientCount> kNormalized20{{
    0.35361589448922026, 0.17672000396696613, -0.05221453417728598,
    0.02975765194859425, 0.1482398631470077, -0.1446966456427513,
    -1.2152715076609917, 1.1568261492675642, 4.221823719975457,
    -4.023190558858538, -7.522714820095947, 7.167641627759636,
    6.591802574818885, -6.280823681630665, -2.274595345938053,
    2.167111874518241}};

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

const std::array<double, kSiluPowerCoefficientCount> &
silu_normalized_20_preprocessed_coefficients() noexcept { return kNormalized20; }

double evaluate_preprocessed_silu_normalized_20_plaintext(double input) noexcept {
  const double u = 2.0 * input * input - 1.0;
  double result = 0.0;
  for (auto coefficient = kNormalized20.rbegin(); coefficient != kNormalized20.rend();
       ++coefficient) {
    result = result * u + *coefficient;
  }
  return 0.5 * input + result;
}

namespace {

int thread_count_for(std::size_t work_items) {
  if (omp_in_parallel()) {
    return 1;
  }
  const int useful_threads = static_cast<int>(
      std::min<std::size_t>(work_items,
                            static_cast<std::size_t>(INT_MAX)));
  return std::max(1, std::min(omp_get_max_threads(), useful_threads));
}

seal::Ciphertext evaluate_silu_ciphertext(
    const seal::Ciphertext &enc_x,
    const seal::SEALContext &context,
    const seal::RelinKeys &relin_keys,
    seal::CKKSEncoder &encoder,
    seal::Evaluator &evaluator,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients =
        silu_preprocessed_coefficients(),
    double squared_input_scale = 1.0 / 72.0) {
  const double scale = enc_x.scale();

  auto square_and_rescale = [&](const seal::Ciphertext &input) {
    seal::Ciphertext result;
    evaluator.square(input, result);
    evaluator.relinearize_inplace(result, relin_keys);
    evaluator.rescale_to_next_inplace(result);
    result.scale() = scale;
    return result;
  };

  auto multiply_and_rescale = [&](const seal::Ciphertext &left,
                                  const seal::Ciphertext &right) {
    seal::Ciphertext result;
    evaluator.multiply(left, right, result);
    evaluator.relinearize_inplace(result, relin_keys);
    evaluator.rescale_to_next_inplace(result);
    result.scale() = scale;
    return result;
  };

  auto add_lower_level = [&](seal::Ciphertext &result,
                             const seal::Ciphertext &lower_term) {
    seal::Ciphertext aligned = lower_term;
    evaluator.mod_switch_to_inplace(aligned, result.parms_id());
    aligned.scale() = scale;
    result.scale() = scale;
    evaluator.add_inplace(result, aligned);
  };

  // Normalize the even variable to u=T_2(x/12)=x^2/72-1 in [-1,1].
  seal::Ciphertext u = square_and_rescale(enc_x);
  seal::Plaintext inverse_seventy_two;
  he::plaintext_encode_timing::encode_plaintext(
      encoder, squared_input_scale, u.parms_id(), scale, inverse_seventy_two);
  evaluator.multiply_plain_inplace(u, inverse_seventy_two);
  evaluator.rescale_to_next_inplace(u);
  u.scale() = scale;

  seal::Plaintext one;
  he::plaintext_encode_timing::encode_plaintext(
      encoder, 1.0, u.parms_id(), scale, one);
  evaluator.sub_plain_inplace(u, one);

  // P_i = b_{2i} + b_{2i+1}u.
  std::vector<seal::Ciphertext> p(8);
  for (std::size_t index = 0; index < p.size(); ++index) {
    seal::Plaintext odd_coefficient;
    he::plaintext_encode_timing::encode_plaintext(
        encoder, coefficients[2 * index + 1], u.parms_id(), scale,
        odd_coefficient);
    evaluator.multiply_plain(u, odd_coefficient, p[index]);
    evaluator.rescale_to_next_inplace(p[index]);
    p[index].scale() = scale;

    seal::Plaintext even_coefficient;
    he::plaintext_encode_timing::encode_plaintext(
        encoder, coefficients[2 * index], p[index].parms_id(), scale,
        even_coefficient);
    evaluator.add_plain_inplace(p[index], even_coefficient);
  }

  const seal::Ciphertext u_squared = square_and_rescale(u);

  // Q_i = P_{2i} + u^2 P_{2i+1}.
  std::vector<seal::Ciphertext> q(4);
  for (std::size_t index = 0; index < q.size(); ++index) {
    q[index] = multiply_and_rescale(p[2 * index + 1], u_squared);
    add_lower_level(q[index], p[2 * index]);
  }

  const seal::Ciphertext u_fourth = square_and_rescale(u_squared);

  // R_i = Q_{2i} + u^4 Q_{2i+1}.
  std::vector<seal::Ciphertext> r(2);
  for (std::size_t index = 0; index < r.size(); ++index) {
    r[index] = multiply_and_rescale(q[2 * index + 1], u_fourth);
    add_lower_level(r[index], q[2 * index]);
  }

  const seal::Ciphertext u_eighth = square_and_rescale(u_fourth);

  // even_part = R_0 + u^8 R_1.
  seal::Ciphertext output = multiply_and_rescale(r[1], u_eighth);
  add_lower_level(output, r[0]);

  // SiLU(x)-SiLU(-x)=x, so x/2 is the only non-zero odd component.
  seal::Plaintext one_half;
  he::plaintext_encode_timing::encode_plaintext(
      encoder, 0.5, enc_x.parms_id(), scale, one_half);
  seal::Ciphertext linear_term;
  evaluator.multiply_plain(enc_x, one_half, linear_term);
  evaluator.rescale_to_next_inplace(linear_term);
  linear_term.scale() = scale;
  evaluator.mod_switch_to_inplace(linear_term, output.parms_id());
  evaluator.add_inplace(output, linear_term);

  return output;
}

} // namespace

std::vector<seal::Ciphertext> silu(
    std::vector<seal::Ciphertext> &enc_x,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys) {
  (void)model_params;
  std::vector<seal::Ciphertext> output(enc_x.size());
  const int thread_count = thread_count_for(enc_x.size());
  std::vector<std::exception_ptr> errors(
      static_cast<std::size_t>(thread_count));

#pragma omp parallel num_threads(thread_count)
  {
    const std::size_t thread_index =
        static_cast<std::size_t>(omp_get_thread_num());
    std::optional<seal::CKKSEncoder> thread_encoder;
    std::optional<seal::Evaluator> thread_evaluator;
    try {
      thread_encoder.emplace(context);
      thread_evaluator.emplace(context, *thread_encoder);
    } catch (...) {
      errors[thread_index] = std::current_exception();
    }

#pragma omp for schedule(static)
    for (std::ptrdiff_t raw_index = 0;
         raw_index < static_cast<std::ptrdiff_t>(enc_x.size()); ++raw_index) {
      if (errors[thread_index]) {
        continue;
      }
      try {
        const std::size_t index = static_cast<std::size_t>(raw_index);
        output[index] = evaluate_silu_ciphertext(
            enc_x[index], context, relin_keys, *thread_encoder,
            *thread_evaluator);
      } catch (...) {
        errors[thread_index] = std::current_exception();
      }
    }
  }

  for (const auto &error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
  return output;
}

seal::Ciphertext silu(
    seal::Ciphertext &enc_x,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys) {
  (void)model_params;

  seal::CKKSEncoder encoder(context);
  seal::Evaluator evaluator(context, encoder);
  return evaluate_silu_ciphertext(
      enc_x, context, relin_keys, encoder, evaluator);
}

std::vector<seal::Ciphertext> silu_normalized_20(
    const std::vector<seal::Ciphertext> &input,
    const seal::SEALContext &context, const seal::RelinKeys &relin_keys,
    const std::array<double, kSiluPowerCoefficientCount> &coefficients) {
  std::vector<seal::Ciphertext> output(input.size());
  const int workers = thread_count_for(input.size());
  std::vector<std::exception_ptr> errors(input.size());
#pragma omp parallel for schedule(static) num_threads(workers)
  for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(input.size()); ++i) {
    try {
      seal::CKKSEncoder encoder(context);
      seal::Evaluator evaluator(context, encoder);
      output[i] = evaluate_silu_ciphertext(input[i], context, relin_keys,
          encoder, evaluator, coefficients, 2.0);
    } catch (...) { errors[i] = std::current_exception(); }
  }
  for (auto &error : errors) if (error) std::rethrow_exception(error);
  return output;
}

} // namespace telex::nonlinear
