#include "telex/nonlinear/RMSNorm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace telex::nonlinear {
namespace {

struct PackedRmsLayout {
  std::size_t slot_count;
  std::size_t features_per_ciphertext;
};

void validate_statistic_alpha(double statistic_alpha) {
  if (!std::isfinite(statistic_alpha) || statistic_alpha <= 0.0) {
    throw std::invalid_argument(
        "RMSNorm statistic alpha must be finite and positive");
  }
}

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

void validate_matching_batch(const std::vector<PhantomCiphertext> &input,
                             std::string_view name) {
  if (input.empty()) {
    throw std::invalid_argument(std::string(name) + " must not be empty");
  }
  validate_ciphertext(input.front(), name);
  const auto level = he::gpu::Runtime::native_level(input.front());
  const auto degree = input.front().poly_modulus_degree();
  const auto coeff_count = input.front().coeff_modulus_size();
  const double scale = input.front().scale();
  for (const auto &cipher : input) {
    validate_ciphertext(cipher, name);
    const double scale_error =
        std::abs(cipher.scale() - scale) / std::max(cipher.scale(), scale);
    if (he::gpu::Runtime::native_level(cipher) != level ||
        cipher.poly_modulus_degree() != degree ||
        cipher.coeff_modulus_size() != coeff_count ||
        scale_error > 1.0e-3) {
      throw std::invalid_argument(
          std::string(name) +
          " ciphertexts must have matching native level, scale, and shape");
    }
  }
}

PackedRmsLayout validate_packed_input(
    const std::vector<PhantomCiphertext> &input,
    const he::gpu::Runtime &runtime, const ModelParams &model_params,
    const std::vector<double> &norm_weight = {}) {
  validate_matching_batch(input, "packed RMSNorm input");
  if (model_params.bsz == 0 ||
      runtime.slot_count() % model_params.bsz != 0) {
    throw std::invalid_argument(
        "CKKS slot count must be divisible by RMSNorm batch size");
  }
  const std::size_t features_per_ciphertext =
      runtime.slot_count() / model_params.bsz;
  if (features_per_ciphertext == 0 ||
      model_params.hidden_size % features_per_ciphertext != 0 ||
      input.size() != model_params.hidden_size / features_per_ciphertext) {
    throw std::invalid_argument(
        "packed RMSNorm ciphertext shape does not match hidden_size");
  }
  if ((features_per_ciphertext & (features_per_ciphertext - 1)) != 0) {
    throw std::invalid_argument(
        "packed RMSNorm features per ciphertext must be a power of two");
  }
  if (!norm_weight.empty() && norm_weight.size() != model_params.hidden_size) {
    throw std::invalid_argument(
        "packed RMSNorm weight count must equal hidden_size");
  }
  return {runtime.slot_count(), features_per_ciphertext};
}

PhantomPlaintext encode_values(he::gpu::Runtime &runtime,
                               he::gpu::parallel::WorkerContext &worker,
                               std::vector<double> values, double scale,
                               he::gpu::NativeLevel level) {
  if (values.size() != runtime.slot_count()) {
    throw std::invalid_argument(
        "RMSNorm plaintext vector must fill the configured slot shape");
  }
  return runtime.encode_native(worker, values, scale, level);
}

PhantomPlaintext encode_constant(he::gpu::Runtime &runtime,
                                 he::gpu::parallel::WorkerContext &worker,
                                 double value, double scale,
                                 he::gpu::NativeLevel level) {
  return encode_values(runtime, worker,
                       std::vector<double>(runtime.slot_count(), value),
                       scale, level);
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
        "RMSNorm multiplication requires matching native levels");
  }
  auto result = runtime.deep_copy(worker, left);
  runtime.multiply_inplace(worker, result, right);
  runtime.relinearize_inplace(worker, result);
  return rescale_fixed(runtime, worker, std::move(result), scale);
}

PhantomCiphertext square_rescaled(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &input, double scale) {
  return multiply_rescaled(runtime, worker, input, input, scale);
}

PhantomCiphertext multiply_plain_rescaled(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &input, const PhantomPlaintext &plain,
    double scale) {
  if (he::gpu::Runtime::native_level(input) !=
      he::gpu::Runtime::native_level(plain)) {
    throw std::invalid_argument(
        "RMSNorm plaintext multiplication requires matching native levels");
  }
  auto result = runtime.deep_copy(worker, input);
  runtime.multiply_plain_inplace(worker, result, plain);
  return rescale_fixed(runtime, worker, std::move(result), scale);
}

PhantomCiphertext multiply_constant_rescaled(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &input, double value, double scale) {
  const auto plain = encode_constant(runtime, worker, value, scale,
                                     he::gpu::Runtime::native_level(input));
  return multiply_plain_rescaled(runtime, worker, input, plain, scale);
}

PhantomCiphertext aligned(he::gpu::Runtime &runtime,
                          he::gpu::parallel::WorkerContext &worker,
                          const PhantomCiphertext &input,
                          he::gpu::NativeLevel target, double scale) {
  if (he::gpu::Runtime::native_level(input) > target) {
    throw std::invalid_argument(
        "RMSNorm cannot move a ciphertext toward an earlier native level");
  }
  auto result = runtime.mod_switch_to_native(worker, input, target);
  result.set_scale(scale);
  return result;
}

PhantomCiphertext negate(he::gpu::Runtime &runtime,
                         he::gpu::parallel::WorkerContext &worker,
                         const PhantomCiphertext &input) {
  return runtime.negate(worker, input);
}

PhantomCiphertext initial_inverse_sqrt_guess(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &input, double scale) {
  auto result = multiply_constant_rescaled(
      runtime, worker, input, -1.29054537e-4, scale);
  const auto constant = encode_constant(
      runtime, worker, 1.29054537e-1, scale,
      he::gpu::Runtime::native_level(result));
  result = runtime.add_plain(worker, result, constant);
  result.set_scale(scale);
  return result;
}

PhantomCiphertext newton_inverse_sqrt(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &input, PhantomCiphertext estimate,
    int iterations, double scale) {
  for (int iteration = 0; iteration < iterations; ++iteration) {
    const auto estimate_squared =
        square_rescaled(runtime, worker, estimate, scale);

    auto negative_half_input = multiply_constant_rescaled(
        runtime, worker, input, -0.5, scale);
    const auto estimate_level = he::gpu::Runtime::native_level(estimate);
    const auto first_target =
        std::max(he::gpu::Runtime::native_level(negative_half_input),
                 estimate_level);
    negative_half_input =
        aligned(runtime, worker, negative_half_input, first_target, scale);
    auto aligned_estimate =
        aligned(runtime, worker, estimate, first_target, scale);
    auto cubic_term = multiply_rescaled(
        runtime, worker, negative_half_input, aligned_estimate, scale);

    auto aligned_squared = aligned(
        runtime, worker, estimate_squared,
        he::gpu::Runtime::native_level(cubic_term), scale);
    cubic_term = multiply_rescaled(
        runtime, worker, cubic_term, aligned_squared, scale);

    auto linear = multiply_constant_rescaled(
        runtime, worker, estimate, 1.5, scale);
    linear = aligned(runtime, worker, linear,
                     he::gpu::Runtime::native_level(cubic_term), scale);
    cubic_term.set_scale(scale);
    runtime.add_inplace(worker, linear, cubic_term);
    linear.set_scale(scale);
    estimate = std::move(linear);
  }
  return estimate;
}

PhantomCiphertext goldschmidt_inverse_sqrt(
    he::gpu::Runtime &runtime, he::gpu::parallel::WorkerContext &worker,
    const PhantomCiphertext &value, PhantomCiphertext estimate,
    int iterations, double scale) {
  auto aligned_value = aligned(runtime, worker, value,
                               he::gpu::Runtime::native_level(estimate), scale);
  auto x = multiply_rescaled(
      runtime, worker, aligned_value, estimate, scale);
  auto h = multiply_constant_rescaled(
      runtime, worker, estimate, 0.5, scale);

  for (int iteration = 0; iteration < iterations; ++iteration) {
    auto correction = multiply_rescaled(runtime, worker, x, h, scale);
    correction = negate(runtime, worker, correction);
    const auto half = encode_constant(
        runtime, worker, 0.5, scale,
        he::gpu::Runtime::native_level(correction));
    correction = runtime.add_plain(worker, correction, half);
    correction.set_scale(scale);

    x = aligned(runtime, worker, x,
                he::gpu::Runtime::native_level(correction), scale);
    auto x_delta = multiply_rescaled(
        runtime, worker, x, correction, scale);
    x = aligned(runtime, worker, x,
                he::gpu::Runtime::native_level(x_delta), scale);
    x_delta.set_scale(scale);
    runtime.add_inplace(worker, x, x_delta);
    x.set_scale(scale);

    h = aligned(runtime, worker, h,
                he::gpu::Runtime::native_level(correction), scale);
    auto h_delta = multiply_rescaled(
        runtime, worker, h, correction, scale);
    h = aligned(runtime, worker, h,
                he::gpu::Runtime::native_level(h_delta), scale);
    h_delta.set_scale(scale);
    runtime.add_inplace(worker, h, h_delta);
    h.set_scale(scale);
  }
  return multiply_constant_rescaled(runtime, worker, h, 2.0, scale);
}

PhantomCiphertext inverse_sqrt(he::gpu::Runtime &runtime,
                               he::gpu::parallel::WorkerContext &worker,
                               const PhantomCiphertext &input,
                               double scale) {
  const auto input_level = he::gpu::Runtime::native_level(input);
  auto estimate = initial_inverse_sqrt_guess(runtime, worker, input, scale);
  estimate = newton_inverse_sqrt(
      runtime, worker, input, std::move(estimate), 4, scale);
  auto result = goldschmidt_inverse_sqrt(
      runtime, worker, input, std::move(estimate), 2, scale);
  if (he::gpu::Runtime::native_level(result) != input_level + 15) {
    throw std::logic_error(
        "inverse sqrt violated its 15-level native-depth contract");
  }
  result.set_scale(scale);
  return result;
}

PhantomCiphertext sum_squared_terms(
    const std::vector<PhantomCiphertext> &input,
    he::gpu::Runtime &runtime,
    he::gpu::NativeLevel statistics_level, double scale) {
  std::vector<PhantomCiphertext> squared(input.size());
  runtime.for_each(input.size(),
                   [&](std::size_t index,
                       he::gpu::parallel::WorkerContext &task_worker) {
    auto term = aligned(runtime, task_worker, input[index],
                        statistics_level, scale);
    squared[index] = runtime.deep_copy(task_worker, term);
    runtime.multiply_inplace(
        task_worker, squared[index], term);
  });

  PhantomCiphertext sum;
  runtime.for_each(1, [&](std::size_t,
                          he::gpu::parallel::WorkerContext &worker) {
    auto reduced = std::move(squared.front());
    for (std::size_t index = 1; index < squared.size(); ++index) {
      runtime.add_inplace(worker, reduced, squared[index]);
    }
    runtime.relinearize_inplace(worker, reduced);
    sum = rescale_fixed(runtime, worker, std::move(reduced), scale);
  });
  return sum;
}

PhantomCiphertext finish_inverse_rms(
    PhantomCiphertext sum_squared, he::gpu::Runtime &runtime,
    he::gpu::parallel::WorkerContext &worker,
    const ModelParams &model_params, double scale,
    double statistic_alpha) {
  validate_statistic_alpha(statistic_alpha);
  sum_squared = multiply_constant_rescaled(
      runtime, worker, sum_squared,
      statistic_alpha / static_cast<double>(model_params.hidden_size), scale);
  const auto epsilon = encode_constant(
      runtime, worker, statistic_alpha * model_params.rms_norm_eps, scale,
      he::gpu::Runtime::native_level(sum_squared));
  sum_squared = runtime.add_plain(worker, sum_squared, epsilon);
  sum_squared.set_scale(scale);
  return inverse_sqrt(runtime, worker, sum_squared, scale);
}

} // namespace

PhantomCiphertext compute_inverse_sqrt(
    const PhantomCiphertext &input, he::gpu::Runtime &runtime) {
  validate_ciphertext(input, "inverse square root input");
  if (runtime.logical_level(input).remaining < 15) {
    throw std::invalid_argument("inverse square root needs fifteen levels");
  }
  PhantomCiphertext result;
  runtime.for_each(1, [&](std::size_t,
                          he::gpu::parallel::WorkerContext &worker) {
    result = inverse_sqrt(runtime, worker, input, input.scale());
  });
  return result;
}

std::vector<PhantomCiphertext> input_RMSNorm(
    std::vector<PhantomCiphertext> &enc_x, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &norm_weight, double statistic_alpha) {
  validate_statistic_alpha(statistic_alpha);
  validate_matching_batch(enc_x, "pre-RMSNorm input");
  if (enc_x.size() != model_params.hidden_size) {
    throw std::invalid_argument(
        "pre-RMSNorm ciphertext count must equal hidden_size");
  }
  if (model_params.hidden_size == 0 ||
      (!norm_weight.empty() && norm_weight.size() != model_params.hidden_size)) {
    throw std::invalid_argument(
        "pre-RMSNorm weights must be empty or match hidden_size");
  }

  const auto input_level = he::gpu::Runtime::native_level(enc_x.front());
  const double scale = enc_x.front().scale();
  auto sum = sum_squared_terms(enc_x, runtime, input_level, scale);
  PhantomCiphertext inverse_rms;
  runtime.for_each(1, [&](std::size_t,
                          he::gpu::parallel::WorkerContext &worker) {
    inverse_rms = finish_inverse_rms(
        std::move(sum), runtime, worker, model_params, scale,
        statistic_alpha);
  });

  std::vector<PhantomCiphertext> output(enc_x.size());
  runtime.for_each(enc_x.size(),
                   [&](std::size_t feature,
                       he::gpu::parallel::WorkerContext &worker) {
    auto input = aligned(runtime, worker, enc_x[feature],
                         he::gpu::Runtime::native_level(inverse_rms), scale);
    auto normalized = multiply_rescaled(
        runtime, worker, input, inverse_rms, scale);
    if (!norm_weight.empty()) {
      normalized = multiply_constant_rescaled(
          runtime, worker, normalized, norm_weight[feature], scale);
    }
    const auto expected_level = input_level +
        (norm_weight.empty() ? 18U : 19U);
    if (he::gpu::Runtime::native_level(normalized) != expected_level ||
        normalized.size() != 2 || !normalized.is_ntt_form()) {
      throw std::logic_error(
          "pre-RMSNorm output violated native-level/shape contract");
    }
    output[feature] = std::move(normalized);
  });
  return output;
}

PhantomCiphertext compute_packed_inverse_rms(
    const std::vector<PhantomCiphertext> &enc_x,
    he::gpu::Runtime &runtime, const ModelParams &model_params,
    std::optional<he::gpu::LogicalLevel> statistics_level,
    double statistic_alpha) {
  validate_statistic_alpha(statistic_alpha);
  const PackedRmsLayout layout =
      validate_packed_input(enc_x, runtime, model_params);
  (void)layout;
  const auto input_logical_level = runtime.logical_level(enc_x.front());
  const auto statistics_logical_level =
      statistics_level.value_or(input_logical_level);
  if (!runtime.level_map().can_drop(input_logical_level,
                                    statistics_logical_level)) {
    throw std::invalid_argument(
        "RMSNorm statistics level cannot move upward in logical depth");
  }
  constexpr std::size_t inverse_rms_depth = 17;
  if (statistics_logical_level.remaining < inverse_rms_depth) {
    throw std::invalid_argument(
        "RMSNorm statistics level has fewer than 17 remaining levels");
  }
  const auto statistics_native_level =
      runtime.level_map().to_native(statistics_logical_level);
  const double scale = enc_x.front().scale();
  auto sum = sum_squared_terms(
      enc_x, runtime, statistics_native_level, scale);
  PhantomCiphertext inverse_rms;
  runtime.for_each(1, [&](std::size_t,
                          he::gpu::parallel::WorkerContext &worker) {
    for (std::size_t width = layout.features_per_ciphertext / 2;
         width != 0; width /= 2) {
      const std::size_t rotation = width * model_params.bsz;
      if (rotation > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("packed RMSNorm rotation exceeds int range");
      }
      auto rotated = runtime.rotate(
          worker, sum, static_cast<int>(rotation));
      sum = runtime.add(worker, sum, rotated);
      sum.set_scale(scale);
    }
    inverse_rms = finish_inverse_rms(
        std::move(sum), runtime, worker, model_params, scale,
        statistic_alpha);
  });
  const he::gpu::LogicalLevel expected_logical_level{
      statistics_logical_level.remaining - inverse_rms_depth};
  if (he::gpu::Runtime::native_level(inverse_rms) !=
          runtime.level_map().to_native(expected_logical_level) ||
      runtime.logical_level(inverse_rms).remaining !=
          expected_logical_level.remaining) {
    throw std::logic_error(
        "packed inverse RMS violated logical-level contract");
  }
  return inverse_rms;
}

std::vector<PhantomCiphertext> apply_packed_inverse_rms(
    const std::vector<PhantomCiphertext> &enc_x,
    const PhantomCiphertext &inverse_rms, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &norm_weight) {
  const PackedRmsLayout layout =
      validate_packed_input(enc_x, runtime, model_params, norm_weight);
  validate_ciphertext(inverse_rms, "packed inverse RMS");
  const auto input_level = he::gpu::Runtime::native_level(enc_x.front());
  const auto inverse_level = he::gpu::Runtime::native_level(inverse_rms);
  if (inverse_level < input_level) {
    throw std::invalid_argument(
        "packed inverse RMS cannot be at an earlier Phantom native level");
  }
  const double input_scale = enc_x.front().scale();
  const double scale_error =
      std::abs(input_scale - inverse_rms.scale()) /
      std::max(input_scale, inverse_rms.scale());
  if (!std::isfinite(scale_error) || scale_error > 1.0e-3) {
    throw std::invalid_argument(
        "packed inverse RMS scale is incompatible with input scale");
  }
  const double scale = inverse_rms.scale();

  std::vector<PhantomCiphertext> output(enc_x.size());
  runtime.for_each(enc_x.size(),
                   [&](std::size_t ciphertext,
                       he::gpu::parallel::WorkerContext &worker) {
    auto input = aligned(runtime, worker, enc_x[ciphertext],
                         inverse_level, scale);
    auto normalized = multiply_rescaled(
        runtime, worker, input, inverse_rms, scale);
    if (!norm_weight.empty()) {
      std::vector<double> packed_weight(layout.slot_count, 0.0);
      for (std::size_t local_feature = 0;
           local_feature < layout.features_per_ciphertext;
           ++local_feature) {
        const std::size_t global_feature =
            ciphertext * layout.features_per_ciphertext + local_feature;
        for (std::size_t batch = 0; batch < model_params.bsz; ++batch) {
          packed_weight[local_feature * model_params.bsz + batch] =
              norm_weight[global_feature];
        }
      }
      const auto weight = encode_values(
          runtime, worker, std::move(packed_weight), scale,
          he::gpu::Runtime::native_level(normalized));
      normalized = multiply_plain_rescaled(
          runtime, worker, normalized, weight, scale);
    }
    const auto expected_level = inverse_level +
        (norm_weight.empty() ? 1U : 2U);
    if (he::gpu::Runtime::native_level(normalized) != expected_level ||
        normalized.size() != 2 || !normalized.is_ntt_form()) {
      throw std::logic_error(
          "packed RMSNorm output violated native-level/shape contract");
    }
    output[ciphertext] = std::move(normalized);
  });
  return output;
}

std::vector<PhantomCiphertext> post_attn_RMSNorm(
    std::vector<PhantomCiphertext> &enc_att, he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &norm_weight, double statistic_alpha) {
  validate_statistic_alpha(statistic_alpha);
  auto inverse_rms = compute_packed_inverse_rms(
      enc_att, runtime, model_params, std::nullopt, statistic_alpha);
  return apply_packed_inverse_rms(
      enc_att, inverse_rms, runtime, model_params, norm_weight);
}

} // namespace telex::nonlinear
