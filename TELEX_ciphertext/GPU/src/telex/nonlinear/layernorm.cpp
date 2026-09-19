#include "telex/nonlinear/layernorm.hpp"
#include "telex/nonlinear/RMSNorm.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace telex::nonlinear {
namespace {

using Worker = he::gpu::parallel::WorkerContext;

std::size_t packed_width(const std::vector<PhantomCiphertext> &input,
                          const he::gpu::Runtime &runtime,
                          const ModelParams &params) {
  if (input.empty() || params.bsz == 0 || runtime.slot_count() % params.bsz) {
    throw std::invalid_argument("LayerNorm needs a nonempty row-packed batch");
  }
  const std::size_t width = runtime.slot_count() / params.bsz;
  if ((width & (width - 1)) != 0 || input.size() * width != params.hidden_size) {
    throw std::invalid_argument("LayerNorm packing must cover every hidden feature");
  }
  const auto level = he::gpu::Runtime::native_level(input.front());
  const double scale = input.front().scale();
  for (const auto &cipher : input) {
    if (cipher.size() != 2 || !cipher.is_ntt_form() ||
        he::gpu::Runtime::native_level(cipher) != level ||
        !std::isfinite(cipher.scale()) || cipher.scale() <= 0.0 ||
        std::abs(cipher.scale() / scale - 1.0) > 1.0e-3) {
      throw std::invalid_argument("LayerNorm ciphertext metadata must match");
    }
  }
  return width;
}

void validate_alpha(double alpha) {
  if (!std::isfinite(alpha) || alpha <= 0.0) {
    throw std::invalid_argument("LayerNorm statistic alpha must be positive");
  }
}

PhantomCiphertext sum_features(const std::vector<PhantomCiphertext> &input,
                               he::gpu::Runtime &runtime, Worker &worker,
                               std::size_t width, std::size_t lanes) {
  auto result = runtime.deep_copy(worker, input.front());
  for (std::size_t index = 1; index < input.size(); ++index) {
    runtime.add_inplace(worker, result, input[index]);
  }
  for (std::size_t stride = width / 2; stride != 0; stride /= 2) {
    auto rotated = runtime.rotate(worker, result, static_cast<int>(stride * lanes));
    runtime.add_inplace(worker, result, rotated);
  }
  return result;
}

PhantomCiphertext multiply_constant(he::gpu::Runtime &runtime, Worker &worker,
                                    const PhantomCiphertext &input,
                                    double value, double scale) {
  const auto plain = runtime.encode_native(
      worker, std::vector<double>(runtime.slot_count(), value), scale,
      he::gpu::Runtime::native_level(input));
  auto result = runtime.deep_copy(worker, input);
  runtime.multiply_plain_inplace(worker, result, plain);
  runtime.rescale_to_next_inplace(worker, result);
  result.set_scale(scale);
  return result;
}

} // namespace

PackedLayerNormStatistics compute_packed_layernorm_statistics(
    const std::vector<PhantomCiphertext> &input,
    he::gpu::Runtime &runtime, const ModelParams &model_params,
    double epsilon, double statistic_alpha) {
  const std::size_t width = packed_width(input, runtime, model_params);
  validate_alpha(statistic_alpha);
  if (!std::isfinite(epsilon) || epsilon <= 0.0 ||
      runtime.logical_level(input.front()).remaining < 3) {
    throw std::invalid_argument("LayerNorm statistics need positive epsilon and three levels");
  }
  const double scale = input.front().scale();
  PackedLayerNormStatistics result;
  runtime.for_each(1, [&](std::size_t, Worker &worker) {
    auto sum = sum_features(input, runtime, worker, width, model_params.bsz);
    result.mean = multiply_constant(runtime, worker, sum,
                                    1.0 / model_params.hidden_size, scale);
  });
  result.centered.resize(input.size());
  runtime.for_each(input.size(), [&](std::size_t index, Worker &worker) {
    auto value = runtime.mod_switch_to_native(
        worker, input[index], he::gpu::Runtime::native_level(result.mean));
    value.set_scale(scale);
    result.centered[index] = runtime.sub(worker, value, result.mean);
    result.centered[index].set_scale(scale);
  });

  std::vector<PhantomCiphertext> squared(input.size());
  runtime.for_each(input.size(), [&](std::size_t index, Worker &worker) {
    squared[index] = runtime.deep_copy(worker, result.centered[index]);
    runtime.multiply_inplace(worker, squared[index], result.centered[index]);
  });
  runtime.for_each(1, [&](std::size_t, Worker &worker) {
    auto sum = std::move(squared.front());
    for (std::size_t index = 1; index < squared.size(); ++index) {
      runtime.add_inplace(worker, sum, squared[index]);
    }
    runtime.relinearize_inplace(worker, sum);
    runtime.rescale_to_next_inplace(worker, sum);
    sum.set_scale(scale);
    for (std::size_t stride = width / 2; stride != 0; stride /= 2) {
      auto rotated = runtime.rotate(
          worker, sum, static_cast<int>(stride * model_params.bsz));
      runtime.add_inplace(worker, sum, rotated);
    }
    auto variance = multiply_constant(
        runtime, worker, sum, statistic_alpha / model_params.hidden_size, scale);
    const auto eps = runtime.encode_native(
        worker, std::vector<double>(runtime.slot_count(), statistic_alpha * epsilon),
        scale, he::gpu::Runtime::native_level(variance));
    result.scaled_variance = runtime.add_plain(worker, variance, eps);
    result.scaled_variance.set_scale(scale);
  });
  return result;
}

std::vector<PhantomCiphertext> apply_packed_layernorm(
    const std::vector<PhantomCiphertext> &centered,
    const PhantomCiphertext &inverse_std, he::gpu::Runtime &runtime,
    const ModelParams &model_params, const std::vector<double> &gamma,
    const std::vector<double> &beta, double statistic_alpha) {
  const std::size_t width = packed_width(centered, runtime, model_params);
  validate_alpha(statistic_alpha);
  if (gamma.size() != model_params.hidden_size || beta.size() != gamma.size()) {
    throw std::invalid_argument("LayerNorm gamma/beta must match hidden_size");
  }
  const auto target_level = std::max(
      he::gpu::Runtime::native_level(centered.front()),
      he::gpu::Runtime::native_level(inverse_std));
  if (runtime.level_map().to_logical(target_level).remaining < 2) {
    throw std::invalid_argument("LayerNorm affine application needs two levels");
  }
  PhantomCiphertext aligned_inverse;
  runtime.for_each(1, [&](std::size_t, Worker &worker) {
    aligned_inverse = runtime.mod_switch_to_native(worker, inverse_std, target_level);
    aligned_inverse.set_scale(centered.front().scale());
  });
  std::vector<double> recovered_gamma(gamma);
  const double recovery = std::sqrt(statistic_alpha);
  for (auto &value : recovered_gamma) {
    value *= recovery;
  }
  auto result = apply_packed_inverse_rms(
      centered, aligned_inverse, runtime, model_params, recovered_gamma);
  runtime.for_each(result.size(), [&](std::size_t index, Worker &worker) {
    std::vector<double> packed_beta(runtime.slot_count());
    for (std::size_t feature = 0; feature < width; ++feature) {
      for (std::size_t lane = 0; lane < model_params.bsz; ++lane) {
        packed_beta[feature * model_params.bsz + lane] = beta[index * width + feature];
      }
    }
    const auto bias = runtime.encode_native(
        worker, packed_beta, result[index].scale(),
        he::gpu::Runtime::native_level(result[index]));
    result[index] = runtime.add_plain(worker, result[index], bias);
  });
  return result;
}

} // namespace telex::nonlinear
