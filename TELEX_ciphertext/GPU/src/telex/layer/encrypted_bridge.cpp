#include "telex/layer/encrypted_bridge.hpp"

#include "telex/matrix/ciphertext_vector_ops.hpp"
#include "telex/nonlinear/RMSNorm.hpp"
#include "telex/nonlinear/gelu.hpp"
#include "telex/nonlinear/layernorm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace telex::layer {
namespace {

using Clock = std::chrono::steady_clock;
constexpr double kLayerNormVarianceBootstrapDivisor = 4096.0;

void check_vector(const std::vector<double> &values, std::size_t count,
                  const char *name) {
  if (values.size() != count) {
    throw std::invalid_argument(std::string("encrypted bridge ") + name +
                                " has the wrong feature count");
  }
}

void check_level(const std::vector<PhantomCiphertext> &values,
                 const he::gpu::Runtime &runtime, std::size_t count,
                 std::size_t level, const char *stage) {
  if (values.size() != count) {
    throw std::runtime_error(std::string(stage) + " has the wrong ciphertext count");
  }
  for (const auto &value : values) {
    if (runtime.logical_level(value).remaining != level || value.size() != 2 ||
        !value.is_ntt_form()) {
      throw std::runtime_error(std::string(stage) + " violated its packed level contract");
    }
  }
}

template <class Function>
auto measured_local(const char *name, he::gpu::Runtime &runtime,
                    EncryptedBridgeRunResult &result, Function &&function) {
  const auto encoding_start = runtime.encoding_timing();
  const auto start = Clock::now();
  auto output = function();
  const double wall = std::chrono::duration<double>(Clock::now() - start).count();
  const auto encoding_end = runtime.encoding_timing();
  EncryptedBridgeSpanTiming span;
  span.stage = name;
  span.compute_only_wall_seconds = wall;
  span.operation_wall_seconds = wall;
  span.encoding_calls = encoding_end.calls - encoding_start.calls;
  span.encoding_wall_seconds = encoding_end.wall_seconds - encoding_start.wall_seconds;
  result.append(std::move(span));
  return output;
}

void observe(const EncryptedBridgeExecutionConfig &config,
             EncryptedBridgeRunResult &result, const char *tensor,
             ReadOnlyCiphertextSpan ciphertexts, double scale = 1.0,
             double offset = 0.0, const std::vector<double> *feature_scale = nullptr) {
  if (!config.stage_observer) {
    return;
  }
  const auto start = Clock::now();
  config.stage_observer(EncryptedBridgeStageObservation{
      tensor, ciphertexts, scale, offset, feature_scale});
  result.observer_wall_seconds +=
      std::chrono::duration<double>(Clock::now() - start).count();
}

ReadOnlyCiphertextSpan view(const std::vector<PhantomCiphertext> &values) {
  return {values.data(), values.size()};
}

ReadOnlyCiphertextSpan view(const PhantomCiphertext &value) {
  return {&value, 1};
}

std::vector<PhantomCiphertext> refresh(
    const char *name, std::vector<PhantomCiphertext> inputs,
    he::gpu::Runtime &runtime, BootstrapExecutor &executor,
    const EncryptedBridgeExecutionConfig &config,
    EncryptedBridgeRunResult &result) {
  const std::string drop_name = std::string(name) + "_level_drop";
  inputs = measured_local(drop_name.c_str(), runtime, result, [&] {
    ciphertext_vector::mod_switch_to_chain(inputs, {0}, runtime);
    return std::move(inputs);
  });
  auto barrier = BootstrapBarrierConfig::b24();
  barrier.expected_batch_size = inputs.size();
  barrier.expected_output_scale = executor.profile().final_scale;
  barrier.requested_workers = inputs.size() == 1 ? 1 : config.requested_bootstrap_workers;
  auto refreshed = bootstrap_3_refresh(executor, inputs, barrier);
  const auto &parallel = refreshed.parallel;
  EncryptedBridgeSpanTiming span;
  span.stage = name;
  span.compute_only_wall_seconds = parallel.timing.wall_seconds;
  span.operation_wall_seconds = parallel.request_wall_seconds > 0.0
      ? parallel.request_wall_seconds : span.compute_only_wall_seconds;
  span.transfer_bytes = parallel.input_transfer.bytes + parallel.output_transfer.bytes;
  span.transfer_wall_seconds = parallel.input_transfer.copy_wall_seconds +
                               parallel.output_transfer.copy_wall_seconds;
  span.producer_wait_seconds = parallel.input_transfer.producer_wait_seconds +
                               parallel.output_transfer.producer_wait_seconds;
  span.bootstrap_calls = parallel.timing.bootstrap_calls;
  span.encoding_calls = parallel.timing.plaintext_encode_calls;
  span.encoding_wall_seconds = parallel.timing.plaintext_encode_work_seconds;
  result.append(std::move(span));
  return std::move(refreshed.ciphertexts);
}

PhantomCiphertext refresh_scalar(
    const char *name, PhantomCiphertext input, he::gpu::Runtime &runtime,
    BootstrapExecutor &executor, const EncryptedBridgeExecutionConfig &config,
    EncryptedBridgeRunResult &result) {
  std::vector<PhantomCiphertext> inputs;
  inputs.push_back(std::move(input));
  auto output = refresh(name, std::move(inputs), runtime, executor, config, result);
  return std::move(output.front());
}

std::vector<PhantomCiphertext> project(
    const char *name, const std::vector<PhantomCiphertext> &input,
    const vector::BsgsDiagonalCache &cache, he::gpu::Runtime &runtime,
    const ModelParams &params, const EncryptedBridgeExecutionConfig &config,
    EncryptedBridgeRunResult &result) {
  if (config.projection_executor == nullptr) {
    return measured_local(name, runtime, result, [&] {
      return vector::VecPlainMatrixMult_diag_bsgs(input, cache, runtime, params);
    });
  }
  auto projected = config.projection_executor->project_bsgs(input, {&cache}, params);
  EncryptedBridgeSpanTiming span;
  span.stage = name;
  span.compute_only_wall_seconds = projected.timing.compute_only_wall_seconds;
  span.operation_wall_seconds = projected.timing.request_wall_seconds;
  span.plaintext_cache_hits = projected.timing.plaintext_cache_hits;
  span.plaintext_cache_misses = projected.timing.plaintext_cache_misses;
  result.append(std::move(span));
  return std::move(projected.ciphertexts);
}

std::vector<PhantomCiphertext> add_bias(
    const char *name, std::vector<PhantomCiphertext> values,
    const std::vector<double> &bias, he::gpu::Runtime &runtime,
    const ModelParams &params, EncryptedBridgeRunResult &result) {
  return measured_local(name, runtime, result, [&] {
    const std::size_t capacity = runtime.slot_count() / params.bsz;
    runtime.for_each(values.size(), [&](std::size_t ciphertext,
                                       he::gpu::parallel::WorkerContext &worker) {
      std::vector<double> packed(runtime.slot_count());
      for (std::size_t feature = 0; feature < capacity; ++feature) {
        for (std::size_t batch = 0; batch < params.bsz; ++batch) {
          packed[feature * params.bsz + batch] = bias[ciphertext * capacity + feature];
        }
      }
      const auto plain = runtime.encode_native(worker, packed, values[ciphertext].scale(),
                                                runtime.native_level(values[ciphertext]));
      values[ciphertext] = runtime.add_plain(worker, values[ciphertext], plain);
    });
    return std::move(values);
  });
}

} // namespace

EncryptedBridgeArtifacts prepare_encrypted_bridge_artifacts(
    const experiment::PlaintextBridgeWeights &weights, const ModelParams &params,
    EncryptedBridgeNumericalScaling scaling, double layernorm_epsilon) {
  const auto count = params.hidden_size;
  if (count == 0 || params.head_size == 0 || count % params.head_size != 0) {
    throw std::invalid_argument("encrypted bridge requires complete packed feature blocks");
  }
  check_vector(weights.final_norm, count, "final norm");
  check_vector(weights.projector_in_bias, count, "first projection bias");
  check_vector(weights.projector_out_bias, count, "second projection bias");
  check_vector(weights.projector_norm, count, "LayerNorm weight");
  check_vector(weights.projector_norm_bias, count, "LayerNorm bias");
  if (!(scaling.final_rms_alpha > 0.0) || !(scaling.layernorm_alpha > 0.0) ||
      !std::isfinite(scaling.final_rms_alpha) || !std::isfinite(scaling.layernorm_alpha) ||
      scaling.gelu_radius != 40.0 || !(layernorm_epsilon > 0.0)) {
    throw std::invalid_argument("encrypted bridge requires positive RMS/LN scaling and GELU radius 40");
  }
  if (scaling.gelu_coefficients.empty()) {
    scaling.gelu_coefficients = nonlinear::gelu_normalized_coefficients();
  }
  if (scaling.gelu_coefficients.size() != 64) {
    throw std::invalid_argument("encrypted bridge GELU requires 64 even Chebyshev coefficients");
  }
  EncryptedBridgeArtifacts artifacts;
  artifacts.scaling = std::move(scaling);
  artifacts.layernorm_epsilon = layernorm_epsilon;
  artifacts.final_norm_recovery = weights.final_norm;
  const double rms_recovery = std::sqrt(artifacts.scaling.final_rms_alpha);
  for (double &value : artifacts.final_norm_recovery) {
    value *= rms_recovery;
  }
  Matrix first = weights.projector_in;
  Matrix second = weights.projector_out;
  if (first.size() != count || second.size() != count) {
    throw std::invalid_argument("encrypted bridge projection matrices must be hidden x hidden");
  }
  for (std::size_t row = 0; row < count; ++row) {
    check_vector(first[row], count, "first projection row");
    check_vector(second[row], count, "second projection row");
    for (std::size_t column = 0; column < count; ++column) {
      first[row][column] *= artifacts.final_norm_recovery[column] / artifacts.scaling.gelu_radius;
      second[row][column] *= artifacts.scaling.gelu_radius;
    }
  }
  const auto ciphertext_count = count / params.head_size;
  const auto layout = vector::select_bsgs_layout(ciphertext_count, ciphertext_count, params.head_size);
  artifacts.projector_in = vector::make_bsgs_diagonal_cache(first, params.head_size, layout);
  artifacts.projector_out = vector::make_bsgs_diagonal_cache(second, params.head_size, layout);
  artifacts.projector_in_bias = weights.projector_in_bias;
  for (double &value : artifacts.projector_in_bias) {
    value /= artifacts.scaling.gelu_radius;
  }
  artifacts.projector_out_bias = weights.projector_out_bias;
  artifacts.layernorm_weight = weights.projector_norm;
  artifacts.layernorm_bias = weights.projector_norm_bias;
  return artifacts;
}

std::vector<BsgsPlaintextSetupTiming> prepare_encrypted_bridge_plaintexts(
    const EncryptedBridgeArtifacts &artifacts, BsgsProjectionExecutor &executor,
    const ModelParams &params, double scale) {
  std::vector<BsgsPlaintextSetupTiming> setup;
  setup.push_back(executor.prepare_bsgs({&artifacts.projector_in}, params, {19}, scale));
  setup.push_back(executor.prepare_bsgs({&artifacts.projector_out}, params, {10}, scale));
  return setup;
}

void EncryptedBridgeRunResult::append(EncryptedBridgeSpanTiming span) {
  compute_only_wall_seconds += span.compute_only_wall_seconds;
  operation_wall_seconds += span.operation_wall_seconds;
  bootstrap_calls += span.bootstrap_calls;
  spans.push_back(std::move(span));
}

EncryptedBridgeRunResult encrypted_bridge_forward(
    std::vector<PhantomCiphertext> hidden, he::gpu::Runtime &runtime,
    BootstrapExecutor &bootstrap_executor, const ModelParams &params,
    const EncryptedBridgeArtifacts &artifacts,
    const EncryptedBridgeExecutionConfig &config) {
  const std::size_t count = params.hidden_size / params.head_size;
  if (params.bsz == 0 || runtime.slot_count() / params.bsz != params.head_size ||
      !bootstrap_executor.prepared()) {
    throw std::invalid_argument("encrypted bridge requires matching packed layout and a prepared bootstrap executor");
  }
  check_level(hidden, runtime, count, 20, "bridge input");
  EncryptedBridgeRunResult result;
  auto inverse = measured_local("final_rms_statistic", runtime, result, [&] {
    return nonlinear::compute_packed_inverse_rms(
        hidden, runtime, params, he::gpu::LogicalLevel{17}, artifacts.scaling.final_rms_alpha);
  });
  inverse = refresh_scalar("final_rms_inverse_bootstrap", std::move(inverse), runtime,
                           bootstrap_executor, config, result);
  auto normalized = measured_local("final_rms_apply", runtime, result, [&] {
    return nonlinear::apply_packed_inverse_rms(hidden, inverse, runtime, params);
  });
  check_level(normalized, runtime, count, 19, "final RMS base");
  observe(config, result, "final_rms", view(normalized), 1.0, 0.0,
          &artifacts.final_norm_recovery);
  hidden.clear();
  inverse = PhantomCiphertext{};

  auto pre_gelu = project("projector_in", normalized, artifacts.projector_in,
                          runtime, params, config, result);
  pre_gelu = add_bias("projector_in_bias", std::move(pre_gelu), artifacts.projector_in_bias,
                      runtime, params, result);
  check_level(pre_gelu, runtime, count, 18, "projector input");
  observe(config, result, "projector_pre_gelu", view(pre_gelu), artifacts.scaling.gelu_radius);
  normalized.clear();
  auto activated = measured_local("projector_gelu", runtime, result, [&] {
    return nonlinear::gelu_normalized(pre_gelu, runtime, params, artifacts.scaling.gelu_coefficients);
  });
  check_level(activated, runtime, count, 10, "projector GELU");
  observe(config, result, "projector_gelu", view(activated), artifacts.scaling.gelu_radius);
  pre_gelu.clear();

  auto pre_layernorm = project("projector_out", activated, artifacts.projector_out,
                               runtime, params, config, result);
  pre_layernorm = add_bias("projector_out_bias", std::move(pre_layernorm), artifacts.projector_out_bias,
                           runtime, params, result);
  check_level(pre_layernorm, runtime, count, 9, "projector output");
  observe(config, result, "projector_pre_layernorm", view(pre_layernorm));
  activated.clear();
  auto statistics = measured_local("projector_layernorm_statistics_bootstrap_div4096", runtime, result, [&] {
    return nonlinear::compute_packed_layernorm_statistics(
        pre_layernorm, runtime, params, artifacts.layernorm_epsilon,
        artifacts.scaling.layernorm_alpha / kLayerNormVarianceBootstrapDivisor);
  });
  observe(config, result, "projector_mean", view(statistics.mean));
  observe(config, result, "projector_variance", view(statistics.scaled_variance),
          kLayerNormVarianceBootstrapDivisor / artifacts.scaling.layernorm_alpha,
          -artifacts.layernorm_epsilon);
  pre_layernorm.clear();
  statistics.mean = PhantomCiphertext{};
  auto scaled_variance = refresh_scalar(
      "projector_variance_bootstrap", std::move(statistics.scaled_variance), runtime,
      bootstrap_executor, config, result);
  scaled_variance = measured_local("projector_variance_bootstrap_restore_x4096", runtime, result, [&] {
    runtime.for_each(1, [&](std::size_t, he::gpu::parallel::WorkerContext &worker) {
      for (int doubling = 0; doubling < 12; ++doubling) {
        scaled_variance = runtime.add(worker, scaled_variance, scaled_variance);
      }
    });
    return std::move(scaled_variance);
  });
  auto inverse_std = measured_local("projector_inverse_std", runtime, result, [&] {
    return nonlinear::compute_inverse_sqrt(scaled_variance, runtime);
  });
  scaled_variance = PhantomCiphertext{};
  auto output = measured_local("projector_layernorm_apply", runtime, result, [&] {
    return nonlinear::apply_packed_layernorm(
        statistics.centered, inverse_std, runtime, params, artifacts.layernorm_weight,
        artifacts.layernorm_bias, artifacts.scaling.layernorm_alpha);
  });
  check_level(output, runtime, count, 3, "projector LayerNorm");
  statistics.centered.clear();
  inverse_std = PhantomCiphertext{};
  result.hidden = refresh("post_prj_bootstrap", std::move(output), runtime,
                           bootstrap_executor, config, result);
  check_level(result.hidden, runtime, count, 20, "bridge output");
  observe(config, result, "post_prj", view(result.hidden));
  return result;
}

} // namespace telex::layer
