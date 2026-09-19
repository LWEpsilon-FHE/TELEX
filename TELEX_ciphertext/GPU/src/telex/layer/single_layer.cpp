#include "telex/layer/single_layer.hpp"

#include "telex/attention/decode_attention.hpp"
#include "telex/layer/bootstrap_adapter.hpp"
#include "telex/layer/decode_preprocessing.hpp"
#include "telex/layer/projection_executor.hpp"
#include "telex/matrix/ciphertext_vector_ops.hpp"
#include "telex/nonlinear/RMSNorm.hpp"
#include "telex/nonlinear/silu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace telex::layer {
namespace {

namespace benchmark = decode_benchmark;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kBsgsBlockSize = 128;
constexpr std::size_t kDecode1x6Steps = 6;
constexpr double kScaleRelativeTolerance = 1.0e-3;

bool scales_close(double left, double right) noexcept {
  return std::isfinite(left) && std::isfinite(right) && left > 0.0 &&
         right > 0.0 &&
         std::abs(left - right) <=
             kScaleRelativeTolerance * std::max(left, right);
}

bool checked_multiply(std::size_t left, std::size_t right,
                      std::size_t &result) noexcept {
  if (left != 0 &&
      right > std::numeric_limits<std::size_t>::max() / left) {
    return false;
  }
  result = left * right;
  return true;
}

bool checked_add(std::size_t left, std::size_t right,
                 std::size_t &result) noexcept {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    return false;
  }
  result = left + right;
  return true;
}

bool supported_bsgs_layout(vector::BsgsLayout layout) noexcept {
  return (layout.baby_step_count == 8 &&
          layout.giant_step_count == 16) ||
         (layout.baby_step_count == 16 &&
          layout.giant_step_count == 8);
}

bool same_bsgs_layout(vector::BsgsLayout left,
                      vector::BsgsLayout right) noexcept {
  return left.baby_step_count == right.baby_step_count &&
         left.giant_step_count == right.giant_step_count;
}

std::size_t expected_cache_values(
    std::size_t inputs, std::size_t outputs,
    vector::BsgsLayout layout) noexcept {
  std::size_t result = outputs;
  for (std::size_t factor : {layout.giant_step_count, inputs,
                             layout.baby_step_count, kBsgsBlockSize}) {
    if (!checked_multiply(result, factor, result)) {
      return std::numeric_limits<std::size_t>::max();
    }
  }
  return result;
}

void validate_cache(const vector::BsgsDiagonalCache &cache,
                    std::size_t expected_inputs,
                    std::size_t expected_outputs,
                    vector::BsgsLayout expected_layout,
                    std::string_view name,
                    std::vector<std::string> &errors) {
  const std::string prefix(name);
  const vector::BsgsLayout actual_layout{cache.baby_step_count(),
                                         cache.giant_step_count()};
  if (cache.block_size() != kBsgsBlockSize ||
      !supported_bsgs_layout(actual_layout)) {
    errors.push_back(prefix + " has an unsupported BSGS layout");
  } else if (!same_bsgs_layout(actual_layout, expected_layout)) {
    errors.push_back(prefix + " does not use the shape-optimal BSGS layout");
  }
  if (cache.input_ciphertext_count() != expected_inputs ||
      cache.output_ciphertext_count() != expected_outputs) {
    errors.push_back(prefix + " has incompatible input/output counts");
  }
  const auto expected_values =
      expected_cache_values(expected_inputs, expected_outputs,
                            actual_layout);
  if (expected_values == std::numeric_limits<std::size_t>::max() ||
      cache.values().size() != expected_values) {
    errors.push_back(prefix + " has incompatible diagonal storage");
  }
}

std::string join_errors(const std::vector<std::string> &errors) {
  std::ostringstream message;
  message << "invalid single-layer topology";
  for (const auto &error : errors) {
    message << "; " << error;
  }
  return message.str();
}

std::vector<std::vector<PhantomCiphertext>> split_projection_outputs(
    std::vector<PhantomCiphertext> flat,
    const BsgsCacheList &ordered_caches,
    std::string_view operation) {
  if (ordered_caches.empty()) {
    throw std::logic_error(
        std::string(operation) + " has no ordered BSGS caches");
  }
  std::size_t expected = 0;
  for (const auto *cache : ordered_caches) {
    std::size_t next = 0;
    if (cache == nullptr || cache->output_ciphertext_count() == 0 ||
        !checked_add(expected, cache->output_ciphertext_count(), next)) {
      throw std::logic_error(
          std::string(operation) + " has an invalid output shape");
    }
    expected = next;
  }
  if (flat.size() != expected) {
    throw std::runtime_error(
        std::string(operation) +
        " executor returned an unexpected ciphertext count");
  }

  std::vector<std::vector<PhantomCiphertext>> groups;
  groups.reserve(ordered_caches.size());
  std::size_t offset = 0;
  for (const auto *cache : ordered_caches) {
    std::vector<PhantomCiphertext> group;
    group.reserve(cache->output_ciphertext_count());
    for (std::size_t output = 0;
         output < cache->output_ciphertext_count(); ++output) {
      group.push_back(std::move(flat[offset++]));
    }
    groups.push_back(std::move(group));
  }
  return groups;
}

std::size_t hidden_ciphertext_count(const ModelParams &params) {
  if (params.head_size == 0 || params.hidden_size % params.head_size != 0) {
    throw std::invalid_argument(
        "hidden_size must be divisible by head_size");
  }
  return params.hidden_size / params.head_size;
}

std::size_t intermediate_ciphertext_count(const ModelParams &params) {
  if (params.head_size == 0 ||
      params.intermediate_size % params.head_size != 0) {
    throw std::invalid_argument(
        "intermediate_size must be divisible by head_size");
  }
  return params.intermediate_size / params.head_size;
}

void require_ciphertext(const PhantomCiphertext &ciphertext,
                        he::gpu::LogicalLevel expected_level,
                        const he::gpu::Runtime &runtime,
                        std::string_view name) {
  if (ciphertext.size() != 2 || !ciphertext.is_ntt_form() ||
      !std::isfinite(ciphertext.scale()) || ciphertext.scale() <= 0.0 ||
      runtime.logical_level(ciphertext).remaining !=
          expected_level.remaining) {
    throw std::runtime_error(
        std::string(name) +
        " violated its ciphertext shape, scale, or logical-level contract");
  }
}

void require_ciphertexts(const std::vector<PhantomCiphertext> &ciphertexts,
                         std::size_t expected_count,
                         he::gpu::LogicalLevel expected_level,
                         const he::gpu::Runtime &runtime,
                         std::string_view name) {
  if (ciphertexts.size() != expected_count) {
    throw std::runtime_error(
        std::string(name) + " produced an unexpected ciphertext count");
  }
  if (ciphertexts.empty()) {
    throw std::runtime_error(std::string(name) + " must not be empty");
  }
  const double expected_scale = ciphertexts.front().scale();
  for (const auto &ciphertext : ciphertexts) {
    require_ciphertext(ciphertext, expected_level, runtime, name);
    if (!scales_close(ciphertext.scale(), expected_scale)) {
      throw std::runtime_error(
          std::string(name) + " produced incompatible CKKS scales");
    }
  }
}

void require_prefix(const PrefixKvBundle &prefix,
                    const he::gpu::Runtime &runtime,
                    const ModelParams &params) {
  if (prefix.key.size() != params.num_kv_heads ||
      prefix.value.size() != params.num_kv_heads) {
    throw std::invalid_argument(
        "prefix cache must contain every grouped-query KV head");
  }
  for (std::size_t kv_head = 0; kv_head < params.num_kv_heads; ++kv_head) {
    require_ciphertexts(prefix.key[kv_head], params.head_size,
                        he::gpu::LogicalLevel{20}, runtime,
                        "prefix key head");
    require_ciphertexts(prefix.value[kv_head], params.head_size,
                        he::gpu::LogicalLevel{20}, runtime,
                        "prefix value head");
  }
}

void require_tail(const std::vector<PackedKvTailToken> &tail,
                  const he::gpu::Runtime &runtime,
                  const ModelParams &params) {
  for (std::size_t token = 0; token < tail.size(); ++token) {
    if (tail[token].position != params.pre_fill_sequence_length + token) {
      throw std::invalid_argument(
          "packed KV tail positions must be contiguous after the prefix");
    }
    require_ciphertexts(tail[token].key, params.num_kv_heads,
                        he::gpu::LogicalLevel{18}, runtime,
                        "historical packed key");
    require_ciphertexts(tail[token].value, params.num_kv_heads,
                        he::gpu::LogicalLevel{18}, runtime,
                        "historical packed value");
  }
}

void validate_runtime_contract(const he::gpu::Runtime &runtime,
                               const BootstrapExecutor &bootstrap_executor,
                               const ModelParams &params) {
  const auto &runtime_map = runtime.level_map();
  const auto &bootstrap_profile = bootstrap_executor.profile();
  const auto bootstrap_map = bootstrap_profile.level_map();
  if (runtime_map.max_remaining() != benchmark::kTargetRemainingLevels ||
      bootstrap_profile.computation_levels !=
          benchmark::kTargetRemainingLevels ||
      bootstrap_profile.bootstrap_levels !=
          benchmark::kTargetBootstrapLevels ||
      runtime_map.first_native() != bootstrap_map.first_native()) {
    throw std::invalid_argument(
        "Runtime and classic bootstrapper do not share the target c20..c0 "
        "level map");
  }
  if (!bootstrap_executor.prepared()) {
    throw std::logic_error(
        "single_layer_forward requires a prepared classic Bootstrapper");
  }
  const auto application_steps =
      he::ClassicBootstrapProfile::target_decode_rotation_steps(params.bsz);
  if (!bootstrap_executor.covers_application_rotation_steps(
          application_steps)) {
    throw std::logic_error(
        "single_layer_forward requires Bootstrapper::prepare with the target "
        "decode application rotations");
  }
}

NamedCiphertextView make_view(
    const char *name, const std::vector<PhantomCiphertext> &ciphertexts) {
  return NamedCiphertextView{
      name, {ciphertexts.data(), ciphertexts.size()}};
}

NamedCiphertextView make_view(const char *name,
                              const PhantomCiphertext &ciphertext) {
  return NamedCiphertextView{name, {&ciphertext, 1}};
}

void notify(
    const SingleLayerExecutionConfig &config,
    benchmark::DecodeStage stage, std::size_t position,
    std::initializer_list<NamedCiphertextView> outputs = {}) {
  if (config.stage_completed) {
    config.stage_completed(stage);
  }
  if (config.stage_observer) {
    const SingleLayerStageObservation observation{
        stage,
        config.observation_step,
        config.observation_layer,
        position,
        outputs.begin(),
        outputs.size(),
    };
    config.stage_observer(observation);
  }
}

struct LocalSpanStart {
  Clock::time_point wall;
  const he::gpu::Runtime *runtime{};
  he::gpu::EncodingTiming encoding;
};

LocalSpanStart start_local_span(const he::gpu::Runtime &runtime) {
  return LocalSpanStart{Clock::now(), &runtime, runtime.encoding_timing()};
}

void record_local_span(DecodeComputeTiming &timing,
                       benchmark::DecodeStage first_stage,
                       LocalSpanStart start,
                       benchmark::DecodeStage last_stage) {
  const double wall =
      std::chrono::duration<double>(Clock::now() - start.wall).count();
  const auto encoding_end = start.runtime->encoding_timing();
  if (encoding_end.calls < start.encoding.calls ||
      encoding_end.wall_seconds < start.encoding.wall_seconds) {
    throw std::logic_error("encoding timing counter reset inside a stage");
  }
  const double encoding_wall =
      encoding_end.wall_seconds - start.encoding.wall_seconds;
  if (encoding_wall > wall + 1.0e-6) {
    throw std::logic_error(
        "isolated encoding interval exceeds its containing stage wall");
  }
  timing.append(DecodeComputeSpanTiming{
      first_stage,
      last_stage,
      wall,
      wall,
      0,
      0.0,
      0.0,
      0,
      encoding_end.calls - start.encoding.calls,
      encoding_wall,
      std::max(0.0, wall - encoding_wall)});
}

void record_bootstrap_span(
    DecodeComputeTiming &timing, benchmark::DecodeStage stage,
    const BootstrapBarrierResult &barrier) {
  const auto &parallel = barrier.parallel;
  const double compute = parallel.timing.wall_seconds;
  const double operation = parallel.request_wall_seconds > 0.0
                               ? parallel.request_wall_seconds
                               : compute;
  if (parallel.timing.plaintext_encode_work_seconds > compute + 1.0e-6) {
    throw std::logic_error(
        "bootstrap encoding interval exceeds its serial compute wall");
  }
  timing.append(DecodeComputeSpanTiming{
      stage,
      stage,
      compute,
      operation,
      static_cast<std::uint64_t>(parallel.input_transfer.bytes) +
          static_cast<std::uint64_t>(parallel.output_transfer.bytes),
      parallel.input_transfer.copy_wall_seconds +
          parallel.output_transfer.copy_wall_seconds,
      parallel.input_transfer.producer_wait_seconds +
          parallel.output_transfer.producer_wait_seconds,
      parallel.timing.bootstrap_calls,
      parallel.timing.plaintext_encode_calls,
      parallel.timing.plaintext_encode_work_seconds,
      std::max(0.0,
               compute - parallel.timing.plaintext_encode_work_seconds)});
}

void record_projection_span(
    DecodeComputeTiming &timing, benchmark::DecodeStage stage,
    const BsgsProjectionExecutionTiming &projection) {
  if (projection.plaintext_cache_misses != 0) {
    throw std::logic_error(
        "prepared BSGS projection reported a plaintext cache miss");
  }
  const double compute = projection.compute_only_wall_seconds;
  const double operation = projection.request_wall_seconds > 0.0
                               ? projection.request_wall_seconds
                               : compute;
  timing.append(DecodeComputeSpanTiming{
      stage,
      stage,
      compute,
      operation,
      0,
      0.0,
      0.0,
      0,
      0,
      0.0,
      compute,
      projection.plaintext_cache_hits,
      projection.plaintext_cache_misses});
}

PhantomCiphertext refresh_scalar(
    PhantomCiphertext input, BootstrapExecutor &bootstrap_executor,
    DecodeComputeTiming &timing, benchmark::DecodeStage stage) {
  std::vector<PhantomCiphertext> inputs;
  inputs.reserve(1);
  inputs.push_back(std::move(input));
  auto barrier = BootstrapBarrierConfig::b1();
  barrier.expected_output_scale = bootstrap_executor.profile().final_scale;
  barrier.requested_workers = 1;
  auto refreshed = bootstrap_3_refresh(bootstrap_executor, inputs, barrier);
  record_bootstrap_span(timing, stage, refreshed);
  return std::move(refreshed.ciphertexts.front());
}

std::vector<PhantomCiphertext> refresh_vector(
    std::vector<PhantomCiphertext> inputs,
    BootstrapExecutor &bootstrap_executor,
    const SingleLayerExecutionConfig &config, DecodeComputeTiming &timing,
    benchmark::DecodeStage stage) {
  auto barrier = BootstrapBarrierConfig::b24();
  barrier.expected_batch_size = inputs.size();
  barrier.expected_output_scale = bootstrap_executor.profile().final_scale;
  barrier.requested_workers = config.requested_bootstrap_workers;
  auto refreshed = bootstrap_3_refresh(bootstrap_executor, inputs, barrier);
  record_bootstrap_span(timing, stage, refreshed);
  return std::move(refreshed.ciphertexts);
}

} // namespace

const PhantomCiphertext &ReadOnlyCiphertextSpan::operator[](
    std::size_t index) const {
  if (index >= size) {
    throw std::out_of_range("read-only ciphertext span index is out of range");
  }
  return data[index];
}

const NamedCiphertextView *SingleLayerStageObservation::find(
    std::string_view name) const noexcept {
  for (std::size_t index = 0; index < output_count; ++index) {
    if (outputs[index].name != nullptr && name == outputs[index].name) {
      return &outputs[index];
    }
  }
  return nullptr;
}

void DecodeComputeTiming::append(DecodeComputeSpanTiming span) {
  compute_only_wall_seconds += span.compute_only_wall_seconds;
  operation_wall_seconds += span.operation_wall_seconds;
  transfer_bytes += span.transfer_bytes;
  transfer_wall_seconds += span.transfer_wall_seconds;
  producer_wait_seconds += span.producer_wait_seconds;
  bootstrap_calls += span.bootstrap_calls;
  encoding_calls += span.encoding_calls;
  encoding_wall_seconds += span.encoding_wall_seconds;
  compute_excluding_encoding_wall_seconds +=
      span.compute_excluding_encoding_wall_seconds;
  plaintext_cache_hits += span.plaintext_cache_hits;
  plaintext_cache_misses += span.plaintext_cache_misses;
  spans.push_back(std::move(span));
}

void DecodeComputeTiming::append(DecodeComputeTiming timing) {
  compute_only_wall_seconds += timing.compute_only_wall_seconds;
  operation_wall_seconds += timing.operation_wall_seconds;
  transfer_bytes += timing.transfer_bytes;
  transfer_wall_seconds += timing.transfer_wall_seconds;
  producer_wait_seconds += timing.producer_wait_seconds;
  bootstrap_calls += timing.bootstrap_calls;
  encoding_calls += timing.encoding_calls;
  encoding_wall_seconds += timing.encoding_wall_seconds;
  compute_excluding_encoding_wall_seconds +=
      timing.compute_excluding_encoding_wall_seconds;
  plaintext_cache_hits += timing.plaintext_cache_hits;
  plaintext_cache_misses += timing.plaintext_cache_misses;
  spans.insert(spans.end(),
               std::make_move_iterator(timing.spans.begin()),
               std::make_move_iterator(timing.spans.end()));
}

StaticLayerArtifacts prepare_static_layer_artifacts(
    const TransformerLayerWeights &weights,
    const ModelParams &model_params) {
  if (model_params.head_size == 0 ||
      model_params.hidden_size % model_params.head_size != 0 ||
      model_params.intermediate_size % model_params.head_size != 0) {
    throw std::invalid_argument(
        "model dimensions do not define integral BSGS ciphertext counts");
  }
  const std::size_t hidden =
      model_params.hidden_size / model_params.head_size;
  const std::size_t intermediate =
      model_params.intermediate_size / model_params.head_size;
  std::size_t doubled_kv_outputs = 0;
  std::size_t qkv_outputs = 0;
  std::size_t gate_up_outputs = 0;
  if (!checked_multiply(2, model_params.num_kv_heads,
                        doubled_kv_outputs) ||
      !checked_add(model_params.num_heads, doubled_kv_outputs,
                   qkv_outputs) ||
      !checked_multiply(2, intermediate, gate_up_outputs)) {
    throw std::overflow_error("combined projection output count is too large");
  }
  const auto qkv_layout = vector::select_bsgs_layout(
      hidden, qkv_outputs, model_params.head_size);
  const auto gate_up_layout = vector::select_bsgs_layout(
      hidden, gate_up_outputs, model_params.head_size);
  StaticLayerArtifacts artifacts;
  {
    auto value = decode_preprocessing::fuse_rmsnorm_columns(
        weights.W_v, weights.input_norm);
    artifacts.value = vector::make_bsgs_diagonal_cache(
        value, model_params.head_size, qkv_layout);
  }
  artifacts.output = vector::make_bsgs_diagonal_cache(
      weights.W_o, model_params.head_size);
  {
    auto gate = decode_preprocessing::fuse_rmsnorm_columns(
        weights.W_gate, weights.post_attn_norm);
    artifacts.gate = vector::make_bsgs_diagonal_cache(
        gate, model_params.head_size, gate_up_layout);
  }
  {
    auto up = decode_preprocessing::fuse_rmsnorm_columns(
        weights.W_up, weights.post_attn_norm);
    artifacts.up = vector::make_bsgs_diagonal_cache(
        up, model_params.head_size, gate_up_layout);
  }
  artifacts.down = vector::make_bsgs_diagonal_cache(
      weights.W_down, model_params.head_size);
  return artifacts;
}

PositionLayerArtifacts prepare_position_layer_artifacts(
    const TransformerLayerWeights &weights,
    const ModelParams &model_params,
    std::size_t position) {
  if (model_params.head_size == 0 ||
      model_params.hidden_size % model_params.head_size != 0) {
    throw std::invalid_argument(
        "model dimensions do not define integral Q/K/V ciphertext counts");
  }
  const std::size_t hidden =
      model_params.hidden_size / model_params.head_size;
  std::size_t doubled_kv_outputs = 0;
  std::size_t qkv_outputs = 0;
  if (!checked_multiply(2, model_params.num_kv_heads,
                        doubled_kv_outputs) ||
      !checked_add(model_params.num_heads, doubled_kv_outputs,
                   qkv_outputs)) {
    throw std::overflow_error("combined Q/K/V output count is too large");
  }
  const auto qkv_layout = vector::select_bsgs_layout(
      hidden, qkv_outputs, model_params.head_size);
  const auto fused = decode_preprocessing::fuse_rmsnorm_and_rope_qk(
      weights.W_q, weights.W_k, weights.input_norm, model_params, position,
      1.0 / std::sqrt(static_cast<double>(model_params.head_size)));
  return {
      vector::make_bsgs_diagonal_cache(fused.query,
                                       model_params.head_size,
                                       qkv_layout),
      vector::make_bsgs_diagonal_cache(fused.key,
                                       model_params.head_size,
                                       qkv_layout),
  };
}

const std::vector<benchmark::DecodeStage> &
single_layer_stage_topology() noexcept {
  static const std::vector<benchmark::DecodeStage> stages{
      benchmark::DecodeStage::input_rms_statistic,
      benchmark::DecodeStage::input_rms_inverse_bootstrap,
      benchmark::DecodeStage::input_rms_apply,
      benchmark::DecodeStage::qkv_projection,
      benchmark::DecodeStage::q_unpack,
      benchmark::DecodeStage::value_aggregation,
      benchmark::DecodeStage::output_projection,
      benchmark::DecodeStage::attention_update_level_drop,
      benchmark::DecodeStage::attention_update_bootstrap,
      benchmark::DecodeStage::attention_residual_add,
      benchmark::DecodeStage::post_rms_statistic,
      benchmark::DecodeStage::post_rms_inverse_bootstrap,
      benchmark::DecodeStage::post_rms_apply,
      benchmark::DecodeStage::ffn_entry_level_drop,
      benchmark::DecodeStage::gate_up_projection,
      benchmark::DecodeStage::silu,
      benchmark::DecodeStage::up_alignment_level_drop,
      benchmark::DecodeStage::gate_up_product,
      benchmark::DecodeStage::down_projection,
      benchmark::DecodeStage::ffn_update_bootstrap,
      benchmark::DecodeStage::ffn_residual_add,
  };
  return stages;
}

std::vector<std::string> validate_single_layer_artifacts(
    const ModelParams &params,
    std::size_t slot_count,
    const StaticLayerArtifacts &static_artifacts,
    const PositionLayerArtifacts &position_artifacts) {
  std::vector<std::string> errors;
  if (params.bsz == 0 || slot_count == 0 || slot_count % params.bsz != 0) {
    errors.emplace_back("slot_count must be divisible by positive bsz");
    return errors;
  }
  const std::size_t packed_features = slot_count / params.bsz;
  if (packed_features != kBsgsBlockSize ||
      params.head_size != kBsgsBlockSize) {
    errors.emplace_back(
        "single-layer GPU BSGS requires 128 packed features/head size");
  }
  if (params.hidden_size == 0 || params.intermediate_size == 0 ||
      params.hidden_size % kBsgsBlockSize != 0 ||
      params.intermediate_size % kBsgsBlockSize != 0) {
    errors.emplace_back(
        "hidden and intermediate sizes must be positive multiples of 128");
  }
  std::size_t query_features = 0;
  if (params.num_heads == 0 || params.num_kv_heads == 0 ||
      !checked_multiply(params.num_heads, params.head_size,
                        query_features) ||
      params.hidden_size != query_features ||
      params.num_heads % params.num_kv_heads != 0) {
    errors.emplace_back("invalid grouped-query attention dimensions");
  }
  if (params.pre_fill_sequence_length == 0 ||
      params.pre_fill_sequence_length > params.head_size) {
    errors.emplace_back(
        "prefix sequence length must be in [1, head_size]");
  }
  if (!errors.empty()) {
    return errors;
  }

  const std::size_t hidden = params.hidden_size / kBsgsBlockSize;
  const std::size_t intermediate =
      params.intermediate_size / kBsgsBlockSize;
  std::size_t doubled_kv_outputs = 0;
  std::size_t qkv_outputs = 0;
  std::size_t gate_up_outputs = 0;
  if (!checked_multiply(2, params.num_kv_heads, doubled_kv_outputs) ||
      !checked_add(params.num_heads, doubled_kv_outputs, qkv_outputs) ||
      !checked_multiply(2, intermediate, gate_up_outputs)) {
    errors.emplace_back("combined projection output count is too large");
    return errors;
  }
  const auto qkv_layout = vector::select_bsgs_layout(
      hidden, qkv_outputs, kBsgsBlockSize);
  const auto output_layout = vector::select_bsgs_layout(
      params.num_heads, hidden, kBsgsBlockSize);
  const auto gate_up_layout = vector::select_bsgs_layout(
      hidden, gate_up_outputs, kBsgsBlockSize);
  const auto down_layout = vector::select_bsgs_layout(
      intermediate, hidden, kBsgsBlockSize);
  validate_cache(position_artifacts.query, hidden, params.num_heads,
                 qkv_layout,
                 "query cache", errors);
  validate_cache(position_artifacts.key, hidden, params.num_kv_heads,
                 qkv_layout,
                 "key cache", errors);
  validate_cache(static_artifacts.value, hidden, params.num_kv_heads,
                 qkv_layout,
                 "value cache", errors);
  validate_cache(static_artifacts.output, params.num_heads, hidden,
                 output_layout,
                 "output cache", errors);
  validate_cache(static_artifacts.gate, hidden, intermediate,
                 gate_up_layout,
                 "gate cache", errors);
  validate_cache(static_artifacts.up, hidden, intermediate,
                 gate_up_layout,
                 "up cache", errors);
  validate_cache(static_artifacts.down, intermediate, hidden,
                 down_layout,
                 "down cache", errors);
  return errors;
}

std::vector<double> make_cache_score_bias(
    const ModelParams &params, std::size_t slot_count,
    std::size_t packed_vector_tokens) {
  if (params.bsz == 0 || slot_count % params.bsz != 0 ||
      params.pre_fill_sequence_length > slot_count / params.bsz ||
      packed_vector_tokens == 0) {
    throw std::invalid_argument(
        "cache bias received an incompatible prefix/batch/slot layout");
  }
  const double total_tokens = static_cast<double>(
      params.pre_fill_sequence_length + packed_vector_tokens);
  if (!std::isfinite(total_tokens) || total_tokens <= 0.0) {
    throw std::overflow_error("attention token count is not representable");
  }
  std::vector<double> bias(slot_count, -128.0);
  const double valid_bias = -std::log(total_tokens);
  for (std::size_t sequence = 0;
       sequence < params.pre_fill_sequence_length; ++sequence) {
    std::fill_n(
        bias.begin() + static_cast<std::ptrdiff_t>(sequence * params.bsz),
        params.bsz, valid_bias);
  }
  return bias;
}

std::vector<double> make_vector_score_bias(
    const ModelParams &params, std::size_t slot_count,
    std::size_t packed_vector_tokens) {
  if (slot_count == 0 || packed_vector_tokens == 0) {
    throw std::invalid_argument(
        "vector bias requires positive slot and token counts");
  }
  const double total_tokens = static_cast<double>(
      params.pre_fill_sequence_length + packed_vector_tokens);
  if (!std::isfinite(total_tokens) || total_tokens <= 0.0) {
    throw std::overflow_error("attention token count is not representable");
  }
  return std::vector<double>(slot_count, -std::log(total_tokens));
}

PackedKvTailToken &SingleLayerResult::current_kv() {
  if (current_kv_index >= state.tail.size()) {
    throw std::logic_error("current KV index is outside the decode tail");
  }
  return state.tail[current_kv_index];
}

const PackedKvTailToken &SingleLayerResult::current_kv() const {
  if (current_kv_index >= state.tail.size()) {
    throw std::logic_error("current KV index is outside the decode tail");
  }
  return state.tail[current_kv_index];
}

SingleLayerResult single_layer_forward(
    SingleLayerState state, const PrefixKvBundle &prefix,
    const StaticLayerArtifacts &static_artifacts,
    const PositionLayerArtifacts &position_artifacts,
    he::gpu::Runtime &runtime, BootstrapExecutor &bootstrap_executor,
    const ModelParams &params, std::size_t position,
    const SingleLayerExecutionConfig &config) {
  const auto artifact_errors = validate_single_layer_artifacts(
      params, runtime.slot_count(), static_artifacts, position_artifacts);
  if (!artifact_errors.empty()) {
    throw std::invalid_argument(join_errors(artifact_errors));
  }
  if (config.requested_bootstrap_workers != 1 &&
      config.requested_bootstrap_workers != 2 &&
      config.requested_bootstrap_workers != 4) {
    throw std::invalid_argument(
        "requested bootstrap workers must be 1, 2, or 4");
  }
  const auto &numerical_scaling = config.numerical_scaling;
  if (!std::isfinite(numerical_scaling.input_rms_statistic_alpha) ||
      numerical_scaling.input_rms_statistic_alpha <= 0.0 ||
      !std::isfinite(numerical_scaling.post_rms_statistic_alpha) ||
      numerical_scaling.post_rms_statistic_alpha <= 0.0) {
    throw std::invalid_argument(
        "RMS statistic calibration alphas must be finite and positive");
  }
  if (!numerical_scaling.attention_exponential_root_scales.empty() &&
      numerical_scaling.attention_exponential_root_scales.size() !=
          params.num_heads) {
    throw std::invalid_argument(
        "attention exponential calibration must contain one root per head");
  }
  for (const double root :
       numerical_scaling.attention_exponential_root_scales) {
    if (!std::isfinite(root) || root <= 0.0) {
      throw std::invalid_argument(
          "attention exponential roots must be finite and positive");
    }
  }
  if (numerical_scaling.normalized_silu_20_coefficients.has_value()) {
    if (!numerical_scaling.normalized_silu_20) {
      throw std::invalid_argument(
          "custom normalized SiLU coefficients require normalized SiLU20");
    }
    for (const double coefficient :
         *numerical_scaling.normalized_silu_20_coefficients) {
      if (!std::isfinite(coefficient)) {
        throw std::invalid_argument(
            "normalized SiLU coefficients must be finite");
      }
    }
  }
  validate_runtime_contract(runtime, bootstrap_executor, params);

  const std::size_t hidden_count = hidden_ciphertext_count(params);
  const std::size_t intermediate_count =
      intermediate_ciphertext_count(params);
  require_ciphertexts(state.hidden, hidden_count,
                      he::gpu::LogicalLevel{20}, runtime,
                      "single-layer hidden input");
  require_tail(state.tail, runtime, params);
  require_prefix(prefix, runtime, params);
  if (position != params.pre_fill_sequence_length + state.tail.size()) {
    throw std::invalid_argument(
        "decode position must immediately follow the contiguous KV tail");
  }
  if (!scales_close(state.hidden.front().scale(),
                    bootstrap_executor.profile().final_scale)) {
    throw std::invalid_argument(
        "hidden scale must match the classic bootstrap output scale");
  }

  DecodeComputeTiming compute_timing;
  auto span_start = start_local_span(runtime);
  auto inverse_rms = nonlinear::compute_packed_inverse_rms(
      state.hidden, runtime, params, he::gpu::LogicalLevel{17},
      numerical_scaling.input_rms_statistic_alpha);
  record_local_span(compute_timing,
                    benchmark::DecodeStage::input_rms_statistic,
                    span_start,
                    benchmark::DecodeStage::input_rms_statistic);
  require_ciphertext(inverse_rms, he::gpu::LogicalLevel{0}, runtime,
                     "input RMS inverse");
  notify(config, benchmark::DecodeStage::input_rms_statistic, position,
         {make_view("inverse_rms", inverse_rms)});

  inverse_rms = refresh_scalar(
      std::move(inverse_rms), bootstrap_executor, compute_timing,
      benchmark::DecodeStage::input_rms_inverse_bootstrap);
  require_ciphertext(inverse_rms, he::gpu::LogicalLevel{20}, runtime,
                     "input RMS bootstrap");
  notify(config, benchmark::DecodeStage::input_rms_inverse_bootstrap,
         position, {make_view("inverse_rms", inverse_rms)});

  span_start = start_local_span(runtime);
  auto normalized = nonlinear::apply_packed_inverse_rms(
      state.hidden, inverse_rms, runtime, params);
  record_local_span(compute_timing,
                    benchmark::DecodeStage::input_rms_apply, span_start,
                    benchmark::DecodeStage::input_rms_apply);
  inverse_rms = PhantomCiphertext{};
  require_ciphertexts(normalized, hidden_count,
                      he::gpu::LogicalLevel{19}, runtime,
                      "input RMS apply");
  notify(config, benchmark::DecodeStage::input_rms_apply, position,
         {make_view("normalized_hidden", normalized)});

  vector::QkvProjectionResult qkv;
  if (config.projection_executor != nullptr) {
    const BsgsCacheList caches{
        &position_artifacts.query, &position_artifacts.key,
        &static_artifacts.value};
    auto remote = config.projection_executor->project_bsgs(
        normalized, caches, params);
    record_projection_span(compute_timing,
                           benchmark::DecodeStage::qkv_projection,
                           remote.timing);
    auto groups = split_projection_outputs(
        std::move(remote.ciphertexts), caches, "Q/K/V projection");
    qkv.query = std::move(groups[0]);
    qkv.key = std::move(groups[1]);
    qkv.value = std::move(groups[2]);
  } else {
    span_start = start_local_span(runtime);
    qkv = vector::VecPlainMatrixMult_qkv_diag_bsgs(
        normalized, position_artifacts.query, position_artifacts.key,
        static_artifacts.value, runtime, params);
    record_local_span(compute_timing,
                      benchmark::DecodeStage::qkv_projection, span_start,
                      benchmark::DecodeStage::qkv_projection);
  }
  normalized.clear();
  auto query = std::move(qkv.query);
  auto current_key = std::move(qkv.key);
  auto current_value = std::move(qkv.value);
  require_ciphertexts(query, params.num_heads, he::gpu::LogicalLevel{18},
                      runtime, "query projection");
  require_ciphertexts(current_key, params.num_kv_heads,
                      he::gpu::LogicalLevel{18}, runtime,
                      "key projection");
  require_ciphertexts(current_value, params.num_kv_heads,
                      he::gpu::LogicalLevel{18}, runtime,
                      "value projection");
  notify(config, benchmark::DecodeStage::qkv_projection, position,
         {make_view("query", query), make_view("key", current_key),
          make_view("value", current_value)});

  const std::size_t packed_vector_tokens = state.tail.size() + 1;
  const auto cache_bias = make_cache_score_bias(
      params, runtime.slot_count(), packed_vector_tokens);
  const auto vector_bias = make_vector_score_bias(
      params, runtime.slot_count(), packed_vector_tokens);
  const std::size_t query_heads_per_kv =
      params.num_heads / params.num_kv_heads;
  std::vector<PhantomCiphertext> attention_heads(params.num_heads);
  span_start = start_local_span(runtime);

  DecodeAttentionBreakdownTiming attention_breakdown;
  attention_breakdown.query_heads = params.num_heads;
  attention_breakdown.historical_tail_tokens = state.tail.size();
  attention::DecodeAttentionBranchTiming packed_vector_branch_timing;
  attention::DecodeAttentionBranchTiming prefix_cache_branch_timing;
  for (std::size_t head = 0; head < params.num_heads; ++head) {
    const std::size_t kv_head = head / query_heads_per_kv;
    const double exponential_root_scale =
        numerical_scaling.attention_exponential_root_scales.empty()
            ? 1.0
            : numerical_scaling.attention_exponential_root_scales[head];
    auto phase_start = Clock::now();
    auto expanded = attention::expand_query_head(query[head], runtime, params);
    require_ciphertexts(expanded, params.head_size,
                        he::gpu::LogicalLevel{17}, runtime,
                        "streamed expanded query head");
    attention_breakdown.q_packed_unfold_wall_seconds +=
        std::chrono::duration<double>(Clock::now() - phase_start).count();

    std::vector<attention::DecodeAttentionBranch> branches;
    branches.reserve(state.tail.size() + 2);
    phase_start = Clock::now();
    for (const auto &historical : state.tail) {
      branches.push_back(attention::vector_branch(
          query[head], historical.key[kv_head],
          historical.value[kv_head], runtime, params, vector_bias,
          &packed_vector_branch_timing, exponential_root_scale));
    }
    branches.push_back(attention::vector_branch(
        query[head], current_key[kv_head], current_value[kv_head], runtime,
        params, vector_bias, &packed_vector_branch_timing,
        exponential_root_scale));
    attention_breakdown.packed_vector_branches_wall_seconds +=
        std::chrono::duration<double>(Clock::now() - phase_start).count();

    phase_start = Clock::now();
    branches.push_back(attention::cache_branch(
        expanded, prefix.key[kv_head], prefix.value[kv_head], runtime,
        params, cache_bias, &prefix_cache_branch_timing,
        exponential_root_scale));
    attention_breakdown.prefix_cache_branch_wall_seconds +=
        std::chrono::duration<double>(Clock::now() - phase_start).count();
    expanded.clear();

    phase_start = Clock::now();
    attention_heads[head] = attention::merge_normalize(
        std::move(branches), runtime, params);
    require_ciphertext(attention_heads[head], he::gpu::LogicalLevel{2},
                       runtime, "attention head output");
    attention_breakdown.branch_merge_normalization_wall_seconds +=
        std::chrono::duration<double>(Clock::now() - phase_start).count();
  }
  record_local_span(compute_timing, benchmark::DecodeStage::q_unpack,
                    span_start,
                    benchmark::DecodeStage::value_aggregation);
  auto &attention_span = compute_timing.spans.back();
  auto finalize_branch_breakdown = [](
      double parent_wall,
      const attention::DecodeAttentionBranchTiming &measured,
      std::string_view name) {
    DecodeAttentionBranchBreakdownTiming breakdown;
    breakdown.score_and_exponential_wall_seconds =
        measured.score_and_exponential_wall_seconds;
    breakdown.value_wall_seconds = measured.value_wall_seconds;
    const double explicit_wall = breakdown.explicit_phase_wall_seconds();
    if (!std::isfinite(explicit_wall) || explicit_wall < 0.0 ||
        explicit_wall > parent_wall + 1.0e-6) {
      throw std::logic_error(
          std::string(name) +
          " internal subphases exceed their branch parent wall");
    }
    breakdown.unattributed_overhead_wall_seconds =
        std::max(0.0, parent_wall - explicit_wall);
    return breakdown;
  };
  attention_breakdown.packed_vector_branch_breakdown =
      finalize_branch_breakdown(
          attention_breakdown.packed_vector_branches_wall_seconds,
          packed_vector_branch_timing, "packed vector branches");
  attention_breakdown.prefix_cache_branch_breakdown =
      finalize_branch_breakdown(
          attention_breakdown.prefix_cache_branch_wall_seconds,
          prefix_cache_branch_timing, "prefix cache branch");
  const double explicit_attention_wall =
      attention_breakdown.explicit_phase_wall_seconds();
  if (explicit_attention_wall >
      attention_span.compute_only_wall_seconds + 1.0e-6) {
    throw std::logic_error(
        "streamed attention subphases exceed their fused parent wall");
  }
  attention_breakdown.unattributed_overhead_wall_seconds = std::max(
      0.0,
      attention_span.compute_only_wall_seconds - explicit_attention_wall);
  attention_span.attention_breakdown = attention_breakdown;
  notify(config, benchmark::DecodeStage::q_unpack, position);
  notify(config, benchmark::DecodeStage::value_aggregation, position,
         {make_view("attention_heads", attention_heads)});

  const std::size_t current_kv_index = state.tail.size();
  state.tail.reserve(current_kv_index + 1);
  state.tail.push_back(PackedKvTailToken{
      position, std::move(current_key), std::move(current_value)});
  query.clear();

  std::vector<PhantomCiphertext> attention_update;
  if (config.projection_executor != nullptr) {
    const BsgsCacheList caches{&static_artifacts.output};
    auto remote = config.projection_executor->project_bsgs(
        attention_heads, caches, params);
    record_projection_span(compute_timing,
                           benchmark::DecodeStage::output_projection,
                           remote.timing);
    auto groups = split_projection_outputs(
        std::move(remote.ciphertexts), caches, "attention output projection");
    attention_update = std::move(groups.front());
  } else {
    span_start = start_local_span(runtime);
    attention_update = vector::VecPlainMatrixMult_diag_bsgs(
        attention_heads, static_artifacts.output, runtime, params);
    record_local_span(compute_timing,
                      benchmark::DecodeStage::output_projection, span_start,
                      benchmark::DecodeStage::output_projection);
  }
  attention_heads.clear();
  require_ciphertexts(attention_update, hidden_count,
                      he::gpu::LogicalLevel{1}, runtime,
                      "attention output projection");
  notify(config, benchmark::DecodeStage::output_projection, position,
         {make_view("attention_update", attention_update)});

  span_start = start_local_span(runtime);
  ciphertext_vector::mod_switch_to_chain(
      attention_update, he::gpu::LogicalLevel{0}, runtime);
  record_local_span(
      compute_timing,
      benchmark::DecodeStage::attention_update_level_drop, span_start,
      benchmark::DecodeStage::attention_update_level_drop);
  require_ciphertexts(attention_update, hidden_count,
                      he::gpu::LogicalLevel{0}, runtime,
                      "attention bootstrap input");
  notify(config, benchmark::DecodeStage::attention_update_level_drop,
         position, {make_view("attention_update", attention_update)});

  auto refreshed_attention = refresh_vector(
      std::move(attention_update), bootstrap_executor, config,
      compute_timing,
      benchmark::DecodeStage::attention_update_bootstrap);
  require_ciphertexts(refreshed_attention, hidden_count,
                      he::gpu::LogicalLevel{20}, runtime,
                      "attention update bootstrap");
  notify(config, benchmark::DecodeStage::attention_update_bootstrap,
         position,
         {make_view("attention_update", refreshed_attention)});

  span_start = start_local_span(runtime);
  ciphertext_vector::add_inplace(refreshed_attention, state.hidden, runtime);
  record_local_span(
      compute_timing, benchmark::DecodeStage::attention_residual_add,
      span_start, benchmark::DecodeStage::attention_residual_add);
  auto attention_residual = std::move(refreshed_attention);
  require_ciphertexts(attention_residual, hidden_count,
                      he::gpu::LogicalLevel{20}, runtime,
                      "attention residual");
  notify(config, benchmark::DecodeStage::attention_residual_add, position,
         {make_view("attention_residual", attention_residual)});
  state.hidden.clear();

  span_start = start_local_span(runtime);
  auto post_inverse_rms = nonlinear::compute_packed_inverse_rms(
      attention_residual, runtime, params, he::gpu::LogicalLevel{17},
      numerical_scaling.post_rms_statistic_alpha);
  record_local_span(compute_timing,
                    benchmark::DecodeStage::post_rms_statistic,
                    span_start,
                    benchmark::DecodeStage::post_rms_statistic);
  require_ciphertext(post_inverse_rms, he::gpu::LogicalLevel{0}, runtime,
                     "post-attention RMS inverse");
  notify(config, benchmark::DecodeStage::post_rms_statistic, position,
         {make_view("inverse_rms", post_inverse_rms)});

  post_inverse_rms = refresh_scalar(
      std::move(post_inverse_rms), bootstrap_executor, compute_timing,
      benchmark::DecodeStage::post_rms_inverse_bootstrap);
  require_ciphertext(post_inverse_rms, he::gpu::LogicalLevel{20}, runtime,
                     "post-attention RMS bootstrap");
  notify(config, benchmark::DecodeStage::post_rms_inverse_bootstrap,
         position, {make_view("inverse_rms", post_inverse_rms)});

  span_start = start_local_span(runtime);
  auto ffn_input = nonlinear::apply_packed_inverse_rms(
      attention_residual, post_inverse_rms, runtime, params);
  record_local_span(compute_timing,
                    benchmark::DecodeStage::post_rms_apply, span_start,
                    benchmark::DecodeStage::post_rms_apply);
  post_inverse_rms = PhantomCiphertext{};
  require_ciphertexts(ffn_input, hidden_count, he::gpu::LogicalLevel{19},
                      runtime, "post-attention RMS apply");
  notify(config, benchmark::DecodeStage::post_rms_apply, position,
         {make_view("ffn_input", ffn_input)});

  span_start = start_local_span(runtime);
  ciphertext_vector::mod_switch_to_chain(
      ffn_input, he::gpu::LogicalLevel{9}, runtime);
  record_local_span(compute_timing,
                    benchmark::DecodeStage::ffn_entry_level_drop,
                    span_start,
                    benchmark::DecodeStage::ffn_entry_level_drop);
  require_ciphertexts(ffn_input, hidden_count, he::gpu::LogicalLevel{9},
                      runtime, "FFN entry level drop");
  notify(config, benchmark::DecodeStage::ffn_entry_level_drop, position,
         {make_view("ffn_input", ffn_input)});

  vector::PairProjectionResult gate_up;
  if (config.projection_executor != nullptr) {
    const BsgsCacheList caches{
        &static_artifacts.gate, &static_artifacts.up};
    auto remote = config.projection_executor->project_bsgs(
        ffn_input, caches, params);
    record_projection_span(compute_timing,
                           benchmark::DecodeStage::gate_up_projection,
                           remote.timing);
    auto groups = split_projection_outputs(
        std::move(remote.ciphertexts), caches, "gate/up projection");
    gate_up.first = std::move(groups[0]);
    gate_up.second = std::move(groups[1]);
  } else {
    span_start = start_local_span(runtime);
    gate_up = vector::VecPlainMatrixMult_pair_diag_bsgs(
        ffn_input, static_artifacts.gate, static_artifacts.up, runtime,
        params);
    record_local_span(compute_timing,
                      benchmark::DecodeStage::gate_up_projection,
                      span_start,
                      benchmark::DecodeStage::gate_up_projection);
  }
  ffn_input.clear();
  auto gate = std::move(gate_up.first);
  auto up = std::move(gate_up.second);
  require_ciphertexts(gate, intermediate_count, he::gpu::LogicalLevel{8},
                      runtime, "gate projection");
  require_ciphertexts(up, intermediate_count, he::gpu::LogicalLevel{8},
                      runtime, "up projection");
  notify(config, benchmark::DecodeStage::gate_up_projection, position,
         {make_view("gate", gate), make_view("up", up)});

  span_start = start_local_span(runtime);
  std::vector<PhantomCiphertext> activated_gate;
  if (numerical_scaling.normalized_silu_20) {
    activated_gate =
        numerical_scaling.normalized_silu_20_coefficients.has_value()
            ? nonlinear::silu_normalized_20(
                  gate, runtime, params,
                  *numerical_scaling.normalized_silu_20_coefficients)
            : nonlinear::silu_normalized_20(gate, runtime, params);
  } else {
    activated_gate = nonlinear::silu(gate, runtime, params);
  }
  record_local_span(compute_timing, benchmark::DecodeStage::silu,
                    span_start, benchmark::DecodeStage::silu);
  gate.clear();
  require_ciphertexts(activated_gate, intermediate_count,
                      he::gpu::LogicalLevel{2}, runtime, "SiLU");
  notify(config, benchmark::DecodeStage::silu, position,
         {make_view("activated_gate", activated_gate)});

  span_start = start_local_span(runtime);
  ciphertext_vector::mod_switch_to_chain(
      up, he::gpu::LogicalLevel{2}, runtime);
  record_local_span(
      compute_timing,
      benchmark::DecodeStage::up_alignment_level_drop, span_start,
      benchmark::DecodeStage::up_alignment_level_drop);
  require_ciphertexts(up, intermediate_count, he::gpu::LogicalLevel{2},
                      runtime, "up alignment");
  notify(config, benchmark::DecodeStage::up_alignment_level_drop, position,
         {make_view("up", up)});

  span_start = start_local_span(runtime);
  auto swiglu = ciphertext_vector::multiply_relinearize_rescale(
      activated_gate, up, runtime,
      bootstrap_executor.profile().final_scale);
  record_local_span(compute_timing,
                    benchmark::DecodeStage::gate_up_product, span_start,
                    benchmark::DecodeStage::gate_up_product);
  up.clear();
  activated_gate.clear();
  require_ciphertexts(swiglu, intermediate_count,
                      he::gpu::LogicalLevel{1}, runtime, "SwiGLU product");
  notify(config, benchmark::DecodeStage::gate_up_product, position,
         {make_view("swiglu", swiglu)});

  std::vector<PhantomCiphertext> ffn_update;
  if (config.projection_executor != nullptr) {
    const BsgsCacheList caches{&static_artifacts.down};
    auto remote = config.projection_executor->project_bsgs(
        swiglu, caches, params);
    record_projection_span(compute_timing,
                           benchmark::DecodeStage::down_projection,
                           remote.timing);
    auto groups = split_projection_outputs(
        std::move(remote.ciphertexts), caches, "down projection");
    ffn_update = std::move(groups.front());
  } else {
    span_start = start_local_span(runtime);
    ffn_update = vector::VecPlainMatrixMult_diag_bsgs(
        swiglu, static_artifacts.down, runtime, params);
    record_local_span(compute_timing,
                      benchmark::DecodeStage::down_projection, span_start,
                      benchmark::DecodeStage::down_projection);
  }
  swiglu.clear();
  require_ciphertexts(ffn_update, hidden_count, he::gpu::LogicalLevel{0},
                      runtime, "FFN down projection");
  notify(config, benchmark::DecodeStage::down_projection, position,
         {make_view("ffn_update", ffn_update)});

  auto refreshed_ffn = refresh_vector(
      std::move(ffn_update), bootstrap_executor, config, compute_timing,
      benchmark::DecodeStage::ffn_update_bootstrap);
  require_ciphertexts(refreshed_ffn, hidden_count,
                      he::gpu::LogicalLevel{20}, runtime,
                      "FFN update bootstrap");
  notify(config, benchmark::DecodeStage::ffn_update_bootstrap, position,
         {make_view("ffn_update", refreshed_ffn)});

  span_start = start_local_span(runtime);
  ciphertext_vector::add_inplace(refreshed_ffn, attention_residual, runtime);
  record_local_span(compute_timing,
                    benchmark::DecodeStage::ffn_residual_add, span_start,
                    benchmark::DecodeStage::ffn_residual_add);
  attention_residual.clear();
  require_ciphertexts(refreshed_ffn, hidden_count,
                      he::gpu::LogicalLevel{20}, runtime,
                      "single-layer hidden output");
  notify(config, benchmark::DecodeStage::ffn_residual_add, position,
         {make_view("hidden", refreshed_ffn)});

  state.hidden = std::move(refreshed_ffn);
  return SingleLayerResult{
      std::move(state), current_kv_index, std::move(compute_timing)};
}

SingleLayerResult single_layer_forward(
    SingleLayerState state, const PrefixKvBundle &prefix,
    const StaticLayerArtifacts &static_artifacts,
    const PositionLayerArtifacts &position_artifacts,
    he::gpu::Runtime &runtime, he::Bootstrapper &bootstrapper,
    const ModelParams &params, std::size_t position,
    const SingleLayerExecutionConfig &config) {
  LocalBootstrapExecutor executor(bootstrapper);
  return single_layer_forward(
      std::move(state), prefix, static_artifacts, position_artifacts,
      runtime, executor, params, position, config);
}

Decode1x6Topology make_decode_topology(
    const ModelParams &params, std::size_t slot_count,
    std::size_t decode_steps,
    std::size_t initial_tail_tokens) {
  if (decode_steps == 0) {
    throw std::invalid_argument("decode topology requires at least one step");
  }
  if (params.bsz == 0 || slot_count % params.bsz != 0 ||
      slot_count / params.bsz != params.head_size ||
      params.hidden_size != params.num_heads * params.head_size ||
      params.num_kv_heads == 0 ||
      params.num_heads % params.num_kv_heads != 0) {
    throw std::invalid_argument(
        "decode topology received an incompatible packing/GQA model");
  }
  const std::size_t hidden_count = hidden_ciphertext_count(params);
  Decode1x6Topology result;
  result.layer_stages = single_layer_stage_topology();
  result.steps.reserve(decode_steps);
  for (std::size_t step = 0; step < decode_steps; ++step) {
    const std::size_t historical = initial_tail_tokens + step;
    result.steps.push_back(DecodeStepTopology{
        step,
        params.pre_fill_sequence_length + historical,
        historical,
        historical + 2,
        4,
        2 + 2 * hidden_count,
    });
  }
  return result;
}

Decode1x6Topology make_decode_1x6_topology(
    const ModelParams &params, std::size_t slot_count,
    std::size_t initial_tail_tokens) {
  return make_decode_topology(params, slot_count, kDecode1x6Steps,
                              initial_tail_tokens);
}

DecodeStepResources acquire_decode_step_resources(
    const DecodeStepTopology &step,
    const PositionArtifactsProvider &position_artifacts_provider,
    const PrefixKvProvider &prefix_provider,
    const DecodeResourceGate &resource_gate) {
  if (!position_artifacts_provider || !prefix_provider || !resource_gate) {
    throw std::invalid_argument(
        "decode step requires artifact, prefix, and resource-gate providers");
  }
  if (!resource_gate(step)) {
    throw std::runtime_error(
        "caller resource gate denied decode step " +
        std::to_string(step.step));
  }

  const auto prepare_start = Clock::now();
  DecodeStepResources resources;
  resources.position_artifacts =
      position_artifacts_provider(step.step, step.position);
  resources.prefix = prefix_provider(step.step, step.position);
  if (!resources.prefix) {
    throw std::invalid_argument("prefix provider returned a null handle");
  }
  resources.resource_prepare_wall_seconds =
      std::chrono::duration<double>(Clock::now() - prepare_start).count();
  return resources;
}

Decode1x6Result run_decode_steps(
    SingleLayerState state, const StaticLayerArtifacts &static_artifacts,
    he::gpu::Runtime &runtime, BootstrapExecutor &bootstrap_executor,
    const ModelParams &params,
    std::size_t decode_steps,
    PositionArtifactsProvider position_artifacts_provider,
    PrefixKvProvider prefix_provider, DecodeResourceGate resource_gate,
    const SingleLayerExecutionConfig &config) {
  if (!position_artifacts_provider || !prefix_provider || !resource_gate) {
    throw std::invalid_argument(
        "decode execution requires artifact, prefix, and resource-gate "
        "providers");
  }
  const auto topology = make_decode_topology(
      params, runtime.slot_count(), decode_steps, state.tail.size());
  Decode1x6Result result;
  result.tail_sizes_after_step.reserve(decode_steps);
  result.timing.steps.reserve(decode_steps);
  const auto request_start = Clock::now();

  for (const auto &step : topology.steps) {
    const auto step_start = Clock::now();
    auto resources = acquire_decode_step_resources(
        step, position_artifacts_provider, prefix_provider, resource_gate);
    auto layer = single_layer_forward(
        std::move(state), *resources.prefix, static_artifacts,
        resources.position_artifacts, runtime, bootstrap_executor, params,
        step.position, config);
    state = std::move(layer.state);
    if (state.tail.size() != step.historical_tail_tokens + 1) {
      throw std::logic_error(
          "single-layer execution did not append exactly one KV token");
    }
    result.tail_sizes_after_step.push_back(state.tail.size());

    Decode1x6Result::StepTiming step_timing;
    step_timing.step = step.step;
    step_timing.position = step.position;
    step_timing.resource_prepare_wall_seconds =
        resources.resource_prepare_wall_seconds;
    step_timing.request_wall_seconds =
        std::chrono::duration<double>(Clock::now() - step_start).count();
    step_timing.compute = std::move(layer.timing);

    result.timing.compute_only_wall_seconds +=
        step_timing.compute.compute_only_wall_seconds;
    result.timing.resource_prepare_wall_seconds +=
        step_timing.resource_prepare_wall_seconds;
    result.timing.transfer_bytes += step_timing.compute.transfer_bytes;
    result.timing.transfer_wall_seconds +=
        step_timing.compute.transfer_wall_seconds;
    result.timing.producer_wait_seconds +=
        step_timing.compute.producer_wait_seconds;
    result.timing.bootstrap_calls += step_timing.compute.bootstrap_calls;
    result.timing.encoding_calls += step_timing.compute.encoding_calls;
    result.timing.encoding_wall_seconds +=
        step_timing.compute.encoding_wall_seconds;
    result.timing.compute_excluding_encoding_wall_seconds +=
        step_timing.compute.compute_excluding_encoding_wall_seconds;
    result.timing.plaintext_cache_hits +=
        step_timing.compute.plaintext_cache_hits;
    result.timing.plaintext_cache_misses +=
        step_timing.compute.plaintext_cache_misses;
    result.timing.steps.push_back(std::move(step_timing));
  }
  result.timing.request_wall_seconds =
      std::chrono::duration<double>(Clock::now() - request_start).count();
  result.state = std::move(state);
  return result;
}

Decode1x6Result run_decode_1x6(
    SingleLayerState state, const StaticLayerArtifacts &static_artifacts,
    he::gpu::Runtime &runtime, BootstrapExecutor &bootstrap_executor,
    const ModelParams &params,
    PositionArtifactsProvider position_artifacts_provider,
    PrefixKvProvider prefix_provider, DecodeResourceGate resource_gate,
    const SingleLayerExecutionConfig &config) {
  return run_decode_steps(
      std::move(state), static_artifacts, runtime, bootstrap_executor, params,
      kDecode1x6Steps, std::move(position_artifacts_provider),
      std::move(prefix_provider), std::move(resource_gate), config);
}

Decode1x6Result run_decode_steps(
    SingleLayerState state, const StaticLayerArtifacts &static_artifacts,
    he::gpu::Runtime &runtime, he::Bootstrapper &bootstrapper,
    const ModelParams &params, std::size_t decode_steps,
    PositionArtifactsProvider position_artifacts_provider,
    PrefixKvProvider prefix_provider, DecodeResourceGate resource_gate,
    const SingleLayerExecutionConfig &config) {
  LocalBootstrapExecutor executor(bootstrapper);
  return run_decode_steps(
      std::move(state), static_artifacts, runtime, executor, params,
      decode_steps, std::move(position_artifacts_provider),
      std::move(prefix_provider), std::move(resource_gate), config);
}

Decode1x6Result run_decode_1x6(
    SingleLayerState state, const StaticLayerArtifacts &static_artifacts,
    he::gpu::Runtime &runtime, he::Bootstrapper &bootstrapper,
    const ModelParams &params,
    PositionArtifactsProvider position_artifacts_provider,
    PrefixKvProvider prefix_provider, DecodeResourceGate resource_gate,
    const SingleLayerExecutionConfig &config) {
  return run_decode_steps(
      std::move(state), static_artifacts, runtime, bootstrapper, params,
      kDecode1x6Steps,
      std::move(position_artifacts_provider), std::move(prefix_provider),
      std::move(resource_gate), config);
}

} // namespace telex::layer
