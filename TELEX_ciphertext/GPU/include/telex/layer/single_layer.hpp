#pragma once

#include "he/gpu/runtime.hpp"
#include "telex/layer/decode_benchmark.hpp"
#include "telex/matrix/VecMatrixMult.hpp"
#include "telex/types.hpp"

#include <phantom.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace he {
class Bootstrapper;
}

namespace telex::layer {

class BootstrapExecutor;
class BsgsProjectionExecutor;

struct PackedKvTailToken {
  std::size_t position{};
  std::vector<PhantomCiphertext> key;
  std::vector<PhantomCiphertext> value;
};

struct PrefixKvBundle {
  std::vector<std::vector<PhantomCiphertext>> key;
  std::vector<std::vector<PhantomCiphertext>> value;
};

using PrefixKvHandle = std::shared_ptr<const PrefixKvBundle>;

struct StaticLayerArtifacts {
  vector::BsgsDiagonalCache value;
  vector::BsgsDiagonalCache output;
  vector::BsgsDiagonalCache gate;
  vector::BsgsDiagonalCache up;
  vector::BsgsDiagonalCache down;
};

struct PositionLayerArtifacts {
  vector::BsgsDiagonalCache query;
  vector::BsgsDiagonalCache key;
};

[[nodiscard]] StaticLayerArtifacts prepare_static_layer_artifacts(
    const TransformerLayerWeights &weights,
    const ModelParams &model_params);

[[nodiscard]] PositionLayerArtifacts prepare_position_layer_artifacts(
    const TransformerLayerWeights &weights,
    const ModelParams &model_params,
    std::size_t position);

[[nodiscard]] const std::vector<decode_benchmark::DecodeStage> &
single_layer_stage_topology() noexcept;

[[nodiscard]] std::vector<std::string> validate_single_layer_artifacts(
    const ModelParams &model_params,
    std::size_t slot_count,
    const StaticLayerArtifacts &static_artifacts,
    const PositionLayerArtifacts &position_artifacts);

[[nodiscard]] std::vector<double> make_cache_score_bias(
    const ModelParams &model_params,
    std::size_t slot_count,
    std::size_t packed_vector_tokens);

[[nodiscard]] std::vector<double> make_vector_score_bias(
    const ModelParams &model_params,
    std::size_t slot_count,
    std::size_t packed_vector_tokens);

struct SingleLayerState {
  std::vector<PhantomCiphertext> hidden;
  std::vector<PackedKvTailToken> tail;
};

struct DecodeAttentionBranchBreakdownTiming {
  double score_and_exponential_wall_seconds{};
  double value_wall_seconds{};
  double unattributed_overhead_wall_seconds{};

  [[nodiscard]] double explicit_phase_wall_seconds() const noexcept {
    return score_and_exponential_wall_seconds + value_wall_seconds;
  }

  [[nodiscard]] double total_wall_seconds() const noexcept {
    return explicit_phase_wall_seconds() +
           unattributed_overhead_wall_seconds;
  }
};

struct DecodeAttentionBreakdownTiming {
  std::size_t query_heads{};
  std::size_t historical_tail_tokens{};
  double q_packed_unfold_wall_seconds{};
  double packed_vector_branches_wall_seconds{};
  double prefix_cache_branch_wall_seconds{};
  double branch_merge_normalization_wall_seconds{};
  double unattributed_overhead_wall_seconds{};
  DecodeAttentionBranchBreakdownTiming packed_vector_branch_breakdown;
  DecodeAttentionBranchBreakdownTiming prefix_cache_branch_breakdown;

  [[nodiscard]] double explicit_phase_wall_seconds() const noexcept {
    return q_packed_unfold_wall_seconds +
           packed_vector_branches_wall_seconds +
           prefix_cache_branch_wall_seconds +
           branch_merge_normalization_wall_seconds;
  }

  [[nodiscard]] double total_wall_seconds() const noexcept {
    return explicit_phase_wall_seconds() +
           unattributed_overhead_wall_seconds;
  }
};

struct DecodeComputeSpanTiming {
  decode_benchmark::DecodeStage first_stage{
      decode_benchmark::DecodeStage::input_rms_statistic};
  decode_benchmark::DecodeStage last_stage{
      decode_benchmark::DecodeStage::input_rms_statistic};
  double compute_only_wall_seconds{};
  double operation_wall_seconds{};
  std::uint64_t transfer_bytes{};
  double transfer_wall_seconds{};
  double producer_wait_seconds{};
  std::size_t bootstrap_calls{};
  std::uint64_t encoding_calls{};
  double encoding_wall_seconds{};
  double compute_excluding_encoding_wall_seconds{};
  std::uint64_t plaintext_cache_hits{};
  std::uint64_t plaintext_cache_misses{};
  std::optional<DecodeAttentionBreakdownTiming> attention_breakdown;
};

struct DecodeComputeTiming {
  // With host-backed keys these spans include key transfers and stream waits.
  std::vector<DecodeComputeSpanTiming> spans;
  double compute_only_wall_seconds{};
  double operation_wall_seconds{};
  std::uint64_t transfer_bytes{};
  double transfer_wall_seconds{};
  double producer_wait_seconds{};
  std::size_t bootstrap_calls{};
  std::uint64_t encoding_calls{};
  double encoding_wall_seconds{};
  double compute_excluding_encoding_wall_seconds{};
  std::uint64_t plaintext_cache_hits{};
  std::uint64_t plaintext_cache_misses{};

  void append(DecodeComputeSpanTiming span);
  void append(DecodeComputeTiming timing);
};

struct ReadOnlyCiphertextSpan {
  const PhantomCiphertext *data{};
  std::size_t size{};

  [[nodiscard]] const PhantomCiphertext &operator[](
      std::size_t index) const;
  [[nodiscard]] const PhantomCiphertext *begin() const noexcept {
    return data;
  }
  [[nodiscard]] const PhantomCiphertext *end() const noexcept {
    return size == 0 ? data : data + size;
  }
};

struct NamedCiphertextView {
  const char *name{};
  ReadOnlyCiphertextSpan ciphertexts;
};

struct SingleLayerStageObservation {
  decode_benchmark::DecodeStage stage{
      decode_benchmark::DecodeStage::input_rms_statistic};
  std::size_t step{};
  std::size_t layer{};
  std::size_t position{};
  const NamedCiphertextView *outputs{};
  std::size_t output_count{};

  [[nodiscard]] const NamedCiphertextView *find(
      std::string_view name) const noexcept;
};

struct SingleLayerNumericalScaling {
  static constexpr std::size_t normalized_silu_coefficient_count = 16;

  double input_rms_statistic_alpha{1.0};
  double post_rms_statistic_alpha{1.0};
  std::vector<double> attention_exponential_root_scales;
  bool normalized_silu_20{};
  std::optional<std::array<double, normalized_silu_coefficient_count>>
      normalized_silu_20_coefficients;
};

struct SingleLayerExecutionConfig {
  std::size_t requested_bootstrap_workers{4};

  BsgsProjectionExecutor *projection_executor{};

  std::function<void(decode_benchmark::DecodeStage)> stage_completed;

  std::function<void(const SingleLayerStageObservation &)> stage_observer;
  std::size_t observation_step{};
  std::size_t observation_layer{};

  SingleLayerNumericalScaling numerical_scaling;
};

struct SingleLayerResult {
  SingleLayerState state;
  std::size_t current_kv_index{};
  DecodeComputeTiming timing;

  [[nodiscard]] PackedKvTailToken &current_kv();
  [[nodiscard]] const PackedKvTailToken &current_kv() const;
};

[[nodiscard]] SingleLayerResult single_layer_forward(
    SingleLayerState state,
    const PrefixKvBundle &prefix,
    const StaticLayerArtifacts &static_artifacts,
    const PositionLayerArtifacts &position_artifacts,
    he::gpu::Runtime &runtime,
    he::Bootstrapper &bootstrapper,
    const ModelParams &model_params,
    std::size_t position,
    const SingleLayerExecutionConfig &config = {});

[[nodiscard]] SingleLayerResult single_layer_forward(
    SingleLayerState state,
    const PrefixKvBundle &prefix,
    const StaticLayerArtifacts &static_artifacts,
    const PositionLayerArtifacts &position_artifacts,
    he::gpu::Runtime &runtime,
    BootstrapExecutor &bootstrap_executor,
    const ModelParams &model_params,
    std::size_t position,
    const SingleLayerExecutionConfig &config = {});

struct DecodeStepTopology {
  std::size_t step{};
  std::size_t position{};
  std::size_t historical_tail_tokens{};
  std::size_t attention_branches_per_query_head{};
  std::size_t bootstrap_barriers{4};
  std::size_t bootstrapped_ciphertexts{};
};

struct Decode1x6Topology {
  std::vector<DecodeStepTopology> steps;
  std::vector<decode_benchmark::DecodeStage> layer_stages;
};

[[nodiscard]] Decode1x6Topology make_decode_topology(
    const ModelParams &model_params,
    std::size_t slot_count,
    std::size_t decode_steps,
    std::size_t initial_tail_tokens = 0);

[[nodiscard]] Decode1x6Topology make_decode_1x6_topology(
    const ModelParams &model_params,
    std::size_t slot_count,
    std::size_t initial_tail_tokens = 0);

using DecodeResourceGate =
    std::function<bool(const DecodeStepTopology &request)>;
using PrefixKvProvider =
    std::function<PrefixKvHandle(std::size_t step, std::size_t position)>;
using PositionArtifactsProvider = std::function<PositionLayerArtifacts(
    std::size_t step, std::size_t position)>;

struct DecodeStepResources {
  PositionLayerArtifacts position_artifacts;
  PrefixKvHandle prefix;
  double resource_prepare_wall_seconds{};
};

[[nodiscard]] DecodeStepResources acquire_decode_step_resources(
    const DecodeStepTopology &step,
    const PositionArtifactsProvider &position_artifacts_provider,
    const PrefixKvProvider &prefix_provider,
    const DecodeResourceGate &resource_gate);

struct Decode1x6Result {
  SingleLayerState state;
  std::vector<std::size_t> tail_sizes_after_step;
  struct StepTiming {
    std::size_t step{};
    std::size_t position{};
    double resource_prepare_wall_seconds{};
    double request_wall_seconds{};
    DecodeComputeTiming compute;
  };
  struct Timing {
    std::vector<StepTiming> steps;
    double compute_only_wall_seconds{};
    double request_wall_seconds{};
    double resource_prepare_wall_seconds{};
    std::uint64_t transfer_bytes{};
    double transfer_wall_seconds{};
    double producer_wait_seconds{};
    std::size_t bootstrap_calls{};
    std::uint64_t encoding_calls{};
    double encoding_wall_seconds{};
    double compute_excluding_encoding_wall_seconds{};
    std::uint64_t plaintext_cache_hits{};
    std::uint64_t plaintext_cache_misses{};
  } timing;
};

[[nodiscard]] Decode1x6Result run_decode_steps(
    SingleLayerState initial_state,
    const StaticLayerArtifacts &static_artifacts,
    he::gpu::Runtime &runtime,
    BootstrapExecutor &bootstrap_executor,
    const ModelParams &model_params,
    std::size_t decode_steps,
    PositionArtifactsProvider position_artifacts_provider,
    PrefixKvProvider prefix_provider,
    DecodeResourceGate resource_gate,
    const SingleLayerExecutionConfig &config = {});

[[nodiscard]] Decode1x6Result run_decode_steps(
    SingleLayerState initial_state,
    const StaticLayerArtifacts &static_artifacts,
    he::gpu::Runtime &runtime,
    he::Bootstrapper &bootstrapper,
    const ModelParams &model_params,
    std::size_t decode_steps,
    PositionArtifactsProvider position_artifacts_provider,
    PrefixKvProvider prefix_provider,
    DecodeResourceGate resource_gate,
    const SingleLayerExecutionConfig &config = {});

[[nodiscard]] Decode1x6Result run_decode_1x6(
    SingleLayerState initial_state,
    const StaticLayerArtifacts &static_artifacts,
    he::gpu::Runtime &runtime,
    he::Bootstrapper &bootstrapper,
    const ModelParams &model_params,
    PositionArtifactsProvider position_artifacts_provider,
    PrefixKvProvider prefix_provider,
    DecodeResourceGate resource_gate,
    const SingleLayerExecutionConfig &config = {});

[[nodiscard]] Decode1x6Result run_decode_1x6(
    SingleLayerState initial_state,
    const StaticLayerArtifacts &static_artifacts,
    he::gpu::Runtime &runtime,
    BootstrapExecutor &bootstrap_executor,
    const ModelParams &model_params,
    PositionArtifactsProvider position_artifacts_provider,
    PrefixKvProvider prefix_provider,
    DecodeResourceGate resource_gate,
    const SingleLayerExecutionConfig &config = {});

} // namespace telex::layer

namespace telex {
using layer::single_layer_forward;
}
