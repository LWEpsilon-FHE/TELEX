#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace telex::layer::decode_benchmark {

struct DecodeProfile {
  std::string name;
  std::size_t poly_modulus_degree{};
  std::size_t slot_count{};
  std::size_t batch_size{};
  std::size_t cache_sequence_length{};
  std::size_t hidden_size{};
  std::size_t intermediate_size{};
  std::size_t num_heads{};
  std::size_t num_kv_heads{};
  std::size_t head_size{};
  std::size_t num_layers{};
  std::size_t bsgs_baby_steps{};
  std::size_t bsgs_giant_steps{};
  std::size_t max_threads{};

  std::size_t packed_features_per_ciphertext() const noexcept;
  std::size_t hidden_ciphertexts() const noexcept;
  std::size_t intermediate_ciphertexts() const noexcept;
  std::size_t kv_features() const noexcept;
  std::size_t kv_ciphertexts() const noexcept;
  std::size_t cache_chunks() const noexcept;
};

DecodeProfile small_profile();
DecodeProfile target_profile();
std::vector<std::string> validate(const DecodeProfile &profile);

inline constexpr int kTargetRemainingLevels = 20;
inline constexpr int kTargetBootstrapLevels = 14;
inline constexpr int kRmsStatisticsEntryChain = 17;
inline constexpr int kRmsStatisticDepth = 17;
inline constexpr int kFfnEntryChain = 9;

struct DecodeLevelPlan {
  int remaining_levels{kTargetRemainingLevels};
  int bootstrap_levels{kTargetBootstrapLevels};
  int minimum_bootstrap_levels{kTargetBootstrapLevels};
  int rms_statistic_depth{kRmsStatisticDepth};
  int rms_apply_depth{1};
  int linear_projection_depth{1};
  int q_unpack_depth{1};
  int cache_score_depth{1};
  int exponential_depth{8};
  int inverse_depth{5};
  int value_aggregation_depth{2};
  int normalized_value_depth{1};
  int ffn_entry_chain{kFfnEntryChain};
  int silu_depth{6};
};

struct DecodeLevelTrace {
  int hidden_input{};
  int rms_statistics_input{};
  int rms_mean{};
  int rms_inverse_before_bootstrap{};
  int rms_inverse_after_bootstrap{};
  int normalized_hidden{};
  int qkv_projection{};
  int q_repeated{};
  int kv_cache_update{};
  int cache_score{};
  int exponential{};
  int value_aggregate{};
  int softmax_inverse{};
  int attention_head_output{};
  int attention_update{};
  int attention_update_bootstrap_input{};
  int attention_residual{};
  int post_rms_normalized{};
  int ffn_input{};
  int gate_up_projection{};
  int silu_output{};
  int gate_up_product{};
  int ffn_update{};
  int ffn_update_bootstrap_input{};
  int layer_output{};
};

DecodeLevelPlan target_level_plan() noexcept;
DecodeLevelTrace trace(const DecodeLevelPlan &plan) noexcept;
std::vector<std::string> validate(const DecodeLevelPlan &plan);

enum class DecodeStage {
  input_rms_statistic,
  input_rms_inverse_bootstrap,
  input_rms_apply,
  qkv_projection,
  q_unpack,
  cache_score,
  exponential,
  value_aggregation,
  softmax_normalization,
  output_projection,
  attention_update_level_drop,
  attention_update_bootstrap,
  attention_residual_add,
  post_rms_statistic,
  post_rms_inverse_bootstrap,
  post_rms_apply,
  ffn_entry_level_drop,
  gate_up_projection,
  silu,
  up_alignment_level_drop,
  gate_up_product,
  down_projection,
  ffn_update_bootstrap,
  ffn_residual_add,
};

const char *to_string(DecodeStage stage) noexcept;

enum class ScalingPrimitive {
  automatic,
  ciphertext_plain_multiply,
  ciphertext_ciphertext_multiply,
  rotation,
  relinearization,
  rescale,
  modulus_switch,
  ciphertext_add,
  bootstrap_ciphertext,
};

const char *to_string(ScalingPrimitive primitive) noexcept;

struct OperationCount {
  std::uint64_t ciphertext_plain_multiplications{};
  std::uint64_t ciphertext_ciphertext_multiplications{};
  std::uint64_t rotations{};
  std::uint64_t relinearizations{};
  std::uint64_t rescales{};
  std::uint64_t modulus_switches{};
  std::uint64_t ciphertext_additions{};
  std::uint64_t bootstrapped_ciphertexts{};

  OperationCount &operator+=(const OperationCount &other) noexcept;
  std::uint64_t count(ScalingPrimitive primitive) const noexcept;
};

struct StageOperationCount {
  DecodeStage stage{};
  OperationCount operations;
  ScalingPrimitive default_scaling_primitive{ScalingPrimitive::automatic};
};

std::vector<StageOperationCount>
estimate_stage_operations(const DecodeProfile &profile,
                          std::size_t packed_vector_tokens = 1);
OperationCount estimate_layer_operations(
    const DecodeProfile &profile,
    std::size_t packed_vector_tokens = 1);

struct StageTiming {
  DecodeStage stage{};
  double elapsed_seconds{};
  std::size_t repetitions{1};
  ScalingPrimitive scaling_primitive{ScalingPrimitive::automatic};
};

struct StageExtrapolation {
  DecodeStage stage{};
  ScalingPrimitive scaling_primitive{ScalingPrimitive::automatic};
  OperationCount source_operations;
  OperationCount target_operations;
  double measured_seconds_per_run{};
  double scale_factor{};
  double target_seconds_per_layer{};
};

struct ExtrapolationReport {
  DecodeProfile source_profile;
  DecodeProfile target_profile;
  std::vector<StageExtrapolation> stages;
  double measured_seconds_per_source_layer{};
  double estimated_compute_seconds_per_target_layer{};
  double estimated_compute_seconds_per_target_decode{};
  double estimated_bootstrap_seconds_per_target_layer{};
  double estimated_bootstrap_seconds_per_target_decode{};
  double estimated_seconds_per_target_layer{};
  double estimated_seconds_per_target_decode{};
  std::uint64_t target_bootstrap_ciphertexts_per_layer{};
  std::uint64_t target_bootstrap_ciphertexts_per_decode{};
  bool has_bootstrap_timing{};
};

ExtrapolationReport extrapolate(
    const DecodeProfile &source,
    const DecodeProfile &target,
    const std::vector<StageTiming> &timings,
    std::size_t packed_vector_tokens = 1);
std::string format(const ExtrapolationReport &report);

std::uint64_t estimate_ciphertext_bytes(
    const DecodeProfile &profile, int chain_index,
    std::size_t ciphertext_size = 2) noexcept;

struct ResourceEstimate {
  std::uint64_t hidden_state_bytes{};
  std::uint64_t k_cache_bytes_per_layer{};
  std::uint64_t v_cache_bytes_per_layer{};
  std::uint64_t kv_cache_bytes_all_layers{};
  std::uint64_t q_unpack_all_heads_bytes{};
  std::uint64_t q_unpack_streaming_head_bytes{};
  std::uint64_t compact_weights_bytes_per_layer{};
  std::uint64_t compact_weights_bytes_all_layers{};
};

ResourceEstimate estimate_resources(
    const DecodeProfile &profile,
    const DecodeLevelPlan &plan = target_level_plan()) noexcept;

struct PackedKvTailResourceEstimate {
  std::uint64_t bytes_per_token_per_layer{};
  std::uint64_t bytes_for_tokens_per_layer{};
  std::uint64_t bytes_for_tokens_all_layers{};
};

PackedKvTailResourceEstimate estimate_packed_kv_tail_resources(
    const DecodeProfile &profile,
    std::size_t token_count,
    int packed_kv_chain_index = 18) noexcept;

} // namespace telex::layer::decode_benchmark
