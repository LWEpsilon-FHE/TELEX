#include "telex/layer/decode_benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace telex::layer::decode_benchmark {
namespace {

std::size_t divide_round_up(std::size_t value,
                            std::size_t divisor) noexcept {
  return divisor == 0
      ? 0
      : value / divisor + static_cast<std::size_t>(value % divisor != 0);
}

std::size_t exact_log2(std::size_t value) noexcept {
  std::size_t result = 0;
  while (value > 1 && (value & 1U) == 0U) {
    value >>= 1U;
    ++result;
  }
  return value == 1 ? result : 0;
}

std::size_t parallel_waves(std::size_t tasks,
                           std::size_t threads) noexcept {
  return divide_round_up(tasks, std::max<std::size_t>(1, threads));
}

double bsgs_critical_path_scale(
    std::size_t source_inputs, std::size_t source_outputs,
    std::size_t source_threads, std::size_t target_inputs,
    std::size_t target_outputs, std::size_t target_threads) noexcept {
  const double source_work = static_cast<double>(source_inputs) *
      static_cast<double>(parallel_waves(source_outputs, source_threads));
  const double target_work = static_cast<double>(target_inputs) *
      static_cast<double>(parallel_waves(target_outputs, target_threads));
  return source_work == 0.0 ? 0.0 : target_work / source_work;
}

double automatic_parallel_scale(
    DecodeStage stage, const DecodeProfile &source,
    const DecodeProfile &target) noexcept {
  const std::size_t source_hidden = source.hidden_ciphertexts();
  const std::size_t target_hidden = target.hidden_ciphertexts();
  const std::size_t source_intermediate =
      source.intermediate_ciphertexts();
  const std::size_t target_intermediate =
      target.intermediate_ciphertexts();
  switch (stage) {
  case DecodeStage::qkv_projection:
    return bsgs_critical_path_scale(
        source_hidden,
        source_hidden + 2 * source.kv_ciphertexts(),
        source.max_threads, target_hidden,
        target_hidden + 2 * target.kv_ciphertexts(),
        target.max_threads);
  case DecodeStage::output_projection:
    return bsgs_critical_path_scale(
        source_hidden, source_hidden, source.max_threads,
        target_hidden, target_hidden, target.max_threads);
  case DecodeStage::gate_up_projection:
    return bsgs_critical_path_scale(
        source_hidden, 2 * source_intermediate, source.max_threads,
        target_hidden, 2 * target_intermediate, target.max_threads);
  case DecodeStage::down_projection:
    return bsgs_critical_path_scale(
        source_intermediate, source_hidden, source.max_threads,
        target_intermediate, target_hidden, target.max_threads);
  default:
    return 0.0;
  }
}

std::uint64_t multiply_saturating(std::uint64_t left,
                                  std::uint64_t right) noexcept {
  if (left == 0 || right == 0) {
    return 0;
  }
  if (left > std::numeric_limits<std::uint64_t>::max() / right) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left * right;
}

std::uint64_t add_saturating(std::uint64_t left,
                             std::uint64_t right) noexcept {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  return left + right;
}

OperationCount bsgs_projection(std::size_t input_ciphertexts,
                               std::size_t output_ciphertexts,
                               std::size_t baby_steps,
                               std::size_t giant_steps) noexcept {
  if ((input_ciphertexts < output_ciphertexts &&
       baby_steps < giant_steps) ||
      (input_ciphertexts > output_ciphertexts &&
       baby_steps > giant_steps)) {
    std::swap(baby_steps, giant_steps);
  }
  OperationCount result;
  const std::uint64_t terms_per_output =
      static_cast<std::uint64_t>(input_ciphertexts) * baby_steps *
      giant_steps;
  result.ciphertext_plain_multiplications =
      terms_per_output * output_ciphertexts;
  result.rotations =
      static_cast<std::uint64_t>(input_ciphertexts) *
          (baby_steps - 1) +
      static_cast<std::uint64_t>(output_ciphertexts) *
          (giant_steps - 1);
  result.rescales = output_ciphertexts;
  result.ciphertext_additions =
      output_ciphertexts * (terms_per_output - 1);
  return result;
}

StageOperationCount stage(DecodeStage name, OperationCount operations,
                          ScalingPrimitive primitive) {
  return StageOperationCount{name, operations, primitive};
}

const StageOperationCount *find_stage(
    const std::vector<StageOperationCount> &stages,
    DecodeStage requested) noexcept {
  const auto found = std::find_if(
      stages.begin(), stages.end(), [requested](const auto &candidate) {
        return candidate.stage == requested;
      });
  return found == stages.end() ? nullptr : &*found;
}

std::string format_seconds(double seconds) {
  std::ostringstream output;
  output << std::fixed << std::setprecision(6) << seconds;
  return output.str();
}

} // namespace

std::size_t DecodeProfile::packed_features_per_ciphertext() const noexcept {
  return batch_size == 0 ? 0 : slot_count / batch_size;
}

std::size_t DecodeProfile::hidden_ciphertexts() const noexcept {
  return divide_round_up(hidden_size, packed_features_per_ciphertext());
}

std::size_t DecodeProfile::intermediate_ciphertexts() const noexcept {
  return divide_round_up(intermediate_size,
                         packed_features_per_ciphertext());
}

std::size_t DecodeProfile::kv_features() const noexcept {
  if (num_kv_heads != 0 &&
      head_size > std::numeric_limits<std::size_t>::max() / num_kv_heads) {
    return std::numeric_limits<std::size_t>::max();
  }
  return num_kv_heads * head_size;
}

std::size_t DecodeProfile::kv_ciphertexts() const noexcept {
  return divide_round_up(kv_features(), packed_features_per_ciphertext());
}

std::size_t DecodeProfile::cache_chunks() const noexcept {
  return divide_round_up(cache_sequence_length,
                         packed_features_per_ciphertext());
}

DecodeProfile small_profile() {
  return DecodeProfile{
      "small", 1U << 16U, 1U << 15U, 256, 128,
      256, 512, 2, 1, 128, 1, 8, 16, 18};
}

DecodeProfile target_profile() {
  return DecodeProfile{
      "LLaMA-3.2-3B", 1U << 16U, 1U << 15U, 256, 128,
      3072, 8192, 24, 8, 128, 28, 8, 16, 18};
}

std::vector<std::string> validate(const DecodeProfile &profile) {
  std::vector<std::string> errors;
  if (profile.poly_modulus_degree == 0 ||
      (profile.poly_modulus_degree &
       (profile.poly_modulus_degree - 1)) != 0) {
    errors.emplace_back("poly_modulus_degree must be a power of two");
  }
  if (profile.slot_count != profile.poly_modulus_degree / 2) {
    errors.emplace_back("CKKS slot_count must equal poly_modulus_degree / 2");
  }
  if (profile.batch_size == 0 ||
      profile.slot_count % profile.batch_size != 0) {
    errors.emplace_back("slot_count must be divisible by batch_size");
  }
  const std::size_t packed = profile.packed_features_per_ciphertext();
  const bool bsgs_product_overflows =
      profile.bsgs_baby_steps != 0 &&
      profile.bsgs_giant_steps >
          std::numeric_limits<std::size_t>::max() /
              profile.bsgs_baby_steps;
  if (packed == 0 || bsgs_product_overflows ||
      packed != profile.bsgs_baby_steps * profile.bsgs_giant_steps) {
    errors.emplace_back(
        "packed feature count must equal BSGS baby_steps * giant_steps");
  }
  if (packed == 0 || (packed & (packed - 1)) != 0) {
    errors.emplace_back("packed feature count must be a power of two");
  }
  if (profile.head_size != packed) {
    errors.emplace_back(
        "Q packed-unpack plan requires head_size == packed feature count");
  }
  if (profile.hidden_size == 0 || profile.intermediate_size == 0 ||
      profile.num_heads == 0 || profile.head_size == 0) {
    errors.emplace_back(
        "hidden/intermediate sizes, head count, and head size must be non-zero");
  }
  if (packed == 0 || profile.hidden_size % packed != 0 ||
      profile.intermediate_size % packed != 0) {
    errors.emplace_back(
        "hidden and intermediate sizes must be multiples of packed features");
  }
  const bool head_product_overflows =
      profile.num_heads != 0 &&
      profile.head_size > std::numeric_limits<std::size_t>::max() /
                              profile.num_heads;
  if (head_product_overflows ||
      profile.hidden_size != profile.num_heads * profile.head_size) {
    errors.emplace_back("hidden_size must equal num_heads * head_size");
  }
  if (profile.num_kv_heads == 0 ||
      profile.num_heads % profile.num_kv_heads != 0) {
    errors.emplace_back("num_heads must be divisible by num_kv_heads");
  }
  if (profile.cache_sequence_length == 0) {
    errors.emplace_back("cache_sequence_length must be non-zero");
  }
  if (profile.num_layers == 0) {
    errors.emplace_back("num_layers must be non-zero");
  }
  if (profile.max_threads == 0) {
    errors.emplace_back("max_threads must be non-zero");
  }
  return errors;
}

DecodeLevelPlan target_level_plan() noexcept { return DecodeLevelPlan{}; }

DecodeLevelTrace trace(const DecodeLevelPlan &plan) noexcept {
  DecodeLevelTrace result;
  result.hidden_input = plan.remaining_levels;
  result.rms_statistics_input = kRmsStatisticsEntryChain;
  result.rms_mean = result.rms_statistics_input - 2;
  result.rms_inverse_before_bootstrap =
      result.rms_statistics_input - plan.rms_statistic_depth;
  result.rms_inverse_after_bootstrap = plan.remaining_levels;
  result.normalized_hidden =
      result.rms_inverse_after_bootstrap - plan.rms_apply_depth;
  result.qkv_projection =
      result.normalized_hidden - plan.linear_projection_depth;
  result.q_repeated = result.qkv_projection - plan.q_unpack_depth;
  result.kv_cache_update = result.qkv_projection;
  result.cache_score = result.q_repeated - plan.cache_score_depth;
  result.exponential = result.cache_score - plan.exponential_depth;
  result.value_aggregate =
      result.exponential - plan.value_aggregation_depth;
  result.softmax_inverse = result.exponential - plan.inverse_depth;
  result.attention_head_output =
      std::min(result.value_aggregate, result.softmax_inverse) -
      plan.normalized_value_depth;
  result.attention_update =
      result.attention_head_output - plan.linear_projection_depth;
  result.attention_update_bootstrap_input = 0;
  result.attention_residual = plan.remaining_levels;
  result.post_rms_normalized =
      result.attention_residual - plan.rms_apply_depth;
  result.ffn_input = plan.ffn_entry_chain;
  result.gate_up_projection =
      result.ffn_input - plan.linear_projection_depth;
  result.silu_output =
      result.gate_up_projection - plan.silu_depth;
  result.gate_up_product = result.silu_output - 1;
  result.ffn_update =
      result.gate_up_product - plan.linear_projection_depth;
  result.ffn_update_bootstrap_input = 0;
  result.layer_output = plan.remaining_levels;
  return result;
}

std::vector<std::string> validate(const DecodeLevelPlan &plan) {
  std::vector<std::string> errors;
  if (plan.remaining_levels <= 0) {
    errors.emplace_back("remaining_levels must be positive");
  }
  if (plan.bootstrap_levels < 0 || plan.minimum_bootstrap_levels < 0) {
    errors.emplace_back("bootstrap level counts must not be negative");
  } else if (plan.bootstrap_levels < plan.minimum_bootstrap_levels) {
    errors.emplace_back("bootstrap_levels is below the bootstrap minimum");
  }
  if (plan.rms_statistic_depth < 0 || plan.rms_apply_depth < 0 ||
      plan.linear_projection_depth < 0 || plan.q_unpack_depth < 0 ||
      plan.cache_score_depth < 0 || plan.exponential_depth < 0 ||
      plan.inverse_depth < 0 || plan.value_aggregation_depth < 0 ||
      plan.normalized_value_depth < 0 || plan.ffn_entry_chain < 0 ||
      plan.silu_depth < 0) {
    errors.emplace_back("level depths must not be negative");
  }

  const DecodeLevelTrace levels = trace(plan);
  if (levels.rms_statistics_input > levels.hidden_input) {
    errors.emplace_back(
        "RMS statistics entry cannot be above the hidden input chain");
  }
  if (levels.rms_inverse_before_bootstrap < 0) {
    errors.emplace_back("RMS statistic path exhausts the modulus chain");
  }
  if (levels.rms_inverse_before_bootstrap != 0) {
    errors.emplace_back(
        "the configured RMS statistic path must finish at chain zero");
  }
  if (levels.q_repeated < 0 || levels.cache_score < 0 ||
      levels.exponential < 0 || levels.value_aggregate < 0 ||
      levels.softmax_inverse < 0 || levels.attention_head_output < 0 ||
      levels.attention_update < 0) {
    errors.emplace_back("attention path exhausts the modulus chain");
  }
  if (levels.ffn_input > levels.post_rms_normalized) {
    errors.emplace_back(
        "FFN entry chain cannot exceed the post-RMS output chain");
  }
  if (levels.gate_up_projection < 0 || levels.silu_output < 0 ||
      levels.gate_up_product < 0 || levels.ffn_update < 0) {
    errors.emplace_back("FFN path exhausts the modulus chain");
  }
  if (levels.ffn_update != 0) {
    errors.emplace_back(
        "the configured FFN schedule must finish at chain zero");
  }
  return errors;
}

const char *to_string(DecodeStage stage) noexcept {
  switch (stage) {
  case DecodeStage::input_rms_statistic:
    return "input RMS statistic";
  case DecodeStage::input_rms_inverse_bootstrap:
    return "input RMS inverse bootstrap";
  case DecodeStage::input_rms_apply:
    return "input RMS apply";
  case DecodeStage::qkv_projection:
    return "fused Q/K/V projection (cache insertion excluded)";
  case DecodeStage::q_unpack:
    return "Q packed unfold";
  case DecodeStage::cache_score:
    return "qK cache score";
  case DecodeStage::exponential:
    return "attention exponential";
  case DecodeStage::value_aggregation:
    return "attention cache + packed tails + normalization";
  case DecodeStage::softmax_normalization:
    return "softmax normalization";
  case DecodeStage::output_projection:
    return "attention output projection";
  case DecodeStage::attention_update_level_drop:
    return "attention update level drop";
  case DecodeStage::attention_update_bootstrap:
    return "attention update bootstrap";
  case DecodeStage::attention_residual_add:
    return "attention residual add";
  case DecodeStage::post_rms_statistic:
    return "post-attention RMS statistic";
  case DecodeStage::post_rms_inverse_bootstrap:
    return "post-attention RMS inverse bootstrap";
  case DecodeStage::post_rms_apply:
    return "post-attention RMS apply";
  case DecodeStage::ffn_entry_level_drop:
    return "FFN entry level drop";
  case DecodeStage::gate_up_projection:
    return "gate/up projection";
  case DecodeStage::silu:
    return "SiLU";
  case DecodeStage::up_alignment_level_drop:
    return "up branch level alignment";
  case DecodeStage::gate_up_product:
    return "gate/up product";
  case DecodeStage::down_projection:
    return "down projection";
  case DecodeStage::ffn_update_bootstrap:
    return "FFN update bootstrap";
  case DecodeStage::ffn_residual_add:
    return "FFN residual add";
  }
  return "unknown";
}

const char *to_string(ScalingPrimitive primitive) noexcept {
  switch (primitive) {
  case ScalingPrimitive::automatic:
    return "automatic";
  case ScalingPrimitive::ciphertext_plain_multiply:
    return "ct-pt multiply";
  case ScalingPrimitive::ciphertext_ciphertext_multiply:
    return "ct-ct multiply";
  case ScalingPrimitive::rotation:
    return "rotation";
  case ScalingPrimitive::relinearization:
    return "relinearization";
  case ScalingPrimitive::rescale:
    return "rescale";
  case ScalingPrimitive::modulus_switch:
    return "modulus switch";
  case ScalingPrimitive::ciphertext_add:
    return "ciphertext add";
  case ScalingPrimitive::bootstrap_ciphertext:
    return "bootstrap ciphertext";
  }
  return "unknown";
}

OperationCount &OperationCount::operator+=(
    const OperationCount &other) noexcept {
  ciphertext_plain_multiplications +=
      other.ciphertext_plain_multiplications;
  ciphertext_ciphertext_multiplications +=
      other.ciphertext_ciphertext_multiplications;
  rotations += other.rotations;
  relinearizations += other.relinearizations;
  rescales += other.rescales;
  modulus_switches += other.modulus_switches;
  ciphertext_additions += other.ciphertext_additions;
  bootstrapped_ciphertexts += other.bootstrapped_ciphertexts;
  return *this;
}

std::uint64_t OperationCount::count(
    ScalingPrimitive primitive) const noexcept {
  switch (primitive) {
  case ScalingPrimitive::ciphertext_plain_multiply:
    return ciphertext_plain_multiplications;
  case ScalingPrimitive::ciphertext_ciphertext_multiply:
    return ciphertext_ciphertext_multiplications;
  case ScalingPrimitive::rotation:
    return rotations;
  case ScalingPrimitive::relinearization:
    return relinearizations;
  case ScalingPrimitive::rescale:
    return rescales;
  case ScalingPrimitive::modulus_switch:
    return modulus_switches;
  case ScalingPrimitive::ciphertext_add:
    return ciphertext_additions;
  case ScalingPrimitive::bootstrap_ciphertext:
    return bootstrapped_ciphertexts;
  case ScalingPrimitive::automatic:
    return 0;
  }
  return 0;
}

std::vector<StageOperationCount>
estimate_stage_operations(const DecodeProfile &profile,
                          std::size_t packed_vector_tokens) {
  const auto errors = validate(profile);
  if (!errors.empty()) {
    throw std::invalid_argument("invalid decode profile: " + errors.front());
  }
  if (packed_vector_tokens == 0) {
    throw std::invalid_argument(
        "packed_vector_tokens must include at least the current token");
  }

  const std::size_t blocks = profile.packed_features_per_ciphertext();
  const std::size_t merge_rotations = exact_log2(blocks);
  const std::size_t hidden_ct = profile.hidden_ciphertexts();
  const std::size_t intermediate_ct =
      profile.intermediate_ciphertexts();

  std::vector<StageOperationCount> result;
  result.reserve(24);

  OperationCount rms_statistic;
  rms_statistic.ciphertext_ciphertext_multiplications = hidden_ct + 19;
  rms_statistic.rotations = merge_rotations;
  rms_statistic.relinearizations = 20;
  rms_statistic.rescales = 32;
  rms_statistic.ciphertext_plain_multiplications = 12;
  rms_statistic.ciphertext_additions =
      (hidden_ct - 1) + merge_rotations + 8;

  OperationCount scalar_bootstrap;
  scalar_bootstrap.bootstrapped_ciphertexts = 1;

  OperationCount rms_apply;
  rms_apply.ciphertext_ciphertext_multiplications = hidden_ct;
  rms_apply.relinearizations = hidden_ct;
  rms_apply.rescales = hidden_ct;

  result.push_back(stage(DecodeStage::input_rms_statistic, rms_statistic,
                         ScalingPrimitive::ciphertext_ciphertext_multiply));
  result.push_back(stage(DecodeStage::input_rms_inverse_bootstrap,
                         scalar_bootstrap,
                         ScalingPrimitive::bootstrap_ciphertext));
  result.push_back(stage(DecodeStage::input_rms_apply, rms_apply,
                         ScalingPrimitive::ciphertext_ciphertext_multiply));

  result.push_back(stage(
      DecodeStage::qkv_projection,
      bsgs_projection(hidden_ct,
                      hidden_ct + 2 * profile.kv_ciphertexts(),
                      profile.bsgs_baby_steps,
                      profile.bsgs_giant_steps),
      ScalingPrimitive::ciphertext_plain_multiply));

  OperationCount q_unpack;
  q_unpack.ciphertext_plain_multiplications = profile.hidden_size;
  q_unpack.rotations = profile.hidden_size * merge_rotations;
  q_unpack.rescales = profile.hidden_size;
  q_unpack.ciphertext_additions =
      profile.hidden_size * merge_rotations;
  result.push_back(stage(DecodeStage::q_unpack, q_unpack,
                         ScalingPrimitive::rotation));

  OperationCount cache_score;
  cache_score.ciphertext_ciphertext_multiplications =
      profile.hidden_size +
      packed_vector_tokens * profile.num_heads;
  cache_score.rotations =
      packed_vector_tokens * profile.num_heads * merge_rotations;
  cache_score.relinearizations =
      (1 + packed_vector_tokens) * profile.num_heads;
  cache_score.rescales =
      (1 + packed_vector_tokens) * profile.num_heads;
  cache_score.modulus_switches = 3 * profile.hidden_size;
  cache_score.ciphertext_additions =
      profile.num_heads *
      (profile.head_size - 1 +
       packed_vector_tokens * merge_rotations);
  result.push_back(stage(DecodeStage::cache_score, cache_score,
                         ScalingPrimitive::ciphertext_ciphertext_multiply));

  OperationCount exponential;
  exponential.ciphertext_plain_multiplications =
      (1 + packed_vector_tokens) * profile.num_heads;
  exponential.ciphertext_ciphertext_multiplications =
      7 * (1 + packed_vector_tokens) * profile.num_heads;
  exponential.relinearizations =
      7 * (1 + packed_vector_tokens) * profile.num_heads;
  exponential.rescales =
      8 * (1 + packed_vector_tokens) * profile.num_heads;
  result.push_back(stage(DecodeStage::exponential, exponential,
                         ScalingPrimitive::ciphertext_ciphertext_multiply));

  OperationCount value_aggregation;
  value_aggregation.ciphertext_ciphertext_multiplications =
      profile.hidden_size +
      packed_vector_tokens * profile.num_heads;
  value_aggregation.ciphertext_plain_multiplications = profile.hidden_size;
  value_aggregation.rotations =
      profile.hidden_size * merge_rotations +
      profile.num_heads * merge_rotations;
  value_aggregation.relinearizations =
      profile.hidden_size +
      packed_vector_tokens * profile.num_heads;
  value_aggregation.rescales =
      profile.hidden_size +
      (1 + packed_vector_tokens) * profile.num_heads;
  value_aggregation.modulus_switches =
      12 * profile.hidden_size +
      (9 * packed_vector_tokens + 6) * profile.num_heads;
  value_aggregation.ciphertext_additions =
      profile.hidden_size * merge_rotations +
      profile.num_heads *
          (profile.head_size - 1 + merge_rotations +
           2 * packed_vector_tokens);
  result.push_back(stage(DecodeStage::value_aggregation, value_aggregation,
                         ScalingPrimitive::rotation));

  OperationCount softmax;
  softmax.ciphertext_ciphertext_multiplications =
      9 * profile.num_heads; // 4 squares + 4 products + l * inverse.
  softmax.relinearizations = 9 * profile.num_heads;
  softmax.rescales = 9 * profile.num_heads;
  result.push_back(stage(DecodeStage::softmax_normalization, softmax,
                         ScalingPrimitive::ciphertext_ciphertext_multiply));

  result.push_back(stage(
      DecodeStage::output_projection,
      bsgs_projection(hidden_ct, hidden_ct, profile.bsgs_baby_steps,
                      profile.bsgs_giant_steps),
      ScalingPrimitive::ciphertext_plain_multiply));

  OperationCount attention_level_drop;
  attention_level_drop.modulus_switches = hidden_ct;
  result.push_back(stage(DecodeStage::attention_update_level_drop,
                         attention_level_drop,
                         ScalingPrimitive::modulus_switch));

  OperationCount update_bootstrap;
  update_bootstrap.bootstrapped_ciphertexts = hidden_ct;
  result.push_back(stage(DecodeStage::attention_update_bootstrap,
                         update_bootstrap,
                         ScalingPrimitive::bootstrap_ciphertext));

  OperationCount residual;
  residual.ciphertext_additions = hidden_ct;
  result.push_back(stage(DecodeStage::attention_residual_add, residual,
                         ScalingPrimitive::ciphertext_add));

  result.push_back(stage(DecodeStage::post_rms_statistic, rms_statistic,
                         ScalingPrimitive::ciphertext_ciphertext_multiply));
  result.push_back(stage(DecodeStage::post_rms_inverse_bootstrap,
                         scalar_bootstrap,
                         ScalingPrimitive::bootstrap_ciphertext));
  result.push_back(stage(DecodeStage::post_rms_apply, rms_apply,
                         ScalingPrimitive::ciphertext_ciphertext_multiply));

  OperationCount ffn_entry_drop;
  ffn_entry_drop.modulus_switches =
      hidden_ct * static_cast<std::uint64_t>(
          trace(target_level_plan()).post_rms_normalized -
          trace(target_level_plan()).ffn_input);
  result.push_back(stage(DecodeStage::ffn_entry_level_drop,
                         ffn_entry_drop,
                         ScalingPrimitive::modulus_switch));

  OperationCount gate_up = bsgs_projection(
      hidden_ct, 2 * intermediate_ct, profile.bsgs_baby_steps,
      profile.bsgs_giant_steps);
  result.push_back(stage(DecodeStage::gate_up_projection, gate_up,
                         ScalingPrimitive::ciphertext_plain_multiply));

  OperationCount silu;
  silu.ciphertext_plain_multiplications = 10 * intermediate_ct;
  silu.ciphertext_ciphertext_multiplications = 11 * intermediate_ct;
  silu.relinearizations = 11 * intermediate_ct;
  silu.rescales = 21 * intermediate_ct;
  result.push_back(stage(DecodeStage::silu, silu,
                         ScalingPrimitive::ciphertext_ciphertext_multiply));

  OperationCount up_alignment;
  up_alignment.modulus_switches =
      intermediate_ct * static_cast<std::uint64_t>(
          trace(target_level_plan()).gate_up_projection -
          trace(target_level_plan()).silu_output);
  result.push_back(stage(DecodeStage::up_alignment_level_drop,
                         up_alignment,
                         ScalingPrimitive::modulus_switch));

  OperationCount gate_product;
  gate_product.ciphertext_ciphertext_multiplications = intermediate_ct;
  gate_product.relinearizations = intermediate_ct;
  gate_product.rescales = intermediate_ct;
  result.push_back(stage(DecodeStage::gate_up_product, gate_product,
                         ScalingPrimitive::ciphertext_ciphertext_multiply));

  result.push_back(stage(
      DecodeStage::down_projection,
      bsgs_projection(intermediate_ct, hidden_ct,
                      profile.bsgs_baby_steps,
                      profile.bsgs_giant_steps),
      ScalingPrimitive::ciphertext_plain_multiply));
  result.push_back(stage(DecodeStage::ffn_update_bootstrap,
                         update_bootstrap,
                         ScalingPrimitive::bootstrap_ciphertext));
  result.push_back(stage(DecodeStage::ffn_residual_add, residual,
                         ScalingPrimitive::ciphertext_add));

  return result;
}

OperationCount estimate_layer_operations(
    const DecodeProfile &profile,
    std::size_t packed_vector_tokens) {
  OperationCount total;
  for (const auto &entry :
       estimate_stage_operations(profile, packed_vector_tokens)) {
    total += entry.operations;
  }
  return total;
}

ExtrapolationReport extrapolate(
    const DecodeProfile &source,
    const DecodeProfile &target,
    const std::vector<StageTiming> &timings,
    std::size_t packed_vector_tokens) {
  const auto source_errors = validate(source);
  const auto target_errors = validate(target);
  if (!source_errors.empty()) {
    throw std::invalid_argument("invalid source profile: " +
                                source_errors.front());
  }
  if (!target_errors.empty()) {
    throw std::invalid_argument("invalid target profile: " +
                                target_errors.front());
  }

  const auto source_operations =
      estimate_stage_operations(source, packed_vector_tokens);
  const auto target_operations =
      estimate_stage_operations(target, packed_vector_tokens);
  ExtrapolationReport report;
  report.source_profile = source;
  report.target_profile = target;
  report.stages.reserve(timings.size());

  for (const StageTiming &timing : timings) {
    if (!std::isfinite(timing.elapsed_seconds) ||
        timing.elapsed_seconds < 0.0 || timing.repetitions == 0) {
      throw std::invalid_argument(
          "stage timing must have finite non-negative seconds and repetitions > 0");
    }
    const StageOperationCount *source_stage =
        find_stage(source_operations, timing.stage);
    const StageOperationCount *target_stage =
        find_stage(target_operations, timing.stage);
    if (source_stage == nullptr || target_stage == nullptr) {
      throw std::invalid_argument("stage timing refers to an unknown stage");
    }

    const bool automatic =
        timing.scaling_primitive == ScalingPrimitive::automatic;
    ScalingPrimitive primitive = timing.scaling_primitive;
    if (automatic) {
      primitive = source_stage->default_scaling_primitive;
    }
    const std::uint64_t source_count =
        source_stage->operations.count(primitive);
    const std::uint64_t target_count =
        target_stage->operations.count(primitive);
    if (source_count == 0) {
      throw std::invalid_argument(
          std::string("selected scaling primitive has zero work for stage: ") +
          to_string(timing.stage));
    }

    StageExtrapolation estimate;
    estimate.stage = timing.stage;
    estimate.scaling_primitive = primitive;
    estimate.source_operations = source_stage->operations;
    estimate.target_operations = target_stage->operations;
    estimate.measured_seconds_per_run =
        timing.elapsed_seconds / static_cast<double>(timing.repetitions);
    const double parallel_scale = automatic_parallel_scale(
        timing.stage, source, target);
    estimate.scale_factor = automatic && parallel_scale > 0.0
        ? parallel_scale
        : static_cast<double>(target_count) /
              static_cast<double>(source_count);
    estimate.target_seconds_per_layer =
        estimate.measured_seconds_per_run * estimate.scale_factor;
    report.measured_seconds_per_source_layer +=
        estimate.measured_seconds_per_run;
    if (primitive == ScalingPrimitive::bootstrap_ciphertext) {
      report.has_bootstrap_timing = true;
      report.estimated_bootstrap_seconds_per_target_layer +=
          estimate.target_seconds_per_layer;
    } else {
      report.estimated_compute_seconds_per_target_layer +=
          estimate.target_seconds_per_layer;
    }
    report.estimated_seconds_per_target_layer +=
        estimate.target_seconds_per_layer;
    report.stages.push_back(std::move(estimate));
  }

  const OperationCount target_layer_total =
      estimate_layer_operations(target, packed_vector_tokens);
  report.target_bootstrap_ciphertexts_per_layer =
      target_layer_total.bootstrapped_ciphertexts;
  report.target_bootstrap_ciphertexts_per_decode = multiply_saturating(
      report.target_bootstrap_ciphertexts_per_layer, target.num_layers);
  report.estimated_compute_seconds_per_target_decode =
      report.estimated_compute_seconds_per_target_layer *
      static_cast<double>(target.num_layers);
  report.estimated_bootstrap_seconds_per_target_decode =
      report.estimated_bootstrap_seconds_per_target_layer *
      static_cast<double>(target.num_layers);
  report.estimated_seconds_per_target_decode =
      report.estimated_seconds_per_target_layer *
      static_cast<double>(target.num_layers);
  return report;
}

std::string format(const ExtrapolationReport &report) {
  std::ostringstream output;
  output << "Decode extrapolation: " << report.source_profile.name << " -> "
         << report.target_profile.name << '\n';
  for (const auto &entry : report.stages) {
    output << "  " << to_string(entry.stage) << ": measured="
           << format_seconds(entry.measured_seconds_per_run)
           << " s, basis=" << to_string(entry.scaling_primitive)
           << ", factor=" << std::fixed << std::setprecision(3)
           << entry.scale_factor << ", target/layer="
           << format_seconds(entry.target_seconds_per_layer) << " s\n";
  }
  output << "  measured source stages/layer="
         << format_seconds(report.measured_seconds_per_source_layer)
         << " s\n"
         << "  estimated target compute-only/layer="
         << format_seconds(report.estimated_compute_seconds_per_target_layer)
         << " s\n"
         << "  estimated target compute-only decode ("
         << report.target_profile.num_layers << " layers)="
         << format_seconds(report.estimated_compute_seconds_per_target_decode)
         << " s\n"
         << "  bootstrap work="
         << report.target_bootstrap_ciphertexts_per_layer
         << " CT/layer, "
         << report.target_bootstrap_ciphertexts_per_decode
         << " CT/decode";
  if (report.has_bootstrap_timing) {
    output << ", estimated="
           << format_seconds(
                  report.estimated_bootstrap_seconds_per_target_layer)
           << " s/layer, "
           << format_seconds(
                  report.estimated_bootstrap_seconds_per_target_decode)
           << " s/decode";
  } else {
    output << " (symbolic; provide bootstrap stage timings for seconds)";
  }
  output << '\n';
  return output.str();
}

std::uint64_t estimate_ciphertext_bytes(
    const DecodeProfile &profile, int chain_index,
    std::size_t ciphertext_size) noexcept {
  if (chain_index < 0 || ciphertext_size == 0) {
    return 0;
  }
  std::uint64_t result = profile.poly_modulus_degree;
  result = multiply_saturating(result,
                               static_cast<std::uint64_t>(chain_index) + 1U);
  result = multiply_saturating(result, ciphertext_size);
  return multiply_saturating(result, sizeof(std::uint64_t));
}

ResourceEstimate estimate_resources(
    const DecodeProfile &profile,
    const DecodeLevelPlan &plan) noexcept {
  ResourceEstimate result;
  const DecodeLevelTrace levels = trace(plan);
  const std::uint64_t hidden_count = profile.hidden_ciphertexts();
  const std::uint64_t kv_feature_count = profile.kv_features();
  const std::uint64_t cache_chunks = profile.cache_chunks();
  const std::uint64_t cache_ciphertexts =
      multiply_saturating(kv_feature_count, cache_chunks);

  result.hidden_state_bytes = multiply_saturating(
      hidden_count,
      estimate_ciphertext_bytes(profile, levels.hidden_input));
  result.k_cache_bytes_per_layer = multiply_saturating(
      cache_ciphertexts,
      estimate_ciphertext_bytes(profile, levels.hidden_input));
  result.v_cache_bytes_per_layer = multiply_saturating(
      cache_ciphertexts,
      estimate_ciphertext_bytes(profile, levels.hidden_input));
  result.kv_cache_bytes_all_layers = multiply_saturating(
      add_saturating(result.k_cache_bytes_per_layer,
                     result.v_cache_bytes_per_layer),
      profile.num_layers);
  result.q_unpack_all_heads_bytes = multiply_saturating(
      profile.hidden_size,
      estimate_ciphertext_bytes(profile, levels.q_repeated));
  result.q_unpack_streaming_head_bytes = multiply_saturating(
      profile.head_size,
      estimate_ciphertext_bytes(profile, levels.q_repeated));

  const std::uint64_t hidden = profile.hidden_size;
  const std::uint64_t kv = profile.kv_features();
  const std::uint64_t intermediate = profile.intermediate_size;
  const std::uint64_t attention_values = add_saturating(
      multiply_saturating(2, multiply_saturating(hidden, hidden)),
      multiply_saturating(2, multiply_saturating(kv, hidden)));
  const std::uint64_t ffn_values = multiply_saturating(
      3, multiply_saturating(intermediate, hidden));
  const std::uint64_t norm_values = multiply_saturating(2, hidden);
  result.compact_weights_bytes_per_layer = multiply_saturating(
      add_saturating(add_saturating(attention_values, ffn_values),
                     norm_values),
      sizeof(double));
  result.compact_weights_bytes_all_layers = multiply_saturating(
      result.compact_weights_bytes_per_layer, profile.num_layers);
  return result;
}

PackedKvTailResourceEstimate estimate_packed_kv_tail_resources(
    const DecodeProfile &profile,
    std::size_t token_count,
    int packed_kv_chain_index) noexcept {
  PackedKvTailResourceEstimate result;
  const std::uint64_t ciphertexts_per_token = multiply_saturating(
      2, static_cast<std::uint64_t>(profile.kv_ciphertexts()));
  result.bytes_per_token_per_layer = multiply_saturating(
      ciphertexts_per_token,
      estimate_ciphertext_bytes(profile, packed_kv_chain_index));
  result.bytes_for_tokens_per_layer = multiply_saturating(
      result.bytes_per_token_per_layer,
      static_cast<std::uint64_t>(token_count));
  result.bytes_for_tokens_all_layers = multiply_saturating(
      result.bytes_for_tokens_per_layer,
      static_cast<std::uint64_t>(profile.num_layers));
  return result;
}

} // namespace telex::layer::decode_benchmark
