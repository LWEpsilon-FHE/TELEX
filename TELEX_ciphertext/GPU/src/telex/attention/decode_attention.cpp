#include "telex/attention/decode_attention.hpp"

#include "he/gpu/nonlinear.hpp"
#include "telex/matrix/RotateMerge.hpp"
#include "telex/matrix/VecMatrixMult.hpp"
#include "telex/matrix/VecMatrixMultCache.hpp"
#include "telex/nonlinear/softmax.hpp"

#include <phantom.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace telex::attention {
namespace {

using Clock = std::chrono::steady_clock;

constexpr double kScaleRelativeTolerance = 1.0e-3;

bool scales_close(double left, double right) noexcept {
  return std::isfinite(left) && std::isfinite(right) && left > 0.0 &&
         right > 0.0 &&
         std::abs(left - right) <=
             kScaleRelativeTolerance * std::max(left, right);
}

bool is_power_of_two(std::size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

void validate_ciphertext(const PhantomCiphertext &ciphertext,
                         std::string_view name) {
  if (ciphertext.size() != 2 || !ciphertext.is_ntt_form()) {
    throw std::invalid_argument(
        std::string(name) + " must be a size-2 NTT ciphertext");
  }
  if (he::gpu::Runtime::native_level(ciphertext) == 0 ||
      !std::isfinite(ciphertext.scale()) || ciphertext.scale() <= 0.0) {
    throw std::invalid_argument(
        std::string(name) +
        " must use a CKKS data-chain level and a finite positive scale");
  }
}

void validate_head_layout(const ModelParams &model_params,
                          std::size_t slot_count) {
  if (model_params.bsz == 0 || model_params.head_size == 0 ||
      model_params.bsz > slot_count ||
      slot_count % model_params.bsz != 0) {
    throw std::invalid_argument(
        "CKKS slot count must be divisible by a positive batch size");
  }
  if (slot_count / model_params.bsz != model_params.head_size) {
    throw std::invalid_argument(
        "decode attention requires one slot block per head feature");
  }
  if (!is_power_of_two(model_params.head_size)) {
    throw std::invalid_argument(
        "decode attention head_size must be a power of two");
  }
}

struct GroupMetadata {
  he::gpu::LogicalLevel lowest_level;
  double scale;
};

GroupMetadata validate_group(
    const std::vector<PhantomCiphertext> &ciphertexts,
    const he::gpu::Runtime &runtime,
    std::string_view name) {
  if (ciphertexts.empty()) {
    throw std::invalid_argument(std::string(name) + " must not be empty");
  }
  validate_ciphertext(ciphertexts.front(), name);
  GroupMetadata metadata{runtime.logical_level(ciphertexts.front()),
                         ciphertexts.front().scale()};
  for (const auto &ciphertext : ciphertexts) {
    validate_ciphertext(ciphertext, name);
    if (!scales_close(ciphertext.scale(), metadata.scale)) {
      throw std::invalid_argument(
          std::string(name) + " ciphertext scales are incompatible");
    }
    const auto level = runtime.logical_level(ciphertext);
    metadata.lowest_level.remaining =
        std::min(metadata.lowest_level.remaining, level.remaining);
  }
  return metadata;
}

he::gpu::LogicalLevel lower_level(he::gpu::LogicalLevel left,
                                  he::gpu::LogicalLevel right) noexcept {
  return he::gpu::LogicalLevel{std::min(left.remaining, right.remaining)};
}

PhantomCiphertext align_ciphertext(
    const PhantomCiphertext &input,
    he::gpu::LogicalLevel target,
    double scale,
    he::gpu::Runtime &runtime) {
  const auto source = runtime.logical_level(input);
  if (!runtime.level_map().can_drop(source, target)) {
    throw std::invalid_argument(
        "attention alignment cannot move upward in logical depth");
  }
  PhantomCiphertext output;
  runtime.for_each(
      1, [&](std::size_t, he::gpu::parallel::WorkerContext &worker) {
        output = source.remaining == target.remaining
            ? runtime.deep_copy(worker, input)
            : runtime.mod_switch_to(worker, input, target);
        output.set_scale(scale);
      });
  return output;
}

std::vector<PhantomCiphertext> align_vector(
    const std::vector<PhantomCiphertext> &input,
    he::gpu::LogicalLevel target,
    double scale,
    he::gpu::Runtime &runtime) {
  std::vector<PhantomCiphertext> output(input.size());
  runtime.for_each(
      input.size(),
      [&](std::size_t index, he::gpu::parallel::WorkerContext &worker) {
        const auto source = runtime.logical_level(input[index]);
        if (!runtime.level_map().can_drop(source, target)) {
          throw std::invalid_argument(
              "attention alignment cannot move upward in logical depth");
        }
        output[index] = source.remaining == target.remaining
            ? runtime.deep_copy(worker, input[index])
            : runtime.mod_switch_to(worker, input[index], target);
        output[index].set_scale(scale);
      });
  return output;
}

void add_score_bias(PhantomCiphertext &score,
                    const std::vector<double> &score_bias,
                    he::gpu::Runtime &runtime) {
  if (score_bias.empty()) {
    return;
  }
  if (score_bias.size() != runtime.slot_count()) {
    throw std::invalid_argument(
        "score bias must be empty or contain exactly one value per CKKS slot");
  }
  if (!std::all_of(score_bias.begin(), score_bias.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument("score bias values must be finite");
  }

  const double scale = score.scale();
  const auto level = runtime.logical_level(score);
  runtime.for_each(
      1, [&](std::size_t, he::gpu::parallel::WorkerContext &worker) {
        auto encoded = runtime.encode(worker, score_bias, scale, level);
        score = runtime.add_plain(worker, score, encoded);
        score.set_scale(scale);
      });
}

void add_term(PhantomCiphertext &sum, bool &initialized,
              PhantomCiphertext term, he::gpu::Runtime &runtime,
              he::gpu::parallel::WorkerContext &worker) {
  if (!initialized) {
    sum = std::move(term);
    initialized = true;
  } else {
    runtime.add_inplace(worker, sum, term);
  }
}

void validate_branch(const DecodeAttentionBranch &branch,
                     const he::gpu::Runtime &runtime) {
  validate_ciphertext(branch.denominator, "attention denominator");
  validate_ciphertext(branch.numerator, "attention numerator");
  static_cast<void>(runtime.logical_level(branch.denominator));
  static_cast<void>(runtime.logical_level(branch.numerator));
}

} // namespace

std::vector<PhantomCiphertext> expand_query_head(
    const PhantomCiphertext &packed_query_head,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  validate_head_layout(model_params, runtime.slot_count());
  validate_ciphertext(packed_query_head, "packed query");
  const auto input_level = runtime.logical_level(packed_query_head);
  if (input_level.remaining < 1) {
    throw std::invalid_argument(
        "packed query needs one remaining level for feature expansion");
  }
  const double input_scale = packed_query_head.scale();

  std::vector<PhantomCiphertext> expanded(model_params.head_size);
  runtime.for_each(
      expanded.size(),
      [&](std::size_t feature,
          he::gpu::parallel::WorkerContext &worker) {
        std::vector<double> mask(runtime.slot_count(), 0.0);
        const std::size_t feature_begin = feature * model_params.bsz;
        std::fill_n(mask.begin() +
                        static_cast<std::ptrdiff_t>(feature_begin),
                    model_params.bsz, 1.0);
        auto encoded_mask = runtime.encode(
            worker, mask, input_scale, input_level);
        auto isolated = runtime.multiply_plain(
            worker, packed_query_head, encoded_mask);
        runtime.rescale_to_next_inplace(worker, isolated);
        isolated.set_scale(input_scale);
        expanded[feature] = RotateMerge(
            isolated, runtime, worker, model_params);
      });
  return expanded;
}

DecodeAttentionBranch cache_branch(
    const std::vector<PhantomCiphertext> &expanded_query_head,
    const std::vector<PhantomCiphertext> &key_cache_head,
    const std::vector<PhantomCiphertext> &value_cache_head,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &score_bias,
    DecodeAttentionBranchTiming *timing,
    double exponential_root_scale) {
  const auto score_start =
      timing == nullptr ? Clock::time_point{} : Clock::now();
  validate_head_layout(model_params, runtime.slot_count());
  if (expanded_query_head.size() != model_params.head_size ||
      key_cache_head.size() != model_params.head_size ||
      value_cache_head.size() != model_params.head_size) {
    throw std::invalid_argument(
        "query, key cache, and value cache must each contain head_size "
        "ciphertexts");
  }

  const GroupMetadata query_metadata = validate_group(
      expanded_query_head, runtime, "expanded query");
  const GroupMetadata key_metadata = validate_group(
      key_cache_head, runtime, "key cache");
  if (!scales_close(query_metadata.scale, key_metadata.scale)) {
    throw std::invalid_argument(
        "expanded query and key cache scales are incompatible");
  }
  const auto score_input_level = lower_level(
      query_metadata.lowest_level, key_metadata.lowest_level);
  auto query = align_vector(expanded_query_head, score_input_level,
                            query_metadata.scale, runtime);
  auto key = align_vector(key_cache_head, score_input_level,
                          query_metadata.scale, runtime);
  PhantomCiphertext score =
      telex::cache::VecCipherMatrixMultCache_single_head(
          query, key, runtime, model_params);
  add_score_bias(score, score_bias, runtime);
  PhantomCiphertext exp_score =
      he::exp(score, runtime, exponential_root_scale);
  const auto value_start =
      timing == nullptr ? Clock::time_point{} : Clock::now();

  const GroupMetadata value_metadata = validate_group(
      value_cache_head, runtime, "value cache");
  if (!scales_close(exp_score.scale(), value_metadata.scale)) {
    throw std::invalid_argument(
        "exponential score and value cache scales are incompatible");
  }
  const auto value_level = lower_level(
      runtime.logical_level(exp_score), value_metadata.lowest_level);
  if (runtime.logical_level(exp_score).remaining != value_level.remaining) {
    exp_score = align_ciphertext(
        exp_score, value_level, exp_score.scale(), runtime);
  }
  const double result_scale = exp_score.scale();
  auto value = align_vector(value_cache_head, value_level,
                            result_scale, runtime);

  const std::size_t partial_count =
      std::min(runtime.config().workers, model_params.head_size);
  std::vector<PhantomCiphertext> partial_sums(partial_count);
  runtime.for_each(
      partial_count,
      [&](std::size_t partial,
          he::gpu::parallel::WorkerContext &worker) {
        const std::size_t begin =
            model_params.head_size * partial / partial_count;
        const std::size_t end =
            model_params.head_size * (partial + 1) / partial_count;
        std::vector<double> mask(runtime.slot_count(), 0.0);
        PhantomCiphertext sum;
        bool initialized = false;

        for (std::size_t feature = begin; feature < end; ++feature) {
          auto weighted = runtime.multiply(
              worker, exp_score, value[feature]);
          runtime.relinearize_inplace(worker, weighted);
          runtime.rescale_to_next_inplace(worker, weighted);
          weighted.set_scale(result_scale);
          weighted = RotateMerge(
              weighted, runtime, worker, model_params);

          std::fill(mask.begin(), mask.end(), 0.0);
          const std::size_t feature_begin = feature * model_params.bsz;
          std::fill_n(mask.begin() +
                          static_cast<std::ptrdiff_t>(feature_begin),
                      model_params.bsz, 1.0);
          auto encoded_mask = runtime.encode(
              worker, mask, result_scale, runtime.logical_level(weighted));
          runtime.multiply_plain_inplace(worker, weighted, encoded_mask);
          add_term(sum, initialized, std::move(weighted), runtime, worker);
        }
        if (!initialized) {
          throw std::logic_error(
              "cache value aggregation received an empty feature range");
        }
        partial_sums[partial] = std::move(sum);
      });

  DecodeAttentionBranch result;
  runtime.for_each(
      2, [&](std::size_t task,
             he::gpu::parallel::WorkerContext &worker) {
        if (task == 0) {
          PhantomCiphertext numerator = std::move(partial_sums.front());
          for (std::size_t partial = 1; partial < partial_sums.size();
               ++partial) {
            runtime.add_inplace(worker, numerator, partial_sums[partial]);
          }
          runtime.rescale_to_next_inplace(worker, numerator);
          numerator.set_scale(result_scale);
          result.numerator = std::move(numerator);
        } else {
          result.denominator = RotateMerge(
              exp_score, runtime, worker, model_params);
        }
      });
  if (timing != nullptr) {
    const auto value_end = Clock::now();
    timing->score_and_exponential_wall_seconds +=
        std::chrono::duration<double>(value_start - score_start).count();
    timing->value_wall_seconds +=
        std::chrono::duration<double>(value_end - value_start).count();
  }
  return result;
}

DecodeAttentionBranch vector_branch(
    const PhantomCiphertext &packed_query_head,
    const PhantomCiphertext &packed_key_head,
    const PhantomCiphertext &packed_value_head,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params,
    const std::vector<double> &score_bias,
    DecodeAttentionBranchTiming *timing,
    double exponential_root_scale) {
  const auto score_start =
      timing == nullptr ? Clock::time_point{} : Clock::now();
  validate_head_layout(model_params, runtime.slot_count());
  validate_ciphertext(packed_query_head, "packed query");
  validate_ciphertext(packed_key_head, "packed key");
  validate_ciphertext(packed_value_head, "packed value");
  if (!scales_close(packed_query_head.scale(), packed_key_head.scale())) {
    throw std::invalid_argument(
        "packed query and key scales are incompatible");
  }

  const auto score_input_level = lower_level(
      runtime.logical_level(packed_query_head),
      runtime.logical_level(packed_key_head));
  auto query = align_ciphertext(
      packed_query_head, score_input_level, packed_query_head.scale(), runtime);
  auto key = align_ciphertext(
      packed_key_head, score_input_level, packed_query_head.scale(), runtime);
  PhantomCiphertext score =
      telex::vector::VecCipherVectorMult_single_head(
          query, key, runtime, model_params);
  add_score_bias(score, score_bias, runtime);
  PhantomCiphertext exp_score =
      he::exp(score, runtime, exponential_root_scale);
  const auto value_start =
      timing == nullptr ? Clock::time_point{} : Clock::now();

  if (!scales_close(exp_score.scale(), packed_value_head.scale())) {
    throw std::invalid_argument(
        "exponential score and packed value scales are incompatible");
  }
  const auto value_level = lower_level(
      runtime.logical_level(exp_score),
      runtime.logical_level(packed_value_head));
  if (runtime.logical_level(exp_score).remaining != value_level.remaining) {
    exp_score = align_ciphertext(
        exp_score, value_level, exp_score.scale(), runtime);
  }
  auto value = align_ciphertext(
      packed_value_head, value_level, exp_score.scale(), runtime);

  PhantomCiphertext numerator;
  runtime.for_each(
      1, [&](std::size_t, he::gpu::parallel::WorkerContext &worker) {
        numerator = runtime.multiply(worker, exp_score, value);
        runtime.relinearize_inplace(worker, numerator);
        runtime.rescale_to_next_inplace(worker, numerator);
        numerator.set_scale(exp_score.scale());
      });
  if (timing != nullptr) {
    const auto value_end = Clock::now();
    timing->score_and_exponential_wall_seconds +=
        std::chrono::duration<double>(value_start - score_start).count();
    timing->value_wall_seconds +=
        std::chrono::duration<double>(value_end - value_start).count();
  }
  return DecodeAttentionBranch{
      std::move(exp_score), std::move(numerator)};
}

PhantomCiphertext merge_normalize(
    DecodeAttentionBranch cache,
    DecodeAttentionBranch current,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  std::vector<DecodeAttentionBranch> branches;
  branches.reserve(2);
  branches.push_back(std::move(cache));
  branches.push_back(std::move(current));
  return merge_normalize(
      std::move(branches), runtime, model_params);
}

PhantomCiphertext merge_normalize(
    std::vector<DecodeAttentionBranch> branches,
    he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  if (branches.empty()) {
    throw std::invalid_argument(
        "at least one attention branch is required for normalization");
  }
  for (const auto &branch : branches) {
    validate_branch(branch, runtime);
  }

  const double denominator_scale = branches.front().denominator.scale();
  const double numerator_scale = branches.front().numerator.scale();
  he::gpu::LogicalLevel denominator_level =
      runtime.logical_level(branches.front().denominator);
  he::gpu::LogicalLevel numerator_level =
      runtime.logical_level(branches.front().numerator);
  for (const auto &branch : branches) {
    if (!scales_close(branch.denominator.scale(), denominator_scale) ||
        !scales_close(branch.numerator.scale(), numerator_scale)) {
      throw std::invalid_argument(
          "attention branches have incompatible CKKS scales");
    }
    denominator_level = lower_level(
        denominator_level, runtime.logical_level(branch.denominator));
    numerator_level = lower_level(
        numerator_level, runtime.logical_level(branch.numerator));
  }

  runtime.for_each(
      branches.size(),
      [&](std::size_t index,
          he::gpu::parallel::WorkerContext &worker) {
        if (runtime.logical_level(branches[index].denominator).remaining !=
            denominator_level.remaining) {
          branches[index].denominator = runtime.mod_switch_to(
              worker, branches[index].denominator, denominator_level);
        }
        if (runtime.logical_level(branches[index].numerator).remaining !=
            numerator_level.remaining) {
          branches[index].numerator = runtime.mod_switch_to(
              worker, branches[index].numerator, numerator_level);
        }
        branches[index].denominator.set_scale(denominator_scale);
        branches[index].numerator.set_scale(numerator_scale);
      });

  PhantomCiphertext denominator;
  PhantomCiphertext numerator;
  runtime.for_each(
      1, [&](std::size_t, he::gpu::parallel::WorkerContext &worker) {
        denominator = std::move(branches.front().denominator);
        numerator = std::move(branches.front().numerator);
        for (std::size_t index = 1; index < branches.size(); ++index) {
          runtime.add_inplace(
              worker, denominator, branches[index].denominator);
          runtime.add_inplace(worker, numerator, branches[index].numerator);
        }
      });

  return telex::nonlinear::softmax(
      denominator, numerator, runtime, model_params);
}

} // namespace telex::attention
