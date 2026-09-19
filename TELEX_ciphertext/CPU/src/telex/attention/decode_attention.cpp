#include "telex/attention/decode_attention.hpp"

#include "he/nonlinear/softmax.hpp"
#include "he/timing/plaintext_encode.hpp"

#include "telex/matrix/RotateMerge.hpp"
#include "telex/matrix/VecMatrixMult.hpp"
#include "telex/matrix/VecMatrixMultCache.hpp"
#include "telex/nonlinear/softmax.hpp"

#include <omp.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <vector>

namespace telex::attention {
namespace {

constexpr double kScaleRelativeTolerance = 1.0e-3;

int thread_count_for(std::size_t work_items) {
  // Attention heads are the preferred unit of parallelism in the complete
  // decode path.  If a caller is already scheduling independent heads in an
  // OpenMP team, keep the feature-level kernels serial.  Besides avoiding
  // oversubscription when nested OpenMP is enabled, this prevents every head
  // from allocating omp_get_max_threads() large ciphertext partials.
  if (omp_in_parallel()) {
    return 1;
  }
  const int useful_threads = static_cast<int>(
      std::min<std::size_t>(work_items,
                            static_cast<std::size_t>(INT_MAX)));
  return std::max(1, std::min(omp_get_max_threads(), useful_threads));
}

std::size_t chain_index(const seal::Ciphertext &ciphertext,
                        const seal::SEALContext &context) {
  const auto context_data =
      context.get_context_data(ciphertext.parms_id());
  if (!context_data) {
    throw std::invalid_argument(
        "Ciphertext parms_id does not belong to the supplied context.");
  }
  return context_data->chain_index();
}

bool scales_close(double lhs, double rhs) {
  if (!std::isfinite(lhs) || !std::isfinite(rhs) || lhs <= 0.0 ||
      rhs <= 0.0) {
    return false;
  }
  return std::abs(lhs - rhs) <=
         kScaleRelativeTolerance * std::max(lhs, rhs);
}

void normalize_vector_scale(std::vector<seal::Ciphertext> &ciphertexts,
                            double scale) {
  for (auto &ciphertext : ciphertexts) {
    if (!scales_close(ciphertext.scale(), scale)) {
      throw std::invalid_argument(
          "Ciphertexts that are accumulated must have compatible scales.");
    }
    ciphertext.scale() = scale;
  }
}

seal::parms_id_type lowest_parms_id(
    const std::vector<seal::Ciphertext> &lhs,
    const std::vector<seal::Ciphertext> &rhs,
    const seal::SEALContext &context) {
  if (lhs.empty() || rhs.empty()) {
    throw std::invalid_argument("Ciphertext vectors must not be empty.");
  }

  seal::parms_id_type target = lhs.front().parms_id();
  std::size_t target_chain = chain_index(lhs.front(), context);
  auto consider = [&](const seal::Ciphertext &ciphertext) {
    const std::size_t candidate_chain = chain_index(ciphertext, context);
    if (candidate_chain < target_chain) {
      target = ciphertext.parms_id();
      target_chain = candidate_chain;
    }
  };
  for (const auto &ciphertext : lhs) {
    consider(ciphertext);
  }
  for (const auto &ciphertext : rhs) {
    consider(ciphertext);
  }
  return target;
}

seal::parms_id_type lowest_parms_id(
    const seal::Ciphertext &lhs,
    const std::vector<seal::Ciphertext> &rhs,
    const seal::SEALContext &context) {
  if (rhs.empty()) {
    throw std::invalid_argument("Ciphertext vector must not be empty.");
  }

  seal::parms_id_type target = lhs.parms_id();
  std::size_t target_chain = chain_index(lhs, context);
  for (const auto &ciphertext : rhs) {
    const std::size_t candidate_chain = chain_index(ciphertext, context);
    if (candidate_chain < target_chain) {
      target = ciphertext.parms_id();
      target_chain = candidate_chain;
    }
  }
  return target;
}

void mod_switch_to(std::vector<seal::Ciphertext> &ciphertexts,
                   const seal::parms_id_type &parms_id,
                   const seal::SEALContext &context) {
  seal::CKKSEncoder encoder(context);
  seal::Evaluator evaluator(context, encoder);
  for (auto &ciphertext : ciphertexts) {
    if (ciphertext.parms_id() != parms_id) {
      evaluator.mod_switch_to_inplace(ciphertext, parms_id);
    }
  }
}

void align_for_add(seal::Ciphertext &lhs, seal::Ciphertext &rhs,
                   const seal::SEALContext &context) {
  seal::CKKSEncoder encoder(context);
  seal::Evaluator evaluator(context, encoder);
  const std::size_t lhs_chain = chain_index(lhs, context);
  const std::size_t rhs_chain = chain_index(rhs, context);
  if (lhs_chain > rhs_chain) {
    evaluator.mod_switch_to_inplace(lhs, rhs.parms_id());
  } else if (rhs_chain > lhs_chain) {
    evaluator.mod_switch_to_inplace(rhs, lhs.parms_id());
  } else if (lhs.parms_id() != rhs.parms_id()) {
    throw std::invalid_argument(
        "Ciphertexts at the same chain index have different parms_id values.");
  }

  if (!scales_close(lhs.scale(), rhs.scale())) {
    throw std::invalid_argument(
        "Attention branches have incompatible CKKS scales.");
  }
  rhs.scale() = lhs.scale();
}

void validate_head_layout(const ModelParams &model_params,
                          std::size_t slot_count) {
  if (model_params.bsz == 0 || slot_count % model_params.bsz != 0) {
    throw std::invalid_argument(
        "CKKS slot count must be divisible by batch size.");
  }
  if (slot_count / model_params.bsz != model_params.head_size) {
    throw std::invalid_argument(
        "Decode attention requires one slot block per head feature.");
  }
}

void add_score_bias(seal::Ciphertext &score,
                    const std::vector<double> &score_bias,
                    const seal::SEALContext &context) {
  if (score_bias.empty()) {
    return;
  }

  seal::CKKSEncoder encoder(context);
  if (score_bias.size() != encoder.slot_count()) {
    throw std::invalid_argument(
        "Score bias must be empty or contain exactly one value per CKKS slot.");
  }
  if (!std::all_of(score_bias.begin(), score_bias.end(),
                   [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument("Score bias values must be finite.");
  }

  seal::Plaintext encoded_bias;
  he::plaintext_encode_timing::encode_plaintext(
      encoder, score_bias, score.parms_id(), score.scale(), encoded_bias);
  seal::Evaluator evaluator(context, encoder);
  evaluator.add_plain_inplace(score, encoded_bias);
}

} // namespace

std::vector<seal::Ciphertext> expand_query_head(
    const seal::Ciphertext &packed_query_head,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::GaloisKeys &galois_keys) {
  seal::CKKSEncoder encoder(context);
  const std::size_t slot_count = encoder.slot_count();
  validate_head_layout(model_params, slot_count);
  if (packed_query_head.size() != 2) {
    throw std::invalid_argument(
        "Packed query must be a relinearized size-2 ciphertext.");
  }
  const auto input_context_data =
      context.get_context_data(packed_query_head.parms_id());
  if (!input_context_data || input_context_data->chain_index() < 1) {
    throw std::invalid_argument(
        "Packed query needs one level for feature expansion.");
  }

  const double input_scale = packed_query_head.scale();
  const int thread_count = thread_count_for(model_params.head_size);
  std::vector<seal::Ciphertext> expanded(model_params.head_size);
  std::vector<std::exception_ptr> errors(
      static_cast<std::size_t>(thread_count));

#pragma omp parallel num_threads(thread_count)
  {
    const std::size_t thread_index =
        static_cast<std::size_t>(omp_get_thread_num());
    std::optional<seal::CKKSEncoder> thread_encoder;
    std::optional<seal::Evaluator> thread_evaluator;
    std::vector<double> mask;
    try {
      thread_encoder.emplace(context);
      thread_evaluator.emplace(context, *thread_encoder);
      mask.assign(slot_count, 0.0);
    } catch (...) {
      errors[thread_index] = std::current_exception();
    }

#pragma omp for schedule(static)
    for (std::ptrdiff_t raw_feature = 0;
         raw_feature <
         static_cast<std::ptrdiff_t>(model_params.head_size);
         ++raw_feature) {
      if (errors[thread_index]) {
        continue;
      }
      try {
        const std::size_t feature =
            static_cast<std::size_t>(raw_feature);
        std::fill(mask.begin(), mask.end(), 0.0);
        const std::size_t feature_begin = feature * model_params.bsz;
        std::fill_n(mask.begin() +
                        static_cast<std::ptrdiff_t>(feature_begin),
                    model_params.bsz, 1.0);

        seal::Plaintext encoded_mask;
        he::plaintext_encode_timing::encode_plaintext(
            *thread_encoder, mask, packed_query_head.parms_id(), input_scale,
            encoded_mask);
        seal::Ciphertext isolated;
        thread_evaluator->multiply_plain(packed_query_head, encoded_mask,
                                         isolated);
        thread_evaluator->rescale_to_next_inplace(isolated);
        isolated.scale() = input_scale;
        expanded[feature] = RotateMerge(
            isolated, context, model_params, galois_keys);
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
  return expanded;
}

DecodeAttentionBranch cache_branch(
    const std::vector<seal::Ciphertext> &expanded_query_head,
    const std::vector<seal::Ciphertext> &key_cache_head,
    const std::vector<seal::Ciphertext> &value_cache_head,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    const std::vector<double> &score_bias, double exponential_root_scale) {
  seal::CKKSEncoder encoder(context);
  const std::size_t slot_count = encoder.slot_count();
  validate_head_layout(model_params, slot_count);
  if (expanded_query_head.size() != model_params.head_size ||
      key_cache_head.size() != model_params.head_size ||
      value_cache_head.size() != model_params.head_size) {
    throw std::invalid_argument(
        "Query, key cache, and value cache must each contain head_size ciphertexts.");
  }

  std::vector<seal::Ciphertext> query = expanded_query_head;
  std::vector<seal::Ciphertext> key = key_cache_head;
  normalize_vector_scale(query, query.front().scale());
  normalize_vector_scale(key, key.front().scale());
  const seal::parms_id_type score_parms =
      lowest_parms_id(query, key, context);
  mod_switch_to(query, score_parms, context);
  mod_switch_to(key, score_parms, context);

  seal::Ciphertext score =
      telex::cache::VecCipherMatrixMultCache_single_head(
          query, key, context, model_params, relin_keys);
  add_score_bias(score, score_bias, context);
  seal::Ciphertext exp_score = he::exp(score, context, relin_keys, exponential_root_scale);

  std::vector<seal::Ciphertext> value = value_cache_head;
  normalize_vector_scale(value, value.front().scale());
  const seal::parms_id_type value_parms =
      lowest_parms_id(exp_score, value, context);
  seal::Evaluator evaluator(context, encoder);
  if (exp_score.parms_id() != value_parms) {
    evaluator.mod_switch_to_inplace(exp_score, value_parms);
  }
  mod_switch_to(value, value_parms, context);
  if (!scales_close(exp_score.scale(), value.front().scale())) {
    throw std::invalid_argument(
        "Exponential score and value cache scales are incompatible.");
  }
  normalize_vector_scale(value, exp_score.scale());

  const double result_scale = exp_score.scale();
  const int thread_count = thread_count_for(model_params.head_size);
  std::vector<seal::Ciphertext> partial_sums(
      static_cast<std::size_t>(thread_count));
  std::vector<unsigned char> partial_initialized(
      static_cast<std::size_t>(thread_count), 0);
  std::vector<std::exception_ptr> errors(
      static_cast<std::size_t>(thread_count));

#pragma omp parallel num_threads(thread_count)
  {
    const std::size_t thread_index =
        static_cast<std::size_t>(omp_get_thread_num());
    std::optional<seal::CKKSEncoder> thread_encoder;
    std::optional<seal::Evaluator> thread_evaluator;
    std::vector<double> mask;
    try {
      thread_encoder.emplace(context);
      thread_evaluator.emplace(context, *thread_encoder);
      mask.assign(slot_count, 0.0);
    } catch (...) {
      errors[thread_index] = std::current_exception();
    }

#pragma omp for schedule(static)
    for (std::ptrdiff_t raw_feature = 0;
         raw_feature <
         static_cast<std::ptrdiff_t>(model_params.head_size);
         ++raw_feature) {
      if (errors[thread_index]) {
        continue;
      }
      try {
        const std::size_t feature =
            static_cast<std::size_t>(raw_feature);
        seal::Ciphertext weighted;
        thread_evaluator->multiply(exp_score, value[feature], weighted);
        thread_evaluator->relinearize_inplace(weighted, relin_keys);
        thread_evaluator->rescale_to_next_inplace(weighted);
        weighted.scale() = result_scale;
        weighted = RotateMerge(
            weighted, context, model_params, galois_keys);

        std::fill(mask.begin(), mask.end(), 0.0);
        const std::size_t feature_begin = feature * model_params.bsz;
        std::fill_n(mask.begin() +
                        static_cast<std::ptrdiff_t>(feature_begin),
                    model_params.bsz, 1.0);
        seal::Plaintext encoded_mask;
        he::plaintext_encode_timing::encode_plaintext(
            *thread_encoder, mask, weighted.parms_id(), result_scale,
            encoded_mask);
        thread_evaluator->multiply_plain_inplace(weighted, encoded_mask);

        if (partial_initialized[thread_index] == 0) {
          partial_sums[thread_index] = std::move(weighted);
          partial_initialized[thread_index] = 1;
        } else {
          thread_evaluator->add_inplace(partial_sums[thread_index],
                                        weighted);
        }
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

  seal::Ciphertext numerator;
  bool numerator_initialized = false;
  for (std::size_t thread = 0; thread < partial_sums.size(); ++thread) {
    if (partial_initialized[thread] == 0) {
      continue;
    }
    if (!numerator_initialized) {
      numerator = std::move(partial_sums[thread]);
      numerator_initialized = true;
    } else {
      evaluator.add_inplace(numerator, partial_sums[thread]);
    }
  }
  if (!numerator_initialized) {
    throw std::logic_error(
        "Cache attention produced no weighted-value terms.");
  }
  evaluator.rescale_to_next_inplace(numerator);
  numerator.scale() = result_scale;

  DecodeAttentionBranch result;
  result.denominator = RotateMerge(
      exp_score, context, model_params, galois_keys);
  result.numerator = std::move(numerator);
  return result;
}

DecodeAttentionBranch vector_branch(
    const seal::Ciphertext &packed_query_head,
    const seal::Ciphertext &packed_key_head,
    const seal::Ciphertext &packed_value_head,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    const std::vector<double> &score_bias, double exponential_root_scale) {
  seal::CKKSEncoder encoder(context);
  validate_head_layout(model_params, encoder.slot_count());

  seal::Ciphertext query = packed_query_head;
  seal::Ciphertext key = packed_key_head;
  seal::Evaluator evaluator(context, encoder);
  const std::size_t query_chain = chain_index(query, context);
  const std::size_t key_chain = chain_index(key, context);
  if (query_chain > key_chain) {
    evaluator.mod_switch_to_inplace(query, key.parms_id());
  } else if (key_chain > query_chain) {
    evaluator.mod_switch_to_inplace(key, query.parms_id());
  } else if (query.parms_id() != key.parms_id()) {
    throw std::invalid_argument(
        "Packed query and key have incompatible parms_id values.");
  }
  if (!scales_close(query.scale(), key.scale())) {
    throw std::invalid_argument(
        "Packed query and key scales are incompatible.");
  }
  key.scale() = query.scale();

  seal::Ciphertext score =
      telex::vector::VecCipherVectorMult_single_head(
          query, key, context, model_params, relin_keys, galois_keys);
  add_score_bias(score, score_bias, context);
  seal::Ciphertext exp_score = he::exp(score, context, relin_keys, exponential_root_scale);

  seal::Ciphertext value = packed_value_head;
  const std::size_t exp_chain = chain_index(exp_score, context);
  const std::size_t value_chain = chain_index(value, context);
  if (exp_chain > value_chain) {
    evaluator.mod_switch_to_inplace(exp_score, value.parms_id());
  } else if (value_chain > exp_chain) {
    evaluator.mod_switch_to_inplace(value, exp_score.parms_id());
  } else if (exp_score.parms_id() != value.parms_id()) {
    throw std::invalid_argument(
        "Exponential score and packed value have incompatible parms_id values.");
  }
  if (!scales_close(exp_score.scale(), value.scale())) {
    throw std::invalid_argument(
        "Exponential score and packed value scales are incompatible.");
  }
  value.scale() = exp_score.scale();

  seal::Ciphertext numerator;
  evaluator.multiply(exp_score, value, numerator);
  evaluator.relinearize_inplace(numerator, relin_keys);
  evaluator.rescale_to_next_inplace(numerator);
  numerator.scale() = exp_score.scale();

  return DecodeAttentionBranch{
      std::move(exp_score), std::move(numerator)};
}

seal::Ciphertext merge_normalize(
    DecodeAttentionBranch cache,
    DecodeAttentionBranch current,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys) {
  std::vector<DecodeAttentionBranch> branches;
  branches.reserve(2);
  branches.push_back(std::move(cache));
  branches.push_back(std::move(current));
  return merge_normalize(
      std::move(branches), context, model_params, relin_keys);
}

seal::Ciphertext merge_normalize(
    std::vector<DecodeAttentionBranch> branches,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys) {
  if (branches.empty()) {
    throw std::invalid_argument(
        "At least one attention branch is required for normalization.");
  }

  seal::CKKSEncoder encoder(context);
  seal::Evaluator evaluator(context, encoder);
  seal::Ciphertext denominator =
      std::move(branches.front().denominator);
  seal::Ciphertext numerator = std::move(branches.front().numerator);
  for (std::size_t index = 1; index < branches.size(); ++index) {
    align_for_add(
        denominator, branches[index].denominator, context);
    align_for_add(numerator, branches[index].numerator, context);
    evaluator.add_inplace(denominator, branches[index].denominator);
    evaluator.add_inplace(numerator, branches[index].numerator);
  }

  return telex::nonlinear::softmax(
      denominator, numerator, context, model_params, relin_keys);
}

} // namespace telex::attention
