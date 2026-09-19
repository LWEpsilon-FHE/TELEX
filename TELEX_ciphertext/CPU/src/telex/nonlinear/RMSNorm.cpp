#include "telex/nonlinear/RMSNorm.hpp"

#include "telex/matrix/RotateMerge.hpp"

#include "he/nonlinear/layer_norm.hpp"
#include "he/timing/plaintext_encode.hpp"

#include <omp.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace telex::nonlinear {
namespace {

struct PackedRmsLayout {
  std::size_t slot_count;
  std::size_t features_per_ciphertext;
};

int thread_count_for(std::size_t work_items) {
  if (omp_in_parallel()) {
    return 1;
  }
  const int useful_threads = static_cast<int>(
      std::min<std::size_t>(work_items,
                            static_cast<std::size_t>(INT_MAX)));
  return std::max(1, std::min(omp_get_max_threads(), useful_threads));
}

PackedRmsLayout validate_packed_rms_input(
    const std::vector<seal::Ciphertext> &enc_x,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const std::vector<double> &norm_weight = {}) {
  if (enc_x.empty()) {
    throw std::invalid_argument("RMSNorm input must not be empty.");
  }

  seal::CKKSEncoder encoder(context);
  const std::size_t slot_count = encoder.slot_count();
  if (model_params.bsz == 0 || slot_count % model_params.bsz != 0) {
    throw std::invalid_argument(
        "CKKS slot count must be divisible by the batch size.");
  }

  const std::size_t features_per_ciphertext =
      slot_count / model_params.bsz;
  if (model_params.hidden_size % features_per_ciphertext != 0 ||
      enc_x.size() !=
          model_params.hidden_size / features_per_ciphertext) {
    throw std::invalid_argument(
        "Packed RMSNorm ciphertext count does not match the hidden size.");
  }
  if (!norm_weight.empty() &&
      norm_weight.size() != model_params.hidden_size) {
    throw std::invalid_argument(
        "Packed RMSNorm weight count must equal hidden_size.");
  }

  const auto input_parms_id = enc_x.front().parms_id();
  const double input_scale = enc_x.front().scale();
  if (!context.get_context_data(input_parms_id)) {
    throw std::invalid_argument(
        "Packed RMSNorm input has an invalid parms_id.");
  }
  for (const auto &ciphertext : enc_x) {
    if (ciphertext.parms_id() != input_parms_id ||
        ciphertext.scale() != input_scale) {
      throw std::invalid_argument(
          "All packed RMSNorm inputs must have the same parms_id and scale.");
    }
  }

  return {slot_count, features_per_ciphertext};
}

} // namespace

// Input X uses one ciphertext per hidden feature. Each feature value is
// repeated at slot = sequence * batch_size + batch.
std::vector<seal::Ciphertext> input_RMSNorm(
    std::vector<seal::Ciphertext> &enc_x,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const std::vector<double> &norm_weight) {
  if (enc_x.empty()) {
    throw std::invalid_argument("RMSNorm input must not be empty.");
  }
  if (enc_x.size() != model_params.hidden_size) {
    throw std::invalid_argument(
        "Pre-RMSNorm ciphertext count must equal hidden_size.");
  }
  if (!norm_weight.empty() &&
      norm_weight.size() != model_params.hidden_size) {
    throw std::invalid_argument(
        "Pre-RMSNorm weight count must equal hidden_size.");
  }

  seal::CKKSEncoder encoder(context);
  seal::Evaluator evaluator(context, encoder);
  const double scale = enc_x.front().scale();

  // Sum x_i^2 first, then perform one lazy relinearization/rescale.
  seal::Ciphertext sum_squared;
  for (std::size_t feature = 0; feature < enc_x.size(); ++feature) {
    seal::Ciphertext squared;
    evaluator.square(enc_x[feature], squared);
    if (feature == 0) {
      sum_squared = std::move(squared);
    } else {
      evaluator.add_inplace(sum_squared, squared);
    }
  }
  evaluator.relinearize_inplace(sum_squared, relin_keys);
  evaluator.rescale_to_next_inplace(sum_squared);
  sum_squared.scale() = scale;

  seal::Plaintext inverse_dimension;
  he::plaintext_encode_timing::encode_plaintext(
      encoder, 1.0 / static_cast<double>(model_params.hidden_size),
      sum_squared.parms_id(), scale, inverse_dimension);
  evaluator.multiply_plain_inplace(sum_squared, inverse_dimension);
  evaluator.rescale_to_next_inplace(sum_squared);
  sum_squared.scale() = scale;

  seal::Plaintext epsilon;
  he::plaintext_encode_timing::encode_plaintext(
      encoder, model_params.rms_norm_eps, sum_squared.parms_id(), scale,
      epsilon);
  evaluator.add_plain_inplace(sum_squared, epsilon);

  seal::Ciphertext inverse_rms =
      he::invert_sqrt(sum_squared, 4, 2, context, relin_keys);
  inverse_rms.scale() = scale;

  std::vector<seal::Ciphertext> output(enc_x.size());
  for (std::size_t feature = 0; feature < enc_x.size(); ++feature) {
    seal::Ciphertext input = enc_x[feature];
    evaluator.mod_switch_to_inplace(input, inverse_rms.parms_id());
    input.scale() = scale;
    evaluator.multiply(input, inverse_rms, output[feature]);
    evaluator.relinearize_inplace(output[feature], relin_keys);
    evaluator.rescale_to_next_inplace(output[feature]);
    output[feature].scale() = scale;

    if (!norm_weight.empty()) {
      seal::Plaintext weight;
      he::plaintext_encode_timing::encode_plaintext(
          encoder, norm_weight[feature], output[feature].parms_id(), scale,
          weight);
      evaluator.multiply_plain_inplace(output[feature], weight);
      evaluator.rescale_to_next_inplace(output[feature]);
      output[feature].scale() = scale;
    }
  }
  return output;
}

seal::Ciphertext compute_packed_inverse_rms(
    const std::vector<seal::Ciphertext> &enc_x,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    std::optional<std::size_t> statistics_chain_index,
    double statistic_alpha) {
  if (!std::isfinite(statistic_alpha) || statistic_alpha <= 0.0) {
    throw std::invalid_argument("RMS statistic alpha must be positive");
  }
  validate_packed_rms_input(enc_x, context, model_params);

  seal::CKKSEncoder encoder(context);
  seal::Evaluator evaluator(context, encoder);
  const auto input_context_data =
      context.get_context_data(enc_x.front().parms_id());
  const std::size_t input_chain_index =
      input_context_data->chain_index();
  const std::size_t target_chain_index =
      statistics_chain_index.value_or(input_chain_index);
  if (target_chain_index > input_chain_index) {
    throw std::invalid_argument(
        "RMSNorm statistics_chain_index cannot be above the input chain "
        "index.");
  }

  auto statistics_context_data = input_context_data;
  while (statistics_context_data &&
         statistics_context_data->chain_index() > target_chain_index) {
    statistics_context_data = statistics_context_data->next_context_data();
  }
  if (!statistics_context_data ||
      statistics_context_data->chain_index() != target_chain_index) {
    throw std::invalid_argument(
        "RMSNorm statistics_chain_index is not present in the modulus "
        "chain.");
  }
  const auto statistics_parms_id = statistics_context_data->parms_id();
  const double scale = enc_x.front().scale();

  // Sum all squared ciphertext blocks. Relinearize before RotateMerge because
  // Galois rotations require a size-2 ciphertext. Only temporary copies are
  // moved to statistics_chain_index; enc_x retains its original level.
  const int thread_count = thread_count_for(enc_x.size());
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
    try {
      thread_encoder.emplace(context);
      thread_evaluator.emplace(context, *thread_encoder);
    } catch (...) {
      errors[thread_index] = std::current_exception();
    }

#pragma omp for schedule(static)
    for (std::ptrdiff_t raw_ciphertext = 0;
         raw_ciphertext < static_cast<std::ptrdiff_t>(enc_x.size());
         ++raw_ciphertext) {
      if (errors[thread_index]) {
        continue;
      }
      try {
        const std::size_t ciphertext =
            static_cast<std::size_t>(raw_ciphertext);
        seal::Ciphertext statistics_input = enc_x[ciphertext];
        if (statistics_input.parms_id() != statistics_parms_id) {
          thread_evaluator->mod_switch_to_inplace(
              statistics_input, statistics_parms_id);
        }
        seal::Ciphertext squared;
        thread_evaluator->square(statistics_input, squared);
        if (partial_initialized[thread_index] == 0) {
          partial_sums[thread_index] = std::move(squared);
          partial_initialized[thread_index] = 1;
        } else {
          thread_evaluator->add_inplace(
              partial_sums[thread_index], squared);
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

  seal::Ciphertext sum_squared;
  bool sum_initialized = false;
  for (std::size_t thread = 0; thread < partial_sums.size(); ++thread) {
    if (partial_initialized[thread] == 0) {
      continue;
    }
    if (!sum_initialized) {
      sum_squared = std::move(partial_sums[thread]);
      sum_initialized = true;
    } else {
      evaluator.add_inplace(sum_squared, partial_sums[thread]);
    }
  }
  if (!sum_initialized) {
    throw std::logic_error("Packed RMSNorm produced no squared terms.");
  }
  evaluator.relinearize_inplace(sum_squared, relin_keys);
  evaluator.rescale_to_next_inplace(sum_squared);
  sum_squared.scale() = scale;
  sum_squared = telex::RotateMerge(
      sum_squared, context, model_params, galois_keys);

  seal::Plaintext inverse_dimension;
  he::plaintext_encode_timing::encode_plaintext(
      encoder, statistic_alpha / static_cast<double>(model_params.hidden_size),
      sum_squared.parms_id(), scale, inverse_dimension);
  evaluator.multiply_plain_inplace(sum_squared, inverse_dimension);
  evaluator.rescale_to_next_inplace(sum_squared);
  sum_squared.scale() = scale;

  seal::Plaintext epsilon;
  he::plaintext_encode_timing::encode_plaintext(
      encoder, statistic_alpha * model_params.rms_norm_eps, sum_squared.parms_id(), scale,
      epsilon);
  evaluator.add_plain_inplace(sum_squared, epsilon);

  seal::Ciphertext inverse_rms =
      he::invert_sqrt(sum_squared, 4, 2, context, relin_keys);
  inverse_rms.scale() = scale;
  return inverse_rms;
}

std::vector<seal::Ciphertext> apply_packed_inverse_rms(
    const std::vector<seal::Ciphertext> &enc_x,
    const seal::Ciphertext &inverse_rms,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const std::vector<double> &norm_weight) {
  const PackedRmsLayout layout = validate_packed_rms_input(
      enc_x, context, model_params, norm_weight);
  const auto inverse_context_data =
      context.get_context_data(inverse_rms.parms_id());
  if (!inverse_context_data) {
    throw std::invalid_argument(
        "Packed inverse RMS has an invalid parms_id.");
  }
  if (inverse_rms.size() != 2 || !std::isfinite(inverse_rms.scale()) ||
      inverse_rms.scale() <= 0.0) {
    throw std::invalid_argument(
        "Packed inverse RMS must be a finite-scale size-2 ciphertext.");
  }
  const auto input_context_data =
      context.get_context_data(enc_x.front().parms_id());
  if (inverse_context_data->chain_index() >
      input_context_data->chain_index()) {
    throw std::invalid_argument(
        "Packed inverse RMS cannot be above the input chain index.");
  }
  const double input_scale = enc_x.front().scale();
  const double relative_scale_error =
      std::abs(input_scale - inverse_rms.scale()) /
      std::max(input_scale, inverse_rms.scale());
  if (!std::isfinite(relative_scale_error) ||
      relative_scale_error > 1.0e-3) {
    throw std::invalid_argument(
        "Packed inverse RMS scale is incompatible with the input scale.");
  }

  const double scale = inverse_rms.scale();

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
    std::vector<double> packed_weight;
    try {
      thread_encoder.emplace(context);
      thread_evaluator.emplace(context, *thread_encoder);
      if (!norm_weight.empty()) {
        packed_weight.resize(layout.slot_count);
      }
    } catch (...) {
      errors[thread_index] = std::current_exception();
    }

#pragma omp for schedule(static)
    for (std::ptrdiff_t raw_ciphertext = 0;
         raw_ciphertext < static_cast<std::ptrdiff_t>(enc_x.size());
         ++raw_ciphertext) {
      if (errors[thread_index]) {
        continue;
      }
      try {
        const std::size_t ciphertext =
            static_cast<std::size_t>(raw_ciphertext);
        seal::Ciphertext input = enc_x[ciphertext];
        thread_evaluator->mod_switch_to_inplace(
            input, inverse_rms.parms_id());
        input.scale() = scale;
        thread_evaluator->multiply(input, inverse_rms, output[ciphertext]);
        thread_evaluator->relinearize_inplace(
            output[ciphertext], relin_keys);
        thread_evaluator->rescale_to_next_inplace(output[ciphertext]);
        output[ciphertext].scale() = scale;

        if (!norm_weight.empty()) {
          std::fill(packed_weight.begin(), packed_weight.end(), 0.0);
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
          seal::Plaintext weight;
          he::plaintext_encode_timing::encode_plaintext(
              *thread_encoder, packed_weight, output[ciphertext].parms_id(),
              scale, weight);
          thread_evaluator->multiply_plain_inplace(
              output[ciphertext], weight);
          thread_evaluator->rescale_to_next_inplace(output[ciphertext]);
          output[ciphertext].scale() = scale;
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
  return output;
}

// Input is row packed: ciphertext = feature / 128 and
// slot = (feature % 128) * batch_size + batch.
std::vector<seal::Ciphertext> post_attn_RMSNorm(
    std::vector<seal::Ciphertext> &enc_att,
    seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys,
    const std::vector<double> &norm_weight) {
  const seal::Ciphertext inverse_rms = compute_packed_inverse_rms(
      enc_att, context, model_params, relin_keys, galois_keys);
  return apply_packed_inverse_rms(
      enc_att, inverse_rms, context, model_params, relin_keys,
      norm_weight);
}

} // namespace telex::nonlinear
