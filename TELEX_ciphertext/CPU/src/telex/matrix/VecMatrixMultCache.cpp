#include "telex/matrix/VecMatrixMultCache.hpp"

#include "he/timing/plaintext_encode.hpp"
#include "telex/matrix/RotateMerge.hpp"

#include <omp.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace telex::cache {

  using namespace seal;
namespace {

int thread_count_for(std::size_t work_items) {
  // The end-to-end attention implementation parallelizes independent query
  // heads.  Do not start (or size scratch space for) a feature-reduction team
  // when this kernel is reached from that outer OpenMP region.
  if (omp_in_parallel()) {
    return 1;
  }
  const int useful_threads = static_cast<int>(
      std::min<std::size_t>(work_items, static_cast<std::size_t>(INT_MAX)));
  return std::max(1, std::min(omp_get_max_threads(), useful_threads));
}

void rethrow_parallel_errors(
    const std::vector<std::exception_ptr> &errors) {
  for (const auto &error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
}

} // namespace

// XW^T with W stored as [out_features][in_features].
// Cache layout: one ciphertext per output feature; each ciphertext preserves
// the input slot layout.
std::vector<seal::Ciphertext> VecPlainMatrixMultCache_full(
    const std::vector<seal::Ciphertext> &enc_vec,
    const Matrix &weight_matrix,
    const seal::SEALContext &context) {
  if (weight_matrix.empty() || weight_matrix.front().empty()) {
    throw std::invalid_argument("Weight matrix must not be empty.");
  }

  const std::size_t output_size = weight_matrix.size();
  const std::size_t input_size = weight_matrix.front().size();
  if (enc_vec.size() != input_size) {
    throw std::invalid_argument(
        "Ciphertext input size does not match weight input dimension.");
  }
  for (const auto &row : weight_matrix) {
    if (row.size() != input_size) {
      throw std::invalid_argument("Weight matrix must be rectangular.");
    }
  }

  std::vector<seal::Ciphertext> output(output_size);
  const int max_threads = std::max(1, omp_get_max_threads());

  if (output_size >= static_cast<std::size_t>(max_threads)) {
    // With enough independent output ciphertexts, parallelizing outputs avoids
    // partial ciphertext buffers and requires no cross-thread reduction.
    const int thread_count = thread_count_for(output_size);
    std::vector<std::exception_ptr> errors(
        static_cast<std::size_t>(thread_count));
#pragma omp parallel num_threads(thread_count)
    {
      const std::size_t thread_index =
          static_cast<std::size_t>(omp_get_thread_num());
      std::optional<seal::CKKSEncoder> encoder;
      std::optional<seal::Evaluator> evaluator;
      try {
        encoder.emplace(context);
        evaluator.emplace(context, *encoder);
      } catch (...) {
        errors[thread_index] = std::current_exception();
      }

#pragma omp for schedule(static)
      for (std::ptrdiff_t output_index = 0;
           output_index < static_cast<std::ptrdiff_t>(output_size);
           ++output_index) {
        if (errors[thread_index]) {
          continue;
        }
        try {
          const std::size_t output_feature =
              static_cast<std::size_t>(output_index);

          for (std::size_t input_feature = 0;
               input_feature < input_size;
               ++input_feature) {
            seal::Plaintext encoded_weight;
            he::plaintext_encode_timing::encode_plaintext(
                *encoder, weight_matrix[output_feature][input_feature],
                enc_vec[input_feature].scale(), encoded_weight);

            seal::Ciphertext product;
            evaluator->multiply_plain(
                enc_vec[input_feature], encoded_weight, product);

            if (input_feature == 0) {
              output[output_feature] = std::move(product);
            } else {
              evaluator->add_inplace(output[output_feature], product);
            }
          }

          evaluator->rescale_to_next_inplace(output[output_feature]);
        } catch (...) {
          errors[thread_index] = std::current_exception();
        }
      }
    }
    rethrow_parallel_errors(errors);
    return output;
  }

  // When there are fewer outputs than available cores, parallelize each
  // input-feature reduction so a small cache test still uses the whole CPU.
  seal::CKKSEncoder encoder(context);
  seal::Evaluator evaluator(context, encoder);
  const int thread_count = thread_count_for(input_size);

  for (std::size_t output_feature = 0;
       output_feature < output_size;
       ++output_feature) {
    std::vector<seal::Ciphertext> partial_sums(
        static_cast<std::size_t>(thread_count));
    std::vector<unsigned char> partial_initialized(
        static_cast<std::size_t>(thread_count), 0);
    std::vector<std::exception_ptr> errors(
        static_cast<std::size_t>(thread_count));

#pragma omp parallel num_threads(thread_count)
    {
      const int thread_id = omp_get_thread_num();
      const std::size_t partial_index =
          static_cast<std::size_t>(thread_id);
      std::optional<seal::CKKSEncoder> thread_encoder;
      std::optional<seal::Evaluator> thread_evaluator;
      try {
        thread_encoder.emplace(context);
        thread_evaluator.emplace(context, *thread_encoder);
      } catch (...) {
        errors[partial_index] = std::current_exception();
      }

#pragma omp for schedule(static)
      for (std::ptrdiff_t input_index = 0;
           input_index < static_cast<std::ptrdiff_t>(input_size);
           ++input_index) {
        if (errors[partial_index]) {
          continue;
        }
        try {
          const std::size_t input_feature =
              static_cast<std::size_t>(input_index);

          seal::Plaintext encoded_weight;
          he::plaintext_encode_timing::encode_plaintext(
              *thread_encoder,
              weight_matrix[output_feature][input_feature],
              enc_vec[input_feature].scale(), encoded_weight);

          seal::Ciphertext product;
          thread_evaluator->multiply_plain(
              enc_vec[input_feature], encoded_weight, product);

          if (partial_initialized[partial_index] == 0) {
            partial_sums[partial_index] = std::move(product);
            partial_initialized[partial_index] = 1;
          } else {
            thread_evaluator->add_inplace(
                partial_sums[partial_index], product);
          }
        } catch (...) {
          errors[partial_index] = std::current_exception();
        }
      }
    }
    rethrow_parallel_errors(errors);

    bool output_initialized = false;
    for (std::size_t thread_index = 0;
         thread_index < partial_sums.size();
         ++thread_index) {
      if (partial_initialized[thread_index] == 0) {
        continue;
      }
      if (!output_initialized) {
        output[output_feature] =
            std::move(partial_sums[thread_index]);
        output_initialized = true;
      } else {
        evaluator.add_inplace(
            output[output_feature], partial_sums[thread_index]);
      }
    }
    if (!output_initialized) {
      throw std::logic_error(
          "Cache matrix multiplication produced no partial results.");
    }

    evaluator.rescale_to_next_inplace(output[output_feature]);
  }

  return output;
}

seal::Ciphertext VecCipherMatrixMultCache_single_head(
    std::vector<seal::Ciphertext> &enc_vec,
    std::vector<seal::Ciphertext> &enc_matrix,
    const seal::SEALContext &context,
    const ModelParams &model_params,
    const seal::RelinKeys &relin_keys) {

    if (model_params.head_size == 0 ||
        enc_vec.size() != model_params.head_size ||
        enc_matrix.size() != model_params.head_size) {
        throw std::invalid_argument(
            "Query and key cache must each contain head_size ciphertexts.");
    }

    CKKSEncoder encoder(context);
    Evaluator evaluator(context, encoder);

    // The target head has 128 independent q_i * K_i products.  Accumulate a
    // size-3 ciphertext per worker and combine the worker partials before the
    // existing lazy relinearization/rescale.  This preserves multiplicative
    // depth while avoiding a 128-ciphertext term array.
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
      CKKSEncoder thread_encoder(context);
      Evaluator thread_evaluator(context, thread_encoder);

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
          seal::Ciphertext product;
          thread_evaluator.multiply(
              enc_vec[feature], enc_matrix[feature], product);
          if (partial_initialized[thread_index] == 0) {
            partial_sums[thread_index] = std::move(product);
            partial_initialized[thread_index] = 1;
          } else {
            thread_evaluator.add_inplace(
                partial_sums[thread_index], product);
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

    seal::Ciphertext output;
    bool output_initialized = false;
    for (std::size_t thread_index = 0;
         thread_index < partial_sums.size(); ++thread_index) {
      if (partial_initialized[thread_index] == 0) {
        continue;
      }
      if (!output_initialized) {
        output = std::move(partial_sums[thread_index]);
        output_initialized = true;
      } else {
        evaluator.add_inplace(output, partial_sums[thread_index]);
      }
    }
    if (!output_initialized) {
      throw std::logic_error(
          "Cache qK reduction produced no partial results.");
    }

    // lazy relinearization and rescale after the complete input-feature reduction.
    evaluator.relinearize_inplace(output, relin_keys);
    evaluator.rescale_to_next_inplace(output);

    return output;
}

} // namespace telex::cache
