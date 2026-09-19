#include "telex/matrix/VecMatrixMultCache.hpp"

#include <phantom.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace telex::cache {
namespace {

constexpr double kScaleRelativeTolerance = 1.0e-3;

bool scales_close(double left, double right) noexcept {
  return std::isfinite(left) && std::isfinite(right) && left > 0.0 &&
         right > 0.0 &&
         std::abs(left - right) <=
             kScaleRelativeTolerance * std::max(left, right);
}

void validate_ciphertext(const PhantomCiphertext &ciphertext) {
  if (he::gpu::Runtime::native_level(ciphertext) == 0 ||
      !std::isfinite(ciphertext.scale()) || ciphertext.scale() <= 0.0) {
    throw std::invalid_argument(
        "input must be a valid CKKS data-chain ciphertext with a positive "
        "scale");
  }
}

struct InputMetadata {
  he::gpu::LogicalLevel level;
  double scale;
  he::gpu::NativeLevel native_level;
};

InputMetadata validate_inputs(
    const std::vector<PhantomCiphertext> &ciphertexts,
    const he::gpu::Runtime &runtime,
    std::size_t minimum_remaining_levels) {
  if (ciphertexts.empty()) {
    throw std::invalid_argument("ciphertext input vector must not be empty");
  }
  validate_ciphertext(ciphertexts.front());
  const InputMetadata metadata{
      runtime.logical_level(ciphertexts.front()),
      ciphertexts.front().scale(),
      he::gpu::Runtime::native_level(ciphertexts.front())};
  if (metadata.level.remaining < minimum_remaining_levels) {
    throw std::invalid_argument(
        "ciphertext inputs do not have enough remaining levels");
  }
  for (const auto &ciphertext : ciphertexts) {
    validate_ciphertext(ciphertext);
    if (he::gpu::Runtime::native_level(ciphertext) != metadata.native_level ||
        !scales_close(ciphertext.scale(), metadata.scale)) {
      throw std::invalid_argument(
          "all ciphertext inputs must have matching levels and compatible "
          "scales");
    }
  }
  return metadata;
}

void add_term(PhantomCiphertext &sum, bool &initialized,
              PhantomCiphertext term, const he::gpu::Runtime &runtime,
              he::gpu::parallel::WorkerContext &worker) {
  if (!initialized) {
    sum = std::move(term);
    initialized = true;
  } else {
    runtime.add_inplace(worker, sum, term);
  }
}

} // namespace

std::vector<PhantomCiphertext> VecPlainMatrixMultCache_full(
    const std::vector<PhantomCiphertext> &enc_vec,
    const Matrix &weight_matrix,
    const he::gpu::Runtime &runtime) {
  if (weight_matrix.empty() || weight_matrix.front().empty()) {
    throw std::invalid_argument("weight matrix must not be empty");
  }
  const std::size_t input_size = weight_matrix.front().size();
  if (enc_vec.size() != input_size) {
    throw std::invalid_argument(
        "ciphertext input size does not match weight input dimension");
  }
  for (const auto &row : weight_matrix) {
    if (row.size() != input_size) {
      throw std::invalid_argument("weight matrix must be rectangular");
    }
    for (double weight : row) {
      if (!std::isfinite(weight)) {
        throw std::invalid_argument(
            "weight matrix contains a non-finite value");
      }
    }
  }
  const InputMetadata metadata = validate_inputs(enc_vec, runtime, 1);

  std::vector<PhantomCiphertext> output(weight_matrix.size());
  runtime.for_each(
      output.size(),
      [&](std::size_t output_feature,
          he::gpu::parallel::WorkerContext &worker) {
        PhantomCiphertext sum;
        bool initialized = false;
        for (std::size_t input_feature = 0;
             input_feature < input_size; ++input_feature) {
          auto encoded_weight = runtime.encode_constant(
              worker, weight_matrix[output_feature][input_feature],
              metadata.scale, metadata.level);
          auto term = runtime.multiply_plain(
              worker, enc_vec[input_feature], encoded_weight);
          add_term(sum, initialized, std::move(term), runtime, worker);
        }
        if (!initialized) {
          throw std::logic_error(
              "cache matrix multiplication produced no ciphertext terms");
        }
        runtime.rescale_to_next_inplace(worker, sum);
        output[output_feature] = std::move(sum);
      });
  return output;
}

PhantomCiphertext VecCipherMatrixMultCache_single_head(
    std::vector<PhantomCiphertext> &enc_vec,
    std::vector<PhantomCiphertext> &enc_matrix,
    const he::gpu::Runtime &runtime,
    const ModelParams &model_params) {
  if (model_params.head_size == 0 ||
      enc_vec.size() != model_params.head_size ||
      enc_matrix.size() != model_params.head_size) {
    throw std::invalid_argument(
        "query and key cache must each contain head_size ciphertexts");
  }

  const InputMetadata vector_metadata = validate_inputs(enc_vec, runtime, 1);
  const InputMetadata matrix_metadata =
      validate_inputs(enc_matrix, runtime, 1);
  if (vector_metadata.native_level != matrix_metadata.native_level ||
      !scales_close(vector_metadata.scale, matrix_metadata.scale)) {
    throw std::invalid_argument(
        "query and key cache ciphertexts must have matching levels and "
        "compatible scales");
  }

  const std::size_t partial_count =
      std::min(runtime.config().workers, model_params.head_size);
  std::vector<PhantomCiphertext> partial_sums(partial_count);
  runtime.for_each(
      partial_count,
      [&](std::size_t partial_index,
          he::gpu::parallel::WorkerContext &worker) {
        const std::size_t begin =
            model_params.head_size * partial_index / partial_count;
        const std::size_t end =
            model_params.head_size * (partial_index + 1) / partial_count;
        PhantomCiphertext sum;
        bool initialized = false;
        for (std::size_t feature = begin; feature < end; ++feature) {
          auto term = runtime.multiply(
              worker, enc_vec[feature], enc_matrix[feature]);
          add_term(sum, initialized, std::move(term), runtime, worker);
        }
        if (!initialized) {
          throw std::logic_error(
              "cache qK worker received an empty feature range");
        }
        partial_sums[partial_index] = std::move(sum);
      });

  PhantomCiphertext output;
  runtime.for_each(
      1, [&](std::size_t, he::gpu::parallel::WorkerContext &worker) {
        PhantomCiphertext sum = std::move(partial_sums.front());
        for (std::size_t partial = 1; partial < partial_sums.size();
             ++partial) {
          runtime.add_inplace(worker, sum, partial_sums[partial]);
        }
        runtime.relinearize_inplace(worker, sum);
        runtime.rescale_to_next_inplace(worker, sum);
        output = std::move(sum);
      });
  return output;
}

} // namespace telex::cache
