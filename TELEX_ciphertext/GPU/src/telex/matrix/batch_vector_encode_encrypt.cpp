#include "telex/matrix/batch_vector_encode_encrypt.hpp"

#include <phantom.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace telex {
namespace {

std::size_t checked_product(std::size_t left, std::size_t right,
                            const char *description) {
  if (left != 0 &&
      right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::length_error(std::string(description) + " is too large");
  }
  return left * right;
}

void validate_scale(double scale) {
  if (!std::isfinite(scale) || scale <= 0.0) {
    throw std::invalid_argument("scale must be finite and positive");
  }
}

std::size_t validate_matrix(const Matrix &input,
                            std::size_t expected_rows,
                            std::size_t expected_columns) {
  if (expected_rows == 0 || expected_columns == 0) {
    throw std::invalid_argument("matrix dimensions must be positive");
  }
  if (input.size() != expected_rows) {
    throw std::invalid_argument("input row count does not match batch size");
  }
  for (const auto &row : input) {
    if (row.size() != expected_columns) {
      throw std::invalid_argument(
          "input must be rectangular with the requested column count");
    }
    for (double value : row) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument("input contains a non-finite value");
      }
    }
  }
  return expected_columns;
}

std::size_t validate_sequence_matrix(const Matrix &input) {
  if (input.empty() || input.front().empty()) {
    throw std::invalid_argument("input matrix must not be empty");
  }
  return validate_matrix(input, input.size(), input.front().size());
}

} // namespace

std::vector<PhantomCiphertext> batch_vector_encode_encrypt_feature(
    const Matrix &input,
    const he::gpu::Runtime &runtime,
    double scale,
    std::size_t bsz,
    std::size_t pre_fill_sequence_length,
    std::size_t num_col,
    he::gpu::LogicalLevel level) {
  validate_scale(scale);
  validate_matrix(input, bsz, num_col);
  if (pre_fill_sequence_length == 0) {
    throw std::invalid_argument(
        "pre_fill_sequence_length must be positive");
  }

  const std::size_t packed_values = checked_product(
      bsz, pre_fill_sequence_length,
      "bsz * pre_fill_sequence_length");
  const std::size_t slot_count = runtime.slot_count();
  if (packed_values > slot_count) {
    throw std::invalid_argument(
        "bsz * pre_fill_sequence_length exceeds CKKS slot count");
  }

  std::vector<PhantomCiphertext> output(num_col);
  runtime.for_each(num_col, [&](std::size_t feature,
                                he::gpu::parallel::WorkerContext &worker) {
    std::vector<double> packed(slot_count, 0.0);
    for (std::size_t sequence = 0;
         sequence < pre_fill_sequence_length; ++sequence) {
      for (std::size_t batch = 0; batch < bsz; ++batch) {
        packed[sequence * bsz + batch] = input[batch][feature];
      }
    }
    auto plain = runtime.encode(worker, packed, scale, level);
    output[feature] = runtime.encrypt(worker, plain);
  });
  return output;
}

std::vector<PhantomCiphertext> batch_vector_encode_encrypt_sequence(
    const Matrix &input,
    const he::gpu::Runtime &runtime,
    double scale,
    he::gpu::LogicalLevel level) {
  validate_scale(scale);
  const std::size_t columns = validate_sequence_matrix(input);
  const std::size_t bsz = input.size();
  const std::size_t slot_count = runtime.slot_count();
  if (bsz > slot_count) {
    throw std::invalid_argument("batch size exceeds CKKS slot count");
  }

  const std::size_t capacity_per_ciphertext = slot_count / bsz;
  if (capacity_per_ciphertext == 0) {
    throw std::invalid_argument(
        "CKKS slot count cannot hold one feature for the full batch");
  }
  const std::size_t ciphertext_count =
      1 + (columns - 1) / capacity_per_ciphertext;

  std::vector<PhantomCiphertext> output(ciphertext_count);
  runtime.for_each(
      ciphertext_count,
      [&](std::size_t ciphertext_index,
          he::gpu::parallel::WorkerContext &worker) {
        std::vector<double> packed(slot_count, 0.0);
        const std::size_t first_column =
            ciphertext_index * capacity_per_ciphertext;
        const std::size_t columns_here = std::min(
            capacity_per_ciphertext, columns - first_column);
        for (std::size_t feature = 0; feature < columns_here; ++feature) {
          for (std::size_t batch = 0; batch < bsz; ++batch) {
            packed[feature * bsz + batch] =
                input[batch][first_column + feature];
          }
        }
        auto plain = runtime.encode(worker, packed, scale, level);
        output[ciphertext_index] = runtime.encrypt(worker, plain);
      });
  return output;
}

std::vector<double> batch_matrix_encode(
    const std::vector<double> &input,
    std::size_t bsz) {
  if (bsz == 0) {
    throw std::invalid_argument("batch size must be positive");
  }
  const std::size_t output_size =
      checked_product(input.size(), bsz, "batched matrix encoding");
  std::vector<double> output(output_size, 0.0);
  for (std::size_t feature = 0; feature < input.size(); ++feature) {
    if (!std::isfinite(input[feature])) {
      throw std::invalid_argument("input contains a non-finite value");
    }
    for (std::size_t batch = 0; batch < bsz; ++batch) {
      output[feature * bsz + batch] = input[feature];
    }
  }
  return output;
}

} // namespace telex
