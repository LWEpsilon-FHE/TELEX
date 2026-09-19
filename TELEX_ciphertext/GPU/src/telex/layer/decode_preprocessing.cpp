#include "telex/layer/decode_preprocessing.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace telex::layer::decode_preprocessing {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

struct MatrixShape {
  std::size_t rows{};
  std::size_t columns{};
};

MatrixShape validate_matrix(const Matrix &matrix, const char *name) {
  if (matrix.empty()) {
    throw std::invalid_argument(std::string(name) + " must not be empty");
  }
  if (matrix.front().empty()) {
    throw std::invalid_argument(
        std::string(name) + " must have at least one input column");
  }

  const std::size_t columns = matrix.front().size();
  for (std::size_t row = 0; row < matrix.size(); ++row) {
    if (matrix[row].size() != columns) {
      throw std::invalid_argument(
          std::string(name) + " must be rectangular");
    }
    for (double value : matrix[row]) {
      if (!std::isfinite(value)) {
        throw std::invalid_argument(
            std::string(name) + " contains a non-finite value");
      }
    }
  }

  return {matrix.size(), columns};
}

void validate_finite_scalar(double scalar, const char *name) {
  if (!std::isfinite(scalar)) {
    throw std::invalid_argument(
        std::string(name) + " must be finite");
  }
}

void validate_rope_parameters(
    const ModelParams &params,
    std::size_t num_heads,
    const MatrixShape &shape) {
  if (num_heads == 0) {
    throw std::invalid_argument("num_heads must be positive");
  }
  if (params.head_size == 0 || params.head_size % 2 != 0) {
    throw std::invalid_argument(
        "head_size must be positive and even for split-half RoPE");
  }
  if (num_heads > std::numeric_limits<std::size_t>::max() /
                      params.head_size ||
      shape.rows != num_heads * params.head_size) {
    throw std::invalid_argument(
        "projection row count must equal num_heads * head_size");
  }

  validate_finite_scalar(params.rope_theta, "rope_theta");
  validate_finite_scalar(
      params.rope_scaling_factor, "rope_scaling_factor");
  validate_finite_scalar(
      params.rope_low_freq_factor, "rope_low_freq_factor");
  validate_finite_scalar(
      params.rope_high_freq_factor, "rope_high_freq_factor");

  if (params.rope_theta <= 0.0 || params.rope_scaling_factor <= 0.0 ||
      params.rope_low_freq_factor <= 0.0 ||
      params.rope_high_freq_factor <= params.rope_low_freq_factor ||
      params.original_max_position_embeddings == 0) {
    throw std::invalid_argument("invalid Llama 3.x RoPE parameters");
  }
}

double scaled_llama3_frequency(
    double frequency,
    const ModelParams &params) {
  const double original_context =
      static_cast<double>(params.original_max_position_embeddings);
  const double wavelength = 2.0 * kPi / frequency;
  const double low_frequency_wavelength =
      original_context / params.rope_low_freq_factor;
  const double high_frequency_wavelength =
      original_context / params.rope_high_freq_factor;

  if (wavelength < high_frequency_wavelength) {
    return frequency;
  }
  if (wavelength > low_frequency_wavelength) {
    return frequency / params.rope_scaling_factor;
  }

  const double smooth =
      (original_context / wavelength - params.rope_low_freq_factor) /
      (params.rope_high_freq_factor - params.rope_low_freq_factor);
  return (1.0 - smooth) * frequency / params.rope_scaling_factor +
         smooth * frequency;
}

void ensure_finite_result(double value, const char *operation) {
  if (!std::isfinite(value)) {
    throw std::overflow_error(
        std::string(operation) + " produced a non-finite weight");
  }
}

} // namespace

Matrix fuse_rmsnorm_columns(
    const Matrix &weight,
    const std::vector<double> &gamma,
    double scalar) {
  const MatrixShape shape = validate_matrix(weight, "weight");
  if (gamma.size() != shape.columns) {
    throw std::invalid_argument(
        "gamma size must equal the projection input dimension");
  }
  validate_finite_scalar(scalar, "scalar");
  for (double value : gamma) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("gamma contains a non-finite value");
    }
  }

  Matrix fused = weight;
  for (std::size_t output = 0; output < shape.rows; ++output) {
    for (std::size_t input = 0; input < shape.columns; ++input) {
      fused[output][input] *= gamma[input] * scalar;
      ensure_finite_result(fused[output][input], "RMSNorm fusion");
    }
  }
  return fused;
}

Matrix fuse_llama3_rope_rows(
    const Matrix &weight,
    const ModelParams &params,
    std::size_t num_heads,
    std::size_t position) {
  const MatrixShape shape = validate_matrix(weight, "weight");
  validate_rope_parameters(params, num_heads, shape);

  const double position_value = static_cast<double>(position);
  if (!std::isfinite(position_value)) {
    throw std::invalid_argument("position is too large to represent");
  }

  const std::size_t half_head = params.head_size / 2;
  Matrix fused = weight;
  for (std::size_t head = 0; head < num_heads; ++head) {
    const std::size_t head_offset = head * params.head_size;
    for (std::size_t frequency_index = 0;
         frequency_index < half_head;
         ++frequency_index) {
      const double exponent =
          2.0 * static_cast<double>(frequency_index) /
          static_cast<double>(params.head_size);
      const double frequency = std::pow(params.rope_theta, -exponent);
      const double scaled_frequency =
          scaled_llama3_frequency(frequency, params);
      const double angle = position_value * scaled_frequency;
      const double cosine = std::cos(angle);
      const double sine = std::sin(angle);

      const std::size_t first_row = head_offset + frequency_index;
      const std::size_t second_row = first_row + half_head;
      for (std::size_t input = 0; input < shape.columns; ++input) {
        const double first = weight[first_row][input];
        const double second = weight[second_row][input];
        fused[first_row][input] = cosine * first - sine * second;
        fused[second_row][input] = sine * first + cosine * second;
        ensure_finite_result(fused[first_row][input], "RoPE fusion");
        ensure_finite_result(fused[second_row][input], "RoPE fusion");
      }
    }
  }
  return fused;
}

FusedQKProjectionWeights fuse_rmsnorm_and_rope_qk(
    const Matrix &query_weight,
    const Matrix &key_weight,
    const std::vector<double> &gamma,
    const ModelParams &params,
    std::size_t position,
    double query_scalar,
    double key_scalar) {
  Matrix query =
      fuse_rmsnorm_columns(query_weight, gamma, query_scalar);
  Matrix key = fuse_rmsnorm_columns(key_weight, gamma, key_scalar);

  return {
      fuse_llama3_rope_rows(
          query, params, params.num_heads, position),
      fuse_llama3_rope_rows(
          key, params, params.num_kv_heads, position),
  };
}

} // namespace telex::layer::decode_preprocessing
