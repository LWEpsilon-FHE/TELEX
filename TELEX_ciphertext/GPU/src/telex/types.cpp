#include "telex/types.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace telex {
namespace {

std::size_t checked_product(std::size_t left, std::size_t right,
                            const char *name) {
  if (left != 0 &&
      right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::length_error(std::string(name) + " is too large");
  }
  return left * right;
}

void validate_weight_dimensions(const ModelParams &params) {
  if (params.hidden_size == 0 || params.intermediate_size == 0 ||
      params.num_heads == 0 || params.num_kv_heads == 0 ||
      params.head_size == 0) {
    throw std::invalid_argument(
        "model weight dimensions and head counts must be positive");
  }

  const std::size_t query_size =
      checked_product(params.num_heads, params.head_size, "query size");
  if (query_size != params.hidden_size) {
    throw std::invalid_argument(
        "hidden_size must equal num_heads * head_size");
  }
  if (params.num_heads % params.num_kv_heads != 0) {
    throw std::invalid_argument(
        "num_heads must be divisible by num_kv_heads");
  }
}

std::uint64_t mix_mock_index(std::uint64_t value) noexcept {
  value += 0x9E3779B97F4A7C15ULL;
  value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
  return value ^ (value >> 31U);
}

double mock_signed_unit(std::size_t row, std::size_t column,
                        std::uint64_t seed) noexcept {
  constexpr double inverse_two_to_53 =
      1.0 / 9007199254740992.0;
  const std::uint64_t index =
      seed ^
      ((static_cast<std::uint64_t>(row) + 1U) *
       0xD6E8FEB86659FD93ULL) ^
      ((static_cast<std::uint64_t>(column) + 1U) *
       0xA5A3564E27F8862FULL);
  const double unit_interval =
      static_cast<double>(mix_mock_index(index) >> 11U) *
      inverse_two_to_53;
  return 2.0 * unit_interval - 1.0;
}

Matrix make_mock_linear_weight(std::size_t output_size,
                               std::size_t input_size,
                               std::uint64_t seed) {
  Matrix weight(
      output_size, std::vector<double>(input_size, 0.0));

  const double scale =
      std::sqrt(3.0 / static_cast<double>(input_size));
  for (std::size_t output = 0; output < output_size; ++output) {
    for (std::size_t input = 0; input < input_size; ++input) {
      weight[output][input] =
          scale * mock_signed_unit(output, input, seed);
    }
  }
  return weight;
}

std::vector<double> make_mock_norm_weight(std::size_t size,
                                          std::uint64_t seed) {
  std::vector<double> weight(size, 1.0);
  for (std::size_t index = 0; index < size; ++index) {
    weight[index] += 0.01 * mock_signed_unit(index, 0, seed);
  }
  return weight;
}

} // namespace

ModelParams::ModelParams(std::string_view model_name) {
  if (model_name != "LLaMA-3.2-3B" && model_name != "LLaMA-3-8B") {
    throw std::invalid_argument(
        "Unsupported model name: " + std::string(model_name));
  }

  bsz = 256;
  pre_fill_sequence_length = 128;
  rms_norm_eps = 1e-5;
  rope_theta = 500000.0;
  rope_low_freq_factor = 1.0;
  rope_high_freq_factor = 4.0;
  original_max_position_embeddings = 8192;

  if (model_name == "LLaMA-3.2-3B") {
    hidden_size = 3072;
    intermediate_size = 8192;
    num_layers = 28;
    num_heads = 24;
    num_kv_heads = 8;
    head_size = 128;
    vocab_size = 128256;
    max_position_embeddings = 131072;
    rope_scaling_factor = 32.0;
  } else {
    hidden_size = 4096;
    intermediate_size = 14336;
    num_layers = 32;
    num_heads = 32;
    num_kv_heads = 8;
    head_size = 128;
    vocab_size = 128256;
    max_position_embeddings = 8192;
    rope_scaling_factor = 1.0;
  }
  num_col = hidden_size;
}

TransformerLayerWeights::TransformerLayerWeights(
    const ModelParams &params, std::string_view mode) {
  if (mode != "Mock") {
    throw std::invalid_argument(
        "Unsupported weight mode: " + std::string(mode));
  }

  validate_weight_dimensions(params);
  const std::size_t kv_size = checked_product(
      params.num_kv_heads, params.head_size, "KV size");

  W_q = make_mock_linear_weight(
      params.hidden_size, params.hidden_size, 0x5155455259ULL);
  W_k = make_mock_linear_weight(
      kv_size, params.hidden_size, 0x4B4559ULL);
  W_v = make_mock_linear_weight(
      kv_size, params.hidden_size, 0x56414C5545ULL);
  W_o = make_mock_linear_weight(
      params.hidden_size, params.hidden_size, 0x4F5554505554ULL);

  W_gate = make_mock_linear_weight(
      params.intermediate_size, params.hidden_size, 0x47415445ULL);
  W_up = make_mock_linear_weight(
      params.intermediate_size, params.hidden_size, 0x5550ULL);
  W_down = make_mock_linear_weight(
      params.hidden_size, params.intermediate_size, 0x444F574EULL);

  input_norm =
      make_mock_norm_weight(params.hidden_size, 0x494E5055544EULL);
  post_attn_norm =
      make_mock_norm_weight(params.hidden_size, 0x504F53544EULL);
}

ModelWeights::ModelWeights(const ModelParams &params,
                           std::string_view mode) {
  layers.emplace_back(params, mode);
}

} // namespace telex
