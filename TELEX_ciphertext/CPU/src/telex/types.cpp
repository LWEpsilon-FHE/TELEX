#include "telex/types.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace telex {
namespace {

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

  // Uniform samples in [-sqrt(3 / input_size), sqrt(3 / input_size)]
  // have variance 1 / input_size. This keeps later module outputs bounded
  // while preserving an asymmetric [out][in] pattern for layout tests.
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
    // Keep RMSNorm weights close to their usual identity initialization while
    // making feature-order mistakes visible.
    weight[index] += 0.01 * mock_signed_unit(index, 0, seed);
  }
  return weight;
}

} // namespace

ModelParams::ModelParams(std::string_view model_name) {
  if (model_name != "LLaMA-3.2-3B") {
    throw std::invalid_argument(
        "Unsupported model name: " + std::string(model_name));
  }

  bsz = 256;
  pre_fill_sequence_length = 128;

  hidden_size = 3072;
  num_col = hidden_size;
  intermediate_size = 8192;
  num_layers = 28;

  num_heads = 24;
  num_kv_heads = 8;
  head_size = 128;

  vocab_size = 128256;
  max_position_embeddings = 131072;

  rms_norm_eps = 1e-5;
  rope_theta = 500000.0;

  rope_scaling_factor = 32.0;
  rope_low_freq_factor = 1.0;
  rope_high_freq_factor = 4.0;
  original_max_position_embeddings = 8192;
}

TransformerLayerWeights::TransformerLayerWeights(
    const ModelParams &params, std::string_view mode) {
  if (mode != "Mock") {
    throw std::invalid_argument(
        "Unsupported weight mode: " + std::string(mode));
  }

  const std::size_t kv_size = params.num_kv_heads * params.head_size;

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
