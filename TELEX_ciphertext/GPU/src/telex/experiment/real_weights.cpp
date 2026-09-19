#include "telex/experiment/real_weights.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace telex::experiment {
namespace {

std::size_t checked_element_count(std::size_t rows, std::size_t columns) {
  if (rows != 0 &&
      columns > std::numeric_limits<std::size_t>::max() / rows) {
    throw std::length_error("float32 tensor element count is too large");
  }
  return rows * columns;
}

} // namespace

FixedFloat32ModelLoader::FixedFloat32ModelLoader(
    std::filesystem::path root, ModelParams model_params)
    : root_(std::move(root)), model_params_(std::move(model_params)) {}

const std::filesystem::path &FixedFloat32ModelLoader::root() const noexcept {
  return root_;
}

const ModelParams &FixedFloat32ModelLoader::model_params() const noexcept {
  return model_params_;
}

std::filesystem::path FixedFloat32ModelLoader::layer_directory(
    std::size_t layer_index) const {
  if (layer_index >= model_params_.num_layers) {
    throw std::out_of_range("target-model layer index is out of range");
  }
  std::ostringstream name;
  name << "layer_" << std::setw(2) << std::setfill('0') << layer_index;
  return root_ / "layers" / name.str();
}

std::vector<double> FixedFloat32ModelLoader::load_vector(
    const std::filesystem::path &path, std::size_t length) const {
  if (length > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::length_error("float32 vector is too large");
  }
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open float32 weight: " + path.string());
  }
  std::vector<float> serialized(length);
  stream.read(reinterpret_cast<char *>(serialized.data()),
              static_cast<std::streamsize>(length * sizeof(float)));
  if (stream.gcount() !=
      static_cast<std::streamsize>(length * sizeof(float))) {
    throw std::runtime_error("float32 weight has the wrong size: " +
                             path.string());
  }
  char trailing{};
  if (stream.read(&trailing, 1)) {
    throw std::runtime_error("float32 weight has trailing data: " +
                             path.string());
  }
  return std::vector<double>(serialized.begin(), serialized.end());
}

Matrix FixedFloat32ModelLoader::load_matrix(
    const std::filesystem::path &path, std::size_t rows,
    std::size_t columns) const {
  auto flat = load_vector(path, checked_element_count(rows, columns));
  Matrix matrix(rows, std::vector<double>(columns));
  for (std::size_t row = 0; row < rows; ++row) {
    auto first = flat.begin() + static_cast<std::ptrdiff_t>(row * columns);
    std::copy_n(first, columns, matrix[row].begin());
  }
  return matrix;
}

TransformerLayerWeights FixedFloat32ModelLoader::load_layer(
    std::size_t layer_index) const {
  const auto directory = layer_directory(layer_index);
  const std::size_t hidden = model_params_.hidden_size;
  const std::size_t intermediate = model_params_.intermediate_size;
  if (model_params_.num_kv_heads != 0 &&
      model_params_.head_size >
          std::numeric_limits<std::size_t>::max() /
              model_params_.num_kv_heads) {
    throw std::length_error("KV projection width is too large");
  }
  const std::size_t kv =
      model_params_.num_kv_heads * model_params_.head_size;

  TransformerLayerWeights weights;
  weights.W_q = load_matrix(directory / "q_proj.f32", hidden, hidden);
  weights.W_k = load_matrix(directory / "k_proj.f32", kv, hidden);
  weights.W_v = load_matrix(directory / "v_proj.f32", kv, hidden);
  weights.W_o = load_matrix(directory / "o_proj.f32", hidden, hidden);
  weights.W_gate =
      load_matrix(directory / "gate_proj.f32", intermediate, hidden);
  weights.W_up =
      load_matrix(directory / "up_proj.f32", intermediate, hidden);
  weights.W_down =
      load_matrix(directory / "down_proj.f32", hidden, intermediate);
  weights.input_norm =
      load_vector(directory / "input_layernorm.f32", hidden);
  weights.post_attn_norm =
      load_vector(directory / "post_attention_layernorm.f32", hidden);
  return weights;
}

std::vector<double> FixedFloat32ModelLoader::load_bot_embedding() const {
  return load_vector(root_ / "bot_embedding.f32",
                     model_params_.hidden_size);
}

PlaintextBridgeWeights
FixedFloat32ModelLoader::load_plaintext_bridge() const {
  const std::size_t hidden = model_params_.hidden_size;
  PlaintextBridgeWeights weights;
  weights.final_norm = load_vector(root_ / "norm.f32", hidden);
  weights.projector_in =
      load_matrix(root_ / "projector_0_weight.f32", hidden, hidden);
  weights.projector_in_bias =
      load_vector(root_ / "projector_0_bias.f32", hidden);
  weights.projector_out =
      load_matrix(root_ / "projector_2_weight.f32", hidden, hidden);
  weights.projector_out_bias =
      load_vector(root_ / "projector_2_bias.f32", hidden);
  weights.projector_norm =
      load_vector(root_ / "projector_norm_weight.f32", hidden);
  weights.projector_norm_bias =
      load_vector(root_ / "projector_norm_bias.f32", hidden);
  return weights;
}

} // namespace telex::experiment
