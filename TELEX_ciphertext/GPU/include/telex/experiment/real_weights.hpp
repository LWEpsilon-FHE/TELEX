#pragma once

#include "telex/experiment/plaintext_bridge.hpp"
#include "telex/types.hpp"

#include <cstddef>
#include <filesystem>
#include <vector>

namespace telex::experiment {

class FixedFloat32ModelLoader {
public:
  FixedFloat32ModelLoader(std::filesystem::path root,
                          ModelParams model_params);

  [[nodiscard]] TransformerLayerWeights load_layer(
      std::size_t layer_index) const;
  [[nodiscard]] std::vector<double> load_bot_embedding() const;
  [[nodiscard]] PlaintextBridgeWeights load_plaintext_bridge() const;

  [[nodiscard]] const std::filesystem::path &root() const noexcept;
  [[nodiscard]] const ModelParams &model_params() const noexcept;

private:
  [[nodiscard]] std::vector<double> load_vector(
      const std::filesystem::path &path, std::size_t length) const;
  [[nodiscard]] Matrix load_matrix(const std::filesystem::path &path,
                                   std::size_t rows,
                                   std::size_t columns) const;
  [[nodiscard]] std::filesystem::path layer_directory(
      std::size_t layer_index) const;

  std::filesystem::path root_;
  ModelParams model_params_;
};

} // namespace telex::experiment
