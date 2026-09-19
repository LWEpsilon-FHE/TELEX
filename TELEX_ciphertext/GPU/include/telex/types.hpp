#pragma once

#include "he/types.hpp"

#include <cstddef>
#include <string_view>
#include <vector>

namespace telex {

using Tensor3D = he::Tensor3D;
using Matrix = std::vector<std::vector<double>>;

struct ModelParams {
    std::size_t bsz{};
    std::size_t pre_fill_sequence_length{};
    std::size_t num_col{};

    std::size_t hidden_size{};
    std::size_t intermediate_size{};
    std::size_t num_layers{};

    std::size_t num_heads{};
    std::size_t num_kv_heads{};
    std::size_t head_size{};

    std::size_t vocab_size{};
    std::size_t max_position_embeddings{};

    double rms_norm_eps{};
    double rope_theta{};

    double rope_scaling_factor{};
    double rope_low_freq_factor{};
    double rope_high_freq_factor{};
    std::size_t original_max_position_embeddings{};

    explicit ModelParams(std::string_view model_name);
};

struct TransformerLayerWeights {
    Matrix W_q;       // [hidden_size, hidden_size]
    Matrix W_k;       // [num_kv_heads * head_size, hidden_size]
    Matrix W_v;       // [num_kv_heads * head_size, hidden_size]
    Matrix W_o;       // [hidden_size, hidden_size]

    Matrix W_gate;    // [intermediate_size, hidden_size]
    Matrix W_up;      // [intermediate_size, hidden_size]
    Matrix W_down;    // [hidden_size, intermediate_size]

    std::vector<double> input_norm;      // [hidden_size]
    std::vector<double> post_attn_norm;  // [hidden_size]

    TransformerLayerWeights() = default;

    TransformerLayerWeights(
        const ModelParams &params,
        std::string_view mode);
};

struct ModelWeights {
    std::vector<TransformerLayerWeights> layers;

    ModelWeights(
        const ModelParams &params,
        std::string_view mode);
};

} // namespace telex
