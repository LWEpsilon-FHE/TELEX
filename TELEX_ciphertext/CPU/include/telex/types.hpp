#pragma once

#include "he/types.hpp"

#include <cstddef>
#include <string_view>
#include <vector>

namespace telex {

using Tensor3D = he::Tensor3D;
using Matrix = std::vector<std::vector<double>>;

struct ModelParams {
    // ----- runtime parameters -----
    std::size_t bsz{};
    std::size_t pre_fill_sequence_length{};
    std::size_t num_col{};

    // ----- model architecture -----
    std::size_t hidden_size{};
    std::size_t intermediate_size{};
    std::size_t num_layers{};

    std::size_t num_heads{};
    std::size_t num_kv_heads{};
    std::size_t head_size{};

    std::size_t vocab_size{};
    std::size_t max_position_embeddings{};

    // ----- normalization / RoPE -----
    double rms_norm_eps{};
    double rope_theta{};

    // Llama 3.x RoPE scaling
    double rope_scaling_factor{};
    double rope_low_freq_factor{};
    double rope_high_freq_factor{};
    std::size_t original_max_position_embeddings{};

    explicit ModelParams(std::string_view model_name);
};

struct TransformerLayerWeights {
    // Attention
    Matrix W_q;       // [3072, 3072]
    Matrix W_k;       // [1024, 3072]
    Matrix W_v;       // [1024, 3072]
    Matrix W_o;       // [3072, 3072]

    // SwiGLU MLP
    Matrix W_gate;    // [8192, 3072]
    Matrix W_up;      // [8192, 3072]
    Matrix W_down;    // [3072, 8192]

    // RMSNorm
    std::vector<double> input_norm;      // [3072]
    std::vector<double> post_attn_norm;  // [3072]

    TransformerLayerWeights(
        const ModelParams &params,
        std::string_view mode);
};

struct ModelWeights {
    // Mock mode initializes one layer with deterministic, non-uniform weights
    // for single-layer development and layout verification.
    std::vector<TransformerLayerWeights> layers;

    ModelWeights(
        const ModelParams &params,
        std::string_view mode);
};

} // namespace telex
