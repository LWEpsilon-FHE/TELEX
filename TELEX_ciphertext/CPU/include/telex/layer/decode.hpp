#pragma once

#include "telex/layer/bootstrap_adapter.hpp"
#include "telex/matrix/VecMatrixMult.hpp"
#include "telex/nonlinear/silu.hpp"

#include <array>
#include <memory>
#include <vector>

namespace telex::layer {

struct DecodeScaling {
  double input_rms_alpha{1.0};
  double post_rms_alpha{1.0};
  bool normalized_silu{true};
  std::array<double, nonlinear::kSiluPowerCoefficientCount> silu_coefficients{
      nonlinear::silu_normalized_20_preprocessed_coefficients()};
  std::vector<double> attention_score_shift;
  std::vector<double> exponential_root_scale;
};

struct DecodeArtifacts {
  vector::BsgsDiagonalCache query, key, value, output, gate, up, down;
  DecodeScaling scaling;
};

struct PackedKvToken {
  std::vector<seal::Ciphertext> key, value;
};

struct PrefixKvCache {
  // Per KV head, then feature; invalid prefix slots contain encrypted zeros.
  std::vector<std::vector<seal::Ciphertext>> key_cache, value_cache;
};

struct DecodeState {
  std::shared_ptr<const PrefixKvCache> prefix;
  std::size_t valid_prefix_tokens{};
  std::vector<PackedKvToken> tail;
};

DecodeArtifacts prepare_decode_artifacts(const TransformerLayerWeights &weights,
    const ModelParams &params, std::size_t position,
    const DecodeScaling &scaling = {});

std::vector<int> decode_rotation_steps(std::size_t batch_lanes);

std::vector<double> cache_score_bias(std::size_t slot_count,
    std::size_t batch_lanes, std::size_t valid_tokens, double score_shift);

// One c20 -> c20 transformer layer. No secret key, decryption, or mock refresh.
std::vector<seal::Ciphertext> decode_layer_forward(
    std::vector<seal::Ciphertext> hidden, DecodeState &state,
    const DecodeArtifacts &artifacts, const ModelParams &params,
    seal::SEALContext &context, const seal::RelinKeys &relin_keys,
    const seal::GaloisKeys &galois_keys, he::Bootstrapper &bootstrapper,
    std::size_t bootstrap_workers = 1);

} // namespace telex::layer
