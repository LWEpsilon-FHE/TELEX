#pragma once

#include "telex/experiment/plaintext_bridge.hpp"
#include "telex/layer/bootstrap_adapter.hpp"
#include "telex/layer/projection_executor.hpp"
#include "telex/layer/single_layer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace telex::layer {

struct EncryptedBridgeNumericalScaling {
  double final_rms_alpha{64.0};
  double gelu_radius{40.0};
  double layernorm_alpha{0.125};
  std::vector<double> gelu_coefficients;
};

struct EncryptedBridgeArtifacts {
  vector::BsgsDiagonalCache projector_in;
  vector::BsgsDiagonalCache projector_out;
  std::vector<double> projector_in_bias;
  std::vector<double> projector_out_bias;
  std::vector<double> final_norm_recovery;
  std::vector<double> layernorm_weight;
  std::vector<double> layernorm_bias;
  EncryptedBridgeNumericalScaling scaling;
  double layernorm_epsilon{1.0e-5};
};

[[nodiscard]] EncryptedBridgeArtifacts prepare_encrypted_bridge_artifacts(
    const experiment::PlaintextBridgeWeights &weights,
    const ModelParams &model_params,
    EncryptedBridgeNumericalScaling scaling = {},
    double layernorm_epsilon = 1.0e-5);

[[nodiscard]] std::vector<BsgsPlaintextSetupTiming>
prepare_encrypted_bridge_plaintexts(
    const EncryptedBridgeArtifacts &artifacts,
    BsgsProjectionExecutor &executor,
    const ModelParams &model_params, double scale);

struct EncryptedBridgeStageObservation {
  const char *tensor{};
  ReadOnlyCiphertextSpan ciphertexts;
  double value_scale{1.0};
  double value_offset{};
  const std::vector<double> *feature_scale{};
};

struct EncryptedBridgeExecutionConfig {
  std::size_t requested_bootstrap_workers{2};
  BsgsProjectionExecutor *projection_executor{};
  std::function<void(const EncryptedBridgeStageObservation &)> stage_observer;
};

struct EncryptedBridgeSpanTiming {
  std::string stage;
  double compute_only_wall_seconds{};
  double operation_wall_seconds{};
  std::uint64_t transfer_bytes{};
  double transfer_wall_seconds{};
  double producer_wait_seconds{};
  std::size_t bootstrap_calls{};
  std::uint64_t encoding_calls{};
  double encoding_wall_seconds{};
  std::uint64_t plaintext_cache_hits{};
  std::uint64_t plaintext_cache_misses{};
};

struct EncryptedBridgeRunResult {
  std::vector<PhantomCiphertext> hidden;
  std::vector<EncryptedBridgeSpanTiming> spans;
  double compute_only_wall_seconds{};
  double operation_wall_seconds{};
  double observer_wall_seconds{};
  std::size_t bootstrap_calls{};

  void append(EncryptedBridgeSpanTiming span);
};

[[nodiscard]] EncryptedBridgeRunResult encrypted_bridge_forward(
    std::vector<PhantomCiphertext> hidden,
    he::gpu::Runtime &runtime,
    BootstrapExecutor &bootstrap_executor,
    const ModelParams &model_params,
    const EncryptedBridgeArtifacts &artifacts,
    const EncryptedBridgeExecutionConfig &config = {});

} // namespace telex::layer
