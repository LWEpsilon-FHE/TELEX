#pragma once

#include "telex/layer/single_layer.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace telex::layer {

struct TargetModelLayerInvocation {
  std::size_t step{};
  std::size_t layer{};
  std::size_t position{};
  std::size_t historical_tail_tokens{};
  std::size_t attention_branches_per_query_head{};
  std::size_t bootstrap_barriers{};
  std::size_t bootstrapped_ciphertexts{};
};

struct TargetModelTopology {
  std::size_t decode_steps{};
  std::size_t layer_count{};
  std::vector<TargetModelLayerInvocation> invocations;
  std::vector<decode_benchmark::DecodeStage> layer_stages;
};

[[nodiscard]] TargetModelTopology make_target_model_topology(
    const ModelParams &model_params, std::size_t slot_count,
    std::size_t decode_steps = 6,
    std::size_t initial_tail_tokens = 0);

using TargetModelInvocationVisitor =
    std::function<void(const TargetModelLayerInvocation &)>;

void visit_target_model_topology(
    const TargetModelTopology &topology,
    const TargetModelInvocationVisitor &visitor);

struct TargetModelEncryptedState {
  std::vector<PhantomCiphertext> hidden;
  std::vector<std::vector<PackedKvTailToken>> layer_tails;
};

using TargetModelTailPageLoader =
    std::function<std::vector<PackedKvTailToken>(
        const TargetModelLayerInvocation &, std::size_t expected_tokens)>;
using TargetModelTailPageStore =
    std::function<void(const TargetModelLayerInvocation &,
                       std::vector<PackedKvTailToken>)>;

struct TargetModelTailPager {
  std::size_t initial_tail_tokens{};
  TargetModelTailPageLoader load;
  TargetModelTailPageStore store;
};

void validate_target_model_tail_page(
    const std::vector<PackedKvTailToken> &tail,
    std::size_t expected_tokens,
    const ModelParams &model_params);

struct TargetModelLayerResources {
  std::shared_ptr<const StaticLayerArtifacts> static_artifacts;
  PositionLayerArtifacts position_artifacts;
  PrefixKvHandle prefix;
  std::optional<SingleLayerNumericalScaling> numerical_scaling;
};

using TargetModelResourceGate =
    std::function<bool(const TargetModelLayerInvocation &)>;
using TargetModelLayerResourcesProvider =
    std::function<TargetModelLayerResources(
        const TargetModelLayerInvocation &)>;

using EncryptedLatentBridge =
    std::function<std::vector<PhantomCiphertext>(
        std::size_t step,
        std::vector<PhantomCiphertext> transformer_output)>;

struct TargetModelInvocationTiming {
  TargetModelLayerInvocation invocation;
  double resource_prepare_wall_seconds{};
  double tail_restore_wall_seconds{};
  double tail_park_wall_seconds{};
  DecodeComputeTiming compute;
};

struct TargetModelStepTiming {
  std::size_t step{};
  double bridge_wall_seconds{};
};

struct TargetModelRunResult {
  TargetModelEncryptedState state;
  std::vector<TargetModelInvocationTiming> invocations;
  std::vector<TargetModelStepTiming> steps;
  DecodeComputeTiming compute;
  double resource_prepare_wall_seconds{};
  double tail_paging_wall_seconds{};
  double bridge_wall_seconds{};
};

[[nodiscard]] TargetModelRunResult run_target_model_decode(
    TargetModelEncryptedState initial_state,
    he::gpu::Runtime &runtime,
    BootstrapExecutor &bootstrap_executor,
    const ModelParams &model_params,
    std::size_t decode_steps,
    TargetModelLayerResourcesProvider resource_provider,
    TargetModelResourceGate resource_gate,
    EncryptedLatentBridge latent_bridge,
    const SingleLayerExecutionConfig &config = {},
    const TargetModelTailPager *tail_pager = nullptr);

[[nodiscard]] TargetModelRunResult run_target_model_decode(
    TargetModelEncryptedState initial_state,
    he::gpu::Runtime &runtime,
    he::Bootstrapper &bootstrapper,
    const ModelParams &model_params,
    std::size_t decode_steps,
    TargetModelLayerResourcesProvider resource_provider,
    TargetModelResourceGate resource_gate,
    EncryptedLatentBridge latent_bridge,
    const SingleLayerExecutionConfig &config = {},
    const TargetModelTailPager *tail_pager = nullptr);

} // namespace telex::layer
