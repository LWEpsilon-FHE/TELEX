#include "telex/layer/target_model.hpp"

#include "telex/layer/bootstrap_adapter.hpp"

#include <chrono>
#include <stdexcept>
#include <utility>

namespace telex::layer {
namespace {

using Clock = std::chrono::steady_clock;

std::size_t initial_tail_size(const TargetModelEncryptedState &state,
                              std::size_t layer_count) {
  if (state.layer_tails.empty()) {
    return 0;
  }
  if (state.layer_tails.size() != layer_count) {
    throw std::invalid_argument(
        "target-model state must contain one KV tail per layer");
  }
  const std::size_t expected = state.layer_tails.front().size();
  for (const auto &tail : state.layer_tails) {
    if (tail.size() != expected) {
      throw std::invalid_argument(
          "all target-model layer tails must have the same length");
    }
  }
  return expected;
}

void require_empty_in_memory_tails(const TargetModelEncryptedState &state) {
  if (!state.layer_tails.empty()) {
    throw std::invalid_argument(
        "target-model pager requires encrypted state layer_tails to be empty");
  }
}

} // namespace

void validate_target_model_tail_page(
    const std::vector<PackedKvTailToken> &tail,
    std::size_t expected_tokens,
    const ModelParams &model_params) {
  if (tail.size() != expected_tokens) {
    throw std::invalid_argument(
        "target-model tail page contains an unexpected token count");
  }
  for (std::size_t token = 0; token < tail.size(); ++token) {
    if (tail[token].position !=
        model_params.pre_fill_sequence_length + token) {
      throw std::invalid_argument(
          "target-model tail page positions must be contiguous after the prefix");
    }
    if (tail[token].key.size() != model_params.num_kv_heads ||
        tail[token].value.size() != model_params.num_kv_heads) {
      throw std::invalid_argument(
          "target-model tail page must contain K/V for every grouped-query head");
    }
  }
}

TargetModelTopology make_target_model_topology(
    const ModelParams &model_params, std::size_t slot_count,
    std::size_t decode_steps, std::size_t initial_tail_tokens) {
  if (model_params.num_layers == 0) {
    throw std::invalid_argument("target model must contain at least one layer");
  }
  const auto per_layer = make_decode_topology(
      model_params, slot_count, decode_steps, initial_tail_tokens);
  TargetModelTopology topology;
  topology.decode_steps = decode_steps;
  topology.layer_count = model_params.num_layers;
  topology.layer_stages = per_layer.layer_stages;
  topology.invocations.reserve(decode_steps * model_params.num_layers);
  for (const auto &step : per_layer.steps) {
    for (std::size_t layer = 0; layer < model_params.num_layers; ++layer) {
      topology.invocations.push_back(TargetModelLayerInvocation{
          step.step,
          layer,
          step.position,
          step.historical_tail_tokens,
          step.attention_branches_per_query_head,
          step.bootstrap_barriers,
          step.bootstrapped_ciphertexts,
      });
    }
  }
  return topology;
}

void visit_target_model_topology(
    const TargetModelTopology &topology,
    const TargetModelInvocationVisitor &visitor) {
  if (!visitor) {
    throw std::invalid_argument("target-model topology visitor is required");
  }
  for (const auto &invocation : topology.invocations) {
    visitor(invocation);
  }
}

TargetModelRunResult run_target_model_decode(
    TargetModelEncryptedState state, he::gpu::Runtime &runtime,
    BootstrapExecutor &bootstrap_executor, const ModelParams &model_params,
    std::size_t decode_steps,
    TargetModelLayerResourcesProvider resource_provider,
    TargetModelResourceGate resource_gate,
    EncryptedLatentBridge latent_bridge,
    const SingleLayerExecutionConfig &config,
    const TargetModelTailPager *tail_pager) {
  if (!resource_provider || !resource_gate || !latent_bridge) {
    throw std::invalid_argument(
        "target-model execution requires resource, gate, and bridge callbacks");
  }
  if (tail_pager != nullptr && (!tail_pager->load || !tail_pager->store)) {
    throw std::invalid_argument(
        "target-model pager requires both load and store callbacks");
  }
  const std::size_t initial_tail_tokens = tail_pager == nullptr
      ? initial_tail_size(state, model_params.num_layers)
      : tail_pager->initial_tail_tokens;
  if (tail_pager != nullptr) {
    require_empty_in_memory_tails(state);
  } else if (state.layer_tails.empty()) {
    state.layer_tails.resize(model_params.num_layers);
  }
  const auto topology = make_target_model_topology(
      model_params, runtime.slot_count(), decode_steps, initial_tail_tokens);

  TargetModelRunResult result;
  result.invocations.reserve(topology.invocations.size());
  result.steps.reserve(decode_steps);
  for (std::size_t step = 0; step < decode_steps; ++step) {
    for (std::size_t layer = 0; layer < model_params.num_layers; ++layer) {
      const auto &invocation =
          topology.invocations[step * model_params.num_layers + layer];
      if (!resource_gate(invocation)) {
        throw std::runtime_error(
            "target-model resource gate denied a layer invocation");
      }
      const auto prepare_start = Clock::now();
      auto resources = resource_provider(invocation);
      const double prepare_wall = std::chrono::duration<double>(
          Clock::now() - prepare_start).count();
      if (!resources.static_artifacts || !resources.prefix) {
        throw std::invalid_argument(
            "target-model resource provider returned a null artifact handle");
      }

      SingleLayerState layer_state;
      layer_state.hidden = std::move(state.hidden);
      double tail_restore_wall = 0.0;
      if (tail_pager != nullptr) {
        const auto restore_start = Clock::now();
        layer_state.tail =
            tail_pager->load(invocation, invocation.historical_tail_tokens);
        tail_restore_wall = std::chrono::duration<double>(
            Clock::now() - restore_start).count();
        validate_target_model_tail_page(
            layer_state.tail, invocation.historical_tail_tokens, model_params);
      } else {
        layer_state.tail = std::move(state.layer_tails[layer]);
      }
      SingleLayerExecutionConfig layer_config = config;
      layer_config.observation_step = step;
      layer_config.observation_layer = layer;
      if (resources.numerical_scaling.has_value()) {
        layer_config.numerical_scaling = *resources.numerical_scaling;
      }
      auto layer_result = single_layer_forward(
          std::move(layer_state), *resources.prefix,
          *resources.static_artifacts, resources.position_artifacts,
          runtime, bootstrap_executor, model_params, invocation.position,
          layer_config);
      state.hidden = std::move(layer_result.state.hidden);
      auto updated_tail = std::move(layer_result.state.tail);
      if (updated_tail.size() != invocation.historical_tail_tokens + 1) {
        throw std::logic_error(
            "target-model layer did not append exactly one KV token");
      }
      double tail_park_wall = 0.0;
      if (tail_pager != nullptr) {
        validate_target_model_tail_page(
            updated_tail, invocation.historical_tail_tokens + 1,
            model_params);
        const auto park_start = Clock::now();
        tail_pager->store(invocation, std::move(updated_tail));
        tail_park_wall = std::chrono::duration<double>(
            Clock::now() - park_start).count();
      } else {
        state.layer_tails[layer] = std::move(updated_tail);
      }

      TargetModelInvocationTiming invocation_timing;
      invocation_timing.invocation = invocation;
      invocation_timing.resource_prepare_wall_seconds = prepare_wall;
      invocation_timing.tail_restore_wall_seconds = tail_restore_wall;
      invocation_timing.tail_park_wall_seconds = tail_park_wall;
      invocation_timing.compute = std::move(layer_result.timing);
      result.resource_prepare_wall_seconds += prepare_wall;
      result.tail_paging_wall_seconds +=
          tail_restore_wall + tail_park_wall;
      result.compute.append(invocation_timing.compute);
      result.invocations.push_back(std::move(invocation_timing));
    }

    const auto bridge_start = Clock::now();
    state.hidden = latent_bridge(step, std::move(state.hidden));
    const double bridge_wall =
        std::chrono::duration<double>(Clock::now() - bridge_start).count();
    result.bridge_wall_seconds += bridge_wall;
    result.steps.push_back(TargetModelStepTiming{step, bridge_wall});
  }
  result.state = std::move(state);
  return result;
}

TargetModelRunResult run_target_model_decode(
    TargetModelEncryptedState initial_state, he::gpu::Runtime &runtime,
    he::Bootstrapper &bootstrapper, const ModelParams &model_params,
    std::size_t decode_steps,
    TargetModelLayerResourcesProvider resource_provider,
    TargetModelResourceGate resource_gate,
    EncryptedLatentBridge latent_bridge,
    const SingleLayerExecutionConfig &config,
    const TargetModelTailPager *tail_pager) {
  LocalBootstrapExecutor executor(bootstrapper);
  return run_target_model_decode(
      std::move(initial_state), runtime, executor, model_params, decode_steps,
      std::move(resource_provider), std::move(resource_gate),
      std::move(latent_bridge), config, tail_pager);
}

} // namespace telex::layer
