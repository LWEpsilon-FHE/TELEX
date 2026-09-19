#include "he/gpu/secret_key_io.hpp"
#include "telex/layer/bootstrap_adapter.hpp"
#include "telex/layer/multi_gpu_bootstrap.hpp"
#include "telex/layer/single_layer.hpp"
#include "telex/matrix/batch_vector_encode_encrypt.hpp"
#include "plaintext_reference.hpp"
#include "local_projection.hpp"

#include <phantom.h>
#include <util/modulus.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Cache = telex::vector::BsgsDiagonalCache;
constexpr double scale = 70368744177664.0;

struct Options {
  bool small = false;
  bool preencode = false;
  std::size_t steps = 6;
  he::gpu::RuntimeConfig runtime = he::gpu::RuntimeConfig::from_environment();
  std::vector<int> helpers;
};

Options options(int argc, char **argv) {
  Options result;
  for (int i = 1; i < argc; ++i) {
    const std::string name = argv[i];
    if (name == "--help") {
      std::cout << "telex_gpu_e2e [--profile target|small] [--layers 1] "
                   "[--steps 1..6] [--threads 1|2|4] [--device N] "
                   "[--helpers 1,2] [--preencode]\n";
      std::exit(0);
    }
    if (name == "--preencode") {
      result.preencode = true;
      continue;
    }
    if (++i == argc) throw std::invalid_argument("missing argument for " + name);
    const std::string value = argv[i];
    if (name == "--profile") {
      if (value != "target" && value != "small")
        throw std::invalid_argument("profile must be target or small");
      result.small = value == "small";
    } else if (name == "--layers") {
      if (value != "1") throw std::invalid_argument("this experiment executes one layer across decode steps");
    } else if (name == "--steps") {
      result.steps = std::stoul(value);
      if (result.steps == 0 || result.steps > 6) throw std::invalid_argument("steps must be 1..6");
    } else if (name == "--threads") result.runtime.workers = std::stoul(value);
    else if (name == "--device") result.runtime.device_id = std::stoi(value);
    else if (name == "--helpers") {
      std::istringstream values(value);
      std::string item;
      while (std::getline(values, item, ',')) result.helpers.push_back(std::stoi(item));
    } else throw std::invalid_argument("unknown argument " + name);
  }
  result.runtime.validate();
  if (std::getenv("TELEX_BOOTSTRAP_KEY_STORAGE") == nullptr)
    setenv("TELEX_BOOTSTRAP_KEY_STORAGE", result.helpers.empty() ? "host" : "device", 1);
  return result;
}

Cache periodic_cache(std::size_t input, std::size_t output,
    telex::vector::BsgsLayout layout, double factor = 1.0) {
  std::vector<double> values(output * input * 128 * 128);
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = factor * 1e-5 * (1 + i % 7);
  return Cache(128, input, output, layout.baby_step_count, layout.giant_step_count, std::move(values));
}

std::vector<PhantomCiphertext> constants(const he::gpu::Runtime &runtime,
    std::size_t count, double value, double increment = 0.0) {
  std::vector<PhantomCiphertext> output(count);
  runtime.for_each(count, [&](std::size_t i, auto &worker) {
    auto plain = runtime.encode_constant(worker, value + increment * i, scale, {20});
    output[i] = runtime.encrypt(worker, plain);
  });
  return output;
}

void validate_output(const telex::layer::SingleLayerState &state,
    const he::gpu::Runtime &runtime, const telex::ModelParams &params,
    const telex::Matrix *exact) {
  double error_squared = 0, exact_squared = 0, actual_squared = 0, dot = 0, maximum = 0;
  for (std::size_t block = 0; block < state.hidden.size(); ++block) {
    std::vector<double> decoded;
    runtime.for_each(1, [&](std::size_t, auto &worker) {
      decoded = runtime.decode(worker, runtime.decrypt(worker, state.hidden[block]));
    });
    if (runtime.logical_level(state.hidden[block]).remaining != 20)
      throw std::runtime_error("output did not return to c20");
    for (std::size_t slot = 0; slot < decoded.size(); ++slot) {
      const double value = decoded[slot];
      if (!std::isfinite(value)) throw std::runtime_error("nonfinite decode output");
      maximum = std::max(maximum, std::abs(value));
      if (exact != nullptr) {
        const double expected = (*exact)[slot % params.bsz][block * 128 + slot / params.bsz];
        error_squared += (value - expected) * (value - expected);
        exact_squared += expected * expected;
        actual_squared += value * value;
        dot += value * expected;
      }
    }
  }
  std::cout << " max_abs_output=" << maximum;
  if (exact != nullptr) {
    const double relative_l2 = std::sqrt(error_squared / exact_squared);
    const double cosine = dot / std::sqrt(exact_squared * actual_squared);
    std::cout << " exact_relative_l2=" << relative_l2 << " exact_cosine=" << cosine;
    if (relative_l2 > 0.05 || cosine < 0.99)
      throw std::runtime_error("small E2E differs from exact plaintext reference");
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    const auto args = options(argc, argv);
    PHANTOM_CHECK_CUDA(cudaSetDevice(args.runtime.device_id));
    const auto setup_start = Clock::now();
    const std::size_t degree = args.small ? 4096 : 65536;
    telex::ModelParams params("LLaMA-3.2-3B");
    params.bsz = degree / 256;
    params.num_layers = 1;
    if (args.small) {
      params.hidden_size = params.num_col = params.intermediate_size = 256;
      params.num_heads = 2;
      params.num_kv_heads = 1;
    }
    he::ClassicBootstrapProfile profile;
    profile.log_slots = profile.log_ring_half = args.small ? 11 : 15;
    std::vector<int> bits{51};
    bits.insert(bits.end(), 20, 46);
    bits.insert(bits.end(), 14, 51);
    bits.push_back(58);
    phantom::EncryptionParameters parameters(phantom::scheme_type::ckks);
    parameters.set_poly_modulus_degree(degree);
    parameters.set_coeff_modulus(phantom::arith::CoeffModulus::Create(degree, bits));
    parameters.set_special_modulus_size(1);
    parameters.set_secret_key_hamming_weight(192);
    parameters.set_sparse_slots(degree / 2);
    std::cout << "setup profile=" << (args.small ? "small" : "target")
              << " N=" << degree << " layers=1 steps=" << args.steps
              << " threads=" << args.runtime.workers
              << " key_storage=" << std::getenv("TELEX_BOOTSTRAP_KEY_STORAGE")
              << " helper_count=" << args.helpers.size() << std::endl;
    PhantomContext context(parameters);
    PhantomSecretKey secret(context);
    auto public_key = secret.gen_publickey(context);
    auto relin = secret.gen_relinkey(context);
    PhantomGaloisKey galois;
    const auto rotations = he::ClassicBootstrapProfile::target_decode_rotation_steps(params.bsz);
    std::unique_ptr<he::Bootstrapper> local;
    if (args.helpers.empty()) {
      local = std::make_unique<he::Bootstrapper>(context, secret, public_key, relin, galois, profile);
      local->prepare(rotations);
    } else galois = secret.create_galois_keys_from_steps(context, rotations);
    he::gpu::Runtime runtime(context, secret, public_key, &relin, &galois,
                             args.runtime, profile.level_map());
    std::unique_ptr<telex::layer::MultiGpuBootstrapExecutor> remote;
    std::unique_ptr<telex::layer::LocalBootstrapExecutor> local_executor;
    telex::layer::BootstrapExecutor *bootstrap = nullptr;
    if (local) {
      local_executor = std::make_unique<telex::layer::LocalBootstrapExecutor>(*local);
      bootstrap = local_executor.get();
    } else {
      telex::layer::MultiGpuBootstrapConfig config;
      config.device_ids = args.helpers;
      config.application_rotation_steps = rotations;
      config.enable_plaintext_preparation = !args.small || args.preencode;
      remote = std::make_unique<telex::layer::MultiGpuBootstrapExecutor>(
          runtime, parameters, he::gpu::export_secret_key_material(context, secret), config, profile);
      bootstrap = remote.get();
    }
    telex::layer::StaticLayerArtifacts static_artifacts;
    std::vector<telex::layer::PositionLayerArtifacts> positions;
    telex::TransformerLayerWeights weights;
    if (args.small) {
      weights = telex::TransformerLayerWeights(params, "Mock");
      auto scaled = weights;
      for (auto &row : scaled.W_gate) for (double &v : row) v /= 20.0;
      for (auto &row : scaled.W_down) for (double &v : row) v *= 20.0;
      static_artifacts = telex::layer::prepare_static_layer_artifacts(scaled, params);
      for (std::size_t step = 0; step < args.steps; ++step)
        positions.push_back(telex::layer::prepare_position_layer_artifacts(weights, params,
                             params.pre_fill_sequence_length + step));
    } else {
      const auto h = params.num_heads, f = params.intermediate_size / 128, k = params.num_kv_heads;
      const auto qkv = telex::vector::select_bsgs_layout(h, h + 2 * k, 128);
      const auto gate = telex::vector::select_bsgs_layout(h, 2 * f, 128);
      static_artifacts = {periodic_cache(h, k, qkv),
          periodic_cache(h, h, telex::vector::select_bsgs_layout(h, h, 128)),
          periodic_cache(h, f, gate, 1.0 / 20.0), periodic_cache(h, f, gate),
          periodic_cache(f, h, telex::vector::select_bsgs_layout(f, h, 128), 20.0)};
      for (std::size_t step = 0; step < args.steps; ++step)
        positions.push_back({periodic_cache(h, h, qkv), periodic_cache(h, k, qkv)});
    }
    std::unique_ptr<LocalBsgsProjectionExecutor> local_projection;
    telex::layer::BsgsProjectionExecutor *projection = nullptr;
    if (!args.small || args.preencode) {
      if (remote) projection = remote.get();
      else {
        local_projection = std::make_unique<LocalBsgsProjectionExecutor>(runtime);
        projection = local_projection.get();
      }
      for (const auto &position : positions)
        (void)projection->prepare_bsgs({&position.query, &position.key, &static_artifacts.value}, params, {19}, scale);
      (void)projection->prepare_bsgs({&static_artifacts.output}, params, {2}, scale);
      (void)projection->prepare_bsgs({&static_artifacts.gate, &static_artifacts.up}, params, {9}, scale);
      (void)projection->prepare_bsgs({&static_artifacts.down}, params, {1}, scale);
      projection->seal_plaintext_setup();
    }
    telex::layer::PrefixKvBundle prefix;
    for (std::size_t head = 0; head < params.num_kv_heads; ++head) {
      prefix.key.push_back(constants(runtime, 128, 0.0));
      prefix.value.push_back(constants(runtime, 128, 0.02, args.small ? 0.0001 : 0.0));
    }
    telex::layer::SingleLayerState state;
    state.hidden = constants(runtime, params.hidden_size / 128, 8.0);
    telex::Matrix exact(params.bsz, std::vector<double>(params.hidden_size, 8.0));
    std::vector<std::pair<telex::Matrix, telex::Matrix>> exact_tail;
    telex::layer::SingleLayerExecutionConfig execution;
    execution.requested_bootstrap_workers = args.runtime.workers;
    execution.numerical_scaling.normalized_silu_20 = true;
    execution.projection_executor = projection;
    std::vector<telex::layer::decode_benchmark::DecodeStage> stages;
    execution.stage_completed = [&](auto stage) { stages.push_back(stage); };
    std::cout << std::setprecision(10)
              << "setup_seconds=" << std::chrono::duration<double>(Clock::now() - setup_start).count()
              << " matrix_encoding=" << (execution.projection_executor ? "setup_preencoded" : "online_included")
              << " timing_scope=execution_including_key_transfers_excluding_setup_and_validation"
              << std::endl;
    double execution_seconds = 0;
    std::size_t bootstraps = 0;
    for (std::size_t step = 0; step < args.steps; ++step) {
      stages.clear();
      const auto start = Clock::now();
      auto output = telex::layer::single_layer_forward(std::move(state), prefix,
          static_artifacts, positions[step], runtime, *bootstrap, params,
          params.pre_fill_sequence_length + step, execution);
      const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
      state = std::move(output.state);
      execution_seconds += seconds;
      bootstraps += output.timing.bootstrap_calls;
      if (state.tail.size() != step + 1 ||
          stages != telex::layer::single_layer_stage_topology() ||
          output.timing.bootstrap_calls != 2 + 2 * params.num_heads)
        throw std::runtime_error("connected decode stage/KV/bootstrap contract failed");
      if (args.small) exact = reference::layer(std::move(exact), exact_tail, weights, params,
                                              params.pre_fill_sequence_length);
      std::cout << "step=" << step + 1 << " tails=" << state.tail.size()
                << " execution_seconds=" << seconds
                << " stage_span_seconds=" << output.timing.compute_only_wall_seconds
                << " bootstrap_calls=" << output.timing.bootstrap_calls;
      validate_output(state, runtime, params, args.small ? &exact : nullptr);
      std::cout << std::endl;
    }
    std::cout << "PASS layers=1 steps=" << args.steps << " tails=" << state.tail.size()
              << " bootstrap_calls=" << bootstraps << " execution_seconds=" << execution_seconds
              << " security_profile=" << (args.small ? "small_correctness_only" : "target") << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
