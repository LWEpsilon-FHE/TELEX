#pragma once

#include "he/bootstrapping/parallel_bootstrap.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <vector>

namespace telex::layer {

struct BootstrapBarrierConfig {
  std::size_t input_chain_index{};
  std::size_t output_chain_index{};
  double expected_output_scale{};
  std::size_t max_threads{};
};

struct BootstrapBarrierResult {
  std::vector<seal::Ciphertext> ciphertexts;
  he::ParallelBootstrapResult parallel;
  std::vector<he::bootstrap_timing::BootstrapTiming> calls;
  double minimum_input_scale{};
  double maximum_input_scale{};
};

// Runs the production bootstrap_3 primitive on one independent ciphertext
// barrier. Input validation, input copies, output commit, and output validation
// are outside ParallelBootstrapResult::timing.wall_seconds.
[[nodiscard]] BootstrapBarrierResult bootstrap_3_refresh(
    he::Bootstrapper &bootstrapper,
    const std::vector<seal::Ciphertext> &inputs,
    const seal::SEALContext &context,
    const BootstrapBarrierConfig &config);

} // namespace telex::layer
