#pragma once

#include "he/gpu/runtime.hpp"
#include "he/gpu/transfer.hpp"
#include "telex/matrix/VecMatrixMult.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace telex::layer {

using BsgsCacheList = std::vector<const vector::BsgsDiagonalCache *>;

struct BsgsPlaintextSetupTiming {
  int helper_device_id{-1};
  std::size_t worker_replicas{};
  std::size_t logical_plaintext_count{};
  std::size_t unique_plaintext_count{};
  std::size_t new_plaintext_count{};
  std::size_t pool_unique_plaintext_count{};
  std::uint64_t logical_plaintext_bytes{};
  std::uint64_t resident_plaintext_bytes{};
  std::uint64_t pool_resident_plaintext_bytes{};
  double setup_wall_seconds{};
  he::gpu::EncodingTiming helper_encoding;
  he::gpu::DeviceTransferTiming preload_transfer;
  std::uint64_t helper_peak_bytes{};
  bool cache_reused{};
};

struct BsgsProjectionExecutionTiming {
  // Plaintext encoding is excluded; host-backed key transfers are included.
  std::size_t worker_threads{};
  double compute_only_wall_seconds{};
  double request_wall_seconds{};
  std::uint64_t plaintext_cache_hits{};
  std::uint64_t plaintext_cache_misses{};
};

struct BsgsProjectionExecutionResult {
  std::vector<PhantomCiphertext> ciphertexts;
  BsgsProjectionExecutionTiming timing;
};

class BsgsProjectionExecutor {
public:
  virtual ~BsgsProjectionExecutor() = default;

  [[nodiscard]] virtual BsgsPlaintextSetupTiming prepare_bsgs(
      const BsgsCacheList &ordered_caches,
      const ModelParams &model_params,
      he::gpu::LogicalLevel input_level,
      double input_scale) = 0;

  virtual void seal_plaintext_setup() = 0;

  [[nodiscard]] virtual BsgsProjectionExecutionResult project_bsgs(
      const std::vector<PhantomCiphertext> &inputs,
      const BsgsCacheList &ordered_caches,
      const ModelParams &model_params) = 0;
};

} // namespace telex::layer
