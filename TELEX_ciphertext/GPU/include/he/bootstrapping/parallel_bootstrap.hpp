#pragma once

#include "he/bootstrapping/bootstrapper.hpp"
#include "he/gpu/transfer.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace he {

struct DeviceMemoryPeak {
  int device_id{-1};
  std::uint64_t bytes{};
};

struct ParallelBootstrapResult {
  bootstrap_timing::BootstrapBatchTiming timing;
  std::size_t requested_worker_threads{1};
  std::size_t worker_threads{1};
  double request_wall_seconds{};
  gpu::DeviceTransferTiming input_transfer;
  gpu::DeviceTransferTiming output_transfer;
  std::vector<int> active_helper_device_ids;
  std::vector<DeviceMemoryPeak> helper_device_peaks;
};

[[nodiscard]] ParallelBootstrapResult bootstrap_3_batch(
    Bootstrapper &bootstrapper,
    const std::vector<PhantomCiphertext> &inputs,
    std::vector<PhantomCiphertext> &outputs,
    std::size_t requested_workers = 1,
    std::vector<bootstrap_timing::BootstrapTiming> *call_timings = nullptr);

} // namespace he
