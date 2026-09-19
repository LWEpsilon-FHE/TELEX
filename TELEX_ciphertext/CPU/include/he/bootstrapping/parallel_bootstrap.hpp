#pragma once

#include "he/bootstrapping/bootstrapper.hpp"
#include "he/bootstrapping/timing.hpp"

#include <cstddef>
#include <vector>

namespace he {

struct ParallelBootstrapResult {
  bootstrap_timing::BootstrapBatchTiming timing;
  std::size_t worker_threads{};
};

[[nodiscard]] ParallelBootstrapResult bootstrap_3_batch(
    Bootstrapper &bootstrapper,
    const std::vector<seal::Ciphertext> &inputs,
    std::vector<seal::Ciphertext> &outputs,
    std::size_t max_threads = 0,
    std::vector<bootstrap_timing::BootstrapTiming> *call_timings = nullptr,
    seal::MemoryPoolHandle output_pool = seal::MemoryPoolHandle::Global());

} // namespace he
