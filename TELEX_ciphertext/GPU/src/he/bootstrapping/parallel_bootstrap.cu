#include "he/bootstrapping/parallel_bootstrap.hpp"

#include <phantom.h>

#include <chrono>
#include <stdexcept>
#include <utility>

namespace he {

ParallelBootstrapResult bootstrap_3_batch(
    Bootstrapper &bootstrapper,
    const std::vector<PhantomCiphertext> &inputs,
    std::vector<PhantomCiphertext> &outputs,
    std::size_t requested_workers,
    std::vector<bootstrap_timing::BootstrapTiming> *call_timings) {
  if (requested_workers != 1 && requested_workers != 2 &&
      requested_workers != 4) {
    throw std::invalid_argument(
        "bootstrap requested worker count must be one of 1, 2, or 4");
  }

  ParallelBootstrapResult result;
  result.requested_worker_threads = requested_workers;
  result.worker_threads = 1;
  if (inputs.empty()) {
    outputs.clear();
    if (call_timings) {
      call_timings->clear();
    }
    return result;
  }

  std::vector<bootstrap_timing::BootstrapTiming> timings(inputs.size());
  std::vector<PhantomCiphertext> staged;
  staged.reserve(inputs.size());
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    staged.emplace_back(bootstrapper.bootstrap_3(inputs[index],
                                                 &timings[index]));
  }
  const double wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();

  outputs.swap(staged);
  if (call_timings) {
    *call_timings = timings;
  }
  result.timing =
      bootstrap_timing::summarize_serial_batch(wall_seconds, timings);
  result.request_wall_seconds = wall_seconds;
  return result;
}

} // namespace he
